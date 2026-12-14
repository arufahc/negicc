// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program.  If not, see <https://www.gnu.org/licenses/>.

// neg_process's print: the density output's encoding and metadata, the print materials (built in and spektrafilm
// files), a frame's print, its print CLF's text and the print ICC profiles' bytes. Their declarations are the print
// part of negicc.h. The density file and its CLF are written by np_output.cc (the output part of negicc.h).

#include <stdio.h>
#include <stdlib.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "cie_tables.h"
#include "colour/kinoton_75p.h"
#include "negicc.h"
#include "nlohmann/json.hpp"
#include "picosha2/picosha2.h"
#include "spektrafilm/kg3.h"

// ====================================================================================================================
// Print: code
// The density output's encoding and metadata, the print materials (built in and spektrafilm files), the print ICC
// profiles' bytes, the print's exposure (PrintContinuum), and a frame's print with its CLF's text: what the print part
// of negicc.h declares, in the order of DESIGN.md section 5.
// ====================================================================================================================

// The CIE tables (cie_tables.h) are written by the companion tools with their own grid constants: they are the film
// model's (the profile bundle part of negicc.h).
static_assert(kCieSamples == kSpectralSamples && kCieFirstNm == kSpectralFirstNm, "the CIE tables' grid");

// The temperature of the TH-KG3 printer lamp's blackbody, spektrafilm's (illuminants.py, standard_illuminant("TH-KG3")):
// with the Schott KG3 filter (3rd_party/spektrafilm/kg3.h) it is the lamp spektrafilm's print profiles name.
constexpr double kThKg3Kelvin = 3400.0;

// A blackbody's relative spectral radiance at nm: Planck's law in relative units, with the second radiation constant
// c2 = 1.4388e-2 m K that ITS-90 fixes, the value colour-science's blackbody (which spektrafilm computes TH-KG3 with)
// takes too.
static double planck_relative(double nm, double kelvin) {
  const double metres = nm * 1e-9;
  return 1.0 / (std::pow(metres, 5) * (std::exp(1.4388e-2 / (metres * kelvin)) - 1.0));
}

namespace {

// The 1 nm grid's wavelengths (kCieFirstNm on, kCieSamples of them).
std::vector<double> grid_nm() {
  std::vector<double> nm(kCieSamples);
  for (int i = 0; i < kCieSamples; ++i) nm[i] = kCieFirstNm + i;
  return nm;
}

// The TH-KG3 printer lamp on the grid as spektrafilm computes it: a kThKg3Kelvin blackbody through the Schott KG3
// filter, whose transmission is read as spektrafilm's load_filter reads it (rows of a wavelength that repeats dropped
// after its first, ascending) and Akima-interpolated (akima_interpolate) onto the grid. Relative: the print's density
// is read with it as a ratio.
const std::vector<double>& th_kg3_lamp() {
  static const std::vector<double> lamp = [] {
    std::vector<std::pair<double, double>> rows;
    for (int r = 0; r < kSchottKg3Rows; ++r) {
      bool seen = false;
      for (const auto& p : rows) seen = seen || p.first == kSchottKg3[r][0];
      if (!seen) rows.push_back({kSchottKg3[r][0], kSchottKg3[r][1]});
    }
    std::stable_sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    std::vector<double> x, y;
    for (const auto& p : rows) {
      x.push_back(p.first);
      y.push_back(p.second);
    }
    const std::vector<double> nm = grid_nm(), transmission = akima_interpolate(x, y, nm);
    std::vector<double> out(kCieSamples);
    for (int i = 0; i < kCieSamples; ++i) out[i] = planck_relative(nm[i], kThKg3Kelvin) * transmission[i];
    return out;
  }();
  return lamp;
}

// The Kinoton 75P projector on the grid: colour-science's 2 nm table (3rd_party/colour/kinoton_75p.h), interpolated
// linearly as colour-science interpolates it.
const std::vector<double>& kinoton_75p_light() {
  static const std::vector<double> light = [] {
    std::vector<double> x(kKinoton75PSamples), y(kKinoton75P, kKinoton75P + kKinoton75PSamples);
    for (int i = 0; i < kKinoton75PSamples; ++i) x[i] = kKinoton75PFirstNm + kKinoton75PStepNm * i;
    std::vector<double> out(kCieSamples);
    for (int i = 0; i < kCieSamples; ++i) {
      const double nm = kCieFirstNm + i;
      const size_t j = std::min<size_t>(std::upper_bound(x.begin(), x.end(), nm) - x.begin(), x.size() - 1);
      out[i] = j == 0 ? y[0] : y[j - 1] + (y[j] - y[j - 1]) * (nm - x[j - 1]) / (x[j] - x[j - 1]);
    }
    return out;
  }();
  return light;
}

}  // namespace

// ---- The print material and its matrix (DESIGN.md 5.3) --------------------------------------------------------------

namespace {

bool read_vector(const nlohmann::json& j, std::vector<double>& out) {
  if (!j.is_array()) return false;
  out.clear();
  for (const auto& v : j) {
    if (!v.is_number()) return false;
    out.push_back(v.get<double>());
    if (!std::isfinite(out.back())) return false;
  }
  return true;
}

}  // namespace

// numpy.interp: linear between the points, the end values outside them. A NaN x lies on neither side of the points:
// it is given back, for the caller's check of finite values, and not looked up past the table's end.
double interp(const std::vector<double>& xs, const std::vector<double>& ys, double x) {
  if (std::isnan(x)) return x;
  if (x <= xs.front()) return ys.front();
  if (x >= xs.back()) return ys.back();
  const size_t hi = std::upper_bound(xs.begin(), xs.end(), x) - xs.begin();
  const double x0 = xs[hi - 1], x1 = xs[hi];
  return ys[hi - 1] + (ys[hi] - ys[hi - 1]) * (x - x0) / (x1 - x0);
}

namespace {

// The colour of a table material's table at coordinates t (each held to [0, 1]): tetrahedral interpolation
// between the nodes, as the CLF's LUT3D interpolates (ST 2136-1), red the slowest index. At a node it is that node.
void table_to_xyz(const PrintMaterial& m, const double amount[3], double xyz[3]) {
  const int n = m.table_n;
  int i0[3];
  double f[3];
  for (int c = 0; c < 3; ++c) {
    const double x = std::min(std::max(amount[c], 0.0), 1.0) * (n - 1);
    i0[c] = std::min((int)x, n - 2);
    f[c] = x - i0[c];
  }
  auto node = [&](int dr, int dg, int db) {
    return &m.table[(((size_t)(i0[0] + dr) * n + (size_t)(i0[1] + dg)) * n + (size_t)(i0[2] + db)) * 3];
  };
  const double fr = f[0], fg = f[1], fb = f[2];
  const double* c000 = node(0, 0, 0);
  const double* c111 = node(1, 1, 1);
  const double *p1, *p2;
  double w0, w1, w2, w3;
  if (fr > fg) {
    if (fg > fb) {
      p1 = node(1, 0, 0), p2 = node(1, 1, 0), w0 = 1 - fr, w1 = fr - fg, w2 = fg - fb, w3 = fb;
    } else if (fr > fb) {
      p1 = node(1, 0, 0), p2 = node(1, 0, 1), w0 = 1 - fr, w1 = fr - fb, w2 = fb - fg, w3 = fg;
    } else {
      p1 = node(0, 0, 1), p2 = node(1, 0, 1), w0 = 1 - fb, w1 = fb - fr, w2 = fr - fg, w3 = fg;
    }
  } else {
    if (fb > fg) {
      p1 = node(0, 0, 1), p2 = node(0, 1, 1), w0 = 1 - fb, w1 = fb - fg, w2 = fg - fr, w3 = fr;
    } else if (fb > fr) {
      p1 = node(0, 1, 0), p2 = node(0, 1, 1), w0 = 1 - fg, w1 = fg - fb, w2 = fb - fr, w3 = fr;
    } else {
      p1 = node(0, 1, 0), p2 = node(1, 1, 0), w0 = 1 - fg, w1 = fg - fr, w2 = fr - fb, w3 = fb;
    }
  }
  for (int c = 0; c < 3; ++c) xyz[c] = w0 * c000[c] + w1 * p1[c] + w2 * p2[c] + w3 * c111[c];
}

// 2^(j / 128) for j = 0 .. 127, each correctly rounded (computed with 60-digit decimals), for exp10_neg.
constexpr double kExp2Table[128] = {
    0x1.0000000000000p+0, 0x1.0163da9fb3335p+0, 0x1.02c9a3e778061p+0, 0x1.04315e86e7f85p+0,
    0x1.059b0d3158574p+0, 0x1.0706b29ddf6dep+0, 0x1.0874518759bc8p+0, 0x1.09e3ecac6f383p+0,
    0x1.0b5586cf9890fp+0, 0x1.0cc922b7247f7p+0, 0x1.0e3ec32d3d1a2p+0, 0x1.0fb66affed31bp+0,
    0x1.11301d0125b51p+0, 0x1.12abdc06c31ccp+0, 0x1.1429aaea92de0p+0, 0x1.15a98c8a58e51p+0,
    0x1.172b83c7d517bp+0, 0x1.18af9388c8deap+0, 0x1.1a35beb6fcb75p+0, 0x1.1bbe084045cd4p+0,
    0x1.1d4873168b9aap+0, 0x1.1ed5022fcd91dp+0, 0x1.2063b88628cd6p+0, 0x1.21f49917ddc96p+0,
    0x1.2387a6e756238p+0, 0x1.251ce4fb2a63fp+0, 0x1.26b4565e27cddp+0, 0x1.284dfe1f56381p+0,
    0x1.29e9df51fdee1p+0, 0x1.2b87fd0dad990p+0, 0x1.2d285a6e4030bp+0, 0x1.2ecafa93e2f56p+0,
    0x1.306fe0a31b715p+0, 0x1.32170fc4cd831p+0, 0x1.33c08b26416ffp+0, 0x1.356c55f929ff1p+0,
    0x1.371a7373aa9cbp+0, 0x1.38cae6d05d866p+0, 0x1.3a7db34e59ff7p+0, 0x1.3c32dc313a8e5p+0,
    0x1.3dea64c123422p+0, 0x1.3fa4504ac801cp+0, 0x1.4160a21f72e2ap+0, 0x1.431f5d950a897p+0,
    0x1.44e086061892dp+0, 0x1.46a41ed1d0057p+0, 0x1.486a2b5c13cd0p+0, 0x1.4a32af0d7d3dep+0,
    0x1.4bfdad5362a27p+0, 0x1.4dcb299fddd0dp+0, 0x1.4f9b2769d2ca7p+0, 0x1.516daa2cf6642p+0,
    0x1.5342b569d4f82p+0, 0x1.551a4ca5d920fp+0, 0x1.56f4736b527dap+0, 0x1.58d12d497c7fdp+0,
    0x1.5ab07dd485429p+0, 0x1.5c9268a5946b7p+0, 0x1.5e76f15ad2148p+0, 0x1.605e1b976dc09p+0,
    0x1.6247eb03a5585p+0, 0x1.6434634ccc320p+0, 0x1.6623882552225p+0, 0x1.68155d44ca973p+0,
    0x1.6a09e667f3bcdp+0, 0x1.6c012750bdabfp+0, 0x1.6dfb23c651a2fp+0, 0x1.6ff7df9519484p+0,
    0x1.71f75e8ec5f74p+0, 0x1.73f9a48a58174p+0, 0x1.75feb564267c9p+0, 0x1.780694fde5d3fp+0,
    0x1.7a11473eb0187p+0, 0x1.7c1ed0130c132p+0, 0x1.7e2f336cf4e62p+0, 0x1.80427543e1a12p+0,
    0x1.82589994cce13p+0, 0x1.8471a4623c7adp+0, 0x1.868d99b4492edp+0, 0x1.88ac7d98a6699p+0,
    0x1.8ace5422aa0dbp+0, 0x1.8cf3216b5448cp+0, 0x1.8f1ae99157736p+0, 0x1.9145b0b91ffc6p+0,
    0x1.93737b0cdc5e5p+0, 0x1.95a44cbc8520fp+0, 0x1.97d829fde4e50p+0, 0x1.9a0f170ca07bap+0,
    0x1.9c49182a3f090p+0, 0x1.9e86319e32323p+0, 0x1.a0c667b5de565p+0, 0x1.a309bec4a2d33p+0,
    0x1.a5503b23e255dp+0, 0x1.a799e1330b358p+0, 0x1.a9e6b5579fdbfp+0, 0x1.ac36bbfd3f37ap+0,
    0x1.ae89f995ad3adp+0, 0x1.b0e07298db666p+0, 0x1.b33a2b84f15fbp+0, 0x1.b59728de5593ap+0,
    0x1.b7f76f2fb5e47p+0, 0x1.ba5b030a1064ap+0, 0x1.bcc1e904bc1d2p+0, 0x1.bf2c25bd71e09p+0,
    0x1.c199bdd85529cp+0, 0x1.c40ab5fffd07ap+0, 0x1.c67f12e57d14bp+0, 0x1.c8f6d9406e7b5p+0,
    0x1.cb720dcef9069p+0, 0x1.cdf0b555dc3fap+0, 0x1.d072d4a07897cp+0, 0x1.d2f87080d89f2p+0,
    0x1.d5818dcfba487p+0, 0x1.d80e316c98398p+0, 0x1.da9e603db3285p+0, 0x1.dd321f301b460p+0,
    0x1.dfc97337b9b5fp+0, 0x1.e264614f5a129p+0, 0x1.e502ee78b3ff6p+0, 0x1.e7a51fbc74c83p+0,
    0x1.ea4afa2a490dap+0, 0x1.ecf482d8e67f1p+0, 0x1.efa1bee615a27p+0, 0x1.f252b376bba97p+0,
    0x1.f50765b6e4540p+0, 0x1.f7bfdad9cbe14p+0, 0x1.fa7c1819e90d8p+0, 0x1.fd3c22b8f71f1p+0};

// The spectral density's bound for exp10_neg: |v| at most 300 keeps 2^n a normal double (10^-300 needs 2^-997).
constexpr double kExp10Bound = 300.0;

// t[i] = 10^-e[i], for e[i] in [-kExp10Bound, kExp10Bound], at most 2 units in the last place from the correctly
// rounded value; a NaN stays a NaN. negicc's own arithmetic, not the C library's: 10^-v = 2^(n / 128) exp(r), with
// n = round(-v 128 log2 10) and r = -v ln 10 - n ln 2 / 128, so |r| <= ln 2 / 256; exp(r) to degree 5 (c2 .. c5), and
// 2^(n / 128) from kExp2Table and the exponent field. v ln 10 is carried to about one unit in the last place in pieces:
// v split into two 26-bit halves (kSplit), ln 10 into a 26-bit head and its rest, ln 2 / 128 into a 36-bit head and its
// rest, so every product of heads is exact. Only IEEE additions, multiplications and integer operations, with
// contraction off (-ffp-contract=off), so every machine gives the same bits. Two passes: the first, without the table,
// is one that compilers vectorise (SSE2, AVX, NEON); the second reads the table. n at most kSpectralSamples.
// Precondition: |e[i]| at most about 307, and not infinite. Beyond that 2^n leaves the exponent field and the result is
// wrong, not 0 or infinity; amounts_to_xyz, its only caller, holds every input to +-kExp10Bound (300) first.
void exp10_neg(const double* e, double* t, int n) {
  const double kScale = 128.0 * 3.3219280948873623479;  // 128 log2 10
  const double kShift = 6755399441055744.0;              // 1.5 2^52: x + kShift rounds x to an integer in its low bits
  const double kLn10Hi = 0x1.26bb1b8p+1, kLn10Lo = 0x1.daaa8ac16ea57p-26;
  const double kLn2Hi = 0x1.62e42fefa0000p-1 / 128, kLn2Lo = 0x1.cf79abc9e3b3ap-40 / 128;
  const double kSplit = 134217729.0;                     // 2^27 + 1 (Dekker's split)
  const double c2 = 1.0 / 2, c3 = 1.0 / 6, c4 = 1.0 / 24, c5 = 1.0 / 120;
  uint64_t shift_bits;
  std::memcpy(&shift_bits, &kShift, 8);
  uint64_t steps[kSpectralSamples];
  double poly[kSpectralSamples];
  for (int i = 0; i < n; ++i) {
    const double v = e[i];
    const double kd0 = -v * kScale + kShift;
    uint64_t ki;
    std::memcpy(&ki, &kd0, 8);
    const double kd = kd0 - kShift;
    const double c = kSplit * v, vh = c - (c - v), vl = v - vh;
    const double r = (-vh * kLn10Hi - kd * kLn2Hi) + (-vl * kLn10Hi - vh * kLn10Lo - vl * kLn10Lo - kd * kLn2Lo);
    double p = c5;
    p = p * r + c4;
    p = p * r + c3;
    p = p * r + c2;
    p = p * r + 1.0;
    p = p * r + 1.0;
    steps[i] = ki - shift_bits;   // n, two's complement
    poly[i] = p;
  }
  for (int i = 0; i < n; ++i) {
    const uint64_t j = steps[i] & 127u;
    uint64_t bits;
    std::memcpy(&bits, &kExp2Table[j], 8);
    bits += (steps[i] - j) << 45;   // 2^(j / 128) times 2^((n - j) / 128)
    double scale;
    std::memcpy(&scale, &bits, 8);
    t[i] = scale * poly[i];
  }
}

}  // namespace

void amounts_to_xyz(const PrintMaterial& m, const double amount[3], double xyz[3]) {
  // A table material (the SP-3000 looks, sp3000_emulation.cc): its colour is its table's.
  if (m.table_n > 0) return table_to_xyz(m, amount, xyz);
  xyz[0] = xyz[1] = xyz[2] = 0.0;
  // The material's spectra always hold kSpectralSamples values: resample_column gives every one of them that many,
  // the observer is sized so, and a profile whose columns do not match its wavelengths is refused before
  // (load_spektrafilm_print: "a field of the spektrafilm print profile is missing or malformed").
  const size_t n = kSpectralSamples;
  double d[kSpectralSamples], t[kSpectralSamples];
  for (size_t w = 0; w < n; ++w) {
    const double v = amount[0] * m.dye[0][w] + amount[1] * m.dye[1][w] + amount[2] * m.dye[2][w] + m.base[w];
    d[w] = std::min(std::max(v, -kExp10Bound), kExp10Bound);
  }
  exp10_neg(d, t, (int)n);
  for (size_t w = 0; w < n; ++w) {
    xyz[0] += t[w] * m.observer[0][w];
    xyz[1] += t[w] * m.observer[1][w];
    xyz[2] += t[w] * m.observer[2][w];
  }
}

namespace {

// A column of spektrafilm data (numbers and nulls) on its own wavelengths w, resampled to 380-780 nm at 1 nm. Nulls
// before the first and after the last number take the nearest number (hold) or `missing`; a null between numbers is
// an error (density_matrices.py hold_gaps).
bool resample_column(const nlohmann::json& rows, int column, const std::vector<double>& w, bool hold, double missing,
                     bool as_power_of_ten, std::vector<double>& out) {
  if (!rows.is_array() || rows.size() != w.size()) return false;
  std::vector<double> v(w.size(), std::nan(""));
  for (size_t i = 0; i < w.size(); ++i) {
    const nlohmann::json& cell = column < 0 ? rows[i] : (rows[i].is_array() && (int)rows[i].size() > column
                                                             ? rows[i][column] : nlohmann::json());
    if (cell.is_number() && std::isfinite(cell.get<double>())) v[i] = cell.get<double>();
  }
  size_t first = 0, last = w.size();
  while (first < w.size() && std::isnan(v[first])) ++first;
  while (last > first && std::isnan(v[last - 1])) --last;
  if (first == w.size()) return false;
  if (hold) {
    for (size_t i = first; i < last; ++i) {
      if (std::isnan(v[i])) return false;
    }
    for (size_t i = 0; i < first; ++i) v[i] = v[first];
    for (size_t i = last; i < w.size(); ++i) v[i] = v[last - 1];
  }
  for (double& x : v) x = std::isnan(x) ? missing : as_power_of_ten ? std::pow(10.0, x) : x;
  out.resize(kCieSamples);
  for (int i = 0; i < kCieSamples; ++i) out[i] = interp(w, v, kCieFirstNm + i);
  return true;
}

void multiply3(const double a[9], const double b[9], double out[9]) {
  double r[9];
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) r[i * 3 + j] = a[i * 3] * b[j] + a[i * 3 + 1] * b[3 + j] + a[i * 3 + 2] * b[6 + j];
  }
  std::copy(r, r + 9, out);
}

}  // namespace

bool invert3(const double m[9], double out[9]) {
  const double det = m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) +
                     m[2] * (m[3] * m[7] - m[4] * m[6]);
  if (!std::isfinite(det) || std::fabs(det) < 1e-12) return false;
  const double r[9] = {m[4] * m[8] - m[5] * m[7], m[2] * m[7] - m[1] * m[8], m[1] * m[5] - m[2] * m[4],
                       m[5] * m[6] - m[3] * m[8], m[0] * m[8] - m[2] * m[6], m[2] * m[3] - m[0] * m[5],
                       m[3] * m[7] - m[4] * m[6], m[1] * m[6] - m[0] * m[7], m[0] * m[4] - m[1] * m[3]};
  for (int k = 0; k < 9; ++k) out[k] = r[k] / det;
  return true;
}

// xyz_to_srgb: XYZ D65 -> linear sRGB as Bruce Lindbloom tabulates it (brucelindbloom.com, computed with ASTM E308-01's
// D65 white 0.95047, 1, 1.08883).
void viewing_to_srgb(const double white[3], double to_srgb[9]) {
  const double* bradford = kBradford;
  const double xyz_to_srgb[9] = {3.2404542, -1.5371385, -0.4985314, -0.9692660, 1.8760108,
                                 0.0415560, 0.0556434,  -0.2040259, 1.0572252};
  // D65 as the matrix has it (the XYZ it takes to sRGB 1, 1, 1), so the viewing light's white lands on sRGB white
  // exactly.
  double srgb_to_xyz[9], d65[3];
  invert3(xyz_to_srgb, srgb_to_xyz);
  for (int r = 0; r < 3; ++r) d65[r] = srgb_to_xyz[r * 3] + srgb_to_xyz[r * 3 + 1] + srgb_to_xyz[r * 3 + 2];
  double cat_inverse[9], scaled[9];
  invert3(bradford, cat_inverse);
  for (int r = 0; r < 3; ++r) {
    const double to = bradford[r * 3] * d65[0] + bradford[r * 3 + 1] * d65[1] + bradford[r * 3 + 2] * d65[2];
    const double from = bradford[r * 3] * white[0] + bradford[r * 3 + 1] * white[1] + bradford[r * 3 + 2] * white[2];
    for (int c = 0; c < 3; ++c) scaled[r * 3 + c] = bradford[r * 3 + c] * to / from;
  }
  multiply3(cat_inverse, scaled, scaled);
  multiply3(xyz_to_srgb, scaled, to_srgb);
}

namespace {

// XYZ of the print for a log exposure of each layer.
void exposure_to_xyz(const PrintMaterial& m, const double log_e[3], double xyz[3]) {
  double amount[3];
  for (int c = 0; c < 3; ++c) amount[c] = interp(m.log_exposure, m.curves[c], log_e[c]);
  amounts_to_xyz(m, amount, xyz);
}

// Q: the 3x3 from a film's dye amounts to the density above the film base that response (rows R, G, B, 401 samples)
// reads, least squares with no offset on the film model's fixed sample colours. The film is opaque beyond its
// measured data (film.measured_to_nm), as spektrafilm takes it: the response there reads no light. Every density read
// is the logarithm of a transmittance 10^-D weighted by the response, which must be a finite number above 0: a density
// for which a double holds 10^-D as 0 or infinity (a dye density of -13822, say) has none. False with why in why.
bool film_to_print_density(const FilmModel& film, const std::vector<double> response[3], double q[9],
                           std::string& why) {
  // A film model whose spectra are not on the spectral grid, or with no dye amount for each log exposure (one built by
  // a caller, or in a bundle moved from), is not read beyond its data.
  bool whole = film.base.size() == (size_t)kCieSamples;
  for (int c = 0; c < 3; ++c) {
    whole = whole && film.dye[c].size() == (size_t)kCieSamples && film.neutral[c].size() == film.log_exposure.size();
  }
  if (!whole) {
    return why = "film_model's base_density and dye_density are not on the spectral grid, or its neutral_dye_amounts "
                 "not one for each log exposure", false;
  }
  const double kSpread = 0.15 * std::sqrt(1.5);   // each dye amount times exp(kSpread z), z = -1, 0, 1
  int end = kCieSamples;                            // the samples the film passes light at
  while (end > 0 && kCieFirstNm + (end - 1) > film.measured_to_nm) --end;
  double sum[3] = {0, 0, 0}, base_density[3];
  for (int c = 0; c < 3; ++c) {
    double t = 0.0;
    for (int w = 0; w < kCieSamples; ++w) sum[c] += response[c][w];
    for (int w = 0; w < end; ++w) t += std::pow(10.0, -film.base[w]) * response[c][w];
    if (!(sum[c] > 0.0)) return why = "the print's layer " + std::to_string(c) + " has no response", false;
    base_density[c] = -std::log10(t / sum[c]);
    if (!std::isfinite(base_density[c])) {
      return why = "the density of film_model.base_density that the print's layer " + std::to_string(c) +
                   " reads is not a finite number", false;
    }
  }
  double ata[9] = {0}, atd[9] = {0};            // sums of a a^T and of a d^T over the samples
  std::vector<double> transmittance(kCieSamples);
  for (size_t i = 0; i < film.log_exposure.size(); ++i) {
    if (film.log_exposure[i] < -1.5 || film.log_exposure[i] > 1.0) continue;
    for (int v = 0; v < 27; ++v) {
      const int z[3] = {v / 9 - 1, v / 3 % 3 - 1, v % 3 - 1};
      double a[3], d[3];
      for (int c = 0; c < 3; ++c) a[c] = std::max(0.0, film.neutral[c][i] * std::exp(kSpread * z[c]));
      for (int w = 0; w < end; ++w) {
        transmittance[w] = std::pow(
            10.0, -(a[0] * film.dye[0][w] + a[1] * film.dye[1][w] + a[2] * film.dye[2][w] + film.base[w]));
      }
      for (int c = 0; c < 3; ++c) {
        double t = 0.0;
        for (int w = 0; w < end; ++w) t += transmittance[w] * response[c][w];
        d[c] = -std::log10(t / sum[c]) - base_density[c];
        if (!std::isfinite(d[c])) {
          char at[32];
          snprintf(at, sizeof at, "%.9g", film.log_exposure[i]);
          return why = std::string("the density that the print's layer ") + std::to_string(c) + " reads of " +
                       "film_model's neutral at log exposure " + at + " (its dye_density, neutral_dye_amounts and " +
                       "base_density) is not a finite number", false;
        }
      }
      for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
          ata[r * 3 + c] += a[r] * a[c];
          atd[r * 3 + c] += a[r] * d[c];
        }
      }
    }
  }
  double inverse[9], solved[9];
  if (!invert3(ata, inverse)) {
    return why = "film_model's neutral_dye_amounts between log exposure -1.5 and 1.0 do not determine the matrix (the "
                 "least squares is singular or not finite)", false;
  }
  multiply3(inverse, atd, solved);              // solved[k][c]: the weight of amount k in density c
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) q[r * 3 + c] = solved[c * 3 + r];
  }
  for (int k = 0; k < 9; ++k) {
    if (!std::isfinite(q[k])) return why = "the matrix from film_model's dye amounts is not finite", false;
  }
  return true;
}

}  // namespace

namespace {

// Whether a parsed JSON is a spektrafilm profile of a print material neg_process can print with: info.stage "printing",
// info.support paper or film (it picks the viewing light when info.viewing_illuminant names none), log_exposure
// ascending with one row of density_curves per value, each layer's curve rising with exposure, and each layer's
// log_sensitivity peaking within 6 (log10) of the most sensitive layer's. False with why in err. Only
// load_spektrafilm_print calls it, so one reader holds every rule.
bool check_spektrafilm_print(const nlohmann::json& j, std::string& err) {
  if (!j.is_object() || !j.contains("data") || !j["data"].is_object())
    return err = "not a spektrafilm profile (no data)", false;
  if (!j.contains("info") || !j["info"].is_object()) return err = "a spektrafilm profile without info", false;
  const nlohmann::json& info = j["info"];
  // A print material: spektrafilm also has camera films (stage "filming"), which would compute without complaint.
  const std::string stage = info.contains("stage") && info["stage"].is_string() ? info["stage"].get<std::string>() : "";
  if (stage != "printing") {
    return err = stage.empty() ? "a spektrafilm profile that does not say it is a print material (info.stage)"
                               : "a spektrafilm profile of a " + control_escaped(stage) +
                                     " stock, not of a print material",
           false;
  }
  // The viewing light comes from the support: D50 for a paper, D55 for a print film.
  const std::string support =
      info.contains("support") && info["support"].is_string() ? info["support"].get<std::string>() : "";
  if (support != "paper" && support != "film") {
    return err = "a spektrafilm print profile whose info.support is '" + control_escaped(support) +
                 "', not paper or film: the viewing light is chosen by it", false;
  }
  // The exposure axis the curves are judged against: ascending, one value per row of density_curves.
  const nlohmann::json& d = j["data"];
  if (!d.contains("density_curves") || !d["density_curves"].is_array() || d["density_curves"].size() < 2) {
    return err = "a spektrafilm print profile without density_curves", false;
  }
  std::vector<double> log_exposure;
  if (!d.contains("log_exposure") || !read_vector(d["log_exposure"], log_exposure) ||
      log_exposure.size() != d["density_curves"].size()) {
    return err = "log_exposure of the spektrafilm print profile is missing or not one value per row of "
                 "density_curves", false;
  }
  if (!std::is_sorted(log_exposure.begin(), log_exposure.end())) {
    return err = "log_exposure of the spektrafilm print profile is not in ascending order", false;
  }
  // Each layer's curve rises with exposure: by kMinCurveRise over the profile, and never more than kMaxCurveDip below
  // its highest value so far, which does not depend on how finely the curve is sampled. In spektrafilm's eight
  // published print profiles the largest step down is 0.00093 and the largest fall below the running maximum 0.0025,
  // where the print is at its minimum density.
  constexpr double kMinCurveRise = 0.5, kMaxCurveDip = 0.02;
  for (int c = 0; c < 3; ++c) {
    double first = 0.0, last = 0.0, highest = -INFINITY;
    for (size_t i = 0; i < d["density_curves"].size(); ++i) {
      const nlohmann::json& row = d["density_curves"][i];
      if (!row.is_array() || row.size() != 3 || !row[c].is_number() || !std::isfinite(row[c].get<double>())) {
        return err = "density_curves of the spektrafilm print profile has a missing value", false;
      }
      const double v = row[c].get<double>();
      if (i == 0) first = v;
      if (v < highest - kMaxCurveDip) {
        return err = "layer " + std::to_string(c) + "'s curve of the spektrafilm print profile falls with "
                     "exposure", false;
      }
      highest = std::max(highest, v);
      last = v;
    }
    if (!(last - first > kMinCurveRise)) {
      return err = "layer " + std::to_string(c) +
                   "'s curve of the spektrafilm print profile does not rise with exposure", false;
    }
  }
  // Each layer is sensitive somewhere: its peak log sensitivity within kMaxSensitivityGap (log10) of the most
  // sensitive layer's, so no layer of the print is blind to the printer's light. A row is read as the load reads it
  // (resample_column): the layer's column, whatever follows it.
  constexpr double kMaxSensitivityGap = 6.0;
  if (!d.contains("log_sensitivity") || !d["log_sensitivity"].is_array()) {
    return err = "a spektrafilm print profile without log_sensitivity", false;
  }
  double peak[3] = {-INFINITY, -INFINITY, -INFINITY};
  for (const nlohmann::json& row : d["log_sensitivity"]) {
    for (int c = 0; row.is_array() && c < (int)std::min<size_t>(3, row.size()); ++c) {
      if (row[c].is_number() && std::isfinite(row[c].get<double>())) peak[c] = std::max(peak[c], row[c].get<double>());
    }
  }
  const double best = std::max(peak[0], std::max(peak[1], peak[2]));
  for (int c = 0; c < 3; ++c) {
    if (!(peak[c] > best - kMaxSensitivityGap)) {
      return err = "layer " + std::to_string(c) + " of the spektrafilm print profile has no spectral "
                   "sensitivity", false;
    }
  }
  return true;
}

// info.<key> when it is a string, else fallback: spektrafilm writes nulls in info (target_print is null in all eight
// published print profiles), and json::value throws on a key that is there with another type.
std::string info_string(const nlohmann::json& info, const char* key, const std::string& fallback) {
  return info.contains(key) && info[key].is_string() ? info[key].get<std::string>() : fallback;
}

}  // namespace

bool load_spektrafilm_print(const std::string& json_text, const std::string& id, const ProfileBundle& bundle,
                            PrintMaterial& out, std::string& err) {
  const nlohmann::json j = nlohmann::json::parse(json_text, nullptr, false);
  if (j.is_discarded()) return err = "not a spektrafilm profile (not JSON)", false;
  if (!check_spektrafilm_print(j, err)) return false;
  const nlohmann::json& d = j["data"];
  const nlohmann::json& info = j["info"];
  PrintMaterial m;
  m.id = info_string(info, "stock", id);
  m.name = info_string(info, "name", m.id);
  // The viewing light: info.viewing_illuminant when the profile names one (D50, D55, D65 or K75P, the lights with a
  // table above), else D50 for a paper and D55 for a print film (info.support). The printer lamp: info.
  // reference_illuminant when named (TH-KG3), else a 3200 K blackbody. A light named with no table is refused, an
  // empty name too (a lamp is the blackbody only when the key is absent or not a string, as in the companion
  // application's printer_lamp).
  m.viewing_illuminant = info_string(info, "viewing_illuminant", info["support"] == "paper" ? "D50" : "D55");
  const double* light = m.viewing_illuminant == "D50"   ? kCieD50
                        : m.viewing_illuminant == "D55" ? kCieD55
                        : m.viewing_illuminant == "D65" ? kCieD65
                        : m.viewing_illuminant == "K75P" ? kinoton_75p_light().data()
                                                         : nullptr;
  if (!light) {
    err = "the spektrafilm print profile's info.viewing_illuminant is \"" + control_escaped(m.viewing_illuminant) +
          "\": neg_process takes D50, D55, D65 or K75P";
    return false;
  }
  const bool lamp_named = info.contains("reference_illuminant") && info["reference_illuminant"].is_string();
  const std::string lamp_name = info_string(info, "reference_illuminant", "");
  if (lamp_named && lamp_name != "TH-KG3") {
    err = "the spektrafilm print profile's info.reference_illuminant is \"" + control_escaped(lamp_name) +
          "\": neg_process takes TH-KG3";
    return false;
  }
  std::vector<double> w, sensitivity[3];
  bool ok = d.contains("wavelengths") && read_vector(d["wavelengths"], w) && w.size() >= 2 &&
            std::is_sorted(w.begin(), w.end()) && d.contains("log_sensitivity") && d.contains("channel_density") &&
            d.contains("base_density") && read_vector(d["log_exposure"], m.log_exposure) &&
            resample_column(d["base_density"], -1, w, true, 0.0, false, m.base);
  for (int c = 0; ok && c < 3; ++c) {
    // A layer's sensitivity where the profile has none is zero; its dye spectrum is held at the nearest value.
    ok = resample_column(d["log_sensitivity"], c, w, false, 0.0, true, sensitivity[c]) &&
         resample_column(d["channel_density"], c, w, true, 0.0, false, m.dye[c]);
    m.curves[c].resize(m.log_exposure.size());   // the check has read every value as a finite number
    for (size_t i = 0; i < m.log_exposure.size(); ++i) m.curves[c][i] = d["density_curves"][i][c].get<double>();
  }
  if (!ok) {
    err = "a field of the spektrafilm print profile is missing or malformed";
    return false;
  }
  // What the print's own density is read with: each layer's sensitivity under the printer lamp, TH-KG3 (th_kg3_lamp)
  // or, for a profile that names none, a 3200 K blackbody (planck_relative).
  std::vector<double> response[3];
  for (int c = 0; c < 3; ++c) {
    response[c].resize(kCieSamples);
    for (int i = 0; i < kCieSamples; ++i) {
      const double lamp = !lamp_name.empty() ? th_kg3_lamp()[i] : planck_relative(kCieFirstNm + i, 3200.0);
      response[c][i] = sensitivity[c][i] * lamp;
    }
    // 10^log_sensitivity times the lamp, and their sum, as doubles: a value above what a double holds has none.
    double sum = 0.0;
    for (int i = 0; i < kCieSamples; ++i) sum += response[c][i];
    if (!std::isfinite(sum)) {
      err = "layer " + std::to_string(c) + "'s log_sensitivity of the spektrafilm print profile gives a response "
            "under the printer lamp that is not a finite number";
      return false;
    }
  }
  // The observer under the viewing light, Y of the light 1; the print's white is the light itself.
  const double* cmf[3] = {kCieXBar, kCieYBar, kCieZBar};
  double light_y = 0.0;
  for (int i = 0; i < kCieSamples; ++i) light_y += light[i] * kCieYBar[i];
  for (int c = 0; c < 3; ++c) {
    m.observer[c].resize(kCieSamples);
    m.white[c] = 0.0;
    for (int i = 0; i < kCieSamples; ++i) {
      m.observer[c][i] = light[i] * cmf[c][i] / light_y;
      m.white[c] += m.observer[c][i];
    }
  }
  viewing_to_srgb(m.white, m.to_srgb);
  // aim: the exposure of each layer at which the print is an 18 % grey under its light, neutral against the paper's
  // white (print_paper_xyz), the white the print is shown relative to: Y 0.18 with the paper's chromaticity. Newton's
  // method on the three exposures, with the Jacobian by differences.
  double paper[3], grey[3];
  print_paper_xyz(m, paper);
  for (int c = 0; c < 3; ++c) grey[c] = 0.18 * paper[c] / paper[1];
  double e[3] = {0.0, 0.0, 0.0};
  for (int iteration = 0; iteration < 50; ++iteration) {
    double xyz[3], f[3], jac[9], inverse[9];
    exposure_to_xyz(m, e, xyz);
    double worst = 0.0;
    for (int c = 0; c < 3; ++c) {
      f[c] = xyz[c] - grey[c];
      worst = std::max(worst, std::fabs(f[c]));
    }
    if (worst < 1e-13) break;
    for (int k = 0; k < 3; ++k) {
      double moved[3] = {e[0], e[1], e[2]}, xyz2[3];
      moved[k] += 1e-4;
      exposure_to_xyz(m, moved, xyz2);
      for (int c = 0; c < 3; ++c) jac[c * 3 + k] = (xyz2[c] - xyz[c]) / 1e-4;
    }
    if (!invert3(jac, inverse)) {
      err = "the print's curves do not reach an 18 % grey";
      return false;
    }
    for (int k = 0; k < 3; ++k) e[k] -= inverse[k * 3] * f[0] + inverse[k * 3 + 1] * f[1] + inverse[k * 3 + 2] * f[2];
    // A step that is not a finite number has no exposure to read the curves at.
    if (!std::isfinite(e[0]) || !std::isfinite(e[1]) || !std::isfinite(e[2])) {
      err = "the print's curves do not reach an 18 % grey";
      return false;
    }
  }
  double check[3];
  exposure_to_xyz(m, e, check);
  for (int c = 0; c < 3; ++c) {
    if (!(std::fabs(check[c] - grey[c]) < 1e-6)) {
      err = "the print's curves do not reach an 18 % grey";
      return false;
    }
    m.aim[c] = e[c];
  }
  // The print matrix of each measure, for this bundle's film: Q inv(F), with any light_density_factors of the measure
  // undone on the light's channels (Q inv(F) + Q L diag(1 / alpha - 1) inv(L) inv(F) = Q L inv(M)) so that P M = Q L
  // for every measure and the bracket's uncalibrated APD slopes apply once.
  auto print_matrix = [](const double q[9], const DensityMatrix& dm, double p[9]) {
    double inv_f[9];
    if (!dm.present || !invert3(dm.film_to_measure, inv_f)) return false;
    multiply3(q, inv_f, p);
    const double* alpha = dm.light_density_factors;
    if (alpha[0] == 1.0 && alpha[1] == 1.0 && alpha[2] == 1.0) return true;
    double inv_l[9];
    if (!invert3(dm.light_to_film, inv_l)) return false;
    double ql[9], inv_lf[9], scaled[9], corr[9];
    multiply3(q, dm.light_to_film, ql);
    multiply3(inv_l, inv_f, inv_lf);
    for (int r = 0; r < 3; ++r) {
      const double d = 1.0 / alpha[r] - 1.0;
      for (int c = 0; c < 3; ++c) scaled[r * 3 + c] = d * inv_lf[r * 3 + c];
    }
    multiply3(ql, scaled, corr);
    for (int k = 0; k < 9; ++k) p[k] += corr[k];
    return true;
  };
  // A film_model that gives no finite matrix leaves the material without one, and why, which a print reports.
  double q[9];
  std::string why;
  if (bundle.film_model.present && !film_to_print_density(bundle.film_model, response, q, why)) {
    for (std::string& no : m.no_print_matrix) {
      no = "the profile bundle's film_model gives no print matrix on " + control_escaped(m.name) + ": " + why;
    }
  } else if (bundle.film_model.present) {
    for (int k = 0; k < kDensityMeasures; ++k) {
      PrintMaterial::ToPrint t;
      if (!print_matrix(q, bundle.density_matrix[k], t.m.data())) continue;
      if (!std::all_of(t.m.begin(), t.m.end(), [](double v) { return std::isfinite(v); })) {
        m.no_print_matrix[k] = "the print matrix on " + control_escaped(m.name) + " for " +
                               density_measure_key((DensityMeasure)k) +
                               " from the profile bundle's film_model and density matrix is not finite";
        continue;
      }
      t.film = bundle.film_model.name;
      m.to_print[k].push_back(t);
    }
  }
  m.kind = &paper_print_kind();
  out = std::move(m);
  return true;
}

// The paper whose printing density a table material reads on a white-light bundle (negicc.h: table_print_matrices).
constexpr const char* kTablePaperOnWhiteLight = "kodak_portra_endura";

// The SP-3000 looks' print matrices (negicc.h; sp3000_emulation.cc).
void table_print_matrices(const ProfileBundle& bundle, PrintMaterial& m) {
  if (bundle.film_model.present && bundle.input_space == InputSpace::kRec2020Linear) {
    // White light: the paper's print matrix Q L M^-1 for each measure, each row scaled by n_r = 1 / (Q L psi)_r so
    // that P M psi = (1, 1, 1). Q L psi is the row sum of the paper's APD matrix (M_apd psi = (1, 1, 1)). They depend
    // on the bundle alone: the first look loaded for the bundle computes them (ProfileBundle::table_paper); a bundle
    // moved from, which has none, computes them for this look alone.
    TablePaperMatrices own;
    TablePaperMatrices& w = bundle.table_paper ? *bundle.table_paper : own;
    std::call_once(w.computed, [&bundle, &w] {
      std::vector<PrintMaterial> papers = builtin_print_materials(&bundle, kTablePaperOnWhiteLight);
      const PrintMaterial* paper = papers.empty() ? nullptr : &papers.front();
      const PrintMaterial::ToPrint* p_apd =
          paper ? paper->to_print_for(kDensityApd, bundle.film_model.name) : nullptr;
      double n[3] = {0, 0, 0};
      std::string why;
      if (!paper) {
        why = std::string("the built-in print material ") + kTablePaperOnWhiteLight +
              ", whose printing density a table material reads on white light, cannot be read";
      } else if (!p_apd) {
        const std::string& no = paper->no_print_matrix[kDensityApd];
        why = std::string("the built-in print material ") + kTablePaperOnWhiteLight + " has no APD print matrix" +
              (no.empty() ? std::string() : ": " + no);
      } else {
        for (int r = 0; r < 3; ++r) n[r] = 1.0 / (p_apd->m[r * 3] + p_apd->m[r * 3 + 1] + p_apd->m[r * 3 + 2]);
        if (!std::all_of(n, n + 3, [](double v) { return std::isfinite(v) && v > 0.0; })) {
          why = std::string("a row of the APD print matrix of ") + kTablePaperOnWhiteLight +
                " does not sum to a finite number above 0";
        }
      }
      for (int k = 0; k < kDensityMeasures; ++k) {
        if (!why.empty()) {
          w.no_matrix[k] = why;
          continue;
        }
        const PrintMaterial::ToPrint* p = paper->to_print_for(k, bundle.film_model.name);
        if (!p) {
          w.no_matrix[k] = paper->no_print_matrix[k];
          continue;
        }
        for (int r = 0; r < 3; ++r)
          for (int c = 0; c < 3; ++c) w.m[k][r * 3 + c] = n[r] * p->m[r * 3 + c];
        // A row scaled past what a double holds: the measure has no matrix.
        if (!std::all_of(w.m[k].begin(), w.m[k].end(), [](double v) { return std::isfinite(v); })) {
          w.no_matrix[k] = std::string("the print matrix of ") + kTablePaperOnWhiteLight + " for " +
                           density_measure_key((DensityMeasure)k) +
                           ", each row scaled so that a grey prints grey, is not finite";
          continue;
        }
        w.present[k] = true;
      }
    });
    for (int k = 0; k < kDensityMeasures; ++k) {
      if (!w.present[k]) {
        if (!w.no_matrix[k].empty()) m.no_print_matrix[k] = w.no_matrix[k];
        continue;
      }
      PrintMaterial::ToPrint t;
      t.m = w.m[k];
      t.film = bundle.film_model.name;
      m.to_print[k].push_back(t);
    }
    return;
  }
  if (bundle.film_model.present) {
    const DensityMatrix& apd = bundle.density_matrix[kDensityApd];
    double inv_apd[9], psi[3] = {0, 0, 0};
    std::string why;
    if (!apd.present) {
      why = "the profile bundle has no APD matrix, which the print matrix of a table material is computed from";
    } else if (!invert3(apd.m, inv_apd)) {
      why = "the profile bundle's APD matrix cannot be inverted (the print matrix of a table material is computed "
            "from its inverse)";
    } else {
      for (int r = 0; r < 3; ++r) psi[r] = inv_apd[r * 3] + inv_apd[r * 3 + 1] + inv_apd[r * 3 + 2];
      if (!std::all_of(psi, psi + 3, [](double v) { return std::isfinite(v) && v > 0.0; })) {
        why = "the profile bundle's APD matrix gives a psi = M^-1 (1, 1, 1) with a component that is not a finite "
              "number above 0";
      }
    }
    for (int k = 0; k < kDensityMeasures; ++k) {
      if (!why.empty()) {
        m.no_print_matrix[k] = why;
        continue;
      }
      const DensityMatrix& dm = bundle.density_matrix[k];
      double inv[9];
      if (!dm.present) continue;
      if (!invert3(dm.m, inv)) {
        m.no_print_matrix[k] = "the profile bundle's " + std::string(density_measure_key((DensityMeasure)k)) +
                               " matrix cannot be inverted (the print matrix of a table material is computed "
                               "from its inverse)";
        continue;
      }
      PrintMaterial::ToPrint t;
      for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) t.m[r * 3 + c] = inv[r * 3 + c] / psi[r];
      if (!std::all_of(t.m.begin(), t.m.end(), [](double v) { return std::isfinite(v); })) {
        m.no_print_matrix[k] = "the print matrix on " + m.name + " for " + density_measure_key((DensityMeasure)k) +
                               " from the profile bundle's density matrix is not finite";
        continue;
      }
      t.film = bundle.film_model.name;
      m.to_print[k].push_back(t);
    }
  }
}

namespace {

// The spektrafilm print profile file last read in this process, and only that one, so a long-running process holds at
// most one file: its path, size and modification time as read, and its text. A run reads a --print file at option
// time, for the print profiles and for a density file's CLF: a path whose size and time are unchanged is not opened
// again (read_print_file).
struct LastPrintFile {
  std::string path;
  uintmax_t size = 0;
  std::filesystem::file_time_type mtime{};
  std::string text;
};
std::mutex last_print_file_mutex;
LastPrintFile last_print_file;

}  // namespace

bool is_print_file(const std::string& name) {
  return name.find_first_of("/\\") != std::string::npos ||
         (name.size() > 5 && name.substr(name.size() - 5) == ".json");
}

namespace {

const char* const kSpektrafilmDir = "3rd_party/spektrafilm/profiles/";

// A built-in spektrafilm print material's file (PrintKind::built_in_file).
std::string spektrafilm_file(const std::string& id) { return kSpektrafilmDir + id + ".json"; }

}  // namespace

// Defined by bin_out/print_data.S, which the Makefile writes; it passes the symbol names as PRINT_EMBED_TABLE and
// PRINT_EMBED_COUNT.
#if !defined(PRINT_EMBED_TABLE) || !defined(PRINT_EMBED_COUNT)
#error Build with -DPRINT_EMBED_TABLE=... -DPRINT_EMBED_COUNT=... (see the Makefile)
#endif
extern "C" const EmbeddedFile PRINT_EMBED_TABLE[];
extern "C" const uint64_t PRINT_EMBED_COUNT;

std::vector<EmbeddedFile> print_data_files() {
  return std::vector<EmbeddedFile>(PRINT_EMBED_TABLE, PRINT_EMBED_TABLE + PRINT_EMBED_COUNT);
}

std::vector<PrintMaterial> builtin_print_materials(const ProfileBundle* bundle, const std::string& id) {
  static const ProfileBundle no_bundle;
  const std::string folder = kSpektrafilmDir;
  std::vector<PrintMaterial> out;
  for (const EmbeddedFile& file : print_data_files()) {
    const std::string name = file.name;
    if (name.rfind(folder, 0) != 0 || name.size() < folder.size() + 6 || name.substr(name.size() - 5) != ".json") {
      continue;
    }
    if (!id.empty() && name != spektrafilm_file(id)) continue;
    PrintMaterial material;
    std::string err;
    if (!load_spektrafilm_print(std::string((const char*)file.data, file.size),
                                name.substr(folder.size(), name.size() - folder.size() - 5),
                                bundle ? *bundle : no_bundle, material, err)) {
      // Looked up by id, a file that cannot be read is left out quietly: the refusal's listing (load_print_material)
      // reads every file after a miss and warns of it there, once.
      if (id.empty()) log_warn("Print profile %s cannot be read: %s\n", name.c_str(), err.c_str());
      continue;
    }
    out.push_back(std::move(material));
  }
  return out;
}

// ---- Print settings (negicc.h: PrintKey, PrintKind) -----------------------------------------------------------------

namespace {

// The CLF's description of a spektrafilm print material's tables.
std::string spektrafilm_clf_tables(const PrintMaterial&) {
  return "The 1D and 3D tables are derived by neg_process from the print profile of this material in spektrafilm "
         "(Andrea Volpato, https://github.com/andreavolpato/spektrafilm): its curve per layer resampled, and its dye "
         "spectra computed into colours. CC BY-SA 4.0, "
         "https://github.com/andreavolpato/spektrafilm/blob/main/SPEKTRAFILM_LICENSE.txt. The matrices are computed by "
         "neg_process and are not spektrafilm's data. A model, not compared with a real print.";
}

// A key's value as the sidecar and the cli_equivalent write it: a whole number as an integer, another %.9g.
std::string key_value_text(const PrintKey& key, double v) {
  char buf[64];
  if (key.whole) snprintf(buf, sizeof buf, "%lld", (long long)v);
  else snprintf(buf, sizeof buf, "%.9g", v);
  return buf;
}

// A key's range, as --help and the refusals say it.
std::string key_range_text(const PrintKey& key) {
  char buf[128];
  snprintf(buf, sizeof buf, "%s from %g to %g", key.whole ? "a whole number" : "a number", key.lo, key.hi);
  return buf;
}

// A setting's value as a --print value gives it: a finite number written out in full (strtod's whole text, without
// leading space and not hexadecimal). -0 is 0. False when the text is not one.
bool print_number(const std::string& text, double& v) {
  if (text.empty() || std::isspace((unsigned char)text[0]) || text.find_first_of("xXpP") != std::string::npos) {
    return false;
  }
  char* end = nullptr;
  v = std::strtod(text.c_str(), &end);
  if (!end || *end != '\0' || !std::isfinite(v)) return false;
  v += 0.0;   // -0 + 0 is 0
  return true;
}

// The settings of a choice for a kind: each given key looked up in the kind's keys, the rest at their fallbacks, in
// the kind's key order (apply_print_settings). False with why in err, naming the material id.
bool print_setting_values(const PrintChoice& choice, const PrintKind& kind, const std::string& id,
                          std::vector<double>& values, std::string& err) {
  const std::vector<PrintKey>& keys = kind.keys;
  values.clear();
  for (const PrintKey& key : keys) values.push_back(key.fallback);
  std::vector<bool> given(keys.size(), false);
  for (const auto& kv : choice.given) {
    size_t k = 0;
    while (k < keys.size() && kv.first != keys[k].name) ++k;
    if (k == keys.size()) {
      std::string names;
      for (const PrintKey& key : keys) names += (names.empty() ? "" : ", ") + std::string(key.name);
      return err = control_escaped(id) + " takes no key \"" + control_escaped(kv.first) + "\" (its keys: " +
                   (names.empty() ? "none" : names) + ")", false;
    }
    if (given[k]) return err = control_escaped(id) + ": \"" + control_escaped(kv.first) + "\" is given twice", false;
    double v = 0.0;
    if (!print_number(kv.second, v)) {
      return err = control_escaped(id) + ": the value of " + kv.first + ", \"" + control_escaped(kv.second) +
                   "\", is not a number", false;
    }
    if (!(v >= keys[k].lo && v <= keys[k].hi) || (keys[k].whole && v != std::floor(v))) {
      return err = control_escaped(id) + ": " + keys[k].name + " is " + key_range_text(keys[k]) + " (given " +
                   control_escaped(kv.second) + ")", false;
    }
    values[k] = v;
    given[k] = true;
  }
  return true;
}

}  // namespace

const PrintKind& paper_print_kind() {
  static const PrintKind kind{
      "spektrafilm print material (built in, or a spektrafilm print profile given by its path)",
      {{"pre_flash", false, 0.0, kMaxPrintPreflash, 0.0,
        "a uniform exposure on the print material before the picture, as a fraction of the exposure that prints its "
        "18 % grey: it softens the highlights and lowers the paper's white a little, and the print's search measures "
        "its A with the flash in",
        apply_print_preflash}},
      builtin_print_materials,
      spektrafilm_file,
      nullptr,
      "spektrafilm",
      kPrintIccCopyright,
      spektrafilm_clf_tables};
  return kind;
}

// A new kind: its source file in the Makefile's sources, its declaration in negicc.h and one entry here; its built-in
// ids neither end in .json nor hold a slash or a backslash (is_print_file would read them as a path).
const std::vector<const PrintKind*>& print_kinds() {
  static const std::vector<const PrintKind*> kinds{&paper_print_kind(), &sp3000_print_kind()};
  return kinds;
}

bool split_print_value(const std::string& value, PrintChoice& out, std::string& err) {
  out = PrintChoice{};
  if (value.empty()) return err = "no print material", false;
  // A value that names an existing file is that file, with no settings, whatever it holds: a value is a file by the
  // one rule load_print_material reads a file by (is_print_file), and then the file must exist. A path that cannot be
  // looked at for another reason than its absence is refused with the reason.
  bool whole = value.find(',') == std::string::npos;
  if (!whole && is_print_file(value)) {
    std::error_code ec;
    whole = std::filesystem::is_regular_file(value, ec);
    if (ec && ec != std::errc::no_such_file_or_directory && ec != std::errc::not_a_directory) {
      return err = "\"" + control_escaped(value) + "\" cannot be looked at: " + ec.message(), false;
    }
  }
  if (whole) {
    out.material = value;
    return true;
  }
  size_t at = value.find(',');
  out.material = value.substr(0, at);
  if (out.material.empty()) return err = "no print material before the first comma", false;
  while (at != std::string::npos) {
    const size_t next = value.find(',', at + 1);
    const std::string part = value.substr(at + 1, next == std::string::npos ? std::string::npos : next - at - 1);
    const size_t eq = part.find('=');
    if (eq == std::string::npos) {
      return err = "\"" + control_escaped(part) +
                   "\" is not key=value (a path that holds a comma takes no settings: it is read as a path only when "
                   "it is the whole value, and a path has a slash or ends in .json)", false;
    }
    const std::string key = part.substr(0, eq), text = part.substr(eq + 1);
    if (key.empty()) return err = "\"" + control_escaped(part) + "\" has no key before =", false;
    if (text.empty()) return err = "\"" + control_escaped(part) + "\" has no value after =", false;
    double v = 0.0;
    if (!print_number(text, v)) {
      return err = "the value of " + control_escaped(key) + ", \"" + control_escaped(text) + "\", is not a number",
             false;
    }
    out.given.emplace_back(key, text);
    at = next;
  }
  return true;
}

bool apply_print_settings(const PrintChoice& choice, PrintMaterial& m, std::string& err) {
  if (!m.kind) return err = control_escaped(m.id) + " has no kind of print material", false;
  const std::vector<PrintKey>& keys = m.kind->keys;
  std::vector<double> values;
  if (!print_setting_values(choice, *m.kind, m.id, values, err)) return false;
  m.settings = values;
  for (size_t k = 0; k < keys.size(); ++k)
    if (keys[k].apply) keys[k].apply(m, values[k]);
  if (m.kind->build) m.kind->build(m);
  return true;
}

bool load_print_material(const PrintChoice& choice, const ProfileBundle& bundle, PrintMaterial& out,
                         std::string& err, std::string* file_sha256) {
  const std::string& name = choice.material;
  PrintMaterial m;
  bool found = false;
  std::string sha;
  if (is_print_file(name)) {
    std::string text, stem;
    if (!read_print_file(name, text, stem, err) || !load_spektrafilm_print(text, stem, bundle, m, err)) return false;
    if (file_sha256) sha = picosha2::hash256_hex_string(text);
    found = true;
  } else {
    // Each kind reads only the material named; the others are read only to list them when none has it.
    for (const PrintKind* kind : print_kinds()) {
      for (PrintMaterial& b : kind->built_in(&bundle, name)) {
        if (!found && b.id == name) {
          m = std::move(b);
          found = true;
        }
      }
    }
    if (!found) {
      std::string names;
      for (const PrintKind* kind : print_kinds())
        for (const PrintMaterial& b : kind->built_in(&bundle, "")) names += " " + b.id;
      return err = "no such print material (built in:" + names + "; or the path of a spektrafilm print profile)",
             false;
    }
  }
  if (!apply_print_settings(choice, m, err)) return false;
  out = std::move(m);
  if (file_sha256) *file_sha256 = sha;
  return true;
}

bool same_print_value(const std::string& recorded, const std::string& value) {
  if (recorded == value) return true;
  PrintChoice a, b;
  std::string err;
  if (!split_print_value(recorded, a, err) || !split_print_value(value, b, err)) return false;
  // The material: the same file, or the same built-in id.
  const bool file = is_print_file(b.material);
  if (is_print_file(a.material) != file ||
      (file ? !paths_match(a.material, b.material) : a.material != b.material)) {
    return false;
  }
  // Its kind's keys: a file is a spektrafilm print material; a built-in id is looked up in each kind.
  const PrintKind* kind = file ? &paper_print_kind() : nullptr;
  for (const PrintKind* k : print_kinds())
    if (!kind && !k->built_in(nullptr, b.material).empty()) kind = k;
  std::vector<double> va, vb;
  return kind && print_setting_values(a, *kind, a.material, va, err) &&
         print_setting_values(b, *kind, b.material, vb, err) && va == vb;
}

std::string print_settings_help() {
  std::string s = "Settings follow the material in the same value, as key=value separated by commas (--print "
                  "<material>,<key>=<value>,...); each kind of print material takes its own keys.";
  for (const PrintKind* kind : print_kinds()) {
    s += std::string(" A ") + kind->name + " takes:";
    for (size_t k = 0; k < kind->keys.size(); ++k) {
      const PrintKey& key = kind->keys[k];
      s += std::string(k ? ";" : "") + " " + key.name + ", " + key_range_text(key) + " (default " +
           key_value_text(key, key.fallback) + "): " + key.help;
    }
    s += ".";
  }
  s += " A value that names an existing file is that file, with no settings; otherwise the material is the text "
       "before the first comma, so a path that holds a comma takes no settings. A file is given by its path (one with "
       "a slash) or by a name ending in .json.";
  return s;
}

std::string print_settings_record(const PrintMaterial& m) {
  std::string s = "{";
  if (m.kind && m.settings.size() == m.kind->keys.size()) {
    for (size_t k = 0; k < m.settings.size(); ++k) {
      s += (k ? ", \"" : "\"") + std::string(m.kind->keys[k].name) + "\": " +
           key_value_text(m.kind->keys[k], m.settings[k]);
    }
  }
  return s + "}";
}

std::string print_settings_value(const PrintChoice& choice, const PrintMaterial& m) {
  std::string s = choice.material;
  if (m.kind && m.settings.size() == m.kind->keys.size()) {
    for (size_t k = 0; k < m.settings.size(); ++k) {
      const PrintKey& key = m.kind->keys[k];
      if (m.settings[k] != key.fallback) s += "," + std::string(key.name) + "=" + key_value_text(key, m.settings[k]);
    }
  }
  return s;
}

bool read_print_file(const std::string& path, std::string& text, std::string& stem, std::string& err) {
  const size_t slash = path.find_last_of("/\\");
  stem = slash == std::string::npos ? path : path.substr(slash + 1);
  if (stem.size() > 5 && stem.substr(stem.size() - 5) == ".json") stem.resize(stem.size() - 5);
  // The file last read, unchanged since (its size and modification time): its text, not read again.
  std::error_code ec_size, ec_time;
  const uintmax_t size = std::filesystem::file_size(path, ec_size);
  const std::filesystem::file_time_type mtime = std::filesystem::last_write_time(path, ec_time);
  const bool stat_ok = !ec_size && !ec_time;
  {
    std::lock_guard<std::mutex> lock(last_print_file_mutex);
    if (stat_ok && last_print_file.path == path && last_print_file.size == size && last_print_file.mtime == mtime) {
      text = last_print_file.text;
      return true;
    }
  }
  std::ifstream file(path, std::ios::binary);
  if (!file) return err = "cannot be read", false;
  std::stringstream buffer;
  buffer << file.rdbuf();
  if (file.bad()) return err = "cannot be read", false;
  text = buffer.str();
  if (stat_ok && text.size() == size) {
    std::lock_guard<std::mutex> lock(last_print_file_mutex);
    last_print_file.path = path;
    last_print_file.size = size;
    last_print_file.mtime = mtime;
    last_print_file.text = text;
  }
  return true;
}

void apply_print_preflash(PrintMaterial& m, double f) {
  if (!(f > 0.0)) return;
  // The flashed log exposure log10(10^x + f 10^aim), in linear exposure where its powers of ten are normal doubles
  // (every built-in material). Where one is not (10^x or f 10^aim past 10^308, or below the smallest normal double),
  // in logs instead: max(x, lf) + log10(1 + 10^-|x - lf|), lf = aim + log10 f, which is finite for every finite x and
  // aim.
  for (int c = 0; c < 3; ++c) {
    const double flash = f * std::pow(10.0, m.aim[c]);
    const double lf = m.aim[c] + std::log10(f);
    std::vector<double> flashed(m.log_exposure.size());
    for (size_t i = 0; i < m.log_exposure.size(); ++i) {
      const double x = m.log_exposure[i], linear = std::pow(10.0, x);
      const double flashed_x = std::isnormal(linear) && std::isnormal(flash) && std::isfinite(linear + flash)
                                   ? std::log10(linear + flash)
                                   : std::max(x, lf) + std::log10(1.0 + std::pow(10.0, -std::fabs(x - lf)));
      flashed[i] = interp(m.log_exposure, m.curves[c], flashed_x);
    }
    m.curves[c] = std::move(flashed);
  }
}

// ---- The density file's print CLF (DESIGN.md 5.9) -------------------------------------------------------------------

std::string print_clf_nodes(const PrintMaterial& m, int curve_points, int cube) {
  char buf[256];
  std::string s;
  s.reserve((size_t)cube * cube * cube * 40 + (size_t)curve_points * 40 + 4096);
  // log E = aim - (D - grey)
  s += "  <Matrix inBitDepth=\"32f\" outBitDepth=\"32f\">\n    <Array dim=\"3 4\">\n";
  for (int i = 0; i < 3; ++i) {
    snprintf(buf, sizeof buf, "      %d %d %d %.10g\n", i == 0 ? -1 : 0, i == 1 ? -1 : 0, i == 2 ? -1 : 0,
             m.aim[i] + m.grey_density);
    s += buf;
  }
  s += "    </Array>\n  </Matrix>\n";
  // Every value written is a finite number, or there is no CLF (an empty text): the exposure range, the curves' scale
  // and the cube.
  const double lo = m.log_exposure.front(), hi = m.log_exposure.back();
  if (!std::isfinite(hi - lo)) return {};
  snprintf(buf, sizeof buf,
           "  <Range inBitDepth=\"32f\" outBitDepth=\"32f\">\n    <minInValue>%.10g</minInValue>\n"
           "    <maxInValue>%.10g</maxInValue>\n    <minOutValue>0</minOutValue>\n    <maxOutValue>1</maxOutValue>\n"
           "  </Range>\n",
           lo, hi);
  s += buf;
  snprintf(buf, sizeof buf, "  <LUT1D inBitDepth=\"32f\" outBitDepth=\"32f\" interpolation=\"linear\">\n"
                            "    <Array dim=\"%d 3\">\n", curve_points);
  s += buf;
  double top = 0.0;
  for (int c = 0; c < 3; ++c) top = std::max(top, *std::max_element(m.curves[c].begin(), m.curves[c].end()));
  top = std::ceil(top * 10.0) / 10.0;
  if (!std::isfinite(top) || !std::isfinite(1.0 / top)) return {};
  for (int i = 0; i < curve_points; ++i) {
    const double x = lo + (hi - lo) * i / (curve_points - 1);
    snprintf(buf, sizeof buf, "      %.6g %.6g %.6g\n", interp(m.log_exposure, m.curves[0], x),
             interp(m.log_exposure, m.curves[1], x), interp(m.log_exposure, m.curves[2], x));
    s += buf;
  }
  s += "    </Array>\n  </LUT1D>\n";
  snprintf(buf, sizeof buf, "  <Matrix inBitDepth=\"32f\" outBitDepth=\"32f\">\n    <Array dim=\"3 3\">\n"
                            "      %.10g 0 0\n      0 %.10g 0\n      0 0 %.10g\n    </Array>\n  </Matrix>\n",
           1.0 / top, 1.0 / top, 1.0 / top);
  s += buf;
  snprintf(buf, sizeof buf, "  <LUT3D inBitDepth=\"32f\" outBitDepth=\"32f\" interpolation=\"tetrahedral\">\n"
                            "    <Array dim=\"%d %d %d 3\">\n", cube, cube, cube);
  s += buf;
  // The cube: dye amounts 0..top on each axis, blue changing fastest, to linear sRGB, relative to the paper's white:
  // each of X, Y and Z scaled by the viewing light's over the paper's (the ICC's media-relative colorimetry), so the
  // paper renders at the display's white, as the print ICC's picture does (pipeline.cc: the print's white).
  double paper[3], rel[3];
  print_paper_xyz(m, paper);
  for (int c = 0; c < 3; ++c) rel[c] = m.white[c] / paper[c];
  const size_t points = (size_t)cube * cube * cube;
  std::vector<double> rgb(points * 3);
  #pragma omp parallel for schedule(static)
  for (long long idx = 0; idx < (long long)points; ++idx) {
    const int b = (int)(idx % cube), g = (int)((idx / cube) % cube), r = (int)(idx / ((long long)cube * cube));
    const double amount[3] = {top * r / (cube - 1), top * g / (cube - 1), top * b / (cube - 1)};
    double xyz[3];
    amounts_to_xyz(m, amount, xyz);
    for (int c = 0; c < 3; ++c) xyz[c] *= rel[c];
    for (int c = 0; c < 3; ++c) {
      rgb[idx * 3 + c] = m.to_srgb[c * 3] * xyz[0] + m.to_srgb[c * 3 + 1] * xyz[1] + m.to_srgb[c * 3 + 2] * xyz[2];
    }
  }
  if (!std::all_of(rgb.begin(), rgb.end(), [](double v) { return std::isfinite(v); })) return {};
  for (size_t idx = 0; idx < points; ++idx) {
    snprintf(buf, sizeof buf, "      %.6g %.6g %.6g\n", rgb[idx * 3], rgb[idx * 3 + 1], rgb[idx * 3 + 2]);
    s += buf;
  }
  s += "    </Array>\n  </LUT3D>\n";
  // monCurveRev with exponent 2.4 and offset 0.055: the sRGB encoding (IEC 61966-2-1) as the Academy's Common LUT
  // Format v3.0 Exponent element writes it.
  s += "  <Exponent inBitDepth=\"32f\" outBitDepth=\"32f\" style=\"monCurveRev\">\n"
       "    <ExponentParams exponent=\"2.4\" offset=\"0.055\" />\n  </Exponent>\n";
  return s;
}

bool frame_print(const DensityRecord& rec, const PrintMaterial& material, FramePrint& out, std::string& err) {
  if (!rec.bundle || !rec.matrix) return err = "no bundle", false;
  const ProfileBundle& bundle = *rec.bundle;
  // The film model the bundle's density matrices were fitted on names the material's matrix for this film.
  const nlohmann::json fit_record = nlohmann::json::parse(bundle.density_fit_json, nullptr, false);
  const std::string film = fit_record.is_object() ? fit_record.value("film_dye_spectra", std::string()) : std::string();
  const PrintMaterial::ToPrint* to_print = material.to_print_for((int)rec.measure, film);
  if (!to_print) {
    const std::string& why = material.no_print_matrix[(int)rec.measure];
    return err = why.empty() ? "no print matrix for this measure and this film" : why, false;
  }
  if (bundle.targets.empty()) return err = "the bundle has no brackets", false;
  FramePrint p;
  p.id = material.id;
  p.name = material.name;
  p.grey_density = material.grey_density;
  p.own_greys = material.table_n > 0;
  p.tables = material.kind ? material.kind->clf_tables(material) : std::string();
  for (int k = 0; k < 9; ++k) p.to_print[k] = to_print->m[k];
  p.to_print_for = to_print->film;
  // The frame's bracket and exposure: the search's, else the middle bracket at its own exposure. A material with its
  // own print search (a density run with --print, on either light) takes that search's A, E and gains (below).
  p.searched = rec.has_balance && rec.balance_e > 0.0;
  p.bracket = p.searched ? rec.balance_target : bundle.targets[bundle.targets.size() / 2].name;
  p.exposure = p.searched ? rec.balance_e : 1.0;
  const std::optional<DensityRecord::PrintSearch>& own = rec.print_search;
  const bool by_print = own.has_value() && bundle.grey_balance.present && bundle.density_matrix[kDensityApd].present;
  if (by_print) {
    p.searched = true;
    p.print_searched = true;
    p.bracket = own->bracket;
    p.exposure = own->e;
    p.a = own->a;
    p.gain_g = own->g;
    p.gain_b = own->b;
    p.converged = own->converged;
    p.steps = own->steps;
    for (int c = 0; c < 3; ++c) p.last_move[c] = own->last_move[c];
    p.above_knee = own->above_knee;
    for (int c = 0; c < 3; ++c) p.past_knee[c] = own->past_knee[c], p.past_cut[c] = own->past_cut[c];
    p.stopped_by = own->stopped_by;
    p.gains_held = own->gains_held;
    p.a0 = own->a0;
    p.target_l = own->target_l;
    for (int c = 0; c < 3; ++c) {
      p.above_white[c] = own->above_white[c];
      p.at_white[c] = own->at_white[c];
    }
    p.knobs = own->knobs;
    p.knobs_limited = own->knobs_limited;
    p.knob_base_a = own->knob_base_a;
    p.knob_base_g = own->knob_base_g;
    p.knob_base_b = own->knob_base_b;
    for (int c = 0; c < 3; ++c) p.knob_grey_lab[c] = own->knob_grey_lab[c];
    for (int c = 0; c < 3; ++c) p.knob_given[c] = own->knob_given[c];
  }
  const DensityBracket* bracket = nullptr;
  for (const DensityBracket& b : bundle.density_brackets) {
    if (b.name == p.bracket) bracket = &b;
  }
  if (!bracket) {
    return err = "the bundle has no density_matrices.brackets entry for " + control_escaped(p.bracket) +
                 ": rebuild it with the profile-building tools", false;
  }
  // The exposure E multiplies the light's channels before the bracket's profile reads them: the film that the
  // profile reads as its mid grey is denser by log10(E) in every light channel, through the measure's matrix.
  // A bundle with the film's grey balance curve: the mid grey and the slopes are the curve's, as in its
  // print ICC.
  const double* m = rec.matrix->m;
  const double shift = std::log10(p.exposure);
  double light[3] = {bracket->grey_light[0], bracket->grey_light[1], bracket->grey_light[2]};
  for (int c = 0; c < 3; ++c) p.slopes[c] = bracket->slopes[c];
  if (by_print) {
    // The print at its own search's mid grey A, as the picture conversion renders it: the curve's grey and tangent at
    // A, and the brackets' tilt at A (print_tilt_at: linear in A between the two brackets around it).
    curve_grey_at(bundle, p.a, light);
    curve_slopes_at(bundle, p.a, p.slopes);
    double t[3];
    print_tilt_at(bundle, p.a, t);
    for (int c = 0; c < 3; ++c) p.slopes[c] *= 1.0 + t[c];
    p.from_curve = true;
    // The CLF's grey balance curve node prints through the material's APD matrix, as the picture does.
    const PrintMaterial::ToPrint* apd = material.to_print_for(kDensityApd, film);
    if (!apd) return err = "no print matrix for APD and this film", false;
    for (int k = 0; k < 9; ++k) p.to_print_apd[k] = apd->m[k];
  } else if (bundle.grey_balance.present && bundle.density_matrix[kDensityApd].present) {
    curve_grey(bundle, *bracket, light);
    curve_slopes(bundle, *bracket, p.slopes);
    // The bracket's tilt relative to the curve, as its print ICC's curves take it: (G_c - A_mid)(1 + t_c) has the
    // slope (1 + t_c) times the curve's at the mid grey.
    for (int c = 0; c < 3; ++c) p.slopes[c] *= 1.0 + bracket->tilt[c];
    p.from_curve = true;
  } else if (!bracket->has_slopes) {
    return err = "the bundle has neither grey_balance_curves nor slopes for " + control_escaped(p.bracket) +
                 ": rebuild it with the profile-building tools", false;
  }
  for (int c = 0; c < 3; ++c) {
    p.grey[c] = 0.0;
    for (int k = 0; k < 3; ++k) p.grey[c] += m[c * 3 + k] * (light[k] + shift);
  }
  out = p;
  return true;
}

// The density offsets bal the print CLF applies for the frame's colour balance, level included (the zero-sum offsets
// plus the mean taken out of them): from the material's own print search's gains when it has one, else from the
// picture conversion's search. False when there is no balance (bal is then zero).
static bool print_balance(const DensityRecord& rec, const FramePrint& print, double bal[3]) {
  DensityRecord own = rec;   // the material's own print search: its gains in place of the picture conversion's
  if (print.print_searched) {
    own.has_balance = true;
    own.balance_e = print.exposure;
    own.balance_g = print.gain_g;
    own.balance_b = print.gain_b;
  }
  double mean = 0.0;
  const bool balanced = density_balance_offset(own, bal, &mean);
  for (int c = 0; c < 3; ++c) bal[c] += mean;
  return balanced;
}

// A material with its own print search: the two nodes before the CLF's first matrix, and that matrix's numbers (a, b)
// on their output, so the CLF prints a grey of the film as the picture does all along the film's grey balance curve
// (bracket_print_curves, without the knee, the Paper_c step and n0's table):
//   1. Matrix "light density": the file's code x to each light channel's density as the print's curves read it,
//      d_c = (M_m^-1 D)_c - log10 E - log10 gain_c (D the measure's density, M_m the measure's matrix; E and the gains
//      the print search's), scaled from the curve's range [start, start + step (n - 1)] onto the LUT1D's [0, 1].
//   2. LUT1D "grey balance curve", 4096 points on that range: alpha_c = (G_c(d_c) - A)(1 + t_c(A)). Outside the range
//      the LUT1D holds its end values, as on_grid does for the picture's curves.
//   3. The frame's matrix on alpha: printing density = grey_density + P M_a (psi alpha), M_a the bundle's APD matrix,
//      P the material's APD print matrix, psi = M_a^-1 (1, 1, 1): its slope form with slopes 1 and grey 0.
// Empty when M_m or M_a cannot be inverted.
static std::string print_curve_nodes(const DensityRecord& rec, const FramePrint& print, double a[9], double b[3]) {
  const ProfileBundle& bundle = *rec.bundle;
  const GreyBalanceCurves& g = bundle.grey_balance;
  const DensityEncoding& e = rec.encoding;
  const double max_code = (double)e.max_code();
  size_t n = g.apd[0].size();
  for (int c = 1; c < 3; ++c) n = std::min(n, g.apd[c].size());
  const double lo = g.start, hi = g.start + g.step * (double)(n - 1), span = hi - lo;
  const double gains[3] = {1.0, print.gain_g, print.gain_b};
  // 1. code -> light density, scaled.
  double minv[9], m1[9], b1[3];
  if (!invert3(rec.matrix->m, minv)) return {};
  for (int c = 0; c < 3; ++c) {
    double off = -std::log10(print.exposure) - std::log10(gains[c]);
    for (int j = 0; j < 3; ++j) {
      m1[c * 3 + j] = minv[c * 3 + j] * max_code / (e.scale * e.k[j]) / span;
      off -= minv[c * 3 + j] * e.offset / (e.scale * e.k[j]);
    }
    b1[c] = (off - lo) / span;
  }
  // 2. the curve.
  double t[3];
  print_tilt_at(bundle, print.a, t);
  const int points = kPrintIccPoints;
  std::vector<double> lut((size_t)points * 3);
  for (int i = 0; i < points; ++i) {
    const double d = lo + span * (double)i / (points - 1);
    for (int c = 0; c < 3; ++c) lut[(size_t)i * 3 + c] = (on_grid(g.apd[c], g.start, g.step, d) - print.a) * (1.0 + t[c]);
  }
  // 3. the first matrix on alpha.
  const double* mapd = bundle.density_matrix[kDensityApd].m;
  double mi[9], w[3];
  if (!invert3(mapd, mi)) return {};
  for (int r = 0; r < 3; ++r) w[r] = mi[r * 3] + mi[r * 3 + 1] + mi[r * 3 + 2];
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      double ql = 0.0;
      for (int k = 0; k < 3; ++k) ql += print.to_print_apd[i * 3 + k] * mapd[k * 3 + j];
      a[i * 3 + j] = ql * w[j];
    }
    b[i] = print.grey_density;
  }
  char buf[320];
  std::string s = "  <Matrix id=\"negicc.print.light_density\" name=\"light density\" inBitDepth=\"32f\" "
                  "outBitDepth=\"32f\">\n    <Array dim=\"3 4\">\n";
  for (int i = 0; i < 3; ++i) {
    snprintf(buf, sizeof buf, "      %.10g %.10g %.10g %.10g\n", m1[i * 3], m1[i * 3 + 1], m1[i * 3 + 2], b1[i]);
    s += buf;
  }
  s += "    </Array>\n  </Matrix>\n";
  snprintf(buf, sizeof buf,
           "  <LUT1D id=\"negicc.print.grey_balance_curve\" name=\"grey balance curve\" inBitDepth=\"32f\" "
           "outBitDepth=\"32f\" interpolation=\"linear\">\n    <Array dim=\"%d 3\">\n", points);
  s += buf;
  for (int i = 0; i < points; ++i) {
    snprintf(buf, sizeof buf, "      %.8g %.8g %.8g\n", lut[(size_t)i * 3], lut[(size_t)i * 3 + 1], lut[(size_t)i * 3 + 2]);
    s += buf;
  }
  s += "    </Array>\n  </LUT1D>\n";
  // 2a. the correction of the print's greys (neutral_alpha), a 3D table on alpha: Range takes Paper_c's alpha grid
  // onto [0, 1] (holding alpha at its ends, as the picture's Paper_c does), and the LUT3D gives the corrected alpha on
  // kPrintIccCube points per axis, blue changing fastest.
  if (print.neutral) {
    const double alo = kPaperAlphaStart, ahi = kPaperAlphaStart + kPaperAlphaStep * (kPaperAlphaPoints - 1);
    snprintf(buf, sizeof buf,
             "  <Range id=\"negicc.print.alpha_range\" name=\"alpha range\" inBitDepth=\"32f\" "
             "outBitDepth=\"32f\">\n    <minInValue>%.10g</minInValue>\n    <maxInValue>%.10g</maxInValue>\n"
             "    <minOutValue>0</minOutValue>\n    <maxOutValue>1</maxOutValue>\n  </Range>\n", alo, ahi);
    s += buf;
    const int cube = kPrintIccCube;
    snprintf(buf, sizeof buf,
             "  <LUT3D id=\"negicc.print.neutral_greys\" name=\"neutral greys\" inBitDepth=\"32f\" "
             "outBitDepth=\"32f\" interpolation=\"tetrahedral\">\n    <Array dim=\"%d %d %d 3\">\n", cube, cube, cube);
    s += buf;
    // The nodes, their rows (r, g) shared among the program's threads (OMP_NUM_THREADS; no count of its own), each node
    // computed alone and stored in its place, then written in order: the text is identical at any thread count
    // (checked at 1 to 192, and with ThreadSanitizer at 4 and 16). Measured on a 192-thread machine (96 cores), the
    // nodes and their text: 0.47 s on 1 thread, 0.16 s on 4, 0.11 s on 8, 0.082 s on 16, 0.077 s on 32, 0.066 s on 96
    // and 0.070 s on 192, of which writing the text, on one thread, is about 0.06 s; on a Jetson Orin Nano (6 cores),
    // the nodes alone: 1.11 s on 1 thread, 0.30 s on 4, 0.20 s on 6.
    std::vector<double> nodes((size_t)cube * cube * cube * 3);
    #pragma omp parallel for collapse(2) schedule(static)
    for (int r = 0; r < cube; ++r)
      for (int gi = 0; gi < cube; ++gi)
        for (int bi = 0; bi < cube; ++bi) {
          const double al[3] = {alo + (ahi - alo) * r / (cube - 1), alo + (ahi - alo) * gi / (cube - 1),
                                alo + (ahi - alo) * bi / (cube - 1)};
          neutral_alpha(*print.neutral, al, &nodes[(((size_t)r * cube + gi) * cube + bi) * 3]);
        }
    for (size_t q = 0; q < nodes.size(); q += 3) {
      if (!std::isfinite(nodes[q]) || !std::isfinite(nodes[q + 1]) || !std::isfinite(nodes[q + 2])) return {};
      snprintf(buf, sizeof buf, "      %.8g %.8g %.8g\n", nodes[q], nodes[q + 1], nodes[q + 2]);
      s += buf;
    }
    s += "    </Array>\n  </LUT3D>\n";
  }
  return s;
}

std::string frame_print_clf(const DensityRecord& rec, const FramePrint& print, const std::string& nodes) {
  // x: the file's code / max code.  D_j = (x_j * max - offset) / (scale * k_j);  with the balance bal and the frame's
  // mid grey,  pd_i = grey_density + s_i * sum_j P_ij (D_j + bal_j - grey_j).
  //
  // bal is the whole of what the search's gains g and b do to the density, level included (the zero-sum offsets and
  // the mean taken out of them). The conversion renders as the chart's mid grey the film that is denser than it by
  // log10 E, log10 E g and log10 E b in the light's channels; with grey carrying log10 E and bal the rest, that film
  // comes out at grey_density in all three channels.
  const DensityEncoding& e = rec.encoding;
  const double max_code = (double)e.max_code();
  double bal[3];
  const bool balanced = print_balance(rec, print, bal);
  double a[9], b[3];
  for (int i = 0; i < 3; ++i) {
    double shift = 0.0;
    for (int j = 0; j < 3; ++j) {
      const double p = print.slopes[i] * print.to_print[i * 3 + j];
      a[i * 3 + j] = p * max_code / (e.scale * e.k[j]);
      shift += p * (bal[j] - print.grey[j] - e.offset / (e.scale * e.k[j]));
    }
    b[i] = print.grey_density + shift;
  }
  // Names come from a bundle and a print profile: escaped, and the text built without a fixed buffer.
  auto xml = [](const std::string& text) {
    std::string out;
    for (char ch : text) {
      switch (ch) {
        case '&': out += "&amp;"; break;
        case '<': out += "&lt;"; break;
        case '>': out += "&gt;"; break;
        case '"': out += "&quot;"; break;
        default: out += ch;
      }
    }
    return out;
  };
  auto num = [](const char* format, double a, double b, double c) {
    char text[96];
    snprintf(text, sizeof text, format, a, b, c);
    return std::string(text);
  };
  char buf[256];
  const std::string print_name = xml(print.name);
  std::string s = "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n";
  s += "<ProcessList id=\"negicc.print." + xml(print.id) + "\" name=\"" + print_name + "\" compCLFversion=\"3.0\">\n";
  snprintf(buf, sizeof buf, "%s density in %d bits, code = %d + %d k D", density_measure_name(rec.measure), e.bits,
           e.offset, e.scale);
  if (print.print_searched) {
    // The material's own print search: the CLF follows the picture along the film's grey balance curve.
    s += "  <Description>This frame (" + xml(rec.bundle_key) + ", " + buf + ") printed on " + print_name +
         ", as sRGB, as this material's own print search found it on this frame: exposure " +
         num("%.4f", print.exposure, 0.0, 0.0) + ", gains " + num("%.4f %.4f", print.gain_g, print.gain_b, 0.0) +
         " (green, blue), mid grey A " + num("%.4f", print.a, 0.0, 0.0) + " (the nearest bracket: " +
         xml(print.bracket) + "). The Matrix \"light density\" takes the file's code values to each light channel's "
         "density as the print reads it, with that exposure and those gains, scaled onto the film's grey balance "
         "curve's range; the LUT1D \"grey balance curve\" is that curve at A, times one plus the brackets' tilt at A "
         "(grey_relative.b, linear in A between the brackets); " +
         // A table material's greys are its own: its CLF has no correction (print_curve_nodes).
         (print.neutral ? std::string("the Range \"alpha range\" and the LUT3D \"neutral greys\" correct that alpha so "
                                      "that the print's greys are neutral along the whole tone ramp, by less as a "
                                      "colour's chroma grows (none from C*ab 20), as the picture's table does; ")
                        : std::string()) +
         "the next Matrix takes it to the print's printing density. A grey of the film prints as the picture prints "
         "it, all along the curve. The density file holds none of this. Add a constant to the three offsets of the "
         "Matrix after the curve to print lighter (+) or darker (-), 0.30 a stop.</Description>\n";
  } else {
    s += "  <Description>This frame (" + xml(rec.bundle_key) + ", " + buf + ") printed on " + print_name +
         ", as sRGB. The first Matrix takes the file's code values to the print's printing density with the frame's "
         "colour balance, density offsets " + num("%+.4f %+.4f %+.4f", bal[0], bal[1], bal[2]) +
         (balanced ? "" : " (no balance was found: none applied)") + ", and slopes " +
         num("%.4f %.4f %.4f", print.slopes[0], print.slopes[1], print.slopes[2]) +
         " about the frame's mid grey, density " + num("%.4f %.4f %.4f", print.grey[0], print.grey[1], print.grey[2]) +
         ". " +
         (print.from_curve
              ? "The mid grey is the film's grey balance curve's grey at the green density of the chart's mid grey "
                "on the bracket " + xml(print.bracket) +
                    (print.searched ? " and at the exposure the picture conversion's search gave this frame"
                                    : " (no search: the middle bracket)") +
                    "; balanced, it prints as the print's mid grey. The slopes are that curve's contrast there "
                    "times one plus the bracket's tilt (grey_relative.b): they give the film's grey scale equal "
                    "contrast in the three channels"
              : "The mid grey is the chart's on the bracket " + xml(print.bracket) +
                    (print.searched ? " and at the exposure the picture conversion's search gave this frame"
                                    : " (no search: the middle bracket)") +
                    "; balanced, it prints as the print's mid grey. The slopes are the bracket's in the film's "
                    "profile: they give the film's grey scale equal contrast in the three channels") +
         ". The density file holds none of this. Add a constant to the three offsets of the first Matrix to print "
         "lighter (+) or darker (-), 0.30 a stop.</Description>\n";
  }
  s += "  <Description>" + xml(print.tables) + "</Description>\n";
  s += "  <InputDescriptor>density code values</InputDescriptor>\n  <OutputDescriptor>sRGB</OutputDescriptor>\n";
  if (print.print_searched) {
    const std::string curve = print_curve_nodes(rec, print, a, b);
    if (curve.empty()) return {};
    s += curve;
  }
  s += "  <Matrix inBitDepth=\"32f\" outBitDepth=\"32f\">\n    <Array dim=\"3 4\">\n";
  for (int i = 0; i < 3; ++i) {
    snprintf(buf, sizeof buf, "      %.10g %.10g %.10g %.10g\n", a[i * 3], a[i * 3 + 1], a[i * 3 + 2], b[i]);
    s += buf;
  }
  s += "    </Array>\n  </Matrix>\n";
  s += nodes;
  s += "</ProcessList>\n";
  return s;
}

DensityPrints density_prints(const DensityRecord& rec, const std::string& output, const PrintChoice& print) {
  DensityPrints out;
  if (print.material.empty()) return out;
  // The material asked for, with its settings and its matrices for the bundle's film.
  if (!rec.bundle) {
    out.error = "no print CLF for " + control_escaped(print.material) + ": no profile bundle";
    return out;
  }
  PrintMaterial material;
  std::string err;
  if (!load_print_material(print, *rec.bundle, material, err)) {
    out.error = "no print CLF for " + control_escaped(print.material) + ": " + err;
    return out;
  }
  if (!rec.bundle->film_model.present) {
    out.error = "no print CLF: the profile bundle has no film_model, which a print's matrix is computed from: rebuild "
                "it with the profile-building tools";
    return out;
  }
  FramePrint p;
  if (!frame_print(rec, material, p, err)) {
    out.error = "no print CLF for " + control_escaped(material.id) + ": " + err;
    return out;
  }
  // With its own print search the CLF carries the correction of the print's greys, as the picture's table does; a
  // table material's greys are its own, and its CLF carries none.
  if (p.print_searched && material.table_n == 0) {
    const double* m = apd_print_matrix(*rec.bundle, material);
    if (m) p.neutral = print_neutral(material, m, rec.bundle->density_matrix[kDensityApd].m);
    if (!p.neutral) {
      out.error = "no print CLF for " + control_escaped(material.id) + ": it has no print matrix for APD";
      return out;
    }
  }
  out.path = output + ".clf";
  out.frame = p;
  using nlohmann::ordered_json;
  ordered_json j;
  {
    // How the frame prints on the print material: computed for this frame, applied by the CLF beside the file.
    const double* t = p.to_print;
    j = {
        {"what", "how this frame prints on its print material: the frame's mid grey lands on the print's mid grey, "
                 "and the slopes give the film's grey scale equal contrast in the three channels. With the print's own "
                 "search, under either light, the mid grey A, the exposure and the gains are that "
                 "search's, and the mid grey and the slopes are the film's grey balance curve's at A "
                 "(density_matrices.grey_balance_curves). Otherwise the bracket and the exposure are the picture "
                 "conversion's search's; the mid grey and the slopes are the film's grey balance curve's at the "
                 "bracket's mid grey, or the bracket's in the profile set (density_matrices.brackets) "
                 "(grey_and_slopes_from). The curve's slopes are multiplied by one plus the brackets' tilt "
                 "(grey_relative.b) at the mid grey"},
        {"formula", "print density = 0.70 + slopes * (to_print_density @ (D + balance - frame_grey_density)), "
                    "balance = the print's balance where it has its own print search (balance, from its gains), else "
                    "suggested_balance.density_offset + density_offset_mean_removed"},
        {"applied", "no: the densities are as read. The CLF beside the file (<output>.clf) applies the balance, the "
                    "exposure and the slopes; apply them once, there or by hand, not both"},
        {"id", p.id},
        {"print", p.name},
        {"settings", ordered_json::parse(print_settings_record(material))},
        {"to_print_density", {{t[0], t[1], t[2]}, {t[3], t[4], t[5]}, {t[6], t[7], t[8]}}},
        {"to_print_density_for", p.to_print_for},
        {"bracket", p.bracket},
        {"bracket_from", p.print_searched ? "the print's own search on this frame, on this material (the bracket "
                                            "nearest its mid grey A, named only: the tilt is interpolated at A)"
                         : p.searched ? "the picture conversion's search on this frame"
                                      : "the middle bracket (no search)"},
        {"exposure", p.exposure},
        {"frame_grey_density", {p.grey[0], p.grey[1], p.grey[2]}},
        {"slopes", {p.slopes[0], p.slopes[1], p.slopes[2]}},
        {"grey_and_slopes_from", p.print_searched ? "the film's grey balance curve at the print's own mid grey A, "
                                                    "the slopes times one plus the brackets' tilt at A"
                                 : p.from_curve ? "the film's grey balance curve at the bracket's mid grey, the "
                                                  "slopes times one plus the bracket's tilt"
                                                : "the bracket's entry in the profile set"}};
    // With its own print search the CLF carries the correction of the print's greys (print_neutral), or says why not;
    // a table material's greys are its own.
    if (p.neutral)
      j["neutral_greys"] = p.neutral->not_held.empty() ? "held" : "not held: " + p.neutral->not_held;
    else if (p.print_searched && p.own_greys)
      j["neutral_greys"] = "the material's own";
    if (p.print_searched) {
      j["mid_grey_a"] = p.a;
      j["gains"] = {p.gain_g, p.gain_b};
      double bal[3];
      print_balance(rec, p, bal);
      j["balance"] = {bal[0], bal[1], bal[2]};   // the formula's balance, as the CLF applies it
      j["search"] = {{"a0", p.a0}, {"target_L", p.target_l},
                     {"converged", p.converged}, {"stopped_by", p.stopped_by}, {"steps", p.steps},
                     {"last_move", {p.last_move[0], p.last_move[1], p.last_move[2]}},
                     {"above_knee_pct", 100.0 * p.above_knee},
                     {"past_knee_pct", {100.0 * p.past_knee[0], 100.0 * p.past_knee[1], 100.0 * p.past_knee[2]}},
                     {"past_cut_pct", {100.0 * p.past_cut[0], 100.0 * p.past_cut[1], 100.0 * p.past_cut[2]}},
                     {"above_white_pct",
                      {100.0 * p.above_white[0], 100.0 * p.above_white[1], 100.0 * p.above_white[2]}},
                     {"at_white_pct", {100.0 * p.at_white[0], 100.0 * p.at_white[1], 100.0 * p.at_white[2]}}};
      if (p.gains_held) j["search"]["gains"] = kPrintGainsHeld;
      if (p.knobs) {
        j["knobs"] = {{"what", "--brightness, --tint and --warmth on this print: mid_grey_a and gains are the "
                               "moved ones (A, g and b solved on the print's profile, E held), from the search's"},
                      {"brightness", p.knob_given[0]}, {"tint", p.knob_given[1]}, {"warmth", p.knob_given[2]},
                      {"search", {{"a", p.knob_base_a}, {"g", p.knob_base_g}, {"b", p.knob_base_b}}},
                      {"grey_lab", {p.knob_grey_lab[0], p.knob_grey_lab[1], p.knob_grey_lab[2]}},
                      {"limited", p.knobs_limited}};
      }
    }
  }
  out.material = std::move(material);
  // A print file's name (a material's id) need not be UTF-8: written as the sidecar's writer writes it.
  out.metadata_json = j.dump(-1, ' ', false, nlohmann::ordered_json::error_handler_t::replace);
  return out;
}
