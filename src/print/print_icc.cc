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

// neg_process's print ICC: a print material's table on the 45^3 grid with its greys held neutral, its curves at a
// bracket or at a continuous mid grey A (PrintContinuum), and the media-relative ICC profile built from them
// (print_icc.h).

#include "print/print_icc.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "common.h"
#include "nlohmann/json.hpp"
#include "print/grey_balance.h"

namespace negicc {

// ---- The print ICC (DESIGN.md 5.4) ----------------------------------------------------------------------------------

// The value of a table on start + step i at x, linear, the end values outside it (numpy.interp on a uniform grid). A
// NaN, which no index holds, is given back as interp gives it.
double on_grid(const std::vector<double>& ys, double start, double step, double x) {
  if (ys.empty()) return 0.0;
  if (ys.size() == 1 || !(step > 0.0)) return ys.front();
  const double t = (x - start) / step;
  if (std::isnan(t)) return t;
  if (t <= 0.0) return ys.front();
  if (t >= (double)(ys.size() - 1)) return ys.back();
  const size_t i = (size_t)t;
  return ys[i] + (t - (double)i) * (ys[i + 1] - ys[i]);
}

namespace {

std::vector<double> grey_grid(const GreyBalanceCurves& g) {
  std::vector<double> x(g.apd[0].size());
  for (size_t i = 0; i < x.size(); ++i) x[i] = g.start + g.step * (double)i;
  return x;
}

}  // namespace

// The print matrix for APD of a material, for the film of the bundle's density matrices; null when it has none.
const double* apd_print_matrix(const ProfileBundle& bundle, const PrintMaterial& m) {
  const nlohmann::json fit = nlohmann::json::parse(bundle.density_fit_json, nullptr, false);
  const std::string film = fit.is_object() ? fit.value("film_dye_spectra", std::string()) : std::string();
  const PrintMaterial::ToPrint* t = m.to_print_for(kDensityApd, film);
  return t ? t->m.data() : nullptr;
}

namespace {

void put_u16(std::vector<uint8_t>& b, double v01) {
  const long q = std::lround(std::min(std::max(v01, 0.0), 1.0) * 65535.0);
  b.push_back((uint8_t)(q >> 8));
  b.push_back((uint8_t)(q & 255));
}
void put_u32(std::vector<uint8_t>& b, uint32_t v) {
  for (int s = 24; s >= 0; s -= 8) b.push_back((uint8_t)(v >> s));
}
void put_s15(std::vector<uint8_t>& b, double v) { put_u32(b, (uint32_t)(int32_t)std::lround(v * 65536.0)); }
uint32_t get_u32(const std::vector<uint8_t>& b, size_t o) {
  return (uint32_t)b[o] << 24 | (uint32_t)b[o + 1] << 16 | (uint32_t)b[o + 2] << 8 | b[o + 3];
}
// The offset of an ICC's A2B0 lut16 tag, or 0.
size_t a2b0_lut16(const std::vector<uint8_t>& icc) {
  if (icc.size() < 132) return 0;
  const uint32_t n = get_u32(icc, 128);
  for (uint32_t i = 0; i < n && 144 + 12 * i <= icc.size(); ++i) {
    if (std::memcmp(icc.data() + 132 + 12 * i, "A2B0", 4) != 0) continue;
    const size_t off = get_u32(icc, 136 + 12 * i);
    if (off + 52 > icc.size() || std::memcmp(icc.data() + off, "mft2", 4) != 0 || icc[off + 8] != 3) return 0;
    return off;
  }
  return 0;
}

// Whether the lut16 A2B0 table at off (a2b0_lut16) has a paper white: the X, Y and Z of its node of largest Y (the
// first, as to_paper_white takes it) all above 0, which to_paper_white divides by. The table must lie in the file.
bool lut16_has_paper_white(const std::vector<uint8_t>& icc, size_t off) {
  auto u16 = [&icc](size_t o) { return (unsigned)icc[o] << 8 | icc[o + 1]; };
  const size_t grid = icc[off + 10], n = u16(off + 48);
  const size_t clut = off + 52 + 3 * n * 2, nodes = grid * grid * grid;
  if (icc[off + 9] != 3 || nodes == 0 || clut + nodes * 6 > icc.size()) return false;
  size_t best = 0;
  for (size_t k = 1; k < nodes; ++k)
    if (u16(clut + 6 * k + 2) > u16(clut + 6 * best + 2)) best = k;
  return u16(clut + 6 * best) > 0 && u16(clut + 6 * best + 2) > 0 && u16(clut + 6 * best + 4) > 0;
}

constexpr double kPrintKnee = kKnee;  // the conversion's soft knee (the profile bundle part of negicc.h), in double

}  // namespace

void curve_grey_at(const ProfileBundle& bundle, double a, double light[3]) {
  const GreyBalanceCurves& g = bundle.grey_balance;
  const std::vector<double> x = grey_grid(g);
  for (int c = 0; c < 3; ++c) light[c] = interp(g.apd[c], x, a);
}

void curve_grey(const ProfileBundle& bundle, const DensityBracket& bracket, double light[3]) {
  curve_grey_at(bundle, bracket_mid_apd(bundle, bracket), light);
}

void print_tilt_at(const std::vector<double>& a_mid, const std::vector<std::array<double, 3>>& tilt, double a,
                   double t[3]) {
  for (int c = 0; c < 3; ++c) t[c] = 0.0;
  const size_t n = a_mid.size();
  if (n == 0 || n != tilt.size()) return;
  if (n == 1) {   // one bracket: its tilt
    for (int c = 0; c < 3; ++c) t[c] = tilt[0][c];
    return;
  }
  bool sorted = true;
  for (size_t i = 1; i < n; ++i) {
    if (a_mid[i] < a_mid[i - 1]) {
      sorted = false;
      break;
    }
  }
  size_t i = 0, j = 1;
  if (sorted) {
    size_t k = 0;
    while (k + 2 < n && a > a_mid[k + 1]) ++k;
    i = k;
    j = k + 1;
  } else if (n <= 32) {
    size_t o[32];
    for (size_t k = 0; k < n; ++k) o[k] = k;
    // Stable insertion sort so brackets at the same A_mid keep the bundle's order without heap allocation.
    for (size_t k = 1; k < n; ++k) {
      const size_t cur = o[k];
      size_t m = k;
      while (m > 0 && a_mid[cur] < a_mid[o[m - 1]]) {
        o[m] = o[m - 1];
        --m;
      }
      o[m] = cur;
    }
    size_t k = 0;
    while (k + 2 < n && a > a_mid[o[k + 1]]) ++k;
    i = o[k];
    j = o[k + 1];
  } else {
    std::vector<size_t> o(n);
    for (size_t k = 0; k < n; ++k) o[k] = k;
    // Stable, so brackets at the same A_mid keep the bundle's order.
    std::stable_sort(o.begin(), o.end(), [&](size_t x, size_t y) { return a_mid[x] < a_mid[y]; });
    size_t k = 0;
    while (k + 2 < n && a > a_mid[o[k + 1]]) ++k;
    i = o[k];
    j = o[k + 1];
  }
  // Two brackets at the same A_mid: the tilt of the one first in the bundle (no division by zero).
  const double f = a_mid[j] > a_mid[i] ? std::clamp((a - a_mid[i]) / (a_mid[j] - a_mid[i]), 0.0, 1.0) : 0.0;
  for (int c = 0; c < 3; ++c) t[c] = tilt[i][c] + f * (tilt[j][c] - tilt[i][c]);
}

void print_tilt_at(const ProfileBundle& bundle, double a, double t[3]) {
  // Over the brackets of bundle.targets, as the picture's print (print_profile's continuum).
  std::vector<double> am;
  std::vector<std::array<double, 3>> tl;
  for (const BundleTarget& target : bundle.targets)
    for (const DensityBracket& b : bundle.density_brackets) {
      if (b.name != target.name) continue;
      am.push_back(bracket_mid_apd(bundle, b));
      tl.push_back({b.tilt[0], b.tilt[1], b.tilt[2]});
      break;
    }
  print_tilt_at(am, tl, a, t);
}

void curve_slopes(const ProfileBundle& bundle, const DensityBracket& bracket, double slopes[3]) {
  curve_slopes_at(bundle, bracket_mid_apd(bundle, bracket), slopes);
}

void curve_slopes_at(const ProfileBundle& bundle, double a, double slopes[3]) {
  const GreyBalanceCurves& g = bundle.grey_balance;
  double n[3], inv[3], k[3] = {0, 0, 0};
  curve_grey_at(bundle, a, n);
  for (int c = 0; c < 3; ++c) {
    const double d = (on_grid(g.apd[c], g.start, g.step, n[c] + g.step) -
                      on_grid(g.apd[c], g.start, g.step, n[c] - g.step)) / (2.0 * g.step);
    inv[c] = 1.0 / d;
  }
  const double* m = bundle.density_matrix[kDensityApd].m;
  for (int c = 0; c < 3; ++c) k[c] = m[c * 3] * inv[0] + m[c * 3 + 1] * inv[1] + m[c * 3 + 2] * inv[2];
  slopes[0] = k[1] / k[0];
  slopes[1] = 1.0;
  slopes[2] = k[1] / k[2];
}

PrintCurves paper_curve(const PrintMaterial& m, const double p_apd[9]) {
  PrintCurves out;
  for (int c = 0; c < 3; ++c) {
    const double eta = p_apd[c * 3] + p_apd[c * 3 + 1] + p_apd[c * 3 + 2];
    out[c].resize(kPaperAlphaPoints);
    double run = INFINITY;
    for (int i = 0; i < kPaperAlphaPoints; ++i) {
      const double alpha = kPaperAlphaStart + kPaperAlphaStep * i;
      run = std::min(run, std::max(0.0, interp(m.log_exposure, m.curves[c], m.aim[c] - eta * alpha)));
      out[c][i] = run;
    }
    // The 0.25 linear ramp makes each Paper_c strictly decreasing, so print_table can invert it.
    const double top = out[c][0];
    for (int i = 0; i < kPaperAlphaPoints; ++i)
      out[c][i] = 0.75 * (out[c][i] / top) + 0.25 * (1.0 - (double)i / (kPaperAlphaPoints - 1));
  }
  return out;
}

namespace {

// The knee's inverse, its atanh argument capped at 0.998 so that it stays finite.
double print_unknee(double v) {
  const double d = 1.0 - kPrintKnee;
  return v <= kPrintKnee ? v : kPrintKnee + d * std::atanh(std::min(std::max((v - kPrintKnee) / d, 0.0), 0.998));
}

// Channel c's input curve at x = v: Paper_c at the alpha of v, with the fitted curves on the light signal when they are
// active. The light density floors u g_c at 1e-7 before the log, so it stays finite.
double print_curve_value(const GreyBalanceCurves& g, const PrintCurves& paper, double a_mid, double n0, double tilt,
                         double gain, int c, double v, const PrintSceneCurve* scene) {
  double u = print_unknee(v);
  if (scene && scene->active()) u = scene->apply(c, u);
  const double dl = -std::log10(std::max(u * gain, 1e-7) / n0);
  const double alpha = (on_grid(g.apd[c], g.start, g.step, dl) - a_mid) * (1.0 + tilt);
  return on_grid(paper[c], kPaperAlphaStart, kPaperAlphaStep, alpha);
}

// Monotone ramp per index: keeps bracket_print_curves strictly increasing (1e-9 at 4096 for bit-exact ICC v2
// compatibility, capped to 1e-7 total across larger tables such as 65536 so it stays below 0.01 u16 code).
double print_curve_ramp(int points) { return points <= kPrintIccPoints ? 1e-9 : 1e-7 / (double)(points - 1); }

// Precomputed print_unknee(i / (n - 1)) and -log10(u) for the two standard table sizes (4096 and 65536), so
// PrintContinuum::trc_at during search_print_continuous avoids 196k log10/atanh evaluations per candidate A.
struct PrintGridCache {
  std::vector<double> u;
  std::vector<double> neg_log10_u;
};

const PrintGridCache* print_grid_cache(int points) {
  auto build = [](int n) {
    PrintGridCache c;
    c.u.resize((size_t)n);
    c.neg_log10_u.resize((size_t)n);
    for (int i = 0; i < n; ++i) {
      const double u = print_unknee((double)i / (n - 1));
      c.u[(size_t)i] = u;
      c.neg_log10_u[(size_t)i] = u > 0.0 ? -std::log10(u) : INFINITY;
    }
    return c;
  };
  if (points == kPrintTrcPoints) {
    static const PrintGridCache k65k = build(kPrintTrcPoints);
    return &k65k;
  }
  if (points == kPrintIccPoints) {
    static const PrintGridCache k4k = build(kPrintIccPoints);
    return &k4k;
  }
  return nullptr;
}

// Entry i of channel c's input curve before it is held non-decreasing: the curve at x = i / (points - 1).
double print_curve_entry_cached(const GreyBalanceCurves& g, const PrintCurves& paper, double a_mid, double n0,
                                double tilt, double gain, double dl_shift, double dl_max, int c, int i, int points,
                                const PrintSceneCurve* scene, const PrintGridCache* cache) {
  const bool has_scene = scene && scene->active() && c > 0;
  double dl;
  if (!has_scene && cache) {
    dl = std::min(cache->neg_log10_u[(size_t)i] - dl_shift, dl_max);
  } else {
    double u = cache ? cache->u[(size_t)i] : print_unknee((double)i / (points - 1));
    if (has_scene) u = scene->apply(c, u);
    dl = -std::log10(std::max(u * gain, 1e-7) / n0);
  }
  const double alpha = (on_grid(g.apd[c], g.start, g.step, dl) - a_mid) * (1.0 + tilt);
  return on_grid(paper[c], kPaperAlphaStart, kPaperAlphaStep, alpha);
}

// Clamps a curve value to [0, 1] in float precision (without 16-bit ICC mft2 output quantization).
float print_trc_float(double v) { return (float)std::clamp(v, 0.0, 1.0); }

}  // namespace

double PrintSceneCurve::apply(int c, double u) const {
  if (c == 0 || !curves.active()) return u;
  const int i = c - 1;
  const float v = negicc::knee_compress((float)(k[c] * u), (float)kPrintKnee);
  const float w = negicc::input_curve(v, curves.ref[i], curves.u_med[i], curves.a[i], curves.k[i], curves.u_hold(i));
  return w == v ? u : print_unknee(w) / k[c];   // above the base (or no curve in this channel): u itself
}

PrintCurves bracket_print_curves(const GreyBalanceCurves& g, const PrintCurves& paper, double a_mid, double n0,
                                 const double tilt[3], const double gains[3], const PrintSceneCurve* scene,
                                 int points) {
  const int n = std::max(points, 2);
  const double ramp = print_curve_ramp(n);
  const PrintGridCache* cache = print_grid_cache(n);
  const double dl_max = -std::log10(1e-7 / n0);
  PrintCurves out;
  for (int c = 0; c < 3; ++c) {
    const double gain = gains ? gains[c] : 1.0;
    const double dl_shift = std::log10(gain / n0);
    out[c].resize((size_t)n);
    double run = -INFINITY;
    for (int i = 0; i < n; ++i) {
      run = std::max(run, print_curve_entry_cached(g, paper, a_mid, n0, tilt[c], gain, dl_shift, dl_max, c, i, n,
                                                   scene, cache));
      out[c][(size_t)i] = run + ramp * i;
    }
  }
  return out;
}

// ---- The print's greys held neutral (DESIGN.md 5.4) -----------------------------------------------------------------

namespace {

// The cube root of t > 0 in negicc's own arithmetic, not the C library's (whose last bits differ between machines): an
// estimate from t's bits (its exponent divided by 3), then six Newton steps; within 3 units in the last place of the C
// library's cbrt on the CIELAB range it is used on (t above kLabEpsilon).
// Precondition: t a positive normal finite number. For 0, a denormal, a negative or an infinity the estimate is wrong
// and so is the result; neutral_lab, its only caller, takes the cube root only above kLabEpsilon (216 / 24389).
double print_cbrt(double t) {
  uint64_t bits;
  std::memcpy(&bits, &t, 8);
  bits = bits / 3 + 0x2A9F7893782DA1CEull;
  double y;
  std::memcpy(&y, &bits, 8);
  for (int i = 0; i < 6; ++i) y = y - (y * y * y - t) / (3.0 * y * y);
  return y;
}

// sqrt(a^2 + b^2) in IEEE arithmetic, the same on every machine (the C library's hypot is not).
// Precondition: |a| and |b| below about 1.3e154 (above, a^2 overflows to infinity) and, for full precision, above about
// 1e-154 (below, a^2 underflows); neutral_alpha, its only caller, gives it differences of CIELAB a* and b*, a few
// hundred at most.
double print_hypot(double a, double b) { return std::sqrt(a * a + b * b); }

// CIELAB of xyz against the white wt.
void neutral_lab(const double xyz[3], const double wt[3], double lab[3]) {
  using negicc::kLabEpsilon, negicc::kLabKappa;
  auto f = [](double t) { return t > kLabEpsilon ? print_cbrt(t) : (kLabKappa * t + 16.0) / 116.0; };
  const double fx = f(xyz[0] / wt[0]), fy = f(xyz[1] / wt[1]), fz = f(xyz[2] / wt[2]);
  lab[0] = 116.0 * fy - 16.0;
  lab[1] = 500.0 * (fx - fy);
  lab[2] = 200.0 * (fy - fz);
}

// The print of tilted alpha (the table's chain without Paper_c: Q L mixing, each layer's curve, the dyes, the viewing
// light), as CIELAB against the paper's white.
void neutral_lab_of_alpha(const PrintNeutral& nt, const double alpha[3], double lab[3]) {
  double amount[3], xyz[3];
  for (int c = 0; c < 3; ++c) {
    double d = 0.0;
    for (int j = 0; j < 3; ++j) d += nt.ql[c * 3 + j] * nt.w[j] * alpha[j];
    amount[c] = interp(nt.m.log_exposure, nt.m.curves[c], nt.m.aim[c] - d);
  }
  amounts_to_xyz(nt.m, amount, xyz);
  neutral_lab(xyz, nt.white, lab);
}

// Newton's method on u for lab(u) = (lt, 0, 0), each step at most kNeutralStepLimit in any channel; true when it meets
// kNeutralTolerance within kNeutralSteps with u inside [lo, hi].
bool neutral_solve(const PrintNeutral& nt, double u[3], double lt, double lo, double hi) {
  for (int it = 0; it <= kNeutralSteps; ++it) {
    double lab[3];
    neutral_lab_of_alpha(nt, u, lab);
    const double r[3] = {lab[0] - lt, lab[1], lab[2]};
    const double worst = std::max(std::fabs(r[0]), std::max(std::fabs(r[1]), std::fabs(r[2])));
    if (!std::isfinite(worst)) return false;
    if (worst < kNeutralTolerance) {
      for (int c = 0; c < 3; ++c)
        if (u[c] < lo || u[c] > hi) return false;
      return true;
    }
    if (it == kNeutralSteps) return false;
    double jac[9], inv[9];
    for (int k = 0; k < 3; ++k) {
      double v[3] = {u[0], u[1], u[2]}, l2[3];
      v[k] += kNeutralDifference;
      neutral_lab_of_alpha(nt, v, l2);
      for (int r2 = 0; r2 < 3; ++r2) jac[r2 * 3 + k] = (l2[r2] - lab[r2]) / kNeutralDifference;
    }
    if (!invert3(jac, inv)) return false;
    double du[3], big = 0.0;
    for (int k = 0; k < 3; ++k) {
      du[k] = -(inv[k * 3] * r[0] + inv[k * 3 + 1] * r[1] + inv[k * 3 + 2] * r[2]);
      big = std::max(big, std::fabs(du[k]));
    }
    const double s = big > kNeutralStepLimit ? kNeutralStepLimit / big : 1.0;
    for (int k = 0; k < 3; ++k) u[k] += s * du[k];
  }
  return false;
}

// N_c at x: linear inside its grid, the end's correction held outside.
double neutral_at(const std::vector<double>& xs, const std::vector<double>& ys, double x) {
  if (x <= xs.front()) return x + (ys.front() - xs.front());
  if (x >= xs.back()) return x + (ys.back() - xs.back());
  return interp(xs, ys, x);
}

}  // namespace

std::shared_ptr<const PrintNeutral> print_neutral(const PrintMaterial& m, const double p_apd[9],
                                                  const double m_apd[9]) {
  auto nt = std::make_shared<PrintNeutral>();
  nt->m = m;
  // Without M^-1 there is no print of alpha to solve on: nothing is reachable, and N_c is the identity.
  double inv[9];
  const bool inverse = invert3(m_apd, inv);
  if (inverse)
    for (int r = 0; r < 3; ++r) nt->w[r] = inv[r * 3] + inv[r * 3 + 1] + inv[r * 3 + 2];
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c)
      nt->ql[r * 3 + c] = p_apd[r * 3] * m_apd[c] + p_apd[r * 3 + 1] * m_apd[3 + c] + p_apd[r * 3 + 2] * m_apd[6 + c];
  print_paper_xyz(m, nt->white);
  // N_c, outward from alpha = 0 on each side (0: the shadows, thinner film; 1: the highlights).
  const int n = kPaperAlphaPoints, i0 = (int)std::lround(-kPaperAlphaStart / kPaperAlphaStep);
  const double alo = kPaperAlphaStart, ahi = kPaperAlphaStart + kPaperAlphaStep * (n - 1);
  for (int c = 0; c < 3; ++c) {
    nt->x[c].resize(n);
    nt->y[c].assign(n, NAN);
    for (int i = 0; i < n; ++i) nt->x[c][i] = kPaperAlphaStart + kPaperAlphaStep * i;
  }
  int last[2] = {i0, i0};
  bool mid = false;  // the solve met mid grey itself
  for (int side = 0; inverse && side < 2; ++side) {
    const int dir = side == 0 ? -1 : 1;
    double prev[3] = {nt->x[0][i0], nt->x[1][i0], nt->x[2][i0]};
    for (int i = i0; i >= 0 && i < n; i += dir) {
      const double in[3] = {nt->x[0][i], nt->x[1][i], nt->x[2][i]};
      double lab[3], u[3] = {prev[0], prev[1], prev[2]};
      if (i == i0) std::copy(in, in + 3, u);
      neutral_lab_of_alpha(*nt, in, lab);
      if (!neutral_solve(*nt, u, lab[0], alo, ahi)) break;
      for (int c = 0; c < 3; ++c) nt->y[c][i] = prev[c] = u[c];
      last[side] = i;
      mid = true;
    }
  }
  // Mid grey not met: N_c(0) is 0 itself, and the hold below carries that zero correction to every point, so N_c is the
  // identity and the material prints uncorrected.
  if (!mid) {
    for (int c = 0; c < 3; ++c) nt->y[c][i0] = nt->x[c][i0];
    nt->not_held =
        inverse ? "the solve does not reach the print's mid grey" : "the bundle's APD matrix cannot be inverted";
  }
  nt->reach[0] = kPaperAlphaStart + kPaperAlphaStep * last[0];
  nt->reach[1] = kPaperAlphaStart + kPaperAlphaStep * last[1];
  for (int c = 0; c < 3; ++c) {
    for (int i = 0; i < n; ++i) {
      const int e = i < last[0] ? last[0] : i > last[1] ? last[1] : -1;
      if (e >= 0) nt->y[c][i] = nt->x[c][i] + (nt->y[c][e] - nt->x[c][e]);
    }
    for (int i = 1; i < n; ++i) nt->y[c][i] = std::max(nt->y[c][i], nt->y[c][i - 1]);
  }
  // The grey level's weights: dL*/dalpha_c at the print's mid grey, summed to 1.
  {
    const double zero[3] = {0, 0, 0};
    double lab[3], d[3], sum = 0.0;
    neutral_lab_of_alpha(*nt, zero, lab);
    for (int c = 0; c < 3; ++c) {
      double v[3] = {0, 0, 0}, l2[3];
      v[c] = kNeutralDifference;
      neutral_lab_of_alpha(*nt, v, l2);
      d[c] = (l2[0] - lab[0]) / kNeutralDifference;
      sum += d[c];
    }
    if (inverse && sum > 0.0 && std::isfinite(sum)) {
      for (int c = 0; c < 3; ++c) nt->grey_weights[c] = d[c] / sum;
    } else {
      // No grey level to measure a colour's chroma from: N_c is the identity, and the material prints uncorrected.
      for (int c = 0; c < 3; ++c) nt->y[c] = nt->x[c];
      nt->reach[0] = nt->reach[1] = 0.0;
      if (nt->not_held.empty()) nt->not_held = "the print's mid grey has no lightness slope";
    }
  }
  return nt;
}

void neutral_alpha(const PrintNeutral& nt, const double al[3], double out[3]) {
  const double s = nt.grey_weights[0] * al[0] + nt.grey_weights[1] * al[1] + nt.grey_weights[2] * al[2];
  const double grey[3] = {s, s, s};
  double l1[3], l2[3];
  neutral_lab_of_alpha(nt, al, l1);
  neutral_lab_of_alpha(nt, grey, l2);
  const double chroma = print_hypot(l1[1] - l2[1], l1[2] - l2[2]);
  // A chroma that is not a finite number takes no share.
  const double k = std::isfinite(chroma) ? std::min(1.0, std::max(0.0, (kNeutralChromaNone - chroma) /
                                                                          (kNeutralChromaNone - kNeutralChromaFull)))
                                         : 0.0;
  for (int c = 0; c < 3; ++c) out[c] = al[c] + k * (neutral_at(nt.x[c], nt.y[c], al[c]) - al[c]);
}

std::vector<double> print_table(const PrintMaterial& m, const double p_apd[9], const double m_apd[9],
                                const PrintCurves& paper, const PrintNeutral* neutral) {
  // Q L = P M and w = M^-1 (1, 1, 1).
  double ql[9], inv[9], w[3];
  if (!invert3(m_apd, inv)) return {};
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c)
      ql[r * 3 + c] = p_apd[r * 3] * m_apd[c] + p_apd[r * 3 + 1] * m_apd[3 + c] + p_apd[r * 3 + 2] * m_apd[6 + c];
  for (int r = 0; r < 3; ++r) w[r] = inv[r * 3] + inv[r * 3 + 1] + inv[r * 3 + 2];
  // The PCS: the identity for a paper (D50), Bradford (kBradford) from the light's white to D50 for a print film. D50 is
  // the PCS white as an ICC profile stores it (kPcsWhite), which the table's wtpt and the header's illuminant carry too.
  double pcs[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  if (m.viewing_illuminant != "D50") {
    const double* B = kBradford;
    const double* d50 = negicc::kPcsWhite;
    if (!(m.white[1] > 0.0) || !std::isfinite(m.white[0]) || !std::isfinite(m.white[1]) || !std::isfinite(m.white[2]))
      return {};
    double src[3] = {m.white[0] / m.white[1], 1.0, m.white[2] / m.white[1]}, gain[3];
    for (int r = 0; r < 3; ++r) {
      const double to = B[r * 3] * d50[0] + B[r * 3 + 1] * d50[1] + B[r * 3 + 2] * d50[2];
      const double from = B[r * 3] * src[0] + B[r * 3 + 1] * src[1] + B[r * 3 + 2] * src[2];
      if (!std::isfinite(from) || from == 0.0) return {};
      gain[r] = to / from;
    }
    // inv(B) diag(gain) B, with inv(B) computed exactly rather than taken from the rounded table above.
    double bi[9];
    {
      const double* a = B;
      const double det = a[0] * (a[4] * a[8] - a[5] * a[7]) - a[1] * (a[3] * a[8] - a[5] * a[6]) +
                         a[2] * (a[3] * a[7] - a[4] * a[6]);
      bi[0] = (a[4] * a[8] - a[5] * a[7]) / det;  bi[1] = (a[2] * a[7] - a[1] * a[8]) / det;
      bi[2] = (a[1] * a[5] - a[2] * a[4]) / det;  bi[3] = (a[5] * a[6] - a[3] * a[8]) / det;
      bi[4] = (a[0] * a[8] - a[2] * a[6]) / det;  bi[5] = (a[2] * a[3] - a[0] * a[5]) / det;
      bi[6] = (a[3] * a[7] - a[4] * a[6]) / det;  bi[7] = (a[1] * a[6] - a[0] * a[7]) / det;
      bi[8] = (a[0] * a[4] - a[1] * a[3]) / det;
    }
    for (int r = 0; r < 3; ++r)
      for (int c = 0; c < 3; ++c) {
        double v = 0.0;
        for (int k = 0; k < 3; ++k) v += bi[r * 3 + k] * gain[k] * B[k * 3 + c];
        pcs[r * 3 + c] = v;
      }
  }
  // The nodes' alpha: Paper_c inverted (it is decreasing, so read reversed).
  std::vector<double> alpha_grid(kPaperAlphaPoints), node_alpha[3];
  for (int i = 0; i < kPaperAlphaPoints; ++i)
    alpha_grid[kPaperAlphaPoints - 1 - i] = kPaperAlphaStart + kPaperAlphaStep * i;
  for (int c = 0; c < 3; ++c) {
    const std::vector<double> rev(paper[c].rbegin(), paper[c].rend());
    for (int i = 0; i < kPrintIccCube; ++i)
      node_alpha[c].push_back(interp(rev, alpha_grid, (double)i / (kPrintIccCube - 1)));
  }
  const int n = kPrintIccCube;
  std::vector<double> out((size_t)n * n * n * 3);
  bool bad = false;
  // The cube's rows (i, j), shared among the program's threads (OMP_NUM_THREADS; no count of its own). Each node is
  // computed alone and written to its own place, so the table is identical at any thread count (checked at 1, 4, 16
  // and 32, and with ThreadSanitizer at 4 and 16). Measured on a 192-thread machine (96 cores), the table with the
  // greys held neutral: 0.62 s on 1 thread, 0.16 s on 4, 0.088 s on 8, 0.045 s on 16, 0.025 s on 32, 0.012 s on 96
  // and 0.021 s on 192; on a Jetson Orin Nano (6 cores): 1.67 s on 1 thread, 0.43 s on 4, 0.29 s on 6.
  #pragma omp parallel for schedule(static) reduction(|| : bad)
  for (int row = 0; row < n * n; ++row) {
    const int i = row / n, j = row % n;
    for (int k = 0; k < n && !bad; ++k) {
      double al[3] = {node_alpha[0][i], node_alpha[1][j], node_alpha[2][k]};
      if (neutral) {
        const double in[3] = {al[0], al[1], al[2]};
        neutral_alpha(*neutral, in, al);
      }
      const double wa[3] = {al[0] * w[0], al[1] * w[1], al[2] * w[2]};
      double amount[3], xyz[3];
      for (int c = 0; c < 3 && !bad; ++c) {
        const double pd = m.grey_density + ql[c * 3] * wa[0] + ql[c * 3 + 1] * wa[1] + ql[c * 3 + 2] * wa[2];
        bad = !std::isfinite(pd);
        amount[c] = interp(m.log_exposure, m.curves[c], m.aim[c] - (pd - m.grey_density));
      }
      if (bad) break;
      amounts_to_xyz(m, amount, xyz);
      double* o = &out[((size_t)row * n + k) * 3];
      for (int c = 0; c < 3; ++c) {
        o[c] = pcs[c * 3] * xyz[0] + pcs[c * 3 + 1] * xyz[1] + pcs[c * 3 + 2] * xyz[2];
        bad = bad || !std::isfinite(o[c]);
      }
    }
  }
  if (bad) return {};
  return out;
}

std::array<int, 6> bundle_date(const ProfileBundle& bundle) {
  // The bundle's source file name (export.source_file) ends in _YYYYMMDD_HHMMSS (profile_<Key>_<date>_<time>.json),
  // the date its print ICCs carry; 2026-01-01 00:00:00 when it does not.
  std::string stem = bundle.source_file;
  const size_t slash = stem.find_last_of("/\\");
  if (slash != std::string::npos) stem = stem.substr(slash + 1);
  if (stem.size() > 5 && stem.substr(stem.size() - 5) == ".json") stem.resize(stem.size() - 5);
  std::array<int, 6> d = {2026, 1, 1, 0, 0, 0};
  if (stem.size() >= 16 && stem[stem.size() - 16] == '_' && stem[stem.size() - 7] == '_') {
    const std::string t = stem.substr(stem.size() - 15, 8) + stem.substr(stem.size() - 6);
    if (std::all_of(t.begin(), t.end(), [](char c) { return c >= '0' && c <= '9'; })) {
      d = {std::stoi(t.substr(0, 4)), std::stoi(t.substr(4, 2)), std::stoi(t.substr(6, 2)), std::stoi(t.substr(8, 2)),
           std::stoi(t.substr(10, 2)), std::stoi(t.substr(12, 2))};
    }
  }
  return d;
}

// A textDescriptionType tag (ICC v2; ICC.1:2001-04 6.5.17) holding description as its ASCII text, with empty Unicode
// and ScriptCode parts.
static std::vector<uint8_t> icc_desc_tag(const std::string& description) {
  // The ASCII part holds 7-bit text (ICC.1:2001-04 6.5.17): each character outside it (a UTF-8 material name's) is
  // written as one '?', as the station's write_icc writes it (Python's encode("ascii", "replace")).
  std::string ascii;
  for (const char ch : description) {
    const unsigned char u = (unsigned char)ch;
    if (u < 0x80) ascii += ch;
    else if (u >= 0xc0) ascii += '?';   // a character's first byte; its continuation bytes (0x80 to 0xbf) are dropped
  }
  std::vector<uint8_t> desc = {'d', 'e', 's', 'c', 0, 0, 0, 0};
  put_u32(desc, (uint32_t)ascii.size() + 1);
  desc.insert(desc.end(), ascii.begin(), ascii.end());
  desc.insert(desc.end(), 1 + 8 + 3 + 67, 0);
  return desc;
}

// A profile from its 128-byte header and its tags in order (each tag's data on a 4-byte boundary); the header's
// size field is set.
static std::vector<uint8_t> icc_assemble(std::vector<uint8_t> icc,
                                         const std::vector<std::pair<std::string, std::vector<uint8_t>>>& tags) {
  std::vector<uint8_t> table_bytes, body;
  const size_t start = 128 + 4 + 12 * tags.size();
  for (const auto& t : tags) {
    table_bytes.insert(table_bytes.end(), t.first.begin(), t.first.begin() + 4);
    put_u32(table_bytes, (uint32_t)(start + body.size()));
    put_u32(table_bytes, (uint32_t)t.second.size());
    body.insert(body.end(), t.second.begin(), t.second.end());
    while (body.size() % 4) body.push_back(0);
  }
  icc.resize(128);
  put_u32(icc, (uint32_t)tags.size());
  icc.insert(icc.end(), table_bytes.begin(), table_bytes.end());
  icc.insert(icc.end(), body.begin(), body.end());
  const uint32_t size = (uint32_t)icc.size();
  for (int k = 0; k < 4; ++k) icc[k] = (uint8_t)(size >> (24 - 8 * k));
  return icc;
}

// The layout is ICC.1:2001-04's (version 2.4.0, 02400000h, 6.1.3): the 128-byte header (6.1), the tag table, and the
// tags A2B0 as a lut16Type (mft2, 6.5.7), cprt as a textType (6.5.18) and wtpt as an XYZType (6.5.26).
std::vector<uint8_t> write_print_icc(const PrintCurves& curves, const std::vector<double>& table,
                                     const std::string& description, const std::string& copyright,
                                     const std::array<int, 6>& date) {
  const int n = (int)curves[0].size();
  std::vector<uint8_t> a2b0 = {'m', 'f', 't', '2', 0, 0, 0, 0, 3, 3, (uint8_t)kPrintIccCube, 0};
  for (int i = 0; i < 9; ++i) put_s15(a2b0, i % 4 == 0 ? 1.0 : 0.0);
  a2b0.push_back((uint8_t)(n >> 8));
  a2b0.push_back((uint8_t)(n & 255));
  a2b0.push_back(0);
  a2b0.push_back(2);
  for (int c = 0; c < 3; ++c)
    for (double v : curves[c]) put_u16(a2b0, v);
  for (double v : table) put_u16(a2b0, v / negicc::kPcsScale);
  for (int c = 0; c < 3; ++c) {
    put_u16(a2b0, 0.0);
    put_u16(a2b0, 1.0);
  }
  std::vector<uint8_t> cprt = {'t', 'e', 'x', 't', 0, 0, 0, 0};
  cprt.insert(cprt.end(), copyright.begin(), copyright.end());
  cprt.push_back(0);
  std::vector<uint8_t> wtpt = {'X', 'Y', 'Z', ' ', 0, 0, 0, 0};
  for (double v : negicc::kPcsWhite) put_s15(wtpt, v);
  std::vector<uint8_t> icc;
  put_u32(icc, 0);   // the size: icc_assemble sets it
  put_u32(icc, 0);
  put_u32(icc, 0x02400000);
  for (const char* s : {"scnr", "RGB ", "XYZ "}) icc.insert(icc.end(), s, s + 4);
  for (int v : date) {
    icc.push_back((uint8_t)(v >> 8));
    icc.push_back((uint8_t)(v & 255));
  }
  icc.insert(icc.end(), {'a', 'c', 's', 'p'});
  icc.insert(icc.end(), 24, 0);
  put_u32(icc, 0);
  for (double v : negicc::kPcsWhite) put_s15(icc, v);
  icc.insert(icc.end(), 48, 0);
  return icc_assemble(std::move(icc), {{"desc", icc_desc_tag(description)}, {"cprt", std::move(cprt)},
                                       {"wtpt", std::move(wtpt)}, {"A2B0", std::move(a2b0)}});
}

bool set_icc_wtpt(std::vector<uint8_t>& icc, const double xyz[3]) {
  if (icc.size() < 132) return false;
  for (int c = 0; c < 3; ++c)
    if (!std::isfinite(xyz[c]) || xyz[c] < -32768.0 || xyz[c] > 32767.99998474121) return false;
  const uint32_t n = get_u32(icc, 128);
  for (uint32_t i = 0; i < n && 144 + 12 * i <= icc.size(); ++i) {
    if (std::memcmp(icc.data() + 132 + 12 * i, "wtpt", 4) != 0) continue;
    const size_t off = get_u32(icc, 136 + 12 * i);
    if (off + 20 > icc.size() || std::memcmp(icc.data() + off, "XYZ ", 4) != 0) return false;
    for (int c = 0; c < 3; ++c) {
      const double scaled = std::clamp(xyz[c] * 65536.0, -2147483648.0, 2147483647.0);
      const int32_t v = (int32_t)std::lround(scaled);
      const uint32_t u = (uint32_t)v;
      icc[off + 8 + 4 * c] = (uint8_t)(u >> 24);
      icc[off + 9 + 4 * c] = (uint8_t)(u >> 16);
      icc[off + 10 + 4 * c] = (uint8_t)(u >> 8);
      icc[off + 11 + 4 * c] = (uint8_t)u;
    }
    return true;
  }
  return false;
}

void print_paper_xyz(const PrintMaterial& m, double xyz[3]) {
  double least[3] = {0.0, 0.0, 0.0};
  for (int c = 0; c < 3; ++c)
    if (!m.curves[c].empty()) least[c] = *std::min_element(m.curves[c].begin(), m.curves[c].end());
  amounts_to_xyz(m, least, xyz);
}

bool scale_print_icc_table(std::vector<uint8_t>& icc, const double k[3]) {
  const size_t off = a2b0_lut16(icc);
  if (!off) return false;
  for (int c = 0; c < 3; ++c)
    if (!std::isfinite(k[c]) || !(k[c] > 0.0)) return false;
  const size_t n_in = (size_t)icc[off + 48] << 8 | icc[off + 49];
  const size_t grid = icc[off + 10];
  const size_t at = off + 52 + 6 * n_in;
  const size_t count = grid * grid * grid * 3;
  if (at + 2 * count > icc.size()) return false;
  for (size_t i = 0; i < count; ++i) {
    const size_t p = at + 2 * i;
    const long code = (long)icc[p] << 8 | icc[p + 1];
    const long q = std::lround(std::min(65535.0, (double)code * k[i % 3]));
    icc[p] = (uint8_t)(q >> 8);
    icc[p + 1] = (uint8_t)(q & 0xff);
  }
  return true;
}

bool set_print_table(PrintProfile& p, const std::vector<float>& table) {
  if (table.size() != p.prof.clut.size()) return false;
  for (float v : table)
    if (!std::isfinite(v)) return false;
  const size_t off = a2b0_lut16(p.icc);
  if (off) {
    const size_t n_in = (size_t)p.icc[off + 48] << 8 | p.icc[off + 49];
    const size_t grid = p.icc[off + 10];
    const size_t at = off + 52 + 6 * n_in;
    if (grid * grid * grid * 3 != table.size() || at + 2 * table.size() > p.icc.size()) return false;
    for (size_t i = 0; i < table.size(); ++i) {
      if (table[i] == p.prof.clut[i]) continue;
      const size_t q = at + 2 * i;
      const double code = (double)((long)p.icc[q] << 8 | p.icc[q + 1]);
      const long c = std::lround(std::clamp(code + 65535.0 * ((double)table[i] - p.prof.clut[i]), 0.0, 65535.0));
      p.icc[q] = (uint8_t)(c >> 8);
      p.icc[q + 1] = (uint8_t)(c & 0xff);
    }
  }
  p.prof.clut = table;
  p.prof.rebind_pointers();
  return true;
}

bool set_print_icc_curves(std::vector<uint8_t>& icc, const PrintCurves& curves) {
  const size_t off = a2b0_lut16(icc);
  if (!off) return false;
  const size_t n = (size_t)icc[off + 48] << 8 | icc[off + 49];
  if (n != curves[0].size() || n != curves[1].size() || n != curves[2].size() || off + 52 + 6 * n > icc.size())
    return false;
  std::vector<uint8_t> codes;
  codes.reserve(6 * n);
  for (int c = 0; c < 3; ++c)
    for (double v : curves[c]) put_u16(codes, v);
  std::copy(codes.begin(), codes.end(), icc.begin() + (long)(off + 52));
  return true;
}

bool print_profile(const ProfileBundle& bundle, const PrintChoice& print, PrintProfile& out, std::string& err) {
  if (!bundle.grey_balance.present) {
    return err = "the profile bundle has no grey_balance_curves (a print ICC is computed from them): rebuild it with "
                 "the profile-building tools", false;
  }
  if (!bundle.density_matrix[kDensityApd].present || !bundle.film_model.present) {
    return err = "the profile bundle has no APD matrix or film_model: rebuild it with the profile-building "
                 "tools", false;
  }
  // The material: a built-in one by id, or a spektrafilm print profile by its path, with its settings.
  PrintMaterial material;
  std::string file_sha256;
  if (!load_print_material(print, bundle, material, err, &file_sha256)) return false;
  const double* p = apd_print_matrix(bundle, material);
  if (!p) {
    const std::string& why = material.no_print_matrix[kDensityApd];
    return err = why.empty() ? "no print matrix for the bundle's film" : why, false;
  }
  // Paper_c reads the print's curve at aim_c - eta_c alpha, eta_c the sum of row c of the print matrix (paper_curve):
  // finite entries whose sum passes the range of a double give none (inf times the alpha of 0).
  for (int c = 0; c < 3; ++c) {
    if (!std::isfinite(p[c * 3] + p[c * 3 + 1] + p[c * 3 + 2])) {
      return err = "row " + std::to_string(c) + " of the print matrix on " + control_escaped(material.name) + " for " +
                   density_measure_key(kDensityApd) + " sums to a number that is not finite", false;
    }
  }
  // Paper_c divides by its top, the print's density at the film's brightest: one not above 0 gives no curve.
  const PrintCurves paper = paper_curve(material, p);
  for (int c = 0; c < 3; ++c) {
    if (!std::all_of(paper[c].begin(), paper[c].end(), [](double v) { return std::isfinite(v); })) {
      return err = "the print's curve of layer " + std::to_string(c) + " through the film's print matrix is not "
                   "finite (its density at the film's brightest is not above 0)", false;
    }
  }
  // The correction that holds the print's greys neutral (print_neutral), which the table carries. A table material's
  // table is a look whose greys are its own: it is used as it is (null, no correction).
  const double* m_apd = bundle.density_matrix[kDensityApd].m;
  const std::shared_ptr<const PrintNeutral> neutral =
      material.table_n > 0 ? nullptr : print_neutral(material, p, m_apd);
  if (neutral && !neutral->not_held.empty()) {
    log_warn("The greys of %s are not held neutral (%s): it prints without that correction\n",
             control_escaped(print.material).c_str(), neutral->not_held.c_str());
  }
  const double n0 = bundle.normalization_target / 65535.0;
  auto bracket_of = [&](const std::string& name) -> const DensityBracket* {
    for (const DensityBracket& b : bundle.density_brackets)
      if (b.name == name) return &b;
    return nullptr;
  };
  // The table, computed here from the material; its metadata or kind says where its tables come from.
  const std::string source = material.icc_source.empty() ? material.kind->source : material.icc_source;
  const std::string description = bundle.key + " printed on " + material.name + " (" + source + ")";
  const std::string copyright = material.icc_copyright.empty() ? material.kind->copyright : material.icc_copyright;
  // Built in a profile of its own and moved into out only when every step has passed: on a failure out is as it was.
  PrintProfile built;
  built.id = material.id;
  built.name = material.name;
  built.own_greys = material.table_n > 0;
  built.gains_held = material.gains_held;
  built.value = print_settings_value(print, material);
  built.settings = print_settings_record(material);
  if (is_print_file(print.material)) {
    built.file = print.material;
    built.file_sha256 = file_sha256;   // of the text the material was loaded from
    built.computed_from = print.material;
  } else {
    built.computed_from = "[built-in] " + material.kind->built_in_file(material.id);
  }
  const bool bracketless = bundle.targets.empty() || !bundle.has_scene_profiles;
  double base_a_mid = 0.0;
  double base_tilt[3] = {0.0, 0.0, 0.0};
  if (bracketless) {
    base_a_mid = synthetic_mid_apd(bundle);
  } else {
    const DensityBracket* mid = bracket_of(bundle.targets[bundle.targets.size() / 2].name);
    if (!mid) return err = "the profile bundle has no density_matrices.brackets entry for its middle bracket", false;
    base_a_mid = bracket_mid_apd(bundle, *mid);
    for (int c = 0; c < 3; ++c) base_tilt[c] = mid->tilt[c];
  }
  const std::vector<double> table = print_table(material, p, m_apd, paper, neutral.get());
  if (table.empty()) {
    return err = "the print's colours computed from the film's print matrix and the print material are not "
                 "finite", false;
  }
  const std::vector<uint8_t> base =
      write_print_icc(bracket_print_curves(bundle.grey_balance, paper, base_a_mid, n0, base_tilt, nullptr, nullptr,
                                           kPrintIccPoints),
                      table, description, copyright, bundle_date(bundle));
  // The print is made relative to its paper's white, which divides by it: as the print's ICC, the table needs
  // one. A paper whose colour under the viewing light, adapted to D50, has an X, Y or Z at or below 0 has none.
  if (!lut16_has_paper_white(base, a2b0_lut16(base))) {
    size_t best = 0;
    for (size_t i = 1; i < table.size() / 3; ++i)
      if (table[3 * i + 1] > table[3 * best + 1]) best = i;
    char xyz[96];
    std::snprintf(xyz, sizeof xyz, "%g %g %g", table[3 * best], table[3 * best + 1], table[3 * best + 2]);
    return err = "the print's table computed for the bundle has no paper white: its brightest node, XYZ D50 " +
                 std::string(xyz) + ", has an X, Y or Z the ICC holds at 0 (the paper under " +
                 material.viewing_illuminant + ")", false;
  }
  if (!bracketless) {
    for (const BundleTarget& t : bundle.targets) {
      const DensityBracket* b = bracket_of(t.name);
      if (!b)
        return err = "the profile bundle has no density_matrices.brackets entry for " + control_escaped(t.name), false;
      built.continuum.a_mid.push_back(bracket_mid_apd(bundle, *b));
      built.continuum.tilt.push_back({b->tilt[0], b->tilt[1], b->tilt[2]});
    }
  }
  // Populate built.prof's 45^3 cLUT from base's coded lut16 table so to_paper_white selects the exact same brightest
  // node and scales both built.prof and built.icc identically to the embedded ICC v2 profile (preserving 90/90 PCS
  // paper-white exactness and byte-identical embedded ICCs), then populate built.prof.in_trc at kPrintTrcPoints
  // (65536) in float precision.
  const size_t lut_off = a2b0_lut16(base);
  if (!lut_off) return err = "the print ICC has no A2B0 lut16 table", false;
  const size_t lut_n_in = (size_t)base[lut_off + 48] << 8 | base[lut_off + 49];
  const size_t lut_grid = base[lut_off + 10];
  const size_t lut_at = lut_off + 52 + 6 * lut_n_in;
  const size_t lut_count = lut_grid * lut_grid * lut_grid * 3;
  if (lut_count != table.size() || lut_at + 2 * lut_count > base.size()) {
    return err = "the print ICC A2B0 table is truncated", false;
  }
  built.prof = ParsedFilmProfile{};
  built.prof.data.has_profile = 1;
  for (int c = 0; c < 3; ++c) {
    built.prof.data.clut_dim[c] = (int)lut_grid;
    built.prof.out_trc[c] = {0.0f, 1.0f};
    built.prof.data.out_trc_size[c] = 2;
  }
  built.prof.clut.resize(lut_count);
  for (size_t i = 0; i < lut_count; ++i) {
    const size_t p_off = lut_at + 2 * i;
    const uint16_t code = (uint16_t)(((unsigned)base[p_off] << 8) | base[p_off + 1]);
    built.prof.clut[i] = (float)code / 65535.0f;
  }
  built.prof.rebind_pointers();
  if (!to_paper_white(built.prof, built.paper_xyz)) {
    return err = "the print ICC has no paper white (its brightest node has an X, Y or Z of 0)", false;
  }
  built.icc = base;
  double k[3];
  for (int c = 0; c < 3; ++c) k[c] = negicc::kPcsWhite[c] / built.paper_xyz[c];
  if (!scale_print_icc_table(built.icc, k)) {
    return err = "the print ICC cannot be made relative to its paper's white", false;
  }
  set_icc_wtpt(built.icc, built.paper_xyz);
  built.neutral = neutral;
  built.continuum.g = bundle.grey_balance;
  built.continuum.paper = paper;
  built.continuum.n0 = n0;
  built.continuum.set_curves_at(base_a_mid, built.prof, nullptr);
  out = std::move(built);
  return true;
}

bool to_paper_white(ParsedFilmProfile& p, double* paper_xyz) {
  if (p.clut.size() < 3) return true;      // no table to scale
  const double* d50 = negicc::kPcsWhite;   // the white the outputs write at full scale
  size_t best = 0;
  for (size_t i = 1; i < p.clut.size(); i += 3)
    if (p.clut[i] > p.clut[best * 3 + 1]) best = i / 3;
  double base[3], k[3];
  for (int c = 0; c < 3; ++c) {
    base[c] = (double)p.clut[best * 3 + c] * negicc::kPcsScale;   // in double
    if (!(base[c] > 0.0)) return false;
  }
  for (int c = 0; c < 3; ++c) {
    k[c] = d50[c] / base[c];
    if (paper_xyz) paper_xyz[c] = base[c];
  }
  for (size_t i = 0; i < p.clut.size(); ++i) p.clut[i] *= (float)k[i % 3];
  p.rebind_pointers();
  return true;
}


// ---- The print's exposure and its curves (DESIGN.md 5.5) ------------------------------------------------------------

void PrintContinuum::tilt_at(double a, double t[3]) const { print_tilt_at(a_mid, tilt, a, t); }

PrintCurves PrintContinuum::curves_at(double a, const double gains[3], int points) const {
  static const double zero[3] = {0.0, 0.0, 0.0};
  if (a_mid.empty()) return bracket_print_curves(g, paper, a, n0, zero, gains, &scene, points);
  double t[3];
  tilt_at(a, t);
  return bracket_print_curves(g, paper, a, n0, t, gains, &scene, points);
}

double PrintContinuum::value_at(double a, const double t[3], double gain, int c, double v,
                                const PrintSceneCurve* curve) const {
  return print_curve_value(g, paper, a, n0, t[c], gain, c, v, curve);
}

void PrintContinuum::trc_at(double a, const double gains[3], std::vector<float> trc[3], int points) const {
  const int n = std::max(points, 2);
  const double ramp = print_curve_ramp(n);
  const PrintGridCache* cache = print_grid_cache(n);
  const double dl_max = -std::log10(1e-7 / n0);
  double t[3] = {0.0, 0.0, 0.0};
  if (!a_mid.empty()) tilt_at(a, t);
  for (int c = 0; c < 3; ++c) {
    const double gain = gains ? gains[c] : 1.0;
    const double dl_shift = std::log10(gain / n0);
    trc[c].resize((size_t)n);
    double run = -INFINITY;
    for (int i = 0; i < n; ++i) {
      run = std::max(run, print_curve_entry_cached(g, paper, a, n0, t[c], gain, dl_shift, dl_max, c, i, n, &scene,
                                                   cache));
      trc[c][(size_t)i] = print_trc_float(run + ramp * i);
    }
  }
}

void PrintContinuum::trc_entries_at(double a, const double gains[3], const int k[3], float out[3][2],
                                    int points) const {
  const int n = std::max(points, 2);
  const double ramp = print_curve_ramp(n);
  const PrintGridCache* cache = print_grid_cache(n);
  const double dl_max = -std::log10(1e-7 / n0);
  double t[3] = {0.0, 0.0, 0.0};
  if (!a_mid.empty()) tilt_at(a, t);
  for (int c = 0; c < 3; ++c) {
    const double gain = gains ? gains[c] : 1.0;
    const double dl_shift = std::log10(gain / n0);
    // The curve is held non-decreasing by a running maximum from its first entry (bracket_print_curves). With the
    // grey balance curve's column rising, Paper_c falling and 1 + tilt not below 0, as every built-in bundle and
    // material has them, each entry is already its running maximum, so two entries are computed; otherwise every
    // entry up to them. (A tilt below -1 turns alpha around, so the entries fall from the first.) The fitted curves
    // are monotonic, but the knee's round trip in float can step back by a last bit where a curve meets the identity
    // at the base: with them, every entry.
    const std::vector<double>& gc = g.apd[c];
    const std::vector<double>& pc = paper[c];
    bool rising = 1.0 + t[c] >= 0.0 && !(c > 0 && scene.active());
    for (size_t i = 1; i < gc.size() && rising; ++i) rising = gc[i] >= gc[i - 1];
    for (size_t i = 1; i < pc.size() && rising; ++i) rising = pc[i] <= pc[i - 1];
    double run = -INFINITY;
    for (int i = rising ? k[c] : 0; i <= k[c] + 1; ++i) {
      run = std::max(run, print_curve_entry_cached(g, paper, a, n0, t[c], gain, dl_shift, dl_max, c, i, n, &scene,
                                                   cache));
      if (i >= k[c]) out[c][i - k[c]] = print_trc_float(run + ramp * i);
    }
  }
}

void PrintContinuum::apply_trc_at(double a, const double gains[3], const Rgb* in, Rgb* out, int count,
                                  int points) const {
  if (count <= 0) return;
  const int n = std::max(points, 2);
  const double ramp = print_curve_ramp(n);
  const PrintGridCache* cache = print_grid_cache(n);
  const double dl_max = -std::log10(1e-7 / n0);
  double t[3] = {0.0, 0.0, 0.0};
  if (!a_mid.empty()) tilt_at(a, t);
  const float scale_n = (float)(n - 1);
  for (int c = 0; c < 3; ++c) {
    const double gain = gains ? gains[c] : 1.0;
    const double dl_shift = std::log10(gain / n0);
    const std::vector<double>& gc = g.apd[c];
    const std::vector<double>& pc = paper[c];
    bool rising = 1.0 + t[c] >= 0.0 && !(c > 0 && scene.active());
    for (size_t i = 1; i < gc.size() && rising; ++i) rising = gc[i] >= gc[i - 1];
    for (size_t i = 1; i < pc.size() && rising; ++i) rising = pc[i] <= pc[i - 1];
    if (rising) {
      const float max_kf = (float)(n - 2);
      for (int p = 0; p < count; ++p) {
        const float val = c == 0 ? in[p].r : (c == 1 ? in[p].g : in[p].b);
        const float scaled = val * scale_n;
        const float clamped = !(scaled > 0.0f) ? 0.0f : (scaled > max_kf ? max_kf : scaled);
        int k = (int)clamped;
        if (k > n - 2) k = n - 2;
        const float delta = scaled - (float)k;
        const float y0 = print_trc_float(
            print_curve_entry_cached(g, paper, a, n0, t[c], gain, dl_shift, dl_max, c, k, n, &scene, cache) +
            ramp * k);
        const float y1 = print_trc_float(
            print_curve_entry_cached(g, paper, a, n0, t[c], gain, dl_shift, dl_max, c, k + 1, n, &scene, cache) +
            ramp * (k + 1));
        const float res = y0 * (1.0f - delta) + y1 * delta;
        if (c == 0) out[p].r = res;
        else if (c == 1) out[p].g = res;
        else out[p].b = res;
      }
    } else {
      std::vector<float> tbl((size_t)n);
      double run = -INFINITY;
      for (int i = 0; i < n; ++i) {
        run = std::max(run, print_curve_entry_cached(g, paper, a, n0, t[c], gain, dl_shift, dl_max, c, i, n, &scene,
                                                     cache));
        tbl[(size_t)i] = print_trc_float(run + ramp * i);
      }
      for (int p = 0; p < count; ++p) {
        const float val = c == 0 ? in[p].r : (c == 1 ? in[p].g : in[p].b);
        const float res = apply_trc(val, tbl.data(), n);
        if (c == 0) out[p].r = res;
        else if (c == 1) out[p].g = res;
        else out[p].b = res;
      }
    }
  }
}

void PrintContinuum::scene_u_max_at(const int k[3], double u_max[3][2], int points) const {
  const int n = std::max(points, 2);
  const PrintGridCache* cache = print_grid_cache(n);
  for (int c = 0; c < 3; ++c) {
    const int kc = std::clamp(k[c], 0, n - 2);
    if (c == 0 || !scene.active()) {
      u_max[c][0] = cache ? cache->u[(size_t)kc] : print_unknee((double)kc / (n - 1));
      u_max[c][1] = cache ? cache->u[(size_t)(kc + 1)] : print_unknee((double)(kc + 1) / (n - 1));
      continue;
    }
    double run = -INFINITY;
    for (int i = 0; i <= kc + 1; ++i) {
      const double u_raw = cache ? cache->u[(size_t)i] : print_unknee((double)i / (n - 1));
      run = std::max(run, scene.apply(c, u_raw));
      if (i >= kc) u_max[c][i - kc] = run;
    }
  }
}

void PrintContinuum::trc_entries_at_u_max(double a, const double gains[3], const int k[3], const double u_max[3][2],
                                          float out[3][2], int points) const {
  const int n = std::max(points, 2);
  const double ramp = print_curve_ramp(n);
  double t[3] = {0.0, 0.0, 0.0};
  if (!a_mid.empty()) tilt_at(a, t);
  bool fast_ok = true;
  for (int c = 0; c < 3 && fast_ok; ++c) {
    if (!(1.0 + t[c] >= 0.0)) { fast_ok = false; break; }
    const std::vector<double>& gc = g.apd[c];
    const std::vector<double>& pc = paper[c];
    for (size_t i = 1; i < gc.size() && fast_ok; ++i) fast_ok = gc[i] >= gc[i - 1];
    for (size_t i = 1; i < pc.size() && fast_ok; ++i) fast_ok = pc[i] <= pc[i - 1];
  }
  if (!fast_ok) {
    trc_entries_at(a, gains, k, out, points);
    return;
  }
  const PrintGridCache* cache = print_grid_cache(n);
  const double dl_max = -std::log10(1e-7 / n0);
  for (int c = 0; c < 3; ++c) {
    const double gain = gains ? gains[c] : 1.0;
    const double dl_shift = std::log10(gain / n0);
    const bool use_cache = cache && (c == 0 || !scene.active());
    const int kc = std::clamp(k[c], 0, n - 2);
    for (int s = 0; s < 2; ++s) {
      const double dl = use_cache ? std::min(cache->neg_log10_u[(size_t)(kc + s)] - dl_shift, dl_max)
                                  : -std::log10(std::max(u_max[c][s] * gain, 1e-7) / n0);
      const double alpha = (on_grid(g.apd[c], g.start, g.step, dl) - a) * (1.0 + t[c]);
      const double val = on_grid(paper[c], kPaperAlphaStart, kPaperAlphaStep, alpha);
      out[c][s] = print_trc_float(val + ramp * (kc + s));
    }
  }
}

PrintTrcEvaluator::PrintTrcEvaluator(const PrintContinuum& pc, const double gains[3], int points)
    : pc_(&pc), points_(std::max(points, 2)) {
  if (gains) {
    for (int c = 0; c < 3; ++c) gains_[c] = gains[c];
  }
  if (!pc.scene.active()) return;
  pc_plain_ = pc;
  pc_plain_.scene = PrintSceneCurve{};
  const PrintGridCache* cache = print_grid_cache(points_);
  for (int c = 1; c < 3; ++c) {
    const std::vector<double>& paper = pc.paper[c];
    bool falling = true;
    for (size_t i = 1; i < paper.size() && falling; ++i) falling = paper[i] <= paper[i - 1];
    paper_falling_[c] = falling;
    if (!falling) continue;
    // Because (x - A) * (1 + t) is non-decreasing in x for 1 + t >= 0 and Paper_c is non-increasing in alpha,
    // max_{j <= i} Paper_c((x_j - A) * (1 + t)) == Paper_c((min_{j <= i} x_j - A) * (1 + t)) bit-for-bit,
    // and min_{j <= i} x_j depends only on (pc, gains, scene), not on A.
    x_min_[c].resize((size_t)points_);
    double run_min = INFINITY;
    for (int i = 0; i < points_; ++i) {
      double u = cache ? cache->u[(size_t)i] : print_unknee((double)i / (points_ - 1));
      u = pc.scene.apply(c, u);
      const double dl = -std::log10(std::max(u * gains_[c], 1e-7) / pc.n0);
      run_min = std::min(run_min, on_grid(pc.g.apd[c], pc.g.start, pc.g.step, dl));
      x_min_[c][(size_t)i] = run_min;
    }
  }
}

void PrintTrcEvaluator::apply(double a, const Rgb* in, Rgb* out, int count) const {
  if (!pc_ || count <= 0) return;
  if (!pc_->scene.active()) {
    pc_->apply_trc_at(a, gains_, in, out, count, points_);
    return;
  }
  double t[3] = {0.0, 0.0, 0.0};
  if (!pc_->a_mid.empty()) pc_->tilt_at(a, t);
  if (paper_falling_[1] && paper_falling_[2] && 1.0 + t[1] >= 0.0 && 1.0 + t[2] >= 0.0) {
    pc_plain_.apply_trc_at(a, gains_, in, out, count, points_);
    const float scale_n = (float)(points_ - 1);
    const float max_kf = (float)(points_ - 2);
    const double ramp = print_curve_ramp(points_);
    for (int c = 1; c < 3; ++c) {
      const std::vector<double>& paper = pc_->paper[c];
      const std::vector<double>& xmin = x_min_[c];
      const double slope = 1.0 + t[c];
      for (int p = 0; p < count; ++p) {
        const float val = c == 1 ? in[p].g : in[p].b;
        const float scaled = val * scale_n;
        const float clamped = !(scaled > 0.0f) ? 0.0f : (scaled > max_kf ? max_kf : scaled);
        int k = (int)clamped;
        if (k > points_ - 2) k = points_ - 2;
        const float delta = scaled - (float)k;
        const float y0 = print_trc_float(
            on_grid(paper, kPaperAlphaStart, kPaperAlphaStep, (xmin[(size_t)k] - a) * slope) + ramp * k);
        const float y1 = print_trc_float(
            on_grid(paper, kPaperAlphaStart, kPaperAlphaStep, (xmin[(size_t)k + 1] - a) * slope) + ramp * (k + 1));
        const float res = y0 * (1.0f - delta) + y1 * delta;
        if (c == 1) out[p].g = res;
        else out[p].b = res;
      }
    }
  } else {
    pc_->apply_trc_at(a, gains_, in, out, count, points_);
  }
}

void PrintContinuum::set_curves_at(double a, ParsedFilmProfile& prof, const double gains[3], int points) const {
  trc_at(a, gains, prof.in_trc, points);
  for (int c = 0; c < 3; ++c) prof.data.in_trc_size[c] = (int)prof.in_trc[c].size();
  prof.rebind_pointers();
}

double PrintContinuum::a_lo() const {
  return g.apd[1].empty() ? 0.0 : *std::min_element(g.apd[1].begin(), g.apd[1].end());
}
double PrintContinuum::a_hi() const {
  return g.apd[1].empty() ? 0.0 : *std::max_element(g.apd[1].begin(), g.apd[1].end());
}

double print_a_showing(PrintProfile& p, const double d[3], double y, double* shown, bool* at_end) {
  const PrintContinuum& pc = p.continuum;
  const Rgb film = apply_knee({(float)(pc.n0 * std::pow(10.0, -d[0])), (float)(pc.n0 * std::pow(10.0, -d[1])),
                               (float)(pc.n0 * std::pow(10.0, -d[2]))}, kKnee);
  ::ProfileData no_in = p.prof.data;
  for (int c = 0; c < 3; ++c) {
    no_in.in_trc[c] = nullptr;
    no_in.in_trc_size[c] = 0;
  }
  const PrintTrcEvaluator eval(pc, nullptr);
  auto shows = [&](double a) {
    Rgb mapped{};
    eval.apply(a, &film, &mapped, 1);
    return (double)apply_profile(no_in, mapped).g;
  };
  double lo = pc.a_lo(), hi = pc.a_hi();
  if (at_end) *at_end = !(shows(lo) >= y && shows(hi) <= y);
  for (int it = 0; it < 60; ++it) {
    const double a = 0.5 * (lo + hi);
    if (shows(a) > y) lo = a; else hi = a;
  }
  const double a = 0.5 * (lo + hi);
  p.continuum.set_curves_at(a, p.prof, nullptr);
  const double s = (double)apply_profile(p.prof.data, film).g;
  if (shown) *shown = s;
  return a;
}

}  // namespace negicc
