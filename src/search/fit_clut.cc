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


#include "search/fit_clut.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <vector>

#include "common.h"
#include "convert/preview_renderer.h"
#include "print/print_material.h"
#include "profiles/profile_bundle.h"
#include "search/scene_search.h"
#include "search/search_common.h"

namespace negicc {

// ---- The CLUT fit (--fit_clut; fit_clut.h, DESIGN.md 4.4) -------------------------------------------------------

namespace {

// linear_srgb_to_lab's matrix and white in double, and its inverse (the CLUT fit moves a colour in that Lab and back).
constexpr double kClutFitRgbToXyz[9] = {0.412453, 0.357580, 0.180423, 0.212671, 0.715160, 0.072169,
                                        0.019334, 0.119193, 0.950227};
constexpr double kClutFitXn = 0.950456, kClutFitZn = 1.088754;

struct ClutFitMatrices {
  double xyz_to_rgb[9];   // the inverse of kClutFitRgbToXyz
  double pcs_to_rgb[9];   // the inverse of linear_srgb_to_pcs, in double
  ClutFitMatrices() {
    invert3(kClutFitRgbToXyz, xyz_to_rgb);
    double to_pcs[9];
    for (int c = 0; c < 3; ++c) {
      const double e[3] = {c == 0 ? 1.0 : 0.0, c == 1 ? 1.0 : 0.0, c == 2 ? 1.0 : 0.0};
      double x[3];
      linear_srgb_to_pcs(e, x);
      for (int r = 0; r < 3; ++r) to_pcs[r * 3 + c] = x[r];
    }
    invert3(to_pcs, pcs_to_rgb);
  }
};
const ClutFitMatrices& clut_fit_matrices() {
  static const ClutFitMatrices m;
  return m;
}

double clut_fit_f(double t) { return t > kLabEpsilon ? std::cbrt(t) : (kLabKappa * t + 16.0) / 116.0; }
double clut_fit_finv(double f) {
  const double f3 = f * f * f;
  return f3 > kLabEpsilon ? f3 : (116.0 * f - 16.0) / kLabKappa;
}

void clut_fit_rgb_to_lab(const double rgb[3], double lab[3]) {
  const double* m = kClutFitRgbToXyz;
  const double X = (m[0] * rgb[0] + m[1] * rgb[1] + m[2] * rgb[2]) / kClutFitXn;
  const double Y = m[3] * rgb[0] + m[4] * rgb[1] + m[5] * rgb[2];
  const double Z = (m[6] * rgb[0] + m[7] * rgb[1] + m[8] * rgb[2]) / kClutFitZn;
  const double fx = clut_fit_f(X), fy = clut_fit_f(Y), fz = clut_fit_f(Z);
  lab[0] = Y > kLabEpsilon ? 116.0 * fy - 16.0 : kLabKappa * Y;
  lab[1] = 500.0 * (fx - fy);
  lab[2] = 200.0 * (fy - fz);
}

void clut_fit_lab_to_rgb(const double lab[3], double rgb[3]) {
  const double fy = (lab[0] + 16.0) / 116.0, fx = fy + lab[1] / 500.0, fz = fy - lab[2] / 200.0;
  const double xyz[3] = {kClutFitXn * clut_fit_finv(fx), clut_fit_finv(fy), kClutFitZn * clut_fit_finv(fz)};
  const double* m = clut_fit_matrices().xyz_to_rgb;
  for (int r = 0; r < 3; ++r) rgb[r] = m[r * 3] * xyz[0] + m[r * 3 + 1] * xyz[1] + m[r * 3 + 2] * xyz[2];
}

// The local-linear Gaussian kernel regression over L* of v (two channels, weights w) at Lq: the curve, and the kernel's
// sum E. Where the cells give no slope (all at one L*), the kernel mean.
void clut_fit_local_linear(const std::vector<double>& L, const std::vector<double>& w0, const std::vector<double>& w1,
                           const std::vector<double>& v0, const std::vector<double>& v1, double h, double Lq,
                           double out[2], double* evidence) {
  double S[2][3] = {}, T[2][2] = {}, E = 0.0;
  const double k = -0.5 / (h * h);
  for (size_t i = 0; i < L.size(); ++i) {
    const double x = L[i] - Lq;
    const double K = std::exp(k * x * x);
    E += K;
    const double w[2] = {K * w0[i], K * w1[i]}, v[2] = {v0[i], v1[i]};
    for (int c = 0; c < 2; ++c) {
      S[c][0] += w[c];
      S[c][1] += w[c] * x;
      S[c][2] += w[c] * x * x;
      T[c][0] += w[c] * v[c];
      T[c][1] += w[c] * x * v[c];
    }
  }
  for (int c = 0; c < 2; ++c) {
    const double det = S[c][0] * S[c][2] - S[c][1] * S[c][1];
    const bool ok = det > 1e-9 * std::max(S[c][0] * S[c][2], 1e-300);
    out[c] = ok ? (S[c][2] * T[c][0] - S[c][1] * T[c][1]) / det : T[c][0] / std::max(S[c][0], 1e-300);
  }
  if (evidence) *evidence = E;
}

// The cells the CLUT fit and its scale read: a finite render, field and a positive, finite sigma in a* and b*.
bool clut_fit_cell_ok(const double* lab, const float* mu, const float* sigma) {
  return std::isfinite(lab[0]) && std::isfinite(lab[1]) && std::isfinite(lab[2]) && std::isfinite(mu[1]) &&
         std::isfinite(mu[2]) && std::isfinite(sigma[1]) && std::isfinite(sigma[2]) && sigma[1] > 0.0f &&
         sigma[2] > 0.0f;
}

}  // namespace

double as_recorded(double v, const char* fmt) {
  if (!std::isfinite(v)) return v;
  char buf[64];
  std::snprintf(buf, sizeof buf, fmt, v);
  return std::strtod(buf, nullptr);
}

double clut_fit_chroma_scale(int n, const double* lab, const float* mu, const float* sigma) {
  std::vector<double> L, wa, wb, ra, rb, ma, mb;
  for (int i = 0; i < n; ++i) {
    if (!clut_fit_cell_ok(lab + 3 * i, mu + 3 * i, sigma + 3 * i)) continue;
    L.push_back(lab[3 * i]);
    ra.push_back(lab[3 * i + 1]);
    rb.push_back(lab[3 * i + 2]);
    ma.push_back(mu[3 * i + 1]);
    mb.push_back(mu[3 * i + 2]);
    wa.push_back(1.0 / ((double)sigma[3 * i + 1] * sigma[3 * i + 1]));
    wb.push_back(1.0 / ((double)sigma[3 * i + 2] * sigma[3 * i + 2]));
  }
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < L.size(); ++i) {
    double sm[2], sr[2];
    clut_fit_local_linear(L, wa, wb, ma, mb, kClutFitScaleWidthL, L[i], sm, nullptr);
    clut_fit_local_linear(L, wa, wb, ra, rb, kClutFitScaleWidthL, L[i], sr, nullptr);
    const double u[2] = {ma[i] - sm[0], mb[i] - sm[1]}, v[2] = {ra[i] - sr[0], rb[i] - sr[1]};
    num += wa[i] * u[0] * v[0] + wb[i] * u[1] * v[1];
    den += wa[i] * v[0] * v[0] + wb[i] * v[1] * v[1];
  }
  return den > 0.0 ? num / std::max(den, 1e-300) : 1.0;
}

bool ClutFit::build(const ClutFitCells& c, const float* mu, const float* sigma) {
  *this = ClutFit();
  if (c.n <= 0 || !mu || !sigma || c.lab.size() < 3 * (size_t)c.n || (!c.q.empty() && c.q.size() < (size_t)c.n))
    return false;
  std::vector<double> q, ma, mb;
  for (int i = 0; i < c.n; ++i) {
    if (!clut_fit_cell_ok(&c.lab[3 * (size_t)i], mu + 3 * i, sigma + 3 * i)) continue;
    L_.push_back(c.lab[3 * (size_t)i]);
    a_.push_back(c.lab[3 * (size_t)i + 1]);
    b_.push_back(c.lab[3 * (size_t)i + 2]);
    ma.push_back(mu[3 * i + 1]);
    mb.push_back(mu[3 * i + 2]);
    wa_.push_back(1.0 / ((double)sigma[3 * i + 1] * sigma[3 * i + 1]));
    wb_.push_back(1.0 / ((double)sigma[3 * i + 2] * sigma[3 * i + 2]));
    q.push_back(c.q.empty() ? 0.0 : std::clamp(c.q[(size_t)i], 0.0, 1.0));
  }
  double sw[2] = {0.0, 0.0}, swr[2] = {0.0, 0.0};
  for (size_t i = 0; i < L_.size(); ++i) {
    sw[0] += wa_[i];
    sw[1] += wb_[i];
    swr[0] += wa_[i] * a_[i];
    swr[1] += wb_[i] * b_[i];
  }
  if (L_.empty() || !(sw[0] > 0.0) || !(sw[1] > 0.0)) {
    *this = ClutFit();
    return false;
  }
  rbar[0] = swr[0] / sw[0];
  rbar[1] = swr[1] / sw[1];
  s_used = std::clamp(std::isfinite(c.s) ? c.s : 1.0, 0.0, 1.0);
  colour_prior = std::isfinite(c.colour_prior) && c.colour_prior > 0.0 ? c.colour_prior : kClutFitPrior;
  for (size_t i = 0; i < L_.size(); ++i) {
    const double ta = ma[i] - a_[i] + (1.0 - s_used) * (a_[i] - rbar[0]);
    const double tb = mb[i] - b_[i] + (1.0 - s_used) * (b_[i] - rbar[1]);
    ta_.push_back((1.0 - q[i]) * ta - q[i] * a_[i]);
    tb_.push_back((1.0 - q[i]) * tb - q[i] * b_[i]);
    q_sum += q[i];
  }
  ra_.resize(L_.size());
  rb_.resize(L_.size());
  for (size_t i = 0; i < L_.size(); ++i) {
    double t[2];
    tone(L_[i], t);
    ra_[i] = ta_[i] - t[0];
    rb_[i] = tb_[i] - t[1];
  }
  // Finite numbers whose weighted sums pass the range of a double (a* or b* far beyond any colour's, sigma near 0)
  // give no CLUT fit rather than one that moves every colour to NaN.
  bool finite = std::isfinite(rbar[0]) && std::isfinite(rbar[1]);
  for (size_t i = 0; i < L_.size() && finite; ++i)
    finite = std::isfinite(ta_[i]) && std::isfinite(tb_[i]) && std::isfinite(ra_[i]) && std::isfinite(rb_[i]);
  if (!finite) {
    *this = ClutFit();
    return false;
  }
  return true;
}

void ClutFit::tone(double L, double out[2]) const {
  double E = 0.0;
  clut_fit_local_linear(L_, wa_, wb_, ta_, tb_, kClutFitWidthL, L, out, &E);
  const double k = E / (E + kClutFitPrior);
  out[0] *= k;
  out[1] *= k;
}

void ClutFit::delta(double L, double a, double b, double d[2]) const {
  d[0] = d[1] = 0.0;
  if (!active()) return;
  tone(L, d);
  const double kl = -0.5 / (kClutFitWidthL * kClutFitWidthL), kab = -0.5 / (kClutFitWidthAb * kClutFitWidthAb);
  double E = 0.0, num[2] = {0.0, 0.0}, den[2] = {0.0, 0.0};
  for (size_t i = 0; i < L_.size(); ++i) {
    const double dl = L - L_[i], da = a - a_[i], db = b - b_[i];
    const double K = std::exp(kl * dl * dl + kab * (da * da + db * db));
    E += K;
    num[0] += K * wa_[i] * ra_[i];
    num[1] += K * wb_[i] * rb_[i];
    den[0] += K * wa_[i];
    den[1] += K * wb_[i];
  }
  const double k = E / (E + colour_prior);
  d[0] += k * num[0] / std::max(den[0], 1e-300);
  d[1] += k * num[1] / std::max(den[1], 1e-300);
}

namespace {

bool clut_fit_shoulder_on(const PipelineConfig* cfg) {
  return cfg && cfg->encoding == ENCODE_SRGB && cfg->shoulder_x_hi > kShoulderOff;
}

// Double-precision forward shoulder on peak m >= 0: identity up to shoulder_x_k, C1 power roll-off to y_c at x_hi.
double clut_fit_show_scalar(const PipelineConfig* cfg, double m) {
  m = std::max(m, 0.0);
  if (!clut_fit_shoulder_on(cfg)) return std::clamp(m, 0.0, 1.0);
  const PipelineConfig& c = *cfg;
  if (m <= c.shoulder_x_k) return std::clamp(m, 0.0, 1.0);
  if (m >= c.shoulder_x_hi) return std::clamp((double)c.shoulder_y_c, 0.0, 1.0);
  const double t = std::log2(m);
  if (t >= c.shoulder_t_hi) return std::clamp((double)c.shoulder_y_c, 0.0, 1.0);
  const double u = 1.0 - (t - c.shoulder_t_k) / ((double)c.shoulder_t_hi - c.shoulder_t_k);
  const double up = (c.shoulder_n == 2.0f) ? u * u : std::pow(u, (double)c.shoulder_n);
  const double y = srgb_decode((double)c.shoulder_c - ((double)c.shoulder_c - c.shoulder_s_k) * up);
  return std::clamp(y, 0.0, 1.0);
}

// Scalar inverse shoulder on y in [0, y_c): identity at and below shoulder_x_k; NaN below 0 or at/above ceiling.
double clut_fit_unshow_scalar(const PipelineConfig* cfg, double y) {
  if (!(y >= 0.0)) return NAN;
  if (!clut_fit_shoulder_on(cfg)) return y < 1.0 ? y : NAN;
  const PipelineConfig& c = *cfg;
  if (y <= c.shoulder_x_k) return y;
  if (y >= c.shoulder_y_c) return NAN;
  const double up = ((double)c.shoulder_c - srgb_encode(y)) / ((double)c.shoulder_c - c.shoulder_s_k);
  const double u = std::pow(std::max(up, 0.0), 1.0 / c.shoulder_n);
  return std::exp2(c.shoulder_t_k + (1.0 - u) * ((double)c.shoulder_t_hi - c.shoulder_t_k));
}

// C1 asymptotic-unit-slope bijection g: [0, inf) -> [0, inf) matching f_shoulder up to x_b (where f'(x_b) =
// kClutFitMinSlope) and transitioning smoothly to asymptotic slope 1 above x_b:
//   g^-1(y_b + t) = x_b + t + k * w * (1 - exp(-t / w)),  k = 1 / kClutFitMinSlope - 1.
// Bounding the excess inverse stretch by k * w = 0.04 avoids both the discontinuous cliff at y_c and ceiling blow-up
// (neutral 1.0 stays ~1.30 instead of 1.55, and a 1.33 frame stays ~1.47-1.50 instead of hitting kShoulderXHiLimit),
// while remaining exact for M, M1 <= y_b and C1 globally across x_k, x_b, and x_hi for positive and negative shifts.
constexpr double kClutFitMinSlope = 0.20;
constexpr double kClutFitExtWidth = 0.01;

struct ClutShoulderExt {
  double x_b = 1.0;
  double y_b = 1.0;
};

ClutShoulderExt clut_shoulder_ext(const PipelineConfig& c) {
  struct Cache {
    bool valid = false;
    float x_k = 0.0f, x_hi = 0.0f, sc = 0.0f, n = 0.0f;
    ClutShoulderExt ext;
  };
  thread_local Cache cache;
  if (cache.valid && cache.x_k == c.shoulder_x_k && cache.x_hi == c.shoulder_x_hi &&
      cache.sc == c.shoulder_c && cache.n == c.shoulder_n) {
    return cache.ext;
  }
  const double tk = c.shoulder_t_k, thi = c.shoulder_t_hi;
  const double span = thi - tk;
  const double sk = c.shoulder_s_k, sc = c.shoulder_c, n = c.shoulder_n;
  const double ln2 = std::log(2.0);
  auto slope_at_u = [&](double u) {
    const double t = tk + (1.0 - u) * span;
    const double x = std::exp2(t);
    const double s = sc - (sc - sk) * std::pow(u, n);
    const double sdec_p = s <= 0.04045 ? (1.0 / 12.92) : (2.4 / 1.055) * std::pow((s + 0.055) / 1.055, 1.4);
    const double ds_dx = n * (sc - sk) * std::pow(u, n - 1.0) / (x * ln2 * span);
    return sdec_p * ds_dx;
  };
  double lo = 0.0, hi = 1.0;
  for (int it = 0; it < 36; ++it) {
    const double mid = 0.5 * (lo + hi);
    if (slope_at_u(mid) < kClutFitMinSlope) lo = mid;
    else hi = mid;
  }
  const double ub = 0.5 * (lo + hi);
  const double xb = std::exp2(tk + (1.0 - ub) * span);
  const double yb = srgb_decode(sc - (sc - sk) * std::pow(ub, n));
  cache = {true, c.shoulder_x_k, c.shoulder_x_hi, c.shoulder_c, c.shoulder_n, {xb, yb}};
  return cache.ext;
}

}  // namespace

void ClutFit::apply_linear_srgb(const double in[3], double out[3], const PipelineConfig* cfg,
                                bool keeps_outside) const {
  for (int c = 0; c < 3; ++c) out[c] = in[c];
  const bool sh_on = clut_fit_shoulder_on(cfg);
  const double pos[3] = {std::max(in[0], 0.0), std::max(in[1], 0.0), std::max(in[2], 0.0)};
  const double M = std::max(pos[0], std::max(pos[1], pos[2]));
  double shown[3];
  double M0 = 0.0, s0 = 1.0;
  if (sh_on) {
    M0 = clut_fit_show_scalar(cfg, M);
    s0 = M > 0.0 ? M0 / M : 1.0;
    for (int c = 0; c < 3; ++c) shown[c] = std::clamp(pos[c] * s0, 0.0, 1.0);
  } else {
    for (int c = 0; c < 3; ++c) shown[c] = std::clamp(pos[c], 0.0, 1.0);
  }
  double lab[3], d[2];
  clut_fit_rgb_to_lab(shown, lab);
  delta(lab[0], lab[1], lab[2], d);
  if (d[0] == 0.0 && d[1] == 0.0) return;
  const double moved[3] = {lab[0], lab[1] + d[0], lab[2] + d[1]};
  double e0[3], e1[3];
  clut_fit_lab_to_rgb(lab, e0);
  clut_fit_lab_to_rgb(moved, e1);
  if (!sh_on) {
    for (int c = 0; c < 3; ++c) {
      const double D = e1[c] - e0[c];
      const bool shows = !keeps_outside || (in[c] >= 0.0 && std::isfinite(clut_fit_unshow_scalar(cfg, shown[c])));
      const double x = shows ? clut_fit_unshow_scalar(cfg, shown[c] + D) : NAN;
      out[c] = std::isfinite(x) ? x : in[c] + D;
    }
    return;
  }
  const ClutShoulderExt ext = clut_shoulder_ext(*cfg);
  constexpr double kK = 1.0 / kClutFitMinSlope - 1.0;
  constexpr double kW = kClutFitExtWidth;
  auto g_inv = [&](double y) {
    if (y <= 0.0) return 0.0;
    if (y <= ext.y_b) return clut_fit_unshow_scalar(cfg, y);
    const double t = y - ext.y_b;
    return ext.x_b + t + kK * kW * (1.0 - std::exp(-t / kW));
  };
  auto g_fwd = [&](double x) {
    if (x <= ext.x_b) return clut_fit_show_scalar(cfg, x);
    // Invert h(t) = t + kK * kW * (1 - exp(-t / kW)) = x - ext.x_b (strictly increasing, concave -> Newton converges
    // monotonically to machine precision in <= 8 steps).
    const double rhs = x - ext.x_b;
    double t = std::max(rhs - kK * kW, rhs / (1.0 + kK));
    for (int it = 0; it < 12; ++it) {
      const double e = std::exp(-t / kW);
      const double f = t + kK * kW * (1.0 - e) - rhs;
      const double fp = 1.0 + kK * e;
      const double dt = f / fp;
      t = std::max(0.0, t - dt);
      if (std::fabs(dt) <= 1e-14 * (1.0 + t)) break;
    }
    return ext.y_b + t;
  };
  double D[3], target[3];
  for (int c = 0; c < 3; ++c) {
    D[c] = e1[c] - e0[c];
    target[c] = shown[c] + D[c];
  }
  const double M1 = std::max(target[0], std::max(target[1], target[2]));
  double scale = 1.0;
  if (M1 > 0.0) {
    const double y_tgt = g_fwd(M) + (M1 - M0);
    const double M_out = g_inv(y_tgt);
    scale = M_out / M1;
  }
  for (int c = 0; c < 3; ++c) {
    if (keeps_outside && in[c] < 0.0) {
      // Continuous at in[c] == 0 (both sides -> D[c] * scale) and exact identity when D == 0 (s0 * M / M0 == 1).
      out[c] = (in[c] * s0 + D[c]) * scale;
    } else if (!keeps_outside && in[c] < 0.0 && target[c] < 0.0) {
      // Matches shoulder-off contract for negative channels moving further outward on sRGB-held output.
      out[c] = in[c] + D[c];
    } else {
      out[c] = target[c] * scale;
    }
  }
}

bool compose_clut_fit(const ClutFitCells& cells, const float* mu, const float* sigma, float x_hi, int encoding,
                      bool keeps_outside, ParsedFilmProfile& prof, ClutFit& m) {
  if (!m.build(cells, mu, sigma)) {
    std::cerr << "ERROR! The CLUT fit has no usable cell (--fit_clut off converts without it)" << std::endl;
    return false;
  }
  const PipelineConfig shown = make_pipeline_config(prof.data, AUTO_KNEE, x_hi, encoding);
  if (!clut_fit_profile_table(m, prof.data, prof.clut, &shown, keeps_outside)) {
    std::cerr << "ERROR! The CLUT fit: the profile has no table it can be composed into" << std::endl;
    return false;
  }
  prof.rebind_pointers();
  return true;
}

bool clut_fit_profile_table(const ClutFit& m, const negicc::ProfileData& p, std::vector<float>& clut,
                            const PipelineConfig* shown, bool keeps_outside) {
  const size_t nodes = (size_t)std::max(p.clut_dim[0], 0) * std::max(p.clut_dim[1], 0) * std::max(p.clut_dim[2], 0);
  if (nodes == 0 || clut.size() != nodes * 3) return false;
  for (int c = 0; c < 3; ++c) {
    const int n = p.out_trc_size[c];
    for (int i = 0; p.out_trc[c] && n > 1 && i < n; ++i)
      if (std::fabs(p.out_trc[c][i] - (float)i / (float)(n - 1)) > 1e-6f) return false;
  }
  if (!m.active()) return true;
  const double* to_rgb = clut_fit_matrices().pcs_to_rgb;
  // The nodes, shared among the program's threads (OMP_NUM_THREADS; no count of their own); each node is computed
  // alone and written to its own place, so the table is the same at any thread count (the same table at 1, 2 and 4).
  // Measured so far only on a 4-core x86-64 host shared with other jobs (a 45^3 table, a 768-cell CLUT fit, medians
  // of 9): 1.31 s on 1 thread and 0.64 s on 4 in the quietest runs, up to 1.8 s and 2.1 s in busier ones, too noisy
  // to set a count by. Owed: the timings on a many-core machine and on a Jetson Orin Nano, and a ThreadSanitizer run.
  #pragma omp parallel for schedule(dynamic, 64)
  for (long long k = 0; k < (long long)nodes; ++k) {
    float* v = &clut[(size_t)k * 3];
    const double pcs[3] = {(double)v[0] * kPcsScale, (double)v[1] * kPcsScale, (double)v[2] * kPcsScale};
    double rgb[3], moved[3], out[3];
    for (int r = 0; r < 3; ++r) rgb[r] = to_rgb[r * 3] * pcs[0] + to_rgb[r * 3 + 1] * pcs[1] + to_rgb[r * 3 + 2] * pcs[2];
    m.apply_linear_srgb(rgb, moved, shown, keeps_outside);
    if (moved[0] == rgb[0] && moved[1] == rgb[1] && moved[2] == rgb[2]) continue;
    const double d[3] = {moved[0] - rgb[0], moved[1] - rgb[1], moved[2] - rgb[2]};
    linear_srgb_to_pcs(d, out);   // linear: the node's PCS moved by the PCS of the change
    for (int c = 0; c < 3; ++c) v[c] = (float)std::clamp((pcs[c] + out[c]) / kPcsScale, 0.0, 1.0);
  }
  return true;
}

// The CLUT fit on a scene picture (--fit_clut; DESIGN.md 4.4), composed into the bracket's table prof: the intent
// grid's cells of the preview at p1 on prof as it is (the curves composed, the CLUT fit not yet), with the shoulder
// p1.shoulder, as the search reads its previews (SearchFrame::patch_lab); s from cells0, the same before the curve fit;
// q (n, or empty) the neutral head's; the field held. All at the precision the sidecar records them. The table is
// composed for the picture the export shows (encoding, with the shoulder p1.shoulder), so that picture is moved as the
// cells were. False (said) when the CLUT fit has no cell or the table cannot take it.
bool scene_clut_fit_at(SearchFrame& fr, ParsedFilmProfile& prof, int idx, const std::vector<double>& cells0,
                       const ConversionParams& p1, const std::vector<float>& mu_in, const std::vector<float>& sigma_in,
                       const std::vector<double>& q, int encoding, Clock::time_point t0, ClutFitResult& out,
                       double colour_prior, bool keeps_outside) {
  out = ClutFitResult{};
  const size_t n = mu_in.size() / 3;
  std::vector<uint8_t> preview;
  fr.render_preview(idx, p1, preview);
  const std::vector<float> lab1 = fr.patch_lab(preview);
  if (n == 0 || sigma_in.size() != n * 3 || cells0.size() != n * 3 || lab1.size() != n * 3 ||
      (!q.empty() && q.size() != n)) {
    std::cerr << "ERROR! The CLUT fit: the preview's cells do not match the intent field" << std::endl;
    return false;
  }
  auto cells = std::make_shared<ClutFitCells>();
  cells->n = (int)n;
  cells->colour_prior = colour_prior;
  cells->s = as_recorded(clut_fit_chroma_scale((int)n, cells0.data(), mu_in.data(), sigma_in.data()),
                         kClutFitScaleFormat);
  for (float v : lab1) cells->lab.push_back(as_recorded(v, kClutFitLabFormat));
  for (double v : q) cells->q.push_back(as_recorded(v, kClutFitQFormat));
  out.mu = mu_in;
  out.sigma = sigma_in;
  for (size_t k = 0; k < n * 3; ++k) {
    out.mu[k] = (float)as_recorded(out.mu[k], kFieldMuFormat);
    out.sigma[k] = (float)as_recorded(out.sigma[k], kFieldSigmaFormat);
  }
  out.x_hi = p1.shoulder;
  out.encoding = encoding;
  out.keeps_outside = keeps_outside;
  if (!ClutFit().build(*cells, out.mu.data(), out.sigma.data())) {
    out = ClutFitResult{};
    out.no_cell = true;   // nothing composed: the picture as it is
    return true;
  }
  auto clut_fit = std::make_shared<ClutFit>();
  if (!compose_clut_fit(*cells, out.mu.data(), out.sigma.data(), out.x_hi, out.encoding, out.keeps_outside, prof,
                        *clut_fit))
    return false;
  out.cells = cells;
  out.clut_fit = clut_fit;
  out.ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  return true;
}

bool run_scene_clut_fit(ProfileBundle& bundle, DinoV3Engine& engine, const negicc::RgbView& frame,
                        double scan_shutter_s, double scan_iso, const ParamSearchOptions& opts,
                        const ParamSearchResult& res, int encoding, float x_hi, ClutFitResult& out,
                        bool keeps_outside) {
  const AuditScope audit_scope;  // PassAudit (neg_process --check_renderer)
  const Clock::time_point t0 = Clock::now();
  const int idx = res.target_idx;
  if (idx < 0 || idx >= (int)bundle.targets.size()) {
    std::cerr << "ERROR! The CLUT fit needs the bracket of a finished search" << std::endl;
    return false;
  }
  ParamSearchResult scratch;
  SearchFrame fr(bundle, engine, opts.verbose, opts.max_steps, scratch);
  fr.set_renderer(opts.renderer);
  fr.set_shoulder(1.0f, true);
  fr.set_frame(frame, opts.crop_ratio);
  const FrameScale scale = frame_scale(bundle, (float)scan_shutter_s, (float)scan_iso, opts);
  fr.set_frame_matrix(scale.frame_matrix, scale.e_norm);
  const FrameStats& stats = fr.stats();
  const size_t n = stats.grid.size() / 3;
  if (res.intent_grid_w != stats.grid_w || res.intent_grid_h != stats.grid_h || res.intent_mu.size() != n * 3 ||
      res.intent_sigma.size() != n * 3 || n == 0) {
    std::cerr << "ERROR! The search's intent field does not match the frame's grid" << std::endl;
    return false;
  }
  ConversionParams p = res.params;
  p.shoulder = x_hi;
  // The preview renders in the search's units: a TriLED search runs on M_frame / e_norm with E in the reference's
  // units, while res.params.e is in this frame's (white light searches in the frame's units).
  if (bundle.has_crosstalk) p.e = frame_scaled(p.e * fr.e_norm(), "E in the reference's units");
  std::vector<uint8_t> preview;
  fr.render_preview(idx, p, preview);
  const std::vector<float> c0 = fr.patch_lab(preview);
  const std::vector<double> cells0(c0.begin(), c0.end());
  return scene_clut_fit_at(fr, bundle.targets[idx].film_prof, idx, cells0, p, res.intent_mu, res.intent_sigma, {},
                           encoding, t0, out,
                           res.print_exposure && !bundle.has_crosstalk ? kClutFitColourPriorAtPrint : kClutFitPrior,
                           keeps_outside);
}

}  // namespace negicc
