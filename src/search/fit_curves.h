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

// The fitted G and B input curves of white light and their joint fit (negicc.h includes it).

#ifndef NEGICC_FIT_CURVES_H
#define NEGICC_FIT_CURVES_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

#include "convert/color_chain.h"

// ====================================================================================================================
// Input curves: the fitted G and B input curves of white light
// ====================================================================================================================

// Fitted G and B input curves: per channel, on the value v entering the
// profile's input TRC (after the input matrix and the knee),
//
//   u = log2(v / ref)  for v < ref,   s = 1 + a + k tanh((u - u_med) / 1 stop),   v' = ref 2^(u s);   v >= ref: v
//
// ref is the film base at that point and u_med the median over the intent grid's cells of min(u, 0), both at the E, g
// and b the conversion renders with (anchor_curves): the fit anchors each candidate at its own g and b, and the
// re-meter each E it tries, so the recorded curves pivot on the film base of the export's parameters. A replay at the
// recorded E, g and b keeps the recorded ref and u_med. The knobs (--brightness, --tint, --warmth) move E, g and b
// after the curves were anchored: there the curves are re-anchored at the knobbed E, g and b (ref and u_med moved by
// what the frame's film base and grid move between the two anchors) and the input tables composed again from the
// bracket's un-curved ones (neg_process's reanchor_input_curves), so the curves stay on the same film densities
// instead of sliding along the table with E. The combined profile is the bracket
// profile with its G and B input tables replaced by in(curve(v)) sampled on the table's own entries; red, the matrix,
// the cLUT and the output curves are unchanged. White light only: with a crosstalk matrix the film base does not mark
// the dark end of every channel.
//
// The curve types and table helpers are defined inline here; the joint fit's model and solver are defined in
// fit_curves.cc. neg_process and the companion application fit the same curves because both use this
// library's code.

namespace negicc {

struct InputCurves {
  // [0] = G, [1] = B
  float a[2] = {0.0f, 0.0f};
  float k[2] = {0.0f, 0.0f};
  float ref[2] = {1.0f, 1.0f};
  float u_med[2] = {0.0f, 0.0f};
  // The densest grid cell's u (<= 0): the low end of the frame's density range. Recorded only (the shape is checked
  // over the whole input table, curve_shape_ok); replay does not need it.
  float u_lo[2] = {0.0f, 0.0f};
  // Below u_lo the curve stops bending and keeps the offset it has there (slope 1 in stops): its departure from the
  // base TRC beyond the frame's density range is the one at u_lo. Off: the curve's form continues to the table's end.
  bool hold = false;
  float u_hold(int i) const { return hold ? u_lo[i] : -INFINITY; }
  bool active() const { return a[0] != 0.0f || k[0] != 0.0f || a[1] != 0.0f || k[1] != 0.0f; }
};

// f(u) = u s(u), held below u_hold at f(u_hold) + (u - u_hold) (u_hold = -inf: not held).
inline float curve_stops(float u, float u_med, float a, float k, float u_hold = -INFINITY) {
  if (k == 0.0f) {
    if (u < u_hold) return u_hold * (1.0f + a) + (u - u_hold);
    return u * (1.0f + a);
  }
  if (u < u_hold) return u_hold * (1.0f + a + k * std::tanh(u_hold - u_med)) + (u - u_hold);
  return u * (1.0f + a + k * std::tanh(u - u_med));
}

inline float input_curve(float v, float ref, float u_med, float a, float k, float u_hold = -INFINITY) {
  if (!(v < ref) || (a == 0.0f && k == 0.0f)) return v;
  const float vv = std::max(v, 1e-12f);
  const float u = std::min(std::log2(vv / ref), 0.0f);
  return ref * std::exp2(curve_stops(u, u_med, a, k, u_hold));
}

// out[i] = in(curve(i / (n - 1))), in sampled with apply_trc's linear interpolation.
inline void compose_input_table(const float* in, int n, float ref, float u_med, float a, float k, float* out,
                                float u_hold = -INFINITY) {
  for (int i = 0; i < n; ++i) {
    float v = input_curve(static_cast<float>(i) / static_cast<float>(n - 1), ref, u_med, a, k, u_hold);
    v = std::min(1.0f, std::max(0.0f, v));
    out[i] = apply_trc(v, in, n);
  }
}

// The combined profile's G and B input tables (owned) and the ProfileData pointing at them; red and everything else
// point at the base profile, which must outlive it.
struct CombinedProfile {
  std::vector<float> in_g, in_b;
  ProfileData data{};

  void build(const ProfileData& base, const InputCurves& c) {
    data = base;
    if (!c.active() || !base.has_profile) return;
    const int ng = base.in_trc_size[1], nb = base.in_trc_size[2];
    if (ng > 1 && base.in_trc[1]) {
      in_g.resize(ng);
      compose_input_table(base.in_trc[1], ng, c.ref[0], c.u_med[0], c.a[0], c.k[0], in_g.data(), c.u_hold(0));
      data.in_trc[1] = in_g.data();
    }
    if (nb > 1 && base.in_trc[2]) {
      in_b.resize(nb);
      compose_input_table(base.in_trc[2], nb, c.ref[1], c.u_med[1], c.a[1], c.k[1], in_b.data(), c.u_hold(1));
      data.in_trc[2] = in_b.data();
    }
  }
};

// ref and u_med for G and B: the film base and the grid's cells through the merged input matrix at (e, g, b) and the
// knee. merged: the 3x3 input matrix before the per-candidate rows (candidate_matrix); film_base: camera units (as the
// grid). grid: n cells of 16-bit camera-linear RGB.
inline void input_curve_reference(const float* merged, float e, float g, float b, float knee, const float film_base[3],
                                  const uint16_t* grid, int n, InputCurves& c) {
  float m[9];
  candidate_matrix(merged, e, g, b, m);
  const Rgb fb = apply_matrix(m, {film_base[0] / 65535.0f, film_base[1] / 65535.0f, film_base[2] / 65535.0f});
  const float refs[2] = {knee_compress(fb.g, knee), knee_compress(fb.b, knee)};
  std::vector<float> ug(n), ub(n);
  for (int i = 0; i < n; ++i) {
    const Rgb v = apply_matrix(m, load_u16(grid + 3 * i));
    const float vg = std::max(knee_compress(v.g, knee), 1e-12f), vb = std::max(knee_compress(v.b, knee), 1e-12f);
    ug[i] = std::min(std::log2(vg / std::max(refs[0], 1e-12f)), 0.0f);
    ub[i] = std::min(std::log2(vb / std::max(refs[1], 1e-12f)), 0.0f);
  }
  auto median = [](std::vector<float>& v) {
    if (v.empty()) return 0.0f;
    const size_t h = v.size() / 2;
    std::nth_element(v.begin(), v.begin() + h, v.end());
    float hi = v[h];
    if (v.size() % 2) return hi;
    const float lo = *std::max_element(v.begin(), v.begin() + h);
    return 0.5f * (lo + hi);
  };
  for (int ch = 0; ch < 2; ++ch) c.ref[ch] = refs[ch];
  c.u_lo[0] = ug.empty() ? 0.0f : *std::min_element(ug.begin(), ug.end());
  c.u_lo[1] = ub.empty() ? 0.0f : *std::min_element(ub.begin(), ub.end());
  c.u_med[0] = median(ug);
  c.u_med[1] = median(ub);
}

// What anchors a curve on a frame: the 3x3 input matrix before the per-candidate rows (candidate_matrix), the knee,
// the film base (camera units, as the grid) and the grid's n cells of 16-bit camera-linear RGB.
struct CurveFrame {
  const float* merged = nullptr;
  float knee = 0.95f;
  float film_base[3] = {0.0f, 0.0f, 0.0f};
  const uint16_t* grid = nullptr;
  int n = 0;
  // The neutral-patch head's p(neutral) per grid cell (n values, DinoV3InferenceResult::neutral_p), or null when the
  // head did not run. The joint fit's scene-neutral anchors come from it (JointCurveModel::set_scene_neutral).
  const float* neutral_p = nullptr;
  // Optional per-cell (L*, a*, b*) offset from the grid cell's Lab to the rendered preview patch's Lab at Auto
  // (n x 3 floats: pic_lab - grid_lab_at_start), removing Jensen/averaging bias between Lab(mean_RGB) and the picture.
  const float* delta_lab = nullptr;
};

// Intent-chroma gate on the neutral head's p(neutral): cells where the intent field itself expects colour
// (C*(mu) = hypot(mu_a, mu_b) above kNeutralChromaLow) are ramped linearly to zero at kNeutralChromaHigh, so pale
// blue sky or coloured surfaces that the neutral head mislabels do not pull the curve fit or CLUT fit anchors.
constexpr float kNeutralChromaLow = 3.0f;
constexpr float kNeutralChromaHigh = 6.0f;
// Minimum gated neutral evidence (sum of gated p^2 over cells in 2 < L* < 92) required to fit green/blue input-curve
// slopes (a_G, a_B); below this threshold the joint fit holds (a_G, a_B) = (0, 0) and adjusts only (g, b).
constexpr double kMinSlopeEvidence = 3.0;

inline float gate_neutral_p_cell(float p_raw, float mu_a, float mu_b) {
  const float p = std::clamp(p_raw, 0.0f, 1.0f);
  if (!std::isfinite(mu_a) || !std::isfinite(mu_b)) return p;
  const float c_mu = std::hypot(mu_a, mu_b);
  const float gate =
      std::clamp(1.0f - (c_mu - kNeutralChromaLow) / (kNeutralChromaHigh - kNeutralChromaLow), 0.0f, 1.0f);
  return p * gate;
}

inline std::vector<float> gate_neutral_p(const std::vector<float>& neutral_p, const std::vector<float>& mu) {
  if (neutral_p.empty() || mu.size() != neutral_p.size() * 3) return neutral_p;
  std::vector<float> out(neutral_p.size());
  for (size_t i = 0; i < neutral_p.size(); ++i)
    out[i] = gate_neutral_p_cell(neutral_p[i], mu[3 * i + 1], mu[3 * i + 2]);
  return out;
}

// shape's a and k anchored at (e, g, b): ref, u_med and u_lo from the frame there (input_curve_reference).
inline InputCurves anchor_curves(const InputCurves& shape, const CurveFrame& f, float e, float g, float b) {
  InputCurves c = shape;
  input_curve_reference(f.merged, e, g, b, f.knee, f.film_base, f.grid, f.n, c);
  return c;
}

// One channel's curve over the whole input table it is composed into (compose_input_table): at every entry
// v = i / (n - 1) below ref, u = log2(v / ref), the curve is monotonic (denser film never renders lighter in this
// channel) and within max_dev stops of the base TRC (|u s(u) - u|). The whole table is checked, not only the frame's
// density range [u_lo, 0] (the densest grid cell): pixels denser than any grid cell land below it, where the curve
// could otherwise fold over or move arbitrarily far from the TRC. A hold point above 0 (above ref, where the curve does
// not act) is refused: every entry below ref is then held, and the curve meets the identity at ref with a step of
// f(u_hold) - u_hold stops. The identity (a = k = 0) always passes; any other curve needs a, k, u_med and ref finite and
// ref above 0.
inline bool curve_shape_ok(float a, float k, float u_med, float ref, int table_n, float max_dev,
                           float u_hold = -INFINITY) {
  if (a == 0.0f && k == 0.0f) return true;
  if (!(u_hold <= 0.0f)) return false;
  // A curve is numbers: a, k, its median and its reference finite, the reference above 0 (the film base's level).
  if (!(std::isfinite(a) && std::isfinite(k) && std::isfinite(u_med) && std::isfinite(ref) && ref > 0.0f)) return false;
  if (table_n < 2) return true;
  // Fast O(1) path for the piecewise-linear k == 0 case (used by the joint fit): f(u) = (1 + a) u for u >= u_hold and
  // u + a * u_hold for u < u_hold, so |f(u) - u| = |a| * min(-u, -u_hold) is non-increasing in i and strict float
  // monotonicity holds everywhere when 1 + a >= 0.05 and the critical indices (i_top, u_hold boundary, i = 1, i = 0)
  // pass. Near-zero slopes (1 + a < 0.05) or borderline max_dev fall through to the exact table walk.
  if (k == 0.0f && table_n > 64) {
    const float slope = 1.0f + a;
    const float denom = static_cast<float>(table_n - 1);
    int i_top = static_cast<int>(std::clamp(std::floor(ref * denom), 0.0f, denom));
    while (i_top < table_n - 1 && static_cast<float>(i_top + 1) / denom < ref) ++i_top;
    while (i_top >= 1 && !(static_cast<float>(i_top) / denom < ref)) --i_top;
    if (i_top < 1) {
      return !(ref > 1e-12f) || curve_stops(std::log2(1e-12f / ref), u_med, a, 0.0f, u_hold) < 0.0f;
    }
    auto u_at = [&](int i) { return std::log2((static_cast<float>(i) / denom) / ref); };
    if (slope <= 0.0f) {
      // Only reject immediately when the top entry lies above u_hold (where f = slope * u >= 0 violates f < 0).
      // When u_at(i_top) <= u_hold, every entry <= i_top lies in the held region (slope +1); fall through to walk.
      if (u_at(i_top) > u_hold) return false;
    } else {
      const float u1 = u_at(1);
      const float f1 = curve_stops(u1, u_med, a, 0.0f, u_hold);
      const float dev1 = std::fabs(f1 - u1);
      if (dev1 > max_dev) return false;
      if (slope >= 0.05f && dev1 <= max_dev - 1e-3f) {
        auto f_at = [&](int i) { return curve_stops(u_at(i), u_med, a, 0.0f, u_hold); };
        const float f_top = f_at(i_top);
        if (!(f_top < 0.0f)) return false;
        if (i_top >= 2 && !(f_at(i_top - 1) < f_top)) return false;
        if (std::isfinite(u_hold)) {
          const float v_hold = ref * std::exp2(u_hold);
          const int ih = std::clamp(static_cast<int>(std::clamp(std::floor(v_hold * denom), 0.0f, denom)), 1, i_top);
          const int lo = std::max(1, ih - 2), hi = std::min(i_top, ih + 2);
          float p_val = hi == i_top ? 0.0f : f_at(hi + 1);
          for (int i = hi; i >= lo; --i) {
            const float u = u_at(i), f = curve_stops(u, u_med, a, 0.0f, u_hold);
            if (!(f < p_val) || std::fabs(f - u) > max_dev) return false;
            p_val = f;
          }
        }
        if (i_top >= 2 && !(f1 < f_at(2))) return false;
        return !(ref > 1e-12f) || curve_stops(std::log2(1e-12f / ref), u_med, a, 0.0f, u_hold) < f1;
      }
    }
  }
  // f at the entry above; the table is walked from ref down, from f = 0 there (the identity at and above ref), so the
  // curve stays below ref as it leaves it.
  float prev = 0.0f;
  for (int i = table_n - 1; i >= 1; --i) {
    const float v = static_cast<float>(i) / static_cast<float>(table_n - 1);
    if (!(v < ref)) continue;
    const float u = std::log2(v / ref);
    const float f = curve_stops(u, u_med, a, k, u_hold);
    if (!(f < prev) || std::fabs(f - u) > max_dev) return false;
    prev = f;
  }
  // Entry 0 (v = 0, which input_curve reads at 1e-12): monotonic too. The departure bound is not applied there: tens of
  // stops below the table's first step every curve with a != k departs that far, and the entry reads 0 either way.
  return !(ref > 1e-12f) || curve_stops(std::log2(1e-12f / ref), u_med, a, k, u_hold) < prev;
}

// The smallest sigma the losses divide by. The intent field's sigma is checked positive and finite where it is
// predicted (SearchFrame::predict), but a sigma just above 0 would still let one cell's residual swamp the fit; the
// floor is far below any sigma DINOv3 predicts (a few L* or a*/b* units), so it never moves an ordinary loss.
constexpr float kSigmaFloor = 1e-3f;

// The intent loss of the grid through cfg (its profile possibly combined) at (e, g, b): mean over cells of
// |(Lab - mu) / sigma|^2, the sum of cpu_intent_loss's three terms (3 z2 in negicc.h's terms).
// The loss's lightness and colour parts: mean over cells of ((L - mu_L) / sigma_L)^2, and of the a* and b* terms.
struct LossParts {
  double L = 0.0, ab = 0.0;
  double total() const { return L + ab; }
};

inline LossParts grid_intent_loss_parts(const PipelineConfig& cfg, const float* merged, float e, float g, float b,
                                        const uint16_t* grid, int n, const float* mu, const float* sigma) {
  float m[9];
  candidate_matrix(merged, e, g, b, m);
  LossParts s;
  for (int i = 0; i < n; ++i) {
    const Rgb lin = convert_pixel_linear(cfg, m, grid + 3 * i);
    const Lab lab = linear_srgb_to_lab(to_display(cfg, lin));
    const float dL = (lab.L - mu[i * 3]) / std::max(sigma[i * 3], kSigmaFloor);
    const float da = (lab.a - mu[i * 3 + 1]) / std::max(sigma[i * 3 + 1], kSigmaFloor);
    const float db = (lab.b - mu[i * 3 + 2]) / std::max(sigma[i * 3 + 2], kSigmaFloor);
    s.L += static_cast<double>(dL) * dL;
    s.ab += static_cast<double>(da) * da + static_cast<double>(db) * db;
  }
  if (n > 0) {
    s.L /= n;
    s.ab /= n;
  }
  return s;
}

// The lowest g or b a fit may reach (the gain bounds below g0, b0 are floored here).
constexpr float kGainFloor = 1e-3f;

struct CurveFitOptions {
  // Safety limits, which act only where a fit runs away: the largest per-channel slope change |a|, the largest
  // departure of each curve from the base TRC over the whole table (curve_shape_ok), and the gains' range around
  // Auto's, g in [g0 * 2^-s, g0 * 2^s] and the same for b.
  float curve_bound = 0.35f;
  float max_dev_stops = 2.2f;
  float g_bound_stops = 0.75f;
  float b_bound_stops = 1.25f;
  // Penalty on the curve numbers, joint_lambda (a_G^2 + a_B^2), added to the joint fit's objective. A numerical
  // constant, not a tuning knob: the gains and the curves' slope terms (1 + a) move the residuals almost alike, so
  // without it the Levenberg-Marquardt normal matrix is nearly singular along that direction.
  float joint_lambda = 1.5f;
  bool hold_slope = true;       // InputCurves::hold for the fitted curves (on since 2026-11-05)
  // The joint fit (fit_input_curves_joint): E solved for each candidate so the grid's median L* equals Auto's. Off:
  // E stays at Auto's (the measurement of the solver against the pattern search).
  bool solve_e = true;
  // The tolerance, in L*, of each candidate's E solve (JointCurveModel::solve_e). The Jacobian's probes move a
  // parameter by 1e-3, which moves the grid's median L* by about 0.01: a tolerance of 1e-3 would leave the probe's E
  // either unchanged or moved by up to the tolerance, so the derivative through E would be noise. 2e-5 is a few float
  // steps of L* near 50.
  float e_tol_L = 2e-5f;
  // Opt-in safety guards for uncalibrated white-light RGB inputs (0 = disabled, preserving bit-exact behaviour on
  // calibrated camera RAWs and linear DNGs):
  // - red_guard_tol_ab: maximum redward (+a*) ceiling max(auto_a, 0) + red_guard_tol_ab on the guard's two means.
  //   Clamping the baseline at 0 lets the fit remove strong green casts (auto_a < 0 -> 0) unimpeded while stopping it
  //   from pushing already-neutral or reddish renders further red.
  // - max_fit_loss: fall back to Auto ("loss") if the joint fit's post-fit data loss exceeds this threshold and fails
  //   to improve by at least 20% over Auto (loss_after >= 0.8 * loss_before).
  // - max_loss_ab_increase: fall back to Auto ("intent_ab") if export intent colour loss exceeds Auto's by more than
  //   this amount.
  // - max_clip_increase: fall back to Auto ("clip_guard") if the share (0..1) of grid cells with any channel
  //   white-clipped or any channel black-clipped increases by more than this amount over Auto.
  float red_guard_tol_ab = 0.0f;
  float max_fit_loss = 0.0f;
  float max_loss_ab_increase = 0.0f;
  float max_clip_increase = 0.0f;
};

// Shared guarded CurveFitOptions for uncalibrated white-light C-41 RGB files (used by neg_process and available to
// downstream callers such as negicc-station so both fit uncalibrated RGB inputs identically).
CurveFitOptions uncalibrated_rgb_curve_fit_options();

// ---- The joint fit (its model and solver are in fit_curves.cc) ------------------------------------------------------
struct NeutralStats {
  int m = 0;
  float a_bar = 0.0f, b_bar = 0.0f;
  float k_a = 0.0f, k_b = 0.0f;
};

// The joint fit's never-greener (and optional red-shift) guard (fit_input_curves_joint): the grid's mean a* at Auto
// and at the fit's result, over all cells and weighted by the neutral head's p^2, for the sidecar.
struct GreenGuard {
  bool counted[2] = {false, false};  // [all cells, p^2-weighted]: the term had enough cells / evidence to count
  float auto_a[2] = {0.0f, 0.0f};    // Auto's mean a* (g0, b0, no curves, E solved)
  float fit_a[2] = {0.0f, 0.0f};     // the fit's mean a* at its result
  bool binding = false;              // a counted term ended more than the tolerance greener than Auto: the hinge pulled
  // The fit runs first without the guard's residuals; refit: its result broke the bound, so this is the guarded re-run.
  // free_fit_a: the unguarded result's two means (equal to fit_a when it was kept).
  bool refit = false;
  float free_fit_a[2] = {0.0f, 0.0f};
  // Optional redward (+a*) guard: active only when red_tol > 0 (CurveFitOptions::red_guard_tol_ab).
  float red_tol = 0.0f;
  bool red_binding = false;
};

struct JointCurveFit {
  bool ok = false;  // a fit ran (8 or more cells in range and a feasible start); else the caller keeps Auto's colour
  // Why no fit ran (ok false): "start" (Auto's g and b with no curves cannot keep target_L within the E bounds) or
  // "cells" (fewer than 8 cells in range); null when it ran.
  const char* skipped = nullptr;
  InputCurves curves;
  float e = 1.0f, g = 1.0f, b = 1.0f;
  // The data loss (the sum of the five squared residuals, without the guard and the damping) at Auto's g and b with no
  // curves (E solved) and at the result.
  double loss_before = 0.0, loss_after = 0.0;
  // What the residuals were built from: the evidence m (sum of p^2 over the cells in range), the shrink weight
  // w = m / (m + kEvidenceHalfMass), the slope shrink's share and the anchors' L* spread, the anchors' mean a*'s
  // standard deviation, the intent field's standard error, and the intent field's mean a* residual at Auto and at the
  // result less the lever share and the lean (r4 with its scale divided out); all three in a*.
  float evidence = 0.0f, shrink = 0.0f, slope_share = 0.0f, span_L = 0.0f, anchor_sd = 0.0f, intent_se = 0.0f;
  float intent_auto = 0.0f, intent_after = 0.0f;
  int evaluations = 0;  // points whose E was solved and whose shape and residuals were evaluated (every one tried)
  int renders = 0;      // grid median renders spent solving E (the evaluations' and the cut-backs')
  int iterations = 0;   // accepted Levenberg-Marquardt steps
  bool converged = false;      // every feasible run settled (a step or gain below tolerance), none stalled
  // False when no seed is feasible (not even Auto's g and b without curves keeps target_L within the E bounds): the
  // result is then Auto's g, b and e0 with no curves, which the caller should not take as a fit.
  bool feasible = true;
  GreenGuard guard;
};

// The never-greener guard: the joint fit may move the grid's colour anywhere the neutral term asks, except greener
// than Auto. Over the grid cells Auto renders at L* 2..92 (one band: the whole tone range), the candidate's mean a*
// over all cells, and its mean a* weighted by the neutral head's p^2, may not fall more than kGreenGuardTolAb below
// Auto's. The bound applies to the result, not to the solver's path: the fit runs first without the guard, and that
// result stands when neither counted mean ends more than the tolerance greener than Auto's. Otherwise the fit runs
// again from the same start with each excess in the Levenberg-Marquardt residuals as kGreenGuardWeight x
// max(0, a*_Auto - tol - a*), 0 at Auto and wherever the candidate is not greener: a penalty in the objective rather
// than a clamp afterwards. (A hinge on every evaluation also blocked steps that pass through a slightly greener point
// on the way to a less green result, stalling the fit at its start.) A term counts with at least kGreenGuardMinCells
// cells, the weighted one with an evidence mass (sum p^2) of at least kGreenGuardMinMass.
// Shadows carry no debit (green_guard_cell_a): in both means, a cell Auto renders in the deep shadows that ends greener
// than at Auto counts at Auto's a*, so the fit may correct a shadow cast toward green; a shadow cell that ends more
// magenta keeps its credit, and mid-tones and highlights count as they are.
constexpr float kGreenGuardTolAb = 0.5f;

// The intent field the joint fit's fifth residual reads, over the fit's cells: the search's mu and sigma (3 per cell,
// Lab) and each cell's 4 x 4 block of the network's grid (bx, by; nbx blocks a row), for the residual's standard error.
struct JointFitField {
  const float* mu = nullptr;
  const float* sigma = nullptr;
  std::vector<int> bx, by;
  int nbx = 1;
};

// The joint fit: g, b, a_G and a_B in one Levenberg-Marquardt solve, E tied to Auto's median L*. Defined in
// fit_curves.cc with its model and solver, after the section comment that describes them.
JointCurveFit fit_input_curves_joint(const PipelineConfig& cfg, const CurveFrame& f, const JointFitField& fi, float e0,
                                     float g0, float b0, float target_L, const int table_n[2],
                                     const CurveFitOptions& o = CurveFitOptions(), float e_lo = 0.0f,
                                     float e_hi = 0.0f);

// On a fallback crop, the grid cells that are picture (not the film base's level on a rebate, nor the holder far
// below it): their indices, or none (the whole grid) when that leaves too few or drops none. The curve fits and the
// CLUT fit take the same cells.
std::vector<size_t> fallback_picture_cells(const uint16_t* grid, size_t n, const float film_base[3],
                                           bool base_is_rebate);

}  // namespace negicc

#endif  // NEGICC_FIT_CURVES_H
