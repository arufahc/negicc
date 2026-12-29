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
#include "profiles/input_curves.h"

// ====================================================================================================================
// Input curves: the joint fit of the white-light G and B input curves (curve types & evaluation live in
// profiles/input_curves.h)
// ====================================================================================================================

namespace negicc {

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
  // - max_clip_increase: fall back to Auto ("clip_guard") if the share (0..1) of clipped pixels/cells increases by
  //   more than this amount over Auto (on the print fit with a frame, per-channel at_white at kPrintAtWhiteLin and
  //   any-channel black clipping over the inner crop's pixels; otherwise grid cells with any channel white- or
  //   black-clipped).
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

// What is not picture on a fallback crop, in stops of green (and blue) against the film base: the holder, green more
// than kHolderCellStops below it, and film at the base's level (rebate, gaps, bare light), green and blue within
// kBaseCellStops below it or above. The fits leave such grid cells out (fallback_picture_cells: the second kind on a
// rebate base alone) and the print's search such samples (print_search.cc, the exposure seed: both kinds on any
// base). Both are assumptions: that the base varies by less than a quarter stop, and that no picture is 9 stops below
// it.
constexpr float kBaseCellStops = 0.25f, kHolderCellStops = 9.0f;

// On a fallback crop, the grid cells that are picture (not the film base's level on a rebate, nor the holder far
// below it): their indices, or none (the whole grid) when that leaves too few or drops none. The curve fits and the
// CLUT fit take the same cells.
std::vector<size_t> fallback_picture_cells(const uint16_t* grid, size_t n, const float film_base[3],
                                           bool base_is_rebate);

}  // namespace negicc

#endif  // NEGICC_FIT_CURVES_H
