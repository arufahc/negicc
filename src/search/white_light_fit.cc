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


#include "search/white_light_fit.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <memory>
#include <vector>

#include "common.h"
#include "search/dinov3_engine.h"
#include "convert/preview_renderer.h"
#include "print/print_icc.h"
#include "profiles/profile_bundle.h"
#include "search/print_search.h"
#include "search/scene_search.h"
#include "search/search_common.h"
#include "search/tone_stage.h"

namespace negicc {

namespace {

using negicc::compute_inner_crop;

}  // namespace

// ---- Stage 3, the profile tables: the fitted G/B input curves --------------------------------------------------
//
// The curves live in the bracket's input tables, composed at an E, g and b (apply_input_curves): the fit's, a
// replay's, or the knobs', which compose them again from the bracket's own tables (pipeline.cc). Every render after
// that, on the CPU or the GPU, reads one ordinary profile.

void apply_input_curves(ParsedFilmProfile& prof, const negicc::InputCurves& curves) {
  // In place: the profile is its own base (each table is composed into a temporary before it replaces the old one).
  if (!curves.active() || !prof.data.has_profile) return;
  apply_input_curves(prof, prof, curves);
}

void apply_input_curves(ParsedFilmProfile& prof, const ParsedFilmProfile& base, const negicc::InputCurves& curves) {
  for (int ch = 1; ch <= 2; ++ch) {
    const std::vector<float>& table = base.in_trc[ch];
    if (!curves.active() || !base.data.has_profile || table.size() < 2) {
      prof.in_trc[ch] = table;
      continue;
    }
    std::vector<float> composed(table.size());
    const int i = ch - 1;
    negicc::compose_input_table(table.data(), (int)table.size(), curves.ref[i], curves.u_med[i], curves.a[i],
                                curves.k[i], composed.data(), curves.u_hold(i));
    prof.in_trc[ch].swap(composed);
  }
  prof.rebind_pointers();
}

// On a fallback crop (the whole image, not a detected frame) the grid's cells at the film base's level (rebate, gaps,
// bare light: G and B within kBaseCellStops of a rebate base; a statistical base is the 99.5th percentile of the film
// itself, so its level is the thinnest picture highlights) or holder-dark (G more than kHolderCellStops below the
// base) are not picture. The indices of the cells kept, when that leaves enough picture (at least 16 cells and a
// quarter of the grid, enough to constrain the curve fit's four numbers) and drops some; else none (the whole grid).
// Both limits are assumptions: that the base varies by less than a quarter stop, and that no picture is 9 stops below
// it. The curve fit (WhiteLightFitCore::prepare) and the knobs' re-anchoring (reanchor_input_curves) both take them.
std::vector<size_t> fallback_picture_cells(const uint16_t* grid, size_t n, const float film_base[3],
                                           bool base_is_rebate) {
  constexpr float kBaseCellStops = 0.25f, kHolderCellStops = 9.0f;
  std::vector<size_t> kept;
  if (!(film_base[1] > 0.0f && film_base[2] > 0.0f)) return kept;
  const float base_lim[2] = {film_base[1] * std::exp2(-kBaseCellStops), film_base[2] * std::exp2(-kBaseCellStops)};
  const float holder_lim = film_base[1] * std::exp2(-kHolderCellStops);
  for (size_t i = 0; i < n; ++i) {
    const float g = grid[i * 3 + 1], b = grid[i * 3 + 2];
    if ((base_is_rebate && g >= base_lim[0] && b >= base_lim[1]) || g <= holder_lim) continue;
    kept.push_back(i);
  }
  if (kept.size() < std::max<size_t>(16, n / 4) || kept.size() == n) kept.clear();
  return kept;
}

// What anchors the curves on a frame (negicc::CurveFrame) from its statistics: the search's matrix, the knee, and the
// film base read from the scan (opts), else the brightest grid cell per channel, as the station takes it. stats must
// outlive the result (its grid is not copied).
static negicc::CurveFrame curve_frame_of(const FrameStats& stats, const float* merged, const ParamSearchOptions& opts) {
  negicc::CurveFrame cf;
  cf.merged = merged;
  cf.knee = AUTO_KNEE;
  const size_t n = stats.grid.size() / 3;
  if (opts.film_base_rgb_d) {
    for (int c = 0; c < 3; ++c) cf.film_base[c] = (float)opts.film_base_rgb_d[c];
  } else if (opts.film_base_rgb) {
    for (int c = 0; c < 3; ++c) cf.film_base[c] = opts.film_base_rgb[c];
  } else {
    for (int c = 0; c < 3; ++c) cf.film_base[c] = 0.0f;
    for (size_t i = 0; i < n; ++i)
      for (int c = 0; c < 3; ++c) cf.film_base[c] = std::max(cf.film_base[c], (float)stats.grid[i * 3 + c]);
  }
  cf.grid = stats.grid.data();
  cf.n = (int)n;
  return cf;
}

// The largest factor t in [0, 1] (bisection; t = 0, the identity, always passes) by which channel ch's a and k are
// scaled to keep the shape where ok says.
template <typename Ok>
static float shape_scale_of(Ok ok) {
  if (ok(1.0f)) return 1.0f;
  float lo = 0.0f, hi = 1.0f;
  for (int it = 0; it < 24; ++it) {
    const float mid = 0.5f * (lo + hi);
    if (ok(mid)) lo = mid;
    else hi = mid;
  }
  return lo;
}

bool reanchor_input_curves(const ProfileBundle& bundle, const DinoV3Engine& engine, int target_idx,
                           const negicc::RgbView& frame, double scan_shutter_s, double scan_iso,
                           const ParamSearchOptions& opts, const negicc::InputCurves& curves, const float from[3],
                           const float to[3], float max_dev_stops, negicc::InputCurves& out, float scale[2]) {
  const AuditScope audit_scope;  // PassAudit (neg_process --check_renderer)
  out = curves;
  scale[0] = scale[1] = 1.0f;
  if (bundle.has_crosstalk || target_idx < 0 || target_idx >= (int)bundle.targets.size()) {
    std::cerr << "ERROR! Re-anchoring the input curves needs a white-light bundle's bracket" << std::endl;
    return false;
  }
  if (!curves.active()) return true;
  // The frame as the fit saw it: the same statistics' grid and the search's matrix (white light: M_frame).
  FrameStats stats;
  compute_frame_stats(frame, opts.crop_ratio, engine.max_size(), engine.patch_size(), stats);
  const FrameScale fs = frame_scale(bundle, (float)scan_shutter_s, (float)scan_iso, opts);
  negicc::CurveFrame cf = curve_frame_of(stats, fs.frame_matrix, opts);
  if (cf.n <= 0) return true;
  // On a fallback crop, the cells the curve fit anchored on (fallback_picture_cells): rebate and holder cells stay put
  // while picture cells move with the knobs, so counting them would move the anchors by less than the picture does.
  std::vector<uint16_t> kept_grid;
  if (opts.fallback_crop) {
    const std::vector<size_t> kept = fallback_picture_cells(cf.grid, (size_t)cf.n, cf.film_base,
                                                            opts.film_base_is_rebate);
    for (size_t i : kept) kept_grid.insert(kept_grid.end(), cf.grid + i * 3, cf.grid + i * 3 + 3);
    if (!kept.empty()) {
      cf.grid = kept_grid.data();
      cf.n = (int)kept.size();
    }
  }
  // Moved by the difference of two fresh anchors rather than replaced by the one at to, so a replay's recorded ref and
  // u_med carry over exactly where nothing moves.
  const negicc::InputCurves a0 = negicc::anchor_curves(curves, cf, from[0], from[1], from[2]);
  const negicc::InputCurves a1 = negicc::anchor_curves(curves, cf, to[0], to[1], to[2]);
  const ::ProfileData& pd = bundle.targets[target_idx].film_prof.data;
  for (int ch = 0; ch < 2; ++ch) {
    if (a0.ref[ch] > 0.0f && a1.ref[ch] > 0.0f) out.ref[ch] = curves.ref[ch] * (a1.ref[ch] / a0.ref[ch]);
    out.u_med[ch] = curves.u_med[ch] + (a1.u_med[ch] - a0.u_med[ch]);
    // At most 0, as input_curve_reference holds the cells it is read from: a hold point above ref would step the
    // curve there (curve_shape_ok). At 0 the held curve is the identity below ref.
    out.u_lo[ch] = std::min(curves.u_lo[ch] + (a1.u_lo[ch] - a0.u_lo[ch]), 0.0f);
    const int table_n = pd.in_trc_size[ch + 1];
    scale[ch] = shape_scale_of([&](float t) {
      return negicc::curve_shape_ok(t * out.a[ch], t * out.k[ch], out.u_med[ch], out.ref[ch], table_n, max_dev_stops,
                                    out.u_hold(ch));
    });
    out.a[ch] *= scale[ch];
    out.k[ch] *= scale[ch];
  }
  return true;
}

// The tone stage's plan on the render the conversion exports: the preview of profile pd at params (the search's units)
// at DINOv3's size, one inference on it for the tone heads' input, and the heads' predictions. features holds the
// search's own tone features on entry (read only if that inference fails) and the ones the heads read on return.
static void plan_tone_on_render(SearchFrame& fr, const ::ProfileData& pd, const ConversionParams& params,
                                const ToneHead* tone_head, int encoding, std::vector<float>& features,
                                ToneStagePlan& tp) {
  std::vector<uint8_t> pv;
  int pw = 0, ph = 0;
  if (tone_head && encoding == ::ENCODE_SRGB) {
    fr.render_net_preview(pd, params, pv, pw, ph);
    std::vector<float> mu_f, sg_f, tf;
    if (fr.predict_net(pv, pw, ph, mu_f, sg_f, tf) && tf.size() == (size_t)ToneHead::kInDim) {
      features.swap(tf);
      tp.features = "final";
    }
  }
  if (!tone_head) {
    tp.skipped = "off";
  } else if (encoding != ::ENCODE_SRGB) {
    tp.skipped = "encoding";
  } else if (features.size() != (size_t)ToneHead::kInDim ||
             !tone_head->run(features.data(), tp.pred_mean, tp.pred_sd)) {
    tp.skipped = "features";
  } else {
    tp.preview.swap(pv);
  }
}

namespace {

// ---- The joint fit -------------------------------------------------------------------------------------------
//
// g, b and the G and B curves' bend a_G, a_B (k is 0) in one Levenberg-Marquardt solve, with E tied to the lightness
// constraint: each candidate is scored at the E that renders the grid's median L* at target_L (Auto's), so the fit
// chooses its colour at the lightness the export will have. It sets both the scene-neutral balance (the neutral head's
// anchors) and the overall magenta-green balance (the search's intent field), on nine residuals:
//   r0, r1: the anchors' mean a* and b* toward (1 - w) of Auto's, w = m / (m + kEvidenceHalfMass) the evidence
//           shrinkage (m the sum of p^2 over the cells in range); r0 is divided by the anchors' mean a*'s standard
//           deviation, sqrt((h^2 + m) / (m + h)) kHeadSystematicSd (h = kEvidenceHalfMass), so that at high evidence
//           the anchors are trusted only as far as the head's systematic error allows;
//   r2, r3: the anchors' slopes of a* and b* over L* toward (1 - w s) of Auto's, s the slope shrink's share
//           (kSlopeSpanL), weighted 1/2 sqrt(vL / (vL + 100));
//   r4:     the intent field's mean a* residual, weighted by each cell's 1 / sigma_a^2 over every fit cell, less the
//           share a slope change moves it by (the field's mean L* sits away from the anchors'), less kGreenLeanSe of
//           its standard error (block sums over 4 x 4 cells, detrended in L*); divided by sqrt(se^2 +
//           kHeadSystematicSd^2);
//   r5, r6: the never-greener guard's hinges, on the guarded pass only (JointFitGuard);
//   r7, r8: sqrt(CurveFitOptions::joint_lambda) times a_G and a_B.
// r0, r1 and r4 carry the factor 1/1.5 the residuals have always had (so the damping and the guard weight keep their
// scale). The fit is evaluated on a per-cell model:
//   - each cell's three matrix rows are taken once (merged · rgb), and a candidate's (e, g, b) only scales them;
//   - the curve is applied to each cell's G and B value analytically, in(curve(v)), in place of composing the two
//     4096-entry tables per candidate (the export's tables sample the same function at their entries);
//   - E is solved within [e_lo, e_hi] by secant steps on log E warm-started from the previous candidate's E (one to
//     three grid renders), with a bracketed bisection as the fallback; a candidate whose E would leave the bounds is
//     not one (the export could not render it at target_L there);
//   - the solver has a forward-difference Jacobian, box bounds by projection and the shape (curve_shape_ok over the
//     whole table, at each candidate's anchor) by cutting a step back to the furthest point that keeps it.
// The result's curves are anchored at its E, g and b; the caller re-meters E on the real combined tables, which moves
// it by the small difference between the model and the tables.
class JointCurveModel {
 public:
  JointCurveModel(const PipelineConfig& cfg, const CurveFrame& f, const float* = nullptr, const float* = nullptr)
      : cfg_(cfg), f_(f), rows_(3 * f.n), L_(f.n), ug_(f.n), ub_(f.n) {
    for (int i = 0; i < f.n; ++i) {
      const Rgb x = load_u16(f.grid + 3 * i);
      for (int r = 0; r < 3; ++r)
        rows_[3 * i + r] = f.merged[3 * r] * x.r + f.merged[3 * r + 1] * x.g + f.merged[3 * r + 2] * x.b;
    }
    for (int r = 0; r < 3; ++r)
      fb_[r] = (f.merged[3 * r] * f.film_base[0] + f.merged[3 * r + 1] * f.film_base[1] +
                f.merged[3 * r + 2] * f.film_base[2]) / 65535.0f;
  }

  virtual ~JointCurveModel() = default;

  // The curves of shape (its a and k) anchored at (e, g, b), as anchor_curves anchors them.
  virtual InputCurves anchored(const InputCurves& shape, float e, float g, float b) {
    InputCurves c = shape;
    const float refs[2] = {knee_compress(e * g * fb_[1], f_.knee), knee_compress(e * b * fb_[2], f_.knee)};
    for (int i = 0; i < f_.n; ++i) {
      const float vg = std::max(knee_compress(e * g * rows_[3 * i + 1], f_.knee), 1e-12f);
      const float vb = std::max(knee_compress(e * b * rows_[3 * i + 2], f_.knee), 1e-12f);
      ug_[i] = std::min(std::log2(vg / std::max(refs[0], 1e-12f)), 0.0f);
      ub_[i] = std::min(std::log2(vb / std::max(refs[1], 1e-12f)), 0.0f);
    }
    c.ref[0] = refs[0];
    c.ref[1] = refs[1];
    c.u_lo[0] = f_.n ? *std::min_element(ug_.begin(), ug_.end()) : 0.0f;
    c.u_lo[1] = f_.n ? *std::min_element(ub_.begin(), ub_.end()) : 0.0f;
    c.u_med[0] = median(ug_);
    c.u_med[1] = median(ub_);
    return c;
  }

  // One cell through the pipeline with the curves applied to its G and B value (c anchored).
  virtual Lab cell_lab(int i, float e, float g, float b, const InputCurves& c) const {
    Rgb v = {knee_compress(e * rows_[3 * i], f_.knee), knee_compress(e * g * rows_[3 * i + 1], f_.knee),
             knee_compress(e * b * rows_[3 * i + 2], f_.knee)};
    v.g = clamp01(input_curve(v.g, c.ref[0], c.u_med[0], c.a[0], c.k[0], c.u_hold(0)));
    v.b = clamp01(input_curve(v.b, c.ref[1], c.u_med[1], c.a[1], c.k[1], c.u_hold(1)));
    return linear_srgb_to_lab(to_display(cfg_, pcs_to_linear_srgb_pre_shoulder(apply_profile(cfg_.profile, v))));
  }

  float median_L(float e, float g, float b, const InputCurves& shape) {
    const InputCurves c = anchored(shape, e, g, b);
    for (int i = 0; i < f_.n; ++i) L_[i] = cell_lab(i, e, g, b, c).L;
    std::nth_element(L_.begin(), L_.begin() + f_.n / 2, L_.end());
    return L_[f_.n / 2];
  }

  // Slope shrink: s0 of sd^2 / (sd^2 + s0^2), in L*; most of a slope measured over an L* spread well under s0 is kept.
  static constexpr float kSlopeSpanL = 6.0f;
  // Evidence shrinkage: the evidence mass (sum of p^2) at which the anchors' pull is half its full strength
  // (w = m / (m + this), inside the fit's residuals), so that a correction resting on very little neutral evidence is
  // not trusted. A policy value, not derived.
  // TODO: the value was checked on few low-evidence frames; re-check it on the scans that arrive through the web
  // portal as they accumulate (their evidence distribution, and the corrections of low-evidence scans at 6, 12, 24
  // and 48).
  static constexpr double kEvidenceHalfMass = 12.0;
  static double shrink_weight(double evidence) { return evidence / (evidence + kEvidenceHalfMass); }

  // The scene-neutral anchors for the sidecar's neutral statistics (neutral_stats_on): every cell Auto renders with
  // 2 < L* < 92 and p(neutral) > 0, weighted by p^2 normalised to sum to 1. Without the head's p, with fewer than 8
  // finite cells in range, or when every p^2 is 0, there are none (has_anchors() false).
  void set_scene_neutral(float e0, float g0, float b0) {
    neu_idx_.clear();
    neu_w_.clear();
    has_anchors_ = false;
    if (f_.n <= 0 || !f_.neutral_p) return;

    const InputCurves zero_c{};
    std::vector<Lab> lab0(f_.n);
    std::vector<float> c0(f_.n);
    for (int i = 0; i < f_.n; ++i) {
      lab0[i] = cell_lab(i, e0, g0, b0, zero_c);
      const float c = std::hypot(lab0[i].a, lab0[i].b);
      c0[i] = std::isfinite(c) && std::isfinite(lab0[i].L) ? c : INFINITY;
    }

    // The cells in range, collected by lightness band ((2, 22], (22, 45], (45, 70], (70, 92)) and used together: the
    // bands balance nothing; they only fix the order of the anchors and so of every sum over them (collecting them in
    // grid order instead moves 28 of 29 test frames by rounding).
    std::vector<int> bands[4];
    int total = 0;
    for (int i = 0; i < f_.n; ++i) {
      if (!std::isfinite(c0[i])) continue;
      const float L = lab0[i].L;
      if (L > 2.0f && L < 92.0f) {
        if (L <= 22.0f) bands[0].push_back(i);
        else if (L <= 45.0f) bands[1].push_back(i);
        else if (L <= 70.0f) bands[2].push_back(i);
        else bands[3].push_back(i);
        ++total;
      }
    }
    if (total < 8) return;

    std::vector<int> b_sel[4];
    std::vector<float> pw(f_.n, 0.0f);  // p^2 per cell
    for (int b = 0; b < 4; ++b) {
      for (int i : bands[b]) {
        const float p = std::clamp(f_.neutral_p[i], 0.0f, 1.0f);
        pw[i] = p * p;
        if (pw[i] > 0.0f) b_sel[b].push_back(i);
      }
    }

    float w_sum = 0.0f;
    for (int b = 0; b < 4; ++b) {
      for (int i : b_sel[b]) {
        neu_idx_.push_back(i);
        neu_w_.push_back(pw[i]);
        w_sum += pw[i];
      }
    }
    if (!(w_sum > 0.0f)) {
      neu_idx_.clear();
      neu_w_.clear();
      return;
    }
    for (float& w : neu_w_) w /= w_sum;
    has_anchors_ = true;
  }

  // set_scene_neutral found anchors (the head's p, with some evidence).
  bool has_anchors() const { return has_anchors_; }

  // The anchors' statistics (as neutral_stats_on) on this model's own render at (e, g, b) with the curves of shape.
  NeutralStats neutral_stats_model(float e, float g, float b, const InputCurves& shape) {
    NeutralStats st;
    st.m = (int)neu_idx_.size();
    if (st.m <= 0) return st;
    const InputCurves c = anchored(shape, e, g, b);
    std::vector<Lab> labs(st.m);
    double sL = 0.0, sa = 0.0, sb = 0.0;
    for (int k = 0; k < st.m; ++k) {
      const double w = neu_w_[k];
      labs[k] = cell_lab(neu_idx_[k], e, g, b, c);
      sL += w * labs[k].L;
      sa += w * labs[k].a;
      sb += w * labs[k].b;
    }
    return compute_neutral_moments(labs, sL, sa, sb, st);
  }

  // The intent loss's parts (grid_intent_loss_parts) on this model's own render at (e, g, b) with the curves of shape.
  LossParts loss_parts_model(float e, float g, float b, const InputCurves& shape, const float* mu, const float* sigma) {
    LossParts s;
    const InputCurves c = anchored(shape, e, g, b);
    for (int i = 0; i < f_.n; ++i) {
      const Lab lab = cell_lab(i, e, g, b, c);
      const float dL = (lab.L - mu[i * 3]) / std::max(sigma[i * 3], kSigmaFloor);
      const float da = (lab.a - mu[i * 3 + 1]) / std::max(sigma[i * 3 + 1], kSigmaFloor);
      const float db = (lab.b - mu[i * 3 + 2]) / std::max(sigma[i * 3 + 2], kSigmaFloor);
      s.L += static_cast<double>(dL) * dL;
      s.ab += static_cast<double>(da) * da + static_cast<double>(db) * db;
    }
    if (f_.n > 0) {
      s.L /= f_.n;
      s.ab /= f_.n;
    }
    return s;
  }

  NeutralStats neutral_stats_on(const PipelineConfig& cfg, float e, float g, float b) const {
    NeutralStats st;
    st.m = (int)neu_idx_.size();
    if (st.m <= 0) return st;
    float m[9];
    candidate_matrix(f_.merged, e, g, b, m);
    std::vector<Lab> labs(st.m);
    double sL = 0.0, sa = 0.0, sb = 0.0;
    for (int k = 0; k < st.m; ++k) {
      const int i = neu_idx_[k];
      const double w = neu_w_[k];
      labs[k] = linear_srgb_to_lab(to_display(cfg, convert_pixel_linear(cfg, m, f_.grid + 3 * i)));
      sL += w * labs[k].L;
      sa += w * labs[k].a;
      sb += w * labs[k].b;
    }
    return compute_neutral_moments(labs, sL, sa, sb, st);
  }

  // E with the grid's median L* at target_L within [e_lo, e_hi] (a larger E renders darker: the median falls with log
  // E, each cell's L* does). Secant steps on log E from e_warm (clamped into the bounds), each new point kept in a
  // bracket of the two nearest points either side of the target; where the secant leaves the bracket or stalls, the
  // bounds the bracket lacks are tested and the bracket bisected. False when the target lies outside the bounds (the
  // median at one bound is already past it): e is that bound, and the point is not one the export can render at
  // target_L.
  bool solve_e(float g, float b, const InputCurves& shape, float target_L, float e_warm, float e_lo, float e_hi,
               float tol, int& renders, float& e) {
    const float lo_t = std::log(e_lo), hi_t = std::log(e_hi);
    auto f = [&](float t) {
      ++renders;
      return median_L(std::exp(t), g, b, shape) - target_L;
    };
    // The bracket: ta the largest log E seen with the median above the target (f > 0), tc the smallest below it.
    bool has_a = false, has_c = false;
    float ta = lo_t, tc = hi_t;
    auto note = [&](float t, float ft) {
      if (ft > 0.0f) {
        if (!has_a || t > ta) ta = t;
        has_a = true;
      } else {
        if (!has_c || t < tc) tc = t;
        has_c = true;
      }
    };
    auto at = [&](float t, bool reached) {
      e = std::exp(t);
      return reached;
    };
    float t0 = std::min(hi_t, std::max(lo_t, std::log(e_warm))), f0 = f(t0);
    if (std::fabs(f0) <= tol) return at(t0, true);
    note(t0, f0);
    // The second point: 0.05 in log E towards the target. Where t0 sits on the bound that step would cross, the
    // target is beyond the bound (the median is monotonic in log E): not reachable.
    const float d = f0 > 0.0f ? 0.05f : -0.05f;
    const float t_bound = d > 0.0f ? hi_t : lo_t;
    if (t0 == t_bound) return at(t0, false);
    float t1 = (d > 0.0f) ? std::min(hi_t, t0 + d) : std::max(lo_t, t0 + d), f1 = f(t1);
    if (std::fabs(f1) <= tol) return at(t1, true);
    note(t1, f1);
    if (t1 == t_bound && (f1 > 0.0f) == (f0 > 0.0f)) return at(t1, false);  // still short at the bound
    for (int it = 0; it < 8; ++it) {
      if (f1 == f0) break;
      const float t2 = t1 - f1 * (t1 - t0) / (f1 - f0);
      const float b_lo = has_a ? ta : lo_t, b_hi = has_c ? tc : hi_t;
      if (!(t2 > b_lo && t2 < b_hi)) break;  // outside the bracket (or the bounds): bisect instead
      t0 = t1;
      f0 = f1;
      t1 = t2;
      f1 = f(t1);
      if (std::fabs(f1) <= tol) return at(t1, true);
      note(t1, f1);
    }
    // The bisection needs both sides: test the bound the bracket lacks (the target beyond it: not reachable).
    if (!has_a) {
      const float fl = f(lo_t);
      if (std::fabs(fl) <= tol) return at(lo_t, true);
      if (fl < 0.0f) return at(lo_t, false);
      note(lo_t, fl);
    }
    if (!has_c) {
      const float fh = f(hi_t);
      if (std::fabs(fh) <= tol) return at(hi_t, true);
      if (fh > 0.0f) return at(hi_t, false);
      note(hi_t, fh);
    }
    for (int it = 0; it < 40 && tc - ta > 1e-6f; ++it) {
      const float mid = 0.5f * (ta + tc), fm = f(mid);
      if (std::fabs(fm) <= tol) return at(mid, true);
      note(mid, fm);
    }
    e = std::exp(0.5f * (ta + tc));
    return true;
  }

 protected:
  NeutralStats compute_neutral_moments(const std::vector<Lab>& labs, double sL, double sa, double sb,
                                       NeutralStats& st) const {
    double vL = 0.0, sLa = 0.0, sLb = 0.0;
    for (int k = 0; k < st.m; ++k) {
      const double w = neu_w_[k];
      const double dL = labs[k].L - sL;
      vL += w * dL * dL;
      sLa += w * dL * (labs[k].a - sa);
      sLb += w * dL * (labs[k].b - sb);
    }
    const double ka = 50.0 * sLa / (vL + 25.0);
    const double kb = 50.0 * sLb / (vL + 25.0);
    st.a_bar = (float)sa;
    st.b_bar = (float)sb;
    st.k_a = (float)ka;
    st.k_b = (float)kb;
    return st;
  }

  static float median(std::vector<float> v) {
    if (v.empty()) return 0.0f;
    const size_t h = v.size() / 2;
    std::nth_element(v.begin(), v.begin() + h, v.end());
    const float hi = v[h];
    if (v.size() % 2) return hi;
    return 0.5f * (*std::max_element(v.begin(), v.begin() + h) + hi);
  }

  PipelineConfig cfg_;
  CurveFrame f_;
  float fb_[3] = {0.0f, 0.0f, 0.0f};
  std::vector<float> rows_, L_, ug_, ub_;
  std::vector<int> neu_idx_;
  std::vector<float> neu_w_;
  bool has_anchors_ = false;
};

// The shadow exemption's weight w_s = 1 - smoothstep((L*_Auto - kGreenGuardShadowL0) / kGreenGuardShadowWidth + 0.5):
// 1 in the deep shadows, 0.5 at L* 15, 0 above L* 20. smoothstep(x) = 3x^2 - 2x^3 on [0, 1], the cubic Hermite step.
constexpr double kGreenGuardShadowL0 = 15.0;
constexpr double kGreenGuardShadowWidth = 10.0;
// A cell's a* as the guard's means count it: a_Auto + d, d = a - a_Auto, with a negative d (the cell greener than at
// Auto) scaled by 1 - w_s, w_s the shadow weight of the cell's L* at Auto.
inline double green_guard_cell_a(double a, double a_auto, double L_auto) {
  if (!std::isfinite(a) || !std::isfinite(a_auto)) return a;
  const double d = a - a_auto;
  if (d >= 0.0) return a;
  const double x = std::clamp((L_auto - kGreenGuardShadowL0) / kGreenGuardShadowWidth + 0.5, 0.0, 1.0);
  const double ws = 1.0 - x * x * (3.0 - 2.0 * x);
  return a_auto + (1.0 - ws) * d;
}
constexpr float kGreenGuardWeight = 4.0f;
constexpr double kGreenGuardMinCells = 8.0;
constexpr double kGreenGuardMinMass = 2.0;

// The never-greener guard on one pass of the joint fit: its cells (Auto's render at L* 2..92), their p^2, Auto's a*
// and L* per cell, Auto's two means (ref) and which of them count. set_cells() takes the cells from Auto's render once
// Auto's E is solved; means() gives a candidate's two means; hinge() a mean's excess as the residual the guarded pass
// adds; binds() whether a result breaks the bound.
struct JointFitGuard {
  std::vector<char> in;
  std::vector<double> pw, auto_a, auto_L;  // p^2; Auto's a* (a cell a candidate renders non-finite counts at it) and L*
  double ref[2] = {0.0, 0.0};
  bool counted[2] = {false, false};

  // lab_auto(i): cell i's Lab on Auto's render; neutral_p: the head's p per cell, or null.
  template <typename AutoLab>
  void set_cells(int n, AutoLab lab_auto, const float* neutral_p) {
    in.assign(n, 0);
    pw.assign(n, 0.0);
    auto_a.assign(n, 0.0);
    auto_L.assign(n, 0.0);
    double na = 0.0, wp = 0.0;
    for (int i = 0; i < n; ++i) {
      const Lab l = lab_auto(i);
      if (!std::isfinite(l.L) || !std::isfinite(l.a) || !(l.L > 2.0f && l.L < 92.0f)) continue;
      in[i] = 1;
      auto_a[i] = l.a;
      auto_L[i] = l.L;
      const double p = neutral_p ? std::clamp((double)neutral_p[i], 0.0, 1.0) : 0.0;
      pw[i] = p * p;
      na += 1.0;
      wp += pw[i];
    }
    counted[0] = na >= kGreenGuardMinCells;
    counted[1] = wp >= kGreenGuardMinMass;
  }
  // a_of(i): the candidate's a* of cell i. v: the mean over the guard's cells and the p^2-weighted mean, each cell's
  // a* as green_guard_cell_a counts it.
  template <typename CellA>
  void means(CellA a_of, double v[2]) const {
    double sa = 0.0, na = 0.0, sp = 0.0, wp = 0.0;
    for (int i = 0; i < (int)in.size(); ++i) {
      if (!in[i]) continue;
      // The same cells for every candidate (the ones set_cells counted): a cell a candidate renders non-finite counts
      // at Auto's a*, so the two means never compare different populations.
      double a = a_of(i);
      if (!std::isfinite(a)) a = auto_a[i];
      a = green_guard_cell_a(a, auto_a[i], auto_L[i]);
      sa += a;
      na += 1.0;
      sp += pw[i] * a;
      wp += pw[i];
    }
    v[0] = na > 0 ? sa / na : 0.0;
    v[1] = wp > 0 ? sp / wp : 0.0;
  }
  double hinge(int k, const double v[2]) const {
    return counted[k] ? (double)kGreenGuardWeight * std::max(0.0, ref[k] - kGreenGuardTolAb - v[k]) : 0.0;
  }
  bool binds(int k, const double v[2]) const { return counted[k] && ref[k] - kGreenGuardTolAb - v[k] > 0.0; }
};

// The fifth residual's two stated constants (not derived, not tuned). kHeadSystematicSd: each head's frame-level
// systematic error on the overall a*, taken equal (1 a*) for the neutral head's anchors and the intent field; it caps
// how far either is trusted at high evidence, so their disagreement is split. kGreenLeanSe: the intent residual's
// target leans toward magenta by this many of its standard errors (a slightly magenta frame is preferred to a
// slightly green one).
constexpr double kHeadSystematicSd = 1.0;
constexpr double kGreenLeanSe = 1.0;

// The joint fit's Levenberg-Marquardt loop on a residual function of (p, e): forward differences, box bounds by
// projection, the shape (curve_shape_ok at each candidate's anchor) by cutting a step back, E solved at each point.
using JointResid = std::function<void(const float* p, float e, std::vector<double>& r)>;
struct JointLM {
  JointCurveModel* model;
  float g0, b0, e0, target_L, e_lo, e_hi;
  const int* table_n;
  CurveFitOptions o;
  float lo[4] = {}, hi[4] = {};
  int iters = 0, evaluations = 0, renders = 0;
  bool settled_all = true;

  InputCurves shape_of(const float* p) const {
    InputCurves c;
    c.hold = o.hold_slope;
    c.a[0] = p[2];
    c.a[1] = p[3];
    return c;
  }
  // g in [g0 * 2^-s, g0 * 2^s] and b alike (floored at kGainFloor), |a| <= curve_bound.
  void bounds() {
    const float g_lo = g0 * std::exp2(-o.g_bound_stops), g_hi = g0 * std::exp2(o.g_bound_stops);
    const float b_lo = b0 * std::exp2(-o.b_bound_stops), b_hi = b0 * std::exp2(o.b_bound_stops);
    const float l[4] = {std::max(kGainFloor, g_lo), std::max(kGainFloor, b_lo), -o.curve_bound, -o.curve_bound};
    const float h[4] = {g_hi, b_hi, o.curve_bound, o.curve_bound};
    std::copy(l, l + 4, lo);
    std::copy(h, h + 4, hi);
  }
  bool solve_point(const float* p, float e_warm, float& e, bool check_shape) {
    const InputCurves shape = shape_of(p);
    if (o.solve_e) {
      if (!model->solve_e(p[0], p[1], shape, target_L, e_warm, e_lo, e_hi, o.e_tol_L, renders, e)) return false;
    } else {
      e = e0;
    }
    if (!check_shape) return true;
    const InputCurves c = model->anchored(shape, e, p[0], p[1]);
    return curve_shape_ok(c.a[0], c.k[0], c.u_med[0], c.ref[0], table_n[0], o.max_dev_stops, c.u_hold(0)) &&
           curve_shape_ok(c.a[1], c.k[1], c.u_med[1], c.ref[1], table_n[1], o.max_dev_stops, c.u_hold(1));
  }
  bool evaluate(const JointResid& R, const float* p, float e_warm, float& e, std::vector<double>& r, double& cost,
                bool check_shape) {
    ++evaluations;
    if (!solve_point(p, e_warm, e, check_shape)) return false;
    R(p, e, r);
    double s = 0.0;
    for (double v : r) s += v * v;
    cost = s;
    return std::isfinite(cost);
  }
  float cut_back(const float* p, const float* q, float e, float& e_t) {
    float t_ok = 0.0f, t_bad = 1.0f;
    e_t = e;
    for (int it = 0; it < 10; ++it) {
      const float t = 0.5f * (t_ok + t_bad);
      float qt[4];
      for (int j = 0; j < 4; ++j) qt[j] = p[j] + t * (q[j] - p[j]);
      float et = e;
      if (solve_point(qt, e, et, true)) {
        t_ok = t;
        e_t = et;
      } else {
        t_bad = t;
      }
    }
    return t_ok;
  }
  // p in/out (start / result), e in/out. False when the start is infeasible.
  bool run(const JointResid& R, float* p, float& e) {
    std::vector<double> r, rt, rj;
    double cost = 0.0;
    float e_s = e;
    if (!evaluate(R, p, e_s, e, r, cost, true)) return false;
    const int m = 4;
    double lambda = 1e-3;
    bool settled = cost <= 1e-12;
    for (int iter = 0; iter < 25 && !settled; ++iter) {
      const size_t nr = r.size();
      std::vector<double> J(nr * m, 0.0);
      for (int j = 0; j < m; ++j) {
        float q[4];
        std::copy(p, p + 4, q);
        const float h = (q[j] + 1e-3f <= hi[j]) ? 1e-3f : -1e-3f;
        q[j] += h;
        float ej = e;
        double cj = 0.0;
        if (!evaluate(R, q, e, ej, rj, cj, false) || rj.size() != nr) continue;
        for (size_t k = 0; k < nr; ++k) J[k * m + j] = (rj[k] - r[k]) / h;
      }
      double A[4][4] = {}, gvec[4] = {};
      for (size_t k = 0; k < nr; ++k)
        for (int a = 0; a < m; ++a) {
          gvec[a] += J[k * m + a] * r[k];
          for (int bb = a; bb < m; ++bb) A[a][bb] += J[k * m + a] * J[k * m + bb];
        }
      for (int a = 0; a < m; ++a)
        for (int bb = 0; bb < a; ++bb) A[a][bb] = A[bb][a];
      for (int a = 0; a < m; ++a)
        if ((p[a] <= lo[a] + 1e-5f && gvec[a] > 0.0) || (p[a] >= hi[a] - 1e-5f && gvec[a] < 0.0)) {
          for (int bb = 0; bb < m; ++bb) A[a][bb] = A[bb][a] = 0.0;
          A[a][a] = 1.0;
          gvec[a] = 0.0;
        }
      bool accepted = false;
      for (int tries = 0; tries < 10 && !accepted; ++tries) {
        double M[4][5];
        for (int a = 0; a < m; ++a) {
          for (int bb = 0; bb < m; ++bb) M[a][bb] = A[a][bb] + (a == bb ? lambda * std::max(A[a][a], 1e-6) : 0.0);
          M[a][4] = -gvec[a];
        }
        for (int c = 0; c < m; ++c) {
          int piv = c;
          for (int rr = c + 1; rr < m; ++rr)
            if (std::fabs(M[rr][c]) > std::fabs(M[piv][c])) piv = rr;
          for (int cc = 0; cc < 5; ++cc) std::swap(M[c][cc], M[piv][cc]);
          if (std::fabs(M[c][c]) < 1e-300) M[c][c] = 1e-300;
          for (int rr = c + 1; rr < m; ++rr) {
            const double fct = M[rr][c] / M[c][c];
            for (int cc = c; cc < 5; ++cc) M[rr][cc] -= fct * M[c][cc];
          }
        }
        double delta[4];
        for (int c = m - 1; c >= 0; --c) {
          double sum = M[c][4];
          for (int cc = c + 1; cc < m; ++cc) sum -= M[c][cc] * delta[cc];
          delta[c] = sum / M[c][c];
        }
        float step = 0.0f;
        for (int j = 0; j < m; ++j)
          step = std::max(step, std::fabs(std::min(hi[j], std::max(lo[j], p[j] + (float)delta[j])) - p[j]));
        if (step < 1e-5f) {
          settled = true;
          break;
        }
        float q[4], eq = e;
        double cq = 0.0;
        bool feasible = false;
        for (float step_s : {1.0f, 0.5f, 0.25f, 0.1f, 0.05f}) {
          float qt[4];
          for (int j = 0; j < m; ++j) qt[j] = std::min(hi[j], std::max(lo[j], p[j] + step_s * (float)delta[j]));
          float eq_t = e;
          double cq_t = 0.0;
          bool ok = evaluate(R, qt, e, eq_t, rt, cq_t, true);
          if (!ok && step_s == 1.0f) {
            float e_t = e;
            const float t_ok = cut_back(p, qt, e, e_t);
            if (t_ok > 0.0f) {
              for (int j = 0; j < m; ++j) qt[j] = p[j] + t_ok * (qt[j] - p[j]);
              ok = evaluate(R, qt, e_t, eq_t, rt, cq_t, true);
            }
          }
          if (ok && cq_t < cost) {
            std::copy(qt, qt + 4, q);
            eq = eq_t;
            cq = cq_t;
            feasible = true;
            break;
          }
        }
        if (feasible) {
          const double gain = cost - cq;
          std::copy(q, q + 4, p);
          e = eq;
          r.swap(rt);
          cost = cq;
          lambda = std::max(lambda / 3.0, 1e-9);
          accepted = true;
          ++iters;
          if (gain < 1e-6 * std::max(1.0, cost) || cost < 1e-8) settled = true;
        } else {
          lambda *= 4.0;
        }
      }
      if (!accepted && !settled) break;
    }
    settled_all = settled_all && settled;
    return true;
  }
};

// Weighted moments over a cell set: mean L*, a*, b*, the L* variance and the slopes 50 cov / (var + 25).
struct JointMoments {
  double L = 0, a = 0, b = 0, vL = 0, ka = 0, kb = 0;
};
inline JointMoments joint_moments(const std::vector<Lab>& labs, const std::vector<int>& idx,
                                  const std::vector<double>& w) {
  JointMoments m;
  double ws = 0;
  for (size_t k = 0; k < idx.size(); ++k) {
    const Lab& l = labs[idx[k]];
    ws += w[k];
    m.L += w[k] * l.L;
    m.a += w[k] * l.a;
    m.b += w[k] * l.b;
  }
  if (!(ws > 0)) return m;
  m.L /= ws;
  m.a /= ws;
  m.b /= ws;
  double sLa = 0, sLb = 0;
  for (size_t k = 0; k < idx.size(); ++k) {
    const Lab& l = labs[idx[k]];
    const double dL = l.L - m.L, wk = w[k] / ws;
    m.vL += wk * dL * dL;
    sLa += wk * dL * (l.a - m.a);
    sLb += wk * dL * (l.b - m.b);
  }
  m.ka = 50.0 * sLa / (m.vL + 25.0);
  m.kb = 50.0 * sLb / (m.vL + 25.0);
  return m;
}

}  // namespace

// The joint fit: g, b, a_G and a_B in one Levenberg-Marquardt solve, E tied to Auto's median L*, on five residuals
// and the curve damping (see the section comment above). ok false: fewer than 8 cells in range, or no feasible start;
// the caller then keeps Auto's colour. The fit runs without the never-greener guard first; when its result is greener
// than Auto's (deep shadows exempt) it runs again from the start with the guard's hinges.
//
// The same solve on any model (the print's own fit renders its cells through the print: PrintCellModel).
static JointCurveFit joint_fit_on(JointCurveModel& model, const CurveFrame& f, const JointFitField& fi, float e0,
                                  float g0, float b0, float target_L, const int table_n[2], const CurveFitOptions& o,
                                  float e_lo, float e_hi) {
  JointCurveFit out;
  out.ok = false;
  const int n = f.n;
  if (!(e_lo > 0.0f)) e_lo = e0 * 0.25f;
  if (!(e_hi > e_lo)) e_hi = std::max(e_lo, e0 * 4.0f);
  JointLM lm{&model, g0, b0, e0, target_L, e_lo, e_hi, table_n, o};
  lm.bounds();
  const double sqrt_lambda = std::sqrt(std::max(0.0, (double)o.joint_lambda));
  auto labs_at = [&](const float* p, float e, std::vector<Lab>& labs) {
    const InputCurves c = model.anchored(lm.shape_of(p), e, p[0], p[1]);
    labs.resize(n);
    for (int i = 0; i < n; ++i) labs[i] = model.cell_lab(i, e, p[0], p[1], c);
  };

  // Auto: E solved, its cells; the cells in range (2 < L* < 92 at Auto) and their p^2, whose sum is the evidence m.
  const float p0[4] = {g0, b0, 0.0f, 0.0f};
  float eA = e0;
  if (!lm.solve_point(p0, e0, eA, true)) {
    out.skipped = "start";
    return out;
  }
  std::vector<Lab> lab0;
  labs_at(p0, eA, lab0);
  std::vector<int> B;
  std::vector<double> p2;
  double m = 0.0;
  for (int i = 0; i < n; ++i) {
    const Lab& l = lab0[i];
    if (!std::isfinite(l.L) || !std::isfinite(l.a) || !std::isfinite(l.b) || !(l.L > 2.0f && l.L < 92.0f)) continue;
    B.push_back(i);
    const double p = f.neutral_p ? std::clamp((double)f.neutral_p[i], 0.0, 1.0) : 0.0;
    p2.push_back(p * p);
    m += p * p;
  }
  out.evidence = (float)m;
  if ((int)B.size() < 8) {
    out.skipped = "cells";
    return out;
  }

  JointFitGuard guard;
  auto guard_means = [&](const float* p, float e, double v[2]) {
    const InputCurves c = model.anchored(lm.shape_of(p), e, p[0], p[1]);
    guard.means([&](int i) { return (double)model.cell_lab(i, e, p[0], p[1], c).a; }, v);
  };
  {
    const InputCurves c = model.anchored(InputCurves{}, eA, g0, b0);
    guard.set_cells(n, [&](int i) { return model.cell_lab(i, eA, g0, b0, c); }, f.neutral_p);
    guard_means(p0, eA, guard.ref);
  }
  for (int k = 0; k < 2; ++k) {
    out.guard.counted[k] = guard.counted[k];
    out.guard.auto_a[k] = (float)guard.ref[k];
  }

  // The anchors' weights: p^2, plus kAnchorEps spread evenly so that a frame without evidence still has defined
  // moments (they then carry no weight in the residuals: w = 0).
  constexpr double kAnchorEps = 1e-3;
  const double w = JointCurveModel::shrink_weight(m);
  std::vector<double> om(B.size());
  for (size_t k = 0; k < B.size(); ++k) om[k] = (p2[k] + kAnchorEps / B.size()) / (m + kAnchorEps);
  const JointMoments M0 = joint_moments(lab0, B, om);
  const double slope_share = M0.vL / (M0.vL + (double)JointCurveModel::kSlopeSpanL * JointCurveModel::kSlopeSpanL);
  const double w_slope = 0.5 * std::sqrt(M0.vL / (M0.vL + 100.0));
  // The anchors' mean a*: a noise term over m anchors plus the head's systematic error (kHeadSystematicSd, in units
  // of the noise), sigma = sqrt((h^2 + m) / (m + h)), h = kEvidenceHalfMass.
  constexpr double h = JointCurveModel::kEvidenceHalfMass;
  const double sig_anc = std::sqrt((h * h + m) / (m + h)) * kHeadSystematicSd;
  const double kt_a = (1.0 - w * slope_share) * M0.ka, kt_b = (1.0 - w * slope_share) * M0.kb;

  // The intent field's precision weights (1 / sigma_a^2) over every fit cell, normalised. Without a field (no mu or
  // sigma, or block indices that do not cover the cells) or with no precision at all, the fifth residual is absent
  // and the fit is the four-residual fit.
  bool intent = fi.mu && fi.sigma && fi.nbx > 0 && (int)fi.bx.size() == n && (int)fi.by.size() == n;
  // Each cell's block within the field: 0 <= bx < nbx, and 0 <= by < n (a block row holds at least one cell).
  for (int i = 0; intent && i < n; ++i) intent = fi.bx[i] >= 0 && fi.bx[i] < fi.nbx && fi.by[i] >= 0 && fi.by[i] < n;
  std::vector<double> al(n, 0.0);
  double asum = 0;
  if (intent) {
    for (int i = 0; i < n; ++i) {
      const double s = std::max((double)fi.sigma[3 * i + 1], 1e-3);
      al[i] = 1.0 / (s * s);
      if (!std::isfinite(lab0[i].a)) al[i] = 0.0;
      asum += al[i];
    }
    intent = asum > 0.0;
  }
  double se = 0.0, dL50 = 0.0;
  if (intent) {
    for (double& v : al) v /= asum;
    double La = 0;
    for (int i = 0; i < n; ++i) La += al[i] * lab0[i].L;
    // The standard error of the field's mean a* residual at Auto: block sums over 4 x 4 cell blocks of the residual,
    // linearly detrended in L*.
    std::vector<double> d0(n);
    double dbar = 0;
    for (int i = 0; i < n; ++i) {
      d0[i] = al[i] > 0 ? fi.mu[3 * i + 1] - lab0[i].a : 0.0;
      dbar += al[i] * d0[i];
    }
    double szz = 0, szd = 0;
    for (int i = 0; i < n; ++i) {
      const double z = (lab0[i].L - La) / 50.0;
      szz += al[i] * z * z;
      szd += al[i] * z * (d0[i] - dbar);
    }
    const double kd = szz > 0 ? szd / szz : 0.0;
    std::vector<double> bs((size_t)fi.nbx * (1 + *std::max_element(fi.by.begin(), fi.by.end())), 0.0);
    for (int i = 0; i < n; ++i) {
      const double dt = (d0[i] - dbar) - kd * (lab0[i].L - La) / 50.0;
      bs[(size_t)fi.by[i] * fi.nbx + fi.bx[i]] += al[i] * dt;
    }
    double se2 = 0;
    for (double v : bs) se2 += v * v;
    se = std::sqrt(se2);
    // The lever arm: the field's weighted mean L* sits away from the anchors', so a slope change moves the field's
    // mean a*; (k_a - kt_a) dL50 removes that share, dL50 = (L_field - L_anchors) / 50 x (vL + 25) / max(vL, 25)
    // (k_a is the slope damped by vL / (vL + 25); below vL = 25, anchors on one object of nearly one lightness, the
    // undamping stops at 2 so a slope measured over a narrow span is not amplified).
    dL50 = (La - M0.L) / 50.0 * (M0.vL + 25.0) / std::max(M0.vL, 25.0);
  }
  constexpr double c_res = 1.0 / 1.5;   // the factor 1/1.5 of r0, r1 and r4 (the joint fit's notes above)
  const double r4_scale = c_res / std::sqrt(se * se + kHeadSystematicSd * kHeadSystematicSd);
  bool guard_path = false;
  std::vector<Lab> labs;
  auto r4_of = [&](const std::vector<Lab>& L, const JointMoments& Mp) {
    if (!intent) return 0.0;
    // A cell the candidate renders non-finite is skipped without renormalising the weights (the sum shrinks a little).
    double s = 0;
    for (int i = 0; i < n; ++i)
      if (al[i] > 0 && std::isfinite(L[i].a)) s += al[i] * (L[i].a - fi.mu[3 * i + 1]);
    return r4_scale * (s - (Mp.ka - kt_a) * dL50 - kGreenLeanSe * se);
  };
  const JointResid R = [&](const float* q, float eq, std::vector<double>& r) {
    labs_at(q, eq, labs);
    const JointMoments Mp = joint_moments(labs, B, om);
    r.assign(9, 0.0);
    r[0] = c_res / sig_anc * (Mp.a - (1.0 - w) * M0.a);
    r[1] = c_res * (Mp.b - (1.0 - w) * M0.b);
    r[2] = w_slope * (Mp.ka - kt_a);
    r[3] = w_slope * (Mp.kb - kt_b);
    r[4] = r4_of(labs, Mp);
    if (guard_path) {
      double v[2];
      guard.means([&](int i) { return (double)labs[i].a; }, v);
      r[5] = guard.hinge(0, v);
      r[6] = guard.hinge(1, v);
    }
    r[7] = sqrt_lambda * q[2];
    r[8] = sqrt_lambda * q[3];
  };
  auto loss_at = [&](const float* q, float eq) {
    std::vector<double> r;
    R(q, eq, r);
    double s = 0.0;
    for (int k = 0; k < 5; ++k) s += r[k] * r[k];
    return s;
  };
  out.shrink = (float)w;
  out.slope_share = (float)slope_share;
  out.span_L = (float)std::sqrt(M0.vL);
  out.anchor_sd = (float)sig_anc;
  out.intent_se = (float)se;
  out.intent_auto = intent ? (float)(r4_of(lab0, M0) / r4_scale) : 0.0f;
  out.loss_before = loss_at(p0, eA);

  float p[4];
  float e = eA;
  std::copy(p0, p0 + 4, p);
  lm.run(R, p, e);  // cannot fail here: its start, Auto's point, was solved above
  {
    double v[2];
    guard_means(p, e, v);
    out.guard.free_fit_a[0] = (float)v[0];
    out.guard.free_fit_a[1] = (float)v[1];
    if (guard.binds(0, v) || guard.binds(1, v)) {
      guard_path = true;
      std::copy(p0, p0 + 4, p);
      e = eA;
      lm.settled_all = true;  // the free fit's result is discarded, and with it whether its run settled
      lm.run(R, p, e);
      out.guard.refit = true;
    }
  }
  {
    double v[2];
    guard_means(p, e, v);
    for (int k = 0; k < 2; ++k) {
      out.guard.fit_a[k] = (float)v[k];
      if (guard.binds(k, v)) out.guard.binding = true;
    }
  }
  guard_path = false;
  labs_at(p, e, labs);
  out.intent_after = intent ? (float)(r4_of(labs, joint_moments(labs, B, om)) / r4_scale) : 0.0f;
  out.loss_after = loss_at(p, e);
  out.ok = true;
  out.feasible = true;
  out.converged = lm.settled_all;
  out.iterations = lm.iters;
  out.evaluations = lm.evaluations;
  out.renders = lm.renders;
  out.g = p[0];
  out.b = p[1];
  out.e = e;
  out.curves = model.anchored(lm.shape_of(p), e, p[0], p[1]);
  return out;
}

JointCurveFit fit_input_curves_joint(const PipelineConfig& cfg, const CurveFrame& f, const JointFitField& fi, float e0,
                                     float g0, float b0, float target_L, const int table_n[2], const CurveFitOptions& o,
                                     float e_lo, float e_hi) {
  JointCurveModel model(cfg, f);
  return joint_fit_on(model, f, fi, e0, g0, b0, target_L, table_n, o, e_lo, e_hi);
}

namespace {

// The grid's median L* through cfg at (e, g, b) (nearest rank over the cells).
inline float grid_median_L(const PipelineConfig& cfg, const float* merged, float e, float g, float b,
                           const uint16_t* grid, int n) {
  if (n <= 0) return 0.0f;
  float m[9];
  candidate_matrix(merged, e, g, b, m);
  std::vector<float> L(n);
  for (int i = 0; i < n; ++i) L[i] = linear_srgb_to_lab(to_display(cfg, convert_pixel_linear(cfg, m, grid + 3 * i))).L;
  std::nth_element(L.begin(), L.begin() + n / 2, L.end());
  return L[n / 2];
}

// E re-metered so the grid's median L* through the combined profile at the fitted g, b equals target_L (Auto's): a
// bisection in log E (a larger E renders darker), the curves (shape's a and k) anchored at each E it tries, so the
// profile it measures is the one the export renders at that E. cfg carries the bracket's own profile. The bisection
// runs over [e_centre / 2, 2 e_centre] within [e_lo, e_hi] when the target lies there (both ends tested first), else
// over [e_lo, e_hi]; where the target lies outside those too, *clipped is set and E is the bound it reached. It is used
// instead of a fixed point on E, g and b after the fit, which would follow its own darker render.
inline float solve_e_for_median_L(PipelineConfig cfg, const CurveFrame& f, const InputCurves& shape, float e_centre,
                                  float e_lo, float e_hi, float g, float b, float target_L, bool* clipped = nullptr,
                                  int iters = 40) {
  const ProfileData base = cfg.profile;
  CombinedProfile comb;
  auto median_at = [&](float e) {
    comb.build(base, anchor_curves(shape, f, e, g, b));
    cfg.profile = comb.data;
    return grid_median_L(cfg, f.merged, e, g, b, f.grid, f.n);
  };
  if (clipped) *clipped = false;
  float lo = std::max(e_lo, e_centre * 0.5f), hi = std::min(e_hi, e_centre * 2.0f);
  const bool enclosed = lo < hi && median_at(lo) >= target_L && median_at(hi) <= target_L;
  if (!enclosed) {
    lo = e_lo;
    hi = e_hi;
    const float L_lo = median_at(lo), L_hi = median_at(hi);
    const bool dark_at_lo = L_lo + 0.05f < target_L;  // darker than the target even at the lowest E
                                                      // (0.05 L* LUT tolerance)
    if (dark_at_lo || L_hi - 0.05f > target_L) {      // or lighter even at the highest
      if (clipped) *clipped = true;
      return L_lo < target_L ? lo : hi;
    }
    if (L_lo <= target_L) return lo;
    if (L_hi >= target_L) return hi;
  }
  for (int i = 0; i < iters; ++i) {
    const float mid = std::sqrt(lo * hi);
    if (median_at(mid) < target_L) hi = mid;
    else lo = mid;
  }
  return std::sqrt(lo * hi);
}

}  // namespace

namespace {

// The white-light fit on plain data (fit_white_light_curves): the steps after the frame and its intent field are
// known, in the order run() takes them, and the state they share. neg_process's WhiteLightFit and the companion
// application both run it.
class WhiteLightFitCore {
 public:
  WhiteLightFitCore(const WhiteLightFitData& d, const negicc::CurveFitOptions& fit_opts,
                    const WhiteLightRolloff& rolloff, WhiteLightFitResult& out)
      : d_(d), fit_opts_(fit_opts), rolloff_(rolloff), out_(out) {}

  bool run() {
    // Pinned parameters: g and b stay at the search's, which held them, and E is neither solved per candidate nor
    // re-metered.
    if (d_.pin_mask & PIN_G) fit_opts_.g_bound_stops = 0.0f;
    if (d_.pin_mask & PIN_B) fit_opts_.b_bound_stops = 0.0f;
    if (pin_e()) fit_opts_.solve_e = false;
    if (!prepare()) return false;
    fit_and_remeter();
    compose_curves();
    record();
    return true;
  }

 private:
  bool pin_e() const { return (d_.pin_mask & PIN_E) != 0; }

  // The export's roll-off on profile p (the bracket's tables composed with curves c) at (e, g, b), as the
  // conversion measures it (sRGB only).
  float rolloff_at(const negicc::ProfileData& p, const negicc::InputCurves& c, float e, float g, float b,
                   float* q995) const {
    if (d_.encoding != ::ENCODE_SRGB) return 1.0f;
    return rolloff_(p, c, e, g, b, q995);
  }

  // ---- 0. Prepare: the curves' anchor, the cells the fit uses, Auto's render and lightness, E's bounds, and the
  // scene-neutral anchors ----
  bool prepare() {
    const size_t n = (size_t)d_.n;
    if (d_.mu.size() != n * 3 || d_.sigma.size() != n * 3 || n == 0 || !d_.prof || !d_.grid || !d_.merged ||
        d_.grid_w < 1 || n % (size_t)d_.grid_w != 0) {
      std::cerr << "ERROR! The curve fit's intent field does not match the frame's grid" << std::endl;
      return false;
    }
    static_cast<negicc::ProfileData&>(base_) = *d_.prof;
    out_.options = fit_opts_;
    mu_ = d_.mu;
    sigma_ = d_.sigma;
    std::vector<float> neutral_p = d_.neutral_p;
    // The curves' anchor on this frame: the film base given, else the brightest grid cell per channel (of the whole
    // grid, before any cell is left out below).
    cf_ = negicc::CurveFrame{};
    cf_.merged = d_.merged;
    cf_.knee = AUTO_KNEE;
    if (d_.has_film_base) {
      for (int c = 0; c < 3; ++c) cf_.film_base[c] = d_.film_base[c];
    } else {
      for (size_t i = 0; i < n; ++i)
        for (int c = 0; c < 3; ++c) cf_.film_base[c] = std::max(cf_.film_base[c], (float)d_.grid[i * 3 + c]);
    }
    cf_.grid = d_.grid;
    cf_.n = (int)n;
    // On a fallback crop the cells that are not picture (fallback_picture_cells) are left out of the fit, the re-meter
    // and the losses, with their intent cells.
    fit_grid_ = d_.grid;
    nf_ = n;
    out_.cells_total = (int)n;
    std::vector<size_t> kept_idx;
    auto filter_intent = [&](std::vector<float>& m, std::vector<float>& s) {
      if (kept_idx.empty()) return;
      std::vector<float> km, ks;
      km.reserve(kept_idx.size() * 3);
      ks.reserve(kept_idx.size() * 3);
      for (size_t i : kept_idx) {
        km.insert(km.end(), m.begin() + i * 3, m.begin() + i * 3 + 3);
        ks.insert(ks.end(), s.begin() + i * 3, s.begin() + i * 3 + 3);
      }
      m.swap(km);
      s.swap(ks);
    };
    if (d_.fallback_crop) {
      std::vector<size_t> try_idx = fallback_picture_cells(d_.grid, n, cf_.film_base, d_.film_base_is_rebate);
      for (size_t i : try_idx) kept_grid_.insert(kept_grid_.end(), d_.grid + i * 3, d_.grid + i * 3 + 3);
      if (!try_idx.empty()) {
        out_.cells_excluded = (int)(n - kept_grid_.size() / 3);
        nf_ = kept_grid_.size() / 3;
        fit_grid_ = kept_grid_.data();
        kept_idx.swap(try_idx);
        filter_intent(mu_, sigma_);
        if (neutral_p.size() == n) {
          std::vector<float> kp;
          kp.reserve(kept_idx.size());
          for (size_t i : kept_idx) kp.push_back(neutral_p[i]);
          neutral_p.swap(kp);
        }
        cf_.grid = fit_grid_;
        cf_.n = (int)nf_;
        if (d_.verbose) {
          std::cout << "Curves: fallback crop, " << out_.cells_excluded << " of " << n
                    << " grid cells at the film base's level or holder-dark left out\n";
        }
      }
    }
    neutral_p_ = neutral_p;
    if (neutral_p_.size() == nf_) cf_.neutral_p = neutral_p_.data();
    // The intent field over the fit's cells for the fit's fifth residual, and each cell's 4 x 4 block of the grid.
    field_.mu = mu_.data();
    field_.sigma = sigma_.data();
    field_.bx.clear();
    field_.by.clear();
    for (size_t k = 0; k < nf_; ++k) {
      const size_t i = kept_idx.empty() ? k : kept_idx[k];
      field_.bx.push_back((int)(i % d_.grid_w) / 4);
      field_.by.push_back((int)(i / d_.grid_w) / 4);
    }
    field_.nbx = (d_.grid_w + 3) / 4;
    // The export's render of the grid: its encoding and the roll-off it measures, which only the sRGB encoding
    // applies, so the median L* the re-meter matches is the one the export renders.
    out_.encoding = d_.encoding;
    q995_auto_ = 0.0f;
    out_.x_hi_auto = rolloff_at(base_, negicc::InputCurves{}, d_.e, d_.g, d_.b, &q995_auto_);
    cfg_auto_ = make_pipeline_config(base_, AUTO_KNEE, out_.x_hi_auto, d_.encoding);
    // Auto's grid median L* on the bracket's own profile, as the export renders Auto's result: the lightness the fit
    // keeps (within kIntentMinL..kIntentMaxL).
    target_L_ = negicc::grid_median_L(cfg_auto_, d_.merged, d_.e, d_.g, d_.b, fit_grid_, (int)nf_);
    // A pinned E keeps its own lightness, whatever it is.
    fit_target_L_ = pin_e() ? target_L_ : std::clamp(target_L_, kIntentMinL, kIntentMaxL);
    // Auto's loss parts on the same render; both before step 3 replaces the profile's tables (cfg points at them).
    out_.parts_auto = negicc::grid_intent_loss_parts(cfg_auto_, d_.merged, d_.e, d_.g, d_.b,
                                                     fit_grid_, (int)nf_, mu_.data(), sigma_.data());
    table_n_[0] = base_.in_trc_size[1];
    table_n_[1] = base_.in_trc_size[2];

    // The bounds of E for the fit and the re-meter: the bracket's calibrated range (its enclosure, which the search
    // measured) widened to hold Auto's E with a margin that scales with the gain bounds (0.1 + 0.5 * max(s_g, s_b)
    // stops), so a gain change has E room to hold Auto's median L*; without a range, 2 stops either side of Auto's E.
    const float s_gain = std::max(fit_opts_.g_bound_stops, fit_opts_.b_bound_stops);
    const float margin = std::exp2(0.1f + 0.5f * s_gain);
    if (d_.e_range_lo > 0.0f && d_.e_range_hi >= d_.e_range_lo) {
      out_.e_lo = std::min(d_.e_range_lo, d_.e / margin);
      out_.e_hi = std::max(d_.e_range_hi, d_.e * margin);
    } else {
      out_.e_lo = d_.e * 0.25f;
      out_.e_hi = d_.e * 4.0f;
    }

    e_start_ = d_.e;
    out_.intent_lightness_failed = (fit_target_L_ != target_L_);
    if (out_.intent_lightness_failed) {
      out_.fallback_target_L = fit_target_L_;
      out_.e_lo = std::min(out_.e_lo, d_.e * 0.25f);
      out_.e_hi = std::max(out_.e_hi, d_.e * 4.0f);
      e_start_ = negicc::solve_e_for_median_L(cfg_auto_, cf_, negicc::InputCurves{}, d_.e, out_.e_lo, out_.e_hi,
                                              d_.g, d_.b, fit_target_L_, &out_.fallback_clipped);
      out_.fallback_e_moved = std::fabs(e_start_ - d_.e) > 1e-6f * std::max(1.0f, std::fabs(d_.e));
      out_.x_hi_auto = rolloff_at(base_, negicc::InputCurves{}, e_start_, d_.g, d_.b, &q995_auto_);
      cfg_auto_ = make_pipeline_config(base_, AUTO_KNEE, out_.x_hi_auto, d_.encoding);
      out_.e_lo = std::min(out_.e_lo, e_start_ / margin);
      out_.e_hi = std::max(out_.e_hi, e_start_ * margin);
    }
    m_neu_ = std::make_unique<negicc::JointCurveModel>(cfg_auto_, cf_, mu_.data(), sigma_.data());
    m_neu_->set_scene_neutral(e_start_, d_.g, d_.b);
    out_.neutral_auto = m_neu_->neutral_stats_on(cfg_auto_, e_start_, d_.g, d_.b);
    out_.neutral_anchors = m_neu_->has_anchors();  // as the fit's own selection: the same frame, E, g and b
    x_ = out_.x_hi_auto;
    q995_ = q995_auto_;
    e_new_ = e_start_;
    return true;
  }

  // Auto's own result, no curves (the fallback of the steps below).
  void fall_back(const char* why) {
    for (int ch = 0; ch < 2; ++ch) {
      out_.fit.curves.a[ch] = out_.fit.curves.k[ch] = 0.0f;
      out_.shape_scale_ch[ch] = 0.0f;
    }
    out_.fit.g = d_.g;
    out_.fit.b = d_.b;
    e_new_ = e_start_;
    x_ = out_.x_hi_auto;
    q995_ = q995_auto_;
    out_.fallback = why;
  }

  // ---- 1. The fit: the joint scene-neutral colour and crossover solver for (g, b, a_G, a_B) at fit_target_L, run
  // at the roll-off x_fit; then 2. the re-meter and the shape check, and the fit again (up to kMaxFitPasses) while
  // the re-metered roll-off differs from the one it ran with ----
  void fit_and_remeter() {
    constexpr int kMaxFitPasses = 3;
    float x_fit = out_.x_hi_auto;
    out_.remeter_passes = 0;
    out_.fit_passes = 0;
    for (int pass = 0; pass < kMaxFitPasses; ++pass) {
      ++out_.fit_passes;
      if (!fit_pass(x_fit)) break;
      if (!remeter_and_check_shape(x_fit)) break;
      if (x_ == x_fit) break;
      x_fit = x_;
    }
    out_.shape_scale = std::min(out_.shape_scale_ch[0], out_.shape_scale_ch[1]);
  }

  // One joint fit at roll-off x_fit; false (Auto's result taken) when it found no feasible point.
  bool fit_pass(float x_fit) {
    out_.x_hi_fit = x_fit;
    out_.fallback = nullptr;
    const float e_lo_fit = std::min(e_start_, out_.e_lo * 1.001f);
    const float e_hi_fit = std::max(e_start_, out_.e_hi / 1.001f);
    const negicc::PipelineConfig cfg = make_pipeline_config(base_, AUTO_KNEE, x_fit, d_.encoding);
    out_.fit = negicc::fit_input_curves_joint(cfg, cf_, field_, e_start_, d_.g, d_.b,
                                              fit_target_L_, table_n_, fit_opts_, e_lo_fit, e_hi_fit);
    if (!out_.fit.ok) {
      // Fewer than 8 cells in range, or no feasible start: Auto's colour (its g and b, no curves).
      negicc::JointCurveModel mdl(cfg, cf_);
      out_.fit.curves = mdl.anchored(negicc::InputCurves{}, e_start_, d_.g, d_.b);
      out_.fit.g = d_.g;
      out_.fit.b = d_.b;
      out_.fit.e = e_start_;
      out_.fit.feasible = true;
      out_.fallback = out_.fit.skipped;  // reported only: the re-meter still runs on Auto's values
      if (d_.verbose) std::cout << "Curves: no fit (" << out_.fit.skipped << "): Auto's g and b, no curves\n";
    }
    const negicc::JointCurveFit& jf = out_.fit;
    if (d_.verbose) {
      const negicc::InputCurves& c = out_.fit.curves;
      std::cout << "Curves: G a " << fixed(c.a[0], 4) << " k " << fixed(c.k[0], 4) << ", B a " << fixed(c.a[1], 4)
                << " k " << fixed(c.k[1], 4) << "; E " << fixed(jf.e, 4) << " g " << fixed(out_.fit.g, 4) << " b "
                << fixed(out_.fit.b, 4) << ", loss " << fixed((float)out_.fit.loss_before, 3) << " -> "
                << fixed((float)out_.fit.loss_after, 3) << " (" << jf.iterations << " steps, " << jf.evaluations
                << " evaluations, " << jf.renders << " renders for E, roll-off " << fixed(x_fit, 3) << ")\n";
    }
    if (!jf.feasible) {
      fall_back("clip");
      return false;
    }
    negicc::CombinedProfile c0;
    c0.build(base_, out_.fit.curves);
    negicc::PipelineConfig c0cfg = cfg;
    c0cfg.profile = c0.data;
    out_.parts_fit = negicc::grid_intent_loss_parts(c0cfg, d_.merged, jf.e, out_.fit.g, out_.fit.b, fit_grid_,
                                                    (int)nf_, mu_.data(), sigma_.data());
    return true;
  }

  // E solved on the real combined tables around e_centre, alternated with the roll-off measured there until the
  // roll-off holds still (at most kMaxPasses).
  void remeter(float e_centre) {
    constexpr int kMaxPasses = 6;
    out_.remeter_converged = false;
    for (int pass = 1; pass <= kMaxPasses; ++pass) {
      ++out_.remeter_passes;
      if (pin_e()) {
        e_new_ = e_centre;  // held: only the roll-off is measured on the combined tables
        clipped_ = false;
      } else {
        e_new_ = negicc::solve_e_for_median_L(make_pipeline_config(base_, AUTO_KNEE, x_, d_.encoding), cf_,
                                              out_.fit.curves, e_centre, out_.e_lo, out_.e_hi, out_.fit.g, out_.fit.b,
                                              fit_target_L_, &clipped_);
      }
      const negicc::InputCurves anchored = negicc::anchor_curves(out_.fit.curves, cf_, e_new_, out_.fit.g, out_.fit.b);
      comb_.build(base_, anchored);
      float q = 0.0f;
      const float x_new = rolloff_at(comb_.data, anchored, e_new_, out_.fit.g, out_.fit.b, &q);
      q995_ = q;
      if (x_new == x_) {
        out_.remeter_converged = true;
        break;
      }
      x_ = x_new;
    }
  }

  // The factors t[ch] that keep each curve's shape at E e; true when both are 1.
  bool shape_scales(const negicc::InputCurves& shape, float e, float t[2]) const {
    const negicc::InputCurves c = negicc::anchor_curves(shape, cf_, e, out_.fit.g, out_.fit.b);
    bool all = true;
    for (int ch = 0; ch < 2; ++ch) {
      t[ch] = shape_scale_of([&](float s) {
        return negicc::curve_shape_ok(s * c.a[ch], s * c.k[ch], c.u_med[ch], c.ref[ch], table_n_[ch],
                                      fit_opts_.max_dev_stops, c.u_hold(ch));
      });
      all = all && t[ch] == 1.0f;
    }
    return all;
  }

  // ---- 2. The re-meter after a fit pass: E on the real combined tables, each channel's curve scaled down where its
  // shape fails at the re-metered anchor (up to four rounds); false (Auto's result taken) when E leaves its bounds or
  // the shape still fails ----
  bool remeter_and_check_shape(float x_fit) {
    x_ = x_fit;
    remeter(out_.fit.e);
    out_.shape_scale_ch[0] = out_.shape_scale_ch[1] = 1.0f;
    bool shape_ok = false;
    for (int round = 0; round < 4 && !clipped_; ++round) {
      float t[2];
      if (shape_scales(out_.fit.curves, e_new_, t)) {
        shape_ok = true;
        break;
      }
      if (round == 3) break;
      for (int ch = 0; ch < 2; ++ch) {
        out_.fit.curves.a[ch] *= t[ch];
        out_.fit.curves.k[ch] *= t[ch];
        out_.shape_scale_ch[ch] *= t[ch];
      }
      remeter(e_new_);
    }
    if (clipped_ || !shape_ok) {
      fall_back(clipped_ ? "clip" : "shape");
      return false;
    }
    return true;
  }

  // ---- 3. The curves anchored at the parameters the export renders with (the re-metered E, the fitted g and b), and
  // the bracket's tables composed with them (the caller composes them into its own profile the same way) ----
  void compose_curves() {
    out_.fit.curves = negicc::anchor_curves(out_.fit.curves, cf_, e_new_, out_.fit.g, out_.fit.b);
    comb_final_.build(base_, out_.fit.curves);
    out_.x_hi = x_;  // measured on this profile at these parameters (step 2), or Auto's on the fallback
    out_.x_hi_q995 = q995_;
    out_.rolloff_measured = d_.encoding == ::ENCODE_SRGB;
  }

  // ---- 4. Record: the export's parameters, lightness, losses and neutral statistics ----
  void record() {
    negicc::PipelineConfig cfg_comb = make_pipeline_config(base_, AUTO_KNEE, out_.x_hi, d_.encoding);
    cfg_comb.profile = comb_final_.data;
    out_.params = {e_new_, out_.fit.g, out_.fit.b, out_.x_hi};
    out_.target_median_L = fit_target_L_;
    out_.median_L = negicc::grid_median_L(cfg_comb, d_.merged, e_new_, out_.fit.g, out_.fit.b, fit_grid_, (int)nf_);
    out_.parts_export = negicc::grid_intent_loss_parts(cfg_comb, d_.merged, e_new_, out_.fit.g, out_.fit.b, fit_grid_,
                                                       (int)nf_, mu_.data(), sigma_.data());
    out_.neutral_export = m_neu_->neutral_stats_on(cfg_comb, e_new_, out_.fit.g, out_.fit.b);
    out_.loss_export = out_.parts_export.total();
    if (d_.verbose) {
      std::cout << "Curves: E re-metered " << fixed(d_.e, 4) << " -> " << fixed(e_new_, 4) << " (grid median L* "
                << fixed(out_.median_L, 2) << ", Auto's " << fixed(target_L_, 2) << "); g "
                << fixed(out_.params.g, 4) << " b " << fixed(out_.params.b, 4)
                << (!out_.fallback ? "" : "; no curves, Auto's result (") << (out_.fallback ? out_.fallback : "")
                << (out_.fallback ? ")" : "") << "\n";
    }
  }

  const WhiteLightFitData& d_;
  negicc::CurveFitOptions fit_opts_;  // the caller's, with the pins applied (run)
  const WhiteLightRolloff& rolloff_;
  WhiteLightFitResult& out_;
  ::ProfileData base_;                // the bracket's own profile (its tables are the caller's)
  std::vector<float> mu_, sigma_, neutral_p_;
  negicc::CurveFrame cf_;
  std::vector<uint16_t> kept_grid_;
  const uint16_t* fit_grid_ = nullptr;
  size_t nf_ = 0;
  float q995_auto_ = 0.0f;
  negicc::PipelineConfig cfg_auto_{};
  float target_L_ = 0.0f, fit_target_L_ = 0.0f;
  int table_n_[2] = {0, 0};
  float e_start_ = 0.0f;
  std::unique_ptr<negicc::JointCurveModel> m_neu_;
  float x_ = 1.0f, q995_ = 0.0f, e_new_ = 0.0f;  // the re-metered roll-off, its q995 and E
  bool clipped_ = false;
  negicc::CombinedProfile comb_;        // the re-meter's combined tables
  negicc::CombinedProfile comb_final_;  // the result's combined tables
  negicc::JointFitField field_;         // the intent field the fit's fifth residual reads
};

// The colour morph on a scene picture (--fit_clut; DESIGN.md 4.4), composed into the bracket's table prof: the
// intent grid's cells of the preview at p1 on prof as it is (the curves composed, the morph not yet), with the shoulder
// p1.shoulder, as the search reads its previews (SearchFrame::patch_lab); s from cells0, the same before the curve fit;
// q (n, or empty) the neutral head's; the field held. All at the precision the sidecar records them. The table is
// composed for the picture the export shows (encoding, with the shoulder p1.shoulder), so that picture is moved as the
// cells were. False (said) when the morph has no cell or the table cannot take it.
bool scene_morph_at(SearchFrame& fr, ParsedFilmProfile& prof, int idx, const std::vector<double>& cells0,
                    const ConversionParams& p1, const std::vector<float>& mu_in, const std::vector<float>& sigma_in,
                    const std::vector<double>& q, int encoding, Clock::time_point t0, ColourMorphResult& out) {
  out = ColourMorphResult{};
  const size_t n = mu_in.size() / 3;
  std::vector<uint8_t> preview;
  fr.render_preview(idx, p1, preview);
  const std::vector<float> lab1 = fr.patch_lab(preview);
  if (n == 0 || sigma_in.size() != n * 3 || cells0.size() != n * 3 || lab1.size() != n * 3 ||
      (!q.empty() && q.size() != n)) {
    std::cerr << "ERROR! The colour morph: the preview's cells do not match the intent field" << std::endl;
    return false;
  }
  auto cells = std::make_shared<ColourMorphCells>();
  cells->n = (int)n;
  cells->s = as_recorded(morph_chroma_scale((int)n, cells0.data(), mu_in.data(), sigma_in.data()), kMorphScaleFormat);
  for (float v : lab1) cells->lab.push_back(as_recorded(v, kMorphLabFormat));
  for (double v : q) cells->q.push_back(as_recorded(v, kMorphQFormat));
  out.mu = mu_in;
  out.sigma = sigma_in;
  for (size_t k = 0; k < n * 3; ++k) {
    out.mu[k] = (float)as_recorded(out.mu[k], kFieldMuFormat);
    out.sigma[k] = (float)as_recorded(out.sigma[k], kFieldSigmaFormat);
  }
  out.x_hi = p1.shoulder;
  out.encoding = encoding;
  if (!ColourMorph().build(*cells, out.mu.data(), out.sigma.data())) {
    out = ColourMorphResult{};
    out.no_cell = true;   // nothing composed: the picture as it is
    return true;
  }
  auto morph = std::make_shared<ColourMorph>();
  if (!compose_colour_morph(*cells, out.mu.data(), out.sigma.data(), out.x_hi, out.encoding, prof, *morph)) return false;
  out.cells = cells;
  out.morph = morph;
  out.ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  return true;
}

// neg_process's white-light fit (run_white_light_fit) on the frame the search ran on: the search's intent field
// (predicted again where the search moved its result afterwards), the fit on that data (WhiteLightFitCore), the
// bracket's tables composed with the curves in place, and the tone stage's plan.
class WhiteLightFit {
 public:
  WhiteLightFit(ProfileBundle& bundle, DinoV3Engine& engine, const negicc::RgbView& frame, double scan_shutter_s,
                double scan_iso, const ParamSearchOptions& opts, const ParamSearchResult& res,
                const negicc::CurveFitOptions& fit_opts, int encoding, const ToneHead* tone_head,
                WhiteLightFitResult& out, ColourMorphResult* morph)
      : bundle_(bundle), frame_(frame), scan_shutter_s_(scan_shutter_s), scan_iso_(scan_iso), opts_(opts), res_(res),
        fit_opts_(fit_opts), encoding_(encoding), tone_head_(tone_head), out_(out), morph_(morph),
        fr_(bundle, engine, opts.verbose, opts.max_steps, scratch_) {}

  bool run() {
    // White light only (see the --fit_curves gate in pipeline.cc): a TriLED bundle's curves are the measured ones.
    if (bundle_.has_crosstalk) {
      std::cerr << "ERROR! Fitted input curves are for white-light bundles: a TriLED bundle converts through its "
                   "measured curves" << std::endl;
      return false;
    }
    const int idx = res_.target_idx;
    if (idx < 0 || idx >= (int)bundle_.targets.size()) {
      std::cerr << "ERROR! Fitted input curves need the bracket of a finished search" << std::endl;
      return false;
    }
    const Clock::time_point t_fit0 = Clock::now();
    fr_.set_renderer(opts_.renderer);
    fr_.set_shoulder(1.0f, true);
    fr_.set_frame(frame_, opts_.crop_ratio);
    const FrameStats& stats = fr_.stats();
    const FrameScale scale = frame_scale(bundle_, (float)scan_shutter_s_, (float)scan_iso_, opts_);
    fr_.set_frame_matrix(scale.frame_matrix, scale.e_norm);
    const size_t n = stats.grid.size() / 3;
    if (res_.intent_grid_w != stats.grid_w || res_.intent_grid_h != stats.grid_h ||
        res_.intent_mu.size() != n * 3 || res_.intent_sigma.size() != n * 3 || n == 0) {
      std::cerr << "ERROR! The search's intent field does not match the frame's grid" << std::endl;
      return false;
    }
    out_.params_before = res_.params;

    // The fit's data. The search's matrix and E: white-light bundles search on M_frame with E in this frame's units.
    WhiteLightFitData d;
    ParsedFilmProfile& prof = bundle_.targets[idx].film_prof;
    d.prof = &prof.data;
    d.merged = fr_.input_matrix();
    d.grid = stats.grid.data();
    d.n = (int)n;
    d.grid_w = stats.grid_w;
    d.has_film_base = opts_.film_base_rgb_d || opts_.film_base_rgb;
    for (int c = 0; c < 3 && d.has_film_base; ++c) {
      d.film_base[c] = opts_.film_base_rgb_d ? (float)opts_.film_base_rgb_d[c] : opts_.film_base_rgb[c];
    }
    d.fallback_crop = opts_.fallback_crop;
    d.film_base_is_rebate = opts_.film_base_is_rebate;
    d.e = res_.params.e;
    d.g = res_.params.g;
    d.b = res_.params.b;
    d.e_range_lo = res_.e_range_lo;
    d.e_range_hi = res_.e_range_hi;
    d.pin_mask = opts_.pin_mask;
    d.verbose = opts_.verbose;
    d.encoding = encoding_;
    // The intent field the fit scores against: the search's, predicted from the preview at intent_params. The
    // highlight pullback (and the clip fallback) move E, or the bracket's parameters, after that preview, so there the
    // field is predicted again from a preview at the search's final parameters on the bracket's own profile, so the
    // fit does not run at one E against a field predicted at another. One DINOv3 inference, only then. Its L* is held
    // to the frame's lightness target (the search's field's L*), as the fixed point holds it, so the fit's L* losses
    // are measured against one reference whether or not the field was predicted again; a* and b* keep the new
    // prediction.
    d.mu = res_.intent_mu;
    d.sigma = res_.intent_sigma;
    d.neutral_p = res_.intent_neutral_p;                  // the neutral head's p of the same preview, if it ran
    std::vector<float> tone_features = res_.intent_tone_features;  // the tone heads' input from it, if given
    {
      const ConversionParams& ip = res_.intent_params;  // the search's own units, which are this frame's on white light
      auto moved = [](float a, float b) { return std::fabs(a - b) > 1e-6f * std::max(1.0f, std::fabs(b)); };
      if (moved(ip.e, res_.params.e) || moved(ip.g, res_.params.g) || moved(ip.b, res_.params.b) ||
          moved(ip.shoulder, res_.params.shoulder)) {
        std::vector<uint8_t> preview;
        fr_.render_preview(idx, res_.params, preview);
        if (!fr_.predict(preview, d.mu, d.sigma)) return false;
        for (size_t i = 0; i < n; ++i) {
          d.mu[i * 3] = res_.intent_mu[i * 3];
          d.sigma[i * 3] = res_.intent_sigma[i * 3];
        }
        d.neutral_p = fr_.last_neutral_p();
        tone_features = fr_.last_tone_features();
        out_.intent_repredicted = true;
        out_.guard_p_source = "refit";
      }
    }
    // The export's roll-off, as neg_process measures every conversion's.
    const WhiteLightRolloff rolloff = [&](const negicc::ProfileData& p, const negicc::InputCurves&, float e, float g,
                                          float b, float* q995) {
      return measure_rolloff_x_hi(bundle_, p, frame_, scan_shutter_s_, scan_iso_, e, g, b, opts_.crop_ratio, q995,
                                  opts_.film_base_rgb_d, opts_.renderer);
    };
    if (!fit_white_light_curves(d, fit_opts_, rolloff, out_)) return false;
    // The colour morph's cells before the fit (its s), and q: the neutral head's p^2 on the cells the fit weighs (those
    // it takes on a fallback crop, 2 < L* < 92 in its render of the grid at the search's result), where the fit made
    // curves.
    const Clock::time_point t_morph0 = Clock::now();
    std::vector<double> cells0, q;
    if (morph_) {
      std::vector<uint8_t> preview;
      fr_.render_preview(idx, res_.params, preview);
      const std::vector<float> c0 = fr_.patch_lab(preview);
      cells0.assign(c0.begin(), c0.end());
      if (out_.fit.curves.active() && d.neutral_p.size() == n) {
        const std::vector<float> lab0 = fr_.optimiser_lab(idx, res_.params);
        std::vector<size_t> kept;
        if (d.fallback_crop) {
          float base[3];
          for (int c = 0; c < 3; ++c) base[c] = d.has_film_base ? d.film_base[c] : 0.0f;
          for (size_t i = 0; i < n && !d.has_film_base; ++i)
            for (int c = 0; c < 3; ++c) base[c] = std::max(base[c], (float)d.grid[i * 3 + c]);
          kept = fallback_picture_cells(d.grid, n, base, d.film_base_is_rebate);
        }
        if (kept.empty())
          for (size_t i = 0; i < n; ++i) kept.push_back(i);
        q.assign(n, 0.0);
        for (size_t i : kept) {
          const double p = std::clamp((double)d.neutral_p[i], 0.0, 1.0);
          if (lab0.size() == n * 3 && lab0[3 * i] > 2.0f && lab0[3 * i] < 92.0f) q[i] = p * p;
        }
      }
    }
    // The bracket's tables composed with the curves in place (apply_input_curves): every later use of the bracket
    // renders through them.
    // A pass that throws after this (the tone plan's render) leaves the bracket's own tables restored.
    const std::vector<float> own_g = prof.in_trc[1], own_b = prof.in_trc[2];
    const std::vector<float> own_clut = prof.clut;
    apply_input_curves(prof, out_.fit.curves);
    // The colour morph on the picture the curves make, composed into the bracket's table before the tone stage is
    // planned, so the stage's decision is made on the picture it finishes.
    if (morph_ && !scene_morph_at(fr_, prof, idx, cells0, out_.params, d.mu, d.sigma, q, encoding_, t_morph0, *morph_)) {
      prof.in_trc[1] = own_g;
      prof.in_trc[2] = own_b;
      prof.clut = own_clut;
      prof.rebind_pointers();
      return false;
    }
    // The tone stage's plan: the heads read the image the stage will be applied to, the final state's preview, at one
    // inference (the search's intent preview has the pre-fit colour, and is the fallback when that inference fails).
    out_.tone.features = "search";
    try {
      plan_tone_on_render(fr_, prof.data, out_.params, tone_head_, encoding_, tone_features, out_.tone);
    } catch (...) {
      prof.in_trc[1] = own_g;
      prof.in_trc[2] = own_b;
      prof.clut = own_clut;
      prof.rebind_pointers();
      throw;
    }
    out_.time_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_fit0).count();
    return true;
  }

 private:
  ProfileBundle& bundle_;
  const negicc::RgbView& frame_;
  const double scan_shutter_s_, scan_iso_;
  const ParamSearchOptions& opts_;
  const ParamSearchResult& res_;
  const negicc::CurveFitOptions fit_opts_;
  const int encoding_;
  const ToneHead* tone_head_;
  WhiteLightFitResult& out_;
  ColourMorphResult* morph_;   // the colour morph's (null: it does not run)
  ParamSearchResult scratch_;  // the inferences and timings of the frame below; not reported
  SearchFrame fr_;
};

}  // namespace

bool fit_white_light_curves(const WhiteLightFitData& data, const negicc::CurveFitOptions& fit_opts,
                            const WhiteLightRolloff& rolloff, WhiteLightFitResult& out) {
  return WhiteLightFitCore(data, fit_opts, rolloff, out).run();
}

bool run_white_light_fit(ProfileBundle& bundle, DinoV3Engine& engine, const negicc::RgbView& frame,
                         double scan_shutter_s, double scan_iso, const ParamSearchOptions& opts,
                         const ParamSearchResult& res, const negicc::CurveFitOptions& fit_opts,
                         int encoding, const ToneHead* tone_head,
                         WhiteLightFitResult& out, ColourMorphResult* morph) {
  const AuditScope audit_scope;  // PassAudit (neg_process --check_renderer)
  return WhiteLightFit(bundle, engine, frame, scan_shutter_s, scan_iso, opts, res, fit_opts, encoding, tone_head, out,
                       morph)
      .run();
}

bool run_scene_morph(ProfileBundle& bundle, DinoV3Engine& engine, const negicc::RgbView& frame, double scan_shutter_s,
                     double scan_iso, const ParamSearchOptions& opts, const ParamSearchResult& res, int encoding,
                     float x_hi, ColourMorphResult& out) {
  const AuditScope audit_scope;  // PassAudit (neg_process --check_renderer)
  const Clock::time_point t0 = Clock::now();
  const int idx = res.target_idx;
  if (idx < 0 || idx >= (int)bundle.targets.size()) {
    std::cerr << "ERROR! The colour morph needs the bracket of a finished search" << std::endl;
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
  std::vector<uint8_t> preview;
  fr.render_preview(idx, p, preview);
  const std::vector<float> c0 = fr.patch_lab(preview);
  const std::vector<double> cells0(c0.begin(), c0.end());
  return scene_morph_at(fr, bundle.targets[idx].film_prof, idx, cells0, p, res.intent_mu, res.intent_sigma, {},
                        encoding, t0, out);
}
// ---- The print's own curve fit (white light) -----------------------------------------------------------------------
//
// The joint fit (joint_fit_on) on the print: each candidate's cells rendered through the print's own tables at its A,
// g and b with the G and B curves on the print's light signal (PrintSceneCurve, k = (1, g, b)), the matrix at E = 1
// and no roll-off, as the conversion renders the print. The curves are the scene fit's form anchored at E 1 and the
// candidate's g and b (JointCurveModel::anchored), so they do not move with A. The model's e is 10^A: E's place in the
// solver, larger rendering darker as a larger A does.

namespace {

class PrintCellModel : public JointCurveModel {
 public:
  PrintCellModel(const PipelineConfig& cfg, const CurveFrame& f, const PrintContinuum& pc)
      : JointCurveModel(cfg, f), pc_(pc), prof_(cfg.profile), x_(3 * (size_t)f.n) {
    // The cells' table inputs: the matrix at E = 1 and the knee (the gains are in the print's curves, after it).
    for (int i = 0; i < f.n; ++i)
      for (int c = 0; c < 3; ++c) x_[3 * (size_t)i + c] = knee_compress(rows_[3 * i + c], f.knee);
    // The profile after its input curves, which cell_lab computes at the cell's own input (PrintContinuum::value_at).
    for (int c = 0; c < 3; ++c) {
      prof_.in_trc[c] = nullptr;
      prof_.in_trc_size[c] = 0;
    }
  }

  InputCurves anchored(const InputCurves& shape, float, float g, float b) override {
    return JointCurveModel::anchored(shape, 1.0f, g, b);
  }

  Lab cell_lab(int i, float e, float g, float b, const InputCurves& c) const override {
    const double a = std::log10((double)e);
    double t[3] = {0.0, 0.0, 0.0};
    if (!pc_.a_mid.empty()) pc_.tilt_at(a, t);
    PrintSceneCurve curve;
    curve.curves = c;
    curve.k[1] = g;
    curve.k[2] = b;
    const double gains[3] = {1.0, g, b};
    double v[3];
    for (int ch = 0; ch < 3; ++ch) v[ch] = pc_.value_at(a, t, gains[ch], ch, x_[3 * (size_t)i + ch], &curve);
    const Rgb pcs = apply_profile(prof_, Rgb{(float)v[0], (float)v[1], (float)v[2]});
    return linear_srgb_to_lab(to_display(cfg_, pcs_to_linear_srgb_pre_shoulder(pcs)));
  }

 private:
  const PrintContinuum& pc_;
  ProfileData prof_;
  std::vector<float> x_;
};

// The grid's median L* (nearest rank) through the print's real tables at A, the gains (1, g, b) and its curves
// (pc.scene), the matrix at E = 1: what the conversion renders.
float print_grid_median_L(const PrintContinuum& pc, const ::ProfileData& prof, const CurveFrame& f, double a,
                          float g, float b) {
  std::vector<float> trc[3];
  const double gains[3] = {1.0, g, b};
  pc.trc_at(a, gains, trc);
  ::ProfileData p = prof;
  for (int c = 0; c < 3; ++c) {
    p.in_trc[c] = trc[c].data();
    p.in_trc_size[c] = (int)trc[c].size();
  }
  return grid_median_L(make_pipeline_config(p, AUTO_KNEE, 1.0f), f.merged, 1.0f, 1.0f, 1.0f, f.grid, f.n);
}

}  // namespace

bool fit_print_curves(const PrintCurveFitData& d, const negicc::CurveFitOptions& o, WhiteLightFitResult& out,
                      PrintSceneCurve& curve, double& a, float& g, float& b) {
  const Clock::time_point t0 = Clock::now();
  out = WhiteLightFitResult{};
  curve = PrintSceneCurve{};
  const size_t n = (size_t)std::max(d.n, 0);
  if (!d.continuum || !d.prof || !d.merged || !d.grid || n == 0 || d.grid_w < 1 || n % (size_t)d.grid_w != 0 ||
      d.mu.size() != n * 3 || d.sigma.size() != n * 3 || !(d.a_hi > d.a_lo)) {
    std::cerr << "ERROR! The print's curve fit: its field does not match the frame's grid" << std::endl;
    return false;
  }
  out.options = o;
  out.encoding = d.encoding;
  const double a0 = a;
  const float g0 = g, b0 = b;
  out.params_before = {1.0f, g0, b0, 1.0f};

  // The cells, as the scene's fit takes them (WhiteLightFitCore::prepare): on a fallback crop those that are not
  // picture are left out, with their field and p.
  CurveFrame cf;
  cf.merged = d.merged;
  cf.knee = AUTO_KNEE;
  if (d.has_film_base) {
    for (int c = 0; c < 3; ++c) cf.film_base[c] = d.film_base[c];
  } else {
    for (size_t i = 0; i < n; ++i)
      for (int c = 0; c < 3; ++c) cf.film_base[c] = std::max(cf.film_base[c], (float)d.grid[i * 3 + c]);
  }
  std::vector<size_t> kept;
  if (d.fallback_crop) kept = fallback_picture_cells(d.grid, n, cf.film_base, d.film_base_is_rebate);
  const size_t nf = kept.empty() ? n : kept.size();
  std::vector<uint16_t> kept_grid;
  std::vector<float> mu, sigma, p;
  JointFitField field;
  for (size_t k = 0; k < nf; ++k) {
    const size_t i = kept.empty() ? k : kept[k];
    if (!kept.empty()) kept_grid.insert(kept_grid.end(), d.grid + i * 3, d.grid + i * 3 + 3);
    mu.insert(mu.end(), d.mu.begin() + i * 3, d.mu.begin() + i * 3 + 3);
    sigma.insert(sigma.end(), d.sigma.begin() + i * 3, d.sigma.begin() + i * 3 + 3);
    if (d.neutral_p.size() == n) p.push_back(d.neutral_p[i]);
    field.bx.push_back((int)(i % d.grid_w) / 4);
    field.by.push_back((int)(i / d.grid_w) / 4);
  }
  field.nbx = (d.grid_w + 3) / 4;
  field.mu = mu.data();
  field.sigma = sigma.data();
  cf.grid = kept.empty() ? d.grid : kept_grid.data();
  cf.n = (int)nf;
  cf.neutral_p = p.size() == nf ? p.data() : nullptr;
  out.cells_total = (int)n;
  out.cells_excluded = (int)(n - nf);

  const PipelineConfig cfg = make_pipeline_config(*d.prof, AUTO_KNEE, 1.0f);
  PrintCellModel model(cfg, cf, *d.continuum);
  const InputCurves none{};
  const float e0 = (float)std::pow(10.0, a0);
  const float target_L = model.median_L(e0, g0, b0, none);
  out.parts_auto = model.loss_parts_model(e0, g0, b0, none, mu.data(), sigma.data());
  model.set_scene_neutral(e0, g0, b0);
  out.neutral_auto = model.neutral_stats_model(e0, g0, b0, none);
  out.neutral_anchors = model.has_anchors();
  out.e_lo = out.e_hi = 1.0f;   // E is held at 1; A moves in [a_lo, a_hi]
  const int table_n[2] = {kPrintIccPoints, kPrintIccPoints};

  // 1. The fit, each candidate at the A that keeps target_L.
  out.fit_passes = 1;
  out.fit = joint_fit_on(model, cf, field, e0, g0, b0, target_L, table_n, o, (float)std::pow(10.0, d.a_lo),
                         (float)std::pow(10.0, d.a_hi));
  const char* why = nullptr;
  // A fit whose solver stops without settling is kept, as the scene's fit keeps it: out.fit.converged records it.
  if (!out.fit.ok) why = out.fit.skipped;
  const float gf = out.fit.ok ? out.fit.g : g0, bf = out.fit.ok ? out.fit.b : b0;
  const double a_fit = out.fit.ok ? std::log10((double)out.fit.e) : a0;
  const InputCurves fitted = out.fit.ok ? model.anchored(out.fit.curves, 1.0f, gf, bf) : none;
  if (!why) {
    for (int ch = 0; ch < 2; ++ch)
      if (!curve_shape_ok(fitted.a[ch], fitted.k[ch], fitted.u_med[ch], fitted.ref[ch], table_n[ch], o.max_dev_stops,
                          fitted.u_hold(ch)))
        why = "shape";
  }
  if (out.fit.ok) out.parts_fit = model.loss_parts_model(out.fit.e, gf, bf, fitted, mu.data(), sigma.data());

  // 2. A re-metered on the print's real tables with the curves: the grid's median L* back at the step kept's, on the
  // same tables (bisection in A over its range; L* falls as A rises).
  PrintContinuum pc = *d.continuum;
  pc.scene = PrintSceneCurve{};
  const float target_real = print_grid_median_L(pc, *d.prof, cf, a0, g0, b0);
  double a_new = a0;
  out.remeter_passes = 1;
  out.remeter_converged = false;
  if (!why) {
    pc.scene.curves = fitted;
    pc.scene.k[1] = gf;
    pc.scene.k[2] = bf;
    double lo = d.a_lo, hi = d.a_hi;
    const float L_lo = print_grid_median_L(pc, *d.prof, cf, lo, gf, bf);
    const float L_hi = print_grid_median_L(pc, *d.prof, cf, hi, gf, bf);
    if (L_lo < target_real || L_hi > target_real) {
      why = "clip";
    } else {
      for (int it = 0; it < 48 && hi - lo > 1e-9; ++it) {
        const double mid = 0.5 * (lo + hi);
        if (print_grid_median_L(pc, *d.prof, cf, mid, gf, bf) > target_real) lo = mid;
        else hi = mid;
      }
      a_new = 0.5 * (lo + hi);
      out.remeter_converged = true;
    }
  }

  // 3. The result, or the step kept on a fallback.
  out.target_median_L = target_real;
  out.fallback = why;
  if (why) {
    out.fit.curves = none;
    out.shape_scale_ch[0] = out.shape_scale_ch[1] = out.shape_scale = 0.0f;
    out.params = out.params_before;
    out.median_L = target_real;
    out.parts_export = out.parts_auto;
    out.neutral_export = out.neutral_auto;
  } else {
    out.fit.curves = fitted;
    a = a_new;
    g = gf;
    b = bf;
    curve = pc.scene;
    out.params = {1.0f, g, b, 1.0f};
    out.median_L = print_grid_median_L(pc, *d.prof, cf, a, g, b);
    const float e_new = (float)std::pow(10.0, a);
    out.parts_export = model.loss_parts_model(e_new, g, b, fitted, mu.data(), sigma.data());
    out.neutral_export = model.neutral_stats_model(e_new, g, b, fitted);
  }
  out.fit.e = 1.0f;   // the record's E: the print's
  out.loss_export = out.parts_export.total();
  if (d.verbose) {
    std::cout << "Print curves: G a "
              << fixed(out.fit.curves.a[0], 4) << ", B a " << fixed(out.fit.curves.a[1], 4) << "; g " << fixed(gf, 4)
              << " b " << fixed(bf, 4) << ", loss " << fixed((float)out.fit.loss_before, 3) << " -> "
              << fixed((float)out.fit.loss_after, 3) << " (" << out.fit.iterations << " steps, " << out.fit.evaluations
              << " evaluations, " << (out.fit.converged ? "converged" : "not converged") << "); A " << fixed(a0, 4)
              << " -> " << fixed(a_fit, 4) << " (fit) -> " << fixed(a_new, 4) << " (re-metered; grid median L* "
              << fixed(out.median_L, 2) << ", the search's " << fixed(target_real, 2) << ")"
              << (why ? "; fallback (" : "") << (why ? why : "") << (why ? "): the search's print" : "") << "\n";
  }
  out.time_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  return true;
}

bool plan_auto_tone_stage(ProfileBundle& bundle, DinoV3Engine& engine, const negicc::RgbView& frame,
                          double scan_shutter_s, double scan_iso, const ParamSearchOptions& opts,
                          const ParamSearchResult& res, int encoding, const ToneHead& tone_head, ToneStagePlan& out) {
  const AuditScope audit_scope;  // PassAudit (neg_process --check_renderer)
  const int idx = res.target_idx;
  if (idx < 0 || idx >= (int)bundle.targets.size()) {
    std::cerr << "ERROR! The tone stage needs the bracket of a finished search" << std::endl;
    return false;
  }
  out = ToneStagePlan{};
  ParamSearchResult scratch;  // the inference and timings of the frame below; not reported
  SearchFrame fr(bundle, engine, opts.verbose, opts.max_steps, scratch);
  fr.set_renderer(opts.renderer);
  fr.set_shoulder(1.0f, true);
  {
    // The frame statistics: the search's own (ParamSearchResult::frame_stats), when it computed them from this same
    // view, crop ratio and network size; computed here otherwise.
    const bool same = res.frame_stats && res.frame_stats_view.same_view(frame) &&
                      res.frame_stats_crop_ratio == opts.crop_ratio && res.frame_stats_max_size == engine.max_size() &&
                      res.frame_stats_patch == engine.patch_size();
    if (same) {
      fr.set_frame(frame, compute_inner_crop(frame.width, frame.height, opts.crop_ratio),
                   *std::static_pointer_cast<const FrameStats>(res.frame_stats));
    } else {
      fr.set_frame(frame, opts.crop_ratio);
    }
  }
  const FrameScale scale = frame_scale(bundle, (float)scan_shutter_s, (float)scan_iso, opts);
  fr.set_frame_matrix(scale.frame_matrix, scale.e_norm);
  const ::ProfileData& pd = bundle.targets[idx].film_prof.data;
  // The export's roll-off at the search's result, as the conversion measures it (only the sRGB encoding applies one).
  ConversionParams p = res.params;
  float q995 = 0.0f;
  p.shoulder = encoding == ::ENCODE_SRGB
                   ? measure_rolloff_x_hi(bundle, pd, frame, scan_shutter_s, scan_iso, p.e, p.g, p.b, opts.crop_ratio,
                                          &q995, opts.film_base_rgb_d, opts.renderer)
                   : 1.0f;
  // The preview renders in the search's units: a TriLED search runs on M_frame / e_norm with E in the reference's
  // units, while res.params.e is in this frame's (white light searches in the frame's units).
  if (bundle.has_crosstalk) p.e = frame_scaled(p.e * fr.e_norm(), "E in the reference's units");
  std::vector<float> features = res.intent_tone_features;
  plan_tone_on_render(fr, pd, p, &tone_head, encoding, features, out);
  return true;
}

// ---- The colour morph (--fit_clut; white_light_fit.h, DESIGN.md 4.4) ------------------------------------------------

namespace {

// linear_srgb_to_lab's matrix and white in double, and its inverse (the morph moves a colour in that Lab and back).
constexpr double kMorphRgbToXyz[9] = {0.412453, 0.357580, 0.180423, 0.212671, 0.715160, 0.072169,
                                      0.019334, 0.119193, 0.950227};
constexpr double kMorphXn = 0.950456, kMorphZn = 1.088754;

struct MorphMatrices {
  double xyz_to_rgb[9];   // the inverse of kMorphRgbToXyz
  double pcs_to_rgb[9];   // the inverse of linear_srgb_to_pcs, in double
  MorphMatrices() {
    invert3(kMorphRgbToXyz, xyz_to_rgb);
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
const MorphMatrices& morph_matrices() {
  static const MorphMatrices m;
  return m;
}

double morph_f(double t) { return t > kLabEpsilon ? std::cbrt(t) : (kLabKappa * t + 16.0) / 116.0; }
double morph_finv(double f) {
  const double f3 = f * f * f;
  return f3 > kLabEpsilon ? f3 : (116.0 * f - 16.0) / kLabKappa;
}

void morph_rgb_to_lab(const double rgb[3], double lab[3]) {
  const double* m = kMorphRgbToXyz;
  const double X = (m[0] * rgb[0] + m[1] * rgb[1] + m[2] * rgb[2]) / kMorphXn;
  const double Y = m[3] * rgb[0] + m[4] * rgb[1] + m[5] * rgb[2];
  const double Z = (m[6] * rgb[0] + m[7] * rgb[1] + m[8] * rgb[2]) / kMorphZn;
  const double fx = morph_f(X), fy = morph_f(Y), fz = morph_f(Z);
  lab[0] = Y > kLabEpsilon ? 116.0 * fy - 16.0 : kLabKappa * Y;
  lab[1] = 500.0 * (fx - fy);
  lab[2] = 200.0 * (fy - fz);
}

void morph_lab_to_rgb(const double lab[3], double rgb[3]) {
  const double fy = (lab[0] + 16.0) / 116.0, fx = fy + lab[1] / 500.0, fz = fy - lab[2] / 200.0;
  const double xyz[3] = {kMorphXn * morph_finv(fx), morph_finv(fy), kMorphZn * morph_finv(fz)};
  const double* m = morph_matrices().xyz_to_rgb;
  for (int r = 0; r < 3; ++r) rgb[r] = m[r * 3] * xyz[0] + m[r * 3 + 1] * xyz[1] + m[r * 3 + 2] * xyz[2];
}

// The local-linear Gaussian kernel regression over L* of v (two channels, weights w) at Lq: the curve, and the kernel's
// sum E. Where the cells give no slope (all at one L*), the kernel mean.
void morph_local_linear(const std::vector<double>& L, const std::vector<double>& w0, const std::vector<double>& w1,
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

// The cells the morph and its scale read: a finite render, field and a positive, finite sigma in a* and b*.
bool morph_cell_ok(const double* lab, const float* mu, const float* sigma) {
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

double morph_chroma_scale(int n, const double* lab, const float* mu, const float* sigma) {
  std::vector<double> L, wa, wb, ra, rb, ma, mb;
  for (int i = 0; i < n; ++i) {
    if (!morph_cell_ok(lab + 3 * i, mu + 3 * i, sigma + 3 * i)) continue;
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
    morph_local_linear(L, wa, wb, ma, mb, kMorphScaleWidthL, L[i], sm, nullptr);
    morph_local_linear(L, wa, wb, ra, rb, kMorphScaleWidthL, L[i], sr, nullptr);
    const double u[2] = {ma[i] - sm[0], mb[i] - sm[1]}, v[2] = {ra[i] - sr[0], rb[i] - sr[1]};
    num += wa[i] * u[0] * v[0] + wb[i] * u[1] * v[1];
    den += wa[i] * v[0] * v[0] + wb[i] * v[1] * v[1];
  }
  return den > 0.0 ? num / std::max(den, 1e-300) : 1.0;
}

bool ColourMorph::build(const ColourMorphCells& c, const float* mu, const float* sigma) {
  *this = ColourMorph();
  std::vector<double> q, ma, mb;
  for (int i = 0; i < c.n; ++i) {
    if (!morph_cell_ok(&c.lab[3 * (size_t)i], mu + 3 * i, sigma + 3 * i)) continue;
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
    *this = ColourMorph();
    return false;
  }
  rbar[0] = swr[0] / sw[0];
  rbar[1] = swr[1] / sw[1];
  s_used = std::clamp(std::isfinite(c.s) ? c.s : 1.0, 0.0, 1.0);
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
  return true;
}

void ColourMorph::tone(double L, double out[2]) const {
  double E = 0.0;
  morph_local_linear(L_, wa_, wb_, ta_, tb_, kMorphWidthL, L, out, &E);
  const double k = E / (E + kMorphPrior);
  out[0] *= k;
  out[1] *= k;
}

void ColourMorph::delta(double L, double a, double b, double d[2]) const {
  d[0] = d[1] = 0.0;
  if (!active()) return;
  tone(L, d);
  const double kl = -0.5 / (kMorphWidthL * kMorphWidthL), kab = -0.5 / (kMorphWidthAb * kMorphWidthAb);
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
  const double k = E / (E + kMorphPrior);
  d[0] += k * num[0] / std::max(den[0], 1e-300);
  d[1] += k * num[1] / std::max(den[1], 1e-300);
}

namespace {

bool morph_shoulder_on(const PipelineConfig* cfg) {
  return cfg && cfg->encoding == ENCODE_SRGB && cfg->shoulder_x_hi > kShoulderOff;
}

// The value a channel shows: held at 0, through the shoulder (apply_shoulder_channel), held to [0, 1].
double morph_show(const PipelineConfig* cfg, double x) {
  x = std::max(x, 0.0);
  if (morph_shoulder_on(cfg)) x = apply_shoulder_channel(*cfg, (float)x);
  return std::clamp(x, 0.0, 1.0);
}

// The value that shows y: the shoulder's inverse (the identity at and below its knee); NaN where no value shows it
// (below 0, or at or above the shoulder's ceiling, or 1 without it).
double morph_unshow(const PipelineConfig* cfg, double y) {
  if (!(y >= 0.0)) return NAN;
  if (!morph_shoulder_on(cfg)) return y < 1.0 ? y : NAN;
  const PipelineConfig& c = *cfg;
  if (y <= c.shoulder_x_k) return y;
  if (y >= c.shoulder_y_c) return NAN;
  const double up = ((double)c.shoulder_c - srgb_encode(y)) / ((double)c.shoulder_c - c.shoulder_s_k);
  const double u = std::pow(std::max(up, 0.0), 1.0 / c.shoulder_n);
  return std::exp2(c.shoulder_t_k + (1.0 - u) * ((double)c.shoulder_t_hi - c.shoulder_t_k));
}

}  // namespace

void ColourMorph::apply_linear_srgb(const double in[3], double out[3], const PipelineConfig* cfg) const {
  for (int c = 0; c < 3; ++c) out[c] = in[c];
  const double shown[3] = {morph_show(cfg, in[0]), morph_show(cfg, in[1]), morph_show(cfg, in[2])};
  double lab[3], d[2];
  morph_rgb_to_lab(shown, lab);
  delta(lab[0], lab[1], lab[2], d);
  if (d[0] == 0.0 && d[1] == 0.0) return;
  const double moved[3] = {lab[0], lab[1] + d[0], lab[2] + d[1]};
  double e0[3], e1[3];
  morph_lab_to_rgb(lab, e0);
  morph_lab_to_rgb(moved, e1);
  for (int c = 0; c < 3; ++c) {
    const double D = e1[c] - e0[c], x = morph_unshow(cfg, shown[c] + D);
    out[c] = std::isfinite(x) ? x : in[c] + D;
  }
}

bool compose_colour_morph(const ColourMorphCells& cells, const float* mu, const float* sigma, float x_hi, int encoding,
                          ParsedFilmProfile& prof, ColourMorph& m) {
  if (!m.build(cells, mu, sigma)) {
    std::cerr << "ERROR! The colour morph has no cell to fit (--fit_clut off converts without it)" << std::endl;
    return false;
  }
  const PipelineConfig shown = make_pipeline_config(prof.data, AUTO_KNEE, x_hi, encoding);
  if (!morph_profile_table(m, prof.data, prof.clut, &shown)) {
    std::cerr << "ERROR! The colour morph: the profile has no table it can be composed into" << std::endl;
    return false;
  }
  prof.rebind_pointers();
  return true;
}

bool morph_profile_table(const ColourMorph& m, const negicc::ProfileData& p, std::vector<float>& clut,
                         const PipelineConfig* shown) {
  const size_t nodes = (size_t)std::max(p.clut_dim[0], 0) * std::max(p.clut_dim[1], 0) * std::max(p.clut_dim[2], 0);
  if (nodes == 0 || clut.size() != nodes * 3) return false;
  for (int c = 0; c < 3; ++c) {
    const int n = p.out_trc_size[c];
    for (int i = 0; p.out_trc[c] && n > 1 && i < n; ++i)
      if (std::fabs(p.out_trc[c][i] - (float)i / (float)(n - 1)) > 1e-6f) return false;
  }
  if (!m.active()) return true;
  const double* to_rgb = morph_matrices().pcs_to_rgb;
  // The nodes, shared among the program's threads (OMP_NUM_THREADS; no count of their own); each node is computed
  // alone and written to its own place, so the table is the same at any thread count.
  #pragma omp parallel for schedule(dynamic, 64)
  for (long long k = 0; k < (long long)nodes; ++k) {
    float* v = &clut[(size_t)k * 3];
    const double pcs[3] = {(double)v[0] * kPcsScale, (double)v[1] * kPcsScale, (double)v[2] * kPcsScale};
    double rgb[3], moved[3], out[3];
    for (int r = 0; r < 3; ++r) rgb[r] = to_rgb[r * 3] * pcs[0] + to_rgb[r * 3 + 1] * pcs[1] + to_rgb[r * 3 + 2] * pcs[2];
    m.apply_linear_srgb(rgb, moved, shown);
    if (moved[0] == rgb[0] && moved[1] == rgb[1] && moved[2] == rgb[2]) continue;
    const double d[3] = {moved[0] - rgb[0], moved[1] - rgb[1], moved[2] - rgb[2]};
    linear_srgb_to_pcs(d, out);   // linear: the node's PCS moved by the PCS of the change
    for (int c = 0; c < 3; ++c) v[c] = (float)std::clamp((pcs[c] + out[c]) / kPcsScale, 0.0, 1.0);
  }
  return true;
}

}  // namespace negicc
