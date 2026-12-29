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

// What the searches share: the Auto solver on the intent field, the search's options, the roll-off measurement,
// the knobs, and the parts of search_common.cc the scene's search, the curve fit and the print's search take
// from it (negicc.h includes it).

#ifndef NEGICC_SEARCH_COMMON_H
#define NEGICC_SEARCH_COMMON_H

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include "convert/color_chain.h"
#include "search/dinov3_engine.h"
#include "convert/preview_renderer.h"
#include "profiles/profile_bundle.h"
#include "preprocess/rgb_view.h"

namespace negicc {

// ====================================================================================================================
// Auto solver
// Takes the frame (an RgbView in camera RGB), its profile and matrix, and the engine; gives the (E, g, b) the intent
// field asks for, with the search's log (DinoSolveResult).
// ====================================================================================================================

// Flags for pin_mask (manual argument overrides)
constexpr unsigned PIN_E = 1 << 0;
constexpr unsigned PIN_G = 1 << 1;
constexpr unsigned PIN_B = 1 << 2;

struct IntentGains {
  float e = 1.0f;
  float g = 1.0f;
  float b = 1.0f;
};

struct IntentLoss {
  float L = 0.0f;
  float a = 0.0f;
  float b = 0.0f;
  float clip = 0.0f;  // in percent [0, 100]
};

// The input curves of a profile with the gains g and b in them, after the knee (the print, print_icc.cc
// PrintContinuum): three tables of trc_size entries each, as ParsedFilmProfile::in_trc holds them.
using GainCurves = std::function<void(float g, float b, std::vector<float> trc[3])>;
// Pixel-batch evaluator matching apply_trc on GainCurves's tables bit for bit, so intent_loss and intent_cells
// evaluate small grids without building 3 x 65536 input tables per candidate.
using GainTrcEval = std::function<void(float g, float b, const negicc::Rgb* in, negicc::Rgb* out, int n)>;

struct SolverConfig {
  const ProfileData* prof = nullptr;
  // When set, a candidate's g and b go into prof's input curves, after the knee, and its matrix carries E alone, as
  // the print's conversion renders it; intent_cells and intent_loss (the search's optimiser) read it.
  const GainCurves* gain_curves = nullptr;
  const GainTrcEval* gain_trc_eval = nullptr;
  float knee = 0.95f;
  // Highlight shoulder x_hi (negicc.h set_shoulder); 1.0 is off.
  float shoulder = 1.0f;
  float enc_e_min = 0.0f;
  float enc_e_max = 0.0f;
  // The values pinned parameters (pin_mask) take in optimize_target_for_intent when it is given no start; with a
  // start they stay at the start's.
  float pin_e = 1.0f, pin_g = 1.0f, pin_b = 1.0f;
};

struct DinoIterationLog {
  char tag = ' ';  // 'b' for bootstrap, '0', '1', etc.
  int step = 0;
  float e = 1.0f;  // normalized E (relative to E_c)
  float g = 1.0f;
  float b = 1.0f;
  float residual = -1.0f;  // -1 if unmeasured (bootstrap)
  float loss_L = 0.0f;
  float loss_a = 0.0f;
  float loss_b = 0.0f;
  float clip_pct = 0.0f;
  float penalty_clip = 0.0f;
  float penalty_anchor = 0.0f;
  float objective = 0.0f;
  float dp = 0.0f;
  float rel = 0.0f;
};

struct DinoSolveResult {
  std::string status = "CONVERGED";  // "CONVERGED", "DIVERGED", "MAX_ITERS", "PINNED"
  int best_iteration = -1;
  float best_residual = 0.0f;
  IntentGains solved_relative;  // relative to user baseline (E_c * e_best, g_best, b_best)
  IntentGains solved_absolute;  // E_user * E_c * e_best, g_user * g_best, b_user * b_best
  float e_center = 1.0f;
  bool anchor_clamped = false;  // E_c bisection did not straddle median L* 50
  // The default e_bounds, as ratios to e_center: 2^-1.5 and 2^1.5, 1.5 stops either way.
  float bounds_lo = 0.35355339f;
  float bounds_hi = 2.82842712f;
  std::vector<DinoIterationLog> iterations;
  std::vector<float> best_mu;
  std::vector<float> best_sigma;
  std::vector<float> tone_mass;
  int grid_w = 0;
  int grid_h = 0;
  int target_w = 0;
  int target_h = 0;
  int total_inferences = 0;
  double timing_views_ms = 0.0;
  double timing_render_ms = 0.0;
  double timing_infer_ms = 0.0;
  double timing_residual_ms = 0.0;
  double timing_search_ms = 0.0;
  double timing_total_ms = 0.0;
};

// The L*a*b* intent_loss scores for one candidate: each pixel of the camera-RGB grid rendered at cand as the loss
// renders it (displayed value, after the shoulder), n_px x 3 values into lab_out.
void intent_cells(const SolverConfig& cfg, const float* merged, const uint16_t* grid_rgb16, int n_px,
                  const IntentGains& cand, float* lab_out);

// The pipeline configuration and the matrix (written to m) cfg renders candidate cand with: the gains in the matrix,
// or, with cfg.gain_curves, in prof's input curves (trc holds the tables the configuration points into).
negicc::PipelineConfig candidate_config(const SolverConfig& cfg, const float* merged, const IntentGains& cand,
                                        float m[9], std::vector<float> trc[3]);

// Batched loss calculation across candidate matrices
void intent_loss(const SolverConfig& cfg, const float* merged, const uint16_t* grid_rgb16, int n_px,
                 const IntentGains* cand, int n_cand, const float* mu, const float* sigma, IntentLoss* out);

// The shoulder x_hi (the colour pipeline part of negicc.h) of a max-channel histogram of the pre-shoulder render
// (max_hist_bin layout): the x_hi that maps its 99.5% point to sRGB kShoulderAnchorCode (shoulder_x_hi_anchored, the
// roll-off); q995_out gets the point.
float shoulder_x_hi_from_hist(const uint64_t* hist, float* q995_out = nullptr);

// Coordinate descent parameter search against a frozen intent field (mu, sigma). Without e_bounds, E moves within
// [0.40, 1.80] from no start, or within [0.20, 3.0] around a start (one outside that range is moved to its nearer end).
float optimize_target_for_intent(const SolverConfig& cfg, const float* merged, const uint16_t* grid_rgb16,
                                 int gw, int gh, const float* mu, const float* sigma,
                                 const IntentGains* initial, const float* e_bounds /* lo, hi, center or null */,
                                 unsigned pin_mask, IntentGains& out);

// The preview's L*a*b* per intent-grid cell, made as the intent adapter's training targets are made
// (by the companion application's training): the encoded preview (w x h, 3 bytes per pixel) resampled in
// linear light by area average to gw*patch x gh*patch pixels, CIELAB per pixel, averaged over each patch. gw*gh*3
// values, row-major, into lab_out.
void trained_cells_lab(const uint8_t* preview_u8, int w, int h, int gw, int gh, int patch, float* lab_out);

// Mean squared z-score of the preview's trained cells (trained_cells_lab) against the intent field predicted from it.
float self_consistency_residual(const uint8_t* preview_u8, int w, int h, int gw, int gh, int patch,
                                const float* mu, const float* sigma);

// The same residual from trained cells already computed (trained_cells_lab's gw*gh*3 values, n = gw*gh):
// self_consistency_residual is trained_cells_lab followed by this.
float residual_from_cells(const float* lab, int n, const float* mu, const float* sigma);

// Solves optimal (E, g, b) parameters against active DINOv3 intent field
bool solve_dinov3_intent(DinoV3Engine& eng, const SolverConfig& cfg, const float* user_merged,
                         const uint16_t (*image)[4], int w, int h,
                         IntentGains user_gains, unsigned pin_mask,
                         int max_iters, DinoSolveResult& out);
bool solve_dinov3_intent(DinoV3Engine& eng, const SolverConfig& cfg, const float* user_merged,
                         const negicc::RgbView& view,
                         IntentGains user_gains, unsigned pin_mask,
                         int max_iters, DinoSolveResult& out);

struct ParamSearchOptions {
  // The passes over the frame (PreviewRenderer); null: the CPU's, as neg_process runs.
  PreviewRenderer* renderer = nullptr;
  float crop_ratio = 0.90f;  // the frame's centred inner crop the statistics and the previews use
  int max_steps = 8;         // the most steps of each bracket's fixed-point loop in the scene's search
  // The most steps of the print's fixed-point loop (search_print_continuous), apart from max_steps. It leaves room:
  // on 184 measured prints every print's search ended by a rule within 15 steps. neg_process's --dino_iters, when
  // given, sets both caps.
  int print_max_steps = 16;
  // A film base measured on this capture (crosstalk-corrected RGB) instead of the bundle's; null for the bundle's. Set
  // one of the two (neg_process sets film_base_rgb_d): the curve fit's roll-off reads film_base_rgb_d only.
  const float* film_base_rgb = nullptr;
  const double* film_base_rgb_d = nullptr;
  // True when the custom film base was sampled from the scan itself (e.g. rebate), so exposure_ratio is 1.0.
  bool film_base_from_scan = false;
  bool verbose = true;
  // The frame is not a detected film frame but the whole image (--roi auto fell back below its confidence, or a given
  // --roi is the whole image): it may hold rebate, bare light or holder. The curve fit and the knobs' re-anchoring of
  // the curves (reanchor_input_curves) then leave out the grid cells that are holder-dark, and (when
  // film_base_is_rebate is true) those at the film base's level (fallback_picture_cells). When the film base
  // came from the scan's statistics (the 99.5th percentile of the film itself), its level is the thinnest picture
  // highlights rather than unexposed rebate, so only holder-dark cells are left out. The print's search
  // (search_print_continuous) reads it too: A0 is then metered from the quantile seed of the inner crop's samples
  // (quantile_exposure_stops) in place of the log-average, with the holder-dark samples and those at the film base's
  // level left out on any base (print_search.cc, meter_print_exposure, says why), and the print's own curve fit and
  // CLUT fit leave out the cells the scene's fits do. neg_process sets it on the options of the scene's fits and of
  // the knobs (pipeline.cc set_fit_frame) and not on the search's, so its print's search runs without it on every
  // frame.
  bool fallback_crop = false;
  bool film_base_is_rebate = false;
  // Whether to look for the shadow alternative (ParamSearchResult::shadow) after the highlight pullback. The caller
  // sets it where an alternative could be kept: neg_process with an sRGB export, the tone stage on, no density output
  // and no print (the choice is made by the tone stage's clip check). Not set: the step does not run.
  bool shadow_alternative = false;
  // Pins (neg_process's --target, -E, --gain_g and --gain_b on a bundle): the search and the curve fit run
  // as without them, with the bracket restricted to pin_target (when >= 0) and E, g or b (pin_mask: PIN_E, PIN_G and
  // PIN_B of the DINOv3 part above) held at pin_e, pin_g and pin_b (E in ParamSearchResult::params' units). A pinned
  // bracket leaves out the clip fallback, which only changes the bracket; a pinned E leaves out the highlight
  // pullback, which only moves E or the bracket. The curve fit (run_curve_fit) holds the pinned g and b at the
  // search's and does not re-meter a pinned E.
  int pin_target = -1;
  unsigned pin_mask = 0;
  float pin_e = 1.0f, pin_g = 1.0f, pin_b = 1.0f;
  // neg_process's --probe_intent (a measurement aid): when probe_path is set, the search writes what the intent network
  // predicts from chosen renders to that JSON file and stops after its bootstrap, before screening
  // (ParamSearchResult::probed). Rendered: every metered bracket at its metered E with the bootstrap's gains (and at
  // the E its window clamps it to, where that differs), then every probe_params set (target index, E in the
  // conversion's units, as -E and ParamSearchResult::params give it, converted to the search's as -E is, g, b) at each
  // exposure offset of probe_stops (stops), with the roll-off measured at each as the fixed-point loop measures it; a
  // set whose E at an offset lies outside the window the search keeps its bracket's E in fails the search before
  // anything is written. Each record's e is in the search's units. Each render's cells are recorded two ways:
  // render_cells (the trained cells, as the residual reads them and as the training targets are made) and
  // optimiser_cells (what intent_loss scores at those parameters, before the per-bracket correction). Each render's
  // predicted is the network's own prediction from it, the mean of its mu cells, with nothing held; the file's target_L
  // is the mean L* of the frame's lightness target (the bootstrap field's L*, which the search holds).
  std::string probe_path;
  std::vector<std::array<float, 4>> probe_params;
  std::vector<float> probe_stops = {0.0f};
};

// The highlight roll-off's x_hi (negicc.h shoulder_x_hi_anchored) of frame, a whole frame at any size and
// orientation, converted through prof (first overload: a bracket's profile, or a combined profile built from it) or
// bracket target_idx (second) at the search's E, g and b (ParamSearchResult::params, the station's): the 99.5% point of
// the pre-shoulder max channel over its inner crop, mapped to sRGB 242. The search's last step measures the same on its
// half-size frame; neg_process measures every bundle conversion's there too, so given values reproduce it. q995 gets
// the point. film_base_rgb: a film base read from this scan (the film base detector part of negicc.h), as
// ParamSearchOptions::film_base_rgb_d with film_base_from_scan; null for the bundle's. Throws std::invalid_argument
// when target_idx is not one of the bundle's brackets, or, without a base from this scan, when the scan's shutter and
// ISO are not positive finite numbers (as the search does).
float measure_rolloff_x_hi(const ProfileBundle& bundle, const negicc::ProfileData& prof, const negicc::RgbView& frame,
                           double scan_shutter_s, double scan_iso, float e, float g, float b, float crop_ratio,
                           float* q995 = nullptr, const double* film_base_rgb = nullptr,
                           PreviewRenderer* renderer = nullptr);
float measure_rolloff_x_hi(const ProfileBundle& bundle, int target_idx, const negicc::RgbView& frame,
                           double scan_shutter_s, double scan_iso, float e, float g, float b, float crop_ratio,
                           float* q995 = nullptr, const double* film_base_rgb = nullptr,
                           PreviewRenderer* renderer = nullptr);

struct KnobSolveResult {
  float e = 1.0f, g = 1.0f, b = 1.0f;
  bool limited = false;                     // the asked Lab was out of reach: e, g, b reach as far toward it as can be
  float grey_lab[3] = {50.0f, 0.0f, 0.0f};  // the Lab the grey renders at with e, g, b
  // When solve_grey_knobs returns false because no grey was found (GreyPoint's solve for a neutral L* 50 on the grey's
  // profile did not come within 0.25 of it): the dE76 that solve ended at. 0 otherwise.
  float grey_miss = 0.0f;
};

// Solves the conversion gains (E, g, b) that move the grey that base=(base_e, base_g, base_b) renders as neutral L* 50
// through prof by brightness_stops (in stops of luminance), tint_a (CIELAB a*), and warmth_b (CIELAB b*), matching
// the companion application's knobs. grey_prof, when given, is the profile whose neutral
// L* 50 defines the grey (the bracket's profile before re-anchored curves changed it), rendered through prof. False
// when base is not positive and finite, when a knob is not finite, or when no grey is found (out.grey_miss).
bool solve_grey_knobs(const ProfileData& prof, float base_e, float base_g, float base_b, float brightness_stops,
                      float tint_a, float warmth_b, KnobSolveResult& out, const ProfileData* grey_prof = nullptr);
struct PrintKnobResult {
  double a = 0.0;                           // the print's mid grey A after the knobs
  float g = 1.0f, b = 1.0f;                 // its gains (in the print's curves)
  bool limited = false;
  float grey_lab[3] = {50.0f, 0.0f, 0.0f};  // the grey's Lab through the print at (a, g, b)
};
// Entries k[c] and k[c] + 1 of each of a print profile's three input tables at mid grey a with gains g, b in its
// curves: out[c][0] and out[c][1] (PrintContinuum::trc_entries_at).
using PrintTableEntries = std::function<void(double a, double g, double b, const int k[3], float out[3][2])>;
// The knobs on a print, solved on the print's own profile (search_common.cc).
// print_at(a, g, b, prof) builds the print profile at mid grey a with gains g, b in its curves, its input tables of
// kPrintTrcPoints entries; entries_at gives two entries of each of those tables, the only ones the solve's grey reads
// once it is found. A stays within [a_lo, a_hi], the range the print's curves are defined on (PrintContinuum::a_lo,
// a_hi). gains_held: g and b change no colour on this print (ContinuousPrint::gains_held): brightness moves A alone,
// and tint or warmth leave it limited. A PrintProfile's knobs: the form in the print part below.
bool solve_print_knobs(const std::function<void(double a, double g, double b, ParsedFilmProfile& prof)>& print_at,
                       const PrintTableEntries& entries_at, double a0, float g0, float b0, double a_lo, double a_hi,
                       float brightness_stops, float tint_a, float warmth_b, PrintKnobResult& out,
                       bool gains_held = false);
// The Lab through prof at gains egb of the grey that base renders as neutral L* 50 through grey_prof. False when base
// or egb is not positive and finite, or when no grey is found.
bool knob_grey_lab(const ProfileData& grey_prof, const ProfileData& prof, const float base[3], const float egb[3],
                   float lab_out[3]);
// How far, in stops of luminance, a grey rendered at L* grey_L lies from the L* brightness_stops asks for.
float knob_grey_miss_stops(float brightness_stops, float grey_L);

// ====================================================================================================================
// The searches' shared parts (search_common.cc)
// What the scene's search (scene_search.cc), the curve fit (fit_curves.cc) and the print's search
// (print_search.cc) share: the fixed-point thresholds and the knee, the bracket enclosure, the grey point, the
// frame's statistics and scale, and the frame the searches work on.
// ====================================================================================================================

struct ConversionParams;
struct FixedPointResult;
struct ParamSearchResult;

// Fixed-point loop thresholds (see FixedPointStatus).
constexpr float TOL_PARAM = 0.02f;     // |dE| + |dg| + |db| <= 0.02
constexpr float TOL_REL_ERR = 0.015f;  // relative residual change <= 1.5 %
// The previews, the screening and the final render use a fixed soft knee.
constexpr float AUTO_KNEE = 0.95f;

using Clock = std::chrono::steady_clock;

// v with prec decimals ("%.<prec>f", or "%+.<prec>f" with sign), for the verbose log.
std::string fixed(float v, int prec, bool sign = false);

// v with prec significant digits ("%.<prec>g"), for the verbose log.
std::string general(float v, int prec);

// ---- Bracket enclosure -------------------------------------------------------------------------------------

// The range of E that keeps the scene inside a bracket's calibrated range. The bracket's patches, all of them, span
// green values tgt_min_g .. tgt_max_g in its own capture; E scales the scene's green 0.5 % and 99.5 % points (g_lo,
// g_hi, at the reference exposure) onto them:
//
//   e_min = g_min / g_lo * rho_b,   e_max = g_max / g_hi * rho_b,   rho_b = reference exposure / the bracket's exposure
//
// With e_min <= e_max (feasible) every E in between keeps the whole scene calibrated. The search may go beyond the
// calibrated range by the usable tolerance, 1.5 stops on the highlight side and 1.2 on the shadow side, on every
// bracket alike: u_min = e_min / 2^1.5 .. u_max = e_max * 2^1.2. The same tolerances decide whether a bracket is
// admissible at all; their values are kept from the companion application,
// which records no reason for them.
struct Enclosure {
  int target_idx = 0;       // the bracket, an index into ProfileBundle::targets
  bool feasible = false;    // e_min <= e_max
  bool admissible = true;   // the scene's span fits the bracket's span plus the 2.7 stops of tolerance
  float e_min = 0, e_max = 0;
  float search_lo = 0, search_hi = 0;  // the range E is searched in
  float e_center = 0;                  // sqrt(e_min * e_max)
  // The usable range inverted (u_min above u_max): no E keeps both ends of the scene within the highlight and shadow
  // tolerance, so the search window is the set of compromises between them; see pull_centre().
  bool usable_inverted = false;
  float slack_ev = 0;                  // log2(e_max / e_min): spare stops, negative when not feasible
  float fill_ratio = 0;                // (g_hi / g_lo) / (g_max / g_min): the scene's contrast ratio over the bracket's
};

// The search window is the usable range on every bracket.
bool bracket_enclosure(const BundleTarget& tgt, int target_idx, float g_lo, float g_hi, Enclosure& r);

// ---- Grey point (metering) ---------------------------------------------------------------------------------

// The pipeline's response to synthetic camera-linear inputs for one bracket (identity matrix, knee 0.95).
class GreyPoint {
 public:
  // steady: for the knobs' solves, a reference grey that the solve misses is sought again (reference_grey). The
  // bootstrap's check of each bracket goes without it, so the brackets Auto meters do not depend on it.
  explicit GreyPoint(const ProfileData& prof, bool steady = false) : prof_(prof), steady_(steady) {}

  // Lab of inputs t (n x 3), the scale going through E so the 16-bit inputs sit near 0.9.
  void lab(const float (*t)[3], int n, float (*out)[3]) const;

  // The 16-bit pixel lab renders for input t at its scale s.
  static void pixel(const float t[3], float s, uint16_t px[3]);

  // The input grey renders: the grey at log_t0 through base, moved to egb.
  static void grey_input(const float log_t0[3], const float base[3], const float egb[3], float t[3]);

  float lstar(const float t[3]) const;

  // The start of the search for a grey: inputs k * kStartDir, the green-normalised neutral input of the Portra
  // brackets (a colour like the orange mask, only a starting direction), at the kLevels levels k = level(i), 2^-10 ..
  // 2^3 in half stops (reference_grey; solve_print_knobs with its gains held).
  static constexpr float kStartDir[3] = {1.4f, 1.0f, 0.88f};
  static constexpr int kLevels = 27;
  static float level(int i) { return std::pow(2.0f, -10.0f + 0.5f * i); }

  // Whether the bracket can render some camera-linear input as a neutral mid grey (L* 50, a* = b* = 0) within
  // 0.25 dE. The bootstrap does not meter a bracket that cannot.
  //
  // The start point: inputs k * kStartDir at each level above; the k whose L* is nearest 50 wins. newton() then moves
  // all three channels freely from there to hit (50, 0, 0) exactly.
  //
  // With steady_ (the knobs), a solve that misses runs again from the same start with newton()'s step control, and
  // if that misses too, from the grid of the same inputs taken per channel (each channel at any of the 27 levels
  // k * dir[c]), from the point nearest (50, 0, 0) in dE76, with the step control. The start on the line can render
  // with an sRGB channel clipped (a bracket whose profile carries fitted input curves has its neutral off the Portra
  // direction), and there the render does not move with that channel: no step computed from it finds the way out.
  // A solve that reaches the grey the first time is the one the bootstrap and every earlier build ran.
  bool reference_grey(float log_t0[3] = nullptr, float* miss = nullptr) const;

  // Solves the gains (E, g, b) that move the grey that base renders as neutral L* 50 (at log_t0) to
  // target = (L*, a*, b*). Returns the residual dE76 of the Newton solve.
  float gains(const float log_t0[3], const float base[3], const float target[3], float egb_out[3]) const;

  // Evaluates the (L*, a*, b*) of the grey that base renders as neutral L* 50, when rendered with gains egb.
  void grey(const float log_t0[3], const float base[3], const float egb[3], float lab_out[3]) const;

  // What grey renders, before the profile: the corrected value, after the matrix and the knee, that the profile's
  // input tables read (the input of apply_profile).
  negicc::Rgb grey_corrected(const float log_t0[3], const float base[3], const float egb[3]) const;

 private:
  // Finds the camera-linear input t that the bracket renders as the Lab colour target, starting from log_t, and
  // leaves it in log_t (as log(t), so every step is a ratio and t stays positive). Returns the distance from the
  // render of the final t to target, in Lab units (dE76).
  //
  // Each iteration renders t and, for the Jacobian d Lab / d log t by central differences, t with each channel
  // scaled by exp(+-FD_STEP): 7 renders in one lab() call. It stops when every Lab component is within TOLERANCE
  // of target. Otherwise it takes the least-squares Newton step J * step = target - Lab(t) (lstsq3 drops
  // directions the render barely responds to), clamps each channel's step to +-MAX_LOG_STEP (a factor of about
  // 1.28) so the knee and the profile's curves cannot throw it far, and repeats, at most iters times.
  //
  // Clamping each channel by itself changes the step's direction. Where the render is clipped (an sRGB channel at 0
  // does not move with its input) the Jacobian is nearly singular and the step is thousands of stops long in every
  // channel: clamped channel by channel, it becomes an equal move of all three channels, an exposure change, which
  // the next such step can undo, so the solve alternates between two points without end. With control (the knobs'
  // second try, reference_grey), the first step that lands no closer to target than the point it left is taken back,
  // and from that point on each step is shortened as a whole, so that no channel moves by more than MAX_LOG_STEP,
  // and keeps the Newton direction.
  float newton(const float target[3], float log_t[3], int iters, bool control = false) const;

  const ProfileData& prof_;
  const bool steady_;
};

// ---- Frame statistics --------------------------------------------------------------------------------------

// Statistics of a frame's inner crop: the green 0.5 % / 99.5 % points, the log-average RGB and the crop averaged
// onto the DINOv3 patch grid (one pixel per patch). The grid is the inner crop's shape at DINOv3's input size: its
// longer side scaled to the engine's max_size, each side rounded to whole patches of patch_size pixels, so
// grid_w x grid_h patches (32 x 21 for a 3:2 landscape crop at 512 and 16).
// The search uses this grid only for the optimiser's cells, corrected per bracket by the trained cells of its last
// preview (update_correction); the station's copy has no such correction.
struct FrameStats {
  float g_lo = 0.0f, g_hi = 0.0f;
  float log_avg_rgb[3] = {0, 0, 0};  // geometric mean in [0, 1]
  int grid_w = 0, grid_h = 0;
  std::vector<uint16_t> grid;  // grid_w x grid_h pixels, row-major, 3 values (camera RGB) each
};
void compute_frame_stats(const negicc::RgbView& frame, float crop_ratio, int max_size, int patch_size, FrameStats& st);

// Sample every stride-th pixel of crop from frame and apply the input matrix and soft knee (convert_pixel_corrected).
std::vector<negicc::Rgb> sample_crop_corrected(const negicc::RgbView& frame, const InnerCrop& crop,
                                               const float matrix[9], float knee, int stride = 8);

// Four-term highlight-aware exposure offset (in stops) for linear display RGB samples:
//   e_mid  = log2(m_target / e_bar)   (geometric mean after 0.5 % black-toe subtraction and 8-stop floor below e_99)
//   e_hi99 = log2(h_99 / e_99)        (99th percentile energy)
//   e_cap  = log2(h_cap / e_995)      (99.5th percentile highlight ceiling)
//   offset = max(e_mid - 0.75, min(0.5 * (e_mid + e_hi99), e_cap))
// Positive means the samples are too dark (need more exposure / lower print A); negative means too bright.
double quantile_exposure_stops(const std::vector<negicc::Rgb>& lin_samples, double m_target = 0.0963,
                               double h_99 = 0.8865, double h_cap = 0.955);

// ---- Highlight ceiling and clipping ------------------------------------------------------------------------

// Highlight clipping of one render, in percent of the pixels measured (float, as the station's kernel).
struct ClipStats {
  float exc[3];      // at or above the bracket's ceiling, per channel
  float white_clip;  // with any channel white-clipped
  float median_L;    // the median L*
  float black_any;   // with any channel black-clipped (linear_channel_black_clipped)
};

// ---- The frame the search works on -------------------------------------------------------------------------

// The upright frame, its inner crop, statistics and input matrix, and the measurements every step of the search
// makes on them: previews, DINOv3, the residual, the coordinate descent and the highlight clipping. Their time is
// added up into the result.
class SearchFrame {
 public:
  SearchFrame(const ProfileBundle& bundle, DinoV3Engine& engine, bool verbose, int max_steps, ParamSearchResult& out)
      : bundle_(bundle), engine_(engine), verbose_(verbose), max_steps_(std::max(1, max_steps)), out_(out) {}

  // The passes over the frame (ParamSearchOptions::renderer; null: the CPU's). Set before set_frame.
  void set_renderer(PreviewRenderer* renderer) { renderer_ = renderer; }

  // A preview pass (render_preview, render_net_preview) through the renderer, or the CPU's.
  void render(const negicc::RenderArgs& ra);

  // Takes the upright frame view, its inner crop and the statistics.
  void set_frame(const negicc::RgbView& frame, float crop_ratio);
  // The same with the crop and the statistics already taken of this frame at this engine's grid (the print's search,
  // search_print_continuous).
  void set_frame(const negicc::RgbView& frame, const negicc::InnerCrop& crop, const FrameStats& stats);

  // Sets the merged input matrix of this frame (ParamSearchResult: M_frame) and e_norm; on TriLED the search runs on
  // M_frame / e_norm for bit-exact station parity, while on white-light bundles (no crosstalk) it runs on M_frame
  // with g_lo and g_hi scaled by e_norm in bracket_enclosure.
  void set_frame_matrix(const float frame_matrix[9], float e_norm);

  // The shoulder: a fixed x_hi for every render, or (auto) the one each ConversionParams carries, which
  // fixed_point() measures. The screening passes carry 1.
  // The print's gains in its curves (SolverConfig::gain_curves) for every render and optimiser pass; null: in the
  // matrix. The callee outlives the frame.
  void set_gain_curves(const GainCurves* gc, const GainTrcEval* ge = nullptr) {
    gain_curves_ = gc;
    gain_trc_eval_ = ge;
  }
  void set_shoulder(float x_hi, bool automatic);
  float shoulder_of(const ConversionParams& p) const;
  // The parameters every search() holds (ParamSearchOptions::pin_mask), E in the search's units.
  void set_pins(unsigned pin_mask, float e, float g, float b);
  // The scene held at the print's exposure (search_scene_at_print, DESIGN.md 4.2), on either light: fixed_point() ranks
  // its steps on a* and b* alone (colour_residual), since E is held and L* is not the loop's to answer, and stops
  // past the score's minimum.
  void set_colour_score(bool on) { colour_score_ = on; }

  const negicc::InnerCrop& inner_crop() const { return crop_; }
  const FrameStats& stats() const { return stats_; }
  // For --probe_intent: the preview's trained cells (trained_cells_lab), what the residual reads and what the network
  // is trained to predict.
  std::vector<float> patch_lab(const std::vector<uint8_t>& preview) const;
  // What intent_loss scores at these parameters: the patch-averaged camera-RGB grid (stats_.grid) rendered as the
  // (E, g, b) optimiser renders it, through profile pd or bracket target_idx.
  std::vector<float> optimiser_lab(const ProfileData& pd, const ConversionParams& cp) const;
  std::vector<float> optimiser_lab(int target_idx, const ConversionParams& cp) const;
  const float* input_matrix() const { return input_matrix_; }
  float e_norm() const { return e_norm_; }

  // The optimiser's correction for one bracket (DESIGN.md, "The Auto search"): intent_loss renders the
  // patch-averaged camera RGB, and rendering is not linear, so on a textured patch the render of the average differs
  // from the average of the rendered pixels. Its cells read differently from the picture's, in a direction that
  // depends on the frame (darker and warmer on nine white-light frames measured). After each preview of a bracket, the
  // trained cells of that preview minus the optimiser's cells at the same parameters are kept, and the bracket's next
  // search() aims the optimiser at the field minus that difference, which removes it: at the fixed point the picture,
  // not the optimiser's reading of it, matches the field.
  void update_correction(int target_idx, const ConversionParams& params, const std::vector<uint8_t>& preview);
  // The corrections measured so far, per bracket (update_correction), and their restoration: each bracket in saved
  // gets its saved correction back, and every other bracket keeps its own.
  std::map<int, std::vector<float>> corrections() const { return correction_; }
  void restore_corrections(const std::map<int, std::vector<float>>& saved);

  // The inner crop rendered to 8-bit sRGB through profile pd or bracket target_idx at params: what DINOv3 sees. out
  // is crop_.w x crop_.h pixels, row-major, 3 bytes each; DINOv3 resamples it to its input size.
  void render_preview(const ProfileData& pd, const ConversionParams& params, std::vector<uint8_t>& out);
  void render_preview(int target_idx, const ConversionParams& params, std::vector<uint8_t>& out);

  // The intent field DINOv3 predicts from a preview, on the statistics' grid: mu (the target Lab) and sigma (its
  // tolerance) are grid_w x grid_h patches, row-major, 3 floats (L*, a*, b*) each.
  bool predict(const std::vector<uint8_t>& preview, std::vector<float>& mu, std::vector<float>& sigma);

  // The neutral head's p per cell from the last predict() (empty without a neutral head).
  const std::vector<float>& last_neutral_p() const { return last_neutral_p_; }
  // The tone heads' input from the last predict() (FixedPointResult::tone_features; empty without the token spread).
  const std::vector<float>& last_tone_features() const { return last_tone_features_; }
  // The frame's one lightness target: the L* channel (mu and sigma) of the bootstrap field. Every fixed-point loop
  // scores and searches L* against it, while a* and b* are re-predicted from each step's render (DESIGN.md, "The
  // Auto search").
  void set_lightness_target(const std::vector<float>& mu, const std::vector<float>& sigma);

  // The inner crop rendered to 8-bit sRGB through the tables pd (a bracket's profile with changed input tables) at
  // params, then resampled to DINOv3's input size as the engine resamples it (net_w x net_h pixels).
  void render_net_preview(const ProfileData& pd, const ConversionParams& params, std::vector<uint8_t>& out,
                          int& net_w, int& net_h);

  // The intent field DINOv3 predicts from a preview already at its input size (render_net_preview), on the
  // statistics' grid, and the tone heads' input from the same inference (empty without the token spread). False
  // (reported) when the inference fails or its grid is not the frame's.
  bool predict_net(const std::vector<uint8_t>& preview, int w, int h, std::vector<float>& mu, std::vector<float>& sigma,
                   std::vector<float>& tone_features);

  // The residual of a preview against a field (FixedPointResult::residual): in the loops, the field predicted from the
  // preview with L* replaced by the frame's lightness target.
  float residual(const std::vector<uint8_t>& preview, const std::vector<float>& mu, const std::vector<float>& sigma);
  // The colour part of it (set_colour_score): the mean over the cells of (da^2 + db^2) / 2, each difference over its
  // sigma.
  float colour_residual(const std::vector<uint8_t>& preview, const std::vector<float>& mu,
                        const std::vector<float>& sigma);

  // The coordinate descent of (E, g, b) of bracket target_idx against an intent field, from initial (or the
  // search's defaults when null) with E within e_bounds = {lo, hi, centre}; returns the intent loss
  // (ScreeningResult::intent_loss). pullback_search (the highlight pullback's re-search) replaces the pull of E toward
  // the centre with penalties on E outside the bracket's calibrated range and, when initial is null (its screening),
  // searches g and b on wider grids (dinov3_engine.cc).
  // The field the optimiser aims at is corrected per bracket by the picture its last preview gave
  // (update_correction), and a bracket whose usable range is inverted gets no centre pull (pull_centre).
  float search(int target_idx, const std::vector<float>& mu, const std::vector<float>& sigma,
                const ConversionParams* initial, const float e_bounds[3], ConversionParams& out,
                bool pullback_search = false);

  // The fixed-point loop of bracket target_idx (FixedPointResult), from start (its screening result) with E
  // kept within the trust region e_bounds = {lo, hi, centre}; outside pullback_search the search's penalty pulls E
  // toward the caller's centre (none when it is 0). pullback_search as for search(). Every caller passes an ordered
  // region: the tournament's and the clip fallback's trust bounds lie around a screened E that is inside its window;
  // an unordered one is ordered here and keeps the caller's centre.
  // L* is held to the frame's lightness target, and the correction of update_correction is measured at every step.
  bool fixed_point(int target_idx, const ConversionParams& start, float e_bounds[3], FixedPointResult& fp,
                   bool pullback_search = false);

  // Re-scores the best step with its x_hi and with the shoulder off against the field it was scored against. The guard
  // compares the L* loss alone: the shoulder removes lightness, so a 2% worse mean of L*, a*, b* would be about 6% on
  // L* (the a* and b* terms barely move). The penalties do not depend on the shoulder. The shoulder is kept either way:
  // the guard is only recorded when the loss is more than 2% worse, so the evaluation sees how often it disagrees.
  void shoulder_guard(int target_idx, const ConversionParams& p, const std::vector<float>& mu,
                      const std::vector<float>& sigma, FixedPointResult& fp);

  // The highlight clipping of the frame's inner crop through bracket target_idx, per candidate (E, g, b).
  std::vector<ClipStats> highlight_clip(int target_idx, const std::vector<ConversionParams>& candidates,
                                        const float ceil[3]);

  // log2(E / e_max) of bracket target_idx's enclosure at E: the same quantity as the shoulder's q995 for green (the
  // cross-check printed next to x_hi, never used for its value); NaN when the bracket has no enclosure.
  float enclosure_log2(int target_idx, float e) const;

  // The shoulder's x_hi at p: the 99.5% point of the max channel of the pre-shoulder render of the inner crop,
  // mapped to sRGB 242 (shoulder_x_hi_anchored); q995 gets the point.
  float measure_shoulder(int target_idx, const ConversionParams& p, float* q995);

  // Writes the time spent per measurement into the result.
  void write_timings() const;

 private:
  const ProfileBundle& bundle_;
  DinoV3Engine& engine_;
  const bool verbose_;
  const int max_steps_;
  ParamSearchResult& out_;

  negicc::RgbView frame_;  // the upright frame (search_conversion_params)
  // The centred inner crop of the frame (compute_inner_crop): what DINOv3 sees, read in place from frame_.
  negicc::InnerCrop crop_;
  FrameStats stats_;  // over the inner crop
  float frame_matrix_[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};  // M_frame (ParamSearchResult)
  float input_matrix_[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};   // M_frame / e_norm: the matrix the search runs on
  float e_norm_ = 1.0f;
  PreviewRenderer* renderer_ = nullptr;   // ParamSearchOptions::renderer: null for the CPU's passes
  const GainCurves* gain_curves_ = nullptr;   // set_gain_curves
  const GainTrcEval* gain_trc_eval_ = nullptr;
  float shoulder_fixed_ = 1.0f;
  unsigned pin_mask_ = 0;
  float pin_e_ = 1.0f, pin_g_ = 1.0f, pin_b_ = 1.0f;
  bool shoulder_auto_ = false;
  bool colour_score_ = false;  // set_colour_score
  Clock::duration render_time_{}, infer_time_{}, search_time_{}, residual_time_{};  // added up per measurement
  std::vector<float> last_neutral_p_;  // predict(): the neutral head's p of the last inference
  std::vector<float> last_tone_features_;  // predict(): the tone heads' input from the last inference
  std::map<int, std::vector<float>> correction_;  // update_correction(): per bracket, picture minus optimiser cells
  // update_correction(): the preview's trained cells, and the preview they came from (its render's generation and
  // buffer). residual() takes them when it is given that same preview; render_preview advances the generation, so
  // the cells of an earlier render are never reused.
  std::vector<float> cells_;
  unsigned long preview_gen_ = 0, cells_gen_ = ~0ul;
  const uint8_t* cells_data_ = nullptr;
  std::vector<float> target_mu_l_, target_sigma_l_;  // set_lightness_target(): the bootstrap field's L* channel
};

// A quantity of the frame's scale (a given film base channel as a float, a row's scale, the exposure ratio, e_norm and
// what the result scales by it): finite and above 0, else the film base or the scan's shutter and ISO lie outside what
// a float carries through the conversion, and the run stops instead of returning inf, NaN or 0.
float frame_scaled(float v, const char* what);

// The input matrix in reference units (M_frame / e_norm): finite in every entry.
void frame_matrix_finite(const float m[9]);

// The merged input matrix of a scan (M_frame, ParamSearchResult) and its exposure normalisation e_norm.
struct FrameScale {
  float fb[3];
  float ratio_frame;
  float frame_matrix[9];
  float e_norm;
};
FrameScale frame_scale(const ProfileBundle& bundle, float scan_shutter_s, float scan_iso,
                       const ParamSearchOptions& opts);

// For --probe_intent: the mean of a flat (c0, c1, c2) cell vector per channel (and write_probe_file, search_common.cc).
std::vector<double> probe_mean3(const std::vector<float>& v);

}  // namespace negicc

#endif  // NEGICC_SEARCH_COMMON_H
