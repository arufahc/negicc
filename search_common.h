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

// What the searches share: the Auto solver on the intent field, the search's options, the roll-off measurement
// and the knobs (negicc.h includes it).

#ifndef NEGICC_SEARCH_COMMON_H
#define NEGICC_SEARCH_COMMON_H

#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "color_chain.h"
#include "dinov3_engine.h"
#include "preview_renderer.h"
#include "profile_bundle.h"
#include "rgb_view.h"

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

// The input curves of a profile with the gains g and b in them, after the knee (the print, print_emulation.cc
// PrintContinuum): three tables of trc_size entries each, as ParsedFilmProfile::in_trc holds them.
using GainCurves = std::function<void(float g, float b, std::vector<float> trc[3])>;

struct SolverConfig {
  const ProfileData* prof = nullptr;
  // When set, a candidate's g and b go into prof's input curves, after the knee, and its matrix carries E alone, as
  // the print's conversion renders it; intent_cells and intent_loss (the search's optimiser) read it.
  const GainCurves* gain_curves = nullptr;
  float knee = 0.95f;
  // Highlight shoulder x_hi (negicc_core.h set_shoulder); 1.0 is off.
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

// The shoulder x_hi (the colour pipeline part of negicc_core.h) of a max-channel histogram of the pre-shoulder render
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
  // highlights rather than unexposed rebate, so only holder-dark cells are left out.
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
  // pullback, which only moves E or the bracket. The curve fit (run_white_light_fit) holds the pinned g and b at the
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

// The highlight roll-off's x_hi (negicc_core.h shoulder_x_hi_anchored) of frame, a whole frame at any size and
// orientation, converted through prof (first overload: a bracket's profile, or a combined profile built from it) or
// bracket target_idx (second) at the search's E, g and b (ParamSearchResult::params, the station's): the 99.5% point of
// the pre-shoulder max channel over its inner crop, mapped to sRGB 242. The search's last step measures the same on its
// half-size frame; neg_process measures every bundle conversion's there too, so given values reproduce it. q995 gets
// the point. film_base_rgb: a film base read from this scan (the film base detector part of negicc_core.h), as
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
// The knobs on a print, solved on the print's own profile (multi_target_optimizer.cc).
// print_at(a, g, b, prof) builds the print profile at mid grey a with gains g, b in its curves, its input tables of
// kPrintIccPoints entries; entries_at gives two entries of each of those tables, the only ones the solve's grey reads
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

#endif  // NEGICC_SEARCH_COMMON_H
