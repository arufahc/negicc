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

// The conversion parameter search of a scene and, after it, the entries of the curve fit (fit_curves.cc) and of the
// CLUT fit (fit_clut.cc); negicc.h includes it.

#ifndef NEGICC_SCENE_SEARCH_H
#define NEGICC_SCENE_SEARCH_H

#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "convert/color_chain.h"
#include "search/dinov3_engine.h"
#include "profiles/profile_bundle.h"
#include "preprocess/rgb_view.h"
#include "search/search_common.h"
#include "search/tone_stage.h"
#include "search/fit_clut.h"
#include "search/fit_curves.h"

namespace negicc {

// ====================================================================================================================
// Parameter search: the conversion parameter search, its renderers, the curve fit and the tone stage's plan
// ====================================================================================================================

// The conversion parameter search, ported from the companion application's (with its defaults). It
// does not convert anything: on the half-size analysis decode of one frame it picks the calibration bracket of a
// profile bundle and the exposure E and gains g, b that neg_process then converts the full image with.
//
//   1. Enclosure: each bracket's calibrated range of E (the scene's green range inside the green range its patches
//      were calibrated over) and its usable range, the calibrated range widened by the highlight and shadow
//      tolerance; every bracket is searched over its usable range.
//   2. Bootstrap: meter each admissible bracket so the scene's log-average renders at L* 50, render every metered
//      bracket at its metered E clamped to its usable range (when none meters, the bracket whose range the scene fills
//      best, at its e_center) and average the intent fields DINOv3 predicts from those renders: the bootstrap field.
//      Its L* is the frame's one lightness target.
//   3. Screening: search (E, g, b) of every metered bracket (every admissible one when none meters) against the
//      bootstrap field.
//   4. Tournament: run the fixed-point loop on the best two screened brackets and keep the lower residual, whichever
//      way each loop ended. The loops hold L* to the frame's lightness target.
//   5. The clip fallback: move to the next bracket when the chosen one white-clips (ClipFallbackOutcome).
//   6. The highlight pullback: when a bright frame still has many highlights near white (sRGB 242 and 235), nudge E
//      (at most 0.15 stop) toward the chosen bracket's calibrated range, or, when that bracket cannot hold the scene,
//      run Steps 2-4 again with penalties on E outside the bracket's calibrated range in place of the pull toward the
//      centre, and take the result if it clips at most 0.5 percentage point more and moves to a later bracket or a
//      higher E.
//
// Every render carries the highlight roll-off (negicc.h shoulder_x_hi_anchored): the fixed-point loop
// measures its x_hi at each iteration's incoming parameters, and the search measures it once more at its final
// parameters, after the clip fallback and the pullback have moved E (and possibly the bracket) past the loop that
// froze it, so the written image's shoulder matches its highlights. The intent field the result carries
// (ParamSearchResult::intent_mu) is the one the chosen loop step was scored against, at intent_params: its L* is the
// frame's lightness target, its a* and b* the step's own prediction.
//
// The intent field is DINOv3's prediction, from an 8-bit sRGB render of the frame, of how each patch of the image
// should look: a mean mu and a spread sigma of CIELAB per patch of its grid. How far a render is from a field is
// the mean squared z-score over the grid,
//
//   z2(render, field) = 1 / (3 N) * sum_i sum_{k in L, a, b} ((lab_i,k - mu_i,k) / sigma_i,k)^2,
//
// with lab_i the CIELAB of the render over patch i and N the number of patches.

// The parameters the search solves. With the input matrix M the search runs on (rows R, G, B; input_matrix on
// TriLED, M_frame on white light, see ParamSearchResult::input_matrix) the conversion matrix is
//
//   diag(E, E g, E b) * M,
//
// so E is the global gain on the linear camera RGB after the crosstalk correction and the film base
// normalisation, ahead of the film profile, and g and b are the green and blue gains relative to red.
struct ConversionParams {
  float e = 1.0f, g = 1.0f, b = 1.0f;
  // The highlight shoulder x_hi (the colour pipeline part of negicc.h) the render, the intent field and the loss
  // use: per frame, frozen by the fixed-point loop; 1 is off.
  float shoulder = 1.0f;
};

// How the fixed-point loop of a bracket stopped.
enum class FixedPointStatus {
  // E, g, b moved by 0.02 or less in total in the last step; or, on TriLED, the residual by 1.5 % or less (in the
  // pullback's search also not rising); or, on white light, the residual, already above the best step's, did not fall
  // again (the best step is kept). The 1.5 % rule does not apply on white light.
  kConverged,
  kDiverged,   // the residual grew by more than 25 % and more than 1.5 in one step
  kMaxIters,   // neither within ParamSearchOptions::max_steps steps
};
const char* to_string(FixedPointStatus status);

// What the clip fallback did. It is tried when the chosen bracket white-clips more than 0.03 % of the inner crop, on
// the next bracket of the bundle (target_idx + 1), and taken when that one passes every check: it must at least halve
// the clipping, keep the median L* within -4.5 .. +0.5 of the first choice's (the midtones may darken a little to save
// the highlights, but the frame's rendering must not change), and keep the residual within 10 % (DINOv3 must still
// find the render as plausible).
enum class ClipFallbackOutcome {
  kNotNeeded,        // the chosen bracket does not clip
  kNotScreened,      // the next bracket was not screened
  kNotAdmissible,    // the next bracket's calibrated range is too narrow for the scene
  kClipsTooMuch,     // the next bracket clips more than half as much as the chosen one
  kShiftsLightness,  // the next bracket moves the median L* outside -4.5 .. +0.5
  kWorseResidual,    // the next bracket's residual is more than 10 % above the chosen one's
  kTaken,            // the next bracket replaces the chosen one
};
const char* to_string(ClipFallbackOutcome outcome);

// Step 3, one row per metered bracket: one coordinate descent of (E, g, b) against the bootstrap intent field (the
// mean of the fields predicted from the metered brackets' renders), each bracket aimed at that field minus its own
// correction (update_correction). No inference runs during the screening, so the rows compare the brackets cheaply;
// the best two go on to the tournament.
struct ScreeningResult {
  int target_idx = 0;       // the bracket, an index into ProfileBundle::targets
  ConversionParams params;  // the best (E, g, b), E in the search's units (reference on TriLED, this frame's on white
                            // light; see ParamSearchResult::input_matrix)
  // The intent loss at params (intent_loss): z2 of the optimiser's cells, the patch-averaged grid rendered at params,
  // against the bootstrap field minus the bracket's correction, plus the search's penalties on clipping and on E far
  // from the bracket's centre exposure.
  float intent_loss = 0;
  float e_lo = 0, e_hi = 0;  // the bounds E was searched within (the search's units)
  float e_metered = 0;       // E that renders the scene's log-average at L* 50; e_center when no bracket metered
};

// Step 4, one row for each of the best two screened brackets: its fixed-point loop. Each step renders the frame at
// the current (E, g, b), runs DINOv3 on the render (one inference), replaces the predicted L* with the frame's
// lightness target, measures the residual and searches the next (E, g, b) against that field. The row keeps the step
// with the lowest residual.
struct FixedPointResult {
  int target_idx = 0;       // the bracket, an index into ProfileBundle::targets
  ConversionParams params;  // (E, g, b) of the best step, E in the search's units
  // The residual of that step: z2 of the render against the field it was scored against (L* the frame's lightness
  // target, a* and b* predicted from the same render). Low when the render already looks the way DINOv3 expects.
  float residual = 0;
  FixedPointStatus status = FixedPointStatus::kMaxIters;
  int steps = 0;  // render -> DINOv3 -> search steps run, one inference each
  // The frozen shoulder of the best step (params.shoulder) and how it was found.
  float shoulder_q995 = 0.0f;   // the measured 99.5% point before clamping (auto only)
  float shoulder_knee = 1.0f;   // the linear knee x_k (1 when off)
  bool shoulder_guard = false;  // the L* part of the intent loss is more than 2% worse with the shoulder than without
  // The intent field of the best step: L* (and its sigma) the frame's lightness target, a* and b* (and their sigma) as
  // DINOv3 predicted them from that step's preview. Its residual was measured against this field, and the next
  // parameters were searched against it. grid_h x grid_w cells, row-major, [L*, a*, b*] per cell.
  std::vector<float> mu, sigma;
  // The neutral head's p per cell from the same preview (DinoV3InferenceResult::neutral_p); empty without one.
  std::vector<float> neutral_p;
  // The tone heads' input from the same preview: the backbone's pooled features and the tokens' spread (1920 values,
  // ToneHead); empty unless the engine gives the spread (DinoV3Engine::set_token_spread).
  std::vector<float> tone_features;
  int grid_w = 0, grid_h = 0;
};

struct ParamSearchResult;

// One screened bracket in the shadow alternative's clip pass: its shares of the inner crop (percent) with a channel
// white-clipped and with a channel black-clipped, at its screened parameters.
struct ShadowBracketRow {
  int target_idx = -1;
  float white = 0.0f, black = 0.0f;
};

// The search's shadow alternative (search_conversion_params, after the highlight pullback; DESIGN.md 4.2): the
// screened bracket with the least black clipping among those that clip white no more than the result plus
// kToneClipAllowance, with its fixed point. The conversion takes it in place of the result only when the tone
// stage's clip check of both finds it no higher at white and at black, before and after the stage, and lower at one.
struct ShadowAlternative {
  bool ran = false;                    // the step ran (not with a pinned bracket or E)
  std::vector<ShadowBracketRow> rows;  // the screened brackets, in screening order
  float result_white = 0.0f, result_black = 0.0f;  // the result in its bracket's pass (percent)
  int picked = -1;                     // the bracket the step chose (-1: none within the white allowance)
  const char* none = nullptr;          // why there is no alternative, or null
  bool reused_run = false;             // the alternative's fixed point is the tournament's run of that bracket
  bool chosen_within_allowance = false;  // the chosen bracket's row is within the white allowance
  int inferences = 0;                  // the step's own DINOv3 inferences (its fixed point's)
  double ms = 0.0;                     // the step's time
  std::shared_ptr<ParamSearchResult> result;  // the alternative (null: none)
};
// A scene picture's exposure taken from the print's own search on the same frame (search_scene_at_print):
// the print's mid grey A, its place t between the bundle's brackets and the transmittance gain E that carries what lies
// past the brackets' range (print_exposure_position). In a sidecar's auto block as print_exposure (A, t and E). Between
// two brackets, the search also keeps the two as the bundle gave them (lo, hi) and the weight w of hi, which the curve
// fit renders its cells through mixed in light (CurveFitData::mix) where the slot holds that mix alone; null at a
// whole t, and when read from a sidecar. shade_grey: the slot holds the shade's grey (shade_grey_from_brackets), so
// the curve fit renders its cells through the slot's profile. At a whole t whose slot holds it, the search also keeps
// that bracket as the bundle gave it (whole); null otherwise. boot_h: the spread of the print's bootstrap
// (ContinuousPrint::boot_h, in density), which the scene's bootstrap takes (search_scene_at_print_search sets it; 0,
// one render, when read from a sidecar).
struct PrintExposure {
  double a = 0.0;
  double t = 1.0;
  float e = 1.0f;
  std::shared_ptr<const ParsedFilmProfile> lo, hi;
  double w = 0.0;
  std::shared_ptr<const ParsedFilmProfile> whole;
  bool shade_grey = false;
  bool bracket_given = false;   // t is a bracket given by --target (print_exposure_at_bracket), not A's own place
  double boot_h = 0.0;
};

struct ParamSearchResult {
  int target_idx = -1;      // the chosen bracket, an index into ProfileBundle::targets
  std::string target_name;  // its name in the bundle ("Target 3")
  ConversionParams params;  // the chosen (E, g, b), E in this frame's units: diag(E, E g, E b) * M_frame
  float residual = 0.0f;    // the chosen bracket's FixedPointResult::residual
  // The chosen bracket's shoulder (params.shoulder is x_hi): measured q995, linear knee, and the guard.
  float shoulder_q995 = 0.0f;
  float shoulder_knee = 1.0f;
  bool shoulder_guard = false;
  FixedPointStatus status = FixedPointStatus::kMaxIters;  // and its FixedPointResult::status
  // The chosen step's intent field (FixedPointResult::mu, sigma, grid_w, grid_h), written to the sidecar's
  // intent_field, and that step's parameters (E in the search's units).
  std::vector<float> intent_mu, intent_sigma;
  std::vector<float> intent_neutral_p;  // FixedPointResult::neutral_p of that step (empty without a neutral head)
  std::vector<float> intent_tone_features;  // FixedPointResult::tone_features of that step (may be empty)
  int intent_grid_w = 0, intent_grid_h = 0;
  ConversionParams intent_params;

  // The bracket's input matrix and the frame's exposure. With X the bundle's crosstalk matrix, f the film base
  // RGB, n the bundle's normalisation target and rho the exposure of the film base capture over this frame's
  // (shutter x ISO / 100):
  //
  //   M_frame[r][c] = X[r][c] * n / f[r] * rho            (the merged input matrix of this frame)
  //   e_norm        = M_frame[1][1] / M_ref[1][1]         (M_ref: the same for a 1/8 s, ISO 100 scan)
  //   input_matrix  = M_frame / e_norm                    (reference units)
  //   row_scale[r]  = n / f[r] * rho / e_norm,  so  input_matrix[r][c] = row_scale[r] * X[r][c]
  //
  // On TriLED the search runs on input_matrix: its E is in reference units, so the same E means the same rendering
  // whatever the scan's exposure, and params.e is E / e_norm. On white light (no crosstalk) it runs on M_frame and
  // scales the scene's green range by e_norm instead (bracket_enclosure), so its E is params.e. row_scale lets the
  // result be written back as the bundle's crosstalk with -E, --gain_g and --gain_b (neg_process's cli_equivalent).
  float input_matrix[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  float e_norm = 1.0f;
  float row_scale[3] = {1.0f, 1.0f, 1.0f};

  // The scene's green range over the inner crop (its 0.5 % and 99.5 % points, 16-bit) and its span in stops.
  float g_lo = 0, g_hi = 0, scene_ev = 0;

  ClipFallbackOutcome clip_fallback = ClipFallbackOutcome::kNotNeeded;
  float clip_fallback_white_clip = 0.0f;  // the fraction of the inner crop the first choice white-clips
  bool highlight_pullback = false;        // the highlight pullback moved E or the bracket
  // The chosen bracket's calibrated range of E (its enclosure's e_min and e_max) in params.e's units; 0 when the
  // bracket has none (infeasible). The curve fit bounds E with it.
  float e_range_lo = 0.0f, e_range_hi = 0.0f;

  std::vector<ScreeningResult> screening;
  std::vector<FixedPointResult> tournament;
  // DINOv3 inferences of the whole search: the bootstraps and every fixed-point step (the clip fallback's and the
  // pullback's included).
  int inferences = 0;
  bool probed = false;  // --probe_intent: the search wrote its probe file and stopped (ParamSearchOptions::probe_path)
  // Time spent rendering previews, in DINOv3, in the (E, g, b) searches, on residuals, and in the whole search.
  std::chrono::steady_clock::duration render_time{}, infer_time{}, search_time{}, residual_time{}, total_time{};

  // The frame statistics the search computed, and what they were computed from: the frame view, the crop ratio, and
  // the network's size and patch. plan_auto_tone_stage takes them when it is called with the same ones, and computes
  // its own otherwise. The view is only compared (its pointers and geometry), never read, so the frame's pixels must
  // not change between the search and the plan.
  std::shared_ptr<const void> frame_stats;  // a FrameStats, a type of search_common.h
  negicc::RgbView frame_stats_view;
  float frame_stats_crop_ratio = 0.0f;
  int frame_stats_max_size = 0, frame_stats_patch = 0;

  // The shadow alternative this result's search found (ShadowAlternative): the conversion takes it in place of this
  // result only when the tone stage's clip check says so (pipeline.cc).
  ShadowAlternative shadow;

  // The scene held at the print's exposure (search_scene_at_print; null: the search above): what it held.
  // target_idx is then the bracket nearest t, and synthesized_prof holds the scene's profile at t (scene_profile_at,
  // with the shade's grey), keeping the bundle's own brackets immutable.
  std::shared_ptr<const PrintExposure> print_exposure;
  std::shared_ptr<const ParsedFilmProfile> synthesized_prof;
};

// The active profile for a finished search result: res.synthesized_prof when present (search_scene_at_print), else
// bundle.targets[res.target_idx].film_prof.
inline const ParsedFilmProfile& active_search_profile(const ProfileBundle& bundle, const ParamSearchResult& res) {
  return res.synthesized_prof ? *res.synthesized_prof : bundle.targets[res.target_idx].film_prof;
}

// Searches the conversion parameters of one frame. frame is the frame upright, already cut out of the half-size
// decode and oriented as the output (DINOv3 judges an image the way it will be seen); scan_shutter_s and scan_iso
// are the capture's exposure, positive finite numbers unless the film base is read from this scan
// (opts.film_base_from_scan): otherwise it throws std::invalid_argument.
bool search_conversion_params(const ProfileBundle& bundle, DinoV3Engine& engine, const negicc::RgbView& frame,
                              double scan_shutter_s, double scan_iso, const ParamSearchOptions& opts,
                              ParamSearchResult& out);

// ---- The scene at the print's exposure (DESIGN.md 4.2) --------------------------------------------------------------

// The profile at the continuous bracket position t of a bundle's N brackets (t = 1 .. N, bracket index + 1; held to
// that range): at a whole t that bracket's own profile; between, the outputs (PCS XYZ) of the two neighbouring
// brackets mixed linearly in light, weights 1 - w and w with w = t - floor(t), as one profile the pipeline renders: input
// tables (1 - w) T_lo + w T_hi, identity output tables, and a table whose node at u holds the mix at the input that the
// mixed input tables take to u. False (said) when the bundle has no bracket, or two brackets' tables differ in size,
// are not the size of their dimensions, carry a matrix or have no table.
bool bracket_profile_at(const ProfileBundle& bundle, double t, ParsedFilmProfile& out);

// What shade_grey_from_brackets did: the table's nodes it moved, the mean light density above the base below which
// they lie (the mid grey of the place t), and the gains (R, G, B) held at the density floor and below it.
struct ShadeGrey {
  size_t nodes = 0;
  double below = 0.0;
  double floor = 0.0;
  double floor_gain[3] = {1.0, 1.0, 1.0};
};

// The shade's grey (DESIGN.md 4.2): in p, the profile at the place t of bundle's brackets (bracket_profile_at; bundle's
// brackets as loaded), the grey balance of what lies below the place comes from the brackets at home there. A bracket
// is at home where its chart's mid grey sits, as mean light density above the film base (the bundle's density_brackets'
// grey_light); between two brackets' mid greys, their mix in light. Along the film's own grey (the bundle's grey
// balance curves) the gain of each channel is what the brackets at home at that density render it as, over what the
// brackets at t do, each in linear sRGB relative to its luminance: held to 0.5 .. 2, smoothed over +-0.03 of density,
// held constant below the density one bracket's spacing under the first bracket's mid grey, and 1 from the place's own
// mid grey up. Each node of p's table whose input lies below the place (its mean density over the three channels) is
// scaled by the gains at its density, channel by channel in linear sRGB, and put back at the luminance (Y) it had; a
// channel below 0 is not scaled up, and a node whose luminance would need a scale outside 0.5 .. 2 stays as it is. The
// input tables and the nodes at the place or above stay to the bit. False, p untouched, when t is not finite, the
// bundle has fewer than two brackets, no grey balance curves, mid greys that do not rise or the place's upper
// neighbour's mid grey at or below the base, or p has no table, one whose size is not its dimensions', a matrix beside
// it or output curves after it (the brackets' mix has none; a bracket's own profile may); said (may be null) is filled.
bool shade_grey_from_brackets(const ProfileBundle& bundle, double t, ParsedFilmProfile& p, ShadeGrey* said = nullptr);

// The profile a scene held at the place t is made with, on either light: bracket_profile_at(t) with the shade's grey
// in it (shade_grey_from_brackets, where it applies). bundle's brackets are as loaded; out may be one of its slots.
// False as bracket_profile_at.
bool scene_profile_at(const ProfileBundle& bundle, double t, ParsedFilmProfile& out, ShadeGrey* said = nullptr);

// A print's mid grey A placed between the brackets: t interpolates the bracket number linearly over the brackets' own
// A_mid (a_mid, per bundle.targets, the print's PrintContinuum::a_mid), and E is 1. Past the first or the last
// bracket's A_mid, t stays at that bracket and E = 10^(A - A_mid of it) carries the rest, as a density offset. False
// when a_mid does not rise from bracket to bracket (no place to read), or A is not finite.
bool print_exposure_position(const std::vector<double>& a_mid, double a, double& t, float& e);

// A print's mid grey A held on a given bracket (--target with nothing else given): t is that bracket (idx + 1) and
// E = 10^(A - A_mid of it), the density offset that puts A at the bracket's own mid grey, as past the brackets' range
// in print_exposure_position. False when idx is not a bracket of a_mid, or its A_mid or A is not finite.
bool print_exposure_at_bracket(const std::vector<double>& a_mid, double a, int idx, double& t, float& e);

// The scene picture of one frame at the print's exposure px (its t and E held), with g and b searched there, on
// either light (on RGB LED E is px.e times e_norm in the search's units, as -E is). Bootstrap: the intent field
// predicted from the render at t, at E and the bootstrap gains: the frame's lightness target. With px.boot_h above 0
// (the print's ContinuousPrint::boot_h, which search_scene_at_print_search hands on), the fields from the renders at
// t - h, t and t + h averaged (h that spread in brackets a stop apart; held to the brackets' range). Then
// g and b: screened on the bootstrap's field (SearchFrame::search), and the fixed-point loop from there
// (SearchFrame::fixed_point), both with E held and no pull of E toward a centre; the loop ranks its steps on a* and b*
// alone and stops past the score's minimum (SearchFrame::set_colour_score). Every render goes through
// bracket_profile_at(t). The result's target_idx is the bracket nearest t, out.synthesized_prof holds the scene's
// profile at t on return (scene_profile_at: with the shade's grey, which the search did not see and the fits after it
// do), leaving bundle untouched; out also carries its params (E, g, b, shoulder), the loop's best step's field and
// print_exposure px. On white light the curve fit after it holds E (fit_curves.cc), and the CLUT fit shrinks its
// colour part at kClutFitColourPriorAtPrint. stats: the frame's statistics taken already on frame at opts.crop_ratio
// and engine's grid (the print's search's, search_print_continuous), or null. False (said) on a bundle with fewer than
// two brackets, a profile that cannot be mixed, or a failed inference.
bool search_scene_at_print(const ProfileBundle& bundle, DinoV3Engine& engine, const negicc::RgbView& frame,
                           double scan_shutter_s, double scan_iso, const ParamSearchOptions& opts,
                           const PrintExposure& px, const FrameStats* stats, ParamSearchResult& out);
// The balance of a scene held at the print's exposure, searched again with another E held (--brightness on such a
// scene): res is search_scene_at_print's result on this bundle and frame. Because bundle is never mutated,
// search_scene_at_print runs directly at res's A and t, with res's bootstrap spread and E e (the result's units, as -E
// gives it), on res's frame statistics: out is its result, with out.synthesized_prof holding the scene's profile at t.
// False (said) when res was not held at the print's exposure, and as search_scene_at_print.
bool search_scene_balance_at(const ProfileBundle& bundle, DinoV3Engine& engine, const negicc::RgbView& frame,
                             double scan_shutter_s, double scan_iso, const ParamSearchOptions& opts,
                             const ParamSearchResult& res, float e, ParamSearchResult& out);

// ---- Fitted G/B input curves (the input curves part of negicc.h) -------------------------------------------

// Composes the G and B input tables of prof with curves, in place (its own tables, then rebound), so every copy of
// the bracket's profile (the search's renders, the grey point, the export) is the combined profile. No curves: no
// change.
void apply_input_curves(ParsedFilmProfile& prof, const negicc::InputCurves& curves);
// The same from base's (un-curved) G and B input tables into prof's: curves applied again at another anchor replace
// the earlier composition instead of composing on top of it. No curves: prof gets base's tables back.
void apply_input_curves(ParsedFilmProfile& prof, const ParsedFilmProfile& base, const negicc::InputCurves& curves);

// curves (anchored at from = {E, g, b}) re-anchored at to = {E, g, b} on frame, for the knobs, which move E, g and b
// after the curves were fitted or recorded: ref, u_med and u_lo moved by what the frame's film base and grid move
// between anchor_curves at from and at to, so with to == from the result is curves unchanged, bit for bit. frame,
// scan_shutter_s, scan_iso and opts (its film base and crop) as run_curve_fit took them; engine gives
// the grid's size only (it need not be loaded). Where the re-anchored curves leave the shape over the bracket's input
// table (active_prof when given, else bundle.targets[target_idx].film_prof.data; curve_shape_ok at max_dev_stops), each
// channel's a and k are scaled down by the largest factor that keeps it (scale[0], scale[1]; 1: not needed). False
// (reported) on a bundle with a crosstalk matrix or a bad bracket.
bool reanchor_input_curves(const ProfileBundle& bundle, const DinoV3Engine& engine, int target_idx,
                           const negicc::RgbView& frame, double scan_shutter_s, double scan_iso,
                           const ParamSearchOptions& opts, const negicc::InputCurves& curves, const float from[3],
                           const float to[3], float max_dev_stops, negicc::InputCurves& out, float scale[2],
                           const ProfileData* active_prof = nullptr);

// The plausible range of Auto's grid median L* (the lightness the curve fit keeps): outside it the intent failed (a
// render nearly black or blown out, as when the frame holds rebate or holder), and the fit does not chase it.
constexpr float kIntentMinL = 18.0f;
constexpr float kIntentMaxL = 85.0f;

// What run_curve_fit did.
struct CurveFitResult {
  // The joint fit of the last pass: its curves (with ref and u_med), g, b and E, its data losses, evaluations, grid
  // renders for E and steps, whether it settled, and its never-greener guard.
  negicc::JointCurveFit fit;
  ConversionParams params_before; // the search's parameters (E in this frame's units, as ParamSearchResult::params)
  ConversionParams params;        // the result: E re-metered on the combined profile, the fit's g and b (frame units)
  float target_median_L = 0.0f;   // Auto's grid median L* (the re-meter's target), on the export's render at Auto's
  float median_L = 0.0f;          // the grid median L* at params on the combined profile, on the export's render
  // The export's render: its encoding and roll-off (only the sRGB encoding applies one; 1 otherwise).
  int encoding = negicc::ENCODE_SRGB;  // OutputEncoding
  float x_hi_auto = 1.0f;         // the export's roll-off at Auto's parameters on the bracket's profile
  float x_hi_fit = 1.0f;          // the roll-off the last fit pass ran with (the first runs with x_hi_auto)
  int fit_passes = 0;             // fits run: one, and again while the result's roll-off moved (at most three)
  // The roll-off at params on the combined profile (and its q995): measured as the export measures it (only for the
  // sRGB encoding: rolloff_measured), so the export reuses it with no knobs instead of measuring it again.
  float x_hi = 1.0f, x_hi_q995 = 0.0f;
  bool rolloff_measured = false;
  int remeter_passes = 0;         // re-meter and roll-off alternations, over every re-meter (the shape rounds re-meter)
  bool remeter_converged = false; // the roll-off of the last pass equals the one its re-meter ran with
  double loss_export = 0.0;       // the intent loss at params on the combined profile, on the export's render
  // G's and B's a and k scaled by these to keep the shape at the export's anchor (1: not needed; 0: dropped), and the
  // smaller of the two.
  float shape_scale_ch[2] = {1.0f, 1.0f};
  float shape_scale = 1.0f;
  // Why the fit fell back to Auto's result with no curves, or null when it did not: "cells" (fewer than 8 grid cells in
  // range, so no fit ran), "start" (Auto's start could not keep target_L within the E bounds, so no fit ran; the
  // re-meter still runs on Auto's values), "shape" (still past the shape after three rounds of scaling), "clip" (E
  // would leave [e_lo, e_hi] to keep Auto's median L*), "intent_lightness" (Auto's grid median L* outside
  // [kIntentMinL, kIntentMaxL]: the intent failed, and E is re-metered so the grid's median L* is the nearer end of
  // that range instead of kept at Auto's), or an opt-in uncalibrated-RGB safety guard ("clip_guard", "loss", or
  // "intent_ab").
  const char* fallback = nullptr;
  bool intent_lightness_failed = false;
  // On "intent_lightness": the L* E was re-metered to, whether the re-meter stopped at a bound of E before reaching
  // it, and whether E moved from Auto's.
  float fallback_target_L = 0.0f;
  bool fallback_clipped = false, fallback_e_moved = false;
  // Grid cells the fit left out on a fallback crop (ParamSearchOptions::fallback_crop), of the grid's cells.
  int cells_excluded = 0, cells_total = 0;
  // The bounds of E for the fit and the re-meter: the bracket's calibrated range widened to hold Auto's E.
  float e_lo = 0.0f, e_hi = 0.0f;
  // The search's intent field was predicted again at its final parameters (the pullback or the clip fallback moved
  // them after its preview), and the fit scored against that one: its a* and b*, with L* held to the frame's
  // lightness target.
  bool intent_repredicted = false;
  // The fit's options as it ran (the sidecar records them).
  negicc::CurveFitOptions options;
  // The loss's lightness and colour parts on the export's render: Auto's result on the bracket's profile, the fit's
  // result at its own E, and the result on the combined profile; and the time the fit, re-meter and checks took.
  negicc::LossParts parts_auto, parts_fit, parts_export;  // parts_fit: after the (last) fit, at fit.e
  negicc::NeutralStats neutral_auto, neutral_export;
  // The fit had scene-neutral anchors (the neutral head's p with some evidence); without them the anchors hold Auto's
  // colour and only the intent field moves the overall a*.
  bool neutral_anchors = false;
  // Whose p the guard (fit.guard) weighted by: "search" (the search's chosen preview) or "refit" (predicted again at
  // the search's final parameters, intent_repredicted).
  const char* guard_p_source = "search";
  // The tone stage's plan.
  ToneStagePlan tone;
  // The synthesized profile after composing the fitted input curves (and the CLUT fit when requested), leaving the
  // bundle's own brackets immutable.
  std::shared_ptr<const ParsedFilmProfile> fitted_prof;
  double time_ms = 0.0;
};

// The curve fit on plain data: what run_curve_fit does after the frame and its intent field are known,
// for callers with their own frame and search (the companion application). Every pointer is the caller's and
// outlives the call.
struct CurveFitData {
  const negicc::ProfileData* prof = nullptr;  // the bracket's own profile (un-curved tables)
  const float* merged = nullptr;              // the 3x3 input matrix before the gains, E in the frame's units
  const uint16_t* grid = nullptr;             // n cells of 16-bit camera-linear RGB (the frame's statistics grid)
  int n = 0, grid_w = 0;                      // cells, and the grid's width (the cells' 4 x 4 blocks)
  // The film base the conversion uses, in the grid's units; without one the brightest grid cell per channel.
  bool has_film_base = false;
  float film_base[3] = {0.0f, 0.0f, 0.0f};
  // The frame is the whole image, not a detected frame (cells at the film base's level or holder-dark are left
  // out), and whether its base was read from the rebate.
  bool fallback_crop = false, film_base_is_rebate = false;
  // The intent field (n x 3 each) and the neutral head's p per cell (n values, or empty when the head did not run),
  // of a preview at (e, g, b) on the bracket's profile.
  std::vector<float> mu, sigma, neutral_p;
  float e = 1.0f, g = 1.0f, b = 1.0f;         // the search's result
  float e_range_lo = 0.0f, e_range_hi = 0.0f; // the bracket's calibrated range of E (0: unknown)
  int pin_mask = 0;                           // PIN_E | PIN_G | PIN_B the caller holds
  bool verbose = false;
  int encoding = negicc::ENCODE_SRGB;         // the export's (the roll-off applies to sRGB only)
  // The scene at the print's exposure between two brackets (PrintExposure lo, hi and w; null: none): prof is the
  // profile at t, whose table holds the two brackets' outputs mixed in light within its interpolation; the fit renders
  // its cells through the mix itself, (1 - mix_w) lo + mix_w hi.
  const negicc::ProfileData* mix[2] = {nullptr, nullptr};
  double mix_w = 0.0;
};
// The export's roll-off x_hi (and its 99.5% point) at (e, g, b) on the bracket's tables composed with curves
// (combined holds them composed; curves inactive: the bracket's own), measured as the caller's conversion measures it.
using CurveFitRolloff = std::function<float(const negicc::ProfileData& combined, const negicc::InputCurves& curves,
                                            float e, float g, float b, float* q995)>;
// Steps 1 and 2 of run_curve_fit below and its record: out.fit.curves anchored at out.params, which the caller
// composes into its profile (apply_input_curves, or compose_input_table per channel). out.params_before, out.tone and
// out.time_ms are the caller's. False (reported) when the data do not fit together.
bool fit_scene_curves(const CurveFitData& data, const negicc::CurveFitOptions& fit_opts,
                      const CurveFitRolloff& rolloff, CurveFitResult& out);

// The station's ConversionSession.set_fit_curves on the bracket a finished search chose (res), for white-light
// bundles, on the same frame as the search (the SceneCurveFit steps in fit_curves.cc):
//   0. prepare: the search's intent field (predicted again at the search's final parameters when the pullback or the
//      clip fallback moved them after its preview), the cells the fit uses (a fallback crop leaves out cells at the
//      film base's level or holder-dark), Auto's render and grid median L*, E's bounds (the bracket's calibrated range
//      widened to hold Auto's E) and the scene-neutral anchors (JointCurveModel::set_scene_neutral);
//   1. the joint fit (negicc::fit_input_curves_joint): g, b, a_G and a_B in one Levenberg-Marquardt solve on the
//      anchors' balance and the intent field's overall a* (the evidence shrinkage inside the residuals), each
//      candidate at the E that keeps Auto's grid median L*, and the never-greener guard checked on the result; its
//      curves anchored (ref, u_med) on the film base (the one opts gives, else the brightest grid cell per channel) at
//      its own E, g, b;
//   2. E re-metered on the real combined tables around the fit's E, so the grid's median L* at the fitted g and b
//      equals Auto's (no DINOv3 pass), each channel's curve scaled down where its shape fails at the re-metered
//      anchor; when the re-metered E leaves the bounds, or the shape still fails, Auto's own result with no curves
//      (CurveFitResult::fallback). Steps 1 and 2 repeat (up to three fits) while the re-metered roll-off differs
//      from the one the fit ran with;
//   3. a copy of the active profile composed with the curves (and optional CLUT fit), returned in out.fitted_prof
//      (leaving bundle untouched);
//   4. record: the export's parameters, losses and neutral statistics, and with tone_head the tone stage's plan
//      (ToneStagePlan: the heads' predictions and the final render's preview) for the conversion to solve and apply
//      to the final image.
// Every step renders the grid as the export renders it (encoding: the export's OutputEncoding, ENCODE_SRGB or
// ENCODE_SRGB_LINEAR, which is what the fit models), with the roll-off measured as the export measures it.
// False (reported) on a bundle with a crosstalk matrix, a search without an intent field, or a failed inference.
bool run_curve_fit(const ProfileBundle& bundle, DinoV3Engine& engine, const negicc::RgbView& frame,
                   double scan_shutter_s, double scan_iso, const ParamSearchOptions& opts,
                   const ParamSearchResult& res, const negicc::CurveFitOptions& fit_opts,
                   int encoding, const ToneHead* tone_head, CurveFitResult& out,
                   ClutFitResult* clut_fit = nullptr, bool clut_fit_keeps_outside = false);
// With clut_fit (--fit_clut), between steps 3 and 4: the CLUT fit on the picture the curves make, composed into the
// synthesized profile's table (scene_clut_fit_at, for an output that keeps what lies outside sRGB with
// clut_fit_keeps_outside), s from the search's result before the fit and q (the neutral head's p^2 on the fit's cells)
// where the fit made curves. On a result held at the print's exposure (res.print_exposure, search_scene_at_print) E is
// held (PIN_E): the fit neither solves it nor re-meters it, and the CLUT fit's colour part is shrunk at
// kClutFitColourPriorAtPrint (white light; the curve fit is white light's).

// The CLUT fit on a scene picture with no curve fit (TriLED, --fit_curves off): on the search's result res at the
// roll-off x_hi, s and the render from the same preview, no q; composed into a copy of the active profile for the
// export's picture (encoding, the shoulder x_hi; keeps_outside as scene_clut_fit_at's) and returned in
// out.fitted_prof without mutating bundle. False (said) on a bad bracket, a field that does not match, or no cell.
bool run_scene_clut_fit(const ProfileBundle& bundle, DinoV3Engine& engine, const negicc::RgbView& frame,
                        double scan_shutter_s, double scan_iso, const ParamSearchOptions& opts,
                        const ParamSearchResult& res, int encoding, float x_hi, ClutFitResult& out,
                        bool keeps_outside = false);
// The CLUT fit m built from cells (as recorded, with the field mu and sigma) and composed into prof's table for the
// picture shown with the shoulder x_hi in encoding, on an output that keeps what lies outside sRGB or not
// (keeps_outside; ClutFit::apply_linear_srgb). False (said) when it has no cell or prof no table to take it.
bool compose_clut_fit(const ClutFitCells& cells, const float* mu, const float* sigma, float x_hi, int encoding,
                      bool keeps_outside, ParsedFilmProfile& prof, ClutFit& m);
// The CLUT fit on a scene picture, composed into prof's table (run_curve_fit's and run_scene_clut_fit's; fit_clut.cc)
// and stored on out.fitted_prof, its colour part shrunk at colour_prior cells (ClutFitCells::colour_prior; both
// callers give kClutFitColourPriorAtPrint on a white-light result held at the print's exposure,
// ParamSearchResult::print_exposure). keeps_outside: the output keeps what lies outside sRGB (-P clay, -P large, an ICC
// profile; ClutFit::apply_linear_srgb), recorded in out.
bool scene_clut_fit_at(SearchFrame& fr, ParsedFilmProfile& prof, const std::vector<double>& cells0,
                       const ConversionParams& p1, const std::vector<float>& mu_in, const std::vector<float>& sigma_in,
                       const std::vector<double>& q, int encoding, Clock::time_point t0, ClutFitResult& out,
                       double colour_prior = kClutFitPrior, bool keeps_outside = false);

}  // namespace negicc

#endif  // NEGICC_SCENE_SEARCH_H
