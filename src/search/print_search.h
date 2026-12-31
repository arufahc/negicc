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

// The print's search: its film base floor and its continuous search of A, g and b (negicc.h includes it).

#ifndef NEGICC_PRINT_SEARCH_H
#define NEGICC_PRINT_SEARCH_H

#include <cmath>
#include <functional>
#include <memory>
#include <vector>

#include "search/dinov3_engine.h"
#include "print/print_icc.h"
#include "profiles/profile_bundle.h"
#include "preprocess/rgb_view.h"
#include "search/scene_search.h"
#include "search/search_common.h"

namespace negicc {

// A stop of exposure in density, log10 2: the print search's unit of A.
inline const double kStopDensity = std::log10(2.0);

// The print's search (--print with Auto on a bundle with grey_balance_curves, either light): the print searched with
// its mid grey A as a continuous variable in place of the bracket (print_icc.cc PrintContinuum), E held at 1 in
// the search's reference units (the negative's own density above base, as the brackets were measured): A0 metered once
// (the A at which the frame's log-average cell prints at L* 50, as the scene's search meters a bracket; with
// ParamSearchOptions::fallback_crop set for this search, the A at which the quantile seed of the inner crop's samples
// reads no stops, quantile_exposure_stops, the holder's samples and those at the film base's level left out); the
// lightness target from the render at A0 (or the mean field at A0 - boot_h, A0, A0 + boot_h when boot_h > 0), held; g
// and b screened at A0 on the optimiser's wide grids; then the fixed point over (A, g, b): each step renders the print
// at its A, measures the optimiser's correction, predicts a* b* (L* is the lightness target) and solves A (bracketed
// by steps of 0.1 APD downhill from the current A, then golden section to 0.001, each A with g and b by the
// optimiser, E pinned). The scene loop's thresholds stop it (A counted in stops, dA / log10 2); a solved move within
// TOL_PARAM is not taken. The step kept is the lowest-residual one among the visited steps whose share of the inner
// crop clipped at either end (a channel black-clipped plus a channel white-clipped, from one clip pass per step) is
// within kToneClipAllowance of the least visited. No tournament, no bracket fallback, no highlight pullback. On white
// light with ContinuousPrint::fit_curves the print's own curve fit follows at the step kept (fit_print_curves), and
// the result is the fitted print.
// ParamSearchResult::target_idx is the bracket whose A_mid is nearest A.
// Pixels a stop or more brighter than the estimated film base cannot be film (bare light beside the strip,
// sprocket holes, or a base read far too dark). When a majority of the inner crop is film below this level,
// print_floor_factor leaves those pixels out so bare light in a manual --roi does not raise the print's base.
inline constexpr float kPrintFloorBareLight = 2.0f;

// Diagnostics optionally returned by print_floor_factor and raise_base_to_print_floor.
struct PrintFloorInfo {
  float raw_factor = 1.0f;          // kBasePercentile factor before excluding bare-light pixels
  float bare_light_share = 0.0f;    // share of sampled inner-crop pixels >= kPrintFloorBareLight (0..1)
  bool bare_light_excluded = false; // true when bare-light pixels were left out of the returned factor
};

// The print's film base held no darker than the picture's thinnest film, for a base that is not a capture (the
// scan's rebate or statistics, or the bundle's): a base darker than the thinnest film would push thin film past the
// knee and cut the print's shadows. The factor β = max(1, the largest over the three channels of the inner crop's
// kBasePercentile point of (X v)_c / fb_c) (DESIGN.md 5.8, "Film base floor for prints"), v a pixel of the frame, X
// the bundle's crosstalk matrix and fb the base in the conversion's film base space (fb_c reads n0 at the print's
// E). When β >= kPrintFloorBareLight and more than half of the sampled pixels lie below kPrintFloorBareLight in every
// positive-base channel, pixels at or above kPrintFloorBareLight are excluded as bare light and β is taken over the
// film pixels alone. The base the print takes is fb β, its colour kept; on a base already raised β is 1. Every 4th
// pixel each way.
float print_floor_factor(const ProfileBundle& bundle, const negicc::RgbView& frame, float crop_ratio,
                         const double fb[3], PrintFloorInfo* info = nullptr);
// The base a print takes when the film base is not a capture: found (the scan's rebate or statistics), or null for none
// found, when the bundle's base is taken, scaled once by the exposures (the scan's over its base capture's) as the
// conversion takes it. Bare-light exclusion applies only when found is non-null (a base measured from this scan); when
// found is null, the unfiltered kBasePercentile floor is kept so brighter-exposed scans on the bundle's nominal base
// never clip thin-film shadows. Writes the base before the floor (base_in) and after it (base_out, base_in times β) at
// the scan's exposure, in the conversion's film base space, and returns β.
float raise_base_to_print_floor(const ProfileBundle& bundle, const negicc::RgbView& frame, float crop_ratio,
                                const double* found, double scan_shutter_s, double scan_iso, double base_in[3],
                                double base_out[3], PrintFloorInfo* info = nullptr);

struct ContinuousPrint {
  // The print's input tables at A with the gains (r, g, b) in them, after the knee (null: none), as the conversion
  // renders the print (print_icc.cc PrintContinuum::trc_at).
  std::function<void(double a, const double gains[3], std::vector<float> trc[3])> trc_at;
  double a_lo = 0.0, a_hi = 0.0;     // the range A is searched in
  std::vector<double> a_mid;         // per bundle.targets
  double boot_h = 0.0;               // printing-exposure spread of the bootstrap (0: single render at A0)
  bool gains_held = false;           // g and b held at 1, only A searched (PrintMaterial::gains_held)
  // The print itself (continuous_print sets it): the print's own curve fit renders its cells through it.
  const PrintContinuum* continuum = nullptr;
  // The print's own curve fit after the search (white light, not on a material whose gains are held; fit_print_curves),
  // with the scene fit's objective and options.
  bool fit_curves = false;
  CurveFitOptions curve_fit_options;
  // The CLUT fit after it (--fit_clut; fit_clut.h ClutFit), composed into the print's table.
  bool fit_clut = false;
  // Given as --fit_clut on: a frame with no usable cell is an error (auto: the print without the CLUT fit, a warning).
  bool fit_clut_required = false;
};
struct ContinuousPrintResult {
  double a = 0.0, a0 = 0.0;
  int steps = 0;
  bool converged = false;
  float above_knee = 0.0f;           // the share of the inner crop above the knee at the bootstrap (the search's E,
                                     // g = b = 1)
  // At the final settings, per channel (the gains are in the print's curves, after the knee, so this is at E alone):
  // the share of the inner crop past the knee (input above 0.95, 0.054 density thinner than the base) and past the cut
  // (above 1.1227, where the knee's tanh reaches its cap of 0.9999: 0.126 density thinner), where the picture keeps no
  // detail.
  float past_knee[3] = {0.0f, 0.0f, 0.0f}, past_cut[3] = {0.0f, 0.0f, 0.0f};
  float target_mean_l = 0.0f;        // the mean L* of the lightness target it held
  float above_white[3] = {0, 0, 0};   // the share of the inner crop with the channel above 1.002 (linear) at the
                                      // result: cut
  float at_white[3] = {0, 0, 0};      // the share with the channel at 0.999 or more: the paper's white and above
  bool a0_at_range_end = false;      // A0's bisection ended at an end of the range
  // The last move the loop solved: |dA| in stops, |dg|, |db|. Stopped by "parameters", it is the move left untaken.
  float last_move[3] = {0, 0, 0};
  const char* stopped_by = "steps";   // "parameters" (the move within TOL_PARAM, not taken), "residual" (its change
                                      // within TOL_REL_ERR), "steps"
  bool gains_held = false;            // g and b were held at 1 (ContinuousPrint::gains_held)
  // The print's own curve fit (ContinuousPrint::fit_curves): what it did (null: it did not run) and its curves, which
  // the result's A, g and b print with (inactive: none, also on a fallback, where the result is the search's).
  std::shared_ptr<CurveFitResult> fit;
  PrintSceneCurve curve;
  // The CLUT fit (ContinuousPrint::fit_clut; null: it did not run): its cells as recorded, the field it was built
  // with (n x 3, as recorded), and the print's table with it composed (the print profile's cLUT), which the result's
  // A, g and b print with. clut_fit_ms: its time, the cells and the table.
  std::shared_ptr<ClutFitCells> clut_fit_cells;
  std::vector<float> clut_fit_mu, clut_fit_sigma;
  std::vector<float> clut_fit_table;
  double clut_fit_ms = 0.0;
};
// One print material's search: print_base is a print profile of the bundle (its table and output curves; its input
// curves are rewritten at each A, with g and b in them for every render and optimiser pass, the matrix at E alone, as
// the conversion renders it), in its continuum; the search writes out and res. Each outlives the search.
struct PrintMaterialSearch {
  const ParsedFilmProfile* print_base = nullptr;
  const ContinuousPrint* in = nullptr;
  ParamSearchResult* out = nullptr;
  ContinuousPrintResult* res = nullptr;
};
// The print's search on one frame, on one print material (a picture's print, or a density output's).
bool search_print_continuous(const ProfileBundle& bundle, const PrintMaterialSearch& print,
                             DinoV3Engine& engine, const negicc::RgbView& frame, double scan_shutter_s,
                             double scan_iso, const ParamSearchOptions& opts);
// The scene picture at a print's exposure (DESIGN.md 4.2), on either light: the print's own search on the frame
// (search_print_continuous on print, which makes no print picture: print.out and print.res hold it), print_opts its
// options (the base the print takes, raise_base_to_print_floor), its curve fit included where print.in asks for it,
// since that fit moves A; its A placed between the brackets by the print's own A_mid (print_exposure_position, on
// print.in's a_mid); then the scene held there with its own g and b (search_scene_at_print, scene_opts the scene's own,
// on the print search's frame statistics) into out. With a bracket given (scene_opts.pin_target, --target alone) the
// scene is held on that bracket, at the E that puts A at its A_mid (print_exposure_at_bracket). Brackets whose A_mid
// do not rise give A no place, and a given bracket without an A_mid gives it no exposure: the
// scene's own search runs (search_conversion_params), said, and out.print_exposure stays null. False when a search
// fails.
bool search_scene_at_print_search(const ProfileBundle& bundle, const PrintMaterialSearch& print, DinoV3Engine& engine,
                                  const negicc::RgbView& frame, double scan_shutter_s, double scan_iso,
                                  const ParamSearchOptions& print_opts, const ParamSearchOptions& scene_opts,
                                  ParamSearchResult& out);
// The bracket that names a print at mid grey a: the one whose own A_mid is nearest a (the first of equals, in the
// bundle's order). The search names its result's this way, and a print the knobs moved is named by its moved A.
int nearest_bracket(const std::vector<double>& a_mid, double a);

// Linear display threshold for the paper's white (at_white in measure_print_white and the print curve fit's clip guard).
constexpr float kPrintAtWhiteLin = 0.999f;

// The white-light print's own curve fit (DESIGN.md 5.5) on plain data: the print's search's step kept, its grid, and
// its intent field and the neutral head's p on that step's render, all held. Every pointer is the caller's.
struct PrintCurveFitData {
  const PrintContinuum* continuum = nullptr;  // the print, its curves rewritten at each A (its own curves unused)
  const ProfileData* prof = nullptr;        // the print profile: its table and output curves
  const float* merged = nullptr;              // the search's matrix (white light: M_frame, E = 1)
  const uint16_t* grid = nullptr;             // n cells of 16-bit camera-linear RGB (the frame's statistics grid)
  int n = 0, grid_w = 0;
  bool has_film_base = false;                 // the film base the search used (the grid's units); else the brightest
  float film_base[3] = {0.0f, 0.0f, 0.0f};    // grid cell per channel
  bool fallback_crop = false, film_base_is_rebate = false;   // as CurveFitData
  std::vector<float> mu, sigma, neutral_p;    // the step kept's field (n x 3, L* held) and p (n, or empty: no head)
  double a = 0.0, a_lo = 0.0, a_hi = 0.0;     // the step kept's A and the range A is searched in
  float g = 1.0f, b = 1.0f;                   // the step kept's gains
  int encoding = negicc::ENCODE_SRGB;         // recorded only: the print keeps no roll-off
  bool verbose = false;
  // Optional frame, inner crop and renderer for the clip guard (CurveFitOptions::max_clip_increase). When frame is
  // valid, the guard measures the inner crop's pixel shares at the step kept and at the fitted print (per channel at
  // kPrintAtWhiteLin, as measure_print_white counts at_white, and any-channel black clipping); otherwise it falls back
  // to the fit grid's cells.
  const negicc::RgbView* frame = nullptr;
  InnerCrop crop{};
  PreviewRenderer* renderer = nullptr;
};
// The print's own fit:
//   1. g, b and the G and B slopes a_G, a_B (k = 0, held past the densest cell: InputCurves::hold) in one
//      Levenberg-Marquardt solve (the scene fit's solver, constants and bounds: CurveFitOptions), each candidate at the
//      A that keeps the grid's median L* at the step kept's, its cells rendered through the print's own tables at A, g
//      and b with the curves on the light signal (PrintContinuum::value_at), the matrix at E = 1; the residuals the scene
//      fit's (DESIGN.md 4.3): the neutral head's cells grey at every lightness, the intent field a second opinion on
//      the overall magenta-green balance, shrunk by the evidence;
//   2. A re-metered on the print's real tables so the grid's median L* is the step kept's again;
//   3. a fit that found too few cells or no feasible point, failed the curves' shape, whose A would leave
//      [a_lo, a_hi], or tripped an opt-in uncalibrated-RGB safety guard falls back: out.fallback says why ("cells",
//      "start", "shape", "clip", "clip_guard", "loss" or "intent_ab"), curve is inactive and a, g and b are the step
//      kept's. A fit whose solver stops without settling is kept, as the scene's fit keeps it, and out.fit.converged
//      is false.
// out records it in the scene fit's form: its E slots hold the print's E, 1; A is the print's own record. curve: the
// curves anchored at E 1 and the result's g and b, k = (1, g, b). a, g, b: in the step kept's, out the result's.
bool fit_print_curves(const PrintCurveFitData& d, const negicc::CurveFitOptions& o, CurveFitResult& out,
                      PrintSceneCurve& curve, double& a, float& g, float& b);

// The print's search's view of a print (search_print_continuous): its input tables at A (pc.trc_at), the range of A,
// the brackets' A_mid and gains_held. It refers to pc, which outlives it.
ContinuousPrint continuous_print(const PrintContinuum& pc, bool gains_held);

// The knobs on a print's own profile: the grey the print at (a0, g0, b0) renders as neutral L* 50 is moved by
// brightness_stops (stops of its luminance), tint_a (a*) and warmth_b (b*), by moving A, g and b, E held
// (solve_print_knobs in the search part above, on print.prof with its curves at each A and the gains (1, g, b), A
// within the continuum's a_lo and a_hi, gains_held the print's). A setting changed after the search is a new print:
// the same a0, g0, b0 and knobs solved on it give the knobs on the new table, with no new search. False when the
// print has no profile or the solve fails.
bool solve_print_knobs(const PrintProfile& print, double a0, float g0, float b0, float brightness_stops, float tint_a,
                       float warmth_b, PrintKnobResult& out);

}  // namespace negicc

#endif  // NEGICC_PRINT_SEARCH_H
