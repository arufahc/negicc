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
// (the A at which the frame's log-average cell prints at L* 50, as the scene's search meters a bracket); the lightness
// target from the mean field of the renders at A0 - boot_h, A0, A0 + boot_h (A0 alone when boot_h is 0), held; g and b
// screened at A0 on the optimiser's wide grids; then the fixed point over (A, g, b): each step renders the print at its
// A, measures the optimiser's correction, predicts a* b* (L* is the lightness target) and solves A (bracketed by steps
// of 0.1 APD downhill from the current A, then golden section to 0.001, each A with g and b by the optimiser, E
// pinned). The scene loop's thresholds stop it (A counted in stops, dA / log10 2). The step kept is the lowest-residual
// one among the visited steps whose share of the inner crop clipped at either end (a channel black-clipped plus a
// channel white-clipped, from one clip pass per step) is within kToneClipAllowance of the least visited. No
// tournament, no bracket fallback, no highlight pullback.
// ParamSearchResult::target_idx is the bracket whose A_mid is nearest A.
// The print's film base held no darker than the picture's thinnest film, for a base that is not a capture (the
// scan's rebate or statistics, or the bundle's): a base darker than the thinnest film would push thin film past the
// knee and cut the print's shadows. The factor β = max(1, the largest over the three channels of the inner crop's
// kBasePercentile point of (X v)_c / fb_c) (DESIGN.md 5.8, "The film base of a print"), v a pixel of the frame, X
// the bundle's crosstalk matrix and fb the base in the conversion's film base space (fb_c reads n0 at the print's
// E). The base the print takes is fb β, its colour kept; on a base already raised β is 1. Every 4th pixel each way.
float print_floor_factor(const ProfileBundle& bundle, const negicc::RgbView& frame, float crop_ratio,
                         const double fb[3]);
// The base a print takes when the film base is not a capture: found (the scan's rebate or statistics), or null for none
// found, when the bundle's base is taken, scaled once by the exposures (the scan's over its base capture's) as the
// conversion takes it. Writes the base before the floor (base_in) and after it (base_out, base_in times β) at the
// scan's exposure, in the conversion's film base space, and returns β.
float raise_base_to_print_floor(const ProfileBundle& bundle, const negicc::RgbView& frame, float crop_ratio,
                                const double* found, double scan_shutter_s, double scan_iso, double base_in[3],
                                double base_out[3]);

struct ContinuousPrint {
  // The print's input tables at A with the gains (r, g, b) in them, after the knee (null: none), as the conversion
  // renders the print (print_icc.cc PrintContinuum::trc_at).
  std::function<void(double a, const double gains[3], std::vector<float> trc[3])> trc_at;
  double a_lo = 0.0, a_hi = 0.0;     // the range A is searched in
  std::vector<double> a_mid;         // per bundle.targets
  double boot_h = kStopDensity / 2;  // half a stop of printing exposure (the bootstrap's spread)
  bool gains_held = false;           // g and b held at 1, only A searched (PrintMaterial::gains_held)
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
  float last_move[3] = {0, 0, 0};    // the last step's move: |dA| in stops, |dg|, |db|
  const char* stopped_by = "steps";   // "parameters" (the move within TOL_PARAM), "residual" (its change within
                                      // TOL_REL_ERR), "steps"
  bool gains_held = false;            // g and b were held at 1 (ContinuousPrint::gains_held)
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
// The bracket that names a print at mid grey a: the one whose own A_mid is nearest a (the first of equals, in the
// bundle's order). The search names its result's this way, and a print the knobs moved is named by its moved A.
int nearest_bracket(const std::vector<double>& a_mid, double a);

// What the print's search record says when it held g and b at 1 (PrintMaterial::gains_held).
constexpr const char* kPrintGainsHeld =
    "held at 1: the material's settings leave g and b without effect on colour, so only A was searched";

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
