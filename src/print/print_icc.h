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

// The print ICC: a frame printed as the picture conversion renders it, at a continuous mid grey (negicc.h
// includes it).

#ifndef NEGICC_PRINT_ICC_H
#define NEGICC_PRINT_ICC_H

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "convert/color_chain.h"
#include "print/print_material.h"
#include "profiles/input_curves.h"
#include "profiles/profile_bundle.h"

namespace negicc {

// ---- The print ICC: a frame printed as the picture conversion renders it --------------------------------------------
//
// With --print and a picture output on a profile bundle, the print's own search runs on the print profile
// (search_print_continuous) and the conversion renders that profile at the search's A: the film printed on the print
// material, shaped as the chart profiles are (RGB -> PCS XYZ D50, a 45^3 table, identity output curves), with
// kPrintTrcPoints (65536) float input curves for rendered conversions and kPrintIccPoints (4096) lut16 input curves in
// the embedded ICC v2 profile written on raw exports without -P. The print ICC is computed here from the material and
// the bundle's film (print_profile); its table serves every bracket, and each bracket's three input curves are:
//
//     in_c(x) = Paper_c((G_c(-log10(unknee(x) / n0)) - A_mid) (1 + t_c))
//
//   G_c       the film's grey balance curve (GreyBalanceCurves): light density in channel c -> APD of the film's grey
//   A_mid     the bracket's mid grey as APD: the green APD of its gs10 (bracket_mid_apd)
//   t_c       the bracket's tilt relative to the curve (DensityBracket::tilt; 0 without grey_relative)
//   Paper_c   0.75 curve_c(aim_c - eta_c alpha_i) / top_c + 0.25 (1 - i / (kPaperAlphaPoints - 1)) on
//             alpha_i = kPaperAlphaStart + kPaperAlphaStep i (-1.5 .. 1.8), eta = P (1, 1, 1) with P the material's
//             print matrix for APD, top_c the channel's largest value; held strictly decreasing on [0, 1]
//             (paper_curve)
//   unknee    the inverse of the soft knee at kKnee the conversion applies before the profile
//
// and the table, at node a: alpha_c = Paper_c^-1(a_c), printing density 0.70 + Q L (psi alpha) with
// psi = M^-1 (1, 1, 1) and Q L = P M, the material's dyes (a table material's table), XYZ under its viewing light
// adapted to D50 (Bradford; none for a paper or a table material) (print_table).
// The print ICC's copyright tag, as spektrafilm's licence asks of a derivative (its author, its source, the licence,
// and that and by whom it was modified).
// The print CLF's description (frame_print_clf in print_clf.cc) gives the same attribution in its own words,
// with the licence at spektrafilm's main branch rather than at this pinned commit.
constexpr const char* kPrintIccCopyright =
    "Tables derived by negicc from spektrafilm's print profile (Andrea Volpato, "
    "https://github.com/andreavolpato/spektrafilm), modified: its curves resampled and its dye spectra computed into "
    "colours. CC BY-SA 4.0, https://github.com/andreavolpato/spektrafilm/blob/"
    "3bb2c2d2801ff68b92019cf1dbcbb133d60832bc/SPEKTRAFILM_LICENSE.txt";
// The same copyright tag for print profiles from Negs (Noah Haasis), prepared with spektrafilm's method (Andrea
// Volpato): both must be credited on derivatives under CC BY-SA 4.0.
constexpr const char* kNegsPrintIccCopyright =
    "Tables derived by negicc from a Negs print profile (Noah Haasis, https://github.com/noahhaasis/negs), prepared "
    "with the method of spektrafilm (Andrea Volpato, https://github.com/andreavolpato/spektrafilm), modified: its "
    "curves resampled and its dye spectra computed into colours. CC BY-SA 4.0, "
    "https://creativecommons.org/licenses/by-sa/4.0/ and "
    "https://github.com/andreavolpato/spektrafilm/blob/main/SPEKTRAFILM_LICENSE.txt";
constexpr int kPrintIccPoints = 4096;
constexpr int kPrintTrcPoints = 65536;
constexpr int kPrintIccCube = 45;
// Paper_c's grid: -1.5 to 1.8 in steps of 0.005, 661 points.
constexpr double kPaperAlphaStart = -1.5, kPaperAlphaStep = 0.005;
constexpr int kPaperAlphaPoints = 661;
using PrintCurves = std::array<std::vector<double>, 3>;

// curve_grey and curve_slopes at a mid grey A (green APD) in place of a bracket's.
void curve_grey_at(const ProfileBundle& bundle, double a, double light[3]);
void curve_slopes_at(const ProfileBundle& bundle, double a, double slopes[3]);
// The print's bracket term at a mid grey A, the one rule for the picture and the CLF: each bracket has its own tilt,
// and between two brackets' A_mid the tilt is interpolated linearly in A, held beyond the end ones, so at a bracket's
// own A_mid it is that bracket's tilt; a bundle with one bracket has that bracket's tilt. a_mid and tilt per bracket,
// in any order; zeros without brackets.
void print_tilt_at(const std::vector<double>& a_mid, const std::vector<std::array<double, 3>>& tilt, double a,
                   double t[3]);
// The same from a bundle's density brackets.
void print_tilt_at(const ProfileBundle& bundle, double a, double t[3]);
// The light densities of the grey balance curve's grey with the bracket's mid grey APD: the bracket's mid grey as the
// curve has it. A print CLF of a bundle with grey_balance_curves, under either light, takes it as the frame's mid grey
// (frame_print).
void curve_grey(const ProfileBundle& bundle, const DensityBracket& bracket, double light[3]);
// The slopes a print CLF takes for the bracket from the curve (DESIGN.md 5.9): with n(A) the light densities of the
// curve's grey at green APD A, gamma_c = sum_j M_cj dn_j/dA at the mid grey (dn_j/dA = 1 / G_j', G_j' a central
// difference of one step of the curve's table), slopes = (gamma_green / gamma_red, 1, gamma_green / gamma_blue).
void curve_slopes(const ProfileBundle& bundle, const DensityBracket& bracket, double slopes[3]);
// Paper_c on kPaperAlphaStart + kPaperAlphaStep i.
PrintCurves paper_curve(const PrintMaterial& m, const double p_apd[9]);
// A white-light print's fitted G and B curves, in the scene fit's form (InputCurves), on the print's light signal
// (DESIGN.md 5.5): on u (unknee(x), before the print's gains) the curves read v = knee(k_c u), map it as the scene's
// combined profile maps its signal (input_curve, anchored at the E, g and b in k), and the print reads
// u' = unknee(v') / k_c. The print's own fit (fit_print_curves) anchors them at its E, 1 on white light, and its g and
// b: k = (1, g, b), so x = log2(v / ref) is the print's light signal in stops below its base at those gains. Red is the
// reference: unchanged. Inactive (the identity) when the curves are (no fit, a fit that fell back, or TriLED).
struct PrintSceneCurve {
  InputCurves curves;
  double k[3] = {1.0, 1.0, 1.0};
  bool active() const { return curves.active(); }
  double apply(int c, double u) const;
};
// A bracket's input curves on x = i / (points - 1), held non-decreasing (with a tiny monotone ramp). gains (r, g, b):
// the print's gains as a density offset after the knee, dL_c = -log10(f_c(unknee(x)) g_c / n0) (null: none); f_c the
// fitted curves (scene, PrintSceneCurve::apply; null or inactive: the identity). points defaults to kPrintIccPoints
// (4096) for ICC v2 mft2 tables; rendered print tables use kPrintTrcPoints (65536).
PrintCurves bracket_print_curves(const GreyBalanceCurves& g, const PrintCurves& paper, double a_mid, double n0,
                                 const double tilt[3], const double gains[3] = nullptr,
                                 const PrintSceneCurve* scene = nullptr, int points = kPrintIccPoints);
// The print's greys held neutral along the tone ramp (DESIGN.md 5.4): a correction of tilted alpha, the table's own
// axes, toward the alpha that prints each grey neutral, its share falling with the colour's chroma.
//   N_c       one curve per channel on Paper_c's alpha grid, solved through the whole print chain: for each grid
//             point alpha_i, the alpha (u_r, u_g, u_b) whose print has the L* that equal alpha (alpha_i, alpha_i,
//             alpha_i) prints uncorrected, and a* = b* = 0 against the paper's white. Newton's method from alpha = 0
//             outward on each side, each step from the last one's solution; the first step that does not meet
//             kNeutralTolerance inside the grid ends that side (the reach), and past it the last reachable step's
//             correction is held. Held non-decreasing by a running maximum. N_c(0) = 0: mid grey does not move.
//             When the solve does not meet mid grey itself, nothing is reachable and N_c is the identity: the
//             material prints uncorrected.
//   k         the correction's share at a colour alpha: 1 where its chroma (its a*b* distance from the uncorrected
//             print of the grey (s, s, s), s = sum grey_weights_c alpha_c) is at most kNeutralChromaFull, 0 from
//             kNeutralChromaNone, linear between; 0 where that chroma is not a finite number.
//   corrected alpha_c = alpha_c + k (N_c(alpha_c) - alpha_c).
// It depends on the material and the bundle's film alone (no A, no frame), so it is computed once per material. A
// colour whose k is 0 prints as uncorrected; a grey (equal alpha) takes the whole correction. A table material is not
// corrected: its table is a look whose greys are its own (print_profile).
constexpr double kNeutralChromaFull = 5.0;    // C*ab: the bound below which a colour counts as near-neutral
constexpr double kNeutralChromaNone = 20.0;   // C*ab: the bound from which a colour counts as saturated
constexpr double kNeutralTolerance = 1e-4;    // the solve's tolerance in L*, a* and b*
constexpr int kNeutralSteps = 50;             // the most Newton steps per grid point
constexpr double kNeutralDifference = 1e-4;   // the Jacobian's finite-difference step, in alpha
constexpr double kNeutralStepLimit = 0.2;     // the largest Newton step in any channel, in alpha
struct PrintNeutral {
  PrintMaterial m;                               // as loaded, after the pre-flash
  double ql[9] = {}, w[3] = {}, white[3] = {};   // Q L, psi = M^-1 (1, 1, 1), the paper's white (print_paper_xyz)
  double grey_weights[3] = {};                   // dL*/dalpha_c of the print's mid grey, summed to 1
  std::array<std::vector<double>, 3> x, y;       // N_c: alpha on Paper_c's grid, and the neutral alpha there
  double reach[2] = {0.0, 0.0};                  // the reachable alpha, shadows and highlights
  std::string not_held;                          // why N_c is the identity (the greys not held neutral); else empty
};
// N_c and the grey weights for a material (p_apd its print matrix for APD, m_apd the bundle's APD matrix). N_c is the
// identity (no correction) when m_apd cannot be inverted, the solve does not meet mid grey, or the print's mid grey has
// no lightness slope.
std::shared_ptr<const PrintNeutral> print_neutral(const PrintMaterial& m, const double p_apd[9],
                                                  const double m_apd[9]);
// The corrected alpha of one colour (alpha: tilted alpha, the table's axes).
void neutral_alpha(const PrintNeutral& nt, const double alpha[3], double out[3]);
// The table: kPrintIccCube^3 XYZ D50, red slowest; empty when a value is not a finite number. neutral: each node's
// alpha corrected by it (neutral_alpha) before it is printed (the print's table); null: the table without it.
std::vector<double> print_table(const PrintMaterial& m, const double p_apd[9], const double m_apd[9],
                                const PrintCurves& paper, const PrintNeutral* neutral = nullptr);
// An ICC v2.4 input profile with tags desc, cprt, wtpt and A2B0 (the curves, the table, identity output curves),
// dated date (year, month, day, hour, minute, second), so the same inputs give the same bytes.
std::vector<uint8_t> write_print_icc(const PrintCurves& curves, const std::vector<double>& table,
                                     const std::string& description, const std::string& copyright,
                                     const std::array<int, 6>& date);
// The date a print ICC computed for a bundle carries: its source file's timestamp (profile_<Key>_<YYYYMMDD>_<HHMMSS>),
// else 2026-01-01 00:00:00.
std::array<int, 6> bundle_date(const ProfileBundle& bundle);
// Multiplies the X, Y and Z of an ICC's A2B0 table (a lut16's) by k[0], k[1] and k[2] in place, each code rounded and
// held at 65535: the print relative to its paper's white in the profile an output embeds. False when it has none.
bool scale_print_icc_table(std::vector<uint8_t>& icc, const double k[3]);
// Writes xyz into an ICC's wtpt tag in place (the media white: the paper's, for a print made relative to its paper).
// False when it has none.
bool set_icc_wtpt(std::vector<uint8_t>& icc, const double xyz[3]);
// The paper's white under the material's viewing light, as the print CLF's XYZ has it: the colour of the print where
// every layer holds its least dye (each curve's lowest value: the base and the layers' fog), the lightest it gets.
void print_paper_xyz(const PrintMaterial& m, double xyz[3]);
// Writes curves into an ICC's A2B0 input tables in place (a lut16 with as many entries). False when it has none.
bool set_print_icc_curves(std::vector<uint8_t>& icc, const PrintCurves& curves);

// The print at a continuous mid grey A (pipeline.cc: the print search): the input curves above with A for
// A_mid and the brackets' tilt at A (print_tilt_at: linear in A between the two neighbouring brackets, held beyond
// the end ones). Rendered print profiles hold float input tables of kPrintTrcPoints (65536) entries (trc_at /
// set_curves_at); embedded ICC v2 mft2 tables hold kPrintIccPoints (4096) entries (curves_at).
struct PrintContinuum {
  GreyBalanceCurves g;
  PrintCurves paper;
  double n0 = 1.0;
  std::vector<double> a_mid;                  // per bundle.targets, in its order
  std::vector<std::array<double, 3>> tilt;    // per bundle.targets
  PrintSceneCurve scene;                      // the print's fitted curves (inactive: none)
  void tilt_at(double a, double t[3]) const;  // print_tilt_at over these brackets
  // Channel c's input curve at the input value v in [0, 1] (not on the table's points), at A with the tilt t
  // (tilt_at(A)), the gain and the curves (null or inactive: none): the value the table's entries sample, before they
  // are held non-decreasing and coded. The print's own fit renders its grid cells with it.
  double value_at(double a, const double t[3], double gain, int c, double v, const PrintSceneCurve* curve) const;
  // gains (r, g, b): the print's gains in its curves, after the knee (null: none).
  PrintCurves curves_at(double a, const double gains[3] = nullptr, int points = kPrintIccPoints) const;
  void set_curves_at(double a, ParsedFilmProfile& prof, const double gains[3] = nullptr,
                     int points = kPrintTrcPoints) const;
  // The float input tables set_curves_at writes into prof.in_trc.
  void trc_at(double a, const double gains[3], std::vector<float> trc[3], int points = kPrintTrcPoints) const;
  // Entries k[c] and k[c] + 1 (k[c] from 0 to points - 2) of each of those tables, the same values, computed
  // alone: out[c][0] and out[c][1].
  void trc_entries_at(double a, const double gains[3], const int k[3], float out[3][2],
                      int points = kPrintTrcPoints) const;
  // Applies the three input tables at A and gains directly to count corrected RGB pixels (bit-identical to apply_trc
  // on trc_at's tables without building all 3 x points entries when the curves are monotone).
  void apply_trc_at(double a, const double gains[3], const Rgb* in, Rgb* out, int count,
                    int points = kPrintTrcPoints) const;
  // Entries k[c] and k[c] + 1 using precomputed running-maximum light signals u_max[c][0..1] (independent of A and
  // gains, computed once by scene_u_max_at for a fixed k[3] when scene.active()). Bit-identical to trc_entries_at.
  void trc_entries_at_u_max(double a, const double gains[3], const int k[3], const double u_max[3][2],
                            float out[3][2], int points = kPrintTrcPoints) const;
  void scene_u_max_at(const int k[3], double u_max[3][2], int points = kPrintTrcPoints) const;
  double a_lo() const;                        // the range A is searched in: the curve's green APD range
  double a_hi() const;
};

// Reusable A-varying TRC evaluator for a fixed (PrintContinuum, gains, points) tuple. When pc.scene is active on G/B
// and Paper_c is non-increasing, precomputes the A-independent running minimum of G_c(dl) once so repeated evaluations
// across A (e.g. fit_print_curves's A bisection and print_a_showing) stay bit-identical to building 3 x points tables
// on every step while touching only the two bracketing knots per input sample.
class PrintTrcEvaluator {
 public:
  PrintTrcEvaluator(const PrintContinuum& pc, const double gains[3] = nullptr, int points = kPrintTrcPoints);
  void apply(double a, const Rgb* in, Rgb* out, int count) const;

 private:
  const PrintContinuum* pc_ = nullptr;
  PrintContinuum pc_plain_;
  double gains_[3] = {1.0, 1.0, 1.0};
  int points_ = kPrintTrcPoints;
  bool paper_falling_[3] = {false, false, false};
  std::vector<double> x_min_[3];
};

// A print on one material with its settings (a built-in id or a spektrafilm print profile's path), as neg_process
// and an interactive caller such as a GUI hold it: the material's one table, made relative to the paper's white, and
// the print at a continuous mid grey A. Every bracket's print profile is this table with that bracket's input curves,
// and every use rewrites the curves at its own A, so one profile serves them all. The print's search
// (search_print_continuous on prof, with continuous_print), its knobs (solve_print_knobs) and its conversion (prof with
// continuum.set_curves_at at A and the gains (1, g, b), the matrix at E alone, no highlight shoulder and no tone stage)
// all read this one table. A new material or a new setting is a new PrintProfile (print_profile): nothing is kept
// between them.
struct PrintProfile {
  PrintContinuum continuum;                    // the print at a continuous A
  // The print profile: the table relative to the paper's white (to_paper_white) and identity output curves; its input
  // curves are the middle bracket's until a use rewrites them.
  ParsedFilmProfile prof;
  // The same profile as an ICC, its table relative to the paper's white and its wtpt the paper's XYZ: what an output
  // embeds, its input curves rewritten at the print's A (set_print_icc_curves).
  std::vector<uint8_t> icc;
  double paper_xyz[3] = {negicc::kPcsWhite[0], negicc::kPcsWhite[1], negicc::kPcsWhite[2]};   // the paper's white
  std::string id, name;
  std::string file, file_sha256;               // a spektrafilm print profile given by its path: path and SHA-256
  // What the table was computed from: the file's path, or "[built-in] " and the kind's built_in_file for the id.
  std::string computed_from;
  std::string value, settings;                 // print_settings_value and print_settings_record
  bool own_greys = false;                      // a table material (PrintMaterial::table_n): its greys are its own
  bool gains_held = false;                     // PrintMaterial::gains_held
  std::shared_ptr<const PrintNeutral> neutral;  // the material's correction of its greys (print_neutral); null for a
                                                // table material, whose greys are its own
};

// The print's table replaced by table (the same size, PCS over kPcsScale as its cLUT holds it; the CLUT fit
// composed into it): in prof, and in the ICC an output embeds, whose codes each move by the node's change. False when
// the sizes differ (nothing changed).
bool set_print_table(PrintProfile& p, const std::vector<float>& table);

// The print on one material, computed from the material with its settings (load_print_material) and the bundle's film:
// the 45^3 table once, its 4096-entry ICC v2 buffer and paper-white scaling (kept identical to the coded lut16 table),
// and prof populated with 65536-entry float input curves at the middle bracket. False with why in err, out unchanged.
bool print_profile(const ProfileBundle& bundle, const PrintChoice& print, PrintProfile& out, std::string& err);

// The A at which film with the light densities d above the base (a grey of the film; gains 1) shows at luminance y
// (the print profile's Y, 1 the paper's white), by bisection over the print's range of A: the print gets darker as A
// rises. p.prof's curves are left at that A. shown (when given) gets the luminance it shows there, and at_end whether
// y lies outside what the range of A shows (A is then at the nearer end). A print of a virtual negative is exposed
// by it (--material virtual: the film's mid grey at L* 50), where a scan's print is exposed by its search.
double print_a_showing(PrintProfile& p, const double d[3], double y, double* shown = nullptr, bool* at_end = nullptr);

// The paper's white is the display's white: a print profile made media-relative, as the ICC defines it (ICC.1:2022
// 6.3.2.2: each of X, Y and Z scaled by the PCS white's over the medium's), as an eye adapted to the paper sees it.
// The node of largest Y in the print's table (PCS XYZ D50 as a lut16 holds it, its code scaled by kPcsScale) is the
// paper's base; each of X, Y and Z of every node is scaled by D50's over the base's, so the base is exactly the
// display's white (its tint is not shown) and no node's Y passes D50's. Another node's X or Z can pass D50's, by a few
// parts in a thousand on the built-in prints, and nothing clamps them; a saturated light colour can also have an sRGB
// channel above 1, which the print, keeping no shoulder, cuts. The print ICC itself stays absolute. paper_xyz gets
// the base. False, with the table and paper_xyz left as they were, when the base has an X, Y or Z not above 0 (no paper
// white to divide by; print_profile refuses such a table).
bool to_paper_white(ParsedFilmProfile& p, double* paper_xyz = nullptr);

// What the print CLF shares with the print ICC (print_icc.cc): a table on start + step i read at x, linear, its end
// values outside it (on_grid), and the APD print matrix of a material for the film of the bundle's density matrices,
// null when it has none (apd_print_matrix).
double on_grid(const std::vector<double>& ys, double start, double step, double x);
const double* apd_print_matrix(const ProfileBundle& bundle, const PrintMaterial& m);

}  // namespace negicc

#endif  // NEGICC_PRINT_ICC_H
