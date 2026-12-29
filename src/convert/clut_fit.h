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

// The CLUT fit (--fit_clut) colour table transform and kernel regression (negicc.h includes it).
// Lives in convert/ below both print/ and search/ so print CLF generation and search composition share it cleanly.

#ifndef NEGICC_CLUT_FIT_H
#define NEGICC_CLUT_FIT_H

#include <memory>
#include <vector>

#include "convert/color_chain.h"

namespace negicc {

// ====================================================================================================================
// The CLUT fit (--fit_clut): the picture's colours moved toward the intent field (DESIGN.md 4.4)
// ====================================================================================================================
//
// After the search (and the curve fit where it runs), each grid cell i has its render r_i (L*, a*, b* through the
// conversion's final tables), the intent field held from the search's step kept (mu_i, sigma_i) and, where the curve
// fit ran, q_i: the neutral head's p^2 on the cells the fit weighs (2 < L* < 92 before the fit), else 0. With the
// weights w = 1 / sigma^2 per channel, the chroma scale s (clut_fit_chroma_scale, on the render before the fit) and
// rbar the w-weighted mean of r, each cell's target in a* and b* is
//
//     t_i = (1 - q_i) (mu_i - r_i + (1 - s') (r_i - rbar)) - q_i r_i,     s' = s held to [0, 1],
//
// so the field's chroma, shrunk about the picture's own mean, is not taken for a colour error, and a cell the head
// finds grey has grey as its target. The CLUT fit is delta(L, a, b) = tone(L) + colour(L, a, b) in a* and b*:
//   tone:   a local-linear Gaussian kernel regression of t over L* (width kClutFitWidthL), weights w, times
//           E / (E + kClutFitPrior), E the kernel's sum over the cells (the effective cell count at that L*);
//   colour: a Gaussian kernel mean over (L*, a*, b*) (widths kClutFitWidthL, kClutFitWidthAb) of what the tone part
//           leaves, t_i - tone(L_i), weights w, shrunk the same way with its own half point (ClutFitCells::
//           colour_prior, kClutFitPrior but on one scene picture), so it falls back to the tone part where the frame
//           has no cell near that colour.
// L* is kept. It is composed into a colour table (clut_fit_profile_table): each node's colour, moved in a* and b*.
constexpr double kClutFitWidthL = 8.0;        // the kernels' width in L*
constexpr double kClutFitWidthAb = 5.0;       // the colour kernel's width in a* and b*
constexpr double kClutFitPrior = 4.0;         // the shrink's half point, in cells: E / (E + 4)
constexpr double kClutFitScaleWidthL = 8.0;   // the tone smoother's width in L* that s is read past
                                              // (clut_fit_chroma_scale)
// The colour part's half point on the white-light scene picture held at the print's exposure
// (search_scene_at_print): a quarter of a cell, E / (E + 0.25), so a colour the frame has even one cell near moves most
// of the way the field asks. The value is stated, not derived, chosen by comparing that scene's pictures; the tone part
// keeps kClutFitPrior, and every other picture (the print, the SP-3000 looks, the RGB-LED scene, at the print's
// exposure too, a scene whose settings are given) keeps kClutFitPrior for both.
constexpr double kClutFitColourPriorAtPrint = 0.25;

// The numbers as the sidecar writes them (printf formats), which the CLUT fit is built from in every run, so a run that
// reuses the sidecar builds the same CLUT fit: the intent field's mu and sigma (intent_field.mu_lab, sigma_lab), the
// cells' L*, a* and b*, the neutral head's q and s.
constexpr const char* kFieldMuFormat = "%.2f";
constexpr const char* kFieldSigmaFormat = "%.4g";
constexpr const char* kClutFitLabFormat = "%.2f";
constexpr const char* kClutFitQFormat = "%.3f";
constexpr const char* kClutFitScaleFormat = "%.6g";
// v printed with fmt and read back.
double as_recorded(double v, const char* fmt);

// The CLUT fit's inputs over the grid's n cells, as the sidecar records them: each cell's render (n x 3 L*, a*, b*; NaN
// in a cell left out), the neutral head's q (n, or empty without it) and s.
struct ClutFitCells {
  int n = 0;
  std::vector<double> lab;
  std::vector<double> q;
  double s = 1.0;
  // The colour part's half point in cells (kClutFitPrior; kClutFitColourPriorAtPrint on the scene at the print's
  // exposure); the tone part's is kClutFitPrior.
  double colour_prior = kClutFitPrior;
};

class ClutFit {
 public:
  // From the cells and the field held (mu, sigma: n x 3, a* and b* read); false (and inactive) when no cell has a
  // positive weight, the cells are fewer than n (lab n x 3, q n or empty), mu or sigma is null, or the numbers pass
  // the range of a double.
  bool build(const ClutFitCells& c, const float* mu, const float* sigma);
  bool active() const { return !L_.empty(); }
  // The move in a* and b* at a colour (L*, a*, b*).
  void delta(double L, double a, double b, double d[2]) const;
  // A linear sRGB colour (unclamped, as a table gives it) moved as the picture shows it: the CLUT fit reads the colour
  // the picture shows (through the ratio-preserving scalar shoulder when shown has one, else each channel held to
  // [0, 1]) and moves that shown colour by D = lin(Lab + delta) - lin(Lab). Without a shoulder, each channel becomes
  // shown[c] + D[c] (falling back to in[c] + D[c] outside [0, 1], or whenever keeps_outside is set and in[c] lies
  // outside [0, 1]). With a shoulder on, the peak M moves through a C1 bijection g that matches f_shoulder up to slope
  // 0.20 and transitions smoothly to asymptotic slope 1 above it (M_out = g^-1(g(M) + M1 - M0)), scaling the moved
  // channels by M_out / M1 (for keeps_outside, negative channels use (in[c] * s0 + D[c]) * scale for continuity at 0;
  // for sRGB-held output, negative channels moving outward stay at in[c] + D[c]). A colour the CLUT fit does not move
  // is returned as it is.
  void apply_linear_srgb(const double in[3], double out[3], const PipelineConfig* shown = nullptr,
                         bool keeps_outside = false) const;
  // What the record shows: the cells used, s as used, rbar and the sum of q.
  int cells() const { return (int)L_.size(); }
  double s_used = 1.0, rbar[2] = {0.0, 0.0}, q_sum = 0.0;
  double colour_prior = kClutFitPrior;   // ClutFitCells::colour_prior as used

 private:
  void tone(double L, double out[2]) const;
  std::vector<double> L_, a_, b_, wa_, wb_, ta_, tb_, ra_, rb_;   // ra_, rb_: t less the tone part
};

// The frame's chroma scale against the field, jointly with a tone curve over L*: s = sum w (mu - S mu)(r - S r) / sum w
// (r - S r)^2 over a* and b*, S the local-linear smoother over L* of width kClutFitScaleWidthL (not shrunk). lab: n x 3
// renders (NaN: left out); mu and sigma n x 3. 1 when there is no chroma to read it from.
double clut_fit_chroma_scale(int n, const double* lab, const float* mu, const float* sigma);

// The CLUT fit composed into a colour table (PCS XYZ D50 nodes, as a profile's cLUT holds them over kPcsScale, with
// identity output curves; p gives its size): every node's colour moved in a* and b* (ClutFit::apply_linear_srgb on
// its linear sRGB, with shown and keeps_outside), held to the table's [0, 1]. The nodes are shared among the program's
// threads (no count of their own); each is computed alone, so the table is the same at any thread count. False (the
// table unchanged) when the profile has no cLUT or output curves that are not the identity.
bool clut_fit_profile_table(const ClutFit& m, const negicc::ProfileData& p, std::vector<float>& clut,
                            const PipelineConfig* shown = nullptr, bool keeps_outside = false);

struct ParsedFilmProfile;

// What a CLUT fit did (--fit_clut), on a print or a scene picture; cells null: it did not run. The cells and the
// field as recorded (the sidecar's fit_clut block and intent_field), the CLUT fit built from them, and on a scene the
// shoulder and encoding of the picture it was composed for (x_hi 1: none, a print's) and whether its output keeps
// what lies outside sRGB (ClutFit::apply_linear_srgb). no_cell: it ran and found no
// usable cell, so nothing was composed (the caller warns under --fit_clut auto, refuses under on).
// fitted_prof: the profile with the CLUT fit composed into its table (null when nothing was composed).
struct ClutFitResult {
  std::shared_ptr<const ClutFitCells> cells;
  bool no_cell = false;
  std::shared_ptr<const ClutFit> clut_fit;
  std::shared_ptr<const ParsedFilmProfile> fitted_prof;
  std::vector<float> mu, sigma;
  float x_hi = 1.0f, q995 = 0.0f;
  int encoding = 0;
  bool keeps_outside = false;
  double ms = 0.0;
};

}  // namespace negicc

#endif  // NEGICC_CLUT_FIT_H
