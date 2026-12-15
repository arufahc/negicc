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

// The colour morph (--fit_clut) on a picture's colour table (negicc.h includes it).

#ifndef NEGICC_FIT_CLUT_H
#define NEGICC_FIT_CLUT_H

#include <memory>
#include <vector>

#include "convert/color_chain.h"

namespace negicc {

// ====================================================================================================================
// The colour morph (--fit_clut): the picture's colours moved toward the intent field (DESIGN.md 4.4)
// ====================================================================================================================
//
// After the search (and the curve fit where it runs), each grid cell i has its render r_i (L*, a*, b* through the
// conversion's final tables), the intent field held from the search's step kept (mu_i, sigma_i) and, where the curve
// fit ran, q_i: the neutral head's p^2 on the cells the fit weighs (2 < L* < 92 before the fit), else 0. With the
// weights w = 1 / sigma^2 per channel, the chroma scale s (morph_chroma_scale, on the render before the fit) and rbar
// the w-weighted mean of r, each cell's target in a* and b* is
//
//     t_i = (1 - q_i) (mu_i - r_i + (1 - s') (r_i - rbar)) - q_i r_i,     s' = s held to [0, 1],
//
// so the field's chroma, shrunk about the picture's own mean, is not taken for a colour error, and a cell the head
// finds grey has grey as its target. The morph is delta(L, a, b) = tone(L) + colour(L, a, b) in a* and b*:
//   tone:   a local-linear Gaussian kernel regression of t over L* (width kMorphWidthL), weights w, times
//           E / (E + kMorphPrior), E the kernel's sum over the cells (the effective cell count at that L*);
//   colour: a Gaussian kernel mean over (L*, a*, b*) (widths kMorphWidthL, kMorphWidthAb) of what the tone part leaves,
//           t_i - tone(L_i), weights w, shrunk the same way, so it falls back to the tone part where the frame has no
//           cell near that colour.
// L* is kept. It is composed into a colour table (morph_profile_table): each node's colour, moved in a* and b*.
constexpr double kMorphWidthL = 8.0;     // the kernels' width in L*
constexpr double kMorphWidthAb = 5.0;    // the colour kernel's width in a* and b*
constexpr double kMorphPrior = 4.0;      // the shrink's half point, in cells: E / (E + 4)
constexpr double kMorphScaleWidthL = 8.0;   // the tone smoother's width in L* that s is read past (morph_chroma_scale)

// The numbers as the sidecar writes them (printf formats), which the morph is built from in every run, so a run that
// reuses the sidecar builds the same morph: the intent field's mu and sigma (intent_field.mu_lab, sigma_lab), the
// cells' L*, a* and b*, the neutral head's q and s.
constexpr const char* kFieldMuFormat = "%.2f";
constexpr const char* kFieldSigmaFormat = "%.4g";
constexpr const char* kMorphLabFormat = "%.2f";
constexpr const char* kMorphQFormat = "%.3f";
constexpr const char* kMorphScaleFormat = "%.6g";
// v printed with fmt and read back.
double as_recorded(double v, const char* fmt);

// The morph's inputs over the grid's n cells, as the sidecar records them: each cell's render (n x 3 L*, a*, b*; NaN in
// a cell left out), the neutral head's q (n, or empty without it) and s.
struct ColourMorphCells {
  int n = 0;
  std::vector<double> lab;
  std::vector<double> q;
  double s = 1.0;
};

class ColourMorph {
 public:
  // From the cells and the field held (mu, sigma: n x 3, a* and b* read); false (and inactive) when no cell has a
  // positive weight.
  bool build(const ColourMorphCells& c, const float* mu, const float* sigma);
  bool active() const { return !L_.empty(); }
  // The move in a* and b* at a colour (L*, a*, b*).
  void delta(double L, double a, double b, double d[2]) const;
  // A linear sRGB colour (unclamped, as a table gives it) moved as the picture shows it: the morph reads the colour
  // the picture shows, each channel held to [0, 1] after the highlight shoulder of shown (null: no shoulder), and
  // moves that shown colour by D = lin(Lab + delta) - lin(Lab). Each channel becomes the value that shows the moved
  // one (through the shoulder's inverse); where the moved value lies beyond what any value shows (below 0, above the
  // shoulder's ceiling), the channel moves by D from where it is, so a wider output keeps what lies outside sRGB. A
  // colour the morph does not move is returned as it is.
  void apply_linear_srgb(const double in[3], double out[3], const PipelineConfig* shown = nullptr) const;
  // What the record shows: the cells used, s as used, rbar and the sum of q.
  int cells() const { return (int)L_.size(); }
  double s_used = 1.0, rbar[2] = {0.0, 0.0}, q_sum = 0.0;

 private:
  void tone(double L, double out[2]) const;
  std::vector<double> L_, a_, b_, wa_, wb_, ta_, tb_, ra_, rb_;   // ra_, rb_: t less the tone part
};

// The frame's chroma scale against the field, jointly with a tone curve over L*: s = sum w (mu - S mu)(r - S r) /
// sum w (r - S r)^2 over a* and b*, S the local-linear smoother over L* of width kMorphScaleWidthL (not shrunk). lab: n
// x 3 renders (NaN: left out); mu and sigma n x 3. 1 when there is no chroma to read it from.
double morph_chroma_scale(int n, const double* lab, const float* mu, const float* sigma);

// The morph composed into a colour table (PCS XYZ D50 nodes, as a profile's cLUT holds them over kPcsScale, with
// identity output curves; p gives its size): every node's colour moved in a* and b* (ColourMorph::apply_linear_srgb on
// its linear sRGB), held to the table's [0, 1]. The nodes are shared among the program's threads (no count of their
// own); each is computed alone, so the table is the same at any thread count. False (the table unchanged) when the
// profile has no cLUT or output curves that are not the identity.
bool morph_profile_table(const ColourMorph& m, const negicc::ProfileData& p, std::vector<float>& clut,
                         const PipelineConfig* shown = nullptr);

// What a colour morph did (--fit_clut), on a print or a scene picture; cells null: it did not run. The cells and the
// field as recorded (the sidecar's fit_clut block and intent_field), the morph built from them, and on a scene the
// shoulder and encoding of the picture it was composed for (x_hi 1: none, a print's). no_cell: it ran and found no
// usable cell, so nothing was composed (the caller warns under --fit_clut auto, refuses under on).
struct ColourMorphResult {
  std::shared_ptr<const ColourMorphCells> cells;
  bool no_cell = false;
  std::shared_ptr<const ColourMorph> morph;
  std::vector<float> mu, sigma;
  float x_hi = 1.0f, q995 = 0.0f;
  int encoding = 0;
  double ms = 0.0;
};

}  // namespace negicc

#endif  // NEGICC_FIT_CLUT_H
