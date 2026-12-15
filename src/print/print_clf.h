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

// The print of a density file: how a frame prints on a material, and its CLF (negicc.h includes it).

#ifndef NEGICC_PRINT_CLF_H
#define NEGICC_PRINT_CLF_H

#include <cmath>
#include <memory>
#include <string>

#include "print/density.h"
#include "print/print_material.h"

namespace negicc {

// The material as CLF nodes, to follow a Matrix that gives its printing density: Matrix (density -> log exposure) /
// Range / LUT1D (the curve of each layer) / Matrix / LUT3D (dye amounts -> linear sRGB, cube points a side) /
// Exponent (the sRGB curve). The text ends before </ProcessList>; empty when a value is not a finite number. With a
// colour morph (the print's, --fit_clut), the cube carries it after the colours.
std::string print_clf_nodes(const PrintMaterial& m, int curve_points = 4096, int cube = 45,
                            const ColourMorph* morph = nullptr);

// How one frame prints on one print material. Everything is looked up and multiplied; nothing is fitted when a file
// is written. The bundle gives, for the exposure bracket the picture conversion's search chose (without a search, the
// middle one), what the film's chart says of that bracket (DensityBracket), and the print material gives its matrix:
//
//   grey      the frame's mid grey as the measure's density: the bracket's mid grey, denser by log10(E) in every
//             light channel for the exposure E the search found. With the balance (the gains g and b, level
//             included) it prints as the print's mid grey. A bundle with the film's grey balance curve, under
//             either light, takes the curve's grey at the bracket's mid grey APD (curve_grey), as its print ICC does.
//   slopes    they give the film's grey scale equal contrast in the three channels: from the grey balance curve
//             (curve_slopes), else the bracket's own (read only for a bundle without the curve).
//
//     printing density = grey_density + slopes * (to_print * (D + balance - grey))
struct PrintNeutral;   // the print's greys held neutral (below, with print_table)
struct FramePrint {
  std::string id, name;               // the print material
  double to_print[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  std::string to_print_for;           // the film model the matrix is for
  std::string bracket;
  bool searched = false;              // the bracket and exposure come from the search
  double exposure = 1.0;
  double grey[3] = {0, 0, 0};
  double slopes[3] = {1, 1, 1};
  bool from_curve = false;            // grey and slopes are the film's grey balance curve's (curve_grey, curve_slopes)
  // The material's own print search (DensityRecord::print_search): the mid grey A the grey and slopes are taken at,
  // and its gains, which the CLF's balance applies in place of the picture conversion's.
  bool print_searched = false;
  double a = NAN, gain_g = 1.0, gain_b = 1.0;
  bool converged = false;
  int steps = 0;
  double last_move[3] = {0, 0, 0}, above_knee = 0.0;
  double past_knee[3] = {0, 0, 0}, past_cut[3] = {0, 0, 0};   // at E (the matrix at E alone), per channel (shares)
  std::string stopped_by;
  bool gains_held = false;            // the search held g and b at 1 (PrintMaterial::gains_held)
  double a0 = 0.0, target_l = 0.0, above_white[3] = {0, 0, 0}, at_white[3] = {0, 0, 0};   // (PrintSearch)
  bool knobs = false, knobs_limited = false;   // the knobs moved a, gain_g and gain_b from these (PrintSearch)
  double knob_base_a = NAN, knob_base_g = 1.0, knob_base_b = 1.0, knob_grey_lab[3] = {0, 0, 0};
  double knob_given[3] = {0, 0, 0};            // brightness, tint, warmth as given
  double grey_density = 0.70;
  // The material's print matrix for APD, the picture's: with its own print search (print_searched) the CLF carries the
  // film's grey balance curve in two nodes before its first matrix, which takes it through this (frame_print_clf).
  double to_print_apd[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  bool own_greys = false;                       // a table material (PrintMaterial::table_n): its greys are its own
  std::string tables;                           // the CLF's description of its 1D and 3D tables (PrintKind::clf_tables)
  // The material's correction of print greys (print_neutral): with its own print search the CLF carries it as a 3D
  // table on alpha after the grey balance curve (print_curve_nodes). Null: none (a table material, whose greys are its
  // own).
  std::shared_ptr<const PrintNeutral> neutral;
  // The print's own fitted curves (DensityRecord::PrintSearch::scene): with its own print search the CLF's
  // grey balance curve node carries them, on the light signal before the curve (print_curve_nodes). Inactive: none.
  PrintSceneCurve scene;
  // Its colour morph (DensityRecord::PrintSearch::morph; null: none), which the cube of its nodes carries
  // (print_clf_nodes).
  std::shared_ptr<const ColourMorph> morph;
};
// False, with why in err, when the bundle has nothing for the bracket or the material has no matrix for the measure.
bool frame_print(const DensityRecord& rec, const PrintMaterial& material, FramePrint& out, std::string& err);

// A Common LUT Format (CLF, ST 2136-1) transform for one density file and its print material: the file's code values
// (0-1) to the print, as sRGB. With the material's own print search (print_searched), its first nodes carry the film's
// grey balance curve at that search's A, E and gains, then a Matrix to the printing density; otherwise its first node
// is a Matrix for the frame, with the balance (density_balance_offset), the exposure and the slopes of FramePrint.
// nodes is the print material's own (print_clf_nodes). This is the only place the balance, the exposure and the
// slopes are applied. Empty when a matrix it inverts cannot be inverted.
std::string frame_print_clf(const DensityRecord& rec, const FramePrint& print, const std::string& nodes);

struct DensityPrints {
  PrintMaterial material;
  FramePrint frame;
  std::string path;                   // the CLF's; empty with no print
  std::string metadata_json;          // the "print" block of the file's metadata; empty with no print
  std::string error;                  // the material asked for has no CLF, and why: the run fails
};
// The print of one density file: for the print material --print names (none gives no print), how the frame prints on
// it and the CLF to write, named after the whole output as the sidecar is (<output>.clf: a CLF fits one file, its
// code scale, measure and channel factors). One print per density file.
DensityPrints density_prints(const DensityRecord& rec, const std::string& output, const PrintChoice& print);

}  // namespace negicc

#endif  // NEGICC_PRINT_CLF_H
