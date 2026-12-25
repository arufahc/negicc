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

// The print materials: their settings, their kinds and their loading (negicc.h includes it).

#ifndef NEGICC_PRINT_MATERIAL_H
#define NEGICC_PRINT_MATERIAL_H

#include <array>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "profiles/embedded_data.h"
#include "profiles/profile_bundle.h"

namespace negicc {

// ---- The print of a density file ------------------------------------------------------------------------------------
//
// Beside a density file goes, for each print material --print names, a CLF that prints it: density -> the print
// material's printing density -> its curves and dyes -> sRGB.
//
// A print material (a paper or a print film) and what is computed with it when a density file is written: one
// matrix for the frame, and the print's curves and colour table as CLF nodes.
//
// A print material is a print profile of spektrafilm (https://github.com/andreavolpato/spektrafilm), a JSON file read
// as published: those under 3rd_party/spektrafilm/profiles/ are built in (print_data_files), and --print takes any
// other by its path. The profile gives the curve of each layer, the dye spectra and base, and the layers' spectral
// sensitivity; the rest is computed when it is loaded (load_spektrafilm_print), the print matrix for the film of the
// bundle in use. A profile holds nothing of a film stock, and a film's bundle holds nothing of a print material.
//
// The model, for a log exposure of each layer:
//     dye amounts   delta_c = curve_c(logE_c)                    (linear interpolation, held at the ends)
//     transmittance tau(lambda) = 10^-(sum_c delta_c dye_c(lambda) + base(lambda))
//     XYZ           = sum_lambda tau(lambda) observer(lambda)
// and a printing density pd is exposed as logE = aim - (pd - grey_density), aim the exposure that prints an 18 % grey
// neutral against the paper's white.

// ---- Print settings: the keys a --print value takes, registered per kind of print material --------------------------
//
// A --print value is a material and its settings: --print <material>,<key>=<value>,... Each kind of print material
// declares its keys in one place, its PrintKind; one parser serves every kind (split_print_value, then
// apply_print_settings), and nothing else names a key. --help (print_settings_help), the sidecar's settings
// (print_settings_record) and the cli_equivalent's --print value (print_settings_value) are made from the
// registrations, and the sidecar's used.print.computed_from from its built_in_file. A kind is added by its own source
// file (listed in the Makefile's sources), its declaration here and one entry in print_kinds(), an explicit list:
// negicc is also linked as a static library, which would drop a self-registering static that nothing references. A
// kind's built-in ids must not end in .json or hold a slash or a backslash, which would read as a spektrafilm print
// profile's path (is_print_file).
struct PrintMaterial;
struct PrintKey {
  const char* name;                          // as written in the --print value: "pre_flash"
  bool whole;                                // whole numbers only
  double lo, hi, fallback;                   // the range (inclusive), and the value when it is not given
  const char* help;                          // one line, for --help
  void (*apply)(PrintMaterial&, double);     // what the value does to the material; null: the kind's build reads it
};
struct PrintKind {
  const char* name;                                              // in --help: "spektrafilm print material"
  std::vector<PrintKey> keys;                                    // applied in this order
  // The kind's built-in materials, for the bundle's film: the one whose id is given (none when no material has it), or
  // all of them for an empty id. Only the one asked for is read, so naming a material reads none of the others.
  std::vector<PrintMaterial> (*built_in)(const ProfileBundle*, const std::string& id);
  // The embedded file a built-in material of this id is read from, as the sidecar's used.print.computed_from and the
  // log name it ("[built-in] <file>").
  std::string (*built_in_file)(const std::string& id);
  void (*build)(PrintMaterial&);                                 // after the keys (null: none)
  // What the print ICC and the CLF say of the material's tables: the ICC description's parenthesis ("<bundle> printed
  // on <name> (<source>)"), its copyright tag, and the CLF's description of its 1D and 3D tables.
  const char* source;
  const char* copyright;
  std::string (*clf_tables)(const PrintMaterial&);
};
// The kinds, in the order --print lists their materials (a new kind: its file in the Makefile's sources and one entry
// here; its ids neither end in .json nor hold a slash). The spektrafilm print materials (built in, or a spektrafilm
// print profile given by its path) take pre_flash and the enlarger's filters filter_y, filter_m and filter_c.
const PrintKind& paper_print_kind();
const PrintKind& sp3000_print_kind();   // sp3000_looks.cc: the looks that mimic the SP-3000 look
const std::vector<const PrintKind*>& print_kinds();

// One --print value, as given.
struct PrintChoice {
  std::string material;                                        // a built-in id or a spektrafilm print profile's path
  std::vector<std::pair<std::string, std::string>> given;      // key=value, as written, in order
};
// Splits a --print value. A value that names an existing file is that file, with no settings: one that is_print_file
// reads as a file (the rule load_print_material reads a file by) and that names an existing regular file. Otherwise
// the material is the text before the first comma, and each later comma-separated part is key=value, the value a
// finite number written out in full (not hexadecimal, no leading space). A path that holds a comma therefore takes no
// settings. False with why in err (an empty material, a part without =, an empty key or value, a value that is not a
// number, a path that cannot be looked at for another reason than its absence).
bool split_print_value(const std::string& value, PrintChoice& out, std::string& err);
// The material's settings from a choice: each given key looked up in m.kind's keys, the rest at their fallbacks, into
// m.settings in the kind's key order; then each key's apply and the kind's build. False with why in err, naming the
// material and the key, for a key the material's kind does not take, a value that is not a number (as
// split_print_value reads one), out of its range or not whole where it must be, or a key given twice; m is then not
// changed.
bool apply_print_settings(const PrintChoice& choice, PrintMaterial& m, std::string& err);
// The print material a choice names (a built-in one of any kind by id, else a spektrafilm print profile by its path,
// for the bundle's film), with its settings applied. False with why in err. file_sha256: for a profile given by its
// path, the SHA-256 of the text it was loaded from (the file is read once); empty for a built-in material.
bool load_print_material(const PrintChoice& choice, const ProfileBundle& bundle, PrintMaterial& out,
                         std::string& err, std::string* file_sha256 = nullptr);
// Whether two --print values give the same print, however written: the same material (the same file, paths_match, or
// the same built-in id) and the same settings as numbers in its kind's key order, defaults filled in (key order,
// 0.05 and 0.050, and a default given or left out do not matter). recorded is the earlier run's value.
bool same_print_value(const std::string& recorded, const std::string& value);
// --help's text on the settings, from every kind's keys.
std::string print_settings_help();
// The sidecar's settings: every key of the material's kind with its value, defaults included, as a JSON object (text).
std::string print_settings_record(const PrintMaterial& m);
// The cli_equivalent's --print value: the material as given, then each key whose value is not its fallback, in the
// kind's order, whole numbers as integers and other numbers %.9g.
std::string print_settings_value(const PrintChoice& choice, const PrintMaterial& m);

struct PrintMaterial {
  std::string id, name, viewing_illuminant;
  const PrintKind* kind = nullptr;            // its kind, whose keys it takes
  std::vector<double> settings;               // its keys' values, in the kind's order (apply_print_settings)
  // The printing density exposed as the print's mid grey: a stated value (DESIGN.md), which cancels inside the CLF.
  double grey_density = 0.70;
  // The 3x3 from a measure's density to the density this material reads, indexed by DensityMeasure (Status M, RP 180,
  // Academy Printing Density), for the film model named (the bundle's the material was loaded for).
  struct ToPrint {
    std::string film;
    std::array<double, 9> m;
  };
  std::vector<ToPrint> to_print[kDensityMeasures];
  // Why a measure has no matrix when the bundle's film_model gives none (not finite); empty otherwise.
  std::string no_print_matrix[kDensityMeasures];
  // What a spektrafilm print material's matrices are computed from (load_spektrafilm_print), kept so that the
  // enlarger's filters (the keys filter_y, filter_m and filter_c; paper_print_kind's build) compute them again under
  // the filtered lamp. Null for a table material, whose matrices are table_print_matrices'.
  struct MatrixSource {
    std::vector<double> response[3];                  // each layer's sensitivity times the printer lamp, on the grid
    FilmModel film;                                   // the bundle's, without its layer response
    DensityMatrix density_matrix[kDensityMeasures];   // the bundle's
  };
  std::shared_ptr<const MatrixSource> matrix_source;
  // The enlarger's filters to_print was computed with: yellow, magenta, cyan in Kodak CC units (0: the bare lamp).
  double lamp_filters[3] = {0.0, 0.0, 0.0};
  // The matrix for a film model; null when the material has none for the measure and the film.
  const ToPrint* to_print_for(int measure, const std::string& film) const {
    for (const ToPrint& t : to_print[measure]) {
      if (t.film == film) return &t;
    }
    return nullptr;
  }
  std::vector<double> log_exposure;           // ascending
  std::vector<double> curves[3];              // dye amount of each layer along log_exposure
  std::vector<double> dye[3], base;           // spectral densities on the wavelength grid
  std::vector<double> observer[3];            // X, Y, Z weights on the grid (viewing light x observer)
  double white[3] = {1, 1, 1};
  double aim[3] = {0, 0, 0};
  double to_srgb[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};   // XYZ under the viewing light -> linear sRGB
  // A table material: its colours are its table, table_n^3 nodes of XYZ D50 (red slowest), looked up tetrahedrally at
  // the three curves' values, in place of the dye spectra; its print matrix is table_print_matrices', and its greys
  // are its own (print_neutral does not correct them). table_n is 0 for a spektrafilm print material.
  int table_n = 0;
  std::vector<double> table;
  // Set by its kind's build: the gains g and b change no colour on this material at its settings, only lightness,
  // which A sets; the print's search holds them at 1 (ContinuousPrint::gains_held).
  bool gains_held = false;
  // Optional overrides of kind->source, kind->copyright and the CLF's table attribution for profiles whose metadata
  // carries its own authorship (such as Negs profiles under CC BY-SA 4.0). Empty falls back to the kind's defaults,
  // keeping upstream spektrafilm ICCs and CLFs unchanged.
  std::string icc_source, icc_copyright, clf_tables;
};

// What the print's search record says when it held g and b at 1 (PrintMaterial::gains_held).
constexpr const char* kPrintGainsHeld =
    "held at 1: the material's settings leave g and b without effect on colour, so only A was searched";

// A print material from its spektrafilm print profile (a JSON with info and data), for the film of one bundle.
// Computed here:
//
//   the print's own density   read with its layers' sensitivity under the profile's printer lamp, TH-KG3 (a 3200 K
//                             blackbody for a profile that names none), bare: the enlarger's filters are settings
//                             (filter_y, filter_m, filter_c), applied by the kind's build
//   the observer              the CIE 1931 2 degree observer (the print code's CIE tables) under the profile's viewing
//                             light (info.viewing_illuminant: D50, D55, D65 or K75P; D50 for a paper and D55 for a
//                             print film by info.support when it names none), adapted to D65 with Bradford for sRGB
//   aim                       the exposure of each layer that prints an 18 % grey neutral against the paper's white
//                             (print_paper_xyz): Y 0.18 with the paper's chromaticity
//   the print matrix          Q L inv(M) for each measure of the bundle, computed as Q inv(F) when the measure has
//                             no light_density_factors: F its film_to_measure (dye amounts to the measure's density),
//                             L the bundle's light_to_film, M = F L diag(alpha) the measure's full matrix, and Q the
//                             3x3 from the film's dye amounts to the print's own density, least squares on fixed
//                             sample colours of the bundle's film_model (every point of its neutral scale between
//                             log exposure -1.5 and 1.0, each with 27 colour variations). P M = Q L for every
//                             measure, so the bracket's uncalibrated APD slopes apply once
//
// The profile is checked first: info.stage "printing", info.support paper or film (it picks the viewing light when
// info.viewing_illuminant names none), log_exposure ascending with one row of density_curves per value, each layer's
// curve rising with exposure (by more than 0.5 over the profile, never more than 0.02 below its highest value so far)
// and each layer's log_sensitivity peaking within 6 (log10) of the most sensitive layer's. --print loads a file given
// to it at option time, without a bundle, so every rule here stops a wrong file before any frame is converted.
//
// id names the material when the profile's info.stock is not a string. False with why in err; a bundle without a
// film_model gives a material without matrices, which frame_print refuses, and one whose film_model gives a matrix
// that is not finite a material without matrices and no_print_matrix saying why.
bool load_spektrafilm_print(const std::string& json_text, const std::string& id, const ProfileBundle& bundle,
                            PrintMaterial& out, std::string& err);

// A table material's print matrix for each measure of the bundle, by the bundle's light (its input_space). On an RGB
// LED (camera_raw_rgb) bundle P = diag(1 / psi) M^-1, psi = M_apd^-1 (1, 1, 1), so that a printing density is
// pd = 0.70 + alpha with eta = P M psi = (1, 1, 1): no matrix mixes the channels (print_table: Q L (psi alpha)). On a
// white-light (rec2020_linear) bundle, whose channels mix the dyes, P = diag(n) Q L M^-1: the print matrix of the
// built-in paper kodak_portra_endura, each row scaled by n_r = 1 / (Q L psi)_r so that P M psi = (1, 1, 1) again,
// computed once per bundle (ProfileBundle::table_paper). Without a film_model the material has no matrix, which a
// print refuses; a matrix that cannot be computed, or is not finite, leaves no_print_matrix saying why.
// The SP-3000 looks take their matrices from it (sp3000_looks.cc).
void table_print_matrices(const ProfileBundle& bundle, PrintMaterial& m);
// XYZ under a viewing light of this white to linear sRGB, adapted to D65 with Bradford, as the print ICC adapts a print
// film's light to its D50 PCS (PrintMaterial::to_srgb).
void viewing_to_srgb(const double white[3], double to_srgb[9]);

// The print materials' data built into negicc's library (the Makefile's PRINT_EMBED_FILES): the spektrafilm print
// profiles under 3rd_party/spektrafilm/profiles/ and the tables of the looks that mimic the SP-3000 look under
// profiles/sp3000_looks/, named by their paths in the repository, in build order.
std::vector<EmbeddedFile> print_data_files();
// The print materials built in (3rd_party/spektrafilm/profiles/<id>.json), in the order of their ids,
// with their matrices for the film of bundle; without a bundle, or with one that has no film_model, they have no
// matrix (enough to list them). One that cannot be read is left out, with a warning. With an id, only the file
// <id>.json is read, and left out without a warning when it cannot be read (load_print_material's refusal then lists
// every material, which warns of it).
std::vector<PrintMaterial> builtin_print_materials(const ProfileBundle* bundle = nullptr, const std::string& id = "");
// Whether a --print material names a file (a spektrafilm print profile: a path, or a name ending in .json) and not a
// built-in print material.
bool is_print_file(const std::string& name);

// The text of a spektrafilm print profile given by its path, and its stem (the name without folder and .json), the id
// of a profile without info.stock. False with "cannot be read" in err for a file that cannot be opened or read. The
// file last read is kept (one file): the same path with the same size and modification time is not opened again.
bool read_print_file(const std::string& path, std::string& text, std::string& stem, std::string& err);

// The largest pre_flash (--print <material>,pre_flash=f): a tenth of the 18 % grey's exposure, beyond which the flash
// alone prints near the toe of the steeper papers' curves.
constexpr double kMaxPrintPreflash = 0.10;

// The largest filter_y, filter_m or filter_c: the densest setting of a colour head's wheel (a Durst's runs to 170),
// which spektrafilm's enlarger takes its values up to.
constexpr double kMaxPrintFilter = 170.0;

// The transmittance at nm of the enlarger's filters set to cc (yellow, magenta, cyan, in Kodak CC units: 100 is a
// density of 1.0 in the band the filter holds back), as spektrafilm's enlarger computes it (model/color_filters.py:
// custom_dichroic_filters and DichroicFilters.apply_cc): each filter an edge with the shape of the error function
// (yellow passes above 516 nm, magenta below 500 nm and above 610 nm, cyan below 607 nm), dimmed to
// 1 - (1 - filter)(1 - 10^(-cc / 100)), the three multiplied. 1 at every wavelength for cc 0, 0, 0.
double enlarger_filter_transmittance(double nm, const double cc[3]);

// A pre-flash on a print material (its key pre_flash, paper_print_kind): a uniform exposure f times each layer's
// exposure that prints the 18 % grey (its aim, as loaded) added before the picture,
// logE' = log10(10^logE + f 10^aim_c); the material's curves are read so on their own grid, so every use of them (its
// colour, its paper curve and table, its paper white, the CLF's curve) takes the flash. The aim is left where it was,
// so the print's search re-meters with the flash in. f 0 (none) leaves the material as it is.
void apply_print_preflash(PrintMaterial& m, double f);

// The linearised Bradford chromatic adaptation matrix of ICC.1:2022 Annex E.3 (equation E.1), XYZ to its cone-like
// space: the print's one adaptation, from the viewing light's white to the print ICC's D50 PCS and to the CLF's D65.
constexpr double kBradford[9] = {0.8951, 0.2664, -0.1614, -0.7502, 1.7135, 0.0367, 0.0389, -0.0685, 1.0296};

// The print materials' arithmetic that the print ICC and the print CLF share (print_material.cc): numpy.interp on a
// table's points (interp), a 3x3 inverse (invert3, false when the matrix has none), and the colour of three dye
// amounts on a material under its viewing light, XYZ (amounts_to_xyz).
double interp(const std::vector<double>& xs, const std::vector<double>& ys, double x);
bool invert3(const double m[9], double out[9]);

// Q: the 3x3 from a film's dye amounts to the density above the film base that response (rows R, G, B on the spectral
// grid) reads, least squares on the film model's fixed sample colours (print_material.cc): a print's layers for its
// print matrix, a scanning light's LEDs for its densities (light_adapt.h). False with why in why, which names a row
// of the response as reader and its number.
bool film_to_print_density(const FilmModel& film, const std::vector<double> response[3], double q[9],
                           std::string& why, const char* reader = "the print's layer");
// Linear Rec.2020 spectral responses under CIE D65 (380-780 nm at 1 nm, kSpectralSamples each):
// M_XYZ_to_Rec2020 * [D65 * x_bar, D65 * y_bar, D65 * z_bar], the white-light scanning response (DESIGN.md 5.10).
void d65_rec2020_response(std::vector<double> out[3]);
void amounts_to_xyz(const PrintMaterial& m, const double amount[3], double xyz[3]);

}  // namespace negicc

#endif  // NEGICC_PRINT_MATERIAL_H
