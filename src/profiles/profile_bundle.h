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

// The film profile as the host holds it, the profile bundles and their brackets (negicc.h includes it).

#ifndef NEGICC_PROFILE_BUNDLE_H
#define NEGICC_PROFILE_BUNDLE_H

#include <lcms2.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "convert/color_chain.h"
#include "convert/render_cpu.h"

namespace negicc {

// ====================================================================================================================
// Profile bundle: the film profile as the host holds it, the bundles and their brackets (LittleCMS)
// ====================================================================================================================

struct SolverConfig;  // the DINOv3 part below

}  // namespace negicc

// --------------------------------------------------------------------------------------------------------------------
// The film profile as the host holds it (the parsed tables and the pointers into them), the output encodings and the
// shared pipeline's configuration built from a profile. Every pixel stage lives once, in the colour pipeline part of
// negicc.h (namespace negicc); these are what the host needs around it.
//
// OutputEncoding and ProfileData stay in the global namespace: each extends the namespace negicc type of the same name
// (convert/color_chain.h), so they cannot sit beside it.
// --------------------------------------------------------------------------------------------------------------------

// neg_process's output encodings: the two the shared pipeline encodes, and two that bypass its encoding stage.
enum OutputEncoding : int {
  ENCODE_SRGB = negicc::ENCODE_SRGB,                // sRGB transfer curve, with the highlight shoulder
  ENCODE_SRGB_LINEAR = negicc::ENCODE_SRGB_LINEAR,  // linear-light sRGB primaries
  ENCODE_CUSTOM = 2,                                // PCS XYZ through Little-CMS into an output ICC profile
  ENCODE_NONE = 3,                                  // the corrected camera RGB, no film profile applied
  ENCODE_DENSITY = 4,                               // density above the film base as code values (density.cc)
  ENCODE_LARGE = 5,                                 // -P large: the sRGB render's decisions, in LargeRGB (ROMM RGB)
  ENCODE_CLAY = 6                                   // -P clay: the sRGB render's decisions, in ClayRGB
};

// The film profile's AToB0 pipeline (negicc::ProfileData) with host defaults: no profile, identity matrix.
struct ProfileData : negicc::ProfileData {
  ProfileData()
      : negicc::ProfileData{0, {nullptr, nullptr, nullptr}, {0, 0, 0}, {nullptr, nullptr, nullptr}, {0, 0, 0}, 0,
                            {1, 0, 0, 0, 1, 0, 0, 0, 1}, {0, 0, 0}, nullptr, {0, 0, 0}} {}
};

namespace negicc {

// A parsed film profile: the tables ProfileData points into. data always points at this object's own tables: every copy
// and move points it at the copy's, so a profile (and a BundleTarget, ProfileBundle or anything else holding one) can
// be copied, moved, assigned, returned and kept in a container like any value, and read through data wherever it is.
// A moved-from profile is the empty profile (no tables, data as ProfileData{}), so a use of it sees no profile. A copy
// assignment makes the copy's tables before it changes this object: if one cannot be made (std::bad_alloc), this
// object is as it was.
struct ParsedFilmProfile {
  ::ProfileData data;
  std::vector<float> in_trc[3];
  std::vector<float> out_trc[3];
  std::vector<float> clut;

  ParsedFilmProfile() = default;
  ParsedFilmProfile(const ParsedFilmProfile& o)
      : data(o.data), in_trc{o.in_trc[0], o.in_trc[1], o.in_trc[2]}, out_trc{o.out_trc[0], o.out_trc[1], o.out_trc[2]},
        clut(o.clut) {
    rebind_pointers();
  }
  ParsedFilmProfile(ParsedFilmProfile&& o) noexcept { *this = std::move(o); }
  ParsedFilmProfile& operator=(const ParsedFilmProfile& o) {
    if (this != &o) *this = ParsedFilmProfile(o);
    return *this;
  }
  ParsedFilmProfile& operator=(ParsedFilmProfile&& o) noexcept {
    if (this == &o) return *this;
    data = o.data;
    for (int c = 0; c < 3; ++c) {
      in_trc[c] = std::move(o.in_trc[c]);
      out_trc[c] = std::move(o.out_trc[c]);
      o.in_trc[c].clear();
      o.out_trc[c].clear();
    }
    clut = std::move(o.clut);
    o.clut.clear();
    rebind_pointers();
    o.data = ::ProfileData{};
    return *this;
  }

  // Points data at this object's tables: after a table is replaced or resized in place (a copy or a move does this
  // itself).
  void rebind_pointers() {
    for (int c = 0; c < 3; ++c) {
      data.in_trc[c] = in_trc[c].empty() ? nullptr : in_trc[c].data();
      data.out_trc[c] = out_trc[c].empty() ? nullptr : out_trc[c].data();
    }
    data.clut = clut.empty() ? nullptr : clut.data();
  }
};

// The shared pipeline's configuration for a profile, knee and shoulder. Built once per conversion or search
// iteration, never per pixel: set_shoulder() solves the shoulder's knee.
inline negicc::PipelineConfig make_pipeline_config(const ::ProfileData& prof, float knee, float shoulder_x_hi = 1.0f,
                                                   int encoding = ::ENCODE_SRGB) {
  negicc::PipelineConfig cfg{};
  cfg.profile = prof;
  cfg.knee = knee;
  cfg.encoding = encoding;
  negicc::set_shoulder(cfg, shoulder_x_hi);
  return cfg;
}

// --------------------------------------------------------------------------------------------------------------------
// The profile bundle: a film stock's brackets, each with its film profile.
// --------------------------------------------------------------------------------------------------------------------

struct BundleTarget {
  int index = 0;
  std::string name;
  std::string display_name;
  double iso = 100.0;
  std::string shutter = "1/8s";
  bool has_target_ev = false;
  double target_ev = 0.0;
  std::vector<float> patches_g;
  float tgt_min_g = 0.0f;
  float tgt_max_g = 0.0f;
  std::vector<uint8_t> icc_bytes;
  std::string icc_file;   // the ICC file a split bundle names for the bracket; empty: inline in the bundle
  ParsedFilmProfile film_prof;

  // For the conversion parameter search (the parameter search part below): the bracket's camera exposure
  // (shutter * ISO / 100, seconds), the tonal capacity of its grey wedge and the profcheck record.
  float exposure_s = 0.125f;
  float tonal_capacity_ev = 0.0f;
  std::string profcheck_output;
};

// The colour space a bundle's brackets were measured in, which is the space a scan is decoded to for it.
enum class InputSpace {
  // Sensor RGB (narrowband TriLED light): black subtracted, no white balance, then the bundle's crosstalk matrix.
  kCameraRawRgb,
  // Linear Rec.2020 (white D65 light): LibRaw's white-light decode (raw_input.cc decode_white_light), with no
  // crosstalk matrix.
  kRec2020Linear,
};

// "camera_raw_rgb" or "rec2020_linear", as the bundles write it.
const char* to_string(InputSpace space);

// A density measure a scan's densities are written in (-P): Status M, SMPTE RP 180 printing density (the Cineon
// convention) or Academy Printing Density (SMPTE ST 2065-2, which ADX encodes).
enum DensityMeasure { kDensityStatusM = 0, kDensityRp180 = 1, kDensityApd = 2, kDensityMeasures = 3 };
// The -P value ("statusm", "rp180", "apd") and the bundle's density_matrices key of a measure.
const char* density_measure_name(DensityMeasure m);
const char* density_measure_key(DensityMeasure m);

// A bundle's matrix for one density measure: D_measure = m * D_light, both above the film base, rows R, G, B.
// m is the product of the bundle's two parts: the measure's film_to_measure (the film's dye amounts to the measure's
// density) times light_to_film (the light's density to the dye amounts), with the measure's light_density_factors.
struct DensityMatrix {
  bool present = false;
  double m[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  double film_to_measure[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};   // the measure's part alone
  double light_to_film[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};     // the light's part alone
  double light_density_factors[3] = {1.0, 1.0, 1.0};         // the calibration on the light's densities, when applied
  std::string target_curves;          // what defines the measure, as the bundle names it
};

// What a print of a density file takes from the film's chart for one exposure bracket (density_matrices.brackets):
// the chart's mid grey as the light's density above the film base, and the slopes that give the film's grey scale
// equal contrast in the three channels (green 1), in Academy Printing Density.
struct DensityBracket {
  std::string name;
  double grey_light[3] = {0.0, 0.0, 0.0};
  // The bracket's own slopes, when the bundle keeps them. They are read only for a bundle without grey_balance_curves;
  // a bundle with the curve, under either light, takes its slopes from the curve (print_icc.cc curve_slopes).
  bool has_slopes = false;
  double slopes[3] = {1.0, 1.0, 1.0};
  // The bracket's slope relative to the grey balance curve
  // (density_matrices.brackets.targets.<bracket>.grey_relative.b), fitted by the profile-building tools over its grey
  // steps: each step's residual from the curve, r_c = G_green - G_c in the curve's APD, regressed as a_c + t_c
  // (G_c - A_mid). The print takes the tilt t_c linear in its mid grey A between the two brackets whose A_mid enclose
  // A, held beyond the end ones (print_icc.cc print_tilt_at); the offset a_c is not read. Zero without
  // grey_relative: the curve alone.
  bool has_tilt = false;
  double tilt[3] = {0.0, 0.0, 0.0};
};

// The film model's spectral grid, 380-780 nm at 1 nm: kSpectralSamples samples from kSpectralFirstNm in steps of
// kSpectralStepNm, the grid of the CIE tables (cie_tables.h).
constexpr int kSpectralSamples = 401;
constexpr double kSpectralFirstNm = 380.0, kSpectralStepNm = 1.0;

// The film's response to a scene's colours (film_model.layer_response; --material virtual reads it, virtual_negative.h):
// the exposure a colour gives each of the film's three layers, by its chromaticity, and the film's inter-layer effect.
// With (cx, cy) the colour's CIE xy chromaticity under the film's reference illuminant, u = (1 - cx)^2 and
// v = cy / (1 - cx), each held to 0..1; table[(i size + j) 3 + layer] is at u = i / (size - 1), v = j / (size - 1), and
// times the colour's X + Y + Z over the scene's mid grey's it is the layer's exposure (1 in every layer for a neutral
// at mid grey).
struct LayerResponse {
  bool present = false;
  int size = 0;
  std::vector<float> table;                                         // size x size x 3
  double xyz_d50_to_reference[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};     // XYZ relative to D50 to the reference illuminant's
  // The inter-layer effect: the dye layer k forms holds back the log10 exposure of layer m by interlayer[k 3 + m]
  // times its amount above the curve's least.
  bool has_interlayer = false;
  double interlayer[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
};

// The film stock's spectra (the bundle's film_model), on the spectral grid: the spectral density of a unit amount
// of each dye, the base, and the dye amounts along the film's neutral scale. A print material given as a file takes
// its matrix from them (print_material.cc load_spektrafilm_print).
struct FilmModel {
  bool present = false;
  std::string name;
  std::vector<double> dye[3], base;           // spectral densities, kSpectralSamples samples
  std::vector<double> log_exposure;           // of each sample; it selects those the print matrix is fitted to
  std::vector<double> neutral[3];             // dye amounts along log_exposure
  // The longest wavelength every column of the film's data is measured at (density_matrices.fit.
  // film_data_measured_nm, its second value); the film passes no light beyond it. Infinite when the bundle records
  // none.
  double measured_to_nm = INFINITY;
  LayerResponse layers;                       // not present in a bundle without film_model.layer_response
};

// The film's grey balance curve (density_matrices.grey_balance_curves, under either light): for each light channel c,
// apd[c][i] is the APD (Academy Printing Density) of the film's grey that has light density start + step i in
// channel c, rising. From the chart's grey steps of every bracket, computed by the profiling tool.
struct GreyBalanceCurves {
  bool present = false;
  bool synthesized = false;  // true when derived at runtime from film_model rather than measured IT8 charts
  double start = 0.0, step = 0.01;
  std::vector<double> apd[3];
};

// The print matrices of the looks that mimic the SP-3000 look on a white-light bundle (table_print_matrices), for each
// measure: the matrix, or why there is none. Computed once, by the first look loaded for the bundle.
struct TablePaperMatrices {
  std::once_flag computed;
  std::array<double, 9> m[kDensityMeasures];
  bool present[kDensityMeasures] = {false, false, false};
  std::string no_matrix[kDensityMeasures];
};

// A bundle's TablePaperMatrices (ProfileBundle::table_paper), not yet computed. A copy of a bundle gets a new one of
// its own, so copies never share matrices; a move keeps it, and leaves the bundle moved from without one (null).
struct TablePaperSlot : std::shared_ptr<TablePaperMatrices> {
  TablePaperSlot() : std::shared_ptr<TablePaperMatrices>(std::make_shared<TablePaperMatrices>()) {}
  TablePaperSlot(const TablePaperSlot&) : TablePaperSlot() {}
  TablePaperSlot(TablePaperSlot&&) noexcept = default;
  TablePaperSlot& operator=(const TablePaperSlot&) {
    std::shared_ptr<TablePaperMatrices>::operator=(std::make_shared<TablePaperMatrices>());
    return *this;
  }
  TablePaperSlot& operator=(TablePaperSlot&&) noexcept = default;
};

struct ProfileBundle {
  std::string path;
  std::string key;          // bundle key ("Portra400-A7R4-TriLED"): the export record's, else parsed from path
  std::string source_file;  // the station bundle a split bundle was exported from
  std::string camera_name;
  // The camera models the bundle holds for (camera_models), as a RAW records them (LibRaw's imgdata.idata.model). A
  // camera_raw_rgb bundle's crosstalk correction is not applied to a RAW that states a model not among them, compared
  // exactly (pipeline.cc decode). has_camera_models false: a bundle from before the field, which is not compared.
  std::vector<std::string> camera_models;
  bool has_camera_models = false;
  InputSpace input_space = InputSpace::kCameraRawRgb;
  // The crosstalk correction of a camera_raw_rgb bundle; identity (has_crosstalk false) for rec2020_linear.
  float crosstalk_matrix[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  double crosstalk_matrix_d[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  bool has_crosstalk = false;
  bool has_film_base = false;
  int profile_film_base_rgb[3] = {1, 1, 1};
  float film_base_avg[3] = {0.0f, 0.0f, 0.0f};    // unrounded film base (profile_film_base_rgb rounds it)
  double film_base_avg_d[3] = {0.0, 0.0, 0.0};    // double precision for exact station parity
  std::string film_base_shutter = "1/8s";
  float film_base_iso = 100.0f;
  double normalization_target = 55000.0;
  std::vector<BundleTarget> targets;
  // The density export (-P statusm, rp180, apd): the 3x3 matrices that turn the scanning light's channel densities
  // above the film base into a standard density measure, fitted when the bundle was built from the light's spectrum
  // (density_matrices), and the light's record with that spectrum (light_source), kept as the bundle writes it for
  // the output's metadata. A bundle from before the fields has none.
  DensityMatrix density_matrix[kDensityMeasures];
  std::vector<DensityBracket> density_brackets;   // empty when the bundle has none
  GreyBalanceCurves grey_balance;                 // not present in a bundle from before it
  FilmModel film_model;                           // not present in a bundle from before the field
  std::string light_source_json;      // the "light_source" object, compact; empty when the bundle has none
  std::string density_fit_json;       // "density_matrices" without the matrices (the dye spectra and the fit's record)
  // Whether the bundle carries measured scene ICC profiles (Target_<n>.icc) and standard density matrices (Status M,
  // RP 180, SMPTE ST 2065-2 APD). Both are true for profiled bundles and false for unprofiled / datasheet film stocks
  // built at runtime (print/grey_balance.h), which support print emulation only.
  bool has_scene_profiles = true;
  bool has_standard_density = true;
  // Key of the reference bundle that donated camera/light metadata (crosstalk matrix, camera_models, LED spectra,
  // and reference film-base scale) when synthesising an unprofiled film stock; empty for profiled bundles.
  std::string donor_bundle_key;
  // Whether the bundle carries a bare-base RGB colour ratio (measured from unexposed film when has_film_base is true,
  // or derived from film_model.base_density under the scanning light for unprofiled stocks).
  bool has_film_base_colour() const {
    return has_film_base || (film_base_avg_d[0] > 0.0 && film_base_avg_d[1] > 0.0 && film_base_avg_d[2] > 0.0);
  }
  // A white-light bundle's look print matrices (table_print_matrices): a constant of the bundle, filled on first need
  // from its film model and density matrices. It assumes the bundle is not edited in place once they are computed (a
  // load fills a new bundle); a copy has a slot of its own, filled from the copy's on its first need.
  TablePaperSlot table_paper;
};

// Seconds of a shutter speed as the profiles record it, a string ("1/8s", "0.4s", "2"); throws
// std::invalid_argument when it cannot be read.
float shutter_to_seconds(const std::string& shutter);
double shutter_to_seconds_d(const std::string& shutter);

// Reads (ExposureTime in seconds, ISO) in double precision from a TIFF-based RAW's EXIF IFD (matching
// auto_exposure.read_exif_exposure). Returns true when ExposureTime was read: a RATIONAL above 0. An ISO is taken when
// above 0; shutter_s and iso keep what they held for a value the file does not give.
bool read_exif_exposure_d(const std::string& filepath, double& shutter_s, double& iso);

// Whether a crosstalk correction matrix, as the floats that are applied, is usable: every element finite, and the
// determinant a normal float that is larger than the rounding error of its own computation (so exactly dependent
// rows, whose determinant comes out as rounding residue, are not taken as invertible). The correction is the inverse
// of the light's mixing (DESIGN.md 2.4), so it is invertible. One rule for a bundle's matrix and for rows given with
// -r, -g and -b.
bool crosstalk_matrix_invertible(const float m[9]);

// Computes the companion application's merged crosstalk matrix in double precision
// and rounds to float32 when out_f32 is non-null. When film_base_from_scan is true (e.g. rebate sampled from the
// scan itself), exposure_ratio is 1.0; otherwise exposure_ratio is exposure_base / exposure_scan.
void compute_station_merged_matrix(const ProfileBundle& bundle, double scan_shutter_s, double scan_iso,
                                   const double* custom_film_base_rgb, bool film_base_from_scan,
                                   float* out_f32, double* out_f64 = nullptr, double* out_row_scale_f64 = nullptr);

// Bundle and stock keys of a profile name: "profile_Portra160-A7R4-TriLED_20261003_190751.json" gives
// ("Portra160-A7R4-TriLED", "portra160"). Empty strings when the name has none.
void parse_profile_stem(const std::string& raw_name, std::string& bundle_key, std::string& stock_key);

// Check by content if file is a JSON profile bundle (first non-space character is '{')
bool is_json_bundle(const std::string& resolved_path);

// Parse AToB0 pipeline tags from an open cmsHPROFILE into ParsedFilmProfile. False, with the reason logged, when the
// profile has no AToB0 tag or one with a matrix other than the identity.
bool parse_film_profile_pipeline(cmsHPROFILE hprof, ParsedFilmProfile& prof);

// Reads a file a split bundle names (a target's "icc_profile") into out; false when it cannot.
using BundleFileReader = std::function<bool(const std::string& name, std::vector<uint8_t>& out)>;

// Load and parse a multi-bracket JSON profile bundle: an all-in-one bundle from the companion application (ICC
// profiles in base64), or a split one (profiles/<Key>/bundle.json, its directory, with the ICC profiles in files
// next to it, as the companion application exports it). Throws when the bundle cannot be read or has no usable bracket,
// when its input_space is neither camera_raw_rgb nor rec2020_linear (no input_space is camera_raw_rgb: bundles from
// before the field), or when a rec2020_linear bundle carries a crosstalk correction matrix. The bundle given is
// replaced, not added to: a load into a used bundle gives what a load into a new one gives. A load that fails, for any
// reason, leaves the bundle given as it was.
void load_profile_bundle(const std::string& resolved_path, ProfileBundle& bundle);

// Parse a JSON profile bundle held in memory (one embedded in neg_process); name is reported as bundle.path and
// read_file supplies the ICC profiles of a split bundle. Throws as load_profile_bundle.
void load_profile_bundle_from_memory(const char* data, size_t size, const std::string& name,
                                     const BundleFileReader& read_file, ProfileBundle& bundle);

// The bracket's mid grey as green APD: its grey_light_density through the bundle's APD matrix. The loader refuses a
// bracket for which it is not finite; the grey balance curve and the print read it (print_icc.cc).
double bracket_mid_apd(const ProfileBundle& bundle, const DensityBracket& bracket);

// Neutral light-density slope ratios (dR/dG, 1.0, dB/dG) derived from bundle.grey_balance over the midtone-to-highlight
// grey scale (APD 0.20..1.00). Returns false (filling a D65 C-41 fallback {0.81, 1.0, 1.12}) when grey_balance is
// absent or does not span that APD range.
bool bundle_neutral_density_ratios(const ProfileBundle& bundle, double out_ratio[3]);

// --------------------------------------------------------------------------------------------------------------------
// Profiles
// neg_process's profiles: resolving a profile path, and loading an ICC film profile, or a profile bundle JSON.
// --------------------------------------------------------------------------------------------------------------------

bool is_directory(const std::string& path);
bool is_regular_file(const std::string& path);
// s with its bytes that are not UTF-8 written as U+FFFD, as the sidecar's writer writes them (a camera model or a
// path need not be UTF-8). The log shows a string as the sidecar records it, and a previous run's sidecar is compared
// with this run's strings as they would be recorded. Valid UTF-8 comes back unchanged.
std::string utf8_replaced(const std::string& s);
// Whether a path a previous run's sidecar records names this run's path: the same name as the sidecar records it
// (utf8_replaced), or the same existing file.
bool paths_match(const std::string& recorded, const std::string& path);
// The path of a profile argument: as given, else under profiles/ (and a few historical locations).
std::string resolve_profile_path(const std::string& input_path);
// Loads an ICC film profile (-p with a single ICC profile, for research).
bool load_film_profile(const std::string& raw_path, ParsedFilmProfile& prof);
// Loads the companion application's profile bundle JSON a -p argument names (as given or under profiles/), or the
// bundle.json of a split-bundle directory (profiles/<Key>). False when the argument is not a bundle (an ICC profile).
bool load_bundle_arg(const std::string& arg, ProfileBundle& bundle);
// Reads an ICC profile file into a malloc'ed buffer (*prof_out, *size): 0 on success, -1 otherwise.
int read_profile(const std::string& prof_name, unsigned** prof_out, unsigned* size);

// --------------------------------------------------------------------------------------------------------------------
// Input matrix and shoulder
// neg_process's conversion: the input matrix (crosstalk correction, film base scale, exposure and gains) and the
// highlight shoulder's record.
// --------------------------------------------------------------------------------------------------------------------

// The soft knee of the highlight compression: fixed, as the station's Auto (search_common.h AUTO_KNEE).
constexpr float kKnee = 0.95f;

// The highlight roll-off (negicc.h's shoulder) as the sidecar records it (tone.shoulder*): measured for every
// bundle conversion (measure_rolloff_x_hi in the parameter search part below), off with an ICC profile. Only the sRGB
// output applies it.
struct ShoulderInfo {
  float x_hi = 1.0f;                 // 1 is off
  std::string source = "off";        // off | rolloff
  bool has_q995 = false;
  float q995 = 0.0f;                 // the frame's 99.5% point of the pre-shoulder max channel
  bool has_knee = false;
  float knee = 1.0f;                 // the linear knee x_k
  bool active() const { return x_hi > negicc::kShoulderOff; }
};

// The input matrix: the crosstalk rows r_coef, g_coef and b_coef, each scaled by its channel's film base ratio
// (profile_film_base_rgb / film_base_rgb) and by global_exposure_comp, gain_g and gain_b as the companion
// application applies them, into merged_matrix (3x3, row-major). Prints the rows. Throws std::invalid_argument when a
// row has fewer than three coefficients or merged_matrix is null.
void adjust_correction_matrix(const std::vector<float>& r_coef, const std::vector<float>& g_coef,
                              const std::vector<float>& b_coef, float global_exposure_comp, float gain_g,
                              float gain_b, const std::vector<int>& profile_film_base_rgb,
                              const std::vector<int>& film_base_rgb, float* merged_matrix);

}  // namespace negicc

#endif  // NEGICC_PROFILE_BUNDLE_H
