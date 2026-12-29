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

// neg_process's processing pipeline (neg_process's own; negicc.h does not include it).

#ifndef NEGICC_PIPELINE_H
#define NEGICC_PIPELINE_H

#include <lcms2.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "libraw/libraw.h"
#include "convert/color_chain.h"
#include "print/density.h"
#include "search/dinov3_engine.h"
#include "preprocess/flat_field.h"
#include "preprocess/frame_detector.h"
#include "cli/options.h"
#include "convert/preview_renderer.h"
#include "print/print_icc.h"
#include "search/print_search.h"
#include "profiles/profile_bundle.h"
#include "input/raw_input.h"
#include "search/scene_search.h"
#include "search/search_common.h"
#include "output/sidecar.h"
#include "search/tone_stage.h"
#include "search/fit_clut.h"
#include "search/fit_curves.h"

// ====================================================================================================================
// Pipeline: declarations
// ====================================================================================================================

// neg_process's processing pipeline: the stages main runs in turn, the state they hand on, and the split between the
// scan as data (MosaicInput, RgbInput) and the compute on it (Backend: the CPU's, and a CUDA device's for the
// full-size steps).
//
//   prepare   the profile (bundle, ICC profile or bracket), the parameter search mode, the crosstalk correction, the
//             DINOv3 engine
//   decode    the input as data: the zero-copy CFA path (a Sony Bayer RAW or a pixel shift: the mosaic, black
//             subtracted in place, with a half-size view over it) or LibRaw's decode, a TIFF, a JPEG or three
//             captures (an RGB image); the frame (--roi, --roi auto); and the bundle's parameter search on the
//             half-size view, as each path has it
//   begin_conversion
//             the film base the sidecar records, the pins (-E, --gain_g, --gain_b) and the input matrix to start from
//   render    the full-resolution image of the frame: the backend debayers or merges a mosaic; an RGB image is one
//             already
//   solve     the conversion parameters the bundle search did not give: the bracket, E, g and b (an ICC profile's
//             single-profile search, or a bundle's four given values), the knee and the shoulder
//   convert   the backend converts the image in place to the output encoding
//   write     the TIFF and the sidecar

// Cached Auto / DINOv3 metadata loaded from <output>.json when solving grey-point knobs.
struct CachedSidecar {
  bool is_auto = false;                  // true: cached from "auto"; false: cached from "dino"
  int target_idx = -1;
  std::string target_name;
  float base_e = 1.0f, base_g = 1.0f, base_b = 1.0f;
  double print_a = NAN;                  // a print's mid grey A (profile.print.a); NaN: none
  std::string print_search_json_str;     // the print's search that found it (profile.print.search); empty: none
  std::string auto_json_str;             // raw "auto" JSON object from previous sidecar
  std::string dino_json_str;             // raw "dino" JSON object from previous sidecar
  std::string dino_backend;
  double t_dino_views_ms = 0.0, t_dino_render_ms = 0.0;
  double t_dino_infer_ms = 0.0, t_dino_search_ms = 0.0;
  // The previous run's fitted G/B input curves (replayed on its bracket, not refitted) and its intent field, carried
  // into the new sidecar so the knobs' output still records them.
  bool has_curves = false;
  negicc::InputCurves curves;
  // A print's curves (on a print the curves are carried by the print, not composed into a bracket): the E, g and b
  // they are anchored at (input_curves.remeter), for PrintSceneCurve::k.
  float curves_e = 1.0f, curves_g = 1.0f, curves_b = 1.0f;
  // A CLUT fit (the sidecar's fit_clut block; null: none recorded) and the field it was built with (its
  // intent_field's mu_lab and sigma_lab, n x 3); a scene picture's with the shoulder and encoding it was composed for.
  std::shared_ptr<negicc::ClutFitCells> clut_fit_cells;
  std::vector<float> clut_fit_mu, clut_fit_sigma;
  float clut_fit_x_hi = 1.0f;
  int clut_fit_encoding = 0;
  bool clut_fit_keeps_outside = false;
  std::string curves_source;
  std::string input_curves_json_str;
  std::string intent_field_json_str;
  std::string heads_json_str;
  // Its tone curve (tone_stage.curve), when it applied one.
  bool has_tone = false;
  negicc::ToneCurve tone_curve;
  // A scene held at the print's exposure (the auto block's print_exposure; null: none): what it held, and its
  // bracket's slot rebuilt at its t before its curves and CLUT fit are composed again.
  std::shared_ptr<const negicc::PrintExposure> print_exposure;
};

// Whether the CLUT fit runs on a picture (--fit_clut), a print or a scene picture: on, on any picture under either
// light; auto, on every white-light picture (every print, SP-3000 looks included, and --scene) and not on an RGB-LED
// one; off, none. The one place this is decided (plan_search applies it where there is a picture and a search).
bool fit_clut_runs(Options::FitClutMode fit_clut, bool white_light);
// Whether a picture whose CLUT fit finds no usable cell on a fresh run is written without it, with a warning (auto),
// rather than refused (on): no default turns into a failed conversion.
bool fit_clut_skips_no_cell(Options::FitClutMode fit_clut);

// What the profile and the options decide before the scan is read.
struct Setup {
  // The renderer the search's passes run through: the GPU's, or --check_renderer's comparison with it (null: the CPU's,
  // or --check_renderer's pass-through renderer without a device). Made only where a search runs.
  std::unique_ptr<negicc::PreviewRenderer> renderer;
  // Each input's size and CRC-32, taken once (by the sidecar loader when the knobs look for <output>.json) and
  // reused by the sidecar writer.
  std::vector<FileFingerprint> input_fingerprints;
  bool is_bundle = false;
  negicc::ProfileBundle bundle;
  std::string film_prof_arg;             // -p naming an ICC profile (not a bundle)
  bool has_profile = false;
  int manual_target_idx = -1;            // --target, -1 when not given
  bool exposure_given = false;           // -E: the exposure is not searched
  bool use_dino = false;                 // a parameter search runs
  bool bundle_search = false;            // the bundle's search (bracket, exposure and gains)
  // The bundle's search with --target, -E, --gain_g or --gain_b held (either light): Auto with those pinned.
  bool pinned_search = false;
  bool fit_curves_active = false;        // the curve fit runs (--fit_curves auto or on, where it applies)
  // A white-light print (a picture or a density output's) with --fit_curves auto or on, not on a material whose greys
  // are its own: the print fits its own curves after its search (fit_print_curves).
  bool print_fit_curves = false;
  // The CLUT fit runs (--fit_clut; fit_clut_runs in pipeline.cc): on a print after its search and curve fit, on a
  // scene picture after the search and the curve fit, before the tone stage.
  bool fit_clut_active = false;
  bool scene_picture = false;   // a scene picture on a bundle with -P (no print, not a density output)
  // The CLUT fit the print was made with (its search's, or a reused run's; null: none): its cells and the CLUT fit.
  std::shared_ptr<const negicc::ClutFitCells> clut_fit_cells;
  std::shared_ptr<const negicc::ClutFit> clut_fit;
  double clut_fit_ms = 0.0;
  float clut_fit_x_hi = 1.0f;   // a reused scene picture's: the roll-off and encoding its CLUT fit was composed for
  int clut_fit_encoding = 0;
  bool clut_fit_keeps_outside = false;   // and whether for an output that keeps what lies outside sRGB
  bool tone_active = false;              // the tone stage runs (--tone_stage auto or on, where it applies)
  bool has_cached_sidecar = false;       // <output>.json matched and supplies the base parameters
  CachedSidecar cached_sidecar;
  bool white_light = false;              // a rec2020_linear (d65) bundle
  bool density = false;                  // -P statusm, rp180 or apd: the output is density (the print declarations
                                         // above)
  // --print with a picture output on a profile bundle: the print material and its print (print_profile in the print
  // part of negicc.h). Auto searches the print itself (search_print_continuous); the conversion renders the print at
  // its mid grey A (print_a: the search's, or the reused run's). Empty (print_id) without.
  std::string print_id, print_name;
  // The default print (Options::print_default) where the profile cannot print: why; the scene picture is written.
  std::string print_not_made;
  // A --scene picture with its settings automatic (scene_at_print, decided by plan_search), on either light: its
  // exposure is the default print's (Options::default_print, scene_print), from that print's own search on the frame,
  // which makes no print; its balance is searched there (search_scene_at_print). scene_print_not: why the scene's own
  // search runs instead (the profile cannot print).
  bool scene_at_print = false;
  negicc::PrintProfile scene_print;
  std::string scene_print_not;
  std::string print_file, print_file_sha256;  // a spektrafilm print profile given by its path: the path and its SHA-256
  std::string print_value, print_settings;    // print_settings_value and print_settings_record (PrintProfile)
  std::string print_greys_not_held;      // why the print's greys are not held neutral (PrintNeutral::not_held)
  bool print_greys_own = false;          // a table material: its greys are its own, not corrected
  negicc::PrintProfile print;                 // the print: its table, its profile and ICC, its continuum, its paper's white
  negicc::ContinuousPrint print_in;           // the search's view of it
  double print_a = NAN;               // the print's mid grey A: the search's or a reused run's (NaN until then)
  negicc::ContinuousPrintResult print_res;    // the print's search
  // The print's own curve fit (print_fit_curves; print_fit_ran once it ran): its curves are in print.continuum.scene
  // when they are active (a density output's in its PrintSearch), and the print's A, g and b are its result.
  bool print_fit_ran = false;
  negicc::CurveFitResult print_fit;
  std::optional<negicc::DensityRecord::PrintSearch> density_print_search;   // a density run's --print: its print search
  bool print_searched = false;
  bool has_crosstalk = false;
  // --light_source tri,<key>=<value>,...: the scan's light against the bundle's (light_adapt.h). on only with a TriLED
  // bundle; the scan's pixels are converted where they are decoded (adapt_scan_light in pipeline.cc), unless it is the
  // identity.
  negicc::LightAdaptation light_adapt;
  bool camera_rgb_input = false;         // a TIFF of linear camera RGB (a TIFF with a camera_raw_rgb bundle)
  negicc::RawDecode raw_decode = negicc::RawDecode::kRec2020;
  std::vector<float> r_coeff, g_coeff, b_coeff;  // the crosstalk correction's rows
  // Where each row comes from: "bundle", "given" (-r, -g, -b) or "identity" (three captures, one per light; an ICC
  // profile's row not given; a bundle's correction off); empty: no correction.
  std::string crosstalk_row_source[3];
  // Why a camera_raw_rgb bundle's correction is off (decode: the scan states a camera the bundle does not list); empty
  // when it is applied.
  std::string crosstalk_off;
  negicc::FlatFieldPtr flat_field;
  // What was found in --flat's image of the empty gate when the flat field was measured from one (read_flat_field).
  std::optional<negicc::FlatMeasurement> flat_measured;
  negicc::DinoV3Engine engine;
  std::string dino_path;                 // the backbone that runs ([built-in] ...)
  std::string neutral_head;              // the neutral-patch head that runs ([built-in] ...), empty when none
  // The intent adapter, neutral head and tone heads that run ([built-in] <name> or the --dino path) and their files'
  // size and CRC-32, for the sidecar.
  std::string head_path[3];
  FileFingerprint head_fp[3];
  negicc::ToneHead tone_head;                    // the tone heads (where the tone stage runs)
  // A replay: "knobs" (the knobs on a previous run's sidecar) or "cli" (recorded values given); empty otherwise.
  std::string replay_source;
  // prepare's tone curve, input curves and the bracket they were composed into (a replay's, or a previous run's
  // sidecar's), as CandidateState holds them: decode starts Scan::cand from them.
  bool has_tone = false;
  negicc::ToneCurve tone_curve;
  std::string input_curves_source;
  negicc::InputCurves input_curves;
  int curves_base_idx = -1;
  negicc::ParsedFilmProfile curves_base_prof;
};

// The scan as data for a backend: a CFA mosaic (one, or the four frames of a pixel shift), black subtracted, in place.
struct MosaicInput {
  const uint16_t* frames[4] = {nullptr, nullptr, nullptr, nullptr};
  int n_frames = 0;                      // 1, or 4 for a pixel shift
  size_t pitch = 0;                      // uint16_t elements per row
  int width = 0, height = 0;             // the visible sensor area
  unsigned filters = 0;                  // LibRaw's CFA pattern
  float white_level = 65535.0f;          // the clipping level above black
  negicc::FlatSampleArgs flat;           // the flat field at full size (empty without one)
  const negicc::FlatTables* flat_tables = nullptr;   // the tables flat points into (for a copy on a device)
};

// The scan as data for a backend: an RGB image, `channels` samples a pixel (3, or LibRaw's 4).
struct RgbInput {
  uint16_t* pixels = nullptr;
  int width = 0, height = 0, channels = 3;
};

// A region of the sensor (x, y, w, h) and its orientation: the frame to render.
struct Region {
  int x = 0, y = 0, w = 0, h = 0;
  int rot_cw = 0;
  bool hflip = false, vflip = false;
};

// The output encoding and its profiles.
struct OutputSpec {
  negicc::OutputEncoding encoding = negicc::ENCODE_NONE;
  std::string attach_profile;            // "srgb", "srgb-g10", "clay", "large", an ICC file, or the -p profile
  cmsHPROFILE xyz = nullptr;             // ENCODE_CUSTOM: the XYZ input and the output profile
  cmsHPROFILE custom = nullptr;
  negicc::WideOutput wide{};             // ENCODE_LARGE / ENCODE_CLAY: the matrix and gamma (large_output / clay_output)
};
// The density output's conversion (the print part of negicc.h): the measure's matrix, the encoding and the clamped
// pixels.
struct DensityOutput {
  double base_level = 1.0;               // what the film base lands on after the film base's merged matrix
  float merged[9] = {0};                 // that matrix (crosstalk correction x film base scale), E = g = b = 1
  negicc::DensityEncoding encoding;
  negicc::DensityClip clip;
};

// The compute on the scan's data.
class Backend {
 public:
  virtual ~Backend() = default;
  // The full-resolution RGB of the region of a mosaic, turned and flipped, into rgb_out (3 samples a pixel,
  // dst_w x dst_h: w x h, or h x w when turned by 90 or 270 degrees): the grain-aware debayer of one frame, or the
  // merge of a pixel shift's four, with the flat field. The backend sizes rgb_out, at the point where it first needs
  // it. frame_done(k) frees in.frames[k]: a backend that copies a frame elsewhere calls it as soon as that frame is
  // copied and reads it no more, so that the two copies are not held longer than the copying takes; the caller calls
  // it for every frame after the render in any case.
  virtual void render(const MosaicInput& in, const Region& region, int dst_w, int dst_h,
                      std::vector<uint16_t>& rgb_out, const std::function<void(int)>& frame_done) = 0;
  // Converts img in place to the output encoding through the shared pixel pipeline (the colour pipeline part of
  // negicc.h) of pc: the input matrix and knee, the film profile (tone curves and cLUT) and, for sRGB, the
  // shoulder. ENCODE_NONE stops after the knee; ENCODE_CUSTOM hands the profile's PCS XYZ to out.custom.
  virtual void convert(const OutputSpec& out, const negicc::PipelineConfig& pc, const float merged_matrix[9],
                       const RgbInput& img) = 0;
  // Where the last render and the last convert ran: "cpu" or "gpu" (the record's "full_size").
  const char* render_ran = "cpu";
  const char* convert_ran = "cpu";
};

class CpuBackend : public Backend {
 public:
  void render(const MosaicInput& in, const Region& region, int dst_w, int dst_h, std::vector<uint16_t>& rgb_out,
              const std::function<void(int)>& frame_done) override;
  void convert(const OutputSpec& out, const negicc::PipelineConfig& pc, const float merged_matrix[9],
               const RgbInput& img) override;
};

// The same on a CUDA device: the debayer or the merge by gpu_grain_aware_debayer and gpu_pixel_shift_merge, and the
// conversion to sRGB or linear sRGB by the search's GPU render (GpuRenderer). The mosaics, the flat field's tables and
// the picture are copied to the device and the result copied back.
//
// Against the CPU's picture: the debayer and the merge are equal in every value. The conversion computes the same
// convert_pixel, but the device rounds powf, tanhf and cbrtf differently in the last place (DESIGN.md 4.1), so a
// value of the exported picture can differ from the CPU's by one 16-bit code.
//
// Another output encoding, or an image that is not three samples a pixel, keeps the CPU's conversion (a custom
// profile's last step is Little CMS), and so does every step when no device runs this build's kernels: the device is
// asked for only where a step is about to use it.
class GpuBackend : public CpuBackend {
 public:
  void render(const MosaicInput& in, const Region& region, int dst_w, int dst_h, std::vector<uint16_t>& rgb_out,
              const std::function<void(int)>& frame_done) override;
  void convert(const OutputSpec& out, const negicc::PipelineConfig& pc, const float merged_matrix[9],
               const RgbInput& img) override;
};

// The backend of the full-size steps: the device's (which is the CPU's without a device that runs this build's
// kernels), unless --dino_backend cpu, which keeps everything on the CPU, or --check_renderer, whose picture is the
// CPU's. The same rule as the search's passes.
std::unique_ptr<Backend> make_backend(const Options& o);

struct LibRawDeleter {
  void operator()(LibRaw* p) const;
};
using LibRawPtr = std::unique_ptr<LibRaw, LibRawDeleter>;

// One candidate conversion's state, from the search's result through the stages after it (the curve fit, the tone
// plan), the knobs and the roll-off: Scan::cand holds the conversion's; the shadow alternative's is kept apart
// (ShadowCandidate) until solve chooses.
struct CandidateState {
  negicc::ParamSearchResult auto_res;
  // Where the fit runs: the curve fit's re-metered E and fitted g and b on the combined profile, which the
  // conversion takes in place of the search's (auto_res keeps the search's own).
  bool has_curve_params = false;
  negicc::ConversionParams curve_params;
  const negicc::ConversionParams& params() const { return has_curve_params ? curve_params : auto_res.params; }
  // The highlight roll-off of every bundle conversion, measured on the half-size frame as the bracket search measures
  // it: Auto's result and given values in decode, while that frame exists (render frees the mosaic; LibRaw's
  // half-size decode is analysed and gone).
  bool has_rolloff = false;
  float rolloff_x_hi = 1.0f, rolloff_q995 = 0.0f;
  negicc::CurveFitResult curve_fit;
  // A scene picture's CLUT fit (--fit_clut; cells null: none), composed into the bracket's table after the curve
  // fit and before the tone stage's plan.
  negicc::ClutFitResult clut_fit;
  // This run's tone stage: the heads' plan (the curve fit's on its result, or plan_auto_tone_stage's on the search's
  // own result where no fit runs) and the curve solved from it (when tone_stage.planned). tone_stage_ran: a plan was
  // attempted this run (the sidecar then says what came of it).
  negicc::ToneStagePlan tone_stage;
  bool tone_stage_ran = false;
  negicc::TonePlanCurve tone_plan;
  // The tone curve the conversion renders with: this run's tone stage's, a previous run's (the knobs on its sidecar) or
  // given (--tone_stage curve:...); not predicted again on a replay.
  bool has_tone = false;
  negicc::ToneCurve tone_curve;
  // Fitted G/B input curves the conversion's bracket renders through (the input curves part of negicc.h): source
  // "fit" (--fit_curves on: curve_fit has the fit), "auto" (--fit_curves auto, likewise), "cli" (recorded curves given
  // to --fit_curves) or empty (none).
  negicc::InputCurves input_curves;
  std::string input_curves_source;
  // The bracket the curves were composed into (-1: none) and its profile before that (the un-curved input tables),
  // from which the knobs compose the curves again at the E, g and b they move to (reanchor_input_curves).
  int curves_base_idx = -1;
  negicc::ParsedFilmProfile curves_base_prof;
  // The knobs' state (--brightness, --tint, --warmth): their solve on this candidate, and the curves re-anchored at it.
  bool has_knob_res = false;             // --brightness, --tint or --warmth solved
  float knob_base[3] = {1.0f, 1.0f, 1.0f};
  negicc::KnobSolveResult knob_res;
  // --brightness on a scene held at the print's exposure: the E brightness alone gives and the g and b searched again
  // there (knob_searched: E, g, b), before the fits made again on them and --tint and --warmth; its residual.
  bool has_knob_searched = false;
  float knob_searched[3] = {1.0f, 1.0f, 1.0f};
  float knob_searched_residual = 0.0f;
  // The curves re-anchored at the knobs' E, g and b, which the bracket renders through after the knobs and the
  // cli_equivalent replays (input_curves stays the record at the knobs' base, as the sidecar keeps it). After
  // --brightness made the curve fit again (refit_after_balance): its curves, re-anchored where --tint or --warmth move
  // its result.
  bool has_knob_curves = false;
  negicc::InputCurves knob_curves;
  double knob_base_a = NAN;   // a print's A before the knobs (recorded as knobs.base.a)
  // A fresh run's conversion without the knobs, which its tone stage check is made on (solve): the roll-off at the
  // knobs' base and the bracket's profile before the knobs re-anchored its curves (a print: its A before the knobs,
  // knob_base_a). Set by the knobs where the tone stage runs and no record is replayed.
  bool has_plain = false;
  float plain_x_hi = 1.0f, plain_q995 = 0.0f;
  bool has_plain_prof = false;
  negicc::ParsedFilmProfile plain_prof;
};

// The search's shadow alternative (ParamSearchResult::shadow) through the stages after the search: one candidate's
// state from them (the curve fit, the tone plan and the roll-off), with its bracket's profile before (prof0) and after
// (prof) the fit composed curves into it.
struct ShadowCandidate : CandidateState {
  int prof_idx = -1;
  negicc::ParsedFilmProfile prof0, prof;
  negicc::ParsedFilmProfile result_prof0;  // in the alternative's: the result's bracket's profile before the stages
};

// The tone stage's clip check of the kept candidate, made in solve; convert takes it instead of checking again.
struct ToneCheck {
  bool valid = false;
  double white_before = 0, black_before = 0;
  negicc::ToneCurve curve;
  negicc::ToneTargets targets;
  double share = 1.0, shadow_share = 1.0;
  bool fell_back = false;  // no share held both ends (Options::tone_fallback chose the curve)
  // Made on the conversion without the knobs: convert takes its curve and counts the shares before the stage on the
  // knobbed image it converts, as a replay does.
  bool without_knobs = false;
};

// The choice between the search's result and its shadow alternative (solve). The shares are of the tone stage's clip
// check sample: white before, black before, white after and black after the stage.
struct ShadowChoice {
  bool checked = false;            // both went through the clip check
  bool kept_alternative = false;   // the alternative was taken
  double result[4] = {0, 0, 0, 0}, alternative[4] = {0, 0, 0, 0};
  double stages_ms = 0.0;          // the alternative's stages after the search
  double check_ms = 0.0;           // the alternative's solve and both candidates' clip checks
  const char* not_checked = nullptr;  // why an alternative was not checked
};

// The scan through the pipeline.
struct Scan {
  LibRawPtr proc;                        // the RAW (its metadata, and its image on the LibRaw path)
  LibRawPtr ps_extra[3];                 // a pixel shift's other three frames
  bool cfa = false;                      // the zero-copy CFA path
  MosaicInput mosaic;                    // on the CFA path
  Region cfa_region;                     // on the CFA path: the frame to render (sensor pixels)
  std::shared_ptr<const negicc::FlatTables> flat_full_tables;  // keeps mosaic.flat's tables alive
  std::vector<uint16_t> rgb3;            // on the CFA path: the rendered frame, 3 samples a pixel
  // On the CFA path with a light of the scan's own: the half-size image the analysis reads, under the profile's light
  // (the views of the search point into it, not into the mosaic).
  std::vector<uint16_t> adapted_half;
  int orig_w = 0, orig_h = 0;            // the sensor size the sidecar records
  std::string input_source = "raw";      // what was read: "raw", "tiff:icc", "jpeg:srgb", "three:raw,raw,raw", ...
  // The camera make and model of the first input (from LibRaw for a RAW/DNG, or TIFF Make/Model tags for a TIFF;
  // empty for a JPEG or a file that states none). camera_compared: a camera_raw_rgb bundle with a camera_models list
  // and a stated model, compared (decode); camera_listed: the list holds the model. When the bundle lists
  // camera_models, its crosstalk correction applies only when camera_listed is true (unlisted or unstated models use
  // the identity).
  std::string camera_make, camera_model;
  bool camera_compared = false, camera_listed = false;
  // The first input's inset crop (inset_crop), which a single RAW, or three captures, is cut to without --roi or
  // --no_crop.
  bool has_inset = false;
  int inset[4] = {0, 0, 0, 0};

  negicc::FrameDetection frame_det;              // --roi auto
  // The format the frame detection that placed the film base's patch looked for (FILM_FORMAT_AUTO: every format, or
  // no detection ran); cli_equivalent gives it as --film_format whenever the detection used one, given or --roi auto's,
  // so that a replay with the explicit --roi reads the same base.
  negicc::FilmFormat base_det_format = negicc::FILM_FORMAT_AUTO;
  int roi[4] = {0, 0, 0, 0};             // the frame in sensor pixels (--roi, or --roi auto's)
  bool has_roi = false;
  int rot_cw = 0;
  bool hflip = false, vflip = false;

  // The film base read from the scan (the film base detector part of negicc.h) for a bundle conversion, as
  // the companion application's Auto reads it when no film base is given; not found: the bundle's.
  negicc::FilmBaseDetection film_base;
  negicc::UncalibratedRgbInfo uncalibrated_rgb;
  negicc::RgbSpanPrecondition span_precond;
  const double* film_base_rgb() const { return film_base.found ? film_base.rgb : nullptr; }
  // The film base given in place of the scan's own (--film_base): read from a capture of unexposed film
  // (the film base part of negicc.h; film_base.source "capture"), or, with --film_base auto, the base a previous run
  // read from a capture and kept in <output>.json (source "sidecar", with that run's capture record as JSON).
  // has_given_base: film_base holds it and the scan's is not read.
  bool has_given_base = false;
  negicc::FilmBaseDetection given_base;
  // On white light, the given base as the decode's first half size reads it, at the scan's exposure, before the camera
  // channels are balanced (ChannelBalance): the base that sets their gains. given_base is the base after them, as the
  // scan's own is read a second time. The capture record keeps it as its decode_rgb (at the capture's exposure) and
  // exposure_scale.
  double given_base_before_balance[3] = {0.0, 0.0, 0.0};
  // A print on a base that is not a capture (print_floor_factor): the base as found, its source ("rebate",
  // "statistics" or "bundle") and the factor it was raised by (film_base holds the raised base; 1: not raised).
  bool print_floor_applied = false;
  double print_floor_found_rgb[3] = {0, 0, 0};
  std::string print_floor_found_source;
  float print_floor_k = 1.0f;
  // The frame the floor read (the picture's): "roi" (the given --roi, or --roi auto's crop), "detected" (no --roi: the
  // frame detector's crop, at or above kBaseMinFrameConf), "inset_crop" (no --roi and no confident detection: the RAW's
  // inset crop, the search's frame) or "whole_scan" (the same with no inset crop, or a --roi auto that fell back to the
  // whole image). The detection's confidence only where the detection decided the
  // frame (a --roi auto that fell back; no --roi, with a detection that maps onto the scan), else -1.
  std::string print_floor_frame;
  float print_floor_frame_conf = -1.0f;
  // The scene at the print's exposure (Setup::scene_at_print): the base the print's search takes there, held no darker
  // than the picture's thinnest film as a print's is (apply_print_floor), while the scene keeps film_base; its factor
  // (1: not raised, or a capture taken as it is). has_scene_print_base false: the bundle's base, as the scene's.
  bool has_scene_print_base = false;
  double scene_print_base[3] = {0.0, 0.0, 0.0};
  float scene_print_base_k = 1.0f;
  // --brightness on a scene held at the print's exposure (brightness_searches_balance): the bracket's slot as the
  // search left it (the profile at t), before the curve fit and the CLUT fit composed anything into it, from which the
  // balance is searched again and the fits are made again at the knob's E.
  bool has_scene_searched_prof = false;
  negicc::ParsedFilmProfile scene_searched_prof;
  bool has_base_capture = false;
  // The capture's base for the frame detector (FilmBaseCapture::unflat_decode_rgb x exposure_scale), when read.
  bool has_detector_base = false;
  double detector_base[3] = {0.0, 0.0, 0.0};
  negicc::FilmBaseCapture base_capture;
  std::string base_capture_json;         // the capture record for the sidecar (film_base.capture)
  // The white-light decode's gains on the camera channels (ChannelBalance); 1, 1, 1: the mosaic was left as it was.
  float balance_gains[3] = {1, 1, 1};

  bool has_auto_res = false;             // the bundle search ran
  // The conversion's candidate: the search's result and the state the stages after it, the knobs and the roll-off
  // leave (CandidateState); decode starts it from prepare's (Setup::has_tone and the rest).
  CandidateState cand;
  int auto_frame_half[4] = {0, 0, 0, 0}; // the frame (x, y, w, h) in the half-size image the search saw
  bool frame_is_whole = false;           // that frame is the whole half-size image
  // The tone stage as convert applied it to the final image (CandidateState::tone_stage has the plan).
  bool tone_applied = false;
  negicc::ToneClip tone_clip;
  negicc::ToneCurve tone_curve;            // the curve applied (the plan's, capped on this image; or the recorded one)
  negicc::ToneTargets tone_targets;        // with this run's plan: the targets it was solved for
  double tone_share = 1.0;         // and the share of the highlight and range moves kept
  double tone_shadow_share = 1.0;  // and of the shadow move
  bool tone_fell_back = false;     // and whether no share held both ends (Options::tone_fallback chose the curve)
  bool tone_moved_nothing = false; // and whether its kept shares moved nothing, so no curve was applied
  // The search's shadow alternative (ParamSearchResult::shadow, as the search returned it), the alternative after its
  // stages (null: none, or already chosen in solve), the choice, and the kept candidate's clip check.
  negicc::ShadowAlternative shadow_search;
  std::shared_ptr<ShadowCandidate> shadow_candidate;
  ShadowChoice shadow_choice;
  ToneCheck tone_check;

  double t_raw_0 = 0.0;                  // timings (ms) the sidecar records
  double t_raw_decode_ms = 0.0, t_frame_det_ms = 0.0, t_auto_ms = 0.0;
  // The bracket analysis on the half-size frame outside Auto's time: the knobs and the roll-off.
  double t_analysis_ms = 0.0;
  double t_full_conversion_ms = 0.0, t_tiff_write_ms = 0.0;
  // The skin stage (--skin), as it ran on the finished picture, and the overlay of its mask on the picture (8-bit RGB
  // of the mask's size) while mask_out has it to write.
  SkinRecord skin;
  std::vector<uint8_t> skin_overlay;
  // Where the full-size steps ran, "cpu" or "gpu": the debayer or the merge of a mosaic (the CPU's for any other
  // decode), and the conversion to the output encoding.
  const char* full_size_decode = "cpu";
  const char* full_size_conversion = "cpu";

  // The scan's exposure: EXIF (of exposure_file, the first input), else LibRaw's, else 1/8 s at ISO 100 (warned once).
  std::string exposure_file;
  bool has_exif_exp = false;
  double exif_shutter_d = 0.0, exif_iso_d = 0.0;
  bool warned_default_exposure = false;
  void scan_exposure(const LibRaw& r, double& shutter_out, double& iso_out);

  // The full-resolution image the conversion runs on: rgb3 on the CFA path, LibRaw's image otherwise.
  RgbInput image();
};

// The conversion parameters: what solve decides, convert applies and write records.
struct Conversion {
  float exposure_comp = 1.0f, gain_g = 1.0f, gain_b = 1.0f;
  unsigned pin_mask = 0;
  float merged_matrix[9] = {0};
  float knee = 0.95f;
  negicc::ShoulderInfo shoulder;
  negicc::ParsedFilmProfile film_prof;
  std::vector<uint8_t> embedded_icc;     // the bracket's ICC profile
  std::string bundle_target_name;
  int bundle_target_idx = -1;
  negicc::DinoSolveResult dino_res;              // the single-profile search
  // With a bundle: E, g and b on the station's scale (what -E, --gain_g and --gain_b take), for cli_equivalent.
  std::optional<std::array<float, 3>> station_params;
  // The film base the sidecar records. A bundle conversion takes the base read from the scan (Scan::film_base), else
  // the bundle's, through the station's merged matrix; the film base scale of the input matrix stays 1.
  std::vector<int> profile_film_base_rgb = {1, 1, 1};
  std::vector<int> sidecar_profile_film_base_rgb;
  std::vector<int> sidecar_film_base_rgb = {1, 1, 1};
  std::string film_base_source = "none";
  OutputSpec out;
  DensityOutput density;                 // with Setup::density
};

int prepare(const Options& o, Setup& s);
int decode(const Options& o, Setup& s, Scan& scan);
// After the last pass of the search (after decode, or where --probe_intent stops): logs the GPU's passes and frees its
// frame copy, and fails when --check_renderer counts a pass outside the renderer or its comparison with the GPU is
// outside the tolerance, before anything is written.
int finish_search_passes(const Options& o, Setup& s);
int begin_conversion(const Options& o, const Setup& s, Conversion& c);
int render(const Options& o, const Setup& s, Scan& scan, Backend& backend);
int solve(const Options& o, Setup& s, Scan& scan, Conversion& c);
int convert(const Options& o, const Setup& s, Scan& scan, Conversion& c, Backend& backend);
// The skin stage on the converted picture, in place (--skin; convert/skin_stage.h): nothing without it.
int skin(const Options& o, Setup& s, Scan& scan, Conversion& c);
int write(const Options& o, const Setup& s, Scan& scan, Conversion& c);

// A previous run's sidecar, read back (sidecar.cc). try_load_cached_sidecar: <output>.json reused for --brightness,
// --tint and --warmth when this build wrote it for the same inputs and arguments apart from the output and the knobs.
// recorded_curve_off_shape: -1 when recorded input curves keep the fit's shape on the bracket they are composed into,
// else the channel that does not (prepare checks --fit_curves' recorded curves with it too). search_runs_on_gpu
// (pipeline.cc): whether this run's search runs its passes on the GPU, which must be where the sidecar's ran.
bool try_load_cached_sidecar(const Options& o, Setup& s);
int recorded_curve_off_shape(const negicc::InputCurves& c, const negicc::ProfileData& pd);
bool search_runs_on_gpu(const Options& o);

// --material virtual, the whole run: a photograph of a scene (one camera RAW) exposed on --film_stock's film as a
// virtual negative (input/virtual_negative.h) at the camera's exposure (its anchor, input/camera_anchor.h) and printed
// on --print's material at the A that shows the film's mid grey at L* 50, with gains 1; written with <output>.json
// (schema negicc.neg_process.virtual/1). 0 on success, 1 after an error.
int run_virtual(const Options& o);

#endif  // NEGICC_PIPELINE_H
