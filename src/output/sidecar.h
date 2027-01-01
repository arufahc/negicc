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

// neg_process's JSON sidecar (neg_process's own; negicc.h does not include it).

#ifndef NEGICC_SIDECAR_H
#define NEGICC_SIDECAR_H

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "libraw/libraw.h"
#include "nlohmann/json_fwd.hpp"
#include "preprocess/film_base.h"
#include "preprocess/frame_detector.h"
#include "profiles/profile_bundle.h"
#include "search/scene_search.h"
#include "search/search_common.h"
#include "search/tone_stage.h"
#include "search/fit_clut.h"
#include "search/fit_curves.h"
#include "convert/skin_stage.h"

// What the sidecar records.
// An input's size and CRC-32 (file_fingerprint), kept so a run hashes each input once: the sidecar loader's check and
// the sidecar writer share it.

struct FileFingerprint {
  bool ok = false;
  uintmax_t size = 0;
  uint32_t crc = 0;
};

// The skin stage as it ran (--skin, convert/skin_stage.h): the settings, the moves applied, the mask and its skin,
// and what changed.
struct SkinRecord {
  bool ran = false;
  std::string arg;                       // --skin's value as given
  negicc::SkinMove given;                // lightness, saturation and hue as given
  negicc::SkinMove applied;              // with the Portra setting's moves added, within the settings' ranges
  bool portra = false;                   // the Portra setting was given
  float portra_strength = 1.0f;
  bool portra_applied = false;           // and found skin cells to read its target from
  double portra_target_lab[3] = {0.0, 0.0, 0.0};
  std::string head_path;                 // the skin head ("[built-in] <name>" or the --dino path), size and CRC-32
  FileFingerprint head_fp;
  std::string adapter;                   // the intent adapter the pass ran with (the Portra setting reads its field)
  int grid_w = 0, grid_h = 0;            // the network's cells
  int cells_half = 0;                    // those at least half skin
  int half_tiles = 0, quarter_tiles = 0; // the closer looks taken (negicc::skin_field)
  int mask_w = 0, mask_h = 0;
  double mask_share = 0.0;               // the mean mask weight over the picture
  int mask_parts_own = 0;                // parts of the mask apart from the rest, with skin colours of their own
  negicc::SkinColours colours;
  double skin_lab[3] = {0.0, 0.0, 0.0};  // the skin's mean colour under the mask, before the move
  negicc::SkinApplied counts;
  std::string mask_out;                  // the overlay's file, when mask_out wrote one
  // mask_in: the painted overlay's file and what was read from it (negicc::SkinEdits), and the share of the picture
  // painted as skin that the mask then holds.
  std::string mask_in;
  double in_skin = 0.0, in_not_skin = 0.0, in_kept = 0.0, in_unread = 0.0, in_difference = 0.0;
  double in_skin_taken = 0.0;
  double mask_share_own = 0.0;           // the mask's share before the corrections
  double ms = 0.0;
};

struct Sidecar {
  std::string output_path;               // the TIFF; the sidecar is <output_path>.json
  std::string search_renderer = "cpu";   // where the search's passes ran; the auto block records it when not the CPU
  int argc = 0;
  char** argv = nullptr;
  const LibRaw* proc = nullptr;          // the camera, ISO and shutter (nullptr: none recorded)
  std::vector<std::string> files;
  std::vector<std::string> bundle_files;  // the ICC files beside a bundle given as a file (bundle_side_files)
  // Each file's fingerprint when this run already took it (the sidecar loader); null or short: taken here.
  const std::vector<FileFingerprint>* file_fingerprints = nullptr;
  int orig_w = 0, orig_h = 0;
  bool half_size = false;
  bool has_roi = false;
  const int* roi = nullptr;              // x, y, w, h when has_roi
  std::string roi_source;
  const negicc::FrameDetection* frame_det = nullptr;  // --roi auto's detection
  std::string film_format;               // the format the base's detection looked for, given or not; or empty
  int rot_cw = 0;
  bool hflip = false, vflip = false;
  int out_w = 0, out_h = 0;
  // The film base: source "rebate" or "statistics" (read from the scan: film_base_detection), "bundle" or "none".
  bool film_base_applied = false;
  std::vector<double> film_base_rgb;
  std::vector<int> profile_film_base_rgb;
  std::string film_base_source;
  // A print on a base that is not a capture (Scan::print_floor_*): the base as found, its source and the factor.
  bool print_floor_applied = false;
  double print_floor_found_rgb[3] = {0, 0, 0};
  std::string print_floor_found_source;
  float print_floor_k = 1.0f;
  double knob_base_a = NAN;   // a print's A before the knobs (knobs.base.a)
  // The frame the floor read (the picture's): "roi" (the given --roi, or --roi auto's crop), "detected" (no --roi: the
  // frame detector's crop, at or above kBaseMinFrameConf), "inset_crop" (no --roi and no confident detection: the RAW's
  // inset crop, the search's frame) or "whole_scan" (the same with no inset crop, or a --roi auto that fell back to the
  // whole image). The detection's confidence only where the detection decided the
  // frame (a --roi auto that fell back; no --roi, with a detection that maps onto the scan), else -1.
  std::string print_floor_frame;
  float print_floor_frame_conf = -1.0f;
  const negicc::FilmBaseDetection* film_base_detection = nullptr;
  const negicc::UncalibratedRgbInfo* uncalibrated_rgb = nullptr;
  const negicc::RgbSpanPrecondition* span_precond = nullptr;
  // The white-light decode's gains on the camera channels before the camera matrix; null: not a white-light decode.
  const float* balance_gains = nullptr;
  std::string profile_path;              // empty: no profile
  bool is_bundle = false;
  std::string bundle_target_name;
  int bundle_target_idx = -1;
  negicc::InputSpace input_space = negicc::InputSpace::kCameraRawRgb;
  const float* merged_matrix = nullptr;
  float exposure_comp = 1.0f, gain_g = 1.0f, gain_b = 1.0f;  // absolute, on the crosstalk (matrix.*)
  const float* station_params = nullptr;  // with a bundle: E, g, b as -E, --gain_g, --gain_b take them
  unsigned pin_mask = 0;
  // A pinned search's given values (Setup::pinned_search): -E, --gain_g and --gain_b as given (those pin_mask names)
  // and the --target bracket (-1: none), which a replay that runs the search again holds as this run did.
  float pin_values[3] = {1.0f, 1.0f, 1.0f};
  int pin_target = -1;
  float knee = 0.95f;
  negicc::ShoulderInfo shoulder;
  const negicc::DinoSolveResult* dino = nullptr; // the single-profile search, when it ran
  std::string dino_model, dino_backend, dino_arg;
  std::string dino_backend_arg;   // --dino_backend when given other than auto (where the search's passes run)
  bool dino_iters_given = false;
  int dino_iters = 4;
  const negicc::ParamSearchResult* auto_res = nullptr;  // the bundle search, when it ran
  const int* auto_frame_half = nullptr;
  std::string cached_auto_json_str;      // preserved "auto" JSON when reusing a sidecar
  std::string shadow_json_str;           // the search's shadow alternative and the choice (auto.shadow_alternative)
  std::string cached_dino_json_str;      // preserved "dino" JSON when reusing a sidecar
  std::string cached_intent_field_json_str;  // preserved "intent_field" JSON when reusing a sidecar
  std::string cached_input_curves_json_str;  // preserved "input_curves" JSON when reusing a sidecar
  std::string cached_print_search_json_str;  // preserved "profile.print.search" JSON when reusing a sidecar
  double cached_dino_views_ms = 0.0, cached_dino_render_ms = 0.0;
  double cached_dino_infer_ms = 0.0, cached_dino_search_ms = 0.0;
  bool has_knobs = false;
  float brightness = 0.0f, tint = 0.0f, warmth = 0.0f;
  float knob_base[3] = {1.0f, 1.0f, 1.0f};
  negicc::KnobSolveResult knob_res;
  // CandidateState::has_knob_searched, knob_searched and knob_searched_residual (knobs.searched; null without).
  bool has_knob_searched = false;
  float knob_searched[3] = {1.0f, 1.0f, 1.0f};
  float knob_searched_residual = 0.0f;
  std::string colorspace;
  std::string input_profile;             // --input_profile when given, empty otherwise
  double t_raw_decode_ms = 0.0, t_frame_det_ms = 0.0, t_full_conversion_ms = 0.0, t_tiff_write_ms = 0.0;
  double t_auto_ms = 0.0;
  double t_analysis_ms = 0.0;  // Scan::t_analysis_ms
  // Fitted G/B input curves of the conversion's bracket (the input curves part of negicc.h): source "fit"
  // (--fit_curves on, with curve_fit), "auto" (likewise) or "cli" (recorded curves given to --fit_curves); empty: none.
  std::string input_curves_source;
  const negicc::InputCurves* input_curves = nullptr;
  const negicc::CurveFitResult* curve_fit = nullptr;
  // The models the search ran with: the intent adapter, the neutral head and the tone heads ("[built-in] <name>" or
  // the path --dino gave, with the file's size and CRC-32; empty: not loaded). A run that reused a previous sidecar
  // keeps that run's record (cached_heads_json_str).
  std::string head_path[3];
  FileFingerprint head_fp[3];
  std::string cached_heads_json_str;
  // The tone curve the conversion rendered with (curve_fit's, or replayed; null: none), whether it was applied to the
  // final image, and the clipping it measured.
  // A replay ("knobs" or "cli", else empty).
  std::string replay_source;
  const negicc::ToneCurve* tone_curve = nullptr;
  const negicc::ToneTargets* tone_targets = nullptr;  // this run's plan, as applied: its targets and highlight share
  // This run's tone stage, when it was planned (after the curve fit, or after the search where no fit runs): the
  // heads' plan and the curve the conversion solved from it.
  const negicc::ToneStagePlan* tone_stage_plan = nullptr;
  const negicc::TonePlanCurve* tone_plan = nullptr;
  double tone_share = 1.0;
  double tone_shadow_share = 1.0;
  // The rule that chose the curve where no share of the moves held both ends ("shadows_first", "highlights_first" or
  // "least_total"); null where a share held.
  const char* tone_fallback = nullptr;
  bool tone_applied = false;
  // This run's plan kept shares that move nothing (tone_moves_nothing), so no curve was applied: the record says so,
  // with the shares, the targets and the clipping, and the replay converts without the stage.
  bool tone_moved_nothing = false;
  const SkinRecord* skin = nullptr;      // the skin stage, when --skin ran it
  std::string skin_head_file;            // --dino skin:<file>, the skin head given in place of the built-in one
  const negicc::ToneClip* tone_clip = nullptr;
  // The curves the cli_equivalent replays when they differ from input_curves (re-anchored at the knobs' E, g and b);
  // null: input_curves.
  const negicc::InputCurves* cli_input_curves = nullptr;
  // A film base read from a capture (--film_base; film_base_source "capture", or "sidecar" when a previous run's is
  // taken): the capture's record as JSON (film_base.capture). Empty: none.
  std::string film_base_capture_json;
  // The density output's record (the print part of negicc.h, schema negicc.density/1) as JSON, also in the file.
  // Empty: none.
  std::string density_json;
  std::string used_json;                 // what the conversion used (conversion_used in pipeline.cc)
  bool density_fit_off = false;      // a white-light density run with --fit_curves off: its replay keeps it
  bool print_fit_off = false;        // a white-light print with a picture output and --fit_curves off: likewise
                                     // (the print fitted no curves of its own)
  // --fit_clut other than auto ("on" or "off"), on a print: its replay keeps it. Null: auto.
  const char* fit_clut_arg = nullptr;
  // The print's CLUT fit (--fit_clut; null: none): its cells as built, the CLUT fit and its time (0: a reused run's).
  const negicc::ClutFitCells* clut_fit_cells = nullptr;
  const negicc::ClutFit* clut_fit = nullptr;
  double clut_fit_ms = 0.0;
  bool clut_fit_scene = false;          // a scene picture's: composed for this roll-off and encoding
  // A scene picture with a CLUT fit replays as a print does (its search run again): --fit_curves off and the
  // --tone_stage given (null: auto) are kept.
  bool scene_fit_off = false;
  const char* scene_tone_arg = nullptr;
  // A scene held at the default print's exposure (ParamSearchResult::print_exposure): it replays as a
  // scene with a CLUT fit does (its search run again, which runs the print's), since its bracket position is not a
  // value --target takes. The auto block's print_exposure records it, with the print's material and the
  // factor its base was raised by for the print's search (Scan::scene_print_base_k).
  bool scene_at_print = false;
  int scene_print_target = -1;   // the bracket --target gave it there, or -1: its place is the print's A's own
  std::string scene_print_id;
  float scene_print_base_k = 1.0f;
  float clut_fit_x_hi = 1.0f;
  int clut_fit_encoding = 0;
  bool clut_fit_keeps_outside = false;
  // --print, on a picture or a density output: the value its replay gives (print_settings_value), so a density run's
  // base floor (raised only with --print) and its CLF are made again. Empty: no --print.
  std::string print_value;
  std::string print_settings;        // the print's settings (print_settings_record), JSON; empty without a print
  std::string print_id, print_name;  // --print with a picture output: the print ICC that replaced the chart profiles
  // A picture output (-P srgb, srgb-g10, clay, large, an ICC profile; not a density): "print" or "scene"
  // (output.picture), and how it was chosen (output.picture_choice): "--print", "--scene", "default", or, for the
  // default print where the profile cannot print, "scene: the profile cannot print (<why>)". Empty: no picture output.
  std::string picture, picture_choice;
  // The scene's render, without a print or density: its cli_equivalent gives --scene, so that its replay (given values)
  // is the scene picture and not the default print.
  bool scene = false;
  std::string print_file, print_file_sha256;  // a spektrafilm print profile given by its path: the path and its SHA-256
  std::string print_greys_not_held;  // why the print's greys are not held neutral (PrintNeutral::not_held); else empty
  bool print_greys_own = false;      // a table material: its greys are its own, not corrected
  // The print's mid grey A (NaN without a print), the chosen bracket's A_mid, and the search's A0 (the A at which
  // the frame's log-average cell prints at L* 50).
  double print_a = NAN, print_bracket_a_mid = NAN, print_a0 = NAN;
  double print_tilt[3] = {NAN, NAN, NAN};   // the brackets' tilt at the A the print used (print_tilt_at)
  // The paper's white the print is relative to (PCS D50).
  double print_paper_xyz[3] = {negicc::kPcsWhite[0], negicc::kPcsWhite[1], negicc::kPcsWhite[2]};
  bool print_searched = false, print_converged = false;
  int print_steps = 0;
  float print_target_l = 0.0f, print_above_knee = 0.0f;
  // ContinuousPrintResult's shares: past_knee and past_cut at E (the matrix at E alone), above_white and at_white at
  // the result.
  float print_past_knee[3] = {0, 0, 0}, print_past_cut[3] = {0, 0, 0};
  float print_above_white[3] = {0, 0, 0}, print_at_white[3] = {0, 0, 0};
  bool print_a0_at_end = false;
  float print_last_move[3] = {0, 0, 0};
  std::string print_stopped_by;
  bool print_gains_held = false;         // the search held g and b at 1 (PrintMaterial::gains_held)
  std::string donor_bundle_key;          // reference camera/light bundle for unprofiled stocks; empty when profiled
  bool print_a_is_apd = true;            // false when A is on a synthetic neutral density scale rather than SMPTE APD
  bool grey_balance_synthesized = false; // true when grey_balance_curves were synthesised from film_model at runtime
};

// Writes <output_path>.json: what neg_process read and did (schema negicc.neg_process.sidecar/1).
// The build's version (git describe), as the sidecar's tool.version records it.
const char* neg_process_version();

// A file's size and CRC-32 (zlib), as the sidecar records each input (inputs.raw_file_stats). False when unreadable.
bool file_fingerprint(const std::string& path, uintmax_t& size, uint32_t& crc);
// The same for bytes in memory (a built-in model).
FileFingerprint memory_fingerprint(const void* data, size_t size);

// Writes the sidecar of <output> (<output>.json) to path, its staged path; false, after an error, when it cannot be
// written (the run then fails).
bool write_json_sidecar(const Sidecar& sc, const std::string& path);

// A sidecar's auto.print_exposure (p), the scene held at the print's exposure, read into px: A, t and E. False with
// why, so that the search runs again, when one is missing or not a number, t lies outside 1 to n_brackets, E is not
// positive, or the record holds a print's gains or curves (g, b, curves), which the scene does not take.
bool read_print_exposure(const nlohmann::ordered_json& p, int n_brackets, negicc::PrintExposure& px, std::string& why);

// The ICC files beside a bundle given as a file (a split bundle's brackets), as paths; none for a built-in
// bundle or one that holds its profiles inline (sidecar.cc).
std::vector<std::string> bundle_side_files(const negicc::ProfileBundle& b);

#endif  // NEGICC_SIDECAR_H
