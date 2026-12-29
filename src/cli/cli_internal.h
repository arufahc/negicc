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

// Internal helpers and shared stage state for neg_process's CLI pipeline translation units
// (prepare.cc, analyse.cc, decode.cc, export.cc, virtual.cc). Not part of the library API.

#ifndef NEGICC_CLI_INTERNAL_H
#define NEGICC_CLI_INTERNAL_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "cli/pipeline.h"
#include "nlohmann/json.hpp"

// What the conversion used, logged once and written to the sidecar as "used", and the search's shadow alternative with
// the choice between the two candidates, as the sidecar records them (defined in sidecar.cc).
nlohmann::ordered_json conversion_used(const Options& o, const Setup& s, const Scan& scan, const Conversion& c);
nlohmann::ordered_json shadow_alternative_json(const negicc::ShadowAlternative& sa, const ShadowChoice& ch);

// decode's locals that its functions share (the film base's reading, the frame finders, the analysis), held by
// decode and passed to them.
struct DecodeShared {
  // The frame detection the film base reads with a given --roi on the white-light decode (find_frame, decode.cc).
  negicc::FrameDetection base_det;
  bool has_base_det = false;
  // The size of the mosaic the frame detector ran on (its boxes are in those pixels), for the base patch's scale.
  int det_sensor_w = 0, det_sensor_h = 0;
  // Whether the search looks for a shadow alternative (decode sets it before the search).
  bool shadow_possible = false;
  // --roi auto's frame detection parameters (decode sets them).
  negicc::FrameDetectionParams det_params;
  // The scan's own light (tri,...): the half-size image of analyse is under the profile's light, its flat field divided
  // already, and the clipping level it was converted against, which the decoded image is converted against too (the two
  // are in the same units: the film base read from the one applies to the other).
  bool half_adapted = false;
  double half_white = 0.0;
};

// Rows given with -r, -g and -b that leave the crosstalk correction, as it applies, not invertible.
inline constexpr char kRowsNotInvertible[] =
    "-r, -g and -b: the crosstalk correction matrix is not an invertible 3x3 of numbers within float range (its "
    "float determinant a normal float)\n";

// The skin stage's models (--skin): its head, and the intent adapter its pass runs the backbone with, whose field
// the Portra setting reads.
inline constexpr const char* kSkinHeadFile = "models/skin_head/skin_head.bin";
inline constexpr const char* kSkinAdapterDir = "models/dinov3-small_portra400";

// Whether -P makes its decisions as -P srgb does: srgb itself, and clay / large, which write the sRGB render's
// decisions (the search, the curve fit, the tone stage, the shadow alternative and their checks, all made on the sRGB
// render) in ClayRGB or LargeRGB without the sRGB gamut's clamp at 0 (negicc.h convert_pixel_wide).
inline bool decides_as_srgb(const std::string& colorspace) {
  return colorspace == "srgb" || colorspace == "clay" || colorspace == "large";
}

// The picture's output keeps what lies outside linear sRGB's [0, 1] (-P clay, -P large, an ICC profile), which the
// sRGB encodings (srgb, srgb-g10 and srgb-linear, every sample format) hold to it (encode_output): a scene's CLUT fit
// is composed for it so (ClutFit::apply_linear_srgb's keeps_outside).
inline bool keeps_outside_srgb(const Options& o, const Setup& s) {
  return !s.density && !o.colorspace.empty() && o.colorspace != "srgb" && o.colorspace != "srgb-g10" &&
         o.colorspace != "srgb-linear";
}

inline bool adapts_light(const Setup& s) { return s.light_adapt.on && !s.light_adapt.identity; }

// --brightness on a scene held at the print's exposure, on either light: the knob sets the E the scene is held at, its
// g and b are searched again there, and the curve fit and the CLUT fit, where they run, are made again on that result
// as after the search (solve_knobs_and_rolloff), so the picture is the one the pipeline makes at that exposure. So such
// a run searches, and reuses no previous run's result.
inline bool brightness_searches_balance(const Options& o, const Setup& s) {
  return o.knobs_given && o.brightness != 0.0f && s.scene_at_print;
}

// Active synthesized profile per candidate (keeps Setup::bundle immutable after load).
inline const negicc::ParsedFilmProfile& active_profile(const Setup& s, const Scan& scan, int idx) {
  if (scan.cand.active_prof_idx == idx) return scan.cand.active_prof;
  return s.bundle.targets[idx].film_prof;
}

inline negicc::ParsedFilmProfile& ensure_active_profile(const Setup& s, Scan& scan, int idx) {
  if (scan.cand.active_prof_idx != idx) {
    scan.cand.active_prof = s.bundle.targets[idx].film_prof;
    scan.cand.active_prof_idx = idx;
  }
  return scan.cand.active_prof;
}

// The state the stages after the search leave for one candidate (ShadowCandidate), and putting it back.
inline void capture_candidate(const Scan& scan, ShadowCandidate& k) {
  static_cast<CandidateState&>(k) = scan.cand;
  k.auto_res.shadow = negicc::ShadowAlternative{};
}

inline void restore_candidate(Scan& scan, const ShadowCandidate& k) {
  scan.cand = static_cast<const CandidateState&>(k);
}

// What the warnings about an estimated or clipped film base offer on TriLED and white light.
inline const char* triled_base_remedy(const Options& o) {
  return o.input_mode == negicc::InputMode::kRaw ? "give --film_base <capture of this roll's unexposed film>"
                                                 : "a capture of this roll's unexposed film (--film_base) needs the "
                                                   "frame as a single CFA RAW or a pixel shift capture";
}

inline const char* white_base_remedy(const Options& o) {
  if (o.input_mode == negicc::InputMode::kRaw)
    return "give --film_base <capture of this roll's unexposed film>, or scan with unexposed film (the rebate) in view "
           "beside the frame";
  if (o.files.size() == 1 && (o.input_mode == negicc::InputMode::kLinearDng || o.input_mode == negicc::InputMode::kRgbFile))
    return "scan with unexposed film (the rebate) in view beside the frame (a capture of unexposed film, --film_base, "
           "needs the frame as a single CFA RAW)";
  return "a capture of unexposed film (--film_base) needs the frame as a single CFA RAW, and a base read from the "
         "rebate a single RAW, linear DNG or RGB image with unexposed film in view beside the frame";
}

// Why the scan's rebate gave no base, as the frame detector says it: " (the detector: <reason>)", or nothing.
inline std::string rebate_reason(const negicc::FilmBaseDetection& fb) {
  return fb.reason.empty() ? std::string() : " (the detector: " + fb.reason + ")";
}

// Defined in prepare.cc
negicc::PreviewRenderer* search_renderer(const Options& o, const Setup& s);
void adapt_scan_light(const Setup& s, uint16_t* pixels, size_t count, int channels, double white);
bool keep_clut_fit(Setup& s, const negicc::ClutFitCells& cells, const std::vector<float>& mu,
                   const std::vector<float>& sigma, double ms);

// Defined in analyse.cc
void warn_base_from_clipped_light(const Options& o, const Scan& scan);
void detect_base(const Options& o, const Setup& s, Scan& scan, const negicc::RgbView& half,
                 const negicc::FrameDetection* det, int sensor_w, int sensor_h, float white);
void take_detected_frame(Scan& scan, int full_w, int full_h);
void print_frame_detection(const Setup& s, const Scan& scan);
void balance(const Options& o, Setup& s, Scan& scan, DecodeShared& d, const LibRaw& raw, float k[3]);
bool analyse_frame(const Options& o, Setup& s, Scan& scan, const DecodeShared& d, const negicc::RgbView& frame,
                   const negicc::RgbView& half, const negicc::FrameDetection* det, int sensor_w, int sensor_h,
                   double scan_shutter_s, double scan_iso);
bool analyse(const Options& o, Setup& s, Scan& scan, DecodeShared& d, const LibRaw& raw);

// Defined in export.cc
bool choose_output_space(const Options& o, const Setup& s, negicc::OutputSpec& out);

#endif  // NEGICC_CLI_INTERNAL_H
