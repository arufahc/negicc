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


// neg_process input decoding and full-resolution mosaic rendering: RAW/DNG/pixel-shift/RGB decode, sidecar film base
// lookup, frame detection, orientation, and debayer/merge orchestration (decode, begin_conversion, render).

#include <omp.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "libraw/libraw.h"
#include "common.h"
#include "input/raw_input.h"
#include "input/rgb_input.h"
#include "preprocess/debayer.h"
#include "cli/cli_internal.h"
#include "nlohmann/json.hpp"

// ---- The scan's own helpers -----------------------------------------------------------------------------------------

void LibRawDeleter::operator()(LibRaw* p) const {
  if (!p) return;
  p->free_image();
  delete p;
}

void Scan::scan_exposure(const LibRaw& r, double& shutter_out, double& iso_out) {
  const bool have_shutter = (has_exif_exp && exif_shutter_d > 0.0) || r.imgdata.other.shutter > 0;
  const bool have_iso = (has_exif_exp && exif_iso_d > 0.0) || r.imgdata.other.iso_speed > 0;
  shutter_out = (has_exif_exp && exif_shutter_d > 0.0)
                    ? exif_shutter_d
                    : (r.imgdata.other.shutter > 0 ? (double)r.imgdata.other.shutter : negicc::kDefaultScanShutterS);
  iso_out = (has_exif_exp && exif_iso_d > 0.0)
                ? std::round(exif_iso_d)
                : (r.imgdata.other.iso_speed > 0 ? std::round((double)r.imgdata.other.iso_speed) : negicc::kDefaultScanIso);
  if ((!have_shutter || !have_iso) && !warned_default_exposure) {
    warned_default_exposure = true;
    negicc::log_warn("Missing EXIF exposure metadata in %s; falling back to %.4g s, ISO %.0f\n",
            negicc::control_escaped(exposure_file).c_str(), shutter_out, iso_out);
  }
}

negicc::RgbInput Scan::image() {
  negicc::RgbInput img;
  img.width = proc->imgdata.sizes.iwidth;
  img.height = proc->imgdata.sizes.iheight;
  if (!rgb3.empty()) {
    img.pixels = rgb3.data();
    img.channels = 3;
  } else {
    img.pixels = &proc->imgdata.image[0][0];
    img.channels = 4;
  }
  return img;
}


// What a film base capture was read with, which a later run must share to take its base from the sidecar: the flat
// field (its file's size and CRC-32; null for none) and the crosstalk matrix.
static nlohmann::ordered_json film_base_read_with(const Options& o, const Setup& s) {
  nlohmann::ordered_json j;
  if (o.flat.empty()) {
    j["flat"] = nullptr;
  } else {
    uintmax_t size = 0;
    uint32_t crc = 0;
    const bool ok = file_fingerprint(o.flat, size, crc);
    j["flat"] = ok ? nlohmann::ordered_json({{"size", size}, {"crc32", crc}}) : nlohmann::ordered_json("unreadable");
  }
  nlohmann::ordered_json xt = nlohmann::ordered_json::array();
  for (int i = 0; i < 9; ++i)
    xt.push_back(s.bundle.has_crosstalk ? s.bundle.crosstalk_matrix_d[i] : (i % 4 == 0 ? 1.0 : 0.0));
  j["crosstalk"] = xt;
  j["bundle"] = s.bundle.key;
  return j;
}

// --film_base auto: the film base a previous run of this output read from a capture (its <output>.json has
// film_base.source "capture", or "sidecar" when it took it the same way), when that run converted these input files
// (their names, sizes and CRC-32s) with this flat field and this crosstalk correction, which the base was read
// through, under the same light (the profile's input space), and on white light with the same bundle, whose film base
// the reading after the balance was balanced to (the capture's read_with.bundle). The scan's own base is then not
// read; a record of another light or white-light bundle is left with a warning. A base read from the scan is not
// taken from the sidecar: reading it again gives it bit for bit, while the sidecar's ten digits would not. A sidecar
// that cannot be read is left alone.
static void load_sidecar_film_base_checked(const Options& o, Setup& s, Scan& scan, const std::string& sidecar_path,
                                           const nlohmann::ordered_json& j) {
  if (!j.is_object() || !j.contains("schema") || !j["schema"].is_string() ||
      j["schema"].get<std::string>() != "negicc.neg_process.sidecar/1") {
    return;
  }
  if (!j.contains("film_base") || !j["film_base"].is_object()) return;
  const auto& fb = j["film_base"];
  if (!fb.contains("source") || !fb["source"].is_string()) return;
  const std::string source = fb["source"].get<std::string>();
  if (source != "capture" && source != "sidecar") return;
  // The base in the film base space of the run that read it: through its flat field and crosstalk correction, and on
  // white light also before the camera channels' balance, which sets their gains: the capture record's decode_rgb (the
  // capture's first reading, at its exposure) times its exposure_scale. A white-light record without them (a base read
  // from the scan) gives none.
  const auto cap = fb.contains("capture") && fb["capture"].is_object() ? fb["capture"] : nlohmann::ordered_json();
  const auto cap_dec = cap.is_object() && cap.contains("decode_rgb") ? cap["decode_rgb"] : nlohmann::ordered_json();
  const auto cap_scale = cap.is_object() && cap.contains("exposure_scale") ? cap["exposure_scale"]
                                                                           : nlohmann::ordered_json();
  if (s.white_light && (!cap_dec.is_array() || cap_dec.size() != 3 || !cap_dec[0].is_number() ||
                        !cap_dec[1].is_number() || !cap_dec[2].is_number() || !(cap_dec[0].get<double>() > 0.0) ||
                        !(cap_dec[1].get<double>() > 0.0) || !(cap_dec[2].get<double>() > 0.0) ||
                        !cap_scale.is_number() || !(cap_scale.get<double>() > 0.0))) {
    return;
  }
  std::string why;
  const auto rgb = fb.contains("film_base_rgb") ? fb["film_base_rgb"] : nlohmann::ordered_json();
  if (!rgb.is_array() || rgb.size() != 3 || !rgb[0].is_number() || !rgb[1].is_number() || !rgb[2].is_number() ||
      !(rgb[0].get<double>() > 0.0) || !(rgb[1].get<double>() > 0.0) || !(rgb[2].get<double>() > 0.0)) {
    why = "it records no positive film base";
  }
  const auto inputs = j.contains("inputs") ? j["inputs"] : nlohmann::ordered_json();
  const auto files = inputs.is_object() && inputs.contains("raw_files") ? inputs["raw_files"]
                                                                         : nlohmann::ordered_json();
  const auto stats = inputs.is_object() && inputs.contains("raw_file_stats") ? inputs["raw_file_stats"]
                                                                              : nlohmann::ordered_json();
  if (why.empty() && (!files.is_array() || files.size() != o.files.size() || !stats.is_array() ||
                      stats.size() != o.files.size())) {
    why = "it converted other files";
  }
  if (why.empty()) {
    if (s.input_fingerprints.size() != o.files.size()) s.input_fingerprints.assign(o.files.size(), FileFingerprint{});
    for (size_t i = 0; why.empty() && i < o.files.size(); ++i) {
      FileFingerprint& fp = s.input_fingerprints[i];
      if (!fp.ok) fp.ok = file_fingerprint(o.files[i], fp.size, fp.crc);
      const auto& st = stats[i];
      if (!files[i].is_string() || !negicc::paths_match(files[i].get<std::string>(), o.files[i])) {
        why = "it converted other files";
      } else if (!st.is_object() || !st.contains("size") || !st["size"].is_number_unsigned() ||
                 !st.contains("crc32") || !st["crc32"].is_number_unsigned() || !fp.ok ||
                 st["size"].get<uintmax_t>() != fp.size || st["crc32"].get<uint32_t>() != fp.crc) {
        why = o.files[i] + " is not the file it converted";
      }
    }
  }
  if (why.empty()) {
    const nlohmann::ordered_json now = film_base_read_with(o, s);
    const auto was = cap.is_object() && cap.contains("read_with") ? cap["read_with"] : nlohmann::ordered_json();
    if (!was.is_object()) {
      why = "it does not record the flat field and crosstalk correction the base was read with";
    } else if (!was.contains("flat") || was["flat"] != now["flat"]) {
      why = "the base was read with another flat field";
    } else if (!was.contains("crosstalk") || was["crosstalk"] != now["crosstalk"]) {
      why = "the base was read with another crosstalk correction";
    }
  }
  // Another light, or on white light another bundle: the record does not apply, which is said on stderr.
  std::string mismatch;
  if (why.empty()) {
    const auto prof = j.contains("profile") && j["profile"].is_object() ? j["profile"] : nlohmann::ordered_json();
    const auto space = prof.is_object() && prof.contains("input_space") ? prof["input_space"]
                                                                        : nlohmann::ordered_json();
    const std::string now_space = to_string(s.bundle.input_space);
    const auto was = cap.at("read_with");
    if (!space.is_string() || space.get<std::string>() != now_space) {
      mismatch = "it was read under another light (input space " +
                 (space.is_string() ? negicc::control_escaped(space.get<std::string>()) : std::string("not recorded")) +
                 ", this run " + now_space + ")";
    } else if (s.white_light && (!was.contains("bundle") || !was["bundle"].is_string() ||
                                 was["bundle"].get<std::string>() != s.bundle.key)) {
      mismatch = "it was read with another white-light bundle (" +
                 (was.contains("bundle") && was["bundle"].is_string()
                      ? negicc::control_escaped(was["bundle"].get<std::string>())
                      : std::string("not recorded")) +
                 ", this run " + negicc::control_escaped(s.bundle.key) + "), whose film base it was balanced to";
    }
  }
  if (!mismatch.empty()) {
    negicc::log_warn("not taking the film base of %s: %s; reading it from the scan\n", negicc::control_escaped(sidecar_path).c_str(),
             mismatch.c_str());
    return;
  }
  if (why.empty()) {
    const auto dec = fb.contains("decode_rgb") ? fb["decode_rgb"] : nlohmann::ordered_json();
    if (dec.is_array() && dec.size() == 3 && dec[0].is_number() && dec[1].is_number() && dec[2].is_number() &&
        !(dec[0].get<double>() > 0.0 && dec[1].get<double>() > 0.0 && dec[2].get<double>() > 0.0)) {
      why = "it records a film base decode_rgb that is not positive";
    }
  }
  if (!why.empty()) {
    negicc::log_info("Not taking the film base of %s: %s; reading it from the scan\n", negicc::control_escaped(sidecar_path).c_str(),
             negicc::control_escaped(why).c_str());
    return;
  }
  scan.has_given_base = true;
  scan.given_base = negicc::FilmBaseDetection{};
  scan.given_base.found = true;
  scan.given_base.source = "sidecar";
  for (int c = 0; c < 3; ++c) scan.given_base.rgb[c] = rgb[c].get<double>();
  for (int c = 0; c < 3; ++c) {
    scan.given_base_before_balance[c] =
        s.white_light ? cap_dec[c].get<double>() * cap_scale.get<double>() : 0.0;   // as read_..._capture gives it
  }
  const auto dec = fb.contains("decode_rgb") ? fb["decode_rgb"] : nlohmann::ordered_json();
  if (dec.is_array() && dec.size() == 3 && dec[0].is_number() && dec[1].is_number() && dec[2].is_number()) {
    for (int c = 0; c < 3; ++c) scan.given_base.decode_rgb[c] = dec[c].get<double>();
  }
  // The frame detector's base, as the capture gave it: the record's unflat_decode_rgb times its exposure_scale (RGB
  // LED). A record without it, written before it was recorded, leaves the detector to estimate its own base.
  const auto unflat = cap.is_object() && cap.contains("unflat_decode_rgb") ? cap["unflat_decode_rgb"]
                                                                          : nlohmann::ordered_json();
  if (!s.white_light && unflat.is_array() && unflat.size() == 3 && unflat[0].is_number() && unflat[1].is_number() &&
      unflat[2].is_number() && unflat[0].get<double>() > 0.0 && unflat[1].get<double>() > 0.0 &&
      unflat[2].get<double>() > 0.0 && cap_scale.is_number() && cap_scale.get<double>() > 0.0) {
    scan.has_detector_base = true;
    for (int c = 0; c < 3; ++c) scan.detector_base[c] = unflat[c].get<double>() * cap_scale.get<double>();
  }
  scan.base_capture_json = cap.dump();
  negicc::log_info("Film base (a previous run's capture, from %s; --film_base scan reads the scan's own): R=%.1f G=%.1f "
           "B=%.1f\n", negicc::control_escaped(sidecar_path).c_str(), scan.given_base.rgb[0], scan.given_base.rgb[1],
           scan.given_base.rgb[2]);
}

static void load_sidecar_film_base(const Options& o, Setup& s, Scan& scan) {
  const std::string sidecar_path = o.output + ".json";
  if (!negicc::is_regular_file(sidecar_path)) return;
  std::ifstream ifs(sidecar_path);
  if (!ifs.is_open()) return;
  const nlohmann::ordered_json j = nlohmann::ordered_json::parse(ifs, nullptr, false);
  try {
    load_sidecar_film_base_checked(o, s, scan, sidecar_path, j);
  } catch (const std::exception& e) {  // a field of the wrong type: the sidecar gives no base
    scan.has_given_base = false;
    scan.has_detector_base = false;
    scan.base_capture_json.clear();
    negicc::log_info("Not taking the film base of %s: it cannot be read (%s); reading it from the scan\n",
             negicc::control_escaped(sidecar_path).c_str(), negicc::control_escaped(e.what()).c_str());
  }
}


// The frame detection of --roi auto, given the capture's base in the detector's units (sample / white of the mosaic it
// reads) when there is one (detect_film_frame_given_base).
static void detect_frame_given_base(const Scan& scan, const negicc::FilmImage& mosaic, negicc::FrameDetectionParams& p,
                                    negicc::FrameDetection& det) {
  const bool given = scan.has_detector_base && mosaic.white > 0.0f;
  double fb[3] = {0.0, 0.0, 0.0};
  for (int c = 0; c < 3 && given; ++c) fb[c] = scan.detector_base[c] / mosaic.white;
  negicc::detect_frame_or_fallback(mosaic, p, det, given ? fb : nullptr);
}

static bool find_frame_given(const Options& o, Scan& scan, DecodeShared& d, LibRaw& raw, int roi[4]) {
  negicc::FrameDetection& base_det = d.base_det;
  bool& has_base_det = d.has_base_det;
  int& det_sensor_w = d.det_sensor_w;
  int& det_sensor_h = d.det_sensor_h;
  negicc::FilmImage mosaic;
  if (negicc::film_image_from_raw(raw, mosaic)) {
    negicc::FrameDetectionParams base_params;
    if (o.film_format_given) base_params.format = o.film_format;  // else every format, as the station
    negicc::detect_film_frame(mosaic, base_params, base_det);
    has_base_det = true;
    scan.base_det_format = base_params.format;
    det_sensor_w = mosaic.width;
    det_sensor_h = mosaic.height;
  }
  roi[0] = roi[1] = roi[2] = roi[3] = 0;   // only looked: the given roi stays
  return true;
}

static bool find_frame_auto(Scan& scan, DecodeShared& d, LibRaw& raw, int roi[4]) {
  int& det_sensor_w = d.det_sensor_w;
  int& det_sensor_h = d.det_sensor_h;
  negicc::FrameDetectionParams& det_params = d.det_params;
  const double t_det_0 = omp_get_wtime();
  negicc::FilmImage mosaic;
  if (!negicc::film_image_from_raw(raw, mosaic)) {
    negicc::log_error("--roi auto needs a CFA RAW whose margins lie inside the raw buffer\n");
    return false;
  }
  det_params.crop_align = mosaic.step;
  detect_frame_given_base(scan, mosaic, det_params, scan.frame_det);
  scan.base_det_format = det_params.format;   // read_base takes this detection for the base
  // A given axis (--roi auto h|v) places the frame only. The film base reads the detection a given --roi's does, on
  // the format found and without the axis, as the CFA path's does (detect_cfa_film_base): the replay gives the frame
  // and the format, not the axis, and has to read the same base.
  if (det_params.axis_hint) {
    negicc::FrameDetectionParams base_params;
    base_params.format = det_params.format;
    negicc::detect_film_frame(mosaic, base_params, d.base_det);
    d.has_base_det = true;
    scan.base_det_format = base_params.format;
  }
  scan.t_frame_det_ms = (omp_get_wtime() - t_det_0) * 1000.0;
  det_sensor_w = mosaic.width;
  det_sensor_h = mosaic.height;
  take_detected_frame(scan, mosaic.width, mosaic.height);
  for (int i = 0; i < 4; ++i) roi[i] = scan.roi[i];
  return true;
}

// The scan's starting values: prepare's candidate, and the frame and orientation the options give.
static void start_scan(const Options& o, const Setup& s, Scan& scan) {
  // The candidate starts from prepare's tone curve, input curves, and synthesized replay profile.
  scan.cand.has_tone = s.has_tone;
  scan.cand.tone_curve = s.tone_curve;
  scan.cand.input_curves_source = s.input_curves_source;
  scan.cand.input_curves = s.input_curves;
  scan.cand.curves_base_idx = s.curves_base_idx;
  scan.cand.curves_base_prof = s.curves_base_prof;
  scan.cand.active_prof_idx = s.prepared_prof_idx;
  if (s.prepared_prof_idx >= 0) scan.cand.active_prof = s.prepared_prof;
  std::copy(o.roi, o.roi + 4, scan.roi);
  scan.has_roi = o.has_roi;
  scan.rot_cw = o.rot_cw;
  scan.hflip = o.hflip;
  scan.vflip = o.vflip;
}

// The camera, from the first input's metadata (LibRaw for a RAW/DNG, TIFF Make/Model tags for a TIFF), and its inset
// crop. A camera_raw_rgb bundle's crosstalk correction holds only for the camera models the bundle lists: a scan whose
// stated model is missing or not on the list converts with the correction off (the identity), here before anything
// reads through it (the film base capture, the film base, the search, the conversion), except the rows -r, -g and -b
// give. A bundle without the list (from before it) is not compared: the bundle's correction applies. Three captures,
// one per light, take the identity already. Returns decode's exit code.
static int resolve_camera(const Options& o, Setup& s, Scan& scan) {
  negicc::ProfileBundle& bundle = s.bundle;
  if (o.input_mode != negicc::InputMode::kRgbFile) {
    LibRaw probe;
    if (negicc::open_raw_file(&probe, o.files[0]) == LIBRAW_SUCCESS) {
      scan.camera_make = probe.imgdata.idata.make;
      scan.camera_model = probe.imgdata.idata.model;
      scan.has_inset = negicc::inset_crop(probe, scan.inset);
    } else {
      negicc::read_tiff_camera(o.files[0], scan.camera_make, scan.camera_model);
    }
  } else {
    negicc::read_tiff_camera(o.files[0], scan.camera_make, scan.camera_model);
  }
  if (s.is_bundle && !s.white_light && bundle.has_camera_models) {
    if (!scan.camera_model.empty()) {
      scan.camera_compared = true;
      scan.camera_listed = std::find(bundle.camera_models.begin(), bundle.camera_models.end(), scan.camera_model) !=
                           bundle.camera_models.end();
    }
    if (!scan.camera_listed && bundle.has_crosstalk && o.input_mode != negicc::InputMode::kThreeShot) {
      s.crosstalk_off = scan.camera_model.empty()
                            ? "the scan states no camera model"
                            : "the scan's camera " + scan.camera_model + " is not one the bundle lists";
      std::vector<float>* rows[3] = {&s.r_coeff, &s.g_coeff, &s.b_coeff};
      for (int r = 0; r < 3; ++r) {
        if (o.row_given[r]) continue;
        for (int c = 0; c < 3; ++c) {
          bundle.crosstalk_matrix[r * 3 + c] = r == c ? 1.0f : 0.0f;
          bundle.crosstalk_matrix_d[r * 3 + c] = r == c ? 1.0 : 0.0;
        }
        rows[r]->assign(bundle.crosstalk_matrix + r * 3, bundle.crosstalk_matrix + r * 3 + 3);
        s.crosstalk_row_source[r] = "identity";
      }
      negicc::log_warn("the crosstalk correction of the profile bundle %s is off: %s%s; -r, -g and -b give rows measured on "
               "this camera\n", negicc::control_escaped(bundle.key).c_str(), negicc::control_escaped(s.crosstalk_off).c_str(),
               o.row_given[0] || o.row_given[1] || o.row_given[2] ? " (the rows given are applied)" : "");
    }
  }
  // The matrix as it applies, now that the camera check has decided the rows the bundle gives: with rows given it is
  // tested as a bundle's own matrix is when it loads, before anything reads through it.
  if (s.is_bundle && s.has_crosstalk && (o.row_given[0] || o.row_given[1] || o.row_given[2]) &&
      !negicc::crosstalk_matrix_invertible(bundle.crosstalk_matrix)) {
    negicc::log_error("%s", kRowsNotInvertible);
    return 1;
  }
  // Rows given on a camera_raw_rgb bundle without a matrix of its own are its correction from here on, as a bundle's
  // matrix is: the film base capture, the film base found in the frame, what the base was read with and the search
  // read through them, as the conversion does. (Set after the camera check, which turns off only a bundle's own.)
  if (s.is_bundle && s.has_crosstalk) bundle.has_crosstalk = true;
  return 0;
}

// The sidecar's record of --film_base's capture (Scan::base_capture_json).
static std::string base_capture_record(const Options& o, const Setup& s, const Scan& scan) {
  const negicc::FilmBaseCapture& cap = scan.base_capture;
  nlohmann::ordered_json cj;
  cj["path"] = o.film_base_file;
  cj["roi"] = {cap.roi[0], cap.roi[1], cap.roi[2], cap.roi[3]};
  cj["roi_source"] = cap.roi_source;
  cj["tiles_kept"] = cap.roi_source == "given" || cap.roi_source == "statistics"
                         ? nlohmann::ordered_json(nullptr)
                         : nlohmann::ordered_json(cap.tiles_kept);
  cj["tiles_total"] = cap.roi_source == "given" || cap.roi_source == "statistics"
                          ? nlohmann::ordered_json(nullptr)
                          : nlohmann::ordered_json(cap.tiles_total);
  cj["spread_density"] = cap.roi_source == "statistics" ? nlohmann::ordered_json(nullptr)
                                                         : nlohmann::ordered_json(cap.spread_density);
  // The capture's own reading, at its exposure: on TriLED before the crosstalk correction, on white light before the
  // camera channels' balance (times exposure_scale, the base that sets their gains). film_base.decode_rgb and
  // film_base_rgb are the base the conversion takes: on white light read again after the balance.
  cj["decode_rgb"] = {cap.decode_rgb[0], cap.decode_rgb[1], cap.decode_rgb[2]};
  cj["shutter_s"] = cap.shutter_s;
  cj["iso"] = cap.iso;
  cj["exposure_scale"] = cap.exposure_scale;
  // The capture's region without the flat field, at its exposure: times exposure_scale, the base given to the frame
  // detector (RGB LED), which a later run taking this record back gives the detector again.
  if (scan.has_detector_base) {
    cj["unflat_decode_rgb"] = {cap.unflat_decode_rgb[0], cap.unflat_decode_rgb[1], cap.unflat_decode_rgb[2]};
  }
  {
    uintmax_t size = 0;
    uint32_t crc = 0;
    cj["file"] = file_fingerprint(o.film_base_file, size, crc)
                     ? nlohmann::ordered_json({{"size", size}, {"crc32", crc}})
                     : nlohmann::ordered_json(nullptr);
  }
  cj["read_with"] = film_base_read_with(o, s);
  // The path need not be UTF-8: written as the sidecar writes it (utf8_replaced).
  return cj.dump(-1, ' ', false, nlohmann::ordered_json::error_handler_t::replace);
}

// The film base given in place of the scan's own (Scan::has_given_base): --film_base's capture, read here, before
// the scan, so a capture that cannot be used fails first; or, with --film_base auto, a previous run's. Returns
// decode's exit code.
static int resolve_film_base(const Options& o, Setup& s, Scan& scan) {
  if (!o.film_base_file.empty()) {
    double scan_shutter_s = scan.exif_shutter_d, scan_iso = scan.exif_iso_d;
    if (!scan.has_exif_exp || !(scan_shutter_s > 0.0) || !(scan_iso > 0.0)) {
      LibRaw probe;
      if (negicc::open_raw_file(&probe, o.files[0]) == LIBRAW_SUCCESS) scan.scan_exposure(probe, scan_shutter_s, scan_iso);
    }
    if (!(scan_shutter_s > 0.0) || !(scan_iso > 0.0)) {
      negicc::log_error("%s records no shutter speed or ISO, which --film_base needs to scale the capture to the scan's "
                "exposure\n", negicc::control_escaped(o.files[0]).c_str());
      return 1;
    }
    const double* xt = s.bundle.has_crosstalk ? s.bundle.crosstalk_matrix_d : nullptr;
    std::string err;
    negicc::log_info("Loading film base capture %s\n", negicc::control_escaped(o.film_base_file).c_str());
    const double* expected = s.bundle.has_film_base ? s.bundle.film_base_avg_d : nullptr;
    const int* region = o.film_base_roi_given ? o.film_base_roi : nullptr;
    // On white light the base is read twice, before and after the camera channels are balanced, as the scan's is.
    double balanced_decode[3] = {0.0, 0.0, 0.0}, balanced[3] = {0.0, 0.0, 0.0};
    const bool read = s.white_light
                          ? negicc::read_white_light_film_base_capture(o.film_base_file, region, s.flat_field, expected,
                                                               s.bundle.profile_film_base_rgb, scan_shutter_s,
                                                               scan_iso, scan.base_capture, balanced_decode, balanced,
                                                               err)
                          : negicc::read_film_base_capture(o.film_base_file, region, s.flat_field, xt, expected,
                                                   scan_shutter_s, scan_iso, scan.base_capture, err);
    if (!read) {
      negicc::log_error("--film_base: %s\n", err.c_str());
      return 1;
    }
    const negicc::FilmBaseCapture& cap = scan.base_capture;
    scan.has_base_capture = true;
    // The frame detector's base: the capture's region without the flat field, at the scan's exposure (RGB LED only;
    // the white-light capture gives none, and the detector reads its own base there).
    if (!s.white_light && cap.unflat_decode_rgb[0] > 0.0 && cap.unflat_decode_rgb[1] > 0.0 &&
        cap.unflat_decode_rgb[2] > 0.0) {
      scan.has_detector_base = true;
      for (int c = 0; c < 3; ++c) scan.detector_base[c] = cap.unflat_decode_rgb[c] * cap.exposure_scale;
    }
    scan.has_given_base = true;
    scan.given_base = negicc::FilmBaseDetection{};
    scan.given_base.found = true;
    scan.given_base.source = "capture";
    for (int c = 0; c < 3; ++c) {
      scan.given_base.rgb[c] = s.white_light ? balanced[c] : cap.rgb[c];
      scan.given_base.decode_rgb[c] = s.white_light ? balanced_decode[c] : cap.decode_rgb[c];
      scan.given_base_before_balance[c] = s.white_light ? cap.rgb[c] : 0.0;
    }
    scan.base_capture_json = base_capture_record(o, s, scan);
    // A base far from the bundle's own, at the scan's exposure, is probably not a capture of this film's base.
    if (s.bundle.has_film_base) {
      const double base_t =
          s.bundle.film_base_shutter.empty() ? 0.125 : negicc::shutter_to_seconds_d(s.bundle.film_base_shutter);
      const double ratio = (scan_shutter_s * scan_iso) / (base_t * (double)s.bundle.film_base_iso);
      double worst = 0.0;
      for (int c = 0; c < 3; ++c) {
        const double want = s.bundle.film_base_avg_d[c] * ratio;
        if (want > 0.0) worst = std::max(worst, std::fabs(std::log2(scan.given_base.rgb[c] / want)));
      }
      if (worst > 2.0) {
        negicc::log_warn("the film base read from %s is %.1f stops from the profile bundle's own at this exposure: check that "
                 "it is a capture of this film's unexposed base under the same light\n",
                 negicc::control_escaped(o.film_base_file).c_str(), worst);
      }
    }
    negicc::log_info("Film base (capture, %s, region %d,%d,%d,%d%s): R=%.1f G=%.1f B=%.1f (exposure scale %.4f)\n",
             cap.roi_source.c_str(), cap.roi[0], cap.roi[1], cap.roi[2], cap.roi[3],
             cap.tiles_total ? (", " + std::to_string(cap.tiles_kept) + " of " + std::to_string(cap.tiles_total) +
                                " tiles").c_str()
                             : "",
             scan.given_base.rgb[0], scan.given_base.rgb[1], scan.given_base.rgb[2], cap.exposure_scale);
  } else if (s.is_bundle && !o.film_base_scan) {
    load_sidecar_film_base(o, s, scan);
  }
  return 0;
}

// Opens and unpacks the first RAW when the 5-step zero-copy CFA pipeline (Step 1..5) may apply: four captures (pixel
// shift), or a single RAW decoded to camera RGB without -q. Sets use_cfa_pipeline and hands the RAW to proc when it
// applies, or to unpacked_probe (for load_raw) when it does not. Returns decode's exit code.
static int probe_cfa_pipeline(const Options& o, const Setup& s, bool& use_cfa_pipeline, LibRaw*& proc,
                              LibRaw*& unpacked_probe) {
  if ((o.input_mode == negicc::InputMode::kRaw || o.input_mode == negicc::InputMode::kLinearDng) &&
      (o.files.size() == 4 || (s.raw_decode == negicc::RawDecode::kCameraRgb && o.quality < 0))) {
    LibRaw* probe = new LibRaw();
    negicc::log_info("Loading RAW file %s\n", negicc::control_escaped(o.files[0]).c_str());
    int ret = negicc::open_and_unpack_raw_file(probe, o.files[0]);
    if (ret != LIBRAW_SUCCESS) {
      negicc::log_error("Cannot open/unpack %s: %s\n", negicc::control_escaped(o.files[0]).c_str(), libraw_strerror(ret));
      delete probe;
      return 1;
    }
    if (o.files.size() == 4) {
      if (!negicc::is_sony_a7rm4(probe)) {
        negicc::log_error("4-shot pixel shift merge is only available with Sony A7RM4 camera (got %s %s)\n",
                negicc::control_escaped(probe->imgdata.idata.make).c_str(),
                negicc::control_escaped(probe->imgdata.idata.model).c_str());
        delete probe;
        return 1;
      }
      use_cfa_pipeline = true;
    } else if (negicc::is_sony_cfa_geometry(probe) && probe->imgdata.rawdata.raw_image) {
      use_cfa_pipeline = true;
    }
    if (use_cfa_pipeline) {
      proc = probe;
    } else {
      unpacked_probe = probe;
    }
  }
  return 0;
}

// Pixel shift's captures 2 to 4 (Scan::ps_extra): unpacked and black-subtracted in Step 1, all four CFA mosaics kept
// in memory, each checked to match the first (proc). False when one cannot be used (logged).
static bool load_pixel_shift_frames(const Options& o, Scan& scan, const LibRaw* proc) {
  const int src_w = proc->imgdata.sizes.width;
  const int src_h = proc->imgdata.sizes.height;
  const size_t cfa_pitch = proc->imgdata.sizes.raw_pitch / 2;
  const unsigned int filters = proc->imgdata.idata.filters;
  for (int mi = 1; mi < 4; ++mi) {
    scan.ps_extra[mi - 1].reset(new LibRaw());
    LibRaw* fp = scan.ps_extra[mi - 1].get();
    negicc::log_info("Loading RAW file %s\n", negicc::control_escaped(o.files[mi]).c_str());
    int fret = fp->open_file(o.files[mi].c_str());
    if (fret != LIBRAW_SUCCESS || (fret = fp->unpack()) != LIBRAW_SUCCESS) {
      negicc::log_error("Cannot open/unpack %s: %s\n", negicc::control_escaped(o.files[mi]).c_str(), libraw_strerror(fret));
      return false;
    }
    if (!negicc::raw_levels_valid(*fp, o.files[mi])) return false;
    const size_t fpitch = fp->imgdata.sizes.raw_pitch / 2;
    if (!negicc::is_sony_a7rm4(fp) || fp->imgdata.sizes.width != src_w || fp->imgdata.sizes.height != src_h ||
        fpitch != cfa_pitch || fp->imgdata.idata.filters != filters ||
        fp->imgdata.sizes.top_margin != proc->imgdata.sizes.top_margin ||
        fp->imgdata.sizes.left_margin != proc->imgdata.sizes.left_margin ||
        std::fabs(fp->imgdata.other.iso_speed - proc->imgdata.other.iso_speed) > 1e-3f ||
        std::fabs(fp->imgdata.other.shutter - proc->imgdata.other.shutter) > 1e-6f) {
      negicc::log_error("4-shot pixel shift merge is only available with matching Sony A7RM4 frames\n");
      return false;
    }
    float fw_white = 0.0f;
    if (!negicc::subtract_cfa_black_in_place(fp, fw_white)) {
      negicc::log_error("Invalid CFA mosaic geometry in %s\n", negicc::control_escaped(o.files[mi]).c_str());
      return false;
    }
  }
  return true;
}

// The CFA path's film base: the frame detector on the black-subtracted mosaic of the first frame, with its default
// parameters, as the companion application runs it for the film base. The detection, kept for the print's floor
// (apply_print_floor), goes to floor_det when there is one.
static void detect_cfa_film_base(const Options& o, const Setup& s, Scan& scan, const negicc::RgbView& full_half_view,
                                 const uint16_t* cfa_origin, int src_w, int src_h, size_t cfa_pitch,
                                 unsigned int filters, float cfa_white_level, negicc::FrameDetection& floor_det,
                                 bool& has_floor_det) {
  negicc::FrameDetection mosaic_det;
  negicc::FilmImage mosaic;
  const float no_black[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  // A Bayer mosaic: LibRaw's filters is a 2x2 bitmask above 1000 (9 is X-Trans).
  const bool has_det =
      filters > 1000 &&
      negicc::film_image_from_cfa(cfa_origin, src_w, src_h, (ptrdiff_t)cfa_pitch, 2,
                          [filters](int row, int col) { return negicc::bayer_color_at(row, col, filters); },
                          no_black, cfa_white_level, mosaic);
  negicc::FrameDetectionParams base_params;
  if (o.film_format_given) base_params.format = o.film_format;  // else every format, as the station
  if (has_det) {
    negicc::detect_film_frame(mosaic, base_params, mosaic_det);
    scan.base_det_format = base_params.format;
  }
  detect_base(o, s, scan, full_half_view, has_det ? &mosaic_det : nullptr, src_w, src_h, cfa_white_level);
  warn_base_from_clipped_light(o, scan);
  if (has_det) {
    floor_det = mosaic_det;
    has_floor_det = true;
  }
}

// The CFA path's frame on the sensor (rect: x, y, w, h): --roi, or a single RAW's inset crop unless --no_crop,
// refused when it lies outside the image, clamped to its right and bottom edges; the whole sensor otherwise. False
// when refused (logged).
static bool resolve_roi(const Options& o, const Scan& scan, const LibRaw& proc, int src_w, int src_h, int rect[4]) {
  rect[0] = 0;
  rect[1] = 0;
  rect[2] = src_w;
  rect[3] = src_h;
  int inset[4];
  const int* frame = scan.has_roi ? scan.roi
                     : (!o.no_crop && o.files.size() == 1 && negicc::inset_crop(proc, inset)) ? inset
                                                                                     : nullptr;
  if (frame) {
    if (frame[0] < 0 || frame[1] < 0 || frame[0] >= src_w || frame[1] >= src_h || frame[2] <= 0 || frame[3] <= 0) {
      negicc::log_error("%s [%d, %d, %d, %d] is outside sensor boundaries (%dx%d)\n", scan.has_roi ? "ROI" : "The inset crop",
                frame[0], frame[1], frame[2], frame[3], src_w, src_h);
      return false;
    }
    rect[0] = frame[0];
    rect[1] = frame[1];
    rect[2] = std::min(frame[2], src_w - rect[0]);
    rect[3] = std::min(frame[3], src_h - rect[1]);
  }
  return true;
}

// The 5-step zero-copy CFA pipeline on proc (probe_cfa_pipeline): a single RAW, or pixel shift's four captures. Steps
// 1 to 4 here, Step 5 (the full-size image) in render from Scan::mosaic and Scan::cfa_region. On failure proc is
// deleted. Returns decode's exit code.
static int decode_cfa(const Options& o, Setup& s, Scan& scan, DecodeShared& d, LibRaw* proc) {
  float cfa_white_level = 65535.0f;
  negicc::RgbView full_half_view;
  negicc::RgbView oriented_half_view;
  negicc::RgbView search_half_view;
  negicc::FlatSampleArgs flat_full{};
  // The CFA path's frame detection for the film base (below), kept for the print's floor (apply_print_floor).
  negicc::FrameDetection floor_det;
  bool has_floor_det = false;

  if (o.roi_auto) {
    const double t_det_0 = omp_get_wtime();
    negicc::FilmImage mosaic;
    if (!negicc::film_image_from_raw(*proc, mosaic)) {
      negicc::log_error("--roi auto needs a CFA RAW whose margins lie inside the raw buffer\n");
      delete proc;
      return 1;
    }
    d.det_params.crop_align = mosaic.step;
    detect_frame_given_base(scan, mosaic, d.det_params, scan.frame_det);
    scan.t_frame_det_ms = (omp_get_wtime() - t_det_0) * 1000.0;
  }

  // Step 1: Per-channel black subtraction in-place on the unpacked CFA mosaic.
  if (!negicc::subtract_cfa_black_in_place(proc, cfa_white_level)) {
    negicc::log_error("Invalid CFA mosaic geometry in %s\n", negicc::control_escaped(o.files[0]).c_str());
    delete proc;
    return 1;
  }
  const int src_w = proc->imgdata.sizes.width;
  const int src_h = proc->imgdata.sizes.height;
  const size_t cfa_pitch = proc->imgdata.sizes.raw_pitch / 2;
  const unsigned int filters = proc->imgdata.idata.filters;
  const uint16_t* cfa_origin = proc->imgdata.rawdata.raw_image +
                               (size_t)proc->imgdata.sizes.top_margin * cfa_pitch +
                               proc->imgdata.sizes.left_margin;

  // For 4x pixel shift, unpack and black-subtract frames 1..3 in Step 1 and keep all 4 CFA mosaics in memory.
  if (o.files.size() == 4 && !load_pixel_shift_frames(o, scan, proc)) {
    delete proc;
    return 1;
  }

  // Step 2: Downsizing via zero-copy RgbView over the CFA mosaic.
  const int half_w = src_w / 2;
  const int half_h = src_h / 2;
  std::shared_ptr<const negicc::FlatTables> flat_half_tables;
  negicc::FlatSampleArgs flat_half{};
  if (s.flat_field) {
    try {
      flat_half_tables = s.flat_field->tables(half_w, half_h, true);
      flat_half = flat_half_tables->host();
      scan.flat_full_tables = s.flat_field->tables(src_w, src_h, false);
      flat_full = scan.flat_full_tables->host();
    } catch (const std::exception& e) {
      negicc::log_error("%s\n", negicc::control_escaped(e.what()).c_str());
      delete proc;
      return 1;
    }
  }
  full_half_view = negicc::RgbView::from_cfa_half(
      cfa_origin, cfa_pitch, src_w, src_h, filters, nullptr, flat_half, flat_half_tables);
  // The scan's own light (tri,...): the analysis reads a half-size image of its own, sampled through the view (its flat
  // field divided) and converted to the profile's light; the mosaic stays the scan's for the frame detector and the
  // render.
  if (adapts_light(s)) {
    const int vw = full_half_view.width, vh = full_half_view.height;
    scan.adapted_half.resize((size_t)vw * vh * 3);
    uint16_t* dst = scan.adapted_half.data();
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < vh; ++y) {
      for (int x = 0; x < vw; ++x) full_half_view.sample(x, y, dst + ((size_t)y * vw + x) * 3);
    }
    adapt_scan_light(s, dst, (size_t)vw * vh, 3, (double)cfa_white_level);
    full_half_view = negicc::RgbView::from_interleaved_rgb(dst, vw, vh, 3);
  }
  if (s.is_bundle) {
    detect_cfa_film_base(o, s, scan, full_half_view, cfa_origin, src_w, src_h, cfa_pitch, filters, cfa_white_level,
                         floor_det, has_floor_det);
  }

  // Step 3: Crop, rotate, flip & inline ROI search on the zero-copy view.
  if (o.roi_auto) {
    take_detected_frame(scan, src_w, src_h);
    print_frame_detection(s, scan);
  }

  int rect[4];
  if (!resolve_roi(o, scan, *proc, src_w, src_h, rect)) {
    delete proc;
    return 1;
  }
  const int cfa_rx = rect[0], cfa_ry = rect[1], cfa_rw = rect[2], cfa_rh = rect[3];

  int out_half[4] = {
      cfa_rx / 2,
      cfa_ry / 2,
      std::max(1, (cfa_rx + cfa_rw) / 2 - cfa_rx / 2),
      std::max(1, (cfa_ry + cfa_rh) / 2 - cfa_ry / 2),
  };
  negicc::clamp_rect(out_half, half_w, half_h);
  for (int i = 0; i < 4; ++i) scan.auto_frame_half[i] = out_half[i];
  scan.frame_is_whole = out_half[0] == 0 && out_half[1] == 0 && out_half[2] == half_w && out_half[3] == half_h;
  search_half_view = full_half_view.crop_and_orient(
      scan.auto_frame_half[0], scan.auto_frame_half[1], scan.auto_frame_half[2], scan.auto_frame_half[3],
      scan.rot_cw, scan.hflip, scan.vflip);
  oriented_half_view = search_half_view;
  // Step 4: the conversion parameter search inline on the zero-copy oriented RgbView, and what follows it
  // (analyse_frame).
  double scan_shutter_s = negicc::kDefaultScanShutterS, scan_iso = negicc::kDefaultScanIso;
  scan.scan_exposure(*proc, scan_shutter_s, scan_iso);
  if (s.is_bundle && !analyse_frame(o, s, scan, d, search_half_view, full_half_view,
                                    has_floor_det ? &floor_det : nullptr, src_w, src_h, scan_shutter_s, scan_iso)) {
    delete proc;
    return 1;
  }
  scan.t_raw_decode_ms = (omp_get_wtime() - scan.t_raw_0) * 1000.0 - scan.t_auto_ms - scan.t_frame_det_ms -
                         scan.t_analysis_ms;

  // The mosaic and the frame, for render.
  scan.mosaic.frames[0] = cfa_origin;
  scan.mosaic.n_frames = o.files.size() == 4 ? 4 : 1;
  for (int i = 0; i + 1 < scan.mosaic.n_frames; ++i) {
    LibRaw* fp = scan.ps_extra[i].get();
    const size_t fpitch = fp->imgdata.sizes.raw_pitch / 2;
    scan.mosaic.frames[i + 1] = fp->imgdata.rawdata.raw_image + (size_t)fp->imgdata.sizes.top_margin * fpitch +
                                fp->imgdata.sizes.left_margin;
  }
  scan.mosaic.pitch = cfa_pitch;
  scan.mosaic.width = src_w;
  scan.mosaic.height = src_h;
  scan.mosaic.filters = filters;
  scan.mosaic.white_level = cfa_white_level;
  scan.mosaic.flat = flat_full;
  scan.mosaic.flat_tables = scan.flat_full_tables.get();
  scan.cfa_region = {cfa_rx, cfa_ry, cfa_rw, cfa_rh, scan.rot_cw, scan.hflip, scan.vflip};
  return 0;
}

// An RGB TIFF or JPEG (InputMode::kRgbFile), or three captures, one per light (InputMode::kThreeShot):
// driven explicitly through RgbInputSession so analysis and synthesis run directly in pipeline control flow.
// Sets proc (null on failure). Returns decode's exit code.
static int decode_rgb_file(const Options& o, Setup& s, Scan& scan, DecodeShared& d, LibRaw*& proc) {
  // Mirror decode_raw's film-base frame detection on white-light RGB files (TIFF/JPEG): with --roi auto without an
  // axis hint, frame_det itself serves as the base detection; with a given --roi, no --roi, or an axis hint, run a
  // dedicated detection without the axis hint so replays with the explicit --roi read the same rebate patch.
  // TriLED RGB files stay untouched (no rebate detection, matching master).
  negicc::FrameDetection* base_det = nullptr;
  negicc::FrameDetectionParams base_det_params;
  if (o.input_mode == negicc::InputMode::kRgbFile && s.is_bundle && s.white_light) {
    if (o.roi_auto) {
      scan.base_det_format = d.det_params.format;
      if (d.det_params.axis_hint) {
        base_det_params.format = d.det_params.format;
        base_det = &d.base_det;
        d.has_base_det = true;
        scan.base_det_format = base_det_params.format;
      }
    } else {
      if (o.film_format_given) base_det_params.format = o.film_format;
      base_det = &d.base_det;
      d.has_base_det = true;
      scan.base_det_format = base_det_params.format;
    }
  }
  negicc::RgbInputSession session;
  if (!session.open(o.files, o.input_mode, s.camera_rgb_input, o.quality,
                    !o.no_crop && !scan.has_roi && !o.roi_auto, s.is_bundle, scan.input_source, o.input_profile) ||
      !session.resolve_region((!o.roi_auto && scan.has_roi) ? scan.roi : nullptr,
                              o.roi_auto ? &scan.frame_det : nullptr, d.det_params)) {
    negicc::log_error("Cannot open %s\n", negicc::control_escaped(o.files[0]).c_str());
    return 1;
  }
  if (base_det) session.detect_base_frame(*base_det, &base_det_params);
  if (s.is_bundle) {
    if (!session.prepare_half_size()) {
      negicc::log_error("Cannot open %s\n", negicc::control_escaped(o.files[0]).c_str());
      return 1;
    }
    if (!::analyse(o, s, scan, d, session.half_size())) return 1;
    session.release_half_size();
  }
  std::unique_ptr<LibRaw> decoded = session.take_full();
  if (!decoded) {
    negicc::log_error("Cannot open %s\n", negicc::control_escaped(o.files[0]).c_str());
    return 1;
  }
  proc = decoded.release();
  if (o.roi_auto) {
    const auto& rs = proc->imgdata.rawdata.sizes;
    const auto& is = proc->imgdata.sizes;
    take_detected_frame(scan, rs.width ? rs.width : is.width, rs.height ? rs.height : is.height);
  }
  return 0;
}

// A RAW or DNG through LibRaw's processing (InputMode::kRaw off the CFA pipeline: white light, -q, a camera without
// the Sony CFA geometry), or a linear DNG (InputMode::kLinearDng): driven explicitly through RawInputSession so frame
// detection, white-light channel balance, analysis, and full decode happen in linear pipeline order.
// Sets proc (null on failure). Returns decode's exit code.
static int decode_raw(const Options& o, Setup& s, Scan& scan, DecodeShared& d, LibRaw* unpacked_probe,
                      LibRaw*& proc) {
  negicc::RawInputSession session;
  if (!session.open(o.files[0], true, s.raw_decode, s.flat_field.get(), unpacked_probe)) {
    negicc::log_error("Cannot open %s\n", negicc::control_escaped(o.files[0]).c_str());
    return 1;
  }
  // The film base's frame detection when the frame is given (--roi x y w h, or none): the companion application's
  // white-light decode runs the detector on every scan's mosaic as unpacked, with the default parameters, and reads the
  // base from its rebate patch; neg_process does the same, with --film_format when given (every format otherwise, as
  // the station), so both read the same base. With --roi auto the detection that found the frame serves, or, with its
  // axis given (--roi auto h|v), one more without the axis (find_frame_auto). A linear DNG too: --roi auto detects on
  // it (film_image_from_raw reads its RGB), so its replay with the recorded --roi must as well.
  int found_roi[4] = {0, 0, 0, 0};
  const int* effective_roi = (!o.roi_auto && scan.has_roi) ? scan.roi : nullptr;
  if (o.roi_auto && o.files.size() != 4) {
    if (!find_frame_auto(scan, d, session.raw(), found_roi)) {
      negicc::log_error("Cannot open %s\n", negicc::control_escaped(o.files[0]).c_str());
      return 1;
    }
    if (found_roi[2] > 0 && found_roi[3] > 0) effective_roi = found_roi;
  } else if (!o.roi_auto && s.is_bundle && o.files.size() == 1 &&
             (o.input_mode == negicc::InputMode::kRaw || o.input_mode == negicc::InputMode::kLinearDng)) {
    if (!find_frame_given(o, scan, d, session.raw(), found_roi)) {
      negicc::log_error("Cannot open %s\n", negicc::control_escaped(o.files[0]).c_str());
      return 1;
    }
    if (found_roi[2] > 0 && found_roi[3] > 0) effective_roi = found_roi;
  }
  if (!session.set_roi(effective_roi, !o.no_crop && !scan.has_roi && !o.roi_auto)) {
    negicc::log_error("Cannot open %s\n", negicc::control_escaped(o.files[0]).c_str());
    return 1;
  }
  if (s.is_bundle) {
    if (!session.prepare_half_size()) {
      negicc::log_error("Cannot open %s\n", negicc::control_escaped(o.files[0]).c_str());
      return 1;
    }
    if (s.white_light && s.bundle.has_film_base_colour()) {
      float k[3] = {1, 1, 1};
      ::balance(o, s, scan, d, session.half_size(), k);
      if (!session.apply_white_light_balance(k)) {
        negicc::log_error("Cannot open %s\n", negicc::control_escaped(o.files[0]).c_str());
        return 1;
      }
    }
    if (!::analyse(o, s, scan, d, session.half_size())) return 1;
    if (!session.release_half_size()) {
      negicc::log_error("Cannot open %s\n", negicc::control_escaped(o.files[0]).c_str());
      return 1;
    }
  }
  std::unique_ptr<LibRaw> decoded = session.decode_full(o.quality);
  if (!decoded) {
    negicc::log_error("Cannot open %s\n", negicc::control_escaped(o.files[0]).c_str());
    return 1;
  }
  proc = decoded.release();
  return 0;
}

// What follows an RGB file or LibRaw decode: --roi auto's report, and the orientation applied to proc's image. On
// failure proc is deleted. Returns decode's exit code.
static int orient_decoded(const Options& o, const Setup& s, Scan& scan, LibRaw* proc) {
  if (o.roi_auto) print_frame_detection(s, scan);
  if (scan.rot_cw != 0 || scan.hflip || scan.vflip) {
    if (!negicc::extract_roi_and_transform(proc, 0, 0, proc->imgdata.sizes.iwidth, proc->imgdata.sizes.iheight,
                                   scan.rot_cw, scan.hflip, scan.vflip)) {
      proc->free_image();
      delete proc;
      return 1;
    }
    negicc::log_info("Transformed subrect: %dx%d (rot=%d, hflip=%d, vflip=%d)\n",
           proc->imgdata.sizes.iwidth, proc->imgdata.sizes.iheight, scan.rot_cw, scan.hflip ? 1 : 0,
           scan.vflip ? 1 : 0);
  }
  scan.t_raw_decode_ms = (omp_get_wtime() - scan.t_raw_0) * 1000.0 - scan.t_auto_ms - scan.t_frame_det_ms -
                         scan.t_analysis_ms;
  return 0;
}

int decode(const Options& o, Setup& s, Scan& scan) {
  start_scan(o, s, scan);
  if (resolve_camera(o, s, scan)) return 1;

  scan.exposure_file = o.files[0];
  scan.has_exif_exp = negicc::read_exif_exposure_d(o.files[0], scan.exif_shutter_d, scan.exif_iso_d);
  if (resolve_film_base(o, s, scan)) return 1;

  // decode's locals that its functions share (DecodeShared, above).
  DecodeShared d;
  // Whether the search looks for a shadow alternative: only where one could be kept, an sRGB export with the tone
  // stage on (the choice is its clip check's), no density output, no print, and more than one bracket.
  d.shadow_possible = s.tone_active && decides_as_srgb(o.colorspace) && !s.density && s.print_id.empty() &&
                      o.print.material.empty() && s.bundle.targets.size() > 1;
  d.det_params.format = o.film_format;
  d.det_params.axis_hint = o.roi_axis_hint;

  // Determine whether the 5-step zero-copy CFA pipeline applies (Step 1..5).
  bool use_cfa_pipeline = false;
  scan.t_raw_0 = omp_get_wtime();
  LibRaw* proc = nullptr;
  LibRaw* unpacked_probe = nullptr;
  if (probe_cfa_pipeline(o, s, use_cfa_pipeline, proc, unpacked_probe)) return 1;

  if (use_cfa_pipeline) {
    if (decode_cfa(o, s, scan, d, proc)) return 1;
  } else {
    const int ret = o.input_mode == negicc::InputMode::kRgbFile || o.input_mode == negicc::InputMode::kThreeShot
                        ? decode_rgb_file(o, s, scan, d, proc)
                        : decode_raw(o, s, scan, d, unpacked_probe, proc);
    if (ret) return 1;
    // The scan's own light (tri,...): the decoded image as the profile's light would have recorded it, as the analysis
    // read its half size (adapt_half_size).
    if (adapts_light(s)) {
      if (!proc->imgdata.image || !(d.half_white > 0.0)) {
        negicc::log_error("--light_source tri with a light of its own: the decoded image has no clipping level to convert it "
                  "against\n");
        proc->free_image();
        delete proc;
        return 1;
      }
      adapt_scan_light(s, &proc->imgdata.image[0][0],
                       (size_t)proc->imgdata.sizes.iwidth * proc->imgdata.sizes.iheight, 4, d.half_white);
    }
    if (scan.span_precond.applied && proc->imgdata.image) {
      negicc::apply_rgb_span_precondition(
          scan.span_precond, &proc->imgdata.image[0][0],
          (size_t)proc->imgdata.sizes.iwidth * (size_t)proc->imgdata.sizes.iheight, 4);
    }
    if (orient_decoded(o, s, scan, proc)) return 1;
  }

  const int orig_w = proc->imgdata.rawdata.sizes.width ? proc->imgdata.rawdata.sizes.width : proc->imgdata.sizes.width;
  const int orig_h =
      proc->imgdata.rawdata.sizes.height ? proc->imgdata.rawdata.sizes.height : proc->imgdata.sizes.height;

  scan.proc.reset(proc);
  scan.cfa = use_cfa_pipeline;
  scan.orig_w = orig_w;
  scan.orig_h = orig_h;
  negicc::log_info("ISO Speed: %f\n", proc->imgdata.other.iso_speed);
  negicc::log_info("Shutter Speed: %f\n", proc->imgdata.other.shutter);
  return 0;
}

// ---- begin_conversion and render: the conversion's starting values, and the full-size image -------------------------

int begin_conversion(const Options& o, const Setup& s, Conversion& c) {
  const std::vector<int> unit_fb = {1, 1, 1};
  c.exposure_comp = o.exposure_comp;
  c.gain_g = o.gain_g;
  c.gain_b = o.gain_b;
  c.knee = negicc::kKnee;

  // The sidecar records the bundle's film base. The film base scale of the input matrix is 1: a bundle conversion's
  // film base (the scan's, else the bundle's) is in the station's merged matrix (solve).
  c.sidecar_profile_film_base_rgb = {1, 1, 1};
  if (s.is_bundle && s.bundle.has_film_base_colour()) {
    c.sidecar_profile_film_base_rgb = {s.bundle.profile_film_base_rgb[0], s.bundle.profile_film_base_rgb[1],
                                       s.bundle.profile_film_base_rgb[2]};
  }
  c.profile_film_base_rgb = {1, 1, 1};

  if (s.is_bundle) {
    // The bundle's film base (when none is read from the scan) is in the station's merged matrix, so in E, g and b,
    // not applied as a film base scale.
    c.sidecar_film_base_rgb = c.sidecar_profile_film_base_rgb;
    c.film_base_source = "bundle";
  }

  if (o.exposure_given) c.pin_mask |= negicc::PIN_E;
  if (o.gain_g_given) c.pin_mask |= negicc::PIN_G;
  if (o.gain_b_given) c.pin_mask |= negicc::PIN_B;

  negicc::adjust_correction_matrix(s.r_coeff, s.g_coeff, s.b_coeff,
                           c.exposure_comp,
                           c.gain_g, c.gain_b,
                           c.profile_film_base_rgb,
                           unit_fb,
                           c.merged_matrix);
  return 0;
}

int render(const Options& o, const Setup& s, Scan& scan, negicc::Backend& backend) {
  (void)o;
  if (!scan.cfa) return 0;  // LibRaw's decode, a TIFF, a JPEG or three captures: the image is in scan.proc already
  const double t_step5_debayer_0 = omp_get_wtime();
  LibRaw* proc = scan.proc.get();
  const negicc::Region& r = scan.cfa_region;
  int norm_rot = r.rot_cw;
  bool norm_hf = r.hflip, norm_vf = r.vflip;
  negicc::normalize_rotation(norm_rot, norm_hf, norm_vf);
  const bool swap_dims = (norm_rot == 90 || norm_rot == 270);
  const int dst_w = swap_dims ? r.h : r.w;
  const int dst_h = swap_dims ? r.w : r.h;
  negicc::log_info(scan.mosaic.n_frames == 1 ? "Debayer quality: grain-aware\n" : "Merging 4 images...\n");
  // A mosaic is freed once it is not needed any more: after the render, or as soon as the backend has its own copy of
  // it. Frame 0 is LibRaw's raw buffer (proc keeps its metadata); a pixel shift's other three are their own.
  bool freed[4] = {false, false, false, false};
  const auto free_frame = [&](int k) {
    if (freed[k]) return;
    freed[k] = true;
    if (k > 0) {
      scan.ps_extra[k - 1].reset();
      return;
    }
    if (proc->imgdata.rawdata.raw_alloc && !proc->imgdata.image) {
      proc->imgdata.image = (ushort (*)[4])proc->imgdata.rawdata.raw_alloc;
      proc->imgdata.rawdata.raw_alloc = nullptr;
      proc->imgdata.rawdata.raw_image = nullptr;
      proc->free_image();
    }
    proc->recycle_datastream();
  };
  backend.render(scan.mosaic, r, dst_w, dst_h, scan.rgb3, free_frame);   // sizes scan.rgb3
  scan.full_size_decode = backend.render_ran;
  // The scan's own light (tri,...): the rendered frame as the profile's light would have recorded it, as the analysis
  // read its half size.
  if (scan.rgb3.size() == (size_t)dst_w * dst_h * 3) {
    adapt_scan_light(s, scan.rgb3.data(), (size_t)dst_w * dst_h, 3, (double)scan.mosaic.white_level);
  }
  for (int k = 0; k < 4; ++k) free_frame(k);
  scan.mosaic = negicc::MosaicInput();

  proc->imgdata.sizes.iwidth = dst_w;
  proc->imgdata.sizes.iheight = dst_h;
  proc->imgdata.idata.colors = 3;
  proc->imgdata.params.output_bps = 16;
  negicc::log_info("Processed image size: %dx%d\n", dst_w, dst_h);
  scan.t_raw_decode_ms += (omp_get_wtime() - t_step5_debayer_0) * 1000.0;
  return 0;
}

