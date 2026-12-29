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


// neg_process virtual negative pipeline (--material virtual): exposes a camera RAW onto a datasheet colour negative
// stock and prints through the chosen print material (run_virtual).

#include <lcms2.h>
#include <omp.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "libraw/libraw.h"
#include "common.h"
#include "input/camera_anchor.h"
#include "input/virtual_negative.h"
#include "print/film_stock.h"
#include "print/print_material.h"
#include "output/image_writer.h"
#include "output/sidecar.h"
#include "cli/cli_internal.h"

// ====================================================================================================================
// The virtual negative (--material virtual)
// A photograph of a scene exposed on the film stock's film (input/virtual_negative.h) and printed as a scan is: the
// same knee, print profile and output encoding, through the same convert. Nothing is searched.
// ====================================================================================================================

// The luminance of a scene picture's display grey: CIE Y at L* 50.
static constexpr double kVirtualGreyY = 0.18418651851244416;

// The camera's anchor of a decoded scene RAW (linear ROMM RGB, LibRaw's 4 samples a pixel, 65535 the sensor's clip):
// its luminance over the inner area the anchor was measured on (5 % cut from each side), every step-th pixel each way
// so that about a million are read, against the luminance of the camera's own JPEG.
static negicc::CameraAnchor scene_anchor(const LibRaw& proc, const std::vector<float>& jpeg_luminance,
                                         const std::string& jpeg_why) {
  const int w = proc.imgdata.sizes.iwidth, h = proc.imgdata.sizes.iheight;
  negicc::CameraAnchor anchor;
  if (jpeg_luminance.empty()) {
    anchor.why = jpeg_why.empty() ? "the file holds no JPEG" : jpeg_why.c_str();   // the caller's string
    return anchor;
  }
  const int x0 = w / 20, y0 = h / 20, x1 = w - x0, y1 = h - y0;
  const int step = std::max(1, (int)std::sqrt((double)(x1 - x0) * (y1 - y0) / 1.0e6));
  std::vector<float> lum;
  lum.reserve((size_t)((x1 - x0) / step + 1) * ((y1 - y0) / step + 1));
  for (int y = y0; y < y1; y += step) {
    const ushort(*row)[4] = proc.imgdata.image + (size_t)y * w;
    for (int x = x0; x < x1; x += step)
      lum.push_back((float)((negicc::kRommToXyz[3] * row[x][0] + negicc::kRommToXyz[4] * row[x][1] +
                             negicc::kRommToXyz[5] * row[x][2]) / 65535.0));
  }
  return negicc::fit_camera_anchor(negicc::luminance_quantiles(std::move(lum)),
                                   negicc::luminance_quantiles(jpeg_luminance));
}

int run_virtual(const Options& o) {
  const double t_start = omp_get_wtime();
  // The film: the stock's bundle for the narrowband light, whose grey scale the prints are made from.
  std::string err;
  const std::string key = negicc::embedded_bundle_key(o.film_stock, "tri", err);
  if (key.empty()) {
    if (negicc::is_film_stock_file(o.film_stock) || negicc::is_generic_c41_stock(o.film_stock) ||
        negicc::find_builtin_film_stock(o.film_stock) != nullptr) {
      negicc::log_error("--material virtual with --film_stock '%s': unprofiled / datasheet film stocks have no layer_response "
                "table (requires a profiled bundle: portra400, portra160 or ektar100)\n",
                negicc::control_escaped(o.film_stock).c_str());
      return 1;
    }
    negicc::log_error("%s (--list_profiles lists them)\n", err.c_str());
    return 1;
  }
  negicc::ProfileBundle bundle;
  try {
    if (!negicc::load_embedded_bundle(key, bundle)) {
      negicc::log_error("Cannot load built-in profile bundle %s\n", key.c_str());
      return 1;
    }
  } catch (const std::exception& e) {
    negicc::log_error("%s\n", negicc::control_escaped(e.what()).c_str());
    return 1;
  }
  negicc::VirtualFilm film;
  if (!negicc::make_virtual_film(bundle, film, err)) {
    negicc::log_error("--material virtual with --film_stock %s: %s\n", negicc::control_escaped(o.film_stock).c_str(), err.c_str());
    return 1;
  }
  negicc::PrintProfile pp;
  if (!negicc::print_profile(bundle, o.print, pp, err)) {
    negicc::log_error("--print %s: %s\n", negicc::control_escaped(o.print.material).c_str(), err.c_str());
    return 1;
  }
  negicc::log_info("Virtual negative: %s (%s), printed on %s\n", negicc::control_escaped(bundle.key).c_str(),
           negicc::control_escaped(bundle.path).c_str(), negicc::control_escaped(pp.name.empty() ? pp.id : pp.name).c_str());

  negicc::OutputSpec out;
  if (!choose_output_space(o, Setup(), out)) return 1;

  // The scene, and the camera's anchor: the level its own JPEG shows as mid grey.
  std::vector<float> jpeg_luminance;
  std::string jpeg_why;
  LibRawPtr proc(negicc::load_scene_raw(o.files[0], o.quality, &jpeg_luminance, &jpeg_why));
  if (!proc) return 1;
  const int w = proc->imgdata.sizes.iwidth, h = proc->imgdata.sizes.iheight;
  const negicc::CameraAnchor anchor = scene_anchor(*proc, jpeg_luminance, jpeg_why);
  if (anchor.from_jpeg)
    negicc::log_info("Camera's anchor: %.2f stops below the sensor's clip, from the RAW's own JPEG (%d tones, mean |L*| "
             "%.2f from the cameras' typical curve)\n", -anchor.stops, anchor.tones, anchor.residual);
  else
    negicc::log_warn("Camera's anchor: %.2f stops below the sensor's clip, the fixed level (%s): the picture's brightness is "
             "not the camera's own\n", -anchor.stops, anchor.why);

  // The print's exposure: the film's grey at the exposure the scene's mid grey gets shows at L* 50, gains 1.
  const double grey_h = std::log10(2.0) * (double)o.film_exposure;
  double grey_density[3], shown_y = 0.0;
  film.grey_density(grey_h, grey_density);
  bool a_at_end = false;
  const double print_a = negicc::print_a_showing(pp, grey_density, kVirtualGreyY, &shown_y, &a_at_end);
  if (a_at_end)
    negicc::log_warn("The print cannot show the film's mid grey at L* 50 at this --film_exposure: it shows at L* %.1f\n",
             negicc::anchor_lstar(shown_y));
  negicc::log_info("Print: A %.4f (the film's mid grey, %.3f %.3f %.3f above the base, at L* %.1f), gains 1\n", print_a,
           grey_density[0], grey_density[1], grey_density[2], negicc::anchor_lstar(shown_y));

  // The exposure: every pixel's colour on the film, written over it as a scan's film RGB (the base at n0).
  // Thread count: the program's, with no cap. Measured on a 51 MP frame (8280 x 6208) on a 4-core machine: 6.5 s on
  // 1 thread, 3.3 s on 2, 1.65 s on 4, and the written files identical at 1, 2 and 4 threads (each pixel is computed
  // from itself alone, and the count is a sum of integers). Not measured on a many-core machine or on a Jetson.
  const double t_expose_0 = omp_get_wtime();
  const float scale = (float)(std::exp2((double)o.film_exposure) / (anchor.level() * 65535.0));
  ushort(*image)[4] = proc->imgdata.image;
  long long clipped = 0;
#pragma omp parallel for schedule(static) reduction(+ : clipped)
  for (int y = 0; y < h; ++y) {
    ushort(*row)[4] = image + (size_t)y * w;
    for (int x = 0; x < w; ++x) {
      clipped += (row[x][0] == 65535 || row[x][1] == 65535 || row[x][2] == 65535);
      const float rgb[3] = {(float)row[x][0] * scale, (float)row[x][1] * scale, (float)row[x][2] * scale};
      float f[3];
      film.expose(rgb, f);
      for (int c = 0; c < 3; ++c) row[x][c] = negicc::quantize_u16(std::min(1.0f, std::max(0.0f, f[c])));
    }
  }
  const double t_expose_1 = omp_get_wtime();
  const double clipped_share = (double)clipped / ((double)w * h);
  if (clipped_share > 0.005)
    negicc::log_warn("%.2f%% of the pixels are at the sensor's clip in a channel: their colour is not the scene's\n",
             100.0 * clipped_share);

  // The print, as a scan's: the knee, the print profile at A, the output's encoding. No highlight shoulder and no
  // tone stage, as on every print.
  static const float kIdentity[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  const negicc::PipelineConfig pc = negicc::make_pipeline_config(
      pp.prof.data, negicc::kKnee, 1.0f, negicc::is_wide_encoding(out.encoding) ? negicc::ENCODE_SRGB : out.encoding);
  negicc::CpuBackend backend;
  backend.convert(out, pc, kIdentity, negicc::RgbInput{&image[0][0], w, h, 4});
  const double t_print_1 = omp_get_wtime();

  // What the output holds at its two ends: pixels with a channel at the least and at the greatest code. On one
  // thread: one pass over the picture, not measured on more.
  long long at_black = 0, at_white = 0;
  for (int y = 0; y < h; ++y) {
    const ushort(*row)[4] = image + (size_t)y * w;
    for (int x = 0; x < w; ++x) {
      at_black += (row[x][0] == 0 || row[x][1] == 0 || row[x][2] == 0);
      at_white += (row[x][0] == 65535 || row[x][1] == 65535 || row[x][2] == 65535);
    }
  }
  const double px = (double)w * h;
  negicc::log_info("Output: %.3f%% of the pixels at white in a channel, %.3f%% at black; exposing the film %.0f ms, "
           "printing %.0f ms\n", 100.0 * at_white / px, 100.0 * at_black / px, 1000.0 * (t_expose_1 - t_expose_0),
           1000.0 * (t_print_1 - t_expose_1));

  OutputSet outs;
  bool opened = false;
  const std::string json_path = o.output + ".json";
  const std::string out_tmp = outs.stage(o.output);
  int ret = out_tmp.empty() ? 1 : 0;
  if (ret == 0) {
    negicc::log_info("Writing TIFF '%s'\n", negicc::control_escaped(o.output).c_str());
    ret = write_tiff(proc.get(), out.attach_profile, out_tmp, {}, nullptr, &opened);
  }
  if (ret != 0) {
    if (opened && outs.any_direct()) unlink(json_path.c_str());
    return 1;
  }
  if (o.no_metadata) {
    if (!outs.commit()) return 1;
    unlink(json_path.c_str());
    return 0;
  }

  // The record: its own schema, so that nothing reads it as a scan's.
  auto num = [](double v, const char* fmt) -> nlohmann::ordered_json {
    if (!std::isfinite(v)) return nullptr;
    char buf[64];
    snprintf(buf, sizeof(buf), fmt, v);
    return strtod(buf, nullptr);
  };
  nlohmann::ordered_json j;
  j["schema"] = "negicc.neg_process.virtual/1";
  j["tool"] = {{"name", "neg_process"}, {"version", neg_process_version()}};
  nlohmann::ordered_json argv = nlohmann::ordered_json::array();
  for (int i = 0; i < o.argc; ++i) argv.push_back(o.argv[i]);
  j["argv"] = argv;
  j["material"] = "virtual";
  j["input"] = {{"file", o.files[0]},
                {"make", proc->imgdata.idata.make},
                {"model", proc->imgdata.idata.model},
                {"size", {w, h}},
                {"sensor_clip_share", num(clipped_share, "%.6f")}};
  j["film"] = {{"stock", o.film_stock},
               {"bundle", bundle.key},
               {"interlayer", film.has_interlayer},
               {"exposure_stops", num(o.film_exposure, "%.4g")},
               {"mid_grey_density", {num(grey_density[0], "%.4f"), num(grey_density[1], "%.4f"),
                                     num(grey_density[2], "%.4f")}}};
  j["camera_anchor"] = {{"stops", num(anchor.stops, "%.3f")},
                        {"source", anchor.from_jpeg ? "jpeg" : "fixed"},
                        {"why_fixed", anchor.from_jpeg ? nlohmann::ordered_json(nullptr)
                                                       : nlohmann::ordered_json(std::string(anchor.why))},
                        {"tones", anchor.tones},
                        {"residual_lstar", anchor.from_jpeg ? num(anchor.residual, "%.3f") : nullptr}};
  j["print"] = {{"material", pp.id},
                {"value", pp.value},
                {"settings", nlohmann::ordered_json::parse(pp.settings, nullptr, false)},
                {"a", num(print_a, "%.6f")},
                {"a_rule", "the film's mid grey shows at L* 50"},
                {"a_at_end", a_at_end},
                {"mid_grey_lstar", num(negicc::anchor_lstar(shown_y), "%.2f")},
                {"gains", {1, 1, 1}}};
  j["output"] = {{"file", o.output},
                 {"colorspace", out.attach_profile},
                 {"at_white_share", num(at_white / px, "%.6f")},
                 {"at_black_share", num(at_black / px, "%.6f")}};
  j["timings_ms"] = {{"expose", num(1000.0 * (t_expose_1 - t_expose_0), "%.1f")},
                     {"print", num(1000.0 * (t_print_1 - t_expose_1), "%.1f")},
                     {"total", num(1000.0 * (omp_get_wtime() - t_start), "%.1f")}};
  const std::string json_tmp = outs.stage(json_path);
  if (json_tmp.empty()) return 1;
  FILE* fp = fopen(json_tmp.c_str(), "w");
  if (!fp) {
    negicc::log_error("Cannot open sidecar file %s for writing\n", negicc::control_escaped(json_path).c_str());
    return 1;
  }
  const std::string text = j.dump(2, ' ', false, nlohmann::ordered_json::error_handler_t::replace) + "\n";
  const bool write_ok = fwrite(text.data(), 1, text.size(), fp) == text.size();
  const bool close_ok = fclose(fp) == 0;
  if (!write_ok || !close_ok) {
    negicc::log_error("Failed to flush/close sidecar %s\n", negicc::control_escaped(json_path).c_str());
    return 1;
  }
  return outs.commit() ? 0 : 1;
}
