// Copyright 2024-2026 Alpha Lam <arufa.hc@gmail.com>
//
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

// neg_process's pipeline: the backends, and the stages main runs in turn (prepare, decode, finish_search_passes,
// begin_conversion, render, solve, convert and write). Their declarations are the pipeline part of negicc.h.

#include <lcms2.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "libraw/libraw.h"
#include "negicc.h"
#include "nlohmann/json.hpp"

// The files a run's options name, as the sidecar records them (defined in np_output.cc): a reused sidecar is checked
// against them.
nlohmann::ordered_json option_files_json(int argc, char** argv, const std::vector<std::string>& inputs,
                                         const std::string& output, const std::vector<std::string>& bundle_files);

// ====================================================================================================================
// Pipeline: code
// The backends, and the stages main runs in turn: prepare, decode, finish_search_passes, begin_conversion, render,
// solve, convert and write.
// ====================================================================================================================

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
                    : (r.imgdata.other.shutter > 0 ? (double)r.imgdata.other.shutter : kDefaultScanShutterS);
  iso_out = (has_exif_exp && exif_iso_d > 0.0)
                ? std::round(exif_iso_d)
                : (r.imgdata.other.iso_speed > 0 ? std::round((double)r.imgdata.other.iso_speed) : kDefaultScanIso);
  if ((!have_shutter || !have_iso) && !warned_default_exposure) {
    warned_default_exposure = true;
    log_warn("Missing EXIF exposure metadata in %s; falling back to %.4g s, ISO %.0f\n",
            exposure_file.c_str(), shutter_out, iso_out);
  }
}

RgbInput Scan::image() {
  RgbInput img;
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

// The debayer's and the merge's arguments for a region of a mosaic.
static negicc::GrainAwareDebayerArgs debayer_args(const MosaicInput& in, const Region& region, int dst_w, int dst_h,
                                                  uint16_t* rgb_out) {
  negicc::GrainAwareDebayerArgs ga{};
  ga.cfa_bayer = in.frames[0];
  ga.src_w = in.width;
  ga.src_h = in.height;
  ga.rx = region.x;
  ga.ry = region.y;
  ga.rw = region.w;
  ga.rh = region.h;
  ga.rot_cw = region.rot_cw;
  ga.hflip = region.hflip;
  ga.vflip = region.vflip;
  ga.dst_w = dst_w;
  ga.dst_h = dst_h;
  ga.filters = in.filters;
  ga.white_level = in.white_level;
  ga.eps = 4096.0f;
  ga.rgb_out = rgb_out;
  ga.flat = in.flat;
  ga.flat_x0 = region.x;
  ga.flat_y0 = region.y;
  ga.cfa_pitch = in.pitch;
  return ga;
}

static negicc::PixelShiftMergeArgs merge_args(const MosaicInput& in, const Region& region, int dst_w, int dst_h,
                                              uint16_t* rgb_out) {
  negicc::PixelShiftMergeArgs pm{};
  pm.bayer_f0 = in.frames[0];
  pm.bayer_f1 = in.frames[1];
  pm.bayer_f2 = in.frames[2];
  pm.bayer_f3 = in.frames[3];
  pm.src_w = in.width;
  pm.src_h = in.height;
  pm.rx = region.x;
  pm.ry = region.y;
  pm.rw = region.w;
  pm.rh = region.h;
  pm.rot_cw = region.rot_cw;
  pm.hflip = region.hflip;
  pm.vflip = region.vflip;
  pm.dst_w = dst_w;
  pm.dst_h = dst_h;
  pm.filters = in.filters;
  pm.white_level = in.white_level;
  pm.rgb_out = rgb_out;
  pm.flat = in.flat;
  pm.flat_x0 = region.x;
  pm.flat_y0 = region.y;
  pm.cfa_pitch = in.pitch;
  return pm;
}

void CpuBackend::render(const MosaicInput& in, const Region& region, int dst_w, int dst_h,
                        std::vector<uint16_t>& rgb_out, const std::function<void(int)>&) {
  rgb_out.resize((size_t)std::max(dst_w, 0) * std::max(dst_h, 0) * 3);
  if (in.n_frames == 1) negicc::cpu_grain_aware_debayer(debayer_args(in, region, dst_w, dst_h, rgb_out.data()));
  else negicc::cpu_pixel_shift_merge(merge_args(in, region, dst_w, dst_h, rgb_out.data()));
  render_ran = "cpu";
}

namespace {
// Device memory, freed at the end of its scope.
struct DeviceMem {
  void* p = nullptr;
  DeviceMem() = default;
  DeviceMem(const DeviceMem&) = delete;
  DeviceMem& operator=(const DeviceMem&) = delete;
  ~DeviceMem() { reset(); }
  void reset() {
    negicc::gpu_free(p);
    p = nullptr;
  }
  void* alloc(size_t bytes) {
    reset();
    p = negicc::gpu_malloc(bytes);
    return p;
  }
  void* upload(const void* host, size_t bytes) {
    negicc::gpu_upload(alloc(bytes), host, bytes);
    return p;
  }
};
}  // namespace

void GpuBackend::render(const MosaicInput& in, const Region& region, int dst_w, int dst_h,
                        std::vector<uint16_t>& rgb_out, const std::function<void(int)>& frame_done) {
  // The CPU's when there is nothing to render or no device runs this build's kernels. The device is asked for here,
  // where a step first needs it, so a run without such a step never starts it.
  if (dst_w <= 0 || dst_h <= 0 || in.width <= 0 || in.height <= 0 || !negicc::gpu_device_available()) {
    CpuBackend::render(in, region, dst_w, dst_h, rgb_out, frame_done);
    return;
  }
  // A mosaic's rows are pitch elements apart, and its last row holds width of them.
  const size_t mosaic_bytes = ((size_t)in.pitch * (size_t)(in.height - 1) + (size_t)in.width) * sizeof(uint16_t);
  DeviceMem frames[4], flat_block, out;
  MosaicInput dev = in;
  // Each of the host's mosaics goes as soon as its copy is on the device: the two are held for one frame at a time.
  for (int k = 0; k < in.n_frames; ++k) {
    dev.frames[k] = static_cast<const uint16_t*>(frames[k].upload(in.frames[k], mosaic_bytes));
    frame_done(k);
  }
  if (in.flat.gain) {
    // The flat field's tables are one block; the copy's tables sit at the same offsets in it.
    if (!in.flat_tables) throw negicc::GpuError("a flat field without its tables cannot be copied to the device");
    const char* host = static_cast<const char*>(in.flat_tables->host_block());
    const char* copy = static_cast<const char*>(flat_block.upload(host, in.flat_tables->host_bytes()));
    auto moved = [&](const void* ptr) { return copy + (static_cast<const char*>(ptr) - host); };
    dev.flat.gain = reinterpret_cast<const float*>(moved(in.flat.gain));
    dev.flat.ax_i = reinterpret_cast<const int*>(moved(in.flat.ax_i));
    dev.flat.ax_t = reinterpret_cast<const float*>(moved(in.flat.ax_t));
    dev.flat.ay_i = reinterpret_cast<const int*>(moved(in.flat.ay_i));
    dev.flat.ay_t = reinterpret_cast<const float*>(moved(in.flat.ay_t));
  }
  const size_t out_bytes = (size_t)dst_w * dst_h * 3 * sizeof(uint16_t);
  uint16_t* dev_out = static_cast<uint16_t*>(out.alloc(out_bytes));
  if (dev.n_frames == 1) negicc::gpu_grain_aware_debayer(debayer_args(dev, region, dst_w, dst_h, dev_out));
  else negicc::gpu_pixel_shift_merge(merge_args(dev, region, dst_w, dst_h, dev_out));
  // The kernel has finished (the two calls wait for it). The device's mosaics and flat field go before the host's
  // picture is made, which is first written by the download: the picture is never held beside the mosaics.
  for (DeviceMem& f : frames) f.reset();
  flat_block.reset();
  rgb_out.resize((size_t)dst_w * dst_h * 3);
  negicc::gpu_download(rgb_out.data(), dev_out, out_bytes);
  render_ran = "gpu";
}

void GpuBackend::convert(const OutputSpec& out, const negicc::PipelineConfig& pc, const float merged_matrix[9],
                         const RgbInput& img) {
  // The CPU's for an encoding or a layout the device's render does not make, and when no device runs this build's
  // kernels (asked for last, so that a conversion the device would not run anyway does not start it).
  if ((out.encoding != ENCODE_SRGB && out.encoding != ENCODE_SRGB_LINEAR) || img.channels != 3 ||
      !negicc::gpu_device_available()) {
    CpuBackend::convert(out, pc, merged_matrix, img);
    return;
  }
  // The picture is copied to the device and read there, so the result may be copied back over it.
  const negicc::RgbView frame = negicc::RgbView::from_interleaved_rgb(img.pixels, img.width, img.height);
  GpuRenderer renderer;
  renderer.render_over_frame = true;   // the device holds the picture once: the render replaces its copy
  renderer.bind_frame(frame);
  negicc::RenderArgs a{};
  a.in_view = &frame;
  a.width = img.width;
  a.height = img.height;
  a.matrix = merged_matrix;
  a.cfg = pc;
  a.out_type = 0;   // 16-bit codes
  a.out = img.pixels;
  renderer.render(a);
  convert_ran = "gpu";
}

// Whether the steps that can run on a CUDA device may: the search's passes and the full-size steps, by one rule. Not
// with --dino_backend cpu, which keeps everything on the CPU, and not under --check_renderer, which runs the search's
// passes on the CPU to compare them with the device's: its picture is the CPU's throughout.
static bool device_allowed(const Options& o) { return !o.check_renderer && o.dino_backend != "cpu"; }

std::unique_ptr<Backend> make_backend(const Options& o) {
  if (device_allowed(o)) return std::make_unique<GpuBackend>();
  return std::make_unique<CpuBackend>();
}

void CpuBackend::convert(const OutputSpec& out, const negicc::PipelineConfig& pc, const float merged_matrix[9],
                         const RgbInput& img) {
  convert_ran = "cpu";
  const int width = img.width, height = img.height, ch = img.channels;
  uint16_t* pixels = img.pixels;
  // The sRGB encodings and ENCODE_NONE (the corrected RGB, already in [0, 1]) write 16-bit codes in place.
  auto convert_in_place = [&](auto stage) {
    #pragma omp parallel for schedule(static)
    for (int j = 0; j < height; ++j) {
      for (int i = 0; i < width; ++i) {
        uint16_t* px = &pixels[((size_t)j * width + i) * ch];
        const Rgb v = stage(px);
        px[0] = negicc::quantize_u16(v.r);
        px[1] = negicc::quantize_u16(v.g);
        px[2] = negicc::quantize_u16(v.b);
      }
    }
  };
  if (out.encoding == ENCODE_SRGB || out.encoding == ENCODE_SRGB_LINEAR) {
    convert_in_place([&](const uint16_t* px) { return negicc::convert_pixel(pc, merged_matrix, px); });
  } else if (out.encoding == ENCODE_CUSTOM) {
    // Through Little-CMS from XYZ, a row at a time, into the image's own layout (3 samples, or LibRaw's 4).
    #pragma omp parallel
    {
      cmsHTRANSFORM thread_xform = cmsCreateTransform(out.xyz, TYPE_XYZ_FLT, out.custom,
                                                      ch == 3 ? TYPE_RGB_16 : TYPE_RGBA_16, INTENT_PERCEPTUAL, 0);
      std::vector<float> xyz_row(width * 3);

      #pragma omp for schedule(static)
      for (int j = 0; j < height; ++j) {
        for (int i = 0; i < width; ++i) {
          const uint16_t* px = &pixels[((size_t)j * width + i) * ch];
          const Rgb v = negicc::convert_pixel_pcs(pc, merged_matrix, px);
          xyz_row[i * 3 + 0] = v.r;
          xyz_row[i * 3 + 1] = v.g;
          xyz_row[i * 3 + 2] = v.b;
        }
        cmsDoTransform(thread_xform, xyz_row.data(), &pixels[(size_t)j * width * ch], width);
      }
      cmsDeleteTransform(thread_xform);
    }
  } else {
    convert_in_place([&](const uint16_t* px) { return negicc::convert_pixel_corrected(pc, merged_matrix, px); });
  }
}

// A custom -P profile is written through: the conversion writes three samples a pixel through a transform from PCS
// XYZ into it (CpuBackend::convert), which LittleCMS cannot build for a Gray or CMYK profile, or for one without a
// transform from the PCS. False, with the error logged, for one it cannot.
static bool output_profile_ok(const std::string& arg) {
  cmsHPROFILE prof = cmsOpenProfileFromFile(resolve_profile_path(arg).c_str(), "r");
  if (!prof) {
    log_error("Cannot read output ICC profile: %s\n", arg.c_str());
    return false;
  }
  cmsHPROFILE xyz = cmsCreateXYZProfile();
  cmsHTRANSFORM probe = nullptr;
  if (cmsGetColorSpace(prof) == cmsSigRgbData) {
    probe = cmsCreateTransform(xyz, TYPE_XYZ_FLT, prof, TYPE_RGB_16, INTENT_PERCEPTUAL, 0);
  }
  if (probe) cmsDeleteTransform(probe);
  cmsCloseProfile(xyz);
  cmsCloseProfile(prof);
  if (!probe) {
    log_error("Output ICC profile %s is not an RGB profile that can be converted to from PCS XYZ\n", arg.c_str());
  }
  return probe != nullptr;
}

// Whether a path a previous run's sidecar records names this run's path: the same name as the sidecar records it
// (its bytes that are not UTF-8 as U+FFFD, utf8_replaced), or the same existing file.
bool paths_match(const std::string& recorded, const std::string& path) {
  if (recorded == path || recorded == utf8_replaced(path)) return true;
  std::error_code ec;
  if (std::filesystem::exists(recorded, ec) && std::filesystem::exists(path, ec) &&
      std::filesystem::equivalent(recorded, path, ec)) {
    return true;
  }
  return false;
}

static bool extract_cli_egb(const nlohmann::ordered_json& cli, float& e_out, float& g_out, float& b_out) {
  if (!cli.is_array()) return false;
  bool got_e = false, got_g = false, got_b = false;
  for (size_t i = 0; i + 1 < cli.size(); ++i) {
    if (!cli[i].is_string() || !cli[i + 1].is_string()) continue;
    const std::string flag = cli[i].get<std::string>();
    const std::string val_str = cli[i + 1].get<std::string>();
    char* end = nullptr;
    const float v = std::strtof(val_str.c_str(), &end);
    if (!end || *end != '\0' || !std::isfinite(v)) continue;
    if (flag == "-E" || flag == "--exposure_comp") {
      e_out = v;
      got_e = true;
      ++i;
    } else if (flag == "--gain_g") {
      g_out = v;
      got_g = true;
      ++i;
    } else if (flag == "--gain_b") {
      b_out = v;
      got_b = true;
      ++i;
    }
  }
  return got_e && got_g && got_b;
}

// The arguments of a run that decide its result, normalised so that spelling and order do not matter: argv without
// the program name, the output (-o, --output, -oFILE) and the knobs (--brightness, --tint, --warmth); each option under
// its long name (-E and --exposure_comp alike) with its values ("--flag value", "--flag=value" or a short flag's
// attached "-Evalue" alike), the options sorted by name (an option given twice keeps its order), then "--" and the
// positional arguments (the inputs) in their order. Options neg_process does not know keep their own group.
static std::vector<std::string> result_args(const std::vector<std::string>& argv) {
  struct Opt {
    const char* shrt;
    const char* lng;
    int arity;  // values; -1: --roi (up to 7 numbers, or auto [h|v]); -16: up to 16 numbers (--probe_stops)
    bool skip;  // the output, the knobs and the development aids (which leave the result as it is)
  };
  static const Opt kOpts[] = {
      {"-C", "--no_crop", 0, false},      {"-q", "--quality", 1, false},        {"-r", "--r_coeff", 3, false},
      {"-g", "--g_coeff", 3, false},      {"-b", "--b_coeff", 3, false},        {"-E", "--exposure_comp", 1, false},
      {"", "--no-metadata", 0, false},    {"", "--gain_g", 1, false},           {"", "--gain_b", 1, false},
      {"", "--brightness", 1, true},      {"", "--tint", 1, true},              {"", "--warmth", 1, true},
      {"", "--film_stock", 1, false},     {"", "--light_source", 1, false},     {"-p", "--film_profile", 1, false},
      {"-P", "--colorspace", 1, false},   {"", "--roi", -1, false},             {"", "--film_format", 1, false},
      {"", "--rot", 1, false},            {"", "--rot_cw", 1, false},           {"", "--hflip", 0, false},
      {"", "--vflip", 0, false},          {"-o", "--output", 1, true},          {"", "--dino", 1, false},
      {"", "--list_profiles", 0, false},  {"", "--dino_backend", 1, false},     {"", "--dino_iters", 1, false},
      {"", "--target", 1, false},         {"", "--bundle_target", 1, false},    {"", "--fit_curves", 1, false},
      {"", "--flat", 1, false},           {"", "--tone_stage", 1, false},       {"", "--film_base", 1, false},
      {"", "--print", 1, false},           {"", "--check_renderer", 0, true},
      {"", "--probe_intent", 1, true},    {"", "--probe_params", 1, true},      {"", "--probe_stops", -16, true},
  };
  auto is_number = [](const std::string& t) {
    char* e = nullptr;
    std::strtod(t.c_str(), &e);
    return !t.empty() && e && *e == '\0';
  };
  auto canonical = [](const char* lng) {
    const std::string l = lng;
    return l == "--rot" ? std::string("--rot_cw") : l == "--bundle_target" ? std::string("--target") : l;
  };
  std::vector<std::vector<std::string>> groups;  // [name, values...]
  std::vector<std::string> positional;
  for (size_t i = 1; i < argv.size(); ++i) {
    const std::string& a = argv[i];
    if (a.size() < 2 || a[0] != '-' || is_number(a)) {
      positional.push_back(a);
      continue;
    }
    std::string flag = a, attached;
    bool has_attached = false;
    if (a.compare(0, 2, "--") == 0) {
      const size_t eq = a.find('=');
      if (eq != std::string::npos) {
        flag = a.substr(0, eq);
        attached = a.substr(eq + 1);
        has_attached = true;
      }
    } else if (a.size() > 2) {  // a short flag with its value attached
      flag = a.substr(0, 2);
      attached = a.substr(2);
      has_attached = true;
    }
    const Opt* opt = nullptr;
    for (const Opt& o : kOpts)
      if (flag == o.lng || (o.shrt[0] && flag == o.shrt)) opt = &o;
    std::vector<std::string> g = {opt ? canonical(opt->lng) : flag};
    if (has_attached) g.push_back(attached);
    if (opt && opt->arity < -1) {
      // Up to -arity numbers.
      while ((int)g.size() <= -opt->arity && i + 1 < argv.size() && is_number(argv[i + 1])) g.push_back(argv[++i]);
    } else if (opt && opt->arity < 0) {
      // --roi: auto [h|v], or x y w h [rot_cw [hflip [vflip]]].
      while (g.size() < 8 && i + 1 < argv.size()) {
        const std::string& v = argv[i + 1];
        const bool ok = g.size() == 1   ? (v == "auto" || is_number(v))
                        : g[1] == "auto" ? (g.size() == 2 && (v == "h" || v == "v" || v == "H" || v == "V"))
                                         : is_number(v);
        if (!ok) break;
        g.push_back(argv[++i]);
      }
    } else if (opt) {
      for (int k = (int)g.size() - 1; k < opt->arity && i + 1 < argv.size(); ++k) g.push_back(argv[++i]);
    }
    if (opt && opt->skip) continue;
    // A turn is one of 0, 90, 180 and 270 however it was written (-90 is 270, 360 is 0), as parse_options keeps it:
    // --rot_cw's value and --roi's fifth number.
    auto turn = [](std::string& v) {
      char* e = nullptr;
      const long t = std::strtol(v.c_str(), &e, 10);
      if (!v.empty() && e && *e == '\0' && t % 90 == 0) v = std::to_string(((t % 360) + 360) % 360);
    };
    if (g[0] == "--rot_cw" && g.size() == 2) turn(g[1]);
    if (g[0] == "--roi" && g.size() >= 6 && g[1] != "auto") turn(g[5]);
    groups.push_back(g);
  }
  std::stable_sort(groups.begin(), groups.end(),
                   [](const std::vector<std::string>& x, const std::vector<std::string>& y) { return x[0] < y[0]; });
  std::vector<std::string> out;
  for (const auto& g : groups) out.insert(out.end(), g.begin(), g.end());
  out.push_back("--");
  out.insert(out.end(), positional.begin(), positional.end());
  return out;
}

// Whether two argument tokens are the same number (1 and 1.0, 0.5 and .5): a finite number in full on both sides.
static bool same_number(const std::string& a, const std::string& b) {
  char* ea = nullptr;
  char* eb = nullptr;
  const double va = std::strtod(a.c_str(), &ea);
  const double vb = std::strtod(b.c_str(), &eb);
  return !a.empty() && !b.empty() && ea && *ea == '\0' && eb && *eb == '\0' && std::isfinite(va) &&
         std::isfinite(vb) && va == vb;
}

// Whether the previous run (its sidecar's argv) was given the same arguments as this one, apart from the output and the
// knobs: the same normalised arguments (result_args), a number also matching the same number written otherwise (1 and
// 1.0) and a path the same existing file. Any option that changes the result (the profile, the flat field, -r/-g/-b,
// -E, --target, the gains, --roi, --film_format, -P, --fit_curves, -q, --no_crop, --dino, --dino_iters ...) must
// therefore be the same. A sidecar without an argv array matches nothing.
static bool argv_matches_except_knobs(const nlohmann::ordered_json& argv_json, const Options& o, std::string& why) {
  if (!argv_json.is_array()) {
    why = "it records no argv";
    return false;
  }
  std::vector<std::string> prev, cur;
  for (const auto& a : argv_json) {
    if (!a.is_string()) {
      why = "its argv is not a list of strings";
      return false;
    }
    prev.push_back(a.get<std::string>());
  }
  // This run's arguments as the sidecar would record them (utf8_replaced), as the previous run's were.
  for (int i = 0; i < o.argc; ++i) cur.push_back(utf8_replaced(o.argv[i]));
  const std::vector<std::string> pa = result_args(prev), ca = result_args(cur);
  if (pa.size() != ca.size()) {
    why = "it was given other arguments";
    return false;
  }
  for (size_t i = 0; i < pa.size(); ++i) {
    if (pa[i] != ca[i] && !same_number(pa[i], ca[i]) &&
        !(is_regular_file(pa[i]) && is_regular_file(ca[i]) && paths_match(pa[i], ca[i]))) {
      why = "it was given " + pa[i] + " where this run has " + ca[i];
      return false;
    }
  }
  return true;
}

// A previous run's print, for a run that reuses its sidecar: profile.print's A and its search's record; a knob run's
// sidecar records the A before the knobs (knobs.base.a), which the reusing run starts from.
static void read_cached_print(const nlohmann::ordered_json& j, CachedSidecar& c) {
  const nlohmann::ordered_json none;
  const auto& prof = j.contains("profile") && j["profile"].is_object() ? j["profile"] : none;
  const auto& print = prof.is_object() && prof.contains("print") && prof["print"].is_object() ? prof["print"] : none;
  if (print.is_object() && print.contains("a") && print["a"].is_number()) {
    c.print_a = print["a"].get<double>();
    if (print.contains("search") && print["search"].is_object()) c.print_search_json_str = print["search"].dump();
  }
  const auto& knobs = j.contains("knobs") && j["knobs"].is_object() ? j["knobs"] : none;
  const auto& base = knobs.is_object() && knobs.contains("base") && knobs["base"].is_object() ? knobs["base"] : none;
  if (base.is_object() && base.contains("a") && base["a"].is_number()) c.print_a = base["a"].get<double>();
}

// Recorded G and B input curves (--fit_curves ref:..., or a previous run's sidecar) on the bracket profile pd they are
// composed into: the shape the fit holds every curve to (held at or below ref, monotonic and within max_dev_stops of
// the base TRC over the whole input table, curve_shape_ok). Numbers typed by hand, or edited, could step the table at
// ref, fold it over or move it arbitrarily far from the bracket's TRC; a fit's own numbers (written to 9 significant
// digits, which round-trip a float) pass. -1 when both pass, else the channel that does not (0 G, 1 B).
static int recorded_curve_off_shape(const negicc::InputCurves& c, const ProfileData& pd) {
  const float dev = negicc::CurveFitOptions().max_dev_stops;
  for (int i = 0; i < 2; ++i) {
    if (!negicc::curve_shape_ok(c.a[i], c.k[i], c.u_med[i], c.ref[i], pd.in_trc_size[i + 1], dev, c.u_hold(i))) {
      return i;
    }
  }
  return -1;
}

// Whether the search's passes run on the GPU: a USE_CUDA=1 build with a device that runs its kernels, unless
// --dino_backend cpu or --check_renderer (the CPU's, counted, and compared with the GPU's where it can run them).
static bool search_runs_on_gpu(const Options& o) { return device_allowed(o) && negicc::gpu_device_available(); }

// The checks and the reading of a previous run's sidecar j (try_load_cached_sidecar); false with why when it does not
// serve this conversion.
static bool load_cached_sidecar(const nlohmann::ordered_json& j, const Options& o, Setup& s, std::string& why) {
  if (j.value("schema", "") != "negicc.neg_process.sidecar/1") return why = "it has another schema", false;
  // The same build: another neg_process may convert the same arguments differently.
  if (!j.contains("tool") || !j["tool"].is_object() ||
      j["tool"].value("version", "") != std::string(neg_process_version())) {
    return why = std::string("it was written by another neg_process build (this one is ") + neg_process_version() + ")",
           false;
  }
  if (!argv_matches_except_knobs(j.value("argv", nlohmann::ordered_json()), o, why)) return false;
  // --check_renderer checks the search's passes, so it runs them. A search's result depends on where its passes ran
  // (the GPU's and the CPU's differ in their last digits): the sidecar's must have run where this run's would.
  if (o.check_renderer) return why = "--check_renderer runs the search", false;
  if (j.contains("auto") && j["auto"].is_object()) {
    const std::string ran = j["auto"].value("renderer", std::string("cpu"));
    const bool ran_on_gpu = ran == "gpu";   // "cpu, compared with the gpu": the search read the CPU's passes
    if (ran_on_gpu != search_runs_on_gpu(o)) {
      return why = std::string("its search's passes ran on the ") + (ran_on_gpu ? "GPU" : "CPU") +
                   " and this run's run on the " + (ran_on_gpu ? "CPU" : "GPU"), false;
    }
  }

  if (!j.contains("inputs") || !j["inputs"].is_object() || !j["inputs"].contains("raw_files") ||
      !j["inputs"]["raw_files"].is_array()) {
    return why = "it records no inputs", false;
  }
  const auto& raw_files = j["inputs"]["raw_files"];
  if (raw_files.size() != o.files.size()) return why = "it converted another number of files", false;
  for (size_t i = 0; i < o.files.size(); ++i) {
    if (!raw_files[i].is_string() || !paths_match(raw_files[i].get<std::string>(), o.files[i])) {
      return why = "it converted other files", false;
    }
  }
  // The same files, not only the same names: a capture saved again under the same name has another size or CRC-32.
  // (Not the modification time: a file copied or downloaded again, as negicc-web stages its inputs, keeps its content.)
  const auto& stats = j["inputs"].value("raw_file_stats", nlohmann::ordered_json());
  if (!stats.is_array() || stats.size() != o.files.size()) {
    return why = "it records no input file sizes and CRCs", false;
  }
  s.input_fingerprints.assign(o.files.size(), FileFingerprint{});
  for (size_t i = 0; i < o.files.size(); ++i) {
    FileFingerprint& fp = s.input_fingerprints[i];
    fp.ok = file_fingerprint(o.files[i], fp.size, fp.crc);
    const auto& st = stats[i];
    // Both recorded, as unsigned integers: a missing key must not read as 0 and match an empty file's CRC.
    if (!st.is_object() || !st.contains("size") || !st["size"].is_number_unsigned() || !st.contains("crc32") ||
        !st["crc32"].is_number_unsigned()) {
      return why = "it records no size and CRC-32 for " + o.files[i], false;
    }
    if (!fp.ok || st["size"].get<uintmax_t>() != fp.size || st["crc32"].get<uint32_t>() != fp.crc) {
      return why = o.files[i] + " is not the file it converted", false;
    }
  }

  // The files the options name (a bundle, a flat field, an output profile, a print, a head): the same files, unchanged.
  // A sidecar written before they were recorded is not reused: what it converted with cannot be told.
  {
    const auto& was = j["inputs"].value("option_files", nlohmann::ordered_json());
    if (!was.is_array()) return why = "it does not record the files its options name", false;
    const nlohmann::ordered_json now =
        option_files_json(o.argc, o.argv, o.files, o.output, s.is_bundle ? bundle_side_files(s.bundle) : std::vector<std::string>{});
    bool same = was.size() == now.size();
    for (size_t i = 0; same && i < now.size(); ++i) {
      same = was[i].is_object() && was[i].value("arg", nlohmann::ordered_json()).is_string() &&
             paths_match(was[i]["arg"].get<std::string>(), now[i]["arg"].get<std::string>()) &&
             was[i].value("size", nlohmann::ordered_json()) == now[i]["size"] && !now[i]["size"].is_null() &&
             was[i].value("crc32", nlohmann::ordered_json()) == now[i]["crc32"];
      if (!same) return why = now[i]["arg"].get<std::string>() + " is not the file it converted with", false;
    }
    if (!same) return why = "its options name other files", false;
  }

  // A film base capture is part of what was converted: the same file, not only the same name.
  if (!o.film_base_file.empty()) {
    const auto fbj = j.value("film_base", nlohmann::ordered_json());
    const auto cap = fbj.is_object() ? fbj.value("capture", nlohmann::ordered_json()) : nlohmann::ordered_json();
    const auto cf = cap.is_object() ? cap.value("file", nlohmann::ordered_json()) : nlohmann::ordered_json();
    uintmax_t size = 0;
    uint32_t crc = 0;
    if (!cf.is_object() || !cf.contains("size") || !cf["size"].is_number_unsigned() || !cf.contains("crc32") ||
        !cf["crc32"].is_number_unsigned() || !file_fingerprint(o.film_base_file, size, crc) ||
        cf["size"].get<uintmax_t>() != size || cf["crc32"].get<uint32_t>() != crc) {
      return why = o.film_base_file + " is not the film base capture it converted with", false;
    }
  }

  if (!j.contains("profile") || !j["profile"].is_object()) return false;
  const auto& prof = j["profile"];
  const std::string prof_type = prof.value("type", "");
  const std::string prof_path = prof.value("path", "");
  if (s.is_bundle) {
    if (prof_type != "bundle") return false;
    if (!paths_match(prof_path, s.bundle.path)) return false;
    if (prof.value("input_space", "") != std::string(to_string(s.bundle.input_space))) return false;
  } else {
    if (prof_type != "icc") return false;
    if (!paths_match(prof_path, s.film_prof_arg) && !paths_match(prof_path, resolve_profile_path(s.film_prof_arg))) {
      return false;
    }
  }

  if (!j.contains("geometry") || !j["geometry"].is_object()) return false;
  const auto& geom = j["geometry"];
  if (!geom.contains("rot_cw") || !geom["rot_cw"].is_number_integer() || geom["rot_cw"].get<int>() != o.rot_cw) {
    return false;
  }
  if (!geom.contains("hflip") || !geom["hflip"].is_boolean() || geom["hflip"].get<bool>() != o.hflip) return false;
  if (!geom.contains("vflip") || !geom["vflip"].is_boolean() || geom["vflip"].get<bool>() != o.vflip) return false;
  const std::string roi_source = geom.value("roi_source", "");
  if (o.roi_auto) {
    if (roi_source != "auto" && roi_source != "auto_fallback") return false;
    if (j.contains("frame_detection") && j["frame_detection"].is_object()) {
      // The format the detector found (with --film_format auto it records what it found, not "auto").
      if (o.film_format != FILM_FORMAT_AUTO &&
          j["frame_detection"].value("film_format", "") != std::string(film_format_name(o.film_format))) {
        return false;
      }
    }
  } else if (o.has_roi) {
    if (roi_source != "cli" || !geom.contains("roi") || !geom["roi"].is_array() || geom["roi"].size() != 4) {
      return false;
    }
    for (int k = 0; k < 4; ++k) {
      if (!geom["roi"][k].is_number_integer() || geom["roi"][k].get<int>() != o.roi[k]) return false;
    }
  } else {
    if (roi_source != "none") return false;
  }

  if (!j.contains("matrix") || !j["matrix"].is_object() || !j["matrix"].contains("pins") ||
      !j["matrix"]["pins"].is_object()) {
    return false;
  }
  const bool saved_pin_e = j["matrix"]["pins"].value("e", false);
  if (saved_pin_e != s.exposure_given) return false;

  // Match either a previous bundle Auto run ("auto") or a previous single-bracket run on an ICC profile ("dino").
  if (s.is_bundle && (!s.exposure_given || s.pinned_search) && j.contains("auto") && j["auto"].is_object()) {
    const auto& a = j["auto"];
    if (!a.contains("target_idx") || !a["target_idx"].is_number_integer()) return false;
    const int tgt_idx = a["target_idx"].get<int>();
    if (tgt_idx < 0 || tgt_idx >= (int)s.bundle.targets.size()) return false;
    if (s.manual_target_idx >= 0 && s.manual_target_idx != tgt_idx) return false;
    if (a.value("target", "") != s.bundle.targets[tgt_idx].name) return false;
    if (!a.contains("e") || !a["e"].is_number() || !a.contains("g") || !a["g"].is_number() || !a.contains("b") ||
        !a["b"].is_number()) {
      return false;
    }
    const float base_e = a["e"].get<float>();
    const float base_g = a["g"].get<float>();
    const float base_b = a["b"].get<float>();
    auto positive = [](float v) { return std::isfinite(v) && v > 0.0f; };
    if (!positive(base_e) || !positive(base_g) || !positive(base_b))
      return why = "its Auto result is not positive", false;

    s.has_cached_sidecar = true;
    s.bundle_search = true;
    s.cached_sidecar.is_auto = true;
    read_cached_print(j, s.cached_sidecar);
    s.cached_sidecar.target_idx = tgt_idx;
    s.cached_sidecar.target_name = s.bundle.targets[tgt_idx].name;
    s.cached_sidecar.base_e = base_e;
    s.cached_sidecar.base_g = base_g;
    s.cached_sidecar.base_b = base_b;
    s.cached_sidecar.auto_json_str = a.dump();
    s.dino_path = a.value("model", "");
    s.cached_sidecar.dino_backend = a.value("backend", o.dino_backend);
    // Fitted G/B input curves of the previous run (the curve fit's): the knobs act on its result (the
    // re-metered E and the fit's g, b) through the same combined profile, so the curves are replayed, not refitted.
    // A fit that fell back (applied false, channels null) has no curves to replay, but its re-metered values are the
    // base all the same.
    const bool no_curves = j.contains("input_curves") && j["input_curves"].is_object() &&
                           j["input_curves"].value("applied", true) == false &&
                           j["input_curves"].value("channels", nlohmann::ordered_json()).is_null();
    // The re-metered values replace the checked ones: checked again (a remeter.e of -1 aborted solve_grey_knobs).
    auto read_remeter = [&](const nlohmann::ordered_json& ic) {
      if (!ic.contains("remeter") || !ic["remeter"].is_object()) return true;
      const auto& rm = ic["remeter"];
      s.cached_sidecar.base_e = rm.value("e", base_e);
      s.cached_sidecar.base_g = rm.value("g", base_g);
      s.cached_sidecar.base_b = rm.value("b", base_b);
      return positive(s.cached_sidecar.base_e) && positive(s.cached_sidecar.base_g) &&
             positive(s.cached_sidecar.base_b);
    };
    if (no_curves) {
      s.cached_sidecar.input_curves_json_str = j["input_curves"].dump();
      if (!read_remeter(j["input_curves"])) return why = "its re-metered values are not positive", false;
    }
    if (j.contains("input_curves") && j["input_curves"].is_object() && !no_curves) {
      const auto& ic = j["input_curves"];
      negicc::InputCurves c;
      bool ok = ic.contains("channels") && ic["channels"].is_object() && ic.value("target_idx", -1) == tgt_idx;
      const char* names[2] = {"G", "B"};
      for (int i = 0; ok && i < 2; ++i) {
        const auto& ch = ic["channels"].value(names[i], nlohmann::ordered_json());
        ok = ch.is_object() && ch.contains("a") && ch.contains("k") && ch.contains("ref") && ch.contains("u_med");
        if (!ok) break;
        c.a[i] = ch["a"].get<float>();
        c.k[i] = ch["k"].get<float>();
        c.ref[i] = ch["ref"].get<float>();
        c.u_med[i] = ch["u_med"].get<float>();
        if (ch.contains("u_lo")) c.u_lo[i] = ch["u_lo"].get<float>();
      }
      c.hold = ic.value("hold", false);
      if (c.hold && !(ic["channels"]["G"].contains("u_lo") && ic["channels"]["B"].contains("u_lo"))) ok = false;
      for (int i = 0; ok && i < 2; ++i) {
        ok = std::isfinite(c.a[i]) && std::isfinite(c.k[i]) && std::isfinite(c.u_med[i]) && std::isfinite(c.u_lo[i]);
      }
      if (!ok || !positive(c.ref[0]) || !positive(c.ref[1])) return why = "its input curves are not valid", false;
      if (recorded_curve_off_shape(c, s.bundle.targets[tgt_idx].film_prof.data) >= 0) {
        return why = "its input curves are held above ref, are not monotonic, or depart too far from the bracket's "
                     "input TRC", false;
      }
      s.cached_sidecar.has_curves = true;
      s.cached_sidecar.curves = c;
      s.cached_sidecar.curves_source = ic.value("source", "fit");
      s.cached_sidecar.input_curves_json_str = ic.dump();
      if (!read_remeter(ic)) return why = "its re-metered values are not positive", false;
    }
    if (j.contains("intent_field") && j["intent_field"].is_object()) {
      s.cached_sidecar.intent_field_json_str = j["intent_field"].dump();
    }
    if (j.contains("heads") && j["heads"].is_object()) s.cached_sidecar.heads_json_str = j["heads"].dump();
    // The tone curve it applied: replayed as recorded (the knobs act on top).
    if (j.contains("tone_stage") && j["tone_stage"].is_object() && j["tone_stage"].value("applied", false)) {
      const auto& cv = j["tone_stage"].value("curve", nlohmann::ordered_json());
      double q[4];
      const char* keys[4] = {"black", "white", "gamma", "contrast"};
      bool ok = cv.is_object();
      for (int i = 0; ok && i < 4; ++i) {
        ok = cv.contains(keys[i]) && cv[keys[i]].is_number();
        if (ok) q[i] = cv[keys[i]].get<double>();
      }
      if (!ok) return why = "its tone curve is not valid", false;
      ToneCurve& tc = s.cached_sidecar.tone_curve;
      tc.black = q[0];
      tc.white = q[1];
      tc.gamma = q[2];
      tc.contrast = q[3];
      if (!tone_curve_ok(tc)) return why = "its tone curve is not one the tone stage makes", false;
      s.cached_sidecar.has_tone = true;
    }
    return true;
  }

  if (!s.is_bundle && j.contains("dino") && j["dino"].is_object()) {
    const auto& d = j["dino"];
    float base_e = 0.0f, base_g = 0.0f, base_b = 0.0f;
    if (j.contains("knobs") && j["knobs"].is_object() && j["knobs"].contains("base") &&
        j["knobs"]["base"].is_object()) {
      const auto& kb = j["knobs"]["base"];
      if (!kb.contains("e") || !kb["e"].is_number() || !kb.contains("g") || !kb["g"].is_number() ||
          !kb.contains("b") || !kb["b"].is_number()) {
        return false;
      }
      base_e = kb["e"].get<float>();
      base_g = kb["g"].get<float>();
      base_b = kb["b"].get<float>();
    } else if (!j.contains("cli_equivalent") || !extract_cli_egb(j["cli_equivalent"], base_e, base_g, base_b)) {
      return false;
    }
    if (!std::isfinite(base_e) || !std::isfinite(base_g) || !std::isfinite(base_b) || !(base_e > 0.0f) ||
        !(base_g > 0.0f) || !(base_b > 0.0f)) {
      return why = "its result is not positive", false;
    }
    if (s.exposure_given && std::fabs(base_e - o.exposure_comp) > 1e-4f * std::max(1.0f, std::fabs(o.exposure_comp))) {
      return false;
    }

    s.has_cached_sidecar = true;
    s.cached_sidecar.is_auto = false;
    read_cached_print(j, s.cached_sidecar);
    s.cached_sidecar.target_idx = -1;
    s.cached_sidecar.base_e = base_e;
    s.cached_sidecar.base_g = base_g;
    s.cached_sidecar.base_b = base_b;
    s.cached_sidecar.dino_json_str = d.dump();
    if (j.contains("intent_field") && j["intent_field"].is_object()) {
      s.cached_sidecar.intent_field_json_str = j["intent_field"].dump();
    }
    s.dino_path = d.value("model", "");
    s.cached_sidecar.dino_backend = d.value("backend", o.dino_backend);
    if (j.contains("timings_ms") && j["timings_ms"].is_object()) {
      const auto& tm = j["timings_ms"];
      if (tm.contains("dino_views") && tm["dino_views"].is_number()) {
        s.cached_sidecar.t_dino_views_ms = tm["dino_views"].get<double>();
      }
      if (tm.contains("dino_render") && tm["dino_render"].is_number()) {
        s.cached_sidecar.t_dino_render_ms = tm["dino_render"].get<double>();
      }
      if (tm.contains("dino_inference") && tm["dino_inference"].is_number()) {
        s.cached_sidecar.t_dino_infer_ms = tm["dino_inference"].get<double>();
      }
      if (tm.contains("dino_search") && tm["dino_search"].is_number()) {
        s.cached_sidecar.t_dino_search_ms = tm["dino_search"].get<double>();
      }
    }
    return true;
  }

  return false;
}

// Checks whether <output>.json exists and was written by this build for the same inputs and arguments (apart from the
// output and the knobs), so --brightness, --tint and --warmth move its Auto or DINOv3 result instead of searching
// again.
// Anything unreadable or different refuses the reuse, says why, and leaves s as it was.
static bool try_load_cached_sidecar(const Options& o, Setup& s) {
  const std::string sidecar_path = o.output + ".json";
  if (!is_regular_file(sidecar_path)) return false;
  std::ifstream ifs(sidecar_path);
  if (!ifs.is_open()) return false;
  const nlohmann::ordered_json j = nlohmann::ordered_json::parse(ifs, nullptr, false);
  const bool had = s.has_cached_sidecar, had_search = s.bundle_search;
  const CachedSidecar had_cache = s.cached_sidecar;
  const std::string had_dino_path = s.dino_path;
  std::string why = "it does not match this conversion";
  bool ok = false;
  if (s.density && !o.prints.empty()) {
    // The knobs move each material's print search (density_print_searches), which runs again for them.
    why = "a density output's knobs move its print searches, which run again";
  } else if (!j.is_object()) {
    why = "it is not JSON";
  } else {
    try {
      ok = load_cached_sidecar(j, o, s, why);
    } catch (const std::exception& e) {  // a field of the wrong type
      why = std::string("it cannot be read (") + e.what() + ")";
      ok = false;
    }
    // A print's knobs move the print's A: a sidecar without it, or with one outside this print's range (another
    // bundle's curve), has no print result to move.
    if (ok && !s.print_profs.empty() &&
        !(s.cached_sidecar.print_a >= s.print_cont.a_lo() && s.cached_sidecar.print_a <= s.print_cont.a_hi())) {
      why = "it records no print mid grey A (profile.print.a) within this print's range";
      ok = false;
    }
  }
  if (!ok) {
    s.has_cached_sidecar = had;
    s.bundle_search = had_search;
    s.cached_sidecar = had_cache;
    s.dino_path = had_dino_path;
    log_info("Not reusing %s: %s; converting from scratch\n", sidecar_path.c_str(), why.c_str());
  }
  return ok;
}

// The paper's white is the display's white: a print profile made media-relative, as the ICC defines it (ICC.1:2022
// 6.3.2.2: each of X, Y and Z scaled by the PCS white's over the medium's), as an eye adapted to the paper sees it.
// The node of largest Y in the print's table (PCS XYZ D50 as a lut16 holds it, its code scaled by kPcsScale) is the
// paper's base; each of X, Y and Z of every node is scaled by D50's over the base's, so the base is exactly the
// display's white (its tint is not shown) and no node's Y passes D50's. Another node's X or Z can pass D50's, by a few
// parts in a thousand on the shipped prints, and nothing clamps them; a saturated light colour can also have an sRGB
// channel above 1, which the print, keeping no shoulder, cuts. The bundle's print ICC itself stays absolute. paper_xyz gets the
// base.
static void to_paper_white(ParsedFilmProfile& p, double* paper_xyz = nullptr) {
  if (p.clut.size() < 3) return;           // no table to scale
  const double* d50 = negicc::kPcsWhite;   // the white the outputs write at full scale
  size_t best = 0;
  for (size_t i = 1; i < p.clut.size(); i += 3)
    if (p.clut[i] > p.clut[best * 3 + 1]) best = i / 3;
  double base[3], k[3];
  for (int c = 0; c < 3; ++c) {
    base[c] = (double)p.clut[best * 3 + c] * negicc::kPcsScale;   // in double
    k[c] = d50[c] / base[c];
    if (paper_xyz) paper_xyz[c] = base[c];
  }
  for (size_t i = 0; i < p.clut.size(); ++i) p.clut[i] *= (float)k[i % 3];
  p.rebind_pointers();
}

// --check_renderer's renderer (negicc.h PassThroughRenderer).
static PassThroughRenderer& pass_through_renderer() {
  static PassThroughRenderer r;
  return r;
}

// Rows given with -r, -g and -b that leave the crosstalk correction, as it applies, not invertible.
static const char kRowsNotInvertible[] =
    "-r, -g and -b: the crosstalk correction matrix is not an invertible 3x3 of numbers within float range (its "
    "float determinant a normal float)\n";

// The renderer of the search's passes: --check_renderer's (counting, and comparing with the GPU's where a device runs
// its kernels), the GPU's (search_runs_on_gpu), or null (the CPU's).
static PreviewRenderer* search_renderer(const Options& o, const Setup& s) {
  if (o.check_renderer && !s.renderer) return &pass_through_renderer();
  return s.renderer.get();
}

int prepare(const Options& o, Setup& s) {
  if (o.check_renderer) negicc::cpu_pass_hook = audit_cpu_pass;
  if (!o.flat.empty()) {
    try {
      s.flat_field = negicc::load_flat_field_file(o.flat);
    } catch (const std::exception& e) {
      log_error("%s\n", e.what());
      return 1;
    }
  }

  // The profile: -p, else the built-in bundle of --film_stock and --light_source (or the light the input implies).
  ProfileBundle& bundle = s.bundle;
  if (!o.light_source.empty() && o.implied_light && o.light_source != o.implied_light && !o.tiff_input) {
    log_error("--light_source %s does not fit %s, which takes %s\n", o.light_source.c_str(),
            o.input_mode == InputMode::kLinearDng ? "a linear DNG"
            : o.input_mode == InputMode::kThreeShot ? "three captures, one per light"
                                                    : "a JPEG, converted from sRGB to linear Rec.2020",
            o.implied_light);
    return 1;
  }
  if (!o.light_source.empty() && o.film_stock.empty()) {
    log_error("--light_source requires --film_stock\n");
    return 1;
  }
  if (!o.film_profile.empty()) {
    s.film_prof_arg = o.film_profile;
    try {
      s.is_bundle = load_bundle_arg(s.film_prof_arg, bundle);
    } catch (const std::exception& e) {
      log_error("%s\n", e.what());
      return 1;
    }
    if (!s.is_bundle && !is_regular_file(resolve_profile_path(s.film_prof_arg))) {
      log_error("No profile bundle JSON or ICC profile '%s'\n", s.film_prof_arg.c_str());
      return 1;
    }
  } else if (!o.film_stock.empty()) {
    if (o.light_source.empty() && !o.implied_light) {
      log_error("--film_stock requires --light_source (tri or d65)\n");
      return 1;
    }
    const std::string light = !o.light_source.empty() ? o.light_source : std::string(o.implied_light);
    if (o.light_source.empty()) log_info("Light source: %s, from the input\n", light.c_str());
    std::string error;
    const std::string key = embedded_bundle_key(o.film_stock, light, error);
    if (key.empty()) {
      log_error("%s (--list_profiles lists them)\n", error.c_str());
      return 1;
    }
    try {
      if (!load_embedded_bundle(key, bundle)) {
        log_error("Cannot load built-in profile bundle %s\n", key.c_str());
        return 1;
      }
    } catch (const std::exception& e) {
      log_error("%s\n", e.what());
      return 1;
    }
    s.is_bundle = true;
  }
  if (s.is_bundle) {
    log_info("Profile bundle: %s (%s, %zu brackets)\n", bundle.key.c_str(), bundle.path.c_str(), bundle.targets.size());
  }
  s.has_profile = s.is_bundle || !s.film_prof_arg.empty();
  if (o.knobs_given && !s.has_profile) {
    log_error("--brightness, --tint and --warmth require a film profile (--film_stock and --light_source, or "
              "--film_profile)\n");
    return 1;
  }

  if (o.target_given) {
    if (!s.is_bundle) {
      log_error("--target requires a JSON profile bundle\n");
      return 1;
    }
    const std::string& tgt_str = o.target;
    char* end = nullptr;
    long val = strtol(tgt_str.c_str(), &end, 10);
    if (end && *end == '\0' && val >= 0 && val < (long)bundle.targets.size()) {
      s.manual_target_idx = (int)val;
    } else {
      for (size_t i = 0; i < bundle.targets.size(); ++i) {
        if (bundle.targets[i].name == tgt_str || bundle.targets[i].display_name == tgt_str) {
          s.manual_target_idx = (int)i;
          break;
        }
      }
    }
    if (s.manual_target_idx < 0) {
      log_error("Target '%s' not found in bundle\n", tgt_str.c_str());
      return 1;
    }
  }
  s.exposure_given = o.exposure_given;

  // The crosstalk correction: the bundle's, with any rows -r, -g and -b give in place of its own (for the search too).
  s.r_coeff = o.r_coeff;
  s.g_coeff = o.g_coeff;
  s.b_coeff = o.b_coeff;
  const bool* row_given = o.row_given;
  std::vector<float>* rows[3] = {&s.r_coeff, &s.g_coeff, &s.b_coeff};
  // A rec2020_linear (white-light) bundle takes the white-light decode, which has no crosstalk to correct and, as in
  // negicc-station, decodes single-shot captures only.
  s.white_light = s.is_bundle && bundle.input_space == InputSpace::kRec2020Linear;
  s.camera_rgb_input = o.tiff_input && s.is_bundle && !s.white_light;
  // A film base capture is read as a TriLED scan's mosaic is: camera RGB through the bundle's crosstalk correction.
  if (!o.film_base_file.empty() && (!s.is_bundle || s.white_light)) {
    log_error("--film_base with a capture needs a TriLED (camera_raw_rgb) profile bundle: the capture is read as the "
              "scan's camera RGB, through the bundle's crosstalk correction\n");
    return 1;
  }
  // The density output: the bundle's matrix for the measure, on either light.
  if (o.density) {
    if (!s.is_bundle) {
      log_error("-P %s needs a profile bundle (--film_stock and --light_source, or -p a bundle): the density "
                "matrices are the bundle's\n", o.colorspace.c_str());
      return 1;
    }
    if (!bundle.density_matrix[o.density_measure].present) {
      log_error("The profile bundle %s has no density_matrices.%s: rebuild the bundle with negicc-station "
                "(tools/fit_density_matrices.py), which fits the matrix from the light's spectrum\n",
                bundle.path.c_str(), density_measure_key(o.density_measure));
      return 1;
    }
    // The curve fit is white light's: on a TriLED bundle the curves are the measured ones, and an explicit
    // --fit_curves is refused rather than ignored.
    if (!s.white_light && o.fit_curves != Options::kFitCurvesAuto) {
      log_error("--fit_curves does not apply to a density output from a TriLED bundle (-P %s): its curves are the "
                "measured ones and are not fitted\n", o.colorspace.c_str());
      return 1;
    }
    s.density = true;
  }
  // --print. With a picture output the print's own search (A, g, b) runs on the print profile, with no chart profile,
  // and the conversion renders that profile at the search's A: the bundle's print ICC (the print part of negicc.h
  // bracket_print_profiles), built here and made relative to the paper's white. A density output writes a CLF per
  // material, each material's print searched for its CLF (density_print_searches). A white-light bundle takes the same
  // print on its decode, with no curve fit: the fit composes into
  // the chart profiles, which a print does not use.
  if (!o.prints.empty()) {
    // On a density output the knobs move each print's search, which needs the film's grey balance curve.
    if (s.density && o.knobs_given && !bundle.grey_balance.present) {
      log_error("--brightness, --tint and --warmth on a density output move each print's search, which needs the "
                "profile bundle's grey_balance_curves\n");
      return 1;
    }
    if (!s.is_bundle) {
      log_error("--print needs a profile bundle (--film_stock and --light_source, or -p a bundle): the print is "
                "computed for the bundle's film\n");
      return 1;
    }
    if (o.fit_curves != Options::kFitCurvesAuto || o.input_curves_given) {
      log_error("--fit_curves does not apply with --print: the print is made by its own search, without the curve "
                "fit\n");
      return 1;
    }
    if (!s.density) {
      const std::string& print = o.prints.front();
      BracketPrints prints;
      std::string why;
      if (!bracket_print_profiles(bundle, print, prints, why)) {
        log_error("--print %s: %s\n", print.c_str(), why.c_str());
        return 1;
      }
      for (size_t i = 0; i < bundle.targets.size(); ++i) {
        std::vector<uint8_t>& icc = prints.icc[i];
        cmsHPROFILE h = cmsOpenProfileFromMem(icc.data(), (cmsUInt32Number)icc.size());
        ParsedFilmProfile prof;
        const bool ok = h && parse_film_profile_pipeline(h, prof);
        if (h) cmsCloseProfile(h);
        if (!ok) {
          log_error("--print %s: the print ICC of %s cannot be read\n", print.c_str(), bundle.targets[i].name.c_str());
          return 1;
        }
        s.print_profs.push_back(std::move(prof));
        s.print_iccs.push_back(std::move(icc));
      }
      for (ParsedFilmProfile& p : s.print_profs) p.rebind_pointers();
      // The paper's white is the display's white: the print is media-relative (to_paper_white); the profile an output
      // embeds carries the same scaled table.
      for (ParsedFilmProfile& p : s.print_profs) to_paper_white(p, s.print_paper_xyz);
      {
        double k[3];
        const double* d50 = negicc::kPcsWhite;
        for (int c = 0; c < 3; ++c) k[c] = d50[c] / s.print_paper_xyz[c];
        // The table is now media-relative: the paper's XYZ goes into wtpt, as the ICC means a media-relative table (a
        // viewer on the relative intent shows the picture; on the absolute intent it gets the paper back). negicc
        // reads only the A2B0.
        for (std::vector<uint8_t>& icc : s.print_iccs) {
          scale_print_icc_table(icc, k);
          set_icc_wtpt(icc, s.print_paper_xyz);
        }
      }
      s.print_cont = prints.continuum;
      s.print_a = NAN;   // the print's search sets it (or a reused run's)
      {
        const PrintContinuum* pc = &s.print_cont;
        s.print_in.trc_at = [pc](double a, const double gains[3], std::vector<float> trc[3]) {
          pc->trc_at(a, gains, trc);
        };
        s.print_in.a_lo = pc->a_lo();
        s.print_in.a_hi = pc->a_hi();
        s.print_in.a_mid = pc->a_mid;
      }
      s.print_id = prints.id;
      s.print_name = prints.name;
      s.print_file = prints.file;
      s.print_file_sha256 = prints.file_sha256;
      s.print_from_bundle = prints.from_bundle;
      log_info("Print: %s (%s), the print ICC %s: with a picture output the print's own search runs on the print "
               "profile (no chart profile) and the conversion renders the print\n",
               prints.name.c_str(), prints.id.c_str(),
               prints.from_bundle ? "of the bundle with each bracket's curves" : "computed for the bundle");
    }
  }
  if (s.white_light) {
    if (row_given[0] || row_given[1] || row_given[2]) {
      log_error("-r, -g and -b cannot be used with the rec2020_linear profile bundle %s: its white-light "
                      "decode has no crosstalk to correct\n", bundle.key.c_str());
      return 1;
    }
    if (o.files.size() == 4) {
      log_error("The rec2020_linear profile bundle %s converts single-shot captures only, not pixel "
                      "shift\n", bundle.key.c_str());
      return 1;
    }
    if (o.input_mode == InputMode::kThreeShot) {
      log_error("The rec2020_linear profile bundle %s is for white light; three captures, one per "
                      "light, take a camera_raw_rgb (tri) bundle\n", bundle.key.c_str());
      return 1;
    }
  }
  // Three captures, one per light, have no crosstalk between the lights to correct: each channel comes from the
  // capture under its own light, so the correction is the identity unless -r, -g or -b give one.
  if (o.input_mode == InputMode::kThreeShot && s.is_bundle) {
    for (int r = 0; r < 3; ++r) {
      if (row_given[r]) continue;
      for (int c = 0; c < 3; ++c) {
        bundle.crosstalk_matrix[r * 3 + c] = r == c ? 1.0f : 0.0f;
        bundle.crosstalk_matrix_d[r * 3 + c] = r == c ? 1.0 : 0.0;
      }
    }
    bundle.has_crosstalk = true;
  }
  if (s.is_bundle) {
    for (int r = 0; r < 3; ++r) {
      if (row_given[r]) {
        for (int c = 0; c < 3; ++c) {
          bundle.crosstalk_matrix[r * 3 + c] = (*rows[r])[c];
          bundle.crosstalk_matrix_d[r * 3 + c] = (double)(*rows[r])[c];
        }
      } else if (bundle.has_crosstalk) {
        rows[r]->assign(bundle.crosstalk_matrix + r * 3, bundle.crosstalk_matrix + r * 3 + 3);
      }
    }
  }
  s.has_crosstalk = row_given[0] || row_given[1] || row_given[2] || (s.is_bundle && bundle.has_crosstalk);
  for (int r = 0; s.has_crosstalk && r < 3; ++r) {
    s.crosstalk_row_source[r] = row_given[r] ? "given"
                                : (s.is_bundle && o.input_mode != InputMode::kThreeShot && bundle.has_crosstalk)
                                    ? "bundle"
                                    : "identity";
  }
  // The correction is the inverse of the light's mixing (DESIGN.md 2.4), so it is invertible: rows that leave it
  // singular (all zero, or linearly dependent) would collapse the picture. Checked on the matrix as it applies. With
  // an ICC profile that is the rows here; with a bundle it is known only once the scan's camera has decided which
  // rows the bundle gives (decode).
  if (!s.is_bundle && s.has_crosstalk && (row_given[0] || row_given[1] || row_given[2])) {
    float x[9];
    for (int i = 0; i < 9; ++i) x[i] = (*rows[i / 3])[i % 3];
    if (!crosstalk_matrix_invertible(x)) {
      log_error("%s", kRowsNotInvertible);
      return 1;
    }
  }
  // An RGB TIFF or JPEG is colour-managed RGB, converted to linear Rec.2020: not the camera RGB a crosstalk
  // correction (a camera_raw_rgb bundle) needs.
  if (o.input_mode == InputMode::kRgbFile && !s.camera_rgb_input && s.has_crosstalk) {
    log_error("%s is an RGB TIFF or JPEG, converted to linear Rec.2020: give a rec2020_linear (d65) "
                    "profile bundle, not one with a crosstalk correction (a TIFF of linear camera RGB takes "
                    "--light_source tri)\n", o.files[0].c_str());
    return 1;
  }
  if (o.input_mode == InputMode::kLinearDng && s.is_bundle && !s.white_light) {
    log_error("A linear DNG is converted to linear Rec.2020 with its own colour data: give a "
                    "rec2020_linear (d65) profile bundle\n");
    return 1;
  }
  s.raw_decode = s.white_light ? RawDecode::kWhiteLight
                 : s.has_crosstalk ? RawDecode::kCameraRgb
                                   : RawDecode::kRec2020;
  // Pixel shift merges the four captures' CFA as camera RGB (no LibRaw decode): a profile or an output encoding it
  // goes through must read camera RGB; without either the merge is written as camera-linear. It takes no -q.
  if (o.files.size() == 4 && (s.has_profile || !o.colorspace.empty()) && s.raw_decode != RawDecode::kCameraRgb) {
    log_error("4-shot pixel shift merges the captures' camera RGB: it needs a TriLED (camera_raw_rgb) profile bundle, "
              "or -r, -g or -b with -p (a profile of the corrected camera RGB)\n");
    return 1;
  }
  if (o.files.size() == 4 && o.quality >= 0) {
    log_error("-q does not apply to 4-shot pixel shift: the four captures fill each pixel's colours, with no "
              "demosaicing\n");
    return 1;
  }

  // Fitted G/B input curves (the input curves part of negicc_core.h): white light only. A TriLED
  // bundle's curves are measured under the light the scan was made with, so fitting them per frame has no basis; the
  // white-light fit corrects for a lamp and camera the profiles were not made with. The output must apply the film
  // profile (-P): without it the TIFF is the corrected camera RGB with the bracket's own ICC profile, which does not
  // carry the curves.
  const bool fit_on = o.fit_curves == Options::kFitCurvesOn;
  // Where no fit can run, an explicit --fit_curves, off included, is refused rather than ignored (as on a density
  // output from a TriLED bundle, and with --print).
  if (o.fit_curves == Options::kFitCurvesOff && (!s.is_bundle || !s.white_light || s.has_crosstalk)) {
    log_error("--fit_curves off does not apply: the curve fit is a white-light bundle's (d65, rec2020_linear), and a "
              "TriLED bundle or an ICC profile converts through its measured curves, which are not fitted\n");
    return 1;
  }
  if (fit_on || o.input_curves_given) {
    const char* opt = fit_on ? "--fit_curves on" : "--fit_curves with recorded curves";
    if (!s.is_bundle || !s.white_light || s.has_crosstalk) {
      log_error("%s needs a white-light (d65, rec2020_linear) profile bundle: a TriLED bundle converts through its "
                "measured curves, which are not fitted\n", opt);
      return 1;
    }
    if (o.colorspace.empty()) {
      log_error("%s needs -P (e.g. -P srgb): without it the output is the corrected camera RGB with the bracket's ICC "
                "profile, which does not carry the curves\n", opt);
      return 1;
    }
  }
  // The fit scores the grid in CIELAB through linear sRGB (negicc_core.h, to_display), which is what -P srgb and
  // srgb-g10 write; a custom -P goes through its ICC profile with LittleCMS, which the fit does not model, while the
  // sidecar recorded the fit as made for it. So fitting takes -P srgb or srgb-g10 (srgb-linear); replaying recorded
  // curves takes any -P, since it renders the combined profile and fits nothing.
  // A density output on white light fits as -P srgb does: its E, g and b are the file's suggested balance, not the
  // pixels' (with --print no fit runs: fit_curves_active).
  const bool fit_encoding_ok = o.colorspace == "srgb" || o.colorspace == "srgb-g10" || o.colorspace == "srgb-linear" ||
                               (s.density && s.white_light);
  // A custom -P profile is checked here, before anything is decoded or searched (output_profile_ok).
  if (!o.colorspace.empty() && !o.density && o.colorspace != "srgb" && o.colorspace != "srgb-g10" &&
      o.colorspace != "srgb-linear" && !output_profile_ok(o.colorspace)) {
    return 1;
  }
  // The tone stage is one L* curve between the display value and the sRGB encoding (negicc_core.h apply_tone), so
  // it takes -P srgb; it runs on white light and TriLED alike, with or without the curve fit.
  // A print (--print on a profile bundle) has its tone from the print material's own curve: no tone stage.
  const bool tone_on = o.tone_stage == Options::kToneStageOn;
  const bool tone_wanted = o.tone_stage != Options::kToneStageOff && !o.tone_replay_given && o.colorspace == "srgb" &&
                           s.print_id.empty();
  if ((tone_on || o.tone_replay_given) && !s.print_id.empty()) {
    log_error("--tone_stage does not apply with --print: the print material's curve gives the print its tone\n");
    return 1;
  }

  // The parameter search. On a bundle it is negicc-station's conversion parameter search (the parameter search part of
  // negicc.h), which picks the bracket, the exposure and the gains.
  //
  // A bundle, on either light: whatever --target, -E, --gain_g and --gain_b give is held and the same search solves the
  // rest (pinned_search), followed by the curve fit (white light) and the tone stage as after an unpinned search,
  // unless turned off. With all four given there is nothing to search: the search then runs only where the curve fit
  // or the tone stage runs (they need the search's intent field and frame), and --fit_curves off with --tone_stage
  // off, another -P, or recorded curves or a recorded tone curve (a sidecar's cli_equivalent) convert with the given
  // values alone.
  //
  // A single ICC profile: the single-bracket solver solves the gains, and the exposure unless -E gives it, unless
  // --gain_g or --gain_b is given.
  {
    const bool gains_given = o.gain_g_given || o.gain_b_given;
    const bool any_pin = s.manual_target_idx >= 0 || o.exposure_given || gains_given;
    const bool all_pinned = s.manual_target_idx >= 0 && o.exposure_given && o.gain_g_given && o.gain_b_given;
    const bool replay = o.input_curves_given || o.tone_replay_given;
    const bool fit_wanted = o.fit_curves != Options::kFitCurvesOff && fit_encoding_ok;
    const bool fit_runs = fit_wanted && s.white_light && !s.has_crosstalk;   // the curve fit is white light's
    s.pinned_search = s.is_bundle && any_pin && !replay && (!all_pinned || fit_runs || tone_wanted);
    s.use_dino = s.has_profile && (!gains_given || s.pinned_search);
    s.bundle_search = s.use_dino && s.is_bundle &&
                      (s.pinned_search || (s.manual_target_idx < 0 && !s.exposure_given));
  }
  if (!o.probe_intent.empty()) {
    // The probe is written by the bundle search: without it there would be no file and nothing said.
    if (!s.bundle_search) {
      log_error("--probe_intent needs the bundle search: a profile bundle, no recorded curves or tone curve, and not "
                "all of --target, -E and the gains given unless the curve fit or the tone stage runs\n");
      return 1;
    }
    for (const std::array<float, 4>& p : o.probe_params) {
      if (p[0] < 0.0f || p[0] >= (float)s.bundle.targets.size()) {
        log_error("--probe_params: target %d is not a bracket of this bundle (0 to %zu)\n", (int)p[0],
                  s.bundle.targets.size() - 1);
        return 1;
      }
    }
  }
  if ((!o.dino_adapter.empty() || !o.neutral_head_file.empty() || !o.tone_head_file.empty()) && !s.use_dino) {
    log_error("--dino requires the parameter search: a profile bundle, unless --target, -E and both gains are given "
              "with neither the curve fit nor the tone stage running, or recorded values; or an ICC profile without "
              "--gain_g or --gain_b\n");
    return 1;
  }
  if (fit_on && !fit_encoding_ok) {
    log_error("--fit_curves on needs -P srgb or -P srgb-g10: the fit scores the frame through linear sRGB, not "
              "through a custom output profile\n");
    return 1;
  }
  if (fit_on && !s.bundle_search) {
    log_error("--fit_curves on fits after the bundle search, which did not run for these arguments\n");
    return 1;
  }
  if ((tone_on || o.tone_replay_given) && o.colorspace != "srgb") {
    log_error("--tone_stage %s needs -P srgb: the stage is a lightness curve applied before the sRGB encoding\n",
              tone_on ? "on" : "curve:");
    return 1;
  }
  if (tone_on && !(s.is_bundle && s.bundle_search)) {
    log_error("--tone_stage on runs after the bundle search, which did not run for these arguments\n");
    return 1;
  }
  // --fit_curves auto or on: the curve fit wherever it applies (on has checked above that it does), nothing
  // elsewhere; off: none. --tone_stage likewise, after every bundle search with -P srgb.
  s.fit_curves_active = o.fit_curves != Options::kFitCurvesOff && s.is_bundle && s.white_light && !s.has_crosstalk &&
                        fit_encoding_ok && s.bundle_search && o.prints.empty();   // a print takes no curve fit
  s.tone_active = tone_wanted && s.is_bundle && s.bundle_search;
  if (o.input_curves_given) {
    // Recorded curves replay a recorded result (a sidecar's cli_equivalent): its bracket and its E, g and b on the
    // combined profile. Without all four values a search would run on the combined profile, which the curves were not
    // fitted with, and give other values.
    if (s.manual_target_idx < 0 || !o.exposure_given || !o.gain_g_given || !o.gain_b_given) {
      log_error("--fit_curves with recorded curves needs --target, -E, --gain_g and --gain_b: the curves belong to "
                "one bracket's profile at the recorded E, g and b (the sidecar's cli_equivalent gives all of them)\n");
      return 1;
    }
    // The shape the fit holds every curve to (recorded_curve_off_shape).
    const int off = recorded_curve_off_shape(o.input_curves, bundle.targets[s.manual_target_idx].film_prof.data);
    if (off >= 0) {
      log_error("--fit_curves: the recorded %s curve is held above ref (u_lo above 0), is not monotonic, or departs "
                "more than %g stops from the bracket's input TRC, over its input table\n", off == 0 ? "G" : "B",
                negicc::CurveFitOptions().max_dev_stops);
      return 1;
    }
    // The --target bracket's profile becomes the combined profile before anything renders through it (its un-curved
    // tables kept for the knobs).
    s.curves_base_idx = s.manual_target_idx;
    s.curves_base_prof = bundle.targets[s.manual_target_idx].film_prof;
    s.curves_base_prof.rebind_pointers();
    apply_input_curves(bundle.targets[s.manual_target_idx].film_prof, o.input_curves);
    s.input_curves = o.input_curves;
    s.input_curves_source = "cli";
  }

  // A recorded tone curve (a sidecar's cli_equivalent) replays a recorded result like the recorded curves: on the
  // --target bracket at the given E, g and b, with nothing searched or predicted.
  if (o.input_curves_given || o.tone_replay_given) s.replay_source = "cli";
  if (o.tone_replay_given) {
    if (!s.is_bundle || s.manual_target_idx < 0 || !o.exposure_given || !o.gain_g_given || !o.gain_b_given) {
      log_error("--tone_stage curve:... replays a recorded result: it needs a profile bundle, --target, -E, --gain_g "
                "and --gain_b (the sidecar's cli_equivalent gives all of them)\n");
      return 1;
    }
    const double* q = o.tone_replay;
    s.tone_curve = {q[0], q[1], q[2], q[3]};
    if (!tone_curve_ok(s.tone_curve)) {
      log_error("--tone_stage curve:%g,%g,%g,%g is not a curve the tone stage makes (black %g to %g, white %g to %g, "
                "gamma %g to %g, contrast %g to %g)\n", q[0], q[1], q[2], q[3], kToneLo[0], kToneHi[0], kToneLo[1],
                kToneHi[1], kToneLo[2], kToneHi[2], kToneLo[3], kToneHi[3]);
      return 1;
    }
    s.has_tone = true;
  }
  // On a bundle the search is always the bundle search: the single-bracket solver is an ICC profile's alone. With the
  // recorded curves' and tone curve's refusals above, no command line reaches the opposite.
  if (s.is_bundle && s.use_dino && !s.bundle_search) {
    log_error("Internal error: a bundle's search is not the bundle search\n");
    return 1;
  }

  // --brightness, --tint and --warmth on a previous run's output (<output>.json): its Auto or DINOv3 result is the
  // base the knobs move, so neither the backbone nor the search runs again; its fitted curves are replayed on its
  // bracket.
  // Not with --probe_intent, which needs the search to run.
  if (o.knobs_given && s.use_dino && o.probe_intent.empty() && try_load_cached_sidecar(o, s)) {
    log_info("Reusing cached metadata from %s (base E %.4f g %.4f b %.4f%s%s%s)\n", (o.output + ".json").c_str(),
             s.cached_sidecar.base_e, s.cached_sidecar.base_g, s.cached_sidecar.base_b,
             s.is_bundle ? ", target " : "", s.is_bundle ? s.cached_sidecar.target_name.c_str() : "",
             s.cached_sidecar.has_curves ? ", fitted curves replayed" : "");
    if (s.cached_sidecar.has_curves && s.input_curves_source.empty()) {
      s.curves_base_idx = s.cached_sidecar.target_idx;
      s.curves_base_prof = bundle.targets[s.cached_sidecar.target_idx].film_prof;
      s.curves_base_prof.rebind_pointers();
      apply_input_curves(bundle.targets[s.cached_sidecar.target_idx].film_prof, s.cached_sidecar.curves);
      s.input_curves = s.cached_sidecar.curves;
      s.input_curves_source = s.cached_sidecar.curves_source;
    }
    s.fit_curves_active = false;  // the curves (or none) come from the previous run
    s.tone_active = false;        // and so does the tone curve (or none)
    s.replay_source = "knobs";
    if (s.cached_sidecar.has_tone) {
      s.has_tone = true;
      s.tone_curve = s.cached_sidecar.tone_curve;
    }
  } else if (s.use_dino) {
    const EmbeddedFile* trt = find_embedded_backbone(true);
    const EmbeddedFile* onnx = find_embedded_backbone(false);
    const EmbeddedFile* backbone = trt ? trt : onnx;
    if (!backbone) {
      // A bundle holds given gains in its search (pinned_search), so they alone do not turn it off. A print and a
      // density output are made by the search and take no given values: they need the backbone.
      log_error("This neg_process was built without the DINOv3 backbone of the parameter search (make "
                "dinov3_model, or make dinov3_engine for USE_CUDA=1, then rebuild)%s\n",
                !s.print_id.empty() || s.density
                    ? ": a print and a density output are made by the search and need it"
                : s.is_bundle && s.white_light
                    ? "; give --target, -E, --gain_g and --gain_b with --fit_curves off and --tone_stage off to "
                      "convert without it"
                : s.is_bundle
                    ? "; give --target, -E, --gain_g and --gain_b with --tone_stage off to convert without it"
                    : "; give --gain_g or --gain_b to convert without it");
      return 1;
    }
    s.dino_path = std::string("[built-in] ") + backbone->name;
    log_info("Loading DINOv3 backbone %s (backend: %s)...\n", s.dino_path.c_str(), o.dino_backend.c_str());
    try {
      s.engine.load_memory(trt ? trt->data : nullptr, trt ? trt->size : 0, onnx ? onnx->data : nullptr,
                           onnx ? onnx->size : 0, o.dino_backend);
      // The file that runs: the .onnx when the engine was not loaded.
      if (trt && std::strcmp(s.engine.backend_used(), "gpu") != 0) {
        s.dino_path = std::string("[built-in] ") + onnx->name;
      }
      // A model's file named by --dino, read whole (an error names the head).
      // A model's file named by --dino, read whole (an error names the head): a regular file read to its end.
      auto read_file = [](const std::string& path, const char* head) {
        if (!is_regular_file(path)) throw std::runtime_error(std::string("--dino ") + head + ": " + path + " is not a file");
        std::ifstream in(path, std::ios::binary);
        if (!in) throw std::runtime_error(std::string("--dino ") + head + ": cannot read " + path);
        std::vector<char> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        if (in.bad()) throw std::runtime_error(std::string("--dino ") + head + ": cannot read all of " + path);
        return bytes;
      };
      if (!o.dino_adapter.empty()) {
        // The record names the file that ran: adapter.engine behind a TensorRT backbone, adapter.onnx otherwise.
        s.engine.load_adapter_file(o.dino_adapter, 0);  // 0: the program's thread count, as the backbone
        s.head_path[0] = s.engine.adapter_path();
        s.head_fp[0].ok = file_fingerprint(s.head_path[0], s.head_fp[0].size, s.head_fp[0].crc);
      } else {
        std::string adapter_dir;
        const std::string profile_name = !o.film_stock.empty() ? o.film_stock
                                         : s.is_bundle ? bundle.key : s.film_prof_arg;
        bool fell_back = false;
        const EmbeddedFile* a = find_embedded_adapter(profile_name, adapter_dir, &fell_back);
        if (!a) {
          log_error("No intent adapter for profile '%s'\n", profile_name.c_str());
          return 1;
        }
        if (fell_back) {
          log_warn("no intent adapter matches profile '%s'; using %s (--dino gives another)\n",
                   profile_name.c_str(), adapter_dir.c_str());
        }
        // USE_CUDA=1 builds carry the adapter's TensorRT engine beside it (make dinov3_engine).
        const EmbeddedFile* ae = find_embedded_file(adapter_dir + "/adapter.engine");
        // 0: the program's thread count, as the backbone.
        s.engine.set_adapter(a->data, a->size, adapter_dir, 0, ae ? ae->data : nullptr, ae ? ae->size : 0);
        // The record names what ran: the engine on the GPU, the .onnx on the CPU.
        const EmbeddedFile* ran = s.engine.adapter_on_device() ? ae : a;
        s.head_path[0] = std::string("[built-in] ") + ran->name;
        s.head_fp[0] = memory_fingerprint(ran->data, ran->size);
      }
      // The neutral-patch head on the backbone's tokens, for the white-light curve fit's scene-neutral anchors
      // (negicc_core.h, JointCurveModel::set_scene_neutral): only where the fit runs.
      if (s.fit_curves_active) {
        std::vector<char> file;
        const void* data = nullptr;
        size_t size = 0;
        std::string name = "[built-in] models/neutral_head/neutral_head.bin";
        if (o.neutral_head_file.empty()) {
          const EmbeddedFile* f = find_embedded_file("models/neutral_head/neutral_head.bin");
          if (f) {
            data = f->data;
            size = f->size;
          }
        } else {
          file = read_file(o.neutral_head_file, "neutral");
          data = file.data();
          size = file.size();
          name = o.neutral_head_file;
        }
        if (data && s.engine.needs_adapter()) {
          try {
            s.engine.set_neutral_head(data, size);
          } catch (const std::exception& e) {  // not a neutral head file: say which file
            if (o.neutral_head_file.empty()) throw;
            throw std::runtime_error("--dino neutral: " + o.neutral_head_file + ": " + e.what());
          }
          s.neutral_head = name;
          s.head_path[1] = name;
          s.head_fp[1] = memory_fingerprint(data, size);
          log_info("Neutral head %s\n", name.c_str());
        }
      }
      // The tone heads read the pooled features and the tokens' spread of one inference (only where the tone stage
      // runs).
      if (s.tone_active && s.engine.needs_adapter()) {
        std::string err;
        if (o.tone_head_file.empty()) {
          const EmbeddedFile* f = find_embedded_file("models/tone_head/tone_head.bin");
          if (!f || !s.tone_head.load(f->data, f->size, err)) {
            throw std::runtime_error("the built-in tone heads (models/tone_head/tone_head.bin) " +
                                     (f ? err : std::string("are missing")));
          }
          s.head_path[2] = "[built-in] models/tone_head/tone_head.bin";
          s.head_fp[2] = memory_fingerprint(f->data, f->size);
        } else {
          const std::vector<char> file = read_file(o.tone_head_file, "tone");
          if (!s.tone_head.load(file.data(), file.size(), err))
            throw std::runtime_error("--dino tone: " + o.tone_head_file + ": " + err);
          s.head_path[2] = o.tone_head_file;
          s.head_fp[2] = memory_fingerprint(file.data(), file.size());
        }
        s.engine.set_token_spread(true);
        log_info("Tone heads %s\n", s.head_path[2].c_str());
      }
    } catch (const std::exception& e) {
      log_error("%s\n", e.what());
      return 1;
    }
    log_info("DINOv3 engine loaded [%s] adapter %s (memory: %.1f MB)\n", s.engine.backend_name(),
           s.engine.adapter_name().c_str(), (double)s.engine.memory_bytes() / (1024.0 * 1024.0));
  }
  // --check_renderer checks the bundle search's passes (the scene's or the print's, with the curve fit and the tone
  // plan after it): refused before anything is written where none runs.
  if (o.check_renderer && (!s.bundle_search || !s.replay_source.empty())) {
    log_error("--check_renderer needs the bundle search to run: not with given values, recorded curves or a recorded "
              "tone curve, or a single ICC profile\n");
    return 1;
  }
  // The search's renderer, made only where a search runs (search_renderer): with --check_renderer the comparison where
  // a device runs this build's kernels (else the pass-through renderer alone), else the GPU's.
  if (s.bundle_search && s.replay_source.empty()) {
    if (o.check_renderer) {
      if (negicc::gpu_device_available()) s.renderer = std::make_unique<CompareRenderer>();
    } else if (search_runs_on_gpu(o)) {
      s.renderer = std::make_unique<GpuRenderer>();
    }
  }
  return 0;
}

int finish_search_passes(const Options& o, Setup& s) {
  if (auto* g = dynamic_cast<GpuRenderer*>(s.renderer.get())) {
    if (g->binds + g->renders + g->clips > 0) {
      log_info("GPU renderer: %ld binds, %ld renders and %ld clip passes on the device\n", g->binds, g->renders,
               g->clips);
    }
    g->release_frame();
  }
  if (auto* cmp = dynamic_cast<CompareRenderer*>(s.renderer.get())) {
    log_info("Renderer comparison, GPU against CPU: %s\n", cmp->summary().c_str());
    cmp->gpu.release_frame();
    if (!cmp->within_tolerance()) {
      log_error("Renderer comparison: a GPU pass is outside the tolerance (a render's mean change in L* or a zone "
                "mean %g, a share or a histogram bin %g %%, a median %g L*), a value is not finite, or no pass ran; "
                "nothing is written\n", CompareRenderer::kCompareMeanDL, CompareRenderer::kCompareShare,
                CompareRenderer::kCompareMedianL);
      return 1;
    }
  }
  if (o.check_renderer) {
    const PassAudit& pa = pass_audit();
    log_info("Renderer check: %ld binds, %ld previews and %ld clip passes through the renderer; %ld passes of the "
             "search outside it\n", pa.binds, pa.renders, pa.clips, pa.outside);
    if (pa.outside > 0) {
      log_error("Renderer check: %ld passes of the search ran outside the renderer\n", pa.outside);
      return 1;
    }
    if (pa.binds + pa.renders + pa.clips == 0) {
      log_error("Renderer check: no pass of the search ran, so nothing was checked\n");
      return 1;
    }
    if (!dynamic_cast<CompareRenderer*>(s.renderer.get()))
      log_info("Renderer check: no CUDA device that runs this build's GPU passes, so none was compared with the GPU\n");
  }
  return 0;
}

// --target, -E, --gain_g and --gain_b on a pinned search (Setup::pinned_search): held by the search and the curve
// fit, which solve the rest.
static void set_search_pins(const Options& o, const Setup& s, ParamSearchOptions& opts) {
  if (!s.pinned_search) return;
  opts.pin_target = s.manual_target_idx;
  if (o.exposure_given) opts.pin_mask |= PIN_E;
  if (o.gain_g_given) opts.pin_mask |= PIN_G;
  if (o.gain_b_given) opts.pin_mask |= PIN_B;
  opts.pin_e = o.exposure_comp;
  opts.pin_g = o.gain_g;
  opts.pin_b = o.gain_b;
}


// What the warnings about an estimated or clipped film base offer on TriLED: a capture of this roll's unexposed film
// (--film_base), which parse_options takes with a single CFA RAW or a pixel shift capture alone (prepare refuses it on
// white light).
static const char* triled_base_remedy(const Options& o) {
  return o.input_mode == InputMode::kRaw ? "give --film_base <capture of this roll's unexposed film>"
                                         : "a capture of this roll's unexposed film (--film_base) needs the frame as "
                                           "a single CFA RAW or a pixel shift capture";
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
// through. The scan's own base is then not read. A base read from the scan is not taken from the sidecar: reading it
// again gives it bit for bit, while the sidecar's ten digits would not. A sidecar that cannot be read is left alone.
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
      if (!files[i].is_string() || !paths_match(files[i].get<std::string>(), o.files[i])) {
        why = "it converted other files";
      } else if (!st.is_object() || !st.contains("size") || !st["size"].is_number_unsigned() ||
                 !st.contains("crc32") || !st["crc32"].is_number_unsigned() || !fp.ok ||
                 st["size"].get<uintmax_t>() != fp.size || st["crc32"].get<uint32_t>() != fp.crc) {
        why = o.files[i] + " is not the file it converted";
      }
    }
  }
  // The base is in the film base space of the run that read it: through its flat field and crosstalk correction.
  const auto cap = fb.contains("capture") && fb["capture"].is_object() ? fb["capture"] : nlohmann::ordered_json();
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
  if (!why.empty()) {
    log_info("Not taking the film base of %s: %s; reading it from the scan\n", sidecar_path.c_str(), why.c_str());
    return;
  }
  scan.has_given_base = true;
  scan.given_base = negicc::FilmBaseDetection{};
  scan.given_base.found = true;
  scan.given_base.source = "sidecar";
  for (int c = 0; c < 3; ++c) scan.given_base.rgb[c] = rgb[c].get<double>();
  const auto dec = fb.contains("decode_rgb") ? fb["decode_rgb"] : nlohmann::ordered_json();
  if (dec.is_array() && dec.size() == 3 && dec[0].is_number() && dec[1].is_number() && dec[2].is_number()) {
    for (int c = 0; c < 3; ++c) scan.given_base.decode_rgb[c] = dec[c].get<double>();
  }
  scan.base_capture_json = cap.dump();
  log_info("Film base (a previous run's capture, from %s; --film_base scan reads the scan's own): R=%.1f G=%.1f "
           "B=%.1f\n", sidecar_path.c_str(), scan.given_base.rgb[0], scan.given_base.rgb[1], scan.given_base.rgb[2]);
}

static void load_sidecar_film_base(const Options& o, Setup& s, Scan& scan) {
  const std::string sidecar_path = o.output + ".json";
  if (!is_regular_file(sidecar_path)) return;
  std::ifstream ifs(sidecar_path);
  if (!ifs.is_open()) return;
  const nlohmann::ordered_json j = nlohmann::ordered_json::parse(ifs, nullptr, false);
  try {
    load_sidecar_film_base_checked(o, s, scan, sidecar_path, j);
  } catch (const std::exception& e) {  // a field of the wrong type: the sidecar gives no base
    scan.has_given_base = false;
    scan.base_capture_json.clear();
    log_info("Not taking the film base of %s: it cannot be read (%s); reading it from the scan\n",
             sidecar_path.c_str(), e.what());
  }
}

// ---- The search's shadow alternative: its own stages after the search, and the choice in solve -------------------

// The state the stages after the search leave for one candidate (ShadowCandidate), and putting it back.
static void capture_candidate(const Setup& s, const Scan& scan, ShadowCandidate& k) {
  k.auto_res = scan.auto_res;
  k.auto_res.shadow = ShadowAlternative{};
  k.has_curve_params = scan.has_curve_params;
  k.curve_params = scan.curve_params;
  k.has_rolloff = scan.has_rolloff;
  k.rolloff_x_hi = scan.rolloff_x_hi;
  k.rolloff_q995 = scan.rolloff_q995;
  k.curve_fit = s.curve_fit;
  k.tone_stage = s.tone_stage;
  k.tone_stage_ran = s.tone_stage_ran;
  k.tone_plan = s.tone_plan;
  k.has_tone = s.has_tone;
  k.tone_curve = s.tone_curve;
  k.input_curves = s.input_curves;
  k.input_curves_source = s.input_curves_source;
  k.curves_base_idx = s.curves_base_idx;
  k.curves_base_prof = s.curves_base_prof;
  k.curves_base_prof.rebind_pointers();
  k.has_knob_res = scan.has_knob_res;
  std::copy(scan.knob_base, scan.knob_base + 3, k.knob_base);
  k.knob_res = scan.knob_res;
  k.has_knob_curves = scan.has_knob_curves;
  k.knob_curves = scan.knob_curves;
  k.knob_base_a = scan.knob_base_a;
  k.has_plain = scan.has_plain;
  k.plain_x_hi = scan.plain_x_hi;
  k.plain_q995 = scan.plain_q995;
  k.has_plain_prof = scan.has_plain_prof;
  k.plain_prof = scan.plain_prof;
  k.plain_prof.rebind_pointers();
  k.prof_idx = scan.auto_res.target_idx;
  k.prof = s.bundle.targets[k.prof_idx].film_prof;
  k.prof.rebind_pointers();
}
static void restore_candidate(Setup& s, Scan& scan, const ShadowCandidate& k) {
  scan.auto_res = k.auto_res;
  scan.has_curve_params = k.has_curve_params;
  scan.curve_params = k.curve_params;
  scan.has_rolloff = k.has_rolloff;
  scan.rolloff_x_hi = k.rolloff_x_hi;
  scan.rolloff_q995 = k.rolloff_q995;
  s.curve_fit = k.curve_fit;
  s.tone_stage = k.tone_stage;
  s.tone_stage_ran = k.tone_stage_ran;
  s.tone_plan = k.tone_plan;
  s.has_tone = k.has_tone;
  s.tone_curve = k.tone_curve;
  s.input_curves = k.input_curves;
  s.input_curves_source = k.input_curves_source;
  s.curves_base_idx = k.curves_base_idx;
  s.curves_base_prof = k.curves_base_prof;
  s.curves_base_prof.rebind_pointers();
  scan.has_knob_res = k.has_knob_res;
  std::copy(k.knob_base, k.knob_base + 3, scan.knob_base);
  scan.knob_res = k.knob_res;
  scan.has_knob_curves = k.has_knob_curves;
  scan.knob_curves = k.knob_curves;
  scan.knob_base_a = k.knob_base_a;
  scan.has_plain = k.has_plain;
  scan.plain_x_hi = k.plain_x_hi;
  scan.plain_q995 = k.plain_q995;
  scan.has_plain_prof = k.has_plain_prof;
  scan.plain_prof = k.plain_prof;
  scan.plain_prof.rebind_pointers();
  s.bundle.targets[k.prof_idx].film_prof = k.prof;
  s.bundle.targets[k.prof_idx].film_prof.rebind_pointers();
}
// Switches the pipeline's state from candidate from to candidate to: from's bracket back to its profile before the
// stages (the curve fit composes its curves into the bracket's tables), then to's state.
static void switch_candidate(Setup& s, Scan& scan, const ShadowCandidate& from, const ShadowCandidate& to) {
  s.bundle.targets[from.prof_idx].film_prof = from.prof0;
  s.bundle.targets[from.prof_idx].film_prof.rebind_pointers();
  restore_candidate(s, scan, to);
}

int decode(const Options& o, Setup& s, Scan& scan) {
  ProfileBundle& bundle = s.bundle;
  std::copy(o.roi, o.roi + 4, scan.roi);
  scan.has_roi = o.has_roi;
  scan.rot_cw = o.rot_cw;
  scan.hflip = o.hflip;
  scan.vflip = o.vflip;

  // The camera, from the first input's metadata (an RGB TIFF or JPEG states none that LibRaw reads), and its inset
  // crop. A camera_raw_rgb bundle's crosstalk correction holds for the camera models the bundle lists: a scan that
  // states a model the list does not hold converts with the correction off (the identity), here before anything reads
  // through it (the film base capture, the film base, the search, the conversion), except the rows -r, -g and -b give.
  // A scan that states no model, or a bundle without the list (from before it), is not compared: the bundle's
  // correction applies. Three captures, one per light, take the identity already.
  if (o.input_mode != InputMode::kRgbFile) {
    LibRaw probe;
    if (open_raw_file(&probe, o.files[0]) == LIBRAW_SUCCESS) {
      scan.camera_make = probe.imgdata.idata.make;
      scan.camera_model = probe.imgdata.idata.model;
      scan.has_inset = inset_crop(probe, scan.inset);
    }
  }
  if (s.is_bundle && !s.white_light && !scan.camera_model.empty() && bundle.has_camera_models) {
    scan.camera_compared = true;
    scan.camera_listed = std::find(bundle.camera_models.begin(), bundle.camera_models.end(), scan.camera_model) !=
                         bundle.camera_models.end();
    if (!scan.camera_listed && bundle.has_crosstalk && o.input_mode != InputMode::kThreeShot) {
      s.crosstalk_off = "the RAW's camera " + scan.camera_model + " is not one the bundle lists";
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
      log_warn("the crosstalk correction of the profile bundle %s is off: %s%s; -r, -g and -b give rows measured on "
               "this camera\n", bundle.key.c_str(), s.crosstalk_off.c_str(),
               o.row_given[0] || o.row_given[1] || o.row_given[2] ? " (the rows given are applied)" : "");
    }
  }
  // The matrix as it applies, now that the camera check has decided the rows the bundle gives: with rows given it is
  // tested as a bundle's own matrix is when it loads, before anything reads through it.
  if (s.is_bundle && s.has_crosstalk && (o.row_given[0] || o.row_given[1] || o.row_given[2]) &&
      !crosstalk_matrix_invertible(bundle.crosstalk_matrix)) {
    log_error("%s", kRowsNotInvertible);
    return 1;
  }
  // Rows given on a camera_raw_rgb bundle without a matrix of its own are its correction from here on, as a bundle's
  // matrix is: the film base capture, the film base found in the frame, what the base was read with and the search
  // read through them, as the conversion does. (Set after the camera check, which turns off only a bundle's own.)
  if (s.is_bundle && s.has_crosstalk) bundle.has_crosstalk = true;

  scan.exposure_file = o.files[0];
  scan.has_exif_exp = read_exif_exposure_d(o.files[0], scan.exif_shutter_d, scan.exif_iso_d);

  // The film base given in place of the scan's own (Scan::has_given_base): --film_base's capture, read here, before
  // the scan, so a capture that cannot be used fails first; or, with --film_base auto, a previous run's.
  if (!o.film_base_file.empty()) {
    double scan_shutter_s = scan.exif_shutter_d, scan_iso = scan.exif_iso_d;
    if (!scan.has_exif_exp || !(scan_shutter_s > 0.0) || !(scan_iso > 0.0)) {
      LibRaw probe;
      if (open_raw_file(&probe, o.files[0]) == LIBRAW_SUCCESS) scan.scan_exposure(probe, scan_shutter_s, scan_iso);
    }
    if (!(scan_shutter_s > 0.0) || !(scan_iso > 0.0)) {
      log_error("%s records no shutter speed or ISO, which --film_base needs to scale the capture to the scan's "
                "exposure\n", o.files[0].c_str());
      return 1;
    }
    const double* xt = s.bundle.has_crosstalk ? s.bundle.crosstalk_matrix_d : nullptr;
    std::string err;
    log_info("Loading film base capture %s\n", o.film_base_file.c_str());
    const double* expected = s.bundle.has_film_base ? s.bundle.film_base_avg_d : nullptr;
    if (!read_film_base_capture(o.film_base_file, o.film_base_roi_given ? o.film_base_roi : nullptr, s.flat_field, xt,
                                expected, scan_shutter_s, scan_iso, scan.base_capture, err)) {
      log_error("--film_base: %s\n", err.c_str());
      return 1;
    }
    const FilmBaseCapture& cap = scan.base_capture;
    scan.has_base_capture = true;
    scan.has_given_base = true;
    scan.given_base = negicc::FilmBaseDetection{};
    scan.given_base.found = true;
    scan.given_base.source = "capture";
    for (int c = 0; c < 3; ++c) {
      scan.given_base.rgb[c] = cap.rgb[c];
      scan.given_base.decode_rgb[c] = cap.decode_rgb[c];
    }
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
    cj["decode_rgb"] = {cap.decode_rgb[0], cap.decode_rgb[1], cap.decode_rgb[2]};
    cj["shutter_s"] = cap.shutter_s;
    cj["iso"] = cap.iso;
    cj["exposure_scale"] = cap.exposure_scale;
    {
      uintmax_t size = 0;
      uint32_t crc = 0;
      cj["file"] = file_fingerprint(o.film_base_file, size, crc)
                       ? nlohmann::ordered_json({{"size", size}, {"crc32", crc}})
                       : nlohmann::ordered_json(nullptr);
    }
    cj["read_with"] = film_base_read_with(o, s);
    // The path need not be UTF-8: written as the sidecar writes it (utf8_replaced).
    scan.base_capture_json = cj.dump(-1, ' ', false, nlohmann::ordered_json::error_handler_t::replace);
    // A base far from the bundle's own, at the scan's exposure, is probably not a capture of this film's base.
    if (s.bundle.has_film_base) {
      const double base_t =
          s.bundle.film_base_shutter.empty() ? 0.125 : shutter_to_seconds_d(s.bundle.film_base_shutter);
      const double ratio = (scan_shutter_s * scan_iso) / (base_t * (double)s.bundle.film_base_iso);
      double worst = 0.0;
      for (int c = 0; c < 3; ++c) {
        const double want = s.bundle.film_base_avg_d[c] * ratio;
        if (want > 0.0) worst = std::max(worst, std::fabs(std::log2(cap.rgb[c] / want)));
      }
      if (worst > 2.0) {
        log_warn("the film base read from %s is %.1f stops from the profile bundle's own at this exposure: check that "
                 "it is a capture of this film's unexposed base under the same light\n",
                 o.film_base_file.c_str(), worst);
      }
    }
    log_info("Film base (capture, %s, region %d,%d,%d,%d%s): R=%.1f G=%.1f B=%.1f (exposure scale %.4f)\n",
             cap.roi_source.c_str(), cap.roi[0], cap.roi[1], cap.roi[2], cap.roi[3],
             cap.tiles_total ? (", " + std::to_string(cap.tiles_kept) + " of " + std::to_string(cap.tiles_total) +
                                " tiles").c_str()
                             : "",
             cap.rgb[0], cap.rgb[1], cap.rgb[2], cap.exposure_scale);
  } else if (s.is_bundle && !s.white_light && !o.film_base_scan) {
    load_sidecar_film_base(o, s, scan);
  }

  // The bracket of given values (the search's is its own): on a bundle without the search, --target, with -E and
  // both gains (prepare).
  auto given_target_idx = [&]() { return s.is_bundle ? s.manual_target_idx : -1; };
  // A frame that is the whole image (--roi auto that fell back, or a given --roi that is the whole image, as --roi
  // auto's fallback records it, so that its replay fits the same): the grid may hold rebate, bare light or holder,
  // which the curve fit and its re-anchoring leave out (ParamSearchOptions::fallback_crop).
  auto set_fit_frame = [&](ParamSearchOptions& p) {
    p.fallback_crop = o.roi_auto ? scan.frame_det.conf < kLowFrameConfidence : scan.has_roi && scan.frame_is_whole;
    p.film_base_is_rebate = scan.film_base.is_rebate();
  };
  // The bracket's final E, g, b: Auto's (or the curve fit's) or the given values, moved by --brightness, --tint and
  // --warmth when given (grey-point knobs, solved on the bracket's profile, combined when curves apply); then the
  // highlight roll-off measured at them.
  auto solve_knobs_and_rolloff = [&](const negicc::RgbView& frame, double scan_shutter_s, double scan_iso) {
    const int target_idx = scan.has_auto_res ? scan.auto_res.target_idx : given_target_idx();
    const float base_e = scan.has_auto_res ? scan.params().e : o.exposure_comp;
    const float base_g = scan.has_auto_res ? scan.params().g : o.gain_g;
    const float base_b = scan.has_auto_res ? scan.params().b : o.gain_b;
    float e = base_e, g = base_g, b = base_b;
    // Why solve_grey_knobs failed on bracket target_idx's profile (combined: with the fitted input curves).
    auto knob_failure = [&](const KnobSolveResult& r, bool combined) {
      const char* name = bundle.targets[target_idx].name.c_str();
      if (!(base_e > 0.0f) || !(base_g > 0.0f) || !(base_b > 0.0f)) {
        log_error("--brightness, --tint and --warmth move E, g and b from the bracket's, and %s's are not all positive "
                  "(E %g g %g b %g)\n", name, base_e, base_g, base_b);
        return;
      }
      log_error("--brightness, --tint and --warmth move the grey that %s renders as neutral L* 50, and none was found "
                "on its profile%s: the grey-point solve ended %.2f dE76 from L* 50 a* 0 b* 0. Convert without the "
                "knobs%s\n", name, combined ? " combined with the fitted input curves" : "", r.grey_miss,
                combined ? ", or with --fit_curves off" : "");
    };
    // On a print the knobs act on the print's own A, g and b, solved on its profile; E held.
    // A density output's knobs move its print CLFs (density_print_searches), not its suggested balance.
    const bool knobs_here = o.knobs_given && !s.density;
    if (knobs_here && !s.print_profs.empty() && std::isfinite(s.print_a) && target_idx >= 0 &&
        target_idx < (int)s.print_profs.size()) {
      scan.knob_base[0] = base_e;
      scan.knob_base[1] = base_g;
      scan.knob_base[2] = base_b;
      scan.knob_base_a = s.print_a;
      auto print_at = [&](double a, double g, double b, ParsedFilmProfile& prof) {
        prof = s.print_profs[target_idx];
        prof.rebind_pointers();
        const double gains[3] = {1.0, g, b};
        s.print_cont.set_curves_at(a, prof, gains);
      };
      PrintKnobResult pk;
      if (!solve_print_knobs(print_at, s.print_a, base_g, base_b, s.print_cont.a_lo(), s.print_cont.a_hi(),
                             o.brightness, o.tint, o.warmth, pk)) {
        log_error("Failed to solve the knobs on the print\n");
        return false;
      }
      s.print_a = pk.a;
      scan.knob_res.e = base_e;
      scan.knob_res.g = pk.g;
      scan.knob_res.b = pk.b;
      scan.knob_res.limited = pk.limited;
      for (int i = 0; i < 3; ++i) scan.knob_res.grey_lab[i] = pk.grey_lab[i];
      scan.has_knob_res = true;
      scan.has_plain = s.tone_active && !s.has_cached_sidecar;  // the print without them: knob_base_a, base g, b
      log_info("Knobs on the print: A %.4f -> %.4f, g %.4f -> %.4f, b %.4f -> %.4f (E %.4f held); the grey L* %.3f "
               "a* %.3f b* %.3f%s\n", scan.knob_base_a, pk.a, base_g, pk.g, base_b, pk.b, base_e, pk.grey_lab[0],
               pk.grey_lab[1], pk.grey_lab[2], pk.limited ? " (limited)" : "");
      return true;
    }
    if (knobs_here && target_idx >= 0 && target_idx < (int)bundle.targets.size()) {
      // Where the tone stage runs and no record is replayed, the conversion without the knobs (Scan::has_plain),
      // which its clip check is made on: the roll-off as a run without them measures it, and the bracket's profile
      // before the knobs re-anchor its curves in place.
      if (s.tone_active && !s.has_cached_sidecar && s.print_id.empty()) {
        if (scan.has_curve_params && s.curve_fit.rolloff_measured) {
          scan.plain_x_hi = s.curve_fit.x_hi;
          scan.plain_q995 = s.curve_fit.x_hi_q995;
        } else {
          scan.plain_x_hi = measure_rolloff_x_hi(bundle, target_idx, frame, scan_shutter_s, scan_iso, base_e, base_g,
                                                 base_b, ParamSearchOptions{}.crop_ratio, &scan.plain_q995,
                                                 scan.film_base_rgb(), search_renderer(o, s));
        }
        scan.has_plain_prof = target_idx == s.curves_base_idx && s.input_curves.active();
        if (scan.has_plain_prof) {
          scan.plain_prof = bundle.targets[target_idx].film_prof;
          scan.plain_prof.rebind_pointers();
        }
        scan.has_plain = true;
      }
      scan.knob_base[0] = base_e;
      scan.knob_base[1] = base_g;
      scan.knob_base[2] = base_b;
      if (!solve_grey_knobs(bundle.targets[target_idx].film_prof.data, base_e, base_g, base_b, o.brightness, o.tint,
                            o.warmth, scan.knob_res)) {
        // The bracket the curves apply to renders through its combined profile here.
        knob_failure(scan.knob_res, target_idx == s.curves_base_idx && s.input_curves.active());
        return false;
      }
      scan.has_knob_res = true;
      e = scan.knob_res.e;
      g = scan.knob_res.g;
      b = scan.knob_res.b;
      // The knobs moved E, g and b off the anchor of the curves the bracket renders through (fitted, recorded or a
      // previous run's): re-anchor them there and compose the bracket's input tables again from its un-curved ones, so
      // the curves stay on the film densities they were fitted to.
      //
      // The knobs were solved on the profile at the base's anchor, and the re-anchored curves change it: the grey then
      // missed its target (on two white-LED frames up to 0.08 stop and 5 a* for a 0.5 stop brightness). So, until the
      // gains hold still (each within kKnobTol of the previous pass, at most kMaxKnobPasses): the knobs solved on the
      // re-anchored profile for the same grey (the one the base's profile renders as neutral L* 50), and the curves
      // re-anchored at that result. Each pass cuts the miss about fourfold.
      const bool curves_here = target_idx == s.curves_base_idx && s.input_curves.active();
      if (curves_here) {
        constexpr int kMaxKnobPasses = 8;
        constexpr float kKnobTol = 1e-4f;
        ParsedFilmProfile& prof = bundle.targets[target_idx].film_prof;
        ParsedFilmProfile grey_prof = prof;  // at the base's anchor: its neutral L* 50 is the grey
        grey_prof.rebind_pointers();
        ParamSearchOptions ro;
        ro.film_base_rgb_d = scan.film_base_rgb();
        ro.film_base_from_scan = ro.film_base_rgb_d != nullptr;
        set_fit_frame(ro);
        const float from[3] = {base_e, base_g, base_b};
        float scale[2] = {1.0f, 1.0f};
        auto reanchor_at = [&](const float to[3]) {
          if (!reanchor_input_curves(bundle, s.engine, target_idx, frame, scan_shutter_s, scan_iso, ro,
                                     s.input_curves, from, to, negicc::CurveFitOptions().max_dev_stops,
                                     scan.knob_curves, scale)) {
            return false;
          }
          apply_input_curves(prof, s.curves_base_prof, scan.knob_curves);
          return true;
        };
        const float to1[3] = {e, g, b};
        if (!reanchor_at(to1)) return false;
        float lab1[3];
        knob_grey_lab(grey_prof.data, prof.data, from, to1, lab1);
        KnobSolveResult k2 = scan.knob_res;
        int passes = 0;
        for (bool moved = true; moved && passes < kMaxKnobPasses; ++passes) {
          const float prev[3] = {k2.e, k2.g, k2.b};
          if (!solve_grey_knobs(prof.data, base_e, base_g, base_b, o.brightness, o.tint, o.warmth, k2,
                                &grey_prof.data)) {
            knob_failure(k2, true);
            return false;
          }
          const float to2[3] = {k2.e, k2.g, k2.b};
          if (!reanchor_at(to2)) return false;
          moved = false;
          for (int i = 0; i < 3; ++i) moved = moved || std::fabs(to2[i] - prev[i]) > kKnobTol * prev[i];
        }
        const float to2[3] = {k2.e, k2.g, k2.b};
        knob_grey_lab(grey_prof.data, prof.data, from, to2, k2.grey_lab);
        scan.knob_res = k2;
        e = k2.e;
        g = k2.g;
        b = k2.b;
        scan.has_knob_curves = true;
        log_info("Input tables re-anchored at the knobs' E %.4f g %.4f b %.4f (refG %.6g refB %.6g%s); the grey "
                 "L* %.3f a* %.3f b* %.3f, %+.4f stop from the target after %d more solves (L* %.3f a* %.3f b* %.3f, "
                 "%+.4f stop, before them)\n",
                 e, g, b, scan.knob_curves.ref[0], scan.knob_curves.ref[1],
                 scale[0] < 1.0f || scale[1] < 1.0f ? ", scaled to keep the shape" : "", k2.grey_lab[0],
                 k2.grey_lab[1], k2.grey_lab[2], knob_grey_miss_stops(o.brightness, k2.grey_lab[0]), passes, lab1[0],
                 lab1[1], lab1[2], knob_grey_miss_stops(o.brightness, lab1[0]));
      }
    }
    // A print keeps no highlight shoulder (solve: the paper rolls the highlights off), so no roll-off is measured.
    if (!s.print_id.empty()) return true;
    if (!scan.has_knob_res && scan.has_curve_params && s.curve_fit.rolloff_measured) {
      // The curve fit measured the roll-off on this frame, at these E, g and b, on this combined profile, as below
      // (its last re-meter pass): the same numbers, not measured a third time.
      scan.rolloff_x_hi = s.curve_fit.x_hi;
      scan.rolloff_q995 = s.curve_fit.x_hi_q995;
    } else {
      scan.rolloff_x_hi = measure_rolloff_x_hi(bundle, target_idx, frame, scan_shutter_s, scan_iso, e, g, b,
                                               ParamSearchOptions{}.crop_ratio, &scan.rolloff_q995,
                                               scan.film_base_rgb(), search_renderer(o, s));
    }
    scan.has_rolloff = true;
    return true;
  };
  // A density run with --print, on either light: each material's own print search, so that its CLF prints the frame
  // as the picture conversion would (DensityRecord::print_search). The scene's search before it gives the file's
  // suggested balance: on TriLED as without --print; on white light the search's own, where without --print it is the
  // curve fit's (with --print no fit runs).
  auto density_print_searches = [&](const negicc::RgbView& frame, double scan_shutter_s, double scan_iso,
                                    const ParamSearchOptions& opts) -> bool {
    // In density_prints' order, which writes the CLFs: the built-in materials asked for (or all), then the files in
    // command-line order; a material id met twice keeps its first search, as its first CLF.
    const bool all = std::find(o.prints.begin(), o.prints.end(), "all") != o.prints.end();
    std::vector<std::string> ids;
    for (const PrintMaterial& m : builtin_print_materials(&bundle))
      if (all || std::find(o.prints.begin(), o.prints.end(), m.id) != o.prints.end()) ids.push_back(m.id);
    for (const std::string& id : o.prints)
      if (is_print_file(id)) ids.push_back(id);
    // A bundle without the film's grey balance curve has no print search: its CLFs take the scene search's bracket
    // and slopes (frame_print). Any other failure is the material's, and fails the run as on a picture output.
    if (!bundle.grey_balance.present) {
      log_warn("No print search for the CLFs: the profile bundle has no grey_balance_curves; they take the scene "
               "search's bracket\n");
      return true;
    }
    // Each material's print profile and continuum, then the searches of all of them (search_print_continuous, which
    // reads the frame once for them), then each one's record. At fixed addresses: the searches point at them.
    struct Material {
      BracketPrints prints;
      ParsedFilmProfile prof;
      ContinuousPrint in;
      ParamSearchResult res;
      ContinuousPrintResult cr;
    };
    std::vector<std::unique_ptr<Material>> materials;
    for (const std::string& id : ids) {
      auto m = std::make_unique<Material>();
      BracketPrints& prints = m->prints;
      std::string why;
      if (!bracket_print_profiles(bundle, id, prints, why)) {
        log_error("--print %s: %s\n", id.c_str(), why.c_str());
        return false;
      }
      if (s.density_print_search.count(prints.id) ||
          std::any_of(materials.begin(), materials.end(),
                      [&](const std::unique_ptr<Material>& o) { return o->prints.id == prints.id; })) {
        continue;
      }
      std::vector<uint8_t>& icc = prints.icc[prints.icc.size() / 2];
      cmsHPROFILE h = cmsOpenProfileFromMem(icc.data(), (cmsUInt32Number)icc.size());
      ParsedFilmProfile& prof = m->prof;
      const bool ok = h && parse_film_profile_pipeline(h, prof);
      if (h) cmsCloseProfile(h);
      if (!ok) {
        log_error("--print %s: its print ICC cannot be read\n", id.c_str());
        return false;
      }
      prof.rebind_pointers();
      to_paper_white(prof);
      const PrintContinuum& pc = prints.continuum;
      m->in.trc_at = [&pc](double a, const double gains[3], std::vector<float> trc[3]) { pc.trc_at(a, gains, trc); };
      m->in.a_lo = pc.a_lo();
      m->in.a_hi = pc.a_hi();
      m->in.a_mid = pc.a_mid;
      materials.push_back(std::move(m));
    }
    std::vector<PrintMaterialSearch> searches;
    for (const std::unique_ptr<Material>& m : materials) searches.push_back({&m->prof, &m->in, &m->res, &m->cr});
    if (!search_print_continuous(bundle, searches, s.engine, frame, scan_shutter_s, scan_iso, opts)) return false;
    for (const std::unique_ptr<Material>& m : materials) {
      const BracketPrints& prints = m->prints;
      const ParsedFilmProfile& prof = m->prof;
      const PrintContinuum& pc = prints.continuum;
      const ParamSearchResult& res = m->res;
      const ContinuousPrintResult& cr = m->cr;
      DensityRecord::PrintSearch ps;
      ps.a = cr.a;
      ps.e = res.params.e;
      ps.g = res.params.g;
      ps.b = res.params.b;
      ps.bracket = res.target_name;
      ps.converged = cr.converged;
      ps.steps = cr.steps;
      for (int c = 0; c < 3; ++c) ps.last_move[c] = cr.last_move[c];
      ps.above_knee = cr.above_knee;
      for (int c = 0; c < 3; ++c) ps.past_knee[c] = cr.past_knee[c], ps.past_cut[c] = cr.past_cut[c];
      ps.stopped_by = cr.stopped_by;
      ps.a0 = cr.a0;
      ps.target_l = cr.target_mean_l;
      for (int c = 0; c < 3; ++c) {
        ps.above_white[c] = cr.above_white[c];
        ps.at_white[c] = cr.at_white[c];
      }
      if (o.knobs_given) {
        // The knobs on this print as on the picture (solve_knobs_and_rolloff): A, g and b moved on its profile, E held.
        auto print_at = [&](double a, double g, double b, ParsedFilmProfile& p) {
          p = prof;
          p.rebind_pointers();
          const double gains[3] = {1.0, g, b};
          pc.set_curves_at(a, p, gains);
        };
        PrintKnobResult pk;
        if (!solve_print_knobs(print_at, cr.a, res.params.g, res.params.b, pc.a_lo(), pc.a_hi(), o.brightness, o.tint,
                               o.warmth, pk)) {
          log_error("Failed to solve the knobs on the print %s\n", prints.id.c_str());
          return false;
        }
        ps.knobs = true;
        ps.knobs_limited = pk.limited;
        ps.knob_base_a = ps.a;
        ps.knob_base_g = ps.g;
        ps.knob_base_b = ps.b;
        ps.knob_given[0] = o.brightness;
        ps.knob_given[1] = o.tint;
        ps.knob_given[2] = o.warmth;
        for (int c = 0; c < 3; ++c) ps.knob_grey_lab[c] = pk.grey_lab[c];
        ps.a = pk.a;
        ps.g = pk.g;
        ps.b = pk.b;
        // The bracket is the one nearest the moved A, as the search names the one nearest its own (the CLF is computed
        // at A from the curve; the bracket only names it).
        ps.bracket = bundle.targets[nearest_bracket(pc.a_mid, ps.a)].name;
        log_info("Knobs on %s's CLF: A %.4f -> %.4f, g %.4f -> %.4f, b %.4f -> %.4f; the grey L* %.3f a* %.3f "
                 "b* %.3f%s\n",
                 prints.id.c_str(), ps.knob_base_a, ps.a, ps.knob_base_g, ps.g, ps.knob_base_b, ps.b, pk.grey_lab[0],
                 pk.grey_lab[1], pk.grey_lab[2], pk.limited ? " (limited)" : "");
      }
      s.density_print_search[prints.id] = ps;
      log_info("Print for %s's CLF: A %.4f (nearest %s), g %.4f, b %.4f%s\n", prints.id.c_str(), ps.a,
               ps.bracket.c_str(), ps.g, ps.b, ps.knobs ? ", the search's moved by the knobs" : "");
    }
    return true;
  };
  // The bundle search: on a print (--print with a picture output) the print's own search, the scene's otherwise.
  auto bundle_search = [&](const negicc::RgbView& frame, double scan_shutter_s, double scan_iso,
                           const ParamSearchOptions& opts) -> bool {
    if (s.print_profs.empty()) {
      if (!search_conversion_params(bundle, s.engine, frame, scan_shutter_s, scan_iso, opts, scan.auto_res))
        return false;
      if (s.density && !o.prints.empty() && !scan.auto_res.probed &&
          !density_print_searches(frame, scan_shutter_s, scan_iso, opts)) {
        return false;
      }
      return true;
    }
    const PrintMaterialSearch print_search{&s.print_profs[s.print_profs.size() / 2], &s.print_in, &scan.auto_res,
                                           &s.print_res};
    if (!search_print_continuous(bundle, {print_search}, s.engine, frame, scan_shutter_s, scan_iso, opts)) {
      return false;
    }
    s.print_a = s.print_res.a;
    s.print_searched = true;
    {
      // The print's level is relative to the film base (E where the base reads n0): an estimated base moves it and puts
      // the frame's thin film past the knee or the cut. Said as the density output says it, with what it does here.
      // Also whatever the base's source: a rebate read on clipped film (a long scan) is a measured base in name only,
      // and film thinner than the base passes the knee at E. kPrintCutWarnShare: the share of the crop past the cut in
      // a channel from which the print says so, 1 %. It lies between the two cases: a print with a captured base, or on
      // a base held no darker than the thinnest film, stays below it (the gains act after the knee), while a print
      // crushed by an estimated base taken as it is has tens of percent of the crop past the knee.
      constexpr double kPrintCutWarnShare = 0.01;
      int c = 0;
      for (int k = 1; k < 3; ++k) {
        if (s.print_res.past_cut[k] > s.print_res.past_cut[c] ||
            (s.print_res.past_cut[k] == s.print_res.past_cut[c] &&
             s.print_res.past_knee[k] > s.print_res.past_knee[c])) {
          c = k;
        }
      }
      const char* name = c == 0 ? "red" : c == 1 ? "green" : "blue";
      const char* remedy = s.white_light ? "crop so that the frame shows some rebate (--roi)" : triled_base_remedy(o);
      const bool bundle_base = !scan.film_base.found || scan.film_base.source == "bundle";
      const bool estimate = bundle_base || scan.film_base.source == "statistics";
      char raised[160] = "";
      if (scan.print_floor_applied && scan.print_floor_k > 1.0f)
        std::snprintf(raised, sizeof raised, ", raised %.3fx to be no darker than the picture's thinnest film",
                      scan.print_floor_k);
      if (estimate) {
        // With no --roi the shares are of the search's crop, the RAW's inset crop or the whole scan (said above).
        log_warn("the print's level is relative to the film base, and this one is %s%s: %.2f %% of the %s is past the "
                 "knee and %.2f %% past the cut (no detail kept) in %s at the print's settings; %s\n",
                 bundle_base ? "the profile bundle's own, not this roll's"
                             : "estimated from the thinnest film on this frame, which shows no rebate",
                 raised, 100.0 * s.print_res.past_knee[c],
                 scan.has_roi           ? "crop"
                 : scan.frame_is_whole ? "search's crop (the whole scan)"
                                       : "search's crop (the RAW's inset crop)",
                 100.0 * s.print_res.past_cut[c], name, remedy);
      } else {
        // The base was read (a rebate, or a capture on TriLED), so a crop does not help: the cause these two name is a
        // scan long enough to clip unexposed film. On white light the remedy is a shorter scan; on TriLED a capture
        // (triled_base_remedy).
        const char* read_remedy = s.white_light ? "scan with a shorter exposure, so that unexposed film does not clip"
                                                : triled_base_remedy(o);
        if (raised[0]) {   // a rebate read and raised: a rebate on clipped film reads darker than the film
          log_warn("the print's film base is the scan's %s%s: the film reads thinner than it in places, so it is not "
                   "the base (a long scan clips unexposed film); %s\n",
                   scan.film_base.source.c_str(), raised, read_remedy);
        } else if (scan.has_roi && s.print_res.past_cut[c] >= kPrintCutWarnShare) {
          log_warn("%.2f %% of the crop is past the cut (no detail kept) in %s at the print's settings, with the film "
                   "base from %s: a rebate read on a scan long enough to clip unexposed film is not the base; if this "
                   "one is not, %s\n",
                   100.0 * s.print_res.past_cut[c], name, scan.film_base.source.c_str(), read_remedy);
        }
      }
    }
    log_info("Print search: A0 %.4f -> A %.4f (nearest %s), g %.4f, b %.4f, %d steps%s; lightness target L* %.2f; "
             "%.2f %% of the crop above the knee at E = 1\n", s.print_res.a0, s.print_res.a,
             scan.auto_res.target_name.c_str(), scan.auto_res.params.g, scan.auto_res.params.b, s.print_res.steps,
             s.print_res.converged ? "" : ", not converged", s.print_res.target_mean_l, 100.0 * s.print_res.above_knee);
    return true;
  };
  // The previous run's Auto result (bracket and its final E, g, b; with fitted curves, the re-metered E and the fit's
  // g, b on the combined profile the curves were replayed into) in place of the search.
  auto restore_cached_auto = [&]() {
    if (!s.print_profs.empty() && std::isfinite(s.cached_sidecar.print_a))
      s.print_a = s.cached_sidecar.print_a;
    scan.auto_res.target_idx = s.cached_sidecar.target_idx;
    scan.auto_res.target_name = s.cached_sidecar.target_name;
    scan.auto_res.params = {s.cached_sidecar.base_e, s.cached_sidecar.base_g, s.cached_sidecar.base_b, 1.0f};
    scan.has_auto_res = true;
  };
  // A print on a base that is not a capture: the base held no darker than the picture's thinnest film
  // (print_floor_factor), on the frame the search crops. The raised base replaces the found one for the whole
  // conversion (the print's search, given values, the density file, its print searches and CLFs), so a replay
  // derives the same; a capture (given, or a capture's values kept from an earlier run) is taken as it is, and so is
  // any base without --print. Called once per conversion, with the frame, before the search.
  //
  // The floor reads the picture's frame: the search's frame when a --roi is given (or --roi auto's), else the frame
  // detector's crop of the half-size image |half| when the detection ran and is at or above kBaseMinFrameConf (the
  // level the film base takes the detector's patch at), else the search's frame: the RAW's inset crop, or the whole
  // scan. Without a frame the scan's bare light
  // (perforations, the holder's gaps, the strip's edges) lies in the floor's crop and reads as the thinnest film, which
  // can raise the factor by up to 2.5 times.
  // Light inside the frame is not masked; the record's factor and frame show what was read. The print's search itself
  // reads the search frame (without --roi, the RAW's inset crop or the whole scan). A caller that gains a print
  // (negicc-station) chooses the frame here, as this does.
  // |det| the detection the base read (its boxes in the pixels of a sensor_w x sensor_h mosaic), mapped onto |half| by
  // the two scales when they agree within 2 % (the base patch's own test, film_detector.cc: a decode turned
  // against the sensor does not map). A --roi auto that fell back to the whole image is the whole scan. frame_conf is
  // written only where the detection decided the frame.
  auto apply_print_floor = [&](const negicc::RgbView& frame, const negicc::RgbView& half, const FrameDetection* det,
                               int sensor_w, int sensor_h, double scan_shutter_s, double scan_iso) {
    const bool print = !s.print_profs.empty() || (s.density && !o.prints.empty());
    // A print without --roi: its search reads the RAW's inset crop, or the whole scan (whatever the base, a capture
    // included). Said once.
    if (print && s.is_bundle && !scan.has_roi && !scan.print_floor_applied)
      log_warn("no --roi: the print's search reads %s; give --roi or --roi auto\n",
               scan.frame_is_whole ? "the whole scan" : "the RAW's inset crop");
    // white light too (crosstalk: identity)
    if (!s.is_bundle || !print || scan.has_given_base || scan.print_floor_applied)
      return;
    negicc::RgbView floor_frame = frame;
    scan.print_floor_frame_conf = -1.0f;
    if (scan.has_roi) {
      const bool fell_back = o.roi_auto && scan.frame_det.conf < kLowFrameConfidence;
      scan.print_floor_frame = fell_back ? "whole_scan" : "roi";
      if (fell_back) scan.print_floor_frame_conf = scan.frame_det.conf;
    } else {
      scan.print_floor_frame = scan.frame_is_whole ? "whole_scan" : "inset_crop";
      const double sx = sensor_w > 0 ? half.width / (double)sensor_w : 0.0,
                   sy = sensor_h > 0 ? half.height / (double)sensor_h : 0.0;
      const bool aligned = det && sx > 0.0 && sy > 0.0 && std::fabs(sx - sy) <= 0.02 * std::max(sx, sy);
      if (aligned) scan.print_floor_frame_conf = det->conf;
      if (aligned && det->ok && det->conf >= negicc::kBaseMinFrameConf) {
        const int x0 = (int)(det->crop[0] * sx), y0 = (int)(det->crop[1] * sy);
        int b[4] = {x0, y0, std::max(1, (int)((det->crop[0] + det->crop[2]) * sx) - x0),
                    std::max(1, (int)((det->crop[1] + det->crop[3]) * sy) - y0)};
        clamp_rect(b, half.width, half.height);
        floor_frame = half.crop_and_orient(b[0], b[1], b[2], b[3], scan.rot_cw, scan.hflip, scan.vflip);
        scan.print_floor_frame = "detected";
      }
    }
    double fb[3], raised_rgb[3];
    const std::string src = scan.film_base.found ? scan.film_base.source : "bundle";
    const float k = raise_base_to_print_floor(s.bundle, floor_frame, ParamSearchOptions{}.crop_ratio,
                                              scan.film_base.found ? scan.film_base.rgb : nullptr, scan_shutter_s,
                                              scan_iso, fb, raised_rgb);
    scan.print_floor_applied = true;
    scan.print_floor_found_source = src;
    scan.print_floor_k = k;
    for (int c = 0; c < 3; ++c) scan.print_floor_found_rgb[c] = fb[c];
    if (k > 1.0f) {
      if (!scan.film_base.found) {
        scan.film_base = negicc::FilmBaseDetection{};
        scan.film_base.found = true;
        scan.film_base.source = "bundle";
      }
      for (int c = 0; c < 3; ++c) scan.film_base.rgb[c] = raised_rgb[c];
      log_info("Film base for the print: %s, raised %.4fx to be no darker than the picture's thinnest film "
               "(R=%.1f G=%.1f B=%.1f)\n", src.c_str(), k, scan.film_base.rgb[0], scan.film_base.rgb[1],
               scan.film_base.rgb[2]);
    }
  };

  // The film base read from the scan for a bundle conversion (the film base detector part of negicc_core.h): from the
  // whole half-size image (flat field applied) and the frame detector's base patch on the mosaic, as negicc-station's
  // Auto reads it. On the zero-copy CFA path (Sony RAWs, pixel shift) that is the station's reading; the white-light
  // decode runs the detector on the mosaic before decoding it (find_frame), as the station's does; RGB files have no
  // mosaic for the detector, so the base comes from the statistics.
  // A film base given in its place (--film_base's capture, or a previous run's: Scan::has_given_base) is taken as it
  // is.
  // |white|: the clipping level of half's samples before its flat field (the film base detector part of negicc_core.h).
  auto detect_base = [&](const negicc::RgbView& half, const FrameDetection* det, int sensor_w, int sensor_h,
                         float white) {
    if (!s.is_bundle) return;
    if (scan.has_given_base) {  // --film_base's capture, or a previous run's: logged where it was read
      scan.film_base = scan.given_base;
      return;
    }
    const double* xt = (s.bundle.has_crosstalk && !s.white_light) ? s.bundle.crosstalk_matrix_d : nullptr;
    const bool found = negicc::detect_film_base(half, det, sensor_w, sensor_h, xt, white, scan.film_base);
    const negicc::FilmBaseDetection& fb = scan.film_base;
    // A base at the sensor's clip: the rebate's patch refused for it, or the thinnest film the base is then read
    // from at the clip itself.
    const bool from_thinnest = found && fb.source == negicc::kFilmBaseSourceStatistics;
    // A capture of unexposed film is the other remedy where it is taken (triled_base_remedy).
    const char* clip_remedy = !s.white_light && o.input_mode == InputMode::kRaw
                                  ? "give --film_base <capture of unexposed film> or scan at a shorter exposure"
                                  : "scan at a shorter exposure";
    if (from_thinnest && fb.thinnest_clipped) {
      log_warn("the scan clips its film base (%s at the sensor's clip): the base read from it is the clip, below the "
               "true base; %s\n",
               fb.rebate_clipped ? "the rebate and the thinnest film are" : "the thinnest film is", clip_remedy);
    } else if (fb.rebate_clipped) {
      log_warn("the scan clips its film base (the rebate is at the sensor's clip): the base is read from %s instead, "
               "below the true base; %s\n",
               found ? "the thinnest film" : "the profile bundle", clip_remedy);
    }
    if (found) {
      log_info("Film base (%s): R=%.1f G=%.1f B=%.1f\n", fb.source.c_str(), fb.rgb[0], fb.rgb[1], fb.rgb[2]);
    } else {
      log_info("Film base: none read from the scan; the bundle's\n");
    }
  };

  // The frame detection the film base reads with a given --roi on the white-light decode (find_frame, below).
  FrameDetection base_det;
  bool has_base_det = false;
  // The CFA path's frame detection for the film base (below), kept for the print's floor (apply_print_floor).
  FrameDetection floor_det;
  bool has_floor_det = false;
  // The size of the mosaic the frame detector ran on (its boxes are in those pixels), for the base patch's scale.
  int det_sensor_w = 0, det_sensor_h = 0;
  // The analysis of the half-size image on the LibRaw, TIFF, JPEG and three-capture paths: for every bundle conversion,
  // since every one reads the film base from it (the CFA path does that inline).
  // --roi auto's frame: the detected crop, or the whole full_w x full_h image when the detection is not confident.
  auto take_detected_frame = [&](int full_w, int full_h) {
    if (scan.frame_det.conf < kLowFrameConfidence) {
      scan.roi[0] = 0;
      scan.roi[1] = 0;
      scan.roi[2] = full_w;
      scan.roi[3] = full_h;
    } else {
      for (int i = 0; i < 4; ++i) scan.roi[i] = scan.frame_det.crop[i];
    }
    scan.has_roi = true;
  };
  // The film base read from a half-size image (detect_base); gives the image as a view.
  auto read_base = [&](const LibRaw& raw) {
    const int half_w = raw.imgdata.sizes.iwidth, half_h = raw.imgdata.sizes.iheight;
    // A RAW decoded through LibRaw with a flat field: the half-size image is the mosaic as recorded (the flat divides
    // it after this analysis, flat_after_half_size), read through the flat as on the CFA path.
    std::shared_ptr<const negicc::FlatTables> half_flat;
    if (s.flat_field && !s.white_light && o.input_mode == InputMode::kRaw && flat_after_half_size(raw))
      half_flat = s.flat_field->tables(half_w, half_h, true);
    negicc::RgbView half_view = negicc::RgbView::from_interleaved_rgb(
        &raw.imgdata.image[0][0], half_w, half_h, 4, (ptrdiff_t)half_w * 4,
        half_flat ? half_flat->host() : negicc::FlatSampleArgs{}, half_flat);
    // The detector's boxes are in the mosaic's pixels: give its size, not the decode's (the half-size decode's
    // own size put the base patch off the image, so neg_process fell back to the statistics).
    // A single RAW's or linear DNG's detection (--roi auto's, or base_det with a given frame) ran on its raw data (a
    // RAW's mosaic, a linear DNG's RGB) at the sensor's size, on either light, and runs for a given --roi too, so the
    // replay reads the same base. An RGB file and three captures detect only for --roi auto's crop, on the assembled
    // image: their base comes from the statistics, with no detection recorded for it.
    const bool raw_det = o.files.size() == 1 &&
                         (o.input_mode == InputMode::kRaw || o.input_mode == InputMode::kLinearDng);
    // The half-size image is black-subtracted (LibRaw's raw2image_ex, or the reader's for an RGB file or three
    // captures), and its clip is imgdata.color.maximum; a flat field, where given, divided the mosaic before it.
    detect_base(half_view, (raw_det && o.roi_auto) ? &scan.frame_det : has_base_det ? &base_det : nullptr,
                raw_det ? det_sensor_w : 0, raw_det ? det_sensor_h : 0, (float)raw.imgdata.color.maximum);
    return half_view;
  };
  // The white-light decode's balance of the camera channels on the film base: the base read from its first half-size
  // decode is put on the bundle's (film_base_balance_gains). The analysis then reads the base again, balanced.
  ChannelBalance balance;
  if (s.white_light && s.bundle.has_film_base) {
    balance = [&](const LibRaw& raw, float k[3]) {
      read_base(raw);
      if (scan.film_base.found)
        negicc::film_base_balance_gains(raw, scan.film_base.rgb, s.bundle.profile_film_base_rgb, k);
      std::copy(k, k + 3, scan.balance_gains);
      log_info("Film-base balance before the camera matrix: camera channel gains %.6f %.6f %.6f\n", k[0], k[1], k[2]);
    };
  }
  // What follows a finished bundle search, on either decode path: on white light the curve fit (with the tone stage's
  // plan on its result), elsewhere the tone stage's plan on the search's own result.
  auto solve_tone_plan = [&](bool verbose) {
    // The descriptors of the final render's preview, and the curve between them and the heads' predictions.
    s.tone_plan = TonePlanCurve{};
    s.tone_stage_ran = true;
    ToneStagePlan& tp = s.tone_stage;
    if (tp.skipped || tp.preview.empty()) return;
    const size_t npx = tp.preview.size() / 3;
    s.tone_plan.render = tone_descriptors(tp.preview.data(), npx);
    s.tone_plan.curve = tone_plan(s.tone_plan.render, tp.pred_mean[ToneHead::kL2], tp.pred_mean[ToneHead::kL98],
                                  tp.pred_mean[ToneHead::kR9010], 1.0, &s.tone_plan.targets);
    tp.planned = true;
    s.has_tone = true;
    s.tone_curve = s.tone_plan.curve;
    if (verbose) {
      const TonePlanCurve& t = s.tone_plan;
      log_info("Tone: L2 %.1f -> %.1f, L98 %.1f -> %.1f, L90-L10 %.1f -> %.1f; curve black %.2f white %.2f "
               "gamma %.3f contrast %.3f\n",
               (float)t.render.L2, (float)t.targets.L2, (float)t.render.L98, (float)t.targets.L98,
               (float)t.render.range(), (float)t.targets.range, (float)t.curve.black, (float)t.curve.white,
               (float)t.curve.gamma, (float)t.curve.contrast);
    }
  };
  auto stages_after_search = [&](const negicc::RgbView& frame, double scan_shutter_s, double scan_iso,
                                 const ParamSearchOptions& opts) -> bool {
    const ToneHead* tone_head = s.tone_active && s.tone_head.loaded() ? &s.tone_head : nullptr;
    if (s.fit_curves_active) {
      // The curves on the bracket the search chose, then E re-metered on its combined profile to Auto's median
      // L* (the station's Fit curves toggle); the conversion takes those (Scan::params). Auto: the same on every
      // white-light bundle search.
      negicc::CurveFitOptions fit_opts;  // the defaults (negicc_core.h); the sidecar records them
      // The fit and the re-meter render the grid as the export will: -P's encoding (srgb or srgb-g10, prepare).
      const int export_encoding = (o.colorspace == "srgb" || s.density) ? ENCODE_SRGB : ENCODE_SRGB_LINEAR;
      s.curves_base_idx = scan.auto_res.target_idx;  // the fit composes the curves into it in place
      s.curves_base_prof = bundle.targets[s.curves_base_idx].film_prof;
      s.curves_base_prof.rebind_pointers();
      ParamSearchOptions fit_search_opts = opts;
      set_fit_frame(fit_search_opts);
      if (!run_white_light_fit(bundle, s.engine, frame, scan_shutter_s, scan_iso, fit_search_opts, scan.auto_res,
                               fit_opts, export_encoding, tone_head, s.curve_fit)) {
        log_error("Fitting the input curves failed\n");
        return false;
      }
      s.tone_stage = std::move(s.curve_fit.tone);
      solve_tone_plan(fit_search_opts.verbose);
      if (!s.curve_fit.neutral_anchors) {
        log_info("Curves: %s; no scene-neutral anchors, the fit keeps Auto's colour\n",
                 s.neutral_head.empty() ? "no neutral head" : "no neutral evidence from the head");
      }
      s.input_curves = s.curve_fit.fit.curves;
      s.input_curves_source = o.fit_curves == Options::kFitCurvesOn ? "fit" : "auto";
      scan.has_curve_params = true;
      scan.curve_params = s.curve_fit.params;
    } else if (tone_head) {
      // No curve fit (TriLED, whose curves are the measured ones, or --fit_curves off): the search's result stands
      // and the tone stage is planned on its render (-P srgb, prepare).
      if (!plan_auto_tone_stage(bundle, s.engine, frame, scan_shutter_s, scan_iso, opts, scan.auto_res, ENCODE_SRGB,
                                *tone_head, s.tone_stage)) {
        log_error("Planning the tone stage failed\n");
        return false;
      }
      solve_tone_plan(opts.verbose);
    }
    return true;
  };
  // With a shadow alternative (ParamSearchResult::shadow), the alternative's own stages after the search (the curve
  // fit on white light, the tone plan) and its roll-off, from the same state as the result's, kept in
  // scan.shadow_candidate for solve; the state is then the result's again, whose roll-off the caller measures.
  // Whether the search looks for a shadow alternative: only where one could be kept, an sRGB export with the tone
  // stage on (the choice is its clip check's), no density output, no print, and more than one bracket.
  const bool shadow_possible = s.tone_active && o.colorspace == "srgb" && !s.density && s.print_profs.empty() &&
                               o.prints.empty() && bundle.targets.size() > 1;
  auto stages_and_shadow = [&](const negicc::RgbView& frame, double scan_shutter_s, double scan_iso,
                               const ParamSearchOptions& opts) -> bool {
    scan.shadow_search = scan.auto_res.shadow;
    scan.shadow_candidate.reset();
    scan.shadow_choice = ShadowChoice{};
    const std::shared_ptr<ParamSearchResult> alt = scan.shadow_search.result;
    scan.auto_res.shadow = ShadowAlternative{};
    if (!alt) return stages_after_search(frame, scan_shutter_s, scan_iso, opts);
    const double t0 = omp_get_wtime();
    auto prof_of = [&](int idx) {
      ParsedFilmProfile p = bundle.targets[idx].film_prof;
      p.rebind_pointers();
      return p;
    };
    const int ia = scan.auto_res.target_idx, ib = alt->target_idx;
    ShadowCandidate a, b;
    a.prof0 = prof_of(ia);
    b.prof0 = prof_of(ib);
    if (!stages_after_search(frame, scan_shutter_s, scan_iso, opts)) return false;
    capture_candidate(s, scan, a);
    bundle.targets[ia].film_prof = a.prof0;
    bundle.targets[ia].film_prof.rebind_pointers();
    s.curve_fit = WhiteLightFitResult{};
    s.tone_stage = ToneStagePlan{};
    s.tone_stage_ran = false;
    s.tone_plan = TonePlanCurve{};
    s.has_tone = false;
    s.tone_curve = ToneCurve{};
    s.input_curves = negicc::InputCurves{};
    s.input_curves_source.clear();
    s.curves_base_idx = -1;
    scan.has_curve_params = false;
    scan.has_rolloff = false;
    scan.has_knob_res = false;
    scan.has_knob_curves = false;
    scan.knob_res = KnobSolveResult{};
    scan.has_plain = false;
    scan.has_plain_prof = false;
    scan.auto_res = *alt;
    log_info("The shadow alternative (%s): its stages after the search, the knobs and the roll-off:\n",
             alt->target_name.c_str());
    const bool ok = stages_after_search(frame, scan_shutter_s, scan_iso, opts) &&
                    solve_knobs_and_rolloff(frame, scan_shutter_s, scan_iso);
    if (ok) {
      capture_candidate(s, scan, b);
      b.result_prof0 = a.prof0;
      b.result_prof0.rebind_pointers();
    } else {
      log_warn("the shadow alternative's stages after the search failed; the search's result stands\n");
    }
    bundle.targets[ib].film_prof = b.prof0;  // the alternative's bracket as it was, then the result's state
    bundle.targets[ib].film_prof.rebind_pointers();
    restore_candidate(s, scan, a);
    scan.has_rolloff = false;  // the result's, measured by the caller
    if (ok) scan.shadow_candidate = std::make_shared<ShadowCandidate>(std::move(b));
    else scan.shadow_choice.not_checked = "its stages after the search failed";
    scan.shadow_choice.stages_ms = (omp_get_wtime() - t0) * 1000.0;
    return true;
  };
  HalfSizeAnalysis analyse;
  if (s.is_bundle) {
    analyse = [&](const LibRaw& raw) -> bool {
      double scan_shutter_s = kDefaultScanShutterS, scan_iso = kDefaultScanIso;
      scan.scan_exposure(raw, scan_shutter_s, scan_iso);
      // An RGB file or three captures with --roi auto: the detection ran on the whole image before this analysis,
      // which sees the whole image too, so the frame is placed from it here (the RAW path's find_frame does so before
      // the half-size decode). raw's rawdata sizes are the full image's (load_rgb_input).
      if (o.roi_auto && !scan.has_roi &&
          (o.input_mode == InputMode::kRgbFile || o.input_mode == InputMode::kThreeShot)) {
        take_detected_frame(raw.imgdata.rawdata.sizes.width, raw.imgdata.rawdata.sizes.height);
      }
      // The frame the output writes, halved, as the CFA path searches it: --roi (or --roi auto's); else, unless
      // --no_crop, one RAW's inset crop (inset_crop) or three captures' (load_rgb_input gives it in raw's rawdata
      // sizes); else the whole image.
      const int half_w = raw.imgdata.sizes.iwidth, half_h = raw.imgdata.sizes.iheight;
      int* bbox = scan.auto_frame_half;
      bbox[0] = 0;
      bbox[1] = 0;
      bbox[2] = half_w;
      bbox[3] = half_h;
      const auto& inset = raw.imgdata.rawdata.sizes.raw_inset_crops[0];
      int full_frame[4] = {inset.cleft, inset.ctop, inset.cwidth, inset.cheight};
      bool cropped = o.input_mode == InputMode::kThreeShot && full_frame[2] > 0 && full_frame[3] > 0;
      if (scan.has_roi)
        std::copy(scan.roi, scan.roi + 4, full_frame);
      else if (!o.roi_auto && !o.no_crop && (o.input_mode == InputMode::kRaw || o.input_mode == InputMode::kLinearDng))
        cropped = inset_crop(raw, full_frame);
      if (scan.has_roi || cropped) {
        // A frame past the image's right or bottom edge is cut there and keeps its x and y, as the output's crop is
        // (load_raw, load_rgb_input, and the CFA path's cfa_rw, cfa_rh), so the search reads the frame the output
        // writes. raw's rawdata sizes are the full image's (the RAW's as unpacked; load_rgb_input's).
        full_frame[2] = std::min(full_frame[2], (int)raw.imgdata.rawdata.sizes.width - full_frame[0]);
        full_frame[3] = std::min(full_frame[3], (int)raw.imgdata.rawdata.sizes.height - full_frame[1]);
        bbox[0] = full_frame[0] / 2;
        bbox[1] = full_frame[1] / 2;
        bbox[2] = std::max(1, (full_frame[0] + full_frame[2]) / 2 - bbox[0]);
        bbox[3] = std::max(1, (full_frame[1] + full_frame[3]) / 2 - bbox[1]);
        clamp_rect(bbox, half_w, half_h);
      }
      scan.frame_is_whole = bbox[0] == 0 && bbox[1] == 0 && bbox[2] == half_w && bbox[3] == half_h;
      // Step 3 & Step 4: zero-copy RgbView over the half-size image, cropped and oriented in place.
      negicc::RgbView half_view = read_base(raw);
      negicc::RgbView frame =
          half_view.crop_and_orient(bbox[0], bbox[1], bbox[2], bbox[3], scan.rot_cw, scan.hflip, scan.vflip);
      // A single RAW's or linear DNG's base detection (find_frame, below) serves the floor as on the CFA path; TIFF,
      // JPEG and three captures have no detection without --roi auto, so their floor reads the whole scan.
      apply_print_floor(frame, half_view, has_base_det ? &base_det : nullptr, det_sensor_w, det_sensor_h,
                        scan_shutter_s, scan_iso);
      if (s.bundle_search && s.has_cached_sidecar && s.cached_sidecar.is_auto) {
        restore_cached_auto();
      } else if (s.bundle_search) {
        // Auto's time (the sidecar's auto.time_ms): the search and the curve fit, as on the CFA path.
        const double t_auto_0 = omp_get_wtime();
        ParamSearchOptions opts;
        opts.renderer = search_renderer(o, s);
        if (o.dino_iters_given) opts.max_steps = o.dino_iters;
        opts.film_base_rgb_d = scan.film_base_rgb();
        opts.film_base_from_scan = opts.film_base_rgb_d != nullptr;
        set_search_pins(o, s, opts);
        opts.shadow_alternative = shadow_possible;
        opts.probe_path = o.probe_intent;
        opts.probe_params = o.probe_params;
        opts.probe_stops = o.probe_stops;
        if (!bundle_search(frame, scan_shutter_s, scan_iso, opts)) {
          log_error("The conversion parameter search failed\n");
          return false;
        }
        if (scan.auto_res.probed) {  // --probe_intent: the probe file is written and closed; nothing is converted
          const int r = finish_search_passes(o, s);
          std::fflush(stdout);
          std::fflush(stderr);
          std::_Exit(r);  // without static teardown: the inference engine's threads are still alive here
        }
        scan.has_auto_res = true;
        if (!stages_and_shadow(frame, scan_shutter_s, scan_iso, opts)) return false;
        scan.t_auto_ms = (omp_get_wtime() - t_auto_0) * 1000.0;
      }
      // The bracket analysis (timings_ms.analysis, not raw_decode): the knobs and the roll-off.
      const double t_analysis_0 = omp_get_wtime();
      if (!solve_knobs_and_rolloff(frame, scan_shutter_s, scan_iso)) return false;
      scan.t_analysis_ms += (omp_get_wtime() - t_analysis_0) * 1000.0;
      return true;
    };
  }


  // An analysis that fails has logged why; the decode then returns nothing, which is not the file failing to open.
  bool analysis_failed = false;
  if (analyse) {
    analyse = [&analysis_failed, run = std::move(analyse)](const LibRaw& raw) {
      if (run(raw)) return true;
      analysis_failed = true;
      return false;
    };
  }

  FrameDetectionParams det_params;
  det_params.format = o.film_format;
  det_params.axis_hint = o.roi_axis_hint;
  RawRegionFinder find_frame;
  // The film base's frame detection when the frame is given (--roi x y w h, or none): negicc-station's white-light
  // decode runs the detector on every scan's mosaic as unpacked, with the default parameters
  // (RawProcessor::load_raw_white_light), and reads the base from its rebate patch; neg_process does the same, with
  // --film_format when given (every format otherwise, as the station), so both read the same base. With --roi auto
  // the detection that found the frame serves (base_det: above).
  // A linear DNG too: --roi auto detects on it (film_image_from_raw reads its RGB), so its replay with the recorded
  // --roi must as well.
  if (!o.roi_auto && s.is_bundle && o.files.size() == 1 &&
      (o.input_mode == InputMode::kRaw || o.input_mode == InputMode::kLinearDng)) {
    find_frame = [&](LibRaw& raw, int roi[4]) {
      FilmImage mosaic;
      if (film_image_from_raw(raw, mosaic)) {
        FrameDetectionParams base_params;
        if (o.film_format_given) base_params.format = o.film_format;  // else every format, as the station
        detect_film_frame(mosaic, base_params, base_det);
        has_base_det = true;
        scan.base_det_format = base_params.format;
        det_sensor_w = mosaic.width;
        det_sensor_h = mosaic.height;
      }
      roi[0] = roi[1] = roi[2] = roi[3] = 0;   // only looked: the given roi stays
      return true;
    };
  }
  if (o.roi_auto && o.files.size() != 4) {
    find_frame = [&](LibRaw& raw, int roi[4]) {
      const double t_det_0 = omp_get_wtime();
      FilmImage mosaic;
      if (!film_image_from_raw(raw, mosaic)) {
        log_error("--roi auto needs a CFA RAW whose margins lie inside the raw buffer\n");
        return false;
      }
      det_params.crop_align = mosaic.step;
      detect_frame_or_fallback(mosaic, det_params, scan.frame_det);
      scan.base_det_format = det_params.format;   // read_base takes this detection for the base
      scan.t_frame_det_ms = (omp_get_wtime() - t_det_0) * 1000.0;
      det_sensor_w = mosaic.width;
      det_sensor_h = mosaic.height;
      take_detected_frame(mosaic.width, mosaic.height);
      for (int i = 0; i < 4; ++i) roi[i] = scan.roi[i];
      return true;
    };
  }

  // Logs --roi auto's detection, and warns when it fell back or the frame is vertical and not turned.
  auto print_frame_detection = [&]() {
    const FrameDetection& det = scan.frame_det;
    const char* axis_name = det.axis == 'h' ? "h" : (det.axis == 'v' ? "v" : "undecided");
    log_info("Film frame: axis=%s format=%s orientation=%s rotation=%.2f deg gaps=%d frames=%d conf=%.2f%s%s\n",
           axis_name, film_format_name(det.format), det.orientation.c_str(), det.rotation_deg,
           det.n_gaps, 1 + (int)det.secondaries.size(), det.conf,
           det.reason.empty() ? "" : " reason: ", det.reason.c_str());
    if (det.n_gaps > 0) {
      log_info("  Gaps (sensor px):");
      for (int g = 0; g < 2; ++g)
        if (det.gaps[g][0] >= 0) log_info(" [%d, %d]", det.gaps[g][0], det.gaps[g][1]);
      log_info("\n");
    }
    log_info("  Frame (sensor px): x=%d y=%d w=%d h=%d (frame centre %.1f, %.1f, size %.1f x %.1f, %.1f px/mm)\n",
           scan.roi[0], scan.roi[1], scan.roi[2], scan.roi[3], det.primary.rect.cx,
           det.primary.rect.cy, det.primary.rect.w, det.primary.rect.h, det.px_per_mm);
    for (const FilmFrame& f : det.secondaries)
      log_info("  Frame %+d (sensor px): visible x=%d y=%d w=%d h=%d (%.0f%% of a frame)\n", f.index, f.visible[0],
             f.visible[1], f.visible[2], f.visible[3], 100.0f * f.visible_fraction);
    if (det.conf < kLowFrameConfidence) {
      log_warn("low detection confidence (conf=%.2f%s%s); falling back to the full sensor frame\n",
               det.conf, det.reason.empty() ? "" : ", reason: ", det.reason.c_str());
    }
    if (s.use_dino && det.axis == 'v' && scan.rot_cw == 0) {
      log_warn("axis=v, rot=0 (vertical frame without rotation may degrade DINOv3 intent accuracy)\n");
    }
  };


  // Determine whether the 5-step zero-copy CFA pipeline applies (Step 1..5).
  bool use_cfa_pipeline = false;
  scan.t_raw_0 = omp_get_wtime();
  LibRaw *proc = nullptr;
  LibRaw *unpacked_probe = nullptr;
  float cfa_white_level = 65535.0f;
  int cfa_rx = 0, cfa_ry = 0, cfa_rw = 0, cfa_rh = 0;
  negicc::RgbView full_half_view;
  negicc::RgbView oriented_half_view;
  negicc::RgbView search_half_view;
  negicc::FlatSampleArgs flat_full{};

  if ((o.input_mode == InputMode::kRaw || o.input_mode == InputMode::kLinearDng) &&
      (o.files.size() == 4 || (s.raw_decode == RawDecode::kCameraRgb && o.quality < 0))) {
    LibRaw* probe = new LibRaw();
    log_info("Loading RAW file %s\n", o.files[0].c_str());
    int ret = open_and_unpack_raw_file(probe, o.files[0]);
    if (ret != LIBRAW_SUCCESS) {
      log_error("Cannot open/unpack %s: %s\n", o.files[0].c_str(), libraw_strerror(ret));
      delete probe;
      return 1;
    }
    if (o.files.size() == 4) {
      if (!is_sony_a7rm4(probe)) {
        log_error("4-shot pixel shift merge is only available with Sony A7RM4 camera (got %s %s)\n",
                probe->imgdata.idata.make, probe->imgdata.idata.model);
        delete probe;
        return 1;
      }
      use_cfa_pipeline = true;
    } else if (is_sony_cfa_geometry(probe) && probe->imgdata.rawdata.raw_image) {
      use_cfa_pipeline = true;
    }
    if (use_cfa_pipeline) {
      proc = probe;
    } else {
      unpacked_probe = probe;
    }
  }


  if (use_cfa_pipeline) {
    if (o.roi_auto) {
      const double t_det_0 = omp_get_wtime();
      FilmImage mosaic;
      if (!film_image_from_raw(*proc, mosaic)) {
        log_error("--roi auto needs a CFA RAW whose margins lie inside the raw buffer\n");
        delete proc;
        return 1;
      }
      det_params.crop_align = mosaic.step;
      detect_frame_or_fallback(mosaic, det_params, scan.frame_det);
      scan.t_frame_det_ms = (omp_get_wtime() - t_det_0) * 1000.0;
    }

    // Step 1: Per-channel black subtraction in-place on the unpacked CFA mosaic.
    if (!subtract_cfa_black_in_place(proc, cfa_white_level)) {
      log_error("Invalid CFA mosaic geometry in %s\n", o.files[0].c_str());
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
    if (o.files.size() == 4) {
      for (int mi = 1; mi < 4; ++mi) {
        scan.ps_extra[mi - 1].reset(new LibRaw());
        LibRaw* fp = scan.ps_extra[mi - 1].get();
        log_info("Loading RAW file %s\n", o.files[mi].c_str());
        int fret = fp->open_file(o.files[mi].c_str());
        if (fret != LIBRAW_SUCCESS || (fret = fp->unpack()) != LIBRAW_SUCCESS) {
          log_error("Cannot open/unpack %s: %s\n", o.files[mi].c_str(), libraw_strerror(fret));
          delete proc;
          return 1;
        }
        if (!raw_levels_valid(*fp, o.files[mi])) {
          delete proc;
          return 1;
        }
        const size_t fpitch = fp->imgdata.sizes.raw_pitch / 2;
        if (!is_sony_a7rm4(fp) || fp->imgdata.sizes.width != src_w || fp->imgdata.sizes.height != src_h ||
            fpitch != cfa_pitch || fp->imgdata.idata.filters != filters ||
            fp->imgdata.sizes.top_margin != proc->imgdata.sizes.top_margin ||
            fp->imgdata.sizes.left_margin != proc->imgdata.sizes.left_margin ||
            std::fabs(fp->imgdata.other.iso_speed - proc->imgdata.other.iso_speed) > 1e-3f ||
            std::fabs(fp->imgdata.other.shutter - proc->imgdata.other.shutter) > 1e-6f) {
          log_error("4-shot pixel shift merge is only available with matching Sony A7RM4 frames\n");
          delete proc;
          return 1;
        }
        float fw_white = 0.0f;
        if (!subtract_cfa_black_in_place(fp, fw_white)) {
          log_error("Invalid CFA mosaic geometry in %s\n", o.files[mi].c_str());
          delete proc;
          return 1;
        }
      }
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
        log_error("%s\n", e.what());
        delete proc;
        return 1;
      }
    }
    full_half_view = negicc::RgbView::from_cfa_half(
        cfa_origin, cfa_pitch, src_w, src_h, filters, nullptr, flat_half, flat_half_tables);
    if (s.is_bundle) {
      // The frame detector on the black-subtracted mosaic of the first frame, with its default parameters, as
      // negicc-station runs it for the film base (CapturedImage::film_frame_detection).
      FrameDetection mosaic_det;
      FilmImage mosaic;
      const float no_black[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      // A Bayer mosaic: LibRaw's filters is a 2x2 bitmask above 1000 (9 is X-Trans).
      const bool has_det =
          filters > 1000 &&
          film_image_from_cfa(cfa_origin, src_w, src_h, (ptrdiff_t)cfa_pitch, 2,
                              [filters](int row, int col) { return negicc::bayer_color_at(row, col, filters); },
                              no_black, cfa_white_level, mosaic);
      FrameDetectionParams base_params;
      if (o.film_format_given) base_params.format = o.film_format;  // else every format, as the station
      if (has_det) {
        detect_film_frame(mosaic, base_params, mosaic_det);
        scan.base_det_format = base_params.format;
      }
      detect_base(full_half_view, has_det ? &mosaic_det : nullptr, src_w, src_h, cfa_white_level);
      if (has_det) {
        floor_det = mosaic_det;
        has_floor_det = true;
      }
    }

    // Step 3: Crop, rotate, flip & inline ROI search on the zero-copy view.
    if (o.roi_auto) {
      take_detected_frame(src_w, src_h);
      print_frame_detection();
    }

    cfa_rx = 0;
    cfa_ry = 0;
    cfa_rw = src_w;
    cfa_rh = src_h;
    // --roi, or a single RAW's inset crop unless --no_crop: refused when it lies outside the image, clamped to its
    // right and bottom edges.
    int inset[4];
    const int* frame = scan.has_roi ? scan.roi
                       : (!o.no_crop && o.files.size() == 1 && inset_crop(*proc, inset)) ? inset
                                                                                       : nullptr;
    if (frame) {
      if (frame[0] < 0 || frame[1] < 0 || frame[0] >= src_w || frame[1] >= src_h || frame[2] <= 0 || frame[3] <= 0) {
        log_error("%s [%d, %d, %d, %d] is outside sensor boundaries (%dx%d)\n", scan.has_roi ? "ROI" : "The inset crop",
                  frame[0], frame[1], frame[2], frame[3], src_w, src_h);
        delete proc;
        return 1;
      }
      cfa_rx = frame[0];
      cfa_ry = frame[1];
      cfa_rw = std::min(frame[2], src_w - cfa_rx);
      cfa_rh = std::min(frame[3], src_h - cfa_ry);
    }

    int out_half[4] = {
        cfa_rx / 2,
        cfa_ry / 2,
        std::max(1, (cfa_rx + cfa_rw) / 2 - cfa_rx / 2),
        std::max(1, (cfa_ry + cfa_rh) / 2 - cfa_ry / 2),
    };
    clamp_rect(out_half, half_w, half_h);
    for (int i = 0; i < 4; ++i) scan.auto_frame_half[i] = out_half[i];
    scan.frame_is_whole = out_half[0] == 0 && out_half[1] == 0 && out_half[2] == half_w && out_half[3] == half_h;
    search_half_view = full_half_view.crop_and_orient(
        scan.auto_frame_half[0], scan.auto_frame_half[1], scan.auto_frame_half[2], scan.auto_frame_half[3],
        scan.rot_cw, scan.hflip, scan.vflip);
    oriented_half_view = search_half_view;
    {
      double scan_shutter_s = kDefaultScanShutterS, scan_iso = kDefaultScanIso;
      scan.scan_exposure(*proc, scan_shutter_s, scan_iso);
      apply_print_floor(search_half_view, full_half_view, has_floor_det ? &floor_det : nullptr, src_w, src_h,
                        scan_shutter_s, scan_iso);
    }

    // Step 4: Conversion parameter search inline on the zero-copy oriented RgbView.
    if (s.bundle_search && s.has_cached_sidecar && s.cached_sidecar.is_auto) {
      restore_cached_auto();
    } else if (s.bundle_search) {
      const double t_auto_0 = omp_get_wtime();
      double scan_shutter_s = kDefaultScanShutterS, scan_iso = kDefaultScanIso;
      scan.scan_exposure(*proc, scan_shutter_s, scan_iso);
      ParamSearchOptions opts;
      opts.renderer = search_renderer(o, s);
      if (o.dino_iters_given) opts.max_steps = o.dino_iters;
      opts.film_base_rgb_d = scan.film_base_rgb();
      opts.film_base_from_scan = opts.film_base_rgb_d != nullptr;
      set_search_pins(o, s, opts);
      opts.shadow_alternative = shadow_possible;
      opts.probe_path = o.probe_intent;
      opts.probe_params = o.probe_params;
      opts.probe_stops = o.probe_stops;
      if (!bundle_search(search_half_view, scan_shutter_s, scan_iso, opts)) {
        log_error("The conversion parameter search failed\n");
        delete proc;
        return 1;
      }
      if (scan.auto_res.probed) {  // --probe_intent: the probe file is written and closed; nothing is converted
        const int r = finish_search_passes(o, s);
        std::fflush(stdout);
        std::fflush(stderr);
        std::_Exit(r);  // without static teardown: the inference engine's threads are still alive here
      }
      scan.has_auto_res = true;
      if (!stages_and_shadow(search_half_view, scan_shutter_s, scan_iso, opts)) {
        delete proc;
        return 1;
      }
      scan.t_auto_ms = (omp_get_wtime() - t_auto_0) * 1000.0;
    }
    if (s.is_bundle) {
      double scan_shutter_s = kDefaultScanShutterS, scan_iso = kDefaultScanIso;
      scan.scan_exposure(*proc, scan_shutter_s, scan_iso);
      const double t_analysis_0 = omp_get_wtime();  // timings_ms.analysis, as on the LibRaw path
      if (!solve_knobs_and_rolloff(search_half_view, scan_shutter_s, scan_iso)) {
        delete proc;
        return 1;
      }
      scan.t_analysis_ms += (omp_get_wtime() - t_analysis_0) * 1000.0;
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
  } else {
    if (o.input_mode == InputMode::kRgbFile || o.input_mode == InputMode::kThreeShot) {
      proc = load_rgb_input(o.files, o.input_mode, s.camera_rgb_input, o.quality,
                            !o.no_crop && !scan.has_roi && !o.roi_auto,
                            (!o.roi_auto && scan.has_roi) ? scan.roi : nullptr, analyse,
                            o.roi_auto ? &scan.frame_det : nullptr, det_params, scan.input_source);
    } else {
      proc = load_raw(o.files[0], true,
                      o.quality,
                      !o.no_crop && !scan.has_roi && !o.roi_auto,
                      s.raw_decode,
                      (!o.roi_auto && scan.has_roi) ? scan.roi : nullptr,
                      analyse, balance, find_frame, s.flat_field.get(),
                      unpacked_probe);
    }
    unpacked_probe = nullptr;
    if (!proc) {
      if (!analysis_failed) log_error("Cannot open %s\n", o.files[0].c_str());
      return 1;
    }
    if (o.roi_auto) {
      if (o.input_mode == InputMode::kRgbFile || o.input_mode == InputMode::kThreeShot) {
        const auto& rs = proc->imgdata.rawdata.sizes;
        const auto& is = proc->imgdata.sizes;
        take_detected_frame(rs.width ? rs.width : is.width, rs.height ? rs.height : is.height);
      }
      print_frame_detection();
    }
    if (scan.rot_cw != 0 || scan.hflip || scan.vflip) {
      if (!extract_roi_and_transform(proc, 0, 0, proc->imgdata.sizes.iwidth, proc->imgdata.sizes.iheight,
                                     scan.rot_cw, scan.hflip, scan.vflip)) {
        proc->free_image();
        delete proc;
        return 1;
      }
      log_info("Transformed subrect: %dx%d (rot=%d, hflip=%d, vflip=%d)\n",
             proc->imgdata.sizes.iwidth, proc->imgdata.sizes.iheight, scan.rot_cw, scan.hflip ? 1 : 0,
             scan.vflip ? 1 : 0);
    }
    scan.t_raw_decode_ms = (omp_get_wtime() - scan.t_raw_0) * 1000.0 - scan.t_auto_ms - scan.t_frame_det_ms -
                           scan.t_analysis_ms;
  }

  const int orig_w = proc->imgdata.rawdata.sizes.width ? proc->imgdata.rawdata.sizes.width : proc->imgdata.sizes.width;
  const int orig_h =
      proc->imgdata.rawdata.sizes.height ? proc->imgdata.rawdata.sizes.height : proc->imgdata.sizes.height;

  scan.proc.reset(proc);
  scan.cfa = use_cfa_pipeline;
  scan.orig_w = orig_w;
  scan.orig_h = orig_h;
  log_info("ISO Speed: %f\n", proc->imgdata.other.iso_speed);
  log_info("Shutter Speed: %f\n", proc->imgdata.other.shutter);
  return 0;
}

int begin_conversion(const Options& o, const Setup& s, Conversion& c) {
  const std::vector<int> unit_fb = {1, 1, 1};
  c.exposure_comp = o.exposure_comp;
  c.gain_g = o.gain_g;
  c.gain_b = o.gain_b;
  c.knee = kKnee;

  // The sidecar records the bundle's film base. The film base scale of the input matrix is 1: a bundle conversion's
  // film base (the scan's, else the bundle's) is in the station's merged matrix (solve).
  c.sidecar_profile_film_base_rgb = {1, 1, 1};
  if (s.is_bundle && s.bundle.has_film_base) {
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

  if (o.exposure_given) c.pin_mask |= PIN_E;
  if (o.gain_g_given) c.pin_mask |= PIN_G;
  if (o.gain_b_given) c.pin_mask |= PIN_B;

  adjust_correction_matrix(s.r_coeff, s.g_coeff, s.b_coeff,
                           c.exposure_comp,
                           c.gain_g, c.gain_b,
                           c.profile_film_base_rgb,
                           unit_fb,
                           c.merged_matrix);
  return 0;
}

int render(const Options& o, const Setup& s, Scan& scan, Backend& backend) {
  (void)o;
  (void)s;
  if (!scan.cfa) return 0;  // LibRaw's decode, a TIFF, a JPEG or three captures: the image is in scan.proc already
  const double t_step5_debayer_0 = omp_get_wtime();
  LibRaw* proc = scan.proc.get();
  const Region& r = scan.cfa_region;
  int norm_rot = r.rot_cw;
  bool norm_hf = r.hflip, norm_vf = r.vflip;
  normalize_rotation(norm_rot, norm_hf, norm_vf);
  const bool swap_dims = (norm_rot == 90 || norm_rot == 270);
  const int dst_w = swap_dims ? r.h : r.w;
  const int dst_h = swap_dims ? r.w : r.h;
  log_info(scan.mosaic.n_frames == 1 ? "Debayer quality: grain-aware\n" : "Merging 4 images...\n");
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
  for (int k = 0; k < 4; ++k) free_frame(k);
  scan.mosaic = MosaicInput();

  proc->imgdata.sizes.iwidth = dst_w;
  proc->imgdata.sizes.iheight = dst_h;
  proc->imgdata.idata.colors = 3;
  proc->imgdata.params.output_bps = 16;
  log_info("Processed image size: %dx%d\n", dst_w, dst_h);
  scan.t_raw_decode_ms += (omp_get_wtime() - t_step5_debayer_0) * 1000.0;
  return 0;
}

static int solve_one(const Options& o, Setup& s, Scan& scan, Conversion& c, bool quiet = false) {
  ProfileBundle& bundle = s.bundle;
  LibRaw* proc = scan.proc.get();
  // With a bundle, E, g and b are the station's (the search's, and what -E, --gain_g and --gain_b take): the
  // conversion is the station's, the bundle's merged matrix (crosstalk, film base and the scan's exposure ratio)
  // scaled per row by E, E*g and E*b, so neg_process renders what negicc-station renders. row_scale turns them into
  // the absolute exposure and gains on the crosstalk (the sidecar's matrix.*) and back.
  float station_base[9];
  double row_scale[3] = {1.0, 1.0, 1.0};
  if (s.is_bundle) {
    double scan_shutter_s = kDefaultScanShutterS, scan_iso = kDefaultScanIso;
    scan.scan_exposure(*proc, scan_shutter_s, scan_iso);
    compute_station_merged_matrix(bundle, scan_shutter_s, scan_iso, scan.film_base_rgb(),
                                  scan.film_base_rgb() != nullptr, station_base, nullptr, row_scale);
  }
  auto apply_station = [&](float e, float g, float b) {
    c.station_params = std::array<float, 3>{e, g, b};
    negicc::candidate_matrix(station_base, e, g, b, c.merged_matrix);
    c.exposure_comp = (float)(row_scale[0] * (double)e);
    c.gain_g = (float)(row_scale[1] / row_scale[0] * (double)g);
    c.gain_b = (float)(row_scale[2] / row_scale[0] * (double)b);
  };
  const std::vector<int> unit_fb = {1, 1, 1};

  if (s.is_bundle && !s.bundle_search) {
    // Without the search a bundle converts with the given values: prepare runs the search unless --target, -E and
    // both gains are all given.
    if (s.manual_target_idx < 0 || !s.exposure_given) {
      log_error("Internal error: a bundle conversion without the search lacks --target or -E\n");
      return 1;
    }
  } else if (!s.is_bundle) {
    if (!s.film_prof_arg.empty() && !load_film_profile(s.film_prof_arg, c.film_prof)) {
      log_error("Cannot load film profile %s\n", s.film_prof_arg.c_str());
      return 1;
    }
  }

  auto log_knobs = [&]() {
    if (!scan.has_knob_res) return;
    log_info("Knobs (brightness %+.2f, tint %+.2f, warmth %+.2f%s): grey L*=%.2f a*=%.2f b*=%.2f -> E %.4f g %.4f "
             "b %.4f\n",
             o.brightness, o.tint, o.warmth, scan.knob_res.limited ? ", limited" : "",
             scan.knob_res.grey_lab[0], scan.knob_res.grey_lab[1], scan.knob_res.grey_lab[2],
             scan.knob_res.e, scan.knob_res.g, scan.knob_res.b);
  };

  if (scan.has_auto_res) {
    const ParamSearchResult& res = scan.auto_res;
    c.bundle_target_idx = res.target_idx;
    c.bundle_target_name = res.target_name;
    c.film_prof = bundle.targets[c.bundle_target_idx].film_prof;
    c.film_prof.rebind_pointers();
    // The search's E, g and b (after the curve fit's re-meter where the fit runs), moved by the knobs when
    // given, converted as the station converts them (the sidecar's cli_equivalent reproduces it).
    const ConversionParams& p = scan.params();
    const float fe = scan.has_knob_res ? scan.knob_res.e : p.e;
    const float fg = scan.has_knob_res ? scan.knob_res.g : p.g;
    const float fb = scan.has_knob_res ? scan.knob_res.b : p.b;
    apply_station(fe, fg, fb);
    if (!quiet && !(s.has_cached_sidecar && s.cached_sidecar.is_auto)) {
      log_info("Auto: %s E %.4f g %.4f b %.4f (resid %.4f, %s), %d inferences\n", res.target_name.c_str(),
             res.params.e, res.params.g, res.params.b, res.residual, to_string(res.status),
             res.inferences);
      auto ms = [](std::chrono::steady_clock::duration d) {
        return (long long)std::chrono::duration_cast<std::chrono::milliseconds>(d).count();
      };
      log_info("Timings (ms): render %lld, infer %lld, residual %lld, search %lld, total %lld\n",
             ms(res.render_time), ms(res.infer_time), ms(res.residual_time), ms(res.search_time),
             ms(res.total_time));
    }
    if (quiet) {
      // The conversion without the knobs (Scan::has_plain), for the tone stage's check (solve logs it).
    } else {
      if (scan.has_curve_params && s.curve_fit.fallback) {
        log_info("Curve fit fell back (%s): no curves; E %.4f g %.4f b %.4f on the bracket's profile\n",
                 s.curve_fit.fallback, p.e, p.g, p.b);
      } else if (scan.has_curve_params) {
        log_info("Fitted curves: E %.4f g %.4f b %.4f on the combined profile\n", p.e, p.g, p.b);
      }
      log_knobs();
      if (!s.print_id.empty()) {
        // A print is made by its own search, which takes no -E, gains or --target: its A, g and b.
        // The bracket nearest the print's final A (after the knobs, their moved A), as the sidecar records it.
        log_info("Print: A %.6g g %.9g b %.9g (E held; nearest %s)%s\n\n", s.print_a, fg, fb,
                 bundle.targets[nearest_bracket(s.print_cont.a_mid, s.print_a)].name.c_str(),
                 scan.has_knob_res ? ", moved by the knobs" : "");
      } else {
        log_info("Solved: -E %.9g --gain_g %.9g --gain_b %.9g --target %d\n\n", fe, fg, fb, c.bundle_target_idx);
      }
    }
  } else if (s.use_dino) {
    // The single-bracket solver, on an ICC profile (a bundle's search is the bundle search).
    if (!c.film_prof.data.has_profile) {
      log_error("The parameter search requires a film profile to evaluate intent losses.\n");
      return 1;
    }

    SolverConfig cfg;
    cfg.knee = c.knee;
    cfg.prof = &c.film_prof.data;

    const int max_iters = o.dino_iters;
    const IntentGains user_gains{c.exposure_comp, c.gain_g, c.gain_b};

    // The base E, g, b: a previous run's (<output>.json, with the knobs) or the solver's absolute ones.
    float base_e = 1.0f, base_g = 1.0f, base_b = 1.0f;
    if (s.has_cached_sidecar && !s.cached_sidecar.is_auto) {
      base_e = s.cached_sidecar.base_e;
      base_g = s.cached_sidecar.base_g;
      base_b = s.cached_sidecar.base_b;
    } else {
      // TODO: Run `solve_dinov3_intent` on a half-size view of the frame instead of the full-resolution `scan.rgb3`
      // buffer once single-target solver baselines are updated.
      const bool solve_ok = scan.cfa
          ? solve_dinov3_intent(s.engine, cfg, c.merged_matrix,
                                negicc::RgbView::from_interleaved_rgb(
                                    scan.rgb3.data(), proc->imgdata.sizes.iwidth, proc->imgdata.sizes.iheight),
                                user_gains, c.pin_mask, max_iters, c.dino_res)
          : solve_dinov3_intent(s.engine, cfg, c.merged_matrix, (const uint16_t (*)[4])proc->imgdata.image,
                                proc->imgdata.sizes.iwidth, proc->imgdata.sizes.iheight,
                                user_gains, c.pin_mask, max_iters, c.dino_res);
      if (!solve_ok) {
        log_error("DINOv3 intent solver failed.\n");
        return 1;
      }


      std::string pins_str = "none";
      if (c.pin_mask != 0) {
        pins_str = "";
        if (c.pin_mask & PIN_E) pins_str += "E ";
        if (c.pin_mask & PIN_G) pins_str += "g ";
        if (c.pin_mask & PIN_B) pins_str += "b";
        if (!pins_str.empty() && pins_str.back() == ' ') pins_str.pop_back();
      }
      log_info("\nDINOv3 solver: grid %dx%d (%dx%d), backend %s, E_c %.3f, bounds [%.3f, %.3f], max iters %d, "
               "pins %s\n",
             c.dino_res.grid_w, c.dino_res.grid_h, c.dino_res.target_w, c.dino_res.target_h,
             s.engine.backend_name(), c.dino_res.e_center, c.dino_res.bounds_lo, c.dino_res.bounds_hi,
             max_iters, pins_str.c_str());
      if (c.dino_res.anchor_clamped) {
        log_warn("ANCHOR_CLAMPED (median L* 50 not reached within E_c 2^[-4, 4])\n");
      }
      log_info(" it      E      g      b   resid    L_L    L_a    L_b  clip%%  P_clip  P_anch       J\n");
      for (const auto& it : c.dino_res.iterations) {
        if (it.residual < 0.0f) {
          log_info("  %c  %5.3f  %5.3f  %5.3f       -  %5.3f  %5.3f  %5.3f  %5.2f  %6.3f  %6.3f  %6.3f\n",
                 it.tag, it.e, it.g, it.b, it.loss_L, it.loss_a, it.loss_b, it.clip_pct,
                 it.penalty_clip, it.penalty_anchor, it.objective);
        } else {
          log_info("  %c  %5.3f  %5.3f  %5.3f  %6.3f  %5.3f  %5.3f  %5.3f  %5.2f  %6.3f  %6.3f  %6.3f\n",
                 it.tag, it.e, it.g, it.b, it.residual, it.loss_L, it.loss_a, it.loss_b, it.clip_pct,
                 it.penalty_clip, it.penalty_anchor, it.objective);
        }
      }
      log_info("Status: %s after %d inferences (best it %d, resid %.3f)\n",
             c.dino_res.status.c_str(), c.dino_res.total_inferences, c.dino_res.best_iteration,
             c.dino_res.best_residual);
      log_info("Solved (relative): E %.3f g %.3f b %.3f\n",
             c.dino_res.solved_relative.e, c.dino_res.solved_relative.g, c.dino_res.solved_relative.b);
      log_info("Solved: -E %.9g --gain_g %.9g --gain_b %.9g\n", c.dino_res.solved_absolute.e,
               c.dino_res.solved_absolute.g, c.dino_res.solved_absolute.b);
      if (c.dino_res.solved_relative.g < 0.5f || c.dino_res.solved_relative.g > 2.0f ||
          c.dino_res.solved_relative.b < 0.5f || c.dino_res.solved_relative.b > 2.0f) {
        log_warn("GAIN_RANGE (relative g or b outside [0.5, 2.0])\n");
      }
      if (c.dino_res.best_iteration >= 0 && (size_t)c.dino_res.best_iteration + 1 < c.dino_res.iterations.size()) {
        const auto& bit = c.dino_res.iterations[c.dino_res.best_iteration + 1];
        float log2_ratio = (bit.e > 0.0f) ? std::log2(bit.e) : 0.0f;
        log_info("Penalties: clip %.3f (%.2f%% %s 2.50%%), anchor %.3f (log2(E/E_c) %+.3f)\n",
               bit.penalty_clip, bit.clip_pct, bit.clip_pct <= 2.5f ? "<=" : ">", bit.penalty_anchor, log2_ratio);
      }
      log_info("Timings (ms): views %.1f, render %.1f, infer %.1f, residual %.1f, search %.1f\n\n",
             c.dino_res.timing_views_ms, c.dino_res.timing_render_ms, c.dino_res.timing_infer_ms,
             c.dino_res.timing_residual_ms, c.dino_res.timing_search_ms);
      base_e = c.dino_res.solved_absolute.e;
      base_g = c.dino_res.solved_absolute.g;
      base_b = c.dino_res.solved_absolute.b;
    }
    float final_e = base_e, final_g = base_g, final_b = base_b;
    if (o.knobs_given) {
      scan.knob_base[0] = base_e;
      scan.knob_base[1] = base_g;
      scan.knob_base[2] = base_b;
      if (!solve_grey_knobs(c.film_prof.data, base_e, base_g, base_b, o.brightness, o.tint, o.warmth, scan.knob_res)) {
        log_error("Failed to solve grey-point knobs\n");
        return 1;
      }
      scan.has_knob_res = true;
      final_e = scan.knob_res.e;
      final_g = scan.knob_res.g;
      final_b = scan.knob_res.b;
      log_knobs();
    }
    c.exposure_comp = final_e;
    c.gain_g = final_g;
    c.gain_b = final_b;
    adjust_correction_matrix(s.r_coeff, s.g_coeff, s.b_coeff, c.exposure_comp, c.gain_g, c.gain_b,
                             c.profile_film_base_rgb, unit_fb, c.merged_matrix);
  } else if (s.is_bundle) {
    c.bundle_target_idx = s.manual_target_idx;
    log_info("Selected target: %s\n", bundle.targets[c.bundle_target_idx].display_name.c_str());
    c.bundle_target_name = bundle.targets[c.bundle_target_idx].name;
    c.film_prof = bundle.targets[c.bundle_target_idx].film_prof;
    c.film_prof.rebind_pointers();
    // The given values are the station's.
    double scan_shutter_s = kDefaultScanShutterS, scan_iso = kDefaultScanIso;
    scan.scan_exposure(*proc, scan_shutter_s, scan_iso);
    if (scan.has_knob_res) {
      apply_station(scan.knob_res.e, scan.knob_res.g, scan.knob_res.b);
      log_knobs();
    } else {
      apply_station(o.exposure_comp, c.gain_g, c.gain_b);
    }
  } else if (o.knobs_given) {
    // A single ICC profile with given gains: the knobs move the given (absolute) E, g and b through that profile, as
    // they move the solver's result above.
    if (!c.film_prof.data.has_profile) {
      log_error("--brightness, --tint and --warmth need the film profile to solve the grey point\n");
      return 1;
    }
    scan.knob_base[0] = c.exposure_comp;
    scan.knob_base[1] = c.gain_g;
    scan.knob_base[2] = c.gain_b;
    if (!solve_grey_knobs(c.film_prof.data, c.exposure_comp, c.gain_g, c.gain_b, o.brightness, o.tint, o.warmth,
                          scan.knob_res)) {
      log_error("Failed to solve grey-point knobs\n");
      return 1;
    }
    scan.has_knob_res = true;
    c.exposure_comp = scan.knob_res.e;
    c.gain_g = scan.knob_res.g;
    c.gain_b = scan.knob_res.b;
    adjust_correction_matrix(s.r_coeff, s.g_coeff, s.b_coeff, c.exposure_comp, c.gain_g, c.gain_b,
                             c.profile_film_base_rgb, unit_fb, c.merged_matrix);
    log_knobs();
  }

  if (s.is_bundle && c.bundle_target_idx >= 0) {
    c.embedded_icc = bundle.targets[c.bundle_target_idx].icc_bytes;
  }
  // A print: the conversion renders the print profile at the print's mid grey A (its search's or a reused run's).
  // Given values do not apply with --print (parse_options), so every print has its search's A, g and b.
  if (s.is_bundle && c.bundle_target_idx >= 0 && !s.print_profs.empty()) {
    c.film_prof = s.print_profs[c.bundle_target_idx];
    c.film_prof.rebind_pointers();
    c.embedded_icc = s.print_iccs[c.bundle_target_idx];
    if (!std::isfinite(s.print_a) || !c.station_params) {
      log_error("Internal error: a print without its search's A, g and b\n");
      return 1;
    }
    // The print's g and b in its input curves, after the knee (dL_c = -log10(unknee(x) g_c / n0)), and the matrix at E
    // alone, so that film at the base's density never passes the knee whatever the gains: with them in the matrix a
    // gain of 1.2 put the base past the knee (DESIGN.md, "The print's exposure and its curves"). The CLF applies them
    // the same way.
    const double gains[3] = {1.0, (double)(*c.station_params)[1], (double)(*c.station_params)[2]};
    negicc::candidate_matrix(station_base, (*c.station_params)[0], 1.0f, 1.0f, c.merged_matrix);
    s.print_cont.set_curves_at(s.print_a, c.film_prof, gains);
    set_print_icc_curves(c.embedded_icc, s.print_cont.curves_at(s.print_a, gains));
  }
  // A print keeps no highlight shoulder: the paper's own shoulder rolls the highlights off to its white.
  if (s.is_bundle && c.bundle_target_idx >= 0 && c.station_params && s.print_id.empty()) {
    // The highlight roll-off of the conversion, as the bracket search measures it at its final parameters (on the
    // half-size frame), so given values (cli_equivalent) reproduce it: Auto's result and given values were measured
    // in decode.
    if (!scan.has_rolloff) {
      log_error("Internal error: the roll-off was not measured\n");
      return 1;
    }
    c.shoulder.x_hi = scan.rolloff_x_hi;
    const float q995 = scan.rolloff_q995;
    c.shoulder.has_q995 = true;
    c.shoulder.q995 = q995;
    if (c.shoulder.active()) {
      c.shoulder.source = "rolloff";
      negicc::PipelineConfig pc{};
      negicc::set_shoulder(pc, c.shoulder.x_hi);
      c.shoulder.has_knee = true;
      c.shoulder.knee = pc.shoulder_x_k;
    }
    if (!quiet) log_info("Roll-off: q995 %.3f, x_hi %.3f (sRGB output only)\n", q995, c.shoulder.x_hi);
  }
  return 0;
}

// One candidate's tone stage clip check, as convert makes it (the sRGB encoding): its sample of the image the export
// converts (tone_clip_sample, once), its shares at white and at black before the stage, the plan's curve
// (tone_plan_for_image) and the shares it counted with that curve. shares: white before, black before, white after,
// black after.
static void candidate_tone_check(const Options& o, const Setup& s, Scan& scan, const Conversion& cc, ToneCheck& t,
                                 double shares[4]) {
  LibRaw* tp = scan.proc.get();
  const uint16_t* rgb = !scan.rgb3.empty() ? scan.rgb3.data() : &tp->imgdata.image[0][0];
  const int stride = !scan.rgb3.empty() ? 3 : 4;
  const int iw = tp->imgdata.sizes.iwidth, ih = tp->imgdata.sizes.iheight;
  const negicc::PipelineConfig pc = make_pipeline_config(cc.film_prof.data, cc.knee, cc.shoulder.x_hi, ENCODE_SRGB);
  const std::vector<negicc::Rgb> sample = tone_clip_sample(pc, cc.merged_matrix, rgb, iw, ih, stride);
  t = ToneCheck{};
  t.valid = true;
  tone_clip_shares(pc, sample, nullptr, &t.white_before, &t.black_before);
  t.curve = s.tone_curve;
  double wa = 0.0, ka = 0.0;
  const ToneStagePlan& plan = s.tone_stage;
  if (plan.planned && !plan.preview.empty()) {
    t.curve = tone_plan_for_image(s.tone_plan.render, plan.pred_mean[ToneHead::kL2], plan.pred_mean[ToneHead::kL98],
                                  plan.pred_mean[ToneHead::kR9010], pc, sample, t.white_before, t.black_before,
                                  s.tone_plan.curve, s.tone_plan.targets, &t.targets, &t.share, &t.shadow_share,
                                  o.tone_fallback, &t.fell_back, &wa, &ka);
    // Shares that move nothing apply no curve (convert): the sample's shares after the stage are those before it.
    if (tone_moves_nothing(t.share, t.shadow_share)) {
      wa = t.white_before;
      ka = t.black_before;
    }
  } else {
    tone_clip_shares(pc, sample, &t.curve, &wa, &ka);
  }
  shares[0] = t.white_before;
  shares[1] = t.black_before;
  shares[2] = wa;
  shares[3] = ka;
}

// One candidate's tone stage clip check where its conversion c has the knobs and this run planned the stage
// (Scan::has_plain): made on the same candidate without the knobs (from c0, the conversion before solve_one), so that
// the curve, and the choice between the result and its shadow alternative, are those of the run without them, and the
// knobs act under the curve as on a replay of that run's record. Otherwise the check is c's own.
static bool knob_free_tone_check(const Options& o, Setup& s, Scan& scan, const Conversion& c0, const Conversion& c,
                                 ToneCheck& t, double shares[4]) {
  if (!scan.has_knob_res || !scan.has_plain) {
    candidate_tone_check(o, s, scan, c, t, shares);
    return true;
  }
  ParsedFilmProfile& prof = s.bundle.targets[c.bundle_target_idx].film_prof;
  ParsedFilmProfile knob_prof;
  if (scan.has_plain_prof) {
    knob_prof = prof;
    prof = scan.plain_prof;
    prof.rebind_pointers();
  }
  const float x_hi = scan.rolloff_x_hi, q995 = scan.rolloff_q995;
  const double print_a = s.print_a;
  scan.rolloff_x_hi = scan.plain_x_hi;
  scan.rolloff_q995 = scan.plain_q995;
  if (!s.print_id.empty()) s.print_a = scan.knob_base_a;
  scan.has_knob_res = false;
  Conversion cp = c0;
  cp.film_prof.rebind_pointers();
  const bool ok = solve_one(o, s, scan, cp, true) == 0;
  if (ok) {
    candidate_tone_check(o, s, scan, cp, t, shares);
    t.without_knobs = true;
    log_info("Tone stage check without the knobs (-E %.9g --gain_g %.9g --gain_b %.9g --target %d): the knobs act "
             "under its curve\n", cp.station_params ? (*cp.station_params)[0] : 0.0f,
             cp.station_params ? (*cp.station_params)[1] : 0.0f, cp.station_params ? (*cp.station_params)[2] : 0.0f,
             cp.bundle_target_idx);
  }
  scan.has_knob_res = true;
  s.print_a = print_a;
  scan.rolloff_x_hi = x_hi;
  scan.rolloff_q995 = q995;
  if (scan.has_plain_prof) {
    prof = knob_prof;
    prof.rebind_pointers();
  }
  return ok;
}

// solve, and with a shadow alternative (Scan::shadow_candidate) the choice between it and the search's result: the
// alternative is taken only when its shares at white and at black on the tone stage's clip check sample, before and
// after the stage, are each no higher than the result's and at least one is lower. Each candidate's sample is
// converted once; the kept one's check goes to convert (Scan::tone_check), which does not make it again.
int solve(const Options& o, Setup& s, Scan& scan, Conversion& c) {
  scan.tone_check = ToneCheck{};
  const std::shared_ptr<ShadowCandidate> bp = scan.shadow_candidate;
  scan.shadow_candidate.reset();
  // With the knobs on a run that planned the tone stage, its check is made without them (knob_free_tone_check).
  const bool tone_here = s.has_tone && o.colorspace == "srgb" && !s.density;
  if (!bp && !(tone_here && scan.has_knob_res && scan.has_plain)) return solve_one(o, s, scan, c);
  ShadowChoice& ch = scan.shadow_choice;
  const Conversion c0 = c;
  int r = solve_one(o, s, scan, c);
  if (r) return r;
  if (!bp) {
    double shares[4];
    if (!knob_free_tone_check(o, s, scan, c0, c, scan.tone_check, shares)) return 1;
    return 0;
  }
  if (!(tone_here && s.print_id.empty())) {
    ch.not_checked = "no tone stage on this conversion";
    return 0;
  }
  const double t0 = omp_get_wtime();
  ToneCheck ta, tb;
  if (!knob_free_tone_check(o, s, scan, c0, c, ta, ch.result)) return 1;
  ShadowCandidate a;
  capture_candidate(s, scan, a);
  a.prof0 = bp->result_prof0;
  a.prof0.rebind_pointers();
  switch_candidate(s, scan, a, *bp);
  Conversion cb = c0;
  cb.film_prof.rebind_pointers();
  log_info("The shadow alternative (%s), converted to compare:\n", bp->auto_res.target_name.c_str());
  const bool b_ok = solve_one(o, s, scan, cb) == 0 && knob_free_tone_check(o, s, scan, c0, cb, tb, ch.alternative);
  bool no_higher = b_ok, lower = false;
  for (int i = 0; b_ok && i < 4; ++i) {
    no_higher = no_higher && ch.alternative[i] <= ch.result[i];
    lower = lower || ch.alternative[i] < ch.result[i];
  }
  ch.checked = b_ok;
  ch.kept_alternative = no_higher && lower;
  if (ch.kept_alternative) {
    c = cb;
    c.film_prof.rebind_pointers();
    scan.tone_check = tb;
  } else {
    switch_candidate(s, scan, *bp, a);
    scan.tone_check = ta;
    if (c.station_params) {   // the conversion is the result's again, not the alternative's solved above
      log_info("Solved (the result, kept): -E %.9g --gain_g %.9g --gain_b %.9g --target %d\n",
               (*c.station_params)[0], (*c.station_params)[1], (*c.station_params)[2], c.bundle_target_idx);
    }
  }
  ch.check_ms = (omp_get_wtime() - t0) * 1000.0;
  log_info("Shadow alternative %s: %s; at white %.4f%% -> %.4f%% and at black %.4f%% -> %.4f%% (the result), "
           "%.4f%% -> %.4f%% and %.4f%% -> %.4f%% (the alternative) on the clip check's sample; %.0f ms\n",
           bp->auto_res.target_name.c_str(), ch.kept_alternative ? "taken" : "not taken", 100.0 * ch.result[0],
           100.0 * ch.result[2], 100.0 * ch.result[1], 100.0 * ch.result[3], 100.0 * ch.alternative[0],
           100.0 * ch.alternative[2], 100.0 * ch.alternative[1], 100.0 * ch.alternative[3], ch.check_ms);
  return 0;
}

int convert(const Options& o, const Setup& s, Scan& scan, Conversion& c, Backend& backend) {
  OutputSpec& out = c.out;
  if (s.density) {
    // The density output (the print part of negicc.h): the film base's merged matrix as the station builds it
    // (crosstalk correction and film base scale, the scan's exposure ratio with the bundle's own base), E = g = b = 1,
    // then the log and the measure's matrix. No knee, no film profile.
    out.encoding = ENCODE_DENSITY;
    const double t_start = omp_get_wtime();
    double scan_shutter_s = kDefaultScanShutterS, scan_iso = kDefaultScanIso;
    scan.scan_exposure(*scan.proc, scan_shutter_s, scan_iso);
    DensityOutput& d = c.density;
    compute_station_merged_matrix(s.bundle, scan_shutter_s, scan_iso, scan.film_base_rgb(),
                                  scan.film_base_rgb() != nullptr, d.merged, nullptr, nullptr);
    d.base_level = s.bundle.normalization_target / 65535.0;
    d.encoding = density_encoding(o.output_dpx, o.density_measure);
    const DensityMatrix& dm = s.bundle.density_matrix[o.density_measure];
    const RgbInput img = scan.image();
    density_encode_in_place(img.pixels, img.width, img.height, img.channels, d.merged, d.base_level, dm.m, d.encoding,
                            d.clip);
    const double px = (double)std::max<uint64_t>(1, d.clip.pixels);
    // The film base is the zero of a density file. Read from a capture or the scan's rebate it is measured; taken from
    // the thinnest film of a frame with no unexposed film in view, or from the bundle's roll, it is an estimate, and
    // every density is off by its error, differently per channel and per frame.
    // The remedy: a capture of unexposed film (--film_base) on TriLED, where the input takes one (triled_base_remedy);
    // on white light, which takes no capture, a crop that shows the rebate.
    const char* remedy = s.white_light ? "crop so that the frame shows some rebate (--roi)" : triled_base_remedy(o);
    if (!scan.film_base.found || scan.film_base.source == "bundle") {
      log_warn("the film base is the profile bundle's own, not this roll's: the densities are relative to another "
               "roll's base; %s\n", remedy);
    } else if (scan.film_base.source == "statistics") {
      log_warn("the film base was estimated from the thinnest film on this frame, which shows no rebate: the densities "
               "are too low wherever the frame has no unexposed film; %s\n", remedy);
    }
    if (scan.print_floor_applied && scan.print_floor_k > 1.0f) {
      log_warn("with --print, the density file is written against the film base raised %.3fx (the base as found: %s) "
               "to be no darker than the picture's thinnest film, as the print takes it, so that the CLF prints the "
               "picture's print; the same frame without --print is written against the base as found (the sidecar's "
               "film_base.print_floor)\n",
               scan.print_floor_k, scan.print_floor_found_source.c_str());
    }
    {
      // Much of the frame thinner than the base, or at the density floor: the film base is probably wrong.
      double low = 0.0, floor = 0.0;
      for (int k = 0; k < 3; ++k) {
        low = std::max(low, (double)d.clip.low[k] / px);
        floor = std::max(floor, (double)d.clip.floor[k] / px);
      }
      if (low > 0.05) {
        log_warn("%.1f%% of the output's pixels are thinner than the film base by more than the encoding holds. The "
                 "count is over the whole output: bare light beside the film counts too, so crop to the frame "
                 "(--roi) before reading it as the film. If the output is the frame, the film base is probably too "
                 "dark (see the sidecar's film_base)\n", 100.0 * low);
      }
      if (floor > 0.05) {
        log_warn("%.1f%% of the pixels are at the density floor (%.1f): the film base is probably too bright, or the "
                 "scan is underexposed\n", 100.0 * floor, -std::log10(kDensityMinT));
      }
    }
    log_info("Density (%s, %d bits, code = %d + %d k D, k = %.2f %.2f %.2f): clamped below 0 %.3f%% %.3f%% %.3f%%, "
             "above %d %.3f%% %.3f%% %.3f%% of the pixels (R G B)\n",
             density_measure_name(o.density_measure), d.encoding.bits, d.encoding.offset, d.encoding.scale,
             d.encoding.k[0], d.encoding.k[1], d.encoding.k[2],
             100.0 * d.clip.low[0] / px, 100.0 * d.clip.low[1] / px, 100.0 * d.clip.low[2] / px, d.encoding.max_code(),
             100.0 * d.clip.high[0] / px, 100.0 * d.clip.high[1] / px, 100.0 * d.clip.high[2] / px);
    const double t_end = omp_get_wtime();
    scan.t_full_conversion_ms = (t_end - t_start) * 1000.0;
    log_info("Processing time: %f\n", t_end - t_start);
    (void)backend;
    return 0;
  }
  if (!o.colorspace.empty()) {
    const std::string& colorspace_str = o.colorspace;
    if (colorspace_str == "srgb") {
      out.encoding = ENCODE_SRGB;
      out.attach_profile = "srgb";
      log_info("Using elle sRGB TRC as output profile\n");
    } else if (colorspace_str == "srgb-g10" || colorspace_str == "srgb-linear") {
      out.encoding = ENCODE_SRGB_LINEAR;
      out.attach_profile = "srgb-g10";
      log_info("Using elle sRGB Linear (Gamma = 1.0) as output profile\n");
    } else {
      std::string resolved_custom = resolve_profile_path(colorspace_str);
      out.custom = cmsOpenProfileFromFile(resolved_custom.c_str(), "r");
      if (!out.custom) {
        log_error("Cannot read output ICC profile: %s\n", colorspace_str.c_str());
        return 1;
      }
      out.xyz = cmsCreateXYZProfile();   // an RGB profile with a transform from PCS XYZ (prepare checked it)
      out.encoding = ENCODE_CUSTOM;
      out.attach_profile = resolved_custom;
      log_info("Reading output ICC profile: %s\n", resolved_custom.c_str());
    }
  } else if (s.has_profile) {
    out.encoding = ENCODE_NONE;
    if (!s.is_bundle) out.attach_profile = s.film_prof_arg;
  }

  const double t_start = omp_get_wtime();
  // The shared pipeline (the colour pipeline part of negicc_core.h) with the frozen shoulder: the stage every consumer
  // runs. Only the sRGB encoding applies it.
  const negicc::PipelineConfig export_pc =
      make_pipeline_config(c.film_prof.data, c.knee, c.shoulder.x_hi, out.encoding);
  // The tone stage (the tone stage part of negicc_core.h): this run's plan, or the recorded curve on a replay, applied
  // in the conversion kernel (negicc_core.h apply_tone) between the display value and the sRGB encoding. Under the
  // knobs the curve is the one without them, applied after them: on a replay the recorded curve, as recorded; on a
  // fresh run the plan checked on the conversion without the knobs (solve, knob_free_tone_check), so it equals the
  // knobs on the record of a run without them. A fixed monotone map on top of the knobbed render (zero knobs reproduce
  // the export; a brighter knob gives a brighter result), not re-solved against the knobbed render, which would pull
  // the shadow level back to the prediction and undo the knob.
  scan.tone_applied = false;
  const bool tone_here = s.has_tone && out.encoding == ENCODE_SRGB;
  LibRaw* tp = scan.proc.get();
  uint16_t* rgb = !scan.rgb3.empty() ? scan.rgb3.data() : &tp->imgdata.image[0][0];
  const int stride = !scan.rgb3.empty() ? 3 : 4;
  const ToneStagePlan& plan = s.tone_stage;
  const bool tone_plan_here = tone_here && plan.planned && !plan.preview.empty();
  const int iw = tp->imgdata.sizes.iwidth, ih = tp->imgdata.sizes.iheight;
  if (tone_here) {
    // The clip check on a sparse sample of the input through the kernel, before the one full conversion: the sample
    // is converted once up to the tone curve, and each curve tried is applied to it.
    scan.tone_curve = s.tone_curve;
    scan.tone_share = 1.0;
    scan.tone_shadow_share = 1.0;
    scan.tone_fell_back = false;
    const double t_tone_0 = omp_get_wtime();
    if (scan.tone_check.valid && !scan.tone_check.without_knobs) {
      // solve made this check already, on the same sample, choosing between the result and its shadow alternative.
      scan.tone_clip.white_before = scan.tone_check.white_before;
      scan.tone_clip.black_before = scan.tone_check.black_before;
      scan.tone_curve = scan.tone_check.curve;
      if (tone_plan_here) {
        scan.tone_targets = scan.tone_check.targets;
        scan.tone_share = scan.tone_check.share;
        scan.tone_shadow_share = scan.tone_check.shadow_share;
        scan.tone_fell_back = scan.tone_check.fell_back;
      }
    } else {
      const std::vector<negicc::Rgb> sample = tone_clip_sample(export_pc, c.merged_matrix, rgb, iw, ih, stride);
      tone_clip_shares(export_pc, sample, nullptr, &scan.tone_clip.white_before, &scan.tone_clip.black_before);
      if (scan.tone_check.valid) {
        // solve made the check without the knobs (knob_free_tone_check): its curve, under which the knobs act.
        scan.tone_curve = scan.tone_check.curve;
        if (tone_plan_here) {
          scan.tone_targets = scan.tone_check.targets;
          scan.tone_share = scan.tone_check.share;
          scan.tone_shadow_share = scan.tone_check.shadow_share;
          scan.tone_fell_back = scan.tone_check.fell_back;
        }
      } else if (tone_plan_here) {
        // This run's plan: its moves scaled where they would clip this image at either end (tone_plan_for_image).
        scan.tone_curve = tone_plan_for_image(s.tone_plan.render, plan.pred_mean[ToneHead::kL2],
                                              plan.pred_mean[ToneHead::kL98], plan.pred_mean[ToneHead::kR9010],
                                              export_pc, sample, scan.tone_clip.white_before,
                                              scan.tone_clip.black_before, s.tone_plan.curve, s.tone_plan.targets,
                                              &scan.tone_targets, &scan.tone_share, &scan.tone_shadow_share,
                                              o.tone_fallback, &scan.tone_fell_back);
      }
    }
    const double t_tone_1 = omp_get_wtime();
    const ToneCurve& q = scan.tone_curve;
    // A plan whose kept shares move nothing applies no curve: the conversion without the stage (tone_moves_nothing).
    scan.tone_moved_nothing = tone_plan_here && tone_moves_nothing(scan.tone_share, scan.tone_shadow_share);
    if (scan.tone_moved_nothing) {
      backend.convert(out, export_pc, c.merged_matrix, scan.image());
    } else {
      const std::vector<float> lut = tone_table(q);
      negicc::PipelineConfig tone_pc = export_pc;
      tone_pc.tone.lut = lut.data();
      tone_pc.tone.n = kToneTableSize;
      backend.convert(out, tone_pc, c.merged_matrix, scan.image());
    }
    const double t_tone_2 = omp_get_wtime();
    // The shares after the stage on every pixel of the inner crop, as the clip check counts them.
    const negicc::InnerCrop tic = negicc::compute_inner_crop(iw, ih, kToneClipCrop);
    long long wa = 0, ka = 0;
#pragma omp parallel for schedule(static) reduction(+ : wa, ka)
    for (int y = tic.y0; y < tic.y0 + tic.h; ++y) {
      for (int x = tic.x0; x < tic.x0 + tic.w; ++x) {
        const uint16_t* px = rgb + ((size_t)y * iw + x) * stride;
        wa += (px[0] == 65535 || px[1] == 65535 || px[2] == 65535);
        ka += (px[0] == 0 || px[1] == 0 || px[2] == 0);
      }
    }
    const long long tn = (long long)tic.w * tic.h;
    if (tn > 0) {
      scan.tone_clip.white_after = (double)wa / tn;
      scan.tone_clip.black_after = (double)ka / tn;
    }
    scan.tone_applied = !scan.tone_moved_nothing;
    if (scan.tone_moved_nothing)
      log_info("Tone stage: highlight and shadow shares 0, so no curve applied; inner crop at white %.4f%% -> %.4f%%, "
               "at black %.4f%% -> %.4f%%; %.0f ms checking the clipping, %.0f ms converting\n",
               100.0 * scan.tone_clip.white_before, 100.0 * scan.tone_clip.white_after,
               100.0 * scan.tone_clip.black_before, 100.0 * scan.tone_clip.black_after, 1000.0 * (t_tone_1 - t_tone_0),
               1000.0 * (t_tone_2 - t_tone_1));
    else
      log_info("Tone stage: black %.3f white %.3f gamma %.4f contrast %.4f (highlight share %.3f); inner crop at "
               "white %.4f%% -> %.4f%%, at black %.4f%% -> %.4f%%; %.0f ms checking the clipping, %.0f ms converting "
               "with the curve\n",
               q.black, q.white, q.gamma, q.contrast, scan.tone_share, 100.0 * scan.tone_clip.white_before,
               100.0 * scan.tone_clip.white_after, 100.0 * scan.tone_clip.black_before,
               100.0 * scan.tone_clip.black_after, 1000.0 * (t_tone_1 - t_tone_0), 1000.0 * (t_tone_2 - t_tone_1));
  } else {
    backend.convert(out, export_pc, c.merged_matrix, scan.image());
  }
  scan.full_size_conversion = backend.convert_ran;
  if (out.encoding == ENCODE_CUSTOM) {
    cmsCloseProfile(out.xyz);
    cmsCloseProfile(out.custom);
    out.xyz = out.custom = nullptr;
  }
  const double t_end = omp_get_wtime();
  scan.t_full_conversion_ms = (t_end - t_start) * 1000.0;
  log_info("Processing time: %f\n", t_end - t_start);
  return 0;
}

// What the conversion used, logged once per conversion as a block and written to the sidecar as "used", in the
// pipeline's order: the profile (a bundle: its key, where it was read and the camera models it lists), the camera, the
// decode, the flat field, the crop, the crosstalk correction, the film base, and the ICC profiles the picture renders
// through (the bracket's, or a print's). The strings from the input and the command line (the camera, paths, names
// taken from file names) need not be UTF-8: the block and "used" both carry them as the sidecar records them, each
// byte that is not UTF-8 as U+FFFD (utf8_replaced). The bundle's own strings are read as JSON and are UTF-8.
static nlohmann::ordered_json conversion_used(const Options& o, const Setup& s, const Scan& scan, const Conversion& c) {
  using nlohmann::ordered_json;
  const ProfileBundle& bundle = s.bundle;
  ordered_json u;
  log_info("Used:\n");
  const std::string camera_make = utf8_replaced(scan.camera_make), camera_model = utf8_replaced(scan.camera_model);
  const std::string bundle_key = utf8_replaced(bundle.key), bundle_path = utf8_replaced(bundle.path);

  // The camera: the one the bundle records (camera_name, as stored) and this scan's (make and model); a narrow-band
  // bundle also lists the models its crosstalk matrix holds for, compared with the scan's model (decode). A bundle
  // without a matrix (white light) is not compared.
  std::string scan_camera = camera_model;
  if (!camera_make.empty() && camera_model.rfind(camera_make, 0) != 0)
    scan_camera = camera_make + (camera_model.empty() ? "" : " " + camera_model);
  u["camera"] = {{"scan", scan_camera.empty() ? ordered_json(nullptr) : ordered_json(scan_camera)},
                 {"scan_model", camera_model.empty() ? ordered_json(nullptr) : ordered_json(camera_model)},
                 {"bundle", s.is_bundle ? ordered_json(bundle.camera_name) : ordered_json(nullptr)}};
  if (s.is_bundle) {
    const bool built_in = bundle.path.rfind("[built-in] ", 0) == 0;
    u["profile_bundle"] = {{"key", bundle_key},
                           {"path", bundle_path},
                           {"built_in", built_in},
                           {"camera_models", bundle.has_camera_models ? ordered_json(bundle.camera_models)
                                                                      : ordered_json(nullptr)}};
    log_info("  Profile bundle: %s, %s\n", bundle_key.c_str(), built_in ? "built in" : ("from " + bundle_path).c_str());
  } else {
    u["profile_bundle"] = nullptr;
    log_info("  Profile bundle: none%s\n", s.film_prof_arg.empty() ? "" : " (an ICC profile)");
  }
  log_info("  Camera: %s%s\n", scan_camera.empty() ? "the scan states none" : ("this scan's " + scan_camera).c_str(),
           s.is_bundle ? ("; the bundle records " + bundle.camera_name).c_str() : "");
  if (s.is_bundle && !s.white_light) {
    std::string models;
    for (const std::string& m : bundle.camera_models) models += (models.empty() ? "" : ", ") + m;
    u["camera"]["compared"] = scan.camera_compared;
    u["camera"]["listed"] = scan.camera_compared ? ordered_json(scan.camera_listed) : ordered_json(nullptr);
    log_info("  Camera models the crosstalk matrix holds for: %s; %s\n",
             !bundle.has_camera_models ? "no list (a bundle from before camera_models)"
             : models.empty()          ? "none"
                                       : models.c_str(),
             !bundle.has_camera_models    ? "not compared, the bundle's correction applies"
             : camera_model.empty()       ? "the camera is not stated by the input: not compared, the bundle's "
                                            "correction applies"
             : scan.camera_listed         ? ("this scan's model " + camera_model + " is on the list").c_str()
                                          : ("this scan's model " + camera_model + " is not on the list").c_str());
  } else {
    u["camera"]["compared"] = false;
    u["camera"]["listed"] = nullptr;
  }

  std::string decode, decode_text;
  if (o.input_mode == InputMode::kRgbFile) {
    decode = s.camera_rgb_input ? "camera_rgb" : "rec2020";
    decode_text = s.camera_rgb_input ? "a TIFF of linear camera RGB" : "an RGB file converted to linear Rec.2020";
  } else if (o.input_mode == InputMode::kThreeShot) {
    decode = "camera_rgb";
    decode_text = "camera RGB of three captures, one channel from each";
  } else if (o.files.size() == 4) {
    decode = "camera_rgb";
    decode_text = "camera RGB of the pixel shift's four captures, merged";
  } else if (s.raw_decode == RawDecode::kCameraRgb) {
    decode = "camera_rgb";
    decode_text = "camera RGB (black subtracted, no white balance)";
  } else if (s.raw_decode == RawDecode::kWhiteLight) {
    decode = "white_light_rec2020";
    decode_text = "LibRaw's white-light decode to linear Rec.2020";
  } else {
    decode = "rec2020";
    decode_text = "LibRaw's decode to linear Rec.2020";
  }
  u["decode"] = {{"space", decode}, {"input", scan.input_source}};
  log_info("  Decode: %s; input %s\n", decode_text.c_str(), scan.input_source.c_str());
  // Where the full-size steps ran: on the device where make_backend allows it and one runs this build's kernels.
  u["full_size"] = {{"decode", scan.full_size_decode}, {"conversion", scan.full_size_conversion}};
  log_info("  Full-size steps: decode on the %s, conversion on the %s\n", scan.full_size_decode,
           scan.full_size_conversion);

  if (o.flat.empty()) {
    u["flat_field"] = nullptr;
    log_info("  Flat field: none\n");
  } else {
    // The id is the flat field's record's, else its folder's name.
    const std::string flat = utf8_replaced(o.flat), id = utf8_replaced(s.flat_field ? s.flat_field->id() : "");
    u["flat_field"] = {{"path", flat}, {"id", id}};
    log_info("  Flat field: %s (id %s)\n", flat.c_str(), id.empty() ? "none recorded" : id.c_str());
  }

  // The crop in sensor pixels: --roi (given, or --roi auto's), else a single RAW's or three captures' inset crop
  // unless --no_crop, else the whole image; clamped to the image as the decode clamps it.
  int crop[4] = {0, 0, scan.orig_w, scan.orig_h};
  std::string crop_source = "whole image";
  const bool inset_applies = !o.no_crop && scan.has_inset &&
                             (o.input_mode == InputMode::kThreeShot ||
                              (o.files.size() == 1 &&
                               (o.input_mode == InputMode::kRaw || o.input_mode == InputMode::kLinearDng)));
  if (scan.has_roi) {
    std::copy(scan.roi, scan.roi + 4, crop);
    crop_source = !o.roi_auto ? "given" : scan.frame_det.conf < kLowFrameConfidence ? "whole image (--roi auto found "
                                                                                      "no frame)"
                                                                                    : "detected";
  } else if (inset_applies) {
    std::copy(scan.inset, scan.inset + 4, crop);
    crop_source = "the RAW's inset crop";
  }
  crop[2] = std::min(crop[2], scan.orig_w - crop[0]);
  crop[3] = std::min(crop[3], scan.orig_h - crop[1]);
  u["crop"] = {{"region", {crop[0], crop[1], crop[2], crop[3]}}, {"source", crop_source}};
  log_info("  Crop: x %d y %d, %dx%d sensor pixels, %s\n", crop[0], crop[1], crop[2], crop[3], crop_source.c_str());

  if (!s.has_crosstalk) {
    const char* why = s.white_light ? "not applicable (white-light decode to linear Rec.2020)"
                                    : "none (no TriLED bundle and no -r, -g or -b)";
    u["crosstalk"] = {{"matrix", nullptr}, {"rows", nullptr}, {"off", why}};
    log_info("  Crosstalk correction: %s\n", why);
  } else {
    double m[9];
    const std::vector<float>* rows[3] = {&s.r_coeff, &s.g_coeff, &s.b_coeff};
    for (int i = 0; i < 9; ++i) m[i] = s.is_bundle ? bundle.crosstalk_matrix_d[i] : (double)(*rows[i / 3])[i % 3];
    ordered_json mj = ordered_json::array(), rj = ordered_json::array();
    for (int i = 0; i < 9; ++i) mj.push_back(m[i]);
    for (int r = 0; r < 3; ++r) rj.push_back(s.crosstalk_row_source[r]);
    std::string off = utf8_replaced(s.crosstalk_off);   // it can name the scan's camera
    if (off.empty() && o.input_mode == InputMode::kThreeShot && s.is_bundle)
      off = "three captures, one per light, have no crosstalk between the lights";
    u["crosstalk"] = {{"matrix", mj}, {"rows", rj}, {"off", off.empty() ? ordered_json(nullptr) : ordered_json(off)}};
    const std::string* src = s.crosstalk_row_source;
    std::string from;
    if (src[0] == src[1] && src[1] == src[2]) {
      from = src[0] == "bundle" ? "the bundle's" : src[0] == "given" ? "given (-r, -g, -b)" : "the identity";
    } else {
      from = "R " + src[0] + ", G " + src[1] + ", B " + src[2];
    }
    if (!off.empty()) from += (s.crosstalk_off.empty() ? ": " : "; the bundle's is off: ") + off;
    log_info("  Crosstalk correction: %s\n    [%.9g %.9g %.9g; %.9g %.9g %.9g; %.9g %.9g %.9g]\n", from.c_str(), m[0],
             m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8]);
  }

  if (!s.is_bundle) {
    u["film_base"] = nullptr;
    log_info("  Film base: none (no profile bundle)\n");
  } else {
    const bool found = scan.film_base.found;
    const double* fb = found ? scan.film_base.rgb : bundle.film_base_avg_d;
    const std::string src = found ? scan.film_base.source : "bundle";
    u["film_base"] = {{"rgb", {fb[0], fb[1], fb[2]}}, {"source", src}};
    log_info("  Film base: R=%.1f G=%.1f B=%.1f (%s%s)\n", fb[0], fb[1], fb[2], src.c_str(),
             found ? "" : ", at the bundle's own exposure");
  }

  ordered_json bracket = nullptr, print = nullptr;
  const bool has_target = s.is_bundle && c.bundle_target_idx >= 0 && c.bundle_target_idx < (int)bundle.targets.size();
  if (!s.has_profile) {
    log_info("  Profile: none\n");
  } else if (!s.is_bundle) {
    const std::string icc = utf8_replaced(s.film_prof_arg);
    bracket = {{"icc", icc}};
    log_info("  ICC profile: %s\n", icc.c_str());
  } else if (s.density) {
    log_info("  Bracket ICC: none (a density output, -P %s, through the bundle's density matrix)\n",
             utf8_replaced(o.colorspace).c_str());
    if (!o.prints.empty()) {
      std::string list;
      ordered_json clfs = ordered_json::array();
      for (const std::string& p : o.prints) {
        list += (list.empty() ? "" : ", ") + utf8_replaced(p);
        clfs.push_back(utf8_replaced(p));
      }
      print = {{"clfs", clfs}};
      log_info("  Prints: a CLF for each of %s\n", list.c_str());
    }
  } else if (has_target) {
    const BundleTarget& t = bundle.targets[c.bundle_target_idx];
    const std::string file = t.icc_file.empty() ? "inline in the bundle" : t.icc_file;
    if (s.print_id.empty()) {
      bracket = {{"target", t.name}, {"icc", file}};
      log_info("  Bracket: %s, ICC %s\n", t.name.c_str(), file.c_str());
    } else {
      bracket = {{"target", t.name}, {"icc", nullptr}};
      log_info("  Bracket: %s (the print's; its chart ICC %s is not used)\n", t.name.c_str(), file.c_str());
    }
  }
  if (!s.print_id.empty() && !s.density) {
    std::string icc;
    if (s.print_from_bundle) {
      for (const BundlePrint& p : bundle.prints)
        if (p.id == s.print_id) icc = p.icc_file.empty() ? "inline in the bundle" : p.icc_file;
    }
    const std::string id = utf8_replaced(s.print_id), file = utf8_replaced(s.print_file);
    print = {{"id", id},
             {"icc", s.print_from_bundle ? ordered_json(icc) : ordered_json(nullptr)},
             {"computed_from", s.print_from_bundle ? ordered_json(nullptr) : ordered_json(file)}};
    log_info("  Print ICC: %s (%s), %s\n", id.c_str(), utf8_replaced(s.print_name).c_str(),
             s.print_from_bundle ? ("the bundle's " + icc).c_str() : ("computed by neg_process from " + file).c_str());
  }
  u["bracket"] = bracket;
  u["print"] = print;
  return u;
}

int write(const Options& o, const Setup& s, Scan& scan, Conversion& c) {
  LibRaw* proc = scan.proc.get();
  const std::string& attach_profile = c.out.attach_profile;
  const OutputEncoding encoding = c.out.encoding;
  const int out_w = proc->imgdata.sizes.iwidth, out_h = proc->imgdata.sizes.iheight;

  const nlohmann::ordered_json used = conversion_used(o, s, scan, c);

  const double t_tiff_0 = omp_get_wtime();
  int ret = 0;
  std::string density_json;
  if (s.density) {
    // The density file and its metadata (the print part of negicc.h): the same record in the file and in the sidecar.
    DensityRecord rec;
    rec.measure = o.density_measure;
    rec.encoding = c.density.encoding;
    rec.container = o.output_dpx ? "dpx" : "tiff";
    rec.bundle_key = s.bundle.key;
    const double* fb = scan.film_base_rgb() ? scan.film_base_rgb() : s.bundle.film_base_avg_d;
    for (int k = 0; k < 3; ++k) rec.film_base_rgb[k] = fb[k];
    rec.film_base_source = scan.film_base.found ? scan.film_base.source : "bundle";
    rec.matrix = &s.bundle.density_matrix[o.density_measure];
    rec.bundle = &s.bundle;
    rec.clip = &c.density.clip;
    if (c.station_params) {
      rec.has_balance = true;
      rec.balance_e = (*c.station_params)[0];
      rec.balance_g = (*c.station_params)[1];
      rec.balance_b = (*c.station_params)[2];
      rec.balance_target = c.bundle_target_name;
    }
    rec.print_search = s.density_print_search;
    rec.tool_version = std::string("neg_process ") + neg_process_version();
    // The prints of the file (the print part of negicc.h), for the print materials --print names: how the frame
    // prints on each, recorded in the metadata, and the CLFs that go beside it. Without --print there are none.
    const DensityPrints prints = density_prints(rec, o.output, o.prints);
    // A print asked for and not made fails the run, as on a picture output (and writes nothing, below).
    if (!prints.error.empty()) log_error("--print: %s\n", prints.error.c_str());
    rec.print_json = prints.metadata_json;
    density_json = density_metadata_json(rec);
    DensityFileInfo info;
    info.make = proc->imgdata.idata.make;
    info.model = proc->imgdata.idata.model;
    info.software = rec.tool_version;
    info.timestamp = (long long)proc->imgdata.other.timestamp;
    const RgbInput img = scan.image();
    // The CLFs first: one that cannot be written stops the run before the density file exists, and a density file
    // that cannot be written takes its CLFs with it. Nothing is left half done.
    ret = prints.error.empty() ? write_print_clfs(rec, prints) : 1;
    if (ret == 0) {
      log_info("Writing %s '%s'\n", o.output_dpx ? "DPX" : "TIFF", o.output.c_str());
      ret = o.output_dpx ? write_density_dpx(o.output, img.pixels, img.width, img.height, img.channels, density_json,
                                             c.density.encoding, o.density_measure, info)
                         : write_density_tiff(o.output, img.pixels, img.width, img.height, img.channels, density_json,
                                              info);
      if (ret != 0) remove_print_clfs(prints);
    }
  } else {
    log_info("Writing TIFF '%s'\n", o.output.c_str());
    ret = write_tiff(proc, attach_profile, o.output, s.is_bundle ? c.embedded_icc : std::vector<uint8_t>{},
                     scan.rgb3.empty() ? nullptr : scan.rgb3.data());
  }
  scan.t_tiff_write_ms = (omp_get_wtime() - t_tiff_0) * 1000.0;

  if (ret != 0 || o.no_metadata) {
    unlink((o.output + ".json").c_str());
    return ret;
  }

  std::string cs_name = "camera-linear";
  if (encoding == ENCODE_SRGB) {
    cs_name = "srgb";
  } else if (encoding == ENCODE_SRGB_LINEAR) {
    cs_name = "srgb-linear";
  } else if (encoding == ENCODE_CUSTOM) {
    cs_name = attach_profile;
  } else if (encoding == ENCODE_NONE) {
    cs_name = attach_profile.empty() ? "camera-linear" : attach_profile;
  } else if (encoding == ENCODE_DENSITY) {
    cs_name = o.colorspace;
  }

  std::string roi_source = "none";
  if (o.roi_auto) {
    roi_source = (scan.frame_det.conf < kLowFrameConfidence) ? "auto_fallback" : "auto";
  } else if (scan.has_roi) {
    roi_source = "cli";
  }

  // A bundle conversion takes the film base read from the scan (Scan::film_base), else the bundle's.
  const bool film_base_applied = s.is_bundle && scan.film_base.found;

  Sidecar sc;
  sc.output_path = o.output;
  sc.argc = o.argc;
  sc.argv = o.argv;
  sc.proc = proc;
  sc.files = o.files;
  sc.file_fingerprints = &s.input_fingerprints;
  sc.orig_w = scan.orig_w;
  sc.orig_h = scan.orig_h;
  sc.has_roi = scan.has_roi;
  sc.roi = scan.roi;
  sc.roi_source = roi_source;
  sc.frame_det = o.roi_auto ? &scan.frame_det : nullptr;
  // The format the base detection used, given or --roi auto's default, as the frame (--roi) is recorded given or found:
  // the replay reads the base around the same format, and its own replay command is the same.
  if (scan.base_det_format != FILM_FORMAT_AUTO) sc.film_format = film_format_name(scan.base_det_format);
  sc.rot_cw = scan.rot_cw;
  sc.hflip = scan.hflip;
  sc.vflip = scan.vflip;
  sc.out_w = out_w;
  sc.out_h = out_h;
  sc.film_base_applied = film_base_applied;
  sc.film_base_rgb.assign(c.sidecar_film_base_rgb.begin(), c.sidecar_film_base_rgb.end());
  sc.profile_film_base_rgb = c.sidecar_profile_film_base_rgb;
  sc.film_base_source = film_base_applied ? scan.film_base.source : c.film_base_source;
  sc.print_floor_applied = scan.print_floor_applied;
  sc.print_floor_found_source = scan.print_floor_found_source;
  sc.print_floor_k = scan.print_floor_k;
  sc.knob_base_a = scan.knob_base_a;
  sc.print_floor_frame = scan.print_floor_frame;
  sc.print_floor_frame_conf = scan.print_floor_frame_conf;
  for (int k = 0; k < 3; ++k) sc.print_floor_found_rgb[k] = scan.print_floor_found_rgb[k];
  sc.film_base_detection = s.is_bundle ? &scan.film_base : nullptr;
  sc.film_base_capture_json = scan.base_capture_json;
  sc.density_json = density_json;
  // As the sidecar's writer writes it: a byte that is not UTF-8 as U+FFFD.
  sc.used_json = used.dump(-1, ' ', false, nlohmann::ordered_json::error_handler_t::replace);
  sc.density_fit_off = s.density && s.white_light && o.prints.empty() && o.fit_curves == Options::kFitCurvesOff;
  if (s.density) sc.density_prints = o.prints;
  sc.print_id = s.print_id;
  sc.print_name = s.print_name;
  sc.print_file = s.print_file;
  sc.print_file_sha256 = s.print_file_sha256;
  if (s.is_bundle) sc.bundle_files = bundle_side_files(s.bundle);
  sc.print_from_bundle = s.print_from_bundle;
  std::string print_bracket_name;   // a picture print's bracket as recorded: nearest its final A
  if (!s.print_profs.empty()) {
    sc.print_a = s.print_a;
    for (int c = 0; c < 3; ++c) sc.print_paper_xyz[c] = s.print_paper_xyz[c];
    // The recorded bracket and its A_mid: the one nearest the final A (after the knobs, their moved A), as the search
    // names the one nearest its own. The picture renders through the search's bracket's print ICC either way.
    if (c.bundle_target_idx >= 0 && !s.print_cont.a_mid.empty()) {
      const int nearest = nearest_bracket(s.print_cont.a_mid, s.print_a);
      sc.print_bracket_a_mid = s.print_cont.a_mid[nearest];
      print_bracket_name = s.bundle.targets[nearest].name;
    }
    print_tilt_at(s.bundle, s.print_a, sc.print_tilt);   // a picture print always has its search's A (solve)
    if (s.print_searched) {
      sc.print_searched = true;
      sc.print_a0 = s.print_res.a0;
      sc.print_target_l = s.print_res.target_mean_l;
      sc.print_steps = s.print_res.steps;
      sc.print_converged = s.print_res.converged;
      sc.print_above_knee = s.print_res.above_knee;
      for (int c = 0; c < 3; ++c)
        sc.print_past_knee[c] = s.print_res.past_knee[c], sc.print_past_cut[c] = s.print_res.past_cut[c];
      for (int c = 0; c < 3; ++c) sc.print_above_white[c] = s.print_res.above_white[c];
      for (int c = 0; c < 3; ++c) sc.print_at_white[c] = s.print_res.at_white[c];
      sc.print_a0_at_end = s.print_res.a0_at_range_end;
      for (int c = 0; c < 3; ++c) sc.print_last_move[c] = s.print_res.last_move[c];
      sc.print_stopped_by = s.print_res.stopped_by;
    }
  }
  sc.balance_gains = s.white_light ? scan.balance_gains : nullptr;
  sc.profile_path = s.is_bundle ? s.bundle.path : s.film_prof_arg;
  sc.is_bundle = s.is_bundle;
  sc.bundle_target_name = print_bracket_name.empty() ? c.bundle_target_name : print_bracket_name;
  sc.bundle_target_idx = c.bundle_target_idx;
  sc.input_space = s.bundle.input_space;
  sc.merged_matrix = c.merged_matrix;
  sc.exposure_comp = c.exposure_comp;
  sc.gain_g = c.gain_g;
  sc.gain_b = c.gain_b;
  sc.station_params = c.station_params ? c.station_params->data() : nullptr;
  sc.pin_mask = c.pin_mask;
  sc.knee = c.knee;
  sc.shoulder = c.shoulder;
  if (encoding != ENCODE_SRGB && sc.shoulder.active()) {
    // Only the sRGB output applies the roll-off: record it as off (keeping the measured 99.5% point).
    sc.shoulder.x_hi = 1.0f;
    sc.shoulder.source = "off";
    sc.shoulder.has_knee = false;
  }
  sc.dino = s.use_dino && !scan.has_auto_res && !s.has_cached_sidecar ? &c.dino_res : nullptr;
  sc.search_renderer = dynamic_cast<const GpuRenderer*>(s.renderer.get())       ? "gpu"
                       : dynamic_cast<const CompareRenderer*>(s.renderer.get()) ? "cpu, compared with the gpu"
                                                                                : "cpu";
  sc.dino_model = s.dino_path;
  sc.dino_backend = s.has_cached_sidecar ? s.cached_sidecar.dino_backend
                                         : (s.use_dino ? std::string(s.engine.backend_used()) : o.dino_backend);
  sc.dino_arg = o.dino_arg;
  sc.dino_iters_given = o.dino_iters_given;
  if (o.dino_backend != "auto") sc.dino_backend_arg = o.dino_backend;
  sc.dino_iters = o.dino_iters;
  sc.auto_res = scan.has_auto_res && !s.has_cached_sidecar ? &scan.auto_res : nullptr;
  if (sc.auto_res && scan.shadow_search.ran) {
    // The search's shadow alternative (ParamSearchResult::shadow) and the choice (solve): each screened bracket's
    // shares in the clip pass, the bracket it chose and why there was none, and the two candidates' shares on the tone
    // stage's clip check sample.
    const ShadowAlternative& sa = scan.shadow_search;
    const ShadowChoice& ch = scan.shadow_choice;
    nlohmann::ordered_json j, rows = nlohmann::ordered_json::array();
    for (const ShadowBracketRow& r : sa.rows)
      rows.push_back({{"target_idx", r.target_idx}, {"white_pct", (double)(r.white)},
                      {"black_pct", (double)(r.black)}});
    j["clip_pass"] = rows;
    j["result_white_pct"] = (double)(sa.result_white);
    j["result_black_pct"] = (double)(sa.result_black);
    j["bracket"] = sa.picked >= 0 ? nlohmann::ordered_json(sa.picked) : nlohmann::ordered_json(nullptr);
    j["none"] = sa.none ? nlohmann::ordered_json(sa.none) : nlohmann::ordered_json(nullptr);
    j["chosen_within_allowance"] = sa.chosen_within_allowance;
    if (sa.result) {
      const ParamSearchResult& b = *sa.result;
      j["alternative"] = {{"target_idx", b.target_idx}, {"e", (double)(b.params.e)}, {"g", (double)(b.params.g)},
                          {"b", (double)(b.params.b)}, {"residual", (double)(b.residual)},
                          {"reused_tournament_run", sa.reused_run}};
      auto shares = [](const double* v) {
        return nlohmann::ordered_json{{"white_before", (double)(v[0])}, {"black_before", (double)(v[1])},
                                      {"white_after", (double)(v[2])}, {"black_after", (double)(v[3])}};
      };
      j["checked"] = ch.checked;
      if (ch.checked) {
        j["result_sample"] = shares(ch.result);
        j["alternative_sample"] = shares(ch.alternative);
      } else {
        j["not_checked"] = ch.not_checked ? nlohmann::ordered_json(ch.not_checked) : nlohmann::ordered_json(nullptr);
      }
      j["kept"] = ch.kept_alternative ? "alternative" : "result";
    }
    j["inferences"] = sa.inferences;
    j["time_ms"] = {{"search_step", (double)(sa.ms)}, {"stages", (double)(ch.stages_ms)},
                    {"check", (double)(ch.check_ms)}};
    sc.shadow_json_str = j.dump();
  }
  if (s.has_cached_sidecar) {
    // The previous run's search records, its intent field and its curves' record carry over unchanged.
    if (s.cached_sidecar.is_auto) {
      sc.cached_auto_json_str = s.cached_sidecar.auto_json_str;
    } else {
      sc.cached_dino_json_str = s.cached_sidecar.dino_json_str;
      sc.cached_dino_views_ms = s.cached_sidecar.t_dino_views_ms;
      sc.cached_dino_render_ms = s.cached_sidecar.t_dino_render_ms;
      sc.cached_dino_infer_ms = s.cached_sidecar.t_dino_infer_ms;
      sc.cached_dino_search_ms = s.cached_sidecar.t_dino_search_ms;
    }
    sc.cached_intent_field_json_str = s.cached_sidecar.intent_field_json_str;
    sc.cached_heads_json_str = s.cached_sidecar.heads_json_str;
    sc.cached_input_curves_json_str = s.cached_sidecar.input_curves_json_str;
    if (!s.print_profs.empty() && std::isfinite(s.print_a))
      sc.cached_print_search_json_str = s.cached_sidecar.print_search_json_str;
  }
  if (scan.has_knob_res) {
    sc.has_knobs = true;
    sc.brightness = o.brightness;
    sc.tint = o.tint;
    sc.warmth = o.warmth;
    for (int i = 0; i < 3; ++i) sc.knob_base[i] = scan.knob_base[i];
    sc.knob_res = scan.knob_res;
  } else if (s.density && o.knobs_given && !o.prints.empty()) {
    sc.brightness = o.brightness;
    sc.tint = o.tint;
    sc.warmth = o.warmth;
  }
  sc.auto_frame_half = scan.auto_frame_half;
  sc.colorspace = cs_name;
  sc.t_raw_decode_ms = scan.t_raw_decode_ms;
  sc.t_frame_det_ms = scan.t_frame_det_ms;
  sc.t_full_conversion_ms = scan.t_full_conversion_ms;
  sc.t_tiff_write_ms = scan.t_tiff_write_ms;
  sc.t_auto_ms = scan.t_auto_ms;
  sc.t_analysis_ms = scan.t_analysis_ms;
  for (int i = 0; i < 3; ++i) {
    sc.head_path[i] = s.head_path[i];
    sc.head_fp[i] = s.head_fp[i];
  }
  sc.replay_source = s.replay_source;
  sc.tone_curve = scan.tone_applied ? &scan.tone_curve
                 : scan.tone_moved_nothing ? nullptr
                 : s.has_tone              ? &s.tone_curve
                                           : nullptr;
  sc.tone_targets = scan.tone_applied || scan.tone_moved_nothing ? &scan.tone_targets : nullptr;
  sc.tone_moved_nothing = scan.tone_moved_nothing;
  sc.tone_share = scan.tone_share;
  sc.tone_shadow_share = scan.tone_shadow_share;
  // The rule that chose the curve where no share of the moves held both ends (Options::tone_fallback).
  if (scan.tone_fell_back)
    sc.tone_fallback = o.tone_fallback == kToneFallbackShadowsFirst      ? "shadows_first"
                       : o.tone_fallback == kToneFallbackHighlightsFirst ? "highlights_first"
                                                                         : "least_total";
  sc.tone_applied = scan.tone_applied;
  sc.tone_clip = &scan.tone_clip;
  if (!s.input_curves_source.empty()) {
    sc.input_curves_source = s.input_curves_source;
    sc.input_curves = &s.input_curves;
    sc.cli_input_curves = scan.has_knob_curves ? &scan.knob_curves : nullptr;
    sc.curve_fit = (s.input_curves_source == "fit" || s.input_curves_source == "auto") && !s.has_cached_sidecar
                       ? &s.curve_fit : nullptr;
  }
  if (s.tone_stage_ran && !s.has_cached_sidecar) {
    sc.tone_stage_plan = &s.tone_stage;
    sc.tone_plan = &s.tone_plan;
  }
  write_json_sidecar(sc);
  return 0;
}
