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
// begin_conversion, render, solve, convert and write). Their declarations are in cli/pipeline.h.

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
#include "common.h"
#include "convert/render_cpu.h"
#include "convert/render_gpu.h"
#include "convert/row_kernel.h"
#include "input/camera_anchor.h"
#include "input/virtual_negative.h"
#include "preprocess/debayer.h"
#include "print/film_stock.h"
#include "print/grey_balance.h"
#include "print/light_adapt.h"
#include "print/print_clf.h"
#include "print/print_material.h"
#include "profiles/embedded_data.h"
#include "cli/options.h"
#include "output/image_writer.h"
#include "output/sidecar.h"
#include "cli/pipeline.h"
#include "nlohmann/json.hpp"

// What the conversion used, logged once and written to the sidecar as "used", and the search's shadow alternative with
// the choice between the two candidates, as the sidecar records them (defined in sidecar.cc).
nlohmann::ordered_json conversion_used(const Options& o, const Setup& s, const Scan& scan, const Conversion& c);
nlohmann::ordered_json shadow_alternative_json(const negicc::ShadowAlternative& sa, const ShadowChoice& ch);

// ====================================================================================================================
// Pipeline: code
// The backends, and the stages main runs in turn: prepare, decode, finish_search_passes, begin_conversion, render,
// solve, convert and write.
// ====================================================================================================================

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

// ---- The backends: the render and the conversion kernel, on the CPU or the GPU --------------------------------------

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

static bool is_wide_encoding(negicc::OutputEncoding e) { return e == negicc::ENCODE_LARGE || e == negicc::ENCODE_CLAY; }

void GpuBackend::convert(const OutputSpec& out, const negicc::PipelineConfig& pc, const float merged_matrix[9],
                         const RgbInput& img) {
  // The CPU's for an encoding or a layout the device's render does not make, and when no device runs this build's
  // kernels (asked for last, so that a conversion the device would not run anyway does not start it).
  if ((out.encoding != negicc::ENCODE_SRGB && out.encoding != negicc::ENCODE_SRGB_LINEAR && !is_wide_encoding(out.encoding)) ||
      img.channels != 3 ||
      !negicc::gpu_device_available()) {
    CpuBackend::convert(out, pc, merged_matrix, img);
    return;
  }
  // The picture is copied to the device and read there, so the result may be copied back over it.
  const negicc::RgbView frame = negicc::RgbView::from_interleaved_rgb(img.pixels, img.width, img.height);
  negicc::GpuRenderer renderer;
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
  if (is_wide_encoding(out.encoding)) a.wide = &out.wide;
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

namespace {

NEGICC_ROW_INLINE void convert_srgb_row(const negicc::PipelineConfig& pc, const float merged_matrix[9], bool tone,
                                        int width, int ch, uint16_t* row) {
  alignas(32) uint16_t ur[negicc::kRowChunk], ug[negicc::kRowChunk], ub[negicc::kRowChunk];
  alignas(32) float r[negicc::kRowChunk], g[negicc::kRowChunk], b[negicc::kRowChunk];
  for (int x0 = 0; x0 < width; x0 += negicc::kRowChunk) {
    const int len = std::min(negicc::kRowChunk, width - x0);
    uint16_t* dst = row + (size_t)x0 * ch;
    negicc::row_load(dst, ch, len, ur, ug, ub);
    negicc::row_convert_linear(pc, merged_matrix, ur, ug, ub, r, g, b, len);
    negicc::row_to_display(pc, r, g, b, len);
    if (tone) {
      for (int i = 0; i < len; ++i) {
        const negicc::Rgb tv = negicc::apply_tone(pc.tone, negicc::Rgb{r[i], g[i], b[i]});
        r[i] = tv.r;
        g[i] = tv.g;
        b[i] = tv.b;
      }
    }
    negicc::row_encode_codes<uint16_t>(r, g, b, len, pc.encoding, dst, ch);
  }
}

NEGICC_ROW_INLINE void convert_wide_row(const negicc::PipelineConfig& pc, const negicc::WideOutput& w,
                                        const negicc::PowerCodes& ptable, const float merged_matrix[9],
                                        int width, int ch, uint16_t* row) {
  alignas(32) uint16_t ur[negicc::kRowChunk], ug[negicc::kRowChunk], ub[negicc::kRowChunk];
  alignas(32) float r[negicc::kRowChunk], g[negicc::kRowChunk], b[negicc::kRowChunk];
  for (int x0 = 0; x0 < width; x0 += negicc::kRowChunk) {
    const int len = std::min(negicc::kRowChunk, width - x0);
    uint16_t* dst = row + (size_t)x0 * ch;
    negicc::row_load(dst, ch, len, ur, ug, ub);
    negicc::row_convert_pcs(pc, merged_matrix, ur, ug, ub, r, g, b, len);
    negicc::row_pcs_to_linear_unclamped(r, g, b, len);
    negicc::row_wide_tail(pc, w, ptable, r, g, b, len, dst, ch);
  }
}

NEGICC_ROW_INLINE void convert_pcs_row(const negicc::PipelineConfig& pc, const float merged_matrix[9],
                                       int width, int ch, const uint16_t* row, float* xyz_row) {
  alignas(32) uint16_t ur[negicc::kRowChunk], ug[negicc::kRowChunk], ub[negicc::kRowChunk];
  alignas(32) float r[negicc::kRowChunk], g[negicc::kRowChunk], b[negicc::kRowChunk];
  for (int x0 = 0; x0 < width; x0 += negicc::kRowChunk) {
    const int len = std::min(negicc::kRowChunk, width - x0);
    negicc::row_load(row + (size_t)x0 * ch, ch, len, ur, ug, ub);
    negicc::row_convert_pcs(pc, merged_matrix, ur, ug, ub, r, g, b, len);
    float* dst = xyz_row + (size_t)x0 * 3;
    for (int i = 0; i < len; ++i) {
      dst[i * 3 + 0] = r[i];
      dst[i * 3 + 1] = g[i];
      dst[i * 3 + 2] = b[i];
    }
  }
}

#if NEGICC_ROW_AVX2
__attribute__((noinline, target("avx2")))
void convert_srgb_row_avx2(const negicc::PipelineConfig& pc, const float merged_matrix[9], bool tone,
                           int width, int ch, uint16_t* row) {
  convert_srgb_row(pc, merged_matrix, tone, width, ch, row);
}

__attribute__((noinline, target("avx2")))
void convert_wide_row_avx2(const negicc::PipelineConfig& pc, const negicc::WideOutput& w,
                           const negicc::PowerCodes& ptable, const float merged_matrix[9],
                           int width, int ch, uint16_t* row) {
  convert_wide_row(pc, w, ptable, merged_matrix, width, ch, row);
}

__attribute__((noinline, target("avx2")))
void convert_pcs_row_avx2(const negicc::PipelineConfig& pc, const float merged_matrix[9],
                          int width, int ch, const uint16_t* row, float* xyz_row) {
  convert_pcs_row(pc, merged_matrix, width, ch, row, xyz_row);
}
#endif

}  // namespace

void CpuBackend::convert(const OutputSpec& out, const negicc::PipelineConfig& pc, const float merged_matrix[9],
                         const RgbInput& img) {
  convert_ran = "cpu";
  const int width = img.width, height = img.height, ch = img.channels;
  uint16_t* pixels = img.pixels;
  if (width <= 0 || height <= 0) return;
#if NEGICC_ROW_AVX2
  const bool use_avx2 = negicc::row_kernel_use_avx2();
#endif

  if (out.encoding == negicc::ENCODE_SRGB || out.encoding == negicc::ENCODE_SRGB_LINEAR) {
    const bool tone = pc.encoding == negicc::ENCODE_SRGB && pc.tone.lut && pc.tone.n > 0;
    if (pc.encoding == negicc::ENCODE_SRGB) (void)negicc::srgb_codes();
    // Rows are independent and write 16-bit codes in place. Uses the program's thread count with no cap (static
    // schedule over rows; byte-identical at 1, 2, 4 and 8 threads).
    // TODO(#633): Measure scaling at 1, 8, 32, 96 and 192 threads on a many-core host and at 1, 4 and 6 threads
    // on a Jetson Orin Nano (including white-light full-size conversion under USE_CUDA=1).
    #pragma omp parallel for schedule(static)
    for (int j = 0; j < height; ++j) {
      uint16_t* row = &pixels[(size_t)j * width * ch];
#if NEGICC_ROW_AVX2
      if (use_avx2) convert_srgb_row_avx2(pc, merged_matrix, tone, width, ch, row);
      else convert_srgb_row(pc, merged_matrix, tone, width, ch, row);
#else
      convert_srgb_row(pc, merged_matrix, tone, width, ch, row);
#endif
    }
  } else if (is_wide_encoding(out.encoding)) {
    const negicc::WideOutput& w = out.wide;
    const auto ptable = negicc::power_codes(w.inv_gamma);
    // Rows are independent and write 16-bit codes in place. Uses the program's thread count with no cap (static
    // schedule over rows; byte-identical at 1, 2, 4 and 8 threads).
    // TODO(#633): measure on many-core host, Jetson Orin Nano, and USE_CUDA=1 build.
    #pragma omp parallel for schedule(static)
    for (int j = 0; j < height; ++j) {
      uint16_t* row = &pixels[(size_t)j * width * ch];
#if NEGICC_ROW_AVX2
      if (use_avx2) convert_wide_row_avx2(pc, w, *ptable, merged_matrix, width, ch, row);
      else convert_wide_row(pc, w, *ptable, merged_matrix, width, ch, row);
#else
      convert_wide_row(pc, w, *ptable, merged_matrix, width, ch, row);
#endif
    }
  } else if (out.encoding == negicc::ENCODE_CUSTOM) {
    // Through Little-CMS from XYZ, a row at a time, into the image's own layout (3 samples, or LibRaw's 4).
    // Uses the program's thread count with no cap (TODO(#633): measure on many-core host and Jetson Orin Nano).
    #pragma omp parallel
    {
      cmsHTRANSFORM thread_xform = cmsCreateTransform(out.xyz, TYPE_XYZ_FLT, out.custom,
                                                      ch == 3 ? TYPE_RGB_16 : TYPE_RGBA_16, INTENT_PERCEPTUAL, 0);
      std::vector<float> xyz_row((size_t)width * 3);

      #pragma omp for schedule(static)
      for (int j = 0; j < height; ++j) {
        uint16_t* row = &pixels[(size_t)j * width * ch];
#if NEGICC_ROW_AVX2
        if (use_avx2) convert_pcs_row_avx2(pc, merged_matrix, width, ch, row, xyz_row.data());
        else convert_pcs_row(pc, merged_matrix, width, ch, row, xyz_row.data());
#else
        convert_pcs_row(pc, merged_matrix, width, ch, row, xyz_row.data());
#endif
        cmsDoTransform(thread_xform, xyz_row.data(), row, width);
      }
      cmsDeleteTransform(thread_xform);
    }
  } else {
    // ENCODE_NONE: corrected RGB (already in [0, 1]), written in place.
    #pragma omp parallel for schedule(static)
    for (int j = 0; j < height; ++j) {
      for (int i = 0; i < width; ++i) {
        uint16_t* px = &pixels[((size_t)j * width + i) * ch];
        const negicc::Rgb v = negicc::convert_pixel_corrected(pc, merged_matrix, px);
        px[0] = negicc::quantize_u16(v.r);
        px[1] = negicc::quantize_u16(v.g);
        px[2] = negicc::quantize_u16(v.b);
      }
    }
  }
}

// ---- Shared by the stages: the output space's checks, the print's white, the search's renderer ----------------------

// Whether -P makes its decisions as -P srgb does: srgb itself, and clay / large, which write the sRGB render's
// decisions (the search, the curve fit, the tone stage, the shadow alternative and their checks, all made on the sRGB
// render) in ClayRGB or LargeRGB without the sRGB gamut's clamp at 0 (negicc.h convert_pixel_wide).
static bool decides_as_srgb(const std::string& colorspace) {
  return colorspace == "srgb" || colorspace == "clay" || colorspace == "large";
}

// The picture's output keeps what lies outside linear sRGB's [0, 1] (-P clay, -P large, an ICC profile), which the
// sRGB encodings (srgb, srgb-g10 and srgb-linear, every sample format) hold to it (encode_output): a scene's CLUT fit
// is composed for it so (ClutFit::apply_linear_srgb's keeps_outside).
static bool keeps_outside_srgb(const Options& o, const Setup& s) {
  return !s.density && !o.colorspace.empty() && o.colorspace != "srgb" && o.colorspace != "srgb-g10" &&
         o.colorspace != "srgb-linear";
}

// A custom -P profile is written through: the conversion writes three samples a pixel through a transform from PCS
// XYZ into it (CpuBackend::convert), which LittleCMS cannot build for a Gray or CMYK profile, or for one without a
// transform from the PCS. False, with the error logged, for one it cannot.
static bool output_profile_ok(const std::string& arg) {
  cmsHPROFILE prof = cmsOpenProfileFromFile(negicc::resolve_profile_path(arg).c_str(), "r");
  if (!prof) {
    negicc::log_error("Cannot read output ICC profile: %s\n", negicc::control_escaped(arg).c_str());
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
    negicc::log_error("Output ICC profile %s is not an RGB profile that can be converted to from PCS XYZ\n",
              negicc::control_escaped(arg).c_str());
  }
  return probe != nullptr;
}

// Whether the search's passes run on the GPU: a USE_CUDA=1 build with a device that runs its kernels, unless
// --dino_backend cpu or --check_renderer (the CPU's, counted, and compared with the GPU's where it can run them).
bool search_runs_on_gpu(const Options& o) { return device_allowed(o) && negicc::gpu_device_available(); }

// --check_renderer's renderer (negicc.h PassThroughRenderer).
static negicc::PassThroughRenderer& pass_through_renderer() {
  static negicc::PassThroughRenderer r;
  return r;
}

// Rows given with -r, -g and -b that leave the crosstalk correction, as it applies, not invertible.
static const char kRowsNotInvertible[] =
    "-r, -g and -b: the crosstalk correction matrix is not an invertible 3x3 of numbers within float range (its "
    "float determinant a normal float)\n";

// The renderer of the search's passes: --check_renderer's (counting, and comparing with the GPU's where a device runs
// its kernels), the GPU's (search_runs_on_gpu), or null (the CPU's).
static negicc::PreviewRenderer* search_renderer(const Options& o, const Setup& s) {
  if (o.check_renderer && !s.renderer) return &pass_through_renderer();
  return s.renderer.get();
}

// ---- prepare: Options in, Setup out ---------------------------------------------------------------------------------
// What the profile and the options decide before the scan is read: the flat field, the film profile, the light, the
// density output, the print, the crosstalk, the search's plan, a replay's records, the search's networks and its
// renderer.

// The film profile: a profile bundle (-p, or the built-in one of --film_stock and --light_source) or an ICC profile;
// a --target bracket. Sets bundle, is_bundle, film_prof_arg, has_profile and manual_target_idx.
static int prepare_profile(const Options& o, Setup& s) {
  negicc::ProfileBundle& bundle = s.bundle;
  // The profile: -p, else the built-in bundle of --film_stock and --light_source (or the light the input implies).
  if (!o.light_source.empty() && o.implied_light && o.light_source != o.implied_light && !o.tiff_input) {
    negicc::log_error("--light_source %s does not fit %s, which takes %s\n", negicc::control_escaped(o.light_source).c_str(),
            o.input_mode == negicc::InputMode::kLinearDng ? "a linear DNG"
            : o.input_mode == negicc::InputMode::kThreeShot ? "three captures, one per light"
                                                    : "a JPEG, converted from sRGB to linear Rec.2020",
            o.implied_light);
    return 1;
  }
  // The light names the built-in bundle with --film_stock; its settings alone (tri,<key>=<value>) also describe the
  // scan for a bundle given with -p.
  if (!o.light_source.empty() && o.film_stock.empty() && !(o.tri_light_given && !o.film_profile.empty())) {
    negicc::log_error("--light_source requires --film_stock\n");
    return 1;
  }
  if (!o.film_profile.empty()) {
    s.film_prof_arg = o.film_profile;
    try {
      s.is_bundle = negicc::load_bundle_arg(s.film_prof_arg, bundle);
    } catch (const std::exception& e) {
      negicc::log_error("%s\n", negicc::control_escaped(e.what()).c_str());
      return 1;
    }
    if (!s.is_bundle && !negicc::is_regular_file(negicc::resolve_profile_path(s.film_prof_arg))) {
      negicc::log_error("No profile bundle JSON or ICC profile '%s'\n", negicc::control_escaped(s.film_prof_arg).c_str());
      return 1;
    }
  } else if (!o.film_stock.empty()) {
    if (o.light_source.empty() && !o.implied_light) {
      negicc::log_error("--film_stock requires --light_source (tri or d65)\n");
      return 1;
    }
    const std::string light = !o.light_source.empty() ? o.light_source : std::string(o.implied_light);
    if (o.light_source.empty()) negicc::log_info("Light source: %s, from the input\n", light.c_str());
    const std::string stock_label = negicc::control_escaped(o.film_stock);
    auto load_donor = [&](negicc::ProfileBundle& donor) -> bool {
      std::string donor_err;
      const std::string donor_key = negicc::embedded_bundle_key("portra400", light, donor_err);
      if (donor_key.empty()) {
        negicc::log_error("%s\n", donor_err.c_str());
        return false;
      }
      try {
        if (!negicc::load_embedded_bundle(donor_key, donor)) {
          negicc::log_error("Cannot load reference profile bundle %s\n", donor_key.c_str());
          return false;
        }
      } catch (const std::exception& e) {
        negicc::log_error("%s\n", negicc::control_escaped(e.what()).c_str());
        return false;
      }
      return true;
    };
    if (negicc::is_film_stock_file(o.film_stock)) {
      std::string json_text, stem, err;
      if (!negicc::read_film_stock_file(o.film_stock, json_text, stem, err)) {
        negicc::log_error("--film_stock '%s': %s\n", stock_label.c_str(), err.c_str());
        return 1;
      }
      negicc::ProfileBundle donor;
      if (!load_donor(donor)) return 1;
      if (!negicc::load_spektrafilm_film(json_text, stem, o.film_stock, donor, bundle, err)) {
        negicc::log_error("--film_stock '%s': %s\n", stock_label.c_str(), err.c_str());
        return 1;
      }
      s.is_bundle = true;
    } else if (negicc::is_generic_c41_stock(o.film_stock)) {
      negicc::ProfileBundle donor;
      if (!load_donor(donor)) return 1;
      std::string err;
      if (!negicc::make_generic_c41_bundle(donor, bundle, err)) {
        negicc::log_error("--film_stock '%s': %s\n", stock_label.c_str(), err.c_str());
        return 1;
      }
      s.is_bundle = true;
    } else if (std::string canon_id; const negicc::EmbeddedFile* ef = negicc::find_builtin_film_stock(o.film_stock, &canon_id)) {
      negicc::ProfileBundle donor;
      if (!load_donor(donor)) return 1;
      const std::string text(reinterpret_cast<const char*>(ef->data), ef->size);
      const std::string src = std::string("[built-in] ") + ef->name;
      std::string err;
      if (!negicc::load_spektrafilm_film(text, canon_id, src, donor, bundle, err)) {
        negicc::log_error("--film_stock '%s': %s\n", stock_label.c_str(), err.c_str());
        return 1;
      }
      s.is_bundle = true;
    } else {
      std::string error;
      const std::string key = negicc::embedded_bundle_key(o.film_stock, light, error);
      if (key.empty()) {
        negicc::log_error("%s (--list_profiles lists them)\n", error.c_str());
        return 1;
      }
      try {
        if (!negicc::load_embedded_bundle(key, bundle)) {
          negicc::log_error("Cannot load built-in profile bundle %s\n", key.c_str());
          return 1;
        }
      } catch (const std::exception& e) {
        negicc::log_error("%s\n", negicc::control_escaped(e.what()).c_str());
        return 1;
      }
      s.is_bundle = true;
    }
  }
  const std::string stock_ref = !o.film_stock.empty() ? o.film_stock : bundle.key;
  if (s.is_bundle) {
    if (!bundle.has_scene_profiles) {
      negicc::log_info("Profile bundle: %s (%s, print-only, bracketless; camera/light donor: %s; grey balance synthesised "
               "from film_model)\n",
               negicc::control_escaped(bundle.key).c_str(), negicc::control_escaped(bundle.path).c_str(),
               negicc::control_escaped(bundle.donor_bundle_key.empty() ? "none" : bundle.donor_bundle_key).c_str());
    } else {
      negicc::log_info("Profile bundle: %s (%s, %zu brackets)\n", negicc::control_escaped(bundle.key).c_str(),
               negicc::control_escaped(bundle.path).c_str(), bundle.targets.size());
    }
  }
  if (s.is_bundle && !bundle.has_scene_profiles) {
    if (o.scene) {
      negicc::log_error("--scene requires a profiled film stock with measured scene ICCs: film stock '%s' is a datasheet "
                "model for print emulation only\n",
                negicc::control_escaped(stock_ref).c_str());
      return 1;
    }
    if (o.target_given) {
      negicc::log_error("--target requires a profiled film stock with measured scene brackets: film stock '%s' is a datasheet "
                "model for print emulation only\n",
                negicc::control_escaped(stock_ref).c_str());
      return 1;
    }
    if (o.colorspace.empty()) {
      negicc::log_error("Film stock '%s' is a datasheet model with no scene ICC profile to attach: give -P srgb (or clay, "
                "large, srgb-g10, or an output ICC profile) for a print\n",
                negicc::control_escaped(stock_ref).c_str());
      return 1;
    }
  }
  s.has_profile = s.is_bundle || !s.film_prof_arg.empty();
  if (o.knobs_given && !s.has_profile) {
    negicc::log_error("--brightness, --tint and --warmth require a film profile (--film_stock and --light_source, or "
              "--film_profile)\n");
    return 1;
  }

  if (o.target_given) {
    if (!s.is_bundle) {
      negicc::log_error("--target requires a JSON profile bundle\n");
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
      negicc::log_error("Target '%s' not found in bundle\n", negicc::control_escaped(tgt_str).c_str());
      return 1;
    }
  }
  s.exposure_given = o.exposure_given;
  return 0;
}

// The light the bundle is for and what that implies: the crosstalk rows given, white light or camera RGB, and
// a film base capture's need for a bundle.
static int prepare_light(const Options& o, Setup& s) {
  negicc::ProfileBundle& bundle = s.bundle;
  // The crosstalk correction: the bundle's, with any rows -r, -g and -b give in place of its own (for the search too).
  s.r_coeff = o.r_coeff;
  s.g_coeff = o.g_coeff;
  s.b_coeff = o.b_coeff;
  // A rec2020_linear (white-light) bundle takes the white-light decode, which has no crosstalk to correct and, as in
  // the companion application, decodes single-shot captures only.
  s.white_light = s.is_bundle && bundle.input_space == negicc::InputSpace::kRec2020Linear;
  s.camera_rgb_input = o.tiff_input && s.is_bundle && !s.white_light;
  // A film base capture is read as the bundle's scan is: on TriLED as its mosaic, camera RGB through the bundle's
  // crosstalk correction; on white light through the white-light decode (read_white_light_film_base_capture).
  if (!o.film_base_file.empty() && !s.is_bundle) {
    negicc::log_error("--film_base with a capture needs a profile bundle: the capture is read as the bundle's scan is\n");
    return 1;
  }
  // --light_source tri,<key>=<value>,...: the matrix from the scan's light's densities to the profile's, from the
  // bundle's film model and its light's LEDs.
  if (o.tri_light_given) {
    if (!s.is_bundle || s.white_light) {
      negicc::log_error("--light_source tri,%s gives the RGB light of a TriLED scan: it needs a TriLED (camera_raw_rgb) "
                "profile bundle (--film_stock with --light_source tri, or -p such a bundle)%s\n",
                negicc::tri_light_settings(o.tri_light).c_str(), s.white_light ? ", not a white-light one" : "");
      return 1;
    }
    std::string why;
    if (!negicc::make_light_adaptation(bundle, o.tri_light, s.light_adapt, why)) {
      negicc::log_error("--light_source tri,%s: %s\n", negicc::tri_light_settings(o.tri_light).c_str(),
                negicc::control_escaped(why).c_str());
      return 1;
    }
    const negicc::LightAdaptation& a = s.light_adapt;
    negicc::log_info("Scanning light (--light_source tri,%s): LEDs at %.4g, %.4g and %.4g nm, %.3g, %.3g and %.3g nm wide; "
             "the profile's at %.4g, %.4g and %.4g nm\n", negicc::tri_light_settings(a.light).c_str(), a.peak_nm[0],
             a.peak_nm[1], a.peak_nm[2], a.fwhm_nm[0], a.fwhm_nm[1], a.fwhm_nm[2], a.profile_peak_nm[0],
             a.profile_peak_nm[1], a.profile_peak_nm[2]);
    if (a.identity) {
      negicc::log_info("  It is the profile's light: the scan is read as it is\n");
    } else {
      negicc::log_info("  Density above the film base, the profile's light from the scan's: R [%.4f %.4f %.4f] G [%.4f %.4f "
               "%.4f] B [%.4f %.4f %.4f]\n", a.c[0], a.c[1], a.c[2], a.c[3], a.c[4], a.c[5], a.c[6], a.c[7], a.c[8]);
    }
    if (!a.note.empty()) negicc::log_warn("--light_source tri,%s: %s\n", negicc::tri_light_settings(a.light).c_str(),
                                  a.note.c_str());
  }
  return 0;
}

// The scan's own light (tri,...): count pixels of the scan (channels samples each, clipping at white) as the profile's
// light would have recorded them (adapt_light_pixels), through the crosstalk correction as it applies. Every decode
// calls it on the image the analysis reads and on the image the conversion renders, before anything else reads them, so
// the film base, the search and the conversion see a scan made under the profile's light.
static bool adapts_light(const Setup& s) { return s.light_adapt.on && !s.light_adapt.identity; }

static void adapt_scan_light(const Setup& s, uint16_t* pixels, size_t count, int channels, double white) {
  if (!adapts_light(s) || !pixels || count == 0) return;
  negicc::adapt_light_pixels(s.light_adapt.c, s.bundle.has_crosstalk ? s.bundle.crosstalk_matrix_d : nullptr, pixels,
                             count, channels, white);
}

// A density output (-P statusm, rp180 or apd): the bundle's density matrix for the measure.
static int prepare_density(const Options& o, Setup& s) {
  negicc::ProfileBundle& bundle = s.bundle;
  // The density output: the bundle's matrix for the measure, on either light.
  if (o.density) {
    if (!s.is_bundle) {
      negicc::log_error("-P %s needs a profile bundle (--film_stock and --light_source, or -p a bundle): the density "
                "matrices are the bundle's\n", o.colorspace.c_str());
      return 1;
    }
    if (!bundle.has_standard_density) {
      const std::string stock_ref = !o.film_stock.empty() ? o.film_stock : bundle.key;
      negicc::log_error("-P %s requires a profiled bundle with standard density matrices: film stock '%s' is a datasheet "
                "model for print emulation only\n", o.colorspace.c_str(), negicc::control_escaped(stock_ref).c_str());
      return 1;
    }
    if (!bundle.density_matrix[o.density_measure].present) {
      negicc::log_error("The profile bundle %s has no density_matrices.%s: rebuild the bundle with the companion application, "
                "which fits the matrix from the light's spectrum\n",
                negicc::control_escaped(bundle.path).c_str(), negicc::density_measure_key(o.density_measure));
      return 1;
    }
    // The curve fit is white light's: on a TriLED bundle the curves are the measured ones, and an explicit
    // --fit_curves is refused rather than ignored.
    if (!s.white_light && o.fit_curves != Options::kFitCurvesAuto) {
      negicc::log_error("--fit_curves does not apply to a density output from a TriLED bundle (-P %s): its curves are the "
                "measured ones and are not fitted\n", o.colorspace.c_str());
      return 1;
    }
    s.density = true;
  }
  return 0;
}

// A picture's print, s.print as print_profile made it: its search's view and what the sidecar records of it.
static void set_picture_print(Setup& s) {
  s.print_a = NAN;   // the print's search sets it (or a reused run's)
  s.print_in = negicc::continuous_print(s.print.continuum, s.print.gains_held);
  s.print_id = s.print.id;
  s.print_name = s.print.name;
  s.print_file = s.print.file;
  s.print_file_sha256 = s.print.file_sha256;
  s.print_value = s.print.value;
  s.print_settings = s.print.settings;
  if (s.print.neutral) s.print_greys_not_held = s.print.neutral->not_held;
  s.print_greys_own = s.print.own_greys;
  negicc::log_info("Print: %s (%s), the print ICC computed for the bundle: with a picture output the print's own search "
           "runs on the print profile (no chart profile) and the conversion renders the print\n",
           negicc::control_escaped(s.print.name).c_str(), negicc::control_escaped(s.print.id).c_str());
}

// --print, or the default print of a picture output: the print's profiles and ICCs, made relative to the paper's
// white, and the print's continuum.
static int prepare_print(const Options& o, Setup& s) {
  negicc::ProfileBundle& bundle = s.bundle;
  const bool want_print = !o.print.material.empty() || o.print_default;
  if (want_print && s.is_bundle && !bundle.grey_balance.present && bundle.film_model.present) {
    std::string synth_err;
    if (negicc::synthesize_bundle_grey_balance(bundle, synth_err)) {
      negicc::log_info("Grey balance curves: synthesised from film_model (bundle %s has no measured grey_balance_curves)\n",
               negicc::control_escaped(bundle.key).c_str());
    } else {
      negicc::log_warn("Could not synthesise grey_balance_curves from film_model of %s: %s\n",
               negicc::control_escaped(bundle.key).c_str(), synth_err.c_str());
    }
  }
  // --print. With a picture output the print's own search (A, g, b) runs on the print profile, with no chart profile,
  // and the conversion renders that profile at the search's A: the print ICC computed for the bundle (the print part
  // of negicc.h, print_profile) and made relative to the paper's white. A density output writes the print's
  // CLF, the print searched for it (search_density_print). A white-light bundle takes the same print on its decode,
  // and the print fits its own green and blue curves after its search (--fit_curves auto or on; fit_print_curves),
  // on every material, SP-3000 looks included. The scene's curve fit does not run.
  if (!o.print.material.empty()) {
    // On a density output the knobs move the print's search, which needs the film's grey balance curve.
    if (s.density && o.knobs_given && !bundle.grey_balance.present) {
      negicc::log_error("--brightness, --tint and --warmth on a density output move the print's search, which needs the "
                "profile bundle's grey_balance_curves\n");
      return 1;
    }
    if (!s.is_bundle) {
      negicc::log_error("--print needs a profile bundle (--film_stock and --light_source, or -p a bundle): the print is "
                "computed for the bundle's film\n");
      return 1;
    }
    // Recorded curves replay a scene conversion at its recorded bracket, E and gains, which a print does not take:
    // a print is made by its own search, and its replay fits its curves again.
    if (o.input_curves_given) {
      negicc::log_error("--fit_curves with recorded curves does not apply with --print: the print is made by its own search "
                "and fits its own curves, which a replay fits again (--fit_curves auto, on or off)\n");
      return 1;
    }
    if (!s.density) {
      const std::string& print = o.print.material;
      std::string why;
      if (!negicc::print_profile(bundle, o.print, s.print, why)) {
        negicc::log_error("--print %s: %s\n", negicc::control_escaped(print).c_str(), why.c_str());
        return 1;
      }
      set_picture_print(s);
    }
  }
  // The default print of a picture output (no --print, no --scene): kDefaultPrintMaterial, as --print gives it, where
  // the profile can print; else the scene picture, said once, and recorded (Setup::print_not_made). An unprofiled film
  // stock has no scene ICCs to fall back to, so a failure there is an error.
  if (o.print_default) {
    std::string why;
    if (!s.is_bundle) {
      why = s.has_profile ? "a single ICC profile (-p) cannot print: a print is computed for a profile bundle's film"
                          : "there is no film profile to print from (--film_stock and --light_source, or -p a bundle)";
    } else if (!negicc::print_profile(bundle, o.default_print, s.print, why)) {
      s.print = negicc::PrintProfile();
    }
    if (!why.empty()) {
      if (s.is_bundle && !bundle.has_scene_profiles) {
        const std::string stock_ref = !o.film_stock.empty() ? o.film_stock : bundle.key;
        negicc::log_error("Film stock '%s' cannot print on %s: %s (no profiled scene ICC to fall back to)\n",
                  negicc::control_escaped(stock_ref).c_str(), kDefaultPrintMaterial, why.c_str());
        return 1;
      }
      negicc::log_warn("this profile cannot print on %s, the default print with -P %s: %s. The scene picture is written; "
               "--scene states that choice\n", kDefaultPrintMaterial, negicc::control_escaped(o.colorspace).c_str(),
               why.c_str());
      s.print_not_made = why;
      return 0;
    }
    set_picture_print(s);
  }
  // A --scene picture whose exposure and gains are automatic (--target alone may give its bracket): the default
  // print, whose own search on the frame gives the scene its exposure (plan_search decides whether it runs;
  // bundle_search). A profile that cannot print keeps the scene's own search, said once.
  const bool picture = !o.colorspace.empty() && !s.density;
  const bool settings_given = o.exposure_given || o.gain_g_given || o.gain_b_given ||
                              o.input_curves_given || o.tone_replay_given;
  if (o.scene && picture && s.is_bundle && !settings_given) {
    std::string why;
    if (!negicc::print_profile(bundle, o.default_print, s.scene_print, why)) {
      s.scene_print = negicc::PrintProfile();
      s.scene_print_not = why;
      negicc::log_info("Scene: the scene's own search sets its exposure, as this profile cannot print on %s: %s\n",
               kDefaultPrintMaterial, why.c_str());
    }
  }
  return 0;
}

// The crosstalk correction as it applies (given rows, the bundle's, or the identity) and the input kinds it allows;
// sets raw_decode.
static int prepare_crosstalk(const Options& o, Setup& s) {
  negicc::ProfileBundle& bundle = s.bundle;
  const bool* row_given = o.row_given;
  std::vector<float>* rows[3] = {&s.r_coeff, &s.g_coeff, &s.b_coeff};
  if (s.white_light) {
    if (row_given[0] || row_given[1] || row_given[2]) {
      negicc::log_error("-r, -g and -b cannot be used with the rec2020_linear profile bundle %s: its white-light "
                      "decode has no crosstalk to correct\n", negicc::control_escaped(bundle.key).c_str());
      return 1;
    }
    if (o.files.size() == 4) {
      negicc::log_error("The rec2020_linear profile bundle %s converts single-shot captures only, not pixel "
                      "shift\n", negicc::control_escaped(bundle.key).c_str());
      return 1;
    }
    if (o.input_mode == negicc::InputMode::kThreeShot) {
      negicc::log_error("The rec2020_linear profile bundle %s is for white light; three captures, one per "
                      "light, take a camera_raw_rgb (tri) bundle\n", negicc::control_escaped(bundle.key).c_str());
      return 1;
    }
  }
  // Three captures, one per light, have no crosstalk between the lights to correct: each channel comes from the
  // capture under its own light, so the correction is the identity unless -r, -g or -b give one.
  if (o.input_mode == negicc::InputMode::kThreeShot && s.is_bundle) {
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
                                : (s.is_bundle && o.input_mode != negicc::InputMode::kThreeShot && bundle.has_crosstalk)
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
    if (!negicc::crosstalk_matrix_invertible(x)) {
      negicc::log_error("%s", kRowsNotInvertible);
      return 1;
    }
  }
  // An RGB TIFF or JPEG is colour-managed RGB, converted to linear Rec.2020: not the camera RGB a crosstalk
  // correction (a camera_raw_rgb bundle) needs.
  if (o.input_mode == negicc::InputMode::kRgbFile && !s.camera_rgb_input && s.has_crosstalk) {
    negicc::log_error("%s is an RGB TIFF or JPEG, converted to linear Rec.2020: give a rec2020_linear (d65) "
                    "profile bundle, not one with a crosstalk correction (a TIFF of linear camera RGB takes "
                    "--light_source tri)\n", negicc::control_escaped(o.files[0]).c_str());
    return 1;
  }
  if (o.input_mode == negicc::InputMode::kLinearDng && s.is_bundle && !s.white_light) {
    negicc::log_error("A linear DNG is converted to linear Rec.2020 with its own colour data: give a "
                    "rec2020_linear (d65) profile bundle\n");
    return 1;
  }
  s.raw_decode = s.white_light ? negicc::RawDecode::kWhiteLight
                 : s.has_crosstalk ? negicc::RawDecode::kCameraRgb
                                   : negicc::RawDecode::kRec2020;
  // Pixel shift merges the four captures' CFA as camera RGB (no LibRaw decode): a profile or an output encoding it
  // goes through must read camera RGB; without either the merge is written as camera-linear. It takes no -q.
  if (o.files.size() == 4 && (s.has_profile || !o.colorspace.empty()) && s.raw_decode != negicc::RawDecode::kCameraRgb) {
    negicc::log_error("4-shot pixel shift merges the captures' camera RGB: it needs a TriLED (camera_raw_rgb) profile bundle, "
              "or -r, -g or -b with -p (a profile of the corrected camera RGB)\n");
    return 1;
  }
  if (o.files.size() == 4 && o.quality >= 0) {
    negicc::log_error("-q does not apply to 4-shot pixel shift: the four captures fill each pixel's colours, with no "
              "demosaicing\n");
    return 1;
  }
  return 0;
}

// The rules fit_clut_runs and fit_clut_skips_no_cell (pipeline.h).
bool fit_clut_runs(Options::FitClutMode fit_clut, bool white_light) {
  if (fit_clut == Options::kFitClutOff) return false;
  return fit_clut == Options::kFitClutOn || white_light;
}

bool fit_clut_skips_no_cell(Options::FitClutMode fit_clut) { return fit_clut != Options::kFitClutOn; }

// What runs after decoding: the curve fit, the tone stage and the parameter search, and the option combinations
// refused because one of them cannot run.
static int plan_search(const Options& o, Setup& s) {
  // Fitted G/B input curves (the input curves part of negicc.h): white light only. A TriLED
  // bundle's curves are measured under the light the scan was made with, so fitting them per frame has no basis; the
  // curve fit corrects for a lamp and camera the profiles were not made with. The output must apply the film
  // profile (-P): without it the TIFF is the corrected camera RGB with the bracket's own ICC profile, which does not
  // carry the curves.
  const bool fit_on = o.fit_curves == Options::kFitCurvesOn;
  // Where no fit can run, an explicit --fit_curves, off included, is refused rather than ignored (as on a density
  // output from a TriLED bundle, and with --print).
  if (o.fit_curves == Options::kFitCurvesOff && (!s.is_bundle || !s.white_light || s.has_crosstalk)) {
    negicc::log_error("--fit_curves off does not apply: the curve fit is a white-light bundle's (d65, rec2020_linear), and a "
              "TriLED bundle or an ICC profile converts through its measured curves, which are not fitted\n");
    return 1;
  }
  if (fit_on || o.input_curves_given) {
    const char* opt = fit_on ? "--fit_curves on" : "--fit_curves with recorded curves";
    if (!s.is_bundle || !s.white_light || s.has_crosstalk) {
      negicc::log_error("%s needs a white-light (d65, rec2020_linear) profile bundle: a TriLED bundle converts through its "
                "measured curves, which are not fitted\n", opt);
      return 1;
    }
    if (o.colorspace.empty()) {
      negicc::log_error("%s needs -P (e.g. -P srgb): without it the output is the corrected camera RGB with the bracket's ICC "
                "profile, which does not carry the curves\n", opt);
      return 1;
    }
  }
  // The fit scores the grid in CIELAB through linear sRGB (negicc.h, to_display), which is what -P srgb and
  // srgb-g10 write; a custom -P goes through its ICC profile with LittleCMS, which the fit does not model, while the
  // sidecar recorded the fit as made for it. So fitting takes -P srgb or srgb-g10 (srgb-linear); replaying recorded
  // curves takes any -P, since it renders the combined profile and fits nothing.
  // A density output on white light fits as -P srgb does: its E, g and b are the file's suggested balance, not the
  // pixels'; with --print the scene's fit does not run and the print fits its own curves (search_density_print).
  const bool fit_encoding_ok = decides_as_srgb(o.colorspace) || o.colorspace == "srgb-g10" ||
                               o.colorspace == "srgb-linear" ||
                               (s.density && s.white_light);
  // A custom -P profile is checked here, before anything is decoded or searched (output_profile_ok).
  if (!o.colorspace.empty() && !o.density && !decides_as_srgb(o.colorspace) && o.colorspace != "srgb-g10" &&
      o.colorspace != "srgb-linear" && !output_profile_ok(o.colorspace)) {
    return 1;
  }
  // The tone stage is one L* curve between the display value and the sRGB encoding (negicc.h apply_tone), so
  // it takes -P srgb (and clay / large, which write the sRGB render's plan); it runs on white light and TriLED alike,
  // with or without the curve fit.
  // A print (--print on a profile bundle) has its tone from the print material's own curve: no tone stage.
  const bool tone_on = o.tone_stage == Options::kToneStageOn;
  const bool tone_wanted = o.tone_stage != Options::kToneStageOff && !o.tone_replay_given &&
                           decides_as_srgb(o.colorspace) &&
                           s.print_id.empty();
  if ((tone_on || o.tone_replay_given) && !s.print_id.empty()) {
    negicc::log_error("--tone_stage does not apply with --print: the print material's curve gives the print its tone\n");
    return 1;
  }

  // The parameter search. On a bundle it is the companion application's conversion parameter search (the parameter
  // search part of negicc.h), which picks the bracket, the exposure and the gains.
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
      negicc::log_error("--probe_intent needs the bundle search: a profile bundle, no recorded curves or tone curve, and not "
                "all of --target, -E and the gains given unless the curve fit or the tone stage runs\n");
      return 1;
    }
    for (const std::array<float, 4>& p : o.probe_params) {
      if (p[0] < 0.0f || p[0] >= (float)s.bundle.targets.size()) {
        negicc::log_error("--probe_params: target %d is not a bracket of this bundle (0 to %zu)\n", (int)p[0],
                  s.bundle.targets.size() - 1);
        return 1;
      }
    }
  }
  if ((!o.dino_adapter.empty() || !o.neutral_head_file.empty() || !o.tone_head_file.empty()) && !s.use_dino) {
    negicc::log_error("--dino requires the parameter search: a profile bundle, unless --target, -E and both gains are given "
              "with neither the curve fit nor the tone stage running, or recorded values; or an ICC profile without "
              "--gain_g or --gain_b\n");
    return 1;
  }
  if (fit_on && !fit_encoding_ok) {
    negicc::log_error("--fit_curves on needs -P srgb, clay, large or srgb-g10: the fit scores the frame through linear sRGB, "
              "not through a custom output profile\n");
    return 1;
  }
  if (fit_on && !s.bundle_search) {
    negicc::log_error("--fit_curves on fits after the bundle search, which did not run for these arguments\n");
    return 1;
  }
  if ((tone_on || o.tone_replay_given) && !decides_as_srgb(o.colorspace)) {
    negicc::log_error("--tone_stage %s needs -P srgb, clay or large: the stage is a lightness curve planned on the sRGB render\n",
              tone_on ? "on" : "curve:");
    return 1;
  }
  if (tone_on && !(s.is_bundle && s.bundle_search)) {
    negicc::log_error("--tone_stage on runs after the bundle search, which did not run for these arguments\n");
    return 1;
  }
  // --fit_curves auto or on: the curve fit wherever it applies (on has checked above that it does), nothing
  // elsewhere; off: none. --tone_stage likewise, after every bundle search with -P srgb. A print (--print, on a picture
  // or a density output, and the default print of a picture output: print_id) fits its own curves after its search
  // (print_fit_curves), as --print does, on every material (SP-3000 looks included); the scene's fit does not run.
  const bool fit_applies = o.fit_curves != Options::kFitCurvesOff && s.is_bundle && s.white_light &&
                           !s.has_crosstalk && fit_encoding_ok && s.bundle_search;
  const bool printing = !o.print.material.empty() || !s.print_id.empty();
  s.fit_curves_active = fit_applies && !printing;
  s.print_fit_curves = fit_applies && printing;
  s.tone_active = tone_wanted && s.is_bundle && s.bundle_search;
  // --fit_clut: the CLUT fit on a picture (fit_clut_runs): a print's after its search and its curve fit, a scene
  // picture's after the search and the curve fit. on where there is no picture, or no search to give it a field, is
  // refused rather than ignored.
  s.scene_picture = s.is_bundle && !printing && !s.density && !o.colorspace.empty();
  if (o.fit_clut == Options::kFitClutOn && !printing && !s.scene_picture) {
    negicc::log_error("--fit_clut on needs a picture: the CLUT fit is composed into the picture's colour table, and %s "
              "has none\n",
              s.density ? "a density output without --print" : "this conversion (no profile bundle or no -P)");
    return 1;
  }
  if (o.fit_clut == Options::kFitClutOn && !s.bundle_search) {
    negicc::log_error("--fit_clut on runs after the search, which does not run for these arguments (it gives the intent field "
              "the CLUT fit moves the colours toward)\n");
    return 1;
  }
  s.fit_clut_active = (printing || s.scene_picture) && s.bundle_search && fit_clut_runs(o.fit_clut, s.white_light);
  // The scene picture at the default print's exposure (prepare_print made its print), on white light (no crosstalk
  // matrix) or RGB LED (one): where the search runs with no exposure and no gain held. --target alone keeps it there,
  // on that bracket (the search is then pinned_search, with the bracket its only pin). --probe_intent writes the
  // scene's own search's probe, so it keeps that search. A bundle with one bracket keeps it too: the search at the
  // print's exposure needs two (search_scene_at_print).
  s.scene_at_print = !s.scene_print.id.empty() && s.scene_picture && (s.white_light != s.has_crosstalk) &&
                     s.bundle_search && !s.exposure_given && !o.gain_g_given && !o.gain_b_given &&
                     o.probe_intent.empty() && s.bundle.targets.size() >= 2;
  return 0;
}

// A recorded result replayed: recorded curves on the --target bracket, or a recorded tone curve.
static int prepare_replay(const Options& o, Setup& s) {
  negicc::ProfileBundle& bundle = s.bundle;
  if (o.input_curves_given) {
    // Recorded curves replay a recorded result (a sidecar's cli_equivalent): its bracket and its E, g and b on the
    // combined profile. Without all four values a search would run on the combined profile, which the curves were not
    // fitted with, and give other values.
    if (s.manual_target_idx < 0 || !o.exposure_given || !o.gain_g_given || !o.gain_b_given) {
      negicc::log_error("--fit_curves with recorded curves needs --target, -E, --gain_g and --gain_b: the curves belong to "
                "one bracket's profile at the recorded E, g and b (the sidecar's cli_equivalent gives all of them)\n");
      return 1;
    }
    // The shape the fit holds every curve to (recorded_curve_off_shape).
    const int off = recorded_curve_off_shape(o.input_curves, bundle.targets[s.manual_target_idx].film_prof.data);
    if (off >= 0) {
      negicc::log_error("--fit_curves: the recorded %s curve is held above ref (u_lo above 0), is not monotonic, or departs "
                "more than %g stops from the bracket's input TRC, over its input table\n", off == 0 ? "G" : "B",
                negicc::CurveFitOptions().max_dev_stops);
      return 1;
    }
    // The --target bracket's profile becomes the combined profile before anything renders through it (its un-curved
    // tables kept for the knobs).
    s.curves_base_idx = s.manual_target_idx;
    s.curves_base_prof = bundle.targets[s.manual_target_idx].film_prof;
    negicc::apply_input_curves(bundle.targets[s.manual_target_idx].film_prof, o.input_curves);
    s.input_curves = o.input_curves;
    s.input_curves_source = "cli";
  }

  // A recorded tone curve (a sidecar's cli_equivalent) replays a recorded result like the recorded curves: on the
  // --target bracket at the given E, g and b, with nothing searched or predicted.
  if (o.input_curves_given || o.tone_replay_given) s.replay_source = "cli";
  if (o.tone_replay_given) {
    if (!s.is_bundle || s.manual_target_idx < 0 || !o.exposure_given || !o.gain_g_given || !o.gain_b_given) {
      negicc::log_error("--tone_stage curve:... replays a recorded result: it needs a profile bundle, --target, -E, --gain_g "
                "and --gain_b (the sidecar's cli_equivalent gives all of them)\n");
      return 1;
    }
    const double* q = o.tone_replay;
    s.tone_curve = {q[0], q[1], q[2], q[3]};
    if (!negicc::tone_curve_ok(s.tone_curve)) {
      negicc::log_error("--tone_stage curve:%g,%g,%g,%g is not a curve the tone stage makes (black %g to %g, white %g to %g, "
                "gamma %g to %g, contrast %g to %g)\n", q[0], q[1], q[2], q[3], negicc::kToneLo[0], negicc::kToneHi[0], negicc::kToneLo[1],
                negicc::kToneHi[1], negicc::kToneLo[2], negicc::kToneHi[2], negicc::kToneLo[3], negicc::kToneHi[3]);
      return 1;
    }
    s.has_tone = true;
  }
  // On a bundle the search is always the bundle search: the single-bracket solver is an ICC profile's alone. With the
  // recorded curves' and tone curve's refusals above, no command line reaches the opposite.
  if (s.is_bundle && s.use_dino && !s.bundle_search) {
    negicc::log_error("Internal error: a bundle's search is not the bundle search\n");
    return 1;
  }
  return 0;
}

// A print's recorded curves on its light signal (PrintSceneCurve): anchored at the recorded E, g and b
// (input_curves.remeter; the print's E is 1 on white light), so k_c = E g_c. Inactive curves: none.
static void set_print_curves(negicc::PrintContinuum& pc, const negicc::InputCurves& c, float e, float g, float b) {
  pc.scene = negicc::PrintSceneCurve{};
  if (!c.active()) return;
  pc.scene.curves = c;
  pc.scene.k[0] = e;
  pc.scene.k[1] = (double)e * g;
  pc.scene.k[2] = (double)e * b;
}

// The CLUT fit a print was made with (its search's, or a reused run's), kept for its record and a density output's
// CLF: its cells and field as recorded, and the CLUT fit built from them. False (said) when it has no cell.
static bool keep_clut_fit(Setup& s, const negicc::ClutFitCells& cells, const std::vector<float>& mu,
                          const std::vector<float>& sigma, double ms) {
  auto m = std::make_shared<negicc::ClutFit>();
  if (mu.size() != (size_t)cells.n * 3 || sigma.size() != mu.size() || !m->build(cells, mu.data(), sigma.data())) {
    negicc::log_error("The CLUT fit has no usable cell (--fit_clut off converts without it)\n");
    return false;
  }
  s.clut_fit_cells = std::make_shared<const negicc::ClutFitCells>(cells);
  s.clut_fit = m;
  s.clut_fit_ms = ms;
  negicc::log_info("CLUT fit: %d cells, s %.4f (used %.4f), picture mean a* %.3f b* %.3f, neutral q sum %.2f%s; %.0f ms\n",
           m->cells(), cells.s, m->s_used, m->rbar[0], m->rbar[1], m->q_sum,
           cells.q.empty() ? " (no curve fit: none)" : "", ms);
  return true;
}

// The skin stage's models (--skin): its head, and the intent adapter its pass runs the backbone with, whose field
// the Portra setting reads.
static constexpr const char* kSkinHeadFile = "models/skin_head/skin_head.bin";
static constexpr const char* kSkinAdapterDir = "models/dinov3-small_portra400";

// --brightness on a scene held at the print's exposure, on either light: the knob sets the E the scene is held at, its
// g and b are searched again there, and the curve fit and the CLUT fit, where they run, are made again on that result
// as after the search (solve_knobs_and_rolloff), so the picture is the one the pipeline makes at that exposure. So such
// a run searches, and reuses no previous run's result.
static bool brightness_searches_balance(const Options& o, const Setup& s) {
  return o.knobs_given && o.brightness != 0.0f && s.scene_at_print;
}

// The search's inputs: a previous run's result for the knobs, or the DINOv3 backbone, the intent adapter and the
// heads the curve fit and the tone stage read.
static int load_search_networks(const Options& o, Setup& s) {
  negicc::ProfileBundle& bundle = s.bundle;
  // --brightness, --tint and --warmth on a previous run's output (<output>.json): its Auto or DINOv3 result is the
  // base the knobs move, so neither the backbone nor the search runs again; its fitted curves are replayed on its
  // bracket. Likewise --skin, which runs on the finished picture and is not matched (a run that changes only --skin,
  // or its mask_in, reuses the previous run's result).
  // Not with --probe_intent, which needs the search to run.
  if ((o.knobs_given || o.skin) && s.use_dino && o.probe_intent.empty() && !brightness_searches_balance(o, s) &&
      try_load_cached_sidecar(o, s)) {
    const std::string target_note = !s.is_bundle ? std::string()
                                    : s.cached_sidecar.target_name.empty()
                                        ? std::string(", bracketless")
                                        : ", target " + negicc::control_escaped(s.cached_sidecar.target_name);
    negicc::log_info("Reusing cached metadata from %s (base E %.4f g %.4f b %.4f%s%s)\n",
             negicc::control_escaped(o.output + ".json").c_str(),
             s.cached_sidecar.base_e, s.cached_sidecar.base_g, s.cached_sidecar.base_b,
             target_note.c_str(),
             s.cached_sidecar.has_curves ? ", fitted curves replayed" : "");
    // A scene held at the print's exposure: its bracket's slot holds the scene's profile at its t (with the shade's
    // grey), as its search left it, before its curves and its CLUT fit are composed into it again.
    if (s.cached_sidecar.print_exposure) {
      const CachedSidecar& cs = s.cached_sidecar;
      if (cs.target_idx < 0 || cs.target_idx >= (int)bundle.targets.size() ||
          !scene_profile_at(bundle, cs.print_exposure->t, bundle.targets[cs.target_idx].film_prof)) {
        negicc::log_error("The reused scene's profile between the brackets cannot be made\n");
        return 1;
      }
    }
    if (s.cached_sidecar.has_curves && !s.print_id.empty()) {
      // A print's curves are its own, on its light signal, at the E, g and b they are anchored at.
      const CachedSidecar& cs = s.cached_sidecar;
      set_print_curves(s.print.continuum, cs.curves, cs.curves_e, cs.curves_g, cs.curves_b);
    }
    // A print's CLUT fit, built from its record (the reuse checked that it has one exactly when it runs) and
    // composed into the print's table, as the search composed it.
    if (s.fit_clut_active && s.cached_sidecar.clut_fit_cells && !s.print_id.empty()) {
      const CachedSidecar& cs = s.cached_sidecar;
      negicc::ClutFit m;
      std::vector<float> table = s.print.prof.clut;
      if (cs.clut_fit_mu.size() != (size_t)cs.clut_fit_cells->n * 3 ||
          cs.clut_fit_sigma.size() != cs.clut_fit_mu.size() ||
          !m.build(*cs.clut_fit_cells, cs.clut_fit_mu.data(), cs.clut_fit_sigma.data()) ||
          !negicc::clut_fit_profile_table(m, s.print.prof.data, table) || !set_print_table(s.print, table) ||
          !keep_clut_fit(s, *cs.clut_fit_cells, cs.clut_fit_mu, cs.clut_fit_sigma, 0.0)) {
        negicc::log_error("The reused CLUT fit cannot be built\n");
        return 1;
      }
    }
    if (s.cached_sidecar.has_curves && s.print_id.empty() && s.input_curves_source.empty()) {
      s.curves_base_idx = s.cached_sidecar.target_idx;
      s.curves_base_prof = bundle.targets[s.cached_sidecar.target_idx].film_prof;
      negicc::apply_input_curves(bundle.targets[s.cached_sidecar.target_idx].film_prof, s.cached_sidecar.curves);
      s.input_curves = s.cached_sidecar.curves;
      s.input_curves_source = s.cached_sidecar.curves_source;
    }
    // A scene picture's CLUT fit, built from its record and composed into the bracket's table for the picture it
    // was composed for (its roll-off and encoding), as the run composed it after its curves.
    if (s.fit_clut_active && s.cached_sidecar.clut_fit_cells && s.print_id.empty()) {
      const CachedSidecar& cs = s.cached_sidecar;
      negicc::ClutFit m;
      if (cs.target_idx < 0 || cs.target_idx >= (int)bundle.targets.size() ||
          cs.clut_fit_mu.size() != (size_t)cs.clut_fit_cells->n * 3 ||
          cs.clut_fit_sigma.size() != cs.clut_fit_mu.size() ||
          !negicc::compose_clut_fit(*cs.clut_fit_cells, cs.clut_fit_mu.data(), cs.clut_fit_sigma.data(),
                                    cs.clut_fit_x_hi, cs.clut_fit_encoding, cs.clut_fit_keeps_outside,
                                    bundle.targets[cs.target_idx].film_prof, m) ||
          !keep_clut_fit(s, *cs.clut_fit_cells, cs.clut_fit_mu, cs.clut_fit_sigma, 0.0)) {
        negicc::log_error("The reused CLUT fit cannot be built\n");
        return 1;
      }
      s.clut_fit_x_hi = cs.clut_fit_x_hi;
      s.clut_fit_encoding = cs.clut_fit_encoding;
      s.clut_fit_keeps_outside = cs.clut_fit_keeps_outside;
    }
    s.fit_curves_active = false;  // the curves (or none) come from the previous run
    s.tone_active = false;        // and so does the tone curve (or none)
    s.replay_source = "knobs";
    if (s.cached_sidecar.has_tone) {
      s.has_tone = true;
      s.tone_curve = s.cached_sidecar.tone_curve;
    }
  } else if (s.use_dino) {
    const negicc::EmbeddedFile* trt = negicc::find_embedded_backbone(true);
    const negicc::EmbeddedFile* onnx = negicc::find_embedded_backbone(false);
    const negicc::EmbeddedFile* backbone = trt ? trt : onnx;
    if (!backbone) {
      // A bundle holds given gains in its search (pinned_search), so they alone do not turn it off. A print and a
      // density output are made by the search and take no given values: they need the backbone.
      negicc::log_error("This neg_process was built without the DINOv3 backbone of the parameter search (make "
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
    negicc::log_info("Loading DINOv3 backbone %s (backend: %s)...\n", negicc::control_escaped(s.dino_path).c_str(),
             negicc::control_escaped(o.dino_backend).c_str());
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
        if (!negicc::is_regular_file(path))
          throw std::runtime_error(std::string("--dino ") + head + ": " + negicc::control_escaped(path) + " is not a file");
        std::ifstream in(path, std::ios::binary);
        if (!in) throw std::runtime_error(std::string("--dino ") + head + ": cannot read " + negicc::control_escaped(path));
        std::vector<char> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        if (in.bad())
          throw std::runtime_error(std::string("--dino ") + head + ": cannot read all of " + negicc::control_escaped(path));
        return bytes;
      };
      if (!o.dino_adapter.empty()) {
        // The record names the file that ran: adapter.engine behind a TensorRT backbone, adapter.onnx otherwise.
        s.engine.load_adapter_file(o.dino_adapter, 0);  // 0: the program's thread count, as the backbone
        s.head_path[0] = s.engine.adapter_path();
        s.head_fp[0].ok = file_fingerprint(s.head_path[0], s.head_fp[0].size, s.head_fp[0].crc);
      } else {
        std::string adapter_dir;
        const bool using_donor = s.is_bundle && !bundle.donor_bundle_key.empty();
        const std::string profile_name = using_donor          ? bundle.donor_bundle_key
                                         : !o.film_stock.empty() ? o.film_stock
                                         : s.is_bundle        ? bundle.key
                                                              : s.film_prof_arg;
        bool fell_back = false;
        const negicc::EmbeddedFile* a = negicc::find_embedded_adapter(profile_name, adapter_dir, &fell_back);
        if (!a) {
          negicc::log_error("No intent adapter for profile '%s'\n", negicc::control_escaped(profile_name).c_str());
          return 1;
        }
        if (using_donor) {
          negicc::log_info("Intent adapter: using donor %s's adapter (%s) for unprofiled stock %s\n",
                   negicc::control_escaped(bundle.donor_bundle_key).c_str(), adapter_dir.c_str(),
                   negicc::control_escaped(bundle.key).c_str());
        } else if (fell_back) {
          negicc::log_warn("no intent adapter matches profile '%s'; using %s (--dino gives another)\n",
                   negicc::control_escaped(profile_name).c_str(), adapter_dir.c_str());
        }
        // USE_CUDA=1 builds carry the adapter's TensorRT engine beside it (make dinov3_engine).
        const negicc::EmbeddedFile* ae = negicc::find_embedded_file(adapter_dir + "/adapter.engine");
        // 0: the program's thread count, as the backbone.
        s.engine.set_adapter(a->data, a->size, adapter_dir, 0, ae ? ae->data : nullptr, ae ? ae->size : 0);
        // The record names what ran: the engine on the GPU, the .onnx on the CPU.
        const negicc::EmbeddedFile* ran = s.engine.adapter_on_device() ? ae : a;
        s.head_path[0] = std::string("[built-in] ") + ran->name;
        s.head_fp[0] = memory_fingerprint(ran->data, ran->size);
      }
      // The neutral-patch head on the backbone's tokens, for the white-light curve fit's scene-neutral anchors
      // (negicc.h, JointCurveModel::set_scene_neutral): only where the fit runs.
      if (s.fit_curves_active || s.print_fit_curves) {
        std::vector<char> file;
        const void* data = nullptr;
        size_t size = 0;
        std::string name = "[built-in] models/neutral_head/neutral_head.bin";
        if (o.neutral_head_file.empty()) {
          const negicc::EmbeddedFile* f = negicc::find_embedded_file("models/neutral_head/neutral_head.bin");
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
            throw std::runtime_error("--dino neutral: " + negicc::control_escaped(o.neutral_head_file) + ": " + e.what());
          }
          s.neutral_head = name;
          s.head_path[1] = name;
          s.head_fp[1] = memory_fingerprint(data, size);
          negicc::log_info("Neutral head %s\n", negicc::control_escaped(name).c_str());
        }
      }
      // The tone heads read the pooled features and the tokens' spread of one inference (only where the tone stage
      // runs).
      if (s.tone_active && s.engine.needs_adapter()) {
        std::string err;
        if (o.tone_head_file.empty()) {
          const negicc::EmbeddedFile* f = negicc::find_embedded_file("models/tone_head/tone_head.bin");
          if (!f || !s.tone_head.load(f->data, f->size, err)) {
            throw std::runtime_error("the built-in tone heads (models/tone_head/tone_head.bin) " +
                                     (f ? err : std::string("are missing")));
          }
          s.head_path[2] = "[built-in] models/tone_head/tone_head.bin";
          s.head_fp[2] = memory_fingerprint(f->data, f->size);
        } else {
          const std::vector<char> file = read_file(o.tone_head_file, "tone");
          if (!s.tone_head.load(file.data(), file.size(), err))
            throw std::runtime_error("--dino tone: " + negicc::control_escaped(o.tone_head_file) + ": " + err);
          s.head_path[2] = o.tone_head_file;
          s.head_fp[2] = memory_fingerprint(file.data(), file.size());
        }
        s.engine.set_token_spread(true);
        negicc::log_info("Tone heads %s\n", negicc::control_escaped(s.head_path[2]).c_str());
      }
    } catch (const std::exception& e) {
      negicc::log_error("%s\n", negicc::control_escaped(e.what()).c_str());
      return 1;
    }
    negicc::log_info("DINOv3 engine loaded [%s] adapter %s (memory: %.1f MB)\n", s.engine.backend_name(),
           negicc::control_escaped(s.engine.adapter_name()).c_str(), (double)s.engine.memory_bytes() / (1024.0 * 1024.0));
  }
  return 0;
}

// The renderer of the search's passes, where a search runs.
static int prepare_renderer(const Options& o, Setup& s) {
  // --check_renderer checks the bundle search's passes (the scene's or the print's, with the curve fit and the tone
  // plan after it): refused before anything is written where none runs.
  if (o.check_renderer && (!s.bundle_search || !s.replay_source.empty())) {
    negicc::log_error("--check_renderer needs the bundle search to run: not with given values, recorded curves or a recorded "
              "tone curve, or a single ICC profile\n");
    return 1;
  }
  // The search's renderer, made only where a search runs (search_renderer): with --check_renderer the comparison where
  // a device runs this build's kernels (else the pass-through renderer alone), else the GPU's.
  if (s.bundle_search && s.replay_source.empty()) {
    if (o.check_renderer) {
      if (negicc::gpu_device_available()) s.renderer = std::make_unique<negicc::CompareRenderer>();
    } else if (search_runs_on_gpu(o)) {
      s.renderer = std::make_unique<negicc::GpuRenderer>();
    }
  }
  return 0;
}

// --skin: refused before anything is read where the stage cannot run.
static int prepare_skin(const Options& o, const Setup& s) {
  if (!o.skin) return 0;
  if (s.density) {
    negicc::log_error("--skin adjusts a picture's skin; a density output (-P statusm, rp180 or apd) is not a picture\n");
    return 1;
  }
  if (o.colorspace != "srgb" && o.colorspace != "srgb-g10" && o.colorspace != "srgb-linear" &&
      o.colorspace != "clay" && o.colorspace != "large") {
    negicc::log_error("--skin needs -P srgb, srgb-g10, clay or large: it reads the finished picture in one of these "
              "encodings (not an ICC output profile, and not a conversion without -P)\n");
    return 1;
  }
  if (!negicc::find_embedded_backbone(true) && !negicc::find_embedded_backbone(false)) {
    negicc::log_error("--skin finds the skin with the DINOv3 backbone, which this neg_process was built without (make "
              "dinov3_model, or make dinov3_engine for USE_CUDA=1, then rebuild)\n");
    return 1;
  }
  if (!negicc::find_embedded_file(std::string(kSkinAdapterDir) + "/adapter.onnx")) {
    negicc::log_error("--skin runs the backbone with the Portra 400 intent adapter (%s), which this neg_process was built "
              "without\n", kSkinAdapterDir);
    return 1;
  }
  // The stage loads the backbone after the conversion where the search did not load it: a backend it would refuse is
  // refused here.
  if (o.dino_backend != "auto" && o.dino_backend != "cpu" && o.dino_backend != "gpu") {
    negicc::log_error("--dino_backend: '%s' is not auto, cpu or gpu\n", negicc::control_escaped(o.dino_backend).c_str());
    return 1;
  }
  if (o.skin_head_file.empty() && !negicc::find_embedded_file(kSkinHeadFile)) {
    negicc::log_error("--skin needs the skin head (%s), which this neg_process was built without; --dino skin:<file> gives "
              "one\n", kSkinHeadFile);
    return 1;
  }
  // A head given by --dino is read here once, so that a file that is not a skin head stops the run before the
  // conversion it would follow.
  if (!o.skin_head_file.empty()) {
    std::ifstream in(o.skin_head_file, std::ios::binary);
    const std::vector<char> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    negicc::SkinHead head;
    std::string why;
    if (!in || in.bad() || !head.load(bytes.data(), bytes.size(), why) || head.in_dim() != 768) {
      negicc::log_error("--dino skin: %s: %s\n", negicc::control_escaped(o.skin_head_file).c_str(),
                why.empty() ? "cannot be read as a skin head of 768-D tokens" : why.c_str());
      return 1;
    }
  }
  return 0;
}

int prepare(const Options& o, Setup& s) {
  if (o.check_renderer) negicc::cpu_pass_hook = negicc::audit_cpu_pass;
  if (!o.flat.empty()) {
    std::string err;
    s.flat_field = negicc::read_flat_field(o.flat, s.flat_measured, err);
    if (!s.flat_field) {
      negicc::log_error("%s\n", negicc::control_escaped(err).c_str());
      return 1;
    }
    if (const auto& m = s.flat_measured) {
      negicc::log_info("Flat field measured from %s: gate x %d-%d, y %d-%d (half-size px), measured x %d-%d, y %d-%d; centre "
               "R=%.0f G=%.0f B=%.0f (%.0f%% of the clip at the brightest); vignetting %.2f EV; roughness %.2f%%\n",
               negicc::control_escaped(o.flat).c_str(), m->gate_x0, m->gate_x1, m->gate_y0, m->gate_y1, m->interior_x0,
               m->interior_x1, m->interior_y0, m->interior_y1, m->centre_level[0], m->centre_level[1],
               m->centre_level[2],
               100.0 * std::max({m->centre_level[0], m->centre_level[1], m->centre_level[2]}) / m->clip_level,
               m->vignetting_ev, 100.0 * m->roughness);
      if (m->clipped_fraction > 0)
        negicc::log_warn("The flat field image clips in %.2f%% of a block's samples: expose it darker\n",
                 100.0 * m->clipped_fraction);
    }
  }

  if (int rc = prepare_profile(o, s)) return rc;
  if (int rc = prepare_light(o, s)) return rc;
  if (int rc = prepare_density(o, s)) return rc;
  if (int rc = prepare_skin(o, s)) return rc;
  if (int rc = prepare_print(o, s)) return rc;
  if (int rc = prepare_crosstalk(o, s)) return rc;
  if (int rc = plan_search(o, s)) return rc;
  if (int rc = prepare_replay(o, s)) return rc;
  if (int rc = load_search_networks(o, s)) return rc;
  if (int rc = prepare_renderer(o, s)) return rc;
  return 0;
}

// ---- finish_search_passes: after the search's last pass -------------------------------------------------------------

int finish_search_passes(const Options& o, Setup& s) {
  if (auto* g = dynamic_cast<negicc::GpuRenderer*>(s.renderer.get())) {
    if (g->binds + g->renders + g->clips > 0) {
      negicc::log_info("GPU renderer: %ld binds, %ld renders and %ld clip passes on the device\n", g->binds, g->renders,
               g->clips);
    }
    g->release_frame();
  }
  if (auto* cmp = dynamic_cast<negicc::CompareRenderer*>(s.renderer.get())) {
    negicc::log_info("Renderer comparison, GPU against CPU: %s\n", cmp->summary().c_str());
    cmp->gpu.release_frame();
    if (!cmp->within_tolerance()) {
      negicc::log_error("Renderer comparison: a GPU pass is outside the tolerance (a render's mean change in L* or a zone "
                "mean %g, a share or a histogram bin %g %%, a median %g L*), a value is not finite, or no pass ran; "
                "nothing is written\n", negicc::CompareRenderer::kCompareMeanDL, negicc::CompareRenderer::kCompareShare,
                negicc::CompareRenderer::kCompareMedianL);
      return 1;
    }
  }
  if (o.check_renderer) {
    const negicc::PassAudit& pa = negicc::pass_audit();
    negicc::log_info("Renderer check: %ld binds, %ld previews and %ld clip passes through the renderer; %ld passes of the "
             "search outside it\n", pa.binds, pa.renders, pa.clips, pa.outside);
    if (pa.outside > 0) {
      negicc::log_error("Renderer check: %ld passes of the search ran outside the renderer\n", pa.outside);
      return 1;
    }
    if (pa.binds + pa.renders + pa.clips == 0) {
      negicc::log_error("Renderer check: no pass of the search ran, so nothing was checked\n");
      return 1;
    }
    if (!dynamic_cast<negicc::CompareRenderer*>(s.renderer.get()))
      negicc::log_info("Renderer check: no CUDA device that runs this build's GPU passes, so none was compared with the GPU\n");
  }
  return 0;
}

// ---- decode: Setup and the input in, Scan out -----------------------------------------------------------------------
// The scan read and analysed at half size: the film base, the frame, the search (or a replay's or a reused result)
// and the stages after it.

// --target, -E, --gain_g and --gain_b on a pinned search (Setup::pinned_search): held by the search and the curve
// fit, which solve the rest.
static void set_search_pins(const Options& o, const Setup& s, negicc::ParamSearchOptions& opts) {
  if (!s.pinned_search) return;
  opts.pin_target = s.manual_target_idx;
  if (o.exposure_given) opts.pin_mask |= negicc::PIN_E;
  if (o.gain_g_given) opts.pin_mask |= negicc::PIN_G;
  if (o.gain_b_given) opts.pin_mask |= negicc::PIN_B;
  opts.pin_e = o.exposure_comp;
  opts.pin_g = o.gain_g;
  opts.pin_b = o.gain_b;
}


// What the warnings about an estimated or clipped film base offer on TriLED: a capture of this roll's unexposed film
// (--film_base), which parse_options takes with a single CFA RAW or a pixel shift capture alone (prepare refuses it on
// white light).
static const char* triled_base_remedy(const Options& o) {
  return o.input_mode == negicc::InputMode::kRaw ? "give --film_base <capture of this roll's unexposed film>"
                                         : "a capture of this roll's unexposed film (--film_base) needs the frame as "
                                           "a single CFA RAW or a pixel shift capture";
}

// The same on white light: a capture (--film_base) on a single CFA RAW, or the rebate the frame detector finds on the
// whole scan (whatever --roi crops), which it looks for on a single RAW, linear DNG or RGB file (read_base).
static const char* white_base_remedy(const Options& o) {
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
static std::string rebate_reason(const negicc::FilmBaseDetection& fb) {
  return fb.reason.empty() ? std::string() : " (the detector: " + fb.reason + ")";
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

// ---- The search's shadow alternative: its own stages after the search, and the choice in solve -------------------

// The state the stages after the search leave for one candidate (ShadowCandidate), and putting it back.
static void capture_candidate(const Setup& s, const Scan& scan, ShadowCandidate& k) {
  static_cast<CandidateState&>(k) = scan.cand;
  k.auto_res.shadow = negicc::ShadowAlternative{};
  k.prof_idx = scan.cand.auto_res.target_idx;
  k.prof = s.bundle.targets[k.prof_idx].film_prof;
}
static void restore_candidate(Setup& s, Scan& scan, const ShadowCandidate& k) {
  scan.cand = static_cast<const CandidateState&>(k);
  s.bundle.targets[k.prof_idx].film_prof = k.prof;
}
// Switches the pipeline's state from candidate from to candidate to: from's bracket back to its profile before the
// stages (the curve fit composes its curves into the bracket's tables), then to's state.
static void switch_candidate(Setup& s, Scan& scan, const ShadowCandidate& from, const ShadowCandidate& to) {
  s.bundle.targets[from.prof_idx].film_prof = from.prof0;
  restore_candidate(s, scan, to);
}

// The bracket of given values (the search's is its own): on a bundle without the search, --target, with -E and
// both gains (prepare).
static int given_target_idx(const Setup& s) { return s.is_bundle ? s.manual_target_idx : -1; }

// A frame that is the whole image (--roi auto that fell back, or a given --roi that is the whole image, as --roi
// auto's fallback records it, so that its replay fits the same): the grid may hold rebate, bare light or holder,
// which the curve fit and its re-anchoring leave out (ParamSearchOptions::fallback_crop). A base given on white light
// (a capture, or a previous run's) is unexposed film as a rebate is, so cells at its level are left out too.
static void set_fit_frame(const Options& o, const Setup& s, const Scan& scan, negicc::ParamSearchOptions& p) {
  p.fallback_crop = o.roi_auto ? scan.frame_det.conf < negicc::kLowFrameConfidence : scan.has_roi && scan.frame_is_whole;
  p.film_base_is_rebate = scan.film_base.is_rebate() || (s.white_light && scan.has_given_base);
}

// The previous run's Auto result (bracket and its final E, g, b; with fitted curves, the re-metered E and the fit's
// g, b on the combined profile the curves were replayed into) in place of the search.
static void restore_cached_auto(Setup& s, Scan& scan) {
  if (!s.print_id.empty() && std::isfinite(s.cached_sidecar.print_a))
    s.print_a = s.cached_sidecar.print_a;
  scan.cand.auto_res.target_idx = s.cached_sidecar.target_idx;
  scan.cand.auto_res.target_name = s.cached_sidecar.target_name;
  scan.cand.auto_res.params = {s.cached_sidecar.base_e, s.cached_sidecar.base_g, s.cached_sidecar.base_b, 1.0f};
  scan.has_auto_res = true;
}

// What the warnings about a film base read from a clipped scan offer: a shorter scan, and a capture of unexposed film
// where it is taken (a single CFA RAW, on either light).
static const char* clipped_base_remedy(const Options& o) {
  return o.input_mode == negicc::InputMode::kRaw ? "give --film_base <capture of unexposed film> or scan at a shorter exposure"
                                         : "scan at a shorter exposure";
}

// A film base read from the scan's rebate while the light around the film clipped (the frame detector's record): a
// scan that long can make the rebate read wrong, though no sample of it is at the clip. A base from the thinnest film
// is not said to be: on scans where both are read it agrees with the rebate. Said once, after the conversion's last
// reading of the base (white light reads it twice, before and after the camera channels' balance). A rebate the
// sensor clipped is never the base (detect_base refuses it and says so).
static void warn_base_from_clipped_light(const Options& o, const Scan& scan) {
  const negicc::FilmBaseDetection& fb = scan.film_base;
  if (scan.has_given_base || !fb.is_rebate() || !fb.light_clipped) return;
  negicc::log_warn("the light around the frame is clipped, so the film base read from the scan (the rebate) may be wrong; "
           "%s\n", clipped_base_remedy(o));
}

// The film base read from the scan for a bundle conversion (the film base detector part of negicc.h): from the
// whole half-size image (flat field applied) and the frame detector's base patch on the full image, as the companion
// application's Auto reads it. On the zero-copy CFA path (Sony RAWs, pixel shift) that is the station's reading; the
// white-light decode runs the detector on the mosaic before decoding it (find_frame), as the station's does;
// white-light RGB files run it on the full RGB image and accept the rebate only when physical film bounds are found
// (rgb_rebate_detection_trusted), while TriLED RGB files and three captures stay on the statistics.
// A film base given in its place (--film_base's capture, or a previous run's: Scan::has_given_base) is taken as it
// is.
// |white|: the clipping level of half's samples before its flat field (the film base detector part of negicc.h).
static void detect_base(const Options& o, const Setup& s, Scan& scan, const negicc::RgbView& half,
                        const negicc::FrameDetection* det, int sensor_w, int sensor_h, float white) {
  if (!s.is_bundle) return;
  if (scan.has_given_base) {  // --film_base's capture, or a previous run's: logged where it was read
    scan.film_base = scan.given_base;
    // The scan's own light (tri,...): a capture read by this run is under the scan's light, at the scan's exposure; the
    // base the conversion takes is that under the profile's light, as the scan's pixels are (a previous run's is
    // already).
    if (scan.has_base_capture && adapts_light(s) && white > 0.0f) {
      negicc::FilmBaseDetection& fb = scan.film_base;
      double adapted[3];
      negicc::adapt_light_rgb(s.light_adapt.c, white, fb.rgb, adapted);
      double back[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
      if (s.bundle.has_crosstalk) negicc::invert3(s.bundle.crosstalk_matrix_d, back);
      for (int c = 0; c < 3; ++c) {
        fb.rgb[c] = adapted[c];
        fb.decode_rgb[c] = back[c * 3] * adapted[0] + back[c * 3 + 1] * adapted[1] + back[c * 3 + 2] * adapted[2];
      }
      negicc::log_info("Film base (capture) under the profile's light (--light_source tri,...): R=%.1f G=%.1f B=%.1f\n",
               fb.rgb[0], fb.rgb[1], fb.rgb[2]);
    }
    return;
  }
  const double* xt = (s.bundle.has_crosstalk && !s.white_light) ? s.bundle.crosstalk_matrix_d : nullptr;
  const bool found = negicc::detect_film_base(half, det, sensor_w, sensor_h, xt, white, scan.film_base);
  const negicc::FilmBaseDetection& fb = scan.film_base;
  // A base at the sensor's clip: the rebate's patch refused for it, or the thinnest film the base is then read
  // from at the clip itself.
  const bool from_thinnest = found && fb.source == negicc::kFilmBaseSourceStatistics;
  const char* clip_remedy = clipped_base_remedy(o);
  if (from_thinnest && fb.thinnest_clipped) {
    negicc::log_warn("the scan clips its film base (%s at the sensor's clip): the base read from it is the clip, below the "
             "true base; %s\n",
             fb.rebate_clipped ? "the rebate and the thinnest film are" : "the thinnest film is", clip_remedy);
  } else if (fb.rebate_clipped) {
    negicc::log_warn("the scan clips its film base (the rebate is at the sensor's clip): the base is read from %s instead, "
             "below the true base; %s\n",
             found ? "the thinnest film" : "the profile bundle", clip_remedy);
  }
  if (found) {
    negicc::log_info("Film base (%s): R=%.1f G=%.1f B=%.1f\n", fb.source.c_str(), fb.rgb[0], fb.rgb[1], fb.rgb[2]);
  } else {
    negicc::log_info("Film base: none read from the scan; the bundle's\n");
  }
}

// --roi auto's frame: the detected crop, or the whole full_w x full_h image when the detection is not confident.
static void take_detected_frame(Scan& scan, int full_w, int full_h) {
  if (scan.frame_det.conf < negicc::kLowFrameConfidence) {
    scan.roi[0] = 0;
    scan.roi[1] = 0;
    scan.roi[2] = full_w;
    scan.roi[3] = full_h;
  } else {
    for (int i = 0; i < 4; ++i) scan.roi[i] = scan.frame_det.crop[i];
  }
  scan.has_roi = true;
}

static void solve_tone_plan(Scan& scan, bool verbose) {
  // The descriptors of the final render's preview, and the curve between them and the heads' predictions.
  scan.cand.tone_plan = negicc::TonePlanCurve{};
  scan.cand.tone_stage_ran = true;
  negicc::ToneStagePlan& tp = scan.cand.tone_stage;
  if (tp.skipped || tp.preview.empty()) return;
  const size_t npx = tp.preview.size() / 3;
  scan.cand.tone_plan.render = negicc::tone_descriptors(tp.preview.data(), npx);
  scan.cand.tone_plan.curve = tone_plan(scan.cand.tone_plan.render, tp.pred_mean[negicc::ToneHead::kL2],
                                        tp.pred_mean[negicc::ToneHead::kL98], tp.pred_mean[negicc::ToneHead::kR9010], 1.0,
                                        &scan.cand.tone_plan.targets);
  tp.planned = true;
  scan.cand.has_tone = true;
  scan.cand.tone_curve = scan.cand.tone_plan.curve;
  if (verbose) {
    const negicc::TonePlanCurve& t = scan.cand.tone_plan;
    negicc::log_info("Tone: L2 %.1f -> %.1f, L98 %.1f -> %.1f, L90-L10 %.1f -> %.1f; curve black %.2f white %.2f "
             "gamma %.3f contrast %.3f\n",
             (float)t.render.L2, (float)t.targets.L2, (float)t.render.L98, (float)t.targets.L98,
             (float)t.render.range(), (float)t.targets.range, (float)t.curve.black, (float)t.curve.white,
             (float)t.curve.gamma, (float)t.curve.contrast);
  }
}

// Logs --roi auto's detection, and warns when it fell back or the frame is vertical and not turned.
static void print_frame_detection(const Setup& s, const Scan& scan) {
  const negicc::FrameDetection& det = scan.frame_det;
  const char* axis_name = det.axis == 'h' ? "h" : (det.axis == 'v' ? "v" : "undecided");
  negicc::log_info("Film frame: axis=%s format=%s orientation=%s rotation=%.2f deg gaps=%d frames=%d conf=%.2f%s%s\n",
         axis_name, negicc::film_format_name(det.format), det.orientation.c_str(), det.rotation_deg,
         det.n_gaps, 1 + (int)det.secondaries.size(), det.conf,
         det.reason.empty() ? "" : " reason: ", det.reason.c_str());
  if (det.n_gaps > 0) {
    negicc::log_info("  Gaps (sensor px):");
    for (int g = 0; g < 2; ++g)
      if (det.gaps[g][0] >= 0) negicc::log_info(" [%d, %d]", det.gaps[g][0], det.gaps[g][1]);
    negicc::log_info("\n");
  }
  negicc::log_info("  Frame (sensor px): x=%d y=%d w=%d h=%d (frame centre %.1f, %.1f, size %.1f x %.1f, %.1f px/mm)\n",
         scan.roi[0], scan.roi[1], scan.roi[2], scan.roi[3], det.primary.rect.cx,
         det.primary.rect.cy, det.primary.rect.w, det.primary.rect.h, det.px_per_mm);
  for (const negicc::FilmFrame& f : det.secondaries)
    negicc::log_info("  Frame %+d (sensor px): visible x=%d y=%d w=%d h=%d (%.0f%% of a frame)\n", f.index, f.visible[0],
           f.visible[1], f.visible[2], f.visible[3], 100.0f * f.visible_fraction);
  if (det.conf < negicc::kLowFrameConfidence) {
    negicc::log_warn("low detection confidence (conf=%.2f%s%s); falling back to the full sensor frame\n",
             det.conf, det.reason.empty() ? "" : ", reason: ", det.reason.c_str());
  }
  if (s.use_dino && det.axis == 'v' && scan.rot_cw == 0) {
    negicc::log_warn("axis=v, rot=0 (vertical frame without rotation may degrade DINOv3 intent accuracy)\n");
  }
}

namespace {

// decode's locals that its functions share (the film base's reading, the frame finders, the analysis), held by
// decode and passed to them.
struct DecodeShared {
  // The frame detection the film base reads with a given --roi on the white-light decode (find_frame, below).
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

}  // namespace

// The curve fit's roll-off is the export's where no scene CLUT fit was composed after it: the curve fit measures it
// before the CLUT fit (which is composed for it), and the export's is measured on the table with the CLUT fit in it,
// as a run that reuses the record, or gives the knobs, measures it.
static bool curve_fit_rolloff_stands(const Scan& scan) {
  return scan.cand.has_curve_params && scan.cand.curve_fit.rolloff_measured && !scan.cand.clut_fit.clut_fit;
}

static bool scene_clut_fit_done(const Options& o, const negicc::ClutFitResult& m);

// Curve-fit options for this scan: default options for every calibrated camera RAW, linear DNG and ICC-tagged
// orange-mask scan (bit-exact unchanged), and guarded options for uncalibrated white-light C-41 RGB files.
static negicc::CurveFitOptions curve_fit_options_for(const Scan& scan) {
  return scan.uncalibrated_rgb.active ? negicc::uncalibrated_rgb_curve_fit_options() : negicc::CurveFitOptions{};
}

// --brightness on a scene held at the print's exposure whose picture has a curve fit or a CLUT fit
// (solve_knobs_and_rolloff): those fits made again on again, the balance searched at the knob's E (its slot holds the
// profile at t, nothing composed), as stages_after_search makes them after the search, without the tone stage's plan,
// and composed into the slot. fitted: the fits' E (held), g and b. The curves go to Scan::cand's knob_curves and the
// slot before them to curves_base_prof (where the knobs re-anchor them); the record keeps the run's fits without the
// knobs (input_curves, curve_fit, clut_fit), which a run of --tint or --warmth alone on it reuses.
static bool refit_after_balance(const Options& o, Setup& s, Scan& scan, const negicc::RgbView& frame,
                                double scan_shutter_s, double scan_iso, const negicc::ParamSearchOptions& search_opts,
                                const negicc::ParamSearchResult& again, negicc::ConversionParams& fitted) {
  negicc::ProfileBundle& bundle = s.bundle;
  const double t0 = omp_get_wtime();
  const int encoding = (decides_as_srgb(o.colorspace) || s.density) ? negicc::ENCODE_SRGB : negicc::ENCODE_SRGB_LINEAR;
  negicc::ParamSearchOptions opts = search_opts;
  set_search_pins(o, s, opts);
  negicc::ClutFitResult clut;
  fitted = again.params;
  scan.cand.knob_curves = negicc::InputCurves{};
  if (s.fit_curves_active) {
    scan.cand.curves_base_idx = again.target_idx;
    scan.cand.curves_base_prof = bundle.targets[again.target_idx].film_prof;
    set_fit_frame(o, s, scan, opts);
    negicc::CurveFitResult fit;
    if (!negicc::run_curve_fit(bundle, s.engine, frame, scan_shutter_s, scan_iso, opts, again, curve_fit_options_for(scan),
                       encoding, nullptr, fit, s.fit_clut_active ? &clut : nullptr, keeps_outside_srgb(o, s))) {
      negicc::log_error("Fitting the input curves again at the exposure --brightness gives failed\n");
      return false;
    }
    if (s.fit_clut_active && !scene_clut_fit_done(o, clut)) return false;
    fitted = fit.params;
    scan.cand.knob_curves = fit.fit.curves;
  } else {
    // The CLUT fit alone, at the roll-off measured on the search's result (scene_clut_fit_unfitted).
    const float x_hi = encoding == negicc::ENCODE_SRGB
                           ? negicc::measure_rolloff_x_hi(bundle, again.target_idx, frame, scan_shutter_s, scan_iso,
                                                  again.params.e, again.params.g, again.params.b,
                                                  negicc::ParamSearchOptions{}.crop_ratio, nullptr, scan.film_base_rgb(),
                                                  search_renderer(o, s))
                           : 1.0f;
    if (!run_scene_clut_fit(bundle, s.engine, frame, scan_shutter_s, scan_iso, opts, again, encoding, x_hi, clut,
                            keeps_outside_srgb(o, s))) {
      negicc::log_error("The CLUT fit failed\n");
      return false;
    }
    if (!scene_clut_fit_done(o, clut)) return false;
  }
  negicc::log_info("Fits made again at the brightness's E %.4f: g %.4f b %.4f (%.0f ms)\n", fitted.e, fitted.g, fitted.b,
           (omp_get_wtime() - t0) * 1000.0);
  return true;
}

// The bracket's final E, g, b: Auto's (or the curve fit's) or the given values, moved by --brightness, --tint and
// --warmth when given (grey-point knobs, solved on the bracket's profile, combined when curves apply); then the
// highlight roll-off measured at them, on the bracket as it renders (its curves and its CLUT fit composed).
static bool solve_knobs_and_rolloff(const Options& o, Setup& s, Scan& scan, const negicc::RgbView& frame,
                                    double scan_shutter_s, double scan_iso) {
  negicc::ProfileBundle& bundle = s.bundle;
  const int target_idx = scan.has_auto_res ? scan.cand.auto_res.target_idx : given_target_idx(s);
  const float base_e = scan.has_auto_res ? scan.cand.params().e : o.exposure_comp;
  const float base_g = scan.has_auto_res ? scan.cand.params().g : o.gain_g;
  const float base_b = scan.has_auto_res ? scan.cand.params().b : o.gain_b;
  float e = base_e, g = base_g, b = base_b;
  // Why solve_grey_knobs failed on bracket target_idx's profile (combined: with the fitted input curves).
  auto knob_failure = [&](const negicc::KnobSolveResult& r, bool combined) {
    const std::string name = negicc::control_escaped(bundle.targets[target_idx].name);
    if (!(base_e > 0.0f) || !(base_g > 0.0f) || !(base_b > 0.0f)) {
      negicc::log_error("--brightness, --tint and --warmth move E, g and b from the bracket's, and %s's are not all positive "
                "(E %g g %g b %g)\n", name.c_str(), base_e, base_g, base_b);
      return;
    }
    negicc::log_error("--brightness, --tint and --warmth move the grey that %s renders as neutral L* 50, and none was found "
              "on its profile%s: the grey-point solve ended %.2f dE76 from L* 50 a* 0 b* 0. Convert without the "
              "knobs%s\n", name.c_str(), combined ? " combined with the fitted input curves" : "", r.grey_miss,
              combined ? ", or with --fit_curves off" : "");
  };
  // On a print the knobs act on the print's own A, g and b, solved on its profile; E held.
  // A density output's knobs move its print CLFs (search_density_print), not its suggested balance.
  const bool knobs_here = o.knobs_given && !s.density;
  if (knobs_here && !s.print_id.empty() && std::isfinite(s.print_a) &&
      (bundle.targets.empty() || (target_idx >= 0 && target_idx < (int)bundle.targets.size()))) {
    scan.cand.knob_base[0] = base_e;
    scan.cand.knob_base[1] = base_g;
    scan.cand.knob_base[2] = base_b;
    scan.cand.knob_base_a = s.print_a;
    negicc::PrintKnobResult pk;
    if (!negicc::solve_print_knobs(s.print, s.print_a, base_g, base_b, o.brightness, o.tint, o.warmth, pk)) {
      negicc::log_error("Failed to solve the knobs on the print\n");
      return false;
    }
    s.print_a = pk.a;
    scan.cand.knob_res.e = base_e;
    scan.cand.knob_res.g = pk.g;
    scan.cand.knob_res.b = pk.b;
    scan.cand.knob_res.limited = pk.limited;
    for (int i = 0; i < 3; ++i) scan.cand.knob_res.grey_lab[i] = pk.grey_lab[i];
    scan.cand.has_knob_res = true;
    scan.cand.has_plain = s.tone_active && !s.has_cached_sidecar;  // the print without them: knob_base_a, base g, b
    negicc::log_info("Knobs on the print: A %.4f -> %.4f, g %.4f -> %.4f, b %.4f -> %.4f (E %.4f held); the grey L* %.3f "
             "a* %.3f b* %.3f%s\n", scan.cand.knob_base_a, pk.a, base_g, pk.g, base_b, pk.b, base_e, pk.grey_lab[0],
             pk.grey_lab[1], pk.grey_lab[2], pk.limited ? " (limited)" : "");
    return true;
  }
  if (knobs_here && target_idx >= 0 && target_idx < (int)bundle.targets.size()) {
    // Where the tone stage runs and no record is replayed, the conversion without the knobs (Scan::has_plain),
    // which its clip check is made on: the roll-off as a run without them measures it, and the bracket's profile
    // before the knobs re-anchor its curves in place.
    if (s.tone_active && !s.has_cached_sidecar && s.print_id.empty()) {
      if (curve_fit_rolloff_stands(scan)) {
        scan.cand.plain_x_hi = scan.cand.curve_fit.x_hi;
        scan.cand.plain_q995 = scan.cand.curve_fit.x_hi_q995;
      } else {
        scan.cand.plain_x_hi = negicc::measure_rolloff_x_hi(bundle, target_idx, frame, scan_shutter_s, scan_iso, base_e, base_g,
                                               base_b, negicc::ParamSearchOptions{}.crop_ratio, &scan.cand.plain_q995,
                                               scan.film_base_rgb(), search_renderer(o, s));
      }
      scan.cand.has_plain_prof = target_idx == scan.cand.curves_base_idx && scan.cand.input_curves.active();
      if (scan.cand.has_plain_prof) {
        scan.cand.plain_prof = bundle.targets[target_idx].film_prof;
      }
      scan.cand.has_plain = true;
    }
    scan.cand.knob_base[0] = base_e;
    scan.cand.knob_base[1] = base_g;
    scan.cand.knob_base[2] = base_b;
    // A scene held at the print's exposure (brightness_searches_balance): its g and b are what the search finds with
    // E held, and they depend on E. The grey-point solve moves g and b with E so that one grey stays neutral, which
    // is not the balance the search finds at the new E (on one RGB-LED portrait at +0.6 stop: g 1.26 to 1.18 and b
    // 1.13 to 1.07 by the solve, 1.22 and 1.09 by the search, and the skin 1.1 to 1.3 a* greener with the solve's).
    // So: brightness alone gives E, the scene's balance is searched again with that E held, and tint and warmth move
    // the result of that. Where the curve fit or the CLUT fit ran after the search (white light by default), their
    // result is the picture's balance, and it depends on E too: they are made again on the balance searched at that
    // E, as after the search (without the tone stage's plan, which stays the one of the picture without the knobs),
    // and tint and warmth move their result, as on any curves.
    const bool balance_again = brightness_searches_balance(o, s) && scan.has_auto_res &&
                               scan.cand.auto_res.print_exposure && scan.has_scene_searched_prof;
    // The fits made again at the knob's E (refit), and what the knobs then move: the curves the bracket renders
    // through, the E, g and b they are anchored at and the brightness still to apply (none after a refit).
    const bool refit = balance_again && (s.fit_curves_active || s.fit_clut_active);
    const negicc::InputCurves* moved_curves = &scan.cand.input_curves;
    float from[3] = {base_e, base_g, base_b};
    float knob_brightness = o.brightness;
    negicc::ParsedFilmProfile plain_slot;   // with refit: the slot as the picture without the knobs renders through it
    if (balance_again) {
      const double t0 = omp_get_wtime();
      negicc::ParsedFilmProfile& slot = bundle.targets[target_idx].film_prof;
      if (refit) {
        plain_slot = slot;
        // The tone stage's check is made on the picture without the knobs, through its own fits (Scan::has_plain).
        if (scan.cand.has_plain && !scan.cand.has_plain_prof) {
          scan.cand.plain_prof = plain_slot;
          scan.cand.has_plain_prof = true;
        }
      }
      slot = scan.scene_searched_prof;   // the profile at t as the search rendered through it, nothing composed
      const negicc::ConversionParams& sp = scan.cand.auto_res.params;   // the search's own result
      negicc::KnobSolveResult at;
      if (!negicc::solve_grey_knobs(slot.data, sp.e, sp.g, sp.b, o.brightness, 0.0f, 0.0f, at)) {
        knob_failure(at, false);
        return false;
      }
      negicc::ParamSearchOptions so;
      so.renderer = search_renderer(o, s);
      if (o.dino_iters_given) so.max_steps = so.print_max_steps = o.dino_iters;
      so.film_base_rgb_d = scan.film_base_rgb();
      so.film_base_from_scan = so.film_base_rgb_d != nullptr;
      negicc::ParamSearchResult again;
      if (!search_scene_balance_at(bundle, s.engine, frame, scan_shutter_s, scan_iso, so, scan.cand.auto_res, at.e,
                                   again)) {
        negicc::log_error("The scene's balance could not be searched again at the exposure --brightness gives\n");
        return false;
      }
      scan.cand.has_knob_searched = true;
      scan.cand.knob_searched[0] = at.e;
      scan.cand.knob_searched[1] = again.params.g;
      scan.cand.knob_searched[2] = again.params.b;
      scan.cand.knob_searched_residual = again.residual;
      negicc::log_info("Brightness on the scene at the print's exposure: E %.4f -> %.4f held, and the balance searched again "
               "there: g %.4f -> %.4f, b %.4f -> %.4f, residual %.4f (%.0f ms)\n", sp.e, at.e, sp.g,
               again.params.g, sp.b, again.params.b, again.residual, (omp_get_wtime() - t0) * 1000.0);
      negicc::ConversionParams fitted = again.params;   // the result the fits make (E held by both), or the search's
      if (refit && !refit_after_balance(o, s, scan, frame, scan_shutter_s, scan_iso, so, again, fitted)) return false;
      const negicc::ProfileData& prof = slot.data;   // the profile at t, with the fits made again composed into it
      if (refit && o.tint == 0.0f && o.warmth == 0.0f) {
        // Nothing moves the fits' result: the picture is theirs.
        scan.cand.knob_res = negicc::KnobSolveResult{};
        scan.cand.knob_res.e = fitted.e;
        scan.cand.knob_res.g = fitted.g;
        scan.cand.knob_res.b = fitted.b;
      } else if (!negicc::solve_grey_knobs(prof, fitted.e, fitted.g, fitted.b, 0.0f, o.tint, o.warmth, scan.cand.knob_res)) {
        knob_failure(scan.cand.knob_res, refit && scan.cand.knob_curves.active());
        return false;
      }
      scan.cand.knob_res.limited = scan.cand.knob_res.limited || at.limited;
      // The record's grey: the one the base renders as neutral L* 50, through the final E, g and b (with refit, the
      // base through its own fits, the final through the fits made again; set again after tint and warmth below).
      const float to[3] = {scan.cand.knob_res.e, scan.cand.knob_res.g, scan.cand.knob_res.b};
      negicc::knob_grey_lab(refit ? plain_slot.data : prof, prof, from, to, scan.cand.knob_res.grey_lab);
      if (refit) {
        // tint and warmth move the fits' result, on their curves (re-anchored below): the brightness is in it.
        moved_curves = &scan.cand.knob_curves;
        from[0] = fitted.e;
        from[1] = fitted.g;
        from[2] = fitted.b;
        knob_brightness = 0.0f;
        scan.cand.has_knob_curves = scan.cand.knob_curves.active();
      }
    } else if (!negicc::solve_grey_knobs(bundle.targets[target_idx].film_prof.data, base_e, base_g, base_b, o.brightness,
                                 o.tint, o.warmth, scan.cand.knob_res)) {
      // The bracket the curves apply to renders through its combined profile here.
      knob_failure(scan.cand.knob_res, target_idx == scan.cand.curves_base_idx && scan.cand.input_curves.active());
      return false;
    }
    scan.cand.has_knob_res = true;
    e = scan.cand.knob_res.e;
    g = scan.cand.knob_res.g;
    b = scan.cand.knob_res.b;
    // The knobs moved E, g and b off the anchor of the curves the bracket renders through (fitted, recorded or a
    // previous run's): re-anchor them there and compose the bracket's input tables again from its un-curved ones, so
    // the curves stay on the film densities they were fitted to.
    //
    // The knobs were solved on the profile at the base's anchor, and the re-anchored curves change it: the grey then
    // missed its target (on two white-LED frames up to 0.08 stop and 5 a* for a 0.5 stop brightness). So, until the
    // gains hold still (each within kKnobTol of the previous pass, at most kMaxKnobPasses): the knobs solved on the
    // re-anchored profile for the same grey (the one the base's profile renders as neutral L* 50), and the curves
    // re-anchored at that result. Each pass cuts the miss about fourfold.
    // After a refit with no tint or warmth nothing moved the fits' result, which their curves are anchored at.
    const bool curves_here = target_idx == scan.cand.curves_base_idx && moved_curves->active() &&
                             !(refit && o.tint == 0.0f && o.warmth == 0.0f);
    if (curves_here) {
      constexpr int kMaxKnobPasses = 8;
      constexpr float kKnobTol = 1e-4f;
      negicc::ParsedFilmProfile& prof = bundle.targets[target_idx].film_prof;
      negicc::ParsedFilmProfile grey_prof = prof;  // at the base's anchor: its neutral L* 50 is the grey
      negicc::ParamSearchOptions ro;
      ro.film_base_rgb_d = scan.film_base_rgb();
      ro.film_base_from_scan = ro.film_base_rgb_d != nullptr;
      set_fit_frame(o, s, scan, ro);
      const negicc::InputCurves curves0 = *moved_curves;   // knob_curves takes each pass's
      float scale[2] = {1.0f, 1.0f};
      auto reanchor_at = [&](const float to[3]) {
        if (!negicc::reanchor_input_curves(bundle, s.engine, target_idx, frame, scan_shutter_s, scan_iso, ro,
                                   curves0, from, to, negicc::CurveFitOptions().max_dev_stops,
                                   scan.cand.knob_curves, scale)) {
          return false;
        }
        negicc::apply_input_curves(prof, scan.cand.curves_base_prof, scan.cand.knob_curves);
        return true;
      };
      const float to1[3] = {e, g, b};
      if (!reanchor_at(to1)) return false;
      float lab1[3];
      negicc::knob_grey_lab(grey_prof.data, prof.data, from, to1, lab1);
      negicc::KnobSolveResult k2 = scan.cand.knob_res;
      int passes = 0;
      for (bool moved = true; moved && passes < kMaxKnobPasses; ++passes) {
        const float prev[3] = {k2.e, k2.g, k2.b};
        if (!negicc::solve_grey_knobs(prof.data, from[0], from[1], from[2], knob_brightness, o.tint, o.warmth, k2,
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
      negicc::knob_grey_lab(grey_prof.data, prof.data, from, to2, k2.grey_lab);
      scan.cand.knob_res = k2;
      e = k2.e;
      g = k2.g;
      b = k2.b;
      scan.cand.has_knob_curves = true;
      negicc::log_info("Input tables re-anchored at the knobs' E %.4f g %.4f b %.4f (refG %.6g refB %.6g%s); the grey "
               "L* %.3f a* %.3f b* %.3f, %+.4f stop from the target after %d more solves (L* %.3f a* %.3f b* %.3f, "
               "%+.4f stop, before them)\n",
               e, g, b, scan.cand.knob_curves.ref[0], scan.cand.knob_curves.ref[1],
               scale[0] < 1.0f || scale[1] < 1.0f ? ", scaled to keep the shape" : "", k2.grey_lab[0],
               k2.grey_lab[1], k2.grey_lab[2], negicc::knob_grey_miss_stops(knob_brightness, k2.grey_lab[0]), passes, lab1[0],
               lab1[1], lab1[2], negicc::knob_grey_miss_stops(knob_brightness, lab1[0]));
      if (refit) {   // the record's grey, as above: the base's through its own fits
        const float base[3] = {base_e, base_g, base_b};
        negicc::knob_grey_lab(plain_slot.data, prof.data, base, to2, scan.cand.knob_res.grey_lab);
      }
    }
  }
  // A print keeps no highlight shoulder (solve: the paper rolls the highlights off), so no roll-off is measured.
  if (!s.print_id.empty()) return true;
  if (!scan.cand.has_knob_res && curve_fit_rolloff_stands(scan)) {
    // The curve fit measured the roll-off on this frame, at these E, g and b, on this combined profile, as below
    // (its last re-meter pass): the same numbers, not measured a third time. Not where a CLUT fit was composed
    // after it, which moves the highlights the roll-off is measured on.
    scan.cand.rolloff_x_hi = scan.cand.curve_fit.x_hi;
    scan.cand.rolloff_q995 = scan.cand.curve_fit.x_hi_q995;
  } else {
    scan.cand.rolloff_x_hi = negicc::measure_rolloff_x_hi(bundle, target_idx, frame, scan_shutter_s, scan_iso, e, g, b,
                                             negicc::ParamSearchOptions{}.crop_ratio, &scan.cand.rolloff_q995,
                                             scan.film_base_rgb(), search_renderer(o, s));
  }
  scan.cand.has_rolloff = true;
  return true;
}

// What the print's own curve fit did (ContinuousPrintResult::fit; nothing when it did not run).
static void log_print_fit(const negicc::ContinuousPrintResult& cr) {
  if (!cr.fit) return;
  const negicc::CurveFitResult& f = *cr.fit;
  const negicc::JointCurveFit& j = f.fit;
  if (f.fallback) {
    negicc::log_info("Print curves: none, the search's print (fallback: %s; %d steps, %s)\n", f.fallback, j.iterations,
             j.converged ? "converged" : "not converged");
    return;
  }
  negicc::log_info("Print curves: G a %.4f, B a %.4f; g %.4f -> %.4f, b %.4f -> %.4f, A re-metered to %.4f (grid median L* "
           "%.2f, the search's %.2f); %d steps, converged; evidence %.1f, shrink %.3f\n", j.curves.a[0], j.curves.a[1],
           f.params_before.g, f.params.g, f.params_before.b, f.params.b, cr.a, f.median_L, f.target_median_L,
           j.iterations, j.evidence, j.shrink);
}

// A density run with --print, on either light: the print's own search, so that its CLF prints the frame as the
// picture conversion would (DensityRecord::print_search). The scene's search before it gives the file's suggested
// balance; on white light the print fits its own curves as the picture's print does (print_fit_curves), and its CLF
// carries them.
static bool search_density_print(const Options& o, Setup& s, const Scan& scan, const negicc::RgbView& frame,
                                 double scan_shutter_s, double scan_iso, const negicc::ParamSearchOptions& opts) {
  negicc::ProfileBundle& bundle = s.bundle;
  const std::string& id = o.print.material;
  // A bundle without the film's grey balance curve has no print search: its CLF takes the scene search's bracket
  // and slopes (frame_print). Any other failure is the material's, and fails the run as on a picture output.
  if (!bundle.grey_balance.present) {
    negicc::log_warn("No print search for the CLF: the profile bundle has no grey_balance_curves; it takes the scene "
             "search's bracket\n");
    return true;
  }
  // The material's print profile and continuum, then its search (search_print_continuous), then its record.
  negicc::PrintProfile prints;
  std::string why;
  if (!negicc::print_profile(bundle, o.print, prints, why)) {
    negicc::log_error("--print %s: %s\n", negicc::control_escaped(id).c_str(), why.c_str());
    return false;
  }
  const negicc::ParsedFilmProfile& prof = prints.prof;
  const negicc::PrintContinuum& pc = prints.continuum;
  negicc::ContinuousPrint in = negicc::continuous_print(pc, prints.gains_held);
  in.fit_curves = s.print_fit_curves;
  in.curve_fit_options = curve_fit_options_for(scan);
  in.fit_clut = s.fit_clut_active;
  in.fit_clut_required = !fit_clut_skips_no_cell(o.fit_clut);
  negicc::ParamSearchResult res;
  negicc::ContinuousPrintResult cr;
  if (!negicc::search_print_continuous(bundle, {&prof, &in, &res, &cr}, s.engine, frame, scan_shutter_s, scan_iso, opts))
    return false;
  // The print's own curves, which its knobs and its CLF print with, and its CLUT fit, in its table (the knobs) and
  // in its CLF's.
  prints.continuum.scene = cr.curve;
  if (cr.fit) {
    s.print_fit_ran = true;
    s.print_fit = *cr.fit;
  }
  log_print_fit(cr);
  if (cr.clut_fit_cells) {
    if (!set_print_table(prints, cr.clut_fit_table) ||
        !keep_clut_fit(s, *cr.clut_fit_cells, cr.clut_fit_mu, cr.clut_fit_sigma, cr.clut_fit_ms))
      return false;
  }
  negicc::DensityRecord::PrintSearch ps;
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
  ps.gains_held = cr.gains_held;
  ps.scene = pc.scene;
  ps.clut_fit = s.clut_fit;
  ps.a0 = cr.a0;
  ps.target_l = cr.target_mean_l;
  for (int c = 0; c < 3; ++c) {
    ps.above_white[c] = cr.above_white[c];
    ps.at_white[c] = cr.at_white[c];
  }
  if (o.knobs_given) {
    // The knobs on this print as on the picture (solve_knobs_and_rolloff): A, g and b moved on its profile, E held.
    negicc::PrintKnobResult pk;
    if (!negicc::solve_print_knobs(prints, cr.a, res.params.g, res.params.b, o.brightness, o.tint, o.warmth, pk)) {
      negicc::log_error("Failed to solve the knobs on the print %s\n", negicc::control_escaped(prints.id).c_str());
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
    ps.bracket = (!pc.a_mid.empty() && !bundle.targets.empty())
                     ? bundle.targets[negicc::nearest_bracket(pc.a_mid, ps.a)].name
                     : std::string();
    negicc::log_info("Knobs on %s's CLF: A %.4f -> %.4f, g %.4f -> %.4f, b %.4f -> %.4f; the grey L* %.3f a* %.3f "
             "b* %.3f%s\n",
             negicc::control_escaped(prints.id).c_str(), ps.knob_base_a, ps.a, ps.knob_base_g, ps.g, ps.knob_base_b, ps.b,
             pk.grey_lab[0], pk.grey_lab[1], pk.grey_lab[2], pk.limited ? " (limited)" : "");
  }
  s.density_print_search = ps;
  const std::string bracket_note =
      ps.bracket.empty() ? std::string("bracketless") : "nearest " + negicc::control_escaped(ps.bracket);
  negicc::log_info("Print for %s's CLF: A %.4f (%s), g %.4f, b %.4f%s\n", negicc::control_escaped(prints.id).c_str(), ps.a,
           bracket_note.c_str(), ps.g, ps.b, ps.knobs ? ", the search's moved by the knobs" : "");
  return true;
}

// The scene at the default print's exposure (Setup::scene_at_print; search_scene_at_print_search): the
// print's own search on the frame, its curve fit where the scene's curve fit would run (it moves A) and no CLUT fit, on
// the base a print takes (scene_print_floor), making no print; then the scene held at its A, with its own g and b.
static bool search_scene_at_default_print(Setup& s, Scan& scan, const negicc::RgbView& frame, double scan_shutter_s,
                                          double scan_iso, const negicc::ParamSearchOptions& opts) {
  const double t0 = omp_get_wtime();
  negicc::ContinuousPrint in = negicc::continuous_print(s.scene_print.continuum, s.scene_print.gains_held);
  in.fit_curves = s.fit_curves_active;
  in.curve_fit_options = curve_fit_options_for(scan);
  in.fit_clut = false;
  negicc::ParamSearchOptions popts = opts;
  popts.film_base_rgb_d = scan.has_scene_print_base ? scan.scene_print_base : nullptr;
  popts.film_base_from_scan = popts.film_base_rgb_d != nullptr;
  popts.shadow_alternative = false;
  popts.pin_target = -1;   // a given bracket is the scene's; the print's search is its own
  popts.pin_mask = 0;
  negicc::ParamSearchResult pres;
  negicc::ContinuousPrintResult cr;
  if (!negicc::search_scene_at_print_search(s.bundle, {&s.scene_print.prof, &in, &pres, &cr}, s.engine, frame,
                                    scan_shutter_s, scan_iso, popts, opts, scan.cand.auto_res))
    return false;
  const negicc::ParamSearchResult& r = scan.cand.auto_res;
  if (!r.print_exposure) return true;   // the scene's own search ran (said)
  const negicc::PrintExposure& px = *r.print_exposure;
  const double print_ms = std::chrono::duration<double, std::milli>(pres.total_time).count();
  if (px.bracket_given) {
    negicc::log_info("Scene at the print's exposure: %s's search A %.4f (%.0f ms); on the given bracket %s, E %.4f held (A "
             "at its mid grey); the scene's search g %.4f, b %.4f, residual %.4f, roll-off %.4f (%.0f ms)\n",
             negicc::control_escaped(s.scene_print.id).c_str(), px.a, print_ms, negicc::control_escaped(r.target_name).c_str(), px.e,
             r.params.g, r.params.b, r.residual, r.params.shoulder, (omp_get_wtime() - t0) * 1000.0 - print_ms);
    return true;
  }
  negicc::log_info("Scene at the print's exposure: %s's search A %.4f (%.0f ms); t %.4f between the brackets (%s holds the "
           "profile there), E %.4f held; the scene's search g %.4f, b %.4f, residual %.4f, roll-off %.4f (%.0f ms)\n",
           negicc::control_escaped(s.scene_print.id).c_str(), px.a, print_ms, px.t, negicc::control_escaped(r.target_name).c_str(),
           px.e, r.params.g, r.params.b, r.residual, r.params.shoulder, (omp_get_wtime() - t0) * 1000.0 - print_ms);
  return true;
}

// The bundle search: on a print (--print with a picture output) the print's own search, the scene's otherwise.
static bool bundle_search(const Options& o, Setup& s, Scan& scan, const negicc::RgbView& frame, double scan_shutter_s,
                          double scan_iso, const negicc::ParamSearchOptions& opts) {
  negicc::ProfileBundle& bundle = s.bundle;
  if (s.print_id.empty()) {   // a density output's print searches after the curve fit (analyse_frame)
    if (s.scene_at_print) return search_scene_at_default_print(s, scan, frame, scan_shutter_s, scan_iso, opts);
    return negicc::search_conversion_params(bundle, s.engine, frame, scan_shutter_s, scan_iso, opts, scan.cand.auto_res);
  }
  s.print_in.fit_curves = s.print_fit_curves;
  s.print_in.curve_fit_options = curve_fit_options_for(scan);
  s.print_in.fit_clut = s.fit_clut_active;
  s.print_in.fit_clut_required = !fit_clut_skips_no_cell(o.fit_clut);
  const negicc::PrintMaterialSearch print_search{&s.print.prof, &s.print_in, &scan.cand.auto_res, &s.print_res};
  if (!negicc::search_print_continuous(bundle, print_search, s.engine, frame, scan_shutter_s, scan_iso, opts)) {
    return false;
  }
  // The print's own curves (inactive: none), which every later render of the print reads (its continuum's curves).
  s.print.continuum.scene = s.print_res.curve;
  if (s.print_res.fit) {
    s.print_fit_ran = true;
    s.print_fit = *s.print_res.fit;
  }
  // The CLUT fit, composed into the print's table (its profile and its ICC), which the knobs and the conversion
  // read.
  if (s.print_res.clut_fit_cells) {
    if (!set_print_table(s.print, s.print_res.clut_fit_table) ||
        !keep_clut_fit(s, *s.print_res.clut_fit_cells, s.print_res.clut_fit_mu, s.print_res.clut_fit_sigma,
                       s.print_res.clut_fit_ms))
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
    const char* remedy = s.white_light ? white_base_remedy(o) : triled_base_remedy(o);
    const bool bundle_base = !scan.film_base.found || scan.film_base.source == "bundle";
    const bool estimate = bundle_base || scan.film_base.source == "statistics";
    char raised[160] = "";
    if (scan.print_floor_applied && scan.print_floor_k > 1.0f)
      std::snprintf(raised, sizeof raised, ", raised %.3fx to be no darker than the picture's thinnest film",
                    scan.print_floor_k);
    if (estimate) {
      // With no --roi the shares are of the search's crop, the RAW's inset crop or the whole scan (said above). Shares
      // that both print as 0.00 % are left out: nothing is past the knee.
      const std::string base = bundle_base ? "the profile bundle's own, not this roll's"
                                           : "estimated from the thinnest film on this frame, as no usable rebate was "
                                             "found" + rebate_reason(scan.film_base);
      char knee[16], cut[16], shares[256] = "";
      std::snprintf(knee, sizeof knee, "%.2f", 100.0 * s.print_res.past_knee[c]);
      std::snprintf(cut, sizeof cut, "%.2f", 100.0 * s.print_res.past_cut[c]);
      if (std::strcmp(knee, "0.00") != 0 || std::strcmp(cut, "0.00") != 0)
        std::snprintf(shares, sizeof shares, ": %s %% of the %s is past the knee and %s %% past the cut (no detail "
                      "kept) in %s at the print's settings", knee,
                      scan.has_roi           ? "crop"
                      : scan.frame_is_whole ? "search's crop (the whole scan)"
                                            : "search's crop (the RAW's inset crop)",
                      cut, name);
      negicc::log_warn("the print's level is relative to the film base, and this one is %s%s%s; %s\n", base.c_str(), raised,
               shares, remedy);
    } else {
      // The base was read (a rebate, or a capture on TriLED), so a crop does not help: the cause these two name is a
      // scan long enough to clip unexposed film. On white light the remedy is a shorter scan; on TriLED a capture
      // (triled_base_remedy).
      const char* read_remedy = s.white_light ? "scan with a shorter exposure, so that unexposed film does not clip"
                                              : triled_base_remedy(o);
      if (raised[0]) {   // a rebate read and raised: a rebate on clipped film reads darker than the film
        negicc::log_warn("the print's film base is the scan's %s%s: the film reads thinner than it in places, so it is not "
                 "the base (a long scan clips unexposed film); %s\n",
                 scan.film_base.source.c_str(), raised, read_remedy);
      } else if (scan.has_roi && s.print_res.past_cut[c] >= kPrintCutWarnShare) {
        negicc::log_warn("%.2f %% of the crop is past the cut (no detail kept) in %s at the print's settings, with the film "
                 "base from %s: a rebate read on a scan long enough to clip unexposed film is not the base; if this "
                 "one is not, %s\n",
                 100.0 * s.print_res.past_cut[c], name, scan.film_base.source.c_str(), read_remedy);
      }
    }
  }
  const std::string bracket_note = scan.cand.auto_res.target_name.empty()
                                       ? std::string("bracketless")
                                       : "nearest " + negicc::control_escaped(scan.cand.auto_res.target_name);
  negicc::log_info("Print search: A0 %.4f -> A %.4f (%s), g %.4f, b %.4f, %d steps%s; lightness target L* %.2f; "
           "%.2f %% of the crop above the knee at E = 1\n", s.print_res.a0, s.print_res.a,
           bracket_note.c_str(), scan.cand.auto_res.params.g,
           scan.cand.auto_res.params.b, s.print_res.steps, s.print_res.converged ? "" : ", not converged",
           s.print_res.target_mean_l, 100.0 * s.print_res.above_knee);
  log_print_fit(s.print_res);
  return true;
}

// The frame the print's floor reads (apply_print_floor), its name and the detection's confidence where the detection
// decided it (else -1).
static negicc::RgbView print_floor_view(const Options& o, const Scan& scan, const negicc::RgbView& frame,
                                        const negicc::RgbView& half, const negicc::FrameDetection* det, int sensor_w,
                                        int sensor_h, std::string& name, float& conf) {
  negicc::RgbView floor_frame = frame;
  conf = -1.0f;
  if (scan.has_roi) {
    const bool fell_back = o.roi_auto && scan.frame_det.conf < negicc::kLowFrameConfidence;
    name = fell_back ? "whole_scan" : "roi";
    if (fell_back) conf = scan.frame_det.conf;
  } else {
    name = scan.frame_is_whole ? "whole_scan" : "inset_crop";
    const double sx = sensor_w > 0 ? half.width / (double)sensor_w : 0.0,
                 sy = sensor_h > 0 ? half.height / (double)sensor_h : 0.0;
    const bool aligned = det && sx > 0.0 && sy > 0.0 && std::fabs(sx - sy) <= 0.02 * std::max(sx, sy);
    if (aligned) conf = det->conf;
    if (aligned && det->ok && det->conf >= negicc::kBaseMinFrameConf) {
      const int x0 = (int)(det->crop[0] * sx), y0 = (int)(det->crop[1] * sy);
      int b[4] = {x0, y0, std::max(1, (int)((det->crop[0] + det->crop[2]) * sx) - x0),
                  std::max(1, (int)((det->crop[1] + det->crop[3]) * sy) - y0)};
      negicc::clamp_rect(b, half.width, half.height);
      floor_frame = half.crop_and_orient(b[0], b[1], b[2], b[3], scan.rot_cw, scan.hflip, scan.vflip);
      name = "detected";
    }
  }
  return floor_frame;
}

// The scene at the print's exposure (Setup::scene_at_print): the base the print's search there takes, raised as a
// print's is (apply_print_floor, on the same frame) but kept apart, since the scene converts on its own base.
static void scene_print_floor(const Options& o, const Setup& s, Scan& scan, const negicc::RgbView& frame,
                              const negicc::RgbView& half, const negicc::FrameDetection* det, int sensor_w, int sensor_h,
                              double scan_shutter_s, double scan_iso) {
  scan.scene_print_base_k = 1.0f;
  scan.has_scene_print_base = scan.film_base.found;
  for (int c = 0; c < 3; ++c) scan.scene_print_base[c] = scan.film_base.found ? scan.film_base.rgb[c] : 0.0;
  if (scan.has_given_base) return;   // a capture is taken as it is
  std::string name;
  float conf = -1.0f;
  const negicc::RgbView floor_frame = print_floor_view(o, scan, frame, half, det, sensor_w, sensor_h, name, conf);
  double fb[3], raised_rgb[3];
  const float k = negicc::raise_base_to_print_floor(s.bundle, floor_frame, negicc::ParamSearchOptions{}.crop_ratio,
                                            scan.film_base.found ? scan.film_base.rgb : nullptr, scan_shutter_s,
                                            scan_iso, fb, raised_rgb);
  if (k > 1.0f) {
    scan.scene_print_base_k = k;
    scan.has_scene_print_base = true;
    for (int c = 0; c < 3; ++c) scan.scene_print_base[c] = raised_rgb[c];
    negicc::log_info("Film base for the print's search the scene takes its exposure from: %s, raised %.4fx to be no darker "
             "than the picture's thinnest film (the scene keeps its own)\n",
             scan.film_base.found ? scan.film_base.source.c_str() : "bundle", k);
    // Film is no thinner than its base, so a base raised by a stop or more was raised to something that is not film:
    // bare light beside the film inside the crop, or a base read far too dark. The print's A is then a density above
    // that light, and the scene, held at that A on its own base, is darker than the print by log10(k) of film
    // density: by k 7 a picture with nothing in it. The print says its base was raised; the scene says this.
    constexpr float kNotFilmRaise = 2.0f;
    if (k >= kNotFilmRaise) {
      negicc::log_warn("the %s holds light %.1fx brighter than the film base (%s): bare light beside the film, or a base read "
               "too dark. The scene takes its exposure from a print's search on a base raised to that light and keeps "
               "its own base, so it comes out darker than that print, by %.2f of film density; keep bare light out of "
               "the crop (--roi), or give the exposure (-E)\n",
               scan.has_roi ? "crop" : "frame", (double)k,
               scan.film_base.found ? scan.film_base.source.c_str() : "the profile bundle's own",
               std::log10((double)k));
    }
  }
}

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
// (the companion application) chooses the frame here, as this does.
// |det| the detection the base read (its boxes in the pixels of a sensor_w x sensor_h mosaic), mapped onto |half| by
// the two scales when they agree within 2 % (the base patch's own test, film_base.cc: a decode turned
// against the sensor does not map). A --roi auto that fell back to the whole image is the whole scan. frame_conf is
// written only where the detection decided the frame.
static void apply_print_floor(const Options& o, Setup& s, Scan& scan, const negicc::RgbView& frame,
                              const negicc::RgbView& half, const negicc::FrameDetection* det, int sensor_w, int sensor_h,
                              double scan_shutter_s, double scan_iso) {
  const bool print = !s.print_id.empty() || (s.density && !o.print.material.empty());
  // A print without --roi: its search reads the RAW's inset crop, or the whole scan (whatever the base, a capture
  // included). Said once.
  if (print && s.is_bundle && !scan.has_roi && !scan.print_floor_applied)
    negicc::log_warn("no --roi: the print's search reads %s; give --roi or --roi auto\n",
             scan.frame_is_whole ? "the whole scan" : "the RAW's inset crop");
  // white light too (crosstalk: identity)
  if (!s.is_bundle || !print || scan.has_given_base || scan.print_floor_applied)
    return;
  const negicc::RgbView floor_frame = print_floor_view(o, scan, frame, half, det, sensor_w, sensor_h,
                                                       scan.print_floor_frame, scan.print_floor_frame_conf);
  double fb[3], raised_rgb[3];
  const std::string src = scan.film_base.found ? scan.film_base.source : "bundle";
  const float k = negicc::raise_base_to_print_floor(s.bundle, floor_frame, negicc::ParamSearchOptions{}.crop_ratio,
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
    negicc::log_info("Film base for the print: %s, raised %.4fx to be no darker than the picture's thinnest film "
             "(R=%.1f G=%.1f B=%.1f)\n", src.c_str(), k, scan.film_base.rgb[0], scan.film_base.rgb[1],
             scan.film_base.rgb[2]);
  }
}

// The film base read from a half-size image (detect_base); gives the image as a view.
static negicc::RgbView read_base(const Options& o, Setup& s, Scan& scan, DecodeShared& d, const LibRaw& raw) {
  negicc::FrameDetection& base_det = d.base_det;
  bool& has_base_det = d.has_base_det;
  int& det_sensor_w = d.det_sensor_w;
  int& det_sensor_h = d.det_sensor_h;
  const int half_w = raw.imgdata.sizes.iwidth, half_h = raw.imgdata.sizes.iheight;
  // A RAW decoded through LibRaw with a flat field: the half-size image is the mosaic as recorded (the flat divides
  // it after this analysis, flat_after_half_size), read through the flat as on the CFA path.
  std::shared_ptr<const negicc::FlatTables> half_flat;
  if (s.flat_field && !s.white_light && o.input_mode == negicc::InputMode::kRaw && negicc::flat_after_half_size(raw) &&
      !d.half_adapted)   // the scan's own light divided it already (adapt_half_size)
    half_flat = s.flat_field->tables(half_w, half_h, true);
  negicc::RgbView half_view = negicc::RgbView::from_interleaved_rgb(
      &raw.imgdata.image[0][0], half_w, half_h, 4, (ptrdiff_t)half_w * 4,
      half_flat ? half_flat->host() : negicc::FlatSampleArgs{}, half_flat);
  // The detector's boxes are in the full image's pixels: give its size, not the decode's (the half-size decode's
  // own size put the base patch off the image, so neg_process fell back to the statistics).
  // A single RAW's, linear DNG's, or white-light RGB file's detection (--roi auto's, or base_det with a given frame or
  // axis) ran on its full image (a RAW's mosaic, a linear DNG's or white-light RGB file's RGB), and runs for a given
  // --roi too so the replay reads the same base. TriLED RGB files and three captures stay on the statistics, with no
  // detection recorded for the base.
  const bool det_eligible = o.files.size() == 1 &&
                            (o.input_mode == negicc::InputMode::kRaw || o.input_mode == negicc::InputMode::kLinearDng ||
                             (o.input_mode == negicc::InputMode::kRgbFile && s.white_light));
  // The half-size image is black-subtracted (LibRaw's raw2image_ex, or the reader's for an RGB file or three
  // captures), and its clip is imgdata.color.maximum; a flat field, where given, divided the mosaic before it.
  const negicc::FrameDetection* det =
      !det_eligible ? nullptr : has_base_det ? &base_det : o.roi_auto ? &scan.frame_det : nullptr;
  // On a white-light RGB file (which may already be cropped with no film border), require physical non-picture strip
  // bounds and a complete frame (rgb_rebate_detection_trusted) before sampling a rebate patch.
  negicc::FrameDetection rgb_det;
  if (o.input_mode == negicc::InputMode::kRgbFile && det && det->has_base && !negicc::rgb_rebate_detection_trusted(*det)) {
    rgb_det = *det;
    rgb_det.has_base = false;
    if (!rgb_det.reason.empty()) rgb_det.reason += ',';
    rgb_det.reason += det->has_hard_bound ? "rgb_rebate_untrusted" : "no_hard_bound";
    det = &rgb_det;
  }
  detect_base(o, s, scan, half_view, det,
              det_eligible ? det_sensor_w : 0, det_eligible ? det_sensor_h : 0, (float)raw.imgdata.color.maximum);
  return half_view;
}

// The white-light decode's balance of the camera channels on the film base: the base read from its first half-size
// decode is put on the bundle's (film_base_balance_gains). The analysis then reads the base again, balanced.
static void balance(const Options& o, Setup& s, Scan& scan, DecodeShared& d, const LibRaw& raw, float k[3]) {
  read_base(o, s, scan, d, raw);
  // A given base (a capture, or a previous run's) sets the gains as it reads before them; the scan's own as read here.
  if (scan.has_given_base)
    negicc::film_base_balance_gains(raw, scan.given_base_before_balance, s.bundle.profile_film_base_rgb, k);
  else if (scan.film_base.found)
    negicc::film_base_balance_gains(raw, scan.film_base.rgb, s.bundle.profile_film_base_rgb, k);
  std::copy(k, k + 3, scan.balance_gains);
  negicc::log_info("Film-base balance before the camera matrix: camera channel gains %.6f %.6f %.6f\n", k[0], k[1], k[2]);
}

// A scene picture's CLUT fit, said in the log. One that found no usable cell leaves the picture as it is: a warning
// under --fit_clut auto, an error (false) under on.
static bool scene_clut_fit_done(const Options& o, const negicc::ClutFitResult& m) {
  if (m.no_cell) {
    if (!fit_clut_skips_no_cell(o.fit_clut)) {
      negicc::log_error("The CLUT fit has no usable cell (--fit_clut off converts without it)\n");
      return false;
    }
    negicc::log_warn("the CLUT fit has no usable cell; the picture is written without it\n");
    return true;
  }
  if (!m.cells || !m.clut_fit) return true;
  negicc::log_info("CLUT fit: %d cells, s %.4f (used %.4f), picture mean a* %.3f b* %.3f, neutral q sum %.2f%s; composed "
           "for the roll-off %.4f; %.0f ms\n",
           m.clut_fit->cells(), m.cells->s, m.clut_fit->s_used, m.clut_fit->rbar[0], m.clut_fit->rbar[1],
           m.clut_fit->q_sum, m.cells->q.empty() ? " (no curve fit: none)" : "", m.x_hi, m.ms);
  return true;
}

// A scene picture's CLUT fit with no curve fit (TriLED, --fit_curves off): on the search's result at the roll-off
// measured there before the CLUT fit (the sRGB encoding's; 1 otherwise), composed into the bracket's table for it
// before the tone stage's plan. The export's roll-off is measured after it (solve_knobs_and_rolloff).
static bool scene_clut_fit_unfitted(const Options& o, Setup& s, Scan& scan, const negicc::RgbView& frame,
                                    double scan_shutter_s, double scan_iso, const negicc::ParamSearchOptions& opts) {
  const negicc::ParamSearchResult& res = scan.cand.auto_res;
  const int encoding = (decides_as_srgb(o.colorspace) || s.density) ? negicc::ENCODE_SRGB : negicc::ENCODE_SRGB_LINEAR;
  // Only the sRGB encoding applies a roll-off (as the curve fit and plan_auto_tone_stage render it): the CLUT fit of
  // a picture written without one is read and composed without one.
  float q995 = 0.0f;
  const float x_hi = encoding == negicc::ENCODE_SRGB
                         ? negicc::measure_rolloff_x_hi(s.bundle, res.target_idx, frame, scan_shutter_s, scan_iso,
                                                res.params.e, res.params.g, res.params.b,
                                                negicc::ParamSearchOptions{}.crop_ratio, &q995, scan.film_base_rgb(),
                                                search_renderer(o, s))
                         : 1.0f;
  if (!run_scene_clut_fit(s.bundle, s.engine, frame, scan_shutter_s, scan_iso, opts, res, encoding, x_hi,
                          scan.cand.clut_fit, keeps_outside_srgb(o, s))) {
    negicc::log_error("The CLUT fit failed\n");
    return false;
  }
  scan.cand.clut_fit.q995 = q995;
  return scene_clut_fit_done(o, scan.cand.clut_fit);
}

// What follows a finished bundle search, on either decode path: on white light the curve fit (with the tone stage's
// plan on its result), elsewhere the tone stage's plan on the search's own result; the CLUT fit before the plan.
static bool stages_after_search(const Options& o, Setup& s, Scan& scan, const negicc::RgbView& frame,
                                double scan_shutter_s, double scan_iso, const negicc::ParamSearchOptions& opts) {
  negicc::ProfileBundle& bundle = s.bundle;
  const negicc::ToneHead* tone_head = s.tone_active && s.tone_head.loaded() ? &s.tone_head : nullptr;
  if (s.fit_curves_active) {
    // The curves on the bracket the search chose, then E re-metered on its combined profile to Auto's median
    // L* (the station's Fit curves toggle); the conversion takes those (Scan::params). Auto: the same on every
    // white-light bundle search.
    const negicc::CurveFitOptions fit_opts = curve_fit_options_for(scan);  // the defaults on calibrated RAWs
    // The fit and the re-meter render the grid as the export will: -P's encoding (srgb or srgb-g10, prepare).
    const int export_encoding = (decides_as_srgb(o.colorspace) || s.density) ? negicc::ENCODE_SRGB : negicc::ENCODE_SRGB_LINEAR;
    scan.cand.curves_base_idx = scan.cand.auto_res.target_idx;  // the fit composes the curves into it in place
    scan.cand.curves_base_prof = bundle.targets[scan.cand.curves_base_idx].film_prof;
    negicc::ParamSearchOptions fit_search_opts = opts;
    set_fit_frame(o, s, scan, fit_search_opts);
    const bool clut_fit = s.fit_clut_active && s.scene_picture;
    if (!negicc::run_curve_fit(bundle, s.engine, frame, scan_shutter_s, scan_iso, fit_search_opts, scan.cand.auto_res,
                       fit_opts, export_encoding, tone_head, scan.cand.curve_fit,
                       clut_fit ? &scan.cand.clut_fit : nullptr, keeps_outside_srgb(o, s))) {
      negicc::log_error("Fitting the input curves failed\n");
      return false;
    }
    if (clut_fit && !scene_clut_fit_done(o, scan.cand.clut_fit)) return false;
    scan.cand.tone_stage = std::move(scan.cand.curve_fit.tone);
    solve_tone_plan(scan, fit_search_opts.verbose);
    if (!scan.cand.curve_fit.neutral_anchors) {
      negicc::log_info("Curves: %s; no scene-neutral anchors, the fit keeps Auto's colour\n",
               s.neutral_head.empty() ? "no neutral head" : "no neutral evidence from the head");
    }
    scan.cand.input_curves = scan.cand.curve_fit.fit.curves;
    scan.cand.input_curves_source = o.fit_curves == Options::kFitCurvesOn ? "fit" : "auto";
    scan.cand.has_curve_params = true;
    scan.cand.curve_params = scan.cand.curve_fit.params;
  } else if (s.fit_clut_active && s.scene_picture &&
             !scene_clut_fit_unfitted(o, s, scan, frame, scan_shutter_s, scan_iso, opts)) {
    return false;
  }
  if (!s.fit_curves_active && tone_head) {
    // No curve fit (TriLED, whose curves are the measured ones, or --fit_curves off): the search's result stands
    // and the tone stage is planned on its render (-P srgb, prepare).
    if (!negicc::plan_auto_tone_stage(bundle, s.engine, frame, scan_shutter_s, scan_iso, opts, scan.cand.auto_res, negicc::ENCODE_SRGB,
                              *tone_head, scan.cand.tone_stage)) {
      negicc::log_error("Planning the tone stage failed\n");
      return false;
    }
    solve_tone_plan(scan, opts.verbose);
  }
  return true;
}

// With a shadow alternative (ParamSearchResult::shadow), the alternative's own stages after the search (the curve
// fit on white light, the tone plan) and its roll-off, from the same state as the result's, kept in
// scan.shadow_candidate for solve; the state is then the result's again, whose roll-off the caller measures.
static bool stages_and_shadow(const Options& o, Setup& s, Scan& scan, const negicc::RgbView& frame,
                              double scan_shutter_s, double scan_iso, const negicc::ParamSearchOptions& opts) {
  negicc::ProfileBundle& bundle = s.bundle;
  scan.shadow_search = scan.cand.auto_res.shadow;
  scan.shadow_candidate.reset();
  scan.shadow_choice = ShadowChoice{};
  const std::shared_ptr<negicc::ParamSearchResult> alt = scan.shadow_search.result;
  scan.cand.auto_res.shadow = negicc::ShadowAlternative{};
  if (!alt) return stages_after_search(o, s, scan, frame, scan_shutter_s, scan_iso, opts);
  const double t0 = omp_get_wtime();
  auto prof_of = [&](int idx) {
    negicc::ParsedFilmProfile p = bundle.targets[idx].film_prof;
    return p;
  };
  const int ia = scan.cand.auto_res.target_idx, ib = alt->target_idx;
  ShadowCandidate a, b;
  a.prof0 = prof_of(ia);
  b.prof0 = prof_of(ib);
  if (!stages_after_search(o, s, scan, frame, scan_shutter_s, scan_iso, opts)) return false;
  capture_candidate(s, scan, a);
  bundle.targets[ia].film_prof = a.prof0;
  scan.cand.curve_fit = negicc::CurveFitResult{};
  scan.cand.clut_fit = negicc::ClutFitResult{};
  scan.cand.tone_stage = negicc::ToneStagePlan{};
  scan.cand.tone_stage_ran = false;
  scan.cand.tone_plan = negicc::TonePlanCurve{};
  scan.cand.has_tone = false;
  scan.cand.tone_curve = negicc::ToneCurve{};
  scan.cand.input_curves = negicc::InputCurves{};
  scan.cand.input_curves_source.clear();
  scan.cand.curves_base_idx = -1;
  scan.cand.has_curve_params = false;
  scan.cand.has_rolloff = false;
  scan.cand.has_knob_res = false;
  scan.cand.has_knob_curves = false;
  scan.cand.knob_res = negicc::KnobSolveResult{};
  scan.cand.has_plain = false;
  scan.cand.has_plain_prof = false;
  scan.cand.auto_res = *alt;
  negicc::log_info("The shadow alternative (%s): its stages after the search, the knobs and the roll-off:\n",
           negicc::control_escaped(alt->target_name).c_str());
  const bool ok = stages_after_search(o, s, scan, frame, scan_shutter_s, scan_iso, opts) &&
                  solve_knobs_and_rolloff(o, s, scan, frame, scan_shutter_s, scan_iso);
  if (ok) {
    capture_candidate(s, scan, b);
    b.result_prof0 = a.prof0;
  } else {
    negicc::log_warn("the shadow alternative's stages after the search failed; the search's result stands\n");
  }
  bundle.targets[ib].film_prof = b.prof0;  // the alternative's bracket as it was, then the result's state
  restore_candidate(s, scan, a);
  scan.cand.has_rolloff = false;  // the result's, measured by the caller
  if (ok) scan.shadow_candidate = std::make_shared<ShadowCandidate>(std::move(b));
  else scan.shadow_choice.not_checked = "its stages after the search failed";
  scan.shadow_choice.stages_ms = (omp_get_wtime() - t0) * 1000.0;
  return true;
}

// What follows the frame on either decode path, for a bundle conversion: the print's floor on the film base (half:
// the half-size image it reads, det: the detection there, in a sensor_w x sensor_h mosaic), the previous run's Auto
// result or the search (with --probe_intent's exit), the stages after the search, then the knobs and the roll-off.
// False when a step fails, which has logged why.
static bool analyse_frame(const Options& o, Setup& s, Scan& scan, const DecodeShared& d, const negicc::RgbView& frame,
                          const negicc::RgbView& half, const negicc::FrameDetection* det, int sensor_w, int sensor_h,
                          double scan_shutter_s, double scan_iso) {
  apply_print_floor(o, s, scan, frame, half, det, sensor_w, sensor_h, scan_shutter_s, scan_iso);
  if (s.scene_at_print && !(s.has_cached_sidecar && s.cached_sidecar.is_auto))
    scene_print_floor(o, s, scan, frame, half, det, sensor_w, sensor_h, scan_shutter_s, scan_iso);
  if (s.bundle_search && s.has_cached_sidecar && s.cached_sidecar.is_auto) {
    restore_cached_auto(s, scan);
  } else if (s.bundle_search) {
    // Auto's time (the sidecar's auto.time_ms): the search and the curve fit, as on the CFA path.
    const double t_auto_0 = omp_get_wtime();
    negicc::ParamSearchOptions opts;
    opts.renderer = search_renderer(o, s);
    if (o.dino_iters_given) opts.max_steps = opts.print_max_steps = o.dino_iters;
    opts.film_base_rgb_d = scan.film_base_rgb();
    opts.film_base_from_scan = opts.film_base_rgb_d != nullptr;
    set_search_pins(o, s, opts);
    opts.shadow_alternative = d.shadow_possible;
    opts.probe_path = o.probe_intent;
    opts.probe_params = o.probe_params;
    opts.probe_stops = o.probe_stops;
    if (!bundle_search(o, s, scan, frame, scan_shutter_s, scan_iso, opts)) {
      negicc::log_error("The conversion parameter search failed\n");
      return false;
    }
    if (scan.cand.auto_res.probed) {  // --probe_intent: the probe file is written and closed; nothing is converted
      const int r = finish_search_passes(o, s);
      std::fflush(stdout);
      std::fflush(stderr);
      std::_Exit(r);  // without static teardown: the inference engine's threads are still alive here
    }
    scan.has_auto_res = true;
    if (brightness_searches_balance(o, s) && scan.cand.auto_res.print_exposure) {
      scan.scene_searched_prof = s.bundle.targets[scan.cand.auto_res.target_idx].film_prof;
      scan.has_scene_searched_prof = true;
    }
    if (!stages_and_shadow(o, s, scan, frame, scan_shutter_s, scan_iso, opts)) return false;
    // A density output's print: its own search, and its own curve fit on white light.
    if (s.density && !o.print.material.empty() &&
        !search_density_print(o, s, scan, frame, scan_shutter_s, scan_iso, opts)) {
      return false;
    }
    scan.t_auto_ms = (omp_get_wtime() - t_auto_0) * 1000.0;
  }
  // The bracket analysis (timings_ms.analysis, not raw_decode): the knobs and the roll-off.
  const double t_analysis_0 = omp_get_wtime();
  if (!solve_knobs_and_rolloff(o, s, scan, frame, scan_shutter_s, scan_iso)) return false;
  scan.t_analysis_ms += (omp_get_wtime() - t_analysis_0) * 1000.0;
  return true;
}

// Classifies an uncalibrated white-light C-41 RGB file (untagged 16-bit linear TIFF decoded as "tiff:linear", or an
// RGB file with a pre-neutralized / missing physical orange mask) so curve-fit safety guards are enabled, the span
// pre-conditioning runs where no rebate gave the base (analyse), and the user is warned. Camera RAWs, linear DNGs,
// TriLED inputs, and ICC-tagged or 8-bit scans whose base reads as an orange mask stay off. The mask is judged on the
// base read from the scan: a tagged orange-mask picture cropped to a frame with no thin film reads a base that is not
// orange, and is classified.
static void classify_uncalibrated_rgb(const Options& o, const Setup& s, Scan& scan) {
  scan.uncalibrated_rgb = negicc::UncalibratedRgbInfo{};
  if (o.input_mode != negicc::InputMode::kRgbFile || !s.is_bundle || !s.white_light || scan.has_given_base ||
      !s.bundle.has_film_base_colour()) {
    return;
  }
  const negicc::UncalibratedRgbInfo u =
      negicc::classify_uncalibrated_rgb(scan.input_source, scan.film_base, s.bundle.profile_film_base_rgb);
  if (!u.active) return;
  scan.uncalibrated_rgb = u;
  std::string reasons;
  if (u.untagged_linear) reasons += "no embedded ICC profile (assumed linear Rec.2020)";
  if (u.pre_neutralized) {
    if (!reasons.empty()) reasons += "; ";
    reasons += "pre-neutralized or missing orange mask";
  }
  if (u.no_rebate) {
    if (!reasons.empty()) reasons += "; ";
    reasons += "no bare film rebate detected (statistical base)";
  }
  negicc::log_warn("uncalibrated white-light RGB file (%s): detected base R/G=%.2f B/G=%.2f R/B=%.2f vs bundle "
           "R/G=%.2f B/G=%.2f R/B=%.2f; enabling curve-fit safety guards (for full colour accuracy, scan as a "
           "camera RAW or an ICC-tagged linear TIFF with visible film rebate)\n",
           reasons.c_str(), u.base_rg, u.base_bg, u.base_rb, u.bundle_rg, u.bundle_bg, u.bundle_rb);
}

// The scan's own light (tri,...) on the LibRaw, TIFF and three-capture paths: the half-size image the analysis reads
// (the loader's own, read by nothing after the analysis) as the profile's light would have recorded it. A flat field
// that read_base would divide through its view (flat_after_half_size) is divided into the image first: the flat is the
// scan light's.
static void adapt_half_size(const Options& o, const Setup& s, DecodeShared& d, const LibRaw& raw) {
  if (!adapts_light(s) || !raw.imgdata.image) return;
  const int w = raw.imgdata.sizes.iwidth, h = raw.imgdata.sizes.iheight;
  uint16_t* image = const_cast<uint16_t*>(&raw.imgdata.image[0][0]);
  if (s.flat_field && o.input_mode == negicc::InputMode::kRaw && negicc::flat_after_half_size(raw)) {
    const std::shared_ptr<const negicc::FlatTables> flat = s.flat_field->tables(w, h, true);
    const negicc::RgbView view =
        negicc::RgbView::from_interleaved_rgb(image, w, h, 4, (ptrdiff_t)w * 4, flat->host(), flat);
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        uint16_t px[3];
        view.sample(x, y, px);
        std::copy(px, px + 3, image + ((size_t)y * w + x) * 4);
      }
    }
  }
  d.half_white = (double)raw.imgdata.color.maximum;
  adapt_scan_light(s, image, (size_t)w * h, 4, d.half_white);
  d.half_adapted = true;
}

// The analysis of the half-size image on the LibRaw, TIFF, JPEG and three-capture paths: for every bundle conversion,
// since every one reads the film base from it (the CFA path does that inline).
static bool analyse(const Options& o, Setup& s, Scan& scan, DecodeShared& d, const LibRaw& raw) {
  adapt_half_size(o, s, d, raw);
  negicc::FrameDetection& base_det = d.base_det;
  bool& has_base_det = d.has_base_det;
  int& det_sensor_w = d.det_sensor_w;
  int& det_sensor_h = d.det_sensor_h;
  double scan_shutter_s = negicc::kDefaultScanShutterS, scan_iso = negicc::kDefaultScanIso;
  scan.scan_exposure(raw, scan_shutter_s, scan_iso);
  // An RGB file or three captures with --roi auto: the detection ran on the whole image before this analysis,
  // which sees the whole image too, so the frame is placed from it here (the RAW path's find_frame does so before
  // the half-size decode). raw's rawdata sizes are the full image's (load_rgb_input).
  if (o.roi_auto && !scan.has_roi &&
      (o.input_mode == negicc::InputMode::kRgbFile || o.input_mode == negicc::InputMode::kThreeShot)) {
    take_detected_frame(scan, raw.imgdata.rawdata.sizes.width, raw.imgdata.rawdata.sizes.height);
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
  bool cropped = o.input_mode == negicc::InputMode::kThreeShot && full_frame[2] > 0 && full_frame[3] > 0;
  if (scan.has_roi)
    std::copy(scan.roi, scan.roi + 4, full_frame);
  else if (!o.roi_auto && !o.no_crop && (o.input_mode == negicc::InputMode::kRaw || o.input_mode == negicc::InputMode::kLinearDng))
    cropped = negicc::inset_crop(raw, full_frame);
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
    negicc::clamp_rect(bbox, half_w, half_h);
  }
  scan.frame_is_whole = bbox[0] == 0 && bbox[1] == 0 && bbox[2] == half_w && bbox[3] == half_h;
  // Step 3 & Step 4: zero-copy RgbView over the half-size image, cropped and oriented in place.
  if (o.input_mode == negicc::InputMode::kRgbFile && det_sensor_w == 0) {
    det_sensor_w = raw.imgdata.rawdata.sizes.width;
    det_sensor_h = raw.imgdata.rawdata.sizes.height;
  }
  negicc::RgbView half_view = read_base(o, s, scan, d, raw);
  warn_base_from_clipped_light(o, scan);
  classify_uncalibrated_rgb(o, s, scan);
  negicc::RgbView frame =
      half_view.crop_and_orient(bbox[0], bbox[1], bbox[2], bbox[3], scan.rot_cw, scan.hflip, scan.vflip);
  // The span pre-conditioning of an uncalibrated white-light RGB file whose base no rebate gave (film_base.h): read on
  // the frame before the search, applied here to the half-size image the analysis reads and in decode to the full-size
  // one, so for every output of the file (a density file included). Its reference is the grey balance curve as this
  // run holds it: on a bundle without measured curves that is the fallback for a scene, and for a print the curve
  // synthesised for it (measured on Portra160-A7R4-D65 without its curves: 0.810, 1, 1.120 and 0.847, 1, 1.227).
  scan.span_precond = negicc::RgbSpanPrecondition{};
  if (o.input_mode == negicc::InputMode::kRgbFile && scan.uncalibrated_rgb.active && scan.uncalibrated_rgb.no_rebate &&
      raw.imgdata.image) {
    double ref_ratio[3] = {0.81, 1.0, 1.12};
    negicc::bundle_neutral_density_ratios(s.bundle, ref_ratio);
    scan.span_precond = negicc::estimate_rgb_span_precondition(frame, scan.film_base.rgb, ref_ratio);
    if (scan.span_precond.applied) {
      uint16_t* half_img = const_cast<uint16_t*>(&raw.imgdata.image[0][0]);
      negicc::apply_rgb_span_precondition(scan.span_precond, half_img, (size_t)half_w * (size_t)half_h, 4);
      negicc::log_info("Uncalibrated RGB span pre-conditioning: span=(%.2f, %.2f, %.2f) stops, ref=(%.3f, %.3f, %.3f), "
               "damp=%.2f, alpha=(%.3f, %.3f, %.3f)\n",
               scan.span_precond.span[0], scan.span_precond.span[1], scan.span_precond.span[2],
               scan.span_precond.ref_ratio[0], scan.span_precond.ref_ratio[1], scan.span_precond.ref_ratio[2],
               scan.span_precond.eff_damp, scan.span_precond.alpha[0], scan.span_precond.alpha[1],
               scan.span_precond.alpha[2]);
    } else {
      // A span at or below 0.45 stops, a P95 density above 12 stops (samples at or near zero), or nothing to correct.
      negicc::log_info("Uncalibrated RGB span pre-conditioning: nothing applied (span=(%.2f, %.2f, %.2f) stops, P95 density="
               "(%.2f, %.2f, %.2f) stops)\n",
               scan.span_precond.span[0], scan.span_precond.span[1], scan.span_precond.span[2],
               scan.span_precond.d95[0], scan.span_precond.d95[1], scan.span_precond.d95[2]);
    }
  }
  // A single RAW's, linear DNG's, or white-light RGB file's base detection serves the floor as on the CFA path; on an
  // RGB file require physical film bounds (rgb_rebate_detection_trusted) so a cropped image does not crop the floor to
  // a false positive.
  const negicc::FrameDetection* floor_det =
      has_base_det && (o.input_mode != negicc::InputMode::kRgbFile ||
                       (s.white_light && negicc::rgb_rebate_detection_trusted(base_det)))
          ? &base_det
          : nullptr;
  return analyse_frame(o, s, scan, d, frame, half_view, floor_det, det_sensor_w, det_sensor_h, scan_shutter_s,
                       scan_iso);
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
  // The candidate starts from prepare's tone curve and input curves (a replay's, or a previous run's sidecar's).
  scan.cand.has_tone = s.has_tone;
  scan.cand.tone_curve = s.tone_curve;
  scan.cand.input_curves_source = s.input_curves_source;
  scan.cand.input_curves = s.input_curves;
  scan.cand.curves_base_idx = s.curves_base_idx;
  scan.cand.curves_base_prof = s.curves_base_prof;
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
                    !o.no_crop && !scan.has_roi && !o.roi_auto, s.is_bundle, scan.input_source) ||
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

int render(const Options& o, const Setup& s, Scan& scan, Backend& backend) {
  (void)o;
  if (!scan.cfa) return 0;  // LibRaw's decode, a TIFF, a JPEG or three captures: the image is in scan.proc already
  const double t_step5_debayer_0 = omp_get_wtime();
  LibRaw* proc = scan.proc.get();
  const Region& r = scan.cfa_region;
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
  scan.mosaic = MosaicInput();

  proc->imgdata.sizes.iwidth = dst_w;
  proc->imgdata.sizes.iheight = dst_h;
  proc->imgdata.idata.colors = 3;
  proc->imgdata.params.output_bps = 16;
  negicc::log_info("Processed image size: %dx%d\n", dst_w, dst_h);
  scan.t_raw_decode_ms += (omp_get_wtime() - t_step5_debayer_0) * 1000.0;
  return 0;
}

// ---- solve: Scan in, Conversion out ---------------------------------------------------------------------------------
// The conversion parameters: E, g and b, the matrix, the bracket's profile, the shoulder and the tone check, and
// the choice between the search's result and its shadow alternative.

// With a bundle, E, g and b are the station's (the search's, and what -E, --gain_g and --gain_b take): the
// conversion is the station's, the bundle's merged matrix (crosstalk, film base and the scan's exposure ratio)
// scaled per row by E, E*g and E*b, so neg_process renders what the companion application renders. row_scale
// turns them into the absolute exposure and gains on the crosstalk (the sidecar's matrix.*) and back.
// station_base is that merged matrix and row_scale its rows' scales; both are left as they are without a bundle.
static void bundle_station_base(Setup& s, Scan& scan, float station_base[9], double row_scale[3]) {
  negicc::ProfileBundle& bundle = s.bundle;
  LibRaw* proc = scan.proc.get();
  if (s.is_bundle) {
    double scan_shutter_s = negicc::kDefaultScanShutterS, scan_iso = negicc::kDefaultScanIso;
    scan.scan_exposure(*proc, scan_shutter_s, scan_iso);
    negicc::compute_station_merged_matrix(bundle, scan_shutter_s, scan_iso, scan.film_base_rgb(),
                                  scan.film_base_rgb() != nullptr, station_base, nullptr, row_scale);
  }
}

// The station's E, g and b: the conversion's matrix (station_base scaled per row) and its absolute exposure and gains.
static void apply_station(Conversion& c, const float station_base[9], const double row_scale[3], float e, float g,
                          float b) {
  c.station_params = std::array<float, 3>{e, g, b};
  negicc::candidate_matrix(station_base, e, g, b, c.merged_matrix);
  c.exposure_comp = (float)(row_scale[0] * (double)e);
  c.gain_g = (float)(row_scale[1] / row_scale[0] * (double)g);
  c.gain_b = (float)(row_scale[2] / row_scale[0] * (double)b);
}

// What the conversion needs before it solves: with a bundle and no search, --target and -E (an internal error
// otherwise); without a bundle, the film profile given. False when it is missing.
static bool check_solve_inputs(Setup& s, Conversion& c) {
  if (s.is_bundle && !s.bundle_search) {
    // Without the search a bundle converts with the given values: prepare runs the search unless --target, -E and
    // both gains are all given.
    if (s.manual_target_idx < 0 || !s.exposure_given) {
      negicc::log_error("Internal error: a bundle conversion without the search lacks --target or -E\n");
      return false;
    }
  } else if (!s.is_bundle) {
    if (!s.film_prof_arg.empty() && !negicc::load_film_profile(s.film_prof_arg, c.film_prof)) {
      negicc::log_error("Cannot load film profile %s\n", negicc::control_escaped(s.film_prof_arg).c_str());
      return false;
    }
  }
  return true;
}

// The knobs' result, when they were solved.
static void log_knobs(const Options& o, const Scan& scan) {
  if (!scan.cand.has_knob_res) return;
  negicc::log_info("Knobs (brightness %+.2f, tint %+.2f, warmth %+.2f%s): grey L*=%.2f a*=%.2f b*=%.2f -> E %.4f g %.4f "
           "b %.4f\n",
           o.brightness, o.tint, o.warmth, scan.cand.knob_res.limited ? ", limited" : "",
           scan.cand.knob_res.grey_lab[0], scan.cand.knob_res.grey_lab[1], scan.cand.knob_res.grey_lab[2],
           scan.cand.knob_res.e, scan.cand.knob_res.g, scan.cand.knob_res.b);
}

// The search's result (Scan::has_auto_res): its bracket and its E, g and b, moved by the knobs when given. quiet: the
// conversion without the knobs, for the tone stage's check, which logs nothing.
static void solve_from_auto(const Options& o, Setup& s, Scan& scan, Conversion& c, const float station_base[9],
                            const double row_scale[3], bool quiet) {
  negicc::ProfileBundle& bundle = s.bundle;
  const negicc::ParamSearchResult& res = scan.cand.auto_res;
  c.bundle_target_idx = res.target_idx;
  c.bundle_target_name = res.target_name;
  if (c.bundle_target_idx >= 0 && (size_t)c.bundle_target_idx < bundle.targets.size()) {
    c.film_prof = bundle.targets[c.bundle_target_idx].film_prof;
  }
  // The search's E, g and b (after the curve fit's re-meter where the fit runs), moved by the knobs when
  // given, converted as the station converts them (the sidecar's cli_equivalent reproduces it).
  const negicc::ConversionParams& p = scan.cand.params();
  const float fe = scan.cand.has_knob_res ? scan.cand.knob_res.e : p.e;
  const float fg = scan.cand.has_knob_res ? scan.cand.knob_res.g : p.g;
  const float fb = scan.cand.has_knob_res ? scan.cand.knob_res.b : p.b;
  apply_station(c, station_base, row_scale, fe, fg, fb);
  if (!quiet && !(s.has_cached_sidecar && s.cached_sidecar.is_auto)) {
    const std::string auto_label = res.target_name.empty() ? std::string("print") : negicc::control_escaped(res.target_name);
    negicc::log_info("Auto: %s E %.4f g %.4f b %.4f (resid %.4f, %s), %d inferences\n",
             auto_label.c_str(), res.params.e, res.params.g, res.params.b, res.residual,
             to_string(res.status), res.inferences);
    auto ms = [](std::chrono::steady_clock::duration d) {
      return (long long)std::chrono::duration_cast<std::chrono::milliseconds>(d).count();
    };
    negicc::log_info("Timings (ms): render %lld, infer %lld, residual %lld, search %lld, total %lld\n",
           ms(res.render_time), ms(res.infer_time), ms(res.residual_time), ms(res.search_time),
           ms(res.total_time));
  }
  if (quiet) {
    // The conversion without the knobs (Scan::has_plain), for the tone stage's check (solve logs it).
  } else {
    if (scan.cand.has_curve_params && scan.cand.curve_fit.fallback) {
      negicc::log_info("Curve fit fell back (%s): no curves; E %.4f g %.4f b %.4f on the bracket's profile\n",
               scan.cand.curve_fit.fallback, p.e, p.g, p.b);
    } else if (scan.cand.has_curve_params) {
      negicc::log_info("Fitted curves: E %.4f g %.4f b %.4f on the combined profile\n", p.e, p.g, p.b);
    }
    log_knobs(o, scan);
    if (!s.print_id.empty()) {
      // A print is made by its own search, which takes no -E, gains or --target: its A, g and b.
      // The bracket nearest the print's final A (after the knobs, their moved A), as the sidecar records it.
      const bool has_brackets = !s.print.continuum.a_mid.empty() && !bundle.targets.empty();
      const std::string loc =
          has_brackets
              ? "nearest " + negicc::control_escaped(bundle.targets[negicc::nearest_bracket(s.print.continuum.a_mid, s.print_a)].name)
              : std::string("bracketless, zero tilt");
      const char* unit_note = bundle.has_standard_density ? "" : " [synthetic neutral scale, not APD]";
      negicc::log_info("Print: A %.6g%s g %.9g b %.9g (E held; %s)%s\n\n", s.print_a, unit_note, fg, fb, loc.c_str(),
               scan.cand.has_knob_res ? ", moved by the knobs" : "");
    } else {
      negicc::log_info("Solved: -E %.9g --gain_g %.9g --gain_b %.9g --target %d\n\n", fe, fg, fb, c.bundle_target_idx);
    }
  }
}

// The single-bracket solver's result, as it ran: its grid, iterations, status and timings.
static void log_dino_solve(Setup& s, const Conversion& c, int max_iters) {
  std::string pins_str = "none";
  if (c.pin_mask != 0) {
    pins_str = "";
    if (c.pin_mask & negicc::PIN_E) pins_str += "E ";
    if (c.pin_mask & negicc::PIN_G) pins_str += "g ";
    if (c.pin_mask & negicc::PIN_B) pins_str += "b";
    if (!pins_str.empty() && pins_str.back() == ' ') pins_str.pop_back();
  }
  negicc::log_info("\nDINOv3 solver: grid %dx%d (%dx%d), backend %s, E_c %.3f, bounds [%.3f, %.3f], max iters %d, "
           "pins %s\n",
         c.dino_res.grid_w, c.dino_res.grid_h, c.dino_res.target_w, c.dino_res.target_h,
         s.engine.backend_name(), c.dino_res.e_center, c.dino_res.bounds_lo, c.dino_res.bounds_hi,
         max_iters, pins_str.c_str());
  if (c.dino_res.anchor_clamped) {
    negicc::log_warn("ANCHOR_CLAMPED (median L* 50 not reached within E_c 2^[-4, 4])\n");
  }
  negicc::log_info(" it      E      g      b   resid    L_L    L_a    L_b  clip%%  P_clip  P_anch       J\n");
  for (const auto& it : c.dino_res.iterations) {
    if (it.residual < 0.0f) {
      negicc::log_info("  %c  %5.3f  %5.3f  %5.3f       -  %5.3f  %5.3f  %5.3f  %5.2f  %6.3f  %6.3f  %6.3f\n",
             it.tag, it.e, it.g, it.b, it.loss_L, it.loss_a, it.loss_b, it.clip_pct,
             it.penalty_clip, it.penalty_anchor, it.objective);
    } else {
      negicc::log_info("  %c  %5.3f  %5.3f  %5.3f  %6.3f  %5.3f  %5.3f  %5.3f  %5.2f  %6.3f  %6.3f  %6.3f\n",
             it.tag, it.e, it.g, it.b, it.residual, it.loss_L, it.loss_a, it.loss_b, it.clip_pct,
             it.penalty_clip, it.penalty_anchor, it.objective);
    }
  }
  negicc::log_info("Status: %s after %d inferences (best it %d, resid %.3f)\n",
         c.dino_res.status.c_str(), c.dino_res.total_inferences, c.dino_res.best_iteration,
         c.dino_res.best_residual);
  negicc::log_info("Solved (relative): E %.3f g %.3f b %.3f\n",
         c.dino_res.solved_relative.e, c.dino_res.solved_relative.g, c.dino_res.solved_relative.b);
  negicc::log_info("Solved: -E %.9g --gain_g %.9g --gain_b %.9g\n", c.dino_res.solved_absolute.e,
           c.dino_res.solved_absolute.g, c.dino_res.solved_absolute.b);
  if (c.dino_res.solved_relative.g < 0.5f || c.dino_res.solved_relative.g > 2.0f ||
      c.dino_res.solved_relative.b < 0.5f || c.dino_res.solved_relative.b > 2.0f) {
    negicc::log_warn("GAIN_RANGE (relative g or b outside [0.5, 2.0])\n");
  }
  if (c.dino_res.best_iteration >= 0 && (size_t)c.dino_res.best_iteration + 1 < c.dino_res.iterations.size()) {
    const auto& bit = c.dino_res.iterations[c.dino_res.best_iteration + 1];
    float log2_ratio = (bit.e > 0.0f) ? std::log2(bit.e) : 0.0f;
    negicc::log_info("Penalties: clip %.3f (%.2f%% %s 2.50%%), anchor %.3f (log2(E/E_c) %+.3f)\n",
           bit.penalty_clip, bit.clip_pct, bit.clip_pct <= 2.5f ? "<=" : ">", bit.penalty_anchor, log2_ratio);
  }
  negicc::log_info("Timings (ms): views %.1f, render %.1f, infer %.1f, residual %.1f, search %.1f\n\n",
         c.dino_res.timing_views_ms, c.dino_res.timing_render_ms, c.dino_res.timing_infer_ms,
         c.dino_res.timing_residual_ms, c.dino_res.timing_search_ms);
}

// The single-bracket solver on an ICC profile (s.use_dino), or a previous run's result, then the knobs. False when
// it fails.
static bool solve_single_profile(const Options& o, Setup& s, Scan& scan, Conversion& c) {
  LibRaw* proc = scan.proc.get();
  const std::vector<int> unit_fb = {1, 1, 1};
  // The single-bracket solver, on an ICC profile (a bundle's search is the bundle search).
  if (!c.film_prof.data.has_profile) {
    negicc::log_error("The parameter search requires a film profile to evaluate intent losses.\n");
    return false;
  }

  negicc::SolverConfig cfg;
  cfg.knee = c.knee;
  cfg.prof = &c.film_prof.data;

  const int max_iters = o.dino_iters;
  const negicc::IntentGains user_gains{c.exposure_comp, c.gain_g, c.gain_b};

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
        ? negicc::solve_dinov3_intent(s.engine, cfg, c.merged_matrix,
                              negicc::RgbView::from_interleaved_rgb(
                                  scan.rgb3.data(), proc->imgdata.sizes.iwidth, proc->imgdata.sizes.iheight),
                              user_gains, c.pin_mask, max_iters, c.dino_res)
        : negicc::solve_dinov3_intent(s.engine, cfg, c.merged_matrix, (const uint16_t (*)[4])proc->imgdata.image,
                              proc->imgdata.sizes.iwidth, proc->imgdata.sizes.iheight,
                              user_gains, c.pin_mask, max_iters, c.dino_res);
    if (!solve_ok) {
      negicc::log_error("DINOv3 intent solver failed.\n");
      return false;
    }


    log_dino_solve(s, c, max_iters);
    base_e = c.dino_res.solved_absolute.e;
    base_g = c.dino_res.solved_absolute.g;
    base_b = c.dino_res.solved_absolute.b;
  }
  float final_e = base_e, final_g = base_g, final_b = base_b;
  if (o.knobs_given) {
    scan.cand.knob_base[0] = base_e;
    scan.cand.knob_base[1] = base_g;
    scan.cand.knob_base[2] = base_b;
    if (!negicc::solve_grey_knobs(c.film_prof.data, base_e, base_g, base_b, o.brightness, o.tint, o.warmth,
                          scan.cand.knob_res)) {
      negicc::log_error("Failed to solve grey-point knobs\n");
      return false;
    }
    scan.cand.has_knob_res = true;
    final_e = scan.cand.knob_res.e;
    final_g = scan.cand.knob_res.g;
    final_b = scan.cand.knob_res.b;
    log_knobs(o, scan);
  }
  c.exposure_comp = final_e;
  c.gain_g = final_g;
  c.gain_b = final_b;
  negicc::adjust_correction_matrix(s.r_coeff, s.g_coeff, s.b_coeff, c.exposure_comp, c.gain_g, c.gain_b,
                           c.profile_film_base_rgb, unit_fb, c.merged_matrix);
  return true;
}

// A bundle with given values: the bracket --target names, and -E and the gains (or the knobs' result) as the
// station's.
static void solve_given_bundle(const Options& o, Setup& s, Scan& scan, Conversion& c, const float station_base[9],
                               const double row_scale[3]) {
  negicc::ProfileBundle& bundle = s.bundle;
  LibRaw* proc = scan.proc.get();
  c.bundle_target_idx = s.manual_target_idx;
  negicc::log_info("Selected target: %s\n", negicc::control_escaped(bundle.targets[c.bundle_target_idx].display_name).c_str());
  c.bundle_target_name = bundle.targets[c.bundle_target_idx].name;
  c.film_prof = bundle.targets[c.bundle_target_idx].film_prof;
  // The given values are the station's.
  double scan_shutter_s = negicc::kDefaultScanShutterS, scan_iso = negicc::kDefaultScanIso;
  scan.scan_exposure(*proc, scan_shutter_s, scan_iso);
  if (scan.cand.has_knob_res) {
    apply_station(c, station_base, row_scale, scan.cand.knob_res.e, scan.cand.knob_res.g, scan.cand.knob_res.b);
    log_knobs(o, scan);
  } else {
    apply_station(c, station_base, row_scale, o.exposure_comp, c.gain_g, c.gain_b);
  }
}

// A single ICC profile with given gains and the knobs. False when they cannot be solved.
static bool solve_given_knobs(const Options& o, Setup& s, Scan& scan, Conversion& c) {
  const std::vector<int> unit_fb = {1, 1, 1};
  // A single ICC profile with given gains: the knobs move the given (absolute) E, g and b through that profile, as
  // they move the solver's result above.
  if (!c.film_prof.data.has_profile) {
    negicc::log_error("--brightness, --tint and --warmth need the film profile to solve the grey point\n");
    return false;
  }
  scan.cand.knob_base[0] = c.exposure_comp;
  scan.cand.knob_base[1] = c.gain_g;
  scan.cand.knob_base[2] = c.gain_b;
  if (!negicc::solve_grey_knobs(c.film_prof.data, c.exposure_comp, c.gain_g, c.gain_b, o.brightness, o.tint, o.warmth,
                        scan.cand.knob_res)) {
    negicc::log_error("Failed to solve grey-point knobs\n");
    return false;
  }
  scan.cand.has_knob_res = true;
  c.exposure_comp = scan.cand.knob_res.e;
  c.gain_g = scan.cand.knob_res.g;
  c.gain_b = scan.cand.knob_res.b;
  negicc::adjust_correction_matrix(s.r_coeff, s.g_coeff, s.b_coeff, c.exposure_comp, c.gain_g, c.gain_b,
                           c.profile_film_base_rgb, unit_fb, c.merged_matrix);
  log_knobs(o, scan);
  return true;
}

// A print's conversion: its profile, its ICC profile with its curves, and the matrix at E alone. False when the
// print has no search's A, g and b (an internal error).
static bool apply_print_conversion(Setup& s, Conversion& c, const float station_base[9]) {
  c.film_prof = s.print.prof;
  c.embedded_icc = s.print.icc;
  if (!std::isfinite(s.print_a) || !c.station_params) {
    negicc::log_error("Internal error: a print without its search's A, g and b\n");
    return false;
  }
  // The print's g and b in its input curves, after the knee (dL_c = -log10(unknee(x) g_c / n0)), and the matrix at E
  // alone, so that film at the base's density never passes the knee whatever the gains: with them in the matrix a
  // gain of 1.2 put the base past the knee (DESIGN.md, "The print's exposure and its curves"). The CLF applies them
  // the same way.
  const double gains[3] = {1.0, (double)(*c.station_params)[1], (double)(*c.station_params)[2]};
  negicc::candidate_matrix(station_base, (*c.station_params)[0], 1.0f, 1.0f, c.merged_matrix);
  s.print.continuum.set_curves_at(s.print_a, c.film_prof, gains);
  negicc::set_print_icc_curves(c.embedded_icc, s.print.continuum.curves_at(s.print_a, gains, negicc::kPrintIccPoints));
  return true;
}

// The conversion's highlight shoulder from the roll-off the search measured. False when it was not measured (an
// internal error).
static bool set_rolloff_shoulder(Scan& scan, Conversion& c, bool quiet) {
  // The highlight roll-off of the conversion, as the bracket search measures it at its final parameters (on the
  // half-size frame), so given values (cli_equivalent) reproduce it: Auto's result and given values were measured
  // in decode.
  if (!scan.cand.has_rolloff) {
    negicc::log_error("Internal error: the roll-off was not measured\n");
    return false;
  }
  c.shoulder.x_hi = scan.cand.rolloff_x_hi;
  const float q995 = scan.cand.rolloff_q995;
  c.shoulder.has_q995 = true;
  c.shoulder.q995 = q995;
  if (c.shoulder.active()) {
    c.shoulder.source = "rolloff";
    negicc::PipelineConfig pc{};
    negicc::set_shoulder(pc, c.shoulder.x_hi);
    c.shoulder.has_knee = true;
    c.shoulder.knee = pc.shoulder_x_k;
  }
  if (!quiet) negicc::log_info("Roll-off: q995 %.3f, x_hi %.3f (sRGB output only)\n", q995, c.shoulder.x_hi);
  return true;
}

static int solve_one(const Options& o, Setup& s, Scan& scan, Conversion& c, bool quiet = false) {
  negicc::ProfileBundle& bundle = s.bundle;
  float station_base[9];
  double row_scale[3] = {1.0, 1.0, 1.0};
  bundle_station_base(s, scan, station_base, row_scale);
  if (!check_solve_inputs(s, c)) return 1;

  if (scan.has_auto_res) {
    solve_from_auto(o, s, scan, c, station_base, row_scale, quiet);
  } else if (s.use_dino) {
    if (!solve_single_profile(o, s, scan, c)) return 1;
  } else if (s.is_bundle) {
    solve_given_bundle(o, s, scan, c, station_base, row_scale);
  } else if (o.knobs_given) {
    if (!solve_given_knobs(o, s, scan, c)) return 1;
  }

  if (s.is_bundle && c.bundle_target_idx >= 0 && (size_t)c.bundle_target_idx < bundle.targets.size()) {
    c.embedded_icc = bundle.targets[c.bundle_target_idx].icc_bytes;
  }
  // A print: the conversion renders the print profile at the print's mid grey A (its search's or a reused run's).
  // Given values do not apply with --print (parse_options), so every print has its search's A, g and b.
  if (s.is_bundle && !s.print_id.empty() && (c.bundle_target_idx >= 0 || bundle.targets.empty())) {
    if (!apply_print_conversion(s, c, station_base)) return 1;
  }
  // A print keeps no highlight shoulder: the paper's own shoulder rolls the highlights off to its white.
  if (s.is_bundle && c.bundle_target_idx >= 0 && c.station_params && s.print_id.empty()) {
    if (!set_rolloff_shoulder(scan, c, quiet)) return 1;
  }
  return 0;
}

// One candidate's tone stage clip check, as convert makes it (the sRGB encoding): its sample of the image the export
// converts (tone_clip_sample, once), its shares at white and at black before the stage, the plan's curve
// (tone_plan_for_image) and the shares it counted with that curve. shares: white before, black before, white after,
// black after.
static void candidate_tone_check(const Options& o, Scan& scan, const Conversion& cc, ToneCheck& t,
                                 double shares[4]) {
  LibRaw* tp = scan.proc.get();
  const uint16_t* rgb = !scan.rgb3.empty() ? scan.rgb3.data() : &tp->imgdata.image[0][0];
  const int stride = !scan.rgb3.empty() ? 3 : 4;
  const int iw = tp->imgdata.sizes.iwidth, ih = tp->imgdata.sizes.iheight;
  const negicc::PipelineConfig pc = negicc::make_pipeline_config(cc.film_prof.data, cc.knee, cc.shoulder.x_hi, negicc::ENCODE_SRGB);
  const std::vector<negicc::Rgb> sample = negicc::tone_clip_sample(pc, cc.merged_matrix, rgb, iw, ih, stride);
  t = ToneCheck{};
  t.valid = true;
  negicc::tone_clip_shares(pc, sample, nullptr, &t.white_before, &t.black_before);
  t.curve = scan.cand.tone_curve;
  double wa = 0.0, ka = 0.0;
  const negicc::ToneStagePlan& plan = scan.cand.tone_stage;
  if (plan.planned && !plan.preview.empty()) {
    t.curve = negicc::tone_plan_for_image(scan.cand.tone_plan.render, plan.pred_mean[negicc::ToneHead::kL2],
                                  plan.pred_mean[negicc::ToneHead::kL98], plan.pred_mean[negicc::ToneHead::kR9010], pc, sample,
                                  t.white_before, t.black_before, scan.cand.tone_plan.curve,
                                  scan.cand.tone_plan.targets, &t.targets, &t.share, &t.shadow_share, o.tone_fallback,
                                  &t.fell_back, &wa, &ka);
    // Shares that move nothing apply no curve (convert): the sample's shares after the stage are those before it.
    if (negicc::tone_moves_nothing(t.share, t.shadow_share)) {
      wa = t.white_before;
      ka = t.black_before;
    }
  } else {
    negicc::tone_clip_shares(pc, sample, &t.curve, &wa, &ka);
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
  if (!scan.cand.has_knob_res || !scan.cand.has_plain) {
    candidate_tone_check(o, scan, c, t, shares);
    return true;
  }
  negicc::ParsedFilmProfile& prof = s.bundle.targets[c.bundle_target_idx].film_prof;
  negicc::ParsedFilmProfile knob_prof;
  if (scan.cand.has_plain_prof) {
    knob_prof = prof;
    prof = scan.cand.plain_prof;
  }
  const float x_hi = scan.cand.rolloff_x_hi, q995 = scan.cand.rolloff_q995;
  const double print_a = s.print_a;
  scan.cand.rolloff_x_hi = scan.cand.plain_x_hi;
  scan.cand.rolloff_q995 = scan.cand.plain_q995;
  if (!s.print_id.empty()) s.print_a = scan.cand.knob_base_a;
  scan.cand.has_knob_res = false;
  Conversion cp = c0;
  const bool ok = solve_one(o, s, scan, cp, true) == 0;
  if (ok) {
    candidate_tone_check(o, scan, cp, t, shares);
    t.without_knobs = true;
    negicc::log_info("Tone stage check without the knobs (-E %.9g --gain_g %.9g --gain_b %.9g --target %d): the knobs act "
             "under its curve\n", cp.station_params ? (*cp.station_params)[0] : 0.0f,
             cp.station_params ? (*cp.station_params)[1] : 0.0f, cp.station_params ? (*cp.station_params)[2] : 0.0f,
             cp.bundle_target_idx);
  }
  scan.cand.has_knob_res = true;
  s.print_a = print_a;
  scan.cand.rolloff_x_hi = x_hi;
  scan.cand.rolloff_q995 = q995;
  if (scan.cand.has_plain_prof) {
    prof = knob_prof;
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
  const bool tone_here = scan.cand.has_tone && decides_as_srgb(o.colorspace) && !s.density;
  if (!bp && !(tone_here && scan.cand.has_knob_res && scan.cand.has_plain)) return solve_one(o, s, scan, c);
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
  switch_candidate(s, scan, a, *bp);
  Conversion cb = c0;
  negicc::log_info("The shadow alternative (%s), converted to compare:\n", negicc::control_escaped(bp->auto_res.target_name).c_str());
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
    scan.tone_check = tb;
  } else {
    switch_candidate(s, scan, *bp, a);
    scan.tone_check = ta;
    if (c.station_params) {   // the conversion is the result's again, not the alternative's solved above
      negicc::log_info("Solved (the result, kept): -E %.9g --gain_g %.9g --gain_b %.9g --target %d\n",
               (*c.station_params)[0], (*c.station_params)[1], (*c.station_params)[2], c.bundle_target_idx);
    }
  }
  ch.check_ms = (omp_get_wtime() - t0) * 1000.0;
  negicc::log_info("Shadow alternative %s: %s; at white %.4f%% -> %.4f%% and at black %.4f%% -> %.4f%% (the result), "
           "%.4f%% -> %.4f%% and %.4f%% -> %.4f%% (the alternative) on the clip check's sample; %.0f ms\n",
           negicc::control_escaped(bp->auto_res.target_name).c_str(), ch.kept_alternative ? "taken" : "not taken",
           100.0 * ch.result[0], 100.0 * ch.result[2], 100.0 * ch.result[1], 100.0 * ch.result[3],
           100.0 * ch.alternative[0], 100.0 * ch.alternative[2], 100.0 * ch.alternative[1], 100.0 * ch.alternative[3],
           ch.check_ms);
  return 0;
}

// ---- convert: Conversion in, the output's pixels out ----------------------------------------------------------------
// The density output, or the picture through the colour pipeline, the tone stage and the output space's encoding.

// The density file's pixels from the scan, in place, with c.density and c.out's encoding set. Returns 0.
static int convert_density(const Options& o, const Setup& s, Scan& scan, Conversion& c) {
  OutputSpec& out = c.out;
  // The density output (the print part of negicc.h): the film base's merged matrix as the station builds it
  // (crosstalk correction and film base scale, the scan's exposure ratio with the bundle's own base), E = g = b = 1,
  // then the log and the measure's matrix. No knee, no film profile.
  out.encoding = negicc::ENCODE_DENSITY;
  const double t_start = omp_get_wtime();
  double scan_shutter_s = negicc::kDefaultScanShutterS, scan_iso = negicc::kDefaultScanIso;
  scan.scan_exposure(*scan.proc, scan_shutter_s, scan_iso);
  DensityOutput& d = c.density;
  negicc::compute_station_merged_matrix(s.bundle, scan_shutter_s, scan_iso, scan.film_base_rgb(),
                                scan.film_base_rgb() != nullptr, d.merged, nullptr, nullptr);
  d.base_level = s.bundle.normalization_target / 65535.0;
  d.encoding = negicc::density_encoding(o.output_dpx, o.density_measure);
  const negicc::DensityMatrix& dm = s.bundle.density_matrix[o.density_measure];
  const RgbInput img = scan.image();
  negicc::density_encode_in_place(img.pixels, img.width, img.height, img.channels, d.merged, d.base_level, dm.m, d.encoding,
                          d.clip);
  const double px = (double)std::max<uint64_t>(1, d.clip.pixels);
  // The film base is the zero of a density file. Read from a capture or the scan's rebate it is measured; taken from
  // the thinnest film of a frame with no unexposed film in view, or from the bundle's roll, it is an estimate, and
  // every density is off by its error, differently per channel and per frame.
  // The remedy: a capture of unexposed film (--film_base) on TriLED, where the input takes one (triled_base_remedy);
  // on white light, which takes no capture, a scan with the rebate in view (white_base_remedy).
  const char* remedy = s.white_light ? white_base_remedy(o) : triled_base_remedy(o);
  if (!scan.film_base.found || scan.film_base.source == "bundle") {
    negicc::log_warn("the film base is the profile bundle's own, not this roll's: the densities are relative to another "
             "roll's base; %s\n", remedy);
  } else if (scan.film_base.source == "statistics") {
    negicc::log_warn("the film base was estimated from the thinnest film on this frame, as no usable rebate was found%s: the "
             "densities are too low wherever the frame has no unexposed film; %s\n",
             rebate_reason(scan.film_base).c_str(), remedy);
  }
  if (scan.print_floor_applied && scan.print_floor_k > 1.0f) {
    negicc::log_warn("with --print, the density file is written against the film base raised %.3fx (the base as found: %s) "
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
      negicc::log_warn("%.1f%% of the output's pixels are thinner than the film base by more than the encoding holds. The "
               "count is over the whole output: bare light beside the film counts too, so crop to the frame "
               "(--roi) before reading it as the film. If the output is the frame, the film base is probably too "
               "dark (see the sidecar's film_base)\n", 100.0 * low);
    }
    if (floor > 0.05) {
      negicc::log_warn("%.1f%% of the pixels are at the density floor (%.1f): the film base is probably too bright, or the "
               "scan is underexposed\n", 100.0 * floor, -std::log10(negicc::kDensityMinT));
    }
  }
  negicc::log_info("Density (%s, %d bits, code = %d + %d k D, k = %.2f %.2f %.2f): clamped below 0 %.3f%% %.3f%% %.3f%%, "
           "above %d %.3f%% %.3f%% %.3f%% of the pixels (R G B)\n",
           negicc::density_measure_name(o.density_measure), d.encoding.bits, d.encoding.offset, d.encoding.scale,
           d.encoding.k[0], d.encoding.k[1], d.encoding.k[2],
           100.0 * d.clip.low[0] / px, 100.0 * d.clip.low[1] / px, 100.0 * d.clip.low[2] / px, d.encoding.max_code(),
           100.0 * d.clip.high[0] / px, 100.0 * d.clip.high[1] / px, 100.0 * d.clip.high[2] / px);
  const double t_end = omp_get_wtime();
  scan.t_full_conversion_ms = (t_end - t_start) * 1000.0;
  negicc::log_info("Processing time: %f\n", t_end - t_start);
  return 0;
}

// The output colour space chosen by -P: out's encoding, the profile to attach, and for clay / large or an ICC profile
// its colorants or opened profile. Without -P, a film profile's own (none for a bundle). False if a profile cannot be
// read.
static bool choose_output_space(const Options& o, const Setup& s, OutputSpec& out) {
  if (!o.colorspace.empty()) {
    const std::string& colorspace_str = o.colorspace;
    if (colorspace_str == "srgb") {
      out.encoding = negicc::ENCODE_SRGB;
      out.attach_profile = "srgb";
      negicc::log_info("Using elle sRGB TRC as output profile\n");
    } else if (colorspace_str == "srgb-g10" || colorspace_str == "srgb-linear") {
      out.encoding = negicc::ENCODE_SRGB_LINEAR;
      out.attach_profile = "srgb-g10";
      negicc::log_info("Using elle sRGB Linear (Gamma = 1.0) as output profile\n");
    } else if (colorspace_str == "clay") {
      // The sRGB render's decisions, written in ClayRGB (D65): export_pc stays sRGB's.
      if (!clay_output(&out.wide)) {
        negicc::log_error("Cannot read the embedded sRGB and ClayRGB profiles' colorants and curve\n");
        return false;
      }
      out.encoding = negicc::ENCODE_CLAY;
      out.attach_profile = "clay";
      negicc::log_info("Using elle ClayRGB (D65, gamma %.6f) as output profile\n", 1.0 / out.wide.inv_gamma);
    } else if (colorspace_str == "large") {
      // The sRGB render's decisions, written in LargeRGB / ROMM RGB (D50): export_pc stays sRGB's.
      if (!large_output(&out.wide)) {
        negicc::log_error("Cannot read the embedded sRGB and LargeRGB profiles' colorants and curve\n");
        return false;
      }
      out.encoding = negicc::ENCODE_LARGE;
      out.attach_profile = "large";
      negicc::log_info("Using elle LargeRGB (ROMM RGB primaries, D50, gamma %.6f) as output profile\n",
               1.0 / out.wide.inv_gamma);
    } else {
      std::string resolved_custom = negicc::resolve_profile_path(colorspace_str);
      out.custom = cmsOpenProfileFromFile(resolved_custom.c_str(), "r");
      if (!out.custom) {
        negicc::log_error("Cannot read output ICC profile: %s\n", negicc::control_escaped(colorspace_str).c_str());
        return false;
      }
      out.xyz = cmsCreateXYZProfile();   // an RGB profile with a transform from PCS XYZ (prepare checked it)
      out.encoding = negicc::ENCODE_CUSTOM;
      out.attach_profile = resolved_custom;
      negicc::log_info("Reading output ICC profile: %s\n", negicc::control_escaped(resolved_custom).c_str());
    }
  } else if (s.has_profile) {
    out.encoding = negicc::ENCODE_NONE;
    if (!s.is_bundle) out.attach_profile = s.film_prof_arg;
  }
  return true;
}

// The full-size conversion with the colour pipeline export_pc: through the tone stage on an sRGB, ClayRGB or LargeRGB
// output when the run has one (scan.cand.has_tone), with its clip check, curve and shares written to scan; else
// without it.
static void convert_through_tone_stage(const Options& o, Scan& scan, const Conversion& c, const OutputSpec& out,
                                       const negicc::PipelineConfig& export_pc, Backend& backend) {
  // The tone stage (the tone stage part of negicc.h): this run's plan, or the recorded curve on a replay, applied
  // in the conversion kernel (negicc.h apply_tone) between the display value and the sRGB encoding. Under the
  // knobs the curve is the one without them, applied after them: on a replay the recorded curve, as recorded; on a
  // fresh run the plan checked on the conversion without the knobs (solve, knob_free_tone_check), so it equals the
  // knobs on the record of a run without them. A fixed monotone map on top of the knobbed render (zero knobs reproduce
  // the export; a brighter knob gives a brighter result), not re-solved against the knobbed render, which would pull
  // the shadow level back to the prediction and undo the knob.
  scan.tone_applied = false;
  const bool tone_here = scan.cand.has_tone && (out.encoding == negicc::ENCODE_SRGB || is_wide_encoding(out.encoding));
  LibRaw* tp = scan.proc.get();
  uint16_t* rgb = !scan.rgb3.empty() ? scan.rgb3.data() : &tp->imgdata.image[0][0];
  const int stride = !scan.rgb3.empty() ? 3 : 4;
  const negicc::ToneStagePlan& plan = scan.cand.tone_stage;
  const bool tone_plan_here = tone_here && plan.planned && !plan.preview.empty();
  const int iw = tp->imgdata.sizes.iwidth, ih = tp->imgdata.sizes.iheight;
  if (tone_here) {
    // The clip check on a sparse sample of the input through the kernel, before the one full conversion: the sample
    // is converted once up to the tone curve, and each curve tried is applied to it.
    scan.tone_curve = scan.cand.tone_curve;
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
      const std::vector<negicc::Rgb> sample = negicc::tone_clip_sample(export_pc, c.merged_matrix, rgb, iw, ih, stride);
      negicc::tone_clip_shares(export_pc, sample, nullptr, &scan.tone_clip.white_before, &scan.tone_clip.black_before);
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
        scan.tone_curve = negicc::tone_plan_for_image(scan.cand.tone_plan.render, plan.pred_mean[negicc::ToneHead::kL2],
                                              plan.pred_mean[negicc::ToneHead::kL98], plan.pred_mean[negicc::ToneHead::kR9010],
                                              export_pc, sample, scan.tone_clip.white_before,
                                              scan.tone_clip.black_before, scan.cand.tone_plan.curve,
                                              scan.cand.tone_plan.targets, &scan.tone_targets, &scan.tone_share,
                                              &scan.tone_shadow_share,
                                              o.tone_fallback, &scan.tone_fell_back);
      }
    }
    const double t_tone_1 = omp_get_wtime();
    const negicc::ToneCurve& q = scan.tone_curve;
    // A plan whose kept shares move nothing applies no curve: the conversion without the stage (tone_moves_nothing).
    scan.tone_moved_nothing = tone_plan_here && negicc::tone_moves_nothing(scan.tone_share, scan.tone_shadow_share);
    if (scan.tone_moved_nothing) {
      backend.convert(out, export_pc, c.merged_matrix, scan.image());
    } else {
      const std::vector<float> lut = negicc::tone_table(q);
      negicc::PipelineConfig tone_pc = export_pc;
      tone_pc.tone.lut = lut.data();
      tone_pc.tone.n = negicc::kToneTableSize;
      backend.convert(out, tone_pc, c.merged_matrix, scan.image());
    }
    const double t_tone_2 = omp_get_wtime();
    // The shares after the stage on every pixel of the inner crop, as the clip check counts them.
    const negicc::InnerCrop tic = negicc::compute_inner_crop(iw, ih, negicc::kToneClipCrop);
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
      negicc::log_info("Tone stage: highlight and shadow shares 0, so no curve applied; inner crop at white %.4f%% -> %.4f%%, "
               "at black %.4f%% -> %.4f%%; %.0f ms checking the clipping, %.0f ms converting\n",
               100.0 * scan.tone_clip.white_before, 100.0 * scan.tone_clip.white_after,
               100.0 * scan.tone_clip.black_before, 100.0 * scan.tone_clip.black_after, 1000.0 * (t_tone_1 - t_tone_0),
               1000.0 * (t_tone_2 - t_tone_1));
    else
      negicc::log_info("Tone stage: black %.3f white %.3f gamma %.4f contrast %.4f (highlight share %.3f); inner crop at "
               "white %.4f%% -> %.4f%%, at black %.4f%% -> %.4f%%; %.0f ms checking the clipping, %.0f ms converting "
               "with the curve\n",
               q.black, q.white, q.gamma, q.contrast, scan.tone_share, 100.0 * scan.tone_clip.white_before,
               100.0 * scan.tone_clip.white_after, 100.0 * scan.tone_clip.black_before,
               100.0 * scan.tone_clip.black_after, 1000.0 * (t_tone_1 - t_tone_0), 1000.0 * (t_tone_2 - t_tone_1));
  } else {
    backend.convert(out, export_pc, c.merged_matrix, scan.image());
  }
}

int convert(const Options& o, const Setup& s, Scan& scan, Conversion& c, Backend& backend) {
  OutputSpec& out = c.out;
  if (s.density) return convert_density(o, s, scan, c);
  if (!choose_output_space(o, s, out)) return 1;

  const double t_start = omp_get_wtime();
  // The shared pipeline (the colour pipeline part of negicc.h) with the frozen shoulder: the stage every consumer
  // runs. Only the sRGB encoding applies it.
  const negicc::PipelineConfig export_pc =
      negicc::make_pipeline_config(c.film_prof.data, c.knee, c.shoulder.x_hi,
                           is_wide_encoding(out.encoding) ? negicc::ENCODE_SRGB : out.encoding);
  convert_through_tone_stage(o, scan, c, out, export_pc, backend);
  scan.full_size_conversion = backend.convert_ran;
  if (out.encoding == negicc::ENCODE_CUSTOM) {
    cmsCloseProfile(out.xyz);
    cmsCloseProfile(out.custom);
    out.xyz = out.custom = nullptr;
  }
  const double t_end = omp_get_wtime();
  scan.t_full_conversion_ms = (t_end - t_start) * 1000.0;
  negicc::log_info("Processing time: %f\n", t_end - t_start);
  return 0;
}

// ---- skin: the skin stage on the converted picture ------------------------------------------------------------------

// The backbone, the Portra 400 intent adapter and the skin head, ready for the stage's one pass. The search's engine
// is used where one is loaded (a run with given values or one that reuses a previous record loads none); its adapter
// is replaced where it is another stock's and the Portra setting reads the field, which nothing after the conversion
// reads again. Throws what the engine throws.
static void ready_skin_engine(const Options& o, Setup& s, SkinRecord& rec) {
  if (!s.engine.is_loaded()) {
    const negicc::EmbeddedFile* trt = negicc::find_embedded_backbone(true);
    const negicc::EmbeddedFile* onnx = negicc::find_embedded_backbone(false);
    s.engine.load_memory(trt ? trt->data : nullptr, trt ? trt->size : 0, onnx ? onnx->data : nullptr,
                         onnx ? onnx->size : 0, o.dino_backend);
  }
  if (!s.engine.needs_adapter())
    throw std::runtime_error("--skin: the skin head reads the backbone's tokens; a fused model has none");
  const bool built_in_portra = s.engine.adapter_name() == kSkinAdapterDir && s.engine.adapter_path().empty();
  if (s.engine.adapter_name().empty() || (o.skin_portra && !built_in_portra)) {
    const negicc::EmbeddedFile* a = negicc::find_embedded_file(std::string(kSkinAdapterDir) + "/adapter.onnx");
    const negicc::EmbeddedFile* ae = negicc::find_embedded_file(std::string(kSkinAdapterDir) + "/adapter.engine");
    if (!a) throw std::runtime_error(std::string("--skin: the intent adapter ") + kSkinAdapterDir + " is not built in");
    s.engine.set_adapter(a->data, a->size, kSkinAdapterDir, 0, ae ? ae->data : nullptr, ae ? ae->size : 0);
  }
  rec.adapter = s.engine.adapter_path().empty() ? std::string("[built-in] ") + s.engine.adapter_name()
                                                 : s.engine.adapter_path();
  if (o.skin_head_file.empty()) {
    const negicc::EmbeddedFile* f = negicc::find_embedded_file(kSkinHeadFile);
    if (!f) throw std::runtime_error(std::string("--skin: the skin head ") + kSkinHeadFile + " is not built in");
    s.engine.set_skin_head(f->data, f->size);
    rec.head_path = std::string("[built-in] ") + kSkinHeadFile;
    rec.head_fp = memory_fingerprint(f->data, f->size);
  } else {
    std::ifstream in(o.skin_head_file, std::ios::binary);
    if (!in) throw std::runtime_error("--dino skin: cannot read " + negicc::control_escaped(o.skin_head_file));
    const std::vector<char> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (in.bad()) throw std::runtime_error("--dino skin: cannot read all of " + negicc::control_escaped(o.skin_head_file));
    try {
      s.engine.set_skin_head(bytes.data(), bytes.size());
    } catch (const std::exception& e) {
      throw std::runtime_error("--dino skin: " + negicc::control_escaped(o.skin_head_file) + ": " + e.what());
    }
    rec.head_path = o.skin_head_file;
    rec.head_fp = memory_fingerprint(bytes.data(), bytes.size());
  }
}

int skin(const Options& o, Setup& s, Scan& scan, Conversion& c) {
  if (!o.skin) return 0;
  const double t0 = omp_get_wtime();
  const OutputSpec& out = c.out;
  if (out.encoding != negicc::ENCODE_SRGB && out.encoding != negicc::ENCODE_SRGB_LINEAR && !is_wide_encoding(out.encoding)) {
    negicc::log_error("--skin needs a picture with -P srgb, srgb-g10, clay or large\n");
    return 1;
  }
  const negicc::SkinEncoding enc = is_wide_encoding(out.encoding)        ? negicc::kSkinWide
                                   : out.encoding == negicc::ENCODE_SRGB_LINEAR ? negicc::kSkinSrgbLinear
                                                                        : negicc::kSkinSrgb;
  LibRaw* tp = scan.proc.get();
  uint16_t* rgb = !scan.rgb3.empty() ? scan.rgb3.data() : &tp->imgdata.image[0][0];
  const int channels = !scan.rgb3.empty() ? 3 : 4;
  const int iw = tp->imgdata.sizes.iwidth, ih = tp->imgdata.sizes.iheight;

  SkinRecord& rec = scan.skin;
  rec.arg = o.skin_arg;
  rec.given = o.skin_move;
  rec.applied = o.skin_move;
  rec.portra = o.skin_portra;
  rec.portra_strength = o.skin_portra_strength;

  // The finished picture once more through the backbone: the skin head's cells, and the Portra 400 field.
  int pw = 0, ph = 0;
  const std::vector<uint8_t> preview =
      negicc::skin_preview(rgb, iw, ih, channels, enc, &out.wide, negicc::kSkinMaskSide, pw, ph);
  // The whole frame, then closer: half-frame tiles, and quarter-frame tiles where a trace of skin is undecided
  // (negicc::skin_field). Each look is one pass of the backbone on a window of the copy.
  negicc::DinoV3InferenceResult res;
  negicc::SkinField field;
  try {
    ready_skin_engine(o, s, rec);
    s.engine.set_skin_pass(true);
    res = s.engine.infer(preview.data(), pw, ph, pw * 3);
    if (res.skin_p.size() != (size_t)res.num_patches || res.num_patches < 1) {
      s.engine.set_skin_pass(false);
      negicc::log_error("--skin: the skin head gave no cells\n");
      return 1;
    }
    const negicc::SkinLook look = [&](int x, int y, int w, int h) {
      negicc::DinoV3InferenceResult r = s.engine.infer(preview.data() + ((size_t)y * pw + x) * 3, w, h, pw * 3);
      negicc::SkinCells cells;
      if (r.skin_p.size() == (size_t)r.num_patches) {
        cells.share = std::move(r.skin_p);
        cells.grid_w = r.grid_w;
        cells.grid_h = r.grid_h;
      }
      return cells;
    };
    field = negicc::skin_field(pw, ph, res.skin_p.data(), res.grid_w, res.grid_h, look);
    s.engine.set_skin_pass(false);
  } catch (const std::exception& e) {
    s.engine.set_skin_pass(false);
    negicc::log_error("--skin: %s\n", negicc::control_escaped(e.what()).c_str());
    return 1;
  }
  rec.grid_w = res.grid_w;
  rec.grid_h = res.grid_h;
  rec.half_tiles = field.half_tiles;
  rec.quarter_tiles = field.quarter_tiles;
  for (const float p : res.skin_p) rec.cells_half += p >= 0.5f;

  negicc::SkinMask mask = negicc::build_skin_mask(preview.data(), pw, ph, field.where);
  // mask_in: a person's corrections, painted on an overlay of this picture, and the mask made again with them.
  std::vector<float> corrected_cells;
  if (!o.skin_mask_in.empty()) {
    // The file at the mask's size; the file itself is let go before the mask is made again (a 60 MP 16-bit TIFF holds
    // about 360 MB).
    std::vector<uint8_t> painted;
    {
      negicc::RgbImage file;
      std::string err;
      const bool read = negicc::is_jpeg_file(o.skin_mask_in) ? negicc::read_jpeg(o.skin_mask_in, file, err)
                                                             : negicc::read_tiff(o.skin_mask_in, file, err);
      if (!read) {
        negicc::log_error("--skin mask_in: %s\n", negicc::control_escaped(err).c_str());
        return 1;
      }
      // The overlay has the picture's shape, to a hundredth: an editor may have saved it at another size.
      if (std::fabs((double)file.width * ph / ((double)file.height * pw) - 1.0) > 0.01) {
        negicc::log_error("--skin mask_in: '%s' is %d x %d, not the shape of this picture (%d x %d); write its overlay with "
                  "mask_out\n", negicc::control_escaped(o.skin_mask_in).c_str(), file.width, file.height, iw, ih);
        return 1;
      }
      painted = negicc::skin_overlay_resized(file.pixels.data(), file.width, file.height, file.channels, pw, ph);
    }
    const negicc::SkinEdits edits = negicc::read_skin_overlay(preview.data(), mask, painted.data());
    if (edits.difference > negicc::kSkinOverlayDifferenceMax) {
      negicc::log_error("--skin mask_in: '%s' is not an overlay of this picture as it is converted now (half of its pixels "
                "differ by %.0f of 255 or more); write a new one with mask_out and paint on that\n",
                negicc::control_escaped(o.skin_mask_in).c_str(), edits.difference);
      return 1;
    }
    rec.mask_in = o.skin_mask_in;
    rec.in_skin = edits.skin_share;
    rec.in_not_skin = edits.not_skin_share;
    rec.in_kept = edits.value_share;
    rec.in_unread = edits.unread_share;
    rec.in_difference = edits.difference;
    rec.mask_share_own = mask.share;
    if (edits.any()) {
      mask = negicc::build_skin_mask(preview.data(), pw, ph, field.where, &edits);
      double taken = 0.0;
      for (size_t i = 0; i < mask.weight.size(); ++i)
        if (edits.paint[i] == negicc::kSkinPaintSkin) taken += mask.weight[i];
      rec.in_skin_taken = taken / (double)mask.weight.size();
      corrected_cells = negicc::skin_mask_cells(mask, res.grid_w, res.grid_h);
    }
    negicc::log_info("Skin stage, mask_in: painted as skin %.2f%% of the picture, of which %.2f%% has the colour of the skin "
             "there and is in the mask; painted as not skin %.2f%%; kept from the overlay %.2f%%; the mask goes from "
             "%.2f%% to %.2f%% of the picture\n", 100.0 * edits.skin_share, 100.0 * rec.in_skin_taken,
             100.0 * edits.not_skin_share, 100.0 * edits.value_share, 100.0 * rec.mask_share_own, 100.0 * mask.share);
    if (!edits.any())
      negicc::log_warn("--skin mask_in: no correction found in '%s'; paint green where skin was missed and red where the "
               "mask is wrong\n", negicc::control_escaped(o.skin_mask_in).c_str());
    if (edits.unread_share > 0.005)
      negicc::log_warn("--skin mask_in: %.2f%% of the overlay is neither the picture, the mask's green, green paint nor red "
               "paint; the mask is negicc's own there\n", 100.0 * edits.unread_share);
    if (edits.skin_share > 0.0 && rec.in_skin_taken < 0.25 * edits.skin_share)
      negicc::log_warn("--skin mask_in: little of what is painted green has the colour of skin (%.2f%% of the picture out of "
               "%.2f%% painted)\n", 100.0 * rec.in_skin_taken, 100.0 * edits.skin_share);
  }
  // The cells the Portra setting reads the field's skin on: the skin head's of the whole frame, or the corrected
  // mask's share of each.
  const float* portra_cells = corrected_cells.empty() ? res.skin_p.data() : corrected_cells.data();
  rec.mask_w = mask.width;
  rec.mask_h = mask.height;
  rec.mask_share = mask.share;
  rec.mask_parts_own = mask.parts_with_own_colours;
  rec.colours = mask.colours;
  for (int k = 0; k < 3; ++k) rec.skin_lab[k] = mask.skin_lab[k];

  if (o.skin_portra && !mask.empty()) {
    rec.portra_applied = negicc::portra_skin_move(mask, portra_cells, res.mu.data(), res.sigma.data(),
                                                  res.num_patches, o.skin_portra_strength, rec.applied,
                                                  rec.portra_target_lab);
    if (!rec.portra_applied) {
      negicc::log_warn("--skin portra: no cell at least half skin to read the Portra field on, or skin with no colour; "
               "the setting moves nothing\n");
    } else {
      // The sum of the setting's move and the given one stays within the settings' own ranges.
      const float hue = std::min(std::max(rec.applied.hue, -kSkinHueMax), kSkinHueMax);
      const float sat = std::min(std::max(rec.applied.saturation, -kSkinSaturationMax), kSkinSaturationMax);
      if (hue != rec.applied.hue || sat != rec.applied.saturation) {
        negicc::log_warn("--skin portra: its move with the given ones (hue %+.1f degrees, saturation %+.0f %%) is held to the "
                 "settings' ranges (hue %+.1f, saturation %+.0f %%)\n", rec.applied.hue,
                 100.0 * rec.applied.saturation, hue, 100.0 * sat);
      }
      rec.applied.hue = hue;
      rec.applied.saturation = sat;
      const double* t = rec.portra_target_lab;
      negicc::log_info("Skin stage, Portra: the field's skin is a* %.1f b* %.1f (chroma %.1f, hue %.1f deg), the picture's "
               "a* %.1f b* %.1f (chroma %.1f, hue %.1f deg); strength %.2f\n", t[1], t[2], std::hypot(t[1], t[2]),
               std::atan2(t[2], t[1]) * 180.0 / M_PI, rec.skin_lab[1], rec.skin_lab[2],
               std::hypot(rec.skin_lab[1], rec.skin_lab[2]),
               std::atan2(rec.skin_lab[2], rec.skin_lab[1]) * 180.0 / M_PI, o.skin_portra_strength);
    }
  }

  rec.counts = negicc::apply_skin(rgb, iw, ih, channels, enc, &out.wide, mask, rec.applied);
  rec.ran = true;
  rec.ms = (omp_get_wtime() - t0) * 1000.0;
  const double px = (double)rec.counts.pixels;
  if (mask.empty()) {
    negicc::log_warn("--skin: no skin found in this picture (%d of %d cells at least half skin, %d closer looks%s); it is "
             "written unchanged\n", rec.cells_half, res.num_patches, rec.half_tiles + rec.quarter_tiles,
             rec.cells_half > 0 && !mask.colours.valid ? ", none of a skin hue" : "");
  } else {
    negicc::log_info("Skin stage: at white %.4f%% -> %.4f%%, at black %.4f%% -> %.4f%% of the picture; lightness %+.2f stops, "
             "saturation %+.0f %%, hue %+.1f degrees through a mask of %.2f%% of the picture (%d of %d cells at "
             "least half skin, %d + %d closer looks; skin L* %.1f a* %.1f b* %.1f before); %.2f%% of the pixels "
             "changed; %.0f ms\n",
             100.0 * rec.counts.white_before / px, 100.0 * rec.counts.white_after / px,
             100.0 * rec.counts.black_before / px, 100.0 * rec.counts.black_after / px, rec.applied.lightness,
             100.0 * rec.applied.saturation, rec.applied.hue, 100.0 * mask.share, rec.cells_half, res.num_patches,
             rec.half_tiles, rec.quarter_tiles, rec.skin_lab[0], rec.skin_lab[1], rec.skin_lab[2],
             100.0 * rec.counts.changed / px, rec.ms);
  }
  if (!o.skin_mask_out.empty()) scan.skin_overlay = negicc::skin_overlay(preview.data(), mask);
  return 0;
}

// ---- write: the output file and its sidecar -------------------------------------------------------------------------
// The picture's TIFF, or the density file with its print CLFs, and the JSON sidecar that records the conversion.

// The density file and its print CLF: the density record, the print --print names, and the file. The record's JSON
// goes to density_json for the sidecar, the print to prints; opened is set once the density file is opened for
// writing. Returns 0, or nonzero when a print or a file cannot be made.
static int write_density(const Options& o, const Setup& s, Scan& scan, Conversion& c, std::string& density_json,
                         negicc::DensityPrints& prints, OutputSet& outs, bool& opened) {
  LibRaw* proc = scan.proc.get();
  int ret;
  // The density file and its metadata (the print part of negicc.h): the same record in the file and in the sidecar.
  negicc::DensityRecord rec;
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
  // The print of the file (the print part of negicc.h), for the print material --print names: how the frame prints on
  // it, recorded in the metadata, and the CLF that goes beside it. Without --print there is none.
  prints = negicc::density_prints(rec, o.output, o.print);
  // A print asked for and not made fails the run, as on a picture output (and writes nothing, below).
  if (!prints.error.empty()) negicc::log_error("--print: %s\n", prints.error.c_str());
  rec.print_json = prints.metadata_json;
  density_json = negicc::density_metadata_json(rec);
  DensityFileInfo info;
  info.make = proc->imgdata.idata.make;
  info.model = proc->imgdata.idata.model;
  info.software = rec.tool_version;
  info.timestamp = (long long)proc->imgdata.other.timestamp;
  info.file_name = o.output;   // the DPX header names the output, not the temporary file it is written to
  const RgbInput img = scan.image();
  if (!prints.error.empty()) return 1;
  // The CLF, then the density file, each to its staged temporary (OutputSet): the run's write renames them all only
  // when every one is written.
  std::string clf_tmp;
  if (!prints.path.empty()) {
    clf_tmp = outs.stage(prints.path);
    if (clf_tmp.empty()) return 1;
  }
  const std::string out_tmp = outs.stage(o.output);
  if (out_tmp.empty()) return 1;
  ret = write_print_clf(rec, prints, clf_tmp);
  if (ret == 0) {
    negicc::log_info("Writing %s '%s'\n", o.output_dpx ? "DPX" : "TIFF", negicc::control_escaped(o.output).c_str());
    ret = o.output_dpx ? write_density_dpx(out_tmp, img.pixels, img.width, img.height, img.channels, density_json,
                                           c.density.encoding, o.density_measure, info, &opened)
                       : write_density_tiff(out_tmp, img.pixels, img.width, img.height, img.channels, density_json,
                                            info, &opened);
  }
  return ret;
}

// The output's colour space as the sidecar names it, from its encoding and the profile attached.
static std::string colorspace_name(const Options& o, negicc::OutputEncoding encoding, const std::string& attach_profile) {
  std::string cs_name = "camera-linear";
  if (encoding == negicc::ENCODE_SRGB) {
    cs_name = "srgb";
  } else if (encoding == negicc::ENCODE_SRGB_LINEAR) {
    cs_name = "srgb-linear";
  } else if (encoding == negicc::ENCODE_CUSTOM) {
    cs_name = attach_profile;
  } else if (encoding == negicc::ENCODE_NONE) {
    cs_name = attach_profile.empty() ? "camera-linear" : attach_profile;
  } else if (encoding == negicc::ENCODE_DENSITY) {
    cs_name = o.colorspace;
  } else if (encoding == negicc::ENCODE_CLAY) {
    cs_name = "clay";
  } else if (encoding == negicc::ENCODE_LARGE) {
    cs_name = "large";
  }
  return cs_name;
}

// Where the frame came from, as the sidecar names it: auto (or auto_fallback), cli, or none.
static std::string roi_source_name(const Options& o, const Scan& scan) {
  std::string roi_source = "none";
  if (o.roi_auto) {
    roi_source = (scan.frame_det.conf < negicc::kLowFrameConfidence) ? "auto_fallback" : "auto";
  } else if (scan.has_roi) {
    roi_source = "cli";
  }
  return roi_source;
}

// The sidecar's contents (sidecar.cc write_json_sidecar): the conversion, its inputs, the search, the print and
// the tone stage, recorded into sc from the run's options, setup, scan and conversion.
static void fill_sidecar(Sidecar& sc, const Options& o, const Setup& s, Scan& scan, Conversion& c,
                         const nlohmann::ordered_json& used, const std::string& density_json,
                         const std::string& cs_name, const std::string& roi_source, bool film_base_applied) {
  LibRaw* proc = scan.proc.get();
  const negicc::OutputEncoding encoding = c.out.encoding;
  const int out_w = proc->imgdata.sizes.iwidth, out_h = proc->imgdata.sizes.iheight;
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
  if (scan.base_det_format != negicc::FILM_FORMAT_AUTO) sc.film_format = negicc::film_format_name(scan.base_det_format);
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
  sc.knob_base_a = scan.cand.knob_base_a;
  sc.print_floor_frame = scan.print_floor_frame;
  sc.print_floor_frame_conf = scan.print_floor_frame_conf;
  for (int k = 0; k < 3; ++k) sc.print_floor_found_rgb[k] = scan.print_floor_found_rgb[k];
  sc.film_base_detection = s.is_bundle ? &scan.film_base : nullptr;
  sc.uncalibrated_rgb = scan.uncalibrated_rgb.active ? &scan.uncalibrated_rgb : nullptr;
  sc.span_precond = (scan.uncalibrated_rgb.active && scan.uncalibrated_rgb.no_rebate) ? &scan.span_precond : nullptr;
  sc.film_base_capture_json = scan.base_capture_json;
  sc.density_json = density_json;
  // As the sidecar's writer writes it: a byte that is not UTF-8 as U+FFFD.
  sc.used_json = used.dump(-1, ' ', false, nlohmann::ordered_json::error_handler_t::replace);
  sc.density_fit_off = s.density && s.white_light && o.fit_curves == Options::kFitCurvesOff;
  sc.print_fit_off = !s.print_id.empty() && s.white_light && o.fit_curves == Options::kFitCurvesOff;
  const bool any_print = !s.print_id.empty() || (s.density && !o.print.material.empty());
  sc.fit_clut_arg = (!any_print && !s.scene_picture) || o.fit_clut == Options::kFitClutAuto ? nullptr
                    : o.fit_clut == Options::kFitClutOn                                     ? "on"
                                                                                            : "off";
  // The CLUT fit: a scene picture's from its stages (scan.cand), else the print's or a reused run's (s).
  const negicc::ClutFitResult& cm = scan.cand.clut_fit;
  sc.clut_fit_scene = s.print_id.empty() && !s.density && (cm.cells || s.clut_fit_cells);
  sc.clut_fit_cells = cm.cells ? cm.cells.get() : s.clut_fit_cells.get();
  sc.clut_fit = cm.cells ? cm.clut_fit.get() : s.clut_fit.get();
  sc.clut_fit_ms = cm.cells ? cm.ms : s.clut_fit_ms;
  sc.clut_fit_x_hi = cm.cells ? cm.x_hi : s.clut_fit_x_hi;
  sc.clut_fit_encoding = cm.cells ? cm.encoding : s.clut_fit_encoding;
  sc.clut_fit_keeps_outside = cm.cells ? cm.keeps_outside : s.clut_fit_keeps_outside;
  sc.scene_fit_off = s.scene_picture && s.white_light && o.fit_curves == Options::kFitCurvesOff;
  sc.scene_at_print = scan.cand.auto_res.print_exposure != nullptr || s.cached_sidecar.print_exposure != nullptr;
  {
    const negicc::PrintExposure* px = scan.cand.auto_res.print_exposure ? scan.cand.auto_res.print_exposure.get()
                                                                 : s.cached_sidecar.print_exposure.get();
    sc.scene_print_target = px && px->bracket_given ? (int)std::lround(px->t) - 1 : -1;
  }
  sc.scene_print_id = s.scene_print.id;
  sc.scene_print_base_k = scan.scene_print_base_k;
  sc.scene_tone_arg = o.tone_stage == Options::kToneStageOff                ? "off"
                      : o.tone_stage == Options::kToneStageOn               ? "on"
                      : o.tone_fallback == negicc::kToneFallbackHighlightsFirst     ? "highlights_first"
                      : o.tone_fallback == negicc::kToneFallbackLeastTotal          ? "least_total"
                                                                            : nullptr;
  sc.print_value = s.print_value;
  sc.print_settings = s.print_settings;
  sc.print_id = s.print_id;
  sc.print_name = s.print_name;
  sc.scene = s.print_id.empty() && !s.density;
  if (!o.colorspace.empty() && !s.density) {
    sc.picture = s.print_id.empty() ? "scene" : "print";
    sc.picture_choice = !o.print.material.empty() ? "--print"
                        : o.scene                 ? "--scene"
                        : s.print_not_made.empty() ? "default"
                                                  : "scene: the profile cannot print (" + s.print_not_made + ")";
  }
  sc.print_file = s.print_file;
  sc.print_file_sha256 = s.print_file_sha256;
  if (s.is_bundle) sc.bundle_files = bundle_side_files(s.bundle);
  sc.print_greys_not_held = s.print_greys_not_held;
  sc.print_greys_own = s.print_greys_own;
  std::string print_bracket_name;   // a picture print's bracket as recorded: nearest its final A
  if (!s.print_id.empty()) {
    sc.print_a = s.print_a;
    sc.print_a_is_apd = s.bundle.has_standard_density;
    sc.grey_balance_synthesized = s.bundle.grey_balance.synthesized;
    for (int c = 0; c < 3; ++c) sc.print_paper_xyz[c] = s.print.paper_xyz[c];
    // The recorded bracket and its A_mid: the one nearest the final A (after the knobs, their moved A), as the search
    // names the one nearest its own. The picture renders through the search's bracket's print ICC either way.
    if (c.bundle_target_idx >= 0 && !s.print.continuum.a_mid.empty() && !s.bundle.targets.empty()) {
      const int nearest = negicc::nearest_bracket(s.print.continuum.a_mid, s.print_a);
      if (nearest >= 0 && (size_t)nearest < s.bundle.targets.size()) {
        sc.print_bracket_a_mid = s.print.continuum.a_mid[nearest];
        print_bracket_name = s.bundle.targets[nearest].name;
      }
    }
    negicc::print_tilt_at(s.bundle, s.print_a, sc.print_tilt);   // a picture print always has its search's A (solve)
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
      sc.print_gains_held = s.print_res.gains_held;
    }
  }
  sc.balance_gains = s.white_light ? scan.balance_gains : nullptr;
  sc.profile_path = s.is_bundle ? s.bundle.path : s.film_prof_arg;
  sc.is_bundle = s.is_bundle;
  if (s.is_bundle) sc.donor_bundle_key = s.bundle.donor_bundle_key;
  sc.bundle_target_name = print_bracket_name.empty() ? c.bundle_target_name : print_bracket_name;
  sc.bundle_target_idx = c.bundle_target_idx;
  sc.input_space = s.bundle.input_space;
  sc.merged_matrix = c.merged_matrix;
  sc.exposure_comp = c.exposure_comp;
  sc.gain_g = c.gain_g;
  sc.gain_b = c.gain_b;
  sc.station_params = c.station_params ? c.station_params->data() : nullptr;
  sc.pin_mask = c.pin_mask;
  if (s.pinned_search) {
    sc.pin_values[0] = o.exposure_comp;
    sc.pin_values[1] = o.gain_g;
    sc.pin_values[2] = o.gain_b;
    sc.pin_target = s.manual_target_idx;
  }
  sc.knee = c.knee;
  sc.shoulder = c.shoulder;
  if (encoding != negicc::ENCODE_SRGB && !is_wide_encoding(encoding) && sc.shoulder.active()) {
    // Only the sRGB output applies the roll-off: record it as off (keeping the measured 99.5% point).
    sc.shoulder.x_hi = 1.0f;
    sc.shoulder.source = "off";
    sc.shoulder.has_knee = false;
  }
  sc.dino = s.use_dino && !scan.has_auto_res && !s.has_cached_sidecar ? &c.dino_res : nullptr;
  sc.search_renderer = dynamic_cast<const negicc::GpuRenderer*>(s.renderer.get())       ? "gpu"
                       : dynamic_cast<const negicc::CompareRenderer*>(s.renderer.get()) ? "cpu, compared with the gpu"
                                                                                : "cpu";
  sc.dino_model = s.dino_path;
  sc.dino_backend = s.has_cached_sidecar ? s.cached_sidecar.dino_backend
                                         : (s.use_dino ? std::string(s.engine.backend_used()) : o.dino_backend);
  sc.dino_arg = o.dino_arg;
  sc.dino_iters_given = o.dino_iters_given;
  if (o.dino_backend != "auto") sc.dino_backend_arg = o.dino_backend;
  sc.dino_iters = o.dino_iters;
  sc.auto_res = scan.has_auto_res && !s.has_cached_sidecar ? &scan.cand.auto_res : nullptr;
  if (sc.auto_res && scan.shadow_search.ran)
    sc.shadow_json_str = shadow_alternative_json(scan.shadow_search, scan.shadow_choice).dump();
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
    if (!s.print_id.empty() && std::isfinite(s.print_a))
      sc.cached_print_search_json_str = s.cached_sidecar.print_search_json_str;
  }
  if (scan.cand.has_knob_res) {
    sc.has_knobs = true;
    sc.brightness = o.brightness;
    sc.tint = o.tint;
    sc.warmth = o.warmth;
    for (int i = 0; i < 3; ++i) sc.knob_base[i] = scan.cand.knob_base[i];
    sc.knob_res = scan.cand.knob_res;
    sc.has_knob_searched = scan.cand.has_knob_searched;
    for (int i = 0; i < 3; ++i) sc.knob_searched[i] = scan.cand.knob_searched[i];
    sc.knob_searched_residual = scan.cand.knob_searched_residual;
  } else if (s.density && o.knobs_given && !o.print.material.empty()) {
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
                 : scan.cand.has_tone              ? &scan.cand.tone_curve
                                           : nullptr;
  sc.tone_targets = scan.tone_applied || scan.tone_moved_nothing ? &scan.tone_targets : nullptr;
  sc.tone_moved_nothing = scan.tone_moved_nothing;
  sc.tone_share = scan.tone_share;
  sc.tone_shadow_share = scan.tone_shadow_share;
  // The rule that chose the curve where no share of the moves held both ends (Options::tone_fallback).
  if (scan.tone_fell_back)
    sc.tone_fallback = o.tone_fallback == negicc::kToneFallbackShadowsFirst      ? "shadows_first"
                       : o.tone_fallback == negicc::kToneFallbackHighlightsFirst ? "highlights_first"
                                                                         : "least_total";
  sc.tone_applied = scan.tone_applied;
  sc.tone_clip = &scan.tone_clip;
  if (!scan.cand.input_curves_source.empty()) {
    sc.input_curves_source = scan.cand.input_curves_source;
    sc.input_curves = &scan.cand.input_curves;
    sc.cli_input_curves = scan.cand.has_knob_curves ? &scan.cand.knob_curves : nullptr;
    sc.curve_fit = (scan.cand.input_curves_source == "fit" || scan.cand.input_curves_source == "auto") &&
                           !s.has_cached_sidecar
                       ? &scan.cand.curve_fit
                       : nullptr;
  }
  if (s.print_fit_ran) {   // the print's own curve fit (fit_print_curves), in the scene fit's block
    sc.input_curves_source = o.fit_curves == Options::kFitCurvesOn ? "fit" : "auto";
    sc.input_curves = &s.print_fit.fit.curves;
    sc.cli_input_curves = nullptr;
    sc.curve_fit = &s.print_fit;
  }
  if (scan.cand.tone_stage_ran && !s.has_cached_sidecar) {
    sc.tone_stage_plan = &scan.cand.tone_stage;
    sc.tone_plan = &scan.cand.tone_plan;
  }
  if (scan.skin.ran) sc.skin = &scan.skin;
  sc.skin_head_file = o.skin_head_file;
}

int write(const Options& o, const Setup& s, Scan& scan, Conversion& c) {
  LibRaw* proc = scan.proc.get();
  const std::string& attach_profile = c.out.attach_profile;
  const negicc::OutputEncoding encoding = c.out.encoding;

  const nlohmann::ordered_json used = conversion_used(o, s, scan, c);

  const double t_tiff_0 = omp_get_wtime();
  int ret = 0;
  std::string density_json;
  negicc::DensityPrints prints;
  bool opened = false;
  // Every output goes to a temporary file beside it and is renamed into place only when all are written: a run that
  // fails leaves each file that was there as it was (OutputSet).
  OutputSet outs;
  if (s.density) {
    ret = write_density(o, s, scan, c, density_json, prints, outs, opened);
  } else {
    const std::string out_tmp = outs.stage(o.output);
    if (out_tmp.empty()) {
      ret = 1;
    } else {
      negicc::log_info("Writing TIFF '%s'\n", negicc::control_escaped(o.output).c_str());
      ret = write_tiff(proc, attach_profile, out_tmp, s.is_bundle ? c.embedded_icc : std::vector<uint8_t>{},
                       scan.rgb3.empty() ? nullptr : scan.rgb3.data(), &opened);
    }
    // --skin mask_out: the mask as a green overlay on the picture before the move, at the mask's size.
    if (ret == 0 && !o.skin_mask_out.empty() && scan.skin.ran) {
      const std::string mask_tmp = outs.stage(o.skin_mask_out);
      if (mask_tmp.empty()) {
        ret = 1;
      } else {
        negicc::log_info("Writing the skin mask's overlay '%s'\n", negicc::control_escaped(o.skin_mask_out).c_str());
        const int mw = scan.skin.mask_w, mh = scan.skin.mask_h;
        ret = skin_overlay_is_jpeg(o.skin_mask_out)
                  ? write_rgb8_jpeg(mask_tmp, scan.skin_overlay.data(), mw, mh)
                  : write_rgb8_tiff(mask_tmp, scan.skin_overlay.data(), mw, mh,
                                    std::string("neg_process ") + neg_process_version());
        scan.skin.mask_out = o.skin_mask_out;
      }
    }
  }
  scan.t_tiff_write_ms = (omp_get_wtime() - t_tiff_0) * 1000.0;

  // An older sidecar describes the picture that was at the output. A failed run replaced nothing, so the sidecar stays,
  // except where the output is a device or a pipe written directly and its writing began. With --no-metadata it goes
  // once the picture that replaces it is in place. Every failure exits 1.
  const std::string json_path = o.output + ".json";
  if (ret != 0) {
    if (opened && outs.any_direct()) unlink(json_path.c_str());
    return 1;
  }
  if (o.no_metadata) {
    if (!outs.commit()) return 1;
    unlink(json_path.c_str());
    return 0;
  }

  const std::string cs_name = colorspace_name(o, encoding, attach_profile);
  const std::string roi_source = roi_source_name(o, scan);

  // A bundle conversion takes the film base read from the scan (Scan::film_base), else the bundle's.
  const bool film_base_applied = s.is_bundle && scan.film_base.found;

  Sidecar sc;
  fill_sidecar(sc, o, s, scan, c, used, density_json, cs_name, roi_source, film_base_applied);
  // A density file's print, as its replay gives it.
  if (s.density && !prints.path.empty()) {
    sc.print_value = negicc::print_settings_value(o.print, prints.material);
    sc.print_settings = negicc::print_settings_record(prints.material);
  }
  // The sidecar last: staged and written, then every output renamed into place, the sidecar after the files it
  // describes. A sidecar that cannot be written fails the run, which replaces nothing.
  const std::string json_tmp = outs.stage(json_path);
  if (json_tmp.empty() || !write_json_sidecar(sc, json_tmp)) return 1;
  return outs.commit() ? 0 : 1;
}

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

  OutputSpec out;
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
      pp.prof.data, negicc::kKnee, 1.0f, is_wide_encoding(out.encoding) ? negicc::ENCODE_SRGB : out.encoding);
  CpuBackend backend;
  backend.convert(out, pc, kIdentity, RgbInput{&image[0][0], w, h, 4});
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
