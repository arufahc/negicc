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

// Full-resolution mosaic debayer/merge and pixel-pipeline conversion backends (CPU and CUDA).

#include "convert/full_converter.h"

#include <lcms2.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

#include "convert/preview_renderer.h"
#include "convert/render_gpu.h"
#include "convert/row_kernel.h"
#include "preprocess/debayer.h"
#include "preprocess/rgb_view.h"

namespace negicc {

namespace {

// The debayer's and the merge's arguments for a region of a mosaic.
GrainAwareDebayerArgs debayer_args(const MosaicInput& in, const Region& region, int dst_w, int dst_h,
                                   uint16_t* rgb_out) {
  GrainAwareDebayerArgs ga{};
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

PixelShiftMergeArgs merge_args(const MosaicInput& in, const Region& region, int dst_w, int dst_h,
                               uint16_t* rgb_out) {
  PixelShiftMergeArgs pm{};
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

// Device memory, freed at the end of its scope.
struct DeviceMem {
  void* p = nullptr;
  DeviceMem() = default;
  DeviceMem(const DeviceMem&) = delete;
  DeviceMem& operator=(const DeviceMem&) = delete;
  ~DeviceMem() { reset(); }
  void reset() {
    gpu_free(p);
    p = nullptr;
  }
  void* alloc(size_t bytes) {
    reset();
    p = gpu_malloc(bytes);
    return p;
  }
  void* upload(const void* host, size_t bytes) {
    gpu_upload(alloc(bytes), host, bytes);
    return p;
  }
};

NEGICC_ROW_INLINE void convert_srgb_row(const PipelineConfig& pc, const float merged_matrix[9], bool tone,
                                        int width, int ch, uint16_t* row) {
  alignas(32) uint16_t ur[kRowChunk], ug[kRowChunk], ub[kRowChunk];
  alignas(32) float r[kRowChunk], g[kRowChunk], b[kRowChunk];
  for (int x0 = 0; x0 < width; x0 += kRowChunk) {
    const int len = std::min(kRowChunk, width - x0);
    uint16_t* dst = row + (size_t)x0 * ch;
    row_load(dst, ch, len, ur, ug, ub);
    row_convert_linear(pc, merged_matrix, ur, ug, ub, r, g, b, len);
    row_to_display(pc, r, g, b, len);
    if (tone) {
      for (int i = 0; i < len; ++i) {
        const Rgb tv = apply_tone(pc.tone, Rgb{r[i], g[i], b[i]});
        r[i] = tv.r;
        g[i] = tv.g;
        b[i] = tv.b;
      }
    }
    row_encode_codes<uint16_t>(r, g, b, len, pc.encoding, dst, ch);
  }
}

NEGICC_ROW_INLINE void convert_wide_row(const PipelineConfig& pc, const WideOutput& w,
                                        const PowerCodes& ptable, const float merged_matrix[9],
                                        int width, int ch, uint16_t* row) {
  alignas(32) uint16_t ur[kRowChunk], ug[kRowChunk], ub[kRowChunk];
  alignas(32) float r[kRowChunk], g[kRowChunk], b[kRowChunk];
  for (int x0 = 0; x0 < width; x0 += kRowChunk) {
    const int len = std::min(kRowChunk, width - x0);
    uint16_t* dst = row + (size_t)x0 * ch;
    row_load(dst, ch, len, ur, ug, ub);
    row_convert_pcs(pc, merged_matrix, ur, ug, ub, r, g, b, len);
    row_pcs_to_linear_unclamped(r, g, b, len);
    row_wide_tail(pc, w, ptable, r, g, b, len, dst, ch);
  }
}

NEGICC_ROW_INLINE void convert_pcs_row(const PipelineConfig& pc, const float merged_matrix[9],
                                       int width, int ch, const uint16_t* row, float* xyz_row) {
  alignas(32) uint16_t ur[kRowChunk], ug[kRowChunk], ub[kRowChunk];
  alignas(32) float r[kRowChunk], g[kRowChunk], b[kRowChunk];
  for (int x0 = 0; x0 < width; x0 += kRowChunk) {
    const int len = std::min(kRowChunk, width - x0);
    row_load(row + (size_t)x0 * ch, ch, len, ur, ug, ub);
    row_convert_pcs(pc, merged_matrix, ur, ug, ub, r, g, b, len);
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
void convert_srgb_row_avx2(const PipelineConfig& pc, const float merged_matrix[9], bool tone,
                           int width, int ch, uint16_t* row) {
  convert_srgb_row(pc, merged_matrix, tone, width, ch, row);
}

__attribute__((noinline, target("avx2")))
void convert_wide_row_avx2(const PipelineConfig& pc, const WideOutput& w,
                           const PowerCodes& ptable, const float merged_matrix[9],
                           int width, int ch, uint16_t* row) {
  convert_wide_row(pc, w, ptable, merged_matrix, width, ch, row);
}

__attribute__((noinline, target("avx2")))
void convert_pcs_row_avx2(const PipelineConfig& pc, const float merged_matrix[9],
                          int width, int ch, const uint16_t* row, float* xyz_row) {
  convert_pcs_row(pc, merged_matrix, width, ch, row, xyz_row);
}
#endif

}  // namespace

void CpuBackend::render(const MosaicInput& in, const Region& region, int dst_w, int dst_h,
                        std::vector<uint16_t>& rgb_out, const std::function<void(int)>&) {
  rgb_out.resize((size_t)std::max(dst_w, 0) * std::max(dst_h, 0) * 3);
  if (in.n_frames == 1) cpu_grain_aware_debayer(debayer_args(in, region, dst_w, dst_h, rgb_out.data()));
  else cpu_pixel_shift_merge(merge_args(in, region, dst_w, dst_h, rgb_out.data()));
  render_ran = "cpu";
}

void GpuBackend::render(const MosaicInput& in, const Region& region, int dst_w, int dst_h,
                        std::vector<uint16_t>& rgb_out, const std::function<void(int)>& frame_done) {
  // The CPU's when there is nothing to render or no device runs this build's kernels. The device is asked for here,
  // where a step first needs it, so a run without such a step never starts it.
  if (dst_w <= 0 || dst_h <= 0 || in.width <= 0 || in.height <= 0 || !gpu_device_available()) {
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
    if (!in.flat_tables) throw GpuError("a flat field without its tables cannot be copied to the device");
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
  if (dev.n_frames == 1) gpu_grain_aware_debayer(debayer_args(dev, region, dst_w, dst_h, dev_out));
  else gpu_pixel_shift_merge(merge_args(dev, region, dst_w, dst_h, dev_out));
  // The kernel has finished (the two calls wait for it). The device's mosaics and flat field go before the host's
  // picture is made, which is first written by the download: the picture is never held beside the mosaics.
  for (DeviceMem& f : frames) f.reset();
  flat_block.reset();
  rgb_out.resize((size_t)dst_w * dst_h * 3);
  gpu_download(rgb_out.data(), dev_out, out_bytes);
  render_ran = "gpu";
}

void GpuBackend::convert(const OutputSpec& out, const PipelineConfig& pc, const float merged_matrix[9],
                         const RgbInput& img) {
  // The CPU's for an encoding or a layout the device's render does not make, and when no device runs this build's
  // kernels (asked for last, so that a conversion the device would not run anyway does not start it).
  if ((out.encoding != ENCODE_SRGB && out.encoding != ENCODE_SRGB_LINEAR && !is_wide_encoding(out.encoding)) ||
      img.channels != 3 ||
      !gpu_device_available()) {
    CpuBackend::convert(out, pc, merged_matrix, img);
    return;
  }
  // The picture is copied to the device and read there, so the result may be copied back over it.
  const RgbView frame = RgbView::from_interleaved_rgb(img.pixels, img.width, img.height);
  GpuRenderer renderer;
  renderer.render_over_frame = true;   // the device holds the picture once: the render replaces its copy
  renderer.bind_frame(frame);
  RenderArgs a{};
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

void CpuBackend::convert(const OutputSpec& out, const PipelineConfig& pc, const float merged_matrix[9],
                         const RgbInput& img) {
  convert_ran = "cpu";
  const int width = img.width, height = img.height, ch = img.channels;
  uint16_t* pixels = img.pixels;
  if (width <= 0 || height <= 0) return;
#if NEGICC_ROW_AVX2
  const bool use_avx2 = row_kernel_use_avx2();
#endif

  if (out.encoding == ENCODE_SRGB || out.encoding == ENCODE_SRGB_LINEAR) {
    const bool tone = pc.encoding == ENCODE_SRGB && pc.tone.lut && pc.tone.n > 0;
    if (pc.encoding == ENCODE_SRGB) (void)srgb_codes();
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
    const WideOutput& w = out.wide;
    const auto ptable = power_codes(w.inv_gamma);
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
  } else if (out.encoding == ENCODE_CUSTOM) {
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
        const Rgb v = convert_pixel_corrected(pc, merged_matrix, px);
        px[0] = quantize_u16(v.r);
        px[1] = quantize_u16(v.g);
        px[2] = quantize_u16(v.b);
      }
    }
  }
}

std::unique_ptr<Backend> make_full_backend(bool allow_gpu) {
  if (allow_gpu) return std::make_unique<GpuBackend>();
  return std::make_unique<CpuBackend>();
}

}  // namespace negicc
