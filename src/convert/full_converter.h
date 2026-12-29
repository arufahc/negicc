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

// Full-resolution mosaic debayer/merge and pixel-pipeline conversion backends (CPU and CUDA), shared by the library
// and neg_process (negicc.h includes it).

#ifndef NEGICC_FULL_CONVERTER_H
#define NEGICC_FULL_CONVERTER_H

#include <lcms2.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "convert/color_chain.h"
#include "preprocess/flat_field.h"
#include "print/density.h"

namespace negicc {

// The scan as data for a backend: a CFA mosaic (one, or the four frames of a pixel shift), black subtracted, in place.
struct MosaicInput {
  const uint16_t* frames[4] = {nullptr, nullptr, nullptr, nullptr};
  int n_frames = 0;                      // 1, or 4 for a pixel shift
  size_t pitch = 0;                      // uint16_t elements per row
  int width = 0, height = 0;             // the visible sensor area
  unsigned filters = 0;                  // LibRaw's CFA pattern
  float white_level = 65535.0f;          // the clipping level above black
  FlatSampleArgs flat;                   // the flat field at full size (empty without one)
  const FlatTables* flat_tables = nullptr;   // the tables flat points into (for a copy on a device)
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
  OutputEncoding encoding = ENCODE_NONE;
  std::string attach_profile;            // "srgb", "srgb-g10", "clay", "large", an ICC file, or the -p profile
  cmsHPROFILE xyz = nullptr;             // ENCODE_CUSTOM: the XYZ input and the output profile
  cmsHPROFILE custom = nullptr;
  WideOutput wide{};                     // ENCODE_LARGE / ENCODE_CLAY: the matrix and gamma (large_output / clay_output)
};

// The density output's conversion (the print part of negicc.h): the measure's matrix, the encoding and the clamped
// pixels.
struct DensityOutput {
  double base_level = 1.0;               // what the film base lands on after the film base's merged matrix
  float merged[9] = {0};                 // that matrix (crosstalk correction x film base scale), E = g = b = 1
  DensityEncoding encoding;
  DensityClip clip;
};

inline bool is_wide_encoding(OutputEncoding e) { return e == ENCODE_LARGE || e == ENCODE_CLAY; }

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
  virtual void convert(const OutputSpec& out, const PipelineConfig& pc, const float merged_matrix[9],
                       const RgbInput& img) = 0;
  // Where the last render and the last convert ran: "cpu" or "gpu" (the record's "full_size").
  const char* render_ran = "cpu";
  const char* convert_ran = "cpu";
};

class CpuBackend : public Backend {
 public:
  void render(const MosaicInput& in, const Region& region, int dst_w, int dst_h, std::vector<uint16_t>& rgb_out,
              const std::function<void(int)>& frame_done) override;
  void convert(const OutputSpec& out, const PipelineConfig& pc, const float merged_matrix[9],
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
  void convert(const OutputSpec& out, const PipelineConfig& pc, const float merged_matrix[9],
               const RgbInput& img) override;
};

// Returns a GpuBackend when allow_gpu is true (falling back to CPU automatically if no device runs this build's
// kernels), or a CpuBackend otherwise.
std::unique_ptr<Backend> make_full_backend(bool allow_gpu);

}  // namespace negicc

#endif  // NEGICC_FULL_CONVERTER_H
