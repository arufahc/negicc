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

// The debayers and the pixel-shift merge of the full-size image, on the CPU and on a CUDA device (negicc.h
// includes it).

#ifndef NEGICC_DEBAYER_H
#define NEGICC_DEBAYER_H

#include <cstddef>
#include <cstdint>

#include "preprocess/flat_field.h"

namespace negicc {

struct PreviewDebayerArgs {
    const uint16_t* cfa_bayer = nullptr;
    int src_w = 0, src_h = 0;
    int rx = 0, ry = 0, rw = 0, rh = 0;
    int rot_cw = 0;
    bool hflip = false, vflip = false;
    int dst_w = 0, dst_h = 0;
    unsigned int filters = 0;
    uint16_t* rgb_out = nullptr;
    FlatSampleArgs flat{};
    int flat_x0 = 0, flat_y0 = 0;
    size_t cfa_pitch = 0;  // 0 defaults to src_w
};

struct GrainAwareDebayerArgs {
    const uint16_t* cfa_bayer = nullptr;
    int src_w = 0, src_h = 0;
    int rx = 0, ry = 0, rw = 0, rh = 0;
    int rot_cw = 0;
    bool hflip = false, vflip = false;
    int dst_w = 0, dst_h = 0;
    unsigned int filters = 0;
    float white_level = 65535.0f;
    float eps = 4096.0f;
    uint16_t* rgb_out = nullptr;
    FlatSampleArgs flat{};
    int flat_x0 = 0, flat_y0 = 0;
    size_t cfa_pitch = 0;  // 0 defaults to src_w
};

struct PixelShiftMergeArgs {
    const uint16_t* bayer_f0 = nullptr;
    const uint16_t* bayer_f1 = nullptr;
    const uint16_t* bayer_f2 = nullptr;
    const uint16_t* bayer_f3 = nullptr;
    int src_w = 0, src_h = 0;
    int rx = 0, ry = 0, rw = 0, rh = 0;
    int rot_cw = 0;
    bool hflip = false, vflip = false;
    int dst_w = 0, dst_h = 0;
    unsigned int filters = 0;
    float white_level = 65535.0f;
    uint16_t* rgb_out = nullptr;
    FlatSampleArgs flat{};
    int flat_x0 = 0, flat_y0 = 0;
    size_t cfa_pitch = 0;  // 0 defaults to src_w
};

void cpu_preview_debayer(const PreviewDebayerArgs& a);
// -----------------------------------------------------------------------------------------------------------------
// Grain-aware debayer (single-shot RGGB scans under a narrowband RGB light)
//
// Edge-directed demosaicing (PPG, AHD, VNG) picks an interpolation direction per pixel from local gradients. On a
// developed colour negative most high-frequency detail is dye-cloud grain, which is independent in the three
// emulsion layers, so those gradients are mostly noise: the hard per-pixel direction switch turns grain into
// maze-like artifacts, and the crosstalk matrix and the large mask-balance gains of the inversion amplify the
// resulting chroma errors. Bilinear avoids the artifacts but blurs the grain and zippers along edges.
//
// This debayer instead:
//   1. Interpolates green from the vertical and horizontal Hamilton-Adams estimates, blended with soft weights
//      1 / (eps + gradient^2). eps = 4096 (64 DN, squared) is large next to grain gradients, so grain barely steers the
//      blend while real edges still do.
//   2. Interpolates red and blue as colour ratios (R + k) / (G + k) and (B + k) / (G + k), k = 16 DN, rather than
//      as colour differences. Transmission is multiplicative, so a ratio error stays a constant relative error,
//      which the -log(T) inversion turns into a uniform offset instead of one that grows in the dense areas.
//   3. Falls back to bilinear red and blue where the photosite or its green is within 64 DN of white_level, where
//      a clipped channel makes the ratios meaningless.
//
// Against the 4-shot pixel-shift ground truth (Portra 400, Sony A7RM4; see DESIGN.md, 2.1 Reading the scan): +1.22 dB
// positive PSNR over bilinear and +0.53 dB over LibRaw DCB, with half bilinear's R-G zippering.
//
// Under white light the blue channel is too noisy for the ratios; those scans decode through LibRaw instead.
// -----------------------------------------------------------------------------------------------------------------
// Throws std::invalid_argument when white_level or eps is not finite.
void cpu_grain_aware_debayer(const GrainAwareDebayerArgs& a);
// Throws std::invalid_argument when white_level is outside a 16-bit sample's range (0 to 65535).
void cpu_pixel_shift_merge(const PixelShiftMergeArgs& a);
// Every debayer and merge here and below throws std::invalid_argument when it would write a pixel (a positive dst_w and
// dst_h, or n > 0) from a mosaic without a positive src_w and src_h, or with a mosaic, the positions or rgb_out null.
// The same pixels as cpu_grain_aware_debayer and cpu_pixel_shift_merge, for the n output positions xy (x2, y2 pairs in
// a.dst_w x a.dst_h) only, written in that order to a.rgb_out (n x 3): the tone stage's clip check reads the
// pixels it samples without demosaicing the frame.
void cpu_grain_aware_debayer_sampled(const GrainAwareDebayerArgs& a, const int32_t* xy, long long n);
void cpu_pixel_shift_merge_sampled(const PixelShiftMergeArgs& a, const int32_t* xy, long long n);
// The sensor photosite (row, col) of each output position xy (x2, y2) of a frame decoded from region (rx, ry, rw, rh),
// turned rot_cw and flipped to dst_w x dst_h: the mapping the debayer kernels use, written as pairs to rc.
void map_frame_to_sensor(int rx, int ry, int rw, int rh, int rot_cw, bool hflip, bool vflip, int dst_w, int dst_h,
                         const int32_t* xy, long long n, int32_t* rc);

// The same three on a CUDA device (debayer.cu, USE_CUDA=1 builds; they throw GpuError without one). Every pointer in
// the arguments is device memory: the mosaics, the flat field's tables and rgb_out. The caller puts them there.
// neg_process calls the debayer and the merge for its full-size image. It does not call gpu_preview_debayer, whose
// half-size image it reads as a view (RgbView::from_cfa_half): that one is here for an application that shows the
// half-size image from device memory, beside its CPU twin.
void gpu_preview_debayer(const PreviewDebayerArgs& a);
void gpu_grain_aware_debayer(const GrainAwareDebayerArgs& a);
void gpu_pixel_shift_merge(const PixelShiftMergeArgs& a);
// On the GPU, the pixels of cpu_grain_aware_debayer_sampled and cpu_pixel_shift_merge_sampled for the clip check's
// sample laid out by its blocks (the 2 x 2 at the origin of every step x step
// block inside the crop [cx0, cx1) x [cy0, cy1) of the a.dst_w x a.dst_h frame), in the order of that list of
// positions, the positions computed on the device: a.rgb_out device-visible, sampled_grid_count(...) x 3 (0 for a step
// not above 0; the crop's part below 0 holds no positions).
long long sampled_grid_count(int step, int cx0, int cy0, int cx1, int cy1);
void gpu_grain_aware_debayer_grid(const GrainAwareDebayerArgs& a, int step, int cx0, int cy0, int cx1, int cy1);
void gpu_pixel_shift_merge_grid(const PixelShiftMergeArgs& a, int step, int cx0, int cy0, int cx1, int cy1);

}  // namespace negicc

#endif  // NEGICC_DEBAYER_H
