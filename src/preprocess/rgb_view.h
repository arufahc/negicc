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

// The zero-copy CFA view (RgbView), its resampling and the raw statistics (negicc.h includes it).

#ifndef NEGICC_RGB_VIEW_H
#define NEGICC_RGB_VIEW_H

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "preprocess/flat_field.h"
#include "preprocess/frame_detector.h"

// ====================================================================================================================
// Image view: the zero-copy CFA view (RgbView), its CPU passes and its CUDA passes
// ====================================================================================================================

// Shared zero-copy CFA downsized view (RgbView), its CPU passes, and the same passes on a CUDA device.
//
// Five-step pipeline architecture:
//   Step 1 (Load & decode): per-channel black subtraction in-place on the CFA mosaic (one Bayer or X-Trans mosaic, or
//     the four mosaics of a Sony pixel shift, all kept in memory).
//   Step 2 (Downsizing): Zero-copy half-size RgbView over the CFA mosaic (r_ptr, g_ptr, g2_ptr, b_ptr, pitch, stride).
//   Step 3 (Crop, rotate, flip & inline ROI search): detect_film_frame operates inline on the Step 2 view;
//     crop_and_orient adjusts pointers, pitch, stride, and sensor flat-field coordinates with zero memory copy.
//   Step 4 (Conversion parameter search): Operates inline on the oriented RgbView (compute_raw_stats, cpu_render,
//     cpu_highlight_clip) with zero large intermediate copies.
//   Step 5 (Full export): The only step that allocates a cropped full-size RGB buffer, fusing grain-aware debayer
//     (or 4x pixel-shift merge), crop/rotate/flip, and flat_divide.

namespace negicc {

// The colour (0 R, 1 G, 2 B, 3 a second green where the pattern marks one) of photosite (r, c) of a Bayer mosaic
// described by LibRaw's idata.filters: two bits per cell, as LibRaw's (and dcraw's) FC(row, col).
inline int bayer_color_at(int r, int c, unsigned int filters) {
    return (filters >> (((((unsigned int)r << 1) & 14u) | ((unsigned int)c & 1u)) << 1)) & 3;
}

// A clockwise turn rot_cw (a multiple of 90 degrees, else std::invalid_argument) brought into [0, 360), a half turn
// written as both flips: the form RgbView::crop_and_orient and the CPU debayers (debayer.cc) work with.
inline void normalize_rot_flips(int& rot_cw, bool& hflip, bool& vflip) {
    if (rot_cw % 90 != 0) {
        throw std::invalid_argument("rotation must be a multiple of 90 degrees");
    }
    rot_cw = ((rot_cw % 360) + 360) % 360;
    if (rot_cw == 180) {
        hflip = !hflip;
        vflip = !vflip;
        rot_cw = 0;
    }
}

// Step 2 & Step 3 zero-copy image view.
// Points directly into a black-subtracted CFA mosaic (Bayer 2x2 or X-Trans 6x6 cells) or an RGB buffer, with
// arbitrary crop, 90-degree rotation, and horizontal/vertical flip represented via (r_ptr, g_ptr, g2_ptr, b_ptr,
// pitch, stride) and a private affine sensor coordinate mapping for inline flat-field division.
struct RgbView {
    int width = 0;
    int height = 0;
    const uint16_t* r_ptr = nullptr;
    const uint16_t* g_ptr = nullptr;
    // The second green of a Bayer 2x2 cell: half-size views average it with g_ptr ((G1 + G2) >> 1), as
    // cpu_preview_debayer and gpu_preview_debayer do. Null for X-Trans and interleaved RGB.
    // film_image_from_cfa (the frame detector's input) still takes G1 only.
    const uint16_t* g2_ptr = nullptr;
    const uint16_t* b_ptr = nullptr;
    ptrdiff_t pitch = 0;   // step in uint16_t elements when x increases by 1
    ptrdiff_t stride = 0;  // step in uint16_t elements when y increases by 1

    uint8_t ch_x0[3] = {0, 0, 0};
    uint8_t ch_y0[3] = {0, 0, 0};
    uint8_t cfa_step = 2;

    FlatSampleArgs flat{};
    std::shared_ptr<const FlatTables> flat_tables;

    bool valid() const { return width > 0 && height > 0 && r_ptr != nullptr && g_ptr != nullptr && b_ptr != nullptr; }

    bool is_contiguous_rgb() const {
        return g2_ptr == nullptr && flat.gain == nullptr && pitch == 3 &&
               r_ptr != nullptr && g_ptr == r_ptr + 1 && b_ptr == r_ptr + 2;
    }

    // Construct a zero-copy strided view over a black-subtracted CFA mosaic (Bayer 2x2 period=2 or X-Trans 6x6
    // period=6). For 4xCFA (SONY_PIXEL_SHIFT_4), pass the first CFA mosaic.
    static RgbView from_cfa_half(const uint16_t* cfa, size_t cfa_pitch, int sensor_w, int sensor_h,
                                 unsigned int filters, const uint8_t xtrans_col36[36] = nullptr,
                                 FlatSampleArgs flat = {},
                                 std::shared_ptr<const FlatTables> flat_pin = nullptr,
                                 int cfa_x0 = 0, int cfa_y0 = 0);

    static RgbView from_cfa_half(const uint16_t* cfa, int sensor_w, int sensor_h,
                                 unsigned int filters, FlatSampleArgs flat = {},
                                 std::shared_ptr<const FlatTables> flat_pin = nullptr) {
        return from_cfa_half(cfa, (size_t)sensor_w, sensor_w, sensor_h, filters, nullptr, flat, std::move(flat_pin));
    }

    // Construct a zero-copy view over an interleaved 16-bit 3-channel RGB or 4-channel (LibRaw image[][4]) buffer.
    // TODO: no half-size form: a subsampling view (pitch = 2 * channels, stride = 2 * row_elems) is not written.
    static RgbView from_interleaved_rgb(const uint16_t* rgb, int w, int h, int channels = 3,
                                        ptrdiff_t row_elems = 0, FlatSampleArgs flat = {},
                                        std::shared_ptr<const FlatTables> flat_pin = nullptr);

    // Step 3: Apply crop (rx, ry, rw, rh in this view's coordinates), clockwise rotation (0, 90, 180, 270),
    // and flips (hflip, vflip) by adjusting pointers, pitch, stride, and sensor affine coordinates (zero copy).
    RgbView crop_and_orient(int rx, int ry, int rw, int rh, int rot_cw, bool hflip, bool vflip) const;

    // Sample pixel (x, y) in [0, width) x [0, height) into px[0..2] (including inline flat_divide if flat is set).
    inline void sample(int x, int y, uint16_t px[3]) const {
        const ptrdiff_t off = (ptrdiff_t)y * stride + (ptrdiff_t)x * pitch;
        px[0] = r_ptr[off];
        px[1] = g2_ptr ? (uint16_t)(((uint32_t)g_ptr[off] + (uint32_t)g2_ptr[off]) >> 1) : g_ptr[off];
        px[2] = b_ptr[off];
        if (flat.gain) {
            const int fx = sensor_x0 + x * sensor_dxx + y * sensor_dyx;
            const int fy = sensor_y0 + x * sensor_dxy + y * sensor_dyy;
            flat_divide(flat, fx, fy, px);
        }
    }

    // Zero-copy conversion to FilmImage for inline detect_film_frame in Step 3. step=1 returns view cell coordinates
    // (width x height); step>=2 returns sensor coordinates (cfa_step*width x cfa_step*height).
    FilmImage to_film_image(float white_level = 65535.0f, int step = 1) const;

    // Materialize into a contiguous width * height * 3 uint16_t buffer (only when explicitly requested).
    void materialize(uint16_t* dst_rgb) const;

    // Whether o is this same view of the same buffers: every pointer and every geometry field equal. The pixels are
    // not read.
    bool same_view(const RgbView& o) const {
        return width == o.width && height == o.height && r_ptr == o.r_ptr && g_ptr == o.g_ptr && g2_ptr == o.g2_ptr &&
               b_ptr == o.b_ptr && pitch == o.pitch && stride == o.stride && ch_x0[0] == o.ch_x0[0] &&
               ch_x0[1] == o.ch_x0[1] && ch_x0[2] == o.ch_x0[2] && ch_y0[0] == o.ch_y0[0] && ch_y0[1] == o.ch_y0[1] &&
               ch_y0[2] == o.ch_y0[2] && cfa_step == o.cfa_step && flat.gain == o.flat.gain &&
               flat.grid_w == o.flat.grid_w && flat.ax_i == o.flat.ax_i && flat.ax_t == o.flat.ax_t &&
               flat.ay_i == o.flat.ay_i && flat.ay_t == o.flat.ay_t && flat_tables == o.flat_tables &&
               sensor_x0 == o.sensor_x0 && sensor_y0 == o.sensor_y0 && sensor_dxx == o.sensor_dxx &&
               sensor_dxy == o.sensor_dxy && sensor_dyx == o.sensor_dyx && sensor_dyy == o.sensor_dyy;
    }

private:
    // Affine mapping from view pixel (x, y) to unoriented half-size sensor pixel (fx, fy) for flat_divide:
    //   fx = sensor_x0 + x * sensor_dxx + y * sensor_dyx
    //   fy = sensor_y0 + x * sensor_dxy + y * sensor_dyy
    int sensor_x0 = 0, sensor_y0 = 0;
    int sensor_dxx = 1, sensor_dxy = 0;
    int sensor_dyx = 0, sensor_dyy = 1;

    bool is_unoriented() const {
        const int d = (cfa_step == 6) ? 3 : 1;
        return sensor_x0 == 0 && sensor_y0 == 0 &&
               sensor_dxx == d && sensor_dxy == 0 && sensor_dyx == 0 && sensor_dyy == d;
    }
};

// The taps of a resample of one axis from n source samples to m (s = n / m): for output d, an area average over the
// source interval [d s, (d + 1) s) where the axis shrinks (s >= 1), else a bilinear pair at the position
// (d + 0.5) s - 0.5 held inside [0, n - 1], so the border repeats the edge sample and no weight is negative.
// The resample of a crop to the network's size takes each axis's taps (compute_raw_stats, compute_frame_stats).
template <typename T>
inline std::vector<std::vector<std::pair<int, T>>> resample_taps(int n, int m, T s) {
    std::vector<std::vector<std::pair<int, T>>> taps((size_t)m);
    for (int d = 0; d < m; ++d) {
        auto& t = taps[(size_t)d];
        if (s >= T(1)) {
            const T a = d * s, b = (d + 1) * s;
            const int i0 = (int)std::floor(a), i1 = std::min(n, (int)std::ceil(b));
            for (int i = i0; i < i1; ++i) {
                const T w = std::min(b, (T)(i + 1)) - std::max(a, (T)i);
                if (w > T(0)) t.emplace_back(i, w);
            }
        } else {
            const T f = std::clamp((d + T(0.5)) * s - T(0.5), T(0), (T)(n - 1));
            const int i0 = (int)std::floor(f), i1 = std::min(i0 + 1, n - 1);
            const T w1 = f - (T)i0;
            t.emplace_back(i0, T(1) - w1);
            if (w1 > T(0)) t.emplace_back(i1, w1);
        }
    }
    return taps;
}

// Summary produced by compute_raw_stats (called by the companion application).
struct RawStatsSummary {
    int dino_w = 0, dino_h = 0;
    int grid_w = 0, grid_h = 0;
    float g_lo = 1.0f;
    float g_hi = 65535.0f;
    double log_avg_rgb[3] = {0.0, 0.0, 0.0};
    uint32_t hist_raw[3][160] = {};
};

// Computes exact 16-bit green percentiles (0.5%, 99.5%), geometric mean RGB, 160-bin EV histogram, and resamples
// the inner crop inline from `view` into `dino_dst` (dino_w x dino_h x 3, optional: may be null if not needed)
// and `grid_dst` (grid_w x grid_h x 3).
void compute_raw_stats(const RgbView& view, float crop_ratio, int max_size, int patch_size,
                       uint16_t* dino_dst, uint16_t* grid_dst, RawStatsSummary& out);

// Resample an RgbView directly into a contiguous dst_w x dst_h x 3 uint16_t buffer (box-average downsampling
// when scale >= 1, bilinear interpolation when upsampling).
void resample_view_rgb16(const RgbView& src, uint16_t* dst, int dst_w, int dst_h);

void extract_and_transform_roi(
    const uint16_t* src, uint16_t* dst,
    int src_w, int src_h,
    int rx, int ry, int rw, int rh,
    int rot_cw, bool hflip, bool vflip,
    int dst_w, int dst_h
);

void resample_linear_rgb16(
    const uint16_t* src, int src_w, int src_h,
    uint16_t* dst, int dst_w, int dst_h
);

// The DINOv3 input size of a w x h image: its longer side scaled to max_size, both sides rounded to whole
// patch_size patches (grid_w x grid_h of them). The defaults are the backbone's image_size and patch_size
// (models/dinov3-small/backbone.json). A side is at most as many patches as an int holds in pixels (INT_MAX /
// patch_size): only a max_size within patch_size / 2 of INT_MAX reaches that; DinoV3Engine refuses such sizes.
struct AspectPreservedShape {
    int target_w = 16, target_h = 16;
    int grid_w = 1, grid_h = 1;
};

inline AspectPreservedShape compute_aspect_preserved_shape(int w, int h, int max_size = 512, int patch_size = 16) {
    const int p = patch_size > 1 ? patch_size : 1;
    const int m = max_size > p ? max_size : p;
    const int mw = w > 1 ? w : 1;
    const int mh = h > 1 ? h : 1;
    const double max_dim = mw > mh ? (double)mw : (double)mh;
    const double scale = (double)m / max_dim;
    int gw = (int)std::nearbyint((double)mw * scale / (double)p);
    int gh = (int)std::nearbyint((double)mh * scale / (double)p);
    if (gw < 1) gw = 1;
    if (gh < 1) gh = 1;
    if (gw > INT_MAX / p) gw = INT_MAX / p;
    if (gh > INT_MAX / p) gh = INT_MAX / p;
    return {gw * p, gh * p, gw, gh};
}

}  // namespace negicc

#endif  // NEGICC_RGB_VIEW_H
