// The debayers and the pixel-shift merge of the full-size image on the CPU (debayer.h), and, in a build without CUDA,
// the stubs of their GPU twins.
#include "preprocess/debayer.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>

#include "preprocess/flat_field.h"
#include "preprocess/gpu_common.h"
#include "preprocess/rgb_view.h"

namespace negicc {

namespace {

inline void map_inverse_geometry_cpu(
    int x_dst, int y_dst, int dst_w, int dst_h,
    int rw, int rh, int rot_cw, bool hflip, bool vflip,
    int& x_rel, int& y_rel)
{
    normalize_rot_flips(rot_cw, hflip, vflip);
    const int x1 = hflip ? (dst_w - 1 - x_dst) : x_dst;
    const int y1 = vflip ? (dst_h - 1 - y_dst) : y_dst;

    if (rot_cw == 0) {
        x_rel = x1;
        y_rel = y1;
    } else if (rot_cw == 90) {
        x_rel = y1;
        y_rel = rh - 1 - x1;
    } else {  // 270
        x_rel = rw - 1 - y1;
        y_rel = x1;
    }
}

inline bool is_rggb_pattern_cpu(unsigned int filters) {
    const int c10 = bayer_color_at(1, 0, filters);
    return (bayer_color_at(0, 0, filters) == 0 &&
            bayer_color_at(0, 1, filters) == 1 &&
            (c10 == 1 || c10 == 3) &&
            bayer_color_at(1, 1, filters) == 2);
}

// Photosite (r, c) of an h x w mosaic, mirrored about the edge photosites outside it.
inline float get_px_refl_cpu(const uint16_t* bayer, int r, int c, int h, int w, size_t pitch) {
    int r_refl = (r < 0) ? -r : (r >= h ? 2 * (h - 1) - r : r);
    int c_refl = (c < 0) ? -c : (c >= w ? 2 * (w - 1) - c : c);
    r_refl = std::max(0, std::min(h - 1, r_refl));
    c_refl = std::max(0, std::min(w - 1, c_refl));
    return (float)bayer[(size_t)r_refl * pitch + c_refl];
}

// Green at photosite (r, c) of an RGGB mosaic: the sample itself on a green site; elsewhere the vertical and the
// horizontal Hamilton-Adams estimates (J. F. Hamilton and J. E. Adams, US patent 5,629,734, 1997: neighbour mean plus
// a quarter of the centre channel's Laplacian, steered by the green gradient plus that Laplacian), blended
// with weights 1 / (eps + gradient^2) instead of picking one. A large eps keeps grain-sized gradients from steering
// the blend; only real edges do.
inline float reconstruct_green_soft_cpu(const uint16_t* m, int r, int c, int h, int w, size_t pitch,
                                        float white, float eps) {
    if ((r + c) & 1) {
        return get_px_refl_cpu(m, r, c, h, w, pitch);
    }
    const float c_center = get_px_refl_cpu(m, r, c, h, w, pitch);
    const float g_up     = get_px_refl_cpu(m, r - 1, c, h, w, pitch);
    const float g_down   = get_px_refl_cpu(m, r + 1, c, h, w, pitch);
    const float g_left   = get_px_refl_cpu(m, r, c - 1, h, w, pitch);
    const float g_right  = get_px_refl_cpu(m, r, c + 1, h, w, pitch);

    const float c_up2    = get_px_refl_cpu(m, r - 2, c, h, w, pitch);
    const float c_down2  = get_px_refl_cpu(m, r + 2, c, h, w, pitch);
    const float c_left2  = get_px_refl_cpu(m, r, c - 2, h, w, pitch);
    const float c_right2 = get_px_refl_cpu(m, r, c + 2, h, w, pitch);

    const float dv = std::abs(g_up - g_down) + std::abs(2.0f * c_center - c_up2 - c_down2);
    const float dh = std::abs(g_left - g_right) + std::abs(2.0f * c_center - c_left2 - c_right2);

    const float g_v = 0.5f * (g_up + g_down) + 0.25f * (2.0f * c_center - c_up2 - c_down2);
    const float g_h = 0.5f * (g_left + g_right) + 0.25f * (2.0f * c_center - c_left2 - c_right2);

    const float wv = 1.0f / (eps + dv * dv);
    const float wh = 1.0f / (eps + dh * dh);
    const float g_est = (wv * g_v + wh * g_h) / (wv + wh);
    return std::max(0.0f, std::min(white, g_est));
}

}  // namespace

#ifndef NEGICC_USE_CUDA
// A build without CUDA: the GPU debayers refuse (debayer.cu has them with USE_CUDA=1).
void gpu_preview_debayer(const PreviewDebayerArgs&) { no_cuda(); }
void gpu_grain_aware_debayer(const GrainAwareDebayerArgs&) { no_cuda(); }
void gpu_pixel_shift_merge(const PixelShiftMergeArgs&) { no_cuda(); }
void gpu_grain_aware_debayer_grid(const GrainAwareDebayerArgs&, int, int, int, int, int) { no_cuda(); }
void gpu_pixel_shift_merge_grid(const PixelShiftMergeArgs&, int, int, int, int, int) { no_cuda(); }
#endif

// ---- CPU Debayer & Pixel-Shift Kernels ---------------------------------------------------------------------

// What every debayer and pixel-shift entry reads before its first pixel: when it writes any (work), the mosaics it
// reads and the output it writes are given and the mosaic has a size.
static void check_mosaic_args(const char* fn, bool work, int src_w, int src_h, const void* out,
                              std::initializer_list<const void*> in) {
    if (!work) return;
    bool ok = src_w > 0 && src_h > 0 && out != nullptr;
    for (const void* m : in) ok = ok && m != nullptr;
    if (!ok) throw std::invalid_argument(std::string(fn) + ": the mosaic must have a size, and it and the output be given");
}

// The grain-aware debayer's white level and eps are finite: an infinite eps makes both weights 0 and every green
// estimate NaN, a NaN white level makes every clamp NaN. (eps at or below 0 still means the default, 4096.)
static void check_grain_levels(const char* fn, const GrainAwareDebayerArgs& a) {
    if (!std::isfinite(a.white_level) || !std::isfinite(a.eps))
        throw std::invalid_argument(std::string(fn) + ": white_level and eps must be finite");
}

void cpu_preview_debayer(const PreviewDebayerArgs& a) {
    if (a.rot_cw % 90 != 0) {
        throw std::invalid_argument("cpu_preview_debayer: rot_cw must be a multiple of 90");
    }
    check_mosaic_args("cpu_preview_debayer", a.dst_w > 0 && a.dst_h > 0, a.src_w, a.src_h, a.rgb_out, {a.cfa_bayer});
    const int half_rw = a.rw / 2;
    const int half_rh = a.rh / 2;
    const size_t pitch = a.cfa_pitch > 0 ? a.cfa_pitch : (size_t)a.src_w;

    #pragma omp parallel for schedule(static)
    for (int y2 = 0; y2 < a.dst_h; ++y2) {
        for (int x2 = 0; x2 < a.dst_w; ++x2) {
            int x_rel = 0, y_rel = 0;
            map_inverse_geometry_cpu(x2, y2, a.dst_w, a.dst_h, half_rw, half_rh, a.rot_cw, a.hflip, a.vflip,
                                     x_rel, y_rel);

            const int r = a.ry + y_rel * 2;
            const int c = a.rx + x_rel * 2;

            const uint16_t s00 = (uint16_t)get_px_refl_cpu(a.cfa_bayer, r, c, a.src_h, a.src_w, pitch);
            const uint16_t s01 = (uint16_t)get_px_refl_cpu(a.cfa_bayer, r, c + 1, a.src_h, a.src_w, pitch);
            const uint16_t s10 = (uint16_t)get_px_refl_cpu(a.cfa_bayer, r + 1, c, a.src_h, a.src_w, pitch);
            const uint16_t s11 = (uint16_t)get_px_refl_cpu(a.cfa_bayer, r + 1, c + 1, a.src_h, a.src_w, pitch);

            const int col00 = bayer_color_at(r, c, a.filters);
            const int col01 = bayer_color_at(r, c + 1, a.filters);
            const int col10 = bayer_color_at(r + 1, c, a.filters);
            const int col11 = bayer_color_at(r + 1, c + 1, a.filters);

            uint16_t R = 0, B = 0;
            uint32_t G_sum = 0;
            const uint16_t samples[4] = {s00, s01, s10, s11};
            const int cols[4] = {col00, col01, col10, col11};
            for (int k = 0; k < 4; ++k) {
                if (cols[k] & 1) G_sum += samples[k];
                else if (cols[k] == 0) R = samples[k];
                else B = samples[k];
            }
            const uint16_t G = (uint16_t)(G_sum >> 1);

            uint16_t px[3] = {R, G, B};
            if (a.flat.gain) flat_divide(a.flat, a.flat_x0 + x_rel, a.flat_y0 + y_rel, px);

            const long long dst_idx = ((long long)y2 * a.dst_w + x2) * 3;
            a.rgb_out[dst_idx + 0] = px[0];
            a.rgb_out[dst_idx + 1] = px[1];
            a.rgb_out[dst_idx + 2] = px[2];
        }
    }
}

// One output pixel (x2, y2) of the grain-aware debayer: its photosite after the inverse crop, rotation and flips, the
// soft green and the ratio-interpolated red and blue from the 7 x 7 CFA neighbourhood (reflected at the sensor's
// edges), rounded and clamped to 16 bits, then the flat field at that pixel. cpu_grain_aware_debayer and
// cpu_grain_aware_debayer_sampled both compute their pixels with it.
static inline void grain_aware_pixel_cpu(const GrainAwareDebayerArgs& a, float k, float eps, size_t pitch, int x2,
                                         int y2, uint16_t px_out[3]) {
    int x_rel = 0, y_rel = 0;
    map_inverse_geometry_cpu(x2, y2, a.dst_w, a.dst_h, a.rw, a.rh, a.rot_cw, a.hflip, a.vflip, x_rel, y_rel);

    const int c = a.rx + x_rel;
    const int r = a.ry + y_rel;

    const float G = reconstruct_green_soft_cpu(a.cfa_bayer, r, c, a.src_h, a.src_w, pitch, a.white_level, eps);

    const bool r_even = ((r & 1) == 0);
    const bool c_even = ((c & 1) == 0);

    float R = 0.0f;
    float B = 0.0f;

    const float c_center = get_px_refl_cpu(a.cfa_bayer, r, c, a.src_h, a.src_w, pitch);
    const bool near_clip = (c_center >= (a.white_level - 64.0f)) || (G >= (a.white_level - 64.0f));

    if (near_clip) {
        if (r_even && c_even) {
            R = c_center;
            const float b00 = get_px_refl_cpu(a.cfa_bayer, r - 1, c - 1, a.src_h, a.src_w, pitch);
            const float b01 = get_px_refl_cpu(a.cfa_bayer, r - 1, c + 1, a.src_h, a.src_w, pitch);
            const float b10 = get_px_refl_cpu(a.cfa_bayer, r + 1, c - 1, a.src_h, a.src_w, pitch);
            const float b11 = get_px_refl_cpu(a.cfa_bayer, r + 1, c + 1, a.src_h, a.src_w, pitch);
            B = 0.25f * (b00 + b01 + b10 + b11);
        } else if (!r_even && !c_even) {
            B = c_center;
            const float r00 = get_px_refl_cpu(a.cfa_bayer, r - 1, c - 1, a.src_h, a.src_w, pitch);
            const float r01 = get_px_refl_cpu(a.cfa_bayer, r - 1, c + 1, a.src_h, a.src_w, pitch);
            const float r10 = get_px_refl_cpu(a.cfa_bayer, r + 1, c - 1, a.src_h, a.src_w, pitch);
            const float r11 = get_px_refl_cpu(a.cfa_bayer, r + 1, c + 1, a.src_h, a.src_w, pitch);
            R = 0.25f * (r00 + r01 + r10 + r11);
        } else if (r_even && !c_even) {
            R = 0.5f * (get_px_refl_cpu(a.cfa_bayer, r, c - 1, a.src_h, a.src_w, pitch) +
                        get_px_refl_cpu(a.cfa_bayer, r, c + 1, a.src_h, a.src_w, pitch));
            B = 0.5f * (get_px_refl_cpu(a.cfa_bayer, r - 1, c, a.src_h, a.src_w, pitch) +
                        get_px_refl_cpu(a.cfa_bayer, r + 1, c, a.src_h, a.src_w, pitch));
        } else {
            R = 0.5f * (get_px_refl_cpu(a.cfa_bayer, r - 1, c, a.src_h, a.src_w, pitch) +
                        get_px_refl_cpu(a.cfa_bayer, r + 1, c, a.src_h, a.src_w, pitch));
            B = 0.5f * (get_px_refl_cpu(a.cfa_bayer, r, c - 1, a.src_h, a.src_w, pitch) +
                        get_px_refl_cpu(a.cfa_bayer, r, c + 1, a.src_h, a.src_w, pitch));
        }
    } else {
        if (r_even && c_even) {
            R = c_center;
        } else if (r_even && !c_even) {
            const float g_l = reconstruct_green_soft_cpu(a.cfa_bayer, r, c - 1, a.src_h, a.src_w, pitch,
                                                         a.white_level, eps);
            const float g_r = reconstruct_green_soft_cpu(a.cfa_bayer, r, c + 1, a.src_h, a.src_w, pitch,
                                                         a.white_level, eps);
            const float rl = (get_px_refl_cpu(a.cfa_bayer, r, c - 1, a.src_h, a.src_w, pitch) + k) / (g_l + k);
            const float rr = (get_px_refl_cpu(a.cfa_bayer, r, c + 1, a.src_h, a.src_w, pitch) + k) / (g_r + k);
            R = (G + k) * (0.5f * (rl + rr)) - k;
        } else if (!r_even && c_even) {
            const float g_u = reconstruct_green_soft_cpu(a.cfa_bayer, r - 1, c, a.src_h, a.src_w, pitch,
                                                         a.white_level, eps);
            const float g_d = reconstruct_green_soft_cpu(a.cfa_bayer, r + 1, c, a.src_h, a.src_w, pitch,
                                                         a.white_level, eps);
            const float ru = (get_px_refl_cpu(a.cfa_bayer, r - 1, c, a.src_h, a.src_w, pitch) + k) / (g_u + k);
            const float rd = (get_px_refl_cpu(a.cfa_bayer, r + 1, c, a.src_h, a.src_w, pitch) + k) / (g_d + k);
            R = (G + k) * (0.5f * (ru + rd)) - k;
        } else {
            const float g00 = reconstruct_green_soft_cpu(a.cfa_bayer, r - 1, c - 1, a.src_h, a.src_w, pitch,
                                                         a.white_level, eps);
            const float g01 = reconstruct_green_soft_cpu(a.cfa_bayer, r - 1, c + 1, a.src_h, a.src_w, pitch,
                                                         a.white_level, eps);
            const float g10 = reconstruct_green_soft_cpu(a.cfa_bayer, r + 1, c - 1, a.src_h, a.src_w, pitch,
                                                         a.white_level, eps);
            const float g11 = reconstruct_green_soft_cpu(a.cfa_bayer, r + 1, c + 1, a.src_h, a.src_w, pitch,
                                                         a.white_level, eps);
            const float r00 = (get_px_refl_cpu(a.cfa_bayer, r - 1, c - 1, a.src_h, a.src_w, pitch) + k) /
                              (g00 + k);
            const float r01 = (get_px_refl_cpu(a.cfa_bayer, r - 1, c + 1, a.src_h, a.src_w, pitch) + k) /
                              (g01 + k);
            const float r10 = (get_px_refl_cpu(a.cfa_bayer, r + 1, c - 1, a.src_h, a.src_w, pitch) + k) /
                              (g10 + k);
            const float r11 = (get_px_refl_cpu(a.cfa_bayer, r + 1, c + 1, a.src_h, a.src_w, pitch) + k) /
                              (g11 + k);
            R = (G + k) * (0.25f * (r00 + r01 + r10 + r11)) - k;
        }

        if (!r_even && !c_even) {
            B = c_center;
        } else if (!r_even && c_even) {
            const float g_l = reconstruct_green_soft_cpu(a.cfa_bayer, r, c - 1, a.src_h, a.src_w, pitch,
                                                         a.white_level, eps);
            const float g_r = reconstruct_green_soft_cpu(a.cfa_bayer, r, c + 1, a.src_h, a.src_w, pitch,
                                                         a.white_level, eps);
            const float bl = (get_px_refl_cpu(a.cfa_bayer, r, c - 1, a.src_h, a.src_w, pitch) + k) / (g_l + k);
            const float br = (get_px_refl_cpu(a.cfa_bayer, r, c + 1, a.src_h, a.src_w, pitch) + k) / (g_r + k);
            B = (G + k) * (0.5f * (bl + br)) - k;
        } else if (r_even && !c_even) {
            const float g_u = reconstruct_green_soft_cpu(a.cfa_bayer, r - 1, c, a.src_h, a.src_w, pitch,
                                                         a.white_level, eps);
            const float g_d = reconstruct_green_soft_cpu(a.cfa_bayer, r + 1, c, a.src_h, a.src_w, pitch,
                                                         a.white_level, eps);
            const float bu = (get_px_refl_cpu(a.cfa_bayer, r - 1, c, a.src_h, a.src_w, pitch) + k) / (g_u + k);
            const float bd = (get_px_refl_cpu(a.cfa_bayer, r + 1, c, a.src_h, a.src_w, pitch) + k) / (g_d + k);
            B = (G + k) * (0.5f * (bu + bd)) - k;
        } else {
            const float g00 = reconstruct_green_soft_cpu(a.cfa_bayer, r - 1, c - 1, a.src_h, a.src_w, pitch,
                                                         a.white_level, eps);
            const float g01 = reconstruct_green_soft_cpu(a.cfa_bayer, r - 1, c + 1, a.src_h, a.src_w, pitch,
                                                         a.white_level, eps);
            const float g10 = reconstruct_green_soft_cpu(a.cfa_bayer, r + 1, c - 1, a.src_h, a.src_w, pitch,
                                                         a.white_level, eps);
            const float g11 = reconstruct_green_soft_cpu(a.cfa_bayer, r + 1, c + 1, a.src_h, a.src_w, pitch,
                                                         a.white_level, eps);
            const float b00 = (get_px_refl_cpu(a.cfa_bayer, r - 1, c - 1, a.src_h, a.src_w, pitch) + k) /
                              (g00 + k);
            const float b01 = (get_px_refl_cpu(a.cfa_bayer, r - 1, c + 1, a.src_h, a.src_w, pitch) + k) /
                              (g01 + k);
            const float b10 = (get_px_refl_cpu(a.cfa_bayer, r + 1, c - 1, a.src_h, a.src_w, pitch) + k) /
                              (g10 + k);
            const float b11 = (get_px_refl_cpu(a.cfa_bayer, r + 1, c + 1, a.src_h, a.src_w, pitch) + k) /
                              (g11 + k);
            B = (G + k) * (0.25f * (b00 + b01 + b10 + b11)) - k;
        }
    }

    uint16_t px[3] = {(uint16_t)std::round(std::max(0.0f, std::min(65535.0f, R))),
                      (uint16_t)std::round(std::max(0.0f, std::min(65535.0f, G))),
                      (uint16_t)std::round(std::max(0.0f, std::min(65535.0f, B)))};
    if (a.flat.gain) flat_divide(a.flat, a.flat_x0 + x_rel, a.flat_y0 + y_rel, px);
    px_out[0] = px[0];
    px_out[1] = px[1];
    px_out[2] = px[2];
}

void cpu_grain_aware_debayer(const GrainAwareDebayerArgs& a) {
    if (a.rot_cw % 90 != 0) {
        throw std::invalid_argument("cpu_grain_aware_debayer: rot_cw must be a multiple of 90");
    }
    if (!is_rggb_pattern_cpu(a.filters)) {
        throw std::invalid_argument("cpu_grain_aware_debayer: currently only supports RGGB Bayer pattern");
    }
    check_grain_levels("cpu_grain_aware_debayer", a);
    check_mosaic_args("cpu_grain_aware_debayer", a.dst_w > 0 && a.dst_h > 0, a.src_w, a.src_h, a.rgb_out,
                      {a.cfa_bayer});
    const float k = 16.0f;
    const float eps = (a.eps > 0.0f) ? a.eps : 4096.0f;
    const size_t pitch = a.cfa_pitch > 0 ? a.cfa_pitch : (size_t)a.src_w;

    #pragma omp parallel for schedule(static)
    for (int y2 = 0; y2 < a.dst_h; ++y2) {
        for (int x2 = 0; x2 < a.dst_w; ++x2) {
            uint16_t px[3];
            grain_aware_pixel_cpu(a, k, eps, pitch, x2, y2, px);
            const long long dst_idx = ((long long)y2 * a.dst_w + x2) * 3;
            a.rgb_out[dst_idx + 0] = px[0];
            a.rgb_out[dst_idx + 1] = px[1];
            a.rgb_out[dst_idx + 2] = px[2];
        }
    }
}

void cpu_grain_aware_debayer_sampled(const GrainAwareDebayerArgs& a, const int32_t* xy, long long n) {
    if (a.rot_cw % 90 != 0) {
        throw std::invalid_argument("cpu_grain_aware_debayer_sampled: rot_cw must be a multiple of 90");
    }
    if (!is_rggb_pattern_cpu(a.filters)) {
        throw std::invalid_argument("cpu_grain_aware_debayer_sampled: currently only supports RGGB Bayer pattern");
    }
    check_grain_levels("cpu_grain_aware_debayer_sampled", a);
    check_mosaic_args("cpu_grain_aware_debayer_sampled", n > 0, a.src_w, a.src_h, a.rgb_out, {a.cfa_bayer, xy});
    const float k = 16.0f;
    const float eps = (a.eps > 0.0f) ? a.eps : 4096.0f;
    const size_t pitch = a.cfa_pitch > 0 ? a.cfa_pitch : (size_t)a.src_w;
    #pragma omp parallel for schedule(static)
    for (long long i = 0; i < n; ++i)
        grain_aware_pixel_cpu(a, k, eps, pitch, xy[2 * i], xy[2 * i + 1], a.rgb_out + i * 3);
}

// One output pixel (x2, y2) of the pixel-shift merge: the four frames' samples at its photosite and the three
// beside it, clipped to the white level, then the flat field at that pixel. cpu_pixel_shift_merge and
// cpu_pixel_shift_merge_sampled both compute their pixels with it.
static inline void pixel_shift_pixel_cpu(const PixelShiftMergeArgs& a, size_t pitch, int x2, int y2,
                                         uint16_t px_out[3]) {
    int x_rel = 0, y_rel = 0;
    map_inverse_geometry_cpu(x2, y2, a.dst_w, a.dst_h, a.rw, a.rh, a.rot_cw, a.hflip, a.vflip, x_rel, y_rel);

    const int c = a.rx + x_rel;
    const int r = a.ry + y_rel;

    const uint16_t s0 = (uint16_t)get_px_refl_cpu(a.bayer_f0, r,     c,     a.src_h, a.src_w, pitch);
    const uint16_t s1 = (uint16_t)get_px_refl_cpu(a.bayer_f1, r - 1, c,     a.src_h, a.src_w, pitch);
    const uint16_t s2 = (uint16_t)get_px_refl_cpu(a.bayer_f2, r - 1, c + 1, a.src_h, a.src_w, pitch);
    const uint16_t s3 = (uint16_t)get_px_refl_cpu(a.bayer_f3, r,     c + 1, a.src_h, a.src_w, pitch);

    const uint16_t samples[4] = {s0, s1, s2, s3};
    const int coords[4][2] = {{r, c}, {r - 1, c}, {r - 1, c + 1}, {r, c + 1}};

    uint16_t R = 0, B = 0;
    uint32_t G_sum = 0;
    int g_count = 0;
    bool g_clipped = false;
    for (int i = 0; i < 4; ++i) {
        const int col = bayer_color_at(coords[i][0], coords[i][1], a.filters);
        if (col & 1) {
            G_sum += samples[i];
            g_count++;
            if (samples[i] >= (uint16_t)a.white_level) g_clipped = true;
        } else if (col == 0) {
            R = samples[i];
        } else {
            B = samples[i];
        }
    }

    uint16_t G = (g_count > 0) ? (uint16_t)(G_sum / g_count) : 0;
    if (g_clipped || G >= (uint16_t)a.white_level) G = (uint16_t)a.white_level;
    if (R >= (uint16_t)a.white_level) R = (uint16_t)a.white_level;
    if (B >= (uint16_t)a.white_level) B = (uint16_t)a.white_level;

    uint16_t px[3] = {R, G, B};
    if (a.flat.gain) flat_divide(a.flat, a.flat_x0 + x_rel, a.flat_y0 + y_rel, px);
    px_out[0] = px[0];
    px_out[1] = px[1];
    px_out[2] = px[2];
}

void cpu_pixel_shift_merge(const PixelShiftMergeArgs& a) {
    if (a.rot_cw % 90 != 0) {
        throw std::invalid_argument("cpu_pixel_shift_merge: rot_cw must be a multiple of 90");
    }
    if (!(a.white_level >= 0.0f && a.white_level <= std::numeric_limits<uint16_t>::max())) {
        throw std::invalid_argument("cpu_pixel_shift_merge: white_level must be within a 16-bit sample's range");
    }
    check_mosaic_args("cpu_pixel_shift_merge", a.dst_w > 0 && a.dst_h > 0, a.src_w, a.src_h, a.rgb_out,
                      {a.bayer_f0, a.bayer_f1, a.bayer_f2, a.bayer_f3});
    const size_t pitch = a.cfa_pitch > 0 ? a.cfa_pitch : (size_t)a.src_w;
    #pragma omp parallel for schedule(static)
    for (int y2 = 0; y2 < a.dst_h; ++y2) {
        for (int x2 = 0; x2 < a.dst_w; ++x2) {
            uint16_t px[3];
            pixel_shift_pixel_cpu(a, pitch, x2, y2, px);
            const long long dst_idx = ((long long)y2 * a.dst_w + x2) * 3;
            a.rgb_out[dst_idx + 0] = px[0];
            a.rgb_out[dst_idx + 1] = px[1];
            a.rgb_out[dst_idx + 2] = px[2];
        }
    }
}

long long sampled_grid_count(int step, int cx0, int cy0, int cx1, int cy1) {
    if (step <= 0) return 0;  // no grid
    auto below = [step](int t) {  // sampled in [0, t): none below 0
        return t <= 0 ? 0LL : 2LL * (t / step) + (t % step < 2 ? t % step : 2);
    };
    const long long cols = below(cx1) - below(cx0), rows = below(cy1) - below(cy0);
    return cols > 0 && rows > 0 ? cols * rows : 0;
}

void map_frame_to_sensor(int rx, int ry, int rw, int rh, int rot_cw, bool hflip, bool vflip, int dst_w, int dst_h,
                         const int32_t* xy, long long n, int32_t* rc) {
    for (long long i = 0; i < n; ++i) {
        int x_rel = 0, y_rel = 0;
        map_inverse_geometry_cpu(xy[2 * i], xy[2 * i + 1], dst_w, dst_h, rw, rh, rot_cw, hflip, vflip, x_rel, y_rel);
        rc[2 * i] = ry + y_rel;
        rc[2 * i + 1] = rx + x_rel;
    }
}

void cpu_pixel_shift_merge_sampled(const PixelShiftMergeArgs& a, const int32_t* xy, long long n) {
    if (a.rot_cw % 90 != 0) {
        throw std::invalid_argument("cpu_pixel_shift_merge_sampled: rot_cw must be a multiple of 90");
    }
    if (!(a.white_level >= 0.0f && a.white_level <= std::numeric_limits<uint16_t>::max())) {
        throw std::invalid_argument(
            "cpu_pixel_shift_merge_sampled: white_level must be within a 16-bit sample's range");
    }
    check_mosaic_args("cpu_pixel_shift_merge_sampled", n > 0, a.src_w, a.src_h, a.rgb_out,
                      {a.bayer_f0, a.bayer_f1, a.bayer_f2, a.bayer_f3, xy});
    const size_t pitch = a.cfa_pitch > 0 ? a.cfa_pitch : (size_t)a.src_w;
    #pragma omp parallel for schedule(static)
    for (long long i = 0; i < n; ++i) pixel_shift_pixel_cpu(a, pitch, xy[2 * i], xy[2 * i + 1], a.rgb_out + i * 3);
}

}  // namespace negicc
