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

// The per-pixel colour pipeline, compiled by the host compiler and by nvcc (negicc.h includes it).

#ifndef NEGICC_COLOR_CHAIN_H
#define NEGICC_COLOR_CHAIN_H

#include <stdint.h>

#include <cmath>

// ====================================================================================================================
// Colour pipeline: the per-pixel stages every conversion runs, on the CPU and in CUDA
// ====================================================================================================================

// Shared per-pixel colour pipeline.
//
// Every conversion in negicc and the companion application (preview render, full export, intent loss, Lab
// statistics) runs the stages below. They are written once, as inline functions compiled both by the host compiler (CPU
// backend, OpenMP) and by nvcc (CUDA backend), so the two backends cannot drift apart.
//
// Stage order for one pixel (camera-linear RGB, 16-bit, from the demosaiced negative), with the function that
// returns each intermediate value:
//   load (u16 -> [0,1]) -> input matrix (diag(E, E*g, E*b) x film base scale x crosstalk) -> soft knee
//      convert_pixel_corrected: the corrected RGB in [0, 1]
//   -> film profile: input TRCs -> matrix + offset, clamp -> tetrahedral cLUT -> output TRCs -> PCS scale
//      convert_pixel_pcs: ICC PCS XYZ (D50)
//   -> linear sRGB (the inverse of the embedded profile's colorants), clamped at 0 only
//      convert_pixel_linear: the pre-shoulder value (the clip statistics and the x_hi histogram read it)
//   -> highlight shoulder (identity when cfg.shoulder_x_hi <= kShoulderOff) -> clamp to [0, 1]
//      convert_pixel_display: the display value (render and Lab read it)
//   -> tone curve (apply_tone; only with cfg.tone on an sRGB export: the tone stage)
//   -> encode (sRGB curve or linear), clamp
//      convert_pixel: the output code value in [0, 1]
//
// A backend that adds a stage writes it here as a NEGICC_HD function and calls it from these convert_pixel_* functions;
// per-pixel kernels (CPU loops: render_cpu.cc; CUDA kernels: render_gpu.cu and the companion application) only call
// them.

#if defined(__CUDACC__)
#define NEGICC_HD __host__ __device__ __forceinline__
#include <math.h>
#else
#define NEGICC_HD inline
#endif

namespace negicc {

struct Rgb {
    float r, g, b;
};

// Output encodings: the two the shared pixel pipeline encodes directly (sRGB and linear sRGB), plus the host-side
// encodings (Little-CMS custom ICC, raw pre-profile RGB, density codes, and wide-gamut LargeRGB/ClayRGB).
enum OutputEncoding : int {
    ENCODE_SRGB = 0,         // IEC 61966-2-1 transfer curve, with the highlight shoulder
    ENCODE_SRGB_LINEAR = 1,  // linear-light sRGB primaries ("srgb-g10")
    ENCODE_CUSTOM = 2,       // PCS XYZ through Little-CMS into an output ICC profile
    ENCODE_NONE = 3,         // corrected camera RGB, no film profile applied
    ENCODE_DENSITY = 4,      // density above the film base as code values (density.cc)
    ENCODE_LARGE = 5,        // -P large: sRGB render decisions in LargeRGB (ROMM RGB)
    ENCODE_CLAY = 6          // -P clay: sRGB render decisions in ClayRGB
};

// Parsed ICC AToB0 pipeline. Pointers refer to host or device memory depending on the backend that runs the
// stages; the layout is identical. A null pointer / zero size skips that element.
struct ProfileData {
    int has_profile = 0;
    const float* in_trc[3] = {nullptr, nullptr, nullptr};
    int in_trc_size[3] = {0, 0, 0};
    const float* out_trc[3] = {nullptr, nullptr, nullptr};
    int out_trc_size[3] = {0, 0, 0};
    int has_matrix = 0;
    float matrix[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    float offset[3] = {0, 0, 0};
    const float* clut = nullptr;       // [dim_r][dim_g][dim_b][3]
    int clut_dim[3] = {0, 0, 0};
};

// Everything a conversion needs apart from the per-candidate 3x3 input matrix.
// The tone stage's curve on display linear sRGB luminance (the tone stage part below): lut holds Y' = f(Y) at
// Y = (i / n)^2, i = 0..n (n + 1 entries, linear interpolation in sqrt(Y)); above 1 Y' / Y stays at its value at 1.
// lut null or n < 1: no tone stage. The table lives in the memory of the code that runs the kernel (host memory on the
// CPU; device code needs a device copy, uploaded once per frame). A zero-initialised ToneTable is "no tone stage".
struct ToneTable {
    const float* lut = nullptr;
    int n = 0;
};

struct PipelineConfig {
    ProfileData profile;
    float knee;              // soft-knee threshold in [0,1]; >= 1 disables the knee
    int encoding;            // OutputEncoding
    // Highlight shoulder (ENCODE_SRGB only). x_hi <= kShoulderOff disables it; otherwise set_shoulder() fills the
    // knee and the derived constants once per config, never per pixel.
    float shoulder_x_hi = 1.0f;
    float shoulder_n = 2.0f;
    float shoulder_x_k = 1.0f;  // linear knee: the curve is the identity at and below it
    float shoulder_t_k = 0.0f;  // log2(x_k)
    float shoulder_t_hi = 0.0f; // log2(x_hi)
    float shoulder_s_k = 1.0f;  // encoded sRGB value at the knee
    float shoulder_c = 1.0f;    // encoded sRGB ceiling C reached at x_hi (set_shoulder(), from kShoulderCeiling)
    float shoulder_y_c = 1.0f;  // linear value of the ceiling
    // The tone stage (sRGB export only; null everywhere else: the search, the statistics and the shoulder measurement
    // never set it).
    ToneTable tone;
};

constexpr float kShoulderOff = 1.0001f;       // x_hi at or below this is "off"
constexpr float kShoulderCeiling = 0.988f;    // encoded sRGB ceiling C (about code 252) once x_hi is past the ramp
// The ceiling is ramped in over x_hi in (1, 1 + kShoulderRamp]: C goes linearly from 1 (code 255, the unshouldered
// white) to kShoulderCeiling. Without it the step from off (white at 255) to the smallest x_hi (white at about 252)
// would make neighbouring frames of a roll, one just above and one just below the boundary, differ by 3 codes.
constexpr float kShoulderRamp = 0.10f;
// The shoulder's exponent n: 2, a quadratic roll-off. A steeper shoulder (n = 8, which holds the identity longer
// and bends later) is still being evaluated against it. n is one constant for every frame, never a per-frame
// parameter.
constexpr float kShoulderExponent = 2.0f;
// Auto's highlight roll-off (shoulder_x_hi_anchored) maps the frame's own 99.5% point to sRGB kShoulderAnchorCode, so
// the frame's highlights, not the chart white, set where it starts: x_hi up to kShoulderXHiLimit (the largest x_hi
// set_shoulder accepts). 242 is the code above which the highlight pullback's gate counts a highlight as blown.
constexpr float kShoulderXHiLimit = 2.5f;
constexpr float kShoulderAnchorCode = 242.0f;

// ICC PCS encoding scale applied after the output TRCs: 1 + 32767/32768, the PCS XYZ value of code FFFFh, the largest
// u1Fixed15Number (ICC.1:2022 4.8 Table 6 and 6.3.4.2 Table 11), so a curve's [0, 1] output becomes PCS XYZ. A lut16's
// table holds PCS XYZ as its code over this (print_icc.cc). Exact in single precision.
constexpr float kPcsScale = 1.0f + 32767.0f / 32768.0f;

NEGICC_HD float clamp01(float v) {
    return fminf(1.0f, fmaxf(0.0f, v));
}

// ---- Stage: load -----------------------------------------------------------------------------------------
NEGICC_HD Rgb load_u16(const uint16_t* px) {
    return { px[0] / 65535.0f, px[1] / 65535.0f, px[2] / 65535.0f };
}

// ---- Stage: input matrix -----------------------------------------------------------------------------------
NEGICC_HD Rgb apply_matrix(const float* m, Rgb v) {
    return { v.r * m[0] + v.g * m[1] + v.b * m[2],
             v.r * m[3] + v.g * m[4] + v.b * m[5],
             v.r * m[6] + v.g * m[7] + v.b * m[8] };
}

// The input matrix of one candidate (E, g, b): the merged matrix (crosstalk x film base scale) with its rows
// scaled by E, E*g and E*b.
NEGICC_HD void candidate_matrix(const float* merged, float e, float g, float b, float* out) {
    const float sr = e;
    const float sg = e * g;
    const float sb = e * b;
    for (int i = 0; i < 3; ++i) {
        out[i] = merged[i] * sr;
        out[3 + i] = merged[3 + i] * sg;
        out[6 + i] = merged[6 + i] * sb;
    }
}

// ---- Stage: soft knee --------------------------------------------------------------------------------------
// The identity up to the knee, then a tanh roll-off towards 1 (capped at 0.9999), so values past the film
// profile's input range compress instead of clipping. Negative values become 0. knee >= 1 only clamps to [0, 1].
NEGICC_HD float knee_compress(float val, float knee) {
    if (val <= 0.0f) return 0.0f;
    if (knee >= 1.0f || val <= knee) return fminf(1.0f, val);
    const float delta = 1.0f - knee;
    return fminf(0.9999f, knee + delta * tanhf((val - knee) / delta));
}

NEGICC_HD Rgb apply_knee(Rgb v, float knee) {
    return { knee_compress(v.r, knee), knee_compress(v.g, knee), knee_compress(v.b, knee) };
}

// ---- Stage: tone curves ------------------------------------------------------------------------------------
// A 1D curve of size samples over [0, 1], linearly interpolated (and extrapolated from the end segments). A curve of
// one sample is that value.
NEGICC_HD float apply_trc(float val, const float* curve, int size) {
    if (size <= 0 || !curve) return val;
    if (size == 1) return curve[0];
    const float scaled = val * (size - 1);
    const float max_kf = (float)(size - 2);
    const float clamped = !(scaled > 0.0f) ? 0.0f : (scaled > max_kf ? max_kf : scaled);
    int k = (int)clamped;
    if (k > size - 2) k = size - 2;
    const float delta = scaled - k;
    return curve[k] * (1.0f - delta) + curve[k + 1] * delta;
}

// ---- Stage: tetrahedral cLUT -------------------------------------------------------------------------------
// Tetrahedral interpolation of a [dim_r][dim_g][dim_b][3] grid at (r, g, b) in [0, 1]: the unit cell is split into
// six tetrahedra by the order of the fractional parts, and the value is the weighted sum of the four corners of
// the one that contains the point. Without a table (null, or a dimension below 1) the value passes through.
NEGICC_HD Rgb interpolate_clut(float r, float g, float b, const float* clut, int dim_r, int dim_g, int dim_b) {
    if (!clut || dim_r <= 0 || dim_g <= 0 || dim_b <= 0) return { r, g, b };
    const float sr = r * (dim_r - 1);
    const float sg = g * (dim_g - 1);
    const float sb = b * (dim_b - 1);
    // The lower corner inside the grid, then the upper one from it, so a coordinate outside [0, 1] reads the edge cell.
    const float max_rf = (float)(dim_r - 1);
    const float max_gf = (float)(dim_g - 1);
    const float max_bf = (float)(dim_b - 1);
    int rf = (int)(!(sr > 0.0f) ? 0.0f : (sr > max_rf ? max_rf : sr));
    int gf = (int)(!(sg > 0.0f) ? 0.0f : (sg > max_gf ? max_gf : sg));
    int bf = (int)(!(sb > 0.0f) ? 0.0f : (sb > max_bf ? max_bf : sb));
    if (rf > dim_r - 1) rf = dim_r - 1;
    if (gf > dim_g - 1) gf = dim_g - 1;
    if (bf > dim_b - 1) bf = dim_b - 1;
    const int rc = (rf + 1 < dim_r - 1) ? rf + 1 : dim_r - 1;
    const int gc = (gf + 1 < dim_g - 1) ? gf + 1 : dim_g - 1;
    const int bc = (bf + 1 < dim_b - 1) ? bf + 1 : dim_b - 1;
    const float dr = sr - rf, dg = sg - gf, db = sb - bf;

    const int s_r = dim_g * dim_b * 3, s_g = dim_b * 3;
    const float* v000 = clut + rf * s_r + gf * s_g + bf * 3;
    const float* v100 = clut + rc * s_r + gf * s_g + bf * 3;
    const float* v010 = clut + rf * s_r + gc * s_g + bf * 3;
    const float* v110 = clut + rc * s_r + gc * s_g + bf * 3;
    const float* v001 = clut + rf * s_r + gf * s_g + bc * 3;
    const float* v101 = clut + rc * s_r + gf * s_g + bc * 3;
    const float* v011 = clut + rf * s_r + gc * s_g + bc * 3;
    const float* v111 = clut + rc * s_r + gc * s_g + bc * 3;

    // Four vertices and weights of the tetrahedron containing (dr, dg, db).
    const float *a, *p, *q;
    float w0, w1, w2, w3;
    if (dr >= dg && dg >= db)     { a = v100; p = v110; q = v111; w0 = 1.0f - dr; w1 = dr - dg; w2 = dg - db; w3 = db; }
    else if (dr >= db && db > dg) { a = v100; p = v101; q = v111; w0 = 1.0f - dr; w1 = dr - db; w2 = db - dg; w3 = dg; }
    else if (db > dr && dr >= dg) { a = v001; p = v101; q = v111; w0 = 1.0f - db; w1 = db - dr; w2 = dr - dg; w3 = dg; }
    else if (dg > dr && dr >= db) { a = v010; p = v110; q = v111; w0 = 1.0f - dg; w1 = dg - dr; w2 = dr - db; w3 = db; }
    else if (dg >= db && db > dr) { a = v010; p = v011; q = v111; w0 = 1.0f - dg; w1 = dg - db; w2 = db - dr; w3 = dr; }
    else                          { a = v001; p = v011; q = v111; w0 = 1.0f - db; w1 = db - dg; w2 = dg - dr; w3 = dr; }
    return { v000[0] * w0 + a[0] * w1 + p[0] * w2 + q[0] * w3,
             v000[1] * w0 + a[1] * w1 + p[1] * w2 + q[1] * w3,
             v000[2] * w0 + a[2] * w1 + p[2] * w2 + q[2] * w3 };
}

// ---- Stage: film profile (ICC AToB0) -----------------------------------------------------------------------
// The lutAtoBType elements in their ICC order (A curves, matrix, cLUT, B curves); the result is PCS XYZ (D50).
// Without a profile the value passes through.
NEGICC_HD Rgb apply_profile(const ProfileData& p, Rgb v) {
    if (!p.has_profile) return v;
    v.r = apply_trc(v.r, p.in_trc[0], p.in_trc_size[0]);
    v.g = apply_trc(v.g, p.in_trc[1], p.in_trc_size[1]);
    v.b = apply_trc(v.b, p.in_trc[2], p.in_trc_size[2]);

    const bool has_clut = p.clut && p.clut_dim[0] > 0 && p.clut_dim[1] > 0 && p.clut_dim[2] > 0;
    if (p.has_matrix) {
        const float* m = p.matrix;
        const float* o = p.offset;
        v = { clamp01(v.r * m[0] + v.g * m[1] + v.b * m[2] + o[0]),
              clamp01(v.r * m[3] + v.g * m[4] + v.b * m[5] + o[1]),
              clamp01(v.r * m[6] + v.g * m[7] + v.b * m[8] + o[2]) };
    } else if (has_clut) {
        v = { clamp01(v.r), clamp01(v.g), clamp01(v.b) };
    }
    if (has_clut) {
        v = interpolate_clut(v.r, v.g, v.b, p.clut, p.clut_dim[0], p.clut_dim[1], p.clut_dim[2]);
    }
    v.r = apply_trc(v.r, p.out_trc[0], p.out_trc_size[0]) * kPcsScale;
    v.g = apply_trc(v.g, p.out_trc[1], p.out_trc_size[1]) * kPcsScale;
    v.b = apply_trc(v.b, p.out_trc[2], p.out_trc_size[2]) * kPcsScale;
    return v;
}

// ---- Stage: PCS (XYZ D50) -> linear sRGB -------------------------------------------------------------------
// The PCS white: the ICC's D50 as an ICC profile stores it, in s15.16, (63190, 65536, 54061) / 65536: the PCS
// illuminant (ICC.1:2022 7.2.16, which gives it to four decimals) as an s15Fixed16Number (4.6). The colorants of
// the profile the sRGB outputs embed sum to exactly this, so it is the white the outputs write at full scale (a print's
// paper is scaled to it). The decimal (0.9642, 1, 0.8249) differs from it in the sixth decimal.
constexpr double kPcsWhite[3] = {63190.0 / 65536.0, 1.0, 54061.0 / 65536.0};
// PCS <-> linear sRGB, a pair. The numbers are the colorants (rXYZ, gXYZ, bXYZ, D50-adapted) of the profile
// neg_process embeds in its sRGB outputs, Elle Stone's sRGB V2 (3rd_party/elle_icc_profiles; the sRGB-TRC and the
// gamma 1.0 profiles carry the same colorants), as the profile stores them, s15Fixed16Numbers (ICC.1:2022 4.6): rXYZ
// (28576, 14581, 912), gXYZ (25239, 46983, 6361) and bXYZ (9375, 3972, 46788), each / 65536. linear_srgb_to_pcs is
// that matrix, the colorants its columns, exact in double; it takes (1, 1, 1) to kPcsWhite exactly.
// pcs_to_linear_srgb_unclamped is its inverse, computed exactly from the same numbers and rounded to nine significant
// digits, in single precision. So the codes written mean, through the embedded profile, the PCS they were computed
// from, and kPcsWhite maps to (1, 1, 1): a colour-managed reader gets the PCS back within quantisation from srgb-g10,
// and from srgb within that and the difference between the profile's 4096-entry TRC table and the analytic sRGB curve
// the codes are encoded with. The inverse replaces Bradford D50 -> D65 followed by the textbook XYZ -> sRGB matrix,
// which differ from it in the fourth decimal. The print CLF keeps the standard sRGB (print_clf.cc
// print_clf_nodes), as it carries no profile.
// pcs_to_linear_srgb_unclamped: unclamped; inline so device code can use it.
NEGICC_HD Rgb pcs_to_linear_srgb_unclamped(Rgb v) {
    return { v.r * 3.13427485f + v.g * -1.61727573f + v.b * -0.490724277f,
             v.r * -0.978795611f + v.g * 1.91616171f + v.b * 0.0334533327f,
             v.r * 0.0719770074f + v.g * -0.228984979f + v.b * 1.40571822f };
}

// linear_srgb_to_pcs: in double, as the built-in looks compute their tables (sp3000_looks.cc): their sRGB codes,
// decoded, to XYZ D50, so that a code comes out of a picture output as the code it was.
NEGICC_HD void linear_srgb_to_pcs(const double lin[3], double xyz[3]) {
    xyz[0] = 28576.0 / 65536 * lin[0] + 25239.0 / 65536 * lin[1] + 9375.0 / 65536 * lin[2];
    xyz[1] = 14581.0 / 65536 * lin[0] + 46983.0 / 65536 * lin[1] + 3972.0 / 65536 * lin[2];
    xyz[2] = 912.0 / 65536 * lin[0] + 6361.0 / 65536 * lin[1] + 46788.0 / 65536 * lin[2];
}

// Linear sRGB clamped to [0, 1].
NEGICC_HD Rgb pcs_to_linear_srgb(Rgb v) {
    const Rgb l = pcs_to_linear_srgb_unclamped(v);
    return { clamp01(l.r), clamp01(l.g), clamp01(l.b) };
}

// Linear sRGB clamped at 0 only, so values above the chart white (the profile's headroom, up to about 1.33 on the
// grey axis) survive for the shoulder.
NEGICC_HD Rgb pcs_to_linear_srgb_pre_shoulder(Rgb v) {
    const Rgb l = pcs_to_linear_srgb_unclamped(v);
    return { fmaxf(0.0f, l.r), fmaxf(0.0f, l.g), fmaxf(0.0f, l.b) };
}

// ---- Stage: output encoding --------------------------------------------------------------------------------
// The sRGB transfer curve of IEC 61966-2-1, one formula in single precision (the renderer, on the host and the device)
// and in double (the tone stage and the shoulder's solve); srgb_decode is its inverse. srgb_pow is powf or pow.
NEGICC_HD float srgb_pow(float x, float y) { return powf(x, y); }
NEGICC_HD double srgb_pow(double x, double y) { return ::pow(x, y); }
template <typename T>
NEGICC_HD T srgb_encode(T l) {
    return (l <= T(0.0031308)) ? (l * T(12.92)) : (srgb_pow(l, T(1) / T(2.4)) * T(1.055) - T(0.055));
}

NEGICC_HD Rgb encode_output(Rgb v, int encoding) {
    if (encoding == ENCODE_SRGB) v = { srgb_encode(v.r), srgb_encode(v.g), srgb_encode(v.b) };
    return { clamp01(v.r), clamp01(v.g), clamp01(v.b) };
}

template <typename T>
NEGICC_HD T srgb_decode(T c) {
    return (c <= T(0.04045)) ? (c * (T(1) / T(12.92))) : srgb_pow((c + T(0.055)) * (T(1) / T(1.055)), T(2.4));
}

// ---- Stage: highlight shoulder -----------------------------------------------------------------------------
// Ratio-preserving (chromaticity-preserving) highlight roll-off on the scalar peak channel M = max(v.r, v.g, v.b):
// the identity up to the knee x_k, then M' = f_shoulder(M) (C1-continuous at x_k in stops t = log2(M), monotone to
// ceiling C reached at x_hi) and v' = v * (M' / M) for M <= x_hi, keeping linear channel ratios and CIE chromaticity
// constant. Above x_hi (extreme speculars beyond the 99.5% shoulder ceiling), scaling by y_c / M would pull the lower
// channels down as M rises ("brighter in, darker out"); instead, v' = a + b * v blends along the constant-hue line
// toward neutral ceiling (y_c, y_c, y_c) so that linear luminance rises monotonically at slope y_c / x_hi until it
// reaches y_c (when Y_pos >= x_hi) while keeping max(v') = y_c, joining C0-continuously at M = x_hi and commuting with
// white-preserving wide-gamut matrices w.m. Only for ENCODE_SRGB; the host solves the knee once in set_shoulder().
NEGICC_HD float apply_shoulder_channel(const PipelineConfig& cfg, float x) {
    if (!(x > cfg.shoulder_x_k)) return x;
    if (x >= cfg.shoulder_x_hi) return cfg.shoulder_y_c;
    const float t = log2f(x);
    if (t >= cfg.shoulder_t_hi) return cfg.shoulder_y_c;
    const float u = 1.0f - (t - cfg.shoulder_t_k) / (cfg.shoulder_t_hi - cfg.shoulder_t_k);
    const float up = (cfg.shoulder_n == 2.0f) ? u * u : powf(u, cfg.shoulder_n);
    return srgb_decode(cfg.shoulder_c - (cfg.shoulder_c - cfg.shoulder_s_k) * up);
}

NEGICC_HD Rgb apply_shoulder(const PipelineConfig& cfg, Rgb v) {
    if (cfg.encoding != ENCODE_SRGB || !(cfg.shoulder_x_hi > kShoulderOff)) return v;
    const float m = fmaxf(v.r, fmaxf(v.g, v.b));
    if (!(m > cfg.shoulder_x_k)) return v;
    if (!(m - m == 0.0f)) {
        return { apply_shoulder_channel(cfg, v.r), apply_shoulder_channel(cfg, v.g),
                 apply_shoulder_channel(cfg, v.b) };
    }
    const float xhi = cfg.shoulder_x_hi;
    const float yc = cfg.shoulder_y_c;
    if (m > xhi) {
        const float yl = 0.212671f * fmaxf(v.r, 0.0f) + 0.715160f * fmaxf(v.g, 0.0f) + 0.072169f * fmaxf(v.b, 0.0f);
        if (yl >= xhi) return { yc, yc, yc };
        const float k = (yc / xhi) / (m - yl);
        const float a = k * yl * (m - xhi);
        const float b = k * (xhi - yl);
        return { a + v.r * b, a + v.g * b, a + v.b * b };
    }
    const float s = ((m == xhi) ? yc : apply_shoulder_channel(cfg, m)) / m;
    return { v.r * s, v.g * s, v.b * s };
}

// ---- Whole pipeline ----------------------------------------------------------------------------------------
// Returns the corrected RGB in [0, 1]: the input matrix and the knee, before the film profile.
NEGICC_HD Rgb convert_pixel_corrected(const PipelineConfig& cfg, const float* matrix, const uint16_t* px) {
    return apply_knee(apply_matrix(matrix, load_u16(px)), cfg.knee);
}

// Returns the film profile's ICC PCS XYZ (D50); the corrected RGB when there is no profile.
NEGICC_HD Rgb convert_pixel_pcs(const PipelineConfig& cfg, const float* matrix, const uint16_t* px) {
    return apply_profile(cfg.profile, convert_pixel_corrected(cfg, matrix, px));
}

// Returns the pre-shoulder linear sRGB D65 value, clamped at 0 only (0 to about 1.33; chart white is 1).
NEGICC_HD Rgb convert_pixel_linear(const PipelineConfig& cfg, const float* matrix, const uint16_t* px) {
    return pcs_to_linear_srgb_pre_shoulder(convert_pixel_pcs(cfg, matrix, px));
}

// Returns linear sRGB D65 in [0, 1] after the shoulder, before output gamma encoding: what is shown and scored.
NEGICC_HD Rgb to_display(const PipelineConfig& cfg, Rgb pre) {
    const Rgb v = apply_shoulder(cfg, pre);
    return { clamp01(v.r), clamp01(v.g), clamp01(v.b) };
}

NEGICC_HD Rgb convert_pixel_display(const PipelineConfig& cfg, const float* matrix, const uint16_t* px) {
    return to_display(cfg, convert_pixel_linear(cfg, matrix, px));
}

// CIELAB's break and slope as CIE 15 gives them exactly: f(t) = t^(1/3) above kLabEpsilon = (6/29)^3, else
// (kLabKappa t + 16) / 116, with kLabKappa = (29/3)^3; L* = kLabKappa Y below the break. The two branches meet there.
constexpr double kLabEpsilon = 216.0 / 24389.0;
constexpr double kLabKappa = 24389.0 / 27.0;

// ---- Stage: tone (sRGB export only) ------------------------------------------------------------------
// The derivative of CIE Lab's f (the cube root above the linear segment). The constants are CIE 1976 L*a*b*'s exact
// ones (CIE 15; ICC.1:2022 Annex A, equations A.7 to A.12): the break (6/29)^3 = 216/24389 and the linear segment's
// slope 841/108 = 24389 / 27 / 116.
NEGICC_HD float tone_lab_fprime(float t) {
    return t > (float)kLabEpsilon ? (1.0f / 3.0f) / cbrtf(t * t) : (float)kLabKappa / 116.0f;
}

// Y' = f(Y) from the table (tt.n >= 1). Y is clamped to [0, 1] for the lookup (a NaN reads as 0), so the index is in
// [0, n - 1].
NEGICC_HD float tone_table_Y(const ToneTable& tt, float Y) {
    const float y = fminf(fmaxf(Y, 0.0f), 1.0f);
    float t = sqrtf(y) * (float)tt.n;
    int i = (int)t;
    if (i > tt.n - 1) i = tt.n - 1;
    t -= (float)i;
    const float yp = tt.lut[i] + t * (tt.lut[i + 1] - tt.lut[i]);
    return Y > 1.0f ? yp * Y : yp;
}

// The tone curve on one display linear sRGB pixel v: its luminance Y moves to Y' on the white point's neutral, and its
// colour difference from that neutral, v - Y (white 1, 1, 1), is added back scaled by f'(Y) / f'(Y') (at most 8),
// holding a* and b* to first order: out = Y' + (v - Y) f'(Y) / f'(Y'). Y is the luminance of the displayed linear sRGB
// against its own white, independent of the PCS conversion: the Y row of OpenCV's cvtColor RGB -> XYZ matrix, the row
// linear_srgb_to_lab and the tone stage's descriptors read. The two-argument overload reads Y, Y' and the scale from at
// and applies them to v, so a wide-gamut output takes the same tone step as the sRGB output where sRGB clamps a
// channel (out = Y'(at) + s(at) (v - Y(at))).
NEGICC_HD Rgb apply_tone(const ToneTable& tt, Rgb at, Rgb v) {
    const float y0 = 0.212671f * at.r + 0.715160f * at.g + 0.072169f * at.b;
    const float y1 = tone_table_Y(tt, y0);
    const float sc = fminf(tone_lab_fprime(fmaxf(y0, 0.0f)) / tone_lab_fprime(fmaxf(y1, 1e-9f)), 8.0f);
    return { y1 + sc * (v.r - y0), y1 + sc * (v.g - y0), y1 + sc * (v.b - y0) };
}
NEGICC_HD Rgb apply_tone(const ToneTable& tt, Rgb v) { return apply_tone(tt, v, v); }

// Returns the encoded output in [0,1] for one camera-linear pixel and one 3x3 input matrix (with cfg.tone on an sRGB
// export, the tone curve between the display value and the encoding; any other encoding ignores it).
NEGICC_HD Rgb convert_pixel(const PipelineConfig& cfg, const float* matrix, const uint16_t* px) {
    Rgb v = convert_pixel_display(cfg, matrix, px);
    if (cfg.encoding == ENCODE_SRGB && cfg.tone.lut && cfg.tone.n > 0) v = apply_tone(cfg.tone, v);
    return encode_output(v, cfg.encoding);
}

// ---- Stage: the wide-gamut output (-P clay, -P large) -------------------------------------------------------
// The matrix from linear sRGB to the target profile's linear RGB and the inverse of that profile's single gamma, both
// read from the embedded sRGB and target V2 profiles (clay_output / large_output in image_writer.cc), so no number
// here is typed. Because both profiles' colorants are D50-adapted and sum to kPcsWhite, m = p^-1 s maps white
// (1, 1, 1) to (1, 1, 1) and carries exact chromatic adaptation between sRGB (D65) and the target space (D65 for
// ClayRGB, D50 for LargeRGB).
struct WideOutput {
    float m[9];        // row-major: target linear RGB = m x linear sRGB
    float inv_gamma;   // 1 / the profile's curv gamma
};

// The wide-gamut output's code in [0, 1] for one camera-linear pixel: the sRGB output's stages, with every decision as
// the sRGB render made it (cfg is that render's: ENCODE_SRGB, its shoulder and its tone table), without premature
// linear-sRGB clamping at 0 or 1 so wide-gamut colours outside [0, 1]^3 survive into the target primaries. In order:
//   1. film profile -> PCS -> linear sRGB, unclamped;
//   2. highlight shoulder (apply_shoulder) on peak linear-sRGB channel M = max(v.r, v.g, v.b): identity when off or
//      M <= x_k; up to x_hi it scales all three channels (including negatives) by M' / M, so chromaticity ratios stay
//      constant; above x_hi it blends all three toward the neutral ceiling, v' = a + b v, with a and b from M and
//      the luminance of the channels clamped at 0, so they are the sRGB output's a and b. Every in-sRGB colour matches
//      -P srgb bit-for-bit across all three output spaces;
//   3. optional tone curve (apply_tone) with cfg's table, its luminance Y, Y' and scale read from the exact value the
//      sRGB output has here (to_display(cfg, max0(u)), which equals clamp01(v) everywhere except when M > x_hi and a
//      channel is negative) and applied to unclamped v: out = Y'(c) + s(c) (v - Y(c));
//   4. linear sRGB -> target linear RGB (w.m = p^-1 s), preserving white (1, 1, 1) and the profile's white point
//      adaptation (D65 for ClayRGB, D50 for LargeRGB);
//   5. the clamp 0..1 in the target space (clamp01; a NaN becomes 0): only colours outside the target gamut reach it;
//   6. the profile's curve, x^(1 / gamma).
// At any pixel with no channel below 0 after step 1 and none above 1 after step 2 (every in-sRGB colour, and all
// non-negative colours when the shoulder is on), c = v and steps 1 to 3 give the sRGB output's values bit for bit.
// Being inside [0, 1]^3 after step 2 does not make it so: above x_hi the blend takes a channel below 0 to a + b v,
// often above 0, where the sRGB output, which clamps that channel at 0 before its shoulder, has a.
NEGICC_HD Rgb convert_pixel_wide(const PipelineConfig& cfg, const WideOutput& w, const float* matrix,
                                 const uint16_t* px) {
    const Rgb u = pcs_to_linear_srgb_unclamped(convert_pixel_pcs(cfg, matrix, px));
    Rgb v = apply_shoulder(cfg, u);
    if (cfg.encoding == ENCODE_SRGB && cfg.tone.lut && cfg.tone.n > 0) {
        const bool above_neg = (cfg.shoulder_x_hi > kShoulderOff) &&
                               (u.r > cfg.shoulder_x_hi || u.g > cfg.shoulder_x_hi || u.b > cfg.shoulder_x_hi) &&
                               (u.r < 0.0f || u.g < 0.0f || u.b < 0.0f);
        const Rgb at = above_neg
            ? to_display(cfg, { fmaxf(0.0f, u.r), fmaxf(0.0f, u.g), fmaxf(0.0f, u.b) })
            : Rgb{ clamp01(v.r), clamp01(v.g), clamp01(v.b) };
        v = apply_tone(cfg.tone, at, v);
    }
    const Rgb p = { clamp01(w.m[0] * v.r + w.m[1] * v.g + w.m[2] * v.b),
                    clamp01(w.m[3] * v.r + w.m[4] * v.g + w.m[5] * v.b),
                    clamp01(w.m[6] * v.r + w.m[7] * v.g + w.m[8] * v.b) };
    return { powf(p.r, w.inv_gamma), powf(p.g, w.inv_gamma), powf(p.b, w.inv_gamma) };
}

// ---- Output quantisation -----------------------------------------------------------------------------------
// v must already be in [0, 1] (convert_pixel's output is).
NEGICC_HD uint8_t quantize_u8(float v) { return (uint8_t)roundf(v * 255.0f); }
NEGICC_HD uint16_t quantize_u16(float v) { return (uint16_t)roundf(v * 65535.0f); }

// ---- Scoring: sRGB -> CIELAB (D65) -------------------------------------------------------------------------
// The matrix and the white (0.950456, 1, 1.088754: the matrix's row sums) are those of OpenCV's cvtColor RGB -> Lab
// (its imgproc colour conversions documentation). The break and slope are CIE 15's exact kLabEpsilon and kLabKappa,
// where OpenCV rounds them to 0.008856, 7.787 (kLabKappa / 116) and 903.3.
struct Lab {
    float L, a, b;
};

NEGICC_HD float lab_f(float t) {
    return (t > (float)kLabEpsilon) ? cbrtf(t) : (((float)kLabKappa * t + 16.0f) / 116.0f);
}

// Direct linear sRGB D65 -> CIELAB D65 (skips 6x powf of srgb_encode + srgb_decode).
// Independent of the PCS conversion above: it reads a picture's linear sRGB and gives L*a*b* relative to sRGB's own
// white (the textbook sRGB -> XYZ D65, divided by D65's X and Z, so (1, 1, 1) is L* 100, a* b* 0). It is the colour of
// what is displayed, the space the intent adapters' training targets were made in by the profile-building tools, and is
// kept as it is: making it the inverse of the PCS conversion would move every trained cell. Its break and slope are
// CIE 15's exact ones where the targets' conversion rounds them (0.008856, 903.3): the two differ only below the break,
// by at most 3.3e-5 in L* and 1.6e-4 in a* or b*, far below the 8-bit step the targets were made from.
NEGICC_HD Lab linear_srgb_to_lab(Rgb lin) {
    const float r = lin.r, g = lin.g, b = lin.b;
    const float X = (0.412453f * r + 0.357580f * g + 0.180423f * b) / 0.950456f;
    const float Y = 0.212671f * r + 0.715160f * g + 0.072169f * b;
    const float Z = (0.019334f * r + 0.119193f * g + 0.950227f * b) / 1.088754f;
    const float fx = lab_f(X), fy = lab_f(Y), fz = lab_f(Z);
    const float L = (Y > (float)kLabEpsilon) ? (116.0f * fy - 16.0f) : ((float)kLabKappa * Y);
    return { L, 500.0f * (fx - fy), 200.0f * (fy - fz) };
}

// Direct linear sRGB D65 -> CIE L* (1 cbrtf, 0 powf).
NEGICC_HD float linear_srgb_to_L(Rgb lin) {
    const float Y = 0.212671f * lin.r + 0.715160f * lin.g + 0.072169f * lin.b;
    return (Y > (float)kLabEpsilon) ? (116.0f * cbrtf(Y) - 16.0f) : ((float)kLabKappa * Y);
}

NEGICC_HD Lab srgb_to_lab(Rgb c) {
    return linear_srgb_to_lab({ srgb_decode(c.r), srgb_decode(c.g), srgb_decode(c.b) });
}

// ---- Scoring: clipping rules (one definition for every consumer) -------------------------------------------
// An encoded channel is white-clipped at 16-bit code 65400 and above, black-clipped at code 200 and below. The linear
// forms are the same thresholds decoded through the sRGB curve: srgb_decode(65399.5 / 65535) and
// srgb_decode(200.5 / 65535).
NEGICC_HD bool linear_channel_white_clipped(float l) { return l >= 0.9953029f; }
NEGICC_HD bool linear_channel_black_clipped(float l) { return l < 0.00023679829f; }

// L* histograms: kLabBins bins over [0, 100], each 0.1 L* wide.
constexpr int kLabBins = 1000;
NEGICC_HD int lab_bin(float L) {
    int k = (int)(L * (kLabBins / 100.0f));
    return k < 0 ? 0 : (k > kLabBins - 1 ? kLabBins - 1 : k);
}

// ---- Symmetric inner-crop & aspect-preserved DINOv3 geometry -----------------------------------------------
// The centred crop_ratio fraction of a W x H frame (the statistics skip its border), at least one pixel.
struct InnerCrop {
    int x0 = 0, y0 = 0, w = 0, h = 0;
};

// A pass's crop: the given one (the whole W x H image when it is empty) cut to the image, so a crop past an edge reads
// and counts only the image's pixels (it may come out empty).
NEGICC_HD InnerCrop pass_crop(InnerCrop c, int W, int H) {
    if (c.w <= 0 || c.h <= 0) return {0, 0, W > 0 ? W : 0, H > 0 ? H : 0};
    const int x0 = c.x0 < 0 ? 0 : c.x0, y0 = c.y0 < 0 ? 0 : c.y0;
    const long long x1 = (long long)c.x0 + c.w, y1 = (long long)c.y0 + c.h;
    const int xe = x1 > W ? W : (int)x1, ye = y1 > H ? H : (int)y1;
    return {x0, y0, xe > x0 ? xe - x0 : 0, ye > y0 ? ye - y0 : 0};
}

NEGICC_HD InnerCrop compute_inner_crop(int W, int H, float crop_ratio) {
    if (W <= 0 || H <= 0) return {0, 0, 0, 0};
    if (!(crop_ratio < 1.0f)) return {0, 0, W, H};   // 1 or more, or not a number: the whole frame
    int x0 = (int)roundf(W * (1.0f - crop_ratio) * 0.5f);
    int y0 = (int)roundf(H * (1.0f - crop_ratio) * 0.5f);
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    const int max_x0 = (W - 1) / 2;
    const int max_y0 = (H - 1) / 2;
    if (x0 > max_x0) x0 = max_x0;
    if (y0 > max_y0) y0 = max_y0;
    return {x0, y0, W - 2 * x0, H - 2 * y0};
}

// Histogram of the pre-shoulder max(R, G, B) over [0, kMaxHistRange] (the source of the shoulder's x_hi): bins 1/2048
// wide, over a range above the pre-shoulder values (up to about 1.33 on the grey axis).
constexpr int kMaxHistBins = 4096;
constexpr float kMaxHistRange = 2.0f;
NEGICC_HD int max_hist_bin(float v) {
    if (!((v - v) == 0.0f)) return 0;  // NaN or infinite
    const int k = (int)(v * (kMaxHistBins / kMaxHistRange));
    return k < 0 ? 0 : (k > kMaxHistBins - 1 ? kMaxHistBins - 1 : k);
}

}  // namespace negicc

#endif  // NEGICC_COLOR_CHAIN_H
