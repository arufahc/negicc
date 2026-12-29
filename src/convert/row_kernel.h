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

// The colour pipeline a row at a time, on the CPU only (not included by negicc.h or any .cu file).
//
// Every function evaluates the same IEEE 754 operations in the same order as its per-pixel counterpart in
// color_chain.h, operating on chunks of up to kRowChunk pixels in Structure-of-Arrays form so the compiler's
// auto-vectoriser takes the arithmetic loops (SSE2 on x86-64, NEON on aarch64) without intrinsics or reordering.
// Transcendental functions whose float result feeds further arithmetic stay on the C library; where only an integer
// is kept (sRGB 8-bit and 16-bit codes, CIELAB L* histogram bins), a guarded double-precision table returns the
// integer when it is safely clear of every rounding boundary and falls back to the C library otherwise.

#ifndef NEGICC_ROW_KERNEL_H
#define NEGICC_ROW_KERNEL_H

#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>

#include "convert/color_chain.h"
#include "preprocess/rgb_view.h"

namespace negicc {

constexpr int kRowChunk = 256;

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define NEGICC_ROW_AVX2 1
#define NEGICC_ROW_INLINE inline __attribute__((always_inline))
#else
#define NEGICC_ROW_AVX2 0
#define NEGICC_ROW_INLINE inline
#endif

// Runtime toggle for the x86-64 AVX2 (no-FMA) row paths; defaults to true when the CPU supports AVX2.
// Tests can set this to false to verify the SSE2 fallback path in the same binary.
inline bool& row_kernel_avx2_override() {
    static bool on = true;
    return on;
}

inline bool row_kernel_use_avx2() {
#if NEGICC_ROW_AVX2
    static const bool supported = []() {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx2") != 0;
    }();
    return supported && row_kernel_avx2_override();
#else
    return false;
#endif
}

inline uint32_t float_to_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

inline float bits_to_float(uint32_t u) {
    float v = 0.0f;
    std::memcpy(&v, &u, sizeof(v));
    return v;
}

// Reads the sign of fmaxf(0.0f, -0.0f) once in the literal call form color_chain.h uses, so row_max0 and row_clamp01
// match fmaxf(0.0f, v) on every platform and compiler even for -0.0f (which IEEE 754-2008 leaves open).
inline bool libm_fmax_tie_negative() {
    static const bool neg = []() {
        volatile float b = -0.0f;
        return std::signbit(fmaxf(0.0f, b));
    }();
    return neg;
}

// ---- Comparison forms of fmaxf(0, v), fminf(1, v), clamp01 and roundf --------------------------------------

NEGICC_ROW_INLINE void row_max0(float* __restrict v, int n) {
    if (!libm_fmax_tie_negative()) {
        for (int i = 0; i < n; ++i) {
            const float x = v[i];
            v[i] = x > 0.0f ? x : 0.0f;
        }
    } else {
        for (int i = 0; i < n; ++i) {
            const float x = v[i];
            v[i] = x >= 0.0f ? x : 0.0f;
        }
    }
}

NEGICC_ROW_INLINE void row_min1(float* __restrict v, int n) {
    for (int i = 0; i < n; ++i) {
        const float x = v[i];
        v[i] = x < 1.0f ? x : 1.0f;
    }
}

NEGICC_ROW_INLINE void row_clamp01(float* __restrict v, int n) {
    if (!libm_fmax_tie_negative()) {
        for (int i = 0; i < n; ++i) {
            const float x = v[i];
            const float m = x > 0.0f ? x : 0.0f;
            v[i] = m < 1.0f ? m : 1.0f;
        }
    } else {
        for (int i = 0; i < n; ++i) {
            const float x = v[i];
            const float m = x >= 0.0f ? x : 0.0f;
            v[i] = m < 1.0f ? m : 1.0f;
        }
    }
}

// Rounds non-negative floats in [0, 65536) to nearest integer, ties away from zero, matching (int)roundf(x) bit for
// bit. For every float in [0, 65536), t = (int)x is exact in float32, so x - (float)t is exact with no rounding
// error (avoiding the x + 0.5f double-rounding bug at nextafter(0.5f, 0.0f)).
NEGICC_ROW_INLINE int round_nonneg(float x) {
    const int t = (int)x;
    return t + (x - (float)t >= 0.5f ? 1 : 0);
}

NEGICC_ROW_INLINE void row_round(const float* __restrict v, int* __restrict out, int n) {
    for (int i = 0; i < n; ++i) {
        const float x = v[i];
        const int t = (int)x;
        out[i] = t + (x - (float)t >= 0.5f ? 1 : 0);
    }
}

// ---- Guarded double-precision tables for integer-valued transcendental outputs -----------------------------

// A guarded table for a strictly increasing function f(x) over positive floats in (x_min, x_max):
//   - One quadratic polynomial (Chebyshev interpolant in double) per 1/64 of a binade (2^17 consecutive floats).
//   - Optionally one cached integer per 4096 consecutive floats (2^12 floats) when every float in the block is
//     guaranteed (within +/- guard) to map to the same integer; -1 otherwise.
// A lookup returns the exact integer when the interval [P(x) - guard, P(x) + guard] lies wholly within one output
// integer, and -1 when the value is within guard of a rounding boundary so the caller invokes the C library.
struct GuardedTable {
    struct Parabola {
        double c0;
        double c1;
        double c2;
    };

    static constexpr int kParabolaShift = 17;  // 2^23 / 64 = 1/64 of a binade
    static constexpr int kBlockShift = 12;     // 4096 consecutive floats per cached integer
    static constexpr uint32_t kParabolaSpan = 1u << kParabolaShift;
    static constexpr uint32_t kParabolaHalf = 1u << (kParabolaShift - 1);
    static constexpr uint32_t kBlockSpan = 1u << kBlockShift;

    uint32_t u_base = 0;
    uint32_t u_end = 0;
    double guard = 0.0;
    std::vector<Parabola> parabolas;
    std::vector<int16_t> blocks;

    // Builds the parabola table over [u_base, u_end) covering [x_min, x_max], aligned to 1/64-binade boundaries.
    // The midpoint xm = 0.5*(a+b) of each 1/64-binade is exact in float32: bits_to_float(ua | kParabolaHalf).
    template <typename Fn>
    void init_parabolas(float x_min, float x_max, double g, Fn fn) {
        guard = g;
        const uint32_t u_lo = float_to_bits(x_min);
        const uint32_t u_hi = float_to_bits(x_max);
        u_base = u_lo & ~(kParabolaSpan - 1u);
        u_end = (u_hi + kParabolaSpan) & ~(kParabolaSpan - 1u);
        const size_t n_para = (u_end - u_base) >> kParabolaShift;
        parabolas.resize(n_para);
        // 3 Chebyshev nodes on [-1, 1]: -sqrt(3)/2, 0, +sqrt(3)/2.
        constexpr double kCheb = 0.86602540378443864676372317075294;
        for (size_t i = 0; i < n_para; ++i) {
            const uint32_t ua = u_base + (uint32_t)(i << kParabolaShift);
            const uint32_t ub = ua + kParabolaSpan;
            const double a = (double)bits_to_float(ua);
            const double b = (double)bits_to_float(ub);
            const double xm = (double)bits_to_float(ua | kParabolaHalf);
            const double s = 0.5 * (b - a) * kCheb;
            const double f0 = fn(xm - s);
            const double f1 = fn(xm);
            const double f2 = fn(xm + s);
            parabolas[i] = {
                f1,
                (f2 - f0) / (2.0 * s),
                (f2 - 2.0 * f1 + f0) / (2.0 * s * s),
            };
        }
    }

    // Populates one cached integer per 4096 floats. map_int(double y) returns the integer for a value y.
    template <typename MapInt>
    void init_blocks(float x_min, float x_max, MapInt map_int) {
        const size_t n_blocks = (u_end - u_base) >> kBlockShift;
        blocks.assign(n_blocks, -1);
        const uint32_t u_lo = float_to_bits(x_min);
        const uint32_t u_hi = float_to_bits(x_max);
        for (size_t i = 0; i < n_blocks; ++i) {
            const uint32_t ua = u_base + (uint32_t)(i << kBlockShift);
            const uint32_t ub = ua + (kBlockSpan - 1u);
            if (ub <= u_lo || ua >= u_hi) continue;
            const uint32_t ca = ua < u_lo ? u_lo : ua;
            const uint32_t cb = ub > u_hi ? u_hi : ub;
            const double ya = eval_double(bits_to_float(ca), ca);
            const double yb = eval_double(bits_to_float(cb), cb);
            const int klo = map_int(ya - guard);
            const int khi = map_int(yb + guard);
            if (klo == khi && klo >= 0 && klo <= 32767) {
                blocks[i] = (int16_t)klo;
            }
        }
    }

    inline double eval_double(float x, uint32_t u) const {
        const Parabola& p = parabolas[(u - u_base) >> kParabolaShift];
        const double xm = (double)bits_to_float((u & ~(kParabolaSpan - 1u)) | kParabolaHalf);
        const double d = (double)x - xm;
        return (p.c2 * d + p.c1) * d + p.c0;
    }
};

// Guarded sRGB encoder for l in (0.0031308f, 1.0f):
//   f(l) = 1.055 * l^(1/2.4) - 0.055
// Guard = 5e-7 in [0, 1] encoded sRGB units (libm error + three float roundings <= 2.1e-7).
// For l > 0.0031308f, the 8-bit code is at least 10, so 0 serves as the miss sentinel in the compact uint8_t
// block table (17 KB, fitting inside L1d cache).
struct SrgbCodes {
    static constexpr double kGuard = 5e-7;
    static constexpr double kGuardU16 = kGuard * 65535.0;
    static constexpr double kGuardU8Margin = 0.5 - kGuard * 255.0;

    struct alignas(32) ScaledParabola {
        double x0;
        double c0;   // 65535.0 * f(x0) + 0.5
        double c1;   // 65535.0 * f'(x0)
        double c2;   // 65535.0 * f''(x0)/2
    };

    GuardedTable table;
    std::vector<uint8_t> blocks_u8;
    std::vector<ScaledParabola> paras_u16;

    SrgbCodes() {
        auto srgb_d = [](double l) { return (double)1.055f * std::pow(l, (double)(1.0f / 2.4f)) - (double)0.055f; };
        table.init_parabolas(0.0031308f, 1.0f, kGuard, srgb_d);
        table.init_blocks(0.0031308f, 1.0f, [](double y) {
            const double s = y * 255.0 + 0.5;
            return s < 0.0 ? 0 : (s > 255.0 ? 255 : (int)s);
        });
        blocks_u8.resize(table.blocks.size());
        for (size_t i = 0; i < table.blocks.size(); ++i) {
            blocks_u8[i] = table.blocks[i] > 0 ? (uint8_t)table.blocks[i] : (uint8_t)0;
        }
        std::vector<int16_t>().swap(table.blocks);
        const size_t np = table.parabolas.size();
        paras_u16.resize(np);
        for (size_t i = 0; i < np; ++i) {
            const uint32_t ua = table.u_base + (uint32_t)(i << GuardedTable::kParabolaShift);
            const double xm = (double)bits_to_float(ua | GuardedTable::kParabolaHalf);
            const auto& p = table.parabolas[i];
            paras_u16[i] = {xm, p.c0 * 65535.0 + 0.5, p.c1 * 65535.0, p.c2 * 65535.0};
        }
    }

    // Returns 8-bit sRGB code for l in (0.0031308f, 1.0f), or -1 if within guard of a rounding boundary.
    inline int lookup_u8(float l) const {
        const uint32_t u = float_to_bits(l);
        const uint8_t cached = blocks_u8[(u - table.u_base) >> GuardedTable::kBlockShift];
        if (cached != 0) return cached;
        const double s = table.eval_double(l, u) * 255.0;
        const int k = (int)(s + 0.5);
        return std::fabs(s - (double)k) < kGuardU8Margin ? k : -1;
    }

    // Returns 16-bit sRGB code for l in (0.0031308f, 1.0f), or -1 if within guard of a rounding boundary.
    inline int lookup_u16(float l) const {
        const uint32_t u = float_to_bits(l);
        const ScaledParabola& p = paras_u16[(u - table.u_base) >> GuardedTable::kParabolaShift];
        const double d = (double)l - p.x0;
        const double s = (p.c2 * d + p.c1) * d + p.c0;
        const int klo = (int)(s - kGuardU16);
        const int khi = (int)(s + kGuardU16);
        return klo == khi ? klo : -1;
    }

    static inline uint16_t fallback_u16(float l) {
        if (!(l > 0.0031308f)) {
            if (!(l > 0.0f)) return 0;
            return (uint16_t)round_nonneg((l * 12.92f) * 65535.0f);
        }
        if (l >= 1.0f) return 65535;
        return quantize_u16(clamp01(srgb_encode(l)));
    }

    inline uint8_t code_u8(float l) const {
        const uint32_t u = float_to_bits(l);
        constexpr uint32_t kLoP1 = 0x3b4d2e1du;   // nextafter(0.0031308f, +inf)
        constexpr uint32_t kSpan = 0x3f800000u - kLoP1;
        if (u - kLoP1 < kSpan) {
            const uint8_t cached = blocks_u8[(u - table.u_base) >> GuardedTable::kBlockShift];
            if (cached != 0) return cached;
            const double s = table.eval_double(l, u) * 255.0;
            const int k = (int)(s + 0.5);
            if (std::fabs(s - (double)k) < kGuardU8Margin) return (uint8_t)k;
            return quantize_u8(clamp01(srgb_encode(l)));
        }
        if (!(l > 0.0031308f)) {
            if (!(l > 0.0f)) return 0;
            return (uint8_t)round_nonneg((l * 12.92f) * 255.0f);
        }
        return 255;
    }

    inline uint16_t code_u16(float l) const {
        const uint32_t u = float_to_bits(l);
        constexpr uint32_t kLoP1 = 0x3b4d2e1du;   // nextafter(0.0031308f, +inf)
        constexpr uint32_t kSpan = 0x3f800000u - kLoP1;
        if (u - kLoP1 < kSpan) {
            const int c = lookup_u16(l);
            if (c >= 0) return (uint16_t)c;
            return quantize_u16(clamp01(srgb_encode(l)));
        }
        return fallback_u16(l);
    }
};

inline const SrgbCodes& srgb_codes() {
    static const SrgbCodes instance;
    return instance;
}

// Guarded 16-bit power-curve encoder for x in (kMinX, 1.0f):
//   f(x) = x^inv_gamma  (built-in wide outputs: LargeRGB 256/461, ClayRGB 256/563)
// Built only for inv_gamma in (0, kMaxInvGamma]: within (0, 4], the 64-parabola-per-binade error is <= 5.9e-8
// (4.7e-9 at 256/461, 5.5e-9 at 256/563), so parabola error + libm powf error + one float rounding stays well
// inside kGuard = 5e-7. Outside (0, 4], paras_u16 stays empty and every input goes through fallback_u16 (powf).
// Values at or below kMinX (1e-10f) or at/above 1.0f also go through fallback_u16.
struct PowerCodes {
    static constexpr float kMinX = 1e-10f;
    static constexpr float kMaxInvGamma = 4.0f;
    static constexpr double kGuard = 5e-7;
    static constexpr double kGuardU16 = kGuard * 65535.0;

    float inv_gamma = 1.0f;
    uint32_t u_lo_p1 = 0;
    uint32_t u_span = 0;
    GuardedTable table;
    std::vector<SrgbCodes::ScaledParabola> paras_u16;

    explicit PowerCodes(float inv_g) : inv_gamma(inv_g) {
        u_lo_p1 = float_to_bits(kMinX) + 1u;
        u_span = float_to_bits(1.0f) - u_lo_p1;
        if (!(inv_gamma > 0.0f && inv_gamma <= kMaxInvGamma)) return;
        const double ig = (double)inv_gamma;
        table.init_parabolas(kMinX, 1.0f, kGuard, [ig](double x) { return std::pow(x, ig); });
        const size_t np = table.parabolas.size();
        paras_u16.resize(np);
        for (size_t i = 0; i < np; ++i) {
            const uint32_t ua = table.u_base + (uint32_t)(i << GuardedTable::kParabolaShift);
            const double xm = (double)bits_to_float(ua | GuardedTable::kParabolaHalf);
            const auto& p = table.parabolas[i];
            paras_u16[i] = {xm, p.c0 * 65535.0 + 0.5, p.c1 * 65535.0, p.c2 * 65535.0};
        }
    }

    // Returns 16-bit code for x in (kMinX, 1.0f), or -1 if within guard of a rounding boundary.
    inline int lookup_u16(float x) const {
        if (paras_u16.empty()) return -1;
        const uint32_t u = float_to_bits(x);
        const SrgbCodes::ScaledParabola& p = paras_u16[(u - table.u_base) >> GuardedTable::kParabolaShift];
        const double d = (double)x - p.x0;
        const double s = (p.c2 * d + p.c1) * d + p.c0;
        const int klo = (int)(s - kGuardU16);
        const int khi = (int)(s + kGuardU16);
        return klo == khi ? klo : -1;
    }

    inline uint16_t fallback_u16(float x) const {
        const float c = clamp01(x);
        if (inv_gamma > 0.0f) {
            if (c <= 0.0f) return 0;
            if (c >= 1.0f) return 65535;
        }
        return quantize_u16(clamp01(powf(c, inv_gamma)));
    }

    inline uint16_t code_u16(float x) const {
        const uint32_t u = float_to_bits(x);
        if (!paras_u16.empty() && (u - u_lo_p1) < u_span) {
            const int c = lookup_u16(x);
            if (c >= 0) return (uint16_t)c;
            return quantize_u16(powf(x, inv_gamma));
        }
        return fallback_u16(x);
    }
};

// Thread-safe single-entry cache for PowerCodes keyed by the exact bit pattern of inv_gamma.
// Fetch once before an OpenMP loop and pass by const reference into the loop.
inline std::shared_ptr<const PowerCodes> power_codes(float inv_gamma) {
    static std::mutex mtx;
    static uint32_t cached_bits = 0;
    static std::shared_ptr<const PowerCodes> cached;
    const uint32_t bits = float_to_bits(inv_gamma);
    std::lock_guard<std::mutex> lock(mtx);
    if (cached && cached_bits == bits) return cached;
    cached = std::make_shared<const PowerCodes>(inv_gamma);
    cached_bits = bits;
    return cached;
}

// Guarded CIELAB L* histogram bin table for Y in ((float)kLabEpsilon, 2.0f):
//   f(Y) = 10 * (116 * cbrt(Y) - 16)
// Guard = 1e-3 of a bin (pipeline float rounding difference <= 2.5e-4 of a bin).
struct LabBins {
    static constexpr double kGuard = 1e-3;
    uint32_t u_lo_p1 = 0;
    uint32_t u_span = 0;
    GuardedTable table;

    LabBins() {
        u_lo_p1 = float_to_bits((float)kLabEpsilon) + 1u;
        u_span = float_to_bits(2.0f) - u_lo_p1;
        auto bin_d = [](double y) { return (116.0 * std::cbrt(y) - 16.0) * (kLabBins / 100.0); };
        table.init_parabolas((float)kLabEpsilon, 2.0f, kGuard, bin_d);
        table.init_blocks((float)kLabEpsilon, 2.0f, [](double v) {
            const int k = (int)std::floor(v);
            return k < 0 ? 0 : (k > kLabBins - 1 ? kLabBins - 1 : k);
        });
    }

    inline int lookup(float Y) const {
        const uint32_t u = float_to_bits(Y);
        const int16_t cached = table.blocks[(u - table.u_base) >> GuardedTable::kBlockShift];
        if (cached >= 0) return cached;
        const double y = table.eval_double(Y, u);
        int klo = (int)(y - kGuard);
        int khi = (int)(y + kGuard);
        klo = klo < 0 ? 0 : (klo > kLabBins - 1 ? kLabBins - 1 : klo);
        khi = khi < 0 ? 0 : (khi > kLabBins - 1 ? kLabBins - 1 : khi);
        return klo == khi ? klo : -1;
    }

    inline int bin(float Y) const {
        const uint32_t u = float_to_bits(Y);
        if (u - u_lo_p1 < u_span) {
            const int16_t cached = table.blocks[(u - table.u_base) >> GuardedTable::kBlockShift];
            if (cached >= 0) return cached;
            const double y = table.eval_double(Y, u);
            int klo = (int)(y - kGuard);
            int khi = (int)(y + kGuard);
            klo = klo < 0 ? 0 : (klo > kLabBins - 1 ? kLabBins - 1 : klo);
            khi = khi < 0 ? 0 : (khi > kLabBins - 1 ? kLabBins - 1 : khi);
            if (klo == khi) return klo;
            return lab_bin(116.0f * cbrtf(Y) - 16.0f);
        }
        if (!(Y > (float)kLabEpsilon)) {
            if (!(Y > 0.0f)) return 0;
            return lab_bin((float)kLabKappa * Y);
        }
        return kLabBins - 1;
    }
};

inline const LabBins& lab_bins() {
    static const LabBins instance;
    return instance;
}

// ---- Row stages --------------------------------------------------------------------------------------------

// Loads n pixels from an interleaved uint16_t buffer (3 or 4 channels per pixel) into three arrays.
NEGICC_ROW_INLINE void row_load(const uint16_t* __restrict in, int channels, int n,
                     uint16_t* __restrict r, uint16_t* __restrict g, uint16_t* __restrict b) {
    if (channels == 3) {
        for (int i = 0; i < n; ++i) {
            r[i] = in[i * 3 + 0];
            g[i] = in[i * 3 + 1];
            b[i] = in[i * 3 + 2];
        }
    } else {
        for (int i = 0; i < n; ++i) {
            const uint16_t* px = in + (size_t)i * channels;
            r[i] = px[0];
            g[i] = px[1];
            b[i] = px[2];
        }
    }
}

// Loads n pixels starting at (x0, y) from an RgbView into three arrays, matching RgbView::sample bit for bit.
NEGICC_ROW_INLINE void row_load(const RgbView& view, int x0, int y, int n,
                     uint16_t* __restrict r, uint16_t* __restrict g, uint16_t* __restrict b) {
    if (!view.flat.gain) {
        const ptrdiff_t base = (ptrdiff_t)y * view.stride + (ptrdiff_t)x0 * view.pitch;
        const ptrdiff_t pitch = view.pitch;
        const uint16_t* __restrict rp = view.r_ptr + base;
        const uint16_t* __restrict gp = view.g_ptr + base;
        const uint16_t* __restrict bp = view.b_ptr + base;
        if (!view.g2_ptr) {
            for (int i = 0; i < n; ++i) {
                const ptrdiff_t off = (ptrdiff_t)i * pitch;
                r[i] = rp[off];
                g[i] = gp[off];
                b[i] = bp[off];
            }
        } else {
            const uint16_t* __restrict g2p = view.g2_ptr + base;
            for (int i = 0; i < n; ++i) {
                const ptrdiff_t off = (ptrdiff_t)i * pitch;
                r[i] = rp[off];
                g[i] = (uint16_t)(((uint32_t)gp[off] + (uint32_t)g2p[off]) >> 1);
                b[i] = bp[off];
            }
        }
        return;
    }
    for (int i = 0; i < n; ++i) {
        uint16_t px[3];
        view.sample(x0 + i, y, px);
        r[i] = px[0];
        g[i] = px[1];
        b[i] = px[2];
    }
}

// Soft knee (knee_compress) over a channel array: two branchless loops, then knee_compress for values above knee.
NEGICC_ROW_INLINE void row_knee(float* __restrict v, int n, float knee) {
    if (knee >= 1.0f) {
        for (int i = 0; i < n; ++i) {
            const float x = v[i];
            v[i] = x <= 0.0f ? 0.0f : (x < 1.0f ? x : 1.0f);
        }
        return;
    }
    for (int i = 0; i < n; ++i) {
        const float x = v[i];
        v[i] = x <= 0.0f ? 0.0f : x;
    }
    int over = 0;
    for (int i = 0; i < n; ++i) {
        over |= !(v[i] <= knee);
    }
    if (over) {
        for (int i = 0; i < n; ++i) {
            if (!(v[i] <= knee)) v[i] = knee_compress(v[i], knee);
        }
    }
}

// 1D tone curve (apply_trc(v, curve, size) * gain) over a channel array: three loops (segment/fraction, loads,
// interpolation).
NEGICC_ROW_INLINE void row_trc(float* __restrict v, int n, const float* __restrict curve, int size, float gain = 1.0f) {
    assert(n >= 0 && n <= kRowChunk);
    if (size <= 0 || !curve) {
        if (gain != 1.0f) {
            for (int i = 0; i < n; ++i) v[i] = v[i] * gain;
        }
        return;
    }
    if (size == 1) {
        const float c = curve[0] * gain;
        for (int i = 0; i < n; ++i) v[i] = c;
        return;
    }
    alignas(32) int idx[kRowChunk];
    alignas(32) float delta[kRowChunk];
    alignas(32) float c0[kRowChunk];
    alignas(32) float c1[kRowChunk];
    const float scale = (float)(size - 1);
    const int max_k = size - 2;
    const float max_kf = (float)max_k;
    for (int i = 0; i < n; ++i) {
        const float scaled = v[i] * scale;
        const float clamped = !(scaled > 0.0f) ? 0.0f : (scaled > max_kf ? max_kf : scaled);
        int k = (int)clamped;
        if (k > max_k) k = max_k;
        idx[i] = k;
        delta[i] = scaled - (float)k;
    }
    for (int i = 0; i < n; ++i) {
        const int k = idx[i];
        c0[i] = curve[k];
        c1[i] = curve[k + 1];
    }
    if (gain == 1.0f) {
        for (int i = 0; i < n; ++i) {
            v[i] = c0[i] * (1.0f - delta[i]) + c1[i] * delta[i];
        }
    } else {
        for (int i = 0; i < n; ++i) {
            v[i] = (c0[i] * (1.0f - delta[i]) + c1[i] * delta[i]) * gain;
        }
    }
}

// Tetrahedral cLUT interpolation (interpolate_clut) over three channel arrays:
// Loop 1 chooses the tetrahedron with branchless masks from the same five comparisons;
// Loop 2 performs the twelve table loads and weighted sums in the exact per-pixel order.
NEGICC_ROW_INLINE void row_clut(float* __restrict r, float* __restrict g, float* __restrict b, int n,
                     const float* __restrict clut, int dim_r, int dim_g, int dim_b) {
    assert(n >= 0 && n <= kRowChunk);
    if (!clut || dim_r <= 0 || dim_g <= 0 || dim_b <= 0) return;
    alignas(32) int off0[kRowChunk];
    alignas(32) int off1[kRowChunk];
    alignas(32) int off2[kRowChunk];
    alignas(32) int off3[kRowChunk];
    alignas(32) float w0[kRowChunk];
    alignas(32) float w1[kRowChunk];
    alignas(32) float w2[kRowChunk];
    alignas(32) float w3[kRowChunk];

    const float scale_r = (float)(dim_r - 1);
    const float scale_g = (float)(dim_g - 1);
    const float scale_b = (float)(dim_b - 1);
    const int max_r = dim_r - 1;
    const int max_g = dim_g - 1;
    const int max_b = dim_b - 1;
    const int s_r = dim_g * dim_b * 3;
    const int s_g = dim_b * 3;

    for (int i = 0; i < n; ++i) {
        const float sr = r[i] * scale_r;
        const float sg = g[i] * scale_g;
        const float sb = b[i] * scale_b;

        int rf = (int)(!(sr > 0.0f) ? 0.0f : (sr > scale_r ? scale_r : sr));
        int gf = (int)(!(sg > 0.0f) ? 0.0f : (sg > scale_g ? scale_g : sg));
        int bf = (int)(!(sb > 0.0f) ? 0.0f : (sb > scale_b ? scale_b : sb));
        if (rf > max_r) rf = max_r;
        if (gf > max_g) gf = max_g;
        if (bf > max_b) bf = max_b;
        const int rc = (rf + 1 < max_r) ? rf + 1 : max_r;
        const int gc = (gf + 1 < max_g) ? gf + 1 : max_g;
        const int bc = (bf + 1 < max_b) ? bf + 1 : max_b;

        const float dr = sr - (float)rf;
        const float dg = sg - (float)gf;
        const float db = sb - (float)bf;

        const int base = rf * s_r + gf * s_g + bf * 3;
        const int sr_step = (rc - rf) * s_r;
        const int sg_step = (gc - gf) * s_g;
        const int sb_step = (bc - bf) * 3;

        const int p1 = (dr >= dg) & (dg >= db);
        const int p2 = (dr >= db) & (db > dg);
        const int p3 = (db > dr) & (dr >= dg);
        const int p4 = (dg > dr) & (dr >= db);
        const int p5 = (dg >= db) & (db > dr);

        // Mutually exclusive 0/1 masks matching interpolate_clut's exact if / else-if chain.
        const int m1 = p1;
        const int m2 = (~m1) & p2;
        const int r2 = m1 | m2;
        const int m3 = (~r2) & p3;
        const int r3 = r2 | m3;
        const int m4 = (~r3) & p4;
        const int r4 = r3 | m4;
        const int m5 = (~r4) & p5;
        const int m6 = (~(r4 | m5)) & 1;

        const int hi_r = m1 | m2;
        const int hi_g = m4 | m5;
        const int hi_b = m3 | m6;
        const int md_g = m1 | m6;
        const int md_b = m2 | m5;
        const int lo_b = m1 | m4;
        const int lo_g = m2 | m3;
        const int lo_r = m5 | m6;

        float hi = db;
        if (hi_g) hi = dg;
        if (hi_r) hi = dr;
        float mid = dr;
        if (md_b) mid = db;
        if (md_g) mid = dg;
        float lo = dr;
        if (lo_g) lo = dg;
        if (lo_b) lo = db;

        const int da = (-hi_r & sr_step) | (-hi_g & sg_step) | (-hi_b & sb_step);
        const int dp = (-lo_b & (sr_step + sg_step)) | (-lo_g & (sr_step + sb_step)) | (-lo_r & (sg_step + sb_step));

        off0[i] = base;
        off1[i] = base + da;
        off2[i] = base + dp;
        off3[i] = base + sr_step + sg_step + sb_step;

        w0[i] = 1.0f - hi;
        w1[i] = hi - mid;
        w2[i] = mid - lo;
        w3[i] = lo;
    }

    for (int i = 0; i < n; ++i) {
        const float* p0 = clut + off0[i];
        const float* p1 = clut + off1[i];
        const float* p2 = clut + off2[i];
        const float* p3 = clut + off3[i];
        const float ww0 = w0[i], ww1 = w1[i], ww2 = w2[i], ww3 = w3[i];
        r[i] = p0[0] * ww0 + p1[0] * ww1 + p2[0] * ww2 + p3[0] * ww3;
        g[i] = p0[1] * ww0 + p1[1] * ww1 + p2[1] * ww2 + p3[1] * ww3;
        b[i] = p0[2] * ww0 + p1[2] * ww1 + p2[2] * ww2 + p3[2] * ww3;
    }
}

// Camera-linear uint16_t triples -> ICC PCS XYZ D50 (convert_pixel_pcs): load_u16 + input matrix in one loop,
// soft knee, then the ICC AToB0 profile (in TRCs, matrix + offset + clamp, cLUT, out TRCs * kPcsScale).
NEGICC_ROW_INLINE void row_convert_pcs(const PipelineConfig& cfg, const float* __restrict matrix,
                            const uint16_t* __restrict ur, const uint16_t* __restrict ug, const uint16_t* __restrict ub,
                            float* __restrict r, float* __restrict g, float* __restrict b, int n) {
    const float m0 = matrix[0], m1 = matrix[1], m2 = matrix[2];
    const float m3 = matrix[3], m4 = matrix[4], m5 = matrix[5];
    const float m6 = matrix[6], m7 = matrix[7], m8 = matrix[8];
    for (int i = 0; i < n; ++i) {
        const float vr = (float)ur[i] / 65535.0f;
        const float vg = (float)ug[i] / 65535.0f;
        const float vb = (float)ub[i] / 65535.0f;
        r[i] = vr * m0 + vg * m1 + vb * m2;
        g[i] = vr * m3 + vg * m4 + vb * m5;
        b[i] = vr * m6 + vg * m7 + vb * m8;
    }

    row_knee(r, n, cfg.knee);
    row_knee(g, n, cfg.knee);
    row_knee(b, n, cfg.knee);

    const ProfileData& p = cfg.profile;
    if (!p.has_profile) return;

    row_trc(r, n, p.in_trc[0], p.in_trc_size[0], 1.0f);
    row_trc(g, n, p.in_trc[1], p.in_trc_size[1], 1.0f);
    row_trc(b, n, p.in_trc[2], p.in_trc_size[2], 1.0f);

    const bool has_clut = p.clut && p.clut_dim[0] > 0 && p.clut_dim[1] > 0 && p.clut_dim[2] > 0;
    if (p.has_matrix) {
        const float pm0 = p.matrix[0], pm1 = p.matrix[1], pm2 = p.matrix[2], po0 = p.offset[0];
        const float pm3 = p.matrix[3], pm4 = p.matrix[4], pm5 = p.matrix[5], po1 = p.offset[1];
        const float pm6 = p.matrix[6], pm7 = p.matrix[7], pm8 = p.matrix[8], po2 = p.offset[2];
        for (int i = 0; i < n; ++i) {
            const float vr = r[i], vg = g[i], vb = b[i];
            r[i] = vr * pm0 + vg * pm1 + vb * pm2 + po0;
            g[i] = vr * pm3 + vg * pm4 + vb * pm5 + po1;
            b[i] = vr * pm6 + vg * pm7 + vb * pm8 + po2;
        }
        row_clamp01(r, n);
        row_clamp01(g, n);
        row_clamp01(b, n);
    } else if (has_clut) {
        row_clamp01(r, n);
        row_clamp01(g, n);
        row_clamp01(b, n);
    }
    if (has_clut) {
        row_clut(r, g, b, n, p.clut, p.clut_dim[0], p.clut_dim[1], p.clut_dim[2]);
    }

    row_trc(r, n, p.out_trc[0], p.out_trc_size[0], kPcsScale);
    row_trc(g, n, p.out_trc[1], p.out_trc_size[1], kPcsScale);
    row_trc(b, n, p.out_trc[2], p.out_trc_size[2], kPcsScale);
}

// PCS XYZ (D50) -> unclamped linear sRGB (pcs_to_linear_srgb_unclamped), in place.
NEGICC_ROW_INLINE void row_pcs_to_linear_unclamped(float* __restrict r, float* __restrict g, float* __restrict b, int n) {
    for (int i = 0; i < n; ++i) {
        const float vr = r[i], vg = g[i], vb = b[i];
        r[i] = vr * 3.13427485f + vg * -1.61727573f + vb * -0.490724277f;
        g[i] = vr * -0.978795611f + vg * 1.91616171f + vb * 0.0334533327f;
        b[i] = vr * 0.0719770074f + vg * -0.228984979f + vb * 1.40571822f;
    }
}

// Camera-linear uint16_t triples -> pre-shoulder linear sRGB clamped at 0 only (convert_pixel_linear).
NEGICC_ROW_INLINE void row_convert_linear(const PipelineConfig& cfg, const float* __restrict matrix,
                               const uint16_t* __restrict ur, const uint16_t* __restrict ug,
                               const uint16_t* __restrict ub,
                               float* __restrict r, float* __restrict g, float* __restrict b, int n) {
    row_convert_pcs(cfg, matrix, ur, ug, ub, r, g, b, n);
    row_pcs_to_linear_unclamped(r, g, b, n);
    row_max0(r, n);
    row_max0(g, n);
    row_max0(b, n);
}

// Ratio-preserving highlight shoulder on linear RGB arrays (only touches pixels with a channel above shoulder_x_k;
// above shoulder_x_hi, blends along the constant-hue line toward neutral ceiling y_c with monotonic luminance, matching
// apply_shoulder bit-for-bit).
NEGICC_ROW_INLINE void row_apply_shoulder(const PipelineConfig& cfg, float* __restrict r, float* __restrict g,
                                          float* __restrict b, int n) {
    if (cfg.encoding != ENCODE_SRGB || !(cfg.shoulder_x_hi > kShoulderOff)) return;
    const float xk = cfg.shoulder_x_k;
    int any = 0;
    for (int i = 0; i < n; ++i) any |= (r[i] > xk) | (g[i] > xk) | (b[i] > xk);
    if (!any) return;
    const float xhi = cfg.shoulder_x_hi;
    const float yc = cfg.shoulder_y_c;
    for (int i = 0; i < n; ++i) {
        const float vr = r[i], vg = g[i], vb = b[i];
        if (!((vr > xk) | (vg > xk) | (vb > xk))) continue;
        const float m = fmaxf(vr, fmaxf(vg, vb));
        if (!(m - m == 0.0f)) {
            r[i] = apply_shoulder_channel(cfg, vr);
            g[i] = apply_shoulder_channel(cfg, vg);
            b[i] = apply_shoulder_channel(cfg, vb);
        } else if (m > xhi) {
            const float yl = 0.212671f * fmaxf(vr, 0.0f) + 0.715160f * fmaxf(vg, 0.0f) + 0.072169f * fmaxf(vb, 0.0f);
            if (yl >= xhi) {
                r[i] = yc;
                g[i] = yc;
                b[i] = yc;
            } else {
                const float k = (yc / xhi) / (m - yl);
                const float a = k * yl * (m - xhi);
                const float c = k * (xhi - yl);
                r[i] = a + vr * c;
                g[i] = a + vg * c;
                b[i] = a + vb * c;
            }
        } else {
            const float my = (m == xhi) ? yc : apply_shoulder_channel(cfg, m);
            const float s = my / m;
            r[i] = vr * s;
            g[i] = vg * s;
            b[i] = vb * s;
        }
    }
}

// Ratio-preserving highlight shoulder (for pixels with peak channel above cfg.shoulder_x_k) then clamp to [0, 1]
// (to_display), in place.
NEGICC_ROW_INLINE void row_to_display(const PipelineConfig& cfg, float* __restrict r, float* __restrict g, float* __restrict b,
                           int n) {
    row_apply_shoulder(cfg, r, g, b, n);
    row_clamp01(r, n);
    row_clamp01(g, n);
    row_clamp01(b, n);
}

// Encodes display linear RGB arrays to 8-bit or 16-bit codes (encode_output + quantize_u8/u16) into three code
// arrays (or interleaved output via the overload below).
template <typename T>
NEGICC_ROW_INLINE void row_encode_channel_codes(const float* __restrict v, int n, int encoding, T* __restrict out) {
    static_assert(sizeof(T) == 1 || sizeof(T) == 2, "row_encode_channel_codes expects uint8_t or uint16_t");
    assert(n >= 0 && n <= kRowChunk);
    constexpr float kScale = sizeof(T) == 1 ? 255.0f : 65535.0f;
    if (encoding != ENCODE_SRGB) {
        alignas(32) float tmp[kRowChunk];
        for (int i = 0; i < n; ++i) {
            const float x = v[i];
            const float m = x > 0.0f ? x : 0.0f;
            const float c = m < 1.0f ? m : 1.0f;
            tmp[i] = c * kScale;
        }
        alignas(32) int q[kRowChunk];
        row_round(tmp, q, n);
        for (int i = 0; i < n; ++i) out[i] = (T)q[i];
        return;
    }

    const SrgbCodes& tbl = srgb_codes();
    const uint32_t u_base = tbl.table.u_base;
    constexpr uint32_t kLoP1 = 0x3b4d2e1du;   // nextafter(0.0031308f, +inf)
    constexpr uint32_t kSpan = 0x3f800000u - kLoP1;
    int miss[kRowChunk];
    int n_miss = 0;

    if constexpr (sizeof(T) == 1) {
        const uint8_t* __restrict blocks = tbl.blocks_u8.data();
        for (int i = 0; i < n; ++i) {
            const uint32_t u = float_to_bits(v[i]);
            const bool in_rng = (u - kLoP1) < kSpan;
            const uint32_t blk = in_rng ? ((u - u_base) >> GuardedTable::kBlockShift) : 0u;
            const uint8_t c = in_rng ? blocks[blk] : (uint8_t)0;
            out[i] = c;
            miss[n_miss] = i;
            n_miss += (c == 0);
        }
        for (int k = 0; k < n_miss; ++k) {
            const int i = miss[k];
            out[i] = tbl.code_u8(v[i]);
        }
    } else {
        const SrgbCodes::ScaledParabola* __restrict paras = tbl.paras_u16.data();
        for (int i = 0; i < n; ++i) {
            const float x = v[i];
            const uint32_t u = float_to_bits(x);
            const bool in_rng = (u - kLoP1) < kSpan;
            const uint32_t idx = in_rng ? ((u - u_base) >> GuardedTable::kParabolaShift) : 0u;
            const SrgbCodes::ScaledParabola& p = paras[idx];
            const double d = in_rng ? ((double)x - p.x0) : 0.0;
            const double s = (p.c2 * d + p.c1) * d + p.c0;
            const int klo = (int)(s - SrgbCodes::kGuardU16);
            const int khi = (int)(s + SrgbCodes::kGuardU16);
            const bool ok = in_rng & (klo == khi);
            out[i] = (uint16_t)klo;
            miss[n_miss] = i;
            n_miss += !ok;
        }
        for (int k = 0; k < n_miss; ++k) {
            const int i = miss[k];
            out[i] = SrgbCodes::fallback_u16(v[i]);
        }
    }
}

// Encodes three display linear RGB arrays to interleaved 8-bit or 16-bit output (stride out_ch >= 3).
template <typename T>
NEGICC_ROW_INLINE void row_encode_codes(const float* __restrict r, const float* __restrict g, const float* __restrict b, int n,
                             int encoding, T* __restrict out, int out_ch = 3) {
    assert(n >= 0 && n <= kRowChunk);
    alignas(32) T cr[kRowChunk];
    alignas(32) T cg[kRowChunk];
    alignas(32) T cb[kRowChunk];
    row_encode_channel_codes(r, n, encoding, cr);
    row_encode_channel_codes(g, n, encoding, cg);
    row_encode_channel_codes(b, n, encoding, cb);
    if (out_ch == 3) {
        for (int i = 0; i < n; ++i) {
            out[i * 3 + 0] = cr[i];
            out[i * 3 + 1] = cg[i];
            out[i * 3 + 2] = cb[i];
        }
    } else {
        for (int i = 0; i < n; ++i) {
            T* dst = out + (size_t)i * out_ch;
            dst[0] = cr[i];
            dst[1] = cg[i];
            dst[2] = cb[i];
        }
    }
}

// Encodes one [0, 1] wide-gamut linear channel array to 16-bit codes (quantize_u16(powf(x, inv_gamma))) using PowerCodes.
NEGICC_ROW_INLINE void row_encode_power_channel(const float* __restrict v, int n, const PowerCodes& tbl, uint16_t* __restrict out) {
    assert(n >= 0 && n <= kRowChunk);
    if (tbl.paras_u16.empty()) {
        for (int i = 0; i < n; ++i) out[i] = tbl.fallback_u16(v[i]);
        return;
    }
    const uint32_t u_base = tbl.table.u_base;
    const uint32_t u_lo_p1 = tbl.u_lo_p1;
    const uint32_t u_span = tbl.u_span;
    const SrgbCodes::ScaledParabola* __restrict paras = tbl.paras_u16.data();
    int miss[kRowChunk];
    int n_miss = 0;
    for (int i = 0; i < n; ++i) {
        const float x = v[i];
        const uint32_t u = float_to_bits(x);
        const bool in_rng = (u - u_lo_p1) < u_span;
        const uint32_t idx = in_rng ? ((u - u_base) >> GuardedTable::kParabolaShift) : 0u;
        const SrgbCodes::ScaledParabola& p = paras[idx];
        const double d = in_rng ? ((double)x - p.x0) : 0.0;
        const double s = (p.c2 * d + p.c1) * d + p.c0;
        const int klo = (int)(s - PowerCodes::kGuardU16);
        const int khi = (int)(s + PowerCodes::kGuardU16);
        const bool ok = in_rng & (klo == khi);
        out[i] = (uint16_t)klo;
        miss[n_miss] = i;
        n_miss += !ok;
    }
    for (int k = 0; k < n_miss; ++k) {
        const int i = miss[k];
        out[i] = tbl.fallback_u16(v[i]);
    }
}

// Wide-gamut tail after row_pcs_to_linear_unclamped (steps 2 to 6 of convert_pixel_wide, then quantize_u16):
// ratio-preserving scalar shoulder on unclamped linear sRGB (no premature linear-sRGB clamp), optional tone stage
// reading Y from the exact sRGB post-shoulder display value (clamp01(v) everywhere except M > x_hi with a negative
// channel), linear sRGB -> target linear RGB matrix w.m, clamp01, and 16-bit gamma encoding via PowerCodes into
// interleaved output (stride out_ch >= 3).
NEGICC_ROW_INLINE void row_wide_tail(const PipelineConfig& cfg, const WideOutput& w, const PowerCodes& tbl,
                                     float* __restrict r, float* __restrict g, float* __restrict b, int n,
                                     uint16_t* __restrict out, int out_ch = 3) {
    assert(n >= 0 && n <= kRowChunk);
    const bool has_tone = (cfg.encoding == ENCODE_SRGB && cfg.tone.lut && cfg.tone.n > 0);
    const bool has_sh = (cfg.encoding == ENCODE_SRGB && cfg.shoulder_x_hi > kShoulderOff);
    int any_above_neg = 0;
    if (has_tone && has_sh) {
        const float xhi = cfg.shoulder_x_hi;
        for (int i = 0; i < n; ++i) {
            any_above_neg |= ((r[i] > xhi) | (g[i] > xhi) | (b[i] > xhi)) &
                             ((r[i] < 0.0f) | (g[i] < 0.0f) | (b[i] < 0.0f));
        }
    }
    alignas(32) float sr[kRowChunk], sg[kRowChunk], sb[kRowChunk];
    if (any_above_neg) {
        for (int i = 0; i < n; ++i) {
            sr[i] = fmaxf(0.0f, r[i]);
            sg[i] = fmaxf(0.0f, g[i]);
            sb[i] = fmaxf(0.0f, b[i]);
        }
        row_to_display(cfg, sr, sg, sb, n);
    }
    row_apply_shoulder(cfg, r, g, b, n);
    if (has_tone) {
        if (any_above_neg) {
            for (int i = 0; i < n; ++i) {
                const Rgb v = {r[i], g[i], b[i]};
                const Rgb tv = apply_tone(cfg.tone, Rgb{sr[i], sg[i], sb[i]}, v);
                r[i] = tv.r;
                g[i] = tv.g;
                b[i] = tv.b;
            }
        } else {
            for (int i = 0; i < n; ++i) {
                const Rgb v = {r[i], g[i], b[i]};
                const Rgb tv = apply_tone(cfg.tone, Rgb{clamp01(v.r), clamp01(v.g), clamp01(v.b)}, v);
                r[i] = tv.r;
                g[i] = tv.g;
                b[i] = tv.b;
            }
        }
    }
    const float m0 = w.m[0], m1 = w.m[1], m2 = w.m[2];
    const float m3 = w.m[3], m4 = w.m[4], m5 = w.m[5];
    const float m6 = w.m[6], m7 = w.m[7], m8 = w.m[8];
    for (int i = 0; i < n; ++i) {
        const float vr = r[i], vg = g[i], vb = b[i];
        r[i] = m0 * vr + m1 * vg + m2 * vb;
        g[i] = m3 * vr + m4 * vg + m5 * vb;
        b[i] = m6 * vr + m7 * vg + m8 * vb;
    }
    row_clamp01(r, n);
    row_clamp01(g, n);
    row_clamp01(b, n);

    alignas(32) uint16_t cr[kRowChunk];
    alignas(32) uint16_t cg[kRowChunk];
    alignas(32) uint16_t cb[kRowChunk];
    row_encode_power_channel(r, n, tbl, cr);
    row_encode_power_channel(g, n, tbl, cg);
    row_encode_power_channel(b, n, tbl, cb);
    if (out_ch == 3) {
        for (int i = 0; i < n; ++i) {
            out[i * 3 + 0] = cr[i];
            out[i * 3 + 1] = cg[i];
            out[i * 3 + 2] = cb[i];
        }
    } else {
        for (int i = 0; i < n; ++i) {
            uint16_t* dst = out + (size_t)i * out_ch;
            dst[0] = cr[i];
            dst[1] = cg[i];
            dst[2] = cb[i];
        }
    }
}

}  // namespace negicc

#endif  // NEGICC_ROW_KERNEL_H
