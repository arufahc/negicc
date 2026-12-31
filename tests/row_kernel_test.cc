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

// Unit, exhaustive, ThreadSanitizer ("passes") and timing ("time") tests for src/convert/row_kernel.h and the
// CPU render / highlight-clip passes.

#include "convert/color_chain.h"
#include "convert/render_cpu.h"
#include "convert/row_kernel.h"
#include "preprocess/flat_field.h"
#include "preprocess/rgb_view.h"

#include <omp.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

extern "C" const char* __ubsan_default_options() { return "halt_on_error=1:print_stacktrace=1"; }

using namespace negicc;

namespace {

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint32_t next_u32() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return (uint32_t)(s >> 32);
    }
    float next_f(float lo, float hi) {
        return lo + (hi - lo) * ((float)(next_u32() & 0xFFFFFFu) / (float)0x1000000u);
    }
    uint16_t next_u16() { return (uint16_t)(next_u32() & 0xFFFFu); }
};

bool float_bits_eq(float a, float b) {
    if (std::isnan(a) && std::isnan(b)) return true;
    uint32_t ua = 0, ub = 0;
    std::memcpy(&ua, &a, sizeof(ua));
    std::memcpy(&ub, &b, sizeof(ub));
    return ua == ub;
}

double ref_percentile_from_hist_L(const uint32_t* hist, double tot, double q) {
    if (tot <= 0.0) return 0.0;
    const double target = tot * q;
    double cum = 0.0;
    int k = 0;
    for (; k < kLabBins; ++k) {
        cum += (double)hist[k];
        if (cum >= target) break;
    }
    return (std::min(k, kLabBins - 1) + 0.5) * (100.0 / kLabBins);
}

// Per-pixel reference implementations matching master's cpu_render and cpu_highlight_clip.
void ref_render(const RenderArgs& a) {
    const bool use_view = (a.in_view != nullptr && a.in_view->valid());
    if (!a.stats) {
        for (int y = 0; y < a.height; ++y) {
            for (int x = 0; x < a.width; ++x) {
                const long long i = (long long)y * a.width + x;
                uint16_t px_buf[3];
                const uint16_t* px = px_buf;
                if (use_view) a.in_view->sample(x, y, px_buf);
                else px = a.in + i * 3;
                const Rgb v = convert_pixel(a.cfg, a.matrix, px);
                if (a.out_type == 1) {
                    uint8_t* o = static_cast<uint8_t*>(a.out) + i * 3;
                    o[0] = quantize_u8(v.r); o[1] = quantize_u8(v.g); o[2] = quantize_u8(v.b);
                } else if (a.out_type == 0) {
                    uint16_t* o = static_cast<uint16_t*>(a.out) + i * 3;
                    o[0] = quantize_u16(v.r); o[1] = quantize_u16(v.g); o[2] = quantize_u16(v.b);
                } else {
                    float* o = static_cast<float*>(a.out) + i * 3;
                    o[0] = v.r; o[1] = v.g; o[2] = v.b;
                }
            }
        }
        return;
    }

    *a.stats = PositiveStats{};
    const bool tone = a.cfg.encoding == ENCODE_SRGB && a.cfg.tone.lut && a.cfg.tone.n > 0;
    const InnerCrop crop = pass_crop(a.stats_crop, a.width, a.height);
    const int x0 = crop.x0, x1 = crop.x0 + crop.w;
    const int y0 = crop.y0, y1 = crop.y0 + crop.h;

    double mid_a = 0, mid_b = 0, hi_a = 0, hi_b = 0, sh_a = 0, sh_b = 0, all_a = 0, all_b = 0;
    uint64_t total_wc = 0, total_bc = 0, total_mid_n = 0, total_hi_n = 0, total_sh_n = 0;

    for (int y = 0; y < a.height; ++y) {
        const bool in_y = (y >= y0 && y < y1);
        double r_mid_a = 0, r_mid_b = 0, r_hi_a = 0, r_hi_b = 0, r_sh_a = 0, r_sh_b = 0, r_all_a = 0, r_all_b = 0;
        for (int x = 0; x < a.width; ++x) {
            const long long i = (long long)y * a.width + x;
            uint16_t px_buf[3];
            const uint16_t* px = px_buf;
            if (use_view) a.in_view->sample(x, y, px_buf);
            else px = a.in + i * 3;
            const Rgb lin = convert_pixel_linear(a.cfg, a.matrix, px);
            const Rgb disp = to_display(a.cfg, lin);
            const Rgb v = encode_output(tone ? apply_tone(a.cfg.tone, disp) : disp, a.cfg.encoding);
            const uint8_t r8 = quantize_u8(v.r);
            const uint8_t g8 = quantize_u8(v.g);
            const uint8_t b8 = quantize_u8(v.b);
            if (a.out_type == 1) {
                uint8_t* o = static_cast<uint8_t*>(a.out) + i * 3;
                o[0] = r8; o[1] = g8; o[2] = b8;
            } else if (a.out_type == 0) {
                uint16_t* o = static_cast<uint16_t*>(a.out) + i * 3;
                o[0] = quantize_u16(v.r); o[1] = quantize_u16(v.g); o[2] = quantize_u16(v.b);
            } else {
                float* o = static_cast<float*>(a.out) + i * 3;
                o[0] = v.r; o[1] = v.g; o[2] = v.b;
            }
            if (in_y && x >= x0 && x < x1) {
                a.stats->hist_rgb[0][r8]++;
                a.stats->hist_rgb[1][g8]++;
                a.stats->hist_rgb[2][b8]++;
                if (linear_channel_white_clipped(lin.r) || linear_channel_white_clipped(lin.g) ||
                    linear_channel_white_clipped(lin.b)) total_wc++;
                if (linear_channel_black_clipped(lin.r) && linear_channel_black_clipped(lin.g) &&
                    linear_channel_black_clipped(lin.b)) total_bc++;
                const Lab lab = linear_srgb_to_lab(disp);
                a.stats->hist_L[lab_bin(lab.L)]++;
                r_all_a += lab.a; r_all_b += lab.b;
                if (lab.L >= 20.0f && lab.L <= 75.0f) { r_mid_a += lab.a; r_mid_b += lab.b; total_mid_n++; }
                if (lab.L >= 75.0f && lab.L <= 95.0f) { r_hi_a += lab.a; r_hi_b += lab.b; total_hi_n++; }
                if (lab.L >= 5.0f && lab.L <= 25.0f)  { r_sh_a += lab.a; r_sh_b += lab.b; total_sh_n++; }
            }
        }
        if (in_y) {
            mid_a += r_mid_a; mid_b += r_mid_b;
            hi_a += r_hi_a; hi_b += r_hi_b;
            sh_a += r_sh_a; sh_b += r_sh_b;
            all_a += r_all_a; all_b += r_all_b;
        }
    }
    const double tot = (double)crop.w * crop.h;
    if (tot > 0.0) {
        a.stats->white_clip = (float)((double)total_wc / tot * 100.0);
        a.stats->black_clip = (float)((double)total_bc / tot * 100.0);
        const double ma = total_mid_n > 0 ? mid_a / total_mid_n : all_a / tot;
        const double mb = total_mid_n > 0 ? mid_b / total_mid_n : all_b / tot;
        const double ha = total_hi_n > 0 ? hi_a / total_hi_n : ma;
        const double hb = total_hi_n > 0 ? hi_b / total_hi_n : mb;
        const double sa = total_sh_n > 0 ? sh_a / total_sh_n : ma;
        const double sb = total_sh_n > 0 ? sh_b / total_sh_n : mb;
        a.stats->mid_a = (float)ma; a.stats->mid_b = (float)mb;
        a.stats->hi_a = (float)ha;  a.stats->hi_b = (float)hb;
        a.stats->sh_a = (float)sa;  a.stats->sh_b = (float)sb;
    }
}

void ref_highlight_clip(const HighlightClipArgs& a) {
    if (a.n <= 0) return;
    const bool use_view = (a.in_view != nullptr && a.in_view->valid());
    const InnerCrop crop = pass_crop(a.crop, a.width, a.height);
    const long long npx = (long long)crop.w * crop.h;
    if (npx <= 0) {
        std::memset(a.out, 0, (size_t)a.n * 5 * sizeof(float));
        if (a.black_out) std::memset(a.black_out, 0, (size_t)a.n * sizeof(float));
        return;
    }
    const int x0 = crop.x0, x1 = crop.x0 + crop.w;
    const int y0 = crop.y0, y1 = crop.y0 + crop.h;
    const float cr = a.ceil_lin[0], cg = a.ceil_lin[1], cb = a.ceil_lin[2];
    const bool count_black = a.black_out != nullptr;
    if (a.max_hist) std::memset(a.max_hist, 0, (size_t)a.n * kMaxHistBins * sizeof(uint64_t));

    for (int c = 0; c < a.n; ++c) {
        const float* m = a.matrices + (size_t)c * 9;
        uint64_t exc_r = 0, exc_g = 0, exc_b = 0, wc = 0, bk = 0;
        uint32_t hist_L[kLabBins] = {};
        for (int y = y0; y < y1; ++y) {
            for (int x = x0; x < x1; ++x) {
                uint16_t px_buf[3];
                const uint16_t* px = px_buf;
                if (use_view) a.in_view->sample(x, y, px_buf);
                else px = a.in + ((long long)y * a.width + x) * 3;
                const Rgb lin = convert_pixel_linear(a.cfg, m, px);
                if (lin.r >= cr) exc_r++;
                if (lin.g >= cg) exc_g++;
                if (lin.b >= cb) exc_b++;
                if (linear_channel_white_clipped(lin.r) || linear_channel_white_clipped(lin.g) ||
                    linear_channel_white_clipped(lin.b)) wc++;
                if (count_black && (linear_channel_black_clipped(lin.r) || linear_channel_black_clipped(lin.g) ||
                                    linear_channel_black_clipped(lin.b))) bk++;
                const float L = linear_srgb_to_L(to_display(a.cfg, lin));
                hist_L[lab_bin(L)]++;
                if (a.max_hist) {
                    const float mc = std::max(lin.r, std::max(lin.g, lin.b));
                    a.max_hist[(size_t)c * kMaxHistBins + max_hist_bin(mc)]++;
                }
            }
        }
        const double tot = (double)npx;
        float* o = a.out + (size_t)c * 5;
        o[0] = (float)((double)exc_r / tot * 100.0);
        o[1] = (float)((double)exc_g / tot * 100.0);
        o[2] = (float)((double)exc_b / tot * 100.0);
        o[3] = (float)((double)wc / tot * 100.0);
        o[4] = (float)ref_percentile_from_hist_L(hist_L, tot, 0.50);
        if (count_black) a.black_out[c] = (float)((double)bk / tot * 100.0);
    }
}

struct SyntheticProfile {
    std::vector<float> in_trc[3];
    std::vector<float> out_trc[3];
    std::vector<float> clut;
    ProfileData pd{};

    void build(Rng& rng, bool has_prof, int in_sz, int out_sz, int d0, int d1, int d2) {
        pd = ProfileData{};
        pd.has_profile = has_prof ? 1 : 0;
        if (!has_prof) return;
        for (int c = 0; c < 3; ++c) {
            if (in_sz > 0) {
                in_trc[c].resize(in_sz);
                for (int i = 0; i < in_sz; ++i) {
                    const float t = in_sz == 1 ? 0.5f : (float)i / (float)(in_sz - 1);
                    in_trc[c][i] = std::pow(t, 0.7f + 0.25f * c) + rng.next_f(-0.02f, 0.02f);
                }
                pd.in_trc[c] = in_trc[c].data();
                pd.in_trc_size[c] = in_sz;
            }
            if (out_sz > 0) {
                out_trc[c].resize(out_sz);
                for (int i = 0; i < out_sz; ++i) {
                    const float t = out_sz == 1 ? 0.4f : (float)i / (float)(out_sz - 1);
                    out_trc[c][i] = std::pow(t, 0.9f + 0.1f * c);
                }
                pd.out_trc[c] = out_trc[c].data();
                pd.out_trc_size[c] = out_sz;
            }
        }
        pd.has_matrix = 1;
        for (int i = 0; i < 9; ++i) pd.matrix[i] = (i % 4 == 0 ? 0.85f : 0.06f) + rng.next_f(-0.15f, 0.15f);
        for (int i = 0; i < 3; ++i) pd.offset[i] = rng.next_f(-0.08f, 0.08f);
        if (d0 > 0 && d1 > 0 && d2 > 0) {
            pd.clut_dim[0] = d0;
            pd.clut_dim[1] = d1;
            pd.clut_dim[2] = d2;
            clut.resize((size_t)d0 * d1 * d2 * 3);
            for (int r = 0; r < d0; ++r) {
                for (int g = 0; g < d1; ++g) {
                    for (int b = 0; b < d2; ++b) {
                        const size_t idx = ((size_t)r * d1 * d2 + (size_t)g * d2 + b) * 3;
                        const float fr = d0 > 1 ? (float)r / (d0 - 1) : 0.5f;
                        const float fg = d1 > 1 ? (float)g / (d1 - 1) : 0.5f;
                        const float fb = d2 > 1 ? (float)b / (d2 - 1) : 0.5f;
                        clut[idx + 0] = 0.55f * fr + 0.15f * fg + 0.08f * fb + rng.next_f(-0.04f, 0.04f);
                        clut[idx + 1] = 0.10f * fr + 0.60f * fg + 0.08f * fb + rng.next_f(-0.04f, 0.04f);
                        clut[idx + 2] = 0.05f * fr + 0.12f * fg + 0.58f * fb + rng.next_f(-0.04f, 0.04f);
                    }
                }
            }
            pd.clut = clut.data();
        }
    }
};

std::vector<float> make_synthetic_tone_lut() {
    std::vector<float> lut(257);
    for (int i = 0; i <= 256; ++i) {
        const double t = (double)i / 256.0;
        const double y = t * t;
        lut[i] = (float)std::pow(y, 0.85);
    }
    return lut;
}

#if NEGICC_ROW_AVX2
__attribute__((noinline, target("avx2")))
void run_wide_row_avx2(const PipelineConfig& cfg, const WideOutput& wide, const PowerCodes& tbl,
                       const float* mat, const uint16_t* in, int out_ch, int np, uint16_t* out) {
    alignas(32) uint16_t ur[kRowChunk], ug[kRowChunk], ub[kRowChunk];
    alignas(32) float r[kRowChunk], g[kRowChunk], b[kRowChunk];
    row_load(in, out_ch, np, ur, ug, ub);
    row_convert_pcs(cfg, mat, ur, ug, ub, r, g, b, np);
    row_pcs_to_linear_unclamped(r, g, b, np);
    row_wide_tail(cfg, wide, tbl, r, g, b, np, out, out_ch);
}
#endif

void test_primitives_and_tables_sample() {
    // 1. row_max0, row_min1, row_clamp01 on special values including -0.0f, +0.0f, inf, NaN.
    const float specials[] = {
        -std::numeric_limits<float>::infinity(),
        -1e20f, -1.5f, -1e-30f, -0.0f, +0.0f, 1e-30f, 0.0031308f, 0.5f,
        std::nextafter(1.0f, 0.0f), 1.0f, std::nextafter(1.0f, 2.0f), 2.5f, 1e20f,
        std::numeric_limits<float>::infinity(), std::nanf(""), -std::nanf("")
    };
    const int ns = (int)(sizeof(specials) / sizeof(specials[0]));
    float a[kRowChunk], b[kRowChunk], c[kRowChunk];
    std::memcpy(a, specials, sizeof(specials));
    std::memcpy(b, specials, sizeof(specials));
    std::memcpy(c, specials, sizeof(specials));
    row_max0(a, ns);
    row_min1(b, ns);
    row_clamp01(c, ns);
    for (int i = 0; i < ns; ++i) {
        assert(float_bits_eq(a[i], fmaxf(0.0f, specials[i])));
        assert(float_bits_eq(b[i], fminf(1.0f, specials[i])));
        assert(float_bits_eq(c[i], clamp01(specials[i])));
    }

    // 2. row_round on tricky half-way and adjacent values.
    std::vector<float> rv = {
        0.0f, 0.25f, std::nextafter(0.5f, 0.0f), 0.5f, std::nextafter(0.5f, 1.0f),
        1.0f, std::nextafter(1.5f, 0.0f), 1.5f, std::nextafter(1.5f, 2.0f),
        254.5f, std::nextafter(254.5f, 0.0f), 255.0f,
        std::nextafter(65534.5f, 0.0f), 65534.5f, std::nextafter(65534.5f, 65535.0f),
        std::nextafter(65535.0f, 0.0f), 65535.0f, std::nextafter(65536.0f, 0.0f)
    };
    Rng rng(0x123456789abcdef0ull);
    while (rv.size() < 256) rv.push_back(rng.next_f(0.0f, 65535.9f));
    int ro[kRowChunk];
    row_round(rv.data(), ro, (int)rv.size());
    for (size_t i = 0; i < rv.size(); ++i) {
        assert(ro[i] == (int)roundf(rv[i]));
    }

    // 3. Guarded tables on a dense sample across their full ranges plus edge values.
    const SrgbCodes& srgb = srgb_codes();
    const LabBins& lab = lab_bins();
    const float edge_srgb[] = {-std::numeric_limits<float>::infinity(), -10.0f, -1.0f, -1e-20f, -0.0f, 0.0f, 1e-10f,
                               std::nextafter(0.0031308f, 0.0f), 0.0031308f, std::nextafter(0.0031308f, 1.0f),
                               0.1f, 0.5f, std::nextafter(1.0f, 0.0f), 1.0f, std::nextafter(1.0f, 2.0f), 10.0f,
                               std::numeric_limits<float>::infinity(), std::nanf(""), -std::nanf("")};
    const int n_edge_srgb = (int)(sizeof(edge_srgb) / sizeof(edge_srgb[0]));
    for (float x : edge_srgb) {
        const uint8_t want8 = quantize_u8(clamp01(srgb_encode(x)));
        const uint16_t want16 = quantize_u16(clamp01(srgb_encode(x)));
        assert(srgb.code_u8(x) == want8);
        assert(srgb.code_u16(x) == want16);
    }

    // Direct tests of row_encode_channel_codes<uint8_t/uint16_t> on < 0, > 1, NaN, +/-Inf for both encodings,
    // and row_encode_codes with out_ch == 4 verifying channel 3 preservation.
    for (int enc : {ENCODE_SRGB, ENCODE_SRGB_LINEAR}) {
        uint8_t ch8[kRowChunk];
        uint16_t ch16[kRowChunk];
        row_encode_channel_codes<uint8_t>(edge_srgb, n_edge_srgb, enc, ch8);
        row_encode_channel_codes<uint16_t>(edge_srgb, n_edge_srgb, enc, ch16);
        for (int i = 0; i < n_edge_srgb; ++i) {
            const Rgb we = encode_output({edge_srgb[i], 0.0f, 0.0f}, enc);
            assert(ch8[i] == quantize_u8(we.r));
            assert(ch16[i] == quantize_u16(we.r));
        }

        float gr[kRowChunk], gg[kRowChunk], gb[kRowChunk];
        for (int i = 0; i < n_edge_srgb; ++i) {
            gr[i] = edge_srgb[i];
            gg[i] = edge_srgb[(i + 5) % n_edge_srgb];
            gb[i] = edge_srgb[(i + 11) % n_edge_srgb];
        }
        uint8_t out8_4[kRowChunk * 4];
        uint16_t out16_4[kRowChunk * 4];
        std::memset(out8_4, 0x55, sizeof(out8_4));
        std::memset(out16_4, 0x55, sizeof(out16_4));
        for (int i = 0; i < n_edge_srgb; ++i) {
            out8_4[i * 4 + 3] = (uint8_t)(0xA0 + i);
            out16_4[i * 4 + 3] = (uint16_t)(0xBEE0 + i);
        }
        row_encode_codes<uint8_t>(gr, gg, gb, n_edge_srgb, enc, out8_4, 4);
        row_encode_codes<uint16_t>(gr, gg, gb, n_edge_srgb, enc, out16_4, 4);
        for (int i = 0; i < n_edge_srgb; ++i) {
            const Rgb we = encode_output({gr[i], gg[i], gb[i]}, enc);
            assert(out8_4[i * 4 + 0] == quantize_u8(we.r));
            assert(out8_4[i * 4 + 1] == quantize_u8(we.g));
            assert(out8_4[i * 4 + 2] == quantize_u8(we.b));
            assert(out8_4[i * 4 + 3] == (uint8_t)(0xA0 + i));
            assert(out16_4[i * 4 + 0] == quantize_u16(we.r));
            assert(out16_4[i * 4 + 1] == quantize_u16(we.g));
            assert(out16_4[i * 4 + 2] == quantize_u16(we.b));
            assert(out16_4[i * 4 + 3] == (uint16_t)(0xBEE0 + i));
        }
    }

    const uint32_t srgb_lo = float_to_bits(0.0031308f) + 1;
    const uint32_t srgb_hi = float_to_bits(1.0f);
    uint64_t u8_hits = 0, u16_hits = 0, srgb_n = 0;
    for (uint32_t u = srgb_lo; u < srgb_hi; u += 137) {
        const float x = bits_to_float(u);
        assert(srgb.code_u8(x) == quantize_u8(clamp01(srgb_encode(x))));
        assert(srgb.code_u16(x) == quantize_u16(clamp01(srgb_encode(x))));
        if (srgb.lookup_u8(x) >= 0) ++u8_hits;
        if (srgb.lookup_u16(x) >= 0) ++u16_hits;
        ++srgb_n;
    }
    assert(u8_hits * 10000 > srgb_n * 9990);   // >99.9%
    assert(u16_hits * 100 > srgb_n * 92);      // >92%

    const float edge_lab[] = {-1.0f, -0.0f, 0.0f, std::nextafter((float)kLabEpsilon, 0.0f), (float)kLabEpsilon,
                              std::nextafter((float)kLabEpsilon, 1.0f), std::nextafter(1.0f, 0.0f), 1.0f, 1.5f, 2.0f,
                              5.0f};
    for (float y : edge_lab) {
        const float L = (y > (float)kLabEpsilon) ? (116.0f * cbrtf(y) - 16.0f) : ((float)kLabKappa * y);
        assert(lab.bin(y) == lab_bin(L));
    }
    // Non-finite LabBins::bin inputs (avoid calling lab_bin on NaN/Inf where float-to-int cast is UB).
    assert(lab.bin(-std::numeric_limits<float>::infinity()) == 0);
    assert(lab.bin(std::numeric_limits<float>::infinity()) == kLabBins - 1);
    assert(lab.bin(std::nanf("")) == 0);
    assert(lab.bin(-std::nanf("")) == 0);

    const uint32_t lab_lo = float_to_bits((float)kLabEpsilon) + 1;
    const uint32_t lab_hi = float_to_bits(2.0f);
    uint64_t lab_hits = 0, lab_n = 0;
    for (uint32_t u = lab_lo; u < lab_hi; u += 131) {
        const float y = bits_to_float(u);
        const int want = lab_bin(116.0f * cbrtf(y) - 16.0f);
        assert(lab.bin(y) == want);
        if (lab.lookup(y) >= 0) ++lab_hits;
        ++lab_n;
    }
    assert(lab_hits * 1000 > lab_n * 990);     // >99%

    // 4. row_clut on tetrahedron tie boundaries (dr == dg, dg == db, dr == db, all equal) and dim == 1.
    {
        SyntheticProfile sp;
        sp.build(rng, true, 0, 0, 5, 5, 5);
        const float coords[][3] = {
            // All 6 strict orderings
            {0.35f, 0.30f, 0.27f}, {0.35f, 0.27f, 0.30f}, {0.30f, 0.27f, 0.35f},
            {0.30f, 0.35f, 0.27f}, {0.27f, 0.35f, 0.30f}, {0.27f, 0.30f, 0.35f},
            // Pairwise and triple ties inside cell (1,1,1) -> dr,dg,db in [0,1)
            {0.375f, 0.375f, 0.300f},  // dr == dg > db
            {0.375f, 0.375f, 0.450f},  // dr == dg < db
            {0.300f, 0.375f, 0.375f},  // dg == db > dr
            {0.450f, 0.375f, 0.375f},  // dg == db < dr
            {0.375f, 0.300f, 0.375f},  // dr == db > dg
            {0.375f, 0.450f, 0.375f},  // dr == db < dg
            {0.375f, 0.375f, 0.375f},  // dr == dg == db
            // Grid vertices and boundaries
            {0.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 1.0f}, {0.0f, 0.5f, 1.0f}, {1.0f, 0.0f, 0.5f},
            {0.5f, 1.0f, 0.0f}, {0.25f, 0.25f, 0.75f}, {0.75f, 0.25f, 0.25f},
        };
        const int nc = (int)(sizeof(coords) / sizeof(coords[0]));
        float cr[kRowChunk], cg[kRowChunk], cb[kRowChunk];
        for (int i = 0; i < nc; ++i) {
            cr[i] = coords[i][0];
            cg[i] = coords[i][1];
            cb[i] = coords[i][2];
        }
        row_clut(cr, cg, cb, nc, sp.clut.data(), 5, 5, 5);
        for (int i = 0; i < nc; ++i) {
            const Rgb w = interpolate_clut(coords[i][0], coords[i][1], coords[i][2], sp.clut.data(), 5, 5, 5);
            assert(float_bits_eq(cr[i], w.r) && float_bits_eq(cg[i], w.g) && float_bits_eq(cb[i], w.b));
        }

        const int dim1_shapes[][3] = {{1, 1, 1}, {1, 3, 5}, {5, 1, 3}, {3, 5, 1}};
        for (const auto& d : dim1_shapes) {
            SyntheticProfile sp1;
            sp1.build(rng, true, 0, 0, d[0], d[1], d[2]);
            for (int i = 0; i < nc; ++i) {
                cr[i] = coords[i][0];
                cg[i] = coords[i][1];
                cb[i] = coords[i][2];
            }
            row_clut(cr, cg, cb, nc, sp1.clut.data(), d[0], d[1], d[2]);
            for (int i = 0; i < nc; ++i) {
                const Rgb w = interpolate_clut(coords[i][0], coords[i][1], coords[i][2],
                                               sp1.clut.data(), d[0], d[1], d[2]);
                assert(float_bits_eq(cr[i], w.r) && float_bits_eq(cg[i], w.g) && float_bits_eq(cb[i], w.b));
            }
        }
    }

    // 5. row_load(const RgbView&, ...) on interleaved RGB views (!view.flat.gain && !view.g2_ptr).
    {
        const int vw = 37, vh = 19;
        std::vector<uint16_t> rgb3((size_t)vw * vh * 3);
        std::vector<uint16_t> rgb4((size_t)vw * vh * 4);
        for (size_t i = 0; i < rgb3.size(); ++i) rgb3[i] = rng.next_u16();
        for (size_t i = 0; i < rgb4.size(); ++i) rgb4[i] = rng.next_u16();
        const RgbView v3 = RgbView::from_interleaved_rgb(rgb3.data(), vw, vh, 3);
        const RgbView v4 = RgbView::from_interleaved_rgb(rgb4.data(), vw, vh, 4);
        const RgbView v4_rot = v4.crop_and_orient(2, 1, vw - 4, vh - 3, 90, true, false);
        const RgbView* views[] = {&v3, &v4, &v4_rot};
        for (const RgbView* vp : views) {
            assert(!vp->flat.gain && !vp->g2_ptr);
            for (int y = 0; y < vp->height; ++y) {
                uint16_t ur[kRowChunk], ug[kRowChunk], ub[kRowChunk];
                row_load(*vp, 0, y, vp->width, ur, ug, ub);
                for (int x = 0; x < vp->width; ++x) {
                    uint16_t px[3];
                    vp->sample(x, y, px);
                    assert(ur[x] == px[0] && ug[x] == px[1] && ub[x] == px[2]);
                }
            }
        }
    }

    // 6. PowerCodes and row_wide_tail vs convert_pixel_wide for every built-in wide output (LargeRGB 256/461,
    // ClayRGB 256/563), 3ch and 4ch preserving channel 3, plus fallback outside (0, PowerCodes::kMaxInvGamma].
    {
        const struct { const char* name; float inv_gamma; } wide_exps[] = {
            {"LargeRGB", (float)(256.0 / 461.0)},
            {"ClayRGB",  (float)(256.0 / 563.0)},
        };
        const float edge_p[] = {
            -std::numeric_limits<float>::infinity(), -1.0f, -0.0f, 0.0f, 1e-12f,
            std::nextafter(PowerCodes::kMinX, 0.0f), PowerCodes::kMinX, std::nextafter(PowerCodes::kMinX, 1.0f),
            1.48e-10f, 1e-8f, 1e-4f, 0.01f, 0.5f, std::nextafter(1.0f, 0.0f), 1.0f,
            std::nextafter(1.0f, 2.0f), 2.0f, std::numeric_limits<float>::infinity(), std::nanf(""), -std::nanf("")
        };
        const int nep = (int)(sizeof(edge_p) / sizeof(edge_p[0]));

        // Out-of-range exponents leave paras_u16 empty and match powf(clamp01(x), bad_ig) through fallback_u16.
        for (float bad_ig : {-1.0f, 0.0f, 5.0f, 7.0f, std::nanf("")}) {
            const auto ftbl = power_codes(bad_ig);
            assert(ftbl->paras_u16.empty());
            uint16_t fo[kRowChunk];
            row_encode_power_channel(edge_p, nep, *ftbl, fo);
            for (int i = 0; i < nep; ++i) {
                const float x = edge_p[i];
                const uint16_t want = quantize_u16(clamp01(powf(clamp01(x), bad_ig)));
                assert(ftbl->code_u16(x) == want);
                assert(fo[i] == want);
            }
        }

        SyntheticProfile sp;
        sp.build(rng, true, 65, 65, 9, 9, 9);
        const std::vector<float> tlut = make_synthetic_tone_lut();
        const float mat[9] = {1.55f, -0.25f, 0.05f, -0.15f, 1.45f, -0.05f, 0.05f, -0.20f, 1.60f};
        const float wm[9] = {0.529317f, 0.330092f, 0.140588f,
                             0.098368f, 0.873465f, 0.028169f,
                             0.016879f, 0.117663f, 0.865457f};

        for (const auto& we : wide_exps) {
            const auto ptbl = power_codes(we.inv_gamma);
            assert(!ptbl->paras_u16.empty());
            uint16_t po[kRowChunk];
            row_encode_power_channel(edge_p, nep, *ptbl, po);
            for (int i = 0; i < nep; ++i) {
                const float c = clamp01(edge_p[i]);
                const uint16_t want = quantize_u16(powf(c, we.inv_gamma));
                assert(ptbl->code_u16(edge_p[i]) == want);
                assert(po[i] == want);
            }

            // Dense sample across PowerCodes range.
            const uint32_t p_lo = float_to_bits(PowerCodes::kMinX) + 1;
            const uint32_t p_hi = float_to_bits(1.0f);
            uint64_t p_hits = 0, p_n = 0;
            for (uint32_t u = p_lo; u < p_hi; u += 541) {
                const float x = bits_to_float(u);
                assert(ptbl->code_u16(x) == quantize_u16(powf(x, we.inv_gamma)));
                if (ptbl->lookup_u16(x) >= 0) ++p_hits;
                ++p_n;
            }
            assert(p_hits * 100 > p_n * 92);

            // Full row_wide_tail vs convert_pixel_wide across profiles, shoulders, tone tables, and out_ch = 3/4.
            WideOutput wide{};
            std::memcpy(wide.m, wm, sizeof(wm));
            wide.inv_gamma = we.inv_gamma;

            for (int mode = 0; mode < 4; ++mode) {
                PipelineConfig cfg{};
                cfg.profile = sp.pd;
                cfg.knee = (mode & 1) ? 0.85f : 1.0f;
                cfg.encoding = ENCODE_SRGB;
                if (mode & 2) {
                    set_shoulder(cfg, 1.35f);
                    cfg.tone.lut = tlut.data();
                    cfg.tone.n = (int)tlut.size() - 1;
                }
                for (int out_ch : {3, 4}) {
                    const int np = 200;
                    std::vector<uint16_t> in((size_t)np * out_ch);
                    std::vector<uint16_t> out((size_t)np * out_ch, 0x5555);
                    for (int i = 0; i < np; ++i) {
                        in[(size_t)i * out_ch + 0] = i < 8 ? (uint16_t)(i * 9362) : rng.next_u16();
                        in[(size_t)i * out_ch + 1] = i < 8 ? (uint16_t)(65535 - i * 9362) : rng.next_u16();
                        in[(size_t)i * out_ch + 2] = rng.next_u16();
                        if (out_ch == 4) {
                            in[(size_t)i * out_ch + 3] = (uint16_t)(0xC000 + i);
                            out[(size_t)i * out_ch + 3] = (uint16_t)(0xBEE0 + i);
                        }
                    }
                    alignas(32) uint16_t ur[kRowChunk], ug[kRowChunk], ub[kRowChunk];
                    alignas(32) float r[kRowChunk], g[kRowChunk], b[kRowChunk];
                    row_load(in.data(), out_ch, np, ur, ug, ub);
                    row_convert_pcs(cfg, mat, ur, ug, ub, r, g, b, np);
                    row_pcs_to_linear_unclamped(r, g, b, np);
                    row_wide_tail(cfg, wide, *ptbl, r, g, b, np, out.data(), out_ch);
                    for (int i = 0; i < np; ++i) {
                        const Rgb wp = convert_pixel_wide(cfg, wide, mat, in.data() + (size_t)i * out_ch);
                        assert(out[(size_t)i * out_ch + 0] == quantize_u16(wp.r));
                        assert(out[(size_t)i * out_ch + 1] == quantize_u16(wp.g));
                        assert(out[(size_t)i * out_ch + 2] == quantize_u16(wp.b));
                        if (out_ch == 4) assert(out[(size_t)i * out_ch + 3] == (uint16_t)(0xBEE0 + i));
                    }
#if NEGICC_ROW_AVX2
                    if (row_kernel_use_avx2()) {
                        std::vector<uint16_t> out_avx((size_t)np * out_ch, 0x5555);
                        if (out_ch == 4) {
                            for (int i = 0; i < np; ++i) out_avx[(size_t)i * out_ch + 3] = (uint16_t)(0xBEE0 + i);
                        }
                        run_wide_row_avx2(cfg, wide, *ptbl, mat, in.data(), out_ch, np, out_avx.data());
                        assert(out_avx == out);
                    }
#endif
                }
            }
        }
    }
}

// Tests every row function against color_chain.h on 2701 pipelines and 4,055,000+ pixels.
void test_row_pipelines() {
    Rng rng(0x9e3779b97f4a7c15ull);
    const int kChunkN = 256;
    const int kPipelines = 2701;
    const int kPixelsPerPipe = 1502;  // 2701 * 1502 = 4,056,902 pixels

    std::vector<uint16_t> buf((size_t)kPixelsPerPipe * 4);
    uint64_t total_pixels = 0;

    // Pre-build a pool of synthetic profiles with diverse TRC sizes and cLUT dimensions.
    const int trc_sizes[] = {0, 1, 2, 17, 257};
    const int clut_dims[][3] = {{0, 0, 0}, {2, 2, 2}, {5, 5, 5}, {5, 7, 9}};
    std::vector<SyntheticProfile> profs(16);
    for (size_t p = 0; p < profs.size(); ++p) {
        const bool has_p = (p != 0);
        const int in_sz = trc_sizes[p % 5];
        const int out_sz = trc_sizes[(p / 3) % 5];
        const auto& d = clut_dims[(p / 2) % 4];
        profs[p].build(rng, has_p, in_sz, out_sz, d[0], d[1], d[2]);
    }

    const float knees[] = {0.55f, 0.85f, 0.99f, 1.0f, 1.25f};
    const float sh_xhis[] = {1.0f, 1.03f, 1.33f, 2.2f};
    const float sh_ns[] = {2.0f, 8.0f};

    for (int pi = 0; pi < kPipelines; ++pi) {
        PipelineConfig cfg{};
        cfg.profile = profs[pi % profs.size()].pd;
        cfg.knee = knees[pi % 5];
        cfg.encoding = (pi % 3 == 0) ? ENCODE_SRGB_LINEAR : ENCODE_SRGB;
        set_shoulder(cfg, sh_xhis[(pi / 5) % 4], sh_ns[(pi / 20) % 2]);

        float m[9];
        for (int k = 0; k < 9; ++k) {
            m[k] = (k % 4 == 0 ? 1.2f : 0.0f) + rng.next_f(-0.45f, 0.85f);
        }

        const int ch = (pi % 4 == 0) ? 4 : 3;
        const int npix = kPixelsPerPipe;
        // Mix of edge values and random values.
        for (int i = 0; i < npix; ++i) {
            if (i < 16) {
                const uint16_t v = (i == 0) ? 0 : (i == 1 ? 1 : (i == 2 ? 65535 : (uint16_t)(i * 4095)));
                buf[(size_t)i * ch + 0] = v;
                buf[(size_t)i * ch + 1] = (uint16_t)(65535 - v);
                buf[(size_t)i * ch + 2] = (uint16_t)((v * 3) & 65535);
            } else {
                buf[(size_t)i * ch + 0] = rng.next_u16();
                buf[(size_t)i * ch + 1] = rng.next_u16();
                buf[(size_t)i * ch + 2] = rng.next_u16();
            }
            if (ch == 4) buf[(size_t)i * ch + 3] = 0xBEEF;
        }

        for (int x0 = 0; x0 < npix; x0 += kChunkN) {
            const int n = std::min(kChunkN, npix - x0);
            alignas(32) uint16_t ur[kRowChunk], ug[kRowChunk], ub[kRowChunk];
            alignas(32) float r[kRowChunk], g[kRowChunk], b[kRowChunk];
            alignas(32) float pr[kRowChunk], pg[kRowChunk], pb[kRowChunk];
            alignas(32) uint8_t out8[kRowChunk * 3];
            alignas(32) uint16_t out16[kRowChunk * 3];

            row_load(buf.data() + (size_t)x0 * ch, ch, n, ur, ug, ub);
            row_convert_pcs(cfg, m, ur, ug, ub, pr, pg, pb, n);

            // Check PCS and unclamped linear sRGB on a subset of pipelines; check full chain on every pixel.
            if (pi % 7 == 0) {
                float u_r[kRowChunk], u_g[kRowChunk], u_b[kRowChunk];
                std::memcpy(u_r, pr, (size_t)n * sizeof(float));
                std::memcpy(u_g, pg, (size_t)n * sizeof(float));
                std::memcpy(u_b, pb, (size_t)n * sizeof(float));
                row_pcs_to_linear_unclamped(u_r, u_g, u_b, n);
                for (int i = 0; i < n; ++i) {
                    const uint16_t* px = buf.data() + (size_t)(x0 + i) * ch;
                    const Rgb want_pcs = convert_pixel_pcs(cfg, m, px);
                    assert(float_bits_eq(pr[i], want_pcs.r) && float_bits_eq(pg[i], want_pcs.g) &&
                           float_bits_eq(pb[i], want_pcs.b));
                    const Rgb want_unc = pcs_to_linear_srgb_unclamped(want_pcs);
                    assert(float_bits_eq(u_r[i], want_unc.r) && float_bits_eq(u_g[i], want_unc.g) &&
                           float_bits_eq(u_b[i], want_unc.b));
                }
            }

            row_convert_linear(cfg, m, ur, ug, ub, r, g, b, n);
            row_to_display(cfg, r, g, b, n);
            row_encode_codes<uint8_t>(r, g, b, n, cfg.encoding, out8, 3);
            row_encode_codes<uint16_t>(r, g, b, n, cfg.encoding, out16, 3);

            for (int i = 0; i < n; ++i) {
                const uint16_t* px = buf.data() + (size_t)(x0 + i) * ch;
                const Rgb want_disp = convert_pixel_display(cfg, m, px);
                assert(float_bits_eq(r[i], want_disp.r) && float_bits_eq(g[i], want_disp.g) &&
                       float_bits_eq(b[i], want_disp.b));
                const Rgb want_enc = encode_output(want_disp, cfg.encoding);
                assert(out8[i * 3 + 0] == quantize_u8(want_enc.r));
                assert(out8[i * 3 + 1] == quantize_u8(want_enc.g));
                assert(out8[i * 3 + 2] == quantize_u8(want_enc.b));
                assert(out16[i * 3 + 0] == quantize_u16(want_enc.r));
                assert(out16[i * 3 + 1] == quantize_u16(want_enc.g));
                assert(out16[i * 3 + 2] == quantize_u16(want_enc.b));
            }
            total_pixels += (uint64_t)n;
        }
    }
    assert(total_pixels >= 4055000);
    std::printf("row_kernel pipelines: %d pipelines, %llu pixels bit-identical.\n",
                kPipelines, (unsigned long long)total_pixels);
}

// Tests cpu_render (144 renders) and cpu_highlight_clip (48 clip passes) against per-pixel references
// at 1, 2, 3 and 8 threads.
void test_passes() {
    Rng rng(0x517cc1b727220a95ull);
    const int orig_threads = omp_get_max_threads();

    SyntheticProfile prof;
    prof.build(rng, true, 65, 65, 9, 9, 9);
    const std::vector<float> tone_lut = make_synthetic_tone_lut();

    // Build test image buffers and views (including CFA half-size with g2_ptr and flat field).
    const int W = 283, H = 41;  // > kRowChunk and not a multiple of kRowChunk, n > 8192 so OMP triggers
    std::vector<uint16_t> rgb((size_t)W * H * 3);
    for (size_t i = 0; i < rgb.size(); ++i) rgb[i] = rng.next_u16();

    const int CW = W * 2, CH = H * 2, CPITCH = CW + 8;
    std::vector<uint16_t> cfa((size_t)CPITCH * CH);
    for (size_t i = 0; i < cfa.size(); ++i) cfa[i] = rng.next_u16();
    std::vector<float> gains(4 * 4 * 3, 1.0f);
    for (size_t i = 0; i < gains.size(); ++i) gains[i] = 0.85f + 0.02f * (float)(i % 13);
    FlatField ff(gains, 4, 4, 2, W, H, "rk_ff");
    auto tables = ff.tables(W, H, true);

    const RgbView view_plain = RgbView::from_cfa_half(cfa.data(), CPITCH, CW, CH, 0xB4B4B4B4u);
    const RgbView view_rot = view_plain.crop_and_orient(1, 1, W - 2, H - 2, 90, true, false);
    const RgbView view_flat =
        RgbView::from_cfa_half(cfa.data(), CPITCH, CW, CH, 0xB4B4B4B4u, nullptr, tables->host(), tables);

    const float mats[3 * 9] = {
        1.45f, -0.15f, 0.05f, -0.08f, 1.35f, -0.04f, 0.02f, -0.10f, 1.50f,
        2.10f, -0.20f, 0.00f, -0.10f, 1.95f, -0.10f, 0.00f, -0.15f, 2.05f,
        0.55f,  0.05f, 0.02f,  0.03f, 0.60f,  0.04f, 0.01f,  0.02f, 0.58f
    };

    const int thread_counts[] = {1, 2, 3, 8};
    const bool have_avx2 = row_kernel_use_avx2();
    const int n_modes = have_avx2 ? 2 : 1;

    // 144 renders per ISA mode: 4 thread counts x 36 cases (3 out_types x 2 stats x 2 inputs x 3 configs).
    int render_count = 0;
    int inplace_count = 0;
    int clip_count = 0;
    for (int isa = 0; isa < n_modes; ++isa) {
        row_kernel_avx2_override() = (isa == 1);
        for (int tc : thread_counts) {
            omp_set_num_threads(tc);
            for (int out_type = 0; out_type < 3; ++out_type) {
                for (int with_stats = 0; with_stats < 2; ++with_stats) {
                    for (int src_kind = 0; src_kind < 2; ++src_kind) {
                        for (int cfg_kind = 0; cfg_kind < 3; ++cfg_kind) {
                            PipelineConfig cfg{};
                            cfg.profile = prof.pd;
                            cfg.knee = cfg_kind == 0 ? 0.85f : 1.0f;
                            cfg.encoding = cfg_kind == 2 ? ENCODE_SRGB_LINEAR : ENCODE_SRGB;
                            if (cfg_kind == 1) {
                                set_shoulder(cfg, 1.35f);
                                cfg.tone.lut = tone_lut.data();
                                cfg.tone.n = (int)tone_lut.size() - 1;
                            }

                            const RgbView* vptr = nullptr;
                            int iw = W, ih = H;
                            if (src_kind == 1) {
                                vptr = (cfg_kind == 0) ? &view_plain : (cfg_kind == 1 ? &view_rot : &view_flat);
                                iw = vptr->width;
                                ih = vptr->height;
                            }

                            const size_t elem_sz = out_type == 1 ? 1 : (out_type == 0 ? 2 : 4);
                            std::vector<uint8_t> got_buf((size_t)iw * ih * 3 * elem_sz, 0xCD);
                            std::vector<uint8_t> ref_buf((size_t)iw * ih * 3 * elem_sz, 0xAB);
                            PositiveStats got_st{}, ref_st{};

                            RenderArgs a{};
                            a.in = vptr ? nullptr : rgb.data();
                            a.in_view = vptr;
                            a.width = iw;
                            a.height = ih;
                            a.matrix = mats + (cfg_kind % 3) * 9;
                            a.cfg = cfg;
                            a.out_type = out_type;
                            a.stats_crop = with_stats ? InnerCrop{3, 2, iw - 6, ih - 4} : InnerCrop{};

                            a.out = got_buf.data();
                            a.stats = with_stats ? &got_st : nullptr;
                            cpu_render(a);

                            a.out = ref_buf.data();
                            a.stats = with_stats ? &ref_st : nullptr;
                            ref_render(a);

                            assert(got_buf == ref_buf);
                            if (with_stats) {
                                assert(std::memcmp(&got_st, &ref_st, sizeof(PositiveStats)) == 0);
                            }
                            ++render_count;
                        }
                    }
                }
            }
        }

        // 24 in-place renders per ISA mode (a.out == a.in, out_type == 0): 4 thread counts x 2 stats x 3 configs.
        for (int tc : thread_counts) {
            omp_set_num_threads(tc);
            for (int with_stats = 0; with_stats < 2; ++with_stats) {
                for (int cfg_kind = 0; cfg_kind < 3; ++cfg_kind) {
                    PipelineConfig cfg{};
                    cfg.profile = prof.pd;
                    cfg.knee = cfg_kind == 0 ? 0.85f : 1.0f;
                    cfg.encoding = cfg_kind == 2 ? ENCODE_SRGB_LINEAR : ENCODE_SRGB;
                    if (cfg_kind == 1) {
                        set_shoulder(cfg, 1.35f);
                        cfg.tone.lut = tone_lut.data();
                        cfg.tone.n = (int)tone_lut.size() - 1;
                    }
                    std::vector<uint16_t> inplace_buf = rgb;
                    std::vector<uint16_t> ref_buf(rgb.size(), 0xABCD);
                    PositiveStats got_st{}, ref_st{};

                    RenderArgs a{};
                    a.in = inplace_buf.data();
                    a.out = inplace_buf.data();
                    a.width = W;
                    a.height = H;
                    a.matrix = mats + (cfg_kind % 3) * 9;
                    a.cfg = cfg;
                    a.out_type = 0;
                    a.stats_crop = with_stats ? InnerCrop{3, 2, W - 6, H - 4} : InnerCrop{};
                    a.stats = with_stats ? &got_st : nullptr;
                    cpu_render(a);

                    a.in = rgb.data();
                    a.out = ref_buf.data();
                    a.stats = with_stats ? &ref_st : nullptr;
                    ref_render(a);

                    assert(inplace_buf == ref_buf);
                    if (with_stats) assert(std::memcmp(&got_st, &ref_st, sizeof(PositiveStats)) == 0);
                    ++inplace_count;
                }
            }
        }

        // 48 clip passes per ISA mode: 4 thread counts x 12 cases (3 inputs x 2 shoulder/hist x 2 black/crop).
        for (int tc : thread_counts) {
            omp_set_num_threads(tc);
            for (int src_kind = 0; src_kind < 3; ++src_kind) {
                for (int mode = 0; mode < 2; ++mode) {
                    for (int blk = 0; blk < 2; ++blk) {
                        PipelineConfig cfg{};
                        cfg.profile = prof.pd;
                        cfg.knee = 0.85f;
                        cfg.encoding = ENCODE_SRGB;
                        if (mode == 1) set_shoulder(cfg, 1.35f);

                        const RgbView* vptr = src_kind == 0 ? nullptr : (src_kind == 1 ? &view_plain : &view_flat);
                        const int iw = vptr ? vptr->width : W;
                        const int ih = vptr ? vptr->height : H;
                        const int nc = 3;

                        std::vector<float> got_out(nc * 5, -1.0f), ref_out(nc * 5, -2.0f);
                        std::vector<float> got_blk(nc, -1.0f), ref_blk(nc, -2.0f);
                        std::vector<uint64_t> got_mh((size_t)nc * kMaxHistBins, 7), ref_mh((size_t)nc * kMaxHistBins, 9);

                        HighlightClipArgs ha{};
                        ha.in = vptr ? nullptr : rgb.data();
                        ha.in_view = vptr;
                        ha.width = iw;
                        ha.height = ih;
                        ha.crop = blk == 0 ? InnerCrop{5, 3, iw - 10, ih - 6} : InnerCrop{};
                        ha.matrices = mats;
                        ha.n = nc;
                        ha.cfg = cfg;
                        ha.ceil_lin[0] = 0.92f; ha.ceil_lin[1] = 0.95f; ha.ceil_lin[2] = 0.90f;

                        ha.out = got_out.data();
                        ha.max_hist = mode == 1 ? got_mh.data() : nullptr;
                        ha.black_out = blk == 1 ? got_blk.data() : nullptr;
                        cpu_highlight_clip(ha);

                        ha.out = ref_out.data();
                        ha.max_hist = mode == 1 ? ref_mh.data() : nullptr;
                        ha.black_out = blk == 1 ? ref_blk.data() : nullptr;
                        ref_highlight_clip(ha);

                        assert(std::memcmp(got_out.data(), ref_out.data(), got_out.size() * sizeof(float)) == 0);
                        if (mode == 1) assert(got_mh == ref_mh);
                        if (blk == 1) {
                            assert(std::memcmp(got_blk.data(), ref_blk.data(), got_blk.size() * sizeof(float)) == 0);
                        }
                        ++clip_count;
                    }
                }
            }
        }
    }
    row_kernel_avx2_override() = true;
    assert(render_count == 144 * n_modes);
    assert(inplace_count == 24 * n_modes);
    assert(clip_count == 48 * n_modes);
    omp_set_num_threads(orig_threads);
    std::printf("row_kernel passes: %d renders, %d in-place, %d clip passes ok (avx2=%d).\n",
                render_count, inplace_count, clip_count, have_avx2 ? 1 : 0);
}

void test_exhaustive() {
    const SrgbCodes& srgb = srgb_codes();
    const LabBins& lab = lab_bins();

    // 1. SrgbCodes and row_encode_channel_codes<uint8_t/uint16_t> over every float in (0.0031308f, 1.0f).
    const uint32_t srgb_lo = float_to_bits(0.0031308f) + 1;
    const uint32_t srgb_hi = float_to_bits(1.0f);
    const uint64_t srgb_tot = (uint64_t)(srgb_hi - srgb_lo);
    const uint64_t srgb_chunks = (srgb_tot + kRowChunk - 1) / kRowChunk;
    uint64_t srgb_bad = 0, u8_hits = 0, u16_hits = 0;
    double srgb_max_err = 0.0;
    #pragma omp parallel for schedule(static) reduction(+:srgb_bad,u8_hits,u16_hits) reduction(max:srgb_max_err)
    for (uint64_t ci = 0; ci < srgb_chunks; ++ci) {
        const uint32_t u0 = srgb_lo + (uint32_t)(ci * kRowChunk);
        const int len = (int)std::min<uint64_t>(kRowChunk, (uint64_t)(srgb_hi - u0));
        alignas(32) float xs[kRowChunk];
        alignas(32) uint8_t c8[kRowChunk], lin8[kRowChunk];
        alignas(32) uint16_t c16[kRowChunk], lin16[kRowChunk];
        for (int i = 0; i < len; ++i) xs[i] = bits_to_float(u0 + (uint32_t)i);
        row_encode_channel_codes<uint8_t>(xs, len, ENCODE_SRGB, c8);
        row_encode_channel_codes<uint16_t>(xs, len, ENCODE_SRGB, c16);
        row_encode_channel_codes<uint8_t>(xs, len, ENCODE_SRGB_LINEAR, lin8);
        row_encode_channel_codes<uint16_t>(xs, len, ENCODE_SRGB_LINEAR, lin16);
        for (int i = 0; i < len; ++i) {
            const uint32_t u = u0 + (uint32_t)i;
            const float x = xs[i];
            const float ref_f = clamp01(srgb_encode(x));
            const uint8_t w8 = quantize_u8(ref_f);
            const uint16_t w16 = quantize_u16(ref_f);
            const int l8 = srgb.lookup_u8(x);
            const int l16 = srgb.lookup_u16(x);
            if (l8 >= 0) ++u8_hits;
            if (l16 >= 0) ++u16_hits;
            if (srgb.code_u8(x) != w8 || srgb.code_u16(x) != w16) ++srgb_bad;
            if (c8[i] != w8 || c16[i] != w16) ++srgb_bad;
            if (lin8[i] != quantize_u8(x) || lin16[i] != quantize_u16(x)) ++srgb_bad;
            if (x < 0.999f && (w16 == 0 || w16 == 65535)) ++srgb_bad;
            const double err = std::fabs(srgb.table.eval_double(x, u) - (double)ref_f);
            if (err > srgb_max_err) srgb_max_err = err;
        }
    }
    std::printf("exhaustive SrgbCodes + row_encode_channel_codes: %llu floats, mismatches %llu, max_err %.3e, u8_hit %.4f%%, u16_hit %.2f%%\n",
                (unsigned long long)srgb_tot, (unsigned long long)srgb_bad, srgb_max_err,
                100.0 * (double)u8_hits / (double)srgb_tot, 100.0 * (double)u16_hits / (double)srgb_tot);
    assert(srgb_bad == 0);

    // 2. LabBins over every float in ((float)kLabEpsilon, 2.0f).
    const uint32_t lab_lo = float_to_bits((float)kLabEpsilon) + 1;
    const uint32_t lab_hi = float_to_bits(2.0f);
    uint64_t lab_bad = 0, lab_hits = 0;
    double lab_max_err = 0.0;
    #pragma omp parallel for schedule(static) reduction(+:lab_bad,lab_hits) reduction(max:lab_max_err)
    for (uint32_t u = lab_lo; u < lab_hi; ++u) {
        const float y = bits_to_float(u);
        const float L = 116.0f * cbrtf(y) - 16.0f;
        const int want = lab_bin(L);
        const int lk = lab.lookup(y);
        if (lk >= 0) ++lab_hits;
        if (lab.bin(y) != want) ++lab_bad;
        const double err = std::fabs(lab.table.eval_double(y, u) - (double)(L * (kLabBins / 100.0f)));
        if (err > lab_max_err) lab_max_err = err;
    }
    const uint64_t lab_tot = (uint64_t)(lab_hi - lab_lo);
    std::printf("exhaustive LabBins:   %llu floats, mismatches %llu, max_err %.3e bins, hit %.4f%%\n",
                (unsigned long long)lab_tot, (unsigned long long)lab_bad, lab_max_err,
                100.0 * (double)lab_hits / (double)lab_tot);
    assert(lab_bad == 0);

    // 3. row_round over every float in [0.0f, 65536.0f).
    const uint32_t rnd_lo = float_to_bits(0.0f);
    const uint32_t rnd_hi = float_to_bits(65536.0f);
    uint64_t rnd_bad = 0;
    #pragma omp parallel for schedule(static) reduction(+:rnd_bad)
    for (uint32_t u = rnd_lo; u < rnd_hi; ++u) {
        const float x = bits_to_float(u);
        if (round_nonneg(x) != (int)roundf(x)) ++rnd_bad;
    }
    const uint64_t rnd_tot = (uint64_t)(rnd_hi - rnd_lo);
    std::printf("exhaustive row_round: %llu floats, mismatches %llu\n",
                (unsigned long long)rnd_tot, (unsigned long long)rnd_bad);
    assert(rnd_bad == 0);

    // 4. PowerCodes and row_encode_power_channel over every float in (PowerCodes::kMinX, 1.0f) for every built-in
    // wide output exponent.
    const struct { const char* name; float inv_gamma; } wide_exps[] = {
        {"LargeRGB 256/461", (float)(256.0 / 461.0)},
        {"ClayRGB 256/563",  (float)(256.0 / 563.0)},
    };
    const uint32_t pwr_lo = float_to_bits(PowerCodes::kMinX) + 1;
    const uint32_t pwr_hi = float_to_bits(1.0f);
    const uint64_t pwr_tot = (uint64_t)(pwr_hi - pwr_lo);
    const uint64_t pwr_chunks = (pwr_tot + kRowChunk - 1) / kRowChunk;
    for (const auto& we : wide_exps) {
        const auto pwr = power_codes(we.inv_gamma);
        uint64_t pwr_bad = 0, pwr_hits = 0;
        double pwr_max_err = 0.0;
        #pragma omp parallel for schedule(static) reduction(+:pwr_bad,pwr_hits) reduction(max:pwr_max_err)
        for (uint64_t ci = 0; ci < pwr_chunks; ++ci) {
            const uint32_t u0 = pwr_lo + (uint32_t)(ci * kRowChunk);
            const int len = (int)std::min<uint64_t>(kRowChunk, (uint64_t)(pwr_hi - u0));
            alignas(32) float xs[kRowChunk];
            alignas(32) uint16_t c16[kRowChunk];
            for (int i = 0; i < len; ++i) xs[i] = bits_to_float(u0 + (uint32_t)i);
            row_encode_power_channel(xs, len, *pwr, c16);
            for (int i = 0; i < len; ++i) {
                const uint32_t u = u0 + (uint32_t)i;
                const float x = xs[i];
                const float ref_f = powf(x, we.inv_gamma);
                const uint16_t w16 = quantize_u16(ref_f);
                if (pwr->lookup_u16(x) >= 0) ++pwr_hits;
                if (pwr->code_u16(x) != w16 || c16[i] != w16) ++pwr_bad;
                const double err = std::fabs(pwr->table.eval_double(x, u) - (double)ref_f);
                if (err > pwr_max_err) pwr_max_err = err;
            }
        }
        std::printf("exhaustive PowerCodes + row_encode_power_channel (%s): %llu floats, mismatches %llu, max_err %.3e, hit %.2f%%\n",
                    we.name, (unsigned long long)pwr_tot, (unsigned long long)pwr_bad, pwr_max_err,
                    100.0 * (double)pwr_hits / (double)pwr_tot);
        assert(pwr_bad == 0);

        // Mixed out-of-table + in-table chunk (covers in_rng == false miss paths in both chunk encoders).
        alignas(32) float edge_xs[kRowChunk];
        const float special[] = {
            -1.0f, -0.0f, 0.0f, 1e-8f, 1e-6f, PowerCodes::kMinX, nextafterf(PowerCodes::kMinX, 1.0f),
            0.001f, 0.0031308f, nextafterf(0.0031308f, 1.0f), 0.25f, 0.5f, 0.9999f,
            nextafterf(1.0f, 0.0f), 1.0f, nextafterf(1.0f, 2.0f), 2.0f,
        };
        constexpr int kNumSpecial = (int)(sizeof(special) / sizeof(special[0]));
        for (int i = 0; i < kRowChunk; ++i) edge_xs[i] = special[i % kNumSpecial];
        alignas(32) uint8_t e8[kRowChunk], elin8[kRowChunk];
        alignas(32) uint16_t e16[kRowChunk], elin16[kRowChunk], epwr16[kRowChunk];
        row_encode_channel_codes<uint8_t>(edge_xs, kRowChunk, ENCODE_SRGB, e8);
        row_encode_channel_codes<uint16_t>(edge_xs, kRowChunk, ENCODE_SRGB, e16);
        row_encode_channel_codes<uint8_t>(edge_xs, kRowChunk, ENCODE_SRGB_LINEAR, elin8);
        row_encode_channel_codes<uint16_t>(edge_xs, kRowChunk, ENCODE_SRGB_LINEAR, elin16);
        row_encode_power_channel(edge_xs, kRowChunk, *pwr, epwr16);
        for (int i = 0; i < kRowChunk; ++i) {
            const float x = clamp01(edge_xs[i]);
            const float sf = clamp01(srgb_encode(x));
            assert(e8[i] == quantize_u8(sf));
            assert(e16[i] == quantize_u16(sf));
            assert(elin8[i] == quantize_u8(x));
            assert(elin16[i] == quantize_u16(x));
            const uint16_t want_p = (x <= 0.0f) ? 0 : (x >= 1.0f ? 65535 : quantize_u16(powf(x, we.inv_gamma)));
            assert(epwr16[i] == want_p);
        }
    }
}

void test_time() {
    omp_set_num_threads(1);
    Rng rng(0x1337cafe42ull);
    SyntheticProfile prof;
    prof.build(rng, true, 1024, 1024, 33, 33, 33);

    const int W = 2048, H = 1024;
    const size_t N = (size_t)W * H;
    std::vector<uint16_t> in(N * 3);
    for (size_t i = 0; i < in.size(); ++i) in[i] = rng.next_u16();
    std::vector<uint8_t> out8(N * 3);
    std::vector<uint16_t> out16(N * 3);

    PipelineConfig cfg{};
    cfg.profile = prof.pd;
    cfg.knee = 0.85f;
    cfg.encoding = ENCODE_SRGB;
    // Realistic scan matrix: most pixels below knee, as in a film negative scan.
    const float m[9] = {0.72f, -0.05f, 0.02f, -0.03f, 0.70f, -0.02f, 0.01f, -0.04f, 0.74f};

    RenderArgs a{};
    a.in = in.data();
    a.width = W;
    a.height = H;
    a.matrix = m;
    a.cfg = cfg;
    a.out_type = 1;
    a.out = out8.data();

    const bool have_avx2 = row_kernel_use_avx2();

    // Warm up tables.
    cpu_render(a);

    auto measure = [&](const char* label, auto fn) {
        const auto t0 = std::chrono::steady_clock::now();
        fn();
        const double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
        std::printf("%-32s %.2f ns/px\n", label, ns / (double)N);
    };

    measure("ref_render u8:", [&] { ref_render(a); });
    row_kernel_avx2_override() = false;
    measure("cpu_render u8 (base):", [&] { cpu_render(a); });
    if (have_avx2) {
        row_kernel_avx2_override() = true;
        measure("cpu_render u8 (avx2):", [&] { cpu_render(a); });
    }

    PositiveStats stats{};
    a.stats = &stats;
    a.stats_crop = InnerCrop{64, 32, W - 128, H - 64};
    measure("ref_render u8 + stats:", [&] { ref_render(a); });
    row_kernel_avx2_override() = false;
    measure("cpu_render u8 + stats (base):", [&] { cpu_render(a); });
    if (have_avx2) {
        row_kernel_avx2_override() = true;
        measure("cpu_render u8 + stats (avx2):", [&] { cpu_render(a); });
    }
    a.stats = nullptr;
    a.stats_crop = InnerCrop{};

    a.out_type = 0;
    a.out = out16.data();
    measure("ref_render u16:", [&] { ref_render(a); });
    row_kernel_avx2_override() = false;
    measure("cpu_render u16 (base):", [&] { cpu_render(a); });
    if (have_avx2) {
        row_kernel_avx2_override() = true;
        measure("cpu_render u16 (avx2):", [&] { cpu_render(a); });
    }

    a.stats = &stats;
    a.stats_crop = InnerCrop{64, 32, W - 128, H - 64};
    measure("ref_render u16 + stats:", [&] { ref_render(a); });
    row_kernel_avx2_override() = false;
    measure("cpu_render u16 + stats (base):", [&] { cpu_render(a); });
    if (have_avx2) {
        row_kernel_avx2_override() = true;
        measure("cpu_render u16 + stats (avx2):", [&] { cpu_render(a); });
    }
    a.stats = nullptr;
    a.stats_crop = InnerCrop{};

    float clip_out[5] = {};
    HighlightClipArgs ha{};
    ha.in = in.data();
    ha.width = W;
    ha.height = H;
    ha.matrices = m;
    ha.n = 1;
    ha.cfg = cfg;
    ha.out = clip_out;
    measure("ref_highlight_clip:", [&] { ref_highlight_clip(ha); });
    row_kernel_avx2_override() = false;
    measure("cpu_highlight_clip (base):", [&] { cpu_highlight_clip(ha); });
    if (have_avx2) {
        row_kernel_avx2_override() = true;
        measure("cpu_highlight_clip (avx2):", [&] { cpu_highlight_clip(ha); });
    }
    row_kernel_avx2_override() = true;

    // Per-stage breakdown on uniform [0.01, 0.99] linear values.
    std::vector<float> sr(N), sg(N), sb(N);
    for (size_t i = 0; i < N; ++i) {
        sr[i] = rng.next_f(0.01f, 0.99f);
        sg[i] = rng.next_f(0.01f, 0.99f);
        sb[i] = rng.next_f(0.01f, 0.99f);
    }
    measure("row_encode_codes u8:", [&] {
        for (size_t i = 0; i < N; i += kRowChunk) {
            const int len = (int)std::min<size_t>(kRowChunk, N - i);
            row_encode_codes<uint8_t>(sr.data() + i, sg.data() + i, sb.data() + i, len, ENCODE_SRGB, out8.data() + i * 3);
        }
    });
    measure("row_encode_codes u16:", [&] {
        for (size_t i = 0; i < N; i += kRowChunk) {
            const int len = (int)std::min<size_t>(kRowChunk, N - i);
            row_encode_codes<uint16_t>(sr.data() + i, sg.data() + i, sb.data() + i, len, ENCODE_SRGB, out16.data() + i * 3);
        }
    });
    const auto pwr = power_codes((float)(256.0 / 461.0));
    WideOutput wide{};
    const float wm[9] = {0.529317f, 0.330092f, 0.140588f,
                         0.098368f, 0.873465f, 0.028169f,
                         0.016879f, 0.117663f, 0.865457f};
    std::memcpy(wide.m, wm, sizeof(wm));
    wide.inv_gamma = (float)(256.0 / 461.0);
    measure("ref_wide u16:", [&] {
        for (size_t i = 0; i < N; ++i) {
            const Rgb v = convert_pixel_wide(cfg, wide, m, in.data() + i * 3);
            out16[i * 3 + 0] = quantize_u16(v.r);
            out16[i * 3 + 1] = quantize_u16(v.g);
            out16[i * 3 + 2] = quantize_u16(v.b);
        }
    });
    measure("row_wide u16:", [&] {
        alignas(32) uint16_t ur[kRowChunk], ug[kRowChunk], ub[kRowChunk];
        alignas(32) float r[kRowChunk], g[kRowChunk], b[kRowChunk];
        for (size_t i = 0; i < N; i += kRowChunk) {
            const int len = (int)std::min<size_t>(kRowChunk, N - i);
            row_load(in.data() + i * 3, 3, len, ur, ug, ub);
            row_convert_pcs(cfg, m, ur, ug, ub, r, g, b, len);
            row_pcs_to_linear_unclamped(r, g, b, len);
            row_wide_tail(cfg, wide, *pwr, r, g, b, len, out16.data() + i * 3, 3);
        }
    });
    measure("row_convert_linear:", [&] {
        alignas(32) uint16_t ur[kRowChunk], ug[kRowChunk], ub[kRowChunk];
        for (size_t i = 0; i < N; i += kRowChunk) {
            const int len = (int)std::min<size_t>(kRowChunk, N - i);
            row_load(in.data() + i * 3, 3, len, ur, ug, ub);
            row_convert_linear(cfg, m, ur, ug, ub, sr.data() + i, sg.data() + i, sb.data() + i, len);
        }
    });
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1) {
        const std::string mode = argv[1];
        if (mode == "exhaustive") {
            test_exhaustive();
            std::printf("row_kernel_test exhaustive: ok.\n");
            return 0;
        }
        if (mode == "passes") {
            test_passes();
            std::printf("row_kernel_test passes: ok.\n");
            return 0;
        }
        if (mode == "time") {
            test_time();
            return 0;
        }
        std::fprintf(stderr, "unknown mode: %s\n", mode.c_str());
        return 2;
    }
    test_primitives_and_tables_sample();
    test_row_pipelines();
    test_passes();
    std::printf("row_kernel_test: all assertions passed.\n");
    return 0;
}
