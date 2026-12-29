// The passes the search renders on the CPU (render_cpu.h): the preview render with its statistics, the intent loss,
// the highlight clip pass and the Lab statistics; and, in a build without CUDA, the stubs of the GPU passes
// (render_gpu.h).
#include "convert/render_cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "preprocess/gpu_common.h"
#include "convert/render_gpu.h"
#include "convert/row_kernel.h"

namespace negicc {

namespace {

double percentile_from_hist_L(const uint32_t* hist, double tot, double q) {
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

struct RowSums {
    double mid_a = 0, mid_b = 0;
    double hi_a = 0, hi_b = 0;
    double sh_a = 0, sh_b = 0;
    double all_a = 0, all_b = 0;
};

struct CandAccum {
    uint64_t exc_r = 0, exc_g = 0, exc_b = 0, wc = 0, bk = 0;
    uint32_t hist_L[kLabBins] = {};
};

NEGICC_ROW_INLINE void render_row_wide(const RenderArgs& a, bool use_view, const PowerCodes& ptable, int y) {
    alignas(32) uint16_t ur[kRowChunk], ug[kRowChunk], ub[kRowChunk];
    alignas(32) float r[kRowChunk], g[kRowChunk], b[kRowChunk];
    const size_t row_off = (size_t)y * (size_t)a.width * 3;
    uint16_t* row_out = static_cast<uint16_t*>(a.out) + row_off;
    for (int x0 = 0; x0 < a.width; x0 += kRowChunk) {
        const int len = std::min(kRowChunk, a.width - x0);
        if (use_view) {
            row_load(*a.in_view, x0, y, len, ur, ug, ub);
        } else {
            row_load(a.in + row_off + (size_t)x0 * 3, 3, len, ur, ug, ub);
        }
        row_convert_pcs(a.cfg, a.matrix, ur, ug, ub, r, g, b, len);
        row_pcs_to_linear_unclamped(r, g, b, len);
        row_wide_tail(a.cfg, *a.wide, ptable, r, g, b, len, row_out + (size_t)x0 * 3, 3);
    }
}

NEGICC_ROW_INLINE void render_row_nostats(const RenderArgs& a, bool use_view, bool tone, int y) {
    alignas(32) uint16_t ur[kRowChunk], ug[kRowChunk], ub[kRowChunk];
    alignas(32) float r[kRowChunk], g[kRowChunk], b[kRowChunk];
    const size_t row_off = (size_t)y * (size_t)a.width * 3;
    for (int x0 = 0; x0 < a.width; x0 += kRowChunk) {
        const int len = std::min(kRowChunk, a.width - x0);
        if (use_view) {
            row_load(*a.in_view, x0, y, len, ur, ug, ub);
        } else {
            row_load(a.in + row_off + (size_t)x0 * 3, 3, len, ur, ug, ub);
        }
        row_convert_linear(a.cfg, a.matrix, ur, ug, ub, r, g, b, len);
        row_to_display(a.cfg, r, g, b, len);
        if (tone) {
            for (int i = 0; i < len; ++i) {
                const Rgb tv = apply_tone(a.cfg.tone, Rgb{r[i], g[i], b[i]});
                r[i] = tv.r; g[i] = tv.g; b[i] = tv.b;
            }
        }
        if (a.out_type == 1) {
            row_encode_codes<uint8_t>(r, g, b, len, a.cfg.encoding,
                                      static_cast<uint8_t*>(a.out) + row_off + (size_t)x0 * 3, 3);
        } else if (a.out_type == 0) {
            row_encode_codes<uint16_t>(r, g, b, len, a.cfg.encoding,
                                       static_cast<uint16_t*>(a.out) + row_off + (size_t)x0 * 3, 3);
        } else {
            float* o = static_cast<float*>(a.out) + row_off + (size_t)x0 * 3;
            for (int i = 0; i < len; ++i) {
                const Rgb v = encode_output(Rgb{r[i], g[i], b[i]}, a.cfg.encoding);
                o[i * 3 + 0] = v.r; o[i * 3 + 1] = v.g; o[i * 3 + 2] = v.b;
            }
        }
    }
}

NEGICC_ROW_INLINE void render_row_stats(const RenderArgs& a, bool use_view, bool tone, int y,
                                        int x0_crop, int x1_crop, int y0_crop, int y1_crop,
                                        RowSums* row_sums,
                                        uint32_t loc_hist_rgb[3][256], uint32_t loc_hist_L[kLabBins],
                                        uint64_t& loc_wc, uint64_t& loc_bc,
                                        uint64_t& loc_mid_n, uint64_t& loc_hi_n, uint64_t& loc_sh_n) {
    alignas(32) uint16_t ur[kRowChunk], ug[kRowChunk], ub[kRowChunk];
    alignas(32) float lin_r[kRowChunk], lin_g[kRowChunk], lin_b[kRowChunk];
    alignas(32) float disp_r[kRowChunk], disp_g[kRowChunk], disp_b[kRowChunk];
    alignas(32) float tone_r[kRowChunk], tone_g[kRowChunk], tone_b[kRowChunk];
    alignas(32) uint8_t c8r[kRowChunk], c8g[kRowChunk], c8b[kRowChunk];

    const bool in_y = (y >= y0_crop && y < y1_crop);
    RowSums rsum{};
    const size_t row_off = (size_t)y * (size_t)a.width * 3;

    for (int x0 = 0; x0 < a.width; x0 += kRowChunk) {
        const int len = std::min(kRowChunk, a.width - x0);
        if (use_view) {
            row_load(*a.in_view, x0, y, len, ur, ug, ub);
        } else {
            row_load(a.in + row_off + (size_t)x0 * 3, 3, len, ur, ug, ub);
        }

        // Pre-shoulder linear sRGB (for clip rules).
        row_convert_linear(a.cfg, a.matrix, ur, ug, ub, lin_r, lin_g, lin_b, len);
        std::memcpy(disp_r, lin_r, (size_t)len * sizeof(float));
        std::memcpy(disp_g, lin_g, (size_t)len * sizeof(float));
        std::memcpy(disp_b, lin_b, (size_t)len * sizeof(float));

        // Post-shoulder display linear sRGB (for Lab).
        row_to_display(a.cfg, disp_r, disp_g, disp_b, len);

        // The picture and its RGB histogram go through the tone stage when cfg has one, as convert_pixel
        // applies it; the clip rules and the Lab statistics read the values before it.
        const float* er = disp_r;
        const float* eg = disp_g;
        const float* eb = disp_b;
        if (tone) {
            for (int i = 0; i < len; ++i) {
                const Rgb tv = apply_tone(a.cfg.tone, Rgb{disp_r[i], disp_g[i], disp_b[i]});
                tone_r[i] = tv.r; tone_g[i] = tv.g; tone_b[i] = tv.b;
            }
            er = tone_r; eg = tone_g; eb = tone_b;
        }

        const int ix_lo = in_y ? std::max(0, x0_crop - x0) : len;
        const int ix_hi = in_y ? std::min(len, x1_crop - x0) : 0;
        const bool need_u8 = (a.out_type == 1) || (ix_lo < ix_hi);

        if (a.out_type == 1) {
            row_encode_channel_codes<uint8_t>(er, len, a.cfg.encoding, c8r);
            row_encode_channel_codes<uint8_t>(eg, len, a.cfg.encoding, c8g);
            row_encode_channel_codes<uint8_t>(eb, len, a.cfg.encoding, c8b);
            uint8_t* o = static_cast<uint8_t*>(a.out) + row_off + (size_t)x0 * 3;
            for (int i = 0; i < len; ++i) {
                o[i * 3 + 0] = c8r[i]; o[i * 3 + 1] = c8g[i]; o[i * 3 + 2] = c8b[i];
            }
        } else if (a.out_type == 0) {
            row_encode_codes<uint16_t>(er, eg, eb, len, a.cfg.encoding,
                                       static_cast<uint16_t*>(a.out) + row_off + (size_t)x0 * 3, 3);
            if (need_u8) {
                row_encode_channel_codes<uint8_t>(er, len, a.cfg.encoding, c8r);
                row_encode_channel_codes<uint8_t>(eg, len, a.cfg.encoding, c8g);
                row_encode_channel_codes<uint8_t>(eb, len, a.cfg.encoding, c8b);
            }
        } else {
            float* o = static_cast<float*>(a.out) + row_off + (size_t)x0 * 3;
            for (int i = 0; i < len; ++i) {
                const Rgb v = encode_output(Rgb{er[i], eg[i], eb[i]}, a.cfg.encoding);
                o[i * 3 + 0] = v.r; o[i * 3 + 1] = v.g; o[i * 3 + 2] = v.b;
                if (need_u8) {
                    c8r[i] = quantize_u8(v.r);
                    c8g[i] = quantize_u8(v.g);
                    c8b[i] = quantize_u8(v.b);
                }
            }
        }

        for (int i = ix_lo; i < ix_hi; ++i) {
            loc_hist_rgb[0][c8r[i]]++;
            loc_hist_rgb[1][c8g[i]]++;
            loc_hist_rgb[2][c8b[i]]++;
            if (linear_channel_white_clipped(lin_r[i]) ||
                linear_channel_white_clipped(lin_g[i]) ||
                linear_channel_white_clipped(lin_b[i])) {
                loc_wc++;
            }
            if (linear_channel_black_clipped(lin_r[i]) &&
                linear_channel_black_clipped(lin_g[i]) &&
                linear_channel_black_clipped(lin_b[i])) {
                loc_bc++;
            }
            const Lab lab = linear_srgb_to_lab(Rgb{disp_r[i], disp_g[i], disp_b[i]});
            loc_hist_L[lab_bin(lab.L)]++;
            rsum.all_a += lab.a; rsum.all_b += lab.b;
            if (lab.L >= 20.0f && lab.L <= 75.0f) { rsum.mid_a += lab.a; rsum.mid_b += lab.b; loc_mid_n++; }
            if (lab.L >= 75.0f && lab.L <= 95.0f) { rsum.hi_a += lab.a; rsum.hi_b += lab.b; loc_hi_n++; }
            if (lab.L >= 5.0f && lab.L <= 25.0f)  { rsum.sh_a += lab.a; rsum.sh_b += lab.b; loc_sh_n++; }
        }
    }
    if (in_y) row_sums[y - y0_crop] = rsum;
}

NEGICC_ROW_INLINE void clip_row(const HighlightClipArgs& a, bool use_view, bool count_black,
                                const LabBins& lb, const float* m, int x0, int x1, int y,
                                CandAccum& acc, uint64_t* mh) {
    alignas(32) uint16_t ur[kRowChunk], ug[kRowChunk], ub[kRowChunk];
    alignas(32) float r[kRowChunk], g[kRowChunk], b[kRowChunk];
    alignas(32) float lum[kRowChunk];
    const float cr = a.ceil_lin[0], cg = a.ceil_lin[1], cb = a.ceil_lin[2];

    for (int x = x0; x < x1; x += kRowChunk) {
        const int len = std::min(kRowChunk, x1 - x);
        if (use_view) {
            row_load(*a.in_view, x, y, len, ur, ug, ub);
        } else {
            row_load(a.in + ((long long)y * a.width + x) * 3, 3, len, ur, ug, ub);
        }
        row_convert_linear(a.cfg, m, ur, ug, ub, r, g, b, len);

        int er = 0, eg = 0, eb = 0, wc = 0;
        for (int i = 0; i < len; ++i) {
            const float lr = r[i], lg = g[i], lbb = b[i];
            er += (int)(lr >= cr);
            eg += (int)(lg >= cg);
            eb += (int)(lbb >= cb);
            wc += ((int)linear_channel_white_clipped(lr) | (int)linear_channel_white_clipped(lg) |
                   (int)linear_channel_white_clipped(lbb));
        }
        acc.exc_r += (uint64_t)er;
        acc.exc_g += (uint64_t)eg;
        acc.exc_b += (uint64_t)eb;
        acc.wc += (uint64_t)wc;
        if (count_black) {
            int bk = 0;
            for (int i = 0; i < len; ++i) {
                bk += ((int)linear_channel_black_clipped(r[i]) |
                       (int)linear_channel_black_clipped(g[i]) |
                       (int)linear_channel_black_clipped(b[i]));
            }
            acc.bk += (uint64_t)bk;
        }

        if (mh) {
            for (int i = 0; i < len; ++i) {
                const float mc = std::max(r[i], std::max(g[i], b[i]));
                mh[max_hist_bin(mc)]++;
            }
        }

        row_to_display(a.cfg, r, g, b, len);
        for (int i = 0; i < len; ++i) {
            lum[i] = 0.212671f * r[i] + 0.715160f * g[i] + 0.072169f * b[i];
        }
        for (int i = 0; i < len; ++i) {
            acc.hist_L[lb.bin(lum[i])]++;
        }
    }
}

#if NEGICC_ROW_AVX2
__attribute__((noinline, target("avx2")))
void render_row_wide_avx2(const RenderArgs& a, bool use_view, const PowerCodes& ptable, int y) {
    render_row_wide(a, use_view, ptable, y);
}

__attribute__((noinline, target("avx2")))
void render_row_nostats_avx2(const RenderArgs& a, bool use_view, bool tone, int y) {
    render_row_nostats(a, use_view, tone, y);
}

__attribute__((noinline, target("avx2")))
void render_row_stats_avx2(const RenderArgs& a, bool use_view, bool tone, int y,
                           int x0_crop, int x1_crop, int y0_crop, int y1_crop,
                           RowSums* row_sums,
                           uint32_t loc_hist_rgb[3][256], uint32_t loc_hist_L[kLabBins],
                           uint64_t& loc_wc, uint64_t& loc_bc,
                           uint64_t& loc_mid_n, uint64_t& loc_hi_n, uint64_t& loc_sh_n) {
    render_row_stats(a, use_view, tone, y, x0_crop, x1_crop, y0_crop, y1_crop, row_sums,
                     loc_hist_rgb, loc_hist_L, loc_wc, loc_bc, loc_mid_n, loc_hi_n, loc_sh_n);
}

__attribute__((noinline, target("avx2")))
void clip_row_avx2(const HighlightClipArgs& a, bool use_view, bool count_black,
                   const LabBins& lb, const float* m, int x0, int x1, int y,
                   CandAccum& acc, uint64_t* mh) {
    clip_row(a, use_view, count_black, lb, m, x0, x1, y, acc, mh);
}
#endif

}  // namespace

// ---- CPU Render & Scoring Kernels --------------------------------------------------------------------------

void (*cpu_pass_hook)(int kind) = nullptr;

#ifndef NEGICC_USE_CUDA
// A build without CUDA: no device, and the GPU passes refuse (render_gpu.cu has them with USE_CUDA=1).
bool gpu_device_available() { return false; }
[[noreturn]] void no_cuda() { throw GpuError("this neg_process was built without CUDA (USE_CUDA=0)"); }
void* gpu_malloc(size_t) { no_cuda(); }
void gpu_free(void*) {}
void gpu_upload(void*, const void*, size_t) { no_cuda(); }
void gpu_download(void*, const void*, size_t) { no_cuda(); }
void gpu_render(const RenderArgs&) { no_cuda(); }
void gpu_highlight_clip(const HighlightClipArgs&) { no_cuda(); }
#endif

void cpu_render(const RenderArgs& a) {
    if (cpu_pass_hook) cpu_pass_hook(0);
    const long long n = (long long)a.width * a.height;
    const bool use_view = (a.in_view != nullptr && a.in_view->valid());
    const bool tone = a.cfg.encoding == ENCODE_SRGB && a.cfg.tone.lut && a.cfg.tone.n > 0;
#if NEGICC_ROW_AVX2
    const bool use_avx2 = row_kernel_use_avx2();
#endif

    if (a.wide) {
        if (a.out_type != 0 || a.stats)
            throw std::invalid_argument("the wide-gamut render writes 16-bit codes without statistics");
        if (a.width <= 0 || a.height <= 0) return;
        const auto ptable = power_codes(a.wide->inv_gamma);
        // Rows are independent and write 16-bit codes to their own slice. Uses the program's thread count with no cap
        // (static schedule over rows; byte-identical at 1, 2, 4 and 8 threads). TODO(#633): measure on many-core host
        // and Jetson Orin Nano.
        #pragma omp parallel for schedule(static) if (n > 8192)
        for (int y = 0; y < a.height; ++y) {
#if NEGICC_ROW_AVX2
            if (use_avx2) render_row_wide_avx2(a, use_view, *ptable, y);
            else render_row_wide(a, use_view, *ptable, y);
#else
            render_row_wide(a, use_view, *ptable, y);
#endif
        }
        return;
    }

    if (a.cfg.encoding == ENCODE_SRGB && a.out_type != 2) (void)srgb_codes();

    if (!a.stats) {
        if (a.width <= 0 || a.height <= 0) return;
        // Rows are independent and each chunk writes its own output slice. Uses the program's thread count with no
        // cap (static schedule over rows; byte-identical at 1, 2, 3, 4 and 8 threads, clean under TSan+Archer).
        // Measured on x86-64 (GCC 13.3 -O3, 1 thread, row_kernel_test time): render to 8-bit 186 -> 53 (SSE2) / 42
        // (AVX2) ns/px, to 16-bit 184 -> 64 (SSE2) / 60 (AVX2) ns/px. TODO(#633): measure scaling at 1, 8, 32, 96
        // and 192 threads on a many-core host and at 1, 4 and 6 threads on a Jetson Orin Nano, and verify USE_CUDA=1
        // builds and station parity gates.
        #pragma omp parallel for schedule(static) if (n > 8192)
        for (int y = 0; y < a.height; ++y) {
#if NEGICC_ROW_AVX2
            if (use_avx2) render_row_nostats_avx2(a, use_view, tone, y);
            else render_row_nostats(a, use_view, tone, y);
#else
            render_row_nostats(a, use_view, tone, y);
#endif
        }
        return;
    }

    *a.stats = PositiveStats{};
    if (a.cfg.encoding == ENCODE_SRGB) (void)srgb_codes();
    const InnerCrop crop = pass_crop(a.stats_crop, a.width, a.height);
    const int x0_crop = crop.x0, x1_crop = crop.x0 + crop.w;
    const int y0_crop = crop.y0, y1_crop = crop.y0 + crop.h;

    std::vector<RowSums> row_sums(std::max(0, crop.h));

    uint64_t total_white_clip = 0, total_black_clip = 0;
    uint64_t total_mid_n = 0, total_hi_n = 0, total_sh_n = 0;
    std::mutex merge_mtx;

    // Rows are independent, per-row Lab sums stay in pixel order and are reduced in row order below. Uses the
    // program's thread count with no cap (byte-identical at 1, 2, 3, 4 and 8 threads, clean under TSan+Archer).
    // Measured on x86-64 (GCC 13.3 -O3, 1 thread, row_kernel_test time): render to 8-bit 186 -> 53 (SSE2) / 42
    // (AVX2) ns/px, to 16-bit 184 -> 64 (SSE2) / 60 (AVX2) ns/px. TODO(#633): measure scaling at 1, 8, 32, 96 and
    // 192 threads on a many-core host and at 1, 4 and 6 threads on a Jetson Orin Nano.
    #pragma omp parallel if (n > 8192)
    {
        uint32_t loc_hist_rgb[3][256] = {};
        uint32_t loc_hist_L[kLabBins] = {};
        uint64_t loc_wc = 0, loc_bc = 0;
        uint64_t loc_mid_n = 0, loc_hi_n = 0, loc_sh_n = 0;

        #pragma omp for schedule(static)
        for (int y = 0; y < a.height; ++y) {
#if NEGICC_ROW_AVX2
            if (use_avx2) {
                render_row_stats_avx2(a, use_view, tone, y, x0_crop, x1_crop, y0_crop, y1_crop, row_sums.data(),
                                      loc_hist_rgb, loc_hist_L, loc_wc, loc_bc, loc_mid_n, loc_hi_n, loc_sh_n);
            } else {
                render_row_stats(a, use_view, tone, y, x0_crop, x1_crop, y0_crop, y1_crop, row_sums.data(),
                                 loc_hist_rgb, loc_hist_L, loc_wc, loc_bc, loc_mid_n, loc_hi_n, loc_sh_n);
            }
#else
            render_row_stats(a, use_view, tone, y, x0_crop, x1_crop, y0_crop, y1_crop, row_sums.data(),
                             loc_hist_rgb, loc_hist_L, loc_wc, loc_bc, loc_mid_n, loc_hi_n, loc_sh_n);
#endif
        }

        std::lock_guard<std::mutex> lock(merge_mtx);
        for (int c = 0; c < 3; ++c)
            for (int k = 0; k < 256; ++k) a.stats->hist_rgb[c][k] += loc_hist_rgb[c][k];
        for (int k = 0; k < kLabBins; ++k) a.stats->hist_L[k] += loc_hist_L[k];
        total_white_clip += loc_wc;
        total_black_clip += loc_bc;
        total_mid_n += loc_mid_n;
        total_hi_n += loc_hi_n;
        total_sh_n += loc_sh_n;
    }

    RowSums tot_sums{};
    for (const auto& r : row_sums) {
        tot_sums.mid_a += r.mid_a; tot_sums.mid_b += r.mid_b;
        tot_sums.hi_a += r.hi_a;   tot_sums.hi_b += r.hi_b;
        tot_sums.sh_a += r.sh_a;   tot_sums.sh_b += r.sh_b;
        tot_sums.all_a += r.all_a; tot_sums.all_b += r.all_b;
    }
    const double tot = (double)crop.w * crop.h;
    if (tot > 0.0) {
        a.stats->white_clip = (float)((double)total_white_clip / tot * 100.0);
        a.stats->black_clip = (float)((double)total_black_clip / tot * 100.0);
        const double ma = total_mid_n > 0 ? tot_sums.mid_a / total_mid_n : tot_sums.all_a / tot;
        const double mb = total_mid_n > 0 ? tot_sums.mid_b / total_mid_n : tot_sums.all_b / tot;
        const double ha = total_hi_n > 0 ? tot_sums.hi_a / total_hi_n : ma;
        const double hb = total_hi_n > 0 ? tot_sums.hi_b / total_hi_n : mb;
        const double sa = total_sh_n > 0 ? tot_sums.sh_a / total_sh_n : ma;
        const double sb = total_sh_n > 0 ? tot_sums.sh_b / total_sh_n : mb;
        a.stats->mid_a = (float)ma; a.stats->mid_b = (float)mb;
        a.stats->hi_a  = (float)ha; a.stats->hi_b  = (float)hb;
        a.stats->sh_a  = (float)sa; a.stats->sh_b  = (float)sb;
    }
}

void cpu_intent_loss(const IntentLossArgs& a) {
    const long long npx = (long long)a.width * a.height;
    const bool use_view = (a.in_view != nullptr && a.in_view->valid());
    #pragma omp parallel for schedule(dynamic)
    for (int c = 0; c < a.n; ++c) {
        const float* m = a.matrices + (size_t)c * 9;
        double sL = 0.0, sa = 0.0, sb = 0.0, clip = 0.0;
        for (long long i = 0; i < npx; ++i) {
            uint16_t px_buf[3];
            const uint16_t* px = a.in ? (a.in + i * 3) : nullptr;
            if (use_view) {
                a.in_view->sample((int)(i % a.width), (int)(i / a.width), px_buf);
                px = px_buf;
            }
            const Rgb lin = convert_pixel_linear(a.cfg, m, px);
            clip += linear_channel_white_clipped(lin.r) +
                    linear_channel_white_clipped(lin.g) +
                    linear_channel_white_clipped(lin.b);
            const Lab lab = linear_srgb_to_lab(to_display(a.cfg, lin));
            const float dL = (lab.L - a.mu[i * 3]) / a.sigma[i * 3];
            const float da = (lab.a - a.mu[i * 3 + 1]) / a.sigma[i * 3 + 1];
            const float db = (lab.b - a.mu[i * 3 + 2]) / a.sigma[i * 3 + 2];
            sL += dL * dL; sa += da * da; sb += db * db;
        }
        float* o = a.out + (size_t)c * 4;
        o[0] = (float)(sL / npx);
        o[1] = (float)(sa / npx);
        o[2] = (float)(sb / npx);
        o[3] = (float)(clip / (3.0 * npx) * 100.0);
    }
}

void cpu_highlight_clip(const HighlightClipArgs& a) {
    if (cpu_pass_hook) cpu_pass_hook(1);
    if (a.n <= 0) return;
    const bool use_view = (a.in_view != nullptr && a.in_view->valid());
    const InnerCrop crop = pass_crop(a.crop, a.width, a.height);
    const long long npx = (long long)crop.w * crop.h;
    if (npx <= 0) {
        std::memset(a.out, 0, (size_t)a.n * 5 * sizeof(float));
        if (a.black_out) std::memset(a.black_out, 0, (size_t)a.n * sizeof(float));
        return;
    }

    std::vector<CandAccum> totals(a.n);
    std::mutex merge_mtx;

    const int x0 = crop.x0, x1 = crop.x0 + crop.w;
    const int y0 = crop.y0, y1 = crop.y0 + crop.h;

    std::vector<uint64_t> total_max_hist;
    if (a.max_hist) total_max_hist.assign((size_t)a.n * kMaxHistBins, 0);
    const bool count_black = a.black_out != nullptr;
    const LabBins& lb = lab_bins();
#if NEGICC_ROW_AVX2
    const bool use_avx2 = row_kernel_use_avx2();
#endif

    // Every accumulation is an exact integer count, reduced across threads at the end. Uses the program's thread
    // count with no cap (byte-identical at 1, 2, 3, 4 and 8 threads, clean under TSan+Archer).
    // Measured on x86-64 (GCC 13.3 -O3, 1 thread, row_kernel_test time): clip pass 166 -> 39 (SSE2) / 29 (AVX2) ns/px.
    // TODO(#633): measure scaling at 1, 8, 32, 96 and 192 threads on a many-core host and at 1, 4 and 6 threads
    // on a Jetson Orin Nano.
    #pragma omp parallel
    {
        std::vector<CandAccum> local(a.n);
        std::vector<uint64_t> local_max_hist;
        if (a.max_hist) local_max_hist.assign((size_t)a.n * kMaxHistBins, 0);

        #pragma omp for collapse(2) schedule(static)
        for (int c = 0; c < a.n; ++c) {
            for (int y = y0; y < y1; ++y) {
                const float* m = a.matrices + (size_t)c * 9;
                CandAccum& acc = local[c];
                uint64_t* mh = a.max_hist ? (local_max_hist.data() + (size_t)c * kMaxHistBins) : nullptr;
#if NEGICC_ROW_AVX2
                if (use_avx2) clip_row_avx2(a, use_view, count_black, lb, m, x0, x1, y, acc, mh);
                else clip_row(a, use_view, count_black, lb, m, x0, x1, y, acc, mh);
#else
                clip_row(a, use_view, count_black, lb, m, x0, x1, y, acc, mh);
#endif
            }
        }
        std::lock_guard<std::mutex> lock(merge_mtx);
        for (int c = 0; c < a.n; ++c) {
            totals[c].exc_r += local[c].exc_r;
            totals[c].exc_g += local[c].exc_g;
            totals[c].exc_b += local[c].exc_b;
            totals[c].wc    += local[c].wc;
            totals[c].bk    += local[c].bk;
            for (int k = 0; k < kLabBins; ++k) totals[c].hist_L[k] += local[c].hist_L[k];
        }
        for (size_t k = 0; k < local_max_hist.size(); ++k) total_max_hist[k] += local_max_hist[k];
    }
    if (a.max_hist) std::memcpy(a.max_hist, total_max_hist.data(), total_max_hist.size() * sizeof(uint64_t));

    const double tot = (double)npx;
    for (int c = 0; c < a.n; ++c) {
        float* o = a.out + (size_t)c * 5;
        o[0] = (float)((double)totals[c].exc_r / tot * 100.0);
        o[1] = (float)((double)totals[c].exc_g / tot * 100.0);
        o[2] = (float)((double)totals[c].exc_b / tot * 100.0);
        o[3] = (float)((double)totals[c].wc    / tot * 100.0);
        o[4] = (float)percentile_from_hist_L(totals[c].hist_L, tot, 0.50);
        if (count_black) a.black_out[c] = (float)((double)totals[c].bk / tot * 100.0);
    }
}

void cpu_lab_stats(const LabStatsArgs& a) {
    const long long npx = (long long)a.width * a.height;
    const bool use_view = (a.in_view != nullptr && a.in_view->valid());
    #pragma omp parallel for schedule(dynamic)
    for (int c = 0; c < a.n; ++c) {
        const float* m = a.matrices + (size_t)c * 9;
        LabStatsRow& row = a.out[c];
        std::memset(&row, 0, sizeof(row));
        std::vector<long long> hist(kLabBins, 0);
        for (long long i = 0; i < npx; ++i) {
            uint16_t px_buf[3];
            const uint16_t* px = a.in ? (a.in + i * 3) : nullptr;
            if (use_view) {
                a.in_view->sample((int)(i % a.width), (int)(i / a.width), px_buf);
                px = px_buf;
            }
            const Rgb lin = convert_pixel_linear(a.cfg, m, px);
            if (linear_channel_white_clipped(lin.r) ||
                linear_channel_white_clipped(lin.g) ||
                linear_channel_white_clipped(lin.b)) row.white_clip += 1;
            if (linear_channel_black_clipped(lin.r) &&
                linear_channel_black_clipped(lin.g) &&
                linear_channel_black_clipped(lin.b)) row.black_clip += 1;
            const Lab lab = linear_srgb_to_lab(to_display(a.cfg, lin));
            hist[lab_bin(lab.L)]++;
            row.all_a += lab.a; row.all_b += lab.b;
            if (lab.L >= 20.0f && lab.L <= 75.0f) { row.mid_a += lab.a; row.mid_b += lab.b; row.mid_n += 1; }
            if (lab.L >= 75.0f && lab.L <= 95.0f) { row.hi_a += lab.a; row.hi_b += lab.b; row.hi_n += 1; }
            if (lab.L >= 5.0f && lab.L <= 25.0f) { row.sh_a += lab.a; row.sh_b += lab.b; row.sh_n += 1; }
        }
        for (int k = 0; k < kLabBins; ++k) row.hist[k] = (float)hist[k];
        row.total = (double)npx;
    }
}
}  // namespace negicc
