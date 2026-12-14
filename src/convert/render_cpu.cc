// The passes the search renders on the CPU (render_cpu.h): the preview render with its statistics, the intent loss,
// the highlight clip pass and the Lab statistics; and, in a build without CUDA, the stubs of the GPU passes
// (render_gpu.h).
#include "convert/render_cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "preprocess/gpu_common.h"
#include "convert/render_gpu.h"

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
    if (!a.stats) {
        if (!use_view) {
            #pragma omp parallel for schedule(static) if (n > 8192)
            for (long long i = 0; i < n; ++i) {
                const Rgb v = convert_pixel(a.cfg, a.matrix, a.in + i * 3);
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
        } else {
            #pragma omp parallel for schedule(static) if (n > 8192)
            for (int y = 0; y < a.height; ++y) {
                for (int x = 0; x < a.width; ++x) {
                    uint16_t px[3];
                    a.in_view->sample(x, y, px);
                    const Rgb v = convert_pixel(a.cfg, a.matrix, px);
                    const long long i = (long long)y * a.width + x;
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
        }
        return;
    }

    if (a.stats) *a.stats = PositiveStats{};
    const bool tone = a.cfg.encoding == ENCODE_SRGB && a.cfg.tone.lut && a.cfg.tone.n > 0;
    const InnerCrop crop = pass_crop(a.stats_crop, a.width, a.height);
    const int x0 = crop.x0, x1 = crop.x0 + crop.w;
    const int y0 = crop.y0, y1 = crop.y0 + crop.h;

    struct RowSums {
        double mid_a = 0, mid_b = 0;
        double hi_a = 0, hi_b = 0;
        double sh_a = 0, sh_b = 0;
        double all_a = 0, all_b = 0;
    };
    std::vector<RowSums> row_sums(std::max(0, crop.h));

    uint64_t total_white_clip = 0, total_black_clip = 0;
    uint64_t total_mid_n = 0, total_hi_n = 0, total_sh_n = 0;
    std::mutex merge_mtx;

    #pragma omp parallel if (n > 8192)
    {
        uint32_t loc_hist_rgb[3][256] = {};
        uint32_t loc_hist_L[kLabBins] = {};
        uint64_t loc_wc = 0, loc_bc = 0;
        uint64_t loc_mid_n = 0, loc_hi_n = 0, loc_sh_n = 0;

        #pragma omp for schedule(static)
        for (int y = 0; y < a.height; ++y) {
            const bool in_y = (y >= y0 && y < y1);
            RowSums rsum{};
            for (int x = 0; x < a.width; ++x) {
                const long long i = (long long)y * a.width + x;
                uint16_t px_buf[3];
                const uint16_t* px = px_buf;
                if (use_view) {
                    a.in_view->sample(x, y, px_buf);
                } else {
                    px = a.in + i * 3;
                }
                const Rgb lin = convert_pixel_linear(a.cfg, a.matrix, px);  // pre-shoulder: clip rules
                const Rgb disp = to_display(a.cfg, lin);                    // post-shoulder: Lab
                // The picture and its RGB histogram go through the tone stage when cfg has one, as convert_pixel
                // applies it; the clip rules and the Lab statistics read the values before it.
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
                    loc_hist_rgb[0][r8]++;
                    loc_hist_rgb[1][g8]++;
                    loc_hist_rgb[2][b8]++;
                    if (linear_channel_white_clipped(lin.r) ||
                        linear_channel_white_clipped(lin.g) ||
                        linear_channel_white_clipped(lin.b)) {
                        loc_wc++;
                    }
                    if (linear_channel_black_clipped(lin.r) &&
                        linear_channel_black_clipped(lin.g) &&
                        linear_channel_black_clipped(lin.b)) {
                        loc_bc++;
                    }
                    const Lab lab = linear_srgb_to_lab(disp);
                    loc_hist_L[lab_bin(lab.L)]++;
                    rsum.all_a += lab.a; rsum.all_b += lab.b;
                    if (lab.L >= 20.0f && lab.L <= 75.0f) { rsum.mid_a += lab.a; rsum.mid_b += lab.b; loc_mid_n++; }
                    if (lab.L >= 75.0f && lab.L <= 95.0f) { rsum.hi_a += lab.a; rsum.hi_b += lab.b; loc_hi_n++; }
                    if (lab.L >= 5.0f && lab.L <= 25.0f)  { rsum.sh_a += lab.a; rsum.sh_b += lab.b; loc_sh_n++; }
                }
            }
            if (in_y) row_sums[y - y0] = rsum;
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

    struct CandAccum {
        uint64_t exc_r = 0, exc_g = 0, exc_b = 0, wc = 0, bk = 0;
        uint32_t hist_L[kLabBins] = {};
    };
    std::vector<CandAccum> totals(a.n);
    std::mutex merge_mtx;

    const float cr = a.ceil_lin[0], cg = a.ceil_lin[1], cb = a.ceil_lin[2];
    const int x0 = crop.x0, x1 = crop.x0 + crop.w;
    const int y0 = crop.y0, y1 = crop.y0 + crop.h;

    std::vector<uint64_t> total_max_hist;
    if (a.max_hist) total_max_hist.assign((size_t)a.n * kMaxHistBins, 0);
    const bool count_black = a.black_out != nullptr;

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
                if (!use_view) {
                    const uint16_t* row = a.in + ((long long)y * a.width + x0) * 3;
                    for (int x = x0; x < x1; ++x, row += 3) {
                        const Rgb lin = convert_pixel_linear(a.cfg, m, row);
                        if (lin.r >= cr) acc.exc_r++;
                        if (lin.g >= cg) acc.exc_g++;
                        if (lin.b >= cb) acc.exc_b++;
                        if (linear_channel_white_clipped(lin.r) ||
                            linear_channel_white_clipped(lin.g) ||
                            linear_channel_white_clipped(lin.b)) {
                            acc.wc++;
                        }
                        if (count_black && (linear_channel_black_clipped(lin.r) ||
                                            linear_channel_black_clipped(lin.g) ||
                                            linear_channel_black_clipped(lin.b))) {
                            acc.bk++;
                        }
                        const float L = linear_srgb_to_L(to_display(a.cfg, lin));
                        acc.hist_L[lab_bin(L)]++;
                        if (a.max_hist) {
                            const float mc = std::max(lin.r, std::max(lin.g, lin.b));
                            local_max_hist[(size_t)c * kMaxHistBins + max_hist_bin(mc)]++;
                        }
                    }
                } else {
                    for (int x = x0; x < x1; ++x) {
                        uint16_t px[3];
                        a.in_view->sample(x, y, px);
                        const Rgb lin = convert_pixel_linear(a.cfg, m, px);
                        if (lin.r >= cr) acc.exc_r++;
                        if (lin.g >= cg) acc.exc_g++;
                        if (lin.b >= cb) acc.exc_b++;
                        if (linear_channel_white_clipped(lin.r) ||
                            linear_channel_white_clipped(lin.g) ||
                            linear_channel_white_clipped(lin.b)) {
                            acc.wc++;
                        }
                        if (count_black && (linear_channel_black_clipped(lin.r) ||
                                            linear_channel_black_clipped(lin.g) ||
                                            linear_channel_black_clipped(lin.b))) {
                            acc.bk++;
                        }
                        const float L = linear_srgb_to_L(to_display(a.cfg, lin));
                        acc.hist_L[lab_bin(L)]++;
                        if (a.max_hist) {
                            const float mc = std::max(lin.r, std::max(lin.g, lin.b));
                            local_max_hist[(size_t)c * kMaxHistBins + max_hist_bin(mc)]++;
                        }
                    }
                }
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
