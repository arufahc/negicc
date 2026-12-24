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

#include "search/tone_stage.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <iostream>
#include <memory>
#include <vector>

#include "common.h"
#include "convert/preview_renderer.h"
#include "convert/row_kernel.h"
#include "preprocess/rgb_view.h"
#include "profiles/profile_bundle.h"
#include "search/dinov3_engine.h"
#include "search/scene_search.h"
#include "search/search_common.h"

namespace negicc {

// ---- Stage 4, the tone stage (the tone stage part of negicc.h) ----
//
// One monotone L* curve applied in the conversion kernel (negicc.h apply_tone), holding the mid-tones. It
// takes the tone heads' predictions of the shadow level, highlight level and tonal range and the preview they were
// made on; the conversion solves the curve after the fit or the search (tone_plan), scales the highlight and range
// moves down where the curve would clip the export (tone_plan_for_image, on a sample through the kernel) and
// converts the image once with the curve's table (tone_table).
//
// The preview's L* (sRGB D65, in double precision, Y from the luminance row of linear sRGB D65 -> XYZ): the descriptors
// the curve is solved from. Only the small preview is measured this way; no output pixel goes through Lab.
// The sRGB curve is negicc.h's srgb_decode, in double; tone_lab_f and tone_lab_finv are CIE 1976 L*a*b*'s f
// and its inverse with the exact constants (CIE 15; ICC.1:2022 Annex A): break (6/29)^3 = 216/24389, slope 24389/27 /
// 116.
static inline double tone_lab_f(double t) {
    return t > negicc::kLabEpsilon ? std::cbrt(t) : (negicc::kLabKappa * t + 16.0) / 116.0;
}
static inline double tone_lab_finv(double t) {
    return t * t * t > negicc::kLabEpsilon ? t * t * t : (116.0 * t - 16.0) / negicc::kLabKappa;
}

// f(L) without the final clamp to 0..100.
static inline double tone_curve_L(double L, const ToneCurve& q) {
    double x = L / 100.0;
    x = x < 1e-5 ? 1e-5 : (x > 1 - 1e-5 ? 1 - 1e-5 : x);
    x = std::pow(x, q.gamma);
    const double xc = std::pow(x, q.contrast), yc = std::pow(1 - x, q.contrast);
    return q.black + (q.white - q.black) * xc / (xc + yc);
}

bool tone_curve_ok(const ToneCurve& q) {
    const double v[4] = {q.black, q.white, q.gamma, q.contrast};
    for (int i = 0; i < 4; ++i)
        if (!std::isfinite(v[i]) || v[i] < kToneLo[i] || v[i] > kToneHi[i]) return false;
    return true;
}

// The kernel's table: Y' = Y(f(L*(Y))), f clamped to 0..100, at Y = (i / kToneTableSize)^2.
std::vector<float> tone_table(const ToneCurve& q) {
    std::vector<float> lut(kToneTableSize + 1);
    for (int i = 0; i <= kToneTableSize; ++i) {
        const double t = (double)i / kToneTableSize;
        double L2 = tone_curve_L(116.0 * tone_lab_f(t * t) - 16.0, q);
        L2 = L2 < 0 ? 0 : (L2 > 100 ? 100 : L2);
        lut[i] = (float)tone_lab_finv((L2 + 16.0) / 116.0);
    }
    return lut;
}

ToneDescriptors tone_descriptors(const uint8_t* rgb, size_t n) {
    ToneDescriptors d;
    if (n == 0) return d;
    std::vector<double> L(n);
    // An 8-bit channel has 256 values: their sRGB decode is tabulated (the same doubles as decoding each pixel).
    double decode[256];
    for (int v = 0; v < 256; ++v) decode[v] = negicc::srgb_decode(v / 255.0);
    for (size_t i = 0; i < n; ++i) {
        // Y: the luminance row of negicc.h linear_srgb_to_lab (OpenCV's cvtColor RGB -> Lab matrix).
        const double Y = 0.212671 * decode[rgb[3 * i]] + 0.715160 * decode[rgb[3 * i + 1]] +
                         0.072169 * decode[rgb[3 * i + 2]];
        L[i] = 116.0 * tone_lab_f(Y) - 16.0;
    }
    // Only the ranks the seven percentiles read are put in place (each with its upper neighbour), in ascending order,
    // each selection within the part left unsorted by the one before: the values a full sort would leave there.
    static constexpr double kPct[7] = {2, 10, 25, 50, 75, 90, 98};
    size_t from = 0;
    for (double p : kPct) {
        const size_t i = (size_t)(p / 100.0 * (double)(n - 1));
        for (size_t k = i; k <= i + 1 && k < n; ++k) {
            if (k < from) continue;
            std::nth_element(L.begin() + (std::ptrdiff_t)from, L.begin() + (std::ptrdiff_t)k, L.end());
            from = k + 1;
        }
    }
    // Linear between ranks (Hyndman and Fan's 1996 definition 7, numpy's default).
    auto pct = [&](double p) {
        const double r = p / 100.0 * (double)(n - 1);
        const size_t i = (size_t)r;
        return i + 1 < n ? L[i] + (r - (double)i) * (L[i + 1] - L[i]) : L[n - 1];
    };
    d.L2 = pct(2);
    d.L10 = pct(10);
    d.L25 = pct(25);
    d.L50 = pct(50);
    d.L75 = pct(75);
    d.L90 = pct(90);
    d.L98 = pct(98);
    return d;
}

// highlight_share scales the highlight and range moves (1: as designed; less where they would clip, see above).
// shadow_share scales the shadow move (1: as designed; less where it would clip the black end).
static inline ToneTargets tone_targets(const ToneDescriptors& cur, double pred_L2, double pred_L98, double pred_range,
                                       double highlight_share = 1.0, double shadow_share = 1.0) {
    ToneTargets t;
    t.L2 = cur.L2 + shadow_share * kToneShadowMove * (pred_L2 - cur.L2);
    t.L98 = cur.L98 + highlight_share * kToneHighlightMove * (pred_L98 - cur.L98);
    t.L50 = cur.L50;
    t.range = cur.range() + highlight_share * kToneRangeMove * (pred_range - cur.range());
    return t;
}

// The curve (black, white, gamma, contrast) that brings cur to t: bounded least squares on the four target residuals
// and the identity prior, by Levenberg-Marquardt with the bounds held by projection (a parameter at a bound that the
// gradient pushes outward is held there). Returns the curve.
static inline ToneCurve tone_solve(const ToneDescriptors& cur, const ToneTargets& t) {
    auto curve_of = [](const double* q) {
        ToneCurve c;
        c.black = q[0];
        c.white = q[1];
        c.gamma = q[2];
        c.contrast = q[3];
        return c;
    };
    auto resid = [&](const double* q, double* r) {
        const ToneCurve c = curve_of(q);
        r[0] = tone_curve_L(cur.L2, c) - t.L2;
        r[1] = tone_curve_L(cur.L98, c) - t.L98;
        r[2] = tone_curve_L(cur.L50, c) - t.L50;
        r[3] = tone_curve_L(cur.L90, c) - tone_curve_L(cur.L10, c) - t.range;
        r[4] = kTonePrior * (q[0] / 5.0);
        r[5] = kTonePrior * ((q[1] - 100.0) / 5.0);
        r[6] = kTonePrior * (std::log(q[2]) / 0.1);
        r[7] = kTonePrior * (std::log(q[3]) / 0.1);
        {
            const double f98 = tone_curve_L(cur.L98, c);
            r[8] = kToneTopSlope * (tone_curve_L(100.0, c) - std::min(100.0, f98 + (100.0 - cur.L98)));
        }
    };
    // kR: the residuals r[0] to r[8]; kP: the curve's four numbers (black, white, gamma, contrast).
    constexpr int kR = 9, kP = 4;
    auto cost_of = [&](const double* q) {
        double r[kR];
        resid(q, r);
        double s = 0.0;
        for (double v : r) s += v * v;
        return s;
    };
    double best_q[kP] = {0.0, 100.0, 1.0, 1.0}, best_cost = INFINITY;
    for (double white0 : kToneWhiteStarts) {
    double q[kP] = {0.0, white0, 1.0, 1.0};
    double cost = cost_of(q), lambda = 1e-3;
    for (int iter = 0; iter < 200; ++iter) {
        double r[kR], J[kR][kP];
        resid(q, r);
        for (int j = 0; j < kP; ++j) {  // central differences, kept inside the bounds
            const double h = 1e-6 * std::max(1.0, std::fabs(q[j]));
            double qp[kP], qm[kP], rp[kR], rm[kR];
            std::copy(q, q + kP, qp);
            std::copy(q, q + kP, qm);
            qp[j] = std::min(kToneHi[j], q[j] + h);
            qm[j] = std::max(kToneLo[j], q[j] - h);
            resid(qp, rp);
            resid(qm, rm);
            for (int k = 0; k < kR; ++k) J[k][j] = (rp[k] - rm[k]) / (qp[j] - qm[j]);
        }
        double A[kP][kP] = {}, g[kP] = {};
        for (int k = 0; k < kR; ++k)
            for (int a = 0; a < kP; ++a) {
                g[a] += J[k][a] * r[k];
                for (int b = 0; b < kP; ++b) A[a][b] += J[k][a] * J[k][b];
            }
        bool held[kP];
        for (int a = 0; a < kP; ++a)
            held[a] = (q[a] <= kToneLo[a] && g[a] > 0.0) || (q[a] >= kToneHi[a] && g[a] < 0.0);
        bool improved = false;
        double step = 0.0;
        for (int tries = 0; tries < 20 && !improved; ++tries) {
            double M[kP][kP + 1];
            for (int a = 0; a < kP; ++a) {
                for (int b = 0; b < kP; ++b)
                    M[a][b] = (held[a] || held[b]) ? (a == b ? 1.0 : 0.0)
                                                   : A[a][b] + (a == b ? lambda * std::max(A[a][a], 1e-12) : 0.0);
                M[a][kP] = held[a] ? 0.0 : -g[a];
            }
            for (int c = 0; c < kP; ++c) {  // Gaussian elimination with partial pivoting
                int piv = c;
                for (int rr = c + 1; rr < kP; ++rr)
                    if (std::fabs(M[rr][c]) > std::fabs(M[piv][c])) piv = rr;
                for (int cc = 0; cc <= kP; ++cc) std::swap(M[c][cc], M[piv][cc]);
                if (std::fabs(M[c][c]) < 1e-300) M[c][c] = 1e-300;
                for (int rr = c + 1; rr < kP; ++rr) {
                    const double f = M[rr][c] / M[c][c];
                    for (int cc = c; cc <= kP; ++cc) M[rr][cc] -= f * M[c][cc];
                }
            }
            double d[kP];
            for (int c = kP - 1; c >= 0; --c) {
                double s = M[c][kP];
                for (int cc = c + 1; cc < kP; ++cc) s -= M[c][cc] * d[cc];
                d[c] = s / M[c][c];
            }
            double qn[kP];
            step = 0.0;
            for (int j = 0; j < kP; ++j) {
                qn[j] = std::clamp(q[j] + d[j], kToneLo[j], kToneHi[j]);
                step = std::max(step, std::fabs(qn[j] - q[j]));
            }
            const double cn = cost_of(qn);
            if (cn < cost) {
                std::copy(qn, qn + kP, q);
                cost = cn;
                lambda = std::max(lambda / 3.0, 1e-12);
                improved = true;
            } else {
                lambda *= 4.0;
            }
            if (step < 1e-13) break;
        }
        if (!improved || step < 1e-12) break;
    }
    if (cost < best_cost) {
        best_cost = cost;
        std::copy(q, q + kP, best_q);
    }
    }
    return curve_of(best_q);
}

ToneCurve tone_plan(const ToneDescriptors& render, double pred_L2, double pred_L98, double pred_range,
                    double highlight_share, ToneTargets* targets) {
    const ToneTargets t = tone_targets(render, pred_L2, pred_L98, pred_range, highlight_share);
    if (targets) *targets = t;
    return tone_solve(render, t);
}

ToneCurve tone_plan_shares(const ToneDescriptors& render, double pred_L2, double pred_L98, double pred_range,
                           double highlight_share, double shadow_share, ToneTargets* targets) {
    const ToneTargets t = tone_targets(render, pred_L2, pred_L98, pred_range, highlight_share, shadow_share);
    if (targets) *targets = t;
    return tone_solve(render, t);
}

// The clip check's sample (the tone stage part of negicc.h): every kToneClipSampleStep x kToneClipSampleStep
// block's 2 x 2 at its origin, the blocks laid from the image's origin, of which the pixels inside the inner crop
// count. One pixel a block would always fall on the same phase of a 2 x 2 colour mosaic, and a demosaiced image can
// clip on the other phases alone. Those pixels are the crossings of the inner crop's rows and columns at offsets 0 and
// 1 within their block. Each is converted once, up to the tone curve; the shares with and without a curve are counted
// on these values.
std::vector<negicc::Rgb> tone_clip_sample(const negicc::PipelineConfig& pc, const float* matrix, const uint16_t* img,
                                          int w, int h, int stride, const negicc::WideOutput* wide) {
    const negicc::InnerCrop ic = negicc::compute_inner_crop(w, h, kToneClipCrop);
    std::vector<int> xs, ys;
    for (int x = ic.x0; x < ic.x0 + ic.w; ++x)
        if (x % kToneClipSampleStep < 2) xs.push_back(x);
    for (int y = ic.y0; y < ic.y0 + ic.h; ++y)
        if (y % kToneClipSampleStep < 2) ys.push_back(y);
    const size_t nx = xs.size();
    const int ny = (int)ys.size();
    std::vector<negicc::Rgb> sample(nx * (size_t)ny);
    // Each pixel has its own slot, so the sample is the same at any thread count. Measured on a 192-thread x86-64
    // machine, one conversion at a time (a 6376 x 6376 frame, 2.06 M pixels in the sample): 236 ms at 1 thread, 88 at
    // 4, 37 at 8, 19 at 16, 10 at 32 and 7 at 48. On a Jetson Orin Nano the whole clip check on that frame took 3.9 s
    // at 1 thread, 2.0 at 2, 1.07 at 4 and 0.71 at 6. Measured on a 4-core x86-64 host with row_convert_linear +
    // row_to_display (60 MP -> 3.05 M sampled px, 33^3 profile): 0.135 s on 1 thread (master 0.373 s), 0.079 s on 2
    // (0.199 s), 0.058 s on 4 (0.114 s), 0.058 s on 8 (0.118 s). It runs with the program's thread count.
    // TODO(#633): re-measure with row_convert_linear + row_to_display on many-core and Orin Nano.
#pragma omp parallel for schedule(static)
    for (int j = 0; j < ny; ++j) {
        alignas(32) uint16_t ur[kRowChunk], ug[kRowChunk], ub[kRowChunk];
        alignas(32) float r[kRowChunk], g[kRowChunk], b[kRowChunk];
        const uint16_t* row_in = img + (size_t)ys[j] * (size_t)w * (size_t)stride;
        negicc::Rgb* dst = sample.data() + (size_t)j * nx;
        for (size_t x0 = 0; x0 < nx; x0 += (size_t)kRowChunk) {
            const int len = (int)std::min<size_t>((size_t)kRowChunk, nx - x0);
            for (int k = 0; k < len; ++k) {
                const uint16_t* px = row_in + (size_t)xs[x0 + (size_t)k] * (size_t)stride;
                ur[k] = px[0];
                ug[k] = px[1];
                ub[k] = px[2];
            }
            if (wide) {
                row_convert_pcs(pc, matrix, ur, ug, ub, r, g, b, len);
                row_pcs_to_linear_unclamped(r, g, b, len);
                const float* wm = wide->m;
                for (int k = 0; k < len; ++k) {
                    const float vr = r[k], vg = g[k], vb = b[k];
                    const Rgb p = {wm[0] * vr + wm[1] * vg + wm[2] * vb,
                                   wm[3] * vr + wm[4] * vg + wm[5] * vb,
                                   wm[6] * vr + wm[7] * vg + wm[8] * vb};
                    dst[x0 + (size_t)k] = apply_shoulder(pc, p);
                }
            } else {
                row_convert_linear(pc, matrix, ur, ug, ub, r, g, b, len);
                row_to_display(pc, r, g, b, len);
                for (int k = 0; k < len; ++k) dst[x0 + (size_t)k] = {r[k], g[k], b[k]};
            }
        }
    }
    return sample;
}

void tone_clip_shares(const negicc::PipelineConfig& pc, const std::vector<negicc::Rgb>& sample, const ToneCurve* q,
                      double* white, double* black, const negicc::WideOutput* wide) {
    negicc::PipelineConfig c = pc;
    std::vector<float> lut;
    if (q) {
        lut = tone_table(*q);
        c.tone.lut = lut.data();
        c.tone.n = kToneTableSize;
    }
    const bool tone = c.encoding == negicc::ENCODE_SRGB && c.tone.lut && c.tone.n > 0;
    const bool is_srgb = !wide && (c.encoding == negicc::ENCODE_SRGB);
    const SrgbCodes* srgb = is_srgb ? &srgb_codes() : nullptr;
    const PowerCodes power = wide ? PowerCodes(wide->inv_gamma) : PowerCodes(1.0f);
    const long long n = (long long)sample.size();
    long long wc = 0, kc = 0;
    // The counts are integers, so they are the same at any thread count. Measured as tone_clip_sample, with a curve:
    // 212 ms at 1 thread, 72 at 4, 38 at 8, 13 at 16, 6.6 at 32 and 5.5 at 48 (about half the tone curve, half the
    // sRGB encoding). With SrgbCodes and the interior check (verified exhaustively over all 70.4M floats in
    // (0.0031308f, 0.999f) where code_u16 is always strictly in [2651, 65506]), powf is skipped for nearly every
    // pixel. Measured on a 4-core x86-64 host (3.05 M sampled px, 20 evals with curve): 4.185 s on 1 thread (master
    // 8.807 s), 2.121 s on 2 (4.425 s), 1.095 s on 4 (2.299 s), 1.197 s on 8 (2.249 s). TODO(#633): re-measure on
    // many-core and Orin Nano. It runs with the program's thread count.
#pragma omp parallel for schedule(static) reduction(+ : wc, kc)
    for (long long i = 0; i < n; ++i) {
        negicc::Rgb v = sample[(size_t)i];
        bool is_w = false, is_b = false;
        if (wide) {
            if (tone) {
                v = {v.r > 1.0f ? 1.0f : v.r, v.g > 1.0f ? 1.0f : v.g, v.b > 1.0f ? 1.0f : v.b};
                v = negicc::apply_tone_weights(c.tone, wide->y_weights,
                                               negicc::Rgb{clamp01(v.r), clamp01(v.g), clamp01(v.b)}, v);
            }
            const float ch[3] = {clamp01(v.r), clamp01(v.g), clamp01(v.b)};
            for (int k = 0; k < 3; ++k) {
                const float x = ch[k];
                if (x > 1e-4f && x < 0.999f) continue;
                const uint16_t code = power.code_u16(x);
                if (code == 65535) is_w = true;
                if (code == 0) is_b = true;
            }
        } else {
            if (tone) v = negicc::apply_tone(c.tone, v);
            const float ch[3] = {v.r, v.g, v.b};
            if (is_srgb) {
                for (int k = 0; k < 3; ++k) {
                    const float x = ch[k];
                    if (x > 0.0031308f && x < 0.999f) continue;
                    if (!(x > 0.0031308f)) {
                        if (!(x > 0.0f) || round_nonneg((x * 12.92f) * 65535.0f) == 0) is_b = true;
                    } else if (srgb->code_u16(x) == 65535) {
                        is_w = true;
                    }
                }
            } else {
                for (int k = 0; k < 3; ++k) {
                    const float x = ch[k];
                    const float m = x > 0.0f ? x : 0.0f;
                    const float cl = m < 1.0f ? m : 1.0f;
                    const int code = round_nonneg(cl * 65535.0f);
                    if (code == 65535) is_w = true;
                    if (code == 0) is_b = true;
                }
            }
        }
        wc += is_w;
        kc += is_b;
    }
    if (white) *white = n ? (double)wc / (double)n : 0.0;
    if (black) *black = n ? (double)kc / (double)n : 0.0;
}

int tone_pick_clip_share(double white_before, const std::function<double(int)>& white_after_of) {
    // The designed curve, else the largest of the fixed shares within the white allowance, else the least clipping of
    // them (the larger share on a tie). Fixed shares need no monotone clipping (a bisection does) and cost at most four
    // more curves.
    const int n = (int)(sizeof(kToneClipShares) / sizeof(kToneClipShares[0]));
    int best = 0;
    double best_after = white_after_of(0);
    if (best_after <= white_before + kToneWhiteClipAllowance) return 0;
    for (int k = 1; k < n; ++k) {
        const double after = white_after_of(k);
        if (after <= white_before + kToneWhiteClipAllowance) return k;
        if (after < best_after) {
            best = k;
            best_after = after;
        }
    }
    return best;
}

ToneCurve tone_plan_for_image(const ToneDescriptors& render, double pred_L2, double pred_L98, double pred_range,
                              const negicc::PipelineConfig& pc, const std::vector<negicc::Rgb>& sample,
                              double white_before, double black_before, const ToneCurve& designed,
                              const ToneTargets& designed_targets, ToneTargets* targets, double* share,
                              double* shadow_share, ToneClipFallback fallback, bool* fell_back, double* white_after,
                              double* black_after, const negicc::WideOutput* wide) {
    constexpr int n = (int)(sizeof(kToneClipShares) / sizeof(kToneClipShares[0]));
    ToneCurve curves[n];
    ToneTargets tts[n];
    curves[0] = designed;
    tts[0] = designed_targets;
    int k = -1;
    double ss[n], aws[n], abs_[n];
    for (int i = 0; i < n; ++i) {
        const double hs = kToneClipShares[i];
        ss[i] = 1.0;
        if (i > 0) curves[i] = tone_plan_shares(render, pred_L2, pred_L98, pred_range, hs, 1.0, &tts[i]);
        double aw = 0.0, ab = 0.0;
        tone_clip_shares(pc, sample, &curves[i], &aw, &ab, wide);
        if (ab - black_before > kToneClipAllowance && hs != 1.0) {
            // The full shadow move clips the black end: the shadow move is scaled with the rest.
            curves[i] = tone_plan_shares(render, pred_L2, pred_L98, pred_range, hs, hs, &tts[i]);
            tone_clip_shares(pc, sample, &curves[i], &aw, &ab, wide);
            ss[i] = hs;
        }
        aws[i] = aw;
        abs_[i] = ab;
        if (aw - white_before <= kToneWhiteClipAllowance && ab - black_before <= kToneClipAllowance) {
            k = i;
            break;
        }
    }
    if (fell_back) *fell_back = k < 0;
    // The kept curve's shares on the sample, as counted below (or above, for a share's candidate).
    auto kept_shares = [&](double aw, double ab) {
        if (white_after) *white_after = aw;
        if (black_after) *black_after = ab;
    };
    if (k < 0 && fallback == kToneFallbackLeastTotal) {
        // The least clipping at both ends together, over every candidate either end's rule tries: the shares'
        // candidates, and the last share with the shadow move scaled through the shares. On a tie, the larger share,
        // then the larger shadow move.
        k = 0;
        for (int i = 1; i < n; ++i)
            if (aws[i] + abs_[i] < aws[k] + abs_[k]) k = i;
        double best_sum = aws[k] + abs_[k];
        ToneCurve kept_curve = curves[k];
        ToneTargets kept_targets = tts[k];
        double kept_share = kToneClipShares[k], kept_shadow = ss[k];
        double kept_aw = aws[k], kept_ab = abs_[k];
        const double hs = kToneClipShares[n - 1];
        for (int j = 1; j < n; ++j) {
            const double s2 = kToneClipShares[j];
            ToneTargets t;
            const ToneCurve q = tone_plan_shares(render, pred_L2, pred_L98, pred_range, hs, s2, &t);
            double aw = 0.0, ab = 0.0;
            tone_clip_shares(pc, sample, &q, &aw, &ab, wide);
            const bool tie = aw + ab == best_sum;
            if (aw + ab < best_sum || (tie && (hs > kept_share || (hs == kept_share && s2 > kept_shadow)))) {
                best_sum = aw + ab;
                kept_curve = q;
                kept_targets = t;
                kept_share = hs;
                kept_shadow = s2;
                kept_aw = aw;
                kept_ab = ab;
            }
        }
        kept_shares(kept_aw, kept_ab);
        if (shadow_share) *shadow_share = kept_shadow;
        *share = kept_share;
        *targets = kept_targets;
        return kept_curve;
    } else if (k < 0 && fallback == kToneFallbackHighlightsFirst) {
        for (int i = 0; i < n && k < 0; ++i)
            if (aws[i] - white_before <= kToneWhiteClipAllowance) k = i;
        if (k < 0) {
            // At the last share, the shadow move scaled through the shares until the white end holds; else the least
            // white clipping of every candidate tried.
            int best = 0;
            for (int i = 1; i < n; ++i)
                if (aws[i] < aws[best]) best = i;
            double best_aw = aws[best];
            ToneCurve kept_curve = curves[best];
            ToneTargets kept_targets = tts[best];
            double kept_share = kToneClipShares[best], kept_shadow = ss[best];
            double kept_ab = abs_[best];
            const double hs = kToneClipShares[n - 1];
            for (int j = 1; j < n; ++j) {
                const double s2 = kToneClipShares[j];
                ToneTargets t;
                const ToneCurve q = tone_plan_shares(render, pred_L2, pred_L98, pred_range, hs, s2, &t);
                double aw = 0.0, ab = 0.0;
                tone_clip_shares(pc, sample, &q, &aw, &ab, wide);  // the black share only for the kept curve's record
                if (aw - white_before <= kToneWhiteClipAllowance || aw < best_aw) {
                    best_aw = aw;
                    kept_curve = q;
                    kept_targets = t;
                    kept_share = hs;
                    kept_shadow = s2;
                    kept_ab = ab;
                    if (aw - white_before <= kToneWhiteClipAllowance) break;
                }
            }
            kept_shares(best_aw, kept_ab);
            if (shadow_share) *shadow_share = kept_shadow;
            *share = kept_share;
            *targets = kept_targets;
            return kept_curve;
        }
    } else if (k < 0) {
        k = n - 1;  // shadows first: the last share, no highlight or range move
    }
    kept_shares(aws[k], abs_[k]);
    if (shadow_share) *shadow_share = ss[k];
    *share = kToneClipShares[k];
    *targets = tts[k];
    return curves[k];
}

// ---- The tone stage's plan on a search's result ---------------------------------------------------------------------

void plan_tone_on_render(SearchFrame& fr, const ::ProfileData& pd, const ConversionParams& params,
                         const ToneHead* tone_head, int encoding, std::vector<float>& features,
                         ToneStagePlan& tp) {
  std::vector<uint8_t> pv;
  int pw = 0, ph = 0;
  if (tone_head && encoding == ::ENCODE_SRGB) {
    fr.render_net_preview(pd, params, pv, pw, ph);
    std::vector<float> mu_f, sg_f, tf;
    if (fr.predict_net(pv, pw, ph, mu_f, sg_f, tf) && tf.size() == (size_t)ToneHead::kInDim) {
      features.swap(tf);
      tp.features = "final";
    }
  }
  if (!tone_head) {
    tp.skipped = "off";
  } else if (encoding != ::ENCODE_SRGB) {
    tp.skipped = "encoding";
  } else if (features.size() != (size_t)ToneHead::kInDim ||
             !tone_head->run(features.data(), tp.pred_mean, tp.pred_sd)) {
    tp.skipped = "features";
  } else {
    tp.preview.swap(pv);
  }
}

bool plan_auto_tone_stage(ProfileBundle& bundle, DinoV3Engine& engine, const negicc::RgbView& frame,
                          double scan_shutter_s, double scan_iso, const ParamSearchOptions& opts,
                          const ParamSearchResult& res, int encoding, const ToneHead& tone_head, ToneStagePlan& out) {
  const AuditScope audit_scope;  // PassAudit (neg_process --check_renderer)
  const int idx = res.target_idx;
  if (idx < 0 || idx >= (int)bundle.targets.size()) {
    std::cerr << "ERROR! The tone stage needs the bracket of a finished search" << std::endl;
    return false;
  }
  out = ToneStagePlan{};
  ParamSearchResult scratch;  // the inference and timings of the frame below; not reported
  SearchFrame fr(bundle, engine, opts.verbose, opts.max_steps, scratch);
  fr.set_renderer(opts.renderer);
  fr.set_shoulder(1.0f, true);
  {
    // The frame statistics: the search's own (ParamSearchResult::frame_stats), when it computed them from this same
    // view, crop ratio and network size; computed here otherwise.
    const bool same = res.frame_stats && res.frame_stats_view.same_view(frame) &&
                      res.frame_stats_crop_ratio == opts.crop_ratio && res.frame_stats_max_size == engine.max_size() &&
                      res.frame_stats_patch == engine.patch_size();
    if (same) {
      fr.set_frame(frame, compute_inner_crop(frame.width, frame.height, opts.crop_ratio),
                   *std::static_pointer_cast<const FrameStats>(res.frame_stats));
    } else {
      fr.set_frame(frame, opts.crop_ratio);
    }
  }
  const FrameScale scale = frame_scale(bundle, (float)scan_shutter_s, (float)scan_iso, opts);
  fr.set_frame_matrix(scale.frame_matrix, scale.e_norm);
  const ::ProfileData& pd = bundle.targets[idx].film_prof.data;
  // The export's roll-off at the search's result, as the conversion measures it (only the sRGB encoding applies one).
  ConversionParams p = res.params;
  float q995 = 0.0f;
  p.shoulder = encoding == ::ENCODE_SRGB
                   ? measure_rolloff_x_hi(bundle, pd, frame, scan_shutter_s, scan_iso, p.e, p.g, p.b, opts.crop_ratio,
                                          &q995, opts.film_base_rgb_d, opts.renderer)
                   : 1.0f;
  // The preview renders in the search's units: a TriLED search runs on M_frame / e_norm with E in the reference's
  // units, while res.params.e is in this frame's (white light searches in the frame's units).
  if (bundle.has_crosstalk) p.e = frame_scaled(p.e * fr.e_norm(), "E in the reference's units");
  std::vector<float> features = res.intent_tone_features;
  plan_tone_on_render(fr, pd, p, &tone_head, encoding, features, out);
  return true;
}

}  // namespace negicc
