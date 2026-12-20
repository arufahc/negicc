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

// The passes the search renders on the CPU, and the host's solve of the highlight shoulder (negicc.h
// includes it).

#ifndef NEGICC_RENDER_CPU_H
#define NEGICC_RENDER_CPU_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

#include "convert/color_chain.h"
#include "preprocess/rgb_view.h"

namespace negicc {

// Positive image statistics accumulated over an inner crop during render: the RGB histogram of the picture written
// (through cfg.tone when it has one, as convert_pixel), the clip shares and the Lab statistics of the display value
// before the tone stage.
struct PositiveStats {
    uint32_t hist_rgb[3][256] = {};
    uint32_t hist_L[kLabBins] = {};
    float white_clip = 0.0f;          // % of inner-crop pixels with any channel white-clipped
    float black_clip = 0.0f;          // % of inner-crop pixels with all channels black-clipped
    float mid_a = 0.0f, mid_b = 0.0f; // zone means (with empty-zone fallback applied)
    float hi_a  = 0.0f, hi_b  = 0.0f;
    float sh_a  = 0.0f, sh_b  = 0.0f;
};

// The q point (0..1) of a max-channel histogram, linearly interpolated within its bin.
inline double max_hist_quantile(const uint64_t* hist, double q) {
    double total = 0.0;
    for (int i = 0; i < kMaxHistBins; ++i) total += (double)hist[i];
    if (total <= 0.0) return 0.0;
    const double rank = q * total;
    double accum = 0.0;
    for (int i = 0; i < kMaxHistBins; ++i) {
        if (accum + (double)hist[i] >= rank) {
            const double frac = hist[i] > 0 ? (rank - accum) / (double)hist[i] : 0.5;
            return ((double)i + (frac < 0.0 ? 0.0 : (frac > 1.0 ? 1.0 : frac))) * (kMaxHistRange / kMaxHistBins);
        }
        accum += (double)hist[i];
    }
    return kMaxHistRange;
}

struct RenderArgs {
    const uint16_t* in = nullptr;
    const RgbView* in_view = nullptr;  // When non-null, reads directly from in_view (zero copy)
    int width = 0, height = 0;
    const float* matrix = nullptr;     // 9 floats
    PipelineConfig cfg{};
    int out_type = 0;                  // 0 = u16, 1 = u8, 2 = f32
    void* out = nullptr;
    PositiveStats* stats = nullptr;
    InnerCrop stats_crop = {};
    const WideOutput* wide = nullptr;  // -P prophoto: render convert_pixel_prophoto (16-bit codes, no stats)
};

struct IntentLossArgs {
    const uint16_t* in = nullptr;
    const RgbView* in_view = nullptr;  // When non-null, reads directly from in_view (zero copy)
    int width = 0, height = 0;         // == DINOv3 grid
    const float* matrices = nullptr;   // n * 9
    int n = 0;
    PipelineConfig cfg{};
    const float* mu = nullptr;         // width * height * 3
    const float* sigma = nullptr;      // width * height * 3
    float* out = nullptr;              // n * 4: loss_L, loss_a, loss_b, white_clip_ch_pct
};

struct HighlightClipArgs {
    const uint16_t* in = nullptr;
    const RgbView* in_view = nullptr;  // When non-null, reads directly from in_view (zero copy)
    int width = 0, height = 0;
    InnerCrop crop{};
    const float* matrices = nullptr;   // n * 9
    int n = 0;
    PipelineConfig cfg{};
    float ceil_lin[3] = {1.0f, 1.0f, 1.0f};
    float* out = nullptr;              // n * 5 floats
    // Optional: n * kMaxHistBins counts of the pre-shoulder max(R, G, B) over [0, kMaxHistRange] per candidate (the
    // source of the shoulder's x_hi). Filled when non-null. The clip and exceedance counts read the pre-shoulder
    // value; the L* median (out[4]) is post-shoulder.
    uint64_t* max_hist = nullptr;
    // Optional: n floats, the percent of the crop with any channel black-clipped (linear_channel_black_clipped), for
    // the search's shadow alternative. Filled when non-null; out is the same either way.
    float* black_out = nullptr;
};

struct LabStatsRow {
    float hist[kLabBins];
    double white_clip, black_clip;
    double mid_a, mid_b, mid_n;
    double hi_a, hi_b, hi_n;
    double sh_a, sh_b, sh_n;
    double all_a, all_b;
    double total;
};

struct LabStatsArgs {
    const uint16_t* in = nullptr;
    const RgbView* in_view = nullptr;  // When non-null, reads directly from in_view (zero copy)
    int width = 0, height = 0;
    const float* matrices = nullptr;
    int n = 0;
    PipelineConfig cfg{};
    LabStatsRow* out = nullptr;
};

// Called at the start of every cpu_render and cpu_highlight_clip when set (kind 0: render, 1: clip); null by default.
// A check aid: neg_process --check_renderer counts with it the passes the bundle search runs outside its renderer
// (negicc.h PassAudit).
extern void (*cpu_pass_hook)(int kind);
void cpu_render(const RenderArgs& a);
void cpu_intent_loss(const IntentLossArgs& a);
void cpu_highlight_clip(const HighlightClipArgs& a);
void cpu_lab_stats(const LabStatsArgs& a);

// ---- Host: solve the shoulder knee ------------------------------------------------------------------------
// x_hi in (kShoulderOff, kShoulderXHiLimit] enables the shoulder (anything else turns it off). Bisection on the knee
// t_k in [-3, 0] in double precision; the C1 condition changes sign once.
inline void set_shoulder(PipelineConfig& cfg, float x_hi, float n = kShoulderExponent) {
    if (!(n >= 1.0f && n <= 16.0f)) throw std::invalid_argument("shoulder exponent must be in [1, 16]");
    cfg.shoulder_n = n;
    auto off = [&cfg] {
        cfg.shoulder_x_hi = 1.0f;
        cfg.shoulder_x_k = 1.0f;
        cfg.shoulder_t_k = cfg.shoulder_t_hi = 0.0f;
        cfg.shoulder_s_k = 1.0f;
        cfg.shoulder_c = 1.0f;
        cfg.shoulder_y_c = 1.0f;
    };
    if (!(x_hi > kShoulderOff)) {
        off();
        return;
    }
    if (x_hi > kShoulderXHiLimit) x_hi = kShoulderXHiLimit;
    // The ceiling ramps in from the unshouldered white so the curve is continuous in x_hi at the on/off boundary.
    const double ramp = std::min(1.0, ((double)x_hi - 1.0) / (double)kShoulderRamp);
    const double C = 1.0 - (1.0 - (double)kShoulderCeiling) * ramp;
    const double ln2 = std::log(2.0);
    auto slope = [&](double t) { return (1.055 / 2.4) * std::pow(std::exp2(t), 1.0 / 2.4) * ln2; };
    const double t_hi = std::log2((double)x_hi);
    auto f = [&](double t_k) { return t_hi - t_k - (double)n * (C - srgb_encode(std::exp2(t_k))) / slope(t_k); };
    double lo = -3.0, hi = 0.0;
    const bool lo_pos = f(lo) > 0.0;
    // The C1 condition changes sign once on [-3, 0] for every x_hi in range; if it ever did not, bisection would
    // converge to an end of the interval, not a knee. Switch the shoulder off rather than render that.
    if (lo_pos == (f(hi) > 0.0)) {
        off();
        return;
    }
    for (int i = 0; i < 100; ++i) {
        const double mid = 0.5 * (lo + hi);
        if ((f(mid) > 0.0) == lo_pos) lo = mid; else hi = mid;
    }
    const double t_k = 0.5 * (lo + hi);
    cfg.shoulder_x_hi = x_hi;
    cfg.shoulder_t_k = (float)t_k;
    cfg.shoulder_x_k = (float)std::exp2(t_k);
    cfg.shoulder_t_hi = (float)t_hi;
    cfg.shoulder_s_k = (float)srgb_encode(std::exp2(t_k));
    cfg.shoulder_c = (float)C;
    cfg.shoulder_y_c = (float)srgb_decode(C);
}

// The anchored shoulder's x_hi for a frame whose pre-shoulder max channel has its 99.5% point at q: the x_hi whose
// curve maps q to sRGB kShoulderAnchorCode, so the frame's own highlights, not the chart white, set where the roll-off
// starts. 1.0 (off) when q already encodes at or below the anchor code. A longer roll-off (larger x_hi) has a lower
// knee (the C1 join) and so a lower value at q: the value falls monotonically with x_hi, and a bisection on x_hi in
// (kShoulderOff, kShoulderXHiLimit] finds it. Past the limit the limit is used and q lands above the anchor code.
inline float shoulder_x_hi_anchored(float q, float n = kShoulderExponent) {
    const float anchor = kShoulderAnchorCode / 255.0f;
    if (!(q > 0.0f) || !(srgb_encode(q) > anchor)) return 1.0f;
    auto code_at_q = [&](float x_hi) {
        PipelineConfig c{};
        c.encoding = ENCODE_SRGB;
        set_shoulder(c, x_hi, n);
        return srgb_encode(apply_shoulder_channel(c, q));
    };
    float lo = 1.0002f, hi = kShoulderXHiLimit;   // lo: just above kShoulderOff, so set_shoulder turns the shoulder on
    if (code_at_q(hi) > anchor) return hi;
    if (!(code_at_q(lo) > anchor)) return lo;
    for (int i = 0; i < 60; ++i) {
        const float mid = 0.5f * (lo + hi);
        if (code_at_q(mid) > anchor) lo = mid; else hi = mid;
    }
    return hi;
}

}  // namespace negicc

#endif  // NEGICC_RENDER_CPU_H
