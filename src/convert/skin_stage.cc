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

// The skin stage: the mask of the picture's skin and the move through it (skin_stage.h has the description).

#include "convert/skin_stage.h"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace negicc {

namespace {

// ---- The mask's numbers --------------------------------------------------------------------------------------------
// Sizes are in pixels of a mask 2048 on its long side and scale with it. The numbers were set on one portrait (a
// 6 x 6 Portra 400 frame, eleven renders of it) against a person segmenter's skin; README.md of models/skin_head has
// what they reach there and what is not yet measured.

// A cell's share enlarged to the mask (the "where"): nothing at or below kWhereLow, all of it from kWhereHigh.
constexpr float kWhereLow = 0.08f, kWhereHigh = 0.35f;
// Deep inside skin, where the cells decide alone: from kCoreLow, fully at kCoreLow + kCoreSpan.
constexpr float kCoreLow = 0.60f, kCoreSpan = 0.25f;
// The pixels the picture's skin colours are fitted to: those whose "where" is at least kSeedLow, by a weight that
// reaches 1 at full "where", times the hue prior below.
constexpr float kSeedLow = 0.60f;
// A generic skin hue for the fit's seed only: CIELAB hue 23 to 91 degrees (the range of the SP-3000 skin locus,
// sp3000_emulation.cc), each end widened by 15 degrees of ramp, and a chroma above 3 with 4 of ramp.
constexpr float kHueLow = 8.0f, kHueHigh = 106.0f, kHueRamp = 15.0f, kChromaLow = 3.0f, kChromaRamp = 4.0f;
// The fit: this many rounds, each dropping the seeds farther than kFitTrim spreads from the lines; the final spread is
// widened by kSpreadWiden. A pixel's colour counts fully within kColourIn spreads of the lines and not at all from
// kColourOut; outside the fitted pixels' lightness range it fades over kLightnessRamp L*, wide so that skin's own
// highlights and shadows keep their order.
constexpr int kFitRounds = 5;
constexpr double kFitTrim = 2.2, kSpreadWiden = 1.3;
constexpr float kColourIn = 2.0f, kColourOut = 3.5f, kLightnessRamp = 18.0f;
// The seeds are every kSeedStep-th pixel each way; a fit needs seeds worth this share of the picture.
constexpr double kSeedStep = 4.0, kSeedShareMin = 1e-4;
// The copy the colours are read from is blurred by kGrainBlur pixels (film grain is not a colour of the skin); holes
// up to kCloseRadius pixels are closed; the finished mask is blurred by kEdgeBlur.
constexpr double kGrainBlur = 2.0, kCloseRadius = 10.0, kEdgeBlur = 1.5;

inline float clamp01f(float v) { return v < 0.0f ? 0.0f : v > 1.0f ? 1.0f : v; }

// A Gaussian blur of one plane, in place: separable, the kernel cut at 4 sigma and the picture mirrored at its edges
// (the edge pixel repeated), as scipy.ndimage.gaussian_filter's defaults, which the numbers above were set with.
void gaussian_blur(std::vector<float>& img, int w, int h, double sigma) {
    const int r = (int)(4.0 * sigma + 0.5);
    if (r < 1) return;
    std::vector<float> k((size_t)2 * r + 1);
    double sum = 0.0;
    for (int i = -r; i <= r; ++i) sum += std::exp(-0.5 * i * i / (sigma * sigma));
    for (int i = -r; i <= r; ++i) k[(size_t)i + r] = (float)(std::exp(-0.5 * i * i / (sigma * sigma)) / sum);
    auto mirror = [](int i, int n) {
        while (i < 0 || i >= n) i = i < 0 ? -i - 1 : 2 * n - 1 - i;
        return i;
    };
    std::vector<float> tmp((size_t)w * h);
    // Rows, then columns. Each output value is one sum in a fixed order, so the result is the same at any thread
    // count. Measured with the mask's other parallel loops (build_skin_mask): a 2048 x 2036 mask takes 0.45 s with 4
    // threads against 0.9 s with one, and is the same value for value at 1, 2, 3 and 4.
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < h; ++y) {
        const float* s = &img[(size_t)y * w];
        float* d = &tmp[(size_t)y * w];
        for (int x = 0; x < w; ++x) {
            float acc = 0.0f;
            if (x >= r && x + r < w) {
                for (int i = -r; i <= r; ++i) acc += k[(size_t)i + r] * s[x + i];
            } else {
                for (int i = -r; i <= r; ++i) acc += k[(size_t)i + r] * s[mirror(x + i, w)];
            }
            d[x] = acc;
        }
    }
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < h; ++y) {
        float* d = &img[(size_t)y * w];
        for (int x = 0; x < w; ++x) d[x] = 0.0f;
        for (int i = -r; i <= r; ++i) {
            const float* s = &tmp[(size_t)mirror(y + i, h) * w];
            const float ki = k[(size_t)i + r];
            for (int x = 0; x < w; ++x) d[x] += ki * s[x];
        }
    }
}

// The largest (or smallest) value within r pixels along one line of n values `step` apart, the window cut at the ends.
void line_extreme(const float* src, float* dst, int n, int step, int r, bool largest) {
    for (int i = 0; i < n; ++i) {
        const int a = std::max(0, i - r), b = std::min(n - 1, i + r);
        float v = src[(size_t)a * step];
        if (largest) {
            for (int j = a + 1; j <= b; ++j) v = std::max(v, src[(size_t)j * step]);
        } else {
            for (int j = a + 1; j <= b; ++j) v = std::min(v, src[(size_t)j * step]);
        }
        dst[(size_t)i * step] = v;
    }
}

// The largest (or smallest) value of the square of side 2 r + 1 about each pixel, the square cut at the picture's
// edges. Two of these, largest then smallest, close the holes smaller than the square.
void square_extreme(std::vector<float>& img, int w, int h, int r, bool largest) {
    std::vector<float> tmp((size_t)w * h);
    // Each line is computed alone: the same at any thread count. In the blurs' measurement (gaussian_blur).
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < h; ++y) line_extreme(&img[(size_t)y * w], &tmp[(size_t)y * w], w, 1, r, largest);
    #pragma omp parallel for schedule(static)
    for (int x = 0; x < w; ++x) line_extreme(&tmp[x], &img[x], h, w, r, largest);
}

// The cells enlarged to w x h by bicubic interpolation (Keys' kernel with a = -0.5, a cell's value at its centre, the
// taps beyond the grid dropped and the rest renormalised: Pillow's BICUBIC, which the numbers above were set with).
// The result overshoots a little beside a step, which the ramps that read it clip.
std::vector<float> enlarge_cells(const float* cells, int gw, int gh, int w, int h) {
    auto kernel = [](double x) {
        x = std::fabs(x);
        const double a = -0.5;
        if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
        if (x < 2.0) return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
        return 0.0;
    };
    struct Taps {
        int first = 0, count = 0;
        double k[5] = {0, 0, 0, 0, 0};
    };
    auto taps = [&](int n_in, int n_out) {
        std::vector<Taps> t((size_t)n_out);
        const double scale = (double)n_in / n_out;
        // Enlarging: the kernel's own support of 2 cells. Reducing (a picture smaller than the grid): widened by the
        // ratio, as a resize does.
        const double fs = std::max(1.0, scale), support = 2.0 * fs;
        for (int o = 0; o < n_out; ++o) {
            const double centre = (o + 0.5) * scale;
            int lo = std::max(0, (int)(centre - support + 0.5));
            int hi = std::min(n_in, (int)(centre + support + 0.5));
            if (hi - lo > 5) hi = lo + 5;   // enlarging takes at most 5; a reduction is cut to its nearest cells
            if (hi <= lo) { lo = std::min(n_in - 1, std::max(0, (int)centre)); hi = lo + 1; }
            Taps& tp = t[(size_t)o];
            tp.first = lo;
            tp.count = hi - lo;
            double sum = 0.0;
            for (int i = lo; i < hi; ++i) sum += tp.k[i - lo] = kernel((i + 0.5 - centre) / fs);
            if (sum == 0.0) { tp.k[0] = 1.0; sum = 1.0; tp.count = 1; }
            for (int i = 0; i < tp.count; ++i) tp.k[i] /= sum;
        }
        return t;
    };
    const std::vector<Taps> tx = taps(gw, w), ty = taps(gh, h);
    std::vector<float> rows((size_t)gh * w);
    for (int y = 0; y < gh; ++y)
        for (int x = 0; x < w; ++x) {
            const Taps& t = tx[(size_t)x];
            double v = 0.0;
            for (int i = 0; i < t.count; ++i) v += t.k[i] * cells[(size_t)y * gw + t.first + i];
            rows[(size_t)y * w + x] = (float)v;
        }
    std::vector<float> out((size_t)w * h);
    for (int y = 0; y < h; ++y) {
        const Taps& t = ty[(size_t)y];
        for (int x = 0; x < w; ++x) {
            double v = 0.0;
            for (int i = 0; i < t.count; ++i) v += t.k[i] * rows[(size_t)(t.first + i) * w + x];
            out[(size_t)y * w + x] = (float)v;
        }
    }
    return out;
}

inline float hue_prior(const Lab& c) {
    const float chroma = std::hypot(c.a, c.b);
    const float hue = std::atan2(c.b, c.a) * (180.0f / 3.14159265358979323846f);
    return clamp01f((hue - kHueLow) / kHueRamp) * clamp01f((kHueHigh - hue) / kHueRamp) *
           clamp01f((chroma - kChromaLow) / kChromaRamp);
}

// The picture's skin colours from its seeds (L*, a*, b* and a weight each): the weighted lines of a* and b* over L*,
// refitted kFitRounds times without the seeds far from them.
SkinColours fit_colours(const std::vector<float>& lab, const std::vector<float>& seed_w) {
    SkinColours m;
    const size_t n = seed_w.size();
    std::vector<double> w(seed_w.begin(), seed_w.end());
    double cov[3] = {1.0, 0.0, 1.0};
    for (int round = 0; round < kFitRounds; ++round) {
        double sw = 0.0, sl = 0.0;
        for (size_t i = 0; i < n; ++i) { sw += w[i]; sl += w[i] * lab[i * 3]; }
        if (!(sw > 0.0)) return m;
        m.l_mean = sl / sw;
        double sa = 0.0, sb = 0.0, sll = 1e-6, sla = 0.0, slb = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double dl = lab[i * 3] - m.l_mean;
            sa += w[i] * lab[i * 3 + 1];
            sb += w[i] * lab[i * 3 + 2];
            sll += w[i] * dl * dl;
            sla += w[i] * dl * lab[i * 3 + 1];
            slb += w[i] * dl * lab[i * 3 + 2];
        }
        m.offset[0] = sa / sw;
        m.offset[1] = sb / sw;
        m.slope[0] = sla / sll;
        m.slope[1] = slb / sll;
        double caa = 0.0, cab = 0.0, cbb = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double dl = lab[i * 3] - m.l_mean;
            const double ra = lab[i * 3 + 1] - (m.offset[0] + dl * m.slope[0]);
            const double rb = lab[i * 3 + 2] - (m.offset[1] + dl * m.slope[1]);
            caa += w[i] * ra * ra;
            cab += w[i] * ra * rb;
            cbb += w[i] * rb * rb;
        }
        // One unit of a* and b* added to the spread: a flat patch of skin still leaves room for its neighbours.
        cov[0] = caa / sw + 1.0;
        cov[1] = cab / sw;
        cov[2] = cbb / sw + 1.0;
        const double det = cov[0] * cov[2] - cov[1] * cov[1];
        for (size_t i = 0; i < n; ++i) {
            const double dl = lab[i * 3] - m.l_mean;
            const double ra = lab[i * 3 + 1] - (m.offset[0] + dl * m.slope[0]);
            const double rb = lab[i * 3 + 2] - (m.offset[1] + dl * m.slope[1]);
            const double d2 = (cov[2] * ra * ra - 2.0 * cov[1] * ra * rb + cov[0] * rb * rb) / det;
            w[i] = d2 < kFitTrim * kFitTrim ? (double)seed_w[i] : 0.0;
        }
    }
    for (int k = 0; k < 3; ++k) m.cov[k] = cov[k] * kSpreadWiden;
    // The lightness range of the seeds that stayed: their weighted 2nd, 50th and 98th percentiles.
    std::vector<size_t> order(n);
    std::iota(order.begin(), order.end(), (size_t)0);
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return lab[a * 3] < lab[b * 3]; });
    double total = 0.0;
    for (size_t i = 0; i < n; ++i) total += w[i];
    if (!(total > 0.0)) return m;
    auto quantile = [&](double f) {
        double c = 0.0;
        for (size_t i : order) {
            c += w[i];
            if (c >= f * total) return (double)lab[i * 3];
        }
        return (double)lab[order.back() * 3];
    };
    m.l_lo = quantile(0.02);
    m.l_median = quantile(0.5);
    m.l_hi = quantile(0.98);
    m.valid = true;
    return m;
}

inline float colour_weight(const Lab& c, const SkinColours& m, const double icov[3]) {
    const double lc = std::min(std::max((double)c.L, m.l_lo), m.l_hi) - m.l_mean;
    const double ra = c.a - (m.offset[0] + lc * m.slope[0]), rb = c.b - (m.offset[1] + lc * m.slope[1]);
    const double d = std::sqrt(std::max(0.0, icov[0] * ra * ra + 2.0 * icov[1] * ra * rb + icov[2] * rb * rb));
    const float t = clamp01f(((float)d - kColourIn) / (kColourOut - kColourIn));
    const float tl = clamp01f((float)std::max(m.l_lo - c.L, c.L - m.l_hi) / kLightnessRamp);
    const float pi = 3.14159265358979323846f;
    return 0.5f * (1.0f + std::cos(pi * t)) * 0.5f * (1.0f + std::cos(pi * tl));
}

// ---- Colour ---------------------------------------------------------------------------------------------------------

// linear_srgb_to_lab's matrix (color_chain.h) and its inverse.
const double kToXyz[9] = {0.412453, 0.357580, 0.180423, 0.212671, 0.715160, 0.072169, 0.019334, 0.119193, 0.950227};
const double kWhite[3] = {0.950456, 1.0, 1.088754};

void invert3(const double m[9], double out[9]) {
    const double a = m[0], b = m[1], c = m[2], d = m[3], e = m[4], f = m[5], g = m[6], h = m[7], i = m[8];
    const double det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    out[0] = (e * i - f * h) / det; out[1] = (c * h - b * i) / det; out[2] = (b * f - c * e) / det;
    out[3] = (f * g - d * i) / det; out[4] = (a * i - c * g) / det; out[5] = (c * d - a * f) / det;
    out[6] = (d * h - e * g) / det; out[7] = (b * g - a * h) / det; out[8] = (a * e - b * d) / det;
}

struct FromXyz {
    double m[9];
    FromXyz() { invert3(kToXyz, m); }
};

Rgb lab_to_linear_srgb(const Lab& c) {
    static const FromXyz inv;
    const double fy = (c.L + 16.0) / 116.0, fx = fy + c.a / 500.0, fz = fy - c.b / 200.0;
    auto f_inv = [](double f) {
        const double f3 = f * f * f;
        return f3 > kLabEpsilon ? f3 : (116.0 * f - 16.0) / kLabKappa;
    };
    const double x = f_inv(fx) * kWhite[0], y = f_inv(fy) * kWhite[1], z = f_inv(fz) * kWhite[2];
    return {(float)(inv.m[0] * x + inv.m[1] * y + inv.m[2] * z), (float)(inv.m[3] * x + inv.m[4] * y + inv.m[5] * z),
            (float)(inv.m[6] * x + inv.m[7] * y + inv.m[8] * z)};
}

// The lightness move on a linear value of the output's own primaries: the gain with its shoulder toward white, on the
// largest channel, the other two scaled with it (their ratios, and so the hue, kept).
inline Rgb lift(Rgb v, float gain) {
    const float x = std::max(v.r, std::max(v.g, v.b));
    if (!(x > 0.0f) || gain == 1.0f) return v;
    const float xc = std::min(x, 1.0f);
    const float s = xc < 1e-5f ? gain : (1.0f - std::pow(1.0f - xc, gain)) / xc;
    return {v.r * s, v.g * s, v.b * s};
}

// Hue and chroma, on a linear sRGB value.
inline Rgb turn(Rgb v, float chroma_factor, float hue_rad) {
    const Lab c = linear_srgb_to_lab(v);
    const float cs = std::cos(hue_rad), sn = std::sin(hue_rad);
    const float f = std::max(0.0f, chroma_factor);
    return lab_to_linear_srgb({c.L, f * (c.a * cs - c.b * sn), f * (c.a * sn + c.b * cs)});
}

// The hue and chroma move held inside the output's range: `to` (the moved value) taken back toward `from` (the value
// before the move, inside the range) just far enough that no channel passes the floor or the ceiling. The floor is
// the smallest channel before the move, or kRangeMargin if that is larger; the ceiling likewise from the top. So the
// move puts no channel at black or white that was not there, and a colour the output cannot hold keeps as much of
// the move as it can.
constexpr float kRangeMargin = 0.002f;
inline Rgb hold_in_range(Rgb from, Rgb to) {
    const float lo = std::min(kRangeMargin, std::min(from.r, std::min(from.g, from.b)));
    const float hi = std::max(1.0f - kRangeMargin, std::max(from.r, std::max(from.g, from.b)));
    float k = 1.0f;
    const float f[3] = {from.r, from.g, from.b}, t[3] = {to.r, to.g, to.b};
    for (int c = 0; c < 3; ++c) {
        if (t[c] < lo) k = std::min(k, (f[c] - lo) / (f[c] - t[c]));
        if (t[c] > hi) k = std::min(k, (hi - f[c]) / (t[c] - f[c]));
    }
    if (!(k < 1.0f)) return to;
    k = std::max(k, 0.0f);
    return {f[0] + (t[0] - f[0]) * k, f[1] + (t[1] - f[1]) * k, f[2] + (t[2] - f[2]) * k};
}

// A table from a 16-bit code to its linear value.
std::vector<float> decode_table(SkinEncoding encoding, const WideOutput* wide) {
    std::vector<float> t(65536);
    for (int i = 0; i < 65536; ++i) {
        const float c = (float)i / 65535.0f;
        t[(size_t)i] = encoding == kSkinSrgb ? srgb_decode(c)
                       : encoding == kSkinProphoto ? std::pow(c, 1.0f / wide->inv_gamma)
                                                   : c;
    }
    return t;
}

inline Rgb mul3(const double m[9], Rgb v) {
    return {(float)(m[0] * v.r + m[1] * v.g + m[2] * v.b), (float)(m[3] * v.r + m[4] * v.g + m[5] * v.b),
            (float)(m[6] * v.r + m[7] * v.g + m[8] * v.b)};
}

// The ProPhoto output's matrix (linear ProPhoto = m x linear sRGB) and its inverse, in double.
struct WideMatrices {
    double to_wide[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1}, from_wide[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    explicit WideMatrices(const WideOutput* wide) {
        if (!wide) return;
        for (int i = 0; i < 9; ++i) to_wide[i] = wide->m[i];
        invert3(to_wide, from_wide);
    }
};

}  // namespace

float SkinMask::at(int x, int y, int pic_w, int pic_h) const {
    if (weight.empty()) return 0.0f;
    const double u = (x + 0.5) * width / pic_w - 0.5, v = (y + 0.5) * height / pic_h - 0.5;
    const int x0 = (int)std::floor(u), y0 = (int)std::floor(v);
    const float fx = (float)(u - x0), fy = (float)(v - y0);
    const int xa = std::min(std::max(x0, 0), width - 1), xb = std::min(std::max(x0 + 1, 0), width - 1);
    const int ya = std::min(std::max(y0, 0), height - 1), yb = std::min(std::max(y0 + 1, 0), height - 1);
    const float* ra = &weight[(size_t)ya * width];
    const float* rb = &weight[(size_t)yb * width];
    return (ra[xa] * (1.0f - fx) + ra[xb] * fx) * (1.0f - fy) + (rb[xa] * (1.0f - fx) + rb[xb] * fx) * fy;
}

SkinMask build_skin_mask(const uint8_t* rgb, int width, int height, const float* cells, int grid_w, int grid_h) {
    SkinMask mask;
    mask.width = width;
    mask.height = height;
    const size_t n = (size_t)width * height;
    mask.weight.assign(n, 0.0f);
    if (!rgb || !cells || width < 1 || height < 1 || grid_w < 1 || grid_h < 1) return mask;
    const double scale = (double)std::max(width, height) / kSkinMaskSide;

    // Where: the cells enlarged. Nothing more to do when no cell reaches the mask at all.
    const std::vector<float> up = enlarge_cells(cells, grid_w, grid_h, width, height);
    bool any = false;
    for (size_t i = 0; i < n && !any; ++i) any = up[i] > kWhereLow;
    if (!any) return mask;

    // The picture's colours without its grain, in CIELAB.
    std::vector<float> lab(n * 3);
    {
        std::vector<float> plane(n);
        std::vector<float> soft(n * 3);
        for (int c = 0; c < 3; ++c) {
            for (size_t i = 0; i < n; ++i) plane[i] = (float)rgb[i * 3 + c];
            gaussian_blur(plane, width, height, kGrainBlur * scale);
            for (size_t i = 0; i < n; ++i) soft[i * 3 + c] = plane[i];
        }
        // Each pixel alone: the same at any thread count. In the blurs' measurement (gaussian_blur).
        #pragma omp parallel for schedule(static)
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                const size_t i = (size_t)y * width + x;
                const Lab c = srgb_to_lab({soft[i * 3] / 255.0f, soft[i * 3 + 1] / 255.0f, soft[i * 3 + 2] / 255.0f});
                lab[i * 3] = c.L;
                lab[i * 3 + 1] = c.a;
                lab[i * 3 + 2] = c.b;
            }
        }
    }

    // What: the skin colours of this picture, from the pixels of the cells surely skin that have a skin hue.
    const int step = std::max(1, (int)std::lround(kSeedStep * scale));
    std::vector<float> seed_lab, seed_w;
    for (int y = 0; y < height; y += step)
        for (int x = 0; x < width; x += step) {
            const size_t i = (size_t)y * width + x;
            const float where = clamp01f((up[i] - kWhereLow) / (kWhereHigh - kWhereLow));
            const Lab c = {lab[i * 3], lab[i * 3 + 1], lab[i * 3 + 2]};
            const float w = clamp01f((where - kSeedLow) / (1.0f - kSeedLow)) * hue_prior(c);
            if (w > 0.0f) {
                seed_lab.insert(seed_lab.end(), {c.L, c.a, c.b});
                seed_w.push_back(w);
            }
        }
    double seeds = 0.0;
    for (const float w : seed_w) seeds += w;
    mask.colours.seed_share = seeds * step * step / (double)n;
    if (mask.colours.seed_share < kSeedShareMin) return mask;
    const double seed_share = mask.colours.seed_share;
    mask.colours = fit_colours(seed_lab, seed_w);
    mask.colours.seed_share = seed_share;
    if (!mask.colours.valid) return mask;
    const SkinColours& m = mask.colours;
    const double det = m.cov[0] * m.cov[2] - m.cov[1] * m.cov[1];
    const double icov[3] = {m.cov[2] / det, -m.cov[1] / det, m.cov[0] / det};

    // The two together, the holes closed, then no more than the cells allow, and the edge softened.
    std::vector<float> w0(n), where(n);
    // Each pixel alone: the same at any thread count. In the blurs' measurement (gaussian_blur).
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const size_t i = (size_t)y * width + x;
            where[i] = clamp01f((up[i] - kWhereLow) / (kWhereHigh - kWhereLow));
            if (where[i] <= 0.0f) {
                w0[i] = 0.0f;
                continue;
            }
            const float core = clamp01f((up[i] - kCoreLow) / kCoreSpan);
            const float wc = colour_weight({lab[i * 3], lab[i * 3 + 1], lab[i * 3 + 2]}, m, icov);
            w0[i] = where[i] * (core + (1.0f - core) * wc);
        }
    }
    std::vector<float> closed = w0;
    const int r = std::max(1, (int)std::lround(kCloseRadius * scale));
    square_extreme(closed, width, height, r, true);
    square_extreme(closed, width, height, r, false);
    for (size_t i = 0; i < n; ++i) mask.weight[i] = std::min(where[i], std::max(w0[i], closed[i]));
    gaussian_blur(mask.weight, width, height, kEdgeBlur * scale);

    double sw = 0.0, sl[3] = {0.0, 0.0, 0.0};
    for (size_t i = 0; i < n; ++i) {
        // The blur's sums can leave a value a rounding step outside 0 to 1, and a trace of weight far from skin.
        float& w = mask.weight[i];
        w = w < 1.0f / 1024.0f ? 0.0f : std::min(w, 1.0f);
        sw += w;
        for (int k = 0; k < 3; ++k) sl[k] += (double)w * lab[i * 3 + k];
    }
    mask.share = sw / (double)n;
    if (sw > 0.0)
        for (int k = 0; k < 3; ++k) mask.skin_lab[k] = sl[k] / sw;
    return mask;
}

std::vector<uint8_t> skin_preview(const uint16_t* pixels, int width, int height, int channels, SkinEncoding encoding,
                                  const WideOutput* wide, int max_side, int& out_w, int& out_h) {
    const int long_side = std::max(width, height);
    const double f = long_side > max_side ? (double)max_side / long_side : 1.0;
    out_w = std::max(1, (int)std::lround(width * f));
    out_h = std::max(1, (int)std::lround(height * f));
    const std::vector<float> lin = decode_table(encoding, wide);
    const WideMatrices wm(encoding == kSkinProphoto ? wide : nullptr);
    std::vector<uint8_t> out((size_t)out_w * out_h * 3);
    // Each output pixel is the mean of its own block of the picture, summed in a fixed order: the same at any thread
    // count. On a 5602 x 5570 picture 0.09 s with 4 threads against 0.28 s with one.
    #pragma omp parallel for schedule(static)
    for (int oy = 0; oy < out_h; ++oy) {
        const int y0 = (int)((long long)oy * height / out_h);
        const int y1 = std::max(y0 + 1, (int)((long long)(oy + 1) * height / out_h));
        for (int ox = 0; ox < out_w; ++ox) {
            const int x0 = (int)((long long)ox * width / out_w);
            const int x1 = std::max(x0 + 1, (int)((long long)(ox + 1) * width / out_w));
            double s[3] = {0.0, 0.0, 0.0};
            for (int y = y0; y < y1; ++y) {
                const uint16_t* p = pixels + ((size_t)y * width + x0) * channels;
                for (int x = x0; x < x1; ++x, p += channels) {
                    s[0] += lin[p[0]];
                    s[1] += lin[p[1]];
                    s[2] += lin[p[2]];
                }
            }
            const double cnt = (double)(y1 - y0) * (x1 - x0);
            Rgb v = {(float)(s[0] / cnt), (float)(s[1] / cnt), (float)(s[2] / cnt)};
            if (encoding == kSkinProphoto) v = mul3(wm.from_wide, v);
            uint8_t* o = &out[((size_t)oy * out_w + ox) * 3];
            o[0] = quantize_u8(clamp01f(srgb_encode(clamp01f(v.r))));
            o[1] = quantize_u8(clamp01f(srgb_encode(clamp01f(v.g))));
            o[2] = quantize_u8(clamp01f(srgb_encode(clamp01f(v.b))));
        }
    }
    return out;
}

Rgb skin_move_pixel(Rgb linear_srgb, float w, const SkinMove& move) {
    Rgb v = linear_srgb;
    if (move.lightness != 0.0f) v = lift(v, std::pow(2.0f, move.lightness * w));
    if (move.saturation != 0.0f || move.hue != 0.0f)
        v = hold_in_range(v, turn(v, 1.0f + move.saturation * w, move.hue * w * (3.14159265358979323846f / 180.0f)));
    return v;
}

SkinApplied apply_skin(uint16_t* pixels, int width, int height, int channels, SkinEncoding encoding,
                       const WideOutput* wide, const SkinMask& mask, const SkinMove& move) {
    SkinApplied a;
    a.pixels = (long long)width * height;
    const std::vector<float> lin = decode_table(encoding, wide);
    const WideMatrices wm(encoding == kSkinProphoto ? wide : nullptr);
    const bool turns = move.saturation != 0.0f || move.hue != 0.0f;
    const float pi = 3.14159265358979323846f;
    long long moved = 0, changed = 0, wb = 0, wa = 0, kb = 0, ka = 0;
    // Each pixel is read and written alone and the counts are sums of integers: the same at any thread count. On a
    // 5602 x 5570 picture with 9 % of it in the mask and all three moves, 0.4 s with 4 threads against 1.1 s with one.
    #pragma omp parallel for schedule(static) reduction(+ : moved, changed, wb, wa, kb, ka)
    for (int y = 0; y < height; ++y) {
        uint16_t* p = pixels + (size_t)y * width * channels;
        for (int x = 0; x < width; ++x, p += channels) {
            const bool white = p[0] == 65535 || p[1] == 65535 || p[2] == 65535;
            const bool black = p[0] == 0 || p[1] == 0 || p[2] == 0;
            wb += white;
            kb += black;
            const float w = mask.at(x, y, width, height);
            if (!(w > 0.0f) || !move.moves()) {
                wa += white;
                ka += black;
                continue;
            }
            ++moved;
            // The lightness in the output's own primaries, where its white is; hue and chroma in linear sRGB.
            Rgb v = {lin[p[0]], lin[p[1]], lin[p[2]]};
            if (move.lightness != 0.0f) v = lift(v, std::pow(2.0f, move.lightness * w));
            if (turns) {
                Rgb t = encoding == kSkinProphoto ? mul3(wm.from_wide, v) : v;
                t = turn(t, 1.0f + move.saturation * w, move.hue * w * (pi / 180.0f));
                if (encoding == kSkinProphoto) t = mul3(wm.to_wide, t);
                v = hold_in_range(v, t);   // in the output's own primaries, where its black and white are
            }
            v = {clamp01f(v.r), clamp01f(v.g), clamp01f(v.b)};
            if (encoding == kSkinSrgb) v = {srgb_encode(v.r), srgb_encode(v.g), srgb_encode(v.b)};
            else if (encoding == kSkinProphoto)
                v = {std::pow(v.r, wide->inv_gamma), std::pow(v.g, wide->inv_gamma), std::pow(v.b, wide->inv_gamma)};
            const uint16_t q[3] = {quantize_u16(clamp01f(v.r)), quantize_u16(clamp01f(v.g)), quantize_u16(clamp01f(v.b))};
            changed += q[0] != p[0] || q[1] != p[1] || q[2] != p[2];
            p[0] = q[0];
            p[1] = q[1];
            p[2] = q[2];
            wa += q[0] == 65535 || q[1] == 65535 || q[2] == 65535;
            ka += q[0] == 0 || q[1] == 0 || q[2] == 0;
        }
    }
    a.moved = moved;
    a.changed = changed;
    a.white_before = wb;
    a.white_after = wa;
    a.black_before = kb;
    a.black_after = ka;
    return a;
}

bool portra_skin_move(const SkinMask& mask, const float* cells, const float* mu, const float* sigma, int num_cells,
                      float strength, SkinMove& move, double target_lab[3]) {
    if (mask.empty() || !cells || !mu || !sigma) return false;
    double sq = 0.0, s[3] = {0.0, 0.0, 0.0};
    for (int i = 0; i < num_cells; ++i) {
        if (!(cells[i] >= 0.5f)) continue;
        const double va = (double)sigma[i * 3 + 1] * sigma[i * 3 + 1], vb = (double)sigma[i * 3 + 2] * sigma[i * 3 + 2];
        if (!(va + vb > 0.0)) continue;
        const double q = cells[i] / (va + vb);
        sq += q;
        for (int k = 0; k < 3; ++k) s[k] += q * mu[i * 3 + k];
    }
    if (!(sq > 0.0)) return false;
    const double t[3] = {s[0] / sq, s[1] / sq, s[2] / sq};
    const double c_target = std::hypot(t[1], t[2]), c_skin = std::hypot(mask.skin_lab[1], mask.skin_lab[2]);
    if (!(c_target > 1.0) || !(c_skin > 1.0)) return false;
    double dh = (std::atan2(t[2], t[1]) - std::atan2(mask.skin_lab[2], mask.skin_lab[1])) * (180.0 / 3.14159265358979323846);
    while (dh > 180.0) dh -= 360.0;
    while (dh < -180.0) dh += 360.0;
    move.hue += (float)(strength * dh);
    move.saturation += (float)(strength * (c_target / c_skin - 1.0));
    if (target_lab)
        for (int k = 0; k < 3; ++k) target_lab[k] = t[k];
    return true;
}

}  // namespace negicc
