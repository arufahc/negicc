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
#include <functional>
#include <numeric>
#include <stdexcept>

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
// sp3000_looks.cc), each end widened by 15 degrees of ramp, and a chroma above 3 with 4 of ramp.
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
// Parts of the "where" that do not touch (a face, a forearm, a hand) can stand in different light, and one pair of
// lines does not hold a face in shade and an arm in the sun: on one TriLED portrait the sunlit forearm lay 4.5 spreads
// from the lines the shaded face set, and only a third of it was in the mask. So a part that has a cell at kRegionPeak
// and seeds worth kRegionSeeds pixels also gets lines of its own, fitted to its own seeds, and a pixel's colour counts
// by the better of the picture's lines and its part's. The part's lines count only for a colour of a skin hue (the
// seeds' prior): lines fitted to sunlit skin run on to near white, where a pale cushion or a bracelet would pass.
constexpr float kRegionPeak = 0.60f;
constexpr double kRegionSeeds = 1500.0;
// Green paint on an overlay (SkinPaint) counts as a cell's share of kPaintShare: all of the "where", a seed of the
// colours, and nothing of "deep inside", so the colours trim all of it. A painted part gets lines of its own from
// seeds worth kPaintSeeds pixels: a person pointed at it, and a small face in other light is what gets painted.
constexpr float kPaintShare = kRegionPeak;
constexpr double kPaintSeeds = 100.0;
// A fill by hand runs over hair, and brown hair has a skin hue. So where paint gave the seeds, those whose L* lies
// more than kFenceSpans interquartile ranges outside the seeds' quartiles are dropped before the fit (the range at
// least kFenceRangeMin L*): skin is most of a fill, and hair is far darker than it. What the colours then leave out
// inside the fill but skin encloses on every side (eyes, lips, a shadow) is taken back in, weights above kEnclosing
// counting as skin; what they leave out at the fill's edge stays out.
constexpr double kFenceSpans = 1.5, kFenceRangeMin = 4.0;
constexpr float kEnclosing = 0.5f;
// Reading an overlay, in 8-bit codes: a pixel within kOverlaySame of the stage's own overlay is untouched; one within
// kOverlayLine of the line from the picture's pixel to green carries a weight, which is a correction where it differs
// from the stage's own by more than kOverlayValue; from kOverlayPaint of the way along that line it is green paint.
// Off the line, a colour whose green (or red) is at least kPaintLevel and kPaintOver above its other two is paint,
// and differs from the stage's own overlay by at least kPaintStep (a red flower in a re-saved JPEG is not red paint).
// A file whose untouched pixels are not the overlay's own (half of them differ by more than kOverlayExact: a JPEG,
// which also carries the film's grain badly) is read through a blur of kOverlayBlur pixels, the stage's overlay
// with it: measured on the 2048-pixel overlays of two frames saved again at JPEG quality 75 to 90, the largest
// difference left is 3 to 15 codes (above kOverlaySame on 0.0007 % of the pixels at most), against 31 to 92 without
// the blur.
constexpr int kOverlaySame = 12, kOverlayExact = 1, kPaintStep = 40;
constexpr float kOverlayLine = 24.0f, kOverlayPaintLine = 40.0f, kOverlayPaint = 0.62f, kOverlayValue = 0.15f;
constexpr int kPaintLevel = 100, kPaintOver = 60;
constexpr double kOverlayBlur = 2.0;
// A correction made earlier fades out at its edge. Beside a weight that differs by kOverlayValue, weights that differ
// by as little as kOverlayWeak (kOverlayWeakExact in a file read without the blur) belong to it too.
constexpr float kOverlayWeak = 0.05f, kOverlayWeakExact = 0.02f;
// The copy the colours are read from is blurred by kGrainBlur pixels (film grain is not a colour of the skin); holes
// up to kCloseRadius pixels are closed; the finished mask is blurred by kEdgeBlur.
constexpr double kGrainBlur = 2.0, kCloseRadius = 10.0, kEdgeBlur = 1.5;
// The edge step (build_skin_mask), in CIELAB units of colour change along a path. A step between two pixels costs its
// colour difference beyond kEdgeGrain; a pixel is surely skin when its cell share reaches kEdgeSkinHigh (not at all
// below kEdgeSkinLow) and its colour is skin, and starts kEdgeUnsure away as far as it is not; a pixel goes from the
// mask as its path to skin costs more than its path to what is not skin, by kEdgeLow (still whole) to kEdgeLow +
// kEdgeSpan (gone). These and the closer looks' numbers below were set on seven pictures (README.md of
// models/skin_head).
constexpr float kEdgeGrain = 0.5f, kEdgeUnsure = 6.0f, kEdgeLow = 1.0f, kEdgeSpan = 3.0f, kEdgeFar = 1e6f;
constexpr float kEdgeSkinLow = 0.30f, kEdgeSkinHigh = 0.80f;
// Sweeps over the picture, each down and back up: a path may turn that often.
constexpr int kEdgeRounds = 2;
// The closer looks (skin_field). A level of tiles is looked at when a tile's long side is at least kTileSideMin
// pixels of the preview (below, the network would only see the same pixels enlarged). A coarser level counts beside a
// finer one where it is sure: not at all below kSureLow, whole from kSureHigh. A quarter-frame tile is looked at when
// the field so far peaks, in the tile's middle half, from kCloseLow (a trace of skin) to below kCloseHigh (skin the
// field already holds); at most kCloseTilesMax of them, the highest peaks first. A tile's weight falls to its border,
// not below kTileFloor for the half-frame tiles, which cover the frame; the quarter-frame tiles count in full where
// their weights add up to kCloseCover.
constexpr int kTileSideMin = 384, kCloseTilesMax = 16;
constexpr float kSureLow = 0.50f, kSureHigh = 0.80f, kCloseLow = 0.10f, kCloseHigh = 0.60f;
constexpr float kTileFloor = 0.02f, kCloseCover = 0.25f;
// Where the whole frame saw skin and the tiles did not, the whole frame counts after all if the place is large: a
// tile that holds a stretch of a limb and little else does not know it for skin, while the whole frame's coarse cells
// spill over the edge of a face only in a rim about a cell wide. A place counts as large where it survives an erosion
// by one of the whole frame's cells (an opening, on a grid of kKeepGrid steps along the picture's long side); the
// whole frame's share counts there from kKeepLow.
constexpr float kKeepLow = 0.30f;
constexpr int kKeepGrid = 256;

// NaN goes to 0: a share or a weight that is not a number counts as none.
inline float clamp01f(float v) { return !(v > 0.0f) ? 0.0f : v > 1.0f ? 1.0f : v; }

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
std::vector<float> enlarge_cells(const float* cells_in, int gw, int gh, int w, int h) {
    // A cell that is not a finite number (a broken head) counts as no skin, and does not spread to its neighbours.
    std::vector<float> finite(cells_in, cells_in + (size_t)gw * gh);
    for (float& v : finite)
        if (!std::isfinite(v)) v = 0.0f;
    const float* cells = finite.data();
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
            if (hi - lo > 5) {
                // Enlarging takes at most 5; a reduction is cut to the 5 cells nearest the centre (the cell it falls
                // in and two each side), not the first 5 of its support, which lie in the kernel's negative lobe.
                lo = std::min(std::max(lo, (int)std::floor(centre) - 2), hi - 5);
                hi = lo + 5;
            }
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
// refitted kFitRounds times without the seeds far from them. fenced: without the seeds whose lightness is an outlier
// among them (kFenceSpans), for seeds a person's fill gave.
SkinColours fit_colours(const std::vector<float>& lab, std::vector<float> seed_w, bool fenced = false) {
    SkinColours m;
    const size_t n = seed_w.size();
    if (fenced && n > 0) {
        std::vector<size_t> order(n);
        std::iota(order.begin(), order.end(), (size_t)0);
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return lab[a * 3] < lab[b * 3]; });
        double total = 0.0;
        for (const float v : seed_w) total += v;
        auto quantile = [&](double f) {
            double c = 0.0;
            for (size_t i : order) {
                c += seed_w[i];
                if (c >= f * total) return (double)lab[i * 3];
            }
            return (double)lab[order.back() * 3];
        };
        const double q1 = quantile(0.25), q3 = quantile(0.75);
        const double reach = kFenceSpans * std::max(q3 - q1, kFenceRangeMin);
        for (size_t i = 0; i < n; ++i)
            if (lab[i * 3] < q1 - reach || lab[i * 3] > q3 + reach) seed_w[i] = 0.0f;
    }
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
    if (encoding == kSkinWide && !wide)
        throw std::invalid_argument("the skin stage: a wide-gamut picture needs its WideOutput (wide is null)");
    std::vector<float> t(65536);
    for (int i = 0; i < 65536; ++i) {
        const float c = (float)i / 65535.0f;
        t[(size_t)i] = encoding == kSkinSrgb ? srgb_decode(c)
                       : encoding == kSkinWide ? std::pow(c, 1.0f / wide->inv_gamma)
                                               : c;
    }
    return t;
}

inline Rgb mul3(const double m[9], Rgb v) {
    return {(float)(m[0] * v.r + m[1] * v.g + m[2] * v.b), (float)(m[3] * v.r + m[4] * v.g + m[5] * v.b),
            (float)(m[6] * v.r + m[7] * v.g + m[8] * v.b)};
}

// The wide-gamut output's matrix (target linear RGB = m x linear sRGB) and its inverse, in double.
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
    if (width < 1 || height < 1 || pic_w < 1 || pic_h < 1 || weight.size() != (size_t)width * height) return 0.0f;
    const double u = (x + 0.5) * width / pic_w - 0.5, v = (y + 0.5) * height / pic_h - 0.5;
    const int x0 = (int)std::floor(u), y0 = (int)std::floor(v);
    const float fx = (float)(u - x0), fy = (float)(v - y0);
    const int xa = std::min(std::max(x0, 0), width - 1), xb = std::min(std::max(x0 + 1, 0), width - 1);
    const int ya = std::min(std::max(y0, 0), height - 1), yb = std::min(std::max(y0 + 1, 0), height - 1);
    const float* ra = &weight[(size_t)ya * width];
    const float* rb = &weight[(size_t)yb * width];
    return (ra[xa] * (1.0f - fx) + ra[xb] * fx) * (1.0f - fy) + (rb[xa] * (1.0f - fx) + rb[xb] * fx) * fy;
}

std::vector<float> skin_cells_field(const float* cells, int grid_w, int grid_h, int width, int height) {
    if (!cells || grid_w < 1 || grid_h < 1 || width < 1 || height < 1) return {};
    return enlarge_cells(cells, grid_w, grid_h, width, height);
}

SkinField skin_field(int width, int height, const float* cells, int grid_w, int grid_h, const SkinLook& look) {
    SkinField out;
    out.where = skin_cells_field(cells, grid_w, grid_h, width, height);
    if (out.where.empty() || !look) return out;
    const std::vector<float> whole_frame = out.where;
    const size_t n = (size_t)width * height;
    const int side = std::max(width, height);
    auto sure = [](float v) { return clamp01f((v - kSureLow) / (kSureHigh - kSureLow)); };
    // One tile's cells, enlarged, added to the sums with a weight that falls from the tile's middle to its border.
    auto add_tile = [&](int x0, int y0, int tw, int th, float floor, std::vector<float>& sum, std::vector<float>& cnt) {
        const SkinCells c = look(x0, y0, tw, th);
        if (c.grid_w < 1 || c.grid_h < 1 || c.share.size() != (size_t)c.grid_w * c.grid_h)
            throw std::runtime_error("the skin head gave no cells for a tile");
        const std::vector<float> f = enlarge_cells(c.share.data(), c.grid_w, c.grid_h, tw, th);
        for (int y = 0; y < th; ++y) {
            const float wy = std::min(y + 0.5f, th - y - 0.5f) / (0.5f * th);
            for (int x = 0; x < tw; ++x) {
                const float wx = std::min(x + 0.5f, tw - x - 0.5f) / (0.5f * tw);
                const float k = std::max(floor, wx * wy);
                const size_t i = (size_t)(y0 + y) * width + x0 + x;
                sum[i] += k * f[(size_t)y * tw + x];
                cnt[i] += k;
            }
        }
    };
    // Half-frame tiles, three by three and half over each other: each cell a quarter of the whole frame's. A tile is
    // at least a pixel each way (a crop one pixel high and long enough would give tiles of none).
    if (side / 2 >= kTileSideMin && std::min(width, height) / 2 >= 1) {
        const int tw = width / 2, th = height / 2;
        std::vector<float> sum(n, 0.0f), cnt(n, 0.0f);
        for (int ty = 0; ty < 3; ++ty)
            for (int tx = 0; tx < 3; ++tx) {
                add_tile((width - tw) * tx / 2, (height - th) * ty / 2, tw, th, kTileFloor, sum, cnt);
                ++out.half_tiles;
            }
        for (size_t i = 0; i < n; ++i) {
            const float whole = out.where[i];
            out.where[i] = std::max(cnt[i] > 0.0f ? sum[i] / cnt[i] : 0.0f, whole * sure(whole));
        }
    }
    // Quarter-frame tiles, seven by seven and half over each other, only where the field so far is undecided: a
    // figure too small for it shows as a trace. They add and never take away: a tile that sees a part of a large arm
    // and nothing around it does not know it.
    if (out.half_tiles > 0 && side / 4 >= kTileSideMin) {
        const int tw = width / 4, th = height / 4;
        struct Tile {
            int x0, y0;
            float peak;
        };
        std::vector<Tile> tiles;
        for (int ty = 0; ty < 7; ++ty)
            for (int tx = 0; tx < 7; ++tx) {
                const int x0 = (width - tw) * tx / 6, y0 = (height - th) * ty / 6;
                // The tile's middle half; for a tile at the frame's border, out to the border.
                const int cx0 = tx == 0 ? 0 : x0 + tw / 4, cx1 = tx == 6 ? width : x0 + tw - tw / 4;
                const int cy0 = ty == 0 ? 0 : y0 + th / 4, cy1 = ty == 6 ? height : y0 + th - th / 4;
                float peak = 0.0f;
                for (int y = cy0; y < cy1; ++y)
                    for (int x = cx0; x < cx1; ++x) peak = std::max(peak, out.where[(size_t)y * width + x]);
                if (peak >= kCloseLow && peak < kCloseHigh) tiles.push_back({x0, y0, peak});
            }
        if ((int)tiles.size() > kCloseTilesMax) {
            // The highest peaks, then back in the order of the frame; equal peaks in that order too.
            std::vector<Tile> by_peak = tiles;
            std::stable_sort(by_peak.begin(), by_peak.end(),
                             [](const Tile& a, const Tile& b) { return a.peak > b.peak; });
            const float last = by_peak[(size_t)kCloseTilesMax - 1].peak;
            std::vector<Tile> kept;
            int at_last = 0;
            for (int i = 0; i < kCloseTilesMax; ++i) at_last += by_peak[(size_t)i].peak == last;
            for (const Tile& t : tiles) {
                if (t.peak > last) kept.push_back(t);
                else if (t.peak == last && at_last > 0) {
                    kept.push_back(t);
                    --at_last;
                }
            }
            tiles.swap(kept);
        }
        if (!tiles.empty()) {
            std::vector<float> sum(n, 0.0f), cnt(n, 0.0f);
            for (const Tile& t : tiles) {
                add_tile(t.x0, t.y0, tw, th, 0.0f, sum, cnt);
                ++out.quarter_tiles;
            }
            for (size_t i = 0; i < n; ++i) {
                if (!(cnt[i] > 0.0f)) continue;
                const float cover = std::min(1.0f, cnt[i] / kCloseCover), so_far = out.where[i];
                out.where[i] = cover * std::max(sum[i] / cnt[i], so_far) + (1.0f - cover) * so_far;
            }
        }
    }
    // The whole frame's share, kept where the tiles gave less over a large place (kKeepLow above).
    if (out.half_tiles > 0 && grid_w > 0) {
        const int step = std::max(1, side / kKeepGrid);
        const int gw = (width + step - 1) / step, gh = (height + step - 1) / step;
        std::vector<float> g((size_t)gw * gh, 0.0f), tmp((size_t)gw * gh, 0.0f);
        bool any = false;
        for (int gy = 0; gy < gh; ++gy)
            for (int gx = 0; gx < gw; ++gx) {
                int in = 0, all = 0;
                for (int y = gy * step; y < std::min(height, (gy + 1) * step); ++y)
                    for (int x = gx * step; x < std::min(width, (gx + 1) * step); ++x, ++all) {
                        const size_t i = (size_t)y * width + x;
                        in += whole_frame[i] >= kKeepLow && out.where[i] < whole_frame[i];
                    }
                g[(size_t)gy * gw + gx] = 2 * in >= all && all > 0 ? 1.0f : 0.0f;
                any = any || g[(size_t)gy * gw + gx] > 0.0f;
            }
        if (any) {
            const int r = std::max(1, (int)std::lround((double)width / grid_w / step));
            // One pass along the rows and one along the columns: the smallest (erosion) or the largest (dilation)
            // within r; beyond the grid counts as not kept for the erosion.
            auto pass = [&](bool erode) {
                for (int dir = 0; dir < 2; ++dir) {
                    for (int gy = 0; gy < gh; ++gy)
                        for (int gx = 0; gx < gw; ++gx) {
                            float v = erode ? 1.0f : 0.0f;
                            for (int d = -r; d <= r; ++d) {
                                const int x = dir == 0 ? gx + d : gx, y = dir == 0 ? gy : gy + d;
                                const float s = x < 0 || y < 0 || x >= gw || y >= gh ? 0.0f : g[(size_t)y * gw + x];
                                v = erode ? std::min(v, s) : std::max(v, s);
                            }
                            tmp[(size_t)gy * gw + gx] = v;
                        }
                    g.swap(tmp);
                }
            };
            pass(true);
            pass(false);
            const std::vector<float> keep = enlarge_cells(g.data(), gw, gh, width, height);
            for (size_t i = 0; i < n; ++i)
                if (whole_frame[i] >= kKeepLow && out.where[i] < whole_frame[i])
                    out.where[i] = std::max(out.where[i], clamp01f(keep[i]) * whole_frame[i]);
        }
    }
    return out;
}

SkinMask build_skin_mask(const uint8_t* rgb, int width, int height, const float* cells, int grid_w, int grid_h,
                         const SkinEdits* edits) {
    return build_skin_mask(rgb, width, height, skin_cells_field(cells, grid_w, grid_h, width, height), edits);
}

SkinMask build_skin_mask(const uint8_t* rgb, int width, int height, std::vector<float> up, const SkinEdits* edits) {
    SkinMask mask;
    if (width < 1 || height < 1) return mask;
    mask.width = width;
    mask.height = height;
    const size_t n = (size_t)width * height;
    mask.weight.assign(n, 0.0f);
    if (!rgb || up.size() != n) return mask;
    // A value of the field that is not a finite number counts as no skin.
    for (float& v : up)
        if (!std::isfinite(v)) v = 0.0f;
    const double scale = (double)std::max(width, height) / kSkinMaskSide;
    if (edits && (edits->width != width || edits->height != height || edits->paint.size() != n ||
                  edits->value.size() != n || !edits->any()))
        edits = nullptr;

    // Where: the cells enlarged, with a person's paint: skin here, or none. Nothing more to do when no cell reaches
    // the mask at all and no weight is to be kept.
    bool painted = false, valued = false;
    if (edits) {
        for (size_t i = 0; i < n; ++i) {
            if (edits->paint[i] == kSkinPaintSkin) {
                up[i] = std::max(up[i], kPaintShare);
                painted = true;
            } else if (edits->paint[i] == kSkinPaintNotSkin) {
                up[i] = 0.0f;
            }
            valued = valued || edits->value[i] >= 0.0f;
        }
    }
    bool any = false;
    for (size_t i = 0; i < n && !any; ++i) any = up[i] > kWhereLow;
    if (!any && !valued) return mask;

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

    // The mask's last step, whichever way it was made: the weights a person's overlay keeps, then the mask's share of
    // the picture and the colour under it.
    auto finish = [&]() {
        double sw = 0.0, sl[3] = {0.0, 0.0, 0.0};
        for (size_t i = 0; i < n; ++i) {
            // The blur's sums can leave a value a rounding step outside 0 to 1, and a trace of weight far from skin.
            float& w = mask.weight[i];
            w = w < 1.0f / 1024.0f ? 0.0f : std::min(w, 1.0f);
            if (valued && edits->value[i] >= 0.0f) w = std::min(edits->value[i], 1.0f);
            sw += w;
            for (int k = 0; k < 3; ++k) sl[k] += (double)w * lab[i * 3 + k];
        }
        mask.share = sw / (double)n;
        if (sw > 0.0)
            for (int k = 0; k < 3; ++k) mask.skin_lab[k] = sl[k] / sw;
    };
    if (!any) {
        finish();
        return mask;
    }

    // The parts of the "where" that do not touch, numbered from 1 in the order a scan by rows meets them, each with its
    // largest cell share. One thread: a flood from each part's first pixel.
    std::vector<int> part(n, 0);
    std::vector<float> part_peak(1, 0.0f);
    std::vector<char> part_painted(1, 0);
    {
        std::vector<size_t> stack;
        for (size_t start = 0; start < n; ++start) {
            if (part[start] != 0 || !(up[start] > kWhereLow)) continue;
            const int id = (int)part_peak.size();
            part_peak.push_back(0.0f);
            part_painted.push_back(0);
            part[start] = id;
            stack.push_back(start);
            while (!stack.empty()) {
                const size_t i = stack.back();
                stack.pop_back();
                part_peak[(size_t)id] = std::max(part_peak[(size_t)id], up[i]);
                if (painted && edits->paint[i] == kSkinPaintSkin) part_painted[(size_t)id] = 1;
                const int x = (int)(i % (size_t)width), y = (int)(i / (size_t)width);
                const size_t next[4] = {i - 1, i + 1, i - (size_t)width, i + (size_t)width};
                const bool inside[4] = {x > 0, x + 1 < width, y > 0, y + 1 < height};
                for (int k = 0; k < 4; ++k)
                    if (inside[k] && part[next[k]] == 0 && up[next[k]] > kWhereLow) {
                        part[next[k]] = id;
                        stack.push_back(next[k]);
                    }
            }
        }
    }

    // What: the skin colours of this picture, from the pixels of the cells surely skin that have a skin hue.
    const int step = std::max(1, (int)std::lround(kSeedStep * scale));
    std::vector<float> seed_lab, seed_w;
    std::vector<int> seed_part;
    std::vector<char> seed_painted;
    for (int y = 0; y < height; y += step)
        for (int x = 0; x < width; x += step) {
            const size_t i = (size_t)y * width + x;
            const float where = clamp01f((up[i] - kWhereLow) / (kWhereHigh - kWhereLow));
            const Lab c = {lab[i * 3], lab[i * 3 + 1], lab[i * 3 + 2]};
            const float w = clamp01f((where - kSeedLow) / (1.0f - kSeedLow)) * hue_prior(c);
            if (w > 0.0f) {
                seed_lab.insert(seed_lab.end(), {c.L, c.a, c.b});
                seed_w.push_back(w);
                seed_part.push_back(part[i]);
                seed_painted.push_back(painted && edits->paint[i] == kSkinPaintSkin);
            }
        }
    // The picture's lines are fitted to the seeds the cells gave, as without paint. A picture with too few of those
    // has its lines from the painted seeds as well, when a person painted skin in: any seed will do then.
    double seeds = 0.0, seeds_all = 0.0;
    for (size_t k = 0; k < seed_w.size(); ++k) {
        seeds_all += seed_w[k];
        if (!seed_painted[k]) seeds += seed_w[k];
    }
    const bool own_seeds = seeds * step * step / (double)n >= kSeedShareMin;
    mask.colours.seed_share = (own_seeds ? seeds : seeds_all) * step * step / (double)n;
    if (!own_seeds && !(painted && seeds_all > 0.0)) {
        finish();
        return mask;
    }
    const double seed_share = mask.colours.seed_share;
    if (own_seeds && painted) {
        std::vector<float> cells_w = seed_w;
        for (size_t k = 0; k < cells_w.size(); ++k)
            if (seed_painted[k]) cells_w[k] = 0.0f;
        mask.colours = fit_colours(seed_lab, cells_w);
    } else {
        mask.colours = fit_colours(seed_lab, seed_w, !own_seeds);
    }
    mask.colours.seed_share = seed_share;
    if (!mask.colours.valid) {
        finish();
        return mask;
    }
    const SkinColours& m = mask.colours;
    const double det = m.cov[0] * m.cov[2] - m.cov[1] * m.cov[1];
    const double icov[3] = {m.cov[2] / det, -m.cov[1] / det, m.cov[0] / det};

    // The parts' own lines.
    struct PartColours {
        SkinColours m;
        double icov[3] = {1.0, 0.0, 1.0};
    };
    std::vector<PartColours> own(part_peak.size());
    if (part_peak.size() > 2 || (painted && own_seeds)) {   // with one part and no paint its seeds are the picture's
        std::vector<double> part_seeds(part_peak.size(), 0.0);
        for (size_t k = 0; k < seed_w.size(); ++k) part_seeds[(size_t)seed_part[k]] += seed_w[k];
        std::vector<float> pl, pw;
        for (size_t id = 1; id < part_peak.size(); ++id) {
            const double seeds_min = (part_painted[id] ? kPaintSeeds : kRegionSeeds) * scale * scale;
            if (part_peak[id] < kRegionPeak || part_seeds[id] * step * step < seeds_min) continue;
            pl.clear();
            pw.clear();
            for (size_t k = 0; k < seed_w.size(); ++k)
                if ((size_t)seed_part[k] == id) {
                    pl.insert(pl.end(), {seed_lab[k * 3], seed_lab[k * 3 + 1], seed_lab[k * 3 + 2]});
                    pw.push_back(seed_w[k]);
                }
            PartColours& o = own[id];
            o.m = fit_colours(pl, pw, part_painted[id] != 0);
            if (!o.m.valid) continue;
            const double d = o.m.cov[0] * o.m.cov[2] - o.m.cov[1] * o.m.cov[1];
            o.icov[0] = o.m.cov[2] / d;
            o.icov[1] = -o.m.cov[1] / d;
            o.icov[2] = o.m.cov[0] / d;
            ++mask.parts_with_own_colours;
        }
    }

    // The two together, the holes closed, then no more than the cells allow, and the edge softened.
    std::vector<float> w0(n), where(n), core(n), colour(n);
    // Each pixel alone: the same at any thread count. In the blurs' measurement (gaussian_blur).
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const size_t i = (size_t)y * width + x;
            where[i] = clamp01f((up[i] - kWhereLow) / (kWhereHigh - kWhereLow));
            core[i] = colour[i] = 0.0f;
            if (where[i] <= 0.0f) continue;
            core[i] = clamp01f((up[i] - kCoreLow) / kCoreSpan);
            const Lab c = {lab[i * 3], lab[i * 3 + 1], lab[i * 3 + 2]};
            float wc = colour_weight(c, m, icov);
            const PartColours& o = own[(size_t)part[i]];
            if (o.m.valid) wc = std::max(wc, colour_weight(c, o.m, o.icov) * hue_prior(c));
            colour[i] = wc;
        }
    }
    // The picture's edges, for the band the cells leave undecided: a pixel there with a skin colour stays only as far
    // as it is not cut off from the skin. Two costs per pixel, each the colour change (beyond what grain leaves) along
    // the cheapest path to a pixel surely skin, and to one surely not: a pixel beside a limb, on a road of the limb's
    // colour, reaches the road beyond the cells for nothing and the limb only across its outline, and goes; skin at
    // the end of a limb reaches the limb for nothing, and stays. Where neither is clearly dearer, nothing changes.
    // One thread: each sweep reads what it has just written.
    {
        const float far = kEdgeFar;
        std::vector<float> to_skin(n, far), to_rest(n, 0.0f);
        for (size_t i = 0; i < n; ++i) {
            if (where[i] <= 0.0f) continue;
            const float sure = colour[i] * clamp01f((up[i] - kEdgeSkinLow) / (kEdgeSkinHigh - kEdgeSkinLow));
            to_skin[i] = kEdgeUnsure * (1.0f - sure);
            const float not_skin = std::max(1.0f - where[i], (1.0f - colour[i]) * (1.0f - core[i]));
            to_rest[i] = kEdgeUnsure * (1.0f - not_skin);
        }
        auto step_cost = [&](size_t a, size_t b) {
            const float dl = lab[a * 3] - lab[b * 3], da = lab[a * 3 + 1] - lab[b * 3 + 1];
            const float db = lab[a * 3 + 2] - lab[b * 3 + 2];
            return std::max(0.0f, std::sqrt(dl * dl + da * da + db * db) - kEdgeGrain);
        };
        auto relax = [&](size_t i, size_t j) {
            const float c = step_cost(i, j);
            to_skin[i] = std::min(to_skin[i], to_skin[j] + c);
            to_rest[i] = std::min(to_rest[i], to_rest[j] + c);
        };
        for (int round = 0; round < kEdgeRounds; ++round) {
            for (int y = 0; y < height; ++y)
                for (int x = 0; x < width; ++x) {
                    const size_t i = (size_t)y * width + x;
                    if (where[i] <= 0.0f) continue;
                    if (x > 0) relax(i, i - 1);
                    if (y > 0) {
                        relax(i, i - (size_t)width);
                        if (x > 0) relax(i, i - (size_t)width - 1);
                        if (x + 1 < width) relax(i, i - (size_t)width + 1);
                    }
                }
            for (int y = height - 1; y >= 0; --y)
                for (int x = width - 1; x >= 0; --x) {
                    const size_t i = (size_t)y * width + x;
                    if (where[i] <= 0.0f) continue;
                    if (x + 1 < width) relax(i, i + 1);
                    if (y + 1 < height) {
                        relax(i, i + (size_t)width);
                        if (x + 1 < width) relax(i, i + (size_t)width + 1);
                        if (x > 0) relax(i, i + (size_t)width - 1);
                    }
                }
        }
        for (size_t i = 0; i < n; ++i) {
            if (where[i] <= 0.0f) {
                w0[i] = 0.0f;
                continue;
            }
            // What a person painted as skin stays.
            const bool kept = painted && edits->paint[i] == kSkinPaintSkin;
            const float cut = kept ? 0.0f : clamp01f((to_skin[i] - to_rest[i] - kEdgeLow) / kEdgeSpan);
            w0[i] = where[i] * (core[i] + (1.0f - core[i]) * colour[i] * (1.0f - cut));
        }
    }
    // Inside a person's fill, what the colours left out but skin encloses. A flood through the pixels that are not
    // skin, from those outside the fill and from the picture's border: a painted pixel it does not reach is enclosed.
    // One thread.
    if (painted) {
        std::vector<char> open(n, 0);
        std::vector<size_t> stack;
        auto low = [&](size_t i) { return !(w0[i] > kEnclosing); };
        for (int y = 0; y < height; ++y)
            for (int x = 0; x < width; ++x) {
                const size_t i = (size_t)y * width + x;
                const bool border = x == 0 || y == 0 || x + 1 == width || y + 1 == height;
                if (low(i) && (border || edits->paint[i] != kSkinPaintSkin)) {
                    open[i] = 1;
                    stack.push_back(i);
                }
            }
        while (!stack.empty()) {
            const size_t i = stack.back();
            stack.pop_back();
            const int x = (int)(i % (size_t)width), y = (int)(i / (size_t)width);
            const size_t next[4] = {i - 1, i + 1, i - (size_t)width, i + (size_t)width};
            const bool inside[4] = {x > 0, x + 1 < width, y > 0, y + 1 < height};
            for (int k = 0; k < 4; ++k)
                if (inside[k] && !open[next[k]] && low(next[k])) {
                    open[next[k]] = 1;
                    stack.push_back(next[k]);
                }
        }
        for (size_t i = 0; i < n; ++i)
            if (edits->paint[i] == kSkinPaintSkin && low(i) && !open[i]) w0[i] = where[i];
    }
    std::vector<float> closed = w0;
    const int r = std::max(1, (int)std::lround(kCloseRadius * scale));
    square_extreme(closed, width, height, r, true);
    square_extreme(closed, width, height, r, false);
    for (size_t i = 0; i < n; ++i) mask.weight[i] = std::min(where[i], std::max(w0[i], closed[i]));
    gaussian_blur(mask.weight, width, height, kEdgeBlur * scale);
    finish();
    return mask;
}

std::vector<uint8_t> skin_overlay(const uint8_t* rgb, const SkinMask& mask) {
    if (!rgb || mask.width < 1 || mask.height < 1) return {};
    const size_t n = (size_t)mask.width * mask.height;
    if (mask.weight.size() != n) return {};
    std::vector<uint8_t> out(n * 3);
    const float green[3] = {0.0f, 255.0f, 0.0f};
    for (size_t i = 0; i < n; ++i) {
        const float t = kSkinOverlayTint * clamp01f(mask.weight[i]);
        for (int c = 0; c < 3; ++c) {
            const float p = (float)rgb[i * 3 + c];
            out[i * 3 + c] = (uint8_t)std::lround(p + t * (green[c] - p));
        }
    }
    return out;
}

std::vector<uint8_t> skin_overlay_resized(const uint16_t* pixels, int width, int height, int channels, int out_w,
                                          int out_h) {
    if (out_w < 1 || out_h < 1) return {};
    std::vector<uint8_t> out((size_t)out_w * out_h * 3, 0);
    if (!pixels || width < 1 || height < 1 || channels < 1) return out;
    auto sample = [&](int x, int y, int c) {
        return (double)pixels[((size_t)y * width + x) * channels + (channels >= 3 ? c : 0)];
    };
    const double sx = (double)width / out_w, sy = (double)height / out_h;
    for (int y = 0; y < out_h; ++y) {
        for (int x = 0; x < out_w; ++x) {
            double v[3] = {0.0, 0.0, 0.0};
            if (sx >= 1.0 && sy >= 1.0) {
                // The file's pixels this one covers: at least one each way.
                const int x0 = std::min((int)std::floor(x * sx), width - 1);
                const int y0 = std::min((int)std::floor(y * sy), height - 1);
                const int x1 = std::min(std::max((int)std::ceil((x + 1) * sx), x0 + 1), width);
                const int y1 = std::min(std::max((int)std::ceil((y + 1) * sy), y0 + 1), height);
                for (int j = y0; j < y1; ++j)
                    for (int i = x0; i < x1; ++i)
                        for (int c = 0; c < 3; ++c) v[c] += sample(i, j, c);
                for (int c = 0; c < 3; ++c) v[c] /= (double)(x1 - x0) * (y1 - y0);
            } else {
                const double fx = std::min(std::max((x + 0.5) * sx - 0.5, 0.0), (double)(width - 1));
                const double fy = std::min(std::max((y + 0.5) * sy - 0.5, 0.0), (double)(height - 1));
                const int x0 = (int)fx, y0 = (int)fy;
                const int x1 = std::min(x0 + 1, width - 1), y1 = std::min(y0 + 1, height - 1);
                const double tx = fx - x0, ty = fy - y0;
                for (int c = 0; c < 3; ++c)
                    v[c] = (1.0 - ty) * ((1.0 - tx) * sample(x0, y0, c) + tx * sample(x1, y0, c)) +
                           ty * ((1.0 - tx) * sample(x0, y1, c) + tx * sample(x1, y1, c));
            }
            for (int c = 0; c < 3; ++c)
                out[((size_t)y * out_w + x) * 3 + c] = (uint8_t)std::min(255L, std::lround(v[c] / 257.0));
        }
    }
    return out;
}

SkinEdits read_skin_overlay(const uint8_t* rgb, const SkinMask& own, const uint8_t* overlay) {
    SkinEdits e;
    if (own.width < 1 || own.height < 1) return e;
    e.width = own.width;
    e.height = own.height;
    const int width = own.width, height = own.height;
    const size_t n = (size_t)width * height;
    e.paint.assign(n, (uint8_t)kSkinPaintNone);
    e.value.assign(n, -1.0f);
    if (!rgb || !overlay || n == 0 || own.weight.size() != n) return e;
    std::vector<uint8_t> mine = skin_overlay(rgb, own);
    // The median, over the picture, of a pixel's largest difference to the stage's own overlay.
    auto median_difference = [&](const uint8_t* file) {
        std::vector<size_t> differ(256, 0);
        for (size_t i = 0; i < n; ++i) {
            int d = 0;
            for (int c = 0; c < 3; ++c) d = std::max(d, std::abs((int)file[i * 3 + c] - (int)mine[i * 3 + c]));
            ++differ[(size_t)d];
        }
        size_t below = 0;
        for (int d = 0; d < 256; ++d) {
            below += differ[(size_t)d];
            if (below * 2 >= n) return d;
        }
        return 255;
    };
    // A file that is not the overlay's own values where nobody painted: all of it read through a blur.
    std::vector<uint8_t> soft_rgb, soft_file;
    std::vector<float> soft_weight;
    const uint8_t* p8 = rgb;
    const uint8_t* o8 = overlay;
    const float* w_own = own.weight.data();
    float weak = kOverlayWeakExact;
    if (median_difference(overlay) > kOverlayExact) {
        weak = kOverlayWeak;
        const double sigma = kOverlayBlur * std::max(width, height) / kSkinMaskSide;
        std::vector<float> plane(n);
        auto soften = [&](const uint8_t* src, std::vector<uint8_t>& dst) {
            dst.resize(n * 3);
            for (int c = 0; c < 3; ++c) {
                for (size_t i = 0; i < n; ++i) plane[i] = (float)src[i * 3 + c];
                gaussian_blur(plane, width, height, sigma);
                for (size_t i = 0; i < n; ++i)
                    dst[i * 3 + c] = (uint8_t)std::min(255L, std::max(0L, std::lround(plane[i])));
            }
        };
        soften(rgb, soft_rgb);
        soften(overlay, soft_file);
        std::vector<uint8_t> soft_mine;
        soften(mine.data(), soft_mine);
        mine.swap(soft_mine);
        soft_weight = own.weight;
        gaussian_blur(soft_weight, width, height, sigma);
        p8 = soft_rgb.data();
        o8 = soft_file.data();
        w_own = soft_weight.data();
    }
    e.difference = median_difference(o8);

    std::vector<float> faint(n, -1.0f);   // a weight that differs a little: kept beside one that differs clearly
    std::vector<size_t> stack;
    for (size_t i = 0; i < n; ++i) {
        const uint8_t* o = o8 + i * 3;
        int d = 0;
        for (int c = 0; c < 3; ++c) d = std::max(d, std::abs((int)o[c] - (int)mine[i * 3 + c]));
        const bool touched = d > kOverlaySame;
        // Where the pixel lies on the way from the picture's to green, and how far beside that line.
        const float p[3] = {(float)p8[i * 3], (float)p8[i * 3 + 1], (float)p8[i * 3 + 2]};
        const float v[3] = {-p[0], 255.0f - p[1], -p[2]};
        const float q[3] = {o[0] - p[0], o[1] - p[1], o[2] - p[2]};
        const float vv = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
        float along = 0.0f, beside = 1e9f;
        if (vv > kOverlayPaintLine * kOverlayPaintLine) {   // a pixel that is green already shows no tint
            along = (q[0] * v[0] + q[1] * v[1] + q[2] * v[2]) / vv;
            beside = std::sqrt(std::max(0.0f, q[0] * q[0] + q[1] * q[1] + q[2] * q[2] - along * along * vv));
        }
        const int green_over = (int)o[1] - std::max((int)o[0], (int)o[2]);
        const int red_over = (int)o[0] - std::max((int)o[1], (int)o[2]);
        if (beside <= kOverlayLine && along >= -0.1f && along <= kOverlayPaint) {
            const float w = clamp01f(along / kSkinOverlayTint);
            const float differs = std::fabs(w - w_own[i]);
            if (touched && differs > kOverlayValue) {
                e.value[i] = w;
                stack.push_back(i);
            } else if (differs > weak) {
                faint[i] = w;
            }
        } else if (!touched) {
            continue;
        } else if ((beside <= kOverlayPaintLine && along > kOverlayPaint) ||
                   (d >= kPaintStep && o[1] >= kPaintLevel && green_over >= kPaintOver)) {
            e.paint[i] = kSkinPaintSkin;
        } else if (d >= kPaintStep && o[0] >= kPaintLevel && red_over >= kPaintOver) {
            e.paint[i] = kSkinPaintNotSkin;
        } else {
            e.paint[i] = 255;   // not read; cleared below
        }
    }
    // Two floods, each on one thread. The first gives a correction made earlier its faint edge: from the weights that
    // differ clearly through those that differ a little.
    auto flood = [&](const std::function<bool(size_t)>& take) {
        while (!stack.empty()) {
            const size_t i = stack.back();
            stack.pop_back();
            const int x = (int)(i % (size_t)width), y = (int)(i / (size_t)width);
            const size_t next[4] = {i - 1, i + 1, i - (size_t)width, i + (size_t)width};
            const bool inside[4] = {x > 0, x + 1 < width, y > 0, y + 1 < height};
            for (int k = 0; k < 4; ++k)
                if (inside[k] && take(next[k])) stack.push_back(next[k]);
        }
    };
    flood([&](size_t i) {
        if (!(faint[i] >= 0.0f)) return false;
        e.value[i] = faint[i];
        faint[i] = -1.0f;
        return true;
    });
    // The second: a soft brush, or the blur above, leaves a rim around green paint that reads as weights. Those are
    // the paint's edge, not a correction made earlier: a weight above the stage's own that touches green paint,
    // directly or through others, is paint as well, and is trimmed with it.
    for (size_t i = 0; i < n; ++i)
        if (e.paint[i] == kSkinPaintSkin) stack.push_back(i);
    flood([&](size_t i) {
        if (!(e.value[i] >= 0.0f && e.value[i] > w_own[i])) return false;
        e.value[i] = -1.0f;
        e.paint[i] = kSkinPaintSkin;
        return true;
    });
    size_t skin = 0, not_skin = 0, valued = 0, unread = 0;
    for (size_t i = 0; i < n; ++i) {
        skin += e.paint[i] == kSkinPaintSkin;
        not_skin += e.paint[i] == kSkinPaintNotSkin;
        valued += e.value[i] >= 0.0f;
        if (e.paint[i] == 255) {
            ++unread;
            e.paint[i] = kSkinPaintNone;
        }
    }
    e.skin_share = (double)skin / (double)n;
    e.not_skin_share = (double)not_skin / (double)n;
    e.value_share = (double)valued / (double)n;
    e.unread_share = (double)unread / (double)n;
    return e;
}

std::vector<float> skin_mask_cells(const SkinMask& mask, int grid_w, int grid_h) {
    std::vector<float> cells((size_t)std::max(grid_w, 0) * std::max(grid_h, 0), 0.0f);
    if (grid_w < 1 || grid_h < 1 || mask.width < 1 || mask.height < 1 ||
        mask.weight.size() != (size_t)mask.width * mask.height)
        return cells;
    for (int gy = 0; gy < grid_h; ++gy) {
        const int y0 = (int)((long long)gy * mask.height / grid_h);
        const int y1 = std::max(y0 + 1, (int)((long long)(gy + 1) * mask.height / grid_h));
        for (int gx = 0; gx < grid_w; ++gx) {
            const int x0 = (int)((long long)gx * mask.width / grid_w);
            const int x1 = std::max(x0 + 1, (int)((long long)(gx + 1) * mask.width / grid_w));
            double s = 0.0;
            int count = 0;
            for (int y = y0; y < y1 && y < mask.height; ++y)
                for (int x = x0; x < x1 && x < mask.width; ++x, ++count) s += mask.weight[(size_t)y * mask.width + x];
            cells[(size_t)gy * grid_w + gx] = count ? (float)(s / count) : 0.0f;
        }
    }
    return cells;
}

std::vector<uint8_t> skin_preview(const uint16_t* pixels, int width, int height, int channels, SkinEncoding encoding,
                                  const WideOutput* wide, int max_side, int& out_w, int& out_h) {
    out_w = out_h = 0;
    if (!pixels || width < 1 || height < 1 || channels < 3 || max_side < 1) return {};
    const int long_side = std::max(width, height);
    const double f = long_side > max_side ? (double)max_side / long_side : 1.0;
    out_w = std::max(1, (int)std::lround(width * f));
    out_h = std::max(1, (int)std::lround(height * f));
    const std::vector<float> lin = decode_table(encoding, wide);
    const WideMatrices wm(encoding == kSkinWide ? wide : nullptr);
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
            if (encoding == kSkinWide) v = mul3(wm.from_wide, v);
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
    if (!pixels || width < 1 || height < 1 || channels < 3) return a;
    a.pixels = (long long)width * height;
    const std::vector<float> lin = decode_table(encoding, wide);
    const WideMatrices wm(encoding == kSkinWide ? wide : nullptr);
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
                Rgb t = encoding == kSkinWide ? mul3(wm.from_wide, v) : v;
                t = turn(t, 1.0f + move.saturation * w, move.hue * w * (pi / 180.0f));
                if (encoding == kSkinWide) t = mul3(wm.to_wide, t);
                v = hold_in_range(v, t);   // in the output's own primaries, where its black and white are
            }
            v = {clamp01f(v.r), clamp01f(v.g), clamp01f(v.b)};
            if (encoding == kSkinSrgb) v = {srgb_encode(v.r), srgb_encode(v.g), srgb_encode(v.b)};
            else if (encoding == kSkinWide)
                v = {std::pow(v.r, wide->inv_gamma), std::pow(v.g, wide->inv_gamma), std::pow(v.b, wide->inv_gamma)};
            uint16_t q[3] = {quantize_u16(clamp01f(v.r)), quantize_u16(clamp01f(v.g)), quantize_u16(clamp01f(v.b))};
            // The shoulder and the range hold keep a value inside the range, but rounding to a code can still land a
            // channel one code from an end on that end (one pixel of 40 million on a TriLED scene, measured). A
            // channel that was not at white or black is not put there.
            for (int c = 0; c < 3; ++c) {
                if (q[c] == 65535 && p[c] != 65535) q[c] = 65534;
                if (q[c] == 0 && p[c] != 0) q[c] = 1;
            }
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
    double dh = (std::atan2(t[2], t[1]) - std::atan2(mask.skin_lab[2], mask.skin_lab[1])) *
                (180.0 / 3.14159265358979323846);
    while (dh > 180.0) dh -= 360.0;
    while (dh < -180.0) dh += 360.0;
    move.hue += (float)(strength * dh);
    move.saturation += (float)(strength * (c_target / c_skin - 1.0));
    if (target_lab)
        for (int k = 0; k < 3; ++k) target_lab[k] = t[k];
    return true;
}

}  // namespace negicc
