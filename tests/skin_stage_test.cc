// The skin stage (convert/skin_stage.h, neg_process --skin) on small synthetic pictures: the mask takes the skin the
// cells point at and not a wall of the same colour elsewhere, a shadow deep inside skin moves with it, a picture
// without cells or without a skin hue gets no mask, a pixel outside the mask is not written, a lift clips nothing and
// a cut keeps white, hue and saturation move as stated, and the Portra setting reads its move from the field. Also
// the skin head's file: its own magic, refused as a neutral head and the other way round. And what is around the
// stage: the cells reduced for a crop smaller than the grid, no tile of no pixels on a narrow crop, a value that is not
// a number, sizes below one and a null WideOutput at the library's entry points, the overlay's TIFF, and --skin's
// files on the command line (mask_out never the picture or an input, however named).
#include "cli/options.h"
#include "convert/skin_stage.h"
#include "output/image_writer.h"
#include "search/dinov3_engine.h"

#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace negicc;

namespace {

int failures = 0;
#define CHECK(cond, ...)                                  \
    do {                                                  \
        if (!(cond)) {                                    \
            ++failures;                                   \
            std::printf("FAILED %s:%d: ", __FILE__, __LINE__); \
            std::printf(__VA_ARGS__);                     \
            std::printf("\n");                            \
        }                                                 \
    } while (0)

constexpr int W = 384, H = 256, CELL = 16, GW = W / CELL, GH = H / CELL;
// The skin: an ellipse left of the middle. A wall of its colour: a block at the right edge, with no cell on it.
constexpr double CX = 130.0, CY = 128.0, RX = 70.0, RY = 90.0;
inline bool in_skin(int x, int y) {
    const double dx = (x + 0.5 - CX) / RX, dy = (y + 0.5 - CY) / RY;
    return dx * dx + dy * dy < 1.0;
}
inline bool in_wall(int x, int y) { return x >= 320 && y >= 40 && y < 216; }
inline bool in_shadow(int x, int y) { return x >= 118 && x < 142 && y >= 116 && y < 140; }

struct Scene {
    std::vector<uint8_t> rgb;      // 8-bit sRGB
    std::vector<float> cells;      // the share of each cell inside the ellipse
};

// skin_tone: the skin's sRGB at mid lightness. The skin shades from dark at the top to light at the bottom. The hair
// above it is brown, a skin hue, unless grey_hair.
Scene scene(const uint8_t skin_tone[3], bool with_cells, bool grey_hair = false) {
    Scene s;
    s.rgb.resize((size_t)W * H * 3);
    s.cells.assign((size_t)GW * GH, 0.0f);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            uint8_t* p = &s.rgb[((size_t)y * W + x) * 3];
            if (in_skin(x, y) || in_wall(x, y)) {
                const double shade = in_shadow(x, y) && in_skin(x, y) ? 0.35 : 0.7 + 0.6 * y / H;
                for (int c = 0; c < 3; ++c) p[c] = (uint8_t)std::min(255.0, skin_tone[c] * shade);
            } else if (y < 40) {
                p[0] = 40; p[1] = grey_hair ? 40 : 28; p[2] = grey_hair ? 40 : 22;      // hair above
            } else if (x < 60) {
                p[0] = 60; p[1] = 110; p[2] = 60;     // foliage
            } else {
                p[0] = 70; p[1] = 90; p[2] = 150;     // cloth
            }
            if (with_cells && in_skin(x, y)) s.cells[(size_t)(y / CELL) * GW + x / CELL] += 1.0f / (CELL * CELL);
        }
    return s;
}

std::vector<uint16_t> to16(const std::vector<uint8_t>& rgb) {
    std::vector<uint16_t> out(rgb.size());
    for (size_t i = 0; i < rgb.size(); ++i) out[i] = (uint16_t)(rgb[i] * 257);
    return out;
}

Lab lab16(const uint16_t* p) { return srgb_to_lab({p[0] / 65535.0f, p[1] / 65535.0f, p[2] / 65535.0f}); }

void mask_tests() {
    const uint8_t tone[3] = {200, 140, 115};
    const Scene s = scene(tone, true);
    const SkinMask m = build_skin_mask(s.rgb.data(), W, H, s.cells.data(), GW, GH);
    CHECK(!m.empty() && m.colours.valid, "a picture with skin under sure cells has a mask");
    double in = 0.0, wall = 0.0, cloth = 0.0, shadow = 0.0;
    long long n_in = 0, n_wall = 0, n_cloth = 0, n_shadow = 0;
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            const float w = m.weight[(size_t)y * W + x];
            const double dx = (x + 0.5 - CX) / RX, dy = (y + 0.5 - CY) / RY, d = std::sqrt(dx * dx + dy * dy);
            if (in_shadow(x, y)) { shadow += w; ++n_shadow; }
            else if (d < 0.8) { in += w; ++n_in; }
            if (in_wall(x, y)) { wall += w; ++n_wall; }
            if (d > 1.25 && !in_wall(x, y)) { cloth += w; ++n_cloth; }
        }
    CHECK(in / n_in > 0.97, "the inside of the skin is in the mask (mean weight %.3f)", in / n_in);
    CHECK(shadow / n_shadow > 0.9, "a shadow deep inside skin moves with it (mean weight %.3f)", shadow / n_shadow);
    CHECK(wall == 0.0, "a wall of skin's colour without cells stays out (weight sum %.3f)", wall);
    CHECK(cloth / n_cloth < 0.002, "what is not skin stays out (mean weight %.5f)", cloth / n_cloth);
    CHECK(m.share > 0.15 && m.share < 0.25, "the mask is about the ellipse's share of the picture (%.3f)", m.share);
    CHECK(std::fabs(m.at(0, 0, W, H) - m.weight[0]) < 1e-6f, "at the mask's own size a pixel reads its weight");
    CHECK(m.at(2 * 130, 2 * 128, 2 * W, 2 * H) > 0.97f, "a picture twice the size reads the mask between its pixels");

    // No cell: no mask, whatever the colours.
    const Scene none = scene(tone, false);
    const SkinMask m0 = build_skin_mask(none.rgb.data(), W, H, none.cells.data(), GW, GH);
    CHECK(m0.empty(), "no cell says skin: no mask");
    for (const float w : m0.weight) if (w != 0.0f) { CHECK(false, "an empty mask has no weight"); break; }

    // Cells that say skin on something with no skin hue (blue), in a picture with no skin hue anywhere: nothing to
    // fit the colours to, no mask.
    const uint8_t blue[3] = {60, 90, 170};
    const Scene odd = scene(blue, true, true);
    const SkinMask m1 = build_skin_mask(odd.rgb.data(), W, H, odd.cells.data(), GW, GH);
    CHECK(m1.empty() && !m1.colours.valid, "cells without a skin hue under them: no mask");
}

// A second piece of skin apart from the first and in other light: a thin sunlit bar, yellower and lighter than the
// lines the shaded ellipse sets, under cells that are three quarters skin (too few for the cells to decide alone).
void part_tests() {
    const uint8_t tone[3] = {200, 140, 115};
    Scene s = scene(tone, true);
    const int x0 = 244, x1 = 256, y0 = 64, y1 = 192;
    for (int y = y0; y < y1; ++y)
        for (int x = x0; x < x1; ++x) {
            uint8_t* p = &s.rgb[((size_t)y * W + x) * 3];
            const double shade = 0.9 + 0.1 * (y - y0) / (y1 - y0);
            p[0] = (uint8_t)(250 * shade); p[1] = (uint8_t)(205 * shade); p[2] = (uint8_t)(140 * shade);
            s.cells[(size_t)(y / CELL) * GW + x / CELL] += 1.0f / (CELL * CELL);
        }
    const SkinMask m = build_skin_mask(s.rgb.data(), W, H, s.cells.data(), GW, GH);
    CHECK(m.parts_with_own_colours == 2, "the ellipse and the bar each get lines of their own (%d parts)",
          m.parts_with_own_colours);
    double bar = 0.0, wall = 0.0, in = 0.0;
    long long n_bar = 0, n_in = 0;
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            const float w = m.weight[(size_t)y * W + x];
            if (x >= x0 + 3 && x < x1 - 3 && y >= y0 + 16 && y < y1 - 16) { bar += w; ++n_bar; }
            if (in_wall(x, y)) wall += w;
            const double dx = (x + 0.5 - CX) / RX, dy = (y + 0.5 - CY) / RY;
            if (!in_shadow(x, y) && std::sqrt(dx * dx + dy * dy) < 0.8) { in += w; ++n_in; }
        }
    CHECK(bar / n_bar > 0.9, "skin in other light, apart from the rest, is in the mask (mean weight %.3f)", bar / n_bar);
    CHECK(in / n_in > 0.97, "and the first piece is as before (mean weight %.3f)", in / n_in);
    CHECK(wall == 0.0, "a wall of skin's colour without cells still stays out (weight sum %.3f)", wall);

    // One piece only: no lines of its own beside the picture's.
    const Scene one = scene(tone, true);
    CHECK(build_skin_mask(one.rgb.data(), W, H, one.cells.data(), GW, GH).parts_with_own_colours == 0,
          "one piece of skin has the picture's lines alone");
}

// A solid rectangle of one colour painted on an overlay.
void paint(std::vector<uint8_t>& overlay, int x0, int y0, int x1, int y1, uint8_t r, uint8_t g, uint8_t b) {
    for (int y = y0; y < y1; ++y)
        for (int x = x0; x < x1; ++x) {
            uint8_t* p = &overlay[((size_t)y * W + x) * 3];
            p[0] = r; p[1] = g; p[2] = b;
        }
}

double mean_weight(const SkinMask& m, int x0, int y0, int x1, int y1) {
    double s = 0.0;
    for (int y = y0; y < y1; ++y)
        for (int x = x0; x < x1; ++x) s += m.weight[(size_t)y * W + x];
    return s / ((double)(x1 - x0) * (y1 - y0));
}

// The mask as an overlay, and a person's corrections painted on it and read back.
void overlay_tests() {
    const uint8_t tone[3] = {200, 140, 115};
    const Scene s = scene(tone, true);
    const SkinMask own = build_skin_mask(s.rgb.data(), W, H, s.cells.data(), GW, GH);
    const std::vector<uint8_t> shown = skin_overlay(s.rgb.data(), own);
    const size_t mid = ((size_t)128 * W + 100) * 3, cloth = ((size_t)128 * W + 260) * 3;
    CHECK(shown[mid] < s.rgb[mid] - 60 && shown[mid + 1] > s.rgb[mid + 1] + 40, "the overlay is green on the skin");
    CHECK(shown[cloth] == s.rgb[cloth] && shown[cloth + 1] == s.rgb[cloth + 1] && shown[cloth + 2] == s.rgb[cloth + 2],
          "and the picture itself elsewhere");

    // Untouched: nothing to read, and the mask made with it is the stage's own.
    const SkinEdits none = read_skin_overlay(s.rgb.data(), own, shown.data());
    CHECK(!none.any() && none.unread_share == 0.0 && none.difference == 0.0,
          "an overlay nobody painted on holds no correction (skin %.4f, not skin %.4f, kept %.4f, not read %.4f)",
          none.skin_share, none.not_skin_share, none.value_share, none.unread_share);
    const SkinMask same = build_skin_mask(s.rgb.data(), W, H, s.cells.data(), GW, GH, &none);
    CHECK(same.weight == own.weight, "and leaves the mask as it is");

    // Green over the wall of skin's colour, roughly: the fill runs over the cloth beside it. Red over a piece of the
    // ellipse. Blue somewhere else.
    std::vector<uint8_t> painted = shown;
    paint(painted, 296, 30, W, 226, 0, 255, 0);
    paint(painted, 80, 60, 130, 110, 255, 0, 0);
    paint(painted, 230, 100, 250, 120, 0, 0, 255);
    const SkinEdits e = read_skin_overlay(s.rgb.data(), own, painted.data());
    const double px = (double)W * H;
    CHECK(std::fabs(e.skin_share - (W - 296) * 196 / px) < 1e-9, "green paint is read as skin (%.4f)", e.skin_share);
    CHECK(std::fabs(e.not_skin_share - 50 * 50 / px) < 1e-9, "red paint as not skin (%.4f)", e.not_skin_share);
    CHECK(std::fabs(e.unread_share - 20 * 20 / px) < 1e-9, "another colour is not read (%.4f)", e.unread_share);
    CHECK(e.value_share == 0.0 && e.difference == 0.0, "and the rest is the picture's own");
    const SkinMask fixed = build_skin_mask(s.rgb.data(), W, H, s.cells.data(), GW, GH, &e);
    CHECK(mean_weight(fixed, 326, 48, W - 6, 208) > 0.95, "skin painted in is in the mask (mean weight %.3f)",
          mean_weight(fixed, 326, 48, W - 6, 208));
    CHECK(mean_weight(fixed, 296, 30, 314, 226) < 0.01, "the cloth under the same fill is not (mean weight %.4f)",
          mean_weight(fixed, 296, 30, 314, 226));
    CHECK(mean_weight(fixed, 86, 66, 124, 104) == 0.0, "skin painted out has no weight (mean %.4f)",
          mean_weight(fixed, 86, 66, 124, 104));
    CHECK(mean_weight(fixed, 100, 150, 160, 190) > 0.97, "the skin not painted on is as before (mean weight %.3f)",
          mean_weight(fixed, 100, 150, 160, 190));
    CHECK(mean_weight(fixed, 230, 100, 250, 120) == 0.0, "nothing where the paint was not read");

    // The corrected mask's overlay read again, with no new paint: the same mask.
    const std::vector<uint8_t> shown2 = skin_overlay(s.rgb.data(), fixed);
    const SkinEdits again = read_skin_overlay(s.rgb.data(), own, shown2.data());
    CHECK(again.skin_share == 0.0 && again.not_skin_share == 0.0 && again.unread_share == 0.0 &&
              again.value_share > 0.0,
          "a corrected overlay holds its corrections as weights (kept %.4f, paint %.4f, not read %.4f)",
          again.value_share, again.skin_share + again.not_skin_share, again.unread_share);
    const SkinMask kept = build_skin_mask(s.rgb.data(), W, H, s.cells.data(), GW, GH, &again);
    double sum = 0.0, worst = 0.0;
    for (size_t i = 0; i < kept.weight.size(); ++i) {
        const double d = std::fabs(kept.weight[i] - fixed.weight[i]);
        sum += d;
        worst = std::max(worst, d);
    }
    CHECK(sum / kept.weight.size() < 0.001 && worst < 0.16,
          "and gives the corrected mask again (mean difference %.5f, largest %.3f)", sum / kept.weight.size(), worst);

    // The same painted overlay as a file that does not keep its values (a JPEG's errors, here a fixed pattern of up to
    // 6 codes on every sample), with a soft edge on the green: read through the blur, it says the same.
    std::vector<uint8_t> lossy = painted;
    for (int y = 30; y < 226; ++y)
        for (int c = 0; c < 3; ++c) {   // the paint's left edge half way to the picture
            const size_t at = ((size_t)y * W + 295) * 3 + c;
            lossy[at] = (uint8_t)((shown[at] + (c == 1 ? 255 : 0)) / 2);
        }
    uint32_t state = 12345u;
    for (uint8_t& v : lossy) {
        state = state * 1664525u + 1013904223u;
        v = (uint8_t)std::min(255, std::max(0, (int)v + (int)((state >> 24) % 13) - 6));
    }
    const SkinEdits el = read_skin_overlay(s.rgb.data(), own, lossy.data());
    // (At this picture's size the blur is a third of a pixel, so the difference stays near the errors' own.)
    CHECK(el.difference > 1.0 && el.difference <= kSkinOverlayDifferenceMax,
          "a file with a JPEG's errors is still this picture's (difference %.0f)", el.difference);
    CHECK(std::fabs(el.skin_share - e.skin_share) < 0.01 && std::fabs(el.not_skin_share - e.not_skin_share) < 0.004 &&
              el.value_share < 0.002,
          "and holds the same paint (skin %.4f for %.4f, not skin %.4f for %.4f, kept %.4f)", el.skin_share,
          e.skin_share, el.not_skin_share, e.not_skin_share, el.value_share);
    const SkinMask fixed_l = build_skin_mask(s.rgb.data(), W, H, s.cells.data(), GW, GH, &el);
    CHECK(mean_weight(fixed_l, 326, 48, W - 6, 208) > 0.95 && mean_weight(fixed_l, 296, 46, 312, 210) < 0.01 &&
              mean_weight(fixed_l, 88, 68, 122, 102) == 0.0 && mean_weight(fixed_l, 100, 150, 160, 190) > 0.97,
          "with the same mask from it (painted in %.3f, cloth %.4f, painted out %.4f, the rest %.3f)",
          mean_weight(fixed_l, 326, 48, W - 6, 208), mean_weight(fixed_l, 296, 46, 312, 210),
          mean_weight(fixed_l, 88, 68, 122, 102), mean_weight(fixed_l, 100, 150, 160, 190));

    // No cell at all, and the skin painted in by hand.
    const Scene bare = scene(tone, false);
    const SkinMask empty = build_skin_mask(bare.rgb.data(), W, H, bare.cells.data(), GW, GH);
    std::vector<uint8_t> by_hand = skin_overlay(bare.rgb.data(), empty);
    CHECK(by_hand == bare.rgb, "an empty mask's overlay is the picture");
    paint(by_hand, 50, 30, 210, 226, 0, 255, 0);
    const SkinEdits hand = read_skin_overlay(bare.rgb.data(), empty, by_hand.data());
    const SkinMask manual = build_skin_mask(bare.rgb.data(), W, H, bare.cells.data(), GW, GH, &hand);
    CHECK(!manual.empty() && mean_weight(manual, 100, 150, 160, 190) > 0.95,
          "skin the cells missed altogether can be painted in (mean weight %.3f)",
          mean_weight(manual, 100, 150, 160, 190));
    CHECK(mean_weight(manual, 122, 120, 138, 136) > 0.95, "with the shadow the skin encloses (mean weight %.3f)",
          mean_weight(manual, 122, 120, 138, 136));
    CHECK(mean_weight(manual, 52, 180, 58, 224) < 0.01 && mean_weight(manual, 180, 32, 208, 38) < 0.01,
          "without the foliage and the hair under the fill (%.4f, %.4f)", mean_weight(manual, 52, 180, 58, 224),
          mean_weight(manual, 180, 32, 208, 38));
    const std::vector<float> cells = skin_mask_cells(manual, GW, GH);
    CHECK(cells.size() == (size_t)GW * GH && cells[(size_t)(170 / CELL) * GW + 130 / CELL] > 0.95f &&
              cells[(size_t)(128 / CELL) * GW + 260 / CELL] == 0.0f,
          "the mask's share of a cell: all of one inside the skin, none of one on the cloth");

    // An overlay of another picture (this one a third lighter) is told apart.
    std::vector<uint8_t> other = shown;
    for (uint8_t& v : other) v = (uint8_t)std::min(255, v * 4 / 3);
    CHECK(read_skin_overlay(s.rgb.data(), own, other.data()).difference > kSkinOverlayDifferenceMax,
          "an overlay of another rendering is not this picture's (difference %.0f)",
          read_skin_overlay(s.rgb.data(), own, other.data()).difference);

    // A file of another size: twice as large, each pixel four times, comes back as it was.
    std::vector<uint16_t> big((size_t)W * 2 * H * 2 * 3);
    for (int y = 0; y < 2 * H; ++y)
        for (int x = 0; x < 2 * W; ++x)
            for (int c = 0; c < 3; ++c)
                big[((size_t)y * 2 * W + x) * 3 + c] = (uint16_t)(painted[((size_t)(y / 2) * W + x / 2) * 3 + c] * 257);
    CHECK(skin_overlay_resized(big.data(), 2 * W, 2 * H, 3, W, H) == painted, "a file twice the size reads the same");
    const std::vector<uint16_t> same16 = to16(painted);
    CHECK(skin_overlay_resized(same16.data(), W, H, 3, W, H) == painted, "and one of the mask's size as it is");
}

// The closer looks. A head that sees what a real one does: the share of each cell of its window that is skin, with
// 32 cells across the window whatever its size, so that a small disc is a trace in the whole frame and skin in a
// tile.
constexpr int FW = 2048, FH = 1536;
struct Disc {
    double x, y, r;
};
SkinCells disc_cells(const std::vector<Disc>& discs, int x0, int y0, int w, int h) {
    SkinCells c;
    c.grid_w = 32;
    c.grid_h = 24;
    c.share.assign(32 * 24, 0.0f);
    const int cw = w / 32, ch = h / 24;
    for (int gy = 0; gy < 24; ++gy)
        for (int gx = 0; gx < 32; ++gx) {
            int in = 0;
            for (int y = 0; y < ch; ++y)
                for (int x = 0; x < cw; ++x) {
                    const double px = x0 + gx * cw + x + 0.5, py = y0 + gy * ch + y + 0.5;
                    for (const Disc& d : discs)
                        if ((px - d.x) * (px - d.x) + (py - d.y) * (py - d.y) < d.r * d.r) {
                            ++in;
                            break;
                        }
                }
            c.share[(size_t)gy * 32 + gx] = (float)in / (float)(cw * ch);
        }
    return c;
}

void field_tests() {
    // A large disc, and a small one: a twentieth of a whole-frame cell, a fifth of a half-frame tile's, most of a
    // quarter-frame tile's.
    const std::vector<Disc> discs = {{600.0, 700.0, 300.0}, {1608.0, 1000.0, 8.0}};
    const SkinCells whole = disc_cells(discs, 0, 0, FW, FH);
    int looks = 0;
    const SkinLook look = [&](int x, int y, int w, int h) {
        ++looks;
        return disc_cells(discs, x, y, w, h);
    };
    const std::vector<float> coarse = skin_cells_field(whole.share.data(), 32, 24, FW, FH);
    const SkinField none = skin_field(FW, FH, whole.share.data(), 32, 24, SkinLook());
    CHECK(none.half_tiles == 0 && none.quarter_tiles == 0 && none.where == coarse,
          "with no look the field is the whole frame's cells, enlarged");
    const SkinField f = skin_field(FW, FH, whole.share.data(), 32, 24, look);
    auto at = [&](const std::vector<float>& v, int x, int y) { return v[(size_t)y * FW + x]; };
    CHECK(f.half_tiles == 9, "nine half-frame tiles (%d)", f.half_tiles);
    CHECK(f.quarter_tiles >= 1 && f.quarter_tiles <= 4, "quarter-frame tiles only at the small disc (%d)",
          f.quarter_tiles);
    CHECK(looks == f.half_tiles + f.quarter_tiles, "one look per tile (%d)", looks);
    CHECK(at(coarse, 1608, 1000) < 0.08f, "the whole frame does not find the small disc (%.3f)",
          at(coarse, 1608, 1000));
    CHECK(at(f.where, 1608, 1000) > 0.6f, "the closer looks find it (%.3f)", at(f.where, 1608, 1000));
    CHECK(at(f.where, 600, 700) > 0.95f, "the large disc's middle stays (%.3f)", at(f.where, 600, 700));
    CHECK(at(f.where, 1300, 300) < 0.01f && at(f.where, 1900, 1400) < 0.01f, "nothing far from both (%.3f, %.3f)",
          at(f.where, 1300, 300), at(f.where, 1900, 1400));
    // Beside the large disc, a quarter of a whole-frame cell beyond its edge: the coarse cells spill there, the finer
    // ones less.
    CHECK(at(coarse, 916, 700) > 0.1f && at(f.where, 916, 700) < 0.5f * at(coarse, 916, 700),
          "the finer field spills less over the disc's edge (%.3f against %.3f)", at(f.where, 916, 700),
          at(coarse, 916, 700));
    const SkinField again = skin_field(FW, FH, whole.share.data(), 32, 24, look);
    CHECK(again.where == f.where, "the field is the same when made again");

    // A large place the whole frame takes for skin without being sure (0.45) and the tiles do not see: it stays. A
    // strip one cell wide with the same share does not: that is what coarse cells spill over an edge.
    {
        std::vector<float> part(32 * 24, 0.0f);
        for (int y = 2; y < 10; ++y)
            for (int x = 20; x < 30; ++x) part[(size_t)y * 32 + x] = 0.45f;
        for (int y = 14; y < 22; ++y) part[(size_t)y * 32 + 6] = 0.45f;
        const SkinLook blind = [](int, int, int w, int h) {
            SkinCells c;
            c.grid_w = std::max(1, w / 32);
            c.grid_h = std::max(1, h / 32);
            c.share.assign((size_t)c.grid_w * c.grid_h, 0.0f);
            return c;
        };
        const SkinField kept = skin_field(FW, FH, part.data(), 32, 24, blind);
        const int cw = FW / 32, ch = FH / 24;
        CHECK(at(kept.where, 25 * cw, 6 * ch) > 0.4f, "a large place of the whole frame's stays (%.3f)",
              at(kept.where, 25 * cw, 6 * ch));
        CHECK(at(kept.where, 6 * cw + cw / 2, 18 * ch) < 0.05f, "a strip one cell wide does not (%.3f)",
              at(kept.where, 6 * cw + cw / 2, 18 * ch));
        CHECK(at(kept.where, 12 * cw, 6 * ch) < 0.01f, "nothing where the whole frame saw nothing (%.3f)",
              at(kept.where, 12 * cw, 6 * ch));
    }

    // A picture too small for tiles to show the network more: none are looked at.
    looks = 0;
    const std::vector<float> small_cells(24 * 18, 0.5f);
    const SkinField small = skin_field(640, 480, small_cells.data(), 24, 18, look);
    CHECK(looks == 0 && small.half_tiles == 0 && small.quarter_tiles == 0, "no tiles for a small picture (%d)", looks);
    // One level only for a picture between.
    const SkinCells mid_whole = disc_cells({{400.0, 300.0, 150.0}}, 0, 0, 1024, 768);
    const SkinLook mid_look = [&](int x, int y, int w, int h) {
        return disc_cells({{400.0, 300.0, 150.0}}, x, y, w, h);
    };
    const SkinField mid = skin_field(1024, 768, mid_whole.share.data(), 32, 24, mid_look);
    CHECK(mid.half_tiles == 9 && mid.quarter_tiles == 0, "half-frame tiles only for a picture of 1024 (%d, %d)",
          mid.half_tiles, mid.quarter_tiles);

    // Small discs all over the frame: no more than sixteen quarter-frame tiles.
    std::vector<Disc> many;
    for (int j = 0; j < 6; ++j)
        for (int i = 0; i < 8; ++i) many.push_back({16.0 * (8 + 15 * i) + 8.0, 16.0 * (8 + 14 * j) + 8.0, 8.0});
    const SkinCells many_whole = disc_cells(many, 0, 0, FW, FH);
    const SkinLook many_look = [&](int x, int y, int w, int h) { return disc_cells(many, x, y, w, h); };
    const SkinField crowd = skin_field(FW, FH, many_whole.share.data(), 32, 24, many_look);
    CHECK(crowd.quarter_tiles == 16, "at most sixteen quarter-frame tiles (%d)", crowd.quarter_tiles);

    // A head that gives no cells for a tile stops the stage.
    bool threw = false;
    try {
        skin_field(FW, FH, whole.share.data(), 32, 24, [](int, int, int, int) { return SkinCells(); });
    } catch (const std::exception&) {
        threw = true;
    }
    CHECK(threw, "a look without cells is an error");
}

// The cells reduced, for a crop smaller than the grid (32 cells to 8 pixels: each pixel the cells around its centre,
// not the first five of the kernel's widened support, which lie in its negative lobe), and the tiles of a crop a few
// pixels high: none of no pixels.
void reduce_tests() {
    // A ramp, cell i at i: each pixel near the cells' value at its centre ((o + 0.5) * 4 - 0.5).
    std::vector<float> ramp(32);
    for (int i = 0; i < 32; ++i) ramp[(size_t)i] = (float)i;
    const std::vector<float> r = skin_cells_field(ramp.data(), 32, 1, 8, 1);
    bool near = r.size() == 8;
    for (int o = 0; near && o < 8; ++o) near = std::fabs(r[(size_t)o] - ((o + 0.5f) * 4.0f - 0.5f)) < 1.0f;
    CHECK(near, "a ramp of 32 cells reduced to 8 pixels keeps its values (pixel 2: %.2f, not far from 9.5)",
          r.size() == 8 ? r[2] : -1.0f);
    // One cell of skin, cell 10, which pixel 2 covers (cells 8 to 11): pixel 2 has the most of it, and none is below 0.
    std::vector<float> one(32, 0.0f);
    one[10] = 1.0f;
    const std::vector<float> f = skin_cells_field(one.data(), 32, 1, 8, 1);
    const int peak = f.size() == 8 ? (int)(std::max_element(f.begin(), f.end()) - f.begin()) : -1;
    CHECK(peak == 2 && *std::min_element(f.begin(), f.end()) > -0.05f,
          "one cell of skin reduced lands on the pixel over it (peak at %d, not 2)", peak);

    // A crop 800 x 1 (half-frame tiles would be 400 x 0): no look at no pixels. The look refuses one as the network
    // does. 1600 x 3 (quarter-frame tiles would be 400 x 0) looked at none before either: a tile of no rows has no
    // middle for the field's trace to peak in, so none is taken.
    int looks = 0, empty = 0;
    const SkinLook look = [&](int, int, int w, int h) {
        ++looks;
        if (w < 1 || h < 1) {
            ++empty;
            throw std::invalid_argument("a tile of no pixels");
        }
        SkinCells c;
        c.grid_w = c.grid_h = 1;
        c.share = {0.2f};   // a trace: the quarter-frame tiles are looked at where there are any
        return c;
    };
    const std::vector<float> trace(32, 0.2f);
    for (const int h : {1, 3}) {
        const int w = h == 1 ? 800 : 1600;
        looks = empty = 0;
        bool threw = false;
        SkinField nf;
        try {
            nf = skin_field(w, h, trace.data(), 32, 1, look);
        } catch (const std::exception&) {
            threw = true;
        }
        CHECK(!threw && empty == 0 && nf.where.size() == (size_t)w * h,
              "a %d x %d crop looks at no tile of no pixels (%d of %d looks)", w, h, empty, looks);
    }
    looks = 0;
    const SkinField two = skin_field(800, 2, trace.data(), 32, 1, look);
    CHECK(two.half_tiles == 9 && two.quarter_tiles == 0, "an 800 x 2 crop still has its half-frame tiles (%d, %d)",
          two.half_tiles, two.quarter_tiles);
}

// What is not a number counts as no skin, and sizes below one or a null WideOutput are refused without allocating.
void entry_tests() {
    const uint8_t tone[3] = {200, 140, 115};
    Scene s = scene(tone, true);
    const SkinMask clean = build_skin_mask(s.rgb.data(), W, H, s.cells.data(), GW, GH);
    // A NaN in a cell outside the skin.
    s.cells[(size_t)2 * GW + GW - 2] = std::numeric_limits<float>::quiet_NaN();
    const SkinMask m = build_skin_mask(s.rgb.data(), W, H, s.cells.data(), GW, GH);
    bool finite = m.weight.size() == (size_t)W * H && std::isfinite(m.share);
    for (size_t i = 0; finite && i < m.weight.size(); ++i) finite = std::isfinite(m.weight[i]);
    CHECK(finite && std::fabs(m.share - clean.share) < 1e-6, "a NaN cell spreads no NaN (share %g against %g)",
          m.share, clean.share);
    std::vector<float> where = skin_cells_field(s.cells.data(), GW, GH, W, H);
    where[(size_t)10 * W + 10] = std::numeric_limits<float>::quiet_NaN();
    const SkinMask mw = build_skin_mask(s.rgb.data(), W, H, where);
    CHECK(std::isfinite(mw.share), "a NaN in the field spreads no NaN either");

    bool threw = false;
    SkinMask bad;
    std::vector<uint8_t> o1, o2;
    SkinEdits e;
    try {
        bad = build_skin_mask(s.rgb.data(), -3, H, where);
        o1 = skin_overlay_resized(to16(s.rgb).data(), W, H, 3, -2, 5);
        o2 = skin_overlay_resized(to16(s.rgb).data(), -W, H, 3, 4, 4);
        SkinMask neg;
        neg.width = -4;
        neg.height = 3;
        e = read_skin_overlay(s.rgb.data(), neg, s.rgb.data());
    } catch (const std::exception&) {
        threw = true;
    }
    CHECK(!threw && bad.weight.empty() && bad.width == 0 && o1.empty() && o2.size() == 4 * 4 * 3 &&
              e.paint.empty(), "sizes below one give empty results, not an allocation of a wrapped size");
    CHECK(clean.at(5, 5, 0, H) == 0.0f && SkinMask().at(1, 1, 4, 4) == 0.0f, "a mask read at no size is 0");
    std::vector<uint16_t> px = to16(s.rgb);
    int pw = -1, ph = -1;
    CHECK(skin_preview(px.data(), 0, H, 3, kSkinSrgb, nullptr, 2048, pw, ph).empty() && pw == 0 && ph == 0,
          "a preview of no picture is empty");
    CHECK(apply_skin(px.data(), -W, H, 3, kSkinSrgb, nullptr, clean, SkinMove{1.0f, 0.0f, 0.0f}).pixels == 0,
          "the move on no picture counts nothing");
    bool null_wide = false;
    try {
        apply_skin(px.data(), W, H, 3, kSkinWide, nullptr, clean, SkinMove{1.0f, 0.0f, 0.0f});
    } catch (const std::invalid_argument&) {
        null_wide = true;
    }
    CHECK(null_wide, "a wide-gamut picture without its WideOutput is refused");
    null_wide = false;
    try {
        skin_preview(px.data(), W, H, 3, kSkinWide, nullptr, 2048, pw, ph);
    } catch (const std::invalid_argument&) {
        null_wide = true;
    }
    CHECK(null_wide, "so is its preview");
}

// The overlay's TIFF: a Software of four bytes or fewer, its NUL counted, is held in its entry (TIFF 6.0).
void overlay_tiff_tests() {
    namespace fs = std::filesystem;
    const std::string path =
        (fs::temp_directory_path() / ("skin_stage_test_" + std::to_string(::getpid()) + ".tif")).string();
    const uint8_t rgb[6] = {10, 20, 30, 40, 50, 60};
    for (const std::string& sw : {std::string("abc"), std::string("negicc skin stage")}) {
        const int rc = write_rgb8_tiff(path, rgb, 2, 1, sw);
        std::ifstream in(path, std::ios::binary);
        const std::vector<uint8_t> b((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        auto u16 = [&](size_t at) { return (unsigned)b[at] | (unsigned)b[at + 1] << 8; };
        auto u32 = [&](size_t at) { return (uint32_t)u16(at) | (uint32_t)u16(at + 2) << 16; };
        std::string got;
        bool found = false;
        if (rc == 0 && b.size() > 16) {
            const uint32_t ifd = u32(4);
            for (unsigned k = 0; k < u16(ifd); ++k) {
                const size_t e = ifd + 2 + 12 * (size_t)k;
                if (u16(e) != 305) continue;
                found = true;
                const uint32_t n = u32(e + 4);
                const size_t at = n <= 4 ? e + 8 : u32(e + 8);
                if (at + n <= b.size()) got.assign((const char*)&b[at], n);
            }
        }
        CHECK(found && got == sw + std::string(1, '\0'), "the overlay's Software '%s' reads back (%zu bytes)",
              sw.c_str(), got.size());
    }
    fs::remove(path);
}

// --skin's files on the command line, in a folder of their own.
int parse(std::vector<std::string> args) {
    static std::vector<std::vector<std::string>> keep;   // argv outlives the call (Options keeps it)
    static std::vector<std::vector<char*>> keep_argv;
    keep.push_back(std::move(args));
    keep.back().insert(keep.back().begin(), "neg_process");
    keep_argv.emplace_back();
    for (std::string& a : keep.back()) keep_argv.back().push_back(a.data());
    Options o;
    return parse_options((int)keep_argv.back().size(), keep_argv.back().data(), o);
}

void option_tests() {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / ("skin_stage_test_files_" + std::to_string(::getpid()));
    fs::create_directories(dir / "sub");
    const fs::path was = fs::current_path();
    fs::current_path(dir);
    for (const char* f : {"in.arw", "in.tif", "out.tif", "head.bin"}) std::ofstream(f) << f;
    std::error_code ec;
    fs::create_symlink("out.tif", "link.tif", ec);
    const std::vector<std::string> base = {"-P", "srgb", "-o", "out.tif"};
    auto with = [&](std::vector<std::string> extra, const char* output = nullptr) {
        std::vector<std::string> a = base;
        if (output) a[3] = output;
        a.insert(a.end(), extra.begin(), extra.end());
        a.push_back("in.arw");
        return parse(a);
    };
    CHECK(with({"--skin", "lightness=0.5,mask_out=mask.tif"}) == 0, "a mask_out of its own is taken");
    for (const char* m : {"out.tif", "./out.tif", "sub/../out.tif", "link.tif"})
        CHECK(with({"--skin", std::string("lightness=0.5,mask_out=") + m}) != 0, "mask_out=%s is refused", m);
    CHECK(parse({"-P", "srgb", "--skin", "lightness=0.5,mask_out=./in.tif", "-o", "out.tif", "in.tif"}) != 0,
          "an input is no mask_out");
    CHECK(ec || with({"--skin", "lightness=0.5,mask_out=out.tif"}, "link.tif") != 0,
          "and the picture named through a link");
    // A picture not yet written, named two ways.
    CHECK(with({"--skin", "lightness=0.5,mask_out=./new.tif"}, "new.tif") != 0, "mask_out=./new.tif with -o new.tif");
    CHECK(with({"--skin", "lightness=0.5,mask_in=sub"}) != 0, "a folder is no mask_in");
    CHECK(with({"--skin", "lightness=0.5,mask_in=none.tif"}) != 0, "nor a file that is not there");
    CHECK(with({"--dino", "skin:head.bin"}) != 0, "--dino skin: without --skin is refused");
    fs::current_path(was);
    fs::remove_all(dir, ec);
}

// The edge step: the ground around the skin has the skin's own colour. With an outline between them (a limb's edge
// against a road of its colour) the ground beside the skin leaves the mask; with none (the cells stop short on one
// surface of skin) nothing is cut.
void edge_tests() {
    const uint8_t tone[3] = {200, 140, 115};
    for (int outlined = 0; outlined < 2; ++outlined) {
        std::vector<uint8_t> rgb((size_t)W * H * 3);
        std::vector<float> cells((size_t)GW * GH, 0.0f);
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) {
                uint8_t* p = &rgb[((size_t)y * W + x) * 3];
                const double dx = (x + 0.5 - CX) / RX, dy = (y + 0.5 - CY) / RY, d = std::sqrt(dx * dx + dy * dy);
                // The outline: three pixels of dark just outside the ellipse.
                const bool line = outlined && d >= 1.0 && d < 1.0 + 3.0 / RX;
                for (int c = 0; c < 3; ++c) p[c] = line ? 30 : tone[c];
                if (in_skin(x, y)) cells[(size_t)(y / CELL) * GW + x / CELL] += 1.0f / (CELL * CELL);
            }
        const SkinMask m = build_skin_mask(rgb.data(), W, H, cells.data(), GW, GH);
        const int xe = (int)(CX + RX), yc = (int)CY;
        const float inside = m.at(xe - 8, yc, W, H), outside = m.at(xe + 10, yc, W, H);
        CHECK(inside > 0.8f, "skin beside its edge stays (%s: %.3f)", outlined ? "outlined" : "open", inside);
        if (outlined)
            CHECK(outside < 0.05f, "ground of skin's colour beyond an outline leaves the mask (%.3f)", outside);
        else
            CHECK(outside > 0.15f, "with no edge between, nothing is cut (%.3f)", outside);
    }
}

void apply_tests() {
    const uint8_t tone[3] = {200, 140, 115};
    Scene s = scene(tone, true);
    // A white highlight and a black pixel inside the skin.
    for (int c = 0; c < 3; ++c) {
        s.rgb[((size_t)100 * W + 130) * 3 + c] = 255;
        s.rgb[((size_t)150 * W + 130) * 3 + c] = 0;
    }
    const SkinMask m = build_skin_mask(s.rgb.data(), W, H, s.cells.data(), GW, GH);
    const std::vector<uint16_t> before = to16(s.rgb);

    SkinMove lift;
    lift.lightness = 1.0f;
    std::vector<uint16_t> pic = before;
    const SkinApplied a = apply_skin(pic.data(), W, H, 3, kSkinSrgb, nullptr, m, lift);
    long long outside_changed = 0;
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            const size_t i = ((size_t)y * W + x) * 3;
            if (m.weight[(size_t)y * W + x] == 0.0f)
                outside_changed += pic[i] != before[i] || pic[i + 1] != before[i + 1] || pic[i + 2] != before[i + 2];
        }
    CHECK(outside_changed == 0, "no pixel outside the mask is written (%lld changed)", outside_changed);
    CHECK(a.pixels == (long long)W * H && a.moved > 0 && a.changed > 0 && a.changed <= a.moved, "the counts add up");
    CHECK(a.white_after == a.white_before, "a lift clips nothing (at white %lld -> %lld)", a.white_before, a.white_after);
    const size_t mid = ((size_t)128 * W + 100) * 3;
    const Lab l0 = lab16(&before[mid]), l1 = lab16(&pic[mid]);
    // One stop with the shoulder on this pixel's largest linear value, 0.58: 1 - 0.42^2 = 0.82, L* 64 -> 74 (a plain
    // factor of two would clip it).
    CHECK(l1.L > l0.L + 8.0f && l1.L < l0.L + 12.0f, "a stop of lift raises the skin (L* %.1f -> %.1f)", l0.L, l1.L);
    CHECK(std::fabs(std::atan2(l1.b, l1.a) - std::atan2(l0.b, l0.a)) < 0.03f, "and keeps its hue");
    const size_t hi = ((size_t)100 * W + 130) * 3;
    CHECK(pic[hi] == 65535 && pic[hi + 1] == 65535 && pic[hi + 2] == 65535, "white stays white under a lift");

    // A channel one code under white, and one a code above black, inside the skin: the strongest moves round them
    // onto the ends; they are kept one code off.
    {
        std::vector<uint16_t> edge = before;
        const size_t e0 = ((size_t)110 * W + 120) * 3, e1 = ((size_t)112 * W + 120) * 3;
        edge[e0] = 65534; edge[e0 + 1] = 65000; edge[e0 + 2] = 64000;
        edge[e1] = 300; edge[e1 + 1] = 2; edge[e1 + 2] = 1;
        SkinMove hard;
        hard.lightness = 2.0f;
        const SkinApplied up = apply_skin(edge.data(), W, H, 3, kSkinSrgb, nullptr, m, hard);
        CHECK(edge[e0] == 65534 && up.white_after == up.white_before,
              "a channel a code under white is not put at white (%u)",
              (unsigned)edge[e0]);
        hard.lightness = -2.0f;
        const SkinApplied down = apply_skin(edge.data(), W, H, 3, kSkinSrgb, nullptr, m, hard);
        CHECK(edge[e1 + 2] >= 1 && edge[e1 + 1] >= 1 && down.black_after == down.black_before,
              "a channel a code above black is not put at black (%u %u)", (unsigned)edge[e1 + 1],
              (unsigned)edge[e1 + 2]);
    }

    SkinMove cut;
    cut.lightness = -1.0f;
    pic = before;
    const SkinApplied b = apply_skin(pic.data(), W, H, 3, kSkinSrgb, nullptr, m, cut);
    CHECK(pic[hi] == 65535 && pic[hi + 1] == 65535 && pic[hi + 2] == 65535, "white stays white under a cut");
    CHECK(b.black_after == b.black_before, "a cut puts nothing at black that was not (%lld -> %lld)", b.black_before,
          b.black_after);
    CHECK(lab16(&pic[mid]).L < l0.L - 8.0f, "a stop of cut lowers the skin");

    // No move: nothing is written, whatever the mask.
    pic = before;
    const SkinApplied z = apply_skin(pic.data(), W, H, 3, kSkinSrgb, nullptr, m, SkinMove{});
    CHECK(z.changed == 0 && z.moved == 0 && pic == before, "no move writes nothing");

    // Four samples a pixel (LibRaw's layout): the same picture, the fourth sample untouched.
    std::vector<uint16_t> four((size_t)W * H * 4, 777);
    for (size_t i = 0; i < (size_t)W * H; ++i)
        for (int c = 0; c < 3; ++c) four[i * 4 + c] = before[i * 3 + c];
    pic = before;
    apply_skin(pic.data(), W, H, 3, kSkinSrgb, nullptr, m, lift);
    apply_skin(four.data(), W, H, 4, kSkinSrgb, nullptr, m, lift);
    bool same = true;
    for (size_t i = 0; i < (size_t)W * H && same; ++i)
        same = four[i * 4] == pic[i * 3] && four[i * 4 + 1] == pic[i * 3 + 1] && four[i * 4 + 2] == pic[i * 3 + 2] &&
               four[i * 4 + 3] == 777;
    CHECK(same, "four samples a pixel give the same picture and keep the fourth");

    // A linear sRGB picture: the same move on the same colours, so the encoded results agree to a code of 8 bits.
    std::vector<uint16_t> linear(before.size());
    for (size_t i = 0; i < before.size(); ++i)
        linear[i] = quantize_u16(srgb_decode(before[i] / 65535.0f));
    apply_skin(linear.data(), W, H, 3, kSkinSrgbLinear, nullptr, m, lift);
    const float back = srgb_encode(linear[mid] / 65535.0f) * 65535.0f;
    CHECK(std::fabs(back - (float)pic[mid]) < 257.0f, "a linear picture takes the same move (%.0f against %d)", back,
          (int)pic[mid]);

    // The copy the mask is made on: the picture's size when it is small, the mean of its pixels when reduced.
    int pw = 0, ph = 0;
    const std::vector<uint8_t> same_size = skin_preview(before.data(), W, H, 3, kSkinSrgb, nullptr, 2048, pw, ph);
    CHECK(pw == W && ph == H && same_size == s.rgb, "a small picture's copy is the picture");
    const std::vector<uint8_t> half = skin_preview(before.data(), W, H, 3, kSkinSrgb, nullptr, W / 2, pw, ph);
    CHECK(pw == W / 2 && ph == H / 2, "a reduced copy has the long side asked for (%d x %d)", pw, ph);
    CHECK(half[((size_t)60 * pw + 125) * 3 + 2] == 150, "a flat area keeps its value in the reduced copy");
}

void move_tests() {
    const Rgb skin = {0.30f, 0.16f, 0.11f};
    const Lab l0 = linear_srgb_to_lab(skin);
    const float c0 = std::hypot(l0.a, l0.b), h0 = std::atan2(l0.b, l0.a);
    const Rgb same = skin_move_pixel(skin, 1.0f, SkinMove{});
    CHECK(same.r == skin.r && same.g == skin.g && same.b == skin.b, "no move is the identity");

    SkinMove hue;
    hue.hue = 8.0f;
    const Lab l1 = linear_srgb_to_lab(skin_move_pixel(skin, 1.0f, hue));
    const float deg = 180.0f / 3.14159265f;
    CHECK(std::fabs((std::atan2(l1.b, l1.a) - h0) * deg - 8.0f) < 0.05f, "hue +8 turns the hue 8 degrees toward yellow");
    CHECK(std::fabs(l1.L - l0.L) < 0.02f && std::fabs(std::hypot(l1.a, l1.b) - c0) < 0.02f, "and keeps L* and chroma");
    const Lab l1h = linear_srgb_to_lab(skin_move_pixel(skin, 0.5f, hue));
    CHECK(std::fabs((std::atan2(l1h.b, l1h.a) - h0) * deg - 4.0f) < 0.05f, "half the mask weight: half the turn");

    SkinMove sat;
    sat.saturation = 0.3f;
    const Lab l2 = linear_srgb_to_lab(skin_move_pixel(skin, 1.0f, sat));
    CHECK(std::fabs(std::hypot(l2.a, l2.b) / c0 - 1.3f) < 0.002f, "saturation 0.3 is 30 %% more chroma");
    CHECK(std::fabs(l2.L - l0.L) < 0.02f && std::fabs(std::atan2(l2.b, l2.a) - h0) < 0.001f, "at the same L* and hue");

    // A dark saturated colour whose chroma the output cannot hold in full: the move stops inside the range.
    SkinMove strong;
    strong.saturation = 1.0f;
    strong.hue = 20.0f;
    const Rgb deep = {0.08f, 0.02f, 0.004f};
    const Rgb held = skin_move_pixel(deep, 1.0f, strong);
    CHECK(std::min(held.r, std::min(held.g, held.b)) >= 0.002f - 1e-6f && held.r > deep.r,
          "a move the output cannot hold stops short of black (%.5f %.5f %.5f)", held.r, held.g, held.b);
    const Rgb at_black = skin_move_pixel({0.08f, 0.02f, 0.0f}, 1.0f, strong);
    CHECK(at_black.b >= 0.0f && at_black.r <= 1.0f, "a channel already at black is not pushed past it");

    SkinMove up;
    up.lightness = 1.0f;
    const Rgb dark = {0.02f, 0.012f, 0.008f};
    const Rgb lifted = skin_move_pixel(dark, 1.0f, up);
    CHECK(std::fabs(lifted.r / dark.r - 1.98f) < 0.01f, "near black a stop is a factor of two (%.3f)", lifted.r / dark.r);
    CHECK(std::fabs(lifted.g / lifted.r - dark.g / dark.r) < 1e-5f, "the channels keep their ratios");
    const Rgb white = skin_move_pixel({1.0f, 0.9f, 0.8f}, 1.0f, up);
    CHECK(white.r == 1.0f && white.g == 0.9f, "a channel at white stays there and the others with it");
    float last = 0.0f;
    bool rising = true;
    for (int i = 1; i <= 1000; ++i) {
        const float v = skin_move_pixel({i / 1000.0f, i / 2000.0f, i / 3000.0f}, 1.0f, up).r;
        rising = rising && v > last && v <= 1.0f;
        last = v;
    }
    CHECK(rising, "the lift is rising and never passes white");
}

void portra_tests() {
    const uint8_t tone[3] = {200, 140, 115};
    const Scene s = scene(tone, true);
    const SkinMask m = build_skin_mask(s.rgb.data(), W, H, s.cells.data(), GW, GH);
    const int n = GW * GH;
    // A field whose skin is 10 degrees yellower than the picture's with 1.4 times its chroma, on the skin's cells;
    // elsewhere a colour that must not count.
    const double c_skin = std::hypot(m.skin_lab[1], m.skin_lab[2]), h_skin = std::atan2(m.skin_lab[2], m.skin_lab[1]);
    const double ht = h_skin + 10.0 * 3.14159265358979 / 180.0, ct = 1.4 * c_skin;
    std::vector<float> mu((size_t)n * 3), sigma((size_t)n * 3, 4.0f);
    for (int i = 0; i < n; ++i) {
        const bool skin = s.cells[(size_t)i] >= 0.5f;
        mu[(size_t)i * 3] = 60.0f;
        mu[(size_t)i * 3 + 1] = skin ? (float)(ct * std::cos(ht)) : -40.0f;
        mu[(size_t)i * 3 + 2] = skin ? (float)(ct * std::sin(ht)) : -40.0f;
    }
    SkinMove move;
    double target[3] = {0, 0, 0};
    CHECK(portra_skin_move(m, s.cells.data(), mu.data(), sigma.data(), n, 1.0f, move, target), "the setting finds cells");
    CHECK(std::fabs(move.hue - 10.0f) < 0.05f && std::fabs(move.saturation - 0.4f) < 0.005f && move.lightness == 0.0f,
          "its move is the field's skin against the picture's (hue %+.2f, saturation %+.3f)", move.hue, move.saturation);
    SkinMove half;
    half.hue = 1.0f;
    CHECK(portra_skin_move(m, s.cells.data(), mu.data(), sigma.data(), n, 0.5f, half, nullptr) &&
              std::fabs(half.hue - 6.0f) < 0.05f && std::fabs(half.saturation - 0.2f) < 0.005f,
          "strength scales it and it adds to a given move");
    const std::vector<float> no_cells((size_t)n, 0.3f);
    SkinMove none;
    CHECK(!portra_skin_move(m, no_cells.data(), mu.data(), sigma.data(), n, 1.0f, none, nullptr) && !none.moves(),
          "no cell at least half skin: no move");
}

std::vector<char> read_all(const char* path) {
    std::ifstream in(path, std::ios::binary);
    return std::vector<char>((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

void head_tests() {
    // The tree's heads, from its root (where make test runs the test).
    const std::vector<char> skin = read_all("models/skin_head/skin_head.bin");
    const std::vector<char> neutral = read_all("models/neutral_head/neutral_head.bin");
    CHECK(!skin.empty() && !neutral.empty(), "the tree has both heads");
    std::string err;
    SkinHead sh;
    CHECK(sh.load(skin.data(), skin.size(), err) && sh.loaded() && sh.in_dim() == 768, "the skin head loads: %s",
          err.c_str());
    NeutralHead nh;
    CHECK(nh.load(neutral.data(), neutral.size(), err) && nh.in_dim() == 768, "the neutral head loads: %s", err.c_str());
    SkinHead wrong;
    CHECK(!wrong.load(neutral.data(), neutral.size(), err) && err == "not a skin head file (magic SKH1)",
          "a neutral head is not a skin head: %s", err.c_str());
    NeutralHead wrong2;
    CHECK(!wrong2.load(skin.data(), skin.size(), err) && err == "not a neutral head file (magic NPH1)",
          "a skin head is not a neutral head: %s", err.c_str());
    SkinHead cut;
    CHECK(!cut.load(skin.data(), skin.size() - 4, err) && err.find("skin head file has the wrong size") == 0,
          "a short file is refused: %s", err.c_str());
    // The head's output is a share: between 0 and 1, the same on a repeated token.
    std::vector<float> tokens((size_t)3 * 768, 0.0f);
    for (int k = 0; k < 768; ++k) tokens[(size_t)768 + k] = tokens[(size_t)2 * 768 + k] = 0.01f * (k % 7);
    float p[3] = {-1, -1, -1};
    sh.run(tokens.data(), 3, p);
    CHECK(p[0] >= 0.0f && p[0] <= 1.0f && p[1] >= 0.0f && p[1] <= 1.0f && p[1] == p[2], "a share from 0 to 1");
}

}  // namespace

int main() {
    mask_tests();
    part_tests();
    overlay_tests();
    field_tests();
    reduce_tests();
    entry_tests();
    overlay_tiff_tests();
    option_tests();
    edge_tests();
    apply_tests();
    move_tests();
    portra_tests();
    head_tests();
    {
        SkinMask bad;
        bad.width = 16;
        bad.height = 16;
        bad.weight = {0.5f};
        std::vector<uint8_t> rgb(16 * 16 * 3, 128);
        CHECK(skin_overlay(rgb.data(), bad).empty(), "skin_overlay rejects mismatched mask.weight size");
        CHECK(skin_overlay(nullptr, bad).empty(), "skin_overlay rejects null rgb");
        const std::vector<float> cells = skin_mask_cells(bad, 4, 4);
        CHECK(cells.size() == 16 && cells[0] == 0.0f && cells[15] == 0.0f,
              "skin_mask_cells returns zeroes for mismatched mask.weight size");
    }
    if (failures) {
        std::printf("skin_stage_test: %d check(s) failed\n", failures);
        return 1;
    }
    std::printf("skin_stage_test: ok\n");
    return 0;
}
