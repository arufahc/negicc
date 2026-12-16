// The skin stage (convert/skin_stage.h, neg_process --skin) on small synthetic pictures: the mask takes the skin the
// cells point at and not a wall of the same colour elsewhere, a shadow deep inside skin moves with it, a picture
// without cells or without a skin hue gets no mask, a pixel outside the mask is not written, a lift clips nothing and
// a cut keeps white, hue and saturation move as stated, and the Portra setting reads its move from the field. Also
// the skin head's file: its own magic, refused as a neutral head and the other way round.
#include "convert/skin_stage.h"
#include "search/dinov3_engine.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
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
    apply_tests();
    move_tests();
    portra_tests();
    head_tests();
    if (failures) {
        std::printf("skin_stage_test: %d check(s) failed\n", failures);
        return 1;
    }
    std::printf("skin_stage_test: ok\n");
    return 0;
}
