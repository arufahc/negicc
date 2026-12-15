// negicc's tone stage clip check (search/tone_stage.h) on small synthetic images: each end against its own share
// before the stage, the sample covering every phase of a 2 x 2 colour mosaic, the shadow move scaled only where the
// black end fails.
#include "search/tone_stage.h"
#include "convert/render_gpu.h"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

using namespace negicc;

namespace {

constexpr int W = 160, H = 160;
const float kIdentity[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};

PipelineConfig test_cfg() {
    PipelineConfig cfg{};
    cfg.knee = 1.0f;  // no soft knee: the test sets the display value through the input
    cfg.encoding = ENCODE_SRGB;
    set_shoulder(cfg, 1.0f);
    return cfg;
}

// A W x H image (3 values a pixel) of one grey level, with value(x, y) where it returns a level of its own.
template <class F>
std::vector<uint16_t> image(uint16_t base, F value) {
    std::vector<uint16_t> img((size_t)W * H * 3, base);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            const int v = value(x, y);
            if (v >= 0) for (int c = 0; c < 3; ++c) img[((size_t)y * W + x) * 3 + c] = (uint16_t)v;
        }
    return img;
}

// The render's descriptors, from the 8-bit encoded picture of the whole image.
ToneDescriptors describe(const PipelineConfig& cfg, const std::vector<uint16_t>& img) {
    std::vector<uint8_t> rgb((size_t)W * H * 3);
    for (size_t i = 0; i < (size_t)W * H; ++i) {
        const Rgb v = convert_pixel(cfg, kIdentity, &img[i * 3]);
        rgb[i * 3] = (uint8_t)std::lround(v.r * 255.0f);
        rgb[i * 3 + 1] = (uint8_t)std::lround(v.g * 255.0f);
        rgb[i * 3 + 2] = (uint8_t)std::lround(v.b * 255.0f);
    }
    return tone_descriptors(rgb.data(), (size_t)W * H);
}

// Every pixel of the inner crop through curve q: the shares with a channel at 65535 and at 0.
void exported(const PipelineConfig& cfg, const std::vector<uint16_t>& img, const ToneCurve& q, double* white,
              double* black) {
    PipelineConfig c = cfg;
    const std::vector<float> lut = tone_table(q);
    c.tone.lut = lut.data();
    c.tone.n = kToneTableSize;
    const InnerCrop ic = compute_inner_crop(W, H, 0.90f);
    long long n = 0, wc = 0, kc = 0;
    for (int y = ic.y0; y < ic.y0 + ic.h; ++y)
        for (int x = ic.x0; x < ic.x0 + ic.w; ++x) {
            const Rgb v = convert_pixel(c, kIdentity, &img[((size_t)y * W + x) * 3]);
            const uint16_t o[3] = {quantize_u16(v.r), quantize_u16(v.g), quantize_u16(v.b)};
            ++n;
            wc += o[0] == 65535 || o[1] == 65535 || o[2] == 65535;
            kc += o[0] == 0 || o[1] == 0 || o[2] == 0;
        }
    *white = (double)wc / n;
    *black = (double)kc / n;
}

struct Plan {
    ToneDescriptors render;
    ToneCurve curve;
    ToneTargets targets;
    double share = 1.0, shadow_share = 1.0;
    double white_before = 0.0, black_before = 0.0;
};

// The tone stage's plan for img with predictions moved from the render's descriptors by dL2, dL98 and dR.
Plan plan(const PipelineConfig& cfg, const std::vector<uint16_t>& img, double dL2, double dL98, double dR) {
    Plan p;
    p.render = describe(cfg, img);
    const double p2 = p.render.L2 + dL2, p98 = p.render.L98 + dL98, pr = p.render.range() + dR;
    ToneTargets dt;
    const ToneCurve designed = tone_plan(p.render, p2, p98, pr, 1.0, &dt);
    const std::vector<negicc::Rgb> sample = tone_clip_sample(cfg, kIdentity, img.data(), W, H, 3);
    tone_clip_shares(cfg, sample, nullptr, &p.white_before, &p.black_before);
    p.curve = tone_plan_for_image(p.render, p2, p98, pr, cfg, sample, p.white_before, p.black_before, designed, dt,
                                  &p.targets, &p.share, &p.shadow_share);
    return p;
}

// A pseudo-random class 0..19 per pixel (not periodic with any sampling step).
int klass(int x, int y) {
    uint32_t h = (uint32_t)x * 73856093u ^ (uint32_t)y * 19349663u;
    h ^= h >> 13; h *= 0x5bd1e995u; h ^= h >> 15;
    return (int)(h % 20u);
}

int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s: %s\n", ok ? "pass" : "FAIL", what);
    failures += !ok;
}

// White clipping on the off-diagonal phases of the 2 x 2 mosaic only: a sample of one pixel per 8 x 8 block never sees
// it; the clip check counts it.
void test_clipping_off_the_sampled_phase_is_counted() {
    const PipelineConfig cfg = test_cfg();
    const InnerCrop ic = compute_inner_crop(W, H, 0.90f);
    long long n = 0, odd = 0;
    const auto img = image(20000, [&](int x, int y) {
        const bool in = x >= ic.x0 && x < ic.x0 + ic.w && y >= ic.y0 && y < ic.y0 + ic.h;
        if (in) { ++n; odd += (x + y) & 1; }
        return in && ((x + y) & 1) ? 65535 : -1;
    });
    double white = 0.0, black = 0.0;
    tone_clip_shares(cfg, tone_clip_sample(cfg, kIdentity, img.data(), W, H, 3), nullptr, &white, &black);
    const double truth = (double)odd / n;
    std::printf("  sampled white %.4f, the inner crop's %.4f\n", white, truth);
    check(std::fabs(white - truth) < 0.05, "clipping off the sampled phase is counted");
}

// A shadow move that pushes a dark part of the picture to 0 is scaled back until the black end holds.
void test_shadow_push_that_crushes_is_scaled_back() {
    const PipelineConfig cfg = test_cfg();
    const auto img = image(20000, [](int x, int y) { return klass(x, y) < 6 ? 150 : -1; });
    const Plan p = plan(cfg, img, -8.0, 0.0, 0.0);
    double white = 0.0, black = 0.0;
    exported(cfg, img, p.curve, &white, &black);
    std::printf("  black %.4f -> %.4f (share kept %.2f, L2 %.2f -> target %.2f)\n", p.black_before, black, p.share,
                p.render.L2, p.targets.L2);
    check(black <= p.black_before + kToneClipAllowance + 0.002, "a shadow push that crushes is scaled back");
}

// Shadows lifted off 0 do not pay for new white clipping: each end is held against its own share before the stage.
void test_falling_black_does_not_buy_white_clipping() {
    const PipelineConfig cfg = test_cfg();
    const auto img = image(20000, [](int x, int y) {
        const int k = klass(x, y);
        return k < 5 ? 0 : (k < 8 ? 50000 : -1);
    });
    const Plan p = plan(cfg, img, 5.0, 15.0, 0.0);
    double white = 0.0, black = 0.0;
    exported(cfg, img, p.curve, &white, &black);
    std::printf("  white %.4f -> %.4f, black %.4f -> %.4f (share kept %.2f)\n", p.white_before, white, p.black_before,
                black, p.share);
    check(white <= p.white_before + kToneClipAllowance + 0.002, "falling black clipping does not buy white clipping");
}

// When the highlight move must go, a lift of the shadows stays: the shadow move is scaled only where the black end
// fails.
void test_shadow_lift_is_kept() {
    const PipelineConfig cfg = test_cfg();
    const auto img = image(20000, [](int x, int y) {
        const int k = klass(x, y);
        return k < 5 ? 600 : (k < 8 ? 50000 : -1);
    });
    const Plan p = plan(cfg, img, 10.0, 40.0, 0.0);
    double white = 0.0, black = 0.0;
    exported(cfg, img, p.curve, &white, &black);
    std::printf("  share kept %.2f; L2 %.2f -> target %.2f (lift asked %.2f); white %.4f -> %.4f\n", p.share,
                p.render.L2, p.targets.L2, 10.0, p.white_before, white);
    check(p.share < 1.0 && p.targets.L2 >= p.render.L2 + 9.99, "the shadow lift is kept when the highlights are cut");
}


// A shadow push that crushes the dark part at every share: the plan ends at highlight share 0 with the shadow move
// scaled to 0 too, so its moves are nothing (tone_moves_nothing) and the stage applies no curve. The targets are the
// render's own descriptors.
void test_shares_zero_and_zero_move_nothing() {
    const PipelineConfig cfg = test_cfg();
    const auto img = image(20000, [](int x, int y) { return klass(x, y) < 6 ? 100 : -1; });
    const Plan p = plan(cfg, img, -20.0, 0.0, 0.0);
    std::printf("  shares %.2f and %.2f; L2 %.3f -> target %.3f; the solver's curve black %.6f white %.6f\n", p.share,
                p.shadow_share, p.render.L2, p.targets.L2, p.curve.black, p.curve.white);
    check(p.share == 0.0 && p.shadow_share == 0.0, "a shadow push that crushes at every share ends at shares 0 and 0");
    check(p.targets.L2 == p.render.L2 && p.targets.L50 == p.render.L50 && p.targets.L98 == p.render.L98,
          "at shares 0 and 0 the targets are the render's own descriptors");
    check(tone_moves_nothing(p.share, p.shadow_share), "shares 0 and 0 move nothing: no curve is applied");
    check(!tone_moves_nothing(0.0, 1.0) && !tone_moves_nothing(0.0, 0.25) && !tone_moves_nothing(0.25, 0.25) &&
              !tone_moves_nothing(1.0, 1.0),
          "any other shares move something");
}
}  // namespace

int main() {
    test_clipping_off_the_sampled_phase_is_counted();
    test_shadow_push_that_crushes_is_scaled_back();
    test_falling_black_does_not_buy_white_clipping();
    test_shadow_lift_is_kept();
    test_shares_zero_and_zero_move_nothing();
    std::printf("%d failure(s)\n", failures);
    return failures ? 1 : 0;
}
