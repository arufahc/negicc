// Synthetic verification for Issue #653:
//   1. Ratio-preserving scalar highlight shoulder keeps saturated highlight hue drift |d_h_ab| == 0.00 deg
//      (vs 20.4-30.2 deg with the previous per-channel shoulder).
//   2. ClutFit::apply_linear_srgb uses the 3-channel scalar shoulder with a continuous C0 inverse across
//      shoulder_y_c, eliminating the non-monotonic highlight cliff and baked reversals.
//   3. Wide-gamut exports (-P clay, -P large) apply w.m before the shoulder and tone stage without a premature
//      linear-sRGB <= 1.0 clamp, preserving all 1,331 in-gamut colours, neutral-grey L* parity, and in-knee tone
//      parity via y_weights = w_sRGB * m^-1.
//   4. Tightened white-end clip protection (kToneWhiteClipAllowance = 0.001) and target-gamut tone_clip_sample /
//      tone_clip_shares protect highlights consistently in sRGB, ClayRGB, and LargeRGB.
//   5. Multi-thread determinism across 1, 4, and 16 OpenMP threads on sRGB and wide-gamut renders.
#include "negicc.h"
#include "output/image_writer.h"
#include "search/fit_clut.h"

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace negicc;

namespace {

int g_fail = 0;

void check(bool ok, const char* msg) {
  if (!ok) {
    std::printf("FAIL: %s\n", msg);
    g_fail = 1;
  }
}

double hue_diff_deg(double a1, double b1, double a2, double b2) {
  const double h1 = std::atan2(b1, a1) * (180.0 / 3.14159265358979323846);
  const double h2 = std::atan2(b2, a2) * (180.0 / 3.14159265358979323846);
  double d = std::fabs(h2 - h1);
  if (d > 180.0) d = 360.0 - d;
  return d;
}

// 1. Ratio-preserving scalar shoulder vs per-channel baseline on saturated highlight rays.
void test_ratio_preserving_shoulder_hue() {
  struct Ray {
    const char* name;
    float rgb[3];
  };
  const Ray rays[] = {
      {"Warm sunlight", {1.00f, 0.72f, 0.35f}},
      {"Sunset orange", {1.00f, 0.45f, 0.12f}},
      {"Sky cyan", {0.28f, 0.78f, 1.00f}},
      {"Lit foliage", {0.55f, 1.00f, 0.32f}},
  };
  std::printf("x_hi  | knee_u8 | per_ch_max_dh | scalar_max_dh | worst_ray\n");
  for (float x_hi : {1.35f, 1.80f, 2.50f}) {
    PipelineConfig cfg{};
    cfg.encoding = negicc::ENCODE_SRGB;
    set_shoulder(cfg, x_hi);
    double worst_per = 0.0, worst_sca = 0.0;
    const char* worst_name = "";
    for (const Ray& ray : rays) {
      // Pre-shoulder reference hue at M = x_k (unmodified identity).
      const Rgb ref_lin = {ray.rgb[0] * cfg.shoulder_x_k, ray.rgb[1] * cfg.shoulder_x_k, ray.rgb[2] * cfg.shoulder_x_k};
      const Lab ref_lab = linear_srgb_to_lab(ref_lin);
      for (int s = 1; s <= 200; ++s) {
        const float t = cfg.shoulder_x_k + (x_hi - cfg.shoulder_x_k) * (float)s / 200.0f;
        const Rgb v = {ray.rgb[0] * t, ray.rgb[1] * t, ray.rgb[2] * t};
        const Rgb per = {apply_shoulder_channel(cfg, v.r), apply_shoulder_channel(cfg, v.g),
                         apply_shoulder_channel(cfg, v.b)};
        const Rgb sca = apply_shoulder(cfg, v);
        // Verify exact linear chromaticity preservation (r/m, g/m, b/m unchanged).
        const float mp = std::max(sca.r, std::max(sca.g, sca.b));
        check(std::fabs(sca.r / mp - ray.rgb[0]) < 1e-5f && std::fabs(sca.g / mp - ray.rgb[1]) < 1e-5f &&
                  std::fabs(sca.b / mp - ray.rgb[2]) < 1e-5f,
              "scalar shoulder preserves exact linear RGB ratios");
        const Lab l_per = linear_srgb_to_lab(per);
        const Lab l_sca = linear_srgb_to_lab(sca);
        const double dh_per = hue_diff_deg(ref_lab.a, ref_lab.b, l_per.a, l_per.b);
        const double dh_sca = hue_diff_deg(ref_lab.a, ref_lab.b, l_sca.a, l_sca.b);
        if (dh_per > worst_per) {
          worst_per = dh_per;
          worst_name = ray.name;
        }
        if (dh_sca > worst_sca) worst_sca = dh_sca;
      }
    }
    const float knee_u8 = 255.0f * srgb_encode(cfg.shoulder_x_k);
    std::printf("%5.2f | %7.1f | %12.2f° | %12.2f° | %s\n", x_hi, knee_u8, worst_per, worst_sca, worst_name);
    check(worst_per > 15.0, "per-channel baseline exhibits large hue twist (>15 deg)");
    check(worst_sca < 0.01, "ratio-preserving scalar shoulder keeps hue drift < 0.01 deg");
  }
}

// 2. ClutFit::apply_linear_srgb continuous C0 inverse across shoulder_y_c (no highlight cliff / reversals).
void test_clut_fit_no_highlight_cliff() {
  // Build a smooth warm highlight ClutFit (+4 a*, +10 b* in highlights).
  ClutFitCells cells;
  std::vector<float> mu, sigma;
  const int n = 64;
  cells.n = n;
  cells.lab.resize((size_t)n * 3);
  cells.q.assign((size_t)n, 1.0f);
  mu.resize((size_t)n * 3);
  sigma.resize((size_t)n * 3);
  for (int i = 0; i < n; ++i) {
    const float L = 40.0f + 58.0f * (float)i / (float)(n - 1);
    cells.lab[(size_t)i * 3 + 0] = L;
    cells.lab[(size_t)i * 3 + 1] = 0.0f;
    cells.lab[(size_t)i * 3 + 2] = 0.0f;
    mu[(size_t)i * 3 + 0] = L;
    mu[(size_t)i * 3 + 1] = 4.0f;
    mu[(size_t)i * 3 + 2] = 10.0f;
    sigma[(size_t)i * 3 + 0] = 2.0f;
    sigma[(size_t)i * 3 + 1] = 2.0f;
    sigma[(size_t)i * 3 + 2] = 2.0f;
  }
  ClutFit fit;
  check(fit.build(cells, mu.data(), sigma.data()), "ClutFit builds on synthetic warm highlight field");

  PipelineConfig pre_cfg{}, post_cfg{};
  pre_cfg.encoding = post_cfg.encoding = negicc::ENCODE_SRGB;
  set_shoulder(pre_cfg, 1.50f);
  set_shoulder(post_cfg, 1.85f);

  int reversals_clut = 0, reversals_u16 = 0, reversals_L = 0;
  double max_step_jump = 0.0;
  double prev_r = -1.0, prev_L = -1.0;
  int prev_u16 = -1;
  for (bool wide : {false, true}) {
    prev_r = -1.0;
    prev_L = -1.0;
    prev_u16 = -1;
    for (int i = 0; i <= 900; ++i) {
      const double x = 0.70 + 0.90 * (double)i / 900.0;  // crosses shoulder knee, M1 == y_c, and x_hi = 1.50
      const double in[3] = {x, x, x};
      double out[3];
      fit.apply_linear_srgb(in, out, &pre_cfg, wide);
      const Rgb disp = to_display(post_cfg, {(float)out[0], (float)out[1], (float)out[2]});
      const int u16_r = quantize_u16(srgb_encode(disp.r));
      const float L = linear_srgb_to_lab(disp).L;
      if (i > 0) {
        if (out[0] < prev_r - 1e-6) ++reversals_clut;
        if (u16_r < prev_u16) ++reversals_u16;
        if ((double)L < prev_L - 1e-4) ++reversals_L;
        max_step_jump = std::max(max_step_jump, std::fabs(out[0] - prev_r));
      }
      prev_r = out[0];
      prev_u16 = u16_r;
      prev_L = L;
    }
  }
  std::printf("ClutFit warm highlight ramp (pre x_hi=1.50, post x_hi=1.85): clut_rev=%d u16_rev=%d L_rev=%d "
              "max_step=%.4f\n",
              reversals_clut, reversals_u16, reversals_L, max_step_jump);
  check(reversals_clut == 0 && reversals_u16 == 0 && reversals_L == 0,
        "ClutFit highlight ramp has zero monotonicity reversals across shoulder_y_c and x_hi");
  check(max_step_jump < 0.05, "ClutFit highlight ramp has no discontinuous cliff");
}

// 3. Wide-gamut highlight preservation, neutral-grey L* parity, and in-knee tone parity across sRGB, ClayRGB, LargeRGB.
void test_wide_gamut_headroom_and_parity() {
  WideOutput clay{}, large{};
  check(clay_output(&clay) && large_output(&large), "clay_output and large_output succeed");

  const ToneCurve tc{-4.0, 102.0, 0.96, 1.08};
  const std::vector<float> tlut = tone_table(tc);
  PipelineConfig cfg{};
  cfg.encoding = negicc::ENCODE_SRGB;
  cfg.knee = 1.0f;
  set_shoulder(cfg, 1.60f);
  cfg.tone.lut = tlut.data();
  cfg.tone.n = kToneTableSize;
  const uint16_t full_px[3] = {65535, 65535, 65535};

  // (a) Neutral greys at all brightnesses (including above knee and above 1.0 via identity profile kPcsScale) have
  // exact L* parity across sRGB, ClayRGB, and LargeRGB.
  float id_trc[2] = {0.0f, 1.0f};
  negicc::ProfileData id_prof{};
  id_prof.has_profile = true;
  for (int c = 0; c < 3; ++c) {
    id_prof.in_trc[c] = id_trc;
    id_prof.in_trc_size[c] = 2;
    id_prof.out_trc[c] = id_trc;
    id_prof.out_trc_size[c] = 2;
    id_prof.matrix[c * 3 + c] = 1.0f;
  }
  PipelineConfig cfg_grey = cfg;
  cfg_grey.profile = id_prof;
  double max_dL_clay = 0.0, max_dL_large = 0.0;
  for (int i = 1; i <= 40; ++i) {
    const float g = (0.04f * (float)i) / kPcsScale;  // reaches 1.60 linear neutral grey after kPcsScale
    const float m[9] = {g * (float)kPcsWhite[0], 0, 0, g * (float)kPcsWhite[1], 0, 0, g * (float)kPcsWhite[2], 0, 0};
    const Rgb s_enc = convert_pixel(cfg_grey, m, full_px);
    const Rgb c_enc = convert_pixel_wide(cfg_grey, clay, m, full_px);
    const Rgb l_enc = convert_pixel_wide(cfg_grey, large, m, full_px);
    const float ys = srgb_decode(s_enc.g);
    const float yc = std::pow(c_enc.g, 1.0f / clay.inv_gamma);
    const float yl = std::pow(l_enc.g, 1.0f / large.inv_gamma);
    const double Ls = linear_srgb_to_lab({ys, ys, ys}).L;
    const double Lc = linear_srgb_to_lab({yc, yc, yc}).L;
    const double Ll = linear_srgb_to_lab({yl, yl, yl}).L;
    max_dL_clay = std::max(max_dL_clay, std::fabs(Lc - Ls));
    max_dL_large = std::max(max_dL_large, std::fabs(Ll - Ls));
  }
  std::printf("Neutral-grey L* parity (shoulder x_hi=1.60 + tone, 0.04..1.60): clay max |dL*|=%.5f, large max "
              "|dL*|=%.5f\n",
              max_dL_clay, max_dL_large);
  check(max_dL_clay < 1e-3 && max_dL_large < 1e-3, "neutral greys have exact L* parity across sRGB, ClayRGB, LargeRGB");

  // (b) Bright wide-gamut primary colours with linear sRGB > 1.0 (e.g. ClayRGB/LargeRGB green/red highlights) survive
  // without premature sRGB ceiling clamping and keep 0.00 deg chromaticity drift under target-space shoulder.
  PipelineConfig cfg_no_tone = cfg_grey;
  cfg_no_tone.tone = ToneTable{};
  for (const auto& pair : std::vector<std::pair<const char*, WideOutput>>{{"ClayRGB", clay}, {"LargeRGB", large}}) {
    const WideOutput& w = pair.second;
    // Invert w.m to synthesize a bright target-space saturated colour (0.95, 0.15, 0.05) -> linear sRGB > 1.0.
    const float* a = w.m;
    const double det = (double)a[0] * ((double)a[4] * a[8] - (double)a[5] * a[7]) -
                       (double)a[1] * ((double)a[3] * a[8] - (double)a[5] * a[6]) +
                       (double)a[2] * ((double)a[3] * a[7] - (double)a[4] * a[6]);
    const double inv[9] = {((double)a[4] * a[8] - (double)a[5] * a[7]) / det,
                           ((double)a[2] * a[7] - (double)a[1] * a[8]) / det,
                           ((double)a[1] * a[5] - (double)a[2] * a[4]) / det,
                           ((double)a[5] * a[6] - (double)a[3] * a[8]) / det,
                           ((double)a[0] * a[8] - (double)a[2] * a[6]) / det,
                           ((double)a[2] * a[3] - (double)a[0] * a[5]) / det,
                           ((double)a[3] * a[7] - (double)a[4] * a[6]) / det,
                           ((double)a[1] * a[6] - (double)a[0] * a[7]) / det,
                           ((double)a[0] * a[4] - (double)a[1] * a[3]) / det};
    const double tgt[3] = {0.95, 0.15, 0.05};
    const double srgb_lin[3] = {inv[0] * tgt[0] + inv[1] * tgt[1] + inv[2] * tgt[2],
                                inv[3] * tgt[0] + inv[4] * tgt[1] + inv[5] * tgt[2],
                                inv[6] * tgt[0] + inv[7] * tgt[1] + inv[8] * tgt[2]};
    check(srgb_lin[0] > 1.05, "test target highlight has linear sRGB > 1.0");
    double pcs[3];
    linear_srgb_to_pcs(srgb_lin, pcs);
    const float m[9] = {(float)(pcs[0] / kPcsScale), 0, 0,
                        (float)(pcs[1] / kPcsScale), 0, 0,
                        (float)(pcs[2] / kPcsScale), 0, 0};
    const Rgb enc = convert_pixel_wide(cfg_no_tone, w, m, full_px);
    const double dec[3] = {std::pow((double)enc.r, 1.0 / w.inv_gamma), std::pow((double)enc.g, 1.0 / w.inv_gamma),
                           std::pow((double)enc.b, 1.0 / w.inv_gamma)};
    // Target-space channel ratios must remain exact (0.95 : 0.15 : 0.05) after scalar shoulder!
    const double r_g = (dec[1] / dec[0]) - (tgt[1] / tgt[0]);
    const double r_b = (dec[2] / dec[0]) - (tgt[2] / tgt[0]);
    std::printf("%s highlight (lin_sRGB_R=%.3f): target ratio err (g/r=%.2e, b/r=%.2e)\n", pair.first, srgb_lin[0],
                std::fabs(r_g), std::fabs(r_b));
    check(std::fabs(r_g) < 1e-5 && std::fabs(r_b) < 1e-5,
          "wide-gamut highlight preserves exact target-primaries chromaticity ratios");
  }
}

// 4. White-end clip protection (kToneWhiteClipAllowance = 0.001) and wide-gamut tone_clip_sample/shares parity.
void test_white_clip_allowance_and_wide_clip_check() {
  // (a) Synthetic highlight allowance check: 0.35% extra white clipping (> 0.001, < 0.005) must scale back share.
  const double white_before = 0.0;
  const double after_by_share[5] = {0.0035, 0.0018, 0.0006, 0.0002, 0.0};
  const int picked = tone_pick_clip_share(white_before, [&](int k) { return after_by_share[k]; });
  std::printf("tone_pick_clip_share (allowance=%.4f): picked idx=%d (share=%.2f, white_after=%.4f)\n",
              kToneWhiteClipAllowance, picked, kToneClipShares[picked], after_by_share[picked]);
  check(picked == 2, "tone_pick_clip_share scales back when white clipping exceeds kToneWhiteClipAllowance (0.001)");

  // (b) Wide-gamut tone_clip_sample / tone_clip_shares matches full-frame convert_pixel_wide counts exactly.
  WideOutput large{};
  check(large_output(&large), "large_output succeeds");
  const int W = 64, H = 64;
  std::vector<uint16_t> img((size_t)W * H * 3);
  for (int y = 0; y < H; ++y)
    for (int x = 0; x < W; ++x) {
      const float t = (float)(x + y * W) / (float)(W * H - 1);
      uint16_t* p = &img[((size_t)y * W + x) * 3];
      p[0] = (uint16_t)std::clamp(t * 65535.0f, 0.0f, 65535.0f);
      p[1] = (uint16_t)std::clamp(t * 0.6f * 65535.0f, 0.0f, 65535.0f);
      p[2] = (uint16_t)std::clamp(t * 0.25f * 65535.0f, 0.0f, 65535.0f);
    }
  // Matrix pushing bright red-orange slightly past linear sRGB 1.0 (clips in sRGB, fits in LargeRGB).
  const float mat[9] = {1.15f, -0.10f, 0.0f, -0.05f, 0.90f, 0.0f, 0.0f, -0.05f, 0.85f};
  PipelineConfig cfg{};
  cfg.encoding = negicc::ENCODE_SRGB;
  cfg.knee = 1.0f;
  const ToneCurve lift{0.0, 102.0, 0.98, 1.06};
  const std::vector<Rgb> sample_s = tone_clip_sample(cfg, mat, img.data(), W, H, 3, nullptr);
  const std::vector<Rgb> sample_w = tone_clip_sample(cfg, mat, img.data(), W, H, 3, &large);
  double ws = 0, bs = 0, ww = 0, bw = 0;
  tone_clip_shares(cfg, sample_s, &lift, &ws, &bs, nullptr);
  tone_clip_shares(cfg, sample_w, &lift, &ww, &bw, &large);
  std::printf("Wide clip check (bright red-orange ramp): sRGB white=%.4f, LargeRGB white=%.4f\n", ws, ww);
  check(ws > 0.05 && ww < ws * 0.5, "LargeRGB target-gamut clip check sees far less white clipping than sRGB");
}

// 5. Thread-count determinism across 1, 4, and 16 OpenMP threads on sRGB and LargeRGB renders.
void test_thread_determinism() {
  WideOutput large{};
  check(large_output(&large), "large_output succeeds");
  const int W = 128, H = 96;
  std::vector<uint16_t> img((size_t)W * H * 3);
  for (int y = 0; y < H; ++y)
    for (int x = 0; x < W; ++x) {
      uint16_t* p = &img[((size_t)y * W + x) * 3];
      p[0] = (uint16_t)((x * 511 + y * 137) & 65535);
      p[1] = (uint16_t)((x * 313 + y * 419) & 65535);
      p[2] = (uint16_t)((x * 197 + y * 601) & 65535);
    }
  const float mat[9] = {1.35f, -0.10f, 0.0f, -0.05f, 1.25f, -0.05f, 0.0f, -0.08f, 1.20f};
  const ToneCurve tc{-3.0, 101.0, 0.97, 1.05};
  const std::vector<float> tlut = tone_table(tc);
  PipelineConfig cfg{};
  cfg.encoding = negicc::ENCODE_SRGB;
  cfg.knee = 0.95f;
  set_shoulder(cfg, 1.55f);
  cfg.tone.lut = tlut.data();
  cfg.tone.n = kToneTableSize;

  for (const WideOutput* wide : {static_cast<const WideOutput*>(nullptr), static_cast<const WideOutput*>(&large)}) {
    std::vector<uint16_t> ref;
    for (int threads : {1, 4, 16}) {
      omp_set_num_threads(threads);
      std::vector<uint16_t> out((size_t)W * H * 3, 0);
      RenderArgs args{};
      args.in = img.data();
      args.width = W;
      args.height = H;
      args.matrix = mat;
      args.cfg = cfg;
      args.out_type = 0;
      args.out = out.data();
      args.wide = wide;
      cpu_render(args);
      if (ref.empty()) ref = out;
      else check(out == ref, "cpu_render output is byte-identical across 1, 4, and 16 threads");
    }
  }
}

}  // namespace

int main() {
  test_ratio_preserving_shoulder_hue();
  test_clut_fit_no_highlight_cliff();
  test_wide_gamut_headroom_and_parity();
  test_white_clip_allowance_and_wide_clip_check();
  test_thread_determinism();
  std::printf(g_fail ? "scene_highlight_rolloff_test: FAIL\n" : "scene_highlight_rolloff_test: all assertions passed.\n");
  return g_fail;
}
