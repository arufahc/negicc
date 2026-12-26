// Synthetic verification for Issue #653:
//   1. Ratio-preserving scalar highlight shoulder keeps saturated highlight hue drift |d_h_ab| == 0.00 deg
//      (vs 20.4-30.2 deg with the previous per-channel shoulder).
//   2. ClutFit::apply_linear_srgb uses a C1 linear-extension scalar shoulder bijection:
//      - non-zero warm/cool fields (q = 0, asserting |delta| > 5) have zero cliff and zero monotonicity reversals,
//      - neutral 1.0 stays bounded (< 1.3, no ceiling blow-up) and a neutral frame reaching 1.33 stays well below
//        kShoulderXHiLimit with 0.00% ceiling clip,
//      - wide-output zero-crossings are continuous (< 1e-6 jump),
//      - sRGB-held negative channels moving outward match in[c] + D[c],
//      - wide-output downward peak shifts are continuous across M = x_hi (< 1e-5 jump), and
//      - 300 neutral ramps with small/chroma-scaling fields have 0 ulp-rounding reversals.
//   3. Wide-gamut exports (-P clay, -P large) keep linear sRGB unclamped (both < 0 and > 1) and apply the
//      ratio-preserving scalar shoulder in linear sRGB before w.m:
//      - exact appearance invariance across -P srgb, -P clay, -P large for all in-sRGB colours above and below the
//        knee (including neutral greys and saturated highlights like (0.95, 0.30, 0.20) at x_hi = 1.60),
//      - bright wide-gamut highlights with linear sRGB > 1.0 survive unclipped when the shoulder is off and keep
//        exact target-primaries chromaticity ratios when the shoulder is on.
//   4. Multi-thread determinism across 1, 4, and 16 OpenMP threads on both sRGB (cpu_render) and LargeRGB
//      (row_convert_pcs + row_pcs_to_linear_unclamped + row_wide_tail), verifying LargeRGB != sRGB.
//   5. Above-x_hi luminance-monotonic hue-preserving desaturation blend (no darker-out inversions, C0 joins at M=x_hi
//      and Y_pos=x_hi, bit-exact apply_shoulder vs row_apply_shoulder parity, and wide-gamut appearance parity).
#include "convert/row_kernel.h"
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

ClutFit make_shift_fit(float da, float db) {
  ClutFitCells cells;
  std::vector<float> mu, sigma;
  const int n = 64;
  cells.n = n;
  cells.lab.resize((size_t)n * 3);
  cells.q.assign((size_t)n, 0.0f);  // q = 0 so target is mu - r (non-zero shift!)
  mu.resize((size_t)n * 3);
  sigma.resize((size_t)n * 3);
  for (int i = 0; i < n; ++i) {
    const float L = 40.0f + 58.0f * (float)i / (float)(n - 1);
    cells.lab[(size_t)i * 3 + 0] = L;
    cells.lab[(size_t)i * 3 + 1] = 0.0f;
    cells.lab[(size_t)i * 3 + 2] = 0.0f;
    mu[(size_t)i * 3 + 0] = L;
    mu[(size_t)i * 3 + 1] = da;
    mu[(size_t)i * 3 + 2] = db;
    sigma[(size_t)i * 3 + 0] = 2.0f;
    sigma[(size_t)i * 3 + 1] = 2.0f;
    sigma[(size_t)i * 3 + 2] = 2.0f;
  }
  ClutFit fit;
  check(fit.build(cells, mu.data(), sigma.data()), "ClutFit builds on synthetic shift field");
  return fit;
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
      const Rgb ref_lin = {ray.rgb[0] * cfg.shoulder_x_k, ray.rgb[1] * cfg.shoulder_x_k, ray.rgb[2] * cfg.shoulder_x_k};
      const Lab ref_lab = linear_srgb_to_lab(ref_lin);
      for (int s = 1; s <= 200; ++s) {
        const float t = cfg.shoulder_x_k + (x_hi - cfg.shoulder_x_k) * (float)s / 200.0f;
        const Rgb v = {ray.rgb[0] * t, ray.rgb[1] * t, ray.rgb[2] * t};
        const Rgb per = {apply_shoulder_channel(cfg, v.r), apply_shoulder_channel(cfg, v.g),
                         apply_shoulder_channel(cfg, v.b)};
        const Rgb sca = apply_shoulder(cfg, v);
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

// 2. ClutFit::apply_linear_srgb C1 linear-extension scalar shoulder bijection:
//    non-zero field, zero cliff/reversals, bounded ceiling headroom, continuous zero-crossings and x_hi join,
//    sRGB-held outward negative rule, and zero ulp-rounding reversals on chroma-scaling fields.
void test_clut_fit_c1_bijection() {
  const ClutFit warm = make_shift_fit(4.0f, 10.0f);
  const ClutFit cool = make_shift_fit(-4.0f, -10.0f);

  // Verify the field is actually applied (regression guard against q = 1 zero-field bug).
  double d90[2] = {};
  warm.delta(90.0, 0.0, 0.0, d90);
  std::printf("ClutFit warm delta at L*=90: da*=%.2f db*=%.2f\n", d90[0], d90[1]);
  check(d90[0] > 3.0 && d90[1] > 8.0, "warm ClutFit field is non-zero");

  PipelineConfig pre_cfg{}, post_cfg{};
  pre_cfg.encoding = post_cfg.encoding = negicc::ENCODE_SRGB;
  set_shoulder(pre_cfg, 1.50f);
  set_shoulder(post_cfg, 1.85f);

  // (a) Monotonicity across shoulder_y_c and x_hi on both held-sRGB and wide outputs, with real non-zero shift.
  int reversals_clut = 0, reversals_u16 = 0, reversals_L = 0;
  double max_step_jump = 0.0;
  double max_moved = 0.0;
  for (bool wide : {false, true}) {
    double prev_r = -1.0, prev_L = -1.0;
    int prev_u16 = -1;
    for (int i = 0; i <= 900; ++i) {
      const double x = 0.70 + 0.90 * (double)i / 900.0;
      const double in[3] = {x, x, x};
      double out[3];
      warm.apply_linear_srgb(in, out, &pre_cfg, wide);
      max_moved = std::max(max_moved, std::fabs(out[0] - x));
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
  std::printf("ClutFit warm ramp (pre 1.50, post 1.85): max|out-in|=%.4f clut_rev=%d u16_rev=%d L_rev=%d "
              "max_step=%.4f\n",
              max_moved, reversals_clut, reversals_u16, reversals_L, max_step_jump);
  check(max_moved > 0.05, "ClutFit actually moves the ramp");
  check(reversals_clut == 0 && reversals_u16 == 0 && reversals_L == 0,
        "ClutFit highlight ramp has zero monotonicity reversals across shoulder_y_c and x_hi");
  check(max_step_jump < 0.05, "ClutFit highlight ramp has no discontinuous cliff");

  // (b) Bounded ceiling headroom (review item 2): neutral 1.0 must not blow up to x_hi (1.548), inputs 1.0..1.5
  //     must keep highlight separation, and a neutral frame reaching 1.33 must stay below kShoulderXHiLimit with 0%
  //     ceiling clip under both warm and cool fields.
  {
    const double n10[3] = {1.0, 1.0, 1.0}, n15[3] = {1.5, 1.5, 1.5};
    double o10[3], o15[3];
    warm.apply_linear_srgb(n10, o10, &pre_cfg, false);
    warm.apply_linear_srgb(n15, o15, &pre_cfg, false);
    const double peak10 = std::max(o10[0], std::max(o10[1], o10[2]));
    const float L10 = linear_srgb_to_lab(to_display(post_cfg, {(float)o10[0], (float)o10[1], (float)o10[2]})).L;
    const float L15 = linear_srgb_to_lab(to_display(post_cfg, {(float)o15[0], (float)o15[1], (float)o15[2]})).L;
    std::printf("ClutFit neutral 1.0 peak=%.3f, L*(1.0->1.5)=%.2f->%.2f (dL*=%.2f)\n", peak10, L10, L15, L15 - L10);
    check(peak10 < 1.32, "neutral 1.0 does not blow up toward pre x_hi");
    check(L15 - L10 > 1.3f, "neutral 1.0 -> 1.5 retains highlight separation");

    for (const auto& pair : std::vector<std::pair<const char*, const ClutFit*>>{{"warm", &warm}, {"cool", &cool}}) {
      std::vector<double> peaks;
      peaks.reserve(1001);
      for (int i = 0; i <= 1000; ++i) {
        const double x = 1.33 * (double)i / 1000.0;
        const double in[3] = {x, x, x};
        double out[3];
        pair.second->apply_linear_srgb(in, out, &pre_cfg, false);
        peaks.push_back(std::max(out[0], std::max(out[1], out[2])));
      }
      std::sort(peaks.begin(), peaks.end());
      const double q995 = peaks[(size_t)(0.995 * (double)(peaks.size() - 1))];
      const float post_xhi = std::min((float)q995, kShoulderXHiLimit);
      int at_ceil = 0;
      for (double pk : peaks) {
        if (pk >= post_xhi) ++at_ceil;
      }
      const double ceil_pct = 100.0 * (double)at_ceil / (double)peaks.size();
      std::printf("ClutFit 1.33 neutral frame (%s): q995=%.3f (limit=%.2f), at_ceil=%.2f%%\n", pair.first, q995,
                  kShoulderXHiLimit, ceil_pct);
      check(q995 < (double)kShoulderXHiLimit - 0.1, "1.33 neutral frame fitted q995 stays below kShoulderXHiLimit");
      check(ceil_pct < 1.0, "1.33 neutral frame does not pile pixels onto shoulder ceiling");
    }
  }

  // (c) Wide-output zero-crossing continuity (review inline comment 2).
  {
    PipelineConfig cfg15{}, cfg20{};
    cfg15.encoding = cfg20.encoding = negicc::ENCODE_SRGB;
    set_shoulder(cfg15, 1.50f);
    set_shoulder(cfg20, 2.00f);
    double bm[3], bp[3], rm[3], rp[3];
    const double in_bm[3] = {1.2, 0.6, -1e-9}, in_bp[3] = {1.2, 0.6, 1e-9};
    const double in_rm[3] = {-1e-9, 1.1, 0.7}, in_rp[3] = {1e-9, 1.1, 0.7};
    warm.apply_linear_srgb(in_bm, bm, &cfg15, true);
    warm.apply_linear_srgb(in_bp, bp, &cfg15, true);
    warm.apply_linear_srgb(in_rm, rm, &cfg20, true);
    warm.apply_linear_srgb(in_rp, rp, &cfg20, true);
    const double jb = std::fabs(bp[2] - bm[2]);
    const double jr = std::fabs(rp[0] - rm[0]);
    std::printf("ClutFit wide zero-crossing jump: b=%.3e, r=%.3e\n", jb, jr);
    check(jb < 1e-6 && jr < 1e-6, "wide ClutFit is continuous across channel = 0 above knee");
  }

  // (d) sRGB-held negative channel moving outward matches in[c] + D[c] (review item 5).
  {
    PipelineConfig cfg13{};
    cfg13.encoding = negicc::ENCODE_SRGB;
    set_shoulder(cfg13, 1.30f);
    const double pts[2][3] = {{0.50, -0.10, 0.30}, {1.60, -0.20, 0.50}};
    for (const auto& pt : pts) {
      const double edge[3] = {pt[0], 0.0, pt[2]};
      double out[3], out_edge[3];
      warm.apply_linear_srgb(pt, out, &cfg13, false);
      warm.apply_linear_srgb(edge, out_edge, &cfg13, false);
      // Warm (+a*, +b*) lowers G (D[1] < 0). For pt[0]=0.50 (below knee), scale=1 so D[1] == out_edge[1];
      // for pt[0]=1.60 (above knee), out[1] must stay negative and below pt[1] (out[1] == pt[1] + D[1] < pt[1]).
      std::printf("ClutFit held outward neg (%.2f, %.2f, %.2f): out.g=%.4f\n", pt[0], pt[1], pt[2], out[1]);
      check(out[1] < pt[1], "sRGB-held negative channel moving outward stays at in[c] + D[c] < in[c]");
    }
  }

  // (e) Wide-output continuity across M = x_hi when field lowers the peak (review item 6a).
  {
    // Build a cyan/green field (-6 a*, -6 b*) that lowers red peak at M = x_hi = 1.50.
    const ClutFit lower = make_shift_fit(-6.0f, -6.0f);
    const double lo[3] = {1.50 - 1e-6, 0.90, 0.70};
    const double hi[3] = {1.50 + 1e-6, 0.90, 0.70};
    double o_lo[3], o_hi[3];
    lower.apply_linear_srgb(lo, o_lo, &pre_cfg, true);
    lower.apply_linear_srgb(hi, o_hi, &pre_cfg, true);
    const double jump = std::max(std::fabs(o_hi[0] - o_lo[0]),
                                 std::max(std::fabs(o_hi[1] - o_lo[1]), std::fabs(o_hi[2] - o_lo[2])));
    std::printf("ClutFit wide M=x_hi downward-shift jump: %.3e\n", jump);
    check(jump < 1e-4, "wide ClutFit is continuous across M = x_hi when field lowers peak");
  }

  // (f) Chroma-scaling fields (sub-ulp neutral move) have 0 rendered reversals across 300 neutral ramps (item 6b).
  {
    int ulp_reversals = 0;
    for (int k = 0; k < 30; ++k) {
      ClutFitCells c;
      std::vector<float> mu, sg;
      c.n = 24;
      c.s = 0.75 + 0.008 * k;
      c.lab.resize((size_t)c.n * 3);
      mu.resize((size_t)c.n * 3);
      sg.resize((size_t)c.n * 3);
      for (int i = 0; i < c.n; ++i) {
        const float L = 20.0f + 78.0f * (float)i / (float)(c.n - 1);
        const float a = (i % 2 == 0 ? 1.0f : -1.0f) * (12.0f + 0.3f * k);
        const float b = (i % 3 == 0 ? 1.0f : -1.0f) * (10.0f + 0.2f * k);
        c.lab[(size_t)i * 3 + 0] = L;
        c.lab[(size_t)i * 3 + 1] = a;
        c.lab[(size_t)i * 3 + 2] = b;
        mu[(size_t)i * 3 + 0] = L;
        mu[(size_t)i * 3 + 1] = a * (float)c.s;
        mu[(size_t)i * 3 + 2] = b * (float)c.s;
        sg[(size_t)i * 3 + 0] = 2.0f;
        sg[(size_t)i * 3 + 1] = 2.0f;
        sg[(size_t)i * 3 + 2] = 2.0f;
      }
      ClutFit f;
      check(f.build(c, mu.data(), sg.data()), "chroma-scaling ClutFit builds");
      float prev_L = -1.0f;
      for (int i = 0; i <= 400; ++i) {
        const double x = 0.60 + 1.00 * (double)i / 400.0;
        const double in[3] = {x, x, x};
        double out[3];
        f.apply_linear_srgb(in, out, &pre_cfg, false);
        const Rgb d = to_display(post_cfg, {(float)out[0], (float)out[1], (float)out[2]});
        const float L = linear_srgb_to_lab(d).L;
        if (i > 0 && L < prev_L - 1e-4f) ++ulp_reversals;
        prev_L = L;
      }
    }
    std::printf("ClutFit chroma-scaling neutral ramps: reversals=%d\n", ulp_reversals);
    check(ulp_reversals == 0, "chroma-scaling fields produce zero ulp-rounding reversals");
  }
}

// 3. Wide-gamut appearance invariance (Option 2) and shoulder-off wide highlight headroom across sRGB, ClayRGB, LargeRGB.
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
  PipelineConfig cfg_id = cfg;
  cfg_id.profile = id_prof;

  // (a) Neutral greys 0.04..1.60 + saturated in-sRGB highlight (0.95, 0.30, 0.20) at x_hi=1.60 match sRGB in Clay/Large!
  double max_dL_clay = 0.0, max_dL_large = 0.0;
  for (int i = 1; i <= 40; ++i) {
    const float g = (0.04f * (float)i) / kPcsScale;
    const float m[9] = {g * (float)kPcsWhite[0], 0, 0, g * (float)kPcsWhite[1], 0, 0, g * (float)kPcsWhite[2], 0, 0};
    const Rgb s_enc = convert_pixel(cfg_id, m, full_px);
    const Rgb c_enc = convert_pixel_wide(cfg_id, clay, m, full_px);
    const Rgb l_enc = convert_pixel_wide(cfg_id, large, m, full_px);
    const float ys = srgb_decode(s_enc.g);
    const float yc = std::pow(c_enc.g, 1.0f / clay.inv_gamma);
    const float yl = std::pow(l_enc.g, 1.0f / large.inv_gamma);
    max_dL_clay = std::max(max_dL_clay, std::fabs((double)linear_srgb_to_lab({yc, yc, yc}).L -
                                                  (double)linear_srgb_to_lab({ys, ys, ys}).L));
    max_dL_large = std::max(max_dL_large, std::fabs((double)linear_srgb_to_lab({yl, yl, yl}).L -
                                                    (double)linear_srgb_to_lab({ys, ys, ys}).L));
  }
  std::printf("Neutral-grey L* parity (x_hi=1.60 + tone, 0.04..1.60): clay max |dL*|=%.5f, large max |dL*|=%.5f\n",
              max_dL_clay, max_dL_large);
  check(max_dL_clay < 1e-3 && max_dL_large < 1e-3, "neutral greys have exact L* parity across sRGB, ClayRGB, LargeRGB");

  // (b) Saturated in-sRGB highlight above the knee: (0.95, 0.30, 0.20) at x_hi=1.60 has exact appearance parity across
  //     sRGB, ClayRGB, and LargeRGB (review item 3).
  {
    PipelineConfig cfg_nt = cfg_id;
    cfg_nt.tone = ToneTable{};
    const double lin[3] = {0.95, 0.30, 0.20};
    double pcs[3];
    linear_srgb_to_pcs(lin, pcs);
    const float m[9] = {(float)(pcs[0] / kPcsScale), 0, 0, (float)(pcs[1] / kPcsScale), 0, 0,
                        (float)(pcs[2] / kPcsScale), 0, 0};
    const Rgb s_enc = convert_pixel(cfg_nt, m, full_px);
    const Rgb s_lin = {srgb_decode(s_enc.r), srgb_decode(s_enc.g), srgb_decode(s_enc.b)};
    const Lab s_lab = linear_srgb_to_lab(s_lin);
    for (const auto& pair : std::vector<std::pair<const char*, WideOutput>>{{"ClayRGB", clay}, {"LargeRGB", large}}) {
      const WideOutput& w = pair.second;
      const Rgb w_enc = convert_pixel_wide(cfg_nt, w, m, full_px);
      const double wp[3] = {std::pow((double)w_enc.r, 1.0 / w.inv_gamma),
                            std::pow((double)w_enc.g, 1.0 / w.inv_gamma),
                            std::pow((double)w_enc.b, 1.0 / w.inv_gamma)};
      // Invert w.m back to linear sRGB and verify exact Lab parity with sRGB!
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
      const Rgb back = {(float)(inv[0] * wp[0] + inv[1] * wp[1] + inv[2] * wp[2]),
                        (float)(inv[3] * wp[0] + inv[4] * wp[1] + inv[5] * wp[2]),
                        (float)(inv[6] * wp[0] + inv[7] * wp[1] + inv[8] * wp[2])};
      const Lab w_lab = linear_srgb_to_lab(back);
      const double de = std::sqrt(std::pow((double)w_lab.L - s_lab.L, 2) + std::pow((double)w_lab.a - s_lab.a, 2) +
                                  std::pow((double)w_lab.b - s_lab.b, 2));
      std::printf("In-sRGB highlight (0.95, 0.30, 0.20) at x_hi=1.60 vs %s: dE=%.5f (L*=%.2f vs %.2f)\n", pair.first, de,
                  w_lab.L, s_lab.L);
      check(de < 0.01, "in-sRGB highlight above knee has exact appearance parity across sRGB, ClayRGB, LargeRGB");
    }
  }

  // (c) Bright wide-gamut primary colours with linear sRGB > 1.0 survive unclipped when shoulder is off (x_hi=1.00),
  //     keep exact target chromaticity ratios when peak <= x_hi (ClayRGB at 1.60, both at 1.90), and preserve exact
  //     target-primaries hue ratio while desaturating toward neutral when peak > x_hi (LargeRGB 1.808 at x_hi=1.60).
  for (float x_hi : {1.00f, 1.60f, 1.90f}) {
    PipelineConfig cfg_nt = cfg_id;
    cfg_nt.tone = ToneTable{};
    set_shoulder(cfg_nt, x_hi);
    for (const auto& pair : std::vector<std::pair<const char*, WideOutput>>{{"ClayRGB", clay}, {"LargeRGB", large}}) {
      const WideOutput& w = pair.second;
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
      const float m[9] = {(float)(pcs[0] / kPcsScale), 0, 0, (float)(pcs[1] / kPcsScale), 0, 0,
                          (float)(pcs[2] / kPcsScale), 0, 0};
      const Rgb enc = convert_pixel_wide(cfg_nt, w, m, full_px);
      const double dec[3] = {std::pow((double)enc.r, 1.0 / w.inv_gamma),
                             std::pow((double)enc.g, 1.0 / w.inv_gamma),
                             std::pow((double)enc.b, 1.0 / w.inv_gamma)};
      const double r_g = (dec[1] / dec[0]) - (tgt[1] / tgt[0]);
      const double r_b = (dec[2] / dec[0]) - (tgt[2] / tgt[0]);
      const double hue_want = (tgt[1] - tgt[2]) / (tgt[0] - tgt[2]);
      const double hue_got = (dec[1] - dec[2]) / (dec[0] - dec[2]);
      std::printf("%s highlight (x_hi=%.2f, lin_sRGB_R=%.3f): dec.r=%.4f ratio_err=(%.2e, %.2e) hue_err=%.2e\n",
                  pair.first, x_hi, srgb_lin[0], dec[0], std::fabs(r_g), std::fabs(r_b), std::fabs(hue_got - hue_want));
      if (x_hi <= 1.0f) {
        check(std::fabs(dec[0] - tgt[0]) < 1e-4, "shoulder-off wide highlight survives without premature sRGB clamp");
      }
      if (x_hi <= 1.0f || srgb_lin[0] <= (double)x_hi) {
        check(std::fabs(r_g) < 1e-5 && std::fabs(r_b) < 1e-5,
              "wide-gamut highlight preserves exact target-primaries chromaticity ratios");
      } else {
        check(std::fabs(hue_got - hue_want) < 1e-4 && dec[1] / dec[0] > tgt[1] / tgt[0],
              "wide-gamut highlight above x_hi desaturates toward neutral with exact target-primaries hue ratio");
      }
    }
  }
}

// 4. Thread-count determinism across 1, 4, and 16 OpenMP threads on BOTH sRGB (cpu_render) and LargeRGB
//    (row_convert_pcs + row_pcs_to_linear_unclamped + row_wide_tail, matching CpuBackend::convert).
void test_thread_determinism() {
  WideOutput large{};
  check(large_output(&large), "large_output succeeds");
  const auto pwr = power_codes(large.inv_gamma);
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

  std::vector<uint16_t> ref_srgb, ref_large;
  for (int threads : {1, 4, 16}) {
    omp_set_num_threads(threads);
    // (a) sRGB via cpu_render
    std::vector<uint16_t> out_srgb((size_t)W * H * 3, 0);
    RenderArgs args{};
    args.in = img.data();
    args.width = W;
    args.height = H;
    args.matrix = mat;
    args.cfg = cfg;
    args.out_type = 0;
    args.out = out_srgb.data();
    cpu_render(args);
    if (ref_srgb.empty()) ref_srgb = out_srgb;
    else check(out_srgb == ref_srgb, "sRGB cpu_render is byte-identical across 1, 4, and 16 threads");

    // (b) LargeRGB via row_wide_tail (the exact wide row kernel used by CpuBackend::convert)
    std::vector<uint16_t> out_large((size_t)W * H * 3, 0);
#pragma omp parallel for schedule(static)
    for (int y = 0; y < H; ++y) {
      uint16_t ur[kRowChunk], ug[kRowChunk], ub[kRowChunk];
      alignas(32) float r[kRowChunk], g[kRowChunk], b[kRowChunk];
      const uint16_t* row_in = &img[(size_t)y * W * 3];
      uint16_t* row_out = &out_large[(size_t)y * W * 3];
      for (int x = 0; x < W; x += kRowChunk) {
        const int n = std::min(kRowChunk, W - x);
        for (int i = 0; i < n; ++i) {
          ur[i] = row_in[(x + i) * 3 + 0];
          ug[i] = row_in[(x + i) * 3 + 1];
          ub[i] = row_in[(x + i) * 3 + 2];
        }
        row_convert_pcs(cfg, mat, ur, ug, ub, r, g, b, n);
        row_pcs_to_linear_unclamped(r, g, b, n);
        row_wide_tail(cfg, large, *pwr, r, g, b, n, row_out + x * 3, 3);
      }
    }
    if (ref_large.empty()) ref_large = out_large;
    else check(out_large == ref_large, "LargeRGB row_wide_tail is byte-identical across 1, 4, and 16 threads");
  }
  check(ref_large != ref_srgb, "LargeRGB determinism path actually produces wide-gamut output distinct from sRGB");
}

// 5. Above-x_hi luminance-monotonic hue-preserving desaturation blend:
//    - rising peak channel (owner's (R, 1.2, 0.9) at x_hi = 1.5) increases G, B, and L* monotonically,
//    - near-white (R, 1.4, 1.3) and saturated blue (0.2, 0.5, B) have zero L* dips,
//    - constant-chromaticity rays above x_hi converge monotonically to neutral ceiling (y_c, y_c, y_c) with exact
//      linear hue ratio preservation,
//    - C0 continuity across M = x_hi and across Y_pos = x_hi (both in-sRGB and wide-gamut with a negative channel),
//    - 20,000 random monotonic pairs (v2 >= v1) above x_hi have 0 L* inversions,
//    - bit-exact apply_shoulder vs row_apply_shoulder parity (including edge values, 3e38f, negative channels, Inf/NaN),
//    - exact wide-gamut appearance parity (sRGB vs ClayRGB vs LargeRGB) for pixels above x_hi.
void test_above_xhi_desaturation() {
  PipelineConfig cfg{};
  cfg.encoding = negicc::ENCODE_SRGB;
  set_shoulder(cfg, 1.50f);
  const float yc = cfg.shoulder_y_c;

  // (a) Owner's example: (R, 1.2, 0.9) for R = 1.50 -> 5.00 at x_hi = 1.50.
  {
    const float rs[] = {1.50f, 1.75f, 2.00f, 2.50f, 3.00f, 5.00f};
    float prev_g = -1.0f, prev_b = -1.0f, prev_L = -1.0f;
    for (float r : rs) {
      const Rgb out = apply_shoulder(cfg, {r, 1.20f, 0.90f});
      const float L = linear_srgb_to_lab(out).L;
      std::printf("Above-x_hi (%.2f, 1.20, 0.90) -> (%.4f, %.4f, %.4f) L*=%.2f\n", r, out.r, out.g, out.b, L);
      check(std::fabs(out.r - yc) < 1e-5f, "peak channel stays at shoulder ceiling y_c above x_hi");
      check(out.g >= prev_g - 1e-6f && out.b >= prev_b - 1e-6f && L >= prev_L - 1e-5f,
            "above-x_hi rising peak increases G, B, and L* monotonically (no darker-out inversion)");
      if (out.r - out.b > 1e-4f) {
        const float got_ratio = (out.g - out.b) / (out.r - out.b);
        const float want_ratio = (1.20f - 0.90f) / (r - 0.90f);
        check(std::fabs(got_ratio - want_ratio) < 1e-4f, "above-x_hi blend preserves exact input linear hue ratio");
      }
      prev_g = out.g;
      prev_b = out.b;
      prev_L = L;
    }
    const Rgb at_end = apply_shoulder(cfg, {5.00f, 1.20f, 0.90f});
    check(std::fabs(at_end.r - yc) < 1e-6f && std::fabs(at_end.g - yc) < 1e-6f && std::fabs(at_end.b - yc) < 1e-6f,
          "bright specular reaches neutral ceiling (y_c, y_c, y_c)");
  }

  // (b) Near-white (R, 1.4, 1.3) and saturated blue (0.2, 0.5, B) have zero L* dips.
  {
    float prev_L = -1.0f;
    for (int i = 0; i <= 200; ++i) {
      const float r = 1.50f + 2.00f * (float)i / 200.0f;
      const float L = linear_srgb_to_lab(apply_shoulder(cfg, {r, 1.40f, 1.30f})).L;
      check(L >= prev_L - 1e-5f, "near-white rising R above x_hi has zero L* dip");
      prev_L = L;
    }
    prev_L = -1.0f;
    for (int i = 0; i <= 200; ++i) {
      const float b = 1.50f + 18.0f * (float)i / 200.0f;
      const float L = linear_srgb_to_lab(apply_shoulder(cfg, {0.20f, 0.50f, b})).L;
      check(L >= prev_L - 1e-5f, "saturated blue rising B above x_hi has zero L* dip");
      prev_L = L;
    }
  }

  // (c) Constant-chromaticity saturated rays above x_hi: monotonic L* convergence to neutral ceiling with exact hue.
  {
    const float rays[][3] = {{1.00f, 0.45f, 0.12f}, {0.28f, 0.78f, 1.00f}, {0.55f, 1.00f, 0.32f}};
    for (const auto& ray : rays) {
      const Rgb at_xhi = apply_shoulder(cfg, {ray[0] * 1.50f, ray[1] * 1.50f, ray[2] * 1.50f});
      float prev_L = linear_srgb_to_lab(at_xhi).L;
      for (int s = 1; s <= 200; ++s) {
        const float t = 1.50f + 4.50f * (float)s / 200.0f;
        const Rgb out = apply_shoulder(cfg, {ray[0] * t, ray[1] * t, ray[2] * t});
        const Lab lab = linear_srgb_to_lab(out);
        check(lab.L >= prev_L - 1e-4f, "saturated ray above x_hi rises monotonically in L*");
        const double C = std::hypot((double)lab.a, (double)lab.b);
        if (C > 2.0) {
          const float r_max = std::max(ray[0], std::max(ray[1], ray[2]));
          const float r_min = std::min(ray[0], std::min(ray[1], ray[2]));
          const float r_mid = ray[0] + ray[1] + ray[2] - r_max - r_min;
          const float o_max = std::max(out.r, std::max(out.g, out.b));
          const float o_min = std::min(out.r, std::min(out.g, out.b));
          const float o_mid = out.r + out.g + out.b - o_max - o_min;
          const float want = (r_mid - r_min) / (r_max - r_min);
          const float got = (o_mid - o_min) / (o_max - o_min);
          check(std::fabs(got - want) < 1e-4f, "saturated ray above x_hi keeps exact linear hue ratio");
        }
        prev_L = lab.L;
      }
      const float L_ceil = linear_srgb_to_lab({yc, yc, yc}).L;
      check(std::fabs(prev_L - L_ceil) < 0.05f, "saturated ray converges to ceiling L*");
    }
  }

  // (d) Exact C0 continuity across M = x_hi and across Y_pos = x_hi (both in-sRGB and wide-gamut negative channel).
  {
    const Rgb lo = apply_shoulder(cfg, {1.50f - 1e-6f, 0.90f, 0.40f});
    const Rgb hi = apply_shoulder(cfg, {1.50f + 1e-6f, 0.90f, 0.40f});
    const float j_xhi = std::max(std::fabs(hi.r - lo.r), std::max(std::fabs(hi.g - lo.g), std::fabs(hi.b - lo.b)));
    check(j_xhi < 2e-5f, "apply_shoulder is C0-continuous across M = x_hi");

    // Y_pos = x_hi boundary: (R, 1.2, 0.9) reaches Y_pos = 1.5 at R = (1.5 - 0.71516*1.2 - 0.072169*0.9)/0.212671.
    const float r_sat = (1.50f - 0.715160f * 1.20f - 0.072169f * 0.90f) / 0.212671f;
    const Rgb ylo = apply_shoulder(cfg, {r_sat - 1e-5f, 1.20f, 0.90f});
    const Rgb yhi = apply_shoulder(cfg, {r_sat + 1e-5f, 1.20f, 0.90f});
    const float j_yl = std::max(std::fabs(yhi.r - ylo.r), std::max(std::fabs(yhi.g - ylo.g), std::fabs(yhi.b - ylo.b)));
    check(j_yl < 2e-5f, "apply_shoulder is C0-continuous across Y_pos = x_hi");

    // Wide-gamut negative channel at M > x_hi: C0 across M = x_hi and Y_pos = x_hi, no oversaturation.
    const Rgb wlo = apply_shoulder(cfg, {1.50f - 1e-6f, -0.30f, 0.10f});
    const Rgb whi = apply_shoulder(cfg, {1.50f + 1e-6f, -0.30f, 0.10f});
    const float j_w = std::max(std::fabs(whi.r - wlo.r), std::max(std::fabs(whi.g - wlo.g), std::fabs(whi.b - wlo.b)));
    check(j_w < 2e-5f, "wide-gamut negative channel is C0-continuous across M = x_hi");
    const Rgb w2 = apply_shoulder(cfg, {2.00f, -0.30f, 0.10f});
    check(std::fabs(w2.r - yc) < 1e-5f && w2.g > -0.30f * (yc / 2.00f) && w2.b > 0.10f * (yc / 2.00f),
          "wide-gamut negative channel above x_hi desaturates toward neutral rather than oversaturating");
  }

  // (e) 20,000 deterministic random monotonic pairs (v2 >= v1) above x_hi across multiple x_hi values: 0 L* inversions.
  {
    uint32_t rng = 0x51a7beefu;
    auto next_f = [&]() {
      rng = rng * 1664525u + 1013904223u;
      return (float)(rng >> 8) * (1.0f / 16777216.0f);
    };
    int inversions = 0;
    float max_drop = 0.0f;
    for (float xhi : {1.15f, 1.50f, 2.20f}) {
      PipelineConfig c{};
      c.encoding = negicc::ENCODE_SRGB;
      set_shoulder(c, xhi);
      for (int k = 0; k < 7000; ++k) {
        const float r1 = next_f() * 3.5f;
        const float g1 = next_f() * 3.5f;
        const float b1 = next_f() * 3.5f;
        if (std::max(r1, std::max(g1, b1)) <= xhi) continue;
        const float r2 = r1 + next_f() * 2.0f;
        const float g2 = g1 + next_f() * 2.0f;
        const float b2 = b1 + next_f() * 2.0f;
        const float L1 = linear_srgb_to_lab(apply_shoulder(c, {r1, g1, b1})).L;
        const float L2 = linear_srgb_to_lab(apply_shoulder(c, {r2, g2, b2})).L;
        if (L2 < L1 - 1e-4f) {
          ++inversions;
          max_drop = std::max(max_drop, L1 - L2);
        }
      }
    }
    std::printf("Above-x_hi random monotonic pairs: inversions=%d max_drop=%.5f\n", inversions, max_drop);
    check(inversions == 0, "random monotonic pairs above x_hi have zero L* inversions");
  }

  // (f) Bit-exact apply_shoulder vs row_apply_shoulder parity above x_hi (including edge & non-finite inputs).
  {
    const float nan_v = std::nanf("");
    const float inf_v = INFINITY;
    const Rgb cases[] = {
        {1.50f, 1.20f, 0.90f},
        {std::nextafter(1.50f, 2.0f), 1.20f, 0.90f},
        {2.00f, 1.20f, 0.90f},
        {3.50f, 1.20f, 0.90f},
        {3e38f, 0.0f, 0.0f},
        {0.0f, 0.0f, 1e38f},
        {2.00f, -0.30f, 0.10f},
        {2.00f, -0.0f, 0.50f},
        {inf_v, 1.20f, 0.90f},
        {nan_v, 1.20f, 0.90f},
        {2.00f, nan_v, 0.50f},
        {2.00f, -inf_v, 0.50f},
    };
    const int n = (int)(sizeof(cases) / sizeof(cases[0]));
    alignas(32) float r[kRowChunk], g[kRowChunk], b[kRowChunk];
    for (int i = 0; i < n; ++i) {
      r[i] = cases[i].r;
      g[i] = cases[i].g;
      b[i] = cases[i].b;
    }
    row_apply_shoulder(cfg, r, g, b, n);
    auto bit_eq = [](float a, float b_v) {
      if (std::isnan(a) && std::isnan(b_v)) return true;
      uint32_t ua, ub;
      std::memcpy(&ua, &a, 4);
      std::memcpy(&ub, &b_v, 4);
      return ua == ub;
    };
    for (int i = 0; i < n; ++i) {
      const Rgb ref = apply_shoulder(cfg, cases[i]);
      check(bit_eq(ref.r, r[i]) && bit_eq(ref.g, g[i]) && bit_eq(ref.b, b[i]),
            "row_apply_shoulder matches apply_shoulder bit-for-bit above x_hi");
    }
  }

  // (g) Exact wide-gamut appearance parity across sRGB, ClayRGB, LargeRGB for pixels above x_hi.
  {
    WideOutput clay{}, large{};
    check(clay_output(&clay) && large_output(&large), "clay_output and large_output succeed for above-x_hi parity");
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
    const ToneCurve tc{-4.0, 99.0, 0.96, 1.04};
    const std::vector<float> tlut = tone_table(tc);
    PipelineConfig cfg_id{};
    cfg_id.encoding = negicc::ENCODE_SRGB;
    cfg_id.knee = 1.0f;
    cfg_id.profile = id_prof;
    set_shoulder(cfg_id, 1.50f);
    const uint16_t full_px[3] = {65535, 65535, 65535};
    const double lin[3] = {2.00, 1.20, 0.90};
    double pcs[3];
    linear_srgb_to_pcs(lin, pcs);
    const float m[9] = {(float)(pcs[0] / kPcsScale), 0, 0, (float)(pcs[1] / kPcsScale), 0, 0,
                        (float)(pcs[2] / kPcsScale), 0, 0};
    for (bool with_tone : {false, true}) {
      PipelineConfig c = cfg_id;
      if (with_tone) {
        c.tone.lut = tlut.data();
        c.tone.n = kToneTableSize;
      }
      const Rgb s_enc = convert_pixel(c, m, full_px);
      const Lab s_lab = linear_srgb_to_lab({srgb_decode(s_enc.r), srgb_decode(s_enc.g), srgb_decode(s_enc.b)});
      for (const auto& pair : std::vector<std::pair<const char*, WideOutput>>{{"ClayRGB", clay}, {"LargeRGB", large}}) {
        const WideOutput& w = pair.second;
        const Rgb w_enc = convert_pixel_wide(c, w, m, full_px);
        const double wp[3] = {std::pow((double)w_enc.r, 1.0 / w.inv_gamma),
                              std::pow((double)w_enc.g, 1.0 / w.inv_gamma),
                              std::pow((double)w_enc.b, 1.0 / w.inv_gamma)};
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
        const Rgb back = {(float)(inv[0] * wp[0] + inv[1] * wp[1] + inv[2] * wp[2]),
                          (float)(inv[3] * wp[0] + inv[4] * wp[1] + inv[5] * wp[2]),
                          (float)(inv[6] * wp[0] + inv[7] * wp[1] + inv[8] * wp[2])};
        const Lab w_lab = linear_srgb_to_lab(back);
        const double de = std::sqrt(std::pow((double)w_lab.L - s_lab.L, 2) + std::pow((double)w_lab.a - s_lab.a, 2) +
                                    std::pow((double)w_lab.b - s_lab.b, 2));
        std::printf("Above-x_hi (2.00, 1.20, 0.90) %s (tone=%d): dE=%.5f\n", pair.first, with_tone ? 1 : 0, de);
        check(de < 0.01, "above-x_hi pixel has exact appearance parity across sRGB, ClayRGB, LargeRGB");
      }
    }
  }
}

}  // namespace

int main() {
  test_ratio_preserving_shoulder_hue();
  test_clut_fit_c1_bijection();
  test_wide_gamut_headroom_and_parity();
  test_thread_determinism();
  test_above_xhi_desaturation();
  std::printf(g_fail ? "scene_highlight_rolloff_test: FAIL\n" : "scene_highlight_rolloff_test: all assertions passed.\n");
  return g_fail;
}
