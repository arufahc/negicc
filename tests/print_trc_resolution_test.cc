// negicc #661: synthetic verification of 65536-entry float input tables for rendered print conversions
// (PrintProfile::prof, PrintContinuum::trc_at / trc_entries_at / set_curves_at) vs 4096-entry ICC v2 mft2 tables.
//
// 1. Structural decoupling: PrintProfile::prof carries kPrintTrcPoints (65536) float entries per channel while
//    PrintProfile::icc keeps kPrintIccPoints (4096) lut16Type entries for strict ICC.1:2001-04 compatibility.
// 2. Dense-highlight chord accuracy on true film neutral highlight ramps (curve_grey_at, DN 1..65535 rendered to
//    16-bit -P srgb) across TriLED and white-light bundles and built-in spektrafilm + SP-3000 materials:
//    - 4096-entry tables exhibit large chord errors (hundreds to thousands of u16 codes) in dense highlights.
//    - 65536-entry float tables match exact analytic print_curve_value evaluation within <= 1 u16 code across the
//      entire 16-bit transmittance range, eliminating chord steps and blue/yellow channel-mismatch casts.
// 3. Zero new white or black clipping on neutral ramps across all built-in materials.
// 4. Thread-count determinism (1, 4, 16 threads) of cpu_render with 65536-entry print input tables, and trc_at
//    runtime / solve_print_knobs parity.
#include "negicc.h"

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace negicc;

#define NEGICC_TEST_PROFILES "profiles"

// options.cc's (sidecar.cc links it; nothing here calls it).
std::vector<std::string> result_args(const std::vector<std::string>& argv) { return argv; }

namespace {

int g_fail = 0;

void check(bool ok, const std::string& msg) {
  if (!ok) {
    std::printf("FAIL: %s\n", msg.c_str());
    g_fail = 1;
  }
}

// Render one camera-linear 16-bit RGB pixel through the print's 45^3 cLUT using exact analytic PrintContinuum::value_at
// (bypassing any input TRC table quantization/interpolation).
Rgb render_print_exact(const PrintProfile& print, double a, const double gains[3], const uint16_t px[3],
                       uint16_t out_u16[3]) {
  double t[3];
  print.continuum.tilt_at(a, t);
  const float ident[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  const PipelineConfig base = make_pipeline_config(print.prof.data, kKnee, 1.0f, ::ENCODE_SRGB);
  const Rgb corr = convert_pixel_corrected(base, ident, px);
  const float corr_c[3] = {corr.r, corr.g, corr.b};
  float mapped[3];
  for (int c = 0; c < 3; ++c) {
    const double v = print.continuum.value_at(a, t, gains ? gains[c] : 1.0, c, (double)corr_c[c], nullptr);
    mapped[c] = (float)std::clamp(v, 0.0, 1.0);
  }
  ::ProfileData no_in = print.prof.data;
  for (int c = 0; c < 3; ++c) {
    no_in.in_trc[c] = nullptr;
    no_in.in_trc_size[c] = 0;
  }
  const Rgb pcs = apply_profile(no_in, Rgb{mapped[0], mapped[1], mapped[2]});
  const Rgb disp = pcs_to_linear_srgb(pcs);
  const Rgb enc = encode_output(disp, ::ENCODE_SRGB);
  out_u16[0] = quantize_u16(enc.r);
  out_u16[1] = quantize_u16(enc.g);
  out_u16[2] = quantize_u16(enc.b);
  return disp;
}

// Render one pixel through a ParsedFilmProfile's input TRC table + cLUT to 16-bit sRGB.
Rgb render_print_table(const ParsedFilmProfile& prof, const uint16_t px[3], uint16_t out_u16[3]) {
  const float ident[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  const PipelineConfig cfg = make_pipeline_config(prof.data, kKnee, 1.0f, ::ENCODE_SRGB);
  const Rgb disp = convert_pixel_display(cfg, ident, px);
  const Rgb enc = encode_output(disp, ::ENCODE_SRGB);
  out_u16[0] = quantize_u16(enc.r);
  out_u16[1] = quantize_u16(enc.g);
  out_u16[2] = quantize_u16(enc.b);
  return disp;
}

struct RampMetrics {
  int max_u16_err = 0;
  double max_dL = 0.0;
  double max_dab = 0.0;
  int worst_g_dn = 0;
  int white_clipped = 0;
  int black_clipped = 0;
  int exact_white_clipped = 0;
  int exact_black_clipped = 0;
};

RampMetrics measure_neutral_highlight_ramp(const ProfileBundle& bundle, const PrintProfile& print, double a,
                                           int points) {
  ParsedFilmProfile prof = print.prof;
  const double gains[3] = {1.0, 1.0, 1.0};
  if (points == kPrintIccPoints) {
    // Replicate the legacy 4096-entry mft2 quantized input TRC for direct before/after comparison.
    const PrintCurves cv = print.continuum.curves_at(a, gains, kPrintIccPoints);
    for (int c = 0; c < 3; ++c) {
      prof.in_trc[c].resize(cv[c].size());
      for (size_t i = 0; i < cv[c].size(); ++i) {
        prof.in_trc[c][i] = (float)std::lround(std::clamp(cv[c][i], 0.0, 1.0) * 65535.0) / 65535.0f;
      }
      prof.data.in_trc_size[c] = (int)prof.in_trc[c].size();
    }
    prof.rebind_pointers();
  } else {
    print.continuum.set_curves_at(a, prof, gains, points);
  }

  RampMetrics m;
  const double n0 = bundle.normalization_target;
  // Dense neutral ramp sweeping from deep shadow to dense highlights (green DN down to 1).
  const double a_lo = print.continuum.a_lo();
  const double a_hi = print.continuum.a_hi();
  constexpr int kSamples = 1200;
  for (int i = 0; i < kSamples; ++i) {
    const double apd = a_lo + (a_hi - a_lo) * ((double)i / (kSamples - 1));
    double d[3];
    curve_grey_at(bundle, apd, d);
    uint16_t px[3];
    bool any_nonzero = false;
    for (int c = 0; c < 3; ++c) {
      const double dn = n0 * std::pow(10.0, -d[c]);
      const long v = std::lround(std::clamp(dn, 0.0, 65535.0));
      px[c] = (uint16_t)v;
      if (v > 0) any_nonzero = true;
    }
    if (!any_nonzero || px[1] < 1) continue;

    uint16_t u_exact[3], u_tbl[3];
    const Rgb disp_exact = render_print_exact(print, a, gains, px, u_exact);
    const Rgb disp_tbl = render_print_table(prof, px, u_tbl);

    int err = 0;
    for (int c = 0; c < 3; ++c) err = std::max(err, std::abs((int)u_tbl[c] - (int)u_exact[c]));
    const Lab le = linear_srgb_to_lab(disp_exact);
    const Lab lt = linear_srgb_to_lab(disp_tbl);
    const double dL = std::fabs((double)lt.L - le.L);
    const double dab = std::hypot((double)lt.a - le.a, (double)lt.b - le.b);
    if (err > m.max_u16_err) {
      m.max_u16_err = err;
      m.worst_g_dn = px[1];
    }
    m.max_dL = std::max(m.max_dL, dL);
    m.max_dab = std::max(m.max_dab, dab);
    if (u_tbl[0] == 65535 || u_tbl[1] == 65535 || u_tbl[2] == 65535) ++m.white_clipped;
    if (u_tbl[0] == 0 || u_tbl[1] == 0 || u_tbl[2] == 0) ++m.black_clipped;
    if (u_exact[0] == 65535 || u_exact[1] == 65535 || u_exact[2] == 65535) ++m.exact_white_clipped;
    if (u_exact[0] == 0 || u_exact[1] == 0 || u_exact[2] == 0) ++m.exact_black_clipped;
  }
  return m;
}

}  // namespace

int main() {
  struct Case {
    const char* bundle_dir;
    const char* material;
    double a;
    int expect_old_err_at_least;
  };
  const Case cases[] = {
      {"Portra400-A7R4-TriLED", "kodak_portra_endura", 0.5, 0},
      {"Portra400-A7R4-TriLED", "kodak_portra_endura", 0.8, 0},
      {"Portra400-A7R4-TriLED", "kodak_portra_endura", 1.2, 0},
      {"Portra400-A7R4-TriLED", "kodak_portra_endura", 2.0, 10},
      {"Portra400-A7R4-TriLED", "kodak_portra_endura", 3.0, 500},
      {"Portra400-A7R4-TriLED", "kodak_portra_endura", 3.5, 4000},
      {"Portra400-A7R4-TriLED", "kodak_2383", 3.5, 2500},
      {"Portra400-A7R4-TriLED", "sp3000_nega_standard", 3.0, 500},
      {"Portra400-A7R4-TriLED", "sp3000_nega_soft", 3.0, 500},
      {"Portra400-A7R4-D65", "kodak_portra_endura", 0.8, 0},
      {"Portra400-A7R4-D65", "kodak_portra_endura", 3.5, 3000},
      {"Portra400-A7R4-D65", "sp3000_nega_soft", 3.0, 500},
      {"Ektar100-A7R4-TriLED", "kodak_portra_endura", 3.0, 3000},
      {"Ektar100-A7R4-TriLED", "sp3000_nega_standard", 3.0, 3000},
      {"Ektar100-A7R4-TriLED", "sp3000_nega_standard", 3.5, 6000},
  };

  std::printf("%-22s %-22s %4s | %8s %6s %6s | %8s %6s %6s | %8s %8s\n", "Bundle", "Material", "A", "4096_u16",
              "4096dL", "4096ab", "65k_u16", "65k_dL", "65k_ab", "dW_exact", "dB_exact");

  std::string loaded_dir;
  ProfileBundle bundle;
  for (const Case& tc : cases) {
    if (loaded_dir != tc.bundle_dir) {
      if (!load_bundle_arg(std::string(NEGICC_TEST_PROFILES) + "/" + tc.bundle_dir, bundle)) {
        std::printf("FAIL: could not load bundle %s\n", tc.bundle_dir);
        return 1;
      }
      loaded_dir = tc.bundle_dir;
    }
    PrintChoice choice;
    choice.material = tc.material;
    PrintProfile print;
    std::string err;
    if (!print_profile(bundle, choice, print, err)) {
      std::printf("FAIL: print_profile(%s, %s): %s\n", tc.bundle_dir, tc.material, err.c_str());
      return 1;
    }
    // 1. Structural decoupling check: prof uses 65536 float entries; embedded icc stays 4096-entry mft2.
    for (int c = 0; c < 3; ++c) {
      check(print.prof.data.in_trc_size[c] == negicc::kPrintTrcPoints &&
                (int)print.prof.in_trc[c].size() == negicc::kPrintTrcPoints,
            std::string(tc.material) + ": PrintProfile::prof has 65536 input TRC entries");
    }
    // Embedded ICC brightest node hits exact PCS white (X = 31595, Y = 32768).
    {
      cmsHPROFILE h = cmsOpenProfileFromMem(print.icc.data(), (cmsUInt32Number)print.icc.size());
      ParsedFilmProfile parsed{};
      check(h && parse_film_profile_pipeline(h, parsed), "embedded print ICC parses cleanly");
      if (h) cmsCloseProfile(h);
      size_t best = 0;
      for (size_t i = 1; i < parsed.clut.size() / 3; ++i)
        if (parsed.clut[3 * i + 1] > parsed.clut[3 * best + 1]) best = i;
      const long x16 = std::lround(parsed.clut[3 * best + 0] * 65535.0f);
      const long y16 = std::lround(parsed.clut[3 * best + 1] * 65535.0f);
      const long z16 = std::lround(parsed.clut[3 * best + 2] * 65535.0f);
      check(x16 == 31595 && y16 == 32768 && std::labs(z16 - 27030) <= 1,
            std::string(tc.material) + ": embedded ICC brightest node is exact PCS white (31595, 32768, 27030)");
    }
    const PrintCurves icc_cv = print.continuum.curves_at(tc.a, nullptr, kPrintIccPoints);
    check(icc_cv[0].size() == (size_t)kPrintIccPoints, "curves_at default produces 4096 entries for ICC");
    check(set_print_icc_curves(print.icc, icc_cv), "set_print_icc_curves accepts 4096-entry ICC curves");

    const RampMetrics m4k = measure_neutral_highlight_ramp(bundle, print, tc.a, kPrintIccPoints);
    const RampMetrics m65k = measure_neutral_highlight_ramp(bundle, print, tc.a, negicc::kPrintTrcPoints);

    std::printf("%-22s %-22s %4.1f | %8d %6.2f %6.2f | %8d %6.4f %6.4f | %8d %8d\n", tc.bundle_dir, tc.material, tc.a,
                m4k.max_u16_err, m4k.max_dL, m4k.max_dab, m65k.max_u16_err, m65k.max_dL, m65k.max_dab,
                m65k.white_clipped - m65k.exact_white_clipped, m65k.black_clipped - m65k.exact_black_clipped);

    check(m4k.max_u16_err >= tc.expect_old_err_at_least,
          std::string(tc.bundle_dir) + " " + tc.material + ": 4096 baseline reproduces chord error");
    check(m65k.max_u16_err <= 1,
          std::string(tc.bundle_dir) + " " + tc.material + ": 65536 float TRC error <= 1 u16 code vs exact");
    check(m65k.max_dL < 0.01 && m65k.max_dab < 0.01,
          std::string(tc.bundle_dir) + " " + tc.material + ": 65536 float TRC eliminates L* and a*b* chord steps");
    check(m65k.white_clipped == m65k.exact_white_clipped && m65k.black_clipped == m65k.exact_black_clipped,
          std::string(tc.bundle_dir) + " " + tc.material + ": zero extra white or black clipping vs exact curve");
  }

  // 2. Thread-count determinism (1, 4, 16 threads) of cpu_render with 65536-entry print tables + trc_at timing.
  if (!load_bundle_arg(std::string(NEGICC_TEST_PROFILES) + "/Portra400-A7R4-TriLED", bundle)) return 1;
  PrintChoice choice;
  choice.material = "kodak_portra_endura";
  PrintProfile print;
  std::string err;
  if (!print_profile(bundle, choice, print, err)) return 1;

  const double gains[3] = {1.0, 1.05, 0.95};
  std::vector<float> trc[3];
  const double t0 = omp_get_wtime();
  constexpr int kReps = 20;
  for (int r = 0; r < kReps; ++r) print.continuum.trc_at(3.0, gains, trc);
  const double trc_ms = (omp_get_wtime() - t0) * 1000.0 / kReps;
  std::printf("trc_at (3 x %d float entries): %.2f ms/call (%.1f KB)\n", negicc::kPrintTrcPoints, trc_ms,
              3.0 * negicc::kPrintTrcPoints * sizeof(float) / 1024.0);

  print.continuum.set_curves_at(3.0, print.prof, gains);
  const int W = 256, H = 128;
  std::vector<uint16_t> img((size_t)W * H * 3);
  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      const int idx = (y * W + x) * 3;
      // Cover DN 0..255 dense highlights and full 16-bit range.
      img[idx + 0] = (uint16_t)((x < 128) ? x : (x - 128) * 511);
      img[idx + 1] = (uint16_t)((x < 128) ? x : (x - 128) * 511);
      img[idx + 2] = (uint16_t)((x < 128) ? (x / 2) : (x - 128) * 400);
    }
  }
  const float ident[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  std::vector<uint16_t> out1((size_t)W * H * 3), out4((size_t)W * H * 3), out16((size_t)W * H * 3);
  auto run_threads = [&](int nt, std::vector<uint16_t>& dst) {
    omp_set_num_threads(nt);
    RenderArgs args{};
    args.in = img.data();
    args.width = W;
    args.height = H;
    args.matrix = ident;
    args.cfg = make_pipeline_config(print.prof.data, kKnee, 1.0f, ::ENCODE_SRGB);
    args.out_type = 0;
    args.out = dst.data();
    cpu_render(args);
  };
  run_threads(1, out1);
  run_threads(4, out4);
  run_threads(16, out16);
  check(out1 == out4 && out1 == out16, "cpu_render with 65536-entry print TRC is byte-identical at 1, 4, 16 threads");

  // 3. PrintContinuum::apply_trc_at (both monotone fast branch and table fallback with fitted curves / negative tilt)
  //    and PrintTrcEvaluator / trc_entries_at_u_max match full 65536-entry trc_at bit for bit.
  {
    std::vector<Rgb> in_px(2048), out_direct(2048);
    for (int i = 0; i < 2048; ++i) {
      const float t = (float)i / 2047.0f;
      in_px[(size_t)i] = {t, std::min(1.0f, t * 0.5f + 0.0001f), std::max(0.0f, t * 1.02f - 0.01f)};
    }
    auto check_exact = [&](const PrintContinuum& pc, double a, const double g_arr[3], const char* label) {
      std::vector<float> ref_trc[3];
      pc.trc_at(a, g_arr, ref_trc);
      pc.apply_trc_at(a, g_arr, in_px.data(), out_direct.data(), (int)in_px.size());
      int diff_direct = 0;
      for (size_t i = 0; i < in_px.size(); ++i) {
        const Rgb ref = {apply_trc(in_px[i].r, ref_trc[0].data(), (int)ref_trc[0].size()),
                         apply_trc(in_px[i].g, ref_trc[1].data(), (int)ref_trc[1].size()),
                         apply_trc(in_px[i].b, ref_trc[2].data(), (int)ref_trc[2].size())};
        if (std::memcmp(&ref, &out_direct[i], sizeof(Rgb)) != 0) ++diff_direct;
      }
      check(diff_direct == 0, std::string(label) + ": apply_trc_at bit-identical to trc_at");

      negicc::PrintTrcEvaluator eval(pc, g_arr);
      eval.apply(a, in_px.data(), out_direct.data(), (int)in_px.size());
      int diff_eval = 0;
      for (size_t i = 0; i < in_px.size(); ++i) {
        const Rgb ref = {apply_trc(in_px[i].r, ref_trc[0].data(), (int)ref_trc[0].size()),
                         apply_trc(in_px[i].g, ref_trc[1].data(), (int)ref_trc[1].size()),
                         apply_trc(in_px[i].b, ref_trc[2].data(), (int)ref_trc[2].size())};
        if (std::memcmp(&ref, &out_direct[i], sizeof(Rgb)) != 0) ++diff_eval;
      }
      check(diff_eval == 0, std::string(label) + ": PrintTrcEvaluator bit-identical to trc_at");
    };
    check_exact(print.continuum, 3.0, gains, "monotone fast path");

    // Active fitted PrintSceneCurve (exercises PrintTrcEvaluator x_min_ and apply_trc_at table branch + scene_u_max_at).
    PrintContinuum pc_fitted = print.continuum;
    pc_fitted.scene.curves.a[0] = 0.08f;
    pc_fitted.scene.curves.a[1] = -0.10f;
    pc_fitted.scene.curves.ref[0] = 0.65f;
    pc_fitted.scene.curves.ref[1] = 0.55f;
    pc_fitted.scene.curves.u_med[0] = -2.0f;
    pc_fitted.scene.curves.u_med[1] = -2.2f;
    pc_fitted.scene.k[1] = 1.05f;
    pc_fitted.scene.k[2] = 0.95f;
    check_exact(pc_fitted, 0.85, gains, "fitted PrintSceneCurve");

    const int k_probe[3] = {12345, 23456, 34567};
    double u_max[3][2];
    pc_fitted.scene_u_max_at(k_probe, u_max);
    float e_fast[3][2], e_ref[3][2];
    pc_fitted.trc_entries_at_u_max(0.85, gains, k_probe, u_max, e_fast);
    pc_fitted.trc_entries_at(0.85, gains, k_probe, e_ref);
    check(std::memcmp(e_fast, e_ref, sizeof(e_fast)) == 0,
          "trc_entries_at_u_max matches trc_entries_at bit for bit with fitted curves");

    // Negative tilt (< -1) exercises the non-monotone fallback branch in both apply_trc_at and PrintTrcEvaluator.
    PrintContinuum pc_neg_tilt = print.continuum;
    for (auto& t : pc_neg_tilt.tilt) t = {-1.25, -1.15, -1.30};
    check_exact(pc_neg_tilt, 0.85, gains, "negative tilt (< -1) fallback");
  }

  // 4. intent_loss fast path (GainTrcEval) matches full table path (gain_curves) bit for bit at 1 and 4 threads.
  {
    const int n_px = 480;
    std::vector<uint16_t> grid((size_t)n_px * 3);
    std::vector<float> mu((size_t)n_px * 3), sigma((size_t)n_px * 3, 5.0f);
    for (int i = 0; i < n_px; ++i) {
      grid[(size_t)i * 3 + 0] = (uint16_t)(200 + i * 110);
      grid[(size_t)i * 3 + 1] = (uint16_t)(180 + i * 105);
      grid[(size_t)i * 3 + 2] = (uint16_t)(150 + i * 95);
      mu[(size_t)i * 3 + 0] = 50.0f;
      mu[(size_t)i * 3 + 1] = 0.0f;
      mu[(size_t)i * 3 + 2] = 0.0f;
    }
    const double test_a = 0.85;
    const GainCurves gc = [&](float g, float b, std::vector<float> out_trc[3]) {
      const double gv[3] = {1.0, g, b};
      print.continuum.trc_at(test_a, gv, out_trc);
    };
    const negicc::GainTrcEval ge = [&](float g, float b, const Rgb* in_p, Rgb* out_p, int n) {
      const double gv[3] = {1.0, g, b};
      print.continuum.apply_trc_at(test_a, gv, in_p, out_p, n);
    };
    std::vector<IntentGains> cands;
    for (float g : {0.85f, 1.0f, 1.15f})
      for (float b : {0.85f, 1.0f, 1.15f}) cands.push_back({1.0f, g, b});
    SolverConfig cfg_tbl{}, cfg_fast{};
    cfg_tbl.prof = cfg_fast.prof = &print.prof.data;
    cfg_tbl.knee = cfg_fast.knee = kKnee;
    cfg_tbl.shoulder = cfg_fast.shoulder = 1.0f;
    cfg_tbl.gain_curves = &gc;
    cfg_fast.gain_curves = &gc;
    cfg_fast.gain_trc_eval = &ge;
    std::vector<IntentLoss> loss_tbl(cands.size()), loss_fast1(cands.size()), loss_fast4(cands.size());
    omp_set_num_threads(1);
    intent_loss(cfg_tbl, ident, grid.data(), n_px, cands.data(), (int)cands.size(), mu.data(), sigma.data(),
                loss_tbl.data());
    intent_loss(cfg_fast, ident, grid.data(), n_px, cands.data(), (int)cands.size(), mu.data(), sigma.data(),
                loss_fast1.data());
    omp_set_num_threads(4);
    intent_loss(cfg_fast, ident, grid.data(), n_px, cands.data(), (int)cands.size(), mu.data(), sigma.data(),
                loss_fast4.data());
    check(std::memcmp(loss_tbl.data(), loss_fast1.data(), cands.size() * sizeof(IntentLoss)) == 0 &&
              std::memcmp(loss_tbl.data(), loss_fast4.data(), cands.size() * sizeof(IntentLoss)) == 0,
          "intent_loss fast path matches full table path bit for bit at 1 and 4 threads");
  }

  // 5. solve_print_knobs (with and without fitted curves) agrees numerically with full set_curves_at.
  auto check_knobs = [&](const PrintProfile& pp, const char* label) {
    PrintKnobResult pk;
    const double a0 = pp.continuum.a_mid[pp.continuum.a_mid.size() / 2];
    check(solve_print_knobs(pp, a0, 1.05f, 0.95f, 0.35f, 1.5f, -2.0f, pk),
          std::string(label) + ": solve_print_knobs succeeds");
    // Independently verify solved (a, g, b) through full set_curves_at on the reference grey.
    ParsedFilmProfile prof0 = pp.prof, prof1 = pp.prof;
    const double g_init[3] = {1.0, (double)1.05f, (double)0.95f};
    const double g_sol[3] = {1.0, pk.g, pk.b};
    pp.continuum.set_curves_at(a0, prof0, g_init);
    pp.continuum.set_curves_at(pk.a, prof1, g_sol);
    float log_t0[3];
    check(GreyPoint(prof0.data, true).reference_grey(log_t0), std::string(label) + ": reference grey found");
    const float one[3] = {1.0f, 1.0f, 1.0f};
    float full_lab[3];
    GreyPoint(prof1.data).grey(log_t0, one, one, full_lab);
    const float dl = std::fabs(full_lab[0] - pk.grey_lab[0]);
    const float da = std::fabs(full_lab[1] - pk.grey_lab[1]);
    const float db = std::fabs(full_lab[2] - pk.grey_lab[2]);
    check(dl < 1e-4f && da < 1e-4f && db < 1e-4f,
          std::string(label) + ": solve_print_knobs agrees with full set_curves_at");
  };
  check_knobs(print, "plain print");
  {
    PrintProfile pf = print;
    pf.continuum.scene.curves.a[0] = 0.08f;
    pf.continuum.scene.curves.a[1] = -0.10f;
    pf.continuum.scene.curves.ref[0] = 0.65f;
    pf.continuum.scene.curves.ref[1] = 0.55f;
    pf.continuum.scene.curves.u_med[0] = -2.0f;
    pf.continuum.scene.curves.u_med[1] = -2.2f;
    pf.continuum.scene.k[1] = 1.05f;
    pf.continuum.scene.k[2] = 0.95f;
    check_knobs(pf, "fitted PrintSceneCurve");
  }

  // 6. curve_shape_ok O(1) k == 0 fast path matches brute-force table walk across 4096 and 65536.
  {
    auto brute_ok = [](float a, float u_med, float ref, int table_n, float max_dev, float u_hold) {
      if (a == 0.0f) return true;
      if (!(u_hold <= 0.0f)) return false;
      if (!(std::isfinite(a) && std::isfinite(u_med) && std::isfinite(ref) && ref > 0.0f)) return false;
      if (table_n < 2) return true;
      float prev = 0.0f;
      for (int i = table_n - 1; i >= 1; --i) {
        const float v = static_cast<float>(i) / static_cast<float>(table_n - 1);
        if (!(v < ref)) continue;
        const float u = std::log2(v / ref);
        const float f = negicc::curve_stops(u, u_med, a, 0.0f, u_hold);
        if (!(f < prev) || std::fabs(f - u) > max_dev) return false;
        prev = f;
      }
      return !(ref > 1e-12f) || negicc::curve_stops(std::log2(1e-12f / ref), u_med, a, 0.0f, u_hold) < prev;
    };
    int mismatches = 0;
    for (int tn : {kPrintIccPoints, negicc::kPrintTrcPoints})
      for (float a : {-1.1f, -1.0f, -0.98f, -0.5f, -0.2f, -0.05f, 0.0f, 0.05f, 0.15f, 0.4f, 0.8f})
        for (float ref : {0.0001f, 0.25f, 0.65f, 0.95f, 1e6f})
          for (float u_hold : {-INFINITY, -6.0f, -2.5f, -0.5f, -1e-6f, 0.0f, 0.1f})
            for (float max_dev : {0.5f, 1.5f, 3.0f}) {
              const bool fast = negicc::curve_shape_ok(a, 0.0f, -2.0f, ref, tn, max_dev, u_hold);
              const bool ref_b = brute_ok(a, -2.0f, ref, tn, max_dev, u_hold);
              if (fast != ref_b) ++mismatches;
            }
    check(mismatches == 0, "curve_shape_ok O(1) k == 0 path matches brute-force table walk");
  }

  std::printf(g_fail ? "print_trc_resolution_test: FAIL\n" : "print_trc_resolution_test: all assertions passed.\n");
  return g_fail;
}
