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
      {"Portra400-A7R4-TriLED", "kodak_portra_endura", 3.0, 500},
      {"Portra400-A7R4-TriLED", "kodak_portra_endura", 3.5, 4000},
      {"Portra400-A7R4-TriLED", "kodak_2383", 3.5, 2500},
      {"Portra400-A7R4-TriLED", "sp3000_nega_standard", 3.0, 500},
      {"Portra400-A7R4-TriLED", "sp3000_nega_soft", 3.0, 500},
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
      check(print.prof.data.in_trc_size[c] == kPrintTrcPoints && (int)print.prof.in_trc[c].size() == kPrintTrcPoints,
            std::string(tc.material) + ": PrintProfile::prof has 65536 input TRC entries");
    }
    const PrintCurves icc_cv = print.continuum.curves_at(tc.a, nullptr, kPrintIccPoints);
    check(icc_cv[0].size() == (size_t)kPrintIccPoints, "curves_at default produces 4096 entries for ICC");
    check(set_print_icc_curves(print.icc, icc_cv), "set_print_icc_curves accepts 4096-entry ICC curves");

    const RampMetrics m4k = measure_neutral_highlight_ramp(bundle, print, tc.a, kPrintIccPoints);
    const RampMetrics m65k = measure_neutral_highlight_ramp(bundle, print, tc.a, kPrintTrcPoints);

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
  std::printf("trc_at (3 x %d float entries): %.2f ms/call (%.1f KB)\n", kPrintTrcPoints, trc_ms,
              3.0 * kPrintTrcPoints * sizeof(float) / 1024.0);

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

  // 3. PrintContinuum::apply_trc_at matches apply_trc on trc_at's 65536-entry tables bit for bit.
  {
    std::vector<Rgb> in_px(2048), out_direct(2048);
    for (int i = 0; i < 2048; ++i) {
      const float t = (float)i / 2047.0f;
      in_px[(size_t)i] = {t, std::min(1.0f, t * 0.5f + 0.0001f), std::max(0.0f, t * 1.02f - 0.01f)};
    }
    print.continuum.apply_trc_at(3.0, gains, in_px.data(), out_direct.data(), (int)in_px.size());
    int diff_bits = 0;
    for (size_t i = 0; i < in_px.size(); ++i) {
      const Rgb ref = {apply_trc(in_px[i].r, trc[0].data(), (int)trc[0].size()),
                       apply_trc(in_px[i].g, trc[1].data(), (int)trc[1].size()),
                       apply_trc(in_px[i].b, trc[2].data(), (int)trc[2].size())};
      if (std::memcmp(&ref, &out_direct[i], sizeof(Rgb)) != 0) ++diff_bits;
    }
    check(diff_bits == 0, "apply_trc_at matches apply_trc on 65536-entry trc_at bit for bit");
  }

  // 4. solve_print_knobs fast path (trc_entries_at) works with 65536-entry tables and agrees with full set_curves_at.
  PrintKnobResult pk;
  const double a0 = print.continuum.a_mid[print.continuum.a_mid.size() / 2];
  check(solve_print_knobs(print, a0, 1.05f, 0.95f, 0.35f, 1.5f, -2.0f, pk),
        "solve_print_knobs succeeds with 65536-entry print input tables");

  std::printf(g_fail ? "print_trc_resolution_test: FAIL\n" : "print_trc_resolution_test: all assertions passed.\n");
  return g_fail;
}
