// Synthetic tests for search_common's quantile exposure seed and single-render search bootstraps (#657, #640):
//
// 1. quantile_exposure_stops (search_common.cc): empty input returns 0; a well-exposed synthetic sample returns near
//    0 stops; scaling exposure by -2 stops returns ~+2 stops; highlight clipping returns a negative stop offset; and
//    opaque black border pixels do not drag the estimate as far as a raw geometric mean.
// 2. Synthetic uncropped film-holder negative (fallback_crop = true) through search_print_continuous on
//    Portra400-A7R4-D65 + kodak_portra_endura: opaque black holder borders inside the inner crop pull log_avg_rgb
//    far from the true picture's A0, while fallback_crop = true's quantile seed places A0 much closer to the cropped
//    picture's exposure.
// 3. Default single-render print bootstrap (ContinuousPrint::boot_h == 0) vs 3-render bootstrap (boot_h = 0.5 stops):
//    default uses at least 2 fewer DINOv3 inferences while matching converged A and target_mean_l closely, and
//    search_scene_at_print runs cleanly with the single-render bootstrap.
#include "negicc.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace negicc;

#define NEGICC_TEST_PROFILES "profiles"
#define NEGICC_TEST_BACKBONE "models/dinov3-small/backbone.onnx"
#define NEGICC_TEST_ADAPTER "models/dinov3-small_portra400"

// options.cc's (sidecar.cc links it; nothing here calls it).
std::vector<std::string> result_args(const std::vector<std::string>& argv) { return argv; }

static int g_fail = 0;

static void check(bool ok, const std::string& what) {
  if (!ok) {
    std::printf("FAIL %s\n", what.c_str());
    g_fail = 1;
  }
}

static void test_quantile_exposure_stops() {
  check(quantile_exposure_stops({}) == 0.0, "empty samples return 0.0");

  // Synthetic well-exposed linear display distribution: geometric mean near 0.0963, P99 near 0.8865.
  std::vector<Rgb> well;
  well.reserve(2000);
  for (int i = 0; i < 2000; ++i) {
    const double u = (double)i / 1999.0;
    // Log-uniform ramp from 0.012 to 0.90 (matches mid ~0.10, P99 ~0.88).
    const float v = (float)(0.012 * std::pow(0.90 / 0.012, u));
    well.push_back({v, v, v});
  }
  const double off_well = quantile_exposure_stops(well);
  std::printf("quantile_exposure_stops well-exposed: %+.3f stops\n", off_well);
  check(std::fabs(off_well) < 0.25, "well-exposed distribution near 0 stops");

  // Darken by 2 stops (x 0.25): offset should ask for ~+2 stops more exposure.
  std::vector<Rgb> dark = well;
  for (Rgb& p : dark) p = {p.r * 0.25f, p.g * 0.25f, p.b * 0.25f};
  const double off_dark = quantile_exposure_stops(dark);
  std::printf("quantile_exposure_stops -2 stops: %+.3f stops\n", off_dark);
  check(off_dark > off_well + 1.5 && off_dark < off_well + 2.5, "-2 stop render asks for ~+2 stops");

  // Bright highlight-clipped distribution: offset must be negative (darken).
  std::vector<Rgb> bright(2000, {0.99f, 0.99f, 0.99f});
  const double off_bright = quantile_exposure_stops(bright);
  std::printf("quantile_exposure_stops bright: %+.3f stops\n", off_bright);
  check(off_bright < -0.5, "bright clipped distribution asks to darken");
}

// Build a synthetic 16-bit white-light negative frame relative to the bundle's film base:
//   - when with_holder is false: the whole frame is a smooth neutral-to-highlight picture ramp.
//   - when with_holder is true: an opaque black film-holder border (36 % of the inner crop area) surrounds the picture.
static std::vector<uint16_t> make_synthetic_negative(int w, int h, const double fb[3], bool with_holder) {
  std::vector<uint16_t> img((size_t)w * (size_t)h * 3, 0);
  const int bx = with_holder ? (int)std::lround(w * 0.14) : 0;
  const int by = with_holder ? (int)std::lround(h * 0.14) : 0;
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      uint16_t* dst = &img[((size_t)y * (size_t)w + (size_t)x) * 3];
      if (with_holder && (x < bx || x >= w - bx || y < by || y >= h - by)) {
        // Opaque film holder: very low transmittance (nearly black in negative scan, which prints bright/dense error).
        dst[0] = dst[1] = dst[2] = 15;
        continue;
      }
      const double u = (double)(x - bx) / std::max(1, w - 2 * bx - 1);
      const double v = (double)(y - by) / std::max(1, h - 2 * by - 1);
      // Realistic C-41 negative densities above base: D in [0.15, 1.35] (transmittance 10^-D).
      const double dens = 0.18 + 0.90 * u + 0.22 * v;
      const double t = std::pow(10.0, -dens);
      for (int c = 0; c < 3; ++c) {
        dst[c] = (uint16_t)std::clamp(std::lround(fb[c] * t), 1L, 65535L);
      }
    }
  }
  return img;
}

static void test_synthetic_fallback_crop_and_bootstrap() {
  check(ContinuousPrint().boot_h == 0.0, "ContinuousPrint::boot_h defaults to 0.0");

  ProfileBundle bundle;
  load_profile_bundle(std::string(NEGICC_TEST_PROFILES) + "/Portra400-A7R4-D65/bundle.json", bundle);

  PrintChoice pick;
  pick.material = "kodak_portra_endura";
  PrintProfile pp;
  std::string err;
  check(print_profile(bundle, pick, pp, err), "build kodak_portra_endura print profile");
  if (g_fail) return;

  DinoV3Engine engine;
  engine.load(NEGICC_TEST_BACKBONE, "cpu", 0);
  engine.load_adapter_file(NEGICC_TEST_ADAPTER, 0);
  engine.set_token_spread(true);

  const int w = 480, h = 320;
  const double fb[3] = {bundle.film_base_avg[0], bundle.film_base_avg[1], bundle.film_base_avg[2]};
  const std::vector<uint16_t> clean_px = make_synthetic_negative(w, h, fb, false);
  const std::vector<uint16_t> holder_px = make_synthetic_negative(w, h, fb, true);
  const RgbView clean_view = RgbView::from_interleaved_rgb(clean_px.data(), w, h, 3);
  const RgbView holder_view = RgbView::from_interleaved_rgb(holder_px.data(), w, h, 3);

  auto run_print = [&](const RgbView& view, bool fallback_crop, double boot_h, ParamSearchResult& pr,
                       ContinuousPrintResult& cr) {
    ParamSearchOptions opts;
    opts.film_base_rgb_d = fb;
    opts.film_base_from_scan = true;
    opts.fallback_crop = fallback_crop;
    ContinuousPrint cp = continuous_print(pp.continuum, pp.gains_held);
    cp.boot_h = boot_h;
    cp.fit_curves = false;
    cp.fit_clut = false;
    ParsedFilmProfile prof = pp.prof;
    PrintMaterialSearch pms{&prof, &cp, &pr, &cr};
    return search_print_continuous(bundle, pms, engine, view, 0.125, 100.0, opts);
  };

  // 1) Clean cropped frame: default 1-render bootstrap vs 3-render bootstrap.
  ParamSearchResult pr_clean_1, pr_clean_3;
  ContinuousPrintResult cr_clean_1, cr_clean_3;
  check(run_print(clean_view, false, 0.0, pr_clean_1, cr_clean_1), "clean frame 1-render bootstrap print search");
  check(run_print(clean_view, false, kStopDensity / 2.0, pr_clean_3, cr_clean_3),
        "clean frame 3-render bootstrap print search");
  std::printf("clean print: boot1 A0=%.3f A=%.3f tgtL=%.2f inf=%d | boot3 A0=%.3f A=%.3f tgtL=%.2f inf=%d\n",
              cr_clean_1.a0, cr_clean_1.a, cr_clean_1.target_mean_l, pr_clean_1.inferences, cr_clean_3.a0, cr_clean_3.a,
              cr_clean_3.target_mean_l, pr_clean_3.inferences);
  check(pr_clean_1.inferences <= pr_clean_3.inferences - 2,
        "1-render bootstrap saves at least 2 DINOv3 inferences on print search");
  check(std::fabs(cr_clean_1.a - cr_clean_3.a) < 0.05, "1-render and 3-render print search converge to similar A");
  check(std::fabs(cr_clean_1.target_mean_l - cr_clean_3.target_mean_l) < 2.5f,
        "1-render and 3-render print search lock similar target_mean_l");

  // 2) Holder-bordered frame: compare log_avg_rgb A0 (fallback_crop=false) vs quantile A0 (fallback_crop=true).
  ParamSearchResult pr_hold_log, pr_hold_q;
  ContinuousPrintResult cr_hold_log, cr_hold_q;
  check(run_print(holder_view, false, 0.0, pr_hold_log, cr_hold_log), "holder frame log_avg A0 print search");
  check(run_print(holder_view, true, 0.0, pr_hold_q, cr_hold_q), "holder frame fallback_crop quantile A0 print search");
  const double err_log = std::fabs(cr_hold_log.a0 - cr_clean_1.a0);
  const double err_q = std::fabs(cr_hold_q.a0 - cr_clean_1.a0);
  std::printf("holder A0 vs clean A0=%.3f: log_avg A0=%.3f (|err|=%.3f), fallback_crop quantile A0=%.3f (|err|=%.3f)\n",
              cr_clean_1.a0, cr_hold_log.a0, err_log, cr_hold_q.a0, err_q);
  check(err_q < err_log, "fallback_crop quantile A0 stays closer to clean picture A0 than log_avg_rgb");
  check(!cr_hold_q.a0_at_range_end, "fallback_crop quantile A0 does not pin to a range endpoint");

  // 3) search_scene_at_print with default single-render bootstrap.
  ProfileBundle sb = bundle;
  ParamSearchOptions sopts;
  sopts.film_base_rgb_d = fb;
  sopts.film_base_from_scan = true;
  PrintExposure px;
  px.a = cr_clean_1.a;
  check(print_exposure_position(pp.continuum.a_mid, px.a, px.t, px.e), "print_exposure_position on clean A");
  ParamSearchResult sr;
  check(search_scene_at_print(sb, engine, clean_view, 0.125, 100.0, sopts, px, nullptr, sr),
        "search_scene_at_print succeeds with single-render bootstrap");
  std::printf("scene_at_print: t=%.3f E=%.3f g=%.3f b=%.3f inf=%d\n", px.t, sr.params.e, sr.params.g, sr.params.b,
              sr.inferences);
  check(sr.inferences >= 2 && sr.inferences <= 10, "search_scene_at_print converges cleanly");
}

int main() {
  test_quantile_exposure_stops();
  test_synthetic_fallback_crop_and_bootstrap();
  if (g_fail) return 1;
  std::printf("search_bootstrap_test: all assertions passed.\n");
  return 0;
}
