// Synthetic tests for the searches' bootstraps, the print loop's stop and the fallback crop's exposure seed (#657,
// #640):
//
// 1. quantile_exposure_stops (search_common.cc): no samples give 0; a well-exposed set gives about 0 stops; the same
//    set two stops darker asks for about 2 stops more; a set at the paper's white asks to darken; and black borders
//    (a third of the samples at 0) move it by less than 1.5 stops, where they move the plain geometric mean by more
//    than 4 (the seed's floor, 8 stops below its 99th percentile).
// 2. The print's bootstrap (search_print_continuous on Portra400-A7R4-D65 and kodak_portra_endura, a synthetic
//    480 x 320 negative): ContinuousPrint::boot_h is 0 by default, one render. Every search makes one inference per
//    bootstrap render and one per step, so with one step allowed the default makes 2 and a half-stop spread 4. Run to
//    their ends, the two bootstraps reach nearly the same A and lightness target.
// 3. The loop's stop on parameters that hold still (#640): the search is converged and the move it records, which it
//    did not take, is within TOL_PARAM.
// 4. The fallback crop's seed (ParamSearchOptions::fallback_crop). On the picture alone it meters A0 within 0.15 of
//    the log-average's. With the picture inside an opaque holder border (36 % of the inner crop), the log-average
//    meters A0 more than 0.5 above the picture's own; the seed, which leaves the holder's samples out, meters it
//    within 0.1 of the seed on the picture alone and not at an end of the range, and the search from it ends within
//    0.4 of the picture's own A. It leaves samples at the film base's level out too, on a base that is not said to
//    be a rebate: inside a border of clear film, and of holder outside clear film, A0 is within 0.1 of the picture's
//    own, and with half of the picture unexposed film within 0.15. On a 2800 x 2000 frame, where the seed reads
//    every 9th pixel in place of every 8th, A0 is within 0.05 of the small frame's.
// 5. The scene held at a print's exposure takes the print's spread (search_scene_at_print_search hands
//    ContinuousPrint::boot_h on in PrintExposure::boot_h): with one step allowed in each search, the print's and the
//    scene's together make 4 inferences at the default and 8 at half a stop, and the balance searched again at that
//    exposure (search_scene_balance_at) 2 and 4. search_scene_at_print run to its end makes one inference for its
//    bootstrap and one per step.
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

  // Black borders: 36 % of the samples at 0 (clear film and bare light print black). The plain geometric mean, with 0
  // counted as one 16-bit code, moves by over 4 stops; the seed's floor holds it under 1.5.
  std::vector<Rgb> bordered = well;
  bordered.insert(bordered.end(), 1125, Rgb{0.0f, 0.0f, 0.0f});
  const double off_border = quantile_exposure_stops(bordered);
  auto log2_mean = [](const std::vector<Rgb>& v) {
    double s = 0.0;
    for (const Rgb& p : v) s += std::log2(std::max((double)p.g, 1.0 / 65535.0));
    return s / (double)v.size();
  };
  const double plain_shift = log2_mean(well) - log2_mean(bordered);
  std::printf("quantile_exposure_stops black borders: %+.3f stops (the plain geometric mean moves %.3f)\n", off_border,
              plain_shift);
  check(off_border > off_well && off_border - off_well < 1.5, "black borders move the seed by less than 1.5 stops");
  check(plain_shift > 4.0, "black borders move the plain geometric mean by more than 4 stops");
}

// What a synthetic negative holds beside its picture.
enum class Negative {
  kPicture,           // the picture alone
  kHolder,            // an opaque film holder around it
  kRebate,            // clear film at the base's level around it
  kHolderAndRebate,   // the holder in the border's outer half, clear film in its inner half
  kLowKey,            // no border; the left half of the picture is unexposed film
};

// A synthetic 16-bit white-light negative relative to the film base fb: a smooth picture ramp, density 0.18 to 1.30
// above the base, alone or inside a border 14 % of the frame wide on each side (36 % of the inner crop). The holder
// is nearly opaque (15 of 65535), so it prints at the paper's white; clear film reads the base, so it prints black,
// as does the unexposed half of the low-key frame (density 0 to 0.05).
static std::vector<uint16_t> make_synthetic_negative(int w, int h, const double fb[3], Negative kind) {
  std::vector<uint16_t> img((size_t)w * (size_t)h * 3, 0);
  const bool bordered = kind == Negative::kHolder || kind == Negative::kRebate || kind == Negative::kHolderAndRebate;
  const int bx = bordered ? (int)std::lround(w * 0.14) : 0;
  const int by = bordered ? (int)std::lround(h * 0.14) : 0;
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      uint16_t* dst = &img[((size_t)y * (size_t)w + (size_t)x) * 3];
      if (bordered && (x < bx || x >= w - bx || y < by || y >= h - by)) {
        const bool outer = x < bx / 2 || x >= w - bx / 2 || y < by / 2 || y >= h - by / 2;
        const bool holder = kind == Negative::kHolder || (kind == Negative::kHolderAndRebate && outer);
        for (int c = 0; c < 3; ++c) dst[c] = holder ? 15 : (uint16_t)std::clamp(std::lround(fb[c]), 1L, 65535L);
        continue;
      }
      const double u = (double)(x - bx) / std::max(1, w - 2 * bx - 1);
      const double v = (double)(y - by) / std::max(1, h - 2 * by - 1);
      // Realistic C-41 negative densities above base (transmittance 10^-D).
      double dens = 0.18 + 0.90 * u + 0.22 * v;
      if (kind == Negative::kLowKey) dens = u < 0.5 ? 0.05 * v : 0.18 + 0.90 * (2.0 * u - 1.0) + 0.22 * v;
      const double t = std::pow(10.0, -dens);
      for (int c = 0; c < 3; ++c) {
        dst[c] = (uint16_t)std::clamp(std::lround(fb[c] * t), 1L, 65535L);
      }
    }
  }
  return img;
}

// One print's search and what it found.
struct PrintRun {
  bool ok = false;
  int renders = 1;   // of its bootstrap
  ParamSearchResult pr;
  ContinuousPrintResult cr;
};

static void test_synthetic_fallback_crop_and_bootstrap() {
  check(ContinuousPrint().boot_h == 0.0, "ContinuousPrint::boot_h defaults to 0.0");
  check(PrintExposure().boot_h == 0.0, "PrintExposure::boot_h defaults to 0.0");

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
  const std::vector<uint16_t> clean_px = make_synthetic_negative(w, h, fb, Negative::kPicture);
  const std::vector<uint16_t> holder_px = make_synthetic_negative(w, h, fb, Negative::kHolder);
  const RgbView clean_view = RgbView::from_interleaved_rgb(clean_px.data(), w, h, 3);
  const RgbView holder_view = RgbView::from_interleaved_rgb(holder_px.data(), w, h, 3);

  // max_steps: the most steps of the print's loop, or 0 for the default.
  auto run_print = [&](const char* name, const RgbView& view, bool fallback_crop, double boot_h, int max_steps) {
    PrintRun r;
    r.renders = boot_h > 0.0 ? 3 : 1;
    ParamSearchOptions opts;
    opts.film_base_rgb_d = fb;
    opts.film_base_from_scan = true;
    opts.fallback_crop = fallback_crop;
    if (max_steps > 0) opts.print_max_steps = max_steps;
    ContinuousPrint cp = continuous_print(pp.continuum, pp.gains_held);
    cp.boot_h = boot_h;
    cp.fit_curves = false;
    cp.fit_clut = false;
    ParsedFilmProfile prof = pp.prof;
    PrintMaterialSearch pms{&prof, &cp, &r.pr, &r.cr};
    r.ok = search_print_continuous(bundle, pms, engine, view, 0.125, 100.0, opts);
    check(r.ok, std::string(name) + ": the print's search runs");
    std::printf("%s: A0=%.4f%s A=%.4f g=%.3f b=%.3f tgtL=%.2f steps=%d stopped_by=%s inf=%d\n", name, r.cr.a0,
                r.cr.a0_at_range_end ? " (at an end)" : "", r.cr.a, r.pr.params.g, r.pr.params.b, r.cr.target_mean_l,
                r.cr.steps, r.cr.stopped_by, r.pr.inferences);
    // One inference per bootstrap render and one per step.
    check(r.pr.inferences == r.renders + r.cr.steps, std::string(name) + ": one inference per render and per step");
    // Stopped by parameters that hold still: converged, on a move within TOL_PARAM (the loop's own sum, in float).
    if (std::string(r.cr.stopped_by) == "parameters") {
      const float move = r.cr.last_move[0] + r.cr.last_move[1] + r.cr.last_move[2];
      check(r.cr.converged && move <= TOL_PARAM, std::string(name) + ": stopped on a move within TOL_PARAM");
    }
    return r;
  };

  // 1) The picture alone: the default one-render bootstrap and the three-render one.
  const PrintRun clean_1 = run_print("clean, 1 render", clean_view, false, 0.0, 0);
  const PrintRun clean_3 = run_print("clean, 3 renders", clean_view, false, kStopDensity / 2.0, 0);
  check(std::fabs(clean_1.cr.a - clean_3.cr.a) < 0.05, "1-render and 3-render print search converge to similar A");
  check(std::fabs(clean_1.cr.target_mean_l - clean_3.cr.target_mean_l) < 2.5f,
        "1-render and 3-render print search lock similar target_mean_l");
  // With one step allowed the counts are the bootstrap's renders and that step: 2 and 4.
  const PrintRun step_1 = run_print("clean, 1 render, 1 step", clean_view, false, 0.0, 1);
  const PrintRun step_3 = run_print("clean, 3 renders, 1 step", clean_view, false, kStopDensity / 2.0, 1);
  check(step_1.pr.inferences == 2, "the one-render bootstrap and one step make 2 inferences");
  check(step_3.pr.inferences == 4, "the three-render bootstrap and one step make 4 inferences");
  check(step_1.cr.a0 == clean_1.cr.a0 && step_3.cr.a0 == clean_1.cr.a0, "A0 does not depend on the bootstrap");

  // 2) The fallback crop's seed: on the picture alone, and with the holder's border around it.
  const PrintRun clean_fb = run_print("clean, fallback crop", clean_view, true, 0.0, 0);
  const PrintRun hold_log = run_print("holder, log-average, 1 step", holder_view, false, 0.0, 1);
  const PrintRun hold_fb = run_print("holder, fallback crop", holder_view, true, 0.0, 0);
  check(std::fabs(clean_fb.cr.a0 - clean_1.cr.a0) < 0.15,
        "on the picture alone the seed meters A0 within 0.15 of the log-average's");
  check(hold_log.cr.a0 - clean_1.cr.a0 > 0.5,
        "the holder pulls the log-average's A0 more than 0.5 above the picture's");
  check(std::fabs(hold_fb.cr.a0 - clean_fb.cr.a0) < 0.1,
        "with the holder's samples left out the seed meters A0 within 0.1 of the picture's own");
  check(!hold_fb.cr.a0_at_range_end, "fallback_crop quantile A0 does not pin to a range endpoint");
  check(std::fabs(hold_fb.cr.a - clean_fb.cr.a) < 0.4,
        "the search from the seed ends within 0.4 of the picture's own A");
  // Film at the base's level is left out as the holder is, with ParamSearchOptions::film_base_is_rebate not set:
  // clear film around the picture, the holder outside clear film, and half of the picture unexposed. One step each:
  // A0 is metered before the loop.
  const struct {
    Negative kind;
    const char* name;
    double tol;
  } base_level[] = {{Negative::kRebate, "rebate", 0.1},
                    {Negative::kHolderAndRebate, "holder and rebate", 0.1},
                    {Negative::kLowKey, "low key", 0.15}};
  for (const auto& f : base_level) {
    const std::vector<uint16_t> px = make_synthetic_negative(w, h, fb, f.kind);
    const RgbView view = RgbView::from_interleaved_rgb(px.data(), w, h, 3);
    const std::string name = std::string(f.name) + ", fallback crop, 1 step";
    const PrintRun run = run_print(name.c_str(), view, true, 0.0, 1);
    check(std::fabs(run.cr.a0 - clean_fb.cr.a0) < f.tol,
          name + ": with the film at the base's level left out the seed meters the picture's own A0");
    check(!run.cr.a0_at_range_end, name + ": the seed's A0 is not at an end of the range");
  }
  // A frame whose inner crop holds more than the seed's samples at every 8th pixel: a longer stride, the same A0.
  {
    const int bw = 2800, bh = 2000;
    const std::vector<uint16_t> big_px = make_synthetic_negative(bw, bh, fb, Negative::kHolder);
    const RgbView big_view = RgbView::from_interleaved_rgb(big_px.data(), bw, bh, 3);
    const PrintRun big_fb = run_print("holder, fallback crop, 2800 x 2000, 1 step", big_view, true, 0.0, 1);
    check(std::fabs(big_fb.cr.a0 - hold_fb.cr.a0) < 0.05, "the seed's A0 holds at a longer stride");
    check(!big_fb.cr.a0_at_range_end, "the seed's A0 at a longer stride is not at an end of the range");
  }

  // 3) The scene held at the print's exposure: the print's spread reaches the scene's bootstrap. One step in each
  //    search: the print's renders and step, then the scene's.
  ParamSearchOptions held_opts;   // the scene's options, of both searches below
  held_opts.film_base_rgb_d = fb;
  held_opts.film_base_from_scan = true;
  held_opts.max_steps = 1;
  auto scene_at_print = [&](ProfileBundle& b, double boot_h, ParamSearchResult& out) {
    ParamSearchOptions popts;
    popts.film_base_rgb_d = fb;
    popts.film_base_from_scan = true;
    popts.print_max_steps = 1;
    ContinuousPrint cp = continuous_print(pp.continuum, pp.gains_held);
    cp.boot_h = boot_h;
    ParsedFilmProfile prof = pp.prof;
    ParamSearchResult pres;
    ContinuousPrintResult cr;
    return search_scene_at_print_search(b, {&prof, &cp, &pres, &cr}, engine, clean_view, 0.125, 100.0, popts,
                                        held_opts, out);
  };
  ProfileBundle bundle_1 = bundle, bundle_3 = bundle;
  ParamSearchResult held_1, held_3;
  check(scene_at_print(bundle_1, 0.0, held_1), "the scene at the print's exposure, one render each");
  check(scene_at_print(bundle_3, kStopDensity / 2.0, held_3), "the scene at the print's exposure, three renders each");
  std::printf("scene at the print's search: inf=%d at the default, inf=%d at half a stop\n", held_1.inferences,
              held_3.inferences);
  check(held_1.print_exposure && held_1.print_exposure->boot_h == 0.0, "the scene's exposure records no spread");
  check(held_3.print_exposure && held_3.print_exposure->boot_h == kStopDensity / 2.0,
        "the scene's exposure records the print's spread");
  check(held_1.inferences == 4, "one render and one step in each search make 4 inferences");
  check(held_3.inferences == 8, "three renders and one step in each search make 8 inferences");
  // The balance searched again at the exposure held (search_scene_balance_at) keeps the spread of the search it
  // repeats: its bootstrap's renders and one step.
  ParamSearchResult again_1, again_3;
  check(search_scene_balance_at(bundle_1, engine, clean_view, 0.125, 100.0, held_opts, held_1, held_1.params.e,
                                again_1),
        "the balance searched again, one render");
  check(search_scene_balance_at(bundle_3, engine, clean_view, 0.125, 100.0, held_opts, held_3, held_3.params.e,
                                again_3),
        "the balance searched again, three renders");
  std::printf("balance searched again: inf=%d at the default, inf=%d at half a stop\n", again_1.inferences,
              again_3.inferences);
  check(again_1.inferences == 2, "the balance searched again makes one render and one step");
  check(again_3.inferences == 4, "the balance searched again keeps the spread: three renders and one step");

  // 4) search_scene_at_print run to its end with the single-render bootstrap.
  ProfileBundle sb = bundle;
  ParamSearchOptions sopts;
  sopts.film_base_rgb_d = fb;
  sopts.film_base_from_scan = true;
  PrintExposure px;
  px.a = clean_1.cr.a;
  check(print_exposure_position(pp.continuum.a_mid, px.a, px.t, px.e), "print_exposure_position on clean A");
  ParamSearchResult sr;
  check(search_scene_at_print(sb, engine, clean_view, 0.125, 100.0, sopts, px, nullptr, sr),
        "search_scene_at_print succeeds with single-render bootstrap");
  std::printf("scene_at_print: t=%.3f E=%.3f g=%.3f b=%.3f inf=%d\n", px.t, sr.params.e, sr.params.g, sr.params.b,
              sr.inferences);
  check(sr.tournament.size() == 1 && sr.inferences == 1 + sr.tournament[0].steps,
        "search_scene_at_print makes one inference for its bootstrap and one per step");
}

int main() {
  test_quantile_exposure_stops();
  test_synthetic_fallback_crop_and_bootstrap();
  if (g_fail) return 1;
  std::printf("search_bootstrap_test: all assertions passed.\n");
  return 0;
}
