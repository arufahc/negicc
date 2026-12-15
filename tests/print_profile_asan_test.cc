// negicc #514: a PrintProfile copied, moved, assigned and kept in a std::vector that reallocates, every source then gone,
// keeps a profile of its own (PrintProfile::Profile rebinds its data on a copy or a move). Built with AddressSanitizer
// over the library's sources, so a read of freed memory in a render or the print's search stops the test. Before the
// fix (negicc dee8d11) it stopped with a heap-use-after-free in apply_profile, reached through convert_pixel. The test
// also drives the library as a direct caller does (no neg_process objects): the print registry, the print's table, the
// knob solve on it, a setting change re-solved without a new search, and a render through the curves and the table.
// The bundle and the engine's files are negicc's (NEGICC_TEST_BUNDLE, NEGICC_TEST_BACKBONE, NEGICC_TEST_ADAPTER); the
// search runs on the CPU on a small synthetic frame and must run: without the engine the test fails. negicc #518: the
// same for a ParsedFilmProfile and a ProfileBundle copied and moved with no rebind_pointers call. negicc #542: the knob
// solve on a print whose profile was moved out.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>
#include "negicc.h"

using namespace negicc;

// The tree's files, from its root (where make test runs the test).
#define NEGICC_TEST_BUNDLE "profiles/Portra400-A7R4-TriLED"
#define NEGICC_TEST_BACKBONE "models/dinov3-small/backbone.onnx"
#define NEGICC_TEST_ADAPTER "models/dinov3-small_portra400"

static double ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

int main(int argc, char** argv) {
  const char* bundle_path = argc > 1 ? argv[1] : NEGICC_TEST_BUNDLE;
  ProfileBundle bundle;
  if (!load_bundle_arg(bundle_path, bundle)) { std::printf("FAIL bundle\n"); return 1; }
  int fails = 0;
  // The registry: every kind, its materials' keys.
  for (const PrintKind* k : print_kinds()) {
    std::printf("kind %s:", k->name);
    for (const PrintKey& key : k->keys) std::printf(" %s", key.name);
    std::printf("\n");
  }
  std::printf("print data files: %zu\n", print_data_files().size());
  auto search_fn = &search_print_continuous;   // linked from the library
  (void)search_fn;
  const char* values[] = {"kodak_portra_endura", "kodak_portra_endura,pre_flash=0.02",
                          "sp3000_nega_standard,saturation=2,vividness=-5", "sp3000_nega_soft,saturation=-9"};
  for (const char* v : values) {
    PrintChoice choice;
    std::string err;
    if (!split_print_value(v, choice, err)) { std::printf("FAIL split %s: %s\n", v, err.c_str()); ++fails; continue; }
    PrintProfile p;
    auto t0 = std::chrono::steady_clock::now();
    if (!print_profile(bundle, choice, p, err)) { std::printf("FAIL print %s: %s\n", v, err.c_str()); ++fails; continue; }
    const double t_table = ms_since(t0);
    const ContinuousPrint in = continuous_print(p.continuum, p.gains_held);
    const double a0 = p.continuum.a_mid[p.continuum.a_mid.size() / 2];
    PrintKnobResult k;
    t0 = std::chrono::steady_clock::now();
    const bool ok = solve_print_knobs(p, a0, 1.1f, 1.2f, 0.5f, 1.0f, -1.5f, k);
    const double t_solve = ms_since(t0);
    // The render at the knobs' A, g, b: the profile with its curves there, the matrix at E alone.
    ParsedFilmProfile prof = p.prof;
    prof.rebind_pointers();
    const double gains[3] = {1.0, k.g, k.b};
    p.continuum.set_curves_at(k.a, prof, gains);
    const negicc::PipelineConfig cfg = make_pipeline_config(prof.data, kKnee, 1.0f);
    const float id[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    const uint16_t px[3] = {30000, 20000, 15000};
    const negicc::Rgb out = negicc::convert_pixel(cfg, id, px);
    std::printf("%s: id %s value %s settings %s gains_held %d a [%.4f, %.4f] paper %.4f %.4f %.4f; in.a_mid %zu; "
                "knobs %s A %.6f g %.6f b %.6f lab %.3f %.3f %.3f%s; px %.5f %.5f %.5f; table %.1f ms solve %.2f ms\n",
                v, p.id.c_str(), p.value.c_str(), p.settings.c_str(), p.gains_held, p.continuum.a_lo(),
                p.continuum.a_hi(), p.paper_xyz[0], p.paper_xyz[1], p.paper_xyz[2], in.a_mid.size(), ok ? "ok" : "FAIL",
                k.a, k.g, k.b, k.grey_lab[0], k.grey_lab[1], k.grey_lab[2], k.limited ? " limited" : "", out.r, out.g,
                out.b, t_table, t_solve);
    if (!ok) ++fails;
  }
  // A setting changed after the search: the same base and knobs re-solved on the new table, no search.
  {
    PrintChoice c1, c2;
    std::string err;
    split_print_value("sp3000_nega_standard,saturation=2", c1, err);
    split_print_value("sp3000_nega_standard,saturation=3", c2, err);
    PrintProfile p1, p2;
    if (!print_profile(bundle, c1, p1, err) || !print_profile(bundle, c2, p2, err)) {
      std::printf("FAIL print: %s\n", err.c_str());
      return 1;
    }
    const double a0 = p1.continuum.a_mid[p1.continuum.a_mid.size() / 2];
    PrintKnobResult k1, k2;
    const bool ok = solve_print_knobs(p1, a0, 1.1f, 1.2f, 0.0f, 0.5f, 2.0f, k1) &&
                    solve_print_knobs(p2, a0, 1.1f, 1.2f, 0.0f, 0.5f, 2.0f, k2);
    std::printf("setting change: sat 2 A %.6f g %.6f b %.6f lab %.3f %.3f %.3f -> sat 3 A %.6f g %.6f b %.6f lab "
                "%.3f %.3f %.3f %s\n", k1.a, k1.g, k1.b, k1.grey_lab[0], k1.grey_lab[1], k1.grey_lab[2], k2.a, k2.g,
                k2.b, k2.grey_lab[0], k2.grey_lab[1], k2.grey_lab[2], ok ? "ok" : "FAIL");
    if (!ok) ++fails;
  }
  // PrintProfile copied, moved, assigned and kept in a std::vector that reallocates, every source then gone: each
  // copy's profile must still be its own (ASan reports a read of freed memory otherwise). Each is rendered (a pixel
  // through prof) and searched (search_print_continuous on prof, the engine on the CPU, a small synthetic frame).
  {
    DinoV3Engine engine;
    bool have_engine = true;
    try {
      engine.load(NEGICC_TEST_BACKBONE, "cpu", 0);
      engine.load_adapter_file(NEGICC_TEST_ADAPTER, 0);
    } catch (const std::exception& e) {
      std::printf("FAIL no engine (%s): the search cannot run\n", e.what());
      have_engine = false;
      ++fails;
    }
    const int w = 192, h = 128;
    std::vector<uint16_t> rgb((size_t)w * h * 3);
    for (int y = 0; y < h; ++y)
      for (int x = 0; x < w; ++x) {   // an orange-masked negative's colours, a ramp each way
        const double t = 0.15 + 0.7 * x / (w - 1) * (0.6 + 0.4 * y / (h - 1));
        uint16_t* p = &rgb[((size_t)y * w + x) * 3];
        p[0] = (uint16_t)(60000 * t); p[1] = (uint16_t)(38000 * t); p[2] = (uint16_t)(22000 * t);
      }
    const negicc::RgbView frame = negicc::RgbView::from_interleaved_rgb(rgb.data(), w, h);
    auto make = [&](const char* v) {
      PrintChoice c; std::string err; PrintProfile p;
      split_print_value(v, c, err);
      if (!print_profile(bundle, c, p, err)) { std::printf("FAIL print %s: %s\n", v, err.c_str()); ++fails; }
      return p;
    };
    std::vector<PrintProfile> kept;
    {
      PrintProfile a = make("kodak_portra_endura");
      PrintProfile b = a;                                  // copy
      kept.push_back(b);                                   // copy into the vector
      PrintProfile c = make("sp3000_nega_standard,saturation=2");
      PrintProfile d = std::move(c);                       // move
      kept.push_back(std::move(d));                        // move into the vector (it reallocates)
      PrintProfile e = make("sp3000_nega_soft");
      e = a;                                               // copy assignment over another print
      kept.push_back(e);
      PrintProfile f;
      f = make("kodak_2383,pre_flash=0.05");               // move assignment
      for (int i = 0; i < 4; ++i) kept.push_back(f);       // more reallocations
      kept.push_back(make("sp3000_nega_soft,saturation=-9"));
    }                                                      // every source is gone here
    kept.erase(kept.begin() + 1);                          // elements moved down
    kept.insert(kept.begin(), kept.back());                // and up
    for (size_t i = 0; i < kept.size(); ++i) {
      const PrintProfile& p = kept[i];
      ParsedFilmProfile at = p.prof;                       // as a caller renders: its own copy, rebound
      at.rebind_pointers();
      const double a0 = p.continuum.a_mid[p.continuum.a_mid.size() / 2];
      const double gains[3] = {1.0, 1.0, 1.0};
      p.continuum.set_curves_at(a0, at, gains);
      const float id[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
      const uint16_t px[3] = {30000, 20000, 15000};
      // Through the stored profile itself (its curves as stored), then through the caller's copy at A.
      const negicc::Rgb r0 = negicc::convert_pixel(make_pipeline_config(p.prof.data, kKnee, 1.0f), id, px);
      const negicc::Rgb r1 = negicc::convert_pixel(make_pipeline_config(at.data, kKnee, 1.0f), id, px);
      std::string sr = "not run";
      if (have_engine) {
        const ContinuousPrint in = continuous_print(p.continuum, p.gains_held);
        ParamSearchResult res;
        ContinuousPrintResult cr;
        ParamSearchOptions opts;
        const bool ok = search_print_continuous(bundle, {&p.prof, &in, &res, &cr}, engine, frame, 0.125, 100.0, opts);
        if (!ok) ++fails;
        char buf[96];
        std::snprintf(buf, sizeof buf, "%s A %.4f g %.3f b %.3f", ok ? "ok" : "failed", cr.a, res.params.g, res.params.b);
        sr = buf;
      }
      if (!std::isfinite(r0.r + r0.g + r0.b + r1.r + r1.g + r1.b)) ++fails;
      std::printf("kept %zu %s: px %.5f %.5f %.5f / %.5f %.5f %.5f; search %s\n", i, p.value.c_str(), r0.r, r0.g, r0.b,
                  r1.r, r1.g, r1.b, sr.c_str());
    }
  }
  // negicc #518: a ParsedFilmProfile, and a ProfileBundle holding them, copied, moved, copy-assigned and move-assigned
  // with no rebind_pointers call, every source then gone: each copy's data must point at its own tables. Each is
  // rendered (a pixel through data) and searched (search_print_continuous: the bundle copy and the print profile copy,
  // the engine on the CPU). Before the fix ASan stopped here with a heap-use-after-free in apply_profile.
  {
    DinoV3Engine engine;
    bool have_engine = true;
    try {
      engine.load(NEGICC_TEST_BACKBONE, "cpu", 0);
      engine.load_adapter_file(NEGICC_TEST_ADAPTER, 0);
    } catch (const std::exception& e) {
      std::printf("FAIL no engine (%s): the search cannot run\n", e.what());
      have_engine = false;
      ++fails;
    }
    const int w = 192, h = 128;
    std::vector<uint16_t> rgb((size_t)w * h * 3);
    for (int y = 0; y < h; ++y)
      for (int x = 0; x < w; ++x) {
        const double t = 0.15 + 0.7 * x / (w - 1) * (0.6 + 0.4 * y / (h - 1));
        uint16_t* q = &rgb[((size_t)y * w + x) * 3];
        q[0] = (uint16_t)(60000 * t); q[1] = (uint16_t)(38000 * t); q[2] = (uint16_t)(22000 * t);
      }
    const negicc::RgbView frame = negicc::RgbView::from_interleaved_rgb(rgb.data(), w, h);
    const float id[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    const uint16_t px[3] = {30000, 20000, 15000};
    auto render = [&](const ParsedFilmProfile& p) {
      return negicc::convert_pixel(make_pipeline_config(p.data, kKnee, 1.0f), id, px);
    };
    PrintChoice choice;
    std::string err;
    split_print_value("kodak_portra_endura", choice, err);
    PrintProfile print;
    if (!print_profile(bundle, choice, print, err)) { std::printf("FAIL print: %s\n", err.c_str()); return 1; }
    const negicc::Rgb want_print = render(print.prof);
    const negicc::Rgb want_film = render(bundle.targets[0].film_prof);
    // Every source below is made on the heap and its tables are its own (a print profile and bundles loaded there);
    // all are deleted before a copy is read, so a copy still pointing into its source reads freed memory.
    std::vector<ParsedFilmProfile> profs;
    std::vector<ProfileBundle> bundles;
    {
      auto* hp = new PrintProfile;
      auto* hb = new ProfileBundle;
      if (!print_profile(bundle, choice, *hp, err) || !load_bundle_arg(bundle_path, *hb)) {
        std::printf("FAIL heap sources: %s\n", err.c_str());
        return 1;
      }
      auto* src = new ParsedFilmProfile(hp->prof);
      ParsedFilmProfile copied(*src);                     // copy
      auto* src2 = new ParsedFilmProfile(hp->prof);
      ParsedFilmProfile moved(std::move(*src2));          // move
      ParsedFilmProfile copy_assigned;
      copy_assigned = hb->targets[0].film_prof;           // copy assignment
      ParsedFilmProfile move_assigned = hb->targets[1].film_prof;
      auto* src4 = new ParsedFilmProfile(hp->prof);
      move_assigned = std::move(*src4);                   // move assignment over another profile
      ParsedFilmProfile from_print = hp->prof;            // copy of the print's own
      delete src; delete src2; delete src4;
      profs.push_back(copied);
      profs.push_back(std::move(moved));
      profs.push_back(copy_assigned);
      profs.push_back(std::move(move_assigned));
      auto* bsrc = new ProfileBundle;
      auto* bsrc2 = new ProfileBundle;
      auto* bsrc3 = new ProfileBundle;
      if (!load_bundle_arg(bundle_path, *bsrc) || !load_bundle_arg(bundle_path, *bsrc2) ||
          !load_bundle_arg(bundle_path, *bsrc3)) {
        std::printf("FAIL heap bundles\n");
        return 1;
      }
      ProfileBundle bcopy(*bsrc);                         // a bundle copied
      ProfileBundle bmoved(std::move(*bsrc2));            // moved
      ProfileBundle bassigned;
      bassigned = *bsrc;                                  // copy-assigned
      ProfileBundle bmove_assigned;
      bmove_assigned = std::move(*bsrc3);                 // and move-assigned
      delete bsrc; delete bsrc2; delete bsrc3; delete hp; delete hb;   // every source gone
      const negicc::Rgb rp = render(from_print);
      if (rp.r != want_print.r || rp.g != want_print.g || rp.b != want_print.b) {
        std::printf("518 copy of the print's profile: px %.5f %.5f %.5f FAIL (not its source's)\n", rp.r, rp.g, rp.b);
        ++fails;
      }
      bundles.push_back(bcopy);
      bundles.push_back(std::move(bmoved));
      bundles.push_back(bassigned);
      bundles.push_back(std::move(bmove_assigned));
      for (int i = 0; i < 4; ++i) bundles.push_back(bundles[i % 4]);   // reallocations
    }
    profs.erase(profs.begin());                           // elements moved down
    profs.insert(profs.begin(), profs.back());            // and up
    const negicc::Rgb wants[4] = {want_print, want_print, want_film, want_print};   // after the erase and insert
    for (size_t i = 0; i < profs.size(); ++i) {
      const negicc::Rgb r = render(profs[i]);
      const bool same = r.r == wants[i].r && r.g == wants[i].g && r.b == wants[i].b;
      if (!same) ++fails;
      std::printf("518 profile %zu: px %.5f %.5f %.5f %s\n", i, r.r, r.g, r.b, same ? "ok" : "FAIL (not its source's)");
    }
    for (size_t i = 0; i < bundles.size(); ++i) {
      const negicc::Rgb r = render(bundles[i].targets[0].film_prof);
      const bool same = r.r == want_film.r && r.g == want_film.g && r.b == want_film.b;
      if (!same) ++fails;
      std::string sr = "not run";
      if (have_engine && (i == 0 || i == bundles.size() - 1)) {
        const ContinuousPrint in = continuous_print(print.continuum, print.gains_held);
        ParamSearchResult res;
        ContinuousPrintResult cr;
        ParamSearchOptions opts;
        const bool ok = search_print_continuous(bundles[i], {&profs[i == 0 ? 0 : 1], &in, &res, &cr}, engine, frame,
                                                0.125, 100.0, opts);
        if (!ok) ++fails;
        char buf[96];
        std::snprintf(buf, sizeof buf, "%s A %.4f g %.3f b %.3f", ok ? "ok" : "failed", cr.a, res.params.g, res.params.b);
        sr = buf;
      }
      std::printf("518 bundle %zu: px %.5f %.5f %.5f %s; search %s\n", i, r.r, r.g, r.b, same ? "ok" : "FAIL", sr.c_str());
    }
  }
  // negicc #542: a print whose profile was moved out (the PrintProfile itself kept) has no profile, and the knob solve
  // refuses it: before the fix the moved-from profile kept has_profile and its table sizes with no tables, the solve
  // took it for a print profile and wrote entries k and k + 1 of an empty copy of its input tables. A PrintProfile
  // moved whole is refused as before (its curves went with it).
  {
    PrintChoice choice;
    std::string err;
    split_print_value("kodak_portra_endura", choice, err);
    PrintProfile p, whole;
    if (!print_profile(bundle, choice, p, err) || !print_profile(bundle, choice, whole, err)) {
      std::printf("FAIL print: %s\n", err.c_str());
      return 1;
    }
    const double a0 = p.continuum.a_mid[p.continuum.a_mid.size() / 2];
    PrintKnobResult k;
    if (!solve_print_knobs(p, a0, 1.1f, 1.2f, 0.5f, 1.0f, -1.5f, k)) { std::printf("FAIL solve\n"); ++fails; }
    const ParsedFilmProfile taken = std::move(p.prof);
    const bool empty = !p.prof.data.has_profile && p.prof.data.in_trc_size[0] == 0 && p.prof.in_trc[0].empty();
    const bool solved = solve_print_knobs(p, a0, 1.1f, 1.2f, 0.5f, 1.0f, -1.5f, k);
    std::printf("542 profile moved out: has_profile %d, in_trc_size %d; knobs %s\n", p.prof.data.has_profile,
                p.prof.data.in_trc_size[0], solved ? "solved (FAIL)" : "refused");
    if (!empty || solved || !taken.data.has_profile) ++fails;
    const PrintProfile moved = std::move(whole);
    const bool solved_whole = solve_print_knobs(whole, a0, 1.1f, 1.2f, 0.5f, 1.0f, -1.5f, k);
    std::printf("542 print moved whole: knobs %s\n", solved_whole ? "solved (FAIL)" : "refused");
    if (solved_whole || !moved.prof.data.has_profile) ++fails;
  }
  std::printf(fails ? "print_profile_asan_test: FAILED\n" : "print_profile_asan_test: all assertions passed.\n");
  return fails ? 1 : 0;
}
