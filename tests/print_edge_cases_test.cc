// negicc #544: two edge cases of the print (print_icc.cc).
//
// 1. PrintContinuum::trc_entries_at gives the two entries k, k + 1 of each input curve that trc_at gives. Its fast path
//    computes only those two when every entry is already its running maximum: the grey balance column rising and
//    Paper_c falling, and, since alpha is (column - A) (1 + tilt), 1 + tilt not below 0. Before the fix the tilt was not
//    checked: with a tilt below -1 the entries fall from the first, the running maximum is the first entry, and the
//    fast path gave the entries themselves. The bundle loader takes any finite tilt. Checked on a synthetic continuum
//    and on the Portra Endura print of the RGB LED Portra 400 bundle with its brackets' tilts set below -1, against
//    trc_at at dense knots (0..127, every 127th knot thereafter, and the end); tilts of -1 and above must agree.
//
// 2. print_profile that fails leaves its out as it was. Before the fix it emptied out and filled part of it before the
//    checks that follow (a bracket missing for the middle target or another target): a reused PrintProfile kept the new
//    id with no grey balance curve, whose a_lo() reads past an empty vector. A print made first, then a failing call
//    into it on a bundle without its brackets, and on one without a non-middle target's bracket: out equals the first
//    print field by field.
//
// 3. Per-material CC BY-SA 4.0 attribution: the five Negs print films credit both Noah Haasis / Negs and Andrea
//    Volpato / spektrafilm in their print ICC (desc, cprt) and CLF description; upstream spektrafilm materials keep
//    kPrintIccCopyright and the upstream CLF notice unchanged; external metadata is preserved rather than credited to
//    Andrea Volpato.
#include "negicc.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "nlohmann/json.hpp"

using namespace negicc;

// The tree's profile bundles, from its root (where make test runs the test).
#define NEGICC_TEST_PROFILES "profiles"

// options.cc's (sidecar.cc links it; nothing here calls it).
std::vector<std::string> result_args(const std::vector<std::string>& argv) { return argv; }

static int g_fail = 0;

static void check(bool ok, const std::string& what) {
  if (!ok) {
    std::printf("FAIL %s\n", what.c_str());
    g_fail = 1;
  }
}

// trc_entries_at against trc_at at A a with gains (1, 1, 1) and (1, 0.9, 1.1): the number of entries that differ.
static int entries_differ(const PrintContinuum& pc, double a) {
  int n = 0;
  const double gain_sets[2][3] = {{1.0, 1.0, 1.0}, {1.0, 0.9, 1.1}};
  for (const auto& gains : gain_sets) {
    std::vector<float> trc[3];
    pc.trc_at(a, gains, trc);
    for (int c = 0; c < 3; ++c) n += (int)trc[c].size() != negicc::kPrintTrcPoints;
    auto check_at = [&](int kk) {
      const int k[3] = {kk, kk, kk};
      float e[3][2];
      pc.trc_entries_at(a, gains, k, e);
      for (int c = 0; c < 3; ++c)
        for (int j = 0; j < 2; ++j) n += e[c][j] != trc[c][kk + j];
    };
    for (int kk = 0; kk < 128; ++kk) check_at(kk);
    for (int kk = 128; kk + 1 < negicc::kPrintTrcPoints; kk += 127) check_at(kk);
    check_at(negicc::kPrintTrcPoints - 2);
  }
  return n;
}

static void synthetic_continuum() {
  PrintContinuum pc;
  pc.g.present = true;
  pc.g.start = -1.0;
  pc.g.step = 0.01;
  for (int c = 0; c < 3; ++c) {
    pc.g.apd[c].resize(400);
    for (int i = 0; i < 400; ++i) pc.g.apd[c][i] = -1.0 + 0.01 * i;   // rising
    pc.paper[c].resize(kPaperAlphaPoints);
    for (int i = 0; i < kPaperAlphaPoints; ++i) pc.paper[c][i] = 1.0 - (double)i / (kPaperAlphaPoints - 1);   // falling
  }
  pc.n0 = 0.5;
  for (double tilt : {0.3, 0.0, -0.5, -1.0, -1.5, -3.0}) {
    pc.a_mid.assign(1, 0.5);
    pc.tilt.assign(1, std::array<double, 3>{tilt, tilt, tilt});
    const int n = entries_differ(pc, 0.5);
    std::printf("synthetic continuum, tilt %+.1f: %d entries differ from trc_at\n", tilt, n);
    check(n == 0, "synthetic continuum, tilt " + std::to_string(tilt) + ": trc_entries_at differs from trc_at");
  }
}

static bool make_print(const ProfileBundle& bundle, PrintProfile& out) {
  PrintChoice pick;
  pick.material = "kodak_portra_endura";
  std::string err;
  if (!print_profile(bundle, pick, out, err)) {
    std::printf("FAIL print_profile on the bundle: %s\n", err.c_str());
    g_fail = 1;
    return false;
  }
  return true;
}

static void bundle_continuum(const PrintProfile& print) {
  PrintContinuum pc = print.continuum;
  const double a = pc.a_mid[pc.a_mid.size() / 2];
  {
    const int n = entries_differ(pc, a);
    std::printf("Portra Endura on Portra 400 RGB LED, its own tilts: %d entries differ from trc_at\n", n);
    check(n == 0, "the bundle's own tilts: trc_entries_at differs from trc_at");
  }
  for (std::array<double, 3>& t : pc.tilt) t = {-1.5, -1.2, -2.0};
  const int n = entries_differ(pc, a);
  std::printf("Portra Endura on Portra 400 RGB LED, tilts -1.5 -1.2 -2.0: %d entries differ from trc_at\n", n);
  check(n == 0, "tilts below -1: trc_entries_at differs from trc_at");
}

static bool same_curves(const std::vector<double> (&a)[3], const std::vector<double> (&b)[3]) {
  return a[0] == b[0] && a[1] == b[1] && a[2] == b[2];
}

static void failure_keeps_out(const PrintProfile& first, const std::string& name, const ProfileBundle& broken) {
  PrintProfile out = first;
  PrintChoice pick;
  pick.material = "kodak_portra_endura";
  std::string err;
  const bool ok = print_profile(broken, pick, out, err);
  std::printf("%s: print_profile %s (%s)\n", name.c_str(), ok ? "passed" : "failed", err.c_str());
  check(!ok, name + ": print_profile passed");
  check(!err.empty(), name + ": no reason given");
  check(out.id == first.id && out.name == first.name, name + ": id or name changed");
  check(out.icc == first.icc, name + ": icc changed");
  check(out.computed_from == first.computed_from && out.value == first.value && out.settings == first.settings,
        name + ": computed_from, value or settings changed");
  check(out.paper_xyz[0] == first.paper_xyz[0] && out.paper_xyz[1] == first.paper_xyz[1] &&
            out.paper_xyz[2] == first.paper_xyz[2],
        name + ": paper_xyz changed");
  check(out.continuum.a_mid == first.continuum.a_mid && out.continuum.tilt == first.continuum.tilt,
        name + ": the continuum's brackets changed");
  check(same_curves(out.continuum.g.apd, first.continuum.g.apd) && out.continuum.paper == first.continuum.paper &&
            out.continuum.n0 == first.continuum.n0,
        name + ": the continuum's curves changed");
  check(out.prof.clut == first.prof.clut, name + ": the profile's table changed");
  check(out.neutral == first.neutral, name + ": the grey correction changed");
  check(!out.continuum.g.apd[1].empty() && out.continuum.a_lo() == first.continuum.a_lo(),
        name + ": the continuum's range is gone");
}

int main() {
  synthetic_continuum();
  ProfileBundle bundle;
  if (!load_bundle_arg(std::string(NEGICC_TEST_PROFILES) + "/Portra400-A7R4-TriLED", bundle)) {
    std::printf("FAIL the RGB LED Portra 400 bundle did not load\n");
    return 1;
  }
  PrintProfile first;
  if (!make_print(bundle, first)) return 1;
  bundle_continuum(first);

  ProfileBundle no_brackets = bundle;
  no_brackets.density_brackets.clear();   // fails at the middle target's bracket
  failure_keeps_out(first, "no brackets", no_brackets);

  if (bundle.targets.size() > 1) {   // fails at the first target's bracket, after the table and its ICC
    ProfileBundle no_first = bundle;
    const std::string drop = bundle.targets.front().name;
    for (size_t i = 0; i < no_first.density_brackets.size(); ++i)
      if (no_first.density_brackets[i].name == drop) {
        no_first.density_brackets.erase(no_first.density_brackets.begin() + (long)i);
        break;
      }
    failure_keeps_out(first, "no bracket for the first target", no_first);
  } else {
    check(false, "the bundle has one target: the non-middle case is not run");
  }

  // 3. Per-material CC BY-SA 4.0 attribution on print ICCs (desc, cprt) and CLFs: the five Negs print films credit
  //    both Noah Haasis / Negs and Andrea Volpato / spektrafilm, upstream spektrafilm materials keep kPrintIccCopyright
  //    and the upstream CLF notice unchanged, and an external profile with its own metadata is not attributed to
  //    Andrea Volpato.
  {
    auto icc_tag = [](const std::vector<uint8_t>& icc, const char sig[4]) -> std::string {
      if (icc.size() < 132) return {};
      auto u32 = [&](size_t o) {
        return (uint32_t)icc[o] << 24 | (uint32_t)icc[o + 1] << 16 | (uint32_t)icc[o + 2] << 8 | icc[o + 3];
      };
      const uint32_t n = u32(128);
      for (uint32_t i = 0; i < n && 144 + 12 * i <= icc.size(); ++i) {
        if (std::memcmp(icc.data() + 132 + 12 * i, sig, 4) != 0) continue;
        const uint32_t off = u32(136 + 12 * i), sz = u32(140 + 12 * i);
        if (off + sz > icc.size() || sz < 12) return {};
        if (std::memcmp(icc.data() + off, "text", 4) == 0) {
          std::string s((const char*)icc.data() + off + 8, sz - 8);
          while (!s.empty() && s.back() == '\0') s.pop_back();
          return s;
        }
        if (std::memcmp(icc.data() + off, "desc", 4) == 0) {
          const uint32_t alen = u32(off + 8);
          if (12 + alen <= sz) return std::string((const char*)icc.data() + off + 12, alen ? alen - 1 : 0);
        }
      }
      return {};
    };
    const char* negs_ids[] = {
        "agfa_print_cp30",
        "fujifilm_eterna_cp_3513di",
        "fujifilm_eterna_cp_3514di",
        "fujifilm_eterna_cp_3521xd",
        "fujifilm_eterna_cp_3523xd",
    };
    for (const char* id : negs_ids) {
      PrintProfile pp;
      PrintMaterial mat;
      std::string err;
      check(print_profile(bundle, PrintChoice{id, {}}, pp, err), std::string(id) + ": print_profile failed: " + err);
      check(pp.neutral && pp.neutral->not_held.empty(), std::string(id) + ": neutral greys not held");
      const std::string desc = icc_tag(pp.icc, "desc");
      const std::string cprt = icc_tag(pp.icc, "cprt");
      check(desc.find("(Negs / spektrafilm)") != std::string::npos, std::string(id) + ": ICC desc missing Negs source");
      check(cprt == kNegsPrintIccCopyright, std::string(id) + ": ICC cprt mismatch");
      check(cprt.find("Noah Haasis") != std::string::npos &&
                cprt.find("https://github.com/noahhaasis/negs") != std::string::npos &&
                cprt.find("Andrea Volpato") != std::string::npos &&
                cprt.find("https://github.com/andreavolpato/spektrafilm") != std::string::npos &&
                cprt.find("CC BY-SA 4.0") != std::string::npos,
            std::string(id) + ": ICC cprt missing dual CC BY-SA 4.0 attribution");
      check(load_print_material(PrintChoice{id, {}}, bundle, mat, err),
            std::string(id) + ": load_print_material failed: " + err);
      const std::string clf_desc = mat.kind ? mat.kind->clf_tables(mat) : std::string();
      check(clf_desc.find("Noah Haasis") != std::string::npos &&
                clf_desc.find("https://github.com/noahhaasis/negs") != std::string::npos &&
                clf_desc.find("Andrea Volpato") != std::string::npos &&
                clf_desc.find("https://github.com/andreavolpato/spektrafilm") != std::string::npos &&
                clf_desc.find("CC BY-SA 4.0") != std::string::npos,
            std::string(id) + ": CLF description missing dual CC BY-SA 4.0 attribution");
    }
    for (const char* id : {"kodak_portra_endura", "kodak_2383"}) {
      PrintProfile pp;
      PrintMaterial mat;
      std::string err;
      check(print_profile(bundle, PrintChoice{id, {}}, pp, err), std::string(id) + ": print_profile failed: " + err);
      const std::string desc = icc_tag(pp.icc, "desc");
      const std::string cprt = icc_tag(pp.icc, "cprt");
      check(desc.find("(spektrafilm)") != std::string::npos, std::string(id) + ": upstream ICC desc changed");
      check(cprt == kPrintIccCopyright, std::string(id) + ": upstream ICC cprt changed");
      check(load_print_material(PrintChoice{id, {}}, bundle, mat, err),
            std::string(id) + ": load_print_material failed: " + err);
      const std::string clf_desc = mat.kind ? mat.kind->clf_tables(mat) : std::string();
      check(clf_desc.find("Andrea Volpato") != std::string::npos && clf_desc.find("Noah Haasis") == std::string::npos,
            std::string(id) + ": upstream CLF description changed");
    }
    // External profile with third-party metadata: keeps its own copyright/license and is not credited to Andrea Volpato.
    const std::vector<EmbeddedFile> files = print_data_files();
    std::string raw_json;
    for (const EmbeddedFile& f : files) {
      if (std::string(f.name) == "3rd_party/spektrafilm/profiles/kodak_2383.json") {
        raw_json.assign((const char*)f.data, f.size);
        break;
      }
    }
    check(!raw_json.empty(), "embedded kodak_2383.json present");
    if (!raw_json.empty()) {
      nlohmann::json j = nlohmann::json::parse(raw_json);
      j["metadata"]["version"] = "custom-1";
      j["metadata"]["copyright"] = "Copyright (c) 2026 Custom Lab";
      j["metadata"]["license"] = "CC BY 4.0";
      PrintMaterial ext;
      std::string err;
      check(load_spektrafilm_print(j.dump(), "custom_print", bundle, ext, err),
            "external profile load failed: " + err);
      check(ext.icc_source == "external profile", "external profile icc_source");
      check(ext.icc_copyright.find("Custom Lab") != std::string::npos &&
                ext.icc_copyright.find("CC BY 4.0") != std::string::npos &&
                ext.icc_copyright.find("Andrea Volpato") == std::string::npos,
            "external profile icc_copyright");
      const std::string clf_desc = ext.kind ? ext.kind->clf_tables(ext) : std::string();
      check(clf_desc.find("Custom Lab") != std::string::npos &&
                clf_desc.find("CC BY 4.0") != std::string::npos &&
                clf_desc.find("Andrea Volpato") == std::string::npos,
            "external profile CLF description");
    }
  }
  // 4. Guards for empty continuums/materials, singular m_apd, ICC fixed-point bounds, and curve length mismatches
  //    (#687, #688, #690).
  {
    PrintContinuum empty_pc;
    check(empty_pc.a_lo() == 0.0 && empty_pc.a_hi() == 0.0, "empty PrintContinuum a_lo/a_hi return 0");
    check(on_grid({}, 0.0, 0.1, 0.5) == 0.0, "on_grid empty vector returns 0");
    check(on_grid({2.5, 3.5}, 0.0, 0.0, 1.0) == 2.5, "on_grid zero step returns front");

    PrintMaterial empty_mat;
    double xyz[3] = {1.0, 1.0, 1.0};
    print_paper_xyz(empty_mat, xyz);
    check(std::isfinite(xyz[0]) && std::isfinite(xyz[1]) && std::isfinite(xyz[2]),
          "print_paper_xyz handles empty material curves");

    const double ident[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    const double singular[9] = {1, 2, 3, 2, 4, 6, 3, 6, 9};
    PrintCurves dummy_paper;
    for (int c = 0; c < 3; ++c) dummy_paper[c].assign(kPaperAlphaPoints, 0.5);
    check(print_table(empty_mat, ident, singular, dummy_paper).empty(), "print_table rejects singular m_apd");

    PrintProfile pp;
    if (make_print(bundle, pp)) {
      std::vector<uint8_t> icc = pp.icc;
      const double bad_wtpt[3] = {40000.0, 1.0, 1.0};
      const double nan_wtpt[3] = {NAN, 1.0, 1.0};
      check(!set_icc_wtpt(icc, bad_wtpt), "set_icc_wtpt rejects out-of-range s15Fixed16Number");
      check(!set_icc_wtpt(icc, nan_wtpt), "set_icc_wtpt rejects NaN");

      const double huge_k[3] = {1e20, 1e20, 1e20};
      std::vector<uint8_t> scaled = pp.icc;
      check(scale_print_icc_table(scaled, huge_k), "scale_print_icc_table succeeds with large finite k");
      // Bright entries must saturate to 0xFFFF rather than overflowing std::lround to 0x0000.
      size_t ff_count = 0;
      for (size_t i = 0; i + 1 < scaled.size(); i += 2)
        if (scaled[i] == 0xff && scaled[i + 1] == 0xff) ++ff_count;
      check(ff_count > 1000, "scale_print_icc_table saturates large k to 65535");

      std::vector<float> nan_tbl = pp.prof.clut;
      nan_tbl[0] = NAN;
      check(!set_print_table(pp, nan_tbl), "set_print_table rejects NaN table values");

      PrintCurves bad_curves = pp.continuum.curves_at(pp.continuum.a_lo());
      bad_curves[1].resize(bad_curves[0].size() + 100, 0.5);
      std::vector<uint8_t> icc2 = pp.icc;
      check(!set_print_icc_curves(icc2, bad_curves), "set_print_icc_curves rejects mismatched channel lengths");
      check(icc2 == pp.icc, "set_print_icc_curves leaves icc untouched on failure");
    }
  }
  // 5. Film base floor bare-light exclusion (#626): bare light (>= 2x estimated base) in a manual --roi must not raise
  //    the print's base when a majority of the inner crop is film below 2x base, while normal raises (< 2x) and
  //    whole-frame exposure mismatches (>= 50% of crop >= 2x base) remain unchanged.
  {
    ProfileBundle d65_bundle;
    check(load_embedded_bundle("Portra400-A7R4-D65", d65_bundle), "load Portra400-A7R4-D65 for #626 test");

    // 5a. Exact #626 scenario: 792x971 manual --roi with leftmost 48 columns (~6%) of clipped bare light beside film,
    //     base R=18374.0 G=12496.5 B=8985.5 (bare light is 7.2934x in B). Film pixels span shadows up to 1.04x base.
    const int W = 792, H = 971, bare_cols = 48;
    const double fb[3] = {18374.0, 12496.5, 8985.5};
    std::vector<uint16_t> img((size_t)W * H * 3);
    for (int y = 0; y < H; ++y) {
      for (int x = 0; x < W; ++x) {
        uint16_t* p = &img[((size_t)y * W + x) * 3];
        if (x < bare_cols) {
          p[0] = 65535;
          p[1] = 65535;
          p[2] = 65535;
        } else if (x < bare_cols + 4) {
          // Edge flare beside bare light: R < 2x (1.7x), G >= 2x (2.4x), B >= 2x (3.5x).
          // Whole pixel must be excluded across all 3 channels so its 1.7x red does not pull k up.
          p[0] = (uint16_t)std::lround(fb[0] * 1.70);
          p[1] = (uint16_t)std::lround(fb[1] * 2.40);
          p[2] = (uint16_t)std::lround(fb[2] * 3.50);
        } else {
          // Realistic negative film transmission: mostly 0.15x..0.85x base, thinnest film at 1.04x base.
          const double t = ((x + y) % 100 == 0) ? 1.04 : (0.15 + 0.70 * ((double)((x * 7 + y * 13) % 100) / 99.0));
          p[0] = (uint16_t)std::lround(fb[0] * t);
          p[1] = (uint16_t)std::lround(fb[1] * t);
          p[2] = (uint16_t)std::lround(fb[2] * t);
        }
      }
    }
    const RgbView with_bare = RgbView::from_interleaved_rgb(img.data(), W, H, 3);
    const RgbView film_only = with_bare.crop_and_orient(bare_cols + 4, 0, W - bare_cols - 4, H, 0, false, false);
    const float crop_ratio = ParamSearchOptions{}.crop_ratio;

    PrintFloorInfo info_bare{}, info_film{};
    double base_in[3], base_out_bare[3], base_out_film[3];
    const float k_bare = raise_base_to_print_floor(d65_bundle, with_bare, crop_ratio, fb, 0.125, 100.0, base_in,
                                                   base_out_bare, &info_bare);
    const float k_film = raise_base_to_print_floor(d65_bundle, film_only, crop_ratio, fb, 0.125, 100.0, base_in,
                                                   base_out_film, &info_film);
    check(info_bare.bare_light_excluded, "#626: bare-light strip flagged as excluded");
    check(std::fabs(info_bare.raw_factor - (float)(65535.0 / fb[2])) < 0.02f,
          "#626: raw_factor records unfiltered 7.29x bare-light ratio");
    check(info_bare.bare_light_share > 0.005f && info_bare.bare_light_share < 0.10f,
          "#626: bare_light_share reflects strip fraction inside inner crop");
    check(!info_film.bare_light_excluded, "#626: film-only crop has no bare light excluded");
    check(std::fabs(k_bare - k_film) < 0.01f && k_bare < 1.06f,
          "#626: crop with bare light matches film-only floor factor (got " + std::to_string(k_bare) + " vs " +
              std::to_string(k_film) + ")");

    // 5b. Normal frame with base ~1.35x too dark (< 2x): bit-exact unchanged, bare_light_excluded == false.
    {
      const int NW = 160, NH = 160;
      std::vector<uint16_t> norm((size_t)NW * NH * 3);
      for (int i = 0; i < NW * NH; ++i) {
        const double t = (i % 50 == 0) ? 1.35 : 0.60;
        norm[(size_t)i * 3 + 0] = (uint16_t)std::lround(fb[0] * t);
        norm[(size_t)i * 3 + 1] = (uint16_t)std::lround(fb[1] * t);
        norm[(size_t)i * 3 + 2] = (uint16_t)std::lround(fb[2] * t);
      }
      PrintFloorInfo info_norm{};
      const float k_norm = print_floor_factor(d65_bundle, RgbView::from_interleaved_rgb(norm.data(), NW, NH, 3),
                                              crop_ratio, fb, &info_norm);
      check(!info_norm.bare_light_excluded && std::fabs(k_norm - 1.35f) < 0.005f && k_norm == info_norm.raw_factor,
            "#626: normal <2x raise unchanged");
    }

    // 5c. Whole-frame base mismatch (>= 50% of inner crop at 3.5x base): must NOT exclude; keeps 3.5x to protect
    //     shadows.
    {
      const int MW = 160, MH = 160;
      std::vector<uint16_t> bright((size_t)MW * MH * 3);
      for (int i = 0; i < MW * MH; ++i) {
        const double t = (i % 3 == 0) ? 1.20 : 3.50;  // 66.7% >= 2x base
        bright[(size_t)i * 3 + 0] = (uint16_t)std::lround(fb[0] * t);
        bright[(size_t)i * 3 + 1] = (uint16_t)std::lround(fb[1] * t);
        bright[(size_t)i * 3 + 2] = (uint16_t)std::lround(fb[2] * t);
      }
      PrintFloorInfo info_bright{};
      const float k_bright = print_floor_factor(d65_bundle, RgbView::from_interleaved_rgb(bright.data(), MW, MH, 3),
                                                crop_ratio, fb, &info_bright);
      check(!info_bright.bare_light_excluded && std::fabs(k_bright - 3.50f) < 0.01f,
            "#626: whole-frame >=50% bright keeps raw raise");
    }

    // 5d. RGB-LED bundle with non-identity crosstalk matrix and bare-light strip.
    {
      const double* x = bundle.crosstalk_matrix_d;
      const double base_raw[3] = {16000.0, 12000.0, 9000.0};
      double base_ct[3];
      for (int r = 0; r < 3; ++r)
        base_ct[r] = x[r * 3] * base_raw[0] + x[r * 3 + 1] * base_raw[1] + x[r * 3 + 2] * base_raw[2];
      const int RW = 200, RH = 200;
      std::vector<uint16_t> tri((size_t)RW * RH * 3);
      for (int y = 0; y < RH; ++y) {
        for (int xx = 0; xx < RW; ++xx) {
          uint16_t* p = &tri[((size_t)y * RW + xx) * 3];
          const double s = (xx < 20) ? 4.0 : 0.85;  // 10% strip (inside inner crop) of bare light
          for (int c = 0; c < 3; ++c) p[c] = (uint16_t)std::min<long>(65535L, std::lround(base_raw[c] * s));
        }
      }
      PrintFloorInfo info_tri{};
      const float k_tri = print_floor_factor(bundle, RgbView::from_interleaved_rgb(tri.data(), RW, RH, 3), crop_ratio,
                                             base_ct, &info_tri);
      check(info_tri.bare_light_excluded && info_tri.raw_factor >= 3.5f && k_tri == 1.0f,
            "#626: RGB-LED crosstalk bundle excludes bare-light strip and keeps k == 1.0");
    }

    // 5e. Bundle fallback base (found == nullptr): when no base was read from the scan and the scan was exposed 2.4x
    //     brighter than the bundle's reference base, thin-film shadows (< 50% of the frame, >= 2x of base_in) must NOT
    //     be excluded as bare light so shadow detail is protected.
    {
      const double* b_avg = d65_bundle.film_base_avg_d;
      const int BW = 160, BH = 160;
      std::vector<uint16_t> bright_scan((size_t)BW * BH * 3);
      for (int i = 0; i < BW * BH; ++i) {
        // 20% thin-film shadows at 2.4x bundle base, 80% denser midtones/highlights at 0.9x bundle base.
        const double t = (i % 5 == 0) ? 2.40 : 0.90;
        for (int c = 0; c < 3; ++c) {
          bright_scan[(size_t)i * 3 + c] =
              (uint16_t)std::clamp<long>(std::lround(b_avg[c] * t), 0L, 65535L);
        }
      }
      const double fb_t = d65_bundle.film_base_shutter.empty() ? 0.125 : shutter_to_seconds_d(d65_bundle.film_base_shutter);
      PrintFloorInfo info_unfound{};
      double bin[3], bout[3];
      const float k_unfound = raise_base_to_print_floor(
          d65_bundle, RgbView::from_interleaved_rgb(bright_scan.data(), BW, BH, 3), crop_ratio, /*found=*/nullptr,
          fb_t, d65_bundle.film_base_iso, bin, bout, &info_unfound);
      check(!info_unfound.bare_light_excluded && k_unfound > 2.30f,
            "#626: found == nullptr keeps unfiltered floor to protect shadows on brighter-exposed bundle-base scans");
    }

    // 5f. Invalid RgbView and non-finite fb entries return 1.0f cleanly.
    {
      PrintFloorInfo info_inv{};
      check(print_floor_factor(d65_bundle, RgbView{}, crop_ratio, fb, &info_inv) == 1.0f &&
                !info_inv.bare_light_excluded,
            "#626: invalid RgbView returns 1.0");
      const double nonfinite_fb[3] = {INFINITY, NAN, -1.0};
      check(print_floor_factor(d65_bundle, with_bare, crop_ratio, nonfinite_fb, &info_inv) == 1.0f &&
                !info_inv.bare_light_excluded,
            "#626: non-finite / non-positive fb returns 1.0");
      check(print_floor_factor(d65_bundle, with_bare, crop_ratio, nullptr, &info_inv) == 1.0f,
            "#626: null fb returns 1.0");
    }
  }
  std::printf(g_fail ? "print_edge_cases_test: FAIL\n" : "print_edge_cases_test: PASS\n");
  return g_fail;
}
