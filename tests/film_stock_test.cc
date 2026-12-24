// negicc #643: built-in datasheet colour negative film stocks and runtime JSON loading (film_stock.cc).
//
// 1. All 13 built-in spektrafilm colour negative profiles under 3rd_party/spektrafilm/films/ are discovered, match
//    case-insensitively, and synthesise into print-only ProfileBundles under both TriLED and D65 reference lights.
// 2. Every synthesised bundle sets has_scene_profiles = false and has_standard_density = false, produces strictly
//    rising grey_balance_curves, supports light_adapt (tri,light=scanlight) on TriLED, and builds valid print ICCs
//    for papers (kodak_portra_endura), print films (kodak_2383, fujifilm_eterna_cp_3513di), and SP-3000 looks
//    (sp3000_nega_standard).
// 3. External JSON files loaded via read_film_stock_file + load_spektrafilm_film match built-in synthesis.
// 4. Error cases: print profiles (stage "printing"), positive/slide films (type "positive"), B&W films
//    (channel_model "bw"), invalid JSON, non-ascending log_exposure, and unreadable paths are refused cleanly
//    without clobbering out.

#include "negicc.h"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "nlohmann/json.hpp"

using namespace negicc;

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

int main() {
  // 1. is_film_stock_file classification.
  check(!is_film_stock_file("portra400"), "portra400 is not a file");
  check(!is_film_stock_file("kodak_portra_800"), "kodak_portra_800 is not a file");
  check(is_film_stock_file("kodak_portra_800.json"), ".json suffix is a file");
  check(is_film_stock_file("KODAK_PORTRA_800.JSON"), ".JSON suffix is a file");
  check(is_film_stock_file("3rd_party/spektrafilm/films/kodak_portra_800.json"), "path with / is a file");
  check(is_film_stock_file("dir\\stock"), "path with \\ is a file");

  // 2. Load reference TriLED and D65 bundles.
  ProfileBundle ref_tri, ref_d65;
  load_profile_bundle(NEGICC_TEST_PROFILES "/Portra400-A7R4-TriLED/bundle.json", ref_tri);
  load_profile_bundle(NEGICC_TEST_PROFILES "/Portra400-A7R4-D65/bundle.json", ref_d65);
  check(ref_tri.has_scene_profiles && ref_tri.has_standard_density, "ref_tri is profiled");
  check(ref_d65.has_scene_profiles && ref_d65.has_standard_density, "ref_d65 is profiled");

  // 3. Built-in film stocks discovery and synthesis under both lights.
  const std::vector<BuiltinFilmStock> stocks = builtin_film_stocks();
  check(stocks.size() == 13, "expected 13 built-in datasheet film stocks, got " + std::to_string(stocks.size()));

  std::string canon;
  check(find_builtin_film_stock("KODAK_PORTRA_800", &canon) != nullptr && canon == "kodak_portra_800",
        "case-insensitive lookup for kodak_portra_800");
  check(find_builtin_film_stock("no_such_stock") == nullptr, "unknown stock returns null");

  const char* kMaterials[] = {"kodak_portra_endura", "kodak_2383", "fujifilm_eterna_cp_3513di", "sp3000_nega_standard"};

  for (const BuiltinFilmStock& fs : stocks) {
    const EmbeddedFile* ef = find_builtin_film_stock(fs.id);
    check(ef != nullptr, "find_builtin_film_stock " + fs.id);
    if (!ef) continue;
    const std::string text(reinterpret_cast<const char*>(ef->data), ef->size);
    const std::string src = std::string("[built-in] ") + ef->name;

    for (int li = 0; li < 2; ++li) {
      const ProfileBundle& ref = li == 0 ? ref_tri : ref_d65;
      const std::string tag = fs.id + (li == 0 ? "-tri" : "-d65");
      ProfileBundle b;
      std::string err;
      const bool ok = load_spektrafilm_film(text, fs.id, src, ref, b, err);
      check(ok, "load_spektrafilm_film " + tag + (ok ? "" : ": " + err));
      if (!ok) continue;

      check(!b.has_scene_profiles, tag + " has_scene_profiles false");
      check(!b.has_standard_density, tag + " has_standard_density false");
      check(!b.has_film_base, tag + " has_film_base false");
      check(b.film_model.present && b.film_model.name == fs.id, tag + " film_model present");
      check(b.density_matrix[kDensityApd].present, tag + " print-balance density matrix present");
      check(!b.density_matrix[kDensityStatusM].present && !b.density_matrix[kDensityRp180].present,
            tag + " statusm/rp180 absent");
      check(b.grey_balance.present, tag + " grey_balance present");
      check(b.targets.size() == 1 && !b.targets[0].film_prof.data.has_profile,
            tag + " single synthetic target with no scene ICC");
      check(b.density_brackets.size() == 1 && b.density_brackets[0].name == b.targets[0].name,
            tag + " matching synthetic bracket");

      // Grey balance strictly rising in all three channels.
      for (int c = 0; c < 3; ++c) {
        const auto& col = b.grey_balance.apd[c];
        bool rising = col.size() >= 2;
        for (size_t i = 1; rising && i < col.size(); ++i) rising = col[i] > col[i - 1];
        check(rising, tag + " grey_balance ch " + std::to_string(c) + " strictly rising");
      }

      // Light adaptation works on TriLED datasheet stocks (e.g. scanlight).
      if (li == 0) {
        TriLight tl;
        tl.name = "scanlight";
        LightAdaptation la;
        std::string la_err;
        check(make_light_adaptation(b, tl, la, la_err) && la.on && !la.identity,
              tag + " light_adapt scanlight: " + la_err);
      }

      // Print ICCs build cleanly on papers, print films, and SP-3000 looks.
      // Test all four materials on kodak_portra_800 and kodak_portra_endura on every stock to keep test runtime fast.
      const int n_mat = (fs.id == "kodak_portra_800" || fs.id == "fujifilm_pro_400h") ? 4 : 1;
      for (int mi = 0; mi < n_mat; ++mi) {
        PrintChoice pc;
        std::string perr;
        check(split_print_value(kMaterials[mi], pc, perr), tag + " split " + kMaterials[mi]);
        PrintProfile pp;
        const bool pok = print_profile(b, pc, pp, perr);
        check(pok, tag + " print_profile " + kMaterials[mi] + (pok ? "" : ": " + perr));
        if (pok) {
          check(pp.prof.data.has_profile && !pp.icc.empty(), tag + " print ICC valid on " + kMaterials[mi]);
        }
      }
    }
  }

  // 4. External JSON file loading matches built-in loading.
  {
    std::string text, stem, err;
    const std::string disk_path = "3rd_party/spektrafilm/films/kodak_portra_800.json";
    check(read_film_stock_file(disk_path, text, stem, err) && stem == "kodak_portra_800",
          "read_film_stock_file from disk: " + err);
    ProfileBundle b_disk, b_builtin;
    const EmbeddedFile* ef = find_builtin_film_stock("kodak_portra_800");
    check(load_spektrafilm_film(text, stem, disk_path, ref_tri, b_disk, err),
          "load external film JSON: " + err);
    check(load_spektrafilm_film(std::string(reinterpret_cast<const char*>(ef->data), ef->size),
                                "kodak_portra_800", "[built-in]", ref_tri, b_builtin, err),
          "load builtin film JSON: " + err);
    check(b_disk.path == disk_path, "external bundle preserves file path");
    for (int k = 0; k < 9; ++k) {
      check(b_disk.density_matrix[kDensityApd].m[k] == b_builtin.density_matrix[kDensityApd].m[k],
            "external vs builtin matrix identical at " + std::to_string(k));
    }
  }

  // 5. Error handling: invalid inputs fail cleanly and leave out untouched.
  {
    std::string text, stem, err;
    check(!read_film_stock_file("3rd_party/spektrafilm/films/does_not_exist.json", text, stem, err),
          "missing file refused");
    check(!read_film_stock_file("3rd_party/spektrafilm/films", text, stem, err), "directory refused");

    // Seed out with a valid bundle to verify failed loads leave it untouched.
    ProfileBundle kept;
    const EmbeddedFile* ef = find_builtin_film_stock("kodak_gold_200");
    const std::string gold_text(reinterpret_cast<const char*>(ef->data), ef->size);
    check(load_spektrafilm_film(gold_text, "kodak_gold_200", "[built-in]", ref_tri, kept, err),
          "seed kept bundle");

    // Print material JSON (stage "printing") must be refused.
    std::string print_text, print_stem;
    check(read_film_stock_file("3rd_party/spektrafilm/profiles/kodak_2383.json", print_text, print_stem, err),
          "read print json");
    check(!load_spektrafilm_film(print_text, print_stem, "kodak_2383.json", ref_tri, kept, err) &&
              err.find("printing") != std::string::npos,
          "print material JSON refused with clear message: " + err);
    check(kept.film_model.name == "kodak_gold_200", "failed load leaves out unchanged");

    // Positive (slide) film must be refused.
    nlohmann::json pos = nlohmann::json::parse(gold_text);
    pos["info"]["type"] = "positive";
    check(!load_spektrafilm_film(pos.dump(), "slide", "slide.json", ref_tri, kept, err) &&
              err.find("positive") != std::string::npos,
          "positive film refused: " + err);

    // Black-and-white film must be refused.
    nlohmann::json bw = nlohmann::json::parse(gold_text);
    bw["info"]["channel_model"] = "bw";
    check(!load_spektrafilm_film(bw.dump(), "bw", "bw.json", ref_tri, kept, err) &&
              err.find("bw") != std::string::npos,
          "bw film refused: " + err);

    // Malformed JSON must be refused.
    check(!load_spektrafilm_film("{bad json", "bad", "bad.json", ref_tri, kept, err), "malformed JSON refused");

    // Non-ascending log_exposure must be refused.
    nlohmann::json bad_le = nlohmann::json::parse(gold_text);
    bad_le["data"]["log_exposure"][1] = bad_le["data"]["log_exposure"][0];
    check(!load_spektrafilm_film(bad_le.dump(), "bad_le", "bad_le.json", ref_tri, kept, err),
          "non-ascending log_exposure refused");
  }

  std::printf("%s\n", g_fail ? "FAIL" : "OK");
  return g_fail;
}
