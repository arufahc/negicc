// negicc #531: loading a profile bundle into a ProfileBundle that already holds one gives what a load into a new one
// gives. Before the fix the parser filled the bundle it was given without emptying it: a second load appended to the
// lists (density_brackets and camera_models doubled, the grey balance curve's columns stopped rising and the curve was
// dropped), and a field the second bundle does not give kept the first bundle's value. This test fails there.
//
// Each bundle is loaded fresh, and into an object used before: once by the same bundle, and once by a bundle of the
// other light. Both the built-in bundles (load_embedded_bundle, the parser neg_process uses) and the bundle files
// (load_profile_bundle) are checked, and every field of the two results is compared. A white-light bundle used for an
// SP-3000 look holds the paper matrices that look computed (table_paper); a reload has its own, not yet computed, and
// the look gives on it what it gives on a fresh load.
//
// A load that fails leaves the bundle as it was: a bundle folder whose bundle.json is broken (no targets, read only
// after the bundle's key, light and film model; or JSON cut short), or that does not exist, loaded over a good bundle
// throws, says why, and the good bundle is intact field by field. Before the fix a content error left the bundle
// holding half of the broken bundle (its key, light and density matrices) and no targets.
#include "negicc.h"

#include <unistd.h>

#include <array>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

using namespace negicc;

// The tree's profile bundles, from its root (where make test runs the test).
#define NEGICC_TEST_PROFILES "profiles"

// options.cc's (sidecar.cc links it; nothing here calls it).
std::vector<std::string> result_args(const std::vector<std::string>& argv) { return argv; }

static int g_fail = 0;
static std::string g_case;

static void fail(const std::string& field) {
  std::printf("FAIL %s: %s differs from a fresh load\n", g_case.c_str(), field.c_str());
  g_fail = 1;
}

template <typename T>
static void same(const T& a, const T& b, const std::string& field) {
  if (!(a == b)) fail(field);
}

template <typename T, size_t N>
static void same_arr(const T (&a)[N], const T (&b)[N], const std::string& field) {
  for (size_t i = 0; i < N; ++i) {
    if (!(a[i] == b[i])) {
      fail(field + "[" + std::to_string(i) + "]");
      return;
    }
  }
}

static void same_target(const BundleTarget& a, const BundleTarget& b, const std::string& t) {
  same(a.index, b.index, t + ".index");
  same(a.name, b.name, t + ".name");
  same(a.display_name, b.display_name, t + ".display_name");
  same(a.iso, b.iso, t + ".iso");
  same(a.shutter, b.shutter, t + ".shutter");
  same(a.has_target_ev, b.has_target_ev, t + ".has_target_ev");
  same(a.target_ev, b.target_ev, t + ".target_ev");
  same(a.patches_g, b.patches_g, t + ".patches_g");
  same(a.tgt_min_g, b.tgt_min_g, t + ".tgt_min_g");
  same(a.tgt_max_g, b.tgt_max_g, t + ".tgt_max_g");
  same(a.icc_bytes, b.icc_bytes, t + ".icc_bytes");
  same(a.icc_file, b.icc_file, t + ".icc_file");
  same(a.exposure_s, b.exposure_s, t + ".exposure_s");
  same(a.tonal_capacity_ev, b.tonal_capacity_ev, t + ".tonal_capacity_ev");
  same(a.profcheck_output, b.profcheck_output, t + ".profcheck_output");
  const ParsedFilmProfile &p = a.film_prof, &q = b.film_prof;
  for (int c = 0; c < 3; ++c) {
    same(p.in_trc[c], q.in_trc[c], t + ".film_prof.in_trc");
    same(p.out_trc[c], q.out_trc[c], t + ".film_prof.out_trc");
  }
  same(p.clut, q.clut, t + ".film_prof.clut");
  same(p.data.has_profile, q.data.has_profile, t + ".film_prof.data.has_profile");
  same_arr(p.data.in_trc_size, q.data.in_trc_size, t + ".film_prof.data.in_trc_size");
  same_arr(p.data.out_trc_size, q.data.out_trc_size, t + ".film_prof.data.out_trc_size");
  same(p.data.has_matrix, q.data.has_matrix, t + ".film_prof.data.has_matrix");
  same_arr(p.data.matrix, q.data.matrix, t + ".film_prof.data.matrix");
  same_arr(p.data.offset, q.data.offset, t + ".film_prof.data.offset");
  same_arr(p.data.clut_dim, q.data.clut_dim, t + ".film_prof.data.clut_dim");
  // The pipeline's pointers point into the reloaded bracket's own tables.
  for (int c = 0; c < 3; ++c) {
    if (q.data.in_trc[c] != (q.in_trc[c].empty() ? nullptr : q.in_trc[c].data()) ||
        q.data.out_trc[c] != (q.out_trc[c].empty() ? nullptr : q.out_trc[c].data())) {
      fail(t + ".film_prof.data's curve pointers");
    }
  }
  if (q.data.clut != (q.clut.empty() ? nullptr : q.clut.data())) fail(t + ".film_prof.data.clut pointer");
}

static void same_bundle(const ProfileBundle& a, const ProfileBundle& b) {
  same(a.path, b.path, "path");
  same(a.key, b.key, "key");
  same(a.source_file, b.source_file, "source_file");
  same(a.camera_name, b.camera_name, "camera_name");
  same(a.camera_models, b.camera_models, "camera_models");
  same(a.has_camera_models, b.has_camera_models, "has_camera_models");
  same(a.input_space, b.input_space, "input_space");
  same_arr(a.crosstalk_matrix, b.crosstalk_matrix, "crosstalk_matrix");
  same_arr(a.crosstalk_matrix_d, b.crosstalk_matrix_d, "crosstalk_matrix_d");
  same(a.has_crosstalk, b.has_crosstalk, "has_crosstalk");
  same(a.has_film_base, b.has_film_base, "has_film_base");
  same_arr(a.profile_film_base_rgb, b.profile_film_base_rgb, "profile_film_base_rgb");
  same_arr(a.film_base_avg, b.film_base_avg, "film_base_avg");
  same_arr(a.film_base_avg_d, b.film_base_avg_d, "film_base_avg_d");
  same(a.film_base_shutter, b.film_base_shutter, "film_base_shutter");
  same(a.film_base_iso, b.film_base_iso, "film_base_iso");
  same(a.normalization_target, b.normalization_target, "normalization_target");
  if (a.targets.size() != b.targets.size()) {
    fail("targets (count " + std::to_string(b.targets.size()) + ", fresh " + std::to_string(a.targets.size()) + ")");
  } else {
    for (size_t i = 0; i < a.targets.size(); ++i) {
      same_target(a.targets[i], b.targets[i], "targets[" + std::to_string(i) + "]");
    }
  }
  for (int k = 0; k < kDensityMeasures; ++k) {
    const DensityMatrix &p = a.density_matrix[k], &q = b.density_matrix[k];
    const std::string d = std::string("density_matrix[") + density_measure_name(DensityMeasure(k)) + "]";
    same(p.present, q.present, d + ".present");
    same_arr(p.m, q.m, d + ".m");
    same_arr(p.film_to_measure, q.film_to_measure, d + ".film_to_measure");
    same_arr(p.light_to_film, q.light_to_film, d + ".light_to_film");
    same_arr(p.light_density_factors, q.light_density_factors, d + ".light_density_factors");
    same(p.target_curves, q.target_curves, d + ".target_curves");
  }
  if (a.density_brackets.size() != b.density_brackets.size()) {
    fail("density_brackets (count " + std::to_string(b.density_brackets.size()) + ", fresh " +
         std::to_string(a.density_brackets.size()) + ")");
  } else {
    for (size_t i = 0; i < a.density_brackets.size(); ++i) {
      const DensityBracket &p = a.density_brackets[i], &q = b.density_brackets[i];
      const std::string d = "density_brackets[" + std::to_string(i) + "]";
      same(p.name, q.name, d + ".name");
      same_arr(p.grey_light, q.grey_light, d + ".grey_light");
      same(p.has_slopes, q.has_slopes, d + ".has_slopes");
      same_arr(p.slopes, q.slopes, d + ".slopes");
      same(p.has_tilt, q.has_tilt, d + ".has_tilt");
      same_arr(p.tilt, q.tilt, d + ".tilt");
    }
  }
  same(a.grey_balance.present, b.grey_balance.present, "grey_balance.present");
  same(a.grey_balance.start, b.grey_balance.start, "grey_balance.start");
  same(a.grey_balance.step, b.grey_balance.step, "grey_balance.step");
  for (int c = 0; c < 3; ++c) same(a.grey_balance.apd[c], b.grey_balance.apd[c], "grey_balance.apd");
  same(a.film_model.present, b.film_model.present, "film_model.present");
  same(a.film_model.name, b.film_model.name, "film_model.name");
  for (int c = 0; c < 3; ++c) {
    same(a.film_model.dye[c], b.film_model.dye[c], "film_model.dye");
    same(a.film_model.neutral[c], b.film_model.neutral[c], "film_model.neutral");
  }
  same(a.film_model.base, b.film_model.base, "film_model.base");
  same(a.film_model.log_exposure, b.film_model.log_exposure, "film_model.log_exposure");
  same(a.film_model.measured_to_nm, b.film_model.measured_to_nm, "film_model.measured_to_nm");
  same(a.light_source_json, b.light_source_json, "light_source_json");
  same(a.density_fit_json, b.density_fit_json, "density_fit_json");
}

// The paper matrices table_print_matrices stores with a white-light bundle: none computed yet.
static void paper_not_computed(const ProfileBundle& b) {
  if (!b.table_paper) {
    fail("table_paper (none)");
    return;
  }
  for (int k = 0; k < kDensityMeasures; ++k) {
    if (b.table_paper->present[k] || !b.table_paper->no_matrix[k].empty()) fail("table_paper (already computed)");
  }
}

// An SP-3000 look's APD print matrix on the bundle; false when the look does not load.
static bool look_matrix(const ProfileBundle& b, std::array<double, 9>& m) {
  std::string err;
  PrintMaterial pm;
  if (!load_print_material(PrintChoice{"sp3000_nega_standard", {}}, b, pm, err)) {
    std::printf("FAIL %s: the look does not load: %s\n", g_case.c_str(), err.c_str());
    g_fail = 1;
    return false;
  }
  const PrintMaterial::ToPrint* p = pm.to_print_for(kDensityApd, b.film_model.name);
  if (!p) {
    std::printf("FAIL %s: the look has no APD print matrix\n", g_case.c_str());
    g_fail = 1;
    return false;
  }
  m = p->m;
  return true;
}

using Loader = void (*)(const std::string& key, ProfileBundle& b);

static void load_builtin(const std::string& key, ProfileBundle& b) {
  if (!load_embedded_bundle(key, b)) throw std::runtime_error("no built-in bundle " + key);
}

static void load_file(const std::string& key, ProfileBundle& b) {
  load_profile_bundle(std::string(NEGICC_TEST_PROFILES) + "/" + key, b);
}

static void check(const char* how, Loader load, const std::string& first, const std::string& key) {
  g_case = std::string(how) + " " + key + " after " + first;
  ProfileBundle fresh;
  load(key, fresh);
  ProfileBundle used;
  load(first, used);
  // A white-light bundle used for a look holds the paper matrices it computed.
  std::array<double, 9> unused;
  if (used.input_space == InputSpace::kRec2020Linear) look_matrix(used, unused);
  const std::shared_ptr<TablePaperMatrices> old_paper = used.table_paper;
  load(key, used);
  same_bundle(fresh, used);
  if (used.table_paper == old_paper) fail("table_paper (the first bundle's)");
  paper_not_computed(used);
  std::array<double, 9> mf, mu;
  if (look_matrix(fresh, mf) && look_matrix(used, mu) && mf != mu) fail("the look's APD print matrix");
}

static std::string read_text(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

// Loads the bundle folder `dir` over a good RGB-LED bundle: the load must throw with a message containing `why`, and
// leave the good bundle as a fresh load of it, its table_paper the same object.
static void check_failed_load(const std::string& name, const std::string& dir, const std::string& why) {
  g_case = "file " + name + " over Portra400-A7R4-TriLED";
  ProfileBundle fresh, used;
  load_file("Portra400-A7R4-TriLED", fresh);
  load_file("Portra400-A7R4-TriLED", used);
  const std::shared_ptr<TablePaperMatrices> old_paper = used.table_paper;
  std::string err;
  try {
    load_profile_bundle(dir, used);
  } catch (const std::exception& e) {
    err = e.what();
  }
  if (err.find(why) == std::string::npos) {
    std::printf("FAIL %s: the load did not report \"%s\" (it reported \"%s\")\n", g_case.c_str(), why.c_str(),
                err.c_str());
    g_fail = 1;
  }
  same_bundle(fresh, used);
  if (used.table_paper != old_paper) fail("table_paper (not the bundle's own)");
}

static void check_failed_loads() {
  namespace fs = std::filesystem;
  const fs::path root = fs::temp_directory_path() / ("bundle_reload_test_" + std::to_string(::getpid()));
  const std::string good = std::string(NEGICC_TEST_PROFILES) + "/Portra400-A7R4-D65/bundle.json";
  nlohmann::json j = nlohmann::json::parse(read_text(good));
  j.erase("targets");
  const std::string text = read_text(good);
  const struct {
    const char* name;
    std::string json;
    const char* why;
  } broken[] = {{"no_targets", j.dump(), "has no targets array"},
                {"cut_short", text.substr(0, text.size() / 2), "parse error"}};
  try {
    for (const auto& b : broken) {
      const fs::path dir = root / b.name;
      fs::create_directories(dir);
      std::ofstream(dir / "bundle.json", std::ios::binary) << b.json;
      check_failed_load(b.name, dir.string(), b.why);
    }
    check_failed_load("missing", (root / "missing").string(), "cannot open profile bundle");
  } catch (const std::exception& e) {
    std::printf("FAIL %s: %s\n", g_case.c_str(), e.what());
    g_fail = 1;
  }
  std::error_code ec;
  fs::remove_all(root, ec);
}

static void check_const_bundle_concurrent() {
  g_case = "const ProfileBundle concurrent reads";
  ProfileBundle loaded, fresh;
  load_builtin("Portra400-A7R4-D65", loaded);
  load_builtin("Portra400-A7R4-D65", fresh);
  const ProfileBundle& shared = loaded;
  constexpr int kThreads = 4;
  std::array<std::array<double, 9>, kThreads> mats{};
  std::array<ParsedFilmProfile, kThreads> profs;
  std::array<bool, kThreads> ok{};
  std::vector<std::thread> workers;
  workers.reserve(kThreads);
  for (int i = 0; i < kThreads; ++i) {
    workers.emplace_back([&, i]() {
      const bool m_ok = look_matrix(shared, mats[i]);
      const bool p_ok = scene_profile_at(shared, 3.4, profs[i]);
      ok[i] = m_ok && p_ok;
    });
  }
  for (auto& w : workers) w.join();
  for (int i = 0; i < kThreads; ++i) {
    if (!ok[i]) {
      fail("concurrent read failed on thread " + std::to_string(i));
      return;
    }
    if (i > 0) {
      if (mats[i] != mats[0]) fail("concurrent look_matrix mismatch");
      if (profs[i].clut != profs[0].clut) fail("concurrent scene_profile_at mismatch");
    }
  }
  same_bundle(fresh, shared);
}

int main() {
  const std::string wl = "Portra400-A7R4-D65", tri = "Portra400-A7R4-TriLED";
  for (auto [how, load] : {std::pair<const char*, Loader>{"built-in", load_builtin}, {"file", load_file}}) {
    try {
      check(how, load, wl, wl);
      check(how, load, tri, tri);
      check(how, load, tri, wl);
      check(how, load, wl, tri);
      check(how, load, "Portra160-A7R4-D65", wl);
    } catch (const std::exception& e) {
      std::printf("FAIL %s: %s\n", g_case.c_str(), e.what());
      g_fail = 1;
    }
  }
  check_failed_loads();
  check_const_bundle_concurrent();
  if (!g_fail) std::printf("bundle_reload_test: all assertions passed.\n");
  return g_fail;
}
