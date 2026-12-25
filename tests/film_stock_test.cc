// negicc #643: built-in datasheet colour negative film stocks, stem-first lookup, numerical neutrality, and CLI checks
// (src/print/film_stock.{h,cc}, src/print/grey_balance.{h,cc}, src/cli/options.cc).

#include "cli/options.h"
#include "negicc.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <initializer_list>
#include <set>
#include <string>
#include <vector>

using namespace negicc;

namespace {

int g_fail = 0;

void check(bool ok, const std::string& what) {
  if (!ok) {
    std::printf("FAIL %s\n", what.c_str());
    g_fail = 1;
  }
}

void xyz_d50_to_lab(const double xyz[3], double lab[3]) {
  auto f = [](double t) { return t > kLabEpsilon ? std::cbrt(t) : (kLabKappa * t + 16.0) / 116.0; };
  const double fx = f(xyz[0] / kPcsWhite[0]);
  const double fy = f(xyz[1] / kPcsWhite[1]);
  const double fz = f(xyz[2] / kPcsWhite[2]);
  lab[0] = 116.0 * fy - 16.0;
  lab[1] = 500.0 * (fx - fy);
  lab[2] = 200.0 * (fy - fz);
}

double max_neutral_ramp_chroma(const ProfileBundle& b, const PrintProfile& pp) {
  std::vector<double> resp[3];
  std::string err;
  if (b.input_space == InputSpace::kRec2020Linear) {
    d65_rec2020_response(resp);
  } else if (!bundle_led_spectra(b.light_source_json, resp, err)) {
    return 1e9;
  }
  int end = kSpectralSamples;
  while (end > 0 && kSpectralFirstNm + kSpectralStepNm * (double)(end - 1) > b.film_model.measured_to_nm) --end;
  double base_t[3] = {0, 0, 0};
  for (int c = 0; c < 3; ++c) {
    for (int w = 0; w < end; ++w) base_t[c] += std::pow(10.0, -b.film_model.base[(size_t)w]) * resp[c][(size_t)w];
  }
  PrintProfile copy = pp;
  copy.continuum.set_curves_at(synthetic_mid_apd(b), copy.prof, nullptr);
  const double n0 = b.normalization_target / 65535.0;
  double max_c = 0.0;
  for (size_t i = 0; i < b.film_model.log_exposure.size(); ++i) {
    const double le = b.film_model.log_exposure[i];
    if (le < -1.5 || le > 1.5) continue;
    double d[3];
    bool ok = true;
    for (int c = 0; c < 3; ++c) {
      double t = 0.0;
      for (int w = 0; w < end; ++w) {
        const double dd = b.film_model.neutral[0][i] * b.film_model.dye[0][(size_t)w] +
                          b.film_model.neutral[1][i] * b.film_model.dye[1][(size_t)w] +
                          b.film_model.neutral[2][i] * b.film_model.dye[2][(size_t)w] +
                          b.film_model.base[(size_t)w];
        t += std::pow(10.0, -dd) * resp[c][(size_t)w];
      }
      if (!(t > 0.0)) {
        ok = false;
        break;
      }
      d[c] = -std::log10(t / base_t[c]);
    }
    if (!ok) continue;
    const Rgb film = apply_knee(
        {(float)(n0 * std::pow(10.0, -d[0])), (float)(n0 * std::pow(10.0, -d[1])), (float)(n0 * std::pow(10.0, -d[2]))},
        kKnee);
    const Rgb pcs = apply_profile(copy.prof.data, film);
    const double xyz[3] = {pcs.r, pcs.g, pcs.b};
    double lab[3];
    xyz_d50_to_lab(xyz, lab);
    if (lab[0] >= 5.0 && lab[0] <= 95.0) {
      max_c = std::max(max_c, std::hypot(lab[1], lab[2]));
    }
  }
  return max_c;
}

int parse_cli(std::initializer_list<const char*> args, Options& o, const char* output = "out.tif",
              const char* input = "in.tif") {
  static std::vector<std::vector<std::string>> keep;
  keep.emplace_back();
  auto& a = keep.back();
  a.push_back("neg_process");
  for (const char* s : args) a.push_back(s);
  a.insert(a.end(), {"-o", output, input});
  static std::vector<std::vector<char*>> keep_argv;
  keep_argv.emplace_back();
  for (std::string& s : a) keep_argv.back().push_back(s.data());
  o = Options();
  return parse_options((int)a.size(), keep_argv.back().data(), o);
}

}  // namespace

int main() {
  // 1. Built-in film stock discovery: 13 unique stem ids, sorted, case-insensitive stem lookup.
  const std::vector<BuiltinFilmStock> stocks = builtin_film_stocks();
  check(stocks.size() == 13, "expected 13 built-in datasheet film stocks, got " + std::to_string(stocks.size()));
  std::set<std::string> ids;
  for (const BuiltinFilmStock& fs : stocks) {
    check(!fs.id.empty() && !fs.name.empty() && !fs.embedded_name.empty(), "non-empty metadata for " + fs.id);
    check(ids.insert(fs.id).second, "unique stem id " + fs.id);
  }
  std::string canon;
  check(find_builtin_film_stock("KODAK_PORTRA_800", &canon) != nullptr && canon == "kodak_portra_800",
        "case-insensitive stem lookup for kodak_portra_800");
  check(find_builtin_film_stock("kodak_portra_800_push2", &canon) != nullptr && canon == "kodak_portra_800_push2",
        "stem lookup for kodak_portra_800_push2");
  check(find_builtin_film_stock("no_such_stock") == nullptr, "unknown stock returns null");

  // 2. Load reference TriLED and D65 donor bundles.
  ProfileBundle ref_tri, ref_d65;
  check(load_embedded_bundle("Portra400-A7R4-TriLED", ref_tri), "load Portra400-A7R4-TriLED");
  check(load_embedded_bundle("Portra400-A7R4-D65", ref_d65), "load Portra400-A7R4-D65");

  // 3. Full synthesis + bracketless invariants + donor-scaled base + light_adapt + neutral-ramp C* across all 13.
  for (const BuiltinFilmStock& fs : stocks) {
    const EmbeddedFile* ef = find_builtin_film_stock(fs.id);
    check(ef != nullptr, "find_builtin_film_stock " + fs.id);
    if (!ef) continue;
    const std::string text(reinterpret_cast<const char*>(ef->data), ef->size);
    const std::string src = std::string("[built-in] ") + ef->name;

    for (int li = 0; li < 2; ++li) {
      const ProfileBundle& ref = li == 0 ? ref_d65 : ref_tri;
      const std::string tag = fs.id + (li == 0 ? "-d65" : "-tri");
      ProfileBundle b;
      std::string err;
      const bool ok = load_spektrafilm_film(text, fs.id, src, ref, b, err);
      check(ok, "load_spektrafilm_film " + tag + (ok ? "" : ": " + err));
      if (!ok) continue;

      check(!b.has_scene_profiles && !b.has_standard_density, tag + " print-only flags");
      check(!b.has_film_base && b.has_film_base_colour(), tag + " synthetic donor-scaled film base colour");
      check(b.donor_bundle_key == ref.key, tag + " donor_bundle_key recorded");
      check(b.targets.empty() && b.density_brackets.empty(), tag + " truly bracketless (targets/brackets empty)");
      check(b.grey_balance.present && b.grey_balance.synthesized, tag + " grey_balance synthesised");
      check(b.density_matrix[kDensityApd].present && !b.density_matrix[kDensityStatusM].present &&
                !b.density_matrix[kDensityRp180].present,
            tag + " synthetic print-balance matrix only");

      for (int c = 0; c < 3; ++c) {
        const auto& col = b.grey_balance.apd[c];
        bool rising = col.size() == 501;
        for (size_t i = 1; rising && i < col.size(); ++i) rising = std::isfinite(col[i]) && col[i] > col[i - 1];
        check(rising, tag + " grey_balance ch " + std::to_string(c) + " strictly rising");
      }

      // Verify light_adapt works on every TriLED datasheet stock.
      if (li == 1) {
        TriLight tl;
        tl.name = "scanlight";
        LightAdaptation la;
        std::string la_err;
        check(make_light_adaptation(b, tl, la, la_err) && la.on && !la.identity,
              tag + " light_adapt scanlight: " + la_err);
      }

      // Check neutral-ramp chroma on kodak_portra_endura for every D65 stock, plus TriLED + 2383 + SP-3000 on
      // representative Kodak & Fujifilm stocks to keep ASan runtime concise.
      const bool rep = (fs.id == "kodak_portra_800" || fs.id == "fujifilm_pro_400h" || fs.id == "kodak_vision3_500t");
      if (li == 0 || rep) {
        PrintProfile pp;
        check(print_profile(b, PrintChoice{"kodak_portra_endura", {}}, pp, err),
              tag + " kodak_portra_endura: " + err);
        check(pp.neutral && pp.neutral->not_held.empty(), tag + " Endura neutral greys held");
        const double c_max = max_neutral_ramp_chroma(b, pp);
        check(c_max <= 3.0, tag + " Endura neutral ramp C* <= 3.0 (got " + std::to_string(c_max) + ")");
      }
      if (rep && li == 0) {
        for (const char* mat : {"kodak_2383", "fujifilm_eterna_cp_3513di", "sp3000_nega_standard"}) {
          PrintProfile pp;
          check(print_profile(b, PrintChoice{mat, {}}, pp, err), tag + " " + mat + ": " + err);
          if (std::string(mat) != "sp3000_nega_standard") {
            const double c_max = max_neutral_ramp_chroma(b, pp);
            check(c_max <= 1.2, tag + " " + mat + " neutral ramp C* <= 1.2 (got " + std::to_string(c_max) + ")");
          }
        }
      }
    }
  }

  // 4. External JSON file matches built-in synthesis identically.
  {
    std::string text, stem, err;
    check(read_film_stock_file("3rd_party/spektrafilm/films/kodak_portra_800.json", text, stem, err),
          "read_film_stock_file kodak_portra_800.json: " + err);
    check(stem == "kodak_portra_800", "file stem extracted");
    ProfileBundle from_file, from_builtin;
    const EmbeddedFile* ef = find_builtin_film_stock("kodak_portra_800");
    check(ef != nullptr, "find built-in kodak_portra_800");
    if (ef) {
      const std::string btext(reinterpret_cast<const char*>(ef->data), ef->size);
      check(load_spektrafilm_film(text, stem, "disk", ref_d65, from_file, err), "load from file: " + err);
      check(load_spektrafilm_film(btext, "kodak_portra_800", "builtin", ref_d65, from_builtin, err),
            "load from builtin: " + err);
      for (int c = 0; c < 3; ++c) {
        check(from_file.grey_balance.apd[c] == from_builtin.grey_balance.apd[c],
              "file vs builtin grey_balance identical ch " + std::to_string(c));
      }
    }
  }

  // 5. CLI parsing and refusal checks for built-in datasheet stocks.
  {
    Options o;
    check(parse_cli({"--film_stock", "kodak_portra_800", "--light_source", "d65", "-P", "srgb"}, o) == 0,
          "CLI accepts built-in kodak_portra_800 with -P srgb");
    check(parse_cli({"--film_stock", "KODAK_VISION3_250D", "--light_source", "tri", "-P", "srgb"}, o) == 0,
          "CLI accepts case-insensitive built-in kodak_vision3_250d");
    check(parse_cli({"--film_stock", "kodak_portra_800", "--light_source", "d65", "--target", "0", "-P", "srgb"}, o) ==
              1,
          "CLI refuses --target with built-in datasheet stock");
    check(parse_cli({"--film_stock", "kodak_portra_800", "--light_source", "d65", "-E", "1.1", "-P", "srgb"}, o) == 1,
          "CLI refuses -E with built-in datasheet stock");
    check(parse_cli({"--film_stock", "kodak_portra_800", "--light_source", "d65", "--gain_g", "1.05", "-P", "srgb"},
                    o) == 1,
          "CLI refuses --gain_g with built-in datasheet stock");
    check(parse_cli({"--film_stock", "kodak_portra_800", "--light_source", "d65", "--tone_stage", "on", "-P", "srgb"},
                    o) == 1,
          "CLI refuses --tone_stage on with built-in datasheet stock");
  }

  if (g_fail) return 1;
  std::printf("PASS film_stock_test\n");
  return 0;
}
