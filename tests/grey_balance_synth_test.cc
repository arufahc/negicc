// Generic grey-balance curve synthesis, bracketless printing, no-JSON generic C-41 fallback, and spektrafilm film
// stock parser/CLI tests (src/print/grey_balance.{h,cc}, src/print/print_icc.cc, src/print/print_clf.cc,
// src/cli/options.cc, src/output/sidecar.cc).

#include "cli/options.h"
#include "cli/pipeline.h"
#include "negicc.h"
#include "output/sidecar.h"

#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

using namespace negicc;
namespace fs = std::filesystem;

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

// Evaluates neutral ramp chroma (max C* for L* in [5, 95]) of a print profile on the bundle's own film_model neutral
// dye scale under its scanning light.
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
  const double a_mid = synthetic_mid_apd(b);
  copy.continuum.set_curves_at(a_mid, copy.prof, nullptr);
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

// Builds a minimal valid spektrafilm colour negative JSON document derived from an embedded bundle's film_model
// (with distinct 5 nm wavelength grid, leading/trailing nulls, and adjustable properties for edge-case testing).
nlohmann::json make_synthetic_spektrafilm_json(const FilmModel& fm) {
  nlohmann::json j;
  j["info"] = {
      {"stock", "synth_c41_test"},
      {"name", "Synthetic C-41 Test"},
      {"stage", "filming"},
      {"type", "negative"},
      {"channel_model", "color"},
  };
  std::vector<double> w;
  nlohmann::json bd = nlohmann::json::array();
  nlohmann::json cd = nlohmann::json::array();
  for (int nm = 380; nm <= 780; nm += 5) {
    w.push_back((double)nm);
    const int idx = nm - (int)kSpectralFirstNm;
    if (nm < 405 || nm > 695) {
      bd.push_back(nullptr);
      cd.push_back({nullptr, nullptr, nullptr});
    } else {
      bd.push_back(fm.base[(size_t)idx]);
      cd.push_back({fm.dye[0][(size_t)idx], fm.dye[1][(size_t)idx], fm.dye[2][(size_t)idx]});
    }
  }
  nlohmann::json dc = nlohmann::json::array();
  for (size_t i = 0; i < fm.log_exposure.size(); ++i) {
    dc.push_back({fm.neutral[0][i], fm.neutral[1][i], fm.neutral[2][i]});
  }
  j["data"] = {
      {"wavelengths", w},
      {"base_density", bd},
      {"channel_density", cd},
      {"log_exposure", fm.log_exposure},
      {"density_curves", dc},
  };
  return j;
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
  // 1. Numeric verification of d65_rec2020_response: neutral D65 white reads 1 : 1 : 1.
  {
    std::vector<double> resp[3];
    d65_rec2020_response(resp);
    double sum[3] = {0, 0, 0};
    for (int c = 0; c < 3; ++c) {
      check(resp[c].size() == (size_t)kSpectralSamples, "d65_rec2020_response length");
      for (double v : resp[c]) {
        check(std::isfinite(v), "d65_rec2020_response finite");
        sum[c] += v;
      }
    }
    check(sum[0] > 0.0 && sum[1] > 0.0 && sum[2] > 0.0, "d65_rec2020_response positive sums");
    check(std::fabs(sum[1] / sum[0] - 1.0) < 1e-3 && std::fabs(sum[2] / sum[0] - 1.0) < 1e-3,
          "d65_rec2020_response bare D65 neutrality");
  }

  // 2. Hold-out synthesis across all 6 built-in bundles (Portra400, Portra160, Ektar100 x D65, TriLED).
  ProfileBundle ref_d65, ref_tri;
  check(load_embedded_bundle("Portra400-A7R4-D65", ref_d65), "load Portra400-A7R4-D65");
  check(load_embedded_bundle("Portra400-A7R4-TriLED", ref_tri), "load Portra400-A7R4-TriLED");

  const char* keys[] = {
      "Portra400-A7R4-D65", "Portra400-A7R4-TriLED", "Portra160-A7R4-D65",
      "Portra160-A7R4-TriLED", "Ektar100-A7R4-D65", "Ektar100-A7R4-TriLED",
  };
  for (const char* key : keys) {
    ProfileBundle meas;
    check(load_embedded_bundle(key, meas), std::string("load ") + key);
    check(meas.grey_balance.present && !meas.grey_balance.synthesized,
          std::string(key) + ": measured grey_balance has synthesized == false");

    // 2a. Hold out measured grey_balance_curves alone (keeping measured density_matrix[kDensityApd]).
    ProfileBundle ho = meas;
    ho.grey_balance = GreyBalanceCurves{};
    std::string err;
    const auto t0 = std::chrono::steady_clock::now();
    check(synthesize_bundle_grey_balance(ho, err), std::string(key) + ": holdout synthesis: " + err);
    const double synth_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("%s: holdout grey_balance synthesis %.1f ms\n", key, synth_ms);
    check(ho.grey_balance.present && ho.grey_balance.synthesized, std::string(key) + ": synthesized flag set");
    check(ho.grey_balance.start == -0.5 && ho.grey_balance.step == 0.01 && ho.grey_balance.apd[0].size() == 501,
          std::string(key) + ": grid matches [-0.50, +4.50] step 0.01");
    for (int c = 0; c < 3; ++c) {
      bool rising = true;
      for (size_t i = 1; i < ho.grey_balance.apd[c].size(); ++i) {
        if (!(ho.grey_balance.apd[c][i] > ho.grey_balance.apd[c][i - 1]) || !std::isfinite(ho.grey_balance.apd[c][i])) {
          rising = false;
          break;
        }
      }
      check(rising, std::string(key) + ": ch " + std::to_string(c) + " strictly rising");
    }

    // Compare crossover drift (G-R and B-R change from A=0.2 to A=1.3) between held-out and measured IT8 curves.
    double dl_m_lo[3], dl_m_hi[3], dl_s_lo[3], dl_s_hi[3];
    curve_grey_at(meas, 0.2, dl_m_lo);
    curve_grey_at(meas, 1.3, dl_m_hi);
    curve_grey_at(ho, 0.2, dl_s_lo);
    curve_grey_at(ho, 1.3, dl_s_hi);
    const double gr_drift = std::fabs(((dl_s_hi[1] - dl_s_hi[0]) - (dl_s_lo[1] - dl_s_lo[0])) -
                                      ((dl_m_hi[1] - dl_m_hi[0]) - (dl_m_lo[1] - dl_m_lo[0])));
    const double br_drift = std::fabs(((dl_s_hi[2] - dl_s_hi[0]) - (dl_s_lo[2] - dl_s_lo[0])) -
                                      ((dl_m_hi[2] - dl_m_hi[0]) - (dl_m_lo[2] - dl_m_lo[0])));
    const bool is_ektar = std::string(key).find("Ektar") != std::string::npos;
    check(gr_drift < (is_ektar ? 0.14 : 0.05),
          std::string(key) + ": G-R crossover drift bounded (got " + std::to_string(gr_drift) + ")");
    check(br_drift < (is_ektar ? 0.17 : 0.10),
          std::string(key) + ": B-R crossover drift bounded (got " + std::to_string(br_drift) + ")");

    // 2b. Full bracketless unprofiled synthesis (no IT8 curves, no brackets, no measured APD matrix).
    const ProfileBundle& donor = meas.input_space == InputSpace::kRec2020Linear ? ref_d65 : ref_tri;
    ProfileBundle syn;
    check(make_unprofiled_film_bundle(meas.film_model, meas.film_model.name, "[test]", donor, syn, err),
          std::string(key) + ": make_unprofiled_film_bundle: " + err);
    check(!syn.has_scene_profiles && !syn.has_standard_density && syn.targets.empty() && syn.density_brackets.empty(),
          std::string(key) + ": unprofiled bundle is bracketless and print-only");
    check(syn.donor_bundle_key == donor.key, std::string(key) + ": donor_bundle_key recorded");
    check(!syn.has_film_base && syn.has_film_base_colour(), std::string(key) + ": has_film_base_colour without capture");

    // Verify donor-scaled film base ratio on TriLED and D65 (Portra400 exact; Portra160/Ektar100 within 30%).
    for (int c = 1; c < 3; ++c) {
      const double meas_ratio = meas.film_base_avg_d[c] / meas.film_base_avg_d[0];
      const double syn_ratio = syn.film_base_avg_d[c] / syn.film_base_avg_d[0];
      const double rel_err = std::fabs(syn_ratio - meas_ratio) / meas_ratio;
      const bool same_as_donor = std::string(key).find("Portra400") != std::string::npos;
      check(rel_err < (same_as_donor ? 1e-6 : 0.30),
            std::string(key) + ": donor-scaled base ch" + std::to_string(c) + " ratio close to measured");
    }

    // Print profile and neutral ramp checks on bracketless bundle (Endura on all 6, plus 2383 on Portra400).
    const bool extra_mats = std::string(key).find("Portra400") != std::string::npos;
    std::vector<const char*> mats = {"kodak_portra_endura"};
    if (extra_mats) mats.push_back("kodak_2383");
    for (const char* mat_id : mats) {
      PrintProfile pp;
      check(print_profile(syn, PrintChoice{mat_id, {}}, pp, err),
            std::string(key) + " on " + mat_id + ": bracketless print_profile: " + err);
      check(pp.continuum.a_mid.empty() && pp.continuum.tilt.empty(),
            std::string(key) + " on " + mat_id + ": bracketless continuum has empty a_mid/tilt");
      check(pp.neutral && pp.neutral->not_held.empty(),
            std::string(key) + " on " + mat_id + ": neutral greys held");
      const double max_c = max_neutral_ramp_chroma(syn, pp);
      const double tol = std::string(mat_id) == "kodak_2383" ? 0.6 : 2.8;
      check(max_c <= tol, std::string(key) + " on " + mat_id + ": neutral ramp C* <= " + std::to_string(tol) +
                              " (got " + std::to_string(max_c) + ")");
    }

    // Bracketless CLF (frame_print on all 6, plus 45^3 print_clf_nodes on Portra400).
    {
      PrintMaterial pm;
      check(load_print_material(PrintChoice{"kodak_portra_endura", {}}, syn, pm, err),
            std::string(key) + ": load_print_material for CLF: " + err);
      DensityRecord rec;
      rec.bundle = &syn;
      rec.matrix = &syn.density_matrix[kDensityApd];
      rec.measure = kDensityApd;
      FramePrint fp;
      check(frame_print(rec, pm, fp, err), std::string(key) + ": bracketless frame_print: " + err);
      check(fp.from_curve && fp.bracket.empty(), std::string(key) + ": bracketless CLF from_curve");
      for (int c = 0; c < 3; ++c) {
        check(std::isfinite(fp.grey[c]) && std::isfinite(fp.slopes[c]) && fp.slopes[c] > 0.0,
              std::string(key) + ": bracketless CLF finite grey/slopes");
      }
      if (extra_mats) {
        const std::string clf = print_clf_nodes(pm);
        check(!clf.empty() && clf.find("<LUT3D") != std::string::npos, std::string(key) + ": print_clf_nodes non-empty");
      }
    }
  }

  // 3. Spectral cutoff (measured_to_nm) and flat toe / shoulder rollover handling.
  {
    FilmModel fm = ref_d65.film_model;
    fm.measured_to_nm = 670.0;
    // Inject huge negative dye densities above 670 nm (10^+50 if integrated): synthesis must treat > measured_to_nm
    // as opaque.
    for (int i = 0; i < kSpectralSamples; ++i) {
      if (kSpectralFirstNm + i > 670.0) {
        fm.base[(size_t)i] = 9.9;
        for (int c = 0; c < 3; ++c) fm.dye[c][(size_t)i] = -50.0;
      }
    }
    // Add a flat toe at the bottom and a slight non-monotonic rollover at the shoulder.
    const size_t n = fm.log_exposure.size();
    for (int c = 0; c < 3; ++c) {
      fm.neutral[c][0] = fm.neutral[c][1] = fm.neutral[c][2];
      fm.neutral[c][n - 1] = fm.neutral[c][n - 2] - 0.005;
    }
    std::vector<double> resp[3];
    d65_rec2020_response(resp);
    DensityMatrix dm;
    GreyBalanceCurves gb;
    std::string err;
    check(synthesize_apd_density_matrix(fm, resp, dm, err), "cutoff+toe+shoulder: APD matrix: " + err);
    check(synthesize_grey_balance_curves(fm, resp, dm.film_to_measure, gb, err),
          "cutoff+toe+shoulder: grey balance: " + err);
    check(gb.present && gb.synthesized && gb.apd[0].size() == 501, "cutoff+toe+shoulder: valid grid");
    for (int c = 0; c < 3; ++c) {
      for (size_t i = 1; i < gb.apd[c].size(); ++i) {
        check(gb.apd[c][i] > gb.apd[c][i - 1] && std::isfinite(gb.apd[c][i]), "cutoff+toe+shoulder: strictly rising");
      }
    }
  }

  // 3b. Unbounded measured_to_nm (+INFINITY, when a bundle omits density_matrices.fit.film_data_measured_nm) reads the
  // full 380-780 nm grid identically to 780 nm across all four synthesis entry points; NaN, -INFINITY, and < 381 nm
  // remain refused.
  {
    ProfileBundle base_p160;
    check(load_embedded_bundle("Portra160-A7R4-D65", base_p160), "load Portra160-A7R4-D65 for unbounded test");

    auto clear_synthesised_fields = [](ProfileBundle& b) {
      b.density_matrix[kDensityApd] = DensityMatrix{};
      b.grey_balance = GreyBalanceCurves{};
      b.has_film_base = false;
      for (int c = 0; c < 3; ++c) {
        b.film_base_avg_d[c] = 0.0;
        b.film_base_avg[c] = 0.0f;
        b.profile_film_base_rgb[c] = 1;
      }
    };

    ProfileBundle inf_b = base_p160;
    clear_synthesised_fields(inf_b);
    inf_b.film_model.measured_to_nm = INFINITY;

    ProfileBundle full_b = base_p160;
    clear_synthesised_fields(full_b);
    full_b.film_model.measured_to_nm = 780.0;

    ProfileBundle inf_donor = base_p160;
    inf_donor.film_model.measured_to_nm = INFINITY;
    ProfileBundle full_donor = base_p160;
    full_donor.film_model.measured_to_nm = 780.0;

    std::string err;
    check(synthesize_bundle_grey_balance(inf_b, err, &inf_donor), "unbounded measured_to_nm (+INF) synthesis: " + err);
    check(synthesize_bundle_grey_balance(full_b, err, &full_donor), "780 nm measured_to_nm synthesis: " + err);
    check(inf_b.density_matrix[kDensityApd].present && inf_b.grey_balance.present && inf_b.grey_balance.synthesized &&
              inf_b.has_film_base_colour(),
          "unbounded synthesis populates APD matrix, grey_balance, and film_base colour");
    bool exact_match = true;
    for (int k = 0; k < 9; ++k) {
      if (inf_b.density_matrix[kDensityApd].m[k] != full_b.density_matrix[kDensityApd].m[k]) exact_match = false;
    }
    for (int c = 0; c < 3; ++c) {
      if (inf_b.grey_balance.apd[c] != full_b.grey_balance.apd[c]) exact_match = false;
      if (inf_b.film_base_avg_d[c] != full_b.film_base_avg_d[c]) exact_match = false;
    }
    check(exact_match, "unbounded measured_to_nm (+INF) matches 780 nm bit-for-bit across all synthesis outputs");

    // A donor with NaN measured_to_nm must not integrate across the grid: falls back to normalized transmittance.
    {
      std::vector<double> resp[3];
      d65_rec2020_response(resp);
      ProfileBundle nan_donor = base_p160;
      nan_donor.film_model.measured_to_nm = NAN;
      double avg_nan_d[3] = {}, avg_none_d[3] = {};
      float avg_nan_f[3] = {}, avg_none_f[3] = {};
      int rgb_nan[3] = {}, rgb_none[3] = {};
      check(synthesize_film_base_colour(inf_b.film_model, resp, &nan_donor, avg_nan_d, avg_nan_f, rgb_nan, err),
            "synthesize_film_base_colour ignores NaN-range donor cleanly: " + err);
      check(synthesize_film_base_colour(inf_b.film_model, resp, nullptr, avg_none_d, avg_none_f, rgb_none, err),
            "synthesize_film_base_colour without donor: " + err);
      check(avg_nan_d[0] == avg_none_d[0] && avg_nan_d[1] == avg_none_d[1] && avg_nan_d[2] == avg_none_d[2],
            "NaN-range donor falls back identically to no donor");
    }

    PrintProfile pp;
    check(print_profile(inf_b, PrintChoice{"kodak_portra_endura", {}}, pp, err),
          "print_profile on unbounded-range synthesised bundle: " + err);

    for (const double bad_nm : {380.5, 380.0, 379.0, -(double)INFINITY, (double)NAN}) {
      ProfileBundle bad_b = base_p160;
      bad_b.grey_balance = GreyBalanceCurves{};
      bad_b.film_model.measured_to_nm = bad_nm;
      std::string bad_err;
      const bool ok = synthesize_bundle_grey_balance(bad_b, bad_err);
      check(!ok && bad_err.find("no measured wavelengths above 380 nm") != std::string::npos,
            "invalid measured_to_nm refused with expected reason (" + std::to_string(bad_nm) + "): " + bad_err);
      check(!bad_b.grey_balance.present, "failed synthesis leaves bundle unchanged");
    }

    // End-to-end on-disk bundle.json with both grey_balance_curves and film_data_measured_nm removed.
    const fs::path src_dir = "profiles/Portra160-A7R4-D65";
    check(fs::exists(src_dir / "bundle.json"), "on-disk Portra160-A7R4-D65 fixture exists");
    {
      const fs::path tmp_bundle =
          fs::temp_directory_path() / ("grey_balance_no_range_" + std::to_string(::getpid()));
      std::error_code ec;
      fs::remove_all(tmp_bundle, ec);
      fs::copy(src_dir, tmp_bundle, fs::copy_options::recursive, ec);
      check(!ec, "copy Portra160-A7R4-D65 fixture to temp dir");
      const fs::path json_path = tmp_bundle / "bundle.json";
      nlohmann::json j;
      {
        std::ifstream ifs(json_path);
        ifs >> j;
      }
      j["density_matrices"].erase("grey_balance_curves");
      j["density_matrices"]["fit"].erase("film_data_measured_nm");
      {
        std::ofstream ofs(json_path);
        ofs << j.dump();
      }
      ProfileBundle disk_b;
      load_profile_bundle(json_path.string(), disk_b);
      check(disk_b.film_model.present && !disk_b.grey_balance.present,
            "on-disk bundle without curves/range loads film_model without grey_balance");
      check(std::isinf(disk_b.film_model.measured_to_nm) && disk_b.film_model.measured_to_nm > 0.0,
            "on-disk bundle without film_data_measured_nm defaults measured_to_nm to +INFINITY");
      std::string disk_err;
      check(synthesize_bundle_grey_balance(disk_b, disk_err),
            "on-disk bundle without curves/range synthesises grey_balance: " + disk_err);
      PrintProfile disk_pp;
      check(print_profile(disk_b, PrintChoice{"kodak_portra_endura", {}}, disk_pp, disk_err),
            "on-disk bundle without curves/range builds print_profile: " + disk_err);
      fs::remove_all(tmp_bundle, ec);
    }
  }

  // 4. Generic C-41 no-JSON fallback.
  {
    check(is_generic_c41_stock("c41") && is_generic_c41_stock("C41") && is_generic_c41_stock("generic_c41") &&
              is_generic_c41_stock("GENERIC_C41") && !is_generic_c41_stock("portra400"),
          "is_generic_c41_stock matching");
    for (const ProfileBundle* ref : {&ref_d65, &ref_tri}) {
      ProfileBundle c41;
      std::string err;
      check(make_generic_c41_bundle(*ref, c41, err), "make_generic_c41_bundle(" + ref->key + "): " + err);
      check(!c41.has_scene_profiles && !c41.has_standard_density && c41.targets.empty() &&
                c41.donor_bundle_key == ref->key && c41.grey_balance.synthesized,
            "generic C-41 flags (" + ref->key + ")");
      PrintProfile pp;
      check(print_profile(c41, PrintChoice{"kodak_portra_endura", {}}, pp, err),
            "generic C-41 print_profile (" + ref->key + "): " + err);
    }
  }

  // 5. Robustness & malformed spektrafilm JSON cases (both D65 and TriLED).
  {
    const nlohmann::json good = make_synthetic_spektrafilm_json(ref_d65.film_model);
    std::string err;
    ProfileBundle ok_d65, ok_tri;
    check(load_spektrafilm_film(good.dump(), "synth", "synth.json", ref_d65, ok_d65, err),
          "load synthetic JSON (D65): " + err);
    check(load_spektrafilm_film(good.dump(), "synth", "synth.json", ref_tri, ok_tri, err),
          "load synthetic JSON (TriLED): " + err);

    // Non-UTF-8 stem with missing info.stock must NEVER throw and must emit valid JSON in density_fit_json.
    {
      nlohmann::json no_stock = good;
      no_stock["info"].erase("stock");
      ProfileBundle b;
      bool threw = false;
      bool loaded = false;
      try {
        loaded = load_spektrafilm_film(no_stock.dump(), std::string("bad\xff\xfe_name"), "bad.json", ref_d65, b, err);
      } catch (...) {
        threw = true;
      }
      check(!threw && loaded, "non-UTF-8 stem does not throw and loads cleanly");
      check(!nlohmann::json::parse(b.density_fit_json, nullptr, false).is_discarded(),
            "non-UTF-8 stem yields valid density_fit_json");
    }

    // Interior null in base_density and channel_density must be refused.
    {
      nlohmann::json gap_base = good;
      gap_base["data"]["base_density"][20] = nullptr;
      ProfileBundle kept = ok_d65;
      check(!load_spektrafilm_film(gap_base.dump(), "gap", "gap.json", ref_d65, kept, err),
            "interior null in base_density refused");
      check(kept.key == ok_d65.key, "failed load leaves out unchanged");

      nlohmann::json gap_dye = good;
      gap_dye["data"]["channel_density"][20][1] = nullptr;
      check(!load_spektrafilm_film(gap_dye.dump(), "gap", "gap.json", ref_tri, kept, err),
            "interior null in channel_density refused");
    }

    // Negative base_density (-50), three identical dye columns, and non-monotonic sawtooth curves must be refused
    // under BOTH D65 and TriLED.
    {
      nlohmann::json neg_base = good;
      for (auto& v : neg_base["data"]["base_density"]) {
        if (v.is_number()) v = -50.0;
      }
      ProfileBundle b;
      check(!load_spektrafilm_film(neg_base.dump(), "nb", "nb.json", ref_d65, b, err),
            "negative base_density refused (D65)");
      check(!load_spektrafilm_film(neg_base.dump(), "nb", "nb.json", ref_tri, b, err),
            "negative base_density refused (TriLED)");

      nlohmann::json ident_dye = good;
      for (auto& row : ident_dye["data"]["channel_density"]) {
        if (row.is_array() && row[0].is_number()) {
          row[1] = row[0];
          row[2] = row[0];
        }
      }
      check(!load_spektrafilm_film(ident_dye.dump(), "id", "id.json", ref_d65, b, err),
            "identical dye columns refused (D65)");
      check(!load_spektrafilm_film(ident_dye.dump(), "id", "id.json", ref_tri, b, err),
            "identical dye columns refused (TriLED)");

      nlohmann::json sawtooth = good;
      for (size_t i = 0; i < sawtooth["data"]["density_curves"].size(); ++i) {
        const double v = (i % 2 == 0) ? 0.2 : 1.5;
        sawtooth["data"]["density_curves"][i] = {v, v, v};
      }
      check(!load_spektrafilm_film(sawtooth.dump(), "saw", "saw.json", ref_d65, b, err),
            "non-monotonic sawtooth curve refused (D65)");
      check(!load_spektrafilm_film(sawtooth.dump(), "saw", "saw.json", ref_tri, b, err),
            "non-monotonic sawtooth curve refused (TriLED)");
    }

    // Wrong stage / type / channel_model and 4-column channel_density rows refused.
    {
      nlohmann::json bad = good;
      bad["info"]["stage"] = "printing";
      ProfileBundle b;
      check(!load_spektrafilm_film(bad.dump(), "p", "p.json", ref_d65, b, err), "stage=printing refused");
      bad = good;
      bad["info"]["type"] = "positive";
      check(!load_spektrafilm_film(bad.dump(), "p", "p.json", ref_d65, b, err), "type=positive refused");
      bad = good;
      bad["info"]["channel_model"] = "bw";
      check(!load_spektrafilm_film(bad.dump(), "p", "p.json", ref_d65, b, err), "channel_model=bw refused");
      bad = good;
      bad["data"]["channel_density"][10].push_back(0.5);
      check(!load_spektrafilm_film(bad.dump(), "p", "p.json", ref_d65, b, err), "4-column channel_density row refused");
    }

    // Consistent .json file rule between is_film_stock_file and is_print_file.
    for (const std::pair<const char*, bool>& tc : std::vector<std::pair<const char*, bool>>{
             {"my_film.json", true},
             {"MY_FILM.JSON", true},
             {"dir/stock", true},
             {"dir\\stock", true},
             {".json", false},
             {"c41", false},
             {"kodak_gold_200", false},
         }) {
      check(is_film_stock_file(tc.first) == tc.second && is_print_file(tc.first) == tc.second,
            std::string("consistent .json rule for '") + tc.first + "'");
    }
  }

  // 6. CLI checks: external JSON file, -o overwrite guard, scene-only refusals, and sidecar option_files.
  {
    const fs::path tmp_dir = fs::temp_directory_path() / ("grey_balance_synth_test_" + std::to_string(::getpid()));
    fs::create_directories(tmp_dir);
    const fs::path film_path = tmp_dir / "custom_stock.json";
    const fs::path sidecar_path = tmp_dir / "out.tif.json";
    {
      std::ofstream ofs(film_path);
      ofs << make_synthetic_spektrafilm_json(ref_d65.film_model).dump();
    }
    const fs::path in_path = tmp_dir / "in.tif";
    {
      std::ofstream ofs(in_path, std::ios::binary);
      ofs << "dummy-scan-bytes";
    }
    const std::string fp_str = film_path.string();
    const std::string in_str = in_path.string();
    const std::string out_str = (tmp_dir / "out.tif").string();

    Options o;
    check(parse_cli({"--film_stock", fp_str.c_str(), "--light_source", "d65", "-P", "srgb"}, o, out_str.c_str(),
                    in_str.c_str()) == 0,
          "CLI accepts external --film_stock JSON with -P srgb");
    check(parse_cli({"--film_stock", "c41", "--light_source", "d65", "-P", "srgb"}, o, out_str.c_str(),
                    in_str.c_str()) == 0,
          "CLI accepts --film_stock c41 with -P srgb");
    check(parse_cli({"--film_stock", fp_str.c_str(), "--light_source", "d65", "--target", "0", "-P", "srgb"}, o,
                    out_str.c_str(), in_str.c_str()) == 1,
          "CLI refuses --target with external --film_stock JSON");
    check(parse_cli({"--film_stock", "c41", "--light_source", "d65", "-E", "1.2", "-P", "srgb"}, o, out_str.c_str(),
                    in_str.c_str()) == 1,
          "CLI refuses -E with --film_stock c41");
    check(parse_cli({"--film_stock", fp_str.c_str(), "--light_source", "d65", "-P", "srgb"}, o, fp_str.c_str(),
                    in_str.c_str()) == 1,
          "CLI refuses -o overwriting --film_stock JSON file");

    // Verify option_files records the external --film_stock JSON file (with size and crc32), donor/a_unit/source
    // fields, bracketless try_load_cached_sidecar replay (including input_curves.target_idx: null), and invalidation
    // when the external film JSON changes on disk.
    ProfileBundle syn_file;
    std::string err;
    std::string ftext, fstem;
    check(read_film_stock_file(fp_str, ftext, fstem, err) &&
              load_spektrafilm_film(ftext, fstem, fp_str, ref_d65, syn_file, err),
          "load external film JSON file from disk: " + err);
    PrintProfile syn_pp;
    check(print_profile(syn_file, PrintChoice{"kodak_portra_endura", {}}, syn_pp, err),
          "print_profile for external film JSON: " + err);

    static const float id_mat[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    Options o_base;
    check(parse_cli({"--film_stock", fp_str.c_str(), "--light_source", "d65", "-P", "srgb"}, o_base, out_str.c_str(),
                    in_str.c_str()) == 0,
          "parse base CLI for sidecar");
    {
      Setup s_begin;
      s_begin.is_bundle = true;
      s_begin.bundle = syn_file;
      s_begin.r_coeff = {1.0f, 0.0f, 0.0f};
      s_begin.g_coeff = {0.0f, 1.0f, 0.0f};
      s_begin.b_coeff = {0.0f, 0.0f, 1.0f};
      Conversion c_begin;
      check(begin_conversion(o_base, s_begin, c_begin) == 0, "begin_conversion succeeds for synthesized film base");
      const std::vector<int> expect_fb = {syn_file.profile_film_base_rgb[0], syn_file.profile_film_base_rgb[1],
                                          syn_file.profile_film_base_rgb[2]};
      check(c_begin.sidecar_profile_film_base_rgb == expect_fb &&
                c_begin.sidecar_film_base_rgb == expect_fb &&
                expect_fb != std::vector<int>({1, 1, 1}),
            "begin_conversion records donor-scaled synthesized profile_film_base_rgb in sidecar");
    }
    ParamSearchResult auto_res;
    auto_res.target_idx = -1;
    auto_res.params.e = 1.0f;
    auto_res.params.g = 0.90f;
    auto_res.params.b = 1.05f;
    InputCurves ic;
    ic.a[0] = 0.02f;
    ic.a[1] = -0.02f;
    ic.k[0] = 0.0f;
    ic.k[1] = 0.0f;
    ic.ref[0] = 0.80f;
    ic.ref[1] = 0.80f;
    ic.u_med[0] = -1.5f;
    ic.u_med[1] = -1.5f;
    CurveFitResult cf;
    cf.fit.ok = true;
    cf.fit.curves = ic;
    cf.params.e = 1.0f;
    cf.params.g = 0.91f;
    cf.params.b = 1.04f;
    cf.remeter_converged = true;
    Sidecar sc;
    sc.argc = o_base.argc;
    sc.argv = o_base.argv;
    sc.files = {in_str};
    sc.output_path = out_str;
    sc.roi_source = "none";
    sc.input_space = syn_file.input_space;
    sc.merged_matrix = id_mat;
    sc.is_bundle = true;
    sc.bundle_target_idx = -1;
    sc.profile_path = fp_str;
    sc.donor_bundle_key = syn_file.donor_bundle_key;
    sc.print_id = "kodak_portra_endura";
    sc.print_name = "Kodak Professional Portra Endura";
    sc.print_settings = "{}";
    sc.print_a = 0.72;
    sc.print_a_is_apd = false;
    sc.grey_balance_synthesized = true;
    static const int frame_half[4] = {0, 0, 100, 100};
    sc.auto_res = &auto_res;
    sc.auto_frame_half = frame_half;
    sc.input_curves_source = "auto";
    sc.input_curves = &ic;
    sc.curve_fit = &cf;
    check(write_json_sidecar(sc, sidecar_path.string()), "write_json_sidecar succeeds for unprofiled print");
    std::ifstream ifs(sidecar_path);
    const nlohmann::ordered_json sj = nlohmann::ordered_json::parse(ifs, nullptr, false);
    check(sj.is_object(), "sidecar parses as JSON");
    check(sj["profile"]["donor_bundle"] == "Portra400-A7R4-D65", "sidecar records profile.donor_bundle");
    check(sj["profile"]["print"]["a_unit"] == "synthetic_neutral_density",
          "sidecar records profile.print.a_unit for synthetic scale");
    check(sj["profile"]["print"]["grey_balance_source"] == "film_model",
          "sidecar records profile.print.grey_balance_source");
    check(sj["input_curves"]["target_idx"].is_null(), "bracketless sidecar records input_curves.target_idx as null");
    bool found_opt_file = false;
    if (sj.contains("inputs") && sj["inputs"].contains("option_files") && sj["inputs"]["option_files"].is_array()) {
      for (const auto& entry : sj["inputs"]["option_files"]) {
        if (entry.value("arg", "") == fp_str && entry["size"].is_number() && entry["crc32"].is_number()) {
          found_opt_file = true;
        }
      }
    }
    check(found_opt_file, "sidecar inputs.option_files records external --film_stock JSON size & crc32");

    // Bracketless knob replay must succeed and load cached print A and input curves.
    Options o_knobs;
    check(parse_cli({"--film_stock", fp_str.c_str(), "--light_source", "d65", "--brightness", "0.25", "-P", "srgb"},
                    o_knobs, out_str.c_str(), in_str.c_str()) == 0,
          "parse knob replay CLI");
    Setup s_replay;
    s_replay.is_bundle = true;
    s_replay.bundle = syn_file;
    s_replay.print_id = "kodak_portra_endura";
    s_replay.print_settings = "{}";
    s_replay.print = syn_pp;
    check(try_load_cached_sidecar(o_knobs, s_replay), "bracketless try_load_cached_sidecar reuses sidecar");
    check(s_replay.has_cached_sidecar && s_replay.cached_sidecar.target_idx == -1 &&
              s_replay.cached_sidecar.has_curves && std::fabs(s_replay.cached_sidecar.print_a - 0.72) < 1e-6,
          "bracketless replay restores target_idx=-1, curves, and print_a");

    // Modifying the external film JSON invalidates cached sidecar reuse via option_files.
    {
      std::ofstream ofs(film_path, std::ios::app);
      ofs << "\n";
    }
    Setup s_stale;
    s_stale.is_bundle = true;
    s_stale.bundle = syn_file;
    s_stale.print_id = "kodak_portra_endura";
    s_stale.print_settings = "{}";
    s_stale.print = syn_pp;
    check(!try_load_cached_sidecar(o_knobs, s_stale),
          "modifying external --film_stock JSON invalidates cached sidecar");

    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
  }

  if (g_fail) return 1;
  std::printf("PASS grey_balance_synth_test\n");
  return 0;
}
