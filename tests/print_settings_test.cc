// negicc #513 item 2: apply_print_settings, which negicc.h declares for any caller, reads a setting's value by the same
// rule as split_print_value (a finite number written out in full, not hexadecimal, without leading space) and refuses
// any other text, leaving the material unchanged. Before, it converted the text with an unchecked strtod: "abc" and ""
// gave 0, "0.05abc" 0.05 and "0x1p-5" 0.03125, all taken. -0 is taken as 0 and recorded as 0 (not "-0").
// negicc #619: the enlarger's filters (filters() below).
#include "negicc.h"

#include <cmath>
#include <cstdio>

using namespace negicc;

// options.cc's (sidecar.cc links it; nothing here calls it).
std::vector<std::string> result_args(const std::vector<std::string>& argv) { return argv; }

// negicc #619: the enlarger's filters, the settings filter_y, filter_m and filter_c of a spektrafilm print material.
//
// a. enlarger_filter_transmittance gives spektrafilm's own values (its custom_dichroic_filters.apply_cc on a flat
//    light, spektrafilm 0.3.4) within 1e-8, and 1 everywhere for 0, 0, 0.
// b. Portra 400 on Portra Endura: the red layer of the paper reads, of the film's cyan, magenta and yellow dye,
//    0.849, 0.180, 0.044 under the bare lamp, and 0.998, 0.093, 0.034 (within 0.03) with spektrafilm's filters for
//    this pair, magenta 51.57 and yellow 52.53: the values negicc's fit gives on spektrafilm's own exposures of the
//    paper, without and with those filters. The other rows move by less than 0.04.
// c. The filters at 0 after being set give the bare lamp's matrices again, bit for bit; setting them twice gives the
//    same matrices as once; a pre-flash does not change them.
// d. A value above 170 or below 0 is refused and names the key; a look that mimics the SP-3000 look takes no filter.
// e. The record and the cli_equivalent's value hold the filters.
static int filters() {
  int fail = 0;
  auto check = [&](bool ok, const char* what) {
    if (!ok) {
      std::printf("FAIL filters: %s\n", what);
      fail = 1;
    }
  };
  // a.
  struct Ref {
    double cc[3];   // yellow, magenta, cyan
    double nm[6], t[6];
  };
  const Ref refs[] = {
      {{52.53400422349596, 51.56801468495496, 0.0},
       {400, 510, 550, 600, 610, 700},
       {0.298304605, 0.154799353, 0.305007473, 0.331805719, 0.652507028, 1.0}},
      {{0.0, 0.0, 30.0},
       {400, 550, 600, 610, 650, 700},
       {1.0, 1.0, 0.946146942, 0.649804280, 0.501187234, 0.501187234}},
      {{170.0, 0.0, 0.0},
       {400, 500, 510, 520, 550, 650},
       {0.019952623, 0.049033784, 0.254919042, 0.687682477, 0.999969858, 1.0}},
      {{60.0, 40.0, 20.0},
       {450, 500, 520, 555, 610, 700},
       {0.251188643, 0.191127043, 0.303200832, 0.398106529, 0.517936130, 0.630957344}}};
  for (const Ref& r : refs) {
    for (int i = 0; i < 6; ++i) {
      const double t = enlarger_filter_transmittance(r.nm[i], r.cc);
      if (!(std::fabs(t - r.t[i]) < 1e-8)) {
        std::printf("FAIL filters: transmittance at %g nm of Y %g M %g C %g is %.9f, spektrafilm's %.9f\n", r.nm[i],
                    r.cc[0], r.cc[1], r.cc[2], t, r.t[i]);
        fail = 1;
      }
    }
  }
  const double none[3] = {0.0, 0.0, 0.0};
  for (double nm = 380.0; nm <= 780.0; nm += 1.0)
    check(enlarger_filter_transmittance(nm, none) == 1.0, "0, 0, 0 is not 1");
  // b.
  ProfileBundle bundle;
  std::string err;
  const std::string key = embedded_bundle_key("portra400", "tri", err);
  if (key.empty() || !load_embedded_bundle(key, bundle)) {
    std::printf("FAIL filters: the Portra 400 bundle does not load: %s\n", err.c_str());
    return 1;
  }
  // The paper's reading of the film's dye amounts: P M inv(L), P the APD print matrix.
  auto dye_matrix = [&](const PrintMaterial& m, double q[9]) {
    const double* p = apd_print_matrix(bundle, m);
    double inv_l[9], pm[9];
    if (!p || !invert3(bundle.density_matrix[kDensityApd].light_to_film, inv_l)) return false;
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 3; ++c) {
        pm[r * 3 + c] = 0.0;
        for (int k = 0; k < 3; ++k) pm[r * 3 + c] += p[r * 3 + k] * bundle.density_matrix[kDensityApd].m[k * 3 + c];
      }
    }
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 3; ++c) {
        q[r * 3 + c] = 0.0;
        for (int k = 0; k < 3; ++k) q[r * 3 + c] += pm[r * 3 + k] * inv_l[k * 3 + c];
      }
    }
    return true;
  };
  auto load = [&](const char* value, PrintMaterial& m) {
    PrintChoice c;
    err.clear();
    return split_print_value(value, c, err) && load_print_material(c, bundle, m, err);
  };
  PrintMaterial bare, filtered;
  double qb[9], qf[9];
  const char* const kFiltered = "kodak_portra_endura,filter_y=52.53,filter_m=51.57";
  if (!load("kodak_portra_endura", bare) || !load(kFiltered, filtered) || !dye_matrix(bare, qb) ||
      !dye_matrix(filtered, qf)) {
    std::printf("FAIL filters: Portra Endura does not load with and without filters: %s\n", err.c_str());
    return 1;
  }
  const double bare_red[3] = {0.849, 0.180, 0.044}, filtered_red[3] = {0.998, 0.093, 0.034};
  for (int c = 0; c < 3; ++c) {
    if (!(std::fabs(qb[c] - bare_red[c]) < 0.001) || !(std::fabs(qf[c] - filtered_red[c]) < 0.03)) {
      std::printf("FAIL filters: the red layer reads %.4f of dye %d under the bare lamp (expected %.3f) and %.4f with "
                  "the filters (expected %.3f)\n", qb[c], c, bare_red[c], qf[c], filtered_red[c]);
      fail = 1;
    }
  }
  for (int k = 3; k < 9; ++k) {
    if (!(std::fabs(qf[k] - qb[k]) < 0.04)) {
      std::printf("FAIL filters: entry %d of the green and blue rows moves from %.4f to %.4f\n", k, qb[k], qf[k]);
      fail = 1;
    }
  }
  check(filtered.lamp_filters[0] == 52.53 && filtered.lamp_filters[1] == 51.57 && filtered.lamp_filters[2] == 0.0,
        "lamp_filters does not hold the filters given");
  // c.
  auto same = [](const PrintMaterial& a, const PrintMaterial& b) {
    for (int k = 0; k < kDensityMeasures; ++k) {
      if (a.to_print[k].size() != b.to_print[k].size()) return false;
      for (size_t i = 0; i < a.to_print[k].size(); ++i)
        if (a.to_print[k][i].m != b.to_print[k][i].m || a.to_print[k][i].film != b.to_print[k][i].film) return false;
    }
    return true;
  };
  PrintMaterial again = filtered, flashed;
  check(apply_print_settings(PrintChoice{"kodak_portra_endura", {}}, again, err) && same(again, bare),
        "the filters back at 0 do not give the bare lamp's matrices");
  again = filtered;
  check(apply_print_settings(PrintChoice{"kodak_portra_endura", {{"filter_y", "52.53"}, {"filter_m", "51.57"}}}, again,
                             err) && same(again, filtered), "the filters set twice differ from once");
  check(!same(filtered, bare), "the filters leave the matrices as they were");
  check(load("kodak_portra_endura,pre_flash=0.05,filter_y=52.53,filter_m=51.57", flashed) && same(flashed, filtered),
        "a pre-flash changes the filtered matrices");
  // d.
  for (const char* value : {"kodak_portra_endura,filter_y=170.5", "kodak_portra_endura,filter_m=-1",
                            "kodak_portra_endura,filter_c=1e3"}) {
    PrintMaterial m;
    const bool taken = load(value, m);
    if (taken || err.find("filter_") == std::string::npos) {
      std::printf("FAIL filters: %s: taken %d, err \"%s\"\n", value, taken, err.c_str());
      fail = 1;
    }
  }
  PrintMaterial look;
  check(!load("sp3000_nega_standard,filter_y=50", look) && err.find("filter_y") != std::string::npos,
        "a look takes filter_y");
  check(load("kodak_portra_endura,filter_c=170", look), "filter_c=170 is refused");
  // e.
  PrintChoice c;
  check(split_print_value(kFiltered, c, err), "the filtered value does not split");
  check(print_settings_record(filtered) ==
            "{\"pre_flash\": 0, \"filter_y\": 52.53, \"filter_m\": 51.57, \"filter_c\": 0}",
        "the record does not hold the filters");
  check(print_settings_value(c, filtered) == kFiltered, "the cli_equivalent's value does not hold the filters");
  check(same_print_value("kodak_portra_endura,filter_m=51.570,filter_y=52.53,filter_c=0", kFiltered) &&
            !same_print_value("kodak_portra_endura", kFiltered), "same_print_value does not compare the filters");
  return fail;
}

int main() {
  int fail = 0;
  std::string err;
  PrintMaterial base;
  if (!load_print_material(PrintChoice{"kodak_2383", {}}, ProfileBundle(), base, err)) {
    std::printf("FAIL kodak_2383 does not load: %s\n", err.c_str());
    return 1;
  }
  for (const char* text : {"abc", "", "0.05abc", "0x1p-5", "0X1P-5", " 0.05", "inf", "nan", "1e999"}) {
    PrintMaterial m = base;
    err.clear();
    const bool taken = apply_print_settings(PrintChoice{"kodak_2383", {{"pre_flash", text}}}, m, err);
    if (taken || err.find("is not a number") == std::string::npos || m.settings != base.settings) {
      std::printf("FAIL pre_flash=\"%s\": taken %d, settings %g, err \"%s\"\n", text, taken,
                  m.settings.empty() ? NAN : m.settings[0], err.c_str());
      fail = 1;
    }
    PrintChoice c;
    if (split_print_value(std::string("kodak_2383,pre_flash=") + text, c, err) && *text) {
      std::printf("FAIL split_print_value takes pre_flash=\"%s\"\n", text);
      fail = 1;
    }
  }
  PrintMaterial m = base;
  err.clear();
  if (!apply_print_settings(PrintChoice{"kodak_2383", {{"pre_flash", "0.05"}}}, m, err) || m.settings.size() != 4 ||
      m.settings[0] != 0.05) {
    std::printf("FAIL pre_flash=0.05 not taken as 0.05: %s\n", err.c_str());
    fail = 1;
  }
  m = base;
  err.clear();
  if (!apply_print_settings(PrintChoice{"kodak_2383", {{"pre_flash", "-0.0"}}}, m, err) || m.settings.size() != 4 ||
      std::signbit(m.settings[0]) ||
      print_settings_record(m) != "{\"pre_flash\": 0, \"filter_y\": 0, \"filter_m\": 0, \"filter_c\": 0}") {
    std::printf("FAIL pre_flash=-0.0 not taken as 0: %s, record %s\n", err.c_str(), print_settings_record(m).c_str());
    fail = 1;
  }
  fail |= filters();
  if (!fail) std::printf("print_settings_test: all assertions passed.\n");
  return fail;
}
