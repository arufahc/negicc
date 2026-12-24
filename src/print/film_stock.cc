// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program.  If not, see <https://www.gnu.org/licenses/>.

// Datasheet colour negative film stocks in spektrafilm JSON format (film_stock.h): built-in stocks under
// 3rd_party/spektrafilm/films/ and runtime JSON synthesis into a print-only ProfileBundle.

#include "print/film_stock.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "common.h"
#include "nlohmann/json.hpp"
#include "print/light_adapt.h"
#include "print/print_material.h"

namespace negicc {

namespace {

constexpr const char* kSpektrafilmFilmsDir = "3rd_party/spektrafilm/films/";
constexpr double kGreyGridStart = -0.5;
constexpr double kGreyGridStep = 0.01;
constexpr int kGreyGridPoints = 501;  // -0.50 to +4.50 light density above the film base

std::string lower_ascii(std::string s) {
  for (char& ch : s) ch = (char)std::tolower((unsigned char)ch);
  return s;
}

bool ends_with_ci(const std::string& s, const std::string& suffix) {
  if (s.size() < suffix.size()) return false;
  const size_t off = s.size() - suffix.size();
  for (size_t i = 0; i < suffix.size(); ++i) {
    if (std::tolower((unsigned char)s[off + i]) != std::tolower((unsigned char)suffix[i])) return false;
  }
  return true;
}

std::string file_stem(const std::string& path) {
  const size_t slash = path.find_last_of("/\\");
  std::string name = slash == std::string::npos ? path : path.substr(slash + 1);
  if (ends_with_ci(name, ".json")) name.resize(name.size() - 5);
  return name;
}

std::string info_string(const nlohmann::json& obj, const char* key, const std::string& fallback) {
  if (!obj.is_object() || !obj.contains(key) || !obj[key].is_string()) return fallback;
  const std::string v = obj[key].get<std::string>();
  return v.empty() ? fallback : v;
}

bool read_number_vector(const nlohmann::json& j, std::vector<double>& out) {
  if (!j.is_array()) return false;
  out.clear();
  out.reserve(j.size());
  for (const auto& v : j) {
    if (!v.is_number()) return false;
    const double d = v.get<double>();
    if (!std::isfinite(d)) return false;
    out.push_back(d);
  }
  return true;
}

// Resamples a spektrafilm column (numbers and nulls) on wavelengths w onto the 1 nm spectral grid (380-780 nm),
// holding gaps and ends at the nearest measured value (matching how bundle.json's film_model resamples spectra).
bool resample_film_column(const nlohmann::json& rows, int column, const std::vector<double>& w,
                          std::vector<double>& out) {
  if (!rows.is_array() || rows.size() != w.size()) return false;
  std::vector<double> xs, ys;
  xs.reserve(w.size());
  ys.reserve(w.size());
  for (size_t i = 0; i < rows.size(); ++i) {
    const nlohmann::json* v = &rows[i];
    if (column >= 0) {
      if (!v->is_array() || (size_t)column >= v->size()) return false;
      v = &(*v)[(size_t)column];
    }
    if (v->is_null()) continue;
    if (!v->is_number()) return false;
    const double d = v->get<double>();
    if (!std::isfinite(d)) return false;
    xs.push_back(w[i]);
    ys.push_back(d);
  }
  if (xs.empty()) return false;
  out.resize((size_t)kSpectralSamples);
  for (int i = 0; i < kSpectralSamples; ++i) {
    out[(size_t)i] = interp(xs, ys, kSpectralFirstNm + kSpectralStepNm * (double)i);
  }
  return true;
}

void multiply3(const double a[9], const double b[9], double out[9]) {
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      out[r * 3 + c] = a[r * 3] * b[c] + a[r * 3 + 1] * b[3 + c] + a[r * 3 + 2] * b[6 + c];
    }
  }
}

bool check_spektrafilm_film(const nlohmann::json& j, std::string& err) {
  if (!j.is_object() || !j.contains("data") || !j["data"].is_object()) {
    return err = "not a spektrafilm profile (no data object)", false;
  }
  if (!j.contains("info") || !j["info"].is_object()) {
    return err = "not a spektrafilm profile (no info object)", false;
  }
  const nlohmann::json& info = j["info"];
  const std::string stage = info_string(info, "stage", "");
  if (stage == "printing") {
    return err = "is a print material (info.stage \"printing\"), not a camera film; pass it to --print", false;
  }
  if (stage != "filming") {
    return err = "info.stage is \"" + control_escaped(stage) + "\": expected \"filming\" for a film stock profile",
           false;
  }
  const std::string type = info_string(info, "type", "");
  if (type != "negative") {
    return err = "info.type is \"" + control_escaped(type) + "\": neg_process converts colour negative films only",
           false;
  }
  if (info.contains("channel_model") && info["channel_model"].is_string()) {
    const std::string cm = info["channel_model"].get<std::string>();
    if (!cm.empty() && cm != "color") {
      return err = "info.channel_model is \"" + control_escaped(cm) +
                   "\": neg_process converts colour negative films only",
             false;
    }
  }
  const nlohmann::json& d = j["data"];
  std::vector<double> le;
  if (!d.contains("log_exposure") || !read_number_vector(d["log_exposure"], le) || le.size() < 2) {
    return err = "data.log_exposure must be two or more finite numbers", false;
  }
  for (size_t i = 1; i < le.size(); ++i) {
    if (!(le[i] > le[i - 1])) return err = "data.log_exposure must be strictly ascending", false;
  }
  if (!d.contains("density_curves") || !d["density_curves"].is_array() || d["density_curves"].size() != le.size()) {
    return err = "data.density_curves must have one [C, M, Y] row per log_exposure sample", false;
  }
  for (size_t i = 0; i < le.size(); ++i) {
    const nlohmann::json& row = d["density_curves"][i];
    if (!row.is_array() || row.size() != 3) {
      return err = "data.density_curves row " + std::to_string(i) + " is not three numbers", false;
    }
    for (int c = 0; c < 3; ++c) {
      if (!row[(size_t)c].is_number() || !std::isfinite(row[(size_t)c].get<double>())) {
        return err = "data.density_curves row " + std::to_string(i) + " contains a non-finite value", false;
      }
    }
  }
  return true;
}

// Builds strictly rising grey balance curves from the film model's neutral scale under the scanning light's spectral
// response. Each channel maps its light density above base onto the neutral grey's green F-density A.
bool build_datasheet_grey_balance(const FilmModel& film, const std::vector<double> response[3],
                                  const double f_mat[9], int end, const double base_trans[3],
                                  GreyBalanceCurves& out, std::string& err) {
  const size_t n = film.log_exposure.size();
  std::vector<double> a_all(n);
  std::vector<double> dl_all[3];
  for (int c = 0; c < 3; ++c) dl_all[c].resize(n);
  std::vector<bool> sample_ok(n, true);

  for (size_t i = 0; i < n; ++i) {
    const double dye_amt[3] = {film.neutral[0][i], film.neutral[1][i], film.neutral[2][i]};
    a_all[i] = f_mat[3] * dye_amt[0] + f_mat[4] * dye_amt[1] + f_mat[5] * dye_amt[2];
    if (!std::isfinite(a_all[i])) {
      sample_ok[i] = false;
      continue;
    }
    for (int c = 0; c < 3; ++c) {
      double t = 0.0;
      for (int w = 0; w < end; ++w) {
        const double d = dye_amt[0] * film.dye[0][(size_t)w] + dye_amt[1] * film.dye[1][(size_t)w] +
                         dye_amt[2] * film.dye[2][(size_t)w] + film.base[(size_t)w];
        t += std::pow(10.0, -d) * response[c][(size_t)w];
      }
      if (!(t > 0.0) || !std::isfinite(t)) {
        sample_ok[i] = false;
        break;
      }
      dl_all[c][i] = -std::log10(t / base_trans[c]);
      if (!std::isfinite(dl_all[c][i])) {
        sample_ok[i] = false;
        break;
      }
    }
  }

  // Find the peak slope dA/dh across valid consecutive samples so we can isolate the active rising body and drop
  // flat toes or slightly non-monotonic regularized shoulder rollovers.
  double max_slope = 0.0;
  for (size_t i = 1; i < n; ++i) {
    if (!sample_ok[i - 1] || !sample_ok[i]) continue;
    const double dh = film.log_exposure[i] - film.log_exposure[i - 1];
    if (dh > 0.0) max_slope = std::max(max_slope, (a_all[i] - a_all[i - 1]) / dh);
  }
  if (!(max_slope > 0.0) || !std::isfinite(max_slope)) {
    return err = "the film's neutral density curve does not rise with exposure", false;
  }

  // Locate the longest contiguous segment where A and all three light densities rise cleanly above 2% of peak slope.
  const double min_a_slope = 0.02 * max_slope;
  size_t best_lo = 0, best_hi = 0;
  size_t cur_lo = 0;
  bool in_seg = false;
  for (size_t i = 1; i < n; ++i) {
    const double dh = film.log_exposure[i] - film.log_exposure[i - 1];
    bool rising = sample_ok[i - 1] && sample_ok[i] && dh > 0.0 && (a_all[i] - a_all[i - 1]) / dh > min_a_slope;
    for (int c = 0; rising && c < 3; ++c) {
      rising = dl_all[c][i] > dl_all[c][i - 1] + 1e-6;
    }
    if (rising) {
      if (!in_seg) {
        cur_lo = i - 1;
        in_seg = true;
      }
      if (i - cur_lo > best_hi - best_lo) {
        best_lo = cur_lo;
        best_hi = i;
      }
    } else {
      in_seg = false;
    }
  }
  if (best_hi <= best_lo) {
    return err = "the film's neutral curve has no strictly rising region under this scanning light", false;
  }

  GreyBalanceCurves gb;
  gb.start = kGreyGridStart;
  gb.step = kGreyGridStep;
  const size_t seg_n = best_hi - best_lo + 1;
  std::vector<double> a_core(seg_n);
  for (size_t k = 0; k < seg_n; ++k) a_core[k] = a_all[best_lo + k];

  for (int c = 0; c < 3; ++c) {
    std::vector<double> dl_core(seg_n);
    for (size_t k = 0; k < seg_n; ++k) dl_core[k] = dl_all[c][best_lo + k];

    // End tangent slopes over a ~0.10 density span (or the full core if narrower) for smooth linear extrapolation.
    size_t lo_j = 1;
    while (lo_j + 1 < seg_n && dl_core[lo_j] - dl_core[0] < 0.10) ++lo_j;
    const double slope_lo = (a_core[lo_j] - a_core[0]) / (dl_core[lo_j] - dl_core[0]);

    size_t hi_j = seg_n - 2;
    while (hi_j > 0 && dl_core.back() - dl_core[hi_j] < 0.10) --hi_j;
    const double slope_hi = (a_core.back() - a_core[hi_j]) / (dl_core.back() - dl_core[hi_j]);

    if (!(slope_lo > 0.0 && std::isfinite(slope_lo) && slope_hi > 0.0 && std::isfinite(slope_hi))) {
      return err = "the film's grey balance curve has a non-positive end slope", false;
    }

    gb.apd[c].resize((size_t)kGreyGridPoints);
    for (int k = 0; k < kGreyGridPoints; ++k) {
      const double d = gb.start + gb.step * (double)k;
      double a_val = 0.0;
      if (d < dl_core.front()) {
        a_val = a_core.front() + slope_lo * (d - dl_core.front());
      } else if (d > dl_core.back()) {
        a_val = a_core.back() + slope_hi * (d - dl_core.back());
      } else {
        a_val = interp(dl_core, a_core, d);
      }
      if (!std::isfinite(a_val)) {
        return err = "the film's grey balance curve is not finite", false;
      }
      gb.apd[c][(size_t)k] = a_val;
    }
    for (int k = 1; k < kGreyGridPoints; ++k) {
      if (!(gb.apd[c][(size_t)k] > gb.apd[c][(size_t)k - 1])) {
        return err = "the film's grey balance curve is not strictly rising", false;
      }
    }
  }

  gb.present = true;
  out = std::move(gb);
  return true;
}

}  // namespace

bool is_film_stock_file(const std::string& name) {
  return name.find('/') != std::string::npos || name.find('\\') != std::string::npos || ends_with_ci(name, ".json");
}

std::vector<BuiltinFilmStock> builtin_film_stocks() {
  std::vector<BuiltinFilmStock> out;
  const size_t dir_len = std::strlen(kSpektrafilmFilmsDir);
  for (const EmbeddedFile& file : print_data_files()) {
    const std::string path = file.name;
    if (path.rfind(kSpektrafilmFilmsDir, 0) != 0 || !ends_with_ci(path, ".json")) continue;
    const std::string stem = path.substr(dir_len, path.size() - dir_len - 5);
    BuiltinFilmStock entry;
    entry.id = stem;
    entry.name = stem;
    entry.path = path;
    const nlohmann::json j = nlohmann::json::parse(file.data, file.data + file.size, nullptr, false);
    if (j.is_object() && j.contains("info") && j["info"].is_object()) {
      entry.id = info_string(j["info"], "stock", stem);
      entry.name = info_string(j["info"], "name", entry.id);
    }
    out.push_back(std::move(entry));
  }
  std::sort(out.begin(), out.end(),
            [](const BuiltinFilmStock& a, const BuiltinFilmStock& b) { return a.id < b.id; });
  return out;
}

const EmbeddedFile* find_builtin_film_stock(const std::string& id, std::string* canonical_id) {
  const std::string want = lower_ascii(id);
  if (want.empty()) return nullptr;
  const size_t dir_len = std::strlen(kSpektrafilmFilmsDir);
  static const std::vector<EmbeddedFile> files = print_data_files();
  for (const EmbeddedFile& file : files) {
    const std::string path = file.name;
    if (path.rfind(kSpektrafilmFilmsDir, 0) != 0 || !ends_with_ci(path, ".json")) continue;
    const std::string stem = path.substr(dir_len, path.size() - dir_len - 5);
    if (lower_ascii(stem) == want) {
      if (canonical_id) *canonical_id = stem;
      return &file;
    }
    const nlohmann::json j = nlohmann::json::parse(file.data, file.data + file.size, nullptr, false);
    if (j.is_object() && j.contains("info") && j["info"].is_object()) {
      const std::string stock = info_string(j["info"], "stock", "");
      if (!stock.empty() && lower_ascii(stock) == want) {
        if (canonical_id) *canonical_id = stock;
        return &file;
      }
    }
  }
  return nullptr;
}

bool read_film_stock_file(const std::string& path, std::string& text, std::string& stem, std::string& err) {
  if (!is_regular_file(path)) {
    err = "cannot be read (not a regular file)";
    return false;
  }
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) {
    err = "cannot be opened";
    return false;
  }
  std::ostringstream oss;
  oss << ifs.rdbuf();
  if (ifs.bad()) {
    err = "cannot be read";
    return false;
  }
  text = oss.str();
  stem = file_stem(path);
  return true;
}

bool load_spektrafilm_film(const std::string& json_text, const std::string& id, const std::string& source_path,
                           const ProfileBundle& ref_bundle, ProfileBundle& out, std::string& err) {
  const nlohmann::json j = nlohmann::json::parse(json_text, nullptr, false);
  if (j.is_discarded()) return err = "not a spektrafilm profile (invalid JSON)", false;
  if (!check_spektrafilm_film(j, err)) return false;

  const nlohmann::json& info = j["info"];
  const nlohmann::json& d = j["data"];

  std::vector<double> w;
  if (!d.contains("wavelengths") || !read_number_vector(d["wavelengths"], w) || w.size() < 2 ||
      !std::is_sorted(w.begin(), w.end())) {
    return err = "data.wavelengths must be two or more sorted finite numbers", false;
  }
  if (!d.contains("base_density") || !d.contains("channel_density")) {
    return err = "data.base_density or data.channel_density is missing", false;
  }

  FilmModel film;
  film.name = info_string(info, "stock", id);
  if (film.name.empty()) film.name = "custom_film";
  if (!resample_film_column(d["base_density"], -1, w, film.base)) {
    return err = "data.base_density is missing or malformed", false;
  }
  for (int c = 0; c < 3; ++c) {
    if (!resample_film_column(d["channel_density"], c, w, film.dye[c])) {
      return err = "data.channel_density is missing or malformed", false;
    }
  }
  if (!read_number_vector(d["log_exposure"], film.log_exposure)) {
    return err = "data.log_exposure is malformed", false;
  }
  const size_t n_le = film.log_exposure.size();
  for (int c = 0; c < 3; ++c) {
    film.neutral[c].resize(n_le);
    for (size_t i = 0; i < n_le; ++i) {
      film.neutral[c][i] = d["density_curves"][i][(size_t)c].get<double>();
    }
  }

  // Longest wavelength where both base_density and all three channel_density columns have measured values.
  double measured_to = -INFINITY;
  const nlohmann::json& bd = d["base_density"];
  const nlohmann::json& cd = d["channel_density"];
  for (size_t i = 0; i < w.size(); ++i) {
    if (!bd[i].is_number() || !std::isfinite(bd[i].get<double>())) continue;
    if (!cd[i].is_array() || cd[i].size() != 3) continue;
    bool all_ok = true;
    for (int c = 0; c < 3; ++c) {
      if (!cd[i][(size_t)c].is_number() || !std::isfinite(cd[i][(size_t)c].get<double>())) {
        all_ok = false;
        break;
      }
    }
    if (all_ok) measured_to = std::max(measured_to, w[i]);
  }
  if (!std::isfinite(measured_to) || measured_to <= kSpectralFirstNm) {
    return err = "the film profile has no wavelengths with measured base and dye densities above 380 nm", false;
  }
  film.measured_to_nm = measured_to;
  film.present = true;

  // Scanning light spectral response from ref_bundle: measured LED spectra on TriLED, linear Rec.2020 under D65 on
  // white light.
  std::vector<double> response[3];
  const bool white_light = ref_bundle.input_space == InputSpace::kRec2020Linear;
  if (white_light) {
    d65_rec2020_response(response);
  } else {
    if (!bundle_led_spectra(ref_bundle.light_source_json, response, err)) return false;
  }

  // Fit dye amounts -> scanning light density, then invert for light_to_film.
  double q_light[9], light_to_film[9];
  if (!film_to_print_density(film, response, q_light, err, "the scanning light's channel")) return false;
  if (!invert3(q_light, light_to_film)) {
    return err = "the scanning light's channel responses do not separate this film's dyes", false;
  }

  // Neutral-slope normalisation matrix F = diag(s_G / s_R, 1, s_G / s_B): maps the film's neutral scale onto equal
  // channel contrast while keeping Q * L * wa faithful to true printing density for saturated colours.
  std::vector<size_t> fit_idx;
  for (size_t i = 0; i < n_le; ++i) {
    if (film.log_exposure[i] >= -1.5 && film.log_exposure[i] <= 1.0) fit_idx.push_back(i);
  }
  if (fit_idx.size() < 2) {
    fit_idx.resize(n_le);
    for (size_t i = 0; i < n_le; ++i) fit_idx[i] = i;
  }
  double xm = 0.0;
  for (size_t i : fit_idx) xm += film.log_exposure[i];
  xm /= (double)fit_idx.size();
  double sxx = 0.0;
  for (size_t i : fit_idx) sxx += (film.log_exposure[i] - xm) * (film.log_exposure[i] - xm);
  if (!(sxx > 0.0)) return err = "data.log_exposure has zero span", false;

  double slopes[3] = {0.0, 0.0, 0.0};
  for (int c = 0; c < 3; ++c) {
    double ym = 0.0, sxy = 0.0;
    for (size_t i : fit_idx) ym += film.neutral[c][i];
    ym /= (double)fit_idx.size();
    for (size_t i : fit_idx) sxy += (film.log_exposure[i] - xm) * (film.neutral[c][i] - ym);
    slopes[c] = sxy / sxx;
    if (!(slopes[c] > 0.0 && std::isfinite(slopes[c]))) {
      return err = "layer " + std::to_string(c) + "'s neutral density curve does not rise with exposure", false;
    }
  }
  const double f_mat[9] = {
      slopes[1] / slopes[0], 0.0, 0.0,
      0.0, 1.0, 0.0,
      0.0, 0.0, slopes[1] / slopes[2],
  };
  double m_mat[9], inv_m[9];
  multiply3(f_mat, light_to_film, m_mat);
  if (!invert3(m_mat, inv_m)) {
    return err = "the film's print-balance density matrix cannot be inverted", false;
  }
  for (int r = 0; r < 3; ++r) {
    const double psi = inv_m[r * 3] + inv_m[r * 3 + 1] + inv_m[r * 3 + 2];
    if (!(psi > 0.0 && std::isfinite(psi))) {
      return err = "the film's print-balance density matrix has a non-positive grey direction", false;
    }
  }

  // Bare film base spectral transmittance under the scanning light (used for grey balance and relative base RGB).
  int end = kSpectralSamples;
  while (end > 0 && kSpectralFirstNm + kSpectralStepNm * (double)(end - 1) > film.measured_to_nm) --end;
  double base_trans[3] = {0.0, 0.0, 0.0}, resp_sum[3] = {0.0, 0.0, 0.0};
  for (int c = 0; c < 3; ++c) {
    for (int i = 0; i < kSpectralSamples; ++i) resp_sum[c] += response[c][(size_t)i];
    for (int i = 0; i < end; ++i) base_trans[c] += std::pow(10.0, -film.base[(size_t)i]) * response[c][(size_t)i];
    if (!(base_trans[c] > 0.0 && std::isfinite(base_trans[c]) && resp_sum[c] > 0.0)) {
      return err = "the film base transmits no light in scanning channel " + std::to_string(c), false;
    }
  }

  GreyBalanceCurves gb;
  if (!build_datasheet_grey_balance(film, response, f_mat, end, base_trans, gb, err)) return false;

  // Mid-grey light density at log_exposure = 0 (or the midpoint of the curve if 0 lies outside it).
  const double mid_le = std::clamp(0.0, film.log_exposure.front(), film.log_exposure.back());
  double mid_dye[3] = {0.0, 0.0, 0.0};
  for (int c = 0; c < 3; ++c) mid_dye[c] = interp(film.log_exposure, film.neutral[c], mid_le);
  double mid_light[3] = {0.0, 0.0, 0.0};
  for (int c = 0; c < 3; ++c) {
    double t = 0.0;
    for (int i = 0; i < end; ++i) {
      const double dd = mid_dye[0] * film.dye[0][(size_t)i] + mid_dye[1] * film.dye[1][(size_t)i] +
                        mid_dye[2] * film.dye[2][(size_t)i] + film.base[(size_t)i];
      t += std::pow(10.0, -dd) * response[c][(size_t)i];
    }
    mid_light[c] = (t > 0.0 && std::isfinite(t))
                       ? -std::log10(t / base_trans[c])
                       : (q_light[c * 3] * mid_dye[0] + q_light[c * 3 + 1] * mid_dye[1] +
                          q_light[c * 3 + 2] * mid_dye[2]);
  }

  ProfileBundle b;
  b.key = film.name + (white_light ? "-D65" : "-TriLED");
  b.path = source_path;
  b.camera_name = white_light ? "Linear Rec.2020 (CIE D65)" : ref_bundle.camera_name;
  b.camera_models = ref_bundle.camera_models;
  b.has_camera_models = ref_bundle.has_camera_models;
  b.input_space = ref_bundle.input_space;
  for (int k = 0; k < 9; ++k) {
    b.crosstalk_matrix[k] = ref_bundle.crosstalk_matrix[k];
    b.crosstalk_matrix_d[k] = ref_bundle.crosstalk_matrix_d[k];
  }
  b.has_crosstalk = ref_bundle.has_crosstalk;
  b.normalization_target = ref_bundle.normalization_target > 0.0 ? ref_bundle.normalization_target : 55000.0;
  b.light_source_json = ref_bundle.light_source_json;

  // Relative bare-base RGB (orange-mask ratio) for white-light channel balancing; has_film_base stays false because
  // no physical capture of unexposed film was measured for this stock.
  double rel_base[3] = {base_trans[0] / resp_sum[0], base_trans[1] / resp_sum[1], base_trans[2] / resp_sum[2]};
  const double peak_base = std::max({rel_base[0], rel_base[1], rel_base[2]});
  for (int c = 0; c < 3; ++c) {
    const double v = std::max(1.0, 25000.0 * rel_base[c] / peak_base);
    b.film_base_avg_d[c] = v;
    b.film_base_avg[c] = (float)v;
    b.profile_film_base_rgb[c] = std::max(1, (int)std::lround(v));
  }
  b.has_film_base = false;

  DensityMatrix& dm = b.density_matrix[kDensityApd];
  dm.present = true;
  for (int k = 0; k < 9; ++k) {
    dm.light_to_film[k] = light_to_film[k];
    dm.film_to_measure[k] = f_mat[k];
    dm.m[k] = m_mat[k];
  }
  dm.target_curves = "datasheet neutral density (no standard density calibration)";

  nlohmann::ordered_json fit_j;
  fit_j["film_dye_spectra"] = film.name;
  fit_j["film_dye_spectra_source"] = "spektrafilm datasheet profile (runtime synthesis)";
  b.density_fit_json = fit_j.dump();

  b.film_model = std::move(film);
  b.grey_balance = std::move(gb);

  BundleTarget tgt;
  tgt.index = 0;
  tgt.name = "Datasheet";
  tgt.display_name = "Datasheet";
  tgt.iso = 100.0;
  tgt.shutter = "1/8s";
  tgt.exposure_s = 0.125f;
  b.targets.push_back(std::move(tgt));

  DensityBracket br;
  br.name = "Datasheet";
  for (int c = 0; c < 3; ++c) {
    br.grey_light[c] = mid_light[c];
    br.tilt[c] = 0.0;
  }
  br.has_slopes = false;
  br.has_tilt = true;
  b.density_brackets.push_back(std::move(br));

  b.has_scene_profiles = false;
  b.has_standard_density = false;

  out = std::move(b);
  return true;
}

}  // namespace negicc
