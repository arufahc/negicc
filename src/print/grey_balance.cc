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

// Generic grey-balance curve and print-balance density matrix synthesis from a film stock's spectral FilmModel and the
// scanning light (grey_balance.h).

#include "print/grey_balance.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "common.h"
#include "nlohmann/json.hpp"
#include "print/light_adapt.h"
#include "print/print_material.h"

namespace negicc {

namespace {

constexpr double kGreyGridStart = -0.5;
constexpr double kGreyGridStep = 0.01;
constexpr int kGreyGridPoints = 501;  // -0.50 to +4.50 light density above the film base
// Typical Academy Printing Density green scale per unit spektrafilm magenta dye amount (~1.16 across C-41 stocks),
// keeping synthetic neutral density A on the physical stop scale of paper_curve's [-1.5, +1.8] range and the
// continuous print search.
constexpr double kApdGreenScale = 1.16;
// Characteristic-curve bounds matching check_spektrafilm_print (print_material.cc).
constexpr double kMinCurveRise = 0.5;
constexpr double kMaxCurveDip = 0.02;
// Physical bare-base density range (all published spektrafilm negative bases sit in [0.08, 1.45]).
constexpr double kMaxBaseDensity = 10.0;
// Maximum residual ||A * inv(A) - I||_max accepted for a synthesized 3x3 dye or density matrix.
constexpr double kMaxInvResidual = 1e-6;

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

// Replaces invalid UTF-8 byte sequences with U+FFFD so strings derived from arbitrary file names never cause
// nlohmann::json::dump() to throw type_error.316.
std::string sanitize_utf8(const std::string& s) {
  std::string out;
  out.reserve(s.size());
  const size_t n = s.size();
  size_t i = 0;
  while (i < n) {
    const unsigned char c = (unsigned char)s[i];
    if (c < 0x80) {
      out.push_back((char)c);
      ++i;
      continue;
    }
    auto cont = [&](size_t j) { return j < n && (((unsigned char)s[j] & 0xC0) == 0x80); };
    size_t len = 0;
    uint32_t cp = 0;
    if ((c & 0xE0) == 0xC0 && cont(i + 1)) {
      cp = ((uint32_t)(c & 0x1F) << 6) | ((unsigned char)s[i + 1] & 0x3F);
      if (cp >= 0x80) len = 2;
    } else if ((c & 0xF0) == 0xE0 && cont(i + 1) && cont(i + 2)) {
      cp = ((uint32_t)(c & 0x0F) << 12) | (((unsigned char)s[i + 1] & 0x3F) << 6) | ((unsigned char)s[i + 2] & 0x3F);
      if (cp >= 0x800 && !(cp >= 0xD800 && cp <= 0xDFFF)) len = 3;
    } else if ((c & 0xF8) == 0xF0 && cont(i + 1) && cont(i + 2) && cont(i + 3)) {
      cp = ((uint32_t)(c & 0x07) << 18) | (((unsigned char)s[i + 1] & 0x3F) << 12) |
           (((unsigned char)s[i + 2] & 0x3F) << 6) | ((unsigned char)s[i + 3] & 0x3F);
      if (cp >= 0x10000 && cp <= 0x10FFFF) len = 4;
    }
    if (len > 0) {
      out.append(s, i, len);
      i += len;
    } else {
      out.append("\xEF\xBF\xBD");
      ++i;
    }
  }
  return out;
}

std::string file_stem(const std::string& path) {
  const size_t slash = path.find_last_of("/\\");
  std::string name = slash == std::string::npos ? path : path.substr(slash + 1);
  if (name.size() > 5 && ends_with_ci(name, ".json")) name.resize(name.size() - 5);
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

// Resamples a spektrafilm column (numbers and nulls) on wavelengths w onto the 1 nm spectral grid (380-780 nm).
// Leading and trailing nulls hold at the nearest measured end value; any interior null between measured values, or any
// non-null non-number cell, is refused (matching resample_column in print_material.cc).
bool resample_film_column(const nlohmann::json& rows, int column, const std::vector<double>& w,
                          std::vector<double>& out, bool check_base_bounds) {
  if (!rows.is_array() || rows.size() != w.size()) return false;
  std::vector<double> v(w.size(), std::nan(""));
  for (size_t i = 0; i < w.size(); ++i) {
    const nlohmann::json* cell = &rows[i];
    if (column >= 0) {
      if (!cell->is_array() || cell->size() != 3 || (size_t)column >= cell->size()) return false;
      cell = &(*cell)[(size_t)column];
    }
    if (cell->is_null()) continue;
    if (!cell->is_number()) return false;
    const double d = cell->get<double>();
    if (!std::isfinite(d)) return false;
    if (check_base_bounds && (d < 0.0 || d > kMaxBaseDensity)) return false;
    v[i] = d;
  }
  size_t first = 0, last = w.size();
  while (first < w.size() && std::isnan(v[first])) ++first;
  while (last > first && std::isnan(v[last - 1])) --last;
  if (first == w.size()) return false;
  for (size_t i = first; i < last; ++i) {
    if (std::isnan(v[i])) return false;  // interior null gap
  }
  for (size_t i = 0; i < first; ++i) v[i] = v[first];
  for (size_t i = last; i < w.size(); ++i) v[i] = v[last - 1];
  out.resize((size_t)kSpectralSamples);
  for (int i = 0; i < kSpectralSamples; ++i) {
    out[(size_t)i] = interp(w, v, kSpectralFirstNm + kSpectralStepNm * (double)i);
  }
  return true;
}

void multiply3(const double a[9], const double b[9], double out[9]) {
  double r[9];
  for (int i = 0; i < 3; ++i) {
    for (int c = 0; c < 3; ++c) {
      r[i * 3 + c] = a[i * 3] * b[c] + a[i * 3 + 1] * b[3 + c] + a[i * 3 + 2] * b[6 + c];
    }
  }
  std::copy(r, r + 9, out);
}

// Maximum infinity-norm condition number ||A||_inf * ||inv(A)||_inf accepted for synthesized 3x3 density matrices.
constexpr double kMaxMatrixCond = 200.0;
// Minimum determinant of the normalized 3x3 dye-spectrum Gram matrix (real C/M/Y dyes sit around 0.97-0.99;
// identical or collinear dye columns have determinant 0).
constexpr double kMinDyeGramDet = 1e-3;

double mat3_inf_norm(const double a[9]) {
  double best = 0.0;
  for (int r = 0; r < 3; ++r) {
    const double s = std::fabs(a[r * 3]) + std::fabs(a[r * 3 + 1]) + std::fabs(a[r * 3 + 2]);
    if (s > best) best = s;
  }
  return best;
}

// Inverts a 3x3 matrix and verifies both ||a * inv - I||_max <= kMaxInvResidual and a bounded condition number,
// rejecting rank-deficient or ill-conditioned systems (such as collinear dye columns whose nonlinear Beer-Lambert fit
// produces tiny numerical separation).
bool invert3_checked(const double a[9], double inv[9]) {
  if (!invert3(a, inv)) return false;
  const double cond = mat3_inf_norm(a) * mat3_inf_norm(inv);
  if (!std::isfinite(cond) || cond > kMaxMatrixCond) return false;
  double prod[9];
  multiply3(a, inv, prod);
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      const double want = (r == c) ? 1.0 : 0.0;
      const double diff = std::fabs(prod[r * 3 + c] - want);
      if (!std::isfinite(diff) || diff > kMaxInvResidual) return false;
    }
  }
  return true;
}

int measured_spectral_end(const FilmModel& film) {
  int end = kSpectralSamples;
  while (end > 0 && kSpectralFirstNm + kSpectralStepNm * (double)(end - 1) > film.measured_to_nm) --end;
  return end;
}

bool check_film_model_whole(const FilmModel& film, std::string& err) {
  if (!film.present) return err = "the bundle has no film_model", false;
  if (film.base.size() != (size_t)kSpectralSamples) {
    return err = "film_model.base_density is not on the 380-780 nm spectral grid", false;
  }
  for (double b : film.base) {
    if (!std::isfinite(b) || b < 0.0 || b > kMaxBaseDensity) {
      return err = "film_model.base_density must contain finite values between 0 and 10", false;
    }
  }
  if (film.log_exposure.size() < 2) {
    return err = "film_model.log_exposure must have two or more samples", false;
  }
  for (size_t i = 0; i < film.log_exposure.size(); ++i) {
    if (!std::isfinite(film.log_exposure[i])) return err = "film_model.log_exposure contains a non-finite value", false;
    if (i > 0 && !(film.log_exposure[i] > film.log_exposure[i - 1])) {
      return err = "film_model.log_exposure must be strictly ascending", false;
    }
  }
  for (int c = 0; c < 3; ++c) {
    if (film.dye[c].size() != (size_t)kSpectralSamples) {
      return err = "film_model.dye_density is not on the 380-780 nm spectral grid", false;
    }
    if (film.neutral[c].size() != film.log_exposure.size()) {
      return err = "film_model.neutral_dye_amounts does not match log_exposure", false;
    }
  }
  if (!std::isfinite(film.measured_to_nm) || film.measured_to_nm <= kSpectralFirstNm) {
    return err = "film_model has no measured wavelengths above 380 nm", false;
  }
  // Check that the three dye spectra are linearly independent over the measured wavelength span.
  const int end = measured_spectral_end(film);
  double norms[3] = {0.0, 0.0, 0.0};
  for (int c = 0; c < 3; ++c) {
    for (int w = 0; w < end; ++w) {
      const double v = film.dye[c][(size_t)w];
      if (!std::isfinite(v)) return err = "film_model.dye_density contains a non-finite value", false;
      norms[c] += v * v;
    }
    norms[c] = std::sqrt(norms[c]);
    if (!(norms[c] > 0.0 && std::isfinite(norms[c]))) {
      return err = "film_model dye " + std::to_string(c) + " has zero spectral density", false;
    }
  }
  double g[3][3] = {};
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      double dot = 0.0;
      for (int w = 0; w < end; ++w) dot += film.dye[i][(size_t)w] * film.dye[j][(size_t)w];
      g[i][j] = dot / (norms[i] * norms[j]);
    }
  }
  const double g_det = g[0][0] * (g[1][1] * g[2][2] - g[1][2] * g[2][1]) -
                       g[0][1] * (g[1][0] * g[2][2] - g[1][2] * g[2][0]) +
                       g[0][2] * (g[1][0] * g[2][1] - g[1][1] * g[2][0]);
  if (!(g_det > kMinDyeGramDet && std::isfinite(g_det))) {
    return err = "film_model's three dye spectra are not linearly independent", false;
  }
  return true;
}

bool bare_base_transmittance(const FilmModel& film, const std::vector<double> response[3], int end,
                             double base_trans[3], double resp_sum[3], std::string& err) {
  for (int c = 0; c < 3; ++c) {
    if (response[c].size() != (size_t)kSpectralSamples) {
      return err = "scanning channel " + std::to_string(c) + " response is not on the 380-780 nm spectral grid", false;
    }
    resp_sum[c] = 0.0;
    base_trans[c] = 0.0;
    for (int i = 0; i < kSpectralSamples; ++i) resp_sum[c] += response[c][(size_t)i];
    for (int i = 0; i < end; ++i) base_trans[c] += std::pow(10.0, -film.base[(size_t)i]) * response[c][(size_t)i];
    if (!(base_trans[c] > 0.0 && std::isfinite(base_trans[c]) && resp_sum[c] > 0.0 && std::isfinite(resp_sum[c]))) {
      return err = "the film base transmits no light in scanning channel " + std::to_string(c), false;
    }
  }
  return true;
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
  // Each layer's curve must rise with exposure and never drop substantially below its running maximum (matching
  // check_spektrafilm_print in print_material.cc).
  double first[3] = {0.0, 0.0, 0.0}, last[3] = {0.0, 0.0, 0.0};
  double highest[3] = {-INFINITY, -INFINITY, -INFINITY};
  for (size_t i = 0; i < le.size(); ++i) {
    const nlohmann::json& row = d["density_curves"][i];
    if (!row.is_array() || row.size() != 3) {
      return err = "data.density_curves row " + std::to_string(i) + " is not three numbers", false;
    }
    for (int c = 0; c < 3; ++c) {
      if (!row[(size_t)c].is_number() || !std::isfinite(row[(size_t)c].get<double>())) {
        return err = "data.density_curves row " + std::to_string(i) + " contains a non-finite value", false;
      }
      const double v = row[(size_t)c].get<double>();
      if (i == 0) first[c] = v;
      if (v < highest[c] - kMaxCurveDip) {
        return err = "layer " + std::to_string(c) + "'s density_curves falls with exposure", false;
      }
      highest[c] = std::max(highest[c], v);
      last[c] = v;
    }
  }
  for (int c = 0; c < 3; ++c) {
    if (!(last[c] - first[c] > kMinCurveRise)) {
      return err = "layer " + std::to_string(c) + "'s density_curves does not rise with exposure", false;
    }
  }
  return true;
}

}  // namespace

double synthetic_mid_apd(const ProfileBundle& bundle) {
  if (!bundle.density_brackets.empty() && bundle.density_matrix[kDensityApd].present) {
    return bracket_mid_apd(bundle, bundle.density_brackets[bundle.density_brackets.size() / 2]);
  }
  if (bundle.film_model.present && !bundle.film_model.log_exposure.empty() &&
      bundle.density_matrix[kDensityApd].present) {
    const FilmModel& fm = bundle.film_model;
    const double mid_le = std::clamp(0.0, fm.log_exposure.front(), fm.log_exposure.back());
    const double* f = bundle.density_matrix[kDensityApd].film_to_measure;
    double a = 0.0;
    for (int c = 0; c < 3; ++c) {
      if (fm.neutral[c].size() == fm.log_exposure.size()) {
        a += f[3 + c] * interp(fm.log_exposure, fm.neutral[c], mid_le);
      }
    }
    if (std::isfinite(a)) return a;
  }
  if (bundle.grey_balance.present && !bundle.grey_balance.apd[1].empty()) {
    return 0.5 * (bundle.grey_balance.apd[1].front() + bundle.grey_balance.apd[1].back());
  }
  return 0.0;
}

bool parse_spektrafilm_film_model(const std::string& json_text, const std::string& fallback_id, FilmModel& out,
                                  std::string& err) {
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
  film.name = sanitize_utf8(info_string(info, "stock", fallback_id));
  if (film.name.empty()) film.name = "custom_film";
  if (!resample_film_column(d["base_density"], -1, w, film.base, true)) {
    return err = "data.base_density is missing, malformed, has an interior null, or is outside [0, 10]", false;
  }
  for (int c = 0; c < 3; ++c) {
    if (!resample_film_column(d["channel_density"], c, w, film.dye[c], false)) {
      return err = "data.channel_density is missing, malformed, or has an interior null", false;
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
  out = std::move(film);
  return true;
}

bool synthesize_apd_density_matrix(const FilmModel& film, const std::vector<double> response[3], DensityMatrix& out,
                                   std::string& err) {
  if (!check_film_model_whole(film, err)) return false;
  for (int c = 0; c < 3; ++c) {
    if (response[c].size() != (size_t)kSpectralSamples) {
      return err = "scanning channel " + std::to_string(c) + " response is not on the 380-780 nm spectral grid", false;
    }
  }

  double q_light[9], light_to_film[9];
  if (!film_to_print_density(film, response, q_light, err, "the scanning light's channel")) return false;
  if (!invert3_checked(q_light, light_to_film)) {
    return err = "the scanning light's channel responses do not separate this film's dyes", false;
  }

  // Neutral-slope normalisation F = kApdGreenScale * diag(s_G / s_R, 1, s_G / s_B): maps the film's neutral dye scale
  // onto equal contrast on the APD green scale while keeping P * M = Q * L faithful to true printing density for
  // saturated colours.
  const size_t n_le = film.log_exposure.size();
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
  if (!(sxx > 0.0)) return err = "film_model.log_exposure has zero span", false;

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
      kApdGreenScale * (slopes[1] / slopes[0]), 0.0, 0.0,
      0.0, kApdGreenScale, 0.0,
      0.0, 0.0, kApdGreenScale * (slopes[1] / slopes[2]),
  };
  double m_mat[9], inv_m[9];
  multiply3(f_mat, light_to_film, m_mat);
  if (!invert3_checked(m_mat, inv_m)) {
    return err = "the film's print-balance density matrix cannot be inverted", false;
  }
  for (int r = 0; r < 3; ++r) {
    const double psi = inv_m[r * 3] + inv_m[r * 3 + 1] + inv_m[r * 3 + 2];
    if (!(psi > 0.0 && std::isfinite(psi))) {
      return err = "the film's print-balance density matrix has a non-positive grey direction", false;
    }
  }

  DensityMatrix dm;
  dm.present = true;
  for (int k = 0; k < 9; ++k) {
    dm.light_to_film[k] = light_to_film[k];
    dm.film_to_measure[k] = f_mat[k];
    dm.m[k] = m_mat[k];
  }
  dm.target_curves = "datasheet neutral density (no standard density calibration)";
  out = std::move(dm);
  return true;
}

bool synthesize_grey_balance_curves(const FilmModel& film, const std::vector<double> response[3],
                                    const double film_to_apd[9], GreyBalanceCurves& out, std::string& err,
                                    double* mid_light_out) {
  if (!check_film_model_whole(film, err)) return false;
  for (int k = 0; k < 9; ++k) {
    if (!std::isfinite(film_to_apd[k])) return err = "film_to_apd contains a non-finite entry", false;
  }

  const int end = measured_spectral_end(film);
  double base_trans[3] = {0.0, 0.0, 0.0}, resp_sum[3] = {0.0, 0.0, 0.0};
  if (!bare_base_transmittance(film, response, end, base_trans, resp_sum, err)) return false;

  const size_t n = film.log_exposure.size();
  std::vector<double> a_all(n, 0.0);
  std::vector<double> dl_all[3];
  for (int c = 0; c < 3; ++c) dl_all[c].assign(n, 0.0);
  std::vector<bool> a_ok(n, true);
  std::vector<bool> ch_ok[3] = {std::vector<bool>(n, true), std::vector<bool>(n, true), std::vector<bool>(n, true)};

  for (size_t i = 0; i < n; ++i) {
    const double dye_amt[3] = {film.neutral[0][i], film.neutral[1][i], film.neutral[2][i]};
    a_all[i] = film_to_apd[3] * dye_amt[0] + film_to_apd[4] * dye_amt[1] + film_to_apd[5] * dye_amt[2];
    if (!std::isfinite(a_all[i])) {
      a_ok[i] = false;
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
        ch_ok[c][i] = false;
        continue;
      }
      dl_all[c][i] = -std::log10(t / base_trans[c]);
      if (!std::isfinite(dl_all[c][i])) ch_ok[c][i] = false;
    }
  }

  // Peak dA/dh across valid consecutive samples, used to reject flat D_min toes and regularized shoulder rollovers
  // independently of log_exposure sample spacing.
  double max_a_slope = 0.0;
  for (size_t i = 1; i < n; ++i) {
    if (!a_ok[i - 1] || !a_ok[i]) continue;
    const double dh = film.log_exposure[i] - film.log_exposure[i - 1];
    if (dh > 0.0) max_a_slope = std::max(max_a_slope, (a_all[i] - a_all[i - 1]) / dh);
  }
  if (!(max_a_slope > 0.0) || !std::isfinite(max_a_slope)) {
    return err = "the film's neutral density curve does not rise with exposure", false;
  }
  const double min_a_slope = 0.02 * max_a_slope;

  GreyBalanceCurves gb;
  gb.start = kGreyGridStart;
  gb.step = kGreyGridStep;

  for (int c = 0; c < 3; ++c) {
    double max_dl_slope = 0.0;
    for (size_t i = 1; i < n; ++i) {
      if (!a_ok[i - 1] || !a_ok[i] || !ch_ok[c][i - 1] || !ch_ok[c][i]) continue;
      const double dh = film.log_exposure[i] - film.log_exposure[i - 1];
      if (dh > 0.0) max_dl_slope = std::max(max_dl_slope, (dl_all[c][i] - dl_all[c][i - 1]) / dh);
    }
    if (!(max_dl_slope > 0.0) || !std::isfinite(max_dl_slope)) {
      return err = "channel " + std::to_string(c) + "'s light density does not rise with exposure", false;
    }
    const double min_dl_slope = 0.02 * max_dl_slope;

    // Longest contiguous segment where both green APD A and channel c's light density rise above 2% of peak slope.
    size_t best_lo = 0, best_hi = 0, cur_lo = 0;
    bool in_seg = false;
    for (size_t i = 1; i < n; ++i) {
      const double dh = film.log_exposure[i] - film.log_exposure[i - 1];
      const bool rising = a_ok[i - 1] && a_ok[i] && ch_ok[c][i - 1] && ch_ok[c][i] && dh > 0.0 &&
                          (a_all[i] - a_all[i - 1]) / dh > min_a_slope &&
                          (dl_all[c][i] - dl_all[c][i - 1]) / dh > min_dl_slope;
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
      return err = "channel " + std::to_string(c) +
                   " of the film's neutral curve has no strictly rising region under this scanning light",
             false;
    }

    const size_t seg_n = best_hi - best_lo + 1;
    std::vector<double> a_core(seg_n), dl_core(seg_n);
    for (size_t k = 0; k < seg_n; ++k) {
      a_core[k] = a_all[best_lo + k];
      dl_core[k] = dl_all[c][best_lo + k];
    }

    // End tangent slopes over a ~0.10 light-density span (or the full core if narrower) for smooth extrapolation.
    size_t lo_j = 1;
    while (lo_j + 1 < seg_n && dl_core[lo_j] - dl_core[0] < 0.10) ++lo_j;
    const double slope_lo = (a_core[lo_j] - a_core[0]) / (dl_core[lo_j] - dl_core[0]);

    size_t hi_j = seg_n - 2;
    while (hi_j > 0 && dl_core.back() - dl_core[hi_j] < 0.10) --hi_j;
    const double slope_hi = (a_core.back() - a_core[hi_j]) / (dl_core.back() - dl_core[hi_j]);

    if (!(slope_lo > 0.0 && std::isfinite(slope_lo) && slope_hi > 0.0 && std::isfinite(slope_hi))) {
      return err = "channel " + std::to_string(c) + "'s grey balance curve has a non-positive end slope", false;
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
        return err = "channel " + std::to_string(c) + "'s grey balance curve is not finite", false;
      }
      gb.apd[c][(size_t)k] = a_val;
    }
    for (int k = 1; k < kGreyGridPoints; ++k) {
      if (!(gb.apd[c][(size_t)k] > gb.apd[c][(size_t)k - 1])) {
        return err = "channel " + std::to_string(c) + "'s grey balance curve is not strictly rising", false;
      }
    }
  }

  if (mid_light_out) {
    const double mid_le = std::clamp(0.0, film.log_exposure.front(), film.log_exposure.back());
    double mid_dye[3] = {0.0, 0.0, 0.0};
    for (int c = 0; c < 3; ++c) mid_dye[c] = interp(film.log_exposure, film.neutral[c], mid_le);
    const double mid_a = film_to_apd[3] * mid_dye[0] + film_to_apd[4] * mid_dye[1] + film_to_apd[5] * mid_dye[2];
    std::vector<double> gx((size_t)kGreyGridPoints);
    for (int k = 0; k < kGreyGridPoints; ++k) gx[(size_t)k] = gb.start + gb.step * (double)k;
    for (int c = 0; c < 3; ++c) {
      double t = 0.0;
      for (int w = 0; w < end; ++w) {
        const double dd = mid_dye[0] * film.dye[0][(size_t)w] + mid_dye[1] * film.dye[1][(size_t)w] +
                          mid_dye[2] * film.dye[2][(size_t)w] + film.base[(size_t)w];
        t += std::pow(10.0, -dd) * response[c][(size_t)w];
      }
      mid_light_out[c] = (t > 0.0 && std::isfinite(t)) ? -std::log10(t / base_trans[c]) : interp(gb.apd[c], gx, mid_a);
    }
  }

  gb.present = true;
  gb.synthesized = true;
  out = std::move(gb);
  return true;
}

bool synthesize_film_base_colour(const FilmModel& film, const std::vector<double> response[3],
                                 const ProfileBundle* donor, double film_base_avg_d[3], float film_base_avg[3],
                                 int profile_film_base_rgb[3], std::string& err) {
  if (!check_film_model_whole(film, err)) return false;
  const int end = measured_spectral_end(film);
  double base_trans[3] = {0.0, 0.0, 0.0}, resp_sum[3] = {0.0, 0.0, 0.0};
  if (!bare_base_transmittance(film, response, end, base_trans, resp_sum, err)) return false;

  if (donor && donor->has_film_base && donor->film_model.present &&
      donor->film_model.base.size() == (size_t)kSpectralSamples) {
    const int d_end = measured_spectral_end(donor->film_model);
    double donor_trans[3] = {0.0, 0.0, 0.0}, donor_sum[3] = {0.0, 0.0, 0.0};
    std::string donor_err;
    if (bare_base_transmittance(donor->film_model, response, d_end, donor_trans, donor_sum, donor_err)) {
      bool ok = true;
      double scaled[3] = {0.0, 0.0, 0.0};
      for (int c = 0; c < 3; ++c) {
        scaled[c] = donor->film_base_avg_d[c] * (base_trans[c] / donor_trans[c]);
        if (!(scaled[c] > 0.0 && std::isfinite(scaled[c]))) ok = false;
      }
      if (ok) {
        for (int c = 0; c < 3; ++c) {
          const double v = std::max(1.0, scaled[c]);
          film_base_avg_d[c] = v;
          film_base_avg[c] = (float)v;
          profile_film_base_rgb[c] = std::max(1, (int)std::lround(v));
        }
        return true;
      }
    }
  }

  const double rel[3] = {base_trans[0] / resp_sum[0], base_trans[1] / resp_sum[1], base_trans[2] / resp_sum[2]};
  const double peak = std::max({rel[0], rel[1], rel[2]});
  if (!(peak > 0.0 && std::isfinite(peak))) {
    return err = "the film base has no positive transmittance under the scanning light", false;
  }
  for (int c = 0; c < 3; ++c) {
    const double v = std::max(1.0, 25000.0 * rel[c] / peak);
    film_base_avg_d[c] = v;
    film_base_avg[c] = (float)v;
    profile_film_base_rgb[c] = std::max(1, (int)std::lround(v));
  }
  return true;
}

bool synthesize_bundle_grey_balance(ProfileBundle& bundle, std::string& err, const ProfileBundle* donor) {
  if (!check_film_model_whole(bundle.film_model, err)) return false;

  std::vector<double> response[3];
  if (bundle.input_space == InputSpace::kRec2020Linear) {
    d65_rec2020_response(response);
  } else {
    if (!bundle_led_spectra(bundle.light_source_json, response, err)) return false;
  }

  ProfileBundle updated = bundle;
  if (!updated.density_matrix[kDensityApd].present) {
    if (!synthesize_apd_density_matrix(updated.film_model, response, updated.density_matrix[kDensityApd], err)) {
      return false;
    }
    updated.has_standard_density = false;
  }

  nlohmann::ordered_json fit_j = nlohmann::ordered_json::parse(updated.density_fit_json, nullptr, false);
  if (!fit_j.is_object()) fit_j = nlohmann::ordered_json::object();
  if (!fit_j.contains("film_dye_spectra") || !fit_j["film_dye_spectra"].is_string() ||
      fit_j["film_dye_spectra"].get<std::string>().empty()) {
    const std::string safe_name = sanitize_utf8(updated.film_model.name.empty() ? "custom_film" : updated.film_model.name);
    fit_j["film_dye_spectra"] = safe_name;
    fit_j["film_dye_spectra_source"] = "film_model (runtime synthesis)";
    updated.density_fit_json = fit_j.dump(-1, ' ', false, nlohmann::ordered_json::error_handler_t::replace);
  }

  if (!updated.grey_balance.present) {
    if (!synthesize_grey_balance_curves(updated.film_model, response,
                                        updated.density_matrix[kDensityApd].film_to_measure, updated.grey_balance,
                                        err)) {
      return false;
    }
  }

  if (!updated.has_film_base_colour()) {
    if (!synthesize_film_base_colour(updated.film_model, response, donor, updated.film_base_avg_d,
                                     updated.film_base_avg, updated.profile_film_base_rgb, err)) {
      return false;
    }
    if (donor && donor->has_film_base) {
      updated.film_base_shutter = donor->film_base_shutter;
      updated.film_base_iso = donor->film_base_iso;
    }
  }

  bundle = std::move(updated);
  return true;
}

bool make_unprofiled_film_bundle(const FilmModel& film, const std::string& key_stem, const std::string& source_path,
                                 const ProfileBundle& ref_bundle, ProfileBundle& out, std::string& err) {
  const bool white_light = ref_bundle.input_space == InputSpace::kRec2020Linear;
  ProfileBundle b;
  const std::string raw_stem = !key_stem.empty() ? key_stem : (!film.name.empty() ? film.name : "custom_film");
  const std::string stem = sanitize_utf8(raw_stem);
  b.key = stem + (white_light ? "-D65" : "-TriLED");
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
  b.has_film_base = false;
  b.has_scene_profiles = false;
  b.has_standard_density = false;
  b.donor_bundle_key = ref_bundle.key;
  b.film_model = film;
  b.film_model.name = sanitize_utf8(b.film_model.name.empty() ? stem : b.film_model.name);

  nlohmann::ordered_json fit_j;
  fit_j["film_dye_spectra"] = b.film_model.name;
  fit_j["film_dye_spectra_source"] = "datasheet film_model (runtime synthesis)";
  b.density_fit_json = fit_j.dump(-1, ' ', false, nlohmann::ordered_json::error_handler_t::replace);

  if (!synthesize_bundle_grey_balance(b, err, &ref_bundle)) return false;

  // Bracketless print-only bundle: targets and density_brackets stay empty (zero tilt, synthetic mid-grey anchor).
  out = std::move(b);
  return true;
}

bool is_generic_c41_stock(const std::string& name) {
  const std::string s = lower_ascii(name);
  return s == "c41" || s == "generic_c41";
}

bool make_generic_c41_bundle(const ProfileBundle& ref_bundle, ProfileBundle& out, std::string& err) {
  if (!ref_bundle.film_model.present) {
    return err = "the reference profile bundle has no C-41 film_model to derive the generic C-41 baseline from", false;
  }
  FilmModel film = ref_bundle.film_model;
  film.name = "generic_c41";
  film.layers = LayerResponse{};
  return make_unprofiled_film_bundle(film, "GenericC41", "[generic C-41 baseline]", ref_bundle, out, err);
}

bool is_film_stock_file(const std::string& name) {
  return name.find_first_of("/\\") != std::string::npos || (name.size() > 5 && ends_with_ci(name, ".json"));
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
  FilmModel film;
  if (!parse_spektrafilm_film_model(json_text, id, film, err)) return false;
  return make_unprofiled_film_bundle(film, !id.empty() ? id : film.name, source_path, ref_bundle, out, err);
}

}  // namespace negicc
