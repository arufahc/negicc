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

// A TriLED scan under another RGB light than the profile's (light_adapt.h).

#include "print/light_adapt.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "nlohmann/json.hpp"

#include "print/print_material.h"

namespace negicc {

namespace {

struct BuiltInLight {
  const char* name;
  double peak_nm[3];
};

// scanlight: the open hardware RGB light for camera scanning (jackw01), whose LEDs are 665, 525 and 450 nm by its
// documentation.
// coolscan: Nikon Coolscan RGB LED film scanners (LS-4000, LS-5000, Coolscan V / LS-50, LS-8000, LS-9000), whose
// narrowband RGB LEDs peak near 650, 540 and 450 nm (measured 640-660, 535-545 and 440-460 nm across Coolscan models).
constexpr BuiltInLight kBuiltInLights[] = {
    {"scanlight", {665.0, 525.0, 450.0}},
    {"coolscan", {650.0, 540.0, 450.0}},
};

constexpr double kMinPeakNm = 400.0, kMaxPeakNm = 720.0;   // the film models' data lies between
constexpr double kMinFwhmNm = 2.0, kMaxFwhmNm = 120.0;
// The floor of a transmittance relative to the clip before its logarithm: a quarter of a 16-bit code.
constexpr double kMinRelative = 0.25 / 65535.0;

std::string lower(std::string s) {
  for (char& ch : s) ch = (char)std::tolower((unsigned char)ch);
  return s;
}

std::string number(double v) {
  char buf[40];
  snprintf(buf, sizeof buf, "%.9g", v);
  return buf;
}

// The 5 nm running mean of a spectrum (the window cut at the grid's ends).
std::vector<double> running_mean(const std::vector<double>& v) {
  const int n = (int)v.size();
  std::vector<double> out(v.size());
  for (int i = 0; i < n; ++i) {
    double sum = 0.0;
    int count = 0;
    for (int k = std::max(0, i - 2); k <= std::min(n - 1, i + 2); ++k) {
      sum += v[(size_t)k];
      ++count;
    }
    out[(size_t)i] = sum / count;
  }
  return out;
}

// spectrum at wavelength nm, linear between its samples and 0 beyond the grid.
double spectrum_at(const std::vector<double>& v, double nm) {
  const double x = (nm - kSpectralFirstNm) / kSpectralStepNm;
  if (!(x >= 0.0) || !(x <= (double)(v.size() - 1))) return 0.0;
  const size_t i = std::min((size_t)x, v.size() - 2);
  const double t = x - (double)i;
  return v[i] * (1.0 - t) + v[i + 1] * t;
}

}  // namespace

std::string tri_light_names() {
  std::string out;
  for (const BuiltInLight& l : kBuiltInLights) {
    if (!out.empty()) out += ", ";
    out += std::string(l.name) + " (" + number(l.peak_nm[0]) + ", " + number(l.peak_nm[1]) + ", " +
           number(l.peak_nm[2]) + " nm)";
  }
  return out;
}

bool parse_light_source(const std::string& value, std::string& name, TriLight& light, bool& has_light,
                        std::string& why) {
  light = TriLight{};
  has_light = false;
  const size_t first = value.find(',');
  name = value.substr(0, first);
  if (first == std::string::npos) return true;
  const std::string keys = "light, r_nm, g_nm, b_nm, r_width, g_width, b_width";
  if (name != "tri") {
    return why = "\"" + name + "\" takes no settings: " + keys + " give the LEDs of a TriLED scan's light (tri,<key>="
                 "<value>,...)", false;
  }
  static const char* const kPeakKeys[3] = {"r_nm", "g_nm", "b_nm"};
  static const char* const kWidthKeys[3] = {"r_width", "g_width", "b_width"};
  size_t at = first + 1;
  while (at <= value.size()) {
    const size_t comma = std::min(value.find(',', at), value.size());
    const std::string item = value.substr(at, comma - at);
    at = comma + 1;
    const size_t eq = item.find('=');
    if (eq == std::string::npos || eq == 0) {
      return why = "tri: \"" + item + "\" is not <key>=<value> (its keys: " + keys + ")", false;
    }
    const std::string key = item.substr(0, eq), text = item.substr(eq + 1);
    if (key == "light") {
      if (!light.name.empty()) return why = "tri: \"light\" is given twice", false;
      for (const BuiltInLight& l : kBuiltInLights) {
        if (lower(text) == l.name) light.name = l.name;
      }
      if (light.name.empty()) {
        return why = "tri: no light \"" + text + "\" (the lights: " + tri_light_names() + ")", false;
      }
      has_light = true;
      continue;
    }
    double* slot = nullptr;
    bool width = false;
    for (int c = 0; c < 3; ++c) {
      if (key == kPeakKeys[c]) slot = &light.peak_nm[c];
      if (key == kWidthKeys[c]) slot = &light.fwhm_nm[c], width = true;
    }
    if (!slot) return why = "tri takes no key \"" + key + "\" (its keys: " + keys + ")", false;
    if (!std::isnan(*slot)) return why = "tri: \"" + key + "\" is given twice", false;
    char* end = nullptr;
    const double x = text.empty() ? NAN : std::strtod(text.c_str(), &end);
    // Plain decimal numbers only: strtod alone takes "0x1p9", "inf" and leading blanks.
    const bool plain = !text.empty() && text.find_first_not_of("0123456789.") == std::string::npos;
    if (!plain || end != text.c_str() + text.size() || !std::isfinite(x)) {
      return why = "tri: the value of " + key + ", \"" + text + "\", is not a number of nanometres", false;
    }
    const double lo = width ? kMinFwhmNm : kMinPeakNm, hi = width ? kMaxFwhmNm : kMaxPeakNm;
    if (x < lo || x > hi) {
      return why = "tri: " + key + " is an LED's " + (width ? "width at half maximum, " : "peak wavelength, ") +
                   number(lo) + " to " + number(hi) + " nm (given " + text + ")", false;
    }
    *slot = x;
    has_light = true;
  }
  return true;
}

std::string tri_light_settings(const TriLight& light) {
  std::string out;
  const auto add = [&out](const std::string& item) { out += (out.empty() ? "" : ",") + item; };
  if (!light.name.empty()) add("light=" + light.name);
  static const char* const kPeakKeys[3] = {"r_nm", "g_nm", "b_nm"};
  static const char* const kWidthKeys[3] = {"r_width", "g_width", "b_width"};
  for (int c = 0; c < 3; ++c) {
    if (!std::isnan(light.peak_nm[c])) add(std::string(kPeakKeys[c]) + "=" + number(light.peak_nm[c]));
  }
  for (int c = 0; c < 3; ++c) {
    if (!std::isnan(light.fwhm_nm[c])) add(std::string(kWidthKeys[c]) + "=" + number(light.fwhm_nm[c]));
  }
  return out;
}

bool bundle_led_spectra(const std::string& light_source_json, std::vector<double> led[3], std::string& why) {
  const nlohmann::json j = nlohmann::json::parse(light_source_json, nullptr, false);
  if (!j.is_object() || !j.contains("led_spectra") || !j["led_spectra"].is_object()) {
    return why = "the bundle's light_source records no led_spectra", false;
  }
  const nlohmann::json& spectra = j["led_spectra"];
  const char* keys[3] = {"red", "green", "blue"};
  for (int c = 0; c < 3; ++c) {
    led[c].clear();
    const bool is_list = spectra.contains(keys[c]) && spectra[keys[c]].is_array() &&
                         spectra[keys[c]].size() == (size_t)kSpectralSamples;
    double sum = 0.0;
    bool numbers = is_list;
    for (size_t i = 0; numbers && i < (size_t)kSpectralSamples; ++i) {
      const nlohmann::json& v = spectra[keys[c]][i];
      numbers = v.is_number() && std::isfinite(v.get<double>()) && v.get<double>() >= 0.0;
      if (numbers) {
        led[c].push_back(v.get<double>());
        sum += led[c].back();
      }
    }
    if (!numbers || !(sum > 0.0)) {
      return why = std::string("the bundle's light_source.led_spectra.") + keys[c] + " is not " +
                   std::to_string(kSpectralSamples) + " numbers, none below 0 and one above",
             false;
    }
  }
  return true;
}

bool led_peak_and_width(const std::vector<double>& led, double& peak_nm, double& fwhm_nm) {
  if (led.size() != (size_t)kSpectralSamples) return false;
  const std::vector<double> s = running_mean(led);
  const int n = (int)s.size();
  const int top = (int)(std::max_element(s.begin(), s.end()) - s.begin());
  if (!(s[(size_t)top] > 0.0) || top == 0 || top == n - 1) return false;
  // The vertex of the parabola through the largest sample and its neighbours.
  const double a = s[(size_t)top - 1], b = s[(size_t)top], d = s[(size_t)top + 1];
  const double bend = a - 2.0 * b + d;
  const double shift = bend < 0.0 ? 0.5 * (a - d) / bend : 0.0;
  peak_nm = kSpectralFirstNm + kSpectralStepNm * (top + std::clamp(shift, -0.5, 0.5));
  // The half maximum's crossings nearest the peak on either side, linear between samples.
  const double half = 0.5 * b;
  int lo = top, hi = top;
  while (lo > 0 && s[(size_t)lo] > half) --lo;
  while (hi < n - 1 && s[(size_t)hi] > half) ++hi;
  if (s[(size_t)lo] > half || s[(size_t)hi] > half) return false;
  const double left = lo + (half - s[(size_t)lo]) / (s[(size_t)lo + 1] - s[(size_t)lo]);
  const double right = hi - (half - s[(size_t)hi]) / (s[(size_t)hi - 1] - s[(size_t)hi]);
  fwhm_nm = kSpectralStepNm * (right - left);
  return fwhm_nm > 0.0;
}

std::vector<double> moved_led(const std::vector<double>& led, double peak_nm, double fwhm_nm, double to_peak_nm,
                              double to_fwhm_nm) {
  const double stretch = fwhm_nm / to_fwhm_nm;
  std::vector<double> out((size_t)kSpectralSamples);
  for (int w = 0; w < kSpectralSamples; ++w) {
    const double nm = kSpectralFirstNm + kSpectralStepNm * w;
    out[(size_t)w] = spectrum_at(led, peak_nm + (nm - to_peak_nm) * stretch);
  }
  return out;
}

bool light_adaptation_matrix(const FilmModel& film, const std::vector<double> profile_led[3],
                             const std::vector<double> scan_led[3], double c[9], std::string& why) {
  double q_profile[9], q_scan[9], inv_scan[9];
  if (!film_to_print_density(film, profile_led, q_profile, why, "the profile's LED") ||
      !film_to_print_density(film, scan_led, q_scan, why, "the scanning light's LED")) {
    return false;
  }
  if (!invert3(q_scan, inv_scan)) {
    return why = "the scanning light's densities do not determine the film's dye amounts (its LEDs read the same dye)",
           false;
  }
  for (int r = 0; r < 3; ++r) {
    for (int k = 0; k < 3; ++k) {
      double v = 0.0;
      for (int m = 0; m < 3; ++m) v += q_profile[r * 3 + m] * inv_scan[m * 3 + k];
      if (!std::isfinite(v)) return why = "the matrix between the two lights is not finite", false;
      c[r * 3 + k] = v;
    }
  }
  return true;
}

bool make_light_adaptation(const ProfileBundle& bundle, const TriLight& light, LightAdaptation& out,
                           std::string& why) {
  out = LightAdaptation{};
  if (!bundle.film_model.present) {
    return why = "the bundle has no film_model: the film's dyes give the densities of another light", false;
  }
  std::vector<double> profile_led[3], scan_led[3];
  if (!bundle_led_spectra(bundle.light_source_json, profile_led, why)) return false;
  for (int ch = 0; ch < 3; ++ch) {
    if (!led_peak_and_width(profile_led[ch], out.profile_peak_nm[ch], out.profile_fwhm_nm[ch])) {
      return why = "the bundle's light_source.led_spectra has no peak with a width inside 380 to 780 nm", false;
    }
    // What the light does not give is its named light's, and without one the profile's own.
    out.peak_nm[ch] = out.profile_peak_nm[ch];
    for (const BuiltInLight& l : kBuiltInLights) {
      if (light.name == l.name) out.peak_nm[ch] = l.peak_nm[ch];
    }
    if (!std::isnan(light.peak_nm[ch])) out.peak_nm[ch] = light.peak_nm[ch];
    out.fwhm_nm[ch] = !std::isnan(light.fwhm_nm[ch]) ? light.fwhm_nm[ch] : out.profile_fwhm_nm[ch];
  }
  if (!(out.peak_nm[0] > out.peak_nm[1] && out.peak_nm[1] > out.peak_nm[2])) {
    return why = "the light's LEDs peak at " + number(out.peak_nm[0]) + " (red), " + number(out.peak_nm[1]) +
                 " (green) and " + number(out.peak_nm[2]) + " nm (blue): each must be shorter than the one before it",
           false;
  }
  // The profile's LEDs moved to the light's peaks: the same shape, the width scaled when one is given.
  bool same = true;
  for (int ch = 0; ch < 3; ++ch) {
    same = same && out.peak_nm[ch] == out.profile_peak_nm[ch] && out.fwhm_nm[ch] == out.profile_fwhm_nm[ch];
    scan_led[ch] = moved_led(profile_led[ch], out.profile_peak_nm[ch], out.profile_fwhm_nm[ch], out.peak_nm[ch],
                             out.fwhm_nm[ch]);
    double sum = 0.0, beyond = 0.0;
    for (int w = 0; w < kSpectralSamples; ++w) {
      sum += scan_led[ch][(size_t)w];
      if (kSpectralFirstNm + kSpectralStepNm * w > bundle.film_model.measured_to_nm) beyond += scan_led[ch][(size_t)w];
    }
    if (!(sum > 0.0)) {
      return why = std::string("the light's ") + (ch == 0 ? "red" : ch == 1 ? "green" : "blue") +
                   " LED lies outside 380 to 780 nm", false;
    }
    if (beyond > 0.01 * sum && out.note.empty()) {
      char buf[160];
      snprintf(buf, sizeof buf, "%.0f %% of the %s LED lies beyond the film model's measured data (to %.0f nm), where "
               "the model takes the film as opaque", 100.0 * beyond / sum, ch == 0 ? "red" : ch == 1 ? "green" : "blue",
               bundle.film_model.measured_to_nm);
      out.note = buf;
    }
  }
  if (!same && !light_adaptation_matrix(bundle.film_model, profile_led, scan_led, out.c, why)) return false;
  out.identity = true;
  for (int k = 0; k < 9; ++k) out.identity = out.identity && out.c[k] == (k % 4 == 0 ? 1.0 : 0.0);
  out.light = light;
  out.on = true;
  return true;
}

void adapt_light_pixels(const double c[9], const double* x, uint16_t* pixels, size_t count, int channels,
                        double white) {
  if (!pixels || !(white > 0.0)) return;
  bool has_x = false;
  for (int k = 0; x && k < 9; ++k) has_x = has_x || x[k] != (k % 4 == 0 ? 1.0 : 0.0);
  float cf[9], xf[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1}, back[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  for (int k = 0; k < 9; ++k) cf[k] = (float)c[k];
  if (has_x) {
    double inv[9];
    if (!invert3(x, inv)) return;
    for (int k = 0; k < 9; ++k) {
      xf[k] = (float)(x[k] / white);
      back[k] = (float)(inv[k] * white);
    }
  }
  // Without a crosstalk correction a pixel's logarithms are its three codes': one table serves.
  std::vector<float> log_of;
  if (!has_x) {
    log_of.resize(65536);
    for (int v = 0; v < 65536; ++v) log_of[(size_t)v] = (float)std::log(std::max(v / white, kMinRelative));
  }
  const float floor = (float)kMinRelative, w = (float)white;
  const ptrdiff_t n = (ptrdiff_t)count;
  #pragma omp parallel for schedule(static)
  for (ptrdiff_t i = 0; i < n; ++i) {
    uint16_t* px = pixels + (size_t)i * (size_t)channels;
    float l[3];
    if (has_x) {
      const float p[3] = {(float)px[0], (float)px[1], (float)px[2]};
      for (int k = 0; k < 3; ++k) {
        l[k] = logf(fmaxf(xf[k * 3] * p[0] + xf[k * 3 + 1] * p[1] + xf[k * 3 + 2] * p[2], floor));
      }
    } else {
      for (int k = 0; k < 3; ++k) l[k] = log_of[px[k]];
    }
    float z[3];
    for (int k = 0; k < 3; ++k) z[k] = expf(cf[k * 3] * l[0] + cf[k * 3 + 1] * l[1] + cf[k * 3 + 2] * l[2]);
    for (int k = 0; k < 3; ++k) {
      const float v = has_x ? back[k * 3] * z[0] + back[k * 3 + 1] * z[1] + back[k * 3 + 2] * z[2] : w * z[k];
      px[k] = (uint16_t)std::lround(fminf(fmaxf(v, 0.0f), 65535.0f));
    }
  }
}

void adapt_light_rgb(const double c[9], double white, const double in[3], double out[3]) {
  double l[3];
  for (int k = 0; k < 3; ++k) l[k] = std::log(std::max(in[k] / white, kMinRelative));
  for (int k = 0; k < 3; ++k) out[k] = white * std::exp(c[k * 3] * l[0] + c[k * 3 + 1] * l[1] + c[k * 3 + 2] * l[2]);
}

}  // namespace negicc
