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

// The virtual negative (--material virtual; DESIGN.md 7): a scene's colours as a film stock would record them, in the
// units the print chain reads a scan in (film RGB after the front: the film base at n0), so that the print (section 5)
// takes it as it takes a scan. Three steps, each from the profile bundle:
//
//   1. The layers' exposures. A colour gives each of the film's three layers an exposure by its chromaticity
//      (film_model.layer_response: the stock's layer sensitivities, as spektrafilm computes them), scaled so that a
//      neutral at the scene's mid grey gives 1 in every layer.
//   2. The dye. Each layer's curve turns its exposure into an amount of dye. The curves are the bundle's measured grey
//      scale (density_matrices.grey_balance_curves) as dye amounts, laid along the film model's neutral scale in the
//      red light channel as the exposure axis: at log exposure h the grey is the measured grey whose red density is
//      the model's at h. So a grey of the scene has the densities the print chain calls grey at every exposure, and
//      prints neutral with the print's gains at 1; nothing is searched.
//   3. The inter-layer effect (layer_response.interlayer, when the bundle has it): the dye a layer forms holds back
//      the exposure of every layer, as spektrafilm models the film's DIR couplers, here without the spread across the
//      picture. The curves before the effect are those that give step 2's curves back on a grey, so a grey is
//      unchanged and a colour's layers move apart (more saturation).
//
// Then the dye amounts become the scanning light's densities above the base (the inverse of light_to_film) and the
// value a scan would read: n0 10^-D.
//
// Film that got no light reads near the base, not at it: the measured grey scale, followed down to the model's least
// red density, ends there at these densities above the base (R, G, B): Portra 400 -0.001, -0.019, -0.010; Portra 160
// -0.001, -0.009, +0.024; Ektar 100 -0.001, -0.012, +0.115. All are below the knee, so the print takes such film as
// it takes a scan's thinnest.
//
// Not modelled: grain, halation, the spread of the inter-layer effect, and the film's glare.

#ifndef NEGICC_VIRTUAL_NEGATIVE_H
#define NEGICC_VIRTUAL_NEGATIVE_H

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "profiles/profile_bundle.h"

namespace negicc {

// Linear ROMM RGB (ISO 22028-2) to XYZ relative to D50, as the ROMM specification rounds it: the space the scene is
// decoded to (load_scene_raw).
constexpr double kRommToXyz[9] = {0.7977, 0.1352, 0.0313, 0.2880, 0.7119, 0.0001, 0.0, 0.0, 0.8249};
// The least exposure a layer is given (log10 -10): below the film model's first sample, where the curves are flat.
constexpr float kVirtualLeastExposure = 1e-10f;

// A film stock ready to expose (make_virtual_film).
struct VirtualFilm {
  double n0 = 1.0;                       // the value the film base reads (normalization_target / 65535)
  double h_first = 0.0, h_step = 1.0;    // the curves' log10 exposure grid: h_first + h_step i
  std::vector<float> dye[3];             // step 2's curves: the dye amount of each layer on that grid
  std::vector<float> dye_before[3];      // step 3's: the curves before the inter-layer effect (empty without it)
  float dye_least[3] = {0, 0, 0};        // each curve's least value
  float interlayer[9] = {0};             // donor row, receiver column
  bool has_interlayer = false;
  float to_light[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};     // dye amounts to the light's densities above the base
  float rgb_to_reference[9] = {0};       // linear ROMM RGB to XYZ under the film's reference illuminant
  float grey_sum = 1.0f;                 // X + Y + Z there of the ROMM RGB neutral (1, 1, 1)
  int size = 0;                          // the layer response's table: size x size x 3
  std::vector<float> table;

  // The dye amounts of a grey exposed at log10 exposure h (0: the scene's mid grey), as the light's densities above
  // the base.
  void grey_density(double h, double d[3]) const {
    double c[3];
    for (int k = 0; k < 3; ++k) c[k] = curve(dye[k], (float)h);
    for (int j = 0; j < 3; ++j) d[j] = to_light[j * 3] * c[0] + to_light[j * 3 + 1] * c[1] + to_light[j * 3 + 2] * c[2];
  }

  // A curve of the grid read at h, linear, its end values outside it.
  float curve(const std::vector<float>& y, float h) const {
    if (y.empty()) return 0.0f;
    if (y.size() == 1 || !(h_step > 0.0)) return y.front();
    const float t = (h - (float)h_first) / (float)h_step;
    if (!(t > 0.0f)) return y.front();
    const size_t last = y.size() - 1;
    if (t >= (float)last) return y.back();
    const size_t i = (size_t)t;
    return y[i] + (t - (float)i) * (y[i + 1] - y[i]);
  }

  // The film RGB of one colour. rgb: linear ROMM RGB, scaled so that the scene's mid grey is the neutral (1, 1, 1).
  // interlayer false: without step 3.
  void expose(const float rgb[3], float out[3], bool interlayer = true) const {
    const float* m = rgb_to_reference;
    const float x = m[0] * rgb[0] + m[1] * rgb[1] + m[2] * rgb[2];
    const float y = m[3] * rgb[0] + m[4] * rgb[1] + m[5] * rgb[2];
    const float z = m[6] * rgb[0] + m[7] * rgb[1] + m[8] * rgb[2];
    const float s = x + y + z;
    float h[3] = {-10.0f, -10.0f, -10.0f};
    if (s > 0.0f && grey_sum > 0.0f && size >= 2 && table.size() >= (size_t)size * (size_t)size * 3) {
      // The table's coordinates (layer_response.coordinates): u = (1 - cx)^2, v = cy / (1 - cx), held to 0..1.
      const float cx = x / s, cy = y / s;
      const float u = std::min(1.0f, std::max(0.0f, (1.0f - cx) * (1.0f - cx)));
      const float v = std::min(1.0f, std::max(0.0f, cy / std::max(1.0f - cx, 1e-10f)));
      const float fu = u * (float)(size - 1), fv = v * (float)(size - 1);
      const int i = std::min(size - 2, (int)fu), j = std::min(size - 2, (int)fv);
      const float du = fu - (float)i, dv = fv - (float)j;
      const float* t00 = &table[((size_t)i * size + j) * 3];
      const float* t01 = t00 + 3;
      const float* t10 = t00 + (size_t)size * 3;
      const float* t11 = t10 + 3;
      const float rel = s / grey_sum;
      for (int k = 0; k < 3; ++k) {
        const float t = t00[k] * (1.0f - du) * (1.0f - dv) + t10[k] * du * (1.0f - dv) + t01[k] * (1.0f - du) * dv +
                        t11[k] * du * dv;
        h[k] = std::log10(std::max(t * rel, kVirtualLeastExposure));
      }
    }
    float c[3];
    for (int k = 0; k < 3; ++k) c[k] = curve(dye[k], h[k]);
    if (interlayer && has_interlayer) {
      const float a[3] = {c[0] - dye_least[0], c[1] - dye_least[1], c[2] - dye_least[2]};
      for (int r = 0; r < 3; ++r) {
        const float held = a[0] * this->interlayer[r] + a[1] * this->interlayer[3 + r] + a[2] * this->interlayer[6 + r];
        c[r] = curve(dye_before[r], h[r] - held);
      }
    }
    const float kLn10 = 2.302585093f;
    for (int j = 0; j < 3; ++j) {
      const float d = to_light[j * 3] * c[0] + to_light[j * 3 + 1] * c[1] + to_light[j * 3 + 2] * c[2];
      out[j] = (float)n0 * std::exp(-d * kLn10);
    }
  }
};

namespace virtual_detail {

// y on the rising grid xs read at x, linear, its end values outside it (numpy's interp).
inline double interp(const std::vector<double>& xs, const std::vector<double>& ys, double x) {
  if (!(x > xs.front())) return ys.front();
  if (x >= xs.back()) return ys.back();
  const size_t i = (size_t)(std::upper_bound(xs.begin(), xs.end(), x) - xs.begin()) - 1;
  const double w = xs[i + 1] > xs[i] ? (x - xs[i]) / (xs[i + 1] - xs[i]) : 0.0;
  return ys[i] + w * (ys[i + 1] - ys[i]);
}

inline bool invert3(const double m[9], double out[9]) {
  const double a = m[0], b = m[1], c = m[2], d = m[3], e = m[4], f = m[5], g = m[6], h = m[7], i = m[8];
  const double det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
  if (!std::isfinite(det) || det == 0.0) return false;
  const double r[9] = {(e * i - f * h), (c * h - b * i), (b * f - c * e), (f * g - d * i), (a * i - c * g),
                       (c * d - a * f), (d * h - e * g), (b * g - a * h), (a * e - b * d)};
  for (int k = 0; k < 9; ++k) out[k] = r[k] / det;
  return true;
}

}  // namespace virtual_detail

// The film of a bundle, ready to expose. False with why in err when the bundle lacks what it takes: a film model with
// its layer response, the light's matrix and the grey balance curves; or when its data does not make curves (an
// exposure grid that is not even, a grey balance curve that does not rise, a matrix with no inverse, curves before the
// inter-layer effect that are not single-valued).
inline bool make_virtual_film(const ProfileBundle& bundle, VirtualFilm& out, std::string& err) {
  using virtual_detail::interp;
  const FilmModel& fm = bundle.film_model;
  const GreyBalanceCurves& g = bundle.grey_balance;
  if (!fm.present) return err = "the profile bundle has no film_model", false;
  if (!fm.layers.present)
    return err = "the profile bundle's film_model has no layer_response (the film's response to a scene's colours)",
           false;
  if (fm.layers.size < 2 || fm.layers.table.size() != (size_t)fm.layers.size * (size_t)fm.layers.size * 3)
    return err = "film_model.layer_response table size does not match grid dimension", false;
  if (!g.present || !bundle.density_matrix[kDensityApd].present)
    return err = "the profile bundle has no grey_balance_curves or no density matrices", false;
  const std::vector<double>& le = fm.log_exposure;
  const size_t n = le.size();
  if (n < 2) return err = "film_model.log_exposure has fewer than two samples", false;
  for (int c = 0; c < 3; ++c)
    if (fm.neutral[c].size() != n)
      return err = "film_model.neutral does not match log_exposure length", false;
  const double step = (le.back() - le.front()) / (double)(n - 1);
  if (!(step > 0.0)) return err = "film_model.log_exposure does not rise", false;
  for (size_t i = 0; i < n; ++i)
    if (std::fabs(le[i] - (le.front() + step * (double)i)) > 1e-6 * std::max(1.0, std::fabs(step) * (double)n))
      return err = "film_model.log_exposure is not an even grid", false;
  const double* to_film = bundle.density_matrix[kDensityApd].light_to_film;
  double to_light[9];
  if (!virtual_detail::invert3(to_film, to_light))
    return err = "density_matrices.light_to_film has no inverse", false;
  std::vector<double> gx(g.apd[0].size());
  for (size_t i = 0; i < gx.size(); ++i) gx[i] = g.start + g.step * (double)i;
  for (int c = 0; c < 3; ++c) {
    if (g.apd[c].size() != gx.size() || gx.size() < 2) return err = "grey_balance_curves is not three equal tables", false;
    for (size_t i = 1; i < gx.size(); ++i)
      if (!(g.apd[c][i] > g.apd[c][i - 1])) return err = "grey_balance_curves does not rise", false;
  }
  // Step 2: the measured grey with the model's red density at each exposure, as dye amounts.
  std::vector<double> dye[3];
  for (int k = 0; k < 3; ++k) dye[k].resize(n);
  for (size_t i = 0; i < n; ++i) {
    const double red = to_light[0] * fm.neutral[0][i] + to_light[1] * fm.neutral[1][i] + to_light[2] * fm.neutral[2][i];
    const double a = interp(gx, g.apd[0], red);
    const double d[3] = {red, interp(g.apd[1], gx, a), interp(g.apd[2], gx, a)};
    for (int k = 0; k < 3; ++k) dye[k][i] = to_film[k * 3] * d[0] + to_film[k * 3 + 1] * d[1] + to_film[k * 3 + 2] * d[2];
  }
  VirtualFilm f;
  f.n0 = bundle.normalization_target / 65535.0;
  f.h_first = le.front();
  f.h_step = step;
  double least[3];
  for (int k = 0; k < 3; ++k) {
    least[k] = *std::min_element(dye[k].begin(), dye[k].end());
    f.dye_least[k] = (float)least[k];
    f.dye[k].assign(dye[k].begin(), dye[k].end());
  }
  // Step 3: the curves before the inter-layer effect. On a grey at log exposure le_i the effect holds layer m back by
  // sum_k (dye_k(le_i) - least_k) K[k][m], so the curve before it, read at le_i less that, is dye_m(le_i).
  f.has_interlayer = fm.layers.has_interlayer;
  if (f.has_interlayer) {
    for (int k = 0; k < 9; ++k) f.interlayer[k] = (float)fm.layers.interlayer[k];
    for (int m = 0; m < 3; ++m) {
      std::vector<double> before(n);
      for (size_t i = 0; i < n; ++i) {
        double held = 0.0;
        for (int k = 0; k < 3; ++k) held += (dye[k][i] - least[k]) * fm.layers.interlayer[k * 3 + m];
        before[i] = le[i] - held;
        if (i > 0 && !(before[i] > before[i - 1]))
          return err = "the film's curves before the inter-layer effect are not single-valued (layer_response."
                       "interlayer is too strong for this grey scale)",
                 false;
      }
      f.dye_before[m].resize(n);
      for (size_t i = 0; i < n; ++i) f.dye_before[m][i] = (float)interp(before, dye[m], le[i]);
    }
  }
  for (int k = 0; k < 9; ++k) f.to_light[k] = (float)to_light[k];
  // Linear ROMM RGB to XYZ under the film's reference illuminant, and the neutral's X + Y + Z there.
  double sum = 0.0;
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c) {
      double v = 0.0;
      for (int k = 0; k < 3; ++k) v += fm.layers.xyz_d50_to_reference[r * 3 + k] * kRommToXyz[k * 3 + c];
      f.rgb_to_reference[r * 3 + c] = (float)v;
      sum += v;
    }
  if (!(sum > 0.0)) return err = "layer_response.xyz_d50_to_reference gives a neutral no light", false;
  f.grey_sum = (float)sum;
  f.size = fm.layers.size;
  f.table = fm.layers.table;
  out = std::move(f);
  return true;
}

}  // namespace negicc

#endif  // NEGICC_VIRTUAL_NEGATIVE_H
