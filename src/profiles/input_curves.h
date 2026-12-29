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

// The white-light G and B input curves, their evaluation, table composition and shape checks (negicc.h includes it).
// Lives in profiles/ below both print/ and search/ so PrintSceneCurve and the joint curve fit share it cleanly.

#ifndef NEGICC_INPUT_CURVES_H
#define NEGICC_INPUT_CURVES_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "convert/color_chain.h"

namespace negicc {

// Fitted G and B input curves: per channel, on the value v entering the
// profile's input TRC (after the input matrix and the knee),
//
//   u = log2(v / ref)  for v < ref,   s = 1 + a + k tanh((u - u_med) / 1 stop),   v' = ref 2^(u s);   v >= ref: v
//
// ref is the film base at that point and u_med the median over the intent grid's cells of min(u, 0), both at the E, g
// and b the conversion renders with (anchor_curves): the fit anchors each candidate at its own g and b, and the
// re-meter each E it tries, so the recorded curves pivot on the film base of the export's parameters. A replay at the
// recorded E, g and b keeps the recorded ref and u_med. The knobs (--brightness, --tint, --warmth) move E, g and b
// after the curves were anchored: there the curves are re-anchored at the knobbed E, g and b (ref and u_med moved by
// what the frame's film base and grid move between the two anchors) and the input tables composed again from the
// bracket's un-curved ones (neg_process's reanchor_input_curves), so the curves stay on the same film densities
// instead of sliding along the table with E. The combined profile is the bracket
// profile with its G and B input tables replaced by in(curve(v)) sampled on the table's own entries; red, the matrix,
// the cLUT and the output curves are unchanged. White light only: with a crosstalk matrix the film base does not mark
// the dark end of every channel.
struct InputCurves {
  // [0] = G, [1] = B
  float a[2] = {0.0f, 0.0f};
  float k[2] = {0.0f, 0.0f};
  float ref[2] = {1.0f, 1.0f};
  float u_med[2] = {0.0f, 0.0f};
  // The densest grid cell's u (<= 0): the low end of the frame's density range. Recorded only (the shape is checked
  // over the whole input table, curve_shape_ok); replay does not need it.
  float u_lo[2] = {0.0f, 0.0f};
  // Below u_lo the curve stops bending and keeps the offset it has there (slope 1 in stops): its departure from the
  // base TRC beyond the frame's density range is the one at u_lo. Off: the curve's form continues to the table's end.
  bool hold = false;
  float u_hold(int i) const { return hold ? u_lo[i] : -INFINITY; }
  bool active() const { return a[0] != 0.0f || k[0] != 0.0f || a[1] != 0.0f || k[1] != 0.0f; }
};

// f(u) = u s(u), held below u_hold at f(u_hold) + (u - u_hold) (u_hold = -inf: not held).
inline float curve_stops(float u, float u_med, float a, float k, float u_hold = -INFINITY) {
  if (k == 0.0f) {
    if (u < u_hold) return u_hold * (1.0f + a) + (u - u_hold);
    return u * (1.0f + a);
  }
  if (u < u_hold) return u_hold * (1.0f + a + k * std::tanh(u_hold - u_med)) + (u - u_hold);
  return u * (1.0f + a + k * std::tanh(u - u_med));
}

inline float input_curve(float v, float ref, float u_med, float a, float k, float u_hold = -INFINITY) {
  if (!(v < ref) || (a == 0.0f && k == 0.0f)) return v;
  const float vv = std::max(v, 1e-12f);
  const float u = std::min(std::log2(vv / ref), 0.0f);
  return ref * std::exp2(curve_stops(u, u_med, a, k, u_hold));
}

// out[i] = in(curve(i / (n - 1))), in sampled with apply_trc's linear interpolation.
inline void compose_input_table(const float* in, int n, float ref, float u_med, float a, float k, float* out,
                                float u_hold = -INFINITY) {
  for (int i = 0; i < n; ++i) {
    float v = input_curve(static_cast<float>(i) / static_cast<float>(n - 1), ref, u_med, a, k, u_hold);
    v = std::min(1.0f, std::max(0.0f, v));
    out[i] = apply_trc(v, in, n);
  }
}

// The combined profile's G and B input tables (owned) and the ProfileData pointing at them; red and everything else
// point at the base profile, which must outlive it.
struct CombinedProfile {
  std::vector<float> in_g, in_b;
  ProfileData data{};

  void build(const ProfileData& base, const InputCurves& c) {
    data = base;
    if (!c.active() || !base.has_profile) return;
    const int ng = base.in_trc_size[1], nb = base.in_trc_size[2];
    if (ng > 1 && base.in_trc[1]) {
      in_g.resize(ng);
      compose_input_table(base.in_trc[1], ng, c.ref[0], c.u_med[0], c.a[0], c.k[0], in_g.data(), c.u_hold(0));
      data.in_trc[1] = in_g.data();
    }
    if (nb > 1 && base.in_trc[2]) {
      in_b.resize(nb);
      compose_input_table(base.in_trc[2], nb, c.ref[1], c.u_med[1], c.a[1], c.k[1], in_b.data(), c.u_hold(1));
      data.in_trc[2] = in_b.data();
    }
  }
};

// ref and u_med for G and B: the film base and the grid's cells through the merged input matrix at (e, g, b) and the
// knee. merged: the 3x3 input matrix before the per-candidate rows (candidate_matrix); film_base: camera units (as the
// grid). grid: n cells of 16-bit camera-linear RGB.
inline void input_curve_reference(const float* merged, float e, float g, float b, float knee, const float film_base[3],
                                  const uint16_t* grid, int n, InputCurves& c) {
  float m[9];
  candidate_matrix(merged, e, g, b, m);
  const Rgb fb = apply_matrix(m, {film_base[0] / 65535.0f, film_base[1] / 65535.0f, film_base[2] / 65535.0f});
  const float refs[2] = {knee_compress(fb.g, knee), knee_compress(fb.b, knee)};
  std::vector<float> ug(n), ub(n);
  for (int i = 0; i < n; ++i) {
    const Rgb v = apply_matrix(m, load_u16(grid + 3 * i));
    const float vg = std::max(knee_compress(v.g, knee), 1e-12f), vb = std::max(knee_compress(v.b, knee), 1e-12f);
    ug[i] = std::min(std::log2(vg / std::max(refs[0], 1e-12f)), 0.0f);
    ub[i] = std::min(std::log2(vb / std::max(refs[1], 1e-12f)), 0.0f);
  }
  auto median = [](std::vector<float>& v) {
    if (v.empty()) return 0.0f;
    const size_t h = v.size() / 2;
    std::nth_element(v.begin(), v.begin() + h, v.end());
    float hi = v[h];
    if (v.size() % 2) return hi;
    const float lo = *std::max_element(v.begin(), v.begin() + h);
    return 0.5f * (lo + hi);
  };
  for (int ch = 0; ch < 2; ++ch) c.ref[ch] = refs[ch];
  c.u_lo[0] = ug.empty() ? 0.0f : *std::min_element(ug.begin(), ug.end());
  c.u_lo[1] = ub.empty() ? 0.0f : *std::min_element(ub.begin(), ub.end());
  c.u_med[0] = median(ug);
  c.u_med[1] = median(ub);
}

// What anchors a curve on a frame: the 3x3 input matrix before the per-candidate rows (candidate_matrix), the knee,
// the film base (camera units, as the grid) and the grid's n cells of 16-bit camera-linear RGB.
struct CurveFrame {
  const float* merged = nullptr;
  float knee = 0.95f;
  float film_base[3] = {0.0f, 0.0f, 0.0f};
  const uint16_t* grid = nullptr;
  int n = 0;
  // The neutral-patch head's p(neutral) per grid cell (n values, DinoV3InferenceResult::neutral_p), or null when the
  // head did not run. The joint fit's scene-neutral anchors come from it (JointCurveModel::set_scene_neutral).
  const float* neutral_p = nullptr;
};

// shape's a and k anchored at (e, g, b): ref, u_med and u_lo from the frame there (input_curve_reference).
inline InputCurves anchor_curves(const InputCurves& shape, const CurveFrame& f, float e, float g, float b) {
  InputCurves c = shape;
  input_curve_reference(f.merged, e, g, b, f.knee, f.film_base, f.grid, f.n, c);
  return c;
}

// One channel's curve over the whole input table it is composed into (compose_input_table): at every entry
// v = i / (n - 1) below ref, u = log2(v / ref), the curve is monotonic (denser film never renders lighter in this
// channel) and within max_dev stops of the base TRC (|u s(u) - u|). The whole table is checked, not only the frame's
// density range [u_lo, 0] (the densest grid cell): pixels denser than any grid cell land below it, where the curve
// could otherwise fold over or move arbitrarily far from the TRC. A hold point above 0 (above ref, where the curve does
// not act) is refused: every entry below ref is then held, and the curve meets the identity at ref with a step of
// f(u_hold) - u_hold stops. The identity (a = k = 0) always passes; any other curve needs a, k, u_med and ref finite and
// ref above 0.
inline bool curve_shape_ok(float a, float k, float u_med, float ref, int table_n, float max_dev,
                           float u_hold = -INFINITY) {
  if (a == 0.0f && k == 0.0f) return true;
  if (!(u_hold <= 0.0f)) return false;
  // A curve is numbers: a, k, its median and its reference finite, the reference above 0 (the film base's level).
  if (!(std::isfinite(a) && std::isfinite(k) && std::isfinite(u_med) && std::isfinite(ref) && ref > 0.0f)) return false;
  if (table_n < 2) return true;
  // Fast O(1) path for the piecewise-linear k == 0 case (used by the joint fit): f(u) = (1 + a) u for u >= u_hold and
  // u + a * u_hold for u < u_hold, so |f(u) - u| = |a| * min(-u, -u_hold) is non-increasing in i and strict float
  // monotonicity holds everywhere when 1 + a >= 0.05 and the critical indices (i_top, u_hold boundary, i = 1, i = 0)
  // pass. Near-zero slopes (1 + a < 0.05) or borderline max_dev fall through to the exact table walk.
  if (k == 0.0f && table_n > 64) {
    const float slope = 1.0f + a;
    const float denom = static_cast<float>(table_n - 1);
    int i_top = static_cast<int>(std::clamp(std::floor(ref * denom), 0.0f, denom));
    while (i_top < table_n - 1 && static_cast<float>(i_top + 1) / denom < ref) ++i_top;
    while (i_top >= 1 && !(static_cast<float>(i_top) / denom < ref)) --i_top;
    if (i_top < 1) {
      return !(ref > 1e-12f) || curve_stops(std::log2(1e-12f / ref), u_med, a, 0.0f, u_hold) < 0.0f;
    }
    auto u_at = [&](int i) { return std::log2((static_cast<float>(i) / denom) / ref); };
    if (slope <= 0.0f) {
      // Only reject immediately when the top entry lies above u_hold (where f = slope * u >= 0 violates f < 0).
      // When u_at(i_top) <= u_hold, every entry <= i_top lies in the held region (slope +1); fall through to walk.
      if (u_at(i_top) > u_hold) return false;
    } else {
      const float u1 = u_at(1);
      const float f1 = curve_stops(u1, u_med, a, 0.0f, u_hold);
      const float dev1 = std::fabs(f1 - u1);
      if (dev1 > max_dev) return false;
      if (slope >= 0.05f && dev1 <= max_dev - 1e-3f) {
        auto f_at = [&](int i) { return curve_stops(u_at(i), u_med, a, 0.0f, u_hold); };
        const float f_top = f_at(i_top);
        if (!(f_top < 0.0f)) return false;
        if (i_top >= 2 && !(f_at(i_top - 1) < f_top)) return false;
        if (std::isfinite(u_hold)) {
          const float v_hold = ref * std::exp2(u_hold);
          const int ih = std::clamp(static_cast<int>(std::clamp(std::floor(v_hold * denom), 0.0f, denom)), 1, i_top);
          const int lo = std::max(1, ih - 2), hi = std::min(i_top, ih + 2);
          float p_val = hi == i_top ? 0.0f : f_at(hi + 1);
          for (int i = hi; i >= lo; --i) {
            const float u = u_at(i), f = curve_stops(u, u_med, a, 0.0f, u_hold);
            if (!(f < p_val) || std::fabs(f - u) > max_dev) return false;
            p_val = f;
          }
        }
        if (i_top >= 2 && !(f1 < f_at(2))) return false;
        return !(ref > 1e-12f) || curve_stops(std::log2(1e-12f / ref), u_med, a, 0.0f, u_hold) < f1;
      }
    }
  }
  // f at the entry above; the table is walked from ref down, from f = 0 there (the identity at and above ref), so the
  // curve stays below ref as it leaves it.
  float prev = 0.0f;
  for (int i = table_n - 1; i >= 1; --i) {
    const float v = static_cast<float>(i) / static_cast<float>(table_n - 1);
    if (!(v < ref)) continue;
    const float u = std::log2(v / ref);
    const float f = curve_stops(u, u_med, a, k, u_hold);
    if (!(f < prev) || std::fabs(f - u) > max_dev) return false;
    prev = f;
  }
  // Entry 0 (v = 0, which input_curve reads at 1e-12): monotonic too. The departure bound is not applied there: tens of
  // stops below the table's first step every curve with a != k departs that far, and the entry reads 0 either way.
  return !(ref > 1e-12f) || curve_stops(std::log2(1e-12f / ref), u_med, a, k, u_hold) < prev;
}

}  // namespace negicc

#endif  // NEGICC_INPUT_CURVES_H
