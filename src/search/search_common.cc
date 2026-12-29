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


#include "search/search_common.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "common.h"
#include "nlohmann/json.hpp"
#include "print/print_icc.h"
#include "search/scene_search.h"

namespace negicc {

namespace {

// The scene's range is taken between its SCENE_TAIL and 1 - SCENE_TAIL points.
constexpr float SCENE_TAIL = 0.005f;
// The search runs as if the frame were scanned at 1/8 s, ISO 100 with the profile's film base.
constexpr float REFERENCE_SHUTTER_S = 0.125f;
constexpr float REFERENCE_ISO = 100.0f;

// ---- The inner crop ---------------------------------------------------------------------------------------

using negicc::InnerCrop;
using negicc::compute_inner_crop;

}  // namespace

std::string fixed(float v, int prec, bool sign) {
  std::ostringstream os;
  if (sign) os << std::showpos;
  os << std::fixed << std::setprecision(prec) << v;
  return os.str();
}

std::string general(float v, int prec) {
  std::ostringstream os;
  os << std::setprecision(prec) << v;
  return os.str();
}

// ---- Bracket enclosure -------------------------------------------------------------------------------------

bool bracket_enclosure(const BundleTarget& tgt, int target_idx, float g_lo, float g_hi, Enclosure& r) {
  if (tgt.patches_g.empty()) return false;
  const float tgt_min = tgt.tgt_min_g, tgt_max = tgt.tgt_max_g;
  const float k_t = (REFERENCE_SHUTTER_S * (REFERENCE_ISO / 100.0f)) / tgt.exposure_s;
  r.target_idx = target_idx;
  r.e_min = (tgt_min / g_lo) * k_t;
  r.e_max = (tgt_max / g_hi) * k_t;
  r.e_center = std::sqrt(r.e_min * r.e_max);
  r.slack_ev = std::log2(r.e_max / r.e_min);
  r.feasible = r.e_max >= r.e_min;
  const float usable_hi_ev = 1.5f, usable_sh_ev = 1.2f;
  const float u_min = r.e_min * std::pow(2.0f, -usable_hi_ev);
  const float u_max = r.e_max * std::pow(2.0f, usable_sh_ev);
  const float usable_capacity_ev = std::log2(tgt_max / tgt_min) + usable_hi_ev + usable_sh_ev;
  r.admissible = std::log2(g_hi / g_lo) <= usable_capacity_ev;
  // Every bracket, feasible or not, is searched over its usable range: no window that differs between brackets, so
  // no bracket wins or loses because its window let it reach a lightness another's did not (DESIGN.md, "The
  // Auto search"). The order is kept for an inadmissible bracket, whose range can invert.
  r.usable_inverted = u_min > u_max;
  r.search_lo = std::min(u_min, u_max);
  r.search_hi = std::max(u_min, u_max);
  r.fill_ratio = (g_hi / g_lo) / (tgt_max / tgt_min);
  return true;
}

// ---- Grey point (metering) ---------------------------------------------------------------------------------

namespace {

// Least squares solution of the 3x3 system J x = r with singular values below rcond * max dropped (numpy lstsq).
void lstsq3(const float J[3][3], const float r[3], float rcond, float x[3]) {
  float A[3][3] = {}, V[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      for (int k = 0; k < 3; ++k) A[i][j] += J[k][i] * J[k][j];
  for (int sweep = 0; sweep < 50; ++sweep) {  // Jacobi eigen decomposition of J^T J
    float off = std::fabs(A[0][1]) + std::fabs(A[0][2]) + std::fabs(A[1][2]);
    if (off < 1e-30f) break;
    for (int p = 0; p < 2; ++p) {
      for (int q = p + 1; q < 3; ++q) {
        if (A[p][q] == 0.0f) continue;
        const float theta = (A[q][q] - A[p][p]) / (2.0f * A[p][q]);
        const float t = (theta >= 0 ? 1.0f : -1.0f) / (std::fabs(theta) + std::sqrt(theta * theta + 1.0f));
        const float c = 1.0f / std::sqrt(t * t + 1.0f), s = t * c;
        for (int k = 0; k < 3; ++k) {
          const float akp = A[k][p], akq = A[k][q];
          A[k][p] = c * akp - s * akq;
          A[k][q] = s * akp + c * akq;
        }
        for (int k = 0; k < 3; ++k) {
          const float apk = A[p][k], aqk = A[q][k];
          A[p][k] = c * apk - s * aqk;
          A[q][k] = s * apk + c * aqk;
        }
        for (int k = 0; k < 3; ++k) {
          const float vkp = V[k][p], vkq = V[k][q];
          V[k][p] = c * vkp - s * vkq;
          V[k][q] = s * vkp + c * vkq;
        }
      }
    }
  }
  float jt_r[3] = {0, 0, 0};
  for (int i = 0; i < 3; ++i)
    for (int k = 0; k < 3; ++k) jt_r[i] += J[k][i] * r[k];
  const float smax = std::sqrt(std::max({A[0][0], A[1][1], A[2][2], 0.0f}));
  x[0] = x[1] = x[2] = 0.0f;
  for (int e = 0; e < 3; ++e) {
    const float lambda = A[e][e];
    if (!(lambda > 0.0f) || std::sqrt(lambda) <= rcond * smax) continue;
    float proj = 0.0f;
    for (int k = 0; k < 3; ++k) proj += V[k][e] * jt_r[k];
    for (int k = 0; k < 3; ++k) x[k] += V[k][e] * proj / lambda;
  }
}

}  // namespace

void GreyPoint::lab(const float (*t)[3], int n, float (*out)[3]) const {
  float tmax = -std::numeric_limits<float>::infinity();
  for (int i = 0; i < n; ++i)
    for (int c = 0; c < 3; ++c) tmax = std::max(tmax, t[i][c]);
  const float s = tmax / 0.9f;
  static const float kIdentity[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  float m[9];
  negicc::candidate_matrix(kIdentity, s, 1.0f, 1.0f, m);
  const negicc::PipelineConfig pc = make_pipeline_config(prof_, AUTO_KNEE, 1.0f);
  for (int i = 0; i < n; ++i) {
    uint16_t px[3];
    pixel(t[i], s, px);
    const Lab lab = negicc::srgb_to_lab(negicc::convert_pixel(pc, m, px));
    out[i][0] = lab.L;
    out[i][1] = lab.a;
    out[i][2] = lab.b;
  }
}

void GreyPoint::pixel(const float t[3], float s, uint16_t px[3]) {
  for (int c = 0; c < 3; ++c) {
    const float v = t[c] / s;
    const float vv = std::isfinite(v) ? v : 0.0f;
    px[c] = std::lround(std::fmin(1.0f, std::fmax(0.0f, vv)) * 65535.0f);
  }
}

void GreyPoint::grey_input(const float log_t0[3], const float base[3], const float egb[3], float t[3]) {
  const float log_base[3] = {std::log(base[0]), std::log(base[0] * base[1]), std::log(base[0] * base[2])};
  const float log_egb[3] = {std::log(egb[0]), std::log(egb[0] * egb[1]), std::log(egb[0] * egb[2])};
  for (int c = 0; c < 3; ++c) t[c] = std::exp(log_t0[c] + log_egb[c] - log_base[c]);
}

float GreyPoint::lstar(const float t[3]) const {
  const float in[1][3] = {{t[0], t[1], t[2]}};
  float lab_out[1][3];
  lab(in, 1, lab_out);
  return lab_out[0][0];
}

bool GreyPoint::reference_grey(float log_t0[3], float* miss) const {
  const float* dir = kStartDir;
  float best_k = 0.0f, best_d = std::numeric_limits<float>::infinity();
  for (int i = 0; i < kLevels; ++i) {
    const float k = level(i);
    const float t[3] = {k * dir[0], k * dir[1], k * dir[2]};
    const float d = std::fabs(lstar(t) - 50.0f);
    if (d < best_d) {
      best_d = d;
      best_k = k;
    }
  }
  float log_t[3];
  for (int c = 0; c < 3; ++c) log_t[c] = std::log(best_k * dir[c]);
  const float target[3] = {50.0f, 0.0f, 0.0f};
  float err = newton(target, log_t, 20);
  if (steady_ && !(err <= 0.25f)) {
    for (int c = 0; c < 3; ++c) log_t[c] = std::log(best_k * dir[c]);
    err = newton(target, log_t, 20, true);
  }
  if (steady_ && !(err <= 0.25f)) {
    float best_e = std::numeric_limits<float>::infinity();
    float lab_t[1][3], lab_out[1][3];
    for (int i = 0; i < kLevels; ++i)
      for (int j = 0; j < kLevels; ++j)
        for (int k = 0; k < kLevels; ++k) {
          lab_t[0][0] = level(i) * dir[0];
          lab_t[0][1] = level(j) * dir[1];
          lab_t[0][2] = level(k) * dir[2];
          lab(lab_t, 1, lab_out);
          const float dL = lab_out[0][0] - target[0], da = lab_out[0][1], db = lab_out[0][2];
          const float e = std::sqrt(dL * dL + da * da + db * db);
          if (e < best_e) {
            best_e = e;
            for (int c = 0; c < 3; ++c) log_t[c] = std::log(lab_t[0][c]);
          }
        }
    err = newton(target, log_t, 20, true);
  }
  const bool ok = err <= 0.25f;
  if (miss) *miss = err;
  if (log_t0) {
    for (int c = 0; c < 3; ++c) log_t0[c] = log_t[c];
  }
  return ok;
}

float GreyPoint::gains(const float log_t0[3], const float base[3], const float target[3], float egb_out[3]) const {
  float log_t[3] = {log_t0[0], log_t0[1], log_t0[2]};
  const float err = newton(target, log_t, 16);
  const float log_base[3] = {std::log(base[0]), std::log(base[0] * base[1]), std::log(base[0] * base[2])};
  const float G[3] = {
      std::exp(log_base[0] + log_t[0] - log_t0[0]),
      std::exp(log_base[1] + log_t[1] - log_t0[1]),
      std::exp(log_base[2] + log_t[2] - log_t0[2]),
  };
  egb_out[0] = G[0];
  egb_out[1] = G[1] / G[0];
  egb_out[2] = G[2] / G[0];
  return err;
}

void GreyPoint::grey(const float log_t0[3], const float base[3], const float egb[3], float lab_out[3]) const {
  float t[1][3], l[1][3];
  grey_input(log_t0, base, egb, t[0]);
  lab(t, 1, l);
  for (int c = 0; c < 3; ++c) lab_out[c] = l[0][c];
}

negicc::Rgb GreyPoint::grey_corrected(const float log_t0[3], const float base[3], const float egb[3]) const {
  float t[3];
  grey_input(log_t0, base, egb, t);
  float tmax = -std::numeric_limits<float>::infinity();   // lab's scale, for this one input
  for (int c = 0; c < 3; ++c) tmax = std::max(tmax, t[c]);
  const float s = tmax / 0.9f;
  static const float kIdentity[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  float m[9];
  negicc::candidate_matrix(kIdentity, s, 1.0f, 1.0f, m);
  uint16_t px[3];
  pixel(t, s, px);
  return negicc::convert_pixel_corrected(make_pipeline_config(prof_, AUTO_KNEE, 1.0f), m, px);
}

float GreyPoint::newton(const float target[3], float log_t[3], int iters, bool control) const {
  constexpr float FD_STEP = 0.05f, MAX_LOG_STEP = 0.25f, TOLERANCE = 0.02f;
  float prev[3] = {log_t[0], log_t[1], log_t[2]};
  float prev_miss = std::numeric_limits<float>::infinity();
  bool whole = false;  // control: steps shortened as a whole from here on
  for (int it = 0; it < iters; ++it) {
    float pts[7][3];
    for (int c = 0; c < 3; ++c) pts[0][c] = std::exp(log_t[c]);
    for (int c = 0; c < 3; ++c) {
      for (int k = 0; k < 2; ++k) {
        const float sgn = k == 0 ? 1.0f : -1.0f;
        for (int j = 0; j < 3; ++j) pts[1 + 2 * c + k][j] = std::exp(log_t[j] + (j == c ? sgn * FD_STEP : 0.0f));
      }
    }
    float l[7][3];
    lab(pts, 7, l);
    const float r[3] = {target[0] - l[0][0], target[1] - l[0][1], target[2] - l[0][2]};
    const float miss = std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
    if (std::max({std::fabs(r[0]), std::fabs(r[1]), std::fabs(r[2])}) < TOLERANCE) return miss;
    if (control && !whole && !(miss < prev_miss)) {
      whole = true;
      for (int c = 0; c < 3; ++c) log_t[c] = prev[c];
      continue;
    }
    float J[3][3];
    for (int c = 0; c < 3; ++c)
      for (int row = 0; row < 3; ++row) J[row][c] = (l[1 + 2 * c][row] - l[2 + 2 * c][row]) / (2.0f * FD_STEP);
    float step[3];
    lstsq3(J, r, 1e-6f, step);
    for (int c = 0; c < 3; ++c) prev[c] = log_t[c];
    prev_miss = miss;
    if (whole) {
      const float longest = std::max({std::fabs(step[0]), std::fabs(step[1]), std::fabs(step[2])});
      const float shorten = longest > MAX_LOG_STEP ? MAX_LOG_STEP / longest : 1.0f;
      for (int c = 0; c < 3; ++c) log_t[c] += step[c] * shorten;
    } else {
      for (int c = 0; c < 3; ++c) log_t[c] += std::clamp(step[c], -MAX_LOG_STEP, MAX_LOG_STEP);
    }
  }
  float t[1][3], l[1][3];
  for (int c = 0; c < 3; ++c) t[0][c] = std::exp(log_t[c]);
  lab(t, 1, l);
  const float r[3] = {target[0] - l[0][0], target[1] - l[0][1], target[2] - l[0][2]};
  return std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
}

// ---- Frame statistics --------------------------------------------------------------------------------------

namespace {

float u16_percentile_linear(const std::vector<uint64_t>& hist, uint64_t total, float q) {
  if (total == 0) return 0.0f;
  const float pos = q * (total - 1);
  const uint64_t idx_lo = std::floor(pos);
  const uint64_t idx_hi = std::ceil(pos);
  const float frac = pos - idx_lo;
  uint64_t cum = 0;
  int v_lo = -1, v_hi = -1;
  for (int v = 0; v < 65536; ++v) {
    cum += hist[v];
    if (v_lo < 0 && cum > idx_lo) v_lo = v;
    if (v_hi < 0 && cum > idx_hi) {
      v_hi = v;
      break;
    }
  }
  if (v_lo < 0) v_lo = 65535;
  if (v_hi < 0) v_hi = 65535;
  return (1.0f - frac) * v_lo + frac * v_hi;
}

}  // namespace

void compute_frame_stats(const negicc::RgbView& frame, float crop_ratio, int max_size, int patch_size, FrameStats& st) {
  const InnerCrop crop = compute_inner_crop(frame.width, frame.height, crop_ratio);
  const negicc::AspectPreservedShape shape =
      negicc::compute_aspect_preserved_shape(crop.w, crop.h, max_size, patch_size);
  const int p = std::max(1, patch_size);
  const int gw = shape.grid_w, gh = shape.grid_h;
  const int dino_w = shape.target_w, dino_h = shape.target_h;  // DINOv3's input size: the grid in pixels

  std::vector<float> log_lut(65536);
  for (int v = 0; v < 65536; ++v) log_lut[v] = std::log(std::max(v, 1));

  std::vector<uint64_t> g_hist(65536, 0);
  std::vector<float> row_logs(crop.h * 3, 0.0f);  // per inner crop row, the sum of log R, log G and log B
  const bool contiguous_rgb = frame.is_contiguous_rgb();
#pragma omp parallel
  {
    std::vector<uint64_t> loc(65536, 0);
#pragma omp for schedule(static)
    for (int ry = 0; ry < crop.h; ++ry) {
      float lr = 0.0f, lg = 0.0f, lb = 0.0f;
      if (contiguous_rgb) {
        const uint16_t* p = frame.r_ptr + (ptrdiff_t)(crop.y0 + ry) * frame.stride +
                            (ptrdiff_t)crop.x0 * 3;
        for (int rx = 0; rx < crop.w; ++rx, p += 3) {
          loc[p[1]]++;
          lr += log_lut[p[0]];
          lg += log_lut[p[1]];
          lb += log_lut[p[2]];
        }
      } else {
        for (int rx = 0; rx < crop.w; ++rx) {
          uint16_t px[3];
          frame.sample(crop.x0 + rx, crop.y0 + ry, px);
          loc[px[1]]++;
          lr += log_lut[px[0]];
          lg += log_lut[px[1]];
          lb += log_lut[px[2]];
        }
      }
      row_logs[ry * 3] = lr;
      row_logs[ry * 3 + 1] = lg;
      row_logs[ry * 3 + 2] = lb;
    }
#pragma omp critical
    for (int v = 0; v < 65536; ++v) g_hist[v] += loc[v];
  }
  const uint64_t npx = uint64_t(crop.w) * crop.h;
  if (npx > 0) {
    float tot[3] = {0, 0, 0};
    for (int ry = 0; ry < crop.h; ++ry)
      for (int c = 0; c < 3; ++c) tot[c] += row_logs[ry * 3 + c];
    for (int c = 0; c < 3; ++c) st.log_avg_rgb[c] = std::exp(tot[c] * (1.0f / npx)) / 65535.0f;
    const float p_lo = u16_percentile_linear(g_hist, npx, SCENE_TAIL);
    const float p_hi = u16_percentile_linear(g_hist, npx, 1.0f - SCENE_TAIL);
    st.g_lo = std::max(1.0f, p_lo);
    st.g_hi = std::max(st.g_lo + 1.0f, p_hi);
  }

  // Inner crop resampled to the DINOv3 input size (area average, bilinear when enlarging), then each
  // patch averaged into the grid. dino is dino_w x dino_h pixels, row-major, 3 floats (camera RGB) each.
  std::vector<float> dino(dino_w * dino_h * 3, 0.0f);
  const float sx = crop.w / float(dino_w);
  const float sy = crop.h / float(dino_h);
  if (sx >= 1.0f && sy >= 1.0f) {
#pragma omp parallel for schedule(static)
    for (int dy = 0; dy < dino_h; ++dy) {
      const float y0 = dy * sy, y1 = (dy + 1) * sy;
      const int ys = std::floor(y0), ye = std::min<int>(crop.h, std::ceil(y1));
      for (int dx = 0; dx < dino_w; ++dx) {
        const float x0 = dx * sx, x1 = (dx + 1) * sx;
        const int xs = std::floor(x0), xe = std::min<int>(crop.w, std::ceil(x1));
        float acc[3] = {0, 0, 0}, wsum = 0.0f;
        for (int yy = ys; yy < ye; ++yy) {
          const float wy = std::min(y1, yy + 1.0f) - std::max(y0, yy + 0.0f);
          if (wy <= 0.0f) continue;
          for (int xx = xs; xx < xe; ++xx) {
            const float wx = std::min(x1, xx + 1.0f) - std::max(x0, xx + 0.0f);
            if (wx <= 0.0f) continue;
            const float w = wx * wy;
            uint16_t px[3];
            frame.sample(crop.x0 + xx, crop.y0 + yy, px);
            acc[0] += px[0] * w;
            acc[1] += px[1] * w;
            acc[2] += px[2] * w;
            wsum += w;
          }
        }
        const float inv = (wsum > 0.0f) ? (1.0f / wsum) : 0.0f;
        for (int c = 0; c < 3; ++c) dino[(dy * dino_w + dx) * 3 + c] = acc[c] * inv;
      }
    }
  } else {
    // An axis that enlarges (scale < 1): per axis, an area average where it shrinks and a clamped bilinear pair where
    // it enlarges (negicc.h resample_taps).
    const auto ty = negicc::resample_taps<float>(crop.h, dino_h, sy);
    const auto tx = negicc::resample_taps<float>(crop.w, dino_w, sx);
#pragma omp parallel for schedule(static)
    for (int dy = 0; dy < dino_h; ++dy) {
      for (int dx = 0; dx < dino_w; ++dx) {
        float acc[3] = {0, 0, 0}, wsum = 0.0f;
        for (const auto& [yy, wy] : ty[(size_t)dy]) {
          for (const auto& [xx, wx] : tx[(size_t)dx]) {
            uint16_t px[3];
            frame.sample(crop.x0 + xx, crop.y0 + yy, px);
            const float w = wx * wy;
            acc[0] += px[0] * w;
            acc[1] += px[1] * w;
            acc[2] += px[2] * w;
            wsum += w;
          }
        }
        const float inv = (wsum > 0.0f) ? (1.0f / wsum) : 0.0f;
        for (int c = 0; c < 3; ++c) dino[(dy * dino_w + dx) * 3 + c] = acc[c] * inv;
      }
    }
  }
  st.grid_w = gw;
  st.grid_h = gh;
  st.grid.assign(gw * gh * 3, 0);
  const float inv_patch = 1.0f / (p * p);
  for (int gy = 0; gy < gh; ++gy) {
    for (int gx = 0; gx < gw; ++gx) {
      float acc[3] = {0, 0, 0};
      for (int py = 0; py < p; ++py) {
        const float* drow = &dino[((gy * p + py) * dino_w + gx * p) * 3];
        for (int px = 0; px < p; ++px, drow += 3) {
          acc[0] += drow[0];
          acc[1] += drow[1];
          acc[2] += drow[2];
        }
      }
      for (int c = 0; c < 3; ++c) {
        st.grid[(gy * gw + gx) * 3 + c] = std::clamp(std::round(acc[c] * inv_patch), 0.0f, 65535.0f);
      }
    }
  }
}

std::vector<negicc::Rgb> sample_crop_corrected(const negicc::RgbView& frame, const InnerCrop& crop,
                                               const float matrix[9], float knee, int stride) {
  const int step = std::max(1, stride);
  const PipelineConfig pc = make_pipeline_config(ProfileData{}, knee, 1.0f);
  std::vector<negicc::Rgb> out;
  if (crop.w <= 0 || crop.h <= 0) return out;
  out.reserve((size_t)((crop.h + step - 1) / step) * (size_t)((crop.w + step - 1) / step));
  uint16_t px[3];
  for (int y = crop.y0; y < crop.y0 + crop.h; y += step) {
    for (int x = crop.x0; x < crop.x0 + crop.w; x += step) {
      frame.sample(x, y, px);
      out.push_back(negicc::convert_pixel_corrected(pc, matrix, px));
    }
  }
  return out;
}

double quantile_exposure_stops(const std::vector<negicc::Rgb>& lin_samples, double m_target, double h_99,
                               double h_cap) {
  const size_t n = lin_samples.size();
  if (n == 0) return 0.0;
  auto quantile = [](std::vector<double>& v, double q) {
    const double pos = q * (double)(v.size() - 1);
    const size_t lo = (size_t)std::floor(pos), hi = (size_t)std::ceil(pos);
    std::nth_element(v.begin(), v.begin() + (ptrdiff_t)lo, v.end());
    const double vlo = v[lo];
    if (hi == lo) return vlo;
    const double vhi = *std::min_element(v.begin() + (ptrdiff_t)lo + 1, v.end());
    return vlo + (pos - (double)lo) * (vhi - vlo);
  };
  std::vector<double> mins(n), energy(n);
  for (size_t i = 0; i < n; ++i) {
    mins[i] = std::max(0.0, (double)std::min({lin_samples[i].r, lin_samples[i].g, lin_samples[i].b}));
  }
  const double b_blk = std::min(quantile(mins, 0.005), 0.02);
  const double sb = std::max(0.10 * b_blk, 1e-7);
  auto toe = [&](double y) {
    const double d = y - b_blk;
    return d >= sb ? d : sb * std::exp(std::max(d / sb - 1.0, -30.0));
  };
  for (size_t i = 0; i < n; ++i) {
    energy[i] = (toe(std::max(0.0, (double)lin_samples[i].r)) + toe(std::max(0.0, (double)lin_samples[i].g)) +
                 toe(std::max(0.0, (double)lin_samples[i].b))) / 3.0;
  }
  const double e99 = quantile(energy, 0.99);
  const double e995 = quantile(energy, 0.995);
  const double e_floor = std::max(e99 * std::exp2(-8.0), 1e-6);
  double sum_ln = 0.0;
  for (double e : energy) sum_ln += std::log(std::max(e, e_floor));
  const double e_bar = std::exp(sum_ln / (double)n);
  const double e_mid = std::log2(m_target / std::max(e_bar, 1e-9));
  const double e_hi99 = std::log2(h_99 / std::max(e99, 1e-9));
  const double e_cap = std::log2(h_cap / std::max(e995, 1e-9));
  return std::max(e_mid - 0.75, std::min(0.5 * (e_mid + e_hi99), e_cap));
}

// ---- Highlight ceiling and clipping ------------------------------------------------------------------------

namespace {

// The highlight clipping of img's crop rendered with each conversion matrix (9 floats per candidate in matrices).
std::vector<ClipStats> measure_highlight_clip(const negicc::RgbView& img, const InnerCrop& crop_in,
                                              const std::vector<float>& matrices, float knee,
                                              const ProfileData& prof, const float ceil_rgb[3],
                                              float shoulder = 1.0f, uint64_t* max_hist = nullptr,
                                              PreviewRenderer* renderer = nullptr) {
  const size_t n = matrices.size() / 9;
  std::vector<ClipStats> res(n, ClipStats{{0, 0, 0}, 0, 0, 0});
  const InnerCrop crop = (crop_in.w > 0 && crop_in.h > 0) ? crop_in : InnerCrop{0, 0, img.width, img.height};
  const uint64_t npx = uint64_t(crop.w) * crop.h;
  if (npx == 0 || n == 0) return res;
  std::vector<float> hc_out(n * 5, 0.0f);
  negicc::HighlightClipArgs ha{};
  ha.in_view = &img;
  ha.width = img.width;
  ha.height = img.height;
  ha.crop = {crop.x0, crop.y0, crop.w, crop.h};
  ha.matrices = matrices.data();
  ha.n = (int)n;
  ha.cfg = make_pipeline_config(prof, knee, shoulder);
  ha.max_hist = max_hist;
  // A pixel is above the ceiling when its 8-bit sRGB code is above it (codes floor(ceil) + 1 and up), the threshold
  // the companion application's clip count uses: counting from ceil / 255 itself also took pixels that encode to
  // the ceiling's own code, which reads the excess higher than the station does. Ceilings at or below 1 are
  // fractions of full scale.
  for (int c = 0; c < 3; ++c) {
    const float c_u8 = (ceil_rgb[c] > 1.0001f) ? ceil_rgb[c] : (ceil_rgb[c] * 255.0f);
    const float thr_u8 = std::min(std::floor(c_u8) + 1.0f, 255.0f);
    ha.ceil_lin[c] = negicc::srgb_decode(std::max(0.0f, (thr_u8 - 0.5f) / 255.0f));
  }
  ha.out = hc_out.data();
  std::vector<float> black_out(n, 0.0f);
  ha.black_out = black_out.data();
  if (renderer) {
    renderer->highlight_clip(ha);
  } else {
    negicc::cpu_highlight_clip(ha);
  }
  for (size_t c = 0; c < n; ++c) {
    res[c].exc[0] = hc_out[c * 5 + 0];
    res[c].exc[1] = hc_out[c * 5 + 1];
    res[c].exc[2] = hc_out[c * 5 + 2];
    res[c].white_clip = hc_out[c * 5 + 3];
    res[c].median_L = hc_out[c * 5 + 4];
    res[c].black_any = black_out[c];
  }
  return res;
}

}  // namespace

// ---- The frame the search works on -------------------------------------------------------------------------

void SearchFrame::render(const negicc::RenderArgs& ra) {
  if (renderer_) {
    renderer_->render(ra);
  } else {
    negicc::cpu_render(ra);
  }
}

void SearchFrame::set_frame(const negicc::RgbView& frame, float crop_ratio) {
  frame_ = frame;
  if (renderer_) renderer_->bind_frame(frame_);
  crop_ = compute_inner_crop(frame.width, frame.height, crop_ratio);
  compute_frame_stats(frame, crop_ratio, engine_.max_size(), engine_.patch_size(), stats_);
}

void SearchFrame::set_frame(const negicc::RgbView& frame, const InnerCrop& crop, const FrameStats& stats) {
  frame_ = frame;
  if (renderer_) renderer_->bind_frame(frame_);
  crop_ = crop;
  stats_ = stats;
}

void SearchFrame::set_frame_matrix(const float frame_matrix[9], float e_norm) {
  e_norm_ = e_norm;
  const float mat_div = bundle_.has_crosstalk ? e_norm : 1.0f;
  for (int i = 0; i < 9; ++i) {
    frame_matrix_[i] = frame_matrix[i];
    input_matrix_[i] = frame_matrix[i] / mat_div;
  }
}

void SearchFrame::set_shoulder(float x_hi, bool automatic) {
  shoulder_fixed_ = x_hi;
  shoulder_auto_ = automatic;
}

float SearchFrame::shoulder_of(const ConversionParams& p) const {
  return shoulder_auto_ ? p.shoulder : shoulder_fixed_;
}

void SearchFrame::set_pins(unsigned pin_mask, float e, float g, float b) {
  pin_mask_ = pin_mask;
  pin_e_ = e;
  pin_g_ = g;
  pin_b_ = b;
}

std::vector<float> SearchFrame::patch_lab(const std::vector<uint8_t>& preview) const {
  std::vector<float> lab((size_t)stats_.grid_w * stats_.grid_h * 3);
  trained_cells_lab(preview.data(), crop_.w, crop_.h, stats_.grid_w, stats_.grid_h, engine_.patch_size(), lab.data());
  return lab;
}

std::vector<float> SearchFrame::optimiser_lab(const ProfileData& pd, const ConversionParams& cp) const {
  SolverConfig cfg;
  cfg.prof = &pd;
  cfg.knee = AUTO_KNEE;
  cfg.shoulder = cp.shoulder;
  cfg.gain_curves = gain_curves_;
  cfg.gain_trc_eval = gain_trc_eval_;
  const int n = stats_.grid_w * stats_.grid_h;
  std::vector<float> lab((size_t)n * 3);
  intent_cells(cfg, input_matrix_, stats_.grid.data(), n, {cp.e, cp.g, cp.b}, lab.data());
  return lab;
}

std::vector<float> SearchFrame::optimiser_lab(int target_idx, const ConversionParams& cp) const {
  return optimiser_lab(bundle_.targets[target_idx].film_prof.data, cp);
}

void SearchFrame::update_correction(int target_idx, const ConversionParams& params,
                                    const std::vector<uint8_t>& preview) {
  const int n = stats_.grid_w * stats_.grid_h;
  std::vector<float> picture((size_t)n * 3), optimiser((size_t)n * 3);
  trained_cells_lab(preview.data(), crop_.w, crop_.h, stats_.grid_w, stats_.grid_h, engine_.patch_size(),
                    picture.data());
  cells_ = picture;  // kept for residual() on this same preview
  cells_gen_ = preview_gen_;
  cells_data_ = preview.data();
  SolverConfig cfg;
  cfg.prof = &bundle_.targets[target_idx].film_prof.data;
  cfg.knee = AUTO_KNEE;
  cfg.shoulder = params.shoulder;
  cfg.gain_curves = gain_curves_;
  cfg.gain_trc_eval = gain_trc_eval_;
  intent_cells(cfg, input_matrix_, stats_.grid.data(), n, {params.e, params.g, params.b}, optimiser.data());
  std::vector<float>& c = correction_[target_idx];
  c.resize(picture.size());
  for (size_t i = 0; i < picture.size(); ++i) c[i] = picture[i] - optimiser[i];
}

void SearchFrame::restore_corrections(const std::map<int, std::vector<float>>& saved) {
  for (const auto& [target_idx, c] : saved) correction_[target_idx] = c;
}

void SearchFrame::render_preview(const ProfileData& pd, const ConversionParams& params, std::vector<uint8_t>& out) {
  ++preview_gen_;  // a new preview: the cells kept from the last one are not reused
  const Clock::time_point t0 = Clock::now();
  // input_matrix_ with its rows scaled by E, E g and E b (with gain curves: by E, and g and b in the curves)
  SolverConfig sc;
  sc.prof = &pd;
  sc.knee = AUTO_KNEE;
  sc.shoulder = shoulder_of(params);
  sc.gain_curves = gain_curves_;
  float m[9];
  std::vector<float> trc[3];
  const negicc::PipelineConfig pc = candidate_config(sc, input_matrix_, {params.e, params.g, params.b}, m, trc);
  out.resize((size_t)crop_.w * crop_.h * 3);
  negicc::RgbView crop_view = frame_.crop_and_orient(crop_.x0, crop_.y0, crop_.w, crop_.h, 0, false, false);
  negicc::RenderArgs ra{};
  ra.in_view = &crop_view;
  ra.width = crop_.w;
  ra.height = crop_.h;
  ra.matrix = m;
  ra.cfg = pc;
  ra.out_type = 1;
  ra.out = out.data();
  render(ra);
  render_time_ += Clock::now() - t0;
}

void SearchFrame::render_preview(int target_idx, const ConversionParams& params, std::vector<uint8_t>& out) {
  render_preview(bundle_.targets[target_idx].film_prof.data, params, out);
}

bool SearchFrame::predict(const std::vector<uint8_t>& preview, std::vector<float>& mu, std::vector<float>& sigma) {
  const Clock::time_point t0 = Clock::now();
  DinoV3InferenceResult r;
  try {
    r = engine_.infer(preview.data(), crop_.w, crop_.h, crop_.w * 3);
  } catch (const std::exception& e) {
    std::cerr << "ERROR! DINOv3 inference failed: " << control_escaped(e.what()) << std::endl;
    return false;
  }
  infer_time_ += Clock::now() - t0;
  out_.inferences++;
  const size_t n = stats_.grid.size();
  if (r.grid_w != stats_.grid_w || r.grid_h != stats_.grid_h || r.mu.size() != n || r.sigma.size() != n) {
    std::cerr << "ERROR! DINOv3 intent field " << r.grid_w << "x" << r.grid_h << " does not match the frame grid "
              << stats_.grid_w << "x" << stats_.grid_h << std::endl;
    return false;
  }
  // Every loss divides by sigma: a non-positive or non-finite sigma, or a non-finite mu, would make the search's
  // and the curve fit's losses NaN or infinite (as dinov3_engine.cc's infer_checked rejects them).
  for (size_t i = 0; i < n; ++i) {
    if (!(r.sigma[i] > 0.0f) || !std::isfinite(r.sigma[i]) || !std::isfinite(r.mu[i])) {
      std::cerr << "ERROR! DINOv3 intent field has a non-positive or non-finite sigma or mu at " << i << std::endl;
      return false;
    }
  }
  mu = std::move(r.mu);
  sigma = std::move(r.sigma);
  last_neutral_p_ = r.neutral_p.size() == n / 3 ? std::move(r.neutral_p) : std::vector<float>();
  last_tone_features_.clear();
  if (r.pooled.size() == 1152 && r.token_sd.size() == 768) {
    last_tone_features_ = r.pooled;
    last_tone_features_.insert(last_tone_features_.end(), r.token_sd.begin(), r.token_sd.end());
  }
  return true;
}

void SearchFrame::set_lightness_target(const std::vector<float>& mu, const std::vector<float>& sigma) {
  const size_t n = mu.size() / 3;
  target_mu_l_.resize(n);
  target_sigma_l_.resize(n);
  for (size_t i = 0; i < n; ++i) {
    target_mu_l_[i] = mu[i * 3];
    target_sigma_l_[i] = sigma[i * 3];
  }
}

void SearchFrame::render_net_preview(const ProfileData& pd, const ConversionParams& params, std::vector<uint8_t>& out,
                                     int& net_w, int& net_h) {
  const Clock::time_point t0 = Clock::now();
  float m[9];
  negicc::candidate_matrix(input_matrix_, params.e, params.g, params.b, m);
  std::vector<uint8_t> full((size_t)crop_.w * crop_.h * 3);
  negicc::RgbView crop_view = frame_.crop_and_orient(crop_.x0, crop_.y0, crop_.w, crop_.h, 0, false, false);
  negicc::RenderArgs ra{};
  ra.in_view = &crop_view;
  ra.width = crop_.w;
  ra.height = crop_.h;
  ra.matrix = m;
  ra.cfg = make_pipeline_config(pd, AUTO_KNEE, shoulder_of(params));
  ra.out_type = 1;
  ra.out = full.data();
  render(ra);
  const negicc::AspectPreservedShape sh =
      negicc::compute_aspect_preserved_shape(crop_.w, crop_.h, engine_.max_size(), engine_.patch_size());
  net_w = sh.target_w;
  net_h = sh.target_h;
  out.resize((size_t)net_w * net_h * 3);
  antialiased_bilinear_resize_rgb(full.data(), crop_.w, crop_.h, crop_.w * 3, out.data(), net_w, net_h);
  render_time_ += Clock::now() - t0;
}

bool SearchFrame::predict_net(const std::vector<uint8_t>& preview, int w, int h, std::vector<float>& mu,
                              std::vector<float>& sigma, std::vector<float>& tone_features) {
  const Clock::time_point t0 = Clock::now();
  DinoV3InferenceResult r;
  try {
    r = engine_.infer(preview.data(), w, h, w * 3);
  } catch (const std::exception& e) {
    std::cerr << "ERROR! DINOv3 inference failed: " << control_escaped(e.what()) << std::endl;
    return false;
  }
  infer_time_ += Clock::now() - t0;
  out_.inferences++;
  const size_t n = stats_.grid.size();
  if (r.grid_w != stats_.grid_w || r.grid_h != stats_.grid_h || r.mu.size() != n || r.sigma.size() != n) {
    std::cerr << "ERROR! DINOv3's intent field is on a " << r.grid_w << " x " << r.grid_h << " grid ("
              << r.mu.size() << " cells), the frame's statistics on " << stats_.grid_w << " x " << stats_.grid_h
              << std::endl;
    return false;
  }
  // As predict: a field that is not finite, or a sigma not above 0, is no prediction.
  for (size_t i = 0; i < n; ++i) {
    if (!(r.sigma[i] > 0.0f) || !std::isfinite(r.sigma[i]) || !std::isfinite(r.mu[i])) return false;
  }
  mu = std::move(r.mu);
  sigma = std::move(r.sigma);
  tone_features.clear();
  auto finite = [](const std::vector<float>& v) {
    return std::all_of(v.begin(), v.end(), [](float x) { return std::isfinite(x); });
  };
  if (r.pooled.size() == 1152 && r.token_sd.size() == 768 && finite(r.pooled) && finite(r.token_sd)) {
    tone_features = r.pooled;
    tone_features.insert(tone_features.end(), r.token_sd.begin(), r.token_sd.end());
  }
  return true;
}

float SearchFrame::residual(const std::vector<uint8_t>& preview, const std::vector<float>& mu,
                            const std::vector<float>& sigma) {
  const Clock::time_point t0 = Clock::now();
  const int n = stats_.grid_w * stats_.grid_h;
  const bool reuse = cells_gen_ == preview_gen_ && cells_data_ == preview.data() && cells_.size() == (size_t)n * 3;
  const float err = reuse ? residual_from_cells(cells_.data(), n, mu.data(), sigma.data())
                          : self_consistency_residual(preview.data(), crop_.w, crop_.h, stats_.grid_w,
                                                      stats_.grid_h, engine_.patch_size(), mu.data(), sigma.data());
  residual_time_ += Clock::now() - t0;
  return err;
}

float SearchFrame::colour_residual(const std::vector<uint8_t>& preview, const std::vector<float>& mu,
                                   const std::vector<float>& sigma) {
  const Clock::time_point t0 = Clock::now();
  const std::vector<float> lab = patch_lab(preview);
  const size_t n = lab.size() / 3;
  double sum = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double a = (lab[i * 3 + 1] - mu[i * 3 + 1]) / sigma[i * 3 + 1];
    const double b = (lab[i * 3 + 2] - mu[i * 3 + 2]) / sigma[i * 3 + 2];
    sum += (a * a + b * b) / 2.0;
  }
  residual_time_ += Clock::now() - t0;
  return n > 0 ? (float)(sum / (double)n) : 0.0f;
}

float SearchFrame::search(int target_idx, const std::vector<float>& mu, const std::vector<float>& sigma,
                          const ConversionParams* initial, const float e_bounds[3], ConversionParams& out,
                          bool pullback_search) {
  const Clock::time_point t0 = Clock::now();
  SolverConfig cfg;
  cfg.prof = &bundle_.targets[target_idx].film_prof.data;
  cfg.knee = AUTO_KNEE;
  cfg.shoulder = initial ? shoulder_of(*initial) : shoulder_fixed_;
  cfg.gain_curves = gain_curves_;
  cfg.gain_trc_eval = gain_trc_eval_;
  if (pullback_search) {
    Enclosure enc;
    const float g_scale = bundle_.has_crosstalk ? 1.0f : e_norm_;
    const float g_lo_ref = std::max(1.0f, stats_.g_lo) * g_scale;
    const float g_hi_ref = std::max(std::max(1.0f, stats_.g_lo) + 1.0f, stats_.g_hi) * g_scale;
    if (bracket_enclosure(bundle_.targets[target_idx], target_idx, g_lo_ref, g_hi_ref, enc)) {
      cfg.enc_e_min = enc.e_min;
      cfg.enc_e_max = enc.e_max;
    }
  }
  cfg.pin_e = pin_e_;
  cfg.pin_g = pin_g_;
  cfg.pin_b = pin_b_;
  IntentGains init, res;
  if (initial) {
    init = {(pin_mask_ & PIN_E) ? pin_e_ : initial->e, (pin_mask_ & PIN_G) ? pin_g_ : initial->g,
            (pin_mask_ & PIN_B) ? pin_b_ : initial->b};
  }
  // The field the optimiser aims at: the field minus this bracket's last measured correction (update_correction).
  std::vector<float> mu_aim;
  const float* mu_opt = mu.data();
  const auto corr = correction_.find(target_idx);
  if (corr != correction_.end() && corr->second.size() == mu.size()) {
    mu_aim.resize(mu.size());
    for (size_t i = 0; i < mu.size(); ++i) mu_aim[i] = mu[i] - corr->second[i];
    mu_opt = mu_aim.data();
  }
  const float loss = optimize_target_for_intent(cfg, input_matrix_, stats_.grid.data(), stats_.grid_w,
                                                stats_.grid_h, mu_opt, sigma.data(), initial ? &init : nullptr,
                                                e_bounds, pin_mask_, res);
  out = {res.e, res.g, res.b, cfg.shoulder};
  search_time_ += Clock::now() - t0;
  return loss;
}

bool SearchFrame::fixed_point(int target_idx, const ConversionParams& start, float e_bounds[3], FixedPointResult& fp,
                              bool pullback_search) {
  if (e_bounds[0] > e_bounds[1]) std::swap(e_bounds[0], e_bounds[1]);  // the centre stays the caller's
  ConversionParams curr = start, best;
  curr.shoulder = shoulder_of(start);
  float prev_err = std::numeric_limits<float>::infinity();
  float cur_q995 = 0.0f, best_q995 = 0.0f;
  std::vector<float> best_mu, best_sigma, best_p, best_tone;
  FixedPointStatus status = FixedPointStatus::kMaxIters;
  int steps = 0;
  bool have_best = false;
  float best_err = 0.0f;
  std::vector<uint8_t> preview;
  std::vector<float> mu, sigma;
  for (int it = 0; it < max_steps_; ++it) {
    // x_hi from the pre-shoulder render at the incoming parameters; held through this iteration's search.
    if (shoulder_auto_) curr.shoulder = measure_shoulder(target_idx, curr, &cur_q995);
    render_preview(target_idx, curr, preview);
    update_correction(target_idx, curr, preview);
    if (!predict(preview, mu, sigma)) return false;
    // The L* the model asks for follows the picture it is shown, so a loop re-predicting L* from its own render
    // drifts lighter or darker by itself, and residuals measured against different fields cannot rank lightness:
    // two finalists that screening placed at the same L* ended 10-14 L* apart and the lower residual picked one.
    // L* is held to the frame's one lightness target; a* and b* keep the re-prediction.
    if (target_mu_l_.size() * 3 == mu.size()) {
      for (size_t i = 0; i < target_mu_l_.size(); ++i) {
        mu[i * 3] = target_mu_l_[i];
        sigma[i * 3] = target_sigma_l_[i];
      }
    }
    const float err = colour_score_ ? colour_residual(preview, mu, sigma) : residual(preview, mu, sigma);
    if (!have_best || err < best_err) {
      have_best = true;
      best_err = err;
      best = curr;
      best_q995 = cur_q995;
      best_mu = mu;  // kept for the shoulder guard and for the sidecar's intent field
      best_sigma = sigma;
      best_p = last_neutral_p_;
      best_tone = last_tone_features_;
    }
    if (it > 0 && err > prev_err * 1.25f && (err - prev_err) > 1.5f) {
      status = FixedPointStatus::kDiverged;
      steps++;
      break;
    }
    ConversionParams next;
    search(target_idx, mu, sigma, &curr, e_bounds, next, pullback_search);
    const float dp = std::fabs(next.e - curr.e) + std::fabs(next.g - curr.g) + std::fabs(next.b - curr.b);
    const float rel = it > 0 ? std::fabs(err - prev_err) / std::max(1e-4f, prev_err) : 1.0f;
    steps++;
    if (verbose_) {
      std::cout << "    T" << target_idx + 1 << " step " << it << ": E " << fixed(curr.e, 4) << " g "
                << fixed(curr.g, 4) << " b " << fixed(curr.b, 4) << " resid " << fixed(err, 4);
      if (shoulder_auto_ || curr.shoulder > negicc::kShoulderOff) {
        std::cout << " x_hi " << fixed(curr.shoulder, 3) << " (q995 " << fixed(cur_q995, 3)
                  << ", enclosure log2(E/e_max) " << fixed(enclosure_log2(target_idx, curr.e), 2, true) << ")";
      }
      std::cout << "\n";
    }
    // What counts as converged, besides parameters that hold still (dp). TriLED: a residual that holds still within
    // TOL_REL_ERR. White light: a residual past its minimum, and not a residual that holds still: there it often
    // moves by about 1.5% a step while g and b are still walking, and a change of 0.1% in one channel then decided
    // whether the loop stopped at its second step or ran on to a residual 15% lower. Another bracket won and the
    // picture's median moved by up to 19 L*. The scene held at the print's exposure (set_colour_score) takes the
    // white-light rule on either light: one rule for the one search, and a score that holds still can stop the loop
    // while g and b are still moving.
    const bool still_rule = bundle_.has_crosstalk && !colour_score_;
    const bool rel_conv = still_rule && (!pullback_search || err <= prev_err) && rel <= TOL_REL_ERR;
    const bool past_min = !still_rule && it >= 2 && err >= prev_err && prev_err > best_err;
    // Step 0's search returned its start exactly: step 1 would measure the same x_hi, render the same preview,
    // predict the same field and search to the same parameters again, then stop on dp = 0 with step 0 still the
    // best (its residual is not lower). The loop stops here instead, when a step 1 would have run.
    const bool start_held =
        it == 0 && it + 1 < max_steps_ && next.e == curr.e && next.g == curr.g && next.b == curr.b;
    if (start_held || (it > 0 && (dp <= TOL_PARAM || rel_conv || past_min))) {
      if (verbose_ && past_min) std::cout << "    T" << target_idx + 1 << ": residual passed minimum, keeping best\n";
      if (verbose_ && start_held) std::cout << "    T" << target_idx + 1 << ": step 0 kept its start\n";
      status = FixedPointStatus::kConverged;
      break;
    }
    curr = next;
    prev_err = err;
  }
  fp.target_idx = target_idx;
  fp.params = best;
  fp.shoulder_q995 = best_q995;
  fp.shoulder_knee = 1.0f;
  fp.shoulder_guard = false;
  if (best.shoulder > negicc::kShoulderOff) shoulder_guard(target_idx, best, best_mu, best_sigma, fp);
  fp.residual = best_err;
  fp.status = status;
  fp.steps = steps;
  fp.mu = std::move(best_mu);
  fp.sigma = std::move(best_sigma);
  fp.neutral_p = std::move(best_p);
  fp.tone_features = std::move(best_tone);
  fp.grid_w = stats_.grid_w;
  fp.grid_h = stats_.grid_h;
  return true;
}

void SearchFrame::shoulder_guard(int target_idx, const ConversionParams& p, const std::vector<float>& mu,
                                 const std::vector<float>& sigma, FixedPointResult& fp) {
  negicc::PipelineConfig pc{};
  negicc::set_shoulder(pc, p.shoulder);
  fp.shoulder_knee = pc.shoulder_x_k;
  if (mu.empty()) return;
  SolverConfig cfg;
  cfg.prof = &bundle_.targets[target_idx].film_prof.data;
  cfg.knee = AUTO_KNEE;
  const IntentGains cand{p.e, p.g, p.b};
  auto mean_loss = [&](float shoulder) {
    cfg.shoulder = shoulder;
    IntentLoss l;
    intent_loss(cfg, input_matrix_, stats_.grid.data(), stats_.grid_w * stats_.grid_h, &cand, 1, mu.data(),
                sigma.data(), &l);
    return (double)l.L;
  };
  const double with = mean_loss(p.shoulder), without = mean_loss(1.0f);
  fp.shoulder_guard = with > 1.02 * without;
  if (verbose_) {
    std::cout << "    T" << target_idx + 1 << " Shoulder: q995=" << fixed(fp.shoulder_q995, 3)
              << ", x_hi=" << fixed(p.shoulder, 3) << ", knee=" << fixed(fp.shoulder_knee, 3)
              << ", enclosure log2(E/e_max)=" << fixed(enclosure_log2(target_idx, p.e), 2, true) << ", L* loss "
              << fixed((float)with, 3) << " vs " << fixed((float)without, 3) << " without"
              << (fp.shoulder_guard ? " (guard)" : "") << "\n";
  }
}

std::vector<ClipStats> SearchFrame::highlight_clip(int target_idx, const std::vector<ConversionParams>& candidates,
                                                   const float ceil[3]) {
  std::vector<float> matrices(candidates.size() * 9);
  for (size_t i = 0; i < candidates.size(); ++i) {
    const ConversionParams& p = candidates[i];
    negicc::candidate_matrix(input_matrix_, p.e, p.g, p.b, &matrices[i * 9]);
  }
  // The candidates share one shoulder (they differ in E, g, b around one render): the first one's. The clip
  // counts read the pre-shoulder value; only the median L* is post-shoulder.
  return measure_highlight_clip(frame_, crop_, matrices, AUTO_KNEE, bundle_.targets[target_idx].film_prof.data,
                                ceil, candidates.empty() ? shoulder_fixed_ : shoulder_of(candidates[0]), nullptr,
                                renderer_);
}

float SearchFrame::enclosure_log2(int target_idx, float e) const {
  Enclosure enc;
  const float g_lo = std::max(1.0f, stats_.g_lo);
  const float g_hi = std::max(g_lo + 1.0f, stats_.g_hi);
  const float g_scale = bundle_.has_crosstalk ? 1.0f : e_norm_;
  if (!(e > 0.0f) ||
      !bracket_enclosure(bundle_.targets[target_idx], target_idx, g_lo * g_scale, g_hi * g_scale, enc) ||
      !(enc.e_max > 0.0f))
    return std::numeric_limits<float>::quiet_NaN();
  return std::log2(e / enc.e_max);
}

float SearchFrame::measure_shoulder(int target_idx, const ConversionParams& p, float* q995) {
  const Clock::time_point t0 = Clock::now();  // the extra pre-shoulder pass per iteration is render time
  static const float kCeil[3] = {255.0f, 255.0f, 255.0f};
  float m[9];
  negicc::candidate_matrix(input_matrix_, p.e, p.g, p.b, m);
  std::vector<float> matrices(m, m + 9);
  std::vector<uint64_t> hist(negicc::kMaxHistBins, 0);
  measure_highlight_clip(frame_, crop_, matrices, AUTO_KNEE, bundle_.targets[target_idx].film_prof.data, kCeil,
                         1.0f, hist.data(), renderer_);
  const float x_hi = shoulder_x_hi_from_hist(hist.data(), q995);
  render_time_ += Clock::now() - t0;
  return x_hi;
}

void SearchFrame::write_timings() const {
  out_.render_time = render_time_;
  out_.infer_time = infer_time_;
  out_.search_time = search_time_;
  out_.residual_time = residual_time_;
}

namespace {

// The merged input matrix M_frame (ParamSearchResult): the crosstalk rows scaled by normalization_target / film
// base and by the exposure ratio between the film base capture and the scan.
void merged_matrix(const ProfileBundle& bundle, const float fb[3], float exposure_ratio, float out[9]) {
  for (int r = 0; r < 3; ++r) {
    const float scale = fb[r] > 0 ? (bundle.normalization_target / fb[r]) * exposure_ratio : 1.0f;
    for (int c = 0; c < 3; ++c) out[r * 3 + c] = bundle.crosstalk_matrix[r * 3 + c] * scale;
  }
}

}  // namespace

float frame_scaled(float v, const char* what) {
  if (!(std::isfinite(v) && v > 0.0f))
    throw std::invalid_argument(std::string(what) + " is not a finite number above 0 as a float: the film base or the "
                                "scan's shutter and ISO are outside what the conversion can scale");
  return v;
}

void frame_matrix_finite(const float m[9]) {
  for (int i = 0; i < 9; ++i)
    if (!std::isfinite(m[i]))
      throw std::invalid_argument("the input matrix is not finite: the film base or the scan's shutter and ISO are "
                                  "outside what the conversion can scale");
}

// ---- Public API ----------------------------------------------------------------------------------------------

FrameScale frame_scale(const ProfileBundle& bundle, float scan_shutter_s, float scan_iso,
                       const ParamSearchOptions& opts) {
  FrameScale s;
  const float* fb = opts.film_base_rgb;
  if (!fb && opts.film_base_rgb_d) {
    for (int i = 0; i < 3; ++i) s.fb[i] = (float)opts.film_base_rgb_d[i];
    fb = s.fb;
  }
  const bool given_fb = fb != nullptr;
  if (!fb) fb = bundle.film_base_avg;
  if (fb != s.fb) std::copy(fb, fb + 3, s.fb);
  // A given base reaches the matrix as a float (narrowed from double here): it must stay a finite number above 0.
  if (given_fb)
    for (int i = 0; i < 3; ++i) frame_scaled(s.fb[i], "the film base");
  const float fb_t = bundle.film_base_shutter.empty() ? 0.125f : shutter_to_seconds(bundle.film_base_shutter);
  const float fb_exposure = fb_t * (bundle.film_base_iso / 100.0f);
  // A measured base comes from this capture: no exposure ratio.
  const bool has_custom_fb =
      (opts.film_base_rgb != nullptr || opts.film_base_rgb_d != nullptr) && opts.film_base_from_scan;
  // The scan's exposure divides the bundle's: without a base from this capture it must be a positive finite number.
  const float scan_exposure = scan_shutter_s * (scan_iso / 100.0f);
  if (!has_custom_fb && !(scan_exposure > 0.0f && std::isfinite(scan_exposure)))
    throw std::invalid_argument("the scan's shutter and ISO must be positive finite numbers");
  s.ratio_frame = frame_scaled(has_custom_fb ? 1.0f : fb_exposure / scan_exposure, "the exposure ratio of the scan");
  // Each row's scale, normalization_target / fb * ratio, for a base that is used (merged_matrix).
  for (int r = 0; r < 3; ++r)
    if (s.fb[r] > 0) frame_scaled((bundle.normalization_target / s.fb[r]) * s.ratio_frame, "a row's scale");
  const float ratio_ref = fb_exposure / (REFERENCE_SHUTTER_S * (REFERENCE_ISO / 100.0f));
  float ref_matrix[9];
  merged_matrix(bundle, s.fb, s.ratio_frame, s.frame_matrix);
  merged_matrix(bundle, bundle.film_base_avg, ratio_ref, ref_matrix);
  s.e_norm = frame_scaled((ref_matrix[4] != 0.0f) ? s.frame_matrix[4] / ref_matrix[4] : 1.0f, "e_norm");
  frame_scaled(1.0f / s.e_norm, "1 / e_norm");
  return s;
}

float measure_rolloff_x_hi(const ProfileBundle& bundle, int target_idx, const negicc::RgbView& frame,
                           double scan_shutter_s, double scan_iso, float e, float g, float b, float crop_ratio,
                           float* q995, const double* film_base_rgb, PreviewRenderer* renderer) {
  if (target_idx < 0 || (size_t)target_idx >= bundle.targets.size())
    throw std::invalid_argument("measure_rolloff_x_hi: target_idx is not one of the bundle's brackets");
  return measure_rolloff_x_hi(bundle, bundle.targets[target_idx].film_prof.data, frame, scan_shutter_s, scan_iso, e, g,
                              b, crop_ratio, q995, film_base_rgb, renderer);
}

float measure_rolloff_x_hi(const ProfileBundle& bundle, const negicc::ProfileData& prof_in,
                           const negicc::RgbView& frame,
                           double scan_shutter_s, double scan_iso, float e, float g, float b, float crop_ratio,
                           float* q995, const double* film_base_rgb, PreviewRenderer* renderer) {
  ProfileData prof = prof_in;
  ParamSearchOptions base_opts;
  base_opts.film_base_rgb_d = film_base_rgb;
  base_opts.film_base_from_scan = film_base_rgb != nullptr;
  const FrameScale scale = frame_scale(bundle, (float)scan_shutter_s, (float)scan_iso, base_opts);
  // As SearchFrame::measure_shoulder: M_frame at E (Auto's units), written as (M_frame / e_norm) * (E * e_norm).
  float input_matrix[9], m[9];
  for (int i = 0; i < 9; ++i) input_matrix[i] = scale.frame_matrix[i] / scale.e_norm;
  frame_matrix_finite(input_matrix);
  negicc::candidate_matrix(input_matrix, frame_scaled(e * scale.e_norm, "E in the reference's units"), g, b, m);
  static const float kCeil[3] = {255.0f, 255.0f, 255.0f};
  std::vector<uint64_t> hist(negicc::kMaxHistBins, 0);
  if (renderer) renderer->bind_frame(frame);
  measure_highlight_clip(frame, compute_inner_crop(frame.width, frame.height, crop_ratio), std::vector<float>(m, m + 9),
                         AUTO_KNEE, prof, kCeil, 1.0f, hist.data(), renderer);
  return shoulder_x_hi_from_hist(hist.data(), q995);
}

// L* of a grey whose luminance is multiplied by 2 ** stops (CIE L* <-> relative luminance Y). CIE 1976 L* with CIE
// 15's exact kLabKappa and kLabEpsilon, whose product is the break in L*, 8.
static float lstar_after_stops(float L, float stops) {
  double Y = L > 8.0f ? std::pow(((double)L + 16.0) / 116.0, 3.0) : (double)L / negicc::kLabKappa;
  Y *= std::pow(2.0, (double)stops);
  return (float)(Y > negicc::kLabEpsilon ? 116.0 * std::cbrt(Y) - 16.0 : negicc::kLabKappa * Y);
}

bool solve_grey_knobs(const ProfileData& prof, float base_e, float base_g, float base_b, float brightness_stops,
                      float tint_a, float warmth_b, KnobSolveResult& out, const ProfileData* grey_prof) {
  out.e = base_e;
  out.g = base_g;
  out.b = base_b;
  out.limited = false;
  out.grey_lab[0] = 50.0f;
  out.grey_lab[1] = 0.0f;
  out.grey_lab[2] = 0.0f;
  out.grey_miss = 0.0f;
  if (!(base_e > 0.0f) || !(base_g > 0.0f) || !(base_b > 0.0f) || !std::isfinite(base_e) || !std::isfinite(base_g) ||
      !std::isfinite(base_b) || !std::isfinite(brightness_stops) || !std::isfinite(tint_a) || !std::isfinite(warmth_b)) {
    return false;
  }

  const GreyPoint gp(prof, true);
  // The grey: the input grey_prof (else prof) renders as neutral L* 50.
  float log_t0[3], miss = 0.0f;
  if (!GreyPoint(grey_prof ? *grey_prof : prof, true).reference_grey(log_t0, &miss)) {
    out.grey_miss = miss;
    return false;
  }
  const float base[3] = {base_e, base_g, base_b};

  if (brightness_stops == 0.0f && tint_a == 0.0f && warmth_b == 0.0f) {
    gp.grey(log_t0, base, base, out.grey_lab);
    return true;
  }

  // A target Lab counts as reached when the Newton solve lands within 0.25 (Lab units) of it. An unreachable target
  // (past the profile's gamut at that grey) keeps as much as reachable: the whole colour change with the brightness
  // scaled back, else colour and brightness scaled back together, each by a 7-step bisection (to 1% of the change).
  constexpr float REACHABLE = 0.25f;
  const float anchor[3] = {50.0f, 0.0f, 0.0f};
  const float full[3] = {lstar_after_stops(50.0f, brightness_stops), tint_a, warmth_b};
  float egb[3];
  if (gp.gains(log_t0, base, full, egb) <= REACHABLE) {
    out.e = egb[0];
    out.g = egb[1];
    out.b = egb[2];
    out.limited = false;
    gp.grey(log_t0, base, egb, out.grey_lab);
    return true;
  }

  auto largest = [&](auto make_target, float best_out[3]) -> bool {
    float lo = 0.0f, hi = 1.0f;
    bool found = false;
    for (int i = 0; i < 7; ++i) {
      const float f = 0.5f * (lo + hi);
      float tgt[3], r[3];
      make_target(f, tgt);
      if (gp.gains(log_t0, base, tgt, r) <= REACHABLE) {
        lo = f;
        best_out[0] = r[0];
        best_out[1] = r[1];
        best_out[2] = r[2];
        found = true;
      } else {
        hi = f;
      }
    }
    return found;
  };

  const float colour_only[3] = {50.0f, tint_a, warmth_b};
  float colour_egb[3];
  float best[3] = {base_e, base_g, base_b};
  if (gp.gains(log_t0, base, colour_only, colour_egb) <= REACHABLE) {
    if (!largest(
            [&](float f, float tgt[3]) {
              tgt[0] = 50.0f + f * (full[0] - 50.0f);
              tgt[1] = tint_a;
              tgt[2] = warmth_b;
            },
            best)) {
      best[0] = colour_egb[0];
      best[1] = colour_egb[1];
      best[2] = colour_egb[2];
    }
  } else {
    largest(
        [&](float f, float tgt[3]) {
          for (int c = 0; c < 3; ++c) tgt[c] = anchor[c] + f * (full[c] - anchor[c]);
        },
        best);
  }
  out.e = best[0];
  out.g = best[1];
  out.b = best[2];
  out.limited = true;
  gp.grey(log_t0, base, best, out.grey_lab);
  return true;
}

// The knobs on a print (negicc #120): brightness moves the print's mid grey A (its curves recomputed at A), tint and
// warmth move g and b (in the print's curves), E held. The grey is the film point the print at (a0, g0, b0) renders as
// neutral L* 50; the solve finds (A, g, b) so that it renders at the target through the print at (A, g, b). Newton on
// (A, ln g, ln b) with central differences (kPrintKnobDA in A, GreyPoint's FD_STEP in ln g and ln b); unreachable
// targets are scaled back as solve_grey_knobs scales them. A stays in [a_lo, a_hi]: the print's curves hold flat past
// the ends of the grey balance curve, where the grey would not move with A.
//
// The print is built whole once, at (a0, g0, b0), where the grey is found; the Newton steps then read the grey's two
// entries of each input table at each (A, g, b) (entries_at) through that print's table, which is all the grey reads.
//
// With gains_held (ContinuousPrint::gains_held) g and b change no colour, and there is no input the print renders as a
// neutral grey to solve from: the grey is the input along the neutral direction GreyPoint starts from that the print at
// a0 renders at L* 50 (bisection in its level), and brightness moves A alone (Newton on L*, the same steps), g and b
// held. tint and warmth cannot move the print's colour there: given, they leave the result limited.
bool solve_print_knobs(const std::function<void(double a, double g, double b, ParsedFilmProfile& prof)>& print_at,
                       const PrintTableEntries& entries_at, double a0, float g0, float b0, double a_lo, double a_hi,
                       float brightness_stops, float tint_a, float warmth_b, PrintKnobResult& out, bool gains_held) {
  constexpr double kPrintKnobDA = 1e-3;      // APD: the step of d Lab / d A
  constexpr double kPrintKnobMaxDA = 0.1;    // APD: the largest Newton step in A (the paper's curve is
                                             // steep, and a full step overshoots there)
  constexpr int kPrintKnobIter = 30;         // Newton iterations at most
  constexpr double FD_STEP = 0.05, MAX_LOG_STEP = 0.25;   // ln g, ln b: GreyPoint's own values
  constexpr float TOLERANCE = 0.02f;         // GreyPoint's: every Lab component within it ends the solve
  constexpr float REACHABLE = 0.25f;         // as solve_grey_knobs
  out = PrintKnobResult{};
  out.a = a0; out.g = g0; out.b = b0;
  if (!std::isfinite(a0) || !std::isfinite(g0) || !std::isfinite(b0) || !(g0 > 0.0f) || !(b0 > 0.0f) ||
      !std::isfinite(a_lo) || !std::isfinite(a_hi) || !(a_lo < a_hi) || !(a_lo <= a0 && a0 <= a_hi) ||
      !std::isfinite(brightness_stops) || !std::isfinite(tint_a) || !std::isfinite(warmth_b)) {
    return false;
  }
  ParsedFilmProfile prof;
  print_at(a0, g0, b0, prof);
  float log_t0[3];
  if (gains_held) {
    // The level k of k * GreyPoint::kStartDir whose render is L* 50, by bisection (kPrintKnobBisectSteps halvings) over
    // GreyPoint's levels: on a print L* falls as k rises (more light through the negative prints darker).
    constexpr int kPrintKnobBisectSteps = 40;   // halvings of the 13 stops between the levels' ends: far below a code
    const float* dir = GreyPoint::kStartDir;
    const GreyPoint gp(prof.data);
    auto lstar_at = [&](double log_k) {
      const float t[3] = {(float)std::exp(log_k) * dir[0], (float)std::exp(log_k) * dir[1],
                          (float)std::exp(log_k) * dir[2]};
      return gp.lstar(t);
    };
    double lo = std::log((double)GreyPoint::level(0)), hi = std::log((double)GreyPoint::level(GreyPoint::kLevels - 1));
    const bool falls = lstar_at(lo) > lstar_at(hi);
    if (!((lstar_at(lo) - 50.0f) * (lstar_at(hi) - 50.0f) <= 0.0f)) return false;   // an end at 50 is the answer
    for (int it = 0; it < kPrintKnobBisectSteps; ++it) {
      const double mid = 0.5 * (lo + hi);
      if ((lstar_at(mid) > 50.0f) == falls) lo = mid; else hi = mid;
    }
    for (int c = 0; c < 3; ++c) log_t0[c] = (float)(0.5 * (lo + hi)) + std::log(dir[c]);
  } else if (!GreyPoint(prof.data, true).reference_grey(log_t0)) {
    return false;
  }
  const float one[3] = {1.0f, 1.0f, 1.0f};
  // The grey's input to the profile is the same at every (A, g, b): the gains are in the print's curves, after the
  // knee, and E is held. So it reads entries k_c and k_c + 1 of each input table (apply_trc) and nothing else of them:
  // render rewrites those two entries alone (entries_at) in a copy of the tables, the table itself shared with prof,
  // and renders the grey through that, as through the print built whole at (A, g, b).
  int k[3];
  const negicc::Rgb grey_in = GreyPoint(prof.data).grey_corrected(log_t0, one, one);
  const float grey_in_c[3] = {grey_in.r, grey_in.g, grey_in.b};
  for (int c = 0; c < 3; ++c) {
    const int n = prof.data.in_trc_size[c];
    if (n != kPrintTrcPoints || (int)prof.in_trc[c].size() != n) return false;   // not a print profile's tables
    k[c] = (int)(grey_in_c[c] * (n - 1));   // as apply_trc indexes the table
    k[c] = k[c] < 0 ? 0 : (k[c] > n - 2 ? n - 2 : k[c]);
  }
  std::vector<float> trc[3] = {prof.in_trc[0], prof.in_trc[1], prof.in_trc[2]};
  ProfileData at = prof.data;
  for (int c = 0; c < 3; ++c) at.in_trc[c] = trc[c].data();
  auto render = [&](double a, double lg, double lb, float lab[3]) {
    float e[3][2];
    entries_at(a, std::exp(lg), std::exp(lb), k, e);
    for (int c = 0; c < 3; ++c) {
      trc[c][k[c]] = e[c][0];
      trc[c][k[c] + 1] = e[c][1];
    }
    GreyPoint(at).grey(log_t0, one, one, lab);
  };
  if (brightness_stops == 0.0f && tint_a == 0.0f && warmth_b == 0.0f) {   // as solve_grey_knobs: nothing to move
    render(a0, std::log((double)g0), std::log((double)b0), out.grey_lab);
    return true;
  }
  if (gains_held) {
    const double lg = std::log((double)g0), lb = std::log((double)b0);
    const float target = lstar_after_stops(50.0f, brightness_stops);
    double a = a0;
    float lab[3];
    render(a, lg, lb, lab);
    for (int it = 0; it < kPrintKnobIter && std::fabs(target - lab[0]) > TOLERANCE; ++it) {
      const double ap = std::min(a + kPrintKnobDA, a_hi), am = std::max(a - kPrintKnobDA, a_lo);
      float lp[3], lm[3];
      render(ap, lg, lb, lp);
      render(am, lg, lb, lm);
      const double slope = (lp[0] - lm[0]) / (ap - am);
      if (!(std::fabs(slope) > 1e-12)) break;
      a = std::clamp(a + std::clamp((target - lab[0]) / slope, -kPrintKnobMaxDA, kPrintKnobMaxDA), a_lo, a_hi);
      render(a, lg, lb, lab);
    }
    out.a = a;
    for (int c = 0; c < 3; ++c) out.grey_lab[c] = lab[c];
    out.limited = std::fabs(target - lab[0]) > REACHABLE || tint_a != 0.0f || warmth_b != 0.0f;
    return true;
  }
  auto solve_to = [&](const float target[3], double x_out[3]) -> float {
    double x[3] = {a0, std::log((double)g0), std::log((double)b0)};
    float lab[3];
    render(x[0], x[1], x[2], lab);
    for (int it = 0; it < kPrintKnobIter; ++it) {
      double r[3];
      bool within = true;
      for (int c = 0; c < 3; ++c) { r[c] = target[c] - lab[c]; within = within && std::fabs(r[c]) <= TOLERANCE; }
      if (within) break;
      double J[9];
      const double h[3] = {kPrintKnobDA, FD_STEP, FD_STEP};
      for (int v = 0; v < 3; ++v) {     // central differences, as GreyPoint; one-sided at an end of A's range
        double xp[3] = {x[0], x[1], x[2]}, xm[3] = {x[0], x[1], x[2]};
        xp[v] += h[v];
        xm[v] -= h[v];
        if (v == 0) {
          xp[0] = std::min(xp[0], a_hi);
          xm[0] = std::max(xm[0], a_lo);
        }
        float lp[3], lm[3];
        render(xp[0], xp[1], xp[2], lp);
        render(xm[0], xm[1], xm[2], lm);
        for (int c = 0; c < 3; ++c) J[c * 3 + v] = (lp[c] - lm[c]) / (xp[v] - xm[v]);
      }
      const double det = J[0] * (J[4] * J[8] - J[5] * J[7]) - J[1] * (J[3] * J[8] - J[5] * J[6]) +
                         J[2] * (J[3] * J[7] - J[4] * J[6]);
      if (!(std::fabs(det) > 1e-12)) break;
      double inv[9] = {
          (J[4] * J[8] - J[5] * J[7]) / det, (J[2] * J[7] - J[1] * J[8]) / det, (J[1] * J[5] - J[2] * J[4]) / det,
          (J[5] * J[6] - J[3] * J[8]) / det, (J[0] * J[8] - J[2] * J[6]) / det, (J[2] * J[3] - J[0] * J[5]) / det,
          (J[3] * J[7] - J[4] * J[6]) / det, (J[1] * J[6] - J[0] * J[7]) / det, (J[0] * J[4] - J[1] * J[3]) / det};
      double step[3];
      for (int v = 0; v < 3; ++v) step[v] = inv[v * 3] * r[0] + inv[v * 3 + 1] * r[1] + inv[v * 3 + 2] * r[2];
      step[0] = std::clamp(step[0], -kPrintKnobMaxDA, kPrintKnobMaxDA);
      step[1] = std::clamp(step[1], -MAX_LOG_STEP, MAX_LOG_STEP);
      step[2] = std::clamp(step[2], -MAX_LOG_STEP, MAX_LOG_STEP);
      for (int v = 0; v < 3; ++v) x[v] += step[v];
      x[0] = std::clamp(x[0], a_lo, a_hi);
      render(x[0], x[1], x[2], lab);
    }
    float e2 = 0.0f;
    for (int c = 0; c < 3; ++c) e2 += (target[c] - lab[c]) * (target[c] - lab[c]);
    for (int v = 0; v < 3; ++v) x_out[v] = x[v];
    return std::sqrt(e2);
  };
  const float full[3] = {lstar_after_stops(50.0f, brightness_stops), tint_a, warmth_b};
  double x[3];
  auto take = [&](const double xv[3], bool limited) {
    out.a = xv[0]; out.g = (float)std::exp(xv[1]); out.b = (float)std::exp(xv[2]); out.limited = limited;
    render(xv[0], xv[1], xv[2], out.grey_lab);
  };
  if (solve_to(full, x) <= REACHABLE) { take(x, false); return true; }
  auto largest = [&](auto make_target, double best[3]) -> bool {
    float lo = 0.0f, hi = 1.0f; bool found = false;
    for (int i = 0; i < 7; ++i) {
      const float f = 0.5f * (lo + hi); float tgt[3]; double xr[3];
      make_target(f, tgt);
      if (solve_to(tgt, xr) <= REACHABLE) { lo = f; for (int v = 0; v < 3; ++v) best[v] = xr[v]; found = true; }
      else hi = f;
    }
    return found;
  };
  const float colour_only[3] = {50.0f, tint_a, warmth_b};
  double best[3] = {a0, std::log((double)g0), std::log((double)b0)}, xc[3];
  if (solve_to(colour_only, xc) <= REACHABLE) {
    for (int v = 0; v < 3; ++v) best[v] = xc[v];
    largest([&](float f, float t[3]) { t[0] = 50.0f + f * (full[0] - 50.0f); t[1] = tint_a; t[2] = warmth_b; }, best);
  } else {
    largest([&](float f, float t[3]) { t[0] = 50.0f + f * (full[0] - 50.0f); t[1] = f * tint_a; t[2] = f * warmth_b; },
            best);
  }
  take(best, true);
  return true;
}

bool knob_grey_lab(const ProfileData& grey_prof, const ProfileData& prof, const float base[3], const float egb[3],
                   float lab_out[3]) {
  for (int c = 0; c < 3; ++c)
    if (!(base[c] > 0.0f) || !std::isfinite(base[c]) || !(egb[c] > 0.0f) || !std::isfinite(egb[c])) return false;
  float log_t0[3];
  if (!GreyPoint(grey_prof, true).reference_grey(log_t0)) return false;
  GreyPoint(prof).grey(log_t0, base, egb, lab_out);
  return true;
}

float knob_grey_miss_stops(float brightness_stops, float grey_L) {
  auto Y = [](double L) { return L > 8.0 ? std::pow((L + 16.0) / 116.0, 3.0) : L / negicc::kLabKappa; };
  return (float)std::log2(Y(grey_L) / Y(lstar_after_stops(50.0f, brightness_stops)));
}

// For --probe_intent: the mean of a flat (c0, c1, c2) cell vector per channel, and writing the probe file.
std::vector<double> probe_mean3(const std::vector<float>& v) {
  double s[3] = {0, 0, 0};
  const size_t n = v.size() / 3;
  for (size_t i = 0; i < n; ++i)
    for (int c = 0; c < 3; ++c) s[c] += v[i * 3 + c];
  // No cells: NaN, which the JSON writes as null, so that "no cells" stays apart from a black, neutral Lab.
  const double nan = std::numeric_limits<double>::quiet_NaN();
  return n ? std::vector<double>{s[0] / n, s[1] / n, s[2] / n} : std::vector<double>{nan, nan, nan};
}

bool write_probe_file(const std::string& path, const nlohmann::json& doc, size_t n_renders, bool verbose) {
  std::ofstream f(path);
  if (!f) {
    std::cerr << "ERROR! Cannot write the probe file " << control_escaped(path) << std::endl;
    return false;
  }
  f << doc.dump() << "\n";
  if (!f) {
    std::cerr << "ERROR! Cannot write the probe file " << control_escaped(path) << std::endl;
    return false;
  }
  if (verbose) std::cout << "Auto: probe: " << n_renders << " renders written to " << control_escaped(path) << "\n";
  return true;
}

}  // namespace negicc
