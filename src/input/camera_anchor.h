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

// The camera's anchor (negicc.h includes it): the raw level a camera renders as mid grey, read from the camera's own
// JPEG inside the RAW. It needs only the standard library.

#ifndef NEGICC_CAMERA_ANCHOR_H
#define NEGICC_CAMERA_ANCHOR_H

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace negicc {

// --------------------------------------------------------------------------------------------------------------------
// The camera's anchor
// A photograph of a scene (--material virtual) has no film base to hold its exposure by. What stands in for it is the
// raw level the camera rendered as mid grey (L* 50), in stops from the sensor's clip: the anchor. It differs with the
// camera, with its dynamic-range mode (which exposes the RAW one or two stops under) and with the white balance (the
// clip is that of the channel the balance raises least), and the camera's own JPEG, which nearly every RAW carries,
// says where it is for this camera at these settings.
//
// It is read from the luminance of the two pictures alone, as quantiles, so the JPEG and the RAW need no alignment:
// the cameras' typical tone curve (kCameraToneY) is slid along the RAW's stops until it lays the RAW's quantiles on the
// JPEG's. Without a JPEG, or where it cannot be read, the anchor is the fixed level kCameraAnchorFixedStops.
//
// Measured on 32 RAW scene captures of 30 camera models (the Play Raw category of discuss.pixls.us): the anchors'
// median is 3.71 stops below the clip, 27 of 31 within half a stop of it, the farthest 1.75 below (a dynamic-range
// mode) and 1.23 above (an infrared frame under a manual white balance); this fit and the one level read where the
// JPEG crosses L* 50 differ by 0.14 stop (standard deviation), by 0.48 at most (a phone's locally tone-mapped JPEG).
// Rendered through the typical curve at its anchor, a frame's lightness quartiles lie 1.3 L* from its JPEG's on
// average (3.9 at most); at the fixed level 4.0 (19.4 at most).
// --------------------------------------------------------------------------------------------------------------------

// The quantiles a picture's luminance is given at: 0.5 %, 1 %, ... 99.5 %.
inline constexpr int kAnchorQuantiles = 199;

// The anchor where no JPEG gives one: the median of the measured cameras, in stops from the sensor's clip.
inline constexpr double kCameraAnchorFixedStops = -3.71;

// The stops the fit looks over, from the clip, in steps of kCameraAnchorStep.
inline constexpr double kCameraAnchorMinStops = -8.0;
inline constexpr double kCameraAnchorMaxStops = -1.0;
inline constexpr double kCameraAnchorStep = 0.01;

// The cameras' typical tone curve: the JPEG's linear luminance at kCameraToneCount levels of the RAW, a quarter stop
// apart from kCameraToneFirstStops, in stops from the anchor (0 is rendered at L* 50). The median over the measured
// frames of each frame's own quantile-to-quantile curve; below the first level it stays at the first value, above the
// last it is 1.
inline constexpr int kCameraToneCount = 45;
inline constexpr double kCameraToneFirstStops = -7.50;
inline constexpr double kCameraToneStepStops = 0.25;
inline constexpr double kCameraToneY[kCameraToneCount] = {
    0.00030, 0.00037, 0.00038, 0.00051, 0.00061, 0.00077, 0.00090, 0.00092,
    0.00117, 0.00123, 0.00146, 0.00178, 0.00238, 0.00290, 0.00352, 0.00417,
    0.00524, 0.00655, 0.00810, 0.01060, 0.01370, 0.01766, 0.02249, 0.03078,
    0.03996, 0.05144, 0.06597, 0.08552, 0.11268, 0.14220, 0.18172, 0.22464,
    0.26797, 0.32915, 0.37465, 0.45236, 0.52129, 0.58017, 0.62751, 0.70621,
    0.72499, 0.76594, 0.88657, 0.91496, 0.98482,
};

// The typical tone curve at x stops from the anchor.
inline double camera_tone(double x) {
  const double t = (x - kCameraToneFirstStops) / kCameraToneStepStops;
  if (!(t > 0.0)) return kCameraToneY[0];
  if (t >= kCameraToneCount - 1) return 1.0;
  const int i = (int)t;
  return kCameraToneY[i] + (kCameraToneY[i + 1] - kCameraToneY[i]) * (t - i);
}

// CIE L* of a linear luminance (1 is white).
inline double anchor_lstar(double y) {
  if (!(y > 0.0)) return 0.0;
  return y > 0.008856 ? 116.0 * std::cbrt(y) - 16.0 : 903.3 * y;
}

// The kAnchorQuantiles quantiles of a picture's luminance (each between the two samples around it, as numpy's
// percentile gives them); empty when the picture is.
inline std::vector<double> luminance_quantiles(std::vector<float> y) {
  std::vector<double> q;
  if (y.empty()) return q;
  std::sort(y.begin(), y.end());
  q.reserve(kAnchorQuantiles);
  for (int k = 0; k < kAnchorQuantiles; ++k) {
    const double pos = (0.5 + 0.5 * k) / 100.0 * (double)(y.size() - 1);
    const size_t i = (size_t)pos;
    const double f = pos - (double)i;
    q.push_back(i + 1 < y.size() ? y[i] + ((double)y[i + 1] - y[i]) * f : y[i]);
  }
  return q;
}

struct CameraAnchor {
  double stops = kCameraAnchorFixedStops;  // the anchor: log2 of the raw level (1 is the clip) rendered at L* 50
  bool from_jpeg = false;                  // read from the JPEG; else the fixed level, and why says why
  double residual = 0.0;                   // from_jpeg: the mean |L*| between the JPEG and the curve at the anchor
  int tones = 0;                           // the quantiles the fit read
  const char* why = "";

  double level() const { return std::exp2(stops); }
};

// The anchor of a frame from the quantiles of its RAW's linear luminance (1 is the sensor's clip) and of its JPEG's
// (linear, 1 is white), both at the kAnchorQuantiles quantiles. The fit reads the quantiles the JPEG holds between
// L* 8 and 92, or between 2 and 98 when those are fewer than 10, and takes the step of least mean |L*| (the first of
// equal ones). The fixed level, with why, where the quantiles are not kAnchorQuantiles finite rising values, the JPEG
// holds fewer than 10 tones, or the least lies at an end of the stops looked over.
inline CameraAnchor fit_camera_anchor(const std::vector<double>& raw_q, const std::vector<double>& jpeg_q) {
  CameraAnchor a;
  if ((int)raw_q.size() != kAnchorQuantiles || (int)jpeg_q.size() != kAnchorQuantiles) {
    a.why = "the luminance quantiles are missing";
    return a;
  }
  for (int k = 0; k < kAnchorQuantiles; ++k) {
    const bool rising = k == 0 || (raw_q[k] >= raw_q[k - 1] && jpeg_q[k] >= jpeg_q[k - 1]);
    if (!std::isfinite(raw_q[k]) || !std::isfinite(jpeg_q[k]) || raw_q[k] < 0.0 || jpeg_q[k] < 0.0 || !rising) {
      a.why = "the luminance quantiles are not finite rising values";
      return a;
    }
  }
  std::vector<double> stops, lstar;
  for (double lo = 8.0, hi = 92.0;; lo = 2.0, hi = 98.0) {
    stops.clear();
    lstar.clear();
    for (int k = 0; k < kAnchorQuantiles; ++k) {
      const double l = anchor_lstar(jpeg_q[k]);
      if (l > lo && l < hi) {
        stops.push_back(std::log2(std::max(raw_q[k], 1e-6)));
        lstar.push_back(l);
      }
    }
    if (stops.size() >= 10 || lo == 2.0) break;
  }
  a.tones = (int)stops.size();
  if (a.tones < 10) {
    a.why = "the camera's JPEG holds too few tones between black and white";
    return a;
  }
  const int steps = (int)std::lround((kCameraAnchorMaxStops - kCameraAnchorMinStops) / kCameraAnchorStep);
  int best = -1;
  double best_sum = 0.0;
  for (int s = 0; s <= steps; ++s) {
    const double at = kCameraAnchorMinStops + kCameraAnchorStep * s;
    double sum = 0.0;
    for (size_t k = 0; k < stops.size(); ++k) sum += std::fabs(anchor_lstar(camera_tone(stops[k] - at)) - lstar[k]);
    if (best < 0 || sum < best_sum) {
      best = s;
      best_sum = sum;
    }
  }
  if (best == 0 || best == steps) {
    a.why = "the camera's JPEG gives no anchor within the stops looked over";
    return a;
  }
  a.stops = kCameraAnchorMinStops + kCameraAnchorStep * best;
  a.from_jpeg = true;
  a.residual = best_sum / (double)stops.size();
  return a;
}

}  // namespace negicc

#endif  // NEGICC_CAMERA_ANCHOR_H
