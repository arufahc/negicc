// Copyright 2026 Alpha Lam <arufa.hc@gmail.com>
//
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

// The film frame detector, then the film base detector (see the frame detector and film base detector parts of
// negicc_core.h for their interfaces). The frame detector:
//
// Sizes used below
//   image   W x H        the input's pixel grid (FilmImage::width x height); never copied
//   lattice nx x ny      samples per channel (FilmImage::samples_x/y): about W / step x H / step
//   work    ww x wh      box-averaged lattice, long side <= params.work_size (1024): ~1024 x 683 for 3:2
//   canvas  cw x ch      the work image turned upright by the film's tilt; equals the work size when there is no
//                        tilt and is w cos + h sin wide and w sin + h cos tall otherwise: at 5 degrees a 3:2 work
//                        image is ~5% wider and ~13% taller
//   search  sw x sh      the canvas reduced to <= 320 px on the long side for the rectangle search
//
// Pipeline
//  1. downsample           image -> work: per channel box mean and box maximum (the maximum finds clipped light).
//                          The only pass over the whole input; large images read every k-th sample of each box.
//  2. estimate_rotation    work: projection profiles of near-axis edges of log luminance; the tilt in
//                          +-max_rotation_deg that makes the strip and frame edges the sharpest (0.02 degree steps).
//  3. build_canvas         work -> canvas: the work image turned by -tilt (bilinear), so the film is axis-aligned;
//                          canvas pixels outside the image are invalid.
//  4. classify             canvas: every pixel is LIGHT (bare light, sprocket holes), DARK (holder, carrier, very
//                          dense film), BASE (unexposed film: rebate, gaps between frames) or IMAGE (picture). Levels
//                          are relative to the film base and the bare light found in the same image, so the lamp's
//                          colour and the exposure cancel; space decides what levels cannot (bare light lies outside
//                          the film and reaches the border, a carrier is large, flat and reaches the border, holes
//                          are small, and clipped film, unlike clipped bare light, is neither a band nor an area
//                          whose lines are light from carrier to carrier). A film base given with a negative
//                          (FrameDetectionParams::film_base, from a capture of unexposed film) replaces the
//                          detector's own estimate, capped per channel at the clipped light's level (from the box
//                          maxima of 1) where the scan shows a clipped plateau.
//  5. detect_one_format    for one film format:
//     a. rectangle search  non-image pixels on long lines (line gate) feed a search for the largest rectangle of the
//                          frame's aspect with few non-image pixels inside (integral image), for both orientations;
//                          strip-direction evidence (film running off two opposite borders with non-film lines beside
//                          it) or params.axis_hint picks the orientation.
//     b. strip model       in the "view" (the canvas, transposed when the strip runs along y, so the strip always
//                          runs along view x): the frame's transverse edges from row profiles, px per mm from the
//                          format, the strip cut into frames at gaps (light, holder, or straight flat bands of film
//                          base between two transverse edges with picture beside them, found in line profiles along
//                          the strip), each frame end typed as a film gap, a hard limit (holder, light, strip end)
//                          or open (image border),
//                          the format's frame length laid from a trusted end where the measured length is not kept.
//                          The primary is the complete frame nearest the image centre (else the most visible); the
//                          neighbours are walked at the measured pitch. Then the strip's edges and ends (film base),
//                          the sprocket holes, and candidate base patches (gaps and rebate next to the primary).
//                          Without an axis hint, a square frame, a reading that is not confident, or one that found no
//                          film gap on the axis the border vote named is read again on the other strip axis; the other
//                          reading replaces it when it has evidence of its own and wins better_strip (try_alt).
//                          A second reading that saw no strip edge and found a worse rectangle than the first
//                          does not count its width as evidence of its own.
//     c. refine_edge_full  each edge of the primary moved to the steepest log-luminance step within a few pixels, on
//                          the full-resolution image (bilinear samples, 48 profiles per edge).
//  6. detect_film_frame    the format (or the best of all formats for AUTO), the crop (largest axis-aligned rectangle
//                          inside the tilted frame), and the flattest base patch (film_sample_patch, full resolution).
//
// Memory: besides the input (read in place) the detector allocates work-image sized buffers only: about 30 float or
// byte planes of the canvas size, transiently. For a 1024 px work image the peak, in classify, is about 50 MB: the six
// work planes (17 MB), the canvas (10 MB) and classify's own planes (about 23 MB, see there). Each allocation is marked
// "Allocates:" below.
//
// Units: the work image holds sample / white (1.0 is a clipped photosite). Densities and colour ratios are log2
// ("stops") unless named otherwise.

#include "negicc_core.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

namespace {

constexpr float kPi = 3.14159265358979f;   // pi in single precision
// The largest tilt search range (FrameDetectionParams::max_rotation_deg): a line's direction repeats every 180
// degrees, so +-90 covers every tilt. Larger ranges are refused (the search's 0.2 degree steps stop advancing in single
// precision long before a range is infinite).
constexpr float kMaxRotationDeg = 90.0f;

// Stops below the film base still counted as base (classify), and the spread a line of film base may have.
constexpr float kBaseMargin = 0.30f;

// Classes of canvas pixels (classify). INVALID is outside the image.
enum PixelClass : uint8_t { CL_INVALID = 0, CL_IMAGE = 1, CL_BASE = 2, CL_LIGHT = 3, CL_DARK = 4 };

// Film format geometry in mm. along: the frame's length along the strip; across: its height across the strip;
// film_width: the strip; gap_*: the gap between frames; len_tol: tolerated deviation of a measured frame length
// from along before the nominal length is used; sprockets: perforated (35mm).
// 135 film is specified in ISO 1007 and 120 film in ISO 732. The values are nominal: a 35 mm strip with a 36 x 24 mm
// frame, and a 61.5 mm strip whose frames are 56 mm across and 41.5, 56, 69.5 or 84 mm along; a camera's gate can
// differ from them.
struct FormatGeom {
  float along, across, film_width, gap_nominal, gap_min, gap_max, len_tol;
  bool sprockets;
};

FormatGeom format_geom(FilmFormat f) {
  switch (f) {
    case FILM_645: return {41.5f, 56.0f, 61.5f, 5.0f, 1.5f, 10.0f, 0.06f, false};
    case FILM_6X6: return {56.0f, 56.0f, 61.5f, 5.0f, 1.5f, 10.0f, 0.05f, false};
    case FILM_6X7: return {69.5f, 56.0f, 61.5f, 5.0f, 1.5f, 10.0f, 0.06f, false};
    case FILM_6X9: return {84.0f, 56.0f, 61.5f, 4.5f, 1.5f, 10.0f, 0.05f, false};
    case FILM_35MM:
    default: return {36.0f, 24.0f, 35.0f, 2.0f, 0.8f, 5.0f, 0.04f, true};
  }
}

// 35mm perforation (KS, Kodak Standard; SMPTE 139): width along the strip, height across and pitch in mm. They are
// 1.981 x 2.794 on a 4.75 pitch, given to two decimals.
constexpr float kHoleW = 1.98f, kHoleH = 2.79f, kHolePitch = 4.75f;

// p-th quantile (0..1). Takes a copy, partially sorted.
float percentile(std::vector<float> v, double p) {
  if (v.empty()) return 0.0f;
  const size_t k = (size_t)std::clamp(p * (double)(v.size() - 1), 0.0, (double)(v.size() - 1));
  std::nth_element(v.begin(), v.begin() + k, v.end());
  return v[k];
}

// Gaussian smoothing of a 1-D profile in place (edges replicated). Allocates: the kernel and one profile copy.
void smooth1d(std::vector<float>& v, float sigma) {
  if (sigma <= 0.3f || v.size() < 3) return;
  const int r = std::max(1, (int)std::ceil(2.5f * sigma));
  std::vector<float> k(2 * r + 1);
  float s = 0.0f;
  for (int i = -r; i <= r; ++i) s += (k[i + r] = std::exp(-0.5f * i * i / (sigma * sigma)));
  for (float& x : k) x /= s;
  const int n = (int)v.size();
  std::vector<float> o(n);
  for (int i = 0; i < n; ++i) {
    float a = 0.0f;
    for (int j = -r; j <= r; ++j) a += k[j + r] * v[std::clamp(i + j, 0, n - 1)];
    o[i] = a;
  }
  v.swap(o);
}

std::string join(const std::vector<std::string>& v) {
  std::string s;
  for (size_t i = 0; i < v.size(); ++i) {
    if (i) s += ",";
    s += v[i];
  }
  return s;
}

// A float plane of the work, canvas or search size.
struct Plane {
  int w = 0, h = 0;
  std::vector<float> d;
  void init(int W, int H, float v = 0.0f) { w = W; h = H; d.assign((size_t)W * H, v); }
  float& at(int x, int y) { return d[(size_t)y * w + x]; }
  float at(int x, int y) const { return d[(size_t)y * w + x]; }
};

// ---- Input access (in place) ----------------------------------------------------------------------------------

// Sample (i, j) of channel c, black subtracted, in sample units (not normalised), >= 0.
inline float sample_at(const FilmImage& im, int c, int i, int j) {
  const FilmChannel& ch = im.ch[c];
  const float v = (float)ch.data[(ptrdiff_t)i * ch.pitch + (ptrdiff_t)j * ch.stride] - ch.black;
  return v > 0.0f ? v : 0.0f;
}

// Channel c at image position (x, y) (pixel centres at +0.5), bilinear between its lattice samples, normalised.
float channel_bilinear(const FilmImage& im, int c, float x, float y) {
  const FilmChannel& ch = im.ch[c];
  const int nx = im.samples_x(), ny = im.samples_y();
  const float u = (x - 0.5f - (float)ch.x0) / (float)im.step;
  const float v = (y - 0.5f - (float)ch.y0) / (float)im.step;
  const int i0 = std::clamp((int)std::floor(u), 0, nx - 1), j0 = std::clamp((int)std::floor(v), 0, ny - 1);
  const int i1 = std::min(i0 + 1, nx - 1), j1 = std::min(j0 + 1, ny - 1);
  const float fu = std::clamp(u - (float)i0, 0.0f, 1.0f), fv = std::clamp(v - (float)j0, 0.0f, 1.0f);
  const float a = sample_at(im, c, i0, j0) * (1 - fu) + sample_at(im, c, i1, j0) * fu;
  const float b = sample_at(im, c, i0, j1) * (1 - fu) + sample_at(im, c, i1, j1) * fu;
  return (a * (1 - fv) + b * fv) / im.white;
}

float luminance_bilinear(const FilmImage& im, float x, float y) {
  return (channel_bilinear(im, 0, x, y) + channel_bilinear(im, 1, x, y) + channel_bilinear(im, 2, x, y)) *
         (1.0f / 3.0f);
}

// ---- 1. Downsample: image -> work -----------------------------------------------------------------------------

// The work image and its mapping to image pixels: image x = off_x + u * sx for work coordinate u (pixel u covers
// [u, u + 1)), likewise y.
struct WorkImage {
  int w = 0, h = 0;
  float sx = 1.0f, sy = 1.0f;    // image pixels per work pixel
  float off_x = 0.0f, off_y = 0.0f;
  Plane r, g, b;                 // box means, normalised
  Plane mr, mg, mb;              // box maxima, normalised
};

// The work image's long side is min(work_size, the image's long side in pixels), whatever the lattice step, so a
// CFA mosaic gives the same work image size (and the same pixel-sized constants downstream) as the RGB image of the
// same size. The usual case, a lattice at least that large, box-averages it; a smaller lattice (an image under
// ~2 x work_size pixels read as a Bayer mosaic) is interpolated up instead (upsample_lattice), by at most 2x.
// Allocates: the six work planes (6 x ww x wh floats) and, per thread, row accumulators of ww elements.
void upsample_lattice(const FilmImage& im, WorkImage& wi);

void downsample(const FilmImage& im, int work_size, WorkImage& wi) {
  const int nx = im.samples_x(), ny = im.samples_y();
  const int target = std::min({work_size, std::max(im.width, im.height), 2 * std::max(nx, ny)});
  const float s = (float)target / (float)std::max(nx, ny);
  wi.w = std::max(8, (int)std::lround(nx * s));
  wi.h = std::max(8, (int)std::lround(ny * s));
  wi.sx = (float)im.step * (float)nx / (float)wi.w;
  wi.sy = (float)im.step * (float)ny / (float)wi.h;
  // A lattice sample's centre is at x0 + i * step + 0.5; the work grid starts at the mean channel origin.
  const float mx0 = (im.ch[0].x0 + im.ch[1].x0 + im.ch[2].x0) / 3.0f;
  const float my0 = (im.ch[0].y0 + im.ch[1].y0 + im.ch[2].y0) / 3.0f;
  wi.off_x = mx0 + 0.5f - 0.5f * (float)im.step;
  wi.off_y = my0 + 0.5f - 0.5f * (float)im.step;
  for (Plane* p : {&wi.r, &wi.g, &wi.b, &wi.mr, &wi.mg, &wi.mb}) p->init(wi.w, wi.h);
  if (s > 1.0f) {
    upsample_lattice(im, wi);
    return;
  }
  // Large inputs: read every k-th sample along both axes, k = box size / 2.5 rounded down, so a box still averages 2
  // to 5 samples per axis (1 to 3 for a box under 2.5 samples): enough to suppress grain and noise at a fraction of
  // the reading cost.
  const int k = std::max(1, (int)((float)std::max(nx, ny) / (2.5f * (float)std::max(wi.w, wi.h))));
  const float inv_white = 1.0f / im.white;
  #pragma omp parallel
  {
    std::vector<double> acc[3];
    std::vector<float> mx[3];
    for (int c = 0; c < 3; ++c) {
      acc[c].resize(wi.w);
      mx[c].resize(wi.w);
    }
    std::vector<int> cnt(wi.w);
    #pragma omp for schedule(static)
    for (int py = 0; py < wi.h; ++py) {
      const int j0 = (int)((int64_t)py * ny / wi.h);
      const int j1 = std::max(j0 + 1, (int)((int64_t)(py + 1) * ny / wi.h));
      for (int c = 0; c < 3; ++c) {
        std::fill(acc[c].begin(), acc[c].end(), 0.0);
        std::fill(mx[c].begin(), mx[c].end(), 0.0f);
      }
      std::fill(cnt.begin(), cnt.end(), 0);
      for (int j = j0; j < j1; j += k) {
        for (int i = 0; i < nx; i += k) {
          const int px = std::min(wi.w - 1, (int)((int64_t)i * wi.w / nx));
          for (int c = 0; c < 3; ++c) {
            const float v = sample_at(im, c, i, j);
            acc[c][px] += v;
            mx[c][px] = std::max(mx[c][px], v);
          }
          cnt[px]++;
        }
      }
      for (int px = 0; px < wi.w; ++px) {
        const float m = inv_white / (float)std::max(1, cnt[px]);
        wi.r.at(px, py) = (float)(acc[0][px] * m);
        wi.g.at(px, py) = (float)(acc[1][px] * m);
        wi.b.at(px, py) = (float)(acc[2][px] * m);
        wi.mr.at(px, py) = mx[0][px] * inv_white;
        wi.mg.at(px, py) = mx[1][px] * inv_white;
        wi.mb.at(px, py) = mx[2][px] * inv_white;
      }
    }
  }
}

// Work pixel (u, v) takes each channel bilinearly at its centre on the lattice; its "box maximum" is the largest of
// those four lattice samples. Writes the work planes downsample allocated.
void upsample_lattice(const FilmImage& im, WorkImage& wi) {
  const int nx = im.samples_x(), ny = im.samples_y();
  const float inv_white = 1.0f / im.white;
  Plane* mean[3] = {&wi.r, &wi.g, &wi.b};
  Plane* maxp[3] = {&wi.mr, &wi.mg, &wi.mb};
  #pragma omp parallel for schedule(static)
  for (int py = 0; py < wi.h; ++py) {
    const float lv = (py + 0.5f) * ny / wi.h - 0.5f;
    const int j0 = std::clamp((int)std::floor(lv), 0, ny - 1), j1 = std::min(j0 + 1, ny - 1);
    const float fv = std::clamp(lv - (float)j0, 0.0f, 1.0f);
    for (int px = 0; px < wi.w; ++px) {
      const float lu = (px + 0.5f) * nx / wi.w - 0.5f;
      const int i0 = std::clamp((int)std::floor(lu), 0, nx - 1), i1 = std::min(i0 + 1, nx - 1);
      const float fu = std::clamp(lu - (float)i0, 0.0f, 1.0f);
      for (int c = 0; c < 3; ++c) {
        const float a = sample_at(im, c, i0, j0), b = sample_at(im, c, i1, j0);
        const float d = sample_at(im, c, i0, j1), e = sample_at(im, c, i1, j1);
        mean[c]->at(px, py) = ((a * (1 - fu) + b * fu) * (1 - fv) + (d * (1 - fu) + e * fu) * fv) * inv_white;
        maxp[c]->at(px, py) = std::max(std::max(a, b), std::max(d, e)) * inv_white;
      }
    }
  }
}

// ---- 2. Rotation ----------------------------------------------------------------------------------------------

// Tilt of the film in degrees (FilmRect convention). Edge points of log luminance whose gradient is within 12
// degrees of an axis are projected across their edge direction at each candidate angle; straight strip and frame
// edges collapse into sharp peaks, so the angle maximising the sum of squared projection bins wins (0.2 degree
// steps, then 0.02, then a parabola). |confidence| is how much the best angle stands out from the median.
// Allocates: a work-size log luminance plane, the edge point lists and one projection histogram.
float estimate_rotation(const WorkImage& wi, float max_deg, float* confidence) {
  const int W = wi.w, H = wi.h;
  Plane L;
  L.init(W, H);
  // Luminance here is the plain mean of R, G and B; the gradients are the 3 x 3 Sobel operator (Sobel and Feldman,
  // 1968) scaled by 1/8, so a ramp of one stop per pixel reads 1.
  for (size_t i = 0; i < L.d.size(); ++i)
    L.d[i] = std::log2(std::max((wi.r.d[i] + wi.g.d[i] + wi.b.d[i]) * (1.0f / 3.0f), 1e-5f));
  struct Pt { float x, y, w; };
  std::vector<Pt> ph, pv;  // edges running along x (horizontal) and along y
  std::vector<float> mags;
  const float tan_lim = std::tan(12.0f * kPi / 180.0f);
  const int rs = (W * H > 400000) ? 2 : 1;
  for (int y = 1; y < H - 1; y += rs) {
    for (int x = 1; x < W - 1; x += rs) {
      const float gx = (L.at(x + 1, y - 1) + 2 * L.at(x + 1, y) + L.at(x + 1, y + 1) - L.at(x - 1, y - 1) -
                        2 * L.at(x - 1, y) - L.at(x - 1, y + 1)) * 0.125f;
      const float gy = (L.at(x - 1, y + 1) + 2 * L.at(x, y + 1) + L.at(x + 1, y + 1) - L.at(x - 1, y - 1) -
                        2 * L.at(x, y - 1) - L.at(x + 1, y - 1)) * 0.125f;
      const float m = std::sqrt(gx * gx + gy * gy);
      if (m < 0.08f) continue;
      mags.push_back(m);
      if (std::fabs(gx) <= tan_lim * std::fabs(gy)) ph.push_back({(float)x, (float)y, m});
      else if (std::fabs(gy) <= tan_lim * std::fabs(gx)) pv.push_back({(float)x, (float)y, m});
    }
  }
  if (mags.size() < 50) {
    *confidence = 0.0f;
    return 0.0f;
  }
  const float thr = std::max(0.12f, percentile(mags, 0.6));
  auto keep_strong = [&](std::vector<Pt>& v) {
    std::vector<Pt> o;
    for (const Pt& p : v)
      if (p.w >= thr) o.push_back({p.x, p.y, std::min(p.w, 4 * thr)});
    v.swap(o);
  };
  keep_strong(ph);
  keep_strong(pv);
  const float cx = W * 0.5f, cy = H * 0.5f;
  const int nb = (int)std::ceil(std::sqrt((double)W * W + (double)H * H)) + 4;
  std::vector<float> hist(nb);
  auto score = [&](float deg) {
    const float th = deg * kPi / 180.0f, c = std::cos(th), s = std::sin(th);
    double tot = 0.0;
    for (int pass = 0; pass < 2; ++pass) {
      std::fill(hist.begin(), hist.end(), 0.0f);
      for (const Pt& p : pass ? pv : ph) {
        const float X = p.x - cx, Y = p.y - cy;
        const float t = (pass ? (X * c + Y * s) : (-X * s + Y * c)) + nb * 0.5f;
        const int i = (int)t;
        const float f = t - (float)i;
        if (i < 0 || i + 1 >= nb) continue;
        hist[i] += p.w * (1 - f);
        hist[i + 1] += p.w * f;
      }
      for (float v : hist) tot += (double)v * v;
    }
    return tot;
  };
  float best = 0.0f;
  double bs = -1.0;
  std::vector<float> coarse;
  for (float a = -max_deg; a <= max_deg + 1e-4f; a += 0.2f) {
    const double s = score(a);
    coarse.push_back((float)s);
    if (s > bs) {
      bs = s;
      best = a;
    }
  }
  const float c0 = best;
  for (float a = c0 - 0.24f; a <= c0 + 0.24f + 1e-4f; a += 0.02f) {
    const double s = score(a);
    if (s > bs) {
      bs = s;
      best = a;
    }
  }
  const double s0 = score(best - 0.02f), s1 = score(best + 0.02f);
  const double den = s0 - 2 * bs + s1;
  if (den < 0) best += (float)(0.02 * 0.5 * (s0 - s1) / den);
  // The fine steps and the parabola can reach past the coarse range: the tilt stays within +-max_deg.
  best = std::min(std::max(best, -max_deg), max_deg);
  const double med = percentile(coarse, 0.5);
  *confidence = (float)(med > 0 ? std::min(1.0, (bs / med - 1.0) / 2.0) : 0.0);
  return best;
}

// ---- 3. Canvas: the work image turned upright -----------------------------------------------------------------

struct Canvas {
  int w = 0, h = 0;
  float theta = 0.0f;              // the tilt, degrees
  float ct = 1.0f, st = 0.0f;      // its cos and sin
  float cxw = 0.0f, cyw = 0.0f;    // work image centre
  float cxc = 0.0f, cyc = 0.0f;    // canvas centre
  Plane r, g, b;                   // normalised colour
  std::vector<uint8_t> valid;      // inside the image
  std::vector<uint8_t> clip;       // the work pixel's box held a clipped sample
  // canvas -> work coordinates
  void to_work(float X, float Y, float& x, float& y) const {
    const float dx = X - cxc, dy = Y - cyc;
    x = cxw + ct * dx - st * dy;
    y = cyw + st * dx + ct * dy;
  }
};

// Allocates: three canvas float planes and two canvas byte masks.
void build_canvas(const WorkImage& wi, float theta, const float clip_level[3], Canvas& cv) {
  const float th = theta * kPi / 180.0f, c = std::cos(th), s = std::sin(th);
  cv.theta = theta;
  cv.ct = c;
  cv.st = s;
  cv.w = (int)std::ceil(std::fabs(c) * wi.w + std::fabs(s) * wi.h);
  cv.h = (int)std::ceil(std::fabs(s) * wi.w + std::fabs(c) * wi.h);
  cv.cxw = wi.w * 0.5f;
  cv.cyw = wi.h * 0.5f;
  cv.cxc = cv.w * 0.5f;
  cv.cyc = cv.h * 0.5f;
  cv.r.init(cv.w, cv.h);
  cv.g.init(cv.w, cv.h);
  cv.b.init(cv.w, cv.h);
  cv.valid.assign((size_t)cv.w * cv.h, 0);
  cv.clip.assign((size_t)cv.w * cv.h, 0);
  const bool upright = std::fabs(theta) < 1e-6f;
  #pragma omp parallel for schedule(static)
  for (int Y = 0; Y < cv.h; ++Y) {
    for (int X = 0; X < cv.w; ++X) {
      float x, y;
      if (upright) {
        x = X + 0.5f;
        y = Y + 0.5f;
      } else {
        cv.to_work(X + 0.5f, Y + 0.5f, x, y);
      }
      if (x < 0.5f || y < 0.5f || x > wi.w - 0.5f || y > wi.h - 0.5f) continue;
      const float fx = x - 0.5f, fy = y - 0.5f;
      const int x0 = std::min((int)fx, wi.w - 2), y0 = std::min((int)fy, wi.h - 2);
      const float ax = fx - x0, ay = fy - y0;
      auto bil = [&](const Plane& p) {
        return (p.at(x0, y0) * (1 - ax) + p.at(x0 + 1, y0) * ax) * (1 - ay) +
               (p.at(x0, y0 + 1) * (1 - ax) + p.at(x0 + 1, y0 + 1) * ax) * ay;
      };
      const size_t i = (size_t)Y * cv.w + X;
      cv.r.d[i] = bil(wi.r);
      cv.g.d[i] = bil(wi.g);
      cv.b.d[i] = bil(wi.b);
      cv.valid[i] = 1;
      const int nx = std::clamp((int)std::lround(fx), 0, wi.w - 1), ny = std::clamp((int)std::lround(fy), 0, wi.h - 1);
      cv.clip[i] = (wi.mr.at(nx, ny) >= clip_level[0] || wi.mg.at(nx, ny) >= clip_level[1] ||
                    wi.mb.at(nx, ny) >= clip_level[2]) ? 1 : 0;
    }
  }
}

// ---- 4. Classification ----------------------------------------------------------------------------------------

// 8-connected components of a canvas mask, with per component area, sum of luminance and whether it touches the
// "outside" (the canvas border or a pixel where inside[] is 0).
struct Labels {
  std::vector<int> lab;          // component per pixel, -1 outside the mask
  std::vector<int> area;
  std::vector<double> sum;
  std::vector<uint8_t> touch;
};

// Allocates: a canvas int label plane and a flood-fill stack.
void components(const std::vector<uint8_t>& mask, const std::vector<uint8_t>& inside, const Plane& lum, int W, int H,
                Labels& L) {
  L.lab.assign((size_t)W * H, -1);
  L.area.clear();
  L.sum.clear();
  L.touch.clear();
  std::vector<int> stack;
  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      const size_t i = (size_t)y * W + x;
      if (!mask[i] || L.lab[i] >= 0) continue;
      const int id = (int)L.area.size();
      L.area.push_back(0);
      L.sum.push_back(0.0);
      L.touch.push_back(0);
      L.lab[i] = id;
      stack.push_back((int)i);
      while (!stack.empty()) {
        const int j = stack.back();
        stack.pop_back();
        const int jx = j % W, jy = j / W;
        L.area[id]++;
        L.sum[id] += lum.d[j];
        for (int dy = -1; dy <= 1; ++dy) {
          for (int dx = -1; dx <= 1; ++dx) {
            const int nx = jx + dx, ny = jy + dy;
            if (nx < 0 || ny < 0 || nx >= W || ny >= H) {
              L.touch[id] = 1;
              continue;
            }
            const size_t k = (size_t)ny * W + nx;
            if (!inside[k]) {
              L.touch[id] = 1;
              continue;
            }
            if (mask[k] && L.lab[k] < 0) {
              L.lab[k] = id;
              stack.push_back((int)k);
            }
          }
        }
      }
    }
  }
}

// Square dilation by r pixels (separable distance scans). Allocates: two canvas byte masks.
}  // namespace

void negicc::dilate(std::vector<uint8_t>& m, int W, int H, int r) {
  // Nothing to dilate: no radius, no image, or a mask smaller than the image it is said to cover.
  if (r <= 0 || W <= 0 || H <= 0 || m.size() < (size_t)W * H) return;
  // A radius past the image's larger side reaches every pixel as that side does; the clamp keeps the sentinels below,
  // a pixel just beyond the radius before the first column or row and after the last, inside an int.
  r = std::min(r, std::max(W, H));
  std::vector<uint8_t> t(m.size(), 0), o(m.size(), 0);
  for (int y = 0; y < H; ++y) {
    int last = -r - 1;
    for (int x = 0; x < W; ++x) {
      if (m[(size_t)y * W + x]) last = x;
      if (x - last <= r) t[(size_t)y * W + x] = 1;
    }
    last = W + r;
    for (int x = W - 1; x >= 0; --x) {
      if (m[(size_t)y * W + x]) last = x;
      if (last - x <= r) t[(size_t)y * W + x] = 1;
    }
  }
  for (int x = 0; x < W; ++x) {
    int last = -r - 1;
    for (int y = 0; y < H; ++y) {
      if (t[(size_t)y * W + x]) last = y;
      if (y - last <= r) o[(size_t)y * W + x] = 1;
    }
    last = H + r;
    for (int y = H - 1; y >= 0; --y) {
      if (t[(size_t)y * W + x]) last = y;
      if (last - y <= r) o[(size_t)y * W + x] = 1;
    }
  }
  m.swap(o);
}

namespace {
using negicc::dilate;

// Histogram of log2 values in 0.05 stop bins over [-16, 0.6), lightly smoothed, with mode finding.
struct ModeHist {
  static constexpr float lo = -16.0f, bw = 0.05f;
  static constexpr int nb = 332;
  std::vector<double> h, hs;  // counts, smoothed counts
  double tot = 0.0;
  // Every step-th pixel i with use(i).
  template <class F>
  void build(const std::vector<float>& v, F use, size_t step) {
    h.assign(nb, 0.0);
    tot = 0.0;
    for (size_t i = 0; i < v.size(); i += step) {
      if (!use(i)) continue;
      const int b = (int)((v[i] - lo) / bw);
      if (b < 0 || b >= nb) continue;
      h[b] += 1.0;
      tot += 1.0;
    }
    hs.assign(nb, 0.0);
    for (int b = 0; b < nb; ++b) {
      double a = 0.0, ws = 0.0;
      for (int k = -4; k <= 4; ++k) {
        if (b + k < 0 || b + k >= nb) continue;
        const double w = std::exp(-0.5 * k * k / (1.5 * 1.5));
        a += w * h[b + k];
        ws += w;
      }
      hs[b] = a / ws;
    }
  }
  float center(int b) const { return lo + (b + 0.5f) * bw; }
  double mass(int c) const {
    double a = 0.0;
    for (int k = -4; k <= 4; ++k)
      if (c + k >= 0 && c + k < nb) a += h[c + k];
    return tot > 0 ? a / tot : 0.0;
  }
  std::vector<int> peaks(double min_mass) const {
    std::vector<int> p;
    for (int b = 1; b < nb - 1; ++b)
      if (hs[b] >= hs[b - 1] && hs[b] > hs[b + 1] && mass(b) >= min_mass) p.push_back(b);
    return p;
  }
  // The brightest mode (top), the next substantial mode at least 0.35 stop below it (nxt) and the valley between
  // them (val). True when they are separated: a clear valley, or at least 0.5 stop apart.
  bool find_light_split(int& top, int& nxt, int& val) const {
    if (tot < 100) return false;
    const std::vector<int> p = peaks(0.002);
    if (p.size() < 2) return false;
    top = p.back();
    nxt = -1;
    for (int k = (int)p.size() - 2; k >= 0; --k) {
      if ((top - p[k]) * bw >= 0.35f && mass(p[k]) >= 0.02) {
        nxt = p[k];
        break;
      }
    }
    if (nxt < 0) return false;
    val = nxt;
    for (int b = nxt; b <= top; ++b)
      if (hs[b] < hs[val]) val = b;
    return hs[val] <= 0.35 * std::min(hs[top], hs[nxt]) || (top - nxt) * bw >= 0.5f;
  }
  // The brightest bin holding more than 0.05% of the mass (so a few stray pixels do not count), or -1.
  int top_bin() const {
    for (int b = nb - 1; b >= 0; --b)
      if (h[b] > 0.0005 * tot) return b;
    return -1;
  }
  // The brightest mode with at least min_mass within range stops of top_bin(), or -1.
  int top_mode(double min_mass, float range) const {
    const int hi = top_bin();
    if (hi < 0) return -1;
    const std::vector<int> p = peaks(min_mass);
    for (int k = (int)p.size() - 1; k >= 0; --k)
      if ((hi - p[k]) * bw <= range) return p[k];
    return -1;
  }
};

struct ClassInfo {
  std::vector<uint8_t> cls;      // PixelClass per canvas pixel
  std::vector<float> logl;       // log2 luminance per canvas pixel
  float base[3] = {0.0f, 0.0f, 0.0f};  // film base colour (normalised)
  bool base_valid = false;
  bool light_clipped = false;
};

// classify's working state, which its steps below share: each step reads what earlier steps set and sets its own
// members (named in its comment). The canvas planes are allocated by the steps, as classify allocated them.
struct ClassifyState {
  ClassifyState(const Canvas& c, FilmPolarity p, ClassInfo& i, const float* gb)
      : cv(c), pol(p), ci(i), given_base(gb), W(c.w), H(c.h), N((size_t)c.w * c.h) {}
  const Canvas& cv;
  const FilmPolarity pol;
  ClassInfo& ci;
  const float* given_base;  // FrameDetectionParams::film_base when given, else null
  const int W, H;
  const size_t N;
  // classify_levels
  Plane lum;
  size_t nvalid = 0;
  size_t step = 1;
  float ref = 0.0f;
  float refc[3] = {0.0f, 0.0f, 0.0f};
  float black_frac = 0.0f;
  // classify_clipped_light (light grows in the steps up to classify_unclipped_holes)
  std::vector<uint8_t> black, light, inside;
  size_t nclip = 0;
  size_t nlight = 0;
  // classify_levels_and_flatness
  std::vector<float> mall, grad;
  // classify_film_base
  float base_lum = 0.0f, base_q = 0.0f;
  // classify_slide_dark
  float slide_dark = -100.0f;
  // classify_holder
  std::vector<uint8_t> holder;

  // Keeps the parts of mask that can be bare light: reaching the outside or hole-sized (<= 0.5% of the image), and
  // on average at least lum_min bright.
  void keep_light_parts(std::vector<uint8_t>& m, float lum_min) const {
    Labels L;
    components(m, inside, lum, W, H, L);
    std::vector<uint8_t> keep(L.area.size(), 0);
    for (size_t k = 0; k < L.area.size(); ++k) {
      const double mean = L.sum[k] / std::max(1, L.area[k]);
      keep[k] = (L.touch[k] || L.area[k] <= 0.005 * (double)nvalid) && mean >= lum_min;
    }
    for (size_t i = 0; i < N; ++i) m[i] = (m[i] && keep[L.lab[i]]) ? 1 : 0;
  }
  // DARK by level alone (the holder test adds large flat parts). Negative: very dense, or dense and less orange
  // than the base (flare on a carrier is less orange than film, which keeps its mask; relative to the measured base,
  // so the lamp's colour cancels). Slide: near its densest mode.
  bool dense_dark(size_t i) const {
    const float l = lum.d[i];
    if (pol == FILM_POSITIVE) return std::log2(std::max(l, 1e-7f) / ref) <= slide_dark;
    const float q = std::log2(std::max(cv.r.d[i], 1e-7f) / std::max(cv.b.d[i], 1e-7f));
    return l < 0.006f * base_lum || (l < 0.02f * base_lum && q < base_q - 0.10f) ||
           (l < 0.06f * base_lum && q < base_q - 0.6f);
  }

  // The steps, below in classify's order.
  void classify_levels();
  void classify_clipped_light();
  void classify_levels_and_flatness();
  void classify_bare_light();
  void classify_clipped_film();
  void classify_film_base();
  void classify_unclipped_holes();
  void classify_slide_dark();
  void classify_holder();
  void classify_assign();
  void classify_bright_picture(int cx0, int cx1, int cy0, int cy1);
  void classify_vignetted_base();
  void classify_base_reclass();
};

// The levels: the luminance plane (lum), the valid pixels (nvalid), the percentiles' step, ref, refc and black_frac
// (see classify).
void ClassifyState::classify_levels() {
  lum.init(W, H);
  for (size_t i = 0; i < N; ++i) {
    if (!cv.valid[i]) continue;
    nvalid++;
    lum.d[i] = (cv.r.d[i] + cv.g.d[i] + cv.b.d[i]) * (1.0f / 3.0f);
  }
  // Percentiles from every step-th valid pixel (at most 200k).
  step = std::max<size_t>(1, nvalid / 200000);
  std::vector<float> lv, rv[3];
  for (size_t i = 0, k = 0; i < N; ++i) {
    if (!cv.valid[i]) continue;
    if ((k++ % step) == 0) {
      lv.push_back(lum.d[i]);
      rv[0].push_back(cv.r.d[i]);
      rv[1].push_back(cv.g.d[i]);
      rv[2].push_back(cv.b.d[i]);
    }
  }
  ref = std::max(1e-6f, percentile(lv, 0.999));
  for (int c = 0; c < 3; ++c) refc[c] = std::max(1e-6f, percentile(rv[c], 0.999));
  black_frac = (pol == FILM_POSITIVE) ? 0.0002f : 0.002f;
}

// Black (no light at all) and clipped light: black, light (the clipped parts that can be bare light), inside (what
// is not outside for light), nclip, nlight; sets ci.light_clipped.
void ClassifyState::classify_clipped_light() {
  black.assign(N, 0);
  light.assign(N, 0);
  for (size_t i = 0; i < N; ++i) {
    if (!cv.valid[i]) continue;
    if (lum.d[i] < black_frac * ref) black[i] = 1;
    else if (cv.clip[i]) {
      light[i] = 1;
      nclip++;
    }
  }
  // What counts as outside for light: the image border, or the dark carrier (light seen through a holder's aperture
  // borders the holder), widened by 3 px across the blended edge between light and carrier.
  inside.assign(N, 0);
  {
    std::vector<uint8_t> outside(N, 0);
    for (size_t i = 0; i < N; ++i) outside[i] = (!cv.valid[i] || lum.d[i] < 0.01f * ref) ? 1 : 0;
    dilate(outside, W, H, 3);
    for (size_t i = 0; i < N; ++i) inside[i] = outside[i] ? 0 : 1;
  }
  if (nclip) {
    keep_light_parts(light, 0.65f * ref);
    ci.light_clipped = true;
  }
  for (size_t i = 0; i < N; ++i) nlight += light[i];
}

// m(i) per pixel (mall) and the local flatness (grad); sets ci.logl.
void ClassifyState::classify_levels_and_flatness() {
  // m(i): log2 of the minimum over channels of value / refc.
  mall.assign(N, -100.0f);
  for (size_t i = 0; i < N; ++i) {
    if (!cv.valid[i] || black[i]) continue;
    const float m = std::min({cv.r.d[i] / refc[0], cv.g.d[i] / refc[1], cv.b.d[i] / refc[2]});
    mall[i] = std::log2(std::max(m, 1e-6f));
  }
  // Local flatness: Sobel magnitude of log2 luminance, stops per canvas pixel (the 3 x 3 operator scaled by 1/8).
  // Floor at black_frac * ref when computing gradients so zero-clipped sensor noise in black borders does not create
  // multi-stop log2 spikes against adjacent near-black pixels.
  grad.assign(N, 0.0f);
  ci.logl.assign(N, -20.0f);
  {
    std::vector<float>& ll = ci.logl;
    const float lf = std::log2(std::max(1e-6f, black_frac * ref));
    for (size_t i = 0; i < N; ++i) ll[i] = std::log2(std::max(lum.d[i], 1e-6f));
    auto L = [&](size_t j) { return std::max(ll[j], lf); };
    #pragma omp parallel for schedule(static)
    for (int y = 1; y < H - 1; ++y) {
      for (int x = 1; x < W - 1; ++x) {
        const size_t i = (size_t)y * W + x;
        const float gx = (L(i - W + 1) + 2 * L(i + 1) + L(i + W + 1) - L(i - W - 1) - 2 * L(i - 1) -
                          L(i + W - 1)) * 0.125f;
        const float gy = (L(i + W - 1) + 2 * L(i + W) + L(i + W + 1) - L(i - W - 1) - 2 * L(i - W) -
                          L(i - W + 1)) * 0.125f;
        grad[i] = std::sqrt(gx * gx + gy * gy);
      }
    }
  }
}

// Bare light that did not clip, by polarity: a slide's bright flat parts at the border or hole-sized, a negative's
// brightest separated mode beside flat film base, or the unclipped light around partly clipped light. Adds to light.
void ClassifyState::classify_bare_light() {
  if (pol == FILM_POSITIVE) {
    // Slide film: highlights are nearly as bright as bare light, so space decides: bright parts that reach the
    // image border (only the border: a slide's own rebate is dark and borders every frame) and are flat, or
    // hole-sized and flat inside.
    std::vector<uint8_t> cand(N, 0);
    for (size_t i = 0; i < N; ++i) cand[i] = (cv.valid[i] && !black[i] && !light[i] && mall[i] >= -0.6f) ? 1 : 0;
    Labels L;
    components(cand, cv.valid, lum, W, H, L);
    std::vector<double> gsum(L.area.size(), 0.0), gflat(L.area.size(), 0.0);
    for (size_t i = 0; i < N; ++i) {
      if (L.lab[i] < 0) continue;
      gsum[L.lab[i]] += grad[i];
      if (grad[i] < 0.1f) gflat[L.lab[i]] += 1.0;
    }
    std::vector<uint8_t> keep(L.area.size(), 0);
    for (size_t k = 0; k < L.area.size(); ++k) {
      const double mean = L.sum[k] / std::max(1, L.area[k]);
      const bool small = L.area[k] <= 0.005 * (double)nvalid;
      const bool flat = small ? gflat[k] >= 0.5 * L.area[k] : gsum[k] / L.area[k] < 0.06;
      keep[k] = (L.touch[k] || small) && L.area[k] >= 4 && flat && mean >= 0.5 * ref;
    }
    for (size_t i = 0; i < N; ++i)
      if (L.lab[i] >= 0 && keep[L.lab[i]]) light[i] = 1;
  } else if (nlight < 0.005 * nvalid) {
    // Unclipped bare light: the brightest mode of m, separated from the next mode (the film base). Nothing seen
    // through film is brighter than the bare light, so that mode must lie less than 0.35 stop (the separation of two
    // modes, as in find_light_split) below the brightest bin (top_bin); a mode with that much brighter film above it
    // is the thinnest picture (a dark forest or night sky at base density) on a scan that shows neither light nor
    // base. It must border flat film base rather than picture, and not lie between two film areas (bare light lies
    // outside the film; a gap between two frames lies between them).
    ModeHist mh;
    mh.build(mall, [&](size_t i) { return cv.valid[i] && !black[i] && !light[i]; }, step);
    int top = -1, nxt = -1, val = -1;
    if (mh.find_light_split(top, nxt, val) && (mh.top_bin() - top) * ModeHist::bw < 0.35f) {
      const bool valley = mh.hs[val] <= 0.35 * std::min(mh.hs[top], mh.hs[nxt]);
      const float mnext = mh.center(nxt);
      const float t = valley ? mh.center(val) : 0.5f * (mh.center(top) + mnext);
      std::vector<uint8_t> cand(N, 0);
      for (size_t i = 0; i < N; ++i) cand[i] = (cv.valid[i] && !black[i] && !light[i] && mall[i] >= t) ? 1 : 0;
      // Hole-sized parts only (each at most 0.5% of the canvas, the size rule classify_unclipped_holes uses), such as
      // unclipped perforations: the ring around them is mostly the edges of the hole, the strip and the holder, which
      // count neither way, so only its flat pixels are compared: flat at the next mode's level or flat at another
      // (negicc #404: unclipped holes three stops brighter than the rebate). With any larger part, every ring pixel
      // counts.
      bool holes_only = true;
      {
        Labels Lh;
        components(cand, cv.valid, lum, W, H, Lh);
        for (size_t c = 0; c < Lh.area.size(); ++c)
          if (Lh.area[c] > 0.005 * (double)nvalid) holes_only = false;
      }
      // The ring 3..5 px around the candidate: flat at the next mode's level (film base) or not (picture).
      std::vector<uint8_t> d1 = cand, d2 = cand;
      dilate(d1, W, H, 2);
      dilate(d2, W, H, 5);
      size_t flat = 0, other = 0;
      for (size_t i = 0; i < N; ++i) {
        if (!d2[i] || d1[i] || !cv.valid[i] || black[i]) continue;
        if (std::fabs(mall[i] - mnext) <= 0.2f && grad[i] < 0.06f) flat++;
        else if (mall[i] >= mnext - 3.0f && (!holes_only || grad[i] < 0.06f)) other++;  // picture; not the holder
      }
      // Between film: rays along x and y from every 3rd pixel of the large candidate parts; film found for 6 px in a
      // row on both sides (within a fifth of the canvas) means the part lies between film.
      bool outside_film = true;
      {
        Labels Lc;
        components(cand, inside, lum, W, H, Lc);
        const int R = std::max(4, (int)(0.2f * std::min(W, H)));
        auto ray = [&](int x, int y, int dx, int dy) {
          int run = 0;
          for (int k = 1; k <= R; ++k) {
            const int xx = x + dx * k, yy = y + dy * k;
            if (xx < 0 || yy < 0 || xx >= W || yy >= H) return false;
            const size_t j = (size_t)yy * W + xx;
            if (cand[j]) {
              run = 0;
              continue;
            }
            if (!cv.valid[j] || lum.d[j] < 0.01f * ref) return false;
            const bool film = !black[j] && mall[j] <= mnext + 0.3f;
            if (film) {
              if (++run >= 6) return true;
            } else {
              run = 0;
            }
          }
          return false;
        };
        size_t tot = 0, between = 0;
        for (int y = 0; y < H; y += 3) {
          for (int x = 0; x < W; x += 3) {
            const size_t i = (size_t)y * W + x;
            if (!cand[i] || Lc.area[Lc.lab[i]] <= 0.005 * (double)nvalid) continue;
            tot++;
            if ((ray(x, y, -1, 0) && ray(x, y, 1, 0)) || (ray(x, y, 0, -1) && ray(x, y, 0, 1))) between++;
          }
        }
        outside_film = tot == 0 || between < 0.25 * tot;
      }
      if (outside_film && flat + other > 0 && flat >= (valley ? 0.45 : 0.6) * (double)(flat + other)) {
        keep_light_parts(cand, 0.5f * ref);
        for (size_t i = 0; i < N; ++i) light[i] |= cand[i];
      }
    }
  } else if (ci.light_clipped) {
    // Partly clipped light (a vignetted light table): grow into the unclipped bright light connected to it that
    // reaches the border.
    std::vector<uint8_t> bright(N, 0);
    for (size_t i = 0; i < N; ++i) bright[i] = (cv.valid[i] && !black[i] && mall[i] >= -0.4f) ? 1 : 0;
    Labels L;
    components(bright, cv.valid, lum, W, H, L);
    std::vector<uint8_t> hit(L.area.size(), 0);
    for (size_t i = 0; i < N; ++i)
      if (light[i] && L.lab[i] >= 0) hit[L.lab[i]] = 1;
    for (size_t i = 0; i < N; ++i)
      if (L.lab[i] >= 0 && hit[L.lab[i]] && L.touch[L.lab[i]]) light[i] = 1;
  }
}

// Clipped film is not bare light (the comment inside): removes such parts from light. Called when the light is
// clipped.
void ClassifyState::classify_clipped_film() {
  // Clipped film is not bare light. A scan that clips the film base clips its thinnest picture too, and the two form
  // one clipped part that reaches the border wherever the film runs off the image. Bare light is seen beside the
  // film along straight lines: as a band (light past the film's end or along a holder's edge: at least 6 times as
  // long as its mean thickness, as a base band below) or as an area around the film whose rows or columns are light
  // from carrier to carrier (or the border). So a large clipped part (more than hole-sized, 0.5% of the image) that
  // is not a band and lies mostly (over half its pixels) off such lines (light for >= 90% of the run between the
  // carriers or borders, as a full non-image line in the rectangle search) is film: classed by level below.
  std::vector<uint8_t> on_line(N, 0);
  for (int cols = 0; cols < 2; ++cols) {
    const int n = cols ? W : H, m = cols ? H : W;
    for (int a = 0; a < n; ++a) {
      auto at = [&](int b) { return cols ? (size_t)b * W + a : (size_t)a * W + b; };
      for (int b = 0; b < m;) {
        if (!inside[at(b)]) {
          ++b;
          continue;
        }
        int e = b, nl = 0;
        for (; e < m && inside[at(e)]; ++e) nl += light[at(e)];
        if (nl >= 0.9 * (e - b))
          for (int k = b; k < e; ++k) on_line[at(k)] = 1;
        b = e;
      }
    }
  }
  Labels L;
  components(light, inside, lum, W, H, L);
  const size_t nk = L.area.size();
  std::vector<int> on(nk, 0), bx0(nk, W), bx1(nk, -1), by0(nk, H), by1(nk, -1);
  for (size_t i = 0; i < N; ++i) {
    const int k = L.lab[i];
    if (k < 0) continue;
    const int x = (int)(i % W), y = (int)(i / W);
    on[k] += on_line[i];
    bx0[k] = std::min(bx0[k], x);
    bx1[k] = std::max(bx1[k], x);
    by0[k] = std::min(by0[k], y);
    by1[k] = std::max(by1[k], y);
  }
  std::vector<uint8_t> film_part(nk, 0);
  for (size_t k = 0; k < nk; ++k) {
    const int span = std::max(bx1[k] - bx0[k] + 1, by1[k] - by0[k] + 1);
    const bool band = span >= 6.0 * L.area[k] / span;
    film_part[k] = L.area[k] > 0.005 * (double)nvalid && !band && 2 * on[k] < L.area[k];
  }
  for (size_t i = 0; i < N; ++i)
    if (L.lab[i] >= 0 && film_part[L.lab[i]]) light[i] = 0;
}

// Film base: ci.base, ci.base_valid, and base_lum and base_q (the comment inside).
void ClassifyState::classify_film_base() {
  // A film base given (FrameDetectionParams::film_base, from a capture of unexposed film) replaces the estimate below.
  if (given_base) {
    for (int c = 0; c < 3; ++c) ci.base[c] = given_base[c];
    ci.base_valid = true;
    base_lum = (ci.base[0] + ci.base[1] + ci.base[2]) / 3.0f;
    base_q = std::log2(ci.base[0] / ci.base[2]);
    return;
  }
  // Film base. A first estimate from the film's percentiles (the thinnest film for a negative, the densest for a
  // slide). For a negative then the brightest mode of m (modes holding >= 0.4% of the film) whose pixels (within 0.15
  // stop) form large connected regions, rebate bands and gaps (parts of >= 0.15% of the valid canvas, >= 0.3% in all),
  // not only small blobs (unclipped holes, blended edges). The walk goes down from the brightest mode and stops 2.5
  // stops below the brightest bin (denser film is picture), or, with no bare light seen, once more than 2.5% of the
  // film is brighter than the mode (the base is the thinnest film; a mode with that much above it is picture). Failing
  // that, the brightest mode within 0.35 stop of the brightest bin with no bare light seen (without light the brightest
  // film must be the base), within 2.5 stops with it. The base colour is the median within 0.12 stop of the mode,
  // narrower than the region test, to keep the mode's skirts out.
  {
    std::vector<float> fr[3];
    for (size_t i = 0, k = 0; i < N; ++i) {
      if (!cv.valid[i] || black[i] || light[i]) continue;
      if ((k++ % step) == 0) {
        fr[0].push_back(cv.r.d[i]);
        fr[1].push_back(cv.g.d[i]);
        fr[2].push_back(cv.b.d[i]);
      }
    }
    if (fr[0].size() < 16) {
      for (int c = 0; c < 3; ++c) fr[c].clear();
      for (size_t i = 0; i < N; ++i) {
        if (!cv.valid[i] || black[i]) continue;
        fr[0].push_back(cv.r.d[i]);
        fr[1].push_back(cv.g.d[i]);
        fr[2].push_back(cv.b.d[i]);
      }
    }
    for (int c = 0; c < 3; ++c)
      ci.base[c] = std::max(1e-6f, percentile(fr[c], pol == FILM_POSITIVE ? 0.005 : 0.995));
    ci.base_valid = !fr[0].empty();
  }
  if (pol == FILM_NEGATIVE) {
    ModeHist mh;
    mh.build(mall, [&](size_t i) { return cv.valid[i] && !black[i] && !light[i]; }, step);
    int pk = -1;
    const std::vector<int> pks = mh.peaks(0.004);
    const int hi = mh.top_bin();
    std::vector<uint8_t> mm(N, 0);
    double above_mass = 0.0;
    int prev_b = ModeHist::nb;
    for (int k = (int)pks.size() - 1; k >= 0 && hi >= 0; --k) {
      for (int b = prev_b - 1; b > pks[k] + 3; --b) above_mass += mh.h[b];
      prev_b = std::min(prev_b, pks[k] + 4);
      if ((hi - pks[k]) * ModeHist::bw > 2.5f || (nlight == 0 && above_mass > 0.025 * mh.tot)) break;
      const float mc = mh.center(pks[k]);
      for (size_t i = 0; i < N; ++i)
        mm[i] = (cv.valid[i] && !black[i] && !light[i] && std::fabs(mall[i] - mc) <= 0.15f) ? 1 : 0;
      Labels L;
      components(mm, cv.valid, lum, W, H, L);
      double big = 0.0;
      for (size_t c = 0; c < L.area.size(); ++c)
        if (L.area[c] >= 0.0015 * (double)nvalid) big += L.area[c];
      if (big >= 0.003 * (double)nvalid) {
        pk = pks[k];
        break;
      }
    }
    if (pk < 0) pk = mh.top_mode(0.004, nlight == 0 ? 0.35f : 2.5f);
    if (pk >= 0) {
      const float mc = mh.center(pk);
      std::vector<float> cr[3];
      for (size_t i = 0, k = 0; i < N; ++i) {
        if (!cv.valid[i] || black[i] || light[i] || std::fabs(mall[i] - mc) > 0.12f) continue;
        if ((k++ % step) == 0) {
          cr[0].push_back(cv.r.d[i]);
          cr[1].push_back(cv.g.d[i]);
          cr[2].push_back(cv.b.d[i]);
        }
      }
      if (cr[0].size() >= 16)
        for (int c = 0; c < 3; ++c) ci.base[c] = std::max(1e-6f, percentile(cr[c], 0.5));
    }
  }
  base_lum = (ci.base[0] + ci.base[1] + ci.base[2]) / 3.0f;
  base_q = std::log2(ci.base[0] / ci.base[2]);  // how orange the base is (log2 R / B)
}

// Unclipped sprocket holes and light patches: small parts brighter than the base by 0.35 stop in every channel
// (no part of a negative is thinner than its own base). Adds to light; called on a negative with a base.
void ClassifyState::classify_unclipped_holes() {
  std::vector<uint8_t> br(N, 0);
  const float k = std::exp2(0.35f);
  for (size_t i = 0; i < N; ++i)
    br[i] = (cv.valid[i] && !black[i] && !light[i] && cv.r.d[i] > k * ci.base[0] && cv.g.d[i] > k * ci.base[1] &&
             cv.b.d[i] > k * ci.base[2]) ? 1 : 0;
  Labels L;
  components(br, cv.valid, lum, W, H, L);
  std::vector<uint8_t> add(N, 0);
  bool any = false;
  for (size_t i = 0; i < N; ++i) {
    if (L.lab[i] < 0) continue;
    const int a = L.area[L.lab[i]];
    if (a >= 4 && (a <= 0.005 * (double)nvalid || L.touch[L.lab[i]])) {
      add[i] = 1;
      any = true;
    }
  }
  if (any) {
    dilate(add, W, H, 1);
    for (size_t i = 0; i < N; ++i)
      if (add[i] && !black[i] && cv.valid[i]) light[i] = 1;
  }
}

// Slide: its unexposed film is the densest mode; within 0.7 stop of it is DARK (slide_dark). Called on a slide.
void ClassifyState::classify_slide_dark() {
  std::vector<float> rel(N, -100.0f);
  for (size_t i = 0; i < N; ++i)
    if (cv.valid[i]) rel[i] = std::log2(std::max(lum.d[i], 1e-7f) / ref);
  ModeHist mh;
  mh.build(rel, [&](size_t i) { return cv.valid[i] && !light[i]; }, step);
  const std::vector<int> pk = mh.peaks(0.02);
  slide_dark = pk.empty() ? std::log2(0.006f) : mh.center(pk.front()) + 0.7f;
}

// Holder / carrier (the comment inside): holder.
void ClassifyState::classify_holder() {
  // Holder / carrier: large (>= 1% of the image), flat parts that reach the border, darker than 2% of the base
  // (negative) or 1% of the light (slide); flare can keep them above black.
  // A holder lit by stray light can be far brighter than that (ce34e25826: a grey holder at 10% of the base, taken for
  // picture, so the frame ran over the whole scan). But its light has not passed through the film, so it has the
  // lamp's colour, less orange than any film by the film's mask: on a negative a part under a quarter of the base in
  // every channel (dense in all three layers, as no single saturated colour is) and less orange than the base by a
  // stop is a holder candidate too. A part mostly of such pixels is holder when it is flat per pixel and lies along a
  // whole side of the image, as a holder's mask does: dense picture lit by a warm lamp can have that colour too. A
  // film without a mask (black and white) gives no such part.
  holder.assign(N, 0);
  {
    const float lim = pol == FILM_NEGATIVE ? 0.02f * base_lum : 0.01f * ref;
    auto lamp_coloured = [&](size_t i) {
      const float r = cv.r.d[i], g = cv.g.d[i], b = cv.b.d[i];
      return pol == FILM_NEGATIVE && ci.base_valid && r < 0.25f * ci.base[0] && g < 0.25f * ci.base[1] &&
             b < 0.25f * ci.base[2] && std::log2(std::max(r, 1e-7f) / std::max(b, 1e-7f)) < base_q - 1.0f;
    };
    std::vector<uint8_t> dc(N, 0);
    for (size_t i = 0; i < N; ++i)
      dc[i] = (cv.valid[i] && !light[i] && (lum.d[i] < lim || lamp_coloured(i))) ? 1 : 0;
    Labels L;
    components(dc, cv.valid, lum, W, H, L);
    // Flat per pixel: the mean Sobel magnitude over the part's pixels where it is measured (not the canvas border).
    const size_t nk = L.area.size();
    std::vector<double> gsum(nk, 0.0);
    std::vector<int> gcnt(nk, 0), nlevel(nk, 0);  // nlevel: the part's pixels that are dark by level (under lim)
    for (size_t i = 0; i < N; ++i)
      if (L.lab[i] >= 0 && lum.d[i] < lim) nlevel[L.lab[i]]++;
    for (int y = 1; y < H - 1; ++y) {
      for (int x = 1; x < W - 1; ++x) {
        const size_t i = (size_t)y * W + x;
        if (L.lab[i] < 0) continue;
        gsum[L.lab[i]] += grad[i];
        gcnt[L.lab[i]]++;
      }
    }
    // cand: large parts that reach the border but are not flat per pixel, or are dark mostly by colour (above). A
    // holder sits at 1% of the base or below, where sensor noise alone gives a per-pixel log-luminance gradient near
    // the limit (0.08 to 0.10 stop on a holder-framed 6x6 scan whose masks were then taken for picture), so those are
    // tested again below.
    std::vector<uint8_t> keep(nk, 0), cand(nk, 0), flat_px(nk, 0), by_colour(nk, 0);
    bool any_cand = false;
    for (size_t k = 0; k < nk; ++k) {
      if (!L.touch[k] || L.area[k] < 0.01 * (double)nvalid) continue;
      flat_px[k] = gcnt[k] > 0 && gsum[k] / gcnt[k] < 0.08;
      by_colour[k] = 2 * nlevel[k] < L.area[k];
      if (flat_px[k] && !by_colour[k]) {
        keep[k] = 1;
      } else {
        cand[k] = 1;
        any_cand = true;
      }
    }
    if (any_cand) {
      // Flat once averaged: the log of the luminance averaged over the part's own pixels within 5 x 5, its Sobel
      // magnitude taken where the 3 x 3 neighbourhood lies in the part, so neither the brighter picture beside it nor
      // the canvas border enters. Averaging leaves the noise a fifth of the per-pixel gradient and keeps the structure
      // of a dense picture region, which spans many pixels. Allocates: one canvas float plane, and per such part two
      // counts per canvas row and column on each side.
      const float lf = std::log2(std::max(1e-6f, black_frac * ref));
      std::vector<float> lb(N, 0.0f);
      #pragma omp parallel for schedule(static)
      for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
          const size_t i = (size_t)y * W + x;
          const int k = L.lab[i];
          if (k < 0 || !cand[k]) continue;
          double sum = 0.0;
          int cnt = 0;
          for (int yy = std::max(0, y - 2); yy < std::min(H, y + 3); ++yy) {
            for (int xx = std::max(0, x - 2); xx < std::min(W, x + 3); ++xx) {
              const size_t j = (size_t)yy * W + xx;
              if (L.lab[j] != k) continue;
              sum += lum.d[j];
              cnt++;
            }
          }
          lb[i] = std::max(lf, (float)std::log2(std::max(1e-6, sum / cnt)));
        }
      }
      // Straight-edged: a holder's opening is straight and its mask solid, so the part is as deep from the image's edge
      // all along each side it reaches. Per side it reaches, over the half of the canvas nearest that side, each row
      // (left, right) or column (top, bottom) counts the part's pixels and its depth (from the line's first valid pixel
      // to the part's farthest pixel); the part must fill the box of its length along the side by its median depth.
      // A slide's deep shadows that reach the border are as dark and as smooth but ragged, and a part with holes fills
      // only what it covers, so both stay picture. Depths start at the image's edge on the canvas, so a mask along the
      // slanted image edge of a tilted canvas still measures straight, and the median ignores the lines where an
      // L-shaped mask turns the corner (the other arm); a bounding-box fill would fail both.
      std::vector<int> xv0(H, W), xv1(H, -1), yv0(W, H), yv1(W, -1);  // first and last valid pixel per row, column
      for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
          if (!cv.valid[(size_t)y * W + x]) continue;
          xv0[y] = std::min(xv0[y], x);
          xv1[y] = std::max(xv1[y], x);
          yv0[x] = std::min(yv0[x], y);
          yv1[x] = std::max(yv1[x], y);
        }
      }
      std::vector<int> cidx(nk, -1);
      int ncand = 0;
      for (size_t k = 0; k < nk; ++k)
        if (cand[k]) cidx[k] = ncand++;
      // Per candidate: left and right per row, top and bottom per column, the count and the depth.
      std::vector<int> lines((size_t)ncand * 2 * (W + H), 0), depths(lines.size(), 0);
      std::vector<uint8_t> reaches((size_t)ncand * 4, 0);  // the part holds a line's first valid pixel on that side
      auto line_at = [&](int c, int side) {
        return (size_t)c * 2 * (W + H) + (side < 2 ? (size_t)side * H : 2 * (size_t)H + (size_t)(side - 2) * W);
      };
      std::vector<double> gsm(nk, 0.0);
      std::vector<int> gsm_cnt(nk, 0), ndark(nk, 0);
      for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
          const size_t i = (size_t)y * W + x;
          const int k = L.lab[i];
          if (k < 0 || !cand[k]) continue;
          if (dense_dark(i)) ndark[k]++;
          const int sx = 2 * x < W ? 0 : 1, sy = 2 * y < H ? 2 : 3;
          const size_t jx = line_at(cidx[k], sx) + y, jy = line_at(cidx[k], sy) + x;
          lines[jx]++;
          lines[jy]++;
          depths[jx] = std::max(depths[jx], sx == 0 ? x - xv0[y] + 1 : xv1[y] - x + 1);
          depths[jy] = std::max(depths[jy], sy == 2 ? y - yv0[x] + 1 : yv1[x] - y + 1);
          if (x == (sx == 0 ? xv0[y] : xv1[y])) reaches[(size_t)cidx[k] * 4 + sx] = 1;
          if (y == (sy == 2 ? yv0[x] : yv1[x])) reaches[(size_t)cidx[k] * 4 + sy] = 1;
          if (x < 1 || y < 1 || x >= W - 1 || y >= H - 1) continue;
          bool interior = true;
          for (int dy = -1; dy <= 1 && interior; ++dy)
            for (int dx = -1; dx <= 1; ++dx)
              if (L.lab[i + (ptrdiff_t)dy * W + dx] != k) {
                interior = false;
                break;
              }
          if (!interior) continue;
          const float gx = (lb[i - W + 1] + 2 * lb[i + 1] + lb[i + W + 1] - lb[i - W - 1] - 2 * lb[i - 1] -
                            lb[i + W - 1]) * 0.125f;
          const float gy = (lb[i + W - 1] + 2 * lb[i + W] + lb[i + W + 1] - lb[i - W - 1] - 2 * lb[i - W] -
                            lb[i - W + 1]) * 0.125f;
          gsm[k] += std::sqrt(gx * gx + gy * gy);
          gsm_cnt[k]++;
        }
      }
      // A part also passes when flat once averaged and straight-edged, and either DARK by level for most of its
      // pixels or lying along the whole of one side of the image (>= 90% of its length), as a holder's mask does
      // beside a frame that fills the sensor's other dimension. A flat, straight-edged band of dense picture at the
      // border that is neither that dark nor that long stays picture. (Dark by level is not required on the whole-side
      // path: such a mask can be lighter than the DARK level and classed picture by level.)
      const float ww = 2.0f * cv.cxw, wh = 2.0f * cv.cyw;
      for (size_t k = 0; k < nk; ++k) {
        if (!cand[k]) continue;
        double in = 0.0, box = 0.0;
        bool whole_side = false;
        for (int s = 0; s < 4; ++s) {
          if (!reaches[(size_t)cidx[k] * 4 + s]) continue;
          const int* c = &lines[line_at(cidx[k], s)];
          const int* e = &depths[line_at(cidx[k], s)];
          const int n = s < 2 ? H : W;
          std::vector<float> es;
          int a0 = n, a1 = -1;
          for (int a = 0; a < n; ++a) {
            if (!c[a]) continue;
            es.push_back((float)e[a]);
            a0 = std::min(a0, a);
            a1 = a;
          }
          if (es.empty()) continue;
          const float m = percentile(es, 0.5);
          for (int a = a0; a <= a1; ++a) in += std::min((float)c[a], m);
          box += (double)(a1 - a0 + 1) * m;
          // The image's side spans its work-image length, turned by the tilt, along the canvas.
          if (a1 - a0 + 1 >= 0.9f * std::fabs(cv.ct) * (s < 2 ? wh : ww)) whole_side = true;
        }
        const double fill = box > 0.0 ? in / box : 0.0;
        // A part dark by colour is not held to the fill: a holder with two openings, one of them cut by the image's
        // edge, is not as deep all along that side (ce34e25826 fills 0.81).
        keep[k] = by_colour[k] ? flat_px[k] && whole_side
                               : gsm_cnt[k] > 0 && gsm[k] / gsm_cnt[k] < 0.08 && fill >= 0.9 &&
                                     (ndark[k] >= 0.5 * L.area[k] || whole_side);
      }
    }
    for (size_t i = 0; i < N; ++i) holder[i] = (L.lab[i] >= 0 && keep[L.lab[i]]) ? 1 : 0;
  }
}

// The classes: LIGHT, then DARK (black, holder or dark by level), then on a negative BASE (within kBaseMargin of the
// base in every channel) or IMAGE; ci.cls.
void ClassifyState::classify_assign() {
  ci.cls.assign(N, CL_INVALID);
  for (size_t i = 0; i < N; ++i) {
    if (!cv.valid[i]) continue;
    if (light[i]) {
      ci.cls[i] = CL_LIGHT;
      continue;
    }
    if (black[i] || holder[i] || dense_dark(i)) {
      ci.cls[i] = CL_DARK;
      continue;
    }
    if (pol == FILM_NEGATIVE) {
      const float k = std::exp2(-kBaseMargin);
      const bool thin = cv.r.d[i] >= ci.base[0] * k && cv.g.d[i] >= ci.base[1] * k && cv.b.d[i] >= ci.base[2] * k;
      ci.cls[i] = thin ? CL_BASE : CL_IMAGE;
    } else {
      ci.cls[i] = CL_IMAGE;
    }
  }
}

// Holder-framed negatives with no visible rebate (see classify_base_reclass): the base parts that reach the central
// box (cx0..cx1 x cy0..cy1) or are not lines become IMAGE.
void ClassifyState::classify_bright_picture(int cx0, int cx1, int cy0, int cy1) {
  std::vector<uint8_t> bm(N, 0);
  for (size_t i = 0; i < N; ++i) bm[i] = ci.cls[i] == CL_BASE ? 1 : 0;
  Labels L;
  components(bm, cv.valid, lum, W, H, L);
  const size_t nk = L.area.size();
  std::vector<uint8_t> central(nk, 0);
  std::vector<int> bx0(nk, W), bx1(nk, -1), by0(nk, H), by1(nk, -1);
  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      const int k = L.lab[(size_t)y * W + x];
      if (k < 0) continue;
      if (y >= cy0 && y < cy1 && x >= cx0 && x < cx1) central[k] = 1;
      bx0[k] = std::min(bx0[k], x);
      bx1[k] = std::max(bx1[k], x);
      by0[k] = std::min(by0[k], y);
      by1[k] = std::max(by1[k], y);
    }
  }
  for (size_t i = 0; i < N; ++i) {
    const int k = L.lab[i];
    if (k < 0) continue;
    // A band: long and thin, as a rebate beside the frame or a gap between frames is. Its mean thickness (area
    // over its length) is at least about a millimetre (1% of the canvas's short side, the width of a 35mm gap on
    // a frame filling the image), so a printed or drawn line a pixel or two thick is picture, and its length is at
    // least 6 times that thickness, so a bright picture region that merely reaches half the canvas (a white patch
    // of a test chart, 4 times as long as thick) is picture too; taking such patches for base cuts the crop short.
    const int span = std::max(bx1[k] - bx0[k] + 1, by1[k] - by0[k] + 1);
    const double thick = (double)L.area[k] / span;
    const bool band = thick >= std::max(2.0, 0.01 * std::min(W, H)) && span >= 6.0 * thick;
    const bool line = (2 * (bx1[k] - bx0[k] + 1) >= W || 2 * (by1[k] - by0[k] + 1) >= H) && band;
    if (central[k] || !line) ci.cls[i] = CL_IMAGE;
  }
}

// Vignetted light sources (the comment inside): lines of IMAGE near the base become BASE.
void ClassifyState::classify_vignetted_base() {
  // Vignetted light sources: an inter-frame gap or border rebate line whose ends reach ci.base (>= 15% CL_BASE)
  // can dip up to 0.60 stop below ci.base across its middle while keeping film-base chromaticity (mean spread
  // <= 0.35 stop, or <= 0.08 stop on unclipped interiors so low-density picture highlights are not promoted).
  const float k2 = std::exp2(-0.60f);
  auto near_base = [&](size_t i) {
    return cv.r.d[i] >= ci.base[0] * k2 && cv.g.d[i] >= ci.base[1] * k2 && cv.b.d[i] >= ci.base[2] * k2;
  };
  auto chroma_spread = [&](size_t i) {
    const float dr = std::log2(std::max(cv.r.d[i], 1e-7f) / ci.base[0]);
    const float dg = std::log2(std::max(cv.g.d[i], 1e-7f) / ci.base[1]);
    const float db = std::log2(std::max(cv.b.d[i], 1e-7f) / ci.base[2]);
    return std::max({dr, dg, db}) - std::min({dr, dg, db});
  };
  std::vector<uint8_t> promote(N, 0);
  auto promote_lines = [&](bool rows) {
    const int n = rows ? H : W, m = rows ? W : H;
    std::vector<uint8_t> cand(n, 0);
    std::vector<double> sp(n, 1.0);
    for (int a = 0; a < n; ++a) {
      int nf = 0, nb0 = 0, nb2 = 0;
      double sp_sum = 0.0;
      for (int b = 0; b < m; ++b) {
        const size_t i = rows ? (size_t)a * W + b : (size_t)b * W + a;
        if (ci.cls[i] == CL_BASE || ci.cls[i] == CL_IMAGE) {
          nf++;
          if (ci.cls[i] == CL_BASE) nb0++;
          if (near_base(i)) {
            nb2++;
            sp_sum += chroma_spread(i);
          }
        }
      }
      if (nf >= 16 && nb0 >= 0.15 * nf && nb2 >= 0.85 * nf && sp_sum <= 0.35 * nb2) {
        cand[a] = 1;
        sp[a] = sp_sum / nb2;
      }
    }
    for (int a = 0; a < n;) {
      if (!cand[a]) { ++a; continue; }
      int a1 = a;
      double sp_run = 0.0;
      while (a1 < n && cand[a1]) { sp_run += sp[a1]; ++a1; }
      if (ci.light_clipped || a <= 4 || a1 >= n - 4 || sp_run <= 0.08 * (a1 - a)) {
        for (int aa = a; aa < a1; ++aa)
          for (int b = 0; b < m; ++b) {
            const size_t i = rows ? (size_t)aa * W + b : (size_t)b * W + aa;
            if (ci.cls[i] == CL_IMAGE && near_base(i)) promote[i] = 1;
          }
      }
      a = a1;
    }
  };
  promote_lines(true);
  promote_lines(false);
  for (size_t i = 0; i < N; ++i)
    if (promote[i]) ci.cls[i] = CL_BASE;
}

// On a negative with a base, after the classes: a bright picture region taken for base (classify_bright_picture), or
// else, with light or dark seen, film base dimmed by vignetting (classify_vignetted_base).
void ClassifyState::classify_base_reclass() {
  // Holder-framed negatives with no visible rebate: the brightest mode of the film is a bright picture region
  // (covering > 30% of the film and > 30% of its central box). Reclassify those interior pixels as picture: the
  // base parts that reach the central box or are not lines. A part outside it that spans half the canvas along x or
  // y (a rebate band beside the frame, a gap between frames) stays base, so a strip with a large base fraction keeps
  // the gaps and rebate that bound its frames.
  size_t nb = 0, ni = 0, ndark = 0, nb_c = 0, n_c = 0;
  const int cx0 = W / 4, cx1 = W - W / 4, cy0 = H / 4, cy1 = H - H / 4;
  for (int y = 0; y < H; ++y) {
    const bool in_y = (y >= cy0 && y < cy1);
    for (int x = 0; x < W; ++x) {
      const uint8_t c = ci.cls[(size_t)y * W + x];
      if (c == CL_BASE) nb++;
      else if (c == CL_IMAGE) ni++;
      else if (c == CL_DARK) ndark++;
      if (in_y && x >= cx0 && x < cx1 && (c == CL_BASE || c == CL_IMAGE)) {
        n_c++;
        if (c == CL_BASE) nb_c++;
      }
    }
  }
  if (nb + ni > 0 && nb > 0.30 * (nb + ni) && n_c > 0 && nb_c > 0.30 * n_c) {
    classify_bright_picture(cx0, cx1, cy0, cy1);
  } else if (nlight > 0 || ndark > 0) {
    classify_vignetted_base();
  }
}

// Classifies every canvas pixel (see the file comment, step 4). Levels: ref is the 99.9th percentile luminance and
// refc the per channel 99.9th percentiles (bare light when some is visible, else the thinnest film); m(i), the
// minimum over channels of value / refc, is how close a pixel is to that reference in every channel (log2).
// Allocates (transiently, canvas sized): ~6 float planes and ~17 byte masks, and component label planes, of which at
// most 6 float or label planes and ~6 byte masks are live at once; the holder test adds one float plane only when a
// large dark part at the border fails its per-pixel flatness test.
// The steps are below in this order; each says what it sets in the shared state (ClassifyState).
void classify(const Canvas& cv, FilmPolarity pol, const float* given_base, ClassInfo& ci) {
  ClassifyState s(cv, pol, ci, given_base);
  s.classify_levels();
  s.classify_clipped_light();
  s.classify_levels_and_flatness();
  s.classify_bare_light();
  if (ci.light_clipped) s.classify_clipped_film();
  // The blended edge of light counts as light.
  dilate(s.light, s.W, s.H, 2);
  for (size_t i = 0; i < s.N; ++i)
    if (s.black[i] || !cv.valid[i]) s.light[i] = 0;
  s.classify_film_base();
  if (pol == FILM_NEGATIVE && ci.base_valid) s.classify_unclipped_holes();
  if (pol == FILM_POSITIVE) s.classify_slide_dark();
  s.classify_holder();
  s.classify_assign();
  if (pol == FILM_NEGATIVE && ci.base_valid) s.classify_base_reclass();
}

// ---- 5a. Rectangle search -------------------------------------------------------------------------------------

// Keeps m[i] where at least frac of the horizontal or the vertical window (window_frac of the short side, edges
// replicated) around i is set: rebate bands, gaps and carrier edges are lines, thin blobs in a picture are not.
// Allocates: two search-size float planes and a prefix sum line.
void line_gate(const std::vector<float>& m, int W, int H, float window_frac, float frac, std::vector<float>& out) {
  const int n = std::max(3, (int)std::lround(window_frac * std::min(W, H)) | 1);
  const int r = n / 2;
  std::vector<float> ax((size_t)W * H), ay((size_t)W * H);
  std::vector<double> cs(std::max(W, H) + 1);
  for (int y = 0; y < H; ++y) {
    cs[0] = 0.0;
    for (int x = 0; x < W; ++x) cs[x + 1] = cs[x] + m[(size_t)y * W + x];
    for (int x = 0; x < W; ++x) {
      const int a = x - r, b = x + r + 1;
      double s = cs[std::clamp(b, 0, W)] - cs[std::clamp(a, 0, W)];
      if (a < 0) s += (double)(-a) * m[(size_t)y * W];
      if (b > W) s += (double)(b - W) * m[(size_t)y * W + W - 1];
      ax[(size_t)y * W + x] = (float)(s / n);
    }
  }
  for (int x = 0; x < W; ++x) {
    cs[0] = 0.0;
    for (int y = 0; y < H; ++y) cs[y + 1] = cs[y] + m[(size_t)y * W + x];
    for (int y = 0; y < H; ++y) {
      const int a = y - r, b = y + r + 1;
      double s = cs[std::clamp(b, 0, H)] - cs[std::clamp(a, 0, H)];
      if (a < 0) s += (double)(-a) * m[x];
      if (b > H) s += (double)(b - H) * m[(size_t)(H - 1) * W + x];
      ay[(size_t)y * W + x] = (float)(s / n);
    }
  }
  out.resize((size_t)W * H);
  for (size_t i = 0; i < out.size(); ++i) out[i] = (ax[i] >= frac || ay[i] >= frac) ? m[i] : 0.0f;
}

// Prefix sums of the gated non-image map: I the integral image ((sw + 1) x (sh + 1)), down the running sum down
// each column ((sh + 1) x sw), across along each row (sh x (sw + 1)). Allocates those three double planes.
struct SearchMap {
  int w = 0, h = 0;
  std::vector<double> I, down, across;
};

void build_search(const std::vector<float>& m, int W, int H, SearchMap& S) {
  S.w = W;
  S.h = H;
  S.I.assign((size_t)(W + 1) * (H + 1), 0.0);
  S.down.assign((size_t)(H + 1) * W, 0.0);
  S.across.assign((size_t)H * (W + 1), 0.0);
  for (int y = 0; y < H; ++y) {
    double row = 0.0;
    for (int x = 0; x < W; ++x) {
      const float v = m[(size_t)y * W + x];
      row += v;
      S.I[(size_t)(y + 1) * (W + 1) + x + 1] = S.I[(size_t)y * (W + 1) + x + 1] + row;
      S.down[(size_t)(y + 1) * W + x] = S.down[(size_t)y * W + x] + v;
      S.across[(size_t)y * (W + 1) + x + 1] = S.across[(size_t)y * (W + 1) + x] + v;
    }
  }
}

struct SearchRes {
  double score = -1e300;
  int x = 0, y = 0, w = 0, h = 0;
  // Ties keep the smallest (h, y, x), the order a single thread visits them in.
  bool better(const SearchRes& o) const {
    if (score != o.score) return score > o.score;
    if (h != o.h) return h < o.h;
    if (y != o.y) return y < o.y;
    return x < o.x;
  }
};

// Best rectangle of the given aspect (w / h) over heights h_lo..h_hi in steps of h_step: maximises
//   area - 2 * non_image - 0.002 * area * (distance of its centre from the map centre, normalised)
// so an edge row or column is taken while less than half of it is non-image, the centre term breaks ties toward the
// middle of the image (where the frame to crop usually is), and no rectangle may hold a full non-image line (>= 90% of
// its side) more than 2 px inside its edges (the gap between two frames, a rebate band).
// Heights run in parallel. Allocates per thread: two int prefix planes of the search size.
SearchRes search_heights(const SearchMap& S, float aspect, int h_lo, int h_hi, int h_step) {
  const int W = S.w, H = S.h;
  const double nonimage_weight = 2.0, centre_bias = 0.002, cross_frac = 0.9;
  const int cm = 2;
  SearchRes best;
  const int n_heights = h_hi >= h_lo ? (h_hi - h_lo) / h_step + 1 : 0;
  #pragma omp parallel
  {
    SearchRes local;
    std::vector<int> colc, rowc;
    #pragma omp for schedule(dynamic)
    for (int hi = 0; hi < n_heights; ++hi) {
      const int h = h_lo + hi * h_step;
      const int w = (int)std::lround(h * aspect);
      if (h < 3 || w < 3 || w > W || h > H) continue;
      const int ny = H + 1 - h, nx = W + 1 - w;
      // colc[y][x + 1]: full non-image columns among columns < x + 1, over rows [y, y + h)
      colc.assign((size_t)ny * (W + 1), 0);
      for (int y = 0; y < ny; ++y) {
        int* c = &colc[(size_t)y * (W + 1)];
        for (int x = 0; x < W; ++x) {
          const double v = S.down[(size_t)(y + h) * W + x] - S.down[(size_t)y * W + x];
          c[x + 1] = c[x] + (v >= cross_frac * h ? 1 : 0);
        }
      }
      // rowc[y + 1][x]: full non-image rows among rows < y + 1, over columns [x, x + w)
      rowc.assign((size_t)(H + 1) * nx, 0);
      for (int y = 0; y < H; ++y) {
        for (int x = 0; x < nx; ++x) {
          const double v = S.across[(size_t)y * (W + 1) + x + w] - S.across[(size_t)y * (W + 1) + x];
          rowc[(size_t)(y + 1) * nx + x] = rowc[(size_t)y * nx + x] + (v >= cross_frac * w ? 1 : 0);
        }
      }
      const double area = (double)w * h;
      for (int y = 0; y < ny; ++y) {
        const double dy = (y + h * 0.5 - H * 0.5) / H;
        const int* c = &colc[(size_t)y * (W + 1)];
        for (int x = 0; x < nx; ++x) {
          const double cnt = S.I[(size_t)(y + h) * (W + 1) + x + w] - S.I[(size_t)y * (W + 1) + x + w] -
                             S.I[(size_t)(y + h) * (W + 1) + x] + S.I[(size_t)y * (W + 1) + x];
          const double dx = (x + w * 0.5 - W * 0.5) / W;
          const double sc = area - nonimage_weight * cnt - centre_bias * area * std::sqrt(dx * dx + dy * dy);
          if (sc <= local.score) continue;
          if (w - 2 * cm > 0 && c[x + w - cm] - c[x + cm] > 0) continue;
          if (h - 2 * cm > 0 && rowc[(size_t)(y + h - cm) * nx + x] - rowc[(size_t)(y + cm) * nx + x] > 0) continue;
          local.score = sc;
          local.x = x;
          local.y = y;
          local.w = w;
          local.h = h;
        }
      }
    }
    #pragma omp critical
    {
      if (local.better(best)) best = local;
    }
  }
  return best;
}

// Coarse heights (sh / 96 steps, from 12% of the short side) then +-1 step at single pixels.
SearchRes best_rect(const SearchMap& S, float aspect) {
  const int hmin = std::max(4, (int)(0.12f * std::min(S.w, S.h)));
  const int step = std::max(1, S.h / 96);
  SearchRes r = search_heights(S, aspect, hmin, S.h, step);
  if (r.h > 0) {
    const SearchRes f = search_heights(S, aspect, std::max(hmin, r.h - step), std::min(S.h, r.h + step), 1);
    if (f.score >= r.score) r = f;
  }
  return r;
}

// ---- 5b. Strip model ------------------------------------------------------------------------------------------

struct Rect {
  float x0 = 0.0f, y0 = 0.0f, x1 = 0.0f, y1 = 0.0f;
  float w() const { return x1 - x0; }
  float h() const { return y1 - y0; }
};

// The canvas classes seen with the strip along x: transposed when the strip runs along canvas y.
struct View {
  const std::vector<uint8_t>* cls;
  int W, H;  // canvas size
  bool tr;
  int w() const { return tr ? H : W; }
  int h() const { return tr ? W : H; }
  uint8_t at(int x, int y) const { return tr ? (*cls)[(size_t)x * W + y] : (*cls)[(size_t)y * W + x]; }
};

// Fraction of pixels with pred(class) in column x over rows [y0, y1), or in row y over columns [x0, x1).
template <class F>
float col_frac(const View& v, int x, int y0, int y1, F pred) {
  if (x < 0 || x >= v.w()) return 0.0f;
  y0 = std::clamp(y0, 0, v.h());
  y1 = std::clamp(y1, 0, v.h());
  if (y1 <= y0) return 0.0f;
  int n = 0;
  for (int y = y0; y < y1; ++y) n += pred(v.at(x, y));
  return (float)n / (y1 - y0);
}

template <class F>
float row_frac(const View& v, int y, int x0, int x1, F pred) {
  if (y < 0 || y >= v.h()) return 0.0f;
  x0 = std::clamp(x0, 0, v.w());
  x1 = std::clamp(x1, 0, v.w());
  if (x1 <= x0) return 0.0f;
  int n = 0;
  for (int x = x0; x < x1; ++x) n += pred(v.at(x, y));
  return (float)n / (x1 - x0);
}

inline bool is_image(uint8_t c) { return c == CL_IMAGE; }
inline bool is_valid(uint8_t c) { return c != CL_INVALID; }
inline bool is_hard(uint8_t c) { return c == CL_LIGHT || c == CL_DARK; }
inline bool is_light(uint8_t c) { return c == CL_LIGHT; }
inline bool is_dark(uint8_t c) { return c == CL_DARK; }
inline bool is_gap(uint8_t c) { return c == CL_BASE || c == CL_LIGHT || c == CL_DARK; }

// Edge position near t0 in a profile p of picture fractions (rising: picture lies after the edge). Each position t
// within +-delta of t0 is scored in * (in - outside), with in and outside the mean picture fraction over k samples
// on either side (outside also over k / 3, so a thin gap next to the edge still counts), minus a small pull toward
// t0 (0.002 at the window's end, a tie-break); the best position wins. Beyond the profile counts as non-image.
// strength: in - outside - pull at that position, outside taken before the neighbour guard (1: a clean edge). Three
// guards keep the edge on the frame:
//   - extension: when the picture side at t0 is under 70% picture and no position from t0 out to delta on the outside
//     has a clean (< 2% picture) outside, the edge is blurred or shadowed past delta, so the window is widened outward
//     to delta_ext (ext_used).
//   - no step inward onto picture: when t0's outside is clean (< 5% picture: t0 is already off the picture), a
//     position further in is skipped once its outside holds 6% picture or more, unless the picture there is solid
//     (>= 70%) and no solid picture (a neighbour) lies further out; otherwise a dark band inside the picture would
//     pull the crop into it.
//   - no step onto a neighbour: in the widened window, a position whose samples k to 2k further out are mostly
//     picture (> 80%, with > 50% in those k to 2k further in) lies between two pictures, so half of that outer picture
//     counts as outside.
float refine_edge_profile(const std::vector<float>& p, float t0, int delta, int k, bool rising, float* strength,
                          int delta_ext = 0) {
  const int n = (int)p.size();
  std::vector<double> cs(n + 1, 0.0);
  for (int i = 0; i < n; ++i) cs[i + 1] = cs[i] + p[i];
  auto mean = [&](int a, int b) {
    a = std::clamp(a, 0, n);
    b = std::clamp(b, 0, n);
    return b <= a ? -1.0 : (cs[b] - cs[a]) / (b - a);
  };
  const int c = (int)std::lround(t0);
  const int k_out = std::max(2, k / 3);
  int t_min = std::max(0, c - delta), t_max = std::min(n, c + delta);
  const bool clean_ext = rising ? (c >= k && mean(c - k, c) < 0.05)
                                : (c + k <= n && mean(c, c + k) < 0.05);
  bool ext_used = false;
  if (rising) {
    if (delta_ext > delta && t_min >= k && c + k <= n && mean(c, c + k) < 0.70) {
      bool reached_zero = false;
      for (int t = t_min; t <= c; ++t)
        if (mean(t - k, t) < 0.02) { reached_zero = true; break; }
      if (!reached_zero) { t_min = std::max(0, c - delta_ext); ext_used = true; }
    }
  } else {
    if (delta_ext > delta && t_max + k <= n && c >= k && mean(c - k, c) < 0.70) {
      bool reached_zero = false;
      for (int t = c; t <= t_max; ++t)
        if (mean(t, t + k) < 0.02) { reached_zero = true; break; }
      if (!reached_zero) { t_max = std::min(n, c + delta_ext); ext_used = true; }
    }
  }
  bool has_outer_edge = false;
  if (clean_ext) {
    if (rising) {
      for (int t = t_min; t <= c - k; ++t)
        if (mean(t, t + k) >= 0.70) { has_outer_edge = true; break; }
    } else {
      for (int t = c + k; t <= t_max; ++t)
        if (mean(t - k, t) >= 0.70) { has_outer_edge = true; break; }
    }
  }
  const int scale = std::max({1, c - t_min, t_max - c});
  double best = -1e9, best_str = 0.0;
  int bi = c;
  for (int t = t_min; t <= t_max; ++t) {
    const double in = rising ? mean(t, t + k) : mean(t - k, t);
    double outside_raw = rising ? std::min(mean(t - k, t), mean(t - k_out, t))
                                : std::min(mean(t, t + k), mean(t, t + k_out));
    if (in < 0) continue;
    if (outside_raw < 0) outside_raw = 0.0;
    if (clean_ext && (rising ? (t > c) : (t < c)) && outside_raw >= 0.06 && (in < 0.70 || has_outer_edge)) continue;
    double outside = outside_raw;
    if (ext_used) {
      const double out2 = rising ? (t >= 2 * k ? mean(t - 2 * k, t - k) : 0.0)
                                 : (t + 2 * k <= n ? mean(t + k, t + 2 * k) : 0.0);
      const double in2 = rising ? (t + 2 * k <= n ? mean(t + k, t + 2 * k) : 1.0)
                                : (t >= 2 * k ? mean(t - 2 * k, t - k) : 1.0);
      if (out2 > 0.80 && in2 > 0.50) outside = std::max(outside, 0.5 * out2);
    }
    const double pen = 0.002 * std::abs(t - t0) / scale;
    const double diff = in - outside - pen;
    const double J = in * diff;
    if (J > best) {
      best = J;
      best_str = in - outside_raw - pen;
      bi = t;
    }
  }
  if (strength) *strength = (float)best_str;
  return (float)bi;
}

// Maps view rectangles to image FilmRects: view -> canvas (transpose) -> work (turn by the tilt) -> image.
struct Geometry {
  const Canvas* cv;
  const WorkImage* wi;
  bool tr;
  FilmRect to_image(const Rect& vr) const {
    Rect r = vr;
    if (tr) {
      r.x0 = vr.y0;
      r.x1 = vr.y1;
      r.y0 = vr.x0;
      r.y1 = vr.x1;
    }
    float wx, wy;
    cv->to_work(0.5f * (r.x0 + r.x1), 0.5f * (r.y0 + r.y1), wx, wy);
    FilmRect o;
    o.cx = wi->off_x + wx * wi->sx;
    o.cy = wi->off_y + wy * wi->sy;
    o.w = r.w() * wi->sx;  // sx and sy agree to a fraction of a pixel (the downsample keeps the aspect)
    o.h = r.h() * wi->sy;
    o.angle_deg = cv->theta;
    return o;
  }
};

// Clips a quad to the image: the bounding box (x, y, w, h) of the part inside and its area.
void clip_quad(const float xy[8], int W, int H, int box[4], double& area) {
  std::vector<std::pair<double, double>> poly;
  for (int i = 0; i < 4; ++i) poly.push_back({xy[2 * i], xy[2 * i + 1]});
  auto clip = [&](int axis, double v, bool keep_less) {
    std::vector<std::pair<double, double>> o;
    const size_t n = poly.size();
    for (size_t i = 0; i < n; ++i) {
      const auto a = poly[i], b = poly[(i + 1) % n];
      const double av = axis ? a.second : a.first, bv = axis ? b.second : b.first;
      const bool ain = keep_less ? av <= v : av >= v, bin = keep_less ? bv <= v : bv >= v;
      if (ain) o.push_back(a);
      if (ain != bin) {
        const double t = (v - av) / (bv - av);
        o.push_back({a.first + t * (b.first - a.first), a.second + t * (b.second - a.second)});
      }
    }
    poly.swap(o);
  };
  clip(0, 0.0, false);
  if (!poly.empty()) clip(0, (double)W, true);
  if (!poly.empty()) clip(1, 0.0, false);
  if (!poly.empty()) clip(1, (double)H, true);
  area = 0.0;
  box[0] = box[1] = box[2] = box[3] = 0;
  if (poly.size() < 3) return;
  double x0 = 1e30, y0 = 1e30, x1 = -1e30, y1 = -1e30;
  for (size_t i = 0; i < poly.size(); ++i) {
    const auto a = poly[i], b = poly[(i + 1) % poly.size()];
    area += a.first * b.second - b.first * a.second;
    x0 = std::min(x0, a.first);
    y0 = std::min(y0, a.second);
    x1 = std::max(x1, a.first);
    y1 = std::max(y1, a.second);
  }
  area = std::fabs(area) * 0.5;
  box[0] = (int)std::floor(x0);
  box[1] = (int)std::floor(y0);
  box[2] = (int)std::ceil(x1) - box[0];
  box[3] = (int)std::ceil(y1) - box[1];
}

FilmFrame make_frame(const FilmRect& r, float nominal_area, int index, int W, int H) {
  FilmFrame f;
  f.rect = r;
  float xy[8];
  r.corners(xy);
  double area;
  clip_quad(xy, W, H, f.visible, area);
  f.visible_fraction = (float)(area / std::max(1.0f, nominal_area));
  f.complete = area >= 0.985 * (double)r.w * r.h;
  f.index = index;
  return f;
}

// Half sizes (p, q) of the largest axis-aligned rectangle with r's aspect centred inside r.
void inscribed_half(const FilmRect& r, float& p, float& q) {
  const float th = r.angle_deg * kPi / 180.0f, c = std::fabs(std::cos(th)), s = std::fabs(std::sin(th));
  const float a = 0.5f * r.w, b = 0.5f * r.h;
  const float k = std::min(a / std::max(1e-6f, a * c + b * s), b / std::max(1e-6f, a * s + b * c));
  p = a * k;
  q = b * k;
}

// 5c. Sub-pixel refinement of one edge of r on the full-resolution image: 0 left, 1 right, 2 top, 3 bottom (in r's
// own frame). 48 profiles across the edge, spread over its middle 70%, of log2 luminance sampled every image pixel
// within +-range, are averaged; the edge moves to the steepest valid step (parabolic sub-sample, >= 0.025 stop/px and
// >= 0.25 stop over +-w). Returns the shift along the edge's normal, 0 for none.
// Allocates: profiles of 2 * range + 1 floats.
float refine_edge_full(const FilmImage& im, const FilmRect& r, int edge, float range, bool positive,
                       float max_inside_log2) {
  const float th = r.angle_deg * kPi / 180.0f, c = std::cos(th), s = std::sin(th);
  float nx, ny, ex, ey, len, off;
  if (edge < 2) {
    nx = c;
    ny = s;
    ex = -s;
    ey = c;
    len = r.h;
    off = (edge == 0 ? -0.5f : 0.5f) * r.w;
  } else {
    nx = -s;
    ny = c;
    ex = c;
    ey = s;
    len = r.w;
    off = (edge == 2 ? -0.5f : 0.5f) * r.h;
  }
  const int nsamp = 48;
  const int nprof = (int)std::ceil(2 * range) + 1;
  if (nprof < 5) return 0.0f;
  std::vector<double> prof(nprof, 0.0);
  std::vector<float> p(nprof);
  int used = 0;
  for (int k = 0; k < nsamp; ++k) {
    const float t = (-0.35f + 0.7f * (k + 0.5f) / nsamp) * len;
    const float bx = r.cx + nx * off + ex * t, by = r.cy + ny * off + ey * t;
    bool ok = true;
    for (int j = 0; j < nprof; ++j) {
      const float d = -range + j * (2 * range) / (nprof - 1);
      const float px = bx + nx * d, py = by + ny * d;
      if (px < 0 || py < 0 || px >= im.width || py >= im.height) {
        ok = false;
        break;
      }
      p[j] = std::log2(std::max(luminance_bilinear(im, px, py), 1e-6f));
    }
    if (!ok) continue;
    for (int j = 0; j < nprof; ++j) prof[j] += p[j];
    used++;
  }
  if (used < nsamp / 3) return 0.0f;
  std::vector<float> pf(nprof);
  for (int j = 0; j < nprof; ++j) pf[j] = (float)(prof[j] / used);
  smooth1d(pf, std::max(0.7f, range / 12.0f));
  std::vector<float> d(nprof, 0.0f);
  for (int j = 1; j < nprof - 1; ++j) d[j] = 0.5f * (pf[j + 1] - pf[j - 1]);
  const int w = std::max(3, nprof / 8);
  const int mid = (nprof - 1) / 2;
  const bool in_pos = (edge == 0 || edge == 2);
  const float pf_inner = in_pos ? pf[nprof - 1] : pf[0];
  int bj = -1;
  float bv = 0.0f;
  for (int j = 1; j < nprof - 1; ++j) {
    const int j_in = in_pos ? std::min(nprof - 1, j + w) : std::max(0, j - w);
    const bool outward = in_pos ? (j < mid) : (j > mid);
    if (!positive) {
      if (pf[j_in] > max_inside_log2 || pf[j_in] > pf_inner + 0.65f) continue;
      if (outward && pf[j] > pf[mid] + 0.15f) continue;
    } else {
      if (pf[j_in] < pf_inner - 0.65f) continue;
      if (outward && pf[j] < pf[mid] - 0.15f) continue;
    }
    const float wgt = 1.0f - 0.3f * std::fabs((float)j - mid) / std::max(1, mid);
    if (std::fabs(d[j]) * wgt > bv) {
      bv = std::fabs(d[j]) * wgt;
      bj = j;
    }
  }
  if (bj < 0 || std::fabs(d[bj]) < 0.025f) return 0.0f;
  const float step = pf[std::min(nprof - 1, bj + w)] - pf[std::max(0, bj - w)];
  if (std::fabs(step) < 0.25f || step * d[bj] <= 0.0f) return 0.0f;
  const float y0 = std::fabs(d[bj - 1]), y1 = std::fabs(d[bj]), y2 = std::fabs(d[bj + 1]);
  const float den = y0 - 2 * y1 + y2;
  const float sub = den < 0 ? 0.5f * (y0 - y2) / den : 0.0f;
  return -range + (bj + std::clamp(sub, -0.5f, 0.5f)) * (2 * range) / (nprof - 1);
}

void shift_edge(FilmRect& r, int edge, float sh) {
  const float th = r.angle_deg * kPi / 180.0f, c = std::cos(th), s = std::sin(th);
  if (edge < 2) {
    r.w -= (edge == 0 ? 1.0f : -1.0f) * sh;
    r.cx += c * sh * 0.5f;
    r.cy += s * sh * 0.5f;
  } else {
    r.h -= (edge == 2 ? 1.0f : -1.0f) * sh;
    r.cx += -s * sh * 0.5f;
    r.cy += c * sh * 0.5f;
  }
}

// The result for one format, before the base patch is sampled.
struct FormatResult {
  FrameDetection det;
  std::vector<FilmRect> base_patches;  // candidate film base patches, image coordinates
  double score = 0.0;                  // rectangle search score per search pixel (compares formats)
  // False when the alternate strip axis was read (try_alt) and both readings' strip widths contradict the format;
  // the auto format choice then marks the format down. Without a second reading (an axis hint, a sure first reading,
  // or an alternate reading that failed) it stays true: one width alone is weak evidence, read across the frame where
  // a holder or the sensor's edge can hide the rebate, and marking it down risks turning 35mm frames into 6x9 or 645.
  bool width_ok_any = true;
  // On a square format, when both strip axes were read and frame the same square: the higher of their confidences,
  // which the auto format choice weighs instead of det.conf. -1 otherwise.
  float auto_conf = -1.0f;
  int strip_edges_seen = 0;  // the strip edges the reading saw: 0, 1 or 2 (StripRead::edge0, edge1)
};

// A reading bounded its frame at both ends (rather than laying the format's length around a picture run), with
// transverse edges strong enough to be the frame's ends: a weak one (weak_transverse_edges) may be a band inside the
// picture (strip_confidence), so it does not bound the frame (#317).
inline bool bounded(const FormatResult& r) {
  return r.det.reason.find("frame_ends_unbounded") == std::string::npos &&
         r.det.reason.find("weak_transverse_edges") == std::string::npos;
}

// A canvas class on the film: picture or base, and on a positive also its dense (dark) parts.
struct FilmClass {
  bool positive;
  bool operator()(uint8_t c) const { return c == CL_IMAGE || c == CL_BASE || (positive && c == CL_DARK); }
};

// What detect_one_format's steps share for one format: the inputs, the format's geometry, the search map's reduction
// factor and size and the best rectangle for each orientation (5a), and the border vote on the strip's axis.
struct FormatCtx {
  FormatCtx(const FilmImage& im_, const WorkImage& wi_, const Canvas& cv_, const ClassInfo& ci_,
            const FrameDetectionParams& P_, FilmFormat fmt_)
      : im(im_), wi(wi_), cv(cv_), ci(ci_), P(P_), fmt(fmt_), fg(format_geom(fmt_)), W(cv_.w), H(cv_.h),
        positive(P_.polarity == FILM_POSITIVE), film{positive} {}
  const FilmImage& im;
  const WorkImage& wi;
  const Canvas& cv;
  const ClassInfo& ci;
  const FrameDetectionParams& P;
  FilmFormat fmt;
  FormatGeom fg;
  int W, H;
  bool positive;
  FilmClass film;
  int f = 1, sw = 0, sh = 0;  // format_search_map
  float aspect = 0.0f;        // the frame's w / h with the strip along x
  bool square = false;
  SearchRes rh, rv;           // the best rectangles with the strip along x and along y (rv not on a square format)
  int axis_ev = 0;            // strip_axis_evidence
};

// 5a. The non-image map at <= 320 px (box fraction of non-image canvas pixels), gated, as prefix sums; sets f, sw and
// sh.
void format_search_map(FormatCtx& fc, SearchMap& S) {
  const ClassInfo& ci = fc.ci;
  const int W = fc.W, H = fc.H;
  const int f = std::max(1, (int)std::ceil(std::max(W, H) / 320.0));
  fc.f = f;
  fc.sw = W / f;
  fc.sh = H / f;
  const int sw = fc.sw, sh = fc.sh;
  std::vector<float> nim((size_t)sw * sh, 0.0f);
  for (int y = 0; y < sh; ++y) {
    for (int x = 0; x < sw; ++x) {
      float a = 0.0f;
      for (int j = 0; j < f; ++j)
        for (int i = 0; i < f; ++i) a += ci.cls[(size_t)(y * f + j) * W + x * f + i] != CL_IMAGE ? 1.0f : 0.0f;
      nim[(size_t)y * sw + x] = a / (f * f);
    }
  }
  std::vector<float> gated;
  line_gate(nim, sw, sh, 0.3f, 0.85f, gated);
  build_search(gated, sw, sh, S);
}

// Strip direction from the image itself: a strip along x runs off the left and/or right border, the top and
// bottom borders see no film, and some rows (beyond the strip) hold no film at all. 1 along x, -1 along y, 0 when
// the image does not say.
int strip_axis_evidence(const FormatCtx& fc) {
  const ClassInfo& ci = fc.ci;
  const int W = fc.W, H = fc.H;
  const FilmClass& film = fc.film;
  int axis_ev = 0;  // 1 along x, -1 along y
  auto no_film_lines = [&](bool rows) {
    const int n = rows ? H : W, m = rows ? W : H;
    int cnt = 0, tot = 0;
    for (int a = 0; a < n; ++a) {
      int nf = 0, fi = 0;
      for (int b = 0; b < m; ++b) {
        const uint8_t c = rows ? ci.cls[(size_t)a * W + b] : ci.cls[(size_t)b * W + a];
        if (c == CL_INVALID) continue;
        (film(c) ? fi : nf)++;
      }
      if (fi + nf < 0.5f * m) continue;
      tot++;
      if (nf >= 0.9f * (fi + nf)) cnt++;
    }
    return tot ? (float)cnt / tot : 0.0f;
  };
  // Sides (0..2) whose first valid pixels inward from the border are film for >= 20% of the border.
  auto film_sides = [&](bool left_right) {
    int sides = 0;
    for (int side = 0; side < 2; ++side) {
      const int n = left_right ? H : W, m = left_right ? W : H;
      int fi = 0, tot = 0;
      for (int a = 0; a < n; ++a) {
        for (int k = 0; k < m; ++k) {
          const int b = side ? m - 1 - k : k;
          const uint8_t c = left_right ? ci.cls[(size_t)a * W + b] : ci.cls[(size_t)b * W + a];
          if (c == CL_INVALID) continue;
          tot++;
          fi += film(c) ? 1 : 0;
          break;
        }
      }
      if (tot && fi >= 0.2f * tot) sides++;
    }
    return sides;
  };
  const int t_lr = film_sides(true), t_tb = film_sides(false);
  if (t_lr >= 1 && t_tb == 0 && no_film_lines(true) > 0.05f) axis_ev = 1;
  else if (t_tb >= 1 && t_lr == 0 && no_film_lines(false) > 0.05f) axis_ev = -1;
  return axis_ev;
}

// One reading of the strip model (5b) along one strip axis: what its steps share. The steps run in the order
// read_strip calls them; each says what it sets.
struct Seg { int a, b; };
struct Cand { Rect r; int lt, rt; float vis; bool complete; };
struct StripRead {
  StripRead(const FormatCtx& fc, bool t) : fc(fc), tr(t), v{&fc.ci.cls, fc.W, fc.H, t}, VW(v.w()), VH(v.h()) {}
  const FormatCtx& fc;  // the format's shared context (read only)
  const bool tr;
  std::vector<std::string> reasons;
  const View v;
  const int VW, VH;
  Rect fr;  // the frame estimate, view coordinates (strip_band)
  // read_strip, from the band
  float st_tb = 0.0f, across_px = 0.0f;
  float ppm = 0.0f;    // canvas pixels per mm (strip_extent averages it with the strip's width)
  float L_exp = 0.0f;  // nominal frame length, canvas pixels
  std::vector<float> cp, cnon, cvalid;  // strip_column_profiles (strip_gap_lines clears gap columns)
  std::vector<uint8_t> gap_line;        // strip_gap_lines
  std::vector<float> cps;               // read_strip: cp smoothed
  std::vector<Seg> segs;                // strip_segments, merge_segments
  bool format_mismatch = false;         // strip_format_mismatch
  // frame_candidates: a frame kept at its measured length against the format's (format_length_mismatch)
  bool length_mismatch = false;
  std::vector<Cand> cands;              // frame_candidates
  int pi = 0;                           // pick_primary
  Rect pr;
  std::vector<std::pair<int, Rect>> sec;  // walk_neighbours
  // strip_extent
  int s0 = 0, s1 = 0, e0 = 0, e1 = 0;
  bool edge0 = false, edge1 = false, end0 = false, end1 = false;
  std::vector<Rect> holes;              // find_sprockets

  // The steps, below.
  float refine_band_edges(Rect& r) const;
  void strip_band(const SearchRes& r_init);
  void strip_column_profiles();
  void strip_gap_lines();
  void refine_frame_ends(Rect& r, float* sl, float* sr) const;
  void strip_segments();
  void merge_segments();
  int frame_end_bound(int edge_x, int dir) const;
  void find_strip_edges(int x0, int x1, float y0, float y1, int lim, int& s0, int& s1, bool& edge0,
                        bool& edge1) const;
  bool strip_format_mismatch() const;
  void frame_candidates();
  void pick_primary();
  void walk_neighbours();
  void strip_extent();
  void find_sprockets();
  void base_patches(FormatResult& res_out) const;
  void strip_detection(FormatResult& res_out) const;
  void strip_confidence(FormatResult& res_out);
};

// The band's transverse edges moved to the row profile's edges, not outward past a full row of holder or light;
// returns the weaker edge's strength. Allocates: view-height and view-length profiles.
float StripRead::refine_band_edges(Rect& r) const {
  const int xa = (int)(r.x0 + 0.15f * r.w()), xb = (int)(r.x1 - 0.15f * r.w());
  std::vector<float> rp(VH);
  for (int y = 0; y < VH; ++y) rp[y] = row_frac(v, y, xa, xb, is_image);
  const int delta = std::max(3, (int)(0.04f * r.h())), delta_ext = std::max(delta, (int)(0.10f * r.h())),
            k = std::max(2, (int)(0.02f * r.h()));
  float st0, st1;
  const int c0 = (int)r.y0, c1 = (int)r.y1;
  r.y0 = refine_edge_profile(rp, r.y0, delta, k, true, &st0, delta_ext);
  r.y1 = refine_edge_profile(rp, r.y1, delta, k, false, &st1, delta_ext);
  // A full row (90%) of holder or bare light ends the film: the edge does not move outward past one. Stray light on a
  // holder above the film reads as picture, and the image border beyond it counts as non-image, so the image border
  // made the cleaner edge and the frame ran over the holder to the top of the image (2c90f60949, 830e867e01,
  // dd951ab7da, white-light 6x7 scans whose film runs under the holder at the sensor's top edge).
  for (int y = std::min(c0, VH) - 1; y >= std::max(0, (int)r.y0); --y)
    if (row_frac(v, y, xa, xb, is_hard) >= 0.9f) { r.y0 = (float)(y + 1); break; }
  for (int y = std::max(c1, 0); y < std::min(VH, (int)r.y1); ++y)
    if (row_frac(v, y, xa, xb, is_hard) >= 0.9f) { r.y1 = (float)y; break; }
  return std::min(st0, st1);
}

// The frame band from the rectangle search's r_init, grown to the run of picture rows through its centre, and on
// 35mm with the perforation rows cut off; sets fr.
void StripRead::strip_band(const SearchRes& r_init) {
  const FormatGeom& fg = fc.fg;
  const int f = fc.f;
  {
    const float x0 = (float)(r_init.x * f), y0 = (float)(r_init.y * f), x1 = (float)((r_init.x + r_init.w) * f),
                y1 = (float)((r_init.y + r_init.h) * f);
    if (tr) {
      fr.x0 = y0;
      fr.x1 = y1;
      fr.y0 = x0;
      fr.y1 = x1;
    } else {
      fr.x0 = x0;
      fr.x1 = x1;
      fr.y0 = y0;
      fr.y1 = y1;
    }
  }
  // A partial frame cannot hold the full aspect, so the search rectangle can be shorter across the strip than the
  // frame: grow the band to the run of picture rows through its centre first.
  {
    const int xa = (int)(fr.x0 + 0.1f * fr.w()), xb = (int)(fr.x1 - 0.1f * fr.w());
    const int yc = (int)(0.5f * (fr.y0 + fr.y1));
    const int max_miss = std::max(2, (int)(0.01f * VH));
    auto run_end = [&](int dir) {
      int y = yc, last = yc, miss = 0;
      while (y >= 0 && y < VH) {
        if (row_frac(v, y, xa, xb, is_image) >= 0.45f) {
          last = y;
          miss = 0;
        } else if (row_frac(v, y, xa, xb, is_gap) >= 0.65f || row_frac(v, y, xa, xb, is_hard) >= 0.40f ||
                   ++miss > max_miss) {
          break;
        }
        y += dir;
      }
      return last;
    };
    fr.y0 = std::min(fr.y0, (float)run_end(-1));
    fr.y1 = std::max(fr.y1, (float)run_end(+1) + 1);
    // 35mm: perforation rows are never picture. The rectangle search does not see them (line_gate keeps lines, and a
    // row of holes is a row of blobs), and a row through the holes is still about 58% picture-classed land between
    // them, so the band can take in both hole rows and the rebate. The frame's px per mm is then read from the strip's
    // width and the hole search, which looks outside the band, finds none: a whole strip of two half frames was cropped
    // as one 645 frame (6919a1096c, d53baa2ecc, white-light scans of a 35mm strip with unclipped holes), and the
    // review-set frame 56f30d06a9 kept its bottom hole row. So rows near the band's edges (its outer quarters) where
    // light covers a quarter of the row are cut off. Only when the band's middle half holds almost no light (under 2%):
    // a picture misread as light (Film Scan0048, whose base was estimated from the picture) has light everywhere.
    if (fg.sprockets) {
      float mid_light = 0.0f;
      const int m0 = std::max(0, (int)(fr.y0 + 0.25f * fr.h())), m1 = std::min(VH, (int)(fr.y1 - 0.25f * fr.h()));
      for (int y = m0; y < m1; ++y) mid_light += row_frac(v, y, xa, xb, is_light);
      if (mid_light < 0.02f * std::max(1, m1 - m0)) {
        const int lim = (int)(0.25f * fr.h()), ya0 = (int)fr.y0, yb0 = (int)fr.y1;
        for (int y = std::max(0, ya0); y < std::min(VH, ya0 + lim); ++y)
          if (row_frac(v, y, xa, xb, is_light) >= 0.25f) fr.y0 = (float)(y + 1);
        for (int y = std::min(VH, yb0) - 1; y > std::max(-1, yb0 - lim); --y)
          if (row_frac(v, y, xa, xb, is_light) >= 0.25f) fr.y1 = (float)y;
      }
    }
  }
}

// Picture fraction per view column over the band's middle 76% (cp), and the fraction of gap-like pixels (base,
// light, dark) and of valid pixels over the whole band (cnon, cvalid).
void StripRead::strip_column_profiles() {
  const int ya = (int)(fr.y0 + 0.12f * fr.h()), yb = (int)(fr.y1 - 0.12f * fr.h());
  cp.assign(VW, 0.0f);
  cnon.assign(VW, 0.0f);
  cvalid.assign(VW, 0.0f);
  for (int x = 0; x < VW; ++x) {
    cp[x] = col_frac(v, x, ya, yb, is_image);
    cnon[x] = col_frac(v, x, (int)fr.y0, (int)fr.y1, is_gap);
    cvalid[x] = col_frac(v, x, (int)fr.y0, (int)fr.y1, is_valid);
  }
}

// Gap lines (the comment inside); sets gap_line and clears its columns in cp and cnon.
void StripRead::strip_gap_lines() {
  const ClassInfo& ci = fc.ci;
  const FormatGeom& fg = fc.fg;
  const int W = fc.W;
  const bool positive = fc.positive;
  // Gap lines (gap_line, 1 inside a gap), found from geometry rather than from pixel classes, which cannot always
  // tell a gap from picture: a thin part of the picture at the base level joins a gap into one base region (which may
  // then be reclassed picture with it), and a scan that clipped the base clips its thinnest picture too. But a gap is
  // a straight band across the whole strip, bounded by two straight edges, and flat along its length, while picture
  // varies along any line. So over the band's middle 80% each view column gives
  //   step:   the mean of the transverse gradient of log luminance along its line; a straight edge adds up over the
  //           hundreds of rows, picture texture cancels,
  //   level:  the line's median log luminance, and spread: its 10th to 90th percentile range.
  // Transverse edges are the local maxima of |step| above 8 robust standard deviations of the profile (median + 8 x
  // 1.48 MAD: the noise is measured on the profile itself). A gap lies between two consecutive edges that are
  //   - as far apart as a gap of the format (half its narrowest gap to its widest),
  //   - a step up into thinner film and a step down out of it (on a negative the gap is the thinnest film),
  //   - with flat film base between: >= 90% of the lines inside the edges' blurred columns (2 px each side) spread
  //     less than the base margin and lie at the base level or above (within the margin),
  //   - and picture on both sides: the line 2 px beyond each edge spreads more than the base margin or lies below the
  //     gap's level by more than it, and the half narrowest gap of lines from there outward is mostly film (not
  //     holder or light): a band of base between the film's end and the holder is no gap between frames.
  // A line in a picture is not flat along the whole band, a blank region at the base level inside a picture has no
  // picture beside it, and a thin straight line in a picture is narrower than any gap.
  gap_line.assign(VW, 0);
  if (!positive && ci.base_valid) {
    const float base_ll = std::log2(std::max(1e-6f, (ci.base[0] + ci.base[1] + ci.base[2]) / 3.0f));
    auto ll_at = [&](int x, int y) { return tr ? ci.logl[(size_t)x * W + y] : ci.logl[(size_t)y * W + x]; };
    auto ok_at = [&](int x, int y) { return v.at(x, y) != CL_INVALID; };
    const int gy0 = std::max(0, (int)(fr.y0 + 0.1f * fr.h())), gy1 = std::min(VH, (int)(fr.y1 - 0.1f * fr.h()));
    std::vector<float> step(VW, 0.0f), level(VW, -100.0f), spread(VW, 100.0f), mags, vals;
    for (int x = 1; x + 1 < VW; ++x) {
      double s = 0.0;
      int n = 0;
      vals.clear();
      for (int y = gy0; y < gy1; ++y) {
        if (!ok_at(x, y)) continue;
        vals.push_back(ll_at(x, y));
        if (!ok_at(x - 1, y) || !ok_at(x + 1, y)) continue;
        s += 0.5f * (ll_at(x + 1, y) - ll_at(x - 1, y));
        n++;
      }
      if (n < 0.9f * (gy1 - gy0)) continue;  // the line leaves the image
      step[x] = (float)(s / n);
      mags.push_back(std::fabs(step[x]));
      level[x] = percentile(vals, 0.5);
      spread[x] = percentile(vals, 0.9) - percentile(vals, 0.1);
    }
    if (mags.size() >= 16) {
      const float med = percentile(mags, 0.5);
      for (float& m : mags) m = std::fabs(m - med);
      const float thr = med + 8.0f * (float)kMadToSigma * std::max(percentile(mags, 0.5), 1e-4f);
      std::vector<int> edges;
      for (int x = 1; x + 1 < VW; ++x) {
        const float a = std::fabs(step[x]);
        if (a >= thr && a >= std::fabs(step[x - 1]) && a > std::fabs(step[x + 1])) edges.push_back(x);
      }
      const int wmin = std::max(1, (int)std::lround(0.5f * fg.gap_min * ppm)), wmax = (int)std::ceil(fg.gap_max * ppm);
      for (size_t i = 0; i + 1 < edges.size(); ++i) {
        const int a = edges[i], b = edges[i + 1];
        if (b - a < wmin || b - a > wmax || step[a] <= 0.0f || step[b] >= 0.0f) continue;
        const int ia = b - a >= 5 ? a + 2 : a + 1, ib = b - a >= 5 ? b - 2 : b - 1;
        int flat = 0;
        for (int x = ia; x <= ib; ++x)
          flat += spread[x] <= kBaseMargin && level[x] >= base_ll - kBaseMargin;
        if (ib < ia || flat < 0.9f * (ib - ia + 1)) continue;
        const float gap_level = percentile(std::vector<float>(level.begin() + ia, level.begin() + ib + 1), 0.5);
        auto picture_beside = [&](int f, int dir) {
          float hard = 0.0f;
          for (int k = 0; k < wmin; ++k) {
            const int x = f + dir * k;
            if (x < 0 || x >= VW) return false;
            hard += col_frac(v, x, gy0, gy1, is_hard);
          }
          return hard < 0.5f * wmin && (spread[f] > kBaseMargin || level[f] < gap_level - kBaseMargin);
        };
        if (!picture_beside(a - 2, -1) || !picture_beside(b + 2, 1)) continue;
        for (int x = a + 1; x < b; ++x) {
          gap_line[x] = 1;
          cp[x] = 0.0f;
          cnon[x] = 1.0f;
        }
      }
    }
  }
}

// A frame's ends moved to the picture profile's edges (every frame candidate shares the band, so cp serves all).
void StripRead::refine_frame_ends(Rect& r, float* sl, float* sr) const {
  const int delta = std::max(3, (int)(0.04f * r.w())), k = std::max(2, (int)(0.02f * r.w()));
  r.x0 = refine_edge_profile(cp, r.x0, delta, k, true, sl);
  r.x1 = refine_edge_profile(cp, r.x1, delta, k, false, sr);
}

// Segments (the comment inside); sets segs.
void StripRead::strip_segments() {
  const FormatGeom& fg = fc.fg;
  // Segments: runs of picture columns; a run ends at half the format's narrowest gap (0.75 mm on 120, 0.4 mm on 35mm)
  // of columns under 30% picture. A thinner dip is a line in the picture (a 0.3 mm white line must not split a frame
  // and become its end). A run starts at 50% picture (smoothed) and ends under 30% (raw or smoothed): the hysteresis
  // keeps a frame's soft edge from splitting it. Runs shorter than 12% of the frame length are picture specks.
  {
    const int gap_min_px = std::max(1, (int)std::lround(0.5f * fg.gap_min * ppm));
    int x = 0;
    while (x < VW) {
      while (x < VW && cps[x] < 0.5f) ++x;
      if (x >= VW) break;
      int a = x, low = 0, b = x;
      while (x < VW) {
        if (cp[x] < 0.3f || cps[x] < 0.3f) {
          if (++low >= gap_min_px) break;
        } else {
          low = 0;
          b = x + 1;
        }
        ++x;
      }
      // The run's first column can itself end it: with a gap of one column, a column at 50% picture smoothed but
      // under 30% raw is a start and an end at once. It is an empty run; go on from the next column, or the scan
      // would begin the same run at the same column again without end.
      if (x == a) ++x;
      if (b - a >= std::max(3, (int)(0.12f * L_exp))) segs.push_back({a, b});
    }
  }
}

// A real gap between frames is a gap line, or non-image and mostly light or holder rather than base; anything else
// between two segments is merged back (the comment inside). With no segment, the band's frame is one.
void StripRead::merge_segments() {
  const FormatGeom& fg = fc.fg;
  // A real gap between frames is a gap line (above), or non-image and mostly light or holder rather than base;
  // anything else (a thin band in a picture) is merged back when the merged run still fits one frame.
  {
    auto real_gap = [&](int a, int b) {
      for (int x = std::max(0, a); x < std::min(VW, b); ++x)
        if (gap_line[x]) return true;
      const int y0 = (int)(fr.y0 + 0.1f * fr.h()), y1 = (int)(fr.y1 - 0.1f * fr.h());
      int a2 = a + 1, b2 = b - 1;
      if (b2 <= a2) {
        a2 = a;
        b2 = b;
      }
      int non = 0, base = 0, tot = 0;
      for (int x = a2; x < b2; ++x) {
        for (int y = std::max(0, y0); y < std::min(VH, y1); ++y) {
          const uint8_t c = v.at(x, y);
          if (c == CL_INVALID) continue;
          tot++;
          non += c != CL_IMAGE;
          base += c == CL_BASE;
        }
      }
      return tot > 0 && non >= 0.85f * tot && base < 0.5f * tot;
    };
    bool merged = true;
    while (merged && segs.size() > 1) {
      merged = false;
      for (size_t i = 0; i + 1 < segs.size(); ++i) {
        if (segs[i + 1].b - segs[i].a <= L_exp * (1.0f + 2.0f * fg.len_tol) && !real_gap(segs[i].b, segs[i + 1].a)) {
          segs[i].b = segs[i + 1].b;
          segs.erase(segs.begin() + i + 1);
          merged = true;
          break;
        }
      }
    }
  }
  if (segs.empty()) segs.push_back({(int)fr.x0, (int)fr.x1});
}

// What bounds a frame end going outward from edge_x: 0 open (the image border, or picture right away), 1 a film
// gap (base, then film), 2 a hard limit (holder or light: the end of the visible film).
int StripRead::frame_end_bound(int edge_x, int dir) const {
  const FormatGeom& fg = fc.fg;
  const int maxd = std::max(2, (int)std::lround(fg.gap_max * ppm));
  int run = 0, hard = 0, base = 0;
  for (int d = 0; d < maxd; ++d) {
    const int x = edge_x + dir * d;
    if (x < 0 || x >= VW || cvalid[x] < 0.9f) break;
    if (cnon[x] >= 0.85f) {
      ++run;
      if (col_frac(v, x, (int)fr.y0, (int)fr.y1, is_hard) >= 0.6f) hard++;
      else base++;
      if (run >= 3 && hard >= 2 && hard > base) return 2;
    } else if (run == 0 && d < 3 && cp[x] < 0.7f) {
      continue;
    } else if (cps[x] >= 0.5f) {
      if (run >= 2) return 1;
      if (run == 1 && hard == 1 && d <= 3 && d + 6 < maxd) {
        int hrun = 0;
        for (int k = d + 1; k < maxd && hrun < 6; ++k) {
          const int xk = edge_x + dir * k;
          if (xk < 0 || xk >= VW || cvalid[xk] < 0.9f) break;
          if (cnon[xk] >= 0.85f && col_frac(v, xk, (int)fr.y0, (int)fr.y1, is_hard) >= 0.9f) ++hrun;
          else if (hrun > 0 || k > 3 || cps[xk] >= 0.5f) break;
        }
        if (hrun == 6) return 2;
      }
      return 0;
    }
  }
  if (run >= 2) return hard > base ? 2 : 1;
  return 0;
}

// The strip's transverse edges around the band [y0, y1) over the columns [x0, x1): outward while rows are film, at
// most lim rows each way; edge0/edge1 when a non-film row ends the strip (not the image or invalid canvas).
void StripRead::find_strip_edges(int x0, int x1, float y0, float y1, int lim, int& s0, int& s1, bool& edge0,
                                 bool& edge1) const {
  const FilmClass& film = fc.film;
  s0 = (int)y0;
  s1 = (int)y1;
  edge0 = edge1 = false;
  for (int y = (int)y0 - 1; y >= std::max(0, (int)y0 - lim); --y) {
    if (row_frac(v, y, x0, x1, is_valid) < 0.6f) break;
    if (row_frac(v, y, x0, x1, film) < 0.25f) {
      edge0 = true;
      break;
    }
    s0 = y;
  }
  for (int y = (int)y1; y < std::min(VH, (int)y1 + lim); ++y) {
    if (row_frac(v, y, x0, x1, is_valid) < 0.6f) break;
    if (row_frac(v, y, x0, x1, film) < 0.25f) {
      edge1 = true;
      break;
    }
    s1 = y + 1;
  }
}

// Whether the strip says the format is wrong (the comment inside).
bool StripRead::strip_format_mismatch() const {
  const FormatGeom& fg = fc.fg;
  // Whether the strip says the format is wrong: both strip edges found within a wide search (up to 40% of the frame
  // height each way, enough for 35mm's rebate, whose share of the strip is the largest), and the strip-to-frame ratio
  // more than 8% from the format's and nearer the other film's (35mm 35 / 24 = 1.46, 120 61.5 / 56 = 1.10): a 120
  // strip whose rebate a holder hides reads about 1.0, off its own ratio but no nearer 35mm's. Then even a frame longer
  // than 1.6 nominal lengths between two gaps is one frame, not two (below).
  bool format_mismatch = false;
  {
    int ps0 = 0, ps1 = 0;
    bool pe0 = false, pe1 = false;
    find_strip_edges(std::max(0, (int)fr.x0), std::min(VW, (int)fr.x1), fr.y0, fr.y1,
                     (int)std::lround(0.4f * across_px) + 3, ps0, ps1, pe0, pe1);
    if (pe0 && pe1 && across_px > 0.0f) {
      const float ratio = (ps1 - ps0) / across_px, expected = fg.film_width / fg.across;
      const FormatGeom og = format_geom(fg.sprockets ? FILM_6X6 : FILM_35MM);   // the other film's
      const float other = og.film_width / og.across;
      format_mismatch = (ratio / expected < 0.92f || ratio / expected > 1.08f) &&
                        std::fabs(std::log(ratio / other)) < std::fabs(std::log(ratio / expected));
    }
  }
  return format_mismatch;
}

// Each segment becomes a frame candidate (the comment inside); sets cands and length_mismatch.
void StripRead::frame_candidates() {
  const FormatGeom& fg = fc.fg;
  // Each segment becomes a frame candidate. Its measured length stands when it is within len_tol of the format's
  // nominal length L_exp, and otherwise when
  //   - both ends are bounded with similar edge strengths and the length is within 2 len_tol (cameras space frames
  //     slightly differently), or, when the transverse edges are weak (st_tb < 0.4), within 1.6 L_exp: L_exp is the
  //     frame's height across the strip times the format's aspect, and a weak edge (one that fades into the picture)
  //     leaves that height unmeasured, so it cannot overrule two measured ends,
  //   - both ends are film gaps of similar edge strength and the frame has some film format's aspect (keep_measured:
  //     another film given the wrong format; lines in a picture bound a piece of no format's aspect), or
  //   - both ends are bounded, the frame is short and one end is a hard limit (a holder aperture or the strip end cuts
  //     the frame; the visible part is all there is).
  // Otherwise L_exp is laid from the end that can be trusted: with both ends bounded, the end with the stronger edge
  // (a short frame there has a shadow band at the other end), or the first end when the segment is over 1.6 L_exp
  // (frames with no visible gap between them; the others are found as neighbours); with one end bounded, that end;
  // with neither, around the segment's centre.
  const float tol = fg.len_tol;
  for (const Seg& sg : segs) {
    Rect r = fr;
    r.x0 = (float)sg.a;
    r.x1 = (float)sg.b;
    float sl = 0.0f, sr = 0.0f;
    refine_frame_ends(r, &sl, &sr);
    const float meas_x0 = r.x0, meas_x1 = r.x1;
    int lt = frame_end_bound((int)r.x0 - 1, -1), rt = frame_end_bound((int)r.x1, +1);
    const bool lg = lt > 0, rg = rt > 0;
    const float len = r.w();
    // Similar edge strengths at both ends: not a shadow band at one of them.
    const bool similar = std::min(sl, sr) >= 0.5f * std::max(sl, sr);
    bool film_aspect = false;  // the measured frame has a film format's aspect, either way round (a turned frame)
    if (across_px > 0.0f) {
      for (FilmFormat ff : {FILM_35MM, FILM_645, FILM_6X6, FILM_6X7, FILM_6X9}) {
        const FormatGeom g = format_geom(ff);
        if (std::fabs(std::log(len / across_px / (g.along / g.across))) <= fg.len_tol ||
            std::fabs(std::log(len / across_px * (g.along / g.across))) <= fg.len_tol)
          film_aspect = true;
      }
    }
    // Beyond 1.6 L_exp the segment is taken as several frames, unless the strip says the format is wrong
    // (format_mismatch), when L_exp is no guide.
    const bool keep_measured =
        lt == 1 && rt == 1 && similar && film_aspect && (len <= 1.6f * L_exp || format_mismatch);
    if (len > L_exp * (1 + tol) || len < L_exp * (1 - tol)) {
      const bool camera_length =
          lg && rg && similar &&
          (st_tb < 0.4f ? len < 1.6f * L_exp : len > L_exp * (1 - 2 * tol) && len < L_exp * (1 + 2 * tol));
      const bool cut_short = lg && rg && len < L_exp && (lt == 2 || rt == 2);
      if (camera_length || cut_short) {
        // keep the measured length
      } else if (keep_measured) {
        length_mismatch = true;
      } else if (lg && rg) {
        if (len > 1.6f * L_exp || sl >= sr) r.x1 = r.x0 + L_exp;
        else r.x0 = r.x1 - L_exp;
      } else if (lg) {
        r.x1 = r.x0 + L_exp;
      } else if (rg) {
        r.x0 = r.x1 - L_exp;
      } else {
        const float c = 0.5f * (r.x0 + r.x1);
        r.x0 = c - 0.5f * L_exp;
        r.x1 = c + 0.5f * L_exp;
      }
    }
    // A length laid past a measured end stops at the first holder column on the way (90% DARK over the band, the
    // full-column test of refine_band_edges on the holder's class): the frame does not run on over the holder (negicc
    // #437, a nominal length laid from the bounded end over the holder strip at the image's edge). Not at a LIGHT
    // column: picture brighter than a misread base, at the image's border, is LIGHT too (classify_unclipped_holes), and
    // a frame stopped there lost its picture. Not at the image's edge, which the crop clips anyway. A frame stopped this
    // way stays partial (below), so its confidence does not rise.
    bool stopped_at_holder = false;
    if (r.x0 < meas_x0 - 0.5f) {
      for (int x = (int)meas_x0 - 1; x >= 0 && x >= (int)std::floor(r.x0); --x) {
        if (col_frac(v, x, (int)fr.y0, (int)fr.y1, is_dark) >= 0.9f) {
          if (r.x0 < (float)(x + 1)) {
            r.x0 = (float)(x + 1);
            stopped_at_holder = true;
          }
          break;
        }
      }
    }
    if (r.x1 > meas_x1 + 0.5f) {
      for (int x = (int)meas_x1; x < VW && x <= (int)std::ceil(r.x1); ++x) {
        if (col_frac(v, x, (int)fr.y0, (int)fr.y1, is_dark) >= 0.9f) {
          if (r.x1 > (float)x) {
            r.x1 = (float)x;
            stopped_at_holder = true;
          }
          break;
        }
      }
    }
    if (std::fabs(r.x0 - meas_x0) > 0.5f) lt = 0;
    if (std::fabs(r.x1 - meas_x1) > 0.5f) rt = 0;
    float vis = 0.0f;
    for (int x = (int)std::floor(r.x0); x < (int)std::ceil(r.x1); ++x) vis += (x >= 0 && x < VW) ? cvalid[x] : 0.0f;
    vis /= std::max(1.0f, L_exp);
    const bool complete = !stopped_at_holder && r.x0 >= 0 && r.x1 <= VW && vis >= 0.97f * (r.w() / L_exp);
    cands.push_back({r, lt, rt, vis, complete});
  }
}

// The primary: the complete frame nearest the image centre, else the most visible frame; sets pi and pr.
void StripRead::pick_primary() {
  const Canvas& cv = fc.cv;
  const float centre = tr ? cv.cyc : cv.cxc;
  double pbest = -1e30;
  for (size_t i = 0; i < cands.size(); ++i) {
    const Cand& c = cands[i];
    const double key = c.complete ? 1e6 - std::fabs(0.5f * (c.r.x0 + c.r.x1) - centre) : c.vis * 1e3;
    if (key > pbest) {
      pbest = key;
      pi = (int)i;
    }
  }
  pr = cands[pi].r;
}

// The neighbours: from the primary outward at its length, the next frame starting where picture resumes after a
// gap (or the nominal gap when none is seen); stops at a blank frame, the strip end, the holder or the border; sets
// sec.
void StripRead::walk_neighbours() {
  const FormatGeom& fg = fc.fg;
  {
    const float L = pr.w();
    for (int dir = -1; dir <= 1; dir += 2) {
      Rect cur = pr;
      for (int idx = 1; idx < 40; ++idx) {
        const int edge = dir > 0 ? (int)std::ceil(cur.x1) : (int)std::floor(cur.x0) - 1;
        const int maxd = (int)std::lround(fg.gap_max * ppm) + 2;
        int found = -1;
        for (int d = std::max(1, (int)(fg.gap_min * 0.5f * ppm)); d < maxd; ++d) {
          const int x = edge + dir * d;
          if (x < 0 || x >= VW) break;
          if (cps[x] >= 0.5f) {
            found = d;
            break;
          }
        }
        const float gap = found > 0 ? (float)found : fg.gap_nominal * ppm;
        Rect nr = cur;
        if (dir > 0) {
          nr.x0 = cur.x1 + gap;
          nr.x1 = nr.x0 + L;
        } else {
          nr.x1 = cur.x0 - gap;
          nr.x0 = nr.x1 - L;
        }
        if (nr.x1 < 0 || nr.x0 > VW) break;
        const int xa2 = std::max(0, (int)nr.x0), xb2 = std::min(VW, (int)nr.x1);
        if (xb2 - xa2 < std::max(2.0f, 0.03f * L)) break;
        float img = 0.0f, valid = 0.0f;
        for (int x = xa2; x < xb2; ++x) {
          img += cp[x];
          valid += cvalid[x];
        }
        if (valid < 1 || img / valid < 0.35f) break;
        if (found > 0) {
          Rect t = nr;
          float sl, sr;
          refine_frame_ends(t, &sl, &sr);
          if (dir > 0) {
            nr.x0 = t.x0;
            nr.x1 = nr.x0 + L;
          } else {
            nr.x1 = t.x1;
            nr.x0 = nr.x1 - L;
          }
        }
        if (valid / L >= 0.03f) sec.push_back({dir * idx, nr});
        cur = nr;
      }
    }
  }
}

// The strip's edges (s0, s1): from the frame band outward while rows over the frame are film; its ends (e0, e1):
// from the frame outward while columns over the strip are film. Sets fx0, fx1, s0, s1, edge0, edge1, e0, e1, end0,
// end1, and ppm from the strip width when both edges are seen; adds reasons.
void StripRead::strip_extent() {
  const FormatGeom& fg = fc.fg;
  const FilmClass& film = fc.film;
  const int fx0 = std::max(0, (int)pr.x0), fx1 = std::min(VW, (int)pr.x1);
  s0 = (int)pr.y0;
  s1 = (int)pr.y1;
  edge0 = false;
  edge1 = false;
  find_strip_edges(fx0, fx1, pr.y0, pr.y1, (int)std::lround((fg.film_width - fg.across) * 0.5f * ppm * 1.6f) + 3,
                   s0, s1, edge0, edge1);
  if (length_mismatch) reasons.push_back("format_length_mismatch");
  e0 = fx0;
  e1 = fx1;
  end0 = false;
  end1 = false;
  {
    const int ra = std::max(0, s0), rb = std::min(VH, s1);
    for (int x = fx0 - 1; x >= 0; --x) {
      if (col_frac(v, x, (int)fr.y0, (int)fr.y1, is_valid) < 0.6f) break;
      if (col_frac(v, x, ra, rb, film) < 0.4f) {
        end0 = true;
        break;
      }
      e0 = x;
    }
    for (int x = fx1; x < VW; ++x) {
      if (col_frac(v, x, (int)fr.y0, (int)fr.y1, is_valid) < 0.6f) break;
      if (col_frac(v, x, ra, rb, film) < 0.4f) {
        end1 = true;
        break;
      }
      e1 = x + 1;
    }
  }
  if (end0 || end1) reasons.push_back("strip_end_visible");
  if (edge0 && edge1) {
    // Both strip edges seen: average px per mm from the strip width, unless it disagrees (wrong format, cut film).
    const float ppm2 = (s1 - s0) / fg.film_width;
    if (ppm2 / ppm > 0.92f && ppm2 / ppm < 1.08f) ppm = 0.5f * (ppm + ppm2);
    else reasons.push_back("strip_width_mismatch");
  } else {
    reasons.push_back("strip_edges_partial");
  }
}

// 35mm perforations (the comment inside); sets holes and adds no_sprockets when none is found.
void StripRead::find_sprockets() {
  const FormatGeom& fg = fc.fg;
  // 35mm perforations: in each rebate band the longest run of rows where light covers 20..80% of the strip's
  // length, then light runs along it of a hole's width, accepted when their median pitch is 4.75 mm (+25% / -20%).
  if (fg.sprockets) {
    const float hw = kHoleW * ppm, hh = kHoleH * ppm;
    auto light = [](uint8_t c) { return c == CL_LIGHT; };
    for (int side = 0; side < 2; ++side) {
      int ya2 = side == 0 ? std::max(0, (int)(pr.y0 - 6.0f * ppm)) : (int)pr.y1;
      int yb2 = side == 0 ? (int)pr.y0 : std::min(VH, (int)(pr.y1 + 6.0f * ppm));
      if (side == 0 && edge0) ya2 = std::max(ya2, s0);
      if (side == 1 && edge1) yb2 = std::min(yb2, s1);
      if (yb2 - ya2 < hh * 0.5f) continue;
      int hy0 = -1, hy1 = -1, cur = -1;
      for (int y = ya2; y <= yb2; ++y) {
        const float lr = y < yb2 ? row_frac(v, y, e0, e1, light) : 0.0f;
        const bool in = y < yb2 && lr >= 0.2f && lr <= 0.8f;
        if (in && cur < 0) cur = y;
        if (!in && cur >= 0) {
          if (y - cur > hy1 - hy0) {
            hy0 = cur;
            hy1 = y;
          }
          cur = -1;
        }
      }
      if (hy0 < 0 || hy1 - hy0 < std::max(1.0f, std::floor(0.4f * hh)) || hy1 - hy0 > std::ceil(1.8f * hh) + 1.0f)
        continue;
      std::vector<Rect> found;
      int x = 0;
      while (x < VW) {
        while (x < VW && col_frac(v, x, hy0, hy1, light) < 0.5f) ++x;
        const int a = x;
        while (x < VW && col_frac(v, x, hy0, hy1, light) >= 0.5f) ++x;
        if (x > a && x - a >= std::max(1.0f, std::floor(0.5f * hw)) && x - a <= std::ceil(1.7f * hw) + 1.0f) {
          Rect h;
          h.x0 = (float)a;
          h.x1 = (float)x;
          h.y0 = (float)hy0;
          h.y1 = (float)hy1;
          found.push_back(h);
        }
      }
      if (found.size() >= 2) {
        std::vector<float> pitches;
        for (size_t i = 1; i < found.size(); ++i) pitches.push_back(found[i].x0 - found[i - 1].x0);
        const float pm = percentile(pitches, 0.5);
        if (pm > 0.8f * kHolePitch * ppm && pm < 1.25f * kHolePitch * ppm) {
          holes.insert(holes.end(), found.begin(), found.end());
        }
      }
    }
    if (holes.empty()) reasons.push_back("no_sprockets");
  }
}

// Film base patches next to the primary (the comment inside): res_out.base_patches.
void StripRead::base_patches(FormatResult& res_out) const {
  const Canvas& cv = fc.cv;
  const WorkImage& wi = fc.wi;
  const FormatGeom& fg = fc.fg;
  // Film base patches next to the primary: each adjacent inter-frame gap (the run of base columns beside it), over the
  // middle 60% of the band, and the rebate above and below the frame, each as long as its columns or rows stay >= 90%
  // base, shrunk by a quarter of their width on each side.
  res_out.base_patches.clear();
  {
    auto base = [](uint8_t c) { return c == CL_BASE; };
    const Geometry G{&cv, &wi, tr};
    const int by0 = (int)(pr.y0 + 0.2f * pr.h()), by1 = (int)(pr.y1 - 0.2f * pr.h());
    for (int dir = -1; dir <= 1; dir += 2) {
      int x = dir > 0 ? (int)std::ceil(pr.x1) : (int)std::floor(pr.x0) - 1;
      const int maxd = (int)std::lround(fg.gap_max * ppm) + 2;
      int a = -1, b = -1;
      for (int d = 0; d < maxd; ++d, x += dir) {
        if (x < 0 || x >= VW) break;
        const bool in = col_frac(v, x, by0, by1, base) >= 0.9f;
        if (in) {
          if (a < 0) a = x;
          b = x;
        } else if (a >= 0) {
          break;
        }
      }
      if (a < 0 || std::abs(b - a) + 1 < 3) continue;
      Rect g;
      const int lo = std::min(a, b), hi = std::max(a, b) + 1;
      const float q = 0.25f * (hi - lo);
      g.x0 = lo + q;
      g.x1 = hi - q;
      g.y0 = (float)by0;
      g.y1 = (float)by1;
      res_out.base_patches.push_back(G.to_image(g));
    }
    const int bx0 = (int)(pr.x0 + 0.2f * pr.w()), bx1 = (int)(pr.x1 - 0.2f * pr.w());
    for (int dir = -1; dir <= 1; dir += 2) {
      int y = dir > 0 ? (int)std::ceil(pr.y1) : (int)std::floor(pr.y0) - 1;
      const int maxd = (int)std::lround((fg.film_width - fg.across) * 0.5f * ppm) + 2;
      int a = -1, b = -1;
      for (int d = 0; d < maxd; ++d, y += dir) {
        if (y < 0 || y >= VH) break;
        const bool in = row_frac(v, y, bx0, bx1, base) >= 0.9f;
        if (in) {
          if (a < 0) a = y;
          b = y;
        } else if (a >= 0) {
          break;
        }
      }
      if (a < 0 || std::abs(b - a) + 1 < 3) continue;
      Rect g;
      const int lo = std::min(a, b), hi = std::max(a, b) + 1;
      const float q = 0.25f * (hi - lo);
      g.y0 = lo + q;
      g.y1 = hi - q;
      g.x0 = (float)bx0;
      g.x1 = (float)bx1;
      res_out.base_patches.push_back(G.to_image(g));
    }
  }
}

// The reading in image coordinates (with 5c, the primary's sub-pixel edges): the primary and its neighbours, the
// strip's extent, the holes, the film gaps at the primary's ends, the axis, the tilt, px per mm, the format and the
// orientation; fills res_out.det apart from conf and reason.
void StripRead::strip_detection(FormatResult& res_out) const {
  const FilmImage& im = fc.im;
  const WorkImage& wi = fc.wi;
  const Canvas& cv = fc.cv;
  const ClassInfo& ci = fc.ci;
  const FrameDetectionParams& P = fc.P;
  const FilmFormat fmt = fc.fmt;
  const FormatGeom& fg = fc.fg;
  const bool positive = fc.positive, square = fc.square;
  const int axis_ev = fc.axis_ev;
  FrameDetection& out = res_out.det;
  // Strip direction: known for a non-square frame, or from neighbours, both strip edges, holes or the image.
  char axis = tr ? 'v' : 'h';
  if (square && sec.empty() && !(edge0 && edge1) && holes.empty() && axis_ev == 0 && !P.axis_hint) axis = '?';

  // ---- Map to image coordinates.
  const Geometry G{&cv, &wi, tr};
  const float nominal_area = L_exp * across_px * wi.sx * wi.sy;
  FilmRect prim = G.to_image(pr);
  // ---- 5c. Sub-pixel edges of the primary on the full-resolution image, within +-3.5 work pixels.
  if (P.refine) {
    const float range = std::max(3.0f, 3.5f * 0.5f * (wi.sx + wi.sy));
    const float max_in_log2 =
        (!positive && ci.base_valid)
            ? std::log2(std::max(1e-6f, (ci.base[0] + ci.base[1] + ci.base[2]) / 3.0f * std::exp2(-0.30f)))
            : 1e9f;
    for (int e = 0; e < 4; ++e) {
      const float s = refine_edge_full(im, prim, e, range, positive, max_in_log2);
      if (s != 0.0f) shift_edge(prim, e, s);
    }
  }
  out.primary = make_frame(prim, nominal_area, 0, im.width, im.height);
  out.secondaries.clear();
  for (const auto& s : sec)
    out.secondaries.push_back(make_frame(G.to_image(s.second), nominal_area, s.first, im.width, im.height));
  std::sort(out.secondaries.begin(), out.secondaries.end(),
            [](const FilmFrame& a, const FilmFrame& b) { return a.index < b.index; });
  {
    Rect fb;
    fb.x0 = (float)e0;
    fb.x1 = (float)e1;
    fb.y0 = (float)s0;
    fb.y1 = (float)s1;
    out.film_base = G.to_image(fb);
    out.has_film_base = (s1 - s0) > across_px * 1.02f || (e1 - e0) > pr.w() * 1.02f;
  }
  out.sprockets.clear();
  for (const Rect& h : holes) out.sprockets.push_back(G.to_image(h));
  // The film gaps at the primary's ends: from its edge outward over the gap-like columns, skipping up to two
  // leading transition columns at a tilted edge as frame_end_bound does.
  for (int side = 0; side < 2; ++side) {
    if ((side == 0 ? cands[pi].lt : cands[pi].rt) != 1) continue;
    const int dir = side == 0 ? -1 : 1;
    const int start = side == 0 ? (int)std::floor(pr.x0) - 1 : (int)std::ceil(pr.x1);
    const int maxd = std::max(2, (int)std::lround(fg.gap_max * ppm));
    int beg = -1, far = -1, run = 0;
    for (int d = 0; d < maxd; ++d) {
      const int x = start + dir * d;
      if (x < 0 || x >= VW || cvalid[x] < 0.9f) break;
      if (cnon[x] >= 0.85f) {
        if (beg < 0) beg = x;
        far = x;
        ++run;
      } else if (beg < 0 && d < 3 && cp[x] < 0.7f) {
        continue;
      } else {
        break;
      }
    }
    // A gap is at least 0.5 mm along the strip (and 2 work pixels): a thinner run is noise at a tight holder's edge.
    if (run < std::max(2, (int)std::lround(0.5f * ppm))) continue;
    Rect g;
    g.x0 = (float)std::min(beg, far);
    g.x1 = (float)std::max(beg, far) + 1;
    g.y0 = pr.y0;
    g.y1 = pr.y1;
    const FilmRect gi = G.to_image(g);
    const float c = tr ? gi.cy : gi.cx, half = 0.5f * (tr ? gi.h : gi.w);
    // Clamped to the image: the work grid and a tilted band can reach past the border, and a negative start would
    // read as the {-1, -1} sentinel.
    const int lim = tr ? im.height : im.width;
    out.gaps[side][0] = std::clamp((int)std::lround(c - half), 0, lim);
    out.gaps[side][1] = std::clamp((int)std::lround(c + half), 0, lim);
    out.n_gaps++;
  }
  out.axis = axis;
  out.rotation_deg = cv.theta;
  out.px_per_mm = ppm * 0.5f * (wi.sx + wi.sy);
  out.format = fmt;
  out.orientation = square ? "square" : (out.primary.rect.w > out.primary.rect.h ? "landscape" : "portrait");
}

// Confidence (the comment inside), and the reasons; sets res_out.det.conf and reason.
void StripRead::strip_confidence(FormatResult& res_out) {
  FrameDetection& out = res_out.det;
  // Confidence: 1, marked down per doubt; the smaller the factor, the more that doubt suggests a wrong frame. A
  // partial primary (x0.7) or one with an open end (x0.85) may be laid at the nominal length rather than measured;
  // weak transverse edges (strength < 0.4, x0.8) may be a band inside the picture; and nothing that bounds the film
  // (no holder, light, strip end, strip edge or perforations, and not both transverse edges of strength >= 0.4 and a
  // film gap or base patch beside a strip that runs to the image border: no_film_base, x0.4) means the "frame" may be
  // any rectangle in a picture filling the image, the strongest doubt.
  float conf = 1.0f;
  if (!cands[pi].complete) {
    conf *= 0.7f;
    reasons.push_back("primary_partial");
  }
  if (!(cands[pi].lt > 0 && cands[pi].rt > 0)) {
    conf *= 0.85f;
    reasons.push_back("frame_ends_unbounded");
  }
  if (st_tb < 0.4f) {
    conf *= 0.8f;
    reasons.push_back("weak_transverse_edges");
  }
  const bool has_hard_bound =
      edge0 || edge1 || end0 || end1 || cands[pi].lt == 2 || cands[pi].rt == 2 || !holes.empty();
  const bool strip_reaches_border_or_edge = (edge0 || s0 <= 2) || (edge1 || s1 >= VH - 2);
  const bool has_base_bound = strip_reaches_border_or_edge && st_tb >= 0.4f &&
                              (cands[pi].lt == 1 || cands[pi].rt == 1 || !res_out.base_patches.empty());
  if (!has_hard_bound && !has_base_bound) {
    conf *= 0.4f;
    reasons.push_back("no_film_base");
  }
  out.conf = conf;
  out.reason = join(reasons);
  res_out.strip_edges_seen = (int)edge0 + (int)edge1;
}

// 5b. The strip model, in the view (strip along view x), along the strip axis tr: false when the rectangle search
// found no frame for that orientation.
bool read_strip(const FormatCtx& fc, bool tr, FormatResult& res_out) {
  const FormatGeom& fg = fc.fg;
  const bool square = fc.square;
  const float aspect = fc.aspect;
  const SearchRes& rv = fc.rv;
  const SearchRes& rh = fc.rh;
  const int sw = fc.sw, sh = fc.sh;
  // The frame's w / h on the canvas swaps with the strip direction; a square frame is the same either way.
  const SearchRes& r_init = (tr && !square) ? rv : rh;
  if (r_init.h <= 0) return false;
  res_out.score = r_init.score / ((double)sw * sh);
  FrameDetection& out = res_out.det;
  out = FrameDetection();
  StripRead rd(fc, tr);
  rd.strip_band(r_init);
  Rect& fr = rd.fr;
  const float st_tb = rd.refine_band_edges(fr);
  const float across_px = fr.h();
  float ppm = across_px / fg.across;     // canvas pixels per mm
  const float L_exp = across_px * aspect;  // nominal frame length, canvas pixels
  rd.st_tb = st_tb;
  rd.across_px = across_px;
  rd.ppm = ppm;
  rd.L_exp = L_exp;
  rd.strip_column_profiles();
  rd.strip_gap_lines();
  std::vector<float>& cps = rd.cps;
  cps = rd.cp;
  smooth1d(cps, std::max(0.6f, 0.15f * ppm));
  rd.strip_segments();
  rd.merge_segments();
  rd.format_mismatch = rd.strip_format_mismatch();
  rd.frame_candidates();
  rd.pick_primary();
  rd.walk_neighbours();
  rd.strip_extent();
  rd.find_sprockets();
  rd.base_patches(res_out);
  rd.strip_detection(res_out);
  rd.strip_confidence(res_out);
  return true;
}

// A second reading along the other strip axis (the comment inside), which replaces res when it has evidence of its
// own and is the better reading; sets res.auto_conf and res.width_ok_any when it was made.
void second_axis_reading(const FormatCtx& fc, bool tr0, FormatResult& res) {
  const FrameDetectionParams& P = fc.P;
  const FilmFormat fmt = fc.fmt;
  const bool square = fc.square;
  const int axis_ev = fc.axis_ev;
  // A second reading along the other strip axis, unless the user gave the axis or the first reading is sure of it:
  // confident (>= 0.5) and, when the border vote named its axis (axis_ev), with a film gap found. A square frame is
  // never sure: either axis frames the same square.
  const bool weak = square || res.det.conf < 0.5f;
  const bool try_alt = !P.axis_hint && (axis_ev == 0 ? weak : (weak || res.det.n_gaps == 0));
  if (try_alt) {
    FormatResult alt;
    if (read_strip(fc, !tr0, alt)) {
      // The evidence a reading has for its frame: its strip width (+1 both strip edges seen at the format's width, 0
      // one edge or none, -1 a width that contradicts the format) plus +1 when it bounded the frame at both ends (no
      // frame_ends_unbounded) rather than laying the nominal length around a picture run. A partial width scores 0,
      // not -1: a 120 frame taller than the sensor shows one strip edge at most, and its right reading must still beat
      // a wrong-axis reading whose width contradicts the format.
      auto evidence = [](const FormatResult& r) {
        const std::string& s = r.det.reason;
        const int width = s.find("strip_width_mismatch") != std::string::npos ? -1
                          : s.find("strip_edges_partial") != std::string::npos ? 0
                                                                                : 1;
        return width + (bounded(r) ? 1 : 0);
      };
      auto width_preferred = [fmt, &evidence](const FormatResult& a, const FormatResult& b) {
        return fmt != FILM_35MM && (bounded(a) || a.score > b.score) && evidence(a) > evidence(b) &&
               std::fabs(a.det.conf - b.det.conf) <= 0.2f;
      };
      auto better_strip = [square, axis_ev, &width_preferred](const FormatResult& a, const FormatResult& b) {
        // Medium format: the reading with more evidence for its frame (above) beats the other unless it is far less
        // sure (by over 0.2), and only when it bounded its frame or found the better rectangle (a partial reading that
        // only laid the nominal length around a picture run is no better than a contradicted one). This overrides the
        // border vote (axis_ev), which is wrong when a 120 frame is taller than the sensor and a holder hides the
        // sides: the film then runs off the top and bottom although the strip runs across. Not on 35mm, whose strip
        // edges and perforations show, so the vote holds there.
        // Otherwise the higher confidence wins, by a 0.1 margin against the border vote when there is one.
        if (width_preferred(a, b)) return true;
        if (width_preferred(b, a)) return false;
        if (a.det.conf != b.det.conf)
          return axis_ev != 0 ? (a.det.conf > b.det.conf + 0.1f) : (a.det.conf > b.det.conf);
        if (!square) return false;
        // On a square frame, confirmed neighbour frames or inter-frame gaps along the alternate axis
        // override a border-touching axis_ev guess when confidence is tied.
        if (a.det.secondaries.size() != b.det.secondaries.size())
          return a.det.secondaries.size() > b.det.secondaries.size();
        if (a.det.n_gaps != b.det.n_gaps) return a.det.n_gaps > b.det.n_gaps;
        if (axis_ev != 0) return false;
        if ((a.det.axis != '?') != (b.det.axis != '?')) return a.det.axis != '?';
        return a.base_patches.size() > b.base_patches.size();
      };
      // The alternate axis takes over only with evidence of its own, so that a reading along the other axis cannot win
      // on its confidence alone: a film gap it found, a better rectangle, more evidence for its frame (above), a frame
      // it bounded where the first reading laid the nominal length, or a confidence well above the first reading's
      // (by 0.25: the first reading's own flags, such as weak_transverse_edges or no_film_base, then say it is the
      // doubtful one).
      // Where its rectangle is worse than the first reading's, its width counts as evidence of its own only when it saw
      // a strip edge: a partial width scores 0 because a 120 frame taller than the sensor shows one strip edge at most,
      // which does not hold for none; with no strip edge seen and a worse rectangle the second reading's width scores
      // -1, as a contradicted one. On a square format both readings share one rectangle (equal scores), and the width
      // keeps its score. The first reading's evidence is unchanged.
      const int alt_width_evidence = evidence(alt) - (alt.strip_edges_seen == 0 && alt.score < res.score ? 1 : 0);
      const bool alt_evidence = alt.det.n_gaps > 0 || alt.score > res.score || alt_width_evidence > evidence(res) ||
                                (bounded(alt) && !bounded(res)) || alt.det.conf >= res.det.conf + 0.25f;
      const bool width_ok_any = res.det.reason.find("strip_width_mismatch") == std::string::npos ||
                                alt.det.reason.find("strip_width_mismatch") == std::string::npos;
      // On a square format both readings may frame the same square (visible boxes overlapping by IoU >= 0.9), one
      // measuring across the strip what the other measures along it. The kept reading's crop stands, but the auto
      // format choice weighs the surer of the two (auto_conf): a 6x6 frame in a holder may keep the reading that took
      // the holder's aperture for strip edges and has a weak transverse edge, and weighed at that reading's
      // confidence, 6x6 loses to a wider format's crop reaching into the holder.
      auto same_frame = [](const FrameDetection& a, const FrameDetection& b) {
        const int* p = a.primary.visible;
        const int* q = b.primary.visible;
        const double ix = std::max(0, std::min(p[0] + p[2], q[0] + q[2]) - std::max(p[0], q[0]));
        const double iy = std::max(0, std::min(p[1] + p[3], q[1] + q[3]) - std::max(p[1], q[1]));
        const double in = ix * iy, un = (double)p[2] * p[3] + (double)q[2] * q[3] - in;
        return un > 0.0 && in / un >= 0.9;
      };
      const float other_conf = square && same_frame(alt.det, res.det) ? std::max(alt.det.conf, res.det.conf) : -1.0f;
      if (alt_evidence && better_strip(alt, res)) res = std::move(alt);
      res.auto_conf = other_conf;
      res.width_ok_any = width_ok_any;
    }
  }
}

// Steps 5a-c for one format. Allocates: the search map (sw x sh floats, gated copy, three double prefix planes)
// and view-length profiles.
bool detect_one_format(const FilmImage& im, const WorkImage& wi, const Canvas& cv, const ClassInfo& ci,
                       const FrameDetectionParams& P, FilmFormat fmt, FormatResult& res) {
  FormatCtx fc(im, wi, cv, ci, P, fmt);
  const FormatGeom& fg = fc.fg;
  SearchMap S;
  format_search_map(fc, S);
  const float aspect = fg.along / fg.across;  // the frame's w / h with the strip along x
  const bool square = std::fabs(fg.along - fg.across) < 1e-3f;
  fc.aspect = aspect;
  fc.square = square;
  fc.rh = best_rect(S, aspect);
  if (!square) fc.rv = best_rect(S, 1.0f / aspect);
  const SearchRes& rh = fc.rh;
  const SearchRes& rv = fc.rv;
  fc.axis_ev = strip_axis_evidence(fc);
  const int axis_ev = fc.axis_ev;
  bool tr0;
  if (P.axis_hint == 'h' || P.axis_hint == 'H') tr0 = false;
  else if (P.axis_hint == 'v' || P.axis_hint == 'V') tr0 = true;
  else if (axis_ev != 0) tr0 = axis_ev < 0;
  else tr0 = !square && rv.score > rh.score;
  if (tr0 && !square && rv.h <= 0) tr0 = false;
  if (!tr0 && !square && rh.h <= 0) tr0 = true;
  if (!read_strip(fc, tr0, res)) return false;
  second_axis_reading(fc, tr0, res);
  return true;
}

}  // namespace


// A channel's samples on a line of n pixels lie at x0, x0 + step, ...: the last at or before pixel n - 1, so
// ceil((n - x0) / step) of them (a floor would drop the last one whenever n - x0 is not a multiple of step, e.g. every
// G and B sample column of a Bayer mosaic of even width); the lattice takes the fewest over the channels.
int FilmImage::samples_x() const {
  if (step <= 0) return 0;
  int n = width;
  for (const FilmChannel& c : ch) n = std::min(n, (width - c.x0 + step - 1) / step);
  return std::max(0, n);
}

int FilmImage::samples_y() const {
  if (step <= 0) return 0;
  int n = height;
  for (const FilmChannel& c : ch) n = std::min(n, (height - c.y0 + step - 1) / step);
  return std::max(0, n);
}

FilmImage film_image_from_interleaved(const uint16_t* pixels, int width, int height, int channels,
                                      ptrdiff_t row_stride, float white) {
  FilmImage im;
  if (!pixels || channels < 3) return im;  // no R, G and B to read: an empty image, which the detector refuses
  im.width = width;
  im.height = height;
  im.step = 1;
  im.white = white;
  if (!row_stride) row_stride = (ptrdiff_t)width * channels;
  for (int c = 0; c < 3; ++c) {
    im.ch[c].data = pixels + c;
    im.ch[c].pitch = channels;
    im.ch[c].stride = row_stride;
  }
  return im;
}

FilmImage film_image_from_planes(const uint16_t* r, const uint16_t* g, const uint16_t* b, int width, int height,
                                 ptrdiff_t row_stride, float white) {
  FilmImage im;
  im.width = width;
  im.height = height;
  im.step = 1;
  im.white = white;
  const uint16_t* p[3] = {r, g, b};
  for (int c = 0; c < 3; ++c) {
    im.ch[c].data = p[c];
    im.ch[c].pitch = 1;
    im.ch[c].stride = row_stride ? row_stride : width;
  }
  return im;
}

bool film_image_from_cfa(const uint16_t* mosaic, int width, int height, ptrdiff_t row_stride, int period,
                         const std::function<int(int row, int col)>& color, const float black[4], float white,
                         FilmImage& out) {
  out = FilmImage();
  if (!mosaic || period <= 0 || width < period || height < period) return false;
  out.width = width;
  out.height = height;
  out.step = period;
  out.white = white;
  bool found[3] = {false, false, false};
  // Two passes for G: a site of colour 1 is preferred to the second green (3) of a Bayer quad.
  for (int pass = 0; pass < 2; ++pass) {
    for (int row = 0; row < period; ++row) {
      for (int col = 0; col < period; ++col) {
        const int k = color(row, col);
        const int c = k == 3 ? 1 : k;
        if (c < 0 || c > 2 || found[c] || (c == 1 && (k == 3) != (pass == 1))) continue;
        found[c] = true;
        FilmChannel& ch = out.ch[c];
        ch.data = mosaic + (ptrdiff_t)row * row_stride + col;
        ch.pitch = period;
        ch.stride = row_stride * period;
        ch.x0 = col;
        ch.y0 = row;
        ch.black = black ? black[k] : 0.0f;
      }
    }
  }
  return found[0] && found[1] && found[2];
}

const char* film_format_name(FilmFormat f) {
  switch (f) {
    case FILM_35MM: return "35mm";
    case FILM_645: return "645";
    case FILM_6X6: return "6x6";
    case FILM_6X7: return "6x7";
    case FILM_6X9: return "6x9";
    default: return "auto";
  }
}

FilmFormat film_format_from_name(const std::string& s) {
  if (s == "35mm" || s == "135") return FILM_35MM;
  if (s == "645") return FILM_645;
  if (s == "6x6") return FILM_6X6;
  if (s == "6x7") return FILM_6X7;
  if (s == "6x9") return FILM_6X9;
  return FILM_FORMAT_AUTO;
}

bool film_format_frame_mm(FilmFormat f, float* along_mm, float* across_mm) {
  const bool known = f == FILM_35MM || f == FILM_645 || f == FILM_6X6 || f == FILM_6X7 || f == FILM_6X9;
  const FormatGeom g = known ? format_geom(f) : FormatGeom{};
  *along_mm = known ? g.along : 0.0f;
  *across_mm = known ? g.across : 0.0f;
  return known;
}

void FilmRect::corners(float xy[8]) const {
  const float th = angle_deg * kPi / 180.0f, c = std::cos(th), s = std::sin(th);
  const float ux[4] = {-0.5f, 0.5f, 0.5f, -0.5f}, uy[4] = {-0.5f, -0.5f, 0.5f, 0.5f};
  for (int i = 0; i < 4; ++i) {
    const float X = ux[i] * w, Y = uy[i] * h;
    xy[2 * i] = cx + c * X - s * Y;
    xy[2 * i + 1] = cy + s * X + c * Y;
  }
}

bool film_sample_patch(const FilmImage& im, const FilmRect& patch, float rgb[3], float* std_d) {
  const int nx = im.samples_x(), ny = im.samples_y();
  if (!rgb || im.step <= 0 || nx <= 0 || ny <= 0) return false;
  for (const FilmChannel& c : im.ch)
    if (!c.data) return false;
  if (!(std::isfinite(patch.cx) && std::isfinite(patch.cy) && std::isfinite(patch.angle_deg) && patch.w > 0.0f &&
        patch.h > 0.0f && std::isfinite(patch.w) && std::isfinite(patch.h))) {
    return false;
  }
  float xy[8];
  patch.corners(xy);
  float bx0 = xy[0], by0 = xy[1], bx1 = xy[0], by1 = xy[1];
  for (int k = 1; k < 4; ++k) {
    bx0 = std::min(bx0, xy[2 * k]);
    bx1 = std::max(bx1, xy[2 * k]);
    by0 = std::min(by0, xy[2 * k + 1]);
    by1 = std::max(by1, xy[2 * k + 1]);
  }
  const float th = patch.angle_deg * kPi / 180.0f, c = std::cos(th), s = std::sin(th);
  std::vector<float> v[3];
  for (int ch = 0; ch < 3; ++ch) {
    const FilmChannel& fc = im.ch[ch];
    // Lattice samples whose photosite centre (x0 + i * step + 0.5) lies in the patch's bounding box ...
    // (Each bound is held in [-1, n] before it becomes an int, a NaN at -1, which leaves the range as it was: a box far
    // outside the lattice is empty either way.)
    auto lattice = [](float v, int n) { return !(v > -1.0f) ? -1.0f : std::min(v, (float)n); };
    const int i0 = std::max(0, (int)std::ceil(lattice((bx0 - 0.5f - fc.x0) / im.step, nx)));
    const int i1 = std::min(nx - 1, (int)std::floor(lattice((bx1 - 0.5f - fc.x0) / im.step, nx)));
    const int j0 = std::max(0, (int)std::ceil(lattice((by0 - 0.5f - fc.y0) / im.step, ny)));
    const int j1 = std::min(ny - 1, (int)std::floor(lattice((by1 - 0.5f - fc.y0) / im.step, ny)));
    for (int j = j0; j <= j1; ++j) {
      for (int i = i0; i <= i1; ++i) {
        // ... and inside the turned patch.
        const float dx = fc.x0 + i * im.step + 0.5f - patch.cx, dy = fc.y0 + j * im.step + 0.5f - patch.cy;
        if (std::fabs(c * dx + s * dy) > 0.5f * patch.w || std::fabs(-s * dx + c * dy) > 0.5f * patch.h) continue;
        v[ch].push_back(sample_at(im, ch, i, j));
      }
    }
  }
  if (v[0].size() < 32 || v[1].size() < 32 || v[2].size() < 32) return false;
  if (std_d) {
    double sum = 0.0, sum2 = 0.0;
    for (float g : v[1]) {
      const double d = std::log10(std::max(g, 1.0f));
      sum += d;
      sum2 += d * d;
    }
    const double m = sum / v[1].size();
    *std_d = (float)std::sqrt(std::max(0.0, sum2 / v[1].size() - m * m));
  }
  for (int ch = 0; ch < 3; ++ch) rgb[ch] = percentile(v[ch], 0.5);
  return true;
}

bool detect_film_frame_given_base(const FilmImage& mosaic, FrameDetectionParams& params, const double* base,
                                  FrameDetection& det) {
  params.film_base_given = false;
  if (base) {
    bool in_range = true;
    for (int c = 0; c < 3; ++c) in_range = in_range && std::fabs(base[c]) <= FLT_MAX;
    if (in_range) {
      params.film_base_given = true;
      for (int c = 0; c < 3; ++c) params.film_base[c] = (float)base[c];
      if (detect_film_frame(mosaic, params, det)) return true;
      params.film_base_given = false;
    }
    log_warn("the frame detector finds no frame with the film base given, %g %g %g of the white level; it reads its "
             "own\n", base[0], base[1], base[2]);
  }
  return detect_film_frame(mosaic, params, det);
}

bool detect_film_frame(const FilmImage& im, const FrameDetectionParams& params, FrameDetection& out) {
  out = FrameDetection();
  // Below ~256 px the work image is too coarse for the class statistics (the film base level comes out wrong).
  FrameDetectionParams P = params;
  P.work_size = std::max(256, P.work_size);
  if (im.samples_x() < 16 || im.samples_y() < 16 || !(im.white > 0.0f) || !std::isfinite(im.white)) return false;
  for (const FilmChannel& c : im.ch)
    if (!c.data || !std::isfinite(c.black) || c.x0 < 0 || c.x0 >= im.step || c.y0 < 0 || c.y0 >= im.step) return false;
  // The tilt range within [0, kMaxRotationDeg]; the crop inset a fraction in [0, 0.5) of the crop per side, as the
  // crop's half sizes are scaled by 1 - 2 inset, which must stay positive.
  if (!(P.max_rotation_deg >= 0.0f && P.max_rotation_deg <= kMaxRotationDeg)) return false;
  if (!(P.crop_inset >= 0.0f && P.crop_inset < 0.5f)) return false;
  if (P.film_base_given)
    for (float b : P.film_base)
      if (!std::isfinite(b) || !(b > 0.0f)) return false;

  // 1. Work image: ww x wh, long side <= work_size.
  WorkImage wi;
  downsample(im, P.work_size, wi);

  // Clipped light: a channel whose box maxima sit at a plateau (>= 0.05% of the work pixels within 0.5% of the
  // channel's maximum, which itself is at least 90% of white: a lower maximum is a dim lamp, not a clipped one); 2%
  // below that plateau counts as clipped.
  float clip_level[3];
  {
    const Plane* mp[3] = {&wi.mr, &wi.mg, &wi.mb};
    for (int c = 0; c < 3; ++c) {
      const float mx = *std::max_element(mp[c]->d.begin(), mp[c]->d.end());
      size_t cnt = 0;
      for (float v : mp[c]->d) cnt += v >= 0.995f * mx;
      const bool plateau = cnt >= std::max<size_t>(4, mp[c]->d.size() / 2000) && mx >= 0.90f;
      clip_level[c] = plateau ? 0.98f * mx : 1e9f;
    }
  }
  // 2. Tilt, ignored below 0.03 degree or when no direction stands out.
  float rot_conf = 0.0f;
  float theta = estimate_rotation(wi, P.max_rotation_deg, &rot_conf);
  if (std::fabs(theta) < 0.03f || rot_conf < 0.05f) theta = 0.0f;

  // 3, 4. Canvas and classes.
  Canvas cv;
  build_canvas(wi, theta, clip_level, cv);
  ClassInfo ci;
  // A given base (negative only) no brighter than the scan's clip level (clip_level above, per channel; no cap where
  // the scan shows no clipped plateau): a level above the clip cannot be one the scan shows.
  float given_base[3];
  const float* gb = nullptr;
  if (P.film_base_given && P.polarity == FILM_NEGATIVE) {
    for (int c = 0; c < 3; ++c) given_base[c] = std::min(P.film_base[c], clip_level[c]);
    gb = given_base;
  }
  classify(cv, P.polarity, gb, ci);

  // 5. The format given, or the best of all. Each format's rectangle score (how well a frame of its aspect fits) is
  // weighed by
  //   - the reading's confidence (auto_conf on a square format whose two readings frame the same square),
  //   - x0.7 when the alternate strip axis was read and both readings' widths contradict the format (width_ok_any
  //     false),
  //   - x0.7 when the frame's own gaps contradict the format's length (format_length_mismatch),
  //   - x1.15 when 35mm perforations were found beside the frame.
  // Perforations are evidence only 35mm can have, so they earn a bonus.
  std::vector<FilmFormat> fmts;
  if (P.format == FILM_FORMAT_AUTO) fmts = {FILM_35MM, FILM_645, FILM_6X6, FILM_6X7, FILM_6X9};
  else fmts = {P.format};
  FormatResult best;
  double best_key = -1e30;
  bool ok = false;
  for (FilmFormat fm : fmts) {
    FormatResult r;
    if (!detect_one_format(im, wi, cv, ci, P, fm, r)) continue;
    double key = r.score;
    if (P.format == FILM_FORMAT_AUTO) {
      key *= std::max(r.det.conf, r.auto_conf);
      // The kept reading's own width flag is not enough: on a square format both axes find the same rectangle, and the
      // kept one may be the reading whose width does not fit while the other's did.
      if (r.det.reason.find("strip_width_mismatch") != std::string::npos && !r.width_ok_any) key *= 0.7;
      if (r.det.reason.find("format_length_mismatch") != std::string::npos) key *= 0.7;
      if (!r.det.sprockets.empty()) key *= 1.15;
    }
    if (key > best_key) {
      best_key = key;
      best = std::move(r);
      ok = true;
    }
  }
  if (!ok) return false;
  out = std::move(best.det);

  // 6. The crop: the largest axis-aligned rectangle of the frame's aspect inside the tilted primary, inset and
  // aligned (x and y rounded up, the far edges down), within the image.
  {
    float p, q;
    inscribed_half(out.primary.rect, p, q);
    p *= 1.0f - 2.0f * P.crop_inset;
    q *= 1.0f - 2.0f * P.crop_inset;
    const int a = std::max(1, P.crop_align);
    auto up = [a](float v) { return (int)std::ceil(v / a) * a; };
    auto down = [a](float v) { return (int)std::floor(v / a) * a; };
    const int x0 = std::max(0, up(out.primary.rect.cx - p)), y0 = std::max(0, up(out.primary.rect.cy - q));
    const int x1 = std::min(down((float)im.width), down(out.primary.rect.cx + p));
    const int y1 = std::min(down((float)im.height), down(out.primary.rect.cy + q));
    out.crop[0] = x0;
    out.crop[1] = y0;
    out.crop[2] = std::max(0, x1 - x0);
    out.crop[3] = std::max(0, y1 - y0);
    if (out.crop[2] < 16 || out.crop[3] < 16) {
      out.ok = false;
      return false;
    }
  }
  // The base patch: the flattest candidate on the full-resolution image.
  bool any_patch = false;
  for (const FilmRect& r : best.base_patches) {
    float rgb[3], sd;
    if (!film_sample_patch(im, r, rgb, &sd)) continue;
    if (!any_patch || sd < out.base_std_d) {
      any_patch = true;
      out.base_patch = r;
      for (int c = 0; c < 3; ++c) out.base_rgb[c] = rgb[c];
      out.base_std_d = sd;
    }
  }
  if (any_patch) {
    float xy[8];
    out.base_patch.corners(xy);
    double area;
    clip_quad(xy, im.width, im.height, out.base_box, area);
  }
  out.has_base = any_patch && out.base_std_d <= 0.025f;
  out.light_clipped = ci.light_clipped;
  if (theta != 0.0f) out.reason += out.reason.empty() ? "rotated" : ",rotated";
  out.ok = true;
  return true;
}

// ====================================================================================================================
// Film base detector (see the film base detector part of negicc_core.h for the interface)
// ====================================================================================================================

namespace negicc {
namespace {

// auto_crop.py's thresholds.
constexpr float kBlackFraction = 0.002f;    // darker than this fraction of the p99.9 luminance: black (holder)
constexpr double kLightChromaGap = 0.8;     // stops of log2(R/B) between film (orange mask) and bare light
constexpr double kLightHoleArea = 0.005;    // a light part inside the scan at most this fraction: sprocket hole
constexpr double kLightOfRef = 0.65;        // bare light luminance at least this fraction of the p99.9 luminance
constexpr int kCarrierPad = 3;              // dark-carrier dilation radius (px on a 1024-px-wide work image)

// numpy's percentile (method linear, Hyndman and Fan's 1996 definition 7) of float32 values with a Python float q: the
// interpolation runs in float32.
float percentile_f32(std::vector<float>& a, double q) {
  const size_t n = a.size();
  if (n == 0) return std::nanf("");
  const double vi = (double)(n - 1) * (q / 100.0);
  size_t prev, next;
  double gamma;
  if (vi >= (double)(n - 1)) {
    prev = next = n - 1;
    gamma = vi + 1.0;  // numpy's previous index is -1 there; the two values are equal
  } else {
    prev = (size_t)std::floor(vi);
    next = prev + 1;
    gamma = vi - (double)prev;
  }
  std::nth_element(a.begin(), a.begin() + prev, a.end());
  const float lo = a[prev];
  float hi = lo;
  if (next != prev) hi = *std::min_element(a.begin() + prev + 1, a.end());
  const float diff = hi - lo;
  if (gamma >= 0.5) return hi - diff * (float)(1.0 - gamma);
  return lo + diff * (float)gamma;
}

// numpy's median of float32 values (the mean of the middle two in float32).
float median_f32(std::vector<float>& a) {
  const size_t n = a.size();
  if (n == 0) return std::nanf("");
  const size_t h = n / 2;
  std::nth_element(a.begin(), a.begin() + h, a.end());
  const float upper = a[h];
  if (n % 2) return upper;
  const float lower = *std::max_element(a.begin(), a.begin() + h);
  const float s = lower + upper;
  return (float)((double)s / 2.0);
}

// numpy's median of uint16 values (float64); NaN for none, as numpy's.
double median_u16(std::vector<uint16_t>& a) {
  const size_t n = a.size();
  if (n == 0) return std::nan("");
  const size_t h = n / 2;
  std::nth_element(a.begin(), a.begin() + h, a.end());
  const double upper = (double)a[h];
  if (n % 2) return upper;
  const double lower = (double)*std::max_element(a.begin(), a.begin() + h);
  return (lower + upper) / 2.0;
}

// OpenCV's INTER_AREA reduction of a 3-channel uint16 image (resize.cpp computeResizeAreaTab and ResizeArea_Invoker,
// float weights, rounded to uint16), reading the source rows from |src| as they are needed.
struct AreaTab {
  int di, si;
  float alpha;
};

std::vector<AreaTab> area_tab(int ssize, int dsize, int cn, double scale) {
  std::vector<AreaTab> tab;
  for (int dx = 0; dx < dsize; dx++) {
    const double fsx1 = dx * scale;
    const double fsx2 = fsx1 + scale;
    const double cell_width = std::min(scale, ssize - fsx1);
    int sx1 = (int)std::ceil(fsx1), sx2 = (int)std::floor(fsx2);
    sx2 = std::min(sx2, ssize - 1);
    sx1 = std::min(sx1, sx2);
    if (sx1 - fsx1 > 1e-3) tab.push_back({dx * cn, (sx1 - 1) * cn, (float)((sx1 - fsx1) / cell_width)});
    for (int sx = sx1; sx < sx2; sx++) tab.push_back({dx * cn, sx * cn, (float)(1.0 / cell_width)});
    if (fsx2 - sx2 > 1e-3)
      tab.push_back({dx * cn, sx2 * cn, (float)(std::min(std::min(fsx2 - sx2, 1.0), cell_width) / cell_width)});
  }
  return tab;
}

uint16_t saturate_u16(float v) {
  const long r = std::lrint(v);
  return (uint16_t)std::max(0L, std::min(65535L, r));
}

// auto_crop.downsample: the long side at most kBaseWorkSize, as float32.
std::vector<float> downsample(const RgbView& src, int& ow, int& oh) {
  const int W = src.width, H = src.height;
  const double s = std::min(1.0, kBaseWorkSize / (double)std::max(H, W));
  std::vector<uint16_t> row((size_t)W * 3);
  auto load_row = [&](int y) {
    for (int x = 0; x < W; ++x) src.sample(x, y, &row[(size_t)x * 3]);
  };
  std::vector<float> out;
  if (s >= 1.0) {
    ow = W;
    oh = H;
    out.resize((size_t)W * H * 3);
    for (int y = 0; y < H; ++y) {
      load_row(y);
      for (size_t i = 0; i < row.size(); ++i) out[(size_t)y * W * 3 + i] = (float)row[i];
    }
    return out;
  }
  ow = std::max(1, (int)std::nearbyint(W * s));
  oh = std::max(1, (int)std::nearbyint(H * s));
  const double scale_x = 1.0 / ((double)ow / W), scale_y = 1.0 / ((double)oh / H);
  const std::vector<AreaTab> xtab = area_tab(W, ow, 3, scale_x);
  const std::vector<AreaTab> ytab = area_tab(H, oh, 1, scale_y);
  const int dw = ow * 3;
  std::vector<uint16_t> dst((size_t)dw * oh);
  // The ytab entries of each output row (they are contiguous). The output rows are then made on all threads: each
  // is a sum over its own source rows only, read and added as one thread would, in the same order.
  // Measured: on a 192-thread machine a read of a 61-megapixel scan with a flat field (two work images) takes 370 ms
  // on one thread and gains up to 96 threads (about 20 ms), then loses at 192; on a Jetson Orin Nano it gains up to
  // all 6 cores (628 to 153 ms). It takes the program's thread count, as every region does (AGENTS.md, "Parallel
  // regions").
  std::vector<std::pair<size_t, size_t>> groups;
  for (size_t i = 0; i < ytab.size();) {
    size_t j = i + 1;
    while (j < ytab.size() && ytab[j].di == ytab[i].di) ++j;
    groups.push_back({i, j});
    i = j;
  }
  #pragma omp parallel
  {
    std::vector<uint16_t> trow((size_t)W * 3);
    std::vector<float> buf(dw), sum(dw);
    // The source row in trow. An output row's last source row is usually the next output row's first, and a thread's
    // output rows are consecutive, so it is kept across them and read once.
    int loaded = -1;
    #pragma omp for schedule(static)
    for (long gi = 0; gi < (long)groups.size(); ++gi) {
      for (size_t e = groups[gi].first; e < groups[gi].second; ++e) {
        const AreaTab& yt = ytab[e];
        const float beta = yt.alpha;
        if (yt.si != loaded) {
          for (int x = 0; x < W; ++x) src.sample(x, yt.si, &trow[(size_t)x * 3]);
          loaded = yt.si;
        }
        std::fill(buf.begin(), buf.end(), 0.0f);
        for (const AreaTab& xt : xtab) {
          const float alpha = xt.alpha;
          const float t0 = buf[xt.di] + trow[xt.si] * alpha;
          const float t1 = buf[xt.di + 1] + trow[xt.si + 1] * alpha;
          const float t2 = buf[xt.di + 2] + trow[xt.si + 2] * alpha;
          buf[xt.di] = t0;
          buf[xt.di + 1] = t1;
          buf[xt.di + 2] = t2;
        }
        if (e == groups[gi].first) {
          // The first output row's sum starts from 0.0f plus its first product; every later row's from its first
          // product alone. (The two differ only in the sign of a zero.)
          if (gi == 0) {
            for (int dx = 0; dx < dw; dx++) {
              sum[dx] = 0.0f;
              sum[dx] += beta * buf[dx];
            }
          } else {
            for (int dx = 0; dx < dw; dx++) sum[dx] = beta * buf[dx];
          }
        } else {
          for (int dx = 0; dx < dw; dx++) sum[dx] += beta * buf[dx];
        }
      }
      uint16_t* d = &dst[(size_t)ytab[groups[gi].first].di * dw];
      for (int dx = 0; dx < dw; dx++) d[dx] = saturate_u16(sum[dx]);
    }
  }
  out.assign(dst.begin(), dst.end());
  return out;
}

// cv2.connectedComponents (8-connected) of mask: labels (0 outside the mask) and the number of labels with 0.
int label_components(const std::vector<uint8_t>& mask, int w, int h, std::vector<int>& labels) {
  labels.assign(mask.size(), 0);
  int n = 1;
  std::vector<int> stack;
  for (int i = 0; i < w * h; ++i) {
    if (!mask[i] || labels[i]) continue;
    labels[i] = n;
    stack.push_back(i);
    while (!stack.empty()) {
      const int p = stack.back();
      stack.pop_back();
      const int px = p % w, py = p / w;
      for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
          const int qx = px + dx, qy = py + dy;
          if (qx < 0 || qy < 0 || qx >= w || qy >= h) continue;
          const int q = qy * w + qx;
          if (mask[q] && !labels[q]) {
            labels[q] = n;
            stack.push_back(q);
          }
        }
      }
    }
    ++n;
  }
  return n;
}

// The labels on the image's border, or (when given) bordering the dark carrier (lum < 0.01 * ref, widened by
// kCarrierPad * w / 1024 px across the blended edge between light and carrier, as in the frame detector above).
std::vector<uint8_t> border_labels(const std::vector<int>& labels, int w, int h, int n,
                                   const std::vector<uint8_t>* near_carrier = nullptr) {
  std::vector<uint8_t> edge(n, 0);
  for (int x = 0; x < w; ++x) edge[labels[x]] = edge[labels[(size_t)(h - 1) * w + x]] = 1;
  for (int y = 0; y < h; ++y) edge[labels[(size_t)y * w]] = edge[labels[(size_t)y * w + w - 1]] = 1;
  for (size_t i = 0; i < labels.size(); ++i)
    if (near_carrier && (*near_carrier)[i]) edge[labels[i]] = 1;
  return edge;
}

// auto_crop._light_parts: the 8-connected parts of mask that can be bare light (reaching the border or dark carrier,
// or as small as a sprocket hole) and are as bright as light through air.
std::vector<uint8_t> light_parts(const std::vector<uint8_t>& mask, const std::vector<float>& lum, double ref, int w,
                                 int h, const std::vector<uint8_t>* near_carrier = nullptr) {
  std::vector<int> labels;
  const int n = label_components(mask, w, h, labels);
  if (n <= 1) return mask;
  const std::vector<uint8_t> edge = border_labels(labels, w, h, n, near_carrier);
  std::vector<long> area(n, 0);
  std::vector<double> lum_sum(n, 0.0);
  for (size_t i = 0; i < labels.size(); ++i) {
    area[labels[i]]++;
    lum_sum[labels[i]] += (double)lum[i];
  }
  std::vector<uint8_t> keep(n, 0);
  const double hole = kLightHoleArea * (double)mask.size();
  for (int l = 1; l < n; ++l) {
    const double mean = lum_sum[l] / (double)std::max(area[l], 1L);
    keep[l] = (edge[l] || (double)area[l] <= hole) && mean >= kLightOfRef * ref;
  }
  std::vector<uint8_t> out(mask.size());
  for (size_t i = 0; i < out.size(); ++i) out[i] = keep[labels[i]];
  return out;
}

// The mask dilated by a 5x5 square: where light and film blend.
std::vector<uint8_t> grow5(const std::vector<uint8_t>& mask, int w, int h) {
  std::vector<uint8_t> grown(mask.size(), 0);
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      uint8_t any = 0;
      for (int dy = -2; dy <= 2 && !any; ++dy) {
        const int yy = y + dy;
        if (yy < 0 || yy >= h) continue;
        for (int dx = -2; dx <= 2; ++dx) {
          const int xx = x + dx;
          if (xx >= 0 && xx < w && mask[(size_t)yy * w + xx]) {
            any = 1;
            break;
          }
        }
      }
      grown[(size_t)y * w + x] = any;
    }
  }
  return grown;
}

// The parts of light (8-connected) whose median blue is above the kBasePercentile percentile of blue over the film
// outside them (not black, not within light's 5x5 growth): film transmits no more blue than its base, which its
// orange mask darkens in blue, and bare light transmits more.
std::vector<uint8_t> bluer_than_film(const std::vector<uint8_t>& light, const std::vector<float>& v,
                                     const std::vector<uint8_t>& black, int w, int h) {
  const std::vector<uint8_t> grown = grow5(light, w, h);
  std::vector<float> b_film;
  for (size_t i = 0; i < light.size(); ++i)
    if (!black[i] && !grown[i]) b_film.push_back(v[i * 3 + 2]);
  std::vector<uint8_t> out(light.size(), 0);
  if (b_film.empty()) return out;
  const float b_ref = percentile_f32(b_film, kBasePercentile);
  std::vector<int> labels;
  const int n = label_components(light, w, h, labels);
  std::vector<std::vector<float>> b_part(n);
  for (size_t i = 0; i < light.size(); ++i)
    if (labels[i]) b_part[labels[i]].push_back(v[i * 3 + 2]);
  std::vector<uint8_t> keep(n, 0);
  for (int l = 1; l < n; ++l) keep[l] = median_f32(b_part[l]) > b_ref;
  for (size_t i = 0; i < out.size(); ++i) out[i] = keep[labels[i]];
  return out;
}

void corrected(const double v[3], const double* m, double out[3]) {
  for (int i = 0; i < 3; ++i) {
    if (!m) {
      out[i] = v[i];
      continue;
    }
    const double a = v[0] * m[i * 3 + 0];
    const double b = v[1] * m[i * 3 + 1];
    const double c = v[2] * m[i * 3 + 2];
    out[i] = (a + b) + c;
  }
}

// The same samples without the view's flat field: the photosites as the sensor recorded them (pixel x, y of the view
// keeps its place), for the clip.
RgbView without_flat(const RgbView& half) {
  RgbView v = half;
  v.flat = FlatSampleArgs{};
  return v;
}

// A sample of the decode before the flat field clipped in every channel (light, step 2.).
bool clipped_all(const float* px, float clip) { return px[0] >= clip && px[1] >= clip && px[2] >= clip; }

// The share of the box's samples (before the flat field) clipped in some channel (a rebate patch, step 1.).
double clipped_share(const RgbView& sensor, const int box[4], float clip) {
  long clipped = 0;
  uint16_t px[3];
  for (int y = box[1]; y < box[1] + box[3]; ++y) {
    for (int x = box[0]; x < box[0] + box[2]; ++x) {
      sensor.sample(x, y, px);
      clipped += (px[0] >= clip || px[1] >= clip || px[2] >= clip) ? 1 : 0;
    }
  }
  return (double)clipped / std::max(1.0, (double)box[2] * box[3]);
}

// The film base read from a capture of unexposed film (film_base_from_capture), on its half-size view.

double median_of(std::vector<float>& v) {
  if (v.empty()) return 0.0;
  const size_t mid = v.size() / 2;
  std::nth_element(v.begin(), v.begin() + mid, v.end());
  double m = v[mid];
  if (v.size() % 2 == 0) {
    const float lo = *std::max_element(v.begin(), v.begin() + mid);
    m = 0.5 * (m + lo);
  }
  return m;
}

// A region of the half-size view: each channel's median, the spread of the green density and the clipped share.
struct RegionStats {
  double med[3] = {0.0, 0.0, 0.0};
  double spread = 0.0;
  double clipped = 0.0;
  size_t n = 0;
};

// view: the capture with the flat field, which the levels are read from. raw: the same mosaic without it, which the
// clipping is counted on (a photosite clips at the white level as recorded, whatever the flat field then makes of it).
RegionStats region_stats(const negicc::RgbView& view, const negicc::RgbView& raw, int x0, int y0, int w, int h,
                         float clip) {
  RegionStats st;
  // At most about 4096 samples a region, on a regular lattice.
  const int step = std::max(1, (int)std::ceil(std::sqrt((double)w * h / 4096.0)));
  std::vector<float> ch[3];
  size_t clipped = 0;
  for (int y = y0; y < y0 + h; y += step) {
    for (int x = x0; x < x0 + w; x += step) {
      uint16_t px[3], rpx[3];
      view.sample(x, y, px);
      raw.sample(x, y, rpx);
      if (rpx[0] >= clip || rpx[1] >= clip || rpx[2] >= clip) ++clipped;
      for (int c = 0; c < 3; ++c) ch[c].push_back((float)px[c]);
    }
  }
  st.n = ch[0].size();
  if (!st.n) return st;
  st.clipped = (double)clipped / (double)st.n;
  std::vector<float> green = ch[1];
  for (int c = 0; c < 3; ++c) st.med[c] = median_of(ch[c]);
  if (st.med[1] > 0.0) {
    std::vector<float> dev(green.size());
    for (size_t i = 0; i < green.size(); ++i) {
      const double g = std::max(1.0, (double)green[i]);
      dev[i] = (float)std::fabs(std::log10(g / st.med[1]));
    }
    st.spread = kMadToSigma * median_of(dev);   // the MAD as a normal standard deviation
  }
  return st;
}

// Whether a tile's colour is the film base's: its medians through the crosstalk matrix, G/R and B/R against the
// expected base's (step 3 of the capture in the film base detector part of negicc_core.h). |less_orange_only| (white
// light, whose lamp may be warmer than the profile's): only a tile less orange than the base by more than the
// tolerance is not the base's colour.
bool base_coloured(const double med[3], const double* crosstalk, const double* expected, bool less_orange_only) {
  if (!expected || !(expected[0] > 0.0) || !(expected[1] > 0.0) || !(expected[2] > 0.0)) return true;
  double v[3];
  corrected(med, crosstalk, v);
  if (!(v[0] > 0.0) || !(v[1] > 0.0) || !(v[2] > 0.0)) return false;
  const double dg = std::log10((v[1] / v[0]) / (expected[1] / expected[0]));
  const double db = std::log10((v[2] / v[0]) / (expected[2] / expected[0]));
  if (less_orange_only) return dg <= kBaseColourTol && db <= kBaseColourTol;
  return std::fabs(dg) <= kBaseColourTol && std::fabs(db) <= kBaseColourTol;
}

// The tiles of the window (x0, y0, w, h) of the half-size view: true with the base and the kept tiles' record when a
// group of at least kBaseMinTiles agrees.
bool base_from_tiles(const negicc::RgbView& view, const negicc::RgbView& raw, int x0, int y0, int w, int h, float clip,
                     const double* crosstalk, const double* expected, bool white_light, FilmBaseCapture& out) {
  struct Tile { int x, y, w, h; int i, j; RegionStats st; };
  std::vector<Tile> tiles;
  // Square tiles, kBaseTileGrid along the longer side and never under 8 pixels, so that a rebate strip beside a
  // picture, far narrower than the frame, holds whole tiles.
  const int side = std::max(8, std::max(w, h) / kBaseTileGrid);
  const int gx = std::max(1, w / side), gy = std::max(1, h / side);
  for (int j = 0; j < gy; ++j) {
    for (int i = 0; i < gx; ++i) {
      Tile t;
      t.x = x0 + (int)((long long)w * i / gx);
      t.y = y0 + (int)((long long)h * j / gy);
      t.w = x0 + (int)((long long)w * (i + 1) / gx) - t.x;
      t.h = y0 + (int)((long long)h * (j + 1) / gy) - t.y;
      t.i = i;
      t.j = j;
      if (t.w < 4 || t.h < 4) continue;
      tiles.push_back(t);
    }
  }
  #pragma omp parallel for schedule(dynamic, 16)
  for (size_t k = 0; k < tiles.size(); ++k) {
    tiles[k].st = region_stats(view, raw, tiles[k].x, tiles[k].y, tiles[k].w, tiles[k].h, clip);
  }
  // The tiles that must agree: kBaseMinTiles, and at least one tile in kBaseMinShare of them.
  const int min_tiles = std::max(kBaseMinTiles, (int)(tiles.size() / kBaseMinShare));
  out.tiles_total = (int)tiles.size();
  out.tiles_kept = 0;
  // Unclipped tiles with light in every channel; then the smooth ones among them, by the median tile's spread.
  std::vector<const Tile*> lit;
  std::vector<float> spreads;
  for (const Tile& t : tiles) {
    if (t.st.n && t.st.clipped <= negicc::kBaseClipFraction && t.st.med[0] > 0.0 && t.st.med[1] > 0.0 &&
        t.st.med[2] > 0.0) {
      lit.push_back(&t);
      spreads.push_back((float)t.st.spread);
    }
  }
  if ((int)lit.size() < min_tiles) return false;
  const double spread_limit = std::max(kBaseTileMaxSpread, kBaseSpreadFactor * median_of(spreads));
  std::vector<const Tile*> smooth;
  for (const Tile* t : lit) {
    if (t->st.spread <= spread_limit && base_coloured(t->st.med, crosstalk, expected, white_light)) {
      smooth.push_back(t);
    }
  }
  if ((int)smooth.size() < min_tiles) return false;
  // The brightest group: from the brightest tile down, the first with kBaseMinTiles tiles within the margin of it.
  std::sort(smooth.begin(), smooth.end(), [](const Tile* a, const Tile* b) { return a->st.med[1] > b->st.med[1]; });
  std::vector<const Tile*> kept;
  for (size_t i = 0; i < smooth.size() && kept.empty(); ++i) {
    const double ref = smooth[i]->st.med[1];
    std::vector<const Tile*> group;
    for (const Tile* t : smooth) {
      if (std::fabs(std::log10(t->st.med[1] / ref)) <= kBaseTileMargin) group.push_back(t);
    }
    if ((int)group.size() >= min_tiles) kept = group;
  }
  if (kept.empty()) return false;
  // The group was found from its brightest tile; it is taken again around its own median, so that the base is the
  // level of that film and not of its brighter half.
  {
    std::vector<float> greens;
    for (const Tile* t : kept) greens.push_back((float)t->st.med[1]);
    const double ref = median_of(greens);
    std::vector<const Tile*> group;
    for (const Tile* t : smooth) {
      if (std::fabs(std::log10(t->st.med[1] / ref)) <= kBaseTileMargin) group.push_back(t);
    }
    if ((int)group.size() >= min_tiles) kept = group;
  }
  // Film at the base's level can lie in several places (the rebate on either side of a picture, an unexposed shadow
  // in it); the largest piece of touching tiles is one stretch of film under one part of the light, and is taken
  // alone when it is large enough.
  {
    std::vector<int> label((size_t)gx * gy, -1);
    for (const Tile* t : kept) label[(size_t)t->j * gx + t->i] = 0;
    int pieces = 0, best = 0, best_n = 0;
    std::vector<int> stack;
    for (const Tile* t : kept) {
      const int start = t->j * gx + t->i;
      if (label[start] != 0) continue;
      const int id = ++pieces;
      int n = 0;
      label[start] = id;
      stack.push_back(start);
      while (!stack.empty()) {
        const int at = stack.back();
        stack.pop_back();
        ++n;
        const int ai = at % gx, aj = at / gx;
        const int next[4][2] = {{ai - 1, aj}, {ai + 1, aj}, {ai, aj - 1}, {ai, aj + 1}};
        for (const auto& nb : next) {
          if (nb[0] < 0 || nb[0] >= gx || nb[1] < 0 || nb[1] >= gy) continue;
          const int q = nb[1] * gx + nb[0];
          if (label[q] == 0) {
            label[q] = id;
            stack.push_back(q);
          }
        }
      }
      if (n > best_n) {
        best_n = n;
        best = id;
      }
    }
    if (pieces > 1 && best_n >= min_tiles) {
      std::vector<const Tile*> piece;
      for (const Tile* t : kept) {
        if (label[(size_t)t->j * gx + t->i] == best) piece.push_back(t);
      }
      kept = piece;
    }
  }
  std::vector<float> ch[3];
  int bx0 = kept[0]->x, by0 = kept[0]->y, bx1 = bx0, by1 = by0;
  double lo = 1e30, hi = -1e30;
  for (const Tile* t : kept) {
    for (int c = 0; c < 3; ++c) ch[c].push_back((float)t->st.med[c]);
    bx0 = std::min(bx0, t->x);
    by0 = std::min(by0, t->y);
    bx1 = std::max(bx1, t->x + t->w);
    by1 = std::max(by1, t->y + t->h);
    const double d = -std::log10(t->st.med[1]);
    lo = std::min(lo, d);
    hi = std::max(hi, d);
  }
  for (int c = 0; c < 3; ++c) out.decode_rgb[c] = median_of(ch[c]);
  out.kept_tiles.clear();
  for (const Tile* t : kept) out.kept_tiles.push_back({t->x, t->y, t->w, t->h});
  out.tiles_kept = (int)kept.size();
  out.spread_density = hi - lo;
  out.roi[0] = bx0 * 2;
  out.roi[1] = by0 * 2;
  out.roi[2] = (bx1 - bx0) * 2;
  out.roi[3] = (by1 - by0) * 2;
  return true;
}

}  // namespace

// sensor_half (when given): the same pixels as the sensor recorded them, which the clip is read on in place of half's
// samples without its flat field; on a white-light decode (a capture's) bare light is then also what the sensor
// clipped there in all three channels.
static void thinnest_film_base_impl(const RgbView& half, bool white_light, float white, float out[3],
                                    bool* at_clip = nullptr, const RgbView* sensor_half = nullptr) {
  if (!half.valid()) {  // no image to read (a size not positive, or a channel without samples): no film
    out[0] = out[1] = out[2] = 0.0f;
    if (at_clip) *at_clip = false;
    return;
  }
  int w = 0, h = 0;
  std::vector<float> v = downsample(half, w, h);
  const size_t n = (size_t)w * h;
  // Sensor units (TriLED): the clip is read on the work image of the samples before the flat field, which divides
  // each pixel by its own gain. A white-light capture reads it on the mosaic as recorded (sensor_half).
  std::vector<float> sensor;
  if (sensor_half) {
    int sw = 0, sh = 0;
    sensor = downsample(*sensor_half, sw, sh);
  } else if (!white_light && half.flat.gain) {
    int sw = 0, sh = 0;
    sensor = downsample(without_flat(half), sw, sh);
  }
  const float clip = kSensorClip * white;
  const float* sv = white_light && !sensor_half ? nullptr : (sensor.empty() ? v.data() : sensor.data());
  for (float& x : v) x = std::max(x, 1.0f);
  std::vector<float> lum(n);
  for (size_t i = 0; i < n; ++i) {
    const float s = (v[i * 3] + v[i * 3 + 1]) + v[i * 3 + 2];
    lum[i] = (float)((double)s / 3.0);
  }
  std::vector<float> tmp(lum);
  const double ref = (double)percentile_f32(tmp, 99.9);
  const float black_level = (float)(kBlackFraction * ref);
  std::vector<uint8_t> near_carrier;
  const std::vector<uint8_t>* carrier = nullptr;
  if (white_light) {
    // On a white-light scan, bare light seen through a holder's aperture borders the dark carrier rather than the image
    // border. Keep only dark components (lum < 0.01 * ref) that reach the image border, hold black holder pixels, and
    // cover >= 1% of the work image before dilating by kCarrierPad * w / 1024 px, so dense interior picture highlights
    // on a pre-cropped scan are not mistaken for a carrier.
    std::vector<uint8_t> dark(n, 0);
    const float dark_level = (float)(0.01 * ref);
    bool any_black = false;
    for (size_t i = 0; i < n; ++i) {
      dark[i] = lum[i] < dark_level;
      any_black |= lum[i] < black_level;
    }
    if (any_black) {
      std::vector<int> dlabels;
      const int nd = label_components(dark, w, h, dlabels);
      if (nd > 1) {
        const std::vector<uint8_t> dedge = border_labels(dlabels, w, h, nd);
        std::vector<long> darea(nd, 0);
        std::vector<uint8_t> has_blk(nd, 0);
        for (size_t i = 0; i < n; ++i) {
          darea[dlabels[i]]++;
          if (lum[i] < black_level) has_blk[dlabels[i]] = 1;
        }
        std::vector<uint8_t> dkeep(nd, 0);
        bool any_carrier = false;
        for (int l = 1; l < nd; ++l) {
          if (dedge[l] && has_blk[l] && (double)darea[l] >= 0.01 * (double)n) {
            dkeep[l] = 1;
            any_carrier = true;
          }
        }
        if (any_carrier) {
          near_carrier.resize(n);
          for (size_t i = 0; i < n; ++i) near_carrier[i] = dkeep[dlabels[i]];
          dilate(near_carrier, w, h, std::max(1, (kCarrierPad * w + 512) / 1024));
          carrier = &near_carrier;
        }
      }
    }
  }
  std::vector<uint8_t> black(n), light(n);
  for (size_t i = 0; i < n; ++i) black[i] = lum[i] < black_level;
  if (!white_light) {
    // Sensor units: bare light is what the sensor clipped in all three channels (the file comment, 2.), in parts that
    // can be bare light.
    bool any_light = false;
    for (size_t i = 0; i < n; ++i) {
      light[i] = white > 0.0f && clipped_all(&sv[i * 3], clip);
      any_light |= light[i] != 0;
    }
    if (any_light) light = light_parts(light, lum, ref, w, h, carrier);
  } else {
    // A white-light decode is in 16-bit linear Rec.2020 (white-balanced by pre_mul, so orange film routinely exceeds a
    // 14-bit sensor's clip in Red). As in detect_film_frame, a channel is clipped when its work-image maxima sit at a
    // plateau (>= 0.05% of pixels within 0.5% of the channel maximum, at >= 13000, about 20% of 65535). A flat stretch
    // of film can form that plateau too, so a clipped part is light only when it is bluer than the film
    // (bluer_than_film).
    float clip_c[3];
    for (int c = 0; c < 3; ++c) {
      float mx = 0.0f;
      for (size_t i = 0; i < n; ++i) mx = std::max(mx, v[i * 3 + c]);
      size_t cnt = 0;
      for (size_t i = 0; i < n; ++i) cnt += v[i * 3 + c] >= 0.995f * mx;
      const bool plateau = cnt >= std::max<size_t>(4, n / 2000) && mx >= 13000.0f;
      clip_c[c] = plateau ? 0.98f * mx : 65000.0f;
    }
    bool any_light = false;
    for (size_t i = 0; i < n; ++i) {
      light[i] = v[i * 3] >= clip_c[0] || v[i * 3 + 1] >= clip_c[1] || v[i * 3 + 2] >= clip_c[2];
      any_light |= light[i] != 0;
    }
    if (any_light) {
      light = light_parts(light, lum, ref, w, h, carrier);
      light = bluer_than_film(light, v, black, w, h);
      // Bare light partly clipped: its unclipped parts connected to the clipped ones, reaching the border or carrier.
      const float light_level = (float)(kLightOfRef * ref);
      std::vector<uint8_t> unclipped(n);
      for (size_t i = 0; i < n; ++i) unclipped[i] = lum[i] >= light_level && !black[i];
      std::vector<int> labels;
      const int nl = label_components(unclipped, w, h, labels);
      if (nl > 1) {
        const std::vector<uint8_t> edge = border_labels(labels, w, h, nl, carrier);
        std::vector<uint8_t> keep(nl, 0);
        for (size_t i = 0; i < n; ++i)
          if (light[i]) keep[labels[i]] = 1;
        for (int l = 0; l < nl; ++l) keep[l] = keep[l] && edge[l];
        keep[0] = 0;
        for (size_t i = 0; i < n; ++i) light[i] |= keep[labels[i]];
      }
    }
    std::vector<float> q(n);
    for (size_t i = 0; i < n; ++i) q[i] = std::log2(v[i * 3] / v[i * 3 + 2]);
    // Bare light that did not clip: on the border, the holder's aperture or the sprocket holes. When the film is
    // strongly orange, mask connected components of neutral bright pixels (reaching the border or holder, or
    // hole-sized) whose blue channel exceeds the orange film's 99.5th percentile.
    std::vector<float> q_cand;
    for (size_t i = 0; i < n; ++i)
      if (!black[i] && !light[i]) q_cand.push_back(q[i]);
    if (q_cand.size() > 64) {
      const float q_med = median_f32(q_cand);
      if (q_med >= 1.2f) {
        const float q_cut = std::min(1.0f, q_med - (float)kLightChromaGap);
        std::vector<float> b_orange, lum_orange;
        for (size_t i = 0; i < n; ++i) {
          if (!black[i] && !light[i] && q[i] >= q_cut) {
            b_orange.push_back(v[i * 3 + 2]);
            lum_orange.push_back(lum[i]);
          }
        }
        if (b_orange.size() > 64) {
          const float b_ref = percentile_f32(b_orange, kBasePercentile);
          const double ref_orange = (double)percentile_f32(lum_orange, 99.9);
          std::vector<uint8_t> neutral(n, 0);
          bool any_neutral = false;
          for (size_t i = 0; i < n; ++i) {
            if (!black[i] && !light[i] && q[i] < q_cut && v[i * 3 + 2] > b_ref) {
              neutral[i] = 1;
              any_neutral = true;
            }
          }
          if (any_neutral) {
            const std::vector<uint8_t> parts = light_parts(neutral, lum, ref_orange, w, h, carrier);
            for (size_t i = 0; i < n; ++i) light[i] |= parts[i];
          }
        }
      }
    }
    // A capture's: also what the sensor clipped in all three channels, as in sensor units.
    if (sv && white > 0.0f) {
      std::vector<uint8_t> clipped(n, 0);
      bool any_clipped = false;
      for (size_t i = 0; i < n; ++i) {
        clipped[i] = clipped_all(&sv[i * 3], clip);
        any_clipped |= clipped[i] != 0;
      }
      if (any_clipped) {
        clipped = light_parts(clipped, lum, ref, w, h, carrier);
        for (size_t i = 0; i < n; ++i) light[i] |= clipped[i];
      }
    }
  }
  // Pixels where light and film blend count as light.
  std::vector<uint8_t> grown = grow5(light, w, h);
  for (size_t i = 0; i < n; ++i) grown[i] = grown[i] && !black[i];
  std::vector<uint8_t> film(n);
  size_t n_film = 0;
  for (size_t i = 0; i < n; ++i) n_film += (film[i] = !black[i] && !grown[i]);
  if (n_film < 16)
    for (size_t i = 0; i < n; ++i) film[i] = !black[i];
  for (int c = 0; c < 3; ++c) {
    tmp.clear();
    for (size_t i = 0; i < n; ++i)
      if (film[i]) tmp.push_back(v[i * 3 + c]);
    out[c] = tmp.empty() ? 0.0f : percentile_f32(tmp, kBasePercentile);
  }
  // Sensor units: whether the thinnest film, read on the same pixels before the flat field, is at the clip in a channel
  // (more than 100 - kBasePercentile % of the film clipped there): a base read from it is the clip, not the base.
  if (at_clip) {
    *at_clip = false;
    for (int c = 0; c < 3 && sv && white > 0.0f && !*at_clip; ++c) {
      tmp.clear();
      for (size_t i = 0; i < n; ++i)
        if (film[i]) tmp.push_back(sv[i * 3 + c]);
      *at_clip = !tmp.empty() && percentile_f32(tmp, kBasePercentile) >= clip;
    }
  }
}

void thinnest_film_base(const RgbView& half, float white, float out[3], bool* at_clip) {
  thinnest_film_base_impl(half, false, white, out, at_clip);
}

void thinnest_white_light_capture_film_base(const RgbView& half, const RgbView& recorded, float white, float out[3],
                                            bool* at_clip) {
  // Two views of the same half-size pixels: else no film, as thinnest_film_base reads none from a view not valid().
  if (!half.valid() || !recorded.valid() || recorded.width != half.width || recorded.height != half.height) {
    out[0] = out[1] = out[2] = 0.0f;
    if (at_clip) *at_clip = false;
    return;
  }
  thinnest_film_base_impl(half, true, white, out, at_clip, &recorded);
}

// Appends a reason to a comma-separated list (no comma before the first).
static void add_reason(std::string& reason, const char* why) {
  if (!reason.empty()) reason += ',';
  reason += why;
}

// Whether the three values of a base, read through the crosstalk matrix, are finite (a matrix whose products overflow
// gives no base).
static bool finite3(const double v[3]) { return std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]); }

bool detect_film_base(const RgbView& half, const FrameDetection* det, int sensor_w, int sensor_h,
                      const double* crosstalk, float white, FilmBaseDetection& out) {
  out = FilmBaseDetection{};
  if (!half.valid()) return false;  // no image to read
  const int W = half.width, H = half.height;
  bool has_box = false;
  int box[4] = {0, 0, 0, 0};
  if (det) {
    out.has_detector = true;
    out.reason = det->reason;
    out.std_d = det->base_std_d;
    out.frame_conf = det->conf;
    out.light_clipped = det->light_clipped;
    // A failed or unconfident detection (where neg_process takes the whole image instead of its frame) does not place
    // its patch: on a frame it did not find, the patch may lie on picture.
    if (det->ok && det->has_base && det->conf < kBaseMinFrameConf) add_reason(out.reason, "frame_conf_low");
    if (det->ok && det->has_base && det->conf >= kBaseMinFrameConf && sensor_w > 0 && sensor_h > 0) {
      const double sx = W / (double)sensor_w, sy = H / (double)sensor_h;
      if (std::fabs(sx - sy) > 0.02 * std::max(sx, sy)) {
        add_reason(out.reason, "decode_not_sensor_aligned");  // the decode is not the sensor's area scaled (turned)
      } else {
        const int x = det->base_box[0], y = det->base_box[1], w = det->base_box[2], h = det->base_box[3];
        const double x0 = x + kBasePatchInset * w, x1 = x + (1.0 - kBasePatchInset) * w;
        const double y0 = y + kBasePatchInset * h, y1 = y + (1.0 - kBasePatchInset) * h;
        // Each edge is held within the decode before it becomes an int (a box far outside it, as only a detection the
        // detector did not make can give, would not fit an int); a box that leaves the decode comes out empty below.
        auto edge = [](double v, int n) { return (int)std::min(std::max(v, 0.0), (double)n); };
        const int b[4] = {edge(std::ceil(x0 * sx), W), edge(std::ceil(y0 * sy), H), edge(std::floor(x1 * sx), W),
                          edge(std::floor(y1 * sy), H)};
        if (b[2] <= b[0] || b[3] <= b[1] || (long)(b[2] - b[0]) * (b[3] - b[1]) < kBaseMinSamples) {
          add_reason(out.reason, "patch_too_small");
        } else {
          has_box = true;
          box[0] = b[0];
          box[1] = b[1];
          box[2] = b[2] - b[0];
          box[3] = b[3] - b[1];
        }
      }
    }
  }
  const bool white_light = crosstalk == nullptr;
  thinnest_film_base_impl(half, white_light, white, out.thinnest, &out.thinnest_clipped);
  if (out.thinnest_clipped) add_reason(out.reason, "thinnest_clipped");
  const double thinnest[3] = {out.thinnest[0], out.thinnest[1], out.thinnest[2]};
  // A patch the sensor clipped reads the clip, not the base (sensor units only: a white-light decode has no white).
  if (has_box && !white_light && white > 0.0f &&
      clipped_share(without_flat(half), box, kSensorClip * white) > kBaseClipFraction) {
    has_box = false;
    out.rebate_clipped = true;
    add_reason(out.reason, "rebate_clipped");
  }
  if (has_box) {
    std::vector<uint16_t> ch[3];
    for (auto& c : ch) c.reserve((size_t)box[2] * box[3]);
    uint16_t px[3];
    for (int y = box[1]; y < box[1] + box[3]; ++y) {
      for (int x = box[0]; x < box[0] + box[2]; ++x) {
        half.sample(x, y, px);
        for (int c = 0; c < 3; ++c) ch[c].push_back(px[c]);
      }
    }
    double dec[3], rgb[3];
    for (int c = 0; c < 3; ++c) dec[c] = median_u16(ch[c]);
    corrected(dec, crosstalk, rgb);
    double outshone = -INFINITY;
    for (int c = 0; c < 3; ++c) outshone = std::max(outshone, std::log2(thinnest[c] / std::max(dec[c], 1.0)));
    out.has_outshone = true;
    out.thinnest_over_patch_stops = outshone;
    if (std::min({dec[0], dec[1], dec[2]}) > 0 && std::min({rgb[0], rgb[1], rgb[2]}) > 0 && finite3(rgb) &&
        outshone <= kRebateMargin) {
      out.found = true;
      out.source = kFilmBaseSourceRebate;
      std::copy(dec, dec + 3, out.decode_rgb);
      std::copy(rgb, rgb + 3, out.rgb);
      out.has_box = true;
      std::copy(box, box + 4, out.box);
      return true;
    }
  }
  double rgb[3];
  corrected(thinnest, crosstalk, rgb);
  if (std::min({thinnest[0], thinnest[1], thinnest[2]}) <= 1.0 || std::min({rgb[0], rgb[1], rgb[2]}) <= 0 ||
      !finite3(rgb)) {
    return false;
  }
  out.found = true;
  out.source = kFilmBaseSourceStatistics;
  std::copy(thinnest, thinnest + 3, out.decode_rgb);
  std::copy(rgb, rgb + 3, out.rgb);
  return true;
}

bool film_base_from_capture(const RgbView& view, const RgbView& raw_view, int src_w, int src_h, float white_level,
                            const int* roi, const double* crosstalk, const double* expected_base,
                            const std::string& path, FilmBaseCapture& out, std::string& err, bool white_light) {
  out = FilmBaseCapture{};
  // Two views of the same half-size pixels, a sensor whose half-size decode (2x2 photosites to a pixel) they hold, and
  // a white level to count the clipping at.
  if (!view.valid() || !raw_view.valid() || raw_view.width != view.width || raw_view.height != view.height) {
    err = "the film base capture " + path + " has no half-size view to read (or its two views differ in size)";
    return false;
  }
  if (src_w < 2 || src_h < 2 || src_w / 2 > view.width || src_h / 2 > view.height) {
    err = "the film base capture " + path + " (" + std::to_string(src_w) + "x" + std::to_string(src_h) +
          ") does not fit its half-size view (" + std::to_string(view.width) + "x" + std::to_string(view.height) + ")";
    return false;
  }
  if (!std::isfinite(white_level) || !(white_level > 0.0f)) {
    err = "the film base capture " + path + " has no white level to count its clipping at";
    return false;
  }
  const int half_w = src_w / 2, half_h = src_h / 2;
  const float clip = negicc::kSensorClip * white_level;

  if (roi) {
    if (roi[0] < 0 || roi[1] < 0 || roi[2] <= 0 || roi[3] <= 0 || (long long)roi[0] + roi[2] > src_w ||
        (long long)roi[1] + roi[3] > src_h) {
      err = "the film base region " + std::to_string(roi[0]) + "," + std::to_string(roi[1]) + "," +
            std::to_string(roi[2]) + "," + std::to_string(roi[3]) + " is off the capture's sensor (" +
            std::to_string(src_w) + "x" + std::to_string(src_h) + ")";
      return false;
    }
    // The half-size pixels (2x2 photosites) the region touches. An odd sensor's last column or row is in none.
    const int hx = roi[0] / 2, hy = roi[1] / 2;
    if (hx >= half_w || hy >= half_h) {
      err = "the film base region " + std::to_string(roi[0]) + "," + std::to_string(roi[1]) + "," +
            std::to_string(roi[2]) + "," + std::to_string(roi[3]) + " lies on the capture's last column or row (" +
            std::to_string(src_w) + "x" + std::to_string(src_h) + "), which the half-size decode (2x2 photosites "
            "to a pixel) does not hold";
      return false;
    }
    const int hw = std::max(1, std::min(half_w - hx, (roi[0] + roi[2] + 1) / 2 - hx));
    const int hh = std::max(1, std::min(half_h - hy, (roi[1] + roi[3] + 1) / 2 - hy));
    const RegionStats st = region_stats(view, raw_view, hx, hy, hw, hh, clip);
    if (!st.n || st.med[0] <= 0.0 || st.med[1] <= 0.0 || st.med[2] <= 0.0) {
      err = "the film base region of " + path + " holds no light";
      return false;
    }
    if (st.clipped > negicc::kBaseClipFraction) {
      err = "the film base region of " + path + " is clipped (" + std::to_string(100.0 * st.clipped) +
            "% of its pixels): capture the film base at a shorter exposure";
      return false;
    }
    for (int c = 0; c < 3; ++c) out.decode_rgb[c] = st.med[c];
    for (int k = 0; k < 4; ++k) out.roi[k] = roi[k];
    out.roi_source = "given";
    out.spread_density = st.spread;
    if (st.spread > kBaseTileMaxSpread) {
      log_warn("the film base region of %s is not smooth (green density spread %.4f)\n", path.c_str(), st.spread);
    }
  } else if (base_from_tiles(view, raw_view, 0, 0, half_w, half_h, clip, crosstalk, expected_base, white_light, out)) {
    out.roi_source = "tiles";
  } else {
    // The thinnest film on the capture, as a scan's base is read when it shows no rebate (on white light with the
    // sensor's clipped light masked too); on the mosaic as recorded (raw_view: the same pixels before the flat field)
    // it must not be clipped. The tiles' count is not this reading's: a refusal leaves out as it was on entry.
    float thin[3] = {0.0f, 0.0f, 0.0f};
    bool thin_clipped = false;
    thinnest_film_base_impl(view, white_light, white_level, thin, &thin_clipped, &raw_view);
    if (!(thin[0] > 1.0f) || !(thin[1] > 1.0f) || !(thin[2] > 1.0f)) {
      out = FilmBaseCapture{};
      err = "no usable film base on " + path + " (no smooth film)";
      return false;
    }
    if (thin_clipped) {
      out = FilmBaseCapture{};
      err = "the film base capture " + path + " is clipped: capture the film base at a shorter exposure";
      return false;
    }
    log_warn("the film base capture %s has no smooth region; its thinnest film is taken\n", path.c_str());
    for (int c = 0; c < 3; ++c) out.decode_rgb[c] = thin[c];
    out.roi[0] = out.roi[1] = 0;
    out.roi[2] = src_w;
    out.roi[3] = src_h;
    out.roi_source = "statistics";
    out.tiles_kept = 0;
    out.tiles_total = 0;
  }
  return true;
}

bool film_base_over_tiles(const RgbView& view, const RgbView& raw_view, float white_level,
                          const std::vector<std::array<int, 4>>& tiles, const std::string& path, double decode_rgb[3],
                          std::string& err) {
  decode_rgb[0] = decode_rgb[1] = decode_rgb[2] = 0.0;
  // As film_base_from_capture: two views of the same half-size pixels, a white level to count the clipping at, and
  // each tile a rectangle of positive size within the views.
  if (!view.valid() || !raw_view.valid() || raw_view.width != view.width || raw_view.height != view.height) {
    err = "the film base capture " + path + " has no half-size view to read (or its two views differ in size)";
    return false;
  }
  if (!std::isfinite(white_level) || !(white_level > 0.0f)) {
    err = "the film base capture " + path + " has no white level to count its clipping at";
    return false;
  }
  for (const auto& t : tiles) {
    if (t[0] < 0 || t[1] < 0 || t[2] <= 0 || t[3] <= 0 || (long long)t[0] + t[2] > view.width ||
        (long long)t[1] + t[3] > view.height) {
      err = "the film base tile " + std::to_string(t[0]) + "," + std::to_string(t[1]) + "," + std::to_string(t[2]) +
            "," + std::to_string(t[3]) + " of " + path + " is off the capture's half-size view (" +
            std::to_string(view.width) + "x" + std::to_string(view.height) + ")";
      return false;
    }
  }
  const float clip = negicc::kSensorClip * white_level;
  std::vector<float> ch[3];
  for (const auto& t : tiles) {
    const RegionStats st = region_stats(view, raw_view, t[0], t[1], t[2], t[3], clip);
    if (!st.n || st.med[0] <= 0.0 || st.med[1] <= 0.0 || st.med[2] <= 0.0) {
      err = "the film base tiles of " + path + " hold no light";
      return false;
    }
    if (st.clipped > negicc::kBaseClipFraction) {
      err = "the film base tiles of " + path + " are clipped: capture the film base at a shorter exposure";
      return false;
    }
    for (int c = 0; c < 3; ++c) ch[c].push_back((float)st.med[c]);
  }
  if (ch[0].empty()) {
    err = "no film base tiles on " + path;
    return false;
  }
  for (int c = 0; c < 3; ++c) decode_rgb[c] = median_of(ch[c]);
  return true;
}

}  // namespace negicc
