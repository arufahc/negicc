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

// The film base detector (see film_base.h for the interface).

#include "preprocess/film_base.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "common.h"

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
// expected base's (step 3 of the capture in the film base detector part of negicc.h). |less_orange_only| (white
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
    err = "the film base capture " + control_escaped(path) +
          " has no half-size view to read (or its two views differ in size)";
    return false;
  }
  if (src_w < 2 || src_h < 2 || src_w / 2 > view.width || src_h / 2 > view.height) {
    err = "the film base capture " + control_escaped(path) + " (" + std::to_string(src_w) + "x" +
          std::to_string(src_h) + ") does not fit its half-size view (" + std::to_string(view.width) + "x" +
          std::to_string(view.height) + ")";
    return false;
  }
  if (!std::isfinite(white_level) || !(white_level > 0.0f)) {
    err = "the film base capture " + control_escaped(path) + " has no white level to count its clipping at";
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
      err = "the film base region of " + control_escaped(path) + " holds no light";
      return false;
    }
    if (st.clipped > negicc::kBaseClipFraction) {
      err = "the film base region of " + control_escaped(path) + " is clipped (" + std::to_string(100.0 * st.clipped) +
            "% of its pixels): capture the film base at a shorter exposure";
      return false;
    }
    for (int c = 0; c < 3; ++c) out.decode_rgb[c] = st.med[c];
    for (int k = 0; k < 4; ++k) out.roi[k] = roi[k];
    out.roi_source = "given";
    out.spread_density = st.spread;
    if (st.spread > kBaseTileMaxSpread) {
      log_warn("the film base region of %s is not smooth (green density spread %.4f)\n", control_escaped(path).c_str(),
               st.spread);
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
      err = "no usable film base on " + control_escaped(path) + " (no smooth film)";
      return false;
    }
    if (thin_clipped) {
      out = FilmBaseCapture{};
      err = "the film base capture " + control_escaped(path) +
            " is clipped: capture the film base at a shorter exposure";
      return false;
    }
    log_warn("the film base capture %s has no smooth region; its thinnest film is taken\n",
             control_escaped(path).c_str());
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
    err = "the film base capture " + control_escaped(path) +
          " has no half-size view to read (or its two views differ in size)";
    return false;
  }
  if (!std::isfinite(white_level) || !(white_level > 0.0f)) {
    err = "the film base capture " + control_escaped(path) + " has no white level to count its clipping at";
    return false;
  }
  for (const auto& t : tiles) {
    if (t[0] < 0 || t[1] < 0 || t[2] <= 0 || t[3] <= 0 || (long long)t[0] + t[2] > view.width ||
        (long long)t[1] + t[3] > view.height) {
      err = "the film base tile " + std::to_string(t[0]) + "," + std::to_string(t[1]) + "," + std::to_string(t[2]) +
            "," + std::to_string(t[3]) + " of " + control_escaped(path) + " is off the capture's half-size view (" +
            std::to_string(view.width) + "x" + std::to_string(view.height) + ")";
      return false;
    }
  }
  const float clip = negicc::kSensorClip * white_level;
  std::vector<float> ch[3];
  for (const auto& t : tiles) {
    const RegionStats st = region_stats(view, raw_view, t[0], t[1], t[2], t[3], clip);
    if (!st.n || st.med[0] <= 0.0 || st.med[1] <= 0.0 || st.med[2] <= 0.0) {
      err = "the film base tiles of " + control_escaped(path) + " hold no light";
      return false;
    }
    if (st.clipped > negicc::kBaseClipFraction) {
      err = "the film base tiles of " + control_escaped(path) +
            " are clipped: capture the film base at a shorter exposure";
      return false;
    }
    for (int c = 0; c < 3; ++c) ch[c].push_back((float)st.med[c]);
  }
  if (ch[0].empty()) {
    err = "no film base tiles on " + control_escaped(path);
    return false;
  }
  for (int c = 0; c < 3; ++c) decode_rgb[c] = median_of(ch[c]);
  return true;
}

bool rgb_rebate_detection_trusted(const FrameDetection& det) {
  return det.ok && det.has_base && det.has_hard_bound && det.primary.complete && det.conf >= kBaseMinFrameConf &&
         det.reason.find("weak_transverse_edges") == std::string::npos;
}

UncalibratedRgbInfo classify_uncalibrated_rgb(const std::string& input_source, const FilmBaseDetection& film_base,
                                              const int bundle_film_base_rgb[3]) {
  UncalibratedRgbInfo u;
  if (!film_base.found || !bundle_film_base_rgb) return u;
  if (!(bundle_film_base_rgb[0] > 0 && bundle_film_base_rgb[1] > 0 && bundle_film_base_rgb[2] > 0)) return u;
  const double bundle_rg = static_cast<double>(bundle_film_base_rgb[0]) / static_cast<double>(bundle_film_base_rgb[1]);
  const double bundle_bg = static_cast<double>(bundle_film_base_rgb[2]) / static_cast<double>(bundle_film_base_rgb[1]);
  const double bundle_rb = static_cast<double>(bundle_film_base_rgb[0]) / static_cast<double>(bundle_film_base_rgb[2]);
  // Built-in D65 C-41 orange-mask bundles have R/B in 2.73..3.36; skip neutral/B&W bundles.
  if (!(bundle_rb > 2.0)) return u;
  const double* fb = film_base.rgb;
  if (!(fb[0] > 0.0 && fb[1] > 0.0 && fb[2] > 0.0)) return u;
  const double base_rg = fb[0] / fb[1];
  const double base_bg = fb[2] / fb[1];
  const double base_rb = fb[0] / fb[2];
  // Geometric midpoint between neutral (1.0) and the lowest built-in D65 orange mask (2.73) is ~1.65;
  // 1.6 catches pre-neutralized 1.0..1.3 bases while staying well below physical orange masks.
  constexpr double kPreNeutralizedMaxRB = 1.6;
  const bool untagged = (input_source == "tiff:linear");
  const bool pre_neut = (base_rb < kPreNeutralizedMaxRB);
  if (!untagged && !pre_neut) return u;
  u.active = true;
  u.untagged_linear = untagged;
  u.pre_neutralized = pre_neut;
  u.no_rebate = (film_base.source != kFilmBaseSourceRebate);
  u.base_rg = base_rg;
  u.base_bg = base_bg;
  u.base_rb = base_rb;
  u.bundle_rg = bundle_rg;
  u.bundle_bg = bundle_bg;
  u.bundle_rb = bundle_rb;
  return u;
}

RgbSpanPrecondition estimate_rgb_span_precondition(const RgbView& frame, const double film_base_rgb[3],
                                                   const double ref_ratio[3]) {
  RgbSpanPrecondition p;
  if (!frame.valid() || !film_base_rgb || !ref_ratio) return p;
  for (int c = 0; c < 3; ++c) {
    if (!std::isfinite(film_base_rgb[c]) || !(film_base_rgb[c] > 1.0) || !std::isfinite(ref_ratio[c]) ||
        !(ref_ratio[c] > 0.0)) {
      return p;
    }
    p.film_base_rgb[c] = film_base_rgb[c];
    p.ref_ratio[c] = ref_ratio[c];
  }
  // Exact 65536-bin integer histograms over the inner 90% crop (5% inset per side): O(N), zero sampling jitter,
  // rotation/flip invariant, and identical across thread counts.
  const int x0 = (int)(frame.width * 0.05);
  const int y0 = (int)(frame.height * 0.05);
  const int x1 = std::max(x0 + 1, frame.width - x0);
  const int y1 = std::max(y0 + 1, frame.height - y0);
  const size_t total = (size_t)(x1 - x0) * (size_t)(y1 - y0);
  if (total < 16) return p;

  std::vector<uint32_t> hist(3 * 65536, 0);
  uint16_t px[3];
  for (int y = y0; y < y1; ++y) {
    for (int x = x0; x < x1; ++x) {
      frame.sample(x, y, px);
      ++hist[px[0]];
      ++hist[65536 + px[1]];
      ++hist[2 * 65536 + px[2]];
    }
  }
  auto hist_pct = [&](int c, double q) -> uint16_t {
    const size_t target = std::min(total - 1, (size_t)(q * (double)(total - 1)));
    const uint32_t* h = hist.data() + (size_t)c * 65536;
    size_t acc = 0;
    for (int v = 0; v < 65536; ++v) {
      acc += h[v];
      if (acc > target) return (uint16_t)v;
    }
    return 65535;
  };
  constexpr double kMinTransmittance = 1e-5;
  for (int c = 0; c < 3; ++c) {
    // High pixel value = thin film (P5 density); low pixel value = dense highlights (P95 density).
    const double v95 = (double)hist_pct(c, 0.95);
    const double v05 = (double)hist_pct(c, 0.05);
    const double d5 = std::max(0.0, -std::log2(std::max(v95 / p.film_base_rgb[c], kMinTransmittance)));
    const double d95 = std::max(d5, -std::log2(std::max(v05 / p.film_base_rgb[c], kMinTransmittance)));
    p.d95[c] = d95;
    p.span[c] = d95 - d5;
  }
  // No negative is kMaxFilmStops denser than its base over 5% of the picture: samples that far down are at or near
  // zero (a clipped channel, a holder, a border painted black), and the span read from them is the floor's above, not
  // the film's. Measured on a neutral ramp at the reference slopes: 8% of one channel at code 0 gave alpha (1.22, 1.22,
  // 0.75). Such a frame stays untouched.
  constexpr double kMaxFilmStops = 12.0;
  if (std::max({p.d95[0], p.d95[1], p.d95[2]}) > kMaxFilmStops) return p;

  // Smoothstep low-span gate: flat/night scenes where a channel spans <= 0.45 stops stay untouched; full base damping
  // (0.50) applies once every channel spans >= 0.85 stops.
  constexpr double kBaseDamp = 0.50;
  constexpr double kSpanGateLo = 0.45;
  constexpr double kSpanGateHi = 0.85;
  constexpr double kAlphaLo = 0.75;
  constexpr double kAlphaHi = 1.35;
  const double min_span = std::min({p.span[0], p.span[1], p.span[2]});
  if (!(min_span > kSpanGateLo)) return p;
  const double t = std::clamp((min_span - kSpanGateLo) / (kSpanGateHi - kSpanGateLo), 0.0, 1.0);
  p.eff_damp = kBaseDamp * t * t * (3.0 - 2.0 * t);

  double s_norm[3];
  for (int c = 0; c < 3; ++c) s_norm[c] = std::max(p.span[c], 1e-4) / p.ref_ratio[c];
  const double s_geom = std::cbrt(s_norm[0] * s_norm[1] * s_norm[2]);
  double max_dev = 0.0;
  for (int c = 0; c < 3; ++c) {
    const double a = std::clamp(std::pow(s_geom / s_norm[c], p.eff_damp), kAlphaLo, kAlphaHi);
    p.alpha[c] = a;
    max_dev = std::max(max_dev, std::fabs(a - 1.0));
  }
  p.knee_delta = 1.0;
  p.applied = max_dev >= 1e-3;
  return p;
}

void apply_rgb_span_precondition(const RgbSpanPrecondition& p, uint16_t* pixels, size_t count, int channels) {
  if (!p.applied || !pixels || count == 0 || channels < 3) return;
  for (int c = 0; c < 3; ++c) {
    if (!std::isfinite(p.film_base_rgb[c]) || !(p.film_base_rgb[c] > 1.0) || !std::isfinite(p.alpha[c]) ||
        !(p.alpha[c] > 0.0)) {
      return;
    }
  }
  const double delta = (std::isfinite(p.knee_delta) && p.knee_delta > 1e-4) ? p.knee_delta : 1.0;
  std::vector<uint16_t> lut(3 * 65536);
  for (int c = 0; c < 3; ++c) {
    uint16_t* lc = lut.data() + (size_t)c * 65536;
    const double bc = p.film_base_rgb[c];
    const double a = p.alpha[c];
    const double dhi = std::max(0.0, p.d95[c]);
    lc[0] = 0;
    for (int v = 1; v < 65536; ++v) {
      if ((double)v >= bc) {
        lc[v] = (uint16_t)v;
        continue;
      }
      const double D = -std::log2(std::max((double)v / bc, 1e-6));
      double Dp;
      if (D <= dhi) {
        Dp = a * D;
      } else {
        // C1-smooth high-density knee above P95: slope starts at a and relaxes monotonically to 1.0.
        const double dt = D - dhi;
        Dp = a * dhi + dt + (a - 1.0) * delta * std::tanh(dt / delta);
      }
      const double vp = bc * std::exp2(-Dp);
      lc[v] = (uint16_t)std::clamp(std::lround(vp), 0L, 65535L);
    }
  }
  const uint16_t* lr = lut.data();
  const uint16_t* lg = lut.data() + 65536;
  const uint16_t* lb = lut.data() + 2 * 65536;
  const size_t stride = (size_t)channels;
  for (size_t i = 0; i < count; ++i) {
    uint16_t* px = pixels + i * stride;
    px[0] = lr[px[0]];
    px[1] = lg[px[1]];
    px[2] = lb[px[2]];
  }
}

}  // namespace negicc
