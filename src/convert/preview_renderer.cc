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

#include "convert/preview_renderer.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "common.h"
#include "convert/render_gpu.h"

namespace negicc {

// ---- The preview renderers and the pass audit (negicc.h PreviewRenderer, PassAudit) ----
//
// The renderers the bundle search's passes go through: PassThroughRenderer (the CPU passes, counted for
// neg_process --check_renderer), GpuRenderer (the passes on a CUDA device, also the full-resolution GPU export) and
// CompareRenderer (each pass on both, compared), with the audit that counts the CPU passes run outside a renderer.

namespace {
// Inside an entry point of the bundle search, process-wide, so that a pass started on another thread (which the
// contract does not allow) is counted too.
std::atomic<int> g_audit_depth{0};
thread_local bool t_in_renderer = false;  // inside PassThroughRenderer's forwarding, on this thread
// Marks PassThroughRenderer's forwarding, and clears the mark when the forwarded pass returns or throws.
struct InRenderer {
  InRenderer() { t_in_renderer = true; }
  ~InRenderer() { t_in_renderer = false; }
};
}  // namespace

AuditScope::AuditScope() { ++g_audit_depth; }
AuditScope::~AuditScope() { --g_audit_depth; }

PassAudit& pass_audit() {
  static PassAudit a;
  return a;
}

void audit_cpu_pass(int kind) {
  (void)kind;
  if (g_audit_depth.load() > 0 && !t_in_renderer) pass_audit().outside++;
}

void PassThroughRenderer::bind_frame(const negicc::RgbView& frame) {
  (void)frame;
  pass_audit().binds++;
}
void PassThroughRenderer::render(const negicc::RenderArgs& a) {
  pass_audit().renders++;
  const InRenderer in_renderer;
  negicc::cpu_render(a);
}
void PassThroughRenderer::highlight_clip(const negicc::HighlightClipArgs& a) {
  pass_audit().clips++;
  const InRenderer in_renderer;
  negicc::cpu_highlight_clip(a);
}

// ---- The GPU renderer (negicc.h GpuRenderer) -----------------------------------------------------------------------

namespace {

// A device buffer that grows, freed with the renderer.
struct DeviceBuffer {
  void* ptr = nullptr;
  size_t size = 0;
  void* get(size_t bytes) {
    if (bytes > size) {
      negicc::gpu_free(ptr);
      ptr = nullptr;
      size = 0;
      ptr = negicc::gpu_malloc(bytes);
      size = bytes;
    }
    return ptr;
  }
  void release() {
    negicc::gpu_free(ptr);
    ptr = nullptr;
    size = 0;
  }
  ~DeviceBuffer() { negicc::gpu_free(ptr); }
};

// One table on the device, with the host contents it was copied from (compared on every call).
struct DeviceTable {
  DeviceBuffer buf;
  std::vector<float> host;
  const float* sync(const float* src, int n) {
    if (!src || n <= 0) return nullptr;
    if ((int)host.size() != n || std::memcmp(host.data(), src, (size_t)n * sizeof(float)) != 0) {
      host.assign(src, src + n);
      negicc::gpu_upload(buf.get((size_t)n * sizeof(float)), src, (size_t)n * sizeof(float));
    }
    return static_cast<const float*>(buf.ptr);
  }
};

struct DeviceProfile {
  DeviceTable clut, out_trc[3], in_trc[3];
};

bool same_view(const negicc::RgbView& a, const negicc::RgbView& b) {
  return a.width == b.width && a.height == b.height && a.r_ptr == b.r_ptr && a.g_ptr == b.g_ptr &&
         a.g2_ptr == b.g2_ptr && a.b_ptr == b.b_ptr && a.pitch == b.pitch && a.stride == b.stride &&
         a.flat.gain == b.flat.gain && a.flat.ax_i == b.flat.ax_i && a.flat.ay_i == b.flat.ay_i;
}

}  // namespace

struct GpuRenderer::Impl {
  negicc::RgbView frame;            // the bound frame, as given
  bool bound = false;
  const uint16_t* dev_frame = nullptr;
  bool copied = false;              // dev_frame is the renderer's copy: contiguous, frame.width x frame.height
  DeviceBuffer frame_copy, out;
  DeviceTable tone;
  // Per profile, keyed by its cLUT and first output table, which the search keeps for its whole run.
  std::map<std::pair<const float*, const float*>, std::unique_ptr<DeviceProfile>> profiles;

  // The pass's view on the device: the bound frame or an upright crop inside it with the same layout, at its offset.
  // The crop's origin is found from byte addresses, so a view of another buffer is refused without comparing pointers
  // into different allocations.
  negicc::RgbView device_view(const negicc::RgbView* v) const {
    if (!bound) throw negicc::GpuError("GPU renderer: a pass before bind_frame");
    if (!v || !v->valid()) throw negicc::GpuError("GPU renderer: a pass without a view of the bound frame");
    if (v->pitch != frame.pitch || v->stride != frame.stride || (v->g2_ptr != nullptr) != (frame.g2_ptr != nullptr) ||
        v->flat.gain != frame.flat.gain)
      throw negicc::GpuError("GPU renderer: a view that is not an upright crop of the bound frame");
    auto addr = [](const uint16_t* p) { return (long long)reinterpret_cast<uintptr_t>(p); };
    const long long off = addr(v->r_ptr) - addr(frame.r_ptr), es = (long long)sizeof(uint16_t);
    const bool same_layout = off % es == 0 && addr(v->g_ptr) - addr(frame.g_ptr) == off &&
                             addr(v->b_ptr) - addr(frame.b_ptr) == off &&
                             (!v->g2_ptr || addr(v->g2_ptr) - addr(frame.g2_ptr) == off);
    // The origin (x, y) with off / es = y * stride + x * pitch, the crop inside the frame.
    long long ox = -1, oy = -1;
    if (same_layout && frame.pitch != 0) {
      const long long e = off / es;
      for (long long y = 0; y + v->height <= frame.height; ++y) {
        const long long rem = e - y * (long long)frame.stride;
        if (rem % frame.pitch != 0) continue;
        const long long x = rem / frame.pitch;
        if (x < 0 || x + v->width > frame.width) continue;
        ox = x;
        oy = y;
        break;
      }
    }
    if (ox < 0) throw negicc::GpuError("GPU renderer: a view that is not inside the bound frame");
    negicc::RgbView d = *v;
    d.g2_ptr = nullptr;
    d.flat = negicc::FlatSampleArgs{};
    d.flat_tables.reset();
    if (!copied) {   // the caller's frame on the device, in its own layout
      d.r_ptr = dev_frame + (oy * frame.stride + ox * frame.pitch);
    } else {         // the copy: contiguous, frame.width x frame.height
      d.r_ptr = dev_frame + ((size_t)oy * frame.width + (size_t)ox) * 3;
      d.pitch = 3;
      d.stride = 3 * (ptrdiff_t)frame.width;
    }
    d.g_ptr = d.r_ptr + 1;
    d.b_ptr = d.r_ptr + 2;
    return d;
  }

  negicc::PipelineConfig device_config(const negicc::PipelineConfig& c) {
    negicc::PipelineConfig d = c;
    const negicc::ProfileData& p = c.profile;
    if (p.has_profile) {
      auto& dp = profiles[{p.clut, p.out_trc[0]}];
      if (!dp) dp = std::make_unique<DeviceProfile>();
      d.profile.clut = dp->clut.sync(p.clut, p.clut_dim[0] * p.clut_dim[1] * p.clut_dim[2] * 3);
      for (int ch = 0; ch < 3; ++ch) {
        d.profile.out_trc[ch] = dp->out_trc[ch].sync(p.out_trc[ch], p.out_trc_size[ch]);
        d.profile.in_trc[ch] = dp->in_trc[ch].sync(p.in_trc[ch], p.in_trc_size[ch]);
      }
    }
    if (c.tone.lut && c.tone.n > 0) d.tone.lut = tone.sync(c.tone.lut, c.tone.n + 1);
    return d;
  }
};

GpuRenderer::GpuRenderer() : impl_(std::make_unique<Impl>()) {
  if (!negicc::gpu_device_available()) throw negicc::GpuError("no CUDA device that runs this build's GPU passes");
}
GpuRenderer::~GpuRenderer() = default;

void GpuRenderer::bind_frame(const negicc::RgbView& frame) {
  ++binds;
  Impl& m = *impl_;
  if (m.bound && same_view(m.frame, frame)) return;   // the same frame again (each roll-off measurement binds it)
  m.frame = frame;
  m.bound = false;
  const uint16_t* given = device_frame ? device_frame(frame) : nullptr;
  if (given) {
    if (frame.g2_ptr || frame.flat.gain || frame.g_ptr != frame.r_ptr + 1 || frame.b_ptr != frame.r_ptr + 2)
      throw negicc::GpuError("GPU renderer: a frame read in place must be interleaved RGB without a flat field");
    m.dev_frame = given;
    m.copied = false;
  } else {
    const int w = frame.width, h = frame.height;
    const size_t bytes = (size_t)w * h * 3 * sizeof(uint16_t);
    void* dev = m.frame_copy.get(bytes);
    // A frame bound for one render over it (render_over_frame) that is already the copy's layout, 3 samples a pixel
    // row after row with no flat field, is uploaded as it is. Any other frame is first read through its view into
    // such a picture on the host.
    const bool as_it_is = render_over_frame && !frame.g2_ptr && !frame.flat.gain && frame.g_ptr == frame.r_ptr + 1 &&
                          frame.b_ptr == frame.r_ptr + 2 && frame.pitch == 3 && frame.stride == (ptrdiff_t)w * 3;
    if (as_it_is) {
      negicc::gpu_upload(dev, frame.r_ptr, bytes);
    } else {
      std::vector<uint16_t> host((size_t)w * h * 3);
#pragma omp parallel for schedule(static)
      for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) frame.sample(x, y, host.data() + ((size_t)y * w + x) * 3);
      negicc::gpu_upload(dev, host.data(), bytes);
    }
    m.dev_frame = static_cast<const uint16_t*>(dev);
    m.copied = true;
  }
  m.bound = true;
}

void GpuRenderer::render(const negicc::RenderArgs& a) {
  ++renders;
  Impl& m = *impl_;
  const negicc::RgbView view = m.device_view(a.in_view);
  negicc::RenderArgs d = a;
  d.in = nullptr;
  d.in_view = &view;
  d.cfg = m.device_config(a.cfg);
  const size_t elem = a.out_type == 1 ? 1 : a.out_type == 0 ? 2 : 4;
  const size_t bytes = (size_t)a.width * a.height * 3 * elem;
  if (bytes == 0) return;
  // Over the renderer's own copy when asked (render_over_frame): the copy is 3 samples a pixel, row after row.
  const bool over = render_over_frame && m.copied && a.out_type == 0 && view.r_ptr == m.dev_frame &&
                    a.width == m.frame.width && a.height == m.frame.height;
  d.out = over ? const_cast<uint16_t*>(m.dev_frame) : m.out.get(bytes);
  negicc::gpu_render(d);
  negicc::gpu_download(a.out, d.out, bytes);
  if (over) release_frame();   // the copy now holds the render, not the frame
}

void GpuRenderer::release_frame() {
  Impl& m = *impl_;
  m.bound = false;
  m.dev_frame = nullptr;
  m.copied = false;
  m.frame_copy.release();
  m.out.release();
}

void GpuRenderer::highlight_clip(const negicc::HighlightClipArgs& a) {
  ++clips;
  Impl& m = *impl_;
  const negicc::RgbView view = m.device_view(a.in_view);
  negicc::HighlightClipArgs d = a;
  d.in = nullptr;
  d.in_view = &view;
  d.cfg = m.device_config(a.cfg);
  negicc::gpu_highlight_clip(d);
}

// ---- The comparison (negicc.h CompareRenderer) ----------------------------------------------------------------------

void CompareRenderer::bind_frame(const negicc::RgbView& frame) {
  PassThroughRenderer::bind_frame(frame);
  gpu.bind_frame(frame);
}

namespace {
// One compared quantity of a pass: the difference, counted as differing when above 0 and as not finite when either
// side is not (NaN or infinite), which within_tolerance refuses.
double compared(CompareRenderer::Pass& p, double cpu, double gpu) {
  const double diff = std::fabs(cpu - gpu);
  if (!std::isfinite(diff)) {
    ++p.nonfinite;
    ++p.differing;
    return 0.0;
  }
  if (diff > 0.0) ++p.differing;
  return diff;
}
}  // namespace

void CompareRenderer::render(const negicc::RenderArgs& a) {
  PassThroughRenderer::render(a);
  const size_t elem = a.out_type == 1 ? 1 : a.out_type == 0 ? 2 : 4;
  const size_t n = (size_t)a.width * a.height * 3;
  std::vector<uint8_t> other(n * elem);
  negicc::PositiveStats other_stats{};
  negicc::RenderArgs g = a;
  g.out = other.data();
  g.stats = a.stats ? &other_stats : nullptr;
  gpu.render(g);
  Pass p;
  p.render = true;
  p.values = (long long)n;
  auto value = [&](const void* buf, size_t i) -> double {
    if (elem == 1) return static_cast<const uint8_t*>(buf)[i];
    if (elem == 2) return static_cast<const uint16_t*>(buf)[i];
    return static_cast<const float*>(buf)[i];
  };
  // Each pixel at the output's full scale (255, 65535, or 1 for a float render), read in the render's encoding.
  const double full = elem == 1 ? 255.0 : elem == 2 ? 65535.0 : 1.0;
  const bool linear = a.cfg.encoding == negicc::ENCODE_SRGB_LINEAR;
  auto lstar = [&](const void* buf, size_t i) {
    const negicc::Rgb v = {(float)(value(buf, i) / full), (float)(value(buf, i + 1) / full),
                           (float)(value(buf, i + 2) / full)};
    return (double)(linear ? negicc::linear_srgb_to_lab(v) : negicc::srgb_to_lab(v)).L;
  };
  double sum_dl = 0.0;
  for (size_t i = 0; i + 2 < n; i += 3) {
    bool same = true;
    for (size_t k = i; k < i + 3; ++k) {
      const long long before = p.differing;
      p.max_abs = std::max(p.max_abs, compared(p, value(a.out, k), value(other.data(), k)));
      same = same && p.differing == before;
    }
    if (same) continue;
    const double dl = std::fabs(lstar(a.out, i) - lstar(other.data(), i));   // the pixel's values were counted above
    if (!std::isfinite(dl)) {
      ++p.nonfinite;
      continue;
    }
    sum_dl += dl;
    p.max_dl = std::max(p.max_dl, dl);
  }
  if (n) p.mean_dl = sum_dl / (double)(n / 3);
  if (a.stats) {
    p.stats = true;
    const negicc::PositiveStats& c = *a.stats;
    const negicc::PositiveStats& q = other_stats;
    const negicc::InnerCrop crop = (a.stats_crop.w > 0 && a.stats_crop.h > 0)
                                       ? a.stats_crop
                                       : negicc::InnerCrop{0, 0, a.width, a.height};
    const double pct = 100.0 / std::max(1.0, (double)crop.w * crop.h);   // a count as a share of the crop's pixels
    p.max_share = std::max(compared(p, c.white_clip, q.white_clip), compared(p, c.black_clip, q.black_clip));
    for (int ch = 0; ch < 3; ++ch)
      for (int k = 0; k < 256; ++k)
        p.max_hist = std::max(p.max_hist, compared(p, c.hist_rgb[ch][k], q.hist_rgb[ch][k]) * pct);
    for (int k = 0; k < negicc::kLabBins; ++k)
      p.max_hist = std::max(p.max_hist, compared(p, c.hist_L[k], q.hist_L[k]) * pct);
    const float zc[6] = {c.mid_a, c.mid_b, c.hi_a, c.hi_b, c.sh_a, c.sh_b};
    const float zq[6] = {q.mid_a, q.mid_b, q.hi_a, q.hi_b, q.sh_a, q.sh_b};
    for (int k = 0; k < 6; ++k) p.max_zone = std::max(p.max_zone, compared(p, zc[k], zq[k]));
    p.values += 2 + 3 * 256 + negicc::kLabBins + 6;
  }
  passes.push_back(p);
}

void CompareRenderer::highlight_clip(const negicc::HighlightClipArgs& a) {
  PassThroughRenderer::highlight_clip(a);
  std::vector<float> out((size_t)a.n * 5);
  std::vector<uint64_t> hist(a.max_hist ? (size_t)a.n * negicc::kMaxHistBins : 0);
  negicc::HighlightClipArgs g = a;
  g.out = out.data();
  g.max_hist = a.max_hist ? hist.data() : nullptr;
  std::vector<float> black_g(a.black_out ? (size_t)a.n : 0);  // the GPU's own, compared as a clip share
  g.black_out = a.black_out ? black_g.data() : nullptr;
  gpu.highlight_clip(g);
  Pass p;
  p.values = (long long)a.n * 5 + (long long)hist.size() + (long long)black_g.size();
  for (size_t c = 0; c < black_g.size(); ++c) {
    const double diff = compared(p, a.black_out[c], black_g[c]);
    p.max_abs = std::max(p.max_abs, diff);
    p.max_share = std::max(p.max_share, diff);
  }
  for (int c = 0; c < a.n; ++c)
    for (int k = 0; k < 5; ++k) {
      const double diff = compared(p, a.out[c * 5 + k], out[c * 5 + k]);
      p.max_abs = std::max(p.max_abs, diff);
      if (k < 4) p.max_share = std::max(p.max_share, diff);
      else p.max_median_l = std::max(p.max_median_l, diff);
    }
  const negicc::InnerCrop crop = (a.crop.w > 0 && a.crop.h > 0) ? a.crop : negicc::InnerCrop{0, 0, a.width, a.height};
  const double pct = 100.0 / std::max(1.0, (double)crop.w * crop.h);
  for (size_t i = 0; i < hist.size(); ++i)
    p.max_hist = std::max(p.max_hist, compared(p, (double)a.max_hist[i], (double)hist[i]) * pct);
  passes.push_back(p);
}

bool CompareRenderer::within_tolerance() const {
  for (const Pass& p : passes) {
    if (p.nonfinite) return false;
    if (p.render && p.mean_dl > kCompareMeanDL) return false;
    if (p.max_zone > kCompareMeanDL) return false;
    if (p.max_share > kCompareShare || p.max_hist > kCompareShare) return false;
    if (p.max_median_l > kCompareMedianL + 1e-9) return false;
  }
  return !passes.empty();
}

std::string CompareRenderer::summary() const {
  long renders = 0, renders_diff = 0, with_stats = 0, clips = 0, clips_diff = 0;
  long long nonfinite = 0;
  double mean_dl = 0.0, max_dl = 0.0, max_code = 0.0, r_share = 0.0, r_hist = 0.0, zone = 0.0, share = 0.0,
         median = 0.0, hist = 0.0;
  for (const Pass& p : passes) {
    nonfinite += p.nonfinite;
    if (p.render) {
      ++renders;
      renders_diff += p.differing > 0;
      with_stats += p.stats;
      mean_dl = std::max(mean_dl, p.mean_dl);
      max_dl = std::max(max_dl, p.max_dl);
      max_code = std::max(max_code, p.max_abs);
      r_share = std::max(r_share, p.max_share);
      r_hist = std::max(r_hist, p.max_hist);
      zone = std::max(zone, p.max_zone);
    } else {
      ++clips;
      clips_diff += p.differing > 0;
      share = std::max(share, p.max_share);
      median = std::max(median, p.max_median_l);
      hist = std::max(hist, p.max_hist);
    }
  }
  std::ostringstream s;
  s << std::setprecision(3) << renders << " renders (" << renders_diff << " differ; largest mean change " << mean_dl
    << " L*, largest pixel change " << max_dl << " L*, largest value difference " << max_code;
  if (with_stats)
    s << "; " << with_stats << " with statistics: clip shares " << r_share << " %, histogram bins " << r_hist
      << " %, zone means " << zone;
  s << "), " << clips << " clip passes (" << clips_diff << " differ; shares " << share << " %, median " << median
    << " L*, max-channel histogram bins " << hist << " %)";
  if (nonfinite) s << "; " << nonfinite << " values not finite";
  return s.str();
}

}  // namespace negicc
