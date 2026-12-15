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

// The renderers the bundle search sends its passes through (negicc.h includes it).

#ifndef NEGICC_PREVIEW_RENDERER_H
#define NEGICC_PREVIEW_RENDERER_H

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "convert/render_cpu.h"
#include "preprocess/rgb_view.h"

namespace negicc {

// The passes over the frame the bundle search renders: the preview of the inner crop and the clip statistics (the
// roll-off's 99.5 % point, white-clip shares). The defaults are negicc::cpu_render and negicc::cpu_highlight_clip; a
// caller that renders the same pipeline elsewhere (the station's GPU) overrides them. search_conversion_params,
// search_print_continuous, run_white_light_fit (the curve fit, its roll-off and its tone plan) and
// plan_auto_tone_stage send every pass of theirs through it (reanchor_input_curves renders nothing); the passes are
// serial, called from the caller's thread one at a time.
//
// What stays and what changes between calls:
// - bind_frame is called before the passes of each measurement with the frame they crop, and again, with the same
//   frame, by each roll-off measurement (measure_rolloff_x_hi). The frame's pixels and the view given to bind_frame
//   stay valid until the search returns.
// - RenderArgs::in_view and HighlightClipArgs::in_view point to views made for the call (crops of the bound frame): a
//   renderer reads them during the call and keeps no pointer to them.
// - The bracket's 3D table (cfg's clut) and output tables are the bundle's and stay for the whole search. The three
//   input tables (cfg's in_trc) may change between any two calls, in place at the same address (the curve fit's
//   re-meter passes) or freed and replaced (when the fit composes its curves into the bracket): a renderer reads them
//   on every call, or compares their contents, and never keys a copy by their address.
// - The search owns every output buffer: out is sized before each call and must be filled before it returns. The clip
//   pass's black_out, when set, must be filled too: the shadow alternative reads it, and a renderer that left it
//   unfilled would never offer one.
//
// A renderer may refuse a frame it cannot read (a CFA view with its private flat-field mapping, say) by throwing from
// bind_frame. A failed pass throws: the exception leaves the search, the fit, the tone plan or the roll-off measurement
// to the caller (none of them catches it), so a caller can tell a render failure from every other one and run the
// search again on the CPU. The bundle is then as it was given: run_white_light_fit restores the bracket's own input
// tables when a pass throws after it has composed its curves into them. The result structures (ParamSearchResult,
// WhiteLightFitResult, ToneStagePlan) are then partly filled, and a caller must not read them.
//
// neg_process --check_renderer runs a conversion with a pass-through renderer (PassThroughRenderer) and counts any
// pass that runs outside it (PassAudit), on any thread, and fails when a pass ran outside it or none ran at all; with a
// CUDA device it also compares each pass with the GPU's (CompareRenderer). Its picture must equal a conversion whose
// passes run on the CPU, bit for bit, which nothing checks for it. Run it, and compare its picture with such a
// conversion's (cmp), on a TriLED scan and on a white-light scan with -P srgb (the curve fit and the tone plan), before
// a change to the search, the curve fit, the tone plan or this interface is merged.
struct PreviewRenderer {
  virtual ~PreviewRenderer() = default;
  virtual void bind_frame(const negicc::RgbView& frame) { (void)frame; }
  virtual void render(const negicc::RenderArgs& a) { negicc::cpu_render(a); }
  virtual void highlight_clip(const negicc::HighlightClipArgs& a) { negicc::cpu_highlight_clip(a); }
};

// The check aid (neg_process --check_renderer): the passes the bundle search's entry points run through a renderer
// and outside it. AuditScope marks those entry points; a CPU pass inside one that does not come through
// PassThroughRenderer is counted as outside (negicc::cpu_pass_hook).
struct PassAudit {
  long binds = 0, renders = 0, clips = 0, outside = 0;
};
PassAudit& pass_audit();
void audit_cpu_pass(int kind);   // the hook neg_process sets in negicc::cpu_pass_hook
struct AuditScope {
  AuditScope();
  ~AuditScope();
};
struct PassThroughRenderer : PreviewRenderer {
  void bind_frame(const negicc::RgbView& frame) override;
  void render(const negicc::RenderArgs& a) override;
  void highlight_clip(const negicc::HighlightClipArgs& a) override;
};

// The passes on a CUDA device (negicc.h gpu_render and gpu_highlight_clip): neg_process's on a USE_CUDA=1 build
// with a device whose kernels it was built for (gpu_device_available), unless --dino_backend cpu. The constructor
// throws without one.
// - The frame: bind_frame copies the bound frame to the device, each pixel as the view samples it (a CFA view's flat
//   field included), unless device_frame gives the address at which the GPU already reads it (a caller whose frame is
//   already in pinned, mapped memory). Binding the same view again (the same pointers, size, layout and flat field)
//   keeps the copy, so a caller that rewrites a frame in place, or frees it and allocates another at the same address,
//   calls release_frame before binding it. A pass's view, the bound frame or an upright crop inside it with the same
//   layout, is read there at its offset; any other view throws.
// - release_frame: drops the bound frame and frees its device copy (neg_process calls it after the last pass of the
//   search, before the full-resolution conversion).
// - The tables: each table a pass reads (the cLUT, the input and output tables, the tone table) is compared with the
//   copy on the device on every pass and copied again when its contents differ, so a table changed in place (the
//   curve fit's) or another one at the same address is never read stale.
// - The output: a render is written to device memory and copied into the search's buffer.
// A failed pass throws negicc::GpuError, which leaves the search to its caller.
struct GpuRenderer : PreviewRenderer {
  GpuRenderer();
  ~GpuRenderer() override;
  GpuRenderer(const GpuRenderer&) = delete;
  GpuRenderer& operator=(const GpuRenderer&) = delete;
  void bind_frame(const negicc::RgbView& frame) override;
  void render(const negicc::RenderArgs& a) override;
  void highlight_clip(const negicc::HighlightClipArgs& a) override;
  void release_frame();
  // For a frame the GPU reads in place: the device address of frame.r_ptr (an interleaved RGB view without a flat
  // field, whose pitch and stride hold on the device), or null to have the frame copied.
  std::function<const uint16_t*(const negicc::RgbView& frame)> device_frame;
  // For a caller that needs the bound frame no more after one render (the full-size conversion): a 16-bit render of
  // the whole frame is written over the renderer's own copy of it, so the device holds the picture once, not twice.
  // The kernel reads each pixel before it writes it. The frame is released by that render. Such a frame, when it is
  // already 3 samples a pixel row after row with no flat field, is also uploaded as it is, with no copy of it made
  // on the host first. Set before bind_frame. Not an option of the program: only the full-size conversion sets it.
  bool render_over_frame = false;
  long binds = 0, renders = 0, clips = 0;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// The CPU and the GPU passes compared (neg_process --check_renderer on a build with a device that runs its kernels):
// every pass runs on both from the same inputs and the search reads the CPU's, so the search is the CPU's and each GPU
// pass is measured against it. The CPU's side is PassThroughRenderer's, so the passes are counted as without a device.
// - A render: how many values differ and the largest difference; the largest and the mean change in L* per pixel,
//   each pixel read in the render's encoding (sRGB or linear sRGB; an 8-bit preview, what the network reads, a 16-bit
//   or a float render alike); and with
//   statistics, the largest difference of the white and black clip shares and of each histogram bin (as a share of
//   the crop's pixels), and of the six zone means of a* and b*.
// - A clip pass: the largest difference of its three exceedance shares and its white-clip share, its median L*, and
//   each bin of its max-channel histogram (as a share of the crop's pixels).
// - A value that is not finite on either side counts as differing and fails the comparison.
// within_tolerance(): every render's mean change in L* per pixel and every zone mean within kCompareMeanDL, every
// share (a clip share or a histogram bin's) within kCompareShare %, every median within one histogram bin
// (kCompareMedianL), and no value that is not finite.
struct CompareRenderer : PassThroughRenderer {
  static constexpr double kCompareMeanDL = 0.05;   // CIELAB: a render's mean change in L* per pixel; a zone mean
  static constexpr double kCompareShare = 0.01;    // %: each clip share, each histogram bin
  static constexpr double kCompareMedianL = 0.1;   // L*: the median, one bin of the clip pass's histogram
  void bind_frame(const negicc::RgbView& frame) override;
  void render(const negicc::RenderArgs& a) override;
  void highlight_clip(const negicc::HighlightClipArgs& a) override;
  bool within_tolerance() const;
  std::string summary() const;   // one line for the log
  struct Pass {
    bool render = false, stats = false;   // a render, with its statistics
    long long values = 0, differing = 0, nonfinite = 0;
    // max_share: the clip shares (a render's white and black clip); max_hist: a histogram bin, as a share of the
    // crop's pixels (%); max_zone: a render's zone means of a* and b*.
    double max_abs = 0.0, max_dl = 0.0, mean_dl = 0.0, max_share = 0.0, max_median_l = 0.0, max_hist = 0.0,
           max_zone = 0.0;
  };
  std::vector<Pass> passes;
  GpuRenderer gpu;
};

}  // namespace negicc

#endif  // NEGICC_PREVIEW_RENDERER_H
