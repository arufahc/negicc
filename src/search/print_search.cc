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


#include "search/print_search.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

#include "common.h"
#include "preprocess/film_base.h"
#include "nlohmann/json.hpp"
#include "convert/preview_renderer.h"
#include "profiles/profile_bundle.h"
#include "search/scene_search.h"
#include "search/search_common.h"

namespace negicc {

namespace {

using negicc::InnerCrop;
using negicc::compute_inner_crop;

float print_floor_factor_impl(const ProfileBundle& bundle, const negicc::RgbView& frame, float crop_ratio,
                              const double fb[3], bool exclude_bare_light, PrintFloorInfo* info) {
  if (info) *info = PrintFloorInfo{};
  if (!frame.valid() || !fb) return 1.0f;
  const InnerCrop c = compute_inner_crop(frame.width, frame.height, crop_ratio);
  const double* x = bundle.crosstalk_matrix_d;
  const bool pos[3] = {std::isfinite(fb[0]) && fb[0] > 0.0, std::isfinite(fb[1]) && fb[1] > 0.0,
                       std::isfinite(fb[2]) && fb[2] > 0.0};
  const bool any_pos = pos[0] || pos[1] || pos[2];
  if (!any_pos) return 1.0f;
  std::vector<float> v[3];
  uint16_t px[3];
  size_t n_samples = 0, n_bare = 0;
  for (int y = c.y0; y < c.y0 + c.h; y += 4)
    for (int xx = c.x0; xx < c.x0 + c.w; xx += 4) {
      frame.sample(xx, y, px);
      bool bare = false;
      for (int r = 0; r < 3; ++r)
        if (pos[r]) {
          const float ratio = (float)((x[r * 3] * px[0] + x[r * 3 + 1] * px[1] + x[r * 3 + 2] * px[2]) / fb[r]);
          v[r].push_back(ratio);
          if (!(ratio < kPrintFloorBareLight)) bare = true;
        }
      ++n_samples;
      if (bare) ++n_bare;
    }
  auto percentile_max = [](std::vector<float> ch[3]) {
    float k = 1.0f;
    for (int r = 0; r < 3; ++r) {
      if (ch[r].empty()) continue;  // also a channel without a positive base
      const size_t q = std::min(ch[r].size() - 1, (size_t)(negicc::kBasePercentile / 100.0 * ch[r].size()));
      std::nth_element(ch[r].begin(), ch[r].begin() + q, ch[r].end());
      k = std::max(k, ch[r][q]);
    }
    return k;
  };
  const float k_raw = percentile_max(v);
  const float bare_share = n_samples > 0 ? (float)((double)n_bare / (double)n_samples) : 0.0f;
  if (info) {
    info->raw_factor = k_raw;
    info->bare_light_share = bare_share;
  }
  // If the 99.5th percentile landed on bare light (>= 1 stop brighter than a scan-measured film base) while more than
  // half of the inner crop is film below that level, exclude all channels of those bare-light pixels so bare light
  // beside the film in a manual --roi does not raise the print's base. When half or more of the crop is >= 2x base
  // (or when base_in came from the bundle rather than this scan), keep k_raw to protect shadows.
  if (exclude_bare_light && k_raw >= kPrintFloorBareLight && n_samples > 0 && n_bare * 2 < n_samples) {
    std::vector<float> film_v[3];
    for (int y = c.y0; y < c.y0 + c.h; y += 4)
      for (int xx = c.x0; xx < c.x0 + c.w; xx += 4) {
        frame.sample(xx, y, px);
        float ratios[3] = {0.0f, 0.0f, 0.0f};
        bool bare = false;
        for (int r = 0; r < 3; ++r)
          if (pos[r]) {
            ratios[r] = (float)((x[r * 3] * px[0] + x[r * 3 + 1] * px[1] + x[r * 3 + 2] * px[2]) / fb[r]);
            if (!(ratios[r] < kPrintFloorBareLight)) bare = true;
          }
        if (!bare) {
          for (int r = 0; r < 3; ++r)
            if (pos[r]) film_v[r].push_back(ratios[r]);
        }
      }
    if (info) info->bare_light_excluded = true;
    return percentile_max(film_v);
  }
  return k_raw;
}

}  // namespace

float print_floor_factor(const ProfileBundle& bundle, const negicc::RgbView& frame, float crop_ratio,
                         const double fb[3], PrintFloorInfo* info) {
  return print_floor_factor_impl(bundle, frame, crop_ratio, fb, /*exclude_bare_light=*/true, info);
}

float raise_base_to_print_floor(const ProfileBundle& bundle, const negicc::RgbView& frame, float crop_ratio,
                                const double* found, double scan_shutter_s, double scan_iso, double base_in[3],
                                double base_out[3], PrintFloorInfo* info) {
  if (found) {
    for (int c = 0; c < 3; ++c) base_in[c] = found[c];
  } else {
    const double fb_t = bundle.film_base_shutter.empty() ? 0.125 : shutter_to_seconds_d(bundle.film_base_shutter);
    const double ratio = (scan_shutter_s * (scan_iso / 100.0)) / (fb_t * (bundle.film_base_iso / 100.0));
    for (int c = 0; c < 3; ++c) base_in[c] = bundle.film_base_avg_d[c] * ratio;
  }
  const float k = print_floor_factor_impl(bundle, frame, crop_ratio, base_in, /*exclude_bare_light=*/found != nullptr,
                                          info);
  for (int c = 0; c < 3; ++c) base_out[c] = base_in[c] * k;
  return k;
}

namespace {

// The frame as the print's search reads it (search_print_continuous), taken once.
struct PrintFrame {
  ProfileBundle pb;   // the bundle with one target, which carries the material's print at the current A
  InnerCrop crop;
  FrameStats stats;   // over the inner crop, at the engine's grid (SearchFrame::set_frame)
  FrameScale scale;
  // The frame's shares at E: E is held, and the gains are in the print's curves, after the knee, so the knee sees the
  // matrix at E alone whatever the material's g and b.
  float above_knee = 0.0f, past_knee[3] = {0.0f, 0.0f, 0.0f}, past_cut[3] = {0.0f, 0.0f, 0.0f};
};

}  // namespace

int nearest_bracket(const std::vector<double>& a_mid, double a) {
  int nearest = 0;
  for (size_t i = 0; i < a_mid.size(); ++i)
    if (std::fabs(a_mid[i] - a) < std::fabs(a_mid[nearest] - a)) nearest = (int)i;
  return nearest;
}

// Writes the --probe_intent file (search_common.cc; search_common.h leaves nlohmann's JSON out).
bool write_probe_file(const std::string& path, const nlohmann::json& doc, size_t n_renders, bool verbose);

namespace {

// A step of the print's loop (run_print_loop): its A, parameters, residual, predicted field and its shares clipped at
// black and at white.
// The neutral head's p of its render (empty without the head), which the print's own curve fit reads.
struct Visited { double a; ConversionParams p; float err, black, white; std::vector<float> mu, sg, neutral_p; };

// What the steps of the print's search (search_print_material) share: the print profile and its curves at the
// current A, the search frame, set before the first step, and what each step hands on to the next.
struct PrintSearchState {
  PrintSearchState(PrintFrame& pf_in, const ProfileBundle& bundle_in, const ContinuousPrint& in_in,
                   const negicc::RgbView& frame_in, const ParamSearchOptions& opts_in, ParamSearchResult& out_in,
                   ContinuousPrintResult& cr_in, ParsedFilmProfile& prof_in, double& cur_a_in,
                   const PrintContinuum*& fitted_in, SearchFrame& fr_in)
      : pf(pf_in), bundle(bundle_in), in(in_in), frame(frame_in), opts(opts_in), out(out_in), cr(cr_in),
        prof(prof_in), cur_a(cur_a_in), fitted(fitted_in), fr(fr_in), e_norm(fr_in.e_norm()) {}

  PrintFrame& pf;
  const ProfileBundle& bundle;
  const ContinuousPrint& in;
  const negicc::RgbView& frame;
  const ParamSearchOptions& opts;
  ParamSearchResult& out;
  ContinuousPrintResult& cr;
  ParsedFilmProfile& prof;
  double& cur_a;  // the A of the curves in prof (set_curves_at), which the gain curves read
  // After the print's own curve fit, the print with its curves (fitted_print), which every later render reads; null
  // until then (in.trc_at).
  const PrintContinuum*& fitted;
  PrintContinuum fitted_print;
  SearchFrame& fr;
  const float e_norm;

  // meter_print_exposure: E, the matrix at E alone, the grid's cell count and A0.
  bool white_light = false;
  float E = 0.0f;
  float m[9] = {};
  size_t n = 0;
  double a0 = 0.0;
  // bootstrap_print_lightness: the bootstrap field, whose L* is the frame's lightness target.
  std::vector<uint8_t> preview;
  std::vector<float> mu1, sig1, mu, sg;
  // run_print_loop: every step visited.
  std::vector<Visited> visited;
  // select_best_print_step: the step kept.
  size_t kept = 0;

  // The print at A: its input tables at A (cur_a), without gains, in prof.
  void set_curves_at(double a) {
    cur_a = a;
    if (fitted) fitted->trc_at(a, nullptr, prof.in_trc);
    else in.trc_at(a, nullptr, prof.in_trc);
    for (int c = 0; c < 3; ++c) prof.data.in_trc_size[c] = (int)prof.in_trc[c].size();
    prof.rebind_pointers();
  }
};

// The print's exposure: E, fixed where the film base reads its normal level; the frame's shares at E; and A0, the
// first A, metered.
bool meter_print_exposure(PrintSearchState& ps) {
  const ContinuousPrint& in = ps.in;
  const negicc::RgbView& frame = ps.frame;
  ContinuousPrintResult& cr = ps.cr;
  PrintFrame& pf = ps.pf;
  SearchFrame& fr = ps.fr;
  const float* m = ps.m;

  // E = 1 relative to the frame's own film base: the base reads n0, as the brackets were measured. The search runs on
  // M_frame / e_norm, which in green is the reference scan's matrix whatever the frame's base, so E = 1 there would put
  // the base at n0 / e_norm and make the print depend on how long the scan was exposed; E = e_norm puts it at n0. The
  // result's E (E / e_norm) is then 1. On white light the search runs on M_frame itself
  // (SearchFrame::set_frame_matrix), so E = 1 puts the base at n0.
  ps.white_light = !ps.bundle.has_crosstalk;
  ps.E = ps.white_light ? 1.0f : ps.e_norm;
  negicc::candidate_matrix(fr.input_matrix(), ps.E, 1.0f, 1.0f, ps.m);
  // The frame's shares at E (the matrix at E alone, every 4th pixel each way): of the inner crop above the knee in any
  // channel (at the bootstrap), and per channel past the knee and past the cut (at the result, whose g and b are in the
  // curves, after the knee).
  {
    const float cut = AUTO_KNEE + (1.0f - AUTO_KNEE) * std::atanh((0.9999f - AUTO_KNEE) / (1.0f - AUTO_KNEE));
    const InnerCrop& c = fr.inner_crop();
    long above = 0, knee_n[3] = {0, 0, 0}, cut_n[3] = {0, 0, 0}, total = 0;
    uint16_t px[3];
    for (int y = c.y0; y < c.y0 + c.h; y += 4)
      for (int x = c.x0; x < c.x0 + c.w; x += 4) {
        frame.sample(x, y, px);
        float u_max = 0.0f;
        for (int r = 0; r < 3; ++r) {
          const float u = (m[r * 3] * px[0] + m[r * 3 + 1] * px[1] + m[r * 3 + 2] * px[2]) / 65535.0f;
          u_max = std::max(u_max, u);
          knee_n[r] += u > AUTO_KNEE;
          cut_n[r] += u >= cut;
        }
        above += u_max > AUTO_KNEE;
        ++total;
      }
    pf.above_knee = total ? (float)above / total : 0.0f;
    for (int r = 0; r < 3; ++r) {
      pf.past_knee[r] = total ? (float)knee_n[r] / total : 0.0f;
      pf.past_cut[r] = total ? (float)cut_n[r] / total : 0.0f;
    }
  }
  cr.above_knee = pf.above_knee;
  for (int r = 0; r < 3; ++r) {
    cr.past_knee[r] = pf.past_knee[r];
    cr.past_cut[r] = pf.past_cut[r];
  }
  // A0, as the scene's search meters a bracket: the A at which the frame's log-average cell prints at L* 50 through
  // the print profile (bisection; L* falls as A rises). On a fallback crop (the whole image, which may hold holder,
  // rebate and bare light: ParamSearchOptions::fallback_crop) the log-average is not the picture's: an opaque holder
  // pulls it dark, and A0 up with it. There A0 is the A at which the quantile seed of the inner crop's samples that
  // are picture (below), as the print renders them, reads no stops (quantile_exposure_stops; bisection, the seed rises
  // with A).
  const FrameStats& st = fr.stats();
  ps.n = st.grid.size() / 3;
  if (ps.n == 0) {
    std::cerr << "ERROR! The print's search has no grid cells on this frame" << std::endl;
    return false;
  }
  double a0;
  {
    ProfileData no_in = ps.prof.data;
    for (int c = 0; c < 3; ++c) {
      no_in.in_trc[c] = nullptr;
      no_in.in_trc_size[c] = 0;
    }
    const negicc::PipelineConfig pc_no_in = make_pipeline_config(no_in, AUTO_KNEE, 1.0f);
    const PrintContinuum* pc_src = ps.fitted ? ps.fitted : in.continuum;
    // The fallback crop's samples, at E and before the print (none: the log-average is metered).
    std::vector<negicc::Rgb> seed_pxs;
    if (ps.opts.fallback_crop && pc_src) {
      // Every 8th pixel of the inner crop each way, and no more than about kSeedSamples of them (a longer stride on a
      // larger crop): each bisection step sends every sample through the print's curves and table, on one thread.
      // Measured on one x86-64 core, a 60 MP frame's 22 steps: every 8th pixel (763 thousand samples) 2.9 to 3.4 s,
      // every 28th (62 thousand) 0.21 s, A0 0.0012 apart.
      constexpr double kSeedSamples = 65536.0;
      const InnerCrop& c = fr.inner_crop();
      const int stride = std::max(8, (int)std::ceil(std::sqrt((double)c.w * (double)c.h / kSeedSamples)));
      seed_pxs = sample_crop_corrected(frame, c, m, AUTO_KNEE, stride);
      // The samples that are not picture are left out, by the fits' two limits (fit_curves.h; the film base reads n0
      // at E), unless that would leave under a quarter of them:
      //   - the holder, green more than kHolderCellStops below the base. Opaque, it prints at the paper's white at
      //     every A, so the seed's highlight terms read highlights that stay blown, and A0 rises until the seed's
      //     floor holds it, with the picture several stops too dark;
      //   - film at the base's level, green and blue within kBaseCellStops below the base or above it: rebate, gaps
      //     and bare light, and a picture's own unexposed film. It prints black, and the seed's 8-stop floor only
      //     bounds what it adds: A0 falls and the picture's highlights reach the paper's white.
      // Both on any base. The fits leave the second kind out on a rebate base alone (fallback_picture_cells), which
      // keeps a statistical base's thinnest cells for their curves. A metering loses no constraint with them, and on
      // a frame with rebate in it the base a print takes is as a rule the rebate's level whatever its source: a
      // capture is unexposed film as the rebate is, and a caller holds any other base no darker than the inner crop's
      // thinnest film (raise_base_to_print_floor). With the holder alone left out, a frame holding both kinds is
      // metered further off than with neither, where the two partly cancel.
      // Measured on synthetic frames only (search_bootstrap_test's). A low-key frame prints darker for it, its
      // unexposed film left out as rebate is: to be measured on scans before a caller turns the seed on (#657).
      const float holder_lim = (float)pc_src->n0 * std::exp2(-kHolderCellStops);
      const float base_lim = (float)pc_src->n0 * std::exp2(-kBaseCellStops);
      std::vector<negicc::Rgb> picture;
      picture.reserve(seed_pxs.size());
      for (const negicc::Rgb& v : seed_pxs)
        if (v.g > holder_lim && !(v.g >= base_lim && v.b >= base_lim)) picture.push_back(v);
      if (picture.size() >= std::max<size_t>(16, seed_pxs.size() / 4)) seed_pxs.swap(picture);
    }
    bool at_end = false;
    if (!seed_pxs.empty()) {
      std::vector<negicc::Rgb> mapped(seed_pxs.size()), disp(seed_pxs.size());
      double lo = in.a_lo, hi = in.a_hi;
      bool rose = false, fell = false;
      for (int it = 0; it < 22; ++it) {
        const double mid = 0.5 * (lo + hi);
        pc_src->apply_trc_at(mid, nullptr, seed_pxs.data(), mapped.data(), (int)seed_pxs.size());
        for (size_t i = 0; i < seed_pxs.size(); ++i) {
          disp[i] = negicc::to_display(
              pc_no_in, negicc::pcs_to_linear_srgb_pre_shoulder(negicc::apply_profile(no_in, mapped[i])));
        }
        if (quantile_exposure_stops(disp) < 0.0) {
          lo = mid;
          rose = true;
        } else {
          hi = mid;
          fell = true;
        }
      }
      a0 = 0.5 * (lo + hi);
      // Every step went one way: A0 is at an end of the range. Said here, since 22 halvings end within the 1e-6
      // below only on a range narrower than 8.4 (the built-in bundles' are 5.1 to 6.3 wide).
      at_end = !(rose && fell);
    } else {
      uint16_t px[3];
      for (int c = 0; c < 3; ++c) px[c] = (uint16_t)std::lround(std::clamp(st.log_avg_rgb[c], 0.0f, 1.0f) * 65535.0f);
      const negicc::Rgb corr = negicc::convert_pixel_corrected(pc_no_in, m, px);
      auto lstar = [&](double a) {
        if (pc_src) {
          negicc::Rgb mapped{};
          pc_src->apply_trc_at(a, nullptr, &corr, &mapped, 1);
          const negicc::Rgb lin = negicc::pcs_to_linear_srgb_pre_shoulder(negicc::apply_profile(no_in, mapped));
          return negicc::linear_srgb_to_lab(negicc::to_display(pc_no_in, lin)).L;
        }
        ps.set_curves_at(a);
        const negicc::PipelineConfig pc = make_pipeline_config(ps.prof.data, AUTO_KNEE, 1.0f);
        return negicc::linear_srgb_to_lab(negicc::convert_pixel_display(pc, m, px)).L;
      };
      double lo = in.a_lo, hi = in.a_hi;
      for (int it = 0; it < 60; ++it) {
        const double mid = 0.5 * (lo + hi);
        if (lstar(mid) > 50.0f) lo = mid; else hi = mid;
      }
      a0 = 0.5 * (lo + hi);
    }
    cr.a0_at_range_end = at_end || a0 - in.a_lo < 1e-6 || in.a_hi - a0 < 1e-6;
  }
  cr.a0 = ps.a0 = a0;
  return true;
}

// The bootstrap: the render at A0, or with ContinuousPrint::boot_h above 0 the mean field of the renders at A0 - h, A0
// and A0 + h; its L* is the frame's lightness target.
bool bootstrap_print_lightness(PrintSearchState& ps) {
  const ContinuousPrint& in = ps.in;
  ContinuousPrintResult& cr = ps.cr;
  SearchFrame& fr = ps.fr;
  const float E = ps.E;
  const double a0 = ps.a0;
  const size_t n = ps.n;
  std::vector<uint8_t>& preview = ps.preview;
  std::vector<float>& mu1 = ps.mu1;
  std::vector<float>& sig1 = ps.sig1;
  std::vector<float>& mu = ps.mu;
  std::vector<float>& sg = ps.sg;

  std::vector<double> boot = {a0};
  if (in.boot_h > 0.0) boot = {a0 - in.boot_h, a0, a0 + in.boot_h};
  for (size_t k = 0; k < boot.size(); ++k) {
    // render_preview builds gain_curves at cur_a and update_correction evaluates gain_trc_eval at cur_a.
    ps.cur_a = std::clamp(boot[k], in.a_lo, in.a_hi);
    fr.render_preview(0, {E, 1.0f, 1.0f}, preview);
    // The render at A0 gives the correction the screening at A0 below aims with, as each bracket's bootstrap render
    // gives the scene's screening its correction.
    if (boot[k] == a0) fr.update_correction(0, {E, 1.0f, 1.0f}, preview);
    if (!fr.predict(preview, mu, sg)) return false;
    if (k == 0) {
      mu1.assign(mu.size(), 0.0f);
      sig1.assign(sg.size(), 0.0f);
    }
    for (size_t i = 0; i < mu.size(); ++i) {
      mu1[i] += mu[i] / boot.size();
      sig1[i] += sg[i] / boot.size();
    }
  }
  {
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) s += mu1[i * 3];
    cr.target_mean_l = (float)(s / n);
  }
  if (ps.opts.verbose) {
    const char* at_end = !cr.a0_at_range_end ? ""
                         : boot.size() > 1 ? " (A0 at an end of the range: bootstrap renders there share an A)"
                                           : " (A0 at an end of the range)";
    std::cout << "Print (continuous): A0 " << a0 << " (range " << in.a_lo << " to " << in.a_hi
              << "), above the knee at E = 1: " << 100.0f * cr.above_knee << " %, lightness target L* "
              << cr.target_mean_l << " from " << boot.size() << " render(s)" << at_end << "\n";
  }
  return true;
}

// The fixed point over (A, g, b), from g and b screened at A0 against the bootstrap field minus the correction of
// the render at A0 (the optimiser's wide grids, as the scene search screens its brackets). On a material whose gains
// change no colour (ContinuousPrint::gains_held) g and b are held at 1 and only A is searched.
bool run_print_loop(PrintSearchState& ps) {
  constexpr double kContinuousStep = 0.1, kContinuousTol = 0.001;
  const ContinuousPrint& in = ps.in;
  const ParamSearchOptions& opts = ps.opts;
  ContinuousPrintResult& cr = ps.cr;
  SearchFrame& fr = ps.fr;
  const float E = ps.E;
  const double a0 = ps.a0;
  const size_t n = ps.n;
  std::vector<uint8_t>& preview = ps.preview;
  const std::vector<float>& mu1 = ps.mu1;
  const std::vector<float>& sig1 = ps.sig1;
  std::vector<float>& mu = ps.mu;
  std::vector<float>& sg = ps.sg;
  auto set_curves_at = [&](double a) { ps.set_curves_at(a); };

  cr.gains_held = in.gains_held;
  fr.set_pins(in.gains_held ? PIN_E | PIN_G | PIN_B : PIN_E, E, 1.0f, 1.0f);
  float e_bounds[3] = {E, E, E};
  ConversionParams curr{E, 1.0f, 1.0f, 1.0f};
  {
    if (in.continuum) ps.cur_a = a0;
    else set_curves_at(a0);
    ConversionParams scr;
    fr.search(0, mu1, sig1, nullptr, e_bounds, scr);
    curr.g = scr.g;
    curr.b = scr.b;
  }
  // Every step visited: its A, parameters, residual, predicted field and its shares clipped at black and at white (the
  // step kept is chosen among them after the loop).
  std::vector<Visited>& visited = ps.visited;
  static const float kCeil[3] = {255.0f, 255.0f, 255.0f};
  double a = a0;
  float prev_err = INFINITY;
  for (int it = 0; it < std::max(1, opts.print_max_steps); ++it) {
    set_curves_at(a);
    fr.render_preview(0, curr, preview);
    fr.update_correction(0, curr, preview);
    if (!fr.predict(preview, mu, sg)) return false;
    for (size_t i = 0; i < n; ++i) {
      mu[i * 3] = mu1[i * 3];
      sg[i * 3] = sig1[i * 3];
    }
    const float err = fr.residual(preview, mu, sg);
    cr.steps = it + 1;
    // The step's shares of the inner crop with a channel black-clipped and with a channel white-clipped, from one clip
    // pass (percent).
    const ClipStats cs = fr.highlight_clip(0, {curr}, kCeil)[0];
    visited.push_back({a, curr, err, cs.black_any, cs.white_clip, mu, sg, fr.last_neutral_p()});
    if (opts.verbose) {
      std::cout << "  continuous step " << it + 1 << ": A " << a << " g " << curr.g << " b " << curr.b << " residual "
                << err << " black " << cs.black_any << " % white " << cs.white_clip << " %\n";
    }
    if (std::isfinite(prev_err) && std::fabs(err - prev_err) <= TOL_REL_ERR * prev_err) {
      cr.converged = true;
      cr.stopped_by = "residual";
      break;
    }
    prev_err = err;
    // The last step allowed: its result is scored above, and a further move would be neither rendered nor scored.
    if (it + 1 >= std::max(1, opts.print_max_steps)) break;
    // A by a scan of its range then golden section; at each A, g and b by the optimiser (E pinned). Every A tried is
    // aimed at the field minus the correction measured at this step's A above: update_correction keys it by the
    // print's one target, whose curves change with A, and it is not measured again at each A (that would take a
    // render each), so the line search takes the correction to change little across the A it tries.
    ConversionParams gb;
    auto loss = [&](double x, ConversionParams& p) {
      // With continuum set, fr.search scores candidates via gain_trc_eval (which reads ps.cur_a) and does not read
      // ps.prof.in_trc, avoiding ~150-250 full 3 x 65536 table rebuilds per frame.
      if (in.continuum) ps.cur_a = x;
      else set_curves_at(x);
      return fr.search(0, mu, sg, &curr, e_bounds, p);
    };
    // Bracket the minimum: from the current A, steps of kContinuousStep downhill, within the range. When both
    // neighbours are lower, each side is marched and the lower of the two brackets kept.
    auto clampA = [&](double x) { return std::clamp(x, in.a_lo, in.a_hi); };
    struct Bracket { double lo, hi; float f; };
    auto march = [&](double x0, float f0, double dir) {
      double xm = x0, xo = clampA(x0 - dir * kContinuousStep);
      float fm = f0;
      double xn = clampA(xm + dir * kContinuousStep);
      float fn = xn == xm ? fm : loss(xn, gb);   // at an end of the range: no step to take
      while (fn < fm && xn != xm) {
        xo = xm;
        xm = xn;
        fm = fn;
        xn = clampA(xm + dir * kContinuousStep);
        if (xn == xm) break;
        fn = loss(xn, gb);
      }
      return Bracket{std::min(xo, xn), std::max(xo, xn), fm};
    };
    const double x0 = clampA(a);
    const float f0 = loss(x0, gb);
    const double xl0 = clampA(x0 - kContinuousStep), xr0 = clampA(x0 + kContinuousStep);
    // At an end of the range a neighbour is x0 itself: its loss is f0, not computed again.
    const float fl0 = xl0 == x0 ? f0 : loss(xl0, gb), fr0 = xr0 == x0 ? f0 : loss(xr0, gb);
    Bracket br{xl0, xr0, f0};
    if (fl0 < f0 && fr0 < f0) {
      const Bracket left = march(xl0, fl0, -1.0), right = march(xr0, fr0, 1.0);
      br = left.f <= right.f ? left : right;
    } else if (fl0 < f0) {
      br = march(xl0, fl0, -1.0);
    } else if (fr0 < f0) {
      br = march(xr0, fr0, 1.0);
    }
    double lo = br.lo, hi = br.hi;
    const double phi = 0.6180339887498949;   // (sqrt(5) - 1) / 2: golden-section search (Kiefer, 1953)
    double x1 = hi - phi * (hi - lo), x2 = lo + phi * (hi - lo);
    float f1 = loss(x1, gb), f2 = loss(x2, gb);
    while (hi - lo > kContinuousTol) {
      if (f1 <= f2) {
        hi = x2;
        x2 = x1;
        f2 = f1;
        x1 = hi - phi * (hi - lo);
        f1 = loss(x1, gb);
      } else {
        lo = x1;
        x1 = x2;
        f1 = f2;
        x2 = lo + phi * (hi - lo);
        f2 = loss(x2, gb);
      }
    }
    const double next_a = 0.5 * (lo + hi);
    ConversionParams next;
    loss(next_a, next);
    cr.last_move[0] = (float)(std::fabs(next_a - a) / kStopDensity);
    cr.last_move[1] = std::fabs(next.g - curr.g);
    cr.last_move[2] = std::fabs(next.b - curr.b);
    const float move = cr.last_move[0] + cr.last_move[1] + cr.last_move[2];
    // The parameters hold still: the loop stops at this step and the move is left untaken (last_move records it), so
    // the result is a step that was rendered and scored. Taking it cost a preview, an inference and a clip pass for a
    // step within TOL_PARAM of this one. SearchFrame::fixed_point stops the same way from its second step on; this
    // loop also at its first.
    if (move <= TOL_PARAM) {
      cr.converged = true;
      cr.stopped_by = "parameters";
      break;
    }
    a = next_a;
    curr.g = next.g;
    curr.b = next.b;
  }
  return true;
}

// The step kept: the lowest residual among the visited steps whose clipping at both ends (black share plus white
// share) is within kToneClipAllowance of the least visited (the first visited on a tie). The search's path does not
// depend on it.
void select_best_print_step(PrintSearchState& ps) {
  const std::vector<Visited>& visited = ps.visited;
  auto clipped = [](const Visited& v) { return v.black + v.white; };
  float least_clipped = INFINITY;
  for (const Visited& v : visited) least_clipped = std::min(least_clipped, clipped(v));
  const float allow = least_clipped + (float)(kToneClipAllowance * 100.0);   // the clip pass counts in percent
  size_t kept = 0;
  for (size_t i = 0; i < visited.size(); ++i)
    if (clipped(visited[i]) <= allow && (clipped(visited[kept]) > allow || visited[i].err < visited[kept].err))
      kept = i;
  ps.kept = kept;
}

// The print's own curve fit at the step kept (fit_print_curves), on the frame's grid with that step's field and the
// neutral head's p: on a result, the step kept becomes the fitted print (its A, g and b), and every later render reads
// the print with its curves (PrintSearchState::fitted). A fallback leaves the step kept as it was.
bool fit_print_at_kept(PrintSearchState& ps) {
  const ContinuousPrint& in = ps.in;
  const ParamSearchOptions& opts = ps.opts;
  const FrameStats& st = ps.fr.stats();
  Visited& v = ps.visited[ps.kept];
  PrintCurveFitData d;
  d.continuum = in.continuum;
  d.prof = &ps.prof.data;
  d.merged = ps.fr.input_matrix();
  d.grid = st.grid.data();
  d.n = (int)(st.grid.size() / 3);
  d.grid_w = st.grid_w;
  d.has_film_base = opts.film_base_rgb_d || opts.film_base_rgb;
  for (int c = 0; c < 3 && d.has_film_base; ++c)
    d.film_base[c] = opts.film_base_rgb_d ? (float)opts.film_base_rgb_d[c] : opts.film_base_rgb[c];
  d.fallback_crop = opts.fallback_crop;
  d.film_base_is_rebate = opts.film_base_is_rebate;
  d.mu = v.mu;
  d.sigma = v.sg;
  d.neutral_p = v.neutral_p;
  d.a = v.a;
  d.a_lo = in.a_lo;
  d.a_hi = in.a_hi;
  d.g = v.p.g;
  d.b = v.p.b;
  d.verbose = opts.verbose;
  d.frame = &ps.frame;
  d.crop = ps.fr.inner_crop();
  d.renderer = opts.renderer;
  ps.cr.fit = std::make_shared<CurveFitResult>();
  double a = v.a;
  float g = v.p.g, b = v.p.b;
  if (!fit_print_curves(d, in.curve_fit_options, *ps.cr.fit, ps.cr.curve, a, g, b)) return false;
  if (ps.cr.curve.active()) {
    ps.fitted_print = *in.continuum;
    ps.fitted_print.scene = ps.cr.curve;
    ps.fitted = &ps.fitted_print;
    v.a = a;
    v.p.g = g;
    v.p.b = b;
  }
  return true;
}

// The grid's cells (those of kept) through the print's real tables at A, the gains (1, g, b) and the curves of pc, the
// matrix m: L*, a*, b* per cell as the conversion renders it (n x 3; NaN in a cell not kept).
std::vector<double> print_cells_lab(const PrintContinuum& pc, const ProfileData& prof, const float m[9],
                                    const std::vector<uint16_t>& grid, const std::vector<size_t>& kept, double a,
                                    float g, float b) {
  std::vector<float> trc[3];
  const double gains[3] = {1.0, g, b};
  pc.trc_at(a, gains, trc);
  ProfileData p = prof;
  for (int c = 0; c < 3; ++c) {
    p.in_trc[c] = trc[c].data();
    p.in_trc_size[c] = (int)trc[c].size();
  }
  const PipelineConfig cfg = make_pipeline_config(p, AUTO_KNEE, 1.0f);
  std::vector<double> out(grid.size(), NAN);
  for (size_t i : kept) {
    const Lab l = linear_srgb_to_lab(to_display(cfg, convert_pixel_linear(cfg, m, &grid[3 * i])));
    out[3 * i] = l.L;
    out[3 * i + 1] = l.a;
    out[3 * i + 2] = l.b;
  }
  return out;
}

// The intent grid's cells of the print's preview at A and p, as the search reads them (trained_cells_lab): the cells
// the intent field is made on, through the print's tables as they are (its curves once fitted, its CLUT fit once
// composed).
std::vector<double> preview_cells_lab(PrintSearchState& ps, double a, const ConversionParams& p) {
  ps.set_curves_at(a);
  ps.fr.render_preview(0, p, ps.preview);
  const std::vector<float> lab = ps.fr.patch_lab(ps.preview);
  return std::vector<double>(lab.begin(), lab.end());
}

// The CLUT fit at the step kept (ContinuousPrint::fit_clut; fit_clut.h ClutFit), after the print's own
// curve fit where it ran. Its cells are the step kept's preview cells (preview_cells_lab), on which the field was
// predicted: s from them before the fit (cells0), the render r after it. The neutral head's q (its p^2) where the fit
// made a curve, on the cells the fit weighs (those it takes on a fallback crop, 2 < L* < 92 in its own render through
// the grid before the fit). The field held from the step kept. All at the precision the sidecar records them. The
// CLUT fit is composed into the search's own table (so the rest of the search reads the print with it) and handed on in
// cr.
bool clut_fit_print_at_kept(PrintSearchState& ps, const std::vector<double>& cells0, double a0, float g0, float b0) {
  const Clock::time_point t0 = Clock::now();
  const ContinuousPrint& in = ps.in;
  const ParamSearchOptions& opts = ps.opts;
  const FrameStats& st = ps.fr.stats();
  const Visited& v = ps.visited[ps.kept];
  const size_t n = st.grid.size() / 3;
  if (!in.continuum || n == 0 || v.mu.size() != n * 3 || v.sg.size() != n * 3) {
    std::cerr << "ERROR! The CLUT fit: the print's field does not match the frame's grid" << std::endl;
    return false;
  }
  // The cells the fit takes: on a fallback crop those that are picture.
  float film_base[3] = {0.0f, 0.0f, 0.0f};
  if (opts.film_base_rgb_d || opts.film_base_rgb) {
    for (int c = 0; c < 3; ++c)
      film_base[c] = opts.film_base_rgb_d ? (float)opts.film_base_rgb_d[c] : opts.film_base_rgb[c];
  } else {
    for (size_t i = 0; i < n; ++i)
      for (int c = 0; c < 3; ++c) film_base[c] = std::max(film_base[c], (float)st.grid[i * 3 + c]);
  }
  std::vector<size_t> kept;
  if (opts.fallback_crop) kept = fallback_picture_cells(st.grid.data(), n, film_base, opts.film_base_is_rebate);
  if (kept.empty())
    for (size_t i = 0; i < n; ++i) kept.push_back(i);
  const bool fitted = ps.cr.curve.active();
  const std::vector<double> lab0 =
      fitted ? print_cells_lab(*in.continuum, ps.prof.data, ps.m, st.grid, kept, a0, g0, b0) : std::vector<double>();
  std::vector<double> lab1 = fitted ? preview_cells_lab(ps, v.a, v.p) : cells0;
  if (cells0.size() != n * 3 || lab1.size() != n * 3) {
    std::cerr << "ERROR! The CLUT fit: the preview's cells do not match the frame's grid" << std::endl;
    return false;
  }
  // The field as recorded, and the cells.
  std::vector<float> mu(v.mu), sg(v.sg);
  for (size_t k = 0; k < n * 3; ++k) {
    mu[k] = (float)as_recorded(mu[k], kFieldMuFormat);
    sg[k] = (float)as_recorded(sg[k], kFieldSigmaFormat);
  }
  auto cells = std::make_shared<ClutFitCells>();
  cells->n = (int)n;
  cells->s = as_recorded(clut_fit_chroma_scale((int)n, cells0.data(), v.mu.data(), v.sg.data()), kClutFitScaleFormat);
  for (double& x : lab1) x = as_recorded(x, kClutFitLabFormat);
  cells->lab = std::move(lab1);
  if (fitted && v.neutral_p.size() == n) {
    cells->q.assign(n, 0.0);
    for (size_t i : kept) {
      const double p = std::clamp((double)v.neutral_p[i], 0.0, 1.0);
      if (lab0[3 * i] > 2.0 && lab0[3 * i] < 92.0) cells->q[i] = as_recorded(p * p, kClutFitQFormat);
    }
  }
  ClutFit clut_fit;
  if (!clut_fit.build(*cells, mu.data(), sg.data())) {
    if (in.fit_clut_required) {
      std::cerr << "ERROR! The CLUT fit has no usable cell (--fit_clut off converts without it)" << std::endl;
      return false;
    }
    log_warn("the CLUT fit has no usable cell; the print is written without it\n");
    return true;
  }
  if (!clut_fit_profile_table(clut_fit, ps.prof.data, ps.prof.clut)) {
    std::cerr << "ERROR! The CLUT fit: the print profile has no table it can be composed into" << std::endl;
    return false;
  }
  ps.prof.rebind_pointers();
  ps.cr.clut_fit_cells = cells;
  ps.cr.clut_fit_mu = std::move(mu);
  ps.cr.clut_fit_sigma = std::move(sg);
  ps.cr.clut_fit_table = ps.prof.clut;
  ps.cr.clut_fit_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  return true;
}

// --probe_intent: what the network predicts from the print at the result's g, b and A moved by each probe stop
// (stops of printing exposure, A + stop log10 2); written beside the search, which goes on to convert. Each record's
// e is the search's E, in its units as the scene probe's: e_norm on TriLED (the base at n0), 1 on white light, where
// the search runs on M_frame itself (has_crosstalk false); the result's E is 1 on both. As in the scene probe, each
// record's predicted is the network's own prediction and the file's target_L the mean L* of the lightness target
// the search held.
bool write_print_probe(PrintSearchState& ps) {
  const ContinuousPrint& in = ps.in;
  const ParamSearchOptions& opts = ps.opts;
  SearchFrame& fr = ps.fr;
  const FrameStats& st = fr.stats();
  const ConversionParams best = ps.visited[ps.kept].p;
  const double best_a = ps.visited[ps.kept].a;
  std::vector<uint8_t>& preview = ps.preview;
  std::vector<float>& mu = ps.mu;
  std::vector<float>& sg = ps.sg;

  nlohmann::json recs = nlohmann::json::array();
  for (const float stop : opts.probe_stops) {
    const double ap = std::clamp(best_a + stop * kStopDensity, in.a_lo, in.a_hi);
    const double applied_stop = (ap - best_a) / kStopDensity;
    ps.set_curves_at(ap);
    fr.render_preview(0, best, preview);
    if (!fr.predict(preview, mu, sg)) return false;
    const std::vector<float> lab = fr.patch_lab(preview);
    recs.push_back({{"kind", "params"}, {"stop", applied_stop}, {"requested_stop", stop}, {"a", ap}, {"e", best.e},
                    {"g", best.g}, {"b", best.b}, {"predicted", probe_mean3(mu)}, {"sigma", probe_mean3(sg)},
                    {"render", probe_mean3(lab)}, {"mu", mu}, {"sigma_cells", sg}, {"render_cells", lab}});
  }
  const nlohmann::json doc = {{"search", "print"}, {"grid_w", st.grid_w}, {"grid_h", st.grid_h},
                              {"e_norm", ps.e_norm}, {"has_crosstalk", ps.bundle.has_crosstalk}, {"a", best_a},
                              {"target_L", ps.cr.target_mean_l}, {"records", recs}};
  if (!write_probe_file(opts.probe_path, doc, recs.size(), opts.verbose)) return false;
  return true;
}

// The crop's share with a channel above 1 that the print cuts (above 1.002 linear, a margin over the paper's white,
// whose sRGB values relative to the paper are 1.0001, 1.0000, 0.9994), and its share at the paper's white, in the
// picture the conversion writes (g and b in the curves, the matrix at E alone), at the step kept.
void measure_print_white(PrintSearchState& ps, const GainCurves& gain_curves) {
  const negicc::RgbView& frame = ps.frame;
  const ParamSearchOptions& opts = ps.opts;
  SearchFrame& fr = ps.fr;
  const ConversionParams best = ps.visited[ps.kept].p;
  SolverConfig sc;
  sc.prof = &ps.prof.data;
  sc.knee = AUTO_KNEE;
  sc.gain_curves = &gain_curves;
  float mb[9];
  std::vector<float> trc[3];
  const negicc::PipelineConfig white_cfg = candidate_config(sc, fr.input_matrix(), {best.e, best.g, best.b}, mb, trc);
  const InnerCrop& c0 = fr.inner_crop();
  auto share = [&](float ceil, float out3[3]) {
    std::vector<float> hc(5, 0.0f);
    negicc::HighlightClipArgs ha{};
    ha.in_view = &frame;
    ha.width = frame.width;
    ha.height = frame.height;
    ha.crop = {c0.x0, c0.y0, c0.w, c0.h};
    ha.matrices = mb;
    ha.n = 1;
    ha.cfg = white_cfg;
    for (int c = 0; c < 3; ++c) ha.ceil_lin[c] = ceil;
    ha.out = hc.data();
    if (opts.renderer) opts.renderer->highlight_clip(ha); else negicc::cpu_highlight_clip(ha);
    for (int c = 0; c < 3; ++c) out3[c] = hc[c] / 100.0f;   // highlight_clip's percent, as a share
  };
  if (opts.renderer) opts.renderer->bind_frame(frame);
  share(1.002f, ps.cr.above_white);
  share(kPrintAtWhiteLin, ps.cr.at_white);
}

}  // namespace

// The print's search on the frame pf, its time counted from t0 (DESIGN.md 5.6): the print's exposure
// (meter_print_exposure), the lightness target (bootstrap_print_lightness), the loop over (A, g, b) (run_print_loop)
// and the step kept (select_best_print_step).
static bool search_print_material(PrintFrame& pf, const ProfileBundle& bundle, const ParsedFilmProfile& print_base,
                                  const ContinuousPrint& in, DinoV3Engine& engine, const negicc::RgbView& frame,
                                  const ParamSearchOptions& opts, Clock::time_point t0, ParamSearchResult& out,
                                  ContinuousPrintResult& cr) {
  cr = ContinuousPrintResult{};
  ProfileBundle& pb = pf.pb;
  pb.targets[0].film_prof = print_base;
  ParsedFilmProfile& prof = pb.targets[0].film_prof;
  // The print at A: its input tables at A (cur_a), without gains, in prof (PrintSearchState::set_curves_at). Every
  // render and optimiser pass at (A, g, b) puts g and b into the tables at cur_a, after the knee, with the matrix at E
  // alone (gain_curves), as the conversion renders the print, so the search scores the picture the conversion writes.
  double cur_a = 0.0;
  const PrintContinuum* fitted = nullptr;   // the print with its own fitted curves, once fitted (fit_print_at_kept)
  const GainCurves gain_curves = [&](float g, float b, std::vector<float> trc[3]) {
    const double gains[3] = {1.0, g, b};
    if (fitted) fitted->trc_at(cur_a, gains, trc);
    else in.trc_at(cur_a, gains, trc);
  };
  const GainTrcEval gain_trc_eval = [&](float g, float b, const negicc::Rgb* in_px, negicc::Rgb* out_px, int n) {
    const double gains[3] = {1.0, g, b};
    if (fitted) fitted->apply_trc_at(cur_a, gains, in_px, out_px, n);
    else in.continuum->apply_trc_at(cur_a, gains, in_px, out_px, n);
  };
  out = ParamSearchResult{};
  SearchFrame fr(pb, engine, opts.verbose, opts.max_steps, out);
  fr.set_renderer(opts.renderer);
  fr.set_gain_curves(&gain_curves, in.continuum ? &gain_trc_eval : nullptr);
  fr.set_shoulder(1.0f, false);   // a print keeps no highlight shoulder (the paper rolls off to its white)
  fr.set_frame(frame, pf.crop, pf.stats);
  // Kept for a scene of the same frame searched at the print's exposure (search_scene_at_print), as the scene's search
  // keeps its own.
  out.frame_stats = std::make_shared<FrameStats>(pf.stats);
  out.frame_stats_view = frame;
  out.frame_stats_crop_ratio = opts.crop_ratio;
  out.frame_stats_max_size = engine.max_size();
  out.frame_stats_patch = engine.patch_size();
  const FrameScale& scale = pf.scale;
  fr.set_frame_matrix(scale.frame_matrix, scale.e_norm);
  const float e_norm = fr.e_norm();
  out.e_norm = e_norm;
  for (int i = 0; i < 9; ++i) out.input_matrix[i] = scale.frame_matrix[i] / e_norm;
  frame_matrix_finite(out.input_matrix);
  for (int r = 0; r < 3; ++r) {
    out.row_scale[r] = frame_scaled(
        (scale.fb[r] > 0 ? (pb.normalization_target / scale.fb[r]) * scale.ratio_frame : 1.0f) / e_norm,
        "a row's scale");
  }
  PrintSearchState ps(pf, bundle, in, frame, opts, out, cr, prof, cur_a, fitted, fr);
  if (!meter_print_exposure(ps)) return false;
  if (!bootstrap_print_lightness(ps)) return false;
  if (!run_print_loop(ps)) return false;
  select_best_print_step(ps);
  // White light: the print's own curve fit at the step kept (not on a material whose gains are held); then the colour
  // CLUT fit, on the print before the fit (s) and after it.
  const double kept_a = ps.visited[ps.kept].a;
  const float kept_g = ps.visited[ps.kept].p.g, kept_b = ps.visited[ps.kept].p.b;
  const std::vector<double> cells0 =
      in.fit_clut ? preview_cells_lab(ps, kept_a, ps.visited[ps.kept].p) : std::vector<double>();
  if (ps.white_light && in.fit_curves && in.continuum && !in.gains_held && !fit_print_at_kept(ps)) return false;
  if (in.fit_clut && !clut_fit_print_at_kept(ps, cells0, kept_a, kept_g, kept_b)) return false;
  const ConversionParams best = ps.visited[ps.kept].p;
  const double best_a = ps.visited[ps.kept].a;
  const float best_err = ps.visited[ps.kept].err;
  const std::vector<float>& best_mu = ps.visited[ps.kept].mu;
  const std::vector<float>& best_sg = ps.visited[ps.kept].sg;
  if (!opts.probe_path.empty() && !write_print_probe(ps)) return false;
  ps.set_curves_at(best_a);
  measure_print_white(ps, gain_curves);
  const FrameStats& st = fr.stats();
  const bool white_light = ps.white_light;
  const float E = ps.E;
  if (!bundle.targets.empty() && !in.a_mid.empty()) {
    const int nearest = nearest_bracket(in.a_mid, best_a);
    if (nearest < 0 || (size_t)nearest >= bundle.targets.size()) {
      std::cerr << "ERROR! The print's bracket midpoints are not the bundle's brackets" << std::endl;
      return false;
    }
    out.target_idx = nearest;
    out.target_name = bundle.targets[nearest].name;
  } else if (!bundle.targets.empty()) {
    out.target_idx = 0;
    out.target_name = bundle.targets[0].name;
  } else {
    out.target_idx = -1;
    out.target_name.clear();
  }
  out.params = {frame_scaled(white_light ? E : E / e_norm, "the result's E"), best.g, best.b,
                best.shoulder};   // as search_conversion_params
  out.residual = best_err;
  out.status = cr.converged ? FixedPointStatus::kConverged : FixedPointStatus::kMaxIters;
  out.intent_mu = best_mu;
  out.intent_sigma = best_sg;
  out.intent_grid_w = st.grid_w;
  out.intent_grid_h = st.grid_h;
  out.intent_params = best;
  out.g_lo = st.g_lo;
  out.g_hi = st.g_hi;
  cr.a = best_a;
  fr.write_timings();
  out.total_time = Clock::now() - t0;
  return true;
}

bool search_print_continuous(const ProfileBundle& bundle, const PrintMaterialSearch& print,
                             DinoV3Engine& engine, const negicc::RgbView& frame, double scan_shutter_s,
                             double scan_iso, const ParamSearchOptions& opts) {
  const AuditScope audit_scope;  // PassAudit (neg_process --check_renderer)
  const Clock::time_point t0 = Clock::now();
  const PrintMaterialSearch& p = print;
  if (!p.print_base || !p.in || !p.out || !p.res || !p.print_base->data.has_profile ||
      !p.in->trc_at || !std::isfinite(p.in->a_lo) || !std::isfinite(p.in->a_hi) || !(p.in->a_hi > p.in->a_lo)) {
    std::cerr << "ERROR! The continuous print search needs a bundle's print (its grey balance curve)" << std::endl;
    return false;
  }
  PrintFrame pf;
  pf.pb = bundle;
  pf.pb.targets.resize(1);
  pf.crop = compute_inner_crop(frame.width, frame.height, opts.crop_ratio);
  compute_frame_stats(frame, opts.crop_ratio, engine.max_size(), engine.patch_size(), pf.stats);
  pf.scale = frame_scale(pf.pb, (float)scan_shutter_s, (float)scan_iso, opts);
  return search_print_material(pf, bundle, *p.print_base, *p.in, engine, frame, opts, t0, *p.out, *p.res);
}

bool search_scene_at_print_search(const ProfileBundle& bundle, const PrintMaterialSearch& print, DinoV3Engine& engine,
                                  const negicc::RgbView& frame, double scan_shutter_s, double scan_iso,
                                  const ParamSearchOptions& print_opts, const ParamSearchOptions& scene_opts,
                                  ParamSearchResult& out) {
  if (!print.in || !print.out || !print.res) {
    std::cerr << "ERROR! The scene at the print's exposure needs the print's search" << std::endl;
    return false;
  }
  if (!search_print_continuous(bundle, print, engine, frame, scan_shutter_s, scan_iso, print_opts)) return false;
  const ParamSearchResult& pres = *print.out;
  PrintExposure px;
  px.a = print.res->a;
  px.boot_h = print.in->boot_h;   // the scene's bootstrap takes the print's spread
  if (scene_opts.pin_target >= 0) {   // --target: the print's exposure on that bracket
    if (!print_exposure_at_bracket(print.in->a_mid, px.a, scene_opts.pin_target, px.t, px.e)) {
      std::cerr << "WARNING! The given bracket has no mid grey on the print, so its A " << px.a
                << " has no exposure there; the scene's own search sets the exposure" << std::endl;
      return search_conversion_params(bundle, engine, frame, scan_shutter_s, scan_iso, scene_opts, out);
    }
    px.bracket_given = true;
  } else if (!print_exposure_position(print.in->a_mid, px.a, px.t, px.e)) {
    std::cerr << "WARNING! The brackets' mid greys on the print do not rise from bracket to bracket, so its A "
              << px.a << " has no place between them; the scene's own search sets the exposure"
              << std::endl;
    return search_conversion_params(bundle, engine, frame, scan_shutter_s, scan_iso, scene_opts, out);
  }
  if (!search_scene_at_print(bundle, engine, frame, scan_shutter_s, scan_iso, scene_opts, px,
                             static_cast<const FrameStats*>(pres.frame_stats.get()), out))
    return false;
  // The record's inferences and times: the print's search and the scene's together.
  out.inferences += pres.inferences;
  out.render_time += pres.render_time;
  out.infer_time += pres.infer_time;
  out.search_time += pres.search_time;
  out.residual_time += pres.residual_time;
  out.total_time += pres.total_time;
  return true;
}

bool solve_print_knobs(const PrintProfile& print, double a0, float g0, float b0, float brightness_stops, float tint_a,
                       float warmth_b, PrintKnobResult& out) {
  out = PrintKnobResult{};
  if (print.continuum.g.apd[1].empty() || !print.prof.data.has_profile) return false;   // no print
  auto print_at = [&print](double a, double g, double b, ParsedFilmProfile& prof) {
    prof = print.prof;
    const double gains[3] = {1.0, g, b};
    print.continuum.set_curves_at(a, prof, gains);
  };
  bool have_u_max = false;
  int cached_k[3] = {-1, -1, -1};
  double cached_u_max[3][2] = {};
  auto entries_at = [&print, &have_u_max, &cached_k, &cached_u_max](double a, double g, double b, const int k[3],
                                                                    float e[3][2]) {
    const double gains[3] = {1.0, g, b};
    if (!print.continuum.scene.active()) {
      print.continuum.trc_entries_at(a, gains, k, e);
      return;
    }
    if (!have_u_max || cached_k[0] != k[0] || cached_k[1] != k[1] || cached_k[2] != k[2]) {
      print.continuum.scene_u_max_at(k, cached_u_max);
      for (int c = 0; c < 3; ++c) cached_k[c] = k[c];
      have_u_max = true;
    }
    print.continuum.trc_entries_at_u_max(a, gains, k, cached_u_max, e);
  };
  return solve_print_knobs(print_at, entries_at, a0, g0, b0, print.continuum.a_lo(), print.continuum.a_hi(),
                           brightness_stops, tint_a, warmth_b, out, print.gains_held);
}

ContinuousPrint continuous_print(const PrintContinuum& pc, bool gains_held) {
  ContinuousPrint in;
  const PrintContinuum* p = &pc;
  in.trc_at = [p](double a, const double gains[3], std::vector<float> trc[3]) { p->trc_at(a, gains, trc); };
  in.a_lo = pc.a_lo();
  in.a_hi = pc.a_hi();
  in.a_mid = pc.a_mid;
  in.gains_held = gains_held;
  in.continuum = p;
  return in;
}

}  // namespace negicc
