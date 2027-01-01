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


// neg_process conversion solving, full-resolution pixel conversion, skin stage, and image/sidecar export
// (solve, convert, skin, write).

#include <lcms2.h>
#include <omp.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "libraw/libraw.h"
#include "common.h"
#include "convert/skin_stage.h"
#include "print/print_clf.h"
#include "profiles/embedded_data.h"
#include "output/image_writer.h"
#include "output/sidecar.h"
#include "cli/cli_internal.h"
#include "nlohmann/json.hpp"

// ---- solve: Scan in, Conversion out ---------------------------------------------------------------------------------
// The conversion parameters: E, g and b, the matrix, the bracket's profile, the shoulder and the tone check, and
// the choice between the search's result and its shadow alternative.

// With a bundle, E, g and b are the station's (the search's, and what -E, --gain_g and --gain_b take): the
// conversion is the station's, the bundle's merged matrix (crosstalk, film base and the scan's exposure ratio)
// scaled per row by E, E*g and E*b, so neg_process renders what the companion application renders. row_scale
// turns them into the absolute exposure and gains on the crosstalk (the sidecar's matrix.*) and back.
// station_base is that merged matrix and row_scale its rows' scales; both are left as they are without a bundle.
static void bundle_station_base(Setup& s, Scan& scan, float station_base[9], double row_scale[3]) {
  negicc::ProfileBundle& bundle = s.bundle;
  LibRaw* proc = scan.proc.get();
  if (s.is_bundle) {
    double scan_shutter_s = negicc::kDefaultScanShutterS, scan_iso = negicc::kDefaultScanIso;
    scan.scan_exposure(*proc, scan_shutter_s, scan_iso);
    negicc::compute_station_merged_matrix(bundle, scan_shutter_s, scan_iso, scan.film_base_rgb(),
                                  scan.film_base_rgb() != nullptr, station_base, nullptr, row_scale);
  }
}

// The station's E, g and b: the conversion's matrix (station_base scaled per row) and its absolute exposure and gains.
static void apply_station(Conversion& c, const float station_base[9], const double row_scale[3], float e, float g,
                          float b) {
  c.station_params = std::array<float, 3>{e, g, b};
  negicc::candidate_matrix(station_base, e, g, b, c.merged_matrix);
  c.exposure_comp = (float)(row_scale[0] * (double)e);
  c.gain_g = (float)(row_scale[1] / row_scale[0] * (double)g);
  c.gain_b = (float)(row_scale[2] / row_scale[0] * (double)b);
}

// What the conversion needs before it solves: with a bundle and no search, --target and -E (an internal error
// otherwise); without a bundle, the film profile given. False when it is missing.
static bool check_solve_inputs(Setup& s, Conversion& c) {
  if (s.is_bundle && !s.bundle_search) {
    // Without the search a bundle converts with the given values: prepare runs the search unless --target, -E and
    // both gains are all given.
    if (s.manual_target_idx < 0 || !s.exposure_given) {
      negicc::log_error("Internal error: a bundle conversion without the search lacks --target or -E\n");
      return false;
    }
  } else if (!s.is_bundle) {
    if (!s.film_prof_arg.empty() && !negicc::load_film_profile(s.film_prof_arg, c.film_prof)) {
      negicc::log_error("Cannot load film profile %s\n", negicc::control_escaped(s.film_prof_arg).c_str());
      return false;
    }
  }
  return true;
}

// The knobs' result, when they were solved.
static void log_knobs(const Options& o, const Scan& scan) {
  if (!scan.cand.has_knob_res) return;
  negicc::log_info("Knobs (brightness %+.2f, tint %+.2f, warmth %+.2f%s): grey L*=%.2f a*=%.2f b*=%.2f -> E %.4f g %.4f "
           "b %.4f\n",
           o.brightness, o.tint, o.warmth, scan.cand.knob_res.limited ? ", limited" : "",
           scan.cand.knob_res.grey_lab[0], scan.cand.knob_res.grey_lab[1], scan.cand.knob_res.grey_lab[2],
           scan.cand.knob_res.e, scan.cand.knob_res.g, scan.cand.knob_res.b);
}

// The search's result (Scan::has_auto_res): its bracket and its E, g and b, moved by the knobs when given. quiet: the
// conversion without the knobs, for the tone stage's check, which logs nothing.
static void solve_from_auto(const Options& o, Setup& s, Scan& scan, Conversion& c, const float station_base[9],
                            const double row_scale[3], bool quiet) {
  const negicc::ProfileBundle& bundle = s.bundle;
  const negicc::ParamSearchResult& res = scan.cand.auto_res;
  c.bundle_target_idx = res.target_idx;
  c.bundle_target_name = res.target_name;
  if (c.bundle_target_idx >= 0 && (size_t)c.bundle_target_idx < bundle.targets.size()) {
    c.film_prof = active_profile(s, scan, c.bundle_target_idx);
  }
  // The search's E, g and b (after the curve fit's re-meter where the fit runs), moved by the knobs when
  // given, converted as the station converts them (the sidecar's cli_equivalent reproduces it).
  const negicc::ConversionParams& p = scan.cand.params();
  const float fe = scan.cand.has_knob_res ? scan.cand.knob_res.e : p.e;
  const float fg = scan.cand.has_knob_res ? scan.cand.knob_res.g : p.g;
  const float fb = scan.cand.has_knob_res ? scan.cand.knob_res.b : p.b;
  apply_station(c, station_base, row_scale, fe, fg, fb);
  if (!quiet && !(s.has_cached_sidecar && s.cached_sidecar.is_auto)) {
    const std::string auto_label = res.target_name.empty() ? std::string("print") : negicc::control_escaped(res.target_name);
    negicc::log_info("Auto: %s E %.4f g %.4f b %.4f (resid %.4f, %s), %d inferences\n",
             auto_label.c_str(), res.params.e, res.params.g, res.params.b, res.residual,
             to_string(res.status), res.inferences);
    auto ms = [](std::chrono::steady_clock::duration d) {
      return (long long)std::chrono::duration_cast<std::chrono::milliseconds>(d).count();
    };
    negicc::log_info("Timings (ms): render %lld, infer %lld, residual %lld, search %lld, total %lld\n",
           ms(res.render_time), ms(res.infer_time), ms(res.residual_time), ms(res.search_time),
           ms(res.total_time));
  }
  if (quiet) {
    // The conversion without the knobs (Scan::has_plain), for the tone stage's check (solve logs it).
  } else {
    if (scan.cand.has_curve_params && scan.cand.curve_fit.fallback) {
      negicc::log_info("Curve fit fell back (%s): no curves; E %.4f g %.4f b %.4f on the bracket's profile\n",
               scan.cand.curve_fit.fallback, p.e, p.g, p.b);
    } else if (scan.cand.has_curve_params) {
      negicc::log_info("Fitted curves: E %.4f g %.4f b %.4f on the combined profile\n", p.e, p.g, p.b);
    }
    log_knobs(o, scan);
    if (!s.print_id.empty()) {
      // A print is made by its own search, which takes no -E, gains or --target: its A, g and b.
      // The bracket nearest the print's final A (after the knobs, their moved A), as the sidecar records it.
      const bool has_brackets = !s.print.continuum.a_mid.empty() && !bundle.targets.empty();
      const std::string loc =
          has_brackets
              ? "nearest " + negicc::control_escaped(bundle.targets[negicc::nearest_bracket(s.print.continuum.a_mid, s.print_a)].name)
              : std::string("bracketless, zero tilt");
      const char* unit_note = bundle.has_standard_density ? "" : " [synthetic neutral scale, not APD]";
      negicc::log_info("Print: A %.6g%s g %.9g b %.9g (E held; %s)%s\n\n", s.print_a, unit_note, fg, fb, loc.c_str(),
               scan.cand.has_knob_res ? ", moved by the knobs" : "");
    } else {
      negicc::log_info("Solved: -E %.9g --gain_g %.9g --gain_b %.9g --target %d\n\n", fe, fg, fb, c.bundle_target_idx);
    }
  }
}

// The single-bracket solver's result, as it ran: its grid, iterations, status and timings.
static void log_dino_solve(Setup& s, const Conversion& c, int max_iters) {
  std::string pins_str = "none";
  if (c.pin_mask != 0) {
    pins_str = "";
    if (c.pin_mask & negicc::PIN_E) pins_str += "E ";
    if (c.pin_mask & negicc::PIN_G) pins_str += "g ";
    if (c.pin_mask & negicc::PIN_B) pins_str += "b";
    if (!pins_str.empty() && pins_str.back() == ' ') pins_str.pop_back();
  }
  negicc::log_info("\nDINOv3 solver: grid %dx%d (%dx%d), backend %s, E_c %.3f, bounds [%.3f, %.3f], max iters %d, "
           "pins %s\n",
         c.dino_res.grid_w, c.dino_res.grid_h, c.dino_res.target_w, c.dino_res.target_h,
         s.engine.backend_name(), c.dino_res.e_center, c.dino_res.bounds_lo, c.dino_res.bounds_hi,
         max_iters, pins_str.c_str());
  if (c.dino_res.anchor_clamped) {
    negicc::log_warn("ANCHOR_CLAMPED (median L* 50 not reached within E_c 2^[-4, 4])\n");
  }
  negicc::log_info(" it      E      g      b   resid    L_L    L_a    L_b  clip%%  P_clip  P_anch       J\n");
  for (const auto& it : c.dino_res.iterations) {
    if (it.residual < 0.0f) {
      negicc::log_info("  %c  %5.3f  %5.3f  %5.3f       -  %5.3f  %5.3f  %5.3f  %5.2f  %6.3f  %6.3f  %6.3f\n",
             it.tag, it.e, it.g, it.b, it.loss_L, it.loss_a, it.loss_b, it.clip_pct,
             it.penalty_clip, it.penalty_anchor, it.objective);
    } else {
      negicc::log_info("  %c  %5.3f  %5.3f  %5.3f  %6.3f  %5.3f  %5.3f  %5.3f  %5.2f  %6.3f  %6.3f  %6.3f\n",
             it.tag, it.e, it.g, it.b, it.residual, it.loss_L, it.loss_a, it.loss_b, it.clip_pct,
             it.penalty_clip, it.penalty_anchor, it.objective);
    }
  }
  negicc::log_info("Status: %s after %d inferences (best it %d, resid %.3f)\n",
         c.dino_res.status.c_str(), c.dino_res.total_inferences, c.dino_res.best_iteration,
         c.dino_res.best_residual);
  negicc::log_info("Solved (relative): E %.3f g %.3f b %.3f\n",
         c.dino_res.solved_relative.e, c.dino_res.solved_relative.g, c.dino_res.solved_relative.b);
  negicc::log_info("Solved: -E %.9g --gain_g %.9g --gain_b %.9g\n", c.dino_res.solved_absolute.e,
           c.dino_res.solved_absolute.g, c.dino_res.solved_absolute.b);
  if (c.dino_res.solved_relative.g < 0.5f || c.dino_res.solved_relative.g > 2.0f ||
      c.dino_res.solved_relative.b < 0.5f || c.dino_res.solved_relative.b > 2.0f) {
    negicc::log_warn("GAIN_RANGE (relative g or b outside [0.5, 2.0])\n");
  }
  if (c.dino_res.best_iteration >= 0 && (size_t)c.dino_res.best_iteration + 1 < c.dino_res.iterations.size()) {
    const auto& bit = c.dino_res.iterations[c.dino_res.best_iteration + 1];
    float log2_ratio = (bit.e > 0.0f) ? std::log2(bit.e) : 0.0f;
    negicc::log_info("Penalties: clip %.3f (%.2f%% %s 2.50%%), anchor %.3f (log2(E/E_c) %+.3f)\n",
           bit.penalty_clip, bit.clip_pct, bit.clip_pct <= 2.5f ? "<=" : ">", bit.penalty_anchor, log2_ratio);
  }
  negicc::log_info("Timings (ms): views %.1f, render %.1f, infer %.1f, residual %.1f, search %.1f\n\n",
         c.dino_res.timing_views_ms, c.dino_res.timing_render_ms, c.dino_res.timing_infer_ms,
         c.dino_res.timing_residual_ms, c.dino_res.timing_search_ms);
}

// The single-bracket solver on an ICC profile (s.use_dino), or a previous run's result, then the knobs. False when
// it fails.
static bool solve_single_profile(const Options& o, Setup& s, Scan& scan, Conversion& c) {
  LibRaw* proc = scan.proc.get();
  const std::vector<int> unit_fb = {1, 1, 1};
  // The single-bracket solver, on an ICC profile (a bundle's search is the bundle search).
  if (!c.film_prof.data.has_profile) {
    negicc::log_error("The parameter search requires a film profile to evaluate intent losses.\n");
    return false;
  }

  negicc::SolverConfig cfg;
  cfg.knee = c.knee;
  cfg.prof = &c.film_prof.data;

  const int max_iters = o.dino_iters;
  const negicc::IntentGains user_gains{c.exposure_comp, c.gain_g, c.gain_b};

  // The base E, g, b: a previous run's (<output>.json, with the knobs) or the solver's absolute ones.
  float base_e = 1.0f, base_g = 1.0f, base_b = 1.0f;
  if (s.has_cached_sidecar && !s.cached_sidecar.is_auto) {
    base_e = s.cached_sidecar.base_e;
    base_g = s.cached_sidecar.base_g;
    base_b = s.cached_sidecar.base_b;
  } else {
    // TODO: Run `solve_dinov3_intent` on a half-size view of the frame instead of the full-resolution `scan.rgb3`
    // buffer once single-target solver baselines are updated.
    const bool solve_ok = scan.cfa
        ? negicc::solve_dinov3_intent(s.engine, cfg, c.merged_matrix,
                              negicc::RgbView::from_interleaved_rgb(
                                  scan.rgb3.data(), proc->imgdata.sizes.iwidth, proc->imgdata.sizes.iheight),
                              user_gains, c.pin_mask, max_iters, c.dino_res)
        : negicc::solve_dinov3_intent(s.engine, cfg, c.merged_matrix, (const uint16_t (*)[4])proc->imgdata.image,
                              proc->imgdata.sizes.iwidth, proc->imgdata.sizes.iheight,
                              user_gains, c.pin_mask, max_iters, c.dino_res);
    if (!solve_ok) {
      negicc::log_error("DINOv3 intent solver failed.\n");
      return false;
    }


    log_dino_solve(s, c, max_iters);
    base_e = c.dino_res.solved_absolute.e;
    base_g = c.dino_res.solved_absolute.g;
    base_b = c.dino_res.solved_absolute.b;
  }
  float final_e = base_e, final_g = base_g, final_b = base_b;
  if (o.knobs_given) {
    scan.cand.knob_base[0] = base_e;
    scan.cand.knob_base[1] = base_g;
    scan.cand.knob_base[2] = base_b;
    if (!negicc::solve_grey_knobs(c.film_prof.data, base_e, base_g, base_b, o.brightness, o.tint, o.warmth,
                          scan.cand.knob_res)) {
      negicc::log_error("Failed to solve grey-point knobs\n");
      return false;
    }
    scan.cand.has_knob_res = true;
    final_e = scan.cand.knob_res.e;
    final_g = scan.cand.knob_res.g;
    final_b = scan.cand.knob_res.b;
    log_knobs(o, scan);
  }
  c.exposure_comp = final_e;
  c.gain_g = final_g;
  c.gain_b = final_b;
  negicc::adjust_correction_matrix(s.r_coeff, s.g_coeff, s.b_coeff, c.exposure_comp, c.gain_g, c.gain_b,
                           c.profile_film_base_rgb, unit_fb, c.merged_matrix);
  return true;
}

// A bundle with given values: the bracket --target names, and -E and the gains (or the knobs' result) as the
// station's.
static void solve_given_bundle(const Options& o, Setup& s, Scan& scan, Conversion& c, const float station_base[9],
                               const double row_scale[3]) {
  const negicc::ProfileBundle& bundle = s.bundle;
  LibRaw* proc = scan.proc.get();
  c.bundle_target_idx = s.manual_target_idx;
  negicc::log_info("Selected target: %s\n", negicc::control_escaped(bundle.targets[c.bundle_target_idx].display_name).c_str());
  c.bundle_target_name = bundle.targets[c.bundle_target_idx].name;
  c.film_prof = active_profile(s, scan, c.bundle_target_idx);
  // The given values are the station's.
  double scan_shutter_s = negicc::kDefaultScanShutterS, scan_iso = negicc::kDefaultScanIso;
  scan.scan_exposure(*proc, scan_shutter_s, scan_iso);
  if (scan.cand.has_knob_res) {
    apply_station(c, station_base, row_scale, scan.cand.knob_res.e, scan.cand.knob_res.g, scan.cand.knob_res.b);
    log_knobs(o, scan);
  } else {
    apply_station(c, station_base, row_scale, o.exposure_comp, c.gain_g, c.gain_b);
  }
}

// A single ICC profile with given gains and the knobs. False when they cannot be solved.
static bool solve_given_knobs(const Options& o, Setup& s, Scan& scan, Conversion& c) {
  const std::vector<int> unit_fb = {1, 1, 1};
  // A single ICC profile with given gains: the knobs move the given (absolute) E, g and b through that profile, as
  // they move the solver's result above.
  if (!c.film_prof.data.has_profile) {
    negicc::log_error("--brightness, --tint and --warmth need the film profile to solve the grey point\n");
    return false;
  }
  scan.cand.knob_base[0] = c.exposure_comp;
  scan.cand.knob_base[1] = c.gain_g;
  scan.cand.knob_base[2] = c.gain_b;
  if (!negicc::solve_grey_knobs(c.film_prof.data, c.exposure_comp, c.gain_g, c.gain_b, o.brightness, o.tint, o.warmth,
                        scan.cand.knob_res)) {
    negicc::log_error("Failed to solve grey-point knobs\n");
    return false;
  }
  scan.cand.has_knob_res = true;
  c.exposure_comp = scan.cand.knob_res.e;
  c.gain_g = scan.cand.knob_res.g;
  c.gain_b = scan.cand.knob_res.b;
  negicc::adjust_correction_matrix(s.r_coeff, s.g_coeff, s.b_coeff, c.exposure_comp, c.gain_g, c.gain_b,
                           c.profile_film_base_rgb, unit_fb, c.merged_matrix);
  log_knobs(o, scan);
  return true;
}

// A print's conversion: its profile, its ICC profile with its curves, and the matrix at E alone. False when the
// print has no search's A, g and b (an internal error).
static bool apply_print_conversion(Setup& s, Conversion& c, const float station_base[9]) {
  c.film_prof = s.print.prof;
  c.embedded_icc = s.print.icc;
  if (!std::isfinite(s.print_a) || !c.station_params) {
    negicc::log_error("Internal error: a print without its search's A, g and b\n");
    return false;
  }
  // The print's g and b in its input curves, after the knee (dL_c = -log10(unknee(x) g_c / n0)), and the matrix at E
  // alone, so that film at the base's density never passes the knee whatever the gains: with them in the matrix a
  // gain of 1.2 put the base past the knee (DESIGN.md, "The print's exposure and its curves"). The CLF applies them
  // the same way.
  const double gains[3] = {1.0, (double)(*c.station_params)[1], (double)(*c.station_params)[2]};
  negicc::candidate_matrix(station_base, (*c.station_params)[0], 1.0f, 1.0f, c.merged_matrix);
  s.print.continuum.set_curves_at(s.print_a, c.film_prof, gains);
  negicc::set_print_icc_curves(c.embedded_icc, s.print.continuum.curves_at(s.print_a, gains, negicc::kPrintIccPoints));
  return true;
}

// The conversion's highlight shoulder from the roll-off the search measured. False when it was not measured (an
// internal error).
static bool set_rolloff_shoulder(Scan& scan, Conversion& c, bool quiet) {
  // The highlight roll-off of the conversion, as the bracket search measures it at its final parameters (on the
  // half-size frame), so given values (cli_equivalent) reproduce it: Auto's result and given values were measured
  // in decode.
  if (!scan.cand.has_rolloff) {
    negicc::log_error("Internal error: the roll-off was not measured\n");
    return false;
  }
  c.shoulder.x_hi = scan.cand.rolloff_x_hi;
  const float q995 = scan.cand.rolloff_q995;
  c.shoulder.has_q995 = true;
  c.shoulder.q995 = q995;
  if (c.shoulder.active()) {
    c.shoulder.source = "rolloff";
    negicc::PipelineConfig pc{};
    negicc::set_shoulder(pc, c.shoulder.x_hi);
    c.shoulder.has_knee = true;
    c.shoulder.knee = pc.shoulder_x_k;
  }
  if (!quiet) negicc::log_info("Roll-off: q995 %.3f, x_hi %.3f (sRGB output only)\n", q995, c.shoulder.x_hi);
  return true;
}

static int solve_one(const Options& o, Setup& s, Scan& scan, Conversion& c, bool quiet = false) {
  negicc::ProfileBundle& bundle = s.bundle;
  float station_base[9];
  double row_scale[3] = {1.0, 1.0, 1.0};
  bundle_station_base(s, scan, station_base, row_scale);
  if (!check_solve_inputs(s, c)) return 1;

  if (scan.has_auto_res) {
    solve_from_auto(o, s, scan, c, station_base, row_scale, quiet);
  } else if (s.use_dino) {
    if (!solve_single_profile(o, s, scan, c)) return 1;
  } else if (s.is_bundle) {
    solve_given_bundle(o, s, scan, c, station_base, row_scale);
  } else if (o.knobs_given) {
    if (!solve_given_knobs(o, s, scan, c)) return 1;
  }

  if (s.is_bundle && c.bundle_target_idx >= 0 && (size_t)c.bundle_target_idx < bundle.targets.size()) {
    c.embedded_icc = bundle.targets[c.bundle_target_idx].icc_bytes;
  }
  // A print: the conversion renders the print profile at the print's mid grey A (its search's or a reused run's).
  // Given values do not apply with --print (parse_options), so every print has its search's A, g and b.
  if (s.is_bundle && !s.print_id.empty() && (c.bundle_target_idx >= 0 || bundle.targets.empty())) {
    if (!apply_print_conversion(s, c, station_base)) return 1;
  }
  // A print keeps no highlight shoulder: the paper's own shoulder rolls the highlights off to its white.
  if (s.is_bundle && c.bundle_target_idx >= 0 && c.station_params && s.print_id.empty()) {
    if (!set_rolloff_shoulder(scan, c, quiet)) return 1;
  }
  return 0;
}

// One candidate's tone stage clip check, as convert makes it (the sRGB encoding): its sample of the image the export
// converts (tone_clip_sample, once), its shares at white and at black before the stage, the plan's curve
// (tone_plan_for_image) and the shares it counted with that curve. shares: white before, black before, white after,
// black after.
static void candidate_tone_check(const Options& o, Scan& scan, const Conversion& cc, ToneCheck& t,
                                 double shares[4]) {
  LibRaw* tp = scan.proc.get();
  const uint16_t* rgb = !scan.rgb3.empty() ? scan.rgb3.data() : &tp->imgdata.image[0][0];
  const int stride = !scan.rgb3.empty() ? 3 : 4;
  const int iw = tp->imgdata.sizes.iwidth, ih = tp->imgdata.sizes.iheight;
  const negicc::PipelineConfig pc = negicc::make_pipeline_config(cc.film_prof.data, cc.knee, cc.shoulder.x_hi, negicc::ENCODE_SRGB);
  const std::vector<negicc::Rgb> sample = negicc::tone_clip_sample(pc, cc.merged_matrix, rgb, iw, ih, stride);
  t = ToneCheck{};
  t.valid = true;
  negicc::tone_clip_shares(pc, sample, nullptr, &t.white_before, &t.black_before);
  t.curve = scan.cand.tone_curve;
  double wa = 0.0, ka = 0.0;
  const negicc::ToneStagePlan& plan = scan.cand.tone_stage;
  if (plan.planned && !plan.preview.empty()) {
    t.curve = negicc::tone_plan_for_image(scan.cand.tone_plan.render, plan.pred_mean[negicc::ToneHead::kL2],
                                  plan.pred_mean[negicc::ToneHead::kL98], plan.pred_mean[negicc::ToneHead::kR9010], pc, sample,
                                  t.white_before, t.black_before, scan.cand.tone_plan.curve,
                                  scan.cand.tone_plan.targets, &t.targets, &t.share, &t.shadow_share, o.tone_fallback,
                                  &t.fell_back, &wa, &ka);
    // Shares that move nothing apply no curve (convert): the sample's shares after the stage are those before it.
    if (negicc::tone_moves_nothing(t.share, t.shadow_share)) {
      wa = t.white_before;
      ka = t.black_before;
    }
  } else {
    negicc::tone_clip_shares(pc, sample, &t.curve, &wa, &ka);
  }
  shares[0] = t.white_before;
  shares[1] = t.black_before;
  shares[2] = wa;
  shares[3] = ka;
}

// One candidate's tone stage clip check where its conversion c has the knobs and this run planned the stage
// (Scan::has_plain): made on the same candidate without the knobs (from c0, the conversion before solve_one), so that
// the curve, and the choice between the result and its shadow alternative, are those of the run without them, and the
// knobs act under the curve as on a replay of that run's record. Otherwise the check is c's own.
static bool knob_free_tone_check(const Options& o, Setup& s, Scan& scan, const Conversion& c0, const Conversion& c,
                                 ToneCheck& t, double shares[4]) {
  if (!scan.cand.has_knob_res || !scan.cand.has_plain) {
    candidate_tone_check(o, scan, c, t, shares);
    return true;
  }
  const int saved_active_idx = scan.cand.active_prof_idx;
  negicc::ParsedFilmProfile saved_active_prof;
  if (scan.cand.has_plain_prof) {
    if (saved_active_idx >= 0) saved_active_prof = scan.cand.active_prof;
    scan.cand.active_prof_idx = c.bundle_target_idx;
    scan.cand.active_prof = scan.cand.plain_prof;
  }
  const float x_hi = scan.cand.rolloff_x_hi, q995 = scan.cand.rolloff_q995;
  const double print_a = s.print_a;
  scan.cand.rolloff_x_hi = scan.cand.plain_x_hi;
  scan.cand.rolloff_q995 = scan.cand.plain_q995;
  if (!s.print_id.empty()) s.print_a = scan.cand.knob_base_a;
  scan.cand.has_knob_res = false;
  Conversion cp = c0;
  const bool ok = solve_one(o, s, scan, cp, true) == 0;
  if (ok) {
    candidate_tone_check(o, scan, cp, t, shares);
    t.without_knobs = true;
    negicc::log_info("Tone stage check without the knobs (-E %.9g --gain_g %.9g --gain_b %.9g --target %d): the knobs act "
             "under its curve\n", cp.station_params ? (*cp.station_params)[0] : 0.0f,
             cp.station_params ? (*cp.station_params)[1] : 0.0f, cp.station_params ? (*cp.station_params)[2] : 0.0f,
             cp.bundle_target_idx);
  }
  scan.cand.has_knob_res = true;
  s.print_a = print_a;
  scan.cand.rolloff_x_hi = x_hi;
  scan.cand.rolloff_q995 = q995;
  if (scan.cand.has_plain_prof) {
    scan.cand.active_prof_idx = saved_active_idx;
    if (saved_active_idx >= 0) scan.cand.active_prof = saved_active_prof;
  }
  return ok;
}

// solve, and with a shadow alternative (Scan::shadow_candidate) the choice between it and the search's result: the
// alternative is taken only when its shares at white and at black on the tone stage's clip check sample, before and
// after the stage, are each no higher than the result's and at least one is lower. Each candidate's sample is
// converted once; the kept one's check goes to convert (Scan::tone_check), which does not make it again.
int solve(const Options& o, Setup& s, Scan& scan, Conversion& c) {
  scan.tone_check = ToneCheck{};
  const std::shared_ptr<ShadowCandidate> bp = scan.shadow_candidate;
  scan.shadow_candidate.reset();
  // With the knobs on a run that planned the tone stage, its check is made without them (knob_free_tone_check).
  const bool tone_here = scan.cand.has_tone && decides_as_srgb(o.colorspace) && !s.density;
  if (!bp && !(tone_here && scan.cand.has_knob_res && scan.cand.has_plain)) return solve_one(o, s, scan, c);
  ShadowChoice& ch = scan.shadow_choice;
  const Conversion c0 = c;
  int r = solve_one(o, s, scan, c);
  if (r) return r;
  if (!bp) {
    double shares[4];
    if (!knob_free_tone_check(o, s, scan, c0, c, scan.tone_check, shares)) return 1;
    return 0;
  }
  if (!(tone_here && s.print_id.empty())) {
    ch.not_checked = "no tone stage on this conversion";
    return 0;
  }
  const double t0 = omp_get_wtime();
  ToneCheck ta, tb;
  if (!knob_free_tone_check(o, s, scan, c0, c, ta, ch.result)) return 1;
  ShadowCandidate a;
  capture_candidate(scan, a);
  restore_candidate(scan, *bp);
  Conversion cb = c0;
  negicc::log_info("The shadow alternative (%s), converted to compare:\n", negicc::control_escaped(bp->auto_res.target_name).c_str());
  const bool b_ok = solve_one(o, s, scan, cb) == 0 && knob_free_tone_check(o, s, scan, c0, cb, tb, ch.alternative);
  bool no_higher = b_ok, lower = false;
  for (int i = 0; b_ok && i < 4; ++i) {
    no_higher = no_higher && ch.alternative[i] <= ch.result[i];
    lower = lower || ch.alternative[i] < ch.result[i];
  }
  ch.checked = b_ok;
  ch.kept_alternative = no_higher && lower;
  if (ch.kept_alternative) {
    c = cb;
    scan.tone_check = tb;
  } else {
    restore_candidate(scan, a);
    scan.tone_check = ta;
    if (c.station_params) {   // the conversion is the result's again, not the alternative's solved above
      negicc::log_info("Solved (the result, kept): -E %.9g --gain_g %.9g --gain_b %.9g --target %d\n",
               (*c.station_params)[0], (*c.station_params)[1], (*c.station_params)[2], c.bundle_target_idx);
    }
  }
  ch.check_ms = (omp_get_wtime() - t0) * 1000.0;
  negicc::log_info("Shadow alternative %s: %s; at white %.4f%% -> %.4f%% and at black %.4f%% -> %.4f%% (the result), "
           "%.4f%% -> %.4f%% and %.4f%% -> %.4f%% (the alternative) on the clip check's sample; %.0f ms\n",
           negicc::control_escaped(bp->auto_res.target_name).c_str(), ch.kept_alternative ? "taken" : "not taken",
           100.0 * ch.result[0], 100.0 * ch.result[2], 100.0 * ch.result[1], 100.0 * ch.result[3],
           100.0 * ch.alternative[0], 100.0 * ch.alternative[2], 100.0 * ch.alternative[1], 100.0 * ch.alternative[3],
           ch.check_ms);
  return 0;
}

// ---- convert: Conversion in, the output's pixels out ----------------------------------------------------------------
// The density output, or the picture through the colour pipeline, the tone stage and the output space's encoding.

// The density file's pixels from the scan, in place, with c.density and c.out's encoding set. Returns 0.
static int convert_density(const Options& o, const Setup& s, Scan& scan, Conversion& c) {
  negicc::OutputSpec& out = c.out;
  // The density output (the print part of negicc.h): the film base's merged matrix as the station builds it
  // (crosstalk correction and film base scale, the scan's exposure ratio with the bundle's own base), E = g = b = 1,
  // then the log and the measure's matrix. No knee, no film profile.
  out.encoding = negicc::ENCODE_DENSITY;
  const double t_start = omp_get_wtime();
  double scan_shutter_s = negicc::kDefaultScanShutterS, scan_iso = negicc::kDefaultScanIso;
  scan.scan_exposure(*scan.proc, scan_shutter_s, scan_iso);
  negicc::DensityOutput& d = c.density;
  negicc::compute_station_merged_matrix(s.bundle, scan_shutter_s, scan_iso, scan.film_base_rgb(),
                                scan.film_base_rgb() != nullptr, d.merged, nullptr, nullptr);
  d.base_level = s.bundle.normalization_target / 65535.0;
  d.encoding = negicc::density_encoding(o.output_dpx, o.density_measure);
  const negicc::DensityMatrix& dm = s.bundle.density_matrix[o.density_measure];
  const negicc::RgbInput img = scan.image();
  negicc::density_encode_in_place(img.pixels, img.width, img.height, img.channels, d.merged, d.base_level, dm.m, d.encoding,
                          d.clip);
  const double px = (double)std::max<uint64_t>(1, d.clip.pixels);
  // The film base is the zero of a density file. Read from a capture or the scan's rebate it is measured; taken from
  // the thinnest film of a frame with no unexposed film in view, or from the bundle's roll, it is an estimate, and
  // every density is off by its error, differently per channel and per frame.
  // The remedy: a capture of unexposed film (--film_base) on TriLED, where the input takes one (triled_base_remedy);
  // on white light, which takes no capture, a scan with the rebate in view (white_base_remedy).
  const char* remedy = s.white_light ? white_base_remedy(o) : triled_base_remedy(o);
  if (!scan.film_base.found || scan.film_base.source == "bundle") {
    negicc::log_warn("the film base is the profile bundle's own, not this roll's: the densities are relative to another "
             "roll's base; %s\n", remedy);
  } else if (scan.film_base.source == "statistics") {
    negicc::log_warn("the film base was estimated from the thinnest film on this frame, as no usable rebate was found%s: the "
             "densities are too low wherever the frame has no unexposed film; %s\n",
             rebate_reason(scan.film_base).c_str(), remedy);
  }
  if (scan.print_floor_applied && scan.print_floor_k > 1.0f) {
    negicc::log_warn("with --print, the density file is written against the film base raised %.3fx (the base as found: %s) "
             "to be no darker than the picture's thinnest film, as the print takes it, so that the CLF prints the "
             "picture's print; the same frame without --print is written against the base as found (the sidecar's "
             "film_base.print_floor)\n",
             scan.print_floor_k, scan.print_floor_found_source.c_str());
  }
  {
    // Much of the frame thinner than the base, or at the density floor: the film base is probably wrong.
    double low = 0.0, floor = 0.0;
    for (int k = 0; k < 3; ++k) {
      low = std::max(low, (double)d.clip.low[k] / px);
      floor = std::max(floor, (double)d.clip.floor[k] / px);
    }
    if (low > 0.05) {
      negicc::log_warn("%.1f%% of the output's pixels are thinner than the film base by more than the encoding holds. The "
               "count is over the whole output: bare light beside the film counts too, so crop to the frame "
               "(--roi) before reading it as the film. If the output is the frame, the film base is probably too "
               "dark (see the sidecar's film_base)\n", 100.0 * low);
    }
    if (floor > 0.05) {
      negicc::log_warn("%.1f%% of the pixels are at the density floor (%.1f): the film base is probably too bright, or the "
               "scan is underexposed\n", 100.0 * floor, -std::log10(negicc::kDensityMinT));
    }
  }
  negicc::log_info("Density (%s, %d bits, code = %d + %d k D, k = %.2f %.2f %.2f): clamped below 0 %.3f%% %.3f%% %.3f%%, "
           "above %d %.3f%% %.3f%% %.3f%% of the pixels (R G B)\n",
           negicc::density_measure_name(o.density_measure), d.encoding.bits, d.encoding.offset, d.encoding.scale,
           d.encoding.k[0], d.encoding.k[1], d.encoding.k[2],
           100.0 * d.clip.low[0] / px, 100.0 * d.clip.low[1] / px, 100.0 * d.clip.low[2] / px, d.encoding.max_code(),
           100.0 * d.clip.high[0] / px, 100.0 * d.clip.high[1] / px, 100.0 * d.clip.high[2] / px);
  const double t_end = omp_get_wtime();
  scan.t_full_conversion_ms = (t_end - t_start) * 1000.0;
  negicc::log_info("Processing time: %f\n", t_end - t_start);
  return 0;
}

// The output colour space chosen by -P: out's encoding, the profile to attach, and for clay / large or an ICC profile
// its colorants or opened profile. Without -P, a film profile's own (none for a bundle). False if a profile cannot be
// read.
bool choose_output_space(const Options& o, const Setup& s, negicc::OutputSpec& out) {
  if (!o.colorspace.empty()) {
    const std::string& colorspace_str = o.colorspace;
    if (colorspace_str == "srgb") {
      out.encoding = negicc::ENCODE_SRGB;
      out.attach_profile = "srgb";
      negicc::log_info("Using elle sRGB TRC as output profile\n");
    } else if (colorspace_str == "srgb-g10" || colorspace_str == "srgb-linear") {
      out.encoding = negicc::ENCODE_SRGB_LINEAR;
      out.attach_profile = "srgb-g10";
      negicc::log_info("Using elle sRGB Linear (Gamma = 1.0) as output profile\n");
    } else if (colorspace_str == "clay") {
      // The sRGB render's decisions, written in ClayRGB (D65): export_pc stays sRGB's.
      if (!clay_output(&out.wide)) {
        negicc::log_error("Cannot read the embedded sRGB and ClayRGB profiles' colorants and curve\n");
        return false;
      }
      out.encoding = negicc::ENCODE_CLAY;
      out.attach_profile = "clay";
      negicc::log_info("Using elle ClayRGB (D65, gamma %.6f) as output profile\n", 1.0 / out.wide.inv_gamma);
    } else if (colorspace_str == "large") {
      // The sRGB render's decisions, written in LargeRGB / ROMM RGB (D50): export_pc stays sRGB's.
      if (!large_output(&out.wide)) {
        negicc::log_error("Cannot read the embedded sRGB and LargeRGB profiles' colorants and curve\n");
        return false;
      }
      out.encoding = negicc::ENCODE_LARGE;
      out.attach_profile = "large";
      negicc::log_info("Using elle LargeRGB (ROMM RGB primaries, D50, gamma %.6f) as output profile\n",
               1.0 / out.wide.inv_gamma);
    } else {
      std::string resolved_custom = negicc::resolve_profile_path(colorspace_str);
      out.custom = cmsOpenProfileFromFile(resolved_custom.c_str(), "r");
      if (!out.custom) {
        negicc::log_error("Cannot read output ICC profile: %s\n", negicc::control_escaped(colorspace_str).c_str());
        return false;
      }
      out.xyz = cmsCreateXYZProfile();   // an RGB profile with a transform from PCS XYZ (prepare checked it)
      out.encoding = negicc::ENCODE_CUSTOM;
      out.attach_profile = resolved_custom;
      negicc::log_info("Reading output ICC profile: %s\n", negicc::control_escaped(resolved_custom).c_str());
    }
  } else if (s.has_profile) {
    out.encoding = negicc::ENCODE_NONE;
    if (!s.is_bundle) out.attach_profile = s.film_prof_arg;
  }
  return true;
}

// The full-size conversion with the colour pipeline export_pc: through the tone stage on an sRGB, ClayRGB or LargeRGB
// output when the run has one (scan.cand.has_tone), with its clip check, curve and shares written to scan; else
// without it.
static void convert_through_tone_stage(const Options& o, Scan& scan, const Conversion& c,
                                       const negicc::OutputSpec& out, const negicc::PipelineConfig& export_pc,
                                       negicc::Backend& backend) {
  // The tone stage (the tone stage part of negicc.h): this run's plan, or the recorded curve on a replay, applied
  // in the conversion kernel (negicc.h apply_tone) between the display value and the sRGB encoding. Under the
  // knobs the curve is the one without them, applied after them: on a replay the recorded curve, as recorded; on a
  // fresh run the plan checked on the conversion without the knobs (solve, knob_free_tone_check), so it equals the
  // knobs on the record of a run without them. A fixed monotone map on top of the knobbed render (zero knobs reproduce
  // the export; a brighter knob gives a brighter result), not re-solved against the knobbed render, which would pull
  // the shadow level back to the prediction and undo the knob.
  scan.tone_applied = false;
  const bool tone_here = scan.cand.has_tone && (out.encoding == negicc::ENCODE_SRGB || negicc::is_wide_encoding(out.encoding));
  LibRaw* tp = scan.proc.get();
  uint16_t* rgb = !scan.rgb3.empty() ? scan.rgb3.data() : &tp->imgdata.image[0][0];
  const int stride = !scan.rgb3.empty() ? 3 : 4;
  const negicc::ToneStagePlan& plan = scan.cand.tone_stage;
  const bool tone_plan_here = tone_here && plan.planned && !plan.preview.empty();
  const int iw = tp->imgdata.sizes.iwidth, ih = tp->imgdata.sizes.iheight;
  if (tone_here) {
    // The clip check on a sparse sample of the input through the kernel, before the one full conversion: the sample
    // is converted once up to the tone curve, and each curve tried is applied to it.
    scan.tone_curve = scan.cand.tone_curve;
    scan.tone_share = 1.0;
    scan.tone_shadow_share = 1.0;
    scan.tone_fell_back = false;
    const double t_tone_0 = omp_get_wtime();
    if (scan.tone_check.valid && !scan.tone_check.without_knobs) {
      // solve made this check already, on the same sample, choosing between the result and its shadow alternative.
      scan.tone_clip.white_before = scan.tone_check.white_before;
      scan.tone_clip.black_before = scan.tone_check.black_before;
      scan.tone_curve = scan.tone_check.curve;
      if (tone_plan_here) {
        scan.tone_targets = scan.tone_check.targets;
        scan.tone_share = scan.tone_check.share;
        scan.tone_shadow_share = scan.tone_check.shadow_share;
        scan.tone_fell_back = scan.tone_check.fell_back;
      }
    } else {
      const std::vector<negicc::Rgb> sample = negicc::tone_clip_sample(export_pc, c.merged_matrix, rgb, iw, ih, stride);
      negicc::tone_clip_shares(export_pc, sample, nullptr, &scan.tone_clip.white_before, &scan.tone_clip.black_before);
      if (scan.tone_check.valid) {
        // solve made the check without the knobs (knob_free_tone_check): its curve, under which the knobs act.
        scan.tone_curve = scan.tone_check.curve;
        if (tone_plan_here) {
          scan.tone_targets = scan.tone_check.targets;
          scan.tone_share = scan.tone_check.share;
          scan.tone_shadow_share = scan.tone_check.shadow_share;
          scan.tone_fell_back = scan.tone_check.fell_back;
        }
      } else if (tone_plan_here) {
        // This run's plan: its moves scaled where they would clip this image at either end (tone_plan_for_image).
        scan.tone_curve = negicc::tone_plan_for_image(scan.cand.tone_plan.render, plan.pred_mean[negicc::ToneHead::kL2],
                                              plan.pred_mean[negicc::ToneHead::kL98], plan.pred_mean[negicc::ToneHead::kR9010],
                                              export_pc, sample, scan.tone_clip.white_before,
                                              scan.tone_clip.black_before, scan.cand.tone_plan.curve,
                                              scan.cand.tone_plan.targets, &scan.tone_targets, &scan.tone_share,
                                              &scan.tone_shadow_share,
                                              o.tone_fallback, &scan.tone_fell_back);
      }
    }
    const double t_tone_1 = omp_get_wtime();
    const negicc::ToneCurve& q = scan.tone_curve;
    // A plan whose kept shares move nothing applies no curve: the conversion without the stage (tone_moves_nothing).
    scan.tone_moved_nothing = tone_plan_here && negicc::tone_moves_nothing(scan.tone_share, scan.tone_shadow_share);
    if (scan.tone_moved_nothing) {
      backend.convert(out, export_pc, c.merged_matrix, scan.image());
    } else {
      const std::vector<float> lut = negicc::tone_table(q);
      negicc::PipelineConfig tone_pc = export_pc;
      tone_pc.tone.lut = lut.data();
      tone_pc.tone.n = negicc::kToneTableSize;
      backend.convert(out, tone_pc, c.merged_matrix, scan.image());
    }
    const double t_tone_2 = omp_get_wtime();
    // The shares after the stage on every pixel of the inner crop, as the clip check counts them.
    const negicc::InnerCrop tic = negicc::compute_inner_crop(iw, ih, negicc::kToneClipCrop);
    long long wa = 0, ka = 0;
#pragma omp parallel for schedule(static) reduction(+ : wa, ka)
    for (int y = tic.y0; y < tic.y0 + tic.h; ++y) {
      for (int x = tic.x0; x < tic.x0 + tic.w; ++x) {
        const uint16_t* px = rgb + ((size_t)y * iw + x) * stride;
        wa += (px[0] == 65535 || px[1] == 65535 || px[2] == 65535);
        ka += (px[0] == 0 || px[1] == 0 || px[2] == 0);
      }
    }
    const long long tn = (long long)tic.w * tic.h;
    if (tn > 0) {
      scan.tone_clip.white_after = (double)wa / tn;
      scan.tone_clip.black_after = (double)ka / tn;
    }
    scan.tone_applied = !scan.tone_moved_nothing;
    if (scan.tone_moved_nothing)
      negicc::log_info("Tone stage: highlight and shadow shares 0, so no curve applied; inner crop at white %.4f%% -> %.4f%%, "
               "at black %.4f%% -> %.4f%%; %.0f ms checking the clipping, %.0f ms converting\n",
               100.0 * scan.tone_clip.white_before, 100.0 * scan.tone_clip.white_after,
               100.0 * scan.tone_clip.black_before, 100.0 * scan.tone_clip.black_after, 1000.0 * (t_tone_1 - t_tone_0),
               1000.0 * (t_tone_2 - t_tone_1));
    else
      negicc::log_info("Tone stage: black %.3f white %.3f gamma %.4f contrast %.4f (highlight share %.3f); inner crop at "
               "white %.4f%% -> %.4f%%, at black %.4f%% -> %.4f%%; %.0f ms checking the clipping, %.0f ms converting "
               "with the curve\n",
               q.black, q.white, q.gamma, q.contrast, scan.tone_share, 100.0 * scan.tone_clip.white_before,
               100.0 * scan.tone_clip.white_after, 100.0 * scan.tone_clip.black_before,
               100.0 * scan.tone_clip.black_after, 1000.0 * (t_tone_1 - t_tone_0), 1000.0 * (t_tone_2 - t_tone_1));
  } else {
    backend.convert(out, export_pc, c.merged_matrix, scan.image());
  }
}

int convert(const Options& o, const Setup& s, Scan& scan, Conversion& c, negicc::Backend& backend) {
  negicc::OutputSpec& out = c.out;
  if (s.density) return convert_density(o, s, scan, c);
  if (!choose_output_space(o, s, out)) return 1;

  const double t_start = omp_get_wtime();
  // The shared pipeline (the colour pipeline part of negicc.h) with the frozen shoulder: the stage every consumer
  // runs. Only the sRGB encoding applies it.
  const negicc::PipelineConfig export_pc =
      negicc::make_pipeline_config(c.film_prof.data, c.knee, c.shoulder.x_hi,
                           negicc::is_wide_encoding(out.encoding) ? negicc::ENCODE_SRGB : out.encoding);
  convert_through_tone_stage(o, scan, c, out, export_pc, backend);
  scan.full_size_conversion = backend.convert_ran;
  if (out.encoding == negicc::ENCODE_CUSTOM) {
    cmsCloseProfile(out.xyz);
    cmsCloseProfile(out.custom);
    out.xyz = out.custom = nullptr;
  }
  const double t_end = omp_get_wtime();
  scan.t_full_conversion_ms = (t_end - t_start) * 1000.0;
  negicc::log_info("Processing time: %f\n", t_end - t_start);
  return 0;
}

// ---- skin: the skin stage on the converted picture ------------------------------------------------------------------

// The backbone, the Portra 400 intent adapter and the skin head, ready for the stage's one pass. The search's engine
// is used where one is loaded (a run with given values or one that reuses a previous record loads none); its adapter
// is replaced where it is another stock's and the Portra setting reads the field, which nothing after the conversion
// reads again. Throws what the engine throws.
static void ready_skin_engine(const Options& o, Setup& s, SkinRecord& rec) {
  if (!s.engine.is_loaded()) {
    const negicc::EmbeddedFile* trt = negicc::find_embedded_backbone(true);
    const negicc::EmbeddedFile* onnx = negicc::find_embedded_backbone(false);
    s.engine.load_memory(trt ? trt->data : nullptr, trt ? trt->size : 0, onnx ? onnx->data : nullptr,
                         onnx ? onnx->size : 0, o.dino_backend);
  }
  if (!s.engine.needs_adapter())
    throw std::runtime_error("--skin: the skin head reads the backbone's tokens; a fused model has none");
  const bool built_in_portra = s.engine.adapter_name() == kSkinAdapterDir && s.engine.adapter_path().empty();
  if (s.engine.adapter_name().empty() || (o.skin_portra && !built_in_portra)) {
    const negicc::EmbeddedFile* a = negicc::find_embedded_file(std::string(kSkinAdapterDir) + "/adapter.onnx");
    const negicc::EmbeddedFile* ae = negicc::find_embedded_file(std::string(kSkinAdapterDir) + "/adapter.engine");
    if (!a) throw std::runtime_error(std::string("--skin: the intent adapter ") + kSkinAdapterDir + " is not built in");
    s.engine.set_adapter(a->data, a->size, kSkinAdapterDir, 0, ae ? ae->data : nullptr, ae ? ae->size : 0);
  }
  rec.adapter = s.engine.adapter_path().empty() ? std::string("[built-in] ") + s.engine.adapter_name()
                                                 : s.engine.adapter_path();
  if (o.skin_head_file.empty()) {
    const negicc::EmbeddedFile* f = negicc::find_embedded_file(kSkinHeadFile);
    if (!f) throw std::runtime_error(std::string("--skin: the skin head ") + kSkinHeadFile + " is not built in");
    s.engine.set_skin_head(f->data, f->size);
    rec.head_path = std::string("[built-in] ") + kSkinHeadFile;
    rec.head_fp = memory_fingerprint(f->data, f->size);
  } else {
    std::ifstream in(o.skin_head_file, std::ios::binary);
    if (!in) throw std::runtime_error("--dino skin: cannot read " + negicc::control_escaped(o.skin_head_file));
    const std::vector<char> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (in.bad()) throw std::runtime_error("--dino skin: cannot read all of " + negicc::control_escaped(o.skin_head_file));
    try {
      s.engine.set_skin_head(bytes.data(), bytes.size());
    } catch (const std::exception& e) {
      throw std::runtime_error("--dino skin: " + negicc::control_escaped(o.skin_head_file) + ": " + e.what());
    }
    rec.head_path = o.skin_head_file;
    rec.head_fp = memory_fingerprint(bytes.data(), bytes.size());
  }
}

int skin(const Options& o, Setup& s, Scan& scan, Conversion& c) {
  if (!o.skin) return 0;
  const double t0 = omp_get_wtime();
  const negicc::OutputSpec& out = c.out;
  if (out.encoding != negicc::ENCODE_SRGB && out.encoding != negicc::ENCODE_SRGB_LINEAR && !negicc::is_wide_encoding(out.encoding)) {
    negicc::log_error("--skin needs a picture with -P srgb, srgb-g10, clay or large\n");
    return 1;
  }
  const negicc::SkinEncoding enc = negicc::is_wide_encoding(out.encoding)        ? negicc::kSkinWide
                                   : out.encoding == negicc::ENCODE_SRGB_LINEAR ? negicc::kSkinSrgbLinear
                                                                        : negicc::kSkinSrgb;
  LibRaw* tp = scan.proc.get();
  uint16_t* rgb = !scan.rgb3.empty() ? scan.rgb3.data() : &tp->imgdata.image[0][0];
  const int channels = !scan.rgb3.empty() ? 3 : 4;
  const int iw = tp->imgdata.sizes.iwidth, ih = tp->imgdata.sizes.iheight;

  SkinRecord& rec = scan.skin;
  rec.arg = o.skin_arg;
  rec.given = o.skin_move;
  rec.applied = o.skin_move;
  rec.portra = o.skin_portra;
  rec.portra_strength = o.skin_portra_strength;

  // The finished picture once more through the backbone: the skin head's cells, and the Portra 400 field.
  int pw = 0, ph = 0;
  const std::vector<uint8_t> preview =
      negicc::skin_preview(rgb, iw, ih, channels, enc, &out.wide, negicc::kSkinMaskSide, pw, ph);
  // The whole frame, then closer: half-frame tiles, and quarter-frame tiles where a trace of skin is undecided
  // (negicc::skin_field). Each look is one pass of the backbone on a window of the copy.
  negicc::DinoV3InferenceResult res;
  negicc::SkinField field;
  try {
    ready_skin_engine(o, s, rec);
    s.engine.set_skin_pass(true);
    res = s.engine.infer(preview.data(), pw, ph, pw * 3);
    if (res.skin_p.size() != (size_t)res.num_patches || res.num_patches < 1) {
      s.engine.set_skin_pass(false);
      negicc::log_error("--skin: the skin head gave no cells\n");
      return 1;
    }
    const negicc::SkinLook look = [&](int x, int y, int w, int h) {
      negicc::DinoV3InferenceResult r = s.engine.infer(preview.data() + ((size_t)y * pw + x) * 3, w, h, pw * 3);
      negicc::SkinCells cells;
      if (r.skin_p.size() == (size_t)r.num_patches) {
        cells.share = std::move(r.skin_p);
        cells.grid_w = r.grid_w;
        cells.grid_h = r.grid_h;
      }
      return cells;
    };
    field = negicc::skin_field(pw, ph, res.skin_p.data(), res.grid_w, res.grid_h, look);
    s.engine.set_skin_pass(false);
  } catch (const std::exception& e) {
    s.engine.set_skin_pass(false);
    negicc::log_error("--skin: %s\n", negicc::control_escaped(e.what()).c_str());
    return 1;
  }
  rec.grid_w = res.grid_w;
  rec.grid_h = res.grid_h;
  rec.half_tiles = field.half_tiles;
  rec.quarter_tiles = field.quarter_tiles;
  for (const float p : res.skin_p) rec.cells_half += p >= 0.5f;

  negicc::SkinMask mask = negicc::build_skin_mask(preview.data(), pw, ph, field.where);
  // mask_in: a person's corrections, painted on an overlay of this picture, and the mask made again with them.
  std::vector<float> corrected_cells;
  if (!o.skin_mask_in.empty()) {
    // The file at the mask's size; the file itself is let go before the mask is made again (a 60 MP 16-bit TIFF holds
    // about 360 MB).
    std::vector<uint8_t> painted;
    {
      negicc::RgbImage file;
      std::string err;
      const bool read = negicc::is_jpeg_file(o.skin_mask_in) ? negicc::read_jpeg(o.skin_mask_in, file, err)
                                                             : negicc::read_tiff(o.skin_mask_in, file, err);
      if (!read) {
        negicc::log_error("--skin mask_in: %s\n", negicc::control_escaped(err).c_str());
        return 1;
      }
      // The overlay has the picture's shape, to a hundredth: an editor may have saved it at another size.
      if (std::fabs((double)file.width * ph / ((double)file.height * pw) - 1.0) > 0.01) {
        negicc::log_error("--skin mask_in: '%s' is %d x %d, not the shape of this picture (%d x %d); write its overlay with "
                  "mask_out\n", negicc::control_escaped(o.skin_mask_in).c_str(), file.width, file.height, iw, ih);
        return 1;
      }
      painted = negicc::skin_overlay_resized(file.pixels.data(), file.width, file.height, file.channels, pw, ph);
    }
    const negicc::SkinEdits edits = negicc::read_skin_overlay(preview.data(), mask, painted.data());
    if (edits.difference > negicc::kSkinOverlayDifferenceMax) {
      negicc::log_error("--skin mask_in: '%s' is not an overlay of this picture as it is converted now (half of its pixels "
                "differ by %.0f of 255 or more); write a new one with mask_out and paint on that\n",
                negicc::control_escaped(o.skin_mask_in).c_str(), edits.difference);
      return 1;
    }
    rec.mask_in = o.skin_mask_in;
    rec.in_skin = edits.skin_share;
    rec.in_not_skin = edits.not_skin_share;
    rec.in_kept = edits.value_share;
    rec.in_unread = edits.unread_share;
    rec.in_difference = edits.difference;
    rec.mask_share_own = mask.share;
    if (edits.any()) {
      mask = negicc::build_skin_mask(preview.data(), pw, ph, field.where, &edits);
      double taken = 0.0;
      for (size_t i = 0; i < mask.weight.size(); ++i)
        if (edits.paint[i] == negicc::kSkinPaintSkin) taken += mask.weight[i];
      rec.in_skin_taken = taken / (double)mask.weight.size();
      corrected_cells = negicc::skin_mask_cells(mask, res.grid_w, res.grid_h);
    }
    negicc::log_info("Skin stage, mask_in: painted as skin %.2f%% of the picture, of which %.2f%% has the colour of the skin "
             "there and is in the mask; painted as not skin %.2f%%; kept from the overlay %.2f%%; the mask goes from "
             "%.2f%% to %.2f%% of the picture\n", 100.0 * edits.skin_share, 100.0 * rec.in_skin_taken,
             100.0 * edits.not_skin_share, 100.0 * edits.value_share, 100.0 * rec.mask_share_own, 100.0 * mask.share);
    if (!edits.any())
      negicc::log_warn("--skin mask_in: no correction found in '%s'; paint green where skin was missed and red where the "
               "mask is wrong\n", negicc::control_escaped(o.skin_mask_in).c_str());
    if (edits.unread_share > 0.005)
      negicc::log_warn("--skin mask_in: %.2f%% of the overlay is neither the picture, the mask's green, green paint nor red "
               "paint; the mask is negicc's own there\n", 100.0 * edits.unread_share);
    if (edits.skin_share > 0.0 && rec.in_skin_taken < 0.25 * edits.skin_share)
      negicc::log_warn("--skin mask_in: little of what is painted green has the colour of skin (%.2f%% of the picture out of "
               "%.2f%% painted)\n", 100.0 * rec.in_skin_taken, 100.0 * edits.skin_share);
  }
  // The cells the Portra setting reads the field's skin on: the skin head's of the whole frame, or the corrected
  // mask's share of each.
  const float* portra_cells = corrected_cells.empty() ? res.skin_p.data() : corrected_cells.data();
  rec.mask_w = mask.width;
  rec.mask_h = mask.height;
  rec.mask_share = mask.share;
  rec.mask_parts_own = mask.parts_with_own_colours;
  rec.colours = mask.colours;
  for (int k = 0; k < 3; ++k) rec.skin_lab[k] = mask.skin_lab[k];

  if (o.skin_portra && !mask.empty()) {
    rec.portra_applied = negicc::portra_skin_move(mask, portra_cells, res.mu.data(), res.sigma.data(),
                                                  res.num_patches, o.skin_portra_strength, rec.applied,
                                                  rec.portra_target_lab);
    if (!rec.portra_applied) {
      negicc::log_warn("--skin portra: no cell at least half skin to read the Portra field on, or skin with no colour; "
               "the setting moves nothing\n");
    } else {
      // The sum of the setting's move and the given one stays within the settings' own ranges.
      const float hue = std::min(std::max(rec.applied.hue, -kSkinHueMax), kSkinHueMax);
      const float sat = std::min(std::max(rec.applied.saturation, -kSkinSaturationMax), kSkinSaturationMax);
      if (hue != rec.applied.hue || sat != rec.applied.saturation) {
        negicc::log_warn("--skin portra: its move with the given ones (hue %+.1f degrees, saturation %+.0f %%) is held to the "
                 "settings' ranges (hue %+.1f, saturation %+.0f %%)\n", rec.applied.hue,
                 100.0 * rec.applied.saturation, hue, 100.0 * sat);
      }
      rec.applied.hue = hue;
      rec.applied.saturation = sat;
      const double* t = rec.portra_target_lab;
      negicc::log_info("Skin stage, Portra: the field's skin is a* %.1f b* %.1f (chroma %.1f, hue %.1f deg), the picture's "
               "a* %.1f b* %.1f (chroma %.1f, hue %.1f deg); strength %.2f\n", t[1], t[2], std::hypot(t[1], t[2]),
               std::atan2(t[2], t[1]) * 180.0 / M_PI, rec.skin_lab[1], rec.skin_lab[2],
               std::hypot(rec.skin_lab[1], rec.skin_lab[2]),
               std::atan2(rec.skin_lab[2], rec.skin_lab[1]) * 180.0 / M_PI, o.skin_portra_strength);
    }
  }

  rec.counts = negicc::apply_skin(rgb, iw, ih, channels, enc, &out.wide, mask, rec.applied);
  rec.ran = true;
  rec.ms = (omp_get_wtime() - t0) * 1000.0;
  const double px = (double)rec.counts.pixels;
  if (mask.empty()) {
    negicc::log_warn("--skin: no skin found in this picture (%d of %d cells at least half skin, %d closer looks%s); it is "
             "written unchanged\n", rec.cells_half, res.num_patches, rec.half_tiles + rec.quarter_tiles,
             rec.cells_half > 0 && !mask.colours.valid ? ", none of a skin hue" : "");
  } else {
    negicc::log_info("Skin stage: at white %.4f%% -> %.4f%%, at black %.4f%% -> %.4f%% of the picture; lightness %+.2f stops, "
             "saturation %+.0f %%, hue %+.1f degrees through a mask of %.2f%% of the picture (%d of %d cells at "
             "least half skin, %d + %d closer looks; skin L* %.1f a* %.1f b* %.1f before); %.2f%% of the pixels "
             "changed; %.0f ms\n",
             100.0 * rec.counts.white_before / px, 100.0 * rec.counts.white_after / px,
             100.0 * rec.counts.black_before / px, 100.0 * rec.counts.black_after / px, rec.applied.lightness,
             100.0 * rec.applied.saturation, rec.applied.hue, 100.0 * mask.share, rec.cells_half, res.num_patches,
             rec.half_tiles, rec.quarter_tiles, rec.skin_lab[0], rec.skin_lab[1], rec.skin_lab[2],
             100.0 * rec.counts.changed / px, rec.ms);
  }
  if (!o.skin_mask_out.empty()) scan.skin_overlay = negicc::skin_overlay(preview.data(), mask);
  return 0;
}

// ---- write: the output file and its sidecar -------------------------------------------------------------------------
// The picture's TIFF, or the density file with its print CLFs, and the JSON sidecar that records the conversion.

// The density file and its print CLF: the density record, the print --print names, and the file. The record's JSON
// goes to density_json for the sidecar, the print to prints; opened is set once the density file is opened for
// writing. Returns 0, or nonzero when a print or a file cannot be made.
static int write_density(const Options& o, const Setup& s, Scan& scan, Conversion& c, std::string& density_json,
                         negicc::DensityPrints& prints, OutputSet& outs, bool& opened) {
  LibRaw* proc = scan.proc.get();
  int ret;
  // The density file and its metadata (the print part of negicc.h): the same record in the file and in the sidecar.
  negicc::DensityRecord rec;
  rec.measure = o.density_measure;
  rec.encoding = c.density.encoding;
  rec.container = o.output_dpx ? "dpx" : "tiff";
  rec.bundle_key = s.bundle.key;
  const double* fb = scan.film_base_rgb() ? scan.film_base_rgb() : s.bundle.film_base_avg_d;
  for (int k = 0; k < 3; ++k) rec.film_base_rgb[k] = fb[k];
  rec.film_base_source = scan.film_base.found ? scan.film_base.source : "bundle";
  rec.matrix = &s.bundle.density_matrix[o.density_measure];
  rec.bundle = &s.bundle;
  rec.clip = &c.density.clip;
  if (c.station_params) {
    rec.has_balance = true;
    rec.balance_e = (*c.station_params)[0];
    rec.balance_g = (*c.station_params)[1];
    rec.balance_b = (*c.station_params)[2];
    rec.balance_target = c.bundle_target_name;
  }
  rec.print_search = s.density_print_search;
  rec.tool_version = std::string("neg_process ") + neg_process_version();
  // The print of the file (the print part of negicc.h), for the print material --print names: how the frame prints on
  // it, recorded in the metadata, and the CLF that goes beside it. Without --print there is none.
  prints = negicc::density_prints(rec, o.output, o.print);
  // A print asked for and not made fails the run, as on a picture output (and writes nothing, below).
  if (!prints.error.empty()) negicc::log_error("--print: %s\n", prints.error.c_str());
  rec.print_json = prints.metadata_json;
  density_json = negicc::density_metadata_json(rec);
  DensityFileInfo info;
  info.make = proc->imgdata.idata.make;
  info.model = proc->imgdata.idata.model;
  info.software = rec.tool_version;
  info.timestamp = (long long)proc->imgdata.other.timestamp;
  info.file_name = o.output;   // the DPX header names the output, not the temporary file it is written to
  const negicc::RgbInput img = scan.image();
  if (!prints.error.empty()) return 1;
  // The CLF, then the density file, each to its staged temporary (OutputSet): the run's write renames them all only
  // when every one is written.
  std::string clf_tmp;
  if (!prints.path.empty()) {
    clf_tmp = outs.stage(prints.path);
    if (clf_tmp.empty()) return 1;
  }
  const std::string out_tmp = outs.stage(o.output);
  if (out_tmp.empty()) return 1;
  ret = write_print_clf(rec, prints, clf_tmp);
  if (ret == 0) {
    negicc::log_info("Writing %s '%s'\n", o.output_dpx ? "DPX" : "TIFF", negicc::control_escaped(o.output).c_str());
    ret = o.output_dpx ? write_density_dpx(out_tmp, img.pixels, img.width, img.height, img.channels, density_json,
                                           c.density.encoding, o.density_measure, info, &opened)
                       : write_density_tiff(out_tmp, img.pixels, img.width, img.height, img.channels, density_json,
                                            info, &opened);
  }
  return ret;
}

// The output's colour space as the sidecar names it, from its encoding and the profile attached.
static std::string colorspace_name(const Options& o, negicc::OutputEncoding encoding, const std::string& attach_profile) {
  std::string cs_name = "camera-linear";
  if (encoding == negicc::ENCODE_SRGB) {
    cs_name = "srgb";
  } else if (encoding == negicc::ENCODE_SRGB_LINEAR) {
    cs_name = "srgb-linear";
  } else if (encoding == negicc::ENCODE_CUSTOM) {
    cs_name = attach_profile;
  } else if (encoding == negicc::ENCODE_NONE) {
    cs_name = attach_profile.empty() ? "camera-linear" : attach_profile;
  } else if (encoding == negicc::ENCODE_DENSITY) {
    cs_name = o.colorspace;
  } else if (encoding == negicc::ENCODE_CLAY) {
    cs_name = "clay";
  } else if (encoding == negicc::ENCODE_LARGE) {
    cs_name = "large";
  }
  return cs_name;
}

// Where the frame came from, as the sidecar names it: auto (or auto_fallback), cli, or none.
static std::string roi_source_name(const Options& o, const Scan& scan) {
  std::string roi_source = "none";
  if (o.roi_auto) {
    roi_source = (scan.frame_det.conf < negicc::kLowFrameConfidence) ? "auto_fallback" : "auto";
  } else if (scan.has_roi) {
    roi_source = "cli";
  }
  return roi_source;
}

// The sidecar's contents (sidecar.cc write_json_sidecar): the conversion, its inputs, the search, the print and
// the tone stage, recorded into sc from the run's options, setup, scan and conversion.
static void fill_sidecar(Sidecar& sc, const Options& o, const Setup& s, Scan& scan, Conversion& c,
                         const nlohmann::ordered_json& used, const std::string& density_json,
                         const std::string& cs_name, const std::string& roi_source, bool film_base_applied) {
  LibRaw* proc = scan.proc.get();
  const negicc::OutputEncoding encoding = c.out.encoding;
  const int out_w = proc->imgdata.sizes.iwidth, out_h = proc->imgdata.sizes.iheight;
  sc.output_path = o.output;
  sc.argc = o.argc;
  sc.argv = o.argv;
  sc.proc = proc;
  sc.files = o.files;
  sc.file_fingerprints = &s.input_fingerprints;
  sc.orig_w = scan.orig_w;
  sc.orig_h = scan.orig_h;
  sc.has_roi = scan.has_roi;
  sc.roi = scan.roi;
  sc.roi_source = roi_source;
  sc.frame_det = o.roi_auto ? &scan.frame_det : nullptr;
  // The format the base detection used, given or --roi auto's default, as the frame (--roi) is recorded given or found:
  // the replay reads the base around the same format, and its own replay command is the same.
  if (scan.base_det_format != negicc::FILM_FORMAT_AUTO) sc.film_format = negicc::film_format_name(scan.base_det_format);
  sc.rot_cw = scan.rot_cw;
  sc.hflip = scan.hflip;
  sc.vflip = scan.vflip;
  sc.out_w = out_w;
  sc.out_h = out_h;
  sc.film_base_applied = film_base_applied;
  sc.film_base_rgb.assign(c.sidecar_film_base_rgb.begin(), c.sidecar_film_base_rgb.end());
  sc.profile_film_base_rgb = c.sidecar_profile_film_base_rgb;
  sc.film_base_source = film_base_applied ? scan.film_base.source : c.film_base_source;
  sc.print_floor_applied = scan.print_floor_applied;
  sc.print_floor_found_source = scan.print_floor_found_source;
  sc.print_floor_k = scan.print_floor_k;
  sc.knob_base_a = scan.cand.knob_base_a;
  sc.print_floor_frame = scan.print_floor_frame;
  sc.print_floor_frame_conf = scan.print_floor_frame_conf;
  for (int k = 0; k < 3; ++k) sc.print_floor_found_rgb[k] = scan.print_floor_found_rgb[k];
  sc.film_base_detection = s.is_bundle ? &scan.film_base : nullptr;
  sc.uncalibrated_rgb = scan.uncalibrated_rgb.active ? &scan.uncalibrated_rgb : nullptr;
  sc.span_precond = (scan.uncalibrated_rgb.active && scan.uncalibrated_rgb.no_rebate) ? &scan.span_precond : nullptr;
  sc.film_base_capture_json = scan.base_capture_json;
  sc.density_json = density_json;
  // As the sidecar's writer writes it: a byte that is not UTF-8 as U+FFFD.
  sc.used_json = used.dump(-1, ' ', false, nlohmann::ordered_json::error_handler_t::replace);
  sc.density_fit_off = s.density && s.white_light && o.fit_curves == Options::kFitCurvesOff;
  sc.print_fit_off = !s.print_id.empty() && s.white_light && o.fit_curves == Options::kFitCurvesOff;
  const bool any_print = !s.print_id.empty() || (s.density && !o.print.material.empty());
  sc.fit_clut_arg = (!any_print && !s.scene_picture) || o.fit_clut == Options::kFitClutAuto ? nullptr
                    : o.fit_clut == Options::kFitClutOn                                     ? "on"
                                                                                            : "off";
  // The CLUT fit: a scene picture's from its stages (scan.cand), else the print's or a reused run's (s).
  const negicc::ClutFitResult& cm = scan.cand.clut_fit;
  sc.clut_fit_scene = s.print_id.empty() && !s.density && (cm.cells || s.clut_fit_cells);
  sc.clut_fit_cells = cm.cells ? cm.cells.get() : s.clut_fit_cells.get();
  sc.clut_fit = cm.cells ? cm.clut_fit.get() : s.clut_fit.get();
  sc.clut_fit_ms = cm.cells ? cm.ms : s.clut_fit_ms;
  sc.clut_fit_x_hi = cm.cells ? cm.x_hi : s.clut_fit_x_hi;
  sc.clut_fit_encoding = cm.cells ? cm.encoding : s.clut_fit_encoding;
  sc.clut_fit_keeps_outside = cm.cells ? cm.keeps_outside : s.clut_fit_keeps_outside;
  sc.scene_fit_off = s.scene_picture && s.white_light && o.fit_curves == Options::kFitCurvesOff;
  sc.scene_at_print = scan.cand.auto_res.print_exposure != nullptr || s.cached_sidecar.print_exposure != nullptr;
  {
    const negicc::PrintExposure* px = scan.cand.auto_res.print_exposure ? scan.cand.auto_res.print_exposure.get()
                                                                 : s.cached_sidecar.print_exposure.get();
    sc.scene_print_target = px && px->bracket_given ? (int)std::lround(px->t) - 1 : -1;
  }
  sc.scene_print_id = s.scene_print.id;
  sc.scene_print_base_k = scan.scene_print_base_k;
  sc.scene_tone_arg = o.tone_stage == Options::kToneStageOff                ? "off"
                      : o.tone_stage == Options::kToneStageOn               ? "on"
                      : o.tone_fallback == negicc::kToneFallbackHighlightsFirst     ? "highlights_first"
                      : o.tone_fallback == negicc::kToneFallbackLeastTotal          ? "least_total"
                                                                            : nullptr;
  sc.print_value = s.print_value;
  sc.print_settings = s.print_settings;
  sc.print_id = s.print_id;
  sc.print_name = s.print_name;
  sc.scene = s.print_id.empty() && !s.density;
  if (!o.colorspace.empty() && !s.density) {
    sc.picture = s.print_id.empty() ? "scene" : "print";
    sc.picture_choice = !o.print.material.empty() ? "--print"
                        : o.scene                 ? "--scene"
                        : s.print_not_made.empty() ? "default"
                                                  : "scene: the profile cannot print (" + s.print_not_made + ")";
  }
  sc.print_file = s.print_file;
  sc.print_file_sha256 = s.print_file_sha256;
  if (s.is_bundle) sc.bundle_files = bundle_side_files(s.bundle);
  sc.print_greys_not_held = s.print_greys_not_held;
  sc.print_greys_own = s.print_greys_own;
  std::string print_bracket_name;   // a picture print's bracket as recorded: nearest its final A
  if (!s.print_id.empty()) {
    sc.print_a = s.print_a;
    sc.print_a_is_apd = s.bundle.has_standard_density;
    sc.grey_balance_synthesized = s.bundle.grey_balance.synthesized;
    for (int c = 0; c < 3; ++c) sc.print_paper_xyz[c] = s.print.paper_xyz[c];
    // The recorded bracket and its A_mid: the one nearest the final A (after the knobs, their moved A), as the search
    // names the one nearest its own. The picture renders through the search's bracket's print ICC either way.
    if (c.bundle_target_idx >= 0 && !s.print.continuum.a_mid.empty() && !s.bundle.targets.empty()) {
      const int nearest = negicc::nearest_bracket(s.print.continuum.a_mid, s.print_a);
      if (nearest >= 0 && (size_t)nearest < s.bundle.targets.size()) {
        sc.print_bracket_a_mid = s.print.continuum.a_mid[nearest];
        print_bracket_name = s.bundle.targets[nearest].name;
      }
    }
    negicc::print_tilt_at(s.bundle, s.print_a, sc.print_tilt);   // a picture print always has its search's A (solve)
    if (s.print_searched) {
      sc.print_searched = true;
      sc.print_a0 = s.print_res.a0;
      sc.print_target_l = s.print_res.target_mean_l;
      sc.print_steps = s.print_res.steps;
      sc.print_converged = s.print_res.converged;
      sc.print_above_knee = s.print_res.above_knee;
      for (int c = 0; c < 3; ++c)
        sc.print_past_knee[c] = s.print_res.past_knee[c], sc.print_past_cut[c] = s.print_res.past_cut[c];
      for (int c = 0; c < 3; ++c) sc.print_above_white[c] = s.print_res.above_white[c];
      for (int c = 0; c < 3; ++c) sc.print_at_white[c] = s.print_res.at_white[c];
      sc.print_a0_at_end = s.print_res.a0_at_range_end;
      for (int c = 0; c < 3; ++c) sc.print_last_move[c] = s.print_res.last_move[c];
      sc.print_stopped_by = s.print_res.stopped_by;
      sc.print_gains_held = s.print_res.gains_held;
    }
  }
  sc.balance_gains = s.white_light ? scan.balance_gains : nullptr;
  sc.profile_path = s.is_bundle ? s.bundle.path : s.film_prof_arg;
  sc.is_bundle = s.is_bundle;
  if (s.is_bundle) sc.donor_bundle_key = s.bundle.donor_bundle_key;
  sc.bundle_target_name = print_bracket_name.empty() ? c.bundle_target_name : print_bracket_name;
  sc.bundle_target_idx = c.bundle_target_idx;
  sc.input_space = s.bundle.input_space;
  sc.merged_matrix = c.merged_matrix;
  sc.exposure_comp = c.exposure_comp;
  sc.gain_g = c.gain_g;
  sc.gain_b = c.gain_b;
  sc.station_params = c.station_params ? c.station_params->data() : nullptr;
  sc.pin_mask = c.pin_mask;
  if (s.pinned_search) {
    sc.pin_values[0] = o.exposure_comp;
    sc.pin_values[1] = o.gain_g;
    sc.pin_values[2] = o.gain_b;
    sc.pin_target = s.manual_target_idx;
  }
  sc.knee = c.knee;
  sc.shoulder = c.shoulder;
  if (encoding != negicc::ENCODE_SRGB && !negicc::is_wide_encoding(encoding) && sc.shoulder.active()) {
    // Only the sRGB output applies the roll-off: record it as off (keeping the measured 99.5% point).
    sc.shoulder.x_hi = 1.0f;
    sc.shoulder.source = "off";
    sc.shoulder.has_knee = false;
  }
  sc.dino = s.use_dino && !scan.has_auto_res && !s.has_cached_sidecar ? &c.dino_res : nullptr;
  sc.search_renderer = dynamic_cast<const negicc::GpuRenderer*>(s.renderer.get())       ? "gpu"
                       : dynamic_cast<const negicc::CompareRenderer*>(s.renderer.get()) ? "cpu, compared with the gpu"
                                                                                : "cpu";
  sc.dino_model = s.dino_path;
  sc.dino_backend = s.has_cached_sidecar ? s.cached_sidecar.dino_backend
                                         : (s.use_dino ? std::string(s.engine.backend_used()) : o.dino_backend);
  sc.dino_arg = o.dino_arg;
  sc.dino_iters_given = o.dino_iters_given;
  if (o.dino_backend != "auto") sc.dino_backend_arg = o.dino_backend;
  sc.dino_iters = o.dino_iters;
  sc.auto_res = scan.has_auto_res && !s.has_cached_sidecar ? &scan.cand.auto_res : nullptr;
  if (sc.auto_res && scan.shadow_search.ran)
    sc.shadow_json_str = shadow_alternative_json(scan.shadow_search, scan.shadow_choice).dump();
  if (s.has_cached_sidecar) {
    // The previous run's search records, its intent field and its curves' record carry over unchanged.
    if (s.cached_sidecar.is_auto) {
      sc.cached_auto_json_str = s.cached_sidecar.auto_json_str;
    } else {
      sc.cached_dino_json_str = s.cached_sidecar.dino_json_str;
      sc.cached_dino_views_ms = s.cached_sidecar.t_dino_views_ms;
      sc.cached_dino_render_ms = s.cached_sidecar.t_dino_render_ms;
      sc.cached_dino_infer_ms = s.cached_sidecar.t_dino_infer_ms;
      sc.cached_dino_search_ms = s.cached_sidecar.t_dino_search_ms;
    }
    sc.cached_intent_field_json_str = s.cached_sidecar.intent_field_json_str;
    sc.cached_heads_json_str = s.cached_sidecar.heads_json_str;
    sc.cached_input_curves_json_str = s.cached_sidecar.input_curves_json_str;
    if (!s.print_id.empty() && std::isfinite(s.print_a))
      sc.cached_print_search_json_str = s.cached_sidecar.print_search_json_str;
  }
  if (scan.cand.has_knob_res) {
    sc.has_knobs = true;
    sc.brightness = o.brightness;
    sc.tint = o.tint;
    sc.warmth = o.warmth;
    for (int i = 0; i < 3; ++i) sc.knob_base[i] = scan.cand.knob_base[i];
    sc.knob_res = scan.cand.knob_res;
    sc.has_knob_searched = scan.cand.has_knob_searched;
    for (int i = 0; i < 3; ++i) sc.knob_searched[i] = scan.cand.knob_searched[i];
    sc.knob_searched_residual = scan.cand.knob_searched_residual;
  } else if (s.density && o.knobs_given && !o.print.material.empty()) {
    sc.brightness = o.brightness;
    sc.tint = o.tint;
    sc.warmth = o.warmth;
  }
  sc.auto_frame_half = scan.auto_frame_half;
  sc.colorspace = cs_name;
  sc.input_profile = o.input_profile;
  sc.t_raw_decode_ms = scan.t_raw_decode_ms;
  sc.t_frame_det_ms = scan.t_frame_det_ms;
  sc.t_full_conversion_ms = scan.t_full_conversion_ms;
  sc.t_tiff_write_ms = scan.t_tiff_write_ms;
  sc.t_auto_ms = scan.t_auto_ms;
  sc.t_analysis_ms = scan.t_analysis_ms;
  for (int i = 0; i < 3; ++i) {
    sc.head_path[i] = s.head_path[i];
    sc.head_fp[i] = s.head_fp[i];
  }
  sc.replay_source = s.replay_source;
  sc.tone_curve = scan.tone_applied ? &scan.tone_curve
                 : scan.tone_moved_nothing ? nullptr
                 : scan.cand.has_tone              ? &scan.cand.tone_curve
                                           : nullptr;
  sc.tone_targets = scan.tone_applied || scan.tone_moved_nothing ? &scan.tone_targets : nullptr;
  sc.tone_moved_nothing = scan.tone_moved_nothing;
  sc.tone_share = scan.tone_share;
  sc.tone_shadow_share = scan.tone_shadow_share;
  // The rule that chose the curve where no share of the moves held both ends (Options::tone_fallback).
  if (scan.tone_fell_back)
    sc.tone_fallback = o.tone_fallback == negicc::kToneFallbackShadowsFirst      ? "shadows_first"
                       : o.tone_fallback == negicc::kToneFallbackHighlightsFirst ? "highlights_first"
                                                                         : "least_total";
  sc.tone_applied = scan.tone_applied;
  sc.tone_clip = &scan.tone_clip;
  if (!scan.cand.input_curves_source.empty()) {
    sc.input_curves_source = scan.cand.input_curves_source;
    sc.input_curves = &scan.cand.input_curves;
    sc.cli_input_curves = scan.cand.has_knob_curves ? &scan.cand.knob_curves : nullptr;
    sc.curve_fit = (scan.cand.input_curves_source == "fit" || scan.cand.input_curves_source == "auto") &&
                           !s.has_cached_sidecar
                       ? &scan.cand.curve_fit
                       : nullptr;
  }
  if (s.print_fit_ran) {   // the print's own curve fit (fit_print_curves), in the scene fit's block
    sc.input_curves_source = o.fit_curves == Options::kFitCurvesOn ? "fit" : "auto";
    sc.input_curves = &s.print_fit.fit.curves;
    sc.cli_input_curves = nullptr;
    sc.curve_fit = &s.print_fit;
  }
  if (scan.cand.tone_stage_ran && !s.has_cached_sidecar) {
    sc.tone_stage_plan = &scan.cand.tone_stage;
    sc.tone_plan = &scan.cand.tone_plan;
  }
  if (scan.skin.ran) sc.skin = &scan.skin;
  sc.skin_head_file = o.skin_head_file;
}

int write(const Options& o, const Setup& s, Scan& scan, Conversion& c) {
  LibRaw* proc = scan.proc.get();
  const std::string& attach_profile = c.out.attach_profile;
  const negicc::OutputEncoding encoding = c.out.encoding;

  const nlohmann::ordered_json used = conversion_used(o, s, scan, c);

  const double t_tiff_0 = omp_get_wtime();
  int ret = 0;
  std::string density_json;
  negicc::DensityPrints prints;
  bool opened = false;
  // Every output goes to a temporary file beside it and is renamed into place only when all are written: a run that
  // fails leaves each file that was there as it was (OutputSet).
  OutputSet outs;
  if (s.density) {
    ret = write_density(o, s, scan, c, density_json, prints, outs, opened);
  } else {
    const std::string out_tmp = outs.stage(o.output);
    if (out_tmp.empty()) {
      ret = 1;
    } else {
      negicc::log_info("Writing TIFF '%s'\n", negicc::control_escaped(o.output).c_str());
      ret = write_tiff(proc, attach_profile, out_tmp, s.is_bundle ? c.embedded_icc : std::vector<uint8_t>{},
                       scan.rgb3.empty() ? nullptr : scan.rgb3.data(), &opened);
    }
    // --skin mask_out: the mask as a green overlay on the picture before the move, at the mask's size.
    if (ret == 0 && !o.skin_mask_out.empty() && scan.skin.ran) {
      const std::string mask_tmp = outs.stage(o.skin_mask_out);
      if (mask_tmp.empty()) {
        ret = 1;
      } else {
        negicc::log_info("Writing the skin mask's overlay '%s'\n", negicc::control_escaped(o.skin_mask_out).c_str());
        const int mw = scan.skin.mask_w, mh = scan.skin.mask_h;
        ret = skin_overlay_is_jpeg(o.skin_mask_out)
                  ? write_rgb8_jpeg(mask_tmp, scan.skin_overlay.data(), mw, mh)
                  : write_rgb8_tiff(mask_tmp, scan.skin_overlay.data(), mw, mh,
                                    std::string("neg_process ") + neg_process_version());
        scan.skin.mask_out = o.skin_mask_out;
      }
    }
  }
  scan.t_tiff_write_ms = (omp_get_wtime() - t_tiff_0) * 1000.0;

  // An older sidecar describes the picture that was at the output. A failed run replaced nothing, so the sidecar stays,
  // except where the output is a device or a pipe written directly and its writing began. With --no-metadata it goes
  // once the picture that replaces it is in place. Every failure exits 1.
  const std::string json_path = o.output + ".json";
  if (ret != 0) {
    if (opened && outs.any_direct()) unlink(json_path.c_str());
    return 1;
  }
  if (o.no_metadata) {
    if (!outs.commit()) return 1;
    unlink(json_path.c_str());
    return 0;
  }

  const std::string cs_name = colorspace_name(o, encoding, attach_profile);
  const std::string roi_source = roi_source_name(o, scan);

  // A bundle conversion takes the film base read from the scan (Scan::film_base), else the bundle's.
  const bool film_base_applied = s.is_bundle && scan.film_base.found;

  Sidecar sc;
  fill_sidecar(sc, o, s, scan, c, used, density_json, cs_name, roi_source, film_base_applied);
  // A density file's print, as its replay gives it.
  if (s.density && !prints.path.empty()) {
    sc.print_value = negicc::print_settings_value(o.print, prints.material);
    sc.print_settings = negicc::print_settings_record(prints.material);
  }
  // The sidecar last: staged and written, then every output renamed into place, the sidecar after the files it
  // describes. A sidecar that cannot be written fails the run, which replaces nothing.
  const std::string json_tmp = outs.stage(json_path);
  if (json_tmp.empty() || !write_json_sidecar(sc, json_tmp)) return 1;
  return outs.commit() ? 0 : 1;
}

