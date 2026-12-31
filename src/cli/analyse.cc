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


// neg_process half-size analysis stage: film base detection, white-light channel balance, parameter search,
// curve fit, CLUT fit, tone-stage planning, shadow alternative evaluation, and knob solving.

#include <omp.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "libraw/libraw.h"
#include "common.h"
#include "print/light_adapt.h"
#include "cli/cli_internal.h"

// --target, -E, --gain_g and --gain_b on a pinned search (Setup::pinned_search): held by the search and the curve
// fit, which solve the rest.
static void set_search_pins(const Options& o, const Setup& s, negicc::ParamSearchOptions& opts) {
  if (!s.pinned_search) return;
  opts.pin_target = s.manual_target_idx;
  if (o.exposure_given) opts.pin_mask |= negicc::PIN_E;
  if (o.gain_g_given) opts.pin_mask |= negicc::PIN_G;
  if (o.gain_b_given) opts.pin_mask |= negicc::PIN_B;
  opts.pin_e = o.exposure_comp;
  opts.pin_g = o.gain_g;
  opts.pin_b = o.gain_b;
}


// The bracket of given values (the search's is its own): on a bundle without the search, --target, with -E and
// both gains (prepare).
static int given_target_idx(const Setup& s) { return s.is_bundle ? s.manual_target_idx : -1; }

// A frame that is the whole image (--roi auto that fell back, or a given --roi that is the whole image, as --roi
// auto's fallback records it, so that its replay fits the same): the grid may hold rebate, bare light or holder,
// which the curve fit and its re-anchoring leave out (ParamSearchOptions::fallback_crop). A base given on white light
// (a capture, or a previous run's) is unexposed film as a rebate is, so cells at its level are left out too.
static void set_fit_frame(const Options& o, const Setup& s, const Scan& scan, negicc::ParamSearchOptions& p) {
  p.fallback_crop = o.roi_auto ? scan.frame_det.conf < negicc::kLowFrameConfidence : scan.has_roi && scan.frame_is_whole;
  p.film_base_is_rebate = scan.film_base.is_rebate() || (s.white_light && scan.has_given_base);
}

// The previous run's Auto result (bracket and its final E, g, b; with fitted curves, the re-metered E and the fit's
// g, b on the combined profile the curves were replayed into) in place of the search.
static void restore_cached_auto(Setup& s, Scan& scan) {
  if (!s.print_id.empty() && std::isfinite(s.cached_sidecar.print_a))
    s.print_a = s.cached_sidecar.print_a;
  scan.cand.auto_res.target_idx = s.cached_sidecar.target_idx;
  scan.cand.auto_res.target_name = s.cached_sidecar.target_name;
  scan.cand.auto_res.params = {s.cached_sidecar.base_e, s.cached_sidecar.base_g, s.cached_sidecar.base_b, 1.0f};
  scan.has_auto_res = true;
}

// What the warnings about a film base read from a clipped scan offer: a shorter scan, and a capture of unexposed film
// where it is taken (a single CFA RAW, on either light).
static const char* clipped_base_remedy(const Options& o) {
  return o.input_mode == negicc::InputMode::kRaw ? "give --film_base <capture of unexposed film> or scan at a shorter exposure"
                                         : "scan at a shorter exposure";
}

// A film base read from the scan's rebate while the light around the film clipped (the frame detector's record): a
// scan that long can make the rebate read wrong, though no sample of it is at the clip. A base from the thinnest film
// is not said to be: on scans where both are read it agrees with the rebate. Said once, after the conversion's last
// reading of the base (white light reads it twice, before and after the camera channels' balance). A rebate the
// sensor clipped is never the base (detect_base refuses it and says so).
void warn_base_from_clipped_light(const Options& o, const Scan& scan) {
  const negicc::FilmBaseDetection& fb = scan.film_base;
  if (scan.has_given_base || !fb.is_rebate() || !fb.light_clipped) return;
  negicc::log_warn("the light around the frame is clipped, so the film base read from the scan (the rebate) may be wrong; "
           "%s\n", clipped_base_remedy(o));
}

// The film base read from the scan for a bundle conversion (the film base detector part of negicc.h): from the
// whole half-size image (flat field applied) and the frame detector's base patch on the full image, as the companion
// application's Auto reads it. On the zero-copy CFA path (Sony RAWs, pixel shift) that is the station's reading; the
// white-light decode runs the detector on the mosaic before decoding it (find_frame), as the station's does;
// white-light RGB files run it on the full RGB image and accept the rebate only when physical film bounds are found
// (rgb_rebate_detection_trusted), while TriLED RGB files and three captures stay on the statistics.
// A film base given in its place (--film_base's capture, or a previous run's: Scan::has_given_base) is taken as it
// is.
// |white|: the clipping level of half's samples before its flat field (the film base detector part of negicc.h).
void detect_base(const Options& o, const Setup& s, Scan& scan, const negicc::RgbView& half,
                        const negicc::FrameDetection* det, int sensor_w, int sensor_h, float white) {
  if (!s.is_bundle) return;
  if (scan.has_given_base) {  // --film_base's capture, or a previous run's: logged where it was read
    scan.film_base = scan.given_base;
    // The scan's own light (tri,...): a capture read by this run is under the scan's light, at the scan's exposure; the
    // base the conversion takes is that under the profile's light, as the scan's pixels are (a previous run's is
    // already).
    if (scan.has_base_capture && adapts_light(s) && white > 0.0f) {
      negicc::FilmBaseDetection& fb = scan.film_base;
      double adapted[3];
      negicc::adapt_light_rgb(s.light_adapt.c, white, fb.rgb, adapted);
      double back[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
      if (s.bundle.has_crosstalk) negicc::invert3(s.bundle.crosstalk_matrix_d, back);
      for (int c = 0; c < 3; ++c) {
        fb.rgb[c] = adapted[c];
        fb.decode_rgb[c] = back[c * 3] * adapted[0] + back[c * 3 + 1] * adapted[1] + back[c * 3 + 2] * adapted[2];
      }
      negicc::log_info("Film base (capture) under the profile's light (--light_source tri,...): R=%.1f G=%.1f B=%.1f\n",
               fb.rgb[0], fb.rgb[1], fb.rgb[2]);
    }
    return;
  }
  const double* xt = (s.bundle.has_crosstalk && !s.white_light) ? s.bundle.crosstalk_matrix_d : nullptr;
  const bool found = negicc::detect_film_base(half, det, sensor_w, sensor_h, xt, white, scan.film_base);
  const negicc::FilmBaseDetection& fb = scan.film_base;
  // A base at the sensor's clip: the rebate's patch refused for it, or the thinnest film the base is then read
  // from at the clip itself.
  const bool from_thinnest = found && fb.source == negicc::kFilmBaseSourceStatistics;
  const char* clip_remedy = clipped_base_remedy(o);
  if (from_thinnest && fb.thinnest_clipped) {
    negicc::log_warn("the scan clips its film base (%s at the sensor's clip): the base read from it is the clip, below the "
             "true base; %s\n",
             fb.rebate_clipped ? "the rebate and the thinnest film are" : "the thinnest film is", clip_remedy);
  } else if (fb.rebate_clipped) {
    negicc::log_warn("the scan clips its film base (the rebate is at the sensor's clip): the base is read from %s instead, "
             "below the true base; %s\n",
             found ? "the thinnest film" : "the profile bundle", clip_remedy);
  }
  if (found) {
    negicc::log_info("Film base (%s): R=%.1f G=%.1f B=%.1f\n", fb.source.c_str(), fb.rgb[0], fb.rgb[1], fb.rgb[2]);
  } else {
    negicc::log_info("Film base: none read from the scan; the bundle's\n");
  }
}

// --roi auto's frame: the detected crop, or the whole full_w x full_h image when the detection is not confident.
void take_detected_frame(Scan& scan, int full_w, int full_h) {
  if (scan.frame_det.conf < negicc::kLowFrameConfidence) {
    scan.roi[0] = 0;
    scan.roi[1] = 0;
    scan.roi[2] = full_w;
    scan.roi[3] = full_h;
  } else {
    for (int i = 0; i < 4; ++i) scan.roi[i] = scan.frame_det.crop[i];
  }
  scan.has_roi = true;
}

static void solve_tone_plan(Scan& scan, bool verbose) {
  // The descriptors of the final render's preview, and the curve between them and the heads' predictions.
  scan.cand.tone_plan = negicc::TonePlanCurve{};
  scan.cand.tone_stage_ran = true;
  negicc::ToneStagePlan& tp = scan.cand.tone_stage;
  if (tp.skipped || tp.preview.empty()) return;
  const size_t npx = tp.preview.size() / 3;
  scan.cand.tone_plan.render = negicc::tone_descriptors(tp.preview.data(), npx);
  scan.cand.tone_plan.curve = tone_plan(scan.cand.tone_plan.render, tp.pred_mean[negicc::ToneHead::kL2],
                                        tp.pred_mean[negicc::ToneHead::kL98], tp.pred_mean[negicc::ToneHead::kR9010], 1.0,
                                        &scan.cand.tone_plan.targets);
  tp.planned = true;
  scan.cand.has_tone = true;
  scan.cand.tone_curve = scan.cand.tone_plan.curve;
  if (verbose) {
    const negicc::TonePlanCurve& t = scan.cand.tone_plan;
    negicc::log_info("Tone: L2 %.1f -> %.1f, L98 %.1f -> %.1f, L90-L10 %.1f -> %.1f; curve black %.2f white %.2f "
             "gamma %.3f contrast %.3f\n",
             (float)t.render.L2, (float)t.targets.L2, (float)t.render.L98, (float)t.targets.L98,
             (float)t.render.range(), (float)t.targets.range, (float)t.curve.black, (float)t.curve.white,
             (float)t.curve.gamma, (float)t.curve.contrast);
  }
}

// Logs --roi auto's detection, and warns when it fell back or the frame is vertical and not turned.
void print_frame_detection(const Setup& s, const Scan& scan) {
  const negicc::FrameDetection& det = scan.frame_det;
  const char* axis_name = det.axis == 'h' ? "h" : (det.axis == 'v' ? "v" : "undecided");
  negicc::log_info("Film frame: axis=%s format=%s orientation=%s rotation=%.2f deg gaps=%d frames=%d conf=%.2f%s%s\n",
         axis_name, negicc::film_format_name(det.format), det.orientation.c_str(), det.rotation_deg,
         det.n_gaps, 1 + (int)det.secondaries.size(), det.conf,
         det.reason.empty() ? "" : " reason: ", det.reason.c_str());
  if (det.n_gaps > 0) {
    negicc::log_info("  Gaps (sensor px):");
    for (int g = 0; g < 2; ++g)
      if (det.gaps[g][0] >= 0) negicc::log_info(" [%d, %d]", det.gaps[g][0], det.gaps[g][1]);
    negicc::log_info("\n");
  }
  negicc::log_info("  Frame (sensor px): x=%d y=%d w=%d h=%d (frame centre %.1f, %.1f, size %.1f x %.1f, %.1f px/mm)\n",
         scan.roi[0], scan.roi[1], scan.roi[2], scan.roi[3], det.primary.rect.cx,
         det.primary.rect.cy, det.primary.rect.w, det.primary.rect.h, det.px_per_mm);
  for (const negicc::FilmFrame& f : det.secondaries)
    negicc::log_info("  Frame %+d (sensor px): visible x=%d y=%d w=%d h=%d (%.0f%% of a frame)\n", f.index, f.visible[0],
           f.visible[1], f.visible[2], f.visible[3], 100.0f * f.visible_fraction);
  if (det.conf < negicc::kLowFrameConfidence) {
    negicc::log_warn("low detection confidence (conf=%.2f%s%s); falling back to the full sensor frame\n",
             det.conf, det.reason.empty() ? "" : ", reason: ", det.reason.c_str());
  }
  if (s.use_dino && det.axis == 'v' && scan.rot_cw == 0) {
    negicc::log_warn("axis=v, rot=0 (vertical frame without rotation may degrade DINOv3 intent accuracy)\n");
  }
}


// The curve fit's roll-off is the export's where no scene CLUT fit was composed after it: the curve fit measures it
// before the CLUT fit (which is composed for it), and the export's is measured on the table with the CLUT fit in it,
// as a run that reuses the record, or gives the knobs, measures it.
static bool curve_fit_rolloff_stands(const Scan& scan) {
  return scan.cand.has_curve_params && scan.cand.curve_fit.rolloff_measured && !scan.cand.clut_fit.clut_fit;
}

static bool scene_clut_fit_done(const Options& o, const negicc::ClutFitResult& m);

// Curve-fit options for this scan: default options for every calibrated camera RAW, linear DNG and ICC-tagged
// orange-mask scan (bit-exact unchanged), and guarded options for uncalibrated white-light C-41 RGB files.
static negicc::CurveFitOptions curve_fit_options_for(const Scan& scan) {
  return scan.uncalibrated_rgb.active ? negicc::uncalibrated_rgb_curve_fit_options() : negicc::CurveFitOptions{};
}

// --brightness on a scene held at the print's exposure whose picture has a curve fit or a CLUT fit
// (solve_knobs_and_rolloff): those fits made again on again, the balance searched at the knob's E (its slot holds the
// profile at t, nothing composed), as stages_after_search makes them after the search, without the tone stage's plan,
// and composed into the slot. fitted: the fits' E (held), g and b. The curves go to Scan::cand's knob_curves and the
// slot before them to curves_base_prof (where the knobs re-anchor them); the record keeps the run's fits without the
// knobs (input_curves, curve_fit, clut_fit), which a run of --tint or --warmth alone on it reuses.
static bool refit_after_balance(const Options& o, Setup& s, Scan& scan, const negicc::RgbView& frame,
                                double scan_shutter_s, double scan_iso, const negicc::ParamSearchOptions& search_opts,
                                const negicc::ParamSearchResult& again, negicc::ConversionParams& fitted) {
  const negicc::ProfileBundle& bundle = s.bundle;
  const double t0 = omp_get_wtime();
  const int encoding = (decides_as_srgb(o.colorspace) || s.density) ? negicc::ENCODE_SRGB : negicc::ENCODE_SRGB_LINEAR;
  negicc::ParamSearchOptions opts = search_opts;
  set_search_pins(o, s, opts);
  negicc::ClutFitResult clut;
  fitted = again.params;
  scan.cand.knob_curves = negicc::InputCurves{};
  const negicc::ParsedFilmProfile& base = negicc::active_search_profile(bundle, again);
  if (s.fit_curves_active) {
    scan.cand.curves_base_idx = again.target_idx;
    scan.cand.curves_base_prof = base;
    set_fit_frame(o, s, scan, opts);
    negicc::CurveFitResult fit;
    if (!negicc::run_curve_fit(bundle, s.engine, frame, scan_shutter_s, scan_iso, opts, again, curve_fit_options_for(scan),
                       encoding, nullptr, fit, s.fit_clut_active ? &clut : nullptr, keeps_outside_srgb(o, s))) {
      negicc::log_error("Fitting the input curves again at the exposure --brightness gives failed\n");
      return false;
    }
    if (s.fit_clut_active && !scene_clut_fit_done(o, clut)) return false;
    if (fit.fitted_prof) {
      scan.cand.active_prof_idx = again.target_idx;
      scan.cand.active_prof = *fit.fitted_prof;
    }
    fitted = fit.params;
    scan.cand.knob_curves = fit.fit.curves;
  } else {
    // The CLUT fit alone, at the roll-off measured on the search's result (scene_clut_fit_unfitted).
    const float x_hi = encoding == negicc::ENCODE_SRGB
                           ? negicc::measure_rolloff_x_hi(bundle, base.data, frame, scan_shutter_s, scan_iso,
                                                  again.params.e, again.params.g, again.params.b,
                                                  negicc::ParamSearchOptions{}.crop_ratio, nullptr, scan.film_base_rgb(),
                                                  search_renderer(o, s))
                           : 1.0f;
    if (!run_scene_clut_fit(bundle, s.engine, frame, scan_shutter_s, scan_iso, opts, again, encoding, x_hi, clut,
                            keeps_outside_srgb(o, s))) {
      negicc::log_error("The CLUT fit failed\n");
      return false;
    }
    if (!scene_clut_fit_done(o, clut)) return false;
    scan.cand.active_prof_idx = again.target_idx;
    scan.cand.active_prof = clut.fitted_prof ? *clut.fitted_prof : base;
  }
  negicc::log_info("Fits made again at the brightness's E %.4f: g %.4f b %.4f (%.0f ms)\n", fitted.e, fitted.g, fitted.b,
           (omp_get_wtime() - t0) * 1000.0);
  return true;
}

// The bracket's final E, g, b: Auto's (or the curve fit's) or the given values, moved by --brightness, --tint and
// --warmth when given (grey-point knobs, solved on the bracket's profile, combined when curves apply); then the
// highlight roll-off measured at them, on the bracket as it renders (its curves and its CLUT fit composed).
static bool solve_knobs_and_rolloff(const Options& o, Setup& s, Scan& scan, const negicc::RgbView& frame,
                                    double scan_shutter_s, double scan_iso) {
  const negicc::ProfileBundle& bundle = s.bundle;
  const int target_idx = scan.has_auto_res ? scan.cand.auto_res.target_idx : given_target_idx(s);
  const float base_e = scan.has_auto_res ? scan.cand.params().e : o.exposure_comp;
  const float base_g = scan.has_auto_res ? scan.cand.params().g : o.gain_g;
  const float base_b = scan.has_auto_res ? scan.cand.params().b : o.gain_b;
  float e = base_e, g = base_g, b = base_b;
  // Why solve_grey_knobs failed on bracket target_idx's profile (combined: with the fitted input curves).
  auto knob_failure = [&](const negicc::KnobSolveResult& r, bool combined) {
    const std::string name = negicc::control_escaped(bundle.targets[target_idx].name);
    if (!(base_e > 0.0f) || !(base_g > 0.0f) || !(base_b > 0.0f)) {
      negicc::log_error("--brightness, --tint and --warmth move E, g and b from the bracket's, and %s's are not all positive "
                "(E %g g %g b %g)\n", name.c_str(), base_e, base_g, base_b);
      return;
    }
    negicc::log_error("--brightness, --tint and --warmth move the grey that %s renders as neutral L* 50, and none was found "
              "on its profile%s: the grey-point solve ended %.2f dE76 from L* 50 a* 0 b* 0. Convert without the "
              "knobs%s\n", name.c_str(), combined ? " combined with the fitted input curves" : "", r.grey_miss,
              combined ? ", or with --fit_curves off" : "");
  };
  // On a print the knobs act on the print's own A, g and b, solved on its profile; E held.
  // A density output's knobs move its print CLFs (search_density_print), not its suggested balance.
  const bool knobs_here = o.knobs_given && !s.density;
  if (knobs_here && !s.print_id.empty() && std::isfinite(s.print_a) &&
      (bundle.targets.empty() || (target_idx >= 0 && target_idx < (int)bundle.targets.size()))) {
    scan.cand.knob_base[0] = base_e;
    scan.cand.knob_base[1] = base_g;
    scan.cand.knob_base[2] = base_b;
    scan.cand.knob_base_a = s.print_a;
    negicc::PrintKnobResult pk;
    if (!negicc::solve_print_knobs(s.print, s.print_a, base_g, base_b, o.brightness, o.tint, o.warmth, pk)) {
      negicc::log_error("Failed to solve the knobs on the print\n");
      return false;
    }
    s.print_a = pk.a;
    scan.cand.knob_res.e = base_e;
    scan.cand.knob_res.g = pk.g;
    scan.cand.knob_res.b = pk.b;
    scan.cand.knob_res.limited = pk.limited;
    for (int i = 0; i < 3; ++i) scan.cand.knob_res.grey_lab[i] = pk.grey_lab[i];
    scan.cand.has_knob_res = true;
    scan.cand.has_plain = s.tone_active && !s.has_cached_sidecar;  // the print without them: knob_base_a, base g, b
    negicc::log_info("Knobs on the print: A %.4f -> %.4f, g %.4f -> %.4f, b %.4f -> %.4f (E %.4f held); the grey L* %.3f "
             "a* %.3f b* %.3f%s\n", scan.cand.knob_base_a, pk.a, base_g, pk.g, base_b, pk.b, base_e, pk.grey_lab[0],
             pk.grey_lab[1], pk.grey_lab[2], pk.limited ? " (limited)" : "");
    return true;
  }
  if (knobs_here && target_idx >= 0 && target_idx < (int)bundle.targets.size()) {
    // Where the tone stage runs and no record is replayed, the conversion without the knobs (Scan::has_plain),
    // which its clip check is made on: the roll-off as a run without them measures it, and the active profile
    // before the knobs re-anchor its curves.
    if (s.tone_active && !s.has_cached_sidecar && s.print_id.empty()) {
      if (curve_fit_rolloff_stands(scan)) {
        scan.cand.plain_x_hi = scan.cand.curve_fit.x_hi;
        scan.cand.plain_q995 = scan.cand.curve_fit.x_hi_q995;
      } else {
        scan.cand.plain_x_hi = negicc::measure_rolloff_x_hi(
            bundle, active_profile(s, scan, target_idx).data, frame, scan_shutter_s, scan_iso, base_e, base_g, base_b,
            negicc::ParamSearchOptions{}.crop_ratio, &scan.cand.plain_q995, scan.film_base_rgb(),
            search_renderer(o, s));
      }
      scan.cand.has_plain_prof = target_idx == scan.cand.curves_base_idx && scan.cand.input_curves.active();
      if (scan.cand.has_plain_prof) {
        scan.cand.plain_prof = active_profile(s, scan, target_idx);
      }
      scan.cand.has_plain = true;
    }
    scan.cand.knob_base[0] = base_e;
    scan.cand.knob_base[1] = base_g;
    scan.cand.knob_base[2] = base_b;
    // A scene held at the print's exposure (brightness_searches_balance): its g and b are what the search finds with
    // E held, and they depend on E. The grey-point solve moves g and b with E so that one grey stays neutral, which
    // is not the balance the search finds at the new E (on one RGB-LED portrait at +0.6 stop: g 1.26 to 1.18 and b
    // 1.13 to 1.07 by the solve, 1.22 and 1.09 by the search, and the skin 1.1 to 1.3 a* greener with the solve's).
    // So: brightness alone gives E, the scene's balance is searched again with that E held, and tint and warmth move
    // the result of that. Where the curve fit or the CLUT fit ran after the search (white light by default), their
    // result is the picture's balance, and it depends on E too: they are made again on the balance searched at that
    // E, as after the search (without the tone stage's plan, which stays the one of the picture without the knobs),
    // and tint and warmth move their result, as on any curves.
    const bool balance_again = brightness_searches_balance(o, s) && scan.has_auto_res &&
                               scan.cand.auto_res.print_exposure && scan.has_scene_searched_prof;
    // The fits made again at the knob's E (refit), and what the knobs then move: the curves the bracket renders
    // through, the E, g and b they are anchored at and the brightness still to apply (none after a refit).
    const bool refit = balance_again && (s.fit_curves_active || s.fit_clut_active);
    const negicc::InputCurves* moved_curves = &scan.cand.input_curves;
    float from[3] = {base_e, base_g, base_b};
    float knob_brightness = o.brightness;
    negicc::ParsedFilmProfile plain_slot;   // with refit: the profile as the picture without the knobs renders through it
    if (balance_again) {
      const double t0 = omp_get_wtime();
      negicc::ParsedFilmProfile& slot = ensure_active_profile(s, scan, target_idx);
      if (refit) {
        plain_slot = slot;
        // The tone stage's check is made on the picture without the knobs, through its own fits (Scan::has_plain).
        if (scan.cand.has_plain && !scan.cand.has_plain_prof) {
          scan.cand.plain_prof = plain_slot;
          scan.cand.has_plain_prof = true;
        }
      }
      slot = scan.scene_searched_prof;   // the profile at t as the search rendered through it, nothing composed
      const negicc::ConversionParams& sp = scan.cand.auto_res.params;   // the search's own result
      negicc::KnobSolveResult at;
      if (!negicc::solve_grey_knobs(slot.data, sp.e, sp.g, sp.b, o.brightness, 0.0f, 0.0f, at)) {
        knob_failure(at, false);
        return false;
      }
      negicc::ParamSearchOptions so;
      so.renderer = search_renderer(o, s);
      if (o.dino_iters_given) so.max_steps = so.print_max_steps = o.dino_iters;
      so.film_base_rgb_d = scan.film_base_rgb();
      so.film_base_from_scan = so.film_base_rgb_d != nullptr;
      negicc::ParamSearchResult again;
      if (!search_scene_balance_at(bundle, s.engine, frame, scan_shutter_s, scan_iso, so, scan.cand.auto_res, at.e,
                                   again)) {
        negicc::log_error("The scene's balance could not be searched again at the exposure --brightness gives\n");
        return false;
      }
      if (again.synthesized_prof) {
        scan.cand.active_prof_idx = again.target_idx;
        slot = *again.synthesized_prof;
      }
      scan.cand.has_knob_searched = true;
      scan.cand.knob_searched[0] = at.e;
      scan.cand.knob_searched[1] = again.params.g;
      scan.cand.knob_searched[2] = again.params.b;
      scan.cand.knob_searched_residual = again.residual;
      negicc::log_info("Brightness on the scene at the print's exposure: E %.4f -> %.4f held, and the balance searched again "
               "there: g %.4f -> %.4f, b %.4f -> %.4f, residual %.4f (%.0f ms)\n", sp.e, at.e, sp.g,
               again.params.g, sp.b, again.params.b, again.residual, (omp_get_wtime() - t0) * 1000.0);
      negicc::ConversionParams fitted = again.params;   // the result the fits make (E held by both), or the search's
      if (refit && !refit_after_balance(o, s, scan, frame, scan_shutter_s, scan_iso, so, again, fitted)) return false;
      const negicc::ProfileData& prof = slot.data;   // the profile at t, with the fits made again composed into it
      if (refit && o.tint == 0.0f && o.warmth == 0.0f) {
        // Nothing moves the fits' result: the picture is theirs.
        scan.cand.knob_res = negicc::KnobSolveResult{};
        scan.cand.knob_res.e = fitted.e;
        scan.cand.knob_res.g = fitted.g;
        scan.cand.knob_res.b = fitted.b;
      } else if (!negicc::solve_grey_knobs(prof, fitted.e, fitted.g, fitted.b, 0.0f, o.tint, o.warmth, scan.cand.knob_res)) {
        knob_failure(scan.cand.knob_res, refit && scan.cand.knob_curves.active());
        return false;
      }
      scan.cand.knob_res.limited = scan.cand.knob_res.limited || at.limited;
      // The record's grey: the one the base renders as neutral L* 50, through the final E, g and b (with refit, the
      // base through its own fits, the final through the fits made again; set again after tint and warmth below).
      const float to[3] = {scan.cand.knob_res.e, scan.cand.knob_res.g, scan.cand.knob_res.b};
      negicc::knob_grey_lab(refit ? plain_slot.data : prof, prof, from, to, scan.cand.knob_res.grey_lab);
      if (refit) {
        // tint and warmth move the fits' result, on their curves (re-anchored below): the brightness is in it.
        moved_curves = &scan.cand.knob_curves;
        from[0] = fitted.e;
        from[1] = fitted.g;
        from[2] = fitted.b;
        knob_brightness = 0.0f;
        scan.cand.has_knob_curves = scan.cand.knob_curves.active();
      }
    } else if (!negicc::solve_grey_knobs(active_profile(s, scan, target_idx).data, base_e, base_g, base_b, o.brightness,
                                 o.tint, o.warmth, scan.cand.knob_res)) {
      // The bracket the curves apply to renders through its combined profile here.
      knob_failure(scan.cand.knob_res, target_idx == scan.cand.curves_base_idx && scan.cand.input_curves.active());
      return false;
    }
    scan.cand.has_knob_res = true;
    e = scan.cand.knob_res.e;
    g = scan.cand.knob_res.g;
    b = scan.cand.knob_res.b;
    // The knobs moved E, g and b off the anchor of the curves the bracket renders through (fitted, recorded or a
    // previous run's): re-anchor them there and compose the candidate's input tables again from its un-curved ones, so
    // the curves stay on the film densities they were fitted to.
    //
    // The knobs were solved on the profile at the base's anchor, and the re-anchored curves change it: the grey then
    // missed its target (on two white-LED frames up to 0.08 stop and 5 a* for a 0.5 stop brightness). So, until the
    // gains hold still (each within kKnobTol of the previous pass, at most kMaxKnobPasses): the knobs solved on the
    // re-anchored profile for the same grey (the one the base's profile renders as neutral L* 50), and the curves
    // re-anchored at that result. Each pass cuts the miss about fourfold.
    // After a refit with no tint or warmth nothing moved the fits' result, which their curves are anchored at.
    const bool curves_here = target_idx == scan.cand.curves_base_idx && moved_curves->active() &&
                             !(refit && o.tint == 0.0f && o.warmth == 0.0f);
    if (curves_here) {
      constexpr int kMaxKnobPasses = 8;
      constexpr float kKnobTol = 1e-4f;
      negicc::ParsedFilmProfile& prof = ensure_active_profile(s, scan, target_idx);
      negicc::ParsedFilmProfile grey_prof = prof;  // at the base's anchor: its neutral L* 50 is the grey
      negicc::ParamSearchOptions ro;
      ro.film_base_rgb_d = scan.film_base_rgb();
      ro.film_base_from_scan = ro.film_base_rgb_d != nullptr;
      set_fit_frame(o, s, scan, ro);
      const negicc::InputCurves curves0 = *moved_curves;   // knob_curves takes each pass's
      float scale[2] = {1.0f, 1.0f};
      auto reanchor_at = [&](const float to[3]) {
        if (!negicc::reanchor_input_curves(bundle, s.engine, target_idx, frame, scan_shutter_s, scan_iso, ro,
                                   curves0, from, to, negicc::CurveFitOptions().max_dev_stops,
                                   scan.cand.knob_curves, scale, &scan.cand.curves_base_prof.data)) {
          return false;
        }
        negicc::apply_input_curves(prof, scan.cand.curves_base_prof, scan.cand.knob_curves);
        return true;
      };
      const float to1[3] = {e, g, b};
      if (!reanchor_at(to1)) return false;
      float lab1[3];
      negicc::knob_grey_lab(grey_prof.data, prof.data, from, to1, lab1);
      negicc::KnobSolveResult k2 = scan.cand.knob_res;
      int passes = 0;
      for (bool moved = true; moved && passes < kMaxKnobPasses; ++passes) {
        const float prev[3] = {k2.e, k2.g, k2.b};
        if (!negicc::solve_grey_knobs(prof.data, from[0], from[1], from[2], knob_brightness, o.tint, o.warmth, k2,
                              &grey_prof.data)) {
          knob_failure(k2, true);
          return false;
        }
        const float to2[3] = {k2.e, k2.g, k2.b};
        if (!reanchor_at(to2)) return false;
        moved = false;
        for (int i = 0; i < 3; ++i) moved = moved || std::fabs(to2[i] - prev[i]) > kKnobTol * prev[i];
      }
      const float to2[3] = {k2.e, k2.g, k2.b};
      negicc::knob_grey_lab(grey_prof.data, prof.data, from, to2, k2.grey_lab);
      scan.cand.knob_res = k2;
      e = k2.e;
      g = k2.g;
      b = k2.b;
      scan.cand.has_knob_curves = true;
      negicc::log_info("Input tables re-anchored at the knobs' E %.4f g %.4f b %.4f (refG %.6g refB %.6g%s); the grey "
               "L* %.3f a* %.3f b* %.3f, %+.4f stop from the target after %d more solves (L* %.3f a* %.3f b* %.3f, "
               "%+.4f stop, before them)\n",
               e, g, b, scan.cand.knob_curves.ref[0], scan.cand.knob_curves.ref[1],
               scale[0] < 1.0f || scale[1] < 1.0f ? ", scaled to keep the shape" : "", k2.grey_lab[0],
               k2.grey_lab[1], k2.grey_lab[2], negicc::knob_grey_miss_stops(knob_brightness, k2.grey_lab[0]), passes, lab1[0],
               lab1[1], lab1[2], negicc::knob_grey_miss_stops(knob_brightness, lab1[0]));
      if (refit) {   // the record's grey, as above: the base's through its own fits
        const float base[3] = {base_e, base_g, base_b};
        negicc::knob_grey_lab(plain_slot.data, prof.data, base, to2, scan.cand.knob_res.grey_lab);
      }
    }
  }
  // A print keeps no highlight shoulder (solve: the paper rolls the highlights off), so no roll-off is measured.
  if (!s.print_id.empty()) return true;
  if (!scan.cand.has_knob_res && curve_fit_rolloff_stands(scan)) {
    // The curve fit measured the roll-off on this frame, at these E, g and b, on this combined profile, as below
    // (its last re-meter pass): the same numbers, not measured a third time. Not where a CLUT fit was composed
    // after it, which moves the highlights the roll-off is measured on.
    scan.cand.rolloff_x_hi = scan.cand.curve_fit.x_hi;
    scan.cand.rolloff_q995 = scan.cand.curve_fit.x_hi_q995;
  } else {
    scan.cand.rolloff_x_hi = negicc::measure_rolloff_x_hi(
        bundle, active_profile(s, scan, target_idx).data, frame, scan_shutter_s, scan_iso, e, g, b,
        negicc::ParamSearchOptions{}.crop_ratio, &scan.cand.rolloff_q995, scan.film_base_rgb(), search_renderer(o, s));
  }
  scan.cand.has_rolloff = true;
  return true;
}

// What the print's own curve fit did (ContinuousPrintResult::fit; nothing when it did not run).
static void log_print_fit(const negicc::ContinuousPrintResult& cr) {
  if (!cr.fit) return;
  const negicc::CurveFitResult& f = *cr.fit;
  const negicc::JointCurveFit& j = f.fit;
  if (f.fallback) {
    negicc::log_info("Print curves: none, the search's print (fallback: %s; %d steps, %s)\n", f.fallback, j.iterations,
             j.converged ? "converged" : "not converged");
    return;
  }
  negicc::log_info("Print curves: G a %.4f, B a %.4f; g %.4f -> %.4f, b %.4f -> %.4f, A re-metered to %.4f (grid median L* "
           "%.2f, the search's %.2f); %d steps, converged; evidence %.1f, shrink %.3f\n", j.curves.a[0], j.curves.a[1],
           f.params_before.g, f.params.g, f.params_before.b, f.params.b, cr.a, f.median_L, f.target_median_L,
           j.iterations, j.evidence, j.shrink);
}

// A density run with --print, on either light: the print's own search, so that its CLF prints the frame as the
// picture conversion would (DensityRecord::print_search). The scene's search before it gives the file's suggested
// balance; on white light the print fits its own curves as the picture's print does (print_fit_curves), and its CLF
// carries them.
static bool search_density_print(const Options& o, Setup& s, const Scan& scan, const negicc::RgbView& frame,
                                 double scan_shutter_s, double scan_iso, const negicc::ParamSearchOptions& opts) {
  negicc::ProfileBundle& bundle = s.bundle;
  const std::string& id = o.print.material;
  // A bundle without the film's grey balance curve has no print search: its CLF takes the scene search's bracket
  // and slopes (frame_print). Any other failure is the material's, and fails the run as on a picture output.
  if (!bundle.grey_balance.present) {
    negicc::log_warn("No print search for the CLF: the profile bundle has no grey_balance_curves; it takes the scene "
             "search's bracket\n");
    return true;
  }
  // The material's print profile and continuum, then its search (search_print_continuous), then its record.
  negicc::PrintProfile prints;
  std::string why;
  if (!negicc::print_profile(bundle, o.print, prints, why)) {
    negicc::log_error("--print %s: %s\n", negicc::control_escaped(id).c_str(), why.c_str());
    return false;
  }
  const negicc::ParsedFilmProfile& prof = prints.prof;
  const negicc::PrintContinuum& pc = prints.continuum;
  negicc::ContinuousPrint in = negicc::continuous_print(pc, prints.gains_held);
  in.fit_curves = s.print_fit_curves;
  in.curve_fit_options = curve_fit_options_for(scan);
  in.fit_clut = s.fit_clut_active;
  in.fit_clut_required = !fit_clut_skips_no_cell(o.fit_clut);
  negicc::ParamSearchResult res;
  negicc::ContinuousPrintResult cr;
  if (!negicc::search_print_continuous(bundle, {&prof, &in, &res, &cr}, s.engine, frame, scan_shutter_s, scan_iso, opts))
    return false;
  // The print's own curves, which its knobs and its CLF print with, and its CLUT fit, in its table (the knobs) and
  // in its CLF's.
  prints.continuum.scene = cr.curve;
  if (cr.fit) {
    s.print_fit_ran = true;
    s.print_fit = *cr.fit;
  }
  log_print_fit(cr);
  if (cr.clut_fit_cells) {
    if (!set_print_table(prints, cr.clut_fit_table) ||
        !keep_clut_fit(s, *cr.clut_fit_cells, cr.clut_fit_mu, cr.clut_fit_sigma, cr.clut_fit_ms))
      return false;
  }
  negicc::DensityRecord::PrintSearch ps;
  ps.a = cr.a;
  ps.e = res.params.e;
  ps.g = res.params.g;
  ps.b = res.params.b;
  ps.bracket = res.target_name;
  ps.converged = cr.converged;
  ps.steps = cr.steps;
  for (int c = 0; c < 3; ++c) ps.last_move[c] = cr.last_move[c];
  ps.above_knee = cr.above_knee;
  for (int c = 0; c < 3; ++c) ps.past_knee[c] = cr.past_knee[c], ps.past_cut[c] = cr.past_cut[c];
  ps.stopped_by = cr.stopped_by;
  ps.gains_held = cr.gains_held;
  ps.scene = pc.scene;
  ps.clut_fit = s.clut_fit;
  ps.a0 = cr.a0;
  ps.target_l = cr.target_mean_l;
  for (int c = 0; c < 3; ++c) {
    ps.above_white[c] = cr.above_white[c];
    ps.at_white[c] = cr.at_white[c];
  }
  if (o.knobs_given) {
    // The knobs on this print as on the picture (solve_knobs_and_rolloff): A, g and b moved on its profile, E held.
    negicc::PrintKnobResult pk;
    if (!negicc::solve_print_knobs(prints, cr.a, res.params.g, res.params.b, o.brightness, o.tint, o.warmth, pk)) {
      negicc::log_error("Failed to solve the knobs on the print %s\n", negicc::control_escaped(prints.id).c_str());
      return false;
    }
    ps.knobs = true;
    ps.knobs_limited = pk.limited;
    ps.knob_base_a = ps.a;
    ps.knob_base_g = ps.g;
    ps.knob_base_b = ps.b;
    ps.knob_given[0] = o.brightness;
    ps.knob_given[1] = o.tint;
    ps.knob_given[2] = o.warmth;
    for (int c = 0; c < 3; ++c) ps.knob_grey_lab[c] = pk.grey_lab[c];
    ps.a = pk.a;
    ps.g = pk.g;
    ps.b = pk.b;
    // The bracket is the one nearest the moved A, as the search names the one nearest its own (the CLF is computed
    // at A from the curve; the bracket only names it).
    ps.bracket = (!pc.a_mid.empty() && !bundle.targets.empty())
                     ? bundle.targets[negicc::nearest_bracket(pc.a_mid, ps.a)].name
                     : std::string();
    negicc::log_info("Knobs on %s's CLF: A %.4f -> %.4f, g %.4f -> %.4f, b %.4f -> %.4f; the grey L* %.3f a* %.3f "
             "b* %.3f%s\n",
             negicc::control_escaped(prints.id).c_str(), ps.knob_base_a, ps.a, ps.knob_base_g, ps.g, ps.knob_base_b, ps.b,
             pk.grey_lab[0], pk.grey_lab[1], pk.grey_lab[2], pk.limited ? " (limited)" : "");
  }
  s.density_print_search = ps;
  const std::string bracket_note =
      ps.bracket.empty() ? std::string("bracketless") : "nearest " + negicc::control_escaped(ps.bracket);
  negicc::log_info("Print for %s's CLF: A %.4f (%s), g %.4f, b %.4f%s\n", negicc::control_escaped(prints.id).c_str(), ps.a,
           bracket_note.c_str(), ps.g, ps.b, ps.knobs ? ", the search's moved by the knobs" : "");
  return true;
}

// The scene at the default print's exposure (Setup::scene_at_print; search_scene_at_print_search): the
// print's own search on the frame, its curve fit where the scene's curve fit would run (it moves A) and no CLUT fit, on
// the base a print takes (scene_print_floor), making no print; then the scene held at its A, with its own g and b.
static bool search_scene_at_default_print(Setup& s, Scan& scan, const negicc::RgbView& frame, double scan_shutter_s,
                                          double scan_iso, const negicc::ParamSearchOptions& opts) {
  const double t0 = omp_get_wtime();
  negicc::ContinuousPrint in = negicc::continuous_print(s.scene_print.continuum, s.scene_print.gains_held);
  in.fit_curves = s.fit_curves_active;
  in.curve_fit_options = curve_fit_options_for(scan);
  in.fit_clut = false;
  negicc::ParamSearchOptions popts = opts;
  popts.film_base_rgb_d = scan.has_scene_print_base ? scan.scene_print_base : nullptr;
  popts.film_base_from_scan = popts.film_base_rgb_d != nullptr;
  popts.shadow_alternative = false;
  popts.pin_target = -1;   // a given bracket is the scene's; the print's search is its own
  popts.pin_mask = 0;
  negicc::ParamSearchResult pres;
  negicc::ContinuousPrintResult cr;
  if (!negicc::search_scene_at_print_search(s.bundle, {&s.scene_print.prof, &in, &pres, &cr}, s.engine, frame,
                                    scan_shutter_s, scan_iso, popts, opts, scan.cand.auto_res))
    return false;
  const negicc::ParamSearchResult& r = scan.cand.auto_res;
  if (r.synthesized_prof) {
    scan.cand.active_prof_idx = r.target_idx;
    scan.cand.active_prof = *r.synthesized_prof;
  }
  if (!r.print_exposure) return true;   // the scene's own search ran (said)
  const negicc::PrintExposure& px = *r.print_exposure;
  const double print_ms = std::chrono::duration<double, std::milli>(pres.total_time).count();
  if (px.bracket_given) {
    negicc::log_info("Scene at the print's exposure: %s's search A %.4f (%.0f ms); on the given bracket %s, E %.4f held (A "
             "at its mid grey); the scene's search g %.4f, b %.4f, residual %.4f, roll-off %.4f (%.0f ms)\n",
             negicc::control_escaped(s.scene_print.id).c_str(), px.a, print_ms, negicc::control_escaped(r.target_name).c_str(), px.e,
             r.params.g, r.params.b, r.residual, r.params.shoulder, (omp_get_wtime() - t0) * 1000.0 - print_ms);
    return true;
  }
  negicc::log_info("Scene at the print's exposure: %s's search A %.4f (%.0f ms); t %.4f between the brackets (%s holds the "
           "profile there), E %.4f held; the scene's search g %.4f, b %.4f, residual %.4f, roll-off %.4f (%.0f ms)\n",
           negicc::control_escaped(s.scene_print.id).c_str(), px.a, print_ms, px.t, negicc::control_escaped(r.target_name).c_str(),
           px.e, r.params.g, r.params.b, r.residual, r.params.shoulder, (omp_get_wtime() - t0) * 1000.0 - print_ms);
  return true;
}

// The bundle search: on a print (--print with a picture output) the print's own search, the scene's otherwise.
static bool bundle_search(const Options& o, Setup& s, Scan& scan, const negicc::RgbView& frame, double scan_shutter_s,
                          double scan_iso, const negicc::ParamSearchOptions& opts) {
  negicc::ProfileBundle& bundle = s.bundle;
  if (s.print_id.empty()) {   // a density output's print searches after the curve fit (analyse_frame)
    if (s.scene_at_print) return search_scene_at_default_print(s, scan, frame, scan_shutter_s, scan_iso, opts);
    return negicc::search_conversion_params(bundle, s.engine, frame, scan_shutter_s, scan_iso, opts, scan.cand.auto_res);
  }
  s.print_in.fit_curves = s.print_fit_curves;
  s.print_in.curve_fit_options = curve_fit_options_for(scan);
  s.print_in.fit_clut = s.fit_clut_active;
  s.print_in.fit_clut_required = !fit_clut_skips_no_cell(o.fit_clut);
  const negicc::PrintMaterialSearch print_search{&s.print.prof, &s.print_in, &scan.cand.auto_res, &s.print_res};
  if (!negicc::search_print_continuous(bundle, print_search, s.engine, frame, scan_shutter_s, scan_iso, opts)) {
    return false;
  }
  // The print's own curves (inactive: none), which every later render of the print reads (its continuum's curves).
  s.print.continuum.scene = s.print_res.curve;
  if (s.print_res.fit) {
    s.print_fit_ran = true;
    s.print_fit = *s.print_res.fit;
  }
  // The CLUT fit, composed into the print's table (its profile and its ICC), which the knobs and the conversion
  // read.
  if (s.print_res.clut_fit_cells) {
    if (!set_print_table(s.print, s.print_res.clut_fit_table) ||
        !keep_clut_fit(s, *s.print_res.clut_fit_cells, s.print_res.clut_fit_mu, s.print_res.clut_fit_sigma,
                       s.print_res.clut_fit_ms))
      return false;
  }
  s.print_a = s.print_res.a;
  s.print_searched = true;
  {
    // The print's level is relative to the film base (E where the base reads n0): an estimated base moves it and puts
    // the frame's thin film past the knee or the cut. Said as the density output says it, with what it does here.
    // Also whatever the base's source: a rebate read on clipped film (a long scan) is a measured base in name only,
    // and film thinner than the base passes the knee at E. kPrintCutWarnShare: the share of the crop past the cut in
    // a channel from which the print says so, 1 %. It lies between the two cases: a print with a captured base, or on
    // a base held no darker than the thinnest film, stays below it (the gains act after the knee), while a print
    // crushed by an estimated base taken as it is has tens of percent of the crop past the knee.
    constexpr double kPrintCutWarnShare = 0.01;
    int c = 0;
    for (int k = 1; k < 3; ++k) {
      if (s.print_res.past_cut[k] > s.print_res.past_cut[c] ||
          (s.print_res.past_cut[k] == s.print_res.past_cut[c] &&
           s.print_res.past_knee[k] > s.print_res.past_knee[c])) {
        c = k;
      }
    }
    const char* name = c == 0 ? "red" : c == 1 ? "green" : "blue";
    const char* remedy = s.white_light ? white_base_remedy(o) : triled_base_remedy(o);
    const bool bundle_base = !scan.film_base.found || scan.film_base.source == "bundle";
    const bool estimate = bundle_base || scan.film_base.source == "statistics";
    char raised[160] = "";
    if (scan.print_floor_applied && scan.print_floor_k > 1.0f)
      std::snprintf(raised, sizeof raised, ", raised %.3fx to be no darker than the picture's thinnest film",
                    scan.print_floor_k);
    if (estimate) {
      // With no --roi the shares are of the search's crop, the RAW's inset crop or the whole scan (said above). Shares
      // that both print as 0.00 % are left out: nothing is past the knee.
      const std::string base = bundle_base ? "the profile bundle's own, not this roll's"
                                           : "estimated from the thinnest film on this frame, as no usable rebate was "
                                             "found" + rebate_reason(scan.film_base);
      char knee[16], cut[16], shares[256] = "";
      std::snprintf(knee, sizeof knee, "%.2f", 100.0 * s.print_res.past_knee[c]);
      std::snprintf(cut, sizeof cut, "%.2f", 100.0 * s.print_res.past_cut[c]);
      if (std::strcmp(knee, "0.00") != 0 || std::strcmp(cut, "0.00") != 0)
        std::snprintf(shares, sizeof shares, ": %s %% of the %s is past the knee and %s %% past the cut (no detail "
                      "kept) in %s at the print's settings", knee,
                      scan.has_roi           ? "crop"
                      : scan.frame_is_whole ? "search's crop (the whole scan)"
                                            : "search's crop (the RAW's inset crop)",
                      cut, name);
      negicc::log_warn("the print's level is relative to the film base, and this one is %s%s%s; %s\n", base.c_str(), raised,
               shares, remedy);
    } else {
      // The base was read (a rebate, or a capture on TriLED), so a crop does not help: the cause these two name is a
      // scan long enough to clip unexposed film. On white light the remedy is a shorter scan; on TriLED a capture
      // (triled_base_remedy).
      const char* read_remedy = s.white_light ? "scan with a shorter exposure, so that unexposed film does not clip"
                                              : triled_base_remedy(o);
      if (raised[0]) {   // a rebate read and raised: a rebate on clipped film reads darker than the film
        negicc::log_warn("the print's film base is the scan's %s%s: the film reads thinner than it in places, so it is not "
                 "the base (a long scan clips unexposed film); %s\n",
                 scan.film_base.source.c_str(), raised, read_remedy);
      } else if (scan.has_roi && s.print_res.past_cut[c] >= kPrintCutWarnShare) {
        negicc::log_warn("%.2f %% of the crop is past the cut (no detail kept) in %s at the print's settings, with the film "
                 "base from %s: a rebate read on a scan long enough to clip unexposed film is not the base; if this "
                 "one is not, %s\n",
                 100.0 * s.print_res.past_cut[c], name, scan.film_base.source.c_str(), read_remedy);
      }
    }
  }
  const std::string bracket_note = scan.cand.auto_res.target_name.empty()
                                       ? std::string("bracketless")
                                       : "nearest " + negicc::control_escaped(scan.cand.auto_res.target_name);
  negicc::log_info("Print search: A0 %.4f -> A %.4f (%s), g %.4f, b %.4f, %d steps%s; lightness target L* %.2f; "
           "%.2f %% of the crop above the knee at E = 1\n", s.print_res.a0, s.print_res.a,
           bracket_note.c_str(), scan.cand.auto_res.params.g,
           scan.cand.auto_res.params.b, s.print_res.steps, s.print_res.converged ? "" : ", not converged",
           s.print_res.target_mean_l, 100.0 * s.print_res.above_knee);
  log_print_fit(s.print_res);
  return true;
}

// The frame the print's floor reads (apply_print_floor), its name and the detection's confidence where the detection
// decided it (else -1).
static negicc::RgbView print_floor_view(const Options& o, const Scan& scan, const negicc::RgbView& frame,
                                        const negicc::RgbView& half, const negicc::FrameDetection* det, int sensor_w,
                                        int sensor_h, std::string& name, float& conf) {
  negicc::RgbView floor_frame = frame;
  conf = -1.0f;
  if (scan.has_roi) {
    const bool fell_back = o.roi_auto && scan.frame_det.conf < negicc::kLowFrameConfidence;
    name = fell_back ? "whole_scan" : "roi";
    if (fell_back) conf = scan.frame_det.conf;
  } else {
    name = scan.frame_is_whole ? "whole_scan" : "inset_crop";
    const double sx = sensor_w > 0 ? half.width / (double)sensor_w : 0.0,
                 sy = sensor_h > 0 ? half.height / (double)sensor_h : 0.0;
    const bool aligned = det && sx > 0.0 && sy > 0.0 && std::fabs(sx - sy) <= 0.02 * std::max(sx, sy);
    if (aligned) conf = det->conf;
    if (aligned && det->ok && det->conf >= negicc::kBaseMinFrameConf) {
      const int x0 = (int)(det->crop[0] * sx), y0 = (int)(det->crop[1] * sy);
      int b[4] = {x0, y0, std::max(1, (int)((det->crop[0] + det->crop[2]) * sx) - x0),
                  std::max(1, (int)((det->crop[1] + det->crop[3]) * sy) - y0)};
      negicc::clamp_rect(b, half.width, half.height);
      floor_frame = half.crop_and_orient(b[0], b[1], b[2], b[3], scan.rot_cw, scan.hflip, scan.vflip);
      name = "detected";
    }
  }
  return floor_frame;
}

// The scene at the print's exposure (Setup::scene_at_print): the base the print's search there takes, raised as a
// print's is (apply_print_floor, on the same frame) but kept apart, since the scene converts on its own base.
static void scene_print_floor(const Options& o, const Setup& s, Scan& scan, const negicc::RgbView& frame,
                              const negicc::RgbView& half, const negicc::FrameDetection* det, int sensor_w, int sensor_h,
                              double scan_shutter_s, double scan_iso) {
  scan.scene_print_base_k = 1.0f;
  scan.has_scene_print_base = scan.film_base.found;
  for (int c = 0; c < 3; ++c) scan.scene_print_base[c] = scan.film_base.found ? scan.film_base.rgb[c] : 0.0;
  if (scan.has_given_base) return;   // a capture is taken as it is
  std::string name;
  float conf = -1.0f;
  const negicc::RgbView floor_frame = print_floor_view(o, scan, frame, half, det, sensor_w, sensor_h, name, conf);
  double fb[3], raised_rgb[3];
  negicc::PrintFloorInfo floor_info;
  const float k = negicc::raise_base_to_print_floor(s.bundle, floor_frame, negicc::ParamSearchOptions{}.crop_ratio,
                                            scan.film_base.found ? scan.film_base.rgb : nullptr, scan_shutter_s,
                                            scan_iso, fb, raised_rgb, &floor_info);
  if (floor_info.bare_light_excluded) {
    negicc::log_warn("the %s holds light %.1fx brighter than the film base (%s; %.1f%% of the inner crop): excluding "
             "bare light from the print's film-base floor (kept %.4fx); keep bare light out of the crop (--roi)\n",
             scan.has_roi ? "crop" : "frame", (double)floor_info.raw_factor,
             scan.film_base.found ? scan.film_base.source.c_str() : "the profile bundle's own",
             (double)floor_info.bare_light_share * 100.0, (double)k);
  }
  if (k > 1.0f) {
    scan.scene_print_base_k = k;
    scan.has_scene_print_base = true;
    for (int c = 0; c < 3; ++c) scan.scene_print_base[c] = raised_rgb[c];
    negicc::log_info("Film base for the print's search the scene takes its exposure from: %s, raised %.4fx to be no darker "
             "than the picture's thinnest film (the scene keeps its own)\n",
             scan.film_base.found ? scan.film_base.source.c_str() : "bundle", k);
    // Film is no thinner than its base, so a base still raised by a stop or more (when half or more of the crop sits
    // at or above 2x base, so bare-light exclusion did not apply) means the base was read far too dark across the
    // whole frame. The print's A is then above that raised base while the scene keeps its own, darkening the scene by
    // log10(k) of film density.
    if (k >= negicc::kPrintFloorBareLight) {
      negicc::log_warn("the %s holds light %.1fx brighter than the film base (%s): bare light beside the film, or a base read "
               "too dark. The scene takes its exposure from a print's search on a base raised to that light and keeps "
               "its own base, so it comes out darker than that print, by %.2f of film density; keep bare light out of "
               "the crop (--roi), or give the exposure (-E)\n",
               scan.has_roi ? "crop" : "frame", (double)k,
               scan.film_base.found ? scan.film_base.source.c_str() : "the profile bundle's own",
               std::log10((double)k));
    }
  }
}

// A print on a base that is not a capture: the base held no darker than the picture's thinnest film
// (print_floor_factor), on the frame the search crops. The raised base replaces the found one for the whole
// conversion (the print's search, given values, the density file, its print searches and CLFs), so a replay
// derives the same; a capture (given, or a capture's values kept from an earlier run) is taken as it is, and so is
// any base without --print. Called once per conversion, with the frame, before the search.
//
// The floor reads the picture's frame: the search's frame when a --roi is given (or --roi auto's), else the frame
// detector's crop of the half-size image |half| when the detection ran and is at or above kBaseMinFrameConf (the
// level the film base takes the detector's patch at), else the search's frame: the RAW's inset crop, or the whole
// scan. Without a frame the scan's bare light
// (perforations, the holder's gaps, the strip's edges) lies in the floor's crop; print_floor_factor excludes pixels
// at or above kPrintFloorBareLight when a majority of the inner crop is film below that level, and the record's
// factor and frame show what was read. The print's search itself reads the search frame (without --roi, the RAW's
// inset crop or the whole scan). A caller that gains a print (the companion application) chooses the frame here, as
// this does.
// |det| the detection the base read (its boxes in the pixels of a sensor_w x sensor_h mosaic), mapped onto |half| by
// the two scales when they agree within 2 % (the base patch's own test, film_base.cc: a decode turned
// against the sensor does not map). A --roi auto that fell back to the whole image is the whole scan. frame_conf is
// written only where the detection decided the frame.
static void apply_print_floor(const Options& o, Setup& s, Scan& scan, const negicc::RgbView& frame,
                              const negicc::RgbView& half, const negicc::FrameDetection* det, int sensor_w, int sensor_h,
                              double scan_shutter_s, double scan_iso) {
  const bool print = !s.print_id.empty() || (s.density && !o.print.material.empty());
  // A print without --roi: its search reads the RAW's inset crop, or the whole scan (whatever the base, a capture
  // included). Said once.
  if (print && s.is_bundle && !scan.has_roi && !scan.print_floor_applied)
    negicc::log_warn("no --roi: the print's search reads %s; give --roi or --roi auto\n",
             scan.frame_is_whole ? "the whole scan" : "the RAW's inset crop");
  // white light too (crosstalk: identity)
  if (!s.is_bundle || !print || scan.has_given_base || scan.print_floor_applied)
    return;
  const negicc::RgbView floor_frame = print_floor_view(o, scan, frame, half, det, sensor_w, sensor_h,
                                                       scan.print_floor_frame, scan.print_floor_frame_conf);
  double fb[3], raised_rgb[3];
  const std::string src = scan.film_base.found ? scan.film_base.source : "bundle";
  negicc::PrintFloorInfo floor_info;
  const float k = negicc::raise_base_to_print_floor(s.bundle, floor_frame, negicc::ParamSearchOptions{}.crop_ratio,
                                            scan.film_base.found ? scan.film_base.rgb : nullptr, scan_shutter_s,
                                            scan_iso, fb, raised_rgb, &floor_info);
  if (floor_info.bare_light_excluded) {
    negicc::log_warn("the %s holds light %.1fx brighter than the film base (%s; %.1f%% of the inner crop): excluding "
             "bare light from the print's film-base floor (kept %.4fx); keep bare light out of the crop (--roi)\n",
             scan.has_roi ? "crop" : "frame", (double)floor_info.raw_factor, src.c_str(),
             (double)floor_info.bare_light_share * 100.0, (double)k);
  }
  scan.print_floor_applied = true;
  scan.print_floor_found_source = src;
  scan.print_floor_k = k;
  for (int c = 0; c < 3; ++c) scan.print_floor_found_rgb[c] = fb[c];
  if (k > 1.0f) {
    if (!scan.film_base.found) {
      scan.film_base = negicc::FilmBaseDetection{};
      scan.film_base.found = true;
      scan.film_base.source = "bundle";
    }
    for (int c = 0; c < 3; ++c) scan.film_base.rgb[c] = raised_rgb[c];
    negicc::log_info("Film base for the print: %s, raised %.4fx to be no darker than the picture's thinnest film "
             "(R=%.1f G=%.1f B=%.1f)\n", src.c_str(), k, scan.film_base.rgb[0], scan.film_base.rgb[1],
             scan.film_base.rgb[2]);
  }
}

// The film base read from a half-size image (detect_base); gives the image as a view.
static negicc::RgbView read_base(const Options& o, Setup& s, Scan& scan, DecodeShared& d, const LibRaw& raw) {
  negicc::FrameDetection& base_det = d.base_det;
  bool& has_base_det = d.has_base_det;
  int& det_sensor_w = d.det_sensor_w;
  int& det_sensor_h = d.det_sensor_h;
  const int half_w = raw.imgdata.sizes.iwidth, half_h = raw.imgdata.sizes.iheight;
  // A RAW decoded through LibRaw with a flat field: the half-size image is the mosaic as recorded (the flat divides
  // it after this analysis, flat_after_half_size), read through the flat as on the CFA path.
  std::shared_ptr<const negicc::FlatTables> half_flat;
  if (s.flat_field && !s.white_light && o.input_mode == negicc::InputMode::kRaw && negicc::flat_after_half_size(raw) &&
      !d.half_adapted)   // the scan's own light divided it already (adapt_half_size)
    half_flat = s.flat_field->tables(half_w, half_h, true);
  negicc::RgbView half_view = negicc::RgbView::from_interleaved_rgb(
      &raw.imgdata.image[0][0], half_w, half_h, 4, (ptrdiff_t)half_w * 4,
      half_flat ? half_flat->host() : negicc::FlatSampleArgs{}, half_flat);
  // The detector's boxes are in the full image's pixels: give its size, not the decode's (the half-size decode's
  // own size put the base patch off the image, so neg_process fell back to the statistics).
  // A single RAW's, linear DNG's, or white-light RGB file's detection (--roi auto's, or base_det with a given frame or
  // axis) ran on its full image (a RAW's mosaic, a linear DNG's or white-light RGB file's RGB), and runs for a given
  // --roi too so the replay reads the same base. TriLED RGB files and three captures stay on the statistics, with no
  // detection recorded for the base.
  const bool det_eligible = o.files.size() == 1 &&
                            (o.input_mode == negicc::InputMode::kRaw || o.input_mode == negicc::InputMode::kLinearDng ||
                             (o.input_mode == negicc::InputMode::kRgbFile && s.white_light));
  // The half-size image is black-subtracted (LibRaw's raw2image_ex, or the reader's for an RGB file or three
  // captures), and its clip is imgdata.color.maximum; a flat field, where given, divided the mosaic before it.
  const negicc::FrameDetection* det =
      !det_eligible ? nullptr : has_base_det ? &base_det : o.roi_auto ? &scan.frame_det : nullptr;
  // On a white-light RGB file (which may already be cropped with no film border), require physical non-picture strip
  // bounds and a complete frame (rgb_rebate_detection_trusted) before sampling a rebate patch.
  negicc::FrameDetection rgb_det;
  if (o.input_mode == negicc::InputMode::kRgbFile && det && det->has_base && !negicc::rgb_rebate_detection_trusted(*det)) {
    rgb_det = *det;
    rgb_det.has_base = false;
    if (!rgb_det.reason.empty()) rgb_det.reason += ',';
    rgb_det.reason += det->has_hard_bound ? "rgb_rebate_untrusted" : "no_hard_bound";
    det = &rgb_det;
  }
  detect_base(o, s, scan, half_view, det,
              det_eligible ? det_sensor_w : 0, det_eligible ? det_sensor_h : 0, (float)raw.imgdata.color.maximum);
  return half_view;
}

// The white-light decode's balance of the camera channels on the film base: the base read from its first half-size
// decode is put on the bundle's (film_base_balance_gains). The analysis then reads the base again, balanced.
void balance(const Options& o, Setup& s, Scan& scan, DecodeShared& d, const LibRaw& raw, float k[3]) {
  read_base(o, s, scan, d, raw);
  // A given base (a capture, or a previous run's) sets the gains as it reads before them; the scan's own as read here.
  if (scan.has_given_base)
    negicc::film_base_balance_gains(raw, scan.given_base_before_balance, s.bundle.profile_film_base_rgb, k);
  else if (scan.film_base.found)
    negicc::film_base_balance_gains(raw, scan.film_base.rgb, s.bundle.profile_film_base_rgb, k);
  std::copy(k, k + 3, scan.balance_gains);
  negicc::log_info("Film-base balance before the camera matrix: camera channel gains %.6f %.6f %.6f\n", k[0], k[1], k[2]);
}

// A scene picture's CLUT fit, said in the log. One that found no usable cell leaves the picture as it is: a warning
// under --fit_clut auto, an error (false) under on.
static bool scene_clut_fit_done(const Options& o, const negicc::ClutFitResult& m) {
  if (m.no_cell) {
    if (!fit_clut_skips_no_cell(o.fit_clut)) {
      negicc::log_error("The CLUT fit has no usable cell (--fit_clut off converts without it)\n");
      return false;
    }
    negicc::log_warn("the CLUT fit has no usable cell; the picture is written without it\n");
    return true;
  }
  if (!m.cells || !m.clut_fit) return true;
  negicc::log_info("CLUT fit: %d cells, s %.4f (used %.4f), picture mean a* %.3f b* %.3f, neutral q sum %.2f%s; composed "
           "for the roll-off %.4f; %.0f ms\n",
           m.clut_fit->cells(), m.cells->s, m.clut_fit->s_used, m.clut_fit->rbar[0], m.clut_fit->rbar[1],
           m.clut_fit->q_sum, m.cells->q.empty() ? " (no curve fit: none)" : "", m.x_hi, m.ms);
  return true;
}

// A scene picture's CLUT fit with no curve fit (TriLED, --fit_curves off): on the search's result at the roll-off
// measured there before the CLUT fit (the sRGB encoding's; 1 otherwise), composed into the bracket's table for it
// before the tone stage's plan. The export's roll-off is measured after it (solve_knobs_and_rolloff).
static bool scene_clut_fit_unfitted(const Options& o, Setup& s, Scan& scan, const negicc::RgbView& frame,
                                    double scan_shutter_s, double scan_iso, const negicc::ParamSearchOptions& opts) {
  const negicc::ParamSearchResult& res = scan.cand.auto_res;
  const int encoding = (decides_as_srgb(o.colorspace) || s.density) ? negicc::ENCODE_SRGB : negicc::ENCODE_SRGB_LINEAR;
  // Only the sRGB encoding applies a roll-off (as the curve fit and plan_auto_tone_stage render it): the CLUT fit of
  // a picture written without one is read and composed without one.
  float q995 = 0.0f;
  const float x_hi = encoding == negicc::ENCODE_SRGB
                         ? negicc::measure_rolloff_x_hi(s.bundle, active_profile(s, scan, res.target_idx).data, frame,
                                                scan_shutter_s, scan_iso, res.params.e, res.params.g, res.params.b,
                                                negicc::ParamSearchOptions{}.crop_ratio, &q995, scan.film_base_rgb(),
                                                search_renderer(o, s))
                         : 1.0f;
  if (!run_scene_clut_fit(s.bundle, s.engine, frame, scan_shutter_s, scan_iso, opts, res, encoding, x_hi,
                          scan.cand.clut_fit, keeps_outside_srgb(o, s))) {
    negicc::log_error("The CLUT fit failed\n");
    return false;
  }
  scan.cand.clut_fit.q995 = q995;
  if (!scene_clut_fit_done(o, scan.cand.clut_fit)) return false;
  if (scan.cand.clut_fit.fitted_prof) {
    scan.cand.active_prof_idx = res.target_idx;
    scan.cand.active_prof = *scan.cand.clut_fit.fitted_prof;
  }
  return true;
}

// What follows a finished bundle search, on either decode path: on white light the curve fit (with the tone stage's
// plan on its result), elsewhere the tone stage's plan on the search's own result; the CLUT fit before the plan.
static bool stages_after_search(const Options& o, Setup& s, Scan& scan, const negicc::RgbView& frame,
                                double scan_shutter_s, double scan_iso, const negicc::ParamSearchOptions& opts) {
  const negicc::ProfileBundle& bundle = s.bundle;
  const negicc::ToneHead* tone_head = s.tone_active && s.tone_head.loaded() ? &s.tone_head : nullptr;
  if (s.fit_curves_active) {
    // The curves on the bracket the search chose, then E re-metered on its combined profile to Auto's median
    // L* (the station's Fit curves toggle); the conversion takes those (Scan::params). Auto: the same on every
    // white-light bundle search.
    const negicc::CurveFitOptions fit_opts = curve_fit_options_for(scan);  // the defaults on calibrated RAWs
    // The fit and the re-meter render the grid as the export will: -P's encoding (srgb or srgb-g10, prepare).
    const int export_encoding = (decides_as_srgb(o.colorspace) || s.density) ? negicc::ENCODE_SRGB : negicc::ENCODE_SRGB_LINEAR;
    scan.cand.curves_base_idx = scan.cand.auto_res.target_idx;
    scan.cand.curves_base_prof = active_profile(s, scan, scan.cand.curves_base_idx);
    negicc::ParamSearchOptions fit_search_opts = opts;
    set_fit_frame(o, s, scan, fit_search_opts);
    const bool clut_fit = s.fit_clut_active && s.scene_picture;
    if (!negicc::run_curve_fit(bundle, s.engine, frame, scan_shutter_s, scan_iso, fit_search_opts, scan.cand.auto_res,
                       fit_opts, export_encoding, tone_head, scan.cand.curve_fit,
                       clut_fit ? &scan.cand.clut_fit : nullptr, keeps_outside_srgb(o, s))) {
      negicc::log_error("Fitting the input curves failed\n");
      return false;
    }
    if (clut_fit && !scene_clut_fit_done(o, scan.cand.clut_fit)) return false;
    if (scan.cand.curve_fit.fitted_prof) {
      scan.cand.active_prof_idx = scan.cand.auto_res.target_idx;
      scan.cand.active_prof = *scan.cand.curve_fit.fitted_prof;
    }
    scan.cand.tone_stage = std::move(scan.cand.curve_fit.tone);
    solve_tone_plan(scan, fit_search_opts.verbose);
    if (!scan.cand.curve_fit.neutral_anchors) {
      negicc::log_info("Curves: %s; no scene-neutral anchors, the fit keeps Auto's colour\n",
               s.neutral_head.empty() ? "no neutral head" : "no neutral evidence from the head");
    }
    scan.cand.input_curves = scan.cand.curve_fit.fit.curves;
    scan.cand.input_curves_source = o.fit_curves == Options::kFitCurvesOn ? "fit" : "auto";
    scan.cand.has_curve_params = true;
    scan.cand.curve_params = scan.cand.curve_fit.params;
  } else if (s.fit_clut_active && s.scene_picture &&
             !scene_clut_fit_unfitted(o, s, scan, frame, scan_shutter_s, scan_iso, opts)) {
    return false;
  }
  if (!s.fit_curves_active && tone_head) {
    // No curve fit (TriLED, whose curves are the measured ones, or --fit_curves off): the search's result stands
    // and the tone stage is planned on its render (-P srgb, prepare).
    if (!negicc::plan_auto_tone_stage(bundle, s.engine, frame, scan_shutter_s, scan_iso, opts, scan.cand.auto_res,
                                      negicc::ENCODE_SRGB, *tone_head, scan.cand.tone_stage,
                                      &active_profile(s, scan, scan.cand.auto_res.target_idx).data)) {
      negicc::log_error("Planning the tone stage failed\n");
      return false;
    }
    solve_tone_plan(scan, opts.verbose);
  }
  return true;
}

// With a shadow alternative (ParamSearchResult::shadow), the alternative's own stages after the search (the curve
// fit on white light, the tone plan) and its roll-off, from the same state as the result's, kept in
// scan.shadow_candidate for solve; the state is then the result's again, whose roll-off the caller measures.
static bool stages_and_shadow(const Options& o, Setup& s, Scan& scan, const negicc::RgbView& frame,
                              double scan_shutter_s, double scan_iso, const negicc::ParamSearchOptions& opts) {
  scan.shadow_search = scan.cand.auto_res.shadow;
  scan.shadow_candidate.reset();
  scan.shadow_choice = ShadowChoice{};
  const std::shared_ptr<negicc::ParamSearchResult> alt = scan.shadow_search.result;
  scan.cand.auto_res.shadow = negicc::ShadowAlternative{};
  if (!alt) return stages_after_search(o, s, scan, frame, scan_shutter_s, scan_iso, opts);
  const double t0 = omp_get_wtime();
  ShadowCandidate a, b;
  if (!stages_after_search(o, s, scan, frame, scan_shutter_s, scan_iso, opts)) return false;
  capture_candidate(scan, a);
  scan.cand = CandidateState{};
  scan.cand.auto_res = *alt;
  if (alt->synthesized_prof) {
    scan.cand.active_prof_idx = alt->target_idx;
    scan.cand.active_prof = *alt->synthesized_prof;
  }
  negicc::log_info("The shadow alternative (%s): its stages after the search, the knobs and the roll-off:\n",
           negicc::control_escaped(alt->target_name).c_str());
  const bool ok = stages_after_search(o, s, scan, frame, scan_shutter_s, scan_iso, opts) &&
                  solve_knobs_and_rolloff(o, s, scan, frame, scan_shutter_s, scan_iso);
  if (ok) {
    capture_candidate(scan, b);
  } else {
    negicc::log_warn("the shadow alternative's stages after the search failed; the search's result stands\n");
  }
  restore_candidate(scan, a);
  scan.cand.has_rolloff = false;  // the result's, measured by the caller
  if (ok) scan.shadow_candidate = std::make_shared<ShadowCandidate>(std::move(b));
  else scan.shadow_choice.not_checked = "its stages after the search failed";
  scan.shadow_choice.stages_ms = (omp_get_wtime() - t0) * 1000.0;
  return true;
}

// What follows the frame on either decode path, for a bundle conversion: the print's floor on the film base (half:
// the half-size image it reads, det: the detection there, in a sensor_w x sensor_h mosaic), the previous run's Auto
// result or the search (with --probe_intent's exit), the stages after the search, then the knobs and the roll-off.
// False when a step fails, which has logged why.
bool analyse_frame(const Options& o, Setup& s, Scan& scan, const DecodeShared& d, const negicc::RgbView& frame,
                          const negicc::RgbView& half, const negicc::FrameDetection* det, int sensor_w, int sensor_h,
                          double scan_shutter_s, double scan_iso) {
  apply_print_floor(o, s, scan, frame, half, det, sensor_w, sensor_h, scan_shutter_s, scan_iso);
  if (s.scene_at_print && !(s.has_cached_sidecar && s.cached_sidecar.is_auto))
    scene_print_floor(o, s, scan, frame, half, det, sensor_w, sensor_h, scan_shutter_s, scan_iso);
  if (s.bundle_search && s.has_cached_sidecar && s.cached_sidecar.is_auto) {
    restore_cached_auto(s, scan);
  } else if (s.bundle_search) {
    // Auto's time (the sidecar's auto.time_ms): the search and the curve fit, as on the CFA path.
    const double t_auto_0 = omp_get_wtime();
    negicc::ParamSearchOptions opts;
    opts.renderer = search_renderer(o, s);
    if (o.dino_iters_given) opts.max_steps = opts.print_max_steps = o.dino_iters;
    opts.film_base_rgb_d = scan.film_base_rgb();
    opts.film_base_from_scan = opts.film_base_rgb_d != nullptr;
    set_search_pins(o, s, opts);
    opts.shadow_alternative = d.shadow_possible;
    opts.probe_path = o.probe_intent;
    opts.probe_params = o.probe_params;
    opts.probe_stops = o.probe_stops;
    if (!bundle_search(o, s, scan, frame, scan_shutter_s, scan_iso, opts)) {
      negicc::log_error("The conversion parameter search failed\n");
      return false;
    }
    if (scan.cand.auto_res.probed) {  // --probe_intent: the probe file is written and closed; nothing is converted
      const int r = finish_search_passes(o, s);
      std::fflush(stdout);
      std::fflush(stderr);
      std::_Exit(r);  // without static teardown: the inference engine's threads are still alive here
    }
    scan.has_auto_res = true;
    if (brightness_searches_balance(o, s) && scan.cand.auto_res.print_exposure) {
      scan.scene_searched_prof = active_profile(s, scan, scan.cand.auto_res.target_idx);
      scan.has_scene_searched_prof = true;
    }
    if (!stages_and_shadow(o, s, scan, frame, scan_shutter_s, scan_iso, opts)) return false;
    // A density output's print: its own search, and its own curve fit on white light.
    if (s.density && !o.print.material.empty() &&
        !search_density_print(o, s, scan, frame, scan_shutter_s, scan_iso, opts)) {
      return false;
    }
    scan.t_auto_ms = (omp_get_wtime() - t_auto_0) * 1000.0;
  }
  // The bracket analysis (timings_ms.analysis, not raw_decode): the knobs and the roll-off.
  const double t_analysis_0 = omp_get_wtime();
  if (!solve_knobs_and_rolloff(o, s, scan, frame, scan_shutter_s, scan_iso)) return false;
  scan.t_analysis_ms += (omp_get_wtime() - t_analysis_0) * 1000.0;
  return true;
}

// Classifies an uncalibrated white-light C-41 RGB file (untagged 16-bit linear TIFF decoded as "tiff:linear", or an
// RGB file with a pre-neutralized / missing physical orange mask) so curve-fit safety guards are enabled, the span
// pre-conditioning runs where no rebate gave the base (analyse), and the user is warned. Camera RAWs, linear DNGs,
// TriLED inputs, and ICC-tagged or 8-bit scans whose base reads as an orange mask stay off. The mask is judged on the
// base read from the scan: a tagged orange-mask picture cropped to a frame with no thin film reads a base that is not
// orange, and is classified.
static void classify_uncalibrated_rgb(const Options& o, const Setup& s, Scan& scan) {
  scan.uncalibrated_rgb = negicc::UncalibratedRgbInfo{};
  if (o.input_mode != negicc::InputMode::kRgbFile || !s.is_bundle || !s.white_light || scan.has_given_base ||
      !s.bundle.has_film_base_colour()) {
    return;
  }
  const negicc::UncalibratedRgbInfo u =
      negicc::classify_uncalibrated_rgb(scan.input_source, scan.film_base, s.bundle.profile_film_base_rgb);
  if (!u.active) return;
  scan.uncalibrated_rgb = u;
  std::string reasons;
  if (u.untagged_linear) reasons += "no embedded ICC profile (assumed linear Rec.2020)";
  if (u.pre_neutralized) {
    if (!reasons.empty()) reasons += "; ";
    reasons += "pre-neutralized or missing orange mask";
  }
  if (u.no_rebate) {
    if (!reasons.empty()) reasons += "; ";
    reasons += "no bare film rebate detected (statistical base)";
  }
  negicc::log_warn("uncalibrated white-light RGB file (%s): detected base R/G=%.2f B/G=%.2f R/B=%.2f vs bundle "
           "R/G=%.2f B/G=%.2f R/B=%.2f; enabling curve-fit safety guards (for full colour accuracy, scan as a "
           "camera RAW or an ICC-tagged linear TIFF with visible film rebate)\n",
           reasons.c_str(), u.base_rg, u.base_bg, u.base_rb, u.bundle_rg, u.bundle_bg, u.bundle_rb);
}

// The scan's own light (tri,...) on the LibRaw, TIFF and three-capture paths: the half-size image the analysis reads
// (the loader's own, read by nothing after the analysis) as the profile's light would have recorded it. A flat field
// that read_base would divide through its view (flat_after_half_size) is divided into the image first: the flat is the
// scan light's.
static void adapt_half_size(const Options& o, const Setup& s, DecodeShared& d, const LibRaw& raw) {
  if (!adapts_light(s) || !raw.imgdata.image) return;
  const int w = raw.imgdata.sizes.iwidth, h = raw.imgdata.sizes.iheight;
  uint16_t* image = const_cast<uint16_t*>(&raw.imgdata.image[0][0]);
  if (s.flat_field && o.input_mode == negicc::InputMode::kRaw && negicc::flat_after_half_size(raw)) {
    const std::shared_ptr<const negicc::FlatTables> flat = s.flat_field->tables(w, h, true);
    const negicc::RgbView view =
        negicc::RgbView::from_interleaved_rgb(image, w, h, 4, (ptrdiff_t)w * 4, flat->host(), flat);
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        uint16_t px[3];
        view.sample(x, y, px);
        std::copy(px, px + 3, image + ((size_t)y * w + x) * 4);
      }
    }
  }
  d.half_white = (double)raw.imgdata.color.maximum;
  adapt_scan_light(s, image, (size_t)w * h, 4, d.half_white);
  d.half_adapted = true;
}

// The analysis of the half-size image on the LibRaw, TIFF, JPEG and three-capture paths: for every bundle conversion,
// since every one reads the film base from it (the CFA path does that inline).
bool analyse(const Options& o, Setup& s, Scan& scan, DecodeShared& d, const LibRaw& raw) {
  adapt_half_size(o, s, d, raw);
  negicc::FrameDetection& base_det = d.base_det;
  bool& has_base_det = d.has_base_det;
  int& det_sensor_w = d.det_sensor_w;
  int& det_sensor_h = d.det_sensor_h;
  double scan_shutter_s = negicc::kDefaultScanShutterS, scan_iso = negicc::kDefaultScanIso;
  scan.scan_exposure(raw, scan_shutter_s, scan_iso);
  // An RGB file or three captures with --roi auto: the detection ran on the whole image before this analysis,
  // which sees the whole image too, so the frame is placed from it here (the RAW path's find_frame does so before
  // the half-size decode). raw's rawdata sizes are the full image's (load_rgb_input).
  if (o.roi_auto && !scan.has_roi &&
      (o.input_mode == negicc::InputMode::kRgbFile || o.input_mode == negicc::InputMode::kThreeShot)) {
    take_detected_frame(scan, raw.imgdata.rawdata.sizes.width, raw.imgdata.rawdata.sizes.height);
  }
  // The frame the output writes, halved, as the CFA path searches it: --roi (or --roi auto's); else, unless
  // --no_crop, one RAW's inset crop (inset_crop) or three captures' (load_rgb_input gives it in raw's rawdata
  // sizes); else the whole image.
  const int half_w = raw.imgdata.sizes.iwidth, half_h = raw.imgdata.sizes.iheight;
  int* bbox = scan.auto_frame_half;
  bbox[0] = 0;
  bbox[1] = 0;
  bbox[2] = half_w;
  bbox[3] = half_h;
  const auto& inset = raw.imgdata.rawdata.sizes.raw_inset_crops[0];
  int full_frame[4] = {inset.cleft, inset.ctop, inset.cwidth, inset.cheight};
  bool cropped = o.input_mode == negicc::InputMode::kThreeShot && full_frame[2] > 0 && full_frame[3] > 0;
  if (scan.has_roi)
    std::copy(scan.roi, scan.roi + 4, full_frame);
  else if (!o.roi_auto && !o.no_crop && (o.input_mode == negicc::InputMode::kRaw || o.input_mode == negicc::InputMode::kLinearDng))
    cropped = negicc::inset_crop(raw, full_frame);
  if (scan.has_roi || cropped) {
    // A frame past the image's right or bottom edge is cut there and keeps its x and y, as the output's crop is
    // (load_raw, load_rgb_input, and the CFA path's cfa_rw, cfa_rh), so the search reads the frame the output
    // writes. raw's rawdata sizes are the full image's (the RAW's as unpacked; load_rgb_input's).
    full_frame[2] = std::min(full_frame[2], (int)raw.imgdata.rawdata.sizes.width - full_frame[0]);
    full_frame[3] = std::min(full_frame[3], (int)raw.imgdata.rawdata.sizes.height - full_frame[1]);
    bbox[0] = full_frame[0] / 2;
    bbox[1] = full_frame[1] / 2;
    bbox[2] = std::max(1, (full_frame[0] + full_frame[2]) / 2 - bbox[0]);
    bbox[3] = std::max(1, (full_frame[1] + full_frame[3]) / 2 - bbox[1]);
    negicc::clamp_rect(bbox, half_w, half_h);
  }
  scan.frame_is_whole = bbox[0] == 0 && bbox[1] == 0 && bbox[2] == half_w && bbox[3] == half_h;
  // Step 3 & Step 4: zero-copy RgbView over the half-size image, cropped and oriented in place.
  if (o.input_mode == negicc::InputMode::kRgbFile && det_sensor_w == 0) {
    det_sensor_w = raw.imgdata.rawdata.sizes.width;
    det_sensor_h = raw.imgdata.rawdata.sizes.height;
  }
  negicc::RgbView half_view = read_base(o, s, scan, d, raw);
  warn_base_from_clipped_light(o, scan);
  classify_uncalibrated_rgb(o, s, scan);
  negicc::RgbView frame =
      half_view.crop_and_orient(bbox[0], bbox[1], bbox[2], bbox[3], scan.rot_cw, scan.hflip, scan.vflip);
  // The span pre-conditioning of an uncalibrated white-light RGB file whose base no rebate gave (film_base.h): read on
  // the frame before the search, applied here to the half-size image the analysis reads and in decode to the full-size
  // one, so for every output of the file (a density file included). Its reference is the grey balance curve as this
  // run holds it: on a bundle without measured curves that is the fallback for a scene, and for a print the curve
  // synthesised for it (measured on Portra160-A7R4-D65 without its curves: 0.810, 1, 1.120 and 0.847, 1, 1.227).
  scan.span_precond = negicc::RgbSpanPrecondition{};
  if (o.input_mode == negicc::InputMode::kRgbFile && scan.uncalibrated_rgb.active && scan.uncalibrated_rgb.no_rebate &&
      raw.imgdata.image) {
    double ref_ratio[3] = {0.81, 1.0, 1.12};
    negicc::bundle_neutral_density_ratios(s.bundle, ref_ratio);
    scan.span_precond = negicc::estimate_rgb_span_precondition(frame, scan.film_base.rgb, ref_ratio);
    if (scan.span_precond.applied) {
      uint16_t* half_img = const_cast<uint16_t*>(&raw.imgdata.image[0][0]);
      negicc::apply_rgb_span_precondition(scan.span_precond, half_img, (size_t)half_w * (size_t)half_h, 4);
      negicc::log_info("Uncalibrated RGB span pre-conditioning: span=(%.2f, %.2f, %.2f) stops, ref=(%.3f, %.3f, %.3f), "
               "damp=%.2f, alpha=(%.3f, %.3f, %.3f)\n",
               scan.span_precond.span[0], scan.span_precond.span[1], scan.span_precond.span[2],
               scan.span_precond.ref_ratio[0], scan.span_precond.ref_ratio[1], scan.span_precond.ref_ratio[2],
               scan.span_precond.eff_damp, scan.span_precond.alpha[0], scan.span_precond.alpha[1],
               scan.span_precond.alpha[2]);
    } else {
      // A span at or below 0.45 stops, a P95 density above 12 stops (samples at or near zero), or nothing to correct.
      negicc::log_info("Uncalibrated RGB span pre-conditioning: nothing applied (span=(%.2f, %.2f, %.2f) stops, P95 density="
               "(%.2f, %.2f, %.2f) stops)\n",
               scan.span_precond.span[0], scan.span_precond.span[1], scan.span_precond.span[2],
               scan.span_precond.d95[0], scan.span_precond.d95[1], scan.span_precond.d95[2]);
    }
  }
  // A single RAW's, linear DNG's, or white-light RGB file's base detection serves the floor as on the CFA path; on an
  // RGB file require physical film bounds (rgb_rebate_detection_trusted) so a cropped image does not crop the floor to
  // a false positive.
  const negicc::FrameDetection* floor_det =
      has_base_det && (o.input_mode != negicc::InputMode::kRgbFile ||
                       (s.white_light && negicc::rgb_rebate_detection_trusted(base_det)))
          ? &base_det
          : nullptr;
  return analyse_frame(o, s, scan, d, frame, half_view, floor_det, det_sensor_w, det_sensor_h, scan_shutter_s,
                       scan_iso);
}

