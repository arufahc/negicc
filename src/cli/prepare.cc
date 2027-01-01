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


// neg_process pipeline preparation: profile, light adaptation, density/print setup, crosstalk, search planning,
// replay setup, neural networks, renderer, and backend selection (prepare, finish_search_passes, make_backend).

#include <lcms2.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "common.h"
#include "convert/render_gpu.h"
#include "print/film_stock.h"
#include "print/grey_balance.h"
#include "print/light_adapt.h"
#include "print/print_material.h"
#include "profiles/embedded_data.h"
#include "cli/cli_internal.h"

// Whether the steps that can run on a CUDA device may: the search's passes and the full-size steps, by one rule. Not
// with --dino_backend cpu, which keeps everything on the CPU, and not under --check_renderer, which runs the search's
// passes on the CPU to compare them with the device's: its picture is the CPU's throughout.
static bool device_allowed(const Options& o) { return !o.check_renderer && o.dino_backend != "cpu"; }

std::unique_ptr<negicc::Backend> make_backend(const Options& o) {
  return negicc::make_full_backend(device_allowed(o));
}


// A custom -P profile is written through: the conversion writes three samples a pixel through a transform from PCS
// XYZ into it (CpuBackend::convert), which LittleCMS cannot build for a Gray or CMYK profile, or for one without a
// transform from the PCS. False, with the error logged, for one it cannot.
static bool output_profile_ok(const std::string& arg) {
  cmsHPROFILE prof = cmsOpenProfileFromFile(negicc::resolve_profile_path(arg).c_str(), "r");
  if (!prof) {
    negicc::log_error("Cannot read output ICC profile: %s\n", negicc::control_escaped(arg).c_str());
    return false;
  }
  cmsHPROFILE xyz = cmsCreateXYZProfile();
  cmsHTRANSFORM probe = nullptr;
  if (cmsGetColorSpace(prof) == cmsSigRgbData) {
    probe = cmsCreateTransform(xyz, TYPE_XYZ_FLT, prof, TYPE_RGB_16, INTENT_PERCEPTUAL, 0);
  }
  if (probe) cmsDeleteTransform(probe);
  cmsCloseProfile(xyz);
  cmsCloseProfile(prof);
  if (!probe) {
    negicc::log_error("Output ICC profile %s is not an RGB profile that can be converted to from PCS XYZ\n",
              negicc::control_escaped(arg).c_str());
  }
  return probe != nullptr;
}

// Whether the search's passes run on the GPU: a USE_CUDA=1 build with a device that runs its kernels, unless
// --dino_backend cpu or --check_renderer (the CPU's, counted, and compared with the GPU's where it can run them).
bool search_runs_on_gpu(const Options& o) { return device_allowed(o) && negicc::gpu_device_available(); }

// --check_renderer's renderer (negicc.h PassThroughRenderer).
static negicc::PassThroughRenderer& pass_through_renderer() {
  static negicc::PassThroughRenderer r;
  return r;
}


// The renderer of the search's passes: --check_renderer's (counting, and comparing with the GPU's where a device runs
// its kernels), the GPU's (search_runs_on_gpu), or null (the CPU's).
negicc::PreviewRenderer* search_renderer(const Options& o, const Setup& s) {
  if (o.check_renderer && !s.renderer) return &pass_through_renderer();
  return s.renderer.get();
}

// ---- prepare: Options in, Setup out ---------------------------------------------------------------------------------
// What the profile and the options decide before the scan is read: the flat field, the film profile, the light, the
// density output, the print, the crosstalk, the search's plan, a replay's records, the search's networks and its
// renderer.

// The film profile: a profile bundle (-p, or the built-in one of --film_stock and --light_source) or an ICC profile;
// a --target bracket. Sets bundle, is_bundle, film_prof_arg, has_profile and manual_target_idx.
static int prepare_profile(const Options& o, Setup& s) {
  negicc::ProfileBundle& bundle = s.bundle;
  // The profile: -p, else the built-in bundle of --film_stock and --light_source (or the light the input implies).
  if (!o.light_source.empty() && o.implied_light && o.light_source != o.implied_light && !o.tiff_input) {
    negicc::log_error("--light_source %s does not fit %s, which takes %s\n", negicc::control_escaped(o.light_source).c_str(),
            o.input_mode == negicc::InputMode::kLinearDng ? "a linear DNG"
            : o.input_mode == negicc::InputMode::kThreeShot ? "three captures, one per light"
                                                    : "a JPEG, converted from sRGB to linear Rec.2020",
            o.implied_light);
    return 1;
  }
  // The light names the built-in bundle with --film_stock; its settings alone (tri,<key>=<value>) also describe the
  // scan for a bundle given with -p.
  if (!o.light_source.empty() && o.film_stock.empty() && !(o.tri_light_given && !o.film_profile.empty())) {
    negicc::log_error("--light_source requires --film_stock\n");
    return 1;
  }
  if (!o.film_profile.empty()) {
    s.film_prof_arg = o.film_profile;
    try {
      s.is_bundle = negicc::load_bundle_arg(s.film_prof_arg, bundle);
    } catch (const std::exception& e) {
      negicc::log_error("%s\n", negicc::control_escaped(e.what()).c_str());
      return 1;
    }
    if (!s.is_bundle && !negicc::is_regular_file(negicc::resolve_profile_path(s.film_prof_arg))) {
      negicc::log_error("No profile bundle JSON or ICC profile '%s'\n", negicc::control_escaped(s.film_prof_arg).c_str());
      return 1;
    }
  } else if (!o.film_stock.empty()) {
    if (o.light_source.empty() && !o.implied_light) {
      negicc::log_error("--film_stock requires --light_source (tri or d65)\n");
      return 1;
    }
    const std::string light = !o.light_source.empty() ? o.light_source : std::string(o.implied_light);
    if (o.light_source.empty()) negicc::log_info("Light source: %s, from the input\n", light.c_str());
    const std::string stock_label = negicc::control_escaped(o.film_stock);
    auto load_donor = [&](negicc::ProfileBundle& donor) -> bool {
      std::string donor_err;
      const std::string donor_key = negicc::embedded_bundle_key("portra400", light, donor_err);
      if (donor_key.empty()) {
        negicc::log_error("%s\n", donor_err.c_str());
        return false;
      }
      try {
        if (!negicc::load_embedded_bundle(donor_key, donor)) {
          negicc::log_error("Cannot load reference profile bundle %s\n", donor_key.c_str());
          return false;
        }
      } catch (const std::exception& e) {
        negicc::log_error("%s\n", negicc::control_escaped(e.what()).c_str());
        return false;
      }
      return true;
    };
    if (negicc::is_film_stock_file(o.film_stock)) {
      std::string json_text, stem, err;
      if (!negicc::read_film_stock_file(o.film_stock, json_text, stem, err)) {
        negicc::log_error("--film_stock '%s': %s\n", stock_label.c_str(), err.c_str());
        return 1;
      }
      negicc::ProfileBundle donor;
      if (!load_donor(donor)) return 1;
      if (!negicc::load_spektrafilm_film(json_text, stem, o.film_stock, donor, bundle, err)) {
        negicc::log_error("--film_stock '%s': %s\n", stock_label.c_str(), err.c_str());
        return 1;
      }
      s.is_bundle = true;
    } else if (negicc::is_generic_c41_stock(o.film_stock)) {
      negicc::ProfileBundle donor;
      if (!load_donor(donor)) return 1;
      std::string err;
      if (!negicc::make_generic_c41_bundle(donor, bundle, err)) {
        negicc::log_error("--film_stock '%s': %s\n", stock_label.c_str(), err.c_str());
        return 1;
      }
      s.is_bundle = true;
    } else if (std::string canon_id; const negicc::EmbeddedFile* ef = negicc::find_builtin_film_stock(o.film_stock, &canon_id)) {
      negicc::ProfileBundle donor;
      if (!load_donor(donor)) return 1;
      const std::string text(reinterpret_cast<const char*>(ef->data), ef->size);
      const std::string src = std::string("[built-in] ") + ef->name;
      std::string err;
      if (!negicc::load_spektrafilm_film(text, canon_id, src, donor, bundle, err)) {
        negicc::log_error("--film_stock '%s': %s\n", stock_label.c_str(), err.c_str());
        return 1;
      }
      s.is_bundle = true;
    } else {
      std::string error;
      const std::string key = negicc::embedded_bundle_key(o.film_stock, light, error);
      if (key.empty()) {
        negicc::log_error("%s (--list_profiles lists them)\n", error.c_str());
        return 1;
      }
      try {
        if (!negicc::load_embedded_bundle(key, bundle)) {
          negicc::log_error("Cannot load built-in profile bundle %s\n", key.c_str());
          return 1;
        }
      } catch (const std::exception& e) {
        negicc::log_error("%s\n", negicc::control_escaped(e.what()).c_str());
        return 1;
      }
      s.is_bundle = true;
    }
  }
  const std::string stock_ref = !o.film_stock.empty() ? o.film_stock : bundle.key;
  if (s.is_bundle) {
    if (!bundle.has_scene_profiles) {
      negicc::log_info("Profile bundle: %s (%s, print-only, bracketless; camera/light donor: %s; grey balance synthesised "
               "from film_model)\n",
               negicc::control_escaped(bundle.key).c_str(), negicc::control_escaped(bundle.path).c_str(),
               negicc::control_escaped(bundle.donor_bundle_key.empty() ? "none" : bundle.donor_bundle_key).c_str());
    } else {
      negicc::log_info("Profile bundle: %s (%s, %zu brackets)\n", negicc::control_escaped(bundle.key).c_str(),
               negicc::control_escaped(bundle.path).c_str(), bundle.targets.size());
    }
  }
  if (s.is_bundle && !bundle.has_scene_profiles) {
    if (o.scene) {
      negicc::log_error("--scene requires a profiled film stock with measured scene ICCs: film stock '%s' is a datasheet "
                "model for print emulation only\n",
                negicc::control_escaped(stock_ref).c_str());
      return 1;
    }
    if (o.target_given) {
      negicc::log_error("--target requires a profiled film stock with measured scene brackets: film stock '%s' is a datasheet "
                "model for print emulation only\n",
                negicc::control_escaped(stock_ref).c_str());
      return 1;
    }
    if (o.colorspace.empty()) {
      negicc::log_error("Film stock '%s' is a datasheet model with no scene ICC profile to attach: give -P srgb (or clay, "
                "large, srgb-g10, or an output ICC profile) for a print\n",
                negicc::control_escaped(stock_ref).c_str());
      return 1;
    }
  }
  s.has_profile = s.is_bundle || !s.film_prof_arg.empty();
  if (o.knobs_given && !s.has_profile) {
    negicc::log_error("--brightness, --tint and --warmth require a film profile (--film_stock and --light_source, or "
              "--film_profile)\n");
    return 1;
  }

  if (o.target_given) {
    if (!s.is_bundle) {
      negicc::log_error("--target requires a JSON profile bundle\n");
      return 1;
    }
    const std::string& tgt_str = o.target;
    char* end = nullptr;
    long val = strtol(tgt_str.c_str(), &end, 10);
    if (end && *end == '\0' && val >= 0 && val < (long)bundle.targets.size()) {
      s.manual_target_idx = (int)val;
    } else {
      for (size_t i = 0; i < bundle.targets.size(); ++i) {
        if (bundle.targets[i].name == tgt_str || bundle.targets[i].display_name == tgt_str) {
          s.manual_target_idx = (int)i;
          break;
        }
      }
    }
    if (s.manual_target_idx < 0) {
      negicc::log_error("Target '%s' not found in bundle\n", negicc::control_escaped(tgt_str).c_str());
      return 1;
    }
  }
  s.exposure_given = o.exposure_given;
  return 0;
}

// The light the bundle is for and what that implies: the crosstalk rows given, white light or camera RGB, and
// a film base capture's need for a bundle.
static int prepare_light(const Options& o, Setup& s) {
  negicc::ProfileBundle& bundle = s.bundle;
  // The crosstalk correction: the bundle's, with any rows -r, -g and -b give in place of its own (for the search too).
  s.r_coeff = o.r_coeff;
  s.g_coeff = o.g_coeff;
  s.b_coeff = o.b_coeff;
  // A rec2020_linear (white-light) bundle takes the white-light decode, which has no crosstalk to correct and, as in
  // the companion application, decodes single-shot captures only.
  s.white_light = s.is_bundle && bundle.input_space == negicc::InputSpace::kRec2020Linear;
  s.camera_rgb_input = o.tiff_input && s.is_bundle && !s.white_light;
  if (!o.input_profile.empty()) {
    if (s.is_bundle && !s.white_light) {
      negicc::log_error("--input_profile converts a colour-managed TIFF or JPEG to linear Rec.2020 (--light_source "
                        "d65), not the unmanaged linear camera RGB a tri bundle converts\n");
      return 1;
    }
    std::string ip_err;
    if (!negicc::validate_input_profile(o.input_profile, ip_err)) {
      negicc::log_error("--input_profile: %s\n", ip_err.c_str());
      return 1;
    }
  }
  // A film base capture is read as the bundle's scan is: on TriLED as its mosaic, camera RGB through the bundle's
  // crosstalk correction; on white light through the white-light decode (read_white_light_film_base_capture).
  if (!o.film_base_file.empty() && !s.is_bundle) {
    negicc::log_error("--film_base with a capture needs a profile bundle: the capture is read as the bundle's scan is\n");
    return 1;
  }
  // --light_source tri,<key>=<value>,...: the matrix from the scan's light's densities to the profile's, from the
  // bundle's film model and its light's LEDs.
  if (o.tri_light_given) {
    if (!s.is_bundle || s.white_light) {
      negicc::log_error("--light_source tri,%s gives the RGB light of a TriLED scan: it needs a TriLED (camera_raw_rgb) "
                "profile bundle (--film_stock with --light_source tri, or -p such a bundle)%s\n",
                negicc::tri_light_settings(o.tri_light).c_str(), s.white_light ? ", not a white-light one" : "");
      return 1;
    }
    std::string why;
    if (!negicc::make_light_adaptation(bundle, o.tri_light, s.light_adapt, why)) {
      negicc::log_error("--light_source tri,%s: %s\n", negicc::tri_light_settings(o.tri_light).c_str(),
                negicc::control_escaped(why).c_str());
      return 1;
    }
    const negicc::LightAdaptation& a = s.light_adapt;
    negicc::log_info("Scanning light (--light_source tri,%s): LEDs at %.4g, %.4g and %.4g nm, %.3g, %.3g and %.3g nm wide; "
             "the profile's at %.4g, %.4g and %.4g nm\n", negicc::tri_light_settings(a.light).c_str(), a.peak_nm[0],
             a.peak_nm[1], a.peak_nm[2], a.fwhm_nm[0], a.fwhm_nm[1], a.fwhm_nm[2], a.profile_peak_nm[0],
             a.profile_peak_nm[1], a.profile_peak_nm[2]);
    if (a.identity) {
      negicc::log_info("  It is the profile's light: the scan is read as it is\n");
    } else {
      negicc::log_info("  Density above the film base, the profile's light from the scan's: R [%.4f %.4f %.4f] G [%.4f %.4f "
               "%.4f] B [%.4f %.4f %.4f]\n", a.c[0], a.c[1], a.c[2], a.c[3], a.c[4], a.c[5], a.c[6], a.c[7], a.c[8]);
    }
    if (!a.note.empty()) negicc::log_warn("--light_source tri,%s: %s\n", negicc::tri_light_settings(a.light).c_str(),
                                  a.note.c_str());
  }
  return 0;
}

// The scan's own light (tri,...): count pixels of the scan (channels samples each, clipping at white) as the profile's
// light would have recorded them (adapt_light_pixels), through the crosstalk correction as it applies. Every decode
// calls it on the image the analysis reads and on the image the conversion renders, before anything else reads them, so
// the film base, the search and the conversion see a scan made under the profile's light.

void adapt_scan_light(const Setup& s, uint16_t* pixels, size_t count, int channels, double white) {
  if (!adapts_light(s) || !pixels || count == 0) return;
  negicc::adapt_light_pixels(s.light_adapt.c, s.bundle.has_crosstalk ? s.bundle.crosstalk_matrix_d : nullptr, pixels,
                             count, channels, white);
}

// A density output (-P statusm, rp180 or apd): the bundle's density matrix for the measure.
static int prepare_density(const Options& o, Setup& s) {
  negicc::ProfileBundle& bundle = s.bundle;
  // The density output: the bundle's matrix for the measure, on either light.
  if (o.density) {
    if (!s.is_bundle) {
      negicc::log_error("-P %s needs a profile bundle (--film_stock and --light_source, or -p a bundle): the density "
                "matrices are the bundle's\n", o.colorspace.c_str());
      return 1;
    }
    if (!bundle.has_standard_density) {
      const std::string stock_ref = !o.film_stock.empty() ? o.film_stock : bundle.key;
      negicc::log_error("-P %s requires a profiled bundle with standard density matrices: film stock '%s' is a datasheet "
                "model for print emulation only\n", o.colorspace.c_str(), negicc::control_escaped(stock_ref).c_str());
      return 1;
    }
    if (!bundle.density_matrix[o.density_measure].present) {
      negicc::log_error("The profile bundle %s has no density_matrices.%s: rebuild the bundle with the companion application, "
                "which fits the matrix from the light's spectrum\n",
                negicc::control_escaped(bundle.path).c_str(), negicc::density_measure_key(o.density_measure));
      return 1;
    }
    // The curve fit is white light's: on a TriLED bundle the curves are the measured ones, and an explicit
    // --fit_curves is refused rather than ignored.
    if (!s.white_light && o.fit_curves != Options::kFitCurvesAuto) {
      negicc::log_error("--fit_curves does not apply to a density output from a TriLED bundle (-P %s): its curves are the "
                "measured ones and are not fitted\n", o.colorspace.c_str());
      return 1;
    }
    s.density = true;
  }
  return 0;
}

// A picture's print, s.print as print_profile made it: its search's view and what the sidecar records of it.
static void set_picture_print(Setup& s) {
  s.print_a = NAN;   // the print's search sets it (or a reused run's)
  s.print_in = negicc::continuous_print(s.print.continuum, s.print.gains_held);
  s.print_id = s.print.id;
  s.print_name = s.print.name;
  s.print_file = s.print.file;
  s.print_file_sha256 = s.print.file_sha256;
  s.print_value = s.print.value;
  s.print_settings = s.print.settings;
  if (s.print.neutral) s.print_greys_not_held = s.print.neutral->not_held;
  s.print_greys_own = s.print.own_greys;
  negicc::log_info("Print: %s (%s), the print ICC computed for the bundle: with a picture output the print's own search "
           "runs on the print profile (no chart profile) and the conversion renders the print\n",
           negicc::control_escaped(s.print.name).c_str(), negicc::control_escaped(s.print.id).c_str());
}

// --print, or the default print of a picture output: the print's profiles and ICCs, made relative to the paper's
// white, and the print's continuum.
static int prepare_print(const Options& o, Setup& s) {
  negicc::ProfileBundle& bundle = s.bundle;
  const bool want_print = !o.print.material.empty() || o.print_default;
  if (want_print && s.is_bundle && !bundle.grey_balance.present && bundle.film_model.present) {
    std::string synth_err;
    if (negicc::synthesize_bundle_grey_balance(bundle, synth_err)) {
      negicc::log_info("Grey balance curves: synthesised from film_model (bundle %s has no measured grey_balance_curves)\n",
               negicc::control_escaped(bundle.key).c_str());
    } else {
      negicc::log_warn("Could not synthesise grey_balance_curves from film_model of %s: %s\n",
               negicc::control_escaped(bundle.key).c_str(), synth_err.c_str());
    }
  }
  // --print. With a picture output the print's own search (A, g, b) runs on the print profile, with no chart profile,
  // and the conversion renders that profile at the search's A: the print ICC computed for the bundle (the print part
  // of negicc.h, print_profile) and made relative to the paper's white. A density output writes the print's
  // CLF, the print searched for it (search_density_print). A white-light bundle takes the same print on its decode,
  // and the print fits its own green and blue curves after its search (--fit_curves auto or on; fit_print_curves),
  // on every material, SP-3000 looks included. The scene's curve fit does not run.
  if (!o.print.material.empty()) {
    // On a density output the knobs move the print's search, which needs the film's grey balance curve.
    if (s.density && o.knobs_given && !bundle.grey_balance.present) {
      negicc::log_error("--brightness, --tint and --warmth on a density output move the print's search, which needs the "
                "profile bundle's grey_balance_curves\n");
      return 1;
    }
    if (!s.is_bundle) {
      negicc::log_error("--print needs a profile bundle (--film_stock and --light_source, or -p a bundle): the print is "
                "computed for the bundle's film\n");
      return 1;
    }
    // Recorded curves replay a scene conversion at its recorded bracket, E and gains, which a print does not take:
    // a print is made by its own search, and its replay fits its curves again.
    if (o.input_curves_given) {
      negicc::log_error("--fit_curves with recorded curves does not apply with --print: the print is made by its own search "
                "and fits its own curves, which a replay fits again (--fit_curves auto, on or off)\n");
      return 1;
    }
    if (!s.density) {
      const std::string& print = o.print.material;
      std::string why;
      if (!negicc::print_profile(bundle, o.print, s.print, why)) {
        negicc::log_error("--print %s: %s\n", negicc::control_escaped(print).c_str(), why.c_str());
        return 1;
      }
      set_picture_print(s);
    }
  }
  // The default print of a picture output (no --print, no --scene): kDefaultPrintMaterial, as --print gives it, where
  // the profile can print; else the scene picture, said once, and recorded (Setup::print_not_made). An unprofiled film
  // stock has no scene ICCs to fall back to, so a failure there is an error.
  if (o.print_default) {
    std::string why;
    if (!s.is_bundle) {
      why = s.has_profile ? "a single ICC profile (-p) cannot print: a print is computed for a profile bundle's film"
                          : "there is no film profile to print from (--film_stock and --light_source, or -p a bundle)";
    } else if (!negicc::print_profile(bundle, o.default_print, s.print, why)) {
      s.print = negicc::PrintProfile();
    }
    if (!why.empty()) {
      if (s.is_bundle && !bundle.has_scene_profiles) {
        const std::string stock_ref = !o.film_stock.empty() ? o.film_stock : bundle.key;
        negicc::log_error("Film stock '%s' cannot print on %s: %s (no profiled scene ICC to fall back to)\n",
                  negicc::control_escaped(stock_ref).c_str(), kDefaultPrintMaterial, why.c_str());
        return 1;
      }
      negicc::log_warn("this profile cannot print on %s, the default print with -P %s: %s. The scene picture is written; "
               "--scene states that choice\n", kDefaultPrintMaterial, negicc::control_escaped(o.colorspace).c_str(),
               why.c_str());
      s.print_not_made = why;
      return 0;
    }
    set_picture_print(s);
  }
  // A --scene picture whose exposure and gains are automatic (--target alone may give its bracket): the default
  // print, whose own search on the frame gives the scene its exposure (plan_search decides whether it runs;
  // bundle_search). A profile that cannot print keeps the scene's own search, said once.
  const bool picture = !o.colorspace.empty() && !s.density;
  const bool settings_given = o.exposure_given || o.gain_g_given || o.gain_b_given ||
                              o.input_curves_given || o.tone_replay_given;
  if (o.scene && picture && s.is_bundle && !settings_given) {
    std::string why;
    if (!negicc::print_profile(bundle, o.default_print, s.scene_print, why)) {
      s.scene_print = negicc::PrintProfile();
      s.scene_print_not = why;
      negicc::log_info("Scene: the scene's own search sets its exposure, as this profile cannot print on %s: %s\n",
               kDefaultPrintMaterial, why.c_str());
    }
  }
  return 0;
}

// The crosstalk correction as it applies (given rows, the bundle's, or the identity) and the input kinds it allows;
// sets raw_decode.
static int prepare_crosstalk(const Options& o, Setup& s) {
  negicc::ProfileBundle& bundle = s.bundle;
  const bool* row_given = o.row_given;
  std::vector<float>* rows[3] = {&s.r_coeff, &s.g_coeff, &s.b_coeff};
  if (s.white_light) {
    if (row_given[0] || row_given[1] || row_given[2]) {
      negicc::log_error("-r, -g and -b cannot be used with the rec2020_linear profile bundle %s: its white-light "
                      "decode has no crosstalk to correct\n", negicc::control_escaped(bundle.key).c_str());
      return 1;
    }
    if (o.files.size() == 4) {
      negicc::log_error("The rec2020_linear profile bundle %s converts single-shot captures only, not pixel "
                      "shift\n", negicc::control_escaped(bundle.key).c_str());
      return 1;
    }
    if (o.input_mode == negicc::InputMode::kThreeShot) {
      negicc::log_error("The rec2020_linear profile bundle %s is for white light; three captures, one per "
                      "light, take a camera_raw_rgb (tri) bundle\n", negicc::control_escaped(bundle.key).c_str());
      return 1;
    }
  }
  // Three captures, one per light, have no crosstalk between the lights to correct: each channel comes from the
  // capture under its own light, so the correction is the identity unless -r, -g or -b give one.
  if (o.input_mode == negicc::InputMode::kThreeShot && s.is_bundle) {
    for (int r = 0; r < 3; ++r) {
      if (row_given[r]) continue;
      for (int c = 0; c < 3; ++c) {
        bundle.crosstalk_matrix[r * 3 + c] = r == c ? 1.0f : 0.0f;
        bundle.crosstalk_matrix_d[r * 3 + c] = r == c ? 1.0 : 0.0;
      }
    }
    bundle.has_crosstalk = true;
  }
  if (s.is_bundle) {
    for (int r = 0; r < 3; ++r) {
      if (row_given[r]) {
        for (int c = 0; c < 3; ++c) {
          bundle.crosstalk_matrix[r * 3 + c] = (*rows[r])[c];
          bundle.crosstalk_matrix_d[r * 3 + c] = (double)(*rows[r])[c];
        }
      } else if (bundle.has_crosstalk) {
        rows[r]->assign(bundle.crosstalk_matrix + r * 3, bundle.crosstalk_matrix + r * 3 + 3);
      }
    }
  }
  s.has_crosstalk = row_given[0] || row_given[1] || row_given[2] || (s.is_bundle && bundle.has_crosstalk);
  for (int r = 0; s.has_crosstalk && r < 3; ++r) {
    s.crosstalk_row_source[r] = row_given[r] ? "given"
                                : (s.is_bundle && o.input_mode != negicc::InputMode::kThreeShot && bundle.has_crosstalk)
                                    ? "bundle"
                                    : "identity";
  }
  // The correction is the inverse of the light's mixing (DESIGN.md 2.4), so it is invertible: rows that leave it
  // singular (all zero, or linearly dependent) would collapse the picture. Checked on the matrix as it applies. With
  // an ICC profile that is the rows here; with a bundle it is known only once the scan's camera has decided which
  // rows the bundle gives (decode).
  if (!s.is_bundle && s.has_crosstalk && (row_given[0] || row_given[1] || row_given[2])) {
    float x[9];
    for (int i = 0; i < 9; ++i) x[i] = (*rows[i / 3])[i % 3];
    if (!negicc::crosstalk_matrix_invertible(x)) {
      negicc::log_error("%s", kRowsNotInvertible);
      return 1;
    }
  }
  // An RGB TIFF or JPEG is colour-managed RGB, converted to linear Rec.2020: not the camera RGB a crosstalk
  // correction (a camera_raw_rgb bundle) needs.
  if (o.input_mode == negicc::InputMode::kRgbFile && !s.camera_rgb_input && s.has_crosstalk) {
    negicc::log_error("%s is an RGB TIFF or JPEG, converted to linear Rec.2020: give a rec2020_linear (d65) "
                    "profile bundle, not one with a crosstalk correction (a TIFF of linear camera RGB takes "
                    "--light_source tri)\n", negicc::control_escaped(o.files[0]).c_str());
    return 1;
  }
  if (o.input_mode == negicc::InputMode::kLinearDng && s.is_bundle && !s.white_light) {
    negicc::log_error("A linear DNG is converted to linear Rec.2020 with its own colour data: give a "
                    "rec2020_linear (d65) profile bundle\n");
    return 1;
  }
  s.raw_decode = s.white_light ? negicc::RawDecode::kWhiteLight
                 : s.has_crosstalk ? negicc::RawDecode::kCameraRgb
                                   : negicc::RawDecode::kRec2020;
  // Pixel shift merges the four captures' CFA as camera RGB (no LibRaw decode): a profile or an output encoding it
  // goes through must read camera RGB; without either the merge is written as camera-linear. It takes no -q.
  if (o.files.size() == 4 && (s.has_profile || !o.colorspace.empty()) && s.raw_decode != negicc::RawDecode::kCameraRgb) {
    negicc::log_error("4-shot pixel shift merges the captures' camera RGB: it needs a TriLED (camera_raw_rgb) profile bundle, "
              "or -r, -g or -b with -p (a profile of the corrected camera RGB)\n");
    return 1;
  }
  if (o.files.size() == 4 && o.quality >= 0) {
    negicc::log_error("-q does not apply to 4-shot pixel shift: the four captures fill each pixel's colours, with no "
              "demosaicing\n");
    return 1;
  }
  return 0;
}

// The rules fit_clut_runs and fit_clut_skips_no_cell (pipeline.h).
bool fit_clut_runs(Options::FitClutMode fit_clut, bool white_light) {
  if (fit_clut == Options::kFitClutOff) return false;
  return fit_clut == Options::kFitClutOn || white_light;
}

bool fit_clut_skips_no_cell(Options::FitClutMode fit_clut) { return fit_clut != Options::kFitClutOn; }

// What runs after decoding: the curve fit, the tone stage and the parameter search, and the option combinations
// refused because one of them cannot run.
static int plan_search(const Options& o, Setup& s) {
  // Fitted G/B input curves (the input curves part of negicc.h): white light only. A TriLED
  // bundle's curves are measured under the light the scan was made with, so fitting them per frame has no basis; the
  // curve fit corrects for a lamp and camera the profiles were not made with. The output must apply the film
  // profile (-P): without it the TIFF is the corrected camera RGB with the bracket's own ICC profile, which does not
  // carry the curves.
  const bool fit_on = o.fit_curves == Options::kFitCurvesOn;
  // Where no fit can run, an explicit --fit_curves, off included, is refused rather than ignored (as on a density
  // output from a TriLED bundle, and with --print).
  if (o.fit_curves == Options::kFitCurvesOff && (!s.is_bundle || !s.white_light || s.has_crosstalk)) {
    negicc::log_error("--fit_curves off does not apply: the curve fit is a white-light bundle's (d65, rec2020_linear), and a "
              "TriLED bundle or an ICC profile converts through its measured curves, which are not fitted\n");
    return 1;
  }
  if (fit_on || o.input_curves_given) {
    const char* opt = fit_on ? "--fit_curves on" : "--fit_curves with recorded curves";
    if (!s.is_bundle || !s.white_light || s.has_crosstalk) {
      negicc::log_error("%s needs a white-light (d65, rec2020_linear) profile bundle: a TriLED bundle converts through its "
                "measured curves, which are not fitted\n", opt);
      return 1;
    }
    if (o.colorspace.empty()) {
      negicc::log_error("%s needs -P (e.g. -P srgb): without it the output is the corrected camera RGB with the bracket's ICC "
                "profile, which does not carry the curves\n", opt);
      return 1;
    }
  }
  // The fit scores the grid in CIELAB through linear sRGB (negicc.h, to_display), which is what -P srgb and
  // srgb-g10 write; a custom -P goes through its ICC profile with LittleCMS, which the fit does not model, while the
  // sidecar recorded the fit as made for it. So fitting takes -P srgb or srgb-g10 (srgb-linear); replaying recorded
  // curves takes any -P, since it renders the combined profile and fits nothing.
  // A density output on white light fits as -P srgb does: its E, g and b are the file's suggested balance, not the
  // pixels'; with --print the scene's fit does not run and the print fits its own curves (search_density_print).
  const bool fit_encoding_ok = decides_as_srgb(o.colorspace) || o.colorspace == "srgb-g10" ||
                               o.colorspace == "srgb-linear" ||
                               (s.density && s.white_light);
  // A custom -P profile is checked here, before anything is decoded or searched (output_profile_ok).
  if (!o.colorspace.empty() && !o.density && !decides_as_srgb(o.colorspace) && o.colorspace != "srgb-g10" &&
      o.colorspace != "srgb-linear" && !output_profile_ok(o.colorspace)) {
    return 1;
  }
  // The tone stage is one L* curve between the display value and the sRGB encoding (negicc.h apply_tone), so
  // it takes -P srgb (and clay / large, which write the sRGB render's plan); it runs on white light and TriLED alike,
  // with or without the curve fit.
  // A print (--print on a profile bundle) has its tone from the print material's own curve: no tone stage.
  const bool tone_on = o.tone_stage == Options::kToneStageOn;
  const bool tone_wanted = o.tone_stage != Options::kToneStageOff && !o.tone_replay_given &&
                           decides_as_srgb(o.colorspace) &&
                           s.print_id.empty();
  if ((tone_on || o.tone_replay_given) && !s.print_id.empty()) {
    negicc::log_error("--tone_stage does not apply with --print: the print material's curve gives the print its tone\n");
    return 1;
  }

  // The parameter search. On a bundle it is the companion application's conversion parameter search (the parameter
  // search part of negicc.h), which picks the bracket, the exposure and the gains.
  //
  // A bundle, on either light: whatever --target, -E, --gain_g and --gain_b give is held and the same search solves the
  // rest (pinned_search), followed by the curve fit (white light) and the tone stage as after an unpinned search,
  // unless turned off. With all four given there is nothing to search: the search then runs only where the curve fit
  // or the tone stage runs (they need the search's intent field and frame), and --fit_curves off with --tone_stage
  // off, another -P, or recorded curves or a recorded tone curve (a sidecar's cli_equivalent) convert with the given
  // values alone.
  //
  // A single ICC profile: the single-bracket solver solves the gains, and the exposure unless -E gives it, unless
  // --gain_g or --gain_b is given.
  {
    const bool gains_given = o.gain_g_given || o.gain_b_given;
    const bool any_pin = s.manual_target_idx >= 0 || o.exposure_given || gains_given;
    const bool all_pinned = s.manual_target_idx >= 0 && o.exposure_given && o.gain_g_given && o.gain_b_given;
    const bool replay = o.input_curves_given || o.tone_replay_given;
    const bool fit_wanted = o.fit_curves != Options::kFitCurvesOff && fit_encoding_ok;
    const bool fit_runs = fit_wanted && s.white_light && !s.has_crosstalk;   // the curve fit is white light's
    s.pinned_search = s.is_bundle && any_pin && !replay && (!all_pinned || fit_runs || tone_wanted);
    s.use_dino = s.has_profile && (!gains_given || s.pinned_search);
    s.bundle_search = s.use_dino && s.is_bundle &&
                      (s.pinned_search || (s.manual_target_idx < 0 && !s.exposure_given));
  }
  if (!o.probe_intent.empty()) {
    // The probe is written by the bundle search: without it there would be no file and nothing said.
    if (!s.bundle_search) {
      negicc::log_error("--probe_intent needs the bundle search: a profile bundle, no recorded curves or tone curve, and not "
                "all of --target, -E and the gains given unless the curve fit or the tone stage runs\n");
      return 1;
    }
    for (const std::array<float, 4>& p : o.probe_params) {
      if (p[0] < 0.0f || p[0] >= (float)s.bundle.targets.size()) {
        negicc::log_error("--probe_params: target %d is not a bracket of this bundle (0 to %zu)\n", (int)p[0],
                  s.bundle.targets.size() - 1);
        return 1;
      }
    }
  }
  if ((!o.dino_adapter.empty() || !o.neutral_head_file.empty() || !o.tone_head_file.empty()) && !s.use_dino) {
    negicc::log_error("--dino requires the parameter search: a profile bundle, unless --target, -E and both gains are given "
              "with neither the curve fit nor the tone stage running, or recorded values; or an ICC profile without "
              "--gain_g or --gain_b\n");
    return 1;
  }
  if (fit_on && !fit_encoding_ok) {
    negicc::log_error("--fit_curves on needs -P srgb, clay, large or srgb-g10: the fit scores the frame through linear sRGB, "
              "not through a custom output profile\n");
    return 1;
  }
  if (fit_on && !s.bundle_search) {
    negicc::log_error("--fit_curves on fits after the bundle search, which did not run for these arguments\n");
    return 1;
  }
  if ((tone_on || o.tone_replay_given) && !decides_as_srgb(o.colorspace)) {
    negicc::log_error("--tone_stage %s needs -P srgb, clay or large: the stage is a lightness curve planned on the sRGB render\n",
              tone_on ? "on" : "curve:");
    return 1;
  }
  if (tone_on && !(s.is_bundle && s.bundle_search)) {
    negicc::log_error("--tone_stage on runs after the bundle search, which did not run for these arguments\n");
    return 1;
  }
  // --fit_curves auto or on: the curve fit wherever it applies (on has checked above that it does), nothing
  // elsewhere; off: none. --tone_stage likewise, after every bundle search with -P srgb. A print (--print, on a picture
  // or a density output, and the default print of a picture output: print_id) fits its own curves after its search
  // (print_fit_curves), as --print does, on every material (SP-3000 looks included); the scene's fit does not run.
  const bool fit_applies = o.fit_curves != Options::kFitCurvesOff && s.is_bundle && s.white_light &&
                           !s.has_crosstalk && fit_encoding_ok && s.bundle_search;
  const bool printing = !o.print.material.empty() || !s.print_id.empty();
  s.fit_curves_active = fit_applies && !printing;
  s.print_fit_curves = fit_applies && printing;
  s.tone_active = tone_wanted && s.is_bundle && s.bundle_search;
  // --fit_clut: the CLUT fit on a picture (fit_clut_runs): a print's after its search and its curve fit, a scene
  // picture's after the search and the curve fit. on where there is no picture, or no search to give it a field, is
  // refused rather than ignored.
  s.scene_picture = s.is_bundle && !printing && !s.density && !o.colorspace.empty();
  if (o.fit_clut == Options::kFitClutOn && !printing && !s.scene_picture) {
    negicc::log_error("--fit_clut on needs a picture: the CLUT fit is composed into the picture's colour table, and %s "
              "has none\n",
              s.density ? "a density output without --print" : "this conversion (no profile bundle or no -P)");
    return 1;
  }
  if (o.fit_clut == Options::kFitClutOn && !s.bundle_search) {
    negicc::log_error("--fit_clut on runs after the search, which does not run for these arguments (it gives the intent field "
              "the CLUT fit moves the colours toward)\n");
    return 1;
  }
  s.fit_clut_active = (printing || s.scene_picture) && s.bundle_search && fit_clut_runs(o.fit_clut, s.white_light);
  // The scene picture at the default print's exposure (prepare_print made its print), on white light (no crosstalk
  // matrix) or RGB LED (one): where the search runs with no exposure and no gain held. --target alone keeps it there,
  // on that bracket (the search is then pinned_search, with the bracket its only pin). --probe_intent writes the
  // scene's own search's probe, so it keeps that search. A bundle with one bracket keeps it too: the search at the
  // print's exposure needs two (search_scene_at_print).
  s.scene_at_print = !s.scene_print.id.empty() && s.scene_picture && (s.white_light != s.has_crosstalk) &&
                     s.bundle_search && !s.exposure_given && !o.gain_g_given && !o.gain_b_given &&
                     o.probe_intent.empty() && s.bundle.targets.size() >= 2;
  return 0;
}

// A recorded result replayed: recorded curves on the --target bracket, or a recorded tone curve.
static int prepare_replay(const Options& o, Setup& s) {
  const negicc::ProfileBundle& bundle = s.bundle;
  if (o.input_curves_given) {
    // Recorded curves replay a recorded result (a sidecar's cli_equivalent): its bracket and its E, g and b on the
    // combined profile. Without all four values a search would run on the combined profile, which the curves were not
    // fitted with, and give other values.
    if (s.manual_target_idx < 0 || !o.exposure_given || !o.gain_g_given || !o.gain_b_given) {
      negicc::log_error("--fit_curves with recorded curves needs --target, -E, --gain_g and --gain_b: the curves belong to "
                "one bracket's profile at the recorded E, g and b (the sidecar's cli_equivalent gives all of them)\n");
      return 1;
    }
    // The shape the fit holds every curve to (recorded_curve_off_shape).
    const int off = recorded_curve_off_shape(o.input_curves, bundle.targets[s.manual_target_idx].film_prof.data);
    if (off >= 0) {
      negicc::log_error("--fit_curves: the recorded %s curve is held above ref (u_lo above 0), is not monotonic, or departs "
                "more than %g stops from the bracket's input TRC, over its input table\n", off == 0 ? "G" : "B",
                negicc::CurveFitOptions().max_dev_stops);
      return 1;
    }
    // Build the combined profile in Setup::prepared_prof (leaving bundle immutable), keeping un-curved tables for the
    // knobs.
    s.curves_base_idx = s.manual_target_idx;
    s.curves_base_prof = bundle.targets[s.manual_target_idx].film_prof;
    s.prepared_prof_idx = s.manual_target_idx;
    s.prepared_prof = s.curves_base_prof;
    negicc::apply_input_curves(s.prepared_prof, o.input_curves);
    s.input_curves = o.input_curves;
    s.input_curves_source = "cli";
  }

  // A recorded tone curve (a sidecar's cli_equivalent) replays a recorded result like the recorded curves: on the
  // --target bracket at the given E, g and b, with nothing searched or predicted.
  if (o.input_curves_given || o.tone_replay_given) s.replay_source = "cli";
  if (o.tone_replay_given) {
    if (!s.is_bundle || s.manual_target_idx < 0 || !o.exposure_given || !o.gain_g_given || !o.gain_b_given) {
      negicc::log_error("--tone_stage curve:... replays a recorded result: it needs a profile bundle, --target, -E, --gain_g "
                "and --gain_b (the sidecar's cli_equivalent gives all of them)\n");
      return 1;
    }
    const double* q = o.tone_replay;
    s.tone_curve = {q[0], q[1], q[2], q[3]};
    if (!negicc::tone_curve_ok(s.tone_curve)) {
      negicc::log_error("--tone_stage curve:%g,%g,%g,%g is not a curve the tone stage makes (black %g to %g, white %g to %g, "
                "gamma %g to %g, contrast %g to %g)\n", q[0], q[1], q[2], q[3], negicc::kToneLo[0], negicc::kToneHi[0], negicc::kToneLo[1],
                negicc::kToneHi[1], negicc::kToneLo[2], negicc::kToneHi[2], negicc::kToneLo[3], negicc::kToneHi[3]);
      return 1;
    }
    s.has_tone = true;
  }
  // On a bundle the search is always the bundle search: the single-bracket solver is an ICC profile's alone. With the
  // recorded curves' and tone curve's refusals above, no command line reaches the opposite.
  if (s.is_bundle && s.use_dino && !s.bundle_search) {
    negicc::log_error("Internal error: a bundle's search is not the bundle search\n");
    return 1;
  }
  return 0;
}

// A print's recorded curves on its light signal (PrintSceneCurve): anchored at the recorded E, g and b
// (input_curves.remeter; the print's E is 1 on white light), so k_c = E g_c. Inactive curves: none.
static void set_print_curves(negicc::PrintContinuum& pc, const negicc::InputCurves& c, float e, float g, float b) {
  pc.scene = negicc::PrintSceneCurve{};
  if (!c.active()) return;
  pc.scene.curves = c;
  pc.scene.k[0] = e;
  pc.scene.k[1] = (double)e * g;
  pc.scene.k[2] = (double)e * b;
}

// The CLUT fit a print was made with (its search's, or a reused run's), kept for its record and a density output's
// CLF: its cells and field as recorded, and the CLUT fit built from them. False (said) when it has no cell.
bool keep_clut_fit(Setup& s, const negicc::ClutFitCells& cells, const std::vector<float>& mu,
                          const std::vector<float>& sigma, double ms) {
  auto m = std::make_shared<negicc::ClutFit>();
  if (mu.size() != (size_t)cells.n * 3 || sigma.size() != mu.size() || !m->build(cells, mu.data(), sigma.data())) {
    negicc::log_error("The CLUT fit has no usable cell (--fit_clut off converts without it)\n");
    return false;
  }
  s.clut_fit_cells = std::make_shared<const negicc::ClutFitCells>(cells);
  s.clut_fit = m;
  s.clut_fit_ms = ms;
  negicc::log_info("CLUT fit: %d cells, s %.4f (used %.4f), picture mean a* %.3f b* %.3f, neutral q sum %.2f%s; %.0f ms\n",
           m->cells(), cells.s, m->s_used, m->rbar[0], m->rbar[1], m->q_sum,
           cells.q.empty() ? " (no curve fit: none)" : "", ms);
  return true;
}


// The search's inputs: a previous run's result for the knobs, or the DINOv3 backbone, the intent adapter and the
// heads the curve fit and the tone stage read.
static int load_search_networks(const Options& o, Setup& s) {
  const negicc::ProfileBundle& bundle = s.bundle;
  // --brightness, --tint and --warmth on a previous run's output (<output>.json): its Auto or DINOv3 result is the
  // base the knobs move, so neither the backbone nor the search runs again; its fitted curves are replayed on its
  // bracket. Likewise --skin, which runs on the finished picture and is not matched (a run that changes only --skin,
  // or its mask_in, reuses the previous run's result).
  // Not with --probe_intent, which needs the search to run.
  if ((o.knobs_given || o.skin) && s.use_dino && o.probe_intent.empty() && !brightness_searches_balance(o, s) &&
      try_load_cached_sidecar(o, s)) {
    const std::string target_note = !s.is_bundle ? std::string()
                                    : s.cached_sidecar.target_name.empty()
                                        ? std::string(", bracketless")
                                        : ", target " + negicc::control_escaped(s.cached_sidecar.target_name);
    negicc::log_info("Reusing cached metadata from %s (base E %.4f g %.4f b %.4f%s%s)\n",
             negicc::control_escaped(o.output + ".json").c_str(),
             s.cached_sidecar.base_e, s.cached_sidecar.base_g, s.cached_sidecar.base_b,
             target_note.c_str(),
             s.cached_sidecar.has_curves ? ", fitted curves replayed" : "");
    // A scene held at the print's exposure: rebuild the scene's profile at its t (with the shade's grey) in
    // Setup::prepared_prof before its curves and its CLUT fit are composed into it again.
    if (s.cached_sidecar.print_exposure) {
      const CachedSidecar& cs = s.cached_sidecar;
      if (cs.target_idx < 0 || cs.target_idx >= (int)bundle.targets.size() ||
          !scene_profile_at(bundle, cs.print_exposure->t, s.prepared_prof)) {
        negicc::log_error("The reused scene's profile between the brackets cannot be made\n");
        return 1;
      }
      s.prepared_prof_idx = cs.target_idx;
    }
    if (s.cached_sidecar.has_curves && !s.print_id.empty()) {
      // A print's curves are its own, on its light signal, at the E, g and b they are anchored at.
      const CachedSidecar& cs = s.cached_sidecar;
      set_print_curves(s.print.continuum, cs.curves, cs.curves_e, cs.curves_g, cs.curves_b);
    }
    // A print's CLUT fit, built from its record (the reuse checked that it has one exactly when it runs) and
    // composed into the print's table, as the search composed it.
    if (s.fit_clut_active && s.cached_sidecar.clut_fit_cells && !s.print_id.empty()) {
      const CachedSidecar& cs = s.cached_sidecar;
      negicc::ClutFit m;
      std::vector<float> table = s.print.prof.clut;
      if (cs.clut_fit_mu.size() != (size_t)cs.clut_fit_cells->n * 3 ||
          cs.clut_fit_sigma.size() != cs.clut_fit_mu.size() ||
          !m.build(*cs.clut_fit_cells, cs.clut_fit_mu.data(), cs.clut_fit_sigma.data()) ||
          !negicc::clut_fit_profile_table(m, s.print.prof.data, table) || !set_print_table(s.print, table) ||
          !keep_clut_fit(s, *cs.clut_fit_cells, cs.clut_fit_mu, cs.clut_fit_sigma, 0.0)) {
        negicc::log_error("The reused CLUT fit cannot be built\n");
        return 1;
      }
    }
    if (s.cached_sidecar.has_curves && s.print_id.empty() && s.input_curves_source.empty()) {
      const int tidx = s.cached_sidecar.target_idx;
      if (s.prepared_prof_idx != tidx) {
        s.prepared_prof_idx = tidx;
        s.prepared_prof = bundle.targets[tidx].film_prof;
      }
      s.curves_base_idx = tidx;
      s.curves_base_prof = s.prepared_prof;
      negicc::apply_input_curves(s.prepared_prof, s.cached_sidecar.curves);
      s.input_curves = s.cached_sidecar.curves;
      s.input_curves_source = s.cached_sidecar.curves_source;
    }
    // A scene picture's CLUT fit, built from its record and composed into Setup::prepared_prof for the picture it
    // was composed for (its roll-off and encoding), as the run composed it after its curves.
    if (s.fit_clut_active && s.cached_sidecar.clut_fit_cells && s.print_id.empty()) {
      const CachedSidecar& cs = s.cached_sidecar;
      negicc::ClutFit m;
      if (cs.target_idx < 0 || cs.target_idx >= (int)bundle.targets.size()) {
        negicc::log_error("The reused CLUT fit cannot be built\n");
        return 1;
      }
      if (s.prepared_prof_idx != cs.target_idx) {
        s.prepared_prof_idx = cs.target_idx;
        s.prepared_prof = bundle.targets[cs.target_idx].film_prof;
      }
      if (cs.clut_fit_mu.size() != (size_t)cs.clut_fit_cells->n * 3 ||
          cs.clut_fit_sigma.size() != cs.clut_fit_mu.size() ||
          !negicc::compose_clut_fit(*cs.clut_fit_cells, cs.clut_fit_mu.data(), cs.clut_fit_sigma.data(),
                                    cs.clut_fit_x_hi, cs.clut_fit_encoding, cs.clut_fit_keeps_outside,
                                    s.prepared_prof, m) ||
          !keep_clut_fit(s, *cs.clut_fit_cells, cs.clut_fit_mu, cs.clut_fit_sigma, 0.0)) {
        negicc::log_error("The reused CLUT fit cannot be built\n");
        return 1;
      }
      s.clut_fit_x_hi = cs.clut_fit_x_hi;
      s.clut_fit_encoding = cs.clut_fit_encoding;
      s.clut_fit_keeps_outside = cs.clut_fit_keeps_outside;
    }
    s.fit_curves_active = false;  // the curves (or none) come from the previous run
    s.tone_active = false;        // and so does the tone curve (or none)
    s.replay_source = "knobs";
    if (s.cached_sidecar.has_tone) {
      s.has_tone = true;
      s.tone_curve = s.cached_sidecar.tone_curve;
    }
  } else if (s.use_dino) {
    const negicc::EmbeddedFile* trt = negicc::find_embedded_backbone(true);
    const negicc::EmbeddedFile* onnx = negicc::find_embedded_backbone(false);
    const negicc::EmbeddedFile* backbone = trt ? trt : onnx;
    if (!backbone) {
      // A bundle holds given gains in its search (pinned_search), so they alone do not turn it off. A print and a
      // density output are made by the search and take no given values: they need the backbone.
      negicc::log_error("This neg_process was built without the DINOv3 backbone of the parameter search (make "
                "dinov3_model, or make dinov3_engine for USE_CUDA=1, then rebuild)%s\n",
                !s.print_id.empty() || s.density
                    ? ": a print and a density output are made by the search and need it"
                : s.is_bundle && s.white_light
                    ? "; give --target, -E, --gain_g and --gain_b with --fit_curves off and --tone_stage off to "
                      "convert without it"
                : s.is_bundle
                    ? "; give --target, -E, --gain_g and --gain_b with --tone_stage off to convert without it"
                    : "; give --gain_g or --gain_b to convert without it");
      return 1;
    }
    s.dino_path = std::string("[built-in] ") + backbone->name;
    negicc::log_info("Loading DINOv3 backbone %s (backend: %s)...\n", negicc::control_escaped(s.dino_path).c_str(),
             negicc::control_escaped(o.dino_backend).c_str());
    try {
      s.engine.load_memory(trt ? trt->data : nullptr, trt ? trt->size : 0, onnx ? onnx->data : nullptr,
                           onnx ? onnx->size : 0, o.dino_backend);
      // The file that runs: the .onnx when the engine was not loaded.
      if (trt && std::strcmp(s.engine.backend_used(), "gpu") != 0) {
        s.dino_path = std::string("[built-in] ") + onnx->name;
      }
      // A model's file named by --dino, read whole (an error names the head).
      // A model's file named by --dino, read whole (an error names the head): a regular file read to its end.
      auto read_file = [](const std::string& path, const char* head) {
        if (!negicc::is_regular_file(path))
          throw std::runtime_error(std::string("--dino ") + head + ": " + negicc::control_escaped(path) + " is not a file");
        std::ifstream in(path, std::ios::binary);
        if (!in) throw std::runtime_error(std::string("--dino ") + head + ": cannot read " + negicc::control_escaped(path));
        std::vector<char> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        if (in.bad())
          throw std::runtime_error(std::string("--dino ") + head + ": cannot read all of " + negicc::control_escaped(path));
        return bytes;
      };
      if (!o.dino_adapter.empty()) {
        // The record names the file that ran: adapter.engine behind a TensorRT backbone, adapter.onnx otherwise.
        s.engine.load_adapter_file(o.dino_adapter, 0);  // 0: the program's thread count, as the backbone
        s.head_path[0] = s.engine.adapter_path();
        s.head_fp[0].ok = file_fingerprint(s.head_path[0], s.head_fp[0].size, s.head_fp[0].crc);
      } else {
        std::string adapter_dir;
        const bool using_donor = s.is_bundle && !bundle.donor_bundle_key.empty();
        const std::string profile_name = using_donor          ? bundle.donor_bundle_key
                                         : !o.film_stock.empty() ? o.film_stock
                                         : s.is_bundle        ? bundle.key
                                                              : s.film_prof_arg;
        bool fell_back = false;
        const negicc::EmbeddedFile* a = negicc::find_embedded_adapter(profile_name, adapter_dir, &fell_back);
        if (!a) {
          negicc::log_error("No intent adapter for profile '%s'\n", negicc::control_escaped(profile_name).c_str());
          return 1;
        }
        if (using_donor) {
          negicc::log_info("Intent adapter: using donor %s's adapter (%s) for unprofiled stock %s\n",
                   negicc::control_escaped(bundle.donor_bundle_key).c_str(), adapter_dir.c_str(),
                   negicc::control_escaped(bundle.key).c_str());
        } else if (fell_back) {
          negicc::log_warn("no intent adapter matches profile '%s'; using %s (--dino gives another)\n",
                   negicc::control_escaped(profile_name).c_str(), adapter_dir.c_str());
        }
        // USE_CUDA=1 builds carry the adapter's TensorRT engine beside it (make dinov3_engine).
        const negicc::EmbeddedFile* ae = negicc::find_embedded_file(adapter_dir + "/adapter.engine");
        // 0: the program's thread count, as the backbone.
        s.engine.set_adapter(a->data, a->size, adapter_dir, 0, ae ? ae->data : nullptr, ae ? ae->size : 0);
        // The record names what ran: the engine on the GPU, the .onnx on the CPU.
        const negicc::EmbeddedFile* ran = s.engine.adapter_on_device() ? ae : a;
        s.head_path[0] = std::string("[built-in] ") + ran->name;
        s.head_fp[0] = memory_fingerprint(ran->data, ran->size);
      }
      // The neutral-patch head on the backbone's tokens, for the white-light curve fit's scene-neutral anchors
      // (negicc.h, JointCurveModel::set_scene_neutral): only where the fit runs.
      if (s.fit_curves_active || s.print_fit_curves) {
        std::vector<char> file;
        const void* data = nullptr;
        size_t size = 0;
        std::string name = "[built-in] models/neutral_head/neutral_head.bin";
        if (o.neutral_head_file.empty()) {
          const negicc::EmbeddedFile* f = negicc::find_embedded_file("models/neutral_head/neutral_head.bin");
          if (f) {
            data = f->data;
            size = f->size;
          }
        } else {
          file = read_file(o.neutral_head_file, "neutral");
          data = file.data();
          size = file.size();
          name = o.neutral_head_file;
        }
        if (data && s.engine.needs_adapter()) {
          try {
            s.engine.set_neutral_head(data, size);
          } catch (const std::exception& e) {  // not a neutral head file: say which file
            if (o.neutral_head_file.empty()) throw;
            throw std::runtime_error("--dino neutral: " + negicc::control_escaped(o.neutral_head_file) + ": " + e.what());
          }
          s.neutral_head = name;
          s.head_path[1] = name;
          s.head_fp[1] = memory_fingerprint(data, size);
          negicc::log_info("Neutral head %s\n", negicc::control_escaped(name).c_str());
        }
      }
      // The tone heads read the pooled features and the tokens' spread of one inference (only where the tone stage
      // runs).
      if (s.tone_active && s.engine.needs_adapter()) {
        std::string err;
        if (o.tone_head_file.empty()) {
          const negicc::EmbeddedFile* f = negicc::find_embedded_file("models/tone_head/tone_head.bin");
          if (!f || !s.tone_head.load(f->data, f->size, err)) {
            throw std::runtime_error("the built-in tone heads (models/tone_head/tone_head.bin) " +
                                     (f ? err : std::string("are missing")));
          }
          s.head_path[2] = "[built-in] models/tone_head/tone_head.bin";
          s.head_fp[2] = memory_fingerprint(f->data, f->size);
        } else {
          const std::vector<char> file = read_file(o.tone_head_file, "tone");
          if (!s.tone_head.load(file.data(), file.size(), err))
            throw std::runtime_error("--dino tone: " + negicc::control_escaped(o.tone_head_file) + ": " + err);
          s.head_path[2] = o.tone_head_file;
          s.head_fp[2] = memory_fingerprint(file.data(), file.size());
        }
        s.engine.set_token_spread(true);
        negicc::log_info("Tone heads %s\n", negicc::control_escaped(s.head_path[2]).c_str());
      }
    } catch (const std::exception& e) {
      negicc::log_error("%s\n", negicc::control_escaped(e.what()).c_str());
      return 1;
    }
    negicc::log_info("DINOv3 engine loaded [%s] adapter %s (memory: %.1f MB)\n", s.engine.backend_name(),
           negicc::control_escaped(s.engine.adapter_name()).c_str(), (double)s.engine.memory_bytes() / (1024.0 * 1024.0));
  }
  return 0;
}

// The renderer of the search's passes, where a search runs.
static int prepare_renderer(const Options& o, Setup& s) {
  // --check_renderer checks the bundle search's passes (the scene's or the print's, with the curve fit and the tone
  // plan after it): refused before anything is written where none runs.
  if (o.check_renderer && (!s.bundle_search || !s.replay_source.empty())) {
    negicc::log_error("--check_renderer needs the bundle search to run: not with given values, recorded curves or a recorded "
              "tone curve, or a single ICC profile\n");
    return 1;
  }
  // The search's renderer, made only where a search runs (search_renderer): with --check_renderer the comparison where
  // a device runs this build's kernels (else the pass-through renderer alone), else the GPU's.
  if (s.bundle_search && s.replay_source.empty()) {
    if (o.check_renderer) {
      if (negicc::gpu_device_available()) s.renderer = std::make_unique<negicc::CompareRenderer>();
    } else if (search_runs_on_gpu(o)) {
      s.renderer = std::make_unique<negicc::GpuRenderer>();
    }
  }
  return 0;
}

// --skin: refused before anything is read where the stage cannot run.
static int prepare_skin(const Options& o, const Setup& s) {
  if (!o.skin) return 0;
  if (s.density) {
    negicc::log_error("--skin adjusts a picture's skin; a density output (-P statusm, rp180 or apd) is not a picture\n");
    return 1;
  }
  if (o.colorspace != "srgb" && o.colorspace != "srgb-g10" && o.colorspace != "srgb-linear" &&
      o.colorspace != "clay" && o.colorspace != "large") {
    negicc::log_error("--skin needs -P srgb, srgb-g10, clay or large: it reads the finished picture in one of these "
              "encodings (not an ICC output profile, and not a conversion without -P)\n");
    return 1;
  }
  if (!negicc::find_embedded_backbone(true) && !negicc::find_embedded_backbone(false)) {
    negicc::log_error("--skin finds the skin with the DINOv3 backbone, which this neg_process was built without (make "
              "dinov3_model, or make dinov3_engine for USE_CUDA=1, then rebuild)\n");
    return 1;
  }
  if (!negicc::find_embedded_file(std::string(kSkinAdapterDir) + "/adapter.onnx")) {
    negicc::log_error("--skin runs the backbone with the Portra 400 intent adapter (%s), which this neg_process was built "
              "without\n", kSkinAdapterDir);
    return 1;
  }
  // The stage loads the backbone after the conversion where the search did not load it: a backend it would refuse is
  // refused here.
  if (o.dino_backend != "auto" && o.dino_backend != "cpu" && o.dino_backend != "gpu") {
    negicc::log_error("--dino_backend: '%s' is not auto, cpu or gpu\n", negicc::control_escaped(o.dino_backend).c_str());
    return 1;
  }
  if (o.skin_head_file.empty() && !negicc::find_embedded_file(kSkinHeadFile)) {
    negicc::log_error("--skin needs the skin head (%s), which this neg_process was built without; --dino skin:<file> gives "
              "one\n", kSkinHeadFile);
    return 1;
  }
  // A head given by --dino is read here once, so that a file that is not a skin head stops the run before the
  // conversion it would follow.
  if (!o.skin_head_file.empty()) {
    std::ifstream in(o.skin_head_file, std::ios::binary);
    const std::vector<char> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    negicc::SkinHead head;
    std::string why;
    if (!in || in.bad() || !head.load(bytes.data(), bytes.size(), why) || head.in_dim() != 768) {
      negicc::log_error("--dino skin: %s: %s\n", negicc::control_escaped(o.skin_head_file).c_str(),
                why.empty() ? "cannot be read as a skin head of 768-D tokens" : why.c_str());
      return 1;
    }
  }
  return 0;
}

int prepare(const Options& o, Setup& s) {
  if (o.check_renderer) negicc::cpu_pass_hook = negicc::audit_cpu_pass;
  if (!o.flat.empty()) {
    std::string err;
    s.flat_field = negicc::read_flat_field(o.flat, s.flat_measured, err);
    if (!s.flat_field) {
      negicc::log_error("%s\n", negicc::control_escaped(err).c_str());
      return 1;
    }
    if (const auto& m = s.flat_measured) {
      negicc::log_info("Flat field measured from %s: gate x %d-%d, y %d-%d (half-size px), measured x %d-%d, y %d-%d; centre "
               "R=%.0f G=%.0f B=%.0f (%.0f%% of the clip at the brightest); vignetting %.2f EV; roughness %.2f%%\n",
               negicc::control_escaped(o.flat).c_str(), m->gate_x0, m->gate_x1, m->gate_y0, m->gate_y1, m->interior_x0,
               m->interior_x1, m->interior_y0, m->interior_y1, m->centre_level[0], m->centre_level[1],
               m->centre_level[2],
               100.0 * std::max({m->centre_level[0], m->centre_level[1], m->centre_level[2]}) / m->clip_level,
               m->vignetting_ev, 100.0 * m->roughness);
      if (m->clipped_fraction > 0)
        negicc::log_warn("The flat field image clips in %.2f%% of a block's samples: expose it darker\n",
                 100.0 * m->clipped_fraction);
    }
  }

  if (int rc = prepare_profile(o, s)) return rc;
  if (int rc = prepare_light(o, s)) return rc;
  if (int rc = prepare_density(o, s)) return rc;
  if (int rc = prepare_skin(o, s)) return rc;
  if (int rc = prepare_print(o, s)) return rc;
  if (int rc = prepare_crosstalk(o, s)) return rc;
  if (int rc = plan_search(o, s)) return rc;
  if (int rc = prepare_replay(o, s)) return rc;
  if (int rc = load_search_networks(o, s)) return rc;
  if (int rc = prepare_renderer(o, s)) return rc;
  return 0;
}

// ---- finish_search_passes: after the search's last pass -------------------------------------------------------------

int finish_search_passes(const Options& o, Setup& s) {
  if (auto* g = dynamic_cast<negicc::GpuRenderer*>(s.renderer.get())) {
    if (g->binds + g->renders + g->clips > 0) {
      negicc::log_info("GPU renderer: %ld binds, %ld renders and %ld clip passes on the device\n", g->binds, g->renders,
               g->clips);
    }
    g->release_frame();
  }
  if (auto* cmp = dynamic_cast<negicc::CompareRenderer*>(s.renderer.get())) {
    negicc::log_info("Renderer comparison, GPU against CPU: %s\n", cmp->summary().c_str());
    cmp->gpu.release_frame();
    if (!cmp->within_tolerance()) {
      negicc::log_error("Renderer comparison: a GPU pass is outside the tolerance (a render's mean change in L* or a zone "
                "mean %g, a share or a histogram bin %g %%, a median %g L*), a value is not finite, or no pass ran; "
                "nothing is written\n", negicc::CompareRenderer::kCompareMeanDL, negicc::CompareRenderer::kCompareShare,
                negicc::CompareRenderer::kCompareMedianL);
      return 1;
    }
  }
  if (o.check_renderer) {
    const negicc::PassAudit& pa = negicc::pass_audit();
    negicc::log_info("Renderer check: %ld binds, %ld previews and %ld clip passes through the renderer; %ld passes of the "
             "search outside it\n", pa.binds, pa.renders, pa.clips, pa.outside);
    if (pa.outside > 0) {
      negicc::log_error("Renderer check: %ld passes of the search ran outside the renderer\n", pa.outside);
      return 1;
    }
    if (pa.binds + pa.renders + pa.clips == 0) {
      negicc::log_error("Renderer check: no pass of the search ran, so nothing was checked\n");
      return 1;
    }
    if (!dynamic_cast<negicc::CompareRenderer*>(s.renderer.get()))
      negicc::log_info("Renderer check: no CUDA device that runs this build's GPU passes, so none was compared with the GPU\n");
  }
  return 0;
}

