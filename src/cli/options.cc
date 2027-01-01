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

// neg_process's command line (options.h): the option table, parse_options with its checks of each group of options,
// and result_args, the normalised form of a run's arguments.

#include "cli/options.h"

#include <stdio.h>
#include <stdlib.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <sstream>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "argparse/argparse.hpp"
#include "common.h"
#include "profiles/embedded_data.h"
#include "libraw/libraw.h"
#include "output/sidecar.h"

#if !(LIBRAW_COMPILE_CHECK_VERSION_NOTLESS(0, 21))
#error This code requires LibRaw 0.21+ (vendored in 3rd_party/libraw)
#endif

// ====================================================================================================================
// Options: code
// The command line, parsed and checked (parse_options).
// ====================================================================================================================

// Four files of a 4-shot pixel shift: distinct, one group of four in shot order by the camera's group tags or, without
// them, by their file counters. False with the error reported otherwise.
static bool check_pixel_shift_files(const std::vector<std::string>& files) {
  for (size_t i = 0; i < 4; ++i) {
    for (size_t j = i + 1; j < 4; ++j) {
      std::error_code ec;
      if (files[i] == files[j] ||
          (std::filesystem::exists(files[i], ec) && std::filesystem::exists(files[j], ec) &&
           std::filesystem::equivalent(files[i], files[j], ec))) {
        negicc::log_error("4-shot pixel shift requires 4 distinct RAW files (duplicate: %s)\n",
                negicc::control_escaped(files[i]).c_str());
        return false;
      }
    }
  }
  // The camera's group tags decide when the files carry them: one group of four, in shot order. Without tags the
  // file counters must increase from frame to frame, modulo the counter's wrap (DCF numbers files 0001-9999, so a
  // Sony DSC09999 is followed by DSC00001): each step forward, by less than half the counter's range.
  negicc::PixelShiftTags group_tags[4];
  for (size_t i = 0; i < 4; ++i) {
    LibRaw probe;
    if (probe.open_file(files[i].c_str()) != LIBRAW_SUCCESS) continue;  // the load reports it
    const auto& sony = probe.imgdata.makernotes.sony;
    group_tags[i].group_id = sony.PixelShiftGroupID;
    group_tags[i].shots_in_group = sony.nShotsInPixelShiftGroup;
    group_tags[i].num_in_group = sony.numInPixelShiftGroup;
  }
  std::string group_err;
  const negicc::PixelShiftGroupCheck group = negicc::check_pixel_shift_group(group_tags, group_err);
  if (group == negicc::PixelShiftGroupCheck::kBad) {
    negicc::log_error("%s\n", group_err.c_str());
    return false;
  }
  int trailing_idx[4] = {-1, -1, -1, -1};
  int idx_mod = 1;
  bool all_have_idx = group == negicc::PixelShiftGroupCheck::kNoTags;
  for (size_t i = 0; all_have_idx && i < 4; ++i) {
    const std::string stem = std::filesystem::path(files[i]).stem().string();
    size_t p = stem.size();
    while (p > 0 && std::isdigit((unsigned char)stem[p - 1])) --p;
    if (p == stem.size() || stem.size() - p > 6) {
      all_have_idx = false;
      break;
    }
    trailing_idx[i] = std::stoi(stem.substr(p));
    int mod = 1;
    for (size_t d = p; d < stem.size() && mod < 10000; ++d) mod *= 10;
    idx_mod = std::max(idx_mod, mod);
  }
  bool in_order = true;
  for (int i = 0; all_have_idx && i < 3; ++i) {
    const int step = ((trailing_idx[i + 1] - trailing_idx[i]) % idx_mod + idx_mod) % idx_mod;
    if (step == 0 || 2 * step >= idx_mod) in_order = false;
  }
  if (all_have_idx && !in_order) {
    negicc::log_error("4-shot pixel shift files are out of frame order\n");
    return false;
  }
  return true;
}

// --roi: 'auto [h|v]', or x y w h [rot_cw [hflip [vflip]]]. False with the error reported.
// The items of a comma-separated value, empty ones included ("1,,2" has three).
static std::vector<std::string> split_csv(const std::string& v) {
  std::vector<std::string> items;
  for (size_t p0 = 0;;) {
    const size_t p1 = v.find(',', p0);
    items.push_back(v.substr(p0, p1 == std::string::npos ? std::string::npos : p1 - p0));
    if (p1 == std::string::npos) return items;
    p0 = p1 + 1;
  }
}

// One item of a recorded-numbers value: the whole item a finite number (strtof for float, strtod for double).
template <typename T>
static bool parse_number(const std::string& item, T& x) {
  char* end = nullptr;
  if constexpr (std::is_same_v<T, float>) x = std::strtof(item.c_str(), &end);
  else x = std::strtod(item.c_str(), &end);
  return !item.empty() && end && *end == '\0' && std::isfinite(x);
}

// One integer item: the whole token a decimal integer in int's range.
static bool parse_int(const std::string& item, int& x) {
  char* end = nullptr;
  errno = 0;
  const long v = std::strtol(item.c_str(), &end, 10);
  if (item.empty() || !end || *end != '\0' || errno == ERANGE || v < INT_MIN || v > INT_MAX) return false;
  x = (int)v;
  return true;
}

static bool parse_roi(const std::vector<std::string>& roi_tokens, Options& o) {
  if (roi_tokens.empty()) {
    negicc::log_error("--roi requires arguments\n");
    return false;
  }
  if (roi_tokens[0] == "auto") {
    o.roi_auto = true;
    if (roi_tokens.size() > 1) {
      if (roi_tokens[1] == "h" || roi_tokens[1] == "H") {
        o.roi_axis_hint = 'h';
      } else if (roi_tokens[1] == "v" || roi_tokens[1] == "V") {
        o.roi_axis_hint = 'v';
      } else {
        negicc::log_error("Invalid --roi auto axis hint '%s' (must be 'h' or 'v')\n", negicc::control_escaped(roi_tokens[1]).c_str());
        return false;
      }
    }
    if (roi_tokens.size() > 2) {
      negicc::log_error("Too many arguments for --roi auto\n");
      return false;
    }
    return true;
  }
  if (roi_tokens.size() < 4) {
    negicc::log_error("--roi requires at least 4 arguments: x y w h [rot_cw [hflip [vflip]]]\n");
    return false;
  }
  // Each value a whole integer ("100.5" and "100px" are refused), and the flips 0 or 1.
  int v[7] = {0, 0, 0, 0, 0, 0, 0};
  for (size_t i = 0; i < roi_tokens.size() && i < 7; ++i) {
    if (!parse_int(roi_tokens[i], v[i])) {
      negicc::log_error("Invalid --roi value '%s': each must be an integer\n", negicc::control_escaped(roi_tokens[i]).c_str());
      return false;
    }
    if (i >= 5 && v[i] != 0 && v[i] != 1) {
      negicc::log_error("Invalid --roi %s '%s': it must be 0 or 1\n", i == 5 ? "hflip" : "vflip",
                negicc::control_escaped(roi_tokens[i]).c_str());
      return false;
    }
  }
  for (int i = 0; i < 4; ++i) o.roi[i] = v[i];
  if (roi_tokens.size() >= 5) o.rot_cw = v[4];
  if (roi_tokens.size() >= 6) o.hflip = v[5] != 0;
  if (roi_tokens.size() >= 7) o.vflip = v[6] != 0;
  o.has_roi = true;
  if (o.roi[0] < 0 || o.roi[1] < 0 || o.roi[2] <= 0 || o.roi[3] <= 0) {
    negicc::log_error("Invalid --roi [%d, %d, %d, %d]: x and y must be >= 0 and w and h must be > 0\n",
            o.roi[0], o.roi[1], o.roi[2], o.roi[3]);
    return false;
  }
  return true;
}

// --------------------------------------------------------------------------------------------------------------------
// The option table
// Every option of neg_process, once: add_option registers it with the parser (--help lists the options in the table's
// order, with their help, value counts and defaults), and result_args reads the same names and value counts, so the
// arguments a sidecar is matched by cannot drift from the ones the parser takes. The inputs (raw_files) are the
// parser's one positional argument, registered after the table.
// --------------------------------------------------------------------------------------------------------------------

namespace {

// What an option takes, which is also how result_args reads its values: a flag none, kInt, kFloat and kString one,
// kFloats nargs_min to nargs_max numbers (as many as given when the two differ), kStrings --roi's x y w h [rot_cw
// [hflip [vflip]]] or auto [h|v] (only --roi is kStrings).
enum class OptionType { kFlag, kInt, kFloat, kFloats, kString, kStrings };

// An option's names: one, or two in the order the parser takes them and --help lists them (a short and a long name, or
// a long name and its alias).
struct OptionNames {
  const char* first;
  const char* second = nullptr;
};

struct OptionSpec {
  OptionNames names;
  OptionType type = OptionType::kString;
  size_t nargs_min = 0, nargs_max = 0;      // kFloats and kStrings: the parser's nargs
  int int_default = 0;                      // kInt
  float float_default = 0.0f;               // kFloat
  std::vector<float> floats_default;        // kFloats
  const char* string_default = nullptr;     // kString: nullptr for none
  const char* help = "";
  std::string (*help_more)() = nullptr;     // text appended to help when the parser is made (--print's settings)
  bool required = false;                    // the parser requires it
  bool append = false;                      // given more than once, the parser keeps every value
  bool in_result = true;                    // false: the output, the knobs and the development aids, which leave the
                                            // result as it is (result_args leaves them out)
  int key = -1;                             // the name result_args groups the option under, names.second (1) or
                                            // names.first (0); -1: its long name

  OptionSpec help_tail(std::string (*more)()) const { OptionSpec s = *this; s.help_more = more; return s; }
  OptionSpec required_value() const { OptionSpec s = *this; s.required = true; return s; }
  OptionSpec repeatable() const { OptionSpec s = *this; s.append = true; return s; }
  OptionSpec not_in_result() const { OptionSpec s = *this; s.in_result = false; return s; }
  OptionSpec grouped_under(int name) const { OptionSpec s = *this; s.key = name; return s; }

  // The name result_args groups the option under (-E and --exposure_comp alike are --exposure_comp).
  const char* result_name() const {
    if (key >= 0) return key == 0 ? names.first : names.second;
    return names.second && names.first[1] != '-' ? names.second : names.first;
  }
  bool named(const std::string& flag) const {
    return flag == names.first || (names.second && flag == names.second);
  }
};

}  // namespace

static OptionSpec flag_option(OptionNames names, const char* help) {
  OptionSpec s;
  s.names = names;
  s.type = OptionType::kFlag;
  s.help = help;
  return s;
}

static OptionSpec int_option(OptionNames names, int def, const char* help) {
  OptionSpec s;
  s.names = names;
  s.type = OptionType::kInt;
  s.int_default = def;
  s.help = help;
  return s;
}

static OptionSpec float_option(OptionNames names, float def, const char* help) {
  OptionSpec s;
  s.names = names;
  s.type = OptionType::kFloat;
  s.float_default = def;
  s.help = help;
  return s;
}

static OptionSpec floats_option(OptionNames names, size_t nargs_min, size_t nargs_max, std::vector<float> def,
                                const char* help) {
  OptionSpec s;
  s.names = names;
  s.type = OptionType::kFloats;
  s.nargs_min = nargs_min;
  s.nargs_max = nargs_max;
  s.floats_default = std::move(def);
  s.help = help;
  return s;
}

static OptionSpec string_option(OptionNames names, const char* help) {
  OptionSpec s;
  s.names = names;
  s.type = OptionType::kString;
  s.help = help;
  return s;
}

static OptionSpec string_option(OptionNames names, const char* def, const char* help) {
  OptionSpec s = string_option(names, help);
  s.string_default = def;
  return s;
}

static OptionSpec strings_option(OptionNames names, size_t nargs_min, size_t nargs_max, const char* help) {
  OptionSpec s;
  s.names = names;
  s.type = OptionType::kStrings;
  s.nargs_min = nargs_min;
  s.nargs_max = nargs_max;
  s.help = help;
  return s;
}

// The options, in --help's order.
static const std::vector<OptionSpec>& option_specs() {
  static const std::vector<OptionSpec> specs = {
      flag_option({"-C", "--no_crop"},
          "No cropping according to aspect ratio in RAW file."),
      int_option({"-q", "--quality"}, -1,
          "De-bayer quality (-1 for auto: grain-aware if Sony CFA camera-RGB, else AHD 3; >=0 passes qual to LibRaw, "
          "e.g. 0 for bilinear, 4 for DCB, 12 for AAHD)."),
      floats_option({"-r", "--r_coeff"}, 3, 3, {1, 0, 0},
          "R (corrected) value is dot product of the vector r1 r2 r3, three separate numbers (-r 1 0 0), and "
          "'R G B' values from linear RAW. "
          "Defaults to the profile bundle's crosstalk correction when the scan states a camera model the bundle lists "
          "(a rec2020_linear bundle takes none, and a scan stating another model or none defaults to the identity)."),
      floats_option({"-g", "--g_coeff"}, 3, 3, {0, 1, 0},
          "G (corrected) value is dot product of the vector g1 g2 g3, three separate numbers (-g 0 1 0), and "
          "'R G B' values from linear RAW. "
          "Defaults to the profile bundle's crosstalk correction when the scan states a camera model the bundle lists "
          "(a rec2020_linear bundle takes none, and a scan stating another model or none defaults to the identity)."),
      floats_option({"-b", "--b_coeff"}, 3, 3, {0, 0, 1},
          "B (corrected) value is dot product of the vector b1 b2 b3, three separate numbers (-b 0 0 1), and "
          "'R G B' values from linear RAW. "
          "Defaults to the profile bundle's crosstalk correction when the scan states a camera model the bundle lists "
          "(a rec2020_linear bundle takes none, and a scan stating another model or none defaults to the identity)."),
      float_option({"-E", "--exposure_comp"}, 1.0f,
          "Exposure. With a bundle, E as the parameter search gives it (the sidecar's "
          "cli_equivalent: auto.e, the search's own; with fitted curves, input_curves.remeter.e, re-metered on the "
          "combined profile; after the knobs, knobs.egb.e): "
          "relative to the bracket, the film base and the scan's exposure; with an ICC profile, a multiplier of the "
          "corrected RGB. Given with a bundle (either light), the bundle search holds it and solves the rest (the "
          "bracket unless --target gives it, the gains unless given), and the curve fit (white light) and the tone "
          "stage run on the result as after an unpinned search, without re-metering E. Given with an ICC profile, "
          "the single-bracket solver keeps it and solves only the gains; not given there, 1. --brightness moves the "
          "result, a given E too. With a picture output it sets the scene picture and needs --scene (the default is "
          "the print)."),
      flag_option({"--no-metadata"},
          "Disable automatic JSON metadata sidecar generation."),
      float_option({"--gain_g"}, 1.0f,
          "Gain of the G channel relative to R (with a bundle, 1 renders the film base neutral). Defaults to 1.0. "
          "Given with a bundle (either light), the bundle search and, on white light, the curve fit hold it and solve "
          "the rest; with -E, --target and --gain_b given too there is nothing to search, and the search runs only for "
          "the curve fit (white light) and the tone stage (--tone_stage off, with --fit_curves off on white light, "
          "converts with the given values alone). Given with an ICC profile, it turns the "
          "parameter search off. --tint and --warmth move the result, a given gain too. With a picture output it sets "
          "the scene picture and needs --scene (the default is the print)."),
      float_option({"--gain_b"}, 1.0f,
          "Gain of the B channel relative to R (with a bundle, 1 renders the film base "
          "neutral). Defaults to 1.0. Given, as --gain_g."),
      float_option({"--brightness"}, 0.0f,
          "Brightness offset after the parameter search and the curve fit, in stops of the reference grey's "
          "luminance. It moves the result, whether searched or given (-E sets what it starts "
          "from, not the final exposure). It is applied after Auto and the tone curve are fixed: the curve is the one "
          "the conversion without the knobs keeps, applied on top unchanged, so raising brightness can clip highlights "
          "the curve lifts (on 198 test frames, +0.5 put 16 over half a percent of the frame at white, the worst "
          "14.5 %); on a print (--print) it "
          "moves the print's mid grey A while E is held (a density output takes it only with --print, for its CLFs). "
          "On a scene held at the print's exposure (--scene with no given values), on either light, it sets the E the "
          "scene is held at, g and b are searched again there, and the curve fit and the CLUT fit, where they run "
          "(white light by default), are made again on that result, since the balance the search and the fits find "
          "depends on that exposure; --tint and --warmth then move that result, and such a run always searches. "
          "Otherwise it "
          "reuses the Auto or DINOv3 result in <output>.json when this build wrote it from the same input files (size "
          "and CRC-32) and the same arguments apart from -o and the knobs, and searches again when there is "
          "none.").not_in_result(),
      float_option({"--tint"}, 0.0f,
          "Tint offset after the parameter search, in CIELAB a* units of the reference grey (negative: green, "
          "positive: magenta). Applied after Auto and the tone curve are fixed, as --brightness. Reuses <output>.json "
          "when it matches.").not_in_result(),
      float_option({"--warmth"}, 0.0f,
          "Warmth offset after the parameter search, in CIELAB b* units of the reference grey (negative: blue, "
          "positive: yellow). Applied after Auto and the tone curve are fixed, as --brightness. Reuses <output>.json "
          "when it matches.").not_in_result(),
      // A bundle conversion reads the film base from the scan (negicc.h: the rebate, else the thinnest film),
      // as the companion application's Auto does, or from a capture of unexposed film (--film_base, below; the film
      // base part of negicc.h).
      string_option({"--film_stock"},
          "Film stock: a profiled built-in bundle (ektar100, portra160 or portra400), a built-in datasheet colour "
          "negative stock (--list_profiles lists them), a spektrafilm colour negative JSON file path, or c41 "
          "(generic_c41) for the no-JSON generic C-41 baseline. Datasheet stocks, JSON files, and c41 synthesise "
          "grey-balance curves from the spectral film model at runtime for print emulation only (--scene, --target, "
          "and standard density exports are refused). Without --film_stock (-p with an ICC profile or a bundle whose "
          "name names no stock with an adapter), the parameter search falls back to the portra400 intent adapter."),
      string_option({"--material"}, "c41",
          "What the input is: c41 (default), a scan of a colour negative developed in C-41, read above its film base "
          "and converted through the profile bundle of --film_stock; or virtual, a photograph of a scene (one camera "
          "RAW), exposed on --film_stock's film as a virtual negative and printed on --print's material (the default "
          "print without it). The scene's exposure is the camera's: the level its own JPEG inside the RAW shows as "
          "mid grey goes on the film's mid grey (3.71 stops below the sensor's clip where the RAW holds no JPEG), and "
          "the print is exposed so that this grey shows at L* 50. Nothing is searched. virtual takes --film_stock "
          "(a stock whose bundle holds the film's response to a scene: portra400, portra160, ektar100), --print, "
          "-P srgb (default), srgb-g10, clay or large, --film_exposure, --quality, --no-metadata and -o; "
          "every option "
          "of a scan (the light, the film base, the crop, the search's and the fits') is refused. Grain, halation "
          "and glare are not modelled."),
      float_option({"--film_exposure"}, 0.0f,
          "With --material virtual: the stops the film is exposed over (above 0) or under (below 0) the camera's "
          "exposure, -5 to 5. The print is exposed for it, so mid grey stays at L* 50; what changes is where the "
          "scene falls on the film's curves. Defaults to 0."),
      string_option({"--light_source"},
          "Scanning light of the built-in profile bundle: tri (narrowband red, green and blue LED; sensor RGB and its "
          "crosstalk correction) or d65 (white; LibRaw's white-light decode to linear Rec.2020). Required for a RAW; "
          "otherwise it follows the input: d65 for a linear DNG or a JPEG, tri for three captures. A TIFF takes "
          "either: with d65 (the default) it is converted to linear Rec.2020 through its embedded ICC profile or "
          "--input_profile (untagged 8-bit files default to sRGB; untagged 16-bit TIFFs require --input_profile); "
          "with tri it is linear camera or scanner RGB under an RGB LED light "
          "(black subtracted, no white balance or colour matrix; uses the bundle's crosstalk correction only when the "
          "TIFF states a camera model the bundle lists, otherwise the identity). "
          "tri takes the scan's own RGB light when it is not the light the profile set was made on, as settings "
          "after it: --light_source tri,<key>=<value>,... with light=<name> (a light built in), r_nm=, g_nm= and "
          "b_nm= (an LED's peak wavelength in nm) and r_width=, g_width= and b_width= (its width at half "
          "maximum in nm). What is not given is the named light's, else the profile set's own LED's: tri,r_nm=660 "
          "moves the red LED alone, tri,light=scanlight,r_nm=660 a scanlight's. The film's dyes absorb differently at "
          "other wavelengths, so another light reads other densities of the same film: the scan's are converted to "
          "those the profile's light reads, by the bundle's film model, before anything else reads the scan "
          "(DESIGN.md 2.6). It needs a TriLED profile bundle with a film model (with -p such a bundle, "
          "--light_source tri,... is taken without --film_stock). The crosstalk correction is the camera's under "
          "that light: three captures, one per LED, need none, and a single capture takes -r, -g and -b measured "
          "under it. The lights built in: ").help_tail(negicc::tri_light_names),
      string_option({"--input_profile"},
          "Input colour profile for an untagged RGB TIFF or JPEG under white light (--light_source d65): srgb, "
          "srgb-g10 (alias srgb-linear), rec2020 (ITU-R BT.2020), rec2020-g10 (alias rec2020-linear), clay, large, "
          "or a path to an RGB ICC profile file. Required for an untagged 16-bit RGB TIFF under d65 (untagged 8-bit "
          "TIFFs and JPEGs default to sRGB). Refused if the file already carries an embedded ICC profile, or with "
          "--light_source tri, a RAW, a linear DNG, or three captures."),
      string_option({"-p", "--film_profile"},
          "Profile in place of the built-in bundle: a profile bundle JSON with its ICC profiles inside (base64), or "
          "a split bundle's directory (a bundle.json with its ICC profiles beside it, as in profiles/), or a single "
          "ICC profile that applies to the corrected RGB values (for research)."),
      string_option({"-P", "--colorspace"},
          "srgb, srgb-g10 or [ICC profile path]: the corrected RGB is converted using this as the output profile "
          "(an RGB profile). "
          "clay: the -P srgb picture, with every decision made on the sRGB render (the search, the curve fit, the "
          "tone stage, the shadow alternative), converted to ClayRGB (Elle Stone's ClayRGB-elle-V2-g22 profile, D65, "
          "gamma 563/256, embedded) without the sRGB gamut's clamp at 0, so the colours sRGB cannot hold are kept. "
          "large: the same, converted to LargeRGB / ROMM RGB (Elle Stone's LargeRGB-elle-V2-g18 profile, D50, gamma "
          "461/256, embedded). "
          "statusm, rp180 or apd: the output is the negative's density above the film base (Status M, SMPTE RP 180 "
          "printing density, or Academy Printing Density), not a picture; -o's extension picks the file: .dpx (10 "
          "bits; rp180 gives a Cineon file, apd ADX10) or .tif/.tiff (16 bits; apd gives ADX16). apd is written "
          "with the channel factors of SMPTE ST 2065-3. Density takes a "
          "bundle whose density matrices were built in, TriLED or white light. It refuses --target, -E, --gain_g, "
          "--gain_b, recorded --fit_curves curves and a --tone_stage other than auto; --brightness, --tint and "
          "--warmth are refused too, except with --print, where they change no density but move the print's "
          "search, and so its CLF (they need the bundle's grey_balance_curves). The colour balance the search "
          "finds is recorded in the file, not applied. "
          "On white light without --print the curve fit runs (--fit_curves off turns it off); it changes no pixel "
          "and gives the file's suggested balance. With --print on white light the print searched for the CLF fits "
          "its own green and blue curves instead (--fit_curves off: none), and the CLF carries them. On a TriLED "
          "bundle no fit runs, and a --fit_curves other than auto is refused."),
      string_option({"--print"},
          "Print the frame on a print material: one built in, or the path of a spektrafilm print profile (a .json "
          "file), with its settings: --print <material>,<key>=<value>,... With -P srgb (or another picture output: "
          "srgb-g10, clay, large, an ICC profile) the output is the print, and without --print and --scene it is the "
          "print on kodak_portra_endura (Kodak Portra Endura), the default, as --print kodak_portra_endura gives it "
          "(the sidecar's cli_equivalent names it); a profile that cannot print (an ICC profile, a bundle without "
          "grey_balance_curves) writes the scene picture then, with a warning. Auto searches "
          "the print itself (its mid grey A as a continuous printing exposure, E held, then g and b; DESIGN.md, \"The "
          "print's search\") and the conversion renders it there; a print is made by its own search, so --target, -E, "
          "--gain_g and --gain_b are refused with it, and re-running reproduces it. It needs the bundle's "
          "grey_balance_curves. With a density "
          "output (-P statusm, rp180 or apd) the density file is written, and beside it a CLF that renders it as "
          "that print, as sRGB (<output>.clf): one print per density file. "
          "The print is searched as for a picture output, and the CLF "
          "carries that print's A, g and b. On a white-light bundle the print fits its own green and blue curves "
          "after its search (--fit_curves auto or on; off: none; DESIGN.md 5.5), on its own render, jointly with its "
          "g and b, then re-meters A, on every material, SP-3000 looks included. Give --print once. "
          "Without a name, --print lists the print materials built in and their keys. ").help_tail(negicc::print_settings_help)
          .repeatable(),
      flag_option({"--scene"},
          "The scene picture in place of the print a picture output (-P srgb, srgb-g10, clay, large, an ICC profile) "
          "makes by default: the brackets' chart profiles render the scene, with the scene's search, curve fit and "
          "tone stage. The scene takes its exposure from the default print's own search on the frame (no print is "
          "made) and searches its own balance there, unless --target, -E, --gain_g or --gain_b gives a setting or "
          "the profile cannot print. The options of the scene picture alone (--target, -E, --gain_g, "
          "--gain_b, recorded --fit_curves curves, a --tone_stage other than auto) need it with a picture output. "
          "Not with --print. A density output (-P statusm, rp180, apd) and no -P take it and are unchanged: they make "
          "no print without --print."),
      strings_option({"--roi"}, 1, 7,
          "ROI crop in sensor coordinates: x y w h [rot_cw [hflip [vflip]]], or 'auto [h|v]'. 'auto' reads the film "
          "base around a negative's frame; a positive (slide) scan has none, so it usually falls back to the full "
          "visible frame (geometry.roi_source auto_fallback)."),
      string_option({"--film_format"}, "35mm",
          "Film format: 35mm, 645, 6x6, 6x7, 6x9, or auto (the frame detector tries every format). With --roi auto it "
          "is the frame to find (default 35mm); with a given frame, when given, it is the frame the film base is read "
          "around (the rebate; default: every format). The sidecar's cli_equivalent gives the format the "
          "film base was read with whenever its detection used one, given or --roi auto's 35mm, as it gives the frame, "
          "so that its explicit --roi reads the same base."),
      int_option({"--rot", "--rot_cw"}, 0,
          "Clockwise rotation in degrees (0, 90, 180, 270).").grouped_under(1),
      flag_option({"--hflip"},
          "Horizontal flip."),
      flag_option({"--vflip"},
          "Vertical flip."),
      string_option({"-o", "--output"},
          "Output file location. <output>.json is written beside it (and <output>.clf with a density print); none "
          "of the three may be a file this run reads (an input, the film base capture, the flat field, a profile, "
          "a print file, a model, the mask given back): such an -o is refused.").required_value().not_in_result(),
      string_option({"--dino"},
          "Models in place of the built-in ones, as a comma-separated list of <head>:<path> entries, head one of "
          "intent (the intent adapter: adapter.onnx or a directory holding it), neutral (a neutral_head.bin), tone "
          "(a tone_head.bin) or skin (a skin_head.bin, read with --skin and refused without it); an entry without a "
          "head is the intent adapter. Heads not named stay built in. Paths cannot contain commas; everything after "
          "the head's colon is the path."),
      string_option({"--skin"},
          "Adjusts the picture's skin and nothing else, as a comma-separated list of settings: lightness=<stops> (-2 "
          "to 2; a lift rolls off toward white, so it clips nothing), saturation=<x> (-1 to 1: the change of chroma, "
          "0.3 is 30 % more), hue=<degrees> (-20 to 20 of CIELAB hue: plus toward yellow, minus toward pink), "
          "portra[=<strength>] (moves the skin's hue and chroma toward the skin of the Portra 400 lab scans the "
          "intent adapter learned; strength 0 to 1, 1 when not given; its moves add to saturation and hue), "
          "mask_out=<file> (also writes the mask to that file, a .tif or a .jpg, as a green overlay on the picture "
          "before the move, 2048 pixels on its long side) and mask_in=<file> (reads such an overlay back with "
          "corrections painted on it: green where skin was missed, which is then trimmed to the colours of the skin "
          "there, so a rough fill is enough; red where the mask is wrong. The overlay written after corrections "
          "holds them, so they add up over several rounds. It must be of this picture as it is converted now; a "
          "TIFF or a JPEG of any size). Paths cannot contain commas. The skin is found on the finished picture by "
          "the DINOv3 backbone with the skin "
          "head, per 16-pixel cell, and trimmed to the picture's own skin colours, so a wall or sand of skin's colour "
          "stays as it is; a picture in which no skin is found is written unchanged, with a warning. It runs after "
          "the conversion and the tone stage on any picture with -P srgb, srgb-g10, clay or large, a print or a scene, "
          "on white light and TriLED alike, and leaves every pixel outside the mask as the conversion made it. Not "
          "with a density output or an ICC output profile. The skin head built in is a first one, trained on "
          "digital photographs and checked on one film frame (models/skin_head/README.md).").not_in_result(),
      flag_option({"--list_profiles"},
          "List the film stocks and light sources of the built-in profile bundles and exit."),
      string_option({"--tone_stage"}, "auto",
          "auto (default), on, off, highlights_first, least_total, or a recorded curve: "
          "curve:black,white,gamma,contrast. auto: the tone stage "
          "runs on every bundle conversion with -P srgb, clay or large that is not a print, on white-light and TriLED "
          "bundles alike, "
          "whether or not the curve fit runs and with or without given --target, -E and gains (with all four given "
          "the search runs for it), and nowhere else (another or no -P, a print, a single ICC profile), so it can be "
          "passed for every scan. on: the same, and an error where it does not "
          "apply. off: no tone stage. The stage: tone heads on DINOv3 features of the final render's preview "
          "predict the frame's shadow level, highlight level and tonal range as a lab scan would have them, and one "
          "monotone L* curve, applied in the conversion itself, moves the image all the way to the predicted shadow "
          "level and half way to the highlight level and range, holding the mid-tones and each colour's a* and b*. "
          "Where the moves would clip either end beyond 0.5 % of the inner crop more than before the stage, they are "
          "scaled down; where no scaling keeps both ends, auto and on keep the shadow lift (the highlights clip), "
          "highlights_first keeps the highlights (the shadow lift is scaled down until they hold), and least_total "
          "keeps the curve that clips least at both ends together. highlights_first and least_total otherwise run as "
          "auto. "
          "A recorded curve (a sidecar's cli_equivalent) is replayed with --target, -E, --gain_g and --gain_b, "
          "without searching or predicting; one outside the stage's limits (black -15 to 15, white 80 to 110, gamma "
          "0.7 to 1.45, contrast 0.7 to 1.5) is refused. With a picture output, a value other than auto sets the scene "
          "picture and needs --scene (the default is the print, whose tone is the material's)."),
      string_option({"--dino_backend"}, "auto",
          "DINOv3 inference backend: auto (the default), cpu, or gpu (USE_CUDA=1 builds). cpu keeps everything on "
          "the CPU: the network, the search's passes over the frame, and the full-size debayer, pixel-shift merge "
          "and conversion, which a USE_CUDA=1 build otherwise runs on a CUDA device that runs its kernels (see "
          "CUDA_ARCH in the README's build section). On the device a value of the exported picture can differ from "
          "the CPU's by one 16-bit code."),
      flag_option({"--check_renderer"},
          "Check aid (the renderer interface, negicc.h PreviewRenderer): run the bundle search, the "
          "print's search, the curve fit and the tone plan through a renderer that runs each pass on the CPU and "
          "counts it, count every pass of theirs that runs outside it, and print both; exit 1 when one does, or when "
          "no pass ran. On a USE_CUDA=1 build with a CUDA device that runs its kernels, each pass also runs on the GPU "
          "from the same inputs (the search reading the CPU's) and the two are compared: exit 1 when a render's mean "
          "change in L* per pixel or a zone mean exceeds 0.05, a clip share or a histogram bin 0.01 % of the crop, or "
          "a median L* one bin, or a value is not finite. Either failure stops before anything is written. The output "
          "is the CPU's and must equal a conversion whose passes run on the CPU, bit for bit: compare the two outputs "
          "yourself (cmp).").not_in_result(),
      string_option({"--probe_intent"}, "",
          "Measurement aid (for tools that study the search): write what the intent network predicts from chosen "
          "renders of this frame to this JSON file and stop without converting. Renders every metered bracket at its "
          "metered exposure, then each --probe_params set at each --probe_stops offset. With --print on a picture "
          "output the print's search writes the file instead (its mid grey A at each --probe_stops offset; "
          "--probe_params does not apply) and the conversion goes on. Needs the bundle search to run: refused where "
          "it does not (an ICC profile; a bundle with all of --target, -E and the gains given and neither the curve "
          "fit nor the tone stage running; recorded values), and a previous run's <output>.json is not reused with "
          "it.").not_in_result(),
      string_option({"--probe_params"}, "",
          "With --probe_intent: parameter sets \"target,E,g,b;...\" (target: a bracket's index, an integer; E in the "
          "conversion's units, as -E and a record (<output>.json) give it; the probe file's e is the search's E, the "
          "conversion's E times e_norm on a tri (narrowband RGB) bundle, so divide a value read from it by e_norm "
          "before giving it back). A set whose E, at any --probe_stops offset, lies outside the E range the search "
          "keeps its bracket in is refused before anything is written.").not_in_result(),
      floats_option({"--probe_stops"}, 1, 16, {0.0f},
          "With --probe_intent: exposure offsets in stops applied to each --probe_params set, e.g. -0.5 0 0.5.")
          .not_in_result(),
      int_option({"--dino_iters"}, 4,
          "Maximum iterations for DINOv3 parameter solving. With a bundle: the most fixed-point steps of each "
          "bracket in the scene's search (default 8) and of the print's own search with --print (default 16); a "
          "given value sets both. With a single ICC profile: the single-bracket solver's iterations (default 4)."),
      string_option({"--target", "--bundle_target"}, "",
          "Target index (0-based) or target name in JSON profile bundle. The bundle search runs on that bracket alone "
          "and everything else is as without --target: E and the gains are solved (unless given), and the curve fit "
          "(white light) and the tone stage run. The clip fallback, which only changes the bracket, is left out. With "
          "a picture output it sets the scene picture and needs --scene (the default is the print). Given alone "
          "(no -E, --gain_g or --gain_b) on a --scene picture, the scene stays at the default print's exposure, as "
          "without --target: on that bracket E is the one that puts the print's mid grey at the bracket's own, and "
          "the gains are searched there; --brightness moves it from there."),
      // Fitted G/B input curves (the input curves part of negicc.h).
      string_option({"--fit_curves"}, "auto",
          "auto (default), off, on, or recorded curves: ref:refG,refB,u_medG,u_medB,aG,kG,aB,kB (one value, comma-"
          "separated; ten numbers, with u_loG,u_loB appended, for a curve held below u_lo). auto: as on wherever on "
          "applies (a white-light bundle search of a scene picture with -P srgb, clay, large or srgb-g10, whether or "
          "not "
          "--target, -E, "
          "--gain_g or "
          "--gain_b pin part of it), and nothing elsewhere (TriLED, whose curves are the measured ones and are not "
          "fitted; another or no -P), so it can be passed for every scan. on: after the bundle search, fit g, b and G "
          "and B input curves jointly (Levenberg-Marquardt) so the cells the neutral head finds neutral (weighted by "
          "p^2) render grey, pulled at m / (m + 12) of full strength (m the evidence, sum of p^2), and the overall "
          "magenta-green balance agrees with the search's intent field, on the bracket it chose, each candidate at "
          "the E that keeps Auto's grid median L*, then re-meter E on that bracket's profile with its "
          "input tables composed with the curves (the combined profile); "
          "needs a white-light bundle and -P srgb, clay, large or srgb-g10. A given g or b is held by the fit and a "
          "given E is "
          "not re-metered; with --target, -E, --gain_g and --gain_b all given only the curves are fitted. off: "
          "no fit, on a white-light bundle (refused where no fit can run: TriLED, an ICC profile; the tone "
          "stage has its own flag, --tone_stage); a sidecar's cli_equivalent carries it, with "
          "--tone_stage off, when neither ran, so its given values replay as recorded. Recorded curves: "
          "convert through the --target bracket's combined profile with them at the given -E, --gain_g and --gain_b, "
          "without fitting or searching (a sidecar's input_curves; its cli_equivalent writes them in this form with "
          "the bracket, E, g and b); needs --target, -E, --gain_g and --gain_b, and is refused with --print. With "
          "--print on white light, auto and on fit the print's own green and blue curves on its own render after its "
          "search, on every material, SP-3000 looks included, and no scene fit runs (DESIGN.md 5.5). The form leads "
          "with the refs, which "
          "are positive, because the parser takes a value starting with '-' for an option. The older order "
          "aG,kG,aB,kB,refG,refB,u_medG,u_medB[,u_loG,u_loB] (no prefix) is still read when aG is not negative. "
          "White-light (d65) bundles and -P only."),
      string_option({"--fit_clut"}, "auto",
          "auto (default), on or off: the CLUT fit (DESIGN.md 4.4). After the search, and after the curve fit "
          "where it runs, the picture's colours are moved in a* and b* toward the search's intent field, L* kept: "
          "each grid cell's colour in the search's preview of the picture against the field held from the search, the "
          "field's chroma taken about the picture's own mean, the cells the neutral head finds grey (where the curve "
          "fit made curves) held to grey, smoothed by Gaussian kernels over L* (8) and over L*, a* and b* (5), shrunk "
          "where the frame has few cells (cells / (cells + 4)). It is composed into the picture's colour table, so "
          "every output carries it: on a print sRGB, ClayRGB, LargeRGB, an ICC output, the print ICC and a density "
          "file's CLF; "
          "on a scene picture (--scene) its output, before the tone stage, which is planned on the moved picture. "
          "auto: on every white-light picture (every print, SP-3000 looks included, and --scene), off on RGB-LED "
          "(TriLED) scans. on: on any picture under either light, RGB-LED prints and scene pictures included; refused "
          "where there is no picture (a density output without --print, no -P) or no search. off: none. "
          "--brightness, --tint and --warmth act on the picture with its CLUT fit."),
      string_option({"--film_base"}, "auto",
          "The film base: auto (default), scan, or a capture of unexposed film, <file>[:x,y,w,h]. scan reads it from "
          "the scan (the rebate, else the thinnest film). auto does the same, unless a previous run to this output "
          "read the base from a capture and kept it in <output>.json, with the same inputs, flat field and crosstalk "
          "correction: then that base is taken. A capture is decoded as the scan is (flat field, crosstalk "
          "correction) and scaled to the scan's exposure; x,y,w,h is the region to read in sensor pixels, and "
          "without it the brightest smooth stretch of film on the capture is found. Needs a bundle: a TriLED bundle "
          "takes a Sony CFA RAW; a white-light bundle any RAW, read before and after its colour balance as the scan's "
          "base is, which must record its shutter speed and ISO."),
      string_option({"--flat"},
          "The flat field, applied in sensor coordinates: a RAW of the empty gate, taken by the scans' camera at "
          "their size and light (it is measured as the companion application measures its flat-field capture), or "
          "a flat field .npz (gain.npy and info.npy, as that application saves it)."),
  };
  return specs;
}

// Registers s with the parser. nargs is set before the default, which widens the count down to none (argparse's
// default_value), as the options always were.
static void add_option(argparse::ArgumentParser& parser, const OptionSpec& s) {
  argparse::Argument& a = s.names.second ? parser.add_argument(s.names.first, s.names.second)
                                         : parser.add_argument(s.names.first);
  a.help(s.help_more ? s.help + s.help_more() : std::string(s.help));
  switch (s.type) {
    case OptionType::kFlag:
      a.default_value(false).implicit_value(true);
      break;
    case OptionType::kInt:
      a.scan<'i', int>().default_value(int(s.int_default));
      break;
    case OptionType::kFloat:
      a.scan<'g', float>().default_value(float(s.float_default));
      break;
    case OptionType::kFloats:
      a.nargs(s.nargs_min, s.nargs_max).scan<'g', float>().default_value(std::vector<float>(s.floats_default));
      break;
    case OptionType::kString:
      if (s.string_default) a.default_value(std::string(s.string_default));
      break;
    case OptionType::kStrings:
      a.nargs(s.nargs_min, s.nargs_max);
      break;
  }
  if (s.required) a.required();
  if (s.append) a.append();
}

// --------------------------------------------------------------------------------------------------------------------
// The checks, one group of options each, in the order parse_options runs them (the first error found is the one
// reported). Each reads its options into o and returns false with the error reported.
// --------------------------------------------------------------------------------------------------------------------

// --print alone and --list_profiles, which list and stop, and --print without a material: 0 to go on parsing, -1 when
// a list was printed, 1 on an error (reported).
static int run_listing_options(int ac, char* av[]) {
  for (int i = 1; i < ac; ++i) {
    // --print alone lists the print materials built in, and does nothing else. Given with a conversion's other
    // arguments and no material (at the end of the command line or before another flag), it is refused here so that
    // the next flag is not taken as the material's name.
    if (strcmp(av[i], "--print") == 0 && ac == 2) {
      for (const negicc::PrintKind* kind : negicc::print_kinds()) {
        std::string keys;
        for (const negicc::PrintKey& key : kind->keys) keys += (keys.empty() ? "" : ", ") + std::string(key.name);
        for (const negicc::PrintMaterial& m : kind->built_in(nullptr, "")) {
          negicc::log_info("--print %s  (%s; keys: %s)%s\n", m.id.c_str(), m.name.c_str(), keys.c_str(),
                   m.id == kDefaultPrintMaterial
                       ? "  the default print of a picture output (--scene: the scene picture)"
                       : "");
        }
      }
      return -1;
    }
    if (strcmp(av[i], "--print") == 0 && (i + 1 == ac || av[i + 1][0] == '-')) {
      negicc::log_error("--print needs a print material (a built-in id or a spektrafilm print profile's path); --print alone "
                "lists them\n");
      return 1;
    }
    if (strcmp(av[i], "--list_profiles") == 0) {
      for (const std::string& key : negicc::list_embedded_bundles()) {
        // Every bundle listed is one that loads: the build runs this after linking, so a bundle the parser rejects
        // (profile_bundle.cc) fails the build instead of a conversion.
        try {
          negicc::ProfileBundle bundle;
          negicc::load_embedded_bundle(key, bundle);
        } catch (const std::exception& e) {
          negicc::log_error("Built-in profile bundle %s cannot be read: %s\n", key.c_str(), e.what());
          return 1;
        }
        // Keys are "<Stock>-<camera>-<Light>".
        std::string stock = key.substr(0, key.find('-'));
        for (char& ch : stock) ch = (char)std::tolower((unsigned char)ch);
        const std::string light = key.substr(key.find_last_of('-') + 1);
        negicc::log_info("--film_stock %s --light_source %s  (%s)\n", stock.c_str(),
               light == "TriLED" ? "tri" : light == "D65" ? "d65" : light.c_str(), key.c_str());
      }
      for (const negicc::BuiltinFilmStock& fs : negicc::builtin_film_stocks()) {
        // Validate every built-in datasheet film stock on parse so a broken JSON fails the build without paying for
        // 26 full spectral matrix fits on every --list_profiles invocation (film_stock_test covers full synthesis).
        const negicc::EmbeddedFile* ef = negicc::find_builtin_film_stock(fs.id);
        if (!ef) {
          negicc::log_error("Built-in film stock %s is missing from embedded data\n", fs.id.c_str());
          return 1;
        }
        const std::string text(reinterpret_cast<const char*>(ef->data), ef->size);
        negicc::FilmModel fm;
        std::string err;
        if (!negicc::parse_spektrafilm_film_model(text, fs.id, fm, err)) {
          negicc::log_error("Built-in film stock %s cannot be read: %s\n", fs.id.c_str(), err.c_str());
          return 1;
        }
        negicc::log_info("--film_stock %s --light_source d65  (%s, datasheet, print emulation only; donor: Portra400-A7R4-D65)\n",
                 fs.id.c_str(), negicc::control_escaped(fs.name).c_str());
        negicc::log_info("--film_stock %s --light_source tri  (%s, datasheet, print emulation only; donor: Portra400-A7R4-TriLED)\n",
                 fs.id.c_str(), negicc::control_escaped(fs.name).c_str());
      }
      negicc::log_info("--film_stock c41 --light_source d65  (Generic C-41 baseline, print emulation only; donor: "
               "Portra400-A7R4-D65)\n");
      negicc::log_info("--film_stock c41 --light_source tri  (Generic C-41 baseline, print emulation only; donor: "
               "Portra400-A7R4-TriLED)\n");
      return -1;
    }
  }
  return 0;
}

// The inputs: their number, the input mode they give, --flat, and a pixel shift's four files.
static bool validate_inputs(const argparse::ArgumentParser& parser, Options& o) {
  o.files = parser.get<std::vector<std::string>>("raw_files");
  const auto& files = o.files;
  if (files.size() == 2 || files.size() > 4) {
    negicc::log_error("Give one RAW, DNG, TIFF or JPEG file, three captures (one per light: red, green, blue) "
                    "or the four RAW files of a pixel shift capture\n");
    return false;
  }
  o.input_mode = files.size() == 3 ? negicc::InputMode::kThreeShot
                 : files.size() == 1 && (negicc::is_jpeg_file(files[0]) || !negicc::libraw_opens(files[0]))
                     ? negicc::InputMode::kRgbFile
                 : files.size() == 1 && negicc::is_linear_dng(files[0]) ? negicc::InputMode::kLinearDng
                                                                : negicc::InputMode::kRaw;
  o.tiff_input = o.input_mode == negicc::InputMode::kRgbFile && !negicc::is_jpeg_file(files[0]);
  // The scanning light the input implies, for the built-in bundle when --light_source is not given: a linear DNG, a
  // JPEG or a TIFF is white light, three captures one per light are TriLED. A TIFF also takes tri (camera RGB).
  o.implied_light = o.input_mode == negicc::InputMode::kRaw ? nullptr
                    : o.input_mode == negicc::InputMode::kThreeShot ? "tri"
                                                            : "d65";
  if (o.input_mode != negicc::InputMode::kRaw && parser.is_used("--flat")) {
    negicc::log_error("--flat applies to a single CFA RAW or a pixel shift capture\n");
    return false;
  }
  if (parser.is_used("--input_profile")) {
    o.input_profile = parser.get<std::string>("--input_profile");
    if (o.input_profile.empty()) {
      negicc::log_error("--input_profile requires a built-in name (srgb, srgb-g10, rec2020, rec2020-g10, clay, large) "
                        "or an RGB ICC file path\n");
      return false;
    }
    if (o.input_mode != negicc::InputMode::kRgbFile) {
      negicc::log_error("--input_profile applies to an RGB TIFF or JPEG, not %s\n",
                        o.input_mode == negicc::InputMode::kLinearDng   ? "a linear DNG"
                        : o.input_mode == negicc::InputMode::kThreeShot ? "three captures"
                                                                        : "a RAW");
      return false;
    }
  }
  if (files.size() == 4 && !check_pixel_shift_files(files)) return false;
  return true;
}

// The intent probe: --probe_intent, --probe_params and --probe_stops (and --check_renderer).
static bool validate_probe(const argparse::ArgumentParser& parser, Options& o) {
  o.probe_intent = parser.get<std::string>("--probe_intent");
  // The probe's sets and offsets do nothing without the probe file they go into.
  for (const char* f : {"--probe_params", "--probe_stops"}) {
    if (parser.is_used(f) && o.probe_intent.empty()) {
      negicc::log_error("%s needs --probe_intent: it sets what the probe file records\n", f);
      return false;
    }
  }
  o.check_renderer = parser.get<bool>("--check_renderer");
  std::stringstream all(parser.get<std::string>("--probe_params"));
  std::string item;
  while (std::getline(all, item, ';')) {
    std::array<float, 4> p{};
    if (item.empty()) continue;
    int target = -1, used = 0;
    if (std::sscanf(item.c_str(), "%d,%f,%f,%f%n", &target, &p[1], &p[2], &p[3], &used) != 4 ||
        used != (int)item.size()) {
      negicc::log_error("--probe_params: \"%s\" is not target,E,g,b (target an integer)\n", negicc::control_escaped(item).c_str());
      return false;
    }
    p[0] = (float)target;
    if (!(std::isfinite(p[1]) && p[1] > 0.0f && std::isfinite(p[2]) && p[2] > 0.0f && std::isfinite(p[3]) &&
          p[3] > 0.0f)) {
      negicc::log_error("--probe_params: \"%s\": E, g and b must be positive numbers\n", negicc::control_escaped(item).c_str());
      return false;
    }
    o.probe_params.push_back(p);
  }
  o.probe_stops = parser.get<std::vector<float>>("--probe_stops");
  if (o.probe_stops.empty()) o.probe_stops.push_back(0.0f);
  for (const float s : o.probe_stops) {
    if (!std::isfinite(s)) {
      negicc::log_error("--probe_stops must be finite numbers\n");
      return false;
    }
  }
  return true;
}

// The numbers: --dino_iters, the knobs, -E and the gains, and the rows of the input matrix (-r, -g, -b).
static bool validate_numbers(const argparse::ArgumentParser& parser, Options& o) {
  o.dino_iters = parser.get<int>("--dino_iters");
  o.dino_iters_given = parser.is_used("--dino_iters");
  if (o.dino_iters <= 0) {
    negicc::log_error("--dino_iters must be positive (got %d)\n", o.dino_iters);
    return false;
  }
  o.r_coeff = parser.get<std::vector<float>>("--r_coeff");
  o.g_coeff = parser.get<std::vector<float>>("--g_coeff");
  o.b_coeff = parser.get<std::vector<float>>("--b_coeff");
  o.row_given[0] = parser.is_used("--r_coeff");
  o.row_given[1] = parser.is_used("--g_coeff");
  o.row_given[2] = parser.is_used("--b_coeff");
  o.exposure_comp = parser.get<float>("--exposure_comp");
  o.exposure_given = parser.is_used("-E") || parser.is_used("--exposure_comp");
  o.gain_g = parser.get<float>("--gain_g");
  o.gain_b = parser.get<float>("--gain_b");
  o.gain_g_given = parser.is_used("--gain_g");
  o.gain_b_given = parser.is_used("--gain_b");
  o.brightness = parser.get<float>("--brightness");
  o.tint = parser.get<float>("--tint");
  o.warmth = parser.get<float>("--warmth");
  o.knobs_given = parser.is_used("--brightness") || parser.is_used("--tint") || parser.is_used("--warmth");
  if (!std::isfinite(o.brightness) || !std::isfinite(o.tint) || !std::isfinite(o.warmth)) {
    negicc::log_error("--brightness, --tint and --warmth must be finite numbers\n");
    return false;
  }
  // E and the gains scale the input matrix: given, each must be a finite positive number.
  for (const auto& [name, given, value] : {std::make_tuple("-E", o.exposure_given, o.exposure_comp),
                                           std::make_tuple("--gain_g", o.gain_g_given, o.gain_g),
                                           std::make_tuple("--gain_b", o.gain_b_given, o.gain_b)}) {
    if (given && !(std::isfinite(value) && value > 0.0f)) {
      negicc::log_error("%s must be a finite number above 0 (got %g)\n", name, (double)value);
      return false;
    }
  }
  // The rows of the input matrix: finite numbers.
  for (const auto& [name, row] : {std::make_pair("--r_coeff", &o.r_coeff), std::make_pair("--g_coeff", &o.g_coeff),
                                  std::make_pair("--b_coeff", &o.b_coeff)}) {
    for (const float c : *row) {
      if (!std::isfinite(c)) {
        negicc::log_error("%s must be finite numbers\n", name);
        return false;
      }
    }
  }
  return true;
}

// The frame: --roi, the turn and flips (--rot, --hflip, --vflip) and --film_format.
static bool validate_roi(const argparse::ArgumentParser& parser, Options& o) {
  if (parser.is_used("--roi") && !parse_roi(parser.get<std::vector<std::string>>("--roi"), o)) return false;
  if (parser.is_used("--rot")) {
    o.rot_cw = parser.get<int>("--rot");
  } else if (parser.is_used("--rot_cw")) {
    o.rot_cw = parser.get<int>("--rot_cw");
  }
  if (parser.get<bool>("--hflip")) o.hflip = true;
  if (parser.get<bool>("--vflip")) o.vflip = true;
  if (o.rot_cw % 90 != 0) {
    negicc::log_error("Rotation must be a multiple of 90 degrees (got %d)\n", o.rot_cw);
    return false;
  }
  o.rot_cw = ((o.rot_cw % 360) + 360) % 360;   // 0, 90, 180 or 270: -90 is 270, 360 is 0

  // The film format of the frame detector: --roi auto's search (35mm unless given, as the companion application and the
  // recorded parity cases), and, when given, the film base's frame detection with a given frame. auto asks for every
  // format.
  o.film_format_given = parser.is_used("--film_format");
  const std::string film_format_arg = parser.get<std::string>("--film_format");
  o.film_format = negicc::film_format_from_name(film_format_arg);
  if (o.film_format == negicc::FILM_FORMAT_AUTO && film_format_arg != "auto") {
    negicc::log_error("Invalid --film_format '%s' (must be 35mm, 645, 6x6, 6x7, 6x9, or auto)\n",
              negicc::control_escaped(film_format_arg).c_str());
    return false;
  }
  return true;
}

// --fit_curves: a mode, or recorded curves.
static bool validate_fit_curves(const argparse::ArgumentParser& parser, Options& o) {
  if (parser.is_used("--fit_curves")) {
    // One value, so the flag never takes the RAW file that follows it (with nargs it did: "--fit_curves on in.ARW").
    // Recorded curves lead with "ref:" and the refs (refG,refB,u_medG,u_medB,aG,kG,aB,kB[,u_loG,u_loB]): the older
    // order led with aG, and a negative aG made the value start with '-', which argparse rejects as an unknown option
    // (with "--fit_curves=" too), so a sidecar's cli_equivalent did not parse. The older order is still read.
    std::string fcv = parser.get<std::string>("--fit_curves");
    const bool ref_first = fcv.compare(0, 4, "ref:") == 0;
    if (ref_first) fcv.erase(0, 4);
    const std::vector<std::string> fc = split_csv(fcv);
    if (!ref_first && fc.size() == 1 && (fc[0] == "on" || fc[0] == "off" || fc[0] == "auto")) {
      o.fit_curves = fc[0] == "on" ? Options::kFitCurvesOn : fc[0] == "off" ? Options::kFitCurvesOff
                                                                           : Options::kFitCurvesAuto;
    } else if (fc.size() == 8 || fc.size() == 10) {
      // Ten: the curve held below u_lo (InputCurves::hold), with u_loG and u_loB.
      float v[10];
      for (size_t i = 0; i < fc.size(); ++i) {
        if (!parse_number(fc[i], v[i])) {
          negicc::log_error("--fit_curves: '%s' is not a number (give off, auto, on, or "
                    "ref:refG,refB,u_medG,u_medB,aG,kG,aB,kB with u_loG,u_loB appended for a held curve)\n",
                    negicc::control_escaped(fc[i]).c_str());
          return false;
        }
      }
      o.input_curves_given = true;
      // Where each number sits: ref:refG,refB,u_medG,u_medB,aG,kG,aB,kB, or the older aG,kG,aB,kB,refG,refB,u_medG,
      // u_medB; u_loG,u_loB last in both.
      const int at_ref = ref_first ? 0 : 4, at_u_med = ref_first ? 2 : 6, at_ak = ref_first ? 4 : 0;
      for (int i = 0; i < 2; ++i) {
        o.input_curves.a[i] = v[at_ak + i * 2];
        o.input_curves.k[i] = v[at_ak + i * 2 + 1];
        o.input_curves.ref[i] = v[at_ref + i];
        o.input_curves.u_med[i] = v[at_u_med + i];
        if (fc.size() == 10) o.input_curves.u_lo[i] = v[8 + i];
        o.input_curves.hold = fc.size() == 10;
        if (!(o.input_curves.ref[i] > 0.0f)) {
          negicc::log_error("--fit_curves: refG and refB must be positive\n");
          return false;
        }
      }
    } else {
      negicc::log_error("--fit_curves takes off, auto, on, or recorded curves: ref:refG,refB,u_medG,u_medB,aG,kG,aB,kB (eight "
                "comma-separated numbers), ten for a held curve (and u_loG,u_loB)\n");
      return false;
    }
  }
  return true;
}

// --dino: the models in place of the built-in ones.
static bool validate_dino(const argparse::ArgumentParser& parser, Options& o) {
  if (parser.is_used("--dino")) {
    // Comma-separated entries; in each, a known head name before the first colon is the head and the rest the path,
    // else the whole entry is the intent adapter's path (so "adapter_dir" and drive letters such as "C:\..." keep
    // their meaning). A word of two or more letters before the colon that is not a head is an error.
    const std::string v = parser.get<std::string>("--dino");
    o.dino_arg = v;
    std::stringstream ss(v);
    std::string entry;
    bool seen[4] = {false, false, false, false};
    const char* heads[4] = {"intent", "neutral", "tone", "skin"};
    std::string* dst[4] = {&o.dino_adapter, &o.neutral_head_file, &o.tone_head_file, &o.skin_head_file};
    bool any = false;
    while (std::getline(ss, entry, ',')) {
      any = true;
      if (entry.empty()) {
        negicc::log_error("--dino: an empty entry in '%s'\n", negicc::control_escaped(v).c_str());
        return false;
      }
      int h = 0;
      std::string path = entry;
      const size_t colon = entry.find(':');
      if (colon != std::string::npos) {
        const std::string name = entry.substr(0, colon);
        int k = -1;
        for (int i = 0; i < 4; ++i)
          if (name == heads[i]) k = i;
        bool word = name.size() >= 2;
        for (char ch : name) word = word && (std::isalpha((unsigned char)ch) || ch == '_');
        if (k >= 0) {
          h = k;
          path = entry.substr(colon + 1);
        } else if (word) {
          negicc::log_error("--dino: unknown head '%s' in '%s' (heads: intent, neutral, tone, skin)\n",
                    negicc::control_escaped(name).c_str(),
                    negicc::control_escaped(entry).c_str());
          return false;
        }
      }
      if (path.empty()) {
        negicc::log_error("--dino: the entry '%s' has no path\n", negicc::control_escaped(entry).c_str());
        return false;
      }
      if (seen[h]) {
        negicc::log_error("--dino: the %s head is given twice\n", heads[h]);
        return false;
      }
      seen[h] = true;
      *dst[h] = path;
      // A head's file is checked here: it is read only where its stage runs, so a missing one would go unsaid.
      if (h > 0 && !negicc::is_regular_file(path)) {
        negicc::log_error("--dino %s: \"%s\" is not a file\n", heads[h], negicc::control_escaped(path).c_str());
        return false;
      }
    }
    if (!any || (!v.empty() && v.back() == ',')) {
      negicc::log_error("--dino: an empty entry in '%s'\n", negicc::control_escaped(v).c_str());
      return false;
    }
  }
  return true;
}

static bool ends_with_any(const std::string& path, std::initializer_list<const char*> endings) {
  std::string lower = path;
  for (char& ch : lower) ch = (char)std::tolower((unsigned char)ch);
  for (const char* e : endings) {
    const size_t n = std::strlen(e);
    if (lower.size() > n && lower.compare(lower.size() - n, n, e) == 0) return true;
  }
  return false;
}

bool skin_overlay_is_tiff(const std::string& path) { return ends_with_any(path, {".tif", ".tiff"}); }
bool skin_overlay_is_jpeg(const std::string& path) { return ends_with_any(path, {".jpg", ".jpeg"}); }

// --skin: its settings, each given once and within its range, and at least one of them.
static bool validate_skin(const argparse::ArgumentParser& parser, Options& o) {
  if (!parser.is_used("--skin")) return true;
  const std::string v = parser.get<std::string>("--skin");
  o.skin = true;
  o.skin_arg = v;
  const char* usage = "settings: lightness=<stops>, saturation=<x>, hue=<degrees>, portra[=<strength>], "
                      "mask_out=<file>, mask_in=<file>";
  struct Setting {
    const char* name;
    float* value;
    float lo, hi;
    bool seen;
  };
  Setting settings[4] = {{"lightness", &o.skin_move.lightness, -kSkinLightnessMax, kSkinLightnessMax, false},
                         {"saturation", &o.skin_move.saturation, -kSkinSaturationMax, kSkinSaturationMax, false},
                         {"hue", &o.skin_move.hue, -kSkinHueMax, kSkinHueMax, false},
                         {"portra", &o.skin_portra_strength, 0.0f, 1.0f, false}};
  std::stringstream ss(v);
  std::string entry;
  bool any = false;
  while (std::getline(ss, entry, ',')) {
    any = true;
    const size_t eq = entry.find('=');
    const std::string name = entry.substr(0, eq);
    if (name == "mask_out" || name == "mask_in") {
      std::string& file = name == "mask_out" ? o.skin_mask_out : o.skin_mask_in;
      if (!file.empty()) {
        negicc::log_error("--skin: %s is given twice\n", name.c_str());
        return false;
      }
      if (eq == std::string::npos || eq + 1 == entry.size()) {
        negicc::log_error("--skin: %s needs a file (%s=<file>)\n", name.c_str(), name.c_str());
        return false;
      }
      file = entry.substr(eq + 1);
      if (name == "mask_in") {
        // Before the conversion runs, not after it: the file is there to be read, and is a file (a folder opens on
        // Linux, and a pipe would block here).
        std::error_code ec;
        if (std::filesystem::exists(file, ec) && !negicc::is_regular_file(file)) {
          negicc::log_error("--skin: mask_in '%s' is not a file\n", negicc::control_escaped(file).c_str());
          return false;
        }
        FILE* f = fopen(file.c_str(), "rb");
        if (!f) {
          negicc::log_error("--skin: mask_in cannot read '%s' (%s)\n", negicc::control_escaped(file).c_str(), strerror(errno));
          return false;
        }
        fclose(f);
      }
      if (name == "mask_out" && !skin_overlay_is_tiff(file) && !skin_overlay_is_jpeg(file)) {
        negicc::log_error("--skin: mask_out writes a TIFF or a JPEG: the file's name ends in .tif, .tiff, .jpg or .jpeg, "
                  "not as '%s' does\n", negicc::control_escaped(file).c_str());
        return false;
      }
      continue;
    }
    Setting* st = nullptr;
    for (Setting& k : settings)
      if (name == k.name) st = &k;
    if (!st) {
      negicc::log_error("--skin: unknown setting '%s' (%s)\n", negicc::control_escaped(entry).c_str(), usage);
      return false;
    }
    if (st->seen) {
      negicc::log_error("--skin: %s is given twice\n", st->name);
      return false;
    }
    st->seen = true;
    if (eq == std::string::npos) {
      if (name != "portra") {
        negicc::log_error("--skin: %s needs a value (%s=<number>)\n", st->name, st->name);
        return false;
      }
      o.skin_portra = true;
      continue;
    }
    const std::string num = entry.substr(eq + 1);
    char* end = nullptr;
    const float x = std::strtof(num.c_str(), &end);
    if (num.empty() || !end || *end != '\0' || !std::isfinite(x) || x < st->lo || x > st->hi) {
      negicc::log_error("--skin: %s takes a number from %g to %g, not '%s'\n", st->name, st->lo, st->hi,
                negicc::control_escaped(num).c_str());
      return false;
    }
    *st->value = x;
    if (name == "portra") o.skin_portra = true;
  }
  if (!any || (!v.empty() && v.back() == ',')) {
    negicc::log_error("--skin: an empty setting in '%s' (%s)\n", negicc::control_escaped(v).c_str(), usage);
    return false;
  }
  return true;
}

// --tone_stage: a mode, or a recorded curve to replay: "curve:" and its four numbers (the prefix keeps a negative first
// number from reading as an option).
// --fit_clut: auto, on or off.
static bool validate_fit_clut(const argparse::ArgumentParser& parser, Options& o) {
  const std::string v = parser.get<std::string>("--fit_clut");
  if (v == "auto" || v == "on" || v == "off") {
    o.fit_clut = v == "on" ? Options::kFitClutOn : v == "off" ? Options::kFitClutOff : Options::kFitClutAuto;
    return true;
  }
  negicc::log_error("--fit_clut takes auto, on or off, not '%s'\n", negicc::control_escaped(v).c_str());
  return false;
}

static bool validate_tone_stage(const argparse::ArgumentParser& parser, Options& o) {
  if (!parser.is_used("--tone_stage")) return true;
  const std::string v = parser.get<std::string>("--tone_stage");
  if (v == "auto" || v == "on" || v == "off") {
    o.tone_stage = v == "on" ? Options::kToneStageOn : v == "off" ? Options::kToneStageOff : Options::kToneStageAuto;
    return true;
  }
  if (v == "highlights_first" || v == "least_total") {
    o.tone_stage = Options::kToneStageAuto;
    o.tone_fallback = v == "highlights_first" ? negicc::kToneFallbackHighlightsFirst : negicc::kToneFallbackLeastTotal;
    return true;
  }
  const std::string pre = "curve:";
  if (v.compare(0, pre.size(), pre) == 0) {
    const std::vector<std::string> items = split_csv(v.substr(pre.size()));
    bool ok = items.size() == 4;
    for (int k = 0; ok && k < 4; ++k) ok = parse_number(items[k], o.tone_replay[k]);
    if (ok) {
      o.tone_replay_given = true;  // nothing is searched or predicted: the recorded values are replayed
      return true;
    }
  }
  negicc::log_error("--tone_stage takes auto, on, off, highlights_first, least_total, or recorded values: curve: followed by 4 "
            "comma-separated numbers, not '%s'\n",
            negicc::control_escaped(v).c_str());
  return false;
}

// --material: what the input is.
static bool validate_material(const argparse::ArgumentParser& parser, Options& o) {
  const std::string v = parser.get<std::string>("--material");
  o.film_exposure = parser.get<float>("--film_exposure");
  if (v == "c41") {
    o.material = Options::kMaterialC41;
    if (parser.is_used("--film_exposure")) {
      negicc::log_error("--film_exposure exposes the film of --material virtual; a scan's film is already exposed\n");
      return false;
    }
    return true;
  }
  if (v == "virtual") {
    o.material = Options::kMaterialVirtual;
    return true;
  }
  negicc::log_error("--material takes c41 (a scan of a colour negative) or virtual (a photograph of a scene), not '%s'\n",
            negicc::control_escaped(v).c_str());
  return false;
}

static bool validate_print(const argparse::ArgumentParser& parser, Options& o);

// --material virtual: a photograph of a scene on a virtual negative, printed. It takes the options named in kTaken
// and one camera RAW; every other option is a scan's, and is refused by name rather than left without effect.
static bool validate_virtual(const argparse::ArgumentParser& parser, Options& o) {
  static const char* const kTaken[] = {"--material", "--film_stock", "--print",       "--colorspace",
                                       "--output",   "--quality",    "--no-metadata", "--film_exposure"};
  for (const OptionSpec& spec : option_specs()) {
    const char* name = spec.result_name();
    bool taken = false;
    for (const char* t : kTaken) taken = taken || std::strcmp(name, t) == 0;
    if (!taken && parser.is_used(spec.names.first)) {
      negicc::log_error("%s applies to a scan of a negative, not to --material virtual (it takes --film_stock, --print, -P, "
                "--film_exposure, --quality, --no-metadata and -o)\n", name);
      return false;
    }
  }
  if (o.files.size() != 1 || o.input_mode != negicc::InputMode::kRaw) {
    negicc::log_error("--material virtual takes one camera RAW (a photograph of a scene), not %s\n",
              o.files.size() != 1                        ? "several files"
              : o.input_mode == negicc::InputMode::kLinearDng ? "a linear DNG"
                                                      : "a TIFF or a JPEG");
    return false;
  }
  if (!parser.is_used("--film_stock")) {
    negicc::log_error("--material virtual needs --film_stock: the film the scene is exposed on\n");
    return false;
  }
  o.film_stock = parser.get<std::string>("--film_stock");
  if (!std::isfinite(o.film_exposure) || std::fabs(o.film_exposure) > 5.0f) {
    negicc::log_error("--film_exposure takes -5 to 5 stops\n");
    return false;
  }
  o.colorspace = parser.is_used("--colorspace") ? parser.get<std::string>("--colorspace") : std::string("srgb");
  if (o.colorspace != "srgb" && o.colorspace != "srgb-g10" && o.colorspace != "srgb-linear" &&
      o.colorspace != "clay" && o.colorspace != "large") {
    negicc::log_error("--material virtual writes -P srgb, srgb-g10, clay or large, not '%s'\n",
              negicc::control_escaped(o.colorspace).c_str());
    return false;
  }
  if (!validate_print(parser, o)) return false;
  std::string why;
  if (o.print.material.empty() && !negicc::split_print_value(kDefaultPrintMaterial, o.print, why)) {
    negicc::log_error("The default print %s: %s\n", kDefaultPrintMaterial, why.c_str());
    return false;
  }
  o.quality = parser.get<int>("--quality");
  o.output = parser.get<std::string>("--output");
  o.no_metadata = parser.get<bool>("--no-metadata");
  return true;
}

// --film_base: auto, or <file>[:x,y,w,h]. The region follows the last colon when four whole numbers do.
static bool validate_film_base(const argparse::ArgumentParser& parser, Options& o) {
  const std::string fb = parser.get<std::string>("--film_base");
  if (fb.empty()) {
    negicc::log_error("--film_base takes auto, scan or a capture of unexposed film, <file>[:x,y,w,h]\n");
    return false;
  }
  o.film_base_scan = fb == "scan";
  if (fb != "auto" && fb != "scan") {
    o.film_base_file = fb;
    const size_t colon = fb.rfind(':');
    if (colon != std::string::npos && colon + 1 < fb.size()) {
      const std::vector<std::string> items = split_csv(fb.substr(colon + 1));
      double v[4] = {0, 0, 0, 0};
      bool ok = items.size() == 4;
      for (int k = 0; ok && k < 4; ++k) ok = parse_number(items[k], v[k]) && v[k] == std::floor(v[k]);
      if (ok) {
        if (v[0] < 0 || v[1] < 0 || v[2] <= 0 || v[3] <= 0 || v[0] > 1e9 || v[1] > 1e9 || v[2] > 1e9 || v[3] > 1e9) {
          negicc::log_error("--film_base: the region x,y,w,h must lie on the sensor with a positive size (got %s)\n",
                    negicc::control_escaped(fb.substr(colon + 1)).c_str());
          return false;
        }
        for (int k = 0; k < 4; ++k) o.film_base_roi[k] = (int)v[k];
        o.film_base_roi_given = true;
        o.film_base_file = fb.substr(0, colon);
      } else if (fb.find_first_not_of("0123456789,.-+ ", colon + 1) == std::string::npos) {
        // Numbers after the colon that are not a region: not part of a file name.
        negicc::log_error("--film_base: the region after the colon takes four whole numbers, x,y,w,h in sensor pixels "
                  "(got '%s')\n", negicc::control_escaped(fb.substr(colon + 1)).c_str());
        return false;
      }
    }
    if (o.input_mode != negicc::InputMode::kRaw) {
      negicc::log_error("--film_base with a capture applies to a single CFA RAW or a pixel shift capture\n");
      return false;
    }
  }
  return true;
}

// --print: the print material and its settings, which take no given bracket, exposure or gains.
static bool validate_print(const argparse::ArgumentParser& parser, Options& o) {
  if (parser.is_used("--print")) {
    const std::vector<std::string> values = parser.get<std::vector<std::string>>("--print");
    // One print per output: a picture is one print, and a density file has one CLF.
    if (values.size() != 1) {
      negicc::log_error("--print is given %zu times: give it once (one print per output; a density file has one CLF, "
                "<output>.clf)\n", values.size());
      return false;
    }
    const std::string& value = values.front();
    // The material is loaded now, without a bundle, with its settings (every check of the real load runs; only the
    // matrices for the bundle's film wait for the conversion), so a wrong value stops the run before it starts.
    std::string why;
    negicc::PrintMaterial material;
    if (!negicc::split_print_value(value, o.print, why) || !negicc::load_print_material(o.print, negicc::ProfileBundle(), material, why)) {
      negicc::log_error("--print %s: %s\n", negicc::control_escaped(value).c_str(), why.c_str());
      return false;
    }
  }
  // A print is made by its own search: no given bracket, exposure or gains with --print, on a picture or a density
  // output, so that no print differs silently from its Auto; re-running the same command reproduces it.
  if (!o.print.material.empty() && (o.target_given || o.exposure_given || o.gain_g_given || o.gain_b_given)) {
    negicc::log_error("--target, -E, --gain_g and --gain_b do not apply with --print: a print is made by its own search, and "
              "re-running reproduces it\n");
    return false;
  }
  return true;
}

// The output file and a density output (-P statusm, rp180, apd), which takes no given bracket, exposure, gains,
// curves, tone stage or look.
static bool validate_density(const argparse::ArgumentParser& parser, Options& o) {
  // The output file: a density (-P statusm, rp180, apd) goes to a .dpx or a .tif / .tiff; everything else is a TIFF.
  std::string ext;
  {
    const size_t dot = o.output.find_last_of('.');
    const size_t slash = o.output.find_last_of("/\\");
    if (dot != std::string::npos && (slash == std::string::npos || dot > slash)) ext = o.output.substr(dot);
    for (char& c : ext) c = (char)std::tolower((unsigned char)c);
  }
  for (int m = 0; m < negicc::kDensityMeasures; ++m) {
    if (o.colorspace == negicc::density_measure_name((negicc::DensityMeasure)m)) {
      o.density = true;
      o.density_measure = (negicc::DensityMeasure)m;
    }
  }
  if (!o.density) {
    if (ext == ".dpx") {
      negicc::log_error("A .dpx output holds density: give -P statusm, rp180 or apd\n");
      return false;
    }
    return true;
  }
  if (ext == ".dpx") {
    o.output_dpx = true;
  } else if (ext != ".tif" && ext != ".tiff") {
    negicc::log_error("-P %s writes density to a .dpx (10 bits) or a .tif / .tiff (16 bits) file, by -o's extension (got "
              "'%s')\n", o.colorspace.c_str(), negicc::control_escaped(o.output).c_str());
    return false;
  }
  // Density is the negative as measured: no given bracket, exposure or gains, no curves, no tone stage and no look.
  // --fit_curves off, auto or on is taken here (pipeline.cc refuses it on a TriLED bundle): on white light without
  // --print the fit gives the file's suggested balance, not its pixels; with --print the print fits its own curves. Recorded curves replay a
  // bracket, E and gains, which a density output does not take.
  {
    struct Refused { const char* flag; bool used; };
    const bool fit_set = o.input_curves_given;
    const bool tone_set = parser.is_used("--tone_stage") && parser.get<std::string>("--tone_stage") != "auto";
    const Refused refused[] = {
        {"--target", o.target_given},
        {"-E", o.exposure_given},
        {"--gain_g", o.gain_g_given},
        {"--gain_b", o.gain_b_given},
        // The knobs move the print's CLF (its own print search): they apply with --print.
        {"--brightness", parser.is_used("--brightness") && o.print.material.empty()},
        {"--tint", parser.is_used("--tint") && o.print.material.empty()},
        {"--warmth", parser.is_used("--warmth") && o.print.material.empty()},
        {"--fit_curves", fit_set},
        {"--tone_stage", tone_set},
    };
    for (const Refused& r : refused) {
      if (r.used) {
        negicc::log_error("%s does not apply to a density output (-P %s): it writes the negative's density above the film "
                  "base, with no given bracket, exposure, gains, curves, tone stage or look (the knobs apply to its "
                  "print CLFs, with --print)\n", r.flag, o.colorspace.c_str());
        return false;
      }
    }
  }
  // The conversion takes the film base's merged matrix as it is (convert in pipeline.cc: exposure and gains
  // of 1). The parameter search still runs, as for a picture: its exposure and gains are not applied, they are recorded
  // in the file as a suggested balance (DensityRecord::has_balance in the print part of negicc.h). On a white-light
  // bundle the curve fit runs too (--fit_curves stays auto): its curves are not applied to the density, and its E, g
  // and b are the suggested balance. With --print the print's own search, and its own curve fit, give its CLF. A
  // narrow-band bundle has no curve fit.
  o.tone_stage = Options::kToneStageOff;
  return true;
}

// --scene, or the default print: a picture output (-P srgb, srgb-g10, clay, large or an ICC profile) without --print or
// --scene prints on kDefaultPrintMaterial (prepare_print writes the scene picture, with a warning, where the profile
// cannot print). The scene picture's own options are refused there rather than switching the output: they need
// --scene.
static bool validate_scene(const argparse::ArgumentParser& parser, Options& o) {
  o.scene = parser.get<bool>("--scene");
  if (o.scene && !o.print.material.empty()) {
    negicc::log_error("--scene and --print exclude each other: --scene writes the scene picture, --print the print\n");
    return false;
  }
  const bool picture = !o.colorspace.empty() && !o.density;
  if (!o.print.material.empty() || !picture) return true;
  // The default print's material, which a white-light --scene also reads (its search gives that scene its exposure
  // and balance: prepare_print in pipeline.cc).
  std::string why;
  if (!negicc::split_print_value(kDefaultPrintMaterial, o.default_print, why)) {
    negicc::log_error("The default print %s: %s\n", kDefaultPrintMaterial, why.c_str());
    return false;
  }
  if (o.scene) return true;
  const bool tone_set = parser.is_used("--tone_stage") && parser.get<std::string>("--tone_stage") != "auto";
  const struct { const char* flag; bool used; } scene_only[] = {
      {"--target", o.target_given},
      {"-E", o.exposure_given},
      {"--gain_g", o.gain_g_given},
      {"--gain_b", o.gain_b_given},
      // --fit_curves off and on apply to the default print as to --print: the print's own curve fit.
      {"--fit_curves with recorded curves", o.input_curves_given},
      {"--tone_stage", tone_set},
  };
  const bool unprofiled_stock = negicc::is_film_stock_file(o.film_stock) ||
                                negicc::is_generic_c41_stock(o.film_stock) ||
                                negicc::find_builtin_film_stock(o.film_stock) != nullptr;
  for (const auto& r : scene_only) {
    if (r.used) {
      if (unprofiled_stock) {
        negicc::log_error("%s applies to scene conversions of profiled film stocks, not print-only film stock '%s'\n", r.flag,
                  negicc::control_escaped(o.film_stock).c_str());
      } else {
        negicc::log_error("%s applies to the scene picture: give --scene (without it -P %s prints on %s, the default; --print "
                  "names another material)\n",
                  r.flag, negicc::control_escaped(o.colorspace).c_str(), kDefaultPrintMaterial);
      }
      return false;
    }
  }
  o.print_default = true;
  return true;
}

// The same file however named: through ./, another folder's .., or a link. paths_match knows an existing file;
// weakly_canonical compares a path not yet written, through the links of the folders it is in.
static bool same_file(const std::string& a, const std::string& b) {
  if (negicc::paths_match(a, b)) return true;
  std::error_code ea, eb;
  const std::filesystem::path ca = std::filesystem::weakly_canonical(std::filesystem::absolute(a, ea), ea);
  const std::filesystem::path cb = std::filesystem::weakly_canonical(std::filesystem::absolute(b, eb), eb);
  return !ea && !eb && ca == cb;
}

// The output is no file this run reads. The picture, its sidecar (<output>.json) and a density print's CLF
// (<output>.clf) are written over whatever has their names, so -o naming the scan replaced the scan with its own
// conversion, with exit 0. Refused: an input, the film base capture, the flat field, the profile, the input profile,
// the output profile, the print file, the film stock file, a model and the mask given back, under any of the three names.
static bool validate_output_file(const Options& o) {
  std::vector<std::pair<std::string, std::string>> read;
  for (const std::string& f : o.files) read.emplace_back(f, "an input");
  auto add = [&](const std::string& path, const char* what) {
    if (!path.empty() && negicc::is_regular_file(path)) read.emplace_back(path, what);
  };
  add(o.film_base_file, "the film base capture (--film_base)");
  add(o.flat, "the flat field (--flat)");
  add(o.film_profile, "the profile (-p)");
  add(o.colorspace, "the output profile (-P)");
  if (!negicc::is_builtin_input_profile(o.input_profile)) add(o.input_profile, "the input profile (--input_profile)");
  if (negicc::is_print_file(o.print.material)) add(o.print.material, "the print file (--print)");
  if (negicc::is_film_stock_file(o.film_stock)) add(o.film_stock, "the film stock file (--film_stock)");
  add(o.dino_adapter, "a model (--dino)");
  add(o.neutral_head_file, "a model (--dino)");
  add(o.tone_head_file, "a model (--dino)");
  add(o.skin_head_file, "a model (--dino)");
  add(o.skin_mask_in, "the mask given back (--skin mask_in)");
  static const char* const kWritten[][2] = {{"", "-o"}, {".json", "-o's sidecar"}, {".clf", "-o's CLF"}};
  for (const auto& w : kWritten) {
    const std::string written = o.output + w[0];
    for (const auto& r : read) {
      if (!same_file(written, r.first)) continue;
      negicc::log_error("%s ('%s') is %s: the output would be written over it; give another -o\n", w[1],
                negicc::control_escaped(written).c_str(), r.second.c_str());
      return false;
    }
  }
  return true;
}

int parse_options(int ac, char* av[], Options& o) {
  if (const int r = run_listing_options(ac, av)) return r;
  argparse::ArgumentParser parser("neg_process", neg_process_version());
  for (const OptionSpec& spec : option_specs()) add_option(parser, spec);
  parser.add_argument("raw_files").nargs(1, 4);

  try {
    parser.parse_args(ac, av);
  } catch (const std::exception& err) {
    std::ostringstream help;
    help << parser;
    negicc::log_error("%s\n%s", negicc::control_escaped(err.what()).c_str(), help.str().c_str());
    return 1;
  }
  o.argc = ac;
  o.argv = av;
  if (!validate_inputs(parser, o) || !validate_probe(parser, o) || !validate_numbers(parser, o) ||
      !validate_roi(parser, o)) {
    return 1;
  }
  if (parser.is_used("--flat")) o.flat = parser.get<std::string>("--flat");
  if (!validate_material(parser, o)) return 1;
  if (o.material == Options::kMaterialVirtual) return validate_virtual(parser, o) && validate_output_file(o) ? 0 : 1;
  if (parser.is_used("--film_stock")) o.film_stock = parser.get<std::string>("--film_stock");
  if (parser.is_used("--light_source")) {
    std::string why;
    if (!negicc::parse_light_source(parser.get<std::string>("--light_source"), o.light_source, o.tri_light,
                                    o.tri_light_given, why)) {
      negicc::log_error("--light_source %s\n", negicc::control_escaped(why).c_str());
      return 1;
    }
  }
  if (parser.is_used("--film_profile")) o.film_profile = parser.get<std::string>("--film_profile");
  o.target_given = parser.is_used("--target");
  if (o.target_given) o.target = parser.get<std::string>("--target");
  if (!validate_fit_curves(parser, o) || !validate_dino(parser, o)) return 1;
  o.dino_backend = parser.get<std::string>("--dino_backend");
  if (!validate_tone_stage(parser, o) || !validate_fit_clut(parser, o) || !validate_skin(parser, o)) return 1;
  o.quality = parser.get<int>("--quality");
  o.no_crop = parser.get<bool>("--no_crop");
  o.output = parser.get<std::string>("--output");
  if (!o.skin_mask_out.empty()) {
    if (same_file(o.skin_mask_out, o.output) || same_file(o.skin_mask_out, o.output + ".json")) {
      negicc::log_error("--skin: mask_out names the picture's own file or its sidecar ('%s')\n",
                negicc::control_escaped(o.skin_mask_out).c_str());
      return 1;
    }
    for (const std::string& f : o.files) {
      if (same_file(o.skin_mask_out, f)) {
        negicc::log_error("--skin: mask_out names an input ('%s')\n", negicc::control_escaped(o.skin_mask_out).c_str());
        return 1;
      }
    }
  }
  if (!o.skin_head_file.empty() && !o.skin) {
    negicc::log_error("--dino skin: the skin head is read by --skin, which is not given\n");
    return 1;
  }
  if (parser.is_used("--colorspace")) o.colorspace = parser.get<std::string>("--colorspace");
  o.no_metadata = parser.get<bool>("--no-metadata");
  if (!validate_film_base(parser, o) || !validate_print(parser, o) || !validate_density(parser, o) ||
      !validate_scene(parser, o)) {
    return 1;
  }
  return validate_output_file(o) ? 0 : 1;
}

// The arguments of a run that decide its result, normalised so that spelling and order do not matter: argv without
// the program name, the output (-o, --output, -oFILE) and the knobs (--brightness, --tint, --warmth); each option under
// its long name (-E and --exposure_comp alike) with its values ("--flag value", "--flag=value" or a short flag's
// attached "-Evalue" alike), the options sorted by name (an option given twice keeps its order), then "--" and the
// positional arguments (the inputs) in their order. Options neg_process does not know keep their own group.
std::vector<std::string> result_args(const std::vector<std::string>& argv) {
  auto is_number = [](const std::string& t) {
    char* e = nullptr;
    std::strtod(t.c_str(), &e);
    return !t.empty() && e && *e == '\0';
  };
  std::vector<std::vector<std::string>> groups;  // [name, values...]
  std::vector<std::string> positional;
  for (size_t i = 1; i < argv.size(); ++i) {
    const std::string& a = argv[i];
    if (a.size() < 2 || a[0] != '-' || is_number(a)) {
      positional.push_back(a);
      continue;
    }
    std::string flag = a, attached;
    bool has_attached = false;
    if (a.compare(0, 2, "--") == 0) {
      const size_t eq = a.find('=');
      if (eq != std::string::npos) {
        flag = a.substr(0, eq);
        attached = a.substr(eq + 1);
        has_attached = true;
      }
    } else if (a.size() > 2) {  // a short flag with its value attached
      flag = a.substr(0, 2);
      attached = a.substr(2);
      has_attached = true;
    }
    const OptionSpec* opt = nullptr;
    for (const OptionSpec& spec : option_specs())
      if (spec.named(flag)) opt = &spec;
    std::vector<std::string> g = {opt ? std::string(opt->result_name()) : flag};
    if (has_attached) g.push_back(attached);
    if (opt && opt->type == OptionType::kFloats && opt->nargs_min != opt->nargs_max) {
      // Up to nargs_max numbers (--probe_stops).
      while (g.size() <= opt->nargs_max && i + 1 < argv.size() && is_number(argv[i + 1])) g.push_back(argv[++i]);
    } else if (opt && opt->type == OptionType::kStrings) {
      // --roi: auto [h|v], or x y w h [rot_cw [hflip [vflip]]].
      while (g.size() < 8 && i + 1 < argv.size()) {
        const std::string& v = argv[i + 1];
        const bool ok = g.size() == 1   ? (v == "auto" || is_number(v))
                        : g[1] == "auto" ? (g.size() == 2 && (v == "h" || v == "v" || v == "H" || v == "V"))
                                         : is_number(v);
        if (!ok) break;
        g.push_back(argv[++i]);
      }
    } else if (opt) {
      const int values = opt->type == OptionType::kFlag     ? 0
                         : opt->type == OptionType::kFloats ? (int)opt->nargs_max
                                                            : 1;
      for (int k = (int)g.size() - 1; k < values && i + 1 < argv.size(); ++k) g.push_back(argv[++i]);
    }
    if (opt && !opt->in_result) continue;
    // A turn is one of 0, 90, 180 and 270 however it was written (-90 is 270, 360 is 0), as parse_options keeps it:
    // --rot_cw's value and --roi's fifth number.
    auto turn = [](std::string& v) {
      char* e = nullptr;
      const long t = std::strtol(v.c_str(), &e, 10);
      if (!v.empty() && e && *e == '\0' && t % 90 == 0) v = std::to_string(((t % 360) + 360) % 360);
    };
    if (g[0] == "--rot_cw" && g.size() == 2) turn(g[1]);
    if (g[0] == "--roi" && g.size() >= 6 && g[1] != "auto") turn(g[5]);
    if (g[0] == "--input_profile" && g.size() == 2) {
      if (g[1] == "srgb-linear") g[1] = "srgb-g10";
      else if (g[1] == "rec2020-linear") g[1] = "rec2020-g10";
    }
    groups.push_back(g);
  }
  std::stable_sort(groups.begin(), groups.end(),
                   [](const std::vector<std::string>& x, const std::vector<std::string>& y) { return x[0] < y[0]; });
  std::vector<std::string> out;
  for (const auto& g : groups) out.insert(out.end(), g.begin(), g.end());
  out.push_back("--");
  out.insert(out.end(), positional.begin(), positional.end());
  return out;
}
