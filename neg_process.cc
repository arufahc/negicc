// Copyright 2024-2026 Alpha Lam <arufa.hc@gmail.com>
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

// neg_process, the program: converts film negative RAW scans with the profiles and intent adapters built into it.
// This file holds its command line (parse_options, and result_args, its normalised form) and main. The declarations
// of its print, film base, options, output and pipeline are parts of negicc.h; their code is print_emulation.cc,
// np_input.cc (the film base), np_output.cc and pipeline.cc. Its inputs (np_input.cc) and the library the companion
// application also links (libnegicc_dinov3.a) are apart.

#include <stdio.h>
#include <stdlib.h>
#include <sys/resource.h>
#ifdef __GLIBC__
#include <malloc.h>
#endif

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
#include "libraw/libraw.h"
#include "negicc.h"

// ====================================================================================================================
// Options: declarations
// ====================================================================================================================

// Parses and checks the command line into o: 0 to convert, 1 on an error (reported), -1 when there is nothing more to
// do (--list_profiles, which it prints after loading each built-in bundle; one that cannot be read is an error).
int parse_options(int ac, char* av[], Options& o);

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
        log_error("4-shot pixel shift requires 4 distinct RAW files (duplicate: %s)\n",
                files[i].c_str());
        return false;
      }
    }
  }
  // The camera's group tags decide when the files carry them: one group of four, in shot order. Without tags the
  // file counters must increase from frame to frame, modulo the counter's wrap (DCF numbers files 0001-9999, so a
  // Sony DSC09999 is followed by DSC00001): each step forward, by less than half the counter's range.
  PixelShiftTags group_tags[4];
  for (size_t i = 0; i < 4; ++i) {
    LibRaw probe;
    if (probe.open_file(files[i].c_str()) != LIBRAW_SUCCESS) continue;  // the load reports it
    const auto& sony = probe.imgdata.makernotes.sony;
    group_tags[i].group_id = sony.PixelShiftGroupID;
    group_tags[i].shots_in_group = sony.nShotsInPixelShiftGroup;
    group_tags[i].num_in_group = sony.numInPixelShiftGroup;
  }
  std::string group_err;
  const PixelShiftGroupCheck group = check_pixel_shift_group(group_tags, group_err);
  if (group == PixelShiftGroupCheck::kBad) {
    log_error("%s\n", group_err.c_str());
    return false;
  }
  int trailing_idx[4] = {-1, -1, -1, -1};
  int idx_mod = 1;
  bool all_have_idx = group == PixelShiftGroupCheck::kNoTags;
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
    log_error("4-shot pixel shift files are out of frame order\n");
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
    log_error("--roi requires arguments\n");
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
        log_error("Invalid --roi auto axis hint '%s' (must be 'h' or 'v')\n", roi_tokens[1].c_str());
        return false;
      }
    }
    if (roi_tokens.size() > 2) {
      log_error("Too many arguments for --roi auto\n");
      return false;
    }
    return true;
  }
  if (roi_tokens.size() < 4) {
    log_error("--roi requires at least 4 arguments: x y w h [rot_cw [hflip [vflip]]]\n");
    return false;
  }
  // Each value a whole integer ("100.5" and "100px" are refused), and the flips 0 or 1.
  int v[7] = {0, 0, 0, 0, 0, 0, 0};
  for (size_t i = 0; i < roi_tokens.size() && i < 7; ++i) {
    if (!parse_int(roi_tokens[i], v[i])) {
      log_error("Invalid --roi value '%s': each must be an integer\n", roi_tokens[i].c_str());
      return false;
    }
    if (i >= 5 && v[i] != 0 && v[i] != 1) {
      log_error("Invalid --roi %s '%s': it must be 0 or 1\n", i == 5 ? "hflip" : "vflip", roi_tokens[i].c_str());
      return false;
    }
  }
  for (int i = 0; i < 4; ++i) o.roi[i] = v[i];
  if (roi_tokens.size() >= 5) o.rot_cw = v[4];
  if (roi_tokens.size() >= 6) o.hflip = v[5] != 0;
  if (roi_tokens.size() >= 7) o.vflip = v[6] != 0;
  o.has_roi = true;
  if (o.roi[0] < 0 || o.roi[1] < 0 || o.roi[2] <= 0 || o.roi[3] <= 0) {
    log_error("Invalid --roi [%d, %d, %d, %d]: x and y must be >= 0 and w and h must be > 0\n",
            o.roi[0], o.roi[1], o.roi[2], o.roi[3]);
    return false;
  }
  return true;
}

int parse_options(int ac, char* av[], Options& o) {
  for (int i = 1; i < ac; ++i) {
    // --print alone lists the print materials built in, and does nothing else. Given with a conversion's other
    // arguments and no material (at the end of the command line or before another flag), it is refused here so that
    // the next flag is not taken as the material's name.
    if (strcmp(av[i], "--print") == 0 && ac == 2) {
      for (const PrintMaterial& m : builtin_print_materials()) {
        log_info("--print %s  (%s)\n", m.id.c_str(), m.name.c_str());
      }
      return -1;
    }
    if (strcmp(av[i], "--print") == 0 && (i + 1 == ac || av[i + 1][0] == '-')) {
      log_error("--print needs a print material (a built-in id, 'all' or a print material file's path); --print alone "
                "lists them\n");
      return 1;
    }
    if (strcmp(av[i], "--list_profiles") == 0) {
      for (const std::string& key : list_embedded_bundles()) {
        // Every bundle listed is one that loads: the build runs this after linking, so a bundle the parser rejects
        // (profile_bundle.cc) fails the build instead of a conversion.
        try {
          ProfileBundle bundle;
          load_embedded_bundle(key, bundle);
        } catch (const std::exception& e) {
          log_error("Built-in profile bundle %s cannot be read: %s\n", key.c_str(), e.what());
          return 1;
        }
        // Keys are "<Stock>-<camera>-<Light>".
        std::string stock = key.substr(0, key.find('-'));
        for (char& ch : stock) ch = (char)std::tolower((unsigned char)ch);
        const std::string light = key.substr(key.find_last_of('-') + 1);
        log_info("--film_stock %s --light_source %s  (%s)\n", stock.c_str(),
               light == "TriLED" ? "tri" : light == "D65" ? "d65" : light.c_str(), key.c_str());
      }
      return -1;
    }
  }
  argparse::ArgumentParser parser("neg_process", neg_process_version());
  parser.add_argument("-C", "--no_crop")
    .help("No cropping according to aspect ratio in RAW file.")
    .default_value(false)
    .implicit_value(true);
  parser.add_argument("-q", "--quality")
    .help("De-bayer quality (-1 for auto: grain-aware if Sony CFA, else bilinear 0; >=0 passes qual to LibRaw, e.g. 4 "
          "for DCB).")
    .scan<'i', int>()
    .default_value(-1);
  parser.add_argument("-r", "--r_coeff")
    .help("R (corrected) value is dot product of the vector r1 r2 r3, three separate numbers (-r 1 0 0), and "
          "'R G B' values from linear RAW. "
          "Defaults to the profile bundle's crosstalk correction (a rec2020_linear bundle takes none, and neither does "
          "a RAW that states a camera model the bundle does not list).")
    .nargs(3)
    .default_value(std::vector<float>{1, 0, 0})
    .scan<'g', float>();
  parser.add_argument("-g", "--g_coeff")
    .help("G (corrected) value is dot product of the vector g1 g2 g3, three separate numbers (-g 0 1 0), and "
          "'R G B' values from linear RAW. "
          "Defaults to the profile bundle's crosstalk correction (a rec2020_linear bundle takes none, and neither does "
          "a RAW that states a camera model the bundle does not list).")
    .nargs(3)
    .default_value(std::vector<float>{0, 1, 0})
    .scan<'g', float>();
  parser.add_argument("-b", "--b_coeff")
    .help("B (corrected) value is dot product of the vector b1 b2 b3, three separate numbers (-b 0 0 1), and "
          "'R G B' values from linear RAW. "
          "Defaults to the profile bundle's crosstalk correction (a rec2020_linear bundle takes none, and neither does "
          "a RAW that states a camera model the bundle does not list).")
    .nargs(3)
    .default_value(std::vector<float>{0, 0, 1})
    .scan<'g', float>();
  parser.add_argument("-E", "--exposure_comp")
    .help("Exposure. With a bundle, E as the parameter search gives it (the sidecar's "
          "cli_equivalent: auto.e, the search's own; with fitted curves, input_curves.remeter.e, re-metered on the "
          "combined profile; after the knobs, knobs.egb.e): "
          "relative to the bracket, the film base and the scan's exposure; with an ICC profile, a multiplier of the "
          "corrected RGB. Given with a bundle (either light), the bundle search holds it and solves the rest (the "
          "bracket unless --target gives it, the gains unless given), and the curve fit (white light) and the tone "
          "stage run on the result as after an unpinned search, without re-metering E. Given with an ICC profile, "
          "the single-bracket solver keeps it and solves only the gains; not given there, 1. --brightness moves the "
          "result, a given E too.")
    .scan<'g', float>()
    .default_value(1.0f);
  parser.add_argument("--no-metadata")
    .help("Disable automatic JSON metadata sidecar generation.")
    .default_value(false)
    .implicit_value(true);
  parser.add_argument("--gain_g")
    .help("Gain of the G channel relative to R (with a bundle, 1 renders the film base neutral). Defaults to 1.0. "
          "Given with a bundle (either light), the bundle search and, on white light, the curve fit hold it and solve "
          "the rest; with -E, --target and --gain_b given too there is nothing to search, and the search runs only for "
          "the curve fit (white light) and the tone stage (--tone_stage off, with --fit_curves off on white light, "
          "converts with the given values alone). Given with an ICC profile, it turns the "
          "parameter search off. --tint and --warmth move the result, a given gain too.")
    .scan<'g', float>()
    .default_value(1.0f);
  parser.add_argument("--gain_b")
    .help("Gain of the B channel relative to R (with a bundle, 1 renders the film base "
          "neutral). Defaults to 1.0. Given, as --gain_g.")
    .scan<'g', float>()
    .default_value(1.0f);
  parser.add_argument("--brightness")
    .help("Brightness offset after the parameter search and the curve fit, in stops of the reference grey's "
          "luminance. It moves the result, whether searched or given (-E sets what it starts "
          "from, not the final exposure). It is applied after Auto and the tone curve are fixed: the curve is the one "
          "the conversion without the knobs keeps, applied on top unchanged, so raising brightness can clip highlights "
          "the curve lifts (on 198 test frames, +0.5 put 16 over half a percent of the frame at white, the worst "
          "14.5 %); on a print (--print) it "
          "moves the print's mid grey A while E is held (a density output takes it only with --print, for its CLFs). "
          "Reuses the Auto or DINOv3 result in <output>.json when this build wrote it from the same input files (size "
          "and CRC-32) and the same arguments apart from -o and the knobs; otherwise searches again.")
    .scan<'g', float>()
    .default_value(0.0f);
  parser.add_argument("--tint")
    .help("Tint offset after the parameter search, in CIELAB a* units of the reference grey (negative: green, "
          "positive: magenta). Applied after Auto and the tone curve are fixed, as --brightness. Reuses <output>.json "
          "when it matches.")
    .scan<'g', float>()
    .default_value(0.0f);
  parser.add_argument("--warmth")
    .help("Warmth offset after the parameter search, in CIELAB b* units of the reference grey (negative: blue, "
          "positive: yellow). Applied after Auto and the tone curve are fixed, as --brightness. Reuses <output>.json "
          "when it matches.")
    .scan<'g', float>()
    .default_value(0.0f);
  // A bundle conversion reads the film base from the scan (negicc_core.h: the rebate, else the thinnest film),
  // as the companion application's Auto does, or from a capture of unexposed film (--film_base, below; the film base
  // part of negicc.h).
  parser.add_argument("--film_stock")
    .help("Film stock of the built-in profile bundle and intent adapter: ektar100, portra160 or portra400. Without it "
          "(-p with an ICC profile or a bundle whose name names no stock with an adapter), the parameter search falls "
          "back to the portra400 intent adapter.");
  parser.add_argument("--light_source")
    .help("Scanning light of the built-in profile bundle: tri (narrowband red, green and blue LED; sensor RGB and its "
          "crosstalk correction) or d65 (white; LibRaw's white-light decode to linear Rec.2020). Required for a RAW; "
          "otherwise it follows the input: d65 for a linear DNG or a JPEG, tri for three captures. A TIFF takes "
          "either: with d65 (the default) it is converted to linear Rec.2020 through its ICC profile (else 8 bits are "
          "sRGB and 16 bits linear Rec.2020); with tri it is the scanning camera's linear RGB under the TriLED light "
          "(black subtracted, no white balance or colour matrix), converted with the bundle's crosstalk correction.");
  parser.add_argument("-p", "--film_profile")
    .help("Profile in place of the built-in bundle: a profile bundle JSON with its ICC profiles inside (base64), or "
          "a split bundle's directory (a bundle.json with its ICC profiles beside it, as in profiles/), or a single "
          "ICC profile that applies to the corrected RGB values (for research).");
  parser.add_argument("-P", "--colorspace")
    .help("srgb, srgb-g10 or [ICC profile path]: the corrected RGB is converted using this as the output profile "
          "(an RGB profile). "
          "prophoto: the -P srgb picture, with every decision made on the sRGB render (the search, the curve fit, the "
          "tone stage, the shadow alternative), written in ProPhoto (Elle Stone's LargeRGB-elle-V2-g18 profile, "
          "embedded) without the sRGB gamut's clamp at 0, so the colours sRGB cannot hold are kept. "
          "statusm, rp180 or apd: the output is the negative's density above the film base (Status M, SMPTE RP 180 "
          "printing density, or Academy Printing Density), not a picture; -o's extension picks the file: .dpx (10 "
          "bits; rp180 gives a Cineon file, apd ADX10) or .tif/.tiff (16 bits; apd gives ADX16). apd is written "
          "with the channel factors of SMPTE ST 2065-3. Density takes a "
          "bundle whose density matrices were built in, TriLED or white light. It refuses --target, -E, --gain_g, "
          "--gain_b, recorded --fit_curves curves and a --tone_stage other than auto; --brightness, --tint and "
          "--warmth are refused too, except with --print, where they change no density but move each material's "
          "print search, and so its CLF (they need the bundle's grey_balance_curves). The colour balance the search "
          "finds is recorded in the file, not applied. "
          "On white light without --print the curve fit runs (--fit_curves off turns it off); it changes no pixel and "
          "gives the file's suggested balance. With --print, and on a TriLED bundle, no fit runs, and a --fit_curves "
          "other than auto is refused.");
  parser.add_argument("--print")
    .help("Print the frame on a print material: one built in, or the path of a print material file (a .json file: a "
          "spektrafilm print profile, or a negicc print material file, DESIGN.md \"A print material given as a "
          "file\"). With -P srgb (or another picture output) the output is the print: Auto searches "
          "the print itself (its mid grey A as a continuous printing exposure, E held, then g and b; DESIGN.md, \"The "
          "print's search\") and the conversion renders it there; a print is made by its own search, so --target, -E, "
          "--gain_g and --gain_b are refused with it, and re-running reproduces it. It needs the bundle's "
          "grey_balance_curves. With a density "
          "output (-P statusm, rp180 or apd) the density file is written, and beside it goes a CLF per "
          "material that renders it as that print, as sRGB (<output>.<material>.clf); give it once per print material, "
          "or 'all' for those built in. Each material's print is searched as for a picture output, and its CLF "
          "carries that print's A, g and b. On a white-light bundle the print takes no curve fit. Without a name, "
          "--print lists the print materials built in. Without --print the brackets' chart profiles render the scene.")
    .append();
  parser.add_argument("--print_preflash")
    .help("With --print, pre-flash the print material: a uniform exposure before the picture, as a fraction of the "
          "exposure that prints the material's 18 % grey (0 to 0.1; default 0, none). It softens the highlights and "
          "lowers the paper's white a little; the print's search measures its A with the flash in. On a density output "
          "every material's CLF takes it.")
    .scan<'g', double>()
    .default_value(0.0);
  parser.add_argument("--roi")
    .help("ROI crop in sensor coordinates: x y w h [rot_cw [hflip [vflip]]], or 'auto [h|v]'. 'auto' reads the film "
          "base around a negative's frame; a positive (slide) scan has none, so it usually falls back to the full "
          "visible frame (geometry.roi_source auto_fallback).")
    .nargs(1, 7);
  parser.add_argument("--film_format")
    .help("Film format: 35mm, 645, 6x6, 6x7, 6x9, or auto (the frame detector tries every format). With --roi auto it "
          "is the frame to find (default 35mm); with a given frame, when given, it is the frame the film base is read "
          "around (the rebate; default: every format). The sidecar's cli_equivalent gives the format the "
          "film base was read with whenever its detection used one, given or --roi auto's 35mm, as it gives the frame, "
          "so that its explicit --roi reads the same base.")
    .default_value(std::string("35mm"));
  parser.add_argument("--rot", "--rot_cw")
    .help("Clockwise rotation in degrees (0, 90, 180, 270).")
    .scan<'i', int>()
    .default_value(0);
  parser.add_argument("--hflip")
    .help("Horizontal flip.")
    .default_value(false)
    .implicit_value(true);
  parser.add_argument("--vflip")
    .help("Vertical flip.")
    .default_value(false)
    .implicit_value(true);
  parser.add_argument("-o", "--output")
    .required()
    .help("Output file location.");
  parser.add_argument("--dino")
    .help("Models in place of the built-in ones, as a comma-separated list of <head>:<path> entries, head one of "
          "intent (the intent adapter: adapter.onnx or a directory holding it), neutral (a neutral_head.bin) or tone "
          "(a tone_head.bin); an entry without a head is the intent adapter. Heads not named stay built in. Paths "
          "cannot contain commas; everything after the head's colon is the path.");
  parser.add_argument("--list_profiles")
    .help("List the film stocks and light sources of the built-in profile bundles and exit.")
    .default_value(false)
    .implicit_value(true);
  parser.add_argument("--tone_stage")
    .help("auto (default), on, off, highlights_first, least_total, or a recorded curve: "
          "curve:black,white,gamma,contrast. auto: the tone stage "
          "runs on every bundle conversion with -P srgb or prophoto that is not a print, on white-light and TriLED "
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
          "0.7 to 1.45, contrast 0.7 to 1.5) is refused.")
    .default_value(std::string("auto"));
  parser.add_argument("--dino_backend")
    .help("DINOv3 inference backend: auto (the default), cpu, or gpu (USE_CUDA=1 builds). cpu keeps everything on "
          "the CPU: the network, the search's passes over the frame, and the full-size debayer, pixel-shift merge "
          "and conversion, which a USE_CUDA=1 build otherwise runs on a CUDA device that runs its kernels (see "
          "CUDA_ARCH in the README's build section). On the device a value of the exported picture can differ from "
          "the CPU's by one 16-bit code.")
    .default_value(std::string("auto"));
  parser.add_argument("--check_renderer")
    .help("Check aid (the renderer interface, negicc.h PreviewRenderer): run the bundle search, the "
          "print's search, the curve fit and the tone plan through a renderer that runs each pass on the CPU and "
          "counts it, count every pass of theirs that runs outside it, and print both; exit 1 when one does, or when "
          "no pass ran. On a USE_CUDA=1 build with a CUDA device that runs its kernels, each pass also runs on the GPU "
          "from the same inputs (the search reading the CPU's) and the two are compared: exit 1 when a render's mean "
          "change in L* per pixel or a zone mean exceeds 0.05, a clip share or a histogram bin 0.01 % of the crop, or "
          "a median L* one bin, or a value is not finite. Either failure stops before anything is written. The output "
          "is the CPU's and must equal a conversion whose passes run on the CPU, bit for bit: compare the two outputs "
          "yourself (cmp).")
    .flag();
  parser.add_argument("--probe_intent")
    .help("Measurement aid (for tools that study the search): write what the intent network predicts from chosen "
          "renders of this frame to this JSON file and stop without converting. Renders every metered bracket at its "
          "metered exposure, then each --probe_params set at each --probe_stops offset. With --print on a picture "
          "output the print's search writes the file instead (its mid grey A at each --probe_stops offset; "
          "--probe_params does not apply) and the conversion goes on. Needs the bundle search to run: refused where "
          "it does not (an ICC profile; a bundle with all of --target, -E and the gains given and neither the curve "
          "fit nor the tone stage running; recorded values), and a previous run's <output>.json is not reused with "
          "it.")
    .default_value(std::string(""));
  parser.add_argument("--probe_params")
    .help("With --probe_intent: parameter sets \"target,E,g,b;...\" (target: a bracket's index, an integer; E in the "
          "conversion's units, as -E and a record (<output>.json) give it; the probe file's e is the search's E, the "
          "conversion's E times e_norm on a tri (narrowband RGB) bundle, so divide a value read from it by e_norm "
          "before giving it back). A set whose E, at any --probe_stops offset, lies outside the E range the search "
          "keeps its bracket in is refused before anything is written.")
    .default_value(std::string(""));
  parser.add_argument("--probe_stops")
    .help("With --probe_intent: exposure offsets in stops applied to each --probe_params set, e.g. -0.5 0 0.5.")
    .nargs(1, 16)
    .scan<'g', float>()
    .default_value(std::vector<float>{0.0f});
  parser.add_argument("--dino_iters")
    .help("Maximum iterations for DINOv3 parameter solving. With a bundle: the most fixed-point steps of each "
          "bracket in the scene's search (default 8) and of the print's own search with --print (default 16); a "
          "given value sets both. With a single ICC profile: the single-bracket solver's iterations (default 4).")
    .scan<'i', int>()
    .default_value(4);
  parser.add_argument("--target", "--bundle_target")
    .help("Target index (0-based) or target name in JSON profile bundle. The bundle search runs on that bracket alone "
          "and everything else is as without --target: E and the gains are solved (unless given), and the curve fit "
          "(white light) and the tone stage run. The clip fallback, which only changes the bracket, is left out.")
    .default_value(std::string(""));
  // Fitted G/B input curves (the input curves part of negicc_core.h).
  parser.add_argument("--fit_curves")
    .help("auto (default), off, on, or recorded curves: ref:refG,refB,u_medG,u_medB,aG,kG,aB,kB (one value, comma-"
          "separated; ten numbers, with u_loG,u_loB appended, for a curve held below u_lo). auto: as on wherever on "
          "applies (a white-light bundle search with -P srgb, prophoto or srgb-g10, whether or not --target, -E, "
          "--gain_g or "
          "--gain_b pin part of it), and nothing elsewhere (TriLED, whose curves are the measured ones and are not "
          "fitted; another or no -P), so it can be passed for every scan. on: after the bundle search, fit g, b and G "
          "and B input curves jointly (Levenberg-Marquardt) so the cells the neutral head finds neutral (weighted by "
          "p^2) render grey, pulled at m / (m + 12) of full strength (m the evidence, sum of p^2), and the overall "
          "magenta-green balance agrees with the search's intent field, on the bracket it chose, each candidate at "
          "the E that keeps Auto's grid median L*, then re-meter E on that bracket's profile with its "
          "input tables composed with the curves (the combined profile); "
          "needs a white-light bundle and -P srgb, prophoto or srgb-g10. A given g or b is held by the fit and a "
          "given E is "
          "not re-metered; with --target, -E, --gain_g and --gain_b all given only the curves are fitted. off: "
          "no fit, on a white-light bundle (refused where no fit can run: TriLED, an ICC profile, --print; the tone "
          "stage has its own flag, --tone_stage); a sidecar's cli_equivalent carries it, with "
          "--tone_stage off, when neither ran, so its given values replay as recorded. Recorded curves: "
          "convert through the --target bracket's combined profile with them at the given -E, --gain_g and --gain_b, "
          "without fitting or searching (a sidecar's input_curves; its cli_equivalent writes them in this form with "
          "the bracket, E, g and b); needs --target, -E, --gain_g and --gain_b. The form leads with the refs, which "
          "are positive, because the parser takes a value starting with '-' for an option. The older order "
          "aG,kG,aB,kB,refG,refB,u_medG,u_medB[,u_loG,u_loB] (no prefix) is still read when aG is not negative. "
          "White-light (d65) bundles and -P only.")
    .default_value(std::string("auto"));
  parser.add_argument("--film_base")
    .help("The film base: auto (default), scan, or a capture of unexposed film, <file>[:x,y,w,h]. scan reads it from "
          "the scan (the rebate, else the thinnest film). auto does the same, unless a previous run to this output "
          "read the base from a capture and kept it in <output>.json, with the same inputs, flat field and crosstalk "
          "correction: then that base is taken. A capture is decoded as the scan is (flat field, crosstalk "
          "correction) and scaled to the scan's exposure; x,y,w,h is the region to read in sensor pixels, and "
          "without it the brightest smooth stretch of film on the capture is found. Needs a bundle: a TriLED bundle "
          "takes a Sony CFA RAW; a white-light bundle any RAW, read before and after its colour balance as the scan's "
          "base is, which must record its shutter speed and ISO.")
    .default_value(std::string("auto"));
  // TODO: --flat from an image file (a RAW of the empty gate, as the companion application's flat-field capture
  // takes), not only a flat field .npz measured from one.
  parser.add_argument("--flat")
    .help("Scan flat-field .npz file (measured on the empty gate), applied in sensor coordinates.");
  parser.add_argument("raw_files").nargs(1, 4);

  try {
    parser.parse_args(ac, av);
  } catch (const std::exception& err) {
    std::ostringstream help;
    help << parser;
    log_error("%s\n%s", err.what(), help.str().c_str());
    return 1;
  }
  o.argc = ac;
  o.argv = av;

  o.files = parser.get<std::vector<std::string>>("raw_files");
  const auto& files = o.files;
  if (files.size() == 2 || files.size() > 4) {
    log_error("Give one RAW, DNG, TIFF or JPEG file, three captures (one per light: red, green, blue) "
                    "or the four RAW files of a pixel shift capture\n");
    return 1;
  }
  o.input_mode = files.size() == 3 ? InputMode::kThreeShot
                 : files.size() == 1 && (negicc::is_jpeg_file(files[0]) || !libraw_opens(files[0]))
                     ? InputMode::kRgbFile
                 : files.size() == 1 && is_linear_dng(files[0]) ? InputMode::kLinearDng
                                                                : InputMode::kRaw;
  o.tiff_input = o.input_mode == InputMode::kRgbFile && !negicc::is_jpeg_file(files[0]);
  // The scanning light the input implies, for the built-in bundle when --light_source is not given: a linear DNG, a
  // JPEG or a TIFF is white light, three captures one per light are TriLED. A TIFF also takes tri (camera RGB).
  o.implied_light = o.input_mode == InputMode::kRaw ? nullptr
                    : o.input_mode == InputMode::kThreeShot ? "tri"
                                                            : "d65";
  if (o.input_mode != InputMode::kRaw && parser.is_used("--flat")) {
    log_error("--flat applies to a single CFA RAW or a pixel shift capture\n");
    return 1;
  }
  if (files.size() == 4 && !check_pixel_shift_files(files)) return 1;
  o.dino_iters = parser.get<int>("--dino_iters");
  o.dino_iters_given = parser.is_used("--dino_iters");
  o.probe_intent = parser.get<std::string>("--probe_intent");
  // The probe's sets and offsets do nothing without the probe file they go into.
  for (const char* f : {"--probe_params", "--probe_stops"}) {
    if (parser.is_used(f) && o.probe_intent.empty()) {
      log_error("%s needs --probe_intent: it sets what the probe file records\n", f);
      return 1;
    }
  }
  o.check_renderer = parser.get<bool>("--check_renderer");
  {
    std::stringstream all(parser.get<std::string>("--probe_params"));
    std::string item;
    while (std::getline(all, item, ';')) {
      std::array<float, 4> p{};
      if (item.empty()) continue;
      int target = -1, used = 0;
      if (std::sscanf(item.c_str(), "%d,%f,%f,%f%n", &target, &p[1], &p[2], &p[3], &used) != 4 ||
          used != (int)item.size()) {
        log_error("--probe_params: \"%s\" is not target,E,g,b (target an integer)\n", item.c_str());
        return 1;
      }
      p[0] = (float)target;
      if (!(std::isfinite(p[1]) && p[1] > 0.0f && std::isfinite(p[2]) && p[2] > 0.0f && std::isfinite(p[3]) &&
            p[3] > 0.0f)) {
        log_error("--probe_params: \"%s\": E, g and b must be positive numbers\n", item.c_str());
        return 1;
      }
      o.probe_params.push_back(p);
    }
    o.probe_stops = parser.get<std::vector<float>>("--probe_stops");
    if (o.probe_stops.empty()) o.probe_stops.push_back(0.0f);
    for (const float s : o.probe_stops) {
      if (!std::isfinite(s)) {
        log_error("--probe_stops must be finite numbers\n");
        return 1;
      }
    }
  }
  if (o.dino_iters <= 0) {
    log_error("--dino_iters must be positive (got %d)\n", o.dino_iters);
    return 1;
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
    log_error("--brightness, --tint and --warmth must be finite numbers\n");
    return 1;
  }
  // E and the gains scale the input matrix: given, each must be a finite positive number.
  for (const auto& [name, given, value] : {std::make_tuple("-E", o.exposure_given, o.exposure_comp),
                                           std::make_tuple("--gain_g", o.gain_g_given, o.gain_g),
                                           std::make_tuple("--gain_b", o.gain_b_given, o.gain_b)}) {
    if (given && !(std::isfinite(value) && value > 0.0f)) {
      log_error("%s must be a finite number above 0 (got %g)\n", name, (double)value);
      return 1;
    }
  }
  // The rows of the input matrix: finite numbers.
  for (const auto& [name, row] : {std::make_pair("--r_coeff", &o.r_coeff), std::make_pair("--g_coeff", &o.g_coeff),
                                  std::make_pair("--b_coeff", &o.b_coeff)}) {
    for (const float c : *row) {
      if (!std::isfinite(c)) {
        log_error("%s must be finite numbers\n", name);
        return 1;
      }
    }
  }

  if (parser.is_used("--roi") && !parse_roi(parser.get<std::vector<std::string>>("--roi"), o)) return 1;
  if (parser.is_used("--rot")) {
    o.rot_cw = parser.get<int>("--rot");
  } else if (parser.is_used("--rot_cw")) {
    o.rot_cw = parser.get<int>("--rot_cw");
  }
  if (parser.get<bool>("--hflip")) o.hflip = true;
  if (parser.get<bool>("--vflip")) o.vflip = true;
  if (o.rot_cw % 90 != 0) {
    log_error("Rotation must be a multiple of 90 degrees (got %d)\n", o.rot_cw);
    return 1;
  }
  o.rot_cw = ((o.rot_cw % 360) + 360) % 360;   // 0, 90, 180 or 270: -90 is 270, 360 is 0

  // The film format of the frame detector: --roi auto's search (35mm unless given, as the companion application and the
  // recorded parity cases), and, when given, the film base's frame detection with a given frame. auto asks for every
  // format.
  o.film_format_given = parser.is_used("--film_format");
  const std::string film_format_arg = parser.get<std::string>("--film_format");
  o.film_format = film_format_from_name(film_format_arg);
  if (o.film_format == FILM_FORMAT_AUTO && film_format_arg != "auto") {
    log_error("Invalid --film_format '%s' (must be 35mm, 645, 6x6, 6x7, 6x9, or auto)\n", film_format_arg.c_str());
    return 1;
  }

  if (parser.is_used("--flat")) o.flat = parser.get<std::string>("--flat");
  if (parser.is_used("--film_stock")) o.film_stock = parser.get<std::string>("--film_stock");
  if (parser.is_used("--light_source")) o.light_source = parser.get<std::string>("--light_source");
  if (parser.is_used("--film_profile")) o.film_profile = parser.get<std::string>("--film_profile");
  o.target_given = parser.is_used("--target");
  if (o.target_given) o.target = parser.get<std::string>("--target");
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
          log_error("--fit_curves: '%s' is not a number (give off, auto, on, or "
                    "ref:refG,refB,u_medG,u_medB,aG,kG,aB,kB with u_loG,u_loB appended for a held curve)\n",
                    fc[i].c_str());
          return 1;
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
          log_error("--fit_curves: refG and refB must be positive\n");
          return 1;
        }
      }
    } else {
      log_error("--fit_curves takes off, auto, on, or recorded curves: ref:refG,refB,u_medG,u_medB,aG,kG,aB,kB (eight "
                "comma-separated numbers), ten for a held curve (and u_loG,u_loB)\n");
      return 1;
    }
  }
  if (parser.is_used("--dino")) {
    // Comma-separated entries; in each, a known head name before the first colon is the head and the rest the path,
    // else the whole entry is the intent adapter's path (so "adapter_dir" and drive letters such as "C:\..." keep
    // their meaning). A word of two or more letters before the colon that is not a head is an error.
    const std::string v = parser.get<std::string>("--dino");
    o.dino_arg = v;
    std::stringstream ss(v);
    std::string entry;
    bool seen[3] = {false, false, false};
    const char* heads[3] = {"intent", "neutral", "tone"};
    std::string* dst[3] = {&o.dino_adapter, &o.neutral_head_file, &o.tone_head_file};
    bool any = false;
    while (std::getline(ss, entry, ',')) {
      any = true;
      if (entry.empty()) {
        log_error("--dino: an empty entry in '%s'\n", v.c_str());
        return 1;
      }
      int h = 0;
      std::string path = entry;
      const size_t colon = entry.find(':');
      if (colon != std::string::npos) {
        const std::string name = entry.substr(0, colon);
        int k = -1;
        for (int i = 0; i < 3; ++i)
          if (name == heads[i]) k = i;
        bool word = name.size() >= 2;
        for (char ch : name) word = word && (std::isalpha((unsigned char)ch) || ch == '_');
        if (k >= 0) {
          h = k;
          path = entry.substr(colon + 1);
        } else if (word) {
          log_error("--dino: unknown head '%s' in '%s' (heads: intent, neutral, tone)\n", name.c_str(), entry.c_str());
          return 1;
        }
      }
      if (path.empty()) {
        log_error("--dino: the entry '%s' has no path\n", entry.c_str());
        return 1;
      }
      if (seen[h]) {
        log_error("--dino: the %s head is given twice\n", heads[h]);
        return 1;
      }
      seen[h] = true;
      *dst[h] = path;
    }
    if (!any || (!v.empty() && v.back() == ',')) {
      log_error("--dino: an empty entry in '%s'\n", v.c_str());
      return 1;
    }
  }
  o.dino_backend = parser.get<std::string>("--dino_backend");
  // Recorded numbers after a prefix (which keeps a negative first number from reading as an option).
  // --tone_stage: a mode, or recorded values to replay.
  auto replay = [&](const char* name, const char* prefix, int count, bool& given, double* out) {
    if (!parser.is_used(name)) return true;
    const std::string v = parser.get<std::string>(name);
    if (v == "auto" || v == "on" || v == "off") {
      o.tone_stage = v == "on" ? Options::kToneStageOn : v == "off" ? Options::kToneStageOff : Options::kToneStageAuto;
      return true;
    }
    if (v == "highlights_first" || v == "least_total") {
      o.tone_stage = Options::kToneStageAuto;
      o.tone_fallback = v == "highlights_first" ? kToneFallbackHighlightsFirst : kToneFallbackLeastTotal;
      return true;
    }
    const std::string pre = prefix;
    if (v.compare(0, pre.size(), pre) == 0) {
      const std::vector<std::string> items = split_csv(v.substr(pre.size()));
      bool ok = (int)items.size() == count;
      for (int k = 0; ok && k < count; ++k) ok = parse_number(items[k], out[k]);
      if (ok) {
        given = true;  // nothing is searched or predicted: the recorded values are replayed
        return true;
      }
    }
    log_error("%s takes auto, on, off, highlights_first, least_total, or recorded values: %s followed by %d "
              "comma-separated numbers, not '%s'\n",
              name, prefix, count, v.c_str());
    return false;
  };
  if (!replay("--tone_stage", "curve:", 4, o.tone_replay_given, o.tone_replay)) return 1;
  o.quality = parser.get<int>("--quality");
  o.no_crop = parser.get<bool>("--no_crop");
  o.output = parser.get<std::string>("--output");
  if (parser.is_used("--colorspace")) o.colorspace = parser.get<std::string>("--colorspace");
  o.no_metadata = parser.get<bool>("--no-metadata");

  // --film_base: auto, or <file>[:x,y,w,h]. The region follows the last colon when four whole numbers do.
  {
    const std::string fb = parser.get<std::string>("--film_base");
    if (fb.empty()) {
      log_error("--film_base takes auto, scan or a capture of unexposed film, <file>[:x,y,w,h]\n");
      return 1;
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
            log_error("--film_base: the region x,y,w,h must lie on the sensor with a positive size (got %s)\n",
                      fb.substr(colon + 1).c_str());
            return 1;
          }
          for (int k = 0; k < 4; ++k) o.film_base_roi[k] = (int)v[k];
          o.film_base_roi_given = true;
          o.film_base_file = fb.substr(0, colon);
        } else if (fb.find_first_not_of("0123456789,.-+ ", colon + 1) == std::string::npos) {
          // Numbers after the colon that are not a region: not part of a file name.
          log_error("--film_base: the region after the colon takes four whole numbers, x,y,w,h in sensor pixels "
                    "(got '%s')\n", fb.substr(colon + 1).c_str());
          return 1;
        }
      }
      if (o.input_mode != InputMode::kRaw) {
        log_error("--film_base with a capture applies to a single CFA RAW or a pixel shift capture\n");
        return 1;
      }
    }
  }

  // The output file: a density (-P statusm, rp180, apd) goes to a .dpx or a .tif / .tiff; everything else is a TIFF.
  std::string ext;
  {
    const size_t dot = o.output.find_last_of('.');
    const size_t slash = o.output.find_last_of("/\\");
    if (dot != std::string::npos && (slash == std::string::npos || dot > slash)) ext = o.output.substr(dot);
    for (char& c : ext) c = (char)std::tolower((unsigned char)c);
  }
  for (int m = 0; m < kDensityMeasures; ++m) {
    if (o.colorspace == density_measure_name((DensityMeasure)m)) {
      o.density = true;
      o.density_measure = (DensityMeasure)m;
    }
  }
  if (parser.is_used("--print")) {
    o.prints = parser.get<std::vector<std::string>>("--print");
    // A picture output is one print: one material.
    if (!o.density && (o.prints.size() != 1 || o.prints.front() == "all")) {
      log_error("--print with a picture output renders one print: give one print material (a density output takes "
                "several, or 'all', one CLF each)\n");
      return 1;
    }
    const std::vector<PrintMaterial> known = builtin_print_materials();
    for (const std::string& id : o.prints) {
      // A print material given as a file (a spektrafilm print profile or a negicc print material file) is loaded
      // now, without a bundle (every check of the real load runs; only the matrices for the bundle's film wait for the
      // conversion), so a wrong file stops the run before it starts.
      std::error_code ec;
      const bool print_file = is_print_file(id) && std::filesystem::is_regular_file(id, ec);
      // A path that does not exist is not a file; one that cannot be examined (permission, a link loop, a name too
      // long) is an error.
      if (ec && ec != std::errc::no_such_file_or_directory && ec != std::errc::not_a_directory) {
        log_error("--print %s: %s\n", id.c_str(), ec.message().c_str());
        return 1;
      }
      if (print_file) {
        std::string text, stem, why;
        PrintMaterial material;
        if (!read_print_file(id, text, stem, why) ||
            !load_print_file(text, stem, ProfileBundle(), material, why)) {
          log_error("--print %s: %s\n", id.c_str(), why.c_str());
          return 1;
        }
      }
      bool found = id == "all" || print_file;
      std::string names;
      for (const PrintMaterial& m : known) {
        found = found || m.id == id;
        names += " " + m.id;
      }
      if (!found) {
        log_error("--print %s: no such print material (built in:%s; or the path of a print material file)\n",
                  id.c_str(), names.c_str());
        return 1;
      }
    }
  }
  // --print_preflash: a fraction from 0 to kMaxPrintPreflash, for a print.
  o.print_preflash = parser.get<double>("--print_preflash");
  if (!(o.print_preflash >= 0.0 && o.print_preflash <= kMaxPrintPreflash)) {
    log_error("--print_preflash must be from 0 to %g (a fraction of the exposure that prints the 18 %% grey)\n",
              kMaxPrintPreflash);
    return 1;
  }
  if (parser.is_used("--print_preflash") && o.prints.empty()) {
    log_error("--print_preflash needs --print (it pre-flashes the print material)\n");
    return 1;
  }
  // A print is made by its own search: no given bracket, exposure or gains with --print, on a picture or a density
  // output, so that no print differs silently from its Auto; re-running the same command reproduces it.
  if (!o.prints.empty() && (o.target_given || o.exposure_given || o.gain_g_given || o.gain_b_given)) {
    log_error("--target, -E, --gain_g and --gain_b do not apply with --print: a print is made by its own search, and "
              "re-running reproduces it\n");
    return 1;
  }
  if (!o.density) {
    if (ext == ".dpx") {
      log_error("A .dpx output holds density: give -P statusm, rp180 or apd\n");
      return 1;
    }
    return 0;
  }
  if (ext == ".dpx") {
    o.output_dpx = true;
  } else if (ext != ".tif" && ext != ".tiff") {
    log_error("-P %s writes density to a .dpx (10 bits) or a .tif / .tiff (16 bits) file, by -o's extension (got "
              "'%s')\n", o.colorspace.c_str(), o.output.c_str());
    return 1;
  }
  // Density is the negative as measured: no given bracket, exposure or gains, no curves, no tone stage and no look.
  // --fit_curves off, auto or on is taken here (pipeline.cc refuses it on a TriLED bundle and with
  // --print): on white light without --print the fit gives the file's suggested balance, not its pixels. Recorded
  // curves replay a bracket, E and gains, which a density output does not take.
  {
    struct Refused { const char* flag; bool used; };
    const bool fit_set = o.input_curves_given;
    const bool tone_set = parser.is_used("--tone_stage") && parser.get<std::string>("--tone_stage") != "auto";
    const Refused refused[] = {
        {"--target", o.target_given},
        {"-E", o.exposure_given},
        {"--gain_g", o.gain_g_given},
        {"--gain_b", o.gain_b_given},
        // The knobs move a print's CLF (each material's own print search): they apply with --print.
        {"--brightness", parser.is_used("--brightness") && o.prints.empty()},
        {"--tint", parser.is_used("--tint") && o.prints.empty()},
        {"--warmth", parser.is_used("--warmth") && o.prints.empty()},
        {"--fit_curves", fit_set},
        {"--tone_stage", tone_set},
    };
    for (const Refused& r : refused) {
      if (r.used) {
        log_error("%s does not apply to a density output (-P %s): it writes the negative's density above the film "
                  "base, with no given bracket, exposure, gains, curves, tone stage or look (the knobs apply to its "
                  "print CLFs, with --print)\n", r.flag, o.colorspace.c_str());
        return 1;
      }
    }
  }
  // The conversion takes the film base's merged matrix as it is (convert in pipeline.cc: exposure and gains
  // of 1). The parameter search still runs, as for a picture: its exposure and gains are not applied, they are recorded
  // in the file as a suggested balance (DensityRecord::has_balance in the print part of negicc.h). On a white-light
  // bundle without --print the curve fit runs too (--fit_curves stays auto): its curves are not applied, and its E, g
  // and b are the suggested balance. With --print each material's own print search gives its CLF, with no fit. A
  // narrow-band bundle has no curve fit.
  o.tone_stage = Options::kToneStageOff;
  return 0;
}

// The arguments of a run that decide its result, normalised so that spelling and order do not matter: argv without
// the program name, the output (-o, --output, -oFILE) and the knobs (--brightness, --tint, --warmth); each option under
// its long name (-E and --exposure_comp alike) with its values ("--flag value", "--flag=value" or a short flag's
// attached "-Evalue" alike), the options sorted by name (an option given twice keeps its order), then "--" and the
// positional arguments (the inputs) in their order. Options neg_process does not know keep their own group.
std::vector<std::string> result_args(const std::vector<std::string>& argv) {
  struct Opt {
    const char* shrt;
    const char* lng;
    int arity;  // values; -1: --roi (up to 7 numbers, or auto [h|v]); -16: up to 16 numbers (--probe_stops)
    bool skip;  // the output, the knobs and the development aids (which leave the result as it is)
  };
  static const Opt kOpts[] = {
      {"-C", "--no_crop", 0, false},      {"-q", "--quality", 1, false},        {"-r", "--r_coeff", 3, false},
      {"-g", "--g_coeff", 3, false},      {"-b", "--b_coeff", 3, false},        {"-E", "--exposure_comp", 1, false},
      {"", "--no-metadata", 0, false},    {"", "--gain_g", 1, false},           {"", "--gain_b", 1, false},
      {"", "--brightness", 1, true},      {"", "--tint", 1, true},              {"", "--warmth", 1, true},
      {"", "--film_stock", 1, false},     {"", "--light_source", 1, false},     {"-p", "--film_profile", 1, false},
      {"-P", "--colorspace", 1, false},   {"", "--roi", -1, false},             {"", "--film_format", 1, false},
      {"", "--rot", 1, false},            {"", "--rot_cw", 1, false},           {"", "--hflip", 0, false},
      {"", "--vflip", 0, false},          {"-o", "--output", 1, true},          {"", "--dino", 1, false},
      {"", "--list_profiles", 0, false},  {"", "--dino_backend", 1, false},     {"", "--dino_iters", 1, false},
      {"", "--target", 1, false},         {"", "--bundle_target", 1, false},    {"", "--fit_curves", 1, false},
      {"", "--flat", 1, false},           {"", "--tone_stage", 1, false},       {"", "--film_base", 1, false},
      {"", "--print", 1, false},           {"", "--check_renderer", 0, true},    {"", "--print_preflash", 1, false},
      {"", "--probe_intent", 1, true},    {"", "--probe_params", 1, true},      {"", "--probe_stops", -16, true},
  };
  auto is_number = [](const std::string& t) {
    char* e = nullptr;
    std::strtod(t.c_str(), &e);
    return !t.empty() && e && *e == '\0';
  };
  auto canonical = [](const char* lng) {
    const std::string l = lng;
    return l == "--rot" ? std::string("--rot_cw") : l == "--bundle_target" ? std::string("--target") : l;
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
    const Opt* opt = nullptr;
    for (const Opt& o : kOpts)
      if (flag == o.lng || (o.shrt[0] && flag == o.shrt)) opt = &o;
    std::vector<std::string> g = {opt ? canonical(opt->lng) : flag};
    if (has_attached) g.push_back(attached);
    if (opt && opt->arity < -1) {
      // Up to -arity numbers.
      while ((int)g.size() <= -opt->arity && i + 1 < argv.size() && is_number(argv[i + 1])) g.push_back(argv[++i]);
    } else if (opt && opt->arity < 0) {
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
      for (int k = (int)g.size() - 1; k < opt->arity && i + 1 < argv.size(); ++k) g.push_back(argv[++i]);
    }
    if (opt && opt->skip) continue;
    // A turn is one of 0, 90, 180 and 270 however it was written (-90 is 270, 360 is 0), as parse_options keeps it:
    // --rot_cw's value and --roi's fifth number.
    auto turn = [](std::string& v) {
      char* e = nullptr;
      const long t = std::strtol(v.c_str(), &e, 10);
      if (!v.empty() && e && *e == '\0' && t % 90 == 0) v = std::to_string(((t % 360) + 360) % 360);
    };
    if (g[0] == "--rot_cw" && g.size() == 2) turn(g[1]);
    if (g[0] == "--roi" && g.size() >= 6 && g[1] != "auto") turn(g[5]);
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

// ====================================================================================================================
// The program
// How neg_process is meant to be used, and main, which runs the pipeline's stages in turn.
// ====================================================================================================================

#if !(LIBRAW_COMPILE_CHECK_VERSION_NOTLESS(0, 21))
#error This code requires LibRaw 0.21+ (vendored in 3rd_party/libraw)
#endif

// How neg_process is meant to be used, by capture (to move to the docs later):
//
// - A single RAW captured under the narrowband RGB LED (tri) or white (d65) light, e.g.
//     neg_process --film_stock portra400 --light_source tri --roi 1700 0 6686 6376 -o out.tif scan.ARW
//   A tri bundle (input_space camera_raw_rgb) converts the sensor RGB with its crosstalk correction; -r, -g and -b
//   override it with one measured for this capture. A d65 bundle (rec2020_linear) converts LibRaw's white-light decode
//   (the camera's daylight white balance and colour matrix, to linear Rec.2020) with no crosstalk correction, as
//   the companion application does, so it takes no -r, -g or -b, and no pixel shift. -p overrides the bundle with a
//   bundle JSON from the companion application (e.g. to test parity with it) or a single ICC profile (for research).
// - Four RAW files of a Sony A7R IV 4-shot pixel shift capture, merged into one image, the same way.
// - A linear (demosaiced) DNG, e.g. a film scanner's, decoded by LibRaw as a RAW is: camera RGB and the bundle's
//   crosstalk correction for a tri bundle, the DNG's colour data to linear Rec.2020 for a d65 bundle. A fourth
//   sample per pixel (a scanner's infrared) is left out.
// - An RGB TIFF (8 or 16 bits) or JPEG, with a d65 bundle: converted to linear Rec.2020 through its embedded ICC
//   profile (the inputs part of negicc.h); without one, 8-bit data is taken as sRGB and 16-bit data as linear Rec.2020.
// - Three images, each captured under one of the red, green and blue lights (RAWs, DNGs or TIFFs, the same size):
//     neg_process --film_stock portra400 --light_source tri -o out.tif red.ARW green.ARW blue.ARW
//   R comes from the first, G from the second and B from the third (a grey TIFF gives its one channel), each scaled
//   to the first capture's exposure when all three record theirs. There is no crosstalk between the lights to
//   correct, so the correction is the identity (-r, -g and -b give another). --flat applies to RAWs only.
//
// With a bundle, the film base is read from the scan itself, as the companion application's Auto reads it (the film
// base detector part of negicc_core.h): the unexposed film beside the frame (the rebate or a gap between frames) when
// the frame detector finds it, else the thinnest film on the scan; the bundle's when neither gives one. The sidecar's
// film_base records which.
//
// The parameter search (the calibration bracket, the exposure and the gains, solved with DINOv3 intent) runs
// whenever a profile is given. With a bundle, on either light, --target, -E, --gain_g and --gain_b pin what they give
// and the same search solves the rest, with the tone stage (and on white light the curve fit) after it (--tone_stage
// off and --fit_curves off leave them out; with all four given and both off the conversion takes the values as
// given). With an ICC profile, --gain_g or --gain_b turns the search off, and -E keeps the exposure as given and
// solves only the gains (the single-bracket solver).
// The search sees the frame --roi gives or --roi auto finds, on the half-size image.
//
// --roi auto [h|v] finds the frame to crop (the frame detector part of negicc_core.h): 35mm, 645, 6x6, 6x7 or 6x9 film
// on bare light, in a strip holder or in a frame holder, tilted up to 5 degrees, partial neighbour frames beside it.
// --film_format gives the format (more accurate than trying each); h or v gives the strip direction. The detection
// reads the RAW's CFA mosaic in place before anything is decoded, and only the frame is decoded, e.g.
//     neg_process --film_stock portra400 --light_source tri --target 0 --roi auto --film_format 6x7 -o out.tif scan.ARW
int main(int ac, char* av[]) {
#ifdef __GLIBC__
  // glibc gives each thread that allocates an arena of its own, and each arena reserves 64 MB of address space ahead
  // of use (HEAP_MAX_SIZE on a 64-bit system). Under a limited address space (ulimit -v) those reservations run out
  // before the memory does: at the default thread count a 2 GB limit was reached before the input was read. With a
  // limit, the threads share the one main arena, which reserves nothing ahead, so memory that runs out is refused
  // where it is allocated (an input too large for it is refused with its size).
  struct rlimit as_limit;
  if (getrlimit(RLIMIT_AS, &as_limit) == 0 && as_limit.rlim_cur != RLIM_INFINITY) mallopt(M_ARENA_MAX, 1);
#endif
  Options o;
  if (const int r = parse_options(ac, av, o)) return r < 0 ? 0 : r;
  negicc::apply_default_thread_count();  // at most 16 threads, unless OMP_NUM_THREADS is set
  // A failed step on the GPU, a pass of the search or a full-size step, throws negicc::GpuError; nothing else is
  // meant to throw. It ends the conversion before the picture is written.
  try {
    Setup s;
    if (prepare(o, s)) return 1;
    Scan scan;
    if (decode(o, s, scan)) return 1;
    if (finish_search_passes(o, s)) return 1;
    Conversion c;
    if (begin_conversion(o, s, c)) return 1;
    const std::unique_ptr<Backend> backend_owner = make_backend(o);
    Backend& backend = *backend_owner;
    if (render(o, s, scan, backend)) return 1;
    if (solve(o, s, scan, c)) return 1;
    if (convert(o, s, scan, c, backend)) return 1;
    return write(o, s, scan, c);
  } catch (const negicc::GpuError& e) {
    log_error("%s (a step on the GPU failed: --dino_backend cpu keeps everything on the CPU)\n", e.what());
    return 1;
  } catch (const std::exception& e) {
    log_error("%s\n", e.what());
    return 1;
  }
}
