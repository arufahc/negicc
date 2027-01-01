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

// neg_process's command line (neg_process's own; negicc.h does not include it).

#ifndef NEGICC_OPTIONS_H
#define NEGICC_OPTIONS_H

#include <array>
#include <string>
#include <vector>

#include "preprocess/frame_detector.h"
#include "print/film_stock.h"
#include "print/grey_balance.h"
#include "print/light_adapt.h"
#include "print/print_material.h"
#include "profiles/profile_bundle.h"
#include "input/rgb_input.h"
#include "search/tone_stage.h"
#include "search/fit_curves.h"
#include "convert/skin_stage.h"

// ====================================================================================================================
// Options: declarations
// ====================================================================================================================

// neg_process's command line: the options, parsed and checked on their own (what needs the profile is checked by
// prepare, cli/pipeline.h).

struct Options {
  int argc = 0;
  char** argv = nullptr;                       // the command line, for the sidecar

  // Input
  std::vector<std::string> files;              // one RAW, DNG, TIFF or JPEG, three captures, or a pixel shift's four
  negicc::InputMode input_mode = negicc::InputMode::kRaw;
  bool tiff_input = false;                     // one TIFF: camera RGB with a tri bundle, else Rec.2020
  const char* implied_light = nullptr;         // the light the input implies ("tri", "d65"), nullptr for a RAW
  int quality = -1;                            // --quality
  bool no_crop = false;                        // --no_crop
  std::string flat;                            // --flat, empty when not given
  std::string input_profile;                   // --input_profile, empty when not given

  // Profile
  std::string film_stock, light_source, film_profile;  // --film_stock, --light_source, -p (empty when not given)
  // --light_source tri,<key>=<value>,...: the RGB light of the scan, when it is not the profile's (light_source is
  // the name alone).
  bool tri_light_given = false;
  negicc::TriLight tri_light;
  std::string target;                          // --target, empty when not given
  bool target_given = false;
  // --material: what the input is. c41 (the default) is a scan of a colour negative developed in C-41: its film base,
  // its orange mask and its inversion through the film stock's profiles. virtual is a photograph of a scene (one
  // camera RAW), exposed on --film_stock's film as a virtual negative (input/virtual_negative.h) and printed on
  // --print's material (run_virtual, cli/pipeline.h); film_exposure (--film_exposure) is the stops the film gets over
  // what lays the camera's mid grey on the film's.
  enum Material { kMaterialC41, kMaterialVirtual };
  Material material = kMaterialC41;
  float film_exposure = 0.0f;

  // Conversion parameters
  std::vector<float> r_coeff, g_coeff, b_coeff;  // -r, -g, -b
  bool row_given[3] = {false, false, false};
  float exposure_comp = 1.0f;                  // -E
  bool exposure_given = false;                 // -E (the search keeps it)
  float gain_g = 1.0f, gain_b = 1.0f;          // --gain_g, --gain_b (the search holds them)
  bool gain_g_given = false, gain_b_given = false;
  float brightness = 0.0f;                     // --brightness (stops of the grey's luminance)
  float tint = 0.0f;                           // --tint (a* of the grey)
  float warmth = 0.0f;                         // --warmth (b* of the grey)
  bool knobs_given = false;                    // --brightness, --tint or --warmth given

  // Geometry
  int roi[4] = {0, 0, 0, 0};                   // --roi x y w h (sensor pixels)
  bool has_roi = false, roi_auto = false;      // --roi given as numbers / as 'auto'
  char roi_axis_hint = 0;                      // --roi auto h|v
  negicc::FilmFormat film_format = negicc::FILM_35MM;          // --film_format
  bool film_format_given = false;              // --film_format was given (else 35mm for --roi auto)
  int rot_cw = 0;                              // --rot_cw (or the --roi's fifth value)
  bool hflip = false, vflip = false;

  // Parameter search
  // --dino: the intent adapter (an adapter.onnx or its directory) and the neutral, tone and skin heads' files that
  // replace the built-in ones; empty: the built-in one. dino_arg is --dino's value as given, which the replay line repeats.
  std::string dino_arg, dino_adapter, neutral_head_file, tone_head_file, skin_head_file;
  // The tone stage (the tone stage part of negicc.h). --tone_stage auto (the default) runs it after every bundle
  // search with -P srgb, on white light and TriLED alike, whether or not the curve fit runs; on does the same and is an
  // error where it does not apply; off turns it off. curve:black,white,gamma,contrast (ToneCurve) replays a recorded
  // curve (a sidecar's cli_equivalent), with given values and no search. highlights_first and least_total run it as
  // auto does, with their own rule where no share of the moves holds both ends (tone_fallback; auto and on keep the
  // shadows first).
  enum ToneStageMode { kToneStageAuto, kToneStageOn, kToneStageOff };
  ToneStageMode tone_stage = kToneStageAuto;
  negicc::ToneClipFallback tone_fallback = negicc::kToneFallbackShadowsFirst;
  bool tone_replay_given = false;
  double tone_replay[4] = {};
  std::string dino_backend = "auto";
  int dino_iters = 4;
  bool check_renderer = false;   // --check_renderer: the bundle search's passes through a counting renderer
  // --probe_intent FILE, --probe_params "t,E,g,b;...", --probe_stops s [s ...]: a measurement aid
  // (ParamSearchOptions::probe_path). The search writes the network's predictions for chosen renders to
  // FILE and neg_process stops without converting (the print's search writes it and the conversion goes on).
  std::string probe_intent;
  std::vector<std::array<float, 4>> probe_params;
  std::vector<float> probe_stops = {0.0f};
  bool dino_iters_given = false;

  // Fitted G/B input curves (the input curves part of negicc.h). --fit_curves auto (the default) fits them on
  // every white-light bundle search with -P srgb or srgb-g10, given parameters or not, and nowhere else (TriLED, whose
  // curves are the measured ones; another or no -P); on does the same and is an error where it does not apply; off
  // turns the fit off. The tone stage has its own flag.
  enum FitCurvesMode { kFitCurvesAuto, kFitCurvesOn, kFitCurvesOff };
  FitCurvesMode fit_curves = kFitCurvesAuto;
  bool input_curves_given = false;             // recorded curves given to --fit_curves (replayed, not fitted)
  negicc::InputCurves input_curves;

  // The CLUT fit toward the intent field (--fit_clut; fit_clut.h ClutFit): auto (the default) on every
  // white-light print, on does it on any print, off turns it off (pipeline.cc fit_clut_runs).
  enum FitClutMode { kFitClutAuto, kFitClutOn, kFitClutOff };
  FitClutMode fit_clut = kFitClutAuto;

  // The film base (--film_base): auto (the default: a base capture's values kept in <output>.json by a previous run,
  // else read from the scan), or a capture of unexposed film, with the region to read it over (x y w h in sensor
  // pixels) when given after a colon; without one the region is found on the capture (the film base part of
  // negicc.h).
  std::string film_base_file;                  // empty: auto, or scan
  bool film_base_scan = false;                 // --film_base scan: read from the scan, whatever <output>.json holds
  bool film_base_roi_given = false;
  int film_base_roi[4] = {0, 0, 0, 0};

  // Output
  std::string output;                          // -o
  std::string colorspace;                      // -P, empty when not given
  // -P statusm, rp180 or apd: the output is the negative's density above the film base in that measure, not a
  // picture. -o's extension gives the container: .dpx (10 bits, code = 95 + 500 D) or .tif / .tiff (16 bits,
  // code = 1520 + 8000 D).
  bool density = false;
  negicc::DensityMeasure density_measure = negicc::kDensityStatusM;
  bool output_dpx = false;
  // --print: the print material (a built-in id, or the path of a spektrafilm print profile) and its settings
  // (split_print_value): with a picture output the print the conversion renders; with a density output the print of
  // the CLF written beside the file. An empty material: no --print.
  negicc::PrintChoice print;
  // A picture output (-P srgb, clay, large, srgb-g10 or an ICC profile) prints by default: on kDefaultPrintMaterial, as
  // --print with it does, when neither --print nor --scene is given (print_default, with the material in
  // default_print). A profile that cannot print (an ICC profile, a bundle without grey_balance_curves) writes the scene
  // picture instead, with a warning (prepare, cli/pipeline.h). --scene: the scene picture, through the brackets' chart
  // profiles; the scene's own options (--target, -E, the gains, recorded curves, --tone_stage) need it with a picture
  // output.
  bool scene = false;                          // --scene
  bool print_default = false;                  // the print is the default one (o.print stays empty)
  // kDefaultPrintMaterial, split as --print's value is, for every picture output without --print (with --scene too: a
  // scene picture takes its exposure from that print's search).
  negicc::PrintChoice default_print;
  bool no_metadata = false;

  // --skin: the skin stage (convert/skin_stage.h) on a picture output, after the conversion and the tone stage. Its
  // settings move the picture's skin through a mask of it and nothing else: lightness (stops), saturation (a fraction
  // of chroma) and hue (degrees) in skin_move; portra, the move of hue and chroma toward the skin of the Portra 400
  // intent field, at skin_portra_strength; mask_out, the file the mask is written to as a green overlay on the
  // picture (skin_mask_out, a TIFF or a JPEG by its name); mask_in, such an overlay with a person's corrections
  // painted on it, read before the mask is used (skin_mask_in). skin_arg is the value as given, which the record
  // repeats.
  bool skin = false;
  std::string skin_arg;
  negicc::SkinMove skin_move;
  bool skin_portra = false;
  float skin_portra_strength = 1.0f;
  std::string skin_mask_out, skin_mask_in;
};

// The file --skin mask_out writes, by its name's ending (any case): .tif or .tiff, .jpg or .jpeg.
bool skin_overlay_is_tiff(const std::string& path);
bool skin_overlay_is_jpeg(const std::string& path);

// The ranges of --skin's settings.
inline constexpr float kSkinLightnessMax = 2.0f;    // stops, either way
inline constexpr float kSkinSaturationMax = 1.0f;   // of chroma, either way
inline constexpr float kSkinHueMax = 20.0f;         // degrees, either way

// The print material a picture output prints on when neither --print nor --scene is given.
inline constexpr const char* kDefaultPrintMaterial = "kodak_portra_endura";

// Parses and checks the command line into o: 0 to convert, 1 on an error (reported), -1 when there is nothing more to
// do (--list_profiles, which it prints after loading each built-in bundle; one that cannot be read is an error).
int parse_options(int ac, char* av[], Options& o);

// The arguments of a run that decide its result, normalised so that spelling and order do not matter (options.cc,
// beside parse_options; a previous run's sidecar is reused only when its argv gives the same, pipeline.cc).
std::vector<std::string> result_args(const std::vector<std::string>& argv);

#endif  // NEGICC_OPTIONS_H
