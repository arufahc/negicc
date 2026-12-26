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

// The film base read from the scan itself, and from a capture of unexposed film (negicc.h includes it).

#ifndef NEGICC_FILM_BASE_H
#define NEGICC_FILM_BASE_H

#include <array>
#include <string>
#include <vector>

#include "preprocess/frame_detector.h"
#include "preprocess/rgb_view.h"

namespace negicc {

// ====================================================================================================================
// Film base detector: the film base read from the scan itself
// ====================================================================================================================

// The film base of a scan read from the scan itself, for Auto when no film base is given. neg_process and
// the companion application both call detect_film_base, so the two pick the same base.
//
//  1. rebate: the frame detector (run in the frame detector part above on the RAW's mosaic) finds a flat patch of
//     unexposed film next to the frame (an inter-frame gap or the rebate) and validates it (the spread of its green
//     density). The base is the median per channel of the half-size decode over the inner part of that patch. The base
//     is the thinnest film on the scan, so a patch the scan's thinnest film (2.) outshines by more than kRebateMargin
//     stops in a channel is picture, not base, and is not taken. Nor is a patch the sensor clipped (more than
//     kBaseClipFraction of its pixels at kSensorClip of the white level in a channel): clipped film reads the clip,
//     not the base.
//  2. statistics: else the thinnest film on the scan: the 99.5th percentile per channel of the film pixels of the
//     half-size decode reduced to kBaseWorkSize pixels, with bare light and black holder masked out. In sensor units
//     the same percentile read before the flat field at kSensorClip of the white level in a channel means the film's
//     thinnest part clipped: the base read from it is the clip (thinnest_clipped). On a decode in
//     sensor units (TriLED) bare light is what the sensor clipped in all three channels: light is brighter than the
//     base in every channel, while film near the clip clips first in its brightest channel, and the base is nearly
//     neutral in the camera's channels, so colour does not tell thin film from light. On a white-light decode
//     (Rec.2020, white-balanced) bare light is a part clipped in a channel (its maxima at a plateau) whose median blue
//     is above the film's 99.5th percentile of blue, with the bright unclipped light connected to it, or a neutral
//     part bluer than the orange film: film transmits no more blue than its base, so a flat stretch of film that
//     forms a plateau is not taken for light.
//
// The white-light arithmetic follows the companion application's frame detection (downsample, classify) and its film
// base reading, as numpy 2 and OpenCV compute them, float32 where they are float32.
// The base is in the conversion's film base space: the decode through the crosstalk matrix (none for a white-light
// decode, already linear Rec.2020). The scan is its own base capture (the same exposure).

// A capture of unexposed film (--film_base <file>[:x,y,w,h]), which read_film_base_capture (the film base part of
// negicc.h) decodes as the scan's half-size view is, is read on that view by film_base_from_capture: over the region
// given in sensor pixels, or, when none is given, over a region found on the capture, which is seldom perfectly clean
// (dust, scratches, the holder's edge, a sprocket hole, part of a picture):
//   1. the whole frame is split into square tiles, kBaseTileGrid along its longer side, small enough that a strip of
//      rebate beside a picture holds whole tiles; each tile's median per channel and the spread of its green density
//      (the median absolute deviation times kMadToSigma) are taken;
//   2. tiles with clipped photosites are dropped (clipping is counted on the mosaic as recorded, before the flat
//      field, which moves the levels), and tiles whose spread stands out: above kBaseTileMaxSpread and above
//      kBaseSpreadFactor times the median tile's (dust, scratches, edges; a grainy film is uneven in every tile alike,
//      which the median allows for);
//   3. tiles whose colour is not the film base's are dropped: through the crosstalk matrix, G/R and B/R must lie
//      within kBaseColourTol (density) of the bundle's film base. Bare light beside the film is brighter than the
//      base and not orange. On white light, whose lamp may be warmer than the profile's, only a tile less orange
//      than the base by more than kBaseColourTol is dropped;
//   4. of the rest, the brightest group is kept: going down from the brightest tile, the first whose green has enough
//      tiles within kBaseTileMargin (density) of it (kBaseMinTiles, and one tile in kBaseMinShare). The base is the
//      thinnest film, so darker tiles are picture or shadow, whatever share of the frame they cover. The group is
//      then taken again around its own median;
//   5. of that group, the largest piece of touching tiles is kept when it is large enough: one stretch of film (a
//      rebate strip) and not film of the same level elsewhere in the frame;
//   6. the base is the median, per channel, of the kept tiles' medians.
// With no such group the thinnest film on the capture is taken (the statistics, 2. above); with nothing usable, or a
// clipped result, the capture is refused. On a white-light capture the statistics mask bare light both ways: what the
// sensor clipped in all three channels on the mosaic as recorded (as on TriLED), and the white-light decode's light
// (as on a white-light scan); the clipping of the result is counted on the mosaic as recorded.
// A white-light capture is read a second time on its decode balanced by the gains the first reading gives (as the
// scan's own base is): over the given region, over the kept tiles themselves (the median of their medians, each
// tile's clipping counted again), or as the thinnest film again with the same masks.
//
// The thresholds of steps 2 to 4 were set on simulated captures. The tile size and steps 4 and 5 were set on seven
// captures of Portra 400 frames with a rebate strip at one edge (2026-10-04), where the search agrees with the
// station's hand-marked base to 0.005 density on five; on two it reads the strip on the other side of the picture,
// which a region given by hand reads 0.01 to 0.03 density brighter than the marked one.

constexpr int kBaseTileGrid = 96;             // square tiles along the longer side (fewer when they would be under 8
                                              // pixels)
constexpr int kBaseMinTiles = 8;              // tiles that must agree, and at least ...
constexpr int kBaseMinShare = 200;            // ... one tile in this many
constexpr double kBaseTileMaxSpread = 0.03;   // density: a tile's green spread up to which it is smooth whatever the
                                              // rest
constexpr double kBaseSpreadFactor = 1.5;     // ... and up to this many times the median tile's spread
constexpr double kBaseTileMargin = 0.02;      // density: how far from the group's brightest tile a kept tile may lie
constexpr double kBaseColourTol = 0.25;       // density: how far a tile's G/R and B/R may lie from the bundle's base

struct FilmBaseCapture {
  double rgb[3] = {0.0, 0.0, 0.0};         // the film base: through the crosstalk matrix, at the scan's exposure
  double decode_rgb[3] = {0.0, 0.0, 0.0};  // as the capture's half-size decode gives it, at the capture's exposure
  int roi[4] = {0, 0, 0, 0};               // the region read (x, y, w, h in sensor pixels): the given one, or the kept
                                           // tiles' bounding box
  std::vector<std::array<int, 4>> kept_tiles;  // with the tiles: the kept tiles (x, y, w, h in half-size pixels)
  std::string roi_source;                  // "given", "tiles" or "statistics"
  int tiles_kept = 0, tiles_total = 0;     // with the tiles
  double spread_density = 0.0;             // the spread of the kept tiles' green medians (a given region: of its
                                           // pixels)
  double shutter_s = 0.0, iso = 0.0;       // the capture's exposure
  double exposure_scale = 1.0;             // scan exposure / capture exposure, which rgb carries
  // The same region's base on the half-size view without the flat field (black subtracted, at the capture's
  // exposure), for the frame detector; 0 when the base came from the capture's statistics (no region).
  double unflat_decode_rgb[3] = {0.0, 0.0, 0.0};
};

constexpr double kBasePatchInset = 0.15;  // fraction of the patch's box dropped on each side (its edges blend)
constexpr int kBaseMinSamples = 32;       // pixels the inner box must hold
constexpr float kSensorClip = 0.98f;      // a sample at or above this fraction of the white level (before the flat
                                          // field, but after it on the LibRaw path with --flat) is clipped
constexpr double kBaseClipFraction = 0.001;  // a patch, tile or region with more clipped pixels is clipped
constexpr double kRebateMargin = 0.5;     // stops: the thinnest film may exceed a base patch by at most this
constexpr double kBasePercentile = 99.5;  // per-channel percentile of film pixels taken as the film base (the
                                          // statistics' step; also the print's floor on a base that is not a capture,
                                          // the rebate included: print_floor_factor)
constexpr int kBaseWorkSize = 512;        // long side (px) of the image the thinnest film is read on
constexpr float kBaseMinFrameConf = 0.5f; // the detection's confidence below which its patch is not used (the frame
                                          // detection neg_process falls back from at the same level)

constexpr const char* kFilmBaseSourceRebate = "rebate";
constexpr const char* kFilmBaseSourceStatistics = "statistics";

struct FilmBaseDetection {
  bool found = false;
  std::string source;                 // kFilmBaseSourceRebate or kFilmBaseSourceStatistics when found
  bool is_rebate() const { return found && source == kFilmBaseSourceRebate; }
  double rgb[3] = {0.0, 0.0, 0.0};    // the film base: decode_rgb through the crosstalk matrix
  double decode_rgb[3] = {0.0, 0.0, 0.0};  // in the half-size decode's units
  float thinnest[3] = {0.0f, 0.0f, 0.0f};  // the thinnest film (2.), in the decode's units
  bool rebate_clipped = false;        // the frame detector's patch was refused because the sensor clipped it
  bool thinnest_clipped = false;      // sensor units: the thinnest film (2.), read before the flat field, is at the
                                      // sensor's clip in a channel, so a base read from it is the clip
  bool has_box = false;               // source rebate: the sampled patch in the half-size decode (x, y, w, h)
  int box[4] = {0, 0, 0, 0};
  // The frame detector's record (when it ran): its reason, its patch's green density spread, its frame confidence,
  // whether the bare light is clipped, and how far the thinnest film outshines the patch (stops, max over channels).
  bool has_detector = false;
  std::string reason;
  float std_d = 0.0f;
  float frame_conf = 0.0f;
  bool light_clipped = false;
  bool has_outshone = false;
  double thinnest_over_patch_stops = 0.0;
};

// The thinnest film on the half-size decode |half| of a TriLED scan or capture (step 2. above), in its units. |white|
// is the clipping level of its samples before the flat field (black subtracted, in their units). |at_clip| (when
// given): whether that film, read on the same pixels before the flat field, is at the sensor's clip in a channel
// (FilmBaseDetection::thinnest_clipped). 0, 0, 0 (and not at the clip) when half is not valid().
void thinnest_film_base(const RgbView& half, float white, float out[3], bool* at_clip = nullptr);

// The same on the half-size white-light decode |half| of a capture: |recorded| is the same pixels as the sensor
// recorded them (black subtracted, before the white balance and the flat field) and |white| their clipping level.
// Bare light is the white-light decode's light, as on a white-light scan, and what the sensor clipped on |recorded| in
// all three channels; |at_clip| is read on |recorded|. 0, 0, 0 (and not at the clip) when either view is not valid() or
// the two differ in size.
void thinnest_white_light_capture_film_base(const RgbView& half, const RgbView& recorded, float white, float out[3],
                                            bool* at_clip = nullptr);

// The film base of the scan whose half-size decode (flat field applied) is |half|. |det| is the frame detector's
// result on the full image of sensor_w x sensor_h pixels (a single RAW's mosaic, a linear DNG's RGB, or a white-light
// RGB file's RGB; null when there is none: TriLED RGB files, three captures); its patch is used only when the
// detection succeeded with confidence at least kBaseMinFrameConf. |crosstalk| the 3x3 row-major crosstalk matrix (null
// for none: a white-light decode). |white| is the clipping level of half's samples before its flat field (black
// subtracted, in their units; unused on a white-light decode). False (out.found false) when neither step gives a
// positive, finite base; out still carries the detector's record. False with nothing read when half is not valid().
bool detect_film_base(const RgbView& half, const FrameDetection* det, int sensor_w, int sensor_h,
                      const double* crosstalk, float white, FilmBaseDetection& out);

// Whether a frame detection on an RGB file (TIFF/JPEG, which may already be cropped with no film border) has enough
// physical strip evidence to trust its rebate patch and print-floor crop: requires a complete frame, physical
// non-picture film bounds (holder, bare light, strip end, or sprockets: det.has_hard_bound), confidence at least
// kBaseMinFrameConf, and no weak_transverse_edges doubt. Prevents cropped pictures with smooth edge bands (dusk sky,
// studio backdrop, dark wall) from being sampled as film rebate.
bool rgb_rebate_detection_trusted(const FrameDetection& det);

// Diagnostic metadata for an uncalibrated white-light C-41 RGB file (an untagged 16-bit linear TIFF decoded as
// "tiff:linear", or an RGB file whose film base has a pre-neutralized / missing physical orange mask).
struct UncalibratedRgbInfo {
  bool active = false;
  bool untagged_linear = false;
  bool pre_neutralized = false;
  bool no_rebate = false;
  double base_rg = 0.0, base_bg = 0.0, base_rb = 0.0;
  double bundle_rg = 0.0, bundle_bg = 0.0, bundle_rb = 0.0;
};

// Classifies a white-light RGB file against a bundle's physical film base. Built-in D65 C-41 orange-mask bundles have
// base R/B in 2.73..3.36 (threshold bundle_rb > 2.0 excludes neutral/B&W bundles). An RGB file is marked active when
// it is an untagged 16-bit linear TIFF (input_source == "tiff:linear", where to_linear_rec2020 must assume linear
// Rec.2020; 8-bit untagged TIFF/JPEG decode as standard sRGB and only trigger if pre-neutralized) or its detected base
// has R/B < 1.6 (below the geometric midpoint between neutral 1.0 and 2.73, catching pre-neutralized 1.0..1.3 masks).
UncalibratedRgbInfo classify_uncalibrated_rgb(const std::string& input_source, const FilmBaseDetection& film_base,
                                              const int bundle_film_base_rgb[3]);

// Damped log-density span pre-conditioning for uncalibrated white-light C-41 RGB files without a detected bare film
// rebate (untagged 16-bit linear TIFFs or pre-neutralized scans whose per-channel density spans may carry unknown
// device gammas or primary mismatches). Operates in log2-density space anchored at film_base_rgb (pixels >= base stay
// unchanged), normalizes differential channel spans partway (base damping 0.50, smoothly gated to 0 when the smallest
// channel span is <= 0.45 stops so low-dynamic-range/night scenes stay untouched) toward ref_ratio (the bundle's
// neutral light-density slope ratios), and applies a C1-smooth high-density knee above P95 so extreme highlights never
// over-stretch.
struct RgbSpanPrecondition {
  bool applied = false;
  double film_base_rgb[3] = {0.0, 0.0, 0.0};
  double ref_ratio[3] = {1.0, 1.0, 1.0};
  double span[3] = {0.0, 0.0, 0.0};   // P95 - P5 optical density in stops (inner 90% crop)
  double d95[3] = {0.0, 0.0, 0.0};    // P95 optical density in stops (knee start)
  double eff_damp = 0.0;              // effective damping after low-span smoothstep gate
  double alpha[3] = {1.0, 1.0, 1.0};  // differential density-slope scale per channel
  double knee_delta = 1.0;            // stops above d95 over which slope relaxes smoothly to 1.0
};

// Estimates span pre-conditioning parameters from the oriented frame view |frame| (using exact per-channel histograms
// over its inner 90% crop, invariant to rotation/flip), anchored at |film_base_rgb| and normalized toward |ref_ratio|.
// Nothing is applied (applied == false) where the smallest span is at or below 0.45 stops, where a channel's P95
// density is above 12 stops (samples at or near zero: a clipped channel, a holder, a border painted black), or where
// every alpha is within 0.001 of 1; span and d95 hold what was read in each case. Every pixel of the inner crop counts
// as picture: a holder or a dark border that covers more than 5% of it and reads less than 12 stops below the base
// sets the P95 density in place of the picture (measured on a neutral ramp at the reference slopes: 7% of the rows at
// code 40 on a base of 21331, 12157, 6537 gave alpha 0.85, 1.01, 1.17), so the frame given should hold the picture
// alone.
RgbSpanPrecondition estimate_rgb_span_precondition(const RgbView& frame, const double film_base_rgb[3],
                                                   const double ref_ratio[3]);

// Applies |p| in-place to |count| interleaved 16-bit pixels (|channels| >= 3 samples per pixel, e.g. 3 or LibRaw's 4)
// via exact 65536-entry monotonic 1D channel LUTs. No-op when !p.applied.
void apply_rgb_span_precondition(const RgbSpanPrecondition& p, uint16_t* pixels, size_t count, int channels);

// The film base of a capture of unexposed film (above) on its half-size view: |view| with the flat field, which the
// levels are read from, and |raw_view| the same mosaic without it, which the clipping is counted on; src_w x src_h the
// capture's photosites and |white_level| their clipping level (black subtracted). roi: the region in sensor pixels, or
// null to find it by the tiles, else to take the thinnest film (thinnest_film_base). crosstalk, expected_base: as
// read_film_base_capture's. |white_light|: the view is a white-light decode (linear Rec.2020). |path| names the
// capture in err and in warnings (nothing is read from it). Resets out, then sets its decode_rgb, roi, roi_source,
// tiles_kept and tiles_total (0 unless the tiles found the region), spread_density, and kept_tiles with the tiles.
// False with err, and out as reset, on views that are not valid() or differ in size, a sensor under 2 x 2 photosites
// or larger than twice the views, a white level that is not finite or not above 0, a region off the sensor, without
// light or clipped, or a capture with no usable film.
bool film_base_from_capture(const RgbView& view, const RgbView& raw_view, int src_w, int src_h, float white_level,
                            const int* roi, const double* crosstalk, const double* expected_base,
                            const std::string& path, FilmBaseCapture& out, std::string& err, bool white_light = false);

// The film base over the kept tiles of a capture (FilmBaseCapture::kept_tiles) read again on |view|: the median, per
// channel, of the tiles' medians. |raw_view| and |white_level| as film_base_from_capture's, for each tile's clipping.
// Resets decode_rgb, then sets it. False with err, and decode_rgb as reset, on views that are not valid() or differ in
// size, a white level that is not finite or not above 0, a tile not of positive size or not within the views, or a
// tile that holds no light or is clipped.
bool film_base_over_tiles(const RgbView& view, const RgbView& raw_view, float white_level,
                          const std::vector<std::array<int, 4>>& tiles, const std::string& path, double decode_rgb[3],
                          std::string& err);

}  // namespace negicc

#endif  // NEGICC_FILM_BASE_H
