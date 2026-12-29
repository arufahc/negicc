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

// neg_process's RAW input through LibRaw: the white-light balance, the geometry, the RAW decode and the film base
// capture (negicc.h includes it).

#ifndef NEGICC_RAW_INPUT_H
#define NEGICC_RAW_INPUT_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "libraw/libraw.h"
#include "preprocess/film_base.h"
#include "preprocess/flat_field.h"
#include "preprocess/frame_detector.h"

namespace negicc {

// ====================================================================================================================
// White-light balance: the film-base balance of the white-light decode (LibRaw)
// ====================================================================================================================

// The film-base balance of the white-light decode: gains on the camera's own channels, applied to the mosaic before
// the camera matrix. Defined inline here; neg_process (raw_input.cc, load_raw) and the companion application (its
// CapturedImage decode) balance a scan the same way because both use this code.

// The gains for the camera channels that put the film base |base| (linear Rec.2020, as the white-light decode of proc
// gives it) on the profile's film base |profile_base|: K = (M^-1 profile_base) / (M^-1 base) per channel, M the camera
// matrix the decode applies (rec2020_rgb x rgb_cam), divided by its largest so no channel is raised and nothing new
// clips. k is left as it is when either base has a camera channel that is not positive, or when a gain is not a finite
// positive number (a base so extreme that the arithmetic overflows or underflows), or when the camera matrix's
// determinant is 0 or not finite. (A camera matrix of rank 2 whose determinant is rounding residue still passes; the
// gains it gives then lie within a few 1e-4 of 1.)
//
// Why before the matrix: a light of another colour than the profile's gives the base another colour in the camera's
// own channels. Corrected after the matrix has mixed them, the matrix's negative terms drive dense areas below zero
// (clamped: blue shadows and skies with a warm light). And the profile's patches were read as Rec.2020 divided by
// the calibration scan's base, which is M with its rows divided by that base: dividing by another scan's base scales
// the rows by another vector, while after these gains every scan's base is the profile's. For the calibration scan
// itself K is 1.
inline void film_base_balance_gains(const LibRaw& proc, const double base[3], const int profile_base[3], float k[3]) {
  // M = rec2020_rgb x rgb_cam, as LibRaw's convert_to_rgb builds it for output_color 8.
  double m[3][3];
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      m[i][j] = 0;
      for (int n = 0; n < 3; ++n) m[i][j] += LibRaw_constants::rec2020_rgb[i][n] * proc.imgdata.color.rgb_cam[n][j];
    }
  // adj = det(M) M^-1 (the adjugate). The determinant cancels in the ratio of the two bases; it only gives the sign.
  double adj[3][3];
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      adj[j][i] = m[(i + 1) % 3][(j + 1) % 3] * m[(i + 2) % 3][(j + 2) % 3] -
                  m[(i + 1) % 3][(j + 2) % 3] * m[(i + 2) % 3][(j + 1) % 3];
  const double det = m[0][0] * adj[0][0] + m[0][1] * adj[1][0] + m[0][2] * adj[2][0];
  if (!std::isfinite(det) || det == 0.0) return;   // no inverse: k as it is
  double gain[3];
  for (int c = 0; c < 3; ++c) {
    double cam = 0, cam_profile = 0;  // the two bases in camera channel c, each times det(M)
    for (int j = 0; j < 3; ++j) {
      cam += adj[c][j] * base[j];
      cam_profile += adj[c][j] * profile_base[j];
    }
    if (!(cam / det > 0 && cam_profile / det > 0)) return;
    gain[c] = cam_profile / cam;
    if (!(std::isfinite(gain[c]) && gain[c] > 0)) return;
  }
  const double largest = std::max({gain[0], gain[1], gain[2]});
  float out[3];
  for (int c = 0; c < 3; ++c) {
    out[c] = (float)(gain[c] / largest);
    if (!(out[c] > 0)) return;
  }
  for (int c = 0; c < 3; ++c) k[c] = out[c];
}

// Multiplies the white-light mosaic (black-subtracted and white-balanced in place, as raw_input.cc's
// prepare_white_light_mosaic leaves it) by k, per camera channel. A CFA mosaic holds one sample a
// photosite, of the photosite's colour; a linear DNG holds three or four a pixel, R, G and B first.
// Each product is rounded and held in the samples' range, 0 to 65535 (0 for one that is not a number), so a gain
// above 1, negative or not finite cannot overflow a sample. The mosaic is left as it is when proc holds none, or when
// a photosite of the CFA has no colour of the camera's channels (a sensor without a colour filter array).
inline void scale_white_light_mosaic(LibRaw* proc, const float k[3]) {
  const auto& S = proc->imgdata.sizes;
  const auto& R = proc->imgdata.rawdata;
  const int samples = R.raw_image ? 1 : R.color4_image ? 4 : 3;
  uint16_t* raw = R.raw_image      ? R.raw_image
                  : R.color4_image ? &R.color4_image[0][0]
                  : R.color3_image ? &R.color3_image[0][0]
                                   : nullptr;   // no mosaic
  if (!raw) return;
  const size_t pitch = S.raw_pitch / 2 / samples;  // pixels per row of the raw buffer
  float tile[36];  // the gain of each photosite of a 6x6 CFA tile (Bayer repeats every 2, X-Trans every 6)
  for (int r = 0; samples == 1 && r < 6; ++r)
    for (int c = 0; c < 6; ++c) {
      const int colour = proc->COLOR(r, c);
      if (colour < 0 || colour > 3) return;
      tile[r * 6 + c] = k[colour == 3 ? 1 : colour];  // 3 is the second green
    }
  auto scaled = [](uint16_t v, float gain) {
    const float s = std::nearbyint(v * gain);
    return s > 0.0f ? (uint16_t)std::min(s, (float)UINT16_MAX) : (uint16_t)0;
  };
  #pragma omp parallel for schedule(static)
  for (int y = 0; y < S.height; ++y) {
    uint16_t* p = raw + ((size_t)(y + S.top_margin) * pitch + S.left_margin) * samples;
    for (int x = 0; x < S.width; ++x, p += samples) {
      if (samples == 1) {
        p[0] = scaled(p[0], tile[(y % 6) * 6 + x % 6]);
      } else {
        for (int c = 0; c < 3; ++c) p[c] = scaled(p[c], k[c]);
      }
    }
  }
}

// ====================================================================================================================
// Inputs: geometry, RAW decoding with LibRaw, TIFF and JPEG files, multi-file inputs
// ====================================================================================================================

// neg_process's inputs: image geometry (rotation, cropping, the --roi auto fallback), RAW decoding with LibRaw
// (load_raw), TIFF and JPEG files, and the inputs besides one RAW (an RGB file, three captures one per light).

// --------------------------------------------------------------------------------------------------------------------
// Geometry
// neg_process's image geometry: rotation, cropping and turning a decoded LibRaw image, rectangles, and the frame
// detection fallback of --roi auto.
// --------------------------------------------------------------------------------------------------------------------

// Below this frame detection confidence neg_process warns, sets frame_detection.low_confidence, and falls back to the
// full visible sensor frame (geometry.roi_source = "auto_fallback").
constexpr float kLowFrameConfidence = 0.5f;

// A 180-degree rotation is both flips; leaves rot_cw 0, 90 or 270.
void normalize_rotation(int& rot_cw, bool& hflip, bool& vflip);
// Extracts a sub-rectangle (rx, ry, rw, rh) of proc's decoded image (imgdata.image), turned by rot_cw and flipped,
// in place of it. False when the rectangle is outside the image or memory runs out.
bool extract_roi_and_transform(LibRaw* proc, int rx, int ry, int rw, int rh, int rot_cw, bool hflip, bool vflip);
// Moves rect (x, y, w, h) inside bw x bh, shrinking it only when it is larger.
void clamp_rect(int r[4], int bw, int bh);

// detect_film_frame, but a failure (a lens-cap or blank frame, an image too small to analyse) is a low-confidence
// result: ok false with a reason, conf 0, so --roi auto takes the full visible frame like any other low confidence.
// base: the film base given (detect_film_frame_given_base), or null.
void detect_frame_or_fallback(const FilmImage& mosaic, const FrameDetectionParams& params, FrameDetection& det,
                              const double* base = nullptr);

// --------------------------------------------------------------------------------------------------------------------
// RAW decoding
// neg_process's RAW decoding with LibRaw: the camera checks, the mosaic as the frame detector reads it, the black
// subtraction of the zero-copy CFA path, and load_raw (LibRaw's decode: camera RGB, Rec.2020 or the white-light
// decode of a d65 bundle; also a linear DNG).
// --------------------------------------------------------------------------------------------------------------------

// 4-shot pixel shift merge is only available with Sony A7RM4 camera.
bool is_sony_a7rm4(LibRaw* proc);
// Checks if the camera has Sony Bayer RGGB CFA geometry.
bool is_sony_cfa_geometry(LibRaw* proc);
// The four files of a Sony 4-shot pixel shift capture, validated by the group tags the camera writes into their
// makernotes (LibRaw: PixelShiftGroupID, nShotsInPixelShiftGroup, numInPixelShiftGroup).
struct PixelShiftTags {
  unsigned group_id = 0;
  int shots_in_group = 0;  // nShotsInPixelShiftGroup
  int num_in_group = 0;    // numInPixelShiftGroup, 1 for the first shot
  bool present() const { return shots_in_group > 0 && num_in_group > 0; }
};

enum class PixelShiftGroupCheck { kNoTags, kOk, kBad };

// kNoTags: none of the four files carries group tags (the caller falls back to the file counters). kOk: one group of
// four shots, given in shot order. kBad: err says why (some files tagged and some not, different groups, a group of
// another size, shots out of order or repeated).
inline PixelShiftGroupCheck check_pixel_shift_group(const PixelShiftTags tags[4], std::string& err) {
  int n_present = 0;
  for (int i = 0; i < 4; ++i) n_present += tags[i].present() ? 1 : 0;
  if (n_present == 0) return PixelShiftGroupCheck::kNoTags;
  if (n_present != 4) {
    err = "only some of the 4 files carry pixel shift group tags";
    return PixelShiftGroupCheck::kBad;
  }
  for (int i = 0; i < 4; ++i) {
    if (tags[i].group_id != tags[0].group_id) {
      err = "the 4 files belong to different pixel shift groups";
      return PixelShiftGroupCheck::kBad;
    }
    if (tags[i].shots_in_group != 4) {
      err = "the files belong to a pixel shift group of " + std::to_string(tags[i].shots_in_group) +
            " shots, not 4";
      return PixelShiftGroupCheck::kBad;
    }
    if (tags[i].num_in_group != i + 1) {
      err = "4-shot pixel shift files are out of frame order (file " + std::to_string(i + 1) + " is shot " +
            std::to_string(tags[i].num_in_group) + " of its group)";
      return PixelShiftGroupCheck::kBad;
    }
  }
  return PixelShiftGroupCheck::kOk;
}

// Opens a RAW or DNG file into proc, repairing leading spaces in UniqueCameraModel (e.g. SilverFast DNGs) if needed.
int open_raw_file(LibRaw* proc, const std::string& fn);
// Opens and unpacks a RAW or DNG file into proc (open_raw_file, then unpack()). LIBRAW_FILE_UNSUPPORTED, with the
// reason on stderr, for a sensor whose photosites are not a square grid (45-degree or non-square pixels) and for an
// X-Trans pattern holding a colour other than 0, 1 and 2; LIBRAW_DATA_ERROR for a file whose levels fail
// raw_levels_valid.
int open_and_unpack_raw_file(LibRaw* proc, const std::string& fn);
// Whether the black and white levels of the unpacked proc are what its 16-bit samples can hold: the white level
// (maximum) within 1 to 65535, each black (black, cblack[0..3], the cblack[6..] pattern and a DNG's black levels as
// the file gives them) within 0 to 65535, and the largest black of a photosite below the white level. False, with
// the level named on stderr (fn names the file), when not.
bool raw_levels_valid(const LibRaw& proc, const std::string& fn);

// Called with a LibRaw whose imgdata.image holds the half-size image of its RAW (read_half_size): iwidth x iheight
// pixels, row-major, LibRaw's 4 channels each (R, G, B in the first three); a point (x, y) of the RAW is (x / 2, y / 2)
// there. False fails the load.
using HalfSizeAnalysis = std::function<bool(const LibRaw& proc)>;

// Called by load_raw's white-light decode with its first half-size image (as HalfSizeAnalysis sees it). Leaves in k
// the gains for the camera's R, G and B channels that the mosaic takes before the camera matrix
// (film_base_balance_gains, the white-light balance above); k comes in as 1, 1, 1, which leaves the mosaic as it is.
using ChannelBalance = std::function<void(const LibRaw& half, float k[3])>;


// Called by load_raw with the unpacked RAW in proc (imgdata.rawdata.raw_image holds the CFA mosaic, margins
// included), before the half-size analysis and the decode. Sets roi to the region to decode (x, y, w, h in the
// visible sensor area, imgdata.sizes.width x height), as --roi would; false fails the load.
using RawRegionFinder = std::function<bool(LibRaw& proc, int roi[4])>;

// How load_raw decodes a RAW to RGB.
enum class RawDecode {
  kRec2020,     // LibRaw to linear Rec.2020 with unit channel multipliers (no profile bundle, no -r -g -b)
  kCameraRgb,   // sensor RGB, unit channel multipliers: a camera_raw_rgb (TriLED) bundle or -r -g -b
  kWhiteLight,  // a rec2020_linear (D65) bundle: prepare_white_light_mosaic, then decode_white_light
};

// The unpacked CFA mosaic of proc as the frame detector reads it, in place (no copy): rawdata.raw_image from its
// first visible photosite (top_margin, left_margin), raw_pitch / 2 elements per row; the R, G and B lattices take one
// photosite of their colour per 2x2 (Bayer) or 6x6 (X-Trans) cell, each with its black level (black + cblack[colour])
// subtracted; maximum - black is the clipping point. A monochrome RAW is its one plane three times. False when proc
// holds no mosaic (e.g. a linear DNG) or when its margins put the visible area outside the raw buffer.
//
// When LibRaw holds the black level as a cblack[6..] pattern (cblack[4] rows x cblack[5] columns, indexed by the
// visible row and column as prepare_white_light_mosaic applies it), each lattice's black also takes the pattern's mean
// over the pattern entries its photosites land on: the rows y0 + j * step and columns x0 + i * step, modulo the
// pattern size. When the pattern period divides the CFA period (the usual case) that is the single entry at the
// lattice's phase, exactly the black of every photosite of the lattice; otherwise it is the mean over the lattice.
bool film_image_from_raw(LibRaw& proc, FilmImage& img);

// Step 1 of the zero-copy CFA path: subtracts each channel's black in place on the unpacked CFA mosaic, and gives the
// white level above black.
bool subtract_cfa_black_in_place(LibRaw* proc, float& out_white_level);

// Explicit two-phase RAW decode session: opens and unpacks the RAW, lets the caller inspect the unpacked mosaic
// (frame detection) and set the ROI, optionally prepares a half-size view (with white-light channel balancing) so
// analysis and transform synthesis run directly in the caller's control flow without callback inversion, and releases
// the half-size buffer before full-resolution demosaicing to keep peak RSS bounded.
class RawInputSession {
 public:
  RawInputSession() = default;
  ~RawInputSession();
  RawInputSession(const RawInputSession&) = delete;
  RawInputSession& operator=(const RawInputSession&) = delete;
  RawInputSession(RawInputSession&&) noexcept = default;
  RawInputSession& operator=(RawInputSession&&) noexcept = default;

  // Opens and unpacks |fn| (or takes ownership of an already-unpacked |unpacked_proc|). Returns false on error
  // (destroying any owned LibRaw, including |unpacked_proc|).
  bool open(const std::string& fn, bool debayer, RawDecode decode = RawDecode::kRec2020,
            const negicc::FlatField* flat = nullptr, LibRaw* unpacked_proc = nullptr);

  bool is_open() const { return proc_ != nullptr; }
  bool is_white_light() const { return white_light_; }

  // The unpacked LibRaw instance (valid between open() and decode_full()). Use for frame detection before set_roi().
  LibRaw& raw() { return *proc_; }
  const LibRaw& raw() const { return *proc_; }

  // Sets and clamps the decode ROI (or resolves the RAW's inset crop when |roi| is null, debayer is true, and |crop|
  // is true). Fails immediately when the region falls outside sensor boundaries.
  bool set_roi(const int* roi, bool crop);

  // Prepares the half-size view of the unpacked RAW (white-light half-size decode, or CFA half-size readout with
  // flat-field coordination). Call before reading half_size().
  bool prepare_half_size();

  // For white-light sessions with an active half-size view: scales the mosaic by |k| and re-decodes the half-size view
  // when any channel gain differs from 1. No-op (returns true) when k is {1, 1, 1} or not white light.
  bool apply_white_light_balance(const float k[3]);

  // The prepared half-size LibRaw image (valid between prepare_half_size() and release_half_size()/decode_full()).
  const LibRaw& half_size() const { return *proc_; }
  bool has_half_size() const { return half_size_active_; }

  // Releases the half-size image buffer (restoring sensor state and applying any deferred flat field) before full
  // demosaicing. Also called automatically by decode_full().
  bool release_half_size();

  // Completes full-resolution demosaicing/cropping and transfers ownership of the decoded LibRaw. Returns null on
  // failure.
  std::unique_ptr<LibRaw> decode_full(int qual);

 private:
  bool apply_cfa_flat();
  void free_white_light_half();

  std::unique_ptr<LibRaw> proc_;
  std::string fn_;
  bool debayer_ = false;
  RawDecode decode_ = RawDecode::kRec2020;
  bool white_light_ = false;
  const negicc::FlatField* flat_ = nullptr;
  bool has_roi_ = false;
  int roi_box_[4] = {0, 0, 0, 0};
  bool white_light_prepared_ = false;
  bool cfa_prepared_ = false;
  bool half_before_flat_ = false;
  bool half_size_active_ = false;
  bool maximum_overridden_ = false;
  float flat_white_ = 0.0f;
  unsigned recorded_maximum_ = 0;
};

// Load a RAW file and decode it into linear values.
//
// If |debayer| is true, interpolation is performed to generate missing pixels
// from the color filter array (usually a bayer pattern). Otherwise, the linear
// RGB values will have missing pixels and will not be scaled to 16-bit. If the
// sensor produces 14-bit files, then a scale factor of 4 needs to be applied,
// this is needed only when merging pixel-shift images.
//
// |qual| chooses the debayer algorithm used. If qual < 0 (default), auto
// selection is performed: grain-aware demosaicing is used when Sony CFA geometry
// is detected on camera-RGB paths, otherwise falling back to AHD (qual = 3).
// Explicit qual >= 0 forces LibRaw's built-in demosaic algorithms (0 is bilinear,
// 3 is AHD, 4 is DCB, 12 is AAHD).
//
// When |crop| is false, the entire RAW file is used, disregarding aspect ratio
// and cropbox specified in the RAW metadata. When it is true and there is no roi, a debayered decode cuts the RAW's
// inset crop (inset_crop) as it cuts an roi.
//
// |decode| picks the colour path of a debayered decode (RawDecode); kWhiteLight decodes with LibRaw's AHD
// demosaic (or qual when it is >= 0), never grain-aware.
//
// |analyse|, when set, is called with the half-size image of the RAW before it is decoded: LibRaw's half-size readout
// of the mosaic (read_half_size), or for kWhiteLight its half-size white-light decode, in the same space as the
// output.
//
// |balance|, when set along with analyse, is called for kWhiteLight with a first half-size decode. When it gives gains
// other than 1, the mosaic's camera channels are multiplied by them and the half size is decoded again for analyse; the
// output is decoded from the same balanced mosaic. Other decodes ignore it.
//
// |find_region|, when set, is called on the unpacked mosaic first and gives the region to decode in place of roi
// (--roi auto: the detected frame), so that the analysis and the decode see only that region. A finder that leaves
// the region empty (width or height 0) only looked at the mosaic, and roi stays.
LibRaw* load_raw(const std::string& fn, bool debayer, int qual, bool crop,
                 RawDecode decode = RawDecode::kRec2020, const int* roi = nullptr,
                 const HalfSizeAnalysis& analyse = {}, const ChannelBalance& balance = {},
                 const RawRegionFinder& find_region = {},
                 const negicc::FlatField* flat = nullptr,
                 LibRaw* unpacked_proc = nullptr);

// A scene RAW (--material virtual): a photograph of a scene, not a scan of film. Decoded by LibRaw to linear ROMM
// RGB (ISO 22028-2), 16 bits, with the camera's white balance as shot and its colour matrix, the highlights cut at the sensor's
// white and no brightening, so that 65535 is the sensor's clip; demosaiced with qual (below 0: AHD); turned as the
// camera recorded it was held. The image is in imgdata.image (iwidth x iheight, LibRaw's 4 samples a pixel).
// jpeg_luminance (when given) gets the linear luminance of the camera's own JPEG inside the file
// (jpeg_inner_luminance), empty with why in jpeg_why when the file holds none that can be read: the camera's anchor
// reads it (camera_anchor.h). Null, with the reason on stderr, for a file that cannot be decoded.
LibRaw* load_scene_raw(const std::string& fn, int qual, std::vector<float>* jpeg_luminance = nullptr,
                       std::string* jpeg_why = nullptr);

// The RAW's inset crop as left, top, width and height in the visible image (sizes.width x sizes.height, after the
// margins), when the RAW gives one that is not the whole image. Its right and bottom edges are not clamped to the image.
bool inset_crop(const LibRaw& r, int box[4]);

// Whether load_raw's decode through LibRaw with a flat field (not white light) decodes the half-size image its
// analysis reads before the flat divides the mosaic: when the visible mosaic is even, so the half-size image is the
// flat's half size. The analysis then reads that image through the flat (an RgbView carrying it), as the CFA path
// does; otherwise the flat divided the mosaic first.
bool flat_after_half_size(const LibRaw& r);

// ====================================================================================================================
// Film base: declarations
// ====================================================================================================================

// The film base read from a capture of unexposed film (--film_base <file>[:x,y,w,h]), in place of the base read from
// the scan itself (the film base detector part of negicc.h).
//
// The capture is decoded as the scan's half-size view is: a Sony CFA RAW, black subtracted, its 2x2 cells as RGB,
// with the flat field. The base is read over a region of it, taken through the crosstalk matrix and scaled to the
// scan's exposure, which gives it in the conversion's film base space, as a base read from the scan is.
// The region and the base on it are read on that view by film_base_from_capture (the film base detector part of
// negicc.h, with FilmBaseCapture and the tiles' thresholds).

// The exposure of a scan or a film base capture whose file records none (Scan::scan_exposure,
// read_film_base_capture): 1/8 s at ISO 100.
constexpr double kDefaultScanShutterS = 0.125, kDefaultScanIso = 100.0;

// Reads the film base from the capture at path. roi: the region in sensor pixels, or null to find it. flat: the scan's
// flat field (null for none). crosstalk: the 3x3 row-major crosstalk matrix (null for none). expected_base: the
// bundle's film base through the crosstalk matrix, whose colour the tiles are held to (null: no colour test).
// scan_shutter_s, scan_iso: the scan's exposure. False with err on a file that cannot be read, a capture that is not a
// Sony CFA RAW, a region off the sensor or clipped, a capture with no usable film, or a base that is not positive and
// finite after the crosstalk correction and the exposure scale.
bool read_film_base_capture(const std::string& path, const int* roi, const negicc::FlatFieldPtr& flat,
                            const double* crosstalk, const double* expected_base, double scan_shutter_s,
                            double scan_iso, FilmBaseCapture& out, std::string& err);

// The same for a white-light (rec2020_linear) bundle, whose decode reads the scan's base twice (load_raw,
// ChannelBalance): any RAW LibRaw reads with a 3-colour Bayer or X-Trans mosaic, decoded as the white-light scan is
// (black subtracted, white-balanced, the flat field, LibRaw's half size to linear Rec.2020). out holds the first
// reading, on that decode, over the region (given, else the tiles or the thinnest film as read_film_base_capture
// finds them): decode_rgb at the capture's exposure and rgb at the scan's, the base that sets the camera channels'
// gains (film_base_balance_gains to profile_base). balanced_decode_rgb and balanced_rgb hold the second: the mosaic
// balanced by those gains and decoded again, read over the same region or kept tiles (or as the thinnest film again),
// the base the conversion takes. The clipping is counted on LibRaw's half-size readout of the mosaic as recorded.
// False with err on a file that cannot be read, a capture that records no shutter speed or ISO, a mosaic that is not
// 3-colour Bayer or X-Trans, a region off the sensor or clipped, a capture with no usable film, or a base that is not
// positive and finite.
bool read_white_light_film_base_capture(const std::string& path, const int* roi, const negicc::FlatFieldPtr& flat,
                                        const double* expected_base, const int profile_base[3], double scan_shutter_s,
                                        double scan_iso, FilmBaseCapture& out, double balanced_decode_rgb[3],
                                        double balanced_rgb[3], std::string& err);

// The flat field --flat gives: a flat field .npz (load_flat_field_file; a ZIP archive), or else an image of the empty
// gate, a RAW that LibRaw reads with a 3-colour Bayer or X-Trans mosaic, taken by the camera of the scans at their
// sensor size and read as their mosaic is (black subtracted, sensor coordinates), from which the flat field is measured
// (measure_flat_field, with the clip at kSensorClip of the white level). measured, when the image was a RAW, is set to
// what was found in it. Null with err on a file that cannot be read or does not give a flat field.
FlatFieldPtr read_flat_field(const std::string& path, std::optional<FlatMeasurement>& measured, std::string& err);

}  // namespace negicc

#endif  // NEGICC_RAW_INPUT_H
