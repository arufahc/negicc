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

// neg_process's inputs besides a RAW: TIFF and JPEG files and three captures (negicc.h includes it).

#ifndef NEGICC_RGB_INPUT_H
#define NEGICC_RGB_INPUT_H

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "preprocess/frame_detector.h"
#include "input/raw_input.h"

namespace negicc {

// --------------------------------------------------------------------------------------------------------------------
// TIFF and JPEG files
// Non-RAW inputs of neg_process: TIFF (libtiff) and JPEG (libjpeg-turbo) files read into 16-bit samples, and their
// conversion to the linear Rec.2020 a rec2020_linear (d65) bundle converts (Little-CMS).
// --------------------------------------------------------------------------------------------------------------------

// A decoded TIFF or JPEG: width x height pixels of `channels` interleaved samples (1, grey, or 3, RGB; a TIFF's
// extra samples such as alpha are dropped), scaled to 0..65535 (8-bit samples times 257).
struct RgbImage {
  int width = 0;
  int height = 0;
  int channels = 0;
  int bits = 0;                  // bits per sample in the file: 8 or 16
  std::vector<uint16_t> pixels;  // width * height * channels
  std::vector<uint8_t> icc;      // the file's embedded ICC profile, empty when it has none
  std::string xmp;               // a TIFF's XMP metadata packet, empty when it has none (read_jpeg reads none)
};

// True when the file starts with a JPEG signature.
bool is_jpeg_file(const std::string& path);

// Reads an 8- or 16-bit unsigned-integer TIFF (strips or tiles, chunky or planar, any codec libtiff is built with:
// none, LZW, Deflate, PackBits, JPEG, ...), RGB or grey (min-is-black). False with err set otherwise.
bool read_tiff(const std::string& path, RgbImage& out, std::string& err);

// Reads a TIFF's Make (271) and Model (272) tags from the header alone, with trailing ASCII whitespace trimmed.
// Leaves make and model empty when the tags are absent or the file is not a TIFF.
void read_tiff_camera(const std::string& path, std::string& make, std::string& model);

// Reads a baseline or progressive JPEG as RGB (a grey JPEG is expanded to RGB), with its ICC profile (APP2).
bool read_jpeg(const std::string& path, RgbImage& out, std::string& err);

// The linear luminance (Rec.709 weights of the sRGB codes decoded, 0 to 1) of a JPEG held in memory, over its inner
// area (5 % cut from each side, as the camera's anchor was measured: camera_anchor.h), decoded at the largest of
// libjpeg's reductions (1/2, 1/4, 1/8) that leaves its long side at 1600 pixels or more. A scene RAW's embedded
// JPEG, for the camera's anchor (load_scene_raw). False with why in err for data that is not a JPEG libjpeg decodes.
bool jpeg_inner_luminance(const unsigned char* data, size_t size, std::vector<float>& luminance, std::string& err);

// True when `name` names a built-in input colour profile for --input_profile: srgb, srgb-g10 (alias srgb-linear),
// rec2020 (ITU-R BT.2020), rec2020-g10 (alias rec2020-linear), clay, or large.
bool is_builtin_input_profile(const std::string& name);

// Checks that `input_profile` (empty for none, a built-in name, or a path to an RGB ICC profile file) can be opened
// and transformed to linear Rec.2020. False with why in `err` otherwise.
bool validate_input_profile(const std::string& input_profile, std::string& err);

// Converts an RGB image in place to linear Rec.2020 (D65 white), relative colorimetric.
// When `input_profile` is non-empty (a built-in name or an RGB ICC file path), refuses files that already have an
// embedded ICC profile and converts through `input_profile` (setting `source` to "input_profile:<name>" or
// "input_profile:icc"). When `input_profile` is empty, converts through the embedded ICC profile ("icc"), or takes
// untagged 8-bit data as sRGB ("srgb"); untagged 16-bit data fails with an error asking for --input_profile or
// --light_source tri. When the image's XMP metadata indicates invertible Adobe Camera Raw tone curves baked in
// (crs:AlreadyApplied="True", e.g. Adobe Standard / Adobe Color), those curves are inverted in float32 linear ProPhoto
// RGB before converting to linear Rec.2020 (see input/acr_linearize.h) and "+acr" is appended to `source`.
bool to_linear_rec2020(RgbImage& img, std::string& source, std::string& err,
                       const std::string& input_profile = {});

// --------------------------------------------------------------------------------------------------------------------
// Inputs besides one RAW
// neg_process's inputs besides one RAW: the input modes, and loading an RGB TIFF or JPEG or three captures, one per
// light, into a LibRaw image as load_raw leaves a decoded RAW.
// --------------------------------------------------------------------------------------------------------------------

// The inputs neg_process reads besides one RAW (or the four of a pixel shift).
enum class InputMode {
  kRaw,        // a CFA RAW or DNG (load_raw)
  kLinearDng,  // a linear (demosaiced) DNG, e.g. a film scanner's: load_raw too, white light (d65) only
  kRgbFile,    // an RGB TIFF or JPEG (read_tiff, read_jpeg): linear Rec.2020 (d65), or a TIFF of linear camera RGB
               // (tri)
  kThreeShot,  // three captures, one under each of the red, green and blue lights: RAWs, DNGs or TIFFs (tri)
};

// True when LibRaw opens the file (a RAW or a DNG; the header only).
bool libraw_opens(const std::string& path);
// True when the file is a DNG with no CFA (its pixels already demosaiced; the header only).
bool is_linear_dng(const std::string& path);

// Explicit two-phase RGB / three-shot decode session: opens the file(s) and resolves ROI/frame detection, optionally
// prepares a half-size view so analysis and transform synthesis run directly in the caller's control flow without
// callback inversion, releases the half-size buffer before cropping, and yields the full-resolution LibRaw image.
class RgbInputSession {
 public:
  RgbInputSession() = default;
  ~RgbInputSession();
  RgbInputSession(const RgbInputSession&) = delete;
  RgbInputSession& operator=(const RgbInputSession&) = delete;
  RgbInputSession(RgbInputSession&&) noexcept = default;
  RgbInputSession& operator=(RgbInputSession&&) noexcept = default;

  // Opens an RGB TIFF/JPEG or three-shot capture sequence. Pass |want_half_size| = true when prepare_half_size() will
  // be called (for three-shot RAW inputs, captures each channel's own half-size readout during open, and validates
  // dimensions >= 2x2). |input_profile| gives the explicit input colour profile for an untagged RGB TIFF/JPEG under
  // white light (empty when not given).
  bool open(const std::vector<std::string>& files, InputMode mode, bool camera_rgb, int qual, bool crop,
            bool want_half_size, std::string& source, const std::string& input_profile = {});

  bool is_open() const { return proc_ != nullptr; }
  int width() const { return w_; }
  int height() const { return h_; }

  // Resolves the frame crop: auto-detects into |frame_det| when non-null, else validates and clamps |roi| or the first
  // three-shot RAW capture's inset crop.
  bool resolve_region(const int* roi, FrameDetection* frame_det, const FrameDetectionParams& det_params);

  // For InputMode::kRgbFile: runs detect_film_frame on the full RGB image with |base_det_params| (or defaults) so
  // uncropped RGB scans with a visible rebate border can read their film base from the rebate patch.
  void detect_base_frame(FrameDetection& base_det, const FrameDetectionParams* base_det_params = nullptr) const;

  // Builds the half-size LibRaw view (using captured three-shot RAW half-size planes when available, else 2x2 box
  // downsampling). Call before reading half_size().
  bool prepare_half_size();

  const LibRaw& half_size() const { return *half_; }
  bool has_half_size() const { return half_ != nullptr; }

  // Frees the half-size buffer before full-resolution cropping. Also called automatically by take_full().
  void release_half_size();

  // Crops to the resolved region (when smaller than the full image) and transfers ownership of the full-resolution
  // LibRaw image. Returns null on failure.
  std::unique_ptr<LibRaw> take_full();

 private:
  std::unique_ptr<LibRaw> proc_;
  std::unique_ptr<LibRaw> half_;
  InputMode mode_ = InputMode::kRgbFile;
  int w_ = 0;
  int h_ = 0;
  float white_ = 65535.0f;
  std::vector<uint16_t> half_planes_[3];
  int half_w_[3] = {0, 0, 0};
  int half_h_[3] = {0, 0, 0};
  int inset_[4] = {0, 0, 0, 0};
  int region_[4] = {0, 0, 0, 0};
  bool roi_given_ = false;
  bool frame_det_given_ = false;
};

// The non-RAW inputs (InputMode): an RGB TIFF or JPEG through its ICC profile (or |input_profile|) to linear Rec.2020
// (to_linear_rec2020), or with |camera_rgb| a TIFF's values as the linear camera RGB a tri bundle converts, or three
// captures, each giving the channel of its light: R of the first, G of the second, B of the third, in camera units (a
// RAW or DNG decoded to camera RGB as load_raw decodes it, a TIFF's samples as they are; a grey TIFF gives its one
// channel), each scaled to the first capture's exposure when all three record theirs. Returns a LibRaw holding the
// image as load_raw returns a decoded RAW: |analyse| runs on the whole image at half size (three RAW captures: their
// own half-size readouts), as load_raw does, and the image is then cropped to |roi|, with |frame_det| to the frame the
// detector finds on the image (as --roi auto), or with |crop| to the first RAW capture's inset crop. For
// InputMode::kRgbFile, when |base_det| is given, runs detect_film_frame on the full RGB image with |base_det_params|
// (or defaults) before |analyse|, so uncropped RGB scans with a visible rebate border can read their film base from
// the rebate patch.
LibRaw* load_rgb_input(const std::vector<std::string>& files, InputMode mode, bool camera_rgb, int qual,
                       bool crop, const int* roi,
                       const HalfSizeAnalysis& analyse, FrameDetection* frame_det,
                       const FrameDetectionParams& det_params, std::string& source,
                       FrameDetection* base_det = nullptr,
                       const FrameDetectionParams* base_det_params = nullptr,
                       const std::string& input_profile = {});

}  // namespace negicc

#endif  // NEGICC_RGB_INPUT_H
