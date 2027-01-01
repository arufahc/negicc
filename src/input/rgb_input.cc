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

// neg_process's RGB inputs (see rgb_input.h): TIFF and JPEG files, and the inputs besides one RAW (a linear DNG, one
// RGB file, or three captures).

#include "input/rgb_input.h"

#include <algorithm>
#include <cmath>
#include <csetjmp>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <system_error>
#include <vector>

#include <lcms2.h>
#include <tiffio.h>
#include <jpeglib.h>  // after <cstdio>: it needs FILE and size_t
#include <jerror.h>   // the message codes (JWRN_JPEG_EOF, JWRN_HIT_MARKER)

#include "common.h"

namespace negicc {

// --------------------------------------------------------------------------------------------------------------------
// TIFF and JPEG files
// --------------------------------------------------------------------------------------------------------------------

bool is_jpeg_file(const std::string& path) {
  unsigned char sig[3] = {0, 0, 0};
  FILE* f = fopen(path.c_str(), "rb");
  if (!f) return false;
  const size_t n = fread(sig, 1, 3, f);
  fclose(f);
  // SOI (FFD8) and the next marker's FF (ITU-T T.81 Table B.1).
  return n == 3 && sig[0] == 0xFF && sig[1] == 0xD8 && sig[2] == 0xFF;
}

namespace {

// libtiff's messages go to stderr by default; they are collected into the error instead.
thread_local std::string tiff_message;

void tiff_handler(const char* module, const char* fmt, va_list ap) {
  char buf[512];
  vsnprintf(buf, sizeof(buf), fmt, ap);
  tiff_message = control_escaped(std::string(module ? module : "libtiff") + ": " + buf);
}

void tiff_warning(const char*, const char*, va_list) {}

// Copies sample `src_sample` of `n` pixels (stride `src_stride` samples) to channel `dst_ch` of out, scaling 8-bit
// samples to 16 bits: v * 257 = (v << 8) | v, 0 -> 0 and 255 -> 65535 (ICC.1:2022 A.4: (2^16 - 1) / (2^8 - 1)).
void put_samples(const uint8_t* src, int bits, int src_stride, int src_sample, int n, uint16_t* dst, int dst_stride,
                 int dst_ch) {
  if (bits == 8) {
    for (int i = 0; i < n; ++i)
      dst[(size_t)i * dst_stride + dst_ch] = (uint16_t)(src[(size_t)i * src_stride + src_sample] * 257);
  } else {
    const uint16_t* s = reinterpret_cast<const uint16_t*>(src);
    for (int i = 0; i < n; ++i) dst[(size_t)i * dst_stride + dst_ch] = s[(size_t)i * src_stride + src_sample];
  }
}

}  // namespace

void read_tiff_camera(const std::string& path, std::string& make, std::string& model) {
  make.clear();
  model.clear();
  if (is_jpeg_file(path)) return;
  TIFFSetErrorHandler(tiff_handler);
  TIFFSetWarningHandler(tiff_warning);
  tiff_message.clear();
  std::unique_ptr<TIFF, void (*)(TIFF*)> tif(TIFFOpen(path.c_str(), "r"), TIFFClose);
  if (!tif) return;
  auto trim_tail = [](const char* s) -> std::string {
    if (!s) return "";
    std::string out(s);
    while (!out.empty() && (out.back() == ' ' || out.back() == '\t' || out.back() == '\r' || out.back() == '\n'))
      out.pop_back();
    return out;
  };
  const char* raw_make = nullptr;
  const char* raw_model = nullptr;
  if (TIFFGetField(tif.get(), TIFFTAG_MAKE, &raw_make)) make = trim_tail(raw_make);
  if (TIFFGetField(tif.get(), TIFFTAG_MODEL, &raw_model)) model = trim_tail(raw_model);
}

bool read_tiff(const std::string& path, RgbImage& out, std::string& err) {
  TIFFSetErrorHandler(tiff_handler);
  TIFFSetWarningHandler(tiff_warning);
  tiff_message.clear();
  std::unique_ptr<TIFF, void (*)(TIFF*)> tif(TIFFOpen(path.c_str(), "r"), TIFFClose);
  if (!tif) {
    err = "cannot open TIFF " + control_escaped(path) + (tiff_message.empty() ? "" : " (" + tiff_message + ")");
    return false;
  }
  uint32_t w = 0, h = 0;
  uint16_t spp = 1, bps = 8, photo = PHOTOMETRIC_MINISBLACK, planar = PLANARCONFIG_CONTIG, fmt = SAMPLEFORMAT_UINT;
  uint16_t compression = COMPRESSION_NONE;
  TIFFGetField(tif.get(), TIFFTAG_IMAGEWIDTH, &w);
  TIFFGetField(tif.get(), TIFFTAG_IMAGELENGTH, &h);
  TIFFGetFieldDefaulted(tif.get(), TIFFTAG_SAMPLESPERPIXEL, &spp);
  TIFFGetFieldDefaulted(tif.get(), TIFFTAG_BITSPERSAMPLE, &bps);
  TIFFGetFieldDefaulted(tif.get(), TIFFTAG_PLANARCONFIG, &planar);
  TIFFGetFieldDefaulted(tif.get(), TIFFTAG_SAMPLEFORMAT, &fmt);
  TIFFGetFieldDefaulted(tif.get(), TIFFTAG_COMPRESSION, &compression);
  if (!TIFFGetField(tif.get(), TIFFTAG_PHOTOMETRIC, &photo))
    photo = spp >= 3 ? PHOTOMETRIC_RGB : PHOTOMETRIC_MINISBLACK;
  if (photo == PHOTOMETRIC_YCBCR && compression == COMPRESSION_JPEG) {
    TIFFSetField(tif.get(), TIFFTAG_JPEGCOLORMODE, JPEGCOLORMODE_RGB);  // libjpeg converts to RGB
    photo = PHOTOMETRIC_RGB;
  }
  if (w == 0 || h == 0) {
    err = control_escaped(path) + ": TIFF without an image size";
    return false;
  }
  if ((bps != 8 && bps != 16) || fmt != SAMPLEFORMAT_UINT) {
    err = control_escaped(path) + ": only 8- or 16-bit unsigned-integer TIFF samples are supported (" +
          std::to_string(bps) + "-bit, sample format " + std::to_string(fmt) + ")";
    return false;
  }
  int channels = 0;
  if (photo == PHOTOMETRIC_RGB && spp >= 3) channels = 3;
  else if (photo == PHOTOMETRIC_MINISBLACK && spp >= 1) channels = 1;
  if (!channels) {
    err = control_escaped(path) + ": only RGB or min-is-black grey TIFFs are supported (photometric " +
          std::to_string(photo) + ")";
    return false;
  }
  // The image is held in a LibRaw image (new_image_proc), whose sizes are 16-bit: a larger size is refused before
  // the pixels are allocated.
  const uint32_t max_side = std::numeric_limits<decltype(libraw_image_sizes_t::width)>::max();
  if (w > max_side || h > max_side) {
    err = control_escaped(path) + ": a " + std::to_string(w) + "x" + std::to_string(h) + " TIFF is larger than " +
          std::to_string(max_side) + " pixels on a side";
    return false;
  }
  // Nothing is sized from the header alone. Uncompressed samples are all in the file, so the bytes the header claims
  // must fit in it, and the image is then allocated at once. Compressed data can truly hold more than the file's
  // length, so the image's rows are allocated as libtiff decodes them.
  const bool stored = compression == COMPRESSION_NONE;
  std::error_code size_ec;
  const uint64_t file_bytes = std::filesystem::file_size(path, size_ec);
  if (size_ec) {
    err = "cannot read the size of " + control_escaped(path);
    return false;
  }
  const uint64_t image_bytes = (uint64_t)w * h * spp * (bps / 8);
  if (stored && image_bytes > file_bytes) {
    err = control_escaped(path) + ": an uncompressed " + std::to_string(w) + "x" + std::to_string(h) + " TIFF holds " +
          std::to_string(image_bytes) + " bytes of samples, more than the file's " + std::to_string(file_bytes);
    return false;
  }
  out = RgbImage();
  out.width = (int)w;
  out.height = (int)h;
  out.channels = channels;
  out.bits = bps;
  const size_t row_samples = (size_t)w * channels;
  if (stored) out.pixels.assign(row_samples * h, 0);
  // The image holds rows 0 to rows - 1 at least (compressed data: called once those rows are known to decode).
  const auto have_rows = [&](uint32_t rows) {
    if (out.pixels.size() < row_samples * rows) out.pixels.resize(row_samples * rows, 0);
  };
  uint32_t icc_len = 0;
  void* icc = nullptr;
  if (TIFFGetField(tif.get(), TIFFTAG_ICCPROFILE, &icc_len, &icc) && icc && icc_len) {
    out.icc.assign((const uint8_t*)icc, (const uint8_t*)icc + icc_len);
  }
  uint32_t xmp_len = 0;
  void* xmp = nullptr;
  if (TIFFGetField(tif.get(), TIFFTAG_XMLPACKET, &xmp_len, &xmp) && xmp && xmp_len) {
    out.xmp.assign((const char*)xmp, xmp_len);
  }

  const bool contig = planar == PLANARCONFIG_CONTIG;
  const int planes = contig ? 1 : channels;
  const int stride = contig ? spp : 1;       // samples per pixel in one decoded plane
  if (TIFFIsTiled(tif.get())) {
    uint32_t tw = 0, th = 0;
    TIFFGetField(tif.get(), TIFFTAG_TILEWIDTH, &tw);
    TIFFGetField(tif.get(), TIFFTAG_TILELENGTH, &th);
    // A tile holds tw x th pixels of stride samples, which put_samples reads row by row. A tile may be larger than
    // the image (libtiff pads it), but not larger on a side than an image may be (max_side, above): the buffer is
    // sized from the tile, before libtiff reads a byte of it.
    if (tw > max_side || th > max_side) {
      err = control_escaped(path) + ": a " + std::to_string(tw) + "x" + std::to_string(th) + " tile is larger than " +
            std::to_string(max_side) + " pixels on a side";
      return false;
    }
    const tmsize_t tile_size = TIFFTileSize(tif.get());
    if (tw == 0 || th == 0 || tile_size <= 0 || (uint64_t)tile_size < (uint64_t)tw * th * stride * (bps / 8)) {
      err = control_escaped(path) + ": a " + std::to_string(tw) + "x" + std::to_string(th) + " tile of " +
            std::to_string(tile_size) + " bytes cannot be read";
      return false;
    }
    // A tile's buffer is sized before libtiff reads a byte of it. An uncompressed tile is in the file. A compressed
    // one may be no larger than the image rounded up to the tile unit, 16 pixels (TIFF 6.0, section 15: TileWidth
    // and TileLength are multiples of 16): a larger tile is padding only.
    if (stored && (uint64_t)tile_size > file_bytes) {
      err = control_escaped(path) + ": an uncompressed " + std::to_string(tw) + "x" + std::to_string(th) +
            " tile holds " + std::to_string(tile_size) + " bytes, more than the file's " + std::to_string(file_bytes);
      return false;
    }
    if (!stored && (tw > (w + 15) / 16 * 16 || th > (h + 15) / 16 * 16)) {
      err = control_escaped(path) + ": a " + std::to_string(tw) + "x" + std::to_string(th) +
            " tile is larger than the " + std::to_string(w) + "x" + std::to_string(h) + " image";
      return false;
    }
    // Not filled: its pages are written only as libtiff decodes into them.
    const std::unique_ptr<uint8_t[]> tile_buf(new (std::nothrow) uint8_t[(size_t)tile_size]);
    if (!tile_buf) {
      err = control_escaped(path) + ": no memory for a " + std::to_string(tw) + "x" + std::to_string(th) + " tile of " +
            std::to_string(tile_size) + " bytes";
      return false;
    }
    uint8_t* const tile = tile_buf.get();
    for (int p = 0; p < planes; ++p) {
      for (uint32_t ty = 0; ty < h; ty += th) {
        for (uint32_t tx = 0; tx < w; tx += tw) {
          if (TIFFReadTile(tif.get(), tile, tx, ty, 0, (uint16_t)p) < 0) {
            err = control_escaped(path) + ": " + (tiff_message.empty() ? "cannot read a tile" : tiff_message);
            return false;
          }
          have_rows(std::min(h, ty + th));
          const uint32_t nx = std::min(tw, w - tx), ny = std::min(th, h - ty);
          for (uint32_t y = 0; y < ny; ++y) {
            const uint8_t* row = tile + (size_t)y * tw * stride * (bps / 8);
            uint16_t* dst = out.pixels.data() + ((size_t)(ty + y) * w + tx) * channels;
            for (int c = 0; c < (contig ? channels : 1); ++c) {
              put_samples(row, bps, stride, contig ? c : 0, (int)nx, dst, channels, contig ? c : p);
            }
          }
        }
      }
    }
  } else {
    // A scanline holds w pixels of stride samples.
    const tmsize_t line_size = TIFFScanlineSize(tif.get());
    if (line_size <= 0 || (uint64_t)line_size < (uint64_t)w * stride * (bps / 8)) {
      err = control_escaped(path) + ": a scanline of " + std::to_string(line_size) + " bytes cannot hold " +
            std::to_string(w) + " pixels";
      return false;
    }
    std::vector<uint8_t> line(line_size);
    for (int p = 0; p < planes; ++p) {
      for (uint32_t y = 0; y < h; ++y) {
        if (TIFFReadScanline(tif.get(), line.data(), y, (uint16_t)p) < 0) {
          err = control_escaped(path) + ": " + (tiff_message.empty() ? "cannot read a scanline" : tiff_message);
          return false;
        }
        have_rows(y + 1);
        uint16_t* dst = out.pixels.data() + (size_t)y * w * channels;
        for (int c = 0; c < (contig ? channels : 1); ++c) {
          put_samples(line.data(), bps, stride, contig ? c : 0, (int)w, dst, channels, contig ? c : p);
        }
      }
    }
  }
  return true;
}

namespace {

struct JpegError {
  jpeg_error_mgr mgr;
  jmp_buf jump;
  char message[JMSG_LENGTH_MAX];
  void (*emit_message)(j_common_ptr, int) = nullptr;   // libjpeg's own
};

void jpeg_error_exit(j_common_ptr cinfo) {
  JpegError* e = reinterpret_cast<JpegError*>(cinfo->err);
  (*cinfo->err->format_message)(cinfo, e->message);
  longjmp(e->jump, 1);
}

// libjpeg's warnings are damaged data it goes on from. Two of them mean the data ran out, and libjpeg then makes up
// the rest of the picture (grey): the file ended early (JWRN_JPEG_EOF) or a data segment did (JWRN_HIT_MARKER). Those
// are errors here: such a file is refused, not converted. The other warnings keep libjpeg's handling.
void jpeg_emit_message(j_common_ptr cinfo, int msg_level) {
  JpegError* e = reinterpret_cast<JpegError*>(cinfo->err);
  if (msg_level < 0 && (cinfo->err->msg_code == JWRN_JPEG_EOF || cinfo->err->msg_code == JWRN_HIT_MARKER))
    jpeg_error_exit(cinfo);
  (*e->emit_message)(cinfo, msg_level);
}

}  // namespace

bool jpeg_inner_luminance(const unsigned char* data, size_t size, std::vector<float>& luminance, std::string& err) {
  luminance.clear();
  if (!data || size < 4) {
    err = "no JPEG data";
    return false;
  }
  jpeg_decompress_struct cinfo;
  JpegError jerr;
  cinfo.err = jpeg_std_error(&jerr.mgr);
  jerr.mgr.error_exit = jpeg_error_exit;
  jerr.emit_message = jerr.mgr.emit_message;
  jerr.mgr.emit_message = jpeg_emit_message;
  if (setjmp(jerr.jump)) {
    jpeg_destroy_decompress(&cinfo);
    luminance.clear();
    err = jerr.message;
    return false;
  }
  jpeg_create_decompress(&cinfo);
  jpeg_mem_src(&cinfo, data, (unsigned long)size);
  jpeg_read_header(&cinfo, TRUE);
  cinfo.out_color_space = JCS_RGB;
  cinfo.scale_num = 1;
  cinfo.scale_denom = 1;
  const unsigned long_side = std::max(cinfo.image_width, cinfo.image_height);
  while (cinfo.scale_denom < 8 && long_side / (cinfo.scale_denom * 2) >= 1600) cinfo.scale_denom *= 2;
  jpeg_start_decompress(&cinfo);
  const int w = (int)cinfo.output_width, h = (int)cinfo.output_height;
  const int mx = (int)(w * 0.05), my = (int)(h * 0.05);
  // The sRGB decode of the 256 codes.
  float lin[256];
  for (int v = 0; v < 256; ++v) {
    const double c = v / 255.0;
    lin[v] = (float)(c <= 0.04045 ? c / 12.92 : std::pow((c + 0.055) / 1.055, 2.4));
  }
  try {
    std::vector<JSAMPLE> row((size_t)w * 3);
    JSAMPROW rows[1] = {row.data()};
    luminance.reserve((size_t)std::max(0, w - 2 * mx) * (size_t)std::max(0, h - 2 * my));
    while (cinfo.output_scanline < cinfo.output_height) {
      const int y = (int)cinfo.output_scanline;
      jpeg_read_scanlines(&cinfo, rows, 1);
      if (y < my || y >= h - my) continue;
      for (int x = mx; x < w - mx; ++x) {
        const JSAMPLE* px = &row[(size_t)x * 3];
        luminance.push_back(0.2126f * lin[px[0]] + 0.7152f * lin[px[1]] + 0.0722f * lin[px[2]]);
      }
    }
  } catch (const std::bad_alloc&) {
    jpeg_destroy_decompress(&cinfo);
    luminance.clear();
    err = "not enough memory for the JPEG's " + std::to_string(w) + "x" + std::to_string(h) + " pixels";
    return false;
  }
  jpeg_finish_decompress(&cinfo);
  jpeg_destroy_decompress(&cinfo);
  if (luminance.empty()) {
    err = "the JPEG has no pixels";
    return false;
  }
  return true;
}

bool read_jpeg(const std::string& path, RgbImage& out, std::string& err) {
  FILE* f = fopen(path.c_str(), "rb");
  if (!f) {
    err = "cannot open JPEG " + control_escaped(path);
    return false;
  }
  jpeg_decompress_struct cinfo;
  JpegError jerr;
  cinfo.err = jpeg_std_error(&jerr.mgr);
  jerr.mgr.error_exit = jpeg_error_exit;
  jerr.emit_message = jerr.mgr.emit_message;
  jerr.mgr.emit_message = jpeg_emit_message;
  if (setjmp(jerr.jump)) {
    jpeg_destroy_decompress(&cinfo);
    fclose(f);
    err = control_escaped(path) + ": " + jerr.message;
    return false;
  }
  jpeg_create_decompress(&cinfo);
  jpeg_stdio_src(&cinfo, f);
  // The ICC profile's chunks: APP2 segments beginning "ICC_PROFILE" (ICC.1:2001-04 Annex B.4)
  jpeg_save_markers(&cinfo, JPEG_APP0 + 2, 0xFFFF);
  jpeg_read_header(&cinfo, TRUE);
  out = RgbImage();
  JOCTET* icc = nullptr;
  unsigned int icc_len = 0;
  if (jpeg_read_icc_profile(&cinfo, &icc, &icc_len) && icc) {
    out.icc.assign(icc, icc + icc_len);
    free(icc);
  }
  cinfo.out_color_space = JCS_RGB;
  jpeg_start_decompress(&cinfo);
  out.width = (int)cinfo.output_width;
  out.height = (int)cinfo.output_height;
  out.channels = 3;
  out.bits = 8;
  // The picture's rows are allocated as libjpeg decodes them, not from the header's size: a file that claims more
  // than it holds ends in an error (above) before the rows it lacks are allocated. Memory that runs out ends the
  // read like such an error, with libjpeg's state and the file released.
  try {
    std::vector<JSAMPLE> row((size_t)out.width * 3);
    JSAMPROW rows[1] = {row.data()};
    while (cinfo.output_scanline < cinfo.output_height) {
      const JDIMENSION y = cinfo.output_scanline;
      jpeg_read_scanlines(&cinfo, rows, 1);
      out.pixels.resize((size_t)(y + 1) * row.size());
      uint16_t* dst = out.pixels.data() + (size_t)y * out.width * 3;
      for (size_t i = 0; i < row.size(); ++i) dst[i] = (uint16_t)(row[i] * 257);   // 8 to 16 bits, as put_samples
    }
  } catch (const std::bad_alloc&) {
    jpeg_destroy_decompress(&cinfo);
    fclose(f);
    err = control_escaped(path) + ": not enough memory for its " + std::to_string(out.width) + "x" +
          std::to_string(out.height) + " pixels";
    out = RgbImage();
    return false;
  }
  jpeg_finish_decompress(&cinfo);
  jpeg_destroy_decompress(&cinfo);
  fclose(f);
  return true;
}

namespace {

#include "elle_icc_profiles/ClayRGB_elle_V2_g22.h"
#include "elle_icc_profiles/LargeRGB_elle_V2_g18.h"
#include "elle_icc_profiles/sRGB_elle_V2_g10.h"
#include "elle_icc_profiles/sRGB_elle_V2_srgbtrc.h"

// ITU-R BT.2020-2 Table 3 primaries and D65 white point.
constexpr cmsCIExyY kRec2020D65 = {0.3127, 0.3290, 1.0};
constexpr cmsCIExyYTRIPLE kRec2020Primaries = {{0.708, 0.292, 1.0}, {0.170, 0.797, 1.0}, {0.131, 0.046, 1.0}};

cmsHPROFILE create_linear_rec2020_profile() {
  cmsToneCurve* linear = cmsBuildGamma(nullptr, 1.0);
  if (!linear) return nullptr;
  cmsToneCurve* curves[3] = {linear, linear, linear};
  cmsHPROFILE prof = cmsCreateRGBProfile(&kRec2020D65, &kRec2020Primaries, curves);
  cmsFreeToneCurve(linear);
  return prof;
}

// ITU-R BT.2020-2 non-linear RGB (D65 white, Table 4 12-bit precision OETF inverted to signal -> linear light):
//   E = E' / 4.5                                 for E' < 4.5 * beta
//   E = ((E' + (alpha - 1)) / alpha)^(1 / 0.45)  otherwise
cmsHPROFILE create_bt2020_profile() {
  constexpr double kAlpha = 1.09929682680944;
  constexpr double kBeta = 0.018053968510807;
  const cmsFloat64Number params[5] = {1.0 / 0.45, 1.0 / kAlpha, (kAlpha - 1.0) / kAlpha, 1.0 / 4.5, 4.5 * kBeta};
  cmsToneCurve* trc = cmsBuildParametricToneCurve(nullptr, 4, params);
  if (!trc) return nullptr;
  cmsToneCurve* curves[3] = {trc, trc, trc};
  cmsHPROFILE prof = cmsCreateRGBProfile(&kRec2020D65, &kRec2020Primaries, curves);
  cmsFreeToneCurve(trc);
  return prof;
}

const char* canonical_builtin_input_profile(const std::string& name) {
  if (name == "srgb") return "srgb";
  if (name == "srgb-g10" || name == "srgb-linear") return "srgb-g10";
  if (name == "rec2020") return "rec2020";
  if (name == "rec2020-g10" || name == "rec2020-linear") return "rec2020-g10";
  if (name == "clay") return "clay";
  if (name == "large") return "large";
  return nullptr;
}

bool open_input_profile(const std::string& input_profile, cmsHPROFILE& out_prof, bool& is_identity,
                        std::string& source, std::string& err) {
  out_prof = nullptr;
  is_identity = false;
  if (const char* canon = canonical_builtin_input_profile(input_profile)) {
    if (std::strcmp(canon, "rec2020-g10") == 0) {
      is_identity = true;
      source = "input_profile:rec2020-g10";
      return true;
    }
    if (std::strcmp(canon, "rec2020") == 0) {
      out_prof = create_bt2020_profile();
    } else if (std::strcmp(canon, "srgb") == 0) {
      out_prof = cmsOpenProfileFromMem(sRGB_elle_V2_srgbtrc_icc, sRGB_elle_V2_srgbtrc_icc_len);
    } else if (std::strcmp(canon, "srgb-g10") == 0) {
      out_prof = cmsOpenProfileFromMem(sRGB_elle_V2_g10_icc, sRGB_elle_V2_g10_icc_len);
    } else if (std::strcmp(canon, "clay") == 0) {
      out_prof = cmsOpenProfileFromMem(ClayRGB_elle_V2_g22_icc, ClayRGB_elle_V2_g22_icc_len);
    } else if (std::strcmp(canon, "large") == 0) {
      out_prof = cmsOpenProfileFromMem(LargeRGB_elle_V2_g18_icc, LargeRGB_elle_V2_g18_icc_len);
    }
    if (!out_prof) {
      err = std::string("cannot open built-in input profile ") + canon;
      return false;
    }
    source = std::string("input_profile:") + canon;
    return true;
  }
  std::error_code ec;
  if (!std::filesystem::is_regular_file(input_profile, ec) || ec) {
    ec.clear();
    if (std::filesystem::exists(input_profile, ec) && !ec) {
      err = "input profile \"" + control_escaped(input_profile) + "\" is not a regular file";
    } else {
      err = "unknown input profile \"" + control_escaped(input_profile) +
            "\" (expected srgb, srgb-g10, rec2020, rec2020-g10, clay, large, or an RGB ICC file path)";
    }
    return false;
  }
  out_prof = cmsOpenProfileFromFile(input_profile.c_str(), "r");
  if (!out_prof) {
    err = "cannot read input ICC profile \"" + control_escaped(input_profile) + "\"";
    return false;
  }
  if (cmsGetColorSpace(out_prof) != cmsSigRgbData) {
    cmsCloseProfile(out_prof);
    out_prof = nullptr;
    err = "input ICC profile \"" + control_escaped(input_profile) + "\" is not an RGB profile";
    return false;
  }
  source = "input_profile:icc";
  return true;
}

}  // namespace

bool is_builtin_input_profile(const std::string& name) {
  return canonical_builtin_input_profile(name) != nullptr;
}

bool validate_input_profile(const std::string& input_profile, std::string& err) {
  if (input_profile.empty()) return true;
  cmsHPROFILE in = nullptr;
  bool is_identity = false;
  std::string source;
  if (!open_input_profile(input_profile, in, is_identity, source, err)) return false;
  if (is_identity) return true;
  cmsHPROFILE outp = create_linear_rec2020_profile();
  cmsHTRANSFORM xf = outp ? cmsCreateTransform(in, TYPE_RGB_16, outp, TYPE_RGB_16, INTENT_RELATIVE_COLORIMETRIC, 0)
                          : nullptr;
  cmsCloseProfile(in);
  if (outp) cmsCloseProfile(outp);
  if (!xf) {
    err = "input ICC profile \"" + control_escaped(input_profile) + "\" cannot be converted to linear Rec.2020";
    return false;
  }
  cmsDeleteTransform(xf);
  return true;
}

bool to_linear_rec2020(RgbImage& img, std::string& source, std::string& err, const std::string& input_profile) {
  if (img.channels != 3) {
    err = "a grey image has no colour to convert to Rec.2020";
    return false;
  }
  if (img.width <= 0 || img.height <= 0 ||
      (size_t)img.width > std::numeric_limits<size_t>::max() / 3 / (size_t)img.height ||
      img.pixels.size() < (size_t)img.width * (size_t)img.height * 3) {
    err = "invalid RGB image dimensions or pixel buffer size";
    return false;
  }
  if (img.bits != 8 && img.bits != 16) {
    err = "unsupported RGB sample depth (expected 8 or 16 bits)";
    return false;
  }
  cmsHPROFILE in = nullptr;
  if (!input_profile.empty()) {
    if (!img.icc.empty()) {
      err = "the file already has an embedded ICC profile; omit --input_profile to use it";
      return false;
    }
    bool is_identity = false;
    if (!open_input_profile(input_profile, in, is_identity, source, err)) return false;
    if (is_identity) return true;
  } else if (!img.icc.empty()) {
    in = cmsOpenProfileFromMem(img.icc.data(), (cmsUInt32Number)img.icc.size());
    if (!in) {
      err = "the embedded ICC profile cannot be read";
      return false;
    }
    if (cmsGetColorSpace(in) != cmsSigRgbData) {
      cmsCloseProfile(in);
      err = "the embedded ICC profile is not an RGB profile";
      return false;
    }
    source = "icc";
  } else if (img.bits == 8) {
    in = cmsCreate_sRGBProfile();
    source = "srgb";
  } else {
    err = "untagged 16-bit RGB TIFF has an unknown colour space under --light_source d65; specify its colour space "
          "with --input_profile <srgb|srgb-g10|rec2020|rec2020-g10|clay|large|path.icc>, or use --light_source tri "
          "(e.g. tri,light=coolscan) if the file is unmanaged linear camera/scanner RGB";
    return false;
  }
  cmsHPROFILE outp = create_linear_rec2020_profile();
  cmsHTRANSFORM xf = outp ? cmsCreateTransform(in, TYPE_RGB_16, outp, TYPE_RGB_16, INTENT_RELATIVE_COLORIMETRIC, 0)
                          : nullptr;
  cmsCloseProfile(in);
  if (outp) cmsCloseProfile(outp);
  if (!xf) {
    err = "cannot build the transform to linear Rec.2020";
    return false;
  }
  const size_t row = (size_t)img.width * 3;
#pragma omp parallel for schedule(static)
  for (int y = 0; y < img.height; ++y) {
    uint16_t* p = img.pixels.data() + (size_t)y * row;
    cmsDoTransform(xf, p, p, (cmsUInt32Number)img.width);
  }
  cmsDeleteTransform(xf);
  return true;
}

// --------------------------------------------------------------------------------------------------------------------
// Inputs besides one RAW
// --------------------------------------------------------------------------------------------------------------------

bool libraw_opens(const std::string& path) {
  LibRaw probe;
  return open_raw_file(&probe, path) == LIBRAW_SUCCESS;
}

bool is_linear_dng(const std::string& path) {
  LibRaw probe;
  return open_raw_file(&probe, path) == LIBRAW_SUCCESS && probe.imgdata.idata.dng_version &&
         !probe.imgdata.idata.filters;
}

// A LibRaw holding a w x h image the caller fills (imgdata.image, 4 samples a pixel), set up as load_raw leaves a
// decoded RAW: 16-bit linear output, no gamma, no flip.
static LibRaw* new_image_proc(int w, int h) {
  LibRaw* proc = new LibRaw();
  proc->imgdata.image = (ushort(*)[4])calloc((size_t)w * h, sizeof(*proc->imgdata.image));
  if (!proc->imgdata.image) {
    delete proc;
    return nullptr;
  }
  auto& S = proc->imgdata.sizes;
  S.raw_width = S.width = S.iwidth = (ushort)w;
  S.raw_height = S.height = S.iheight = (ushort)h;
  proc->imgdata.rawdata.sizes.width = (ushort)w;
  proc->imgdata.rawdata.sizes.height = (ushort)h;
  if (S.width != w || S.height != h) {  // LibRaw's sizes are 16-bit
    delete proc;
    return nullptr;
  }
  proc->imgdata.idata.colors = 3;
  proc->imgdata.idata.filters = 0;
  proc->imgdata.params.output_bps = 16;
  proc->imgdata.params.user_flip = 0;
  proc->imgdata.params.gamm[0] = 1;
  proc->imgdata.params.gamm[1] = 1;
  proc->imgdata.params.output_tiff = 1;
  return proc;
}

// load_rgb_input's steps, below: the image read (one RGB file, or three captures), the frame, and the analysis.

// Extracts an Adobe Camera Raw (crs:) XMP value in either element form (<crs:Tag>val</crs:Tag>) or attribute form
// (crs:Tag="val"), trimmed of surrounding ASCII whitespace. Returns empty when absent.
static std::string xmp_crs_value(const std::string& xmp, const char* tag) {
  auto trim = [](std::string s) {
    const size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return std::string();
    const size_t b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
  };
  const std::string elem_open = std::string("<crs:") + tag + ">";
  const std::string elem_close = std::string("</crs:") + tag + ">";
  const size_t eo = xmp.find(elem_open);
  if (eo != std::string::npos) {
    const size_t start = eo + elem_open.size();
    const size_t ec = xmp.find(elem_close, start);
    if (ec != std::string::npos) return trim(xmp.substr(start, ec - start));
  }
  const std::string attr = std::string("crs:") + tag + "=\"";
  size_t pos = 0;
  while ((pos = xmp.find(attr, pos)) != std::string::npos) {
    if (pos == 0 || xmp[pos - 1] == ' ' || xmp[pos - 1] == '\t' || xmp[pos - 1] == '\n' || xmp[pos - 1] == '\r') {
      const size_t start = pos + attr.size();
      const size_t end = xmp.find('"', start);
      if (end != std::string::npos) return trim(xmp.substr(start, end - start));
    }
    pos += attr.size();
  }
  return {};
}

static bool ascii_ieq(const std::string& a, const char* b) {
  const size_t n = std::strlen(b);
  if (a.size() != n) return false;
  for (size_t i = 0; i < n; ++i) {
    const unsigned char ca = (unsigned char)a[i];
    const unsigned char cb = (unsigned char)b[i];
    const unsigned char la = (ca >= 'A' && ca <= 'Z') ? (unsigned char)(ca - 'A' + 'a') : ca;
    const unsigned char lb = (cb >= 'A' && cb <= 'Z') ? (unsigned char)(cb - 'A' + 'a') : cb;
    if (la != lb) return false;
  }
  return true;
}

static bool ascii_icontains(const std::string& haystack, const char* needle) {
  const size_t m = std::strlen(needle);
  if (m == 0 || haystack.size() < m) return false;
  for (size_t i = 0; i + m <= haystack.size(); ++i) {
    bool ok = true;
    for (size_t j = 0; j < m; ++j) {
      const unsigned char ca = (unsigned char)haystack[i + j];
      const unsigned char cb = (unsigned char)needle[j];
      const unsigned char la = (ca >= 'A' && ca <= 'Z') ? (unsigned char)(ca - 'A' + 'a') : ca;
      const unsigned char lb = (cb >= 'A' && cb <= 'Z') ? (unsigned char)(cb - 'A' + 'a') : cb;
      if (la != lb) {
        ok = false;
        break;
      }
    }
    if (ok) return true;
  }
  return false;
}

// The <crs:Look> element of an XMP packet: from its start tag to its end tag, or its start tag alone when that closes
// itself (<crs:Look/>, as written when no look is applied) or no end tag follows. Empty when the packet has none; a
// tag whose name only begins with crs:Look (<crs:LookName>) is not it.
static std::string xmp_look_block(const std::string& xmp) {
  static const char kOpen[] = "<crs:Look";
  const size_t n = sizeof(kOpen) - 1;
  for (size_t pos = xmp.find(kOpen); pos != std::string::npos; pos = xmp.find(kOpen, pos + n)) {
    if (pos + n >= xmp.size()) break;
    const char c = xmp[pos + n];
    if (c != ' ' && c != '\t' && c != '\r' && c != '\n' && c != '/' && c != '>') continue;
    // The start tag's '>', outside quoted attribute values.
    size_t gt = pos + n;
    char quote = 0;
    for (; gt < xmp.size(); ++gt) {
      const char d = xmp[gt];
      if (quote) {
        if (d == quote) quote = 0;
      } else if (d == '"' || d == '\'') {
        quote = d;
      } else if (d == '>') {
        break;
      }
    }
    if (gt == xmp.size()) return xmp.substr(pos);
    if (xmp[gt - 1] == '/') return xmp.substr(pos, gt + 1 - pos);
    const size_t end = xmp.find("</crs:Look>", gt);
    return xmp.substr(pos, (end != std::string::npos ? end : gt + 1) - pos);
  }
  return {};
}

// Describes non-linear Adobe Camera Raw rendering baked into a TIFF according to its XMP packet, or returns empty
// when no baked-in non-linear camera profile, look, tone curve or tone adjustment is indicated. A JPEG's XMP is not
// read (read_jpeg leaves RgbImage::xmp empty), so a JPEG is never described.
static std::string describe_nonlinear_xmp(const std::string& xmp) {
  if (!ascii_ieq(xmp_crs_value(xmp, "AlreadyApplied"), "true")) return {};
  std::vector<std::string> reasons;
  const std::string profile = xmp_crs_value(xmp, "CameraProfile");
  if (!profile.empty() && !ascii_icontains(profile, "linear")) {
    reasons.push_back("camera profile \"" + control_escaped(profile) + "\"");
  }
  const std::string look_name = xmp_crs_value(xmp_look_block(xmp), "Name");
  if (!look_name.empty() && !ascii_icontains(look_name, "linear")) {
    reasons.push_back("look \"" + control_escaped(look_name) + "\"");
  }
  std::string curve = xmp_crs_value(xmp, "ToneCurveName2012");
  if (curve.empty()) curve = xmp_crs_value(xmp, "ToneCurveName");
  if (!curve.empty() && !ascii_ieq(curve, "linear")) {
    reasons.push_back("tone curve \"" + control_escaped(curve) + "\"");
  }
  static const char* const kToneSliders[] = {
      "Contrast2012", "Highlights2012", "Shadows2012", "Whites2012", "Blacks2012", "Clarity2012", "Dehaze"};
  for (const char* s : kToneSliders) {
    const std::string v = xmp_crs_value(xmp, s);
    if (v.empty()) continue;
    char* end = nullptr;
    const double d = std::strtod(v.c_str(), &end);
    if (end && end != v.c_str() && std::isfinite(d) && d != 0.0) {
      reasons.push_back("tone adjustments");
      break;
    }
  }
  std::string out;
  for (size_t i = 0; i < reasons.size(); ++i) {
    if (i) out += ", ";
    out += reasons[i];
  }
  return out;
}

// One RGB file (TIFF or JPEG), in camera RGB or converted to linear Rec.2020.
static LibRaw* read_rgb_file(const std::vector<std::string>& files, bool camera_rgb, int& w, int& h,
                             std::string& source, const std::string& input_profile) {
  LibRaw* proc = nullptr;
  std::string err;
  negicc::RgbImage img;
  const bool jpeg = negicc::is_jpeg_file(files[0]);
  log_info("Loading %s file %s\n", jpeg ? "JPEG" : "TIFF", control_escaped(files[0]).c_str());
  if (!(jpeg ? negicc::read_jpeg(files[0], img, err) : negicc::read_tiff(files[0], img, err))) {
    log_error("%s\n", err.c_str());
    return nullptr;
  }
  if (img.channels != 3) {
    log_error("%s is a grey image; one file must be RGB (three files give one channel each)\n",
            control_escaped(files[0]).c_str());
    return nullptr;
  }
  if (!img.xmp.empty()) {
    const std::string nl = describe_nonlinear_xmp(img.xmp);
    if (!nl.empty()) {
      log_warn("%s has a non-linear tone curve baked in by Adobe Camera Raw (%s); neg_process expects linear negative "
               "data, so colour and contrast may be off (convert the RAW directly, or export with a linear camera "
               "profile and Linear tone curve)\n",
               control_escaped(files[0]).c_str(), nl.c_str());
    }
  }
  // Camera RGB (a tri bundle) is linear and unmanaged: a TIFF with an ICC profile or 8-bit samples is
  // colour-managed RGB, converted to linear Rec.2020 (a d65 bundle).
  if (camera_rgb && !input_profile.empty()) {
    log_error("%s: --input_profile converts colour-managed RGB to linear Rec.2020 (--light_source d65), not the "
              "unmanaged linear camera RGB a tri bundle converts\n", control_escaped(files[0]).c_str());
    return nullptr;
  }
  if (camera_rgb && (!img.icc.empty() || img.bits != 16)) {
    log_error("%s is colour-managed RGB (%s), not the linear camera RGB a tri bundle converts: give "
              "--light_source d65\n", control_escaped(files[0]).c_str(),
              !img.icc.empty() ? "it has an ICC profile" : "8 bits");
    return nullptr;
  }
  std::string how = "camera";
  if (!camera_rgb && !negicc::to_linear_rec2020(img, how, err, input_profile)) {
    log_error("%s: %s\n", control_escaped(files[0]).c_str(), err.c_str());
    return nullptr;
  }
  source = std::string(jpeg ? "jpeg" : "tiff") + ":" + how;
  std::string taken;
  if (how == "icc") {
    taken = "its ICC profile";
  } else if (how == "srgb") {
    taken = "sRGB";
  } else if (how == "camera") {
    taken = "linear camera RGB";
  } else if (how == "input_profile:icc") {
    taken = "--input_profile (" + control_escaped(input_profile) + ")";
  } else if (how.rfind("input_profile:", 0) == 0) {
    taken = "--input_profile " + how.substr(14);
  } else {
    taken = how;
  }
  log_info("Image size: %dx%d, %d-bit, taken as %s\n", img.width, img.height, img.bits, taken.c_str());
  w = img.width;
  h = img.height;
  if (!(proc = new_image_proc(w, h))) {
    log_error("%s: cannot hold a %dx%d image\n", control_escaped(files[0]).c_str(), w, h);
    return nullptr;
  }
  for (size_t i = 0; i < (size_t)w * h; ++i)
    for (int c = 0; c < 3; ++c) proc->imgdata.image[i][c] = img.pixels[i * 3 + c];
  return proc;
}

// Three captures, one per light: each a channel of the image, scaled to the first capture's exposure, with each
// channel's half-size image for the analysis.
static LibRaw* read_three_captures(const std::vector<std::string>& files, int qual, bool crop,
                                   bool want_half_size, int& w, int& h, float& white,
                                   std::vector<uint16_t> half_planes[3], int half_w[3], int half_h[3], int inset[4],
                                   std::string& source) {
  LibRaw* proc = nullptr;
  std::string err;
  double exposure[3] = {0.0, 0.0, 0.0};  // shutter x ISO of each capture, 0 when it does not record them
  std::string kinds;  // "raw" or "tiff" per capture, comma-separated
  for (int k = 0; k < 3; ++k) {
    std::vector<uint16_t> channel;
    int cw = 0, ch = 0;
    if (libraw_opens(files[k])) {
      // The analysis reads a RAW's own half-size readout, as it does for one RAW (RawInputSession), so the RAW given
      // three times is analysed (the search, the film base) as the RAW given once. The RAW is read whole, as its
      // half-size readout is; its inset crop, like --roi, is cut after the analysis.
      RawInputSession raw_sess;
      if (!raw_sess.open(files[k], true, RawDecode::kCameraRgb)) return delete proc, nullptr;
      if (!raw_sess.set_roi(nullptr, false)) return delete proc, nullptr;
      if (want_half_size) {
        if (!raw_sess.prepare_half_size()) return delete proc, nullptr;
        const LibRaw& r = raw_sess.half_size();
        half_w[k] = r.imgdata.sizes.iwidth;
        half_h[k] = r.imgdata.sizes.iheight;
        half_planes[k].resize((size_t)half_w[k] * half_h[k]);
        for (size_t i = 0; i < half_planes[k].size(); ++i) half_planes[k][i] = r.imgdata.image[i][k];
      }
      std::unique_ptr<LibRaw> raw = raw_sess.decode_full(qual);
      if (!raw) return delete proc, nullptr;
      if (k == 0 && crop) inset_crop(*raw, inset);
      cw = raw->imgdata.sizes.iwidth;
      ch = raw->imgdata.sizes.iheight;
      channel.resize((size_t)cw * ch);
      for (size_t i = 0; i < channel.size(); ++i) channel[i] = raw->imgdata.image[i][k];
      // A shutter or ISO that is not a positive finite number records no exposure (an infinite one scaled the other
      // channels by infinity, to 65535).
      const double ek = (double)raw->imgdata.other.shutter * raw->imgdata.other.iso_speed;
      if (raw->imgdata.other.shutter > 0 && raw->imgdata.other.iso_speed > 0 && std::isfinite(ek)) exposure[k] = ek;
      white = std::min(white, std::max(1.0f, (float)raw->imgdata.color.maximum - (float)raw->imgdata.color.black));
      if (k == 0) {  // the first capture's metadata (camera, exposure) describes the result
        if (!(proc = new_image_proc(cw, ch))) {
          log_error("%s: cannot hold a %dx%d image\n", control_escaped(files[k]).c_str(), cw, ch);
          return nullptr;
        }
        // Plain fields only: idata also owns the RAW's XMP buffer.
        std::memcpy(proc->imgdata.idata.make, raw->imgdata.idata.make, sizeof(proc->imgdata.idata.make));
        std::memcpy(proc->imgdata.idata.model, raw->imgdata.idata.model, sizeof(proc->imgdata.idata.model));
        proc->imgdata.other.shutter = raw->imgdata.other.shutter;
        proc->imgdata.other.iso_speed = raw->imgdata.other.iso_speed;
        proc->imgdata.other.aperture = raw->imgdata.other.aperture;
        proc->imgdata.other.timestamp = raw->imgdata.other.timestamp;
      }
      raw->free_image();
      kinds += k ? ",raw" : "raw";
    } else {
      negicc::RgbImage img;
      log_info("Loading TIFF file %s\n", control_escaped(files[k]).c_str());
      if (negicc::is_jpeg_file(files[k]) || !negicc::read_tiff(files[k], img, err)) {
        log_error("%s: %s\n", control_escaped(files[k]).c_str(),
                err.empty() ? "three captures must be RAWs, DNGs or TIFFs" : err.c_str());
        return delete proc, nullptr;
      }
      // A capture is one channel of linear camera RGB, as a RAW capture is read: a TIFF with an ICC profile or
      // 8-bit samples is colour-managed, which the single TIFF converts (a d65 bundle) and three captures cannot.
      if (!img.icc.empty() || img.bits != 16) {
        log_error("%s is colour-managed (%s), not the linear camera RGB three captures are read as: give 16-bit "
                  "linear TIFFs without an ICC profile, or the RAWs\n", control_escaped(files[k]).c_str(),
                  !img.icc.empty() ? "it has an ICC profile" : "8 bits");
        return delete proc, nullptr;
      }
      cw = img.width;
      ch = img.height;
      const int src = img.channels == 3 ? k : 0;
      channel.resize((size_t)cw * ch);
      for (size_t i = 0; i < channel.size(); ++i) channel[i] = img.pixels[i * img.channels + src];
      if (want_half_size) {  // a TIFF's half-size image: the mean of each 2x2 block
        half_w[k] = cw / 2;
        half_h[k] = ch / 2;
        half_planes[k].resize((size_t)half_w[k] * half_h[k]);
        for (int y = 0; y < half_h[k]; ++y)
          for (int x = 0; x < half_w[k]; ++x) {
            const size_t i = (size_t)(2 * y) * cw + 2 * x;
            half_planes[k][(size_t)y * half_w[k] + x] =
                (uint16_t)((channel[i] + channel[i + 1] + channel[i + cw] + channel[i + cw + 1] + 2) / 4);
          }
      }
      if (k == 0 && !(proc = new_image_proc(cw, ch))) {
        log_error("%s: cannot hold a %dx%d image\n", control_escaped(files[k]).c_str(), cw, ch);
        return nullptr;
      }
      kinds += k ? ",tiff" : "tiff";
    }
    if (k == 0) {
      w = cw;
      h = ch;
    } else if (cw != w || ch != h) {
      log_error("The three captures differ in size: %s is %dx%d, %s is %dx%d\n", control_escaped(files[0]).c_str(), w,
              h, control_escaped(files[k]).c_str(), cw, ch);
      return delete proc, nullptr;
    }
    for (size_t i = 0; i < channel.size(); ++i) proc->imgdata.image[i][k] = channel[i];
  }
  if (exposure[0] > 0 && exposure[1] > 0 && exposure[2] > 0) {
    for (int k = 1; k < 3; ++k) {
      const double scale = exposure[0] / exposure[k];
      if (scale == 1.0) continue;
      log_info("Channel %c scaled by %.4g to the first capture's exposure\n", "RGB"[k], scale);
      for (size_t i = 0; i < (size_t)w * h; ++i)
        proc->imgdata.image[i][k] = (ushort)std::min(65535.0, std::round(proc->imgdata.image[i][k] * scale));
      for (uint16_t& v : half_planes[k]) v = (uint16_t)std::min(65535.0, std::round(v * scale));
    }
  }
  source = "three:" + kinds;
  return proc;
}

// The frame cut from the image: --roi auto's detected crop, the ROI given or the inset crop, checked and clamped.
static bool frame_region(LibRaw* proc, int w, int h, float white, const int* roi, const int inset[4],
                         FrameDetection* frame_det, const FrameDetectionParams& det_params, int region[4]) {
  if (frame_det) {
    FilmImage fi = film_image_from_interleaved(&proc->imgdata.image[0][0], w, h, 4, 0, white);
    FrameDetectionParams params = det_params;
    detect_frame_or_fallback(fi, params, *frame_det);
    if (frame_det->conf >= kLowFrameConfidence) std::copy(frame_det->crop, frame_det->crop + 4, region);
  } else if (roi || inset[2] > 0) {
    // As load_raw: an ROI (or inset crop) outside the image fails here, before the analysis runs the search, and one
    // past its right or bottom edge is clamped to it.
    const int* r = roi ? roi : inset;
    if (r[0] < 0 || r[1] < 0 || r[0] >= w || r[1] >= h || r[2] <= 0 || r[3] <= 0) {
      log_error("%s [%d, %d, %d, %d] is outside the image (%dx%d)\n", roi ? "ROI" : "The inset crop", r[0], r[1], r[2],
                r[3], w, h);
      return false;
    }
    region[0] = r[0];
    region[1] = r[1];
    region[2] = std::min(r[2], w - r[0]);
    region[3] = std::min(r[3], h - r[1]);
  }
  return true;
}

RgbInputSession::~RgbInputSession() = default;

bool RgbInputSession::open(const std::vector<std::string>& files, InputMode mode, bool camera_rgb, int qual, bool crop,
                           bool want_half_size, std::string& source, const std::string& input_profile) {
  proc_.reset();
  half_.reset();
  mode_ = mode;
  w_ = 0;
  h_ = 0;
  white_ = 65535.0f;
  for (int k = 0; k < 3; ++k) {
    half_planes_[k].clear();
    half_w_[k] = 0;
    half_h_[k] = 0;
  }
  std::memset(inset_, 0, sizeof(inset_));
  std::memset(region_, 0, sizeof(region_));
  roi_given_ = false;
  frame_det_given_ = false;

  if (mode != InputMode::kRgbFile && !input_profile.empty()) {
    log_error("--input_profile applies only to an RGB TIFF or JPEG\n");
    return false;
  }
  LibRaw* proc = mode == InputMode::kRgbFile
                     ? read_rgb_file(files, camera_rgb, w_, h_, source, input_profile)
                     : read_three_captures(files, qual, crop, want_half_size, w_, h_, white_, half_planes_, half_w_,
                                           half_h_, inset_, source);
  if (!proc) return false;
  proc_.reset(proc);

  // The analysis reads the image at half size (below), which an image one pixel wide or high does not have.
  if (want_half_size && (w_ < 2 || h_ < 2)) {
    log_error("%s is %dx%d: the analysis needs an image at least 2 pixels wide and high\n",
              control_escaped(files[0]).c_str(), w_, h_);
    proc_.reset();
    return false;
  }
  region_[0] = 0;
  region_[1] = 0;
  region_[2] = w_;
  region_[3] = h_;
  return true;
}

bool RgbInputSession::resolve_region(const int* roi, FrameDetection* frame_det,
                                     const FrameDetectionParams& det_params) {
  if (!proc_) return false;
  region_[0] = 0;
  region_[1] = 0;
  region_[2] = w_;
  region_[3] = h_;
  roi_given_ = (roi != nullptr);
  frame_det_given_ = (frame_det != nullptr);
  return frame_region(proc_.get(), w_, h_, white_, roi, inset_, frame_det, det_params, region_);
}

void RgbInputSession::detect_base_frame(FrameDetection& base_det,
                                        const FrameDetectionParams* base_det_params) const {
  if (!proc_ || mode_ != InputMode::kRgbFile) return;
  const FilmImage fi = film_image_from_interleaved(&proc_->imgdata.image[0][0], w_, h_, 4, 0, white_);
  const FrameDetectionParams params = base_det_params ? *base_det_params : FrameDetectionParams{};
  detect_film_frame(fi, params, base_det);
}

bool RgbInputSession::prepare_half_size() {
  if (!proc_) return false;
  if (half_) return true;
  if (w_ < 2 || h_ < 2) return false;
  const int hw = w_ / 2, hh = h_ / 2;
  std::unique_ptr<LibRaw> half(new_image_proc(hw, hh));
  if (!half) return false;
  half->imgdata.other.shutter = proc_->imgdata.other.shutter;
  half->imgdata.other.iso_speed = proc_->imgdata.other.iso_speed;
  half->imgdata.color.maximum = (unsigned)white_;   // the image's clip, as a RAW's half-size image carries it
  // The full image's size, for the analysis to place --roi auto's detected frame (its crop is in those pixels), and
  // the first RAW capture's inset crop in those pixels when it is the frame, for the analysis to search it as it
  // does --roi (and as one RAW's CFA path does): a zero size when it is not.
  half->imgdata.rawdata.sizes.width = (ushort)w_;
  half->imgdata.rawdata.sizes.height = (ushort)h_;
  auto& frame_crop = half->imgdata.rawdata.sizes.raw_inset_crops[0];
  frame_crop = {};
  if (!roi_given_ && !frame_det_given_ && inset_[2] > 0) {
    frame_crop.cleft = (ushort)region_[0];
    frame_crop.ctop = (ushort)region_[1];
    frame_crop.cwidth = (ushort)region_[2];
    frame_crop.cheight = (ushort)region_[3];
  }
  // Three captures: each channel's own half-size image (above), when all three have the image's half size. They are
  // the whole image whatever the frame (--roi, --roi auto's or the inset crop), which is cut after the analysis.
  bool planes = mode_ == InputMode::kThreeShot;
  for (int k = 0; k < 3 && planes; ++k) planes = half_w_[k] == hw && half_h_[k] == hh && !half_planes_[k].empty();
  if (planes) {
    for (size_t i = 0; i < (size_t)hw * hh; ++i)
      for (int k = 0; k < 3; ++k) half->imgdata.image[i][k] = half_planes_[k][i];
  }
#pragma omp parallel for schedule(static)
  for (int y = 0; y < (planes ? 0 : hh); ++y) {
    for (int x = 0; x < hw; ++x) {
      const ushort* a = proc_->imgdata.image[(size_t)(2 * y) * w_ + 2 * x];
      const ushort* b = proc_->imgdata.image[(size_t)(2 * y) * w_ + 2 * x + 1];
      const ushort* c = proc_->imgdata.image[(size_t)(2 * y + 1) * w_ + 2 * x];
      const ushort* d = proc_->imgdata.image[(size_t)(2 * y + 1) * w_ + 2 * x + 1];
      for (int k = 0; k < 3; ++k)
        half->imgdata.image[(size_t)y * hw + x][k] = (ushort)((a[k] + b[k] + c[k] + d[k] + 2) / 4);
    }
  }
  for (int k = 0; k < 3; ++k) half_planes_[k].clear();
  half_ = std::move(half);
  return true;
}

void RgbInputSession::release_half_size() { half_.reset(); }

std::unique_ptr<LibRaw> RgbInputSession::take_full() {
  if (!proc_) return nullptr;
  release_half_size();
  if (region_[0] || region_[1] || region_[2] != w_ || region_[3] != h_) {
    if (!extract_roi_and_transform(proc_.get(), region_[0], region_[1], region_[2], region_[3], 0, false, false)) {
      proc_->free_image();
      proc_.reset();
      return nullptr;
    }
  }
  log_info("Processed image size: %dx%d\n", proc_->imgdata.sizes.iwidth, proc_->imgdata.sizes.iheight);
  return std::move(proc_);
}

LibRaw* load_rgb_input(const std::vector<std::string>& files, InputMode mode, bool camera_rgb, int qual,
                       bool crop, const int* roi,
                       const HalfSizeAnalysis& analyse, FrameDetection* frame_det,
                       const FrameDetectionParams& det_params, std::string& source,
                       FrameDetection* base_det, const FrameDetectionParams* base_det_params,
                       const std::string& input_profile) {
  RgbInputSession session;
  if (!session.open(files, mode, camera_rgb, qual, crop, static_cast<bool>(analyse), source, input_profile))
    return nullptr;
  if (!session.resolve_region(roi, frame_det, det_params)) return nullptr;
  if (mode == InputMode::kRgbFile && base_det) session.detect_base_frame(*base_det, base_det_params);
  // As load_raw: the analysis sees the whole image at half size (the film base's statistics read the rebate and the
  // gaps around the frame, not only the picture), and places the frame in it (--roi halved, --roi auto's detected
  // crop, or the inset crop halved); the frame is cut from the full image after it.
  if (analyse) {
    if (!session.prepare_half_size() || !analyse(session.half_size())) return nullptr;
  }
  return session.take_full().release();
}

}  // namespace negicc
