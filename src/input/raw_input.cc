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

// neg_process's RAW inputs (see raw_input.h): image geometry and RAW decoding with LibRaw; then the film base read
// from a capture of unexposed film.

#include "input/raw_input.h"

#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

#include <sys/mman.h>
#ifdef __APPLE__
#include <sys/sysctl.h>
#endif
#include <unistd.h>

#include "common.h"
#include "input/rgb_input.h"
#include "profiles/profile_bundle.h"
#include "preprocess/rgb_view.h"

namespace negicc {

// --------------------------------------------------------------------------------------------------------------------
// Geometry
// --------------------------------------------------------------------------------------------------------------------

void normalize_rotation(int& rot_cw, bool& hflip, bool& vflip) {
  rot_cw = ((rot_cw % 360) + 360) % 360;
  if (rot_cw == 180) {
    hflip = !hflip;
    vflip = !vflip;
    rot_cw = 0;
  }
}

bool extract_roi_and_transform(LibRaw* proc, int rx, int ry, int rw, int rh,
                               int rot_cw, bool hflip, bool vflip) {
  if (!proc || !proc->imgdata.image) return false;

  const int cur_w = proc->imgdata.sizes.iwidth;
  const int cur_h = proc->imgdata.sizes.iheight;
  rx = std::max(0, std::min(rx, cur_w - 1));
  ry = std::max(0, std::min(ry, cur_h - 1));
  rw = std::max(1, std::min(rw, cur_w - rx));
  rh = std::max(1, std::min(rh, cur_h - ry));

  normalize_rotation(rot_cw, hflip, vflip);
  const bool swap_dims = (rot_cw == 90 || rot_cw == 270);
  const int dst_w = swap_dims ? rh : rw;
  const int dst_h = swap_dims ? rw : rh;

  if (rx == 0 && ry == 0 && rw == cur_w && rh == cur_h && rot_cw == 0 && !hflip && !vflip) {
    return true;
  }

  // Done in the image's own buffer, so the decode never holds a second full-size image. Each step moves pixels
  // within the buffer; the pages past the region are given back to the system (the buffer itself stays where it is:
  // LibRaw keeps track of the image's pointer and frees it, so it is not reallocated; nothing reads past the region
  // again).
  ushort (*img)[4] = proc->imgdata.image;
  const size_t n = (size_t)rw * rh;
  auto give_back_tail = [&]() {
    const uintptr_t page = (uintptr_t)sysconf(_SC_PAGESIZE);
    const uintptr_t tail = ((uintptr_t)(img + n) + page - 1) / page * page;
    const uintptr_t end = (uintptr_t)(img + (size_t)cur_w * cur_h) / page * page;
    if (end > tail) madvise((void*)tail, end - tail, MADV_DONTNEED);
  };

  // 1. The region to the start of the buffer, row by row in order: a row moves toward lower addresses and lands
  //    below the next rows' pixels (row y ends at y * rw + rw <= (ry + y + 1) * cur_w + rx), so no row overwrites
  //    one not yet moved.
  if (rx != 0 || ry != 0 || rw != cur_w) {
    if (rw == cur_w) {
      memmove(img, img + (size_t)ry * cur_w, n * sizeof(*img));
    } else {
      for (int y = 0; y < rh; ++y) memmove(img + (size_t)y * rw, img + (size_t)(ry + y) * cur_w + rx, rw * sizeof(*img));
    }
  }

  // 2. A quarter turn of a region that is not square: an in-place transposition (rh x rw to rw x rh) by row and column
  //    permutations (Catanzaro, Keller and Garland, "A decomposition for in-place matrix transposition", PPoPP 2014),
  //    each pass parallel, with a buffer per thread of one row, or of a column block one cache line wide; then the
  //    flip below. For a region of m rows of n pixels, c = gcd(m, n), a = m / c, b = n / c:
  //      a. if c > 1, column j rotates up by j / b: new[i][j] = old[(i + j / b) mod m][j];
  //      b. row i is scattered: new[i][((i + j / b) mod m + j m) mod n] = old[i][j];
  //      c. column j is gathered: new[i][j] = old[(j + i n - i / a) mod m][j];
  //    and the buffer then holds the n x m transposed image, row after row.
  //    The passes take the program's thread count. Measured on a 192-thread x86 machine, a 9000 x 6000 region of a
  //    60 MP RAW, one conversion at a time: 1.27 s on 1 thread, 0.41 s on 4, 0.22 s on 8, 0.13 s on 16 (the default)
  //    and 0.11 s on 24, so they gain up to the default and a little past it. The result is the same at 1, 4 and 16
  //    threads (each thread writes only its own rows, or its own block of columns, in each pass), and a
  //    ThreadSanitizer build found no race.
  if (swap_dims && rw != rh) {
    const int64_t m = rh, nn = rw;
    const int64_t c = std::gcd(m, nn), a = m / c, b = nn / c;
#ifdef _SC_LEVEL1_DCACHE_LINESIZE
    long line = sysconf(_SC_LEVEL1_DCACHE_LINESIZE);
#elif defined(__APPLE__)
    long line = 0;
    size_t line_size = sizeof line;
    if (sysctlbyname("hw.cachelinesize", &line, &line_size, nullptr, 0) != 0) line = 0;
#else
    long line = 0;
#endif
    const int64_t block = std::max<int64_t>(1, (line > 0 ? line : (long)sizeof(*img)) / (long)sizeof(*img));
    const int threads = omp_get_max_threads();
    const int64_t per = std::max(m * block + block, nn);   // a column block and its j mod m, or a row
    std::vector<uint64_t> scratch;
    try {
      scratch.resize((size_t)threads * per);
    } catch (const std::bad_alloc&) {
      log_error("Failed to allocate memory for transformed ROI (%dx%d)\n", dst_w, dst_h);
      return false;
    }
    static_assert(sizeof(*img) == sizeof(uint64_t), "a pixel is four 16-bit samples");
    auto at = [img, nn](int64_t i, int64_t j) { return img[i * nn + j]; };
    // The indices are kept by additions, not divisions per pixel. Column passes go a block of columns at a time
    // through the thread's buffer: the block's rows copied in, then each row written back from the rows it gathers.
    // a. Column j rotates up by r = j / b (< c <= m): new[i][j] = old[i + r (mod m)][j].
    if (c > 1) {
      #pragma omp parallel for schedule(dynamic)
      for (int64_t j0 = 0; j0 < nn; j0 += block) {
        uint64_t* t = scratch.data() + (size_t)omp_get_thread_num() * per;
        const int64_t w = std::min(block, nn - j0);
        for (int64_t i = 0; i < m; ++i) memcpy(t + i * w, at(i, j0), w * sizeof(uint64_t));
        for (int64_t k = 0; k < w; ++k) {
          const int64_t r = (j0 + k) / b;
          for (int64_t i = 0, src = r; i < m; ++i, src = src + 1 == m ? 0 : src + 1)
            memcpy(at(i, j0 + k), t + src * w + k, sizeof(uint64_t));
        }
      }
    }
    // b. Row i is scattered: new[i][d] = old[i][j], d = ((i + j / b) mod m + j m) mod n, as (i + q) mod m mod n
    //    (q = j / b, changing every b pixels) plus j m mod n (growing by m mod n).
    const int64_t m_mod_n = m % nn;
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < m; ++i) {
      uint64_t* t = scratch.data() + (size_t)omp_get_thread_num() * per;
      memcpy(t, at(i, 0), nn * sizeof(uint64_t));
      int64_t jm = 0;
      for (int64_t q = 0, j = 0; j < nn; ++q) {
        const int64_t head = ((i + q) % m) % nn;
        for (const int64_t stop = std::min(nn, j + b); j < stop; ++j) {
          int64_t d = head + jm;
          if (d >= nn) d -= nn;
          memcpy(at(i, d), t + j, sizeof(uint64_t));
          jm += m_mod_n;
          if (jm >= nn) jm -= nn;
        }
      }
    }
    // c. Column j is gathered: new[i][j] = old[s][j], s = (j + i n - i / a) mod m = (j mod m + base(i)) mod m, where
    //    base(i) = (i n - i / a) mod m does not depend on the column (one table for the pass).
    std::vector<int64_t> base;
    try {
      base.resize((size_t)m);
    } catch (const std::bad_alloc&) {
      log_error("Failed to allocate memory for transformed ROI (%dx%d)\n", dst_w, dst_h);
      return false;
    }
    for (int64_t i = 0, v = 0, n_mod_m = nn % m; i < m; ++i) {
      base[(size_t)i] = v;
      v += n_mod_m;
      if ((i + 1) % a == 0) v -= 1;
      v = ((v % m) + m) % m;
    }
    #pragma omp parallel for schedule(dynamic)
    for (int64_t j0 = 0; j0 < nn; j0 += block) {
      uint64_t* t = scratch.data() + (size_t)omp_get_thread_num() * per;
      const int64_t w = std::min(block, nn - j0);
      int64_t* jmod = reinterpret_cast<int64_t*>(t + m * w);   // the block's j mod m, after its rows
      for (int64_t k = 0; k < w; ++k) jmod[k] = (j0 + k) % m;
      for (int64_t i = 0; i < m; ++i) memcpy(t + i * w, at(i, j0), w * sizeof(uint64_t));
      for (int64_t i = 0; i < m; ++i) {
        for (int64_t k = 0; k < w; ++k) {
          int64_t src = jmod[k] + base[(size_t)i];
          if (src >= m) src -= m;
          memcpy(at(i, j0 + k), t + src * w + k, sizeof(uint64_t));
        }
      }
    }
    if (rot_cw == 90) hflip = !hflip;
    else vflip = !vflip;
  }

  //    A square region swaps pixels across its diagonal. Either way the transposition is followed by a flip: 90
  //    degrees clockwise flips the columns of the transposed image, 270 its rows.
  if (swap_dims && rw == rh) {
    #pragma omp parallel for schedule(dynamic, 64)
    for (int y = 0; y < rh; ++y) {
      for (int x = y + 1; x < rw; ++x) std::swap(img[(size_t)y * rw + x], img[(size_t)x * rw + y]);
    }
    if (rot_cw == 90) hflip = !hflip;
    else vflip = !vflip;
  }

  // 3. The flips, in place: rows swapped end for end, pixels within each row.
  if (vflip) {
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < dst_h / 2; ++y) {
      std::swap_ranges(img + (size_t)y * dst_w, img + (size_t)y * dst_w + dst_w, img + (size_t)(dst_h - 1 - y) * dst_w);
    }
  }
  if (hflip) {
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < dst_h; ++y) std::reverse(img + (size_t)y * dst_w, img + (size_t)y * dst_w + dst_w);
  }

  give_back_tail();
  proc->imgdata.sizes.iwidth = dst_w;
  proc->imgdata.sizes.iheight = dst_h;
  return true;
}

void clamp_rect(int r[4], int bw, int bh) {
  r[2] = std::min(r[2], bw);
  r[3] = std::min(r[3], bh);
  r[0] = std::min(std::max(0, r[0]), bw - r[2]);
  r[1] = std::min(std::max(0, r[1]), bh - r[3]);
}

void detect_frame_or_fallback(const FilmImage& mosaic, const FrameDetectionParams& params, FrameDetection& det,
                              const double* base) {
  FrameDetectionParams p = params;
  if (detect_film_frame_given_base(mosaic, p, base, det)) return;
  const std::string why = det.reason;
  det = FrameDetection();
  det.ok = false;
  det.conf = 0.0f;
  det.reason = why.empty() ? "no film frame found" : why;
  log_warn("film frame detection failed (%s); falling back to the full visible frame\n",
          det.reason.c_str());
}

// --------------------------------------------------------------------------------------------------------------------
// RAW decoding
// --------------------------------------------------------------------------------------------------------------------

namespace {

inline bool str_contains_ci(const std::string& str, const std::string& sub) {
  auto it = std::search(
    str.begin(), str.end(),
    sub.begin(), sub.end(),
    [](char a, char b) { return std::tolower((unsigned char)a) == std::tolower((unsigned char)b); }
  );
  return it != str.end();
}

}  // namespace

// 4-shot pixel shift merge is only available with Sony A7RM4 camera.
bool is_sony_a7rm4(LibRaw* proc) {
  if (!proc) return false;
  return str_contains_ci(proc->imgdata.idata.make, "Sony") &&
         str_contains_ci(proc->imgdata.idata.model, "7RM4");
}

// Checks if the camera has Sony Bayer RGGB CFA geometry.
bool is_sony_cfa_geometry(LibRaw* proc) {
  if (!proc || !proc->imgdata.idata.filters) return false;
  if (!str_contains_ci(proc->imgdata.idata.make, "Sony")) return false;
  // Standard RGGB Bayer CFA layout:
  // (0, 0)=R(0), (0, 1)=G(1 or 3), (1, 0)=G(1 or 3), (1, 1)=B(2)
  return proc->COLOR(0, 0) == 0 &&
         (proc->COLOR(0, 1) == 1 || proc->COLOR(0, 1) == 3) &&
         (proc->COLOR(1, 0) == 1 || proc->COLOR(1, 0) == 3) &&
         proc->COLOR(1, 1) == 2;
}

namespace {

// A DNG whose UniqueCameraModel starts with spaces (e.g. SilverFast's "  Multiple Frame Scanner FS") leaves
// LibRaw::open_file with make[0] == '\0' (tiff.cpp splits UniqueCameraModel at the first space), so LibRaw rejects it
// with LIBRAW_FILE_UNSUPPORTED. A stream wrapper that advances IFD0's UniqueCameraModel (0xc614) offset past any
// leading spaces lets LibRaw open the file in place without copying the image data.
class PatchedHeaderStream : public LibRaw_bigfile_datastream {
 public:
  explicit PatchedHeaderStream(const char* fname) : LibRaw_bigfile_datastream(fname) {
    if (!valid()) return;
    uint8_t hdr[8] = {0};
    seek(0, SEEK_SET);
    if (LibRaw_bigfile_datastream::read(hdr, 1, 8) != 8) return;
    const bool le = hdr[0] == 'I' && hdr[1] == 'I';
    const bool be = hdr[0] == 'M' && hdr[1] == 'M';
    if (!le && !be) return;
    auto u16 = [&](const uint8_t* p) -> uint16_t {
      return le ? (uint16_t)(p[0] | (p[1] << 8)) : (uint16_t)((p[0] << 8) | p[1]);
    };
    auto u32 = [&](const uint8_t* p) -> uint32_t {
      return le ? ((uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24))
                : (((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | (uint32_t)p[3]);
    };
    const uint32_t ifd0 = u32(hdr + 4);
    if (ifd0 + 2 > size()) return;
    uint8_t nbuf[2] = {0};
    seek(ifd0, SEEK_SET);
    if (LibRaw_bigfile_datastream::read(nbuf, 1, 2) != 2) return;
    const uint16_t ntags = u16(nbuf);
    if (ifd0 + 2 + (INT64)ntags * 12 > size()) return;
    std::vector<uint8_t> entries((size_t)ntags * 12);
    if (LibRaw_bigfile_datastream::read(entries.data(), 1, entries.size()) != (int)entries.size()) return;
    bool has_dng = false;
    uint32_t ucm_cnt = 0, ucm_off = 0;
    for (uint16_t i = 0; i < ntags; ++i) {
      const uint8_t* e = entries.data() + (size_t)i * 12;
      const uint16_t tag = u16(e);
      if (tag == 0xc612) has_dng = true;
      if (tag == 0xc614 && u16(e + 2) == 2) {
        ucm_cnt = u32(e + 4);
        ucm_off = u32(e + 8);
      }
    }
    if (has_dng && ucm_cnt > 4 && ucm_cnt <= 256 && (INT64)ucm_off + ucm_cnt <= size()) {
      patch_.resize(ucm_cnt);
      seek(ucm_off, SEEK_SET);
      if (LibRaw_bigfile_datastream::read(patch_.data(), 1, ucm_cnt) == (int)ucm_cnt && patch_[0] == ' ') {
        for (size_t i = 0; i < patch_.size() && patch_[i] == ' '; ++i) patch_[i] = '_';
        patch_off_ = ucm_off;
        patched_ = true;
      }
    }
    seek(0, SEEK_SET);
  }
  bool is_patched() const { return patched_; }
  int read(void* ptr, size_t sz, size_t nmemb) override {
    const INT64 pos = tell();
    const int r = LibRaw_bigfile_datastream::read(ptr, sz, nmemb);
    if (patched_ && r > 0) {
      const INT64 end = pos + (INT64)r * (INT64)sz;
      const INT64 p0 = patch_off_, p1 = patch_off_ + (INT64)patch_.size();
      const INT64 lo = std::max(pos, p0), hi = std::min(end, p1);
      if (lo < hi) {
        std::memcpy(static_cast<uint8_t*>(ptr) + (lo - pos), patch_.data() + (lo - p0), (size_t)(hi - lo));
      }
    }
    return r;
  }

 private:
  INT64 patch_off_ = 0;
  std::vector<uint8_t> patch_;
  bool patched_ = false;
};

}  // namespace

int open_raw_file(LibRaw* proc, const std::string& fn) {
  int ret = proc->open_file(fn.c_str());
  if (ret == LIBRAW_FILE_UNSUPPORTED) {
    // LibRaw keeps reading the stream after it opens (unpack, unpack_thumb), so the stream lives on the heap and proc
    // owns it, as LibRaw::open_file owns its own: input_internal makes LibRaw delete it on recycle() and in its
    // destructor.
    PatchedHeaderStream* stream = new PatchedHeaderStream(fn.c_str());
    if (stream->valid() && stream->is_patched()) {
      internal_data_t& id = proc->get_internal_data_pointer()->internal_data;
      id.input_internal = 0;
      ret = proc->open_datastream(stream);
      if (ret == LIBRAW_SUCCESS) {
        id.input_internal = 1;
        return ret;
      }
    }
    delete stream;
  }
  return ret;
}

bool raw_levels_valid(const LibRaw& proc, const std::string& fn) {
  const auto& C = proc.imgdata.color;
  const unsigned sample_max = std::numeric_limits<uint16_t>::max();
  if (C.maximum == 0 || C.maximum > sample_max) {
    log_error("%s: white level %u is outside the 16-bit sample's range (1 to %u)\n", control_escaped(fn).c_str(),
              C.maximum, sample_max);
    return false;
  }
  // A DNG's black levels as the file gives them (BlackLevel, its deltas averaged in), each of which must round to a
  // sample's value (dng_fcblack[4] and [5] hold the pattern's size, not a level). They are tested as given, not
  // through LibRaw's integer black: LibRaw converts them to unsigned, which is undefined for a level outside that
  // type, and the result differs by machine (a negative level wraps on x86-64, where a sum of two can wrap back into
  // range, and becomes 0 on ARM64), so the integer does not show what the file held.
  const auto& D = C.dng_levels;
  const auto a_sample = [](float v) {
    const double r = std::floor((double)v + 0.5);
    return r >= 0.0 && r <= (double)sample_max;   // false for a NaN
  };
  float dng_black = D.dng_fblack;
  bool dng_ok = a_sample(dng_black);
  for (int i = 0; i < LIBRAW_CBLACK_SIZE && dng_ok; ++i) {
    if (i != 4 && i != 5 && !a_sample(D.dng_fcblack[i])) dng_ok = false, dng_black = D.dng_fcblack[i];
  }
  if (!dng_ok) {
    log_error("%s: DNG black level %.0f is outside the 16-bit sample's range (0 to %u)\n", control_escaped(fn).c_str(),
              dng_black, sample_max);
    return false;
  }
  // The black of a photosite is black + cblack[colour] + its cblack[6..] pattern entry (as subtract_cfa_black_in_place
  // and prepare_white_light_mosaic take it); a negative one wraps to a large unsigned value.
  unsigned cblack_max = 0, pattern_max = 0;
  for (int i = 0; i < 4; ++i) cblack_max = std::max(cblack_max, C.cblack[i]);
  const unsigned dr = C.cblack[4], dc = C.cblack[5];
  if (dr > 0 && dc > 0 && (size_t)dr * dc <= LIBRAW_CBLACK_SIZE - 6) {
    for (unsigned i = 0; i < dr * dc; ++i) pattern_max = std::max(pattern_max, C.cblack[6 + i]);
  }
  const struct { const char* name; unsigned value; } parts[3] = {
      {"black level", C.black}, {"per-channel black level", cblack_max}, {"black level pattern entry", pattern_max}};
  for (const auto& p : parts) {
    if (p.value > sample_max) {
      log_error("%s: %s %u is outside the 16-bit sample's range (0 to %u)\n", control_escaped(fn).c_str(), p.name,
                p.value, sample_max);
      return false;
    }
  }
  const uint64_t black_max = (uint64_t)C.black + cblack_max + pattern_max;
  if (black_max >= C.maximum) {
    log_error("%s: black level %llu is not below the white level %u\n", control_escaped(fn).c_str(),
              (unsigned long long)black_max, C.maximum);
    return false;
  }
  return true;
}

int open_and_unpack_raw_file(LibRaw* proc, const std::string& fn) {
  int ret = open_raw_file(proc, fn);
  if (ret != LIBRAW_SUCCESS) return ret;
  // LibRaw's dcraw_process replaces the image after demosaicing when the sensor's photosites are not a square grid:
  // turned 45 degrees (fuji_rotate: a Fuji Super CCD, or a DNG with CFALayout 2) or stretched to square pixels
  // (stretch: a pixel aspect other than 1). Either changes sizes.width and height but not iwidth and iheight, and puts
  // the picture off the sensor's pixel grid that crops, regions, the film base and flat fields are given in.
  if (proc->is_fuji_rotated()) {
    log_error("%s: the sensor's photosites are on a 45-degree grid (a Fuji Super CCD, or a DNG with CFALayout 2), "
              "which is not supported\n", control_escaped(fn).c_str());
    return LIBRAW_FILE_UNSUPPORTED;
  }
  if (proc->imgdata.sizes.pixel_aspect != 1) {
    log_error("%s: the sensor's pixels are not square (pixel aspect %g), which is not supported\n",
              control_escaped(fn).c_str(), proc->imgdata.sizes.pixel_aspect);
    return LIBRAW_FILE_UNSUPPORTED;
  }
  // An X-Trans pattern (filters 9) has three colours, 0 R, 1 G and 2 B, and COLOR() gives them as they are: LibRaw
  // clamps a RAF's to these but takes a DNG's CFAPattern as written, masked to 0..3. Every reader of the colours takes
  // them as 0..2 (a Bayer pattern's 3, its second green, comes from LibRaw's 2-bit filters and is read as such).
  if (proc->imgdata.idata.filters == 9) {
    for (int r = 0; r < 6; ++r) {
      for (int c = 0; c < 6; ++c) {
        const int k = proc->imgdata.idata.xtrans[r][c];
        if (k < 0 || k > 2) {
          log_error("%s: the 6x6 colour filter pattern holds colour %d at row %d, column %d; its colours are 0 (red), "
                    "1 (green) and 2 (blue)\n", control_escaped(fn).c_str(), k, r, c);
          return LIBRAW_FILE_UNSUPPORTED;
        }
      }
    }
  }
  log_info("Image size: %dx%d\n", proc->imgdata.sizes.iwidth, proc->imgdata.sizes.iheight);
  ret = proc->unpack();
  if (ret == LIBRAW_SUCCESS && !raw_levels_valid(*proc, fn)) ret = LIBRAW_DATA_ERROR;
  return ret;
}


bool film_image_from_raw(LibRaw& proc, FilmImage& img) {
  const auto& sz = proc.imgdata.sizes;
  const auto& C = proc.imgdata.color;
  const float black = (float)C.black;
  float cblack[4];
  for (int c = 0; c < 4; ++c) cblack[c] = black + (float)C.cblack[c];
  const float white = std::max(1.0f, (float)C.maximum - black);
  const unsigned filters = proc.imgdata.idata.filters;
  const ushort* raw = proc.imgdata.rawdata.raw_image;
  if (!raw) {
    const int ncomp = proc.imgdata.rawdata.color4_image ? 4 : proc.imgdata.rawdata.color3_image ? 3 : 0;
    if (filters || !ncomp || (proc.imgdata.idata.colors != 3 && proc.imgdata.idata.colors != 4)) return false;
    const ushort* linear =
        ncomp == 4 ? &proc.imgdata.rawdata.color4_image[0][0] : &proc.imgdata.rawdata.color3_image[0][0];
    const ptrdiff_t pitch = sz.raw_pitch / 2 / ncomp;
    if (sz.width <= 0 || sz.height <= 0 || sz.top_margin + sz.height > sz.raw_height ||
        sz.left_margin + sz.width > pitch) {
      return false;
    }
    const ushort* origin = linear + ((size_t)sz.top_margin * pitch + sz.left_margin) * ncomp;
    img = film_image_from_interleaved(origin, sz.width, sz.height, ncomp, pitch * ncomp, white);
    for (int c = 0; c < 3; ++c) img.ch[c].black = cblack[c];
    return true;
  }
  const ptrdiff_t stride = sz.raw_pitch / 2;
  // The visible area must lie inside the raw buffer (prepare_white_light_mosaic refuses such a RAW the same way).
  if (sz.width <= 0 || sz.height <= 0 || sz.top_margin + sz.height > sz.raw_height ||
      sz.left_margin + sz.width > stride) {
    return false;
  }
  const ushort* origin = raw + (size_t)sz.top_margin * stride + sz.left_margin;
  if (!filters) {
    img = film_image_from_planes(origin, origin, origin, sz.width, sz.height, stride, white);
    for (FilmChannel& ch : img.ch) ch.black = cblack[0];
  } else if (!film_image_from_cfa(origin, sz.width, sz.height, stride, filters == 9 ? 6 : 2,
                                  [&proc](int row, int col) { return proc.COLOR(row, col); }, cblack, white, img)) {
    return false;
  }
  const unsigned dr = C.cblack[4], dc = C.cblack[5];
  if (dr > 0 && dc > 0 && (size_t)dr * dc <= LIBRAW_CBLACK_SIZE - 6) {
    for (FilmChannel& ch : img.ch) {
      // The pattern rows (columns) the lattice visits: y0 + j * step modulo dr (dc), for every j.
      std::vector<char> row_hit(dr, 0), col_hit(dc, 0);
      for (unsigned j = 0; j < dr; ++j) row_hit[(ch.y0 + j * img.step) % dr] = 1;
      for (unsigned i = 0; i < dc; ++i) col_hit[(ch.x0 + i * img.step) % dc] = 1;
      double sum = 0.0;
      int n = 0;
      for (unsigned r = 0; r < dr; ++r) {
        if (!row_hit[r]) continue;
        for (unsigned c = 0; c < dc; ++c) {
          if (!col_hit[c]) continue;
          sum += C.cblack[6 + r * dc + c];
          ++n;
        }
      }
      ch.black += (float)(sum / n);
    }
  }
  return true;
}

static ushort (*alloc_half(const LibRaw* proc, int& hw, int& hh))[4] {
  hw = (proc->imgdata.sizes.iwidth + 1) / 2;
  hh = (proc->imgdata.sizes.iheight + 1) / 2;
  return (ushort(*)[4])::calloc((size_t)hw * hh, sizeof(ushort[4]));
}

// Replaces proc's image with img (w x h, ::calloc-allocated; proc takes ownership: LibRaw 0.22 free_image
// calls ::free on an unregistered buffer).
static void replace_image(LibRaw* proc, ushort (*img)[4], int w, int h) {
  proc->free_image();
  proc->imgdata.image = img;
  proc->imgdata.sizes.iwidth = w;
  proc->imgdata.sizes.iheight = h;
}

// LibRaw's half-size readout does not serve an X-Trans RAW (filters 9): its 2x2 quads hold several photosites of one
// colour, which LibRaw's OpenMP loop writes in a race, and the quads of only green photosites get no R or B. Replaces
// LibRaw's full-size readout in proc with a half-size image of each quad's mean per colour; R and B of the green-only
// quads are the mean of their left and right neighbours, as LibRaw's pre_interpolate fills them. False when out of
// memory.
static bool shrink_xtrans(LibRaw* proc) {
  const int w = proc->imgdata.sizes.iwidth, h = proc->imgdata.sizes.iheight;
  int hw = 0, hh = 0;
  const ushort(*full)[4] = proc->imgdata.image;
  ushort(*half)[4] = alloc_half(proc, hw, hh);
  if (!half) return false;
  #pragma omp parallel for schedule(static)
  for (int y = 0; y < hh; ++y) {
    for (int x = 0; x < hw; ++x) {
      unsigned sum[3] = {0, 0, 0}, n[3] = {0, 0, 0};
      for (int r = 2 * y; r < std::min(2 * y + 2, h); ++r) {
        for (int c = 2 * x; c < std::min(2 * x + 2, w); ++c) {
          const int k = proc->COLOR(r, c);
          sum[k] += full[(size_t)r * w + c][k];
          n[k]++;
        }
      }
      for (int k = 0; k < 3; ++k) half[(size_t)y * hw + x][k] = n[k] ? (ushort)((sum[k] + n[k] / 2) / n[k]) : 0;
    }
  }
  #pragma omp parallel for schedule(static)
  for (int y = 0; y < hh; ++y) {
    for (int x = 0; x < hw; ++x) {
      ushort* px = half[(size_t)y * hw + x];
      if ((px[0] | px[2]) || hw < 2) continue;
      const ushort* l = half[(size_t)y * hw + std::max(x - 1, 0)];
      const ushort* r = half[(size_t)y * hw + std::min(x + 1, hw - 1)];
      for (int k = 0; k < 3; k += 2) px[k] = x > 0 && x + 1 < hw ? (l[k] + r[k]) >> 1 : (x > 0 ? l : r)[k];
    }
  }
  replace_image(proc, half, hw, hh);
  return true;
}

// Reads LibRaw's half-size image of the unpacked RAW of proc (black subtracted, every 2x2 quad one pixel), before any
// processing, and hands proc holding it to analyse. proc is then left as unpack() left it. False when proc is not a
// 3-colour Bayer or X-Trans RAW (shrink_xtrans). For both, LibRaw's first three channels are R, G and B.
bool flat_after_half_size(const LibRaw& r) {
  const auto& S = r.imgdata.rawdata.sizes;
  return r.imgdata.idata.filters && S.width > 0 && S.height > 0 && S.width % 2 == 0 && S.height % 2 == 0;
}

// The colour of each photosite of a 6x6 tile as the flat field takes it (0 R, 1 G, 2 B; the second green is green).
static std::array<uint8_t, 36> col3_of(LibRaw& proc) {
  std::array<uint8_t, 36> col3{};
  for (int r = 0; r < 6; ++r) {
    for (int c = 0; c < 6; ++c) {
      const int k = proc.COLOR(r, c);
      col3[r * 6 + c] = (uint8_t)(k == 3 ? 1 : k);
    }
  }
  return col3;
}

static bool begin_half_size_read(LibRaw* proc) {
  const unsigned filters = proc->imgdata.idata.filters;
  const bool xtrans = filters == 9;
  if (!proc->imgdata.rawdata.raw_image || (filters <= 1000 && !xtrans) || proc->imgdata.idata.colors != 3) {
    log_error("The parameter search supports only 3-colour Bayer and X-Trans RAW files\n");
    return false;
  }
  const int half_size = proc->imgdata.params.half_size;
  proc->imgdata.params.half_size = xtrans ? 0 : 1;
  const int ret = proc->raw2image_ex(1);
  proc->imgdata.params.half_size = half_size;
  if (ret != LIBRAW_SUCCESS || (xtrans && !shrink_xtrans(proc))) {
    log_error("Cannot read the half-size RAW: %s\n",
            ret != LIBRAW_SUCCESS ? libraw_strerror(ret) : "out of memory");
    proc->free_image();
    proc->raw2image_start();
    return false;
  }
  return true;
}

static void end_half_size_read(LibRaw* proc) {
  // raw2image_ex subtracted the black level from imgdata.color and resized imgdata.sizes; put back what unpack() read.
  proc->free_image();
  proc->raw2image_start();
}


// White-light decode of a rec2020_linear profile bundle, in two steps on an unpacked proc. First, in place on the
// CFA mosaic and in sensor-linear units, the black level is subtracted and the camera's daylight white balance
// (pre_mul over its green) applied. Then (decode_white_light) LibRaw demosaics (AHD by default) to linear Rec.2020
// (output_color 8) through its own camera matrix with no rescaling, so values stay in sensor units. LibRaw clamps
// its output to [0, 65535]; going to Rec.2020 directly, rather than to sRGB and then to Rec.2020, keeps the colours
// between the sRGB and Rec.2020 gamuts that the sRGB clamp lost. This relies on the pinned LibRaw (3rd_party/libraw):
// older releases (0.20) do not implement the Rec.2020 output. When flat is given, it is applied in place on the CFA
// mosaic after black subtraction and white balance. load_raw then multiplies the mosaic by the gains that balance the
// camera channels on the film base (ChannelBalance, scale_white_light_mosaic), so that a light of another colour
// than the profile's is corrected before the camera matrix mixes the channels, not after.
//
// Sets clip_fraction to the fraction of photosites at or above the white level. False, with the reason on stderr,
// when the RAW has no 3-colour CFA or no daylight white balance.
static bool prepare_white_light_mosaic(LibRaw* proc, double& clip_fraction, const negicc::FlatField* flat = nullptr) {
  auto& S = proc->imgdata.sizes;
  auto& C = proc->imgdata.color;
  uint16_t* raw = proc->imgdata.rawdata.raw_image;
  // A linear (demosaiced) DNG has its three colours per pixel instead of a CFA mosaic: the same black subtraction and
  // daylight white balance apply to each colour.
  const int ncomp = proc->imgdata.rawdata.color4_image ? 4 : proc->imgdata.rawdata.color3_image ? 3 : 0;
  const bool linear = !raw && ncomp && proc->imgdata.idata.colors == 3;
  if (linear) {
    raw = ncomp == 4 ? &proc->imgdata.rawdata.color4_image[0][0] : &proc->imgdata.rawdata.color3_image[0][0];
    if (flat) {
      log_error("--flat applies to a CFA RAW, not a linear DNG\n");
      return false;
    }
  } else if (!raw || !proc->imgdata.idata.filters || proc->imgdata.idata.colors != 3) {
    log_error("The white-light decode needs a 3-colour CFA RAW file or a linear DNG\n");
    return false;
  }
  const int w = S.width, h = S.height, top = S.top_margin, left = S.left_margin;
  const size_t pitch = S.raw_pitch / 2 / (linear ? ncomp : 1);  // pixels per row of the raw buffer
  if (w <= 0 || h <= 0 || top + h > S.raw_height || left + w > (int)pitch) {
    log_error("RAW margins exceed the raw buffer\n");
    return false;
  }
  // Colour of each photosite in a 6x6 tile (Bayer repeats every 2): 0..3 for the black level, 0..2 for the gains.
  uint8_t col4[36], col3[36];
  for (int r = 0; r < 6; ++r)
    for (int c = 0; c < 6; ++c) {
      const int k = proc->COLOR(r, c);
      col4[r * 6 + c] = (uint8_t)(k & 3);
      col3[r * 6 + c] = (uint8_t)(k == 3 ? 1 : k);
    }
  float pre[4];
  for (int i = 0; i < 4; ++i) pre[i] = C.pre_mul[i];
  if (!(pre[3] > 0) || !std::isfinite(pre[3])) pre[3] = pre[1];   // no second green of its own: the first's
  if (!(pre[0] > 0 && pre[1] > 0 && pre[2] > 0) || !std::isfinite(pre[0]) || !std::isfinite(pre[1]) ||
      !std::isfinite(pre[2]) || !std::isfinite(pre[0] / pre[1]) || !std::isfinite(pre[2] / pre[1])) {
    log_error("No daylight white balance (pre_mul) for this camera; the white-light decode needs one\n");
    return false;
  }
  float wb[4];
  for (int i = 0; i < 4; ++i) wb[i] = pre[i] / pre[1];
  const unsigned dr = C.cblack[4], dc = C.cblack[5];
  const bool pattern = dr > 0 && dc > 0 && (size_t)dr * dc <= LIBRAW_CBLACK_SIZE - 6;
  const unsigned white = C.maximum;
  const unsigned clip_level = white - white / 200;

  size_t clipped = 0;
  if (linear) {
    #pragma omp parallel for reduction(+ : clipped) schedule(static)
    for (int y = 0; y < h; ++y) {
      uint16_t* p = raw + ((size_t)(y + top) * pitch + left) * ncomp;
      for (int x = 0; x < w; ++x, p += ncomp) {
        bool clip = false;
        for (int c = 0; c < 3; ++c) {
          clip |= p[c] >= clip_level;
          const float v = std::max(0, (int)p[c] - (int)C.black - (int)C.cblack[c]) * wb[c];
          p[c] = (uint16_t)std::min(std::nearbyint(v), 65535.0f);
        }
        clipped += clip ? 1 : 0;
      }
    }
  }
  #pragma omp parallel for reduction(+ : clipped) schedule(static)
  for (int y = 0; y < (linear ? 0 : h); ++y) {
    uint16_t* p = raw + (size_t)(y + top) * pitch + left;
    for (int x = 0; x < w; ++x) {
      const int k = col4[(y % 6) * 6 + x % 6];
      int black = (int)C.black + (int)C.cblack[k];
      if (pattern) black += (int)C.cblack[6 + (y % dr) * dc + (x % dc)];
      clipped += p[x] >= clip_level ? 1 : 0;
      const float v = std::max(0, (int)p[x] - black) * wb[k];
      p[x] = (uint16_t)std::min(std::nearbyint(v), 65535.0f);
    }
  }
  clip_fraction = (double)clipped / ((double)w * h);
  if (flat) {
    try {
      flat->apply_cfa(raw + (size_t)top * pitch + left, pitch, w, h, col3);
    } catch (const std::exception& e) {
      log_error("%s\n", control_escaped(e.what()).c_str());
      return false;
    }
  }

  // The mosaic is black-subtracted and white-balanced: LibRaw must neither subtract nor rescale again. user_black and
  // user_cblack make every dcraw_process (each restores imgdata.color from the unpacked RAW) take a zero black level,
  // so the mosaic can be decoded more than once (half-size for the search, then the output).
  C.black = 0;
  std::memset(C.cblack, 0, sizeof(C.cblack));
  auto& O = proc->imgdata.params;
  O.user_black = 0;
  for (int i = 0; i < 4; ++i) O.user_cblack[i] = 0;
  O.no_auto_scale = 1;
  O.use_camera_wb = 0;
  O.use_auto_wb = 0;
  for (int i = 0; i < 4; ++i) O.user_mul[i] = 1;
  O.output_color = 8;  // linear Rec.2020, through LibRaw's own camera matrix for this camera
  O.output_bps = 16;
  O.gamm[0] = 1;
  O.gamm[1] = 1;
  O.no_auto_bright = 1;
  O.highlight = 1;
  O.user_flip = 0;
  O.four_color_rgb = 0;
  return true;
}

namespace {

struct LibRawRgb : LibRaw {
  using LibRaw::calloc;
  using LibRaw::convert_to_rgb;
  using LibRaw::libraw_internal_data;

  static void to_rgb(LibRaw* proc) {
    auto& out = (proc->*(&LibRawRgb::libraw_internal_data)).output_data;
    if (!out.histogram) {
      out.histogram = (int(*)[LIBRAW_HISTOGRAM_SIZE])(proc->*(&LibRawRgb::calloc))(1, sizeof(*out.histogram) * 4);
    }
    proc->imgdata.sizes.width = proc->imgdata.sizes.iwidth;
    proc->imgdata.sizes.height = proc->imgdata.sizes.iheight;
    (proc->*(&LibRawRgb::convert_to_rgb))();
  }
};

}  // namespace

// LibRaw's dcraw_process gives the same picture on every run and at every thread count, an X-Trans RAW included:
// LibRaw's X-Trans interpolation (xtrans_interpolate, LibRaw 0.22) is built from a patched copy
// (3rd_party/patches/libraw_xtrans_tile_order.patch, applied by the Makefile). LibRaw's own works in tiles that overlap
// by 16 pixels, each reading its pixels from the image and writing its result back into it, and runs the rows of tiles
// at once: which of two neighbours comes first changes from run to run, and so do the pixels along the tiles' borders
// (some hundreds of a 26 MP frame between two runs, tens of thousands against one thread). The patch makes each tile
// a task that waits for the neighbours it reads from, so the picture is the one a single thread gives, on the
// program's thread count (measured: the Makefile, at the patch's rule). A Bayer RAW's interpolations write nothing
// another tile reads.

// Demosaics the mosaic prepare_white_light_mosaic prepared to linear Rec.2020 in imgdata.image (half: half-size
// decode—LibRaw's half-size readout on Bayer, raw2image_ex + shrink_xtrans + convert_to_rgb on X-Trans, or a 2x2
// downsample on a linear DNG; qual: LibRaw's user_qual, AHD (3) by default). The cropbox, if any, is set by the
// caller. False when LibRaw cannot process it.
static bool decode_white_light(LibRaw* proc, bool half, int qual) {
  const bool linear = !proc->imgdata.idata.filters;
  const bool xtrans = proc->imgdata.idata.filters == 9;
  proc->imgdata.params.half_size = (half && !xtrans) ? 1 : 0;
  proc->imgdata.params.user_qual = qual;
  if (half && xtrans) {
    // LibRaw's half-size readout does not serve an X-Trans RAW (filters == 9): read the full mosaic with raw2image_ex,
    // shrink each 2x2 quad in shrink_xtrans (as read_half_size does) and convert directly to linear Rec.2020 without
    // running xtrans_interpolate on the analysis and balance passes.
    const int ret = proc->raw2image_ex(1);
    if (ret != LIBRAW_SUCCESS || !shrink_xtrans(proc)) {
      log_error("Cannot process the white-light decode: %s\n",
                ret != LIBRAW_SUCCESS ? libraw_strerror(ret) : "out of memory");
      return false;
    }
    LibRawRgb::to_rgb(proc);
    return true;
  }
  const int ret = proc->dcraw_process();
  if (ret != LIBRAW_SUCCESS) {
    log_error("Cannot process the white-light decode: %s\n", libraw_strerror(ret));
    return false;
  }
  // LibRaw's raw2image_start leaves IO.shrink = 0 when filters == 0 (a linear DNG), so dcraw_process decodes at full
  // sensor dimensions even when half_size = 1. Downsample 2x2 here so callers receive half-resolution coordinates.
  if (half && linear) {
    const int w = proc->imgdata.sizes.iwidth, h = proc->imgdata.sizes.iheight;
    int hw = 0, hh = 0;
    const ushort(*full)[4] = proc->imgdata.image;
    ushort(*shrunk)[4] = alloc_half(proc, hw, hh);
    if (!shrunk) {
      log_error("Cannot process the white-light decode: out of memory\n");
      return false;
    }
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < hh; ++y) {
      const int y1 = std::min(2 * y + 1, h - 1);
      for (int x = 0; x < hw; ++x) {
        const int x1 = std::min(2 * x + 1, w - 1);
        const ushort* a = full[(size_t)(2 * y) * w + 2 * x];
        const ushort* b = full[(size_t)(2 * y) * w + x1];
        const ushort* c = full[(size_t)y1 * w + 2 * x];
        const ushort* d = full[(size_t)y1 * w + x1];
        for (int k = 0; k < 3; ++k)
          shrunk[(size_t)y * hw + x][k] = (ushort)((a[k] + b[k] + c[k] + d[k] + 2) >> 2);
      }
    }
    replace_image(proc, shrunk, hw, hh);
  }
  return true;
}

bool subtract_cfa_black_in_place(LibRaw* proc, float& out_white_level) {
  if (!proc || !proc->imgdata.rawdata.raw_image) return false;
  const auto& S = proc->imgdata.sizes;
  auto& C = proc->imgdata.color;
  const int w = S.width, h = S.height, top = S.top_margin, left = S.left_margin;
  const size_t pitch = S.raw_pitch / 2;
  if (w <= 0 || h <= 0 || top < 0 || left < 0 || top + h > S.raw_height || left + w > (int)pitch) {
    return false;
  }
  const int base_black = (int)C.black;
  const unsigned dr = C.cblack[4], dc = C.cblack[5];
  const bool pattern = dr > 0 && dc > 0 && (size_t)dr * dc <= LIBRAW_CBLACK_SIZE - 6;
  int pat_sum[4] = {0, 0, 0, 0}, pat_n[4] = {0, 0, 0, 0};
  if (pattern) {
    for (unsigned r = 0; r < dr; ++r) {
      for (unsigned c = 0; c < dc; ++c) {
        const int k = proc->COLOR(r, c) & 3;
        pat_sum[k] += (int)C.cblack[6 + r * dc + c];
        pat_n[k]++;
      }
    }
  }
  int max_blk = base_black;
  int cblk[4];
  for (int i = 0; i < 4; ++i) {
    cblk[i] = base_black + (int)C.cblack[i];
    const int avg_pat = pat_n[i] > 0 ? pat_sum[i] / pat_n[i] : 0;
    max_blk = std::max(max_blk, cblk[i] + avg_pat);
  }
  out_white_level = std::max(1.0f, (float)((int)C.maximum - max_blk));
  uint8_t col4[36];
  for (int r = 0; r < 6; ++r) {
    for (int c = 0; c < 6; ++c) {
      col4[r * 6 + c] = (uint8_t)(proc->COLOR(r, c) & 3);
    }
  }
  uint16_t* cfa = proc->imgdata.rawdata.raw_image + (size_t)top * pitch + left;
  // Rows are independent; periodic row black levels eliminate per-pixel modulo divisions and vectorize cleanly.
  // Uses the program's thread count with no cap (byte-identical across 1, 2, 4 and 8 threads). Measured on a
  // 4-core x86-64 host: 61 MP Bayer 0.0257 s on 1 thread (master 0.0988 s), 0.0134 s on 2 (0.0497 s), 0.0071 s
  // on 4 (0.0255 s), 0.0088 s on 8 (0.0259 s); 40 MP X-Trans 0.0188 s on 1 (0.1613 s), 0.0095 s on 2 (0.0794 s),
  // 0.0066 s on 4 (0.0420 s), 0.0073 s on 8 (0.0462 s). TODO(#633): measure on many-core and Jetson Orin Nano.
  #pragma omp parallel for schedule(static)
  for (int r = 0; r < h; ++r) {
    uint16_t* __restrict row = cfa + (size_t)r * pitch;
    const uint8_t* pat = col4 + (r % 6) * 6;
    if (!pattern || dc == 1 || dc == 2 || dc == 3 || dc == 6) {
      int b[6];
      if (!pattern) {
        for (int k = 0; k < 6; ++k) b[k] = cblk[pat[k]];
      } else {
        const unsigned pr = (unsigned)r % dr;
        for (int k = 0; k < 6; ++k) b[k] = cblk[pat[k]] + (int)C.cblack[6 + pr * dc + ((unsigned)k % dc)];
      }
      if (b[0] == b[2] && b[2] == b[4] && b[1] == b[3] && b[3] == b[5]) {
        const int b0 = b[0], b1 = b[1];
        int c = 0;
        for (; c + 1 < w; c += 2) {
          const int v0 = (int)row[c] - b0;
          const int v1 = (int)row[c + 1] - b1;
          row[c] = (v0 > 0) ? (uint16_t)v0 : 0;
          row[c + 1] = (v1 > 0) ? (uint16_t)v1 : 0;
        }
        if (c < w) {
          const int v0 = (int)row[c] - b0;
          row[c] = (v0 > 0) ? (uint16_t)v0 : 0;
        }
      } else {
        int c = 0;
        for (; c + 5 < w; c += 6) {
          for (int k = 0; k < 6; ++k) {
            const int v = (int)row[c + k] - b[k];
            row[c + k] = (v > 0) ? (uint16_t)v : 0;
          }
        }
        for (; c < w; ++c) {
          const int v = (int)row[c] - b[c % 6];
          row[c] = (v > 0) ? (uint16_t)v : 0;
        }
      }
    } else {
      const unsigned pr = (unsigned)r % dr;
      for (int c = 0; c < w; ++c) {
        const int blk = cblk[pat[c % 6]] + (int)C.cblack[6 + pr * dc + ((unsigned)c % dc)];
        const int v = (int)row[c] - blk;
        row[c] = (v > 0) ? (uint16_t)v : 0;
      }
    }
  }
  C.black = 0;
  std::memset(C.cblack, 0, sizeof(C.cblack));
  return true;
}

// LibRaw gives the inset crop in the raw frame, margins included (its own adjust_to_raw_inset_crop makes cleft and ctop
// the margins), so the margins are taken off to place it in the visible image; a crop that starts in the margins keeps
// its part in the image. LibRaw reports an inset crop the RAW does not give (e.g. a DNG without DefaultCrop) as left
// and top 0xffff with a zero size; dcraw_process would refuse that as a bad crop box. A crop at the origin that is
// narrower or shorter than the image is a crop too.
bool inset_crop(const LibRaw& r, int box[4]) {
  const auto& S = r.imgdata.sizes;
  const auto& c = S.raw_inset_crops[0];
  if (c.cwidth == 0 || c.cheight == 0 || c.cleft == 0xffff || c.ctop == 0xffff) return false;
  int left = (int)c.cleft - S.left_margin, top = (int)c.ctop - S.top_margin, width = c.cwidth, height = c.cheight;
  if (left < 0) width += left, left = 0;
  if (top < 0) height += top, top = 0;
  if (!left && !top && width >= S.width && height >= S.height) return false;
  box[0] = left;
  box[1] = top;
  box[2] = width;
  box[3] = height;
  return true;
}

// load_raw's steps, below: open and unpack, the region decoded, the analysis read, and the decode.
// Each that fails leaves the LibRaw to its caller to delete, as load_raw did.

// The RAW opened and unpacked (or the one given), with a linear DNG's fourth sample left out; NULL when it
// cannot be read or is not a CFA RAW or a linear DNG.
static LibRaw* open_raw_for_decode(const std::string& fn, LibRaw* unpacked_proc) {
  int ret;
  LibRaw* proc = unpacked_proc;
  if (!proc) {
    proc = new LibRawRgb();
    log_info("Loading RAW file %s\n", control_escaped(fn).c_str());
    if ((ret = open_and_unpack_raw_file(proc, fn)) != LIBRAW_SUCCESS) {
      log_error("Cannot open/unpack %s: %s\n", control_escaped(fn).c_str(), libraw_strerror(ret));
      delete proc;
      return NULL;
    }
  }
  // A linear (demosaiced) DNG: three samples a pixel, or four of which the first three are RGB (e.g. a film
  // scanner's RGB and infrared); the fourth is left out.
  const bool linear_dng = !proc->imgdata.idata.filters &&
                          (proc->imgdata.rawdata.color3_image || proc->imgdata.rawdata.color4_image) &&
                          (proc->imgdata.idata.colors == 3 || proc->imgdata.idata.colors == 4);
  if (linear_dng && proc->imgdata.idata.colors == 4) {
    log_info("Linear DNG with 4 samples a pixel: the first three taken as RGB, the fourth (e.g. infrared) left out\n");
    proc->imgdata.idata.colors = 3;
    proc->imgdata.rawdata.iparams.colors = 3;
  }
  if (!(proc->imgdata.idata.filters || proc->imgdata.idata.colors == 1 || linear_dng)) {
    log_info("Only Bayer-pattern RAW files supported, sorry....\n");
    delete proc;
    return NULL;
  }
  return proc;
}

RawInputSession::~RawInputSession() = default;

bool RawInputSession::open(const std::string& fn, bool debayer, RawDecode decode, const negicc::FlatField* flat,
                           LibRaw* unpacked_proc) {
  proc_.reset();
  fn_ = fn;
  debayer_ = debayer;
  decode_ = decode;
  white_light_ = debayer && decode == RawDecode::kWhiteLight;
  flat_ = flat;
  has_roi_ = false;
  std::memset(roi_box_, 0, sizeof(roi_box_));
  white_light_prepared_ = false;
  cfa_prepared_ = false;
  half_before_flat_ = false;
  half_size_active_ = false;
  maximum_overridden_ = false;
  flat_white_ = 0.0f;
  recorded_maximum_ = 0;

  LibRaw* proc = open_raw_for_decode(fn, unpacked_proc);
  if (!proc) return false;
  proc_.reset(proc);
  return true;
}

bool RawInputSession::set_roi(const int* roi, bool crop) {
  if (!proc_) return false;
  has_roi_ = false;
  // A debayered decode's inset crop (with |crop| and no ROI) is decoded as an ROI is, so that its edge pixels are
  // interpolated from their neighbours outside it.
  int inset[4];
  const bool is_inset = !roi && debayer_ && crop && inset_crop(*proc_, inset);
  if (is_inset) roi = inset;
  // The ROI is checked and clamped to the sensor before the analysis read, which runs the whole bracket search, so
  // that an ROI outside the sensor fails before the DINOv3 inferences.
  if (roi) {
    const int w = proc_->imgdata.sizes.width, h = proc_->imgdata.sizes.height;
    if (roi[0] < 0 || roi[1] < 0 || roi[0] >= w || roi[1] >= h || roi[2] <= 0 || roi[3] <= 0) {
      log_error("%s [%d, %d, %d, %d] is outside sensor boundaries (%dx%d)\n", is_inset ? "The inset crop" : "ROI",
                roi[0], roi[1], roi[2], roi[3], w, h);
      return false;
    }
    roi_box_[0] = roi[0];
    roi_box_[1] = roi[1];
    roi_box_[2] = std::min(roi[2], w - roi[0]);
    roi_box_[3] = std::min(roi[3], h - roi[1]);
    has_roi_ = true;
  }
  return true;
}

bool RawInputSession::apply_cfa_flat() {
  const auto& S = proc_->imgdata.sizes;
  const size_t pitch = S.raw_pitch / 2;
  try {
    flat_->apply_cfa(proc_->imgdata.rawdata.raw_image + (size_t)S.top_margin * pitch + S.left_margin, pitch, S.width,
                     S.height, col3_of(*proc_).data());
  } catch (const std::exception& e) {
    log_error("%s\n", control_escaped(e.what()).c_str());
    return false;
  }
  return true;
}

void RawInputSession::free_white_light_half() {
  proc_->free_image();
  proc_->raw2image_start();
  proc_->imgdata.color.black = 0;
  std::memset(proc_->imgdata.color.cblack, 0, sizeof(proc_->imgdata.color.cblack));
}

bool RawInputSession::prepare_half_size() {
  if (!proc_) return false;
  if (half_size_active_) return true;
  if (white_light_) {
    if (!white_light_prepared_) {
      double clip_fraction = 0.0;
      if (!prepare_white_light_mosaic(proc_.get(), clip_fraction, flat_)) return false;
      log_info("White-light decode (linear Rec.2020): %.4f%% of photosites clipped\n", clip_fraction * 100.0);
      white_light_prepared_ = true;
    }
    if (!decode_white_light(proc_.get(), true, 0)) return false;
    half_size_active_ = true;
    return true;
  }
  if (!cfa_prepared_) {
    if (flat_) {
      if (!proc_->imgdata.idata.filters || proc_->imgdata.idata.colors != 3 ||
          !subtract_cfa_black_in_place(proc_.get(), flat_white_)) {
        log_error("--flat requires a 3-colour CFA RAW file with valid sensor margins\n");
        return false;
      }
      proc_->imgdata.params.user_black = 0;
      for (int i = 0; i < 4; ++i) proc_->imgdata.params.user_cblack[i] = 0;
    }
    // The flat divides the mosaic in place, for the output. The half-size image the analysis reads is decoded before
    // it, when its size is the flat's half size (an even mosaic), and the analysis then reads it through the flat
    // (flat_after_half_size): the film base's clip test sees the levels as recorded, as on the CFA path, not divided
    // by gains below 1 to above the clip.
    half_before_flat_ = flat_ && flat_after_half_size(*proc_);
    if (flat_ && !half_before_flat_ && !apply_cfa_flat()) return false;
    cfa_prepared_ = true;
  }
  if (!begin_half_size_read(proc_.get())) return false;
  // The black was subtracted above, before the flat: the half-size image's clip is the white level less it, which
  // LibRaw's maximum (restored as recorded, with no black left to take off) does not say. Given to the analysis
  // (the film base's clip test) for its duration only, so the decode is as before.
  if (flat_) {
    recorded_maximum_ = proc_->imgdata.color.maximum;
    proc_->imgdata.color.maximum = (unsigned)flat_white_;
    maximum_overridden_ = true;
  }
  half_size_active_ = true;
  return true;
}

bool RawInputSession::apply_white_light_balance(const float k[3]) {
  if (!proc_ || !white_light_ || !half_size_active_) return true;
  if (k[0] == 1 && k[1] == 1 && k[2] == 1) return true;
  free_white_light_half();
  negicc::scale_white_light_mosaic(proc_.get(), k);
  if (!decode_white_light(proc_.get(), true, 0)) {
    half_size_active_ = false;
    return false;
  }
  return true;
}

bool RawInputSession::release_half_size() {
  if (!proc_ || !half_size_active_) return true;
  half_size_active_ = false;
  if (white_light_) {
    free_white_light_half();
    return true;
  }
  if (maximum_overridden_) {
    proc_->imgdata.color.maximum = recorded_maximum_;
    maximum_overridden_ = false;
  }
  end_half_size_read(proc_.get());
  if (half_before_flat_ && !apply_cfa_flat()) return false;
  if (flat_) {
    proc_->imgdata.color.black = 0;
    std::memset(proc_->imgdata.color.cblack, 0, sizeof(proc_->imgdata.color.cblack));
  }
  return true;
}

// The decode: LibRaw's output settings, and the debayer of the region (or the mosaic as it is).
// The halo decode_to_rgb decodes around an ROI so that the ROI's pixels are those of the whole picture's decode at
// LibRaw quality q: how far from a pixel the interpolation reads, counting the border LibRaw fills by averaging,
// rounded up to the CFA period (2; 6 on X-Trans). -1: the whole picture, where a pixel depends on more than its
// neighbourhood.
// From LibRaw's code (src/demosaic), each confirmed on RAWs by decoding ROIs at random places and at the four corners
// with this halo and with a 128-pixel one:
// - 0, bilinear (Bayer 2, X-Trans 6): reads the 3 x 3 photosites around it; border 1.
// - 1, VNG (Bayer 4, X-Trans 6): bilinear, then the gradients of the 5 x 5 photosites and the 3 x 3 neighbours' values;
//   border 2.
// - 2, PPG (Bayer 4): green from the photosites 2 away, then red and blue from the neighbours' green; border 3.
// - 3, AHD, and the qualities LibRaw falls back to AHD for (5 to 10, above 12) (Bayer 6): green from the photosites 2
//   away, then red and blue, Lab and the homogeneity map 1 further each, and the 3 x 3 sum of that map; border 5. Its
//   512-pixel tiles start at the decoded box's origin, but overlap by 6 and keep only their pixels 3 or more from the
//   tile's edge, which that reach covers, so where a tile starts does not change a pixel.
// - 4, DCB (Bayer 32): a chain of 3 x 3 and 5 x 5 passes reaching 26 photosites at the defaults (no iterations, the
//   enhancement on), beyond a border of 6.
// - 11, DHT, and 12, AAHD (-1): every interpolated value is clamped to the smallest and largest photosite of the image
//   decoded (channel_minimum, channel_maximum), so a pixel depends on the whole box.
// - X-Trans from 2 on, xtrans_interpolate (-1): its pixels differ deep inside the ROI with the box around it, and it
//   refuses a box under LIBRAW_AHD_TILE (512) pixels a side.
static int roi_decode_halo(const LibRaw& r, int q) {
  if (r.imgdata.idata.filters == 9) return q == 0 || q == 1 ? 6 : -1;
  switch (q) {
    case 0: return 2;
    case 1: return 4;
    case 2: return 4;
    case 4: return 32;
    case 11:
    case 12: return -1;
    default: return 6;
  }
}

static bool decode_to_rgb(LibRaw* proc, const std::string& fn, bool debayer, int qual, RawDecode decode,
                          bool white_light, const int* roi) {
  int ret;
  proc->imgdata.params.output_bps = 16;
  proc->imgdata.params.user_flip = 0;
  proc->imgdata.params.gamm[0] = 1;
  proc->imgdata.params.gamm[1] = 1;
  proc->imgdata.params.no_auto_bright = 1;
  proc->imgdata.params.no_auto_scale = 1;
  proc->imgdata.params.highlight = 1;
  proc->imgdata.params.output_tiff = 1;
  if (!debayer) {
    proc->imgdata.sizes.iwidth = proc->imgdata.sizes.width;
    proc->imgdata.sizes.iheight = proc->imgdata.sizes.height;
  } else {
    // Camera linear RGB (output_color = 0) for a crosstalk correction (a camera_raw_rgb bundle or -r -g -b);
    // otherwise Rec.2020 (output_color = 8). The white-light decode set its own (prepare_white_light_mosaic).
    const bool camera_rgb = decode == RawDecode::kCameraRgb;
    if (!white_light) proc->imgdata.params.output_color = camera_rgb ? 0 : 8;

    int effective_qual = (qual < 0) ? 3 : qual;
    log_info("Debayer quality: %d\n", effective_qual);
    proc->imgdata.params.half_size = 0;
    proc->imgdata.params.user_qual = effective_qual;
    proc->imgdata.params.use_auto_wb = 0;
    // Unit multipliers on every path: the white-light decode has applied its white balance to the mosaic.
    proc->imgdata.params.user_mul[0] = 1;
    proc->imgdata.params.user_mul[1] = 1;
    proc->imgdata.params.user_mul[2] = 1;
    proc->imgdata.params.user_mul[3] = 1;

    const bool xtrans = proc->imgdata.idata.filters == 9;
    const int a = xtrans ? 6 : 2;
    const int sensor_w =
        proc->imgdata.rawdata.sizes.width ? proc->imgdata.rawdata.sizes.width : proc->imgdata.sizes.width;
    const int sensor_h =
        proc->imgdata.rawdata.sizes.height ? proc->imgdata.rawdata.sizes.height : proc->imgdata.sizes.height;
    const int halo = roi_decode_halo(*proc, effective_qual);
    if (xtrans && halo < 0 &&
        (proc->imgdata.sizes.width < LIBRAW_AHD_TILE || proc->imgdata.sizes.height < LIBRAW_AHD_TILE)) {
      log_error("Cannot decode %s: LibRaw's X-Trans interpolation (quality %d) needs a picture of at least %d pixels a "
                "side, and this one is %dx%d (-q 0 or -q 1 decodes it)\n", control_escaped(fn).c_str(),
                effective_qual, LIBRAW_AHD_TILE, proc->imgdata.sizes.width, proc->imgdata.sizes.height);
      return false;
    }

    // An ROI (--roi auto, an explicit --roi, or the inset crop) is decoded as the same pixels of the whole picture's
    // decode: through a cropbox around it with the quality's halo (roi_decode_halo), its origin aligned down to the
    // CFA period so that LibRaw's raw2image keeps the mosaic's phase; or, where no halo does, from the whole picture.
    int sub_x = 0, sub_y = 0, sub_w = 0, sub_h = 0;
    if (roi) {
      if (halo >= 0) {
        const int box_x = std::max(0, ((roi[0] - halo) / a) * a);
        const int box_y = std::max(0, ((roi[1] - halo) / a) * a);
        const int box_x1 = std::min(sensor_w, ((roi[0] + roi[2] + halo + a - 1) / a) * a);
        const int box_y1 = std::min(sensor_h, ((roi[1] + roi[3] + halo + a - 1) / a) * a);
        proc->imgdata.params.cropbox[0] = box_x;
        proc->imgdata.params.cropbox[1] = box_y;
        proc->imgdata.params.cropbox[2] = box_x1 - box_x;
        proc->imgdata.params.cropbox[3] = box_y1 - box_y;
        sub_x = roi[0] - box_x;
        sub_y = roi[1] - box_y;
      } else {
        sub_x = roi[0];
        sub_y = roi[1];
      }
      sub_w = roi[2];
      sub_h = roi[3];
    }
    if (white_light) {
      if (!decode_white_light(proc, false, effective_qual)) {
        return false;
      }
    } else if ((ret = proc->dcraw_process()) != LIBRAW_SUCCESS) {
      log_error("Cannot decode %s: %s\n", control_escaped(fn).c_str(), libraw_strerror(ret));
      return false;
    }
    if (roi &&
        (sub_x != 0 || sub_y != 0 || sub_w != proc->imgdata.sizes.iwidth || sub_h != proc->imgdata.sizes.iheight)) {
      if (!extract_roi_and_transform(proc, sub_x, sub_y, sub_w, sub_h, 0, false, false)) {
        proc->free_image();
        return false;
      }
    }
  }
  return true;
}

std::unique_ptr<LibRaw> RawInputSession::decode_full(int qual) {
  if (!proc_) return nullptr;
  if (half_size_active_ && !release_half_size()) return nullptr;
  if (white_light_ && !white_light_prepared_) {
    double clip_fraction = 0.0;
    if (!prepare_white_light_mosaic(proc_.get(), clip_fraction, flat_)) return nullptr;
    log_info("White-light decode (linear Rec.2020): %.4f%% of photosites clipped\n", clip_fraction * 100.0);
    white_light_prepared_ = true;
  } else if (!white_light_ && !cfa_prepared_ && flat_) {
    if (!proc_->imgdata.idata.filters || proc_->imgdata.idata.colors != 3 ||
        !subtract_cfa_black_in_place(proc_.get(), flat_white_)) {
      log_error("--flat requires a 3-colour CFA RAW file with valid sensor margins\n");
      return nullptr;
    }
    proc_->imgdata.params.user_black = 0;
    for (int i = 0; i < 4; ++i) proc_->imgdata.params.user_cblack[i] = 0;
    if (!apply_cfa_flat()) return nullptr;
    proc_->imgdata.color.black = 0;
    std::memset(proc_->imgdata.color.cblack, 0, sizeof(proc_->imgdata.color.cblack));
    cfa_prepared_ = true;
  }
  if (!decode_to_rgb(proc_.get(), fn_, debayer_, qual, decode_, white_light_, has_roi_ ? roi_box_ : nullptr)) {
    return nullptr;
  }
  log_info("Processed image size: %dx%d\n", proc_->imgdata.sizes.iwidth, proc_->imgdata.sizes.iheight);
  return std::move(proc_);
}

LibRaw* load_raw(const std::string& fn, bool debayer, int qual, bool crop,
                 RawDecode decode, const int* roi,
                 const HalfSizeAnalysis& analyse, const ChannelBalance& balance,
                 const RawRegionFinder& find_region,
                 const negicc::FlatField* flat,
                 LibRaw* unpacked_proc) {
  RawInputSession session;
  if (!session.open(fn, debayer, decode, flat, unpacked_proc)) return NULL;
  int found_roi[4] = {0, 0, 0, 0};
  if (find_region) {
    if (!find_region(session.raw(), found_roi)) return NULL;
    // A finder that only looked at the mosaic (the film base's frame detection with a given --roi) leaves the region
    // empty: the given roi, or the whole image, stays.
    if (found_roi[2] > 0 && found_roi[3] > 0) roi = found_roi;
  }
  if (!session.set_roi(roi, crop)) return NULL;
  if (analyse) {
    if (!session.prepare_half_size()) return NULL;
    if (session.is_white_light() && balance) {
      float k[3] = {1, 1, 1};
      balance(session.half_size(), k);
      if (!session.apply_white_light_balance(k)) return NULL;
    }
    if (!analyse(session.half_size())) return NULL;
  }
  return session.decode_full(qual).release();
}

LibRaw* load_scene_raw(const std::string& fn, int qual, std::vector<float>* jpeg_luminance, std::string* jpeg_why) {
  std::unique_ptr<LibRaw> proc(new LibRaw());
  int ret = open_and_unpack_raw_file(proc.get(), fn);
  if (ret != LIBRAW_SUCCESS) {
    log_error("Cannot open or unpack %s: %s\n", control_escaped(fn).c_str(), libraw_strerror(ret));
    return nullptr;
  }
  if (jpeg_luminance) {
    jpeg_luminance->clear();
    std::string why;
    if (proc->unpack_thumb() != LIBRAW_SUCCESS || !proc->imgdata.thumbnail.thumb) {
      why = "the file holds no preview LibRaw reads";
    } else if (proc->imgdata.thumbnail.tformat != LIBRAW_THUMBNAIL_JPEG) {
      why = "the file's preview is not a JPEG";
    } else {
      std::string err;
      if (!jpeg_inner_luminance((const unsigned char*)proc->imgdata.thumbnail.thumb,
                                (size_t)proc->imgdata.thumbnail.tlength, *jpeg_luminance, err))
        why = "the file's JPEG cannot be decoded: " + err;
    }
    if (jpeg_why) *jpeg_why = why;
  }
  libraw_output_params_t& p = proc->imgdata.params;
  p.use_camera_wb = 1;
  p.use_auto_wb = 0;
  p.no_auto_bright = 1;
  p.highlight = 0;
  p.gamm[0] = p.gamm[1] = 1.0;
  p.output_bps = 16;
  p.output_color = 4;   // ROMM RGB (ISO 22028-2)
  p.user_qual = qual >= 0 ? qual : 3;
  p.user_flip = -1;     // as the camera recorded it
  if ((ret = proc->dcraw_process()) != LIBRAW_SUCCESS) {
    log_error("Cannot decode %s: %s\n", control_escaped(fn).c_str(), libraw_strerror(ret));
    return nullptr;
  }
  // LibRaw leaves the image as the sensor read it and records the turn (sizes.flip: 3 a half turn, 5 a quarter turn
  // counter-clockwise, 6 a quarter turn clockwise) for its own writers; the picture is turned here.
  const int flip = proc->imgdata.sizes.flip;
  const int rot_cw = flip == 6 ? 90 : flip == 5 ? 270 : flip == 3 ? 180 : 0;
  if (rot_cw != 0 && !extract_roi_and_transform(proc.get(), 0, 0, proc->imgdata.sizes.iwidth,
                                                proc->imgdata.sizes.iheight, rot_cw, false, false)) {
    log_error("Cannot turn the picture of %s\n", control_escaped(fn).c_str());
    return nullptr;
  }
  log_info("Processed image size: %dx%d\n", proc->imgdata.sizes.iwidth, proc->imgdata.sizes.iheight);
  return proc.release();
}

// ====================================================================================================================
// Film base: code
// The film base read from a capture of unexposed film (read_film_base_capture).
// ====================================================================================================================

bool read_film_base_capture(const std::string& path, const int* roi, const negicc::FlatFieldPtr& flat,
                            const double* crosstalk, const double* expected_base, double scan_shutter_s,
                            double scan_iso, FilmBaseCapture& out, std::string& err) {
  out = FilmBaseCapture{};
  if (!is_regular_file(path)) {
    err = "no such file: " + control_escaped(path);
    return false;
  }
  std::unique_ptr<LibRaw> raw(new LibRaw());
  const int ret = open_and_unpack_raw_file(raw.get(), path);
  if (ret != LIBRAW_SUCCESS) {
    err = "cannot open or unpack " + control_escaped(path) + ": " + libraw_strerror(ret);
    return false;
  }
  if (!is_sony_cfa_geometry(raw.get()) || !raw->imgdata.rawdata.raw_image) {
    err = control_escaped(path) + " is not a Sony CFA RAW (the film base capture is read as the scan's mosaic is)";
    return false;
  }
  float white_level = 65535.0f;
  if (!subtract_cfa_black_in_place(raw.get(), white_level)) {
    err = "invalid CFA mosaic geometry in " + control_escaped(path);
    return false;
  }
  const int src_w = raw->imgdata.sizes.width, src_h = raw->imgdata.sizes.height;
  const size_t pitch = raw->imgdata.sizes.raw_pitch / 2;
  const unsigned filters = raw->imgdata.idata.filters;
  const uint16_t* origin = raw->imgdata.rawdata.raw_image + (size_t)raw->imgdata.sizes.top_margin * pitch +
                           raw->imgdata.sizes.left_margin;
  const int half_w = src_w / 2, half_h = src_h / 2;
  std::shared_ptr<const negicc::FlatTables> flat_tables;
  negicc::FlatSampleArgs flat_args{};
  if (flat) {
    try {
      flat_tables = flat->tables(half_w, half_h, true);
      flat_args = flat_tables->host();
    } catch (const std::exception& e) {
      err = std::string("the flat field does not fit ") + control_escaped(path) + ": " + e.what();
      return false;
    }
  }
  const negicc::RgbView view =
      negicc::RgbView::from_cfa_half(origin, pitch, src_w, src_h, filters, nullptr, flat_args, flat_tables);
  // The same mosaic without the flat field, for the clipping (film_base_from_capture counts it there).
  const negicc::RgbView raw_view = negicc::RgbView::from_cfa_half(origin, pitch, src_w, src_h, filters, nullptr);
  if (!negicc::film_base_from_capture(view, raw_view, src_w, src_h, white_level, roi, crosstalk, expected_base, path,
                                      out, err)) {
    return false;
  }
  // The same region on the view without the flat field (the frame detector reads no flat field): the given region's
  // half-size pixels as film_base_from_capture takes them, or the kept tiles.
  {
    std::vector<std::array<int, 4>> tiles;
    if (out.roi_source == "given") {
      const int hx = roi[0] / 2, hy = roi[1] / 2;
      const int hw = std::max(1, std::min(half_w - hx, (roi[0] + roi[2] + 1) / 2 - hx));
      const int hh = std::max(1, std::min(half_h - hy, (roi[1] + roi[3] + 1) / 2 - hy));
      tiles.push_back({hx, hy, hw, hh});
    } else if (out.roi_source == "tiles") {
      tiles = out.kept_tiles;
    }
    std::string e2;
    if (!tiles.empty() && !negicc::film_base_over_tiles(raw_view, raw_view, white_level, tiles, path,
                                                         out.unflat_decode_rgb, e2)) {
      for (double& v : out.unflat_decode_rgb) v = 0.0;
    }
  }

  // The capture's exposure: EXIF, else LibRaw's.
  // As the scan's (Scan::scan_exposure): a capture that records none is taken at 1/8 s and ISO 100, with a warning.
  double shutter = 0.0, iso = 0.0;
  const bool has_exif = read_exif_exposure_d(path, shutter, iso);
  if (!has_exif || !(shutter > 0.0))
    shutter = raw->imgdata.other.shutter > 0 ? (double)raw->imgdata.other.shutter : 0.0;
  if (!has_exif || !(iso > 0.0)) {
    iso = raw->imgdata.other.iso_speed > 0 ? std::round((double)raw->imgdata.other.iso_speed) : 0.0;
  }
  if (!(shutter > 0.0) || !(iso > 0.0)) {
    if (!(shutter > 0.0)) shutter = kDefaultScanShutterS;
    if (!(iso > 0.0)) iso = kDefaultScanIso;
    log_warn("the film base capture %s records no exposure; taking %.4g s at ISO %.0f to scale it to the scan's\n",
             control_escaped(path).c_str(), shutter, iso);
  }
  out.shutter_s = shutter;
  out.iso = iso;
  out.exposure_scale = (scan_shutter_s * scan_iso) / (shutter * iso);
  for (int r = 0; r < 3; ++r) {
    double v = 0.0;
    for (int c = 0; c < 3; ++c) v += (crosstalk ? crosstalk[r * 3 + c] : (r == c ? 1.0 : 0.0)) * out.decode_rgb[c];
    out.rgb[r] = v * out.exposure_scale;
  }
  if (!(out.rgb[0] > 0.0) || !(out.rgb[1] > 0.0) || !(out.rgb[2] > 0.0)) {
    err = "the film base of " + control_escaped(path) + " is not positive after the crosstalk correction";
    return false;
  }
  if (!std::isfinite(out.rgb[0]) || !std::isfinite(out.rgb[1]) || !std::isfinite(out.rgb[2])) {
    err = "the film base of " + control_escaped(path) +
          " is not finite after the crosstalk correction and the exposure scale";
    return false;
  }
  return true;
}

// The film base of a white-light scan from a capture of unexposed film (read_white_light_film_base_capture): read
// twice, as the white-light decode reads the scan's own base (load_raw, ChannelBalance).
bool read_white_light_film_base_capture(const std::string& path, const int* roi, const negicc::FlatFieldPtr& flat,
                                        const double* expected_base, const int profile_base[3], double scan_shutter_s,
                                        double scan_iso, FilmBaseCapture& out, double balanced_decode_rgb[3],
                                        double balanced_rgb[3], std::string& err) {
  out = FilmBaseCapture{};
  if (!is_regular_file(path)) {
    err = "no such file: " + control_escaped(path);
    return false;
  }
  std::unique_ptr<LibRaw> raw(new LibRawRgb());
  const int ret = open_and_unpack_raw_file(raw.get(), path);
  if (ret != LIBRAW_SUCCESS) {
    err = "cannot open or unpack " + control_escaped(path) + ": " + libraw_strerror(ret);
    return false;
  }
  // The capture's exposure: EXIF, else LibRaw's. One that records none is refused: the base could not be scaled to
  // the scan's exposure.
  double shutter = 0.0, iso = 0.0;
  const bool has_exif = read_exif_exposure_d(path, shutter, iso);
  if (!has_exif || !(shutter > 0.0))
    shutter = raw->imgdata.other.shutter > 0 ? (double)raw->imgdata.other.shutter : 0.0;
  if (!has_exif || !(iso > 0.0)) {
    iso = raw->imgdata.other.iso_speed > 0 ? std::round((double)raw->imgdata.other.iso_speed) : 0.0;
  }
  if (!(shutter > 0.0) || !(iso > 0.0)) {
    err = control_escaped(path) +
          " records no shutter speed or ISO, which the capture needs to be scaled to the scan's exposure";
    return false;
  }
  const int src_w = raw->imgdata.sizes.width, src_h = raw->imgdata.sizes.height;
  // The clipping is counted on the mosaic as recorded (LibRaw's half-size readout, black subtracted, before the white
  // balance and the flat field), at its white level, as on a TriLED capture.
  std::vector<uint16_t> recorded;
  int rec_w = 0, rec_h = 0;
  float white = 0.0f;
  if (!begin_half_size_read(raw.get())) {
    err = control_escaped(path) + " is not a 3-colour Bayer or X-Trans RAW whose half-size image can be read";
    return false;
  }
  rec_w = raw->imgdata.sizes.iwidth;
  rec_h = raw->imgdata.sizes.iheight;
  white = (float)raw->imgdata.color.maximum;
  recorded.assign(&raw->imgdata.image[0][0], &raw->imgdata.image[0][0] + (size_t)rec_w * rec_h * 4);
  end_half_size_read(raw.get());
  const negicc::RgbView recorded_view = negicc::RgbView::from_interleaved_rgb(recorded.data(), rec_w, rec_h, 4,
                                                                              (ptrdiff_t)rec_w * 4);
  // 1. The white-light decode's first half size (black subtracted, white-balanced, flat field), on which the base that
  //    sets the camera channels' gains is read.
  double clip_fraction = 0.0;
  if (!prepare_white_light_mosaic(raw.get(), clip_fraction, flat.get()) || !decode_white_light(raw.get(), true, 0)) {
    err = "cannot decode " + control_escaped(path) + " as the white-light scan is decoded";
    return false;
  }
  auto decoded_view = [&]() {
    return negicc::RgbView::from_interleaved_rgb(&raw->imgdata.image[0][0], raw->imgdata.sizes.iwidth,
                                                 raw->imgdata.sizes.iheight, 4, (ptrdiff_t)raw->imgdata.sizes.iwidth * 4);
  };
  if (raw->imgdata.sizes.iwidth != rec_w || raw->imgdata.sizes.iheight != rec_h) {
    err = "the white-light decode of " + control_escaped(path) + " is not the size of its half-size readout";
    return false;
  }
  if (!negicc::film_base_from_capture(decoded_view(), recorded_view, src_w, src_h, white, roi, nullptr, expected_base,
                                      path, out, err, true)) {
    return false;
  }
  // 2. The mosaic balanced by the gains that base gives, decoded again: the base over the same region (the given one,
  //    or the kept tiles themselves), or the thinnest film again with the same masks, is the one the conversion takes.
  float k[3] = {1, 1, 1};
  negicc::film_base_balance_gains(*raw, out.decode_rgb, profile_base, k);
  if (k[0] != 1 || k[1] != 1 || k[2] != 1) {
    raw->free_image();
    raw->raw2image_start();
    raw->imgdata.color.black = 0;
    std::memset(raw->imgdata.color.cblack, 0, sizeof(raw->imgdata.color.cblack));
    negicc::scale_white_light_mosaic(raw.get(), k);
    if (!decode_white_light(raw.get(), true, 0)) {
      err = "cannot decode " + control_escaped(path) + " as the white-light scan is decoded";
      return false;
    }
  }
  if (out.roi_source == "statistics") {
    float thin[3] = {0.0f, 0.0f, 0.0f};
    negicc::thinnest_white_light_capture_film_base(decoded_view(), recorded_view, white, thin);
    for (int c = 0; c < 3; ++c) balanced_decode_rgb[c] = thin[c];
  } else if (out.roi_source == "tiles") {
    if (!negicc::film_base_over_tiles(decoded_view(), recorded_view, white, out.kept_tiles, path, balanced_decode_rgb,
                                      err)) {
      return false;
    }
  } else {
    FilmBaseCapture again;
    if (!negicc::film_base_from_capture(decoded_view(), recorded_view, src_w, src_h, white, out.roi, nullptr, nullptr,
                                        path, again, err, true)) {
      return false;
    }
    for (int c = 0; c < 3; ++c) balanced_decode_rgb[c] = again.decode_rgb[c];
  }
  out.shutter_s = shutter;
  out.iso = iso;
  out.exposure_scale = (scan_shutter_s * scan_iso) / (shutter * iso);
  for (int c = 0; c < 3; ++c) {
    out.rgb[c] = out.decode_rgb[c] * out.exposure_scale;
    balanced_rgb[c] = balanced_decode_rgb[c] * out.exposure_scale;
  }
  for (int c = 0; c < 3; ++c) {
    if (!(out.rgb[c] > 0.0) || !(balanced_rgb[c] > 0.0) || !std::isfinite(out.rgb[c]) ||
        !std::isfinite(balanced_rgb[c])) {
      err = "the film base of " + control_escaped(path) + " is not positive and finite after the exposure scale";
      return false;
    }
  }
  return true;
}

// ====================================================================================================================
// The flat field --flat gives (read_flat_field).
// ====================================================================================================================

FlatFieldPtr read_flat_field(const std::string& path, std::optional<FlatMeasurement>& measured, std::string& err) {
  measured.reset();
  if (!is_regular_file(path)) {
    err = "flat field " + control_escaped(path) + " is not a file";
    return nullptr;
  }
  // A ZIP archive (its first local file header's signature, "PK\3\4") is a flat field .npz.
  char magic[4] = {0, 0, 0, 0};
  {
    std::ifstream f(path, std::ios::binary);
    f.read(magic, 4);
  }
  if (std::memcmp(magic, "PK\3\4", 4) == 0) {
    try {
      return load_flat_field_file(path);
    } catch (const std::exception& e) {
      err = e.what();
      return nullptr;
    }
  }
  std::unique_ptr<LibRaw> raw(new LibRaw());
  const int ret = open_and_unpack_raw_file(raw.get(), path);
  if (ret != LIBRAW_SUCCESS) {
    err = "flat field " + control_escaped(path) + " is neither a flat field .npz nor a RAW image of the empty gate (" +
          libraw_strerror(ret) + ")";
    return nullptr;
  }
  const auto& S = raw->imgdata.sizes;
  const unsigned filters = raw->imgdata.idata.filters;
  if (!raw->imgdata.rawdata.raw_image || (filters <= 1000 && filters != 9) ||
      raw->imgdata.idata.colors != 3) {
    err = "flat field image " + control_escaped(path) + " is not a RAW with a 3-colour Bayer or X-Trans mosaic";
    return nullptr;
  }
  float white_level = 65535.0f;
  if (!subtract_cfa_black_in_place(raw.get(), white_level)) {
    err = "invalid CFA mosaic geometry in flat field image " + control_escaped(path);
    return nullptr;
  }
  const size_t pitch = S.raw_pitch / 2;
  const uint16_t* origin = raw->imgdata.rawdata.raw_image + (size_t)S.top_margin * pitch + S.left_margin;
  const std::string name = std::filesystem::path(path).filename().string();
  FlatMeasurement found;
  try {
    FlatFieldPtr flat = measure_flat_field(origin, pitch, S.width, S.height, col3_of(*raw).data(),
                                                           kSensorClip * white_level, name, &found);
    measured = found;
    return flat;
  } catch (const std::exception& e) {
    std::string why = e.what();
    if (why.rfind("flat field: ", 0) == 0) why.erase(0, 12);
    err = "flat field image " + control_escaped(path) + ": " + why;
    return nullptr;
  }
}

}  // namespace negicc
