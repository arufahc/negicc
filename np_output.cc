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

// neg_process's output: the picture's 16-bit TIFF with its ICC profile, the JSON sidecar beside the output, and the
// density file (a 16-bit TIFF or a 10-bit DPX) with its print CLFs. Their declarations are the output part of negicc.h.

#include <netinet/in.h>
#include <stdio.h>
#include <stdlib.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <zlib.h>

#include <cerrno>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "elle_icc_profiles/sRGB_elle_V2_g10.h"
#include "elle_icc_profiles/sRGB_elle_V2_srgbtrc.h"
#include "elle_icc_profiles/LargeRGB_elle_V2_g18.h"
#include "libraw/libraw.h"
#include "negicc.h"
#include "nlohmann/json.hpp"
#include "tiff_head.h"

// ====================================================================================================================
// Output: code
// The picture's 16-bit TIFF with its ICC profile, the density file (TIFF or DPX) with its print CLFs, and the JSON
// sidecar beside the output, written and then read back.
// ====================================================================================================================

// ---- The picture's TIFF ---------------------------------------------------------------------------------------------

bool prophoto_output(negicc::WideOutput* w) {
  // Each profile's colorants as the columns of its RGB -> PCS matrix, and the ProPhoto profile's curve.
  double s[9], p[9], gamma = 0.0;
  const struct {
    const unsigned char* icc;
    unsigned len;
    double* m;
  } prof[2] = {{sRGB_elle_V2_srgbtrc_icc, sRGB_elle_V2_srgbtrc_icc_len, s},
               {LargeRGB_elle_V2_g18_icc, LargeRGB_elle_V2_g18_icc_len, p}};
  const cmsTagSignature colorant[3] = {cmsSigRedColorantTag, cmsSigGreenColorantTag, cmsSigBlueColorantTag};
  for (int k = 0; k < 2; ++k) {
    cmsHPROFILE h = cmsOpenProfileFromMem(prof[k].icc, prof[k].len);
    if (!h) return false;
    bool ok = true;
    for (int c = 0; c < 3 && ok; ++c) {
      const cmsCIEXYZ* xyz = static_cast<const cmsCIEXYZ*>(cmsReadTag(h, colorant[c]));
      ok = xyz != nullptr;
      if (ok) prof[k].m[c] = xyz->X, prof[k].m[3 + c] = xyz->Y, prof[k].m[6 + c] = xyz->Z;
    }
    if (ok && k == 1) {
      // One gamma for all three channels: a parametric curve of type 1 (Y = X^gamma), as a curv tag with one entry
      // reads.
      const cmsTagSignature trc[3] = {cmsSigRedTRCTag, cmsSigGreenTRCTag, cmsSigBlueTRCTag};
      for (int c = 0; c < 3 && ok; ++c) {
        const cmsToneCurve* t = static_cast<const cmsToneCurve*>(cmsReadTag(h, trc[c]));
        ok = t && cmsGetToneCurveParametricType(t) == 1;
        if (ok) {
          const double g = cmsGetToneCurveParams(t)[0];
          ok = c == 0 ? (gamma = g) > 0.0 : g == gamma;
        }
      }
    }
    cmsCloseProfile(h);
    if (!ok) return false;
  }
  // m = p^-1 s, with p^-1 by cofactors.
  const double det = p[0] * (p[4] * p[8] - p[5] * p[7]) - p[1] * (p[3] * p[8] - p[5] * p[6]) +
                     p[2] * (p[3] * p[7] - p[4] * p[6]);
  if (!(det != 0.0)) return false;
  const double inv[9] = {(p[4] * p[8] - p[5] * p[7]) / det, (p[2] * p[7] - p[1] * p[8]) / det,
                         (p[1] * p[5] - p[2] * p[4]) / det, (p[5] * p[6] - p[3] * p[8]) / det,
                         (p[0] * p[8] - p[2] * p[6]) / det, (p[2] * p[3] - p[0] * p[5]) / det,
                         (p[3] * p[7] - p[4] * p[6]) / det, (p[1] * p[6] - p[0] * p[7]) / det,
                         (p[0] * p[4] - p[1] * p[3]) / det};
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c)
      w->m[3 * r + c] = (float)(inv[3 * r] * s[c] + inv[3 * r + 1] * s[3 + c] + inv[3 * r + 2] * s[6 + c]);
  w->inv_gamma = (float)(1.0 / gamma);
  return true;
}

// ---- The run's outputs, staged and renamed together (OutputSet, negicc.h) ------------------------------------------

namespace {

// path with its symbolic links followed, the last element included, so that a link at the output is written through.
// A link that cannot be read, or one of more than 40 links, is left as it is.
std::string follow_links(const std::string& path) {
  namespace fs = std::filesystem;
  fs::path p(path);
  std::error_code ec;
  for (int i = 0; i < 40 && fs::is_symlink(fs::symlink_status(p, ec)); ++i) {
    const fs::path target = fs::read_symlink(p, ec);
    if (ec) break;
    p = (target.is_absolute() ? target : p.parent_path() / target).lexically_normal();
  }
  return p.string();
}

}  // namespace

std::string OutputSet::stage(const std::string& final_path) {
  namespace fs = std::filesystem;
  // What the path names, its links followed by the system, decides: the text of a link can name something that is no
  // file (/dev/stdout on a pipe reads "pipe:[N]").
  std::error_code ec;
  const fs::file_status st = fs::status(final_path, ec);
  if (fs::is_directory(st)) {
    log_error("Cannot write %s: it is a folder; nothing was written\n", control_escaped(final_path).c_str());
    return "";
  }
  if (fs::exists(st) && !fs::is_regular_file(st)) {
    // A device, a pipe or a socket: written directly at the path given, so that /dev/stdout or /proc/self/fd/N opens
    // the descriptor again.
    staged_.push_back({final_path, ""});
    return final_path;
  }
  const std::string real = follow_links(final_path);
  const std::string tmp = real + "." + std::to_string((long long)getpid()) + ".tmp";
  // A file of this name is left from an earlier process that had this pid (no other process has it now).
  const int flags = O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC;
  int fd = open(tmp.c_str(), flags, 0666);
  if (fd < 0 && errno == EEXIST && unlink(tmp.c_str()) == 0) fd = open(tmp.c_str(), flags, 0666);
  if (fd < 0) {
    const int err = errno;
    const fs::path folder = fs::path(real).has_parent_path() ? fs::path(real).parent_path() : fs::path(".");
    if (err == EACCES || err == EROFS || err == EPERM) {
      log_error("Cannot write in %s: the folder is not writable (%s); nothing was written\n",
                control_escaped(folder.string()).c_str(), strerror(err));
    } else {
      log_error("Cannot create %s (%s); nothing was written\n", control_escaped(tmp).c_str(), strerror(err));
    }
    return "";
  }
  close(fd);
  staged_.push_back({real, tmp});
  return tmp;
}

bool OutputSet::commit() {
  namespace fs = std::filesystem;
  // Every final path absent or a regular file before the first rename, so a folder or another file in the way replaces
  // nothing.
  for (const Staged& f : staged_) {
    if (f.tmp.empty()) continue;
    std::error_code ec;
    const fs::file_status st = fs::symlink_status(f.real, ec);
    if (fs::exists(st) && !fs::is_regular_file(st)) {
      log_error("Cannot write %s: something other than a file is there; nothing was replaced\n",
                control_escaped(f.real).c_str());
      discard();
      return false;
    }
  }
  for (size_t i = 0; i < staged_.size(); ++i) {
    Staged& f = staged_[i];
    if (f.tmp.empty()) continue;
    // A replaced file keeps its permission bits; a new one has the umask's, as fopen gives.
    struct stat old_st;
    if (stat(f.real.c_str(), &old_st) == 0 && S_ISREG(old_st.st_mode)) chmod(f.tmp.c_str(), old_st.st_mode & 07777);
    if (rename(f.tmp.c_str(), f.real.c_str()) != 0) {
      log_error("Cannot rename %s to %s (%s)\n", control_escaped(f.tmp).c_str(), control_escaped(f.real).c_str(),
                strerror(errno));
      discard();
      return false;
    }
    f.tmp.clear();
    f.real.clear();
  }
  staged_.clear();
  return true;
}

void OutputSet::discard() {
  for (const Staged& f : staged_)
    if (!f.tmp.empty()) unlink(f.tmp.c_str());
  staged_.clear();
}

bool OutputSet::any_direct() const {
  for (const Staged& f : staged_)
    if (f.tmp.empty() && !f.real.empty()) return true;
  return false;
}

// Why two TIFF writers: this one writes LibRaw's TIFF header (tiff_head.h), with the camera's EXIF and GPS fields and
// the ICC profile, in the host's byte order; write_density_tiff (below) builds its own directory, since the density
// file's metadata JSON does not fit the header's 512-byte description field.
int write_tiff(LibRaw* proc, const std::string& attach_profile, const std::string& output,
               const std::vector<uint8_t>& embedded_icc, const uint16_t* rgb3, bool* opened) {
  unsigned* output_profile = NULL;
  unsigned profile_size = 0;
  bool dynamically_allocated = false;

  if (!attach_profile.empty()) {
    // If the profile to attach is not the psuedo "srgb" profile, the profile will be attached to the TIFF.
    // This is a hack to force LibRaw write the ICC profile in the TIFF without conversion.
    log_info("Attaching profile: %s\n", control_escaped(attach_profile).c_str());
    if (attach_profile == "srgb") {
      output_profile = reinterpret_cast<unsigned int*>(sRGB_elle_V2_srgbtrc_icc);
      profile_size = sRGB_elle_V2_srgbtrc_icc_len;
    } else if (attach_profile == "srgb-g10" || attach_profile == "srgb-linear") {
      output_profile = reinterpret_cast<unsigned int*>(sRGB_elle_V2_g10_icc);
      profile_size = sRGB_elle_V2_g10_icc_len;
    } else if (attach_profile == "prophoto") {
      output_profile = reinterpret_cast<unsigned int*>(LargeRGB_elle_V2_g18_icc);
      profile_size = LargeRGB_elle_V2_g18_icc_len;
    } else {
      if (read_profile(attach_profile, &output_profile, &profile_size)) {
        return -1;
      }
      dynamically_allocated = true;
    }
  } else if (!embedded_icc.empty()) {
    log_info("Attaching profile: [bundle embedded ICC] (%u bytes)\n", (unsigned)embedded_icc.size());
    output_profile = reinterpret_cast<unsigned int*>(const_cast<uint8_t*>(embedded_icc.data()));
    profile_size = (unsigned)embedded_icc.size();
  }

  const unsigned height = proc->imgdata.sizes.iheight;
  const unsigned width = proc->imgdata.sizes.iwidth;
  // A classic TIFF addresses its data with 32-bit offsets: the header, the profile and the strip of three 16-bit
  // samples a pixel must end within them (as write_density_tiff checks, below).
  if (sizeof(tiff_hdr) + (uint64_t)profile_size + (uint64_t)width * height * 6 > 0xffffff00ull) {
    log_error("The image is too large for a TIFF file (%ux%u)\n", width, height);
    if (dynamically_allocated && output_profile) free(output_profile);
    return -1;
  }
  struct tiff_hdr header;
  tiff_head(proc, &header, profile_size);
  auto* fp = fopen(output.c_str(), "wb+");
  if (!fp) {
    log_error("Cannot open %s for writing\n", control_escaped(output).c_str());
    if (dynamically_allocated && output_profile) free(output_profile);
    return -1;
  }
  if (opened) *opened = true;
  bool ok = fwrite(&header, sizeof(header), 1, fp) == 1;
  if (ok && profile_size) {
    ok = fwrite(output_profile, profile_size, 1, fp) == 1;
  }
  if (dynamically_allocated && output_profile) {
    free(output_profile);
  }

  if (ok && rgb3) {
    ok = fwrite(rgb3, 3 * sizeof(uint16_t), (size_t)width * height, fp) == (size_t)width * height;
  } else if (ok) {
    std::vector<ushort> row_buf(width * 3);
    for (unsigned row = 0; ok && row < height; ++row) {
      for (unsigned col = 0; col < width; ++col) {
        row_buf[col * 3]     = proc->imgdata.image[row * width + col][0];
        row_buf[col * 3 + 1] = proc->imgdata.image[row * width + col][1];
        row_buf[col * 3 + 2] = proc->imgdata.image[row * width + col][2];
      }
      ok = fwrite(row_buf.data(), 3 * sizeof(ushort), width, fp) == width;
    }
  }
  ok = (fclose(fp) == 0) && ok;
  if (!ok) {
    // A full disk or another write error: the truncated file is removed (not a device or pipe given as the output).
    log_error("Failed to write %s\n", control_escaped(output).c_str());
    std::error_code ec;
    if (std::filesystem::is_regular_file(output, ec)) unlink(output.c_str());
    return -1;
  }
  return 0;
}

// ---- The density file (TIFF or DPX) and the print's CLFs ------------------------------------------------------------

namespace {

// The capture's time as the TIFF and DPX date fields write it, "YYYY:MM:DD HH:MM:SS"; empty when the input records
// none, so that the file is the same on every run (its replay included) and claims no time it does not know, and when
// the time cannot be converted or its year takes more than the field's four digits.
std::string date_time(long long timestamp, char sep) {
  if (timestamp <= 0) return "";
  time_t t = (time_t)timestamp;
  struct tm tm_buf;
  if (!localtime_r(&t, &tm_buf)) return "";
  char buf[80];
  const int n = snprintf(buf, sizeof buf, "%04d:%02d:%02d%c%02d:%02d:%02d", tm_buf.tm_year + 1900, tm_buf.tm_mon + 1,
                         tm_buf.tm_mday, sep, tm_buf.tm_hour, tm_buf.tm_min, tm_buf.tm_sec);
  if (n != (int)sizeof "YYYY:MM:DD HH:MM:SS" - 1) return "";
  return buf;
}

// Ends a write: on a failed one (a full disk, say) the file is removed, unless the output is a device or a pipe, so
// that nothing is left half written.
int finish_write(const std::string& path, bool ok) {
  if (ok) return 0;
  log_error("Failed to write %s\n", control_escaped(path).c_str());
  std::error_code ec;
  if (std::filesystem::is_regular_file(path, ec)) remove(path.c_str());
  return -1;
}

// ---- TIFF (little-endian, one strip) --------------------------------------------------------------------------------
struct TiffEntry {
  uint16_t tag, type;
  uint32_t count, value;
};

void put16(std::vector<uint8_t>& b, uint16_t v) {
  b.push_back((uint8_t)(v & 0xff));
  b.push_back((uint8_t)(v >> 8));
}
void put32(std::vector<uint8_t>& b, uint32_t v) {
  for (int k = 0; k < 4; ++k) b.push_back((uint8_t)((v >> (8 * k)) & 0xff));
}

// ---- DPX (big-endian) -----------------------------------------------------------------------------------------------
void be16(uint8_t* p, uint16_t v) {
  p[0] = (uint8_t)(v >> 8);
  p[1] = (uint8_t)(v & 0xff);
}
void be32(uint8_t* p, uint32_t v) {
  p[0] = (uint8_t)(v >> 24);
  p[1] = (uint8_t)((v >> 16) & 0xff);
  p[2] = (uint8_t)((v >> 8) & 0xff);
  p[3] = (uint8_t)(v & 0xff);
}
void be_float(uint8_t* p, float f) {
  uint32_t v;
  memcpy(&v, &f, 4);
  be32(p, v);
}
void put_str(uint8_t* p, size_t field, const std::string& s) {
  memcpy(p, s.data(), std::min(field - 1, s.size()));
}

}  // namespace

// Not write_tiff's header (LibRaw's, tiff_head.h): the metadata JSON in ImageDescription is longer than the 512 bytes
// that header holds for it, and this file has no ICC profile, EXIF or GPS fields. Its directory is built here,
// little-endian on every host.
int write_density_tiff(const std::string& path, const uint16_t* pixels, int width, int height, int channels,
                       const std::string& description, const DensityFileInfo& info, bool* opened) {
  const uint64_t strip_bytes = (uint64_t)width * (uint64_t)height * 6;
  // The values that do not fit an entry, laid out after the IFD.
  const std::string date = date_time(info.timestamp, ' ');
  std::vector<TiffEntry> entries;
  std::vector<uint8_t> extra;
  const int n_entries = 17 + (date.empty() ? 0 : 1) + (info.make.empty() ? 0 : 1) + (info.model.empty() ? 0 : 1);
  const uint32_t ifd_offset = 8;
  const uint32_t extra_offset = ifd_offset + 2 + (uint32_t)n_entries * 12 + 4;
  auto add_extra = [&](const void* data, size_t n) {
    const uint32_t at = extra_offset + (uint32_t)extra.size();
    const uint8_t* p = (const uint8_t*)data;
    extra.insert(extra.end(), p, p + n);
    if (extra.size() % 2) extra.push_back(0);
    return at;
  };
  // An ASCII value with its terminating NUL; four bytes or fewer are stored in the entry itself (TIFF 6.0).
  auto ascii = [&](uint16_t tag, const std::string& s) {
    const uint32_t n = (uint32_t)s.size() + 1;
    if (n <= 4) {
      uint32_t v = 0;
      for (uint32_t k = 0; k < n; ++k) v |= (uint32_t)(uint8_t)s[k] << (8 * k);   // the bytes in file order
      entries.push_back({tag, 2, n, v});
      return;
    }
    entries.push_back({tag, 2, n, add_extra(s.c_str(), n)});
  };
  const uint16_t bps[3] = {16, 16, 16};
  const uint32_t res[2] = {300, 1};
  entries.push_back({254, 4, 1, 0});                       // NewSubfileType
  entries.push_back({256, 4, 1, (uint32_t)width});         // ImageWidth
  entries.push_back({257, 4, 1, (uint32_t)height});        // ImageLength
  {
    std::vector<uint8_t> b;
    for (uint16_t v : bps) put16(b, v);
    entries.push_back({258, 3, 3, add_extra(b.data(), b.size())});  // BitsPerSample
  }
  entries.push_back({259, 3, 1, 1});                       // Compression: none
  entries.push_back({262, 3, 1, 2});                       // PhotometricInterpretation: RGB
  ascii(270, description);                                 // ImageDescription
  if (!info.make.empty()) ascii(271, info.make);
  if (!info.model.empty()) ascii(272, info.model);
  const size_t strip_entry = entries.size();
  entries.push_back({273, 4, 1, 0});                       // StripOffsets (filled below)
  entries.push_back({274, 3, 1, 1});                       // Orientation: top left
  entries.push_back({277, 3, 1, 3});                       // SamplesPerPixel
  entries.push_back({278, 4, 1, (uint32_t)height});        // RowsPerStrip
  entries.push_back({279, 4, 1, (uint32_t)strip_bytes});   // StripByteCounts
  {
    std::vector<uint8_t> b;
    put32(b, res[0]);
    put32(b, res[1]);
    const uint32_t at = add_extra(b.data(), b.size());
    entries.push_back({282, 5, 1, at});                    // XResolution
    entries.push_back({283, 5, 1, at});                    // YResolution
  }
  entries.push_back({284, 3, 1, 1});                       // PlanarConfiguration: chunky
  entries.push_back({296, 3, 1, 2});                       // ResolutionUnit: inch
  ascii(305, info.software);                               // Software
  if (!date.empty()) ascii(306, date);                     // DateTime: the capture's, when the input records one
  if ((int)entries.size() != n_entries) {
    log_error("Internal error: the TIFF directory has %d entries, expected %d\n", (int)entries.size(), n_entries);
    return -1;
  }
  // A classic TIFF addresses its data with 32-bit offsets: the strip, after the header and the values laid out after
  // the IFD (the description among them), must end within them.
  if ((uint64_t)extra_offset + extra.size() + strip_bytes > 0xffffff00ull) {
    log_error("The image is too large for a TIFF file (%dx%d, %zu bytes of metadata)\n", width, height,
              description.size());
    return -1;
  }
  const uint32_t data_offset = extra_offset + (uint32_t)extra.size();
  entries[strip_entry].value = data_offset;

  std::vector<uint8_t> head;
  head.push_back('I');
  head.push_back('I');
  put16(head, 42);
  put32(head, ifd_offset);
  put16(head, (uint16_t)entries.size());
  for (const TiffEntry& e : entries) {
    put16(head, e.tag);
    put16(head, e.type);
    put32(head, e.count);
    if (e.type == 3 && e.count == 1) {
      put16(head, (uint16_t)e.value);
      put16(head, 0);
    } else {
      put32(head, e.value);
    }
  }
  put32(head, 0);  // no further directory
  head.insert(head.end(), extra.begin(), extra.end());

  FILE* fp = fopen(path.c_str(), "wb");
  if (!fp) {
    log_error("Cannot open %s for writing\n", control_escaped(path).c_str());
    return -1;
  }
  if (opened) *opened = true;
  bool ok = fwrite(head.data(), 1, head.size(), fp) == head.size();
  // The samples little-endian, as the header says ("II"), whatever the host's byte order; three per pixel.
  std::vector<uint8_t> row((size_t)width * 6);
  for (int j = 0; ok && j < height; ++j) {
    const uint16_t* src = pixels + (size_t)j * width * channels;
    for (int i = 0; i < width; ++i) {
      for (int c = 0; c < 3; ++c) {
        const uint16_t v = src[(size_t)i * channels + c];
        row[(size_t)i * 6 + 2 * c] = (uint8_t)(v & 0xff);
        row[(size_t)i * 6 + 2 * c + 1] = (uint8_t)(v >> 8);
      }
    }
    ok = fwrite(row.data(), 1, row.size(), fp) == row.size();
  }
  ok = (fclose(fp) == 0) && ok;
  return finish_write(path, ok);
}

int write_density_dpx(const std::string& path, const uint16_t* pixels, int width, int height, int channels,
                      const std::string& description, const DensityEncoding& enc, DensityMeasure measure,
                      const DensityFileInfo& info, bool* opened) {
  if (enc.bits != 10) {
    log_error("Internal error: a DPX holds 10-bit density codes\n");
    return -1;
  }
  // The layout is SMPTE ST 268:2014's (DPX, header version V2.0): the file (768 bytes, 5.1), image (640, 5.2) and
  // image source (256, 5.3, the orientation information below) headers make the generic 1664, the film (256, 6.1) and
  // television (128, 6.2) headers the industry 384, so the user-defined data starts at 2048 (clause 7; at most 1 MiB,
  // 4.1). An undefined integer or real field holds all ones (4.2). Descriptor 50 is R, G, B (Table 1); transfer and
  // colorimetric codes 0 and 1 are user defined and printing density (Tables 5A and 5B); packing 1 is filled to 32-bit
  // words, method A (Table 3B).
  // The user-defined data: a 32-byte identification, then the metadata JSON; the image starts on a multiple of 8.
  const uint32_t kHeader = 2048, kUserId = 32, kMaxUser = 1024 * 1024;
  uint32_t user_size = kUserId + (uint32_t)description.size() + 1;
  user_size = (user_size + 7u) & ~7u;
  if (user_size > kMaxUser) {
    log_error("The density metadata (%u bytes) does not fit a DPX file's user data (1 MiB)\n", user_size);
    return -1;
  }
  const uint64_t image_bytes = (uint64_t)width * (uint64_t)height * 4;
  const uint32_t image_offset = kHeader + user_size;
  if (image_bytes + image_offset > 0xffffff00ull) {
    log_error("The image is too large for a DPX file (%dx%d)\n", width, height);
    return -1;
  }
  std::vector<uint8_t> h(image_offset, 0);
  uint8_t* p = h.data();
  // File information (768 bytes).
  memcpy(p, "SDPX", 4);
  be32(p + 4, image_offset);
  put_str(p + 8, 8, "V2.0");
  be32(p + 16, (uint32_t)(image_offset + image_bytes));
  be32(p + 20, 1);                 // a new frame
  be32(p + 24, 1664);              // generic header: file, image and orientation information
  be32(p + 28, 384);               // industry header: film and television
  be32(p + 32, user_size);
  {
    const std::string& named = info.file_name.empty() ? path : info.file_name;
    const size_t named_slash = named.find_last_of("/\\");
    put_str(p + 36, 100, named_slash == std::string::npos ? named : named.substr(named_slash + 1));
  }
  put_str(p + 136, 24, date_time(info.timestamp, ':'));   // the capture's time, as the TIFF's DateTime (none: blank)
  put_str(p + 160, 100, info.software);
  be32(p + 660, 0xffffffffu);      // not encrypted
  // Image information (640 bytes).
  uint8_t* im = p + 768;
  be16(im, 0);                     // left to right, top to bottom
  be16(im + 2, 1);                 // one image element
  be32(im + 4, (uint32_t)width);
  be32(im + 8, (uint32_t)height);
  uint8_t* el = im + 12;
  be32(el, 0);                     // unsigned
  be32(el + 4, (uint32_t)enc.offset);                                      // reference low: the film base
  be_float(el + 8, 0.0f);
  be32(el + 12, (uint32_t)enc.max_code());                                 // reference high
  be_float(el + 16, (float)(enc.max_code() - enc.offset) / (float)enc.scale);
  el[20] = 50;                     // descriptor: R, G, B
  // The transfer characteristic and the colorimetric specification: 1, printing density, for RP 180 (the Cineon
  // convention) and for Academy Printing Density (the code tools know; the element's description says ADX); 0, user
  // defined, for Status M, which is not a printing density.
  const uint8_t kind = measure == kDensityStatusM ? 0 : 1;
  el[21] = kind;
  el[22] = kind;
  el[23] = 10;                     // bits
  be16(el + 24, 1);                // packing: filled to 32-bit words, method A
  be16(el + 26, 0);                // no run-length encoding
  be32(el + 28, image_offset);
  be32(el + 32, 0);
  be32(el + 36, 0);
  put_str(el + 40, 32, measure == kDensityStatusM ? "Status M density above base"
                           : measure == kDensityRp180 ? "RP 180 printing density"
                                                      : "ADX10, SMPTE ST 2065-3");
  for (int k = 1; k < 8; ++k) memset(im + 12 + k * 72, 0, 72);
  // Orientation information (256 bytes): undefined but for the original size and the input device.
  uint8_t* orient = p + 1408;
  be32(orient, 0);
  be32(orient + 4, 0);
  memset(orient + 8, 0xff, 8);     // centre: undefined
  be32(orient + 16, (uint32_t)width);
  be32(orient + 20, (uint32_t)height);
  put_str(orient + 148, 32, info.model.empty() ? info.make : info.model);
  memset(orient + 212, 0xff, 8);   // border validity
  be32(orient + 220, 1);           // pixel aspect ratio 1:1
  be32(orient + 224, 1);
  // Film information (256 bytes) and television information (128 bytes): undefined.
  uint8_t* film = p + 1664;
  memset(film + 48, 0xff, 20);     // frame position, sequence length, held count, frame rate, shutter angle
  uint8_t* tv = p + 1920;
  memset(tv, 0xff, 52);
  // User-defined data.
  put_str(p + kHeader, kUserId, "negicc.density/1");
  memcpy(p + kHeader + kUserId, description.data(), description.size());

  FILE* fp = fopen(path.c_str(), "wb");
  if (!fp) {
    log_error("Cannot open %s for writing\n", control_escaped(path).c_str());
    return -1;
  }
  if (opened) *opened = true;
  bool ok = fwrite(h.data(), 1, h.size(), fp) == h.size();
  std::vector<uint8_t> row((size_t)width * 4);
  for (int j = 0; ok && j < height; ++j) {
    const uint16_t* src = pixels + (size_t)j * width * channels;
    for (int i = 0; i < width; ++i) {
      const uint32_t r = src[(size_t)i * channels] & 0x3ffu, g = src[(size_t)i * channels + 1] & 0x3ffu,
                     b = src[(size_t)i * channels + 2] & 0x3ffu;
      be32(&row[(size_t)i * 4], (r << 22) | (g << 12) | (b << 2));
    }
    ok = fwrite(row.data(), 4, (size_t)width, fp) == (size_t)width;
  }
  ok = (fclose(fp) == 0) && ok;
  return finish_write(path, ok);
}

int write_print_clf(const DensityRecord& rec, const DensityPrints& prints, const std::string& write_path) {
  if (prints.path.empty()) return 0;
  // A table material's cube (the SP-3000 looks, sp3000_emulation.cc) is written at its table's size, so the CLF carries
  // its nodes.
  const PrintMaterial& m = prints.material;
  const std::string nodes = print_clf_nodes(m, kPrintIccPoints, m.table_n > 0 ? m.table_n : kPrintIccCube);
  if (nodes.empty()) {
    log_error("No print CLF for %s: its log exposure range, its curves or its colours are not finite numbers\n",
              control_escaped(m.id).c_str());
    return 1;
  }
  const FramePrint& print = prints.frame;
  const std::string clf = frame_print_clf(rec, print, nodes);
  if (clf.empty()) {
    log_error("No print CLF for %s: the density matrix or the APD matrix cannot be inverted\n",
              control_escaped(print.id).c_str());
    return 1;
  }
  FILE* f = fopen(write_path.c_str(), "wb");
  const bool ok = f && fwrite(clf.data(), 1, clf.size(), f) == clf.size();
  if ((f && fclose(f) != 0) || !ok) {
    log_error("Cannot write '%s'\n", control_escaped(prints.path).c_str());
    return 1;
  }
  log_info("Wrote '%s': this file as a print on %s, sRGB (bracket %s, exposure %.3f, slopes %.3f %.3f %.3f)\n",
           control_escaped(prints.path).c_str(), control_escaped(print.name).c_str(),
           control_escaped(print.bracket).c_str(), print.exposure, print.slopes[0], print.slopes[1], print.slopes[2]);
  return 0;
}

// ---- The JSON sidecar: written, then read back ----------------------------------------------------------------------

#ifndef NEGICC_GIT_VERSION
#define NEGICC_GIT_VERSION "master"
#endif

using ordered_json = nlohmann::ordered_json;

// A number as the sidecar has always written it: printed with fmt, then read back (an integer when it prints as one),
// so the values do not change with the writer; null when it is not finite.
static ordered_json num(double val, const char* fmt = "%.6g") {
  if (!std::isfinite(val)) return nullptr;
  char buf[64];
  snprintf(buf, sizeof(buf), fmt, val);
  if (!strpbrk(buf, ".eE")) return strtoll(buf, nullptr, 10);
  return strtod(buf, nullptr);
}

// A number as text, printed with fmt (the cli_equivalent's arguments).
static std::string num_str(double val, const char* fmt) {
  char buf[64];
  snprintf(buf, sizeof(buf), fmt, val);
  return buf;
}

// A tone curve in full (17 digits): the curve the image went through, exactly.
static ordered_json tone_curve_json(const ToneCurve& q) {
  return {{"black", num(q.black, "%.17g")}, {"white", num(q.white, "%.17g")}, {"gamma", num(q.gamma, "%.17g")},
          {"contrast", num(q.contrast, "%.17g")}};
}

static ordered_json rect_json(const FilmRect& r) {
  return {{"cx", num(r.cx, "%.1f")}, {"cy", num(r.cy, "%.1f")}, {"w", num(r.w, "%.1f")}, {"h", num(r.h, "%.1f")},
          {"angle_deg", num(r.angle_deg, "%.3f")}};
}

static ordered_json frame_detection_json(const FrameDetection& fd) {
  // Sensor pixel coordinates throughout (the detector ran on the RAW before the decode). aspect and format describe
  // the frame as the previous detector did ("3:2", ...); film_format is the format the detection used. axis is "h" or
  // "v", or null when the detector left it undecided (a single square frame with nothing to orient it).
  const FilmRect& pr = fd.primary.rect;
  const float aspect = std::max(pr.w, pr.h) / std::max(1.0f, std::min(pr.w, pr.h));
  const char* ratio = "-";
  switch (fd.format) {
    case FILM_35MM: ratio = "3:2"; break;
    case FILM_645: ratio = "4:3"; break;
    case FILM_6X6: ratio = "1:1"; break;
    case FILM_6X7: ratio = "7:6"; break;
    case FILM_6X9: ratio = "3:2"; break;
    default: break;
  }
  ordered_json j;
  j["ok"] = fd.ok;
  j["axis"] = fd.axis == 'h' ? ordered_json("h") : fd.axis == 'v' ? ordered_json("v") : ordered_json(nullptr);
  j["confidence"] = num(fd.conf, "%.2f");
  j["low_confidence"] = fd.conf < kLowFrameConfidence;
  j["reason"] = fd.reason;
  ordered_json gaps = ordered_json::array();
  for (int g = 0; g < 2; ++g)
    if (fd.gaps[g][0] >= 0) gaps.push_back({fd.gaps[g][0], fd.gaps[g][1]});
  j["gaps"] = gaps;
  // segments: the frames on the strip, in strip order (secondaries are sorted by index, negative before the primary);
  // selected: the primary's position among them.
  int selected = 0;
  for (const FilmFrame& f : fd.secondaries) selected += f.index < 0 ? 1 : 0;
  j["segments"] = 1 + (int)fd.secondaries.size();
  j["n_gaps"] = fd.n_gaps;
  j["selected"] = selected;
  j["aspect"] = num(aspect, "%.4g");
  j["format"] = ratio;
  j["film_format"] = film_format_name(fd.format);
  j["orientation"] = fd.orientation;
  j["rotation_deg"] = num(fd.rotation_deg, "%.3f");
  j["px_per_mm"] = num(fd.px_per_mm, "%.2f");
  j["light_clipped"] = fd.light_clipped;
  j["crop"] = {fd.crop[0], fd.crop[1], fd.crop[2], fd.crop[3]};
  j["primary"] = rect_json(pr);
  ordered_json sec = ordered_json::array();
  for (const FilmFrame& f : fd.secondaries)
    sec.push_back({{"index", f.index}, {"rect", rect_json(f.rect)},
                   {"visible", {f.visible[0], f.visible[1], f.visible[2], f.visible[3]}},
                   {"visible_fraction", num(f.visible_fraction, "%.3f")}});
  j["secondaries"] = sec;
  j["film_base"] = fd.has_film_base ? rect_json(fd.film_base) : ordered_json(nullptr);
  j["base_patch"] = fd.has_base ? rect_json(fd.base_patch) : ordered_json(nullptr);
  j["sprockets"] = (int)fd.sprockets.size();
  return j;
}

// The search's own result: e, g, b and residual are its values before any curve fit, which a run with fitted curves
// converts at other values (input_curves.remeter's e, g and b, after the fit and the re-meter; the sidecar loader
// reads those as the knobs' base when they are there, and auto's otherwise).
static ordered_json auto_json(const ParamSearchResult& a, const int* frame_half, const Sidecar& sc) {
  ordered_json j;
  j["target"] = a.target_name;
  j["target_idx"] = a.target_idx;
  j["e"] = num(a.params.e, "%.9g");
  j["g"] = num(a.params.g, "%.9g");
  j["b"] = num(a.params.b, "%.9g");
  j["residual"] = num(a.residual, "%.6g");
  j["status"] = to_string(a.status);
  j["e_norm"] = num(a.e_norm, "%.9g");
  ordered_json m = ordered_json::array();
  for (int i = 0; i < 9; ++i) m.push_back(num(a.input_matrix[i], "%.9g"));
  j["input_matrix"] = m;
  j["frame_half"] = {frame_half[0], frame_half[1], frame_half[2], frame_half[3]};
  j["g_lo"] = num(a.g_lo, "%.6g");
  j["g_hi"] = num(a.g_hi, "%.6g");
  j["scene_ev"] = num(a.scene_ev, "%.4g");
  // The record keeps its historical keys and values: branch R is the clip fallback being tried or the highlight
  // pullback moving the result (the pullback used to report through the clip fallback's outcome), and changed is
  // either one moving the result.
  j["rescue"] = {{"branch", a.clip_fallback == ClipFallbackOutcome::kNotNeeded && !a.highlight_pullback ? "N" : "R"},
                 {"white_clip", num(a.clip_fallback_white_clip, "%.6g")},
                 {"changed", a.clip_fallback == ClipFallbackOutcome::kTaken || a.highlight_pullback}};
  ordered_json screening = ordered_json::array();
  for (const auto& r : a.screening)
    screening.push_back({{"target_idx", r.target_idx}, {"e", num(r.params.e)}, {"g", num(r.params.g)},
                         {"b", num(r.params.b)}, {"intent_loss", num(r.intent_loss)}});
  j["screening"] = screening;
  ordered_json tournament = ordered_json::array();
  for (const auto& r : a.tournament)
    tournament.push_back({{"target_idx", r.target_idx}, {"e", num(r.params.e)}, {"g", num(r.params.g)},
                          {"b", num(r.params.b)}, {"residual", num(r.residual)}, {"status", to_string(r.status)},
                          {"iters", r.steps}});
  j["tournament"] = tournament;
  j["model"] = sc.dino_model;
  j["backend"] = sc.dino_backend;
  j["inferences"] = a.inferences;
  j["time_ms"] = num(sc.t_auto_ms, "%.1f");
  if (sc.search_renderer != "cpu") j["renderer"] = sc.search_renderer;
  if (!sc.shadow_json_str.empty()) j["shadow_alternative"] = ordered_json::parse(sc.shadow_json_str);
  return j;
}

// One step of the single-profile search: its parameters, losses and penalties.
template <typename It>
static ordered_json dino_step_json(const It& it, bool with_residual) {
  ordered_json j = {{"e", num(it.e)}, {"g", num(it.g)}, {"b", num(it.b)}};
  if (with_residual) j["residual"] = num(it.residual);
  j["loss_L"] = num(it.loss_L);
  j["loss_a"] = num(it.loss_a);
  j["loss_b"] = num(it.loss_b);
  j["clip_pct"] = num(it.clip_pct);
  j["penalty_clip"] = num(it.penalty_clip);
  j["penalty_anchor"] = num(it.penalty_anchor);
  j["objective"] = num(it.objective);
  return j;
}

static ordered_json dino_json(const DinoSolveResult& d, const Sidecar& sc) {
  ordered_json j;
  j["model"] = sc.dino_model;
  j["backend"] = sc.dino_backend;
  j["grid"] = {d.grid_w, d.grid_h};
  j["target"] = {d.target_w, d.target_h};
  j["e_center"] = num(d.e_center);
  j["e_bounds"] = {num(d.bounds_lo), num(d.bounds_hi)};
  j["status"] = d.status;
  j["best_iteration"] = d.best_iteration;
  j["inferences"] = d.total_inferences;
  j["solved_relative"] = {{"e", num(d.solved_relative.e)}, {"g", num(d.solved_relative.g)},
                          {"b", num(d.solved_relative.b)}};
  const bool has_bootstrap = !d.iterations.empty() && d.iterations[0].tag == 'b';
  j["bootstrap"] = has_bootstrap ? dino_step_json(d.iterations[0], false) : ordered_json(nullptr);
  ordered_json its = ordered_json::array();
  for (const auto& it : d.iterations)
    if (it.tag != 'b') its.push_back(dino_step_json(it, true));
  j["iterations"] = its;
  ordered_json tone = ordered_json::array();
  for (const auto& t : d.tone_mass) tone.push_back(num(t));
  j["tone_mass"] = tone;
  return j;
}

// The model's short name (the backbone's directory, e.g. dinov3-small), not the path the build embedded it from.
static std::string model_stem(std::string path) {
  const std::string kBuiltIn = "[built-in] ";
  if (path.rfind(kBuiltIn, 0) == 0) path = path.substr(kBuiltIn.size());
  const size_t slash = path.find_last_of("/\\");
  std::string file = slash == std::string::npos ? path : path.substr(slash + 1);
  if (slash != std::string::npos && file.rfind("backbone.", 0) == 0) {
    const std::string dir = path.substr(0, slash);
    const size_t s2 = dir.find_last_of("/\\");
    return s2 == std::string::npos ? dir : dir.substr(s2 + 1);
  }
  const size_t dot = file.find_last_of('.');
  return dot == std::string::npos ? file : file.substr(0, dot);
}

// The intent field the parameter search converted against: per DINOv3 grid cell, row-major over the oriented frame,
// the Lab colour (mu) and its tolerance (sigma) of the chosen step. The same block as the station's sidecar. Null when
// no search ran. source: "auto" (the bundle search or the print's search, on the frame's inner crop_ratio crop): a*
// and b* as the intent adapter predicted them from the chosen step's render, L* the frame's lightness target (the
// bootstrap field's; DESIGN.md 4.2); "dino" (the single-bracket search, on the whole frame): its best step's
// prediction in all three.
static ordered_json intent_field_json(const std::vector<float>& mu, const std::vector<float>& sigma, int grid_w,
                                      int grid_h, int target_idx, const char* source, float crop_ratio,
                                      const Sidecar& sc) {
  const size_t n = static_cast<size_t>(grid_w) * static_cast<size_t>(grid_h);
  if (n == 0 || mu.size() != n * 3 || sigma.size() != n * 3) return nullptr;
  ordered_json j;
  j["version"] = 1;
  j["grid"] = {{"rows", grid_h}, {"cols", grid_w}, {"patch_px", 16}, {"order", "row-major, oriented frame"}};
  j["source"] = source;
  j["crop_ratio"] = num(crop_ratio, "%.3g");
  j["target_idx"] = target_idx >= 0 ? ordered_json(target_idx) : ordered_json(nullptr);
  j["model"] = {{"name", model_stem(sc.dino_model)},
                {"path", sc.dino_model},
                {"backend", sc.dino_backend},
                {"negicc", NEGICC_GIT_VERSION}};
  ordered_json m = ordered_json::array(), s = ordered_json::array();
  for (size_t i = 0; i < n; ++i) {
    m.push_back({num(mu[i * 3], "%.2f"), num(mu[i * 3 + 1], "%.2f"), num(mu[i * 3 + 2], "%.2f")});
    s.push_back({num(sigma[i * 3], "%.4g"), num(sigma[i * 3 + 1], "%.4g"), num(sigma[i * 3 + 2], "%.4g")});
  }
  j["mu_lab"] = m;
  j["sigma_lab"] = s;
  return j;
}

// The fitted G/B input curves of the conversion's bracket (the input curves part of negicc_core.h): what rebuilds
// the combined profile (the bracket's profile with its G and B input tables composed with the curves), the fit, and
// the parameters before it. The same block as the station's sidecar; numbers to 9 significant digits, so a replay
// (--fit_curves with the recorded numbers, as the cli_equivalent writes them) rebuilds the same tables.
static ordered_json input_curves_json(const Sidecar& sc) {
  const negicc::InputCurves& c = *sc.input_curves;
  auto n9 = [](double v) { return num(v, "%.9g"); };
  ordered_json j;
  j["version"] = 1;
  j["space"] = "profile input, after the input matrix and the knee";
  j["source"] = sc.input_curves_source;
  j["target_idx"] = sc.bundle_target_idx >= 0 ? ordered_json(sc.bundle_target_idx) : ordered_json(nullptr);
  ordered_json ch;
  const char* names[2] = {"G", "B"};
  // u_lo is known from a fit, and from recorded curves only when held (the ten-number form): an eight-number replay
  // has none, and before 0 was written for it as if it had been measured.
  const bool u_lo_known = sc.input_curves_source != "cli" || c.hold;
  for (int i = 0; i < 2; ++i) {
    ch[names[i]] = {{"a", n9(c.a[i])}, {"k", n9(c.k[i])}, {"ref", n9(c.ref[i])}, {"u_med", n9(c.u_med[i])}};
    if (u_lo_known) ch[names[i]]["u_lo"] = n9(c.u_lo[i]);
  }
  // Whether the export renders through curves. Not when the fit fell back (fallback: clip, shape or intent_lightness,
  // as remeter.fallback): the bracket's own tables, so no channels and no hold.
  const bool applied = c.active();
  const WhiteLightFitResult* fr = sc.curve_fit;
  j["applied"] = applied;
  j["fallback"] = fr && fr->fallback ? ordered_json(fr->fallback) : ordered_json(nullptr);
  j["channels"] = applied ? ch : ordered_json(nullptr);
  // below u_lo the curve keeps its offset (InputCurves::hold); replay needs u_lo then
  j["hold"] = applied ? ordered_json(c.hold) : ordered_json(nullptr);
  if (const WhiteLightFitResult* f = sc.curve_fit) {
    // The options the fit ran with, all of them.
    const negicc::CurveFitOptions& op = f->options;
    j["bound"] = n9(op.curve_bound);
    j["options"] = {{"curve_bound", n9(op.curve_bound)}, {"max_dev_stops", n9(op.max_dev_stops)},
                    {"g_bound_stops", n9(op.g_bound_stops)}, {"b_bound_stops", n9(op.b_bound_stops)},
                    {"joint_lambda", n9(op.joint_lambda)},
                    {"hold_slope", op.hold_slope},
                    {"solve_e", op.solve_e}, {"e_tol_L", n9(op.e_tol_L)}};
    j["fit"] = {{"loss_before", n9(f->fit.loss_before)}, {"loss_after", n9(f->fit.loss_after)},
                // The fifth residual, in a*: the intent field's standard error, and its mean a* residual less
                // the lever share and the lean, at Auto and at the result (zero when there was no fit).
                {"intent_se", n9(f->fit.intent_se)}, {"intent_auto", n9(f->fit.intent_auto)},
                {"intent_after", n9(f->fit.intent_after)},
                {"evaluations", f->fit.evaluations}, {"g", n9(f->fit.g)}, {"b", n9(f->fit.b)},
                {"solver", "joint"}, {"e", n9(f->fit.e)}, {"renders", f->fit.renders},
                {"iterations", f->fit.iterations}, {"converged", f->fit.converged},
                // No longer varied (the coordinate polish and multiple seeds are gone); kept for readers.
                {"polish_evaluations", 0}, {"start", 0}, {"passes", f->fit_passes},
                {"intent_repredicted", f->intent_repredicted}};
    j["params_before"] = {{"e", n9(f->params_before.e)}, {"g", n9(f->params_before.g)}, {"b", n9(f->params_before.b)},
                          {"x_hi", n9(f->params_before.shoulder)}};
    j["max_dev_stops"] = n9(op.max_dev_stops);
    // Measured on the export's render: its encoding and the roll-off it measures (x_hi_auto at Auto's parameters,
    // which the first fit ran with; x_hi_fit, which the last fit ran with; x_hi at the result, which the export uses).
    j["render"] = {{"encoding", f->encoding == ENCODE_SRGB ? "srgb" : f->encoding == ENCODE_SRGB_LINEAR ? "srgb-linear"
                                                                                                       : "custom"},
                   {"x_hi_auto", n9(f->x_hi_auto)}, {"x_hi_fit", n9(f->x_hi_fit)}};
    j["remeter"] = {{"e", n9(f->params.e)}, {"g", n9(f->params.g)}, {"b", n9(f->params.b)},
                    {"target_median_L", n9(f->target_median_L)}, {"median_L", n9(f->median_L)},
                    {"x_hi", n9(f->x_hi)}, {"passes", f->remeter_passes}, {"converged", f->remeter_converged},
                    {"e_lo", n9(f->e_lo)}, {"e_hi", n9(f->e_hi)},
                    {"shape_scale", n9(f->shape_scale)},
                    {"shape_scale_ch", {n9(f->shape_scale_ch[0]), n9(f->shape_scale_ch[1])}},
                    {"fallback", f->fallback ? ordered_json(f->fallback) : ordered_json(nullptr)},
                    {"intent_lightness_failed", f->intent_lightness_failed},
                    // On "intent_lightness": E re-metered to this grid median L* (clipped: a bound of E stopped it).
                    {"fallback_remeter", f->intent_lightness_failed
                                             ? ordered_json{{"target_L", n9(f->fallback_target_L)},
                                                            {"clipped", f->fallback_clipped},
                                                            {"e_moved", f->fallback_e_moved}}
                                             : ordered_json(nullptr)},
                    {"cells_excluded", f->cells_excluded}, {"cells_total", f->cells_total},
                    {"loss_L", n9(f->parts_export.L)}, {"loss_ab", n9(f->parts_export.ab)},
                    {"auto_loss_L", n9(f->parts_auto.L)}, {"auto_loss_ab", n9(f->parts_auto.ab)},
                    {"fit_loss_L", n9(f->parts_fit.L)}, {"fit_loss_ab", n9(f->parts_fit.ab)},
                    {"neutral", ordered_json{{"anchors", f->neutral_anchors ? "head" : "none"},
                                             {"m", f->neutral_export.m},
                                             {"auto_a", n9(f->neutral_auto.a_bar)},
                                             {"auto_b", n9(f->neutral_auto.b_bar)},
                                             {"export_a", n9(f->neutral_export.a_bar)},
                                             {"export_b", n9(f->neutral_export.b_bar)},
                                             {"auto_ka", n9(f->neutral_auto.k_a)},
                                             {"auto_kb", n9(f->neutral_auto.k_b)},
                                             {"export_ka", n9(f->neutral_export.k_a)},
                                             {"export_kb", n9(f->neutral_export.k_b)},
                                             // The evidence mass (sum of p^2 over the cells in range, as the
                                             // last fit pass saw them at its roll-off; earlier builds wrote it at
                                             // Auto's roll-off, up to 2 % apart), the shrink weight
                                             // m / (m + 12) inside the residuals, the anchors' L* spread and
                                             // slope share, and their mean a*'s standard deviation.
                                             {"evidence", n9(f->fit.evidence)},
                                             {"shrink", n9(f->fit.shrink)},
                                             {"span_L", n9(f->fit.span_L)},
                                             {"slope_share", n9(f->fit.slope_share)},
                                             {"anchor_sd", n9(f->fit.anchor_sd)}}},
                    // The never-greener guard of the last fit pass: Auto's and the fit's mean a* over all cells
                    // and weighted by p^2, whether each counted, and whether the guard pulled the fit.
                    {"guard", [&] {
                       const negicc::GreenGuard& gd = f->fit.guard;
                       return ordered_json{{"tol", n9(negicc::kGreenGuardTolAb)},
                                           {"counted", {gd.counted[0], gd.counted[1]}},
                                           {"auto_a", {n9(gd.auto_a[0]), n9(gd.auto_a[1])}},
                                           {"fit_a", {n9(gd.fit_a[0]), n9(gd.fit_a[1])}},
                                           {"binding", gd.binding},
                                           // The fit ran first without the guard; refit: that result broke
                                           // the bound and this is the guarded re-run.
                                           {"refit", gd.refit},
                                           {"free_fit_a", {n9(gd.free_fit_a[0]), n9(gd.free_fit_a[1])}},
                                           {"p_source", f->guard_p_source}};
                     }()},
                    {"time_ms", num(f->time_ms, "%.1f")},
                    {"loss", n9(f->loss_export)}};
  } else {
    j["bound"] = nullptr;
    j["options"] = nullptr;
    j["fit"] = nullptr;
    j["params_before"] = nullptr;
    j["max_dev_stops"] = nullptr;
    j["render"] = nullptr;
    j["remeter"] = nullptr;
  }
  return j;
}

const char* neg_process_version() { return NEGICC_GIT_VERSION; }

FileFingerprint memory_fingerprint(const void* data, size_t size) {
  FileFingerprint fp;
  fp.ok = data != nullptr;
  fp.size = size;
  fp.crc = fp.ok ? (uint32_t)crc32_z(crc32(0L, Z_NULL, 0), reinterpret_cast<const Bytef*>(data), (z_size_t)size) : 0;
  return fp;
}

bool file_fingerprint(const std::string& path, uintmax_t& size, uint32_t& crc) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  std::vector<char> buf(1 << 20);
  uLong c = crc32(0L, Z_NULL, 0);
  size = 0;
  while (f) {
    f.read(buf.data(), (std::streamsize)buf.size());
    const std::streamsize n = f.gcount();
    if (n <= 0) break;
    c = crc32_z(c, reinterpret_cast<const Bytef*>(buf.data()), (z_size_t)n);
    size += (uintmax_t)n;
  }
  crc = (uint32_t)c;
  return !f.bad();
}


// The files the options name, as the sidecar records them (inputs.option_files): every argument (and every comma-separated
// piece of one, and either side of its first colon: --film_base's file:x,y,w,h, --dino's head:path) that names a
// regular file other than the inputs and the output, in the order given, with its size and CRC-32 (--print's value only
// by the file split_print_value reads it as, if any). A later run reuses
// the sidecar only when its own option files are these, unchanged: a bundle, flat field, output profile, print or head
// edited in place gives another size or CRC-32.
// bundle_files: the files a bundle given as a file reads besides itself (its brackets' and prints' ICC profiles,
// bundle_side_files), which no argument names.
ordered_json option_files_json(int argc, char** argv, const std::vector<std::string>& inputs,
                               const std::string& output, const std::vector<std::string>& bundle_files) {
  ordered_json out = ordered_json::array();
  std::vector<std::string> seen;
  auto consider = [&](const std::string& p) {
    if (p.empty() || !is_regular_file(p) || paths_match(output, p)) return;
    for (const std::string& f : inputs)
      if (paths_match(f, p)) return;
    for (const std::string& q : seen)
      if (q == p) return;
    seen.push_back(p);
    uintmax_t size = 0;
    uint32_t crc = 0;
    const bool ok = file_fingerprint(p, size, crc);
    out.push_back({{"arg", utf8_replaced(p)}, {"size", ok ? ordered_json(size) : ordered_json(nullptr)},
                   {"crc32", ok ? ordered_json(crc) : ordered_json(nullptr)}});
  };
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    // --print's value names a file by split_print_value's rule alone (its material, when is_print_file), not by any
    // file named like the value or one of its parts.
    const bool print_value = (i > 1 && std::strcmp(argv[i - 1], "--print") == 0) || a.rfind("--print=", 0) == 0;
    if (print_value) {
      PrintChoice choice;
      std::string err;
      if (split_print_value(a.rfind("--print=", 0) == 0 ? a.substr(8) : a, choice, err) &&
          is_print_file(choice.material)) {
        consider(choice.material);
      }
      continue;
    }
    consider(a);
    size_t from = 0;
    while (from <= a.size()) {
      const size_t to = std::min(a.find(',', from), a.size());
      const std::string piece = a.substr(from, to - from);
      if (piece != a) consider(piece);
      const size_t colon = piece.find(':');
      if (colon != std::string::npos) {
        consider(piece.substr(0, colon));
        consider(piece.substr(colon + 1));
      }
      from = to + 1;
    }
  }
  for (const std::string& f : bundle_files) consider(f);
  return out;
}

// The ICC files beside a bundle given as a file (a split bundle's brackets), as paths; none for a built-in
// bundle or one that holds its profiles inline.
std::vector<std::string> bundle_side_files(const ProfileBundle& b) {
  std::vector<std::string> out;
  if (!is_regular_file(b.path)) return out;
  const std::filesystem::path dir = std::filesystem::path(b.path).parent_path();
  for (const BundleTarget& t : b.targets)
    if (!t.icc_file.empty()) out.push_back((dir / t.icc_file).string());
  return out;
}

// What the conversion used, logged once per conversion as a block and written to the sidecar as "used", in the
// pipeline's order: the profile (a bundle: its key, where it was read and the camera models it lists), the camera, the
// decode, the flat field, the crop, the crosstalk correction, the film base, and the ICC profiles the picture renders
// through (the bracket's, or a print's). The strings from the input and the command line (the camera, paths, names
// taken from file names) need not be UTF-8: the block and "used" both carry them as the sidecar records them, each
// byte that is not UTF-8 as U+FFFD (utf8_replaced). The bundle's own strings are read as JSON and are UTF-8.
nlohmann::ordered_json conversion_used(const Options& o, const Setup& s, const Scan& scan, const Conversion& c) {
  using nlohmann::ordered_json;
  const ProfileBundle& bundle = s.bundle;
  ordered_json u;
  log_info("Used:\n");
  const std::string camera_make = utf8_replaced(scan.camera_make), camera_model = utf8_replaced(scan.camera_model);
  const std::string bundle_key = utf8_replaced(bundle.key), bundle_path = utf8_replaced(bundle.path);

  // The camera: the one the bundle records (camera_name, as stored) and this scan's (make and model); a narrow-band
  // bundle also lists the models its crosstalk matrix holds for, compared with the scan's model (decode). A bundle
  // without a matrix (white light) is not compared.
  std::string scan_camera = camera_model;
  if (!camera_make.empty() && camera_model.rfind(camera_make, 0) != 0)
    scan_camera = camera_make + (camera_model.empty() ? "" : " " + camera_model);
  u["camera"] = {{"scan", scan_camera.empty() ? ordered_json(nullptr) : ordered_json(scan_camera)},
                 {"scan_model", camera_model.empty() ? ordered_json(nullptr) : ordered_json(camera_model)},
                 {"bundle", s.is_bundle ? ordered_json(bundle.camera_name) : ordered_json(nullptr)}};
  if (s.is_bundle) {
    const bool built_in = bundle.path.rfind("[built-in] ", 0) == 0;
    u["profile_bundle"] = {{"key", bundle_key},
                           {"path", bundle_path},
                           {"built_in", built_in},
                           {"camera_models", bundle.has_camera_models ? ordered_json(bundle.camera_models)
                                                                      : ordered_json(nullptr)}};
    log_info("  Profile bundle: %s, %s\n", control_escaped(bundle_key).c_str(),
             built_in ? "built in" : ("from " + control_escaped(bundle_path)).c_str());
  } else {
    u["profile_bundle"] = nullptr;
    log_info("  Profile bundle: none%s\n", s.film_prof_arg.empty() ? "" : " (an ICC profile)");
  }
  log_info("  Camera: %s%s\n",
           scan_camera.empty() ? "the scan states none" : ("this scan's " + control_escaped(scan_camera)).c_str(),
           s.is_bundle ? ("; the bundle records " + control_escaped(bundle.camera_name)).c_str() : "");
  if (s.is_bundle && !s.white_light) {
    std::string models;
    for (const std::string& m : bundle.camera_models) models += (models.empty() ? "" : ", ") + m;
    u["camera"]["compared"] = scan.camera_compared;
    u["camera"]["listed"] = scan.camera_compared ? ordered_json(scan.camera_listed) : ordered_json(nullptr);
    log_info("  Camera models the crosstalk matrix holds for: %s; %s\n",
             !bundle.has_camera_models ? "no list (a bundle from before camera_models)"
             : models.empty()          ? "none"
                                       : control_escaped(models).c_str(),
             !bundle.has_camera_models    ? "not compared, the bundle's correction applies"
             : camera_model.empty()       ? "the camera is not stated by the input: not compared, the bundle's "
                                            "correction applies"
             : scan.camera_listed
                 ? ("this scan's model " + control_escaped(camera_model) + " is on the list").c_str()
                 : ("this scan's model " + control_escaped(camera_model) + " is not on the list").c_str());
  } else {
    u["camera"]["compared"] = false;
    u["camera"]["listed"] = nullptr;
  }

  std::string decode, decode_text;
  if (o.input_mode == InputMode::kRgbFile) {
    decode = s.camera_rgb_input ? "camera_rgb" : "rec2020";
    decode_text = s.camera_rgb_input ? "a TIFF of linear camera RGB" : "an RGB file converted to linear Rec.2020";
  } else if (o.input_mode == InputMode::kThreeShot) {
    decode = "camera_rgb";
    decode_text = "camera RGB of three captures, one channel from each";
  } else if (o.files.size() == 4) {
    decode = "camera_rgb";
    decode_text = "camera RGB of the pixel shift's four captures, merged";
  } else if (s.raw_decode == RawDecode::kCameraRgb) {
    decode = "camera_rgb";
    decode_text = "camera RGB (black subtracted, no white balance)";
  } else if (s.raw_decode == RawDecode::kWhiteLight) {
    decode = "white_light_rec2020";
    decode_text = "LibRaw's white-light decode to linear Rec.2020";
  } else {
    decode = "rec2020";
    decode_text = "LibRaw's decode to linear Rec.2020";
  }
  u["decode"] = {{"space", decode}, {"input", scan.input_source}};
  log_info("  Decode: %s; input %s\n", decode_text.c_str(), scan.input_source.c_str());
  // Where the full-size steps ran: on the device where make_backend allows it and one runs this build's kernels.
  u["full_size"] = {{"decode", scan.full_size_decode}, {"conversion", scan.full_size_conversion}};
  log_info("  Full-size steps: decode on the %s, conversion on the %s\n", scan.full_size_decode,
           scan.full_size_conversion);

  if (o.flat.empty()) {
    u["flat_field"] = nullptr;
    log_info("  Flat field: none\n");
  } else {
    // The id is the flat field's record's, else its folder's name; for an image of the empty gate, the image's file
    // name.
    const std::string flat = utf8_replaced(o.flat), id = utf8_replaced(s.flat_field ? s.flat_field->id() : "");
    u["flat_field"] = {{"path", flat}, {"id", id}};
    log_info("  Flat field: %s (id %s)\n", control_escaped(flat).c_str(),
             id.empty() ? "none recorded" : control_escaped(id).c_str());
    if (const auto& m = s.flat_measured) {
      // Measured from an image of the empty gate (a .npz's record has neither key): what was measured in it, in
      // half-size sensor pixels ([x0, x1, y0, y1]).
      u["flat_field"]["source"] = "image";
      u["flat_field"]["measured"] = {
          {"block", s.flat_field->block()},
          {"gate", {m->gate_x0, m->gate_x1, m->gate_y0, m->gate_y1}},
          {"interior", {m->interior_x0, m->interior_x1, m->interior_y0, m->interior_y1}},
          {"centre_level", {m->centre_level[0], m->centre_level[1], m->centre_level[2]}},
          {"clip_level", m->clip_level},
          {"clipped_fraction", m->clipped_fraction},
          {"vignetting_ev", m->vignetting_ev},
          {"roughness", m->roughness}};
    }
  }

  // The crop in sensor pixels: --roi (given, or --roi auto's), else a single RAW's or three captures' inset crop
  // unless --no_crop, else the whole image; clamped to the image as the decode clamps it.
  int crop[4] = {0, 0, scan.orig_w, scan.orig_h};
  std::string crop_source = "whole image";
  const bool inset_applies = !o.no_crop && scan.has_inset &&
                             (o.input_mode == InputMode::kThreeShot ||
                              (o.files.size() == 1 &&
                               (o.input_mode == InputMode::kRaw || o.input_mode == InputMode::kLinearDng)));
  if (scan.has_roi) {
    std::copy(scan.roi, scan.roi + 4, crop);
    crop_source = !o.roi_auto ? "given" : scan.frame_det.conf < kLowFrameConfidence ? "whole image (--roi auto found "
                                                                                      "no frame)"
                                                                                    : "detected";
  } else if (inset_applies) {
    std::copy(scan.inset, scan.inset + 4, crop);
    crop_source = "the RAW's inset crop";
  }
  crop[2] = std::min(crop[2], scan.orig_w - crop[0]);
  crop[3] = std::min(crop[3], scan.orig_h - crop[1]);
  u["crop"] = {{"region", {crop[0], crop[1], crop[2], crop[3]}}, {"source", crop_source}};
  log_info("  Crop: x %d y %d, %dx%d sensor pixels, %s\n", crop[0], crop[1], crop[2], crop[3], crop_source.c_str());

  if (!s.has_crosstalk) {
    const char* why = s.white_light ? "not applicable (white-light decode to linear Rec.2020)"
                                    : "none (no TriLED bundle and no -r, -g or -b)";
    u["crosstalk"] = {{"matrix", nullptr}, {"rows", nullptr}, {"off", why}};
    log_info("  Crosstalk correction: %s\n", why);
  } else {
    double m[9];
    const std::vector<float>* rows[3] = {&s.r_coeff, &s.g_coeff, &s.b_coeff};
    for (int i = 0; i < 9; ++i) m[i] = s.is_bundle ? bundle.crosstalk_matrix_d[i] : (double)(*rows[i / 3])[i % 3];
    ordered_json mj = ordered_json::array(), rj = ordered_json::array();
    for (int i = 0; i < 9; ++i) mj.push_back(m[i]);
    for (int r = 0; r < 3; ++r) rj.push_back(s.crosstalk_row_source[r]);
    std::string off = utf8_replaced(s.crosstalk_off);   // it can name the scan's camera
    if (off.empty() && o.input_mode == InputMode::kThreeShot && s.is_bundle)
      off = "three captures, one per light, have no crosstalk between the lights";
    u["crosstalk"] = {{"matrix", mj}, {"rows", rj}, {"off", off.empty() ? ordered_json(nullptr) : ordered_json(off)}};
    const std::string* src = s.crosstalk_row_source;
    std::string from;
    if (src[0] == src[1] && src[1] == src[2]) {
      from = src[0] == "bundle" ? "the bundle's" : src[0] == "given" ? "given (-r, -g, -b)" : "the identity";
    } else {
      from = "R " + src[0] + ", G " + src[1] + ", B " + src[2];
    }
    if (!off.empty()) from += (s.crosstalk_off.empty() ? ": " : "; the bundle's is off: ") + off;
    log_info("  Crosstalk correction: %s\n    [%.9g %.9g %.9g; %.9g %.9g %.9g; %.9g %.9g %.9g]\n",
             control_escaped(from).c_str(), m[0],
             m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8]);
  }

  if (!s.is_bundle) {
    u["film_base"] = nullptr;
    log_info("  Film base: none (no profile bundle)\n");
  } else {
    const bool found = scan.film_base.found;
    const double* fb = found ? scan.film_base.rgb : bundle.film_base_avg_d;
    const std::string src = found ? scan.film_base.source : "bundle";
    u["film_base"] = {{"rgb", {fb[0], fb[1], fb[2]}}, {"source", src}};
    log_info("  Film base: R=%.1f G=%.1f B=%.1f (%s%s)\n", fb[0], fb[1], fb[2], src.c_str(),
             found ? "" : ", at the bundle's own exposure");
  }

  ordered_json bracket = nullptr, print = nullptr;
  const bool has_target = s.is_bundle && c.bundle_target_idx >= 0 && c.bundle_target_idx < (int)bundle.targets.size();
  if (!s.has_profile) {
    log_info("  Profile: none\n");
  } else if (!s.is_bundle) {
    const std::string icc = utf8_replaced(s.film_prof_arg);
    bracket = {{"icc", icc}};
    log_info("  ICC profile: %s\n", control_escaped(icc).c_str());
  } else if (s.density) {
    log_info("  Bracket ICC: none (a density output, -P %s, through the bundle's density matrix)\n",
             control_escaped(utf8_replaced(o.colorspace)).c_str());
    if (!o.print.material.empty()) {
      const std::string material = utf8_replaced(o.print.material);
      print = {{"clf", material}};
      log_info("  Print: a CLF for %s\n", control_escaped(material).c_str());
    }
  } else if (has_target) {
    const BundleTarget& t = bundle.targets[c.bundle_target_idx];
    const std::string file = t.icc_file.empty() ? "inline in the bundle" : t.icc_file;
    if (s.print_id.empty()) {
      bracket = {{"target", t.name}, {"icc", file}};
      log_info("  Bracket: %s, ICC %s\n", control_escaped(t.name).c_str(), control_escaped(file).c_str());
    } else {
      bracket = {{"target", t.name}, {"icc", nullptr}};
      log_info("  Bracket: %s (the print's; its chart ICC %s is not used)\n", control_escaped(t.name).c_str(),
               control_escaped(file).c_str());
    }
  }
  if (!s.print_id.empty() && !s.density) {
    // The print ICC is computed here from the material given as a file, else from the built-in file its kind names
    // (PrintProfile::computed_from).
    const std::string id = utf8_replaced(s.print_id);
    const std::string file = utf8_replaced(s.print.computed_from);
    print = {{"id", id}, {"computed_from", file}};
    log_info("  Print ICC: %s (%s), computed by neg_process from %s\n", control_escaped(id).c_str(),
             control_escaped(utf8_replaced(s.print_name)).c_str(), control_escaped(file).c_str());
  }
  u["bracket"] = bracket;
  u["print"] = print;
  return u;
}

// The search's shadow alternative (ParamSearchResult::shadow) and the choice (solve): each screened bracket's
// shares in the clip pass, the bracket it chose and why there was none, and the two candidates' shares on the tone
// stage's clip check sample.
nlohmann::ordered_json shadow_alternative_json(const ShadowAlternative& sa, const ShadowChoice& ch) {
  nlohmann::ordered_json j, rows = nlohmann::ordered_json::array();
  for (const ShadowBracketRow& r : sa.rows)
    rows.push_back({{"target_idx", r.target_idx}, {"white_pct", (double)(r.white)},
                    {"black_pct", (double)(r.black)}});
  j["clip_pass"] = rows;
  j["result_white_pct"] = (double)(sa.result_white);
  j["result_black_pct"] = (double)(sa.result_black);
  j["bracket"] = sa.picked >= 0 ? nlohmann::ordered_json(sa.picked) : nlohmann::ordered_json(nullptr);
  j["none"] = sa.none ? nlohmann::ordered_json(sa.none) : nlohmann::ordered_json(nullptr);
  j["chosen_within_allowance"] = sa.chosen_within_allowance;
  if (sa.result) {
    const ParamSearchResult& b = *sa.result;
    j["alternative"] = {{"target_idx", b.target_idx}, {"e", (double)(b.params.e)}, {"g", (double)(b.params.g)},
                        {"b", (double)(b.params.b)}, {"residual", (double)(b.residual)},
                        {"reused_tournament_run", sa.reused_run}};
    auto shares = [](const double* v) {
      return nlohmann::ordered_json{{"white_before", (double)(v[0])}, {"black_before", (double)(v[1])},
                                    {"white_after", (double)(v[2])}, {"black_after", (double)(v[3])}};
    };
    j["checked"] = ch.checked;
    if (ch.checked) {
      j["result_sample"] = shares(ch.result);
      j["alternative_sample"] = shares(ch.alternative);
    } else {
      j["not_checked"] = ch.not_checked ? nlohmann::ordered_json(ch.not_checked) : nlohmann::ordered_json(nullptr);
    }
    j["kept"] = ch.kept_alternative ? "alternative" : "result";
  }
  j["inferences"] = sa.inferences;
  j["time_ms"] = {{"search_step", (double)(sa.ms)}, {"stages", (double)(ch.stages_ms)},
                  {"check", (double)(ch.check_ms)}};
  return j;
}

// The inputs: each file with its size and CRC-32, the option files, the camera and its exposure; and what the
// conversion used (inputs, used).
static void put_inputs(ordered_json& j, const Sidecar& sc) {
  std::string camera = "Unknown";
  if (sc.proc) {
    const std::string make = sc.proc->imgdata.idata.make;
    const std::string model = sc.proc->imgdata.idata.model;
    if (!make.empty() && !model.empty()) camera = model.find(make) == 0 ? model : make + " " + model;
    else if (!model.empty()) camera = model;
    else if (!make.empty()) camera = make;
  }
  // Each input's size and CRC-32, so a later run reusing this sidecar (the knobs) can tell the same file from another
  // saved under the same name, also when the file was copied or downloaded again in between (a new modification time).
  ordered_json stats = ordered_json::array();
  for (size_t i = 0; i < sc.files.size(); ++i) {
    FileFingerprint fp;
    if (sc.file_fingerprints && i < sc.file_fingerprints->size() && (*sc.file_fingerprints)[i].ok) {
      fp = (*sc.file_fingerprints)[i];  // hashed once already, by the sidecar loader
    } else {
      fp.ok = file_fingerprint(sc.files[i], fp.size, fp.crc);
    }
    stats.push_back(fp.ok ? ordered_json({{"size", fp.size}, {"crc32", fp.crc}}) : ordered_json(nullptr));
  }
  j["inputs"] = {{"raw_files", sc.files},
                 {"raw_file_stats", stats},
                 {"option_files", option_files_json(sc.argc, sc.argv, sc.files, sc.output_path, sc.bundle_files)},
                 {"camera", camera},
                 {"iso", sc.proc ? num(sc.proc->imgdata.other.iso_speed) : ordered_json(0)},
                 {"shutter", sc.proc ? num(sc.proc->imgdata.other.shutter) : ordered_json(0)}};
  // What the conversion used, as its log's block says it (conversion_used in pipeline.cc).
  j["used"] = sc.used_json.empty() ? ordered_json(nullptr) : ordered_json::parse(sc.used_json, nullptr, false);
}

// The frame: the sensor, the region and the orientation (geometry), and the frame detector's record.
static void put_geometry(ordered_json& j, const Sidecar& sc) {
  ordered_json geom;
  geom["sensor_size"] = {sc.orig_w, sc.orig_h};
  geom["half_size"] = sc.half_size;
  geom["roi_source"] = sc.roi_source;
  geom["roi"] = sc.has_roi ? ordered_json({sc.roi[0], sc.roi[1], sc.roi[2], sc.roi[3]}) : ordered_json(nullptr);
  geom["rot_cw"] = sc.rot_cw;
  geom["hflip"] = sc.hflip;
  geom["vflip"] = sc.vflip;
  geom["output_size"] = {sc.out_w, sc.out_h};
  j["geometry"] = geom;

  j["frame_detection"] = sc.frame_det ? frame_detection_json(*sc.frame_det) : ordered_json(nullptr);
}

// The film base: where it came from, what was read from the scan or a capture, the print floor and the
// white-light balance gains (film_base).
static void put_film_base(ordered_json& j, const Sidecar& sc) {
  ordered_json fb;
  fb["source"] = sc.film_base_source;
  fb["applied"] = sc.film_base_applied;
  const negicc::FilmBaseDetection* d = sc.film_base_detection;
  // A base given by a capture is taken from this record by a later run (--film_base auto), so it is written with the
  // digits that give its doubles back; a base read from the scan keeps the ten digits it has always had.
  const bool given_base = sc.film_base_source == "capture" || sc.film_base_source == "sidecar";
  const char* base_fmt = given_base ? "%.17g" : "%.10g";
  auto num3 = [base_fmt](const double* v) {
    return ordered_json{num(v[0], base_fmt), num(v[1], base_fmt), num(v[2], base_fmt)};
  };
  if (sc.film_base_source == "none") {
    fb["film_base_rgb"] = nullptr;
  } else if (d && d->found) {
    fb["film_base_rgb"] = num3(d->rgb);
  } else {
    fb["film_base_rgb"] = sc.film_base_rgb;
  }
  // Read from the scan (the film base detector part of negicc_core.h): the base in the half-size decode's units, the
  // rebate patch sampled and the frame detector's record.
  const bool rebate = d && d->found && d->source == "rebate";
  fb["decode_rgb"] = d && d->found ? num3(d->decode_rgb) : ordered_json(nullptr);
  fb["box"] = rebate ? ordered_json{d->box[0], d->box[1], d->box[2], d->box[3]} : ordered_json(nullptr);
  fb["std_density"] = rebate ? num(d->std_d, "%.6g") : ordered_json(nullptr);
  if (d && d->has_detector) {
    ordered_json det;
    det["reason"] = d->reason;
    det["frame_conf"] = num(d->frame_conf, "%.3f");
    det["light_clipped"] = d->light_clipped;
    det["thinnest_over_patch_stops"] =
        d->has_outshone ? num(d->thinnest_over_patch_stops, "%.4f") : ordered_json(nullptr);
    fb["detector"] = det;
  } else {
    fb["detector"] = nullptr;
  }
  if (!sc.film_base_capture_json.empty()) {
    fb["capture"] = ordered_json::parse(sc.film_base_capture_json, nullptr, false);
  }
  // A print on a base that is not a capture: film_base_rgb is the base raised to be no darker than the picture's
  // thinnest film (raise_base_to_print_floor, with print_floor_factor's factor); the base as found and the factor.
  if (sc.print_floor_applied) {
    fb["print_floor"] = {{"units", "the conversion's film base space at the scan's exposure (a bundle's base is "
                                    "scaled to it; film_base_rgb is the bundle's at its own exposure when nothing was "
                                    "raised)"},
                         {"found_source", sc.print_floor_found_source},
                         {"found_rgb", {num(sc.print_floor_found_rgb[0], "%.10g"),
                                        num(sc.print_floor_found_rgb[1], "%.10g"),
                                        num(sc.print_floor_found_rgb[2], "%.10g")}},
                         {"factor", num(sc.print_floor_k, "%.6g")},
                         {"frame", sc.print_floor_frame},
                         {"frame_conf", sc.print_floor_frame_conf < 0.0f ? ordered_json(nullptr)
                                                                         : num(sc.print_floor_frame_conf, "%.4g")}};
  }
  fb["profile_film_base_rgb"] = sc.profile_film_base_rgb;
  // The gains the white-light decode put on the camera channels to balance them on the film base (load_raw);
  // film_base_rgb and decode_rgb are read after them. Nine significant digits, which a single-precision gain
  // round-trips through: with six decimals a replay from the sidecar (the companion application's) balanced the
  // mosaic with other gains.
  const float* k = sc.balance_gains;
  fb["balance_gains"] =
      k ? ordered_json{num(k[0], "%.9g"), num(k[1], "%.9g"), num(k[2], "%.9g")} : ordered_json(nullptr);
  j["film_base"] = fb;
}

// The film profile: a bundle's bracket and, with --print, the print material and its search (profile).
static void put_profile(ordered_json& j, const Sidecar& sc) {
  if (sc.profile_path.empty()) {
    j["profile"] = nullptr;
  } else if (sc.is_bundle) {
    j["profile"] = {{"path", sc.profile_path}, {"type", "bundle"}, {"bundle_target", sc.bundle_target_name},
                    {"input_space", to_string(sc.input_space)}};
    // --print: the brackets were rendered through a print material's print ICC (the print part of negicc.h), not the
    // chart's.
    if (!sc.print_id.empty()) {
      j["profile"]["print"] = {{"id", sc.print_id}, {"name", sc.print_name},
                               {"curves", "computed at the print's mid grey A (a) from the bundle's "
                                          "grey_balance_curves, with the gains g and b after the knee"}};
      // A spektrafilm print profile given by its path: which file, and its content, so the replay can be checked
      // against it.
      if (!sc.print_file.empty()) {
        j["profile"]["print"]["file"] = sc.print_file;
        j["profile"]["print"]["file_sha256"] = sc.print_file_sha256;
      }
      // The print's white, its mid grey A and the bracket's own, and its search (pipeline.cc:
      // search_print_continuous).
      j["profile"]["print"]["white"] = "paper";   // media-relative: the paper's base at the display's white
      j["profile"]["print"]["paper_white_xyz"] = {num(sc.print_paper_xyz[0], "%.6g"),
                                                  num(sc.print_paper_xyz[1], "%.6g"),
                                                  num(sc.print_paper_xyz[2], "%.6g")};
      j["profile"]["print"]["a"] = num(sc.print_a, "%.17g");
      // Its settings: every key of its kind, defaults included (print_settings_record).
      j["profile"]["print"]["settings"] = ordered_json::parse(sc.print_settings, nullptr, false);
      // The correction that holds the print's greys neutral (print_neutral): in effect, or why not; none on a table
      // material, whose greys are its own.
      j["profile"]["print"]["neutral_greys"] =
          sc.print_greys_own ? std::string("the material's own")
          : sc.print_greys_not_held.empty() ? std::string("held") : "not held: " + sc.print_greys_not_held;
      if (std::isfinite(sc.print_bracket_a_mid))
        j["profile"]["print"]["bracket_a_mid"] = num(sc.print_bracket_a_mid, "%.17g");
      // The brackets' tilt (grey_relative.b) at that A, linear in A between brackets.
      if (std::isfinite(sc.print_tilt[0]))
        j["profile"]["print"]["tilt"] = {num(sc.print_tilt[0], "%.9g"), num(sc.print_tilt[1], "%.9g"),
                                         num(sc.print_tilt[2], "%.9g")};
      if (sc.print_searched) {
        auto three = [&](const float* v, double scale) {
          return ordered_json{num(scale * v[0], "%.4g"), num(scale * v[1], "%.4g"), num(scale * v[2], "%.4g")};
        };
        j["profile"]["print"]["search"] = {
            {"a0", num(sc.print_a0, "%.9g")},
            {"target_L", num(sc.print_target_l, "%.6g")},
            {"steps", sc.print_steps},
            {"converged", sc.print_converged},
            {"stopped_by", sc.print_stopped_by},
            {"above_knee_pct", num(100.0 * sc.print_above_knee, "%.4g")},
            {"base_factor", num(sc.print_floor_applied ? sc.print_floor_k : 1.0f, "%.6g")},
            {"past_knee_pct", three(sc.print_past_knee, 100.0)},
            {"past_cut_pct", three(sc.print_past_cut, 100.0)},
            {"above_white_pct", three(sc.print_above_white, 100.0)},
            {"at_white_pct", three(sc.print_at_white, 100.0)},
            {"a0_at_range_end", sc.print_a0_at_end},
            {"last_move", three(sc.print_last_move, 1.0)}};
        if (sc.print_gains_held) j["profile"]["print"]["search"]["gains"] = kPrintGainsHeld;
      } else if (!sc.cached_print_search_json_str.empty()) {
        // A run that reused <output>.json (the knobs) starts from that run's A (knobs.base.a): its search's record
        // carries over.
        j["profile"]["print"]["search"] = ordered_json::parse(sc.cached_print_search_json_str);
      }
    }
  } else {
    j["profile"] = {{"path", sc.profile_path}, {"type", "icc"}, {"bundle_target", nullptr}};
  }
}

// The merged matrix, the exposure and gains, and which of them were held (matrix).
static void put_matrix(ordered_json& j, const Sidecar& sc) {
  ordered_json merged = ordered_json::array();
  for (int i = 0; i < 9; ++i) merged.push_back(num(sc.merged_matrix[i], "%.9g"));
  j["matrix"] = {{"merged", merged},
                 {"exposure_comp", num(sc.exposure_comp, "%.9g")},
                 {"gain_g", num(sc.gain_g, "%.9g")},
                 {"gain_b", num(sc.gain_b, "%.9g")},
                 {"pins", {{"e", (sc.pin_mask & PIN_E) != 0}, {"g", (sc.pin_mask & PIN_G) != 0},
                           {"b", (sc.pin_mask & PIN_B) != 0}}}};
}

// The command line that renders the same pixels again from the recorded values (cli_equivalent).
static void put_cli_equivalent(ordered_json& j, const Sidecar& sc) {
  // The values -E, --gain_g and --gain_b take: the station's with a bundle, else the absolute ones.
  const float* egb = sc.station_params;
  const float abs_egb[3] = {sc.exposure_comp, sc.gain_g, sc.gain_b};
  if (!egb) egb = abs_egb;
  std::vector<std::string> cli = {"-E", num_str(egb[0], "%.9g"), "--gain_g", num_str(egb[1], "%.9g"), "--gain_b",
                                  num_str(egb[2], "%.9g")};
  if (sc.has_roi) {
    cli.push_back("--roi");
    for (int v : {sc.roi[0], sc.roi[1], sc.roi[2], sc.roi[3], sc.rot_cw, sc.hflip ? 1 : 0, sc.vflip ? 1 : 0})
      cli.push_back(std::to_string(v));
  }
  if (sc.is_bundle && sc.bundle_target_idx >= 0)
    cli.insert(cli.end(), {"--target", std::to_string(sc.bundle_target_idx)});
  if (sc.input_curves && (sc.cli_input_curves ? *sc.cli_input_curves : *sc.input_curves).active()) {
    // Replays the combined profile without fitting (the curves need -P, as when they were fitted), at the E, g and b
    // above: after the knobs, the curves re-anchored there.
    // The value leads with "ref:" and the refs (always positive): the older order led with aG, and a negative aG
    // made the value start with '-', which the parser rejects as an unknown option, so the line did not replay.
    // No curves (the fit fell back): nothing to replay, and the given values alone render the same pixels.
    const negicc::InputCurves& c = sc.cli_input_curves ? *sc.cli_input_curves : *sc.input_curves;
    cli.push_back("--fit_curves");
    std::string v8 = "ref:";
    for (float v : {c.ref[0], c.ref[1], c.u_med[0], c.u_med[1], c.a[0], c.k[0], c.a[1], c.k[1]})
      v8 += (v8.size() > 4 ? "," : "") + num_str(v, "%.9g");
    if (c.hold) v8 += "," + num_str(c.u_lo[0], "%.9g") + "," + num_str(c.u_lo[1], "%.9g");  // held below u_lo
    cli.push_back(v8);
  }
  if (sc.tone_curve && sc.tone_applied) {
    const ToneCurve& q = *sc.tone_curve;
    std::string v = "curve:";
    for (double x : {q.black, q.white, q.gamma, q.contrast})
      v += (v.size() > 6 ? "," : "") + num_str(x, "%.17g");
    cli.insert(cli.end(), {"--tone_stage", v});
  } else if (sc.tone_moved_nothing) {
    cli.insert(cli.end(), {"--tone_stage", "off"});  // the plan applied no curve: the same pixels without the stage
  }
  // A bundle conversion: the given values render these pixels on the replay, so each stage that runs after given values
  // and recorded nothing is turned off there, each on its own: --fit_curves off on white light (the fit's light) where
  // no curves are recorded, and --tone_stage off where no tone curve is recorded (nor already turned off above).
  if (sc.is_bundle && cli.size() >= 2) {
    if (sc.input_space == InputSpace::kRec2020Linear &&
        std::find(cli.begin(), cli.end(), "--fit_curves") == cli.end())
      cli.insert(cli.end(), {"--fit_curves", "off"});
    if (std::find(cli.begin(), cli.end(), "--tone_stage") == cli.end()) cli.insert(cli.end(), {"--tone_stage", "off"});
  }
  // A print is made by its own search (no given values with --print): its replay is the frame, the print and the knobs
  // if any, and re-running it re-runs the search (deterministic, with --dino, --dino_iters and --dino_backend when
  // given: the last keeps the passes where they ran), then the same knobs on its result.
  if (!sc.print_id.empty() && sc.density_json.empty()) {
    cli.clear();
    if (sc.has_roi) {
      cli.push_back("--roi");
      for (int v : {sc.roi[0], sc.roi[1], sc.roi[2], sc.roi[3], sc.rot_cw, sc.hflip ? 1 : 0, sc.vflip ? 1 : 0})
        cli.push_back(std::to_string(v));
    }
    if (!sc.dino_arg.empty()) cli.insert(cli.end(), {"--dino", sc.dino_arg});
    if (sc.dino_iters_given) cli.insert(cli.end(), {"--dino_iters", std::to_string(sc.dino_iters)});
    if (!sc.dino_backend_arg.empty()) cli.insert(cli.end(), {"--dino_backend", sc.dino_backend_arg});
    if (sc.has_knobs) {
      if (sc.brightness != 0.0f) cli.insert(cli.end(), {"--brightness", num_str(sc.brightness, "%.9g")});
      if (sc.tint != 0.0f) cli.insert(cli.end(), {"--tint", num_str(sc.tint, "%.9g")});
      if (sc.warmth != 0.0f) cli.insert(cli.end(), {"--warmth", num_str(sc.warmth, "%.9g")});
    }
  }
  // A print: the replay renders it too, the material as given (a built-in id or a path) with its settings that are
  // not their defaults (print_settings_value).
  if (!sc.print_id.empty()) cli.insert(cli.end(), {"--print", sc.print_value});
  // A density output takes no exposure, gains or bracket: its replay is the frame, --fit_curves off when a white-light
  // run without --print turned the fit off (for its suggested balance), and the --print value and any knobs on its CLF
  // as given: with --print the base not a capture is raised to the picture's thinnest film
  // (raise_base_to_print_floor) and the densities are written against it, so the replay needs --print to write the
  // same file and its CLFs.
  if (!sc.density_json.empty()) {
    cli.clear();
    if (sc.has_roi) {
      cli.push_back("--roi");
      for (int v : {sc.roi[0], sc.roi[1], sc.roi[2], sc.roi[3], sc.rot_cw, sc.hflip ? 1 : 0, sc.vflip ? 1 : 0})
        cli.push_back(std::to_string(v));
    }
    if (sc.density_fit_off) cli.insert(cli.end(), {"--fit_curves", "off"});
    // The search's model, iterations and backend, as on a print: the recorded balance and each print's search depend
    // on them.
    if (!sc.dino_arg.empty()) cli.insert(cli.end(), {"--dino", sc.dino_arg});
    if (sc.dino_iters_given) cli.insert(cli.end(), {"--dino_iters", std::to_string(sc.dino_iters)});
    if (!sc.dino_backend_arg.empty()) cli.insert(cli.end(), {"--dino_backend", sc.dino_backend_arg});
    if (!sc.print_value.empty()) {
      cli.insert(cli.end(), {"--print", sc.print_value});
      if (sc.brightness != 0.0f) cli.insert(cli.end(), {"--brightness", num_str(sc.brightness, "%.9g")});
      if (sc.tint != 0.0f) cli.insert(cli.end(), {"--tint", num_str(sc.tint, "%.9g")});
      if (sc.warmth != 0.0f) cli.insert(cli.end(), {"--warmth", num_str(sc.warmth, "%.9g")});
    }
  }
  // The format the film base's frame detection looked for, given or --roi auto's default (35mm): an explicit --roi
  // without it looks for every format, which may place the base's patch elsewhere. None when the base's detection
  // looked for every format (the CFA path's, which runs again for the base), as its replay does.
  if (!sc.film_format.empty()) cli.insert(cli.end(), {"--film_format", sc.film_format});
  j["cli_equivalent"] = cli;
}

// The search's records: Auto or the single-bracket solver, the models, the intent field and the input curves
// (a run that reuses <output>.json keeps the previous run's).
static void put_search_records(ordered_json& j, const Sidecar& sc) {
  // auto: the conversion parameter search (the parameter search part of negicc.h)
  if (!sc.cached_auto_json_str.empty()) {
    j["auto"] = ordered_json::parse(sc.cached_auto_json_str);
  } else {
    j["auto"] = sc.auto_res ? auto_json(*sc.auto_res, sc.auto_frame_half, sc) : ordered_json(nullptr);
  }
  if (!sc.cached_dino_json_str.empty()) {
    j["dino"] = ordered_json::parse(sc.cached_dino_json_str);
  } else {
    j["dino"] = sc.dino ? dino_json(*sc.dino, sc) : ordered_json(nullptr);
  }
  // The intent field Auto converted against; a run that reuses <output>.json (the knobs) keeps the previous run's.
  // The models: what --dino replaced, or the built-in ones.
  if (!sc.cached_heads_json_str.empty()) {
    j["heads"] = ordered_json::parse(sc.cached_heads_json_str);
  } else {
    ordered_json h;
    const char* names[3] = {"intent", "neutral", "tone"};
    for (int i = 0; i < 3; ++i) {
      if (sc.head_path[i].empty()) {
        h[names[i]] = nullptr;
        continue;
      }
      char crc[16];
      std::snprintf(crc, sizeof(crc), "%08x", sc.head_fp[i].crc);
      h[names[i]] = {{"path", sc.head_path[i]},
                     {"bytes", sc.head_fp[i].ok ? ordered_json(sc.head_fp[i].size) : ordered_json(nullptr)},
                     {"crc32", sc.head_fp[i].ok ? ordered_json(crc) : ordered_json(nullptr)}};
    }
    j["heads"] = h;
  }
  if (!sc.cached_intent_field_json_str.empty())
    j["intent_field"] = ordered_json::parse(sc.cached_intent_field_json_str);
  else if (sc.auto_res)
    j["intent_field"] = intent_field_json(sc.auto_res->intent_mu, sc.auto_res->intent_sigma,
                                          sc.auto_res->intent_grid_w, sc.auto_res->intent_grid_h,
                                          sc.auto_res->target_idx, "auto", ParamSearchOptions{}.crop_ratio, sc);
  else if (sc.dino)
    j["intent_field"] = intent_field_json(sc.dino->best_mu, sc.dino->best_sigma, sc.dino->grid_w, sc.dino->grid_h,
                                          sc.bundle_target_idx, "dino", 1.0f, sc);
  else
    j["intent_field"] = nullptr;

  if (!sc.cached_input_curves_json_str.empty())
    j["input_curves"] = ordered_json::parse(sc.cached_input_curves_json_str);
  else
    j["input_curves"] = sc.input_curves ? input_curves_json(sc) : ordered_json(nullptr);
}

// --brightness, --tint and --warmth and what they moved (knobs).
static void put_knobs(ordered_json& j, const Sidecar& sc) {
  if (sc.has_knobs) {
    j["knobs"] = {
        {"brightness", num(sc.brightness, "%.6g")},
        {"tint", num(sc.tint, "%.6g")},
        {"warmth", num(sc.warmth, "%.6g")},
        {"limited", sc.knob_res.limited},
        {"base", std::isfinite(sc.knob_base_a)
                     ? ordered_json{{"e", num(sc.knob_base[0], "%.9g")}, {"g", num(sc.knob_base[1], "%.9g")},
                                    {"b", num(sc.knob_base[2], "%.9g")}, {"a", num(sc.knob_base_a, "%.17g")}}
                     : ordered_json{{"e", num(sc.knob_base[0], "%.9g")}, {"g", num(sc.knob_base[1], "%.9g")},
                                    {"b", num(sc.knob_base[2], "%.9g")}}},
        {"egb", {{"e", num(sc.knob_res.e, "%.9g")},
                 {"g", num(sc.knob_res.g, "%.9g")},
                 {"b", num(sc.knob_res.b, "%.9g")}}},
        {"grey_point", {num(sc.knob_res.grey_lab[0], "%.4f"),
                        num(sc.knob_res.grey_lab[1], "%.4f"),
                        num(sc.knob_res.grey_lab[2], "%.4f")}},
    };
  } else {
    j["knobs"] = nullptr;
  }
}

// The knee and the shoulder (tone), and the tone stage's plan or replayed curve (tone_stage).
static void put_tone(ordered_json& j, const Sidecar& sc) {
  const ShoulderInfo& sh = sc.shoulder;
  j["tone"] = {{"knee", num(sc.knee, "%.9g")},
               {"shoulder", num(sh.x_hi, "%.9g")},
               {"shoulder_source", sh.source},
               {"shoulder_q995", sh.has_q995 ? num(sh.q995) : ordered_json(nullptr)},
               {"shoulder_knee", sh.has_knee ? num(sh.knee) : ordered_json(nullptr)}};

  // The tone stage: the heads' predictions, the final render's descriptors before it, the targets, the
  // curve, and the clipping before (the clip check's sample) and after (the whole export).
  auto clip_json = [&]() {
    if (!(sc.tone_applied || sc.tone_moved_nothing) || !sc.tone_clip) return ordered_json(nullptr);
    const ToneClip& k = *sc.tone_clip;
    return ordered_json{{"white_before", num(k.white_before, "%.6f")}, {"white_after", num(k.white_after, "%.6f")},
                        {"black_before", num(k.black_before, "%.6f")}, {"black_after", num(k.black_after, "%.6f")}};
  };
  if (sc.tone_stage_plan) {
    auto n9 = [](double v) { return num(v, "%.9g"); };
    const ToneStagePlan& tp = *sc.tone_stage_plan;
    if (tp.planned && sc.tone_plan) {
      const TonePlanCurve& pl = *sc.tone_plan;
      ordered_json pred, pred_sd;
      for (int t = 0; t < ToneHead::kTargets; ++t) {
        pred[ToneHead::target_name(t)] = n9((float)tp.pred_mean[t]);
        pred_sd[ToneHead::target_name(t)] = n9((float)tp.pred_sd[t]);
      }
      auto desc = [&](const ToneDescriptors& d) {
        return ordered_json{{"L2", n9((float)d.L2)},   {"L10", n9((float)d.L10)}, {"L25", n9((float)d.L25)},
                            {"L50", n9((float)d.L50)}, {"L75", n9((float)d.L75)}, {"L90", n9((float)d.L90)},
                            {"L98", n9((float)d.L98)}, {"R9010", n9((float)d.range())}};
      };
      // As applied (capped on the final image), else as planned.
      const ToneTargets& tt = sc.tone_targets ? *sc.tone_targets : pl.targets;
      const ToneCurve& tc = sc.tone_applied && sc.tone_curve ? *sc.tone_curve : pl.curve;
      j["tone_stage"] = {
          {"applied", sc.tone_applied},
          {"source", "plan"},
          {"features", tp.features},
          {"predicted", pred},
          {"predicted_sd", pred_sd},
          {"render", desc(pl.render)},
          {"targets", {{"L2", n9((float)tt.L2)}, {"L50", n9((float)tt.L50)}, {"L98", n9((float)tt.L98)},
                       {"R9010", n9((float)tt.range)}}},
          // The share of the highlight and range moves kept, and of the shadow move: 1, or less where they would clip
          // the final image.
          {"moves", {{"shadow", n9((float)kToneShadowMove)}, {"highlight", n9((float)kToneHighlightMove)},
                     {"range", n9((float)kToneRangeMove)}, {"highlight_share", n9(sc.tone_share)},
                     {"shadow_share", n9(sc.tone_shadow_share)}}},
          // Where no share held both ends, the rule that chose the curve (--tone_stage); null where one held.
          {"fallback", sc.tone_fallback ? ordered_json(sc.tone_fallback) : ordered_json(nullptr)},
          // In full (17 digits): the curve the image went through, exactly; null where the shares moved nothing.
          {"curve", sc.tone_moved_nothing ? ordered_json(nullptr) : tone_curve_json(tc)},
          {"clip", clip_json()}};
    } else {
      j["tone_stage"] = {{"applied", false}, {"skipped", tp.skipped ? tp.skipped : ""}};
    }
  } else if (const ToneCurve* q = sc.tone_curve) {
    // A replayed curve (a previous run's, or given): the curve and the clipping on this image.
    j["tone_stage"] = {
        {"applied", sc.tone_applied},
        {"source", "replay"},
        {"curve", tone_curve_json(*q)},
        {"clip", clip_json()}};
  } else {
    j["tone_stage"] = nullptr;
  }
}

// What a replay rendered from, and the output: its path, encoding and bit depth, and a density output's record
// (replay, output, density).
static void put_output(ordered_json& j, const Sidecar& sc) {
  // What a replay rendered from recorded values (null when nothing was replayed).
  if (!sc.replay_source.empty()) {
    j["replay"] = {{"source", sc.replay_source},
                   {"tone_curve", sc.tone_curve ? ordered_json(sc.tone_applied ? "applied" : "not applied")
                                                : ordered_json(nullptr)}};
  } else {
    j["replay"] = nullptr;
  }

  // A density output (the print part of negicc.h): its record, and the file's bit depth (a DPX holds 10 bits).
  ordered_json density = sc.density_json.empty() ? ordered_json(nullptr)
                                                 : ordered_json::parse(sc.density_json, nullptr, false);
  const int out_bits = density.is_object() && density.contains("encoding") ? density["encoding"].value("bits", 16) : 16;
  j["output"] = {{"path", sc.output_path}, {"colorspace", sc.colorspace}, {"bits", out_bits}};
  if (density.is_object()) j["density"] = density;
}

// The times of the conversion's parts (timings_ms).
static void put_timings(ordered_json& j, const Sidecar& sc) {
  ordered_json t;
  t["raw_decode"] = num(sc.t_raw_decode_ms, "%.1f");
  t["frame_detection"] = sc.frame_det ? num(sc.t_frame_det_ms, "%.1f") : ordered_json(nullptr);
  // The bracket analysis outside Auto's time (the knobs, the roll-off); before, it counted as raw_decode.
  t["analysis"] = num(sc.t_analysis_ms, "%.1f");
  const bool has_cached_dino = !sc.cached_dino_json_str.empty();
  t["dino_views"] = sc.dino ? num(sc.dino->timing_views_ms, "%.1f")
                            : (has_cached_dino ? num(sc.cached_dino_views_ms, "%.1f") : ordered_json(nullptr));
  t["dino_render"] = sc.dino ? num(sc.dino->timing_render_ms, "%.1f")
                             : (has_cached_dino ? num(sc.cached_dino_render_ms, "%.1f") : ordered_json(nullptr));
  t["dino_inference"] = sc.dino ? num(sc.dino->timing_infer_ms, "%.1f")
                                : (has_cached_dino ? num(sc.cached_dino_infer_ms, "%.1f") : ordered_json(nullptr));
  t["dino_search"] = sc.dino ? num(sc.dino->timing_search_ms, "%.1f")
                             : (has_cached_dino ? num(sc.cached_dino_search_ms, "%.1f") : ordered_json(nullptr));
  t["full_conversion"] = num(sc.t_full_conversion_ms, "%.1f");
  t["tiff_write"] = num(sc.t_tiff_write_ms, "%.1f");
  j["timings_ms"] = t;
}

bool write_json_sidecar(const Sidecar& sc, const std::string& path) {
  ordered_json j;
  j["schema"] = "negicc.neg_process.sidecar/1";
  j["tool"] = {{"name", "neg_process"}, {"version", NEGICC_GIT_VERSION}};
  ordered_json argv = ordered_json::array();
  for (int i = 0; i < sc.argc; ++i) argv.push_back(sc.argv[i]);
  j["argv"] = argv;

  put_inputs(j, sc);
  put_geometry(j, sc);
  put_film_base(j, sc);
  put_profile(j, sc);
  put_matrix(j, sc);
  put_cli_equivalent(j, sc);
  put_search_records(j, sc);
  put_knobs(j, sc);
  put_tone(j, sc);
  put_output(j, sc);
  put_timings(j, sc);

  // path is the sidecar's staged temporary (OutputSet), renamed with the run's other outputs: a reader never sees a
  // partial sidecar.
  FILE* fp = fopen(path.c_str(), "w");
  if (!fp) {
    log_error("Cannot open sidecar file %s for writing\n", control_escaped(path).c_str());
    return false;
  }
  // Paths and arguments need not be UTF-8; invalid bytes are written as U+FFFD rather than failing.
  const std::string text = j.dump(2, ' ', false, ordered_json::error_handler_t::replace) + "\n";
  const bool write_ok = fwrite(text.data(), 1, text.size(), fp) == text.size();
  const bool close_ok = fclose(fp) == 0;
  if (!write_ok || !close_ok) {
    log_error("Failed to flush/close sidecar %s\n", control_escaped(path).c_str());
    return false;
  }
  return true;
}

static bool extract_cli_egb(const nlohmann::ordered_json& cli, float& e_out, float& g_out, float& b_out) {
  if (!cli.is_array()) return false;
  bool got_e = false, got_g = false, got_b = false;
  for (size_t i = 0; i + 1 < cli.size(); ++i) {
    if (!cli[i].is_string() || !cli[i + 1].is_string()) continue;
    const std::string flag = cli[i].get<std::string>();
    const std::string val_str = cli[i + 1].get<std::string>();
    char* end = nullptr;
    const float v = std::strtof(val_str.c_str(), &end);
    if (!end || *end != '\0' || !std::isfinite(v)) continue;
    if (flag == "-E" || flag == "--exposure_comp") {
      e_out = v;
      got_e = true;
      ++i;
    } else if (flag == "--gain_g") {
      g_out = v;
      got_g = true;
      ++i;
    } else if (flag == "--gain_b") {
      b_out = v;
      got_b = true;
      ++i;
    }
  }
  return got_e && got_g && got_b;
}

// Whether two argument tokens are the same number (1 and 1.0, 0.5 and .5): a finite number in full on both sides.
static bool same_number(const std::string& a, const std::string& b) {
  char* ea = nullptr;
  char* eb = nullptr;
  const double va = std::strtod(a.c_str(), &ea);
  const double vb = std::strtod(b.c_str(), &eb);
  return !a.empty() && !b.empty() && ea && *ea == '\0' && eb && *eb == '\0' && std::isfinite(va) &&
         std::isfinite(vb) && va == vb;
}

// Whether the token at i of result_args' list args is a value its option reads, whole, as one file, by that option's own
// rule: an input; the value of --film_profile or --flat; -P's unless it is a built-in space (srgb, srgb-g10,
// srgb-linear, prophoto) or a density measure; --film_base's unless it is auto or scan or ends in a region (:x,y,w,h);
// --dino's when it is one entry without a head before a colon. Not a flag, and not --print's value (a print is compared
// as a print, same_print_value) or any other option's: a file named like a word such as 645 or kodak_2383 is not what
// the option reads.
static bool value_is_one_file(const std::vector<std::string>& args, size_t i) {
  const std::string& v = args[i];
  size_t f = i;
  while (f > 0 && args[f].compare(0, 2, "--") != 0) --f;
  // The inputs follow "--"; before it, a token that starts with "--" is a flag and the others are its values.
  if (std::find(args.begin(), args.begin() + i, std::string("--")) != args.begin() + i) return true;
  if (f == i || args[f].compare(0, 2, "--") != 0) return false;
  const std::string& flag = args[f];
  if (flag == "--film_profile" || flag == "--flat") return true;
  if (flag == "--colorspace") {
    if (v == "srgb" || v == "srgb-g10" || v == "srgb-linear" || v == "prophoto") return false;
    for (int m = 0; m < kDensityMeasures; ++m)
      if (v == density_measure_name((DensityMeasure)m)) return false;
    return true;
  }
  if (flag == "--film_base") {
    if (v == "auto" || v == "scan") return false;
    // Numbers after the last colon are a region (or refused by the option), not part of the file's name.
    const size_t colon = v.rfind(':');
    return colon == std::string::npos || colon + 1 == v.size() ||
           v.find_first_not_of("0123456789,.-+ ", colon + 1) != std::string::npos;
  }
  if (flag == "--dino") {
    if (v.find(',') != std::string::npos) return false;
    const std::string head = v.substr(0, v.find(':'));
    return v.find(':') == std::string::npos || (head != "intent" && head != "neutral" && head != "tone");
  }
  return false;
}

// Whether the previous run (its sidecar's argv) was given the same arguments as this one, apart from the output and the
// knobs: the same normalised arguments (result_args), a number also matching the same number written otherwise (1 and
// 1.0), a value its option reads as one file the same existing file (value_is_one_file), and --print's value the same
// print however written (same_print_value). Any
// option that changes the result (the profile, the flat field, -r/-g/-b, -E, --target, the gains, --roi, --film_format,
// -P, --fit_curves, -q, --no_crop, --dino, --dino_iters ...) must therefore be the same. A sidecar without an argv
// array matches nothing.
static bool argv_matches_except_knobs(const nlohmann::ordered_json& argv_json, const Options& o, std::string& why) {
  if (!argv_json.is_array()) {
    why = "it records no argv";
    return false;
  }
  std::vector<std::string> prev, cur;
  for (const auto& a : argv_json) {
    if (!a.is_string()) {
      why = "its argv is not a list of strings";
      return false;
    }
    prev.push_back(a.get<std::string>());
  }
  // This run's arguments as the sidecar would record them (utf8_replaced), as the previous run's were.
  for (int i = 0; i < o.argc; ++i) cur.push_back(utf8_replaced(o.argv[i]));
  const std::vector<std::string> pa = result_args(prev), ca = result_args(cur);
  if (pa.size() != ca.size()) {
    why = "it was given other arguments";
    return false;
  }
  for (size_t i = 0; i < pa.size(); ++i) {
    if (pa[i] != ca[i] && !same_number(pa[i], ca[i]) &&
        !(value_is_one_file(pa, i) && value_is_one_file(ca, i) && is_regular_file(pa[i]) && is_regular_file(ca[i]) &&
          paths_match(pa[i], ca[i])) &&
        !(i > 0 && pa[i - 1] == "--print" && ca[i - 1] == "--print" && same_print_value(pa[i], ca[i]))) {
      why = "it was given " + pa[i] + " where this run has " + ca[i];
      return false;
    }
  }
  return true;
}

// A previous run's print, for a run that reuses its sidecar: profile.print's A and its search's record; a knob run's
// sidecar records the A before the knobs (knobs.base.a), which the reusing run starts from.
static void read_cached_print(const nlohmann::ordered_json& j, CachedSidecar& c) {
  const nlohmann::ordered_json none;
  const auto& prof = j.contains("profile") && j["profile"].is_object() ? j["profile"] : none;
  const auto& print = prof.is_object() && prof.contains("print") && prof["print"].is_object() ? prof["print"] : none;
  if (print.is_object() && print.contains("a") && print["a"].is_number()) {
    c.print_a = print["a"].get<double>();
    if (print.contains("search") && print["search"].is_object()) c.print_search_json_str = print["search"].dump();
  }
  const auto& knobs = j.contains("knobs") && j["knobs"].is_object() ? j["knobs"] : none;
  const auto& base = knobs.is_object() && knobs.contains("base") && knobs["base"].is_object() ? knobs["base"] : none;
  if (base.is_object() && base.contains("a") && base["a"].is_number()) c.print_a = base["a"].get<double>();
}

// Recorded G and B input curves (--fit_curves ref:..., or a previous run's sidecar) on the bracket profile pd they are
// composed into: the shape the fit holds every curve to (held at or below ref, monotonic and within max_dev_stops of
// the base TRC over the whole input table, curve_shape_ok). Numbers typed by hand, or edited, could step the table at
// ref, fold it over or move it arbitrarily far from the bracket's TRC; a fit's own numbers (written to 9 significant
// digits, which round-trip a float) pass. -1 when both pass, else the channel that does not (0 G, 1 B).
int recorded_curve_off_shape(const negicc::InputCurves& c, const ProfileData& pd) {
  const float dev = negicc::CurveFitOptions().max_dev_stops;
  for (int i = 0; i < 2; ++i) {
    if (!negicc::curve_shape_ok(c.a[i], c.k[i], c.u_med[i], c.ref[i], pd.in_trc_size[i + 1], dev, c.u_hold(i))) {
      return i;
    }
  }
  return -1;
}

// The checks and the reading of a previous run's sidecar j (try_load_cached_sidecar); false with why when it does not
// serve this conversion.
// The same build, arguments apart from the knobs, and where the search's passes ran.
static bool same_build(const nlohmann::ordered_json& j, const Options& o, std::string& why) {
  if (j.value("schema", "") != "negicc.neg_process.sidecar/1") return why = "it has another schema", false;
  // The same build: another neg_process may convert the same arguments differently.
  if (!j.contains("tool") || !j["tool"].is_object() ||
      j["tool"].value("version", "") != std::string(neg_process_version())) {
    return why = std::string("it was written by another neg_process build (this one is ") + neg_process_version() + ")",
           false;
  }
  if (!argv_matches_except_knobs(j.value("argv", nlohmann::ordered_json()), o, why)) return false;
  // --check_renderer checks the search's passes, so it runs them. A search's result depends on where its passes ran
  // (the GPU's and the CPU's differ in their last digits): the sidecar's must have run where this run's would.
  if (o.check_renderer) return why = "--check_renderer runs the search", false;
  if (j.contains("auto") && j["auto"].is_object()) {
    const std::string ran = j["auto"].value("renderer", std::string("cpu"));
    const bool ran_on_gpu = ran == "gpu";   // "cpu, compared with the gpu": the search read the CPU's passes
    if (ran_on_gpu != search_runs_on_gpu(o)) {
      return why = std::string("its search's passes ran on the ") + (ran_on_gpu ? "GPU" : "CPU") +
                   " and this run's run on the " + (ran_on_gpu ? "CPU" : "GPU"), false;
    }
  }
  return true;
}

// The same input files: names, sizes and CRC-32s.
static bool same_inputs(const nlohmann::ordered_json& j, const Options& o, Setup& s, std::string& why) {
  if (!j.contains("inputs") || !j["inputs"].is_object() || !j["inputs"].contains("raw_files") ||
      !j["inputs"]["raw_files"].is_array()) {
    return why = "it records no inputs", false;
  }
  const auto& raw_files = j["inputs"]["raw_files"];
  if (raw_files.size() != o.files.size()) return why = "it converted another number of files", false;
  for (size_t i = 0; i < o.files.size(); ++i) {
    if (!raw_files[i].is_string() || !paths_match(raw_files[i].get<std::string>(), o.files[i])) {
      return why = "it converted other files", false;
    }
  }
  // The same files, not only the same names: a capture saved again under the same name has another size or CRC-32.
  // (Not the modification time: a file copied or downloaded again, as negicc-web stages its inputs, keeps its content.)
  const auto& stats = j["inputs"].value("raw_file_stats", nlohmann::ordered_json());
  if (!stats.is_array() || stats.size() != o.files.size()) {
    return why = "it records no input file sizes and CRCs", false;
  }
  s.input_fingerprints.assign(o.files.size(), FileFingerprint{});
  for (size_t i = 0; i < o.files.size(); ++i) {
    FileFingerprint& fp = s.input_fingerprints[i];
    fp.ok = file_fingerprint(o.files[i], fp.size, fp.crc);
    const auto& st = stats[i];
    // Both recorded, as unsigned integers: a missing key must not read as 0 and match an empty file's CRC.
    if (!st.is_object() || !st.contains("size") || !st["size"].is_number_unsigned() || !st.contains("crc32") ||
        !st["crc32"].is_number_unsigned()) {
      return why = "it records no size and CRC-32 for " + o.files[i], false;
    }
    if (!fp.ok || st["size"].get<uintmax_t>() != fp.size || st["crc32"].get<uint32_t>() != fp.crc) {
      return why = o.files[i] + " is not the file it converted", false;
    }
  }
  return true;
}

// The same files the options name, unchanged.
static bool same_option_files(const nlohmann::ordered_json& j, const Options& o, Setup& s, std::string& why) {
  // The files the options name (a bundle, a flat field, an output profile, a print, a head): the same files, unchanged.
  // A sidecar written before they were recorded is not reused: what it converted with cannot be told.
  {
    const auto& was = j["inputs"].value("option_files", nlohmann::ordered_json());
    if (!was.is_array()) return why = "it does not record the files its options name", false;
    const nlohmann::ordered_json now =
        option_files_json(o.argc, o.argv, o.files, o.output, s.is_bundle ? bundle_side_files(s.bundle) : std::vector<std::string>{});
    bool same = was.size() == now.size();
    for (size_t i = 0; same && i < now.size(); ++i) {
      same = was[i].is_object() && was[i].value("arg", nlohmann::ordered_json()).is_string() &&
             paths_match(was[i]["arg"].get<std::string>(), now[i]["arg"].get<std::string>()) &&
             was[i].value("size", nlohmann::ordered_json()) == now[i]["size"] && !now[i]["size"].is_null() &&
             was[i].value("crc32", nlohmann::ordered_json()) == now[i]["crc32"];
      if (!same) return why = now[i]["arg"].get<std::string>() + " is not the file it converted with", false;
    }
    if (!same) return why = "its options name other files", false;
  }
  return true;
}

// The same film base capture, when one is given.
static bool same_capture(const nlohmann::ordered_json& j, const Options& o, std::string& why) {
  // A film base capture is part of what was converted: the same file, not only the same name.
  if (!o.film_base_file.empty()) {
    const auto fbj = j.value("film_base", nlohmann::ordered_json());
    const auto cap = fbj.is_object() ? fbj.value("capture", nlohmann::ordered_json()) : nlohmann::ordered_json();
    const auto cf = cap.is_object() ? cap.value("file", nlohmann::ordered_json()) : nlohmann::ordered_json();
    uintmax_t size = 0;
    uint32_t crc = 0;
    if (!cf.is_object() || !cf.contains("size") || !cf["size"].is_number_unsigned() || !cf.contains("crc32") ||
        !cf["crc32"].is_number_unsigned() || !file_fingerprint(o.film_base_file, size, crc) ||
        cf["size"].get<uintmax_t>() != size || cf["crc32"].get<uint32_t>() != crc) {
      return why = o.film_base_file + " is not the film base capture it converted with", false;
    }
  }
  return true;
}

// The same profile: the bundle (path and light) or the ICC profile.
static bool same_profile(const nlohmann::ordered_json& j, Setup& s) {
  if (!j.contains("profile") || !j["profile"].is_object()) return false;
  const auto& prof = j["profile"];
  const std::string prof_type = prof.value("type", "");
  const std::string prof_path = prof.value("path", "");
  if (s.is_bundle) {
    if (prof_type != "bundle") return false;
    if (!paths_match(prof_path, s.bundle.path)) return false;
    if (prof.value("input_space", "") != std::string(to_string(s.bundle.input_space))) return false;
  } else {
    if (prof_type != "icc") return false;
    if (!paths_match(prof_path, s.film_prof_arg) && !paths_match(prof_path, resolve_profile_path(s.film_prof_arg))) {
      return false;
    }
  }
  return true;
}

// The same orientation and frame (detected, given or none).
static bool same_geometry(const nlohmann::ordered_json& j, const Options& o) {
  if (!j.contains("geometry") || !j["geometry"].is_object()) return false;
  const auto& geom = j["geometry"];
  if (!geom.contains("rot_cw") || !geom["rot_cw"].is_number_integer() || geom["rot_cw"].get<int>() != o.rot_cw) {
    return false;
  }
  if (!geom.contains("hflip") || !geom["hflip"].is_boolean() || geom["hflip"].get<bool>() != o.hflip) return false;
  if (!geom.contains("vflip") || !geom["vflip"].is_boolean() || geom["vflip"].get<bool>() != o.vflip) return false;
  const std::string roi_source = geom.value("roi_source", "");
  if (o.roi_auto) {
    if (roi_source != "auto" && roi_source != "auto_fallback") return false;
    if (j.contains("frame_detection") && j["frame_detection"].is_object()) {
      // The format the detector found (with --film_format auto it records what it found, not "auto").
      if (o.film_format != FILM_FORMAT_AUTO &&
          j["frame_detection"].value("film_format", "") != std::string(film_format_name(o.film_format))) {
        return false;
      }
    }
  } else if (o.has_roi) {
    if (roi_source != "cli" || !geom.contains("roi") || !geom["roi"].is_array() || geom["roi"].size() != 4) {
      return false;
    }
    for (int k = 0; k < 4; ++k) {
      if (!geom["roi"][k].is_number_integer() || geom["roi"][k].get<int>() != o.roi[k]) return false;
    }
  } else {
    if (roi_source != "none") return false;
  }
  return true;
}

// The same exposure pin.
static bool same_pins(const nlohmann::ordered_json& j, Setup& s) {
  if (!j.contains("matrix") || !j["matrix"].is_object() || !j["matrix"].contains("pins") ||
      !j["matrix"]["pins"].is_object()) {
    return false;
  }
  const bool saved_pin_e = j["matrix"]["pins"].value("e", false);
  if (saved_pin_e != s.exposure_given) return false;
  return true;
}

// A bundle's Auto result read for the knobs: its bracket, E, g and b, its re-metered values, its curves and its
// tone curve. False with why when one of them does not serve.
static bool read_cached_auto(const nlohmann::ordered_json& j, const Options& o, Setup& s, std::string& why) {
  const auto& a = j["auto"];
  if (!a.contains("target_idx") || !a["target_idx"].is_number_integer()) return false;
  const int tgt_idx = a["target_idx"].get<int>();
  if (tgt_idx < 0 || tgt_idx >= (int)s.bundle.targets.size()) return false;
  if (s.manual_target_idx >= 0 && s.manual_target_idx != tgt_idx) return false;
  if (a.value("target", "") != s.bundle.targets[tgt_idx].name) return false;
  if (!a.contains("e") || !a["e"].is_number() || !a.contains("g") || !a["g"].is_number() || !a.contains("b") ||
      !a["b"].is_number()) {
    return false;
  }
  const float base_e = a["e"].get<float>();
  const float base_g = a["g"].get<float>();
  const float base_b = a["b"].get<float>();
  auto positive = [](float v) { return std::isfinite(v) && v > 0.0f; };
  if (!positive(base_e) || !positive(base_g) || !positive(base_b))
    return why = "its Auto result is not positive", false;

  s.has_cached_sidecar = true;
  s.bundle_search = true;
  s.cached_sidecar.is_auto = true;
  read_cached_print(j, s.cached_sidecar);
  s.cached_sidecar.target_idx = tgt_idx;
  s.cached_sidecar.target_name = s.bundle.targets[tgt_idx].name;
  s.cached_sidecar.base_e = base_e;
  s.cached_sidecar.base_g = base_g;
  s.cached_sidecar.base_b = base_b;
  s.cached_sidecar.auto_json_str = a.dump();
  s.dino_path = a.value("model", "");
  s.cached_sidecar.dino_backend = a.value("backend", o.dino_backend);
  // Fitted G/B input curves of the previous run (the curve fit's): the knobs act on its result (the
  // re-metered E and the fit's g, b) through the same combined profile, so the curves are replayed, not refitted.
  // A fit that fell back (applied false, channels null) has no curves to replay, but its re-metered values are the
  // base all the same.
  const bool no_curves = j.contains("input_curves") && j["input_curves"].is_object() &&
                         j["input_curves"].value("applied", true) == false &&
                         j["input_curves"].value("channels", nlohmann::ordered_json()).is_null();
  // The re-metered values replace the checked ones: checked again (a remeter.e of -1 aborted solve_grey_knobs).
  auto read_remeter = [&](const nlohmann::ordered_json& ic) {
    if (!ic.contains("remeter") || !ic["remeter"].is_object()) return true;
    const auto& rm = ic["remeter"];
    s.cached_sidecar.base_e = rm.value("e", base_e);
    s.cached_sidecar.base_g = rm.value("g", base_g);
    s.cached_sidecar.base_b = rm.value("b", base_b);
    return positive(s.cached_sidecar.base_e) && positive(s.cached_sidecar.base_g) &&
           positive(s.cached_sidecar.base_b);
  };
  if (no_curves) {
    s.cached_sidecar.input_curves_json_str = j["input_curves"].dump();
    if (!read_remeter(j["input_curves"])) return why = "its re-metered values are not positive", false;
  }
  if (j.contains("input_curves") && j["input_curves"].is_object() && !no_curves) {
    const auto& ic = j["input_curves"];
    negicc::InputCurves c;
    bool ok = ic.contains("channels") && ic["channels"].is_object() && ic.value("target_idx", -1) == tgt_idx;
    const char* names[2] = {"G", "B"};
    for (int i = 0; ok && i < 2; ++i) {
      const auto& ch = ic["channels"].value(names[i], nlohmann::ordered_json());
      ok = ch.is_object() && ch.contains("a") && ch.contains("k") && ch.contains("ref") && ch.contains("u_med");
      if (!ok) break;
      c.a[i] = ch["a"].get<float>();
      c.k[i] = ch["k"].get<float>();
      c.ref[i] = ch["ref"].get<float>();
      c.u_med[i] = ch["u_med"].get<float>();
      if (ch.contains("u_lo")) c.u_lo[i] = ch["u_lo"].get<float>();
    }
    c.hold = ic.value("hold", false);
    if (c.hold && !(ic["channels"]["G"].contains("u_lo") && ic["channels"]["B"].contains("u_lo"))) ok = false;
    for (int i = 0; ok && i < 2; ++i) {
      ok = std::isfinite(c.a[i]) && std::isfinite(c.k[i]) && std::isfinite(c.u_med[i]) && std::isfinite(c.u_lo[i]);
    }
    if (!ok || !positive(c.ref[0]) || !positive(c.ref[1])) return why = "its input curves are not valid", false;
    if (recorded_curve_off_shape(c, s.bundle.targets[tgt_idx].film_prof.data) >= 0) {
      return why = "its input curves are held above ref, are not monotonic, or depart too far from the bracket's "
                   "input TRC", false;
    }
    s.cached_sidecar.has_curves = true;
    s.cached_sidecar.curves = c;
    s.cached_sidecar.curves_source = ic.value("source", "fit");
    s.cached_sidecar.input_curves_json_str = ic.dump();
    if (!read_remeter(ic)) return why = "its re-metered values are not positive", false;
  }
  if (j.contains("intent_field") && j["intent_field"].is_object()) {
    s.cached_sidecar.intent_field_json_str = j["intent_field"].dump();
  }
  if (j.contains("heads") && j["heads"].is_object()) s.cached_sidecar.heads_json_str = j["heads"].dump();
  // The tone curve it applied: replayed as recorded (the knobs act on top).
  if (j.contains("tone_stage") && j["tone_stage"].is_object() && j["tone_stage"].value("applied", false)) {
    const auto& cv = j["tone_stage"].value("curve", nlohmann::ordered_json());
    double q[4];
    const char* keys[4] = {"black", "white", "gamma", "contrast"};
    bool ok = cv.is_object();
    for (int i = 0; ok && i < 4; ++i) {
      ok = cv.contains(keys[i]) && cv[keys[i]].is_number();
      if (ok) q[i] = cv[keys[i]].get<double>();
    }
    if (!ok) return why = "its tone curve is not valid", false;
    ToneCurve& tc = s.cached_sidecar.tone_curve;
    tc.black = q[0];
    tc.white = q[1];
    tc.gamma = q[2];
    tc.contrast = q[3];
    if (!tone_curve_ok(tc)) return why = "its tone curve is not one the tone stage makes", false;
    s.cached_sidecar.has_tone = true;
  }
  return true;
}

// A single-bracket result on an ICC profile read for the knobs: its E, g and b and its timings.
static bool read_cached_dino(const nlohmann::ordered_json& j, const Options& o, Setup& s, std::string& why) {
  const auto& d = j["dino"];
  float base_e = 0.0f, base_g = 0.0f, base_b = 0.0f;
  if (j.contains("knobs") && j["knobs"].is_object() && j["knobs"].contains("base") &&
      j["knobs"]["base"].is_object()) {
    const auto& kb = j["knobs"]["base"];
    if (!kb.contains("e") || !kb["e"].is_number() || !kb.contains("g") || !kb["g"].is_number() ||
        !kb.contains("b") || !kb["b"].is_number()) {
      return false;
    }
    base_e = kb["e"].get<float>();
    base_g = kb["g"].get<float>();
    base_b = kb["b"].get<float>();
  } else if (!j.contains("cli_equivalent") || !extract_cli_egb(j["cli_equivalent"], base_e, base_g, base_b)) {
    return false;
  }
  if (!std::isfinite(base_e) || !std::isfinite(base_g) || !std::isfinite(base_b) || !(base_e > 0.0f) ||
      !(base_g > 0.0f) || !(base_b > 0.0f)) {
    return why = "its result is not positive", false;
  }
  if (s.exposure_given && std::fabs(base_e - o.exposure_comp) > 1e-4f * std::max(1.0f, std::fabs(o.exposure_comp))) {
    return false;
  }

  s.has_cached_sidecar = true;
  s.cached_sidecar.is_auto = false;
  read_cached_print(j, s.cached_sidecar);
  s.cached_sidecar.target_idx = -1;
  s.cached_sidecar.base_e = base_e;
  s.cached_sidecar.base_g = base_g;
  s.cached_sidecar.base_b = base_b;
  s.cached_sidecar.dino_json_str = d.dump();
  if (j.contains("intent_field") && j["intent_field"].is_object()) {
    s.cached_sidecar.intent_field_json_str = j["intent_field"].dump();
  }
  s.dino_path = d.value("model", "");
  s.cached_sidecar.dino_backend = d.value("backend", o.dino_backend);
  if (j.contains("timings_ms") && j["timings_ms"].is_object()) {
    const auto& tm = j["timings_ms"];
    if (tm.contains("dino_views") && tm["dino_views"].is_number()) {
      s.cached_sidecar.t_dino_views_ms = tm["dino_views"].get<double>();
    }
    if (tm.contains("dino_render") && tm["dino_render"].is_number()) {
      s.cached_sidecar.t_dino_render_ms = tm["dino_render"].get<double>();
    }
    if (tm.contains("dino_inference") && tm["dino_inference"].is_number()) {
      s.cached_sidecar.t_dino_infer_ms = tm["dino_inference"].get<double>();
    }
    if (tm.contains("dino_search") && tm["dino_search"].is_number()) {
      s.cached_sidecar.t_dino_search_ms = tm["dino_search"].get<double>();
    }
  }
  return true;
}

static bool load_cached_sidecar(const nlohmann::ordered_json& j, const Options& o, Setup& s, std::string& why) {
  if (!same_build(j, o, why)) return false;
  if (!same_inputs(j, o, s, why)) return false;
  if (!same_option_files(j, o, s, why)) return false;
  if (!same_capture(j, o, why)) return false;
  if (!same_profile(j, s)) return false;
  if (!same_geometry(j, o)) return false;
  if (!same_pins(j, s)) return false;

  // Match either a previous bundle Auto run ("auto") or a previous single-bracket run on an ICC profile ("dino").
  if (s.is_bundle && (!s.exposure_given || s.pinned_search) && j.contains("auto") && j["auto"].is_object()) {
    return read_cached_auto(j, o, s, why);
  }

  if (!s.is_bundle && j.contains("dino") && j["dino"].is_object()) {
    return read_cached_dino(j, o, s, why);
  }

  return false;
}

// Checks whether <output>.json exists and was written by this build for the same inputs and arguments (apart from the
// output and the knobs), so --brightness, --tint and --warmth move its Auto or DINOv3 result instead of searching
// again.
// Anything unreadable or different refuses the reuse, says why, and leaves s as it was.
bool try_load_cached_sidecar(const Options& o, Setup& s) {
  const std::string sidecar_path = o.output + ".json";
  if (!is_regular_file(sidecar_path)) return false;
  std::ifstream ifs(sidecar_path);
  if (!ifs.is_open()) return false;
  const nlohmann::ordered_json j = nlohmann::ordered_json::parse(ifs, nullptr, false);
  const bool had = s.has_cached_sidecar, had_search = s.bundle_search;
  const CachedSidecar had_cache = s.cached_sidecar;
  const std::string had_dino_path = s.dino_path;
  std::string why = "it does not match this conversion";
  bool ok = false;
  if (s.density && !o.print.material.empty()) {
    // The knobs move the print's search (search_density_print), which runs again for them.
    why = "a density output's knobs move its print search, which runs again";
  } else if (!j.is_object()) {
    why = "it is not JSON";
  } else {
    try {
      ok = load_cached_sidecar(j, o, s, why);
    } catch (const std::exception& e) {  // a field of the wrong type
      why = std::string("it cannot be read (") + e.what() + ")";
      ok = false;
    }
    // A print's knobs move the print's A: a sidecar without it, or with one outside this print's range (another
    // bundle's curve), has no print result to move.
    const PrintContinuum& pc = s.print.continuum;
    if (ok && !s.print_id.empty() &&
        !(s.cached_sidecar.print_a >= pc.a_lo() && s.cached_sidecar.print_a <= pc.a_hi())) {
      why = "it records no print mid grey A (profile.print.a) within this print's range";
      ok = false;
    }
  }
  if (!ok) {
    s.has_cached_sidecar = had;
    s.bundle_search = had_search;
    s.cached_sidecar = had_cache;
    s.dino_path = had_dino_path;
    log_info("Not reusing %s: %s; converting from scratch\n", control_escaped(sidecar_path).c_str(),
             control_escaped(why).c_str());
  }
  return ok;
}
