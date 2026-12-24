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

// neg_process's pictures and density files: the picture's 16-bit TIFF with its ICC profile, the density file (a 16-bit
// TIFF or a 10-bit DPX) with its print CLFs, and the run's outputs staged and renamed together (image_writer.h).

#include "output/image_writer.h"

#include <netinet/in.h>
#include <stdio.h>
#include <stdlib.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <csetjmp>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <string>
#include <vector>

#include "elle_icc_profiles/sRGB_elle_V2_g10.h"
#include "elle_icc_profiles/sRGB_elle_V2_srgbtrc.h"
#include "elle_icc_profiles/ClayRGB_elle_V2_g22.h"
#include "elle_icc_profiles/LargeRGB_elle_V2_g18.h"
#include <jpeglib.h>  // after <cstdio>: it needs FILE and size_t

#include "common.h"
#include "libraw/libraw.h"
#include "print/print_icc.h"
#include "profiles/profile_bundle.h"
#include "tiff_head.h"

// ====================================================================================================================
// Output: code
// The picture's 16-bit TIFF with its ICC profile, the density file (TIFF or DPX) with its print CLFs, and the run's
// outputs, staged and renamed together.
// ====================================================================================================================

// ---- The picture's TIFF ---------------------------------------------------------------------------------------------

namespace {

bool wide_output_from_profile(const unsigned char* target_icc, unsigned target_len, negicc::WideOutput* w) {
  // Each profile's D50-adapted colorants as the columns of its RGB -> PCS matrix, and the target profile's curve.
  double s[9], p[9], gamma = 0.0;
  const struct {
    const unsigned char* icc;
    unsigned len;
    double* m;
  } prof[2] = {{sRGB_elle_V2_srgbtrc_icc, sRGB_elle_V2_srgbtrc_icc_len, s}, {target_icc, target_len, p}};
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
  // y_weights = w_sRGB * m^-1 = w_sRGB * (s^-1 * p) so dot(y_weights, m * lin_srgb) == dot(w_sRGB, lin_srgb).
  const double det_s = s[0] * (s[4] * s[8] - s[5] * s[7]) - s[1] * (s[3] * s[8] - s[5] * s[6]) +
                       s[2] * (s[3] * s[7] - s[4] * s[6]);
  if (!(det_s != 0.0)) return false;
  const double inv_s[9] = {(s[4] * s[8] - s[5] * s[7]) / det_s, (s[2] * s[7] - s[1] * s[8]) / det_s,
                           (s[1] * s[5] - s[2] * s[4]) / det_s, (s[5] * s[6] - s[3] * s[8]) / det_s,
                           (s[0] * s[8] - s[2] * s[6]) / det_s, (s[2] * s[3] - s[0] * s[5]) / det_s,
                           (s[3] * s[7] - s[4] * s[6]) / det_s, (s[1] * s[6] - s[0] * s[7]) / det_s,
                           (s[0] * s[4] - s[1] * s[3]) / det_s};
  constexpr double kWsrgb[3] = {0.212671, 0.715160, 0.072169};
  double w_pcs[3];
  for (int k = 0; k < 3; ++k)
    w_pcs[k] = kWsrgb[0] * inv_s[k] + kWsrgb[1] * inv_s[3 + k] + kWsrgb[2] * inv_s[6 + k];
  for (int c = 0; c < 3; ++c)
    w->y_weights[c] = (float)(w_pcs[0] * p[c] + w_pcs[1] * p[3 + c] + w_pcs[2] * p[6 + c]);
  w->inv_gamma = (float)(1.0 / gamma);
  return true;
}

}  // namespace

bool large_output(negicc::WideOutput* w) {
  return wide_output_from_profile(LargeRGB_elle_V2_g18_icc, LargeRGB_elle_V2_g18_icc_len, w);
}

bool clay_output(negicc::WideOutput* w) {
  return wide_output_from_profile(ClayRGB_elle_V2_g22_icc, ClayRGB_elle_V2_g22_icc_len, w);
}

// ---- The run's outputs, staged and renamed together (OutputSet, image_writer.h) -------------------------------------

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
    } else if (attach_profile == "clay") {
      output_profile = reinterpret_cast<unsigned int*>(ClayRGB_elle_V2_g22_icc);
      profile_size = ClayRGB_elle_V2_g22_icc_len;
    } else if (attach_profile == "large") {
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

int write_rgb8_tiff(const std::string& path, const uint8_t* rgb, int width, int height, const std::string& software) {
  const uint64_t strip_bytes = (uint64_t)width * (uint64_t)height * 3;
  std::vector<TiffEntry> entries;
  std::vector<uint8_t> extra;
  const int n_entries = 15;
  const uint32_t ifd_offset = 8;
  const uint32_t extra_offset = ifd_offset + 2 + (uint32_t)n_entries * 12 + 4;
  auto add_extra = [&](const void* data, size_t n) {
    const uint32_t at = extra_offset + (uint32_t)extra.size();
    const uint8_t* p = (const uint8_t*)data;
    extra.insert(extra.end(), p, p + n);
    if (extra.size() % 2) extra.push_back(0);
    return at;
  };
  entries.push_back({254, 4, 1, 0});                       // NewSubfileType
  entries.push_back({256, 4, 1, (uint32_t)width});         // ImageWidth
  entries.push_back({257, 4, 1, (uint32_t)height});        // ImageLength
  {
    std::vector<uint8_t> b;
    for (int c = 0; c < 3; ++c) put16(b, 8);
    entries.push_back({258, 3, 3, add_extra(b.data(), b.size())});   // BitsPerSample
  }
  entries.push_back({259, 3, 1, 1});                       // Compression: none
  entries.push_back({262, 3, 1, 2});                       // PhotometricInterpretation: RGB
  const size_t strip_entry = entries.size();
  entries.push_back({273, 4, 1, 0});                       // StripOffsets (filled below)
  entries.push_back({274, 3, 1, 1});                       // Orientation: top left
  entries.push_back({277, 3, 1, 3});                       // SamplesPerPixel
  entries.push_back({278, 4, 1, (uint32_t)height});        // RowsPerStrip
  entries.push_back({279, 4, 1, (uint32_t)strip_bytes});   // StripByteCounts
  {
    std::vector<uint8_t> b;
    put32(b, 300);
    put32(b, 1);
    const uint32_t at = add_extra(b.data(), b.size());
    entries.push_back({282, 5, 1, at});                    // XResolution
    entries.push_back({283, 5, 1, at});                    // YResolution
  }
  entries.push_back({296, 3, 1, 2});                       // ResolutionUnit: inch
  {
    // Software, with its terminating NUL; four bytes or fewer are stored in the entry itself (TIFF 6.0).
    const uint32_t n = (uint32_t)software.size() + 1;
    uint32_t v = 0;
    if (n <= 4) {
      for (uint32_t k = 0; k < n; ++k) v |= (uint32_t)(uint8_t)software[k] << (8 * k);   // the bytes in file order
    } else {
      v = add_extra(software.c_str(), n);
    }
    entries.push_back({305, 2, n, v});
  }
  if ((int)entries.size() != n_entries) {
    log_error("Internal error: the TIFF directory has %d entries, expected %d\n", (int)entries.size(), n_entries);
    return -1;
  }
  if ((uint64_t)extra_offset + extra.size() + strip_bytes > 0xffffff00ull) {
    log_error("The image is too large for a TIFF file (%dx%d)\n", width, height);
    return -1;
  }
  entries[strip_entry].value = extra_offset + (uint32_t)extra.size();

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
  bool ok = fwrite(head.data(), 1, head.size(), fp) == head.size();
  ok = ok && fwrite(rgb, 1, (size_t)strip_bytes, fp) == (size_t)strip_bytes;
  ok = (fclose(fp) == 0) && ok;
  return finish_write(path, ok);
}

namespace {

struct JpegWriteError {
  jpeg_error_mgr mgr;
  jmp_buf jump;
  char message[JMSG_LENGTH_MAX];
};

void jpeg_write_error_exit(j_common_ptr cinfo) {
  JpegWriteError* e = reinterpret_cast<JpegWriteError*>(cinfo->err);
  (*cinfo->err->format_message)(cinfo, e->message);
  longjmp(e->jump, 1);
}

}  // namespace

int write_rgb8_jpeg(const std::string& path, const uint8_t* rgb, int width, int height) {
  FILE* fp = fopen(path.c_str(), "wb");
  if (!fp) {
    log_error("Cannot open %s for writing\n", control_escaped(path).c_str());
    return -1;
  }
  jpeg_compress_struct cinfo;
  JpegWriteError jerr;
  cinfo.err = jpeg_std_error(&jerr.mgr);
  jerr.mgr.error_exit = jpeg_write_error_exit;
  if (setjmp(jerr.jump)) {
    jpeg_destroy_compress(&cinfo);
    fclose(fp);
    log_error("JPEG: %s\n", control_escaped(jerr.message).c_str());
    return finish_write(path, false);
  }
  jpeg_create_compress(&cinfo);
  jpeg_stdio_dest(&cinfo, fp);
  cinfo.image_width = (JDIMENSION)width;
  cinfo.image_height = (JDIMENSION)height;
  cinfo.input_components = 3;
  cinfo.in_color_space = JCS_RGB;
  jpeg_set_defaults(&cinfo);
  // Quality 95 with the colour at full resolution: a correction is read from the difference of colour to the picture.
  jpeg_set_quality(&cinfo, 95, TRUE);
  for (int c = 0; c < 3; ++c) {
    cinfo.comp_info[c].h_samp_factor = 1;
    cinfo.comp_info[c].v_samp_factor = 1;
  }
  jpeg_start_compress(&cinfo, TRUE);
  while (cinfo.next_scanline < cinfo.image_height) {
    JSAMPROW row = const_cast<JSAMPROW>(rgb + (size_t)cinfo.next_scanline * width * 3);
    jpeg_write_scanlines(&cinfo, &row, 1);
  }
  jpeg_finish_compress(&cinfo);
  jpeg_destroy_compress(&cinfo);
  return finish_write(path, fclose(fp) == 0);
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
  // A table material's cube (the SP-3000 looks, sp3000_looks.cc) is written at its table's size, so the CLF carries
  // its nodes.
  const PrintMaterial& m = prints.material;
  const std::string nodes =
      print_clf_nodes(m, kPrintIccPoints, m.table_n > 0 ? m.table_n : kPrintIccCube, prints.frame.clut_fit.get());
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
