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

// neg_process's output files: the picture's TIFF, the density file and its print CLF (negicc.h includes it).

#ifndef NEGICC_IMAGE_WRITER_H
#define NEGICC_IMAGE_WRITER_H

#include <cstdint>
#include <string>
#include <vector>

#include "libraw/libraw.h"
#include "convert/color_chain.h"
#include "print/density.h"
#include "print/print_clf.h"

// ====================================================================================================================
// Output: declarations
// ====================================================================================================================

// neg_process's output: the picture's 16-bit TIFF with its ICC profile, the density file (a 16-bit TIFF or a 10-bit
// DPX) with its print CLFs, and the JSON sidecar beside the output. Their code is image_writer.cc
// and sidecar.cc.

// A run's outputs, written under temporary names and renamed into place together, so that a run that fails leaves
// every file that was there as it was. stage() gives the path a writer opens for a final path: <real>.<pid>.tmp,
// created here (O_EXCL, mode 0666 under the umask) in the folder of <real>, the final path with its symbolic links
// followed, so a rename never crosses filesystems and replacing a link's file writes through the link. What the final
// path names, through its links, decides: a folder is refused; something that is not a regular file (a device, a pipe,
// a socket, as /dev/stdout can be) is written directly at the path given; a regular file or no file is staged.
// commit() checks that every final path is absent or a regular file, gives each temporary the mode of the file it
// replaces, and renames them in the order staged (the sidecar last). discard() removes the temporaries; the destructor
// discards what was not committed.
class OutputSet {
 public:
  ~OutputSet() { discard(); }
  // The path to write final_path through, or empty after an error: final_path is a folder, its folder is not
  // writable, or the temporary file cannot be created.
  std::string stage(const std::string& final_path);
  bool commit();
  void discard();
  // Whether any output is written directly (a device or a pipe): a failed write may then have changed it.
  bool any_direct() const;

 private:
  struct Staged {
    std::string real, tmp;   // tmp empty: written directly at real
  };
  std::vector<Staged> staged_;
};

// Writes proc's image (or rgb3, 3 samples a pixel, in its place) as a 16-bit TIFF to output with the ICC profile
// attach_profile names ("srgb", "srgb-g10", "clay", "large" or a file) or, when that is empty, embedded_icc. 0 on
// success.
// *opened (when given) is set once output is opened for writing; the density writers below do the same. Each writer
// writes the path it is given: OutputSet::stage's temporary, or a device or pipe directly.
int write_tiff(LibRaw* proc, const std::string& attach_profile, const std::string& output,
               const std::vector<uint8_t>& embedded_icc = {}, const uint16_t* rgb3 = nullptr,
               bool* opened = nullptr);

// The wide-gamut outputs' matrix and curve (-P large for LargeRGB, -P clay for ClayRGB), read from the embedded sRGB
// and target profiles: the matrix from linear sRGB to the target linear RGB is the target profile's colorants inverted,
// times the sRGB profile's (both D50-adapted, both summing to the PCS white, so white maps to white with proper
// white-point adaptation: D50 for LargeRGB, D65 for ClayRGB), and the curve is the target profile's single gamma
// (461/256 for LargeRGB, 563/256 for ClayRGB). False if either profile does not read so.
bool large_output(negicc::WideOutput* w);
bool clay_output(negicc::WideOutput* w);

struct DensityFileInfo {
  std::string make, model;            // the camera
  std::string software;               // "neg_process <version>"
  long long timestamp = 0;            // the capture's time (seconds since the epoch); 0 or less: no date written
  std::string file_name;              // the DPX header's file name: the final output's (empty: the path written's)
};

// Writes density codes (width x height, `channels` samples a pixel, the first three R, G, B) to a 16-bit RGB TIFF with
// description (the metadata JSON) in its ImageDescription tag, or to a 10-bit RGB DPX (three samples in each 32-bit
// word, big-endian; the transfer and colorimetric codes and the element's description name the measure) with it in the
// user-defined data. 0 on success.
int write_density_tiff(const std::string& path, const uint16_t* pixels, int width, int height, int channels,
                       const std::string& description, const DensityFileInfo& info, bool* opened = nullptr);
int write_density_dpx(const std::string& path, const uint16_t* pixels, int width, int height, int channels,
                      const std::string& description, const negicc::DensityEncoding& enc,
                      negicc::DensityMeasure measure, const DensityFileInfo& info, bool* opened = nullptr);

// Writes an 8-bit RGB picture (rgb: height rows of width pixels, three samples each) as a TIFF (one uncompressed
// strip; software goes in its Software tag) or as a JPEG (quality 95, the colour not subsampled). 0 on success.
int write_rgb8_tiff(const std::string& path, const uint8_t* rgb, int width, int height, const std::string& software);
int write_rgb8_jpeg(const std::string& path, const uint8_t* rgb, int width, int height);

// Writes the print CLF of a density file (density_prints, the print part) to write_path (its staged path; prints.path
// is its final name). 0 on success or with no print, 1 when it cannot be written.
int write_print_clf(const negicc::DensityRecord& rec, const negicc::DensityPrints& prints,
                    const std::string& write_path);

#endif  // NEGICC_IMAGE_WRITER_H
