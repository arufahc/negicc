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

// The density output's encoding and record (negicc.h includes it).

#ifndef NEGICC_DENSITY_H
#define NEGICC_DENSITY_H

#include <cstdint>
#include <memory>
#include <optional>
#include <string>

#include "print/print_icc.h"
#include "profiles/profile_bundle.h"

namespace negicc {

class ColourMorph;   // search/white_light_fit.h

// ====================================================================================================================
// Print: declarations
// ====================================================================================================================

// The density output (-P statusm, rp180, apd): the negative's density above the film base in a standard measure, as
// code values in a 10-bit DPX or a 16-bit TIFF.
//
// A pixel, after the film base's merged matrix (crosstalk correction and film base scale; the film base lands on
// base_level), is a transmittance relative to bare film in each of the scanning light's channels:
//
//     T = v / base_level,  D_light = -log10(max(T, kDensityMinT)),  D = M * D_light,  code = round(offset + scale * D)
//
// M is the bundle's 3x3 matrix for the measure (the profile bundle part of negicc.h). The two encodings are the Cineon
// one (10 bits: offset 95, 500 codes per unit density) and the 16-bit one (offset 1520, 8000 codes per unit density),
// so RP 180 density in a DPX is a Cineon file. Academy Printing Density is written as ADX: ADX10 and ADX16 have these
// offsets and scales (SMPTE ST 2065-3:2020 4.3.3 equation 2 and 4.3.2 equation 1), with the standard's channel factors
// on the density, code = offset + scale * k * D with k = 1.00, 0.92, 0.95 for R, G, B.
// Status M and RP 180 take no factors (k = 1).
//
// Both files carry what is needed to read and recompute them, as JSON (schema negicc.density/1): the measure, the
// encoding, the film base, the matrix applied and the light's record with its spectrum. A TIFF has it in its
// ImageDescription tag, a DPX in its user-defined data section.

constexpr double kDensityMinT = 1e-4;   // the transmittance floor before the log (4.0 density)

struct DensityEncoding {
  int bits = 16;
  int offset = 1520;
  int scale = 8000;
  double k[3] = {1.0, 1.0, 1.0};      // the channel factors on the density (ADX: 1.00, 0.92, 0.95)
  int max_code() const { return (1 << bits) - 1; }
};
// The channel factors of ADX (SMPTE ST 2065-3:2020, equations 1 and 2).
constexpr double kAdxChannelFactor[3] = {1.00, 0.92, 0.95};
inline DensityEncoding density_encoding(bool dpx, DensityMeasure measure) {
  DensityEncoding e;
  if (dpx) {
    e.bits = 10;
    e.offset = 95;
    e.scale = 500;
  }
  if (measure == kDensityApd) {
    for (int c = 0; c < 3; ++c) e.k[c] = kAdxChannelFactor[c];
  }
  return e;
}

// Pixels whose code was clamped, per channel (R, G, B): below 0 (film much thinner than the base) and above the
// largest code (film denser than the encoding reaches).
// floor: pixels whose transmittance in a light channel was at or below kDensityMinT, so that the density of that
// channel was held at its floor before the matrix (R, G, B of the light).
struct DensityClip {
  uint64_t low[3] = {0, 0, 0};
  uint64_t high[3] = {0, 0, 0};
  uint64_t floor[3] = {0, 0, 0};
  uint64_t pixels = 0;
};

// Converts the image in place (width x height, `channels` 16-bit samples a pixel, the first three R, G, B) to density
// codes: merged the film base's merged matrix (negicc.h apply_matrix on the sample / 65535), base_level the
// value the film base lands on (the bundle's normalization target / 65535), m the measure's matrix.
void density_encode_in_place(uint16_t* pixels, int width, int height, int channels, const float merged[9],
                             double base_level, const double m[9], const DensityEncoding& enc, DensityClip& clip);

// What the file's metadata records beyond the bundle's own (ProfileBundle::light_source_json, density_fit_json).
struct DensityRecord {
  DensityMeasure measure = kDensityStatusM;
  DensityEncoding encoding;
  std::string container;              // "dpx" or "tiff"
  std::string bundle_key;             // the profile bundle
  double film_base_rgb[3] = {0, 0, 0};
  std::string film_base_source;
  const DensityMatrix* matrix = nullptr;
  const ProfileBundle* bundle = nullptr;
  const DensityClip* clip = nullptr;  // null before the conversion
  // The balance the picture conversion's parameter search found for this frame (E, g, b as -E, --gain_g and --gain_b
  // take them, and the bracket it chose). It is not applied to the densities; the file records the colour part
  // (g and b) as offsets a grading tool can add (density_metadata_json: suggested_balance).
  bool has_balance = false;
  double balance_e = 1.0, balance_g = 1.0, balance_b = 1.0;
  std::string balance_target;
  std::string tool_version;
  // The metadata's "print" block, as JSON text: how the frame prints on its print material
  // (DensityPrints::metadata_json). Empty: none.
  std::string print_json;
  // A density run with --print, on either light: the material's own print search (pipeline.cc;
  // search_print_continuous): its mid grey A, E (the -E units), g, b and the nearest bracket. The CLF prints the frame
  // as the picture conversion would print it on that material. None (no print search): the CLF takes the scene's
  // search.
  struct PrintSearch {
    double a = 0.0, e = 1.0, g = 1.0, b = 1.0;
    std::string bracket;
    bool converged = false;
    int steps = 0;
    double last_move[3] = {0, 0, 0};    // |dA| in stops, |dg|, |db| of the search's last step
    double above_knee = 0.0;            // the crop's share above the knee at the bootstrap
    double past_knee[3] = {0, 0, 0}, past_cut[3] = {0, 0, 0};   // at E (the matrix at E alone), per channel (shares)
    std::string stopped_by;             // parameters, residual or steps
    bool gains_held = false;            // g and b held at 1 (ContinuousPrintResult::gains_held)
    double a0 = 0.0, target_l = 0.0;    // the A its bootstrap started from; the mean L* of the lightness target it held
    double above_white[3] = {0, 0, 0}, at_white[3] = {0, 0, 0};   // at the result, per channel (shares)
    // --brightness, --tint, --warmth on this print (solve_print_knobs): a, g and b above are the moved ones; these the
    // search's, the knobs as given (brightness in stops, tint a*, warmth b*), and the print's grey where they put it
    bool knobs = false, knobs_limited = false;
    double knob_base_a = 0.0, knob_base_g = 1.0, knob_base_b = 1.0;
    double knob_given[3] = {0, 0, 0};
    double knob_grey_lab[3] = {0, 0, 0};
    // On white light, the print's own fitted curves (PrintSceneCurve; inactive: none), which its CLF carries
    PrintSceneCurve scene;
    // The print's colour morph (--fit_clut; null: none), which its CLF's cube carries after the colours
    std::shared_ptr<const ColourMorph> morph;
  };
  std::optional<PrintSearch> print_search;
};
// The metadata as JSON text (schema negicc.density/1); indent < 0 for one line.
std::string density_metadata_json(const DensityRecord& rec, int indent = -1);

// The colour balance the picture conversion found for the frame, as offsets on the measure's density with their mean
// taken out (zero sum), and that mean. The conversion multiplies the light's channels by E, E g and E b, so the whole
// of what g and b do to the density is offset + mean in every channel: the zero-sum part is the colour, the mean is
// level. False, and zeros, when the record has no balance.
bool density_balance_offset(const DensityRecord& rec, double offset[3], double* mean = nullptr);

}  // namespace negicc

#endif  // NEGICC_DENSITY_H
