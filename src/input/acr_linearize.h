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

// Automatic XMP-driven de-linearization for Adobe Camera Raw (ACR) / Photoshop CC exported RGB TIFFs.
//
// When a RAW scan is exported to TIFF through Adobe Camera Raw with its default rendering (such as Adobe Color or
// Adobe Standard), ACR stamps crs:AlreadyApplied="True" in the XMP packet and bakes two monotonic tone stages into
// the pixels in linear ProPhoto RGB (D50):
//   1. The default Adobe Standard camera-profile base filmic S-curve (in linear ProPhoto RGB).
//   2. Any explicit <crs:Look> ToneCurvePV2012 (and per-channel R/G/B) and top-level user ToneCurvePV2012 (and R/G/B)
//      point splines (evaluated on the IEC 61966-2-1 sRGB-encoded ProPhoto RGB axis).
//
// Because ACR applies camera BaselineExposure and Exposure2012 as a scalar gain before the base tone curve,
// inverting these tone stages in linear ProPhoto RGB recovers linear camera transmittance up to a single scalar
// multiplier that cancels when negicc divides by the film base. The base tone curve model below is an independent
// clean-room 3-parameter linear-toe Hill curve (no Adobe DNG SDK code or tables).

#ifndef NEGICC_ACR_LINEARIZE_H
#define NEGICC_ACR_LINEARIZE_H

#include <cstdint>
#include <string>
#include <vector>

#include <lcms2.h>

namespace negicc {

// A control point from an ACR ToneCurvePV2012* XMP sequence, in ACR's 0..255 coordinates.
struct AcrCurvePoint {
  double x = 0.0;
  double y = 0.0;
};

// Parsed summary of an Adobe Camera Raw (crs:) XMP packet for automatic linearization and diagnostics.
struct AcrXmpPlan {
  bool already_applied = false;       // crs:AlreadyApplied == "True"
  bool can_linearize = false;         // at least one invertible tone stage found, with no safety-guard rejection
  bool apply_base_curve = false;      // effective CameraProfile uses ACR's default Adobe Standard base curve
  bool has_descending_curve = false;  // descending curve detected (e.g. an already-inverted Negative Lab Pro positive)
  bool grayscale = false;             // crs:ConvertToGrayscale == "True"

  std::string effective_profile;      // <crs:Look>'s nested CameraProfile if present, else top-level CameraProfile
  std::string look_name;              // <crs:Look>'s crs:Name
  double look_amount = 1.0;           // effective Look blend weight (SupportsAmount ? Amount : 1.0)

  // Non-identity, strictly increasing XMP spline knots (empty when absent or identity).
  std::vector<AcrCurvePoint> look_master;
  std::vector<AcrCurvePoint> look_rgb[3];
  std::vector<AcrCurvePoint> user_master;
  std::vector<AcrCurvePoint> user_rgb[3];

  std::string linearized_summary;     // human-readable description of the tone stages that will be inverted
  std::string remaining_nonlinear;    // human-readable description of un-invertible ACR adjustments still remaining
};

// Describes non-linear Adobe Camera Raw rendering baked into a TIFF according to its XMP packet, or returns empty
// when no baked-in non-linear camera profile, look, tone curve or tone adjustment is indicated.
std::string describe_nonlinear_xmp(const std::string& xmp);

// Inspects an Adobe Camera Raw (crs:) XMP packet and determines which baked-in tone stages can be inverted cleanly in
// linear ProPhoto RGB and which adjustments (if any) remain un-invertible.
AcrXmpPlan analyze_acr_xmp(const std::string& xmp);

// Clean-room linear-toe Hill model of ACR's default Adobe Standard base tone curve on linear ProPhoto RGB [0, 1] ->
// [0, 1]:
//   num(u) = u * (u + t)^(p - 1),   den = (1 + t)^(p - 1),
//   f(u)   = ((den + b) / den) * num(u) / (num(u) + b),
// with p = 1.41, b = 0.61, t = 0.0010. Strictly increasing C^inf with f(0) = 0, f(1) = 1, and bounded derivative.
double acr_base_curve_forward(double u);
double acr_base_curve_inverse(double y);

// Converts an interleaved 16-bit RGB image in place from |in_profile| to 16-bit linear Rec.2020 (D65 white, relative
// colorimetric), inverting the ACR tone curves described by |plan| in float32 linear ProPhoto RGB before the Rec.2020
// matrix transform. Returns false with |err| set on failure.
bool linearize_acr_to_rec2020(uint16_t* pixels, int width, int height, cmsHPROFILE in_profile,
                              const AcrXmpPlan& plan, std::string& err);

}  // namespace negicc

#endif  // NEGICC_ACR_LINEARIZE_H
