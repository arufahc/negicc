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

// A TriLED scan under another RGB light than the profile's: the light, and the scan's densities as the profile's light
// would read them (negicc.h includes it).

#ifndef NEGICC_LIGHT_ADAPT_H
#define NEGICC_LIGHT_ADAPT_H

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "profiles/profile_bundle.h"

namespace negicc {

// ====================================================================================================================
// Light adaptation: a TriLED scan under another RGB light, read as the profile's light reads the film
// ====================================================================================================================

// A TriLED bundle's brackets were profiled under one RGB light (light_source in the bundle: its LEDs' spectra). The
// film's dyes absorb differently at another light's wavelengths, a cyan dye half as much again at 665 nm as at
// 634 nm, so the same film gives that light other densities, and the profiles, read with them, another picture.
//
// Narrowband light reads a density above the film base that is close to linear in the film's dye amounts a: D = Q a,
// with Q fitted on the film model (film_to_print_density, print_material.h). So with Q_p for the profile's LEDs and
// Q_s for the scanning light's,
//
//     D_p = C D_s,   C = Q_p inv(Q_s)                                                  (light_adaptation_matrix)
//
// and in transmittance relative to bare film, T_p[c] = prod over k of T_s[k]^C[c][k]. Applied to a scan's pixels
// (adapt_light_pixels) before anything reads them, it leaves a scan as the profile's light would have made it: the
// film base, the search, the profiles, a print and a density output follow as they are.

// An RGB light by its LEDs, as --light_source tri,<key>=<value>,... gives it: a built-in light's name (light=), each
// LED's peak wavelength (red=, green=, blue=) and its full width at half maximum (red_width=, green_width=,
// blue_width=). What is not given is the named light's, and without one the profile's own LED's, so a light is the
// profile's until something moves it. Its spectra are the profile's own LEDs' moved to those peaks (and scaled to
// those widths).
struct TriLight {
  std::string name;                           // light=: a built-in light's name; empty without
  double peak_nm[3] = {NAN, NAN, NAN};        // red=, green=, blue=; NaN when not given
  double fwhm_nm[3] = {NAN, NAN, NAN};        // red_width=, green_width=, blue_width=; NaN when not given
};

// The built-in lights, for the option's help: "name (R, G, B nm)", comma-separated.
std::string tri_light_names();

// --light_source's value: the light's name (tri, d65), and after it the settings of a TriLED scan's light,
// <name>,<key>=<value>,... The name is returned as written (what names a bundle is the caller's to check); has_light
// says whether settings were given, which only tri takes. False with why in why.
bool parse_light_source(const std::string& value, std::string& name, TriLight& light, bool& has_light,
                        std::string& why);

// The settings that give light again, as they follow "tri,": light=scanlight,red=660 (numbers with nine significant
// digits); empty for a light with none.
std::string tri_light_settings(const TriLight& light);

// The LEDs' spectra of a bundle's light (light_source.led_spectra: red, green, blue on the spectral grid), from its
// record as the bundle keeps it (ProfileBundle::light_source_json). False with why in why.
bool bundle_led_spectra(const std::string& light_source_json, std::vector<double> led[3], std::string& why);

// The peak wavelength and the full width at half maximum of an LED's spectrum on the spectral grid, read on its
// 5 nm running mean (a measured spectrum's noise moves its largest sample). False when it has no positive sample or
// its half maximum reaches an end of the grid.
bool led_peak_and_width(const std::vector<double>& led, double& peak_nm, double& fwhm_nm);

// An LED's spectrum (peak peak_nm, width fwhm_nm, as led_peak_and_width reads them) moved to the peak to_peak_nm and
// scaled about it to the width to_fwhm_nm, on the spectral grid: linear between led's samples, 0 beyond the grid.
std::vector<double> moved_led(const std::vector<double>& led, double peak_nm, double fwhm_nm, double to_peak_nm,
                              double to_fwhm_nm);

// A scan's light against a bundle's.
struct LightAdaptation {
  bool on = false;                // a light was given
  bool identity = false;          // its densities are the profile's (c is the identity): the pixels stay as they are
  TriLight light;
  double profile_peak_nm[3] = {0.0, 0.0, 0.0}, profile_fwhm_nm[3] = {0.0, 0.0, 0.0};
  // The light's peaks and widths as used: given, else the named light's, else the profile's.
  double peak_nm[3] = {0.0, 0.0, 0.0}, fwhm_nm[3] = {0.0, 0.0, 0.0};
  double c[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};   // density above the film base: the profile's light = c x the scan's
  std::string note;               // what limits it (an LED beyond the film model's measured data); empty otherwise
};

// The adaptation of light on bundle: its matrix from the bundle's film model and its light's LED spectra. False with
// why in why (a bundle without either, peaks out of order, a light the film model gives no matrix for).
bool make_light_adaptation(const ProfileBundle& bundle, const TriLight& light, LightAdaptation& out, std::string& why);

// C = Q_p inv(Q_s) for the profile's LEDs and the scan's (rows red, green, blue on the spectral grid). False with why.
bool light_adaptation_matrix(const FilmModel& film, const std::vector<double> profile_led[3],
                             const std::vector<double> scan_led[3], double c[9], std::string& why);

// The scan's pixels (count of them, channels samples each, the first three red, green and blue; black subtracted,
// clipping at white) as the profile's light would have recorded them: with x the crosstalk correction (null: none)
// and z = x p / white the three lights' transmittances relative to the clip,
//
//     z'[c] = prod over k of max(z[k], floor)^c[c][k],   p' = white inv(x) z'
//
// rounded and held to 16 bits. It needs no film base: a base in the scan maps as every pixel does, so transmittances
// relative to it follow D_p = C D_s; and the clip stays the clip. x must have an inverse (the caller checks); without
// one, or with a white that is not above 0, the pixels stay as they are.
void adapt_light_pixels(const double c[9], const double* x, uint16_t* pixels, size_t count, int channels,
                        double white);

// The same for one colour already through the crosstalk correction (a film base read from a capture), in double.
void adapt_light_rgb(const double c[9], double white, const double in[3], double out[3]);

}  // namespace negicc

#endif  // NEGICC_LIGHT_ADAPT_H
