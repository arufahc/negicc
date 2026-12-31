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

// Generic grey-balance curve and print-balance density matrix synthesis from a film stock's spectral FilmModel and the
// scanning light (negicc.h includes it): runtime synthesis for unprofiled film stocks (spektrafilm film profile JSON
// files, bundles carrying film_model without IT8 grey_balance_curves, and the generic C-41 baseline fallback).

#ifndef NEGICC_GREY_BALANCE_H
#define NEGICC_GREY_BALANCE_H

#include <string>
#include <vector>

#include "profiles/profile_bundle.h"

namespace negicc {

// Mid-grey green APD anchor of a bundle: the middle entry of density_brackets when present, else film_model's neutral
// dye amounts at log_exposure = 0 (clamped to its range) through row 1 of density_matrix[kDensityApd].film_to_measure,
// else the midpoint of grey_balance.apd[1].
double synthetic_mid_apd(const ProfileBundle& bundle);

// Parses a spektrafilm colour negative film JSON (info.stage "filming", info.type "negative", info.channel_model
// "color") into a FilmModel on the 1 nm spectral grid (380-780 nm), recording the longest wavelength with measured
// base and dye densities in out.measured_to_nm. Refuses interior spectral nulls, negative base density, and flat or
// non-monotonic characteristic curves. Never throws; returns false with the reason in err on failure.
bool parse_spektrafilm_film_model(const std::string& json_text, const std::string& fallback_id, FilmModel& out,
                                  std::string& err);

// Synthesises a print-balance DensityMatrix (light_to_film, neutral-slope film_to_measure scaled to typical APD green
// printing density, and m = film_to_measure * light_to_film) from film and the scanning light's 3-channel spectral
// response (380-780 nm at 1 nm). Returns false with the reason in err on failure.
bool synthesize_apd_density_matrix(const FilmModel& film, const std::vector<double> response[3], DensityMatrix& out,
                                   std::string& err);

// Synthesises strictly rising, finite GreyBalanceCurves (with out.synthesized = true) on [-0.50, +4.50] (step 0.01,
// 501 points) from film's neutral scale, the scanning light's spectral response, and film_to_apd (3x3 dye amounts ->
// APD / neutral density), treating the film as opaque beyond film.measured_to_nm (or reading across the whole
// 380-780 nm grid when measured_to_nm is infinite) and extrapolating linearly past flat toe or shoulder ends. When
// mid_light_out is non-null, writes the three channels' mid-grey light densities above base at log_exposure = 0
// (clamped to film.log_exposure).
bool synthesize_grey_balance_curves(const FilmModel& film, const std::vector<double> response[3],
                                    const double film_to_apd[9], GreyBalanceCurves& out, std::string& err,
                                    double* mid_light_out = nullptr);

// Estimates a film stock's bare-base RGB under the scanning light response[0..2]. When donor is non-null and carries
// both a measured film_base and film_model, scales donor->film_base_avg_d by the spectral transmittance ratio
// T_film[c] / T_donor[c] (cancelling per-channel LED power, sensor quantum efficiency, and white-panel spectrum);
// otherwise normalises bare-base transmittance under response[0..2] to peak 25000.
bool synthesize_film_base_colour(const FilmModel& film, const std::vector<double> response[3],
                                 const ProfileBundle* donor, double film_base_avg_d[3], float film_base_avg[3],
                                 int profile_film_base_rgb[3], std::string& err);

// Fills any missing density_matrix[kDensityApd], grey_balance, density_fit_json, and film-base colour ratio on a
// bundle that has film_model.present, using CIE D65 linear Rec.2020 responses when input_space is kRec2020Linear and
// light_source_json's led_spectra otherwise. Never throws; leaves bundle unchanged on failure.
bool synthesize_bundle_grey_balance(ProfileBundle& bundle, std::string& err, const ProfileBundle* donor = nullptr);

// Builds a bracketless print-only ProfileBundle (has_scene_profiles = false, has_standard_density = false,
// targets and density_brackets empty, donor_bundle_key = ref_bundle.key) from film and the camera/light setup of
// ref_bundle. Never throws; leaves out unchanged on failure.
bool make_unprofiled_film_bundle(const FilmModel& film, const std::string& key_stem, const std::string& source_path,
                                 const ProfileBundle& ref_bundle, ProfileBundle& out, std::string& err);

// Whether a --film_stock value selects the no-JSON generic C-41 baseline ("c41" or "generic_c41", case-insensitive).
bool is_generic_c41_stock(const std::string& name);

// Builds the no-JSON generic C-41 baseline print-only ProfileBundle (GenericC41-D65 or GenericC41-TriLED) from
// ref_bundle's C-41 film_model and scanning light. Never throws; leaves out unchanged on failure.
bool make_generic_c41_bundle(const ProfileBundle& ref_bundle, ProfileBundle& out, std::string& err);

// Whether a --film_stock value names a spektrafilm JSON file (contains '/' or '\\', or ends in ".json",
// case-insensitive, with a non-empty stem before ".json"; matches is_print_file).
bool is_film_stock_file(const std::string& name);

// Reads a spektrafilm film profile JSON file from disk into text and sets stem to its file name without directory and
// ".json". Returns false with the reason in err on failure.
bool read_film_stock_file(const std::string& path, std::string& text, std::string& stem, std::string& err);

// Synthesises a bracketless print-only ProfileBundle from a spektrafilm colour negative JSON for the scanning light and
// camera setup of ref_bundle. Never throws; leaves out unchanged on failure.
bool load_spektrafilm_film(const std::string& json_text, const std::string& id, const std::string& source_path,
                           const ProfileBundle& ref_bundle, ProfileBundle& out, std::string& err);

}  // namespace negicc

#endif  // NEGICC_GREY_BALANCE_H
