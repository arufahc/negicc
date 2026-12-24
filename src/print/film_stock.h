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

// Datasheet colour negative film stocks in spektrafilm JSON format (negicc.h includes it): the built-in stocks under
// 3rd_party/spektrafilm/films/ and any external spektrafilm film profile file passed to --film_stock, synthesised into
// a print-only ProfileBundle at runtime for print emulation.

#ifndef NEGICC_FILM_STOCK_H
#define NEGICC_FILM_STOCK_H

#include <string>
#include <vector>

#include "profiles/embedded_data.h"
#include "profiles/profile_bundle.h"

namespace negicc {

// A built-in datasheet colour negative film stock (3rd_party/spektrafilm/films/<id>.json).
struct BuiltinFilmStock {
  std::string id;    // stock id (info.stock, else file stem), e.g. "kodak_portra_800"
  std::string name;  // display name (info.name, else id), e.g. "Kodak Portra 800"
  std::string path;  // embedded path in print_data_files()
};

// Whether a --film_stock value names a file (a path containing '/' or '\\', or ending in ".json") rather than a
// built-in stock id.
bool is_film_stock_file(const std::string& name);

// Built-in datasheet colour negative film stocks (3rd_party/spektrafilm/films/*.json), sorted by id.
std::vector<BuiltinFilmStock> builtin_film_stocks();

// The embedded file of a built-in datasheet film stock matching id (case-insensitive on stem or info.stock), or null.
// When canonical_id is non-null, sets it to the stock's canonical id.
const EmbeddedFile* find_builtin_film_stock(const std::string& id, std::string* canonical_id = nullptr);

// Reads a spektrafilm film profile JSON file from disk into text and sets stem to its file name without directory and
// ".json". Returns false with the reason in err on failure.
bool read_film_stock_file(const std::string& path, std::string& text, std::string& stem, std::string& err);

// Synthesises a print-only ProfileBundle from a spektrafilm colour negative JSON (info.stage "filming", info.type
// "negative", info.channel_model "color") for the scanning light and camera setup of ref_bundle (TriLED with
// light_source.led_spectra, or white-light rec2020_linear under CIE D65).
//
// The resulting bundle has has_scene_profiles = false and has_standard_density = false: it supports print emulation
// (--print or the default print) and refuses --scene, --target, and standard density exports (-P statusm/rp180/apd).
// Leaves out unchanged on failure.
bool load_spektrafilm_film(const std::string& json_text, const std::string& id, const std::string& source_path,
                           const ProfileBundle& ref_bundle, ProfileBundle& out, std::string& err);

}  // namespace negicc

#endif  // NEGICC_FILM_STOCK_H
