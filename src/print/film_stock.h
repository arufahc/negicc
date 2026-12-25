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

// Built-in datasheet colour negative film stocks under 3rd_party/spektrafilm/films/ (negicc.h includes it).
// Runtime synthesis, external JSON loading, and the generic C-41 baseline live in print/grey_balance.h.

#ifndef NEGICC_FILM_STOCK_H
#define NEGICC_FILM_STOCK_H

#include <string>
#include <vector>

#include "print/grey_balance.h"
#include "profiles/embedded_data.h"
#include "profiles/profile_bundle.h"

namespace negicc {

// A built-in datasheet colour negative film stock embedded under 3rd_party/spektrafilm/films/.
// Keyed by its unique file stem (id), with human-readable display name from info.name (fallback to id).
struct BuiltinFilmStock {
  std::string id;             // unique file stem, e.g. "kodak_portra_800"
  std::string name;           // human-readable name from info.name, e.g. "Kodak Portra 800"
  std::string embedded_name;  // embedded table path, e.g. "3rd_party/spektrafilm/films/kodak_portra_800.json"
};

// All built-in spektrafilm colour negative film stocks embedded in the library, sorted by unique file stem (id).
std::vector<BuiltinFilmStock> builtin_film_stocks();

// Finds a built-in spektrafilm colour negative film stock by unique file stem (case-insensitive, without parsing JSON).
// Sets *canonical_id to the canonical stem id when non-null. Returns nullptr when no built-in film stock matches.
const EmbeddedFile* find_builtin_film_stock(const std::string& name, std::string* canonical_id = nullptr);

}  // namespace negicc

#endif  // NEGICC_FILM_STOCK_H
