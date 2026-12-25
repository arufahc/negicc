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

// Built-in spektrafilm colour negative film stock discovery (film_stock.h).

#include "print/film_stock.h"

#include <algorithm>
#include <cctype>
#include <string>
#include <vector>

#include "nlohmann/json.hpp"
#include "print/print_material.h"

namespace negicc {

namespace {

constexpr const char* kFilmEmbedPrefix = "3rd_party/spektrafilm/films/";

std::string lower_ascii(std::string s) {
  for (char& ch : s) ch = (char)std::tolower((unsigned char)ch);
  return s;
}

bool ends_with_ci(const std::string& s, const std::string& suffix) {
  if (s.size() < suffix.size()) return false;
  const size_t off = s.size() - suffix.size();
  for (size_t i = 0; i < suffix.size(); ++i) {
    if (std::tolower((unsigned char)s[off + i]) != std::tolower((unsigned char)suffix[i])) return false;
  }
  return true;
}

std::string film_embed_stem(const std::string& path) {
  const size_t slash = path.find_last_of("/\\");
  std::string name = slash == std::string::npos ? path : path.substr(slash + 1);
  if (name.size() > 5 && ends_with_ci(name, ".json")) name.resize(name.size() - 5);
  return name;
}

bool is_embedded_film_json(const std::string& name) {
  const size_t pfx_len = std::char_traits<char>::length(kFilmEmbedPrefix);
  return name.size() > pfx_len + 5 && name.compare(0, pfx_len, kFilmEmbedPrefix) == 0 && ends_with_ci(name, ".json");
}

}  // namespace

std::vector<BuiltinFilmStock> builtin_film_stocks() {
  std::vector<BuiltinFilmStock> out;
  for (const EmbeddedFile& f : print_data_files()) {
    const std::string path = f.name ? f.name : "";
    if (!is_embedded_film_json(path)) continue;
    const std::string stem = film_embed_stem(path);
    std::string disp = stem;
    const std::string text(reinterpret_cast<const char*>(f.data), f.size);
    const nlohmann::json j = nlohmann::json::parse(text, nullptr, false);
    if (j.is_object() && j.contains("info") && j["info"].is_object() && j["info"].contains("name") &&
        j["info"]["name"].is_string()) {
      const std::string n = j["info"]["name"].get<std::string>();
      if (!n.empty()) disp = n;
    }
    out.push_back(BuiltinFilmStock{stem, disp, path});
  }
  std::sort(out.begin(), out.end(),
            [](const BuiltinFilmStock& a, const BuiltinFilmStock& b) { return a.id < b.id; });
  return out;
}

const EmbeddedFile* find_builtin_film_stock(const std::string& name, std::string* canonical_id) {
  if (name.empty()) return nullptr;
  static const std::vector<EmbeddedFile> files = print_data_files();
  const std::string want = lower_ascii(name);
  for (const EmbeddedFile& f : files) {
    const std::string path = f.name ? f.name : "";
    if (!is_embedded_film_json(path)) continue;
    const std::string stem = film_embed_stem(path);
    if (lower_ascii(stem) == want) {
      if (canonical_id) *canonical_id = stem;
      return &f;
    }
  }
  return nullptr;
}

}  // namespace negicc
