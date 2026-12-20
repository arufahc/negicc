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

// The index of the data files built into neg_process (negicc.h includes it).

#ifndef NEGICC_EMBEDDED_DATA_H
#define NEGICC_EMBEDDED_DATA_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace negicc {

// ====================================================================================================================
// Embedded data: the data files built into neg_process
// ====================================================================================================================

// Data files built into neg_process (EMBED_FILES in the Makefile): the profile bundles under profiles/<Key>/
// (bundle.json and its ICC profiles), the DINOv3 intent adapters under models/dinov3-small_<stock>/ and the DINOv3
// backbone when it was exported before the build (models/dinov3-small/backbone.onnx, and backbone.engine in USE_CUDA=1
// builds), the neutral-patch head of the white-light curve fit (models/neutral_head/neutral_head.bin), the tone
// heads of the tone stage (models/tone_head/tone_head.bin) and the skin head of the skin stage
// (models/skin_head/skin_head.bin). Names are the files' paths in the repository, e.g.
// "profiles/Portra400-A7R4-TriLED/bundle.json" or "models/dinov3-small_portra400/adapter.onnx". The print materials'
// data is built into the library instead, in a table of the same entries (print_data_files, the print part of
// negicc.h).
struct EmbeddedFile {
  const char* name;
  const uint8_t* data;  // followed by a NUL byte
  size_t size;
};

// All embedded files, in build order.
std::vector<EmbeddedFile> list_embedded_files();

// The embedded file with this exact name, or null.
const EmbeddedFile* find_embedded_file(const std::string& name);

// The embedded profile bundle with this key ("Portra400-A7R4-TriLED", ignoring case), or null. bundle_dir
// receives its directory ("profiles/Portra400-A7R4-TriLED"), which holds its ICC profiles.
const EmbeddedFile* find_embedded_bundle(const std::string& key, std::string& bundle_dir);

// The key of the embedded bundle of a film stock ("portra400") and scanning light ("tri" for the narrowband RGB
// LED, "d65" for white light): the one named "<Stock>-<camera>-<Light>", e.g. "Portra400-A7R4-TriLED". Empty, with
// the reason in error, when the light is unknown or no single bundle matches.
std::string embedded_bundle_key(const std::string& film_stock, const std::string& light_source, std::string& error);

// Keys of the embedded profile bundles.
std::vector<std::string> list_embedded_bundles();

// The embedded intent adapter for a profile bundle, or null. Resolution follows the station's
// resolve_model_for_profile: models/dinov3-small_<BundleKey>, then models/dinov3-small_<bundlekey>, then
// models/dinov3-small_<stock>, then models/dinov3-small_portra400. adapter_dir receives the directory used.
// A path (an ICC profile inside a bundle's directory, e.g. profiles/Ektar100-A7R4-D65/Target_4.icc) is tried by its
// file name and then by each directory above it, and each name also by the embedded adapters' stock names it starts
// with once lowercased with everything but letters and digits dropped, before the portra400 fallback. fell_back
// (when given) is set when only that fallback matched.
const EmbeddedFile* find_embedded_adapter(const std::string& profile_name, std::string& adapter_dir,
                                          bool* fell_back = nullptr);

// The DINOv3 backbone built in: its TensorRT engine (backbone.engine) when trt_engine, else its ONNX model
// (backbone.onnx). Null when the build has none.
const EmbeddedFile* find_embedded_backbone(bool trt_engine);

struct ProfileBundle;  // the profile bundle part of negicc.h
// Loads the built-in profile bundle with this key (embedded_bundle_key). False when none has that key.
bool load_embedded_bundle(const std::string& key, ProfileBundle& bundle);

}  // namespace negicc

#endif  // NEGICC_EMBEDDED_DATA_H
