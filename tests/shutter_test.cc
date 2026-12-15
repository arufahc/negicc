#include "negicc.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>
#include <unistd.h>

using namespace negicc;

// Undefined behaviour (a signed shift, a float-to-int cast out of range) ends the test instead of being reported only.
extern "C" const char* __ubsan_default_options() { return "halt_on_error=1:print_stacktrace=1"; }

#define CHECK(cond)                                                                 \
  do {                                                                              \
    if (!(cond)) {                                                                  \
      std::fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      std::abort();                                                                 \
    }                                                                               \
  } while (0)

static void expect_throws(const std::string& s) {
  bool threw = false;
  try {
    (void)shutter_to_seconds_d(s);
  } catch (const std::invalid_argument&) {
    threw = true;
  } catch (const std::out_of_range&) {
    threw = true;
  }
  if (!threw) {
    std::fprintf(stderr, "Expected shutter_to_seconds_d(\"%s\") to throw\n", s.c_str());
    std::abort();
  }
}

// The negicc tree whose shipped bundles the bundle tests read: $NEGICC_DIR, else the current directory (the tree's
// root, where make test runs the test).
static std::string negicc_dir() {
  const char* d = std::getenv("NEGICC_DIR");
  return d && *d ? d : ".";
}

static std::vector<uint8_t> read_bytes(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  CHECK(in.is_open());
  return std::vector<uint8_t>(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

static std::string base64(const std::vector<uint8_t>& b) {
  static const char* A = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  for (size_t i = 0; i < b.size(); i += 3) {
    const uint32_t n = (uint32_t)b[i] << 16 | (i + 1 < b.size() ? (uint32_t)b[i + 1] << 8 : 0) |
                       (i + 2 < b.size() ? (uint32_t)b[i + 2] : 0);
    out += A[n >> 18 & 63];
    out += A[n >> 12 & 63];
    out += i + 1 < b.size() ? A[n >> 6 & 63] : '=';
    out += i + 2 < b.size() ? A[n & 63] : '=';
  }
  return out;
}

// Loads a shipped bundle's JSON after edit() changes it, with its ICC files read from the bundle's directory. Returns
// the loader's error, or "" when it loads.
static std::string load_edited(const std::string& key, const std::function<void(nlohmann::json&)>& edit,
                               ProfileBundle* out = nullptr) {
  const std::string dir = negicc_dir() + "/profiles/" + key;
  const std::vector<uint8_t> raw = read_bytes(dir + "/bundle.json");
  nlohmann::json j = nlohmann::json::parse(raw.begin(), raw.end());
  edit(j);
  const std::string text = j.dump();
  try {
    ProfileBundle b;
    load_profile_bundle_from_memory(text.data(), text.size(), key, [dir](const std::string& name,
                                                                         std::vector<uint8_t>& bytes) {
      std::ifstream in(dir + "/" + name, std::ios::binary);
      if (!in.is_open()) return false;
      bytes.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
      return true;
    }, b);
    if (out) *out = std::move(b);
  } catch (const std::exception& e) {
    return e.what();
  }
  return "";
}

// A bundle with this value is refused, and the error names the field.
static void expect_refused(const std::string& key, const std::function<void(nlohmann::json&)>& edit,
                           const std::string& field) {
  const std::string err = load_edited(key, edit);
  if (err.find(field) == std::string::npos) {
    std::fprintf(stderr, "Expected %s with a bad %s to be refused naming it; got \"%s\"\n", key.c_str(),
                 field.c_str(), err.c_str());
    std::abort();
  }
}

// negicc #266: every value the conversion divides by, multiplies every pixel by or casts is checked when the bundle
// is loaded, and the inline (base64) ICC profiles decode without a signed overflow.
static void bundle_value_tests() {
  const char* keys[] = {"Portra400-A7R4-TriLED", "Portra160-A7R4-TriLED", "Ektar100-A7R4-TriLED",
                        "Portra400-A7R4-D65", "Portra160-A7R4-D65", "Ektar100-A7R4-D65"};
  // Every shipped bundle loads as it is, from its file, with its film model.
  for (const char* key : keys) {
    ProfileBundle b;
    load_profile_bundle(negicc_dir() + "/profiles/" + key + "/bundle.json", b);
    CHECK(!b.targets.empty() && b.has_film_base && b.film_model.present);
  }
  const std::string tri = "Portra400-A7R4-TriLED", white = "Portra400-A7R4-D65";

  // The brackets' ICC profiles inline as base64 (as the companion application writes a bundle) decode to the files'
  // bytes.
  ProfileBundle inl;
  CHECK(load_edited(tri, [&](nlohmann::json& j) {
    for (auto& t : j["targets"]) {
      const std::string name = t["icc_profile"].get<std::string>();
      t.erase("icc_profile");
      t["icc_profile_base64"] = base64(read_bytes(negicc_dir() + "/profiles/" + tri + "/" + name));
    }
  }, &inl).empty());
  CHECK(inl.targets.size() == 7);
  for (const BundleTarget& t : inl.targets) {
    CHECK(t.icc_bytes == read_bytes(negicc_dir() + "/profiles/" + tri + "/Target_" + std::to_string(t.index + 1) +
                                    ".icc"));
  }

  // Each value below refuses the bundle, the error naming the field. A value is checked in the type the conversion
  // uses it in (a float matrix, a float ratio, an int); a field given with a type the loader cannot use is refused,
  // not taken as left out.
  using Edit = std::function<void(nlohmann::json&)>;
  auto set = [](std::vector<std::string> path, nlohmann::json v) -> Edit {
    return [path, v](nlohmann::json& j) {
      nlohmann::json* n = &j;
      for (const std::string& k : path) n = k[0] == '#' ? &(*n)[std::stoul(k.substr(1))] : &(*n)[k];
      *n = v;
    };
  };
  const nlohmann::json null_v = nullptr;
  struct Case { std::string key; Edit edit; std::string field; };
  const std::string bracket = [&] {
    const std::vector<uint8_t> raw = read_bytes(negicc_dir() + "/profiles/" + tri + "/bundle.json");
    return nlohmann::json::parse(raw.begin(), raw.end())["density_matrices"]["brackets"]["targets"].begin().key();
  }();
  const std::string bat = "density_matrices.brackets.targets." + bracket;
  std::vector<Case> refused = {
      // The level the film base is scaled to: a 16-bit code, in [1, 65535].
      {tri, set({"normalization_target"}, -55000.0), "normalization_target"},
      {tri, set({"normalization_target"}, 0.0), "normalization_target"},
      {tri, set({"normalization_target"}, 0.5), "normalization_target"},
      {tri, set({"normalization_target"}, 1e-50), "normalization_target"},
      {tri, set({"normalization_target"}, 1e-320), "normalization_target"},
      {tri, set({"normalization_target"}, 65536.0), "normalization_target"},
      {tri, set({"normalization_target"}, true), "normalization_target"},
      {tri, set({"normalization_target"}, "55000"), "normalization_target"},
      {tri, set({"normalization_target"}, null_v), "normalization_target"},
      // The film base: an object; each channel's mean rounds to an int from 1 to INT_MAX.
      {tri, set({"film_base"}, 5), "film_base"},
      {tri, set({"film_base"}, null_v), "film_base"},
      {tri, set({"film_base", "r", "avg"}, 1e300), "film_base.r.avg"},
      {tri, set({"film_base", "r", "avg"}, 3e9), "film_base.r.avg"},
      {tri, set({"film_base", "r", "avg"}, 0.0), "film_base.r.avg"},
      {tri, set({"film_base", "r", "avg"}, -1.0), "film_base.r.avg"},
      {tri, set({"film_base", "r", "avg"}, 0.4), "film_base.r.avg"},
      {tri, set({"film_base", "r", "avg"}, 1e-300), "film_base.r.avg"},
      {tri, set({"film_base", "r", "avg"}, "9000"), "film_base.r.avg"},
      {white, set({"film_base", "b", "avg"}, 1e300), "film_base.b.avg"},
      {white, set({"film_base", "b", "avg"}, 0.0), "film_base.b.avg"},
      {tri, [](nlohmann::json& j) { j["film_base"]["g"].erase("avg"); }, "film_base.g.avg"},
      {tri, set({"film_base", "iso"}, null_v), "film_base.iso"},
      {tri, set({"film_base", "iso"}, "bad"), "film_base.iso"},
      {tri, set({"film_base", "iso"}, false), "film_base.iso"},
      {tri, set({"film_base", "shutter"}, null_v), "film_base.shutter"},
      // The exposures (shutter x ISO / 100): positive floats.
      {tri, set({"film_base", "iso"}, -100.0), "film base's exposure"},
      {tri, set({"film_base", "iso"}, 0.0), "film base's exposure"},
      {tri, set({"film_base", "iso"}, 1e300), "film base's exposure"},
      {tri, set({"film_base", "shutter"}, "1e300"), "film base's exposure"},
      {tri, set({"targets", "#3", "iso"}, -100.0), "exposure of target Target 4"},
      {tri, set({"targets", "#3", "iso"}, 0.0), "exposure of target Target 4"},
      {tri, set({"targets", "#3", "iso"}, 1e300), "exposure of target Target 4"},
      {tri, set({"targets", "#0", "shutter"}, "1e-300"), "exposure of target Target 1"},
      {tri, set({"targets", "#0", "shutter"}, 1e-300), "exposure of target Target 1"},
      // A bracket's fields, given with a type that cannot be used.
      {tri, set({"targets", "#3"}, 5), "targets[3]"},
      {tri, set({"targets", "#0", "shutter"}, null_v), "targets[0].shutter"},
      {tri, set({"targets", "#0", "shutter"}, false), "targets[0].shutter"},
      {tri, set({"targets", "#0", "shutter"}, nlohmann::json::array()), "targets[0].shutter"},
      {tri, set({"targets", "#1", "iso"}, "100"), "targets[1].iso"},
      {tri, set({"targets", "#1", "iso"}, true), "targets[1].iso"},
      {tri, set({"targets", "#1", "iso"}, null_v), "targets[1].iso"},
      {tri, set({"targets", "#2", "target_ev"}, "0"), "targets[2].target_ev"},
      {tri, set({"targets", "#2", "ev"}, null_v), "targets[2].ev"},
      {tri, set({"targets", "#2", "name"}, 5), "targets[2].name"},
      {tri, set({"targets", "#2", "patches"}, nlohmann::json::array()), "targets[2].patches"},
      {tri, set({"targets", "#2", "patches", "gs0"}, 5), "targets[2].patches.gs0"},
      {tri, set({"targets", "#2", "patches", "gs0", "g"}, "980"), "targets[2].patches.gs0.g"},
      {tri, set({"targets", "#2", "patches", "gs0", "g"}, -1e300), "targets[2].patches.gs0.g"},
      {tri, set({"targets", "#2", "profcheck_output"}, 3), "targets[2].profcheck_output"},
      {tri, set({"targets", "#2", "icc_profile"}, 7), "targets[2].icc_profile"},
      // The crosstalk correction: an invertible 3x3 within float range, its float determinant a normal float; a matrix
      // given that is not one is not dropped.
      {tri, set({"crosstalk_profile"}, 5), "crosstalk_profile"},
  };
  for (const char* m : {"[[0,0,0],[0,0,0],[0,0,0]]", "[[1,2,3],[2,4,6],[0,0,1]]", "[[1e300,0,0],[0,1,0],[0,0,1]]",
                        "[[1,0],[0,1]]", "\"identity\"", "[[1e-50,0,0],[0,1e-50,0],[0,0,1e-50]]",
                        "[[1,1,0],[1,1.000000000001,0],[0,0,1]]", "[[1e-20,0,0],[0,1e-20,0],[0,0,1]]"}) {
    refused.push_back({tri, set({"crosstalk_profile", "crosstalk_correction_matrix"}, nlohmann::json::parse(m)),
                       "crosstalk correction matrix"});
  }
  // Exactly dependent rows of general values: their determinant is computed as rounding residue, not 0, so it is
  // compared with the rounding error of its own computation.
  refused.push_back({tri, [](nlohmann::json& j) {
                       nlohmann::json& m = j["crosstalk_profile"]["crosstalk_correction_matrix"];
                       m[0] = m[1];
                     }, "crosstalk correction matrix"});
  refused.push_back({tri, [](nlohmann::json& j) {
                       nlohmann::json& m = j["crosstalk_profile"]["crosstalk_correction_matrix"];
                       for (int c = 0; c < 3; ++c) m[2][c] = 2.0 * m[0][c].get<double>();
                     }, "crosstalk correction matrix"});
  // The density blocks: objects; a bracket's slopes three positive numbers, its tilt and mid grey three numbers; the
  // matrix applied (film_to_measure times light_to_film) finite.
  refused.push_back({tri, set({"density_matrices"}, 5), "density_matrices"});
  refused.push_back({tri, set({"density_matrices", "brackets"}, nlohmann::json::array()), "density_matrices.brackets"});
  refused.push_back({tri, set({"density_matrices", "brackets", "targets", bracket}, 5), bat});
  refused.push_back({tri, set({"density_matrices", "brackets", "targets", bracket, "slopes"},
                              nlohmann::json::parse("[1,0,1]")), bat + ".slopes"});
  refused.push_back({tri, set({"density_matrices", "brackets", "targets", bracket, "grey_relative"}, 1),
                     bat + ".grey_relative"});
  refused.push_back({tri, set({"density_matrices", "brackets", "targets", bracket, "grey_relative", "b"}, "x"),
                     bat + ".grey_relative.b"});
  refused.push_back({tri, set({"density_matrices", "brackets", "targets", bracket, "grey_light_density"},
                              nlohmann::json::parse("[1,2]")), bat + ".grey_light_density"});
  refused.push_back({tri, [](nlohmann::json& j) {
    j["density_matrices"]["light_to_film"]["matrix"] = nlohmann::json::parse("[[1e300,0,0],[0,1,0],[0,0,1]]");
    j["density_matrices"]["status_m"]["film_to_measure"] = nlohmann::json::parse("[[1e300,0,0],[0,1,0],[0,0,1]]");
  }, "the product of film_to_measure and light_to_film is not finite"});
  for (const Case& c : refused) expect_refused(c.key, c.edit, c.field);

  // At the limits, and the forms that stay accepted.
  CHECK(load_edited(tri, set({"normalization_target"}, 1.0)).empty());
  CHECK(load_edited(tri, set({"normalization_target"}, 65535.0)).empty());
  CHECK(load_edited(tri, set({"film_base", "r", "avg"}, 0.5)).empty());
  CHECK(load_edited(tri, set({"crosstalk_profile", "crosstalk_correction_matrix"},
                             nlohmann::json::parse("[[1e-12,0,0],[0,1e-12,0],[0,0,1e-12]]"))).empty());
  // A shutter given as a number of seconds is read with every digit.
  ProfileBundle num_shutter;
  CHECK(load_edited(tri, set({"targets", "#0", "shutter"}, 1.4e-6), &num_shutter).empty());
  CHECK(std::fabs(num_shutter.targets[0].exposure_s - 1.4e-6f) < 1e-12f);
  ProfileBundle no_matrix;
  CHECK(load_edited(tri, [](nlohmann::json& j) { j["crosstalk_profile"]["crosstalk_correction_matrix"] = nullptr; },
                    &no_matrix).empty());
  CHECK(!no_matrix.has_crosstalk);
}

// A little-endian TIFF whose EXIF IFD holds the entries given (tag, type, count, value or offset), with extra bytes
// after the IFDs at offset 8 + 18 + 2 + 12 n + 4 (where a value's offset points), written to a temporary file.
struct ExifEntry { uint16_t tag, type; uint32_t count, value; };
static std::vector<uint8_t> exif_tiff(const std::vector<ExifEntry>& es, const std::vector<uint8_t>& extra) {
  std::vector<uint8_t> b = {'I', 'I', 42, 0, 8, 0, 0, 0};
  auto u16 = [&b](uint32_t v) { b.push_back(v & 255); b.push_back(v >> 8 & 255); };
  auto u32 = [&](uint32_t v) { u16(v & 0xFFFF); u16(v >> 16); };
  u16(1);                                   // IFD0: the EXIF IFD's pointer only
  u16(0x8769); u16(4); u32(1); u32(8 + 18);
  u32(0);
  u16((uint32_t)es.size());                 // the EXIF IFD at 26
  for (const ExifEntry& e : es) { u16(e.tag); u16(e.type); u32(e.count); u32(e.value); }
  u32(0);
  b.insert(b.end(), extra.begin(), extra.end());
  return b;
}
static std::string write_temp(const std::vector<uint8_t>& bytes) {
  char name[] = "/tmp/negicc_exif_XXXXXX";
  const int fd = mkstemp(name);
  CHECK(fd >= 0);
  CHECK(write(fd, bytes.data(), bytes.size()) == (ssize_t)bytes.size());
  close(fd);
  return name;
}
static void read_exif(const std::vector<uint8_t>& file, bool& got, double& shutter, double& iso) {
  const std::string p = write_temp(file);
  shutter = 0.125;
  iso = 100;   // the caller's defaults
  got = read_exif_exposure_d(p, shutter, iso);
  std::remove(p.c_str());
}

// negicc #313 item 3 and #318 item 1: the EXIF reader takes ExposureTime only as a RATIONAL above 0 and an ISO only
// above 0, reads a SHORT ISO of count 2 held in its entry, and steps over a RAF JPEG's fill bytes. Before: 0/1 read as
// a shutter of 0 (true); an ISO of 0 replaced the default; a count-2 ISO was read at its value taken as an offset; a
// SRATIONAL was read as a RATIONAL; a fill byte ended the search for the EXIF block.
static void exif_reader_tests() {
  const size_t extra_at = 8 + 18 + 2 + 12 * 2 + 4;   // two entries
  auto rational = [](uint32_t num, uint32_t den) {
    std::vector<uint8_t> v(8);
    for (int i = 0; i < 4; ++i) { v[i] = num >> (8 * i) & 255; v[4 + i] = den >> (8 * i) & 255; }
    return v;
  };
  bool got;
  double sh, iso;
  read_exif(exif_tiff({{0x829A, 5, 1, (uint32_t)extra_at}, {0x8827, 3, 1, 400}}, rational(1, 60)), got, sh, iso);
  CHECK(got && std::fabs(sh - 1.0 / 60) < 1e-15 && iso == 400);
  read_exif(exif_tiff({{0x829A, 5, 1, (uint32_t)extra_at}, {0x8827, 3, 1, 0}}, rational(0, 1)), got, sh, iso);
  CHECK(!got && sh == 0.125 && iso == 100);
  read_exif(exif_tiff({{0x829A, 10, 1, (uint32_t)extra_at}, {0x8827, 3, 2, 400}}, rational(0xFFFFFFC4u, 1)), got, sh,
            iso);   // a SRATIONAL of -60/1, and ISO 400, 0 as two SHORTs in the entry
  CHECK(!got && sh == 0.125 && iso == 400);
  // A RAF: its embedded JPEG (offset and length big-endian at byte 84) with a fill byte before the APP1 Exif block.
  const std::vector<uint8_t> tiff = exif_tiff({{0x829A, 5, 1, (uint32_t)extra_at}, {0x8827, 3, 1, 200}},
                                              rational(1, 250));
  std::vector<uint8_t> raf(100, 0);
  const char* magic = "FUJIFILMCCD-RAW ";
  std::copy(magic, magic + 16, raf.begin());
  std::vector<uint8_t> jpeg = {0xFF, 0xD8, 0xFF, 0xFF, 0xE1};
  const size_t app1_len = 2 + 6 + tiff.size();
  jpeg.push_back(app1_len >> 8 & 255);
  jpeg.push_back(app1_len & 255);
  const char* exif = "Exif\0\0";
  jpeg.insert(jpeg.end(), exif, exif + 6);
  jpeg.insert(jpeg.end(), tiff.begin(), tiff.end());
  jpeg.push_back(0xFF);
  jpeg.push_back(0xD9);
  const uint32_t off = (uint32_t)raf.size(), len = (uint32_t)jpeg.size();
  for (int i = 0; i < 4; ++i) { raf[84 + i] = off >> (24 - 8 * i) & 255; raf[88 + i] = len >> (24 - 8 * i) & 255; }
  raf.insert(raf.end(), jpeg.begin(), jpeg.end());
  read_exif(raf, got, sh, iso);
  CHECK(got && std::fabs(sh - 1.0 / 250) < 1e-15 && iso == 200);
}

// negicc #313 item 1: a film profile whose float cLUT holds a value that is not finite is refused. (A file's AToB0
// holds a 16-bit cLUT; a float one is an in-memory profile's.) Before: parsed, with NaN and +inf in its table.
static void film_profile_float_clut_test() {
  cmsHPROFILE h = cmsCreateProfilePlaceholder(nullptr);
  cmsSetProfileVersion(h, 4.3);
  cmsSetDeviceClass(h, cmsSigInputClass);
  cmsSetColorSpace(h, cmsSigRgbData);
  cmsSetPCS(h, cmsSigXYZData);
  cmsToneCurve* id = cmsBuildGamma(nullptr, 1.0);
  cmsToneCurve* c3[3] = {id, id, id};
  float tab[2 * 2 * 2 * 3];
  for (float& v : tab) v = 0.5f;
  ParsedFilmProfile prof;
  for (float bad : {NAN, INFINITY, 0.25f}) {
    tab[0] = bad;
    cmsPipeline* p = cmsPipelineAlloc(nullptr, 3, 3);
    cmsPipelineInsertStage(p, cmsAT_END, cmsStageAllocToneCurves(nullptr, 3, c3));
    cmsPipelineInsertStage(p, cmsAT_END, cmsStageAllocCLutFloat(nullptr, 2, 3, 3, tab));
    cmsPipelineInsertStage(p, cmsAT_END, cmsStageAllocToneCurves(nullptr, 3, c3));
    cmsWriteTag(h, cmsSigAToB0Tag, p);
    cmsPipelineFree(p);
    CHECK(parse_film_profile_pipeline(h, prof) == std::isfinite(bad));
  }
  cmsFreeToneCurve(id);
  cmsCloseProfile(h);
}

// negicc #313 item 3: a crosstalk row of fewer than three coefficients is refused. Before: read past the vector.
static void correction_matrix_rows_test() {
  float m[9];
  bool threw = false;
  try {
    adjust_correction_matrix({1, 0}, {0, 1, 0}, {0, 0, 1}, 1, 1, 1, {1000, 1000, 1000}, {1000, 1000, 1000}, m);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  CHECK(threw);
}

// negicc #313 item 2 and #318 item 2: a patch's green at or below 0 refuses the bundle; grey balance curves whose
// column is an object, or whose last node overflows, are left out. Before: loaded (an infinite or NaN enclosure; a
// NaN print transform).
static void bundle_patch_and_grey_balance_tests() {
  const std::string tri = "Portra400-A7R4-TriLED";
  auto first_patch = [&] {
    const std::vector<uint8_t> raw = read_bytes(negicc_dir() + "/profiles/" + tri + "/bundle.json");
    return nlohmann::json::parse(raw.begin(), raw.end())["targets"][0]["patches"].begin().key();
  }();
  for (double g : {-5.0, 0.0, 1e-50}) {
    expect_refused(tri, [&](nlohmann::json& j) { j["targets"][0]["patches"][first_patch]["g"] = g; },
                   "patches." + first_patch + ".g");
  }
  ProfileBundle b;
  CHECK(load_edited(tri, [](nlohmann::json&) {}, &b).empty() && b.grey_balance.present);
  CHECK(load_edited(tri, [](nlohmann::json& j) {
          nlohmann::json& g = j["density_matrices"]["grey_balance_curves"];
          g["light_density_start"] = -1e308;
          g["light_density_step"] = 1e308;
        }, &b).empty() && !b.grey_balance.present);
  CHECK(load_edited(tri, [](nlohmann::json& j) {
          nlohmann::json& col = j["density_matrices"]["grey_balance_curves"]["apd"][0];
          nlohmann::json obj = nlohmann::json::object();
          for (size_t i = 0; i < col.size(); ++i) obj["x" + std::to_string(100000 + i)] = col[i];
          col = obj;
        }, &b).empty() && !b.grey_balance.present);
}

int main(int argc, char** argv) {
  if (argc > 1) {   // one group of the input checks by name
    const std::string t = argv[1];
    if (t == "exif") exif_reader_tests();
    else if (t == "float_clut") film_profile_float_clut_test();
    else if (t == "rows") correction_matrix_rows_test();
    else if (t == "patch_grey") bundle_patch_and_grey_balance_tests();
    else return std::fprintf(stderr, "unknown test %s\n", t.c_str()), 2;
    std::printf("shutter_test %s: passed.\n", t.c_str());
    return 0;
  }
  CHECK(std::fabs(shutter_to_seconds_d("1/8s") - 0.125) < 1e-12);
  CHECK(std::fabs(shutter_to_seconds_d("1/8") - 0.125) < 1e-12);
  CHECK(std::fabs(shutter_to_seconds_d("0.4s") - 0.4) < 1e-12);
  CHECK(std::fabs(shutter_to_seconds_d("2") - 2.0) < 1e-12);
  CHECK(std::fabs(shutter_to_seconds_d("  1/125s \n") - 0.008) < 1e-12);
  CHECK(std::fabs(shutter_to_seconds("1/4s") - 0.25f) < 1e-6f);

  const char* bad_inputs[] = {
      "", "   ", "s", "ss", "0", "0s", "0.0", "-1", "-0.5s", "1/0", "1/0s",
      "0/8", "-1/8", "1/-8", "nan", "NaN", "inf", "-inf", "infinity",
      "1/8x", "abc", "1/", "/8", "1/2/3", "0x10", "1_000", "1e", "+",
  };
  for (const char* bad : bad_inputs) {
    expect_throws(bad);
  }

  // Verify parse_profile_bundle rejects invalid film_base.shutter and target.shutter.
  const std::string bad_fb_json = R"({
    "input_space": "camera_raw_rgb",
    "film_base": {"r": {"avg": 1000}, "g": {"avg": 1000}, "b": {"avg": 1000}, "shutter": "0", "iso": 100},
    "targets": [{"name": "Target 1", "shutter": "1/8s", "iso": 100}]
  })";
  bool fb_threw = false;
  try {
    ProfileBundle b;
    load_profile_bundle_from_memory(bad_fb_json.data(), bad_fb_json.size(), "bad_fb.json",
                                    [](const std::string&, std::vector<uint8_t>&) { return false; }, b);
  } catch (const std::exception&) {
    fb_threw = true;
  }
  CHECK(fb_threw);

  bundle_value_tests();
  exif_reader_tests();
  film_profile_float_clut_test();
  correction_matrix_rows_test();
  bundle_patch_and_grey_balance_tests();

  std::printf("shutter_test: all assertions passed.\n");
  return 0;
}
