// Explicit input colour profile (--input_profile) and refusal of untagged 16-bit RGB TIFFs under d65 (issue #677).
//
// 1. Built-in name detection and validation (is_builtin_input_profile, validate_input_profile):
//    - Accepts srgb, srgb-g10 / srgb-linear, rec2020, rec2020-g10 / rec2020-linear, clay, large, and valid RGB ICC files;
//    - Refuses unknown names, missing files, directories, corrupt files, and non-RGB (Gray) ICC profiles.
// 2. to_linear_rec2020 conversions and refusals:
//    - Refuses untagged 16-bit RGB images when input_profile is empty, naming --input_profile and --light_source tri;
//    - Keeps untagged 8-bit images as sRGB and ICC-tagged images via their embedded ICC;
//    - Refuses --input_profile when an embedded ICC profile is already present (both 8-bit and 16-bit);
//    - Verifies rec2020-g10 / rec2020-linear identity, exact ITU-R BT.2020-2 inverse OETF for rec2020 (toe, knee,
//      midtone, pure primaries, black/white), bit-for-bit match of srgb / srgb-g10 / clay / large / external ICC path
//      against embedded ICC conversion, and 1-thread vs 4-thread determinism.
// 3. End-to-end CLI, pipeline validation, and sidecar recording:
//    - Refuses untagged 16-bit TIFF under d65 without --input_profile, accepts under tri without --input_profile,
//      refuses --input_profile under tri, refuses --input_profile on ICC-tagged TIFF, accepts untagged 8-bit TIFF under
//      d65 without --input_profile, refuses --input_profile on RAW / three captures / --material virtual / empty value /
//      -o overwrite of external ICC file;
//    - Verifies used.decode.input_profile, cli_equivalent (--input_profile), result_args canonicalization,
//      inputs.option_files fingerprinting for external ICC paths (and non-fingerprinting for built-in names), and
//      sidecar cache invalidation on external ICC edit or --input_profile change.

#include "cli/cli_internal.h"
#include "cli/options.h"
#include "cli/pipeline.h"
#include "input/rgb_input.h"
#include "negicc.h"
#include "output/sidecar.h"

#include <lcms2.h>
#include <omp.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

namespace {

#include "elle_icc_profiles/ClayRGB_elle_V2_g22.h"
#include "elle_icc_profiles/LargeRGB_elle_V2_g18.h"
#include "elle_icc_profiles/sRGB_elle_V2_g10.h"
#include "elle_icc_profiles/sRGB_elle_V2_srgbtrc.h"

namespace fs = std::filesystem;
using namespace negicc;

int g_fail = 0;

void check(bool ok, const std::string& what) {
  if (!ok) {
    std::printf("FAIL %s\n", what.c_str());
    g_fail = 1;
  }
}

std::string make_temp_dir() {
  const char* env_tmp = std::getenv("TMPDIR");
  const std::string base = (env_tmp && env_tmp[0]) ? std::string(env_tmp) : "/tmp";
  std::string tmpl = base + "/input_profile_test_XXXXXX";
  std::vector<char> buf(tmpl.begin(), tmpl.end());
  buf.push_back('\0');
  char* dir = mkdtemp(buf.data());
  return dir ? std::string(dir) : std::string();
}

bool write_bytes(const std::string& path, const void* data, size_t len) {
  std::ofstream f(path, std::ios::binary);
  if (!f) return false;
  f.write(reinterpret_cast<const char*>(data), (std::streamsize)len);
  return f.good();
}

std::vector<uint8_t> save_icc_bytes(cmsHPROFILE p) {
  cmsUInt32Number bytes = 0;
  if (!p || !cmsSaveProfileToMem(p, nullptr, &bytes) || bytes == 0) return {};
  std::vector<uint8_t> out(bytes);
  if (!cmsSaveProfileToMem(p, out.data(), &bytes)) return {};
  return out;
}

// Writes a minimal uncompressed 8- or 16-bit RGB baseline TIFF, optionally embedding an ICC profile.
bool write_rgb_tiff(const std::string& path, int w, int h, int bits, const void* data, size_t data_bytes,
                    const std::vector<uint8_t>& icc = {}) {
  std::ofstream f(path, std::ios::binary);
  if (!f) return false;
  auto put16 = [&](uint16_t v) {
    uint8_t b[2] = {(uint8_t)(v & 0xff), (uint8_t)(v >> 8)};
    f.write(reinterpret_cast<const char*>(b), 2);
  };
  auto put32 = [&](uint32_t v) {
    uint8_t b[4] = {(uint8_t)(v & 0xff), (uint8_t)((v >> 8) & 0xff), (uint8_t)((v >> 16) & 0xff),
                    (uint8_t)((v >> 24) & 0xff)};
    f.write(reinterpret_cast<const char*>(b), 4);
  };
  auto put_entry = [&](uint16_t tag, uint16_t type, uint32_t count, uint32_t val) {
    put16(tag);
    put16(type);
    put32(count);
    put32(val);
  };

  const uint16_t n_entries = (uint16_t)(10 + (icc.empty() ? 0 : 1));
  const uint32_t ifd_off = 8;
  const uint32_t bps_off = ifd_off + 2 + 12 * n_entries + 4;
  const uint32_t icc_off = bps_off + 6;
  const uint32_t icc_pad = (uint32_t)((icc.size() + 1) & ~size_t(1));
  const uint32_t data_off = icc_off + icc_pad;

  f.write("II", 2);
  put16(42);
  put32(ifd_off);
  put16(n_entries);
  put_entry(256, 4, 1, (uint32_t)w);
  put_entry(257, 4, 1, (uint32_t)h);
  put_entry(258, 3, 3, bps_off);
  put_entry(259, 3, 1, 1);
  put_entry(262, 3, 1, 2);
  put_entry(273, 4, 1, data_off);
  put_entry(277, 3, 1, 3);
  put_entry(278, 4, 1, (uint32_t)h);
  put_entry(279, 4, 1, (uint32_t)data_bytes);
  put_entry(284, 3, 1, 1);
  if (!icc.empty()) put_entry(34675, 7, (uint32_t)icc.size(), icc_off);
  put32(0);

  put16((uint16_t)bits);
  put16((uint16_t)bits);
  put16((uint16_t)bits);
  if (!icc.empty()) {
    f.write(reinterpret_cast<const char*>(icc.data()), (std::streamsize)icc.size());
    if (icc.size() & 1) {
      const char zero = 0;
      f.write(&zero, 1);
    }
  }
  f.write(reinterpret_cast<const char*>(data), (std::streamsize)data_bytes);
  return f.good();
}

// Writes a minimal valid Bayer CFA DNG so libraw_opens() recognizes it as a RAW input.
bool write_minimal_cfa_dng(const std::string& path, int w, int h) {
  std::ofstream f(path, std::ios::binary);
  if (!f) return false;
  auto put16 = [&](uint16_t v) {
    uint8_t b[2] = {(uint8_t)(v & 0xff), (uint8_t)(v >> 8)};
    f.write(reinterpret_cast<const char*>(b), 2);
  };
  auto put32 = [&](uint32_t v) {
    uint8_t b[4] = {(uint8_t)(v & 0xff), (uint8_t)((v >> 8) & 0xff), (uint8_t)((v >> 16) & 0xff),
                    (uint8_t)((v >> 24) & 0xff)};
    f.write(reinterpret_cast<const char*>(b), 4);
  };
  auto put_entry = [&](uint16_t tag, uint16_t type, uint32_t count, uint32_t val) {
    put16(tag);
    put16(type);
    put32(count);
    put32(val);
  };
  std::vector<uint16_t> raw((size_t)w * h, 4096);
  const uint32_t raw_bytes = (uint32_t)(raw.size() * 2);
  const uint16_t n_entries = 12;
  const uint32_t ifd_off = 8;
  const uint32_t extra_off = ifd_off + 2 + 12 * n_entries + 4;
  const uint32_t cfa_dim_off = extra_off;
  const uint32_t data_off = cfa_dim_off + 4;

  f.write("II", 2);
  put16(42);
  put32(ifd_off);
  put16(n_entries);
  put_entry(254, 4, 1, 0);                 // NewSubfileType
  put_entry(256, 4, 1, (uint32_t)w);       // ImageWidth
  put_entry(257, 4, 1, (uint32_t)h);       // ImageLength
  put_entry(258, 3, 1, 16);                // BitsPerSample
  put_entry(259, 3, 1, 1);                 // Compression
  put_entry(262, 3, 1, 32803);             // Photometric = CFA
  put_entry(273, 4, 1, data_off);          // StripOffsets
  put_entry(277, 3, 1, 1);                 // SamplesPerPixel
  put_entry(278, 4, 1, (uint32_t)h);       // RowsPerStrip
  put_entry(279, 4, 1, raw_bytes);         // StripByteCounts
  put_entry(33421, 3, 2, cfa_dim_off);     // CFARepeatPatternDim (2, 2)
  put_entry(50706, 1, 4, 0x00000401u);     // DNGVersion 1.4.0.0
  put32(0);
  put16(2);
  put16(2);
  f.write(reinterpret_cast<const char*>(raw.data()), (std::streamsize)raw_bytes);
  return f.good();
}

int run_parse(const std::vector<std::string>& args, Options& o) {
  std::vector<std::string> copy = args;
  std::vector<char*> argv;
  argv.reserve(copy.size());
  for (auto& s : copy) argv.push_back(s.data());
  o = Options();
  return parse_options((int)argv.size(), argv.data(), o);
}

bool run_decode(const std::vector<std::string>& args, Setup& s, Scan& scan, Options& o) {
  if (run_parse(args, o) != 0) return false;
  if (prepare(o, s) != 0) return false;
  if (decode(o, s, scan) != 0) return false;
  return true;
}

RgbImage make_ramp_image(int w, int h, int bits) {
  RgbImage img;
  img.width = w;
  img.height = h;
  img.channels = 3;
  img.bits = bits;
  img.pixels.resize((size_t)w * h * 3);
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      const size_t i = ((size_t)y * w + x) * 3;
      const uint16_t r = (uint16_t)((x * 65535) / std::max(1, w - 1));
      const uint16_t g = (uint16_t)((y * 65535) / std::max(1, h - 1));
      const uint16_t b = (uint16_t)(((x + y) * 65535) / std::max(1, w + h - 2));
      if (bits == 8) {
        img.pixels[i + 0] = (uint16_t)((r >> 8) * 257);
        img.pixels[i + 1] = (uint16_t)((g >> 8) * 257);
        img.pixels[i + 2] = (uint16_t)((b >> 8) * 257);
      } else {
        img.pixels[i + 0] = r;
        img.pixels[i + 1] = g;
        img.pixels[i + 2] = b;
      }
    }
  }
  return img;
}

void test_builtin_and_validation(const fs::path& tmp) {
  for (const char* name : {"srgb", "srgb-g10", "srgb-linear", "rec2020", "rec2020-g10", "rec2020-linear", "clay",
                           "large"}) {
    check(is_builtin_input_profile(name), std::string("is_builtin_input_profile accepts ") + name);
    std::string err;
    check(validate_input_profile(name, err) && err.empty(),
          std::string("validate_input_profile accepts ") + name + " (err=" + err + ")");
  }
  {
    std::string err;
    check(validate_input_profile("", err), "validate_input_profile accepts empty string");
  }
  for (const char* bad : {"", "SRGB", "adobe", "display-p3", "linear", "rec709", "srgb.icc"}) {
    check(!is_builtin_input_profile(bad), std::string("is_builtin_input_profile rejects '") + bad + "'");
  }
  {
    std::string err;
    check(!validate_input_profile("adobe", err) && err.find("unknown input profile") != std::string::npos,
          "validate_input_profile rejects unknown name");
    err.clear();
    check(!validate_input_profile(tmp.string(), err) && err.find("not a regular file") != std::string::npos,
          "validate_input_profile rejects directory");
  }

  // Corrupt file and Gray ICC profile must be refused; valid RGB ICC profile must be accepted.
  const std::string corrupt_icc = (tmp / "corrupt.icc").string();
  check(write_bytes(corrupt_icc, "not an icc profile", 18), "write corrupt ICC");
  {
    std::string err;
    check(!validate_input_profile(corrupt_icc, err) && err.find("cannot read") != std::string::npos,
          "validate_input_profile rejects corrupt ICC file");
  }

  const std::string gray_icc = (tmp / "gray.icc").string();
  {
    cmsToneCurve* g = cmsBuildGamma(nullptr, 2.2);
    cmsHPROFILE p = cmsCreateGrayProfile(cmsD50_xyY(), g);
    cmsFreeToneCurve(g);
    const std::vector<uint8_t> bytes = save_icc_bytes(p);
    cmsCloseProfile(p);
    check(!bytes.empty() && write_bytes(gray_icc, bytes.data(), bytes.size()), "write Gray ICC");
    std::string err;
    check(!validate_input_profile(gray_icc, err) && err.find("not an RGB profile") != std::string::npos,
          "validate_input_profile rejects Gray ICC profile");
  }

  const std::string clay_icc = (tmp / "clay_ext.icc").string();
  check(write_bytes(clay_icc, ClayRGB_elle_V2_g22_icc, ClayRGB_elle_V2_g22_icc_len), "write external ClayRGB ICC");
  {
    std::string err;
    check(validate_input_profile(clay_icc, err) && err.empty(), "validate_input_profile accepts valid RGB ICC file");
  }
}

void test_to_linear_rec2020(const fs::path& tmp) {
  // 0. Invalid dimensions, undersized pixel buffers, and unsupported sample depths must fail cleanly (including on
  //    rec2020-g10 identity).
  {
    RgbImage bad = make_ramp_image(4, 4, 16);
    std::string src, err;
    bad.width = 0;
    check(!to_linear_rec2020(bad, src, err, "rec2020-g10"), "width == 0 rejected even on rec2020-g10");
    bad = make_ramp_image(4, 4, 16);
    bad.height = -1;
    check(!to_linear_rec2020(bad, src, err, "srgb"), "negative height rejected");
    bad = make_ramp_image(4, 4, 16);
    bad.pixels.pop_back();
    check(!to_linear_rec2020(bad, src, err, "rec2020-g10") && !to_linear_rec2020(bad, src, err, "srgb"),
          "undersized pixel buffer rejected on both identity and Little-CMS paths");
    for (int bad_bits : {0, 12}) {
      RgbImage b = make_ramp_image(4, 4, 16);
      b.bits = bad_bits;
      check(!to_linear_rec2020(b, src, err) && err.find("8 or 16 bits") != std::string::npos,
            "unsupported bits=" + std::to_string(bad_bits) + " rejected without input_profile");
      check(!to_linear_rec2020(b, src, err, "rec2020-g10") && !to_linear_rec2020(b, src, err, "srgb"),
            "unsupported bits=" + std::to_string(bad_bits) + " rejected with input_profile");
    }
  }

  // 1. Untagged 16-bit RGB image without input_profile must fail with clear guidance.
  {
    RgbImage img = make_ramp_image(16, 16, 16);
    std::string src, err;
    check(!to_linear_rec2020(img, src, err), "untagged 16-bit image fails when input_profile is empty");
    check(err.find("--input_profile") != std::string::npos && err.find("--light_source tri") != std::string::npos,
          "untagged 16-bit error mentions --input_profile and --light_source tri (got: " + err + ")");
  }

  // 2. Untagged 8-bit RGB image without input_profile keeps sRGB default.
  {
    RgbImage img = make_ramp_image(16, 16, 8);
    std::string src, err;
    check(to_linear_rec2020(img, src, err) && src == "srgb",
          "untagged 8-bit image defaults to srgb (src=" + src + ", err=" + err + ")");
  }

  // 3. Embedded ICC with explicit input_profile is refused on both 16-bit and 8-bit images.
  for (int bits : {16, 8}) {
    RgbImage img = make_ramp_image(8, 8, bits);
    img.icc.assign(sRGB_elle_V2_srgbtrc_icc, sRGB_elle_V2_srgbtrc_icc + sRGB_elle_V2_srgbtrc_icc_len);
    std::string src, err;
    check(!to_linear_rec2020(img, src, err, "srgb"),
          "input_profile refused on " + std::to_string(bits) + "-bit image with embedded ICC");
    check(err.find("embedded ICC profile") != std::string::npos,
          "embedded ICC conflict error explains embedded ICC (got: " + err + ")");
    // Without input_profile, embedded ICC succeeds.
    err.clear();
    check(to_linear_rec2020(img, src, err) && src == "icc",
          "embedded ICC succeeds without input_profile (" + std::to_string(bits) + "-bit)");
  }

  // 4. rec2020-g10 and rec2020-linear are exact identity.
  for (const char* name : {"rec2020-g10", "rec2020-linear"}) {
    RgbImage img = make_ramp_image(16, 12, 16);
    const std::vector<uint16_t> orig = img.pixels;
    std::string src, err;
    check(to_linear_rec2020(img, src, err, name) && src == "input_profile:rec2020-g10" && img.pixels == orig,
          std::string(name) + " is exact identity");
  }

  // 5. rec2020 (ITU-R BT.2020-2 OETF) matches analytic inverse OETF across toe, knee, midtone, and pure primaries.
  {
    constexpr double kAlpha = 1.09929682680944;
    constexpr double kBeta = 0.018053968510807;
    constexpr double kThresh = 4.5 * kBeta;
    auto bt2020_to_linear = [](double ep) -> double {
      if (ep < kThresh) return ep / 4.5;
      return std::pow((ep + (kAlpha - 1.0)) / kAlpha, 1.0 / 0.45);
    };
    const double test_vals[] = {0.0, 0.02, 0.04, kThresh * 0.99, kThresh, kThresh * 1.01, 0.25, 0.5, 0.75, 1.0};
    const int n_grey = (int)(sizeof(test_vals) / sizeof(test_vals[0]));
    // First n_grey pixels are neutral greys; last 3 are pure R, G, B primaries at 0.6.
    RgbImage img;
    img.width = n_grey + 3;
    img.height = 1;
    img.channels = 3;
    img.bits = 16;
    img.pixels.resize((size_t)img.width * 3, 0);
    for (int i = 0; i < n_grey; ++i) {
      const uint16_t code = (uint16_t)std::lround(test_vals[i] * 65535.0);
      img.pixels[(size_t)i * 3 + 0] = code;
      img.pixels[(size_t)i * 3 + 1] = code;
      img.pixels[(size_t)i * 3 + 2] = code;
    }
    const uint16_t p60 = (uint16_t)std::lround(0.6 * 65535.0);
    img.pixels[(size_t)(n_grey + 0) * 3 + 0] = p60;
    img.pixels[(size_t)(n_grey + 1) * 3 + 1] = p60;
    img.pixels[(size_t)(n_grey + 2) * 3 + 2] = p60;

    std::string src, err;
    check(to_linear_rec2020(img, src, err, "rec2020") && src == "input_profile:rec2020",
          "rec2020 succeeds (src=" + src + ", err=" + err + ")");
    int max_err = 0;
    for (int i = 0; i < n_grey; ++i) {
      const double ep = (double)std::lround(test_vals[i] * 65535.0) / 65535.0;
      const int expected = (int)std::lround(bt2020_to_linear(ep) * 65535.0);
      for (int c = 0; c < 3; ++c) {
        max_err = std::max(max_err, std::abs((int)img.pixels[(size_t)i * 3 + c] - expected));
      }
      // Neutral stays neutral.
      check(std::abs((int)img.pixels[(size_t)i * 3 + 0] - (int)img.pixels[(size_t)i * 3 + 1]) <= 1 &&
                std::abs((int)img.pixels[(size_t)i * 3 + 1] - (int)img.pixels[(size_t)i * 3 + 2]) <= 1,
            "rec2020 preserves grey neutrality at sample " + std::to_string(i));
    }
    check(max_err <= 2, "rec2020 inverse OETF matches ITU-R BT.2020-2 within 2 codes (max_err=" +
                            std::to_string(max_err) + ")");
    const int expected_p60 = (int)std::lround(bt2020_to_linear((double)p60 / 65535.0) * 65535.0);
    for (int ch = 0; ch < 3; ++ch) {
      const uint16_t* px = &img.pixels[(size_t)(n_grey + ch) * 3];
      for (int c = 0; c < 3; ++c) {
        const int target = (c == ch) ? expected_p60 : 0;
        check(std::abs((int)px[c] - target) <= 2,
              "rec2020 primary " + std::to_string(ch) + " channel " + std::to_string(c) +
                  " has no cross-channel bleed (got " + std::to_string(px[c]) + ", expected " +
                  std::to_string(target) + ")");
      }
    }
  }

  // 6. srgb, srgb-g10 / srgb-linear, clay, large, and external ICC file match embedded-ICC conversion bit-for-bit.
  struct Pair {
    const char* name;
    const char* expected_source;
    const unsigned char* icc;
    unsigned len;
  };
  const Pair pairs[] = {
      {"srgb", "input_profile:srgb", sRGB_elle_V2_srgbtrc_icc, sRGB_elle_V2_srgbtrc_icc_len},
      {"srgb-g10", "input_profile:srgb-g10", sRGB_elle_V2_g10_icc, sRGB_elle_V2_g10_icc_len},
      {"srgb-linear", "input_profile:srgb-g10", sRGB_elle_V2_g10_icc, sRGB_elle_V2_g10_icc_len},
      {"clay", "input_profile:clay", ClayRGB_elle_V2_g22_icc, ClayRGB_elle_V2_g22_icc_len},
      {"large", "input_profile:large", LargeRGB_elle_V2_g18_icc, LargeRGB_elle_V2_g18_icc_len},
  };
  for (const Pair& pr : pairs) {
    RgbImage a = make_ramp_image(24, 16, 16);
    RgbImage b = a;
    b.icc.assign(pr.icc, pr.icc + pr.len);
    std::string sa, sb, ea, eb;
    check(to_linear_rec2020(a, sa, ea, pr.name) && sa == pr.expected_source,
          std::string("to_linear_rec2020 with ") + pr.name + " (src=" + sa + ", err=" + ea + ")");
    check(to_linear_rec2020(b, sb, eb) && sb == "icc",
          std::string("to_linear_rec2020 embedded ") + pr.name);
    check(a.pixels == b.pixels, std::string(pr.name) + " matches embedded ICC bit-for-bit");
  }

  // External ICC file path matches embedded ICC bit-for-bit.
  {
    const std::string ext_icc = (tmp / "large_ext.icc").string();
    check(write_bytes(ext_icc, LargeRGB_elle_V2_g18_icc, LargeRGB_elle_V2_g18_icc_len), "write external LargeRGB ICC");
    RgbImage a = make_ramp_image(24, 16, 16);
    RgbImage b = a;
    b.icc.assign(LargeRGB_elle_V2_g18_icc, LargeRGB_elle_V2_g18_icc + LargeRGB_elle_V2_g18_icc_len);
    std::string sa, sb, ea, eb;
    check(to_linear_rec2020(a, sa, ea, ext_icc) && sa == "input_profile:icc",
          "external ICC path succeeds (src=" + sa + ", err=" + ea + ")");
    check(to_linear_rec2020(b, sb, eb) && sb == "icc", "embedded LargeRGB succeeds");
    check(a.pixels == b.pixels, "external ICC file matches embedded ICC bit-for-bit");
  }

  // Untagged 8-bit image can override default sRGB with --input_profile rec2020.
  {
    RgbImage a = make_ramp_image(16, 12, 8);
    RgbImage b = a;
    std::string sa, sb, ea, eb;
    check(to_linear_rec2020(a, sa, ea, "rec2020") && sa == "input_profile:rec2020",
          "8-bit untagged image accepts --input_profile rec2020");
    check(to_linear_rec2020(b, sb, eb) && sb == "srgb", "8-bit untagged image without input_profile uses srgb");
    check(a.pixels != b.pixels, "8-bit rec2020 differs from default srgb");
  }

  // Multi-thread determinism (1 vs 4 threads) for rec2020 and srgb.
  const int saved_threads = omp_get_max_threads();
  for (const char* name : {"rec2020", "srgb"}) {
    RgbImage t1 = make_ramp_image(48, 32, 16);
    RgbImage t4 = t1;
    std::string s1, s4, e1, e4;
    omp_set_num_threads(1);
    check(to_linear_rec2020(t1, s1, e1, name), std::string(name) + " 1-thread run");
    omp_set_num_threads(4);
    check(to_linear_rec2020(t4, s4, e4, name), std::string(name) + " 4-thread run");
    check(t1.pixels == t4.pixels, std::string(name) + " produces identical pixels at 1 and 4 threads");
  }
  omp_set_num_threads(saved_threads);
}

void test_cli_pipeline_and_sidecar(const fs::path& tmp) {
  const int w = 64, h = 48;
  // Orange-mask negative-like RGB samples (R/B ~ 3.0, matching a physical C-41 scan).
  std::vector<uint16_t> rgb16((size_t)w * h * 3);
  std::vector<uint8_t> rgb8((size_t)w * h * 3);
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      const size_t i = ((size_t)y * w + x) * 3;
      const double f = 0.25 + 0.65 * ((double)(x + y) / (double)(w + h - 2));
      rgb16[i + 0] = (uint16_t)std::lround(21000.0 * f);
      rgb16[i + 1] = (uint16_t)std::lround(12000.0 * f);
      rgb16[i + 2] = (uint16_t)std::lround(6500.0 * f);
      rgb8[i + 0] = (uint8_t)(rgb16[i + 0] >> 8);
      rgb8[i + 1] = (uint8_t)(rgb16[i + 1] >> 8);
      rgb8[i + 2] = (uint8_t)(rgb16[i + 2] >> 8);
    }
  }
  const std::vector<uint8_t> srgb_icc(sRGB_elle_V2_srgbtrc_icc, sRGB_elle_V2_srgbtrc_icc + sRGB_elle_V2_srgbtrc_icc_len);
  const std::string untagged16 = (tmp / "untagged16.tif").string();
  const std::string tagged16 = (tmp / "tagged16.tif").string();
  const std::string untagged8 = (tmp / "untagged8.tif").string();
  const std::string raw_dng = (tmp / "cfa.dng").string();
  const std::string ext_icc = (tmp / "ext_srgb.icc").string();
  const std::string out_tif = (tmp / "out.tif").string();

  check(write_rgb_tiff(untagged16, w, h, 16, rgb16.data(), rgb16.size() * 2), "write untagged16.tif");
  check(write_rgb_tiff(tagged16, w, h, 16, rgb16.data(), rgb16.size() * 2, srgb_icc), "write tagged16.tif");
  check(write_rgb_tiff(untagged8, w, h, 8, rgb8.data(), rgb8.size()), "write untagged8.tif");
  check(write_minimal_cfa_dng(raw_dng, 32, 32), "write cfa.dng");
  check(write_bytes(ext_icc, srgb_icc.data(), srgb_icc.size()), "write ext_srgb.icc");

  // CLI option validation refusals.
  {
    Options o;
    check(run_parse({"neg_process", "--film_stock", "portra400", "--light_source", "d65", "--input_profile", "",
                     "-o", out_tif, untagged16}, o) != 0,
          "empty --input_profile refused");
    check(run_parse({"neg_process", "--film_stock", "portra400", "--light_source", "d65", "--input_profile", "srgb",
                     "-o", out_tif, raw_dng}, o) != 0,
          "--input_profile refused on RAW/DNG");
    check(run_parse({"neg_process", "--film_stock", "portra400", "--light_source", "tri", "--input_profile", "srgb",
                     "-o", out_tif, untagged16, untagged16, untagged16}, o) != 0,
          "--input_profile refused on three captures");
    check(run_parse({"neg_process", "--material", "virtual", "--film_stock", "portra400", "--input_profile", "srgb",
                     "-o", out_tif, untagged16}, o) != 0,
          "--input_profile refused with --material virtual");
    check(run_parse({"neg_process", "--film_stock", "portra400", "--light_source", "d65", "--input_profile", ext_icc,
                     "-o", ext_icc, untagged16}, o) != 0,
          "-o matching external --input_profile file refused");
  }

  // prepare() refuses --input_profile with --light_source tri, with a JPEG + crosstalk-free camera_raw_rgb bundle,
  // and with bogus profile names.
  {
    Options o;
    Setup s;
    check(run_parse({"neg_process", "--film_stock", "portra400", "--light_source", "tri", "--input_profile",
                     "rec2020-g10", "--scene", "--target", "0", "-E", "1", "--gain_g", "1", "--gain_b", "1",
                     "--tone_stage", "off", "-P", "srgb", "-o", out_tif, untagged16}, o) == 0,
          "parse tri + --input_profile before prepare check");
    check(prepare(o, s) != 0, "prepare refuses --input_profile with --light_source tri");
  }
  {
    // Build a crosstalk-free camera_raw_rgb split bundle directory and a minimal JPEG signature file to verify
    // prepare_light rejects --input_profile even when o.tiff_input == false and has_crosstalk == false.
    const fs::path noxt_dir = tmp / "tri_noxt";
    fs::create_directories(noxt_dir);
    nlohmann::json jb;
    {
      std::ifstream bf("profiles/Portra400-A7R4-TriLED/bundle.json");
      check(bf.good(), "open Portra400-A7R4-TriLED/bundle.json");
      bf >> jb;
    }
    jb.erase("crosstalk_profile");
    jb.erase("crosstalk_correction_matrix");
    for (const auto& t : jb["targets"]) {
      if (t.contains("icc_profile") && t["icc_profile"].is_string()) {
        const std::string icc_name = t["icc_profile"].get<std::string>();
        fs::copy_file(fs::path("profiles/Portra400-A7R4-TriLED") / icc_name, noxt_dir / icc_name,
                      fs::copy_options::overwrite_existing);
      }
    }
    {
      std::ofstream out_b(noxt_dir / "bundle.json");
      out_b << jb.dump();
    }
    const std::string fake_jpg = (tmp / "fake.jpg").string();
    const uint8_t jpg_sig[4] = {0xFF, 0xD8, 0xFF, 0xD9};
    check(write_bytes(fake_jpg, jpg_sig, sizeof(jpg_sig)), "write minimal JPEG signature");
    Options o;
    Setup s;
    check(run_parse({"neg_process", "-p", noxt_dir.string(), "--input_profile", "srgb", "--scene", "--target", "0",
                     "-E", "1", "--gain_g", "1", "--gain_b", "1", "--tone_stage", "off", "-P", "srgb", "-o", out_tif,
                     fake_jpg}, o) == 0 &&
              !o.tiff_input,
          "parse JPEG + crosstalk-free camera_raw_rgb bundle + --input_profile");
    check(prepare(o, s) != 0,
          "prepare refuses --input_profile on JPEG paired with crosstalk-free camera_raw_rgb bundle");
  }
  {
    Options o;
    Setup s;
    check(run_parse({"neg_process", "--film_stock", "portra400", "--light_source", "d65", "--input_profile",
                     "no_such_profile", "--scene", "--target", "0", "-E", "1", "--gain_g", "1", "--gain_b", "1",
                     "--fit_curves", "off", "--fit_clut", "off", "--tone_stage", "off", "-P", "srgb", "-o", out_tif,
                     untagged16}, o) == 0,
          "parse unknown --input_profile before prepare check");
    check(prepare(o, s) != 0, "prepare refuses unknown --input_profile before decoding");
  }

  // End-to-end decode matrix:
  // a) Untagged 16-bit under d65 without --input_profile: refused.
  {
    Options o;
    Setup s;
    Scan scan;
    check(!run_decode({"neg_process", "--film_stock", "portra400", "--light_source", "d65", "--scene", "--target", "0",
                       "-E", "1", "--gain_g", "1", "--gain_b", "1", "--fit_curves", "off", "--fit_clut", "off",
                       "--tone_stage", "off", "-P", "srgb", "-o", out_tif, untagged16},
                      s, scan, o),
          "untagged 16-bit TIFF under d65 without --input_profile is refused");
  }
  // b) Untagged 16-bit under tri without --input_profile: accepted as tiff:camera.
  {
    Options o;
    Setup s;
    Scan scan;
    check(run_decode({"neg_process", "--film_stock", "portra400", "--light_source", "tri", "--scene", "--target", "0",
                      "-E", "1", "--gain_g", "1", "--gain_b", "1", "--tone_stage", "off", "-P", "srgb", "-o", out_tif,
                      untagged16},
                     s, scan, o) &&
              scan.input_source == "tiff:camera",
          "untagged 16-bit TIFF under tri succeeds as tiff:camera");
  }
  // c) Untagged 8-bit under d65 without --input_profile: accepted as tiff:srgb.
  {
    Options o;
    Setup s;
    Scan scan;
    check(run_decode({"neg_process", "--film_stock", "portra400", "--light_source", "d65", "--scene", "--target", "0",
                      "-E", "1", "--gain_g", "1", "--gain_b", "1", "--fit_curves", "off", "--fit_clut", "off",
                      "--tone_stage", "off", "-P", "srgb", "-o", out_tif, untagged8},
                     s, scan, o) &&
              scan.input_source == "tiff:srgb",
          "untagged 8-bit TIFF under d65 succeeds as tiff:srgb");
  }
  // d) ICC-tagged 16-bit under d65 WITH --input_profile: refused; WITHOUT --input_profile: accepted as tiff:icc.
  {
    Options o;
    Setup s;
    Scan scan;
    check(!run_decode({"neg_process", "--film_stock", "portra400", "--light_source", "d65", "--input_profile", "srgb",
                       "--scene", "--target", "0", "-E", "1", "--gain_g", "1", "--gain_b", "1", "--fit_curves", "off",
                       "--fit_clut", "off", "--tone_stage", "off", "-P", "srgb", "-o", out_tif, tagged16},
                      s, scan, o),
          "ICC-tagged 16-bit TIFF with --input_profile is refused");
  }
  {
    Options o;
    Setup s;
    Scan scan;
    check(run_decode({"neg_process", "--film_stock", "portra400", "--light_source", "d65", "--scene", "--target", "0",
                      "-E", "1", "--gain_g", "1", "--gain_b", "1", "--fit_curves", "off", "--fit_clut", "off",
                      "--tone_stage", "off", "-P", "srgb", "-o", out_tif, tagged16},
                     s, scan, o) &&
              scan.input_source == "tiff:icc",
          "ICC-tagged 16-bit TIFF without --input_profile succeeds as tiff:icc");
  }

  // e) Untagged 16-bit under d65 with --input_profile rec2020-g10 (orange mask): succeeds, not marked uncalibrated,
  //    and records used.decode.input_profile + cli_equivalent.
  {
    std::vector<std::string> args = {"neg_process", "--film_stock", "portra400", "--light_source", "d65",
                                     "--input_profile", "rec2020-g10", "--scene", "--target", "0", "-E", "1",
                                     "--gain_g", "1", "--gain_b", "1", "--fit_curves", "off", "--fit_clut", "off",
                                     "--tone_stage", "off", "-P", "srgb", "-o", out_tif, untagged16};
    std::vector<char*> argv;
    for (auto& a : args) argv.push_back(a.data());
    Options o;
    Setup s;
    Scan scan;
    check(parse_options((int)argv.size(), argv.data(), o) == 0 && prepare(o, s) == 0 && decode(o, s, scan) == 0,
          "untagged 16-bit orange-mask TIFF with --input_profile rec2020-g10 decodes");
    check(scan.input_source == "tiff:input_profile:rec2020-g10",
          "decode sets tiff:input_profile:rec2020-g10 (got " + scan.input_source + ")");
    check(!scan.uncalibrated_rgb.active,
          "orange-mask TIFF with explicit --input_profile is not marked uncalibrated_rgb");

    Conversion c;
    begin_conversion(o, s, c);
    const nlohmann::ordered_json used = conversion_used(o, s, scan, c);
    check(used["decode"]["input"] == "tiff:input_profile:rec2020-g10" &&
              used["decode"]["input_profile"] == "rec2020-g10",
          "conversion_used records decode.input and decode.input_profile");

    const float eye[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    Sidecar sc;
    sc.output_path = out_tif;
    sc.argc = (int)argv.size();
    sc.argv = argv.data();
    sc.files = {untagged16};
    sc.merged_matrix = eye;
    sc.film_base_source = scan.film_base.source;
    sc.film_base_applied = true;
    sc.film_base_detection = &scan.film_base;
    sc.profile_film_base_rgb = {1, 1, 1};
    sc.colorspace = "srgb";
    sc.input_profile = o.input_profile;
    sc.used_json = used.dump();
    const std::string jpath = (tmp / "builtin_sc.json").string();
    check(write_json_sidecar(sc, jpath), "write sidecar for built-in --input_profile");
    nlohmann::json j;
    std::ifstream(jpath) >> j;
    check(j["used"]["decode"]["input_profile"] == "rec2020-g10", "sidecar preserves used.decode.input_profile");
    check(j["inputs"]["option_files"].is_array() && j["inputs"]["option_files"].empty(),
          "built-in --input_profile name is not recorded in inputs.option_files");
    bool has_cli_flag = false;
    for (size_t i = 0; i + 1 < j["cli_equivalent"].size(); ++i) {
      if (j["cli_equivalent"][i] == "--input_profile" && j["cli_equivalent"][i + 1] == "rec2020-g10")
        has_cli_flag = true;
    }
    check(has_cli_flag, "cli_equivalent contains --input_profile rec2020-g10");
  }

  // f) External ICC file: decodes identically to embedded ICC, fingerprints into inputs.option_files,
  //    and result_args canonicalizes --input_profile=<val> and built-in aliases.
  {
    const std::vector<std::string> a1 = result_args({"neg_process", "--input_profile=rec2020", "-o", "out.tif", "in.tif"});
    const std::vector<std::string> a2 = result_args({"neg_process", "--input_profile", "rec2020", "-o", "other.tif", "in.tif"});
    const std::vector<std::string> a3 = result_args({"neg_process", "--input_profile", "srgb", "-o", "out.tif", "in.tif"});
    check(a1 == a2, "result_args normalizes --input_profile=<val> identically to --input_profile <val>");
    check(a1 != a3, "result_args distinguishes different --input_profile values");
    check(result_args({"neg_process", "--input_profile", "srgb-linear", "in.tif"}) ==
              result_args({"neg_process", "--input_profile=srgb-g10", "in.tif"}),
          "result_args canonicalizes srgb-linear to srgb-g10");
    check(result_args({"neg_process", "--input_profile=rec2020-linear", "in.tif"}) ==
              result_args({"neg_process", "--input_profile", "rec2020-g10", "in.tif"}),
          "result_args canonicalizes rec2020-linear to rec2020-g10");

    std::vector<std::string> args = {"neg_process", "--film_stock", "portra400", "--light_source", "d65",
                                     "--input_profile", ext_icc, "--scene", "--target", "0", "-E", "1", "--gain_g", "1",
                                     "--gain_b", "1", "--fit_curves", "off", "--fit_clut", "off", "--tone_stage", "off",
                                     "-P", "srgb", "-o", out_tif, untagged16};
    std::vector<char*> argv;
    for (auto& a : args) argv.push_back(a.data());
    Options o;
    Setup s;
    Scan scan;
    check(parse_options((int)argv.size(), argv.data(), o) == 0 && prepare(o, s) == 0 && decode(o, s, scan) == 0,
          "external ICC --input_profile decodes untagged 16-bit TIFF");
    check(scan.input_source == "tiff:input_profile:icc",
          "external ICC sets input_source tiff:input_profile:icc (got " + scan.input_source + ")");

    // Compare decoded pixels against embedded ICC TIFF.
    Options o_emb;
    Setup s_emb;
    Scan scan_emb;
    check(run_decode({"neg_process", "--film_stock", "portra400", "--light_source", "d65", "--scene", "--target", "0",
                      "-E", "1", "--gain_g", "1", "--gain_b", "1", "--fit_curves", "off", "--fit_clut", "off",
                      "--tone_stage", "off", "-P", "srgb", "-o", out_tif, tagged16},
                     s_emb, scan_emb, o_emb),
          "embedded ICC reference decodes");
    bool same_pixels = scan.proc && scan_emb.proc &&
                       scan.proc->imgdata.sizes.iwidth == scan_emb.proc->imgdata.sizes.iwidth &&
                       scan.proc->imgdata.sizes.iheight == scan_emb.proc->imgdata.sizes.iheight;
    for (int i = 0; same_pixels && i < w * h; ++i) {
      for (int c = 0; c < 3; ++c) {
        if (scan.proc->imgdata.image[i][c] != scan_emb.proc->imgdata.image[i][c]) same_pixels = false;
      }
    }
    check(same_pixels, "external --input_profile ICC decodes bit-for-bit identically to embedded ICC");

    // Verify inputs.option_files fingerprints the external ICC file.
    Conversion c;
    begin_conversion(o, s, c);
    const nlohmann::ordered_json used = conversion_used(o, s, scan, c);
    const float eye[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    Sidecar sc;
    sc.output_path = out_tif;
    sc.argc = (int)argv.size();
    sc.argv = argv.data();
    sc.files = {untagged16};
    sc.merged_matrix = eye;
    sc.film_base_source = scan.film_base.source;
    sc.film_base_applied = true;
    sc.film_base_detection = &scan.film_base;
    sc.profile_film_base_rgb = {1, 1, 1};
    sc.colorspace = "srgb";
    sc.input_profile = o.input_profile;
    sc.used_json = used.dump();
    const std::string jpath = (tmp / "ext_sc.json").string();
    check(write_json_sidecar(sc, jpath), "write sidecar for external --input_profile");
    nlohmann::json j;
    std::ifstream(jpath) >> j;
    uintmax_t exp_sz = 0;
    uint32_t exp_crc = 0;
    check(file_fingerprint(ext_icc, exp_sz, exp_crc), "fingerprint ext_icc");
    check(j["inputs"]["option_files"].is_array() && j["inputs"]["option_files"].size() == 1 &&
              j["inputs"]["option_files"][0]["arg"] == ext_icc &&
              j["inputs"]["option_files"][0]["size"] == exp_sz &&
              j["inputs"]["option_files"][0]["crc32"] == exp_crc,
          "inputs.option_files fingerprints external --input_profile ICC file");

    // Verify cli_equivalent carries --input_profile on print and density sidecars too.
    {
      Sidecar sc_p = sc;
      sc_p.print_id = "kodak_portra_endura";
      sc_p.print_name = "Kodak Portra Endura";
      sc_p.print_value = "kodak_portra_endura";
      sc_p.print_settings = "{}";
      const std::string jp = (tmp / "print_sc.json").string();
      check(write_json_sidecar(sc_p, jp), "write print sidecar with --input_profile");
      nlohmann::json jpr;
      std::ifstream(jp) >> jpr;
      bool found = false;
      for (size_t i = 0; i + 1 < jpr["cli_equivalent"].size(); ++i)
        if (jpr["cli_equivalent"][i] == "--input_profile" && jpr["cli_equivalent"][i + 1] == ext_icc) found = true;
      check(found, "print sidecar cli_equivalent contains --input_profile");

      Sidecar sc_d = sc;
      sc_d.density_json = "{\"schema\":\"negicc.density/1\"}";
      const std::string jd = (tmp / "density_sc.json").string();
      check(write_json_sidecar(sc_d, jd), "write density sidecar with --input_profile");
      nlohmann::json jdn;
      std::ifstream(jd) >> jdn;
      found = false;
      for (size_t i = 0; i + 1 < jdn["cli_equivalent"].size(); ++i)
        if (jdn["cli_equivalent"][i] == "--input_profile" && jdn["cli_equivalent"][i + 1] == ext_icc) found = true;
      check(found, "density sidecar cli_equivalent contains --input_profile");
    }

    // Verify try_load_cached_sidecar: reuses on equivalent external ICC path and across built-in aliases, and
    // invalidates on in-place ICC edit and on switching --input_profile.
    {
      const std::string cache_out = (tmp / "cache_out.tif").string();
      const std::string cache_json = cache_out + ".json";
      std::vector<std::string> base_args = {"neg_process", "--film_stock", "portra400", "--light_source", "d65",
                                            "--input_profile", ext_icc, "--scene", "--target", "0", "--fit_curves",
                                            "off", "--fit_clut", "off", "--tone_stage", "off", "-P", "srgb", "-o",
                                            cache_out, untagged16};
      std::vector<char*> base_argv;
      for (auto& a : base_args) base_argv.push_back(a.data());
      ParamSearchResult fake_auto;
      fake_auto.target_idx = 0;
      fake_auto.target_name = s.bundle.targets[0].name;
      fake_auto.params = {1.0f, 1.0f, 1.0f};
      const int frame_half[4] = {0, 0, w / 2, h / 2};
      Sidecar sc_c;
      sc_c.output_path = cache_out;
      sc_c.argc = (int)base_argv.size();
      sc_c.argv = base_argv.data();
      sc_c.files = {untagged16};
      sc_c.roi_source = "none";
      sc_c.profile_path = s.bundle.path;
      sc_c.is_bundle = true;
      sc_c.bundle_target_idx = 0;
      sc_c.bundle_target_name = s.bundle.targets[0].name;
      sc_c.input_space = s.bundle.input_space;
      sc_c.merged_matrix = eye;
      sc_c.film_base_source = "statistics";
      sc_c.film_base_applied = true;
      sc_c.profile_film_base_rgb = {1, 1, 1};
      sc_c.colorspace = "srgb";
      sc_c.input_profile = ext_icc;
      sc_c.auto_res = &fake_auto;
      sc_c.auto_frame_half = frame_half;
      check(write_json_sidecar(sc_c, cache_json), "write cache_out.tif.json for reuse check");

      auto try_reuse = [&](const std::string& ip_arg) -> bool {
        std::vector<std::string> rargs = {"neg_process", "--film_stock", "portra400", "--light_source", "d65",
                                          "--input_profile", ip_arg, "--scene", "--target", "0", "--fit_curves", "off",
                                          "--fit_clut", "off", "--tone_stage", "off", "--brightness", "0.5", "-P",
                                          "srgb", "-o", cache_out, untagged16};
        std::vector<char*> rargv;
        for (auto& a : rargs) rargv.push_back(a.data());
        Options ro;
        if (parse_options((int)rargv.size(), rargv.data(), ro) != 0) return false;
        Setup rs;
        rs.is_bundle = true;
        rs.white_light = true;
        rs.bundle = s.bundle;
        rs.manual_target_idx = 0;
        rs.pinned_search = true;
        rs.exposure_given = false;
        rs.fit_clut_active = false;
        return try_load_cached_sidecar(ro, rs);
      };

      const std::string equiv_icc = (tmp / "." / "ext_srgb.icc").string();
      check(try_reuse(equiv_icc), "sidecar reuses across equivalent external --input_profile path");
      check(!try_reuse("srgb"), "sidecar invalidates when --input_profile switches to built-in srgb");

      // Edit ext_srgb.icc in place -> CRC-32 changes -> sidecar reuse must fail.
      check(write_bytes(ext_icc, ClayRGB_elle_V2_g22_icc, ClayRGB_elle_V2_g22_icc_len),
            "overwrite ext_srgb.icc with ClayRGB bytes");
      check(!try_reuse(ext_icc), "sidecar invalidates when external --input_profile ICC file changes in place");

      // Built-in alias reuse: sidecar recorded with rec2020-linear reuses under rec2020-g10 (and vice versa).
      std::vector<std::string> alias_args = {"neg_process", "--film_stock", "portra400", "--light_source", "d65",
                                             "--input_profile", "rec2020-linear", "--scene", "--target", "0",
                                             "--fit_curves", "off", "--fit_clut", "off", "--tone_stage", "off", "-P",
                                             "srgb", "-o", cache_out, untagged16};
      std::vector<char*> alias_argv;
      for (auto& a : alias_args) alias_argv.push_back(a.data());
      sc_c.argc = (int)alias_argv.size();
      sc_c.argv = alias_argv.data();
      sc_c.input_profile = "rec2020-linear";
      check(write_json_sidecar(sc_c, cache_json), "write cache_out.tif.json for built-in alias reuse check");
      check(try_reuse("rec2020-g10"), "sidecar reuses across rec2020-linear and rec2020-g10 aliases");
    }
  }
}

}  // namespace

int main() {
  const std::string dir = make_temp_dir();
  check(!dir.empty(), "create temp dir");
  if (!dir.empty()) {
    const fs::path tmp(dir);
    test_builtin_and_validation(tmp);
    test_to_linear_rec2020(tmp);
    test_cli_pipeline_and_sidecar(tmp);
    std::error_code ec;
    fs::remove_all(tmp, ec);
  }
  if (g_fail) {
    std::printf("input_profile_test: FAILED\n");
    return 1;
  }
  std::printf("input_profile_test: all assertions passed.\n");
  return 0;
}
