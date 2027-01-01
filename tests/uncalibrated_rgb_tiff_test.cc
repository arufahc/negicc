// White-light RGB TIFF rebate detection, uncalibrated RGB classification/sidecar metadata, and opt-in curve-fit
// safety guards (issue #654).
//
// 1. Uncropped 16-bit RGB TIFF with a noisy 35mm film strip (holder, sprockets, orange rebate with 1.5% grain, frames):
//    - load_rgb_input populates base_det with has_hard_bound && rgb_rebate_detection_trusted;
//    - decode() reads Film base (rebate) more accurately than statistics, identically across --roi auto, --roi auto h,
//      and explicit --roi replay;
//    - TriLED (--light_source tri) ignores RGB rebate detection and classification (leaves source == "statistics",
//      has_detector == false, uncalibrated_rgb.active == false).
// 2. Cropped RGB TIFFs with no film border:
//    - Cropped dusk-sky and dark-wall negatives with 1.5% grain produce high-confidence (0.85..1.00) has_base
//      detections without physical bounds (has_hard_bound == false); rgb_rebate_detection_trusted rejects them and
//      decode() stays on film_base.source == "statistics";
//    - Cropped untagged / pre-neutralized 16-bit RGB TIFF marks scan.uncalibrated_rgb active;
//    - write_json_sidecar records film_base.uncalibrated_rgb and active curve-fit guard options/fields ONLY when
//      active, leaving calibrated RAW and clean ICC-tagged sidecars free of extra keys.
// 3. Opt-in curve-fit safety guards (uncalibrated_rgb_curve_fit_options and CurveFitOptions):
//    - red_guard_tol_ab (ceiling max(auto_a, 0) + red_tol) lets strong green casts (auto_a < 0) neutralize unimpeded
//      while bounding excess redward (+a*) blowups when Auto is already neutral or reddish;
//    - max_clip_increase catches both white clipping and single-channel black clipping ("clip_guard");
//    - max_loss_ab_increase falls back cleanly ("intent_ab") when export intent colour loss degrades past threshold;
//    - max_fit_loss falls back ("loss") only when post-fit loss stays high AND fails to cut loss_before by > 20%,
//      resetting shape_scale == 0 on scene guard fallbacks.

#include "cli/options.h"
#include "cli/pipeline.h"
#include "input/rgb_input.h"
#include "negicc.h"
#include "output/sidecar.h"

#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <random>
#include <string>
#include <vector>

using namespace negicc;
namespace fs = std::filesystem;

static int g_fail = 0;

static void check(bool ok, const std::string& what) {
  if (!ok) {
    std::printf("FAIL %s\n", what.c_str());
    g_fail = 1;
  }
}

// Writes a minimal little-endian uncompressed 16-bit RGB baseline TIFF, optionally embedding an ICC profile (tag 34675)
// and Make (271) / Model (272) ASCII tags.
static bool write_u16_rgb_tiff(const std::string& path, int w, int h, const std::vector<uint16_t>& rgb,
                               const std::vector<uint8_t>& icc = {}, const std::string& make = "",
                               const std::string& model = "") {
  if ((int)rgb.size() != w * h * 3) return false;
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
  auto inline_ascii = [](const std::string& s) -> uint32_t {
    uint32_t v = 0;
    for (size_t i = 0; i < s.size() && i < 3; ++i) v |= ((uint32_t)(uint8_t)s[i]) << (8 * i);
    return v;
  };

  const bool has_make = !make.empty();
  const bool has_model = !model.empty();
  const uint32_t make_len = has_make ? (uint32_t)make.size() + 1 : 0;
  const uint32_t model_len = has_model ? (uint32_t)model.size() + 1 : 0;
  const uint32_t make_ext = make_len > 4 ? ((make_len + 1) & ~uint32_t(1)) : 0;
  const uint32_t model_ext = model_len > 4 ? ((model_len + 1) & ~uint32_t(1)) : 0;

  const uint16_t n_entries = (uint16_t)(10 + (has_make ? 1 : 0) + (has_model ? 1 : 0) + (icc.empty() ? 0 : 1));
  const uint32_t ifd_off = 8;
  const uint32_t extra_off = ifd_off + 2 + 12 * n_entries + 4;
  const uint32_t bps_off = extra_off;          // 6 bytes (3 x uint16)
  const uint32_t make_off = bps_off + 6;
  const uint32_t model_off = make_off + make_ext;
  const uint32_t icc_off = model_off + model_ext;
  const uint32_t icc_pad = (uint32_t)((icc.size() + 1) & ~size_t(1));
  const uint32_t data_off = icc_off + icc_pad;
  const uint32_t data_bytes = (uint32_t)(rgb.size() * 2);

  f.write("II", 2);
  put16(42);
  put32(ifd_off);

  put16(n_entries);
  put_entry(256, 4, 1, (uint32_t)w);          // ImageWidth
  put_entry(257, 4, 1, (uint32_t)h);          // ImageLength
  put_entry(258, 3, 3, bps_off);              // BitsPerSample (16, 16, 16)
  put_entry(259, 3, 1, 1);                    // Compression = None
  put_entry(262, 3, 1, 2);                    // PhotometricInterpretation = RGB
  if (has_make) {
    put_entry(271, 2, make_len, make_len <= 4 ? inline_ascii(make) : make_off);
  }
  if (has_model) {
    put_entry(272, 2, model_len, model_len <= 4 ? inline_ascii(model) : model_off);
  }
  put_entry(273, 4, 1, data_off);             // StripOffsets
  put_entry(277, 3, 1, 3);                    // SamplesPerPixel = 3
  put_entry(278, 4, 1, (uint32_t)h);          // RowsPerStrip
  put_entry(279, 4, 1, data_bytes);           // StripByteCounts
  put_entry(284, 3, 1, 1);                    // PlanarConfiguration = Chunky
  if (!icc.empty()) {
    put_entry(34675, 7, (uint32_t)icc.size(), icc_off);  // ICCProfile
  }
  put32(0);

  put16(16);
  put16(16);
  put16(16);

  if (make_ext > 0) {
    f.write(make.c_str(), (std::streamsize)make_len);
    if (make_len & 1) {
      const char zero = 0;
      f.write(&zero, 1);
    }
  }
  if (model_ext > 0) {
    f.write(model.c_str(), (std::streamsize)model_len);
    if (model_len & 1) {
      const char zero = 0;
      f.write(&zero, 1);
    }
  }
  if (!icc.empty()) {
    f.write(reinterpret_cast<const char*>(icc.data()), (std::streamsize)icc.size());
    if (icc.size() & 1) {
      const char zero = 0;
      f.write(&zero, 1);
    }
  }

  f.write(reinterpret_cast<const char*>(rgb.data()), (std::streamsize)data_bytes);
  return f.good();
}

static uint16_t noisy_u16(double v, double sd, std::mt19937& rng, std::normal_distribution<double>& n01) {
  return (uint16_t)std::clamp(std::lround(v * (1.0 + sd * n01(rng))), 50L, 65000L);
}

// Builds a synthetic 35mm strip with 1.5% film grain (dark holder top/bottom, orange rebate with sprocket holes, and 3
// frames) so rebate median accurately tracks true base while statistics' 99.5th percentile reads measurably higher.
static std::vector<uint16_t> make_35mm_strip(int W, int H, const uint16_t rebate[3], int primary_roi[4]) {
  std::mt19937 rng(1234);
  std::normal_distribution<double> n01(0.0, 1.0);
  std::vector<uint16_t> img((size_t)W * H * 3, 200);
  const float ppm = (float)H / 40.0f;
  const int strip_y0 = (int)std::round(0.5f * (H - 35.0f * ppm));
  const int strip_y1 = (int)std::round(strip_y0 + 35.0f * ppm);
  const int frame_y0 = (int)std::round(0.5f * (H - 24.0f * ppm));
  const int frame_y1 = (int)std::round(frame_y0 + 24.0f * ppm);
  const int fw = (int)std::round(36.0f * ppm);
  const int gap = (int)std::round(2.0f * ppm);
  const int fx0 = (W - fw) / 2;
  const int fx1 = fx0 + fw;
  primary_roi[0] = fx0;
  primary_roi[1] = frame_y0;
  primary_roi[2] = fw;
  primary_roi[3] = frame_y1 - frame_y0;

  for (int y = std::max(0, strip_y0); y < std::min(H, strip_y1); ++y) {
    for (int x = 0; x < W; ++x) {
      uint16_t* p = &img[((size_t)y * W + x) * 3];
      p[0] = noisy_u16(rebate[0], 0.015, rng, n01);
      p[1] = noisy_u16(rebate[1], 0.020, rng, n01);
      p[2] = noisy_u16(rebate[2], 0.030, rng, n01);
    }
  }

  const float pitch = 4.75f * ppm;
  const float hw = 1.98f * ppm;
  const float hh = 2.8f * ppm;
  const float spr_y[2] = {strip_y0 + 2.0f * ppm, strip_y1 - 2.0f * ppm - hh};
  for (int side = 0; side < 2; ++side) {
    const int y0 = std::max(0, (int)std::round(spr_y[side]));
    const int y1 = std::min(H, (int)std::round(spr_y[side] + hh));
    for (float sx = 1.0f * ppm; sx + hw < W - 1.0f * ppm; sx += pitch) {
      const int x0 = std::max(0, (int)std::round(sx));
      const int x1 = std::min(W, (int)std::round(sx + hw));
      for (int y = y0; y < y1; ++y) {
        for (int x = x0; x < x1; ++x) {
          uint16_t* p = &img[((size_t)y * W + x) * 3];
          p[0] = p[1] = p[2] = 60000;
        }
      }
    }
  }

  const int frames_x[3][2] = {{fx0 - gap - fw, fx0 - gap}, {fx0, fx1}, {fx1 + gap, fx1 + gap + fw}};
  for (int fi = 0; fi < 3; ++fi) {
    const int x0 = std::max(0, frames_x[fi][0]);
    const int x1 = std::min(W, frames_x[fi][1]);
    for (int y = std::max(0, frame_y0); y < std::min(H, frame_y1); ++y) {
      const float fy = (float)(y - frame_y0) / std::max(1, frame_y1 - frame_y0);
      for (int x = x0; x < x1; ++x) {
        const float fx = (float)(x - frames_x[fi][0]) / std::max(1, fw);
        const float patch = (((int)(fx * 6) + (int)(fy * 4)) & 1) ? 0.16f : 0.42f;
        const float mod = patch * (0.75f + 0.25f * fx);
        uint16_t* p = &img[((size_t)y * W + x) * 3];
        p[0] = noisy_u16(rebate[0] * mod, 0.015, rng, n01);
        p[1] = noisy_u16(rebate[1] * mod * (0.85f + 0.3f * fy), 0.020, rng, n01);
        p[2] = noisy_u16(rebate[2] * mod * (1.10f - 0.3f * fy), 0.030, rng, n01);
      }
    }
  }
  return img;
}

// Builds a cropped negative with a smooth dusk-sky band along the top (no film border, 1.5% grain). Without the
// has_hard_bound check in rgb_rebate_detection_trusted, detect_film_frame reaches conf=0.85 with has_base=1 here.
static std::vector<uint16_t> make_cropped_dusksky(int W, int H, const uint16_t base[3]) {
  std::mt19937 rng(42);
  std::normal_distribution<double> n01(0.0, 1.0);
  std::vector<uint16_t> img((size_t)W * H * 3);
  for (int y = 0; y < H; ++y) {
    const bool sky = y < H * 22 / 100;
    for (int x = 0; x < W; ++x) {
      const double r = sky ? base[0] * 0.76 : base[0] * (0.20 + 0.15 * std::sin(x * 0.02) * std::cos(y * 0.02));
      const double g = sky ? base[1] * 0.61 : base[1] * (0.18 + 0.12 * std::sin(x * 0.017));
      const double b = sky ? base[2] * 0.43 : base[2] * (0.16 + 0.10 * std::cos(y * 0.023));
      uint16_t* p = &img[((size_t)y * W + x) * 3];
      p[0] = noisy_u16(r, 0.015, rng, n01);
      p[1] = noisy_u16(g, 0.015, rng, n01);
      p[2] = noisy_u16(b, 0.015, rng, n01);
    }
  }
  return img;
}

// Builds a cropped negative with smooth dark walls along left/right edges (no film border, 1.5% grain). Without
// has_hard_bound, detect_film_frame reaches conf=1.00 with has_base=1 and would read wall pixels as rebate.
static std::vector<uint16_t> make_cropped_walls(int W, int H, const uint16_t base[3]) {
  std::mt19937 rng(99);
  std::normal_distribution<double> n01(0.0, 1.0);
  std::vector<uint16_t> img((size_t)W * H * 3);
  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      const bool wall = (x < W * 15 / 100 || x > W * 85 / 100);
      const double f = wall ? 0.82 : (0.25 + 0.15 * std::sin(x * 0.025 + y * 0.015));
      uint16_t* p = &img[((size_t)y * W + x) * 3];
      p[0] = noisy_u16(base[0] * f, 0.015, rng, n01);
      p[1] = noisy_u16(base[1] * f, 0.015, rng, n01);
      p[2] = noisy_u16(base[2] * f, 0.015, rng, n01);
    }
  }
  return img;
}

// Helper to invoke prepare() + decode() on a synthetic TIFF without running DINOv3 (manual bracket + gains).
static bool run_decode(const std::vector<std::string>& args, Setup& s, Scan& scan, Options& o) {
  std::vector<std::string> argv_s = args;
  std::vector<char*> argv;
  argv.reserve(argv_s.size());
  for (auto& str : argv_s) argv.push_back(str.data());
  o = Options();
  if (parse_options((int)argv.size(), argv.data(), o) != 0) return false;
  if (prepare(o, s) != 0) return false;
  if (decode(o, s, scan) != 0) return false;
  return true;
}

static std::string make_temp_dir() {
  const char* env_tmp = std::getenv("TMPDIR");
  const std::string base = (env_tmp && env_tmp[0]) ? std::string(env_tmp) : "/tmp";
  std::string tmpl = base + "/uncalibrated_rgb_tiff_test_XXXXXX";
  std::vector<char> buf(tmpl.begin(), tmpl.end());
  buf.push_back('\0');
  char* dir = mkdtemp(buf.data());
  return dir ? std::string(dir) : std::string();
}

// 1 & 2. Rebate detection on uncropped RGB TIFFs, hard-bound guard on cropped RGB TIFFs, TriLED invariance, sidecar.
static void test_rgb_tiff_rebate_and_classification() {
  const std::string dir = make_temp_dir();
  check(!dir.empty(), "create temp dir under TMPDIR");
  if (dir.empty()) return;
  const fs::path tmp(dir);

  // Build an embedded linear Rec.2020 ICC profile via LittleCMS to test ICC-tagged vs untagged TIFFs.
  std::vector<uint8_t> rec2020_icc;
  {
    const cmsCIExyY d65 = {0.3127, 0.3290, 1.0};
    const cmsCIExyYTRIPLE prim = {{0.708, 0.292, 1.0}, {0.170, 0.797, 1.0}, {0.131, 0.046, 1.0}};
    cmsToneCurve* lin = cmsBuildGamma(nullptr, 1.0);
    cmsToneCurve* trc[3] = {lin, lin, lin};
    cmsHPROFILE p = cmsCreateRGBProfile(&d65, &prim, trc);
    cmsUInt32Number bytes = 0;
    cmsSaveProfileToMem(p, nullptr, &bytes);
    rec2020_icc.resize(bytes);
    cmsSaveProfileToMem(p, rec2020_icc.data(), &bytes);
    cmsCloseProfile(p);
    cmsFreeToneCurve(lin);
  }

  // 1. Uncropped noisy 35mm RGB TIFF with physical Portra160 D65 orange mask (ICC-tagged linear Rec.2020).
  const uint16_t rebate_rgb[3] = {21331, 12157, 6537};
  int roi[4] = {0, 0, 0, 0};
  const int W = 1200, H = 800;
  const std::vector<uint16_t> strip = make_35mm_strip(W, H, rebate_rgb, roi);
  const std::string strip_path = (tmp / "strip_icc.tif").string();
  const std::string strip_tri_path = (tmp / "strip_tri.tif").string();
  check(write_u16_rgb_tiff(strip_path, W, H, strip, rec2020_icc), "write noisy 35mm strip TIFF");
  check(write_u16_rgb_tiff(strip_tri_path, W, H, strip), "write untagged linear 35mm strip TIFF for TriLED");

  // Direct load_rgb_input check: base_det finds the frame with has_hard_bound && rgb_rebate_detection_trusted.
  {
    FrameDetection base_det;
    FrameDetectionParams bp;
    bp.format = FILM_35MM;
    std::string src;
    LibRaw* proc = load_rgb_input({strip_path}, InputMode::kRgbFile, false, -1, false, roi, HalfSizeAnalysis{},
                                  nullptr, FrameDetectionParams{}, src, &base_det, &bp);
    check(proc != nullptr, "load_rgb_input opens strip TIFF");
    check(src == "tiff:icc", "strip TIFF source is tiff:icc (got " + src + ")");
    check(base_det.ok && base_det.has_base && base_det.has_hard_bound && rgb_rebate_detection_trusted(base_det),
          "load_rgb_input populates trusted hard-bound base_det on 35mm strip TIFF (conf=" +
              std::to_string(base_det.conf) + ")");
    if (proc) {
      proc->free_image();
      delete proc;
    }
  }

  // Full decode() check: --roi auto, --roi auto h, and explicit --roi replay all yield identical Film base (rebate)
  // that is closer to the true rebate than thinnest-film statistics (which grain biases upward), and clean ICC-tagged
  // orange-mask TIFF does NOT trigger uncalibrated_rgb.
  const std::string out_auto = (tmp / "out_auto.tif").string();
  const std::string out_auto_h = (tmp / "out_auto_h.tif").string();
  const std::string out_given = (tmp / "out_given.tif").string();
  double fb_auto[3] = {0, 0, 0}, fb_auto_h[3] = {0, 0, 0}, fb_given[3] = {0, 0, 0};
  {
    Options o;
    Setup s;
    Scan scan;
    const bool ok = run_decode({"neg_process", "--film_stock", "portra160", "--light_source", "d65", "--scene",
                                "--target", "0", "-E", "1", "--gain_g", "1", "--gain_b", "1", "--fit_curves", "off",
                                "--fit_clut", "off", "--tone_stage", "off", "--roi", "auto", "--film_format", "35mm",
                                "-P", "srgb", "-o", out_auto, strip_path},
                               s, scan, o);
    check(ok, "decode 35mm strip TIFF with --roi auto");
    check(scan.film_base.found && scan.film_base.source == "rebate",
          "35mm strip TIFF --roi auto uses rebate (got " + scan.film_base.source + ", reason=" + scan.film_base.reason +
              ")");
    check(!scan.uncalibrated_rgb.active && !scan.span_precond.applied,
          "ICC-tagged orange-mask strip TIFF is not marked uncalibrated or span-preconditioned");
    for (int c = 0; c < 3; ++c) fb_auto[c] = scan.film_base.rgb[c];
    const double err_rebate = std::fabs(fb_auto[0] - rebate_rgb[0]);
    const double err_stats = std::fabs(scan.film_base.thinnest[0] - rebate_rgb[0]);
    check(err_rebate < 60.0 && err_stats > err_rebate + 40.0,
          "rebate median tracks noisy true base much closer than statistics (rebate_err=" + std::to_string(err_rebate) +
              ", stats_err=" + std::to_string(err_stats) + ")");
  }
  {
    Options o;
    Setup s;
    Scan scan;
    const bool ok = run_decode({"neg_process", "--film_stock", "portra160", "--light_source", "d65", "--scene",
                                "--target", "0", "-E", "1", "--gain_g", "1", "--gain_b", "1", "--fit_curves", "off",
                                "--fit_clut", "off", "--tone_stage", "off", "--roi", "auto", "h", "--film_format",
                                "35mm", "-P", "srgb", "-o", out_auto_h, strip_path},
                               s, scan, o);
    check(ok, "decode 35mm strip TIFF with --roi auto h");
    check(scan.film_base.found && scan.film_base.source == "rebate",
          "35mm strip TIFF --roi auto h uses rebate (got " + scan.film_base.source + ")");
    for (int c = 0; c < 3; ++c) fb_auto_h[c] = scan.film_base.rgb[c];
  }
  {
    Options o;
    Setup s;
    Scan scan;
    const bool ok = run_decode({"neg_process", "--film_stock", "portra160", "--light_source", "d65", "--scene",
                                "--target", "0", "-E", "1", "--gain_g", "1", "--gain_b", "1", "--fit_curves", "off",
                                "--fit_clut", "off", "--tone_stage", "off", "--roi", std::to_string(roi[0]),
                                std::to_string(roi[1]), std::to_string(roi[2]), std::to_string(roi[3]), "0", "0", "0",
                                "--film_format", "35mm", "-P", "srgb", "-o", out_given, strip_path},
                               s, scan, o);
    check(ok, "decode 35mm strip TIFF with explicit --roi");
    check(scan.film_base.found && scan.film_base.source == "rebate",
          "35mm strip TIFF explicit --roi uses rebate (got " + scan.film_base.source + ")");
    for (int c = 0; c < 3; ++c) fb_given[c] = scan.film_base.rgb[c];
    check(fb_auto[0] == fb_given[0] && fb_auto[1] == fb_given[1] && fb_auto[2] == fb_given[2],
          "rebate RGB matches identically between --roi auto and explicit --roi replay");
    check(fb_auto_h[0] == fb_given[0] && fb_auto_h[1] == fb_given[1] && fb_auto_h[2] == fb_given[2],
          "rebate RGB matches identically between --roi auto h and explicit --roi replay");
  }

  // TriLED invariance: --light_source tri must NOT enable RGB rebate detection or uncalibrated_rgb classification.
  {
    Options o;
    Setup s;
    Scan scan;
    const std::string out_tri = (tmp / "out_tri.tif").string();
    const bool ok = run_decode({"neg_process", "--film_stock", "portra160", "--light_source", "tri", "--scene",
                                "--target", "0", "-E", "1", "--gain_g", "1", "--gain_b", "1", "--fit_clut", "off",
                                "--tone_stage", "off", "-P", "srgb", "-o", out_tri, strip_tri_path},
                               s, scan, o);
    check(ok, "decode 35mm strip TIFF under TriLED");
    check(scan.film_base.found && scan.film_base.source == "statistics",
          "TriLED RGB TIFF stays on statistics (got " + scan.film_base.source + ")");
    check(!scan.film_base.has_detector, "TriLED RGB TIFF does not populate film_base.detector");
    check(!scan.uncalibrated_rgb.active && !scan.span_precond.applied,
          "TriLED RGB TIFF is never marked uncalibrated_rgb or span-preconditioned");
  }

  // 2a. Cropped dusk-sky and dark-wall negatives with 1.5% grain (orange mask, ICC-tagged): the detector reaches high
  // confidence (0.85 and 1.00) with has_base=1, but has_hard_bound=0; rgb_rebate_detection_trusted MUST reject both so
  // decode() stays on "statistics" and never samples picture pixels as rebate.
  {
    const std::vector<uint16_t> dusk = make_cropped_dusksky(900, 600, rebate_rgb);
    const std::vector<uint16_t> walls = make_cropped_walls(900, 600, rebate_rgb);
    const std::string dusk_path = (tmp / "cropped_dusksky.tif").string();
    const std::string walls_path = (tmp / "cropped_walls.tif").string();
    check(write_u16_rgb_tiff(dusk_path, 900, 600, dusk, rec2020_icc), "write cropped dusksky TIFF");
    check(write_u16_rgb_tiff(walls_path, 900, 600, walls, rec2020_icc), "write cropped walls TIFF");

    // First verify both fixtures actually trigger has_base=1 with high conf in the raw detector (proving the gate is
    // genuinely exercised, not vacuously passing).
    for (const auto& item : std::vector<std::pair<std::string, const std::vector<uint16_t>*>>{
             {"dusksky", &dusk}, {"walls", &walls}}) {
      const FilmImage fi = film_image_from_interleaved(item.second->data(), 900, 600, 3, 0, 65535.0f);
      FrameDetection det;
      detect_film_frame(fi, FrameDetectionParams{}, det);
      check(det.ok && det.has_base && det.conf >= 0.85f,
            item.first + " fixture exercises high-conf has_base detection (conf=" + std::to_string(det.conf) +
                ", has_base=" + std::to_string((int)det.has_base) + ")");
      check(!det.has_hard_bound && !rgb_rebate_detection_trusted(det),
            item.first + " has_hard_bound=false and is rejected by rgb_rebate_detection_trusted");
    }

    for (const auto& path : {dusk_path, walls_path}) {
      Options o;
      Setup s;
      Scan scan;
      const std::string out_p = path + ".out.tif";
      const bool ok = run_decode({"neg_process", "--film_stock", "portra160", "--light_source", "d65", "--scene",
                                  "--target", "0", "-E", "1", "--gain_g", "1", "--gain_b", "1", "--fit_curves", "off",
                                  "--fit_clut", "off", "--tone_stage", "off", "-P", "srgb", "-o", out_p, path},
                                 s, scan, o);
      check(ok, "decode cropped RGB fixture " + path);
      check(scan.film_base.found && scan.film_base.source == "statistics",
            "cropped RGB fixture stays on statistics (got " + scan.film_base.source + ")");
      check(scan.film_base.reason.find("no_hard_bound") != std::string::npos,
            "cropped RGB fixture records no_hard_bound in film_base.reason (got " + scan.film_base.reason + ")");
    }
  }

  // 2b. Cropped untagged & pre-neutralized 16-bit RGB TIFF (no ICC profile, R/B ~ 1.0): refused under d65 without
  // --input_profile (#677); with --input_profile rec2020-g10, untagged_linear is false (profile explicitly declared)
  // while pre_neutralized (R/B < 1.6) still activates uncalibrated_rgb and sidecar serialization.
  {
    const uint16_t neutral_base[3] = {15000, 14800, 14500};
    const std::string preneut_path = (tmp / "cropped_preneut.tif").string();
    check(write_u16_rgb_tiff(preneut_path, 900, 600, make_cropped_walls(900, 600, neutral_base)),
          "write cropped pre-neutralized untagged TIFF");

    {
      Options o_fail;
      Setup s_fail;
      Scan scan_fail;
      const bool ok_no_prof =
          run_decode({"neg_process", "--film_stock", "portra160", "--light_source", "d65", "--scene", "--target", "0",
                      "-E", "1", "--gain_g", "1", "--gain_b", "1", "--fit_curves", "off", "--fit_clut", "off",
                      "--tone_stage", "off", "-P", "srgb", "-o", (tmp / "out_crop_fail.tif").string(), preneut_path},
                     s_fail, scan_fail, o_fail);
      check(!ok_no_prof, "untagged 16-bit TIFF under d65 without --input_profile is refused");
    }

    Options o;
    Setup s;
    Scan scan;
    const std::string out_crop = (tmp / "out_crop.tif").string();
    const bool ok =
        run_decode({"neg_process", "--film_stock", "portra160", "--light_source", "d65", "--input_profile",
                    "rec2020-g10", "--scene", "--target", "0", "-E", "1", "--gain_g", "1", "--gain_b", "1",
                    "--fit_curves", "off", "--fit_clut", "off", "--tone_stage", "off", "-P", "srgb", "-o", out_crop,
                    preneut_path},
                   s, scan, o);
    check(ok, "decode cropped pre-neutralized untagged TIFF with --input_profile rec2020-g10");
    check(scan.input_source == "tiff:input_profile:rec2020-g10",
          "input_source records tiff:input_profile:rec2020-g10 (got " + scan.input_source + ")");
    check(scan.film_base.found && scan.film_base.source == "statistics",
          "pre-neutralized cropped RGB TIFF stays on statistics (got " + scan.film_base.source + ")");
    check(scan.uncalibrated_rgb.active, "cropped pre-neutralized TIFF is marked uncalibrated");
    check(!scan.uncalibrated_rgb.untagged_linear,
          "untagged_linear is false when --input_profile explicitly declares the colour space");
    check(scan.uncalibrated_rgb.pre_neutralized, "pre_neutralized is true when R/B < 1.6");
    check(scan.uncalibrated_rgb.no_rebate, "no_rebate is true when film_base.source == statistics");
    check(scan.uncalibrated_rgb.base_rb < 1.6 && scan.uncalibrated_rgb.bundle_rb > 2.0,
          "base vs bundle R/B ratios recorded");

    // Direct library check: classify_uncalibrated_rgb still sets untagged_linear for legacy "tiff:linear" callers.
    {
      const UncalibratedRgbInfo legacy =
          classify_uncalibrated_rgb("tiff:linear", scan.film_base, s.bundle.profile_film_base_rgb);
      check(legacy.active && legacy.untagged_linear && legacy.pre_neutralized,
            "classify_uncalibrated_rgb preserves untagged_linear for direct tiff:linear source");
    }

    // Verify sidecar JSON emits film_base.uncalibrated_rgb and active input_curves guard options when active, and
    // omits all of them for calibrated scans.
    const float eye[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    InputCurves ic;
    ic.a[0] = 0.05f;
    CurveFitResult cfr_on;
    cfr_on.options = uncalibrated_rgb_curve_fit_options();
    cfr_on.fit.guard.red_tol = cfr_on.options.red_guard_tol_ab;
    cfr_on.fit.guard.red_binding = true;
    CurveFitResult cfr_off;

    Sidecar sc;
    sc.output_path = out_crop;
    sc.files = {preneut_path};
    sc.merged_matrix = eye;
    sc.film_base_source = scan.film_base.source;
    sc.film_base_applied = true;
    sc.film_base_detection = &scan.film_base;
    sc.uncalibrated_rgb = &scan.uncalibrated_rgb;
    sc.profile_film_base_rgb = {1, 1, 1};
    sc.colorspace = "srgb";
    sc.input_profile = o.input_profile;
    sc.input_curves = &ic;
    sc.input_curves_source = "fit";
    sc.curve_fit = &cfr_on;
    const std::string j_on = (tmp / "sc_on.json").string();
    check(write_json_sidecar(sc, j_on), "write sidecar with uncalibrated_rgb and guard options");
    nlohmann::json jo;
    std::ifstream(j_on) >> jo;
    check(jo["film_base"].contains("uncalibrated_rgb") &&
              jo["film_base"]["uncalibrated_rgb"]["untagged_linear"] == false &&
              jo["film_base"]["uncalibrated_rgb"]["pre_neutralized"] == true &&
              jo["film_base"]["uncalibrated_rgb"]["no_rebate"] == true,
          "sidecar contains film_base.uncalibrated_rgb flags");
    check(jo["input_curves"]["options"].contains("red_guard_tol_ab") &&
              jo["input_curves"]["options"].contains("max_fit_loss") &&
              jo["input_curves"]["options"].contains("max_loss_ab_increase") &&
              jo["input_curves"]["options"].contains("max_clip_increase") &&
              !jo["input_curves"]["options"].contains("max_remeter_L_err"),
          "sidecar emits active guard options without removed max_remeter_L_err");
    check(jo["input_curves"]["remeter"]["guard"].contains("red_tol") &&
              jo["input_curves"]["remeter"]["guard"]["red_binding"] == true,
          "sidecar emits red_tol and red_binding when red guard is active");

    sc.uncalibrated_rgb = nullptr;
    sc.curve_fit = &cfr_off;
    const std::string j_off = (tmp / "sc_off.json").string();
    check(write_json_sidecar(sc, j_off), "write sidecar without uncalibrated_rgb or guards");
    nlohmann::json jf;
    std::ifstream(j_off) >> jf;
    check(!jf["film_base"].contains("uncalibrated_rgb"),
          "sidecar omits film_base.uncalibrated_rgb for calibrated scans");
    check(!jf["input_curves"]["options"].contains("red_guard_tol_ab") &&
              !jf["input_curves"]["options"].contains("max_clip_increase") &&
              !jf["input_curves"]["remeter"]["guard"].contains("red_tol"),
          "sidecar omits guard keys when CurveFitOptions are default");
  }

  std::error_code ec;
  fs::remove_all(tmp, ec);
}

// 3. Opt-in curve-fit safety guards: shipped uncalibrated_rgb_curve_fit_options(), non-blocking green-cast removal,
//    redward cap when Auto is already reddish, single-channel black & white clip_guard, intent_ab, and loss fallback.
static void test_curve_fit_guards() {
  ProfileBundle bundle;
  load_profile_bundle("profiles/Portra160-A7R4-D65/bundle.json", bundle);
  check(!bundle.targets.empty(), "load Portra160-A7R4-D65 bundle");
  if (bundle.targets.empty()) return;

  PrintProfile print;
  PrintChoice spec;
  spec.material = "kodak_portra_endura";
  std::string why;
  check(print_profile(bundle, spec, print, why), "build kodak_portra_endura print profile (" + why + ")");
  if (!print.prof.data.has_profile) return;

  double fb_d[3] = {(double)bundle.profile_film_base_rgb[0], (double)bundle.profile_film_base_rgb[1],
                    (double)bundle.profile_film_base_rgb[2]};
  float merged[9];
  compute_station_merged_matrix(bundle, 0.125, 100.0, fb_d, true, merged);

  const int gw = 8, gh = 8, n = gw * gh;
  std::vector<uint16_t> green_grid(n * 3);
  std::vector<float> mu(n * 3), sigma(n * 3), neutral_p(n, 0.95f);
  for (int i = 0; i < n; ++i) {
    const float t = (float)i / (float)(n - 1);
    const double d_net = 0.20 + 1.00 * t;
    const double tr = std::pow(10.0, -d_net);
    green_grid[i * 3 + 0] = (uint16_t)std::clamp(fb_d[0] * tr, 20.0, 65000.0);
    green_grid[i * 3 + 1] = (uint16_t)std::clamp(fb_d[1] * tr * 0.55, 20.0, 65000.0);  // strong green cast at g=1
    green_grid[i * 3 + 2] = (uint16_t)std::clamp(fb_d[2] * tr, 20.0, 65000.0);
    mu[i * 3 + 0] = 50.0f;
    mu[i * 3 + 1] = 0.0f;
    mu[i * 3 + 2] = 0.0f;
    sigma[i * 3 + 0] = 8.0f;
    sigma[i * 3 + 1] = 4.0f;
    sigma[i * 3 + 2] = 4.0f;
  }

  const ContinuousPrint cp = continuous_print(print.continuum, print.gains_held);
  PrintCurveFitData d;
  d.continuum = &print.continuum;
  d.prof = &print.prof.data;
  d.merged = merged;
  d.grid = green_grid.data();
  d.n = n;
  d.grid_w = gw;
  d.has_film_base = true;
  for (int c = 0; c < 3; ++c) d.film_base[c] = (float)fb_d[c];
  d.mu = mu;
  d.sigma = sigma;
  d.neutral_p = neutral_p;
  d.a = 0.85;
  d.a_lo = cp.a_lo;
  d.a_hi = cp.a_hi;
  d.g = 1.0f;
  d.b = 1.0f;

  // 3a. Strong green cast MUST NOT be blocked by uncalibrated_rgb_curve_fit_options(): red ceiling is max(auto_a, 0) +
  // red_tol, so neutralizing auto_a << 0 toward 0 completes unimpeded with identical loss reduction to default options.
  {
    CurveFitResult r_free, r_shipped;
    PrintSceneCurve c_free, c_shipped;
    double a_free = d.a, a_ship = d.a;
    float g_free = d.g, b_free = d.b, g_ship = d.g, b_ship = d.b;
    const CurveFitOptions opt_default;
    const CurveFitOptions opt_shipped = uncalibrated_rgb_curve_fit_options();
    check(fit_print_curves(d, opt_default, r_free, c_free, a_free, g_free, b_free),
          "default fit_print_curves on green-cast grid succeeds");
    check(fit_print_curves(d, opt_shipped, r_shipped, c_shipped, a_ship, g_ship, b_ship),
          "shipped guarded fit_print_curves on green-cast grid succeeds");
    check(r_free.fit.guard.auto_a[0] < -10.0f,
          "green-cast grid starts strongly green (auto_a=" + std::to_string(r_free.fit.guard.auto_a[0]) + ")");
    check(r_shipped.fallback == nullptr && c_shipped.active(),
          "shipped guards keep green-cast correction active (fallback=" +
              std::string(r_shipped.fallback ? r_shipped.fallback : "null") + ")");
    check(!r_shipped.fit.guard.red_binding && !r_shipped.fit.guard.refit,
          "red_guard does not block green-cast removal toward neutral (fit_a=" +
              std::to_string(r_shipped.fit.guard.fit_a[0]) + ")");
    check(std::fabs(r_shipped.fit.guard.fit_a[0] - r_free.fit.guard.fit_a[0]) < 0.1f,
          "green-cast removal matches unguarded fit");
  }

  // 3b. Redward blowup guard: start with an already-reddish frame (auto_a > 0) where a subset of neutral-headed cells
  // has a green cast while the rest of the frame is warm/neutral, causing an unguarded fit to push the frame's mean a*
  // strongly further red (> auto_a + 3.0). With red_guard_tol_ab = 3.0 it refits and caps the redward drift.
  {
    std::vector<uint16_t> warm_grid(n * 3);
    std::vector<float> p_sub(n, 0.0f);
    for (int i = 0; i < n; ++i) {
      const float t = (float)i / (float)(n - 1);
      const double d_net = 0.25 + 0.90 * t;
      const double tr = std::pow(10.0, -d_net);
      const bool neutral_cell = (i % 4 == 0);
      p_sub[i] = neutral_cell ? 0.95f : 0.0f;
      // Non-neutral cells are warm/reddish (high G transmittance -> magenta/red print -> auto_a > 0);
      // neutral-headed cells are greenish (low G transmittance), so the neutral head pulls the whole frame redder.
      const double g_scale = neutral_cell ? 0.45 : 1.15;
      warm_grid[i * 3 + 0] = (uint16_t)std::clamp(fb_d[0] * tr, 20.0, 65000.0);
      warm_grid[i * 3 + 1] = (uint16_t)std::clamp(fb_d[1] * tr * g_scale, 20.0, 65000.0);
      warm_grid[i * 3 + 2] = (uint16_t)std::clamp(fb_d[2] * tr, 20.0, 65000.0);
    }
    PrintCurveFitData d_red = d;
    d_red.grid = warm_grid.data();
    d_red.neutral_p = p_sub;
    // Loose intent a* so neutral-headed cells pull the frame redward cleanly past ceiling.
    for (int i = 0; i < n; ++i) d_red.sigma[i * 3 + 1] = 12.0f;

    CurveFitResult r_free, r_red;
    PrintSceneCurve c_free, c_red;
    double a_free = d_red.a, a_red = d_red.a;
    float g_free = d_red.g, b_free = d_red.b, g_red = d_red.g, b_red = d_red.b;
    check(fit_print_curves(d_red, CurveFitOptions{}, r_free, c_free, a_free, g_free, b_free),
          "warm-frame unguarded fit succeeds");
    CurveFitOptions opt_red;
    opt_red.red_guard_tol_ab = 3.0f;
    check(fit_print_curves(d_red, opt_red, r_red, c_red, a_red, g_red, b_red), "warm-frame red-guarded fit succeeds");
    const float ceil0 = std::max(r_free.fit.guard.auto_a[0], 0.0f) + 3.0f;
    check(r_free.fit.guard.auto_a[0] > 0.0f && r_free.fit.guard.fit_a[0] > ceil0 + 1.0f,
          "warm-frame unguarded fit pushes mean a* well past red ceiling (auto_a=" +
              std::to_string(r_free.fit.guard.auto_a[0]) + ", free_fit_a=" + std::to_string(r_free.fit.guard.fit_a[0]) +
              ")");
    check(r_red.fit.guard.refit && r_red.fit.guard.red_tol == 3.0f,
          "red_guard refits when already-red frame drifts past ceiling");
    check(r_red.fit.guard.fit_a[0] < r_free.fit.guard.fit_a[0] - 1.0f && r_red.fit.guard.fit_a[0] <= ceil0 + 0.6f,
          "red_guard holds mean a* near ceiling (ceil=" + std::to_string(ceil0) +
              ", guarded_a=" + std::to_string(r_red.fit.guard.fit_a[0]) + ")");
  }

  // 3c. Intent colour-loss guard (max_loss_ab_increase).
  {
    PrintCurveFitData d_ab = d;
    std::vector<float> trc0[3];
    const double gains0[3] = {1.0, d_ab.g, d_ab.b};
    print.continuum.trc_at(d_ab.a, gains0, trc0);
    ProfileData p0 = print.prof.data;
    for (int c = 0; c < 3; ++c) {
      p0.in_trc[c] = trc0[c].data();
      p0.in_trc_size[c] = (int)trc0[c].size();
    }
    const PipelineConfig cfg0 = make_pipeline_config(p0, AUTO_KNEE, 1.0f);
    for (int i = 0; i < n; ++i) {
      const Lab lab0 = linear_srgb_to_lab(to_display(cfg0, convert_pixel_linear(cfg0, merged, &d_ab.grid[3 * i])));
      d_ab.mu[i * 3 + 0] = lab0.L;
      d_ab.mu[i * 3 + 1] = lab0.a;
      d_ab.mu[i * 3 + 2] = lab0.b;
      d_ab.sigma[i * 3 + 1] = 8.0f;
      d_ab.sigma[i * 3 + 2] = 0.5f;
    }
    CurveFitResult r_ab;
    PrintSceneCurve c_ab;
    double a_ab = d_ab.a;
    float g_ab = d_ab.g, b_ab = d_ab.b;
    CurveFitOptions opt_ab;
    opt_ab.max_loss_ab_increase = 0.5f;
    check(fit_print_curves(d_ab, opt_ab, r_ab, c_ab, a_ab, g_ab, b_ab), "intent_ab guarded fit succeeds");
    check(r_ab.fallback && std::string(r_ab.fallback) == "intent_ab",
          std::string("max_loss_ab_increase triggers intent_ab fallback (got ") +
              (r_ab.fallback ? r_ab.fallback : "null") + ")");
    check(!c_ab.active() && a_ab == d_ab.a && g_ab == d_ab.g && b_ab == d_ab.b && r_ab.shape_scale == 0.0f,
          "intent_ab fallback keeps Auto's parameters with shape_scale == 0");
  }

  // 3d. Clipping guard (max_clip_increase) — white clipping AND single-channel black clipping.
  {
    const ParsedFilmProfile& bracket = bundle.targets[bundle.targets.size() / 2].film_prof;
    const CurveFitRolloff no_rolloff = [](const negicc::ProfileData&, const InputCurves&, float, float, float,
                                          float* q995) {
      if (q995) *q995 = 0.9f;
      return 1.0f;
    };

    // White clipping increase: 24 bright cells just below 0.9953 pushed past white when green cast is corrected.
    std::vector<uint16_t> clip_grid(n * 3);
    for (int i = 0; i < n; ++i) {
      const bool bright = (i < 24);
      const double d_net = bright ? 1.55 : (0.65 + 0.30 * (double)(i - 24) / (double)(n - 24));
      const double tr = std::pow(10.0, -d_net);
      clip_grid[i * 3 + 0] = (uint16_t)std::clamp(fb_d[0] * tr, 20.0, 65000.0);
      clip_grid[i * 3 + 1] = (uint16_t)std::clamp(fb_d[1] * tr * (bright ? 1.00 : 0.45), 20.0, 65000.0);
      clip_grid[i * 3 + 2] = (uint16_t)std::clamp(fb_d[2] * tr * (bright ? 0.25 : 1.00), 20.0, 65000.0);
    }
    const PipelineConfig cfg_lin = make_pipeline_config(bracket.data, AUTO_KNEE, 1.0f, negicc::ENCODE_SRGB_LINEAR);
    float e_lo = 0.01f, e_hi = 16.0f;
    for (int it = 0; it < 40; ++it) {
      const float em = std::sqrt(e_lo * e_hi);
      float m[9];
      candidate_matrix(merged, em, 1.0f, 1.0f, m);
      const Rgb disp = to_display(cfg_lin, convert_pixel_linear(cfg_lin, m, clip_grid.data()));
      if (std::max({disp.r, disp.g, disp.b}) > 0.95f) e_lo = em;
      else e_hi = em;
    }
    const float e_auto = std::sqrt(e_lo * e_hi);
    CurveFitData sd_clip;
    sd_clip.prof = &bracket.data;
    sd_clip.merged = merged;
    sd_clip.grid = clip_grid.data();
    sd_clip.n = n;
    sd_clip.grid_w = gw;
    sd_clip.has_film_base = true;
    for (int c = 0; c < 3; ++c) sd_clip.film_base[c] = (float)fb_d[c];
    sd_clip.mu = mu;
    sd_clip.sigma = sigma;
    sd_clip.neutral_p = neutral_p;
    sd_clip.e = e_auto;
    sd_clip.g = 1.0f;
    sd_clip.b = 1.0f;
    sd_clip.encoding = negicc::ENCODE_SRGB_LINEAR;

    CurveFitOptions opt_clip;
    opt_clip.max_clip_increase = 0.01f;
    CurveFitResult sr_c;
    check(fit_scene_curves(sd_clip, opt_clip, no_rolloff, sr_c), "white clip_guard scene fit succeeds");
    check(sr_c.fallback && std::string(sr_c.fallback) == "clip_guard",
          std::string("white clip_guard triggers clip_guard fallback (got ") + (sr_c.fallback ? sr_c.fallback : "null") +
              ")");
    check(!sr_c.fit.curves.active() && sr_c.params.g == 1.0f && sr_c.params.b == 1.0f && sr_c.shape_scale == 0.0f,
          "white clip_guard fallback restores Auto's parameters with shape_scale == 0");

    // Single-channel black clipping increase: at e = 1.0 (normal median L* ~50 so intent_lightness does not move
    // e_start_), give 16 saturated yellow cells bright R/G (> 0.3, never black) and tune their B transmittance so
    // disp.b sits just above linear black clip (~0.0005 > 0.000237) on Auto. Neutral cells carry a strong blue cast
    // (low B transmittance -> bright blue), so the fit raises b (darkening B) and crushes ONLY disp.b of those 16
    // yellow cells below 0.000237 while R and G stay bright.
    std::vector<uint16_t> bclip_grid(n * 3);
    std::vector<float> p_bc(n, 0.95f);
    const PipelineConfig cfg_srgb = make_pipeline_config(bracket.data, AUTO_KNEE, 1.0f, negicc::ENCODE_SRGB);
    float m_bc0[9];
    candidate_matrix(merged, 1.0f, 1.0f, 1.0f, m_bc0);
    double b_lo = 0.05, b_hi = 1.20;
    for (int it = 0; it < 40; ++it) {
      const double bm = 0.5 * (b_lo + b_hi);
      uint16_t probe[3] = {(uint16_t)std::clamp(fb_d[0] * 0.12, 20.0, 65000.0),
                           (uint16_t)std::clamp(fb_d[1] * 0.12, 20.0, 65000.0),
                           (uint16_t)std::clamp(fb_d[2] * bm, 20.0, 65000.0)};
      const Rgb disp = to_display(cfg_srgb, convert_pixel_linear(cfg_srgb, m_bc0, probe));
      if (disp.b > 0.0005f) b_lo = bm;  // higher B transmittance on negative -> darker disp.b
      else b_hi = bm;
    }
    const double b_sat = 0.5 * (b_lo + b_hi);
    for (int i = 0; i < n; ++i) {
      if (i < 16) {
        p_bc[i] = 0.0f;
        bclip_grid[i * 3 + 0] = (uint16_t)std::clamp(fb_d[0] * 0.12, 20.0, 65000.0);
        bclip_grid[i * 3 + 1] = (uint16_t)std::clamp(fb_d[1] * 0.12, 20.0, 65000.0);
        bclip_grid[i * 3 + 2] = (uint16_t)std::clamp(fb_d[2] * b_sat, 20.0, 65000.0);
      } else {
        const double d_net = 0.35 + 0.55 * (double)(i - 16) / (double)(n - 16);
        const double tr = std::pow(10.0, -d_net);
        bclip_grid[i * 3 + 0] = (uint16_t)std::clamp(fb_d[0] * tr, 20.0, 65000.0);
        bclip_grid[i * 3 + 1] = (uint16_t)std::clamp(fb_d[1] * tr, 20.0, 65000.0);
        bclip_grid[i * 3 + 2] = (uint16_t)std::clamp(fb_d[2] * tr * 0.45, 20.0, 65000.0);
      }
    }
    const Rgb d_bc0 = to_display(cfg_srgb, convert_pixel_linear(cfg_srgb, m_bc0, bclip_grid.data()));
    CurveFitData sd_bc = sd_clip;
    sd_bc.grid = bclip_grid.data();
    sd_bc.neutral_p = p_bc;
    sd_bc.e = 1.0f;
    sd_bc.encoding = negicc::ENCODE_SRGB;
    CurveFitResult sr_bc_free, sr_bc_guard;
    check(fit_scene_curves(sd_bc, CurveFitOptions{}, no_rolloff, sr_bc_free), "black-clip unguarded scene fit succeeds");
    check(fit_scene_curves(sd_bc, opt_clip, no_rolloff, sr_bc_guard), "black-clip guarded scene fit succeeds");
    check(sr_bc_free.fallback == nullptr && sr_bc_free.fit.curves.active(),
          "unguarded fit runs on single-channel black-clip fixture");
    check(d_bc0.r > 0.1f && d_bc0.g > 0.1f && d_bc0.b > 0.00025f,
          "saturated yellow cells start bright in R/G and unclipped in B (d0=" + std::to_string(d_bc0.r) + "," +
              std::to_string(d_bc0.g) + "," + std::to_string(d_bc0.b) + ")");
    check(sr_bc_guard.fallback && std::string(sr_bc_guard.fallback) == "clip_guard",
          std::string("single-channel black clipping triggers clip_guard fallback (got ") +
              (sr_bc_guard.fallback ? sr_bc_guard.fallback : "null") + ", b1=" + std::to_string(sr_bc_free.params.b) +
              ", e1=" + std::to_string(sr_bc_free.params.e) + ")");
    check(sr_bc_guard.shape_scale == 0.0f, "single-channel black clip_guard resets shape_scale to 0");

    // Print pixel clip_guard (issue #681): a frame with a bright noisy area whose grid-cell means stay strictly under
    // 0.9953 even after the fit while a substantial share of its pixels reaches the paper's white (>= kPrintAtWhiteLin).
    // Without d.frame the grid-cell guard reads 0% clipping and keeps the fit; with d.frame it catches the per-channel
    // pixel increase and falls back to Auto with "clip_guard".
    const int pw = 256, ph = 192;
    const int sky_h = ph / 2;
    std::vector<uint16_t> sky_img((size_t)pw * ph * 3);
    std::mt19937 sky_rng(681);
    std::normal_distribution<double> sky_n01(0.0, 1.0);
    // Mid-tone bottom half has high B transmittance (2.5x normal -> dark blue / yellow cast), so the fit adjusts b and
    // the B curve to brighten blue across the print. Tune sky_d by bisection so a bright cool-neutral overcast sky
    // starts with max(R, G, B) ~ 0.91 at Auto (0% pixels at white, R/G below B); after the fit brightens blue, the
    // 32x32 cell means stay under 0.9953 while the noisy sky pixels push well past kPrintAtWhiteLin (0.999).
    const double sky_a = 0.65;
    double sky_d = 1.40;
    {
      std::vector<float> trc0[3];
      const double gains0[3] = {1.0, 1.0, 1.0};
      print.continuum.trc_at(sky_a, gains0, trc0);
      ProfileData pr0 = print.prof.data;
      for (int c = 0; c < 3; ++c) {
        pr0.in_trc[c] = trc0[c].data();
        pr0.in_trc_size[c] = (int)trc0[c].size();
      }
      const PipelineConfig pcfg0 = make_pipeline_config(pr0, AUTO_KNEE, 1.0f);
      float m1[9];
      candidate_matrix(merged, 1.0f, 1.0f, 1.0f, m1);
      double lo = 0.5, hi = 2.5;
      for (int it = 0; it < 30; ++it) {
        const double mid = 0.5 * (lo + hi);
        const double tr = std::pow(10.0, -mid);
        const uint16_t probe[3] = {(uint16_t)std::clamp(std::lround(fb_d[0] * tr), 20L, 65000L),
                                   (uint16_t)std::clamp(std::lround(fb_d[1] * tr), 20L, 65000L),
                                   (uint16_t)std::clamp(std::lround(fb_d[2] * tr), 20L, 65000L)};
        const Rgb lin = convert_pixel_linear(pcfg0, m1, probe);
        if (std::max({lin.r, lin.g, lin.b}) < 0.93f) lo = mid;
        else hi = mid;
      }
      sky_d = 0.5 * (lo + hi);
    }
    // Find the sub-cell bright-pixel transmittance factor pat_lo (< 1) so the bright quarter of sky pixels starts just
    // under kPrintAtWhiteLin (~0.992 linear) at Auto, while pat_hi = (4 - pat_lo) / 3 keeps each 32x32 cell mean at tr.
    double pat_lo = 0.35;
    {
      std::vector<float> trc0[3];
      const double gains0[3] = {1.0, 1.0, 1.0};
      print.continuum.trc_at(sky_a, gains0, trc0);
      ProfileData pr0 = print.prof.data;
      for (int c = 0; c < 3; ++c) {
        pr0.in_trc[c] = trc0[c].data();
        pr0.in_trc_size[c] = (int)trc0[c].size();
      }
      const PipelineConfig pcfg0 = make_pipeline_config(pr0, AUTO_KNEE, 1.0f);
      float m1[9];
      candidate_matrix(merged, 1.0f, 1.0f, 1.0f, m1);
      const double tr = std::pow(10.0, -sky_d);
      double lo = 0.05, hi = 1.0;
      for (int it = 0; it < 30; ++it) {
        const double mid = 0.5 * (lo + hi);
        const uint16_t probe[3] = {(uint16_t)std::clamp(std::lround(fb_d[0] * tr * mid), 20L, 65000L),
                                   (uint16_t)std::clamp(std::lround(fb_d[1] * tr * mid), 20L, 65000L),
                                   (uint16_t)std::clamp(std::lround(fb_d[2] * tr * mid), 20L, 65000L)};
        const Rgb lin = convert_pixel_linear(pcfg0, m1, probe);
        if (lin.b > 0.992f) lo = mid;
        else hi = mid;
      }
      pat_lo = 0.5 * (lo + hi);
    }
    const double pat_hi = (4.0 - pat_lo) / 3.0;
    for (int y = 0; y < ph; ++y) {
      const bool sky = (y < sky_h);
      for (int x = 0; x < pw; ++x) {
        uint16_t* px = &sky_img[((size_t)y * pw + x) * 3];
        if (sky) {
          const double tr = std::pow(10.0, -sky_d);
          // Sub-cell bright/dark variation + grain with mean 1.0 * tr keeps every 32x32 cell mean below 0.9953 even
          // after the fit, while the brighter pixels push well past kPrintAtWhiteLin when the fit brightens blue.
          const double pat = ((x + y) % 4 == 0) ? pat_lo : pat_hi;
          const double noise = std::clamp(pat * (1.0 + 0.04 * sky_n01(sky_rng)), 0.02, 2.00);
          px[0] = (uint16_t)std::clamp(std::lround(fb_d[0] * tr * noise), 20L, 65000L);
          px[1] = (uint16_t)std::clamp(std::lround(fb_d[1] * tr * noise), 20L, 65000L);
          px[2] = (uint16_t)std::clamp(std::lround(fb_d[2] * tr * noise), 20L, 65000L);
        } else {
          const double t = (double)(y - sky_h) / (double)(ph - sky_h - 1);
          const double d_net = 0.25 + 0.55 * t;
          const double tr = std::pow(10.0, -d_net);
          px[0] = (uint16_t)std::clamp(std::lround(fb_d[0] * tr), 20L, 65000L);
          px[1] = (uint16_t)std::clamp(std::lround(fb_d[1] * tr), 20L, 65000L);
          px[2] = (uint16_t)std::clamp(std::lround(fb_d[2] * tr * 2.50), 20L, 65000L);
        }
      }
    }
    const RgbView sky_view = RgbView::from_interleaved_rgb(sky_img.data(), pw, ph, 3, (ptrdiff_t)pw * 3);
    FrameStats sky_stats;
    compute_frame_stats(sky_view, 1.0f, 256, 32, sky_stats);
    const int sn = (int)(sky_stats.grid.size() / 3);
    std::vector<float> sky_mu(sn * 3), sky_sigma(sn * 3), sky_p(sn, 0.0f);
    for (int i = 0; i < sn; ++i) {
      const int gy = i / sky_stats.grid_w;
      const bool sky_cell = (gy < sky_stats.grid_h / 2);
      sky_mu[i * 3 + 0] = sky_cell ? 88.0f : 50.0f;
      sky_mu[i * 3 + 1] = 0.0f;
      sky_mu[i * 3 + 2] = 0.0f;
      sky_sigma[i * 3 + 0] = 8.0f;
      sky_sigma[i * 3 + 1] = 4.0f;
      sky_sigma[i * 3 + 2] = 4.0f;
      sky_p[i] = sky_cell ? 0.0f : 0.95f;
    }

    PrintCurveFitData dp;
    dp.continuum = &print.continuum;
    dp.prof = &print.prof.data;
    dp.merged = merged;
    dp.grid = sky_stats.grid.data();
    dp.n = sn;
    dp.grid_w = sky_stats.grid_w;
    dp.has_film_base = true;
    for (int c = 0; c < 3; ++c) dp.film_base[c] = (float)fb_d[c];
    dp.mu = sky_mu;
    dp.sigma = sky_sigma;
    dp.neutral_p = sky_p;
    dp.a = sky_a;
    dp.a_lo = cp.a_lo;
    dp.a_hi = cp.a_hi;
    dp.g = 1.0f;
    dp.b = 1.0f;

    CurveFitOptions opt_pclip;
    opt_pclip.max_clip_increase = 0.02f;

    // Without frame: grid-cell guard misses pixel clipping because every cell's mean stays under 0.9953.
    CurveFitResult rp_grid;
    PrintSceneCurve cp_grid;
    double a_grid = dp.a;
    float g_grid = dp.g, b_grid = dp.b;
    check(fit_print_curves(dp, opt_pclip, rp_grid, cp_grid, a_grid, g_grid, b_grid),
          "print clip_guard without frame runs");
    check(rp_grid.fallback == nullptr && cp_grid.active(),
          std::string("grid-only print clip_guard misses sub-cell noisy-sky clipping (fallback=") +
              (rp_grid.fallback ? rp_grid.fallback : "null") + ")");

    // Verify all grid cells stay below 0.9953 after the fit while actual pixels at kPrintAtWhiteLin increase > 2%.
    {
      PrintContinuum pc_fit = print.continuum;
      pc_fit.scene = cp_grid;
      auto measure_sky_b = [&](const PrintContinuum& pc, double a_val, float g_val, float b_val, float& max_cell_b,
                               float& px_at_white_b) {
        std::vector<float> trc[3];
        const double gains[3] = {1.0, g_val, b_val};
        pc.trc_at(a_val, gains, trc);
        ProfileData pr = print.prof.data;
        for (int c = 0; c < 3; ++c) {
          pr.in_trc[c] = trc[c].data();
          pr.in_trc_size[c] = (int)trc[c].size();
        }
        const PipelineConfig pcfg = make_pipeline_config(pr, AUTO_KNEE, 1.0f);
        float m1[9];
        candidate_matrix(merged, 1.0f, 1.0f, 1.0f, m1);
        max_cell_b = 0.0f;
        for (int i = 0; i < sn; ++i) {
          const Rgb lin = convert_pixel_linear(pcfg, m1, &sky_stats.grid[i * 3]);
          max_cell_b = std::max(max_cell_b, std::max({lin.r, lin.g, lin.b}));
        }
        float hc[5] = {};
        HighlightClipArgs ha{};
        ha.in_view = &sky_view;
        ha.width = pw;
        ha.height = ph;
        ha.crop = {0, 0, pw, ph};
        ha.matrices = m1;
        ha.n = 1;
        ha.cfg = pcfg;
        for (int c = 0; c < 3; ++c) ha.ceil_lin[c] = kPrintAtWhiteLin;
        ha.out = hc;
        cpu_highlight_clip(ha);
        px_at_white_b = hc[2] / 100.0f;
      };
      float max_c0 = 0.0f, max_c1 = 0.0f, px0 = 0.0f, px1 = 0.0f;
      measure_sky_b(print.continuum, dp.a, dp.g, dp.b, max_c0, px0);
      measure_sky_b(pc_fit, a_grid, g_grid, b_grid, max_c1, px1);
      check(max_c1 < 0.9953029f,
            "all grid cell means stay below white clip threshold after fit (max_cell=" + std::to_string(max_c1) + ")");
      check((px1 - px0) > 0.02f,
            "noisy-sky pixel blue at_white increases past 2% (px0=" + std::to_string(px0) +
                ", px1=" + std::to_string(px1) + ")");
    }

    // With frame + renderer: pixel clip_guard catches the increase, routes through renderer, and restores Auto.
    PassThroughRenderer pt_guard;
    const long clips_before = pass_audit().clips;
    PrintCurveFitData dp_px = dp;
    dp_px.frame = &sky_view;
    dp_px.crop = {0, 0, pw, ph};
    dp_px.renderer = &pt_guard;
    CurveFitResult rp_px;
    PrintSceneCurve cp_px;
    double a_px = dp_px.a;
    float g_px = dp_px.g, b_px = dp_px.b;
    check(fit_print_curves(dp_px, opt_pclip, rp_px, cp_px, a_px, g_px, b_px), "print clip_guard with frame runs");
    check(rp_px.fallback && std::string(rp_px.fallback) == "clip_guard",
          std::string("print pixel clip_guard catches noisy-sky clipping (got ") +
              (rp_px.fallback ? rp_px.fallback : "null") + ")");
    check(!cp_px.active() && a_px == dp_px.a && g_px == dp_px.g && b_px == dp_px.b && rp_px.shape_scale == 0.0f,
          "print pixel clip_guard fallback restores Auto's parameters with shape_scale == 0");
    const long clips_used = pass_audit().clips - clips_before;
    check(clips_used == 2,
          "print pixel clip_guard routes both clip passes through renderer (clips=" + std::to_string(clips_used) +
              ")");

    // Crop excluding the bright noisy sky does not trigger clip_guard.
    PrintCurveFitData dp_crop = dp_px;
    dp_crop.crop = {0, sky_h, pw, ph - sky_h};
    dp_crop.renderer = nullptr;
    CurveFitResult rp_crop;
    PrintSceneCurve cp_crop;
    double a_crop = dp_crop.a;
    float g_crop = dp_crop.g, b_crop = dp_crop.b;
    check(fit_print_curves(dp_crop, opt_pclip, rp_crop, cp_crop, a_crop, g_crop, b_crop),
          "print clip_guard with non-sky crop runs");
    check(rp_crop.fallback == nullptr && cp_crop.active(),
          std::string("print pixel clip_guard respects d.crop (fallback=") +
              (rp_crop.fallback ? rp_crop.fallback : "null") + ")");

    // Unguarded fit (max_clip_increase == 0) runs zero clip passes even when frame and renderer are supplied.
    PassThroughRenderer pt_off;
    const long clips_off_before = pass_audit().clips;
    PrintCurveFitData dp_off = dp_px;
    dp_off.renderer = &pt_off;
    CurveFitResult rp_off;
    PrintSceneCurve cp_off;
    double a_off = dp_off.a;
    float g_off = dp_off.g, b_off = dp_off.b;
    check(fit_print_curves(dp_off, CurveFitOptions{}, rp_off, cp_off, a_off, g_off, b_off),
          "unguarded print fit with frame runs");
    check(pass_audit().clips == clips_off_before, "unguarded print fit runs zero highlight_clip passes");
  }

  // 3e. High-loss guard (max_fit_loss): must NOT reject a fit that cuts loss_before dramatically (> 20% drop),
  // and MUST reject a stalled high-loss fit on both print and scene paths (with shape_scale == 0).
  {
    CurveFitOptions opt_loss;
    opt_loss.max_fit_loss = 0.01f;
    CurveFitResult r_l;
    PrintSceneCurve c_l;
    double a_l = d.a;
    float g_l = d.g, b_l = d.b;
    check(fit_print_curves(d, opt_loss, r_l, c_l, a_l, g_l, b_l), "fit with large loss reduction succeeds");
    check(r_l.fallback == nullptr && c_l.active(),
          "max_fit_loss does not reject a fit that cuts loss_before by > 20%");

    CurveFitOptions opt_stalled;
    opt_stalled.g_bound_stops = 0.0f;
    opt_stalled.b_bound_stops = 0.0f;
    opt_stalled.curve_bound = 0.01f;
    opt_stalled.max_fit_loss = 1.0f;
    CurveFitResult r_st;
    PrintSceneCurve c_st;
    double a_st = d.a;
    float g_st = d.g, b_st = d.b;
    check(fit_print_curves(d, opt_stalled, r_st, c_st, a_st, g_st, b_st), "stalled print fit returns true");
    check(r_st.fallback && std::string(r_st.fallback) == "loss" && !c_st.active() && r_st.shape_scale == 0.0f,
          "print max_fit_loss rejects stalled fit and resets shape_scale");

    const ParsedFilmProfile& bracket = bundle.targets[bundle.targets.size() / 2].film_prof;
    CurveFitData sd;
    sd.prof = &bracket.data;
    sd.merged = merged;
    sd.grid = green_grid.data();
    sd.n = n;
    sd.grid_w = gw;
    sd.has_film_base = true;
    for (int c = 0; c < 3; ++c) sd.film_base[c] = (float)fb_d[c];
    sd.mu = mu;
    sd.sigma = sigma;
    sd.neutral_p = neutral_p;
    sd.e = 1.0f;
    sd.g = 1.0f;
    sd.b = 1.0f;
    sd.encoding = negicc::ENCODE_SRGB;
    const CurveFitRolloff no_rolloff = [](const negicc::ProfileData&, const InputCurves&, float, float, float,
                                          float* q995) {
      if (q995) *q995 = 0.5f;
      return 1.0f;
    };
    CurveFitResult sr;
    check(fit_scene_curves(sd, opt_stalled, no_rolloff, sr), "stalled scene fit returns true");
    check(sr.fallback && std::string(sr.fallback) == "loss" && !sr.fit.curves.active() && sr.params.g == 1.0f &&
              sr.params.b == 1.0f && sr.shape_scale == 0.0f,
          "scene max_fit_loss fallback restores Auto's parameters with shape_scale == 0");
  }
}

static void test_span_preconditioning() {
  // 4a. bundle_neutral_density_ratios on built-in D65 bundles and fallback without grey_balance.
  {
    const char* bundles[] = {"profiles/Portra160-A7R4-D65", "profiles/Portra400-A7R4-D65",
                             "profiles/Ektar100-A7R4-D65"};
    for (const char* path : bundles) {
      ProfileBundle b;
      load_profile_bundle(path, b);
      double r[3] = {0.0, 0.0, 0.0};
      check(bundle_neutral_density_ratios(b, r), std::string("bundle_neutral_density_ratios succeeds on ") + path);
      check(r[0] > 0.70 && r[0] < 0.90 && r[1] == 1.0 && r[2] > 0.85 && r[2] < 1.30,
            std::string("neutral ratios in expected C-41 range on ") + path);
    }
    ProfileBundle empty;
    double rf[3] = {0.0, 0.0, 0.0};
    check(!bundle_neutral_density_ratios(empty, rf), "missing grey_balance returns false with fallback");
    check(rf[0] > 0.7 && rf[1] == 1.0 && rf[2] > 1.0, "fallback neutral ratios populated");
  }

  // 4b. estimate_rgb_span_precondition: gamma recovery direction, rotation/flip invariance, low-span gate, and
  //     apply_rgb_span_precondition monotonicity, base pinning, and high-density knee compression.
  {
    const int w = 160, h = 120;
    const double fb[3] = {32000.0, 32000.0, 32000.0};
    const double ref[3] = {0.80, 1.00, 1.17};
    // Build a synthetic negative with gamma_red perturbation (1.25, 1.00, 0.78) on top of neutral bundle slopes.
    std::vector<uint16_t> img((size_t)w * h * 3);
    for (int y = 0; y < h; ++y) {
      const double u = (double)y / (double)(h - 1);  // 0..1 across frame
      for (int x = 0; x < w; ++x) {
        const double d_base = 0.05 + 2.2 * u;  // 0.05..2.25 stops in G
        const double d[3] = {d_base * ref[0] * 1.25, d_base * ref[1] * 1.00, d_base * ref[2] * 0.78};
        uint16_t* px = &img[((size_t)y * w + x) * 3];
        for (int c = 0; c < 3; ++c) {
          px[c] = (uint16_t)std::clamp(std::lround(fb[c] * std::exp2(-d[c])), 1L, 65535L);
        }
      }
    }
    const RgbView v0 = RgbView::from_interleaved_rgb(img.data(), w, h, 3, (ptrdiff_t)w * 3);
    const RgbSpanPrecondition p0 = estimate_rgb_span_precondition(v0, fb, ref);
    check(p0.applied, "gamma-perturbed frame enables span pre-conditioning");
    check(std::fabs(p0.eff_damp - 0.50) < 1e-6, "high-span frame reaches full 0.50 base damping");
    check(p0.alpha[0] < 0.96 && p0.alpha[2] > 1.05,
          "alpha shrinks stretched R and expands compressed B (aR=" + std::to_string(p0.alpha[0]) +
              ", aB=" + std::to_string(p0.alpha[2]) + ")");
    // Geometric mean of differential alphas stays ~1.0.
    const double gmean = std::cbrt(p0.alpha[0] * p0.alpha[1] * p0.alpha[2]);
    check(std::fabs(gmean - 1.0) < 1e-3, "geometric mean of alphas stays 1.0");

    // Rotation & flip invariance: crop_and_orient(90, true, false) yields identical span & alphas.
    const RgbView vrot = v0.crop_and_orient(0, 0, w, h, 90, true, false);
    const RgbSpanPrecondition prot = estimate_rgb_span_precondition(vrot, fb, ref);
    check(prot.applied && std::fabs(prot.alpha[0] - p0.alpha[0]) < 1e-9 &&
              std::fabs(prot.alpha[1] - p0.alpha[1]) < 1e-9 && std::fabs(prot.alpha[2] - p0.alpha[2]) < 1e-9,
          "estimate_rgb_span_precondition is exact-invariant under 90 deg rotation and flip");

    // Apply LUT to full 0..65535 ramp: verify monotonicity, base pinning (v >= fb unchanged), and knee relaxation.
    std::vector<uint16_t> ramp(65536 * 3);
    for (int v = 0; v < 65536; ++v) {
      ramp[(size_t)v * 3 + 0] = (uint16_t)v;
      ramp[(size_t)v * 3 + 1] = (uint16_t)v;
      ramp[(size_t)v * 3 + 2] = (uint16_t)v;
    }
    apply_rgb_span_precondition(p0, ramp.data(), 65536, 3);
    bool mono = true, pinned = true;
    for (int c = 0; c < 3; ++c) {
      for (int v = 1; v < 65536; ++v) {
        if (ramp[(size_t)v * 3 + c] < ramp[(size_t)(v - 1) * 3 + c]) mono = false;
      }
      for (int v = (int)fb[c]; v < 65536; ++v) {
        if (ramp[(size_t)v * 3 + c] != (uint16_t)v) pinned = false;
      }
    }
    check(mono, "apply_rgb_span_precondition 1D LUT is monotonic across 0..65535");
    check(pinned, "apply_rgb_span_precondition pins pixels >= film_base_rgb unchanged");
    // High-density knee check on expanded channel B (alpha[2] > 1): well beyond d95, density is strictly less
    // extreme than pure un-kneed power law D' = alpha * D.
    const double d_extreme = p0.d95[2] + 2.0;
    const int v_ext = (int)std::clamp(std::lround(fb[2] * std::exp2(-d_extreme)), 1L, 65535L);
    const int v_power = (int)std::clamp(std::lround(fb[2] * std::exp2(-p0.alpha[2] * d_extreme)), 1L, 65535L);
    check(ramp[(size_t)v_ext * 3 + 2] > (uint16_t)v_power,
          "high-density knee above P95 prevents over-compressing dense highlights");

    // Low-span (night/flat) gate: min(span) <= 0.45 stops -> applied == false, pixels untouched.
    std::vector<uint16_t> night((size_t)w * h * 3);
    for (int y = 0; y < h; ++y) {
      const double u = (double)y / (double)(h - 1);
      for (int x = 0; x < w; ++x) {
        const double d_r = 0.05 + 0.22 * u;  // 0.22 stop span (< 0.45)
        const double d_g = 0.05 + 0.22 * u;
        const double d_b = 0.05 + 0.90 * u;
        uint16_t* px = &night[((size_t)y * w + x) * 3];
        px[0] = (uint16_t)std::lround(fb[0] * std::exp2(-d_r));
        px[1] = (uint16_t)std::lround(fb[1] * std::exp2(-d_g));
        px[2] = (uint16_t)std::lround(fb[2] * std::exp2(-d_b));
      }
    }
    const RgbView vnight = RgbView::from_interleaved_rgb(night.data(), w, h, 3, (ptrdiff_t)w * 3);
    const RgbSpanPrecondition pnight = estimate_rgb_span_precondition(vnight, fb, ref);
    check(!pnight.applied && pnight.eff_damp == 0.0,
          "low-span night frame (min span <= 0.45 stops) skips span pre-conditioning");
    std::vector<uint16_t> night_copy = night;
    apply_rgb_span_precondition(pnight, night_copy.data(), (size_t)w * h, 3);
    check(night_copy == night, "unapplied span pre-conditioning leaves pixels byte-identical");

    // Samples at zero (a clipped channel, or a border painted black): the gamma-perturbed frame above, which is
    // pre-conditioned (p0), with 9 of its 120 rows (8% of the inner crop) at code 0 in blue alone and in every
    // channel. Their P95 density is the transmittance floor's (16.6 stops), which no negative holds: nothing is
    // applied. Before the guard the two gave alpha (1.31, 1.35, 0.75), two channels at their clamps, and (0.90, 1.01,
    // 1.09), the reference's ratios alone, in place of p0's (0.89, 1.00, 1.13).
    for (int all = 0; all < 2; ++all) {
      std::vector<uint16_t> zeros = img;
      for (int y = h / 2; y < h / 2 + 9; ++y) {
        for (int x = 0; x < w; ++x) {
          uint16_t* px = &zeros[((size_t)y * w + x) * 3];
          px[2] = 0;
          if (all) px[0] = px[1] = 0;
        }
      }
      const RgbView vz = RgbView::from_interleaved_rgb(zeros.data(), w, h, 3, (ptrdiff_t)w * 3);
      const RgbSpanPrecondition pz = estimate_rgb_span_precondition(vz, fb, ref);
      check(!pz.applied && pz.eff_damp == 0.0 && pz.alpha[0] == 1.0 && pz.alpha[1] == 1.0 && pz.alpha[2] == 1.0 &&
                pz.d95[2] > 12.0,
            std::string("a frame with 8% of its rows at zero in ") + (all ? "every channel" : "blue") +
                " is left untouched (aB=" + std::to_string(pz.alpha[2]) + ", d95B=" + std::to_string(pz.d95[2]) + ")");
      std::vector<uint16_t> zeros_copy = zeros;
      apply_rgb_span_precondition(pz, zeros_copy.data(), (size_t)w * h, 3);
      check(zeros_copy == zeros, "a frame left untouched for samples at zero keeps its pixels");
    }
  }

  // 4c. End-to-end decode() + sidecar check on an untagged gamma-perturbed RGB TIFF:
  //     confirms scan.span_precond.applied == true, full-res pixels transformed, and sidecar records span_precondition.
  {
    const fs::path tmp(make_temp_dir());
    const std::string tiff_path = (tmp / "gamma_red.tif").string();
    const int w = 240, h = 160;
    const double fb[3] = {5954.0, 5078.0, 4651.0};
    std::vector<uint16_t> img((size_t)w * h * 3);
    for (int y = 0; y < h; ++y) {
      const double u = (double)y / (double)(h - 1);
      for (int x = 0; x < w; ++x) {
        const double d = 0.05 + 2.0 * u;
        uint16_t* px = &img[((size_t)y * w + x) * 3];
        px[0] = (uint16_t)std::clamp(std::lround(fb[0] * std::exp2(-d * 0.80 * 1.25)), 1L, 65535L);
        px[1] = (uint16_t)std::clamp(std::lround(fb[1] * std::exp2(-d * 1.00 * 1.00)), 1L, 65535L);
        px[2] = (uint16_t)std::clamp(std::lround(fb[2] * std::exp2(-d * 1.17 * 0.78)), 1L, 65535L);
      }
    }
    check(write_u16_rgb_tiff(tiff_path, w, h, img), "write untagged gamma_red TIFF");

    Options o;
    Setup s;
    Scan scan;
    const bool ok =
        run_decode({"neg_process", "--film_stock", "portra160", "--light_source", "d65", "--input_profile",
                    "rec2020-g10", "--scene", "--target", "4", "-E", "1", "--gain_g", "1", "--gain_b", "1",
                    "--fit_curves", "off", "--fit_clut", "off", "--tone_stage", "off", "-P", "srgb", "-o",
                    (tmp / "out.tif").string(), tiff_path},
                   s, scan, o);
    check(ok, "decode untagged gamma_red TIFF with --input_profile rec2020-g10 succeeds");
    check(scan.uncalibrated_rgb.active && scan.uncalibrated_rgb.no_rebate, "untagged gamma_red classified active");
    check(scan.span_precond.applied && scan.span_precond.alpha[0] < 0.98 && scan.span_precond.alpha[2] > 1.02,
          "decode() applies span pre-conditioning to untagged statistical-base RGB TIFF");

    // Verify full-res pixels in scan.proc match applying span_precond to original pixels.
    std::vector<uint16_t> expected = img;
    apply_rgb_span_precondition(scan.span_precond, expected.data(), (size_t)w * h, 3);
    bool full_res_matches = scan.proc && scan.proc->imgdata.image != nullptr;
    for (int i = 0; full_res_matches && i < w * h; ++i) {
      for (int c = 0; c < 3; ++c) {
        if (scan.proc->imgdata.image[i][c] != expected[(size_t)i * 3 + c]) full_res_matches = false;
      }
    }
    check(full_res_matches, "decode() applies exact span pre-conditioning LUT to full-res RGB buffer");

    // Verify sidecar serializes film_base.uncalibrated_rgb.span_precondition.
    const float id_mat[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    Sidecar sc;
    sc.output_path = (tmp / "sidecar_test.tif").string();
    sc.files = {tiff_path};
    sc.orig_w = sc.out_w = w;
    sc.orig_h = sc.out_h = h;
    sc.is_bundle = true;
    sc.merged_matrix = id_mat;
    sc.film_base_applied = true;
    sc.film_base_source = scan.film_base.source;
    sc.film_base_rgb = {scan.film_base.rgb[0], scan.film_base.rgb[1], scan.film_base.rgb[2]};
    sc.profile_film_base_rgb = {21331, 12157, 6537};
    sc.film_base_detection = &scan.film_base;
    sc.uncalibrated_rgb = &scan.uncalibrated_rgb;
    sc.span_precond = &scan.span_precond;
    const std::string sc_path = sc.output_path + ".json";
    check(write_json_sidecar(sc, sc_path), "write_json_sidecar succeeds with span_precond");
    std::ifstream ifs(sc_path);
    nlohmann::json j = nlohmann::json::parse(ifs);
    const auto& spj = j["film_base"]["uncalibrated_rgb"]["span_precondition"];
    check(spj.is_object() && spj["applied"].get<bool>() && spj["alpha"].is_array() && spj["alpha"].size() == 3 &&
              spj["span"].is_array() && spj["ref_ratio"].is_array() && spj["d95"].is_array(),
          "sidecar records film_base.uncalibrated_rgb.span_precondition metadata");
    fs::remove_all(tmp);
  }
}

static void test_triled_crosstalk_camera_matching() {
  const fs::path tmp = fs::temp_directory_path() / ("negicc_crosstalk_cam_" + std::to_string(::getpid()));
  fs::create_directories(tmp);
  struct Cleanup {
    fs::path p;
    ~Cleanup() { std::error_code ec; fs::remove_all(p, ec); }
  } guard{tmp};

  const int w = 64, h = 64;
  std::vector<uint16_t> rgb((size_t)w * h * 3);
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      const size_t i = ((size_t)y * w + x) * 3;
      rgb[i + 0] = (uint16_t)(4000 + (x * 40));
      rgb[i + 1] = (uint16_t)(3000 + (y * 40));
      rgb[i + 2] = (uint16_t)(2500 + ((x + y) * 20));
    }
  }

  const std::string untagged_path = (tmp / "no_cam.tif").string();
  const std::string a7r4_path = (tmp / "a7r4.tif").string();
  const std::string coolscan_path = (tmp / "coolscan.tif").string();
  check(write_u16_rgb_tiff(untagged_path, w, h, rgb), "write no-camera TIFF");
  check(write_u16_rgb_tiff(a7r4_path, w, h, rgb, {}, "Sony  ", "ILCE-7RM4  "), "write A7R4-tagged TIFF");
  check(write_u16_rgb_tiff(coolscan_path, w, h, rgb, {}, "Nikon", "LS-4000 ED"), "write Coolscan-tagged TIFF");

  // Direct read_tiff_camera checks (including trailing whitespace trimming).
  {
    std::string mk, md;
    read_tiff_camera(untagged_path, mk, md);
    check(mk.empty() && md.empty(), "read_tiff_camera returns empty strings when Make/Model tags are absent");
    read_tiff_camera(a7r4_path, mk, md);
    check(mk == "Sony" && md == "ILCE-7RM4", "read_tiff_camera reads and trims Sony ILCE-7RM4 tags");
    read_tiff_camera(coolscan_path, mk, md);
    check(mk == "Nikon" && md == "LS-4000 ED", "read_tiff_camera reads Nikon LS-4000 ED tags");
  }

  auto is_identity = [](const double m[9]) {
    for (int k = 0; k < 9; ++k) {
      if (std::fabs(m[k] - (k % 4 == 0 ? 1.0 : 0.0)) > 1e-6) return false;
    }
    return true;
  };

  // 1. Untagged TIFF with no camera model under --light_source tri: bundle crosstalk must turn OFF to identity.
  {
    Options o;
    Setup s;
    Scan scan;
    const std::string out = (tmp / "out_no_cam.tif").string();
    const bool ok = run_decode({"neg_process", "--film_stock", "portra400", "--light_source", "tri", "--scene",
                                "--target", "0", "-E", "1", "--gain_g", "1", "--gain_b", "1", "--tone_stage", "off",
                                "-P", "srgb", "-o", out, untagged_path},
                               s, scan, o);
    check(ok, "decode camera-less TIFF under tri");
    check(scan.camera_model.empty() && !scan.camera_compared && !scan.camera_listed,
          "camera-less TIFF records empty model and unlisted state");
    check(s.crosstalk_off == "the scan states no camera model",
          "camera-less TIFF sets crosstalk_off reason (got '" + s.crosstalk_off + "')");
    check(s.crosstalk_row_source[0] == "identity" && s.crosstalk_row_source[1] == "identity" &&
              s.crosstalk_row_source[2] == "identity",
          "camera-less TIFF sets all crosstalk rows to identity");
    check(is_identity(s.bundle.crosstalk_matrix_d), "camera-less TIFF sets bundle crosstalk matrix to identity");
  }

  // 2. TIFF stating a listed camera model (ILCE-7RM4): bundle crosstalk stays ON.
  {
    Options o;
    Setup s;
    Scan scan;
    const std::string out = (tmp / "out_a7r4.tif").string();
    const bool ok = run_decode({"neg_process", "--film_stock", "portra400", "--light_source", "tri", "--scene",
                                "--target", "0", "-E", "1", "--gain_g", "1", "--gain_b", "1", "--tone_stage", "off",
                                "-P", "srgb", "-o", out, a7r4_path},
                               s, scan, o);
    check(ok, "decode ILCE-7RM4-tagged TIFF under tri");
    check(scan.camera_make == "Sony" && scan.camera_model == "ILCE-7RM4" && scan.camera_compared && scan.camera_listed,
          "ILCE-7RM4 TIFF matches bundle camera_models");
    check(s.crosstalk_off.empty(), "ILCE-7RM4 TIFF keeps crosstalk enabled");
    check(s.crosstalk_row_source[0] == "bundle" && s.crosstalk_row_source[1] == "bundle" &&
              s.crosstalk_row_source[2] == "bundle",
          "ILCE-7RM4 TIFF keeps bundle crosstalk rows");
    check(!is_identity(s.bundle.crosstalk_matrix_d), "ILCE-7RM4 TIFF keeps non-identity bundle crosstalk matrix");
  }

  // 3. TIFF stating Nikon LS-4000 ED under --light_source tri,light=coolscan: crosstalk OFF + Coolscan light adapt ON.
  {
    Options o;
    Setup s;
    Scan scan;
    const std::string out = (tmp / "out_coolscan.tif").string();
    const bool ok = run_decode({"neg_process", "--film_stock", "portra400", "--light_source", "tri,light=coolscan",
                                "--scene", "--target", "0", "-E", "1", "--gain_g", "1", "--gain_b", "1",
                                "--tone_stage", "off", "-P", "srgb", "-o", out, coolscan_path},
                               s, scan, o);
    check(ok, "decode Coolscan-tagged TIFF under tri,light=coolscan");
    check(scan.camera_make == "Nikon" && scan.camera_model == "LS-4000 ED" && scan.camera_compared &&
              !scan.camera_listed,
          "Coolscan TIFF is compared and marked unlisted");
    check(s.crosstalk_off.find("LS-4000 ED") != std::string::npos,
          "Coolscan TIFF crosstalk_off names LS-4000 ED (got '" + s.crosstalk_off + "')");
    check(is_identity(s.bundle.crosstalk_matrix_d), "Coolscan TIFF sets crosstalk matrix to identity");
    check(s.light_adapt.on && !s.light_adapt.identity && s.light_adapt.light.name == "coolscan" &&
              s.light_adapt.peak_nm[0] == 650.0 && s.light_adapt.peak_nm[1] == 540.0 &&
              s.light_adapt.peak_nm[2] == 450.0,
          "tri,light=coolscan activates Coolscan light adaptation at 650/540/450 nm");
  }

  // 4. Camera-less TIFF with explicit -r, -g, -b keeps the user's rows.
  {
    Options o;
    Setup s;
    Scan scan;
    const std::string out = (tmp / "out_given.tif").string();
    const bool ok = run_decode({"neg_process", "--film_stock", "portra400", "--light_source", "tri", "--scene",
                                "--target", "0", "-E", "1", "--gain_g", "1", "--gain_b", "1", "--tone_stage", "off",
                                "-r", "1.1", "-0.1", "0", "-g", "0", "1", "0", "-b", "0", "0", "1", "-P", "srgb",
                                "-o", out, untagged_path},
                               s, scan, o);
    check(ok, "decode camera-less TIFF with explicit -r/-g/-b");
    check(s.crosstalk_row_source[0] == "given" && s.crosstalk_row_source[1] == "given" &&
              s.crosstalk_row_source[2] == "given",
          "explicit -r/-g/-b rows stay marked given on camera-less TIFF");
    check(std::fabs(s.bundle.crosstalk_matrix_d[0] - 1.1) < 1e-5 &&
              std::fabs(s.bundle.crosstalk_matrix_d[1] + 0.1) < 1e-5,
          "explicit -r/-g/-b matrix values are preserved on camera-less TIFF");
  }
}

int main() {
  test_rgb_tiff_rebate_and_classification();
  test_curve_fit_guards();
  test_span_preconditioning();
  test_triled_crosstalk_camera_matching();
  if (g_fail) {
    std::printf("uncalibrated_rgb_tiff_test: FAILED\n");
    return 1;
  }
  std::printf("uncalibrated_rgb_tiff_test: all assertions passed.\n");
  return 0;
}
