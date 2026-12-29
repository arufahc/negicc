// The input checks of negicc's decode and search (negicc #309 items 1 and 2, #311 items 1a and 3, #315 item 3b):
// - scale_white_light_mosaic with no mosaic; film_base_balance_gains on a camera matrix whose determinant is 0
// - curve_shape_ok on curves whose numbers are not finite or whose reference is not above 0; the joint fit on a field
//   whose block indices leave it
// - compute_inner_crop on a crop ratio that is not a number
// - prepare_white_light_mosaic on a daylight balance that is not finite (raw_input.cc is compiled in for it, its
//   function being file-local)
// - the knob solvers on knobs and bases that are not finite; the curve fit on a grid width below 1; the roll-off
//   measure on a bracket outside the bundle and on a scan exposure that is not finite
// - read_film_base_capture on a base scaled past a double's range (#361 item 4)
// - the decode of an ROI: the same pixels whatever ROI around them is asked for, and an X-Trans ROI under 512 pixels
// - the decode of an X-Trans RAW: the same picture at one thread and at four, on every run
// - the warning on a TIFF's baked-in Adobe Camera Raw look: no look read from an empty <crs:Look/> or from a tag whose
//   name only begins with crs:Look (#608; rgb_input.cc is compiled in for it, describe_nonlinear_xmp being file-local)
// Each test fails on negicc before these checks: a wrong return, or the sanitizer stops at undefined behaviour.

#include "input/raw_input.cc"
#include "input/rgb_input.cc"
#include "negicc.h"

#include <algorithm>
#include <cstdlib>
#include <memory>
#include <unistd.h>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

// Undefined behaviour the sanitizer finds ends the test: by default it would only be printed.
extern "C" const char* __ubsan_default_options() { return "halt_on_error=1:print_stacktrace=1"; }

using namespace negicc;

static const char* g_bundle = nullptr;   // a white-light bundle file (argv[1])

template <typename F>
static bool throws(F&& f) {
  try {
    f();
  } catch (const std::invalid_argument&) {
    return true;
  }
  return false;
}

// #309 item 1: no pointer is formed from a null mosaic; a camera matrix whose determinant is 0 leaves k as it is.
// Before: a null load of color3_image; k overwritten (with 1, 1, 1) from gains divided by a determinant of 0.
static void test_white_light_balance() {
  static LibRaw none;
  const float k1[3] = {0.5f, 1.0f, 1.0f};
  scale_white_light_mosaic(&none, k1);   // returns without reading
  static LibRaw p;
  const float singular[3][3] = {{0, -1, 1}, {1, 0, -1}, {-1, 1, 0}};
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 4; ++j) p.imgdata.color.rgb_cam[i][j] = j < 3 ? singular[i][j] : 0.0f;
  const double base[3] = {19944.0, 18657.9, 2649.68};
  const int profile_base[3] = {19980, 4798, 7991};
  float k[3] = {0.5f, 0.5f, 0.5f};
  film_base_balance_gains(p, base, profile_base, k);
  assert(k[0] == 0.5f && k[1] == 0.5f && k[2] == 0.5f);
}

// #309 item 2a: a curve needs a, k, its median and its reference finite and the reference above 0. Before: each of
// these passed.
static void test_curve_shape_numbers() {
  assert(!curve_shape_ok(1e6f, -1e6f, NAN, -1.0f, 4096, 2.2f));
  for (float ref : {0.0f, -1.0f, NAN, INFINITY}) assert(!curve_shape_ok(0.1f, 0.0f, -1.0f, ref, 4096, 2.2f));
  assert(!curve_shape_ok(NAN, 0.0f, 0.0f, 5e-13f, 4096, 2.2f));
  assert(!curve_shape_ok(0.1f, NAN, -1.0f, 0.9f, 4096, 2.2f));
  assert(curve_shape_ok(0.07f, 0.0f, -1.6f, 0.97f, 4096, 2.2f, -3.7f));   // a fit's own curve passes
  assert(curve_shape_ok(0.0f, 0.0f, NAN, NAN, 4096, 2.2f));              // the identity always passes
}

// #309 item 2b: a field whose block indices do not lie in it is left out (the four-residual fit). Before: the fit wrote
// past its block sums (heap-buffer-overflow).
static void test_joint_fit_field_indices() {
  ProfileBundle b;
  load_profile_bundle(g_bundle, b);
  const ::ProfileData& pd = b.targets[3].film_prof.data;
  PipelineConfig cfg{};
  cfg.profile = pd;
  cfg.knee = 0.95f;
  cfg.encoding = negicc::ENCODE_SRGB;
  const int n = 16;
  std::vector<uint16_t> grid(n * 3);
  for (int i = 0; i < n; ++i)
    for (int c = 0; c < 3; ++c) grid[i * 3 + c] = (uint16_t)(3000 + 500 * i + 700 * c);
  const float merged[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  CurveFrame f;
  f.merged = merged;
  f.film_base[0] = 12000;
  f.film_base[1] = 12700;
  f.film_base[2] = 13400;
  f.grid = grid.data();
  f.n = n;
  std::vector<float> mu(n * 3, 50.0f), sigma(n * 3, 5.0f);
  JointFitField fi;
  fi.mu = mu.data();
  fi.sigma = sigma.data();
  fi.nbx = 1;
  fi.bx.assign(n, 0);
  fi.by.assign(n, 0);
  fi.bx[5] = 1000000;   // outside the field's one column
  const int table_n[2] = {pd.in_trc_size[1], pd.in_trc_size[2]};
  fit_input_curves_joint(cfg, f, fi, 1.0f, 1.0f, 1.0f, 50.0f, table_n);
  fi.bx[5] = 0;
  fi.by[7] = -1;   // a block row before the field
  fit_input_curves_joint(cfg, f, fi, 1.0f, 1.0f, 1.0f, 50.0f, table_n);
}

// #315 item 3b: a crop ratio that is not a number takes the whole frame. Before: (int)NaN (undefined).
static void test_inner_crop_nan() {
  const InnerCrop c = compute_inner_crop(400, 300, NAN);
  assert(c.x0 == 0 && c.y0 == 0 && c.w == 400 && c.h == 300);
}

// #311 item 1a: a daylight balance (pre_mul) that is not finite is refused; one for the second green that is not
// finite takes the first green's. Before: wb NaN, and (uint16_t)NaN for every green photosite (undefined).
static void test_pre_mul_not_finite() {
  const int W = 64, H = 48;
  for (int which : {1, 3}) {
    std::vector<uint16_t> mosaic(W * H, 4000);
    static LibRaw p;   // an RGGB mosaic as LibRaw's unpack leaves it
    auto& S = p.imgdata.sizes;
    S.raw_width = S.width = S.iwidth = W;
    S.raw_height = S.height = S.iheight = H;
    S.top_margin = S.left_margin = 0;
    S.raw_pitch = W * 2;
    p.imgdata.idata.filters = 0x94949494u;
    p.imgdata.idata.colors = 3;
    p.imgdata.rawdata.raw_image = mosaic.data();
    p.imgdata.color.maximum = 16383;
    p.imgdata.color.black = 0;
    const float pre_mul[4] = {2.0f, 1.0f, 1.5f, 1.0f};
    for (int c = 0; c < 4; ++c) p.imgdata.color.pre_mul[c] = pre_mul[c];
    p.imgdata.color.pre_mul[which] = which == 1 ? INFINITY : NAN;
    double clip = 0;
    const bool ok = prepare_white_light_mosaic(&p, clip);
    p.imgdata.rawdata.raw_image = nullptr;
    assert(which == 1 ? !ok : ok);
  }
}

// #311 item 3: the knob solvers refuse knobs and bases that are not finite; the fit a grid width below 1; the roll-off
// measure a bracket outside the bundle and, without a base from the scan, a scan exposure that is not finite. Before:
// the knobs returned true (base_e +inf gave g and b NaN); grid width 0 divided by zero; the index was read past the
// brackets; the exposure gave a NaN matrix.
static void test_search_entry_arguments() {
  ProfileBundle b;
  load_profile_bundle(g_bundle, b);
  const ::ProfileData& pd = b.targets[3].film_prof.data;
  KnobSolveResult r;
  assert(solve_grey_knobs(pd, 1.0f, 1.0f, 1.0f, 0.3f, 0.0f, 0.0f, r));
  assert(!solve_grey_knobs(pd, 1.0f, 1.0f, 1.0f, NAN, 0.0f, 0.0f, r));
  assert(!solve_grey_knobs(pd, 1.0f, 1.0f, 1.0f, 0.0f, INFINITY, 0.0f, r));
  assert(!solve_grey_knobs(pd, INFINITY, 1.0f, 1.0f, 0.5f, 0.0f, 0.0f, r));
  const float base[3] = {1, 1, 1}, bad[3] = {1, NAN, 1};
  float lab[3];
  assert(!knob_grey_lab(pd, pd, base, bad, lab) && !knob_grey_lab(pd, pd, bad, base, lab));

  std::vector<uint16_t> grid(16 * 3, 8000);
  const float merged[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  CurveFitData d;
  d.prof = &pd;
  d.merged = merged;
  d.grid = grid.data();
  d.n = 16;
  d.grid_w = 0;
  d.mu.assign(48, 50.0f);
  d.sigma.assign(48, 5.0f);
  CurveFitResult res;
  auto roll = [](const negicc::ProfileData&, const negicc::InputCurves&, float, float, float, float* q) {
    if (q) *q = 0.5f;
    return 1.0f;
  };
  assert(!fit_scene_curves(d, CurveFitOptions(), roll, res));

  std::vector<uint16_t> px(64 * 48 * 3, 9000);
  const RgbView frame = RgbView::from_interleaved_rgb(px.data(), 64, 48);
  assert(throws([&] { measure_rolloff_x_hi(b, (int)b.targets.size(), frame, 0.125, 100, 1, 1, 1, 0.9f); }));
  assert(throws([&] { measure_rolloff_x_hi(b, -1, frame, 0.125, 100, 1, 1, 1, 0.9f); }));
  assert(throws([&] { measure_rolloff_x_hi(b, 3, frame, INFINITY, 100, 1, 1, 1, 0.9f); }));
  measure_rolloff_x_hi(b, 3, frame, 0.125, 100, 1, 1, 1, 0.9f);   // valid: no throw
}

// A minimal uncompressed 16-bit CFA DNG LibRaw reads as a Sony capture (as neg_process_cli_test.py's
// write_synthetic_dng writes it, without exposure): the colour filter pattern cfa (n x n, n 2 or 6: 6 is X-Trans to
// LibRaw; 0 R, 1 G, 2 B) and each photosite's value above a black of 512, value(x, y, colour).
template <typename Value>
static void write_cfa_dng(const std::string& path, int w, int h, int n, const uint8_t* cfa, Value value) {
  std::vector<uint16_t> px((size_t)w * h);
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x) {
      const int c = cfa[(y % n) * n + x % n];
      px[(size_t)y * w + x] = (uint16_t)std::min(16383, 512 + std::max(0, value(x, y, c)));
    }
  struct Tag { uint16_t tag, type; uint32_t count; std::vector<uint8_t> val; };
  std::vector<Tag> tags;
  std::vector<uint8_t> extra;
  const uint32_t base = 512;
  auto le = [](std::vector<uint8_t>& b, uint64_t v, int n) { for (int i = 0; i < n; ++i) b.push_back((uint8_t)(v >> (8 * i))); };
  auto add = [&](uint16_t tag, uint16_t type, uint32_t count, std::vector<uint8_t> val) {
    if (val.size() > 4) {
      if (val.size() % 2) val.push_back(0);
      std::vector<uint8_t> off;
      le(off, base + extra.size(), 4);
      extra.insert(extra.end(), val.begin(), val.end());
      val = off;
    }
    val.resize(4, 0);
    tags.push_back({tag, type, count, val});
  };
  auto u32 = [&](uint32_t v) { std::vector<uint8_t> b; le(b, v, 4); return b; };
  auto u16 = [&](uint16_t v) { std::vector<uint8_t> b; le(b, v, 2); return b; };
  auto str = [](const std::string& s) { std::vector<uint8_t> b(s.begin(), s.end()); b.push_back(0); return b; };
  add(254, 4, 1, u32(0));
  add(256, 4, 1, u32(w));
  add(257, 4, 1, u32(h));
  add(258, 3, 1, u16(16));
  add(259, 3, 1, u16(1));
  add(262, 3, 1, u16(32803));
  add(271, 2, 5, str("Sony"));
  add(272, 2, 10, str("ILCE-7RM4"));
  add(277, 3, 1, u16(1));
  add(278, 4, 1, u32(h));
  add(279, 4, 1, u32((uint32_t)(px.size() * 2)));
  add(284, 3, 1, u16(1));
  std::vector<uint8_t> dim;
  le(dim, (uint64_t)n, 2);
  le(dim, (uint64_t)n, 2);
  add(33421, 3, 2, dim);
  add(33422, 1, (uint32_t)(n * n), std::vector<uint8_t>(cfa, cfa + n * n));
  add(50706, 1, 4, {1, 4, 0, 0});
  add(50708, 2, 15, str("Sony ILCE-7RM4"));
  add(50714, 4, 1, u32(512));
  add(50717, 4, 1, u32(16383));
  std::vector<uint8_t> cm;
  for (int v : {10000, 10000, 0, 10000, 0, 10000, 0, 10000, 10000, 10000, 0, 10000, 0, 10000, 0, 10000, 10000, 10000})
    le(cm, (uint32_t)v, 4);
  add(50721, 10, 9, cm);
  add(273, 4, 1, u32(base + (uint32_t)extra.size()));
  std::sort(tags.begin(), tags.end(), [](const Tag& a, const Tag& b) { return a.tag < b.tag; });
  std::vector<uint8_t> f = {'I', 'I', 42, 0, 8, 0, 0, 0};
  le(f, tags.size(), 2);
  for (const Tag& g : tags) {
    le(f, g.tag, 2);
    le(f, g.type, 2);
    le(f, g.count, 4);
    f.insert(f.end(), g.val.begin(), g.val.end());
  }
  le(f, 0, 4);
  assert(f.size() <= base);
  f.resize(base, 0);
  f.insert(f.end(), extra.begin(), extra.end());
  for (uint16_t v : px) le(f, v, 2);
  FILE* o = std::fopen(path.c_str(), "wb");
  assert(o && std::fwrite(f.data(), 1, f.size(), o) == f.size());
  std::fclose(o);
}

// An RGGB mosaic at one level per colour, +-12 of noise.
static void write_flat_dng(const std::string& path, int w, int h, const int level[3]) {
  static const uint8_t rggb[4] = {0, 1, 1, 2};
  write_cfa_dng(path, w, h, 2, rggb,
                [&](int x, int y, int c) { return level[c] + ((x * 131 + y * 197 + c * 73) % 25) - 12; });
}

// #361 item 4: read_film_base_capture refuses a base that is not finite after the crosstalk correction and the
// exposure scale. Before: a scan exposure of 1e300 s at ISO 1e300 scaled the capture's base to +inf, taken as found.
static void test_film_base_capture_not_finite() {
  char dir[] = "/tmp/decode_inputs_test_XXXXXX";
  assert(mkdtemp(dir));
  const std::string path = std::string(dir) + "/base.dng";
  const int level[3] = {9000, 8450, 7780};
  write_flat_dng(path, 640, 480, level);
  FilmBaseCapture out;
  std::string err;
  assert(read_film_base_capture(path, nullptr, nullptr, nullptr, nullptr, 0.125, 100.0, out, err));
  assert(out.roi_source == "tiles" && std::isfinite(out.rgb[0]) && out.rgb[0] > 0.0);
  err.clear();
  assert(!read_film_base_capture(path, nullptr, nullptr, nullptr, nullptr, 1e300, 1e300, out, err));
  assert(err.find("is not finite") != std::string::npos);
  std::remove(path.c_str());
  rmdir(dir);
}

// An ROI is decoded as the same pixels of the whole picture's decode, whatever ROI around them is asked for: the same
// area cut through a small ROI and a larger one is identical, at the default quality (AHD on Bayer, decoded through a
// halo; X-Trans interpolation, from the whole picture) inside the picture and at its corner, and at AAHD (-q 12, from
// the whole picture); an X-Trans ROI under LIBRAW_AHD_TILE (512) pixels a side converts, and a whole X-Trans picture
// under it is refused. Before: every ROI was decoded through a cropbox with a halo of two CFA periods, less than AHD
// reads, and AAHD's clamp to the decoded image's extremes and X-Trans interpolation's tiles made pixels depend on the
// ROI around them; an X-Trans box under 512 pixels a side failed with LibRaw's "Input/output error".
static void test_roi_decode_independent_of_roi() {
  char dir[] = "/tmp/decode_inputs_test_XXXXXX";
  assert(mkdtemp(dir));
  static const uint8_t rggb[4] = {0, 1, 1, 2};
  static const uint8_t xtrans[36] = {1, 1, 0, 1, 1, 2, 1, 1, 2, 1, 1, 0, 2, 0, 1, 0, 2, 1,
                                     1, 1, 2, 1, 1, 0, 1, 1, 0, 1, 1, 2, 0, 2, 1, 2, 0, 1};
  // A textured picture with two bright patches: one inside every ROI below, one in the ring the larger ROIs add, so
  // that the two decodes hold different extremes.
  const auto value = [](int x, int y, int c) {
    int v = 1500 + c * 400 + (int)(1200.0 * std::sin(0.11 * x + 0.4 * c) * std::cos(0.07 * y)) +
            ((x * 131 + y * 197 + c * 73) % 401) - 200;
    if (x > 250 && x < 262 && y > 240 && y < 250) v = 9000 + 1500 * c;
    if (x > 150 && x < 160 && y > 100 && y < 110) v = 14000 - 2000 * c;
    return v;
  };
  struct Case { const char* name; int n; const uint8_t* cfa; int qual; int w, h; int small[4], large[4]; };
  const Case cases[] = {
      {"Bayer inside", 2, rggb, -1, 1024, 768, {200, 150, 400, 300}, {136, 86, 528, 428}},
      {"Bayer corner", 2, rggb, -1, 1024, 768, {0, 0, 300, 200}, {0, 0, 400, 300}},
      {"Bayer inside, AAHD", 2, rggb, 12, 1024, 768, {200, 150, 400, 300}, {136, 86, 528, 428}},
      {"X-Trans inside", 6, xtrans, -1, 1032, 780, {180, 180, 300, 300}, {120, 120, 420, 420}},
      {"X-Trans corner", 6, xtrans, -1, 1032, 780, {0, 0, 300, 300}, {0, 0, 420, 420}},
  };
  for (const Case& k : cases) {
    const std::string path = std::string(dir) + "/roi.dng";
    write_cfa_dng(path, k.w, k.h, k.n, k.cfa, value);
    std::vector<uint16_t> got[2];
    const int* rois[2] = {k.small, k.large};
    for (int i = 0; i < 2; ++i) {
      std::unique_ptr<LibRaw> p(load_raw(path, true, k.qual, false, RawDecode::kRec2020, rois[i]));
      if (!p) {
        std::fprintf(stderr, "%s: the %dx%d ROI does not decode\n", k.name, rois[i][2], rois[i][3]);
        std::abort();
      }
      assert(p->imgdata.sizes.iwidth == rois[i][2] && p->imgdata.sizes.iheight == rois[i][3]);
      const int ox = k.small[0] - rois[i][0], oy = k.small[1] - rois[i][1];
      for (int y = 0; y < k.small[3]; ++y)
        for (int x = 0; x < k.small[2]; ++x)
          for (int c = 0; c < 3; ++c)
            got[i].push_back(p->imgdata.image[(size_t)(y + oy) * rois[i][2] + (x + ox)][c]);
    }
    size_t differ = 0;
    for (size_t j = 0; j < got[0].size(); ++j) differ += got[0][j] != got[1][j];
    if (differ) {
      std::fprintf(stderr, "%s: %zu of %zu values differ between the two ROIs\n", k.name, differ, got[0].size());
      std::abort();
    }
    std::remove(path.c_str());
  }
  // A whole X-Trans picture under 512 pixels a side: refused at the default quality, decoded at -q 0.
  const std::string path = std::string(dir) + "/small.dng";
  write_cfa_dng(path, 300, 300, 6, xtrans, value);
  assert(!std::unique_ptr<LibRaw>(load_raw(path, true, -1, false, RawDecode::kRec2020)));
  assert(std::unique_ptr<LibRaw>(load_raw(path, true, 0, false, RawDecode::kRec2020)));
  std::remove(path.c_str());
  rmdir(dir);
}

// An X-Trans RAW decodes to the same picture on every run and at every thread count: the sensor-RGB decode of an
// RGB-LED scan (kCameraRgb), the Rec.2020 decode and the scene decode of --material virtual (load_scene_raw), each at
// four threads several times against one thread; and the program's thread count is as it was after each. Before, only
// the white-light decode ran LibRaw's X-Trans interpolation on one thread; the others ran it on every thread, where
// its overlapping tiles read from the image what their neighbours had or had not yet written, and some hundreds of
// pixels of a 26 MP frame differed between two runs.
static void test_xtrans_decode_repeatable() {
  char dir[] = "/tmp/decode_inputs_test_XXXXXX";
  assert(mkdtemp(dir));
  static const uint8_t xtrans[36] = {1, 1, 0, 1, 1, 2, 1, 1, 2, 1, 1, 0, 2, 0, 1, 0, 2, 1,
                                     1, 1, 2, 1, 1, 0, 1, 1, 0, 1, 1, 2, 0, 2, 1, 2, 0, 1};
  // A fine texture everywhere, so that the interpolation's choice of direction, and its clamp, matter at every tile
  // border; 2064 x 2064 is five rows of five tiles.
  const auto value = [](int x, int y, int c) {
    return 2500 + c * 500 + (int)(1800.0 * std::sin(0.37 * x + 0.9 * c) * std::cos(0.29 * y)) +
           ((x * 131 + y * 197 + c * 73) % 1201) - 600;
  };
  const std::string path = std::string(dir) + "/xtrans.dng";
  write_cfa_dng(path, 2064, 2064, 6, xtrans, value);
  const int before = omp_get_max_threads();
  struct Case { const char* name; int kind; };
  for (const Case& k : {Case{"sensor RGB", 0}, Case{"Rec.2020", 1}, Case{"scene", 2}}) {
    const auto decode = [&](std::vector<uint16_t>& out) {
      std::unique_ptr<LibRaw> p(k.kind == 2 ? load_scene_raw(path, -1, nullptr, nullptr)
                                            : load_raw(path, true, -1, false,
                                                       k.kind ? RawDecode::kRec2020 : RawDecode::kCameraRgb));
      if (!p) {
        std::fprintf(stderr, "X-Trans, %s: does not decode\n", k.name);
        std::abort();
      }
      const size_t n = (size_t)p->imgdata.sizes.iwidth * p->imgdata.sizes.iheight;
      out.resize(n * 3);
      for (size_t i = 0; i < n; ++i)
        for (int c = 0; c < 3; ++c) out[i * 3 + c] = p->imgdata.image[i][c];
    };
    std::vector<uint16_t> one, many;
    omp_set_num_threads(1);
    decode(one);
    assert(omp_get_max_threads() == 1);
    omp_set_num_threads(4);
    for (int run = 0; run < 4; ++run) {
      decode(many);
      assert(omp_get_max_threads() == 4);
      size_t differ = 0;
      for (size_t j = 0; j < one.size() && j < many.size(); ++j) differ += one[j] != many[j];
      if (one.size() != many.size() || differ) {
        std::fprintf(stderr, "X-Trans, %s: %zu of %zu values differ between one thread and four (run %d)\n", k.name,
                     differ, one.size(), run);
        std::abort();
      }
    }
  }
  omp_set_num_threads(before);
  std::remove(path.c_str());
  rmdir(dir);
}

// #608: the look named in an XMP packet is the one inside its <crs:Look> element. Before: an empty <crs:Look/> took the
// next crs:Name of the packet (a mask's, here) as the look's, and <crs:LookTable> was taken for <crs:Look>.
static void test_xmp_look() {
  const std::string head = "<rdf:Description crs:AlreadyApplied=\"True\" crs:ToneCurveName2012=\"Linear\">";
  const std::string mask =
      "<crs:MaskGroupBasedCorrections><rdf:li crs:Name=\"Sky mask\"/></crs:MaskGroupBasedCorrections>";
  const std::string tail = "</rdf:Description>";
  assert(describe_nonlinear_xmp(head + "<crs:Look/>" + mask + tail).empty());
  assert(describe_nonlinear_xmp(head + "<crs:Look crs:Name=\"\"/>" + mask + tail).empty());
  assert(describe_nonlinear_xmp(head + "<crs:Look\n crs:Name=\"\" />" + mask + tail).empty());
  assert(describe_nonlinear_xmp(head + "<crs:LookTable>t</crs:LookTable>" + mask + tail).empty());
  assert(describe_nonlinear_xmp(head + "<crs:LookName crs:Name=\"Adobe Color\"/>" + tail).empty());
  // A look that is there is still named: in an element, in the start tag's attributes, and after a prefixed tag.
  const std::string color = "<crs:Look><rdf:Description crs:Name=\"Adobe Color\"/></crs:Look>";
  assert(describe_nonlinear_xmp(head + color + mask + tail) == "look \"Adobe Color\"");
  assert(describe_nonlinear_xmp(head + "<crs:Look crs:Name=\"Vivid\"/>" + mask + tail) == "look \"Vivid\"");
  assert(describe_nonlinear_xmp(head + "<crs:LookTable>t</crs:LookTable>" + color + tail) == "look \"Adobe Color\"");
  assert(describe_nonlinear_xmp(head + "<crs:Look><crs:Name>Linear Look</crs:Name></crs:Look>" + tail).empty());
}

// #684: explicit two-phase RawInputSession and RgbInputSession match load_raw and load_rgb_input bit-for-bit without
// HalfSizeAnalysis / ChannelBalance callbacks, release their half-size buffers before full decode/crop, and reject
// out-of-bounds ROIs before half-size preparation.
static void test_input_sessions() {
  char dir[] = "/tmp/decode_sessions_test_XXXXXX";
  assert(mkdtemp(dir));

  // 1. RawInputSession (white-light with channel balance and ROI) vs load_raw.
  static const uint8_t bayer[4] = {0, 1, 1, 2};
  const auto val = [](int x, int y, int c) {
    return 1800 + c * 600 + ((x * 53 + y * 97 + c * 31) % 900);
  };
  const std::string dng_path = std::string(dir) + "/bayer.dng";
  write_cfa_dng(dng_path, 96, 64, 2, bayer, val);
  const int roi[4] = {12, 8, 48, 32};
  const float k_bal[3] = {0.9f, 1.0f, 0.75f};

  std::vector<uint16_t> cb_half;
  std::unique_ptr<LibRaw> cb_full(load_raw(
      dng_path, true, 0, false, RawDecode::kWhiteLight, roi,
      [&](const LibRaw& h) {
        const size_t npix = (size_t)h.imgdata.sizes.iwidth * h.imgdata.sizes.iheight;
        cb_half.resize(npix * 4);
        for (size_t p = 0; p < npix; ++p)
          for (int c = 0; c < 4; ++c) cb_half[p * 4 + c] = h.imgdata.image[p][c];
        return true;
      },
      [&](const LibRaw&, float k[3]) {
        for (int c = 0; c < 3; ++c) k[c] = k_bal[c];
      }));
  assert(cb_full != nullptr);

  negicc::RawInputSession raw_sess;
  assert(raw_sess.open(dng_path, true, RawDecode::kWhiteLight));
  assert(raw_sess.is_open() && raw_sess.is_white_light());
  const int bad_roi[4] = {200, 0, 16, 16};
  assert(!raw_sess.set_roi(bad_roi, false));
  assert(raw_sess.set_roi(roi, false));
  assert(raw_sess.prepare_half_size());
  assert(raw_sess.has_half_size());
  assert(raw_sess.apply_white_light_balance(k_bal));
  const LibRaw& sess_half = raw_sess.half_size();
  const size_t hnpix = (size_t)sess_half.imgdata.sizes.iwidth * sess_half.imgdata.sizes.iheight;
  assert(hnpix * 4 == cb_half.size());
  for (size_t p = 0; p < hnpix; ++p)
    for (int c = 0; c < 4; ++c) assert(sess_half.imgdata.image[p][c] == cb_half[p * 4 + c]);
  assert(raw_sess.release_half_size());
  assert(!raw_sess.has_half_size());
  std::unique_ptr<LibRaw> sess_full = raw_sess.decode_full(0);
  assert(sess_full != nullptr);
  assert(sess_full->imgdata.sizes.iwidth == cb_full->imgdata.sizes.iwidth);
  assert(sess_full->imgdata.sizes.iheight == cb_full->imgdata.sizes.iheight);
  const size_t fn = (size_t)cb_full->imgdata.sizes.iwidth * cb_full->imgdata.sizes.iheight * 3;
  for (size_t i = 0; i < fn / 3; ++i)
    for (int c = 0; c < 3; ++c) assert(sess_full->imgdata.image[i][c] == cb_full->imgdata.image[i][c]);

  // 2. RgbInputSession (16-bit linear RGB TIFF with ROI) vs load_rgb_input.
  const std::string tif_path = std::string(dir) + "/rgb.tif";
  {
    std::vector<uint16_t> rgb(64 * 48 * 3);
    for (int y = 0; y < 48; ++y)
      for (int x = 0; x < 64; ++x)
        for (int c = 0; c < 3; ++c)
          rgb[((size_t)y * 64 + x) * 3 + c] = (uint16_t)(4000 + x * 400 + y * 200 + c * 1500);
    std::FILE* f = std::fopen(tif_path.c_str(), "wb");
    assert(f != nullptr);
    // Minimal uncompressed 16-bit RGB baseline TIFF.
    const uint32_t pix_bytes = (uint32_t)(rgb.size() * 2);
    const uint32_t bps_off = 8 + pix_bytes;
    const uint32_t ifd_off = bps_off + 6;
    auto w16 = [&](uint16_t v) { std::fwrite(&v, 2, 1, f); };
    auto w32 = [&](uint32_t v) { std::fwrite(&v, 4, 1, f); };
    auto tag = [&](uint16_t t, uint16_t ty, uint32_t cnt, uint32_t v) { w16(t); w16(ty); w32(cnt); w32(v); };
    std::fwrite("II", 1, 2, f);
    w16(42);
    w32(ifd_off);
    std::fwrite(rgb.data(), 2, rgb.size(), f);
    w16(16); w16(16); w16(16);
    w16(8);
    tag(256, 4, 1, 64);
    tag(257, 4, 1, 48);
    tag(258, 3, 3, bps_off);
    tag(259, 3, 1, 1);
    tag(262, 3, 1, 2);
    tag(273, 4, 1, 8);
    tag(277, 3, 1, 3);
    tag(279, 4, 1, pix_bytes);
    w32(0);
    std::fclose(f);
  }
  const int tif_roi[4] = {8, 6, 32, 24};
  std::string cb_src, sess_src;
  std::vector<uint16_t> cb_rgb_half;
  FrameDetectionParams det_p;
  std::unique_ptr<LibRaw> cb_rgb(load_rgb_input(
      {tif_path}, InputMode::kRgbFile, true, -1, false, tif_roi,
      [&](const LibRaw& h) {
        const size_t npix = (size_t)h.imgdata.sizes.iwidth * h.imgdata.sizes.iheight;
        cb_rgb_half.resize(npix * 4);
        for (size_t p = 0; p < npix; ++p)
          for (int c = 0; c < 4; ++c) cb_rgb_half[p * 4 + c] = h.imgdata.image[p][c];
        return true;
      },
      nullptr, det_p, cb_src));
  assert(cb_rgb != nullptr);

  negicc::RgbInputSession rgb_sess;
  assert(rgb_sess.open({tif_path}, InputMode::kRgbFile, true, -1, false, true, sess_src));
  assert(rgb_sess.is_open() && rgb_sess.width() == 64 && rgb_sess.height() == 48);
  assert(sess_src == cb_src);
  assert(!rgb_sess.resolve_region(bad_roi, nullptr, det_p));
  assert(rgb_sess.resolve_region(tif_roi, nullptr, det_p));
  assert(rgb_sess.prepare_half_size());
  assert(rgb_sess.has_half_size());
  const LibRaw& rh = rgb_sess.half_size();
  const size_t rhnpix = (size_t)rh.imgdata.sizes.iwidth * rh.imgdata.sizes.iheight;
  assert(rhnpix * 4 == cb_rgb_half.size());
  for (size_t p = 0; p < rhnpix; ++p)
    for (int c = 0; c < 4; ++c) assert(rh.imgdata.image[p][c] == cb_rgb_half[p * 4 + c]);
  rgb_sess.release_half_size();
  assert(!rgb_sess.has_half_size());
  std::unique_ptr<LibRaw> sess_rgb = rgb_sess.take_full();
  assert(sess_rgb != nullptr);
  assert(sess_rgb->imgdata.sizes.iwidth == cb_rgb->imgdata.sizes.iwidth);
  assert(sess_rgb->imgdata.sizes.iheight == cb_rgb->imgdata.sizes.iheight);
  for (size_t i = 0; i < (size_t)32 * 24; ++i)
    for (int c = 0; c < 3; ++c) assert(sess_rgb->imgdata.image[i][c] == cb_rgb->imgdata.image[i][c]);

  std::remove(dng_path.c_str());
  std::remove(tif_path.c_str());
  rmdir(dir);
}

int main(int argc, char** argv) {
  // The white-light bundle the knob and fit tests load (the built-in Portra 400 D65 one); argv[1]
  // runs one test by name.
  g_bundle = "profiles/Portra400-A7R4-D65/bundle.json";
  const std::string t = argc > 1 ? argv[1] : "";
  if (t.empty() || t == "balance") test_white_light_balance();
  if (t.empty() || t == "curve") test_curve_shape_numbers();
  if (t.empty() || t == "field") test_joint_fit_field_indices();
  if (t.empty() || t == "crop") test_inner_crop_nan();
  if (t.empty() || t == "pre_mul") test_pre_mul_not_finite();
  if (t.empty() || t == "search") test_search_entry_arguments();
  if (t.empty() || t == "film_base_capture") test_film_base_capture_not_finite();
  if (t.empty() || t == "roi") test_roi_decode_independent_of_roi();
  if (t.empty() || t == "xtrans_repeatable") test_xtrans_decode_repeatable();
  if (t.empty() || t == "xmp_look") test_xmp_look();
  if (t.empty() || t == "sessions") test_input_sessions();
  std::printf("decode_inputs_test%s%s: all assertions passed.\n", t.empty() ? "" : " ", t.c_str());
  return 0;
}
