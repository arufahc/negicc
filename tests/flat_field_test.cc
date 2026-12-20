// Unit test of measure_flat_field and read_flat_field: the flat field measured from synthetic mosaics of the empty gate
// (Bayer and X-Trans, a gate open to the sensor's edges or masked along either axis, narrower than half the sensor,
// strong vignetting, the falloff across a mask's shadow), the images it refuses, and what read_flat_field takes.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

#include "negicc.h"

using namespace negicc;

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAILED line %d: %s\n", __LINE__, #c); std::exit(1); } } while (0)

namespace {

constexpr int kW = 3000, kH = 2000;     // sensor pixels: a 46 x 31 grid of 64-pixel blocks
constexpr float kClip = 16000.0f;

// RGGB Bayer and Fujifilm's X-Trans, as apply_cfa's 6x6 pattern (0 red, 1 green, 2 blue).
void bayer(uint8_t p[36]) {
  for (int y = 0; y < 6; ++y)
    for (int x = 0; x < 6; ++x) p[y * 6 + x] = (y % 2 == 0) ? (x % 2 == 0 ? 0 : 1) : (x % 2 == 0 ? 1 : 2);
}
void xtrans(uint8_t p[36]) {
  static const char* rows[6] = {"GGRGGB", "GGBGGR", "BRGRBG", "GGBGGR", "GGRGGB", "RBGBRG"};
  for (int y = 0; y < 6; ++y)
    for (int x = 0; x < 6; ++x) p[y * 6 + x] = rows[y][x] == 'R' ? 0 : rows[y][x] == 'G' ? 1 : 2;
}

// The scene: the light's gain at half-size pixel (hx, hy) for channel c, 1 at the centre: radial vignetting of ev
// stops at the corners and a red-to-blue cast across the width.
struct Field {
  double ev = 0.5;
  double truth(int c, double hx, double hy) const {
    const double cx = kW / 4.0, cy = kH / 4.0;
    const double r2 = ((hx - cx) * (hx - cx) + (hy - cy) * (hy - cy)) / (cx * cx + cy * cy);
    const double u = (hx - cx) / cx;
    const double cast = c == 0 ? 1.0 + 0.04 * u : c == 2 ? 1.0 - 0.04 * u : 1.0;
    return std::exp2(-ev * r2) * cast;
  }
};

// The gate, in half-size pixels [x0, x1) x [y0, y1); outside it, an opaque mask with a little read noise.
struct Gate {
  int x0 = 0, x1 = kW / 2, y0 = 0, y1 = kH / 2;
};

uint32_t g_seed = 12345;
double uniform() {   // [0, 1)
  g_seed = g_seed * 1664525u + 1013904223u;
  return (g_seed >> 8) / 16777216.0;
}

// The black-subtracted mosaic of the empty gate: level[c] at the centre, 1% noise, the mask at 0-2 DN.
std::vector<uint16_t> mosaic(const uint8_t pat[36], const Field& f, const Gate& g, const double level[3],
                             bool texture = false) {
  std::vector<uint16_t> m((size_t)kW * kH);
  for (int y = 0; y < kH; ++y) {
    for (int x = 0; x < kW; ++x) {
      const int c = pat[(y % 6) * 6 + x % 6];
      const int hx = x / 2, hy = y / 2;
      double v;
      if (hx < g.x0 || hx >= g.x1 || hy < g.y0 || hy >= g.y1) {
        v = 2.0 * uniform();
      } else {
        v = level[c] * f.truth(c, hx + 0.5, hy + 0.5) * (1.0 + 0.02 * (uniform() - 0.5));
        // A picture rather than the empty gate: blotches the size of a few blocks.
        if (texture) v *= 0.6 + 0.4 * std::sin(hx / 37.0) * std::cos(hy / 23.0) + 0.3 * std::sin(hx * hy / 9000.0);
      }
      m[(size_t)y * kW + x] = (uint16_t)std::lround(std::min(65535.0, std::max(0.0, v)));
    }
  }
  return m;
}

const double kLevel[3] = {7000.0, 10000.0, 6000.0};

FlatFieldPtr measure(const std::vector<uint16_t>& m, const uint8_t pat[36], FlatMeasurement& found) {
  return measure_flat_field(m.data(), kW, kW, kH, pat, kClip, "test", &found);
}

// The largest relative error of the grid against the truth over the blocks [bx0, bx1) x [by0, by1).
double worst_error(const FlatField& flat, const Field& f, int bx0, int bx1, int by0, int by1) {
  const int B = flat.block(), gw = flat.grid_w();
  double worst = 0.0;
  for (int by = by0; by < by1; ++by)
    for (int bx = bx0; bx < bx1; ++bx)
      for (int c = 0; c < 3; ++c) {
        const double t = f.truth(c, (bx + 0.5) * B, (by + 0.5) * B);
        worst = std::max(worst, std::fabs(flat.gain()[((size_t)by * gw + bx) * 3 + c] / t - 1.0));
      }
  return worst;
}

std::string refusal(const std::vector<uint16_t>& m, const uint8_t pat[36], int w = kW, int h = kH) {
  try {
    measure_flat_field(m.data(), w, w, h, pat, kClip, "test");
  } catch (const std::invalid_argument& e) {
    return e.what();
  }
  return "";
}

}  // namespace

int main() {
  uint8_t bay[36], xt[36];
  bayer(bay);
  xtrans(xt);
  const int B = kFlatBlock, gw = kW / 2 / B, gh = kH / 2 / B;

  // A gate open to the sensor's edges, Bayer and X-Trans: measured to the edge, within 1% of the truth everywhere.
  for (const uint8_t* pat : {bay, xt}) {
    Field f;
    FlatMeasurement m;
    const FlatFieldPtr flat = measure(mosaic(pat, f, Gate(), kLevel), pat, m);
    CHECK(flat && flat->grid_w() == gw && flat->grid_h() == gh);
    CHECK(m.gate_x0 == 0 && m.gate_x1 == gw * B && m.gate_y0 == 0 && m.gate_y1 == gh * B);
    CHECK(m.interior_x0 == 0 && m.interior_x1 == gw * B && m.interior_y0 == 0 && m.interior_y1 == gh * B);
    CHECK(worst_error(*flat, f, 1, gw - 1, 1, gh - 1) < 0.01);
    CHECK(m.roughness < 0.01);
    CHECK(m.clipped_fraction == 0.0);
    CHECK(std::fabs(m.centre_level[1] - kLevel[1]) < 0.02 * kLevel[1]);
  }

  // An open gate with 2 stops of vignetting at the corners (a quarter of the centre, under the old half-of-centre
  // threshold): still no mask found, so the corners are measured and corrected, not held.
  {
    Field f;
    f.ev = 2.0;
    FlatMeasurement m;
    const FlatFieldPtr flat = measure(mosaic(bay, f, Gate(), kLevel), bay, m);
    CHECK(m.gate_x0 == 0 && m.gate_x1 == gw * B && m.gate_y0 == 0 && m.gate_y1 == gh * B);
    CHECK(m.interior_x0 == 0 && m.interior_x1 == gw * B);
    CHECK(worst_error(*flat, f, 1, gw - 1, 1, gh - 1) < 0.02);
    CHECK(m.vignetting_ev > 1.5);
  }

  // A gate that opens 38% of the sensor's height (a strip: a smaller format's mask in the carrier): found at its
  // edges, not lost to the mask's majority.
  for (bool zero_noise : {false, true}) {
    Field f;
    Gate g;
    g.x0 = 160;
    g.x1 = 1340;
    g.y0 = 310;
    g.y1 = 310 + 380;
    std::vector<uint16_t> img = mosaic(bay, f, g, kLevel);
    if (zero_noise)
      for (int y = 0; y < kH; ++y)
        for (int x = 0; x < kW; ++x)
          if (x / 2 < g.x0 || x / 2 >= g.x1 || y / 2 < g.y0 || y / 2 >= g.y1) img[(size_t)y * kW + x] = 0;
    FlatMeasurement m;
    const FlatFieldPtr flat = measure(img, bay, m);
    CHECK(std::abs(m.gate_x0 - g.x0) <= B && std::abs(m.gate_x1 - g.x1) <= B);
    CHECK(std::abs(m.gate_y0 - g.y0) <= B && std::abs(m.gate_y1 - g.y1) <= B);
    // The measured blocks keep kFlatEdgeMargin from the detected gate edge (at most half a block from the true edge).
    CHECK(m.interior_x0 >= m.gate_x0 + kFlatEdgeMargin && m.interior_x1 <= m.gate_x1 - kFlatEdgeMargin);
    CHECK(m.interior_y0 >= m.gate_y0 + kFlatEdgeMargin && m.interior_y1 <= m.gate_y1 - kFlatEdgeMargin);
    CHECK(m.interior_x0 >= g.x0 + kFlatEdgeMargin - B / 2 && m.interior_x1 <= g.x1 - kFlatEdgeMargin + B / 2);
    CHECK(m.interior_y0 >= g.y0 + kFlatEdgeMargin - B / 2 && m.interior_y1 <= g.y1 - kFlatEdgeMargin + B / 2);
    CHECK(worst_error(*flat, f, m.interior_x0 / B, m.interior_x1 / B, m.interior_y0 / B, m.interior_y1 / B) < 0.01);
  }

  // A mask at the left and right only (a gate open to the top and bottom): the margin only at the mask's edges.
  {
    Field f;
    Gate g;
    g.x0 = 200;
    g.x1 = 1300;
    FlatMeasurement m;
    measure(mosaic(xt, f, g, kLevel), xt, m);
    CHECK(std::abs(m.gate_x0 - g.x0) <= B && std::abs(m.gate_x1 - g.x1) <= B);
    CHECK(m.gate_y0 == 0 && m.gate_y1 == gh * B);
    CHECK(m.interior_y0 == 0 && m.interior_y1 == gh * B);
    CHECK(m.interior_x0 >= m.gate_x0 + kFlatEdgeMargin && m.interior_x1 <= m.gate_x1 - kFlatEdgeMargin);
    CHECK(m.interior_x0 >= g.x0 + kFlatEdgeMargin - B / 2 && m.interior_x1 <= g.x1 - kFlatEdgeMargin + B / 2);
  }

  // Across a mask's shadow, to the gate's edge, the falloff goes on: the blocks there are closer to the truth than
  // the nearest measured block's value would be.
  {
    Field f;
    f.ev = 1.5;
    Gate g;
    g.x0 = 128;
    g.x1 = 1500 - 128;
    FlatMeasurement m;
    const FlatFieldPtr flat = measure(mosaic(bay, f, g, kLevel), bay, m);
    const int first = m.interior_x0 / B, by = gh / 2;
    const int edge = (g.x0 + B / 2) / B;   // the gate's first block
    CHECK(edge < first);
    for (int bx = edge; bx < first; ++bx) {
      for (int c = 0; c < 3; ++c) {
        const double t = f.truth(c, (bx + 0.5) * B, (by + 0.5) * B);
        const double held = f.truth(c, (first + 0.5) * B, (by + 0.5) * B);
        const double err = std::fabs(flat->gain()[((size_t)by * gw + bx) * 3 + c] / t - 1.0);
        CHECK(err < std::fabs(held / t - 1.0));
        CHECK(err < 0.01);
      }
    }
  }

  // Refused: an image that clips, one too dark, a picture rather than the empty gate, a black frame, one too small.
  {
    Field f;
    const double hot[3] = {7000.0, 17000.0, 6000.0};
    CHECK(refusal(mosaic(bay, f, Gate(), hot), bay).find("clips") != std::string::npos);
    const double dark[3] = {100.0, 200.0, 100.0};
    CHECK(refusal(mosaic(bay, f, Gate(), dark), bay).find("below 1/64") != std::string::npos);
    CHECK(refusal(mosaic(bay, f, Gate(), kLevel, true), bay).find("not of the empty gate") != std::string::npos);
    std::vector<uint16_t> black((size_t)kW * kH, 0);
    CHECK(refusal(black, bay).find("no open gate") != std::string::npos);
    // Only mask read noise across the entire sensor (0..2 DN): refused as too dark.
    std::vector<uint16_t> noise((size_t)kW * kH);
    for (uint16_t& px : noise) px = (uint16_t)(uniform() * 2.0);
    CHECK(refusal(noise, bay).find("below 1/64") != std::string::npos);
    Gate shut;   // a mask over all but a sliver
    shut.x0 = 0;
    shut.x1 = 90;
    CHECK(refusal(mosaic(bay, f, shut, kLevel), bay).find("no open gate") != std::string::npos);
    std::vector<uint16_t> tiny(200 * 200, 1000);
    CHECK(refusal(tiny, bay, 200, 200).find("too small") != std::string::npos);
  }

  // read_flat_field: no file, a valid .npz (measured left empty), a ZIP that is no .npz flat field, and a file that
  // is neither.
  {
    auto npy_bytes = [](const std::string& dict, const std::vector<uint8_t>& payload) {
      std::string hdr = dict;
      hdr.insert(hdr.find(':') + 1, 117 - dict.size(), ' ');
      hdr.push_back('\n');
      std::vector<uint8_t> out = {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0, 118, 0};
      out.insert(out.end(), hdr.begin(), hdr.end());
      out.insert(out.end(), payload.begin(), payload.end());
      return out;
    };
    auto write_zip = [](const std::string& path,
                        const std::vector<std::pair<std::string, std::vector<uint8_t>>>& entries) {
      std::vector<uint8_t> zip, cd;
      auto u16 = [](std::vector<uint8_t>& v, uint32_t x) {
        v.push_back((uint8_t)(x & 0xFF));
        v.push_back((uint8_t)((x >> 8) & 0xFF));
      };
      auto u32 = [&](std::vector<uint8_t>& v, uint32_t x) {
        u16(v, x & 0xFFFF);
        u16(v, x >> 16);
      };
      for (const auto& e : entries) {
        const uint32_t off = (uint32_t)zip.size(), n = (uint32_t)e.second.size(), name = (uint32_t)e.first.size();
        u32(zip, 0x04034b50u);
        for (uint32_t x : {20u, 0u, 0u, 0u, 0u}) u16(zip, x);
        for (uint32_t x : {0u, n, n}) u32(zip, x);
        u16(zip, name);
        u16(zip, 0);
        zip.insert(zip.end(), e.first.begin(), e.first.end());
        zip.insert(zip.end(), e.second.begin(), e.second.end());
        u32(cd, 0x02014b50u);
        for (uint32_t x : {20u, 20u, 0u, 0u, 0u, 0u}) u16(cd, x);
        for (uint32_t x : {0u, n, n}) u32(cd, x);
        for (uint32_t x : {name, 0u, 0u, 0u, 0u}) u16(cd, x);
        u32(cd, 0);
        u32(cd, off);
        cd.insert(cd.end(), e.first.begin(), e.first.end());
      }
      const uint32_t cd_off = (uint32_t)zip.size(), count = (uint32_t)entries.size();
      zip.insert(zip.end(), cd.begin(), cd.end());
      u32(zip, 0x06054b50u);
      for (uint32_t x : {0u, 0u, count, count}) u16(zip, x);
      u32(zip, (uint32_t)cd.size());
      u32(zip, cd_off);
      u16(zip, 0);
      std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(zip.data()), (std::streamsize)zip.size());
    };
    auto make_tmp = [](const char* pattern) {
      std::string s(pattern);
      const int fd = mkstemp(s.data());
      CHECK(fd >= 0);
      close(fd);
      return s;
    };

    std::optional<FlatMeasurement> measured = FlatMeasurement{};
    std::string err;
    CHECK(!read_flat_field("/nonexistent/flat.ARW", measured, err));
    CHECK(err.find("is not a file") != std::string::npos);
    CHECK(!measured);

    const std::string good_npz = make_tmp("/tmp/negicc_flat_ok_XXXXXX");
    const std::string zip = make_tmp("/tmp/negicc_flat_badzip_XXXXXX");
    const std::string txt = make_tmp("/tmp/negicc_flat_badtxt_XXXXXX");
    {
      std::vector<float> gains(2 * 2 * 3, 1.0f);
      gains[0] = 0.75f;
      std::vector<uint8_t> gbytes(gains.size() * sizeof(float));
      std::memcpy(gbytes.data(), gains.data(), gbytes.size());
      const std::string info_text = "{\"block\": 8, \"shape\": [16, 16], \"id\": \"unit_npz\"}";
      const std::vector<uint8_t> ibytes(info_text.begin(), info_text.end());
      write_zip(good_npz, {{"gain.npy", npy_bytes("{'descr': '<f4', 'fortran_order': False, 'shape': (2, 2, 3), }",
                                                  gbytes)},
                           {"info.npy", npy_bytes("{'descr': '|S" + std::to_string(ibytes.size()) +
                                                  "', 'fortran_order': False, 'shape': (), }", ibytes)}});
      std::ofstream(zip, std::ios::binary) << "PK\x03\x04 not a real archive";
      std::ofstream(txt, std::ios::binary) << "not a RAW at all, only some text that is long enough";
    }
    measured = FlatMeasurement{};
    err.clear();
    const FlatFieldPtr npz = read_flat_field(good_npz, measured, err);
    CHECK(npz && err.empty() && !measured);
    CHECK(npz->id() == "unit_npz" && npz->block() == 8 && npz->gain() == std::vector<float>({
        0.75f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f}));
    err.clear();
    CHECK(!read_flat_field(zip, measured, err));
    CHECK(!err.empty() && err.find("neither") == std::string::npos);
    err.clear();
    CHECK(!read_flat_field(txt, measured, err));
    CHECK(err.find("neither a flat field .npz nor a RAW") != std::string::npos);
    CHECK(!measured);
    std::remove(good_npz.c_str());
    std::remove(zip.c_str());
    std::remove(txt.c_str());
  }

  printf("all assertions passed\n");
  return 0;
}
