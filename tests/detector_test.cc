// Regression test suite for negicc's frame detector (frame_detector.cc):
// - 0.5 degree 16-phase sub-pixel sweep and -3 degree tilted strip gap widths (3.2)
// - Forced-6x6 relaid frame end does not report a gap inside the picture (3.2)
// - No-light carrier scenes (6x6 in tight holder, 6x7 base-to-border) at 0.15% noise (3.6)
// - Picture-fills-the-image scene yields conf < 0.5 with no_film_base reason (3.7)
// - Three-frame 6x6 strip (horizontal and vertical transposed) selection, secondaries, and ~60 px gaps (3.15, 5.3)
// - Low px/mm 35mm strip with sprocket perforations beats 6x9 (3.15)
// - Degenerate inputs and small-crop early return leave out.ok == false (3.15, 5.3)
// - OpenMP 1 vs 8 thread determinism (5.3)
// - The segment scan ends on a small image whose run starts and ends at one column (negicc #263)
// - Inputs outside their stated ranges are refused: white and black levels, a channel's origin, the tilt range, the
//   crop inset, film_sample_patch's image and patch, film_image_from_interleaved's pixels and channels (negicc #307)
// - A second reading along the other axis whose transverse edges are weak does not overrule the first (negicc #317)
// - Unclipped perforations three stops brighter than the rebate, against the holder's edge, are light, not the film
//   base: the frame is boxed without the hole rows (negicc #404)
// - A nominal length laid from a frame's bounded end stops at a holder column on the way, and the frame stays partial
//   (negicc #437)

#include "preprocess/frame_detector.h"
#include "preprocess/film_base.h"

#include <algorithm>
#include <cassert>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <csignal>
#include <cstring>
#include <omp.h>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

using namespace negicc;

// Undefined behaviour the sanitizer finds ends the test: by default it would only be printed.
extern "C" const char* __ubsan_default_options() { return "halt_on_error=1:print_stacktrace=1"; }

namespace {

#define CHECK(cond, ...)                                                       \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);                \
      std::fprintf(stderr, __VA_ARGS__);                                       \
      std::fprintf(stderr, "\n");                                              \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

struct SceneRGB {
  int w = 0, h = 0;
  std::vector<uint16_t> data;
  FilmImage image() const {
    return film_image_from_interleaved(data.data(), w, h, 3, 0, 65535.0f);
  }
};

// Rotates image point (x, y) around (cx, cy) by -theta_deg into strip coordinates (sx, sy).
inline void to_strip_coords(float x, float y, float cx, float cy, float theta_deg, float& sx, float& sy) {
  const float rad = theta_deg * 3.14159265358979323846f / 180.0f;
  const float c = std::cos(rad), s = std::sin(rad);
  const float dx = x - cx, dy = y - cy;
  sx = cx + c * dx + s * dy;
  sy = cy - s * dx + c * dy;
}

// Builds a synthetic negative film strip scene with configurable holder/light/base/frames, tilt, and shot noise.
// band_u, band_k: the picture beyond band_u along the strip (in frame lengths from its centre) is band_k times as
// dense, a band across the frame; fade: the picture blends into the base over this fraction of the frame at each end
// (soft frame ends); hole_level: the perforations' light (unclipped below 0.98); base_scale: the film base's level
// against the default; hole_halo_px: each perforation's light falls off evenly in log2 over this many px around it,
// as a lens spreads it; holder_from_px: the image's columns from this one on are the holder (a holder across the
// strip). Their defaults leave the scene as it is.
SceneRGB make_strip_scene(int W, int H, float ppm, float frame_along_mm, float frame_across_mm,
                          float film_width_mm, float gap_mm, int n_frames, float shift_x_px,
                          float theta_deg, bool has_holder, bool has_bare_light, bool sprockets,
                          bool vertical_strip, float noise_sigma, uint32_t seed = 12345, float band_u = 9.0f,
                          float band_k = 1.0f, float fade = 0.0f, float hole_level = 0.985f,
                          float base_scale = 1.0f, float hole_halo_px = 0.0f, int holder_from_px = -1) {
  SceneRGB sc;
  sc.w = W;
  sc.h = H;
  sc.data.resize((size_t)W * H * 3);

  std::mt19937 rng(seed);
  std::normal_distribution<float> nd(0.0f, noise_sigma);

  // Typical orange-masked negative levels (fraction of 65535):
  //   base: R=0.26, G=0.15, B=0.09 (orange mask: R > G > B, max ~0.26 < 0.90)
  //   picture: textured 0.03..0.14 in R, scaled proportionally in G/B
  //   holder: 0.0015 (dark carrier)
  //   light: 0.98 (clipped/bright backlight)
  const float base_rgb[3] = {0.26f * base_scale, 0.15f * base_scale, 0.09f * base_scale};
  const float holder_rgb[3] = {0.0015f, 0.0012f, 0.0010f};
  const float light_rgb[3] = {0.985f, 0.985f, 0.985f};

  const float frame_len = frame_along_mm * ppm;
  const float frame_h = frame_across_mm * ppm;
  const float strip_h = film_width_mm * ppm;
  const float gap_px = gap_mm * ppm;
  const float pitch = frame_len + gap_px;

  const float cx = 0.5f * W, cy = 0.5f * H;

  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      float u = x + 0.5f, v = y + 0.5f;
      float sx, sy;
      to_strip_coords(u, v, cx, cy, theta_deg, sx, sy);
      if (vertical_strip) {
        std::swap(sx, sy);
      }
      const float scx = vertical_strip ? cy : cx;
      const float scy = vertical_strip ? cx : cy;
      const float du = sx - (scx + shift_x_px);
      const float dv = sy - scy;

      float rgb[3];
      float halo = 0.0f;  // 1 at a perforation's edge, 0 at hole_halo_px from it and beyond
      if (std::fabs(dv) > 0.5f * strip_h) {
        for (int c = 0; c < 3; ++c) rgb[c] = has_bare_light ? light_rgb[c] : (has_holder ? holder_rgb[c] : base_rgb[c]);
      } else {
        // Inside the film strip: check sprocket holes first if 35mm.
        bool in_hole = false;
        if (sprockets) {
          const float hpitch = 4.75f * ppm;
          const float hw = 1.98f * ppm;
          const float y0 = 0.5f * frame_h + 1.0f * ppm, y1 = 0.5f * frame_h + (1.0f + 2.79f) * ppm;
          const float ady = std::fabs(dv);
          float hpos = std::fmod(du + 100.0f * hpitch, hpitch);
          if (ady > y0 && ady < y1 && hpos < hw) in_hole = true;
          if (!in_hole && hole_halo_px > 0.0f) {
            const float dx = hpos < hw ? 0.0f : std::min(hpos - hw, hpitch - hpos);
            const float dy = ady < y0 ? y0 - ady : (ady > y1 ? ady - y1 : 0.0f);
            const float d = std::sqrt(dx * dx + dy * dy);
            if (d < hole_halo_px) halo = 1.0f - d / hole_halo_px;
          }
        }
        if (in_hole) {
          for (int c = 0; c < 3; ++c) rgb[c] = hole_level;
        } else if (std::fabs(dv) <= 0.5f * frame_h) {
          // Check if inside any of the n_frames centered around du = 0.
          bool in_pic = false;
          float local_u = 0.0f;
          for (int k = 0; k < n_frames; ++k) {
            const float fc = (k - 0.5f * (n_frames - 1)) * pitch;
            if ( std::fabs(du - fc) <= 0.5f * frame_len) {
              in_pic = true;
              local_u = (du - fc) / frame_len;
              break;
            }
          }
          if (in_pic) {
            const float local_v = dv / frame_h;
            const float wave = 0.5f + 0.3f * std::sin(local_u * 9.0f + local_v * 5.0f) +
                               0.2f * std::cos(local_u * 13.0f - local_v * 7.0f);
            const float kb = local_u > band_u ? band_k : 1.0f;
            const float f = fade > 0.0f ? std::clamp((0.5f - std::fabs(local_u)) / fade, 0.0f, 1.0f) : 1.0f;
            for (int c = 0; c < 3; ++c) rgb[c] = base_rgb[c] * (1.0f - f + f * kb * (0.18f + 0.42f * wave));
          } else {
            for (int c = 0; c < 3; ++c) rgb[c] = base_rgb[c];
          }
        } else {
          for (int c = 0; c < 3; ++c) rgb[c] = base_rgb[c];
        }
      }

      if (halo > 0.0f) {
        for (int c = 0; c < 3; ++c)
          rgb[c] = std::exp2(std::log2(std::max(rgb[c], 1e-6f)) * (1.0f - halo) + std::log2(hole_level) * halo);
      }
      if (holder_from_px >= 0 && x >= holder_from_px) {
        for (int c = 0; c < 3; ++c) rgb[c] = holder_rgb[c];
      }
      for (int c = 0; c < 3; ++c) {
        const float noisy = rgb[c] * (1.0f + nd(rng));
        sc.data[((size_t)y * W + x) * 3 + c] =
            (uint16_t)std::clamp(std::lround(noisy * 65535.0f), 0L, 65535L);
      }
    }
  }
  return sc;
}

void test_tilted_gap_phase_sweep() {
  // 3.2: 0.5 degree sweep across 16 sub-pixel shift phases, truth gap = 48 px (6 mm at 8 px/mm),
  // plus -3.0 degree tilt. Every gap width must be >= 0.6 * 48 = 28.8 px (never 1..2 px).
  const int W = 1200, H = 800;
  const float ppm = 8.0f;
  const float truth_gap = 6.0f * ppm;  // 48 px
  for (int phase = 0; phase < 16; ++phase) {
    const float shift = phase * 0.25f;
    SceneRGB sc = make_strip_scene(W, H, ppm, 56.0f, 56.0f, 61.5f, 6.0f, 3, shift, 0.5f,
                                   /*has_holder=*/true, /*has_bare_light=*/false, /*sprockets=*/false,
                                   /*vertical_strip=*/false, /*noise_sigma=*/0.005f, 100 + phase);
    FrameDetectionParams P;
    P.format = FILM_6X6;
    FrameDetection out;
    bool ok = detect_film_frame(sc.image(), P, out);
    CHECK(ok && out.ok, "phase %d: detect_film_frame failed", phase);
    CHECK(out.n_gaps == 2, "phase %d: expected 2 gaps, got %d", phase, out.n_gaps);
    for (int g = 0; g < 2; ++g) {
      const int gw = out.gaps[g][1] - out.gaps[g][0];
      CHECK(gw >= (int)(0.6f * truth_gap),
            "phase %d gap %d collapsed to %d px [%d..%d] (truth %.0f px)",
            phase, g, gw, out.gaps[g][0], out.gaps[g][1], truth_gap);
    }
  }

  // Also verify -3.0 degree tilt on both gaps.
  SceneRGB sc_neg3 = make_strip_scene(W, H, ppm, 56.0f, 56.0f, 61.5f, 6.0f, 3, 0.0f, -3.0f,
                                      /*has_holder=*/true, /*has_bare_light=*/false, /*sprockets=*/false,
                                      /*vertical_strip=*/false, /*noise_sigma=*/0.005f, 999);
  FrameDetectionParams P;
  P.format = FILM_6X6;
  FrameDetection out;
  bool ok = detect_film_frame(sc_neg3.image(), P, out);
  CHECK(ok && out.ok, "-3 deg: detect_film_frame failed");
  CHECK(out.n_gaps == 2, "-3 deg: expected 2 gaps, got %d", out.n_gaps);
  for (int g = 0; g < 2; ++g) {
    const int gw = out.gaps[g][1] - out.gaps[g][0];
    CHECK(gw >= (int)(0.6f * truth_gap),
          "-3 deg gap %d collapsed to %d px [%d..%d]", g, gw, out.gaps[g][0], out.gaps[g][1]);
  }
}

void test_forced_6x6_relaid_end_no_interior_gap() {
  // 3.2 second bug: a 6x7 frame (69.5 mm along x, 56 mm across y) bounded by gaps at both ends,
  // forced to FILM_6X6 (nominal 56 mm along x). No gap may be reported inside the picture (the bug was a 1 px gap
  // at an end relaid to 56 mm). Since negicc 42113d9 / 1ef78c7 a frame bounded by two gaps keeps its measured length
  // when that length has a film format's aspect (69.5 x 56 is 6x7), so both real gaps stay and the frame is not cut
  // to 56 mm; before, one end was relaid inside the picture and marked open.
  const int W = 1200, H = 800;
  const float ppm = 8.0f;
  SceneRGB sc = make_strip_scene(W, H, ppm, 69.5f, 56.0f, 61.5f, 6.0f, 3, 0.0f, 0.0f,
                                 /*has_holder=*/true, /*has_bare_light=*/false, /*sprockets=*/false,
                                 /*vertical_strip=*/false, /*noise_sigma=*/0.005f, 202);
  FrameDetectionParams P;
  P.format = FILM_6X6;
  FrameDetection out;
  bool ok = detect_film_frame(sc.image(), P, out);
  CHECK(ok && out.ok, "forced 6x6: detect_film_frame failed");
  CHECK(out.n_gaps == 2, "forced 6x6: expected both gaps of the 6x7 frame kept, got %d", out.n_gaps);
  CHECK(std::abs(out.crop[2] - 69.5f * ppm) <= 0.05f * 69.5f * ppm,
        "forced 6x6: crop %d px along the strip, expected the measured 6x7 length %.0f px", out.crop[2], 69.5f * ppm);
  for (int g = 0; g < 2; ++g) {
    if (out.gaps[g][0] >= 0) {
      const int gw = out.gaps[g][1] - out.gaps[g][0];
      CHECK(gw >= 25, "forced 6x6: side %d reported bogus %d px gap [%d..%d] inside picture",
            g, gw, out.gaps[g][0], out.gaps[g][1]);
    }
  }
}

void test_no_light_carrier_low_noise() {
  // 3.6: At 0.15% noise with no bare light (mx ~ 0.26), the film base must not be mistaken for a
  // clipped-light plateau.
  const int W = 1200, H = 850;
  const float ppm = 10.0f;
  // Scene A: 6x6 in a tight holder (holder on top/bottom, base gaps on left/right).
  {
    SceneRGB sc = make_strip_scene(W, H, ppm, 56.0f, 56.0f, 61.5f, 6.0f, 3, 0.0f, 0.0f,
                                   /*has_holder=*/true, /*has_bare_light=*/false, /*sprockets=*/false,
                                   /*vertical_strip=*/false, /*noise_sigma=*/0.0015f, 301);
    FrameDetectionParams P;
    FrameDetection out;
    bool ok = detect_film_frame(sc.image(), P, out);
    CHECK(ok && out.ok, "no-light 6x6 holder: failed");
    CHECK(!out.light_clipped, "no-light 6x6 holder: light_clipped must be false");
    CHECK(out.format == FILM_6X6, "no-light 6x6 holder: expected 6x6, got %s", film_format_name(out.format));
    CHECK(std::fabs(out.primary.rect.w - 560.0f) < 35.0f && std::fabs(out.primary.rect.h - 560.0f) < 35.0f,
          "no-light 6x6 holder: wrong rect %.1fx%.1f", out.primary.rect.w, out.primary.rect.h);
  }
  // Scene B: 6x7 with film base reaching the top/bottom border (no holder, no bare light).
  {
    const int H_tight = 600;  // 60 mm height < 61.5 mm film width, so rebate reaches top/bottom border
    SceneRGB sc = make_strip_scene(W, H_tight, ppm, 69.5f, 56.0f, 61.5f, 6.0f, 3, 0.0f, 0.0f,
                                   /*has_holder=*/false, /*has_bare_light=*/false, /*sprockets=*/false,
                                   /*vertical_strip=*/false, /*noise_sigma=*/0.0015f, 302);
    FrameDetectionParams P;
    FrameDetection out;
    bool ok = detect_film_frame(sc.image(), P, out);
    CHECK(ok && out.ok, "no-light 6x7 base-to-border: failed");
    CHECK(!out.light_clipped, "no-light 6x7 base-to-border: light_clipped must be false");
    CHECK(out.format == FILM_6X7, "no-light 6x7 base-to-border: expected 6x7, got %s", film_format_name(out.format));
    CHECK(std::fabs(out.primary.rect.w - 695.0f) < 40.0f && std::fabs(out.primary.rect.h - 560.0f) < 35.0f,
          "no-light 6x7 base-to-border: wrong rect %.1fx%.1f", out.primary.rect.w, out.primary.rect.h);
  }
}

// negicc #317: one 6x7 frame on a vertical strip in a holder, its ends soft (the picture fades into the base) and a
// band across its middle. The first reading, along the strip, finds no frame ends (0.85); the second, across it, lays a
// landscape frame whose transverse edges are weak (the band; 0.80). Before: counting those weak edges as the frame's
// ends gave the second reading more evidence, and it won with a frame across the strip (616 x 652 px); a weak edge may
// be a band inside the picture, so it no longer bounds the frame, and the reading along the strip stands.
void test_second_axis_weak_transverse_edges() {
  SceneRGB sc = make_strip_scene(700, 760, 10.0f, 69.5f, 56.0f, 61.5f, 6.0f, 1, 0.0f, 0.0f,
                                 /*has_holder=*/true, /*has_bare_light=*/false, /*sprockets=*/false,
                                 /*vertical_strip=*/true, /*noise_sigma=*/0.003f, 11, /*band_u=*/0.0f,
                                 /*band_k=*/2.5f, /*fade=*/0.3f);
  FrameDetectionParams P;
  P.format = FILM_6X7;
  FrameDetection out;
  const bool ok = detect_film_frame(sc.image(), P, out);
  CHECK(ok && out.ok, "#317 weak transverse edges: failed");
  CHECK(out.axis == 'v', "#317 weak transverse edges: expected the strip's axis v, got %c (%s, %.1fx%.1f at %.2f)",
        out.axis, out.reason.c_str(), out.primary.rect.w, out.primary.rect.h, out.conf);
  CHECK(out.primary.rect.h > out.primary.rect.w && out.primary.rect.h >= 0.9f * 695.0f,
        "#317 weak transverse edges: expected a frame along the strip (about 695 px), got %.1fx%.1f",
        out.primary.rect.w, out.primary.rect.h);
  CHECK(out.reason.find("weak_transverse_edges") == std::string::npos,
        "#317 weak transverse edges: the frame kept is the weak-edged reading (%s)", out.reason.c_str());
}

// negicc #404: a 35mm strip whose perforations pass unclipped light three stops brighter than the rebate, softened
// around each hole as a lens spreads it, against the holder's edge (the film's outer rebate under the holder). The
// holes are light, not the film base: the film base is the rebate, the hole rows are cut from the band, and the frame
// (36 x 24 mm at 14 px/mm) is boxed with its perforations found. Before #404 the hole light was taken for the base, so
// the rebate read as picture and the box ran from strip edge to strip edge with no perforations.
void test_unclipped_holes_brighter_than_rebate() {
  const float ppm = 14.0f;
  SceneRGB sc = make_strip_scene(900, 600, ppm, 36.0f, 24.0f, 35.0f, 2.0f, 1, 0.0f, 0.0f,
                                 /*has_holder=*/true, /*has_bare_light=*/false, /*sprockets=*/true,
                                 /*vertical_strip=*/false, /*noise_sigma=*/0.01f, 7, /*band_u=*/9.0f, /*band_k=*/1.0f,
                                 /*fade=*/0.0f, /*hole_level=*/0.80f, /*base_scale=*/0.6f, /*hole_halo_px=*/4.0f);
  FrameDetectionParams P;
  P.format = FILM_35MM;
  FrameDetection out;
  const bool ok = detect_film_frame(sc.image(), P, out);
  CHECK(ok && out.ok, "#404 unclipped holes: failed");
  CHECK(out.sprockets.size() >= 16, "#404 unclipped holes: %zu perforations found (%s, %.1fx%.1f)",
        out.sprockets.size(), out.reason.c_str(), out.primary.rect.w, out.primary.rect.h);
  CHECK(std::fabs(out.primary.rect.w - 36.0f * ppm) <= 0.03f * 36.0f * ppm &&
            std::fabs(out.primary.rect.h - 24.0f * ppm) <= 0.03f * 24.0f * ppm,
        "#404 unclipped holes: expected the frame, about %.0fx%.0f, got %.1fx%.1f (%s)", 36.0f * ppm, 24.0f * ppm,
        out.primary.rect.w, out.primary.rect.h, out.reason.c_str());
}

// negicc #437: one 35mm frame whose right end fades into the film base, so its measured length is short of the
// format's and the nominal length is laid from its bounded left end; a holder covers the image from x = 640, inside
// that length. The frame stops at the holder instead of running over it, and stays partial (its confidence does not
// rise). Before #437 the box ran 97 columns into the holder.
void test_holder_stops_laid_length() {
  const int holder_x = 640;
  SceneRGB sc = make_strip_scene(900, 600, 14.0f, 36.0f, 24.0f, 35.0f, 2.0f, 1, -60.0f, 0.0f,
                                 /*has_holder=*/true, /*has_bare_light=*/false, /*sprockets=*/false,
                                 /*vertical_strip=*/false, /*noise_sigma=*/0.003f, 7, /*band_u=*/9.0f, /*band_k=*/1.0f,
                                 /*fade=*/0.4f, /*hole_level=*/0.985f, /*base_scale=*/1.0f, /*hole_halo_px=*/0.0f,
                                 /*holder_from_px=*/holder_x);
  FrameDetectionParams P;
  P.format = FILM_35MM;
  FrameDetection out;
  const bool ok = detect_film_frame(sc.image(), P, out);
  CHECK(ok && out.ok, "#437 holder in the laid length: failed");
  CHECK(out.crop[0] + out.crop[2] <= holder_x,
        "#437 holder in the laid length: the crop [%d %d %d %d] runs past the holder at x = %d (%s)", out.crop[0],
        out.crop[1], out.crop[2], out.crop[3], holder_x, out.reason.c_str());
  CHECK(out.reason.find("primary_partial") != std::string::npos,
        "#437 holder in the laid length: a frame stopped at the holder is not marked partial (%s, %.3f)",
        out.reason.c_str(), out.conf);
}

void test_picture_fills_image_low_confidence() {
  // 3.7: Picture filling the entire 1200x800 image with no base, light, or carrier must produce
  // conf < 0.50 with "no_film_base" in out.reason.
  const int W = 1200, H = 800;
  std::mt19937 rng(42);
  std::normal_distribution<float> nd(0.0f, 0.01f);
  std::vector<uint16_t> rgb((size_t)W * H * 3);
  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      const float fx = (float)x / W, fy = (float)y / H;
      const float lum = 0.06f + 0.16f * (0.5f + 0.3f * std::sin(fx * 5.0f + fy * 3.0f) +
                                         0.2f * std::cos(fx * 11.0f - fy * 7.0f));
      const float n = 1.0f + nd(rng);
      rgb[((size_t)y * W + x) * 3 + 0] = (uint16_t)std::clamp(lum * 2.0f * n * 65535.0f, 0.0f, 65535.0f);
      rgb[((size_t)y * W + x) * 3 + 1] = (uint16_t)std::clamp(lum * 1.2f * n * 65535.0f, 0.0f, 65535.0f);
      rgb[((size_t)y * W + x) * 3 + 2] = (uint16_t)std::clamp(lum * 0.7f * n * 65535.0f, 0.0f, 65535.0f);
    }
  }
  FilmImage im = film_image_from_interleaved(rgb.data(), W, H, 3, 0, 65535.0f);
  FrameDetectionParams P;
  FrameDetection out;
  bool ok = detect_film_frame(im, P, out);
  if (ok) {
    CHECK(out.conf < 0.50f, "picture-only: expected conf < 0.50, got %.2f (reason=%s)",
          out.conf, out.reason.c_str());
    CHECK(out.reason.find("no_film_base") != std::string::npos,
          "picture-only: expected no_film_base in reason, got '%s'", out.reason.c_str());
  }
}

void test_three_frame_6x6_strip_and_transposed() {
  // 5.3 & 3.15: Three-frame 6x6 strip with ~60 px gaps, both horizontal and vertical (even when all 4
  // borders are holder so axis_ev == 0).
  const int W = 1200, H = 900;
  const float ppm = 10.0f;  // 56 mm = 560 px frame, 6 mm = 60 px gaps
  for (int vert = 0; vert < 2; ++vert) {
    const int sw = vert ? H : W;
    const int sh = vert ? W : H;
    SceneRGB sc = make_strip_scene(sw, sh, ppm, 56.0f, 56.0f, 61.5f, 6.0f, 3, 0.0f, 0.0f,
                                   /*has_holder=*/true, /*has_bare_light=*/false, /*sprockets=*/false,
                                   /*vertical_strip=*/vert != 0, /*noise_sigma=*/0.005f, 500 + vert);
    FrameDetectionParams P;
    FrameDetection out;
    bool ok = detect_film_frame(sc.image(), P, out);
    CHECK(ok && out.ok, "3-frame 6x6 (vert=%d): failed", vert);
    CHECK(out.format == FILM_6X6, "3-frame 6x6 (vert=%d): expected 6x6, got %s",
          vert, film_format_name(out.format));
    CHECK(out.axis == (vert ? 'v' : 'h'), "3-frame 6x6 (vert=%d): expected axis %c, got %c",
          vert, vert ? 'v' : 'h', out.axis);
    CHECK(out.secondaries.size() == 2, "3-frame 6x6 (vert=%d): expected 2 secondaries, got %zu",
          vert, out.secondaries.size());
    CHECK(out.secondaries[0].index == -1 && out.secondaries[1].index == 1,
          "3-frame 6x6 (vert=%d): expected secondary indices -1 and +1", vert);
    CHECK(out.n_gaps == 2, "3-frame 6x6 (vert=%d): expected 2 gaps, got %d", vert, out.n_gaps);
    for (int g = 0; g < 2; ++g) {
      const int gw = out.gaps[g][1] - out.gaps[g][0];
      CHECK(gw >= 45 && gw <= 75, "3-frame 6x6 (vert=%d): gap %d width %d not near 60 px", vert, g, gw);
    }
  }
}

void test_low_ppm_35mm_sprockets_vs_6x9() {
  // 3.15: 35mm vs 6x9 tie at low canvas px/mm (~2.5 px/mm) with sprockets must pick 35mm.
  const int W = 320, H = 220;
  const float ppm = 2.5f;  // 36x24 mm = 90x60 px, holes 5.0x7.0 px
  SceneRGB sc = make_strip_scene(W, H, ppm, 36.0f, 24.0f, 35.0f, 2.0f, 3, 0.0f, 0.0f,
                                 /*has_holder=*/true, /*has_bare_light=*/false, /*sprockets=*/true,
                                 /*vertical_strip=*/false, /*noise_sigma=*/0.005f, 601);
  FrameDetectionParams P;
  FrameDetection out;
  bool ok = detect_film_frame(sc.image(), P, out);
  CHECK(ok && out.ok, "low-ppm 35mm: failed");
  CHECK(!out.sprockets.empty(), "low-ppm 35mm: expected sprockets to be detected");
  CHECK(out.format == FILM_35MM, "low-ppm 35mm: expected 35mm, got %s", film_format_name(out.format));
}

void test_bare_light_strips() {
  // The common setup: a strip on bare, clipped backlight (35mm with sprocket holes, 6x6) is found with its two gaps
  // at their real width, and light_clipped is set.
  const float ppm = 10.0f;
  {
    SceneRGB sc = make_strip_scene(1500, 800, ppm, 36.0f, 24.0f, 35.0f, 2.0f, 3, 0.0f, 0.0f,
                                   /*has_holder=*/false, /*has_bare_light=*/true, /*sprockets=*/true,
                                   /*vertical_strip=*/false, /*noise_sigma=*/0.003f, 501);
    FrameDetectionParams P;
    FrameDetection out;
    CHECK(detect_film_frame(sc.image(), P, out) && out.ok, "bare-light 35mm: failed");
    CHECK(out.light_clipped, "bare-light 35mm: light_clipped must be true");
    CHECK(out.format == FILM_35MM, "bare-light 35mm: got %s", film_format_name(out.format));
    CHECK(out.conf >= 0.5f, "bare-light 35mm: conf %.2f", out.conf);
    CHECK(!out.sprockets.empty(), "bare-light 35mm: no sprockets found");
    CHECK(out.n_gaps == 2, "bare-light 35mm: %d gaps", out.n_gaps);
    for (int g = 0; g < 2; ++g)
      CHECK(out.gaps[g][1] - out.gaps[g][0] >= (int)(0.6f * 2.0f * ppm), "bare-light 35mm: gap %d is %d px", g,
            out.gaps[g][1] - out.gaps[g][0]);
  }
  {
    SceneRGB sc = make_strip_scene(1800, 750, ppm, 56.0f, 56.0f, 61.5f, 6.0f, 3, 0.0f, 0.0f,
                                   /*has_holder=*/false, /*has_bare_light=*/true, /*sprockets=*/false,
                                   /*vertical_strip=*/false, /*noise_sigma=*/0.003f, 502);
    FrameDetectionParams P;
    FrameDetection out;
    CHECK(detect_film_frame(sc.image(), P, out) && out.ok, "bare-light 6x6: failed");
    CHECK(out.light_clipped, "bare-light 6x6: light_clipped must be true");
    CHECK(out.format == FILM_6X6, "bare-light 6x6: got %s", film_format_name(out.format));
    CHECK(std::fabs(out.primary.rect.w - 560.0f) < 35.0f, "bare-light 6x6: width %.1f", out.primary.rect.w);
  }
}

void test_cfa_mosaic_matches_rgb() {
  // The same bare-light scene as an RGGB mosaic (step 2) finds the same frame as the RGB image, to the CFA period.
  const int W = 1500, H = 800;
  SceneRGB sc = make_strip_scene(W, H, 10.0f, 36.0f, 24.0f, 35.0f, 2.0f, 3, 0.0f, 0.0f,
                                 /*has_holder=*/false, /*has_bare_light=*/true, /*sprockets=*/true,
                                 /*vertical_strip=*/false, /*noise_sigma=*/0.003f, 503);
  std::vector<uint16_t> mosaic((size_t)W * H);
  auto color = [](int row, int col) { return (row & 1) == 0 ? ((col & 1) == 0 ? 0 : 1) : ((col & 1) == 0 ? 1 : 2); };
  for (int y = 0; y < H; ++y)
    for (int x = 0; x < W; ++x) {
      const int c = color(y, x);
      mosaic[(size_t)y * W + x] = sc.data[((size_t)y * W + x) * 3 + c];
    }
  const float black[4] = {0, 0, 0, 0};
  FilmImage cfa;
  CHECK(film_image_from_cfa(mosaic.data(), W, H, W, 2, color, black, 65535.0f, cfa), "cfa image failed");
  FrameDetectionParams P;
  FrameDetection a, b;
  CHECK(detect_film_frame(sc.image(), P, a) && a.ok, "rgb scene failed");
  P.crop_align = 2;
  CHECK(detect_film_frame(cfa, P, b) && b.ok, "mosaic scene failed");
  CHECK(a.format == b.format && b.format == FILM_35MM, "formats %s / %s", film_format_name(a.format),
        film_format_name(b.format));
  for (int i = 0; i < 4; ++i)
    CHECK(std::abs(a.crop[i] - b.crop[i]) <= 6, "crop[%d] %d (rgb) vs %d (mosaic)", i, a.crop[i], b.crop[i]);
  CHECK(b.crop[0] % 2 == 0 && b.crop[1] % 2 == 0 && (b.crop[0] + b.crop[2]) % 2 == 0, "mosaic crop not period aligned");
}

void test_work_size_is_clamped() {
  // 3.15: work_size 24 and 64 gave a bogus film base; they now behave as 256.
  SceneRGB sc = make_strip_scene(1200, 850, 10.0f, 56.0f, 56.0f, 61.5f, 6.0f, 3, 0.0f, 0.0f,
                                 /*has_holder=*/false, /*has_bare_light=*/true, /*sprockets=*/false,
                                 /*vertical_strip=*/false, /*noise_sigma=*/0.003f, 504);
  FrameDetectionParams P;
  P.work_size = 256;
  FrameDetection ref;
  CHECK(detect_film_frame(sc.image(), P, ref) && ref.ok, "work_size 256 failed");
  for (int ws : {24, 64, -5}) {
    P.work_size = ws;
    FrameDetection out;
    CHECK(detect_film_frame(sc.image(), P, out) && out.ok, "work_size %d failed", ws);
    for (int i = 0; i < 4; ++i) CHECK(out.crop[i] == ref.crop[i], "work_size %d: crop[%d] differs", ws, i);
    CHECK(out.base_rgb[0] == ref.base_rgb[0] && out.format == ref.format, "work_size %d differs from 256", ws);
  }
}

void test_degenerate_inputs_and_crop_too_small() {
  // 3.15 & 5.3: Degenerate inputs and crop-size early return must set out.ok == false.
  FrameDetectionParams P;
  FrameDetection out;
  out.ok = true;
  FilmImage empty;
  CHECK(!detect_film_frame(empty, P, out) && !out.ok, "empty image must return false with out.ok == false");

  std::vector<uint16_t> small_buf(20 * 20 * 3, 10000);
  FilmImage small_im = film_image_from_interleaved(small_buf.data(), 20, 20, 3, 0, 65535.0f);
  P.crop_inset = 0.45f;  // forces inscribed crop < 16 px after Step 5 succeeds
  out.ok = true;
  bool ok = detect_film_frame(small_im, P, out);
  CHECK(!ok && !out.ok, "crop < 16 early return must return false and leave out.ok == false");
}

void test_omp_determinism() {
  // 5.3: OpenMP 1 vs 8 threads must produce identical FrameDetection outputs.
  SceneRGB sc = make_strip_scene(1000, 700, 8.0f, 56.0f, 56.0f, 61.5f, 6.0f, 3, 1.5f, 1.25f,
                                 /*has_holder=*/true, /*has_bare_light=*/false, /*sprockets=*/false,
                                 /*vertical_strip=*/false, /*noise_sigma=*/0.008f, 777);
  FrameDetectionParams P;
  FrameDetection out1, out8;
  omp_set_num_threads(1);
  bool ok1 = detect_film_frame(sc.image(), P, out1);
  omp_set_num_threads(8);
  bool ok8 = detect_film_frame(sc.image(), P, out8);
  CHECK(ok1 && ok8, "OMP determinism: detection failed");
  CHECK(out1.format == out8.format && out1.axis == out8.axis && out1.n_gaps == out8.n_gaps,
        "OMP 1 vs 8 format/axis/gaps mismatch");
  for (int i = 0; i < 4; ++i) {
    CHECK(out1.crop[i] == out8.crop[i], "OMP 1 vs 8 crop[%d] mismatch: %d vs %d", i, out1.crop[i], out8.crop[i]);
  }
  for (int g = 0; g < 2; ++g) {
    CHECK(out1.gaps[g][0] == out8.gaps[g][0] && out1.gaps[g][1] == out8.gaps[g][1],
          "OMP 1 vs 8 gap %d mismatch", g);
  }
  CHECK(out1.conf == out8.conf && out1.rotation_deg == out8.rotation_deg,
        "OMP 1 vs 8 conf/rotation mismatch");
}

void test_segment_scan_always_advances() {
  // A 32 x 24 image found by fuzzing (noise with one dark row). At about 1 px/mm a gap is one column, and a column
  // at 50% picture smoothed but under 30% raw both starts and ends a run: the segment scan began the same run at the
  // same column again and never ended. The alarm ends this test if it does.
  static const char* kHex =
      "3ae8421ca6d719c37d05961c2c8312953d84883775a1251f5c4f8a885a63837bc4c38d39544d2c624b626ba1b5e09f4a45f3bc5263c9"
      "8f4f1cc01c3b2f3fb48e8c96adad85ad57376cb47bb8b0315d65b6147fada9cb69168f114a076ded320b1b7b0f5a90e960f5b726aaef"
      "5306c5fb7b739d6657572e20295c2b347dbe1dcf0bb3aa811b3a5fd1673880f56a40bee39a5f7803805f6abfc43e34138e63743a1004"
      "41a7bce6a10c0a5141bf09baa96d1d5e1308c7965ee545ff116253e74f4d6e0e092324b630ce5dd942db7f9a3f8fb979c3ad136b30a4"
      "75c79e5514512be861048a6ab83eb124a2d7121cc68f7fdb18a1399a810d53225f0aa4f5a8c1729ba296571cc6247e01c4d01067b436"
      "751093312d6d72fa404f1c6a086fb8ee8ad92fdb3a2a62bfa7a21ec9c4d5c02b379984f74e24900218c9639a7ac0822b8f1fb5e936ee"
      "25bb541a76e9c36a9295980ac5cb3c1b3a7d5a57418386fbc1b125cb6cf98c266822ba4797bcb41c1da42e0c14a5a9c9c3dc0a8ba1f6"
      "95f7b9313c9f936a362f16a9995c100e90733f2d6703b5f0375a63484d282cff64522b49a3de7fe53f1cc5df4b3f8aea97053b9d0a1c"
      "b626c29c290f25d05c517c86c8f9c3fec8c037c67cc85cf13502149428c44dd21901254010888179680b37616e9d5ab6888dbdf94cd0"
      "85d13291bf62807426d13a0426e52acc43bba89161143df259a93c09971c134b404d46f22b4397fb2b04428012d79b634ee187ec323d"
      "0c1246c89ff9ab604bf1ad3b11a56dc93a175d91331ab65642d4c0701d1e5bc35e6c925f4b3368001592448f95691c7f6226360c2822"
      "1f81a6c58dec51ec544e96167dc5bab8bb6265fc888c7231446a606394aa73c2835466f1c1f09f77215ba6d1bb06a7504ad34fab3750"
      "12b16403adec9df88925ad47888b336ea4ad4f98b5a7479419c3965e1cd6b1c65844a02e121472078c04211b7ea323bf432f4f2880d3"
      "21392be9a06693a160863ee48f02633044a7b2a62f3ca4e6807a85fb8d0b99f5b3dfbb9d39b627d2b6e22f9f332aa516c481acc36cbc"
      "512cc8e3979382ae09fc2def0a72b8f835ff293779982f7b728ec151b08b37b0bac055d16df74748cb1d43c997cf80e28e5e1c2070a7"
      "ca8c75cd2e3f1214484199700ca8114f8822b40d5d8181bf3a0f3d0c64943299607524cbbc46865d1a352d87a9c1508c3a9d0c5d8bb0"
      "7734abf328f69abea959a8c699965e36111285a60cd4189457b81f666017ae0829d3a3b3caa60f185a75920196b83e7ba5d350542f05"
      "6cf37f6fab6e897f180b78164b079184109d8833a26a0fa70ad0b602b6b32a4dbbfa573a6d3063c7493eb4847f10bdef814fbc726c70"
      "6490776508f79dbe2314c02e107692219ded71991a83a64f468c400e8f0bc59f1a975d058b533de6bc797d8b1694260a23ca60e0b998"
      "1dbe255c312a77be5bd65983241ea8ce6574b0e60db161354fc4ac218eff6d8e274e8d21b6ce9f7fc4b37b4d451632faa3efa65f83c8"
      "a08f66baae208f7e37117a9187f62f6dbe94a525242f32c2083abf4a29deaaaa6bbc12f7311b3a259d194f9e2388c0a56c4d14d1c5d9"
      "8bb65df424468f3c1ac1bf419a9793189e42b0856366a64f1d54909a9a8531191d8ebae0b5ef1d487aeb2b1f2fcbbd4b89439bf33eea"
      "9f568a8b4b7168bb38757bed2c535f71aede884c7d701daba84c80d0c10bbe30bdcd70319e241ba9108da1628b4ec0c64343687da178"
      "7ec0ad8954e8ace2b008b82d5589b935442f7bcfc73485b07b844e516c2067a18c27714046012d14c8a680c729a049d186cc366ab6ae"
      "71628ccb89672767bddfad012453770e6eec444751193a6f831f5b871b6d342e256982c2740e547a72ad82a0321912adc3bb2c0b3710"
      "915ac85a1ff35668aef7186538b47fada9c51bdb59217b7672a87069c9c2c80530e339be55f21b882466762ac89341312e92803941eb"
      "0a771a1db33f1d0c851659979e1a6b4034e8310e35c2357538cd42487ca16ee4153b59fcbd73bf53463f263140fe21b93a50bc6fb31e"
      "6025733190a690ca8f4a97937b3d21c78dfa8a7727852de48424532ba62d3df389ec7fe81d683e314cd842c9199535cf70bc33f783fd"
      "58df60f2303ca16d16f0c0447aebc03c73144c7b500cbd516d8b54d726472573590f00197f001fff608121ca39696820b31521a76600"
      "000110000201080000006c00000111000401010000001000000215000301010000000300000016000401010000001800000017000401"
      "01000000000000121a00050101000000740000011b000501010000007c0000011c000301010000000100000028000301010000000100"
      "0000310002010c00000084000001d800bd29c891f06ed218fd8c00c27098e3ca0e982148b9a4a6769919a14ebac00f8731503d92bc8d"
      "cc26356189a5c51e0772801f823dac9d704da1a8f8952f832125596061b33a83e0150069f863c766bb58c5a6736f0bafa8c22ab6019e"
      "280c5108d129486ca242d421c4bca25bb92e8a6b03c766957ebc8b1ebd982949074e31614a6293a2f1416861675ce98112749a1150ae"
      "8685a525a6683ab7a6b45856b63667c15e97ac89cc577cb0892d1ca9d0a4e56dd84ea78d98537a58cb3cdba082252468675e59c8421d"
      "1f7671335dc1cb20e8ba1285c32dab58103de365bda83865dcc80db9b83265211b8da64e923bc8bc4378d63c4f75eb7355a34858896a"
      "952559ad3bbb5b08e29b97c5f6afdea35231b5c95750d5af4f9f497eccc479c2165e3064f7b8875f22b11e348039225352441560d733"
      "29278652db2a4c4acf553fbf36594a7b92bca05e9a3de37648a8d23fcf97f865a76e2e852f63012c423506111cb43387d9bffc453a74"
      "1077582314741f7e045cf74cd935bf162e7c8c2ee417b0c758b5ce4eca63772f8fc80242ccab1799190bc40fcc5d2c0d55bb7bc58d7f"
      "67435b3187228a76b52657328f947eb18e836ec251a7b15c6d4d762e89a4ee6a30b2b768eeb21494f4776397ed97d71001a5611dca71"
      "99667d9c2032ed9014a1114b96795b582f9b48b4246b960a6bbb0a7ae62b4496ea607c29cb4a1a7e4149be2310124a533296104ba958"
      "a9a4e184abc74caa3fbfe16b099e0ccb7e0a1663f49999343b158c6aa114a32693116b967611d4bb447497567f248f54b13958b08d6b"
      "bd0b9bbeabc8fcc9843c93695293801da15bfa46f5af7d0c99bc5e0baabcfe60fe2b1f44dfbfcc2c7ca6f2b5c5417179406d26be172c"
      "c251a889ad23f93ad79d11856f763bb1cd374dbaf047debaf595d594817ec79f3444b6977f1ed68705c59bc4b1374db7557c865de752"
      "3a5f976057c13c9c5827d1a0817cc3c9a03f0398a56d2833131f16b7350b37399764e4408d73cd2ac29fe6794685cec6fe287a624826"
      "fa421a69999c542b01a6ae967664dab2ae5a45c76bc48f5958c2239ec16f437f3fa4acc3a3b86cc25b5698094122aa521e1a2172431f"
      "6043ab4321b909637e1eda9b17bebe93c60875ac0a3171a865a8d38dda168e4f1c2024a07a15305e0299f5a9305a7318cbb3fd414367"
      "c408a54255bfc8967193b5767722da337dc1b61dbc89ac5029966d24431c2172ad3adea1bfca9522dc380f298e54ec355e7e9151f86d"
      "17af6fb0002a1d3b37775364c20e599759a2e35c4d1f80903c14eb141a776d5deec84338dc2b6746d3b2918f00087621ddc12a76b759"
      "bc166e339b0bdbad60bd9c70ada22d22503efb80b78cae7dff19acbd8938348dbcb0632175612880f7c9e291c45b628f566c851de432"
      "b981788bb45de43aff12dc997b2eb69381bf76a85f7b8612819166c7944309ab967113a0c696df427e65251ac81f6c3fab938c540db0"
      "0c8932bb9da26a5d751c5767836c0b1da8257fc71ca9524e020d6c3cc5736cc4210c08942fc31bc4437cd8a1708c650b9f3d62bf201b"
      "93279f80c4b6384ffb7d5dc66cabf40a008b651d57c29894d9b87167731327304218339b5ab353600eab5932fe5d90599a670e0d8e29"
      "681c3386186506cab084722f521c6c8de0a8d021da6c50c211b8391e46682db2cf7e290bc14ceb3eaf4975c691a7facafca229c4c359"
      "6cbe617224a6132f55b3b655b0bf094378556e6bd3b4ce96403adb6926ad17b5f799db4712bb5453e6960da4328e6612623146a0f887"
      "53acec91d08d33b3d7bd993f4aaa27c41c1ffd5ea471407553b1cc099c1491a0f83d3261222427c35468ca15f2b8687aca39ae19200d"
      "8ab1c91f2a32cb74cf14f7949e858d864a4d753f579e27c7327ca7babe26a09c2b35d73e050d57bf60257d34d14bc35bb1a60a17de16"
      "a03260b342a916b7f16b74087a7ea23e72217542c195067aba989f81af7af873469e698dd48ad14aae31bc9f7d83cd9c3245620b0ca0"
      "a429449a8d12b01ac01e6d2398a6920cf94367725d70c18c5f702b22a3179f9f0d3f0b2532402620519dda317679b058207812bd4d67"
      "6722b08e28431b3b4ca84635fe412b5cca9f439e6354b0091a08611edfca225d5b69da907867bc27df924a2a6e4a440c1a840aa53b49"
      "e012234b59283531528941813e7e705a0d7c20621552c618bcb12e50f2ac23b4ef56a087f36da1a45ac819089bb1c83575307a91b836"
      "ab687821e50aa165652639b9580d141e2abe7e39df80400e618f956c0ba775908289586557775e9e434f5f8aac2137b0677ff425eb33"
      "4548c016ba66c56dc97342566c2ea498105d5d09c09a490f987fc47104baefb9684c807861203b6fbf42a158b05184b91f776eac675d"
      "5e4a1dc23e462611f733be97025cd9a0da8d6db73126dfb4462cb85c69be7f48b5788e4d9f1db86b3d133411d05e9047eea83064df4a"
      "9b39f5b5aba13576c5218e71a913a91f50513514b314b871f6a32e35d8abca238b5afe4ee99e98731475ca17792aa23ad88f38af3dbb"
      "ceac9ea798aa0c851012e91dfe133d90908ed925573c4623f9ac2f9e998e587d7b68be5e4221606a8877da84c6175cbaf38e3e889b38"
      "c7684a81842e49881d7af69f3a70dc8db7c09086730809144d54bd5d137ed85962594c14d0a94569e0be67b839c3e886e5124f56586a"
      "d636680e84970c9fde2bf0098a94818b9622992a4134e186bbaf21a8682b5647ac6fa08100351c4c497da184fe999e71340cb834d372"
      "d342e6c7ed38c5b0f32f3c9d01901fcab38a6ebc54b3e24e9672981b1a3096b4d22f1747d02dc8a6e125f17cca27c1ac8d24dc7ebec2"
      "9c8b5376bf98f559571ce7949db24d38906234aabe3c35467f493d24c6b84685118a879d25b0c26dc9c4c008d036bd2a2e7b439ae4ab"
      "e7c757bc4e6354690e6e3a0841633792ab13b23ff0230f1a4a48fa5eec1e65864788c1cab9927e0b5c21e9bbbd2518302e6284a42a63"
      "f70c074e43c3eb345b8dde426111244c3e6632b02b2b03b34222dd462b5b0dc31751cb49e20e7735fb846794545b67bea50e19848252"
      "716b4c473c224d259d1aed76cec7ee21deb24189fc3f4a24992c90c53a7949c9da3ac421b3726a189a63916c25c1329148090c0fbf09"
      "1d726178e175a4b37e30ea6f68b0b390424f0514a1180ec33a22c50fb0a18674985fa08724362951ae3eba26068d1c52ac54f978d686"
      "d29f5c8e1b40f6177f7db92e9455afb25d12164f2b310c686b6e3c3931bffd76d8200aa1178abc53f19d1a9b4d4a43b9fe86c2126f2b"
      "940b2584171e2e621468961345c9adbf4dc9b34cec3fb92220cab19fb721eb084ca8683ccb4f2e9fa0a4cc6fb8afce62665a4a80ea6e"
      "e43bc898e48b9a26ef76c96cb8734074f58e6b5ec66d99b62012d699a412550b69b2ab1ee51504a63448a15fd67ae069e895435bcfa1"
      "63476e1f859ee4c024accb176a62ab858679f7a8eec8bf82abb3704d6a6e23b61432bd7784814d42da999f9ae77d873019381e738734"
      "6e9239979c190b82d88ee38851a2fe8de3262d3d978c74a26a33215e8f1fac9346a747103da94f40714e2e57a2b7414e34a4efcabf8e"
      "288b138cda752b0b1553994c652a0991b62bc02c5d19a64a905b70bdb1192199e835d4aa1d537982e185afa06cb0ae74996f3f4e5259"
      "55b7ca3eef7e8a4baba7424c1e2f945a90715d2a8c151a439c1513a11b4a738c02b1c972dab4466bdb14156a8052774db7633db0ef9f"
      "879c5b2ba197be9be73204c0565351af59670963e48ac89c7e3b298fa5200b33af50d40935aa5169962cad812d3e4629444d7b35dd35"
      "13bbc615506cea71a76d9cc4790c33a25d14641891586771d672534248c783ae507880c1764066b5d95a8c09b1bc7d35851e48308895"
      "6e934db0d2351d300bbff436871a9ea2e82b2a82933f3e8b8255eca82337500d4a4c3e115a3342354636cd2ee744478b811506a65521"
      "7b9f6092ef69c35d6013a0bff184dc356228f5bd637ea5a87aa1e80fcdb201898267e36c936b38b08b3e5f15f12a51913355f256b2bd"
      "846c9c156a4d265e63c769204294f99fca21";
  const int W = 32, H = 24;
  CHECK(std::strlen(kHex) == (size_t)W * H * 3 * 4, "the image's text has %zu characters", std::strlen(kHex));
  std::vector<uint16_t> buf((size_t)W * H * 3);
  for (size_t i = 0; i < buf.size(); ++i) {
    unsigned v = 0;
    CHECK(std::sscanf(kHex + 4 * i, "%4x", &v) == 1, "bad image text at sample %zu", i);
    buf[i] = (uint16_t)v;
  }
  const FilmImage im = film_image_from_interleaved(buf.data(), W, H, 3, 0, 65535.0f);
  for (FilmFormat fmt : {FILM_FORMAT_AUTO, FILM_35MM}) {
    FrameDetectionParams P;
    P.format = fmt;
    FrameDetection out;
    alarm(60);
    const bool ok = detect_film_frame(im, P, out);
    alarm(0);
    // What it finds in noise is not the point; a crop it returns lies inside the image.
    const bool inside = out.crop[0] >= 0 && out.crop[1] >= 0 && out.crop[0] + out.crop[2] <= W &&
                        out.crop[1] + out.crop[3] <= H;
    CHECK(!ok || inside, "crop %d %d %d %d leaves the %d x %d image", out.crop[0], out.crop[1], out.crop[2],
          out.crop[3], W, H);
  }
}

// negicc #307 item 1: a white level that is NaN or infinite, a black level that is not finite, and a channel origin
// outside [0, step) are refused. Before: a NaN white or a -inf black returned true with a frame read from NaN samples.
void test_levels_and_origin_refused() {
  SceneRGB sc = make_strip_scene(1200, 800, 8.0f, 56.0f, 56.0f, 61.5f, 6.0f, 3, 0.0f, 0.2f, true, false, false, false,
                                 0.005f, 7);
  FrameDetectionParams P;
  P.format = FILM_6X6;
  FrameDetection out;
  CHECK(detect_film_frame(sc.image(), P, out) && out.ok, "the scene itself must be detected");
  for (float white : {NAN, INFINITY, -1.0f}) {
    FilmImage im = sc.image();
    im.white = white;
    CHECK(!detect_film_frame(im, P, out) && !out.ok, "white %g must be refused", white);
  }
  for (float black : {NAN, -INFINITY, INFINITY}) {
    FilmImage im = sc.image();
    for (FilmChannel& c : im.ch) c.black = black;
    CHECK(!detect_film_frame(im, P, out) && !out.ok, "black %g must be refused", black);
  }
  for (int origin : {-1, 1}) {  // step 1: the origin must be 0
    FilmImage im = sc.image();
    im.ch[1].x0 = origin;
    CHECK(!detect_film_frame(im, P, out), "x0 %d with step 1 must be refused", origin);
    im = sc.image();
    im.ch[2].y0 = origin;
    CHECK(!detect_film_frame(im, P, out), "y0 %d with step 1 must be refused", origin);
  }
}

// negicc #307 item 2a: the reported tilt stays within +-max_rotation_deg. Before: max 0.1 on a 0.4 degree tilt gave
// about 0.54 (the fine steps and the parabola went past the coarse range).
void test_tilt_within_max_rotation() {
  for (float tilt : {0.2f, 0.4f}) {
    SceneRGB sc = make_strip_scene(1200, 800, 8.0f, 56.0f, 56.0f, 61.5f, 6.0f, 3, 0.0f, tilt, true, false, false,
                                   false, 0.005f, 7);
    for (float max_deg : {0.0f, 0.05f, 0.1f}) {
      FrameDetectionParams P;
      P.format = FILM_6X6;
      P.max_rotation_deg = max_deg;
      FrameDetection out;
      detect_film_frame(sc.image(), P, out);
      CHECK(std::fabs(out.rotation_deg) <= max_deg, "tilt %.2f, max_rotation_deg %.2f: rotation %.4f", tilt, max_deg,
            out.rotation_deg);
    }
  }
}

// negicc #307 items 2b and 2c: a tilt range beyond 90 degrees, or not a number, and a crop inset outside [0, 0.5) are
// refused. Before: 1e8 never returned (the 0.2 degree steps do not advance a float of that size); an inset of -0.5
// returned a crop larger than the frame.
void test_rotation_range_and_inset_refused() {
  SceneRGB sc = make_strip_scene(1200, 800, 8.0f, 56.0f, 56.0f, 61.5f, 6.0f, 3, 0.0f, 0.2f, true, false, false, false,
                                 0.005f, 7);
  std::signal(SIGALRM, [](int) {
    std::fprintf(stderr, "FAIL: detect_film_frame did not return within 60 s\n");
    std::_Exit(1);
  });
  alarm(60);
  for (float max_deg : {1e8f, INFINITY, NAN, -1.0f, 90.5f}) {
    FrameDetectionParams P;
    P.format = FILM_6X6;
    P.max_rotation_deg = max_deg;
    FrameDetection out;
    CHECK(!detect_film_frame(sc.image(), P, out) && !out.ok, "max_rotation_deg %g must be refused", max_deg);
  }
  alarm(0);
  {
    FrameDetectionParams P;
    P.format = FILM_6X6;
    P.max_rotation_deg = 90.0f;  // the largest accepted
    FrameDetection out;
    CHECK(detect_film_frame(sc.image(), P, out), "max_rotation_deg 90 must be accepted");
  }
  for (float inset : {-0.5f, -1e12f, 0.5f, NAN}) {
    FrameDetectionParams P;
    P.format = FILM_6X6;
    P.crop_inset = inset;
    FrameDetection out;
    CHECK(!detect_film_frame(sc.image(), P, out) && !out.ok, "crop_inset %g must be refused", inset);
  }
}

// negicc #307 item 3: film_sample_patch refuses an image without samples and a patch that is not finite with a
// positive size. Before: a channel without data was read (segmentation fault).
void test_sample_patch_refuses_bad_input() {
  SceneRGB sc = make_strip_scene(1200, 800, 8.0f, 56.0f, 56.0f, 61.5f, 6.0f, 3, 0.0f, 0.0f, true, false, false, false,
                                 0.005f, 7);
  FilmRect r;
  r.cx = 600.0f;
  r.cy = 400.0f;
  r.w = 40.0f;
  r.h = 40.0f;
  float rgb[3];
  CHECK(film_sample_patch(sc.image(), r, rgb, nullptr), "a patch inside the scene must be sampled");
  FilmImage no_data;  // a size and no samples
  no_data.width = 1200;
  no_data.height = 800;
  CHECK(!film_sample_patch(no_data, r, rgb, nullptr), "an image without data must be refused");
  FilmImage step0 = sc.image();
  step0.step = 0;
  CHECK(!film_sample_patch(step0, r, rgb, nullptr), "step 0 must be refused");
  CHECK(!film_sample_patch(sc.image(), r, nullptr, nullptr), "a null rgb must be refused");
  for (float bad : {NAN, INFINITY}) {
    FilmRect q = r;
    q.cx = bad;
    CHECK(!film_sample_patch(sc.image(), q, rgb, nullptr), "cx %g must be refused", bad);
    q = r;
    q.w = bad;
    CHECK(!film_sample_patch(sc.image(), q, rgb, nullptr), "w %g must be refused", bad);
  }
  FilmRect huge = r;
  huge.w = huge.h = 3e38f;  // finite: the box is the whole image, its bounds held before they become ints
  CHECK(film_sample_patch(sc.image(), huge, rgb, nullptr), "a patch covering the image must be sampled");
}

// negicc #307 item 4: film_image_from_interleaved with null pixels or fewer than 3 channels gives an empty image, which
// the detector refuses. Before: null pixels left pointers 0x2 and 0x4; one channel read past the buffer.
void test_interleaved_needs_three_channels() {
  const FilmImage none = film_image_from_interleaved(nullptr, 100, 100, 3);
  CHECK(!none.ch[0].data && !none.ch[1].data && !none.ch[2].data, "null pixels must give no data");
  std::vector<uint16_t> mono(1200 * 800, 20000);
  for (int channels : {1, 2}) {
    const FilmImage im = film_image_from_interleaved(mono.data(), 1200 / channels, 800, channels);
    FrameDetectionParams P;
    FrameDetection out;
    CHECK(!detect_film_frame(im, P, out), "%d channels must be refused", channels);
  }
}

}  // namespace

void test_given_base_rule() {
  // detect_film_frame_given_base (the rule neg_process --roi auto and the companion application share): a base given
  // in the detector's units that the detection cannot use leaves the detector its own estimate, with the same result
  // as no base and film_base_given cleared: not a number, outside float's range, infinite, 0 as a float, and a finite
  // base so bright that this scan, which shows no clipped light to cap it at, finds no frame with it. The scene's own
  // base is taken and finds its frame.
  const int W = 1200, H = 900;
  SceneRGB sc = make_strip_scene(W, H, 10.0f, 56.0f, 56.0f, 61.5f, 6.0f, 3, 0.0f, 0.0f, /*has_holder=*/true,
                                 /*has_bare_light=*/false, /*sprockets=*/false, /*vertical_strip=*/false,
                                 /*noise_sigma=*/0.005f, 500);
  const FilmImage im = sc.image();
  FrameDetectionParams P0;
  FrameDetection own;
  CHECK(detect_film_frame(im, P0, own) && own.ok, "given base: the scene's own detection failed");
  auto same_as_own = [&](const FrameDetection& d) {
    return d.ok && d.format == own.format && std::equal(own.crop, own.crop + 4, d.crop) && d.conf == own.conf;
  };
  {
    FrameDetectionParams P;
    FrameDetection d;
    CHECK(detect_film_frame_given_base(im, P, nullptr, d) && same_as_own(d) && !P.film_base_given,
          "given base: no base is not the detector's own detection");
  }
  {
    const double base[3] = {0.26, 0.15, 0.09};
    FrameDetectionParams P;
    FrameDetection d;
    CHECK(detect_film_frame_given_base(im, P, base, d) && d.ok && P.film_base_given && P.film_base[0] == 0.26f,
          "given base: the scene's own base is not taken");
  }
  const double nan = std::nan(""), inf = HUGE_VAL;
  const double unusable[][3] = {{nan, 0.15, 0.09}, {1e300, 1e300, 1e300}, {0.26, 1e40, 0.09}, {inf, inf, inf},
                                {1e-300, 1e-300, 1e-300}, {1e30, 1e30, 1e30}};
  for (const auto& base : unusable) {
    FrameDetectionParams P;
    FrameDetection d;
    const bool ok = detect_film_frame_given_base(im, P, base, d);
    CHECK(ok && same_as_own(d) && !P.film_base_given,
          "given base %g %g %g: not the detector's own detection (ok %d, crop %d %d %d %d, given %d)", base[0],
          base[1], base[2], (int)ok, d.crop[0], d.crop[1], d.crop[2], d.crop[3], (int)P.film_base_given);
  }
  // The range guard itself. A double just above FLT_MAX, finite, rounds to FLT_MAX when converted, so without the
  // guard it would be given; on a scan with clipped light the detector caps it at the clip level and finds a frame
  // with it. The guard leaves it out: the detection is the detector's own, with film_base_given cleared.
  SceneRGB lit = make_strip_scene(W, H, 10.0f, 56.0f, 56.0f, 61.5f, 6.0f, 3, 0.0f, 0.0f, /*has_holder=*/false,
                                  /*has_bare_light=*/true, /*sprockets=*/false, /*vertical_strip=*/false,
                                  /*noise_sigma=*/0.005f, 501);
  const FilmImage lim = lit.image();
  const double above = std::nextafter((double)FLT_MAX, HUGE_VAL);
  CHECK(std::isfinite(above) && above > FLT_MAX && (float)above == FLT_MAX, "given base: %g does not round to FLT_MAX",
        above);
  {
    const double rounds[3] = {FLT_MAX, FLT_MAX, FLT_MAX};
    FrameDetectionParams P;
    FrameDetection d;
    CHECK(detect_film_frame_given_base(lim, P, rounds, d) && P.film_base_given,
          "given base FLT_MAX: the lit scene finds no frame with it capped at the clip level");
  }
  {
    FrameDetectionParams P0l, P;
    FrameDetection own_lit, d;
    CHECK(detect_film_frame(lim, P0l, own_lit), "given base: the lit scene's own detection failed");
    const double base[3] = {above, above, above};
    CHECK(detect_film_frame_given_base(lim, P, base, d) && !P.film_base_given &&
              std::equal(own_lit.crop, own_lit.crop + 4, d.crop),
          "given base just above FLT_MAX: given to the detector (given %d)", (int)P.film_base_given);
  }
}

int main(int argc, char** argv) {
  // One test by name (to show a single case), or all of them.
  if (argc > 1) {
    const std::string t = argv[1];
    if (t == "levels") test_levels_and_origin_refused();
    else if (t == "tilt") test_tilt_within_max_rotation();
    else if (t == "ranges") test_rotation_range_and_inset_refused();
    else if (t == "patch") test_sample_patch_refuses_bad_input();
    else if (t == "interleaved") test_interleaved_needs_three_channels();
    else if (t == "second_axis") test_second_axis_weak_transverse_edges();
    else if (t == "unclipped_holes") test_unclipped_holes_brighter_than_rebate();
    else if (t == "holder_laid_length") test_holder_stops_laid_length();
    else if (t == "given_base") test_given_base_rule();
    else return std::fprintf(stderr, "unknown test %s\n", t.c_str()), 2;
    std::printf("detector_test %s: passed.\n", t.c_str());
    return 0;
  }
  test_tilted_gap_phase_sweep();
  test_forced_6x6_relaid_end_no_interior_gap();
  test_no_light_carrier_low_noise();
  test_picture_fills_image_low_confidence();
  test_three_frame_6x6_strip_and_transposed();
  test_low_ppm_35mm_sprockets_vs_6x9();
  test_bare_light_strips();
  test_cfa_mosaic_matches_rgb();
  test_work_size_is_clamped();
  test_degenerate_inputs_and_crop_too_small();
  test_omp_determinism();
  test_segment_scan_always_advances();
  test_levels_and_origin_refused();
  test_tilt_within_max_rotation();
  test_rotation_range_and_inset_refused();
  test_sample_patch_refuses_bad_input();
  test_interleaved_needs_three_channels();
  test_second_axis_weak_transverse_edges();
  test_unclipped_holes_brighter_than_rebate();
  test_holder_stops_laid_length();
  test_given_base_rule();
  std::printf("detector_test: all assertions passed.\n");
  return 0;
}
