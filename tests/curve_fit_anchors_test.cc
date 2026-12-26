// White-light curve-fit and CLUT-fit neutral anchor tests (#388):
//
// 1. Intent-chroma gating (gate_neutral_p_cell / gate_neutral_p):
//    - keeps p unchanged for C*(mu) <= kNeutralChromaLow (3.0);
//    - ramps linearly across [3.0, 6.0];
//    - zeroes p for C*(mu) >= kNeutralChromaHigh (6.0), rejecting false-positive sky/coloured anchors;
//    - falls back safely to clamped p when mu is non-finite.
// 2. Low-evidence slope guard (kMinSlopeEvidence = 3.0):
//    - when gated neutral evidence m < 3.0, fit_print_curves holds curve slopes (a_G, a_B) at 0 (curve inactive);
//    - when m >= 3.0 across a lightness range with a real crossover, fit_print_curves fits nonzero slopes.
// 3. Sky/colour contamination rejection:
//    - bright blue sky cells (C*(mu) = 8 >= 6) with false-positive neutral_p = 0.9 are gated to 0 and do not pull
//      either fit_print_curves or fit_scene_curves warm.
// 4. Picture-grid cell alignment (pic_lab / delta_lab):
//    - when rendered preview patches pic_lab differ from grid Lab(mean_RGB) by a uniform +4.0 b* offset (simulating
//      Jensen/averaging bias on speckled patches), both fit_print_curves and fit_scene_curves align to the picture's
//      neutral rather than the biased grid cell.
#include "negicc.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

using namespace negicc;

std::vector<std::string> result_args(const std::vector<std::string>& argv) { return argv; }

namespace {

int g_fail = 0;

void check(bool ok, const std::string& what) {
  if (!ok) {
    std::printf("FAIL %s\n", what.c_str());
    g_fail = 1;
  }
}

bool near(float a, float b, float tol) { return std::fabs(a - b) <= tol; }

// Minimal synthetic print continuum + profile (as in print_scene_curve_test.cc).
struct SyntheticPrint {
  PrintContinuum pc;
  ::ProfileData prof;
  std::vector<float> clut;
  float merged[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  std::vector<uint16_t> grid;
  int w = 0, h = 0;

  SyntheticPrint(int gw, int gh) : w(gw), h(gh) {
    pc.g.present = true;
    pc.g.start = -1.0;
    pc.g.step = 0.01;
    for (int c = 0; c < 3; ++c) {
      pc.g.apd[c].resize(400);
      for (int i = 0; i < 400; ++i) pc.g.apd[c][i] = -1.0 + 0.01 * i;
      pc.paper[c].resize(kPaperAlphaPoints);
      for (int i = 0; i < kPaperAlphaPoints; ++i) pc.paper[c][i] = 1.0 - (double)i / (kPaperAlphaPoints - 1);
    }
    pc.n0 = 0.5;
    pc.a_mid.assign(1, 0.5);
    pc.tilt.assign(1, std::array<double, 3>{0.0, 0.0, 0.0});
    prof.has_profile = true;
    const float d50[3] = {0.9642f, 1.0f, 0.8249f};
    for (int i = 0; i < 9; ++i) prof.matrix[i] = (i % 4 == 0) ? -d50[i / 4] : 0.0f;
    for (int c = 0; c < 3; ++c) prof.offset[c] = d50[c];
    for (int r = 0; r < 2; ++r)
      for (int g = 0; g < 2; ++g)
        for (int b = 0; b < 2; ++b) clut.insert(clut.end(), {(float)r, (float)g, (float)b});
    prof.clut = clut.data();
    for (int c = 0; c < 3; ++c) prof.clut_dim[c] = 2;
    for (int i = 0; i < w * h; ++i) {
      const double stops = 0.3 + 5.0 * (double)i / std::max(1, w * h - 1);
      const uint16_t v = (uint16_t)std::lround(std::min(1.0, pc.n0 * std::exp2(-stops)) * 65535.0);
      grid.insert(grid.end(), {v, v, v});
    }
  }

  std::vector<Lab> render(double a, float g, float b, const PrintSceneCurve& s) const {
    PrintContinuum p = pc;
    p.scene = s;
    std::vector<float> trc[3];
    const double gains[3] = {1.0, g, b};
    p.trc_at(a, gains, trc);
    ::ProfileData q = prof;
    for (int c = 0; c < 3; ++c) {
      q.in_trc[c] = trc[c].data();
      q.in_trc_size[c] = (int)trc[c].size();
    }
    const PipelineConfig cfg = make_pipeline_config(q, kKnee, 1.0f);
    std::vector<Lab> out;
    for (int i = 0; i < w * h; ++i)
      out.push_back(linear_srgb_to_lab(convert_pixel_display(cfg, merged, &grid[3 * (size_t)i])));
    return out;
  }

  double find_a_for_median_L(float target_L, float g, float b) const {
    double lo = pc.a_lo(), hi = pc.a_hi();
    for (int it = 0; it < 50; ++it) {
      const double mid = 0.5 * (lo + hi);
      std::vector<Lab> labs = render(mid, g, b, PrintSceneCurve{});
      std::vector<float> L;
      for (const Lab& l : labs) L.push_back(l.L);
      std::nth_element(L.begin(), L.begin() + L.size() / 2, L.end());
      if (L[L.size() / 2] > target_L) lo = mid;
      else hi = mid;
    }
    return 0.5 * (lo + hi);
  }

  PrintCurveFitData make_data(double a, float g, float b, const std::vector<Lab>& field_lab) const {
    PrintCurveFitData d;
    d.continuum = &pc;
    d.prof = &prof;
    d.merged = merged;
    d.grid = grid.data();
    d.n = w * h;
    d.grid_w = w;
    d.has_film_base = true;
    for (int c = 0; c < 3; ++c) d.film_base[c] = (float)(pc.n0 * 65535.0);
    for (const Lab& l : field_lab) {
      d.mu.insert(d.mu.end(), {l.L, l.a, l.b});
      d.sigma.insert(d.sigma.end(), {5.0f, 3.0f, 3.0f});
    }
    d.a = a;
    d.a_lo = pc.a_lo();
    d.a_hi = pc.a_hi();
    d.g = g;
    d.b = b;
    return d;
  }
};

// Minimal synthetic scene profile (XYZ = d50 * (1 - v), identity CLUT, linear 4096-entry input TRCs).
struct SyntheticScene {
  ::ProfileData prof;
  std::vector<float> trc[3];
  std::vector<float> clut;
  float merged[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  std::vector<uint16_t> grid;
  int w = 0, h = 0;

  SyntheticScene(int gw, int gh) : w(gw), h(gh) {
    prof.has_profile = true;
    for (int c = 0; c < 3; ++c) {
      trc[c].resize(4096);
      for (int i = 0; i < 4096; ++i) trc[c][i] = (float)i / 4095.0f;
      prof.in_trc[c] = trc[c].data();
      prof.in_trc_size[c] = 4096;
    }
    const float d50[3] = {0.9642f, 1.0f, 0.8249f};
    for (int i = 0; i < 9; ++i) prof.matrix[i] = (i % 4 == 0) ? -d50[i / 4] : 0.0f;
    for (int c = 0; c < 3; ++c) prof.offset[c] = d50[c];
    for (int r = 0; r < 2; ++r)
      for (int g = 0; g < 2; ++g)
        for (int b = 0; b < 2; ++b) clut.insert(clut.end(), {(float)r, (float)g, (float)b});
    prof.clut = clut.data();
    for (int c = 0; c < 3; ++c) prof.clut_dim[c] = 2;
    for (int i = 0; i < w * h; ++i) {
      const double frac = 0.15 + 0.70 * (double)i / std::max(1, w * h - 1);
      const uint16_t v = (uint16_t)std::lround(frac * 65535.0);
      grid.insert(grid.end(), {v, v, v});
    }
  }

  std::vector<Lab> render(float e, float g, float b) const {
    const PipelineConfig cfg = make_pipeline_config(prof, AUTO_KNEE, 1.0f, negicc::ENCODE_SRGB);
    float m[9];
    candidate_matrix(merged, e, g, b, m);
    std::vector<Lab> out;
    for (int i = 0; i < w * h; ++i)
      out.push_back(linear_srgb_to_lab(to_display(cfg, convert_pixel_linear(cfg, m, &grid[3 * (size_t)i]))));
    return out;
  }

  CurveFitData make_data(float e, float g, float b, const std::vector<Lab>& field_lab) const {
    CurveFitData d;
    d.prof = &prof;
    d.merged = merged;
    d.grid = grid.data();
    d.n = w * h;
    d.grid_w = w;
    d.has_film_base = true;
    for (int c = 0; c < 3; ++c) d.film_base[c] = 65535.0f;
    for (const Lab& l : field_lab) {
      d.mu.insert(d.mu.end(), {l.L, l.a, l.b});
      d.sigma.insert(d.sigma.end(), {5.0f, 3.0f, 3.0f});
    }
    d.e = e;
    d.g = g;
    d.b = b;
    d.e_range_lo = 0.25f;
    d.e_range_hi = 4.0f;
    d.encoding = negicc::ENCODE_SRGB;
    return d;
  }
};

void test_gate_neutral_p() {
  check(near(gate_neutral_p_cell(0.8f, 0.0f, 0.0f), 0.8f, 1e-6f), "C*=0 keeps p");
  check(near(gate_neutral_p_cell(0.8f, 3.0f, 0.0f), 0.8f, 1e-6f), "C*=3 keeps p");
  check(near(gate_neutral_p_cell(0.8f, 0.0f, -4.5f), 0.4f, 1e-6f), "C*=4.5 halves p");
  check(near(gate_neutral_p_cell(0.8f, 0.0f, -6.0f), 0.0f, 1e-6f), "C*=6 zeroes p");
  check(near(gate_neutral_p_cell(0.9f, 0.0f, -8.5f), 0.0f, 1e-6f), "C*=8.5 sky zeroes p");
  const float nan_v = std::numeric_limits<float>::quiet_NaN();
  check(near(gate_neutral_p_cell(0.7f, nan_v, 0.0f), 0.7f, 1e-6f), "non-finite mu falls back to clamped p");
  check(near(gate_neutral_p_cell(1.5f, 0.0f, 0.0f), 1.0f, 1e-6f), "p > 1 clamped to 1");
  check(near(gate_neutral_p_cell(-0.2f, 0.0f, 0.0f), 0.0f, 1e-6f), "p < 0 clamped to 0");

  const std::vector<float> p = {0.8f, 0.8f, 0.9f};
  const std::vector<float> mu = {50.0f, 1.0f, 1.0f, 60.0f, 0.0f, -4.5f, 80.0f, 0.0f, -8.0f};
  const std::vector<float> g = gate_neutral_p(p, mu);
  check(g.size() == 3 && near(g[0], 0.8f, 1e-6f) && near(g[1], 0.4f, 1e-6f) && near(g[2], 0.0f, 1e-6f),
        "gate_neutral_p vector matches cell gating");
}

void test_low_evidence_slope_guard() {
  SyntheticPrint sp(16, 12);
  const int n = sp.w * sp.h;
  const double a0 = sp.find_a_for_median_L(50.0f, 1.0f, 1.0f);
  // Inject a strong highlight/shadow blue crossover on grid cells so an unguarded solver would fit nonzero a_B.
  for (int i = 0; i < n; ++i) {
    const double frac = (double)i / std::max(1, n - 1);
    const double scale_b = std::exp2(0.35 * (frac - 0.5));
    sp.grid[3 * i + 2] = (uint16_t)std::clamp(std::lround(sp.grid[3 * i + 2] * scale_b), 0L, 65535L);
  }
  const std::vector<Lab> rendered = sp.render(a0, 1.0f, 1.0f, PrintSceneCurve{});

  // Case A: only 2 cells with p = 0.8 -> evidence m = 1.28 < kMinSlopeEvidence (3.0) -> slopes held at 0.
  {
    PrintCurveFitData d = sp.make_data(a0, 1.0f, 1.0f, rendered);
    // Neutral mu on those two cells so gating does not zero them.
    d.neutral_p.assign(n, 0.0f);
    const int i_dark = n / 6, i_light = (5 * n) / 6;
    d.neutral_p[i_dark] = 0.8f;
    d.neutral_p[i_light] = 0.8f;
    d.mu[3 * i_dark + 1] = d.mu[3 * i_dark + 2] = 0.0f;
    d.mu[3 * i_light + 1] = d.mu[3 * i_light + 2] = 0.0f;
    CurveFitResult out;
    PrintSceneCurve curve;
    double a = a0;
    float g = 1.0f, b = 1.0f;
    check(fit_print_curves(d, CurveFitOptions(), out, curve, a, g, b), "low-evidence print fit runs");
    check(out.fit.ok && out.fit.evidence < (float)kMinSlopeEvidence, "low-evidence m < 3.0");
    check(out.fit.curves.a[0] == 0.0f && out.fit.curves.a[1] == 0.0f && !curve.active(),
          "low-evidence holds slopes (a_G, a_B) at 0");
  }

  // Case B: 16 cells spanning dark-to-light with p = 0.8 -> m = 10.24 >= 3.0 -> slopes fit the crossover.
  {
    PrintCurveFitData d = sp.make_data(a0, 1.0f, 1.0f, rendered);
    d.neutral_p.assign(n, 0.0f);
    for (int k = 0; k < 16; ++k) {
      const int idx = (n / 8) + k * ((3 * n) / 4) / 15;
      d.neutral_p[idx] = 0.8f;
      d.mu[3 * idx + 1] = d.mu[3 * idx + 2] = 0.0f;
    }
    CurveFitResult out;
    PrintSceneCurve curve;
    double a = a0;
    float g = 1.0f, b = 1.0f;
    check(fit_print_curves(d, CurveFitOptions(), out, curve, a, g, b), "sufficient-evidence print fit runs");
    check(out.fit.ok && out.fit.evidence >= (float)kMinSlopeEvidence, "sufficient-evidence m >= 3.0");
    check(std::fabs(out.fit.curves.a[1]) > 0.02f && curve.active(),
          "sufficient-evidence fits nonzero B slope for crossover");
  }
}

void test_sky_contamination_rejected() {
  // Neutral print + false-positive neutral_p = 0.9 on bright blue sky cells (C*(mu) = 8 >= 6).
  {
    SyntheticPrint sp(16, 12);
    const int n = sp.w * sp.h;
    // Make the brightest quarter blue (lower B density -> higher B light -> -b* in Lab).
    for (int i = (3 * n) / 4; i < n; ++i)
      sp.grid[3 * i + 2] = (uint16_t)std::clamp(std::lround(sp.grid[3 * i + 2] * 0.75), 0L, 65535L);
    const double a0 = sp.find_a_for_median_L(50.0f, 1.0f, 1.0f);
    std::vector<Lab> rendered = sp.render(a0, 1.0f, 1.0f, PrintSceneCurve{});
    PrintCurveFitData d = sp.make_data(a0, 1.0f, 1.0f, rendered);
    d.neutral_p.assign(n, 0.0f);
    for (int i = (3 * n) / 4; i < n; ++i) {
      d.neutral_p[i] = 0.9f;          // false positive from neutral head on pale blue sky
      d.mu[3 * i + 1] = 0.0f;
      d.mu[3 * i + 2] = -8.0f;        // intent field expects blue sky (C* = 8 >= 6)
    }
    CurveFitResult out;
    PrintSceneCurve curve;
    double a = a0;
    float g = 1.0f, b = 1.0f;
    check(fit_print_curves(d, CurveFitOptions(), out, curve, a, g, b), "sky-contaminated print fit runs");
    check(out.fit.evidence < 1e-4f, "sky-contaminated print gated evidence is 0");
    check(near(b, 1.0f, 1e-2f) && !curve.active(), "sky-contaminated print does not pull frame warm");
  }

  // Same check on fit_scene_curves.
  {
    SyntheticScene sc(16, 12);
    const int n = sc.w * sc.h;
    for (int i = 0; i < n / 4; ++i)
      sc.grid[3 * i + 2] = (uint16_t)std::clamp(std::lround(sc.grid[3 * i + 2] * 0.75), 0L, 65535L);
    const std::vector<Lab> rendered = sc.render(1.0f, 1.0f, 1.0f);
    CurveFitData d = sc.make_data(1.0f, 1.0f, 1.0f, rendered);
    d.neutral_p.assign(n, 0.0f);
    for (int i = 0; i < n / 4; ++i) {
      d.neutral_p[i] = 0.9f;
      d.mu[3 * i + 1] = 0.0f;
      d.mu[3 * i + 2] = -8.0f;
    }
    CurveFitResult out;
    const CurveFitRolloff no_rolloff = [](const negicc::ProfileData&, const InputCurves&, float, float, float, float*) {
      return 1.0f;
    };
    check(fit_scene_curves(d, CurveFitOptions(), no_rolloff, out), "sky-contaminated scene fit runs");
    check(out.fit.evidence < 1e-4f, "sky-contaminated scene gated evidence is 0");
    check(near(out.fit.b, 1.0f, 1e-2f) && !out.fit.curves.active(),
          "sky-contaminated scene does not pull frame warm");
  }
}

void test_picture_grid_alignment() {
  // Neutral grid (Lab b* = 0), but rendered preview patches pic_lab have +4.0 b* warm offset.
  // Without pic_lab, fit leaves b ≈ 1.0; with pic_lab, fit moves b to cancel the picture's +4.0 b* cast.
  {
    SyntheticPrint sp(16, 12);
    const int n = sp.w * sp.h;
    const double a0 = sp.find_a_for_median_L(50.0f, 1.0f, 1.0f);
    const std::vector<Lab> rendered = sp.render(a0, 1.0f, 1.0f, PrintSceneCurve{});

    PrintCurveFitData d_grid = sp.make_data(a0, 1.0f, 1.0f, rendered);
    d_grid.neutral_p.assign(n, 0.8f);
    for (int i = 0; i < n; ++i) d_grid.mu[3 * i + 1] = d_grid.mu[3 * i + 2] = 0.0f;

    PrintCurveFitData d_pic = d_grid;
    d_pic.pic_lab.resize((size_t)n * 3);
    for (int i = 0; i < n; ++i) {
      d_pic.pic_lab[3 * i + 0] = rendered[i].L;
      d_pic.pic_lab[3 * i + 1] = rendered[i].a;
      d_pic.pic_lab[3 * i + 2] = rendered[i].b + 4.0f;
    }

    CurveFitResult out_grid, out_pic;
    PrintSceneCurve curve_grid, curve_pic;
    double a_g = a0, a_p = a0;
    float g_g = 1.0f, b_g = 1.0f, g_p = 1.0f, b_p = 1.0f;
    check(fit_print_curves(d_grid, CurveFitOptions(), out_grid, curve_grid, a_g, g_g, b_g),
          "print fit without pic_lab runs");
    check(fit_print_curves(d_pic, CurveFitOptions(), out_pic, curve_pic, a_p, g_p, b_p),
          "print fit with pic_lab runs");
    check(near(b_g, 1.0f, 0.02f), "print fit without pic_lab stays near b=1");
    check(std::fabs(b_p - b_g) > 0.05f, "print fit with +4 b* pic_lab moves b gain to cancel picture cast");
    check(std::fabs(out_pic.neutral_auto.b_bar - 4.0f) < 0.25f,
          "print neutral_auto reflects picture-aligned +4 b* cast");
  }

  // Same check on fit_scene_curves.
  {
    SyntheticScene sc(16, 12);
    const int n = sc.w * sc.h;
    const std::vector<Lab> rendered = sc.render(1.0f, 1.0f, 1.0f);

    CurveFitData d_grid = sc.make_data(1.0f, 1.0f, 1.0f, rendered);
    d_grid.neutral_p.assign(n, 0.8f);
    for (int i = 0; i < n; ++i) d_grid.mu[3 * i + 1] = d_grid.mu[3 * i + 2] = 0.0f;

    CurveFitData d_pic = d_grid;
    d_pic.pic_lab.resize((size_t)n * 3);
    for (int i = 0; i < n; ++i) {
      d_pic.pic_lab[3 * i + 0] = rendered[i].L;
      d_pic.pic_lab[3 * i + 1] = rendered[i].a;
      d_pic.pic_lab[3 * i + 2] = rendered[i].b + 4.0f;
    }

    CurveFitResult out_grid, out_pic;
    const CurveFitRolloff no_rolloff = [](const negicc::ProfileData&, const InputCurves&, float, float, float, float*) {
      return 1.0f;
    };
    check(fit_scene_curves(d_grid, CurveFitOptions(), no_rolloff, out_grid), "scene fit without pic_lab runs");
    check(fit_scene_curves(d_pic, CurveFitOptions(), no_rolloff, out_pic), "scene fit with pic_lab runs");
    check(near(out_grid.fit.b, 1.0f, 0.02f), "scene fit without pic_lab stays near b=1");
    std::printf("scene pic_lab: b %.4f -> %.4f, neutral_auto.b %.3f -> export.b %.3f\n",
                out_grid.fit.b, out_pic.fit.b, out_pic.neutral_auto.b_bar, out_pic.neutral_export.b_bar);
    check(std::fabs(out_pic.neutral_export.b_bar) < 1.0f,
          "scene fit with +4 b* pic_lab cancels picture cast");
    check(std::fabs(out_pic.neutral_auto.b_bar - 4.0f) < 0.25f,
          "scene neutral_auto reflects picture-aligned +4 b* cast");
  }
}

}  // namespace

int main() {
  test_gate_neutral_p();
  test_low_evidence_slope_guard();
  test_sky_contamination_rejected();
  test_picture_grid_alignment();
  if (!g_fail) std::printf("PASS curve_fit_anchors_test\n");
  return g_fail;
}
