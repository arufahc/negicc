// A white-light print's fitted curves (PrintSceneCurve, print_icc.cc) and its own curve fit (fit_print_curves,
// fit_curves.cc; DESIGN.md 5.5).
//
// 1. Inactive curves (no fit, a fit that fell back) leave the print's input curves as they are without them, to the
//    bit: bracket_print_curves with an inactive PrintSceneCurve equals it without one, and a PrintContinuum's trc_at
//    with its default (inactive) scene equals the curves without one.
// 2. PrintSceneCurve::apply is the scene's curve on the print's signal: with the slope form (k = 0) and the signal
//    below the knee, u' = (ref / k_c) 2^((1 + a) log2(k_c u / ref)); the identity above the film base (k_c u above
//    ref; at the base itself within a float's rounding) and on red; below the hold (u_lo) its offset in stops is the
//    one at u_lo.
// 3. The print's input curves carry it on green and blue only: red is unchanged, and green and blue move by the
//    curve's density below the base.
// 4. PrintContinuum::trc_entries_at gives the two entries trc_at gives with the curves active (0..127 and every 127th k).
// 5. PrintContinuum::value_at, which the fit renders its cells with, is the curve its tables sample: at every table
//    point it equals bracket_print_curves' entry (before the 1e-9 ramp), with and without curves.
// 6. The fit on a synthetic print (the continuum above, a profile that takes its input as dye, XYZ = 1 - value through
//    an identity table, a grid of film from the base down 6 stops):
//    - at the A where the grid's median L* is 50, with the field the print's own render and no neutral head, the fit
//      converges and leaves the print as it is (slopes within 0.02, A and the gains within 1e-3);
//    - with fewer than 8 cells it falls back ("cells"): no curve, and A, g and b as given.
// 7. The CLUT fit (ClutFit, fit_clut.cc; DESIGN.md 4.4) on synthetic cells over L* 10 .. 90 with a
//    spread of a* and b*:
//    - with nothing to fit (the field is the render, s = 1) it moves nothing: every delta is 0 and a colour table
//      composed with it is the same to the bit;
//    - a cast the render has and the field has not (a* +2, b* -3 on every cell) is taken out: each cell's colour
//      moved by the CLUT fit is within 0.3 of the field in a* and b*;
//    - L* is kept: the moved colour's L* is the colour's within 1e-6;
//    - a cell the neutral head finds grey (q = 1) is moved to grey whatever the field;
//    - the numbers the CLUT fit is built from are those the sidecar records (as_recorded);
//    - a frame with no usable cell (every cell's colour unknown) builds no CLUT fit: build is false, and nothing moves
//      (the conversion then writes the picture without it under --fit_clut auto, print_default_test 8);
//    - composed for a picture with a highlight shoulder (a scene picture's), a colour the shoulder rolls off is moved
//      as the picture shows it: through the shoulder, the moved value shows the shown colour moved by the CLUT fit's
//      delta (a* and b* within 0.01, L* within 0.01; the deltas are over 1);
//    - a channel the picture does not show as it is (below 0, at or above 1 without a shoulder, above x_hi with one)
//      and that D points inward from: for an output held to sRGB's range it shows the shown colour moved (at -0.25
//      with D > 0, D); for an output that keeps what lies outside (keeps_outside) it moves by D from where it is and
//      stays outside;
//    - cells fewer than n (lab or q), a negative n, a null mu or sigma, or numbers whose sums pass a double's range
//      build no CLUT fit.
#include "negicc.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace negicc;

// options.cc's (sidecar.cc links it; nothing here calls it).
std::vector<std::string> result_args(const std::vector<std::string>& argv) { return argv; }

static int g_fail = 0;

static void check(bool ok, const std::string& what) {
  if (!ok) {
    std::printf("FAIL %s\n", what.c_str());
    g_fail = 1;
  }
}

// A continuum with a rising grey balance column (light density -1 .. 3) and a falling Paper_c in every channel.
static PrintContinuum synthetic_continuum() {
  PrintContinuum pc;
  pc.g.present = true;
  pc.g.start = -1.0;
  pc.g.step = 0.01;
  for (int c = 0; c < 3; ++c) {
    pc.g.apd[c].resize(400);
    for (int i = 0; i < 400; ++i) pc.g.apd[c][i] = -1.0 + 0.01 * i + 0.05 * c;
    pc.paper[c].resize(kPaperAlphaPoints);
    for (int i = 0; i < kPaperAlphaPoints; ++i) pc.paper[c][i] = 1.0 - (double)i / (kPaperAlphaPoints - 1);
  }
  pc.n0 = 0.5;
  pc.a_mid.assign(1, 0.5);
  pc.tilt.assign(1, std::array<double, 3>{0.02, 0.0, -0.03});
  return pc;
}

// A fit's curves as the print carries them: green a 0.1, blue a 0.35 (k = 0), held below u_lo, anchored at E 0.8,
// g 1.4, b 2.1 with the base at n0 0.5.
static PrintSceneCurve fitted_curve(bool hold) {
  PrintSceneCurve s;
  s.k[0] = 0.8;
  s.k[1] = 0.8 * 1.4;
  s.k[2] = 0.8 * 2.1;
  s.curves.a[0] = 0.1f;
  s.curves.a[1] = 0.35f;
  s.curves.k[0] = s.curves.k[1] = 0.0f;
  for (int i = 0; i < 2; ++i) {
    s.curves.ref[i] = knee_compress((float)(s.k[i + 1] * 0.5), kKnee);
    s.curves.u_med[i] = -2.0f;
    s.curves.u_lo[i] = -3.5f;
  }
  s.curves.hold = hold;
  return s;
}

static bool same_curves(const PrintCurves& a, const PrintCurves& b) {
  for (int c = 0; c < 3; ++c) {
    if (a[c].size() != b[c].size()) return false;
    for (size_t i = 0; i < a[c].size(); ++i)
      if (a[c][i] != b[c][i]) return false;
  }
  return true;
}

static void inactive_is_identity() {
  const PrintContinuum pc = synthetic_continuum();
  const double t[3] = {0.02, 0.0, -0.03}, gains[3] = {1.0, 1.3, 0.9};
  const PrintSceneCurve none;
  check(!none.active(), "a default PrintSceneCurve is inactive");
  const PrintCurves plain = bracket_print_curves(pc.g, pc.paper, 0.5, pc.n0, t, gains);
  check(same_curves(plain, bracket_print_curves(pc.g, pc.paper, 0.5, pc.n0, t, gains, &none)),
        "inactive curves change the print's input curves");
  const PrintCurves plain_trc =
      bracket_print_curves(pc.g, pc.paper, 0.5, pc.n0, t, gains, nullptr, negicc::kPrintTrcPoints);
  std::vector<float> trc[3];
  pc.trc_at(0.5, gains, trc);
  bool same = true;
  for (int c = 0; c < 3; ++c) {
    same = same && (int)trc[c].size() == negicc::kPrintTrcPoints;
    for (int i = 0; i < negicc::kPrintTrcPoints && same; ++i) {
      const float v = (float)std::clamp(plain_trc[c][i], 0.0, 1.0);
      same = same && trc[c][i] == v;
    }
  }
  check(same, "a continuum's default scene changes trc_at");
  std::printf("inactive curves: the print's input curves unchanged\n");
}

static void apply_is_the_scene_curve() {
  const PrintSceneCurve s = fitted_curve(false);
  double worst = 0.0;
  for (int c = 1; c < 3; ++c) {
    const double kc = s.k[c], ref = s.curves.ref[c - 1], a = s.curves.a[c - 1];
    for (double stops = -6.0; stops < 0.0; stops += 0.125) {
      const double u = ref / kc * std::exp2(stops);
      if (kc * u > kKnee) continue;   // the closed form below holds below the knee
      const double want = ref / kc * std::exp2((1.0 + a) * std::log2(kc * u / ref));
      worst = std::max(worst, std::fabs(std::log2(s.apply(c, u) / want)));
    }
    for (double u : {1.001 * ref / kc, 1.0 / kc, 2.0 / kc})
      check(s.apply(c, u) == u, "the curve is not the identity above the base");
    // At the base itself k_c u rounds to a float either side of ref: the curve there moves it by a rounding at most.
    check(std::fabs(s.apply(c, ref / kc) / (ref / kc) - 1.0) < 1e-6, "the curve moves the base");
  }
  for (double u : {0.001, 0.1, 0.4, 0.9}) check(s.apply(0, u) == u, "red has a curve");
  std::printf("apply against the closed form: largest difference %.3g stops\n", worst);
  check(worst < 1e-5, "apply differs from the scene's curve by more than 1e-5 stops");

  const PrintSceneCurve h = fitted_curve(true);
  for (int c = 1; c < 3; ++c) {
    const double kc = h.k[c], ref = h.curves.ref[c - 1], u_lo = h.curves.u_lo[c - 1];
    const double at_lo = std::log2(h.apply(c, ref / kc * std::exp2(u_lo)) / (ref / kc * std::exp2(u_lo)));
    for (double below : {0.5, 1.0, 2.5}) {
      const double u = ref / kc * std::exp2(u_lo - below);
      const double off = std::log2(h.apply(c, u) / u);
      check(std::fabs(off - at_lo) < 1e-5, "below u_lo the held curve's offset is not the one at u_lo");
    }
  }
  std::printf("held curve: the offset below u_lo is the one at u_lo\n");
}

static void print_curves_carry_it() {
  const PrintContinuum pc = synthetic_continuum();
  const double t[3] = {0.02, 0.0, -0.03}, gains[3] = {1.0, 1.3, 0.9};
  const PrintSceneCurve s = fitted_curve(true);
  const PrintCurves plain = bracket_print_curves(pc.g, pc.paper, 0.5, pc.n0, t, gains);
  const PrintCurves with = bracket_print_curves(pc.g, pc.paper, 0.5, pc.n0, t, gains, &s);
  check(plain[0] == with[0], "the curves change red");
  int moved[3] = {0, 0, 0};
  for (int c = 1; c < 3; ++c)
    for (int i = 0; i < kPrintIccPoints; ++i) moved[c] += plain[c][i] != with[c][i];
  std::printf("print curves with the scene's: green %d, blue %d of %d entries moved\n", moved[1], moved[2],
              kPrintIccPoints);
  check(moved[1] > 0 && moved[2] > 0, "the curves leave green or blue unchanged");
}

static void entries_agree() {
  PrintContinuum pc = synthetic_continuum();
  pc.scene = fitted_curve(true);
  int n = 0;
  const double gain_sets[2][3] = {{1.0, 1.0, 1.0}, {1.0, 1.4, 2.1}};
  for (const auto& gains : gain_sets)
    for (double a : {0.2, 0.5, 1.1}) {
      std::vector<float> trc[3];
      pc.trc_at(a, gains, trc);
      for (int c = 0; c < 3; ++c) n += (int)trc[c].size() != negicc::kPrintTrcPoints;
      auto check_at = [&](int kk) {
        const int k[3] = {kk, kk, kk};
        float e[3][2];
        pc.trc_entries_at(a, gains, k, e);
        for (int c = 0; c < 3; ++c)
          for (int j = 0; j < 2; ++j) n += e[c][j] != trc[c][kk + j];
      };
      for (int kk = 0; kk < 128; ++kk) check_at(kk);
      for (int kk = 128; kk + 1 < negicc::kPrintTrcPoints; kk += 127) check_at(kk);
      check_at(negicc::kPrintTrcPoints - 2);
    }
  std::printf("trc_entries_at with the scene's curves: %d entries differ from trc_at\n", n);
  check(n == 0, "trc_entries_at differs from trc_at with the scene's curves");
}

static void value_at_is_the_table() {
  const PrintContinuum pc = synthetic_continuum();
  const double gains[3] = {1.0, 1.3, 0.9};
  double worst = 0.0;
  for (const bool with : {false, true}) {
    const PrintSceneCurve s = with ? fitted_curve(true) : PrintSceneCurve{};
    for (double a : {0.2, 0.5, 1.1}) {
      double t[3];
      pc.tilt_at(a, t);
      const PrintCurves cv = bracket_print_curves(pc.g, pc.paper, a, pc.n0, t, gains, &s);
      for (int c = 0; c < 3; ++c)
        for (int i = 0; i < kPrintIccPoints; i += 5) {
          const double v = pc.value_at(a, t, gains[c], c, (double)i / (kPrintIccPoints - 1), &s);
          worst = std::max(worst, std::fabs(v - (cv[c][i] - 1e-9 * i)));
        }
    }
  }
  std::printf("value_at against the tables' entries: largest difference %.3g\n", worst);
  check(worst < 1e-12, "value_at differs from the print's table entries");
}

// The synthetic print of section 6: a profile with no table and no output curves, and a grid of
// w x h cells of film from the base (n0 at E = 1 through an identity matrix) down to 6 stops below it, each channel a
// little apart.
struct SyntheticPrint {
  PrintContinuum pc = synthetic_continuum();
  ::ProfileData prof;
  std::vector<float> clut;
  float merged[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  std::vector<uint16_t> grid;
  int w = 16, h = 12;
  SyntheticPrint(int w_in, int h_in) : w(w_in), h(h_in) {
    prof.has_profile = 1;
    // The profile's matrix and offset make the curves' value a dye amount: XYZ = 1 - value, so a higher A (a lower
    // value) prints darker, as a real print does.
    for (int i = 0; i < 9; ++i) prof.matrix[i] = i % 4 == 0 ? -1.0f : 0.0f;
    for (int c = 0; c < 3; ++c) prof.offset[c] = 1.0f;
    // A 2 x 2 x 2 table that passes the matrix's output on (apply_profile takes the matrix only with a table).
    for (int r = 0; r < 2; ++r)
      for (int g = 0; g < 2; ++g)
        for (int b = 0; b < 2; ++b) clut.insert(clut.end(), {(float)r, (float)g, (float)b});
    prof.clut = clut.data();
    for (int c = 0; c < 3; ++c) prof.clut_dim[c] = 2;
    for (int i = 0; i < w * h; ++i) {
      const double stops = 0.2 + 5.8 * (double)i / std::max(1, w * h - 1);
      for (int c = 0; c < 3; ++c) {
        const double v = pc.n0 * std::exp2(-stops - 0.3 * c * std::sin(0.7 * i));
        grid.push_back((uint16_t)std::lround(std::min(1.0, v) * 65535.0));
      }
    }
  }
  // Each cell's Lab through the print's real tables at A, the gains (1, g, b) and the curves s, as the conversion
  // renders it.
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
  PrintCurveFitData data(double a, float g, float b, const std::vector<Lab>& field_lab) const {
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

static float median_L(std::vector<Lab> labs) {
  std::vector<float> L;
  for (const Lab& l : labs) L.push_back(l.L);
  std::nth_element(L.begin(), L.begin() + L.size() / 2, L.end());
  return L[L.size() / 2];
}

static void fit_on_synthetic_print() {
  const float g0 = 1.1f, b0 = 0.9f;
  // The search's A: where the grid's median L* is 50 (bisection; L* falls as A rises).
  double a0 = 0.0;
  {
    const SyntheticPrint sp(16, 12);
    double lo = sp.pc.a_lo(), hi = sp.pc.a_hi();
    for (int it = 0; it < 50; ++it) {
      const double mid = 0.5 * (lo + hi);
      if (median_L(sp.render(mid, g0, b0, PrintSceneCurve{})) > 50.0f) lo = mid;
      else hi = mid;
    }
    a0 = 0.5 * (lo + hi);
  }
  {
    const SyntheticPrint sp(16, 12);
    const std::vector<Lab> field = sp.render(a0, g0, b0, PrintSceneCurve{});
    CurveFitResult out;
    PrintSceneCurve curve;
    double a = a0;
    float g = g0, b = b0;
    check(fit_print_curves(sp.data(a0, g0, b0, field), CurveFitOptions(), out, curve, a, g, b),
          "the fit's fit failed");
    std::printf("field = render: %s, fallback %s, G a %.4f, B a %.4f, A %.5f, g %.5f, b %.5f\n",
                out.fit.converged ? "converged" : "not converged", out.fallback ? out.fallback : "none",
                out.fit.curves.a[0], out.fit.curves.a[1], a, g, b);
    check(out.fit.converged && !out.fallback, "the fit did not converge on a print that needs no curve");
    check(std::fabs(out.fit.curves.a[0]) < 0.02f && std::fabs(out.fit.curves.a[1]) < 0.02f,
          "the fit bends a print that needs no curve");
    check(std::fabs(a - a0) < 1e-3 && std::fabs(g - g0) < 1e-3f && std::fabs(b - b0) < 1e-3f,
          "the fit moves a print that needs no curve");
  }
  {
    const SyntheticPrint sp(4, 1);
    const std::vector<Lab> field = sp.render(a0, g0, b0, PrintSceneCurve{});
    CurveFitResult out;
    PrintSceneCurve curve;
    double a = a0;
    float g = g0, b = b0;
    check(fit_print_curves(sp.data(a0, g0, b0, field), CurveFitOptions(), out, curve, a, g, b),
          "the fit on 4 cells failed");
    std::printf("4 cells: fallback %s\n", out.fallback ? out.fallback : "none");
    check(out.fallback && std::string(out.fallback) == "cells", "4 cells do not fall back with \"cells\"");
    check(!curve.active() && a == a0 && g == g0 && b == b0, "a fallback changes the print");
  }
}

// Synthetic CLUT fit cells: L* 10 .. 90, a* and b* spread around (0, 10); the field is the render minus cast, sigma 2.
static void clut_fit_cells(ClutFitCells& c, std::vector<float>& mu, std::vector<float>& sg, double cast_a,
                           double cast_b) {
  c = ClutFitCells();
  c.n = 0;
  c.s = 1.0;
  mu.clear();
  sg.clear();
  for (int i = 0; i < 9; ++i)
    for (int j = 0; j < 5; ++j)
      for (int k = 0; k < 5; ++k) {
        const double L = 10.0 + 10.0 * i, a = -8.0 + 4.0 * j, b = 2.0 + 4.0 * k;
        c.lab.insert(c.lab.end(), {L, a, b});
        mu.insert(mu.end(), {(float)L, (float)(a - cast_a), (float)(b - cast_b)});
        sg.insert(sg.end(), {2.0f, 2.0f, 2.0f});
        ++c.n;
      }
}

static void lab_of(const double rgb[3], double lab[3]) {
  const Lab l = linear_srgb_to_lab({(float)rgb[0], (float)rgb[1], (float)rgb[2]});
  lab[0] = l.L;
  lab[1] = l.a;
  lab[2] = l.b;
}

// A linear sRGB colour with this L*, a* and b* (Newton on linear_srgb_to_lab, for the test's colours only).
static void rgb_of(const double lab[3], double rgb[3]) {
  rgb[0] = rgb[1] = rgb[2] = 0.18;
  for (int it = 0; it < 50; ++it) {
    double l0[3], J[3][3];
    lab_of(rgb, l0);
    for (int c = 0; c < 3; ++c) {
      double r2[3] = {rgb[0], rgb[1], rgb[2]};
      r2[c] += 1e-4;
      double l1[3];
      lab_of(r2, l1);
      for (int k = 0; k < 3; ++k) J[k][c] = (l1[k] - l0[k]) / 1e-4;
    }
    double inv[9];
    const double Jf[9] = {J[0][0], J[0][1], J[0][2], J[1][0], J[1][1], J[1][2], J[2][0], J[2][1], J[2][2]};
    invert3(Jf, inv);
    for (int c = 0; c < 3; ++c)
      rgb[c] -= inv[c * 3] * (l0[0] - lab[0]) + inv[c * 3 + 1] * (l0[1] - lab[1]) + inv[c * 3 + 2] * (l0[2] - lab[2]);
  }
}

static void clut_fit() {
  ClutFitCells c;
  std::vector<float> mu, sg;
  // No usable cell.
  {
    clut_fit_cells(c, mu, sg, 2.0, -3.0);
    for (double& v : c.lab) v = std::nan("");
    ClutFit m;
    double d[2] = {1.0, 1.0};
    const bool built = m.build(c, mu.data(), sg.data());
    m.delta(50.0, 0.0, 10.0, d);
    std::printf("CLUT fit, no usable cell: built %d, delta %.3g %.3g\n", (int)built, d[0], d[1]);
    check(!built && !m.active() && d[0] == 0.0 && d[1] == 0.0, "a CLUT fit with no usable cell builds or moves");
  }
  // Nothing to fit.
  {
    clut_fit_cells(c, mu, sg, 0.0, 0.0);
    ClutFit m;
    check(m.build(c, mu.data(), sg.data()) && m.cells() == c.n, "the CLUT fit does not build on synthetic cells");
    double worst = 0.0;
    for (double L = 0.0; L <= 100.0; L += 5.0)
      for (double a = -30.0; a <= 30.0; a += 5.0)
        for (double b = -30.0; b <= 40.0; b += 5.0) {
          double d[2];
          m.delta(L, a, b, d);
          worst = std::max({worst, std::fabs(d[0]), std::fabs(d[1])});
        }
    std::printf("CLUT fit, nothing to fit: largest delta %.3g\n", worst);
    check(worst == 0.0, "the CLUT fit moves a colour with nothing to fit");
    negicc::ProfileData p{};
    p.clut_dim[0] = p.clut_dim[1] = p.clut_dim[2] = 5;
    std::vector<float> table(125 * 3);
    for (size_t i = 0; i < table.size(); ++i) table[i] = (float)((i * 37 % 101) / 100.0 * 0.9);
    const std::vector<float> before = table;
    check(clut_fit_profile_table(m, p, table) && table == before, "a table composed with no move changes");
  }
  // A known cast taken out, L* kept.
  {
    clut_fit_cells(c, mu, sg, 2.0, -3.0);
    ClutFit m;
    m.build(c, mu.data(), sg.data());
    double worst_ab = 0.0, worst_L = 0.0;
    for (int i = 0; i < c.n; ++i) {
      const double* lab = &c.lab[3 * (size_t)i];
      if (lab[0] < 20.0 || lab[0] > 80.0) continue;   // cells at the ends of the L* range see the prior more
      double rgb[3], out[3], moved[3], back[3];
      rgb_of(lab, rgb);
      lab_of(rgb, back);
      m.apply_linear_srgb(rgb, out);
      lab_of(out, moved);
      worst_ab = std::max({worst_ab, std::fabs(moved[1] - mu[3 * i + 1]), std::fabs(moved[2] - mu[3 * i + 2])});
      worst_L = std::max(worst_L, std::fabs(moved[0] - back[0]));
    }
    std::printf("CLUT fit, cast a* +2 b* -3: largest a*/b* from the field %.3f, largest L* change %.2g\n", worst_ab,
                worst_L);
    check(worst_ab < 0.3, "the CLUT fit does not take out a known cast");
    check(worst_L < 1e-3, "the CLUT fit changes L*");   // the float Lab of the check, not the CLUT fit's own double
  }
  // q = 1: to grey.
  {
    clut_fit_cells(c, mu, sg, 0.0, 0.0);
    c.q.assign((size_t)c.n, 1.0);
    ClutFit m;
    m.build(c, mu.data(), sg.data());
    double d[2];
    m.delta(50.0, -8.0 + 4.0 * 2, 2.0 + 4.0 * 2, d);   // the cell at L* 50, a* 0, b* 10
    std::printf("CLUT fit, q = 1: delta at (50, 0, 10) %.3f %.3f\n", d[0], d[1]);
    check(std::fabs(d[0]) < 0.3 && std::fabs(d[1] + 10.0) < 0.6, "the CLUT fit does not take a grey cell to grey");
  }
  // Through a shoulder.
  {
    clut_fit_cells(c, mu, sg, 2.0, -3.0);
    ClutFit m;
    m.build(c, mu.data(), sg.data());
    ::ProfileData none{};
    const PipelineConfig cfg = make_pipeline_config(none, 0.95f, 1.3f, ::ENCODE_SRGB);
    auto show = [&](const double v[3], double lab[3]) {
      const Rgb s = to_display(cfg, {(float)std::max(v[0], 0.0), (float)std::max(v[1], 0.0), (float)std::max(v[2], 0.0)});
      const double sh[3] = {s.r, s.g, s.b};
      lab_of(sh, lab);
    };
    double worst = 0.0, moved_most = 0.0;
    const double colours[3][3] = {{0.9, 0.85, 0.7}, {1.1, 0.95, 0.8}, {0.6, 0.62, 0.5}};
    for (const auto& in : colours) {
      const double v[3] = {in[0], in[1], in[2]};
      double shown[3], out[3], moved[3], d[2];
      show(v, shown);
      m.delta(shown[0], shown[1], shown[2], d);
      m.apply_linear_srgb(v, out, &cfg);
      show(out, moved);
      moved_most = std::max({moved_most, std::fabs(d[0]), std::fabs(d[1])});
      worst = std::max({worst, std::fabs(moved[0] - shown[0]), std::fabs(moved[1] - shown[1] - d[0]),
                        std::fabs(moved[2] - shown[2] - d[1])});
    }
    std::printf("CLUT fit through a shoulder: largest delta %.3f, largest miss %.4f\n", moved_most, worst);
    check(moved_most > 1.0, "the CLUT fit through a shoulder moves nothing");
    check(worst < 0.01, "the CLUT fit through a shoulder does not move the shown colour by its delta");
  }
  // A channel the picture does not show as it is (below 0, at or above 1 without a shoulder, at or above the
  // shoulder's x_hi with one), against the same colour with that channel at the edge (0, or 1 without a shoulder; with
  // a shoulder another value above x_hi), which shows the same colour and so has the same D:
  // - for an output held to sRGB's range (keeps_outside false, as before) a channel D points inward from is what
  //   shows the shown colour moved: the edge colour's own result (at -0.25 with D > 0, the value D);
  // - for an output that keeps what lies outside (keeps_outside) every such channel moves by D from where it is, the
  //   edge's move, whichever way D points, and one D points inward from stays outside.
  {
    clut_fit_cells(c, mu, sg, 2.0, -3.0);
    ClutFit m;
    m.build(c, mu.data(), sg.data());
    ::ProfileData none{};
    const PipelineConfig cfg = make_pipeline_config(none, 0.95f, 1.3f, ::ENCODE_SRGB);
    struct Case {
      double in[3];
      const PipelineConfig* shown;
    };
    const Case cases[] = {{{-0.25, 0.5, 0.1}, nullptr}, {{0.5, -0.1, 0.3}, nullptr}, {{1.25, 0.6, 0.5}, nullptr},
                          {{0.4, 0.5, 1.3}, nullptr},   {{0.5, -0.1, 0.3}, &cfg}};
    for (bool wide : {false, true}) {
      double worst = 0.0;
      int inward = 0;
      bool kept_out = true;
      for (const Case& k : cases) {
        const double top = k.shown ? 1.3 : 1.0;
        double edge[3], out[3], ref[3];
        for (int ch = 0; ch < 3; ++ch)
          edge[ch] = k.shown && k.in[ch] > top ? k.in[ch] + 0.2 : std::clamp(k.in[ch], 0.0, top);
        m.apply_linear_srgb(k.in, out, k.shown, wide);
        m.apply_linear_srgb(edge, ref, k.shown, wide);
        for (int ch = 0; ch < 3; ++ch) {
          if (edge[ch] == k.in[ch]) {   // a channel shown as it is: as the edge colour's
            worst = std::max(worst, std::fabs(out[ch] - ref[ch]));
            continue;
          }
          const double D = ref[ch] - edge[ch];
          const bool in_ward = (k.in[ch] < 0.0 && D > 0.0) || (k.in[ch] > top && D < 0.0);
          if (in_ward) ++inward;
          if (wide) {
            worst = std::max(worst, std::fabs((out[ch] - k.in[ch]) - D));
            if (in_ward) kept_out = kept_out && (k.in[ch] < 0.0 ? out[ch] < 0.0 : out[ch] > top);
          } else if (in_ward) {
            worst = std::max(worst, std::fabs(out[ch] - ref[ch]));
          } else {
            worst = std::max(worst, std::fabs((out[ch] - k.in[ch]) - D));
          }
        }
      }
      // Under the C1 linear-extension scalar shoulder, inputs past x_hi on the same ray show the same colour and
      // shift along the moved ray while preserving peak headroom step dM exactly (m_out_up - m_out == 0.2).
      const double rays[2][3] = {{1.5, 0.6, 0.5}, {0.4, 0.5, 1.6}};
      for (const auto& ray : rays) {
        const double m0 = std::max(ray[0], std::max(ray[1], ray[2]));
        const double ray_up[3] = {ray[0] * (m0 + 0.2) / m0, ray[1] * (m0 + 0.2) / m0, ray[2] * (m0 + 0.2) / m0};
        double out[3], out_up[3];
        m.apply_linear_srgb(ray, out, &cfg, wide);
        m.apply_linear_srgb(ray_up, out_up, &cfg, wide);
        const double m_out = std::max(out[0], std::max(out[1], out[2]));
        const double m_out_up = std::max(out_up[0], std::max(out_up[1], out_up[2]));
        worst = std::max(worst, std::fabs((m_out_up - m_out) - 0.2));
        for (int ch = 0; ch < 3; ++ch)
          worst = std::max(worst, std::fabs(out[ch] / m_out - out_up[ch] / m_out_up));
        if (wide) kept_out = kept_out && m_out > 1.3;
        check(std::isfinite(out[0]) && std::isfinite(out[1]) && std::isfinite(out[2]),
              "scalar ClutFit above shoulder x_hi stays finite");
      }
      const char* mode = wide ? "an output that keeps what lies outside sRGB" : "an output held to sRGB's range";
      std::printf("CLUT fit outside what the picture shows, %s: %d channels moved inward, largest miss %.3g\n", mode,
                  inward, worst);
      check(inward >= 3, std::string("too few channels moved inward to test (") + mode + ")");
      check(worst < 1e-12 && kept_out,
            std::string("a channel outside what the picture shows is not moved as it should be (") + mode + ")");
    }
    // The example: green at -0.25, which the cast's removal raises (D > 0): on the sRGB output it becomes D, which
    // shows the shown colour moved (as before); on a wide one -0.25 + D.
    const double in[3] = {0.5, -0.25, 0.3}, edge[3] = {0.5, 0.0, 0.3};
    double held[3], wide[3], ref[3];
    m.apply_linear_srgb(in, held, nullptr, false);
    m.apply_linear_srgb(in, wide, nullptr, true);
    m.apply_linear_srgb(edge, ref, nullptr, false);
    std::printf("CLUT fit, green at -0.25: D %.4f; held to sRGB %.4f, keeping outside %.4f\n", ref[1], held[1],
                wide[1]);
    check(ref[1] > 0.0 && held[1] == ref[1] && std::fabs(wide[1] - (-0.25 + ref[1])) < 1e-12,
          "green at -0.25 with D > 0 is not D held to sRGB and -0.25 + D keeping outside");
  }
  // Inputs that do not hold together build no CLUT fit (and leave it inactive).
  {
    clut_fit_cells(c, mu, sg, 2.0, -3.0);
    const auto refused = [&](const ClutFitCells& cc, const float* m_mu, const float* m_sg) {
      ClutFit m;
      return !m.build(cc, m_mu, m_sg) && !m.active();
    };
    ClutFitCells negative = c, short_lab = c, short_q = c, extreme = c;
    negative.n = -1;
    short_lab.lab.resize(short_lab.lab.size() - 3);
    short_q.q.assign((size_t)c.n - 1, 0.5);
    std::vector<float> tiny = sg;
    for (int i = 0; i < c.n; ++i) {   // a* and b* far beyond any colour's, with a sigma near 0: sums past a double
      extreme.lab[3 * (size_t)i + 1] = 1e300;
      tiny[3 * (size_t)i + 1] = 1e-30f;
    }
    check(refused(negative, mu.data(), sg.data()) && refused(short_lab, mu.data(), sg.data()) &&
              refused(short_q, mu.data(), sg.data()) && refused(c, nullptr, sg.data()) &&
              refused(c, mu.data(), nullptr) && refused(extreme, mu.data(), tiny.data()),
          "a CLUT fit builds from inputs that do not hold together");
  }
  check(as_recorded(1.23456, kClutFitLabFormat) == 1.23 && as_recorded(0.123456, kClutFitQFormat) == 0.123,
        "as_recorded is not the sidecar's rounding");
}

int main() {
  inactive_is_identity();
  apply_is_the_scene_curve();
  print_curves_carry_it();
  entries_agree();
  value_at_is_the_table();
  fit_on_synthetic_print();
  clut_fit();
  std::printf(g_fail ? "print_scene_curve_test: FAILED\n" : "print_scene_curve_test: passed\n");
  return g_fail;
}
