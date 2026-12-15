// The white-light scene picture at the print's exposure and balance (scene_search.cc, print_search.cc, fit_curves.cc,
// fit_clut.cc; DESIGN.md 4.2).
//
// 1. print_exposure_position: A between two brackets' A_mid gives t linearly between their numbers and E 1; at a
//    bracket's A_mid its number; past the first or the last bracket's A_mid t stays there and E = 10^(A - A_mid of
//    it); A_mid that do not rise, an empty list or an A that is not finite give no place.
// 2. bracket_profile_at on the white-light Portra 400 bundle:
//    - at a whole t, and at t held to the brackets' range, the bracket's own profile to the bit;
//    - between two brackets, its input tables are the brackets' mixed with the weights 1 - w and w, its output tables
//      the identity, and what it renders (PCS XYZ) is the two brackets' outputs mixed in light: on a sample of inputs
//      within 0.005 of the direct mix (the 45-node table's interpolation; white is about 1);
//    - two brackets whose tables differ in size, or a bundle without brackets, give no profile.
// 3. The curve fit with given curves (CurveFitData::given, fit_scene_curves) on a synthetic frame: no fit, the given
//    slopes, hold points and hold kept, anchored at the data's E, g and b, which the result keeps; the record says
//    "given".
// 4. The CLUT fit's colour prior (ClutFitCells::colour_prior): kClutFitPrior by default; at
//    kClutFitColourPriorAtPrint the colour part moves a colour near few cells further toward its target than at
//    kClutFitPrior, while the tone part (no cell near the colour) is the same.
#include "negicc.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace negicc;

#define NEGICC_TEST_PROFILES "profiles"

// options.cc's (sidecar.cc links it; nothing here calls it).
std::vector<std::string> result_args(const std::vector<std::string>& argv) { return argv; }

static int g_fail = 0;

static void check(bool ok, const std::string& what) {
  if (!ok) {
    std::printf("FAIL %s\n", what.c_str());
    g_fail = 1;
  }
}

static bool same_profile(const ParsedFilmProfile& a, const ParsedFilmProfile& b) {
  for (int c = 0; c < 3; ++c)
    if (a.in_trc[c] != b.in_trc[c] || a.out_trc[c] != b.out_trc[c]) return false;
  return a.clut == b.clut && a.data.has_matrix == b.data.has_matrix;
}

static void position() {
  const std::vector<double> a_mid = {0.2, 0.5, 0.9};
  double t = 0.0;
  float e = 0.0f;
  check(print_exposure_position(a_mid, 0.35, t, e) && std::fabs(t - 1.5) < 1e-12 && e == 1.0f,
        "position: halfway between the first two brackets");
  check(print_exposure_position(a_mid, 0.8, t, e) && std::fabs(t - 2.75) < 1e-12 && e == 1.0f,
        "position: three quarters between the last two");
  check(print_exposure_position(a_mid, 0.5, t, e) && t == 2.0 && e == 1.0f, "position: at a bracket's A_mid");
  check(print_exposure_position(a_mid, 0.9, t, e) && t == 3.0 && e == 1.0f, "position: at the last A_mid");
  check(print_exposure_position(a_mid, 1.2, t, e) && t == 3.0 && std::fabs(e - std::pow(10.0, 0.3)) < 1e-5,
        "position: past the last bracket, E carries the rest");
  check(print_exposure_position(a_mid, 0.0, t, e) && t == 1.0 && std::fabs(e - std::pow(10.0, -0.2)) < 1e-6,
        "position: below the first bracket, E carries the rest");
  check(!print_exposure_position({0.2, 0.2, 0.9}, 0.5, t, e), "position: A_mid that do not rise");
  check(!print_exposure_position({}, 0.5, t, e), "position: no brackets");
  check(!print_exposure_position(a_mid, NAN, t, e), "position: A not finite");
}

static void between(const ProfileBundle& bundle) {
  const int n = (int)bundle.targets.size();
  ParsedFilmProfile p;
  for (int i = 0; i < n; ++i) {
    check(bracket_profile_at(bundle, i + 1.0, p) && same_profile(p, bundle.targets[i].film_prof),
          "between: a whole t is its bracket (" + std::to_string(i + 1) + ")");
  }
  check(bracket_profile_at(bundle, 0.2, p) && same_profile(p, bundle.targets[0].film_prof),
        "between: below the range, the first bracket");
  check(bracket_profile_at(bundle, n + 3.0, p) && same_profile(p, bundle.targets[n - 1].film_prof),
        "between: above the range, the last bracket");

  const double t = 3.3, w = 0.3;
  const ParsedFilmProfile& A = bundle.targets[2].film_prof;
  const ParsedFilmProfile& B = bundle.targets[3].film_prof;
  if (!bracket_profile_at(bundle, t, p)) {
    check(false, "between: no profile at 3.3");
    return;
  }
  bool mixed = true, identity = true;
  for (int c = 0; c < 3; ++c) {
    for (size_t i = 0; i < A.in_trc[c].size(); ++i)
      mixed = mixed && std::fabs(p.in_trc[c][i] - (float)((1.0 - w) * A.in_trc[c][i] + w * B.in_trc[c][i])) < 1e-7f;
    identity = identity && p.out_trc[c] == std::vector<float>{0.0f, 1.0f} && p.data.out_trc_size[c] == 2;
  }
  check(mixed, "between: its input tables are the brackets' mixed");
  check(identity && !p.data.has_matrix, "between: identity output tables, no matrix");

  // What it renders against the direct mix, on a sample of inputs and at its own nodes.
  auto direct = [&](Rgb v) {
    const Rgb a = apply_profile(A.data, v), b = apply_profile(B.data, v);
    return Rgb{(float)((1.0 - w) * a.r + w * b.r), (float)((1.0 - w) * a.g + w * b.g),
               (float)((1.0 - w) * a.b + w * b.b)};
  };
  double worst = 0.0;
  for (int i = 0; i < 9; ++i)
    for (int j = 0; j < 9; ++j)
      for (int k = 0; k < 9; ++k) {
        const Rgb v = {0.05f + 0.1f * i, 0.05f + 0.1f * j, 0.05f + 0.1f * k};
        const Rgb x = apply_profile(p.data, v), y = direct(v);
        worst = std::max({worst, (double)std::fabs(x.r - y.r), (double)std::fabs(x.g - y.g),
                          (double)std::fabs(x.b - y.b)});
      }
  check(worst < 0.005, "between: renders the mix in light (worst " + std::to_string(worst) + ")");

  ProfileBundle uneven = bundle;
  uneven.targets[3].film_prof.in_trc[1].push_back(0.0f);
  uneven.targets[3].film_prof.rebind_pointers();
  check(!bracket_profile_at(uneven, t, p), "between: tables of different sizes give no profile");
  ProfileBundle none = bundle;
  none.targets.clear();
  check(!bracket_profile_at(none, 1.0, p), "between: no brackets give no profile");
}

// A frame of 8 x 8 cells from the base down 6 stops, grey with a slight cast; the field its own render.
static void given_curves(const ProfileBundle& bundle) {
  const ParsedFilmProfile& prof = bundle.targets[3].film_prof;
  const int w = 8, n = 64;
  std::vector<uint16_t> grid((size_t)n * 3);
  for (int i = 0; i < n; ++i) {
    const double v = 40000.0 * std::exp2(-6.0 * i / (n - 1));
    grid[3 * i] = (uint16_t)v;
    grid[3 * i + 1] = (uint16_t)(0.9 * v);
    grid[3 * i + 2] = (uint16_t)(0.8 * v);
  }
  const float merged[9] = {1.0f / 40000, 0, 0, 0, 1.0f / 36000, 0, 0, 0, 1.0f / 32000};
  CurveFitData d;
  d.prof = &prof.data;
  d.merged = merged;
  d.grid = grid.data();
  d.n = n;
  d.grid_w = w;
  d.mu.assign((size_t)n * 3, 0.0f);
  d.sigma.assign((size_t)n * 3, 5.0f);
  for (int i = 0; i < n; ++i) d.mu[3 * i] = 90.0f - 80.0f * i / (n - 1);
  d.e = 0.9f;
  d.g = 1.1f;
  d.b = 0.95f;
  InputCurves given;
  given.a[0] = -0.05f;
  given.a[1] = 0.12f;
  given.u_lo[0] = -3.5f;
  given.u_lo[1] = -4.25f;
  given.hold = true;
  d.given = &given;
  const CurveFitRolloff rolloff = [](const negicc::ProfileData&, const InputCurves&, float, float, float, float* q995) {
    if (q995) *q995 = 0.5f;
    return 1.0f;
  };
  CurveFitResult out;
  check(fit_scene_curves(d, CurveFitOptions{}, rolloff, out), "given: the fit runs");
  const InputCurves& c = out.fit.curves;
  check(c.a[0] == given.a[0] && c.a[1] == given.a[1] && c.k[0] == 0.0f && c.k[1] == 0.0f,
        "given: the slopes are the given ones");
  check(c.u_lo[0] == given.u_lo[0] && c.u_lo[1] == given.u_lo[1] && c.hold, "given: the hold points are kept");
  check(out.params.e == d.e && out.params.g == d.g && out.params.b == d.b, "given: E, g and b held");
  check(out.fit_passes == 0 && out.fit.skipped && std::string(out.fit.skipped) == "given" && !out.fallback,
        "given: no fit, recorded as given");
  const InputCurves anchored = anchor_curves(c, [&] {
    CurveFrame f;
    f.merged = merged;
    f.knee = AUTO_KNEE;
    for (int ch = 0; ch < 3; ++ch) f.film_base[ch] = grid[ch];
    f.grid = grid.data();
    f.n = n;
    return f;
  }(), d.e, d.g, d.b);
  check(anchored.ref[0] == c.ref[0] && anchored.ref[1] == c.ref[1] && anchored.u_med[0] == c.u_med[0],
        "given: anchored at the data's E, g and b");
}

static void colour_prior() {
  ClutFitCells cells;
  cells.n = 3;
  cells.s = 1.0;
  // Three cells at L* 50 near a* 10, b* 0 that the field wants at a* 4: one place in colour, little evidence.
  cells.lab = {50.0, 10.0, 0.0, 50.5, 10.5, 0.5, 49.5, 9.5, -0.5};
  const std::vector<float> mu = {50, 4, 0, 50.5f, 4.5f, 0.5f, 49.5f, 3.5f, -0.5f};
  const std::vector<float> sigma(9, 3.0f);
  check(ClutFitCells().colour_prior == kClutFitPrior, "prior: the default is kClutFitPrior");
  ClutFit at4, at_print;
  at4.build(cells, mu.data(), sigma.data());
  cells.colour_prior = kClutFitColourPriorAtPrint;
  at_print.build(cells, mu.data(), sigma.data());
  double d4[2], dp[2];
  at4.delta(50.0, 10.0, 0.0, d4);
  at_print.delta(50.0, 10.0, 0.0, dp);
  check(dp[0] < d4[0] - 0.5, "prior: a quarter cell moves the colour further toward the field (" +
                                 std::to_string(dp[0]) + " vs " + std::to_string(d4[0]) + ")");
  // Far from every cell in a* and b*: the colour part has nothing, the tone part is the same.
  at4.delta(50.0, -40.0, 40.0, d4);
  at_print.delta(50.0, -40.0, 40.0, dp);
  check(std::fabs(d4[0] - dp[0]) < 1e-9 && std::fabs(d4[1] - dp[1]) < 1e-9, "prior: the tone part is the same");
}

int main() {
  position();
  ProfileBundle bundle;
  if (!load_bundle_arg(std::string(NEGICC_TEST_PROFILES) + "/Portra400-A7R4-D65", bundle) ||
      bundle.targets.size() < 4) {
    std::printf("FAIL the white-light Portra 400 bundle did not load\n");
    return 1;
  }
  between(bundle);
  given_curves(bundle);
  colour_prior();
  std::printf("%s\n", g_fail ? "scene_print_exposure_test: FAILED" : "scene_print_exposure_test: ok");
  return g_fail;
}
