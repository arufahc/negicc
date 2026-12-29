// The scene picture at the print's exposure, on white light and on RGB LED (scene_search.cc, search_common.cc,
// print_search.cc, fit_curves.cc, fit_clut.cc; DESIGN.md 4.2).
//
// 1. print_exposure_position: A between two brackets' A_mid gives t linearly between their numbers and E 1; at a
//    bracket's A_mid its number; past the first or the last bracket's A_mid t stays there and E = 10^(A - A_mid of
//    it); A_mid that do not rise, an empty list or an A that is not finite give no place.
// 1b. print_exposure_at_bracket: on a given bracket t is its number and E = 10^(A - A_mid of it), below, at and above
//    its A_mid, whether or not the A_mid rise; a bracket that is not in the list, an A_mid or an A that is not finite
//    give none.
// 2. bracket_profile_at on the white-light Portra 400 bundle:
//    - at a whole t, and at t held to the brackets' range, the bracket's own profile to the bit;
//    - between two brackets, its input tables are the brackets' mixed with the weights 1 - w and w, its output tables
//      the identity, and what it renders (PCS XYZ) is the two brackets' outputs mixed in light: on a sample of inputs
//      within 0.005 of the direct mix (the 45-node table's interpolation; white is about 1);
//    - two brackets whose tables differ in size, or a bundle without brackets, give no profile.
// 2b. scene_profile_at and the shade's grey (shade_grey_from_brackets), on the white-light and the RGB-LED bundle:
//    - at the first bracket (nothing lies below it) the profile is bracket_profile_at's to the bit;
//    - between two brackets and at a whole t: the input and output tables are bracket_profile_at's, nodes of the
//      table moved, and each moved node kept its luminance (Y); the film's grey a stop above the place's mid grey
//      renders as through bracket_profile_at's; the film's grey at the first bracket's mid grey renders at the
//      luminance bracket_profile_at's gives it, and its linear sRGB relative to that luminance is the first bracket's
//      own within 0.02, where bracket_profile_at's is further from it;
//    - the profile may be written into a slot of the bundle it is made from;
//    - a bundle without grey balance curves, or whose brackets' mid greys do not rise, gets no shade's grey;
//    - nor does a place that is not finite, mid greys that rise but whose place's upper neighbour's lies at or below
//      the base, or a table that is not the size of its dimensions (the profile then untouched); brackets whose tables
//      are not the size of their dimensions give no profile between them.
// 3. search_scene_at_print on the white-light and the RGB-LED Portra 400 bundles, the engine on the CPU and a small
//    synthetic frame, at a place between two brackets with E 1 and at the last bracket with E past it: the bracket
//    nearest t is the result's and its slot holds the scene's profile at t (scene_profile_at, with the shade's grey:
//    print_exposure says so, shade_grey, and at a whole t keeps the bracket's own profile, whole); E is the one held
//    (on RGB LED the search's E is it times e_norm); g and b are the scene's own search's, which moves them from 1;
//    print_exposure holds the place and E, and between two brackets the two brackets as the bundle gave them and the
//    weight of the second (the curve fit's cells), none at a whole t, and whether the bracket was given
//    (bracket_given, as passed). Its kept step's score is the colour alone (SearchFrame::colour_residual of the step's
//    preview rendered again through bracket_profile_at's profile, which the search rendered through), not the score
//    with L* (SearchFrame::residual), which differs from it there. The engine's files are negicc's: without them the
//    test fails.
// 3c. search_scene_balance_at on each of those results, at 0.8 of its E: the new E is the one held, at the same A
//    and t, bracket_given kept; the slot holds the scene's profile at t again; g, b and the score are those of
//    search_scene_at_print at that E on the bundle as loaded, so the two brackets went back before the profile at t
//    was mixed again. A result that was not held at the print's exposure gives none.
// 3d. On white light, the fits made again at that E (--brightness on such a scene, pipeline.cc): the curve fit and the
//    CLUT fit (run_curve_fit) on a result compose into its slot; with the slot put back as the search left it, the
//    balance searched again at 0.8 of E and the fits made on that result, the curve fit holds the new E, and g, b, the
//    curves and the slot (curves and CLUT fit composed) are those of the fits on a fresh search at that E; g and b
//    differ from the fit's at the first E.
// 3b. The ordinary search with a given -E (search_conversion_params, PIN_E) on both bundles: E held too, and its kept
//    step's score is still the one with L*.
// 4. The CLUT fit's colour prior (ClutFitCells::colour_prior): kClutFitPrior by default; at
//    kClutFitColourPriorAtPrint the colour part moves a colour near few cells further toward its target than at
//    kClutFitPrior, while the tone part (no cell near the colour) is the same.
// 5. The CLUT fit with no curve fit (run_scene_clut_fit) on both bundles, on a scan at four times the reference's
//    exposure (e_norm not 1): its cells are the preview at the search's E in the search's units (on RGB LED the
//    result's E times e_norm), which on RGB LED are not the cells at the result's E as it is.
#include "negicc.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <exception>
#include <string>
#include <vector>

using namespace negicc;

#define NEGICC_TEST_PROFILES "profiles"
#define NEGICC_TEST_BACKBONE "models/dinov3-small/backbone.onnx"
#define NEGICC_TEST_ADAPTER "models/dinov3-small_portra400"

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
  // On a given bracket (1b).
  check(print_exposure_at_bracket(a_mid, 0.35, 2, t, e) && t == 3.0 && std::fabs(e - std::pow(10.0, -0.55)) < 1e-6,
        "at a bracket: A below its A_mid");
  check(print_exposure_at_bracket(a_mid, 0.5, 1, t, e) && t == 2.0 && e == 1.0f, "at a bracket: A at its A_mid");
  check(print_exposure_at_bracket(a_mid, 0.8, 0, t, e) && t == 1.0 && std::fabs(e - std::pow(10.0, 0.6)) < 1e-5,
        "at a bracket: A above its A_mid");
  check(print_exposure_at_bracket({0.2, 0.2, 0.9}, 0.5, 1, t, e) && t == 2.0 &&
            std::fabs(e - std::pow(10.0, 0.3)) < 1e-5,
        "at a bracket: A_mid that do not rise");
  check(!print_exposure_at_bracket(a_mid, 0.5, 3, t, e) && !print_exposure_at_bracket(a_mid, 0.5, -1, t, e),
        "at a bracket: not in the list");
  check(!print_exposure_at_bracket({0.2, NAN, 0.9}, 0.5, 1, t, e) && !print_exposure_at_bracket(a_mid, NAN, 1, t, e),
        "at a bracket: an A_mid or an A not finite");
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

// The light density (per channel, above the base) of the film's own grey whose mean over the channels is d: the
// bundle's grey balance curves read as shade_grey_from_brackets reads them.
static void film_grey(const ProfileBundle& bundle, double d, double l[3]) {
  const GreyBalanceCurves& g = bundle.grey_balance;
  const size_t m = g.apd[0].size();
  auto light = [&](double a) {
    for (int c = 0; c < 3; ++c) {
      const std::vector<double>& y = g.apd[c];
      size_t i = 0;
      while (i + 2 < m && y[i + 1] < a) ++i;
      const double dy = y[i + 1] - y[i];
      l[c] = g.start + g.step * ((double)i + (dy > 0.0 ? (a - y[i]) / dy : 0.0));
    }
    return (l[0] + l[1] + l[2]) / 3.0;
  };
  double x0 = std::max({g.apd[0][0], g.apd[1][0], g.apd[2][0]});
  double x1 = std::min({g.apd[0][m - 1], g.apd[1][m - 1], g.apd[2][m - 1]});
  for (int it = 0; it < 60; ++it) {
    const double xm = 0.5 * (x0 + x1);
    if (light(xm) < d) x0 = xm;
    else x1 = xm;
  }
  light(0.5 * (x0 + x1));
}

// Linear sRGB of the film's grey of mean density d through p, each channel over the luminance Y; y is Y.
static std::array<double, 3> grey_through(const ProfileBundle& bundle, const ParsedFilmProfile& p, double d,
                                          double& y) {
  double l[3];
  film_grey(bundle, d, l);
  const double base = bundle.normalization_target / 65535.0;
  const Rgb v = {(float)(base * std::pow(10.0, -l[0])), (float)(base * std::pow(10.0, -l[1])),
                 (float)(base * std::pow(10.0, -l[2]))};
  const Rgb xyz = apply_profile(p.data, v);
  const Rgb lin = pcs_to_linear_srgb_unclamped(xyz);
  y = xyz.g;
  return {lin.r / y, lin.g / y, lin.b / y};
}

static void shade(const ProfileBundle& rgb, const std::string& light) {
  ParsedFilmProfile plain, p;
  ShadeGrey said;
  check(bracket_profile_at(rgb, 1.0, plain) && scene_profile_at(rgb, 1.0, p, &said) && same_profile(p, plain) &&
            said.nodes == 0,
        "shade: at the first bracket nothing lies below (" + light + ")");
  const int n = (int)rgb.targets.size();
  std::vector<double> mid(n, 0.0);
  for (int k = 0; k < n; ++k)
    for (const DensityBracket& b : rgb.density_brackets)
      if (b.name == rgb.targets[k].name) mid[k] = (b.grey_light[0] + b.grey_light[1] + b.grey_light[2]) / 3.0;
  for (double t : {3.4, 4.0}) {
    const std::string at = " (" + light + ", t " + std::to_string(t) + ")";
    if (!bracket_profile_at(rgb, t, plain) || !scene_profile_at(rgb, t, p, &said)) {
      check(false, "shade: the profile at t" + at);
      continue;
    }
    bool tables = true;
    for (int c = 0; c < 3; ++c) tables = tables && p.in_trc[c] == plain.in_trc[c] && p.out_trc[c] == plain.out_trc[c];
    check(tables && p.clut.size() == plain.clut.size(), "shade: the input and output tables stay" + at);
    if (p.clut.size() != plain.clut.size()) continue;
    size_t moved = 0, y_off = 0;
    for (size_t i = 0; i + 2 < p.clut.size(); i += 3) {
      if (p.clut[i] == plain.clut[i] && p.clut[i + 1] == plain.clut[i + 1] && p.clut[i + 2] == plain.clut[i + 2])
        continue;
      ++moved;
      if (std::fabs(p.clut[i + 1] - plain.clut[i + 1]) > 1e-5f + 1e-4f * plain.clut[i + 1]) ++y_off;
    }
    check(moved > 0 && moved <= said.nodes, "shade: nodes of the table moved (" + std::to_string(moved) + " of " +
                                                std::to_string(said.nodes) + " below the place)" + at);
    check(y_off == 0, "shade: each moved node keeps its luminance (" + std::to_string(y_off) + " did not)" + at);
    const int lo = std::min((int)std::floor(t) - 1, n - 2);
    const double w = t - 1.0 - lo, place = (1.0 - w) * mid[lo] + w * mid[lo + 1];
    check(std::fabs(said.below - place) < 1e-9,
          "shade: the place's mid grey (" + std::to_string(said.below) + ")" + at);
    double y_p = 0.0, y_plain = 0.0, y_home = 0.0;
    const std::array<double, 3> up_p = grey_through(rgb, p, place + 0.3, y_p);
    const std::array<double, 3> up_plain = grey_through(rgb, plain, place + 0.3, y_plain);
    check(up_p == up_plain && y_p == y_plain, "shade: the grey a stop above the place is untouched" + at);
    const std::array<double, 3> g_p = grey_through(rgb, p, mid[0], y_p);
    const std::array<double, 3> g_plain = grey_through(rgb, plain, mid[0], y_plain);
    const std::array<double, 3> g_home = grey_through(rgb, rgb.targets[0].film_prof, mid[0], y_home);
    double d_p = 0.0, d_plain = 0.0;
    for (int c = 0; c < 3; ++c) {
      d_p = std::max(d_p, std::fabs(g_p[c] - g_home[c]));
      d_plain = std::max(d_plain, std::fabs(g_plain[c] - g_home[c]));
    }
    check(std::fabs(y_p - y_plain) <= 0.01 * y_plain,
          "shade: the first bracket's mid grey keeps its luminance (" + std::to_string(y_p) + " and " +
              std::to_string(y_plain) + ")" + at);
    check(d_p <= 0.02 && d_plain > 2.0 * d_p,
          "shade: the first bracket's mid grey takes that bracket's grey (off by " + std::to_string(d_p) +
              "; the brackets' own mix by " + std::to_string(d_plain) + ")" + at);
    ProfileBundle b = rgb;   // written into a slot of the bundle it is made from
    check(scene_profile_at(b, t, b.targets[lo].film_prof) && same_profile(b.targets[lo].film_prof, p),
          "shade: the profile written into a slot of its bundle" + at);
  }
  ProfileBundle no_curves = rgb;
  no_curves.grey_balance.present = false;
  check(bracket_profile_at(rgb, 3.4, plain) && scene_profile_at(no_curves, 3.4, p, &said) && same_profile(p, plain) &&
            said.nodes == 0 && !shade_grey_from_brackets(no_curves, 3.4, p),
        "shade: no grey balance curves, no shade's grey (" + light + ")");
  ProfileBundle level = rgb;
  for (DensityBracket& b : level.density_brackets)
    for (int c = 0; c < 3; ++c) b.grey_light[c] = 0.5;
  check(scene_profile_at(level, 3.4, p, &said) && same_profile(p, plain) && said.nodes == 0,
        "shade: mid greys that do not rise, no shade's grey (" + light + ")");

  // Malformed input: no shade's grey, p untouched.
  const auto refused = [&](const ProfileBundle& b, double t, ParsedFilmProfile q) {
    const ParsedFilmProfile before = q;
    ShadeGrey s;
    s.nodes = 7;
    return !shade_grey_from_brackets(b, t, q, &s) && same_profile(q, before) && s.nodes == 0;
  };
  check(refused(rgb, NAN, plain) && refused(rgb, INFINITY, plain) && refused(rgb, -INFINITY, plain),
        "shade: a place that is not finite, no shade's grey (" + light + ")");
  // Mid greys that rise but lie at or below the base: the upper neighbour's of the place 3.4 at -0.007 (a grid of one
  // cell), at -0.5 (none) and at 0.
  for (double top : {-0.007, -0.5, 0.0}) {
    ProfileBundle below = rgb;
    for (DensityBracket& b : below.density_brackets)
      for (int k = 0; k < n; ++k)
        if (b.name == rgb.targets[k].name)
          for (int c = 0; c < 3; ++c) b.grey_light[c] = top + 0.1 * (k - 3);
    check(refused(below, 3.4, plain) && scene_profile_at(below, 3.4, p, &said) && same_profile(p, plain) &&
              said.nodes == 0,
          "shade: mid greys at or below the base (" + std::to_string(top) + "), no shade's grey (" + light + ")");
  }
  ParsedFilmProfile short_table = plain;
  short_table.clut.resize(short_table.clut.size() - 3);
  short_table.rebind_pointers();
  ParsedFilmProfile no_dims = plain;
  no_dims.data.clut_dim[1] = 0;
  check(refused(rgb, 3.4, short_table) && refused(rgb, 3.4, no_dims),
        "shade: a table not the size of its dimensions, no shade's grey (" + light + ")");
  ProfileBundle short_bracket = rgb;
  for (int k : {2, 3}) {   // both, so that the two still agree in size
    std::vector<float>& c = short_bracket.targets[k].film_prof.clut;
    c.resize(c.size() - 3);
    short_bracket.targets[k].film_prof.rebind_pointers();
  }
  check(!bracket_profile_at(short_bracket, 3.4, p), "shade: brackets whose tables are short give no profile (" +
                                                        light + ")");
}

// The scores of a search's kept step: its preview rendered again at the step's parameters (intent_params, the
// search's units) through bundle's slot of its bracket, against the field it was scored on (L* the lightness target):
// the score with L* (full) and the colour alone (colour). False when the field does not fit the frame's grid.
static bool kept_scores(const ProfileBundle& bundle, DinoV3Engine& engine, const negicc::RgbView& frame,
                        const ParamSearchResult& r, float& full, float& colour) {
  ParamSearchResult scratch;
  SearchFrame fr(bundle, engine, false, 8, scratch);
  const ParamSearchOptions opts;
  fr.set_shoulder(1.0f, true);
  fr.set_frame(frame, opts.crop_ratio);
  const FrameScale scale = frame_scale(bundle, 0.125f, 100.0f, opts);
  fr.set_frame_matrix(scale.frame_matrix, scale.e_norm);
  const size_t n = (size_t)fr.stats().grid_w * fr.stats().grid_h * 3;
  if (r.target_idx < 0 || r.intent_mu.size() != n || r.intent_sigma.size() != n) return false;
  std::vector<uint8_t> preview;
  fr.render_preview(r.target_idx, r.intent_params, preview);
  full = fr.residual(preview, r.intent_mu, r.intent_sigma);
  colour = fr.colour_residual(preview, r.intent_mu, r.intent_sigma);
  return true;
}

// a within a relative 1e-4 of b.
static bool near(float a, float b) { return std::fabs(a - b) <= 1e-4f * std::max(1.0f, std::fabs(b)); }

static void scene_held(const ProfileBundle& bundle, DinoV3Engine& engine, const std::string& light) {
  const int w = 192, h = 128;
  std::vector<uint16_t> rgb((size_t)w * h * 3);
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x) {   // an orange-masked negative's colours, a ramp each way
      const double v = 0.15 + 0.7 * x / (w - 1) * (0.6 + 0.4 * y / (h - 1));
      uint16_t* q = &rgb[((size_t)y * w + x) * 3];
      q[0] = (uint16_t)(60000 * v);
      q[1] = (uint16_t)(38000 * v);
      q[2] = (uint16_t)(22000 * v);
    }
  const negicc::RgbView frame = negicc::RgbView::from_interleaved_rgb(rgb.data(), w, h);
  const int n = (int)bundle.targets.size();
  const struct { double t; float e; int idx; } cases[] = {{3.4, 1.0f, 2}, {(double)n, 1.6f, n - 1}};
  for (const auto& c : cases) {
    const std::string at = " (" + light + ", t " + std::to_string(c.t) + ", E " + std::to_string(c.e) + ")";
    const ProfileBundle& b = bundle;
    PrintExposure px;
    px.a = 0.7;
    px.t = c.t;
    px.e = c.e;
    px.bracket_given = c.t == (double)n;   // the whole t stands for a bracket given by --target too
    ParamSearchOptions opts;
    opts.verbose = false;
    ParamSearchResult r;
    if (!search_scene_at_print(b, engine, frame, 0.125, 100.0, opts, px, nullptr, r)) {
      check(false, "held: the search runs" + at);
      continue;
    }
    ParsedFilmProfile want;
    ShadeGrey shade_said;
    check(scene_profile_at(bundle, c.t, want, &shade_said), "held: the scene's profile at t" + at);
    check(r.target_idx == c.idx && r.synthesized_prof && same_profile(*r.synthesized_prof, want),
          "held: synthesized_prof holds the scene's profile at t" + at);
    check(shade_said.nodes > 0, "held: the shade's grey is in the scene's profile" + at);
    check(r.params.e == c.e, "held: E held (" + std::to_string(r.params.e) + ")" + at);
    const float e_search = bundle.has_crosstalk ? c.e * r.e_norm : c.e;
    check(r.intent_params.e == e_search, "held: the search's E (" + std::to_string(r.intent_params.e) + ", e_norm " +
                                             std::to_string(r.e_norm) + ")" + at);
    // The search rendered through the brackets' own profile at t (the shade's grey is put in after it).
    ProfileBundle searched = bundle;
    float full = 0.0f, colour = 0.0f;
    const bool scored = bracket_profile_at(bundle, c.t, searched.targets[c.idx].film_prof) &&
                        kept_scores(searched, engine, frame, r, full, colour);
    check(scored && near(r.residual, colour) && !near(r.residual, full),
          "held: the kept step's score is the colour alone (" + std::to_string(r.residual) + "; colour " +
              std::to_string(colour) + ", with L* " + std::to_string(full) + ")" + at);
    check(r.params.g > 0.0f && r.params.b > 0.0f && (r.params.g != 1.0f || r.params.b != 1.0f),
          "held: g and b the scene's own search's (" + std::to_string(r.params.g) + ", " +
              std::to_string(r.params.b) + ")" + at);
    const PrintExposure* held = r.print_exposure.get();
    check(held && held->t == c.t && held->e == c.e && held->a == px.a, "held: print_exposure holds A, t and E" + at);
    check(held && held->bracket_given == px.bracket_given,
          "held: print_exposure says whether the bracket was given" + at);
    check(held && held->shade_grey, "held: print_exposure says synthesized_prof holds the shade's grey" + at);
    if (!held) continue;
    if (c.t == 3.4) {
      check(held->lo && held->hi && same_profile(*held->lo, bundle.targets[2].film_prof) &&
                same_profile(*held->hi, bundle.targets[3].film_prof) && std::fabs(held->w - 0.4) < 1e-12,
            "held: the two brackets and the weight for the curve fit" + at);
      check(!held->whole, "held: no bracket kept between two" + at);
    } else {
      check(!held->lo && !held->hi, "held: no mix at a whole t" + at);
      check(held->whole && same_profile(*held->whole, bundle.targets[c.idx].film_prof),
            "held: at a whole t the bracket's own profile is kept alongside the shade's grey" + at);
    }
    // The balance searched again at another E (3c), directly on the immutable bundle.
    const float e2 = 0.8f * c.e;
    ParamSearchResult again, fresh;
    if (!search_scene_balance_at(b, engine, frame, 0.125, 100.0, opts, r, e2, again)) {
      check(false, "again: the search runs" + at);
      continue;
    }
    check(again.params.e == e2 && again.target_idx == c.idx, "again: the new E held, on the same bracket (" +
                                                               std::to_string(again.params.e) + ")" + at);
    check(again.synthesized_prof && same_profile(*again.synthesized_prof, want),
          "again: synthesized_prof holds the scene's profile at t again" + at);
    const PrintExposure* held2 = again.print_exposure.get();
    check(held2 && held2->t == c.t && held2->e == e2 && held2->a == px.a, "again: print_exposure holds A, t and the "
                                                                           "new E" + at);
    check(held2 && held2->bracket_given == px.bracket_given, "again: whether the bracket was given is kept" + at);
    PrintExposure px2 = px;
    px2.e = e2;
    check(search_scene_at_print(b, engine, frame, 0.125, 100.0, opts, px2, nullptr, fresh) &&
              again.params.g == fresh.params.g && again.params.b == fresh.params.b &&
              again.residual == fresh.residual,
          "again: g, b and the score as on the bundle as loaded (g " + std::to_string(again.params.g) + " and " +
              std::to_string(fresh.params.g) + ", b " + std::to_string(again.params.b) + " and " +
              std::to_string(fresh.params.b) + ")" + at);
    ParamSearchResult not_held, none;
    check(!search_scene_balance_at(b, engine, frame, 0.125, 100.0, opts, not_held, e2, none),
          "again: a result not held at the print's exposure gives none" + at);
    if (bundle.has_crosstalk) continue;
    // The fits made again at the new E (3d, white light), reusing the same immutable bundle without restoring slots.
    ParamSearchResult r3, again3, fresh4;
    negicc::CurveFitResult f0, f1, f2;
    negicc::ClutFitResult m0, m1, m2;
    const negicc::CurveFitOptions fo;
    bool ran = search_scene_at_print(b, engine, frame, 0.125, 100.0, opts, px, nullptr, r3);
    ran = ran && run_curve_fit(b, engine, frame, 0.125, 100.0, opts, r3, fo, ENCODE_SRGB, nullptr, f0, &m0);
    check(ran && r3.synthesized_prof && f0.fitted_prof && !same_profile(*f0.fitted_prof, *r3.synthesized_prof),
          "refit: the fits return a synthesized fitted_prof without mutating the bundle" + at);
    ran = ran && search_scene_balance_at(b, engine, frame, 0.125, 100.0, opts, r3, e2, again3) &&
          run_curve_fit(b, engine, frame, 0.125, 100.0, opts, again3, fo, ENCODE_SRGB, nullptr, f1, &m1) &&
          search_scene_at_print(b, engine, frame, 0.125, 100.0, opts, px2, nullptr, fresh4) &&
          run_curve_fit(b, engine, frame, 0.125, 100.0, opts, fresh4, fo, ENCODE_SRGB, nullptr, f2, &m2);
    if (!ran) {
      check(false, "refit: the searches and the fits run" + at);
      continue;
    }
    check(f1.params.e == e2, "refit: the curve fit holds the new E (" + std::to_string(f1.params.e) + ")" + at);
    const negicc::InputCurves &c1 = f1.fit.curves, &c2 = f2.fit.curves;
    check(f1.params.g == f2.params.g && f1.params.b == f2.params.b && c1.a[0] == c2.a[0] && c1.a[1] == c2.a[1] &&
              c1.k[0] == c2.k[0] && c1.k[1] == c2.k[1] && c1.ref[0] == c2.ref[0] && c1.ref[1] == c2.ref[1],
          "refit: g, b and the curves as after a fresh search at the new E (g " + std::to_string(f1.params.g) +
              " and " + std::to_string(f2.params.g) + ", G a " + std::to_string(c1.a[0]) + " and " +
              std::to_string(c2.a[0]) + ")" + at);
    check(m1.cells && m2.cells && f1.fitted_prof && f2.fitted_prof && same_profile(*f1.fitted_prof, *f2.fitted_prof) &&
              m1.fitted_prof && m2.fitted_prof && same_profile(*m1.fitted_prof, *m2.fitted_prof),
          "refit: fitted_prof holds the fresh run's curves and CLUT fit" + at);
    check(f0.params.g != f1.params.g || f0.params.b != f1.params.b, "refit: the balance moves with E (g " +
                                                                        std::to_string(f0.params.g) + " to " +
                                                                        std::to_string(f1.params.g) + ")" + at);
  }
}

// A given -E: the ordinary search holds E too, and keeps its score with L*.
static void given_e(const ProfileBundle& bundle, DinoV3Engine& engine, const std::string& light) {
  const int w = 192, h = 128;
  std::vector<uint16_t> rgb((size_t)w * h * 3);
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x) {   // as scene_held's
      const double v = 0.15 + 0.7 * x / (w - 1) * (0.6 + 0.4 * y / (h - 1));
      uint16_t* q = &rgb[((size_t)y * w + x) * 3];
      q[0] = (uint16_t)(60000 * v);
      q[1] = (uint16_t)(38000 * v);
      q[2] = (uint16_t)(22000 * v);
    }
  const negicc::RgbView frame = negicc::RgbView::from_interleaved_rgb(rgb.data(), w, h);
  ParamSearchOptions opts;
  opts.verbose = false;
  opts.pin_mask = PIN_E;
  opts.pin_e = 1.0f;
  ParamSearchResult r;
  if (!search_conversion_params(bundle, engine, frame, 0.125, 100.0, opts, r)) {
    check(false, "given -E: the search runs (" + light + ")");
    return;
  }
  check(r.params.e == 1.0f && !r.print_exposure, "given -E: E held, not at the print's exposure (" + light + ")");
  float full = 0.0f, colour = 0.0f;
  const bool scored = kept_scores(bundle, engine, frame, r, full, colour);
  check(scored && near(r.residual, full) && !near(r.residual, colour),
        "given -E: the kept step's score is the one with L* (" + std::to_string(r.residual) + "; with L* " +
            std::to_string(full) + ", colour " + std::to_string(colour) + ") (" + light + ")");
}

// The CLUT fit with no curve fit (run_scene_clut_fit) on a scan whose exposure is not the reference's (e_norm not 1):
// its cells are the preview at the search's E in the search's units (on RGB LED the result's E times e_norm), not at
// the result's E as it is.
static void clut_fit_units(const ProfileBundle& bundle, DinoV3Engine& engine, const std::string& light) {
  const int w = 192, h = 128;
  std::vector<uint16_t> rgb((size_t)w * h * 3);
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x) {   // as scene_held's
      const double v = 0.15 + 0.7 * x / (w - 1) * (0.6 + 0.4 * y / (h - 1));
      uint16_t* q = &rgb[((size_t)y * w + x) * 3];
      q[0] = (uint16_t)(60000 * v);
      q[1] = (uint16_t)(38000 * v);
      q[2] = (uint16_t)(22000 * v);
    }
  const negicc::RgbView frame = negicc::RgbView::from_interleaved_rgb(rgb.data(), w, h);
  const double shutter = 0.5, iso = 100.0;   // four times the reference scan's exposure
  const std::string at = " (" + light + ")";
  ParamSearchOptions opts;
  opts.verbose = false;
  ParamSearchResult r;
  if (!search_conversion_params(bundle, engine, frame, shutter, iso, opts, r)) {
    check(false, "CLUT fit units: the search runs" + at);
    return;
  }
  check(std::fabs(r.e_norm - 1.0f) > 0.1f, "CLUT fit units: e_norm is not 1 (" + std::to_string(r.e_norm) + ")" + at);
  // The cells as the search's preview reads them, at E in its units and at E as the result gives it.
  auto cells_at = [&](float e) {
    ParamSearchResult scratch;
    SearchFrame fr(bundle, engine, false, 8, scratch);
    fr.set_shoulder(1.0f, true);
    fr.set_frame(frame, opts.crop_ratio);
    const FrameScale scale = frame_scale(bundle, (float)shutter, (float)iso, opts);
    fr.set_frame_matrix(scale.frame_matrix, scale.e_norm);
    ConversionParams p = r.params;
    p.e = e;
    p.shoulder = 1.0f;   // the roll-off the CLUT fit is given below
    std::vector<uint8_t> preview;
    fr.render_preview(r.target_idx, p, preview);
    std::vector<double> lab;
    for (float v : fr.patch_lab(preview)) lab.push_back(as_recorded(v, kClutFitLabFormat));
    return lab;
  };
  const float e_search = bundle.has_crosstalk ? r.params.e * r.e_norm : r.params.e;
  const std::vector<double> want = cells_at(e_search), frame_units = cells_at(r.params.e);
  const ProfileBundle& b = bundle;
  ClutFitResult out;
  if (!run_scene_clut_fit(b, engine, frame, shutter, iso, opts, r, ENCODE_SRGB, 1.0f, out) || !out.cells) {
    check(false, "CLUT fit units: the CLUT fit runs and has cells" + at);
    return;
  }
  check(out.fitted_prof != nullptr, "CLUT fit units: fitted_prof is returned on ClutFitResult" + at);
  check(out.cells->lab == want, "CLUT fit units: the cells are the preview at E in the search's units" + at);
  if (bundle.has_crosstalk)
    check(want != frame_units, "CLUT fit units: E in the frame's units would read other cells" + at);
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
  ProfileBundle rgb_led;
  if (!load_bundle_arg(std::string(NEGICC_TEST_PROFILES) + "/Portra400-A7R4-TriLED", rgb_led) ||
      rgb_led.targets.size() < 4 || !rgb_led.has_crosstalk) {
    std::printf("FAIL the RGB-LED Portra 400 bundle did not load with its crosstalk matrix\n");
    return 1;
  }
  shade(bundle, "white light");
  shade(rgb_led, "RGB LED");
  DinoV3Engine engine;
  try {
    engine.load(NEGICC_TEST_BACKBONE, "cpu", 0);
    engine.load_adapter_file(NEGICC_TEST_ADAPTER, 0);
    scene_held(bundle, engine, "white light");
    scene_held(rgb_led, engine, "RGB LED");
    given_e(bundle, engine, "white light");
    given_e(rgb_led, engine, "RGB LED");
    clut_fit_units(bundle, engine, "white light");
    clut_fit_units(rgb_led, engine, "RGB LED");
  } catch (const std::exception& e) {
    check(false, std::string("held: no engine (") + e.what() + "): the search cannot run");
  }
  colour_prior();
  std::printf("%s\n", g_fail ? "scene_print_exposure_test: FAILED" : "scene_print_exposure_test: ok");
  return g_fail;
}
