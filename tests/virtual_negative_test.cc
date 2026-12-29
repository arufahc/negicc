// The virtual negative (input/virtual_negative.h: --material virtual) and the exposure of its print
// (print_a_showing, print/print_icc.h).
//
// 1. The three RGB-LED bundles hold film_model.layer_response (a 49 x 49 table and the inter-layer matrix) and make a
//    film; a white-light bundle holds none and is refused with the reason.
// 2. A grey of the scene, from 7 stops under mid grey to 5 over, has on the film the densities of the bundle's
//    measured grey scale (the three grey balance curves give one APD), with or without the inter-layer effect, and
//    gets denser with exposure.
// 3. Ten colours on Portra 400 against the prototype the design was measured with (spektrafilm's own layer exposures,
//    its 192 x 192 table, and the same curves in numpy), with and without the inter-layer effect: nine within 0.001
//    of its densities, and a saturated red, where the 49 x 49 table is coarsest for the blue layer, within 0.02
//    (0.0144 measured). The effect moves a colour's layers apart (the red's own layer denser, the others thinner).
// 4. No light, and more light than the film holds, give finite film values: with no light within 0.03 in density of
//    the film base and below the knee, with too much the film's densest.
// 5. The print (Portra Endura): at print_a_showing's A the film's mid grey shows at L* 50, for a film exposed as the
//    camera did and one stop over; a luminance no A shows is reported. Each of the three stocks' grey scale, from 8
//    stops under mid grey to 6 over, prints neutral (|a*| and |b*| under 2.5), lighter as the scene gets lighter
//    (within 0.01 L*), from black (under L* 12) to white (over L* 95).
#include "negicc.h"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace negicc;

// The library's sidecar code names it; this test writes no record.
std::vector<std::string> result_args(const std::vector<std::string>& argv) { return argv; }

static int g_fail = 0;

static void check(bool ok, const std::string& what) {
  if (!ok) {
    std::printf("FAIL %s\n", what.c_str());
    g_fail = 1;
  }
}

static bool load(const char* stock, const char* light, ProfileBundle& b) {
  std::string err;
  const std::string key = embedded_bundle_key(stock, light, err);
  return !key.empty() && load_embedded_bundle(key, b);
}

// Portra 400: linear ROMM RGB with the scene's mid grey at (1, 1, 1), the film RGB with the inter-layer effect, and
// without it.
static const float kColours[10][3][3] = {
    {{1.f, 1.f, 1.f}, {0.209724f, 0.161458f, 0.143994f}, {0.209563f, 0.161286f, 0.143978f}},
    {{4.f, 4.f, 4.f}, {0.109862f, 0.074954f, 0.064826f}, {0.109787f, 0.074783f, 0.064667f}},
    {{0.1f, 0.1f, 0.1f}, {0.606198f, 0.585622f, 0.553961f}, {0.606266f, 0.585653f, 0.553934f}},
    {{2.f, 0.3f, 0.2f}, {0.102063f, 0.650590f, 0.389229f}, {0.136142f, 0.402446f, 0.276231f}},
    {{0.3f, 1.2f, 0.25f}, {0.416653f, 0.093768f, 0.524866f}, {0.397315f, 0.157932f, 0.367432f}},
    {{0.15f, 0.3f, 1.5f}, {0.712371f, 0.172127f, 0.058935f}, {0.680638f, 0.227433f, 0.126815f}},
    {{1.6f, 1.f, 0.7f}, {0.147065f, 0.195373f, 0.202524f}, {0.161648f, 0.173953f, 0.172204f}},
    {{2.5f, 2.2f, 0.2f}, {0.116556f, 0.113433f, 0.595506f}, {0.139541f, 0.127688f, 0.301540f}},
    {{0.05f, 0.2f, 0.25f}, {0.750896f, 0.261052f, 0.248502f}, {0.753764f, 0.360199f, 0.332428f}},
    {{0.6f, 0.5f, 0.9f}, {0.272596f, 0.227411f, 0.131694f}, {0.265877f, 0.216142f, 0.150227f}},
};

// CIE L*a*b* of a PCS XYZ (D50 white).
static void pcs_lab(const Rgb& xyz, double lab[3]) {
  auto f = [](double t) { return t > 216.0 / 24389.0 ? std::cbrt(t) : (24389.0 / 27.0 * t + 16.0) / 116.0; };
  const double fx = f(xyz.r / kPcsWhite[0]), fy = f(xyz.g / kPcsWhite[1]), fz = f(xyz.b / kPcsWhite[2]);
  lab[0] = 116.0 * fy - 16.0;
  lab[1] = 500.0 * (fx - fy);
  lab[2] = 200.0 * (fy - fz);
}

int main() {
  // 1. The bundles.
  for (const char* stock : {"portra400", "portra160", "ektar100"}) {
    ProfileBundle b;
    VirtualFilm f;
    std::string err;
    const std::string w = std::string(stock) + " tri";
    check(load(stock, "tri", b), w + ": loads");
    const LayerResponse& lr = b.film_model.layers;
    check(lr.present && lr.size == 49 && lr.table.size() == 49u * 49u * 3u && lr.has_interlayer,
          w + ": layer_response, 49 x 49 x 3, with the inter-layer matrix");
    check(make_virtual_film(b, f, err) && f.has_interlayer && f.size == 49, w + ": makes a film (" + err + ")");
    // A neutral at mid grey gives each layer the exposure 1: the table at the reference white is (1, 1, 1) / (X+Y+Z).
    const float grey[3] = {1.0f, 1.0f, 1.0f};
    float with[3], without[3];
    double d[3];
    f.expose(grey, with, true);
    f.expose(grey, without, false);
    f.grey_density(0.0, d);
    for (int c = 0; c < 3; ++c) {
      const double want = f.n0 * std::pow(10.0, -d[c]);
      check(std::fabs(with[c] / want - 1.0) < 0.004 && std::fabs(without[c] / want - 1.0) < 0.004,
            w + ": mid grey reads the film's mid grey");
    }
    ProfileBundle white;
    check(load(stock, "d65", white) && !make_virtual_film(white, f, err) && !err.empty(),
          std::string(stock) + " d65: no film, with the reason");
  }

  ProfileBundle bundle;
  VirtualFilm film;
  std::string err;
  if (!load("portra400", "tri", bundle) || !make_virtual_film(bundle, film, err)) {
    std::printf("FAIL no Portra 400 film: %s\n", err.c_str());
    return 1;
  }

  // 2. The grey scale.
  const GreyBalanceCurves& g = bundle.grey_balance;
  double worst_grey = 0.0, worst_apd = 0.0, worst_effect = 0.0;
  float last[3] = {2.0f, 2.0f, 2.0f};
  bool denser = true;
  for (int stop = -7; stop <= 5; ++stop) {
    const float s = std::exp2((float)stop);
    const float rgb[3] = {s, s, s};
    float with[3], without[3];
    double d[3], apd[3];
    film.expose(rgb, with, true);
    film.expose(rgb, without, false);
    film.grey_density(std::log10(2.0) * stop, d);
    for (int c = 0; c < 3; ++c) {
      worst_grey = std::max(worst_grey, std::fabs(without[c] / (film.n0 * std::pow(10.0, -d[c])) - 1.0));
      worst_effect = std::max(worst_effect, std::fabs((double)with[c] / without[c] - 1.0));
      apd[c] = on_grid(g.apd[c], g.start, g.step, d[c]);
      denser = denser && with[c] < last[c];
      last[c] = with[c];
    }
    worst_apd = std::max({worst_apd, std::fabs(apd[1] - apd[0]), std::fabs(apd[2] - apd[0])});
  }
  std::printf("grey scale: film value off the grey's by %.5f at most, the inter-layer effect moves it by %.5f, the "
              "three APDs differ by %.5f\n", worst_grey, worst_effect, worst_apd);
  check(worst_grey < 0.004, "a grey of the scene has the film's grey at its exposure");
  check(worst_effect < 0.004, "the inter-layer effect leaves a grey as it is");
  check(worst_apd < 0.002, "the film's grey is the measured grey scale: one APD in the three channels");
  check(denser, "more exposure, more density, in every channel");

  // 3. The colours.
  double worst[2] = {0.0, 0.0}, worst_red[2] = {0.0, 0.0};
  for (int n = 0; n < 10; ++n) {
    const auto& c = kColours[n];
    float out[3];
    for (int k = 0; k < 2; ++k) {
      film.expose(c[0], out, k == 0);
      double& w = n == 3 ? worst_red[k] : worst[k];
      for (int ch = 0; ch < 3; ++ch) w = std::max(w, std::fabs(std::log10((double)out[ch] / c[1 + k][ch])));
    }
  }
  std::printf("colours: density off the prototype's by %.4f at most with the inter-layer effect, %.4f without; the "
              "saturated red by %.4f and %.4f\n", worst[0], worst[1], worst_red[0], worst_red[1]);
  check(worst[0] < 0.001 && worst[1] < 0.001, "nine colours: the prototype's densities within 0.001");
  check(worst_red[0] < 0.02 && worst_red[1] < 0.02, "the saturated red: the prototype's densities within 0.02");
  {
    float with[3], without[3];
    film.expose(kColours[3][0], with, true);
    film.expose(kColours[3][0], without, false);
    check(with[0] < without[0] && with[1] > without[1] && with[2] > without[2],
          "a red with the inter-layer effect: its own layer denser, the other two thinner");
  }

  // 4. The ends.
  for (const float s : {0.0f, -1.0f}) {
    const float rgb[3] = {s, s, s};
    float out[3];
    film.expose(rgb, out);
    for (int c = 0; c < 3; ++c)
      check(std::isfinite(out[c]) && out[c] < kKnee && std::fabs(std::log10(out[c] / film.n0)) < 0.03,
            "a level of " + std::to_string(s) + ": film within 0.03 of the base, below the knee");
  }
  {
    const float much[3] = {1.0e6f, 1.0e6f, 1.0e6f}, more[3] = {1.0e9f, 1.0e9f, 1.0e9f};
    float a[3], b[3];
    film.expose(much, a);
    film.expose(more, b);
    for (int c = 0; c < 3; ++c)
      check(std::isfinite(a[c]) && a[c] > 0.0f && a[c] == b[c] && a[c] < 0.03f,
            "more light than the film holds: its densest, whatever the level");
  }

  // 5. The print.
  PrintChoice choice;
  PrintProfile pp;
  if (!split_print_value("kodak_portra_endura", choice, err) || !print_profile(bundle, choice, pp, err)) {
    std::printf("FAIL no print: %s\n", err.c_str());
    return 1;
  }
  const double y50 = 0.18418651851244416;
  double a0 = 0.0;
  for (const double stops : {0.0, 1.0}) {
    double d[3], shown = 0.0;
    bool at_end = true;
    film.grey_density(std::log10(2.0) * stops, d);
    const double a = print_a_showing(pp, d, y50, &shown, &at_end);
    if (stops == 0.0) a0 = a;
    std::printf("film exposed %+.0f stops: A %.5f, its mid grey shown at Y %.5f\n", stops, a, shown);
    check(!at_end && std::fabs(shown - y50) < 2e-4, "the film's mid grey shows at L* 50 at the A found");
    check(a > pp.continuum.a_lo() && a < pp.continuum.a_hi(), "A inside the print's range");
    if (stops == 1.0) check(a > a0, "a denser film takes a higher A");
  }
  {
    double d[3], shown = 0.0;
    bool at_end = false;
    film.grey_density(0.0, d);
    print_a_showing(pp, d, 2.0, &shown, &at_end);
    check(at_end, "a luminance above the paper's white: reported as out of reach");
    print_a_showing(pp, d, y50);   // the curves back at the print's A
  }
  // The grey scale of each stock on its own print at its own A.
  for (const char* stock : {"portra400", "portra160", "ektar100"}) {
    ProfileBundle b;
    VirtualFilm f;
    PrintProfile print;
    if (!load(stock, "tri", b) || !make_virtual_film(b, f, err) || !print_profile(b, choice, print, err)) {
      std::printf("FAIL %s: no film or no print: %s\n", stock, err.c_str());
      return 1;
    }
    double d[3];
    f.grey_density(0.0, d);
    const double a = print_a_showing(print, d, y50);
    double worst_ab = 0.0, last_l = -1.0, mid_l = 0.0, black_l = 0.0, white_l = 0.0;
    bool lighter = true;
    for (int stop = -8; stop <= 6; ++stop) {
      const float s = std::exp2((float)stop);
      const float rgb[3] = {s, s, s};
      float v[3];
      double lab[3];
      f.expose(rgb, v);
      pcs_lab(apply_profile(print.prof.data, apply_knee({v[0], v[1], v[2]}, kKnee)), lab);
      worst_ab = std::max({worst_ab, std::fabs(lab[1]), std::fabs(lab[2])});
      lighter = lighter && lab[0] >= last_l - 0.01;
      last_l = lab[0];
      if (stop == -8) black_l = lab[0];
      if (stop == 0) mid_l = lab[0];
      if (stop == 6) white_l = lab[0];
    }
    std::printf("%s printed at A %.4f: 8 stops under at L* %.1f, mid grey %.2f, 6 stops over %.1f; |a*| and |b*| %.2f "
                "at most\n", stock, a, black_l, mid_l, white_l, worst_ab);
    const std::string w = std::string(stock) + ": ";
    check(std::fabs(mid_l - 50.0) < 0.3, w + "the scene's mid grey prints at L* 50");
    // Measured: 1.35 (Portra 400), 2.02 (Portra 160) and 0.45 (Ektar 100), each at the print's black (film that got
    // no light, which is not on the film's grey scale); from 4 stops under mid grey up, under 0.9.
    check(worst_ab < 2.5, w + "the grey scale prints neutral: |a*| and |b*| under 2.5 from 8 stops under to 6 over");
    // Within 0.01 L*: Ektar 100's model has a dip of 0.0002 in density in its toe, 0.003 L* in the print's black.
    check(lighter && black_l < 12.0 && white_l > 95.0, w + "the print gets lighter as the scene does, black to white");
  }

  // 6. Malformed bundle / default VirtualFilm bounds guards (#690).
  {
    VirtualFilm def_vf;
    const float rgb[3] = {0.5f, 0.5f, 0.5f};
    float out[3] = {0, 0, 0};
    def_vf.expose(rgb, out);
    check(std::isfinite(out[0]) && std::isfinite(out[1]) && std::isfinite(out[2]),
          "default VirtualFilm::expose returns finite values");

    ProfileBundle bad = bundle;
    VirtualFilm vf;
    std::string berr;
    bad.film_model.log_exposure.clear();
    check(!make_virtual_film(bad, vf, berr), "make_virtual_film rejects empty log_exposure");

    bad = bundle;
    bad.film_model.neutral[0].resize(1);
    check(!make_virtual_film(bad, vf, berr), "make_virtual_film rejects short neutral curve");

    bad = bundle;
    bad.film_model.layers.size = 1;
    bad.film_model.layers.table = {1.0f, 1.0f, 1.0f};
    check(!make_virtual_film(bad, vf, berr), "make_virtual_film rejects layers.size < 2");

    bad = bundle;
    bad.film_model.layers.table.pop_back();
    check(!make_virtual_film(bad, vf, berr), "make_virtual_film rejects short layer_response table");
  }

  if (!g_fail) std::printf("virtual_negative_test: all assertions passed\n");
  return g_fail;
}
