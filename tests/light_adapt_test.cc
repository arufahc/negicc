// A TriLED scan under another RGB light than the profile's (--light_source tri,...; light_adapt.h): the light's value,
// the matrix between the two lights' densities, and the pixels.
//
// 1. --light_source's value: a name alone carries no light; tri takes a built-in light, peaks and widths as
//    <key>=<value> settings, each once; another name takes none; what is not one of them is refused with a reason,
//    and the settings written back give the same light.
// 2. A bundle's own LEDs: their peaks and widths are read from its light's record; the profile's own peaks give the
//    identity, and a light moved by a part of a nanometre a matrix next to it. What a light does not give is its named
//    light's, else the profile's own; peaks that end up out of order (red, green, blue) are refused.
// 3. The matrix for a 665, 525, 450 nm light on every built-in TriLED bundle: the cyan dye absorbs more at 665 nm than
//    at the profile's red, so the profile's red density is 0.55 to 0.75 of the scan's; the other two stay within 0.2
//    of 1, and no entry off the diagonal passes 0.15. It predicts the profile light's densities of the film model's
//    own colours, computed here from the spectra, within 0.03, where the scan's densities taken as they are miss
//    by more than 0.3. The light's LEDs are the profile's moved to its peaks; taken instead as Gaussians of the same
//    peaks and widths they give densities the matrix predicts within 0.1: what the LEDs' shape is worth.
// 4. The pixels: with the identity they stay as they are; a pixel times k in a channel moves as its transmittances'
//    powers say, whatever the base; the clip stays the clip; with a crosstalk correction the result is that of the
//    corrected colour, taken back; and the double form agrees with the 16-bit one.
// 5. A bundle without a film model or without its LEDs' spectra, and a white-light bundle, give no adaptation and
//    say why.
#include "negicc.h"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace negicc;

// options.cc's (sidecar.cc links it; nothing here calls it).
std::vector<std::string> result_args(const std::vector<std::string>& argv) { return argv; }

static int failures = 0;

static void check(bool ok, const std::string& what) {
  if (ok) return;
  ++failures;
  fprintf(stderr, "FAIL: %s\n", what.c_str());
}

// The light of "tri,<settings>" (parses), and whether a whole --light_source value is taken (takes).
static bool takes(const std::string& value, std::string& name, TriLight& light, bool& has_light) {
  std::string why;
  const bool ok = parse_light_source(value, name, light, has_light, why);
  if (!ok && why.empty()) check(false, "'" + value + "' refused without a reason");
  return ok;
}

static bool parses(const std::string& settings, TriLight& light) {
  std::string name;
  bool has_light = false;
  return takes("tri," + settings, name, light, has_light) && name == "tri" && has_light;
}

// The density above the film base that the LEDs read of dye amounts a, from the spectra.
static void led_density(const FilmModel& film, const std::vector<double> led[3], const double a[3], double d[3]) {
  for (int c = 0; c < 3; ++c) {
    double sum = 0.0, base = 0.0, through = 0.0;
    for (int w = 0; w < kSpectralSamples; ++w) {
      sum += led[c][(size_t)w];
      if (kSpectralFirstNm + w > film.measured_to_nm) continue;
      const size_t i = (size_t)w;
      base += led[c][i] * std::pow(10.0, -film.base[i]);
      through += led[c][i] * std::pow(10.0, -(a[0] * film.dye[0][i] + a[1] * film.dye[1][i] + a[2] * film.dye[2][i] +
                                               film.base[i]));
    }
    d[c] = -std::log10(through / sum) + std::log10(base / sum);
  }
}

static std::vector<double> gaussian_led(double peak, double fwhm) {
  std::vector<double> v((size_t)kSpectralSamples);
  const double sigma = fwhm / 2.354820045;
  for (int w = 0; w < kSpectralSamples; ++w) {
    const double x = (kSpectralFirstNm + w - peak) / sigma;
    v[(size_t)w] = std::exp(-0.5 * x * x);
  }
  return v;
}

int main() {
  // 1. The value.
  {
    TriLight l;
    std::string name;
    bool has_light = true;
    check(takes("tri", name, l, has_light) && name == "tri" && !has_light, "tri alone carries no light");
    has_light = true;
    check(takes("d65", name, l, has_light) && name == "d65" && !has_light, "d65");
    check(takes("anything", name, l, has_light) && name == "anything" && !has_light,
          "a name is the caller's to check");
    check(!takes("d65,r_nm=660", name, l, has_light), "d65 takes no settings");
    check(!takes("Tri,r_nm=660", name, l, has_light), "only tri takes settings");
    check(parses("light=scanlight", l) && l.name == "scanlight" && std::isnan(l.peak_nm[0]) && std::isnan(l.fwhm_nm[0]),
          "a named light");
    check(tri_light_settings(l) == "light=scanlight", "a named light writes back");
    check(parses("light=Scanlight", l) && l.name == "scanlight", "a name in capitals");
    check(parses("r_nm=660,g_nm=530,b_nm=455", l) && l.name.empty() && l.peak_nm[0] == 660 && l.peak_nm[1] == 530 &&
              l.peak_nm[2] == 455 && std::isnan(l.fwhm_nm[1]), "three peaks");
    check(tri_light_settings(l) == "r_nm=660,g_nm=530,b_nm=455", "three peaks write back: " + tri_light_settings(l));
    check(parses("r_nm=660", l) && l.peak_nm[0] == 660 && std::isnan(l.peak_nm[1]) && std::isnan(l.peak_nm[2]),
          "one peak");
    check(parses("b_width=22.5,light=scanlight,r_nm=660.5,r_width=18", l) && l.name == "scanlight" &&
              l.peak_nm[0] == 660.5 && l.fwhm_nm[0] == 18 && l.fwhm_nm[2] == 22.5 && std::isnan(l.fwhm_nm[1]),
          "a named light, a peak and widths in any order");
    check(tri_light_settings(l) == "light=scanlight,r_nm=660.5,r_width=18,b_width=22.5",
          "they write back in the keys' order: " + tri_light_settings(l));
    TriLight again;
    check(parses(tri_light_settings(l), again) && again.name == l.name && again.peak_nm[0] == l.peak_nm[0] &&
              again.fwhm_nm[2] == l.fwhm_nm[2] && std::isnan(again.peak_nm[1]), "and give the same light");
    for (const char* bad : {"", "scanlight", "660", "red", "r_nm=", "=660", "r_nm=660,", ",r_nm=660",
                            "r_nm=660,,g_nm=530",
                            "r_nm=660,r_nm=661", "light=scanlight,light=scanlight", "light=", "light=scan",
                            "r_nm=nan", "r_nm=inf", "r_nm=0x294", "r_nm= 660", " r_nm=660", "r_nm=6.6e2", "r_nm=-660",
                            "r_nm=900", "b_nm=300", "r_width=1", "g_width=500", "R_nm=660", "red=660", "r=660",
                            "r_nm=660;g_nm=530", "r_nm=660 g_nm=530", "r_nm==660", "fwhm=20"}) {
      check(!parses(bad, l), std::string("'tri,") + bad + "' is refused");
    }
    check(tri_light_names().find("scanlight (665, 525, 450 nm)") != std::string::npos, "the names list the scanlight");
    check(tri_light_names().find("coolscan (650, 540, 450 nm)") != std::string::npos, "the names list the coolscan");
    check(parses("light=coolscan", l) && l.name == "coolscan" && std::isnan(l.peak_nm[0]), "coolscan named light");
    check(parses("light=CoolScan", l) && l.name == "coolscan", "coolscan in mixed case");
    check(tri_light_settings(l) == "light=coolscan", "coolscan writes back");
  }

  const char* bundles[] = {"profiles/Portra400-A7R4-TriLED", "profiles/Portra160-A7R4-TriLED",
                           "profiles/Ektar100-A7R4-TriLED"};
  for (const char* dir : bundles) {
    ProfileBundle bundle;
    load_profile_bundle(dir, bundle);
    const std::string at = std::string(" (") + dir + ")";
    std::vector<double> led[3];
    std::string why;
    check(bundle_led_spectra(bundle.light_source_json, led, why), "the bundle's LED spectra: " + why + at);
    if (led[0].empty()) continue;

    // 2. The bundle's own LEDs.
    double peak[3], fwhm[3];
    for (int c = 0; c < 3; ++c) check(led_peak_and_width(led[c], peak[c], fwhm[c]), "an LED's peak" + at);
    check(peak[0] > 625 && peak[0] < 640 && peak[1] > 510 && peak[1] < 525 && peak[2] > 455 && peak[2] < 468,
          "the profile's peaks are the Shoebox light's" + at);
    check(fwhm[0] > 12 && fwhm[0] < 25 && fwhm[1] > 25 && fwhm[1] < 40 && fwhm[2] > 15 && fwhm[2] < 28,
          "the profile's widths" + at);
    TriLight own;
    for (int c = 0; c < 3; ++c) own.peak_nm[c] = peak[c];
    LightAdaptation a;
    check(make_light_adaptation(bundle, own, a, why) && a.on && a.identity, "the profile's own peaks: identity" + at);
    TriLight near = own;
    near.peak_nm[0] += 0.25;
    check(make_light_adaptation(bundle, near, a, why) && a.on && !a.identity, "a light a quarter nm off" + at);
    double off = 0.0;
    for (int k = 0; k < 9; ++k) off = std::max(off, std::fabs(a.c[k] - (k % 4 == 0 ? 1.0 : 0.0)));
    check(off > 0.0 && off < 0.01, "a quarter nm moves the matrix by less than 0.01" + at);
    // What a light does not give is its named light's, else the profile's own.
    check(make_light_adaptation(bundle, TriLight{}, a, why) && a.on && a.identity && a.peak_nm[0] == peak[0],
          "a light with nothing given is the profile's" + at);
    TriLight red_only;
    check(parses("r_nm=660", red_only) && make_light_adaptation(bundle, red_only, a, why) && !a.identity &&
              a.peak_nm[0] == 660 && a.peak_nm[1] == peak[1] && a.peak_nm[2] == peak[2] &&
              std::fabs(a.c[4] - 1.0) < 0.02 && std::fabs(a.c[8] - 1.0) < 0.02 && a.c[0] < 0.8,
          "red alone leaves green and blue the profile's" + at);
    TriLight named;
    check(parses("light=scanlight,r_nm=660", named) && make_light_adaptation(bundle, named, a, why) &&
              a.peak_nm[0] == 660 && a.peak_nm[1] == 525 && a.peak_nm[2] == 450,
          "a named light with one peak of its own" + at);
    TriLight coolscan;
    check(parses("light=coolscan", coolscan) && make_light_adaptation(bundle, coolscan, a, why) && a.on &&
              !a.identity && a.peak_nm[0] == 650 && a.peak_nm[1] == 540 && a.peak_nm[2] == 450 &&
              a.c[0] > 0.70 && a.c[0] < 0.90 && std::fabs(a.c[4] - 1.0) < 0.15 && std::fabs(a.c[8] - 1.0) < 0.15,
          "coolscan adaptation matrix" + at);
    TriLight coolscan_override;
    check(parses("light=coolscan,r_nm=645", coolscan_override) &&
              make_light_adaptation(bundle, coolscan_override, a, why) &&
              a.peak_nm[0] == 645 && a.peak_nm[1] == 540 && a.peak_nm[2] == 450,
          "coolscan with overridden red peak" + at);
    TriLight crossed;
    check(parses("r_nm=500", crossed) && !make_light_adaptation(bundle, crossed, a, why) &&
              why.find("shorter than the one before") != std::string::npos && !a.on,
          "peaks out of order are refused: " + why + at);

    // 3. A 665, 525, 450 nm light.
    TriLight scanlight;
    check(parses("light=scanlight", scanlight), "scanlight");
    check(make_light_adaptation(bundle, scanlight, a, why) && a.on && !a.identity, "the scanlight: " + why + at);
    check(a.c[0] > 0.55 && a.c[0] < 0.75,
          "the red density is 0.55 to 0.75 of the scan's: " + std::to_string(a.c[0]) + at);
    check(std::fabs(a.c[4] - 1.0) < 0.2 && std::fabs(a.c[8] - 1.0) < 0.2, "green and blue within 0.2 of 1" + at);
    for (int k = 0; k < 9; ++k) {
      if (k % 4 != 0) check(std::fabs(a.c[k]) < 0.15, "an entry off the diagonal below 0.15" + at);
    }
    for (int c = 0; c < 3; ++c) check(a.fwhm_nm[c] == a.profile_fwhm_nm[c], "the widths are the profile's" + at);
    // The film model's own colours under the light: its LEDs as modelled, and as Gaussians of the same peaks and
    // widths.
    std::vector<double> scan_led[3], gauss_led[3];
    for (int c = 0; c < 3; ++c) {
      scan_led[c] = moved_led(led[c], peak[c], fwhm[c], a.peak_nm[c], a.fwhm_nm[c]);
      gauss_led[c] = gaussian_led(a.peak_nm[c], a.fwhm_nm[c]);
    }
    double worst = 0.0, worst_plain = 0.0, worst_gauss = 0.0;
    for (size_t i = 0; i < bundle.film_model.log_exposure.size(); ++i) {
      if (bundle.film_model.log_exposure[i] < -1.5 || bundle.film_model.log_exposure[i] > 1.0) continue;
      for (int v = 0; v < 8; ++v) {
        double amount[3], d_profile[3], d_scan[3], d_gauss[3];
        for (int c = 0; c < 3; ++c) amount[c] = bundle.film_model.neutral[c][i] * ((v >> c) & 1 ? 1.3 : 0.75);
        led_density(bundle.film_model, led, amount, d_profile);
        led_density(bundle.film_model, scan_led, amount, d_scan);
        led_density(bundle.film_model, gauss_led, amount, d_gauss);
        for (int c = 0; c < 3; ++c) {
          const double predicted = a.c[c * 3] * d_scan[0] + a.c[c * 3 + 1] * d_scan[1] + a.c[c * 3 + 2] * d_scan[2];
          worst = std::max(worst, std::fabs(predicted - d_profile[c]));
          worst_gauss = std::max(worst_gauss, std::fabs(a.c[c * 3] * d_gauss[0] + a.c[c * 3 + 1] * d_gauss[1] +
                                                        a.c[c * 3 + 2] * d_gauss[2] - d_profile[c]));
          worst_plain = std::max(worst_plain, std::fabs(d_scan[c] - d_profile[c]));
        }
      }
    }
    check(worst < 0.03, "the adapted densities are the profile light's within 0.03: " + std::to_string(worst) + at);
    check(worst_gauss < 0.1,
          "Gaussian LEDs of the same peaks and widths within 0.1: " + std::to_string(worst_gauss) + at);
    printf("%s: scanlight red %.4f; worst density error %.4f (as modelled), %.4f (Gaussian LEDs), %.4f (not converted)\n",
           dir, a.c[0], worst, worst_gauss, worst_plain);
    check(worst_plain > 0.3, "the scan's own densities miss by more than 0.3: " + std::to_string(worst_plain) + at);
    // Wider LEDs are another light.
    TriLight wide;
    check(parses("light=scanlight,r_width=40,g_width=60,b_width=40", wide), "a wide light");
    LightAdaptation b;
    check(make_light_adaptation(bundle, wide, b, why) && b.fwhm_nm[0] == 40 && b.c[0] != a.c[0],
          "its widths count" + at);
    // A red LED past the film model's data says so.
    TriLight far;
    check(parses("r_nm=715,g_nm=525,b_nm=450", far), "a far red light");
    LightAdaptation f;
    const bool made = make_light_adaptation(bundle, far, f, why);
    check(!made || f.note.find("beyond the film model's measured data") != std::string::npos,
          "a red LED beyond the film's data is noted or refused" + at);
  }

  // 4. The pixels.
  {
    const double identity[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    const double c[9] = {0.65, 0.07, 0.004, 0.007, 0.93, 0.03, 0.008, 0.067, 0.89};
    const double white = 16000.0;
    uint16_t same[8] = {0, 1, 65535, 7, 1200, 800, 300, 9};
    uint16_t before[8];
    for (int k = 0; k < 8; ++k) before[k] = same[k];
    adapt_light_pixels(identity, nullptr, same, 2, 4, white);
    bool kept = true;
    for (int k = 0; k < 8; ++k) kept = kept && same[k] == before[k];
    check(kept, "the identity leaves the pixels (and the fourth sample)");

    uint16_t px[12] = {4000, 2000, 800, 111, 2000, 1000, 400, 222, 16000, 16000, 16000, 333};
    adapt_light_pixels(c, nullptr, px, 3, 4, white);
    check(px[3] == 111 && px[7] == 222 && px[11] == 333, "the fourth sample stays");
    check(px[8] == 16000 && px[9] == 16000 && px[10] == 16000, "the clip stays the clip");
    // Half the light in every channel: each adapted channel falls by 0.5^(its row's sum).
    for (int ch = 0; ch < 3; ++ch) {
      const double want = std::pow(0.5, c[ch * 3] + c[ch * 3 + 1] + c[ch * 3 + 2]);
      check(std::fabs((double)px[4 + ch] / px[ch] - want) < 0.003, "half the light: channel " + std::to_string(ch));
    }
    const double in[3] = {4000, 2000, 800};
    double out[3];
    adapt_light_rgb(c, white, in, out);
    for (int ch = 0; ch < 3; ++ch) {
      check(std::fabs(out[ch] - px[ch]) <= 0.51, "the double form agrees: channel " + std::to_string(ch));
      double want = white;
      for (int k = 0; k < 3; ++k) want *= std::pow(in[k] / white, c[ch * 3 + k]);
      check(std::fabs(out[ch] - want) < 1e-6, "the double form is the product of powers");
    }
    // Black stays black, and nothing is not finite.
    uint16_t dark[3] = {0, 0, 0};
    adapt_light_pixels(c, nullptr, dark, 1, 3, white);
    check(dark[0] <= 2 && dark[1] <= 1 && dark[2] <= 1, "black stays black");

    // With a crosstalk correction x: the corrected colour is adapted, and taken back through inv(x).
    const double x[9] = {1.014, -0.082, -0.027, -0.186, 1.162, -0.519, 0.035, -0.324, 1.146};
    uint16_t mixed[3] = {4100, 2600, 1500};
    const double corrected[3] = {x[0] * 4100 + x[1] * 2600 + x[2] * 1500, x[3] * 4100 + x[4] * 2600 + x[5] * 1500,
                                 x[6] * 4100 + x[7] * 2600 + x[8] * 1500};
    double adapted[3];
    adapt_light_rgb(c, white, corrected, adapted);
    adapt_light_pixels(c, x, mixed, 1, 3, white);
    for (int ch = 0; ch < 3; ++ch) {
      const double back = x[ch * 3] * mixed[0] + x[ch * 3 + 1] * mixed[1] + x[ch * 3 + 2] * mixed[2];
      check(std::fabs(back - adapted[ch]) < 2.5, "through the crosstalk correction: channel " + std::to_string(ch));
    }
    uint16_t through[3] = {4100, 2600, 1500};
    adapt_light_pixels(identity, x, through, 1, 3, white);
    check(std::abs(through[0] - 4100) <= 1 && std::abs(through[1] - 2600) <= 1 && std::abs(through[2] - 1500) <= 1,
          "the identity through a crosstalk correction returns the pixel");
  }

  // 5. Bundles that give none.
  {
    TriLight scanlight;
    parses("light=scanlight", scanlight);
    LightAdaptation a;
    std::string why;
    ProfileBundle bundle;
    load_profile_bundle("profiles/Portra400-A7R4-TriLED", bundle);
    ProfileBundle no_film = bundle;
    no_film.film_model = FilmModel{};
    check(!make_light_adaptation(no_film, scanlight, a, why) && why.find("film_model") != std::string::npos && !a.on,
          "no film model: " + why);
    ProfileBundle no_light = bundle;
    no_light.light_source_json = "{\"name\":\"x\"}";
    check(!make_light_adaptation(no_light, scanlight, a, why) && why.find("led_spectra") != std::string::npos,
          "no LED spectra: " + why);
    no_light.light_source_json = "";
    check(!make_light_adaptation(no_light, scanlight, a, why) && why.find("led_spectra") != std::string::npos,
          "no light record: " + why);
    no_light.light_source_json = "{\"led_spectra\":{\"red\":[1,2],\"green\":[],\"blue\":7}}";
    check(!make_light_adaptation(no_light, scanlight, a, why) && why.find("led_spectra.red") != std::string::npos,
          "short LED spectra: " + why);
    ProfileBundle white;
    load_profile_bundle("profiles/Portra400-A7R4-D65", white);
    check(!make_light_adaptation(white, scanlight, a, why) && !why.empty(), "a white-light bundle: " + why);
  }

  if (failures) {
    fprintf(stderr, "%d assertion(s) failed\n", failures);
    return 1;
  }
  printf("all assertions passed\n");
  return 0;
}
