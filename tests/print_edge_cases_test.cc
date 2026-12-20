// negicc #544: two edge cases of the print (print_icc.cc).
//
// 1. PrintContinuum::trc_entries_at gives the two entries k, k + 1 of each input curve that trc_at gives. Its fast path
//    computes only those two when every entry is already its running maximum: the grey balance column rising and
//    Paper_c falling, and, since alpha is (column - A) (1 + tilt), 1 + tilt not below 0. Before the fix the tilt was not
//    checked: with a tilt below -1 the entries fall from the first, the running maximum is the first entry, and the
//    fast path gave the entries themselves. The bundle loader takes any finite tilt. Checked on a synthetic continuum
//    and on the Portra Endura print of the RGB LED Portra 400 bundle with its brackets' tilts set below -1, against
//    trc_at at every 7th k; tilts of -1 and above must agree before and after the fix.
//
// 2. print_profile that fails leaves its out as it was. Before the fix it emptied out and filled part of it before the
//    checks that follow (a bracket missing for the middle target or another target): a reused PrintProfile kept the new
//    id with no grey balance curve, whose a_lo() reads past an empty vector. A print made first, then a failing call
//    into it on a bundle without its brackets, and on one without a non-middle target's bracket: out equals the first
//    print field by field.
#include "negicc.h"

#include <array>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace negicc;

// The tree's profile bundles, from its root (where make test runs the test).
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

// trc_entries_at against trc_at at A a with gains (1, 1, 1) and (1, 0.9, 1.1): the number of entries that differ.
static int entries_differ(const PrintContinuum& pc, double a) {
  int n = 0;
  const double gain_sets[2][3] = {{1.0, 1.0, 1.0}, {1.0, 0.9, 1.1}};
  for (const auto& gains : gain_sets) {
    std::vector<float> trc[3];
    pc.trc_at(a, gains, trc);
    for (int kk = 0; kk + 1 < kPrintIccPoints; kk += 7) {
      const int k[3] = {kk, kk, kk};
      float e[3][2];
      pc.trc_entries_at(a, gains, k, e);
      for (int c = 0; c < 3; ++c)
        for (int j = 0; j < 2; ++j) n += e[c][j] != trc[c][kk + j];
    }
  }
  return n;
}

static void synthetic_continuum() {
  PrintContinuum pc;
  pc.g.present = true;
  pc.g.start = -1.0;
  pc.g.step = 0.01;
  for (int c = 0; c < 3; ++c) {
    pc.g.apd[c].resize(400);
    for (int i = 0; i < 400; ++i) pc.g.apd[c][i] = -1.0 + 0.01 * i;   // rising
    pc.paper[c].resize(kPaperAlphaPoints);
    for (int i = 0; i < kPaperAlphaPoints; ++i) pc.paper[c][i] = 1.0 - (double)i / (kPaperAlphaPoints - 1);   // falling
  }
  pc.n0 = 0.5;
  for (double tilt : {0.3, 0.0, -0.5, -1.0, -1.5, -3.0}) {
    pc.a_mid.assign(1, 0.5);
    pc.tilt.assign(1, std::array<double, 3>{tilt, tilt, tilt});
    const int n = entries_differ(pc, 0.5);
    std::printf("synthetic continuum, tilt %+.1f: %d entries differ from trc_at\n", tilt, n);
    check(n == 0, "synthetic continuum, tilt " + std::to_string(tilt) + ": trc_entries_at differs from trc_at");
  }
}

static bool make_print(const ProfileBundle& bundle, PrintProfile& out) {
  PrintChoice pick;
  pick.material = "kodak_portra_endura";
  std::string err;
  if (!print_profile(bundle, pick, out, err)) {
    std::printf("FAIL print_profile on the bundle: %s\n", err.c_str());
    g_fail = 1;
    return false;
  }
  return true;
}

static void bundle_continuum(const PrintProfile& print) {
  PrintContinuum pc = print.continuum;
  const double a = pc.a_mid[pc.a_mid.size() / 2];
  {
    const int n = entries_differ(pc, a);
    std::printf("Portra Endura on Portra 400 RGB LED, its own tilts: %d entries differ from trc_at\n", n);
    check(n == 0, "the bundle's own tilts: trc_entries_at differs from trc_at");
  }
  for (std::array<double, 3>& t : pc.tilt) t = {-1.5, -1.2, -2.0};
  const int n = entries_differ(pc, a);
  std::printf("Portra Endura on Portra 400 RGB LED, tilts -1.5 -1.2 -2.0: %d entries differ from trc_at\n", n);
  check(n == 0, "tilts below -1: trc_entries_at differs from trc_at");
}

static bool same_curves(const std::vector<double> (&a)[3], const std::vector<double> (&b)[3]) {
  return a[0] == b[0] && a[1] == b[1] && a[2] == b[2];
}

static void failure_keeps_out(const PrintProfile& first, const std::string& name, const ProfileBundle& broken) {
  PrintProfile out = first;
  PrintChoice pick;
  pick.material = "kodak_portra_endura";
  std::string err;
  const bool ok = print_profile(broken, pick, out, err);
  std::printf("%s: print_profile %s (%s)\n", name.c_str(), ok ? "passed" : "failed", err.c_str());
  check(!ok, name + ": print_profile passed");
  check(!err.empty(), name + ": no reason given");
  check(out.id == first.id && out.name == first.name, name + ": id or name changed");
  check(out.icc == first.icc, name + ": icc changed");
  check(out.computed_from == first.computed_from && out.value == first.value && out.settings == first.settings,
        name + ": computed_from, value or settings changed");
  check(out.paper_xyz[0] == first.paper_xyz[0] && out.paper_xyz[1] == first.paper_xyz[1] &&
            out.paper_xyz[2] == first.paper_xyz[2],
        name + ": paper_xyz changed");
  check(out.continuum.a_mid == first.continuum.a_mid && out.continuum.tilt == first.continuum.tilt,
        name + ": the continuum's brackets changed");
  check(same_curves(out.continuum.g.apd, first.continuum.g.apd) && out.continuum.paper == first.continuum.paper &&
            out.continuum.n0 == first.continuum.n0,
        name + ": the continuum's curves changed");
  check(out.prof.clut == first.prof.clut, name + ": the profile's table changed");
  check(out.neutral == first.neutral, name + ": the grey correction changed");
  check(!out.continuum.g.apd[1].empty() && out.continuum.a_lo() == first.continuum.a_lo(),
        name + ": the continuum's range is gone");
}

int main() {
  synthetic_continuum();
  ProfileBundle bundle;
  if (!load_bundle_arg(std::string(NEGICC_TEST_PROFILES) + "/Portra400-A7R4-TriLED", bundle)) {
    std::printf("FAIL the RGB LED Portra 400 bundle did not load\n");
    return 1;
  }
  PrintProfile first;
  if (!make_print(bundle, first)) return 1;
  bundle_continuum(first);

  ProfileBundle no_brackets = bundle;
  no_brackets.density_brackets.clear();   // fails at the middle target's bracket
  failure_keeps_out(first, "no brackets", no_brackets);

  if (bundle.targets.size() > 1) {   // fails at the first target's bracket, after the table and its ICC
    ProfileBundle no_first = bundle;
    const std::string drop = bundle.targets.front().name;
    for (size_t i = 0; i < no_first.density_brackets.size(); ++i)
      if (no_first.density_brackets[i].name == drop) {
        no_first.density_brackets.erase(no_first.density_brackets.begin() + (long)i);
        break;
      }
    failure_keeps_out(first, "no bracket for the first target", no_first);
  } else {
    check(false, "the bundle has one target: the non-middle case is not run");
  }
  std::printf(g_fail ? "print_edge_cases_test: FAIL\n" : "print_edge_cases_test: PASS\n");
  return g_fail;
}
