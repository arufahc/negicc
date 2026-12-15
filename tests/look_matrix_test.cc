// negicc #520: the print matrix of the looks that mimic the SP-3000 look (table_print_matrices). On an RGB LED
// (camera_raw_rgb) bundle it is diag(1 / psi) M^-1, as before: no matrix mixes the channels. On a white-light
// (rec2020_linear) bundle it is the print matrix of kodak_portra_endura with each row scaled so that P M psi = 1:
// the look reads the printing density that paper reads, and the white-light channels' dye mixing is undone. Before the
// fix the white-light matrix was diag(1 / psi) M^-1 too, so P M had no off-diagonal entry and this test fails there.
//
// Every density measure the look has a print matrix for is checked (APD, Status M, RP 180), each with its own density
// matrix M_k: on RGB LED P_k = diag(1 / psi) M_k^-1, on white light P_k is Endura's print matrix for that measure with
// its rows scaled as for APD; on both P_k M_k psi = 1, with psi = M_apd^-1 (1, 1, 1). A number that is not finite
// fails every check: each comparison is written so that NaN fails it, and a largest difference keeps a NaN it meets.
//
// negicc #543, on a white-light bundle: a look's matrices are all finite or absent (a measure
// whose scaled matrix overflows has none, and says why); a look loaded for a bundle moved from does not stop the
// process; and a copy (constructed or assigned) of a bundle whose density matrix was changed after the copy gets the
// matrices of its own density matrices, not those its source's look computed. Each case runs in a child process, so
// one that stops the process is a failure of that case. Before the fix the first wrote inf into the matrix, the second
// stopped on a null pointer (and, with only that checked, on the moved-out film model's spectra, read for 401
// samples), and the third gave the source's matrices.
#include "negicc.h"

#include <sys/wait.h>
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <functional>
#include <initializer_list>
#include <utility>

using namespace negicc;

// The tree's profile bundles, from its root (where make test runs the test).
#define NEGICC_TEST_PROFILES "profiles"

// options.cc's (sidecar.cc links it; nothing here calls it).
std::vector<std::string> result_args(const std::vector<std::string>& argv) { return argv; }

static void mul3(const double* a, const double* b, double* c) {
  for (int r = 0; r < 3; ++r)
    for (int k = 0; k < 3; ++k) c[r * 3 + k] = a[r * 3] * b[k] + a[r * 3 + 1] * b[3 + k] + a[r * 3 + 2] * b[6 + k];
}

// The larger of a and b, NaN if either is: std::max(a, NaN) is a, and would drop it.
static double max_nan(double a, double b) { return (std::isnan(a) || std::isnan(b)) ? NAN : (a > b ? a : b); }

static bool finite9(const double* m) {
  for (int i = 0; i < 9; ++i)
    if (!std::isfinite(m[i])) return false;
  return true;
}

static bool invert(const double* m, double* inv) {
  const double det = m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) +
                     m[2] * (m[3] * m[7] - m[4] * m[6]);
  if (!(std::fabs(det) > 0.0) || !std::isfinite(det)) return false;
  inv[0] = (m[4] * m[8] - m[5] * m[7]) / det;
  inv[1] = (m[2] * m[7] - m[1] * m[8]) / det;
  inv[2] = (m[1] * m[5] - m[2] * m[4]) / det;
  inv[3] = (m[5] * m[6] - m[3] * m[8]) / det;
  inv[4] = (m[0] * m[8] - m[2] * m[6]) / det;
  inv[5] = (m[2] * m[3] - m[0] * m[5]) / det;
  inv[6] = (m[3] * m[7] - m[4] * m[6]) / det;
  inv[7] = (m[1] * m[6] - m[0] * m[7]) / det;
  inv[8] = (m[0] * m[4] - m[1] * m[3]) / det;
  return true;
}

// Runs a case in a child process: its exit status, or a failure when the child stops on a signal.
static int in_child(const char* name, const std::function<int()>& body) {
  std::fflush(stdout);
  const pid_t pid = fork();
  if (pid == 0) {
    const int r = body();
    std::fflush(stdout);
    _exit(r);
  }
  int status = 0;
  waitpid(pid, &status, 0);
  if (WIFSIGNALED(status)) {
    std::printf("FAIL 543 %s: stopped on signal %d\n", name, WTERMSIG(status));
    return 1;
  }
  if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
    std::printf("FAIL 543 %s: exit status %d\n", name, WIFEXITED(status) ? WEXITSTATUS(status) : -1);
    return 1;
  }
  return 0;
}

static void set_film_to_measure(DensityMatrix& dm, const double f[9]) {
  for (int k = 0; k < 9; ++k) dm.film_to_measure[k] = f[k];
  mul3(dm.film_to_measure, dm.light_to_film, dm.m);
}

static int cases_543(const char* look) {
  const std::string path = std::string(NEGICC_TEST_PROFILES) + "/Portra400-A7R4-D65";
  int fail = 0;
  // An APD matrix 1e100 times the bundle's (each row of the paper's APD print matrix sums to about 1e-100, n about
  // 1e100) and a Status M matrix with entries of 1e300 in its inverse: every matrix finite, as the loader requires,
  // and the paper's Status M print matrix too (about 1e300), but n times it is not a double.
  fail |= in_child("overflow", [&] {
    ProfileBundle b;
    load_profile_bundle(path, b);
    double apd[9];
    for (int k = 0; k < 9; ++k) apd[k] = 1e100 * b.density_matrix[kDensityApd].film_to_measure[k];
    set_film_to_measure(b.density_matrix[kDensityApd], apd);
    const double sm[9] = {1e300, 0, 0, 0, 1e-300, 0, 0, 0, 1};
    set_film_to_measure(b.density_matrix[kDensityStatusM], sm);
    for (double& a : b.density_matrix[kDensityStatusM].light_density_factors) a = 1.0;
    for (int k = 0; k < kDensityMeasures; ++k)
      for (double v : b.density_matrix[k].m)
        if (!std::isfinite(v)) {
          std::printf("FAIL 543 overflow: the bundle's %s matrix is not finite, which a bundle file cannot give\n",
                      density_measure_key((DensityMeasure)k));
          return 1;
        }
    PrintMaterial m;
    std::string err;
    if (!load_print_material(PrintChoice{look, {}}, b, m, err)) {
      std::printf("FAIL 543 overflow: %s does not load: %s\n", look, err.c_str());
      return 1;
    }
    int f = 0;
    for (int k = 0; k < kDensityMeasures; ++k)
      for (const PrintMaterial::ToPrint& t : m.to_print[k])
        for (double v : t.m)
          if (!std::isfinite(v)) {
            std::printf("FAIL 543 overflow: %s's %s print matrix holds %g\n", look,
                        density_measure_key((DensityMeasure)k), v);
            f = 1;
            break;
          }
    if (!m.to_print[kDensityStatusM].empty() || m.no_print_matrix[kDensityStatusM].empty()) {
      std::printf("FAIL 543 overflow: %s has a Status M matrix or no reason for none\n", look);
      f = 1;
    } else {
      std::printf("543 overflow %s: no Status M matrix: %s\n", look, m.no_print_matrix[kDensityStatusM].c_str());
    }
    return f;
  });
  // A bundle moved from (and one moved over): a look and the paper loaded for it return, with or without matrices.
  fail |= in_child("moved from", [&] {
    ProfileBundle a, c;
    load_profile_bundle(path, a);
    load_profile_bundle(path, c);
    ProfileBundle b(std::move(a));
    ProfileBundle d;
    d = std::move(c);
    int f = 0;
    for (const ProfileBundle* x : {&a, &c}) {
      for (const char* id : {look, "kodak_portra_endura"}) {
        PrintMaterial m;
        std::string err;
        const bool ok = load_print_material(PrintChoice{id, {}}, *x, m, err);
        std::printf("543 moved from: %s %s\n", id, ok ? "loads" : ("refused: " + err).c_str());
      }
    }
    // The bundles moved to give what a fresh load gives.
    ProfileBundle fresh;
    load_profile_bundle(path, fresh);
    PrintMaterial want, got_b, got_d;
    std::string err;
    load_print_material(PrintChoice{look, {}}, fresh, want, err);
    load_print_material(PrintChoice{look, {}}, b, got_b, err);
    load_print_material(PrintChoice{look, {}}, d, got_d, err);
    for (const PrintMaterial* g : {&got_b, &got_d})
      for (int k = 0; k < kDensityMeasures; ++k)
        if (g->to_print[k].size() != want.to_print[k].size() ||
            (!want.to_print[k].empty() && g->to_print[k][0].m != want.to_print[k][0].m)) {
          std::printf("FAIL 543 moved from: the bundle moved to gives another %s matrix\n",
                      density_measure_key((DensityMeasure)k));
          f = 1;
        }
    return f;
  });
  // A copy (copy-constructed, and copy-assigned) changed after its source's look computed the matrices: each gets
  // those of its own density matrices, as a fresh bundle with the same change does, and the source still its own.
  for (const bool assigned : {false, true})
  fail |= in_child(assigned ? "copy-assigned changed" : "copy changed", [&] {
    ProfileBundle a;
    load_profile_bundle(path, a);
    ProfileBundle c;
    if (assigned) {
      load_profile_bundle(path, c);
      PrintMaterial used;
      std::string e;
      load_print_material(PrintChoice{look, {}}, c, used, e);   // c's own matrices computed, then assigned over
      c = a;
    } else {
      c = ProfileBundle(a);
    }
    PrintMaterial ma, mc, mf, ma2;
    std::string err;
    load_print_material(PrintChoice{look, {}}, a, ma, err);
    double apd[9];
    for (int k = 0; k < 9; ++k) apd[k] = 2.0 * c.density_matrix[kDensityApd].film_to_measure[k];
    set_film_to_measure(c.density_matrix[kDensityApd], apd);
    ProfileBundle fresh;
    load_profile_bundle(path, fresh);
    set_film_to_measure(fresh.density_matrix[kDensityApd], apd);
    load_print_material(PrintChoice{look, {}}, c, mc, err);
    load_print_material(PrintChoice{look, {}}, fresh, mf, err);
    load_print_material(PrintChoice{look, {}}, a, ma2, err);
    // Twice the APD matrix halves the paper's APD print matrix and doubles n: the APD matrix is the source's, the
    // others twice theirs.
    int f = 0;
    for (int k = 0; k < kDensityMeasures; ++k) {
      if (ma.to_print[k].empty() || mc.to_print[k].empty() || mf.to_print[k].empty() || ma2.to_print[k].empty()) {
        std::printf("FAIL 543 copy changed: no %s matrix\n", density_measure_key((DensityMeasure)k));
        f = 1;
        continue;
      }
      if (mc.to_print[k][0].m != mf.to_print[k][0].m ||
          (k != kDensityApd && mc.to_print[k][0].m == ma.to_print[k][0].m)) {
        std::printf("FAIL 543 copy changed: the copy's %s matrix is %s\n", density_measure_key((DensityMeasure)k),
                    mc.to_print[k][0].m == ma.to_print[k][0].m ? "its source's" : "not a fresh bundle's");
        f = 1;
      }
      if (ma2.to_print[k][0].m != ma.to_print[k][0].m) {
        std::printf("FAIL 543 copy changed: the source's %s matrix changed\n",
                    density_measure_key((DensityMeasure)k));
        f = 1;
      }
    }
    return f;
  });
  return fail;
}

int main() {
  int fail = 0;
  for (const char* look : {"sp3000_nega_standard", "sp3000_nega_soft"}) fail |= cases_543(look);
  const DensityMeasure measures[] = {kDensityApd, kDensityStatusM, kDensityRp180};
  for (const char* look : {"sp3000_nega_standard", "sp3000_nega_soft"}) {
    for (const char* key : {"Portra400-A7R4-TriLED", "Portra160-A7R4-TriLED", "Ektar100-A7R4-TriLED",
                            "Portra400-A7R4-D65", "Portra160-A7R4-D65", "Ektar100-A7R4-D65"}) {
      ProfileBundle b;
      load_profile_bundle(std::string(NEGICC_TEST_PROFILES) + "/" + key, b);
      std::string err;
      PrintMaterial m, paper;
      if (!load_print_material(PrintChoice{look, {}}, b, m, err) ||
          !load_print_material(PrintChoice{"kodak_portra_endura", {}}, b, paper, err)) {
        std::printf("FAIL %s on %s does not load: %s\n", look, key, err.c_str());
        fail = 1;
        continue;
      }
      const bool white = b.input_space == InputSpace::kRec2020Linear;
      // psi = M_apd^-1 (1, 1, 1), from the bundle's APD matrix.
      double inv_apd[9], psi[3];
      if (!b.density_matrix[kDensityApd].present || !invert(b.density_matrix[kDensityApd].m, inv_apd)) {
        std::printf("FAIL %s: no invertible APD matrix\n", key);
        fail = 1;
        continue;
      }
      for (int r = 0; r < 3; ++r) psi[r] = inv_apd[r * 3] + inv_apd[r * 3 + 1] + inv_apd[r * 3 + 2];
      for (DensityMeasure k : measures) {
        const char* kname = density_measure_key(k);
        if (!b.density_matrix[k].present) {
          std::printf("FAIL %s: no %s density matrix\n", key, kname);
          fail = 1;
          continue;
        }
        const double* M = b.density_matrix[k].m;
        const PrintMaterial::ToPrint* p = m.to_print_for(k, b.film_model.name);
        const PrintMaterial::ToPrint* q = paper.to_print_for(k, b.film_model.name);
        const PrintMaterial::ToPrint* q_apd = paper.to_print_for(kDensityApd, b.film_model.name);
        if (!p || !q || !q_apd) {
          std::printf("FAIL %s on %s: no %s print matrix (%s)\n", look, key, kname, m.no_print_matrix[k].c_str());
          fail = 1;
          continue;
        }
        if (!finite9(p->m.data())) {
          std::printf("FAIL %s on %s: the %s print matrix is not finite\n", look, key, kname);
          fail = 1;
          continue;
        }
        double pm[9];
        mul3(p->m.data(), M, pm);
        // P M's largest off-diagonal entry over its row's diagonal one; P M psi = 1 (a grey stays grey).
        double off = 0.0, grey = 0.0;
        for (int r = 0; r < 3; ++r) {
          for (int c = 0; c < 3; ++c)
            if (c != r) off = max_nan(off, std::fabs(pm[r * 3 + c] / pm[r * 3 + r]));
          grey = max_nan(grey, std::fabs(pm[r * 3] * psi[0] + pm[r * 3 + 1] * psi[1] + pm[r * 3 + 2] * psi[2] - 1.0));
        }
        if (!(grey <= 1e-12)) {
          std::printf("FAIL %s on %s (%s): P M psi differs from 1 by %.3g (a grey would not stay grey)\n", look, key,
                      kname, grey);
          fail = 1;
        }
        if (k == kDensityApd) {
          // M_apd psi = 1, so P's rows sum to 1.
          for (int r = 0; r < 3; ++r) {
            const double row = p->m[r * 3] + p->m[r * 3 + 1] + p->m[r * 3 + 2];
            if (!(std::fabs(row - 1.0) <= 1e-12)) {
              std::printf("FAIL %s on %s: row %d of P sums to %.15g, not 1 (a grey would not stay grey)\n", look,
                          key, r, row);
              fail = 1;
            }
          }
        }
        if (!white) {
          // diag(1 / psi) M^-1: P M is diagonal.
          if (!(off <= 1e-12)) {
            std::printf("FAIL %s on %s (RGB LED, %s): P M mixes the channels (largest off-diagonal ratio %.3g)\n", look,
                        key, kname, off);
            fail = 1;
          }
        } else {
          // Endura's matrix for the measure, each row scaled by n_r = 1 / (the row sum of Endura's APD matrix).
          double worst = 0.0;
          for (int r = 0; r < 3; ++r) {
            const double n = 1.0 / (q_apd->m[r * 3] + q_apd->m[r * 3 + 1] + q_apd->m[r * 3 + 2]);
            for (int c = 0; c < 3; ++c) worst = max_nan(worst, std::fabs(p->m[r * 3 + c] - n * q->m[r * 3 + c]));
          }
          if (!(worst <= 1e-12) || !(off >= 0.1)) {
            std::printf("FAIL %s on %s (white light, %s): P is not the Endura matrix scaled per row (largest "
                        "difference %.3g) or does not undo the dye mixing (largest off-diagonal ratio of P M %.3g)\n",
                        look, key, kname, worst, off);
            fail = 1;
          }
        }
      }
    }
  }
  if (!fail) std::printf("look_matrix_test: all assertions passed.\n");
  return fail;
}
