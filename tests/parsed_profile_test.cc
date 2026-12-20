// negicc #542: a ParsedFilmProfile's data describes its own tables after every assignment, so a profile left by a move
// or by a failed copy is never read through pointers into another profile's tables, or through a has_profile with no
// tables. Built with AddressSanitizer and UBSan; the profiles are made here (no profile files, no library):
//   1. a moved-from profile, by move construction and by move assignment, is the empty profile: has_profile 0, every
//      table size and pointer 0, its tables empty; apply_profile passes a value through it unchanged. Before the fix
//      has_profile stayed 1 with the sizes and null pointers, and apply_profile scaled the value by kPcsScale;
//   2. a copy assignment whose allocation fails (std::bad_alloc from the clut's copy, forced by this test's operator
//      new) leaves the target as it was: its data points at its own tables and it renders as before, the source
//      deleted. Before the fix data pointed into the source, and the render read freed memory (ASan stops the test).
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <utility>
#include "negicc.h"

using namespace negicc;

// Every allocation of at least g_fail_from bytes throws std::bad_alloc while g_fail_from is non-zero (check 2).
static std::size_t g_fail_from = 0;
void* operator new(std::size_t n) {
  if (g_fail_from && n >= g_fail_from) throw std::bad_alloc();
  if (void* p = std::malloc(n ? n : 1)) return p;
  throw std::bad_alloc();
}
// GCC 11 and later warn that this delete does not match its new, which is std::malloc. GCC's alone: clang's warning
// of that name checks delete expressions, and a clang without it warns of the pragma.
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 11
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmismatched-new-delete"
#endif
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 11
#pragma GCC diagnostic pop
#endif

// A profile with tables of its own: n-entry curves (a power t^g, g per channel) and a dim^3 clut.
static ParsedFilmProfile make_profile(int n, int dim, float g) {
  ParsedFilmProfile p;
  p.data = ::ProfileData{};
  p.data.has_profile = 1;
  for (int c = 0; c < 3; ++c) {
    p.in_trc[c].resize(n);
    p.out_trc[c].resize(n);
    for (int i = 0; i < n; ++i) {
      const float t = (float)i / (n - 1);
      p.in_trc[c][i] = std::pow(t, g + 0.1f * c);
      p.out_trc[c][i] = std::sqrt(t);
    }
    p.data.in_trc_size[c] = n;
    p.data.out_trc_size[c] = n;
    p.data.clut_dim[c] = dim;
    p.data.matrix[c * 4] = 1.0f;
  }
  p.data.has_matrix = 1;
  p.clut.resize((size_t)dim * dim * dim * 3);
  for (size_t i = 0; i < p.clut.size(); ++i) p.clut[i] = (float)((i * 7919) % 1000) / 1000.0f;
  p.rebind_pointers();
  return p;
}

static negicc::Rgb render(const ParsedFilmProfile& p) {
  return negicc::apply_profile(p.data, negicc::Rgb{0.31f, 0.47f, 0.62f});
}

static bool same(negicc::Rgb a, negicc::Rgb b) { return a.r == b.r && a.g == b.g && a.b == b.b; }

// The empty profile: has_profile 0, every size and pointer 0, no tables; a value passes through unchanged.
static bool is_empty(const ParsedFilmProfile& p) {
  const ::ProfileData& d = p.data;
  bool ok = d.has_profile == 0 && d.has_matrix == 0 && d.clut == nullptr && p.clut.empty();
  for (int c = 0; c < 3; ++c)
    ok = ok && d.in_trc[c] == nullptr && d.out_trc[c] == nullptr && d.in_trc_size[c] == 0 &&
         d.out_trc_size[c] == 0 && d.clut_dim[c] == 0 && p.in_trc[c].empty() && p.out_trc[c].empty();
  return ok && same(render(p), negicc::Rgb{0.31f, 0.47f, 0.62f});
}

// data points at the profile's own tables.
static bool owns(const ParsedFilmProfile& p) {
  bool ok = p.data.clut == (p.clut.empty() ? nullptr : p.clut.data());
  for (int c = 0; c < 3; ++c)
    ok = ok && p.data.in_trc[c] == p.in_trc[c].data() && p.data.out_trc[c] == p.out_trc[c].data();
  return ok;
}

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);   // every line out before a sanitizer stops the test
  int fails = 0;
  auto check = [&](bool ok, const char* what) {
    std::printf("%s: %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++fails;
  };

  // 1. Moved-from profiles.
  {
    ParsedFilmProfile src = make_profile(4096, 17, 0.8f);
    const negicc::Rgb want = render(src);
    ParsedFilmProfile dst;
    dst = std::move(src);
    const negicc::Rgb v = render(src);
    std::printf("moved-from by assignment: has_profile %d, in_trc_size %d, clut_dim %d, px %.5f %.5f %.5f\n",
                src.data.has_profile, src.data.in_trc_size[0], src.data.clut_dim[0], v.r, v.g, v.b);
    check(is_empty(src), "1a move assignment: the source is the empty profile");
    check(owns(dst) && same(render(dst), want), "1b move assignment: the target is the source's profile");
    ParsedFilmProfile src2 = make_profile(4096, 17, 0.8f);
    ParsedFilmProfile dst2(std::move(src2));
    check(is_empty(src2), "1c move construction: the source is the empty profile");
    check(owns(dst2) && same(render(dst2), want), "1d move construction: the target is the source's profile");
    src = dst2;   // a moved-from profile takes a new value as any other
    check(owns(src) && same(render(src), want), "1e a moved-from profile assigned again");
  }

  // 2. A copy assignment that throws.
  {
    ParsedFilmProfile dst = make_profile(4096, 17, 0.8f);   // a clut of 17^3 x 3 floats, 59 KB
    const negicc::Rgb want = render(dst);
    auto* src = new ParsedFilmProfile(make_profile(4096, 45, 1.2f));   // 45^3 x 3 floats, 1.1 MB
    bool threw = false;
    g_fail_from = (size_t)512 * 1024;   // the source's clut cannot be copied; its curves (16 KB each) can
    try {
      dst = *src;
    } catch (const std::bad_alloc&) {
      threw = true;
    }
    g_fail_from = 0;
    check(threw, "2a the copy's allocation failed");
    check(owns(dst), "2b after the failed copy the target's data points at its own tables");
    delete src;
    const negicc::Rgb r = render(dst);   // before the fix: a read of the deleted source's tables
    check(same(r, want), "2c after the failed copy the target renders as before");
    auto* src3 = new ParsedFilmProfile(make_profile(4096, 45, 1.2f));
    const negicc::Rgb want3 = render(*src3);
    dst = *src3;   // and a copy assignment that succeeds
    delete src3;
    check(owns(dst) && same(render(dst), want3), "2d a copy assignment that succeeds");
  }

  std::printf(fails ? "parsed_profile_test: FAILED\n" : "parsed_profile_test: all assertions passed.\n");
  return fails ? 1 : 0;
}
