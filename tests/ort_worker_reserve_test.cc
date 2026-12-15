// negicc #336: an ONNX Runtime session's worker threads are reserved before the session is created. When they cannot
// all start, the library throws std::runtime_error: no hang (ONNX Runtime 1.30 waits forever on its other workers when
// one fails to start) and no exit. The process is left as it was, so a session with fewer threads then works.
//
// The threads are made large (pthread_setattr_default_np) and the address space is limited so that one worker fits
// and two do not: a session of the machine's thread count cannot reserve its workers, one of two threads can.
// Built without the sanitizers, whose shadow memory does not fit an address-space limit.
//
//   ort_worker_reserve_test [adapter.onnx]   (default: models/dinov3-small_portra400/adapter.onnx)

#include "negicc.h"

#include <pthread.h>
#include <sys/resource.h>
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace negicc;

#define CHECK(cond, ...)                                                       \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);                \
      std::fprintf(stderr, __VA_ARGS__);                                       \
      std::fprintf(stderr, "\n");                                              \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

static size_t mapped_bytes() {
  long pages = 0;
  std::ifstream("/proc/self/statm") >> pages;
  return (size_t)pages * (size_t)sysconf(_SC_PAGESIZE);
}

int main(int argc, char** argv) {
  const std::string path = argc > 1 ? argv[1] : std::string("models/dinov3-small_portra400/adapter.onnx");
  std::ifstream in(path, std::ios::binary);
  CHECK(in, "cannot read %s", path.c_str());
  const std::vector<char> onnx((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  const int hw = (int)std::thread::hardware_concurrency();
  if (hw < 3) {
    std::printf("ort_worker_reserve_test: skipped (%d hardware threads; the test needs a session of 3 or more)\n", hw);
    return 0;
  }

  // One session of one thread (no workers) first: what a session itself maps, measured.
  const size_t before_first = mapped_bytes();
  auto first = make_ort_adapter(onnx.data(), onnx.size(), 1);
  const size_t session = mapped_bytes() - before_first;

  // Threads so large that, beyond room for a second session, the limit leaves room for one worker and a quarter of
  // another (for the worker's own allocations: a malloc arena reserves 64 MB), not for two: at least four sessions'
  // size, and at least 256 MB so that the quarter holds an arena.
  const size_t stack = 4 * session > (256u << 20) ? 4 * session : (256u << 20);
  pthread_attr_t attr;
  CHECK(pthread_attr_init(&attr) == 0 && pthread_attr_setstacksize(&attr, stack) == 0 &&
            pthread_setattr_default_np(&attr) == 0,
        "cannot set the default thread stack");
  const size_t limit = mapped_bytes() + session + stack + stack / 4;
  const rlimit as = {(rlim_t)limit, (rlim_t)limit};
  CHECK(setrlimit(RLIMIT_AS, &as) == 0, "cannot limit the address space");

  bool threw = false;
  try {
    auto all = make_ort_adapter(onnx.data(), onnx.size(), hw);
  } catch (const std::runtime_error& e) {
    threw = true;
    CHECK(std::string(e.what()).find("cannot start the") != std::string::npos, "unexpected message: %s", e.what());
    std::printf("ort_worker_reserve_test: %d threads refused: %s\n", hw, e.what());
  }
  CHECK(threw, "a session of %d threads was created where only one worker fits", hw);

  // The same process, the same limit: two threads (one worker) work, and the session runs.
  auto two = make_ort_adapter(onnx.data(), onnx.size(), 2);
  const int patches = 4;
  std::vector<float> tokens((size_t)patches * 768, 0.1f), mu((size_t)patches * 3), sigma((size_t)patches * 3);
  two->run(tokens.data(), patches, mu.data(), sigma.data());
  for (size_t i = 0; i < mu.size(); ++i) CHECK(std::isfinite(mu[i]) && std::isfinite(sigma[i]), "output %zu not finite", i);
  std::printf("ort_worker_reserve_test: a 2-thread session then ran; all assertions passed.\n");
  return 0;
}
