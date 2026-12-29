// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program.  If not, see <https://www.gnu.org/licenses/>.

// What every part shares: the program's thread count, the Akima interpolant, neg_process's messages, and the error a
// failed step on a CUDA device throws with whether a device runs this build's kernels (negicc.h includes it).

#ifndef NEGICC_COMMON_H
#define NEGICC_COMMON_H

#include <stdarg.h>
#include <stdio.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace negicc {

// -----------------------------------------------------------------------------------------------------------------
// The program's thread count when none is given: the smaller of kDefaultThreadCap and the physical cores this process
// may run on.
//
// OpenMP's own default is one thread per hardware thread. On a machine with many cores that takes all of them for a
// small gain, and with two hardware threads per core it is slower than one per core (AGENTS.md, "Parallel Regions").
// Every region takes the same count, so the default is set once for the program.
//
// kDefaultThreadCap is the owner's number, chosen from this measurement on a 192-thread machine (96 cores): six
// frames, medians of three runs, the whole conversion's time and the CPU seconds it used:
//    8 threads  12.1 s   57 CPU s
//   16 threads  10.3 s   62 CPU s
//   32 threads   9.1 s   73 CPU s
//   96 threads   7.7 s  155 CPU s
// A machine with fewer cores runs one thread per core (a Jetson Orin Nano: 6).
//
// default_thread_count() counts the physical cores among the CPUs the process may run on (its affinity mask, from the
// kernel's topology; where that cannot be read, OpenMP's count of available CPUs) and returns the smaller of that and
// the cap.
// apply_default_thread_count() sets it as the OpenMP thread count unless OMP_NUM_THREADS is set, and returns the count
// in effect. A program calls it once, before its first parallel region.
// -----------------------------------------------------------------------------------------------------------------
inline constexpr int kDefaultThreadCap = 16;
int default_thread_count();
int apply_default_thread_count();

// ====================================================================================================================
// Interpolation
// ====================================================================================================================

// The Akima interpolant of the points (x, y) at each of at, as scipy.interpolate.Akima1DInterpolator computes it
// (method "akima", no extrapolation): spektrafilm reads its filters' transmission this way, and the print's TH-KG3 lamp
// is read so from spektrafilm's Schott KG3 table. x strictly increasing; a point outside [x0, x(n-1)], or fewer than two
// points, gives NaN there.
inline std::vector<double> akima_interpolate(const std::vector<double>& x, const std::vector<double>& y,
                                             const std::vector<double>& at) {
  const size_t n = x.size();
  std::vector<double> out(at.size(), NAN);
  if (n < 2 || y.size() != n) return out;
  // The slopes at the breakpoints, t; with two points the line between them.
  std::vector<double> t(n);
  if (n == 2) {
    t[0] = t[1] = (y[1] - y[0]) / (x[1] - x[0]);
  } else {
    // m: the segments' slopes, with two more at each end extrapolated linearly (m[2 .. n] are the segments').
    std::vector<double> m(n + 3);
    for (size_t i = 0; i + 1 < n; ++i) m[i + 2] = (y[i + 1] - y[i]) / (x[i + 1] - x[i]);
    m[1] = 2.0 * m[2] - m[3];
    m[0] = 2.0 * m[1] - m[2];
    m[n + 1] = 2.0 * m[n] - m[n - 1];
    m[n + 2] = 2.0 * m[n + 1] - m[n];
    std::vector<double> dm(n + 2), f12(n);
    for (size_t i = 0; i + 1 < n + 3; ++i) dm[i] = std::fabs(m[i + 1] - m[i]);
    double fmax = -INFINITY;
    for (size_t i = 0; i < n; ++i) fmax = std::max(fmax, f12[i] = dm[i + 2] + dm[i]);
    for (size_t i = 0; i < n; ++i) {
      t[i] = 0.5 * (m[i + 3] + m[i]);   // where the slope is not defined (m1 == m2 != m3 == m4)
      if (f12[i] > 1e-9 * fmax) t[i] = m[i + 1] + (dm[i] / f12[i]) * (m[i + 2] - m[i + 1]);
    }
  }
  // The cubic Hermite piece of the interval holding each point, in scipy's PPoly form; none outside [x0, x(n-1)].
  for (size_t k = 0; k < at.size(); ++k) {
    const double q = at[k];
    if (!(q >= x[0] && q <= x[n - 1])) continue;
    size_t i = std::upper_bound(x.begin(), x.end(), q) - x.begin();
    i = std::min(std::max<size_t>(i, 1), n - 1) - 1;
    const double h = x[i + 1] - x[i], slope = (y[i + 1] - y[i]) / h;
    const double c1 = (t[i] + t[i + 1] - 2.0 * slope) / h;
    const double c[4] = {c1 / h, (slope - t[i]) / h - c1, t[i], y[i]};
    const double d = q - x[i];
    out[k] = ((c[0] * d + c[1]) * d + c[2]) * d + c[3];
  }
  return out;
}

// 3x3 row-major matrix inverse (double); returns false when singular or non-finite.
inline bool invert3(const double m[9], double out[9]) {
  const double det = m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) +
                     m[2] * (m[3] * m[7] - m[4] * m[6]);
  if (!std::isfinite(det) || std::fabs(det) < 1e-12) return false;
  const double r[9] = {m[4] * m[8] - m[5] * m[7], m[2] * m[7] - m[1] * m[8], m[1] * m[5] - m[2] * m[4],
                       m[5] * m[6] - m[3] * m[8], m[0] * m[8] - m[2] * m[6], m[2] * m[3] - m[0] * m[5],
                       m[3] * m[7] - m[4] * m[6], m[1] * m[6] - m[0] * m[7], m[0] * m[4] - m[1] * m[3]};
  for (int k = 0; k < 9; ++k) out[k] = r[k] / det;
  return true;
}

// ====================================================================================================================
// Messages: neg_process's progress, warnings and errors
// ====================================================================================================================

// neg_process's messages: progress on stdout, warnings ("Warning: ...") and errors ("ERROR! ...") on stderr. The
// format strings are printf's and end their own lines.

// Text from the user or from an input file (a path, an option's value, a name read from a profile) as a message
// quotes it: each control character written as \n, \r, \t or \xHH, so a value holding one cannot break the
// message's line or send the terminal an escape sequence.
inline std::string control_escaped(const std::string& text) {
  std::string out;
  for (unsigned char c : text) {
    if (c == '\n') out += "\\n";
    else if (c == '\r') out += "\\r";
    else if (c == '\t') out += "\\t";
    else if (c < 0x20 || c == 0x7f) {
      char buf[8];
      snprintf(buf, sizeof buf, "\\x%02x", c);
      out += buf;
    } else {
      out += (char)c;
    }
  }
  return out;
}

__attribute__((format(printf, 1, 2))) inline void log_info(const char* fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  vfprintf(stdout, fmt, ap);
  va_end(ap);
}

__attribute__((format(printf, 1, 2))) inline void log_warn(const char* fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  fputs("Warning: ", stderr);
  vfprintf(stderr, fmt, ap);
  va_end(ap);
}

__attribute__((format(printf, 1, 2))) inline void log_error(const char* fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  fputs("ERROR! ", stderr);
  vfprintf(stderr, fmt, ap);
  va_end(ap);
}

// ====================================================================================================================
// The CUDA device
// ====================================================================================================================

// A failed pass or copy on the device throws GpuError. gpu_device_available() is true when a device is present and runs
// the kernels this build has (CUDA_ARCH); without CUDA it is false (render_gpu.cu, render_cpu.cc).
struct GpuError : std::runtime_error {
  using std::runtime_error::runtime_error;
};
bool gpu_device_available();

}  // namespace negicc

#endif  // NEGICC_COMMON_H
