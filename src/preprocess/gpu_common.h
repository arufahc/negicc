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

// What the library's own GPU sources share, the debayers (debayer.cu and its stubs in debayer.cc) and the search's
// render (render_gpu.cu and its stubs in render_cpu.cc): the stubs' error in a build without CUDA; in the CUDA sources
// also the check of a CUDA call, the lock that keeps the passes serial and the device's largest grid height. Only those
// four sources include it: a public header includes common.h (GpuError, gpu_device_available) instead, so a program
// that includes the library's headers in its own CUDA source sees none of these names.

#ifndef NEGICC_GPU_COMMON_H
#define NEGICC_GPU_COMMON_H

#include "common.h"

#ifdef __CUDACC__
#include <cuda_runtime.h>

#include <mutex>
#include <string>
#endif

namespace negicc {

#ifndef NEGICC_USE_CUDA
// A build without CUDA: what its stubs of the GPU passes throw (render_cpu.cc, debayer.cc).
[[noreturn]] void no_cuda();
#endif

#ifdef __CUDACC__
#define NEGICC_CUDA_CHECK(expr)                                                                                   \
    do {                                                                                                          \
        cudaError_t _e = (expr);                                                                                  \
        if (_e != cudaSuccess)                                                                                    \
            throw negicc::GpuError(std::string("CUDA error in ") + #expr + ": " + cudaGetErrorString(_e));       \
    } while (0)

// The lock every pass on the device holds (render_gpu.cu): the passes are serial.
extern std::mutex g_op_mutex;

// The device's largest grid height (gridDim.y): the launches that put one row of work on each grid row refuse more rows
// than that, as one launch cannot take them.
static long long max_grid_rows() {
    int dev = 0, rows = 0;
    NEGICC_CUDA_CHECK(cudaGetDevice(&dev));
    NEGICC_CUDA_CHECK(cudaDeviceGetAttribute(&rows, cudaDevAttrMaxGridDimY, dev));
    return rows;
}
static void check_grid_rows(const char* fn, long long rows) {
    if (rows > max_grid_rows())
        throw GpuError(std::string(fn) + ": " + std::to_string(rows) + " rows are more than one launch takes (" +
                       std::to_string(max_grid_rows()) + ")");
}
#endif  // __CUDACC__

}  // namespace negicc

#endif  // NEGICC_GPU_COMMON_H
