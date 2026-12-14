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

// The passes the search renders on a CUDA device (negicc_core.h includes it).

#ifndef NEGICC_RENDER_GPU_H
#define NEGICC_RENDER_GPU_H

#include <cstddef>
#include <stdexcept>

#include "render_cpu.h"

namespace negicc {

// The same two passes on a CUDA device (gpu_passes.cu, USE_CUDA=1 builds). gpu_device_available() is true when a device
// is present and runs the kernels this build has (CUDA_ARCH); without CUDA it is false and the others throw. A failed
// pass or copy throws GpuError. Every pointer the pass reads per pixel is device memory: in, or in_view's channel
// pointers (an interleaved RGB view without a flat field), cfg's tables, and a render's out. A render's stats, and a
// clip pass's matrices, out and max_hist, are host memory. The GPU renderer (negicc.h GpuRenderer)
// makes those copies; gpu_malloc, gpu_free, gpu_upload and gpu_download are the device memory it uses.
struct GpuError : std::runtime_error {
    using std::runtime_error::runtime_error;
};
bool gpu_device_available();
void* gpu_malloc(size_t bytes);
void gpu_free(void* p);
void gpu_upload(void* dst_device, const void* src_host, size_t bytes);
void gpu_download(void* dst_host, const void* src_device, size_t bytes);
void gpu_render(const RenderArgs& a);
void gpu_highlight_clip(const HighlightClipArgs& a);

}  // namespace negicc

#endif  // NEGICC_RENDER_GPU_H
