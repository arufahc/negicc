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

// negicc's library, the parts that need only the standard library: this header includes them, one header each, in
// this order (each needs only those before it): the per-pixel colour pipeline (color_chain.h), the frame detector
// (frame_detector.h), the flat field (flat_field.h), the image view (rgb_view.h) and its passes (render_cpu.h,
// render_gpu.h, debayer.h), what every part shares (common.h: the thread count, the Akima interpolant and
// neg_process's messages), the white-light input curves (white_light_fit.h), the tone stage (tone_stage.h), the film
// base detector (film_base.h) and the index of the embedded data (embedded_data.h). frame_detector.cc and film_base.cc
// (the frame and film base detectors) include their own headers; rgb_view.cc, render_cpu.cc, debayer.cc and the CUDA
// sources include only the headers of their parts; every other source includes negicc.h.

#ifndef NEGICC_CORE_H
#define NEGICC_CORE_H

#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "color_chain.h"
#include "frame_detector.h"
#include "flat_field.h"
#include "rgb_view.h"
#include "render_cpu.h"
#include "render_gpu.h"
#include "debayer.h"
#include "common.h"
#include "white_light_fit.h"
#include "tone_stage.h"
#include "film_base.h"
#include "embedded_data.h"

#endif  // NEGICC_CORE_H
