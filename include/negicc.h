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

// negicc's library, the one header a downstream build includes (with -Iinclude -Isrc): the stage headers under src/
// that the library (libnegicc_dinov3.a) and the companion application's own sources use, in strict DAG order (each
// needs only those before it):
//
//   common.h                      what every part shares: the thread count, the Akima interpolant, invert3 and messages
//   convert/color_chain.h         the per-pixel colour pipeline, OutputEncoding and ProfileData
//   convert/clut_fit.h            the CLUT fit kernel regression and colour-table transform
//   preprocess/frame_detector.h   the film frame detector
//   preprocess/flat_field.h       the scan flat field
//   preprocess/rgb_view.h         the image view, its resampling and the raw statistics
//   convert/render_cpu.h          the search's passes on the CPU
//   convert/render_gpu.h          the search's passes on a CUDA device
//   preprocess/debayer.h          the debayers and the pixel-shift merge
//   profiles/input_curves.h       the white-light G and B input curves, evaluation and table composition
//   convert/skin_stage.h          the skin stage: the mask of the picture's skin and the move through it
//   preprocess/film_base.h        the film base detector
//   profiles/embedded_data.h      the index of the embedded data
//   input/camera_anchor.h         the raw level a camera renders as mid grey, read from its own JPEG
//   input/virtual_negative.h      a scene's colours as a film stock records them (--material virtual)
//   ---- the parts that need a third-party header (LittleCMS's lcms2.h, LibRaw's libraw/libraw.h) ----
//   input/raw_input.h             the white-light balance, geometry, RAW decoding, RawInputSession and film base capture
//   input/acr_linearize.h         XMP-driven Adobe Camera Raw tone-curve inspection and linearization
//   input/rgb_input.h             TIFF and JPEG files, RgbInputSession and three-shot inputs
//   profiles/profile_bundle.h     the film profile as the host holds it, the bundles and their brackets, the profiles,
//                                 the input matrix and the shoulder
//   print/print_material.h        the print materials
//   print/light_adapt.h           a TriLED scan under another RGB light than the profile's
//   print/grey_balance.h          generic grey-balance curve and density-matrix synthesis for unprofiled stocks
//   print/film_stock.h            built-in datasheet colour negative film stocks (3rd_party/spektrafilm/films/)
//   print/print_icc.h             the print ICC
//   print/density.h               the density output's encoding and record
//   print/print_clf.h             a frame's print and its CLF
//   ---- analysis and search layer (strictly above profiles/, convert/ and print/) ----
//   search/dinov3_engine.h        the DINOv3 intent model
//   convert/preview_renderer.h    the renderers the bundle search's passes run through
//   convert/full_converter.h      full-resolution mosaic debayer/merge and pixel-pipeline conversion backends
//   search/fit_curves.h           the white-light input curves joint fit solver
//   search/fit_clut.h             the CLUT fit header forwarding convert/clut_fit.h
//   search/tone_stage.h           the tone stage and its plan
//   search/search_common.h        the Auto search on the intent field, the search's options, the roll-off and the knobs
//   search/scene_search.h         the conversion parameter search, and the entries of the curve fit and the CLUT fit
//   search/print_search.h         the print's search
//
// All library names live in namespace negicc.
//
// neg_process's own declarations (src/cli/options.h, src/output/image_writer.h, src/output/sidecar.h and
// src/cli/pipeline.h) are not part of it: its program sources include them themselves.

#ifndef NEGICC_H
#define NEGICC_H

#include <lcms2.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "libraw/libraw.h"

#include "common.h"
#include "convert/color_chain.h"
#include "convert/clut_fit.h"
#include "preprocess/frame_detector.h"
#include "preprocess/flat_field.h"
#include "preprocess/rgb_view.h"
#include "convert/render_cpu.h"
#include "convert/render_gpu.h"
#include "preprocess/debayer.h"
#include "profiles/input_curves.h"
#include "convert/skin_stage.h"
#include "preprocess/film_base.h"
#include "profiles/embedded_data.h"
#include "input/camera_anchor.h"
#include "input/virtual_negative.h"
#include "input/raw_input.h"
#include "input/acr_linearize.h"
#include "input/rgb_input.h"
#include "profiles/profile_bundle.h"
#include "print/print_material.h"
#include "print/light_adapt.h"
#include "print/grey_balance.h"
#include "print/film_stock.h"
#include "print/print_icc.h"
#include "print/density.h"
#include "print/print_clf.h"
#include "search/dinov3_engine.h"
#include "convert/preview_renderer.h"
#include "convert/full_converter.h"
#include "search/fit_curves.h"
#include "search/fit_clut.h"
#include "search/tone_stage.h"
#include "search/search_common.h"
#include "search/scene_search.h"
#include "search/print_search.h"

#endif  // NEGICC_H
