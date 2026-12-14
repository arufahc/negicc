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

// Two things, one after the other, each part in a header of its own that this header includes:
//
//   1. negicc's library: negicc_core.h, then the parts that need a third-party header (LittleCMS's lcms2.h, LibRaw's
//      libraw/libraw.h). The library's sources (libnegicc_dinov3.a) and the companion application's own sources use
//      only this part.
//   2. neg_process's own declarations: what its program sources (main.cc, options.cc, raw_input.cc, rgb_input.cc,
//      image_writer.cc, sidecar.cc and pipeline.cc) share. The library's sources and the companion application's own
//      sources use none of them. They are in the global namespace, so their names reach every source that includes
//      this header.
//
// Contents:
//
//   raw_input.h          the white-light balance, geometry, RAW decoding, and the film base read from a capture of
//                        unexposed film (neg_process's)
//   rgb_input.h          TIFF and JPEG files, the inputs besides one RAW
//   profile_bundle.h     the film profile as the host holds it, the bundles and their brackets, the profiles, the input
//                        matrix and the shoulder
//   dinov3_engine.h      the DINOv3 intent model
//   preview_renderer.h   the renderers the bundle search's passes run through
//   search_common.h      the Auto search on the intent field, the search's options, the roll-off and the knobs
//   scene_search.h       the conversion parameter search, the curve fit and the tone stage's plan
//   print_search.h       the print's search
//   density.h            the density output's encoding and record
//   print_material.h     the print materials
//   print_clf.h          a frame's print and its CLF
//   print_icc.h          the print ICC
//   ---- neg_process's own declarations ----
//   options.h            the command line
//   image_writer.h       the picture's TIFF, the density file (TIFF or DPX) and its print CLFs
//   sidecar.h            the sidecar
//   pipeline.h           the stages main runs in turn and the state they hand on

#ifndef NEGICC_H
#define NEGICC_H

#include <lcms2.h>

#include <array>
#include <chrono>
#include <cstring>
#include <optional>

#include "libraw/libraw.h"
#include "negicc_core.h"

#include "raw_input.h"
#include "rgb_input.h"
#include "profile_bundle.h"
#include "dinov3_engine.h"
#include "preview_renderer.h"
#include "search_common.h"
#include "scene_search.h"
#include "print_search.h"
#include "density.h"
#include "print_material.h"
#include "print_clf.h"
#include "print_icc.h"

#include "options.h"
#include "image_writer.h"
#include "sidecar.h"
#include "pipeline.h"

#endif  // NEGICC_H
