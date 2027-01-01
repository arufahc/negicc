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

// neg_process, the program: converts film negative RAW scans with the profiles and intent adapters built into it.
// This file holds main, which reads the command line (parse_options, options.cc) and runs the pipeline's stages
// (prepare.cc, analyse.cc, decode.cc, export.cc, virtual.cc) in turn. The declarations of its print and film base are
// parts of negicc.h, those of its options, output and pipeline are cli/options.h, output/image_writer.h,
// output/sidecar.h and cli/pipeline.h; their code is density.cc, print_material.cc, print_icc.cc, print_clf.cc,
// raw_input.cc (the film base), options.cc, image_writer.cc, sidecar.cc, prepare.cc, analyse.cc, decode.cc, export.cc
// and virtual.cc. Its inputs (raw_input.cc and rgb_input.cc) and the library the companion application also links
// (libnegicc_dinov3.a) are apart.

#include <sys/resource.h>
#ifdef __GLIBC__
#include <malloc.h>
#endif

#include <exception>
#include <memory>

#include "common.h"
#include "cli/options.h"
#include "cli/pipeline.h"
#include "convert/render_gpu.h"

// ====================================================================================================================
// The program
// How neg_process is meant to be used, and main, which runs the pipeline's stages in turn.
// ====================================================================================================================

// How neg_process is meant to be used, by capture (to move to the docs later):
//
// - A single RAW captured under the narrowband RGB LED (tri) or white (d65) light, e.g.
//     neg_process --film_stock portra400 --light_source tri --roi 1700 0 6686 6376 -o out.tif scan.ARW
//   A tri bundle (input_space camera_raw_rgb) converts the sensor RGB with its crosstalk correction; -r, -g and -b
//   override it with one measured for this capture. A d65 bundle (rec2020_linear) converts LibRaw's white-light decode
//   (the camera's daylight white balance and colour matrix, to linear Rec.2020) with no crosstalk correction, as
//   the companion application does, so it takes no -r, -g or -b, and no pixel shift. -p overrides the bundle with a
//   bundle JSON from the companion application (e.g. to test parity with it) or a single ICC profile (for research).
// - Four RAW files of a Sony A7R IV 4-shot pixel shift capture, merged into one image, the same way.
// - A linear (demosaiced) DNG, e.g. a film scanner's, decoded by LibRaw as a RAW is: camera RGB and the bundle's
//   crosstalk correction for a tri bundle, the DNG's colour data to linear Rec.2020 for a d65 bundle. A fourth
//   sample per pixel (a scanner's infrared) is left out.
// - An RGB TIFF (8 or 16 bits) or JPEG, with a d65 bundle: converted to linear Rec.2020 through its embedded ICC
//   profile or --input_profile (the inputs part of negicc.h); without either, 8-bit data is taken as sRGB and untagged
//   16-bit TIFFs are refused (use --input_profile, or --light_source tri for unmanaged linear camera/scanner RGB).
// - Three images, each captured under one of the red, green and blue lights (RAWs, DNGs or TIFFs, the same size):
//     neg_process --film_stock portra400 --light_source tri -o out.tif red.ARW green.ARW blue.ARW
//   R comes from the first, G from the second and B from the third (a grey TIFF gives its one channel), each scaled
//   to the first capture's exposure when all three record theirs. There is no crosstalk between the lights to
//   correct, so the correction is the identity (-r, -g and -b give another). --flat applies to RAWs only.
//
// - A photograph of a scene, one camera RAW, with --material virtual: exposed on the film stock's film as a virtual
//   negative and printed (run_virtual, cli/pipeline.h), with none of what follows, which is a scan's:
//     neg_process --material virtual --film_stock portra400 -o print.tif photo.ARW
//
// With a bundle, the film base is read from the scan itself, as the companion application's Auto reads it (the film
// base detector part of negicc.h): the unexposed film beside the frame (the rebate or a gap between frames) when
// the frame detector finds it, else the thinnest film on the scan; the bundle's when neither gives one. The sidecar's
// film_base records which.
//
// The parameter search (the calibration bracket, the exposure and the gains, solved with DINOv3 intent) runs
// whenever a profile is given. With a bundle, on either light, --target, -E, --gain_g and --gain_b pin what they give
// and the same search solves the rest, with the tone stage (and on white light the curve fit) after it (--tone_stage
// off and --fit_curves off leave them out; with all four given and both off the conversion takes the values as
// given). With an ICC profile, --gain_g or --gain_b turns the search off, and -E keeps the exposure as given and
// solves only the gains (the single-bracket solver).
// The search sees the frame --roi gives or --roi auto finds, on the half-size image.
//
// --roi auto [h|v] finds the frame to crop (the frame detector part of negicc.h): 35mm, 645, 6x6, 6x7 or 6x9 film
// on bare light, in a strip holder or in a frame holder, tilted up to 5 degrees, partial neighbour frames beside it.
// --film_format gives the format (more accurate than trying each); h or v gives the strip direction. The detection
// reads the RAW's CFA mosaic in place before anything is decoded, and only the frame is decoded, e.g.
//     neg_process --film_stock portra400 --light_source tri --target 0 --roi auto --film_format 6x7 -o out.tif scan.ARW
int main(int ac, char* av[]) {
#ifdef __GLIBC__
  // glibc gives each thread that allocates an arena of its own, and each arena reserves 64 MB of address space ahead
  // of use (HEAP_MAX_SIZE on a 64-bit system). Under a limited address space (ulimit -v) those reservations run out
  // before the memory does: at the default thread count a 2 GB limit was reached before the input was read. With a
  // limit, the threads share the one main arena, which reserves nothing ahead, so memory that runs out is refused
  // where it is allocated (an input too large for it is refused with its size).
  struct rlimit as_limit;
  if (getrlimit(RLIMIT_AS, &as_limit) == 0 && as_limit.rlim_cur != RLIM_INFINITY) mallopt(M_ARENA_MAX, 1);
#endif
  Options o;
  if (const int r = parse_options(ac, av, o)) return r < 0 ? 0 : r;
  negicc::apply_default_thread_count();  // at most 16 threads, unless OMP_NUM_THREADS is set
  // A failed step on the GPU, a pass of the search or a full-size step, throws negicc::GpuError; nothing else is
  // meant to throw. It ends the conversion before the picture is written.
  try {
    if (o.material == Options::kMaterialVirtual) return run_virtual(o);
    Setup s;
    if (prepare(o, s)) return 1;
    Scan scan;
    if (decode(o, s, scan)) return 1;
    if (finish_search_passes(o, s)) return 1;
    Conversion c;
    if (begin_conversion(o, s, c)) return 1;
    const std::unique_ptr<negicc::Backend> backend_owner = make_backend(o);
    negicc::Backend& backend = *backend_owner;
    if (render(o, s, scan, backend)) return 1;
    if (solve(o, s, scan, c)) return 1;
    if (convert(o, s, scan, c, backend)) return 1;
    if (skin(o, s, scan, c)) return 1;
    return write(o, s, scan, c);
  } catch (const negicc::GpuError& e) {
    negicc::log_error("%s (a step on the GPU failed: --dino_backend cpu keeps everything on the CPU)\n",
                      negicc::control_escaped(e.what()).c_str());
    return 1;
  } catch (const std::exception& e) {
    negicc::log_error("%s\n", negicc::control_escaped(e.what()).c_str());
    return 1;
  }
}
