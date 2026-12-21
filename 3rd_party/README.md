# Third-party code

- `libraw/`: [LibRaw](https://github.com/LibRaw/LibRaw), a git submodule pinned to release 0.22.2 (CDDL 1.0 or
  LGPL 2.1, see `libraw/LICENSE.*`). The Makefile builds it into `bin_out/libraw.a` (`make libraw`, and as part of
  `make lib` and `make neg_process`); neg_process and negicc-station link that library and include its headers
  as `"libraw/libraw.h"` with `-I3rd_party/libraw`, so both decode with the same LibRaw on every machine. To move to
  another release: `git -C 3rd_party/libraw fetch --tags && git -C 3rd_party/libraw checkout <tag>`, commit the
  submodule, and check that the TriLED conversions stay bit-identical (negicc-station's `tools/triled_parity.py`).
- `lcms2/`: [Little-CMS](https://github.com/mm2/Little-CMS), a git submodule pinned to release 2.14 (MIT, see
  `lcms2/COPYING`), built into `bin_out/liblcms2.a` (`make deps`, and as part of `make lib` and `make neg_process`).
- `zlib/`: [zlib](https://github.com/madler/zlib), a git submodule pinned to release 1.3 (zlib licence, see
  `zlib/LICENSE`), built into `bin_out/libz.a` like Little-CMS; LibRaw is compiled against it.
- `libtiff/`: [libtiff](https://gitlab.com/libtiff/libtiff), a git submodule pinned to release 4.7.2 (libtiff
  licence, see `libtiff/LICENSE.md`), built into `bin_out/libtiff.a` with Deflate (the pinned zlib), LZW, PackBits,
  JPEG (libjpeg-turbo) and the other built-in codecs; neg_process reads TIFF input with it (`src/input/rgb_input.cc`).
- `libjpeg-turbo/`: [libjpeg-turbo](https://github.com/libjpeg-turbo/libjpeg-turbo), a git submodule pinned to
  release 3.2.1 (IJG and BSD licences, see `libjpeg-turbo/LICENSE.md`), built into `bin_out/libjpeg.a` without SIMD;
  neg_process reads JPEG input with it, and libtiff JPEG-compressed TIFFs.
- `config/`: the headers the two libraries' CMake builds would generate (`jconfig.h`, `jconfigint.h`, `jversion.h`,
  `tiffconf.h`, `tif_config.h`, `tiffvers.h`), written out for 64-bit little-endian Linux, so the Makefile builds
  them without CMake. Moving either library to another release means checking these against its templates.
- `json/`: [nlohmann/json](https://github.com/nlohmann/json), a shallow git submodule pinned to release 3.11.3 (MIT,
  see `json/LICENSE.MIT`), header-only, included as `"nlohmann/json.hpp"` with `-I3rd_party/json/single_include`.
- `argparse/`: [argparse](https://github.com/p-ranav/argparse), a git submodule pinned to commit 69dabd8 (v3.0 with
  the fix of its PR 310; MIT, see `argparse/LICENSE`), header-only, included as `"argparse/argparse.hpp"` with
  `-I3rd_party/argparse/include`.

  The four were the system's liblcms2-dev 2.14 and zlib1g-dev 1.3 and copies of json.hpp and argparse.hpp; the
  submodules pin the same versions (the two headers byte for byte), so nothing changes but where they come from. To
  move one: check out another tag in the submodule, commit it, and check that the TriLED conversions stay
  bit-identical (negicc-station's `tools/triled_parity.py`).
- `picosha2/`: [PicoSHA2](https://github.com/okdshin/PicoSHA2)'s `picosha2.h`, a header-only SHA-256, copied unmodified
  from commit `161cb3fc4170fa7a3eca9e582cebd27cc4d1fe29` (MIT, Copyright (c) 2017 okdshin, see `picosha2/LICENSE`),
  included as `"picosha2/picosha2.h"` with `-I3rd_party`. neg_process hashes the print ICCs, the built-in spektrafilm
  print profiles and a print material given as a file with it (`picosha2/README.md`).
- `onnxruntime/`: [ONNX Runtime](https://github.com/microsoft/onnxruntime), a shallow git submodule pinned to release
  v1.30.0 (MIT, see `onnxruntime/LICENSE`). It runs the DINOv3 network.
  - `make neg_process` builds it with CMake into `bin_out/libonnxruntime.a` and links it into `bin_out/neg_process`. The
    binary needs no ONNX Runtime library beside it.
  - The submodule has `update = none`, so a plain `git submodule update --init --recursive` does not clone it. The
    Makefile fetches it when it builds it.
  - CMake fetches the libraries ONNX Runtime builds on into `bin_out/onnxruntime/_deps`: onnx, protobuf, abseil, re2,
    flatbuffers, cpuinfo, Eigen, and the header-only date, GSL, mp11, nlohmann/json and SafeInt. The release archive
    carries their licence notices (`NOTICES`).
  - The first build needs network access. It runs the jobs `-j` gives (README.md, Build). Later builds reuse
    `bin_out/libonnxruntime.a`; delete it to build ONNX Runtime again.
  - It is tested on x86_64 only (README.md, Build).
  - Telemetry is off (`onnxruntime_USE_TELEMETRY=OFF`), so the library has no telemetry code.
  - `make ORT_DIR=<folder>` links a prebuilt ONNX Runtime's shared library instead, from a folder with `include/` and
    `lib/libonnxruntime.so` (a release archive of ONNX Runtime, unpacked) or `lib/<arch>/libonnxruntime.so`.
- `tiff_head.h`: negicc's fork of LibRaw's TIFF header writer (`src/write/file_write.cpp`, not public API), changed
  here and not synced with LibRaw: it writes the header of `write_tiff`'s output (`image_writer.cc`).
- `tiff.h`: TIFF tag definitions used by `tiff_head.h`.
- `patches/`: negicc's changes to a submodule's source, applied by the Makefile to a copy under `bin_out/` so that the
  submodule stays as its project publishes it. `libraw_xtrans_tile_order.patch` changes LibRaw's
  `src/demosaic/xtrans_demosaic.cpp` (CDDL 1.0 or LGPL 2.1, as LibRaw): its X-Trans interpolation runs its tiles in an
  order that gives the same picture at every thread count. `libraw_sony_arw2_rows.patch` changes LibRaw's
  `src/decoders/decoders_dcraw.cpp` (same licence): `sony_arw2_load_raw` reads 256 rows at a time in file order and
  decodes them in parallel on the program's threads, giving the same mosaic at every thread count.
  `libraw_unpacked_rows.patch` changes `src/decoders/generic.cpp` (same licence): `unpacked_load_raw` shifts and
  range-checks rows in 256-row batches on the program's threads. `libraw_convert_to_rgb_rows.patch` changes
  `src/postprocessing/postprocessing_utils.cpp` (same licence): `convert_to_rgb_loop` transforms rows in parallel with
  thread-local histograms reduced after the loop. After moving LibRaw to another release, a patch that no longer
  applies stops the build: remake it against the new source.
- `elle_icc_profiles/`: Elle Stone's ICC profiles (CC BY-SA 3.0, `LICENSE` in the directory) as C arrays made with
  `xxd -i`: the two sRGB profiles the sRGB outputs embed, `ClayRGB_elle_V2_g22.h` (ClayRGB primaries, D65, gamma
  563/256), which `-P clay` embeds, and `LargeRGB_elle_V2_g18.h` (LargeRGB / ROMM RGB primaries, D50, gamma
  461/256), which `-P large` embeds, from `profiles/ClayRGB-elle-V2-g22.icc` and
  `profiles/LargeRGB-elle-V2-g18.icc` of
  [elles_icc_profiles](https://github.com/ellelstone/elles_icc_profiles) at `23c6ae3`.
- `colour/kinoton_75p.h`: the Kinoton 75P projector's relative spectral power, exported from
  [colour-science](https://github.com/colour-science/colour) 0.4.7's `DATA_LIGHT_SOURCES_COMMON["Kinoton 75P"]` (380 to
  780 nm at 2 nm, as that file writes it; BSD-3-Clause, Copyright 2013 Colour Developers, whose notice, conditions and
  disclaimer the header carries, and `colour/LICENSE` colour-science's licence file). It is the viewing light
  spektrafilm's two print films name (`print_material.cc`, interpolated linearly onto the 1 nm grid). The header says
  how it was exported.
- `NOTICES`: the licence notices the release archive carries, one row per notice file: the third-party item shipped in
  `neg_process` (an entry here, a library ONNX Runtime's build fetched, a model directory with a licence or a notice
  such as `models/skin_head/NOTICE.md`, the data the skin head was trained from, or a profile bundle whose
  `film_model` block names a licence), the file with its notice, and its name in the archive. `make release_notices
  NOTICES_DIR=<dir>` copies them, and fails when a shipped third-party item has no row or its notice is missing. A
  build with a prebuilt ONNX Runtime (`ORT_DIR`, as on macOS) ships that library's notices instead of the
  submodule's and its build's libraries', and on macOS those of Homebrew's libomp: the rows `@ORT_DIR@` and
  `@LIBOMP_PREFIX@`.
