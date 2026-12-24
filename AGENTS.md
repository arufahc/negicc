# Agent Instructions for negicc

This file contains mandatory rules for any agent working in this repository.

---

## Priorities

The processor's goals, in order:

1. **Protect detail:** no clipping at either end (highlights or shadows) that the processor could have avoided.
2. **Minimise colour cast**, including crossover casts.
3. **Automatic settings:** gains, film base and the curve.
4. **Auto crop.**
5. **Minimise artifacts** (for example, the grain-aware debayer).
6. **Speed.**

Lightness, contrast and the depth of the blacks can be adjusted afterwards. Lost detail and crossover casts are hard
to recover, so the processor must get those right. A gain lower in this list never pays for a loss higher in it.
Any change that alters pictures reports its effects in this order: clipping at both ends first (before and after the
tone stage), then cast, then the settings, crop, artifacts, and speed last.

---

## Git Configuration Rules

All commits to this repository use the repository owner's Git author and committer identity, the one the existing
history shows. Merge commits made on GitHub carry the account's login instead, so read it from the last ordinary commit:

**Command to run at startup:**
```bash
git config user.name "$(git log --no-merges -1 --format='%an')" && git config user.email "$(git log --no-merges -1 --format='%ae')"
```

### No Agent Signatures or Attribution Trailers

Do **NOT** add any agent signatures, `Co-Authored-By` trailers (e.g., `Co-Authored-By: Claude ...`), `Claude-Session`
links, `Generated with ...` footers, or agent names in commit authors, committers, commit messages, or pull request
descriptions. Individual agents such as Claude must not take credit in commit history, as this project is driven by
extensive human direction, domain engineering, and Antigravity collaboration.

### Commit Message Style Rules

Do **NOT** use conventional commit prefixes (such as `feat:`, `feat(...)`, `fix:`, `fix(...)`, `refactor:`,
`refactor(...)`, `chore:`, `chore(...)`, etc.) in commit messages, titles, or CL descriptions.
Write direct, plain English summaries (imperative mood, concise, descriptive), for example:
- "Add native C++ DINOv3 inference engine, runners, and neg_process integration"
- "Address review follow-ups for device check, mutex, input validation, and build targets"

---

## Documentation Rules

### Never Use Hardcoded Absolute Paths

Do **not** embed machine-specific absolute paths (e.g., `/home/user/Projects/...`) anywhere in documentation, markdown
files, scripts, or source comments. Use relative paths instead.

---

## Code Style Rules

- The library (everything under `src/input`, `src/preprocess`, `src/profiles`, `src/search`, `src/convert` and
  `src/print`, and `src/common.h`) is in `namespace negicc`; neg_process's own sources in `src/output` and `src/cli`
  are in the global namespace. Two library names stay global: `OutputEncoding` (with its `ENCODE_*` values) and
  `ProfileData` in `profile_bundle.h`, each of which extends the `negicc` type of the same name in `color_chain.h`. Do
  not introduce other namespaces (e.g. `namespace dinov3`). A struct, class, constant or helper function that one
  source file defines and uses alone, and no header declares, goes in that file's anonymous namespace
  (`namespace { ... }`) or is `static`. `include/negicc_compat.h` (included at the end of `include/negicc.h`) is
  temporary: a `using negicc::Name;` for each library name that was global before the library moved into `negicc`, so
  that code not yet changed (`src/output`, `src/cli` and the companion application) compiles unchanged; remove it once
  that code names `negicc::` itself.
- The sources are under `src/`, one folder per pipeline stage (`input`, `preprocess`, `profiles`, `search`,
  `convert`, `print`, `output`, `cli`), and include one another by the path from `src/` (`#include
  "preprocess/rgb_view.h"`). `include/negicc.h` is the library's umbrella header for downstream builds; `output/` and
  `cli/` are neg_process's own and no library source includes them.

---

## Parallel Regions

Rules for any OpenMP parallel region added to this repository:

- **Measure it for contention before adding it.** Time the region at several thread counts on a many-core machine (for
  example 1, 8, 32, 96 and every hardware thread of a 192-thread machine) and on the smallest target (a Jetson Orin
  Nano), one conversion at a time on an otherwise idle machine. Put the table in the pull request.
- **Use no more threads than the measurement supports.** A region that does not gain from threads stays serial. A
  region that does takes the program's thread count (`OMP_NUM_THREADS`), the same as every other region. Do not give
  a region a thread count of its own (`num_threads`): the runtime rebuilds its thread team at every change of count,
  and the regions around it get slower. Measured: with one region limited to 32 threads in a program running at 96,
  the resize next to it took 11.5 ms in place of 0.9 ms.
- **The results are identical at any thread count.** Keep sums whose order matters on one thread or in a fixed order,
  and show equal output at two thread counts at least.
- **Say it at the region.** A short comment gives what was measured, where, and what thread count the region uses.
- **One thread count for the whole program; when none is given, the smaller of 16 and the physical cores the process
  may run on.** A program calls `negicc::apply_default_thread_count()` once before its first parallel region
  (`neg_process` does). `OMP_NUM_THREADS` is honoured as it is. The 16 (`kDefaultThreadCap`, `common.h`) is the
  owner's number: a default must not take every core for a small gain. Measured on a 192-thread machine (96 cores),
  a conversion takes 12.1 s at 8 threads, 10.3 s at 16, 9.1 s at 32 and 7.7 s at 96, and uses 57, 62, 73 and 155 CPU
  seconds; OpenMP's own default, every hardware thread, is slower than 96. A Jetson Orin Nano has 6 cores, so its
  count stays 6.
- **The network on the CPU runs with the program's thread count too.** ONNX Runtime keeps its own threads; a thread
  count of 0 given to `DinoV3Engine` (the default for the backbone, and what `neg_process` gives the adapter) takes
  the program's count, so nothing in the program runs with a number of its own. Do not give a runtime a fixed count.
- **Batch runs set `OMP_NUM_THREADS` for every process,** so that processes times threads stays within the machine's
  cores.
- **Measured so far:** the quarter turn of a region that is not square (`extract_roi_and_transform`, `raw_input.cc`),
  on a 9000 x 6000 region of a 60 MP RAW: 1.27 s on 1 thread, 0.41 s on 4, 0.22 s on 8, 0.13 s on 16 and 0.11 s on
  24, so it takes the program's thread count with no cap; identical output at 1, 4 and 16 threads, and no race in a
  ThreadSanitizer build at those counts.
- **Measured so far:** the print table's rows (`print_table`, `print_icc.cc`), the 45^3 table with the greys held
  neutral: 0.62 s on 1 thread, 0.16 s on 4, 0.088 s on 8, 0.045 s on 16, 0.025 s on 32, 0.012 s on 96 and 0.021 s on
  192 (a Jetson Orin Nano: 1.67 s on 1, 0.43 s on 4, 0.29 s on 6), so it takes the program's thread count with no cap;
  identical tables at 1, 4, 16 and 32 threads, and no race in a ThreadSanitizer build (clang with Archer, which gives
  ThreadSanitizer OpenMP's synchronisation) at 4 and 16.
- **Measured so far:** an SP-3000 look's table at its settings (`build_look`, `sp3000_looks.cc`), 45^3 nodes:
  25.9 ms on 1 thread, 13.1 ms on 2, 6.6 ms on 4, 3.4 ms on 8, 1.8 ms on 16, 1.5 ms on 32 and 0.8 ms on 64, so it takes
  the program's thread count with no cap; identical tables at 1 to 64 threads, and no race in it in the same
  ThreadSanitizer build at 4 and 16.
- **Measured so far:** the tiles of LibRaw's X-Trans interpolation (`xtrans_interpolate`, built from the patched copy
  of `3rd_party/patches/libraw_xtrans_tile_order.patch`), each a task that waits for the neighbours it reads from, on a
  40 MP X-Trans RAW (7752 x 5178, 176 tiles): 17.9 s on 1 thread, 8.9 s on 2, 6.3 s on 3 and 5.1 s on 4, so it takes
  the program's thread count with no cap; identical pixels at 1, 2, 3 and 4 threads on four RAWs (24, 26 and 40 MP).
  No race in a ThreadSanitizer build (clang with Archer, LibRaw built with it) at 3, 4 and 8 threads on a 24 MP RAW and
  at 4 on the 40 MP one, where LibRaw's own loop gives 16 reports in the interpolation; nothing from AddressSanitizer.
  Measured on 4 cores only: not yet on a many-core machine or a Jetson Orin Nano. The longest chain of tiles that wait
  for one another is 36 of the 176, which bounds the gain at about 5 times.
- **Measured so far:** the nodes of a print CLF's neutral-greys LUT3D (`print_curve_nodes`, `print_clf.cc`), with
  their text: 0.47 s on 1 thread, 0.16 s on 4, 0.11 s on 8, 0.082 s on 16, 0.077 s on 32, 0.066 s on 96 and 0.070 s on
  192, of which writing the text, on one thread, is about 0.06 s (a Jetson Orin Nano, the nodes alone: 1.11 s on 1,
  0.30 s on 4, 0.20 s on 6), so it takes the program's thread count with no cap; identical text at 1 to 192 threads,
  and no race in the same ThreadSanitizer build at 4 and 16.
- **Measured so far (TODO(#633)):** the row-kernel passes (`cpu_render` and `cpu_highlight_clip` in `render_cpu.cc`,
  `CpuBackend::convert` in `pipeline.cc`, with runtime-dispatched x86-64 AVX2 without FMA and wide-gamut
  `PowerCodes`), the row-based grain-aware debayer and pixel-shift merge (`grain_aware_rows_cpu` and
  `pixel_shift_rows_cpu` in `debayer.cc`), `FlatField::apply` (`flat_field.cc`), `subtract_cfa_black_in_place`
  (`raw_input.cc`), and LibRaw's parallel decoders and post-processing (`sony_arw2_load_raw` via
  `3rd_party/patches/libraw_sony_arw2_rows.patch`, `unpacked_load_raw` via
  `3rd_party/patches/libraw_unpacked_rows.patch`, and `convert_to_rgb_loop` via
  `3rd_party/patches/libraw_convert_to_rgb_rows.patch`): verified on a 4-core x86-64 host (60 MP RGGB debayer
  0.792 s on 1 thread, 0.396 s on 2, 0.203 s on 4, 0.223 s on 8; 60 MP 4-shot pixel-shift merge without flat
  0.431/0.215/0.109/0.120 s vs master 1.628/0.815/0.411/0.434 s and with flat 1.229/0.623/0.317/0.306 s vs master
  3.233/1.677/0.907/0.848 s at 1/2/4/8 threads; 60 MP `FlatField::apply` 0.733/0.384/0.194/0.223 s vs master
  1.114/0.565/0.291/0.296 s; `subtract_cfa_black_in_place` 61 MP Bayer 0.0257/0.0134/0.0071/0.0088 s vs master
  0.0988/0.0497/0.0255/0.0259 s and 40 MP X-Trans 0.0188/0.0095/0.0066/0.0073 s vs master
  0.1613/0.0794/0.0420/0.0462 s; 50 MP compressed Sony ARW unpack 0.486 s unpatched, 0.491 s on 1 thread,
  0.292 s on 2, 0.169 s on 4, 0.222 s on 8; 61 MP uncompressed Sony ARW unpack 0.200 s unpatched,
  0.204/0.160/0.120/0.130 s at 1/2/4/8 threads; 50 MP `dcraw_process` unpatched 6.346/3.631/2.164/2.235 s vs
  patched 6.290/3.373/1.803/1.848 s at 1/2/4/8 threads; 1-thread `row_kernel_test time` render to 8-bit 186 to 53
  SSE2 / 42 AVX2 ns/px, clip pass 166 to 39 SSE2 / 29 AVX2 ns/px, wide-gamut 16-bit 153 to 54 ns/px; byte-identical across 1, 2, 4 and 8 threads; no race in ThreadSanitizer with Archer). Still to measure and
  verify in #633: scaling on a many-core machine (1, 8, 32, 96 and 192 threads), a Jetson Orin Nano (1, 4 and 6
  threads, 4-shot peak RSS, native aarch64 `row_kernel_test exhaustive`), `USE_CUDA=1` builds, and `negicc-station`
  parity/golden gates.
