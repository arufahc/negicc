# neg_process: converts film negative RAW scans with the profiles and intent adapters built into it.
#
#   make dinov3_model       # models/dinov3-small/backbone.onnx, the DINOv3 backbone of the parameter search
#   make dinov3_engine      # its TensorRT engine and the adapters', for USE_CUDA=1 builds (on the machine that runs
#                             them)
#   make neg_process        # bin_out/neg_process, with the backbone built in when it was exported and ONNX Runtime
#                             built from the 3rd_party/onnxruntime submodule and linked in. STATIC=1 also links the
#                             compiler's runtime libraries in, so the binary needs only the C library (the release
#                             build; on macOS, Homebrew's libomp). ORT_DIR=<folder> links a prebuilt ONNX
#                             Runtime's shared library instead.
#   make onnxruntime        # bin_out/libonnxruntime.a, ONNX Runtime built from its submodule
#   make lib                # bin_out/libnegicc_dinov3.a and the third-party libraries, linked by the companion app
#   make libraw             # bin_out/libraw.a, LibRaw built from the 3rd_party/libraw submodule
#   make deps               # bin_out/liblcms2.a, libz.a, libjpeg.a and libtiff.a, from their 3rd_party submodules

PYTHON ?= python3
CMAKE ?= cmake

# The host system. macOS (Darwin) builds with Apple's clang, OpenMP from Homebrew's libomp (Apple's clang has no
# -fopenmp of its own, so the preprocessor is given it and the program links libomp) and a prebuilt ONNX Runtime
# (ORT_DIR). macOS's make is 3.81: build with GNU make 4 or later (Homebrew's gmake).
UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
    LIBOMP_PREFIX ?= $(shell brew --prefix libomp 2>/dev/null)
    ifeq ($(wildcard $(LIBOMP_PREFIX)/include/omp.h),)
        $(error OpenMP not found: brew install libomp, or give LIBOMP_PREFIX=<folder with include/omp.h>)
    endif
    OPENMP_CFLAGS = -Xpreprocessor -fopenmp -I$(LIBOMP_PREFIX)/include
    OPENMP_LDFLAGS = -L$(LIBOMP_PREFIX)/lib -lomp
else
    OPENMP_CFLAGS = -fopenmp
    OPENMP_LDFLAGS = -fopenmp
endif

.PHONY: all lib libraw deps onnxruntime neg_process dinov3_model dinov3_engine clean clean_lib test \
        clean_all release_notices
.DELETE_ON_ERROR:
all: neg_process

# ----------------------------------------------------------------------
# LibRaw, pinned by the 3rd_party/libraw submodule (see 3rd_party/README.md) and built here as a static library, so
# neg_process and the companion application decode with the same LibRaw on every machine instead of the system's
# libraw-dev.
# Consumers include "libraw/libraw.h" with $(LIBRAW_INC) (-isystem, so its headers do not warn) and link
# bin_out/libraw.a followed by the libraries in bin_out/libraw.ldlibs.
# ----------------------------------------------------------------------
LIBRAW_DIR = 3rd_party/libraw
LIBRAW_INC = -isystem $(LIBRAW_DIR)
LIBRAW_LIB = bin_out/libraw.a
ifeq ($(wildcard $(LIBRAW_DIR)/libraw/libraw.h),)
    $(error LibRaw submodule missing at $(LIBRAW_DIR): run git submodule update --init --recursive)
endif
# The library sources, as LibRaw's Makefile.dist lists them (every src/ file but the *_ph.cpp placeholders).
LIBRAW_SRCS = $(filter-out %_ph.cpp,$(wildcard $(LIBRAW_DIR)/src/*.cpp $(LIBRAW_DIR)/src/*/*.cpp))
LIBRAW_OBJS = $(patsubst %.cpp,bin_out/libraw/%.o,$(notdir $(LIBRAW_SRCS)))
vpath %.cpp $(sort $(dir $(LIBRAW_SRCS)))
# Lossy (JPEG-compressed) DNG support (needs libjpeg-dev): pinned off so every machine decodes the same files the same
# way; build with LIBRAW_JPEG=1 to enable it.
LIBRAW_JPEG ?= 0
LIBRAW_DEFS = -DUSE_ZLIB $(if $(filter 1,$(LIBRAW_JPEG)),-DUSE_JPEG -DUSE_JPEG8)
# Libraries linked after libraw.a beyond the pinned zlib ($(ZLIB_LIB)): the system's libjpeg with LIBRAW_JPEG=1.
LIBRAW_LDLIBS = $(if $(filter 1,$(LIBRAW_JPEG)),-ljpeg)
# Thread-safe build (no LIBRAW_NOTHREADS), with OpenMP as distribution packages build it. -ffp-contract=off as the
# rest of negicc, so aarch64 (where GCC fuses multiply-adds by default) decodes as x86 does.
LIBRAW_CXXFLAGS = -O3 -w -fPIC $(OPENMP_CFLAGS) -ffp-contract=off $(LIBRAW_INC) $(ZLIB_INC) $(LIBRAW_DEFS)

bin_out/libraw/%.o: %.cpp bin_out/.libraw_jpeg_$(LIBRAW_JPEG)
	@mkdir -p bin_out/libraw
	$(CXX) $(LIBRAW_CXXFLAGS) -c $< -o $@

# LibRaw's X-Trans interpolation is compiled from a patched copy of its source, made here; the submodule stays as
# LibRaw publishes it. LibRaw's own runs its rows of tiles at once, and neighbouring tiles read and write the same
# pixels of the image, so the picture changes from run to run. The patch runs the tiles as tasks that wait for the
# neighbours whose pixels they read: the picture is the one a single thread gives, at every thread count. Measured on a
# 40 MP X-Trans RAW (7752 x 5178, 176 tiles) on 4 cores: 17.9 s on 1 thread, 8.9 s on 2, 6.3 s on 3 and 5.1 s on 4,
# the same pixels at each; LibRaw's own is no faster on 4 threads and differs between runs. A patch that no longer
# applies (a LibRaw update) stops the build. The copy includes LibRaw's internal headers by the path from its own
# folder, which -I gives.
LIBRAW_XTRANS_PATCH = 3rd_party/patches/libraw_xtrans_tile_order.patch
bin_out/libraw_patched/xtrans_demosaic.cpp: $(LIBRAW_DIR)/src/demosaic/xtrans_demosaic.cpp $(LIBRAW_XTRANS_PATCH)
	@mkdir -p bin_out/libraw_patched
	rm -f $@ $@.tmp $@.rej
	patch -s -r $@.rej -o $@.tmp $< $(LIBRAW_XTRANS_PATCH) && mv -f $@.tmp $@

bin_out/libraw/xtrans_demosaic.o: bin_out/libraw_patched/xtrans_demosaic.cpp bin_out/.libraw_jpeg_$(LIBRAW_JPEG)
	@mkdir -p bin_out/libraw
	$(CXX) $(LIBRAW_CXXFLAGS) -I$(LIBRAW_DIR)/src/demosaic -c $< -o $@

# Sony's compressed ARW2 decoder (decoders_dcraw.cpp) is likewise compiled from a patched copy: batches of 256 rows are
# read sequentially and decoded in parallel on the program's threads, giving the same mosaic at every thread count.
# Measured on a 50 MP compressed Sony ARW (8672 x 5784) on 4 cores: 0.486 s unpatched, 0.491 s on 1 thread, 0.292 s on
# 2, 0.169 s on 4 and 0.222 s on 8, identical mosaic at each and clean under TSan+Archer.
# TODO(#633): measure on a many-core host (1, 8, 32, 96, 192 threads) and a Jetson Orin Nano (1, 4, 6 threads).
LIBRAW_SONY_ARW2_PATCH = 3rd_party/patches/libraw_sony_arw2_rows.patch
bin_out/libraw_patched/decoders_dcraw.cpp: $(LIBRAW_DIR)/src/decoders/decoders_dcraw.cpp $(LIBRAW_SONY_ARW2_PATCH)
	@mkdir -p bin_out/libraw_patched
	rm -f $@ $@.tmp $@.rej
	patch -s -r $@.rej -o $@.tmp $< $(LIBRAW_SONY_ARW2_PATCH) && mv -f $@.tmp $@

bin_out/libraw/decoders_dcraw.o: bin_out/libraw_patched/decoders_dcraw.cpp bin_out/.libraw_jpeg_$(LIBRAW_JPEG)
	@mkdir -p bin_out/libraw
	$(CXX) $(LIBRAW_CXXFLAGS) -I$(LIBRAW_DIR)/src/decoders -c $< -o $@

# Unpacked RAW shift/range-check (generic.cpp) and white-light convert_to_rgb_loop (postprocessing_utils.cpp) are
# likewise compiled from patched copies: disjoint rows run on the program's threads with thread-local histograms
# reduced after the loop, giving identical pixels and histograms at every thread count. Measured on 4 cores: 61 MP
# uncompressed Sony ARW unpack 0.200 s unpatched, 0.204 s on 1 thread, 0.160 s on 2, 0.120 s on 4 and 0.130 s on 8;
# 50 MP white-light dcraw_process unpatched 6.346/3.631/2.164/2.235 s vs patched 6.290/3.373/1.803/1.848 s at
# 1/2/4/8 threads (identical hashes at each).
# TODO(#633): measure on a many-core host (1, 8, 32, 96, 192 threads) and a Jetson Orin Nano (1, 4, 6 threads).
LIBRAW_UNPACKED_PATCH = 3rd_party/patches/libraw_unpacked_rows.patch
bin_out/libraw_patched/generic.cpp: $(LIBRAW_DIR)/src/decoders/generic.cpp $(LIBRAW_UNPACKED_PATCH)
	@mkdir -p bin_out/libraw_patched
	rm -f $@ $@.tmp $@.rej
	patch -s -r $@.rej -o $@.tmp $< $(LIBRAW_UNPACKED_PATCH) && mv -f $@.tmp $@

bin_out/libraw/generic.o: bin_out/libraw_patched/generic.cpp bin_out/.libraw_jpeg_$(LIBRAW_JPEG)
	@mkdir -p bin_out/libraw
	$(CXX) $(LIBRAW_CXXFLAGS) -I$(LIBRAW_DIR)/src/decoders -c $< -o $@

LIBRAW_CONVERT_RGB_PATCH = 3rd_party/patches/libraw_convert_to_rgb_rows.patch
bin_out/libraw_patched/postprocessing_utils.cpp: $(LIBRAW_DIR)/src/postprocessing/postprocessing_utils.cpp $(LIBRAW_CONVERT_RGB_PATCH)
	@mkdir -p bin_out/libraw_patched
	rm -f $@ $@.tmp $@.rej
	patch -s -r $@.rej -o $@.tmp $< $(LIBRAW_CONVERT_RGB_PATCH) && mv -f $@.tmp $@

bin_out/libraw/postprocessing_utils.o: bin_out/libraw_patched/postprocessing_utils.cpp bin_out/.libraw_jpeg_$(LIBRAW_JPEG)
	@mkdir -p bin_out/libraw
	$(CXX) $(LIBRAW_CXXFLAGS) -I$(LIBRAW_DIR)/src/postprocessing -c $< -o $@

bin_out/.libraw_jpeg_$(LIBRAW_JPEG):
	mkdir -p bin_out
	rm -f bin_out/.libraw_jpeg_*
	touch $@

$(LIBRAW_LIB): $(LIBRAW_OBJS)
	rm -f $@
	ar rcs $@ $(LIBRAW_OBJS)

# The libraries consumers link after libraw.a, rewritten whenever they change (LIBRAW_JPEG), not only when LibRaw is
# rebuilt, so a build tree from before the pinned zlib does not keep linking the system's.
$(shell mkdir -p bin_out; printf '%s\n' "$(LIBRAW_LDLIBS)" | cmp -s - bin_out/libraw.ldlibs || \
        printf '%s\n' "$(LIBRAW_LDLIBS)" > bin_out/libraw.ldlibs)

libraw: $(LIBRAW_LIB)

# ----------------------------------------------------------------------
# Little-CMS 2 and zlib, pinned by the 3rd_party/lcms2 (2.14) and 3rd_party/zlib (1.3) submodules and built here as
# static libraries like LibRaw, so neg_process and the companion application transform colours and read and write
# compressed data with the same code on every machine instead of the system's liblcms2-dev and zlib1g-dev. Consumers
# include <lcms2.h> with $(LCMS2_INC) and <zlib.h> with $(ZLIB_INC) and link bin_out/liblcms2.a and bin_out/libz.a.
# Built at -O2 as distributions build them, with -ffp-contract=off as the rest of negicc.
# ----------------------------------------------------------------------
LCMS2_DIR = 3rd_party/lcms2
LCMS2_INC = -isystem $(LCMS2_DIR)/include
LCMS2_LIB = bin_out/liblcms2.a
ZLIB_DIR = 3rd_party/zlib
ZLIB_INC = -isystem $(ZLIB_DIR)
ZLIB_LIB = bin_out/libz.a
ifeq ($(wildcard $(LCMS2_DIR)/include/lcms2.h),)
    $(error Little-CMS submodule missing at $(LCMS2_DIR): run git submodule update --init --recursive)
endif
ifeq ($(wildcard $(ZLIB_DIR)/zlib.h),)
    $(error zlib submodule missing at $(ZLIB_DIR): run git submodule update --init --recursive)
endif
LCMS2_OBJS = $(patsubst $(LCMS2_DIR)/src/%.c,bin_out/lcms2/%.o,$(wildcard $(LCMS2_DIR)/src/*.c))
ZLIB_OBJS = $(addprefix bin_out/zlib/,adler32.o compress.o crc32.o deflate.o gzclose.o gzlib.o gzread.o gzwrite.o \
                                     infback.o inffast.o inflate.o inftrees.o trees.o uncompr.o zutil.o)
DEP_CFLAGS = -O2 -fPIC -ffp-contract=off -w
# zlib 1.3's zutil.h defines fdopen away on macOS (TARGET_OS_MAC), which breaks the SDK's <stdio.h>: defined as itself,
# it is left as it is (fixed in zlib 1.3.1).
ZLIB_DEFS = $(if $(filter Darwin,$(UNAME_S)),-Dfdopen=fdopen)

bin_out/lcms2/%.o: $(LCMS2_DIR)/src/%.c
	@mkdir -p bin_out/lcms2
	$(CC) $(DEP_CFLAGS) $(LCMS2_INC) -c $< -o $@

bin_out/zlib/%.o: $(ZLIB_DIR)/%.c
	@mkdir -p bin_out/zlib
	$(CC) $(DEP_CFLAGS) -D_LARGEFILE64_SOURCE=1 -DHAVE_HIDDEN $(ZLIB_DEFS) $(ZLIB_INC) -c $< -o $@

$(LCMS2_LIB): $(LCMS2_OBJS)
	rm -f $@
	ar rcs $@ $^

$(ZLIB_LIB): $(ZLIB_OBJS)
	rm -f $@
	ar rcs $@ $^

# libjpeg-turbo 3.2.1 and libtiff 4.7.2, pinned by the 3rd_party/libjpeg-turbo and 3rd_party/libtiff submodules and
# built here without their CMake builds: the headers those generate are written out in 3rd_party/config/ (Linux,
# 64-bit little-endian; libjpeg-turbo without SIMD). neg_process reads RGB TIFF and JPEG input with them.
JPEG_DIR = 3rd_party/libjpeg-turbo
JPEG_INC = -I3rd_party/config/libjpeg-turbo -I$(JPEG_DIR)/src
JPEG_LIB = bin_out/libjpeg.a
TIFF_DIR = 3rd_party/libtiff/libtiff
TIFF_INC = -I3rd_party/config/libtiff -I$(TIFF_DIR)
TIFF_LIB = bin_out/libtiff.a
ifeq ($(wildcard $(JPEG_DIR)/src/jpeglib.h),)
    $(error libjpeg-turbo submodule missing at $(JPEG_DIR): run git submodule update --init --recursive)
endif
ifeq ($(wildcard $(TIFF_DIR)/tiffio.h),)
    $(error libtiff submodule missing at $(TIFF_DIR): run git submodule update --init --recursive)
endif
# The library's sources as its CMakeLists.txt lists them (JPEG_SOURCES, with arithmetic coding), the 8-, 12- and
# 16-bit wrappers included.
JPEG_SRCS = $(addprefix $(JPEG_DIR)/src/,jcapimin.c jchuff.c jcicc.c jcinit.c jclhuff.c jcmarker.c jcmaster.c \
              jcomapi.c jcparam.c jcphuff.c jctrans.c jdapimin.c jdatadst.c jdatasrc.c jdhuff.c jdicc.c jdinput.c \
              jdlhuff.c jdmarker.c jdmaster.c jdphuff.c jdtrans.c jerror.c jfdctflt.c jmemmgr.c jmemnobs.c \
              jpeg_nbits.c jaricom.c jcarith.c jdarith.c) \
            $(filter-out %/template.c %/rdcolmap-% %/rdpng-% %/rdppm-% %/wrgif-% %/wrpng-% \
                         %/wrppm-%,$(wildcard $(JPEG_DIR)/src/wrapper/*.c))
JPEG_OBJS = $(patsubst $(JPEG_DIR)/src/%.c,bin_out/libjpeg/%.o,$(JPEG_SRCS))
TIFF_OBJS = $(patsubst $(TIFF_DIR)/%.c,bin_out/libtiff/%.o,$(filter-out %/tif_win32.c,$(wildcard $(TIFF_DIR)/tif_*.c)))

bin_out/libjpeg/%.o: $(JPEG_DIR)/src/%.c
	@mkdir -p $(dir $@)
	$(CC) $(DEP_CFLAGS) $(JPEG_INC) -c $< -o $@

bin_out/libtiff/%.o: $(TIFF_DIR)/%.c
	@mkdir -p bin_out/libtiff
	$(CC) $(DEP_CFLAGS) -DALLOW_TIFF_NON_EXT_ALLOC_FUNCTIONS $(TIFF_INC) $(JPEG_INC) $(ZLIB_INC) -c $< -o $@

$(JPEG_LIB): $(JPEG_OBJS)
	rm -f $@
	ar rcs $@ $^

$(TIFF_LIB): $(TIFF_OBJS)
	rm -f $@
	ar rcs $@ $^

deps: $(LCMS2_LIB) $(ZLIB_LIB) $(JPEG_LIB) $(TIFF_LIB)

# Header-only libraries: nlohmann/json 3.11.3 and argparse, pinned by the 3rd_party/json and 3rd_party/argparse
# submodules and included as "nlohmann/json.hpp" and "argparse/argparse.hpp".
JSON_INC = -isystem 3rd_party/json/single_include
ARGPARSE_INC = -isystem 3rd_party/argparse/include

# ----------------------------------------------------------------------
# DINOv3 C++ Inference Engine & Library
# ----------------------------------------------------------------------
ARCH := $(shell uname -m)
STATIC ?= 0

# ONNX Runtime. By default it is built from the 3rd_party/onnxruntime submodule (3rd_party/README.md) into
# bin_out/libonnxruntime.a and linked in, so neg_process needs no ONNX Runtime library beside it. ORT_DIR=<folder>
# links a prebuilt ONNX Runtime's shared library instead, from a folder in its release layout (include/ and
# lib/libonnxruntime.so, or lib/<arch>/libonnxruntime.so where the folder has that); the binary finds the library
# through its run path. ORT_LIB_DIR=<folder> names the library's folder when it is elsewhere.
ORT_DIR ?=
ORT_SRC_DIR = 3rd_party/onnxruntime
ORT_BUILD_DIR = bin_out/onnxruntime
ORT_STATIC_LIB = bin_out/libonnxruntime.a
# n when make runs with -n (make's one-letter options are MAKEFLAGS' first word, which then has no leading dash).
ORT_DRY_RUN = $(findstring n,$(filter-out -%,$(firstword $(MAKEFLAGS))))
ORT_CMAKE_TARGETS = onnxruntime_session onnxruntime_optimizer onnxruntime_providers onnxruntime_lora \
                    onnxruntime_framework onnxruntime_graph onnxruntime_util onnxruntime_mlas \
                    onnxruntime_common onnxruntime_flatbuffers model_package \
                    onnx onnx_proto libprotobuf-lite re2 flatbuffers cpuinfo

# The goals that do not use ONNX Runtime: on macOS they run without ORT_DIR.
ORT_FREE_GOALS = clean clean_lib clean_all libraw deps dinov3_model
ifeq ($(ORT_DIR)$(UNAME_S),Darwin)
    ifneq ($(filter-out $(ORT_FREE_GOALS),$(or $(MAKECMDGOALS),all)),)
        $(error On macOS give ORT_DIR=<folder>, a prebuilt ONNX Runtime for macOS (onnxruntime-osx-arm64-<version> \
                from ONNX Runtime's GitHub releases, the version 3rd_party/README.md pins))
    endif
else ifeq ($(ORT_DIR),)
    ORT_INC = -isystem $(ORT_SRC_DIR)/include/onnxruntime/core/session
    ORT_DEPS = $(ORT_STATIC_LIB)
    ORT_LDFLAGS = $(ORT_STATIC_LIB) -ldl -lpthread -lrt -Wl,--gc-sections -Wl,-z,noexecstack
else
    ORT_INC = -isystem $(ORT_DIR)/include
    # ONNX Runtime's release archives (Linux and macOS) hold the library in lib/; a folder with lib/aarch64/ or
    # lib/x86_64/ holding it, as this Makefile once required on Linux, is still taken.
    ORT_ARCH_LIB_DIR = $(ORT_DIR)/lib/$(if $(filter aarch64,$(ARCH)),aarch64,x86_64)
    ifeq ($(UNAME_S),Darwin)
        ORT_LIB_DIR ?= $(ORT_DIR)/lib
    else ifneq ($(wildcard $(ORT_ARCH_LIB_DIR)/libonnxruntime.so*),)
        ORT_LIB_DIR ?= $(ORT_ARCH_LIB_DIR)
    else
        ORT_LIB_DIR ?= $(ORT_DIR)/lib
    endif
    # The run path is the library's directory, relative to the binary when ORT_LIB_DIR is a relative path.
    ifneq ($(filter /%,$(ORT_LIB_DIR)),)
        ORT_RPATH = -Wl,-rpath,'$(ORT_LIB_DIR)'
    else
        ORT_RPATH = -Wl,-rpath,'$(if $(filter Darwin,$(UNAME_S)),@loader_path,$$ORIGIN)/../$(ORT_LIB_DIR)'
    endif
    ORT_DEPS =
    ORT_LDFLAGS = -L$(ORT_LIB_DIR) -lonnxruntime $(ORT_RPATH)
endif

# STATIC=1 also links the compiler's runtime libraries in (libstdc++, libgcc and OpenMP's libgomp), so that the binary
# needs no library beyond the C library (libc, libm): the release build. The objects are still compiled with -fopenmp;
# the link takes libgomp.a in place of -fopenmp's libgomp.so. --exclude-libs keeps the runtimes' symbols out of the
# binary's dynamic symbol table, so that a shared ONNX Runtime (ORT_DIR) binds only to the system's libstdc++ and
# libgcc_s and never to the copies linked in here. On macOS STATIC=1 links Homebrew's static libomp.a in place of
# libomp.dylib (libc++ is the system's), so that the binary needs no Homebrew library.
ifeq ($(STATIC)$(UNAME_S),1Darwin)
    NP_LINK_OPENMP = $(LIBOMP_PREFIX)/lib/libomp.a
else ifeq ($(STATIC),1)
    NP_LINK_OPENMP = $(shell $(CXX) -print-file-name=libgomp.a) -pthread -static-libstdc++ -static-libgcc \
                     -Wl,--exclude-libs,ALL
else ifeq ($(STATIC),0)
    NP_LINK_OPENMP = $(OPENMP_LDFLAGS)
else
    $(error STATIC must be 0 or 1, got '$(STATIC)')
endif

# The submodule's source, fetched when it is not checked out (.gitmodules leaves it out of a plain git submodule
# update). One rule fetches it, so a parallel make runs one fetch: the build stamp (for the headers) and the static
# library below wait for it.
ORT_SRC = $(ORT_SRC_DIR)/cmake/CMakeLists.txt
$(ORT_SRC):
	git submodule update --init --checkout --depth 1 $(ORT_SRC_DIR)

# ONNX Runtime's static archives, built with CMake from the submodule and joined into one archive. CMake fetches the
# libraries ONNX Runtime builds on into bin_out/onnxruntime/_deps (onnx, protobuf, abseil, re2, flatbuffers, cpuinfo
# and header-only ones); the release archive carries their licence notices (3rd_party/NOTICES). Telemetry is off, as
# by default: the build then has no telemetry code.
$(ORT_STATIC_LIB): | $(ORT_SRC)
	$(CMAKE) -S $(ORT_SRC_DIR)/cmake -B $(ORT_BUILD_DIR) \
	    -DCMAKE_BUILD_TYPE=Release \
	    -Donnxruntime_BUILD_SHARED_LIB=OFF \
	    -Donnxruntime_BUILD_UNIT_TESTS=OFF \
	    -Donnxruntime_ENABLE_PYTHON=OFF \
	    -Donnxruntime_USE_TELEMETRY=OFF \
	    -Wno-dev
	# The jobs make was given: the line runs as a recursive make (+), so CMake's make joins this make's jobserver and
	# the whole build, ONNX Runtime included, runs at most the -j given; without -j, one job. Each job can take about
	# 0.5 GB (README.md, Build). CMAKE_BUILD_PARALLEL_LEVEL, CMake's own variable, sets the count instead. A + line runs
	# even under make -n, so there it only prints (ORT_DRY_RUN: n among make's one-letter options).
	+[ -n "$(ORT_DRY_RUN)" ] || $(CMAKE) --build $(ORT_BUILD_DIR) --config Release --target $(ORT_CMAKE_TARGETS)
	rm -f $@
	{ echo "CREATE $@"; \
	  find $(ORT_BUILD_DIR) -name '*.a' ! -name 'libprotobuf.a' ! -name 'libprotoc.a' | sort | \
	    while read -r a; do echo "ADDLIB $$a"; done; \
	  echo "SAVE"; echo "END"; } | $(AR) -M
	ranlib $@

onnxruntime: $(ORT_STATIC_LIB)

NVCC := $(shell which nvcc 2>/dev/null)
ifeq ($(NVCC),)
    ifneq ($(wildcard /usr/local/cuda/bin/nvcc),)
        NVCC := /usr/local/cuda/bin/nvcc
    else ifneq ($(wildcard /usr/local/cuda-12.6/bin/nvcc),)
        NVCC := /usr/local/cuda-12.6/bin/nvcc
    endif
endif

USE_CUDA ?= $(if $(NVCC),1,0)

# The bundle search's passes on the GPU (render_gpu.cu, and the debayers of debayer.cu) with USE_CUDA=1: nvcc for the
# device's compute capability (CUDA_ARCH, the major and minor digits: 87 for the Jetson Orin, 86 for an RTX 30 card, 89
# for an RTX 40), with PTX beside the code so a newer device compiles it when the program starts; an older one does not
# run them, and the passes stay on the CPU with a warning (gpu_device_available). --fmad=false as the host's
# -ffp-contract=off, so both round the pipeline's stages alike (render_gpu.h gpu_render; without CUDA render_cpu.cc and
# debayer.cc have stubs).
CUDA_ARCH ?= 87
TRT_INC ?= -I/usr/include/$(ARCH)-linux-gnu
TRT_LIBS ?= -L/usr/lib/$(ARCH)-linux-gnu -lnvinfer

ifeq ($(USE_CUDA),1)
    ifeq ($(NVCC),)
        $(error USE_CUDA=1 but nvcc was not found; install CUDA or build with USE_CUDA=0)
    endif
    CUDA_INC = -I/usr/local/cuda/include -I/usr/local/cuda-12.6/include
    CUDA_LIBS = -L/usr/local/cuda/lib64 -L/usr/local/cuda/targets/aarch64-linux/lib \
                -L/usr/local/cuda-12.6/targets/aarch64-linux/lib -lcudart
    DINOV3_EXTRA_INC = -DNEGICC_USE_CUDA=1 $(CUDA_INC) $(TRT_INC)
    DINOV3_EXTRA_LIBS = $(CUDA_LIBS) $(TRT_LIBS)
else ifeq ($(USE_CUDA),0)
    DINOV3_EXTRA_INC =
    DINOV3_EXTRA_LIBS =
else
    $(error USE_CUDA must be 0 or 1, got '$(USE_CUDA)')
endif

# A change of USE_CUDA, of ONNX Runtime static or shared (ORT_DIR), of STATIC or (on a CUDA build) of CUDA_ARCH rebuilds
# everything.
BUILD_STAMP = bin_out/.use_cuda_$(USE_CUDA)$(if $(filter 1,$(USE_CUDA)),_arch_$(CUDA_ARCH))_static_$(if $(ORT_DIR),0,1)$(if \
              $(filter 1,$(STATIC)),_runtime)

$(BUILD_STAMP): | $(if $(ORT_DIR),,$(ORT_SRC))
	mkdir -p bin_out
	rm -f bin_out/.use_cuda_*
	touch $@

DINOV3_CXXFLAGS = -std=c++17 -O3 -fPIC $(OPENMP_CFLAGS) -ffp-contract=off -fsigned-char -Wall -Wextra -Isrc -Iinclude \
                  $(LCMS2_INC) $(LIBRAW_INC) $(ZLIB_INC) $(JSON_INC) $(ORT_INC) $(DINOV3_EXTRA_INC)

# The headers, for the rules' prerequisites: the stage headers that need only the standard library (CORE_HDRS), and
# include/negicc.h with the rest of the library's (NEGICC_HDRS) and neg_process's own (NP_HDRS, below).
# debayer.cu and render_gpu.cu include only the headers of their passes (GPU_PASSES_HDRS).
GPU_PASSES_HDRS = src/convert/color_chain.h src/common.h src/preprocess/debayer.h src/preprocess/flat_field.h \
                  src/preprocess/frame_detector.h src/preprocess/gpu_common.h src/convert/render_cpu.h \
                  src/convert/render_gpu.h src/preprocess/rgb_view.h
CORE_HDRS = $(GPU_PASSES_HDRS) src/convert/row_kernel.h src/convert/clut_fit.h src/profiles/input_curves.h \
            src/search/fit_curves.h src/search/fit_clut.h src/search/tone_stage.h src/preprocess/film_base.h \
            src/profiles/embedded_data.h src/input/camera_anchor.h
NEGICC_HDRS = include/negicc.h $(CORE_HDRS) src/input/raw_input.h src/input/rgb_input.h \
              src/profiles/profile_bundle.h src/search/dinov3_engine.h src/convert/preview_renderer.h \
              src/convert/full_converter.h src/search/search_common.h src/search/scene_search.h \
              src/search/print_search.h src/print/density.h src/print/print_material.h src/print/grey_balance.h \
              src/print/film_stock.h src/print/print_clf.h src/print/print_icc.h src/print/light_adapt.h \
              src/convert/skin_stage.h src/input/virtual_negative.h

# The library the companion application links (NEGICC_LIB): the DINOv3 engine and solver, and the conversion code
# shared with neg_process (profile bundles, cropping, flat field, zero-copy CFA pipeline, the conversion parameter
# search, the preview renderers, the full-resolution converter backends, the print materials and the print, with the
# print materials' data).
DINOV3_OBJS = bin_out/dinov3_engine.o bin_out/flat_field.o bin_out/rgb_view.o bin_out/render_cpu.o bin_out/clut_fit.o \
              bin_out/debayer.o bin_out/preview_renderer.o bin_out/full_converter.o bin_out/frame_detector.o \
              bin_out/film_base.o bin_out/tone_stage.o bin_out/skin_stage.o bin_out/profile_bundle.o \
              bin_out/search_common.o bin_out/scene_search.o bin_out/fit_curves.o bin_out/fit_clut.o \
              bin_out/print_search.o bin_out/density.o bin_out/print_material.o bin_out/grey_balance.o \
              bin_out/film_stock.o bin_out/print_icc.o bin_out/print_clf.o \
              bin_out/light_adapt.o bin_out/sp3000_looks.o bin_out/print_data_files.o

# The bundle search's passes on the GPU with USE_CUDA=1 (CUDA_ARCH, above).
ifeq ($(USE_CUDA),1)
DINOV3_OBJS += bin_out/debayer_cu.o bin_out/render_gpu.o
endif

bin_out/debayer_cu.o: src/preprocess/debayer.cu $(GPU_PASSES_HDRS) $(BUILD_STAMP)
	mkdir -p bin_out
	$(NVCC) -c src/preprocess/debayer.cu -o $@ -O3 --fmad=false -std=c++17 -Xcompiler -fPIC -Xcompiler -fsigned-char \
	    -Isrc \
	    -DNEGICC_CUDA_ARCH=$(CUDA_ARCH) -gencode arch=compute_$(CUDA_ARCH),code=[sm_$(CUDA_ARCH),compute_$(CUDA_ARCH)]

bin_out/render_gpu.o: src/convert/render_gpu.cu $(GPU_PASSES_HDRS) $(BUILD_STAMP)
	mkdir -p bin_out
	$(NVCC) -c src/convert/render_gpu.cu -o $@ -O3 --fmad=false -std=c++17 -Xcompiler -fPIC -Xcompiler -fsigned-char \
	    -Isrc \
	    -DNEGICC_CUDA_ARCH=$(CUDA_ARCH) -gencode arch=compute_$(CUDA_ARCH),code=[sm_$(CUDA_ARCH),compute_$(CUDA_ARCH)]

# The DINOv3 engine and the Auto solver, with the TensorRT runners with USE_CUDA=1 (which defines NEGICC_USE_CUDA),
# their stubs otherwise.
bin_out/dinov3_engine.o: src/search/dinov3_engine.cc $(NEGICC_HDRS) $(BUILD_STAMP)
	mkdir -p bin_out
	$(CXX) $(DINOV3_CXXFLAGS) -c src/search/dinov3_engine.cc -o $@

bin_out/flat_field.o: src/preprocess/flat_field.cc $(NEGICC_HDRS) $(BUILD_STAMP)
	mkdir -p bin_out
	$(CXX) $(DINOV3_CXXFLAGS) -I3rd_party -c src/preprocess/flat_field.cc -o $@

bin_out/rgb_view.o: src/preprocess/rgb_view.cc $(NEGICC_HDRS) $(BUILD_STAMP)
	mkdir -p bin_out
	$(CXX) $(DINOV3_CXXFLAGS) -c src/preprocess/rgb_view.cc -o $@

bin_out/debayer.o: src/preprocess/debayer.cc $(NEGICC_HDRS) $(BUILD_STAMP)
	mkdir -p bin_out
	$(CXX) $(DINOV3_CXXFLAGS) -c src/preprocess/debayer.cc -o $@

bin_out/render_cpu.o: src/convert/render_cpu.cc $(NEGICC_HDRS) $(BUILD_STAMP)
	mkdir -p bin_out
	$(CXX) $(DINOV3_CXXFLAGS) -c src/convert/render_cpu.cc -o $@

bin_out/clut_fit.o: src/convert/clut_fit.cc $(NEGICC_HDRS) $(BUILD_STAMP)
	mkdir -p bin_out
	$(CXX) $(DINOV3_CXXFLAGS) -c src/convert/clut_fit.cc -o $@

bin_out/preview_renderer.o: src/convert/preview_renderer.cc $(NEGICC_HDRS) $(BUILD_STAMP)
	mkdir -p bin_out
	$(CXX) $(DINOV3_CXXFLAGS) -c src/convert/preview_renderer.cc -o $@

bin_out/full_converter.o: src/convert/full_converter.cc $(NEGICC_HDRS) $(BUILD_STAMP)
	mkdir -p bin_out
	$(CXX) $(DINOV3_CXXFLAGS) -c src/convert/full_converter.cc -o $@

bin_out/profile_bundle.o: src/profiles/profile_bundle.cc $(NEGICC_HDRS) $(BUILD_STAMP)
	mkdir -p bin_out
	$(CXX) $(DINOV3_CXXFLAGS) -I3rd_party -c src/profiles/profile_bundle.cc -o $@

bin_out/search_common.o: src/search/search_common.cc $(NEGICC_HDRS) $(BUILD_STAMP)
	mkdir -p bin_out
	$(CXX) $(DINOV3_CXXFLAGS) -I3rd_party -c src/search/search_common.cc -o $@

bin_out/scene_search.o: src/search/scene_search.cc $(NEGICC_HDRS) $(BUILD_STAMP)
	mkdir -p bin_out
	$(CXX) $(DINOV3_CXXFLAGS) -I3rd_party -c src/search/scene_search.cc -o $@

bin_out/fit_curves.o: src/search/fit_curves.cc $(NEGICC_HDRS) $(BUILD_STAMP)
	mkdir -p bin_out
	$(CXX) $(DINOV3_CXXFLAGS) -I3rd_party -c src/search/fit_curves.cc -o $@

bin_out/fit_clut.o: src/search/fit_clut.cc $(NEGICC_HDRS) $(BUILD_STAMP)
	mkdir -p bin_out
	$(CXX) $(DINOV3_CXXFLAGS) -I3rd_party -c src/search/fit_clut.cc -o $@

bin_out/print_search.o: src/search/print_search.cc $(NEGICC_HDRS) $(BUILD_STAMP)
	mkdir -p bin_out
	$(CXX) $(DINOV3_CXXFLAGS) -I3rd_party -c src/search/print_search.cc -o $@

# The density output's encoding and metadata.
bin_out/density.o: src/print/density.cc $(NEGICC_HDRS) $(BUILD_STAMP)
	mkdir -p bin_out
	$(CXX) $(DINOV3_CXXFLAGS) -c src/print/density.cc -o $@

# A TriLED scan under another RGB light than the profile's.
bin_out/light_adapt.o: src/print/light_adapt.cc $(NEGICC_HDRS) $(BUILD_STAMP)
	mkdir -p bin_out
	$(CXX) $(DINOV3_CXXFLAGS) -c src/print/light_adapt.cc -o $@

# The print materials, with their data (print_data_files).
bin_out/print_material.o: src/print/print_material.cc src/print/cie_tables.h $(NEGICC_HDRS) \
                          3rd_party/picosha2/picosha2.h 3rd_party/colour/kinoton_75p.h 3rd_party/spektrafilm/kg3.h \
                          $(BUILD_STAMP)
	mkdir -p bin_out
	$(CXX) $(DINOV3_CXXFLAGS) -I3rd_party -DPRINT_EMBED_TABLE=$(PRINT_EMBED_TABLE) \
	    -DPRINT_EMBED_COUNT=$(PRINT_EMBED_COUNT) -c src/print/print_material.cc -o $@

# Generic grey-balance curve and print-balance density matrix synthesis from film_model / spektrafilm JSON.
bin_out/grey_balance.o: src/print/grey_balance.cc $(NEGICC_HDRS) $(BUILD_STAMP)
	mkdir -p bin_out
	$(CXX) $(DINOV3_CXXFLAGS) -c src/print/grey_balance.cc -o $@

# Built-in datasheet colour negative film stock discovery (3rd_party/spektrafilm/films/).
bin_out/film_stock.o: src/print/film_stock.cc $(NEGICC_HDRS) $(BUILD_STAMP)
	mkdir -p bin_out
	$(CXX) $(DINOV3_CXXFLAGS) -c src/print/film_stock.cc -o $@

# The print ICC: the print's table, its greys held neutral, its curves and the ICC built from them.
bin_out/print_icc.o: src/print/print_icc.cc $(NEGICC_HDRS) $(BUILD_STAMP)
	mkdir -p bin_out
	$(CXX) $(DINOV3_CXXFLAGS) -c src/print/print_icc.cc -o $@

# The print CLF of a density file.
bin_out/print_clf.o: src/print/print_clf.cc $(NEGICC_HDRS) $(BUILD_STAMP)
	mkdir -p bin_out
	$(CXX) $(DINOV3_CXXFLAGS) -c src/print/print_clf.cc -o $@

# The built-in looks that mimic the SP-3000 look: their data and their kind of print material.
bin_out/sp3000_looks.o: src/print/sp3000_looks.cc $(NEGICC_HDRS) $(BUILD_STAMP)
	mkdir -p bin_out
	$(CXX) $(DINOV3_CXXFLAGS) -I3rd_party -c src/print/sp3000_looks.cc -o $@


bin_out/libnegicc_dinov3.a: $(DINOV3_OBJS) $(BUILD_STAMP)
	mkdir -p bin_out
	rm -f $@
	ar rcs $@ $(DINOV3_OBJS)

lib: bin_out/libnegicc_dinov3.a $(LIBRAW_LIB) $(LCMS2_LIB) $(ZLIB_LIB) $(TIFF_LIB) $(JPEG_LIB) bin_out/.lib_links_alone

# The library links by itself: every symbol its objects use is defined in it or in the libraries it is linked with
# (LibRaw, libtiff, libjpeg, Little-CMS, zlib, ONNX Runtime), never only in neg_process's own sources, which the
# companion application does not link. An empty program links the whole archive; the stamp records that it linked.
ifeq ($(UNAME_S),Darwin)
    WHOLE_ARCHIVE = -Wl,-force_load,bin_out/libnegicc_dinov3.a
else
    WHOLE_ARCHIVE = -Wl,--whole-archive bin_out/libnegicc_dinov3.a -Wl,--no-whole-archive
endif
bin_out/.lib_links_alone: bin_out/libnegicc_dinov3.a $(LIBRAW_LIB) $(TIFF_LIB) $(JPEG_LIB) $(LCMS2_LIB) $(ZLIB_LIB) \
                          $(ORT_DEPS)
	echo 'int main() { return 0; }' | $(CXX) -x c++ - -x none -o bin_out/lib_links_alone \
	    $(WHOLE_ARCHIVE) $(LIBRAW_LIB) $(TIFF_LIB) $(JPEG_LIB) \
	    $(LCMS2_LIB) $(ZLIB_LIB) $(LIBRAW_LDLIBS) $(NP_LINK_OPENMP) $(ORT_LDFLAGS) $(DINOV3_EXTRA_LIBS)
	rm -f bin_out/lib_links_alone
	touch $@

GIT_VERSION ?= $(shell git describe --always --dirty --tags --exclude latest 2>/dev/null || echo "master")
# The version sidecar.o embeds, rewritten only when it changes: a build at another commit rebuilds sidecar.o, so
# the binary names the commit it was built from.
VERSION_STAMP = bin_out/.git_version
$(shell mkdir -p bin_out; printf '%s\n' '$(GIT_VERSION)' > $(VERSION_STAMP).tmp; \
        if ! cmp -s $(VERSION_STAMP).tmp $(VERSION_STAMP) 2>/dev/null; then \
            mv $(VERSION_STAMP).tmp $(VERSION_STAMP); \
        else \
            rm -f $(VERSION_STAMP).tmp; \
        fi)

# The film frame detector.
bin_out/frame_detector.o: src/preprocess/frame_detector.cc $(CORE_HDRS) $(BUILD_STAMP)
	mkdir -p bin_out
	$(CXX) -std=c++17 -O3 -fPIC $(OPENMP_CFLAGS) -ffp-contract=off -fsigned-char -Wall -Wextra -Isrc \
	    -c src/preprocess/frame_detector.cc -o $@

# The film base detector.
bin_out/film_base.o: src/preprocess/film_base.cc $(CORE_HDRS) $(BUILD_STAMP)
	mkdir -p bin_out
	$(CXX) -std=c++17 -O3 -fPIC $(OPENMP_CFLAGS) -ffp-contract=off -fsigned-char -Wall -Wextra -Isrc \
	    -c src/preprocess/film_base.cc -o $@

# The tone stage's curve, plan and clip check (neg_process and the companion application).
bin_out/tone_stage.o: src/search/tone_stage.cc $(NEGICC_HDRS) $(BUILD_STAMP)
	mkdir -p bin_out
	$(CXX) $(DINOV3_CXXFLAGS) -c src/search/tone_stage.cc -o $@

# The skin stage's mask and move (neg_process --skin).
bin_out/skin_stage.o: src/convert/skin_stage.cc $(NEGICC_HDRS) $(BUILD_STAMP)
	mkdir -p bin_out
	$(CXX) $(DINOV3_CXXFLAGS) -c src/convert/skin_stage.cc -o $@

# Data files built into neg_process: the profile bundles and the intent adapters, exported from the companion
# application, and the DINOv3 backbone: backbone.onnx (make dinov3_model), and in USE_CUDA=1 builds
# also its TensorRT engine (make dinov3_engine, on the machine that runs it), which falls back to the .onnx when it
# cannot be loaded. Without the backbone neg_process still builds, but converts only without the search: on a bundle
# with --target, -E, --gain_g and --gain_b and --tone_stage off (and --fit_curves off on white light); with --gain_g or
# --gain_b on an ICC profile. A print and a density output need it.
# USE_CUDA=1 builds also carry each adapter's TensorRT engine (make dinov3_engine): with the backbone's engine loaded,
# the adapter runs on TensorRT too, reading the backbone's tokens on the device (no CPU adapter behind a GPU backbone).
# models/neutral_head/neutral_head.bin is the neutral-patch head (NeutralHead, dinov3_engine.h) of the white-light
# curve fit's neutral anchors; models/tone_head/tone_head.bin the tone heads (ToneHead, dinov3_engine.h) of the
# tone stage (both lights); models/skin_head/skin_head.bin the skin head (SkinHead, dinov3_engine.h) of the skin stage
# (--skin).
# A USE_CUDA=1 build embeds an engine for the backbone (when it is there) and for every adapter: listed whether or
# not they exist, so that a missing or stale one stops the build (the rules after dinov3_engine).
BACKBONE_ONNX = $(wildcard models/dinov3-small/backbone.onnx)
ENGINE_FILES = $(if $(filter 1,$(USE_CUDA)),$(BACKBONE_ONNX:.onnx=.engine) \
                 $(patsubst %.onnx,%.engine,$(wildcard models/dinov3-small_*/adapter.onnx)))
EMBED_FILES = $(sort $(wildcard profiles/*/bundle.json profiles/*/*.icc \
                                models/dinov3-small_*/adapter.onnx models/neutral_head/neutral_head.bin \
                                models/tone_head/tone_head.bin models/skin_head/skin_head.bin)) \
              $(BACKBONE_ONNX) $(ENGINE_FILES)
# The print materials' and datasheet film stocks' data, built into the library (print_data_files, print_material.cc):
# the spektrafilm print profiles, the spektrafilm colour negative film profiles, and the tables of the looks that
# mimic the SP-3000 look.
PRINT_EMBED_FILES = $(sort $(wildcard 3rd_party/spektrafilm/profiles/*.json 3rd_party/spektrafilm/films/*.json \
                                      profiles/sp3000_looks/*.bin))

# The symbols of the embedded data, shared by bin_out/embedded_data.S and embedded_data.cc: EMBED_TABLE, an array of
# {name, data, size} entries (EmbeddedFile), and EMBED_COUNT, the number of entries. The print materials' data has its
# own, shared by bin_out/print_data.S and print_material.cc: PRINT_EMBED_TABLE and PRINT_EMBED_COUNT.
EMBED_TABLE = negicc_embedded_table
EMBED_COUNT = negicc_embedded_count
PRINT_EMBED_TABLE = negicc_print_data_table
PRINT_EMBED_COUNT = negicc_print_data_count

define newline


endef

# The sections and symbol names of the object format: ELF on Linux, Mach-O on macOS (where C symbols take a leading
# underscore and there is no GNU stack note).
ifeq ($(UNAME_S),Darwin)
    ASM_RODATA = __TEXT,__const
    ASM_RELRO = __DATA,__const
    ASM_SYM = _
    ASM_STACK_NOTE =
else
    ASM_RODATA = .rodata
    ASM_RELRO = .data.rel.ro, "aw"
    ASM_SYM =
    ASM_STACK_NOTE = .section .note.GNU-stack, "", %progbits
endif

# Embeds file $(3) as entry $(2) of table $(1): its bytes, a NUL byte after them (so text files parse in place) and its
# path, which is its name in the table.
define EMBED_FILE_ASM
    .section $(ASM_RODATA)
    .balign 16
$(1)_data_$(2):
    .incbin "$(3)"
$(1)_end_$(2):
    .byte 0
$(1)_name_$(2):
    .asciz "$(3)"

endef

# The files $(3) as table $(1), with their count as $(2): each file's entry, then the table. The entries are numbered
# 1 to the count, and none for no file (seq 1 0 on macOS, BSD's seq, counts down: 1 0).
define EMBED_TABLE_ASM
$(foreach i,$(if $(3),$(shell seq 1 $(words $(3)))),$(call EMBED_FILE_ASM,$(1),$(i),$(word $(i),$(3))))
    .section $(ASM_RELRO)
    .balign 8
    .globl $(ASM_SYM)$(1)
$(ASM_SYM)$(1):
$(foreach i,$(if $(3),$(shell seq 1 $(words $(3)))),    .quad $(1)_name_$(i), $(1)_data_$(i), \
                                   $(1)_end_$(i) - $(1)_data_$(i)$(newline))
    .globl $(ASM_SYM)$(2)
$(ASM_SYM)$(2):
    .quad $(words $(3))
    $(ASM_STACK_NOTE)
endef

bin_out:
	mkdir -p $@

# Track the list of embedded files so removing a file from profiles/ or models/ triggers regeneration of
# embedded_data.S.
EMBED_MANIFEST = bin_out/.embed_manifest
$(shell mkdir -p bin_out; printf '%s\n' $(EMBED_FILES) $(PRINT_EMBED_FILES) > $(EMBED_MANIFEST).tmp; \
        if ! cmp -s $(EMBED_MANIFEST).tmp $(EMBED_MANIFEST) 2>/dev/null; then \
            mv $(EMBED_MANIFEST).tmp $(EMBED_MANIFEST); \
        else \
            rm -f $(EMBED_MANIFEST).tmp; \
        fi)

bin_out/embedded_data.S: $(EMBED_FILES) $(EMBED_MANIFEST) Makefile $(BUILD_STAMP) | bin_out
	$(file > $@,$(call EMBED_TABLE_ASM,$(EMBED_TABLE),$(EMBED_COUNT),$(EMBED_FILES)))

bin_out/embedded_data_files.o: bin_out/embedded_data.S
	$(CC) -c $< -o $@

bin_out/print_data.S: $(PRINT_EMBED_FILES) $(EMBED_MANIFEST) Makefile $(BUILD_STAMP) | bin_out
	$(file > $@,$(call EMBED_TABLE_ASM,$(PRINT_EMBED_TABLE),$(PRINT_EMBED_COUNT),$(PRINT_EMBED_FILES)))

bin_out/print_data_files.o: bin_out/print_data.S
	$(CC) -c $< -o $@

bin_out/embedded_data.o: src/profiles/embedded_data.cc $(NEGICC_HDRS) Makefile $(BUILD_STAMP)
	mkdir -p bin_out
	$(CXX) $(DINOV3_CXXFLAGS) -I3rd_party -DEMBED_TABLE=$(EMBED_TABLE) -DEMBED_COUNT=$(EMBED_COUNT) \
	    -c src/profiles/embedded_data.cc -o $@

# neg_process's own sources: main.cc (main), options.cc (the command line), image_writer.cc, sidecar.cc, and the
# pipeline stage files (prepare.cc, analyse.cc, decode.cc, export.cc, virtual.cc), plus raw_input.cc and rgb_input.cc,
# its inputs and the film base capture (which the companion application compiles too). Not in the library the companion
# application links. Compiled alike, and with the library's -fsigned-char, so moving code between them, or between them
# and the library, leaves its meaning as it was.
NP_CXXFLAGS = -O3 -std=c++17 $(OPENMP_CFLAGS) -ffp-contract=off -fsigned-char -Wall -Wextra -Isrc -Iinclude -I3rd_party \
              $(LIBRAW_INC) $(LCMS2_INC) $(ZLIB_INC) $(JSON_INC) $(ARGPARSE_INC) $(ORT_INC) $(DINOV3_EXTRA_INC)
NP_SRCS = src/input/raw_input.cc src/input/rgb_input.cc src/output/image_writer.cc src/output/sidecar.cc \
          src/cli/options.cc src/cli/prepare.cc src/cli/analyse.cc src/cli/decode.cc src/cli/export.cc \
          src/cli/virtual.cc
NP_OBJS = $(patsubst %.cc,bin_out/%.o,$(notdir $(NP_SRCS)))
NP_HDRS = $(NEGICC_HDRS) src/cli/options.h src/output/image_writer.h src/output/sidecar.h src/cli/pipeline.h \
          src/cli/cli_internal.h 3rd_party/tiff_head.h 3rd_party/picosha2/picosha2.h

bin_out/main.o: src/cli/main.cc $(NP_HDRS) $(BUILD_STAMP)
	mkdir -p bin_out
	$(CXX) $(NP_CXXFLAGS) -c $< -o $@

bin_out/options.o: src/cli/options.cc $(NP_HDRS) $(BUILD_STAMP)
	mkdir -p bin_out
	$(CXX) $(NP_CXXFLAGS) -c $< -o $@

# image_writer.cc writes the skin overlay's JPEG with libjpeg-turbo.
bin_out/image_writer.o: src/output/image_writer.cc $(NP_HDRS) $(BUILD_STAMP)
	mkdir -p bin_out
	$(CXX) $(NP_CXXFLAGS) $(JPEG_INC) -c $< -o $@

# The version the TIFF, the sidecar and --version name.
bin_out/sidecar.o: src/output/sidecar.cc $(NP_HDRS) $(BUILD_STAMP) $(VERSION_STAMP)
	mkdir -p bin_out
	$(CXX) $(NP_CXXFLAGS) -DNEGICC_GIT_VERSION="\"$(GIT_VERSION)\"" -c $< -o $@

bin_out/prepare.o: src/cli/prepare.cc $(NP_HDRS) $(BUILD_STAMP)
	mkdir -p bin_out
	$(CXX) $(NP_CXXFLAGS) -c $< -o $@

bin_out/analyse.o: src/cli/analyse.cc $(NP_HDRS) $(BUILD_STAMP)
	mkdir -p bin_out
	$(CXX) $(NP_CXXFLAGS) -c $< -o $@

bin_out/decode.o: src/cli/decode.cc $(NP_HDRS) $(BUILD_STAMP)
	mkdir -p bin_out
	$(CXX) $(NP_CXXFLAGS) -c $< -o $@

bin_out/export.o: src/cli/export.cc $(NP_HDRS) $(BUILD_STAMP)
	mkdir -p bin_out
	$(CXX) $(NP_CXXFLAGS) -c $< -o $@

bin_out/virtual.o: src/cli/virtual.cc $(NP_HDRS) $(BUILD_STAMP)
	mkdir -p bin_out
	$(CXX) $(NP_CXXFLAGS) -c $< -o $@

bin_out/raw_input.o: src/input/raw_input.cc $(NP_HDRS) $(BUILD_STAMP)
	mkdir -p bin_out
	$(CXX) $(NP_CXXFLAGS) -c $< -o $@

# rgb_input.cc reads TIFF and JPEG files with libtiff and libjpeg-turbo.
bin_out/rgb_input.o: src/input/rgb_input.cc $(NP_HDRS) $(BUILD_STAMP)
	mkdir -p bin_out
	$(CXX) $(NP_CXXFLAGS) $(TIFF_INC) $(JPEG_INC) -c $< -o $@

NEG_PROCESS_OBJS = bin_out/embedded_data.o bin_out/embedded_data_files.o $(NP_OBJS)

neg_process: bin_out/neg_process

bin_out/neg_process: bin_out/main.o $(NEG_PROCESS_OBJS) bin_out/libnegicc_dinov3.a $(LIBRAW_LIB) $(TIFF_LIB) \
                     $(JPEG_LIB) $(LCMS2_LIB) $(ZLIB_LIB) $(ORT_DEPS) $(NP_HDRS) $(BUILD_STAMP) bin_out/.lib_links_alone
	mkdir -p bin_out
	@echo "ONNX Runtime: $(if $(ORT_DIR),shared from $(ORT_LIB_DIR),static from $(ORT_SRC_DIR))"
	$(CXX) -o $@ bin_out/main.o $(NEG_PROCESS_OBJS) \
	    bin_out/libnegicc_dinov3.a $(LIBRAW_LIB) $(TIFF_LIB) $(JPEG_LIB) $(LCMS2_LIB) $(ZLIB_LIB) -Isrc -Iinclude \
	    -I3rd_party $(LIBRAW_INC) $(LCMS2_INC) $(ZLIB_INC) $(JSON_INC) $(ARGPARSE_INC) $(ORT_INC) $(DINOV3_EXTRA_INC) \
	    $(LIBRAW_LDLIBS) -O3 -std=c++17 $(NP_LINK_OPENMP) -ffp-contract=off $(ORT_LDFLAGS) $(DINOV3_EXTRA_LIBS)
	@# The bundles built in are read back with the parser that converts with them: a bad export fails the build.
	@$@ --list_profiles > /dev/null || { rm -f $@; exit 1; }

# The DINOv3 backbone (shared by every film stock): exported from the pretrained weights with torch and
# transformers. DINOV3_SOURCE is a Hugging Face model id or a local model directory.
DINOV3_SOURCE ?= Tooony133/dinov3-vits16-pretrain-lvd1689m

dinov3_model:
	$(PYTHON) models/dinov3-small/export_dinov3_backbone.py --source $(DINOV3_SOURCE)

# The backbone's engine and one engine per intent adapter (models/dinov3-small_*/adapter.engine), on the device that
# runs them (engines are device-specific and not checked in). On the Orin Nano: about 41 s + 10 s per adapter.
dinov3_engine:
	$(PYTHON) models/dinov3-small/export_dinov3_backbone.py --engine-only \
	    --adapters $(wildcard models/dinov3-small_*/adapter.onnx)

# An engine missing, or older than the .onnx it is compiled from (it holds the earlier weights): a USE_CUDA=1 build
# that would embed it stops and asks for the engines.
ifeq ($(USE_CUDA),1)
models/dinov3-small_%/adapter.engine: models/dinov3-small_%/adapter.onnx
	@echo "$@ is missing or older than $<: run make dinov3_engine on this machine" >&2; exit 1
models/dinov3-small/backbone.engine: models/dinov3-small/backbone.onnx
	@echo "$@ is missing or older than $<: run make dinov3_engine on this machine" >&2; exit 1
endif

# The licence notices of the third-party items shipped in neg_process, copied into NOTICES_DIR for the release archive
# (make release_notices NOTICES_DIR=<dir>) as 3rd_party/NOTICES lists them. The shipped third-party items are every
# entry of 3rd_party/ (but README.md and NOTICES), every library ONNX Runtime's build fetched (the source folders
# bin_out/onnxruntime/_deps/*-src: it builds ONNX Runtime first when it is not built), every directory in models/ with
# a LICENSE or NOTICE file, and every profile bundle whose film_model block names a licence. With ORT_DIR, the
# prebuilt ONNX Runtime's folder (its notices cover the libraries in it) takes the place of 3rd_party/onnxruntime and
# the libraries its build fetched, and on macOS so does Homebrew's libomp; NOTICES names them @ORT_DIR@ and
# @LIBOMP_PREFIX@. The rows of the items a build does not ship are left out. It fails, copying nothing, when a row of
# NOTICES (the rows left out included) is not three non-empty tab-separated fields, one of the items has no row in
# NOTICES, a row names an item that is not there or a notice file that is missing, two rows give one name in the
# archive to two files, or a bundle's film_model name, source, licence or modification is not quoted in its notice; and
# it fails when a notice file cannot be copied. It runs with macOS's sed and grep as well as GNU's.
ifeq ($(ORT_DIR),)
    NOTICES_ORT_ITEMS = ls -d $(ORT_BUILD_DIR)/_deps/*-src
    NOTICES_NOT_SHIPPED = -e '^@ORT_DIR@' -e '^@LIBOMP_PREFIX@'
else
    NOTICES_ORT_ITEMS = printf '%s\n' '$(ORT_DIR)' $(if $(filter Darwin,$(UNAME_S)),'$(LIBOMP_PREFIX)')
    NOTICES_NOT_SHIPPED = -e "^3rd_party/onnxruntime$$t" -e '^$(ORT_BUILD_DIR)/_deps/' \
                          $(if $(filter Darwin,$(UNAME_S)),,-e '^@LIBOMP_PREFIX@')
endif
release_notices: $(if $(ORT_DIR),,$(ORT_STATIC_LIB))
	@test -n "$(NOTICES_DIR)" || { echo "make release_notices NOTICES_DIR=<dir>" >&2; exit 1; }
	@m=3rd_party/NOTICES; t=$$(printf '\t'); all=$$(grep -v '^#' $$m | grep .); \
	rows=$$(printf '%s\n' "$$all" | grep -v $(NOTICES_NOT_SHIPPED) | \
	        sed -e 's|@ORT_DIR@|$(ORT_DIR)|g' -e 's|@LIBOMP_PREFIX@|$(LIBOMP_PREFIX)|g'); \
	film() { sed -En "/^ \"film_model\": \{/,/^  \"wavelength_nm\"/s/^  \"(name|source|licence|modified)\": \"(.*)\",?\$$/\1$$t\2/p" "$$1"; }; \
	shipped=$$( { ls -d 3rd_party/* | grep -vxF -e 3rd_party/README.md -e 3rd_party/NOTICES \
	                  $(if $(ORT_DIR),-e 3rd_party/onnxruntime); \
	              $(NOTICES_ORT_ITEMS); \
	              ls -d models/*/LICENSE* models/*/NOTICE* | xargs -n1 dirname; \
	              for b in profiles/*/bundle.json; do film $$b | grep -q '^licence' && echo $$b; done; } | sort -u); \
	listed=$$(printf '%s\n' "$$rows" | cut -f1 | sort -u); \
	errors=$$(printf '%s\n' "$$all" | grep -v "^[^$$t][^$$t]*$$t[^$$t][^$$t]*$$t[^$$t][^$$t]*\$$" | \
	        sed "s|^|$$m: not three non-empty tab-separated fields: |"; \
	    printf '%s\n' "$$shipped" | grep -vxF "$$listed" | sed "s|$$|: shipped in neg_process, but $$m gives it no notice|"; \
	    printf '%s\n' "$$listed" | grep -vxF "$$shipped" | sed "s|$$|: listed in $$m, but not a shipped third-party item|"; \
	    printf '%s\n' "$$rows" | cut -f2,3 | sort -u | cut -f2 | sort | uniq -d | sed 's|$$|: two notice files take this name|'; \
	    printf '%s\n' "$$rows" | while IFS="$$t" read -r item src dst; do \
	        if [ ! -f "$$src" ]; then echo "$$item: its notice $$src is missing"; \
	        elif [ "$${item#profiles/}" != "$$item" ]; then film $$item | while IFS="$$t" read -r k v; do \
	            grep -qF -- "$$v" "$$src" || echo "$$item: the film_model $$k is not quoted in $$src"; done; fi; done); \
	if [ -n "$$errors" ]; then echo "$$errors" >&2; exit 1; fi; mkdir -p "$(NOTICES_DIR)"; \
	printf '%s\n' "$$rows" | cut -f2,3 | sort -u | while IFS="$$t" read -r src dst; do \
	    cp "$$src" "$(NOTICES_DIR)/$$dst" || exit 1; echo "$$dst <- $$src"; done

# ----------------------------------------------------------------------
# The C++ unit tests (tests/*.cc): make test builds them into bin_out/tests/ and runs each from the tree's root (they
# read its profiles/ and models/); make bin_out/tests/<name> builds one. They are built with AddressSanitizer and
# UndefinedBehaviorSanitizer, and so are the library's and neg_process's sources they call (TEST_SRCS, compiled into
# bin_out/tests/obj/ and kept in a thin archive, from which each test links what it uses), on the CPU only. The data
# neg_process and the library embed (embedded_data_files.o, print_data_files.o) hold no code and are linked as built.
# ----------------------------------------------------------------------
TEST_OUT = bin_out/tests
TEST_CXXFLAGS_NOSAN = -std=c++17 -O2 $(OPENMP_CFLAGS) -ffp-contract=off -fsigned-char -Wall -Wextra -Isrc -Iinclude \
                      -I3rd_party $(LIBRAW_INC) $(LCMS2_INC) $(ZLIB_INC) $(JSON_INC) $(ORT_INC)
TEST_CXXFLAGS = $(TEST_CXXFLAGS_NOSAN) -fsanitize=address,undefined,float-cast-overflow
TEST_SRCS = $(filter-out src/cli/main.cc,$(wildcard src/*/*.cc))
TEST_OBJS = $(patsubst %.cc,$(TEST_OUT)/obj/%.o,$(notdir $(TEST_SRCS)))
TEST_LIB = $(TEST_OUT)/libnegicc_asan.a
TEST_LIBS = bin_out/embedded_data_files.o bin_out/print_data_files.o $(LIBRAW_LIB) $(TIFF_LIB) $(JPEG_LIB) \
            $(LCMS2_LIB) $(ZLIB_LIB) $(ORT_DEPS)
TEST_LDFLAGS = $(filter-out $(ORT_DEPS),$(TEST_LIBS)) $(LIBRAW_LDLIBS) $(ORT_LDFLAGS)
TESTS = $(patsubst tests/%.cc,%,$(wildcard tests/*_test.cc))
TEST_AR_FLAGS = rcsT
# macOS: its ar has no thin archives, OpenMP is linked by name, and ort_worker_reserve_test reads Linux's /proc.
ifeq ($(UNAME_S),Darwin)
    TEST_AR_FLAGS = rcs
    TEST_LDFLAGS += $(OPENMP_LDFLAGS)
    TESTS := $(filter-out ort_worker_reserve_test,$(TESTS))
endif
vpath %.cc $(sort $(dir $(TEST_SRCS)))

$(TEST_OUT)/obj/%.o: %.cc $(NP_HDRS) $(BUILD_STAMP)
	@mkdir -p $(dir $@)
	$(CXX) $(TEST_CXXFLAGS) $(TIFF_INC) $(JPEG_INC) $(ARGPARSE_INC) -DPRINT_EMBED_TABLE=$(PRINT_EMBED_TABLE) \
	    -DPRINT_EMBED_COUNT=$(PRINT_EMBED_COUNT) -DEMBED_TABLE=$(EMBED_TABLE) -DEMBED_COUNT=$(EMBED_COUNT) \
	    $(TEST_OBJ_DEFS) -c $< -o $@

# The version sidecar.cc names, as in bin_out/sidecar.o.
$(TEST_OUT)/obj/sidecar.o: $(VERSION_STAMP)
$(TEST_OUT)/obj/sidecar.o: TEST_OBJ_DEFS = -DNEGICC_GIT_VERSION="\"$(GIT_VERSION)\""

$(TEST_LIB): $(TEST_OBJS)
	rm -f $@
	ar $(TEST_AR_FLAGS) $@ $^

$(TEST_OUT)/%_test: tests/%_test.cc $(TEST_LIB) $(TEST_LIBS) $(NP_HDRS)
	$(CXX) $(TEST_CXXFLAGS) $< $(TEST_LIB) $(TEST_LDFLAGS) -o $@

# The input checks of the decode and the search include raw_input.cc and rgb_input.cc (the white-light preparation and
# the XMP check are file-local) and compile the search, the bundle loader, the renderers and the tone stage with them,
# all stopped as well by a float converted to an int out of its range (float-cast-overflow is not in the sanitizer's
# undefined set).
TEST_DECODE_SRCS = src/search/dinov3_engine.cc src/search/search_common.cc src/search/scene_search.cc \
                   src/search/fit_curves.cc src/convert/clut_fit.cc src/search/fit_clut.cc src/search/print_search.cc \
                   src/profiles/profile_bundle.cc src/convert/preview_renderer.cc src/search/tone_stage.cc
$(TEST_OUT)/decode_inputs_test: tests/decode_inputs_test.cc $(TEST_DECODE_SRCS) $(TEST_LIB) $(TEST_LIBS) $(NP_HDRS)
	$(CXX) $(TEST_CXXFLAGS) $(TIFF_INC) $(JPEG_INC) $< $(TEST_DECODE_SRCS) $(TEST_LIB) \
	    $(TEST_LDFLAGS) -o $@

# ONNX Runtime's workers reserved before its session: built without the sanitizers, whose shadow memory does not fit
# the address-space limit the test sets, and linked against the library as a caller links it. The library holds
# print_data_files.o, so it is not linked a second time.
$(TEST_OUT)/ort_worker_reserve_test: tests/ort_worker_reserve_test.cc bin_out/libnegicc_dinov3.a $(TEST_LIBS) $(NP_HDRS)
	@mkdir -p $(TEST_OUT)
	$(CXX) $(TEST_CXXFLAGS_NOSAN) $(DINOV3_EXTRA_INC) $< bin_out/libnegicc_dinov3.a \
	    $(filter-out bin_out/print_data_files.o,$(TEST_LDFLAGS)) $(DINOV3_EXTRA_LIBS) -lpthread -o $@

test: $(addprefix $(TEST_OUT)/,$(TESTS))
	set -e; for t in $(TESTS); do echo "== $$t"; ./$(TEST_OUT)/$$t; done

# clean and clean_lib remove negicc's own build (the library, its objects, the tests); clean_all also the third-party
# libraries (LibRaw, Little-CMS, zlib, libtiff, libjpeg-turbo and ONNX Runtime, whose build takes the longest).
clean: clean_lib

clean_lib:
	rm -f bin_out/*.o bin_out/libnegicc_dinov3.a bin_out/*.S bin_out/.use_cuda_* bin_out/.lib_links_alone \
	      $(EMBED_MANIFEST) $(VERSION_STAMP)
	rm -rf $(TEST_OUT)

clean_all: clean_lib
	rm -rf bin_out/libraw bin_out/libraw_patched bin_out/libraw.a bin_out/libraw.ldlibs bin_out/.libraw_jpeg_* bin_out/lcms2 bin_out/zlib \
	       bin_out/libjpeg bin_out/libtiff bin_out/onnxruntime bin_out/libonnxruntime.a bin_out/liblcms2.a \
	       bin_out/libz.a bin_out/libjpeg.a bin_out/libtiff.a
	rm -f bin_out/neg_process
