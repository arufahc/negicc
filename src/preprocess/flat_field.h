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

// The scan flat field: the gain lookup of the CPU and CUDA decodes, and the gain grid (negicc.h includes it).

#ifndef NEGICC_FLAT_FIELD_H
#define NEGICC_FLAT_FIELD_H

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <tuple>
#include <vector>

// ====================================================================================================================
// Flat field: the gain lookup of the CPU and CUDA decodes, and the gain grid
// ====================================================================================================================

// Scan flat field: the gain lookup shared by the CPU and CUDA decodes (flat_divide), and the gain grid measured on
// the empty gate (FlatField).

// --------------------------------------------------------------------------------------------------------------------
// Gain lookup
// Flat-field gain lookup shared by FlatField::apply (CPU) and the fused crop + flat debayers (CPU and CUDA).
//
// One function, flat_divide, holds the arithmetic, so a decode that applies the flat while it is cut out of the
// sensor (the fused path) gives the same bits as decoding the whole frame, applying the flat, then cutting it:
// both evaluate the same float expressions in the same order. The CPU is built with -ffp-contract=off and nvcc with
// --fmad=false, and float division is IEEE round-to-nearest on both, so CPU and GPU agree bit for bit as well.
// --------------------------------------------------------------------------------------------------------------------

#ifdef __CUDACC__
#define NEGICC_FLAT_HD __host__ __device__ __forceinline__
#else
#define NEGICC_FLAT_HD inline
#endif

namespace negicc {

// The flat's gain grid and its per-axis lookup tables for one decode size (FlatField::tables), as plain pointers
// (host or device-visible). Frame pixel (fx, fy) of that decode lies between grid rows ay_i[fy] and ay_i[fy] + 1
// (weight ay_t[fy] of the upper one) and grid columns ax_i[fx] and ax_i[fx] + 1 (weight ax_t[fx]). gain == nullptr:
// no flat field.
struct FlatSampleArgs {
    const float* gain = nullptr;  // grid_h * grid_w * 3 floats, row-major RGB
    int grid_w = 0;
    const int* ax_i = nullptr;    // frame width entries
    const float* ax_t = nullptr;
    const int* ay_i = nullptr;    // frame height entries
    const float* ay_t = nullptr;
};

// The range of a flat field's gains (FlatField refuses others): within it flat_divide cannot cancel a gain to 0.
constexpr float kFlatGainMin = 1.0f / 64.0f;
constexpr float kFlatGainMax = 64.0f;

// Divides pixel (fx, fy) of the decode by its gain, rounded once to the nearest integer (ties to even) and clamped to
// 65535: bilinear in the grid, first along y (each grid column), then along x.
NEGICC_FLAT_HD void flat_divide(const FlatSampleArgs& f, int fx, int fy, uint16_t px[3]) {
    const float ty = f.ay_t[fy];
    const float* g0 = f.gain + (size_t)f.ay_i[fy] * f.grid_w * 3;
    const float* g1 = g0 + (size_t)f.grid_w * 3;
    const int k = f.ax_i[fx] * 3;
    const float tx = f.ax_t[fx];
    for (int c = 0; c < 3; ++c) {
        const float lo = g0[k + c] + (g1[k + c] - g0[k + c]) * ty;
        const float hi = g0[k + 3 + c] + (g1[k + 3 + c] - g0[k + 3 + c]) * ty;
        const float gain = lo + (hi - lo) * tx;
#ifdef __CUDA_ARCH__
        const float v = rintf((float)px[c] / gain);
        px[c] = (uint16_t)fminf(v, 65535.0f);
#else
        const float v = std::nearbyint((float)px[c] / gain);
        px[c] = (uint16_t)std::min(v, 65535.0f);
#endif
    }
}

}  // namespace negicc

// --------------------------------------------------------------------------------------------------------------------
// Flat field
// Scan flat field: the light + lens gain measured on the empty gate, applied to decodes in sensor coordinates.
// --------------------------------------------------------------------------------------------------------------------

namespace negicc {

// A coarse per-channel gain grid in half-size sensor coordinates (LibRaw user_flip = 0, before any crop / rotate /
// flip): block (i, j) covers half-size pixels [i*block, (i+1)*block) x [j*block, (j+1)*block), its centre carries the
// gain, and pixels between centres are bilinear (clamped at the edges), as scan_flat_field.gain_sample does in Python.
// Gains are normalised to 1 at the sensor centre; a decode is divided by them. Immutable once built.
class FlatTables;

class FlatField {
public:
    // gain: grid_h * grid_w * 3 floats, row-major RGB. half_w / half_h: the half-size decode the grid was measured on.
    FlatField(std::vector<float> gain, int grid_h, int grid_w, int block, int half_w, int half_h, std::string id);

    int grid_w() const { return m_gw; }
    int grid_h() const { return m_gh; }
    int block() const { return m_block; }
    int half_w() const { return m_half_w; }
    int half_h() const { return m_half_h; }
    const std::string& id() const { return m_id; }
    const std::vector<float>& gain() const { return m_gain; }

    // Divides an interleaved u16 RGB decode in place (computed in float, rounded once, clamped to 65535).
    // half: the decode is half-size (else full-size, sampled at half-size coordinates (x + 0.5) / 2 - 0.5).
    // Before dividing, counts pixels with any channel >= clip_level; returns that count.
    // Throws std::invalid_argument if the decode size does not match the size the grid was measured on, or rgb is null.
    size_t apply(uint16_t* rgb, int width, int height, bool half, uint16_t clip_level) const;

    // Divides a full-size CFA mosaic in place, before any demosaic (the white-light decode): photosite (x, y) is
    // divided by the gain of its own colour, pattern[(y % 6) * 6 + x % 6] (0 = R, 1 = G, 2 = B; a 2x2 Bayer or a
    // 6x6 X-Trans pattern), sampled at half-size coordinates as apply() samples a full-size decode. pitch: u16 per
    // row of cfa. Throws std::invalid_argument if width / 2 x height / 2 is not the size the grid was measured on,
    // if cfa or pattern is null, or if pitch is below width (rows would overlap).
    void apply_cfa(uint16_t* cfa, size_t pitch, int width, int height, const uint8_t pattern[36]) const;

    // The gain grid and the lookup tables of a width x height decode (half: half-size, else full-size), in host or
    // GPU-visible memory, for flat_divide in the fused crop + flat debayers. Built once per size and kept while the
    // FlatField lives (a few hundred kB). Throws std::invalid_argument as apply() for a decode of another size.
    std::shared_ptr<const FlatTables> tables(int width, int height, bool half) const;

private:
    std::vector<float> m_gain;
    int m_gh, m_gw, m_block, m_half_w, m_half_h;
    std::string m_id;
    mutable std::mutex m_tables_mutex;
    mutable std::map<std::tuple<int, int, bool>, std::shared_ptr<const FlatTables>> m_tables;
};

// Optional custom allocator hook for FlatTables (used by the companion application to place tables in GPU-visible
// pinned memory).
using FlatTableAllocFn = void* (*)(size_t bytes, void** device_ptr_out);
using FlatTableFreeFn = void (*)(void* host_ptr, size_t bytes);
void set_flat_table_allocator(FlatTableAllocFn alloc_fn, FlatTableFreeFn free_fn);

// The gain grid and per-axis lookup tables of one decode size in one allocation (FlatField::tables):
// host() for the CPU, device() for CUDA kernels (the mapped alias; equal to host() without a GPU).
class FlatTables {
public:
    FlatTables(const std::vector<float>& gain, int grid_w, int grid_h, int block, int width, int height, bool half);
    ~FlatTables();
    FlatTables(const FlatTables&) = delete;
    FlatTables& operator=(const FlatTables&) = delete;
    const FlatSampleArgs& host() const { return m_host; }
    const FlatSampleArgs& device() const { return m_device; }
    // host()'s tables are one block of host_bytes() at host_block(), for a caller that copies them (to a device) and
    // points a FlatSampleArgs at the copy: every pointer of host() moved by the copy's offset.
    const void* host_block() const { return m_block; }
    size_t host_bytes() const { return m_bytes; }

private:
    void* m_block = nullptr;
    size_t m_bytes = 0;
    FlatSampleArgs m_host, m_device;
};

using FlatFieldPtr = std::shared_ptr<const FlatField>;

// Pixels of an interleaved u16 RGB image with any channel >= clip_level (0 for a null image).
size_t count_clipped(const uint16_t* rgb, size_t pixels, uint16_t clip_level);

// Loads a flat-field .npz file saved by scan_flat_field.py (containing gain.npy float32 [gh, gw, 3] and info.npy JSON).
FlatFieldPtr load_flat_field_file(const std::string& path);

// Measuring a flat field from an image of the empty gate, as the companion application's scan_flat_field.build_flat
// does from its bare-light frames, extended to a gate that is masked at the top or bottom, or not at all.
constexpr int kFlatBlock = 32;               // block size in half-size pixels (64 sensor pixels)
constexpr int kFlatEdgeMargin = 96;          // half-size px next to a carrier mask whose blocks see the mask's shadow
constexpr double kFlatSmoothBlocks = 1.0;    // Gaussian smoothing of the block grid (sigma, in blocks)
constexpr double kFlatClipRefuse = 0.01;     // a measured block with more of a channel's samples clipped refuses the image
constexpr double kFlatMinLevel = 1.0 / 64;   // a channel's centre below this fraction of the clip refuses the image
constexpr double kFlatMaskLevel = 0.1;      // a block whose median green is below this fraction of the bright level (the
                                             // 16th-brightest block) is under the carrier mask: 3.3 stops, below any
                                             // lens's vignetting and above an opaque mask's level
constexpr double kFlatPenumbraSlope = 6.0;   // EV per half-axis: a steeper inward rise near a sensor edge marks a
                                             // defocused holder/carrier penumbra (smooth 3 EV vignetting is ~4.2)
constexpr double kFlatPenumbraTail = 4.5;    // EV per half-axis: past a detected mask or penumbra edge, skip leading
                                             // blocks still rising more steeply than this (above 3 EV vignetting)
constexpr double kFlatBorderCut = 0.9;       // a sensor-edge line whose blocks' median (P10 / median) green drops
                                             // below this fraction of the adjacent inner line's holds a mask edge
                                             // inside the outermost block
constexpr double kFlatRoughRefuse = 0.03;    // a P99 departure of the blocks from the smoothed grid above this refuses
                                             // the image (measured: flats 0.3-0.4%, film scans 30-55%)

// What measure_flat_field found in the image. Half-size sensor pixels; [x0, x1) x [y0, y1).
struct FlatMeasurement {
    int gate_x0 = 0, gate_x1 = 0, gate_y0 = 0, gate_y1 = 0;          // the open gate (outside it, the carrier mask)
    int interior_x0 = 0, interior_x1 = 0, interior_y0 = 0, interior_y1 = 0;  // the blocks measured; the rest are
                                                                             // extrapolated from them
    double clipped_fraction = 0.0;   // the largest fraction of a channel's samples clipped in a measured block
    double centre_level[3] = {0.0, 0.0, 0.0};   // the centre reference (black subtracted, DN)
    double clip_level = 0.0;                    // samples at or above it were clipped (black subtracted, DN)
    double vignetting_ev = 0.0;      // the measured blocks' range of green gain (P0.5 to P99.5), in stops
    double roughness = 0.0;          // P99 over the measured blocks and channels of |block / smoothed grid - 1|
};

// The flat field of a black-subtracted full-size CFA mosaic of the empty gate, taken by the camera that takes the
// scans (sensor coordinates, as the scans are decoded). pattern and pitch as apply_cfa's. Every 2x2 photosite cell is
// a half-size sample of each colour it holds (the mean of that colour's photosites in it: a Bayer cell's two greens
// are averaged); each kFlatBlock-square block of samples gives a channel the mean of its samples between their 10th
// and 90th percentiles (dust and scratches rejected). A block is open when its median green is above kFlatMaskLevel of
// the 16th-brightest block (valid even for a gate under 1% of the sensor). A rough gate is the longest run of block
// columns holding at least half the median open-block count of lines with at least 4 open blocks (so thin border leaks
// on either axis do not collapse the count), then of block rows within them, then columns refined within those rows.
// Each edge of that rough gate is then refined from the middle half of the cross-axis: an opaque mask edge goes to the
// steepest linear rise (the 50% penumbra crossing), while a sensor edge rising from the border faster than
// kFlatPenumbraSlope within the outer 6 blocks marks a defocused holder/carrier penumbra and places the edge at its
// steepest linear rise. Where a sensor edge shows no inter-block rise but the outermost line's blocks drop in P10 /
// median green below kFlatBorderCut of the adjacent inner line's (a focused mask sliver covering part of the outermost
// block), the edge is placed at the next block. Blocks within kFlatEdgeMargin of a detected mask or penumbra edge (and
// any leading block still rising above kFlatPenumbraTail) are not measured: they, and the mask, take the nearest
// measured block carried along the measured blocks' smooth trend (a quadratic surface in log gain, at most a stop
// either way). The grid is smoothed by kFlatSmoothBlocks and normalised to 1 at the median of the central 10% of blocks
// (or of the measured interior's centre when an off-centre gate leaves sensor centre outside it). Samples at or above
// clip_level are clipped. Throws std::invalid_argument for an image too small for a 4x4 grid, with no open gate, that
// clips in more than kFlatClipRefuse of a measured block's samples, whose centre is below kFlatMinLevel of clip_level
// in a channel (a frame with no light, or too little to measure), whose measured blocks depart from the smoothed grid by
// more than kFlatRoughRefuse at the 99th percentile (a picture, not the empty gate), or whose gains do not fit
// FlatField's range.
FlatFieldPtr measure_flat_field(const uint16_t* cfa, size_t pitch, int width, int height, const uint8_t pattern[36],
                                float clip_level, std::string id, FlatMeasurement* found = nullptr);

}  // namespace negicc

#endif  // NEGICC_FLAT_FIELD_H
