#include "preprocess/rgb_view.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <vector>

#include "convert/color_chain.h"
#include "common.h"

#include <omp.h>
#ifdef __linux__
#include <sched.h>
#endif

namespace negicc {

// The physical cores among the CPUs this process may run on (its affinity mask, grouped by the kernel's list of each
// core's hardware threads); where that cannot be read, OpenMP's count of available CPUs.
static int allowed_physical_cores() {
    const int cpus = omp_get_num_procs();  // the CPUs this process may run on
#ifdef __linux__
    cpu_set_t allowed;
    if (sched_getaffinity(0, sizeof allowed, &allowed) != 0) return cpus;
    int cores = 0;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (!CPU_ISSET(cpu, &allowed)) continue;
        // The hardware threads of this CPU's core, as a list of numbers and ranges ("0,96" or "0-1"). The core is
        // counted at its lowest-numbered hardware thread that the process may run on.
        char path[96];
        std::snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", cpu);
        std::FILE* f = std::fopen(path, "r");
        if (!f) return cpus;
        char list[256];
        const bool read = std::fgets(list, sizeof list, f) != nullptr;
        std::fclose(f);
        if (!read) return cpus;
        int first = -1;
        for (const char* p = list; *p && *p != '\n';) {
            char* end = nullptr;
            const long lo = std::strtol(p, &end, 10);
            if (end == p) return cpus;
            long hi = lo;
            if (*end == '-') {
                p = end + 1;
                hi = std::strtol(p, &end, 10);
                if (end == p) return cpus;
            }
            for (long s = lo; s <= hi && first < 0; ++s) {
                if (s >= 0 && s < CPU_SETSIZE && CPU_ISSET((int)s, &allowed)) first = (int)s;
            }
            p = *end == ',' ? end + 1 : end;
        }
        if (first == cpu) ++cores;
    }
    return cores > 0 ? cores : cpus;
#else
    return cpus;
#endif
}

int default_thread_count() { return std::min(kDefaultThreadCap, allowed_physical_cores()); }

int apply_default_thread_count() {
    if (!std::getenv("OMP_NUM_THREADS")) omp_set_num_threads(default_thread_count());
    return omp_get_max_threads();
}

namespace {

struct RawStatTables {
    double log_lut[65536];
    uint8_t ev_bin[65536];
};

const RawStatTables& raw_stat_tables() {
    static RawStatTables t;
    static std::once_flag once;
    std::call_once(once, [] {
        for (int v = 0; v < 65536; ++v) {
            const double dv = std::max((double)v, 1.0);
            t.log_lut[v] = std::log(dv);
            // Stops below 16384 (2^14), in 160 bins of 1/16 stop over [-10, 0), the ends clamped.
            const double ev = std::log2(dv / 16384.0);
            const int bin = (int)((ev + 10.0) * 16.0);
            t.ev_bin[v] = (uint8_t)std::clamp(bin, 0, 159);
        }
    });
    return t;
}

// The q-quantile of a 16-bit histogram, interpolated linearly between ranks floor and ceil of q (n - 1): Hyndman and
// Fan's (1996) definition 7, numpy's default method "linear".
double u16_percentile_linear(const uint64_t hist[65536], uint64_t total, double q) {
    if (total == 0) return 0.0;
    const double pos = q * (double)(total - 1);
    const uint64_t idx_lo = (uint64_t)std::floor(pos);
    const uint64_t idx_hi = (uint64_t)std::ceil(pos);
    const double frac = pos - (double)idx_lo;

    uint64_t cum = 0;
    int v_lo = -1, v_hi = -1;
    for (int v = 0; v < 65536; ++v) {
        cum += hist[v];
        if (v_lo < 0 && cum > idx_lo) v_lo = v;
        if (v_hi < 0 && cum > idx_hi) {
            v_hi = v;
            break;
        }
    }
    if (v_lo < 0) v_lo = 65535;
    if (v_hi < 0) v_hi = 65535;
    return (1.0 - frac) * (double)v_lo + frac * (double)v_hi;
}

}  // namespace

// ---- RgbView -----------------------------------------------------------------------------------------------

RgbView RgbView::from_cfa_half(const uint16_t* cfa, size_t cfa_pitch, int sensor_w, int sensor_h,
                               unsigned int filters, const uint8_t xtrans_col36[36],
                               FlatSampleArgs flat_args,
                               std::shared_ptr<const FlatTables> flat_pin,
                               int cfa_x0, int cfa_y0) {
    RgbView v;
    v.flat = flat_args;
    v.flat_tables = std::move(flat_pin);
    // LibRaw's idata.filters: 9 is Fujifilm X-Trans (a 6x6 pattern, xtrans_col36), 0 no CFA and 1 Leaf's 16x16
    // pattern (neither read here); a Bayer mosaic is a 2x2 bitmask (above 1000, bayer_color_at).
    const int period = (filters == 9) ? 6 : 2;
    if (filters == 0 || filters == 1) return v;
    if (!cfa || sensor_w < period || sensor_h < period) return v;
    if (filters == 9 && !xtrans_col36) return v;

    v.width = sensor_w / period;
    v.height = sensor_h / period;
    v.pitch = period;
    v.stride = (ptrdiff_t)period * (ptrdiff_t)cfa_pitch;
    v.cfa_step = (uint8_t)period;
    // TODO: For X-Trans (`period == 6`), `sensor_dxx = 3, sensor_dyy = 3` with `sensor_x0 = 0, sensor_y0 = 0` samples
    // the half-size flat field at the top-left of each 6x6 cell `(3*x, 3*y)` rather than the cell center
    // `(3*x+1, 3*y+1)` or per-channel photosite offsets `(ch_x0, ch_y0)`, and reads only 1 green photosite
    // (`g2_ptr == nullptr`) per 6x6 cell. Evaluate centering the flat-field coordinate and multi-green averaging on
    // X-Trans in a follow-up.
    v.sensor_x0 = cfa_x0 / 2;
    v.sensor_y0 = cfa_y0 / 2;
    v.sensor_dxx = period / 2;
    v.sensor_dyy = period / 2;

    for (int pass = 0; pass < (period == 2 ? 2 : 1); ++pass) {
        for (int dr = 0; dr < period; ++dr) {
            for (int dc = 0; dc < period; ++dc) {
                const int col = (filters == 9) ? (int)(xtrans_col36[dr * 6 + dc] & 3)
                                               : bayer_color_at(dr, dc, filters);
                const uint16_t* p = cfa + (ptrdiff_t)dr * (ptrdiff_t)cfa_pitch + dc;
                if (pass == 0) {
                    if (col == 0 && !v.r_ptr) {
                        v.r_ptr = p;
                        v.ch_x0[0] = (uint8_t)dc;
                        v.ch_y0[0] = (uint8_t)dr;
                    } else if (col == 2 && !v.b_ptr) {
                        v.b_ptr = p;
                        v.ch_x0[2] = (uint8_t)dc;
                        v.ch_y0[2] = (uint8_t)dr;
                    } else if ((col == 1 || (period == 6 && col == 3)) && !v.g_ptr) {
                        v.g_ptr = p;
                        v.ch_x0[1] = (uint8_t)dc;
                        v.ch_y0[1] = (uint8_t)dr;
                    }
                } else if (col == 1 || col == 3) {
                    if (!v.g_ptr) {
                        v.g_ptr = p;
                        v.ch_x0[1] = (uint8_t)dc;
                        v.ch_y0[1] = (uint8_t)dr;
                    } else if (p != v.g_ptr && !v.g2_ptr) {
                        v.g2_ptr = p;
                    }
                }
            }
        }
    }
    if (!v.r_ptr || !v.g_ptr || !v.b_ptr) return {};
    return v;
}

RgbView RgbView::from_interleaved_rgb(const uint16_t* rgb, int w, int h, int channels,
                                      ptrdiff_t row_elems, FlatSampleArgs flat_args,
                                      std::shared_ptr<const FlatTables> flat_pin) {
    RgbView v;
    if (!rgb || w <= 0 || h <= 0 || channels < 3) return v;
    v.width = w;
    v.height = h;
    v.r_ptr = rgb;
    v.g_ptr = rgb + 1;
    v.g2_ptr = nullptr;
    v.b_ptr = rgb + 2;
    v.pitch = channels;
    v.stride = row_elems > 0 ? row_elems : (ptrdiff_t)w * channels;
    v.cfa_step = 1;
    v.flat = flat_args;
    v.flat_tables = std::move(flat_pin);
    return v;
}

RgbView RgbView::crop_and_orient(int rx, int ry, int rw, int rh, int rot_cw, bool hflip, bool vflip) const {
    normalize_rot_flips(rot_cw, hflip, vflip);
    if (!valid() || rw <= 0 || rh <= 0) return {};
    const int x0 = std::max(0, rx);
    const int y0 = std::max(0, ry);
    // The right and bottom edges are summed in 64 bits: rx + rw (or ry + rh) can pass INT_MAX.
    const int x1 = (int)std::min<long long>(width, (long long)rx + rw);
    const int y1 = (int)std::min<long long>(height, (long long)ry + rh);
    if (x1 <= x0 || y1 <= y0) return {};
    rx = x0;
    ry = y0;
    rw = x1 - x0;
    rh = y1 - y0;
    const bool swap_dims = (rot_cw == 90 || rot_cw == 270);
    const int dst_w = swap_dims ? rh : rw;
    const int dst_h = swap_dims ? rw : rh;

    int ox = rx, oy = ry;
    int ux = 1, uy = 0;
    int vx = 0, vy = 1;

    int ox0 = ox, oy0 = oy, ux0 = ux, uy0 = uy, vx0 = vx, vy0 = vy;
    if (rot_cw == 90) {
        ox0 = ox + (rh - 1) * vx;
        oy0 = oy + (rh - 1) * vy;
        ux0 = -vx;
        uy0 = -vy;
        vx0 = ux;
        vy0 = uy;
    } else if (rot_cw == 270) {
        ox0 = ox + (rw - 1) * ux;
        oy0 = oy + (rw - 1) * uy;
        ux0 = vx;
        uy0 = vy;
        vx0 = -ux;
        vy0 = -uy;
    }

    if (hflip) {
        ox0 += (dst_w - 1) * ux0;
        oy0 += (dst_w - 1) * uy0;
        ux0 = -ux0;
        uy0 = -uy0;
    }
    if (vflip) {
        ox0 += (dst_h - 1) * vx0;
        oy0 += (dst_h - 1) * vy0;
        vx0 = -vx0;
        vy0 = -vy0;
    }

    RgbView out = *this;
    out.width = dst_w;
    out.height = dst_h;
    const ptrdiff_t base_off = (ptrdiff_t)oy0 * stride + (ptrdiff_t)ox0 * pitch;
    out.r_ptr = r_ptr + base_off;
    out.g_ptr = g_ptr + base_off;
    out.g2_ptr = g2_ptr ? (g2_ptr + base_off) : nullptr;
    out.b_ptr = b_ptr + base_off;
    out.pitch = (ptrdiff_t)uy0 * stride + (ptrdiff_t)ux0 * pitch;
    out.stride = (ptrdiff_t)vy0 * stride + (ptrdiff_t)vx0 * pitch;
    out.sensor_x0 = sensor_x0 + ox0 * sensor_dxx + oy0 * sensor_dyx;
    out.sensor_y0 = sensor_y0 + ox0 * sensor_dxy + oy0 * sensor_dyy;
    out.sensor_dxx = ux0 * sensor_dxx + uy0 * sensor_dyx;
    out.sensor_dxy = ux0 * sensor_dxy + uy0 * sensor_dyy;
    out.sensor_dyx = vx0 * sensor_dxx + vy0 * sensor_dyx;
    out.sensor_dyy = vx0 * sensor_dxy + vy0 * sensor_dyy;
    return out;
}

// Used by a test binding of the companion application; returns an empty FilmImage (step == 0) when the view has an
// attached flat field or non-identity orientation/crop.
FilmImage RgbView::to_film_image(float white_level, int step) const {
    FilmImage img;
    img.step = 0;
    if (!valid()) return img;
    // FilmImage is a direct un-oriented strided view over raw channel pointers without flat-field tables or 2-green
    // averaging; refuse views with an attached flat field or non-identity crop/orientation.
    if (flat.gain != nullptr || !is_unoriented()) {
        return img;
    }
    const int s = (step >= 2) ? (int)cfa_step : 1;
    img.width = width * s;
    img.height = height * s;
    img.step = s;
    img.white = std::max(1.0f, white_level);
    const uint16_t* ptrs[3] = {r_ptr, g_ptr, b_ptr};
    for (int c = 0; c < 3; ++c) {
        img.ch[c].data = ptrs[c];
        img.ch[c].pitch = pitch;
        img.ch[c].stride = stride;
        img.ch[c].x0 = (s > 1) ? (int)ch_x0[c] : 0;
        img.ch[c].y0 = (s > 1) ? (int)ch_y0[c] : 0;
        img.ch[c].black = 0.0f;
    }
    return img;
}

void RgbView::materialize(uint16_t* dst_rgb) const {
    if (!valid() || !dst_rgb) return;
    #pragma omp parallel for schedule(static) if ((size_t)width * height > 8192)
    for (int y = 0; y < height; ++y) {
        uint16_t* d = dst_rgb + (size_t)y * width * 3;
        for (int x = 0; x < width; ++x, d += 3) {
            sample(x, y, d);
        }
    }
}

// ---- compute_raw_stats -------------------------------------------------------------------------------------

void compute_raw_stats(const RgbView& view, float crop_ratio, int max_size, int patch_size,
                       uint16_t* dino_dst, uint16_t* grid_dst, RawStatsSummary& out) {
    out = RawStatsSummary{};
    if (!view.valid()) return;

    const int W = view.width;
    const int H = view.height;
    const InnerCrop crop = compute_inner_crop(W, H, crop_ratio);
    const AspectPreservedShape shape = compute_aspect_preserved_shape(crop.w, crop.h, max_size, patch_size);
    const int dino_w = shape.target_w, dino_h = shape.target_h;
    const int grid_w = shape.grid_w, grid_h = shape.grid_h;
    const int psize = std::max(1, patch_size);

    out.dino_w = dino_w;
    out.dino_h = dino_h;
    out.grid_w = grid_w;
    out.grid_h = grid_h;

    const RawStatTables& tbl = raw_stat_tables();
    const bool is_contig = view.is_contiguous_rgb();

    std::vector<uint64_t> g_hist(65536, 0);
    struct RowLog { double r = 0, g = 0, b = 0; };
    std::vector<RowLog> row_logs(std::max(0, crop.h));
    std::mutex merge_mtx;

    #pragma omp parallel if ((size_t)crop.w * crop.h > 8192)
    {
        std::vector<uint32_t> loc_g(65536, 0);
        uint32_t loc_raw[3][160] = {};

        #pragma omp for schedule(static)
        for (int ry = 0; ry < crop.h; ++ry) {
            const int sy = crop.y0 + ry;
            double lr = 0.0, lg = 0.0, lb = 0.0;
            if (is_contig) {
                const uint16_t* row = view.r_ptr + (ptrdiff_t)sy * view.stride + (ptrdiff_t)crop.x0 * 3;
                for (int rx = 0; rx < crop.w; ++rx, row += 3) {
                    const uint16_t r = row[0], g = row[1], b = row[2];
                    loc_g[g]++;
                    lr += tbl.log_lut[r];
                    lg += tbl.log_lut[g];
                    lb += tbl.log_lut[b];
                    loc_raw[0][tbl.ev_bin[r]]++;
                    loc_raw[1][tbl.ev_bin[g]]++;
                    loc_raw[2][tbl.ev_bin[b]]++;
                }
            } else {
                for (int rx = 0; rx < crop.w; ++rx) {
                    uint16_t px[3];
                    view.sample(crop.x0 + rx, sy, px);
                    const uint16_t r = px[0], g = px[1], b = px[2];
                    loc_g[g]++;
                    lr += tbl.log_lut[r];
                    lg += tbl.log_lut[g];
                    lb += tbl.log_lut[b];
                    loc_raw[0][tbl.ev_bin[r]]++;
                    loc_raw[1][tbl.ev_bin[g]]++;
                    loc_raw[2][tbl.ev_bin[b]]++;
                }
            }
            row_logs[ry] = {lr, lg, lb};
        }

        std::lock_guard<std::mutex> mlock(merge_mtx);
        for (int v = 0; v < 65536; ++v) g_hist[v] += loc_g[v];
        for (int c = 0; c < 3; ++c)
            for (int k = 0; k < 160; ++k) out.hist_raw[c][k] += loc_raw[c][k];
    }

    const uint64_t npx = (uint64_t)crop.w * (uint64_t)crop.h;
    if (npx > 0) {
        double tot_lr = 0.0, tot_lg = 0.0, tot_lb = 0.0;
        for (const auto& rl : row_logs) {
            tot_lr += rl.r;
            tot_lg += rl.g;
            tot_lb += rl.b;
        }
        const double inv_n = 1.0 / (double)npx;
        out.log_avg_rgb[0] = std::exp(tot_lr * inv_n) / 65535.0;
        out.log_avg_rgb[1] = std::exp(tot_lg * inv_n) / 65535.0;
        out.log_avg_rgb[2] = std::exp(tot_lb * inv_n) / 65535.0;

        const double p_lo = u16_percentile_linear(g_hist.data(), npx, 0.005);
        const double p_hi = u16_percentile_linear(g_hist.data(), npx, 0.995);
        out.g_lo = (float)std::max(1.0, p_lo);
        out.g_hi = (float)std::max((double)out.g_lo + 1.0, p_hi);
    }

    if (!dino_dst && !grid_dst) return;

    std::vector<double> dino_f64((size_t)dino_w * dino_h * 3, 0.0);
    const double scale_x = (double)crop.w / (double)dino_w;
    const double scale_y = (double)crop.h / (double)dino_h;

    if (scale_x >= 1.0 && scale_y >= 1.0) {
        #pragma omp parallel for schedule(static) if ((size_t)dino_w * dino_h > 4096)
        for (int dy = 0; dy < dino_h; ++dy) {
            const double y0 = dy * scale_y;
            const double y1 = (dy + 1) * scale_y;
            const int sy_start = (int)std::floor(y0);
            const int sy_end = std::min(crop.h, (int)std::ceil(y1));

            for (int dx = 0; dx < dino_w; ++dx) {
                const double x0 = dx * scale_x;
                const double x1 = (dx + 1) * scale_x;
                const int sx_start = (int)std::floor(x0);
                const int sx_end = std::min(crop.w, (int)std::ceil(x1));

                double r_acc = 0.0, g_acc = 0.0, b_acc = 0.0, w_acc = 0.0;
                for (int sy = sy_start; sy < sy_end; ++sy) {
                    const double wy = std::min(y1, (double)(sy + 1)) - std::max(y0, (double)sy);
                    if (wy <= 0.0) continue;
                    if (is_contig) {
                        const uint16_t* row = view.r_ptr + (ptrdiff_t)(crop.y0 + sy) * view.stride +
                                              (ptrdiff_t)(crop.x0 + sx_start) * 3;
                        for (int sx = sx_start; sx < sx_end; ++sx, row += 3) {
                            const double wx = std::min(x1, (double)(sx + 1)) - std::max(x0, (double)sx);
                            if (wx <= 0.0) continue;
                            const double w = wx * wy;
                            r_acc += row[0] * w;
                            g_acc += row[1] * w;
                            b_acc += row[2] * w;
                            w_acc += w;
                        }
                    } else {
                        for (int sx = sx_start; sx < sx_end; ++sx) {
                            const double wx = std::min(x1, (double)(sx + 1)) - std::max(x0, (double)sx);
                            if (wx <= 0.0) continue;
                            const double w = wx * wy;
                            uint16_t px[3];
                            view.sample(crop.x0 + sx, crop.y0 + sy, px);
                            r_acc += px[0] * w;
                            g_acc += px[1] * w;
                            b_acc += px[2] * w;
                            w_acc += w;
                        }
                    }
                }
                const double inv_w = (w_acc > 0.0) ? (1.0 / w_acc) : 0.0;
                const double rm = r_acc * inv_w, gm = g_acc * inv_w, bm = b_acc * inv_w;
                const size_t didx = ((size_t)dy * dino_w + dx) * 3;
                dino_f64[didx]     = rm;
                dino_f64[didx + 1] = gm;
                dino_f64[didx + 2] = bm;
                if (dino_dst) {
                    dino_dst[didx]     = (uint16_t)std::clamp(std::round(rm), 0.0, 65535.0);
                    dino_dst[didx + 1] = (uint16_t)std::clamp(std::round(gm), 0.0, 65535.0);
                    dino_dst[didx + 2] = (uint16_t)std::clamp(std::round(bm), 0.0, 65535.0);
                }
            }
        }
    } else {
        // An axis that enlarges (scale < 1): per axis, an area average where it shrinks and a clamped bilinear pair
        // where it enlarges (resample_taps).
        const auto ty = resample_taps<double>(crop.h, dino_h, scale_y);
        const auto tx = resample_taps<double>(crop.w, dino_w, scale_x);
        #pragma omp parallel for schedule(static) if ((size_t)dino_w * dino_h > 4096)
        for (int dy = 0; dy < dino_h; ++dy) {
            for (int dx = 0; dx < dino_w; ++dx) {
                double acc[3] = {0.0, 0.0, 0.0}, wsum = 0.0;
                for (const auto& [sy, wy] : ty[(size_t)dy]) {
                    for (const auto& [sx, wx] : tx[(size_t)dx]) {
                        uint16_t px[3];
                        view.sample(crop.x0 + sx, crop.y0 + sy, px);
                        const double w = wx * wy;
                        for (int c = 0; c < 3; ++c) acc[c] += px[c] * w;
                        wsum += w;
                    }
                }
                const double inv = wsum > 0.0 ? 1.0 / wsum : 0.0;
                const size_t didx = ((size_t)dy * dino_w + dx) * 3;
                for (int c = 0; c < 3; ++c) {
                    const double val = acc[c] * inv;
                    dino_f64[didx + c] = val;
                    if (dino_dst) dino_dst[didx + c] = (uint16_t)std::clamp(std::round(val), 0.0, 65535.0);
                }
            }
        }
    }

    if (grid_dst) {
        const double inv_patch = 1.0 / (double)(psize * psize);
        for (int gy = 0; gy < grid_h; ++gy) {
            for (int gx = 0; gx < grid_w; ++gx) {
                double pr = 0.0, pg = 0.0, pb = 0.0;
                for (int py = 0; py < psize; ++py) {
                    const double* drow = &dino_f64[((size_t)(gy * psize + py) * dino_w + gx * psize) * 3];
                    for (int px = 0; px < psize; ++px, drow += 3) {
                        pr += drow[0];
                        pg += drow[1];
                        pb += drow[2];
                    }
                }
                const size_t gidx = ((size_t)gy * grid_w + gx) * 3;
                grid_dst[gidx]     = (uint16_t)std::clamp(std::round(pr * inv_patch), 0.0, 65535.0);
                grid_dst[gidx + 1] = (uint16_t)std::clamp(std::round(pg * inv_patch), 0.0, 65535.0);
                grid_dst[gidx + 2] = (uint16_t)std::clamp(std::round(pb * inv_patch), 0.0, 65535.0);
            }
        }
    }
}

// ---- Resampling & ROI operations ---------------------------------------------------------------------------

void resample_view_rgb16(const RgbView& src, uint16_t* dst, int dst_w, int dst_h) {
    if (!src.valid() || !dst || dst_w <= 0 || dst_h <= 0) return;
    const int src_w = src.width;
    const int src_h = src.height;
    const bool is_contig = src.is_contiguous_rgb();
    if (src_w == dst_w && src_h == dst_h) {
        if (is_contig && src.stride == (ptrdiff_t)src_w * 3) {
            std::memcpy(dst, src.r_ptr, (size_t)src_w * src_h * 3 * sizeof(uint16_t));
        } else {
            src.materialize(dst);
        }
        return;
    }

    const double scale_x = (double)src_w / (double)dst_w;
    const double scale_y = (double)src_h / (double)dst_h;

    if (scale_x >= 1.0 && scale_y >= 1.0) {
        #pragma omp parallel for schedule(static) if ((size_t)dst_w * dst_h > 8192)
        for (int dy = 0; dy < dst_h; ++dy) {
            const double y0 = dy * scale_y;
            const double y1 = (dy + 1) * scale_y;
            const int sy_start = (int)std::floor(y0);
            const int sy_end = std::min(src_h, (int)std::ceil(y1));

            for (int dx = 0; dx < dst_w; ++dx) {
                const double x0 = dx * scale_x;
                const double x1 = (dx + 1) * scale_x;
                const int sx_start = (int)std::floor(x0);
                const int sx_end = std::min(src_w, (int)std::ceil(x1));

                double r_acc = 0.0, g_acc = 0.0, b_acc = 0.0, w_acc = 0.0;
                for (int sy = sy_start; sy < sy_end; ++sy) {
                    const double wy = std::min(y1, (double)(sy + 1)) - std::max(y0, (double)sy);
                    if (wy <= 0.0) continue;
                    if (is_contig) {
                        const uint16_t* row = src.r_ptr + (ptrdiff_t)sy * src.stride + (ptrdiff_t)sx_start * 3;
                        for (int sx = sx_start; sx < sx_end; ++sx, row += 3) {
                            const double wx = std::min(x1, (double)(sx + 1)) - std::max(x0, (double)sx);
                            if (wx <= 0.0) continue;
                            const double w = wx * wy;
                            r_acc += row[0] * w;
                            g_acc += row[1] * w;
                            b_acc += row[2] * w;
                            w_acc += w;
                        }
                    } else {
                        for (int sx = sx_start; sx < sx_end; ++sx) {
                            const double wx = std::min(x1, (double)(sx + 1)) - std::max(x0, (double)sx);
                            if (wx <= 0.0) continue;
                            const double w = wx * wy;
                            uint16_t px[3];
                            src.sample(sx, sy, px);
                            r_acc += px[0] * w;
                            g_acc += px[1] * w;
                            b_acc += px[2] * w;
                            w_acc += w;
                        }
                    }
                }
                const double inv_w = (w_acc > 0.0) ? (1.0 / w_acc) : 0.0;
                const size_t dst_idx = ((size_t)dy * dst_w + dx) * 3;
                dst[dst_idx]     = (uint16_t)std::clamp(std::round(r_acc * inv_w), 0.0, 65535.0);
                dst[dst_idx + 1] = (uint16_t)std::clamp(std::round(g_acc * inv_w), 0.0, 65535.0);
                dst[dst_idx + 2] = (uint16_t)std::clamp(std::round(b_acc * inv_w), 0.0, 65535.0);
            }
        }
        return;
    }

    #pragma omp parallel for schedule(static) if ((size_t)dst_w * dst_h > 8192)
    for (int dy = 0; dy < dst_h; ++dy) {
        const float sy = ((float)dy + 0.5f) * (float)scale_y - 0.5f;
        const int y0 = std::clamp((int)std::floor(sy), 0, src_h - 1);
        const int y1 = std::clamp(y0 + 1, 0, src_h - 1);
        const float wy1 = sy - (float)y0;
        const float wy0 = 1.0f - wy1;

        for (int dx = 0; dx < dst_w; ++dx) {
            const float sx = ((float)dx + 0.5f) * (float)scale_x - 0.5f;
            const int x0 = std::clamp((int)std::floor(sx), 0, src_w - 1);
            const int x1 = std::clamp(x0 + 1, 0, src_w - 1);
            const float wx1 = sx - (float)x0;
            const float wx0 = 1.0f - wx1;

            uint16_t p00[3], p01[3], p10[3], p11[3];
            src.sample(x0, y0, p00);
            src.sample(x1, y0, p01);
            src.sample(x0, y1, p10);
            src.sample(x1, y1, p11);
            for (int c = 0; c < 3; ++c) {
                const float top = p00[c] * wx0 + p01[c] * wx1;
                const float bot = p10[c] * wx0 + p11[c] * wx1;
                const float val = top * wy0 + bot * wy1;
                dst[((size_t)dy * dst_w + dx) * 3 + c] = (uint16_t)std::clamp(std::round(val), 0.0f, 65535.0f);
            }
        }
    }
}

void extract_and_transform_roi(
    const uint16_t* src, uint16_t* dst,
    int src_w, int src_h,
    int rx, int ry, int rw, int rh,
    int rot_cw, bool hflip, bool vflip,
    int dst_w, int dst_h
) {
    RgbView v = RgbView::from_interleaved_rgb(src, src_w, src_h, 3)
        .crop_and_orient(rx, ry, rw, rh, rot_cw, hflip, vflip);
    if (!v.valid() || v.width != dst_w || v.height != dst_h) {
        throw std::invalid_argument("extract_and_transform_roi: ROI dimensions do not match dst_w x dst_h");
    }
    v.materialize(dst);
}

void resample_linear_rgb16(
    const uint16_t* src, int src_w, int src_h,
    uint16_t* dst, int dst_w, int dst_h
) {
    if (!src || !dst || src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0) return;
    if (src_w == dst_w && src_h == dst_h) {
        std::memcpy(dst, src, (size_t)src_w * src_h * 3 * sizeof(uint16_t));
        return;
    }
    resample_view_rgb16(RgbView::from_interleaved_rgb(src, src_w, src_h, 3), dst, dst_w, dst_h);
}

}  // namespace negicc
