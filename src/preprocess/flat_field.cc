#include "preprocess/flat_field.h"

#include <zlib.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <stdexcept>

#include "common.h"
#include "nlohmann/json.hpp"

namespace negicc {

namespace {

void* default_flat_alloc(size_t bytes, void** dev_out) {
    if (dev_out) *dev_out = nullptr;
    void* p = std::malloc(bytes);
    if (!p) throw std::bad_alloc();
    return p;
}

void default_flat_free(void* p, size_t) {
    std::free(p);
}

FlatTableAllocFn g_alloc_fn = default_flat_alloc;
FlatTableFreeFn g_free_fn = default_flat_free;

// Per output coordinate: the lower grid index and the weight of the upper one (bilinear, clamped at the edges).
struct Axis {
    std::vector<int> i;
    std::vector<float> t;
};

Axis axis_table(int n, bool half, int block, int grid_n) {
    Axis a;
    a.i.resize(n);
    a.t.resize(n);
    for (int k = 0; k < n; ++k) {
        const double h = half ? k : (k + 0.5) / 2.0 - 0.5;  // half-size coordinate of the pixel
        double f = (h + 0.5) / block - 0.5;                  // grid coordinate (block centres)
        f = std::min(std::max(f, 0.0), (double)(grid_n - 1));
        const int i = std::min((int)f, grid_n - 2);
        a.i[k] = i;
        a.t[k] = (float)(f - i);
    }
    return a;
}

void check_decode_size(int width, int height, bool half, int half_w, int half_h) {
    const bool fits = half ? (width == half_w && height == half_h) : (width / 2 == half_w && height / 2 == half_h);
    if (!fits)
        throw std::invalid_argument("flat field was measured on a " + std::to_string(half_w) + "x" +
                                    std::to_string(half_h) + " half-size decode; this decode is " +
                                    std::to_string(width) + "x" + std::to_string(height) +
                                    (half ? " (half-size)" : " (full-size)"));
}

}  // namespace

void set_flat_table_allocator(FlatTableAllocFn alloc_fn, FlatTableFreeFn free_fn) {
    g_alloc_fn = alloc_fn ? alloc_fn : default_flat_alloc;
    g_free_fn = free_fn ? free_fn : default_flat_free;
}

FlatField::FlatField(std::vector<float> gain, int grid_h, int grid_w, int block, int half_w, int half_h,
                     std::string id)
    : m_gain(std::move(gain)), m_gh(grid_h), m_gw(grid_w), m_block(block), m_half_w(half_w), m_half_h(half_h),
      m_id(std::move(id)) {
    if (m_gh < 2 || m_gw < 2 || m_block < 1 || m_half_w < 1 || m_half_h < 1)
        throw std::invalid_argument("flat field: grid must be at least 2x2, block and size positive");
    if (m_gain.size() != (size_t)m_gh * m_gw * 3)
        throw std::invalid_argument("flat field: gain size != grid_h*grid_w*3");
    // A gain divides a sample: within [kFlatGainMin, kFlatGainMax] (six stops either way; measured flats lie within
    // 0.38 and 1.02) the bilinear interpolation of flat_divide and apply_cfa, whose rounding error is at most about
    // kFlatGainMax * 2^-24, cannot cancel a gain to 0, so every flattened sample is a finite number.
    for (float g : m_gain)
        if (!(g >= kFlatGainMin && g <= kFlatGainMax))
            throw std::invalid_argument("flat field: gains must lie within 1/64 and 64 (finite and positive)");
}

size_t count_clipped(const uint16_t* rgb, size_t pixels, uint16_t clip_level) {
    if (!rgb) return 0;  // no image, no clipped pixels
    size_t n = 0;
    #pragma omp parallel for reduction(+ : n) schedule(static)
    for (long long p = 0; p < (long long)pixels; ++p) {
        const uint16_t* q = rgb + p * 3;
        n += (q[0] >= clip_level || q[1] >= clip_level || q[2] >= clip_level) ? 1 : 0;
    }
    return n;
}

FlatTables::FlatTables(const std::vector<float>& gain, int grid_w, int grid_h, int block, int width, int height,
                       bool half) {
    const Axis ax = axis_table(width, half, block, grid_w);
    const Axis ay = axis_table(height, half, block, grid_h);
    // One block: gain grid, then ax_i, ax_t, ay_i, ay_t (all 4-byte types, so every part stays aligned).
    const size_t n_gain = gain.size(), nx = (size_t)width, ny = (size_t)height;
    m_bytes = (n_gain + 2 * nx + 2 * ny) * 4;
    void* dev = nullptr;
    m_block = g_alloc_fn(m_bytes, &dev);
    char* h = static_cast<char*>(m_block);
    std::memcpy(h, gain.data(), n_gain * 4);
    std::memcpy(h + n_gain * 4, ax.i.data(), nx * 4);
    std::memcpy(h + (n_gain + nx) * 4, ax.t.data(), nx * 4);
    std::memcpy(h + (n_gain + 2 * nx) * 4, ay.i.data(), ny * 4);
    std::memcpy(h + (n_gain + 2 * nx + ny) * 4, ay.t.data(), ny * 4);
    auto args = [&](char* base) {
        FlatSampleArgs a;
        a.gain = reinterpret_cast<const float*>(base);
        a.grid_w = grid_w;
        a.ax_i = reinterpret_cast<const int*>(base + n_gain * 4);
        a.ax_t = reinterpret_cast<const float*>(base + (n_gain + nx) * 4);
        a.ay_i = reinterpret_cast<const int*>(base + (n_gain + 2 * nx) * 4);
        a.ay_t = reinterpret_cast<const float*>(base + (n_gain + 2 * nx + ny) * 4);
        return a;
    };
    m_host = args(h);
    m_device = dev ? args(static_cast<char*>(dev)) : m_host;
}

FlatTables::~FlatTables() {
    g_free_fn(m_block, m_bytes);
}

std::shared_ptr<const FlatTables> FlatField::tables(int width, int height, bool half) const {
    check_decode_size(width, height, half, m_half_w, m_half_h);
    std::lock_guard<std::mutex> lock(m_tables_mutex);
    auto& t = m_tables[std::make_tuple(width, height, half)];
    if (!t) t = std::make_shared<const FlatTables>(m_gain, m_gw, m_gh, m_block, width, height, half);
    return t;
}

size_t FlatField::apply(uint16_t* rgb, int width, int height, bool half, uint16_t clip_level) const {
    if (!rgb && width > 0 && height > 0) throw std::invalid_argument("flat field: no image to apply it to");
    const FlatSampleArgs f = tables(width, height, half)->host();
    size_t clipped = 0;
    // Rows are independent; per-row y-interpolated grid gains match flat_divide bit for bit. Uses the program's
    // thread count with no cap (byte-identical across 1, 2, 4 and 8 threads, clean under TSan+Archer). Measured on
    // a 4-core x86-64 host (60 MP 9504x6336 3ch RGB): 0.733 s on 1 thread (master 1.114 s), 0.384 s on 2 (0.565 s),
    // 0.194 s on 4 (0.291 s), 0.223 s on 8 (0.296 s). TODO(#633): measure on many-core and Jetson Orin Nano.
    #pragma omp parallel reduction(+ : clipped)
    {
        std::vector<float> row((size_t)f.grid_w * 3);
        #pragma omp for schedule(static)
        for (int y = 0; y < height; ++y) {
            const float ty = f.ay_t[y];
            const float* __restrict g0 = f.gain + (size_t)f.ay_i[y] * (size_t)f.grid_w * 3;
            const float* __restrict g1 = g0 + (size_t)f.grid_w * 3;
            const size_t rn = row.size();
            for (size_t k = 0; k < rn; ++k) row[k] = g0[k] + (g1[k] - g0[k]) * ty;
            uint16_t* __restrict p = rgb + (size_t)y * (size_t)width * 3;
            for (int x = 0; x < width; ++x, p += 3) {
                clipped += (p[0] >= clip_level || p[1] >= clip_level || p[2] >= clip_level) ? 1 : 0;
                const int k = f.ax_i[x] * 3;
                const float tx = f.ax_t[x];
                for (int c = 0; c < 3; ++c) {
                    const float lo = row[k + c];
                    const float hi = row[k + 3 + c];
                    const float gain = lo + (hi - lo) * tx;
                    const float v = std::nearbyint((float)p[c] / gain);
                    p[c] = (uint16_t)std::min(v, 65535.0f);
                }
            }
        }
    }
    return clipped;
}

void FlatField::apply_cfa(uint16_t* cfa, size_t pitch, int width, int height, const uint8_t pattern[36]) const {
    if (width / 2 != m_half_w || height / 2 != m_half_h)
        throw std::invalid_argument("flat field was measured on a " + std::to_string(m_half_w) + "x" +
                                    std::to_string(m_half_h) + " half-size decode; this mosaic is " +
                                    std::to_string(width) + "x" + std::to_string(height));
    if (width > 0 && height > 0 && (!cfa || !pattern))
        throw std::invalid_argument("flat field: no mosaic or no CFA pattern to apply it to");
    // Rows must not overlap: they are divided in parallel, one row per thread.
    if (pitch < (size_t)std::max(width, 0))
        throw std::invalid_argument("flat field: the mosaic's pitch is shorter than its width");
    for (int k = 0; k < 36 && pattern; ++k)
        if (pattern[k] > 2) throw std::invalid_argument("flat field: CFA colour index must be 0, 1 or 2");
    const Axis ax = axis_table(width, false, m_block, m_gw);
    const Axis ay = axis_table(height, false, m_block, m_gh);
    #pragma omp parallel
    {
        std::vector<float> row((size_t)m_gw * 3);
        #pragma omp for schedule(static)
        for (int y = 0; y < height; ++y) {
            const float ty = ay.t[y];
            const float* g0 = &m_gain[(size_t)ay.i[y] * m_gw * 3];
            const float* g1 = g0 + (size_t)m_gw * 3;
            for (size_t k = 0; k < row.size(); ++k) row[k] = g0[k] + (g1[k] - g0[k]) * ty;
            const uint8_t* pat = pattern + (y % 6) * 6;
            uint16_t* p = cfa + (size_t)y * pitch;
            for (int x = 0; x < width; ++x) {
                const int c = pat[x % 6];
                const float* r0 = &row[(size_t)ax.i[x] * 3];
                const float gain = r0[c] + (r0[c + 3] - r0[c]) * ax.t[x];
                const float v = std::nearbyint(p[x] / gain);
                p[x] = (uint16_t)std::min(v, 65535.0f);
            }
        }
    }
}

namespace {

uint16_t rd_u16(const uint8_t* p) {
    return (uint16_t)(p[0] | (uint16_t(p[1]) << 8));
}

uint32_t rd_u32(const uint8_t* p) {
    return (uint32_t)p[0] | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

// The ZIP records are those of PKWARE's APPNOTE.TXT (6.3.10): the end of central directory record (4.3.16, signature
// 0x06054b50, 22 bytes and a comment of at most 65535, so it starts within the last 65557 bytes), the central directory
// file header (4.3.12, 0x02014b50, 46 bytes) and the local file header (4.3.7, 0x04034b50, 30 bytes). Method 8 is raw
// DEFLATE (RFC 1951), which zlib inflates with negative window bits.
std::map<std::string, std::vector<uint8_t>> read_zip_entries(const std::string& path) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec))
        throw std::runtime_error("flat field " + control_escaped(path) + " is not a file");
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) throw std::runtime_error("cannot open flat field file: " + control_escaped(path));
    const std::streamsize sz = ifs.tellg();
    if (sz < 22) throw std::runtime_error("invalid zip/npz file: " + control_escaped(path));
    std::vector<uint8_t> buf((size_t)sz);
    ifs.seekg(0);
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), sz))
        throw std::runtime_error("failed reading flat field file: " + control_escaped(path));

    size_t eocd = (size_t)sz - 22;
    while (true) {
        if (rd_u32(&buf[eocd]) == 0x06054b50u) break;
        if (eocd == 0 || (size_t)sz - eocd > 65557)
            throw std::runtime_error("zip EOCD not found in flat field file: " + control_escaped(path));
        --eocd;
    }
    constexpr uint32_t kMaxFlatZipEntryBytes = 64u * 1024u * 1024u;
    const uint16_t num_entries = rd_u16(&buf[eocd + 10]);
    const uint32_t cd_offset = rd_u32(&buf[eocd + 16]);
    size_t pos = cd_offset;
    std::map<std::string, std::vector<uint8_t>> out;
    for (uint16_t i = 0; i < num_entries; ++i) {
        if (pos > buf.size() || buf.size() - pos < 46 || rd_u32(&buf[pos]) != 0x02014b50u)
            throw std::runtime_error("corrupt zip central directory in: " + control_escaped(path));
        const uint16_t method = rd_u16(&buf[pos + 10]);
        const uint32_t comp_sz = rd_u32(&buf[pos + 20]);
        const uint32_t uncomp_sz = rd_u32(&buf[pos + 24]);
        const uint16_t name_len = rd_u16(&buf[pos + 28]);
        const uint16_t extra_len = rd_u16(&buf[pos + 30]);
        const uint16_t comment_len = rd_u16(&buf[pos + 32]);
        const uint32_t lhoff = rd_u32(&buf[pos + 42]);
        if (uncomp_sz > kMaxFlatZipEntryBytes || comp_sz > buf.size())
            throw std::runtime_error("zip entry size exceeds limit in: " + control_escaped(path));
        const size_t entry_hdr_len = 46u + (size_t)name_len + (size_t)extra_len + (size_t)comment_len;
        if (buf.size() - pos < entry_hdr_len)
            throw std::runtime_error("corrupt zip entry name in: " + control_escaped(path));
        std::string name(reinterpret_cast<const char*>(&buf[pos + 46]), name_len);
        pos += entry_hdr_len;
        // A flat field is two arrays. Nothing else in the file is inflated (a file may hold other arrays, which are
        // not read), and neither array may come twice.
        if (name != "gain.npy" && name != "info.npy") continue;
        if (out.count(name)) {
            throw std::runtime_error("flat field entry " + control_escaped(name) +
                                     " comes twice in: " + control_escaped(path));
        }

        if ((size_t)lhoff > buf.size() || buf.size() - (size_t)lhoff < 30 || rd_u32(&buf[lhoff]) != 0x04034b50u)
            throw std::runtime_error("corrupt zip local header in: " + control_escaped(path));
        const uint16_t lname_len = rd_u16(&buf[lhoff + 26]);
        const uint16_t lextra_len = rd_u16(&buf[lhoff + 28]);
        const size_t local_hdr_len = 30u + (size_t)lname_len + (size_t)lextra_len;
        if (buf.size() - (size_t)lhoff < local_hdr_len)
            throw std::runtime_error("corrupt zip local header length in: " + control_escaped(path));
        const size_t data_off = (size_t)lhoff + local_hdr_len;
        if (buf.size() - data_off < (size_t)comp_sz)
            throw std::runtime_error("corrupt zip entry payload in: " + control_escaped(path));

        std::vector<uint8_t> data(uncomp_sz);
        if (method == 0) {
            if (comp_sz != uncomp_sz)
                throw std::runtime_error("stored zip entry size mismatch in: " + control_escaped(path));
            if (uncomp_sz) std::memcpy(data.data(), buf.data() + data_off, uncomp_sz);  // an empty entry has no bytes
        } else if (method == 8) {
            z_stream zs{};
            zs.next_in = const_cast<Bytef*>(&buf[data_off]);
            zs.avail_in = comp_sz;
            zs.next_out = data.data();
            zs.avail_out = uncomp_sz;
            if (inflateInit2(&zs, -MAX_WBITS) != Z_OK)
                throw std::runtime_error("zlib inflateInit2 failed for: " + control_escaped(path));
            const int ret = inflate(&zs, Z_FINISH);
            inflateEnd(&zs);
            if (ret != Z_STREAM_END || zs.total_out != uncomp_sz)
                throw std::runtime_error("zlib inflate failed for entry " + control_escaped(name) +
                                         " in: " + control_escaped(path));
        } else {
            throw std::runtime_error("unsupported zip compression method in: " + control_escaped(path));
        }
        out[std::move(name)] = std::move(data);
    }
    return out;
}

struct NpyHeader {
    std::string descr;
    bool fortran_order = false;
    std::vector<int> shape;
    size_t data_offset = 0;
};

// Calls value(pos) at each place where 'key' is followed by a colon, pos being the first character after the colon and
// the white space around it, until value returns true.
template <class F>
void each_npy_value(const std::string& hdr, const char* key, F value) {
    const auto is_space = [](char c) {
        return c == ' ' || c == '\t' || c == '\n' || c == '\v' || c == '\f' || c == '\r';
    };
    const std::string quoted = std::string("'") + key + "'";
    for (size_t p = hdr.find(quoted); p != std::string::npos; p = hdr.find(quoted, p + 1)) {
        size_t q = p + quoted.size();
        while (q < hdr.size() && is_space(hdr[q])) ++q;
        if (q >= hdr.size() || hdr[q] != ':') continue;
        ++q;
        while (q < hdr.size() && is_space(hdr[q])) ++q;
        if (value(q)) return;
    }
}

// The .npy format (NumPy's numpy.lib.format): the magic "\x93NUMPY", a major and a minor version byte, then the header
// length, 2 bytes in version 1.0 (10 bytes before the header) and 4 bytes in versions 2.0 and 3.0 (12 bytes).
NpyHeader parse_npy_header(const std::vector<uint8_t>& raw, const std::string& name) {
    if (raw.size() < 10 || std::memcmp(raw.data(), "\x93NUMPY", 6) != 0)
        throw std::runtime_error("invalid .npy magic in " + name);
    const uint8_t major = raw[6];
    size_t hdr_len = 0, hdr_off = 0;
    if (major == 1) {
        hdr_len = rd_u16(&raw[8]);
        hdr_off = 10;
    } else if (major == 2 || major == 3) {
        if (raw.size() < 12) throw std::runtime_error("truncated .npy v2 header in " + name);
        hdr_len = rd_u32(&raw[8]);
        hdr_off = 12;
    } else {
        throw std::runtime_error("unsupported .npy version in " + name);
    }
    if (hdr_off + hdr_len > raw.size())
        throw std::runtime_error("truncated .npy header in " + name);
    std::string hdr(reinterpret_cast<const char*>(&raw[hdr_off]), hdr_len);
    NpyHeader h;
    h.data_offset = hdr_off + hdr_len;

    // The header is a Python dict literal, {'descr': '<f4', 'fortran_order': False, 'shape': (3, 4, 3), }. Each of
    // the three values is taken at the first place its key is followed by a value of its form. They are read by
    // hand: a regular expression recursed once per character of the header and overflowed the stack on a long one.
    each_npy_value(hdr, "descr", [&](size_t q) {
        if (q >= hdr.size() || hdr[q] != '\'') return false;
        const size_t e = hdr.find('\'', q + 1);
        if (e == std::string::npos || e == q + 1) return false;
        h.descr = hdr.substr(q + 1, e - q - 1);
        return true;
    });
    each_npy_value(hdr, "fortran_order", [&](size_t q) {
        const bool is_true = hdr.compare(q, 4, "True") == 0;
        if (!is_true && hdr.compare(q, 5, "False") != 0) return false;
        h.fortran_order = is_true;
        return true;
    });
    each_npy_value(hdr, "shape", [&](size_t q) {
        if (q >= hdr.size() || hdr[q] != '(') return false;
        const size_t e = hdr.find(')', q + 1);
        if (e == std::string::npos) return false;
        for (size_t i = q + 1; i < e;) {            // every run of digits is one dimension
            if (hdr[i] < '0' || hdr[i] > '9') {
                ++i;
                continue;
            }
            long long v = 0;
            for (; i < e && hdr[i] >= '0' && hdr[i] <= '9'; ++i) {
                v = v * 10 + (hdr[i] - '0');
                if (v > std::numeric_limits<int>::max())
                    throw std::runtime_error("a dimension of the .npy shape is too large in " + name);
            }
            h.shape.push_back((int)v);
        }
        return true;
    });
    if (h.fortran_order) throw std::runtime_error("Fortran-order .npy not supported in " + name);
    return h;
}

}  // namespace

FlatFieldPtr load_flat_field_file(const std::string& path) {
    auto entries = read_zip_entries(path);
    auto it_gain = entries.find("gain.npy");
    auto it_info = entries.find("info.npy");
    if (it_gain == entries.end() || it_info == entries.end())
        throw std::runtime_error("flat field .npz missing gain.npy or info.npy: " + control_escaped(path));

    const NpyHeader ghdr = parse_npy_header(it_gain->second, "gain.npy");
    if ((ghdr.descr != "<f4" && ghdr.descr != "f4") || ghdr.shape.size() != 3 || ghdr.shape[2] != 3)
        throw std::runtime_error("gain.npy must be float32 [grid_h, grid_w, 3] in: " + control_escaped(path));
    const int gh = ghdr.shape[0], gw = ghdr.shape[1];
    // The grid checked against the entry's bytes before anything is allocated for it.
    const size_t payload = it_gain->second.size() > ghdr.data_offset ? it_gain->second.size() - ghdr.data_offset : 0;
    if (gh < 2 || gw < 2 || (size_t)gh > payload / ((size_t)gw * 3 * sizeof(float)))
        throw std::runtime_error("gain.npy shape [" + std::to_string(gh) + ", " + std::to_string(gw) +
                                 ", 3] does not fit its payload in: " + control_escaped(path));
    const size_t n_floats = (size_t)gh * gw * 3;
    std::vector<float> gain(n_floats);
    std::memcpy(gain.data(), it_gain->second.data() + ghdr.data_offset, n_floats * sizeof(float));

    const NpyHeader ihdr = parse_npy_header(it_info->second, "info.npy");
    const uint8_t* ip = it_info->second.data() + ihdr.data_offset;
    const size_t ibytes = it_info->second.size() - ihdr.data_offset;
    std::string info_str;
    if (ihdr.descr.find('U') != std::string::npos) {
        // A numpy unicode string: little-endian UTF-32 code points, written out as UTF-8 for the JSON parser.
        if (ihdr.descr[0] == '>')
            throw std::runtime_error("info.npy is big-endian UTF-32 in: " + control_escaped(path));
        for (size_t k = 0; k + 4 <= ibytes; k += 4) {
            const uint32_t cp = rd_u32(ip + k);
            if (cp == 0) break;
            if (cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF))
                throw std::runtime_error("info.npy holds a code point that is not a Unicode scalar value in: " +
                                         control_escaped(path));
            if (cp < 0x80) {
                info_str.push_back((char)cp);
            } else if (cp < 0x800) {
                info_str.push_back((char)(0xC0 | (cp >> 6)));
                info_str.push_back((char)(0x80 | (cp & 0x3F)));
            } else if (cp < 0x10000) {
                info_str.push_back((char)(0xE0 | (cp >> 12)));
                info_str.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
                info_str.push_back((char)(0x80 | (cp & 0x3F)));
            } else {
                info_str.push_back((char)(0xF0 | (cp >> 18)));
                info_str.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
                info_str.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
                info_str.push_back((char)(0x80 | (cp & 0x3F)));
            }
        }
    } else {
        // A numpy byte string: NUL-padded to its declared width.
        size_t n = ibytes;
        while (n > 0 && ip[n - 1] == 0) --n;
        info_str.assign(reinterpret_cast<const char*>(ip), n);
    }

    // info.npy's text is JSON with the block size, the half-size shape and an id. What the JSON library finds wrong
    // with it is reported as the flat field's fault, with the file.
    int block = 0, half_h = 0, half_w = 0;
    std::string fid;
    const auto bad_field = [&path](const std::string& field, const std::string& why) {
        return std::runtime_error("flat field " + control_escaped(path) +
                                  ": info.npy does not hold a flat field's record (" + field + " " + why + ")");
    };
    // A size of the record: a positive whole number within int's range, as a JSON integer or a number with no
    // fraction. Its value is checked before it is converted (a conversion out of range is undefined).
    const auto positive_int = [&bad_field](const nlohmann::json& v, const std::string& field) {
        const int top = std::numeric_limits<int>::max();
        const std::string want = ", not a whole number from 1 to " + std::to_string(top);
        if (v.is_number_unsigned()) {
            const uint64_t u = v.get<uint64_t>();
            if (u >= 1 && u <= (uint64_t)top) return (int)u;
        } else if (v.is_number_integer()) {
            const int64_t i = v.get<int64_t>();
            if (i >= 1 && i <= top) return (int)i;
        } else if (v.is_number_float()) {
            const double d = v.get<double>();
            if (d >= 1 && d <= top && d == std::floor(d)) return (int)d;
        } else {
            throw bad_field(field, std::string("is ") + v.type_name() + want);
        }
        throw bad_field(field, "is " + v.dump() + want);
    };
    try {
        const auto j = nlohmann::json::parse(info_str);
        block = positive_int(j.at("block"), "block");
        const auto shape = j.at("shape");
        if (!shape.is_array() || shape.size() != 2)
            throw std::runtime_error("info.npy shape must be [half_h, half_w] in: " + control_escaped(path));
        half_h = positive_int(shape[0], "shape[0] (half_h)");
        half_w = positive_int(shape[1], "shape[1] (half_w)");
        if (j.contains("id")) {
            const auto& id = j["id"];
            if (!id.is_string()) throw bad_field("id", std::string("is ") + id.type_name() + ", not a string");
            fid = id.get<std::string>();
        }
    } catch (const nlohmann::json::exception& e) {
        throw std::runtime_error("flat field " + control_escaped(path) +
                                 ": info.npy does not hold a flat field's record (" + e.what() + ")");
    }
    if (fid.empty()) {
        // Fallback to parent directory name if id is not embedded in info JSON
        size_t slash = path.find_last_of("/\\");
        if (slash != std::string::npos && slash > 0) {
            size_t prev = path.find_last_of("/\\", slash - 1);
            fid = path.substr(prev == std::string::npos ? 0 : prev + 1,
                              slash - (prev == std::string::npos ? 0 : prev + 1));
        }
    }
    return std::make_shared<const FlatField>(std::move(gain), gh, gw, block, half_w, half_h, fid);
}

namespace {

// v with prec digits after the point.
std::string fixed(double v, int prec) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.*f", prec, v);
    return buf;
}

// numpy.quantile's default (linear) of v at q, v partly reordered.
double quantile(std::vector<float>& v, double q) {
    const double pos = (v.size() - 1) * q;
    const size_t lo = (size_t)pos;
    std::nth_element(v.begin(), v.begin() + lo, v.end());
    const double a = v[lo];
    if (lo + 1 >= v.size()) return a;
    const double b = *std::min_element(v.begin() + lo + 1, v.end());
    const double t = pos - lo;
    return t < 0.5 ? a + (b - a) * t : b - (b - a) * (1.0 - t);
}

// The median of v (the mean of the middle two of an even count), as numpy.median; v reordered.
double median(std::vector<double> v) {
    const size_t n = v.size(), m = n / 2;
    std::nth_element(v.begin(), v.begin() + m, v.end());
    if (n % 2) return v[m];
    return 0.5 * (v[m] + *std::max_element(v.begin(), v.begin() + m));
}

// [first, last] of the longest run of open entries (the first such run of equal length); {0, -1} (empty) for none.
std::pair<int, int> longest_open_run(const std::vector<bool>& open) {
    std::pair<int, int> best{0, -1};
    int best_len = -1, start = -1;
    for (int j = 0; j <= (int)open.size(); ++j) {
        const bool o = j < (int)open.size() && open[j];
        if (o && start < 0) start = j;
        if (!o && start >= 0) {
            if (j - start > best_len) {
                best_len = j - start;
                best = {start, j - 1};
            }
            start = -1;
        }
    }
    return best;
}

// The rough gate along one axis of the grid: count[k] is the number of open blocks in line k (of those looked at). A
// line is open when it holds at least half the median open-block count of lines with at least 4 open blocks (the
// minimum valid interior), so thin border light leaks on either axis cannot collapse ref_count. Returns [first, last]
// block indices; first > last when no line is open.
std::pair<int, int> gate_along(const std::vector<int>& count) {
    std::vector<double> usable;
    usable.reserve(count.size());
    for (int c : count)
        if (c >= 4) usable.push_back((double)c);
    if (usable.empty()) return {0, -1};
    const double ref_count = median(usable);
    std::vector<bool> open(count.size());
    for (size_t k = 0; k < count.size(); ++k) open[k] = 2.0 * count[k] >= ref_count;
    return longest_open_run(open);
}

// Solves the n x n system a x = b (a row-major, both overwritten) by Gaussian elimination with partial pivoting.
// False for a singular system.
bool solve_linear(std::vector<double>& a, std::vector<double>& b, int n) {
    for (int i = 0; i < n; ++i) {
        int p = i;
        for (int r = i + 1; r < n; ++r)
            if (std::fabs(a[(size_t)r * n + i]) > std::fabs(a[(size_t)p * n + i])) p = r;
        if (!(std::fabs(a[(size_t)p * n + i]) > 1e-12)) return false;
        if (p != i) {
            for (int c = 0; c < n; ++c) std::swap(a[(size_t)i * n + c], a[(size_t)p * n + c]);
            std::swap(b[i], b[p]);
        }
        for (int r = i + 1; r < n; ++r) {
            const double f = a[(size_t)r * n + i] / a[(size_t)i * n + i];
            for (int c = i; c < n; ++c) a[(size_t)r * n + c] -= f * a[(size_t)i * n + c];
            b[r] -= f * b[i];
        }
    }
    for (int i = n - 1; i >= 0; --i) {
        double v = b[i];
        for (int c = i + 1; c < n; ++c) v -= a[(size_t)i * n + c] * b[c];
        b[i] = v / a[(size_t)i * n + i];
    }
    return true;
}

// The quadratic surface in log gain, 1, u, v, u^2, uv, v^2 of a block's centre (u, v: block indices centred on and
// scaled by the measured blocks' extent), fitted by least squares to the log of the measured blocks' values.
struct LogQuadratic {
    double c[6] = {0, 0, 0, 0, 0, 0};
    double u0 = 0, us = 1, v0 = 0, vs = 1;
    double at(double bx, double by) const {
        const double u = (bx - u0) / us, v = (by - v0) / vs;
        return c[0] + c[1] * u + c[2] * v + c[3] * u * u + c[4] * u * v + c[5] * v * v;
    }
};

// Fits a LogQuadratic to channel ch of the blocks [ix0, ix1] x [iy0, iy1] of mean (gw blocks a row, 3 channels).
// False when it cannot be fitted (a value not positive, or a singular system).
bool fit_log_quadratic(const std::vector<double>& mean, int gw, int ch, int ix0, int ix1, int iy0, int iy1,
                       LogQuadratic& q) {
    q.u0 = 0.5 * (ix0 + ix1);
    q.us = std::max(1.0, 0.5 * (ix1 - ix0));
    q.v0 = 0.5 * (iy0 + iy1);
    q.vs = std::max(1.0, 0.5 * (iy1 - iy0));
    std::vector<double> a(36, 0.0), b(6, 0.0);
    for (int by = iy0; by <= iy1; ++by) {
        for (int bx = ix0; bx <= ix1; ++bx) {
            const double m = mean[((size_t)by * gw + bx) * 3 + ch];
            if (!(m > 0) || !std::isfinite(m)) return false;
            const double u = (bx - q.u0) / q.us, v = (by - q.v0) / q.vs;
            const double t[6] = {1.0, u, v, u * u, u * v, v * v}, y = std::log(m);
            for (int i = 0; i < 6; ++i) {
                b[i] += t[i] * y;
                for (int j = 0; j < 6; ++j) a[i * 6 + j] += t[i] * t[j];
            }
        }
    }
    if (!solve_linear(a, b, 6)) return false;
    for (int i = 0; i < 6; ++i) q.c[i] = b[i];
    return true;
}

// Refines the left edge of a rough gate [r0, r1] on a 1D cross-axis median-green profile arr (length n, oriented so r0
// is the outer side). Returns {gate_block, interior_block}. When r0 == 0 (no opaque mask below kFlatMaskLevel), an
// inward rise steeper than kFlatPenumbraSlope EV/half-axis within the outer 6 blocks (rising from the border rather
// than flat across a dark surround before stepping up) marks a defocused holder/carrier penumbra and places the edge
// at its steepest linear rise (the 50% crossing); otherwise the edge stays at 0 with zero margin. When r0 > 0, the gate
// edge goes to the steepest linear rise. Past any detected mask or penumbra edge, the interior starts at least
// margin_blocks inward and skips any leading blocks still rising steeper than kFlatPenumbraTail EV/half-axis.
std::pair<int, int> refine_side(const std::vector<double>& arr, int r0, int r1, int margin_blocks) {
    const int n = (int)arr.size();
    if (n <= 0 || r0 < 0 || r1 >= n || r0 > r1) return {0, n};
    const double half_n = 0.5 * n;
    const int span = r1 - r0 + 1;
    const int max_k = std::min(r1 - 1, r0 + std::max(4, span / 3));
    int g = 0;
    if (r0 == 0) {
        const int edge_end = std::min(max_k, 6);
        double best_snorm = 0.0;
        for (int k = 0; k < edge_end; ++k) {
            if (arr[k] > 0.0 && arr[k + 1] > 0.0) {
                const double sn = std::log2(arr[k + 1] / arr[k]) * half_n;
                if (sn > best_snorm) best_snorm = sn;
            }
        }
        if (best_snorm <= kFlatPenumbraSlope) return {0, 0};
        double best_ds = 0.0;
        int best_lk = 0;
        for (int k = 0; k < edge_end; ++k) {
            const double ds = arr[k + 1] - arr[k];
            if (ds > best_ds) {
                best_ds = ds;
                best_lk = k;
            }
        }
        if (best_lk > 0 && !(arr[best_lk + 1] > arr[0] && arr[1] > arr[0] * 1.005)) return {0, 0};
        g = best_lk + 1;
    } else {
        double best_ds = 0.0;
        int best_lk = std::max(0, r0 - 1);
        const int limit = std::min(r1, std::max(r0 + 2, (r0 + r1) / 2));
        for (int k = std::max(0, r0 - 1); k < limit; ++k) {
            const double ds = arr[k + 1] - arr[k];
            if (ds > best_ds) {
                best_ds = ds;
                best_lk = k;
            }
        }
        g = std::max(r0, best_lk + 1);
    }
    int i = g + margin_blocks;
    while (i < max_k && arr[i] > 0.0 && arr[i + 1] > 0.0 &&
           std::log2(arr[i + 1] / arr[i]) * half_n > kFlatPenumbraTail) {
        ++i;
    }
    return {g, i};
}

// scipy.ndimage.gaussian_filter1d(mode="nearest", truncate=4.0) along one axis of an [h, w] plane.
void gaussian_nearest(std::vector<double>& plane, int h, int w, double sigma, bool along_rows) {
    const int radius = (int)(4.0 * sigma + 0.5);
    std::vector<double> k(2 * radius + 1);
    double sum = 0.0;
    for (int i = -radius; i <= radius; ++i) sum += k[i + radius] = std::exp(-0.5 * i * i / (sigma * sigma));
    for (double& v : k) v /= sum;
    const int n = along_rows ? h : w, lines = along_rows ? w : h;
    std::vector<double> line(n);
    for (int l = 0; l < lines; ++l) {
        auto at = [&](int i) -> double& { return along_rows ? plane[(size_t)i * w + l] : plane[(size_t)l * w + i]; };
        for (int i = 0; i < n; ++i) line[i] = at(i);
        for (int i = 0; i < n; ++i) {
            double acc = 0.0;
            for (int j = -radius; j <= radius; ++j) acc += k[j + radius] * line[std::min(std::max(i + j, 0), n - 1)];
            at(i) = acc;
        }
    }
}

}  // namespace

FlatFieldPtr measure_flat_field(const uint16_t* cfa, size_t pitch, int width, int height, const uint8_t pattern[36],
                                float clip_level, std::string id, FlatMeasurement* found) {
    const int B = kFlatBlock;
    const int half_w = width / 2, half_h = height / 2, gw = half_w / B, gh = half_h / B;
    if (gw < 4 || gh < 4)
        throw std::invalid_argument("flat field: the image is " + std::to_string(width) + "x" +
                                    std::to_string(height) + ", too small for a grid of " + std::to_string(2 * B) +
                                    "-pixel blocks");
    if (!cfa || !pattern) throw std::invalid_argument("flat field: no mosaic or no CFA pattern to measure");
    if (pitch < (size_t)width) throw std::invalid_argument("flat field: the mosaic's pitch is shorter than its width");
    for (int k = 0; k < 36; ++k)
        if (pattern[k] > 2) throw std::invalid_argument("flat field: CFA colour index must be 0, 1 or 2");

    // Per block and channel: the trimmed mean of its half-size samples and the fraction of them clipped (a sample is
    // clipped when a photosite of its colour in its cell is).
    const size_t cells = (size_t)gh * gw;
    std::vector<double> mean(cells * 3), clip(cells * 3), med_g(cells), q10_g(cells);
    std::vector<float> s[3];
    for (int c = 0; c < 3; ++c) s[c].reserve((size_t)B * B);
    for (int by = 0; by < gh; ++by) {
        for (int bx = 0; bx < gw; ++bx) {
            int clipped[3] = {0, 0, 0};
            for (int c = 0; c < 3; ++c) s[c].clear();
            for (int qy = by * B; qy < (by + 1) * B; ++qy) {
                for (int qx = bx * B; qx < (bx + 1) * B; ++qx) {
                    unsigned sum[3] = {0, 0, 0}, n[3] = {0, 0, 0};
                    bool hit[3] = {false, false, false};
                    for (int dy = 0; dy < 2; ++dy) {
                        const int y = 2 * qy + dy;
                        const uint16_t* row = cfa + (size_t)y * pitch;
                        const uint8_t* pat = pattern + (y % 6) * 6;
                        for (int dx = 0; dx < 2; ++dx) {
                            const int x = 2 * qx + dx, c = pat[x % 6];
                            sum[c] += row[x];
                            ++n[c];
                            hit[c] = hit[c] || row[x] >= clip_level;
                        }
                    }
                    for (int c = 0; c < 3; ++c) {
                        if (!n[c]) continue;
                        s[c].push_back((float)sum[c] / (float)n[c]);
                        clipped[c] += hit[c];
                    }
                }
            }
            const size_t cell = (size_t)by * gw + bx;
            for (int c = 0; c < 3; ++c) {
                std::vector<float>& v = s[c];
                if (v.empty())
                    throw std::invalid_argument("flat field: a block holds no sample of a colour (the CFA pattern "
                                                "is not a 3-colour pattern)");
                clip[cell * 3 + c] = (double)clipped[c] / v.size();
                if (c == 1) med_g[cell] = quantile(v, 0.5);
                const double q10 = quantile(v, 0.1), q90 = quantile(v, 0.9);
                if (c == 1) q10_g[cell] = q10;
                double acc = 0.0;
                size_t cnt = 0;
                for (float x : v) {
                    if (x >= q10 && x <= q90) {
                        acc += x;
                        ++cnt;
                    }
                }
                mean[cell * 3 + c] = cnt ? acc / cnt : 0.0;
            }
        }
    }

    // The open gate. First find a rough gate in 2D: a block is open when its median green is above kFlatMaskLevel of
    // the 16th-brightest block (a valid 4x4 interior has at least 16 open blocks even when under 1% of a 100 MP sensor).
    // Rough columns and rows use the median open-block count of non-empty lines so 1-2 border leak lines cannot kill
    // a narrower gate. Then refine all four edges on the middle half of the cross-axis to locate opaque masks' 50%
    // crossings and catch defocused holder/carrier penumbras before applying kFlatEdgeMargin.
    std::vector<double> line;
    std::vector<float> greens(cells);
    for (size_t k = 0; k < cells; ++k) greens[k] = (float)med_g[k];
    const size_t k_bright = cells - std::min<size_t>(16, cells);
    std::nth_element(greens.begin(), greens.begin() + k_bright, greens.end());
    const double bright = greens[k_bright];
    if (!(bright > 0) || !std::isfinite(bright))
        throw std::invalid_argument("flat field: no open gate found in the image (the image is black: is the light "
                                    "off?)");
    std::vector<bool> open_block(cells);
    for (size_t k = 0; k < cells; ++k) open_block[k] = med_g[k] > kFlatMaskLevel * bright;
    std::vector<int> col(gw, 0), row(gh, 0);
    for (int by = 0; by < gh; ++by)
        for (int bx = 0; bx < gw; ++bx) col[bx] += open_block[(size_t)by * gw + bx];
    const auto rx0 = gate_along(col);
    if (rx0.second < rx0.first)
        throw std::invalid_argument("flat field: no open gate found in the image (is the carrier mask covering the "
                                    "sensor, or the light off?)");
    for (int by = 0; by < gh; ++by)
        for (int bx = rx0.first; bx <= rx0.second; ++bx) row[by] += open_block[(size_t)by * gw + bx];
    const auto ry = gate_along(row);
    if (ry.second < ry.first)
        throw std::invalid_argument("flat field: no open gate found in the image (is the carrier mask covering the "
                                    "sensor, or the light off?)");
    std::fill(col.begin(), col.end(), 0);
    for (int by = ry.first; by <= ry.second; ++by)
        for (int bx = 0; bx < gw; ++bx) col[bx] += open_block[(size_t)by * gw + bx];
    const auto rx = gate_along(col);
    if (rx.second < rx.first)
        throw std::invalid_argument("flat field: no open gate found in the image (is the carrier mask covering the "
                                    "sensor, or the light off?)");

    const int margin_blocks = (kFlatEdgeMargin + B - 1) / B;
    const int rh = ry.second - ry.first + 1, rw = rx.second - rx.first + 1;
    const int py0 = rh >= 8 ? ry.first + rh / 4 : ry.first, py1 = rh >= 8 ? ry.second - rh / 4 : ry.second;
    const int px0 = rw >= 8 ? rx.first + rw / 4 : rx.first, px1 = rw >= 8 ? rx.second - rw / 4 : rx.second;
    std::vector<double> prof_x(gw), prof_y(gh);
    for (int bx = 0; bx < gw; ++bx) {
        line.clear();
        for (int by = py0; by <= py1; ++by) line.push_back(med_g[(size_t)by * gw + bx]);
        prof_x[bx] = median(line);
    }
    for (int by = 0; by < gh; ++by) {
        line.clear();
        for (int bx = px0; bx <= px1; ++bx) line.push_back(med_g[(size_t)by * gw + bx]);
        prof_y[by] = median(line);
    }
    std::vector<double> rev_x(prof_x.rbegin(), prof_x.rend()), rev_y(prof_y.rbegin(), prof_y.rend());
    auto xl = refine_side(prof_x, rx.first, rx.second, margin_blocks);
    auto xr = refine_side(rev_x, gw - 1 - rx.second, gw - 1 - rx.first, margin_blocks);
    auto yt = refine_side(prof_y, ry.first, ry.second, margin_blocks);
    auto yb = refine_side(rev_y, gh - 1 - ry.second, gh - 1 - ry.first, margin_blocks);
    // A focused or lightly blurred mask sliver inside the outermost block (under half the block, so med_g stays bright
    // and refine_side sees no rise across medians) still pulls the block's 10th-percentile green well below its median,
    // relative to the adjacent inner block. Place the gate edge at the next block and apply the margin.
    auto line_tail_ratio = [&](bool x_side, int line_idx) {
        std::vector<double> ratio;
        if (x_side) {
            for (int by = py0; by <= py1; ++by) {
                const size_t k = (size_t)by * gw + line_idx;
                if (med_g[k] > 0.0) ratio.push_back(q10_g[k] / med_g[k]);
            }
        } else {
            for (int bx = px0; bx <= px1; ++bx) {
                const size_t k = (size_t)line_idx * gw + bx;
                if (med_g[k] > 0.0) ratio.push_back(q10_g[k] / med_g[k]);
            }
        }
        return ratio.empty() ? 1.0 : median(ratio);
    };
    auto with_cut = [&](std::pair<int, int>& side, bool x_side, int line_idx, int inner_idx) {
        if (side.first != 0 || side.second != 0) return;
        const double outer = line_tail_ratio(x_side, line_idx);
        const double inner = line_tail_ratio(x_side, inner_idx);
        if (outer < kFlatBorderCut * (inner > 0.0 ? inner : 1.0)) side = {1, 1 + margin_blocks};
    };
    with_cut(xl, true, 0, 1);
    with_cut(xr, true, gw - 1, gw - 2);
    with_cut(yt, false, 0, 1);
    with_cut(yb, false, gh - 1, gh - 2);
    const std::pair<int, int> gx{xl.first * B, (gw - xr.first) * B};
    const std::pair<int, int> gy{yt.first * B, (gh - yb.first) * B};
    const std::pair<int, int> ix{xl.second, gw - 1 - xr.second};
    const std::pair<int, int> iy{yt.second, gh - 1 - yb.second};
    if (ix.second - ix.first + 1 < 4 || iy.second - iy.first + 1 < 4)
        throw std::invalid_argument("flat field: no open gate found in the image (is the carrier mask covering the "
                                    "sensor, or the light off?)");

    double worst_clip = 0.0;
    for (int by = iy.first; by <= iy.second; ++by)
        for (int bx = ix.first; bx <= ix.second; ++bx)
            for (int c = 0; c < 3; ++c) worst_clip = std::max(worst_clip, clip[((size_t)by * gw + bx) * 3 + c]);
    if (worst_clip > kFlatClipRefuse)
        throw std::invalid_argument("flat field: the image clips (" + fixed(100.0 * worst_clip, 1) +
                                    "% of a block's samples in a channel): expose it darker");

    // Outside the measured blocks, per channel: the nearest measured block carried along the measured blocks' smooth
    // trend (a quadratic surface in log gain, at most a stop either way), so across the mask's shadow the falloff and
    // the colour's gradient go on to the edge of the frame instead of stopping at the margin (over the mask itself,
    // where no film is, it only keeps the smoothing at the gate's edge from being pulled). Then smoothed.
    std::vector<double> plane((size_t)gh * gw);
    std::vector<float> gain(cells * 3);
    std::vector<float> rough;   // |block / smoothed - 1| of the measured blocks
    double ref[3];
    for (int c = 0; c < 3; ++c) {
        LogQuadratic q;
        const bool trend = fit_log_quadratic(mean, gw, c, ix.first, ix.second, iy.first, iy.second, q);
        for (int by = 0; by < gh; ++by) {
            const int sy = std::min(std::max(by, iy.first), iy.second);
            for (int bx = 0; bx < gw; ++bx) {
                const int sx = std::min(std::max(bx, ix.first), ix.second);
                double v = mean[((size_t)sy * gw + sx) * 3 + c];
                if (trend && (bx != sx || by != sy)) {
                    // At most a stop of trend beyond the nearest measured block.
                    constexpr double kLn2 = 0.69314718055994531;
                    const double d = std::min(std::max(q.at(bx, by) - q.at(sx, sy), -kLn2), kLn2);
                    v *= std::exp(d);
                }
                plane[(size_t)by * gw + bx] = v;
            }
        }
        if (kFlatSmoothBlocks > 0) {
            gaussian_nearest(plane, gh, gw, kFlatSmoothBlocks, true);
            gaussian_nearest(plane, gh, gw, kFlatSmoothBlocks, false);
        }
        for (int by = iy.first; by <= iy.second; ++by) {
            for (int bx = ix.first; bx <= ix.second; ++bx) {
                const double sm = plane[(size_t)by * gw + bx];
                rough.push_back(sm > 0 ? (float)std::fabs(mean[((size_t)by * gw + bx) * 3 + c] / sm - 1.0) : 1.0f);
            }
        }
        const int cy0 = gh / 2, cx0 = gw / 2, half_y = std::max(1, gh / 20), half_x = std::max(1, gw / 20);
        const int c_y0 = std::max(0, cy0 - half_y), c_y1 = std::min(gh - 1, cy0 + half_y);
        const int c_x0 = std::max(0, cx0 - half_x), c_x1 = std::min(gw - 1, cx0 + half_x);
        const bool centered = c_y0 >= iy.first && c_y1 <= iy.second && c_x0 >= ix.first && c_x1 <= ix.second;
        const int cy = centered ? cy0 : (iy.first + iy.second) / 2;
        const int cx = centered ? cx0 : (ix.first + ix.second) / 2;
        const int r_y0 = centered ? c_y0 : std::max(iy.first, cy - half_y);
        const int r_y1 = centered ? c_y1 : std::min(iy.second, cy + half_y);
        const int r_x0 = centered ? c_x0 : std::max(ix.first, cx - half_x);
        const int r_x1 = centered ? c_x1 : std::min(ix.second, cx + half_x);
        line.clear();
        for (int by = r_y0; by <= r_y1; ++by)
            for (int bx = r_x0; bx <= r_x1; ++bx) line.push_back(plane[(size_t)by * gw + bx]);
        ref[c] = median(line);
        if (!(std::isfinite(ref[c]) && ref[c] >= kFlatMinLevel * clip_level))
            throw std::invalid_argument(
                "flat field: the image's centre is " + fixed(ref[c], 1) + " in the " +
                std::string(c == 0 ? "red" : c == 1 ? "green" : "blue") + " channel, below 1/" +
                std::to_string((int)std::lround(1.0 / kFlatMinLevel)) + " of the clip (" + fixed(clip_level, 0) +
                "): is the gate lit? Expose the brightest channel at about 2/3 of white");
        for (size_t k = 0; k < cells; ++k) {
            const double g = plane[k] / ref[c];
            if (!(g >= kFlatGainMin && g <= kFlatGainMax))
                throw std::invalid_argument("flat field: the image is lit " + fixed(g, 4) +
                                            " times its centre at a block (beyond the 1/64 to 64 a flat field may "
                                            "correct)");
            gain[k * 3 + c] = (float)g;
        }
    }

    const double roughness = quantile(rough, 0.99);
    if (roughness > kFlatRoughRefuse)
        throw std::invalid_argument("flat field: the image is not of the empty gate: its blocks depart from a smooth "
                                    "field by " + fixed(100.0 * roughness, 1) + "% (99th percentile; an image of the "
                                    "lit gate departs by well under " + fixed(100.0 * kFlatRoughRefuse, 0) + "%)");
    if (found) {
        *found = FlatMeasurement{};
        found->roughness = roughness;
        found->gate_x0 = gx.first;
        found->gate_x1 = gx.second;
        found->gate_y0 = gy.first;
        found->gate_y1 = gy.second;
        found->interior_x0 = ix.first * B;
        found->interior_x1 = (ix.second + 1) * B;
        found->interior_y0 = iy.first * B;
        found->interior_y1 = (iy.second + 1) * B;
        found->clipped_fraction = worst_clip;
        for (int c = 0; c < 3; ++c) found->centre_level[c] = ref[c];
        found->clip_level = clip_level;
        std::vector<float> g;
        for (int by = iy.first; by <= iy.second; ++by)
            for (int bx = ix.first; bx <= ix.second; ++bx) g.push_back(gain[((size_t)by * gw + bx) * 3 + 1]);
        found->vignetting_ev = std::log2(quantile(g, 0.995) / quantile(g, 0.005));
    }
    return std::make_shared<const FlatField>(std::move(gain), gh, gw, B, half_w, half_h, std::move(id));
}

}  // namespace negicc
