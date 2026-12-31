#include "convert/color_chain.h"
#include "preprocess/flat_field.h"
#include "preprocess/rgb_view.h"
#include "convert/render_cpu.h"
#include "convert/render_gpu.h"
#include "preprocess/debayer.h"
#include "common.h"
#include "search/tone_stage.h"
#include "preprocess/film_base.h"
#include "input/raw_input.h"
#include "libraw/libraw.h"
#include "spektrafilm/kg3.h"

#include <omp.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

// Undefined behaviour the sanitizer finds ends the test: by default it would only be printed.
extern "C" const char* __ubsan_default_options() { return "halt_on_error=1:print_stacktrace=1"; }

using namespace negicc;

static void test_preview_debayer_matches_rgbview_averaged_green() {
    const unsigned int filters = 0xB4B4B4B4u; // RGGB with G1=1, G2=3
    const int W = 24, H = 16, PITCH = 28;
    std::vector<uint16_t> cfa(PITCH * H, 0);
    for (int r = 0; r < H; ++r) {
        for (int c = 0; c < W; ++c) {
            // Make G1 and G2 distinctly different so G1-only and (G1+G2)>>1 differ
            const int col = bayer_color_at(r, c, filters);
            cfa[r * PITCH + c] = (uint16_t)(col * 5000 + r * 37 + c * 13 + 100);
        }
    }

    std::vector<float> gains(4 * 4 * 3, 1.0f);
    for (size_t i = 0; i < gains.size(); ++i) gains[i] = 0.9f + 0.01f * (float)(i % 9);
    FlatField ff(gains, 4, 4, 2, W / 2, H / 2, "test_ff");
    auto tables = ff.tables(W / 2, H / 2, true);

    RgbView full_view = RgbView::from_cfa_half(cfa.data(), PITCH, W, H, filters, nullptr, tables->host(), tables);
    assert(full_view.valid());

    // Sub-ROI at even sensor coordinates (rx=4, ry=2, rw=12, rh=8 -> half-size 2, 1, 6, 4)
    const int rx = 4, ry = 2, rw = 12, rh = 8;
    for (int rot : {0, 90, 180, 270}) {
        for (int hf = 0; hf < 2; ++hf) {
            for (int vf = 0; vf < 2; ++vf) {
                RgbView sub = full_view.crop_and_orient(rx / 2, ry / 2, rw / 2, rh / 2, rot, hf != 0, vf != 0);
                assert(sub.valid());
                std::vector<uint16_t> from_view(sub.width * sub.height * 3);
                sub.materialize(from_view.data());

                std::vector<uint16_t> from_debayer(sub.width * sub.height * 3);
                PreviewDebayerArgs pa{};
                pa.cfa_bayer = cfa.data();
                pa.src_w = W;
                pa.src_h = H;
                pa.rx = rx;
                pa.ry = ry;
                pa.rw = rw;
                pa.rh = rh;
                pa.rot_cw = rot;
                pa.hflip = (hf != 0);
                pa.vflip = (vf != 0);
                pa.dst_w = sub.width;
                pa.dst_h = sub.height;
                pa.filters = filters;
                pa.rgb_out = from_debayer.data();
                pa.flat = tables->host();
                pa.flat_x0 = rx / 2;
                pa.flat_y0 = ry / 2;
                pa.cfa_pitch = PITCH;
                cpu_preview_debayer(pa);

                assert(from_view == from_debayer);
            }
        }
    }
}

static void test_grain_aware_debayer_and_pixel_shift() {
    // Both 0x94949494 (G2=1) and 0xB4B4B4B4 (G2=3) must be accepted as RGGB
    const int W = 8, H = 8;
    std::vector<uint16_t> cfa(W * H, 65500); // near-clip (> 65535 - 64)
    // Set diagonal neighbors around (1,1) (B pixel in RGGB) so 0.25*(r00+r01+r10+r11) = 65500.5 -> rounds to 65501 (away from zero, not 65500 ties-to-even)
    cfa[0 * W + 0] = 65500;
    cfa[0 * W + 2] = 65501;
    cfa[2 * W + 0] = 65500;
    cfa[2 * W + 2] = 65501;

    for (unsigned int f : {0x94949494u, 0xB4B4B4B4u}) {
        std::vector<uint16_t> out(W * H * 3, 0);
        GrainAwareDebayerArgs ga{};
        ga.cfa_bayer = cfa.data();
        ga.src_w = W;
        ga.src_h = H;
        ga.rx = 0;
        ga.ry = 0;
        ga.rw = W;
        ga.rh = H;
        ga.dst_w = W;
        ga.dst_h = H;
        ga.filters = f;
        ga.white_level = 65535.0f;
        ga.rgb_out = out.data();
        cpu_grain_aware_debayer(ga);
        // At (r=1, c=1), R is 0.25 * (65500 + 65501 + 65500 + 65501) = 65500.5 -> std::round -> 65501
        assert(out[(1 * W + 1) * 3 + 0] == 65501);
    }

    // Invalid rotation must throw
    {
        std::vector<uint16_t> out(W * H * 3, 0);
        GrainAwareDebayerArgs ga{};
        ga.cfa_bayer = cfa.data();
        ga.src_w = W;
        ga.src_h = H;
        ga.rw = W;
        ga.rh = H;
        ga.rot_cw = 30;
        ga.dst_w = W;
        ga.dst_h = H;
        ga.filters = 0xB4B4B4B4u;
        ga.rgb_out = out.data();
        bool threw = false;
        try {
            cpu_grain_aware_debayer(ga);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        assert(threw);
    }

    // cpu_pixel_shift_merge at ry=0 accesses r-1 = -1 in bayer_color_at
    {
        std::vector<uint16_t> out(W * H * 3, 0);
        PixelShiftMergeArgs psa{};
        psa.bayer_f0 = cfa.data();
        psa.bayer_f1 = cfa.data();
        psa.bayer_f2 = cfa.data();
        psa.bayer_f3 = cfa.data();
        psa.src_w = W;
        psa.src_h = H;
        psa.rx = 0;
        psa.ry = 0;
        psa.rw = W;
        psa.rh = H;
        psa.dst_w = W;
        psa.dst_h = H;
        psa.filters = 0xB4B4B4B4u;
        psa.rgb_out = out.data();
        cpu_pixel_shift_merge(psa);
        assert(out[0] > 0);

        // Empty destination (both dimensions zero, or one dimension zero with non-zero other dimension) must return
        // cleanly without touching null buffers across all three CPU mosaic passes.
        PixelShiftMergeArgs empty_dst = psa;
        empty_dst.rw = 0;
        empty_dst.rh = 0;
        empty_dst.dst_w = 0;
        empty_dst.dst_h = 0;
        empty_dst.rgb_out = nullptr;
        cpu_pixel_shift_merge(empty_dst);

        PixelShiftMergeArgs one_zero_ps = psa;
        one_zero_ps.dst_w = 0;
        one_zero_ps.dst_h = 4;
        one_zero_ps.rgb_out = nullptr;
        cpu_pixel_shift_merge(one_zero_ps);

        GrainAwareDebayerArgs one_zero_ga{};
        one_zero_ga.cfa_bayer = nullptr;
        one_zero_ga.src_w = W;
        one_zero_ga.src_h = H;
        one_zero_ga.rw = W;
        one_zero_ga.rh = H;
        one_zero_ga.dst_w = 0;
        one_zero_ga.dst_h = 4;
        one_zero_ga.filters = 0x94949494u;
        one_zero_ga.white_level = 65535.0f;
        one_zero_ga.rgb_out = nullptr;
        cpu_grain_aware_debayer(one_zero_ga);

        PreviewDebayerArgs one_zero_pv{};
        one_zero_pv.cfa_bayer = nullptr;
        one_zero_pv.src_w = W;
        one_zero_pv.src_h = H;
        one_zero_pv.rw = W;
        one_zero_pv.rh = H;
        one_zero_pv.dst_w = 0;
        one_zero_pv.dst_h = 4;
        one_zero_pv.filters = 0x94949494u;
        one_zero_pv.rgb_out = nullptr;
        cpu_preview_debayer(one_zero_pv);

        // Non-empty destination with empty ROI (rw == 0, rh == 0) must bypass pixel_shift_rows_cpu and run the
        // reflected per-pixel fallback cleanly.
        std::vector<uint16_t> empty_roi_out(4 * 4 * 3, 0);
        PixelShiftMergeArgs empty_roi = psa;
        empty_roi.rw = 0;
        empty_roi.rh = 0;
        empty_roi.dst_w = 4;
        empty_roi.dst_h = 4;
        empty_roi.rgb_out = empty_roi_out.data();
        cpu_pixel_shift_merge(empty_roi);
        assert(empty_roi_out[0] > 0);
    }
}

// The pixel-shift merge, full and sampled, refuses a white level outside a 16-bit sample's range (it is cast to one),
// naming itself; within the range the sampled merge gives the full merge's pixels at the positions it is given.
static void test_pixel_shift_white_level_range() {
    const int W = 8, H = 6;
    std::vector<uint16_t> cfa(W * H);
    for (int i = 0; i < W * H; ++i) cfa[i] = (uint16_t)(1000 + 37 * i);
    std::vector<uint16_t> full(W * H * 3, 0), samp(4 * 3, 0);
    PixelShiftMergeArgs a{};
    a.bayer_f0 = a.bayer_f1 = a.bayer_f2 = a.bayer_f3 = cfa.data();
    a.src_w = W; a.src_h = H; a.rx = 0; a.ry = 0; a.rw = W; a.rh = H; a.dst_w = W; a.dst_h = H;
    a.filters = 0xB4B4B4B4u;
    const int32_t xy[8] = {1, 1, 2, 1, 1, 2, 7, 5};
    for (float wl : {70000.0f, -1.0f, NAN}) {
        a.white_level = wl;
        a.rgb_out = full.data();
        bool threw = false;
        try {
            cpu_pixel_shift_merge(a);
        } catch (const std::invalid_argument& e) {
            threw = std::string(e.what()).find("cpu_pixel_shift_merge: white_level") == 0;
        }
        assert(threw);
        a.rgb_out = samp.data();
        threw = false;
        try {
            cpu_pixel_shift_merge_sampled(a, xy, 4);
        } catch (const std::invalid_argument& e) {
            threw = std::string(e.what()).find("cpu_pixel_shift_merge_sampled: white_level") == 0;
        }
        assert(threw);
    }
    a.white_level = 4000.0f;
    a.rgb_out = full.data();
    cpu_pixel_shift_merge(a);
    a.rgb_out = samp.data();
    cpu_pixel_shift_merge_sampled(a, xy, 4);
    for (int i = 0; i < 4; ++i)
        for (int c = 0; c < 3; ++c) assert(samp[i * 3 + c] == full[((size_t)xy[2 * i + 1] * W + xy[2 * i]) * 3 + c]);
}

static void test_extract_and_transform_roi_throws_on_mismatch() {
    std::vector<uint16_t> src(8 * 6 * 3, 100);
    std::vector<uint16_t> dst(4 * 4 * 3, 0);
    bool threw = false;
    try {
        // Clamped ROI is 2x4 (since rx=6 on src_w=8), which != dst 4x4
        extract_and_transform_roi(src.data(), dst.data(), 8, 6, 6, 0, 4, 4, 0, false, false, 4, 4);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    assert(threw);
}

static void test_corrupt_npz_overflow_guards() {
    char tmpl[] = "/tmp/negicc_npz_test_XXXXXX";
    int fd = mkstemp(tmpl);
    assert(fd >= 0);
    close(fd);
    std::string path(tmpl);

    // Craft minimal ZIP with 1 central directory entry whose lhoff = 0xFFFFFFF0u (overflows 32-bit lhoff + 30)
    std::vector<uint8_t> zip(46 + 4 + 22, 0);
    // Central directory header at offset 0
    zip[0] = 0x50; zip[1] = 0x4b; zip[2] = 0x01; zip[3] = 0x02;
    zip[20] = 4; // comp_sz
    zip[24] = 4; // uncomp_sz
    zip[28] = 4; // name_len ("a.py")
    // lhoff at pos + 42 = 0xFFFFFFF0
    zip[42] = 0xF0; zip[43] = 0xFF; zip[44] = 0xFF; zip[45] = 0xFF;
    std::memcpy(&zip[46], "a.py", 4);
    // EOCD at offset 50
    const size_t eocd = 50;
    zip[eocd + 0] = 0x50; zip[eocd + 1] = 0x4b; zip[eocd + 2] = 0x05; zip[eocd + 3] = 0x06;
    zip[eocd + 10] = 1; // num_entries = 1
    zip[eocd + 16] = 0; // cd_offset = 0

    {
        std::ofstream ofs(path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(zip.data()), (std::streamsize)zip.size());
    }
    bool threw = false;
    try {
        (void)load_flat_field_file(path);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    assert(threw);

    // Also test oversized uncomp_sz = 0xFFFFFFFFu
    zip[24] = 0xFF; zip[25] = 0xFF; zip[26] = 0xFF; zip[27] = 0xFF;
    {
        std::ofstream ofs(path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(zip.data()), (std::streamsize)zip.size());
    }
    threw = false;
    try {
        (void)load_flat_field_file(path);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    assert(threw);
    std::remove(path.c_str());
}

// A .npy file's bytes: version 1.0 (a 2-byte header length) or 2.0 (4 bytes), the header dict made header_len
// characters long with spaces after its first colon (white space a Python dict literal allows), then the payload.
static std::vector<uint8_t> npy_bytes(int major, const std::string& dict, size_t header_len,
                                      const std::vector<uint8_t>& payload) {
    assert(header_len > dict.size());
    std::string hdr = dict;
    hdr.insert(hdr.find(':') + 1, header_len - 1 - dict.size(), ' ');
    hdr.push_back('\n');
    std::vector<uint8_t> out = {0x93, 'N', 'U', 'M', 'P', 'Y', (uint8_t)major, 0};
    for (int i = 0; i < (major == 1 ? 2 : 4); ++i) out.push_back((uint8_t)(header_len >> (8 * i)));
    out.insert(out.end(), hdr.begin(), hdr.end());
    out.insert(out.end(), payload.begin(), payload.end());
    return out;
}

// A zip of stored (uncompressed) entries, which is what numpy.savez writes for a flat field. unreadable: an entry of
// this name declares one byte more than it holds, so reading it fails.
static void write_stored_zip(const std::string& path,
                             const std::vector<std::pair<std::string, std::vector<uint8_t>>>& entries,
                             const std::string& unreadable = "") {
    std::vector<uint8_t> zip, cd;
    const auto u16 = [](std::vector<uint8_t>& v, uint32_t x) {
        v.push_back((uint8_t)(x & 0xFF));
        v.push_back((uint8_t)((x >> 8) & 0xFF));
    };
    const auto u32 = [&](std::vector<uint8_t>& v, uint32_t x) {
        u16(v, x & 0xFFFF);
        u16(v, x >> 16);
    };
    for (const auto& e : entries) {
        const uint32_t off = (uint32_t)zip.size(), n = (uint32_t)e.second.size(), name = (uint32_t)e.first.size();
        // Local file header: signature, version, flags, method 0 (stored), time, date, CRC, sizes, name, extra.
        u32(zip, 0x04034b50u);
        for (uint32_t x : {20u, 0u, 0u, 0u, 0u}) u16(zip, x);
        for (uint32_t x : {0u, n, n}) u32(zip, x);
        u16(zip, name);
        u16(zip, 0);
        zip.insert(zip.end(), e.first.begin(), e.first.end());
        zip.insert(zip.end(), e.second.begin(), e.second.end());
        // Central directory header: the same, then comment, disk, attributes and the local header's offset.
        u32(cd, 0x02014b50u);
        for (uint32_t x : {20u, 20u, 0u, 0u, 0u, 0u}) u16(cd, x);
        for (uint32_t x : {0u, n, e.first == unreadable ? n + 1 : n}) u32(cd, x);
        for (uint32_t x : {name, 0u, 0u, 0u, 0u}) u16(cd, x);
        u32(cd, 0);
        u32(cd, off);
        cd.insert(cd.end(), e.first.begin(), e.first.end());
    }
    const uint32_t cd_off = (uint32_t)zip.size(), count = (uint32_t)entries.size();
    zip.insert(zip.end(), cd.begin(), cd.end());
    u32(zip, 0x06054b50u);
    for (uint32_t x : {0u, 0u, count, count}) u16(zip, x);
    u32(zip, (uint32_t)cd.size());
    u32(zip, cd_off);
    u16(zip, 0);
    std::ofstream ofs(path, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(zip.data()), (std::streamsize)zip.size());
}

static void test_flat_field_npy_header_of_any_length() {
    // negicc #265: the .npy header was matched with regular expressions that recursed once per character, and a long
    // header overflowed the stack. A header with any amount of white space reads as the short one does.
    char tmpl[] = "/tmp/negicc_npz_header_XXXXXX";
    const int fd = mkstemp(tmpl);
    assert(fd >= 0);
    close(fd);
    const std::string path(tmpl);
    std::vector<float> gains(2 * 2 * 3);
    for (size_t i = 0; i < gains.size(); ++i) gains[i] = 0.5f + 0.03125f * (float)i;
    std::vector<uint8_t> gain(gains.size() * sizeof(float));
    std::memcpy(gain.data(), gains.data(), gain.size());
    const std::string info_text = "{\"block\": 8, \"shape\": [16, 24], \"id\": \"padded\"}";
    const std::vector<uint8_t> info(info_text.begin(), info_text.end());
    const std::string gdict = "{'descr': '<f4', 'fortran_order': False, 'shape': (2, 2, 3), }";
    const std::string idict =
        "{'descr': '|S" + std::to_string(info.size()) + "', 'fortran_order': False, 'shape': (), }";

    write_stored_zip(path,
                     {{"gain.npy", npy_bytes(1, gdict, 118, gain)}, {"info.npy", npy_bytes(1, idict, 118, info)}});
    const FlatFieldPtr brief = load_flat_field_file(path);
    // 40,000 characters in a version 1.0 header, 2 MB in a version 2.0 header.
    write_stored_zip(path, {{"gain.npy", npy_bytes(1, gdict, 40000, gain)},
                            {"info.npy", npy_bytes(2, idict, (size_t)2 << 20, info)}});
    const FlatFieldPtr padded = load_flat_field_file(path);
    assert(brief && padded);
    assert(padded->grid_w() == 2 && padded->grid_h() == 2 && padded->block() == 8);
    assert(padded->half_h() == 16 && padded->half_w() == 24 && padded->id() == "padded");
    assert(padded->gain() == brief->gain() && padded->gain() == gains);

    // A dimension too large for an int is refused as a bad file (it was an uncaught std::out_of_range).
    write_stored_zip(path, {{"gain.npy", npy_bytes(1, "{'descr': '<f4', 'fortran_order': False, "
                                                      "'shape': (99999999999999999999, 2, 3), }", 118, gain)},
                            {"info.npy", npy_bytes(1, idict, 118, info)}});
    bool threw = false;
    try {
        (void)load_flat_field_file(path);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    assert(threw);
    std::remove(path.c_str());
}

static void test_flat_field_reads_its_two_arrays_only() {
    // negicc #264: every entry of the zip was inflated, each into a buffer of its own. A flat field is gain.npy and
    // info.npy: another entry is not read (a real flat field holds a third array), and neither may come twice.
    char tmpl[] = "/tmp/negicc_npz_entries_XXXXXX";
    const int fd = mkstemp(tmpl);
    assert(fd >= 0);
    close(fd);
    const std::string path(tmpl);
    std::vector<float> gains(2 * 2 * 3, 0.75f);
    std::vector<uint8_t> gain(gains.size() * sizeof(float));
    std::memcpy(gain.data(), gains.data(), gain.size());
    const std::string info_text = "{\"block\": 8, \"shape\": [16, 24], \"id\": \"two\"}";
    const std::vector<uint8_t> info(info_text.begin(), info_text.end());
    const std::vector<uint8_t> g =
        npy_bytes(1, "{'descr': '<f4', 'fortran_order': False, 'shape': (2, 2, 3), }", 118, gain);
    const std::vector<uint8_t> i = npy_bytes(
        1, "{'descr': '|S" + std::to_string(info.size()) + "', 'fortran_order': False, 'shape': (), }", 118, info);

    // A third entry that cannot be read: the flat field loads, because that entry is not touched.
    write_stored_zip(path, {{"gain.npy", g}, {"base_gain.npy", g}, {"info.npy", i}}, "base_gain.npy");
    const FlatFieldPtr flat = load_flat_field_file(path);
    assert(flat && flat->id() == "two" && flat->gain() == gains);

    // A record that is not the JSON a flat field holds is reported as the flat field's fault (std::runtime_error with
    // the file), not as the JSON library's own exception.
    const std::string not_json = "block 8";
    write_stored_zip(path, {{"gain.npy", g},
                            {"info.npy", npy_bytes(1, "{'descr': '|S7', 'fortran_order': False, 'shape': (), }", 118,
                                                   std::vector<uint8_t>(not_json.begin(), not_json.end()))}});
    bool named = false;
    try {
        (void)load_flat_field_file(path);
    } catch (const std::runtime_error& e) {
        named = std::string(e.what()).find("flat field") != std::string::npos;
    }
    assert(named);

    for (const char* twice : {"gain.npy", "info.npy"}) {
        const std::vector<uint8_t>& again = std::string(twice) == "gain.npy" ? g : i;
        write_stored_zip(path, {{"gain.npy", g}, {"info.npy", i}, {twice, again}});
        bool threw = false;
        try {
            (void)load_flat_field_file(path);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        assert(threw);
    }
    std::remove(path.c_str());
}

static void test_flat_field_record_numbers() {
    // negicc #289: info.npy's numbers were converted with get<int>(), undefined for a number out of int's range
    // (block 1e+300), and a boolean or a number with a fraction was taken as some int. Each size is a whole number from
    // 1 to INT_MAX and the id a string; any other value is refused with the field named as the record's fault. The
    // sanitizer stops the test at the first case if the conversion is still made.
    char tmpl[] = "/tmp/negicc_npz_record_XXXXXX";
    const int fd = mkstemp(tmpl);
    assert(fd >= 0);
    close(fd);
    const std::string path(tmpl);
    std::vector<float> gains(2 * 2 * 3, 0.75f);
    std::vector<uint8_t> gain(gains.size() * sizeof(float));
    std::memcpy(gain.data(), gains.data(), gain.size());
    const std::vector<uint8_t> g =
        npy_bytes(1, "{'descr': '<f4', 'fortran_order': False, 'shape': (2, 2, 3), }", 118, gain);
    const auto write = [&](const std::string& block, const std::string& h, const std::string& w,
                           const std::string& id) {
        const std::string text = "{\"block\": " + block + ", \"shape\": [" + h + ", " + w + "]" +
                                 (id.empty() ? "" : ", \"id\": " + id) + "}";
        const std::vector<uint8_t> info(text.begin(), text.end());
        write_stored_zip(path, {{"gain.npy", g},
                                {"info.npy", npy_bytes(1, "{'descr': '|S" + std::to_string(info.size()) +
                                                              "', 'fortran_order': False, 'shape': (), }", 118, info)}});
    };
    const auto refused = [&](const std::string& field) {
        try {
            (void)load_flat_field_file(path);
        } catch (const std::exception& e) {
            const std::string m = e.what();
            return m.find("info.npy does not hold a flat field's record (" + field + " is ") != std::string::npos;
        }
        return false;
    };
    const char* bad_sizes[] = {"1e+300", "-1e+300", "3000000000", "-3000000000", "0", "-8", "8.5",
                               "\"8\"", "null", "true", "[8]", "{}"};
    for (const char* bad : bad_sizes) {
        write(bad, "16", "24", "\"r\"");
        assert(refused("block"));
        write("8", bad, "24", "\"r\"");
        assert(refused("shape[0] (half_h)"));
        write("8", "16", bad, "\"r\"");
        assert(refused("shape[1] (half_w)"));
    }
    for (const char* bad : {"5", "null", "true", "[\"r\"]"}) {
        write("8", "16", "24", bad);
        assert(refused("id"));
    }
    // Whole numbers written with a fraction or an exponent are the same sizes; the id may be left out.
    write("8.0", "1.6e1", "24", "");
    const FlatFieldPtr flat = load_flat_field_file(path);
    assert(flat && flat->block() == 8 && flat->half_h() == 16 && flat->half_w() == 24 && flat->gain() == gains);
    write("8", "16", "2147483647", "\"r\"");
    assert(load_flat_field_file(path)->half_w() == 2147483647);
    std::remove(path.c_str());
}

static void test_flat_field_empty_zip_entry() {
    // negicc #265: a stored entry of no bytes was copied with a null pointer. The file is refused (an empty gain.npy
    // has no .npy magic); the sanitizer stops the test if the copy is still made.
    char tmpl[] = "/tmp/negicc_npz_empty_XXXXXX";
    const int fd = mkstemp(tmpl);
    assert(fd >= 0);
    close(fd);
    const std::string path(tmpl);
    write_stored_zip(path, {{"gain.npy", {}}, {"info.npy", {}}});
    bool threw = false;
    try {
        (void)load_flat_field_file(path);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    assert(threw);
    std::remove(path.c_str());
}

// ---- Highlight shoulder ------------------------------------------------------------------------------------

static PipelineConfig make_test_cfg(float x_hi, int encoding = ENCODE_SRGB) {
    PipelineConfig cfg{};
    cfg.knee = 1.0f;  // no soft knee: the test controls the pre-shoulder value through the matrix
    cfg.encoding = encoding;
    set_shoulder(cfg, x_hi);
    return cfg;
}

static void test_shoulder_off_is_bit_identical() {
    const PipelineConfig cfg = make_test_cfg(1.0f);
    const float m[9] = {1.9f, 0.1f, 0.0f, 0.05f, 1.7f, 0.02f, 0.0f, 0.1f, 1.5f};
    int n = 0;
    for (int r = 0; r < 65536; r += 4099) {
        for (int g = 0; g < 65536; g += 5003) {
            for (int b = 0; b < 65536; b += 6007) {
                const uint16_t px[3] = {(uint16_t)r, (uint16_t)g, (uint16_t)b};
                // The pipeline before the shoulder existed: clamp in the PCS to linear sRGB step, then encode.
                Rgb v = load_u16(px);
                v = apply_matrix(m, v);
                v = apply_knee(v, cfg.knee);
                v = apply_profile(cfg.profile, v);
                const Rgb want = encode_output(pcs_to_linear_srgb(v), ENCODE_SRGB);
                const Rgb got = convert_pixel(cfg, m, px);
                assert(std::memcmp(&want, &got, sizeof(Rgb)) == 0);
                // The pre-shoulder value is the same, clamped at 0 only.
                const Rgb pre = convert_pixel_linear(cfg, m, px);
                const Rgb clamped = pcs_to_linear_srgb(v);
                assert(clamp01(pre.r) == clamped.r && clamp01(pre.g) == clamped.g && clamp01(pre.b) == clamped.b);
                ++n;
            }
        }
    }
    assert(n > 100);
}

// A matrix from linear sRGB to linear LargeRGB as neg_process reads it from the two embedded profiles
// (large_output), and the profile's gamma 461/256. Any matrix serves the identity checks below, which recompute
// from it.
static WideOutput test_wide() {
    return WideOutput{{0.5292758f, 0.33015793f, 0.14056627f, 0.09836982f, 0.87346345f, 0.02816673f, 0.01686832f,
                       0.1176494f, 0.86548228f},
                      (float)(256.0 / 461.0)};
}

// -P clay/-P large's kernel (convert_pixel_wide) against the sRGB output's stages on the same pixels: wherever no
// channel of the unclamped linear sRGB value is below 0, its steps 1 to 4 (film profile to linear sRGB, the shoulder,
// the clamp at 1, the tone curve) give exactly the sRGB output's display value through its tone curve, so the result
// equals that value carried through steps 5 to 7, bit for bit. With and without the shoulder, with no tone table and
// with tables that lift and that lower the shadows. Where a channel is below 0 the sRGB output clamps it and the
// kernel does not: there the results differ (the colours sRGB cannot hold), and both stay in [0, 1].
static void test_wide_kernel_matches_srgb_where_unclamped() {
    const WideOutput w = test_wide();
    // Negative off-diagonal terms, so some pixels leave the sRGB gamut below 0.
    const float m[9] = {1.9f, -0.35f, -0.1f, -0.2f, 1.7f, -0.25f, -0.15f, -0.3f, 1.6f};
    const ToneCurve lift{-10.715, 109.956, 0.9879, 0.7233};   // a plan neg_process made on a parity frame
    const ToneCurve lower{6.0, 96.0, 1.1, 1.2};
    for (float x_hi : {1.0f, 1.25f}) {
        for (int t = 0; t < 3; ++t) {
            PipelineConfig cfg = make_test_cfg(x_hi);
            std::vector<float> lut;
            if (t > 0) {
                lut = tone_table(t == 1 ? lift : lower);
                cfg.tone.lut = lut.data();
                cfg.tone.n = kToneTableSize;
            }
            int same = 0, clamped = 0, differ = 0, hi_clamped = 0, hi_differ = 0;
            for (int r = 0; r < 65536; r += 1733) {
                for (int g = 0; g < 65536; g += 1901) {
                    for (int b = 0; b < 65536; b += 2111) {
                        const uint16_t px[3] = {(uint16_t)r, (uint16_t)g, (uint16_t)b};
                        const Rgb got = convert_pixel_wide(cfg, w, m, px);
                        assert(got.r >= 0.0f && got.r <= 1.0f && got.g >= 0.0f && got.g <= 1.0f && got.b >= 0.0f &&
                               got.b <= 1.0f);
                        Rgb v = convert_pixel_display(cfg, m, px);
                        if (cfg.tone.lut) v = apply_tone(cfg.tone, v);
                        const Rgb p = {clamp01(w.m[0] * v.r + w.m[1] * v.g + w.m[2] * v.b),
                                       clamp01(w.m[3] * v.r + w.m[4] * v.g + w.m[5] * v.b),
                                       clamp01(w.m[6] * v.r + w.m[7] * v.g + w.m[8] * v.b)};
                        const Rgb want = {powf(p.r, w.inv_gamma), powf(p.g, w.inv_gamma), powf(p.b, w.inv_gamma)};
                        const Rgb lin = pcs_to_linear_srgb_unclamped(convert_pixel_pcs(cfg, m, px));
                        const bool has_neg = lin.r < 0.0f || lin.g < 0.0f || lin.b < 0.0f;
                        const bool has_hi = x_hi <= 1.0f && (lin.r > 1.0f || lin.g > 1.0f || lin.b > 1.0f);
                        if (!has_neg && !has_hi) {
                            assert(std::memcmp(&want, &got, sizeof(Rgb)) == 0);
                            ++same;
                        } else if (has_neg) {
                            ++clamped;
                            differ += std::memcmp(&want, &got, sizeof(Rgb)) != 0;
                        } else {
                            ++hi_clamped;
                            hi_differ += std::memcmp(&want, &got, sizeof(Rgb)) != 0;
                        }
                    }
                }
            }
            assert(same > 1000 && clamped > 100 && differ > clamped / 2);
            if (x_hi <= 1.0f) assert(hi_clamped > 100 && hi_differ > hi_clamped / 2);
            std::printf("wide kernel, x_hi %.2f, tone %d: %d pixels equal to the sRGB stages, %d neg-clamped "
                        "(%d differ), %d >1-clamped (%d differ)\n", x_hi, t, same, clamped, differ, hi_clamped,
                        hi_differ);
        }
    }
}

// Where the sRGB output clamps a channel at 0, the tone curve still takes its luminance from the sRGB output's
// (clamped) value, so both outputs take the same tone step: the wide-gamut result, carried back to linear sRGB, has
// every channel the sRGB output did not clamp equal to the sRGB output's channel through its tone curve. Reading Y
// from the unclamped channels instead moves those channels too; the count of such pixels shows the check can fail.
static void test_wide_kernel_tone_from_clamped_values() {
    const WideOutput w = test_wide();
    double inv[9];   // linear target -> linear sRGB, by cofactors
    {
        const float* a = w.m;
        const double det = (double)a[0] * (a[4] * a[8] - a[5] * a[7]) - (double)a[1] * (a[3] * a[8] - a[5] * a[6]) +
                           (double)a[2] * (a[3] * a[7] - a[4] * a[6]);
        const double c[9] = {(double)a[4] * a[8] - (double)a[5] * a[7], (double)a[2] * a[7] - (double)a[1] * a[8],
                             (double)a[1] * a[5] - (double)a[2] * a[4], (double)a[5] * a[6] - (double)a[3] * a[8],
                             (double)a[0] * a[8] - (double)a[2] * a[6], (double)a[2] * a[3] - (double)a[0] * a[5],
                             (double)a[3] * a[7] - (double)a[4] * a[6], (double)a[1] * a[6] - (double)a[0] * a[7],
                             (double)a[0] * a[4] - (double)a[1] * a[3]};
        for (int i = 0; i < 9; ++i) inv[i] = c[i] / det;
    }
    const float m[9] = {1.9f, -0.35f, -0.1f, -0.2f, 1.7f, -0.25f, -0.15f, -0.3f, 1.6f};
    const ToneCurve lift{-10.715, 109.956, 0.9879, 0.7233};
    const ToneCurve lower{6.0, 96.0, 1.1, 1.2};
    for (int t = 0; t < 2; ++t) {
        const std::vector<float> lut = tone_table(t == 0 ? lift : lower);
        PipelineConfig cfg = make_test_cfg(1.25f);
        cfg.tone.lut = lut.data();
        cfg.tone.n = kToneTableSize;
        int checked = 0, lifted = 0, unclamped_y_differs = 0;
        double worst = 0.0;
        for (int r = 0; r < 65536; r += 1031) {
            for (int g = 0; g < 65536; g += 1103) {
                for (int b = 0; b < 65536; b += 1201) {
                    const uint16_t px[3] = {(uint16_t)r, (uint16_t)g, (uint16_t)b};
                    const Rgb u = pcs_to_linear_srgb_unclamped(convert_pixel_pcs(cfg, m, px));
                    const float uv[3] = {u.r, u.g, u.b};
                    // The pixels the sRGB output clamps at 0: a channel below 0 before the shoulder. The value after
                    // it does not tell them: above x_hi the blend toward neutral brings most such channels to 0 or
                    // above (is_lifted), where the sRGB output, clamped before its shoulder, has another value.
                    if (!(uv[0] < 0.0f || uv[1] < 0.0f || uv[2] < 0.0f)) continue;
                    Rgb v = apply_shoulder(cfg, u);
                    v = {fminf(v.r, 1.0f), fminf(v.g, 1.0f), fminf(v.b, 1.0f)};
                    const float vv[3] = {v.r, v.g, v.b};
                    const bool is_lifted = !(vv[0] < 0.0f || vv[1] < 0.0f || vv[2] < 0.0f);
                    const Rgb s = apply_tone(cfg.tone, convert_pixel_display(cfg, m, px));  // the sRGB output's
                    const Rgb o = convert_pixel_wide(cfg, w, m, px);
                    const double lp[3] = {std::pow((double)o.r, 1.0 / w.inv_gamma),
                                          std::pow((double)o.g, 1.0 / w.inv_gamma),
                                          std::pow((double)o.b, 1.0 / w.inv_gamma)};
                    // Only pixels inside the wide space (no clamp in step 6) and with the sRGB result in [0, 1].
                    if (lp[0] <= 0.0 || lp[1] <= 0.0 || lp[2] <= 0.0 || lp[0] >= 1.0 || lp[1] >= 1.0 || lp[2] >= 1.0)
                        continue;
                    const float sv[3] = {s.r, s.g, s.b};
                    const Rgb old = apply_tone(cfg.tone, v);   // Y from the unclamped channels
                    const float ov[3] = {old.r, old.g, old.b};
                    bool counted = false, moved = false;
                    for (int k = 0; k < 3; ++k) {
                        if (uv[k] < 0.0f || vv[k] < 0.0f || sv[k] < 0.0f || sv[k] > 1.0f) continue;
                        const double back = inv[3 * k] * lp[0] + inv[3 * k + 1] * lp[1] + inv[3 * k + 2] * lp[2];
                        worst = std::max(worst, std::fabs(back - sv[k]));
                        assert(std::fabs(back - sv[k]) < 2e-5);
                        counted = true;
                        moved |= std::fabs(ov[k] - sv[k]) > 1e-3f;
                    }
                    checked += counted;
                    lifted += counted && is_lifted;
                    unclamped_y_differs += moved;
                }
            }
        }
        assert(checked > 1000 && lifted > 1000 && unclamped_y_differs > checked / 4);
        std::printf("wide kernel, tone %d, clamped pixels: %d checked (%d of them at or above 0 in every channel "
                    "after the shoulder), worst %.2g; Y from unclamped channels would move %d\n", t, checked, lifted,
                    worst, unclamped_y_differs);
    }
}

// The kernel on values the sRGB output never shows: Y at or below 0 (a colour whose negative channels outweigh the
// rest, as film-profile nodes outside the spectral locus give), large negative channels, and NaN and infinities from
// the matrix. The tone curve reads its Y from the clamped values, its lookup clamps Y to its table and its
// colour-difference scale stays at most 8, so every result is finite and in [0, 1], with and without the tone table
// and the shoulder.
static void test_wide_kernel_extreme_inputs() {
    const WideOutput w = test_wide();
    const float nan = std::nanf(""), inf = INFINITY;
    const uint16_t px[3] = {65535, 65535, 65535};
    // Each matrix gives the PCS (X, Y, Z) of its first column, the profile being absent.
    const float pcs[][3] = {{0.05f, -0.01f, 0.3f},   // linear sRGB about (0.03, -0.06, 0.43): Y below 0
                            {0.0f, -0.2f, 0.0f},     // every channel's Y share negative
                            {-5.0f, 2.0f, -3.0f},    // far outside every gamut
                            {nan, 0.5f, 0.5f},
                            {inf, 0.5f, 0.5f},
                            {-inf, 0.5f, 0.5f},
                            {nan, nan, nan},
                            {1e30f, -1e30f, 1e30f}};
    const ToneCurve lift{-10.715, 109.956, 0.9879, 0.7233};
    const std::vector<float> lut = tone_table(lift);
    int y_at_or_below_0 = 0;
    for (float x_hi : {1.0f, 1.25f}) {
        for (int t = 0; t < 2; ++t) {
            PipelineConfig cfg = make_test_cfg(x_hi);
            if (t) {
                cfg.tone.lut = lut.data();
                cfg.tone.n = kToneTableSize;
            }
            for (const auto& c : pcs) {
                const float m[9] = {c[0], 0, 0, c[1], 0, 0, c[2], 0, 0};
                const Rgb lin = pcs_to_linear_srgb_unclamped(convert_pixel_pcs(cfg, m, px));
                y_at_or_below_0 += 0.212671f * lin.r + 0.715160f * lin.g + 0.072169f * lin.b <= 0.0f;
                const Rgb o = convert_pixel_wide(cfg, w, m, px);
                for (float v : {o.r, o.g, o.b}) assert(std::isfinite(v) && v >= 0.0f && v <= 1.0f);
            }
        }
    }
    assert(y_at_or_below_0 >= 8);
}

static void test_shoulder_curve() {
    for (float x_hi : {1.01f, 1.1f, 1.333f, 1.5f}) {
        for (float n : {2.0f, 8.0f}) {
            PipelineConfig cfg{};
            cfg.encoding = ENCODE_SRGB;
            set_shoulder(cfg, x_hi, n);
            assert(cfg.shoulder_x_k > 0.5f && cfg.shoulder_x_k < 1.0f);
            // The identity up to the knee, continuous and with a continuous slope there.
            const float k = cfg.shoulder_x_k;
            assert(apply_shoulder_channel(cfg, 0.5f * k) == 0.5f * k);
            assert(std::fabs(apply_shoulder_channel(cfg, k * 1.0001f) - k * 1.0001f) < 2e-5f);
            const float h = 2e-4f;
            const float slope_below = (apply_shoulder_channel(cfg, k) - apply_shoulder_channel(cfg, k * (1 - h))) / (k * h);
            const float slope_above =
                (apply_shoulder_channel(cfg, k * (1 + h)) - apply_shoulder_channel(cfg, k)) / (k * h);
            assert(std::fabs(slope_below - 1.0f) < 0.01f);
            assert(std::fabs(slope_above - 1.0f) < 0.1f);  // C1 join; the tightest spans curve fastest
            // The ceiling is reached at x_hi, holds above it, and the curve never decreases.
            const float ceiling = srgb_decode(cfg.shoulder_c);
            assert(std::fabs(apply_shoulder_channel(cfg, x_hi * 0.99999f) - ceiling) < 5e-3f);
            assert(std::fabs(apply_shoulder_channel(cfg, x_hi) - ceiling) < 1e-5f);
            assert(apply_shoulder_channel(cfg, 3.0f) == cfg.shoulder_y_c && std::fabs(cfg.shoulder_y_c - ceiling) < 1e-5f);
            float prev = 0.0f;
            for (float x = 0.0f; x < 2.0f; x += 0.001f) {
                const float y = apply_shoulder_channel(cfg, x);
                assert(y >= prev - 1e-6f);
                prev = y;
            }
        }
    }
    // Measured values (double precision bisection): x_hi 1.333, n = 2 -> knee 0.735, the chart white lands at code 245.
    PipelineConfig cfg{};
    cfg.encoding = ENCODE_SRGB;
    set_shoulder(cfg, 1.333f);
    assert(std::fabs(cfg.shoulder_x_k - 0.735f) < 0.005f);
    const float white_code = 255.0f * srgb_encode(apply_shoulder_channel(cfg, 1.0f));
    assert(std::fabs(white_code - 245.1f) < 0.3f);
    // Off, and out of range.
    PipelineConfig off{};
    set_shoulder(off, 1.0f);
    assert(off.shoulder_x_hi == 1.0f);
    set_shoulder(off, 9.0f);
    assert(off.shoulder_x_hi == kShoulderXHiLimit);
    // The ceiling is ramped in: continuous at the on/off boundary, the full 0.988 from 1 + kShoulderRamp.
    {
        PipelineConfig a{}, b{}, c{};
        a.encoding = b.encoding = c.encoding = ENCODE_SRGB;
        set_shoulder(a, 1.0002f);
        set_shoulder(b, 1.0f + kShoulderRamp);
        set_shoulder(c, 1.4f);
        assert(a.shoulder_x_hi > 1.0f && std::fabs(a.shoulder_c - 1.0f) < 1e-3f);
        assert(std::fabs(b.shoulder_c - kShoulderCeiling) < 1e-5f && std::fabs(c.shoulder_c - kShoulderCeiling) < 1e-5f);
        const float white_off = 255.0f * srgb_encode(1.0f);
        assert(std::fabs(255.0f * srgb_encode(apply_shoulder_channel(a, 1.0f)) - white_off) < 0.5f);
        // Neighbouring frames either side of the boundary differ by well under a code of white.
        PipelineConfig lo{}, hi{};
        lo.encoding = hi.encoding = ENCODE_SRGB;
        set_shoulder(lo, 1.0f);
        set_shoulder(hi, 1.005f);
        assert(std::fabs(255.0f * srgb_encode(apply_shoulder_channel(hi, 1.0f)) -
                         255.0f * srgb_encode(apply_shoulder_channel(lo, 1.0f))) < 0.7f);
        // Bad exponents are rejected; every in-range x_hi has a knee.
        bool threw = false;
        try { set_shoulder(a, 1.2f, 0.5f); } catch (const std::invalid_argument&) { threw = true; }
        assert(threw);
        for (float x = 1.0002f; x <= 1.5f; x += 0.0007f) {
            PipelineConfig k{};
            k.encoding = ENCODE_SRGB;
            set_shoulder(k, x);
            assert(k.shoulder_x_hi > 1.0f && k.shoulder_x_k > 0.0f && k.shoulder_x_k < 1.0001f);
        }
    }
    // Only the sRGB encoding applies it.
    const PipelineConfig lin = make_test_cfg(1.3f, ENCODE_SRGB_LINEAR);
    const Rgb v = {1.2f, 0.5f, 0.9f};
    const Rgb same = apply_shoulder(lin, v);
    assert(same.r == v.r && same.g == v.g && same.b == v.b);
}

// The statistics read the pre-shoulder value and the render and the Lab the post-shoulder one.
static void test_shoulder_kernels_agree() {
    const int W = 64, H = 48;
    std::vector<uint16_t> rgb((size_t)W * H * 3);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const float t = (x + y * W) / (float)(W * H);  // 0..1 ramp to well above the chart white
            for (int c = 0; c < 3; ++c) rgb[((size_t)y * W + x) * 3 + c] = (uint16_t)(t * (0.8f + 0.1f * c) * 65535.0f);
        }
    }
    RgbView view = RgbView::from_interleaved_rgb(rgb.data(), W, H, 3);
    const float m[9] = {1.6f, 0, 0, 0, 1.6f, 0, 0, 0, 1.6f};

    PipelineConfig off = make_test_cfg(1.0f), on = make_test_cfg(1.0f);
    set_shoulder(on, 1.25f);

    auto clip = [&](const PipelineConfig& cfg, std::vector<uint64_t>* hist, float* out5) {
        HighlightClipArgs ha{};
        ha.in_view = &view;
        ha.width = W;
        ha.height = H;
        ha.matrices = m;
        ha.n = 1;
        ha.cfg = cfg;
        ha.ceil_lin[0] = ha.ceil_lin[1] = ha.ceil_lin[2] = 0.9f;
        ha.out = out5;
        if (hist) {
            hist->assign(kMaxHistBins, 0);
            ha.max_hist = hist->data();
        }
        cpu_highlight_clip(ha);
    };
    float c_off[5], c_on[5];
    std::vector<uint64_t> h_off, h_on;
    clip(off, &h_off, c_off);
    clip(on, &h_on, c_on);
    // Exceedance and white clip: pre-shoulder, the same either way. The median L* is post-shoulder: lower.
    for (int i = 0; i < 4; ++i) assert(c_off[i] == c_on[i]);
    assert(c_on[4] <= c_off[4]);
    assert(h_off == h_on);
    uint64_t total = 0;
    for (uint64_t v : h_on) total += v;
    assert(total == (uint64_t)W * H);
    const double q = max_hist_quantile(h_on.data(), 0.995);
    assert(q > 1.0 && q < kMaxHistRange);
    // Without the histogram the statistics are unchanged.
    float c_nohist[5];
    clip(on, nullptr, c_nohist);
    for (int i = 0; i < 5; ++i) assert(c_nohist[i] == c_on[i]);

    // Self-consistency: the Lab the intent loss scores is the Lab of the rendered (encoded) output. With the render's
    // own Lab as the target (sigma 1) the loss is zero to float noise; a render without the shoulder is not.
    std::vector<float> rendered((size_t)W * H * 3);
    RenderArgs ra{};
    ra.in_view = &view;
    ra.width = W;
    ra.height = H;
    ra.matrix = m;
    ra.cfg = on;
    ra.out_type = 2;
    ra.out = rendered.data();
    cpu_render(ra);
    std::vector<float> mu((size_t)W * H * 3), sigma((size_t)W * H * 3, 1.0f);
    for (int i = 0; i < W * H; ++i) {
        const Lab lab = srgb_to_lab({rendered[i * 3], rendered[i * 3 + 1], rendered[i * 3 + 2]});
        mu[i * 3] = lab.L;
        mu[i * 3 + 1] = lab.a;
        mu[i * 3 + 2] = lab.b;
    }
    auto loss = [&](const PipelineConfig& cfg) {
        IntentLossArgs ia{};
        ia.in_view = &view;
        ia.width = W;
        ia.height = H;
        ia.matrices = m;
        ia.n = 1;
        ia.cfg = cfg;
        ia.mu = mu.data();
        ia.sigma = sigma.data();
        float out[4];
        ia.out = out;
        cpu_intent_loss(ia);
        return out[0] + out[1] + out[2];
    };
    assert(loss(on) < 1e-2f);
    assert(loss(off) > 1.0f);

    // lab_stats agrees with the render too: its L* histogram counts the post-shoulder values.
    LabStatsRow rows[2];
    for (int k = 0; k < 2; ++k) {
        LabStatsArgs la{};
        la.in_view = &view;
        la.width = W;
        la.height = H;
        la.matrices = m;
        la.n = 1;
        la.cfg = k ? on : off;
        la.out = &rows[k];
        cpu_lab_stats(la);
    }
    assert(rows[0].white_clip == rows[1].white_clip);  // pre-shoulder
    float mean_on = 0, mean_off = 0;
    for (int b = 0; b < kLabBins; ++b) {
        mean_on += rows[1].hist[b] * b;
        mean_off += rows[0].hist[b] * b;
    }
    assert(mean_on < mean_off);
}

// negicc #276: the tone stage's rule when no share of its moves holds both ends, on 512 x 512 pictures through the
// conversion kernel (identity input matrix, no profile, the shoulder off): crushed shadows (input 0) on shadow_pct %
// of the picture, highlights at the neutral display value v (each channel below 65535 before the stage) on
// highlight_pct %, mid-grey elsewhere. The predictions lift L2 by 10, L98 by 6 and the range by 10, so the designed
// curve lifts the shadows and pushes the highlights past white at every share.
struct ToneFallbackCase {
    ToneClipFallback rule;
    const char* name;
    double share, shadow, white, black;  // the kept shares, and the inner crop's shares at 65535 and at 0 after
};
static void check_tone_fallback(int shadow_pct, int highlight_pct, double v, const ToneFallbackCase (&cases)[3]) {
    const int W = 512, H = 512;
    const float ident[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    PipelineConfig cfg{};
    cfg.knee = 1.0f;
    cfg.encoding = ENCODE_SRGB;
    set_shoulder(cfg, 1.0f);
    // The input of the neutral display value v: the pipeline is affine where no channel is clamped, so its matrix is
    // read from differences around a grey input and solved there.
    const uint16_t base = 20000, step = 2000;
    const uint16_t b0[3] = {base, base, base};
    const Rgb d0 = convert_pixel_display(cfg, ident, b0);
    double A[3][3];
    for (int c = 0; c < 3; ++c) {
        uint16_t px[3] = {base, base, base};
        px[c] = base + step;
        const Rgb d = convert_pixel_display(cfg, ident, px);
        A[0][c] = (d.r - d0.r) / step;
        A[1][c] = (d.g - d0.g) / step;
        A[2][c] = (d.b - d0.b) / step;
    }
    const double det = A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1]) -
                       A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0]) +
                       A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0]);
    const double inv[3][3] = {
        {(A[1][1] * A[2][2] - A[1][2] * A[2][1]) / det, (A[0][2] * A[2][1] - A[0][1] * A[2][2]) / det,
         (A[0][1] * A[1][2] - A[0][2] * A[1][1]) / det},
        {(A[1][2] * A[2][0] - A[1][0] * A[2][2]) / det, (A[0][0] * A[2][2] - A[0][2] * A[2][0]) / det,
         (A[0][2] * A[1][0] - A[0][0] * A[1][2]) / det},
        {(A[1][0] * A[2][1] - A[1][1] * A[2][0]) / det, (A[0][1] * A[2][0] - A[0][0] * A[2][1]) / det,
         (A[0][0] * A[1][1] - A[0][1] * A[1][0]) / det}};
    const double dd[3] = {v - d0.r, v - d0.g, v - d0.b};
    uint16_t hl[3];
    for (int c = 0; c < 3; ++c) {
        const double x = base + inv[c][0] * dd[0] + inv[c][1] * dd[1] + inv[c][2] * dd[2];
        assert(x >= 0.0 && x <= 65535.0);
        hl[c] = (uint16_t)std::lround(x);
    }
    // The mid-grey: the grey input level whose display luminance is nearest 0.18.
    auto lum = [&](uint16_t g) {
        const uint16_t px[3] = {g, g, g};
        const Rgb d = convert_pixel_display(cfg, ident, px);
        return 0.212671 * d.r + 0.715160 * d.g + 0.072169 * d.b;
    };
    int lo = 0, hi = 65535;
    while (hi - lo > 1) {
        const int m = (lo + hi) / 2;
        (lum((uint16_t)m) < 0.18 ? lo : hi) = m;
    }
    const uint16_t mid =
        (uint16_t)(std::fabs(lum((uint16_t)lo) - 0.18) <= std::fabs(lum((uint16_t)hi) - 0.18) ? lo : hi);
    std::vector<uint16_t> img((size_t)W * H * 3);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            uint32_t h = (uint32_t)x * 73856093u ^ (uint32_t)y * 19349663u;  // a class 0..99 not periodic in x or y
            h ^= h >> 13; h *= 0x5bd1e995u; h ^= h >> 15;
            const int k = (int)(h % 100u);
            for (int c = 0; c < 3; ++c)
                img[((size_t)y * W + x) * 3 + c] = k < shadow_pct ? 0 : (k < shadow_pct + highlight_pct ? hl[c] : mid);
        }
    // The render's descriptors from its 8-bit picture, the designed plan, the sample and the shares before the stage.
    std::vector<uint8_t> rgb8((size_t)W * H * 3);
    for (size_t i = 0; i < (size_t)W * H; ++i) {
        const Rgb o = convert_pixel(cfg, ident, &img[i * 3]);
        rgb8[i * 3] = quantize_u8(o.r);
        rgb8[i * 3 + 1] = quantize_u8(o.g);
        rgb8[i * 3 + 2] = quantize_u8(o.b);
    }
    const ToneDescriptors d = tone_descriptors(rgb8.data(), (size_t)W * H);
    const double p2 = d.L2 + 10.0, p98 = d.L98 + 6.0, pr = d.range() + 10.0;
    ToneTargets dt;
    const ToneCurve designed = tone_plan(d, p2, p98, pr, 1.0, &dt);
    const std::vector<Rgb> sample = tone_clip_sample(cfg, ident, img.data(), W, H, 3);
    double wb = 0, kb = 0;
    tone_clip_shares(cfg, sample, nullptr, &wb, &kb);
    assert(wb == 0.0);  // the highlights are below 65535 before the stage
    // Every pixel of the inner crop through curve q: the shares at 65535 and at 0.
    auto full = [&](const ToneCurve& q, double* white, double* black) {
        PipelineConfig c = cfg;
        const std::vector<float> lut = tone_table(q);
        c.tone.lut = lut.data();
        c.tone.n = kToneTableSize;
        const InnerCrop ic = compute_inner_crop(W, H, kToneClipCrop);
        long long n = 0, wc = 0, kc = 0;
        for (int y = ic.y0; y < ic.y0 + ic.h; ++y)
            for (int x = ic.x0; x < ic.x0 + ic.w; ++x) {
                const Rgb o = convert_pixel(c, ident, &img[((size_t)y * W + x) * 3]);
                const uint16_t u[3] = {quantize_u16(o.r), quantize_u16(o.g), quantize_u16(o.b)};
                ++n;
                wc += u[0] == 65535 || u[1] == 65535 || u[2] == 65535;
                kc += u[0] == 0 || u[1] == 0 || u[2] == 0;
            }
        *white = (double)wc / n;
        *black = (double)kc / n;
    };
    for (const ToneFallbackCase& t : cases) {
        ToneTargets tt;
        double share = -1, shadow = -1;
        bool fell = false;
        const ToneCurve q = tone_plan_for_image(d, p2, p98, pr, cfg, sample, wb, kb, designed, dt, &tt, &share, &shadow,
                                                t.rule, &fell);
        double white = 0, black = 0;
        full(q, &white, &black);
        std::printf("tone fallback (shadows %d %%, highlights %d %% at %.2f), %s: share %.2f, shadow %.2f, at 65535 "
                    "%.4f, at 0 %.4f\n", shadow_pct, highlight_pct, v, t.name, share, shadow, white, black);
        assert(fell);
        assert(share == t.share && shadow == t.shadow);
        assert(std::fabs(white - t.white) < 0.0005);
        assert(std::fabs(black - t.black) < 0.0005);
    }
}

static void test_tone_fallback_rules() {
    // Highlights first and least total keep the last share with the lift scaled to 0.25, clipping neither end;
    // shadows first (the default) keeps the whole lift and lets the highlights clip.
    check_tone_fallback(30, 20, 0.97, {{kToneFallbackShadowsFirst, "shadows first", 0.0, 1.0, 0.2004, 0.0},
                                       {kToneFallbackHighlightsFirst, "highlights first", 0.0, 0.25, 0.0, 0.0},
                                       {kToneFallbackLeastTotal, "least total", 0.0, 0.25, 0.0, 0.0}});
    // A large crushed region and a small bright one, the bright one so near white that any lift clips it: holding the
    // white end takes the whole lift away, which costs more at 0 than it saves at 65535. Highlights first does it
    // (40 % at 0); least total keeps the designed curve, share 1 with the whole lift (10 % at 65535, none at 0);
    // shadows first keeps the last share with the whole lift.
    check_tone_fallback(40, 10, 0.98, {{kToneFallbackShadowsFirst, "shadows first", 0.0, 1.0, 0.1003, 0.0},
                                       {kToneFallbackHighlightsFirst, "highlights first", 0.0, 0.0, 0.0, 0.3995},
                                       {kToneFallbackLeastTotal, "least total", 1.0, 1.0, 0.1003, 0.0}});
}

// negicc #309 item 3: the film base detector refuses a view that is not valid() and a base read through a crosstalk
// matrix that overflows, and holds the detection's patch box within the decode before it becomes an int. Before: a
// view with null pointers was read (segmentation fault); a crosstalk matrix of 1e308 gave found with an infinite base;
// a box far past the decode came out as patch_too_small through the undefined conversion of its edges.
static void test_film_base_detector_inputs() {
    float out3[3] = {1, 1, 1};
    bool clipped = true;
    RgbView none;
    none.width = 64;
    none.height = 64;   // pointers null
    thinnest_film_base(none, 16000.0f, out3, &clipped);
    assert(out3[0] == 0.0f && out3[1] == 0.0f && out3[2] == 0.0f && !clipped);
    FilmBaseDetection fb;
    assert(!detect_film_base(none, nullptr, 0, 0, nullptr, 16000.0f, fb) && !fb.found);

    std::vector<uint16_t> px(256 * 256 * 3);
    for (size_t i = 0; i < px.size(); i += 3) {
        px[i] = 9000;
        px[i + 1] = 5000;
        px[i + 2] = 2500;
    }
    const RgbView v = RgbView::from_interleaved_rgb(px.data(), 256, 256);
    FrameDetection det;
    det.ok = true;
    det.has_base = true;
    det.conf = 0.9f;
    det.base_box[0] = 20;
    det.base_box[1] = 20;
    det.base_box[2] = 100;
    det.base_box[3] = 100;
    const double xt_huge[9] = {1e308, 0, 0, 0, 1e308, 0, 0, 0, 1e308};
    assert(!detect_film_base(v, &det, 256, 256, xt_huge, 0.0f, fb) && !fb.found);
    const double xt_one[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    assert(detect_film_base(v, &det, 256, 256, xt_one, 0.0f, fb) && fb.found && fb.source == "rebate");
    // A box from far left of the decode to far right of it, on a sensor a quarter of the decode's size (each edge times
    // 4 is past an int's range): its edges, held within the decode, give the whole width.
    det.base_box[0] = -1000000000;
    det.base_box[2] = 2100000000;
    assert(detect_film_base(v, &det, 64, 64, xt_one, 0.0f, fb) && fb.source == "rebate" && fb.box[0] == 0 &&
           fb.box[2] == 256);
}

// negicc #361 items 1 to 3: the film base read from a capture's view (film_base_from_capture) resets its output on
// entry and on a refusal, and the statistics reading sets no tiles' count; it refuses views that are not valid() or
// differ in size, a sensor under 2 x 2 photosites or larger than twice the views, and a white level that is not finite
// or not above 0; and the statistics reading counts its clipping on raw_view. Before: tiles_total kept the tiles'
// count on the statistics reading and on its refusals, a reused output kept the other paths' fields, a white level
// of NaN took a clipped region, a 1 x 1 sensor read the whole view, a sensor larger than the views read past them,
// a view without pixels was read, and a view already divided by its flat field had its clipping counted on itself.
// The views the three tests read: a 256 x 256 half-size view (of a 512 x 512 sensor) of film at 9000, 5000, 2500, and
// one of the same size clipped everywhere (16000 at a white level of 16000).
struct CaptureViews {
    static constexpr int W = 256, H = 256;
    static constexpr float white = 16000.0f;
    std::vector<uint16_t> film = rgb(W, H, 9000, 5000, 2500), blown = rgb(W, H, 16000, 16000, 16000);
    RgbView v = RgbView::from_interleaved_rgb(film.data(), W, H);
    RgbView vb = RgbView::from_interleaved_rgb(blown.data(), W, H);
    static std::vector<uint16_t> rgb(int w, int h, uint16_t r, uint16_t g, uint16_t b) {
        std::vector<uint16_t> px((size_t)w * h * 3);
        for (size_t i = 0; i < px.size(); i += 3) {
            px[i] = r;
            px[i + 1] = g;
            px[i + 2] = b;
        }
        return px;
    }
};

// Item 1: the output is reset on entry and on a refusal; the statistics reading sets no tiles' count.
static void test_film_base_capture_output() {
    CaptureViews c;
    const int W = c.W, H = c.H, roi[4] = {40, 40, 200, 200};
    const double far_colour[3] = {1.0, 1000.0, 1000.0};   // no tile has this base's colour: the tiles find nothing
    FilmBaseCapture out;
    std::string err;
    // The statistics reading (the tiles found nothing): no tiles' count, as the record writes none.
    assert(film_base_from_capture(c.v, c.v, 2 * W, 2 * H, c.white, nullptr, nullptr, far_colour, "stats", out, err));
    assert(out.roi_source == "statistics" && out.tiles_kept == 0 && out.tiles_total == 0);
    // A reused output: each reading leaves none of another's fields.
    out.tiles_kept = 7;
    out.tiles_total = 9;
    out.spread_density = 5.0;
    out.rgb[0] = 42.0;
    assert(film_base_from_capture(c.v, c.v, 2 * W, 2 * H, c.white, roi, nullptr, nullptr, "given", out, err));
    assert(out.roi_source == "given" && out.tiles_kept == 0 && out.tiles_total == 0 && out.rgb[0] == 0.0);
    out.spread_density = 5.0;
    assert(film_base_from_capture(c.v, c.v, 2 * W, 2 * H, c.white, nullptr, nullptr, far_colour, "stats", out, err));
    assert(out.roi_source == "statistics" && out.spread_density == 0.0);
    // A refusal after the tiles (a capture clipped everywhere) leaves the output as it is on entry.
    out.tiles_total = 9;
    assert(!film_base_from_capture(c.vb, c.vb, 2 * W, 2 * H, c.white, nullptr, nullptr, nullptr, "blown", out, err));
    assert(err.find("is clipped") != std::string::npos && out.tiles_total == 0 && out.roi_source.empty());
}

// Item 3: the statistics reading counts the clipping on raw_view: a view already divided by its flat field reads
// film, while the mosaic as recorded clipped everywhere.
static void test_film_base_capture_raw_view() {
    CaptureViews c;
    FilmBaseCapture out;
    std::string err;
    assert(!film_base_from_capture(c.v, c.vb, 2 * c.W, 2 * c.H, c.white, nullptr, nullptr, nullptr, "divided", out,
                                   err));
    assert(err.find("is clipped") != std::string::npos);
}

// Item 2: the inputs.
static void test_film_base_capture_inputs() {
    CaptureViews c;
    const int W = c.W, H = c.H, roi[4] = {40, 40, 200, 200};
    FilmBaseCapture out;
    std::string err;
    // A white level that is not finite or not above 0 (with NaN no sample counted as clipped).
    for (float wl : {std::nanf(""), 0.0f, -1.0f, INFINITY}) {
        err.clear();
        assert(!film_base_from_capture(c.vb, c.vb, 2 * W, 2 * H, wl, roi, nullptr, nullptr, "wl", out, err));
        assert(err.find("white level") != std::string::npos);
    }
    // A sensor under 2 x 2 photosites (no half-size pixel), or larger than twice the views.
    const int sizes[4][2] = {{1, 512}, {512, 1}, {514, 512}, {512, 2 * H + 2}};
    for (const int* s : sizes) {
        err.clear();
        assert(!film_base_from_capture(c.v, c.v, s[0], s[1], c.white, nullptr, nullptr, nullptr, "size", out, err));
        assert(err.find("does not fit its half-size view") != std::string::npos);
    }
    // An odd sensor's last column and row are in no half-size pixel: 513 x 513 fits a 256 x 256 view.
    assert(film_base_from_capture(c.v, c.v, 513, 513, c.white, roi, nullptr, nullptr, "odd", out, err));
    // Views that are not valid(), or of two sizes.
    RgbView none;
    none.width = W;
    none.height = H;   // pointers null
    std::vector<uint16_t> small = CaptureViews::rgb(W / 2, H, 9000, 5000, 2500);
    const RgbView vs = RgbView::from_interleaved_rgb(small.data(), W / 2, H);
    const RgbView* pairs[3][2] = {{&none, &c.v}, {&c.v, &none}, {&c.v, &vs}};
    for (const auto& pair : pairs) {
        err.clear();
        assert(!film_base_from_capture(*pair[0], *pair[1], 2 * W, 2 * H, c.white, nullptr, nullptr, nullptr, "views",
                                       out, err));
        assert(err.find("has no half-size view to read") != std::string::npos);
    }
}

// negicc #407: the two readings negicc #400 added for a white-light capture check their inputs as film_base_from_capture
// does. thinnest_white_light_capture_film_base reads no film ({0, 0, 0}, not at the clip) when either view is not
// valid() or the two differ in size; film_base_over_tiles refuses such views, a white level that is not finite or not
// above 0, and a tile that is not positive in size or not within the views, with its decode_rgb reset. Before: a
// recorded view with null pointers was read (segmentation fault), an empty one compared the decode with the sensor's
// white, a smaller one was read past its end, a white level of NaN took clipped tiles, and a tile off the views was
// read past them (a negative size gave the square root of a negative number its sampling step).
static void test_white_light_capture_thinnest_inputs() {
    CaptureViews c;
    const int W = c.W, H = c.H;
    RgbView none;
    none.width = W;
    none.height = H;   // pointers null
    RgbView empty;     // 0 x 0
    std::vector<uint16_t> small = CaptureViews::rgb(W / 2, H, 9000, 5000, 2500);
    const RgbView vs = RgbView::from_interleaved_rgb(small.data(), W / 2, H);
    const RgbView* pairs[5][2] = {{&c.v, &none}, {&c.v, &empty}, {&c.v, &vs}, {&none, &c.v}, {&vs, &c.v}};
    for (const auto& pair : pairs) {
        float out3[3] = {1, 1, 1};
        bool clipped = true;
        thinnest_white_light_capture_film_base(*pair[0], *pair[1], c.white, out3, &clipped);
        assert(out3[0] == 0.0f && out3[1] == 0.0f && out3[2] == 0.0f && !clipped);
    }
    // Two valid views of one size read the film.
    float out3[3] = {0, 0, 0};
    thinnest_white_light_capture_film_base(c.v, c.v, c.white, out3, nullptr);
    assert(out3[0] > 1.0f && out3[1] > 1.0f && out3[2] > 1.0f);
}

static void test_film_base_over_tiles_inputs() {
    CaptureViews c;
    const int W = c.W, H = c.H;
    std::string err;
    double rgb[3];
    // Valid views and tiles: the tiles' median.
    const std::vector<std::array<int, 4>> good = {{0, 0, 32, 32}, {W - 32, H - 32, 32, 32}};
    assert(film_base_over_tiles(c.v, c.v, c.white, good, "good", rgb, err));
    assert(std::fabs(rgb[0] - 9000.0) < 1.0 && std::fabs(rgb[1] - 5000.0) < 1.0 && std::fabs(rgb[2] - 2500.0) < 1.0);
    // Views that are not valid(), or of two sizes.
    RgbView none;
    none.width = W;
    none.height = H;   // pointers null
    std::vector<uint16_t> small = CaptureViews::rgb(W / 2, H, 9000, 5000, 2500);
    const RgbView vs = RgbView::from_interleaved_rgb(small.data(), W / 2, H);
    const RgbView* pairs[4][2] = {{&none, &c.v}, {&c.v, &none}, {&c.v, &vs}, {&vs, &c.v}};
    for (const auto& pair : pairs) {
        err.clear();
        rgb[0] = rgb[1] = rgb[2] = 1.0;
        assert(!film_base_over_tiles(*pair[0], *pair[1], c.white, good, "views", rgb, err));
        assert(err.find("has no half-size view to read") != std::string::npos);
        assert(rgb[0] == 0.0 && rgb[1] == 0.0 && rgb[2] == 0.0);
    }
    // A white level that is not finite or not above 0 (with NaN no sample counted as clipped).
    for (float wl : {std::nanf(""), 0.0f, -1.0f, INFINITY}) {
        err.clear();
        assert(!film_base_over_tiles(c.vb, c.vb, wl, good, "wl", rgb, err));
        assert(err.find("white level") != std::string::npos);
    }
    // Tiles not positive in size, or not within the views.
    const std::vector<std::array<int, 4>> bad = {{-1, 0, 32, 32}, {0, -1, 32, 32}, {0, 0, 0, 32}, {0, 0, 32, -32},
                                                 {0, 0, -32, -32}, {W - 31, 0, 32, 32}, {0, H - 31, 32, 32},
                                                 {2147483600, 0, 100, 32}};
    for (const auto& t : bad) {
        err.clear();
        rgb[0] = 1.0;
        assert(!film_base_over_tiles(c.v, c.v, c.white, {good[0], t}, "tile", rgb, err));
        assert(err.find("is off the capture's half-size view") != std::string::npos && rgb[0] == 0.0);
    }
}

// negicc #311 item 2: the clip check's grid counts nothing below 0 and no grid for a step not above 0; the debayer and
// merge entries refuse a non-finite white level or eps, and a missing mosaic or output. Before: (4, -5, 0, 4, 4) gave
// 10; step 0 divided by zero; eps +inf set every green estimate to the white level; a null mosaic was read.
static void test_debayer_entry_arguments() {
    assert(sampled_grid_count(4, 0, 0, 4, 4) == 4);
    assert(sampled_grid_count(4, -5, 0, 4, 4) == 4);
    assert(sampled_grid_count(4, 0, -9, 4, 4) == 4);
    assert(sampled_grid_count(0, 0, 0, 4, 4) == 0);
    assert(sampled_grid_count(-4, 0, 0, 4, 4) == 0);

    const int W = 16, H = 16;
    std::vector<uint16_t> cfa(W * H, 1000), out(W * H * 3);
    GrainAwareDebayerArgs ga{};
    ga.cfa_bayer = cfa.data();
    ga.src_w = ga.rw = ga.dst_w = W;
    ga.src_h = ga.rh = ga.dst_h = H;
    ga.filters = 0x94949494u;
    ga.white_level = 16383.0f;
    ga.rgb_out = out.data();
    cpu_grain_aware_debayer(ga);   // valid: no throw
    auto throws = [](auto&& f) {
        try {
            f();
        } catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    };
    for (float eps : {INFINITY, NAN}) {
        GrainAwareDebayerArgs b = ga;
        b.eps = eps;
        assert(throws([&] { cpu_grain_aware_debayer(b); }));
    }
    for (float white : {NAN, INFINITY}) {
        GrainAwareDebayerArgs b = ga;
        b.white_level = white;
        assert(throws([&] { cpu_grain_aware_debayer(b); }));
    }
    const int32_t xy[2] = {1, 1};
    GrainAwareDebayerArgs b = ga;
    b.eps = INFINITY;
    assert(throws([&] { cpu_grain_aware_debayer_sampled(b, xy, 1); }));
    b = ga;
    b.cfa_bayer = nullptr;
    assert(throws([&] { cpu_grain_aware_debayer(b); }));
    assert(throws([&] { cpu_grain_aware_debayer_sampled(b, xy, 1); }));
    b = ga;
    b.src_w = 0;
    assert(throws([&] { cpu_grain_aware_debayer(b); }));
    b = ga;
    b.rgb_out = nullptr;
    assert(throws([&] { cpu_grain_aware_debayer(b); }));
    b = ga;
    assert(throws([&] { cpu_grain_aware_debayer_sampled(b, nullptr, 1); }));
    b.dst_w = 0;   // nothing to write: nothing is checked, as before
    b.cfa_bayer = nullptr;
    cpu_grain_aware_debayer(b);

    PreviewDebayerArgs pa{};
    pa.src_w = pa.rw = W;
    pa.src_h = pa.rh = H;
    pa.dst_w = W / 2;
    pa.dst_h = H / 2;
    pa.filters = 0x94949494u;
    pa.rgb_out = out.data();   // cfa_bayer null
    assert(throws([&] { cpu_preview_debayer(pa); }));

    PixelShiftMergeArgs pm{};
    pm.bayer_f0 = pm.bayer_f1 = pm.bayer_f2 = cfa.data();   // bayer_f3 null
    pm.src_w = pm.rw = pm.dst_w = W;
    pm.src_h = pm.rh = pm.dst_h = H;
    pm.filters = 0x94949494u;
    pm.white_level = 16383.0f;
    pm.rgb_out = out.data();
    assert(throws([&] { cpu_pixel_shift_merge(pm); }));
    assert(throws([&] { cpu_pixel_shift_merge_sampled(pm, xy, 1); }));
}

// negicc #313 item 4: the flat field refuses a mosaic whose pitch is below its width (rows written by several threads
// would overlap), a null mosaic or pattern and a null image; count_clipped counts nothing in a null image. Before: no
// refusal (a data race on overlapping rows), and a null image was read.
static void test_flat_field_entry_arguments() {
    const FlatField flat(std::vector<float>(2 * 2 * 3, 1.0f), 2, 2, 4, 8, 8, "test");
    std::vector<uint16_t> cfa(16 * 16, 1000);
    uint8_t pattern[36];
    for (int k = 0; k < 36; ++k) pattern[k] = (uint8_t)((k / 6) % 2 + (k % 6) % 2);   // RGGB: 0 R, 1 G, 2 B
    flat.apply_cfa(cfa.data(), 16, 16, 16, pattern);   // valid: no throw
    auto throws = [](auto&& f) {
        try {
            f();
        } catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    };
    assert(throws([&] { flat.apply_cfa(cfa.data(), 8, 16, 16, pattern); }));
    assert(throws([&] { flat.apply_cfa(nullptr, 16, 16, 16, pattern); }));
    assert(throws([&] { flat.apply_cfa(cfa.data(), 16, 16, 16, nullptr); }));
    assert(throws([&] { flat.apply(nullptr, 8, 8, true, 65535); }));
    assert(count_clipped(nullptr, 100, 1000) == 0);
}

// negicc #363: akima_interpolate (common.h) is scipy's Akima1DInterpolator (method "akima"): on spektrafilm's Schott
// KG3 transmission as neg_process reads it for the TH-KG3 lamp (3rd_party/spektrafilm/kg3.h, a repeated wavelength's
// later rows dropped, ascending), at every nm of 380-780, within 1e-12 of scipy 1.18.1's values below. Made with:
//   rows = np.loadtxt("KG3.csv", delimiter=","); rows = rows[np.unique(rows[:, 0], return_index=True)[1]]
//   scipy.interpolate.Akima1DInterpolator(rows[:, 0], rows[:, 1])(np.arange(380, 781, 1.0))   # printed with %.17g
// Also its edges: a point outside the data, and fewer than two points, give NaN; two points give their line.
static const double kKg3AkimaScipy[401] = {
    0.86271201777757955, 0.86286207762460188, 0.86283823116948155, 0.86272461587804561, 0.86253001273405372,
    0.86223984669406406, 0.86183954271463414, 0.86131452575232192, 0.86065022076368547, 0.85983205270528251,
    0.8588454465336709, 0.85767632656098491, 0.85640911689707622, 0.85511262377535824, 0.8537855976370663,
    0.85242678892343593, 0.85103494807570224, 0.84960882553510109, 0.84814713413994214, 0.84664438110170581,
    0.84510448576092034, 0.84353775875001802, 0.84195451070143135, 0.84036505224759295, 0.83877969402093522,
    0.83720874665389056, 0.83566252077889158, 0.83415132702837058, 0.83268547603476017, 0.83129516804954506,
    0.83000044293842157, 0.82879316684524362, 0.82766519350819845, 0.82660837666547238, 0.82561457005525229,
    0.82467562741572453, 0.82378340248507631, 0.82292974900149396, 0.82211177537855595, 0.82134829778975837,
    0.82065184704337868, 0.82003383094803206, 0.81950565731233382, 0.81907873394489927, 0.81876446865434327,
    0.81857426924928156, 0.81851954353832934, 0.81860643318699211, 0.81876910869632746, 0.81898098860752899,
    0.8192373935719498, 0.81953364424094266, 0.81986506126586023, 0.82022696529805572, 0.82061467698888158,
    0.82102351698969078, 0.82144880595183611, 0.82194432890268476, 0.82254222136780286, 0.82320375264465451,
    0.8238901909538684, 0.82456280451607267, 0.82518286155189613, 0.82571163028196692, 0.82611037892691397,
    0.82634037570736552, 0.8264045586114841, 0.82641943686462571, 0.82640052792518759, 0.82635395174965032,
    0.82628582829449482, 0.8262022775162019, 0.82610941937125215, 0.82601337381612649, 0.82592026080730563,
    0.82583327760963232, 0.82572347544980529, 0.82558990422370304, 0.82544275389792687, 0.8252922144390783,
    0.82514847581375828, 0.82502172798856832, 0.82492216093010973, 0.82485996460498368, 0.82484533867626275,
    0.82493046645747337, 0.82514665176483426, 0.82547669902970544, 0.82590341268344758, 0.82640959715742068,
    0.8269780568829852, 0.82759159629150159, 0.82823301981432984, 0.82888513188283042, 0.82953548985756431,
    0.83018894944646737, 0.83084520560241493, 0.83150323460452258, 0.83216201273190549, 0.8328205162636787,
    0.83347772147895771, 0.83413260465685779, 0.83478414207649398, 0.83543147234970927, 0.83607577395279387,
    0.83671767138075082, 0.8373573611174272, 0.83799503964666988, 0.8386309034523266, 0.83926514901824412,
    0.83989797282826961, 0.84052957136625028, 0.84116011276693581, 0.84176264147406477, 0.84231364858536062,
    0.84281352271643006, 0.8432626524828799, 0.84366142650031706, 0.844010233384348, 0.84430946175057942,
    0.84455950021461845, 0.84475635485622425, 0.8448743430110659, 0.8449141710261675, 0.84488179505539296,
    0.84478317125260616, 0.84462425577167111, 0.84441100476645159, 0.84414937439081161, 0.84384532079861496,
    0.84350480014372542, 0.8431337685800071, 0.84273818226132391, 0.84229322053032563, 0.84175750783086756,
    0.84115537393916184, 0.84051264304162066, 0.83985513932465616, 0.8392086869746801, 0.83859911017810473,
    0.83805223312134214, 0.83759387999080426, 0.83723943746070972, 0.83694025249763393, 0.83668274101887774,
    0.83646270395585842, 0.83627594223999335, 0.83611825680269969, 0.83598544857539459, 0.8358733184894952,
    0.83577766747641891, 0.83569444993568409, 0.83562880999844324, 0.83559012591985393, 0.83558542608743736,
    0.83562173888871438, 0.83570609271120577, 0.83584551594243273, 0.83604703696991578, 0.83631768418117591,
    0.83666448596373411, 0.83713906686666284, 0.83779934202340645, 0.83860393935997823, 0.83950974168891968,
    0.8404736318227719, 0.84145249257407639, 0.8424032067553745, 0.84328265717920758, 0.84404772665811667,
    0.84467878298012911, 0.84527670012577427, 0.8458486666300955, 0.84638244584548916, 0.84686580112435184,
    0.84728649581907978, 0.84763229328206946, 0.84789095686571747, 0.84805024992242006, 0.84809844923532085,
    0.84804658772057429, 0.84790890113741213, 0.84769227968655214, 0.84740361356871186, 0.84704979298460892,
    0.84663770813496098, 0.84617424922048567, 0.84566630644190066, 0.84512076999992336, 0.84455132227636776,
    0.84396862965939123, 0.84336674968085912, 0.84273952436310318, 0.84208079572845451, 0.8413844057992439,
    0.84064419659780332, 0.83985401014646333, 0.8390076884675558, 0.83810239086433691, 0.83715269647163348,
    0.83616323832137074, 0.83513645115001423, 0.83407476969402905, 0.83298062868988088, 0.8318564628740347,
    0.83070470698295618, 0.82952779575311053, 0.82832855722528709, 0.82711804436972314, 0.82589155776014067,
    0.82463718029502486, 0.82334299487286067, 0.82199708439213304, 0.82058753175132715, 0.81910241984892795,
    0.81752983158342052, 0.81586576002826572, 0.81413524104569734, 0.81235087355686753, 0.81052356372846768,
    0.80866421772718933, 0.8067840147759302, 0.80489774797460167, 0.80300578909693066, 0.80110335865816051,
    0.79918567717353439, 0.79724796515829555, 0.79528544312768745, 0.79329333159695314, 0.79126529063698392,
    0.78918784333142888, 0.7870622223123469, 0.78489255402658786, 0.78268296492100131, 0.78043758144243702,
    0.77816017321152309, 0.77584596450522159, 0.77349668227578661, 0.77111841033157069, 0.7687172324809266,
    0.766299232532207, 0.76386506242105923, 0.76139491815287286, 0.75886810421259832, 0.7562641257827929,
    0.75356142492892964, 0.75067881703669093, 0.74764828328532718, 0.74457255439168524, 0.74155436107261175,
    0.73868802889012042, 0.73595116039647712, 0.73325956728587627, 0.73053177763766763, 0.72768631953120089,
    0.72469324236495791, 0.72163903300522769, 0.71855637227338254, 0.71547529745582594, 0.71242749209757927,
    0.709516434426255, 0.70666562917114883, 0.70370110452322621, 0.70045278463597849, 0.69690975177912418,
    0.69319504634481621, 0.68942207650496823, 0.68569198496591255, 0.68195219369248949, 0.67819541875549083,
    0.67444751524064839, 0.67094524199296335, 0.66803023612012336, 0.66529646293568279, 0.66230394063393949,
    0.65775238124552116, 0.65176326005930096, 0.64834783933429085, 0.64569259730478334, 0.64318304672123638,
    0.64020470033410803, 0.63618720086641189, 0.63139931297704899, 0.62657232874987334, 0.62236912333526684,
    0.61870237697634722, 0.6151720243332518, 0.61149481873119715, 0.60739838400294532, 0.60298214439841813,
    0.59877335969957479, 0.59497147412833207, 0.59128758125847825, 0.58749183972170571, 0.58350502812856697,
    0.57942735269647916, 0.57524618584633003, 0.57084775251712705, 0.56622461826654302, 0.56171338481200717,
    0.55757985691849754, 0.55365494491987532, 0.54966770572655888, 0.54544067028985499, 0.54118247498274674,
    0.53692427967563849, 0.53266608436853025, 0.52840788906142189, 0.52414969375431342, 0.51993678434067991,
    0.5160634138791057, 0.51219975107135729, 0.50787536502201336, 0.50291795646923154, 0.49771716667899479,
    0.49271682186474264, 0.48792245565452641, 0.48324161467762744, 0.4787832975109238, 0.47474290607376646,
    0.4709569046092893, 0.46722460194259013, 0.46334530689876668, 0.45911832830291682, 0.45433995875868205,
    0.44930731287773756, 0.44463940600722074, 0.44022272830987319, 0.43583001855711334, 0.43137374333326994,
    0.42679543578238954, 0.42217135085503732, 0.41760991160528027, 0.4135409478688532, 0.40980613282180406,
    0.40578877987769829, 0.40082361915783327, 0.39530820374962394, 0.39029772982812372, 0.3861539070395979,
    0.38208487166925115, 0.3779967826651795, 0.37383879478968812, 0.36965337114977481, 0.3654726304184312,
    0.36148328100987936, 0.35802033517198845, 0.35457886842112818, 0.35058787633234811, 0.34575337504015591,
    0.34041148999176829, 0.33483344293268902, 0.32928854111500994, 0.32403886657863845, 0.31893546749595653,
    0.31383420061397227, 0.30876724421883639, 0.30376677659669971, 0.29886497603371331, 0.29409402081602792,
    0.28948608922979441, 0.28510415612511625, 0.28107100556620734, 0.27732091048494023, 0.27376749340540407,
    0.27032437685168809, 0.2669507775874479, 0.26375683862515764, 0.26069131755613556, 0.25768237163669838,
    0.25465815812316245, 0.25154683427184454, 0.24827655733906112, 0.24464524730663645, 0.24043193260030912,
    0.23616673831661311, 0.23245300937378766, 0.22956657657616888, 0.22708037071810339, 0.22451413168759377,
    0.22138759937264268, 0.21565870633051545, 0.21093689090688317, 0.20817319708492363, 0.20572204230905539,
    0.20327185690831284, 0.20051107121173034, 0.1972619806701803, 0.19385205089926927, 0.19042189990148853,
    0.18708510933102515, 0.18395526084206609, 0.18097849735464475, 0.17802955915235866, 0.17511712252786557,
    0.1722498646686256, 0.16943383941811996, 0.16664173275204258, 0.16386549825516136, 0.16110701643249858,
    0.15836816778907661};

void test_akima_matches_scipy_on_kg3() {
    std::vector<std::pair<double, double>> rows;
    for (int r = 0; r < kSchottKg3Rows; ++r) {
        bool seen = false;
        for (const auto& p : rows) seen = seen || p.first == kSchottKg3[r][0];
        if (!seen) rows.push_back({kSchottKg3[r][0], kSchottKg3[r][1]});
    }
    std::stable_sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    std::vector<double> x, y, at;
    for (const auto& p : rows) {
        x.push_back(p.first);
        y.push_back(p.second);
    }
    for (int i = 0; i < 401; ++i) at.push_back(380.0 + i);
    const std::vector<double> v = akima_interpolate(x, y, at);
    for (int i = 0; i < 401; ++i) {
        if (!(std::fabs(v[i] - kKg3AkimaScipy[i]) <= 1e-12)) {
            std::fprintf(stderr, "FAIL akima at %g nm: %.17g, scipy %.17g\n", at[i], v[i], kKg3AkimaScipy[i]);
            std::exit(1);
        }
    }
    const std::vector<double> out = akima_interpolate(x, y, {x.front() - 1.0, x.back() + 1.0});
    const std::vector<double> one = akima_interpolate({1.0}, {2.0}, {1.0});
    const std::vector<double> two = akima_interpolate({1.0, 3.0}, {2.0, 6.0}, {2.0});
    if (!std::isnan(out[0]) || !std::isnan(out[1]) || !std::isnan(one[0]) || std::fabs(two[0] - 4.0) > 1e-15) {
        std::fprintf(stderr, "FAIL akima edges: %g %g %g %g\n", out[0], out[1], one[0], two[0]);
        std::exit(1);
    }
}

static void test_grain_aware_debayer_rows_match_pixels() {
    const int orig_threads = omp_get_max_threads();
    uint64_t seed = 0x243f6a8885a308d3ull;
    auto next_u16 = [&]() -> uint16_t {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        return (uint16_t)(seed >> 48);
    };

    struct MosaicCase {
        int w, h;
        size_t pitch;
        std::vector<uint16_t> cfa;
    };
    std::vector<MosaicCase> mosaics;
    auto add_mosaic = [&](int w, int h, size_t pitch, bool clipped_blocks) {
        MosaicCase mc{w, h, pitch, std::vector<uint16_t>(pitch * (size_t)h, 0)};
        for (int r = 0; r < h; ++r) {
            for (int c = 0; c < w; ++c) {
                uint16_t v = next_u16();
                if (clipped_blocks && (r % 7 == 3 || c % 9 == 4)) v = (uint16_t)(65480 + (v & 55));
                mc.cfa[(size_t)r * pitch + (size_t)c] = v;
            }
        }
        mosaics.push_back(std::move(mc));
    };

    // Normal mosaic with pitch > width and clipped blocks, plus tiny mosaics too small to have an interior.
    add_mosaic(19, 17, 25, true);
    add_mosaic(1, 1, 1, false);
    add_mosaic(2, 3, 5, true);
    add_mosaic(4, 4, 6, false);
    add_mosaic(5, 3, 7, true);
    add_mosaic(3, 5, 4, true);

    // Flat field for a 20x16 mosaic (half-size 10x8).
    MosaicCase flat_mc{20, 16, 24, std::vector<uint16_t>(24 * 16, 0)};
    for (int r = 0; r < flat_mc.h; ++r) {
        for (int c = 0; c < flat_mc.w; ++c) {
            flat_mc.cfa[(size_t)r * flat_mc.pitch + (size_t)c] = (r == 5 && c == 6) ? 65520 : next_u16();
        }
    }
    std::vector<float> fgains(4 * 4 * 3, 1.0f);
    for (size_t i = 0; i < fgains.size(); ++i) fgains[i] = 0.85f + 0.03f * (float)(i % 11);
    FlatField ff(fgains, 4, 4, 2, flat_mc.w / 2, flat_mc.h / 2, "debayer_rows_ff");
    auto flat_tables = ff.tables(flat_mc.w, flat_mc.h, false);

    auto compare_region = [&](const MosaicCase& mc, int rx, int ry, int rw, int rh,
                              int rot, bool hf, bool vf, float wl, float eps,
                              const FlatSampleArgs* flat) {
        const bool swapped = (rot == 90 || rot == 270);
        const int dw = swapped ? rh : rw;
        const int dh = swapped ? rw : rh;
        std::vector<uint16_t> got((size_t)dw * dh * 3, 0xBEEF);
        std::vector<uint16_t> want((size_t)dw * dh * 3, 0xCAFE);
        std::vector<int32_t> xy((size_t)dw * dh * 2);
        for (int y = 0; y < dh; ++y) {
            for (int x = 0; x < dw; ++x) {
                const size_t idx = ((size_t)y * dw + (size_t)x) * 2;
                xy[idx + 0] = x;
                xy[idx + 1] = y;
            }
        }
        GrainAwareDebayerArgs ga{};
        ga.cfa_bayer = mc.cfa.data();
        ga.src_w = mc.w;
        ga.src_h = mc.h;
        ga.rx = rx; ga.ry = ry; ga.rw = rw; ga.rh = rh;
        ga.rot_cw = rot; ga.hflip = hf; ga.vflip = vf;
        ga.dst_w = dw; ga.dst_h = dh;
        ga.filters = 0xB4B4B4B4u;
        ga.white_level = wl;
        ga.eps = eps;
        ga.cfa_pitch = mc.pitch;
        if (flat) {
            ga.flat = *flat;
            ga.flat_x0 = rx;
            ga.flat_y0 = ry;
        }
        ga.rgb_out = got.data();
        cpu_grain_aware_debayer(ga);
        ga.rgb_out = want.data();
        cpu_grain_aware_debayer_sampled(ga, xy.data(), (long long)dw * dh);
        assert(got == want);
    };

    int checked = 0;
    const int rots[] = {0, 90, 180, 270};
    const float wls[] = {65535.0f, 16383.0f, 4095.0f};
    const float epss[] = {4096.0f, 0.0f, 1.0f, 1e5f};

    // 1. Extensive regions on the main mosaic (even/odd origins, interior, edges, past edges, 1-px strips).
    struct Rect { int rx, ry, rw, rh; };
    const Rect main_rects[] = {
        {0, 0, 19, 17}, {1, 1, 15, 13}, {2, 2, 13, 11}, {3, 4, 11, 9},
        {-2, -1, 7, 6}, {15, 13, 7, 7}, {-3, 5, 5, 4}, {17, 6, 5, 4},
        {5, -2, 6, 4}, {6, 15, 6, 5}, {0, 0, 1, 17}, {0, 0, 19, 1},
        {7, 8, 1, 1}, {1, 2, 2, 2}, {4, 3, 9, 8}, {0, 1, 18, 15},
        {-1, -1, 21, 19}, {2, 0, 3, 17}, {14, 0, 6, 17}, {0, 14, 19, 5},
        {1, 0, 18, 17}, {0, 2, 19, 14}, {3, 3, 12, 10}, {2, 1, 14, 13}
    };
    omp_set_num_threads(2);
    for (const Rect& rc : main_rects) {
        for (float wl : wls) {
            for (float ep : epss) {
                for (int rot : rots) {
                    for (int hf = 0; hf < 2; ++hf) {
                        for (int vf = 0; vf < 2; ++vf) {
                            compare_region(mosaics[0], rc.rx, rc.ry, rc.rw, rc.rh,
                                           rot, hf != 0, vf != 0, wl, ep, nullptr);
                            ++checked;
                        }
                    }
                }
            }
        }
    }

    // 2. Small mosaics too small to have an interior.
    for (size_t mi = 1; mi < mosaics.size(); ++mi) {
        const MosaicCase& mc = mosaics[mi];
        const Rect small_rects[] = {
            {0, 0, mc.w, mc.h}, {-1, -1, mc.w + 2, mc.h + 2}, {1, 0, mc.w, mc.h}, {0, 1, mc.w, mc.h}
        };
        for (const Rect& rc : small_rects) {
            for (int rot : rots) {
                for (int hf = 0; hf < 2; ++hf) {
                    for (int vf = 0; vf < 2; ++vf) {
                        compare_region(mc, rc.rx, rc.ry, rc.rw, rc.rh,
                                       rot, hf != 0, vf != 0, 65535.0f, 4096.0f, nullptr);
                        ++checked;
                    }
                }
            }
        }
    }

    // 3. Flat field + multi-thread checks at 1, 2, 3, 5 and 8 threads.
    const int threads[] = {1, 2, 3, 5, 8};
    const Rect flat_rects[] = {{0, 0, 20, 16}, {1, 1, 17, 13}, {2, 3, 14, 11}, {3, 2, 11, 12}};
    for (int tc : threads) {
        omp_set_num_threads(tc);
        for (const Rect& rc : flat_rects) {
            for (int rot : rots) {
                for (int hf = 0; hf < 2; ++hf) {
                    for (int vf = 0; vf < 2; ++vf) {
                        compare_region(flat_mc, rc.rx, rc.ry, rc.rw, rc.rh,
                                       rot, hf != 0, vf != 0, 65535.0f, 4096.0f, &flat_tables->host());
                        ++checked;
                    }
                }
            }
        }
        // Also test a larger region at every thread count to exercise multi-thread row splitting.
        compare_region(mosaics[0], 1, 1, 17, 15, 0, false, false, 65535.0f, 4096.0f, nullptr);
        compare_region(mosaics[0], 1, 1, 17, 15, 90, true, false, 16383.0f, 1.0f, nullptr);
        compare_region(mosaics[0], 0, 0, 19, 17, 270, false, true, 65535.0f, 4096.0f, nullptr);
        checked += 3;
    }

    // 4. Non-whole-region output (dst_w != rw) falls back to per-pixel path and matches sampled.
    {
        GrainAwareDebayerArgs ga{};
        ga.cfa_bayer = mosaics[0].cfa.data();
        ga.src_w = mosaics[0].w; ga.src_h = mosaics[0].h;
        ga.rx = 2; ga.ry = 2; ga.rw = 12; ga.rh = 10;
        ga.dst_w = 8; ga.dst_h = 6;
        ga.filters = 0xB4B4B4B4u;
        ga.cfa_pitch = mosaics[0].pitch;
        std::vector<uint16_t> got(8 * 6 * 3, 0), want(8 * 6 * 3, 0);
        std::vector<int32_t> xy(8 * 6 * 2);
        for (int y = 0; y < 6; ++y)
            for (int x = 0; x < 8; ++x) { xy[(y * 8 + x) * 2] = x; xy[(y * 8 + x) * 2 + 1] = y; }
        ga.rgb_out = got.data();
        cpu_grain_aware_debayer(ga);
        ga.rgb_out = want.data();
        cpu_grain_aware_debayer_sampled(ga, xy.data(), 48);
        assert(got == want);
    }

    omp_set_num_threads(orig_threads);
    assert(checked >= 5136);
    std::printf("debayer_rows: %d regions bit-identical across 1, 2, 3, 5, 8 threads.\n", checked);
}

static void test_tone_clip_matches_per_pixel() {
    const int orig_threads = omp_get_max_threads();
    uint64_t seed = 0x55aa1234f00dbeefull;
    auto next_u32 = [&]() -> uint32_t {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        return (uint32_t)(seed >> 32);
    };

    const int W = 131, H = 97;
    const float mat[9] = {1.35f, -0.10f, 0.04f, -0.06f, 1.28f, -0.03f, 0.02f, -0.08f, 1.40f};
    ToneCurve q{-4.0, 104.0, 1.08, 1.15};
    const std::vector<float> lut = tone_table(q);

    for (int stride : {3, 4}) {
        std::vector<uint16_t> img((size_t)W * H * stride);
        for (size_t i = 0; i < img.size(); ++i) img[i] = (uint16_t)(next_u32() & 0xFFFFu);
        for (int mode = 0; mode < 2; ++mode) {
            PipelineConfig pc{};
            pc.knee = mode == 0 ? 0.85f : 1.0f;
            pc.encoding = mode == 0 ? ENCODE_SRGB : ENCODE_SRGB_LINEAR;
            if (mode == 0) set_shoulder(pc, 1.35f);

            const InnerCrop ic = compute_inner_crop(W, H, kToneClipCrop);
            std::vector<int> xs, ys;
            for (int x = ic.x0; x < ic.x0 + ic.w; ++x)
                if (x % kToneClipSampleStep < 2) xs.push_back(x);
            for (int y = ic.y0; y < ic.y0 + ic.h; ++y)
                if (y % kToneClipSampleStep < 2) ys.push_back(y);
            std::vector<Rgb> ref_sample(xs.size() * ys.size());
            for (size_t j = 0; j < ys.size(); ++j)
                for (size_t i = 0; i < xs.size(); ++i)
                    ref_sample[j * xs.size() + i] =
                        convert_pixel_display(pc, mat, img.data() + ((size_t)ys[j] * W + xs[i]) * stride);

            for (int tc : {1, 2, 3, 8}) {
                omp_set_num_threads(tc);
                const std::vector<Rgb> got = tone_clip_sample(pc, mat, img.data(), W, H, stride);
                assert(got.size() == ref_sample.size());
                assert(std::memcmp(got.data(), ref_sample.data(), got.size() * sizeof(Rgb)) == 0);
            }
        }
    }

    // Build sample covering interior, linear tail, near-white boundary, negatives, >1, +/-Inf, and NaN.
    std::vector<Rgb> sample;
    const float edges[] = {
        -std::numeric_limits<float>::infinity(), -1.0f, -0.0f, 0.0f, 1e-7f, 5e-7f, 1e-6f,
        std::nextafter(0.0031308f, 0.0f), 0.0031308f, std::nextafter(0.0031308f, 1.0f),
        0.5f, 0.999f, 0.9999f, 0.99995f, 0.99998f, std::nextafter(1.0f, 0.0f), 1.0f,
        1.5f, std::numeric_limits<float>::infinity(), std::nanf("")
    };
    for (float a : edges) {
        for (float b : edges) sample.push_back({a, b, 0.5f});
    }
    for (int i = 0; i < 4096; ++i) {
        const float r = (float)(next_u32() & 0xFFFFFFu) / (float)0x1000000u;
        const float g = (float)(next_u32() & 0xFFFFFFu) / (float)0x1000000u;
        const float b = (float)(next_u32() & 0xFFFFFFu) / (float)0x1000000u;
        sample.push_back({r, g, b});
    }

    for (int enc : {ENCODE_SRGB, ENCODE_SRGB_LINEAR}) {
        for (int with_q : {0, 1}) {
            PipelineConfig pc{};
            pc.encoding = enc;
            const ToneCurve* qp = with_q ? &q : nullptr;
            // Reference counts via per-pixel apply_tone + encode_output + quantize_u16.
            PipelineConfig rc = pc;
            if (qp) {
                rc.tone.lut = lut.data();
                rc.tone.n = kToneTableSize;
            }
            const bool tone = rc.encoding == ENCODE_SRGB && rc.tone.lut && rc.tone.n > 0;
            long long ref_wc = 0, ref_kc = 0;
            for (const Rgb& s : sample) {
                Rgb v = tone ? apply_tone(rc.tone, s) : s;
                v = encode_output(v, rc.encoding);
                const uint16_t o[3] = {quantize_u16(v.r), quantize_u16(v.g), quantize_u16(v.b)};
                ref_wc += (o[0] == 65535 || o[1] == 65535 || o[2] == 65535);
                ref_kc += (o[0] == 0 || o[1] == 0 || o[2] == 0);
            }
            const double want_w = (double)ref_wc / (double)sample.size();
            const double want_b = (double)ref_kc / (double)sample.size();
            for (int tc : {1, 2, 3, 8}) {
                omp_set_num_threads(tc);
                double got_w = -1.0, got_b = -1.0;
                tone_clip_shares(pc, sample, qp, &got_w, &got_b);
                assert(got_w == want_w && got_b == want_b);
            }
        }
    }
    omp_set_num_threads(orig_threads);
    std::printf("tone_clip: sample and shares bit-identical across 1, 2, 3, 8 threads.\n");
}

static void test_pixel_shift_merge_rows_match_pixels() {
    const int orig_threads = omp_get_max_threads();
    uint64_t seed = 0x1029384756abcdefull;
    auto next_u32 = [&]() -> uint32_t {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        return (uint32_t)(seed >> 32);
    };

    const int W = 40, H = 32, PITCH = 47;
    std::vector<uint16_t> f[4];
    for (int k = 0; k < 4; ++k) {
        f[k].resize((size_t)PITCH * H);
        for (size_t i = 0; i < f[k].size(); ++i) f[k][i] = (uint16_t)(next_u32() % 18000u);
    }
    // Inject clipped photosites.
    for (int r = 4; r < 10; ++r)
        for (int c = 6; c < 12; ++c)
            for (int k = 0; k < 4; ++k) f[k][(size_t)r * PITCH + c] = 16383;

    std::vector<float> gains(4 * 4 * 3);
    for (size_t i = 0; i < gains.size(); ++i) gains[i] = 0.72f + 0.03f * (float)(i % 17);
    FlatField ff(gains, 4, 4, 5, W / 2, H / 2, "ps_ff");
    auto tables = ff.tables(W, H, false);

    const unsigned int filters_list[] = {0x94949494u, 0x16161616u, 0x61616161u, 0x49494949u, 0x00000000u};
    const int rots[] = {0, 90, 180, 270};
    struct Rect { int rx, ry, rw, rh; };
    const Rect rects[] = {
        {0, 0, W, H}, {1, 0, W - 2, H - 1}, {0, 1, W - 1, H - 2}, {5, 3, 19, 15},
        {-2, -1, 12, 10}, {W - 6, H - 5, 10, 9}, {3, 4, 1, 1}, {2, 2, 3, 2},
    };
    const int thread_counts[] = {1, 2, 3, 5, 8};

    int checked = 0;
    for (unsigned int filt : filters_list) {
        for (const Rect& rc : rects) {
            const bool can_flat = (rc.rx >= 0 && rc.ry >= 0 && rc.rx + rc.rw <= W && rc.ry + rc.rh <= H);
            for (int rot : rots) {
                for (bool hf : {false, true}) {
                    for (bool vf : {false, true}) {
                        const int dw = (rot == 90 || rot == 270) ? rc.rh : rc.rw;
                        const int dh = (rot == 90 || rot == 270) ? rc.rw : rc.rh;
                        PixelShiftMergeArgs a{};
                        a.bayer_f0 = f[0].data(); a.bayer_f1 = f[1].data();
                        a.bayer_f2 = f[2].data(); a.bayer_f3 = f[3].data();
                        a.src_w = W; a.src_h = H; a.cfa_pitch = PITCH;
                        a.filters = filt;
                        a.white_level = (checked & 1) ? 16383.0f : 12000.0f;
                        a.rx = rc.rx; a.ry = rc.ry; a.rw = rc.rw; a.rh = rc.rh;
                        a.dst_w = dw; a.dst_h = dh;
                        a.rot_cw = rot; a.hflip = hf; a.vflip = vf;
                        if (can_flat && (checked % 3 == 0)) {
                            a.flat = tables->host();
                            a.flat_x0 = rc.rx;
                            a.flat_y0 = rc.ry;
                        }

                        std::vector<int32_t> xy((size_t)dw * dh * 2);
                        for (int y = 0; y < dh; ++y)
                            for (int x = 0; x < dw; ++x) {
                                xy[((size_t)y * dw + x) * 2 + 0] = x;
                                xy[((size_t)y * dw + x) * 2 + 1] = y;
                            }
                        std::vector<uint16_t> ref((size_t)dw * dh * 3, 0xABCD);
                        a.rgb_out = ref.data();
                        omp_set_num_threads(1);
                        cpu_pixel_shift_merge_sampled(a, xy.data(), (long long)dw * dh);

                        const int tc = thread_counts[checked % 5];
                        omp_set_num_threads(tc);
                        std::vector<uint16_t> got((size_t)dw * dh * 3, 0x1234);
                        a.rgb_out = got.data();
                        cpu_pixel_shift_merge(a);
                        assert(got == ref);
                        ++checked;
                    }
                }
            }
        }
    }

    // Verify FlatField::apply row-hoisted loop matches per-pixel flat_divide bit-for-bit.
    {
        std::vector<uint16_t> got_rgb((size_t)W * H * 3);
        for (size_t i = 0; i < got_rgb.size(); ++i) got_rgb[i] = (uint16_t)(next_u32() & 0xFFFFu);
        std::vector<uint16_t> ref_rgb = got_rgb;
        const FlatSampleArgs fs = tables->host();
        size_t ref_clipped = 0;
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                uint16_t* p = ref_rgb.data() + ((size_t)y * W + x) * 3;
                ref_clipped += (p[0] >= 50000 || p[1] >= 50000 || p[2] >= 50000) ? 1 : 0;
                flat_divide(fs, x, y, p);
            }
        }
        for (int tc : {1, 2, 4, 8}) {
            omp_set_num_threads(tc);
            std::vector<uint16_t> cur = got_rgb;
            const size_t got_clipped = ff.apply(cur.data(), W, H, false, 50000);
            assert(got_clipped == ref_clipped);
            assert(cur == ref_rgb);
        }
    }

    omp_set_num_threads(orig_threads);
    std::printf("pixel_shift_rows: %d regions + FlatField::apply bit-identical across 1, 2, 3, 5, 8 threads.\n", checked);
}

static void test_subtract_cfa_black_in_place() {
    const int orig_threads = omp_get_max_threads();
    uint64_t seed = 0x718293a4b5c6d7e8ull;
    auto next_u32 = [&]() -> uint32_t {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        return (uint32_t)(seed >> 32);
    };

    // Standard Fuji 6x6 X-Trans pattern (0=R, 1=G, 2=B).
    static const char kXTrans[6][6] = {
        {1, 2, 1, 1, 0, 1},
        {0, 1, 0, 2, 1, 2},
        {1, 2, 1, 1, 0, 1},
        {1, 0, 1, 1, 2, 1},
        {2, 1, 2, 0, 1, 0},
        {1, 0, 1, 1, 2, 1},
    };

    const int W = 73, H = 29;  // odd width not a multiple of 2 or 6
    const int TOP = 3, LEFT = 5;
    const int PITCH = LEFT + W + 11;
    const int RAW_H = TOP + H + 4;

    struct PatCase { unsigned dr, dc; };
    const PatCase pat_cases[] = {
        {0, 0}, {1, 1}, {2, 2}, {2, 3}, {3, 4}, {6, 6}, {4, 6}, {3, 2},
    };

    int checked = 0;
    for (int is_xtrans = 0; is_xtrans < 2; ++is_xtrans) {
        for (const auto& pc : pat_cases) {
            std::vector<uint16_t> orig((size_t)PITCH * RAW_H);
            for (size_t i = 0; i < orig.size(); ++i) {
                orig[i] = (i % 7 == 0) ? (uint16_t)(next_u32() % 650u) : (uint16_t)(next_u32() % 16384u);
            }

            LibRaw lr;
            lr.imgdata.idata.filters = is_xtrans ? 9u : 0x94949494u;
            if (is_xtrans) std::memcpy(lr.imgdata.idata.xtrans, kXTrans, sizeof(kXTrans));
            lr.imgdata.sizes.width = W;
            lr.imgdata.sizes.height = H;
            lr.imgdata.sizes.top_margin = TOP;
            lr.imgdata.sizes.left_margin = LEFT;
            lr.imgdata.sizes.raw_width = PITCH;
            lr.imgdata.sizes.raw_height = RAW_H;
            lr.imgdata.sizes.raw_pitch = (unsigned)(PITCH * sizeof(uint16_t));

            lr.imgdata.color.maximum = 16383;
            lr.imgdata.color.black = 512;
            lr.imgdata.color.cblack[0] = 7;
            lr.imgdata.color.cblack[1] = 13;
            lr.imgdata.color.cblack[2] = 19;
            lr.imgdata.color.cblack[3] = 29;
            lr.imgdata.color.cblack[4] = pc.dr;
            lr.imgdata.color.cblack[5] = pc.dc;
            for (unsigned i = 0; i < pc.dr * pc.dc; ++i) {
                lr.imgdata.color.cblack[6 + i] = (unsigned)(next_u32() % 97u);
            }
            const auto saved_color = lr.imgdata.color;

            // Naive per-pixel reference.
            std::vector<uint16_t> want = orig;
            const bool has_pat = pc.dr > 0 && pc.dc > 0;
            int pat_sum[4] = {}, pat_n[4] = {};
            if (has_pat) {
                for (unsigned r = 0; r < pc.dr; ++r)
                    for (unsigned c = 0; c < pc.dc; ++c) {
                        const int k = lr.COLOR((int)r, (int)c) & 3;
                        pat_sum[k] += (int)saved_color.cblack[6 + r * pc.dc + c];
                        pat_n[k]++;
                    }
            }
            int max_blk = (int)saved_color.black;
            for (int k = 0; k < 4; ++k) {
                const int avg = pat_n[k] > 0 ? pat_sum[k] / pat_n[k] : 0;
                max_blk = std::max(max_blk, (int)saved_color.black + (int)saved_color.cblack[k] + avg);
            }
            const float want_wl = std::max(1.0f, (float)((int)saved_color.maximum - max_blk));
            for (int r = 0; r < H; ++r) {
                for (int c = 0; c < W; ++c) {
                    const int k = lr.COLOR(r, c) & 3;
                    int blk = (int)saved_color.black + (int)saved_color.cblack[k];
                    if (has_pat) blk += (int)saved_color.cblack[6 + ((unsigned)r % pc.dr) * pc.dc + ((unsigned)c % pc.dc)];
                    uint16_t& px = want[(size_t)(TOP + r) * PITCH + (LEFT + c)];
                    const int v = (int)px - blk;
                    px = (v > 0) ? (uint16_t)v : 0;
                }
            }

            for (int tc : {1, 2, 3, 8}) {
                omp_set_num_threads(tc);
                std::vector<uint16_t> got = orig;
                lr.imgdata.color = saved_color;
                lr.imgdata.rawdata.raw_image = got.data();
                float got_wl = -1.0f;
                const bool ok = subtract_cfa_black_in_place(&lr, got_wl);
                lr.imgdata.rawdata.raw_image = nullptr;
                assert(ok);
                assert(got_wl == want_wl);
                assert(got == want);
                assert(lr.imgdata.color.black == 0);
                ++checked;
            }
        }
    }
    omp_set_num_threads(orig_threads);
    assert(checked == 64);
    std::printf("black_subtract: %d cases (Bayer + X-Trans, dc in {0,1,2,3,4,6}) bit-identical across 1, 2, 3, 8 threads.\n",
                checked);
}

int main(int argc, char** argv) {
    // One test by name (to show a single case), or all of them.
    if (argc > 1) {
        const std::string t = argv[1];
        if (t == "film_base") test_film_base_detector_inputs();
        else if (t == "film_base_capture_output") test_film_base_capture_output();
        else if (t == "film_base_capture_raw_view") test_film_base_capture_raw_view();
        else if (t == "film_base_capture_inputs") test_film_base_capture_inputs();
        else if (t == "white_light_capture_thinnest") test_white_light_capture_thinnest_inputs();
        else if (t == "film_base_over_tiles") test_film_base_over_tiles_inputs();
        else if (t == "debayer") test_debayer_entry_arguments();
        else if (t == "debayer_rows") test_grain_aware_debayer_rows_match_pixels();
        else if (t == "pixel_shift_rows") test_pixel_shift_merge_rows_match_pixels();
        else if (t == "tone_clip") test_tone_clip_matches_per_pixel();
        else if (t == "black_subtract") test_subtract_cfa_black_in_place();
        else if (t == "flat") test_flat_field_entry_arguments();
        else if (t == "akima") test_akima_matches_scipy_on_kg3();
        else return std::fprintf(stderr, "unknown test %s\n", t.c_str()), 2;
        std::printf("kernels_test %s: passed.\n", t.c_str());
        return 0;
    }
    test_preview_debayer_matches_rgbview_averaged_green();
    test_grain_aware_debayer_and_pixel_shift();
    test_grain_aware_debayer_rows_match_pixels();
    test_pixel_shift_merge_rows_match_pixels();
    test_tone_clip_matches_per_pixel();
    test_subtract_cfa_black_in_place();
    test_extract_and_transform_roi_throws_on_mismatch();
    test_pixel_shift_white_level_range();
    test_corrupt_npz_overflow_guards();
    test_flat_field_npy_header_of_any_length();
    test_flat_field_empty_zip_entry();
    test_flat_field_reads_its_two_arrays_only();
    test_flat_field_record_numbers();
    test_shoulder_off_is_bit_identical();
    test_shoulder_curve();
    test_shoulder_kernels_agree();
    test_wide_kernel_matches_srgb_where_unclamped();
    test_wide_kernel_tone_from_clamped_values();
    test_wide_kernel_extreme_inputs();
    test_tone_fallback_rules();
    test_film_base_detector_inputs();
    test_film_base_capture_output();
    test_film_base_capture_raw_view();
    test_film_base_capture_inputs();
    test_white_light_capture_thinnest_inputs();
    test_film_base_over_tiles_inputs();
    test_debayer_entry_arguments();
    test_flat_field_entry_arguments();
    test_akima_matches_scipy_on_kg3();
    std::printf("kernels_test: all assertions passed.\n");
    return 0;
}
