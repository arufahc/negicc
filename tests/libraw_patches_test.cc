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

// File-less LibRaw::open_bayer unit tests for negicc's parallel LibRaw row patches:
// - 3rd_party/patches/libraw_unpacked_rows.patch (LibRaw::unpacked_load_raw)
// - 3rd_party/patches/libraw_convert_to_rgb_rows.patch (LibRaw::convert_to_rgb_loop)

#include "libraw/libraw.h"

#include <omp.h>

#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

extern "C" const char* __ubsan_default_options() { return "halt_on_error=1:print_stacktrace=1"; }

namespace {

std::vector<uint8_t> pack_u16(const std::vector<uint16_t>& samples, bool big_endian) {
    std::vector<uint8_t> bytes(samples.size() * 2);
    for (size_t i = 0; i < samples.size(); ++i) {
        const uint16_t v = samples[i];
        if (big_endian) {
            bytes[i * 2 + 0] = (uint8_t)(v >> 8);
            bytes[i * 2 + 1] = (uint8_t)(v & 0xFFu);
        } else {
            bytes[i * 2 + 0] = (uint8_t)(v & 0xFFu);
            bytes[i * 2 + 1] = (uint8_t)(v >> 8);
        }
    }
    return bytes;
}

// Covers unpacked_load_raw across > 256 rows (two 256-row batches), right shifts via load_flags, big/little endian,
// and exact in-bounds vs out-of-bounds (margin) data_error accounting across thread counts.
void test_unpacked_load_raw() {
    const uint16_t raw_w = 136;
    const uint16_t raw_h = 300;  // > 256 so two OpenMP batches run: [0, 256) and [256, 300)
    const uint16_t left_m = 4, top_m = 6, right_m = 4, bottom_m = 6;
    const size_t npix = (size_t)raw_w * raw_h;

    const int thread_counts[] = {1, 2, 4, 8};

    // Case 1a: 14-bit little-endian (maximum = 16383 < 0xffff, load_flags = 0), zero overflows.
    {
        std::vector<uint16_t> src(npix);
        for (int r = 0; r < raw_h; ++r) {
            for (int c = 0; c < raw_w; ++c) {
                src[(size_t)r * raw_w + c] = (uint16_t)(((r * 97 + c * 53 + 11) * 17) & 0x3FFFu);
            }
        }
        const std::vector<uint8_t> buf = pack_u16(src, false);
        const unsigned otherflags = (2u << 4);  // 16 - 2 = 14-bit, little-endian, shift = 0

        std::vector<uint16_t> ref_raw;
        for (int tc : thread_counts) {
            omp_set_num_threads(tc);
            LibRaw lr;
            const int rc_open = lr.open_bayer(buf.data(), (unsigned)buf.size(), raw_w, raw_h, left_m, top_m, right_m,
                                              bottom_m, 0, LIBRAW_OPENBAYER_RGGB, 0, otherflags, 0);
            assert(rc_open == LIBRAW_SUCCESS);
            assert(lr.unpack() == LIBRAW_SUCCESS);
            assert(lr.error_count() == 0);
            assert(lr.imgdata.rawdata.raw_image != nullptr);
            std::vector<uint16_t> got(lr.imgdata.rawdata.raw_image, lr.imgdata.rawdata.raw_image + npix);
            assert(got == src);
            if (tc == 1) ref_raw = got;
            else assert(got == ref_raw);
        }
    }

    // Case 1b: 13-bit little-endian with 1-bit right shift (otherflags = (2 << 4) | (1 << 1)):
    // tiff_bps = 13, load_flags = 1, maximum = 8191, bits = 13. Values >= 16384 overflow after >>= 1.
    // Place 5 in-bounds overflows in batch 0 (r < 256), 3 in-bounds overflows in batch 1 (r >= 256),
    // and 4 margin overflows (must NOT count toward error_count()).
    {
        std::vector<uint16_t> src(npix);
        for (int r = 0; r < raw_h; ++r) {
            for (int c = 0; c < raw_w; ++c) {
                // Keep baseline values <= 16383 so (v >> 1) <= 8191 (fits 13 bits).
                src[(size_t)r * raw_w + c] = (uint16_t)(((r * 131 + c * 41 + 7) * 29) & 0x3FFFu);
            }
        }
        const int in_bounds[][2] = {
            {top_m, left_m},              // batch 0 first active pixel
            {50, 20},
            {128, 77},
            {255, raw_w - right_m - 1},   // batch 0 last row
            {200, 64},
            {256, left_m},                // batch 1 first row
            {275, 90},
            {raw_h - bottom_m - 1, 100},  // batch 1 last active row
        };
        for (const auto& pt : in_bounds) {
            src[(size_t)pt[0] * raw_w + pt[1]] = 20001u;  // >>= 1 -> 10000, >> 13 -> 1
        }
        const int out_of_bounds[][2] = {
            {0, left_m},                      // top margin
            {raw_h - 1, left_m + 10},         // bottom margin
            {100, 0},                         // left margin
            {270, raw_w - 1},                 // right margin
        };
        for (const auto& pt : out_of_bounds) {
            src[(size_t)pt[0] * raw_w + pt[1]] = 24003u;  // shifted in-place, ignored by bounds check
        }

        std::vector<uint16_t> expected(npix);
        for (size_t i = 0; i < npix; ++i) expected[i] = (uint16_t)(src[i] >> 1);
        const std::vector<uint8_t> buf = pack_u16(src, false);
        const unsigned otherflags = (2u << 4) | (1u << 1);

        std::vector<uint16_t> ref_raw;
        for (int tc : thread_counts) {
            omp_set_num_threads(tc);
            LibRaw lr;
            const int rc_open = lr.open_bayer(buf.data(), (unsigned)buf.size(), raw_w, raw_h, left_m, top_m, right_m,
                                              bottom_m, 0, LIBRAW_OPENBAYER_RGGB, 0, otherflags, 0);
            assert(rc_open == LIBRAW_SUCCESS);
            assert(lr.unpack() == LIBRAW_SUCCESS);
            assert(lr.error_count() == 8);
            std::vector<uint16_t> got(lr.imgdata.rawdata.raw_image, lr.imgdata.rawdata.raw_image + npix);
            assert(got == expected);
            if (tc == 1) ref_raw = got;
            else assert(got == ref_raw);
        }
    }

    // Case 1c: 13-bit big-endian with 2-bit right shift (otherflags = 1 | (1 << 4) | (2 << 1)).
    {
        std::vector<uint16_t> src(npix);
        for (size_t i = 0; i < npix; ++i) {
            src[i] = (uint16_t)((i * 73 + 19) & 0x7FFFu);  // (v >> 2) <= 8191
        }
        src[(size_t)260 * raw_w + 12] = 0xFFFCu;  // 1 in-bounds overflow in batch 1
        std::vector<uint16_t> expected(npix);
        for (size_t i = 0; i < npix; ++i) expected[i] = (uint16_t)(src[i] >> 2);
        const std::vector<uint8_t> buf = pack_u16(src, true);
        const unsigned otherflags = 1u | (1u << 4) | (2u << 1);

        for (int tc : {1, 4}) {
            omp_set_num_threads(tc);
            LibRaw lr;
            assert(lr.open_bayer(buf.data(), (unsigned)buf.size(), raw_w, raw_h, left_m, top_m, right_m, bottom_m, 0,
                                 LIBRAW_OPENBAYER_RGGB, 0, otherflags, 0) == LIBRAW_SUCCESS);
            assert(lr.unpack() == LIBRAW_SUCCESS);
            assert(lr.error_count() == 1);
            std::vector<uint16_t> got(lr.imgdata.rawdata.raw_image, lr.imgdata.rawdata.raw_image + npix);
            assert(got == expected);
        }
    }
}

// Covers convert_to_rgb_loop across colors == 3, raw_color == 1 (output_color = 0), colors == 4 (four_color_rgb = 1),
// and auto-brightness consumption of the histogram, verifying exact histogram counts and byte-identical pixels across
// 1, 2, 4 and 8 threads.
void test_convert_to_rgb_loop() {
    const struct { uint16_t w, h; } sizes[] = {
        {160, 122},  // not divisible by 4 or 8 (61 rows when half_size == 1): uneven static-schedule slices
        {24,  22},   // open_bayer minimum height (22 < 32 threads, and 11 rows when half_size == 1): idle threads
    };
    const unsigned otherflags = (2u << 4);  // 14-bit, little-endian, shift = 0

    struct Mode {
        const char* name;
        int output_color;
        int four_color_rgb;
        int half_size;
        int no_auto_bright;
        int active_hist_channels;
    };
    const Mode modes[] = {
        {"colors3_srgb",     1, 0, 0, 1, 3},
        {"colors3_autobrt",  1, 0, 0, 0, 3},
        {"raw_color",        0, 0, 0, 1, 3},
        {"colors4_srgb",     1, 1, 1, 1, 4},
    };
    const int thread_counts[] = {1, 2, 4, 8, 32};

    for (const auto& sz : sizes) {
        const uint16_t W = sz.w;
        const uint16_t H = sz.h;
        const size_t npix = (size_t)W * H;

        // Non-uniform 14-bit RGGB synthetic image spanning dark, mid, and near-clip values with distinct G1/G2.
        std::vector<uint16_t> bayer(npix);
        for (int r = 0; r < H; ++r) {
            for (int c = 0; c < W; ++c) {
                const int phase = ((r & 1) << 1) | (c & 1);
                const uint32_t ramp = (uint32_t)((r * 97 + c * 61) % 15000);
                const uint32_t bias = (phase == 0) ? 1200u : (phase == 1 ? 600u : (phase == 2 ? 900u : 300u));
                const uint32_t v = (ramp + bias) > 16383u ? 16383u : (ramp + bias);
                bayer[(size_t)r * W + c] = (uint16_t)v;
            }
        }
        const std::vector<uint8_t> buf = pack_u16(bayer, false);

        for (const Mode& mode : modes) {
            std::vector<uint16_t> ref_img;
            std::vector<int> ref_hist;
            std::vector<uint8_t> ref_mem;

            for (int tc : thread_counts) {
                omp_set_num_threads(tc);
                LibRaw lr;
                assert(lr.open_bayer(buf.data(), (unsigned)buf.size(), W, H, 0, 0, 0, 0, 0, LIBRAW_OPENBAYER_RGGB, 0,
                                     otherflags, 64) == LIBRAW_SUCCESS);

                // Non-trivial camera-to-sRGB matrix (including a 4th column for four_color_rgb = 1) so
                // convert_to_rgb_loop performs real cross-channel multiplies and clipping.
                const float rgb_cam[3][4] = {
                    {1.35f, -0.20f, -0.05f, -0.10f},
                    {-0.12f, 0.85f, -0.10f,  0.37f},
                    {0.02f, -0.18f,  1.28f, -0.12f},
                };
                std::memcpy(lr.imgdata.color.rgb_cam, rgb_cam, sizeof(rgb_cam));
                lr.imgdata.params.output_color = mode.output_color;
                lr.imgdata.params.four_color_rgb = mode.four_color_rgb;
                lr.imgdata.params.half_size = mode.half_size;
                lr.imgdata.params.no_auto_bright = mode.no_auto_bright;
                lr.imgdata.params.output_bps = 16;
                lr.imgdata.params.user_qual = 0;  // fast linear demosaic
                lr.imgdata.params.user_flip = 0;
                lr.imgdata.params.use_fuji_rotate = 0;
                lr.imgdata.params.gamm[0] = 1.0;
                lr.imgdata.params.gamm[1] = 1.0;

                assert(lr.unpack() == LIBRAW_SUCCESS);
                assert(lr.dcraw_process() == LIBRAW_SUCCESS);

                const int ow = lr.imgdata.sizes.width;
                const int oh = lr.imgdata.sizes.height;
                assert(ow == (mode.half_size ? W / 2 : W) && oh == (mode.half_size ? H / 2 : H));
                assert(lr.imgdata.image != nullptr);

                const size_t img_u16s = (size_t)ow * oh * 4;
                std::vector<uint16_t> got_img(img_u16s);
                std::memcpy(got_img.data(), lr.imgdata.image, img_u16s * sizeof(uint16_t));

                const libraw_internal_data_t* idata = lr.get_internal_data_pointer();
                assert(idata != nullptr && idata->output_data.histogram != nullptr);
                const size_t hist_ints = (size_t)4 * LIBRAW_HISTOGRAM_SIZE;
                std::vector<int> got_hist(hist_ints);
                std::memcpy(got_hist.data(), idata->output_data.histogram, hist_ints * sizeof(int));

                // Recompute histogram directly from imgdata.image and verify exact match against convert_to_rgb_loop.
                std::vector<int> expect_hist(hist_ints, 0);
                for (size_t i = 0; i < (size_t)ow * oh; ++i) {
                    for (int c = 0; c < mode.active_hist_channels; ++c) {
                        expect_hist[(size_t)c * LIBRAW_HISTOGRAM_SIZE + (got_img[i * 4 + c] >> 3)]++;
                    }
                }
                assert(got_hist == expect_hist);
                for (int c = 0; c < mode.active_hist_channels; ++c) {
                    long long sum = 0;
                    for (int b = 0; b < LIBRAW_HISTOGRAM_SIZE; ++b)
                        sum += got_hist[(size_t)c * LIBRAW_HISTOGRAM_SIZE + b];
                    assert(sum == (long long)ow * oh);
                }

                int mem_err = 0;
                libraw_processed_image_t* mem = lr.dcraw_make_mem_image(&mem_err);
                assert(mem != nullptr && mem_err == LIBRAW_SUCCESS && mem->data_size > 0);
                std::vector<uint8_t> got_mem(mem->data, mem->data + mem->data_size);
                LibRaw::dcraw_clear_mem(mem);

                if (tc == 1) {
                    ref_img = std::move(got_img);
                    ref_hist = std::move(got_hist);
                    ref_mem = std::move(got_mem);
                } else {
                    assert(got_img == ref_img);
                    assert(got_hist == ref_hist);
                    assert(got_mem == ref_mem);
                }
            }
            std::printf("libraw_patches_test convert_to_rgb_loop (%s, %ux%u): ok across 1/2/4/8/32 threads.\n",
                        mode.name, (unsigned)W, (unsigned)H);
        }
    }
}

}  // namespace

int main() {
    const int orig_threads = omp_get_max_threads();
    test_unpacked_load_raw();
    test_convert_to_rgb_loop();
    omp_set_num_threads(orig_threads);
    std::printf("PASS libraw_patches_test\n");
    return 0;
}
