#include "negicc.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <climits>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace negicc;

// negicc's built-in models, from the tree's root (where make test runs the test).
static const std::string kModels = "models";

// fn() throws std::invalid_argument (and nothing else).
template <class F>
static bool refuses(F fn) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return true;
    } catch (...) {
        return false;
    }
    return false;
}

static std::vector<char> read_bytes(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<char>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

// negicc #298: the intent network's sizes, strides and grid, and what a reload keeps.
static void bounds_and_reload() {
    // compute_aspect_preserved_shape's grid x patch overflowed an int at max_size INT_MAX (134217728 x 16): a side
    // now stops at INT_MAX / patch_size patches.
    {
        const negicc::AspectPreservedShape s = negicc::compute_aspect_preserved_shape(1000, 1000, INT_MAX, 16);
        assert(s.grid_w == INT_MAX / 16 && s.grid_h == INT_MAX / 16);
        assert(s.target_w == s.grid_w * 16 && s.target_h == s.grid_h * 16 && s.target_w > 0);
        int tw = 0, th = 0, gw = 0, gh = 0;
        compute_aspect_preserved_shape(1000, 1000, INT_MAX, 16, tw, th, gw, gh);
        assert(tw == s.target_w && th == s.target_h && gw == s.grid_w && gh == s.grid_h);
    }

    // The engine refuses sizes it cannot infer with, in load and load_memory alike: a patch below 1, a max_size below
    // one patch, and a largest preview ((max_size / patch_size + 1) * patch_size a side) whose values (times 3) do
    // not fit an int. 26751 is the largest max_size for a patch of 16 (1672 * 16 = 26752 a side, 26752^2 * 3 <=
    // INT_MAX); 26752 makes 1673 patches a side.
    const std::string backbone = kModels + "/dinov3-small";
    const std::vector<char> onnx = read_bytes(backbone + "/backbone.onnx");
    assert(!onnx.empty());
    const int bad[][2] = {{INT_MAX, 16}, {512, 0}, {512, -16}, {8, 16}, {92682, 46341}, {30000, 16},
                          {INT_MAX, INT_MAX}, {INT_MAX, 1}, {26752, 16}};
    for (const auto& b : bad) {
        DinoV3Engine e;
        assert(refuses([&] { e.load(backbone, "cpu", 1, b[0], b[1]); }));
        assert(refuses([&] { e.load_memory(nullptr, 0, onnx.data(), onnx.size(), "cpu", 1, b[0], b[1]); }));
        assert(!e.is_loaded());
    }
    const int good[][2] = {{512, 16}, {26751, 16}, {1024, 14}};
    for (const auto& g : good) {
        DinoV3Engine e;
        e.load(backbone, "cpu", 1, g[0], g[1]);
        assert(e.max_size() == g[0] && e.patch_size() == g[1]);
        DinoV3Engine m;
        m.load_memory(nullptr, 0, onnx.data(), onnx.size(), "cpu", 1, g[0], g[1]);
        assert(m.is_loaded());
    }

    // infer refuses a stride short of a row (negative: rows before the buffer; short: overlapping rows). A full row
    // passes the check and reaches the model (a backbone without an adapter, refused there).
    {
        DinoV3Engine e;
        e.load(backbone, "cpu", 1);
        const int w = 64, h = 48;
        std::vector<uint8_t> img((size_t)w * h * 3, 128);
        assert(refuses([&] { e.infer(img.data(), w, h, -w * 3); }));
        assert(refuses([&] { e.infer(img.data(), w, h, w); }));
        assert(refuses([&] { e.infer(img.data(), w, h, w * 3 - 1); }));
        bool reached_model = false;
        try {
            e.infer(img.data(), w, h, w * 3);
        } catch (const std::runtime_error& ex) {
            reached_model = std::string(ex.what()).find("needs an adapter") != std::string::npos;
        }
        assert(reached_model);
    }

    // The public preprocessing refuses sizes below 1 and a short src_stride (it divided by zero, made NaN weights,
    // cells and residuals, or read before the source), and still runs valid calls.
    {
        std::vector<uint8_t> img(16 * 16 * 3, 100), dst(16 * 16 * 3);
        std::vector<float> wts(3), lab(3), mu(3, 50.0f), sigma(3, 1.0f);
        assert(refuses([&] { compute_tone_weights(img.data(), 1, 1, 0, wts.data()); }));
        assert(refuses([&] { compute_tone_weights(img.data(), 0, 1, 16, wts.data()); }));
        assert(refuses([&] { trained_cells_lab(img.data(), 16, 16, 1, 1, 0, lab.data()); }));
        assert(refuses([&] { trained_cells_lab(img.data(), 0, 16, 1, 1, 16, lab.data()); }));
        assert(refuses([&] { self_consistency_residual(img.data(), 16, 16, 1, 1, -1, mu.data(), sigma.data()); }));
        assert(refuses([&] { residual_from_cells(lab.data(), 0, mu.data(), sigma.data()); }));
        for (auto resize : {antialiased_bilinear_resize_rgb, cv_linear_resize_rgb}) {
            assert(refuses([&] { resize(img.data(), 16, 16, 48, dst.data(), 0, 8); }));
            assert(refuses([&] { resize(img.data(), 16, 16, 48, dst.data(), -1, 8); }));
            assert(refuses([&] { resize(img.data(), 0, 16, 48, dst.data(), 8, 8); }));
            assert(refuses([&] { resize(img.data() + 15 * 48, 16, 16, -48, dst.data(), 8, 8); }));
            assert(refuses([&] { resize(img.data(), 16, 16, 47, dst.data(), 8, 8); }));
            resize(img.data(), 16, 16, 48, dst.data(), 8, 8);
            assert(dst[0] == 100);
        }
        compute_tone_weights(img.data(), 1, 1, 16, wts.data());
        assert(wts[0] == 0.0f && wts[1] == 1.0f && wts[2] == 0.0f);   // 100 / 255 is a mid tone
        trained_cells_lab(img.data(), 16, 16, 1, 1, 16, lab.data());
        assert(std::isfinite(lab[0]) && lab[0] > 0.0f);
        assert(std::isfinite(residual_from_cells(lab.data(), 1, mu.data(), sigma.data())));
    }

    // A load starts the engine anew: the adapter and the neutral head of the earlier model do not stay.
    {
        const std::vector<char> head = read_bytes(kModels + "/neutral_head/neutral_head.bin");
        DinoV3Engine e;
        e.load(backbone, "cpu", 1);
        e.load_adapter_file(kModels + "/dinov3-small_portra400", 1);
        e.set_neutral_head(head.data(), head.size());
        assert(e.has_neutral_head() && !e.adapter_path().empty() && !e.adapter_name().empty());
        e.load(backbone, "cpu", 1);
        assert(!e.has_neutral_head() && e.adapter_path().empty() && e.adapter_name().empty());
        e.load_adapter_file(kModels + "/dinov3-small_portra400", 1);
        e.set_neutral_head(head.data(), head.size());
        e.load_memory(nullptr, 0, onnx.data(), onnx.size(), "cpu", 1);
        assert(!e.has_neutral_head() && e.adapter_path().empty() && e.adapter_name().empty());
    }
}

int main() {
    // Known half-way tie cases where round() (half away from zero) and nearbyint() / Python round() (half to even)
    // previously disagreed (finding 3.8):
    // For (w=33, h=64, max_size=512, patch_size=16):
    //   scale = 512 / 64 = 8.0; w * scale / 16 = 33 * 8 / 16 = 16.5 -> nearbyint -> 16 (grid_w=16, target_w=256).
    {
        const negicc::AspectPreservedShape s = negicc::compute_aspect_preserved_shape(33, 64, 512, 16);
        assert(s.grid_w == 16 && s.grid_h == 32);
        assert(s.target_w == 256 && s.target_h == 512);

        int tw = 0, th = 0, gw = 0, gh = 0;
        compute_aspect_preserved_shape(33, 64, 512, 16, tw, th, gw, gh);
        assert(tw == s.target_w && th == s.target_h && gw == s.grid_w && gh == s.grid_h);
    }
    {
        const negicc::AspectPreservedShape s = negicc::compute_aspect_preserved_shape(2112, 4096, 512, 16);
        assert(s.grid_w == 16 && s.grid_h == 32);
        assert(s.target_w == 256 && s.target_h == 512);

        int tw = 0, th = 0, gw = 0, gh = 0;
        compute_aspect_preserved_shape(2112, 4096, 512, 16, tw, th, gw, gh);
        assert(tw == s.target_w && th == s.target_h && gw == s.grid_w && gh == s.grid_h);
    }

    // Odd half-way case (35, 64): 35 * 8 / 16 = 17.5 -> nearbyint -> 18 (even)
    {
        const negicc::AspectPreservedShape s = negicc::compute_aspect_preserved_shape(35, 64, 512, 16);
        assert(s.grid_w == 18 && s.grid_h == 32);
        assert(s.target_w == 288 && s.target_h == 512);
    }

    // Exhaustive cross-check across a grid of aspect ratios and sizes
    for (int w = 1; w <= 512; w += 3) {
        for (int h = 1; h <= 512; h += 5) {
            const negicc::AspectPreservedShape s = negicc::compute_aspect_preserved_shape(w, h, 512, 16);
            int tw = 0, th = 0, gw = 0, gh = 0;
            compute_aspect_preserved_shape(w, h, 512, 16, tw, th, gw, gh);
            assert(tw == s.target_w && th == s.target_h && gw == s.grid_w && gh == s.grid_h);
        }
    }

    bounds_and_reload();

    std::printf("dinov3_shape_test: all assertions passed.\n");
    return 0;
}
