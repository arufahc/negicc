#include "negicc.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <climits>
#include <fstream>
#include <iterator>
#include <memory>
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

namespace negicc {

struct DinoV3EngineTestAccess {
    static void install_bounded_gpu(DinoV3Engine& e, std::unique_ptr<DinoV3Runner> primary,
                                    std::unique_ptr<DinoV3AdapterRunner> adapter, bool allow_fallback,
                                    const std::string& onnx_path, const std::string& adapter_onnx_path,
                                    const void* onnx_data = nullptr, size_t onnx_size = 0,
                                    const void* adapter_data = nullptr, size_t adapter_size = 0) {
        e.reset_fallback_state();
        e.runner_ = std::move(primary);
        e.adapter_ = std::move(adapter);
        e.allow_cpu_fallback_ = allow_fallback;
        e.fallback_onnx_path_ = onnx_path;
        e.fallback_onnx_data_ = onnx_data;
        e.fallback_onnx_size_ = onnx_size;
        e.fallback_threads_ = 1;
        e.fallback_adapter_path_ = adapter_onnx_path;
        e.fallback_adapter_data_ = adapter_data;
        e.fallback_adapter_size_ = adapter_size;
        e.fallback_adapter_threads_ = 1;
    }

    static const DinoV3Runner* fallback_runner(const DinoV3Engine& e) { return e.fallback_runner_.get(); }
    static const DinoV3AdapterRunner* fallback_adapter(const DinoV3Engine& e) { return e.fallback_adapter_.get(); }
    static bool allow_fallback(const DinoV3Engine& e) { return e.allow_cpu_fallback_; }
};

}  // namespace negicc

namespace {

// Simulates the Jetson Orin Nano TensorRT backbone (min 128x128, max 512x512).
class MockTrtBackbone : public DinoV3Runner {
public:
    MockTrtBackbone(int min_side, int max_side, bool pooled_tone = true)
        : min_side_(min_side), max_side_(max_side), pooled_tone_(pooled_tone) {}
    const char* name() const override { return "gpu (TensorRT)"; }
    bool has_pool_weights() const override { return pooled_tone_; }
    bool has_tokens() const override { return true; }
    bool has_pooled() const override { return true; }
    bool has_pooled_tone() const override { return pooled_tone_; }
    const void* device_tokens() const override { return &dummy_device_tok_; }
    size_t memory_bytes() const override { return 1024; }
    bool accepts_shape(int height, int width, int /*patches*/) const override {
        return height >= min_side_ && height <= max_side_ && width >= min_side_ && width <= max_side_;
    }
    void run(const float* /*pixel_values*/, int height, int width, const float* /*pool_weights*/, int patches,
             const DinoV3RunnerOutputs& outputs) override {
        assert(accepts_shape(height, width, patches));
        ++calls;
        if (outputs.tokens) std::fill(outputs.tokens, outputs.tokens + (size_t)patches * 768, 0.25f);
        if (outputs.pooled) std::fill(outputs.pooled, outputs.pooled + 1152, 0.5f);
        if (outputs.pooled_tone) std::fill(outputs.pooled_tone, outputs.pooled_tone + 3 * 768, 0.75f);
    }
    int calls = 0;

private:
    int min_side_, max_side_;
    bool pooled_tone_ = true;
    int dummy_device_tok_ = 0;
};

// Simulates the Jetson Orin Nano TensorRT adapter (min 64 patches, max 1024 patches).
class MockTrtAdapter : public DinoV3AdapterRunner {
public:
    MockTrtAdapter(int min_patches, int max_patches) : min_patches_(min_patches), max_patches_(max_patches) {}
    bool on_device() const override { return true; }
    size_t memory_bytes() const override { return 512; }
    bool accepts_patches(int patches) const override {
        return patches >= min_patches_ && patches <= max_patches_;
    }
    void run(const float* /*tokens*/, int /*patches*/, float* /*mu*/, float* /*sigma*/) override {
        assert(false && "GPU adapter should be called via run_device");
    }
    void run_device(const void* device_tokens, int patches, float* mu, float* sigma) override {
        assert(device_tokens != nullptr && accepts_patches(patches));
        ++device_calls;
        std::fill(mu, mu + (size_t)patches * 3, 42.0f);
        std::fill(sigma, sigma + (size_t)patches * 3, 1.5f);
    }
    int device_calls = 0;

private:
    int min_patches_, max_patches_;
};

std::vector<uint8_t> make_gradient_rgb(int w, int h) {
    std::vector<uint8_t> img((size_t)w * h * 3);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t i = ((size_t)y * w + x) * 3;
            img[i + 0] = (uint8_t)((x * 255) / (w > 1 ? w - 1 : 1));
            img[i + 1] = (uint8_t)((y * 255) / (h > 1 ? h - 1 : 1));
            img[i + 2] = (uint8_t)(((x + y) * 127) / (w + h));
        }
    }
    return img;
}

// negicc #498: extreme-aspect crops (> 4.27:1, < 8 patches short side) fall outside TensorRT's 128x128 minimum
// profile. Under "auto", DinoV3Engine falls back per call to CPU ONNX Runtime while keeping TensorRT for normal
// crops; under "gpu" or without ONNX fallback files, infer() throws a clear error naming the shape.
void extreme_aspect_fallback_tests() {
    // 1. Threshold geometry from #498 (exact half-size inner-crop dimensions).
    {
        const struct { int w, h, gw, gh; } cases[] = {
            {2700, 674, 32, 8},   // 4.0:1 -> 512x128 (inside TensorRT 128..512)
            {2880, 674, 32, 7},   // 4.27:1 -> 512x112 (below TensorRT 128 min)
            {2700, 540, 32, 6},   // 5.0:1 -> 512x96
            {540, 2700, 6, 32},   // 1:5 upright -> 96x512
            {2700, 134, 32, 2},   // 20:1 -> 512x32
            {2700, 30,  32, 1},   // > 64:1 -> 512x16 (32 patches, also below adapter 64 min)
        };
        for (const auto& tc : cases) {
            const AspectPreservedShape s = compute_aspect_preserved_shape(tc.w, tc.h, 512, 16);
            assert(s.grid_w == tc.gw && s.grid_h == tc.gh);
            assert(s.target_w == tc.gw * 16 && s.target_h == tc.gh * 16);
        }
    }

    const std::string backbone_stem = kModels + "/dinov3-small/backbone";
    const std::string backbone_onnx = backbone_stem + ".onnx";
    const std::string adapter_onnx = kModels + "/dinov3-small_portra400/adapter.onnx";
    const std::vector<char> head = read_bytes(kModels + "/neutral_head/neutral_head.bin");
    assert(!head.empty());

    // Reference pure-CPU engine loaded via extensionless stem to verify stem resolution + bit-exact fallback outputs.
    DinoV3Engine cpu_ref;
    cpu_ref.load(backbone_stem, "cpu", 1);
    cpu_ref.load_adapter_file(adapter_onnx, 1);
    cpu_ref.set_neutral_head(head.data(), head.size());
    cpu_ref.set_token_spread(true);

    // 2. Per-call CPU fallback under "auto" (file-backed ONNX), interleaved with normal TensorRT calls.
    {
        auto mock_bb = std::make_unique<MockTrtBackbone>(128, 512);
        auto mock_ad = std::make_unique<MockTrtAdapter>(64, 1024);
        MockTrtBackbone* bb_ptr = mock_bb.get();
        MockTrtAdapter* ad_ptr = mock_ad.get();

        DinoV3Engine e;
        DinoV3EngineTestAccess::install_bounded_gpu(e, std::move(mock_bb), std::move(mock_ad),
                                                    /*allow_fallback=*/true, backbone_onnx, adapter_onnx);
        e.set_neutral_head(head.data(), head.size());
        e.set_token_spread(true);

        // Normal aspect (512x128, 32x8): runs on primary TensorRT runner; no CPU fallback allocated.
        const std::vector<uint8_t> img_ok = make_gradient_rgb(512, 128);
        const DinoV3InferenceResult r_ok1 = e.infer(img_ok.data(), 512, 128, 512 * 3);
        assert(bb_ptr->calls == 1 && ad_ptr->device_calls == 1);
        assert(DinoV3EngineTestAccess::fallback_runner(e) == nullptr);
        assert(DinoV3EngineTestAccess::fallback_adapter(e) == nullptr);
        assert(r_ok1.grid_w == 32 && r_ok1.grid_h == 8 && r_ok1.mu[0] == 42.0f);

        // Extreme aspect 32x7 (512x112): falls back to CPU ORT and matches pure-CPU engine bit-for-bit.
        const std::vector<uint8_t> img_32x7 = make_gradient_rgb(512, 112);
        const DinoV3InferenceResult r_fb1 = e.infer(img_32x7.data(), 512, 112, 512 * 3);
        const DinoV3InferenceResult r_ref1 = cpu_ref.infer(img_32x7.data(), 512, 112, 512 * 3);
        assert(bb_ptr->calls == 1 && ad_ptr->device_calls == 1);  // primary GPU untouched
        const DinoV3Runner* fb_r = DinoV3EngineTestAccess::fallback_runner(e);
        const DinoV3AdapterRunner* fb_a = DinoV3EngineTestAccess::fallback_adapter(e);
        assert(fb_r != nullptr && fb_a != nullptr);
        assert(r_fb1.grid_w == 32 && r_fb1.grid_h == 7 && r_fb1.num_patches == 224);
        assert(r_fb1.mu == r_ref1.mu && r_fb1.sigma == r_ref1.sigma);
        assert(r_fb1.neutral_p == r_ref1.neutral_p && r_fb1.token_sd == r_ref1.token_sd);
        assert(r_fb1.pooled == r_ref1.pooled && r_fb1.pooled_tone == r_ref1.pooled_tone);
        assert(r_fb1.tone_mass == r_ref1.tone_mass && r_fb1.features_3459 == r_ref1.features_3459);

        // Failed replacement set_adapter / load_adapter_file must NOT wipe existing primary or fallback adapter state.
        bool failed_set = false;
        try {
            e.set_adapter(nullptr, 0, "missing_engine_adapter", 1, nullptr, 0);
        } catch (const std::runtime_error&) {
            failed_set = true;
        }
        assert(failed_set);
        assert(DinoV3EngineTestAccess::fallback_adapter(e) == fb_a);

        bool failed_load_file = false;
        try {
            e.load_adapter_file(kModels + "/dinov3-small_ektar100", 1);  // no adapter.engine on disk -> throws
        } catch (const std::runtime_error&) {
            failed_load_file = true;
        }
        assert(failed_load_file);
        assert(DinoV3EngineTestAccess::fallback_adapter(e) == fb_a);

        // Extreme upright aspect 6x32 (96x512) and ultra-thin 32x1 (512x16, 32 patches < adapter min 64):
        // reuses the same lazily created CPU fallback runners even after failed adapter replacement attempts.
        const std::vector<uint8_t> img_6x32 = make_gradient_rgb(96, 512);
        const DinoV3InferenceResult r_fb2 = e.infer(img_6x32.data(), 96, 512, 96 * 3);
        const DinoV3InferenceResult r_ref2 = cpu_ref.infer(img_6x32.data(), 96, 512, 96 * 3);
        assert(DinoV3EngineTestAccess::fallback_runner(e) == fb_r);
        assert(DinoV3EngineTestAccess::fallback_adapter(e) == fb_a);
        assert(r_fb2.grid_w == 6 && r_fb2.grid_h == 32 && r_fb2.mu == r_ref2.mu && r_fb2.sigma == r_ref2.sigma);

        const std::vector<uint8_t> img_32x1 = make_gradient_rgb(512, 16);
        const DinoV3InferenceResult r_fb3 = e.infer(img_32x1.data(), 512, 16, 512 * 3);
        const DinoV3InferenceResult r_ref3 = cpu_ref.infer(img_32x1.data(), 512, 16, 512 * 3);
        assert(r_fb3.grid_w == 32 && r_fb3.grid_h == 1 && r_fb3.num_patches == 32);
        assert(r_fb3.mu == r_ref3.mu && r_fb3.sigma == r_ref3.sigma);

        // Next normal-aspect call routes right back to primary TensorRT runner.
        const DinoV3InferenceResult r_ok2 = e.infer(img_ok.data(), 512, 128, 512 * 3);
        assert(bb_ptr->calls == 2 && ad_ptr->device_calls == 2);
        assert(r_ok2.mu[0] == 42.0f);

        // Reloading clears fallback state cleanly.
        e.load(backbone_onnx, "cpu", 1);
        assert(DinoV3EngineTestAccess::fallback_runner(e) == nullptr);
        assert(DinoV3EngineTestAccess::fallback_adapter(e) == nullptr);
        assert(!DinoV3EngineTestAccess::allow_fallback(e));
    }

    // 3. Memory-backed fallback (simulating load_memory + set_adapter) and adapter-only patch rejection.
    {
        const std::vector<char> bb_bytes = read_bytes(backbone_onnx);
        const std::vector<char> ad_bytes = read_bytes(adapter_onnx);
        assert(!bb_bytes.empty() && !ad_bytes.empty());

        // Backbone accepts 512x16, but adapter rejects 32 patches (< 64) -> still routes to CPU fallback!
        auto mock_bb = std::make_unique<MockTrtBackbone>(16, 512);
        auto mock_ad = std::make_unique<MockTrtAdapter>(64, 1024);
        MockTrtBackbone* bb_ptr = mock_bb.get();
        MockTrtAdapter* ad_ptr = mock_ad.get();

        DinoV3Engine e;
        DinoV3EngineTestAccess::install_bounded_gpu(e, std::move(mock_bb), std::move(mock_ad),
                                                    /*allow_fallback=*/true, "", "",
                                                    bb_bytes.data(), bb_bytes.size(),
                                                    ad_bytes.data(), ad_bytes.size());
        const std::vector<uint8_t> img_32x1 = make_gradient_rgb(512, 16);
        const DinoV3InferenceResult r_fb = e.infer(img_32x1.data(), 512, 16, 512 * 3);
        assert(bb_ptr->calls == 0 && ad_ptr->device_calls == 0);
        assert(r_fb.grid_w == 32 && r_fb.grid_h == 1 && r_fb.mu.size() == 32 * 3);
        for (float v : r_fb.mu) assert(std::isfinite(v));
    }

    // 4. Explicit "gpu" mode (allow_fallback = false), missing-ONNX "auto" mode, and mismatched fallback outputs
    //    throw clear, actionable errors.
    {
        const std::vector<uint8_t> img_32x7 = make_gradient_rgb(512, 112);

        DinoV3Engine gpu_only;
        auto mock_bb = std::make_unique<MockTrtBackbone>(128, 512);
        MockTrtBackbone* bb_ptr = mock_bb.get();
        DinoV3EngineTestAccess::install_bounded_gpu(gpu_only, std::move(mock_bb),
                                                    std::make_unique<MockTrtAdapter>(64, 1024),
                                                    /*allow_fallback=*/false, backbone_onnx, adapter_onnx);
        bool caught_gpu = false;
        try {
            (void)gpu_only.infer(img_32x7.data(), 512, 112, 512 * 3);
        } catch (const std::runtime_error& ex) {
            const std::string msg = ex.what();
            caught_gpu = msg.find("512x112") != std::string::npos &&
                         msg.find("32x7 patches") != std::string::npos &&
                         msg.find("--dino_backend auto") != std::string::npos;
        }
        assert(caught_gpu && bb_ptr->calls == 0);

        DinoV3Engine no_onnx;
        DinoV3EngineTestAccess::install_bounded_gpu(no_onnx, std::make_unique<MockTrtBackbone>(128, 512),
                                                    std::make_unique<MockTrtAdapter>(64, 1024),
                                                    /*allow_fallback=*/true, "", "");
        bool caught_no_onnx = false;
        try {
            (void)no_onnx.infer(img_32x7.data(), 512, 112, 512 * 3);
        } catch (const std::runtime_error& ex) {
            const std::string msg = ex.what();
            caught_no_onnx = msg.find("512x112") != std::string::npos &&
                             msg.find("no CPU ONNX model") != std::string::npos;
        }
        assert(caught_no_onnx);

        DinoV3Engine mismatched_outputs;
        DinoV3EngineTestAccess::install_bounded_gpu(mismatched_outputs,
                                                    std::make_unique<MockTrtBackbone>(128, 512, /*pooled_tone=*/false),
                                                    std::make_unique<MockTrtAdapter>(64, 1024),
                                                    /*allow_fallback=*/true, backbone_onnx, adapter_onnx);
        bool caught_mismatch = false;
        try {
            (void)mismatched_outputs.infer(img_32x7.data(), 512, 112, 512 * 3);
        } catch (const std::runtime_error& ex) {
            caught_mismatch = std::string(ex.what()).find("outputs do not match") != std::string::npos;
        }
        assert(caught_mismatch);
    }
}

}  // namespace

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
    extreme_aspect_fallback_tests();

    std::printf("dinov3_shape_test: all assertions passed.\n");
    return 0;
}
