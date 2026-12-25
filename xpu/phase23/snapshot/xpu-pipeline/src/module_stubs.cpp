// module_stubs.cpp — compile-checkable stub implementations of every module
// interface in module_interfaces.hpp.
//
// All methods return "module not implemented" errors; the skeleton uses them
// to exercise the orchestration flow (configure/prepare/run/release) without a
// GPU. Replace each stub with the real per-module prototype (items 17/23/25/
// 26/27/30/31) on the B70.
//
// Original code, Apache-2.0. PROTOTYPE: compiles with any C++20 compiler; no
// GPU required. SYCL device bodies live in the per-module prototypes.
#include "module_interfaces.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace xpu_pipeline {
namespace {

inline bool not_impl(std::string* err, const char* mod) {
    if (err) *err = std::string(mod) + ": not implemented (stub)";
    return false;
}

}  // namespace

// ---------- ITokenizer ----------
class TokenizerStub : public ITokenizer {
public:
    bool load(const std::string&, std::string* err) override {
        return not_impl(err, "TokenizerStub::load");
    }
    bool encode(const std::string&, std::vector<int32_t>&,
                std::string* err) const override {
        return not_impl(err, "TokenizerStub::encode");
    }
    int32_t vocab_size() const override { return 0; }
    bool is_loaded() const override { return false; }
};

// ---------- ITextEncoder ----------
class TextEncoderStub : public ITextEncoder {
public:
    bool probe(const std::string&, std::string* err) override {
        return not_impl(err, "TextEncoderStub::probe");
    }
    size_t plan_device_bytes(int32_t, int32_t, int32_t) const override {
        return 0;
    }
    bool stage(void*, size_t, std::string* err) override {
        return not_impl(err, "TextEncoderStub::stage");
    }
    bool encode(const int32_t*, int32_t, const int64_t*, float*,
                int32_t&, std::string* err) override {
        return not_impl(err, "TextEncoderStub::encode");
    }
    int32_t hidden_size() const override { return 0; }
    bool is_staged() const override { return false; }
    void release() override {}
};

// ---------- IVideoVae ----------
class VideoVaeStub : public IVideoVae {
public:
    bool probe(const std::string&, std::string* err) override {
        return not_impl(err, "VideoVaeStub::probe");
    }
    size_t plan_device_bytes(int32_t, int32_t, int32_t) const override {
        return 0;
    }
    bool stage(void*, size_t, std::string* err) override {
        return not_impl(err, "VideoVaeStub::stage");
    }
    bool encode(const float*, int32_t, int32_t, int32_t,
                float*, int32_t&, int32_t&, int32_t&, int32_t&,
                std::string* err) override {
        return not_impl(err, "VideoVaeStub::encode");
    }
    bool decode(const float*, int32_t, int32_t, int32_t,
                float*, std::string* err) override {
        return not_impl(err, "VideoVaeStub::decode");
    }
    bool is_staged() const override { return false; }
    void release() override {}
};

// ---------- IAudioVae ----------
class AudioVaeStub : public IAudioVae {
public:
    bool probe(const std::string&, std::string* err) override {
        return not_impl(err, "AudioVaeStub::probe");
    }
    size_t plan_device_bytes(int32_t, int32_t, int32_t) const override {
        return 0;
    }
    bool stage(void*, size_t, std::string* err) override {
        return not_impl(err, "AudioVaeStub::stage");
    }
    bool encode(const float*, int32_t, float*, int32_t&, int32_t&,
                int32_t&, std::string* err) override {
        return not_impl(err, "AudioVaeStub::encode");
    }
    bool decode(const float*, int32_t, int32_t, int32_t,
                float*, std::string* err) override {
        return not_impl(err, "AudioVaeStub::decode");
    }
    bool is_staged() const override { return false; }
    void release() override {}
};

// ---------- IDiT ----------
class DiTStub : public IDiT {
public:
    bool probe(const std::string&, std::string* err) override {
        return not_impl(err, "DiTStub::probe");
    }
    size_t plan_device_bytes(int32_t, int32_t, int32_t) const override {
        return 0;
    }
    bool stage(void*, size_t, std::string* err) override {
        return not_impl(err, "DiTStub::stage");
    }
    bool forward_step(const float*, const float*, int32_t,
                      const float*, const float*,
                      const H3SegmentDesc*, int32_t,
                      float, float, float, float,
                      float*, std::string* err) override {
        return not_impl(err, "DiTStub::forward_step");
    }
    int32_t hidden_size() const override { return 0; }
    bool is_staged() const override { return false; }
    void release() override {}
};

// ---------- IAttention ----------
class AttentionStub : public IAttention {
public:
    bool probe(const std::string&, std::string* err) override {
        return not_impl(err, "AttentionStub::probe");
    }
    bool stage(void*, size_t, std::string* err) override {
        return not_impl(err, "AttentionStub::stage");
    }
    bool forward(const void*, const void*, const void*, void*,
                 int32_t, int32_t, int32_t, float, bool,
                 std::string* err) override {
        return not_impl(err, "AttentionStub::forward");
    }
    bool is_staged() const override { return false; }
    void release() override {}
};

// ---------- IFusion ----------
class FusionStub : public IFusion {
public:
    bool stage(void*, size_t, std::string* err) override {
        return not_impl(err, "FusionStub::stage");
    }
    bool fused_mlp_swiglu(const int8_t*, const float*,
                          const int8_t*, const float*,
                          const int8_t*, const float*,
                          const int8_t*, const float*,
                          const float*, float*,
                          int32_t, int32_t, int32_t,
                          std::string* err) override {
        return not_impl(err, "FusionStub::fused_mlp_swiglu");
    }
    bool is_staged() const override { return false; }
    void release() override {}
};

// ---------- ISampler ----------
class SamplerStub : public ISampler {
public:
    bool build_schedule(const H3SampleConfig&, std::vector<float>&,
                        std::vector<float>&, std::string* err) override {
        return not_impl(err, "SamplerStub::build_schedule");
    }
    bool euler_step(float*, const float*, size_t, float, float,
                    float*, const float*, size_t, float, float, bool,
                    std::string* err) override {
        return not_impl(err, "SamplerStub::euler_step");
    }
};

// ---------- IMux ----------
class MuxStub : public IMux {
public:
    bool mux(const Pixels&, const AudioLatent&, const std::string&,
             std::string* err) override {
        return not_impl(err, "MuxStub::mux");
    }
};

// ---------------------------------------------------------------------------
// Factory: return stubs so the pipeline skeleton links and runs the flow
// without real device modules. Replace with real prototypes on B70.
// ---------------------------------------------------------------------------
std::unique_ptr<ITokenizer> make_tokenizer_stub() {
    return std::make_unique<TokenizerStub>();
}
std::unique_ptr<ITextEncoder> make_text_encoder_stub() {
    return std::make_unique<TextEncoderStub>();
}
std::unique_ptr<IVideoVae> make_video_vae_stub() {
    return std::make_unique<VideoVaeStub>();
}
std::unique_ptr<IAudioVae> make_audio_vae_stub() {
    return std::make_unique<AudioVaeStub>();
}
std::unique_ptr<IDiT> make_dit_stub() {
    return std::make_unique<DiTStub>();
}
std::unique_ptr<IAttention> make_attention_stub() {
    return std::make_unique<AttentionStub>();
}
std::unique_ptr<IFusion> make_fusion_stub() {
    return std::make_unique<FusionStub>();
}
std::unique_ptr<ISampler> make_sampler_stub() {
    return std::make_unique<SamplerStub>();
}
std::unique_ptr<IMux> make_mux_stub() {
    return std::make_unique<MuxStub>();
}

}  // namespace xpu_pipeline
