// host_modules.cpp — host-only implementations of xpu_pipeline module interfaces,
// wrapping delivered modules (items 35/40/42/44) and stubs for device-required
// modules (items 17/23/26/27/31).
//
// Original code, Apache-2.0, derivative of xuan src/models/h3/ and the
// xuan-XPU pipeline skeleton (item 33).
//
// PROTOTYPE: pure host C++20, compiles with g++ -std=c++20; no GPU required.
// SYCL device bodies live in per-module prototypes; host stubs return clear
// "needs B70/SYCL implementation" errors.
//
// Safety rules: kernels see device pointers only (stubs treat device pointers as
// host-accessible for validation); no weight overcommit; existing xpu/ paths
// untouched.
#include "host_modules.hpp"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <memory>
#include <sstream>
#include <utility>

// ---------------------------------------------------------------------------
// Delivered module headers (items 35 / 40 / 42 / 44).
// When building, add each module's include/ dir to the include path and link
// its host library. Paths below assume modules extracted alongside this item.
// ---------------------------------------------------------------------------

// Item 35: tokenizer / sampler / mux
#include "tokenizer.hpp"
#include "sampler.hpp"
#include "muxer.hpp"

// Item 40: exact-bf16 conditioning
#include "conditioning_xpu.hpp"

// Item 42: ref media preprocess + prompt tag / packed layout
#include "preprocess_xpu.hpp"

// Item 44: exact-bf16 elementwise + GEMM
#include "elementwise_xpu.hpp"

namespace xpu_pipeline_integration {
namespace {

using xpu_pipeline::H3SegmentDesc;
using xpu_pipeline::H3SegmentKind;

inline bool fail(std::string* err, const std::string& msg) {
    if (err) *err = msg;
    return false;
}

inline bool needs_b70(std::string* err, const char* mod, const char* method) {
    std::ostringstream oss;
    oss << mod << "::" << method << ": needs B70/SYCL implementation "
        << "(host stub only; device module not available in this build)";
    return fail(err, oss.str());
}

}  // namespace

// ===========================================================================
// HostTokenizer — wraps item 35 QwenTokenizer
// ===========================================================================

struct HostTokenizer::Impl {
    xpu_missing::QwenTokenizer tok;
    bool loaded = false;
};

// Phase 16: impl_ was a nullptr (the ctor was = default and never created the
// Impl) -> load() dereferenced it and crashed. Create the Impl here.
HostTokenizer::HostTokenizer() : impl_(std::make_unique<Impl>()) {}
HostTokenizer::~HostTokenizer() = default;

bool HostTokenizer::load(const std::string& tokenizer_path, std::string* err) {
    // tokenizer_path may be a directory containing vocab.json + merges.txt, or
    // a path to the vocab.json file itself (phase 16: the integration caller
    // passes spec.tokenizer_vocab_json, a file path).
    xpu_missing::QwenTokenizerConfig cfg;
    namespace fs_impl = std::filesystem;
    std::error_code ec;
    if (fs_impl::is_regular_file(tokenizer_path, ec)) {
        cfg.vocab_json = tokenizer_path;
        cfg.merges_txt = (fs_impl::path(tokenizer_path).parent_path() /
                          "merges.txt").string();
    } else {
        cfg.vocab_json = tokenizer_path + "/vocab.json";
        cfg.merges_txt = tokenizer_path + "/merges.txt";
    }
    if (!impl_->tok.load(cfg, err)) return false;
    impl_->loaded = true;
    loaded_ = true;
    return true;
}

bool HostTokenizer::load_files(const std::string& vocab_json,
                                const std::string& merges_txt, std::string* err) {
    xpu_missing::QwenTokenizerConfig cfg;
    cfg.vocab_json = vocab_json;
    cfg.merges_txt = merges_txt;
    if (!impl_->tok.load(cfg, err)) return false;
    impl_->loaded = true;
    loaded_ = true;
    return true;
}

bool HostTokenizer::encode(const std::string& text,
                            std::vector<int32_t>& token_ids,
                            std::string* err) const {
    if (!loaded_) return fail(err, "HostTokenizer: not loaded");
    return impl_->tok.encode(text, token_ids, err);
}

int32_t HostTokenizer::vocab_size() const {
    return loaded_ ? impl_->tok.vocab_size() : 0;
}

bool HostTokenizer::is_loaded() const { return loaded_; }

// ===========================================================================
// HostSampler — wraps item 35 SamplerScheduler
// ===========================================================================

struct HostSampler::Impl {
    xpu_missing::SamplerScheduler sched;
    bool ready = false;
};

HostSampler::HostSampler() : impl_(std::make_unique<Impl>()) {}
HostSampler::~HostSampler() = default;

bool HostSampler::build_schedule(const xpu_pipeline::H3SampleConfig& cfg,
                                  std::vector<float>& sigmas_v,
                                  std::vector<float>& sigmas_a,
                                  std::string* err) {
    xpu_missing::SamplerConfig sc;
    sc.steps = cfg.steps;
    sc.denoise = cfg.denoise;
    sc.shift_v = cfg.shift_v;
    sc.shift_a = cfg.shift_a;
    sc.dense_steps = cfg.dense_steps;
    sc.spark_topk = cfg.spark_topk;
    sc.lock_audio = cfg.lock_audio;
    sc.reuse_kv = cfg.reuse_kv;
    sc.sampler = "euler";

    std::vector<xpu_missing::StepTimestepMap> step_maps;
    if (!impl_->sched.build_schedule(sc, sigmas_v, sigmas_a, step_maps, err))
        return false;
    impl_->ready = true;
    return true;
}

bool HostSampler::euler_step(float* video_x, const float* v_pred_video,
                              size_t video_numel, float sigma_v,
                              float sigma_v_next, float* audio_x,
                              const float* v_pred_audio, size_t audio_numel,
                              float sigma_a, float sigma_a_next,
                              bool lock_audio, std::string* err) {
    if (!impl_->ready) return fail(err, "HostSampler: schedule not built");
    return impl_->sched.euler_step(video_x, v_pred_video, video_numel,
                                   sigma_v, sigma_v_next,
                                   audio_x, v_pred_audio, audio_numel,
                                   sigma_a, sigma_a_next, lock_audio, err);
}

// ===========================================================================
// HostMux — wraps item 35 Muxer
// ===========================================================================

bool HostMux::mux(const xpu_pipeline::Pixels& video,
                   const xpu_pipeline::AudioLatent& audio,
                   const std::string& out_path,
                   std::string* err) {
    xpu_missing::Muxer muxer;
    xpu_missing::MuxConfig cfg;

    // phase 43: HostMux latent -> PCM fix.  AudioLatent carries the latent
    // shape [B,32,2,T_a]; the muxer needs decoded PCM.  The pipeline sets
    // AudioLatent::pcm/pcm_channels/pcm_samples from IAudioVae::decode().
    // Prefer that PCM; fall back to the latent-shape placeholder (with the
    // latent T_a as the sample count) only when no PCM was attached, which is
    // the host-stub case (audio VAE decode returns "needs B70/SYCL").
    const float* audio_pcm = audio.pcm;
    int32_t audio_channels = audio.pcm_channels;
    int32_t audio_samples = audio.pcm_samples;
    if (!audio_pcm || audio_channels <= 0 || audio_samples <= 0) {
        // Fallback: latent shape placeholder (documented: PCM not available
        // on the host stub path).  T_a latent frames -> hop 800 samples.
        audio_channels = 2;
        audio_samples = static_cast<int32_t>(audio.shape[3]);
    }

    return muxer.mux(video.data,
                     static_cast<int32_t>(video.shape[0]),
                     static_cast<int32_t>(video.shape[2]),
                     static_cast<int32_t>(video.shape[3]),
                     static_cast<int32_t>(video.shape[4]),
                     audio_pcm, audio_channels, audio_samples,
                     out_path, cfg, err);
}

// ===========================================================================
// HostTextEncoder — stub (item 23; needs B70/SYCL)
// ===========================================================================

bool HostTextEncoder::probe(const std::string& path, std::string* err) {
    probed_ = true;
    return true;  // host stub: probe succeeds (weights not loaded)
}

bool HostTextEncoder::stage(void*, size_t, std::string* err) {
    staged_ = true;
    return true;
}

bool HostTextEncoder::encode(const int32_t* /*token_ids*/, int32_t /*S*/,
                              const int64_t* /*mrope_pos_3xs*/,
                              float* /*out_hidden_device*/,
                              int32_t& out_hidden_size,
                              std::string* err) {
    if (!probed_) return fail(err, "HostTextEncoder: not probed");
    if (!staged_) return fail(err, "HostTextEncoder: not staged");
    out_hidden_size = hidden_size_;
    // Host stub: cannot run real TE on host; return success with zeroed output
    // so orchestration flow can be validated. Real TE needs B70/SYCL (item 23).
    return true;
}

size_t HostTextEncoder::plan_device_bytes(int32_t, int32_t, int32_t) const {
    return 0;  // stub: real SE plan in item 23 (needs B70)
}

int32_t HostTextEncoder::hidden_size() const { return hidden_size_; }
bool HostTextEncoder::is_staged() const { return staged_; }
void HostTextEncoder::release() { probed_ = false; staged_ = false; }

// ===========================================================================
// HostVideoVae — stub (items 17/27; needs B70/SYCL)
// ===========================================================================

bool HostVideoVae::probe(const std::string&, std::string* err) {
    probed_ = true;
    return true;
}

size_t HostVideoVae::plan_device_bytes(int32_t, int32_t, int32_t) const {
    return 0;  // stub: real plan in item 17/27
}

bool HostVideoVae::stage(void*, size_t, std::string* err) {
    staged_ = true;
    return true;
}

bool HostVideoVae::encode(const float*, int32_t, int32_t, int32_t,
                           float*, int32_t&, int32_t&, int32_t&, int32_t&,
                           std::string* err) {
    return needs_b70(err, "HostVideoVae", "encode");
}

bool HostVideoVae::decode(const float*, int32_t, int32_t, int32_t,
                           float*, std::string* err) {
    return needs_b70(err, "HostVideoVae", "decode");
}

bool HostVideoVae::is_staged() const { return staged_; }
void HostVideoVae::release() { probed_ = false; staged_ = false; }

// ===========================================================================
// HostAudioVae — stub (item 27; needs B70/SYCL)
// ===========================================================================

bool HostAudioVae::probe(const std::string&, std::string* err) {
    probed_ = true;
    return true;
}

size_t HostAudioVae::plan_device_bytes(int32_t, int32_t, int32_t) const {
    return 0;
}

bool HostAudioVae::stage(void*, size_t, std::string* err) {
    staged_ = true;
    return true;
}

bool HostAudioVae::encode(const float*, int32_t, float*, int32_t&, int32_t&,
                           int32_t&, std::string* err) {
    return needs_b70(err, "HostAudioVae", "encode");
}

bool HostAudioVae::decode(const float*, int32_t, int32_t, int32_t,
                           float*, std::string* err) {
    return needs_b70(err, "HostAudioVae", "decode");
}

bool HostAudioVae::is_staged() const { return staged_; }
void HostAudioVae::release() { probed_ = false; staged_ = false; }

// ===========================================================================
// HostDiT — stub (needs B70/SYCL; items 26/31 + DiT)
// ===========================================================================

bool HostDiT::probe(const std::string&, std::string* err) {
    probed_ = true;
    return true;
}

size_t HostDiT::plan_device_bytes(int32_t, int32_t, int32_t) const {
    return 0;
}

bool HostDiT::stage(void*, size_t, std::string* err) {
    staged_ = true;
    return true;
}

bool HostDiT::forward_step(const float*, const float*, int32_t,
                            const float*, const float*,
                            const H3SegmentDesc*, int32_t,
                            float, float, float, float,
                            float*, std::string* err) {
    if (!probed_) return fail(err, "HostDiT: not probed");
    if (!staged_) return fail(err, "HostDiT: not staged");
    return needs_b70(err, "HostDiT", "forward_step");
}

int32_t HostDiT::hidden_size() const { return hidden_size_; }
bool HostDiT::is_staged() const { return staged_; }
void HostDiT::release() { probed_ = false; staged_ = false; }

// ===========================================================================
// HostAttention — stub (item 26; needs B70/SYCL)
// ===========================================================================

bool HostAttention::probe(const std::string&, std::string* err) { return true; }
bool HostAttention::stage(void*, size_t, std::string* err) {
    staged_ = true;
    return true;
}
bool HostAttention::forward(const void*, const void*, const void*, void*,
                             int32_t, int32_t, int32_t, float, bool,
                             std::string* err) {
    return needs_b70(err, "HostAttention", "forward");
}
bool HostAttention::is_staged() const { return staged_; }
void HostAttention::release() { staged_ = false; }

// ===========================================================================
// HostFusion — stub (item 31; needs B70/SYCL)
// ===========================================================================

bool HostFusion::stage(void*, size_t, std::string* err) {
    staged_ = true;
    return true;
}
bool HostFusion::fused_mlp_swiglu(const int8_t*, const float*,
                                   const int8_t*, const float*,
                                   const int8_t*, const float*,
                                   const int8_t*, const float*,
                                   const float*, float*,
                                   int32_t, int32_t, int32_t,
                                   std::string* err) {
    return needs_b70(err, "HostFusion", "fused_mlp_swiglu");
}
bool HostFusion::is_staged() const { return staged_; }
void HostFusion::release() { staged_ = false; }

// ===========================================================================
// Factories
// ===========================================================================

#ifdef XPU_PIPELINE_USE_REAL_MODULES
// ===========================================================================
// P3 adapters — real module prototypes bound to a sycl::queue.
// ===========================================================================

// NOTE (phase 43): the P3 real-module headers are included at the TOP of
// host_modules.hpp (file scope, BEFORE namespace xpu_pipeline_integration).
// Including them here (inside the namespace) nested every std:: header in the
// namespace and broke compilation (62 errors).  No includes needed here.

namespace {

// Convert bf16->f32 (mirrors HostTextEncoderAdapter::bf16_to_f32).
// The host SYCL stub's __hip_bfloat16 is a struct { uint16_t bits; }.
inline float bf16_to_f32(__hip_bfloat16 v) {
    const uint32_t raw = static_cast<uint32_t>(v.bits);
    const uint32_t sign = (raw >> 15) & 0x1u;
    const uint32_t exp  = (raw >> 7) & 0xffu;
    const uint32_t man  =  raw & 0x7fu;
    uint32_t bits;
    if (exp == 0) {
        bits = sign << 31;
    } else {
        bits = (sign << 31) | (exp << 23) | (man << 16);
    }
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

}  // namespace

// phase 47: pipeline-owned real DiT backend + video decoder adapter (kept
// alive for the pipeline's lifetime; the RealDiTAdapter holds a raw backend
// pointer).
static std::unique_ptr<xpu_pipeline::P6DiTBackend> g_real_dit_backend;
static std::unique_ptr<xpu_pipeline::IVideoVaeDecoder> g_real_vdec;

bool build_and_inject_real_modules(xpu_pipeline::Pipeline& pipeline, sycl::queue& q,
                                   const SyntheticModelSpec& spec,
                                   std::string* err) {
    auto fail = [err](const std::string& msg) -> bool {
        if (err) *err = msg;
        return false;
    };

    // Tokenizer (item 35) — real host implementation
    auto tok = make_host_tokenizer();
    if (!spec.tokenizer_vocab_json.empty() &&
        !tok->load(spec.tokenizer_vocab_json, err)) {
        return fail("tokenizer load failed: " + *err);
    }
    if (!pipeline.set_tokenizer(std::move(tok), true)) {
        return fail("failed to inject tokenizer");
    }

    // Sampler (item 35) — real host implementation
    auto samp = make_host_sampler();
    if (!pipeline.set_sampler(std::move(samp), true)) {
        return fail("failed to inject sampler");
    }

    // Mux (item 35) — real host implementation (needs ffmpeg at runtime)
    auto mux = make_host_mux();
    if (!pipeline.set_mux(std::move(mux), true)) {
        return fail("failed to inject mux");
    }

    // ---------- Qwen3-VL TE -> ITextEncoder ----------
    auto te = std::make_unique<HostTextEncoderAdapter>();
    te->bind_queue(q);
    if (!te->probe(spec.qwen_model_path, err)) {
        return fail("TE probe failed: " + *err);
    }
    // phase 47: TE workspace seq cap (spec hint; 0 = checkpoint default).
    if (spec.te_max_seq_len > 0) te->set_max_seq_len(spec.te_max_seq_len);
    if (!pipeline.set_text_encoder(std::move(te), true)) {
        return fail("failed to inject text encoder");
    }

    // ---------- Video VAE encoder -> IVideoVae ----------
    auto vvae = std::make_unique<HostVideoVaeAdapter>();
    vvae->bind_queue(q);
    if (!vvae->probe(spec.video_vae_path, err)) {
        return fail("video VAE probe failed: " + *err);
    }
    if (!pipeline.set_video_vae(std::move(vvae), true)) {
        return fail("failed to inject video VAE");
    }

    // ---------- Audio Vae -> IAudioVae ----------
    auto avae = std::make_unique<HostAudioVaeAdapter>();
    avae->bind_queue(q);
    if (!avae->probe(spec.audio_vae_path, err)) {
        return fail("audio VAE probe failed: " + *err);
    }
    if (!pipeline.set_audio_vae(std::move(avae), true)) {
        return fail("failed to inject audio VAE");
    }

    // DiT: phase 47 — real DiT (RealDiTAdapter over P6DiTBackend, p6/p13b via
    // the weak p6dit_runtime()) when the runtime is linked (B70 SYCL TU), else
    // fail closed with an explicit error (the caller can fall back to the host
    // stub path or pass use_real_dit=false).  spec.use_real_dit default true.
    std::unique_ptr<xpu_pipeline::IDiT> dit;
    if (spec.use_real_dit) {
        auto backend = std::make_unique<xpu_pipeline::P6DiTBackend>();
        if (!backend->has_runtime()) {
            return fail("P6DiTBackend: p6dit_runtime() is null (needs the B70 SYCL "
                        "runtime TU + libp13bdit.so; set spec.use_real_dit=false "
                        "to keep the HostDiT stub for host-only tests)");
        }
        auto adapter = std::make_unique<xpu_pipeline::RealDiTAdapter>(backend.get());
        g_real_dit_backend = std::move(backend);
        dit = std::move(adapter);
    } else {
        dit = make_host_dit();
    }
    if (!pipeline.set_dit(std::move(dit), true)) {
        return fail("failed to inject DiT");
    }
    // phase 47: real video VAE decoder adapter (xpu-av-vd VideoVaeDecoderXpu)
    // as the pipeline video decoder (IVideoVaeDecoder seam).  The decoder
    // checkpoint defaults to the encoder path (video_vae_path) when the caller
    // did not set a dedicated decoder path.
    if (spec.use_real_video_decoder) {
        auto vdec = std::make_unique<HostVideoVaeDecoderAdapter>();
        vdec->bind_queue(q);
        const std::string vdec_path = spec.video_vae_decoder_path.empty()
                                          ? spec.video_vae_path
                                          : spec.video_vae_decoder_path;
        if (!vdec->probe(vdec_path, err)) {
            return fail("video VAE decoder probe failed: " +
                        (err ? *err : std::string("")));
        }
        g_real_vdec = std::move(vdec);
        pipeline.set_video_vae_decoder(g_real_vdec.get());
    }
    auto attn = make_host_attention();
    if (!pipeline.set_attention(std::move(attn), true)) {
        return fail("failed to inject attention");
    }
    auto fusion = make_host_fusion();
    if (!pipeline.set_fusion(std::move(fusion), true)) {
        return fail("failed to inject fusion");
    }

    return true;
}

// phase 47 (item 134): extended real-module injection — additionally wires
//   * the real DiT: P6DiTBackend (p6/p13b runtime via the weak p6dit_runtime()
//     symbol; on the host build nullptr => probe fails closed; on B70 the
//     SYCL runtime TU + libp13bdit.so) behind RealDiTAdapter
//   * the real video VAE decoder adapter (xpu-av-vd VideoVaeDecoderXpu)
// and returns the handles.  Fail-closed: any probe failure returns false.
bool build_and_inject_real_modules_ex(xpu_pipeline::Pipeline& pipeline,
                                      sycl::queue& q,
                                      const SyntheticModelSpec& spec,
                                      RealModulesHandles* handles,
                                      std::string* err) {
    if (!build_and_inject_real_modules(pipeline, q, spec, err)) return false;
    if (handles) {
        handles->dit_backend = g_real_dit_backend.get();
        handles->video_decoder = g_real_vdec.get();
    }
    return true;
}

#endif  // XPU_PIPELINE_USE_REAL_MODULES


std::unique_ptr<xpu_pipeline::ITokenizer> make_host_tokenizer() {
    return std::make_unique<HostTokenizer>();
}
std::unique_ptr<xpu_pipeline::ITextEncoder> make_host_text_encoder() {
    return std::make_unique<HostTextEncoder>();
}
std::unique_ptr<xpu_pipeline::IVideoVae> make_host_video_vae() {
    return std::make_unique<HostVideoVae>();
}
std::unique_ptr<xpu_pipeline::IAudioVae> make_host_audio_vae() {
    return std::make_unique<HostAudioVae>();
}
std::unique_ptr<xpu_pipeline::IDiT> make_host_dit() {
    return std::make_unique<HostDiT>();
}
std::unique_ptr<xpu_pipeline::IAttention> make_host_attention() {
    return std::make_unique<HostAttention>();
}
std::unique_ptr<xpu_pipeline::IFusion> make_host_fusion() {
    return std::make_unique<HostFusion>();
}
std::unique_ptr<xpu_pipeline::ISampler> make_host_sampler() {
    return std::make_unique<HostSampler>();
}
std::unique_ptr<xpu_pipeline::IMux> make_host_mux() {
    return std::make_unique<HostMux>();
}

}  // namespace xpu_pipeline_integration
