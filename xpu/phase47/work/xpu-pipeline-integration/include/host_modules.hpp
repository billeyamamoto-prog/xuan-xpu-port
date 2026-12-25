// host_modules.hpp — host-only implementations of xpu_pipeline module interfaces,
// wrapping delivered modules (items 35/40/42/44) and providing stubs for
// device-required modules (items 17/23/26/27/31).
//
// All classes implement the abstract interfaces in xpu-pipeline/include/
// module_interfaces.hpp. Host stubs treat device pointers as host-accessible
// for validation and return "needs B70/SYCL implementation" errors where a
// real SYCL kernel is required.
//
// Original code, Apache-2.0, derivative of xuan src/models/h3/ and the
// xuan-XPU pipeline skeleton (item 33).
//
// PROTOTYPE: pure host C++20, compiles with g++ -std=c++20; no GPU required.
// The P3 adapters (guarded by XPU_PIPELINE_USE_REAL_MODULES) wrap real module
// prototypes and bind a sycl::queue via bind_queue(); device calls need B70/SYCL.
//
// Safety rules: kernels see device pointers only; weights copied once via
// pinned staging; single kernel <= 98,304 work-items; no weight overcommit;
// existing xpu/ paths untouched.
#pragma once

#include "module_interfaces.hpp"
#include "stage_plan_manager.hpp"     // phase 47: IVideoVaeDecoder seam
#include "dit_adapter.hpp"            // phase 47: RealDiTAdapter + P6DiTBackend
#include "pipeline_integration.hpp"   // SyntheticModelSpec (P3 injection spec)

#include <cstdint>
#include <cstddef>
#include <cstring>
#include <string>
#include <vector>
#include <memory>

// ---------------------------------------------------------------------------
// P3 real-module headers (XPU_PIPELINE_USE_REAL_MODULES).
// These includes MUST be at file scope (before namespace xpu_pipeline_integration
// opens): including <sycl/sycl.hpp> / module headers inside the namespace would
// nest every std:: header in the namespace and break compilation. They resolve
// to the shared host SYCL stub (xpu-superbuild/common/sycl/sycl.hpp + sycl_compat.hpp)
// when common/ is on the include path (the superbuild puts it first).
// ---------------------------------------------------------------------------
#ifdef XPU_PIPELINE_USE_REAL_MODULES
#include "sycl_compat.hpp"
#include "vmm_staging_allocator.hpp"

// Real module headers (delivered standalone tarballs, sibling directories).
#include "qwen3vl_encoder_xpu.hpp"   // item 23: xpu_qwen3vl::Qwen3VLEncoderXpu
#include "video_vae_encode_xpu.hpp"  // item 17: xpu_vae::VideoVaeEncoderXpu
#include "xpu_av_vd_xpu.hpp"         // item 27: xpu_av_vd::AudioVaeXpu
#endif  // XPU_PIPELINE_USE_REAL_MODULES

namespace xpu_pipeline_integration {

// ---------------------------------------------------------------------------
// HostTokenizer — wraps item 35 xpu_missing::QwenTokenizer (public Qwen BPE).
// ---------------------------------------------------------------------------

class HostTokenizer : public xpu_pipeline::ITokenizer {
public:
    HostTokenizer();
    ~HostTokenizer();
    HostTokenizer(const HostTokenizer&) = delete;
    HostTokenizer& operator=(const HostTokenizer&) = delete;

    bool load(const std::string& tokenizer_path, std::string* err) override;
    // Load from explicit vocab.json + merges.txt file paths.
    bool load_files(const std::string& vocab_json, const std::string& merges_txt,
                    std::string* err = nullptr);
    bool encode(const std::string& text,
                std::vector<int32_t>& token_ids,
                std::string* err) const override;
    int32_t vocab_size() const override;
    bool is_loaded() const override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    bool loaded_ = false;
};

// ---------------------------------------------------------------------------
// HostSampler — wraps item 35 xpu_missing::SamplerScheduler (Euler dual-clock).
// ---------------------------------------------------------------------------

class HostSampler : public xpu_pipeline::ISampler {
public:
    HostSampler();
    ~HostSampler();
    HostSampler(const HostSampler&) = delete;
    HostSampler& operator=(const HostSampler&) = delete;

    bool build_schedule(const xpu_pipeline::H3SampleConfig& cfg,
                        std::vector<float>& sigmas_v,
                        std::vector<float>& sigmas_a,
                        std::string* err) override;
    bool euler_step(float* video_x, const float* v_pred_video, size_t video_numel,
                    float sigma_v, float sigma_v_next,
                    float* audio_x, const float* v_pred_audio, size_t audio_numel,
                    float sigma_a, float sigma_a_next,
                    bool lock_audio, std::string* err) override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// ---------------------------------------------------------------------------
// HostMux — wraps item 35 xpu_missing::Muxer (ffmpeg subprocess).
// ---------------------------------------------------------------------------

class HostMux : public xpu_pipeline::IMux {
public:
    HostMux() = default;
    ~HostMux() = default;
    HostMux(const HostMux&) = delete;
    HostMux& operator=(const HostMux&) = delete;

    bool mux(const xpu_pipeline::Pixels& video,
             const xpu_pipeline::AudioLatent& audio,
             const std::string& out_path,
             std::string* err) override;
};

// ---------------------------------------------------------------------------
// HostTextEncoder — stub wrapping item 23 ITextEncoder (needs B70/SYCL).
// ---------------------------------------------------------------------------

class HostTextEncoder : public xpu_pipeline::ITextEncoder {
public:
    HostTextEncoder() = default;
    ~HostTextEncoder() = default;
    HostTextEncoder(const HostTextEncoder&) = delete;
    HostTextEncoder& operator=(const HostTextEncoder&) = delete;

    bool probe(const std::string& safetensors_path, std::string* err) override;
    size_t plan_device_bytes(int32_t max_seq_len, int32_t max_tile_h,
                             int32_t max_tile_w) const override;
    bool stage(void* device_buffer, size_t device_bytes, std::string* err) override;
    bool encode(const int32_t* token_ids, int32_t S,
                const int64_t* mrope_pos_3xs,
                float* out_hidden_device, int32_t& out_hidden_size,
                std::string* err) override;
    int32_t hidden_size() const override;
    bool is_staged() const override;
    void release() override;

private:
    bool probed_ = false, staged_ = false;
    int32_t hidden_size_ = 5376;
};

// ---------------------------------------------------------------------------
// HostVideoVae — stub wrapping items 17/27 IVideoVae (needs B70/SYCL).
// ---------------------------------------------------------------------------

class HostVideoVae : public xpu_pipeline::IVideoVae {
public:
    HostVideoVae() = default;
    ~HostVideoVae() = default;
    HostVideoVae(const HostVideoVae&) = delete;
    HostVideoVae& operator=(const HostVideoVae&) = delete;

    bool probe(const std::string& safetensors_path, std::string* err) override;
    size_t plan_device_bytes(int32_t max_seq_len,
                             int32_t max_tile_h,
                             int32_t max_tile_w) const override;
    bool stage(void* device_buffer, size_t device_bytes, std::string* err) override;
    bool encode(const float* rgb_ncthw, int32_t num_frames,
                int32_t height, int32_t width,
                float* out_latent_device, int32_t& out_c,
                int32_t& out_t, int32_t& out_h, int32_t& out_w,
                std::string* err) override;
    bool decode(const float* latent_ncthw, int32_t num_frames,
                int32_t latent_h, int32_t latent_w,
                float* out_rgb_device, std::string* err) override;
    bool is_staged() const override;
    void release() override;

private:
    bool probed_ = false, staged_ = false;
};

// ---------------------------------------------------------------------------
// HostAudioVae — stub wrapping item 27 IAudioVae (needs B70/SYCL).
// ---------------------------------------------------------------------------

class HostAudioVae : public xpu_pipeline::IAudioVae {
public:
    HostAudioVae() = default;
    ~HostAudioVae() = default;
    HostAudioVae(const HostAudioVae&) = delete;
    HostAudioVae& operator=(const HostAudioVae&) = delete;

    bool probe(const std::string& safetensors_path, std::string* err) override;
    size_t plan_device_bytes(int32_t batch, int32_t stereo_ch,
                             int32_t latent_frames) const override;
    bool stage(void* device_buffer, size_t device_bytes, std::string* err) override;
    bool encode(const float* pcm, int32_t num_samples,
                float* out_latent_device, int32_t& out_c,
                int32_t& out_stereo, int32_t& out_t,
                std::string* err) override;
    bool decode(const float* latent_device, int32_t batch,
                int32_t stereo_ch, int32_t latent_frames,
                float* out_pcm_device, std::string* err) override;
    bool is_staged() const override;
    void release() override;

private:
    bool probed_ = false, staged_ = false;
};

// ---------------------------------------------------------------------------
// HostDiT — stub wrapping IDiT (needs B70/SYCL; items 26/31).
// ---------------------------------------------------------------------------

class HostDiT : public xpu_pipeline::IDiT {
public:
    HostDiT() = default;
    ~HostDiT() = default;
    HostDiT(const HostDiT&) = delete;
    HostDiT& operator=(const HostDiT&) = delete;

    bool probe(const std::string& safetensors_path, std::string* err) override;
    size_t plan_device_bytes(int32_t max_seq_len,
                             int32_t max_tile_h,
                             int32_t max_tile_w) const override;
    bool stage(void* device_buffer, size_t device_bytes, std::string* err) override;
    bool forward_step(const float* hidden_device,
                      const float* text_embed_device, int32_t text_len,
                      const float* cond_video_device,
                      const float* cond_audio_device,
                      const xpu_pipeline::H3SegmentDesc* segments,
                      int32_t n_segments,
                      float sigma_v, float sigma_a,
                      float t_v, float t_a,
                      float* out_velocity_device,
                      std::string* err) override;
    int32_t hidden_size() const override;
    bool is_staged() const override;
    void release() override;

private:
    bool probed_ = false, staged_ = false;
    int32_t hidden_size_ = 5376;
};

// ---------------------------------------------------------------------------
// HostAttention — stub wrapping item 26 IAttention (needs B70/SYCL).
// ---------------------------------------------------------------------------

class HostAttention : public xpu_pipeline::IAttention {
public:
    HostAttention() = default;
    ~HostAttention() = default;
    HostAttention(const HostAttention&) = delete;
    HostAttention& operator=(const HostAttention&) = delete;

    bool probe(const std::string& /*config*/, std::string* err) override;
    bool stage(void* device_buffer, size_t device_bytes, std::string* err) override;
    bool forward(const void* q, const void* k, const void* v,
                 void* out, int32_t S, int32_t H, int32_t D,
                 float attn_scale, bool causal,
                 std::string* err) override;
    bool is_staged() const override;
    void release() override;

private:
    bool staged_ = false;
};

// ---------------------------------------------------------------------------
// HostFusion — stub wrapping item 31 IFusion (needs B70/SYCL).
// ---------------------------------------------------------------------------

class HostFusion : public xpu_pipeline::IFusion {
public:
    HostFusion() = default;
    ~HostFusion() = default;
    HostFusion(const HostFusion&) = delete;
    HostFusion& operator=(const HostFusion&) = delete;

    bool stage(void* device_buffer, size_t device_bytes, std::string* err) override;
    bool fused_mlp_swiglu(const int8_t* act_q_i8, const float* act_scale,
                          const int8_t* w_gate, const float* w_gate_scale,
                          const int8_t* w_up, const float* w_up_scale,
                          const int8_t* w_down, const float* w_down_scale,
                          const float* x_residual_f32, float* out_f32,
                          int32_t M, int32_t hidden, int32_t ffn,
                          std::string* err) override;
    bool is_staged() const override;
    void release() override;

private:
    bool staged_ = false;
};

// ---------------------------------------------------------------------------
// P3 adapters — wrap REAL module prototypes (items 17/23/27) as the abstract
// interfaces in module_interfaces.hpp, handling API signature differences and
// binding a sycl::queue via bind_queue(). Only compiled when
// XPU_PIPELINE_USE_REAL_MODULES is defined (CMake -DXPU_PIPELINE_USE_REAL_
// MODULES=ON). Device-required modules: probe/plan/device-query work on host;
// encode/decode stage() calls need B70/SYCL and are flagged accordingly.
// ---------------------------------------------------------------------------
#ifdef XPU_PIPELINE_USE_REAL_MODULES
// ---------------------------------------------------------------------------
// HostTextEncoderAdapter — wraps Qwen3VLEncoderXpu as ITextEncoder.
//   probe      -> open_and_probe  (name difference)
//   stage      -> real_.stage(q_, buf, bytes)            (adds queue&)
//   encode     -> real_.encode(...) returns EncodeResult (bf16 host vector);
//                adapter bf16->f32 converts into out_hidden_device
//                (host stub: device pointers are host-accessible)
//   plan/hidden/is_staged/release -> 1:1
// ---------------------------------------------------------------------------
class HostTextEncoderAdapter : public xpu_pipeline::ITextEncoder {
public:
    HostTextEncoderAdapter() = default;
    ~HostTextEncoderAdapter() = default;
    HostTextEncoderAdapter(const HostTextEncoderAdapter&) = delete;
    HostTextEncoderAdapter& operator=(const HostTextEncoderAdapter&) = delete;

    void bind_queue(sycl::queue& q) { q_ = &q; }

    // phase 47 (item 134): TE workspace seq-cap.  The TE module allocates its
    // activation workspace for cfg_.max_seq_len (checkpoint default 6144 ->
    // plan 27.70 GiB); a small prompt only needs a small cap.  Set BEFORE
    // stage() (the pipeline stage plan then uses plan_device_bytes(n)).
    // The hint is remembered: probe() re-opens the checkpoint
    // (open_and_probe resets cfg_ to the checkpoint default), e.g. the
    // pipeline's prepare() probes again after injection -> re-apply the cap
    // after every successful probe.
    void set_max_seq_len(int32_t n) {
        if (n > 0) { max_seq_len_hint_ = n; real_.set_max_seq_len(n); }
    }

    bool probe(const std::string& safetensors_path, std::string* err) override {
        if (!q_) return fail_nq(err, "HostTextEncoderAdapter: queue not bound");
        bool ok = real_.open_and_probe(safetensors_path, err);
        if (ok) {
            probed_ = true;
            hidden_size_ = real_.config().hidden_size;
            if (max_seq_len_hint_ > 0) real_.set_max_seq_len(max_seq_len_hint_);
        }
        return ok;
    }
    bool stage(void* device_buffer, size_t device_bytes,
               std::string* err) override {
        if (!q_) return fail_nq(err, "HostTextEncoderAdapter: queue not bound");
        if (!probed_) return fail_nq(err, "HostTextEncoderAdapter: not probed");
        bool ok = real_.stage(*q_, device_buffer, device_bytes, err);
        if (ok) staged_ = true;
        return ok;
    }
    bool encode(const int32_t* token_ids, int32_t S,
                const int64_t* mrope_pos_3xs,
                float* out_hidden_device, int32_t& out_hidden_size,
                std::string* err) override {
        if (!q_) return fail_nq(err, "HostTextEncoderAdapter: queue not bound");
        if (!staged_) return fail_nq(err, "HostTextEncoderAdapter: not staged");
        xpu_qwen3vl::EncodeResult result;
        if (!real_.encode(token_ids, S, mrope_pos_3xs, result, err)) return false;
        // Host stub: device pointers are host-accessible; bf16->f32 convert.
        const int32_t hs = hidden_size_;
        const size_t numel = static_cast<size_t>(S) * hs;
        if (result.hidden_bf16.size() < numel) {
            return fail_nq(err, "HostTextEncoderAdapter: EncodeResult too small");
        }
        for (size_t i = 0; i < numel; ++i) {
            out_hidden_device[i] = bf16_to_f32(result.hidden_bf16[i]);
        }
        out_hidden_size = hs;
        return true;
    }
    size_t plan_device_bytes(int32_t max_seq_len, int32_t /*max_tile_h*/,
                             int32_t /*max_tile_w*/) const override {
        // Real module plan: Qwen3VLEncoderXpu::plan_device_bytes(max_seq_len)
        // (weights + activations; 24.32 GiB @256, 27.70 GiB @6144 per phase 38).
        if (probed_) return real_.plan_device_bytes(max_seq_len);
        return 0;
    }
    int32_t hidden_size() const override { return hidden_size_; }
    bool is_staged() const override { return staged_; }
    void release() override { real_.release(); probed_ = false; staged_ = false; }
    int32_t plan_seq_len() const override {
        return probed_ ? real_.config().max_seq_len : 0;
    }

private:
    static float bf16_to_f32(__hip_bfloat16 v) {
        // IEEE-754 bf16: sign(1) exp(8) mantissa(7).  The host SYCL stub's
        // __hip_bfloat16 is a struct { uint16_t bits; } (common/sycl/sycl.hpp);
        // read raw bits via .bits, then widen to f32.
        const uint32_t raw = static_cast<uint32_t>(v.bits);
        const uint32_t sign = (raw >> 15) & 0x1u;
        const uint32_t exp  = (raw >> 7) & 0xffu;
        const uint32_t man  =  raw & 0x7fu;
        uint32_t bits;
        if (exp == 0) {
            bits = sign << 31;  // zero / subnormal -> 0 (host stub simplification)
        } else {
            bits = (sign << 31) | ((exp + 127 - 127) << 23) | (man << 16);
        }
        float f;
        std::memcpy(&f, &bits, sizeof(f));
        return f;
    }
    static bool fail_nq(std::string* err, const std::string& msg) {
        if (err) *err = msg;
        return false;
    }

    xpu_qwen3vl::Qwen3VLEncoderXpu real_;
    sycl::queue* q_ = nullptr;
    bool probed_ = false, staged_ = false;
    int32_t hidden_size_ = 0;
    int32_t max_seq_len_hint_ = 0;   // phase 47: re-applied after probe()
};

// ---------------------------------------------------------------------------
// HostAudioVaeAdapter — wraps AudioVaeXpu as IAudioVae.
//   probe/plan/stage/encode -> 1:1 (real stage() adds queue&, we supply it)
//   decode() -> real_.decode() needs d_workspace + workspace_bytes; the
//               adapter allocates the workspace via VmmStagingAllocator arena
//               sub-allocation (plan/allocate/release with error handling,
//               following item 60 stage_runtime's pattern) on a SEPARATE
//               device buffer so it never conflicts with real_.stage()'s own
//               weight sub-allocation.
// ---------------------------------------------------------------------------
class HostAudioVaeAdapter : public xpu_pipeline::IAudioVae {
public:
    HostAudioVaeAdapter() = default;
    ~HostAudioVaeAdapter() = default;
    HostAudioVaeAdapter(const HostAudioVaeAdapter&) = delete;
    HostAudioVaeAdapter& operator=(const HostAudioVaeAdapter&) = delete;

    void bind_queue(sycl::queue& q) { q_ = &q; }

    bool probe(const std::string& safetensors_path, std::string* err) override {
        return real_.probe(safetensors_path, err);
    }
    size_t plan_device_bytes(int32_t batch, int32_t stereo_ch,
                             int32_t latent_frames) const override {
        return real_.plan_device_bytes(batch, stereo_ch, latent_frames);
    }
    bool stage(void* device_buffer, size_t device_bytes,
               std::string* err) override {
        if (!q_) return fail_nq(err, "HostAudioVaeAdapter: queue not bound");
        return real_.stage(*q_, device_buffer, device_bytes, err);
    }
    bool encode(const float* pcm, int32_t num_samples,
                float* out_latent_device, int32_t& out_c,
                int32_t& out_stereo, int32_t& out_t,
                std::string* err) override {
        if (!q_) return fail_nq(err, "HostAudioVaeAdapter: queue not bound");
        // IAudioVae::encode takes a flat PCM [2, num_samples] (stereo, batch=1)
        // and returns the latent in the xuan layout [B, S, 32, T_lat]
        // (out_c = latent channels, out_stereo = 2, out_t = latent frames).
        // AudioVaeXpu::encode: (d_waveform, d_latents_out, batch, stereo_ch,
        //                       num_samples, d_workspace, workspace_bytes, err)
        constexpr int32_t kBatch = 1;
        constexpr int32_t kStereo = 2;
        const size_t ws_needed =
            real_.plan_encode_workspace_bytes(kBatch, kStereo, num_samples);
        if (!encode_workspace_ready_ || ws_needed > encode_workspace_bytes_) {
            if (!alloc_encode_workspace(ws_needed, err)) return false;
        }
        if (!real_.encode(pcm, out_latent_device, kBatch, kStereo, num_samples,
                          encode_workspace_, encode_workspace_bytes_, err)) {
            return false;
        }
        out_c = real_.config().latent_channels;
        out_stereo = kStereo;
        out_t = num_samples / real_.config().hop_length;
        if (out_t < 1) out_t = 1;
        return true;
    }
    bool decode(const float* latent_device, int32_t batch,
                int32_t stereo_ch, int32_t latent_frames,
                float* out_pcm_device, std::string* err) override {
        if (!q_) return fail_nq(err, "HostAudioVaeAdapter: queue not bound");
        // Ensure a decode workspace is allocated (lazy, on first decode or
        // when the actual stereo_ch/latent_frames exceed the cached size).
        // phase 47: the module's own plan_workspace_bytes() is the required
        // decode workspace (4 max-length chunks); the phase-45 estimate was a
        // heuristic (2x tensor bytes) that could be smaller than needed.
        const size_t needed = real_.plan_workspace_bytes(batch, stereo_ch,
                                                         latent_frames);
        if (!workspace_ready_ || needed > decode_workspace_bytes_) {
            if (!alloc_workspace(needed, err)) return false;
        }
        // phase 47 (item 134): layout fix.  The pipeline's audio latent is
        // [C_lat(32), stereo(2), T_a] (ComfyUI layout, the same one the DiT
        // audio tail/velocity uses: (c*2+ch)*T+t).  AudioVaeXpu::decode takes
        // the xuan layout [B, S(stereo), C_lat, T]; AudioVaeXpu::decode_comfy
        // is the adapter for the ComfyUI [B,C,S,T] layout (permutes to xuan on
        // device).  Phase 45 wired decode() -> the channel/stereo axes were
        // swapped for stereo input.  Use decode_comfy here.
        return real_.decode_comfy(latent_device, out_pcm_device, batch,
                                  stereo_ch, latent_frames, decode_workspace_,
                                  decode_workspace_bytes_, err);
    }
    bool is_staged() const override { return real_.is_staged(); }
    void release() override {
        if (decode_workspace_ && q_) sycl::free(decode_workspace_, *q_);
        decode_workspace_ = nullptr;
        decode_workspace_bytes_ = 0;
        workspace_ready_ = false;
        if (encode_workspace_ && q_) sycl::free(encode_workspace_, *q_);
        encode_workspace_ = nullptr;
        encode_workspace_bytes_ = 0;
        encode_workspace_ready_ = false;
        real_.release();
    }

private:
    // Encode workspace: a plain device buffer (no VMM arena needed; the
    // workspace is a flat scratch arena for AudioVaeXpu::encode).
    bool alloc_encode_workspace(size_t needed_bytes, std::string* err) {
        if (encode_workspace_ && q_) sycl::free(encode_workspace_, *q_);
        size_t plan_bytes = needed_bytes < 4096 ? 4096 : needed_bytes;
        plan_bytes = (plan_bytes + 255) & ~size_t(255);
        void* buf = sycl::malloc_device(plan_bytes, *q_);
        if (!buf) {
            return fail_nq(err, "HostAudioVaeAdapter: encode workspace "
                            "malloc_device failed (" +
                            std::to_string(plan_bytes) + " bytes)");
        }
        encode_workspace_ = buf;
        encode_workspace_bytes_ = plan_bytes;
        encode_workspace_ready_ = true;
        return true;
    }

    // Allocate (or re-allocate) the decode workspace on a separate device
    // buffer via VmmStagingAllocator arena sub-allocation.
    bool alloc_workspace(size_t needed_bytes, std::string* err) {
        using namespace xpu_vmm_staging;  // VmmArenaConfig, VmmStagingAllocator
        // Free previous workspace buffer if any.
        if (decode_workspace_ && q_) sycl::free(decode_workspace_, *q_);
        // Conservative plan: at least 4 MiB, rounded up to 256.
        size_t plan_bytes = needed_bytes;
        if (plan_bytes < 4ull * 1024 * 1024) plan_bytes =
            4ull * 1024 * 1024;
        plan_bytes = (plan_bytes + 255) & ~255;
        void* buf = sycl::malloc_device(plan_bytes, *q_);
        if (!buf) {
            return fail_nq(err, "HostAudioVaeAdapter: sycl::malloc_device "
                            "workspace failed (" +
                            std::to_string(plan_bytes) + " bytes)");
        }
        VmmArenaConfig vcfg;
        vcfg.alignment = 256;
        VmmStagingAllocator alloc;
        if (!alloc.init(*q_, buf, plan_bytes, plan_bytes, vcfg, err)) {
            sycl::free(buf, *q_);
            return false;
        }
        void* ws = alloc.alloc_arena(plan_bytes, 256, err);
        if (!ws) {
            alloc.release(*q_);   // phase 47: free the allocator's pinned staging
            sycl::free(buf, *q_);
            return false;
        }
        // phase 47: the VmmStagingAllocator is a transient local; release its
        // pinned staging (sycl::malloc_host) with the queue before it dies
        // (its PinnedStaging destructor used to std::free a USM host pointer).
        alloc.release(*q_);
        decode_workspace_ = ws;
        decode_workspace_bytes_ = plan_bytes;
        workspace_ready_ = true;
        // alloc goes out of scope; the workspace buffer `buf` is owned by this
        // adapter and freed in release(). The VmmStagingAllocator instance is
        // transient (used only for the sub-allocation call), matching item 60's
        // plan/allocate/release pattern.
        return true;
    }

    static bool fail_nq(std::string* err, const std::string& msg) {
        if (err) *err = msg;
        return false;
    }

    xpu_av_vd::AudioVaeXpu real_;
    sycl::queue* q_ = nullptr;
    void* decode_workspace_ = nullptr;
    size_t decode_workspace_bytes_ = 0;
    bool workspace_ready_ = false;
    void* encode_workspace_ = nullptr;
    size_t encode_workspace_bytes_ = 0;
    bool encode_workspace_ready_ = false;
};

// ---------------------------------------------------------------------------
// HostVideoVaeAdapter — wraps VideoVaeEncoderXpu as IVideoVae.
//   probe  -> real_.load      (name difference)
//   plan   -> real_.plan_memory_bytes
//   stage  -> real_.stage(q_, ComputeDType::F16) ; the real module manages
//             its own device buffer internally (no caller buffer), so the
//             caller's device_buffer/device_bytes are recorded but not
//             sub-allocated by us. Flagged as needing B70 device allocation.
//   encode -> real_.encode_video_f32(...) returns a host std::vector<float>;
//             adapter copies it to out_latent_device via a single q.memcpy
//             (single device copy, pinned-staging-equivalent).
//   decode -> encoder-only module (no decode). Marked clearly; a separate
//             VideoVaeDecoderXpu adapter is needed for video VAE decode.
// ---------------------------------------------------------------------------
class HostVideoVaeAdapter : public xpu_pipeline::IVideoVae {
public:
    HostVideoVaeAdapter() = default;
    ~HostVideoVaeAdapter() = default;
    HostVideoVaeAdapter(const HostVideoVaeAdapter&) = delete;
    HostVideoVaeAdapter& operator=(const HostVideoVaeAdapter&) = delete;

    void bind_queue(sycl::queue& q) { q_ = &q; }

    bool probe(const std::string& safetensors_path, std::string* err) override {
        return real_.load(safetensors_path, err);
    }
    size_t plan_device_bytes(int32_t max_seq_len,
                             int32_t max_tile_h,
                             int32_t max_tile_w) const override {
        return real_.plan_memory_bytes(max_seq_len, max_tile_h, max_tile_w);
    }
    bool stage(void* device_buffer, size_t device_bytes,
               std::string* err) override {
        if (!q_) return fail_nq(err, "HostVideoVaeAdapter: queue not bound");
        // Record the caller buffer for reference, but the real module manages
        // its own device buffer internally (its stage() takes queue&, not a
        // caller buffer). This is flagged as needing B70 device allocation.
        device_buffer_ = device_buffer;
        device_bytes_ = device_bytes;
        return real_.stage(*q_, xpu_vae::ComputeDType::F16, err);
    }
    bool encode(const float* rgb_ncthw, int32_t num_frames,
                int32_t height, int32_t width,
                float* out_latent_device, int32_t& out_c,
                int32_t& out_t, int32_t& out_h, int32_t& out_w,
                std::string* err) override {
        if (!q_) return fail_nq(err, "HostVideoVaeAdapter: queue not bound");
        if (!real_.is_staged()) {
            return fail_nq(err, "HostVideoVaeAdapter: not staged");
        }
        std::vector<float> host_latent;
        if (!real_.encode_video_f32(rgb_ncthw, num_frames, height, width,
                                    host_latent, out_c, out_t, out_h,
                                    out_w, err)) {
            return false;
        }
        const size_t numel = static_cast<size_t>(out_c) * out_t * out_h *
            out_w;
        if (host_latent.size() < numel) {
            return fail_nq(err, "HostVideoVaeAdapter: encoder output too small");
        }
        // Single host->device copy (pinned-staging-equivalent single device
        // copy) into the caller-provided device buffer.
        q_->memcpy(out_latent_device, host_latent.data(),
                   numel * sizeof(float));
        return true;
    }
    bool decode(const float* /*latent_ncthw*/, int32_t /*num_frames*/,
                int32_t /*latent_h*/, int32_t /*latent_w*/,
                float* /*out_rgb_device*/, std::string* err) override {
        return fail_nq(err, "HostVideoVaeAdapter::decode: encoder-only module "
                        "(no decode). Use VideoVaeDecoderXpu for video VAE "
                        "decode; still needs B70/SYCL device allocation.");
    }
    bool is_staged() const override { return real_.is_staged(); }
    void release() override { real_.release(); }

private:
    static bool fail_nq(std::string* err, const std::string& msg) {
        if (err) *err = msg;
        return false;
    }

    xpu_vae::VideoVaeEncoderXpu real_;
    sycl::queue* q_ = nullptr;
    void* device_buffer_ = nullptr;
    size_t device_bytes_ = 0;
};

// ---------------------------------------------------------------------------
// phase 47 (item 134): HostVideoVaeDecoderAdapter — wraps xpu-av-vd
// VideoVaeDecoderXpu (the REAL video VAE decoder; HostVideoVaeAdapter wraps
// xpu-video-vae-encode which is encoder-only) as the IVideoVaeDecoder seam
// (stage_plan_manager.hpp).  The decoder module manages its own internal
// device buffers (stage(q, buffer, bytes) accepts the caller stage buffer but
// the module only checks it; decode(z, rgb, t_lat, h_lat, w_lat, d_workspace,
// workspace_bytes, err) needs a separate workspace arena from
// plan_workspace_bytes(t_lat, h_lat, w_lat) — the adapter's decode() caller
// (pipeline Stage D) allocates that arena and the rgb device buffer, then
// copies the RGB to a host-visible vector).  probe() = module probe (host
// mmap, 0 GPU); plan_device_bytes() = decoder plan_device_bytes(batch=1,
// clip_latent_t, h, w) (weights + one tile decode) — used by the pipeline's
// stage plan as the video VAE decoder plan (the IVideoVae encoder plan stays
// the encoder module's plan).
// ---------------------------------------------------------------------------
class HostVideoVaeDecoderAdapter : public xpu_pipeline::IVideoVaeDecoder {
public:
    HostVideoVaeDecoderAdapter() = default;
    ~HostVideoVaeDecoderAdapter() = default;
    HostVideoVaeDecoderAdapter(const HostVideoVaeDecoderAdapter&) = delete;
    HostVideoVaeDecoderAdapter& operator=(const HostVideoVaeDecoderAdapter&) = delete;

    void bind_queue(sycl::queue& q) { q_ = &q; }

    bool probe(const std::string& safetensors_path, std::string* err) override {
        if (!q_) return fail_nq(err, "HostVideoVaeDecoderAdapter: queue not bound");
        const bool ok = real_.probe(safetensors_path, err);
        if (ok) probed_ = true;
        return ok;
    }
    // Phase 47: decoder device bytes (weights + one tile decode workspace)
    // at the configured geometry: batch=1, chunk_latent_t=clip_latent_t(),
    // tile_latent_h/w = latent_h/latent_w (full grid with spatial tiling).
    size_t plan_device_bytes(int32_t latent_t, int32_t latent_h,
                             int32_t latent_w) const override {
        if (!probed_) return 0;
        int32_t ct = real_.clip_latent_t();
        if (ct <= 0) ct = 1;
        (void)latent_t;
        return real_.plan_device_bytes(1, ct, latent_h, latent_w);
    }
    size_t plan_workspace_bytes(int32_t latent_t, int32_t latent_h,
                                int32_t latent_w) const override {
        if (!probed_) return 0;
        return real_.plan_workspace_bytes(latent_t, latent_h, latent_w);
    }
    int32_t output_frames(int32_t t_lat) const override {
        if (!probed_) return t_lat == 1 ? 1 : (t_lat > 0 ? t_lat : 0);
        return real_.decode_output_frames(t_lat);
    }
    bool stage(void* device_buffer, size_t device_bytes,
               std::string* err) override {
        if (!q_) return fail_nq(err, "HostVideoVaeDecoderAdapter: queue not bound");
        if (!probed_) return fail_nq(err, "HostVideoVaeDecoderAdapter: not probed");
        // The decoder module accepts the caller stage buffer (it records the
        // caller bytes and checks them against its weight plan; its internal
        // device buffers are its own).  stage(q, buffer, bytes).
        if (!real_.stage(*q_, device_buffer, device_bytes, err)) return false;
        staged_ = true;
        return true;
    }
    bool decode(const float* latent_ncthw, int32_t latent_t,
                int32_t latent_h, int32_t latent_w,
                void* d_workspace, size_t workspace_bytes,
                float* out_rgb_device, std::string* err) override {
        if (!q_) return fail_nq(err, "HostVideoVaeDecoderAdapter: queue not bound");
        if (!staged_) return fail_nq(err, "HostVideoVaeDecoderAdapter: not staged");
        return real_.decode(latent_ncthw, out_rgb_device, latent_t, latent_h,
                            latent_w, d_workspace, workspace_bytes, err);
    }
    bool is_staged() const override { return staged_ && real_.is_staged(); }
    void release() override {
        real_.release();
        probed_ = false;
        staged_ = false;
    }

private:
    static bool fail_nq(std::string* err, const std::string& msg) {
        if (err) *err = msg;
        return false;
    }
    xpu_av_vd::VideoVaeDecoderXpu real_;
    sycl::queue* q_ = nullptr;
    bool probed_ = false, staged_ = false;
};

#endif  // XPU_PIPELINE_USE_REAL_MODULES

// ---------------------------------------------------------------------------
// P3: build real-module adapters and inject into the pipeline (guarded).
// ---------------------------------------------------------------------------
#ifdef XPU_PIPELINE_USE_REAL_MODULES
bool build_and_inject_real_modules(xpu_pipeline::Pipeline& pipeline, sycl::queue& q,
                                   const SyntheticModelSpec& spec,
                                   std::string* err);

// phase 47 (item 134): the real-module injection also wires the real DiT
// (P6DiTBackend behind RealDiTAdapter; p6dit_runtime() is the weak SYCL TU
// symbol on B70, nullptr on the host build => the backend fails closed) and
// the real video VAE decoder adapter (xpu-av-vd VideoVaeDecoderXpu).  The
// caller keeps ownership of the P6DiTBackend / RealDiTAdapter objects via the
// pipeline (owned); the backend pointer is held by the pipeline's adapter.
// Phase 47 additions:
//   * spec.video_vae_decoder_path (defaults to spec.video_vae_path when empty)
//   * spec.use_real_dit (default true): inject RealDiTAdapter(&P6DiTBackend)
//   * spec.use_real_video_decoder (default true): inject HostVideoVaeDecoderAdapter
//     and call pipeline.set_video_vae_decoder(adapter) (the decoder adapter is
//     owned by the caller/spec? -> injected with take_ownership=true via
//     set_video_vae_decoder_owned; see below).
struct RealModulesHandles {
    xpu_pipeline::P6DiTBackend* dit_backend = nullptr;   // owned by the RealDiTAdapter
    xpu_pipeline::IVideoVaeDecoder* video_decoder = nullptr;  // owned by caller
};
bool build_and_inject_real_modules_ex(xpu_pipeline::Pipeline& pipeline, sycl::queue& q,
                                      const SyntheticModelSpec& spec,
                                      RealModulesHandles* handles,
                                      std::string* err);
#endif  // XPU_PIPELINE_USE_REAL_MODULES

std::unique_ptr<xpu_pipeline::ITokenizer> make_host_tokenizer();
std::unique_ptr<xpu_pipeline::ITextEncoder> make_host_text_encoder();
std::unique_ptr<xpu_pipeline::IVideoVae> make_host_video_vae();
std::unique_ptr<xpu_pipeline::IAudioVae> make_host_audio_vae();
std::unique_ptr<xpu_pipeline::IDiT> make_host_dit();
std::unique_ptr<xpu_pipeline::IAttention> make_host_attention();
std::unique_ptr<xpu_pipeline::IFusion> make_host_fusion();
std::unique_ptr<xpu_pipeline::ISampler> make_host_sampler();
std::unique_ptr<xpu_pipeline::IMux> make_host_mux();

}  // namespace xpu_pipeline_integration
