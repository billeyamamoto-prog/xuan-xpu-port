#include "models/h3/h3_modules.hpp"
#include "r9700/pinned_copy.hpp"

#include <algorithm>
#include <cmath>

namespace r9700::models::h3 {

namespace {

template <typename T>
bool copy_typed_tensor(
    const SafetensorsMmap& st,
    const std::string& key,
    DType expected_dtype,
    StaticArena& arena,
    PinnedStagingBuffer& h2d_stage,
    const T** out_ptr,
    int32_t& loaded_counter,
    hipStream_t stream,
    std::string* err)
{
    if (!st.has(key)) {
        if (err) *err = "Missing safetensors tensor: " + key;
        return false;
    }
    const auto& e = st.at(key);
    if (e.dtype != expected_dtype) {
        if (err) *err = "Unexpected dtype for tensor: " + key;
        return false;
    }
    void* dev = arena.alloc(e.nbytes(), 256);
    if (!dev) {
        if (err) *err = "StaticArena OOM loading tensor: " + key;
        return false;
    }
    if (!h2d_stage.h2d(dev, e.host_ptr, e.nbytes(), stream)) {
        if (err) *err = "Pinned H2D copy failed for " + key;
        return false;
    }
    *out_ptr = static_cast<const T*>(dev);
    ++loaded_counter;
    return true;
}

} // namespace

bool H3NonBlockModules::load_weights(
    const SafetensorsMmap& st,
    const H3Config& cfg,
    StaticArena& weight_arena,
    hipStream_t stream,
    std::string* err,
    PinnedStagingBuffer* h2d_stage)
{
    loaded_tensors_ = 0;
    PinnedStagingBuffer local_stage;
    PinnedStagingBuffer& stage = h2d_stage ? *h2d_stage : local_stage;
    if (!stage.init()) {
        if (err) *err = "hipHostMalloc failed for H3NonBlockModules H2D staging";
        return false;
    }
    dims_ = H3NonBlockDims{};
    dims_.hidden_size = cfg.hidden_size;
    dims_.num_heads = cfg.num_heads;
    dims_.head_dim = cfg.head_dim;
    dims_.ffn_size = cfg.ffn_size;
    dims_.norm_eps = cfg.norm_eps;
    dims_.qk_norm_eps = cfg.qk_norm_eps;
    dims_.final_norm_eps = cfg.norm_eps;

    const auto& meta = st.metadata();
    auto it_cfg = meta.find("config");
    if (it_cfg != meta.end()) {
        double v = 0.0;
        if (detail::extract_json_number(it_cfg->second, "final_norm_eps", v)) {
            dims_.final_norm_eps = static_cast<float>(v);
        }
    }

    // 1. TimeEmbedder (4 F32 tensors)
    if (!st.has("time_embedder.proj_in.weight") || !st.has("time_embedder.proj_out.weight")) {
        if (err) *err = "Missing time_embedder weights";
        return false;
    }
    {
        const auto& ein = st.at("time_embedder.proj_in.weight");
        const auto& eout = st.at("time_embedder.proj_out.weight");
        dims_.time_hidden_dim = static_cast<int32_t>(ein.shape[0]);
        dims_.time_freq_dim = static_cast<int32_t>(ein.shape[1]);
        dims_.time_embed_dim = static_cast<int32_t>(eout.shape[0]);
    }
    if (!copy_typed_tensor(st, "time_embedder.proj_in.weight", DType::F32, weight_arena, stage, &te_in_w_, loaded_tensors_, stream, err)) return false;
    if (!copy_typed_tensor(st, "time_embedder.proj_in.bias",   DType::F32, weight_arena, stage, &te_in_b_, loaded_tensors_, stream, err)) return false;
    if (!copy_typed_tensor(st, "time_embedder.proj_out.weight", DType::F32, weight_arena, stage, &te_out_w_, loaded_tensors_, stream, err)) return false;
    if (!copy_typed_tensor(st, "time_embedder.proj_out.bias",   DType::F32, weight_arena, stage, &te_out_b_, loaded_tensors_, stream, err)) return false;

    // 2. ConditionProj & TokenRefiner (2 + 2*8 + 1 = 19 BF16 tensors)
    if (!st.has("condition_proj.weight")) {
        if (err) *err = "Missing condition_proj.weight";
        return false;
    }
    dims_.text_dim = static_cast<int32_t>(st.at("condition_proj.weight").shape[1]);
    if (!copy_typed_tensor(st, "condition_proj.weight", DType::BF16, weight_arena, stage, &cond_proj_w_, loaded_tensors_, stream, err)) return false;
    if (!copy_typed_tensor(st, "condition_proj.bias",   DType::BF16, weight_arena, stage, &cond_proj_b_, loaded_tensors_, stream, err)) return false;

    int32_t ref_layers = 0;
    while (st.has("token_refiner.blocks." + std::to_string(ref_layers) + ".norm1.weight")) {
        ++ref_layers;
    }
    if (ref_layers <= 0) {
        if (err) *err = "No token_refiner.blocks.* found";
        return false;
    }
    dims_.refiner_layers = ref_layers;
    refiner_layers_.resize(static_cast<size_t>(ref_layers));
    for (int32_t l = 0; l < ref_layers; ++l) {
        const std::string p = "token_refiner.blocks." + std::to_string(l) + ".";
        auto& rw = refiner_layers_[static_cast<size_t>(l)];
        if (!copy_typed_tensor(st, p + "norm1.weight",         DType::BF16, weight_arena, stage, &rw.norm1_w,  loaded_tensors_, stream, err)) return false;
        if (!copy_typed_tensor(st, p + "norm2.weight",         DType::BF16, weight_arena, stage, &rw.norm2_w,  loaded_tensors_, stream, err)) return false;
        if (!copy_typed_tensor(st, p + "attn.qkv_proj.weight", DType::BF16, weight_arena, stage, &rw.qkv_w,    loaded_tensors_, stream, err)) return false;
        if (!copy_typed_tensor(st, p + "attn.q_norm.weight",   DType::BF16, weight_arena, stage, &rw.q_norm_w, loaded_tensors_, stream, err)) return false;
        if (!copy_typed_tensor(st, p + "attn.k_norm.weight",   DType::BF16, weight_arena, stage, &rw.k_norm_w, loaded_tensors_, stream, err)) return false;
        if (!copy_typed_tensor(st, p + "attn.out_proj.weight", DType::BF16, weight_arena, stage, &rw.out_w,    loaded_tensors_, stream, err)) return false;
        if (!copy_typed_tensor(st, p + "mlp.fc1.weight",       DType::BF16, weight_arena, stage, &rw.fc1_w,    loaded_tensors_, stream, err)) return false;
        if (!copy_typed_tensor(st, p + "mlp.fc2.weight",       DType::BF16, weight_arena, stage, &rw.fc2_w,    loaded_tensors_, stream, err)) return false;
    }
    if (!copy_typed_tensor(st, "token_refiner.final_norm.weight", DType::BF16, weight_arena, stage, &refiner_final_norm_w_, loaded_tensors_, stream, err)) return false;

    // 3. Patch projections (4 F32 tensors)
    if (!st.has("video_patch_proj.weight")) {
        if (err) *err = "Missing video_patch_proj.weight";
        return false;
    }
    dims_.video_patch_dim = static_cast<int32_t>(st.at("video_patch_proj.weight").shape[1]);
    dims_.patch_t = 1;
    dims_.patch_h = 2;
    dims_.patch_w = 2;
    dims_.video_channels = dims_.video_patch_dim / (dims_.patch_t * dims_.patch_h * dims_.patch_w);
    if (!copy_typed_tensor(st, "video_patch_proj.weight", DType::F32, weight_arena, stage, &video_patch_w_, loaded_tensors_, stream, err)) return false;
    if (!copy_typed_tensor(st, "video_patch_proj.bias",   DType::F32, weight_arena, stage, &video_patch_b_, loaded_tensors_, stream, err)) return false;

    if (st.has("audio_patch_proj.weight")) {
        dims_.audio_patch_dim = static_cast<int32_t>(st.at("audio_patch_proj.weight").shape[1]);
        dims_.audio_channels = 2;
        if (!copy_typed_tensor(st, "audio_patch_proj.weight", DType::F32, weight_arena, stage, &audio_patch_w_, loaded_tensors_, stream, err)) return false;
        if (!copy_typed_tensor(st, "audio_patch_proj.bias",   DType::F32, weight_arena, stage, &audio_patch_b_, loaded_tensors_, stream, err)) return false;
    }

    // 4. RoPE inv_freq (1 F32 tensor)
    if (!st.has("rope.inv_freq")) {
        if (err) *err = "Missing rope.inv_freq";
        return false;
    }
    dims_.rope_inv_freq_len = static_cast<int32_t>(st.at("rope.inv_freq").shape[0]);
    if (!copy_typed_tensor(st, "rope.inv_freq", DType::F32, weight_arena, stage, &rope_inv_freq_, loaded_tensors_, stream, err)) return false;

    // 5. FinalLayer (3 BF16 + 4 F32 = 7 tensors -> total 35 non-block tensors)
    if (!st.has("final_layer.adaln_proj.linear.weight")) {
        if (err) *err = "Missing final_layer.adaln_proj.linear.weight";
        return false;
    }
    {
        const int32_t out_f = static_cast<int32_t>(st.at("final_layer.adaln_proj.linear.weight").shape[0]);
        dims_.final_modalities = out_f / (2 * dims_.hidden_size);
    }
    if (!copy_typed_tensor(st, "final_layer.norm.weight",              DType::BF16, weight_arena, stage, &final_norm_w_,  loaded_tensors_, stream, err)) return false;
    if (!copy_typed_tensor(st, "final_layer.adaln_proj.linear.weight", DType::BF16, weight_arena, stage, &final_adaln_w_, loaded_tensors_, stream, err)) return false;
    if (!copy_typed_tensor(st, "final_layer.adaln_proj.linear.bias",   DType::BF16, weight_arena, stage, &final_adaln_b_, loaded_tensors_, stream, err)) return false;
    if (!copy_typed_tensor(st, "final_layer.video_out.weight",         DType::F32,  weight_arena, stage, &final_video_w_, loaded_tensors_, stream, err)) return false;
    if (!copy_typed_tensor(st, "final_layer.video_out.bias",           DType::F32,  weight_arena, stage, &final_video_b_, loaded_tensors_, stream, err)) return false;
    if (st.has("final_layer.audio_out.weight")) {
        if (!copy_typed_tensor(st, "final_layer.audio_out.weight", DType::F32, weight_arena, stage, &final_audio_w_, loaded_tensors_, stream, err)) return false;
        if (!copy_typed_tensor(st, "final_layer.audio_out.bias",   DType::F32, weight_arena, stage, &final_audio_b_, loaded_tensors_, stream, err)) return false;
    }

    hipError_t herr = hipStreamSynchronize(stream);
    if (herr != hipSuccess) {
        if (err) *err = std::string("hipStreamSynchronize failed in H3NonBlockModules::load_weights: ") + hipGetErrorString(herr);
        return false;
    }
    return true;
}

bool H3NonBlockModules::allocate_workspace(
    StaticArena& act_arena,
    int32_t max_m,
    int32_t max_l_txt,
    int32_t max_video_tokens,
    int32_t max_audio_tokens,
    H3ModulesWorkspace& out_ws,
    std::string* err) const
{
    out_ws = H3ModulesWorkspace{};
    out_ws.max_m = max_m;
    out_ws.max_l_txt = max_l_txt;
    out_ws.max_video_tokens = max_video_tokens;
    out_ws.max_audio_tokens = max_audio_tokens;

    const int32_t inner = dims_.num_heads * dims_.head_dim;
    const int32_t max_patch_tok = std::max(max_video_tokens, max_audio_tokens);
    const int32_t proj_chunk = std::max<int32_t>(1, std::min<int32_t>(max_patch_tok, kMaxProjChunkTokens));
    out_ws.max_proj_chunk = proj_chunk;

    out_ws.te_sinusoid_f32 = static_cast<float*>(act_arena.alloc(static_cast<size_t>(max_m) * dims_.time_freq_dim * sizeof(float), 256));
    out_ws.te_hidden_f32   = static_cast<float*>(act_arena.alloc(static_cast<size_t>(max_m) * dims_.time_hidden_dim * sizeof(float), 256));
    out_ws.te_out_f32      = static_cast<float*>(act_arena.alloc(static_cast<size_t>(max_m) * dims_.time_embed_dim * sizeof(float), 256));

    out_ws.ref_norm_bf16   = static_cast<__hip_bfloat16*>(act_arena.alloc(static_cast<size_t>(max_l_txt) * dims_.hidden_size * sizeof(__hip_bfloat16), 256));
    out_ws.ref_qkv_bf16    = static_cast<__hip_bfloat16*>(act_arena.alloc(static_cast<size_t>(max_l_txt) * 3 * inner * sizeof(__hip_bfloat16), 256));
    out_ws.ref_attn_bf16   = static_cast<__hip_bfloat16*>(act_arena.alloc(static_cast<size_t>(max_l_txt) * inner * sizeof(__hip_bfloat16), 256));
    out_ws.ref_fc1_bf16    = static_cast<__hip_bfloat16*>(act_arena.alloc(static_cast<size_t>(max_l_txt) * 2 * dims_.ffn_size * sizeof(__hip_bfloat16), 256));
    out_ws.ref_mlp_in_bf16 = static_cast<__hip_bfloat16*>(act_arena.alloc(static_cast<size_t>(max_l_txt) * dims_.ffn_size * sizeof(__hip_bfloat16), 256));
    out_ws.ref_proj_bf16   = static_cast<__hip_bfloat16*>(act_arena.alloc(static_cast<size_t>(max_l_txt) * dims_.hidden_size * sizeof(__hip_bfloat16), 256));

    const size_t patch_elems = std::max(
        static_cast<size_t>(max_video_tokens) * dims_.video_patch_dim,
        static_cast<size_t>(max_audio_tokens) * std::max(1, dims_.audio_patch_dim));
    out_ws.patch_buf_f32    = static_cast<float*>(act_arena.alloc(patch_elems * sizeof(float), 256));
    out_ws.proj_f32         = static_cast<float*>(act_arena.alloc(static_cast<size_t>(proj_chunk) * dims_.hidden_size * sizeof(float), 256));
    out_ws.final_tsilu_bf16 = static_cast<__hip_bfloat16*>(act_arena.alloc(static_cast<size_t>(max_m) * dims_.time_embed_dim * sizeof(__hip_bfloat16), 256));
    out_ws.final_adaln_bf16 = static_cast<__hip_bfloat16*>(act_arena.alloc(static_cast<size_t>(max_m) * dims_.final_modalities * 2 * dims_.hidden_size * sizeof(__hip_bfloat16), 256));

    if (!out_ws.te_sinusoid_f32 || !out_ws.te_hidden_f32 || !out_ws.te_out_f32 ||
        !out_ws.ref_norm_bf16 || !out_ws.ref_qkv_bf16 || !out_ws.ref_attn_bf16 ||
        !out_ws.ref_fc1_bf16 || !out_ws.ref_mlp_in_bf16 || !out_ws.ref_proj_bf16 ||
        !out_ws.patch_buf_f32 || !out_ws.proj_f32 ||
        !out_ws.final_tsilu_bf16 || !out_ws.final_adaln_bf16)
    {
        if (err) *err = "StaticArena OOM in H3NonBlockModules::allocate_workspace";
        return false;
    }
    return true;
}

bool H3NonBlockModules::forward_time_embedder(
    const kernels::BlasLtContext& blas,
    const float* t_dev_f32,
    int32_t M,
    __hip_bfloat16* out_t_emb_bf16,
    float* out_t_emb_f32_opt,
    const H3ModulesWorkspace& ws,
    hipStream_t stream,
    std::string* err) const
{
    if (M <= 0 || M > ws.max_m) {
        if (err) *err = "Invalid M in forward_time_embedder";
        return false;
    }
    launch_time_sinusoid_f32(t_dev_f32, ws.te_sinusoid_f32, M, dims_.time_freq_dim, stream);
    if (!blas.linear_f32(
            ws.te_sinusoid_f32, te_in_w_, te_in_b_, ws.te_hidden_f32,
            M, dims_.time_hidden_dim, dims_.time_freq_dim, stream, err)) {
        return false;
    }
    launch_silu_inplace_f32(ws.te_hidden_f32, static_cast<int64_t>(M) * dims_.time_hidden_dim, stream);
    float* f32_dst = out_t_emb_f32_opt ? out_t_emb_f32_opt : ws.te_out_f32;
    if (!blas.linear_f32(
            ws.te_hidden_f32, te_out_w_, te_out_b_, f32_dst,
            M, dims_.time_embed_dim, dims_.time_hidden_dim, stream, err)) {
        return false;
    }
    launch_f32_to_bf16(f32_dst, out_t_emb_bf16, static_cast<int64_t>(M) * dims_.time_embed_dim, stream);
    return true;
}

bool H3NonBlockModules::forward_token_refiner(
    const kernels::BlasLtContext& blas,
    const __hip_bfloat16* text_in_bf16,
    int32_t L_txt,
    __hip_bfloat16* out_text_bf16,
    const H3ModulesWorkspace& ws,
    hipStream_t stream,
    std::string* err) const
{
    if (L_txt <= 0 || L_txt > ws.max_l_txt) {
        if (err) *err = "Invalid L_txt in forward_token_refiner";
        return false;
    }
    const int32_t H = dims_.num_heads;
    const int32_t D = dims_.head_dim;
    const int32_t inner = H * D;
    const int32_t hidden = dims_.hidden_size;
    const int32_t ffn = dims_.ffn_size;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(D));

    // 1. condition_proj: [L_txt, 5120] -> out_text_bf16 [L_txt, 5376]
    if (!blas.linear_bf16(
            text_in_bf16, cond_proj_w_, cond_proj_b_, out_text_bf16,
            L_txt, hidden, dims_.text_dim, stream, err)) {
        return false;
    }

    // 2. RefinerBlocks
    for (int32_t l = 0; l < dims_.refiner_layers; ++l) {
        const auto& rw = refiner_layers_[static_cast<size_t>(l)];
        // Norm1
        launch_rmsnorm_bf16(out_text_bf16, rw.norm1_w, ws.ref_norm_bf16, L_txt, hidden, dims_.norm_eps, stream);
        // QKV proj (no bias)
        if (!blas.linear_bf16(
                ws.ref_norm_bf16, rw.qkv_w, nullptr, ws.ref_qkv_bf16,
                L_txt, 3 * inner, hidden, stream, err)) {
            return false;
        }
        // Per-head QK RMSNorm (no RoPE)
        launch_qk_rmsnorm_no_rope_inplace_bf16(
            ws.ref_qkv_bf16, rw.q_norm_w, rw.k_norm_w, L_txt, H, D, dims_.qk_norm_eps, stream);
        // Exact FP32-softmax Dense Attention
        launch_refiner_dense_attn_bf16(
            ws.ref_qkv_bf16, ws.ref_attn_bf16, L_txt, H, D, attn_scale, stream);
        // Out proj + residual
        if (!blas.linear_bf16(
                ws.ref_attn_bf16, rw.out_w, nullptr, ws.ref_proj_bf16,
                L_txt, hidden, inner, stream, err)) {
            return false;
        }
        launch_add_inplace_bf16(out_text_bf16, ws.ref_proj_bf16, static_cast<int64_t>(L_txt) * hidden, stream);

        // Norm2
        launch_rmsnorm_bf16(out_text_bf16, rw.norm2_w, ws.ref_norm_bf16, L_txt, hidden, dims_.norm_eps, stream);
        // MLP fc1 -> SwiGLU -> fc2 + residual
        if (!blas.linear_bf16(
                ws.ref_norm_bf16, rw.fc1_w, nullptr, ws.ref_fc1_bf16,
                L_txt, 2 * ffn, hidden, stream, err)) {
            return false;
        }
        launch_swiglu_bf16(ws.ref_fc1_bf16, ws.ref_mlp_in_bf16, L_txt, ffn, stream);
        if (!blas.linear_bf16(
                ws.ref_mlp_in_bf16, rw.fc2_w, nullptr, ws.ref_proj_bf16,
                L_txt, hidden, ffn, stream, err)) {
            return false;
        }
        launch_add_inplace_bf16(out_text_bf16, ws.ref_proj_bf16, static_cast<int64_t>(L_txt) * hidden, stream);
    }

    // 3. final_norm in-place via ref_norm_bf16 -> out_text_bf16
    launch_rmsnorm_bf16(out_text_bf16, refiner_final_norm_w_, out_text_bf16, L_txt, hidden, dims_.final_norm_eps, stream);
    return true;
}

bool H3NonBlockModules::forward_video_patch_embed(
    const kernels::BlasLtContext& blas,
    const float* video_ncthw_f32,
    int32_t T,
    int32_t H,
    int32_t W,
    __hip_bfloat16* out_tokens_bf16,
    float* out_patches_f32_opt,
    float* out_proj_f32_opt,
    const H3ModulesWorkspace& ws,
    hipStream_t stream,
    std::string* err) const
{
    const int32_t pt = dims_.patch_t;
    const int32_t ph = dims_.patch_h;
    const int32_t pw = dims_.patch_w;
    const int32_t T_pad = ((T + pt - 1) / pt) * pt;
    const int32_t H_pad = ((H + ph - 1) / ph) * ph;
    const int32_t W_pad = ((W + pw - 1) / pw) * pw;
    const int32_t n_tok = (T_pad / pt) * (H_pad / ph) * (W_pad / pw);
    if (n_tok <= 0 || n_tok > ws.max_video_tokens) {
        if (err) *err = "Invalid video token count in forward_video_patch_embed";
        return false;
    }

    float* patches_buf = out_patches_f32_opt ? out_patches_f32_opt : ws.patch_buf_f32;

    launch_patchify_video_f32(
        video_ncthw_f32, patches_buf,
        dims_.video_channels, T, H, W, H_pad, W_pad, pt, ph, pw, stream);

    if (out_proj_f32_opt) {
        if (!blas.linear_f32(
                patches_buf, video_patch_w_, video_patch_b_, out_proj_f32_opt,
                n_tok, dims_.hidden_size, dims_.video_patch_dim, stream, err)) {
            return false;
        }
        launch_f32_to_bf16(out_proj_f32_opt, out_tokens_bf16, static_cast<int64_t>(n_tok) * dims_.hidden_size, stream);
    } else {
        const int32_t chunk = (ws.max_proj_chunk > 0) ? ws.max_proj_chunk : n_tok;
        for (int32_t r0 = 0; r0 < n_tok; r0 += chunk) {
            const int32_t c_len = std::min(chunk, n_tok - r0);
            if (!blas.linear_f32(
                    patches_buf + static_cast<int64_t>(r0) * dims_.video_patch_dim,
                    video_patch_w_, video_patch_b_, ws.proj_f32,
                    c_len, dims_.hidden_size, dims_.video_patch_dim, stream, err)) {
                return false;
            }
            launch_f32_to_bf16(
                ws.proj_f32,
                out_tokens_bf16 + static_cast<int64_t>(r0) * dims_.hidden_size,
                static_cast<int64_t>(c_len) * dims_.hidden_size, stream);
        }
    }
    return true;
}

bool H3NonBlockModules::forward_audio_patch_embed(
    const kernels::BlasLtContext& blas,
    const float* audio_f32,
    int32_t Ta,
    __hip_bfloat16* out_tokens_bf16,
    float* out_packed_f32_opt,
    float* out_proj_f32_opt,
    const H3ModulesWorkspace& ws,
    hipStream_t stream,
    std::string* err) const
{
    if (!audio_patch_w_) {
        if (err) *err = "Model has no audio_patch_proj weights";
        return false;
    }
    const int32_t n_tok = dims_.audio_channels * Ta;
    if (n_tok <= 0 || n_tok > ws.max_audio_tokens) {
        if (err) *err = "Invalid audio token count in forward_audio_patch_embed";
        return false;
    }

    float* packed_buf = out_packed_f32_opt ? out_packed_f32_opt : ws.patch_buf_f32;

    launch_pack_audio_f32(audio_f32, packed_buf, dims_.audio_patch_dim, dims_.audio_channels, Ta, stream);
    if (out_proj_f32_opt) {
        if (!blas.linear_f32(
                packed_buf, audio_patch_w_, audio_patch_b_, out_proj_f32_opt,
                n_tok, dims_.hidden_size, dims_.audio_patch_dim, stream, err)) {
            return false;
        }
        launch_f32_to_bf16(out_proj_f32_opt, out_tokens_bf16, static_cast<int64_t>(n_tok) * dims_.hidden_size, stream);
    } else {
        const int32_t chunk = (ws.max_proj_chunk > 0) ? ws.max_proj_chunk : n_tok;
        for (int32_t r0 = 0; r0 < n_tok; r0 += chunk) {
            const int32_t c_len = std::min(chunk, n_tok - r0);
            if (!blas.linear_f32(
                    packed_buf + static_cast<int64_t>(r0) * dims_.audio_patch_dim,
                    audio_patch_w_, audio_patch_b_, ws.proj_f32,
                    c_len, dims_.hidden_size, dims_.audio_patch_dim, stream, err)) {
                return false;
            }
            launch_f32_to_bf16(
                ws.proj_f32,
                out_tokens_bf16 + static_cast<int64_t>(r0) * dims_.hidden_size,
                static_cast<int64_t>(c_len) * dims_.hidden_size, stream);
        }
    }
    return true;
}

bool H3NonBlockModules::forward_rope_from_f64(
    const double* pos_f64_dev,
    int32_t S,
    float* out_cos_f32,
    float* out_sin_f32,
    hipStream_t stream) const
{
    if (S <= 0 || !rope_inv_freq_) return false;
    launch_rope_3axis_cos_sin_from_f64(
        pos_f64_dev, rope_inv_freq_, out_cos_f32, out_sin_f32, S, dims_.rope_inv_freq_len, stream);
    return true;
}

bool H3NonBlockModules::forward_rope_from_f32(
    const float* pos_f32_dev,
    int32_t S,
    float* out_cos_f32,
    float* out_sin_f32,
    hipStream_t stream) const
{
    if (S <= 0 || !rope_inv_freq_) return false;
    launch_rope_3axis_cos_sin_from_f32(
        pos_f32_dev, rope_inv_freq_, out_cos_f32, out_sin_f32, S, dims_.rope_inv_freq_len, stream);
    return true;
}

bool H3NonBlockModules::forward_final_layer(
    const kernels::BlasLtContext& blas,
    const __hip_bfloat16* x_bf16,
    const __hip_bfloat16* t_emb_bf16,
    int32_t M,
    ModSegment video_seg,
    float* out_video_rows_f32,
    const ModSegment* audio_seg_opt,
    float* out_audio_rows_f32_opt,
    const H3ModulesWorkspace& ws,
    hipStream_t stream,
    std::string* err) const
{
    if (M <= 0 || M > ws.max_m) {
        if (err) *err = "Invalid M in forward_final_layer";
        return false;
    }
    const int32_t hidden = dims_.hidden_size;
    const int32_t adaln_out = dims_.final_modalities * 2 * hidden;

    // 1. SiLU(t_emb) -> adaln_proj.linear (BF16)
    launch_silu_bf16(t_emb_bf16, ws.final_tsilu_bf16, static_cast<int64_t>(M) * dims_.time_embed_dim, stream);
    if (!blas.linear_bf16(
            ws.final_tsilu_bf16, final_adaln_w_, final_adaln_b_, ws.final_adaln_bf16,
            M, adaln_out, dims_.time_embed_dim, stream, err)) {
        return false;
    }

    // 2. Video segment modulate -> FP32 -> video_out (FP32, chunked to cap proj_f32 VRAM)
    const int32_t v_len = video_seg.stop - video_seg.start;
    if (v_len > 0 && out_video_rows_f32) {
        if (v_len > std::max(ws.max_video_tokens, ws.max_audio_tokens)) {
            if (err) *err = "video_seg length exceeds workspace max_video_tokens";
            return false;
        }
        const int32_t chunk = (ws.max_proj_chunk > 0) ? ws.max_proj_chunk : v_len;
        for (int32_t r0 = 0; r0 < v_len; r0 += chunk) {
            const int32_t c_len = std::min(chunk, v_len - r0);
            launch_final_modulate_to_f32(
                x_bf16, final_norm_w_, ws.final_adaln_bf16, ws.proj_f32,
                video_seg.start + r0, c_len, video_seg.mod_row, hidden, dims_.final_norm_eps, stream);
            if (!blas.linear_f32(
                    ws.proj_f32, final_video_w_, final_video_b_,
                    out_video_rows_f32 + static_cast<int64_t>(r0) * dims_.video_patch_dim,
                    c_len, dims_.video_patch_dim, hidden, stream, err)) {
                return false;
            }
        }
    }

    // 3. Optional Audio segment modulate -> FP32 -> audio_out (FP32, chunked to cap proj_f32 VRAM)
    if (audio_seg_opt && out_audio_rows_f32_opt && final_audio_w_) {
        const int32_t a_len = audio_seg_opt->stop - audio_seg_opt->start;
        if (a_len > std::max(ws.max_video_tokens, ws.max_audio_tokens)) {
            if (err) *err = "audio_seg length exceeds workspace max_audio_tokens";
            return false;
        }
        if (a_len > 0) {
            const int32_t chunk = (ws.max_proj_chunk > 0) ? ws.max_proj_chunk : a_len;
            for (int32_t r0 = 0; r0 < a_len; r0 += chunk) {
                const int32_t c_len = std::min(chunk, a_len - r0);
                launch_final_modulate_to_f32(
                    x_bf16, final_norm_w_, ws.final_adaln_bf16, ws.proj_f32,
                    audio_seg_opt->start + r0, c_len, audio_seg_opt->mod_row, hidden, dims_.final_norm_eps, stream);
                if (!blas.linear_f32(
                        ws.proj_f32, final_audio_w_, final_audio_b_,
                        out_audio_rows_f32_opt + static_cast<int64_t>(r0) * dims_.audio_patch_dim,
                        c_len, dims_.audio_patch_dim, hidden, stream, err)) {
                    return false;
                }
            }
        }
    }
    return true;
}

} // namespace r9700::models::h3
