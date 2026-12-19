#include "app/h3_stage_a_frontend.hpp"

#include "codecs/video_vae/ref_media_io.hpp"
#include "models/h3/h3_cond_assembler.hpp"
#include "models/h3/h3_cond_builder.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>

namespace r9700::app {
namespace {

using r9700::codecs::qwen3vl::CachedPromptEmbedding;
using r9700::codecs::qwen3vl::H3EncodedPrompt;
using r9700::codecs::qwen3vl::H3RefConditionInput;
using r9700::codecs::qwen3vl::H3RefKind;
using r9700::codecs::qwen3vl::PromptCacheKeyInput;
using r9700::codecs::qwen3vl::Qwen3VLPromptCache;
using r9700::codecs::qwen3vl::QwenBPETokenizer;
using r9700::codecs::qwen3vl::QwenVisionPatchOutput;
using r9700::models::h3::H3CondAssembleInput;
using r9700::models::h3::H3CondVideoView;
using r9700::models::h3::H3PackedLayout;
using r9700::video_vae::LoadedRgbImage;

bool fail_with(std::string* err, std::string msg) {
    if (err) *err = std::move(msg);
    return false;
}

bool has_non_space(const std::string& s) {
    return std::any_of(s.begin(), s.end(), [](unsigned char c) { return !std::isspace(c); });
}

bool contains_forbidden_quant(std::string_view sv) {
    if (Qwen3VLPromptCache::is_rejected_quant_path(sv)) return true;
    std::string lower(sv.size(), '\0');
    std::transform(sv.begin(), sv.end(), lower.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return lower.find("int4") != std::string::npos ||
           lower.find("awq") != std::string::npos ||
           lower.find("gptq") != std::string::npos;
}

bool validate_request(
    const StageAFrontendRequest& req,
    const RunQwenEncodeFn& run_qwen_encode,
    const EncodeRefVideoFn& encode_ref_video,
    const Qwen3VLPromptCache* shared_cache,
    std::string* err) {
    if (contains_forbidden_quant(req.qwen_model_path) ||
        contains_forbidden_quant(req.tokenizer_dir) ||
        contains_forbidden_quant(req.out_cond_path)) {
        return fail_with(err, "StageA frontend rejects INT4/AWQ/GPTQ paths");
    }
    if (!has_non_space(req.prompt_text)) {
        return fail_with(err, "StageA frontend: prompt_text must not be empty");
    }
    if (req.qwen_model_path.empty() || req.out_cond_path.empty()) {
        return fail_with(err, "StageA frontend: qwen_model_path and out_cond_path must not be empty");
    }
    if (!shared_cache && req.cache_dir.empty()) {
        return fail_with(err, "StageA frontend: cache_dir must not be empty when shared_cache is null");
    }
    if (!run_qwen_encode) {
        return fail_with(err, "StageA frontend: run_qwen_encode callback is null");
    }
    if (!req.ref_image_paths.empty() && !encode_ref_video) {
        return fail_with(err, "StageA frontend: encode_ref_video callback is null");
    }
    for (size_t i = 0; i < req.ref_image_paths.size(); ++i) {
        if (req.ref_image_paths[i].empty() || contains_forbidden_quant(req.ref_image_paths[i])) {
            return fail_with(err, "StageA frontend: invalid ref_image_paths[" + std::to_string(i) + "]");
        }
    }
    if (req.num_frames < 5 || ((req.num_frames - 5) % 17) != 0) {
        return fail_with(err, "StageA frontend: illegal num_frames=" + std::to_string(req.num_frames));
    }
    if (req.target_w < 32 || req.target_h < 32 || (req.target_w % 32) != 0 || (req.target_h % 32) != 0) {
        return fail_with(err, "StageA frontend: target_w/target_h must be >= 32 and multiples of 32");
    }
    if (req.steps <= 0 || !std::isfinite(req.denoise) || req.denoise <= 0.0f || req.denoise > 1.0f) {
        return fail_with(err, "StageA frontend: invalid steps or denoise");
    }
    std::string ref_err;
    if (!r9700::models::h3::parse_h3_prompt_refs(
            req.prompt_text, static_cast<int32_t>(req.ref_image_paths.size()), nullptr, &ref_err, false, nullptr)) {
        return fail_with(err, "StageA frontend prompt ref validation failed: " + ref_err);
    }
    return true;
}

} // namespace

bool run_stage_a_frontend_to_cond(
    const StageAFrontendRequest& req,
    const RunQwenEncodeFn& run_qwen_encode,
    const EncodeRefVideoFn& encode_ref_video,
    StageAFrontendResult& out_res,
    std::string* err,
    Qwen3VLPromptCache* shared_cache,
    const QwenBPETokenizer* shared_tokenizer) {
    const auto t0 = std::chrono::steady_clock::now();
    out_res = StageAFrontendResult{};
    if (!validate_request(req, run_qwen_encode, encode_ref_video, shared_cache, err)) return false;

    std::unique_ptr<Qwen3VLPromptCache> local_cache;
    Qwen3VLPromptCache* cache = shared_cache;
    if (!cache) {
        local_cache = std::make_unique<Qwen3VLPromptCache>(req.cache_dir);
        cache = local_cache.get();
    }

    PromptCacheKeyInput key_in;
    key_in.model_path = req.qwen_model_path;
    key_in.prompt = req.prompt_text;
    key_in.ref_paths = req.ref_image_paths;
    key_in.ref_kinds.assign(req.ref_image_paths.size(), static_cast<uint8_t>(H3RefKind::Image));
    key_in.extra_tag = req.cache_extra_tag;

    std::string key_hex;
    std::string sub_err;
    if (!Qwen3VLPromptCache::compute_cache_key(key_in, key_hex, &sub_err)) {
        return fail_with(err, "StageA frontend compute_cache_key failed: " + sub_err);
    }
    out_res.cache_key_hex = key_hex;

    CachedPromptEmbedding cached;
    const bool cache_hit = cache->get(key_hex, cached, &sub_err);
    if (!cache_hit && !sub_err.empty()) {
        return fail_with(err, "StageA frontend prompt cache read failed: " + sub_err);
    }
    out_res.prompt_cache_hit = cache_hit;

    const size_t num_refs = req.ref_image_paths.size();
    std::vector<LoadedRgbImage> loaded_imgs(num_refs);
    std::vector<std::vector<float>> vae_nchws(num_refs);
    std::vector<int32_t> vae_tws(num_refs, 0), vae_ths(num_refs, 0);
    std::vector<std::vector<float>> cond_latents(num_refs);
    std::vector<std::array<int64_t, 5>> cond_shapes(num_refs, {1, 24, 0, 0, 0});
    std::vector<QwenVisionPatchOutput> qwen_patches(num_refs);
    std::vector<H3RefConditionInput> ref_inputs(num_refs);

    if (num_refs > 0) {
        std::mutex err_mu;
        std::string prep_err;
        auto prep_one = [&](size_t i) {
            std::string lerr;
            if (!r9700::video_vae::load_image_rgb_f32_ffmpeg(req.ref_image_paths[i], loaded_imgs[i], &lerr)) {
                std::lock_guard<std::mutex> lk(err_mu);
                if (prep_err.empty()) prep_err = "load_image_rgb_f32_ffmpeg[" + std::to_string(i) + "]: " + lerr;
                return;
            }
            std::string verr, qerr;
            bool v_ok = false, q_ok = true;
            if (!cache_hit) {
                std::thread qt([&]() {
                    q_ok = r9700::video_vae::prepare_ref_image_for_qwen3vl(loaded_imgs[i], qwen_patches[i], &qerr);
                });
                v_ok = r9700::video_vae::prepare_ref_image_for_video_vae(
                    loaded_imgs[i], req.target_w, req.target_h, vae_nchws[i], vae_tws[i], vae_ths[i], &verr);
                qt.join();
                ref_inputs[i].kind = H3RefKind::Image;
                ref_inputs[i].rgb_hwc = loaded_imgs[i].rgb_hwc.data();
                ref_inputs[i].num_frames = 1;
                ref_inputs[i].height = loaded_imgs[i].height;
                ref_inputs[i].width = loaded_imgs[i].width;
                ref_inputs[i].channels = 3;
            } else {
                v_ok = r9700::video_vae::prepare_ref_image_for_video_vae(
                    loaded_imgs[i], req.target_w, req.target_h, vae_nchws[i], vae_tws[i], vae_ths[i], &verr);
            }
            if (!v_ok || !q_ok) {
                std::lock_guard<std::mutex> lk(err_mu);
                if (prep_err.empty()) prep_err = !v_ok ? verr : qerr;
            }
        };
        if (num_refs == 1) {
            prep_one(0);
        } else {
            std::vector<std::thread> pool;
            pool.reserve(num_refs);
            for (size_t i = 0; i < num_refs; ++i) pool.emplace_back(prep_one, i);
            for (auto& t : pool) t.join();
        }
        if (!prep_err.empty()) return fail_with(err, "StageA frontend: " + prep_err);

        for (size_t i = 0; i < num_refs; ++i) {
            std::string verr;
            if (!encode_ref_video(vae_nchws[i], vae_ths[i], vae_tws[i], cond_latents[i], cond_shapes[i], &verr)) {
                return fail_with(err, "StageA frontend encode_ref_video[" + std::to_string(i) + "]: " + verr);
            }
            const auto& sh = cond_shapes[i];
            const size_t expected_numel =
                (sh[0] == 1 && sh[1] == 24 && sh[2] > 0 && sh[3] > 0 && sh[4] > 0)
                    ? static_cast<size_t>(sh[0]) * static_cast<size_t>(sh[1]) *
                          static_cast<size_t>(sh[2]) * static_cast<size_t>(sh[3]) * static_cast<size_t>(sh[4])
                    : 0;
            if (expected_numel == 0 || cond_latents[i].size() != expected_numel) {
                return fail_with(err, "StageA frontend encode_ref_video[" + std::to_string(i) + "] shape/numel mismatch");
            }
        }
    }

    if (!cache_hit) {
        QwenBPETokenizer local_tok;
        const QwenBPETokenizer* tok = shared_tokenizer;
        if (!tok || !tok->is_loaded()) {
            if (req.tokenizer_dir.empty()) return fail_with(err, "StageA frontend: empty tokenizer_dir");
            sub_err.clear();
            if (!local_tok.load(req.tokenizer_dir, true, &sub_err)) {
                return fail_with(err, "StageA frontend tokenizer load failed: " + sub_err);
            }
            tok = &local_tok;
        }
        H3EncodedPrompt encoded = tok->encode_h3(req.prompt_text, ref_inputs);
        if (encoded.vision_spans.size() != num_refs) {
            return fail_with(err, "StageA frontend: encoded vision_spans count mismatch");
        }
        for (size_t i = 0; i < num_refs; ++i) {
            if (encoded.vision_spans[i].embed_size != qwen_patches[i].merged_tokens) {
                return fail_with(err, "StageA frontend: Qwen3-VL patch token count mismatch");
            }
            encoded.vision_spans[i].patch_data = std::move(qwen_patches[i]);
        }
        const int32_t prompt_seq_len = static_cast<int32_t>(encoded.expanded_token_ids.size());
        if (prompt_seq_len <= 0 || static_cast<int32_t>(encoded.token_tags.size()) != prompt_seq_len) {
            return fail_with(err, "StageA frontend: invalid encoded prompt sequence length");
        }
        std::vector<uint16_t> embeds_bf16;
        int32_t hidden_size = 0;
        sub_err.clear();
        if (!run_qwen_encode(encoded, embeds_bf16, hidden_size, &sub_err)) {
            return fail_with(err, "StageA frontend run_qwen_encode failed: " + sub_err);
        }
        if (hidden_size <= 0 ||
            embeds_bf16.size() != static_cast<size_t>(prompt_seq_len) * static_cast<size_t>(hidden_size)) {
            return fail_with(err, "StageA frontend: text_embeds_bf16 size mismatch for dynamic hidden_size");
        }
        cached.cache_key_hex = key_hex;
        cached.seq_len = prompt_seq_len;
        cached.hidden_size = hidden_size;
        cached.text_embeds_bf16 = std::move(embeds_bf16);
        cached.token_tags = std::move(encoded.token_tags);
        sub_err.clear();
        if (!cache->put(cached, &sub_err)) {
            return fail_with(err, "StageA frontend prompt cache put failed: " + sub_err);
        }
    }

    if (cached.seq_len <= 0 || cached.hidden_size <= 0 ||
        cached.text_embeds_bf16.size() !=
            static_cast<size_t>(cached.seq_len) * static_cast<size_t>(cached.hidden_size) ||
        static_cast<int32_t>(cached.token_tags.size()) != cached.seq_len) {
        return fail_with(err, "StageA frontend: invalid cached prompt embedding dimensions");
    }

    const auto tshape = r9700::models::h3::temporal_shape(req.num_frames);
    const int32_t orig_t = tshape.video_latent_t;
    const int32_t orig_h = req.target_h / 16;
    const int32_t orig_w = req.target_w / 16;

    std::vector<H3CondVideoView> cond_views(num_refs);
    std::vector<std::array<int32_t, 3>> cond_shapes_3d(num_refs);
    for (size_t i = 0; i < num_refs; ++i) {
        cond_views[i].key = "cond_video_" + std::to_string(i);
        cond_views[i].shape = cond_shapes[i];
        cond_views[i].data = cond_latents[i].data();
        cond_views[i].numel = cond_latents[i].size();
        cond_shapes_3d[i] = {
            static_cast<int32_t>(cond_shapes[i][2]),
            static_cast<int32_t>(cond_shapes[i][3]),
            static_cast<int32_t>(cond_shapes[i][4]),
        };
    }

    H3PackedLayout packed_layout;
    sub_err.clear();
    if (!r9700::models::h3::build_h3_packed_layout(
            cached.seq_len, cond_shapes_3d, tshape.audio_latent_t, {orig_t, orig_h, orig_w}, packed_layout, {}, &sub_err)) {
        return fail_with(err, "StageA frontend build_h3_packed_layout failed: " + sub_err);
    }

    static_assert(sizeof(__hip_bfloat16) == sizeof(uint16_t), "BF16 size mismatch");
    H3CondAssembleInput asm_in;
    asm_in.seed = req.seed;
    asm_in.steps = req.steps;
    asm_in.denoise = req.denoise;
    asm_in.shift_v = req.shift_v;
    asm_in.shift_a = req.shift_a;
    asm_in.dense_steps = req.dense_steps;
    asm_in.spark_topk = req.spark_topk;
    asm_in.lock_audio = req.lock_audio;
    asm_in.stage = req.stage;
    asm_in.orig_t = orig_t;
    asm_in.orig_h = orig_h;
    asm_in.orig_w = orig_w;
    asm_in.video_t = orig_t;
    asm_in.video_h = orig_h;
    asm_in.video_w = orig_w;
    asm_in.audio_t = tshape.audio_latent_t;
    asm_in.text_embeds = reinterpret_cast<const __hip_bfloat16*>(cached.text_embeds_bf16.data());
    asm_in.text_len = cached.seq_len;
    asm_in.text_dim = cached.hidden_size;
    asm_in.text_token_tags = cached.token_tags.data();
    asm_in.cond_videos = std::move(cond_views);
    asm_in.video_init = req.video_init;
    asm_in.video_init_numel = req.video_init_numel;
    asm_in.audio_init = req.audio_init;
    asm_in.audio_init_numel = req.audio_init_numel;

    sub_err.clear();
    if (!r9700::models::h3::assemble_h3_cond_safetensors(req.out_cond_path, asm_in, &sub_err)) {
        return fail_with(err, "StageA frontend assemble_h3_cond_safetensors failed: " + sub_err);
    }

    const auto t1 = std::chrono::steady_clock::now();
    out_res.text_len = cached.seq_len;
    out_res.hidden_size = cached.hidden_size;
    out_res.num_cond_videos = static_cast<int32_t>(num_refs);
    out_res.seq_len = packed_layout.seq_len;
    out_res.n_segments = static_cast<int32_t>(packed_layout.segments.size());
    out_res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return true;
}

} // namespace r9700::app
