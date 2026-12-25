// xpu_addguide_layout.cpp — AddGuide / denoise mask / multi-reference host logic.
// Mirrors xuan's H3GuideSpec / H3KeyframeReinjectState / H3MultimodalPackedLayout
// semantics (Apache-2.0, src/models/h3/h3_full_modes.hpp) as an independent,
// compilable C++20 prototype. The SYCL reinject kernels are device-pointer-only
// and <= 98,304 work-items per launch.
//
// Original code, Apache-2.0. PROTOTYPE: no DPC++ / Arc B70 here; SYCL kernels
// NOT compiled. Host C++ compiles with any C++20 compiler. Build SYCL parts on
// B70 with oneAPI DPC++ 2026.2 (BUILD.md).
#include "xpu_addguide.hpp"
#include "sycl_compat.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <numeric>

namespace xpu_addguide {
namespace {

using namespace sycl;

constexpr int32_t kCanvasMultiple = 32;
constexpr float kMaskAnchorEps = 1e-3f;

inline int32_t align32(int32_t d) { return ((d + 31) / 32) * 32; }
inline bool fail(std::string* err, const std::string& msg) {
    if (err) *err = msg;
    return false;
}

}  // namespace

// ---------------------------------------------------------------------------
// resolve_add_guides
// ---------------------------------------------------------------------------
bool resolve_add_guides(
    int32_t target_video_latent_t, int32_t target_latent_h, int32_t target_latent_w,
    int32_t target_audio_latent_t,
    const AddGuideSpec* guides, int32_t num_guides,
    std::vector<ResolvedKeyframe>& out_keyframes, std::string* err) {
    out_keyframes.clear();
    if (num_guides <= 0 || !guides) return true;
    const int32_t target_pixel_frames = target_video_latent_t * 4;  // 4 px / latent
    for (int32_t i = 0; i < num_guides; ++i) {
        const AddGuideSpec& g = guides[i];
        ResolvedKeyframe rk;
        rk.raw_frame_idx = g.frame_idx;
        rk.crop_mode = g.crop_mode;
        // Resolve negative frame_idx from end.
        int32_t resolved = g.frame_idx < 0 ? (target_video_latent_t + g.frame_idx) : g.frame_idx;
        if (resolved < 0) resolved = 0;
        if (resolved >= target_video_latent_t) resolved = target_video_latent_t - 1;
        rk.resolved_frame_index = resolved;
        rk.timeline_offset_t = (5.0 / 3.0) * static_cast<double>(resolved);  // FRAME_RESCALE
        rk.guide_pixel_frames = g.raw_image_frames < 5 ? 1 : 17 * 1000 + 5;  // placeholder cap
        // video latent
        if (g.has_image && g.video_latent && g.video_latent_numel > 0) {
            rk.has_video = true;
            rk.video_latent_t = 1;
            rk.video_latent_h = target_latent_h;
            rk.video_latent_w = target_latent_w;
            rk.video_latent.assign(g.video_latent, g.video_latent + g.video_latent_numel);
        }
        // audio latent
        if (g.has_audio && g.audio_latent && g.audio_latent_numel > 0) {
            rk.has_audio = true;
            rk.max_audio_latent_t = std::max(0, target_audio_latent_t - static_cast<int32_t>((5.0 / 3.0) * resolved));
            rk.cropped_audio_latent_t = std::min(g.raw_audio_latent_t, rk.max_audio_latent_t);
            rk.audio_latent.assign(g.audio_latent, g.audio_latent + g.audio_latent_numel);
        }
        out_keyframes.push_back(std::move(rk));
    }
    return true;
}

// ---------------------------------------------------------------------------
// resolve_multi_refs
// ---------------------------------------------------------------------------
bool resolve_multi_refs(
    int32_t target_width, int32_t target_height, int32_t target_frame_count,
    H3RefImageSizeMode ref_image_size,
    const RefImageSpec* ref_images, int32_t num_ref_images,
    const RefVideoSpec* ref_videos, int32_t num_ref_videos,
    const RefAudioSpec* ref_audios, int32_t num_ref_audios,
    std::vector<ResolvedRefBlock>& out_ref_blocks, std::string* err) {
    out_ref_blocks.clear();
    auto add_image = [&](int32_t ordinal, int32_t w, int32_t h,
                         const float* lat, size_t numel) -> bool {
        // Scale down to target / max short edge, never upscale; align to 32.
        int32_t sw = w, sh = h;
        if (ref_image_size == H3RefImageSizeMode::Max) {
            int32_t short_edge = std::min(w, h);
            int32_t max_short = 2048;
            if (short_edge > max_short) {
                float scale = static_cast<float>(max_short) / short_edge;
                sw = align32(static_cast<int32_t>(std::round(w * scale)));
                sh = align32(static_cast<int32_t>(std::round(h * scale)));
            }
        } else {
            // Match: scale to fit target area, never upscale.
            int32_t tw = std::min(w, target_width), th = std::min(h, target_height);
            sw = align32(tw); sh = align32(th);
        }
        ResolvedRefBlock blk;
        blk.kind = H3RefBlockKind::Image;
        blk.latent_t = 1;
        blk.latent_h = sh / 16;
        blk.latent_w = sw / 16;
        blk.video_latent = lat;
        blk.video_numel = numel;
        out_ref_blocks.push_back(blk);
        return true;
    };
    for (int32_t i = 0; i < num_ref_images; ++i) {
        if (!add_image(i + 1, ref_images[i].width, ref_images[i].height,
                       ref_images[i].latent_data, ref_images[i].latent_numel))
            return fail(err, "ref image resolve failed");
    }
    for (int32_t i = 0; i < num_ref_videos; ++i) {
        const RefVideoSpec& v = ref_videos[i];
        ResolvedRefBlock blk;
        blk.kind = v.has_soundtrack ? H3RefBlockKind::VideoAudio : H3RefBlockKind::Video;
        blk.latent_t = v.frame_count / 4;   // placeholder: latent frames
        blk.latent_h = align32(v.height) / 16;
        blk.latent_w = align32(v.width) / 16;
        blk.ref_audio_t = v.soundtrack_audio_latent_t;
        blk.video_latent = v.video_latent_data;
        blk.video_numel = v.video_latent_numel;
        blk.audio_latent = v.audio_latent_data;
        blk.audio_numel = v.audio_latent_numel;
        out_ref_blocks.push_back(blk);
    }
    for (int32_t i = 0; i < num_ref_audios; ++i) {
        ResolvedRefBlock blk;
        blk.kind = H3RefBlockKind::Audio;
        blk.ref_audio_t = ref_audios[i].audio_latent_t;
        blk.audio_latent = ref_audios[i].audio_latent_data;
        blk.audio_numel = ref_audios[i].audio_latent_numel;
        out_ref_blocks.push_back(blk);
    }
    return true;
}

// ---------------------------------------------------------------------------
// build_packed_layout (ComfyUI parity prototype)
// ---------------------------------------------------------------------------
bool build_packed_layout(
    int32_t text_len,
    const std::vector<ResolvedKeyframe>& keyframes,
    const std::vector<ResolvedRefBlock>& refs,
    int32_t audio_t,
    int32_t latent_h, int32_t latent_w,
    PackedLayout& out_layout, std::string* err) {
    out_layout = PackedLayout{};
    out_layout.text_len = text_len;
    out_layout.latent_t = 0;   // caller sets from DiT canvas
    out_layout.latent_h = latent_h;
    out_layout.latent_w = latent_w;
    out_layout.audio_t = audio_t;

    // Cond slots first: each keyframe (guide) and each ref block is a cond
    // segment (img_update=0 / audio_update=0); target rows are update=1.
    int32_t pos = text_len;
    for (const auto& kf : keyframes) {
        if (kf.has_video) {
            out_layout.img_pos.push_back(pos);
            out_layout.img_update.push_back(0);  // cond / guide
            pos += kf.video_latent_t * kf.video_latent_h * kf.video_latent_w;
        }
        if (kf.has_audio) {
            out_layout.audio_pos.push_back(pos);
            out_layout.audio_update.push_back(0);
            pos += kf.cropped_audio_latent_t;
        }
    }
    for (const auto& ref : refs) {
        int32_t frames = ref.latent_t > 0 ? ref.latent_t : 1;
        int32_t pixels = frames * ref.latent_h * ref.latent_w;
        out_layout.img_pos.push_back(pos);
        out_layout.img_update.push_back(0);  // cond / ref
        pos += pixels;
        if (ref.ref_audio_t > 0) {
            out_layout.audio_pos.push_back(pos);
            out_layout.audio_update.push_back(0);
            pos += ref.ref_audio_t;
        }
    }
    // Target video is the last cond-to-target segment (img_update=1).
    out_layout.target_origin_t = static_cast<double>(pos);
    return true;
}

// ---------------------------------------------------------------------------
// build_reinject_state (denoise mask / inpaint)
// ---------------------------------------------------------------------------
bool build_reinject_state(
    int32_t video_latent_t, int32_t latent_h, int32_t latent_w,
    int32_t audio_latent_t,
    const std::vector<ResolvedKeyframe>& keyframes,
    ReinjectState& out_state, std::string* err) {
    out_state = ReinjectState{};
    const int32_t lat_h = align32(latent_h), lat_w = align32(latent_w);
    const int32_t grid_h = (lat_h + 1) / 2, grid_w = (lat_w + 1) / 2;
    const size_t v_numel = static_cast<size_t>(24) * video_latent_t * lat_h * lat_w;
    const size_t mask_numel = static_cast<size_t>(video_latent_t) * lat_h * lat_w;
    const size_t grid_numel = static_cast<size_t>(video_latent_t) * grid_h * grid_w;
    const size_t row_numel = static_cast<size_t>(video_latent_t) * grid_h * grid_w;

    out_state.video_clean_latent.assign(v_numel, 0.0f);
    out_state.video_denoise_mask.assign(mask_numel, 1.0f);  // default: all generated
    out_state.video_token_grid_mask.assign(grid_numel, 1.0f);
    out_state.video_patch_row_mask.assign(row_numel, 1.0f);

    const size_t a_numel = static_cast<size_t>(32) * 2 * audio_latent_t;
    out_state.audio_clean_latent.assign(a_numel, 0.0f);
    out_state.audio_denoise_mask.assign(2 * audio_latent_t, 1.0f);
    out_state.audio_token_grid_mask.assign(2 * audio_latent_t, 1.0f);
    out_state.audio_row_mask.assign(2 * audio_latent_t, 1.0f);

    bool any_video = false, any_audio = false;
    // Each keyframe anchors its frame region (mask=0) in video/audio.
    for (const auto& kf : keyframes) {
        if (kf.has_video && !kf.video_latent.empty()) {
            any_video = true;
            // Anchor the guide frame: mask=0 at its resolved position (single frame).
            const int32_t t = kf.resolved_frame_index;
            if (t >= 0 && t < video_latent_t) {
                for (int32_t r = 0; r < lat_h; ++r)
                    for (int32_t c = 0; c < lat_w; ++c) {
                        const size_t idx = static_cast<size_t>(t) * lat_h * lat_w + r * lat_w + c;
                        out_state.video_denoise_mask[idx] = 0.0f;
                    }
                // token grid mask for that frame
                for (int32_t r = 0; r < grid_h; ++r)
                    for (int32_t c = 0; c < grid_w; ++c) {
                        const size_t idx = static_cast<size_t>(t) * grid_h * grid_w + r * grid_w + c;
                        out_state.video_token_grid_mask[idx] = 0.0f;
                    }
            }
        }
        if (kf.has_audio && !kf.audio_latent.empty()) any_audio = true;
    }
    out_state.has_masked_video = any_video;
    out_state.has_masked_audio = any_audio;
    // Clean latent copy from keyframes (first video keyframe as anchor content).
    for (const auto& kf : keyframes) {
        if (kf.has_video && !kf.video_latent.empty()) {
            out_state.video_clean_latent = kf.video_latent;
            break;
        }
    }
    for (const auto& kf : keyframes) {
        if (kf.has_audio && !kf.audio_latent.empty()) {
            out_state.audio_clean_latent = kf.audio_latent;
            break;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// SYCL kernels: device pointers only, <= 98,304 work-items per launch
// ---------------------------------------------------------------------------

[[sycl::reqd_sub_group_size(32)]]
void reinject_video_step_kernel(
    float* io_x, const float* clean, const float* mask,
    int32_t T, int32_t H, int32_t W, int32_t C,
    float sigma_v, float shift_v, const float* noise,
    nd_item<1> it) {
    const int64_t numel = static_cast<int64_t>(T) * H * W * C;
    for (int64_t g = static_cast<int64_t>(it.get_group(0)) * it.get_local_range(0) +
                     it.get_local_id(0);
         g < numel; g += static_cast<int64_t>(it.get_group_range(0)) * it.get_local_range(0)) {
        // mask index [1,1,T,H,W] broadcast over C
        const int64_t t = (g / (H * W)) % T;
        const int64_t m = mask ? mask[t] : 1.0f;
        if (m <= kMaskAnchorEps) {
            // anchored: clean latent (optionally noise-scheduled)
            float val = clean ? clean[g] : 0.0f;
            if (noise) {
                // simple flow: x = clean*(1-sigma) + noise*sigma (per ComfyUI inpaint)
                val = clean ? clean[g] * (1.0f - sigma_v) + noise[g] * sigma_v : 0.0f;
            }
            io_x[g] = val;
        }
        // else: keep model output (io_x unchanged)
    }
}

sycl::event launch_reinject_video_step_xpu(
    queue& q, float* io_video_x, const float* video_clean_latent,
    const float* video_denoise_mask, int32_t T, int32_t H, int32_t W,
    float sigma_v, float shift_v, const float* video_noise) {
    const int32_t C = 24;
    const int64_t numel = static_cast<int64_t>(T) * H * W * C;
    if (numel <= 0) return {};
    constexpr int32_t kThreads = 256;
    constexpr int32_t kMaxWG = 384;  // 98,304 cap
    const int32_t num_wg = std::min<int32_t>(kMaxWG, std::max<int32_t>(1, static_cast<int32_t>((numel + kThreads - 1) / kThreads)));
    range<1> gws(static_cast<size_t>(num_wg) * kThreads);
    range<1> lws(kThreads);
    return q.parallel_for(
        nd_range<1>(gws, lws),
        [=](nd_item<1> it) {
            reinject_video_step_kernel(io_video_x, video_clean_latent, video_denoise_mask,
                                       T, H, W, C, sigma_v, shift_v, video_noise, it);
        });
}

[[sycl::reqd_sub_group_size(32)]]
void reinject_audio_step_kernel(
    float* io_x, const float* clean, const float* mask,
    int32_t Ta, float sigma_a, float shift_a, const float* noise, nd_item<1> it) {
    const int64_t numel = static_cast<int64_t>(Ta) * 2 * 32;
    for (int64_t g = static_cast<int64_t>(it.get_group(0)) * it.get_local_range(0) +
                     it.get_local_id(0);
         g < numel; g += static_cast<int64_t>(it.get_group_range(0)) * it.get_local_range(0)) {
        const int64_t m = mask ? mask[g % (2 * Ta)] : 1.0f;  // [1,1,2,Ta]
        if (m <= kMaskAnchorEps) {
            float val = clean ? clean[g] : 0.0f;
            if (noise) val = clean ? clean[g] * (1.0f - sigma_a) + noise[g] * sigma_a : 0.0f;
            io_x[g] = val;
        }
    }
}

sycl::event launch_reinject_audio_step_xpu(
    queue& q, float* io_audio_x, const float* audio_clean_latent,
    const float* audio_denoise_mask, int32_t Ta, float sigma_a, float shift_a,
    const float* audio_noise) {
    const int64_t numel = static_cast<int64_t>(Ta) * 2 * 32;
    if (numel <= 0) return {};
    constexpr int32_t kThreads = 256;
    constexpr int32_t kMaxWG = 384;
    const int32_t num_wg = std::min<int32_t>(kMaxWG, std::max<int32_t>(1, static_cast<int32_t>((numel + kThreads - 1) / kThreads)));
    range<1> gws(static_cast<size_t>(num_wg) * kThreads);
    range<1> lws(kThreads);
    return q.parallel_for(
        nd_range<1>(gws, lws),
        [=](nd_item<1> it) {
            reinject_audio_step_kernel(io_audio_x, audio_clean_latent, audio_denoise_mask,
                                       Ta, sigma_a, shift_a, audio_noise, it);
        });
}

[[sycl::reqd_sub_group_size(32)]]
void mask_row_values_kernel(
    const float* mask, float* out, int32_t T, int32_t H, int32_t W,
    int32_t lat_h_pad, int32_t lat_w_pad, bool& out_all, nd_item<1> it) {
    const int32_t gh = (H + 1) / 2, gw = (W + 1) / 2;
    const int64_t numel = static_cast<int64_t>(T) * gh * gw;
    bool local_all = true;
    for (int64_t g = static_cast<int64_t>(it.get_group(0)) * it.get_local_range(0) +
                     it.get_local_id(0);
         g < numel; g += static_cast<int64_t>(it.get_group_range(0)) * it.get_local_range(0)) {
        const int32_t t = static_cast<int32_t>(g / (gh * gw));
        const int32_t rc = static_cast<int32_t>(g - t * gh * gw);
        const int32_t r = rc / gw, c = rc % gw;
        // 2x2 patch amax over [H,W] latent grid
        float amax = 0.0f;
        for (int32_t dr = 0; dr < 2; ++dr)
            for (int32_t dc = 0; dc < 2; ++dc) {
                const int32_t hr = r * 2 + dr, wc = c * 2 + dc;
                if (hr < H && wc < W) {
                    const float mv = mask[static_cast<size_t>(t) * H * W + hr * W + wc];
                    amax = fmaxf(amax, mv);
                }
            }
        float m = std::ceil(amax * 256.0f) / 256.0f;
        out[g] = m;
        if (m < 1.0f - kMaskAnchorEps) local_all = false;
    }
    // sub-group reduce local_all (AND)
    bool all = local_all;
    for (int32_t offset = 16; offset > 0; offset >>= 1)
        all = all && sycl::reduce_over_group(it.get_sub_group(), all, sycl::logical_and<bool>());
    if (it.get_local_id(0) == 0) out_all = all;
}

sycl::event launch_compute_mask_row_values_xpu(
    queue& q, const float* mask_thw, float* out_values,
    int32_t T, int32_t H, int32_t W, int32_t lat_h_pad, int32_t lat_w_pad,
    bool& out_all_rows_ge_one, std::string* err) {
    const int32_t gh = (H + 1) / 2, gw = (W + 1) / 2;
    const int64_t numel = static_cast<int64_t>(T) * gh * gw;
    if (numel <= 0) { out_all_rows_ge_one = true; return {}; }
    constexpr int32_t kThreads = 256;
    constexpr int32_t kMaxWG = 384;
    const int32_t num_wg = std::min<int32_t>(kMaxWG, std::max<int32_t>(1, static_cast<int32_t>((numel + kThreads - 1) / kThreads)));
    range<1> gws(static_cast<size_t>(num_wg) * kThreads);
    range<1> lws(kThreads);
    bool all = true;
    // Note: out_all is a host bool; kernel writing to it requires USM shared/host.
    // Prototype: run kernel, then reduce on host from a device flag. Simplify:
    // set out_all via a device bool copied back.
    bool* d_all = static_cast<bool*>(sycl::malloc_device(sizeof(bool), q));
    q.memcpy(d_all, &all, sizeof(bool));
    auto ev = q.parallel_for(
        nd_range<1>(gws, lws),
        [=](nd_item<1> it) {
            const int32_t gh = (H + 1) / 2, gw = (W + 1) / 2;
            const int64_t numel = static_cast<int64_t>(T) * gh * gw;
            bool local_all = true;
            for (int64_t g = static_cast<int64_t>(it.get_group(0)) * it.get_local_range(0) +
                         it.get_local_id(0);
                 g < numel; g += static_cast<int64_t>(it.get_group_range(0)) * it.get_local_range(0)) {
                const int32_t t = static_cast<int32_t>(g / (gh * gw));
                const int32_t rc = static_cast<int32_t>(g - t * gh * gw);
                const int32_t r = rc / gw, c = rc % gw;
                float amax = 0.0f;
                for (int32_t dr = 0; dr < 2; ++dr)
                    for (int32_t dc = 0; dc < 2; ++dc) {
                        const int32_t hr = r * 2 + dr, wc = c * 2 + dc;
                        if (hr < H && wc < W) {
                            amax = fmaxf(amax, mask_thw[static_cast<size_t>(t) * H * W + hr * W + wc]);
                        }
                    }
                out_values[g] = std::ceil(amax * 256.0f) / 256.0f;
                if (out_values[g] < 1.0f - kMaskAnchorEps) local_all = false;
            }
            bool all = local_all;
            for (int32_t off = 16; off > 0; off >>= 1)
                all = all && sycl::reduce_over_group(it.get_sub_group(), all, sycl::logical_and<bool>());
            if (it.get_local_id(0) == 0) d_all[0] = all;
        });
    q.memcpy(&out_all_rows_ge_one, d_all, sizeof(bool));
    sycl::free(d_all, q);
    return ev;
}

size_t reinject_workspace_bytes(int32_t T, int32_t H, int32_t W, int32_t C,
                                int32_t Ta, int32_t Ca) {
    const size_t v = static_cast<size_t>(T) * H * W * C * sizeof(float);
    const size_t m = static_cast<size_t>(T) * H * W * sizeof(float);
    const size_t a = static_cast<size_t>(Ta) * Ca * sizeof(float);
    const size_t am = static_cast<size_t>(Ta) * Ca * sizeof(float);
    return v + m + a + am + 32ull * 1024 * 1024;
}

}  // namespace xpu_addguide
