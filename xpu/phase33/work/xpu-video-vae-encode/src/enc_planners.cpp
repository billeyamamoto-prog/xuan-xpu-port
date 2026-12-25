// enc_planners.cpp — pure-host tiling / temporal-chunk planners for the
// MiniMax-H3 video VAE encoder. Mirrors xuan's split_spatial_tiles() and the
// ComfyUI encode_temporal() chunk math (architecture facts; no ComfyUI code).
// Compiles with plain C++17, no GPU required.
#include "video_vae_encode_xpu.hpp"

#include <algorithm>
#include <numeric>

namespace xpu_vae {

TileAxisPlan plan_tile_axis(int32_t input_len, int32_t tile_size, int32_t tile_overlap_min,
                            int32_t vae_ratio) {
    TileAxisPlan p;
    if (input_len <= 0 || tile_size <= 0 || vae_ratio <= 0) return p;
    if (tile_size >= input_len) {
        p.starts = {0};
        p.lens = {input_len};
        p.overlaps.clear();
        return p;
    }
    int32_t n = (input_len + tile_size - 1) / tile_size;
    int32_t rem = 0;
    while (true) {
        p.overlaps.assign(static_cast<size_t>(n - 1), tile_overlap_min);
        rem = tile_size * n - (n - 1) * tile_overlap_min - input_len;
        if (rem < 0) {
            ++n;
            p.overlaps.clear();
        } else {
            break;
        }
    }
    const int32_t rem_units = rem / vae_ratio;
    for (int32_t i = 0; i < rem_units; ++i) {
        p.overlaps[static_cast<size_t>(i % (n - 1))] += vae_ratio;
    }
    p.starts.assign(1, 0);
    for (int32_t i = 0; i < n - 1; ++i) {
        p.starts.push_back(p.starts.back() + tile_size - p.overlaps[static_cast<size_t>(i)]);
    }
    p.lens.assign(static_cast<size_t>(n), tile_size);
    return p;
}

TileGridPlan plan_tile_grid(int32_t height, int32_t width, int32_t tile_size,
                            int32_t tile_overlap_min, int32_t vae_ratio) {
    TileGridPlan p;
    p.input_h = height;
    p.input_w = width;
    p.ratio = vae_ratio;
    p.latent_h = height / vae_ratio;
    p.latent_w = width / vae_ratio;
    p.tiled = (height > tile_size) || (width > tile_size);
    p.y_axis = plan_tile_axis(height, tile_size, tile_overlap_min, vae_ratio);
    p.x_axis = plan_tile_axis(width, tile_size, tile_overlap_min, vae_ratio);
    return p;
}

// Walk the temporal downsample chain: each level maps in_t -> ceil(in_t / stride_t)
// (front-pad k_t-1 zeros, kernel k_t, stride stride_t). tokens_per_chunk is the
// latent frames produced from one clip_length chunk.
TemporalChunkPlan plan_temporal_chunks(int32_t num_frames, int32_t clip_length, int32_t token_drop,
                                       const std::vector<int32_t>& time_down,
                                       const std::vector<int32_t>& downsample_kt, int32_t conv_kt) {
    TemporalChunkPlan p;
    p.num_frames = num_frames;
    p.clip_length = clip_length;
    p.token_drop = token_drop;
    if (num_frames <= 0 || clip_length <= 0) return p;

    int32_t temporal_ratio = 1;
    for (int32_t s : time_down) temporal_ratio *= std::max(1, s);
    p.temporal_downsample = temporal_ratio;

    // tokens from one full clip_length chunk (H3: ceil(17/4) = 5).
    p.tokens_per_chunk = (clip_length + temporal_ratio - 1) / temporal_ratio;

    p.num_chunks = (num_frames + clip_length - 1) / clip_length;
    p.raw_total_tokens = p.num_chunks * p.tokens_per_chunk;
    p.kept_tokens = p.raw_total_tokens - ((token_drop > 0) ? token_drop : 0);
    if (p.kept_tokens <= 0) p.kept_tokens = 1;

    p.chunk_start_frame.resize(static_cast<size_t>(p.num_chunks));
    p.chunk_valid_frames.resize(static_cast<size_t>(p.num_chunks));
    for (int32_t i = 0; i < p.num_chunks; ++i) {
        p.chunk_start_frame[static_cast<size_t>(i)] = i * clip_length;
        p.chunk_valid_frames[static_cast<size_t>(i)] =
            std::min(clip_length, num_frames - i * clip_length);
    }
    return p;
}

}  // namespace xpu_vae
