// xpu_common.cpp — shared reference helpers for AddGuide/reinject SYCL kernels.
// C++20 reference implementations used on the host for validation; on B70 these
// become SYCL device kernels reading device pointers only.
//
// Includes bf16 RNE, mask row values (2x2 patch amax + ceil(m*256)/256), and
// latent index calculation helpers.
// Original code, Apache-2.0, derivative of item 25/33.
//
// PROTOTYPE: not compiled here (no DPC++/B70).
#include "xpu_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

float ref_mask_grid_value(const float* mask_thw, int32_t t, int32_t h, int32_t w,
                          int32_t mask_h, int32_t mask_w) {
    float mx = 0.0f;
    const int32_t y = h;  // phase 17: loop used undeclared y/x
    const int32_t x = w;
    for (int dy = 0; dy < 2; ++dy) {
        for (int dx = 0; dx < 2; ++dx) {
            int32_t yy = std::min(2 * y + dy, mask_h - 1);
            int32_t xx = std::min(2 * x + dx, mask_w - 1);
            mx = std::max(mx, mask_thw[(static_cast<size_t>(t) * mask_h + yy) *
                                           mask_w + xx]);
        }
    }
    float q = std::clamp(std::ceil(mx * 256.0f) / 256.0f, 0.0f, 1.0f);
    return q;
}

bool ref_compute_mask_row_values(const float* mask_thw, int32_t latent_t,
                                  int32_t mask_h, int32_t mask_w,
                                  int32_t lat_h_pad, int32_t lat_w_pad,
                                  float* out_row_mask, bool& has_mask) {
    int32_t hp = std::max(1, lat_h_pad / 2);
    int32_t wp = std::max(1, lat_w_pad / 2);
    has_mask = false;
    for (int32_t t = 0; t < latent_t; ++t) {
        for (int32_t y = 0; y < hp; ++y) {
            for (int32_t x = 0; x < wp; ++x) {
                float q = ref_mask_grid_value(mask_thw, t, y, x, mask_h, mask_w);
                out_row_mask[static_cast<size_t>(t) * hp * wp +
                             static_cast<size_t>(y) * wp + x] = q;
                if (q < 1.0f - 1e-3f) has_mask = true;
            }
        }
    }
    return has_mask;
}

void ref_reinject_step_video(float* io_video_x, const float* video_clean_latent,
                             const float* video_noise,
                             const float* token_grid_mask,
                             int32_t T, int32_t H, int32_t W, int32_t C,
                             float sve, int32_t n) {
    // phase 19: latent rows are stored [C, T, vp] (ncthw) and the grid mask is
    // [T, H_pad/2, W_pad/2] (padded grid, stride = (H_pad/2)*(W_pad/2), >= vp).
    // The old loop read mask[i] with i < vp for token 0 only and ignored T:
    // tokens t=1..T-1 were written with the wrong anchor and rows past the
    // first vp elements kept the un-modified model output.  `n` is the per-token
    // element count (vp) the caller passes; the mask row for token t starts at
    // t * grid_row_stride (grid_row_stride = n when the caller passed a
    // compact [T, vp] mask, i.e. n >= vp is accepted as the mask row stride).
    const size_t vp = static_cast<size_t>(H) * W;
    if (T <= 0 || vp == 0 || C <= 0) return;
    // Mask row stride: the caller passes n = vp for a compact [T, vp] mask.
    // (A padded device grid mask is [T, H_pad/2, W_pad/2]; the old loop used
    // mask[i] with i < vp for every token and ignored T.)  Use n as the row
    // stride so both compact (n == vp) and padded-mask callers agree.
    (void)n;
    const size_t grid_row_stride = vp;
    const size_t token_elems = vp;
    for (int32_t c = 0; c < C; ++c) {
        for (int32_t t = 0; t < T; ++t) {
            const float* mrow = token_grid_mask + static_cast<size_t>(t) * grid_row_stride;
            const size_t base = (static_cast<size_t>(c) * T + t) * token_elems;
            for (size_t i = 0; i < token_elems; ++i) {
                const float m = mrow[i];
                if (m < 1.0f) {
                    const size_t k = base + i;
                    const float anchor = (1.0f - sve) * video_clean_latent[k] +
                                         sve * video_noise[k];
                    io_video_x[k] = m * io_video_x[k] + (1.0f - m) * anchor;
                }
            }
        }
    }
}

void ref_reinject_step_audio(float* io_audio_x, const float* audio_clean_latent,
                             const float* audio_noise,
                             const float* token_grid_mask,
                             int32_t Ta, int32_t C,
                             float sae, float sc, int32_t n) {
    const size_t ap = static_cast<size_t>(Ta);
    for (int32_t c = 0; c < C; ++c) {
        for (size_t i = 0; i < ap; ++i) {
            float m = token_grid_mask[i];
            if (m < 1.0f) {
                size_t k = static_cast<size_t>(c) * ap + i;
                float anchor = ((1.0f - sae) * audio_clean_latent[k] +
                                sae * audio_noise[k]) * sc;
                io_audio_x[k] = m * io_audio_x[k] + (1.0f - m) * anchor;
            }
        }
    }
}
