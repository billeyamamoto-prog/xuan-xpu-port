// xpu_common.hpp — shared reference helpers for AddGuide/reinject SYCL kernels.
// C++20 reference implementations used on the host for validation; on B70 these
// become SYCL device kernels reading device pointers only.
//
// Includes bf16 RNE, mask row values (2x2 patch amax + ceil(m*256)/256), and
// latent index calculation helpers.
// Original code, Apache-2.0, derivative of item 25/33.
//
// PROTOTYPE: not compiled here (no DPC++/B70).
#pragma once

#include "bf16_rne.hpp"

#include <cstdint>
#include <vector>

// ---------------------------------------------------------------------------
// Reference: 2x2 patch amax + ceil(m*256)/256 -> grid mask value [0,1].
// Mirrors ComfyUI model.py mask_row_values + xuan compute_h3_mask_row_values.
// ---------------------------------------------------------------------------
float ref_mask_grid_value(const float* mask_thw, int32_t t, int32_t h, int32_t w,
                          int32_t mask_h, int32_t mask_w);

// ---------------------------------------------------------------------------
// Reference: compute mask row values for sparse reinject.
//   out[t * hp * wp + y * wp + x] = grid_mask[t, y, x]
//   returns true if any row < mask_threshold (1 - 1e-3).
// ---------------------------------------------------------------------------
bool ref_compute_mask_row_values(const float* mask_thw, int32_t latent_t,
                                 int32_t mask_h, int32_t mask_w,
                                 int32_t lat_h_pad, int32_t lat_w_pad,
                                 float* out_row_mask, bool& has_mask);

// ---------------------------------------------------------------------------
// Reference: per-step reinject replace.
//   io_x[c, i] = m * io_x[c, i] + (1 - m) * anchor[c, i]
//   where anchor = (1 - sve) * clean + sve * noise (video)
//              = ((1 - sae) * clean + sae * noise) * sc (audio)
// ---------------------------------------------------------------------------
void ref_reinject_step_video(float* io_video_x, const float* video_clean_latent,
                             const float* video_noise,
                             const float* token_grid_mask,  // [T, H_pad/2, W_pad/2]
                             int32_t T, int32_t H, int32_t W, int32_t C,
                             float sve, int32_t n);

void ref_reinject_step_audio(float* io_audio_x, const float* audio_clean_latent,
                             const float* audio_noise,
                             const float* token_grid_mask,  // [2, Ta]
                             int32_t Ta, int32_t C,
                             float sae, float sc, int32_t n);

// ---------------------------------------------------------------------------
// Reference: latent linear index for [C, T, H, W] ncthw layout.
// ---------------------------------------------------------------------------
inline size_t latent_idx(int32_t c, int32_t t, int32_t h, int32_t w,
                         int32_t T, int32_t H, int32_t W) {
    return (static_cast<size_t>(c) * T + t) * static_cast<size_t>(H) * W +
           static_cast<size_t>(h) * W + w;
}
