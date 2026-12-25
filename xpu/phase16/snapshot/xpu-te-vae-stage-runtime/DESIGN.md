# DESIGN — xuan-XPU TE / VAE stage() Host Runtime Completion

Intel Arc Pro B70 (oneAPI DPC++ 2026.2 / oneDNN 2026.1 / SYCL) host runtime
completion for three existing xuan-XPU standalone modules:

- **Qwen3-VL Text Encoder** (item 23, `xpu-qwen3vl-encoder`): `stage()` + `encode()`
- **Video VAE Encoder** (item 17, `xpu-video-vae-encode`): `stage()` + `encode_fcn3d_direct_f32()` / `encode_video_f32()`
- **Audio VAE + Video VAE Decoder** (item 27, `xpu-av-vd`): `stage()` + `decode()` / `decode_chunk()`

Each module's `stage()` is currently a compile-checked skeleton that only sets
`staged_ = true` without sub-allocating the caller-provided device buffer or
issuing pinned-staging H2D weight copies. This item completes those `stage()`
implementations plus the host-side runtime (sub-allocator, pinned staging,
workspace layout, shape/format validation, error returns).

Original code, Apache-2.0, derivative of xuan's TE/VAE codec designs and
ComfyUI semantics. Public information only.

PROTOTYPE: no DPC++ compiler / Arc B70 here, so NOT compiled. Host C++20 +
SYCL headers compile standalone; SYCL device kernel bodies already exist in the
existing per-module `src/sycl_kernels.cpp` files (correctness-first scalar SYCL,
to be replaced with XMX joint_matrix / oneDNN on B70). Label: "not compiled
here".

Safety rules honoured: kernels see device pointers only; weights copied once via
pinned staging H2D; workspace allocated via `plan_device_bytes()`; no weight
overcommit; single kernel launch ≤ 98,304 work-items (enforced by existing
`for_each_1d` batching); independent module (`xpu-te-vae-stage-runtime/` only);
existing `xpu/` paths untouched.

---

## 1. Module Architecture

Three module classes, each with its own namespace and `stage()` method:

| Module | Namespace | Class | Files (existing) |
|--------|-----------|-------|------------------|
| Qwen3-VL TE | `xpu_qwen3vl` | `Qwen3VLEncoderXpu` | `xpu-qwen3vl-encoder/` |
| Video VAE Encoder | `xpu_vae` | `VideoVaeEncoderXpu` | `xpu-video-vae-encode/` |
| Audio VAE | `xpu_av_vd` | `AudioVaeXpu` | `xpu-av-vd/` |
| Video VAE Decoder | `xpu_av_vd` | `VideoVaeDecoderXpu` | `xpu-av-vd/` |

Each module's `stage(queue&, void* device_buffer, size_t device_bytes, err)`:
1. Validates `probed_ == true` and buffer size ≥ `plan_device_bytes()`
2. Sub-allocates `device_buffer` into per-tensor device views (weights + activations)
3. Allocates pinned staging buffer (one max weight tensor)
4. Issues one `q.memcpy` per weight tensor from host → device (single device copy)
5. Sets `staged_ = true`

Each module's `encode()` / `decode()`:
- Uses the pre-staged device weight views + activation workspace
- Launches SYCL kernels via existing `sycl_kernels.*` functions
- Chunks work-items to ≤ 98,304 per launch (existing `for_each_1d`)
- Returns results via host-accessible buffers (D2H copy at end)

---

## 2. stage() Implementation — Sub-allocator Design

The `device_buffer` passed to `stage()` is a single contiguous device allocation
from the caller's VMM pool. `stage()` sub-allocates it in this order:

```
device_buffer layout:
  [0, weights_bytes)          : all weight tensors (bf16/int8/f32, device)
  [weights_bytes, act_bytes)  : activation workspace (fp32/bf16/int8, device)
  [act_bytes, act_bytes + pinned_bytes] : pinned staging host buffer (H2D)
```

Sub-allocation is 256-byte aligned. After all weights are staged, the remaining
space is available for activation buffers used during `encode()`/`decode()`.

Weight staging:
1. `malloc_host(pinned_bytes, q)` — one pinned host buffer
2. For each weight tensor: `memcpy(pinned_staging, host_ptr, nbytes)`, then
   `memcpy(dev_ptr, pinned_staging, nbytes)` — single H2D per tensor
3. `q.wait()` — ensure all copies complete before returning

---

## 3. Per-Module stage() Details

### Qwen3VLEncoderXpu::stage()
Weights (device, in order):
1. `embed_tokens` [vocab_size, hidden_size] bf16
2. Per layer (num_hidden_layers):
   - norm weights [hidden] bf16 (input_ln, post_attn_ln, q_norm, k_norm)
   - q_proj/k_proj/v_proj/o_proj: qweight int8 [N,K] + w_scale f32 [N]
   - gate_proj/up_proj/down_proj: qweight int8 [N,K] + w_scale f32 [N]

Activations (device, reused across layers):
- `hidden_f32` [max_seq, hidden] fp32
- `norm_buf` [max_seq, hidden] bf16
- `quant_a` [pad(S,128), max(K)] int8 + `quant_scale` [pad(S,128)] f32
- `q` [max_seq, q_dim] bf16, `k` [max_seq, kv_dim] bf16, `v` [max_seq, kv_dim] bf16
- `attn_out` [max_seq, q_dim] bf16, `proj_out` [max_seq, hidden] bf16
- `mlp_gate` [max_seq, intermediate] bf16, `mlp_up` [max_seq, intermediate] bf16
- `mlp_act` [max_seq, intermediate] bf16
- `token_ids` [max_seq] int32, `pos_ids_3xs` [3, max_seq] int64
- `rope_cos` [max_seq, head_dim/2] f32, `rope_sin` [max_seq, head_dim/2] f32
- `attn_workspace` 32 MiB

### VideoVaeEncoderXpu::stage()
Weights (device, in order):
- `encoder.conv_in.weight/bias`, per-level blocks conv1/conv2/nin_shortcut, norms
- `encoder.norm_out.weight/bias`, `encoder.conv_out.weight/bias`
- `quant_conv.weight/bias` (optional)
- `latents_mean` [z_channels] f32, `latents_std` [z_channels] f32

Activations: input tile, per-block activation buffers, moments tile.

### AudioVaeXpu::stage() / VideoVaeDecoderXpu::stage()
Similar pattern: stage all conv1d/conv_transpose1d weights + biases, set up
activation workspace for decode.

---

## 4. Error Handling

Each `stage()` returns `bool` with `std::string* err`:
- `not probed` — `open_and_probe()` not called first
- `device buffer too small` — `device_bytes < plan_device_bytes()`
- `null device buffer` — null pointer
- `malloc_device failed` / `malloc_host failed` — allocation failure
- `q.memcpy failed` — H2D copy failure (checked via `q.wait()`)

`encode()`/`decode()` return `bool` with `err`:
- `not staged` — `stage()` not called
- `device weights not bound` — sub-allocator not run
- invalid shape/dtype errors

---

## 5. Memory Model

| Component | Bytes | Notes |
|-----------|-------|-------|
| Weights | sum of all tensor nbytes | Single device copy, staged once |
| Activations | plan_device_bytes() - weights | Reused across layers/steps |
| Pinned staging | max single tensor size | One buffer, reused per tensor |
| Total | ≤ plan_device_bytes() | Checked against VRAM budget |

No per-step weight re-upload. No overcommit: `plan_device_bytes()` reports worst-case
before allocation; caller must provide buffer ≥ that size.

---

## 6. Fast-path Roadmap

After numeric green, replace scalar SYCL inner loops:
- int8 ConvRot linear → oneDNN `matmul` (u8/s8) or ESIMD/joint_matrix
- GQA attention → ESIMD block flash attention with KV cache
- 3D conv → oneDNN `dnnl::convolution_forward`
API unchanged; kernels live in existing `src/sycl_kernels.*`.

---

## 7. Deliverables

1. `DESIGN.md` (this file)
2. `include/stage_runtime.hpp` — unified public API for all three module stage() completions
3. `include/qwen3vl_stage.hpp`, `include/video_vae_stage.hpp`, `include/av_vd_stage.hpp` — module-specific headers
4. `include/sycl_kernels_decls.hpp` — kernel declarations (from existing sycl_kernels.hpp)
5. `src/stage_runtime.cpp` — complete stage() implementations (sub-allocator + pinned staging + q.memcpy)
6. `src/qwen3vl_stage.cpp`, `src/video_vae_stage.cpp`, `src/av_vd_stage.cpp` — module-specific stage logic
7. `src/sycl_kernels.cpp` — kernel bodies (copied from existing, correctness-first)
8. `tests/test_stage_runtime.cpp` — host unit test driver
9. `CMakeLists.txt` / `BUILD.md` / `BENCHMARK.md`
