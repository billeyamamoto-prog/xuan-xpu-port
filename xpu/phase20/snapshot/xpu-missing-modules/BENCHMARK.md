# Benchmark / verification plan — missing modules

Run on any host with a C++20 compiler (no GPU/B70 needed).

## Tokenizer
- Load public Qwen vocab.json + merges.txt.
- Encode a known prompt; compare token ids against the `tokenizers` library
  (Python `tokenizers.Tokenizer.from_file(vocab, merges)`) — must be exact
  match (relL2 = 0).
- Decode round-trip: encode then decode should reproduce the input (modulo
  whitespace normalization).

## Sampler scheduler
- `build_simple_sigmas(steps=20, denoise=1.0, shift_v=12.0)` must match xuan
  `h3_sampler.cpp` output exactly (relL2 = 0).
- `time_shift_sigma` must match ComfyUI `time_shift_sigma` on known sigmas.
- Full `sample()` Euler loop with a trivial step_fn (v_pred = const) must
  reproduce the analytic recurrence x_next = x + dt*v.
- lock_audio=True: audio_out must be bit-identical to audio_init.

## Muxer
- Synthesize RGB gradient video (T=8, H=64, W=64) + sine-wave audio (sr=32000,
  440 Hz, 2 ch, 1 s).
- `muxer.mux(...)` -> MP4; run `ffprobe` on output: must have exactly one
  video stream (h264) and one audio stream (aac), duration ≈ 1 s / 24 fps.

## Weight conversion
- Convert a small safetensors (e.g. a 2x3 int8 ConvRot weight + scale) with
  tile_m=2, tile_k=2, preswizzle=1.
- `verify_roundtrip(original, converted)` must return true (max abs diff = 0).
- meta.json must contain tile_m, tile_k, preswizzle, tensors_converted.
- Converted file must be loadable by the safetensors reader and the tiled
  layout must match the documented [n_tiles, k_tiles, tile_m, tile_k] shape.

## Acceptance
All four modules pass their verification tests on the host before any B70
deployment.
