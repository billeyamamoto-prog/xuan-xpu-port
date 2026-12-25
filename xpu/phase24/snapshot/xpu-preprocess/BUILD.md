# Build — xpu-preprocess (host C++20 + Python 3, no GPU, no DPC++, no B70)

## 1. Build host C++ reference + test (compiles anywhere)

```bash
cmake -S xpu-preprocess -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release
ninja -C build -j$(nproc) xpu_preprocess_host xpu_preprocess_test
./build/xpu_preprocess_test
```

Or direct:

```bash
g++ -O2 -std=c++20 -I xpu-preprocess/include \
    xpu-preprocess/src/preprocess_xpu.cpp \
    xpu-preprocess/src/test_preprocess.cpp \
    -o xpu_preprocess_test
./xpu_preprocess_test
```

## 2. Run Python mirror

```bash
python3 xpu-preprocess/python/xpu_preprocess_pipeline.py
# (module is importable; see functions compute_ref_image_size, sample_ref_video,
# prep_audio_latent, parse_prompt_tags, resolve_multimodal_refs, build_packed_layout)
```

## 3. Compile status (honest)

Pure host C++20 + Python 3. No DPC++ compiler, no Arc B70, no GPU needed. Nothing is
"compiled on B70" — this module runs entirely on the host CPU and produces host buffers
(ref latents, position_ids, segments) that are handed to item 40 conditioning and item 25
AddGuide/multiref layout, then uploaded once via pinned staging (item 33 VMM pool).

## 4. Integration into xuan-XPU pipeline (items 25 + 33 + 40)

Per generation request:

```python
# 1. Preprocess ref media (host)
pic_sw, pic_sh = compute_ref_image_size(iw, ih, tw, th, "max")
vid_sample = sample_ref_video(raw_frames, target_frames)
aud_prep = prep_audio_latent(in_latent, in_t, target_t)

# 2. Resolve refs into presentation items + resolved blocks
pres, blks = resolve_multimodal_refs(tw, th, target_frames, "max",
                                     [RefImageSpec(...)],
                                     [RefVideoSpec(...)],
                                     [RefAudioSpec(...)], cfg)

# 3. Validate prompt tags align with ref counts
validate_prompt_tags(prompt, len(ref_images), len(ref_videos), len(ref_audios))

# 4. Build packed layout (position_ids + segments + img/audio update)
layout = build_packed_layout(text_len, blks, target_audio_t,
                             target_video_t, target_latent_h, target_latent_w, cfg)

# 5. Hand to item 40 conditioning (position_ids -> RoPE; segments -> refiner/patch mask)
#    and item 25 AddGuide/multiref (img_update/audio_update -> reinject mask).
#    Ref latents uploaded once via pinned staging to item 33 VMM pool.
```

Do not modify existing `xpu/` paths; this module's host buffers are handed to the pipeline
for single pinned H2D staging.
