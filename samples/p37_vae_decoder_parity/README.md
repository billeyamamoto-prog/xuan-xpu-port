# samples/p37_vae_decoder_parity — Phase 37: video/audio VAE decoder fast-path gold parity (item 116)

Method and numbers: `XPU_PORT_PHASE37.md`.  Code: `xpu/phase37/`.

| path | content |
|---|---|
| `scripts/p37_vd_gold.cpp` | GPU driver: video tile_raw/tile_final/full, audio decode (base/fast), `P37_REPEAT` warm timing |
| `scripts/p37_make_inputs.py` | deterministic inputs (Phase 15 torch.randn seed 1; sin legacy; LCG synth legacy) |
| `scripts/p37_compare.py` | relL2/maxabs/meanabs/cos/finite metrics for raw tensor files |
| `scripts/p37_op_check_s5.cpp` | stride-2/stride-5 conv_transpose1d bridge vs scalar isolated check (bf16-level) |
| `scripts/b70_p37_build.sh` | B70 icpx build (p37_vd_gold, smoke_audio_fastpath, smoke_vd_real) |
| `scripts/b70_p37_run_audio.sh`, `b70_p37_gold_audio.sh` | audio decode run / audio gold generation |
| `scripts/run_gated_p37.sh` | gated wrapper (pre/post xpu-smi, dmesg reset/oops, zombie, healthy; rc 99/98 stop) |
| `logs/b70/` | all gated runs pre/output/post, vrammon_39f_{base,fast}.txt, op check, audio wraps |
| `results/parity_matrix.json` | machine-readable parity matrix (video 7, audio 4 cases) |

B70 `/tmp/xuan-xpu-p37` is kept for verification (gold 39f 176 MB, 5f 22 MB, tile gold 2x22 MB, ...);
cleanup: `ssh b70 'rm -rf /tmp/xuan-xpu-p37'`.
