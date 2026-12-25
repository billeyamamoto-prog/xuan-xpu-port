# Phase 88 patches — P87.1 one-line fix applied to the p88 tree

| file | md5 | what |
|---|---|---|
| `p88_p87.1_one_line.diff` | 963b2188cbb322f935c4d23fb9280b41 | the single-line diff applied to the p87-derived tree (`p11_run.py` 07ac259e… → a9289b8c…): `_on_chunk = _on_chunk_finalize` after `_orig_fsm_decode = _fsm.decode` in the `if _stream:` wrapper block |
| `p88_p11_stream_mux_patcher.py` | ed51763953eae8c58a66bf74be212336 | same file as `xpu/phase87/patches/p87_p11_stream_mux_patcher.py` (the P87.1-fixed NIMNIM literal patcher; kept here so `xpu/phase88/` is self-contained). On the p85 base (md5 3b70db94…) `--check` OK and apply → md5 `22ef3e8e5c5db1f5f378a48515d0e7a6` (no VENDOR line); the p88 tree runner is that + the P87_VENDOR line + P87.1 = `a9289b8cedf028956419b3f2d5db4818` |

The vendor snapshot hook (`p87_vendor_on_chunk_patcher.py` → patched `vae.py` md5 b30098d1…,
owner file untouched 46834758…) was unchanged from Phase 87; no new vendor edit was made in Phase 88.

On B70: `/tmp/xuan-xpu-p88/work/xpu/phase11/p11_run.py` md5 **a9289b8c…** (p87.1.orig 07ac259e…);
`/tmp/xuan-xpu-p88/vendor_snapshot/ComfyUI/comfy/ldm/minimax/vae.py` md5 **b30098d1…**.
