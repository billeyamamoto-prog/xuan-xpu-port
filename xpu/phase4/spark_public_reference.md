# Spark-H3 public reference notes (from coordinator message, 2026-12-21)
- Official Spark-H3: https://github.com/zechengtang/Spark-H3 (Apache-2.0); arXiv:2611.24256 "Spark-H3: Adaptive Block Sparse Attention for Video Diffusion Models"
  - Spark-Attn = Spark-Reblock + Spark-Reweight; 10% exact-block density -> 2.49x DiT speedup / 24.81 dB PSNR; 20% density -> 26.76 dB / 2.26x
  - Repo has CUDA/CuTe kernels (SM80/86/89/90/100/120) and Triton kernels; README says Spark requires CUDA and Triton; ComfyUI 0.48 has native spark-attn node (Kijai PR)
- Non-NVIDIA prior art: https://github.com/Huage001/Ascend-H3 — MiniMax-H3 on Ascend 910B3 incl. Spark-H3 attention (custom AscendC spark_joint_v4) + vLLM-Omni, 40/40 INT8 E2E cells; license PolyForm Noncommercial 1.0.0 (non-commercial; reference only, do not copy code)
- Intel XPU status: no Spark-H3/Spark-Attn Intel XPU/SYCL implementation found on GitHub; B70 venv has triton-xpu 3.7.0; omni_xpu_kernel has only dense SDP kernels (no spark strings)
- xuan src/kernels/attn_spark_wmma.hip is a fixed 64-token-block Spark/Sol variant (block mean proxy scores, top-k + local/diagonal/sink, pooled tail, exact attention) — need to verify differences vs official Spark-H3 Reblock/Reweight
- Recommendation: priority stays fast dense attention → single block working; if trying Spark, first evaluate triton-xpu 3.7.0 or implement xuan's block-sparse semantics in SYCL; do not let Spark block end-to-end video
