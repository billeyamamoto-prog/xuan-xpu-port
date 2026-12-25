p = "/tmp/xuan-xpu-p80/src/p10_long_dit.cpp"
s = open(p).read()
old = """        const xpu_dit_perf_opt::DitLayerWeights dlw = p10_layer_weights_view(bw);
        bool mlp_ok = true;
        for (int64_t r0 = 0; r0 < S && mlp_ok; r0 += R) {
            const int64_t rows = std::min(R, S - r0);
            xpu_dit_perf_opt::FusedMlpResult mlpr;
            if (!xpu_dit_perf_opt::launch_fused_mlp_swiglu(
                    q, w.x + r0 * HIDDEN, dlw, shift_mlp, scale_mlp, w.mod_row,
                    w.delta, (int32_t)rows, (int32_t)r0, fcfg, &mlpr)) {
                std::fprintf(stderr, "[p10] fused MLP failed: %s\\n", mlpr.err.c_str());
                mlp_ok = false; g_fused_state_ok = false; g_fused_abort = true;
            }
        }
        if (!mlp_ok) { tm->mlp_ms += now_ms() - t2; return; }
        bool use_fused_delta = true;
        if (getenv("P10_FUSED_PARITY_GATE") && atoi(getenv("P10_FUSED_PARITY_GATE")) != 0 && dbg_layer < 0) {
            // parity gate: validated dense MLP delta into a scratch buffer and
            // relL2-compare with the fused delta (both [S,hidden] bf16); p73
            // harness tolerance relL2 <= 3e-3 (fused MLP is not bit-identical
            // to dense: compact prologue rounding; measured ~1.15e-4 level).
            bf16* dd = dmalloc<bf16>(q, (size_t)S * HIDDEN);
            if (dd) {
                p10_dense_mlp_pass(bw, w, q, dd);
                const P10Cmp cm = p10_buf_relL2(q, w.delta, dd, (size_t)S * HIDDEN, 1);
                const bool pok = (cm.relL2 <= 3e-3 && cm.nonfinite_a == 0 && cm.nonfinite_b == 0);
                std::fprintf(stderr, "[p10][fused-mlp-gate] %s delta_relL2=%.6e delta_maxabs=%.6e mismatch=%lld n=%lld nonfinite fused=%lld dense=%lld\\n",
                             pok ? "PASS" : "FAIL", cm.relL2, cm.maxabs, (long long)cm.mismatch, (long long)(S * HIDDEN),
                             (long long)cm.nonfinite_a, (long long)cm.nonfinite_b);
                if (!pok) {
                    // use the validated dense delta for the residual (dd) and
                    // disable the fused MLP toggle for the rest of the process.
                    use_fused_delta = false; g_fused_state_ok = false;
                    for (int64_t r0 = 0; r0 < S; r0 += R) {
                        const int64_t rows = std::min(R, S - r0);
                        gated_residual_p5(dd + r0 * HIDDEN, gate_mlp, w.mod_row + r0, w.x + r0 * HIDDEN, rows, HIDDEN, q);
                    }
                    q.wait();
                }
                sycl::free(dd, q);
            }
        }
        if (use_fused_delta) {
            for (int64_t r0 = 0; r0 < S; r0 += R) {
                const int64_t rows = std::min(R, S - r0);
                gated_residual_p5(w.delta + r0 * HIDDEN, gate_mlp, w.mod_row + r0, w.x + r0 * HIDDEN, rows, HIDDEN, q);
            }
            q.wait();
        }
"""
new = """        const xpu_dit_perf_opt::DitLayerWeights dlw = p10_layer_weights_view(bw);
        bool mlp_ok = true;
        // PHASE80 FIX (workspace-bounds / chunk-ownership): w.delta is a [R,hidden]
        // per-chunk buffer (p10_ws_alloc: R * HIDDEN * 2 bytes), and the fused
        // wrapper writes its PURE delta into delta_out[0..rows) for the chunk it
        // is given (row_offset only steers the mod_row lookup).  The Phase-76
        // integration applied gated_residual_p5(w.delta + r0*HIDDEN, ...) after
        // the chunk loop, i.e. it read past the [R,hidden] allocation for every
        // chunk r0 > 0 and mis-mapped the chunk-0 residual to the last chunk
        // delta (only visible at full shape: the tiny gate had S == R == 128).
        // Fix: apply the validated gated_residual_p5 to THIS chunk's delta
        // immediately after the wrapper returns, exactly like the validated
        // dense MLP sequence (fc2 GEMM -> gated_residual_p5 per chunk), i.e.
        // the same semantics as the default-off path.
        const bool gate_on = getenv("P10_FUSED_PARITY_GATE") && atoi(getenv("P10_FUSED_PARITY_GATE")) != 0 && dbg_layer < 0;
        bf16* dd = nullptr;
        if (gate_on) {
            // parity gate: validated dense MLP delta for all S rows into a
            // scratch buffer (dd [S,hidden]); compared per chunk below against
            // the fused chunk delta (w.delta [rows,hidden]); p73 harness
            // tolerance relL2 <= 3e-3 (fused MLP is not bit-identical to dense:
            // compact prologue rounding; measured ~1.15e-4 level).
            dd = dmalloc<bf16>(q, (size_t)S * HIDDEN);
            if (dd) p10_dense_mlp_pass(bw, w, q, dd);
        }
        for (int64_t r0 = 0; r0 < S && mlp_ok; r0 += R) {
            const int64_t rows = std::min(R, S - r0);
            xpu_dit_perf_opt::FusedMlpResult mlpr;
            if (!xpu_dit_perf_opt::launch_fused_mlp_swiglu(
                    q, w.x + r0 * HIDDEN, dlw, shift_mlp, scale_mlp, w.mod_row,
                    w.delta, (int32_t)rows, (int32_t)r0, fcfg, &mlpr)) {
                std::fprintf(stderr, "[p10] fused MLP failed: %s\\n", mlpr.err.c_str());
                mlp_ok = false; g_fused_state_ok = false; g_fused_abort = true;
                break;
            }
            const bf16* dsrc = w.delta;   // [rows, hidden] fused PURE delta for this chunk
            if (gate_on && dd) {
                const P10Cmp cm = p10_buf_relL2(q, w.delta, dd + r0 * HIDDEN, (size_t)rows * HIDDEN, 1);
                const bool pok = (cm.relL2 <= 3e-3 && cm.nonfinite_a == 0 && cm.nonfinite_b == 0);
                std::fprintf(stderr, "[p10][fused-mlp-gate] %s delta_relL2=%.6e delta_maxabs=%.6e mismatch=%lld n=%lld nonfinite fused=%lld dense=%lld chunk_rows=%lld..%lld\\n",
                             pok ? "PASS" : "FAIL", cm.relL2, cm.maxabs, (long long)cm.mismatch, (long long)(rows * HIDDEN),
                             (long long)cm.nonfinite_a, (long long)cm.nonfinite_b, (long long)r0, (long long)(r0 + rows));
                if (!pok) { dsrc = dd + r0 * HIDDEN; g_fused_state_ok = false; }
            }
            gated_residual_p5(dsrc, gate_mlp, w.mod_row + r0, w.x + r0 * HIDDEN, rows, HIDDEN, q);
        }
        q.wait();
        if (dd) sycl::free(dd, q);
        if (!mlp_ok) { tm->mlp_ms += now_ms() - t2; return; }
"""
assert old in s, "old block not found"
s = s.replace(old, new)
open(p, "w").write(s)
print("patched OK")
