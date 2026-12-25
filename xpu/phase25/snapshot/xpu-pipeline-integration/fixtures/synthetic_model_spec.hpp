// fixtures/synthetic_model_spec.hpp — synthetic model spec for host-only pipeline
// integration testing. No real weights; used to exercise configure → prepare →
// run → release without a GPU or private data.
//
// Original code, Apache-2.0.
#pragma once

#include "pipeline_integration.hpp"

namespace xpu_pipeline_integration {

inline SyntheticModelSpec make_synthetic_spec(
    int32_t width = 1344, int32_t height = 768, int32_t length = 124,
    int32_t steps = 8, bool two_pass = false,
    const std::string& prompt = "a synthetic test video",
    const std::string& out_path = "/tmp/xpu_pipeline_test_out.mp4") {
    SyntheticModelSpec spec;
    spec.width = width;
    spec.height = height;
    spec.length = length;
    spec.steps = steps;
    spec.denoise = 1.0f;
    spec.cfg = 1.0f;
    spec.shift_v = 12.0f;
    spec.shift_a = 3.0f;
    spec.dense_steps = 4;
    spec.spark_topk = 0.20f;
    spec.lock_audio = false;
    spec.two_pass = two_pass;
    spec.use_fusion = true;
    spec.use_longctx = true;
    spec.allow_fallback = false;
    spec.out_path = out_path;
    spec.vram_budget_mib = 32768;
    // Tokenizer files: caller must provide public vocab.json + merges.txt paths.
    spec.tokenizer_vocab_json = "";
    spec.tokenizer_merges_txt = "";
    spec.prompt = prompt;
    return spec;
}

}  // namespace xpu_pipeline_integration
