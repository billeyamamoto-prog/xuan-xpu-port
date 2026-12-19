#pragma once

#include "app/h3_parity_cli_args.hpp"
#include "app/h3_tier1_parity_bridge.hpp"
#include "r9700/vmm_pool.hpp"

#include <cstdint>
#include <hip/hip_runtime.h>
#include <string>

namespace r9700::app {

// Shared GPU baseline, persistent streams & VMM stage lifecycle helpers implemented in h3_full_backend.cpp.
bool gpu_backend_ensure_baseline(std::string* err);
VmmPool& gpu_backend_vmm_pool();
hipStream_t gpu_backend_compute_stream();
hipStream_t gpu_backend_dma_stream_0();
hipStream_t gpu_backend_dma_stream_1();
uint64_t gpu_backend_read_vram_bytes();
int64_t gpu_backend_read_pf_count();
uint64_t gpu_backend_release_and_measure_delta_mib(const std::string& stage_code);

// Creates real R9700 GPU TwoPassBackendHooks (Stage A Qwen3-VL + CPU Audio/Video Ref Encoders ->
// Stage B1 DiT -> Stage C 3D 2x Upscaler -> Stage B2 1088p Turbo LoRA DiT -> Stage D VAE + MP4 Mux).
TwoPassBackendHooks make_gpu_parity_backend_hooks(Tier1BridgeResult* trace_sink = nullptr);

// Executes a validated FullModeExecutionPlan on the single R9700 GPU queue.
int execute_full_h3_parity_render(
    const FullModeExecutionPlan& plan,
    Tier1BridgeResult* out_result = nullptr,
    std::string* err = nullptr);

}  // namespace r9700::app
