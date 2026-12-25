// weight_converter.hpp — safetensors → tiled/preswizzled device layout (pure host C++20).
//
// Converts xuan / ComfyUI safetensors checkpoints into tiled layouts that the
// XPU runtime can mmap / stage directly:
//   * INT8 ConvRot (DiT / TE): w_rowmajor [N,K] int8 -> tiled
//     [n_tiles, k_tiles, 128, 64] bf16 storage, keep weight_scale [N] f32 +
//     comfy_quant JSON. Optional preswizzle (XOR LDS bank relief).
//   * TE INT8: same tiling.
//   * VAE conv1d/conv_transpose1d/linear: fp32 -> bf16 (optional).
//
// Writes output.safetensors (tiled tensors) + meta.json (layout parameters:
// tile size, preswizzle flag, per-tensor scale). Includes round-trip
// verification (inverse tile/preswizzle vs original).
//
// Original code, Apache-2.0. Compiles with any C++20 compiler; no GPU required.
#pragma once

#include <cstdint>
#include <cstddef>
#include <string>
#include <unordered_map>
#include <vector>

namespace xpu_missing {

struct WeightConversionConfig {
    std::string input_safetensors;   // source (xuan / ComfyUI format)
    std::string output_safetensors;  // target (tiled layout)
    std::string output_meta_json;    // layout metadata
    bool tile_weights = true;        // enable 128x64 tiling
    bool preswizzle = true;          // enable LDS bank-relief swizzle
    int32_t tile_m = 128;
    int32_t tile_k = 64;
    bool convert_int8_convrot = true;   // DiT / TE int8 convrot weights
    bool convert_te_int8 = true;        // Qwen3-VL TE int8 weights
    bool convert_vae_bf16 = false;      // VAE fp32 -> bf16 (optional)
};

struct ConvertResult {
    int64_t tensors_converted = 0;
    int64_t tiles_written = 0;
    std::string error;
    bool ok = false;
};

// Safetensors tensor descriptor (phase 16: moved out of the private section of
// WeightConverter so the reader/parser helpers in the anonymous namespace in
// weight_converter.cpp can name it unqualified).
struct STensor {
    int dt = -1;            // 0=F32,1=F16,2=BF16,4=I8,5=U8
    std::vector<int64_t> shape;
    const uint8_t* data = nullptr;  // points into mmap buffer (reader)
    size_t nbytes = 0;
    std::vector<uint8_t> owned;   // owned copy (writer / converted)
};

class WeightConverter {
public:
    WeightConverter() = default;
    ~WeightConverter() = default;
    WeightConverter(const WeightConverter&) = delete;
    WeightConverter& operator=(const WeightConverter&) = delete;

    // Convert a safetensors checkpoint to tiled layout.
    bool convert(const WeightConversionConfig& cfg, std::string* err = nullptr);

    // Round-trip verification: inverse tile/preswizzle of `converted` vs
    // `original`, report max abs diff per tensor.
    bool verify_roundtrip(const std::string& original,
                          const std::string& converted,
                          std::string* err = nullptr);

    const ConvertResult& last_result() const noexcept { return result_; }

private:
    // ---- safetensors minimal reader/writer (host, pure C++) ----

    bool read_safetensors(const std::string& path,
                          std::unordered_map<std::string, STensor>& tensors,
                          std::vector<std::pair<std::string, std::string>>& metadata,
                          std::string* err);
    bool write_safetensors(const std::string& path,
                           const std::vector<std::pair<std::string, STensor>>& tensors,
                           const std::vector<std::pair<std::string, std::string>>& metadata,
                           std::string* err);

    // ---- tiling / preswizzle ----------
    bool tile_int8_convrot(const STensor& in,
                           const std::vector<float>& w_scale,
                           const WeightConversionConfig& cfg,
                           STensor& out_tiled,
                           STensor& out_scale,
                           std::string* err);
    bool preswizzle_tile(const STensor& tiled,
                         int32_t tile_m, int32_t tile_k,
                         STensor& out,
                         std::string* err);
    bool inverse_tile(const STensor& tiled,
                      int32_t N, int32_t K,
                      int32_t tile_m, int32_t tile_k,
                      bool preswizzled,
                      std::vector<int8_t>& out_rowmajor,
                      std::string* err);

    ConvertResult result_;
};

// Convenience command-line helper
bool convert_weights_main(int argc, char** argv, std::string* err = nullptr);

}  // namespace xpu_missing
