// convert_weights_main.cpp — safetensors → tiled/preswizzled device layout CLI.
//
// Usage: convert_weights <in.safetensors> <out.safetensors> [meta.json]
//                              [tile_m] [tile_k] [preswizzle 0|1]
//
// Original code, Apache-2.0.
#include "weight_converter.hpp"

#include <iostream>

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: convert_weights <in.safetensors> <out.safetensors>"
                  << " [meta.json] [tile_m] [tile_k] [preswizzle 0|1]\n";
        return 2;
    }
    xpu_missing::WeightConversionConfig cfg;
    cfg.input_safetensors = argv[1];
    cfg.output_safetensors = argv[2];
    if (argc > 3) cfg.output_meta_json = argv[3];
    if (argc > 4) cfg.tile_m = std::atoi(argv[4]);
    if (argc > 5) cfg.tile_k = std::atoi(argv[5]);
    if (argc > 6) cfg.preswizzle = (std::atoi(argv[6]) != 0);
    xpu_missing::WeightConverter conv;
    std::string err;
    if (!conv.convert(cfg, &err)) {
        std::cerr << "convert failed: " << err << "\n";
        return 1;
    }
    std::cout << "converted " << conv.last_result().tensors_converted
              << " tensors, " << conv.last_result().tiles_written
              << " tiles -> " << cfg.output_safetensors << "\n";
    std::cout << "meta written to " << cfg.output_meta_json << "\n";
    return 0;
}
