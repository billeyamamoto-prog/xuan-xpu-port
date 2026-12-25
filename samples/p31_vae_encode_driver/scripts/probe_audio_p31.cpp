#include "xpu_audio_vae_encode_xpu.hpp"
#include <cstdio>
#include <string>
int main() {
    xpu_audio_vae_encode::AudioVaeEncoderXpu e;
    std::string err;
    bool ok = e.probe_lineage("/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/vae/minimax_h3_audio_vae_fp32.safetensors", &err);
    std::printf("probe_lineage=%d err=%s\n", (int)ok, err.c_str());
    if (ok) { auto& L = e.layout(); std::printf("blocks=%d dmodel=%d latent=%d C=%d hop=%d nq=%d cs=%d cd=%d wbytes=%zu\n", L.num_blocks, L.d_model_init, L.latent_dim, L.latent_channels, L.hop_length, L.num_quantizers, L.codebook_size, L.codebook_dim, e.required_weight_bytes());
      auto b = e.encode_lineage_workspace_bounds(1,2,1600);
      std::printf("ws(1,2,1600): total=%zu act=%zu\n", b.total_bytes, b.activation_bytes);
      auto b2 = e.encode_lineage_workspace_bounds(1,2,99200);
      std::printf("ws(1,2,99200): total=%zu act=%zu\n", b2.total_bytes, b2.activation_bytes);
    }
    return 0;
}
