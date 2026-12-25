// p47_plan_probe.cpp — CPU-only plan measurement (host mmap probe, no GPU).
#include "qwen3vl_encoder_xpu.hpp"
#include "xpu_av_vd_xpu.hpp"
#include "video_vae_encode_xpu.hpp"
#include <cstdio>
#include <string>
int main() {
    const std::string M = "/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/";
    std::string err;
    {
        xpu_qwen3vl::Qwen3VLEncoderXpu te;
        bool ok = te.open_and_probe(M + "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors", &err);
        std::printf("TE probe=%d err=%s hidden=%d layers=%d\n", (int)ok, err.c_str(), te.config().hidden_size, te.config().num_hidden_layers);
        for (int S : {8, 16, 32, 64, 128, 256, 6144}) {
            te.set_max_seq_len(S);
            std::printf("  TE plan(S=%d) = %zu bytes = %.3f GiB\n", S, te.plan_device_bytes(S), te.plan_device_bytes(S)/1073741824.0);
        }
    }
    {
        xpu_av_vd::AudioVaeXpu a;
        bool ok = a.probe(M + "vae/minimax_h3_audio_vae_fp32.safetensors", &err);
        std::printf("audio VAE probe=%d err=%s\n", (int)ok, err.c_str());
        std::printf("  audio weight_bytes=%zu  plan(1,2,T=2)=%zu ws=%zu\n", a.weight_bytes(), a.plan_device_bytes(1,2,2), a.plan_workspace_bytes(1,2,2));
        std::printf("  audio plan(1,2,T=2) = %.3f GiB\n", a.plan_device_bytes(1,2,2)/1073741824.0);
    }
    {
        xpu_av_vd::VideoVaeDecoderXpu vd;
        bool ok = vd.probe(M + "vae/minimax_h3_video_vae_fp16.safetensors", &err);
        std::printf("video decoder probe=%d err=%s\n", (int)ok, err.c_str());
        std::printf("  vdec weight_bytes=%zu\n", vd.weight_bytes());
        for (int t : {1, 2}) std::printf("  vdec plan(t=%d,h=4,w=4)=%zu (%.3f GiB) ws=%zu frames=%d\n", t, vd.plan_device_bytes(1,7,4,4), vd.plan_device_bytes(1,7,4,4)/1073741824.0, vd.plan_workspace_bytes(t,4,4), vd.decode_output_frames(t));
    }
    {
        xpu_vae::VideoVaeEncoderXpu ve;
        bool ok = ve.load(M + "vae/minimax_h3_video_vae_int8_convrot.safetensors", &err);
        std::printf("video encoder probe=%d err=%s plan(8,4,4)=%zu (%.3f GiB)\n", (int)ok, err.c_str(), ve.plan_memory_bytes(8,4,4), ve.plan_memory_bytes(8,4,4)/1073741824.0);
    }
    return 0;
}
