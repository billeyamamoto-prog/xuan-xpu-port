#include "r9700/paths.hpp"
#include "codecs/image_vae/h3_image_vae.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace r9700::image_vae;

namespace {
struct Metrics { double cos = 0.0; double rel_l2 = 1e9; double max_abs = 0.0; };

Metrics compare_vecs(const std::vector<float>& a, const std::vector<float>& b) {
    Metrics m{};
    if (a.size() != b.size() || a.empty()) return m;
    double dot = 0.0, na = 0.0, nb = 0.0, diff2 = 0.0, mx = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double va = a[i], vb = b[i], df = va - vb;
        dot += va * vb; na += va * va; nb += vb * vb; diff2 += df * df;
        mx = std::max(mx, std::abs(df));
    }
    m.cos = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
    m.rel_l2 = std::sqrt(diff2) / (std::sqrt(nb) + 1e-12);
    m.max_abs = mx;
    return m;
}

std::vector<float> read_f32_bin(const fs::path& p, size_t count) {
    std::vector<float> v(count, 0.0f);
    std::ifstream ifs(p, std::ios::binary);
    ifs.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(count * sizeof(float)));
    return v;
}

const char* kPyRefScript = R"PY(
import json, os, struct, sys
import torch
import torch.nn.functional as F

out_dir = sys.argv[1]
torch.manual_seed(20261219)
E, Z, D, H, Dh, F_in, P, Co, Nreg = 8, 8, 128, 2, 64, 128, 16, 3, 4
tens = {}
def add(name, shape, scale=0.08):
    t = (torch.randn(shape, dtype=torch.float32) * scale).to(torch.float16)
    tens[name] = t
    return t.float()

tens["latents_mean"] = torch.linspace(-0.5, 0.5, E, dtype=torch.float16)
tens["latents_std"] = torch.linspace(0.8, 1.6, E, dtype=torch.float16)
add("post_quant_conv.weight", (Z, E, 1, 1), 0.15); add("post_quant_conv.bias", (Z,), 0.02)
add("quant_conv.weight", (2*E, 2*E, 1, 1, 1), 0.15); add("quant_conv.bias", (2*E,), 0.02)
add("decoder.register_tokens", (1, Nreg, D), 0.05); add("decoder.mask_token", (1, 1, D), 0.05)
add("decoder.x_embedder.weight", (D, Z), 0.1); add("decoder.x_embedder.bias", (D,), 0.01)
for i in range(2):
    p = f"decoder.transformer_blocks.{i}."
    tens[p+"norm1.weight"] = (1.0 + 0.05*torch.randn(D)).half()
    add(p+"attn.to_qkv.weight", (3*D, D), 0.08); add(p+"attn.to_qkv.bias", (3*D,), 0.01)
    add(p+"attn.to_out.weight", (D, D), 0.08); add(p+"attn.to_out.bias", (D,), 0.01)
    tens[p+"scale1"] = (0.5 + 0.1*torch.randn(D)).half()
    tens[p+"norm2.weight"] = (1.0 + 0.05*torch.randn(D)).half()
    add(p+"ff.w1.weight", (2*F_in, D), 0.06); add(p+"ff.w1.bias", (2*F_in,), 0.01)
    add(p+"ff.w2.weight", (D, F_in), 0.06); add(p+"ff.w2.bias", (D,), 0.01)
    tens[p+"scale2"] = (0.5 + 0.1*torch.randn(D)).half()
tens["decoder.norm_out.weight"] = (1.0 + 0.05*torch.randn(D)).half()
add("decoder.norm_out.bias", (D,), 0.01)
add("decoder.proj_out.weight", (Co*P*P, D), 0.05); add("decoder.proj_out.bias", (Co*P*P,), 0.01)

add("encoder.conv_in.weight", (32, 3, 3, 3, 3), 0.05); add("encoder.conv_in.bias", (32,), 0.01)
ch_in = 32
for lv, ch_out in enumerate([32, 64, 32, 32, 32]):
    bp = f"encoder.down.{lv}.block.0."
    tens[bp+"norm1.weight"] = (1.0 + 0.05*torch.randn(ch_in)).half(); add(bp+"norm1.bias", (ch_in,), 0.01)
    add(bp+"conv1.weight", (ch_out, ch_in, 3, 3, 3), 0.04); add(bp+"conv1.bias", (ch_out,), 0.01)
    tens[bp+"norm2.weight"] = (1.0 + 0.05*torch.randn(ch_out)).half(); add(bp+"norm2.bias", (ch_out,), 0.01)
    add(bp+"conv2.weight", (ch_out, ch_out, 3, 3, 3), 0.04); add(bp+"conv2.bias", (ch_out,), 0.01)
    if ch_in != ch_out:
        add(bp+"nin_shortcut.weight", (ch_out, ch_in, 1, 1, 1), 0.05); add(bp+"nin_shortcut.bias", (ch_out,), 0.01)
    ch_in = ch_out
    if lv < 4:
        dp = f"encoder.down.{lv}.downsample.conv."
        add(dp+"weight", (ch_in, ch_in, 3, 3, 3), 0.04); add(dp+"bias", (ch_in,), 0.01)
tens["encoder.norm_out.weight"] = (1.0 + 0.05*torch.randn(ch_in)).half(); add("encoder.norm_out.bias", (ch_in,), 0.01)
add("encoder.conv_out.weight", (2*E, ch_in, 3, 3, 3), 0.04); add("encoder.conv_out.bias", (2*E,), 0.01)

hdr, blobs, off = {}, [], 0
for k, t in tens.items():
    raw = t.contiguous().numpy().tobytes()
    hdr[k] = {"dtype": "F16", "shape": list(t.shape), "data_offsets": [off, off + len(raw)]}
    blobs.append(raw); off += len(raw)
hb = json.dumps(hdr).encode("utf-8")
hb += b" " * ((8 - (len(hb) % 8)) % 8)
with open(os.path.join(out_dir, "synth_vae.safetensors"), "wb") as f:
    f.write(struct.pack("<Q", len(hb))); f.write(hb)
    for b in blobs: f.write(b)

w = {k: v.float() for k, v in tens.items()}
def split_1d(L, ts=256, ov=64, r=16):
    if L <= ts: return [0], [L], []
    lt, ltile, lov = L // r, ts // r, ov // r
    step = max(1, ltile - lov)
    n = 1 + (lt - ltile + step - 1) // step
    st = [((i * (lt - ltile)) // (n - 1)) * r for i in range(n)]
    st[-1] = L - ts
    tl = [ts] * n
    return st, tl, [(st[i] + tl[i]) - st[i+1] for i in range(n - 1)]

def blend_xy(a, b, ov, axis):
    wt = (torch.arange(ov, dtype=torch.float32) / float(ov)).view((1, 1, ov) if axis == 2 else (1, ov, 1))
    if axis == 2: return torch.cat([a[:, :, :-ov], (1.0 - wt) * a[:, :, -ov:] + wt * b[:, :, :ov], b[:, :, ov:]], dim=2)
    return torch.cat([a[:, :-ov, :], (1.0 - wt) * a[:, -ov:, :] + wt * b[:, :ov, :], b[:, ov:, :]], dim=1)

def stitch_2d(grid, ov_y, ov_x):
    canvas = None
    for iy, row in enumerate(grid):
        strip = row[0]
        for ix in range(1, len(row)): strip = blend_xy(strip, row[ix], ov_x[ix-1], 2)
        canvas = strip if iy == 0 else blend_xy(canvas, strip, ov_y[iy-1], 1)
    return canvas

def dec_tile(z_chw):
    _, lh, lw = z_chw.shape
    x = F.conv2d(z_chw.unsqueeze(0), w["post_quant_conv.weight"], w["post_quant_conv.bias"]).squeeze(0)
    x = F.linear(x.permute(1, 2, 0).reshape(-1, Z), w["decoder.x_embedder.weight"], w["decoder.x_embedder.bias"])
    x = torch.cat([x, w["decoder.register_tokens"].squeeze(0), torch.zeros(1, D)], dim=0)
    rot_d = Dh // 2; ax_d = rot_d // 2
    inv = 1.0 / (100.0 ** (torch.arange(0, ax_d, 2, dtype=torch.float32) / ax_d))
    gy, gx = torch.meshgrid(torch.arange(lh, dtype=torch.float32), torch.arange(lw, dtype=torch.float32), indexing="ij")
    ang = torch.cat([torch.cat([gy.reshape(-1, 1) * inv, gx.reshape(-1, 1) * inv], dim=-1), torch.zeros(Nreg + 1, rot_d // 2)], dim=0)
    cs, sn = ang.cos().unsqueeze(1), ang.sin().unsqueeze(1)
    for i in range(2):
        p = f"decoder.transformer_blocks.{i}."
        xn = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * w[p+"norm1.weight"]
        q, k, v = F.linear(xn, w[p+"attn.to_qkv.weight"], w[p+"attn.to_qkv.bias"]).chunk(3, dim=-1)
        q, k, v = q.view(-1, H, Dh), k.view(-1, H, Dh), v.view(-1, H, Dh)
        q = q * torch.rsqrt(q.pow(2).mean(-1, keepdim=True) + 1e-5)
        k = k * torch.rsqrt(k.pow(2).mean(-1, keepdim=True) + 1e-5)
        def rope(t):
            t1, t2 = t[..., :rot_d], t[..., rot_d:]
            u0, u1 = t1[..., :rot_d//2], t1[..., rot_d//2:]
            return torch.cat([u0 * cs - u1 * sn, u1 * cs + u0 * sn, t2], dim=-1)
        ao = F.scaled_dot_product_attention(rope(q).transpose(0, 1).unsqueeze(0), rope(k).transpose(0, 1).unsqueeze(0), v.transpose(0, 1).unsqueeze(0)).squeeze(0).transpose(0, 1).reshape(-1, D)
        x = x + F.linear(ao, w[p+"attn.to_out.weight"], w[p+"attn.to_out.bias"]) * w[p+"scale1"]
        xn = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * w[p+"norm2.weight"]
        g, u = F.linear(xn, w[p+"ff.w1.weight"], w[p+"ff.w1.bias"]).chunk(2, dim=-1)
        x = x + F.linear(F.silu(g) * u, w[p+"ff.w2.weight"], w[p+"ff.w2.bias"]) * w[p+"scale2"]
    x = F.layer_norm(x[:lh*lw], (D,), w["decoder.norm_out.weight"], w["decoder.norm_out.bias"], 1e-5)
    return F.linear(x, w["decoder.proj_out.weight"], w["decoder.proj_out.bias"]).view(lh, lw, Co, P, P).permute(2, 0, 3, 1, 4).reshape(Co, lh * P, lw * P)

def dec_full(z_norm, tiled):
    z = z_norm * w["latents_std"].view(E, 1, 1) + w["latents_mean"].view(E, 1, 1)
    _, lh, lw = z.shape; fh, fw = lh * P, lw * P
    if not tiled or (fh <= 256 and fw <= 256): raw = dec_tile(z)
    else:
        sy, ly, ovy = split_1d(fh); sx, lx, ovx = split_1d(fw)
        raw = stitch_2d([[dec_tile(z[:, y0//P:(y0+th)//P, x0//P:(x0+tw)//P]) for x0, tw in zip(sx, lx)] for y0, th in zip(sy, ly)], ovy, ovx)
    mn = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1); st = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return (raw * st + mn).clamp(0.0, 1.0)

def cconv(x, wn, bn, stride=1):
    wt = w[wn].sum(dim=2); b = w[bn]
    return F.conv2d(F.pad(x, (0, 1, 0, 1)), wt, b, stride=2) if stride == 2 else F.conv2d(x, wt, b, padding=wt.shape[-1]//2)

def enc_tile(img):
    h = cconv(img.unsqueeze(0), "encoder.conv_in.weight", "encoder.conv_in.bias")
    for lv in range(5):
        bp = f"encoder.down.{lv}.block.0."
        r = cconv(F.silu(F.group_norm(h, 32, w[bp+"norm1.weight"], w[bp+"norm1.bias"], 1e-5)), bp+"conv1.weight", bp+"conv1.bias")
        r = cconv(F.silu(F.group_norm(r, 32, w[bp+"norm2.weight"], w[bp+"norm2.bias"], 1e-5)), bp+"conv2.weight", bp+"conv2.bias")
        h = (cconv(h, bp+"nin_shortcut.weight", bp+"nin_shortcut.bias") if (bp+"nin_shortcut.weight") in w else h) + r
        if lv < 4: h = cconv(h, f"encoder.down.{lv}.downsample.conv.weight", f"encoder.down.{lv}.downsample.conv.bias", stride=2)
    h = cconv(F.silu(F.group_norm(h, 32, w["encoder.norm_out.weight"], w["encoder.norm_out.bias"], 1e-5)), "encoder.conv_out.weight", "encoder.conv_out.bias")
    return cconv(h, "quant_conv.weight", "quant_conv.bias").squeeze(0)

def enc_full(img, tiled):
    _, Hh, Ww = img.shape
    if not tiled or (Hh <= 256 and Ww <= 256): mom = enc_tile(img)
    else:
        sy, ly, ovy = split_1d(Hh); sx, lx, ovx = split_1d(Ww)
        mom = stitch_2d([[enc_tile(img[:, y0:y0+th, x0:x0+tw]) for x0, tw in zip(sx, lx)] for y0, th in zip(sy, ly)], [o//16 for o in ovy], [o//16 for o in ovx])
    return (mom[:E] - w["latents_mean"].view(E, 1, 1)) / w["latents_std"].view(E, 1, 1)

z1 = torch.randn(E, 8, 8) * 0.5; d1 = dec_full(z1, False)
z2 = torch.randn(E, 20, 20) * 0.5; d2 = dec_full(z2, True)
i1 = torch.randn(3, 128, 128).clamp(-1, 1); e1 = enc_full(i1, False)
i2 = torch.randn(3, 320, 320).clamp(-1, 1); e2 = enc_full(i2, True)
for name, arr in [("z1", z1), ("d1", d1), ("z2", z2), ("d2", d2), ("i1", i1), ("e1", e1), ("i2", i2), ("e2", e2)]:
    with open(os.path.join(out_dir, name + ".bin"), "wb") as f: f.write(arr.contiguous().numpy().tobytes())
)PY";
} // namespace

int main() {
    const std::string real_path = (r9700::default_models_dir() + "/vae/minimax_h3_image_vae_fp16.safetensors");
    H3ImageVAE real_vae;
    std::string err;
    if (!real_vae.load_and_probe(real_path, &err)) { std::cerr << "Real probe failed: " << err << "\n"; return 1; }
    const auto& c = real_vae.config();
    std::printf("[Probe] tensors=%zu/%zu unmapped=%zu format=%d embed=%d z=%d pq2d=%d dec_L=%d dec_D=%d H=%d Dh=%d F=%d reg=%d mask=%d patch=%d enc_lv=%d enc_rb=%d enc_ds=%d stats_n=%zu/%zu\n",
                c.mapped_tensors, c.total_tensors, real_vae.unmapped_keys().size(), static_cast<int>(c.format),
                c.embed_dim, c.z_channels, static_cast<int>(c.post_quant_is_2d), c.decoder_layers, c.decoder_dim,
                c.decoder_heads, c.decoder_head_dim, c.decoder_ffn_inner, c.num_register_tokens, c.num_mask_tokens,
                c.patch_size, c.encoder_num_levels, c.encoder_total_res_blocks, c.encoder_num_downsamples,
                c.latents_mean.size(), c.latents_std.size());
    if (c.total_tensors != 416 || c.mapped_tensors != 416 || !real_vae.unmapped_keys().empty() ||
        c.format != ImageVaeWeightFormat::FP16 || c.embed_dim != 24 || c.z_channels != 24 || !c.post_quant_is_2d ||
        c.decoder_layers != 24 || c.decoder_dim != 1024 || c.decoder_heads != 16 || c.decoder_head_dim != 64 ||
        c.decoder_ffn_inner != 4096 || c.num_register_tokens != 4 || c.num_mask_tokens != 1 || c.patch_size != 16 ||
        c.encoder_in_channels != 3 || c.encoder_base_ch != 128 || c.encoder_out_ch != 48 ||
        c.encoder_num_levels != 6 || c.encoder_total_res_blocks != 12 || c.encoder_num_downsamples != 4 ||
        c.latents_mean.size() != 24 || c.latents_std.size() != 24) return 1;
    const auto budget = real_vae.estimate_vram_budget(2048, 2048, 1);
    std::printf("[Budget 2048x2048] weights=%.2f MiB act=%.2f MiB canvas=%.2f MiB aligned=%.2f MiB\n",
                budget.decoder_weights_bytes / 1048576.0, budget.activation_bytes / 1048576.0,
                budget.tile_canvas_bytes / 1048576.0, budget.vmm_aligned_bytes / 1048576.0);
    if (real_vae.decode_gpu(nullptr, false, 2, 2, nullptr, nullptr, false, nullptr, &err)) return 1;

    const fs::path scratch = fs::path(r9700::default_scratch_dir().string()) / ("h3_img_vae_p2_v6_" + std::to_string(::getpid()));
    struct Cleanup { fs::path p; ~Cleanup() { std::error_code ec; fs::remove_all(p, ec); } };
    int rc = 0;
    {
        Cleanup guard{scratch};
        fs::create_directories(scratch);
        { std::ofstream ofs(scratch / "gen.py"); ofs << kPyRefScript; }
        const std::string cmd = "HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= " + r9700::default_python_exe() + " "
                              + (scratch / "gen.py").string() + " " + scratch.string();
        if (std::system(cmd.c_str()) != 0) { std::cerr << "PyTorch reference script failed!\n"; return 1; }
        const size_t st_bytes = fs::file_size(scratch / "synth_vae.safetensors");
        size_t total_scratch_bytes = 0;
        for (const auto& entry : fs::directory_iterator(scratch)) if (entry.is_regular_file()) total_scratch_bytes += entry.file_size();
        std::printf("[Scratch] safetensors=%.2f MiB total_dir=%.2f MiB\n", st_bytes / 1048576.0, total_scratch_bytes / 1048576.0);
        if (total_scratch_bytes >= 5ULL * 1024ULL * 1024ULL) { std::cerr << "Scratch exceeded 5 MiB!\n"; return 1; }

        H3ImageVAE syn;
        if (!syn.load_and_probe((scratch / "synth_vae.safetensors").string(), &err)) { std::cerr << err << "\n"; return 1; }
        const auto z1 = read_f32_bin(scratch / "z1.bin", 8 * 8 * 8), d1_ref = read_f32_bin(scratch / "d1.bin", 3 * 128 * 128);
        const auto z2 = read_f32_bin(scratch / "z2.bin", 8 * 20 * 20), d2_ref = read_f32_bin(scratch / "d2.bin", 3 * 320 * 320);
        const auto i1 = read_f32_bin(scratch / "i1.bin", 3 * 128 * 128), e1_ref = read_f32_bin(scratch / "e1.bin", 8 * 8 * 8);
        const auto i2 = read_f32_bin(scratch / "i2.bin", 3 * 320 * 320), e2_ref = read_f32_bin(scratch / "e2.bin", 8 * 20 * 20);
        std::vector<float> d1_cpp, d2_cpp, e1_cpp, e2_cpp;
        std::vector<uint8_t> rgb24;
        if (!syn.decode_cpu(z1.data(), 8, 8, d1_cpp, &rgb24, false, -1, &err)) { std::cerr << err << "\n"; return 1; }
        if (!syn.decode_cpu(z2.data(), 20, 20, d2_cpp, &rgb24, true, -1, &err)) { std::cerr << err << "\n"; return 1; }
        if (!syn.encode_cpu(i1.data(), 128, 128, e1_cpp, false, false, nullptr, false, &err)) { std::cerr << err << "\n"; return 1; }
        if (!syn.encode_cpu(i2.data(), 320, 320, e2_cpp, false, false, nullptr, true, &err)) { std::cerr << err << "\n"; return 1; }

        const struct { const char* name; Metrics m; } cases[] = {
            {"decode_cpu_single_128x128", compare_vecs(d1_cpp, d1_ref)},
            {"decode_cpu_tiled_320x320",  compare_vecs(d2_cpp, d2_ref)},
            {"encode_cpu_single_128x128", compare_vecs(e1_cpp, e1_ref)},
            {"encode_cpu_tiled_320x320",  compare_vecs(e2_cpp, e2_ref)},
        };
        for (const auto& cs : cases) {
            std::printf("[Parity] %-26s cos=%.8f relL2=%.8e max_abs=%.6e\n", cs.name, cs.m.cos, cs.m.rel_l2, cs.m.max_abs);
            if (cs.m.cos < 0.9999 || cs.m.rel_l2 > 1e-4) rc = 1;
        }
    }
    if (fs::exists(scratch)) { std::cerr << "Scratch fixture not deleted!\n"; return 1; }
    std::printf("[Cleanup] scratch fixture removed cleanly: %s\n", scratch.c_str());
    return rc;
}
