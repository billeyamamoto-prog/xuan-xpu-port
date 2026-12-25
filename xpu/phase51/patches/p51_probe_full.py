# Phase 51: full probe with REAL RoPE tables (same as p50_full_probe.py) but
# dumping the *new* p51 snapshot library outputs.  Usage:
#   python p51_probe_full.py <lib.so> <outdir>
import ctypes, os, numpy as np, sys, math, struct, json
LIB = sys.argv[1] if len(sys.argv) > 1 else "/tmp/xuan-xpu-p51_p6build/build/libp13bdit.so"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/tmp/xuan-xpu-p51_tmp/dump_full"
CKPT = "/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors"
os.makedirs(OUT, exist_ok=True)
os.environ["P13B_DUMP_DIR"] = OUT
os.environ["P13B_DUMP_STAGES"] = "0"
lib = ctypes.CDLL(LIB)
lib.p6_last_error.restype = ctypes.c_char_p
lib.p13b_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]; lib.p13b_open.restype = ctypes.c_int
lib.p13b_forward_fp.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
                                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
lib.p6_reset.argtypes = [ctypes.c_int] * 3
lib.p6_upload.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                          ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]


def rope_positions(text_len, latent_t, latent_h, latent_w, audio_t):
    hh = latent_h // 2; ww = latent_w // 2; area = math.sqrt(latent_h * latent_w)
    def axis(dim, patch):
        n = dim // patch; ratio = dim / area
        return [(k * (ratio / n) + (1.0 - ratio) / 2.0) * 32.0 for k in range(n)]
    hgrid = axis(latent_h, 2); wgrid = axis(latent_w, 2)
    w_low = wgrid[0]; w_high = wgrid[-1]
    S = text_len + audio_t * 2 + latent_t * hh * ww
    pos = np.zeros((S, 3))
    for i in range(text_len): pos[i, 0] = float(i)
    cursor = float(text_len)
    audio_off = text_len
    for i in range(audio_t * 2):
        tt = i % audio_t; ch = i // audio_t
        pos[audio_off + i, 0] = cursor + tt; pos[audio_off + i, 1] = 0.0; pos[audio_off + i, 2] = w_low if ch == 0 else w_high
    video_off = audio_off + audio_t * 2
    acc = 0.0; tgrid = []
    for k in range(latent_t):
        tgrid.append(cursor + acc); acc += (5.0 / 3.0) * [1, 4, 4, 4, 4][k % 5]
    o = video_off
    for t in range(latent_t):
        for hi in range(hh):
            for wi in range(ww):
                pos[o, 0] = tgrid[t]; pos[o, 1] = hgrid[hi]; pos[o, 2] = wgrid[wi]; o += 1
    return pos, S


f = open(CKPT, "rb"); hl = struct.unpack("<Q", f.read(8))[0]; hdr = json.loads(f.read(hl)); base = 8 + hl
d = hdr["rope.inv_freq"]; o = d["data_offsets"]; f.seek(base + o[0]); inv = np.frombuffer(f.read(o[1] - o[0]), dtype=np.float32)
pos, S = rope_positions(7, 5, 4, 4, 5)
cosf = np.zeros((S, 48), dtype=np.float32); sinf = np.zeros((S, 48), dtype=np.float32)
for r in range(S):
    for ax in range(3):
        for j in range(16):
            half = pos[r, ax] * float(inv[j])
            cosf[r, ax * 16 + j] = np.float32(np.cos(half)); sinf[r, ax * 16 + j] = np.float32(np.sin(half))
h = lib.p13b_open(CKPT.encode(), 50, 1); print("h", h, flush=True)
M = 3
lib.p6_reset(h, S, M)
gp = np.load("/tmp/xuan-xpu-p51_tmp/golddump/xp_gold_packed_h.npy").astype(np.float32)
u = gp.view(np.uint32); bits = ((u + 0x7fff + ((u >> 16) & 1)) >> 16).astype(np.uint16)
seg = np.array([0, 7, 1, 7, 17, 2, 17, 37, 0], dtype=np.int32)
tvals = np.array([0.0, 0.999, 1.0], dtype=np.float32)
lib.p6_upload(h, bits.ctypes.data, seg.ctypes.data, 3, M, tvals.ctypes.data, cosf.ctypes.data, sinf.ctypes.data)
vr = np.arange(17, 37, dtype=np.int32); ar = np.arange(7, 17, dtype=np.int32)
ov = np.zeros((20, 96), dtype=np.float32); oa = np.zeros((10, 32), dtype=np.float32); ms = np.zeros(3, dtype=np.float64)
r = lib.p13b_forward_fp(h, vr.ctypes.data, 20, ar.ctypes.data, 10, ov.ctypes.data, oa.ctypes.data, ms.ctypes.data)
print("forward", r, "ms", ms, lib.p6_last_error(), flush=True)
np.save(OUT + "/out_v.npy", ov); np.save(OUT + "/out_a.npy", oa)
np.save(OUT + "/cosf.npy", cosf); np.save(OUT + "/sinf.npy", sinf)
