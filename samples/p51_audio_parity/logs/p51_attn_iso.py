import numpy as np, os, ctypes, sys
LIB = "/tmp/xuan-xpu-p51_p6build/build/libp13bdit.so"
CKPT = "/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors"
def rel(a, b): return float(np.sqrt(((a - b) ** 2).sum() / max(1e-300, (b * b).sum())))
def f32_to_bf16_bits(a):
    u = np.asarray(a, dtype=np.float32).view(np.uint32)
    return ((u + 0x7fff + ((u >> 16) & 1)) >> 16).astype(np.uint16)
def bits_to_f32(b): return ((np.asarray(b).astype(np.uint32) << 16).view(np.float32)).reshape(37, 5376).astype(np.float64)
A = slice(7, 17); V = slice(17, 37)
L = int(sys.argv[1]); tag = sys.argv[2]
os.environ["P13B_DUMP_DIR"] = f"/tmp/xuan-xpu-p51_tmp/attn_iso/{tag}"
os.environ["P13B_DUMP_STAGES"] = str(L); os.environ["P13B_LAYER_ONLY"] = str(L)
os.makedirs(os.environ["P13B_DUMP_DIR"], exist_ok=True)
lib = ctypes.CDLL(LIB); lib.p6_last_error.restype = ctypes.c_char_p
lib.p13b_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]; lib.p13b_open.restype = ctypes.c_int
lib.p13b_forward_fp.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
lib.p6_reset.argtypes = [ctypes.c_int] * 3
lib.p6_upload.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
h = lib.p13b_open(CKPT.encode(), 50, 1); lib.p6_reset(h, 37, 3)
cosf = np.load("/tmp/xuan-xpu-p51_tmp/dump_full/cosf.npy"); sinf = np.load("/tmp/xuan-xpu-p51_tmp/dump_full/sinf.npy")
x = np.load(f"/tmp/xuan-xpu-p51_tmp/golddump2/p51_gold_in_blk{L}.npy" if L >= 8 else "/tmp/xuan-xpu-p51_tmp/golddump/xp_gold_in_blk0.npy")
bits = f32_to_bf16_bits(x)
seg = np.array([0, 7, 1, 7, 17, 2, 17, 37, 0], dtype=np.int32); tvals = np.array([0.0, 0.999, 1.0], dtype=np.float32)
lib.p6_upload(h, bits.ctypes.data, seg.ctypes.data, 3, 3, tvals.ctypes.data, cosf.ctypes.data, sinf.ctypes.data)
vr = np.arange(17, 37, dtype=np.int32); ar = np.arange(7, 17, dtype=np.int32)
ov = np.zeros((20, 96), dtype=np.float32); oa = np.zeros((10, 32), dtype=np.float32); ms = np.zeros(3, dtype=np.float64)
r = lib.p13b_forward_fp(h, vr.ctypes.data, 20, ar.ctypes.data, 10, ov.ctypes.data, oa.ctypes.data, ms.ctypes.data)
out = bits_to_f32(np.fromfile(os.environ["P13B_DUMP_DIR"] + f"/xp13b_layer_{L}.bf16", dtype=np.uint16))
g = np.load(f"/tmp/xuan-xpu-p51_tmp/golddump2/p51_gold_after_blk{L}.npy" if L >= 8 else "/tmp/xuan-xpu-p51_tmp/golddump/xp_gold_after_blk0.npy").astype(np.float64)
print(f"L{L} tag={tag} attn={os.environ.get(\"P5_ATTN\",\"default\")} f16={os.environ.get(\"P7_ATTN_F16_FAST\",\"0\")}: audio {rel(out[A], g[A]):.5f} video {rel(out[V], g[V]):.5f} all {rel(out, g):.5f}", flush=True)
