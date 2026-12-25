import ctypes, os, time
import torch, torch.nn.functional as F

base = "/home/imbelliz/h3-intel/.venv-xpu/lib/python3.12/site-packages/omni_xpu_kernel/lgrf_uni"
lib = None
for f in os.listdir(base):
    if f.startswith("lgrf_sdp") and f.endswith(".so"):
        lib = ctypes.CDLL(os.path.join(base, f)); break
sb = lib.sdp_bf16io
sb.argtypes = [ctypes.c_void_p]*5 + [ctypes.c_int]*4 + [ctypes.c_void_p]
sb.restype = None
sb64 = lib.sdp_bf16io_hd64
sb64.argtypes = sb.argtypes

torch.manual_seed(0)
def run(S, H=56, D=128, iters=5):
    q = torch.randn(1, S, H, D, device="xpu", dtype=torch.bfloat16)
    k = torch.randn(1, S, H, D, device="xpu", dtype=torch.bfloat16)
    v = torch.randn(1, S, H, D, device="xpu", dtype=torch.bfloat16)
    o = torch.empty(1, S, H, D, device="xpu", dtype=torch.bfloat16)
    alpha = torch.ones(H*D, device="xpu", dtype=torch.float32)
    st = torch.xpu.current_stream()
    sq = ctypes.c_void_p(st.sycl_queue)
    # ref via torch sdpa [B,L,H,D] -> [B,H,L,D]
    qt = q.transpose(1,2).contiguous(); kt = k.transpose(1,2).contiguous(); vt = v.transpose(1,2).contiguous()
    ref = F.scaled_dot_product_attention(qt, kt, vt, scale=1.0/(D**0.5)).transpose(1,2).contiguous()
    torch.xpu.synchronize()
    fn = sb if D==128 else sb64
    fn(q.data_ptr(), k.data_ptr(), v.data_ptr(), alpha.data_ptr(), o.data_ptr(), S, S, H, H, sq.value)
    torch.xpu.synchronize()
    diff = (o.float()-ref.float())
    rel = diff.norm()/ref.float().norm()
    print(f"S={S} D={D} relL2={rel.item():.4e} maxabs={diff.abs().max().item():.3e} finite={torch.isfinite(o).all().item()}")
    # bench
    ts=[]
    for _ in range(iters):
        torch.xpu.synchronize(); t0=time.perf_counter()
        for _ in range(3): fn(q.data_ptr(), k.data_ptr(), v.data_ptr(), alpha.data_ptr(), o.data_ptr(), S, S, H, H, sq.value)
        torch.xpu.synchronize(); ts.append((time.perf_counter()-t0)*1e3/3)
    ts.sort(); print(f"   median {ts[len(ts)//2]:.4f} ms")
for S in (64, 1024, 4096):
    run(S)
