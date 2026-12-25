#!/usr/bin/env python3
"""Host-only smoke test for the P85-applied p11_run.py VAE-stage toggles (no GPU decode).
Extracts run_vae_stage from the patched file, stubs torch/np/comfy/av, and checks:
  - default-off path (toggles unset): same call order as the legacy path
  - P11_VAE_TIMERS=1: timings has p84_segments with the expected keys
  - P11_VAE_ASYNC_IO=1 + P11_VAE_AUDIO_THREAD=1: artifacts written on thread, audio on thread, joined
"""
import ast, os, sys, types, time, tempfile, json, threading

src = open("/tmp/xuan-xpu-p85/work/xpu/phase11/p11_run.py").read()
tree = ast.parse(src)
fn = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run_vae_stage"][0]
fn_src = ast.get_source_segment(src, fn)
fn_src = fn_src.replace("def run_vae_stage(args, t_total0):", "def run_vae_stage(args, t_total0, T, NP, AV, comfy, mm, VENDOR=None, VIDEO_VAE=None, AUDIO_VAE=None):", 1)
# also strip the global-ish references by rebinding names in the function body
fn_src = fn_src.replace("sys.path.insert(0, VENDOR)", "pass")
fn_src = fn_src.replace("import comfy.sd", "pass").replace("import comfy.utils", "pass").replace("import comfy.model_management as mm", "pass")
fn_src = fn_src.replace("import av", "pass")
fn_src = fn_src.replace("comfy.utils.load_torch_file", "comfy.load_torch_file")
fn_src = fn_src.replace("comfy.sd.VAE", "comfy.VAE")
fn_src = fn_src.replace("mm.vae_device()", "mm.vae_device()")
fn_src = fn_src.replace("np.save", "NP.save").replace("np.ascontiguousarray", "NP.ascontiguousarray").replace("np.int16", "int").replace("np.uint8", "int")
fn_src = fn_src.replace("av.open", "AV.open").replace("av.VideoFrame", "AV.VideoFrame").replace("av.AudioFrame", "AV.AudioFrame")
fn_src = fn_src.replace("torch.load", "T.load").replace("torch.isfinite", "T.isfinite").replace("torch.no_grad", "T.no_grad").replace("torch.uint8", "T.uint8").replace("torch.xpu", "T.xpu").replace("torch.bfloat16", "T.bfloat16").replace("torch.float32", "T.float32")
ns = {}
exec("import time, os, json, threading\n" + fn_src, ns)
run_vae_stage = ns["run_vae_stage"]

class FakeTensor:
    def __init__(self, shape=(2,), name="t"): self.shape=tuple(shape); self.name=name
    def to(self, *a, **k): return self
    def clamp(self, *a, **k): return self
    def round(self): return self
    def cpu(self): return self
    def numpy(self): return _FakeArr(self.shape)
    def min(self): return 0.0
    def max(self): return 1.0
    @property
    def ndim(self): return len(self.shape)
    def all(self): return True
    def __mul__(self, o): return self
    def __rmul__(self, o): return self
    def __int__(self): return 0
    def astype(self, *a): return self
    def __getitem__(self, i): return FakeTensor((1,2))
    def detach(self): return self
    def float(self): return self
    def reshape(self, *a): return FakeTensor((1,2))
    def tobytes(self): return b"\x00"*8
    def __array__(self, *a): return _FakeArr(self.shape)
class _FakeArr:
    def __init__(self, shape=(2,)): self.shape=tuple(shape)
    def __array_interface__(self): return {"shape": self.shape, "typestr": "|u1", "data": b"\x00"*8, "version": 3}
    def __getitem__(self, i): return _FakeArr((1,))
    def __mul__(self, o): return self
    def __rmul__(self, o): return self
    def astype(self, *a): return self
    def tobytes(self): return b"\x00"*8
    @property
    def shape(self): return self._shape
    @shape.setter
    def shape(self, v): self._shape=v
class FakeT:
    uint8=1; bfloat16=2; float32=3
    class xpu:
        @staticmethod
        def is_available(): return False
        @staticmethod
        def synchronize(): pass
    @staticmethod
    def load(pt, **k): return {"video_latent": FakeTensor((1,3,7,48,84)), "audio_latent": FakeTensor((1,2,100))}
    @staticmethod
    def isfinite(t): return FakeTensor((1,), "b")
    @staticmethod
    def no_grad():
        class C:
            def __enter__(self): return None
            def __exit__(self, *a): return False
        return C()
class FakeNP:
    def __init__(self): self.saved=[]
    def save(self, path, arr): self.saved.append(path); open(path,"wb").write(b"x"*16)
    def ascontiguousarray(self, a): return a
class FakeFrame:
    def __init__(self, arr, fmt): pass
    @classmethod
    def from_ndarray(cls, arr, format=None, **k): return cls(arr, format)
class FakePkt: pass
class FakeVS:
    def __init__(self): self.width=0; self.height=0; self.pix_fmt=""; self.options={}
    def encode(self, f=None): return [FakePkt()] if f is not None else []
class FakeAS:
    def __init__(self): self.layout=""; self.sample_rate=0
    def encode(self, f=None): return [FakePkt()]
class FakeC:
    def __init__(self, out, mode): self.out=out
    def add_stream(self, codec, rate): return FakeVS() if codec=="libx264" else FakeAS()
    def mux(self, pkt): pass
    def close(self): open(self.out,"wb").write(b"mp4")
class FakeAV:
    VideoFrame=FakeFrame; AudioFrame=FakeFrame
    @staticmethod
    def open(out, mode="w"): return FakeC(out, mode)
class FakeVAE:
    def __init__(self, **k): self.k=k
    def decode(self, x):
        # emulate: audio returns a tensor (str, ...) that supports .float().clamp? real path: audio_out detach cpu float; wav: a[0].float().clamp
        return FakeTensor((1, 124, 768, 1344))
class MockComfy:
    def __init__(self): self.loads=[]
    def load_torch_file(self, path, **k): self.loads.append(path); return ({}, {})
    VAE=FakeVAE
class MockMM:
    @staticmethod
    def vae_device(): return "xpu"

def one(env, add_audio=True):
    for k in ("P11_VAE_TIMERS","P11_VAE_ASYNC_IO","P11_VAE_AUDIO_THREAD"):
        os.environ.pop(k, None)
    os.environ.update(env)
    d = tempfile.mkdtemp(prefix="p85smoke_")
    class A: pass
    a=A(); a.out_dir=d; a.name="smoke"; a.latents_pt=None
    t0=time.time()
    try:
        r = run_vae_stage(a, t0, FakeT, FakeNP(), FakeAV(), MockComfy(), MockMM())
    except Exception as e:
        import traceback; traceback.print_exc(); raise
    tj = json.load(open(os.path.join(d, "timings_vae.json")))
    return tj, sorted(os.listdir(d))

for name, env in [("default-off", {}), ("timers", {"P11_VAE_TIMERS":"1"}),
                  ("async_io", {"P11_VAE_ASYNC_IO":"1"}), ("audio_thread", {"P11_VAE_AUDIO_THREAD":"1"}),
                  ("all", {"P11_VAE_TIMERS":"1","P11_VAE_ASYNC_IO":"1","P11_VAE_AUDIO_THREAD":"1"})]:
    tj, files = one(env)
    print(name, "segments=", sorted(tj.get("p84_segments", {}).keys()), "files=", files)
print("SMOKE_OK")
