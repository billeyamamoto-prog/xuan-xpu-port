# Build — xpu-vmm-staging-allocator (Intel Arc B70 / oneAPI DPC++ 2026.2)

VMM/SVM memory arena + pinned staging allocator for managing large
weights/activations on B70 (32 GB VRAM, 31 GB host RAM): sub-allocator,
pinned staging H2D, stage-boundary RAII guard, < 29 GiB budget tracker,
integration with item 33/45 pipeline + item 60 StageRuntime.

Prerequisites (on the B70 build host; this bot does NOT access the B70):
- Intel oneAPI 2026.2 (icpx/dpcpp, level_zero or OpenCL GPU backend) for SYCL
- C++20 compiler for the host build (no GPU needed)

This environment has NO DPC++ compiler / Arc B70 and no g++/clang, so the
source has NOT been compiled here. Label: "not compiled here".

## 1. Host-only build (C++20, no GPU, uses sycl_compat.hpp stubs)

```bash
cd /home/node/.orca/bots/bot-2/xpu-vmm-staging-allocator
g++ -O2 -std=c++20 -I include \
    src/vmm_staging_allocator.cpp \
    tests/test_vmm_staging_allocator.cpp \
    -o test_vmm_staging_allocator
./test_vmm_staging_allocator
```

Expected output: all checks pass (0 failed).

## 2. SYCL build (B70, oneAPI DPC++ 2026.2)

```bash
source /opt/intel/oneapi/setvars.sh   # oneAPI 2026.2
icpx -fsycl -O3 -std=c++20 \
  -I xpu-vmm-staging-allocator/include \
  xpu-vmm-staging-allocator/src/vmm_staging_allocator.cpp \
  -o xpu_vmm_staging_allocator
```

Or via CMake (uncomment the SYCL library target in CMakeLists.txt first):

```bash
cmake -S . -B build
cmake --build build
```

`include/sycl_compat.hpp` is a no-op passthrough when `<sycl/sycl.hpp>` is
available, so the same source compiles on B70 with real SYCL types and on the
host with stubs.

## 3. Compile status (honest)

- Host C++20 path: standard C++20, compiles standalone via the sycl_compat
  stubs (no GPU, no oneAPI).
- SYCL path: NOT compiled here. On B70, maps sycl::malloc_device /
  sycl::malloc_host / q.memcpy directly to oneAPI DPC++. No oneDNN required.
- No existing `xpu/` files are modified; this is an independent module
  (`xpu-vmm-staging-allocator/` only).

## 4. Integration with pipeline + StageRuntime

The caller allocates ONE device buffer (from their VMM pool or
sycl::malloc_device) sized by the sum of module plan_device_bytes() plus
headroom, checks it against the < 29 GiB budget, then passes it to
VmmStagingAllocator::init(). Each module's stage() sub-allocates from the
arena and copies via pinned staging:

```cpp
// Pipeline prepare() (item 33/45) — memory plan before any allocation:
size_t te_bytes    = te->plan_device_bytes(max_seq_len);
size_t vvae_bytes  = vvae->plan_device_bytes(max_seq_len, max_tile_h, max_tile_w);
size_t avae_bytes  = avae->plan_device_bytes(1, 2, max_seq_len);
size_t dit_bytes   = dit->plan_device_bytes(max_seq_len, max_tile_h, max_tile_w);
size_t headroom    = 256ull * 1024 * 1024;  // 256 MiB headroom
size_t total = 0;
check_memory_budget({te_bytes, vvae_bytes, avae_bytes, dit_bytes},
                    headroom, 29ull * 1024 * 1024 * 1024, total, &err);
// Allocate ONE device buffer (VMM pool or sycl::malloc_device) of `total` bytes.
void* device_buffer = sycl::malloc_device(total, q);
VmmStagingAllocator alloc;
alloc.init(q, device_buffer, total, 29ull * 1024 * 1024 * 1024, &err);

// Module stage() (item 60 StageRuntime) sub-allocates + pinned H2D:
auto r = alloc.alloc_and_stage(host_weight_ptr, weight_nbytes, 256, &err);
// r.dev_ptr is the device view passed to kernels; r.staged == true after copy.

// Stage-boundary reuse (RAII guard):
{
    auto guard = alloc.make_guard();
    void* tmp = alloc.alloc_arena(scratch_nbytes, 256, &err);
    // ... kernels use tmp ...
}  // guard destroyed -> arena reset to mark (scratch freed)

alloc.release(q);
sycl::free(device_buffer, q);
```

## 5. Safety rules honoured

- Device buffers only in kernels (arena returns device pointers).
- Pinned staging H2D once per tensor; no per-step re-upload.
- Single kernel launch ≤ 98,304 work-items (module responsibility; arena does
  not launch kernels).
- No weight overcommit: arena alloc returns nullptr when out of space;
  budget tracker enforces < 29 GiB; check_memory_budget() validates before any
  allocation.
- Alignment-overflow protection on every sub-allocation.
- Independent module (`xpu-vmm-staging-allocator/` only); existing `xpu/`
  paths untouched.
