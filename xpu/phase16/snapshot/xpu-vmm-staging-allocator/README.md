# xpu-vmm-staging-allocator — xuan-XPU VMM/SVM memory arena + pinned staging allocator

VMM/SVM memory management for Intel Arc Pro B70 (32 GB VRAM, 31 GB host RAM)
that avoids overcommit and driver OOM/Oops. Provides a device memory arena /
sub-allocator, a pinned host staging buffer / H2D copy manager, a stage-boundary
RAII guard (StageVmmScopeGuard, mirroring xuan's StageVmmScopeGuard), and a
< 29 GiB memory budget tracker. Designed to integrate with item 33/45 pipeline
and item 60 StageRuntime stage().

## Components

| Component | Responsibility |
|-----------|---------------|
| `VmmArena` | Device memory arena / bump sub-allocator (256-byte aligned, mark/reset, release, no overcommit) |
| `PinnedStaging` | Pinned host staging buffer (sycl::malloc_host) + single q.memcpy per tensor H2D; batched h2d_batch |
| `StageVmmScopeGuard` | RAII guard: records arena mark on construction, resets on destruction (stage-boundary scratch) |
| `MemoryBudgetTracker` | VRAM budget tracking (< 29 GiB default), peak/alloc stats, over-budget rejection |
| `VmmStagingAllocator` | Combined: arena + pinned staging + budget; alloc_and_stage in one call |
| `check_memory_budget()` | Utility: sum module plan_device_bytes() + headroom, compare to budget |

## File layout

```
xpu-vmm-staging-allocator/
├── DESIGN.md           # full design
├── README.md           # this file
├── BUILD.md            # build instructions (host + B70)
├── BENCHMARK.md        # benchmark plan
├── CMakeLists.txt      # host-only + SYCL (B70) targets
├── include/
│   ├── vmm_staging_allocator.hpp   # public API
│   └── sycl_compat.hpp             # host-only SYCL stubs
├── src/
│   └── vmm_staging_allocator.cpp   # implementation
└── tests/
    └── test_vmm_staging_allocator.cpp  # host unit test
```

## Build

Host-only (C++20, no GPU — uses sycl_compat.hpp stubs):

```bash
g++ -O2 -std=c++20 -I include \
    src/vmm_staging_allocator.cpp \
    tests/test_vmm_staging_allocator.cpp \
    -o test_vmm_staging_allocator
./test_vmm_staging_allocator
```

B70 SYCL (oneAPI DPC++ 2026.2):

```bash
source /opt/intel/oneapi/setvars.sh
icpx -fsycl -O3 -std=c++20 -I include \
    src/vmm_staging_allocator.cpp \
    -o xpu_vmm_staging_allocator
```

## Compile status (honest)

No DPC++ compiler / Arc B70 in this environment. Host C++20 path compiles
standalone via sycl_compat.hpp stubs. SYCL path maps directly to oneAPI DPC++
on B70. **Not compiled here.**

## Usage example (pipeline prepare + module stage)

See BUILD.md §4. Key points:

1. Caller allocates ONE device buffer sized by the sum of module
   `plan_device_bytes()` + headroom, checked via `check_memory_budget()` against
   the < 29 GiB budget.
2. `VmmStagingAllocator::init()` sub-allocates that buffer.
3. Each module's `stage()` calls `alloc_and_stage()` for sub-allocation +
   pinned-staging H2D in one call, or `alloc_arena()` + `stage()` separately.
4. `StageVmmScopeGuard` (from `make_guard()`) frees stage-scratch on scope exit.
5. `alloc.release(q)` + `sycl::free(device_buffer, q)` at teardown.

## Safety

- Device pointers only in kernels; arena returns device pointers.
- Pinned staging H2D once per tensor; no per-step re-upload.
- Single kernel launch ≤ 98,304 work-items (module responsibility).
- No weight overcommit: arena returns nullptr when out of space; budget tracker
  enforces < 29 GiB.
- Alignment-overflow protection on every sub-allocation.
- Independent module (`xpu-vmm-staging-allocator/` only); existing `xpu/`
  paths untouched.

## Attribution

Original code, Apache-2.0, derivative of xuan's VMM runtime
(src/runtime/vmm_pool.cpp, src/runtime/arena.cpp, src/runtime/pinned_copy.cpp).
Public information only; no private files/keys/personal data.
