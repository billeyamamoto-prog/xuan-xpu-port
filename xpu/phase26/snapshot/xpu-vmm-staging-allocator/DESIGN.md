# DESIGN — xuan-XPU VMM/SVM Memory Arena + Pinned Staging Allocator

Intel Arc Pro B70 (oneAPI DPC++ 2026.2 / oneDNN 2026.1 / SYCL) memory
management component for the standalone XPU pipeline. Manages large
weights/activations (B70 32 GB VRAM, 31 GB host RAM) and avoids overcommit and
driver OOM/Oops. Derivative of xuan's VMM runtime
(src/runtime/vmm_pool.cpp, src/runtime/arena.cpp, src/runtime/pinned_copy.cpp).

Original code, Apache-2.0. Public information only.

PROTOTYPE: no DPC++ compiler / Arc B70 here, so NOT compiled. Host C++20 +
SYCL headers compile standalone via sycl_compat.hpp stubs. Label "not compiled
here".

---

## 1. Requirements

1. **Device memory arena / sub-allocator**: alignment, size classes, single
   device buffer allocation, release/reuse, stage-boundary release, alignment
   overflow protection, error returns.
2. **Pinned host staging buffer / H2D copy manager**: sycl::malloc_host,
   batched/aligned copies, avoids pageable pointers, lifecycle/sync.
3. **Integration**: with item 33/45 pipeline, item 60 StageRuntime, and
   plan_device_bytes() interface; memory budget check (< 29 GiB); VRAM peak /
   alloc statistics; error returns.
4. **Safety**: device pointers only in kernels; single kernel ≤ 98,304
   work-items; no weight overcommit; independent module; no private data.

---

## 2. Component Design

### 2.1 VmmArena — device memory arena / sub-allocator

A bump allocator on top of a single device buffer. The caller provides the
buffer (from their VMM pool or sycl::malloc_device); the arena does NOT own it
unless explicitly allocated.

- `init(device_buffer, device_bytes, cfg, err)` — bind to a buffer; validates
  non-null, non-zero, alignment > 0.
- `alloc(nbytes, alignment, err)` — bump-allocate with alignment padding;
  returns nullptr on out-of-space or alignment overflow (state unchanged on
  failure).
- `mark()` / `reset(saved_mark)` — save/restore offset for stage-boundary
  reuse (mirrors StaticArena).
- `release()` — clear bookkeeping (underlying buffer freed by caller).
- `used()` / `remaining()` / `capacity()` — statistics.

Alignment arithmetic uses `align_up` with overflow guards (`x > max - pad`).
Sub-allocation checks `aligned > capacity` and `nbytes > capacity - aligned`
before writing, preventing out-of-bounds.

### 2.2 PinnedStaging — pinned host staging buffer / H2D copy manager

One sycl::malloc_host buffer (max single tensor size), reused per tensor to
avoid repeated allocation/free.

- `init(q, max_nbytes, err)` — allocate pinned buffer via sycl::malloc_host.
- `h2d(q, dev_ptr, host_ptr, nbytes, err)` — host_ptr -> pinned (std::memcpy)
  -> dev_ptr (single q.memcpy). Validates initialized, non-null pointers,
  nbytes <= size.
- `h2d_batch(q, ops, err)` — iterate CopyOps, each via h2d; stops on first
  failure.
- `release(q)` — sycl::free the pinned buffer.

Avoids pageable host pointers: all host reads go through the pinned buffer.

### 2.3 StageVmmScopeGuard — RAII stage-boundary guard

Mirrors xuan's StageVmmScopeGuard. Constructed with a VmmArena reference;
records `arena.mark()`. On destruction (unless `dismiss()` was called), resets
the arena to the mark, freeing all sub-allocations made during the guarded
stage. Used for temporary scratch allocations within a module stage().

### 2.4 MemoryBudgetTracker — VRAM budget tracker

Tracks `allocated_`, `peak_`, `budget_`. `record_alloc(nbytes)` returns false
(without mutating state) if `allocated_ + nbytes > budget_`; otherwise adds and
updates peak. `record_free(nbytes)` decreases allocated (clamped at 0).
`budget_ == 0` means unlimited. `< 29 GiB` is the recommended B70 budget
(32 GB VRAM with ~3 GB headroom for driver / other allocations).

### 2.5 VmmStagingAllocator — combined high-level allocator

Ties arena + pinned staging + budget together:

- `init(q, device_buffer, device_bytes, budget_bytes, cfg, err)` — init all
  three sub-components; staging size capped at min(device_bytes, 1 GiB).
- `alloc_and_stage(host_ptr, nbytes, alignment, err)` — budget check ->
  arena.alloc -> pinned h2d; returns AllocResult{dev_ptr, offset, nbytes,
  staged}. Rolls back budget + arena on copy failure.
- `alloc_arena(nbytes, alignment, err)` — arena alloc only (budget tracked).
- `stage(q, dev_ptr, host_ptr, nbytes, err)` — pinned h2d for an already-
  allocated buffer.
- `make_guard()` — returns a StageVmmScopeGuard.
- `release(q)` — release staging + arena + reset budget allocations.

### 2.6 check_memory_budget() — pipeline memory plan check

Utility for pipeline `prepare()`: sums module `plan_device_bytes()` values plus
headroom, compares against budget. Returns total and whether within budget.
Used before any device allocation to prevent overcommit.

---

## 3. Memory Layout

```
device_buffer (single allocation, sized by sum of plan_device_bytes() + headroom):
  [0, offset_0)          : module 1 weights (arena sub-alloc)
  [offset_0, offset_1)   : module 2 weights
  ...
  [offset_n-1, offset_n) : module N weights
  [offset_n, capacity)   : free / stage scratch (mark/reset reusable)

pinned_staging buffer (host, sycl::malloc_host, max single tensor size):
  reused per tensor for H2D copies
```

No per-step weight re-upload. Weights staged once at `stage()`, reused across
encode/decode steps.

---

## 4. Error Handling

Every public function returns `bool` with `std::string* err`:

| Condition | Error |
|-----------|-------|
| null device buffer | "null device buffer" |
| zero bytes | "zero bytes" |
| alignment == 0 | "alignment must be > 0" |
| out of space | "out of space (need N bytes, have M)" |
| alignment overflow | "alignment pad overflow" |
| malloc_host fails | "sycl::malloc_host failed (N bytes)" |
| h2d not initialized | "not initialized" |
| h2d nbytes > staging size | "nbytes N exceed staging size M" |
| h2d null pointer | "null dev_ptr or host_ptr" |
| over budget | "allocation would exceed budget" |
| budget overflow | "module bytes sum overflow" |

State is unchanged on failure (no partial allocations leak budget).

---

## 5. Integration Points

### With item 33/45 pipeline (`xpu_pipeline.cpp`)

`Pipeline::prepare()` computes the sum of module `plan_device_bytes()`,
calls `check_memory_budget()` with headroom and the < 29 GiB budget, allocates
ONE device buffer, and passes it to each module's `stage()`. The pipeline can
hold a `VmmStagingAllocator` and hand it to modules, or modules can create
their own arena on the shared buffer.

### With item 60 StageRuntime (`stage_runtime.cpp`)

Each module's `stage()` uses `alloc_and_stage()` for sub-allocation + pinned
H2D in one call, or `alloc_arena()` + `stage()` separately. Activation
workspace is allocated via `alloc_arena()` after weights, and stage scratch
via `make_guard()`.

---

## 6. Safety Rules

| Rule | Enforcement |
|------|-------------|
| Device pointers only in kernels | Arena returns `void*` device pointers; no host pointers stored |
| Pinned staging H2D once per tensor | `PinnedStaging` buffer reused; no per-step copy |
| Single kernel ≤ 98,304 work-items | Module responsibility (existing `for_each_1d` batching) |
| No weight overcommit | Arena `alloc` returns nullptr when out of space; budget tracker rejects over-budget |
| Alignment overflow protection | `align_up` overflow guard on every alloc |
| Independent module | `xpu-vmm-staging-allocator/` only; existing `xpu/` untouched |

---

## 7. Deliverables

1. `DESIGN.md` (this file)
2. `include/vmm_staging_allocator.hpp` — public API
3. `include/sycl_compat.hpp` — host-only SYCL stubs
4. `src/vmm_staging_allocator.cpp` — implementation
5. `tests/test_vmm_staging_allocator.cpp` — host unit test
6. `CMakeLists.txt` / `BUILD.md` / `BENCHMARK.md` / `README.md`

---

## 8. Test Plan (host, no B70)

`tests/test_vmm_staging_allocator.cpp` exercises:

- VmmArena: basic alloc, alignment (64/128/256), overflow/OOM, mark/reset
  reuse, used/remaining/capacity
- PinnedStaging: init/h2d/release, size-limit rejection, null-pointer
  rejection, h2d_batch
- StageVmmScopeGuard: auto-reset on destruction, dismiss, used() restoration
- MemoryBudgetTracker: record_alloc/free, over-budget rejection with state
  unchanged, unlimited budget
- VmmStagingAllocator: alloc_and_stage (data match), alloc_arena, stage,
  budget enforcement (over-budget -> not staged, state unchanged), mark/reset
- check_memory_budget: within-limit, with-headroom, over-limit, unlimited

Skip conditions off-B70: no real SYCL device (stub queue used); all tests run
on host. B70 device test (declared, off-B70 skip): real sycl::malloc_device /
q.memcpy, VRAM peak < 29 GiB, no OOM/Oops on full pipeline memory plan.

## 9. Attribution

Original code, Apache-2.0, derivative of xuan's VMM runtime
(src/runtime/vmm_pool.cpp, src/runtime/arena.cpp,
src/runtime/pinned_copy.cpp, https://github.com/yixuzang01-design/xuan).
Public information only; no ComfyUI code copied; no private files/keys/
personal data.
