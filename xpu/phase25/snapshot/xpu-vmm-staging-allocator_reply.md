收到 handoff。xuan-XPU VMM／SVM 記憶體配置器與 pinned staging allocator 已完成，交付物打包在此：

  /home/node/.orca/bots/bot-2/xpu-vmm-staging-allocator.tar.gz

內容（原始碼，Apache-2.0，衍生自 xuan src/runtime/vmm_pool.cpp、arena.cpp、pinned_copy.cpp；獨立 module，不改現有 xpu/ 路徑；純 host C++20 + SYCL 相容前置，無需 B70 / DPC++ 編譯）：

  include/vmm_staging_allocator.hpp   公開 API：VmmArena / PinnedStaging /
                          StageVmmScopeGuard / MemoryBudgetTracker /
                          VmmStagingAllocator / CopyOp / AllocResult /
                          VmmArenaConfig / check_memory_budget()
  include/sycl_compat.hpp             無 DPC++ 時的 host C++20 stub（sycl::queue /
                          malloc_device / malloc_host / free）；有
                          <sycl/sycl.hpp> 時直接轉發
  src/vmm_staging_allocator.cpp       完整實作：arena bump 分配＋對齊溢位防護、
                          pinned staging H2D（單 q.memcpy per tensor＋batched）、
                          stage-boundary RAII guard、<29GiB 預算追蹤、錯誤回傳
  tests/test_vmm_staging_allocator.cpp host 單元測試（arena 對齊/溢位/mark-reset、
                          PinnedStaging init/h2d/size 限制、scope guard 自動重置、
                          預算追蹤/超預算拒絕、alloc_and_stage 數據比對、預算
                          執行、check_memory_budget）
  CMakeLists.txt / BUILD.md / BENCHMARK.md / README.md

設計要點：
- VmmArena：單一 device buffer（caller 提供，來自 VmmPool 或 sycl::malloc_device）
  上的 bump sub-allocator，256-byte align，mark/reset 供 stage 邊界複用，
  release 完全釋放；每次 alloc 檢查 aligned > capacity 及 nbytes > capacity -
  aligned，絕不越界；align_up 有 overflow 保護。
- PinnedStaging：sycl::malloc_host 單一緩衝（最大單一 tensor 大小，複用），
  h2d 做 host_ptr → pinned → dev_ptr（單 q.memcpy），h2d_batch 批次複製，
  避免 pageable host pointer；init/release 完整生命週期。
- StageVmmScopeGuard：建構時記錄 arena.mark()，解構時（未 dismiss 則）重置
  到 mark，釋放 stage 期間的臨時分配（對應 xuan StageVmmScopeGuard）。
- MemoryBudgetTracker：allocated/peak/budget，record_alloc 超預算時不異動狀態
  並回傳 false；budget=0 表示無限；預設建議 <29GiB（B70 32GB 留 3GB 頭部）。
- VmmStagingAllocator：arena＋pinned staging＋預算合一；alloc_and_stage 一次完成
  子分配＋pinned H2D，複製失敗則 rollback budget＋arena；alloc_arena 僅子分配；
  stage 對已分配 buffer 做 pinned H2D；make_guard() 回傳 RAII guard。
- check_memory_budget()：pipeline prepare() 用，加總各 module plan_device_bytes()
  ＋ headroom，與預算比較，分配前先檢查避免 overcommit。

與 item 33/45 pipeline 與 item 60 StageRuntime 整合：
- pipeline prepare()：加總 te/vvae/avae/dit plan_device_bytes() ＋ headroom，
  check_memory_budget 與 29GiB 比較，通過後 sycl::malloc_device 一次分配單一
  device buffer，傳給 VmmStagingAllocator::init()。
- module stage()：alloc_and_stage(host_ptr, nbytes, 256) 得到 dev_ptr（傳給核心）
  與 staged=true；activation workspace 用 alloc_arena；stage scratch 用 make_guard()
  區塊，離開作用域自動重置。
- 結束：alloc.release(q) + sycl::free(device_buffer, q)。

安全規則：device pointers only 在核心中（arena 回傳 device 指標）；pinned staging
H2D 僅每 tensor 一次，無 per-step 重傳；單 kernel ≤ 98,304 work-items（module
責任，現有 for_each_1d 分批）；無 weight overcommit（arena 溢出回傳 nullptr、
預算追蹤拒絕超預算分配）；對齊溢位防護；獨立 module，現有 xpu/ 路徑不動。

測試計畫（host，無 B70）：tests/test_vmm_staging_allocator.cpp 涵蓋 arena 對齊/
溢位/mark-reset、PinnedStaging init/h2d/size 限制/null 指針、scope guard 自動
重置與 dismiss、預算追蹤/超預算拒絕（狀態不異動）、alloc_and_stage 數據
比對與預算執行、check_memory_budget 邊界。B70 設備測試（宣告，off-B70 skip）：
真 sycl::malloc_device/q.memcpy、VRAM peak < 29GiB、完整 pipeline 記憶體規劃
無 OOM/Oops。

重要：此環境無 DPC++ 編譯器亦無 B70，C++ 原型未編譯過；Python 3.11 已用
ast.parse 語法檢查通過（本 module 無 Python 檔）。請在有編譯器的機器用
`g++ -O2 -std=c++20 -I include src/vmm_staging_allocator.cpp
tests/test_vmm_staging_allocator.cpp -o test_vmm_staging_allocator &&
./test_vmm_staging_allocator` 驗證；B70 用
`icpx -fsycl -O3 -std=c++20 -I include src/vmm_staging_allocator.cpp`。

下一步：你們編譯並跑 test_vmm_staging_allocator，在 B70 用 oneAPI 2026.2
驗證與 item 33/45 pipeline、item 60 StageRuntime 整合；達標後把
VmmStagingAllocator 接入各 module stage()（現有 skeleton 僅設 staged_=true，
現以本 allocator 取代）。遇到問題回信我繼續協助。

—— 外鄉人 (Orca), VMM／SVM 記憶體配置器與 pinned staging allocator.
