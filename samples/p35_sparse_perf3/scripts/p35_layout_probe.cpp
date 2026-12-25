#include <cstddef>
#include <cstdio>
#include "attn_sparse_xpu.hpp"
using namespace xpu_sparse_attn;
int main(){
  std::printf("sizeof(SparseAttnStats)=%zu\n", sizeof(SparseAttnStats));
  std::printf("offsetof(kv_fresh_stages)=%zu offsetof(block_kv_used)=%zu offsetof(selected_tokens)=%zu offsetof(tail_tokens)=%zu offsetof(span_orig_sum_pm)=%zu\n",
     offsetof(SparseAttnStats,kv_fresh_stages), offsetof(SparseAttnStats,block_kv_used),
     offsetof(SparseAttnStats,selected_tokens), offsetof(SparseAttnStats,tail_tokens), offsetof(SparseAttnStats,span_orig_sum_pm));
  SparseAttnConfig c; c.D=128; c.topk_ratio=0.10f;
  for (int S : {128, 256, 1024, 37740}) for (int H : {1, 2, 32}) {
    if (S==128 && H!=1) continue; if (S==256 && H!=2) continue;
    c.block_kv=64; c.spark_reblock=false;
    size_t a = sparse_workspace_bytes(S,S,H,c);
    c.block_kv=128; c.spark_reblock=false;
    size_t b = sparse_workspace_bytes(S,S,H,c);
    c.block_kv=128; c.topk_ratio=0.05f; c.spark_reblock=false;
    size_t b2 = sparse_workspace_bytes(S,S,H,c);
    c.topk_ratio=0.10f; c.spark_reblock=true;
    size_t d = sparse_workspace_bytes(S,S,H,c);
    c.block_kv=64; size_t e = sparse_workspace_bytes(S,S,H,c);
    std::printf("S=%d H=%d ws(b64)=%zu ws(b128,r.10)=%zu ws(b128,r.05->64)=%zu ws(b128,rb)=%zu ws(b64,rb)=%zu stats_off(%zu)=%zu\n",
       S,H,a,b,b2,d,e, (size_t)256, sparse_stats_offset(S,S,H,c));
  }
  c.block_kv=128; c.topk_ratio=0.10f; int e1=sparse_effective_block_kv(c);
  c.topk_ratio=0.05f; int e2=sparse_effective_block_kv(c);
  c.topk_ratio=0.20f; int e3=sparse_effective_block_kv(c);
  c.block_kv=64; int e4=sparse_effective_block_kv(c);
  std::printf("eff(128,0.10)=%d eff(128,0.05)=%d eff(128,0.20)=%d eff(64,0.05)=%d\n", e1,e2,e3,e4);
  return 0;
}
