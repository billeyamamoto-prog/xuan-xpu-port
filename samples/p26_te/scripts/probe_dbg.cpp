#include "qwen3vl_encoder_xpu.hpp"
#include <cstdio>
int main(int argc,char**argv){
  xpu_qwen3vl::Qwen3VLEncoderXpu te; std::string err="<unset>";
  bool ok=te.open_and_probe(argv[1], &err);
  std::printf("ok=%d err=[%s]\n",(int)ok,err.c_str());
  if(ok){auto&c=te.config(); std::printf("layers=%d hidden=%d q=%d kv=%d inter=%d heads=%d kvh=%d hd=%d vocab=%d gs=%d mode=%s\n",c.num_hidden_layers,c.hidden_size,c.q_dim,c.kv_dim,c.intermediate_size,c.num_heads,c.num_kv_heads,c.head_dim,c.vocab_size,c.convrot_groupsize,c.te_output_mode.c_str());
    size_t p=te.plan_device_bytes(256); std::printf("plan(256)=%zu bytes = %.3f GiB\n", p, p/1073741824.0);}
  return 0;}
