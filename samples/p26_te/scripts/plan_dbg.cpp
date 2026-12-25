#include "qwen3vl_encoder_xpu.hpp"
#include <cstdio>
int main(int argc,char**argv){
  xpu_qwen3vl::Qwen3VLEncoderXpu te; std::string err;
  if(!te.open_and_probe(argv[1], &err)){printf("probe fail %s\n", err.c_str()); return 1;}
  for (int ms : {64, 256, 1024, 6144}) { size_t p=te.plan_device_bytes(ms); printf("plan(%d)=%zu = %.3f GiB\n", ms, p, p/1073741824.0); }
  return 0;}
