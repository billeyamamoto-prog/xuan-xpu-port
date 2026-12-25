MODEL=/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3
TOK=/home/imbelliz/h3-intel/vendor/ComfyUI/comfy/text_encoders/qwen35_tokenizer
CLI=/tmp/xuan-xpu-p48/xpu-superbuild/build_sycl48/xpu_cli_runner/xpu_cli_runner
ARGS=(
  --model-dir "$MODEL"
  --dit-model diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors
  --qwen-model text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors
  --video-vae vae/minimax_h3_video_vae_fp16.safetensors
  --audio-vae vae/minimax_h3_audio_vae_fp32.safetensors
  --tokenizer-vocab "$TOK/vocab.json" --tokenizer-merges "$TOK/merges.txt"
  --prompt "hello world" --width 64 --height 64 --frames 8 --steps 1
  --seed 42 --seed-initial-latent --te-max-seq-len 256
  --use-real-modules --print-plan
)
