#!/bin/bash
# p14_quick.sh T H W [seed] — gold + xpu + compare at one shape.
T=$1; H=$2; W=$3; SEED=${4:-1}
D=/tmp/xuan-xpu-p14/data; WK=/tmp/xuan-xpu-p14/work; B=/tmp/xuan-xpu-p14/build
PY=~/h3-intel/.venv-xpu/bin/python
tag=${T}x${H}x${W}
$PY $WK/p14_make_input.py video $T $H $W $SEED $D/in_${tag}.bin >/dev/null
if [ ! -f $D/gold_${tag}.npz ]; then (cd /home/imbelliz/h3-intel/vendor/ComfyUI && PYTHONPATH=. $PY $WK/p14_gold.py encode $D/gold_${tag}.npz --t $T --h $H --w $W --seed $SEED >/dev/null 2>&1); fi
$B/p14_driver encode --ckpt $D/vae_encoder_f32.safetensors --in $D/in_${tag}.bin --t $T --h $H --w $W --out $D/xpu_${tag}.bin > $D/drv_${tag}.log 2>&1
tail -1 $D/drv_${tag}.log
echo "$tag: $($PY $WK/p14_compare.py $D/xpu_${tag}.bin $D/gold_${tag}.npz $D/cmp_${tag}.npy | grep -E "relL2|maxabs" | tr "\n" " ")"
