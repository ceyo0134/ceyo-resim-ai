#!/usr/bin/env bash
# ComfyUI'yi (Anima için) arka planda başlatır. Sadece bu makineden erişilir (127.0.0.1).
set -uo pipefail
KOK=$(pwd)
mkdir -p model_anima/diffusion_models model_anima/text_encoders model_anima/vae loralar /tmp/comfy_cikti /tmp/comfy_gecici
cat > /tmp/ceyo_yollar.yaml <<Y
ceyo:
  base_path: $KOK
  diffusion_models: model_anima/diffusion_models
  text_encoders: model_anima/text_encoders
  vae: model_anima/vae
  loras: loralar
Y
# İşlemci bf16 destekliyorsa bf16 (yarı bellek), yoksa 32 bit (bf16 taklidi çok yavaş)
if grep -q -m1 'avx512_bf16\|amx_bf16' /proc/cpuinfo; then BF16="--bf16-unet --bf16-vae --bf16-text-enc"; else BF16=""; fi
echo "ComfyUI hesap: ${BF16:-fp32}"
cd ~/ComfyUI
nohup ~/venv-comfy/bin/python main.py --cpu --listen 127.0.0.1 --port 8188 \
  $BF16 --disable-auto-launch \
  --extra-model-paths-config /tmp/ceyo_yollar.yaml \
  --output-directory /tmp/comfy_cikti --temp-directory /tmp/comfy_gecici \
  > "$KOK/comfy.log" 2>&1 &
echo "ComfyUI başlatıldı (pid $!)"
