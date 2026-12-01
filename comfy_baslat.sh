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
cd ~/ComfyUI
nohup ~/venv-comfy/bin/python main.py --cpu --listen 127.0.0.1 --port 8188 \
  --bf16-unet --bf16-vae --bf16-text-enc --disable-auto-launch \
  --extra-model-paths-config /tmp/ceyo_yollar.yaml \
  --output-directory /tmp/comfy_cikti --temp-directory /tmp/comfy_gecici \
  > "$KOK/comfy.log" 2>&1 &
echo "ComfyUI başlatıldı (pid $!)"
