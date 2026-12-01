"""Modelleri Hugging Face'ten indirir.
  python model_indir.py turbo -> model/   (SD-Turbo + TAESD)
  python model_indir.py sd15  -> model15/ (SD 1.5 + LCM-LoRA)
"""
import os
import sys

from huggingface_hub import snapshot_download

tok = os.environ.get("HF_TOKEN") or None
hangi = sys.argv[1] if len(sys.argv) > 1 else "turbo"
if hangi == "turbo":
    snapshot_download("stabilityai/sd-turbo", local_dir="model/sd-turbo",
                      allow_patterns=["*.json", "*.txt", "*fp16.safetensors"], token=tok)
    snapshot_download("madebyollin/taesd", local_dir="model/taesd",
                      allow_patterns=["config.json", "diffusion_pytorch_model.safetensors"], token=tok)
else:
    snapshot_download("stable-diffusion-v1-5/stable-diffusion-v1-5", local_dir="model15/sd15",
                      allow_patterns=["*/*.json", "model_index.json", "*/*.txt", "*/*fp16.safetensors"], token=tok)
    snapshot_download("latent-consistency/lcm-lora-sdv1-5", local_dir="model15/lcm",
                      allow_patterns=["pytorch_lora_weights.safetensors"], token=tok)
print("İndirme tamam:", hangi)
