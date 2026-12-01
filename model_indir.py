"""Modelleri Hugging Face'ten indirir.
  python model_indir.py turbo -> model/   (SD-Turbo + TAESD)
  python model_indir.py sd15  -> model15/ (SD 1.5 + LCM-LoRA)
  python model_indir.py sdxl  -> model_xl/ (Illustrious-XL v0.1 bf16 + DMD2 + TAESDXL)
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
elif hangi == "sdxl":
    import shutil

    import torch
    from diffusers import UNet2DConditionModel
    from huggingface_hub import hf_hub_download
    from transformers import CLIPTextModel, CLIPTextModelWithProjection

    src, dst = "/tmp/ill", "model_xl/ill"
    snapshot_download("OnomaAIResearch/Illustrious-xl-early-release-v0", local_dir=src,
                      allow_patterns=["model_index.json", "*/*.json", "*/*.txt", "*/*.safetensors"], token=tok)
    os.makedirs(dst, exist_ok=True)
    shutil.copy(f"{src}/model_index.json", dst)
    for d in ("scheduler", "tokenizer", "tokenizer_2", "vae"):
        shutil.copytree(f"{src}/{d}", f"{dst}/{d}", dirs_exist_ok=True)
    # Ağırlıkları tek tek bf16'ya çevir (RAM az, hepsini birden açmıyoruz)
    u = UNet2DConditionModel.from_pretrained(src, subfolder="unet", torch_dtype=torch.bfloat16)
    u.save_pretrained(f"{dst}/unet")
    del u
    shutil.rmtree(f"{src}/unet")
    t = CLIPTextModel.from_pretrained(src, subfolder="text_encoder", torch_dtype=torch.bfloat16)
    t.save_pretrained(f"{dst}/text_encoder")
    del t
    t = CLIPTextModelWithProjection.from_pretrained(src, subfolder="text_encoder_2", torch_dtype=torch.bfloat16)
    t.save_pretrained(f"{dst}/text_encoder_2")
    del t
    shutil.rmtree(src)
    hf_hub_download("tianweiy/DMD2", "dmd2_sdxl_4step_lora_fp16.safetensors", local_dir="model_xl/dmd2", token=tok)
    snapshot_download("madebyollin/taesdxl", local_dir="model_xl/taesdxl",
                      allow_patterns=["config.json", "diffusion_pytorch_model.safetensors"], token=tok)
    for kok, dirs, _ in os.walk("model_xl"):
        if ".cache" in dirs:
            shutil.rmtree(os.path.join(kok, ".cache"))
else:
    snapshot_download("stable-diffusion-v1-5/stable-diffusion-v1-5", local_dir="model15/sd15",
                      allow_patterns=["*/*.json", "model_index.json", "*/*.txt", "*/*fp16.safetensors"], token=tok)
    snapshot_download("latent-consistency/lcm-lora-sdv1-5", local_dir="model15/lcm",
                      allow_patterns=["pytorch_lora_weights.safetensors"], token=tok)
print("İndirme tamam:", hangi)
