"""SD-Turbo (fp16 dosyaları) ve TAESD'yi Hugging Face'ten model/ klasörüne indirir."""
import os

from huggingface_hub import snapshot_download

tok = os.environ.get("HF_TOKEN") or None
snapshot_download(
    "stabilityai/sd-turbo",
    local_dir="model/sd-turbo",
    allow_patterns=["*.json", "*.txt", "*fp16.safetensors"],
    token=tok,
)
snapshot_download(
    "madebyollin/taesd",
    local_dir="model/taesd",
    allow_patterns=["config.json", "diffusion_pytorch_model.safetensors"],
    token=tok,
)
print("İndirme tamam")
