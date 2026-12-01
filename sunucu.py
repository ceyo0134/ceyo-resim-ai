"""Ceyo Resim AI sunucusu (CPU).

Modeller:
  turbo : SD-Turbo (SD 2.1 tabanlı), 1-4 adım, çok hızlı. SD 2.x LoRA'ları buna takılır.
  sd15  : SD 1.5 + LCM-LoRA, 2-8 adım. SD 1.5 LoRA'ları buna takılır.
  sdxl  : Illustrious-XL v0.1 + DMD2, 2-8 adım, yavaş. SDXL/Illustrious/Pony LoRA'ları buna takılır.
          Sunucu açılınca arka planda repodan indirilir.
  anima : Anima-Turbo v1.1 (CircleStone Labs, 2B), ComfyUI ile çalışır, 8 adım. Anima LoRA'ları buna takılır.

Giriş: İstek GitHub token'ı ile gelir; token bu repoya yazma (push) yetkisine sahipse
kabul edilir. Token kaydedilmez, sadece hash'i 10 dk bellekte tutulur.

LoRA'lar loralar/ klasöründe durur ve repodaki "loralar" release'ine yedeklenir,
böylece sunucu kapanıp açılınca kaybolmaz.
"""
import base64
import gc
import hashlib
import io
import json
import os
import random
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
from diffusers import AutoencoderTiny, AutoPipelineForText2Image, LCMScheduler, StableDiffusionXLPipeline
from safetensors import safe_open

# ---------------------------------------------------------------- bildirim (Web Push)
# Her açılışta yeni anahtar üretilir; site açılınca kendini yeniden kaydeder.
try:
    from cryptography.hazmat.primitives import serialization
    from py_vapid import Vapid01
    from pywebpush import WebPushException, webpush

    VAPID = Vapid01()
    VAPID.generate_keys()
    VAPID_ACIK = base64.urlsafe_b64encode(VAPID.public_key.public_bytes(
        serialization.Encoding.X962, serialization.PublicFormat.UncompressedPoint)).rstrip(b"=").decode()
except Exception as _e:  # noqa: BLE001
    print("Bildirim kapalı:", _e, flush=True)
    VAPID = None
    VAPID_ACIK = ""
ABONELER = {}  # endpoint -> abonelik


def bildir(veri):
    """Kayıtlı tarayıcılara 'resim hazır' bildirimi gönderir (resmin kendisi değil, sadece iş numarası)."""
    if not VAPID:
        return
    for ep, abone in list(ABONELER.items()):
        try:
            webpush(abone, json.dumps(veri), vapid_private_key=VAPID,
                    vapid_claims={"sub": "mailto:ceyo-resim-ai@users.noreply.github.com"}, ttl=3600)
        except WebPushException as e:
            if getattr(e, "response", None) is not None and e.response.status_code in (404, 410):
                ABONELER.pop(ep, None)
            print("Bildirim gönderilemedi:", str(e)[:120], flush=True)
        except Exception as e:  # noqa: BLE001
            print("Bildirim hatası:", str(e)[:120], flush=True)

REPO = os.environ.get("GITHUB_REPOSITORY", "ceyo0134/ceyo-resim-ai")
PORT = int(os.environ.get("PORT", "8000"))
LORA_DIR = "loralar"
os.makedirs(LORA_DIR, exist_ok=True)
torch.set_num_threads(os.cpu_count() or 4)


def ram_gb():
    try:
        with open("/proc/meminfo") as f:
            return int(f.readline().split()[1]) / 1024 / 1024
    except Exception:  # noqa: BLE001
        return 16


def bf16_var():
    try:
        with open("/proc/cpuinfo") as f:
            c = f.read()
        return "avx512_bf16" in c or "amx_bf16" in c
    except Exception:  # noqa: BLE001
        return False


# İşlemci bf16 destekliyorsa modeller bf16 çalışır: yarı bellek, daha hızlı.
DT = torch.bfloat16 if (bf16_var() and os.environ.get("FP32") != "1") else torch.float32
YB = DT == torch.bfloat16
# Bellekte tahmini yer (GB). Bütçe aşılırsa eski model bellekten atılır.
# SDXL her zaman bf16 (32 bit'te ~14 GB tutar, sığmaz).
BOYUT_GB = {"turbo": 2.9 if YB else 5.4, "sd15": 3.6 if YB else 6.0, "sdxl": 7.3 if YB else 13.0,
            "anima": 7.0 if YB else 11.0}
COMFY = "http://127.0.0.1:8188"
COMFY_CIKTI = os.environ.get("COMFY_CIKTI", "/tmp/comfy_cikti")
BUTCE = ram_gb() - 1.5
print(f"RAM: {ram_gb():.1f} GB, hesap: {'bf16' if YB else 'fp32'}", flush=True)

KILIT = threading.Lock()
BOYUTLAR = {
    "turbo": {"kare": (512, 512), "dikey": (512, 768), "yatay": (768, 512)},
    "sd15": {"kare": (512, 512), "dikey": (512, 768), "yatay": (768, 512)},
    "sdxl": {"kare": (768, 768), "dikey": (640, 896), "yatay": (896, 640)},
    "anima": {"kare": (640, 640), "dikey": (512, 768), "yatay": (768, 512)},
}
ADIM = {"turbo": (1, 4, 1), "sd15": (2, 8, 4), "sdxl": (2, 8, 4), "anima": (4, 12, 6)}  # min, max, varsayılan
REHBER = {"turbo": 0.0, "sd15": 1.0, "sdxl": 0.0, "anima": 1.0}
MODEL_ICIN = {"sd1": "sd15", "sd2": "turbo", "sdxl": "sdxl", "anima": "anima"}
pipes = {}
XL = {"durum": "bekliyor", "mesaj": ""}
ANIMA = {"durum": "bekliyor", "mesaj": ""}


# ---------------------------------------------------------------- modeller
def yukle(tur):
    t = time.time()
    if tur == "turbo":
        p = AutoPipelineForText2Image.from_pretrained("model/sd-turbo", variant="fp16", torch_dtype=DT)
        hizli = "model/taesd"
    elif tur == "sd15":
        p = AutoPipelineForText2Image.from_pretrained("model15/sd15", variant="fp16", torch_dtype=DT)
        p.scheduler = LCMScheduler.from_config(p.scheduler.config)
        p.load_lora_weights("model15/lcm", weight_name="pytorch_lora_weights.safetensors", adapter_name="lcm")
        p.fuse_lora(lora_scale=1.0)  # LCM modele gömülür: her adımda ek yük olmaz
        p.unload_lora_weights()
        hizli = "model/taesd"
    else:
        # bf16 destekli işlemcide bf16; değilse 32 bit (bf16 taklidi 10 kat yavaş)
        p = StableDiffusionXLPipeline.from_pretrained("model_xl/ill", torch_dtype=DT)
        p.scheduler = LCMScheduler.from_config(p.scheduler.config)
        p.load_lora_weights("model_xl/dmd2", weight_name="dmd2_sdxl_4step_lora_fp16.safetensors", adapter_name="dmd2")
        p.fuse_lora(lora_scale=1.0)
        p.unload_lora_weights()
        hizli = "model_xl/taesdxl"
    p.set_progress_bar_config(disable=True)
    p._vae_tam = p.vae
    p._vae_hizli = AutoencoderTiny.from_pretrained(hizli, torch_dtype=p.unet.dtype)
    p.vae = p._vae_hizli
    p._loralar = set()
    print(f"Model yüklendi: {tur} ({time.time() - t:.1f} sn)", flush=True)
    return p


def comfy_istek(yol, veri=None, zaman=30):
    req = urllib.request.Request(COMFY + yol, data=None if veri is None else json.dumps(veri).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=zaman) as r:
        govde = r.read()
    try:
        return json.loads(govde or b"{}")
    except ValueError:
        return govde


def comfy_yeniden():
    """ComfyUI'yi kapatıp yeniden açar: belleği kesin boşaltmanın yolu."""
    subprocess.run(["pkill", "-f", "ComfyUI/main.py"], capture_output=True)
    subprocess.run(["pkill", "-f", "main.py --cpu"], capture_output=True)
    time.sleep(2)
    subprocess.run(["bash", "comfy_baslat.sh"], capture_output=True)
    for _ in range(60):
        try:
            comfy_istek("/system_stats", zaman=5)
            return
        except Exception:  # noqa: BLE001
            time.sleep(2)


def pipe_al(tur):
    """KILIT içindeyken çağrılır."""
    if tur not in pipes:
        if tur == "sdxl" and XL["durum"] != "hazir":
            raise ValueError("SDXL hazır değil: " + (XL["mesaj"] or "repodan iniyor, biraz bekle"))
        if tur == "anima" and ANIMA["durum"] != "hazir":
            raise ValueError("Anima hazır değil: " + (ANIMA["mesaj"] or "repodan iniyor, biraz bekle"))
        while pipes and sum(BOYUT_GB[x] for x in pipes) + BOYUT_GB[tur] > BUTCE:
            atilan = next(iter(pipes))
            del pipes[atilan]
            if atilan == "anima":
                comfy_yeniden()
            gc.collect()
            print(f"Bellek için bırakıldı: {atilan}", flush=True)
        pipes[tur] = "comfy" if tur == "anima" else yukle(tur)
    return pipes[tur]


def anima_hazirla():
    """Anima dosyalarını repodan indirir, ComfyUI'nin açılmasını bekler (arka planda)."""
    if not os.path.isfile("model_anima/diffusion_models/anima-turbo-v1.1.safetensors"):
        ANIMA.update(durum="iniyor", mesaj="repodan iniyor (1-2 dk)")
        r = subprocess.run(["bash", "anima_getir.sh"], capture_output=True, text=True)
        if r.returncode != 0:
            ANIMA.update(durum="yok", mesaj="Anima repoda kurulu değil (anima-kur workflow'unu çalıştır)"
                         if r.returncode == 2 else "Anima indirilemedi")
            print("Anima indirilemedi:", r.stdout[-300:], r.stderr[-300:], flush=True)
            return
    ANIMA.update(durum="iniyor", mesaj="ComfyUI açılıyor")
    for _ in range(150):
        try:
            comfy_istek("/system_stats", zaman=5)
            ANIMA.update(durum="hazir", mesaj="")
            print("Anima hazır", flush=True)
            return
        except Exception:  # noqa: BLE001
            time.sleep(2)
    ANIMA.update(durum="yok", mesaj="ComfyUI açılamadı")


def anima_ciz(prompt, adim, w, h, tohum, lora, agirlik, is_id=None):
    """ComfyUI'ye iş gönderir, resmi alır, ComfyUI'nin diske yazdığı kopyayı hemen siler."""
    model = ["1", 0]
    wf = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "anima-turbo-v1.1.safetensors", "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen_3_06b_base.safetensors", "type": "stable_diffusion"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "qwen_image_vae.safetensors"}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["2", 0]}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["2", 0]}},
        "6": {"class_type": "EmptyLatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["3", 0]}},
        "9": {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": "ceyo"}},
    }
    if lora:
        wf["10"] = {"class_type": "LoraLoaderModelOnly",
                    "inputs": {"model": ["1", 0], "lora_name": lora + ".safetensors", "strength_model": agirlik}}
        model = ["10", 0]
    wf["7"] = {"class_type": "KSampler", "inputs": {
        "model": model, "positive": ["4", 0], "negative": ["5", 0], "latent_image": ["6", 0],
        "seed": tohum, "steps": adim, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}}
    try:
        pid = comfy_istek("/prompt", {"prompt": wf, "client_id": "ceyo"})["prompt_id"]
    except urllib.error.HTTPError as e:
        print("ComfyUI reddetti:", e.read()[:500], flush=True)
        raise ValueError("Anima isteği reddedildi") from e
    for _ in range(900):  # en fazla 15 dk
        time.sleep(1)
        if is_id in IPTAL:
            comfy_istek("/interrupt", {})
            raise Iptal()
        gecmis = comfy_istek("/history/" + pid).get(pid)
        if not gecmis:
            continue
        durum = gecmis.get("status", {})
        if durum.get("status_str") == "error":
            print("ComfyUI hata:", json.dumps(durum.get("messages", []))[-800:], flush=True)
            raise ValueError("Anima çizerken hata verdi")
        resimler = gecmis.get("outputs", {}).get("9", {}).get("images", [])
        if resimler:
            bilgi = resimler[0]
            yol = os.path.join(COMFY_CIKTI, bilgi.get("subfolder", ""), bilgi["filename"])
            with open(yol, "rb") as f:
                veri = f.read()
            os.remove(yol)  # resim sunucuda kalmaz
            try:
                comfy_istek("/history", {"delete": [pid]})
            except Exception:  # noqa: BLE001
                pass
            from PIL import Image
            return Image.open(io.BytesIO(veri)).convert("RGB")
    try:
        comfy_istek("/interrupt", {})
    except Exception:  # noqa: BLE001
        pass
    raise ValueError("Anima 15 dakikada bitiremedi, iptal edildi. Daha küçük boyut ya da az adım dene.")


def xl_hazirla():
    """SDXL dosyalarını repodaki release'ten indirir (arka planda)."""
    if os.path.isdir("model_xl/ill/unet"):
        XL.update(durum="hazir", mesaj="")
        return
    XL.update(durum="iniyor", mesaj="repodan iniyor (1-3 dk)")
    t = time.time()
    r = subprocess.run(["bash", "xl_getir.sh"], capture_output=True, text=True)
    if r.returncode == 0 and os.path.isdir("model_xl/ill/unet"):
        XL.update(durum="hazir", mesaj="")
        print(f"SDXL hazır ({time.time() - t:.0f} sn)", flush=True)
    else:
        XL.update(durum="yok", mesaj="SDXL repoda kurulu değil (sdxl-kur workflow'unu çalıştır)" if r.returncode == 2
                  else "SDXL indirilemedi")
        print("SDXL indirilemedi:", r.stdout[-300:], r.stderr[-300:], flush=True)


# ---------------------------------------------------------------- loralar
LORALAR = {}  # ad -> {ad, taban, tetik, mb, kaynak}
YUKLEMELER = {}  # parça parça yüklenen dosyalar: id -> {başlangıç: boyut}
ISLER = {}  # iş id -> {durum, mesaj}


def guvenli_ad(s):
    s = re.sub(r"[^a-zA-Z0-9_]+", "_", s).strip("_").lower()[:40]
    return s or "lora"


def taban_bul(yol):
    """LoRA'nın hangi model için yapıldığını dosyadan anlar: sd1, sd2, sdxl, flux, bilinmiyor."""
    with safe_open(yol, "pt") as f:
        meta = f.metadata() or {}
        keys = list(f.keys())
        bm = (meta.get("ss_base_model_version") or meta.get("modelspec.architecture") or "").lower()
        if "xl" in bm or any("te2" in k or "text_encoder_2" in k for k in keys):
            return "sdxl"
        if "flux" in bm or any(("single_blocks" in k or "double_blocks" in k or "single_transformer" in k) for k in keys):
            return "flux"
        if "anima" in bm or "cosmos" in bm or any(
                ("cross_attn" in k and ("k_proj" in k or "q_proj" in k) and "blocks" in k) or "llm_adapter" in k
                for k in keys):
            return "anima"
        for k in keys:
            if "attn2" in k and "to_k" in k and any(x in k for x in ("lora_down", "lora_A", "lora.down")):
                n = f.get_slice(k).get_shape()[-1]
                return {768: "sd1", 1024: "sd2", 2048: "sdxl", 4096: "flux"}.get(n, "bilinmiyor")
        if "v2" in bm:
            return "sd2"
        if "v1" in bm:
            return "sd1"
    return "bilinmiyor"


YAYGIN = {"1girl", "1boy", "solo", "smile", "simple background", "white background", "looking at viewer",
          "open mouth", "monochrome", "upper body", "full body", "standing", "blush", "short hair", "long hair"}


def tetik_bul(yol):
    """Eğitim etiketlerinden tetik kelimeyi tahmin eder (en sık geçen, yaygın olmayan etiket)."""
    try:
        with safe_open(yol, "pt") as f:
            meta = f.metadata() or {}
        sayim = {}
        for d in json.loads(meta.get("ss_tag_frequency") or "{}").values():
            for k, v in d.items():
                k = k.strip()
                sayim[k] = sayim.get(k, 0) + v
        for k, _ in sorted(sayim.items(), key=lambda x: -x[1])[:3]:
            if k.lower() not in YAYGIN:
                return k
    except Exception:  # noqa: BLE001
        pass
    return ""


def lora_kaydet(ad, yol, tetik="", kaynak=""):
    taban = taban_bul(yol)
    if taban == "flux":
        os.remove(yol)
        raise ValueError("Bu LoRA FLUX için yapılmış, burada çalışmaz. SD 1.5 ya da SDXL/Illustrious LoRA'sı seç.")
    if not tetik.strip():
        tetik = tetik_bul(yol)
    bilgi = {
        "ad": ad, "taban": taban if taban in ("sd2", "sdxl", "anima") else "sd1", "tetik": tetik.strip()[:200],
        "mb": round(os.path.getsize(yol) / 1e6, 1), "kaynak": kaynak,
    }
    with open(os.path.join(LORA_DIR, ad + ".json"), "w") as f:
        json.dump(bilgi, f, ensure_ascii=False)
    LORALAR[ad] = bilgi
    threading.Thread(target=release_yukle, args=(ad,), daemon=True).start()
    return bilgi


import lora_kasa  # noqa: E402

KASA_ANAHTAR = lora_kasa.anahtar()
KASA_KILIT = threading.Lock()


KASA_DURUM = {"yedeklenmedi": 0}


def release_yukle(ad):
    """LoRA'yı repoya ŞİFRELİ yedekler (adı da gizli) ve doğrular. Olmazsa 3 kez daha dener."""
    if not KASA_ANAHTAR or os.path.exists(os.path.join(LORA_DIR, ".sifre_yanlis")):
        return
    for deneme in range(4):
        try:
            with KASA_KILIT:
                lora_kasa.koy(ad, LORALAR.get(ad, {}), KASA_ANAHTAR)
                if lora_kasa.dogrula(ad, KASA_ANAHTAR):
                    print("Bir LoRA şifreli yedeklendi ve doğrulandı", flush=True)  # ad loglanmaz
                    return
        except Exception as e:  # noqa: BLE001
            print("LoRA yedekleme denemesi başarısız:", type(e).__name__, flush=True)
        time.sleep(15 * (deneme + 1))
    KASA_DURUM["yedeklenmedi"] += 1


def release_sil(ad):
    if not KASA_ANAHTAR:
        return
    try:
        with KASA_KILIT:
            lora_kasa.kaldir(ad, KASA_ANAHTAR)
    except Exception as e:  # noqa: BLE001
        print("LoRA kasadan silinemedi:", type(e).__name__, flush=True)


def loralari_oku():
    for dosya in sorted(os.listdir(LORA_DIR)):
        if not dosya.endswith(".safetensors"):
            continue
        ad = dosya[:-12]
        yol = os.path.join(LORA_DIR, dosya)
        try:
            with open(os.path.join(LORA_DIR, ad + ".json")) as f:
                LORALAR[ad] = json.load(f)
        except Exception:  # noqa: BLE001
            t = taban_bul(yol)
            LORALAR[ad] = {"ad": ad, "taban": t if t in ("sd2", "sdxl", "anima") else "sd1", "tetik": tetik_bul(yol),
                           "mb": round(os.path.getsize(yol) / 1e6, 1), "kaynak": ""}
    print(f"{len(LORALAR)} LoRA bulundu", flush=True)  # sadece sayı, adlar loglanmaz


def link_coz(url, civitai_anahtar=""):
    """Sayfa linkini doğrudan indirme linkine çevirir. (indirme_url, önerilen_ad, tetik)"""
    url = url.strip()
    if "huggingface.co" in url and "/blob/" in url:
        url = url.replace("/blob/", "/resolve/")
    ad, tetik = "", ""
    m = re.search(r"civitai\.com/models/(\d+)", url)
    if m:
        q = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        api = f"https://civitai.com/api/v1/models/{m.group(1)}"
        d = json.load(urllib.request.urlopen(urllib.request.Request(api, headers={"User-Agent": "Mozilla/5.0"}), timeout=30))
        surumler = d.get("modelVersions") or []
        sv = None
        if q.get("modelVersionId"):
            sv = next((v for v in surumler if str(v.get("id")) == q["modelVersionId"][0]), None)
        sv = sv or (surumler[0] if surumler else None)
        if not sv:
            raise ValueError("Civitai'de sürüm bulunamadı")
        base = (sv.get("baseModel") or "").lower()
        if "flux" in base or "sd 3" in base or "hunyuan" in base or "wan" in base or "qwen" in base:
            raise ValueError(f"Bu LoRA '{sv.get('baseModel')}' için, burada çalışmaz. SD 1.5 ya da SDXL/Illustrious olanı seç.")
        url = sv.get("downloadUrl") or f"https://civitai.com/api/download/models/{sv['id']}"
        ad = d.get("name", "")
        tetik = ", ".join(sv.get("trainedWords") or [])
    elif "civitai.com/api/download" not in url and "civitai.com" in url:
        raise ValueError("Civitai linki anlaşılamadı; model sayfasının linkini yapıştır.")
    if "civitai.com" in url and civitai_anahtar:
        url += ("&" if "?" in url else "?") + "token=" + urllib.parse.quote(civitai_anahtar)
    if not ad:
        ad = os.path.basename(urllib.parse.urlparse(url).path).rsplit(".", 1)[0]
    return url, ad, tetik


def indir(url, hedef):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        r = urllib.request.urlopen(req, timeout=60)
    except urllib.error.HTTPError as e:
        if e.code in (401, 403) and "civitai" in url:
            raise ValueError("Civitai bu LoRA için API anahtarı istiyor. Anahtar kutusunu doldur.") from e
        raise ValueError(f"İndirilemedi (HTTP {e.code})") from e
    with r, open(hedef + ".part", "wb") as f:
        if "text/html" in r.headers.get("Content-Type", ""):
            raise ValueError("Link bir sayfa açtı, dosya değil. Doğrudan indirme linki ver.")
        n = 0
        while True:
            parca = r.read(1 << 20)
            if not parca:
                break
            n += len(parca)
            if n > 1_500_000_000:
                raise ValueError("Dosya çok büyük (1,5 GB üstü)")
            f.write(parca)
    os.replace(hedef + ".part", hedef)


def ekle_is(is_id, url, ad, tetik, anahtar):
    yol = None
    try:
        ISLER[is_id] = {"durum": "calisiyor", "mesaj": "Link çözülüyor..."}
        indirme, onerilen, civ_tetik = link_coz(url, anahtar)
        ad = guvenli_ad(ad or onerilen)
        while ad in LORALAR:
            ad = ad[:36] + "_" + uuid.uuid4().hex[:3]
        ISLER[is_id]["mesaj"] = "İndiriliyor..."
        yol = os.path.join(LORA_DIR, ad + ".safetensors")
        indir(indirme, yol)
        try:
            bilgi = lora_kaydet(ad, yol, tetik or civ_tetik, url)
        except ValueError:
            raise
        except Exception as e:  # noqa: BLE001
            raise ValueError("Dosya .safetensors LoRA'sı değil gibi") from e
        ISLER[is_id] = {"durum": "bitti", "mesaj": f"Eklendi: {ad}", "lora": bilgi}
    except Exception as e:  # noqa: BLE001
        if yol and os.path.exists(yol) and not (ad in LORALAR):
            os.remove(yol)
        if not isinstance(e, ValueError):
            print("LoRA ekleme hatası:", repr(e), flush=True)
        ISLER[is_id] = {"durum": "hata", "mesaj": str(e)[:200] if isinstance(e, ValueError) else "Eklenemedi: " + str(e)[:150]}


def lora_sil(ad):
    if ad not in LORALAR:
        raise ValueError("Böyle bir LoRA yok")
    with KILIT:
        for p in pipes.values():
            if ad in p._loralar:
                try:
                    p.delete_adapters("l_" + ad)
                except Exception:  # noqa: BLE001
                    pass
                p._loralar.discard(ad)
    for uzanti in (".safetensors", ".json"):
        try:
            os.remove(os.path.join(LORA_DIR, ad + uzanti))
        except FileNotFoundError:
            pass
    LORALAR.pop(ad, None)
    threading.Thread(target=release_sil, args=(ad,), daemon=True).start()


# ---------------------------------------------------------------- çizim
def ciz(istek, basladi=None, is_id=None):
    prompt = str(istek.get("prompt", "")).strip()[:600]
    if not prompt:
        raise ValueError("Bir şey yaz")
    lora = istek.get("lora") or None
    bilgi = LORALAR.get(lora) if lora else None
    if lora and not bilgi:
        raise ValueError("LoRA bulunamadı, listeyi yenile")
    if bilgi:
        tur = MODEL_ICIN.get(bilgi["taban"], "sd15")
    else:
        tur = istek.get("model") if istek.get("model") in ("sd15", "sdxl", "anima") else "turbo"
    amin, amax, avars = ADIM[tur]
    try:
        adim = max(amin, min(amax, int(istek.get("adim", avars))))
    except (TypeError, ValueError):
        adim = avars
    try:
        agirlik = max(0.0, min(2.0, float(istek.get("agirlik", 0.8))))
    except (TypeError, ValueError):
        agirlik = 0.8
    w, h = BOYUTLAR[tur].get(istek.get("boyut", "kare"), BOYUTLAR[tur]["kare"])
    tohum = istek.get("tohum")
    tohum = int(tohum) if str(tohum).lstrip("-").isdigit() else random.randint(0, 2**31 - 1)
    ozgun = prompt
    cevrilen = cevir(prompt) if istek.get("cevir", True) else prompt
    prompt = cevrilen
    if istek.get("kalite_etiket", True) and KALITE_ON.get(tur):
        on = KALITE_ON[tur]
        if on.split(",")[0].lower() not in prompt.lower():
            prompt = on + ", " + prompt
    if bilgi and bilgi.get("tetik"):
        ilk = bilgi["tetik"].split(",")[0].strip()
        if ilk and ilk.lower() not in prompt.lower():
            prompt = bilgi["tetik"] + ", " + prompt
    kalite = bool(istek.get("kalite", False))
    ek = {"ozgun": ozgun, "cevrilen": cevrilen if cevrilen != ozgun else ""}

    with KILIT:
        if is_id in IPTAL:
            IPTAL.discard(is_id)
            raise Iptal()
        if basladi:
            basladi()
        SIMDI.update(model=tur, bas=time.time(), is_id=is_id)
        try:
            return {**_ciz_kilitli(tur, prompt, adim, w, h, tohum, lora, bilgi, agirlik, kalite, is_id), **ek}
        finally:
            SIMDI.clear()
            IPTAL.discard(is_id)


def _ciz_kilitli(tur, prompt, adim, w, h, tohum, lora, bilgi, agirlik, kalite, is_id):
    if True:
        t = time.time()
        p = pipe_al(tur)
        if tur == "anima":
            img = anima_ciz(prompt, adim, w, h, tohum, lora if bilgi else None, agirlik, is_id)
            sure = time.time() - t
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=92)
            return {
                "resim": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode(),
                "sure": round(sure, 2), "tohum": tohum, "adim": adim, "boyut": f"{w}x{h}",
                "model": tur, "lora": lora, "prompt": prompt, "zaman": time.time(),
            }
        isimler, gucler = [], []
        if bilgi:
            if lora not in p._loralar:
                try:
                    p.load_lora_weights(os.path.join(LORA_DIR, lora + ".safetensors"), adapter_name="l_" + lora)
                except Exception as e:  # noqa: BLE001
                    try:
                        p.delete_adapters("l_" + lora)
                    except Exception:  # noqa: BLE001
                        pass
                    print("LoRA yüklenemedi:", repr(e), flush=True)
                    raise ValueError("Bu LoRA bu modele uymadı (farklı bir türde olabilir)") from e
                p._loralar.add(lora)
            isimler.append("l_" + lora)
            gucler.append(agirlik)
        if isimler:
            p.enable_lora()
            p.set_adapters(isimler, gucler)
        elif p._loralar:
            p.disable_lora()
        p.vae = p._vae_tam if kalite else p._vae_hizli
        g = torch.Generator("cpu").manual_seed(tohum)
        def adim_sonu(_p, _i, _t, kw):
            if is_id in IPTAL:
                raise Iptal()
            return kw

        img = p(prompt=prompt, num_inference_steps=adim, guidance_scale=REHBER[tur],
                width=w, height=h, generator=g, callback_on_step_end=adim_sonu).images[0]
        sure = time.time() - t
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return {
        "resim": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode(),
        "sure": round(sure, 2), "tohum": tohum, "adim": adim, "boyut": f"{w}x{h}",
        "model": tur, "lora": lora, "prompt": prompt, "zaman": time.time(),
    }


CIZIMLER = {}  # iş id -> durum/sonuç (resim teslim edilince silinir)
IPTAL = set()  # iptal edilen işler
SIMDI = {}  # şu an çizilen: model, başlangıç


class Iptal(Exception):
    pass


def ciz_is(is_id, istek):
    try:
        CIZIMLER[is_id]["durum"] = "sirada"
        sonuc = ciz(istek, lambda: CIZIMLER.get(is_id, {}).update(durum="ciziyor"), is_id)
        CIZIMLER[is_id] = {"durum": "bitti", **sonuc}
        threading.Thread(target=bildir, args=({"is": is_id, "durum": "bitti", "prompt": sonuc["prompt"][:80]},),
                         daemon=True).start()
    except Iptal:
        CIZIMLER.pop(is_id, None)
        print("Çizim iptal edildi", flush=True)
    except ValueError as e:
        CIZIMLER[is_id] = {"durum": "hata", "hata": str(e), "zaman": time.time()}
    except Exception as e:  # noqa: BLE001
        print("Çizim hatası:", repr(e), flush=True)
        CIZIMLER[is_id] = {"durum": "hata", "hata": "Çizerken hata: " + str(e)[:150], "zaman": time.time()}
    if CIZIMLER.get(is_id, {}).get("durum") == "hata":
        threading.Thread(target=bildir, args=({"is": is_id, "durum": "hata"},), daemon=True).start()
    # Alınmayan sonuçlar 60 dk sonra silinir (telefon arka plandayken kaybolmasın)
    for k in [k for k, v in CIZIMLER.items() if v.get("durum") in ("bitti", "hata")
              and time.time() - v.get("zaman", time.time()) > 3600]:
        CIZIMLER.pop(k, None)


# ---------------------------------------------------------------- çeviri (Türkçe -> İngilizce)
# Resim modelleri sadece İngilizce anlıyor. Türkçe yazılınca küçük bir çeviri modeli
# (Helsinki-NLP opus-mt-tr-en, ~300 MB, işlemcide <1 sn) İngilizceye çevirir.
CEVIRI = {"durum": "bekliyor"}
_CEV = {}
CEV_KILIT = threading.Lock()
TR_HARF = set("çğıöşüÇĞİÖŞÜ")
TR_KELIME = set("""bir ve ile bu şu o ama gibi için çok daha en kız kızı erkek adam kadın çocuk kedi köpek kuş at
ev araba deniz orman dağ gökyüzü gece gündüz güneş ay yıldız kırmızı mavi yeşil sarı siyah beyaz mor turuncu pembe
saçlı saç göz gözlü elbise giyen giymiş tutan oturan duran koşan uçan gülen gülümseyen yüz şapka okul üniforma
güzel sevimli büyük küçük uzun kısa yaşlı genç önünde arkasında içinde üstünde yanında altında manzara resim
çiz çizim yap olan olsun anime gerçekçi tarzında tarzı""".split())


def turkce_mi(metin):
    if any(c in TR_HARF for c in metin):
        return True
    kelimeler = re.findall(r"[a-zA-Z]+", metin.lower())
    return sum(1 for k in kelimeler if k in TR_KELIME) >= 2


def ceviri_hazirla():
    try:
        from transformers import MarianMTModel, MarianTokenizer
        if not os.path.isfile("model_ceviri/config.json"):
            from huggingface_hub import snapshot_download
            snapshot_download("Helsinki-NLP/opus-mt-tr-en", local_dir="model_ceviri",
                              allow_patterns=["*.json", "*.spm", "*.txt", "pytorch_model.bin"])
        _CEV["tok"] = MarianTokenizer.from_pretrained("model_ceviri")
        _CEV["model"] = MarianMTModel.from_pretrained("model_ceviri").eval()
        CEVIRI["durum"] = "hazir"
        print("Çeviri hazır", flush=True)
    except Exception as e:  # noqa: BLE001
        CEVIRI["durum"] = "yok"
        print("Çeviri yüklenemedi:", type(e).__name__, str(e)[:150], flush=True)


def cevir(metin):
    """Türkçeyse İngilizceye çevirir; değilse olduğu gibi döner."""
    if CEVIRI["durum"] != "hazir" or not turkce_mi(metin):
        return metin
    with CEV_KILIT, torch.no_grad():
        tok, model = _CEV["tok"], _CEV["model"]
        # Virgüllü etiket listelerini parça parça çevir (etiket yapısı korunur)
        parcalar = [p.strip() for p in metin.split(",") if p.strip()] if metin.count(",") >= 2 else [metin]
        sonuc = []
        for p in parcalar:
            if not turkce_mi(p) and len(parcalar) > 1:
                sonuc.append(p)
                continue
            girdi = tok([p], return_tensors="pt", truncation=True, max_length=200)
            cikti = model.generate(**girdi, max_new_tokens=200, num_beams=2)
            sonuc.append(tok.decode(cikti[0], skip_special_tokens=True).strip().rstrip("."))
        return ", ".join(sonuc)


KALITE_ON = {
    "sdxl": "masterpiece, best quality, amazing quality, very aesthetic, absurdres",
    "anima": "masterpiece, best quality",
    "sd15": "high quality, detailed",
    "turbo": "",
}


# ---------------------------------------------------------------- yetki
_onayli = {}


def yetkili(baslik):
    if not baslik:
        return False
    tok = baslik.split(" ", 1)[-1].strip()
    if not tok:
        return False
    h = hashlib.sha256(tok.encode()).hexdigest()
    if _onayli.get(h, 0) > time.time():
        return True
    req = urllib.request.Request(
        f"https://api.github.com/repos/{REPO}",
        headers={"Authorization": f"token {tok}", "Accept": "application/vnd.github+json", "User-Agent": "ceyo-resim-ai"},
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            d = json.load(r)
        if d.get("permissions", {}).get("push"):
            _onayli[h] = time.time() + 600
            return True
    except Exception as e:  # noqa: BLE001
        print("Token kontrolü başarısız:", e, flush=True)
    return False


# ---------------------------------------------------------------- http
class Isleyici(BaseHTTPRequestHandler):
    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

    def _json(self, kod, veri):
        b = json.dumps(veri, ensure_ascii=False).encode()
        self.send_response(kod)
        self._cors()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def _govde_json(self):
        n = int(self.headers.get("Content-Length", "0"))
        return json.loads(self.rfile.read(n) or b"{}")

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.end_headers()

    def do_GET(self):
        yol = urllib.parse.urlparse(self.path).path
        if yol == "/durum":
            simdi = {"model": SIMDI["model"], "sn": round(time.time() - SIMDI["bas"])} if SIMDI else None
            sira = sum(1 for v in CIZIMLER.values() if v.get("durum") == "sirada")
            return self._json(200, {"hazir": True, "mesgul": KILIT.locked(), "simdi": simdi, "sira": sira,
                                    "modeller": ["turbo", "sd15", "sdxl", "anima"],
                                    "yuklu": list(pipes), "lora_sayisi": len(LORALAR), "sdxl": XL, "anima": ANIMA,
                                    "vapid": VAPID_ACIK, "kasa": bool(KASA_ANAHTAR), "ceviri": CEVIRI["durum"],
                                    "kasa_sifre_yanlis": os.path.exists(os.path.join(LORA_DIR, ".sifre_yanlis")),
                                    "yedeklenmedi": KASA_DURUM["yedeklenmedi"]})
        if not yetkili(self.headers.get("Authorization")):
            return self._json(401, {"hata": "Token geçersiz veya bu repoya yazma yetkisi yok"})
        if yol == "/lora/liste":
            return self._json(200, {"loralar": sorted(LORALAR.values(), key=lambda x: x["ad"])})
        if yol.startswith("/ciz/is/"):
            is_id = yol.rsplit("/", 1)[-1]
            d = CIZIMLER.get(is_id)
            if not d:
                return self._json(404, {"durum": "yok", "hata": "Çizim bulunamadı"})
            cevap = dict(d)
            if d["durum"] == "sirada":
                cevap["simdi"] = {"model": SIMDI["model"], "sn": round(time.time() - SIMDI["bas"])} if SIMDI else None
            return self._json(200, cevap)
        if yol.startswith("/lora/is/"):
            return self._json(200, ISLER.get(yol.rsplit("/", 1)[-1], {"durum": "yok", "mesaj": "İş bulunamadı"}))
        self._json(404, {"hata": "yok"})

    def do_POST(self):
        yol = urllib.parse.urlparse(self.path).path
        if not yetkili(self.headers.get("Authorization")):
            return self._json(401, {"hata": "Token geçersiz veya bu repoya yazma yetkisi yok"})
        try:
            if yol == "/ciz":
                istek = self._govde_json()
                if not str(istek.get("prompt", "")).strip():
                    raise ValueError("Bir şey yaz")
                is_id = uuid.uuid4().hex[:12]
                CIZIMLER[is_id] = {"durum": "sirada", "zaman": time.time()}
                threading.Thread(target=ciz_is, args=(is_id, istek), daemon=True).start()
                return self._json(200, {"is": is_id})
            if yol == "/ciz/teslim":
                # Tarayıcı resmi kaydetti: sunucudaki kopya silinir
                CIZIMLER.pop(str(self._govde_json().get("is", "")), None)
                return self._json(200, {"tamam": True})
            if yol == "/bildirim/abone":
                abone = self._govde_json()
                if not str(abone.get("endpoint", "")).startswith("https://"):
                    raise ValueError("Geçersiz abonelik")
                ABONELER[abone["endpoint"]] = abone
                return self._json(200, {"tamam": True})
            if yol == "/ciz/iptal":
                is_id = str(self._govde_json().get("is", ""))
                if is_id in CIZIMLER:
                    IPTAL.add(is_id)
                    if CIZIMLER[is_id].get("durum") == "sirada":
                        CIZIMLER.pop(is_id, None)
                return self._json(200, {"tamam": True})
            if yol == "/lora/ekle":
                d = self._govde_json()
                if not str(d.get("url", "")).startswith("http"):
                    raise ValueError("Geçerli bir link yapıştır")
                is_id = uuid.uuid4().hex[:10]
                ISLER[is_id] = {"durum": "calisiyor", "mesaj": "Başlıyor..."}
                threading.Thread(target=ekle_is, daemon=True, args=(
                    is_id, d["url"], d.get("ad", ""), d.get("tetik", ""), d.get("civitai_anahtar", ""))).start()
                return self._json(200, {"is": is_id})
            if yol == "/lora/parca":
                # Büyük LoRA'lar parça parça gelir (tünel tek seferde 100 MB'tan fazlasını taşımıyor)
                q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
                yid = re.sub(r"[^a-zA-Z0-9]", "", q.get("id", [""])[0])[:24]
                bas, boyut = int(q.get("bas", ["0"])[0]), int(q.get("boyut", ["0"])[0])
                n = int(self.headers.get("Content-Length", "0"))
                if not yid or boyut <= 0 or boyut > 1_100_000_000 or n <= 0 or n > 40_000_000 or bas < 0 or bas + n > boyut:
                    raise ValueError("Parça geçersiz ya da dosya 1 GB'tan büyük")
                gecici = f"/tmp/lora_{yid}.part"
                with open(gecici, "r+b" if os.path.exists(gecici) else "wb") as f:
                    f.seek(bas)
                    kalan = n
                    while kalan > 0:
                        parca = self.rfile.read(min(kalan, 1 << 20))
                        if not parca:
                            break
                        f.write(parca)
                        kalan -= len(parca)
                if kalan:
                    raise ValueError("Parça eksik geldi")
                alinan = YUKLEMELER.setdefault(yid, {})
                alinan[bas] = n
                if sum(alinan.values()) < boyut:
                    return self._json(200, {"alindi": sum(alinan.values())})
                YUKLEMELER.pop(yid, None)
                ad = guvenli_ad(q.get("ad", ["lora"])[0].rsplit(".", 1)[0])
                while ad in LORALAR:
                    ad = ad[:36] + "_" + uuid.uuid4().hex[:3]
                hedef = os.path.join(LORA_DIR, ad + ".safetensors")
                os.replace(gecici, hedef)
                try:
                    bilgi = lora_kaydet(ad, hedef, q.get("tetik", [""])[0], "yükleme")
                except ValueError:
                    raise
                except Exception as e:  # noqa: BLE001
                    if os.path.exists(hedef):
                        os.remove(hedef)
                    raise ValueError("Dosya .safetensors LoRA'sı değil gibi") from e
                return self._json(200, {"lora": bilgi})
            if yol == "/lora/yukle":
                q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
                n = int(self.headers.get("Content-Length", "0"))
                if n <= 0 or n > 500_000_000:
                    raise ValueError("Dosya boş ya da çok büyük")
                ad = guvenli_ad(q.get("ad", ["lora"])[0].rsplit(".", 1)[0])
                while ad in LORALAR:
                    ad = ad[:36] + "_" + uuid.uuid4().hex[:3]
                yol_d = os.path.join(LORA_DIR, ad + ".safetensors")
                with open(yol_d, "wb") as f:
                    kalan = n
                    while kalan > 0:
                        parca = self.rfile.read(min(kalan, 1 << 20))
                        if not parca:
                            break
                        f.write(parca)
                        kalan -= len(parca)
                try:
                    bilgi = lora_kaydet(ad, yol_d, q.get("tetik", [""])[0], "yükleme")
                except ValueError:
                    raise
                except Exception as e:  # noqa: BLE001
                    if os.path.exists(yol_d):
                        os.remove(yol_d)
                    raise ValueError("Dosya .safetensors LoRA'sı değil gibi") from e
                return self._json(200, {"lora": bilgi})
            if yol == "/lora/sil":
                lora_sil(self._govde_json().get("ad", ""))
                return self._json(200, {"tamam": True})
            if yol == "/lora/tetik":
                d = self._govde_json()
                ad = d.get("ad", "")
                if ad not in LORALAR:
                    raise ValueError("Böyle bir LoRA yok")
                LORALAR[ad]["tetik"] = str(d.get("tetik", "")).strip()[:200]
                with open(os.path.join(LORA_DIR, ad + ".json"), "w") as f:
                    json.dump(LORALAR[ad], f, ensure_ascii=False)
                threading.Thread(target=release_yukle, args=(ad,), daemon=True).start()
                return self._json(200, {"lora": LORALAR[ad]})
            self._json(404, {"hata": "yok"})
        except ValueError as e:
            self._json(400, {"hata": str(e)})
        except Exception as e:  # noqa: BLE001
            print("Hata:", repr(e), flush=True)
            self._json(500, {"hata": "Sunucu hatası: " + str(e)[:150]})

    def log_message(self, fmt, *args):
        # Repo public olunca Actions logları herkese açık: sadece yöntem + yol yazılır,
        # yazdığın şey (prompt), resimler ve token asla loglanmaz.
        print("istek:", self.command, urllib.parse.urlparse(self.path).path, flush=True)


def baslangic():
    loralari_oku()
    threading.Thread(target=xl_hazirla, daemon=True).start()
    threading.Thread(target=anima_hazirla, daemon=True).start()
    threading.Thread(target=ceviri_hazirla, daemon=True).start()
    with KILIT:
        p = pipe_al("turbo")
        t = time.time()
        p(prompt="a cat", num_inference_steps=1, guidance_scale=0.0, width=512, height=512)
        print(f"Isınma: turbo 512x512 1 adım = {time.time() - t:.2f} sn", flush=True)


def test(arg):
    """Sunucusuz deneme. arg: 'hiz' ya da LoRA linki (test_lora olarak eklenip sonra silinir)."""
    baslangic()
    for _ in range(200):
        if XL["durum"] not in ("bekliyor", "iniyor") and ANIMA["durum"] not in ("bekliyor", "iniyor"):
            break
        time.sleep(3)
    print("SDXL:", XL, "ANIMA:", ANIMA, flush=True)
    for _ in range(60):
        if CEVIRI["durum"] != "bekliyor":
            break
        time.sleep(2)
    for t in ("kırmızı saçlı gülümseyen bir kız, okul üniforması", "1girl, red hair, smile",
              "denizin kenarında oturan siyah bir kedi, gün batımı", "kız, mavi saç, gülümseme, beyaz elbise"):
        print("ÇEVİRİ:", t, "->", cevir(t), flush=True)
    istekler = [{"prompt": "a red car"}]
    istekler.append({"prompt": "kırmızı saçlı gülümseyen bir kız", "model": "sdxl"})
    if ANIMA["durum"] == "hazir" and os.environ.get("TEST_ANIMA") == "1":
        istekler += [{"prompt": "1girl, red hair, smile, school uniform", "model": "anima"},
                     {"prompt": "1girl, blue hair, smile", "model": "anima"},
                     {"prompt": "1girl, blue hair, smile", "model": "anima", "adim": 4}]
    if XL["durum"] == "hazir" and os.environ.get("TEST_XL") == "1":
        istekler += [{"prompt": "1girl, red hair, smile", "model": "sdxl"}, {"prompt": "1girl, red hair, smile", "model": "sdxl"}]
    if arg.startswith("http"):
        ekle_is("t", arg, "test_lora", "", "")
        print("Ekleme:", ISLER["t"], flush=True)
        istekler.append({"prompt": "a red car", "lora": "test_lora", "agirlik": 0.6})
    istekler.append({"prompt": "a red car"})
    for istek in istekler:
        try:
            d = ciz(istek)
            print(f"Test {istek}: {d['model']} {d['adim']} adım {d['boyut']} = {d['sure']} sn", flush=True)
            print("   son prompt:", d["prompt"], flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"Test {istek}: HATA {e!r}", flush=True)
    if "test_lora" in LORALAR:
        time.sleep(5)
        lora_sil("test_lora")
        time.sleep(5)
    print("TEST TAMAM", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--test":
        test(sys.argv[2])
        sys.exit(0)
    baslangic()
    print(f"Dinleniyor: {PORT}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Isleyici).serve_forever()
