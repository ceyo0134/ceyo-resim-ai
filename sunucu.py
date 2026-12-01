"""Ceyo Resim AI sunucusu (CPU).

Modeller:
  turbo : SD-Turbo (SD 2.1 tabanlı), 1-4 adım, çok hızlı. SD 2.x LoRA'ları buna takılır.
  sd15  : SD 1.5 + LCM-LoRA, 2-8 adım. SD 1.5 LoRA'ları buna takılır.
  sdxl  : Illustrious-XL v0.1 + DMD2, 2-8 adım, yavaş. SDXL/Illustrious/Pony LoRA'ları buna takılır.
          Sunucu açılınca arka planda repodan indirilir.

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
            return "avx512_bf16" in f.read() or "amx_bf16" in open("/proc/cpuinfo").read()
    except Exception:  # noqa: BLE001
        return False


# İşlemci bf16 destekliyorsa modeller bf16 çalışır: yarı bellek, daha hızlı.
DT = torch.bfloat16 if (bf16_var() and os.environ.get("FP32") != "1") else torch.float32
YB = DT == torch.bfloat16
# Bellekte tahmini yer (GB). Bütçe aşılırsa eski model bellekten atılır.
BOYUT_GB = {"turbo": 2.9 if YB else 5.4, "sd15": 3.6 if YB else 6.0, "sdxl": 7.3 if YB else 14.0}
BUTCE = ram_gb() - 1.5
print(f"RAM: {ram_gb():.1f} GB, hesap: {'bf16' if YB else 'fp32'}", flush=True)

KILIT = threading.Lock()
BOYUTLAR = {
    "turbo": {"kare": (512, 512), "dikey": (512, 768), "yatay": (768, 512)},
    "sd15": {"kare": (512, 512), "dikey": (512, 768), "yatay": (768, 512)},
    "sdxl": {"kare": (768, 768), "dikey": (640, 896), "yatay": (896, 640)},
}
ADIM = {"turbo": (1, 4, 1), "sd15": (2, 8, 4), "sdxl": (2, 8, 4)}  # min, max, varsayılan
REHBER = {"turbo": 0.0, "sd15": 1.0, "sdxl": 0.0}
MODEL_ICIN = {"sd1": "sd15", "sd2": "turbo", "sdxl": "sdxl"}
pipes = {}
XL = {"durum": "bekliyor", "mesaj": ""}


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
        p = StableDiffusionXLPipeline.from_pretrained("model_xl/ill", torch_dtype=DT)
        p.scheduler = LCMScheduler.from_config(p.scheduler.config)
        p.load_lora_weights("model_xl/dmd2", weight_name="dmd2_sdxl_4step_lora_fp16.safetensors", adapter_name="dmd2")
        p.fuse_lora(lora_scale=1.0)
        p.unload_lora_weights()
        hizli = "model_xl/taesdxl"
    p.set_progress_bar_config(disable=True)
    p._vae_tam = p.vae
    p._vae_hizli = AutoencoderTiny.from_pretrained(hizli, torch_dtype=DT)
    p.vae = p._vae_hizli
    p._loralar = set()
    print(f"Model yüklendi: {tur} ({time.time() - t:.1f} sn)", flush=True)
    return p


def pipe_al(tur):
    """KILIT içindeyken çağrılır."""
    if tur not in pipes:
        if tur == "sdxl" and XL["durum"] != "hazir":
            raise ValueError("SDXL hazır değil: " + (XL["mesaj"] or "repodan iniyor, biraz bekle"))
        while pipes and sum(BOYUT_GB[x] for x in pipes) + BOYUT_GB[tur] > BUTCE:
            atilan = next(iter(pipes))
            del pipes[atilan]
            gc.collect()
            print(f"Bellek için bırakıldı: {atilan}", flush=True)
        pipes[tur] = yukle(tur)
    return pipes[tur]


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
        "ad": ad, "taban": taban if taban in ("sd2", "sdxl") else "sd1", "tetik": tetik.strip()[:200],
        "mb": round(os.path.getsize(yol) / 1e6, 1), "kaynak": kaynak,
    }
    with open(os.path.join(LORA_DIR, ad + ".json"), "w") as f:
        json.dump(bilgi, f, ensure_ascii=False)
    LORALAR[ad] = bilgi
    threading.Thread(target=release_yukle, args=(ad,), daemon=True).start()
    return bilgi


def release_yukle(ad):
    try:
        if subprocess.run(["gh", "release", "view", "loralar"], capture_output=True).returncode != 0:
            subprocess.run(["gh", "release", "create", "loralar", "--title", "LoRA'lar",
                            "--notes", "Siteden eklenen LoRA'lar. Sunucu açılınca otomatik yüklenir."],
                           check=True, capture_output=True)
        subprocess.run(["gh", "release", "upload", "loralar", "--clobber",
                        os.path.join(LORA_DIR, ad + ".safetensors"), os.path.join(LORA_DIR, ad + ".json")],
                       check=True, capture_output=True)
        print(f"LoRA repoya yedeklendi: {ad}", flush=True)
    except Exception as e:  # noqa: BLE001
        print("LoRA yedeklenemedi:", ad, e, flush=True)


def release_sil(ad):
    for uzanti in (".safetensors", ".json"):
        subprocess.run(["gh", "release", "delete-asset", "loralar", ad + uzanti, "-y"], capture_output=True)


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
            LORALAR[ad] = {"ad": ad, "taban": t if t in ("sd2", "sdxl") else "sd1", "tetik": tetik_bul(yol),
                           "mb": round(os.path.getsize(yol) / 1e6, 1), "kaynak": ""}
    print(f"{len(LORALAR)} LoRA bulundu", flush=True)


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
        if "flux" in base or "sd 3" in base or "hunyuan" in base or "wan" in base:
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
def ciz(istek, basladi=None):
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
        tur = istek.get("model") if istek.get("model") in ("sd15", "sdxl") else "turbo"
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
    if bilgi and bilgi.get("tetik"):
        ilk = bilgi["tetik"].split(",")[0].strip()
        if ilk and ilk.lower() not in prompt.lower():
            prompt = bilgi["tetik"] + ", " + prompt
    kalite = bool(istek.get("kalite", False))

    with KILIT:
        if basladi:
            basladi()
        t = time.time()
        p = pipe_al(tur)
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
        img = p(prompt=prompt, num_inference_steps=adim, guidance_scale=REHBER[tur],
                width=w, height=h, generator=g).images[0]
        sure = time.time() - t
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return {
        "resim": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode(),
        "sure": round(sure, 2), "tohum": tohum, "adim": adim, "boyut": f"{w}x{h}",
        "model": tur, "lora": lora, "prompt": prompt, "zaman": time.time(),
    }


CIZIMLER = {}  # iş id -> durum/sonuç (resim teslim edilince silinir)


def ciz_is(is_id, istek):
    try:
        CIZIMLER[is_id]["durum"] = "sirada"
        sonuc = ciz(istek, lambda: CIZIMLER.get(is_id, {}).update(durum="ciziyor"))
        CIZIMLER[is_id] = {"durum": "bitti", **sonuc}
    except ValueError as e:
        CIZIMLER[is_id] = {"durum": "hata", "hata": str(e), "zaman": time.time()}
    except Exception as e:  # noqa: BLE001
        print("Çizim hatası:", repr(e), flush=True)
        CIZIMLER[is_id] = {"durum": "hata", "hata": "Çizerken hata: " + str(e)[:150], "zaman": time.time()}
    # Alınmayan sonuçlar 10 dk sonra silinir
    for k in [k for k, v in CIZIMLER.items() if time.time() - v.get("zaman", time.time()) > 600]:
        CIZIMLER.pop(k, None)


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
            return self._json(200, {"hazir": True, "mesgul": KILIT.locked(), "modeller": ["turbo", "sd15", "sdxl"],
                                    "yuklu": list(pipes), "lora_sayisi": len(LORALAR), "sdxl": XL})
        if not yetkili(self.headers.get("Authorization")):
            return self._json(401, {"hata": "Token geçersiz veya bu repoya yazma yetkisi yok"})
        if yol == "/lora/liste":
            return self._json(200, {"loralar": sorted(LORALAR.values(), key=lambda x: x["ad"])})
        if yol.startswith("/ciz/is/"):
            is_id = yol.rsplit("/", 1)[-1]
            d = CIZIMLER.get(is_id)
            if not d:
                return self._json(404, {"durum": "yok", "hata": "Çizim bulunamadı"})
            if d["durum"] in ("bitti", "hata"):
                CIZIMLER.pop(is_id, None)  # resim teslim edildi, sunucuda tutulmaz
            return self._json(200, d)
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
            if yol == "/lora/ekle":
                d = self._govde_json()
                if not str(d.get("url", "")).startswith("http"):
                    raise ValueError("Geçerli bir link yapıştır")
                is_id = uuid.uuid4().hex[:10]
                ISLER[is_id] = {"durum": "calisiyor", "mesaj": "Başlıyor..."}
                threading.Thread(target=ekle_is, daemon=True, args=(
                    is_id, d["url"], d.get("ad", ""), d.get("tetik", ""), d.get("civitai_anahtar", ""))).start()
                return self._json(200, {"is": is_id})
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
    with KILIT:
        p = pipe_al("turbo")
        t = time.time()
        p(prompt="a cat", num_inference_steps=1, guidance_scale=0.0, width=512, height=512)
        print(f"Isınma: turbo 512x512 1 adım = {time.time() - t:.2f} sn", flush=True)


def test(arg):
    """Sunucusuz deneme. arg: 'hiz' ya da LoRA linki (test_lora olarak eklenip sonra silinir)."""
    baslangic()
    for _ in range(200):
        if XL["durum"] not in ("bekliyor", "iniyor"):
            break
        time.sleep(3)
    print("SDXL:", XL, flush=True)
    istekler = [{"prompt": "a red car"}, {"prompt": "a red car", "model": "sd15"}, {"prompt": "a red car", "model": "sd15"}]
    if XL["durum"] == "hazir":
        istekler += [{"prompt": "1girl, red hair, smile", "model": "sdxl"}, {"prompt": "1girl, red hair, smile", "model": "sdxl"}]
    for ad in LORALAR:
        istekler.append({"prompt": "smile, simple background", "lora": ad, "agirlik": 0.9})
    if arg.startswith("http"):
        ekle_is("t", arg, "test_lora", "", "")
        print("Ekleme:", ISLER["t"], flush=True)
        istekler.append({"prompt": "a red car", "lora": "test_lora", "agirlik": 0.6})
    istekler.append({"prompt": "a red car"})
    for istek in istekler:
        try:
            d = ciz(istek)
            os.makedirs("/tmp/test", exist_ok=True)
            with open(f"/tmp/test/{len(os.listdir('/tmp/test'))}_{d['model']}.jpg", "wb") as f:
                f.write(base64.b64decode(d["resim"].split(",", 1)[1]))
            print(f"Test {istek}: {d['model']} {d['adim']} adım {d['boyut']} = {d['sure']} sn", flush=True)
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
