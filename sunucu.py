"""Ceyo Resim AI sunucusu (CPU).

Modeller:
  turbo : SD-Turbo (SD 2.1 tabanlı), 1-4 adım, çok hızlı. SD 2.x LoRA'ları buna takılır.
  sd15  : SD 1.5 + LCM-LoRA, 2-8 adım. SD 1.5 LoRA'ları buna takılır.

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
from diffusers import AutoencoderTiny, AutoPipelineForText2Image, LCMScheduler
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


# 12 GB'tan az RAM varsa aynı anda tek model bellekte tutulur.
TEK_MODEL = ram_gb() < 12
print(f"RAM: {ram_gb():.1f} GB, tek model modu: {TEK_MODEL}", flush=True)

KILIT = threading.Lock()
BOYUTLAR = {"kare": (512, 512), "dikey": (512, 768), "yatay": (768, 512)}
ADIM = {"turbo": (1, 4, 1), "sd15": (2, 8, 4)}  # min, max, varsayılan
REHBER = {"turbo": 0.0, "sd15": 1.0}
pipes = {}


# ---------------------------------------------------------------- modeller
def yukle(tur):
    t = time.time()
    if tur == "turbo":
        p = AutoPipelineForText2Image.from_pretrained("model/sd-turbo", variant="fp16", torch_dtype=torch.float32)
    else:
        p = AutoPipelineForText2Image.from_pretrained("model15/sd15", variant="fp16", torch_dtype=torch.float32)
        p.scheduler = LCMScheduler.from_config(p.scheduler.config)
        p.load_lora_weights("model15/lcm", weight_name="pytorch_lora_weights.safetensors", adapter_name="lcm")
        p.fuse_lora(lora_scale=1.0)  # LCM modele gömülür: her adımda ek yük olmaz
        p.unload_lora_weights()
    p.set_progress_bar_config(disable=True)
    p._vae_tam = p.vae
    p._vae_hizli = AutoencoderTiny.from_pretrained("model/taesd", torch_dtype=torch.float32)
    p.vae = p._vae_hizli
    p._loralar = set()
    print(f"Model yüklendi: {tur} ({time.time() - t:.1f} sn)", flush=True)
    return p


def pipe_al(tur):
    """KILIT içindeyken çağrılır."""
    if tur not in pipes:
        if TEK_MODEL and pipes:
            pipes.clear()
            gc.collect()
        pipes[tur] = yukle(tur)
    return pipes[tur]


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


def lora_kaydet(ad, yol, tetik="", kaynak=""):
    taban = taban_bul(yol)
    if taban in ("sdxl", "flux"):
        os.remove(yol)
        raise ValueError(f"Bu LoRA {taban.upper()} için yapılmış, burada çalışmaz. SD 1.5 LoRA'sı seç.")
    bilgi = {
        "ad": ad, "taban": "sd2" if taban == "sd2" else "sd1", "tetik": tetik.strip()[:200],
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
            LORALAR[ad] = {"ad": ad, "taban": "sd2" if t == "sd2" else "sd1", "tetik": "",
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
        if "xl" in base or "pony" in base or "flux" in base or "illustrious" in base:
            raise ValueError(f"Bu LoRA '{sv.get('baseModel')}' için, burada çalışmaz. 'SD 1.5' olanı seç.")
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
def ciz(istek):
    prompt = str(istek.get("prompt", "")).strip()[:600]
    if not prompt:
        raise ValueError("Bir şey yaz")
    lora = istek.get("lora") or None
    bilgi = LORALAR.get(lora) if lora else None
    if lora and not bilgi:
        raise ValueError("LoRA bulunamadı, listeyi yenile")
    if bilgi:
        tur = "turbo" if bilgi["taban"] == "sd2" else "sd15"
    else:
        tur = "sd15" if istek.get("model") == "sd15" else "turbo"
    amin, amax, avars = ADIM[tur]
    try:
        adim = max(amin, min(amax, int(istek.get("adim", avars))))
    except (TypeError, ValueError):
        adim = avars
    try:
        agirlik = max(0.0, min(2.0, float(istek.get("agirlik", 0.8))))
    except (TypeError, ValueError):
        agirlik = 0.8
    w, h = BOYUTLAR.get(istek.get("boyut", "kare"), (512, 512))
    tohum = istek.get("tohum")
    tohum = int(tohum) if str(tohum).lstrip("-").isdigit() else random.randint(0, 2**31 - 1)
    if bilgi and bilgi.get("tetik"):
        ilk = bilgi["tetik"].split(",")[0].strip()
        if ilk and ilk.lower() not in prompt.lower():
            prompt = bilgi["tetik"] + ", " + prompt
    kalite = bool(istek.get("kalite", False))

    with KILIT:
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
        "model": tur, "lora": lora, "prompt": prompt,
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
            return self._json(200, {"hazir": True, "mesgul": KILIT.locked(), "modeller": ["turbo", "sd15"],
                                    "yuklu": list(pipes), "lora_sayisi": len(LORALAR)})
        if not yetkili(self.headers.get("Authorization")):
            return self._json(401, {"hata": "Token geçersiz veya bu repoya yazma yetkisi yok"})
        if yol == "/lora/liste":
            return self._json(200, {"loralar": sorted(LORALAR.values(), key=lambda x: x["ad"])})
        if yol.startswith("/lora/is/"):
            return self._json(200, ISLER.get(yol.rsplit("/", 1)[-1], {"durum": "yok", "mesaj": "İş bulunamadı"}))
        self._json(404, {"hata": "yok"})

    def do_POST(self):
        yol = urllib.parse.urlparse(self.path).path
        if not yetkili(self.headers.get("Authorization")):
            return self._json(401, {"hata": "Token geçersiz veya bu repoya yazma yetkisi yok"})
        try:
            if yol == "/ciz":
                return self._json(200, ciz(self._govde_json()))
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
    with KILIT:
        p = pipe_al("turbo")
        t = time.time()
        p(prompt="a cat", num_inference_steps=1, guidance_scale=0.0, width=512, height=512)
        print(f"Isınma: turbo 512x512 1 adım = {time.time() - t:.2f} sn", flush=True)


def test(url):
    """Sunucusuz deneme: LoRA ekle, iki modelle çiz, süreleri yaz."""
    baslangic()
    ekle_is("t", url, "test_lora", "", "")
    print("Ekleme:", ISLER["t"], flush=True)
    for istek in ({"prompt": "a red car", "model": "sd15"},
                  {"prompt": "a red car", "model": "sd15"},
                  {"prompt": "a red car", "lora": "test_lora", "agirlik": 0.6},
                  {"prompt": "a red car", "lora": "test_lora", "agirlik": 0.6},
                  {"prompt": "a red car"}):
        d = ciz(istek)
        print(f"Test {istek}: {d['model']} {d['adim']} adım = {d['sure']} sn", flush=True)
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
