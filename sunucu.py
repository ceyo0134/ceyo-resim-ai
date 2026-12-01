"""Ceyo Resim AI sunucusu: SD-Turbo'yu CPU'da çalıştırır, HTTP ile resim üretir.

Giriş: İstek, GitHub token'ı ile gelir. Token bu repoya yazma (push) yetkisine
sahipse kabul edilir; token hiçbir yere kaydedilmez, sadece hash'i 10 dk bellekte tutulur.
"""
import base64
import hashlib
import io
import json
import os
import random
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
from diffusers import AutoencoderTiny, AutoPipelineForText2Image

REPO = os.environ.get("GITHUB_REPOSITORY", "ceyo0134/ceyo-resim-ai")
KOK = os.environ.get("MODEL_KOK", "model")
PORT = int(os.environ.get("PORT", "8000"))

torch.set_num_threads(os.cpu_count() or 4)
print("Model yükleniyor...", flush=True)
t0 = time.time()
pipe = AutoPipelineForText2Image.from_pretrained(
    os.path.join(KOK, "sd-turbo"), variant="fp16", torch_dtype=torch.float32
)
pipe.set_progress_bar_config(disable=True)
VAE_TAM = pipe.vae
VAE_HIZLI = AutoencoderTiny.from_pretrained(os.path.join(KOK, "taesd"), torch_dtype=torch.float32)
pipe.vae = VAE_HIZLI
print(f"Model hazır ({time.time() - t0:.1f} sn)", flush=True)

KILIT = threading.Lock()
BOYUTLAR = {"kare": (512, 512), "dikey": (512, 768), "yatay": (768, 512)}

# Isınma: ilk istek yavaş olmasın
with KILIT:
    for _i in range(3):
        _t = time.time()
        pipe(prompt="a cat", num_inference_steps=1, guidance_scale=0.0, width=512, height=512)
        print(f"Isınma {_i + 1}: 512x512 1 adım = {time.time() - _t:.2f} sn", flush=True)
    pipe.vae = VAE_TAM
    _t = time.time()
    pipe(prompt="a cat", num_inference_steps=1, guidance_scale=0.0, width=512, height=512)
    print(f"Yüksek kalite 512x512 1 adım = {time.time() - _t:.2f} sn", flush=True)
    pipe.vae = VAE_HIZLI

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
        headers={
            "Authorization": f"token {tok}",
            "Accept": "application/vnd.github+json",
            "User-Agent": "ceyo-resim-ai",
        },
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


def ciz(istek):
    prompt = str(istek.get("prompt", "")).strip()[:500]
    if not prompt:
        raise ValueError("Bir şey yaz")
    adim = max(1, min(4, int(istek.get("adim", 1))))
    w, h = BOYUTLAR.get(istek.get("boyut", "kare"), (512, 512))
    tohum = istek.get("tohum")
    tohum = int(tohum) if str(tohum).lstrip("-").isdigit() else random.randint(0, 2**31 - 1)
    kalite = bool(istek.get("kalite", False))
    with KILIT:
        t = time.time()
        pipe.vae = VAE_TAM if kalite else VAE_HIZLI
        g = torch.Generator("cpu").manual_seed(tohum)
        img = pipe(
            prompt=prompt, num_inference_steps=adim, guidance_scale=0.0,
            width=w, height=h, generator=g,
        ).images[0]
        sure = time.time() - t
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return {
        "resim": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode(),
        "sure": round(sure, 2), "tohum": tohum, "adim": adim, "boyut": f"{w}x{h}",
    }


class Isleyici(BaseHTTPRequestHandler):
    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

    def _json(self, kod, veri):
        b = json.dumps(veri).encode()
        self.send_response(kod)
        self._cors()
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.end_headers()

    def do_GET(self):
        if self.path.startswith("/durum"):
            return self._json(200, {"hazir": True, "model": "sd-turbo", "mesgul": KILIT.locked()})
        self._json(404, {"hata": "yok"})

    def do_POST(self):
        if not self.path.startswith("/ciz"):
            return self._json(404, {"hata": "yok"})
        if not yetkili(self.headers.get("Authorization")):
            return self._json(401, {"hata": "Token geçersiz veya bu repoya yazma yetkisi yok"})
        try:
            n = int(self.headers.get("Content-Length", "0"))
            istek = json.loads(self.rfile.read(n) or b"{}")
            self._json(200, ciz(istek))
        except ValueError as e:
            self._json(400, {"hata": str(e)})
        except Exception as e:  # noqa: BLE001
            print("Hata:", repr(e), flush=True)
            self._json(500, {"hata": "Çizerken hata oldu"})

    def log_message(self, fmt, *args):
        print("istek:", fmt % args, flush=True)


if __name__ == "__main__":
    print(f"Dinleniyor: {PORT}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Isleyici).serve_forever()
