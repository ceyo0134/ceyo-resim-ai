"""LoRA kasası: LoRA'lar repoya ŞİFRELİ konur, dosya adları da gizlenir.

Şifre repo secret'ı LORA_SIFRE'den gelir (kimse göremez). Release "lora-kasa":
  - <rastgele>.bin : şifreli LoRA dosyası
  - dizin.bin      : şifreli liste (hangi LoRA hangi dosyada, tetik kelimesi vb.)
Dışarıdan bakan biri sadece anlamsız dosya adları ve okunamayan içerik görür.

Komut satırı:
  python lora_kasa.py indir    -> kasadaki LoRA'ları çözüp loralar/ klasörüne koyar
                                   (eski şifresiz "loralar" release'i varsa şifreleyip taşır ve siler)
"""
import hashlib
import json
import os
import secrets
import struct
import subprocess
import sys
import tempfile

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

ETIKET = "lora-kasa"
SIHIR = b"CEYOKASA1"
PARCA = 8 * 1024 * 1024
LORA_DIR = "loralar"


def anahtar():
    s = os.environ.get("LORA_SIFRE", "")
    if not s:
        return None
    return hashlib.scrypt(s.encode(), salt=b"ceyo-resim-ai-lora-kasa", n=2**14, r=8, p=1, dklen=32)


def sifrele(kaynak, hedef, key):
    a = AESGCM(key)
    with open(kaynak, "rb") as f, open(hedef, "wb") as g:
        g.write(SIHIR)
        sira = 0
        while True:
            veri = f.read(PARCA)
            if not veri:
                break
            nonce = secrets.token_bytes(12)
            ct = a.encrypt(nonce, veri, struct.pack(">Q", sira))
            g.write(struct.pack(">I", len(ct)) + nonce + ct)
            sira += 1


def coz(kaynak, hedef, key):
    a = AESGCM(key)
    with open(kaynak, "rb") as f, open(hedef, "wb") as g:
        if f.read(len(SIHIR)) != SIHIR:
            raise ValueError("kasa dosyası değil")
        sira = 0
        while True:
            bas = f.read(4)
            if not bas:
                break
            n = struct.unpack(">I", bas)[0]
            nonce = f.read(12)
            g.write(a.decrypt(nonce, f.read(n), struct.pack(">Q", sira)))
            sira += 1


def _gh(*arg, **kw):
    return subprocess.run(["gh", *arg], capture_output=True, text=True, **kw)


def kasa_var():
    return _gh("release", "view", ETIKET).returncode == 0


def kasa_olustur():
    if not kasa_var():
        _gh("release", "create", ETIKET, "--title", "LoRA kasası (şifreli)",
            "--notes", "Şifreli dosyalar. Sunucu açılınca otomatik çözülür. Silme.")


def dizin_oku(key):
    with tempfile.TemporaryDirectory() as t:
        if _gh("release", "download", ETIKET, "-p", "dizin.bin", "-D", t).returncode != 0:
            return {}
        cikti = os.path.join(t, "dizin.json")
        coz(os.path.join(t, "dizin.bin"), cikti, key)
        with open(cikti) as f:
            return json.load(f)


def dizin_yaz(dizin, key):
    with tempfile.TemporaryDirectory() as t:
        duz, sif = os.path.join(t, "d.json"), os.path.join(t, "dizin.bin")
        with open(duz, "w") as f:
            json.dump(dizin, f, ensure_ascii=False)
        sifrele(duz, sif, key)
        _gh("release", "upload", ETIKET, sif, "--clobber")


def dosya_adi(ad, key):
    return hashlib.sha256(key + ad.encode()).hexdigest()[:20] + ".bin"


def koy(ad, bilgi, key):
    """loralar/<ad>.safetensors dosyasını şifreleyip kasaya koyar, dizini günceller."""
    kasa_olustur()
    with tempfile.TemporaryDirectory() as t:
        hedef = os.path.join(t, dosya_adi(ad, key))
        sifrele(os.path.join(LORA_DIR, ad + ".safetensors"), hedef, key)
        r = _gh("release", "upload", ETIKET, hedef, "--clobber")
        if r.returncode != 0:
            raise RuntimeError("yükleme başarısız")
    dizin = dizin_oku(key)
    dizin[ad] = {**bilgi, "dosya": dosya_adi(ad, key)}
    dizin_yaz(dizin, key)


def kaldir(ad, key):
    _gh("release", "delete-asset", ETIKET, dosya_adi(ad, key), "-y")
    dizin = dizin_oku(key)
    if ad in dizin:
        dizin.pop(ad)
        dizin_yaz(dizin, key)


def indir():
    os.makedirs(LORA_DIR, exist_ok=True)
    key = anahtar()
    if not key:
        print("LORA_SIFRE yok: yeni LoRA'lar kalıcı saklanmayacak.")
        # Eski şifresiz release (zaten açık) varsa en azından bu açılışta kullanılsın
        if _gh("release", "view", "loralar").returncode == 0:
            _gh("release", "download", "loralar", "-D", LORA_DIR, "--clobber")
        return
    # Eski şifresiz release varsa: şifreleyip kasaya taşı, sonra sil
    if _gh("release", "view", "loralar").returncode == 0:
        with tempfile.TemporaryDirectory() as t:
            _gh("release", "download", "loralar", "-D", t)
            for f in os.listdir(t):
                if f.endswith(".safetensors"):
                    ad = f[:-12]
                    os.replace(os.path.join(t, f), os.path.join(LORA_DIR, f))
                    bilgi = {}
                    try:
                        with open(os.path.join(t, ad + ".json")) as j:
                            bilgi = json.load(j)
                    except Exception:  # noqa: BLE001
                        pass
                    with open(os.path.join(LORA_DIR, ad + ".json"), "w") as j:
                        json.dump(bilgi, j, ensure_ascii=False)
                    koy(ad, bilgi, key)
        _gh("release", "delete", "loralar", "-y", "--cleanup-tag")
        print("Eski şifresiz LoRA'lar şifrelenip taşındı, eski release silindi.")
    if not kasa_var():
        print("Kasada LoRA yok.")
        return
    dizin = dizin_oku(key)
    with tempfile.TemporaryDirectory() as t:
        for ad, bilgi in dizin.items():
            hedef = os.path.join(LORA_DIR, ad + ".safetensors")
            if os.path.exists(hedef):
                continue
            if _gh("release", "download", ETIKET, "-p", bilgi["dosya"], "-D", t, "--clobber").returncode != 0:
                continue
            coz(os.path.join(t, bilgi["dosya"]), hedef, key)
            os.remove(os.path.join(t, bilgi["dosya"]))
            with open(os.path.join(LORA_DIR, ad + ".json"), "w") as j:
                json.dump({k: v for k, v in bilgi.items() if k != "dosya"}, j, ensure_ascii=False)
    print(f"{len(dizin)} LoRA kasadan alındı.")


if __name__ == "__main__":
    if sys.argv[1:] == ["indir"]:
        indir()
