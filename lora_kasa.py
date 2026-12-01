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


class SifreYanlis(Exception):
    pass


def _dizin_dosyadan(ad, key):
    with tempfile.TemporaryDirectory() as t:
        if _gh("release", "download", ETIKET, "-p", ad, "-D", t).returncode != 0:
            return None
        cikti = os.path.join(t, "d.json")
        try:
            coz(os.path.join(t, ad), cikti, key)
        except Exception as e:  # noqa: BLE001
            raise SifreYanlis() from e
        with open(cikti) as f:
            return json.load(f)


def dizin_oku(key):
    """Dizini okur. Ana dosya bozuksa yedekten okur. Şifre yanlışsa SifreYanlis (hiçbir şeye dokunulmaz)."""
    try:
        d = _dizin_dosyadan("dizin.bin", key)
        if d is not None:
            return d
    except SifreYanlis:
        d2 = _dizin_dosyadan("dizin-yedek.bin", key)  # o da yanlışsa SifreYanlis yükselir
        if d2 is not None:
            return d2
        raise
    d2 = _dizin_dosyadan("dizin-yedek.bin", key)
    return d2 or {}


def dizin_yaz(dizin, key):
    """Önce eski dizini yedek olarak saklar, sonra yenisini yazar. Başarısızsa hata verir."""
    with tempfile.TemporaryDirectory() as t:
        if _gh("release", "download", ETIKET, "-p", "dizin.bin", "-D", t).returncode == 0:
            os.replace(os.path.join(t, "dizin.bin"), os.path.join(t, "dizin-yedek.bin"))
            _gh("release", "upload", ETIKET, os.path.join(t, "dizin-yedek.bin"), "--clobber")
        duz, sif = os.path.join(t, "d.json"), os.path.join(t, "dizin.bin")
        with open(duz, "w") as f:
            json.dump(dizin, f, ensure_ascii=False)
        sifrele(duz, sif, key)
        if _gh("release", "upload", ETIKET, sif, "--clobber").returncode != 0:
            raise RuntimeError("dizin yazılamadı")


def dosya_adi(ad, key):
    return hashlib.sha256(key + ad.encode()).hexdigest()[:20] + ".bin"


def ozet(yol):
    h = hashlib.sha256()
    with open(yol, "rb") as f:
        for p in iter(lambda: f.read(1 << 20), b""):
            h.update(p)
    return h.hexdigest()


def koy(ad, bilgi, key):
    """loralar/<ad>.safetensors dosyasını şifreleyip kasaya koyar, dizini günceller.
    Yükleme 3 kez denenir; olmazsa hata verir (yerel dosyaya dokunulmaz)."""
    kasa_olustur()
    yerel = os.path.join(LORA_DIR, ad + ".safetensors")
    with tempfile.TemporaryDirectory() as t:
        hedef = os.path.join(t, dosya_adi(ad, key))
        sifrele(yerel, hedef, key)
        for _ in range(3):
            if _gh("release", "upload", ETIKET, hedef, "--clobber").returncode == 0:
                break
        else:
            raise RuntimeError("yükleme başarısız")
    dizin = dizin_oku(key)
    dizin[ad] = {**{k: v for k, v in bilgi.items() if k != "dosya"}, "dosya": dosya_adi(ad, key), "ozet": ozet(yerel)}
    dizin_yaz(dizin, key)


def dogrula(ad, key):
    """Kasadaki kopyayı indirip çözer ve yerel dosyayla birebir aynı mı bakar."""
    dizin = dizin_oku(key)
    if ad not in dizin:
        return False
    with tempfile.TemporaryDirectory() as t:
        if _gh("release", "download", ETIKET, "-p", dizin[ad]["dosya"], "-D", t).returncode != 0:
            return False
        cozulen = os.path.join(t, "c")
        try:
            coz(os.path.join(t, dizin[ad]["dosya"]), cozulen, key)
        except Exception:  # noqa: BLE001
            return False
        return ozet(cozulen) == ozet(os.path.join(LORA_DIR, ad + ".safetensors"))


def kaldir(ad, key):
    _gh("release", "delete-asset", ETIKET, dosya_adi(ad, key), "-y")
    dizin = dizin_oku(key)
    if ad in dizin:
        dizin.pop(ad)
        dizin_yaz(dizin, key)


def _eskiyi_indir():
    """Eski şifresiz 'loralar' release'indeki LoRA'ları loralar/ klasörüne alır. Release'e dokunmaz."""
    adlar = []
    with tempfile.TemporaryDirectory() as t:
        if _gh("release", "download", "loralar", "-D", t).returncode != 0:
            return adlar
        for f in sorted(os.listdir(t)):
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
                adlar.append((ad, bilgi))
    return adlar


def indir():
    """Açılışta çalışır. KURAL: hiçbir LoRA, kasada birebir doğrulanmadan silinmez."""
    os.makedirs(LORA_DIR, exist_ok=True)
    key = anahtar()
    eski_var = _gh("release", "view", "loralar").returncode == 0
    if not key:
        print("LORA_SIFRE yok: yeni LoRA'lar kalıcı saklanmayacak.")
        if eski_var:
            _eskiyi_indir()
        return
    # 1) Kasadakileri al (şifre yanlışsa hiçbir şeye dokunma)
    try:
        dizin = dizin_oku(key) if kasa_var() else {}
    except SifreYanlis:
        print("UYARI: LORA_SIFRE kasayı açmıyor (şifre değişmiş olabilir). Hiçbir şey silinmedi/değiştirilmedi.")
        if eski_var:
            _eskiyi_indir()
        with open(os.path.join(LORA_DIR, ".sifre_yanlis"), "w") as f:
            f.write("1")
        return
    with tempfile.TemporaryDirectory() as t:
        for ad, bilgi in dizin.items():
            hedef = os.path.join(LORA_DIR, ad + ".safetensors")
            if os.path.exists(hedef):
                continue
            if _gh("release", "download", ETIKET, "-p", bilgi["dosya"], "-D", t, "--clobber").returncode != 0:
                print("UYARI: bir LoRA kasadan indirilemedi (kasada duruyor)")
                continue
            coz(os.path.join(t, bilgi["dosya"]), hedef, key)
            os.remove(os.path.join(t, bilgi["dosya"]))
            with open(os.path.join(LORA_DIR, ad + ".json"), "w") as j:
                json.dump({k: v for k, v in bilgi.items() if k not in ("dosya", "ozet")}, j, ensure_ascii=False)
    print(f"{len(dizin)} LoRA kasadan alındı.")
    # 2) Eski şifresiz LoRA'ları kasaya taşı; eski release SADECE hepsi doğrulanınca silinir
    if eski_var:
        eskiler = _eskiyi_indir()
        hepsi_tamam = True
        for ad, bilgi in eskiler:
            try:
                if not dogrula(ad, key):
                    koy(ad, bilgi, key)
                if not dogrula(ad, key):
                    hepsi_tamam = False
            except Exception as e:  # noqa: BLE001
                print("UYARI: bir LoRA kasaya taşınamadı:", type(e).__name__)
                hepsi_tamam = False
        if hepsi_tamam:
            _gh("release", "delete", "loralar", "-y", "--cleanup-tag")
            print(f"{len(eskiler)} eski LoRA şifrelenip doğrulandı; eski açık release silindi.")
        else:
            print("UYARI: bazı LoRA'lar doğrulanamadı; eski release SİLİNMEDİ, sonraki açılışta tekrar denenecek.")


if __name__ == "__main__":
    if sys.argv[1:] == ["indir"]:
        indir()
