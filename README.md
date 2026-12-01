# 🎨 Ceyo Resim AI

GitHub Actions sunucusunda (ekran kartı yok, işlemci) **SD-Turbo** ile resim çizen site.

- **Site:** `index.html` (GitHub Pages ile açılır)
- **Giriş:** GitHub token (repo + workflow izinli). Token sadece tarayıcında durur.
- **Aç / Kapat:** Sitedeki düğmeler `sunucu` workflow'unu başlatır / durdurur. Bir açılış en fazla ~5,8 saat sürer.
- **Model:** İlk açılışta Hugging Face'ten indirilir ve bu repoya **`model` release'i** olarak konur (+ Actions önbelleği). Sonraki açılışlarda tekrar indirilmez.
- **Hız:** 512×512, 1 adım ≈ birkaç saniye (işlemcide).

## Dosyalar
| Dosya | Ne işe yarar |
|---|---|
| `sunucu.py` | Modeli yükler, `/ciz` ile resim üretir, token'ı kontrol eder |
| `calistir.sh` | Sunucu + Cloudflare tüneli, adresi `durum` dalına yazar |
| `model_getir.sh` / `model_indir.py` | Modeli release'ten ya da Hugging Face'ten getirir |
| `.github/workflows/sunucu.yml` | Sunucu workflow'u |

Model lisansı: SD-Turbo, Stability AI Community License (ticari olmayan kullanım serbest).
