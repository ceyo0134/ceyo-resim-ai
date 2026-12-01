#!/usr/bin/env bash
# Kullanım: model_getir.sh <release-etiketi> <klasör> <turbo|sd15>
# Modeli repodaki release'ten alır. Yoksa Hugging Face'ten indirip parçalayarak
# release olarak repoya koyar; böylece model bir kez indirilir, hep repoda durur.
set -euo pipefail
ETIKET=$1; KLASOR=$2; TUR=$3
if gh release view "$ETIKET" >/dev/null 2>&1; then
  echo "$KLASOR repodan alınıyor..."
  mkdir -p "/tmp/$ETIKET"
  gh release download "$ETIKET" -p 'model.tar.part*' -D "/tmp/$ETIKET" --clobber
  cat /tmp/$ETIKET/model.tar.part* | tar -x -C .
  rm -rf "/tmp/$ETIKET"
else
  echo "İlk kurulum: $TUR Hugging Face'ten indiriliyor..."
  ~/venv/bin/python model_indir.py "$TUR"
  rm -rf "$KLASOR/sd15/.cache" "$KLASOR/sd-turbo/.cache" "$KLASOR"/*/.cache 2>/dev/null || true
  echo "Repoya (release) yükleniyor..."
  tar -c "$KLASOR" | split -b 1900M - /tmp/model.tar.part
  gh release create "$ETIKET" /tmp/model.tar.part* \
    --title "Model: $TUR" --notes "Sunucu bu dosyaları otomatik kullanır. Silme." \
    || echo "UYARI: release yüklenemedi, önbellekten devam."
  rm -f /tmp/model.tar.part*
fi
du -sh "$KLASOR"
