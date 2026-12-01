#!/usr/bin/env bash
# Modeli repodaki "model" sürümünden (release) alır. Yoksa Hugging Face'ten indirip
# parçalayarak repoya (release olarak) koyar; böylece model bir kez indirilir, hep repoda durur.
set -euo pipefail
if gh release view model >/dev/null 2>&1; then
  echo "Model repodan alınıyor..."
  mkdir -p /tmp/m
  gh release download model -p 'model.tar.part*' -D /tmp/m --clobber
  cat /tmp/m/model.tar.part* | tar -x -C .
  rm -rf /tmp/m
else
  echo "İlk kurulum: model Hugging Face'ten indiriliyor..."
  ~/venv/bin/python model_indir.py
  echo "Model repoya (release) yükleniyor..."
  tar -c model | split -b 1900M - /tmp/model.tar.part
  gh release create model /tmp/model.tar.part* \
    --title "Model (SD-Turbo + TAESD)" \
    --notes "Sunucu bu dosyaları otomatik kullanır. Silme." \
    || echo "UYARI: release yüklenemedi, önbellekten devam."
  rm -f /tmp/model.tar.part*
fi
du -sh model
