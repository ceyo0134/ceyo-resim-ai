#!/usr/bin/env bash
# Anima dosyalarını repodaki "model-anima" release'inden indirip açar.
set -euo pipefail
gh release view model-anima >/dev/null 2>&1 || { echo "model-anima release yok"; exit 2; }
PARCALAR=$(gh release view model-anima --json assets -q '.assets[].name' | grep '^model.tar.part' | sort)
( for p in $PARCALAR; do gh release download model-anima -p "$p" -O -; done ) | tar -x -C .
du -sh model_anima
