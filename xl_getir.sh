#!/usr/bin/env bash
# SDXL dosyalarını repodaki "model-sdxl" release'inden indirip açar (diske ikinci kopya yazmadan).
set -euo pipefail
gh release view model-sdxl >/dev/null 2>&1 || { echo "model-sdxl release yok"; exit 2; }
PARCALAR=$(gh release view model-sdxl --json assets -q '.assets[].name' | grep '^model.tar.part' | sort)
( for p in $PARCALAR; do gh release download model-sdxl -p "$p" -O -; done ) | tar -x -C .
du -sh model_xl
