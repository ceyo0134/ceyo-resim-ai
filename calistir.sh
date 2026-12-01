#!/usr/bin/env bash
# Sunucuyu ve Cloudflare tünelini başlatır, adresi "durum" dalına yazar.
set -uo pipefail

durum_yaz() {
  local icerik eski sha
  icerik=$(printf '{"url":"%s","run_id":"%s","zaman":"%s"}' "$1" "$GITHUB_RUN_ID" "$(date -u +%FT%TZ)" | base64 -w0)
  if ! gh api "repos/$GITHUB_REPOSITORY/branches/durum" >/dev/null 2>&1; then
    sha=$(gh api "repos/$GITHUB_REPOSITORY/git/ref/heads/$GITHUB_REF_NAME" -q .object.sha)
    gh api "repos/$GITHUB_REPOSITORY/git/refs" -f ref=refs/heads/durum -f sha="$sha" >/dev/null
  fi
  eski=$(gh api "repos/$GITHUB_REPOSITORY/contents/durum.json?ref=durum" -q .sha 2>/dev/null || true)
  if [ -n "$eski" ]; then
    gh api -X PUT "repos/$GITHUB_REPOSITORY/contents/durum.json" -f message="durum [skip ci]" \
      -f content="$icerik" -f branch=durum -f sha="$eski" >/dev/null
  else
    gh api -X PUT "repos/$GITHUB_REPOSITORY/contents/durum.json" -f message="durum [skip ci]" \
      -f content="$icerik" -f branch=durum >/dev/null
  fi
}

~/venv/bin/python sunucu.py > sunucu.log 2>&1 &
SPID=$!
./cloudflared tunnel --no-autoupdate --url http://127.0.0.1:8000 > tunel.log 2>&1 &

echo "Sunucu hazırlanıyor..."
for _ in $(seq 1 300); do
  curl -sf http://127.0.0.1:8000/durum >/dev/null && break
  if ! kill -0 "$SPID" 2>/dev/null; then cat sunucu.log; exit 1; fi
  sleep 2
done
cat sunucu.log

URL=""
for _ in $(seq 1 60); do
  URL=$(grep -o 'https://[a-z0-9-]*\.trycloudflare\.com' tunel.log | head -1 || true)
  [ -n "$URL" ] && break
  sleep 2
done
if [ -z "$URL" ]; then cat tunel.log; exit 1; fi

durum_yaz "$URL"
echo "HAZIR: $URL"

tail -n0 -f sunucu.log &
wait "$SPID"
