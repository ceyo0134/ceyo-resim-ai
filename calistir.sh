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

echo "İşlemci çekirdeği: $(nproc), RAM: $(free -g | awk '/Mem/{print $2}') GB"
bash comfy_baslat.sh
~/venv/bin/python sunucu.py > sunucu.log 2>&1 &
SPID=$!
TPID=""

# Tünel aç: önce Cloudflare (birkaç deneme), olmazsa localhost.run. Adresi URL'e yazar.
tunel_ac() {
  URL=""
  for deneme in 1 2 3 4; do
    : > tunel.log
    ./cloudflared tunnel --no-autoupdate --url http://127.0.0.1:8000 > tunel.log 2>&1 &
    TPID=$!
    for _ in $(seq 1 30); do
      URL=$(grep -o 'https://[a-z0-9-]*\.trycloudflare\.com' tunel.log | grep -v api.trycloudflare | head -1 || true)
      [ -n "$URL" ] && return 0
      kill -0 "$TPID" 2>/dev/null || break
      sleep 2
    done
    kill "$TPID" 2>/dev/null; cat tunel.log | tail -3
    echo "Cloudflare tüneli açılamadı (deneme $deneme), bekleniyor..."
    sleep $((deneme * 15))
  done
  echo "Yedek tünel: localhost.run"
  : > tunel.log
  ssh -o StrictHostKeyChecking=no -o ServerAliveInterval=30 -o ExitOnForwardFailure=yes \
    -R 80:127.0.0.1:8000 nokey@localhost.run > tunel.log 2>&1 &
  TPID=$!
  for _ in $(seq 1 30); do
    URL=$(grep -o 'https://[a-z0-9]*\.lhr\.life' tunel.log | head -1 || true)
    [ -n "$URL" ] && return 0
    sleep 2
  done
  return 1
}

echo "Sunucu hazırlanıyor..."
for _ in $(seq 1 300); do
  curl -sf http://127.0.0.1:8000/durum >/dev/null && break
  if ! kill -0 "$SPID" 2>/dev/null; then cat sunucu.log; exit 1; fi
  sleep 2
done
cat sunucu.log

tunel_ac || { cat tunel.log; exit 1; }
durum_yaz "$URL"
echo "HAZIR: $URL"
tail -n0 -f sunucu.log &

# Bekçi: sunucu ölürse çık, tünel düşerse yeniden aç.
while kill -0 "$SPID" 2>/dev/null; do
  sleep 20
  if ! kill -0 "$TPID" 2>/dev/null || ! curl -sf -m 15 "$URL/durum" >/dev/null; then
    sleep 10
    if ! curl -sf -m 15 "$URL/durum" >/dev/null; then
      echo "Tünel düştü, yeniden açılıyor..."
      kill "$TPID" 2>/dev/null
      tunel_ac && durum_yaz "$URL" && echo "YENİ ADRES: $URL"
    fi
  fi
done
cat sunucu.log | tail -20
exit 1
