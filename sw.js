// Ceyo Resim AI arka plan işçisi.
// Çizim bitince sunucu bildirim yollar; site kapalı/arka plandayken bile resim burada alınıp
// telefonun tarayıcısındaki kütüphaneye (IndexedDB) kaydedilir. Resim başka hiçbir yere gitmez.
const DB = "ceyoResimAI", SURUM = 2;

function vt() {
  return new Promise((ok, red) => {
    const r = indexedDB.open(DB, SURUM);
    r.onupgradeneeded = () => {
      const d = r.result;
      if (!d.objectStoreNames.contains("resimler")) d.createObjectStore("resimler", { keyPath: "id" });
      if (!d.objectStoreNames.contains("ayarlar")) d.createObjectStore("ayarlar", { keyPath: "k" });
    };
    r.onsuccess = () => ok(r.result);
    r.onerror = () => red(r.error);
  });
}
function al(db, st, k) {
  return new Promise(ok => {
    try {
      const r = db.transaction(st).objectStore(st).get(k);
      r.onsuccess = () => ok(r.result || null); r.onerror = () => ok(null);
    } catch { ok(null); }
  });
}
function koy(db, st, v) {
  return new Promise(ok => {
    const t = db.transaction(st, "readwrite");
    t.objectStore(st).put(v);
    t.oncomplete = () => ok(); t.onerror = () => ok();
  });
}

self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", e => e.waitUntil(self.clients.claim()));

self.addEventListener("push", e => {
  let v = {};
  try { v = e.data ? e.data.json() : {}; } catch {}
  e.waitUntil(isle(v));
});

async function isle(v) {
  const istemciler = await self.clients.matchAll({ type: "window", includeUncontrolled: true });
  const gorunur = istemciler.some(c => c.visibilityState === "visible");
  const haber = m => istemciler.forEach(c => c.postMessage(m));
  if (!v.is) return;
  if (v.durum === "hata") {
    haber({ tur: "hata", id: v.is });
    if (!gorunur) await self.registration.showNotification("Çizim başarısız", { body: "Resim çizilemedi. Siteye girip tekrar dene.", tag: v.is, icon: "ikon-192.png" });
    return;
  }
  const db = await vt();
  const tok = (await al(db, "ayarlar", "token") || {}).v;
  const url = (await al(db, "ayarlar", "url") || {}).v;
  let kaydedildi = false;
  if (tok && url && !(await al(db, "resimler", v.is))) {
    try {
      const r = await fetch(url + "/ciz/is/" + v.is, { headers: { "Authorization": "token " + tok }, cache: "no-store" });
      const d = await r.json();
      if (d.durum === "bitti") {
        delete d.durum; d.id = v.is; d.zaman = Date.now();
        await koy(db, "resimler", d);
        kaydedildi = true;
        fetch(url + "/ciz/teslim", { method: "POST", headers: { "Authorization": "token " + tok, "Content-Type": "application/json" }, body: JSON.stringify({ is: v.is }) }).catch(() => {});
      }
    } catch {}
  }
  haber({ tur: "yeni", id: v.is });
  if (!gorunur) {
    await self.registration.showNotification("Resim hazır 🎨", {
      body: (kaydedildi ? "Kütüphaneye kaydedildi: " : "") + (v.prompt || ""),
      tag: v.is, icon: "ikon-192.png", badge: "ikon-192.png", data: { id: v.is }
    });
  }
}

self.addEventListener("notificationclick", e => {
  e.notification.close();
  e.waitUntil((async () => {
    const hepsi = await self.clients.matchAll({ type: "window", includeUncontrolled: true });
    for (const c of hepsi) {
      if ("focus" in c) { c.postMessage({ tur: "kutuphane" }); return c.focus(); }
    }
    return self.clients.openWindow("./#kutuphane");
  })());
});
