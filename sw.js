/* Hält Stimmwerk auf dem Handy auch ohne Internet bereit. Die Seite wird bei Netz erneuert, Beilagen ändern sich nie und kommen nach dem ersten Mal vom Gerät. */
const SEITE='stimmwerk-seite-6.1.0',BEILAGEN='stimmwerk-beilagen-1',GRUND=['./','manifest.webmanifest','symbol-180.png','symbol-192.png','beilagen/noten/index.json'];
self.addEventListener('install',e=>e.waitUntil(caches.open(SEITE).then(c=>c.addAll(GRUND)).then(()=>self.skipWaiting())));
self.addEventListener('activate',e=>e.waitUntil(caches.keys().then(l=>Promise.all(l.filter(n=>n.startsWith('stimmwerk-')&&n!==SEITE&&n!==BEILAGEN).map(n=>caches.delete(n)))).then(()=>self.clients.claim())));
const merke=async(speicher,anfrage,antwort)=>{if(antwort.ok)await (await caches.open(speicher)).put(anfrage,antwort.clone());return antwort};
self.addEventListener('fetch',e=>{
  const u=new URL(e.request.url);if(e.request.method!=='GET'||u.origin!==location.origin)return;
  if(u.pathname.includes('/beilagen/')&&!u.pathname.endsWith('index.json')&&!u.pathname.endsWith('liste.json')){e.respondWith(caches.match(e.request).then(a=>a||fetch(e.request).then(b=>merke(BEILAGEN,e.request,b))));return}
  e.respondWith(fetch(e.request).then(b=>merke(SEITE,e.request,b)).catch(()=>caches.match(e.request,{ignoreSearch:true}).then(a=>a||(e.request.mode==='navigate'?caches.match('./'):Response.error()))));
});
