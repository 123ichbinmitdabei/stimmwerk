/* Hält Stimmwerk auf dem Handy auch ohne Internet bereit. Die Seite wird bei Netz erneuert, Beilagen ändern sich nie und kommen nach dem ersten Mal vom Gerät. */
const SEITE='stimmwerk-seite-8.3.0',BEILAGEN='stimmwerk-beilagen-2',HOEREN='stimmwerk-hoeren-1',GETEILT='stimmwerk-geteilt',GRUND=['./','manifest.webmanifest','symbol-180.png','symbol-192.png','beilagen/noten/index.json'];
self.addEventListener('install',e=>e.waitUntil(caches.open(SEITE).then(c=>c.addAll(GRUND)).then(()=>self.skipWaiting())));
self.addEventListener('activate',e=>e.waitUntil(caches.keys().then(l=>Promise.all(l.filter(n=>n.startsWith('stimmwerk-')&&![SEITE,BEILAGEN,HOEREN,GETEILT].includes(n)).map(n=>caches.delete(n)))).then(()=>self.clients.claim())));
/** Merkt sich eine Antwort nebenher. Ist der Speicher voll, geht es trotzdem weiter, nur eben ohne Vorrat. */
const merke=async(speicher,anfrage,antwort)=>{if(antwort.status===200){const k=antwort.clone();caches.open(speicher).then(c=>c.put(anfrage,k)).catch(e=>console.warn('Nicht gemerkt: '+anfrage.url,e))}return antwort};
/** Mit diesen zwei Kopfzeilen darf das Hörwerk mehrere Prozessorkerne zugleich nutzen. GitHub Pages schickt sie nicht mit. */
const abgeschirmt=a=>{if(!a||!a.ok||a.type==='opaqueredirect')return a;const k=new Headers(a.headers);k.set('Cross-Origin-Opener-Policy','same-origin');k.set('Cross-Origin-Embedder-Policy','credentialless');k.set('Cross-Origin-Resource-Policy','same-origin');return new Response(a.body,{status:a.status,statusText:a.statusText,headers:k})};
/** Dateien, die eine andere App mit Stimmwerk teilt, warten im Zwischenspeicher, bis die Seite offen ist. */
async function geteilt(e){
  try{const f=await e.request.formData(),c=await caches.open(GETEILT);let i=0;for(const d of f.getAll('dateien'))if(d&&d.name)await c.put(`./geteilt/${Date.now()}-${i++}`,new Response(d,{headers:{'x-name':encodeURIComponent(d.name),'content-type':d.type||'application/octet-stream'}}))}catch(x){console.warn('Geteiltes nicht angekommen',x);return Response.redirect('./#geteiltnicht',303)}
  return Response.redirect('./#geteilt',303);
}
self.addEventListener('fetch',e=>{
  const u=new URL(e.request.url);if(u.origin!==location.origin)return;
  if(e.request.method==='POST'&&u.pathname.endsWith('/teilen')){e.respondWith(geteilt(e));return}
  // Die Modelle merkt sich das Hörwerk selbst.
  // Die Mikrofonseite spricht mit einem zweiten Fenster. Abgeschirmt wie der Rest wäre die Verbindung dazwischen gekappt.
  if(e.request.method!=='GET'||u.pathname.includes('/hoeren/modelle/')||u.pathname.endsWith('/mikrofon.html'))return;
  if(u.pathname.includes('/hoeren/ort/')){e.respondWith(caches.match(e.request).then(a=>a||fetch(e.request).then(b=>merke(HOEREN,e.request,b))).then(abgeschirmt));return}
  if(u.pathname.includes('/beilagen/')&&!u.pathname.endsWith('index.json')&&!u.pathname.endsWith('liste.json')){e.respondWith(caches.match(e.request).then(a=>a||fetch(e.request).then(b=>merke(BEILAGEN,e.request,b))));return}
  e.respondWith(fetch(e.request).then(b=>merke(SEITE,e.request,b)).catch(()=>caches.match(e.request,{ignoreSearch:true}).then(a=>a||(e.request.mode==='navigate'?caches.match('./'):Response.error()))).then(abgeschirmt));
});
