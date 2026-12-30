/* Rechnet im Hintergrund: trennt Gesang und Musik (Spleeter) und schreibt den Text auf (Whisper).
   Läuft als Worker im Browser, damit das Einlesen auch ohne die Box geht. Nichts davon verlässt das Gerät. */
let ort,MODELLE='',DATEIEN={};
const sag=(stufe,p)=>postMessage({art:'stand',stufe,p}),N=4096,H=1024,F=512,RAND=32,B=1024;
/** Schnelle Fouriertransformation mit fester Länge, rechnet an Ort und Stelle. */
function fourier(n){
  const c=new Float32Array(n/2),s=new Float32Array(n/2),r=new Uint32Array(n),b=Math.log2(n);
  for(let i=0;i<n/2;i++){c[i]=Math.cos(2*Math.PI*i/n);s[i]=Math.sin(2*Math.PI*i/n)}
  for(let i=0;i<n;i++){let x=i,y=0;for(let k=0;k<b;k++){y=y<<1|x&1;x>>=1}r[i]=y}
  return (re,im)=>{
    for(let i=0;i<n;i++){const j=r[i];if(j>i){let t=re[i];re[i]=re[j];re[j]=t;t=im[i];im[i]=im[j];im[j]=t}}
    for(let l=2;l<=n;l<<=1){const h=l>>1,w=n/l;for(let a=0;a<n;a+=l)for(let k=0,q=0;k<h;k++,q+=w){const i=a+k,j=i+h,x=re[j]*c[q]+im[j]*s[q],y=im[j]*c[q]-re[j]*s[q];re[j]=re[i]-x;im[j]=im[i]-y;re[i]+=x;im[i]+=y}}
  };
}
const fft=fourier(N),FEN=Float32Array.from({length:N},(_,i)=>.5-.5*Math.cos(2*Math.PI*i/N));
/** Ein Modell laden, Fortschritt melden und im Zwischenspeicher des Browsers behalten. */
async function hole(name,nr,von){
  // Auf der Box kommen die Dateien fertig aus der App, sonst aus dem Netz und danach aus dem Zwischenspeicher.
  if(DATEIEN[name]){const b=new Uint8Array(await (await fetch(DATEIEN[name])).arrayBuffer());sag('vorbereiten',(nr+1)/von);return b}
  const url=MODELLE+name,lager=typeof caches==='undefined'?null:await caches.open('stimmwerk-hoeren-1').catch(()=>null);let a=lager&&await lager.match(url);
  if(!a){a=await fetch(url);if(!a.ok)throw new Error('Das Rechenwerk ließ sich nicht laden. Bist du im Internet?');
    const g=Number(a.headers.get('content-length'))||0,l=[],r=a.body.getReader();let da=0;for(;;){const {done,value}=await r.read();if(done)break;l.push(value);da+=value.length;if(g)sag('vorbereiten',(nr+Math.min(1,da/g))/von)}
    const b=new Blob(l);if(lager)try{await lager.put(url,new Response(b))}catch(e){console.warn('Kein Platz zum Merken',e)}sag('vorbereiten',(nr+1)/von);return new Uint8Array(await b.arrayBuffer())}
  sag('vorbereiten',(nr+1)/von);return new Uint8Array(await a.arrayBuffer());
}
/** Große Modelle liegen in Teilen da, weil GitHub nur Dateien bis 100 MB nimmt. */
async function holeGanz(n,nr,von){const T=GROSS[n];if(!T)return hole(n+'.onnx',nr,von);let g=null,p=0;for(let i=0;i<T[0];i++){const b=await hole(`${n}.${i}`,nr+i/T[0],von);g=g||new Uint8Array(T[1]);g.set(b,p);p+=b.length}return g}
const GROSS={'small-encoder':[2,112442483],'small-decoder':[3,261936044]};
const auf=x=>ort.InferenceSession.create(x,{executionProviders:['wasm'],graphOptimizationLevel:'all',enableCpuMemArena:false,enableMemPattern:false});
/** Gesang und Begleitung trennen. Die Begleitung ist das Original minus Gesang, so bleiben ihre Höhen erhalten. */
async function trenne(L,R,mS,mR){
  const n=L.length,frames=Math.ceil(n/H)+4,stimme=[new Float32Array(n),new Float32Array(n)],K=[L,R],schritt=F-2*RAND,halb=N/2;
  const re=new Float32Array(N),im=new Float32Array(N),SR=new Float32Array(F*(halb+1)),SI=new Float32Array(F*(halb+1)),TR=new Float32Array(F*(halb+1)),TI=new Float32Array(F*(halb+1));
  const norm=1/(N*1.5);let runde=0;const runden=Math.ceil(frames/schritt);
  for(let f0=-RAND;f0+RAND<frames;f0+=schritt){
    const x=new Float32Array(2*F*B);
    // Beide Kanäle in einem Rutsch: links als Realteil, rechts als Imaginärteil.
    for(let f=0;f<F;f++){const a=(f0+f)*H-halb;for(let i=0;i<N;i++){const p=a+i,ok=p>=0&&p<n;re[i]=ok?L[p]*FEN[i]:0;im[i]=ok?R[p]*FEN[i]:0}fft(re,im);
      const o=f*(halb+1);for(let k=0;k<=halb;k++){const q=(N-k)%N,ar=(re[k]+re[q])/2,ai=(im[k]-im[q])/2,br=(im[k]+im[q])/2,bi=(re[q]-re[k])/2;SR[o+k]=ar;SI[o+k]=ai;TR[o+k]=br;TI[o+k]=bi;if(k<B){x[f*B+k]=Math.hypot(ar,ai);x[F*B+f*B+k]=Math.hypot(br,bi)}}}
    const t=new ort.Tensor('float32',x,[2,1,F,B]),v=(await mS.run({x:t})).y.data,m=(await mR.run({x:t})).y.data;
    for(let f=RAND;f<F-RAND;f++){const a=(f0+f)*H-halb,o=f*(halb+1);if(a>=n)break;let ml=0,mr=0;
      const maske=(c,k)=>{const i=c*F*B+f*B+k,p=v[i]*v[i],q=m[i]*m[i];return (p+5e-11)/(p+q+1e-10)};
      for(let k=B-120;k<B;k++){ml+=maske(0,k)/120;mr+=maske(1,k)/120}
      for(let k=0;k<=halb;k++){const g=k<B?maske(0,k):ml,h=k<B?maske(1,k):mr,ar=SR[o+k]*g,ai=SI[o+k]*g,br=TR[o+k]*h,bi=TI[o+k]*h,q=(N-k)%N;re[k]=ar-bi;im[k]=ai+br;if(q!==k){re[q]=ar+bi;im[q]=br-ai}}
      // Rückweg: vorwärts rechnen mit vertauschten Teilen ergibt die Umkehrung.
      fft(im,re);for(let i=Math.max(0,-a),e=Math.min(N,n-a);i<e;i++){const w=FEN[i]*norm;stimme[0][a+i]+=re[i]*w;stimme[1][a+i]+=im[i]*w}}
    sag('trennen',Math.min(1,++runde/runden));
  }
  return stimme;
}
/** Auf eine andere Abtastrate, mit weichem Filter gegen Spiegeltöne. */
function rate(x,von,nach){
  const r=von/nach,n=Math.floor(x.length/r),y=new Float32Array(n),W=Math.ceil(8*r);
  for(let i=0;i<n;i++){const p=i*r,a=Math.max(0,Math.ceil(p-W)),e=Math.min(x.length-1,Math.floor(p+W));let s=0,g=0;for(let j=a;j<=e;j++){const u=(j-p)/r*.94,w=(Math.abs(u)<1e-6?1:Math.sin(Math.PI*u)/(Math.PI*u))*(.5+.5*Math.cos(Math.PI*(j-p)/W));s+=x[j]*w;g+=w}y[i]=g?s/g:0}
  return y;
}
/* ---- Whisper ---- */
const MEL=(()=>{const hz=m=>m<15?m*200/3:1000*Math.exp((m-15)*Math.log(6.4)/27),mel=f=>f<1000?f*3/200:15+Math.log(f/1000)*27/Math.log(6.4),p=Array.from({length:82},(_,i)=>hz(mel(8000)*i/81));
  return Array.from({length:80},(_,i)=>{const [a,b,c]=p.slice(i,i+3),w=[];for(let k=0;k<=200;k++){const f=k*40,v=Math.max(0,Math.min((f-a)/(b-a),(c-f)/(c-b)))*2/(c-a);if(v>0)w.push([k,v])}return w})})();
const C4=Float32Array.from({length:400},(_,i)=>Math.cos(2*Math.PI*i/400)),S4=Float32Array.from({length:400},(_,i)=>Math.sin(2*Math.PI*i/400)),W4=Float32Array.from({length:400},(_,i)=>.5-.5*Math.cos(2*Math.PI*i/400));
function melbild(x){
  const T=3000,aus=new Float32Array(80*T),b=new Float32Array(400),e=new Float32Array(201);let max=-1e9;const da=Math.min(T,Math.ceil(x.length/160)+2);aus.fill(-10);
  // 400 Punkte: gerade und ungerade Hälfte getrennt, das halbiert die Arbeit.
  for(let t=0;t<da;t++){const a=t*160-200;for(let i=0;i<400;i++){let p=a+i;if(p<0)p=-p;b[i]=p<x.length?x[p]*W4[i]:0}
    for(let k=0;k<=100;k++){let gr=0,gi=0,ur=0,ui=0;for(let i=0,q=0,q1=k;i<400;i+=2){gr+=b[i]*C4[q];gi-=b[i]*S4[q];ur+=b[i+1]*C4[q1];ui-=b[i+1]*S4[q1];q=(q+2*k)%400;q1=(q1+2*k)%400}e[k]=(gr+ur)**2+(gi+ui)**2;e[200-k]=(gr-ur)**2+(gi-ui)**2}
    for(let m=0;m<80;m++){let s=0;for(const [k,w] of MEL[m])s+=e[k]*w;const v=Math.log10(Math.max(1e-10,s));aus[m*T+t]=v;if(v>max)max=v}}
  for(let i=0;i<aus.length;i++)aus[i]=(Math.max(aus[i],max-8)+4)/4;return new ort.Tensor('float32',aus,[1,80,T]);
}
/** So viele Marken passen in das Gedächtnis des Schreibwerks. Das Original nimmt 448, für eine halbe Minute Gesang reichen weniger. */
const PLATZ=200;
const SOT=50258,DE=50261,EN=50259,TRANS=50359,EOT=50257,STUMM=50362,OHNEZEIT=50363,ZEIT=50364;
/** Ein Stück von höchstens 29 Sekunden aufschreiben. Liefert Text mit Zeiten. */
async function schreibe(enc,dec,worte,x,sprache,sperr,groesse=[6,512]){
  const [S,Z]=groesse;
  const k=await enc.run({mel:melbild(x)}),ck=k.n_layer_cross_k,cv=k.n_layer_cross_v;let sk,sv,pos;const leer=()=>{sk=new ort.Tensor('float32',new Float32Array(S*PLATZ*Z),[S,1,PLATZ,Z]);sv=new ort.Tensor('float32',new Float32Array(S*PLATZ*Z),[S,1,PLATZ,Z]);pos=0};leer();
  const schritt=async t=>{const a=await dec.run({tokens:new ort.Tensor('int64',BigInt64Array.from(t,BigInt),[1,t.length]),in_n_layer_self_k_cache:sk,in_n_layer_self_v_cache:sv,n_layer_cross_k:ck,n_layer_cross_v:cv,offset:new ort.Tensor('int64',BigInt64Array.of(BigInt(pos)),[1])});sk=a.out_n_layer_self_k_cache;sv=a.out_n_layer_self_v_cache;pos+=t.length;const d=a.logits.data;return d.subarray(d.length-51865)};
  let l=await schritt([SOT]),sp=sprache==='de'?DE:sprache==='en'?EN:0;if(!sp){sp=EN;for(let i=50259;i<50358;i++)if(l[i]>l[sp])sp=i}
  let fremd=0;{let s=0;const m=Math.max(...l.subarray(50257));fremd=Math.exp(l[STUMM]-m)}
  // Mehrere Marken auf einmal nimmt das Modell nur ganz am Anfang.
  leer();l=await schritt([SOT,sp,TRANS]);const aus=[],max=Math.min(PLATZ-8,Math.ceil(x.length/16000*9)+20),ende=x.length/16000;let zeit=0,offen=true,log=0;
  for(let i=0;i<max;i++){
    l=Float32Array.from(l);for(const q of sperr)l[q]=-1e9;for(let q=EOT+1;q<=OHNEZEIT;q++)l[q]=-1e9;
    const v=aus[aus.length-1],vv=aus[aus.length-2];
    if(!i)for(let q=0;q<l.length;q++)if(q<ZEIT||q>ZEIT+50)l[q]=-1e9;
    if(i&&v>=ZEIT){if(vv===undefined||vv>=ZEIT)for(let q=ZEIT;q<l.length;q++)l[q]=-1e9;else for(let q=0;q<EOT;q++)l[q]=-1e9}
    for(let q=ZEIT;q<ZEIT+zeit;q++)l[q]=-1e9;for(let q=ZEIT+Math.ceil((ende+.3)*50);q<l.length;q++)l[q]=-1e9;
    // Sind alle Zeitmarken zusammen wahrscheinlicher als das beste Wort, kommt jetzt eine Zeitmarke.
    let bw=-1e9,b=EOT,bz=-1e9,z=0;for(let q=0;q<ZEIT;q++)if(l[q]>bw){bw=l[q];b=q}for(let q=ZEIT;q<l.length;q++)if(l[q]>bz){bz=l[q];z=q}
    let sum=0;const m=Math.max(bw,bz);for(let q=ZEIT;q<l.length;q++)sum+=Math.exp(l[q]-m);if(sum>Math.exp(bw-m))b=z;let alles=0;for(let q=0;q<l.length;q++)alles+=Math.exp(l[q]-m);log+=l[b]-m-Math.log(alles);
    if(b===EOT)break;if(b>=ZEIT)zeit=b-ZEIT+(v>=ZEIT||!aus.length?0:1);aus.push(b);if(haengtSchon(aus))break;l=await schritt([b]);
  }
  const st=[];let a=0,c=[];const dek=new TextDecoder(),fertig=e=>{if(c.length){let n=0;for(const q of c)n+=worte[q].length;const u=new Uint8Array(n);n=0;for(const q of c){u.set(worte[q],n);n+=worte[q].length}st.push([a,e,dek.decode(u).trim()]);c=[]}};
  for(const q of aus)if(q>=ZEIT){const t=(q-ZEIT)/50;if(c.length)fertig(t);a=t}else c.push(q);fertig(ende);
  return {stuecke:st,sprache:sp===DE?'de':sp===EN?'en':'',guete:log/Math.max(1,aus.length),fremd,haengt:haengtSchon(aus)};
}
/** Dieselbe Wortfolge viermal hintereinander: Da hängt das Schreibwerk. */
function haengtSchon(t){const l=t.filter(x=>x<ZEIT);for(let n=1;n<=12;n++){if(l.length<n*4||n*4<8)continue;let k=l.length-n*3;while(k<l.length&&l[k]===l[k-n])k++;if(k===l.length)return true}return false}
/** Zusammenhängende Gesangsstellen, höchstens so lang, wie Whisper auf einmal hört. Geteilt wird an der leisesten Stelle. */
function stellen(x,r){
  const h=Math.round(r/50),e=[];for(let a=0;a+h<=x.length;a+=h){let s=0;for(let i=a;i<a+h;i++)s+=x[i]*x[i];e.push(Math.sqrt(s/h))}
  const g=Math.max(.002,([...e].sort((a,b)=>a-b)[Math.floor(e.length*.95)]||0)*.08),roh=[];
  for(let i=0;i<e.length;i++){if(e[i]<=g)continue;let l=i,j=i;for(;j<e.length&&j-l<18;j++)if(e[j]>g)l=j;if(l-i>12)roh.push([i,l+1]);i=j-1}
  const teile=[];for(let [a,z] of roh){while(z-a>1300){let k=a+800;for(let i=a+700;i<a+1300;i++)if(e[i]<e[k])k=i;teile.push([a,k]);a=k}teile.push([a,z])}
  const aus=[];for(const [a,z] of teile){const v=aus[aus.length-1];if(v&&z-v[0]<=1300&&a-v[1]<125)v[1]=z;else aus.push([a,z])}return aus.map(([a,z])=>[a/50,z/50]);
}
async function aufschreiben(ton16,stimme16,bereiche,sprache,gross){
  const N1=gross?'small-':'',G1=gross?[12,768]:[6,512];
  const [e,d,t]=[await holeGanz(N1+'encoder',0,3),await holeGanz(N1+'decoder',1,3),await hole('tokens.txt',2,3)],enc=await auf(e),dec=await auf(d),worte=[];
  for(const z of new TextDecoder().decode(t).split('\n')){const [b,i]=z.split(' ');if(i>=0&&Number(i)<EOT)try{worte[Number(i)]=Uint8Array.from(atob(b),c=>c.charCodeAt(0))}catch(e){worte[Number(i)]=new Uint8Array(0)}}
  const sperr=[...'1,2,7,8,9,10,14,25,26,27,28,29,31,58,59,60,61,62,63,90,91,92,93,359,503,522,542,873,893,902,918,922,931,1350,1853,1982,2460,2627,3246,3253,3268,3536,3846,3961,4183,4667,6585,6647,7273,9061,9383,10428,10929,11938,12033,12331,12562,13793,14157,14635,15265,15618,16553,16604,18362,18956,20075,21675,22520,26130,26161,26435,28279,29464,31650,32302,32470,36865,42863,47425,49870,50254'.split(',').map(Number)],abschnitte=[],st={};
  sag('schreiben',0);
  // Die Sprache wird am ganzen Lied bestimmt, nicht an jeder Stelle neu.
  const nimm=(x,a,z)=>x.subarray(Math.max(0,Math.floor((a-.25)*16000)),Math.min(x.length,Math.ceil((z+.3)*16000)));
  if(!sprache&&bereiche.length>1){const l=[...bereiche].sort((p,q)=>q[1]-q[0]-p[1]+p[0]).slice(0,2);for(const [a,z] of l){const r=await schreibe(enc,dec,worte,nimm(stimme16||ton16,a,Math.min(z,a+12)),'',sperr,G1);if(r.sprache)st[r.sprache]=(st[r.sprache]||0)+z-a}sprache=Object.keys(st).sort((a,b)=>st[b]-st[a])[0]||''}
  for(let i=0;i<bereiche.length;i++){
    const [a,z]=bereiche[i],lies=async(x,a,z)=>({...await schreibe(enc,dec,worte,nimm(x,a,z),sprache,sperr,G1),ab:Math.max(0,a-.25),bis:z+.3}),wert=r=>(r.haengt?-9:0)+r.guete+Math.min(0,(r.stuecke.map(s=>s[2]).join(' ').length/(z-a)-2)*.4);
    // Zweimal hören, einmal mit Musik und einmal nur die Stimme. Das sicherere Ergebnis gilt.
    let r=[await lies(ton16,a,z)];if(stimme16&&(wert(r[0])>-.25?false:true)){const q=await lies(stimme16,a,z);if(wert(q)>wert(r[0]))r=[q]}
    if(r[0].haengt){const m=(a+z)/2;r=(await Promise.all([[a,m],[m,z]].map(async([p,q])=>lies(stimme16||ton16,p,q)))).filter(x=>!x.haengt)}
    for(const q of r)abschnitte.push(q);sag('schreiben',(i+1)/bereiche.length);
  }
  await enc.release();await dec.release();return {abschnitte,sprache};
}
/* ---- Stimmabdruck (WeSpeaker): 512 Zahlen, die einen Menschen von einem anderen unterscheiden ---- */
const fft512=fourier(512),BANK=(()=>{const mel=f=>1127*Math.log(1+f/700),a=mel(20),d=(mel(8000)-a)/81;return Array.from({length:80},(_,i)=>{const l=a+i*d,c=l+d,r=c+d,w=[];for(let k=0;k<256;k++){const m=mel(k*31.25),v=m>l&&m<r?(m<=c?(m-l)/d:(r-m)/d):0;if(v>0)w.push([k,v])}return w})})(),HAM=Float32Array.from({length:400},(_,i)=>.54-.46*Math.cos(2*Math.PI*i/399));
async function abdruecke(x,zeilen){
  const m=await auf(await hole('abdruck.onnx',0,1)),aus=[];
  for(let q=0;q<zeilen.length;q++){
    const [i,a,z]=zeilen[q],s=x.subarray(Math.max(0,Math.floor(a*16000)),Math.min(x.length,Math.ceil(Math.min(z,a+10)*16000))),T=Math.floor((s.length-400)/160)+1;if(T<60)continue;
    const b=new Float32Array(T*80),re=new Float32Array(512),im=new Float32Array(512);
    for(let t=0;t<T;t++){re.fill(0);im.fill(0);let g=0;for(let k=0;k<400;k++)g+=s[t*160+k]*32768;g/=400;let v=s[t*160]*32768-g;for(let k=0;k<400;k++){const w=s[t*160+k]*32768-g;re[k]=(w-.97*v)*HAM[k];v=w}fft512(re,im);
      for(let k=0;k<80;k++){let e=0;for(const [p,w] of BANK[k])e+=(re[p]*re[p]+im[p]*im[p])*w;b[t*80+k]=Math.log(Math.max(1.19e-7,e))}}
    for(let k=0;k<80;k++){let g=0;for(let t=0;t<T;t++)g+=b[t*80+k];g/=T;for(let t=0;t<T;t++)b[t*80+k]-=g}
    const r=await m.run({feats:new ort.Tensor('float32',b,[1,T,80])}),v=r[m.outputNames[0]].data,n=Math.hypot(...v);aus.push({i,v:Float32Array.from(v,w=>w/n)});sag('personen',(q+1)/zeilen.length);
  }
  await m.release();return aus;
}
onmessage=async ev=>{
  const {ortPfad,modelle,links,rechts,nurText,sprache,faeden}=ev.data;MODELLE=modelle||'';DATEIEN=ev.data.dateien||{};
  try{
    const kern=DATEIEN['ort.wasm.min.mjs']||ortPfad+'ort.wasm.min.mjs',mod=await import(kern);ort=mod.InferenceSession?mod:mod.default;ort.env.wasm.wasmPaths=DATEIEN['ort-wasm-simd-threaded.wasm']?{mjs:DATEIEN['ort-wasm-simd-threaded.mjs'],wasm:DATEIEN['ort-wasm-simd-threaded.wasm']}:ortPfad;ort.env.wasm.numThreads=faeden||1;ort.env.logLevel='error';
    if(ev.data.zeilen){postMessage({art:'fertig',abdruecke:await abdruecke(rate(links,ev.data.rate,16000),ev.data.zeilen)});return}
    if(nurText){const x=rate(links,ev.data.rate,16000);const r=await aufschreiben(x,null,ev.data.stuecke||stellen(x,16000),sprache);postMessage({art:'fertig',text:r});return}
    const mS=await auf(await hole('stimme.onnx',0,2)),mR=await auf(await hole('rest.onnx',1,2)),[a,b]=await trenne(links,rechts,mS,mR);await mS.release();await mR.release();
    const n=links.length,rest=new Int16Array(n*2),mono=new Float32Array(n),mix=new Float32Array(n);for(let i=0;i<n;i++){const l=links[i]-a[i],r=rechts[i]-b[i];rest[2*i]=Math.max(-1,Math.min(1,l))*32767;rest[2*i+1]=Math.max(-1,Math.min(1,r))*32767;mono[i]=(a[i]+b[i])/2;mix[i]=(links[i]+rechts[i])/2}
    const m22=new Float32Array(n>>1);for(let i=0;i<m22.length;i++)m22[i]=(mono[2*i]+mono[2*i+1])/2;const s16=rate(mono,44100,16000),x16=rate(mix,44100,16000);postMessage({art:'getrennt',stimme:m22,rest},[rest.buffer]);
    if(ev.data.nurTrennen){postMessage({art:'fertig',text:null});return}
    postMessage({art:'fertig',text:await aufschreiben(x16,s16,stellen(s16,16000),sprache,ev.data.gross)});
  }catch(e){console.error(e);postMessage({art:'fehler',text:/memory|alloc|OOM|Aborted/i.test(e.message)?'Der Arbeitsspeicher reicht nicht. Schließ andere Apps und nimm ein kürzeres Stück.':e.message})}
};
