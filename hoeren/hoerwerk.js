/* Rechnet im Hintergrund: trennt Gesang und Musik (Spleeter) und schreibt den Text auf (Whisper).
   Läuft als Worker im Browser, damit das Einlesen auch ohne die Box geht. Nichts davon verlässt das Gerät. */
let ALLES=false,ort,MODELLE='',ORTPFAD='',DATEIEN={};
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
    // Reißt das Netz mittendrin ab, darf die halbe Datei nicht im Zwischenspeicher landen. Sonst ginge das Einlesen nie wieder.
    if(g&&da<g&&!a.headers.get('content-encoding'))throw new Error('Das Rechenwerk kam nur halb an. Prüf das Internet und versuch es noch einmal.');
    const b=new Blob(l);if(lager)try{await lager.put(url,new Response(b))}catch(e){console.warn('Kein Platz zum Merken',e)}sag('vorbereiten',(nr+1)/von);return new Uint8Array(await b.arrayBuffer())}
  sag('vorbereiten',(nr+1)/von);return new Uint8Array(await a.arrayBuffer());
}
/** Große Modelle liegen in Teilen da, weil GitHub nur Dateien bis 100 MB nimmt. */
async function holeGanz(n,nr,von){const T=GROSS[n];if(!T)return hole(n+'.onnx',nr,von);let g=null,p=0;for(let i=0;i<T[0];i++){const b=await hole(`${n}.${i}`,nr+i/T[0],von);g=g||new Uint8Array(T[1]);g.set(b,p);p+=b.length}return g}
const GROSS={'small-encoder':[2,112442483],'small-decoder':[3,261936044]};
/** Lässt sich ein gemerktes Modell nicht öffnen, ist es beschädigt: wegwerfen und einmal frisch holen. */
async function werk(name,nr,von,oeffne=auf){
  const laden=()=>GROSS[name]?holeGanz(name,nr,von):hole(name+'.onnx',nr,von);
  try{return await oeffne(await laden())}catch(e){
    if(DATEIEN['hoerwerk.js']||typeof caches==='undefined'||!/protobuf|parsing|invalid (model|protobuf)|ModelProto|deserialize|offset is out of bounds|source array is too long/i.test(e.message))throw e;
    console.warn('Modell beschädigt, ich hole es neu: '+name,e);const c=await caches.open('stimmwerk-hoeren-1');for(const k of await c.keys())if(new URL(k.url).pathname.split('/').pop().startsWith(name+'.'))await c.delete(k);
    return oeffne(await laden());
  }
}
const auf=x=>ort.InferenceSession.create(x,{executionProviders:['wasm'],graphOptimizationLevel:'all',enableCpuMemArena:false,enableMemPattern:false});
/** Das Trennen ist auf der Grafikkarte viel schneller. Kann der Browser das nicht oder kommt Unsinn heraus, rechnet der Prozessor. */
let ortGrafik=null,grafikAus=false;
async function aufGrafik(bytes){
  const cpu=()=>auf(bytes);if(grafikAus||DATEIEN['hoerwerk.js']||typeof navigator==='undefined'||!navigator.gpu)return cpu();
  try{
    const a=await navigator.gpu.requestAdapter({powerPreference:'high-performance'});// Eine nachgebildete Grafikkarte ist viel langsamer als der Prozessor.
    if(!a||a.limits.maxStorageBufferBindingSize<4e8||a.isFallbackAdapter||a.info&&(a.info.isFallbackAdapter||/swiftshader|llvmpipe|basic render/i.test(`${a.info.architecture} ${a.info.device} ${a.info.description}`)))return cpu();
    if(!ortGrafik){const m=await import(ORTPFAD+'ort.webgpu.min.mjs');ortGrafik=m.InferenceSession?m:m.default;ortGrafik.env.wasm.wasmPaths=ORTPFAD;ortGrafik.env.wasm.numThreads=1;ortGrafik.env.webgpu.powerPreference='high-performance'}
    const s=await ortGrafik.InferenceSession.create(bytes,{executionProviders:['webgpu'],graphOptimizationLevel:'all'});let geprueft=false,ersatz=null,pruefer=null,dauerCpu=0;
    return {outputNames:s.outputNames,async run(q){
      if(ersatz)return ersatz.run(q);
      try{const g={};for(const k in q)g[k]=new ortGrafik.Tensor(q[k].type,q[k].data,q[k].dims);const t0=performance.now(),r=await s.run(g);
        // Das zweite Stück zeigt, wer schneller ist. Beim ersten muss sich die Grafikkarte noch einrichten.
        if(pruefer){if(performance.now()-t0>dauerCpu*1.1){grafikAus=true;ersatz=pruefer}else await pruefer.release();pruefer=null}
        if(geprueft)return r;
        // Beim ersten Stück rechnet der Prozessor zur Kontrolle mit.
        const c=await cpu(),t1=performance.now(),e=await c.run(q),x=r[s.outputNames[0]].data,y=e[c.outputNames[0]].data;let d=0,n=1e-9;for(let i=0;i<y.length;i+=5){d+=(x[i]-y[i])**2;n+=y[i]**2}if(!(d/n<.01)){grafikAus=true;ersatz=c;console.warn('Die Grafikkarte rechnet ungenau, der Prozessor übernimmt.');return e}geprueft=true;dauerCpu=performance.now()-t1;pruefer=c;return r;
      }catch(e){grafikAus=true;console.warn('Grafikkarte fällt aus',e);ersatz=await cpu();return ersatz.run(q)}
    },async release(){try{await s.release()}catch(e){console.warn(e)}for(const c of [ersatz,pruefer])if(c)await c.release()}};
  }catch(e){grafikAus=true;console.warn('Ohne Grafikkarte weiter',e);return cpu()}
}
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
/** Fouriertransformation für 3·2^k Punkte: drei kurze, danach zusammengesetzt. */
function fourier3(n){
  const m=n/3,kurz=fourier(m),R=[0,1,2].map(()=>new Float32Array(m)),I=[0,1,2].map(()=>new Float32Array(m)),c=new Float32Array(n),s=new Float32Array(n),W=Math.sqrt(3)/2;for(let i=0;i<n;i++){c[i]=Math.cos(2*Math.PI*i/n);s[i]=Math.sin(2*Math.PI*i/n)}
  return (re,im)=>{
    for(let i=0,p=0;i<m;i++)for(let k=0;k<3;k++,p++){R[k][i]=re[p];I[k][i]=im[p]}for(let k=0;k<3;k++)kurz(R[k],I[k]);
    for(let i=0;i<m;i++){const b=R[1][i]*c[i]+I[1][i]*s[i],bi=I[1][i]*c[i]-R[1][i]*s[i],q=2*i,d=R[2][i]*c[q]+I[2][i]*s[q],di=I[2][i]*c[q]-R[2][i]*s[q],a=R[0][i],ai=I[0][i],u=b+d,ui=bi+di,v=(b-d)*W,vi=(bi-di)*W;
      re[i]=a+u;im[i]=ai+ui;re[i+m]=a-u/2+vi;im[i+m]=ai-ui/2-v;re[i+2*m]=a-u/2-vi;im[i+2*m]=ai-ui/2+v}
  };
}
/** Die Trennwerke aus Ultimate Vocal Remover: n Punkte je Fenster, F Bänder, Ausgleich der Lautstärke. */
const MDX={'mdx-schnell':[4096,2048,1.035],'mdx-gross':[6144,3072,1.021],'mdx-haupt':[4096,2048,1.065]};
/** Nimmt aus einer Stereoaufnahme heraus, was das Trennwerk hört. Rechnet in Stücken von sechs Sekunden, die sich überlappen. */
async function mdx(name,L,R,sitzung,zeig){
  const [n,F,gleich]=MDX[name],T=256,h=n/2,seg=H*(T-1),rand=Math.round(seg*.06),schritt=seg-2*rand,N0=L.length,f=n%3?fourier(n):fourier3(n),fen=Float32Array.from({length:n},(_,i)=>.5-.5*Math.cos(2*Math.PI*i/n)),aus=[new Float32Array(N0),new Float32Array(N0)],re=new Float32Array(n),im=new Float32Array(n),al=new Float32Array(seg+n),ar=new Float32Array(seg+n),ge=new Float32Array(seg+n);
  for(let t=0;t<T;t++)for(let i=0;i<n;i++)ge[t*H+i]+=fen[i]*fen[i];
  const x=new Float32Array(4*F*T),runden=Math.ceil(N0/schritt);let nr=0;
  for(let ab=-rand;ab+rand<N0;ab+=schritt){
    // Wo gar nichts klingt, gibt es nichts zu trennen.
    let laut=false;for(let i=Math.max(0,ab),e=Math.min(N0,ab+seg);i<e;i+=7)if(Math.abs(L[i])>1e-3||Math.abs(R[i])>1e-3){laut=true;break}
    if(laut)for(let t=0;t<T;t++){const a=ab+t*H-h;for(let i=0;i<n;i++){const p=a+i,ok=p>=0&&p<N0;re[i]=ok?L[p]*fen[i]:0;im[i]=ok?R[p]*fen[i]:0}f(re,im);
      for(let k=0;k<F;k++){const q=(n-k)%n,o=k*T+t,g=k<3?0:.5;x[o]=(re[k]+re[q])*g;x[F*T+o]=(im[k]-im[q])*g;x[2*F*T+o]=(im[k]+im[q])*g;x[3*F*T+o]=(re[q]-re[k])*g}}
    if(!laut){zeig(Math.min(1,++nr/runden));continue}
    const y=(await sitzung.run({input:new ort.Tensor('float32',x,[1,4,F,T])}))[sitzung.outputNames[0]].data;al.fill(0);ar.fill(0);
    for(let t=0;t<T;t++){re.fill(0);im.fill(0);for(let k=0;k<F;k++){const o=k*T+t,a=y[o],b=y[F*T+o],c=y[2*F*T+o],d=y[3*F*T+o],q=(n-k)%n;re[k]=a-d;im[k]=b+c;if(q!==k){re[q]=a+d;im[q]=c-b}}
      f(im,re);for(let i=0;i<n;i++){const w=fen[i]/n;al[t*H+i]+=re[i]*w;ar[t*H+i]+=im[i]*w}}
    // Am Übergang wird weich überblendet, sonst knackt es.
    const B1=Math.min(rand,4410);for(let i=rand-B1;i<seg-rand+B1;i++){const p=ab+i;if(p<0||p>=N0)continue;let w=1;if(ab>-rand&&i<rand+B1)w=(i-rand+B1)/(2*B1);if(p<N0&&i>=seg-rand-B1&&ab+schritt+rand<N0)w*=(seg-rand+B1-i)/(2*B1);const g=gleich*w/Math.max(1e-6,ge[h+i]);aus[0][p]+=al[h+i]*g;aus[1][p]+=ar[h+i]*g}
    zeig(Math.min(1,++nr/runden));
  }
  return aus;
}
/* ---- Tonhöhe (SwiftF0): je 16 Millisekunden bis zu vier mögliche Töne mit Wahrscheinlichkeit ---- */
const TON0=12*Math.log2(46.875/440)+69,TONSCHRITT=12*Math.log2(2093.75/46.875)/94;
/** x mit 16000 Hz. Liefert je Rahmen zehn Zahlen: Sicherheit, Pegel, dann viermal Tonhöhe und Anteil. */
async function toene(x,zeig=()=>{}){
  const m=await werk('tonhoehe',0,1),n=Math.floor(x.length/256),aus=new Float32Array(n*10),S1=1875,eins=v=>new ort.Tensor('float32',Float32Array.of(v),[]);
  for(let a=0;a<n;a+=S1){
    const e=Math.min(n,a+S1),l=Math.max(0,a-11),w=x.slice(l*256,e<n?Math.min(x.length,(e+10)*256):x.length),r=await m.run({audio:new ort.Tensor('float32',w,[1,w.length]),fmin:eins(65),fmax:eins(1100)}),k=r.karte.data,c=r.confidence.data,B1=95;
    for(let i=a;i<e;i++){
      const o=(i-l)*B1,q=[];let max=-1e9,laut=0,spitze=0;for(let j=0;j<B1;j++)if(k[o+j]>max)max=k[o+j];let sum=0;for(let j=0;j<B1;j++)sum+=Math.exp(k[o+j]-max);
      for(let j=i*256;j<(i+1)*256;j++){laut+=x[j]*x[j];spitze=Math.max(spitze,Math.abs(x[j]))}
      for(let j=1;j<B1-1;j++){const v=k[o+j];if(v<max-9||v<k[o+j-1]||v<k[o+j+1])continue;const p=[-1,0,1].map(d=>k[o+j+d]<-1e8?0:Math.exp(k[o+j+d]-max)/sum),s=p[0]+p[1]+p[2];q.push([TON0+TONSCHRITT*(j+(p[2]-p[0])/s),s])}
      q.sort((p,q)=>q[1]-p[1]);aus[i*10]=spitze<1e-3?0:c[i-l];aus[i*10+1]=Math.sqrt(laut/256);q.slice(0,4).forEach(([m,s],j)=>{aus[i*10+2+2*j]=m;aus[i*10+3+2*j]=s});
    }
    zeig(e/n);
  }
  await m.release();return aus;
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
const VORHER=50361,SOT=50258,DE=50261,EN=50259,TRANS=50359,EOT=50257,STUMM=50362,OHNEZEIT=50363,ZEIT=50364;
/** Ein Stück von höchstens 29 Sekunden aufschreiben. Liefert Text mit Zeiten. */
async function schreibe(enc,dec,worte,x,sprache,sperr,groesse=[6,512],hinweis=[],nurSprache=false){
  const [S,Z]=groesse;
  const k=await enc.run({mel:melbild(x)}),ck=k.n_layer_cross_k,cv=k.n_layer_cross_v;let sk,sv,pos;const leer=()=>{sk=new ort.Tensor('float32',new Float32Array(S*PLATZ*Z),[S,1,PLATZ,Z]);sv=new ort.Tensor('float32',new Float32Array(S*PLATZ*Z),[S,1,PLATZ,Z]);pos=0};leer();
  const schritt=async t=>{const a=await dec.run({tokens:new ort.Tensor('int64',BigInt64Array.from(t,BigInt),[1,t.length]),in_n_layer_self_k_cache:sk,in_n_layer_self_v_cache:sv,n_layer_cross_k:ck,n_layer_cross_v:cv,offset:new ort.Tensor('int64',BigInt64Array.of(BigInt(pos)),[1])});sk=a.out_n_layer_self_k_cache;sv=a.out_n_layer_self_v_cache;pos+=t.length;const d=a.logits.data;return d.subarray(d.length-51865)};
  let l=await schritt([SOT]),sp=sprache==='de'?DE:sprache==='en'?EN:0;if(!sp){sp=EN;for(let i=50259;i<50358;i++)if(l[i]>l[sp])sp=i}
  let fremd=0;{let s=0;const m=Math.max(...l.subarray(50257));fremd=Math.exp(l[STUMM]-m)}
  if(nurSprache)return {sprache:sp===DE?'de':sp===EN?'en':''};
  // Mehrere Marken auf einmal nimmt das Modell nur ganz am Anfang.
  leer();l=await schritt(hinweis.length?[VORHER,...hinweis,SOT,sp,TRANS]:[SOT,sp,TRANS]);const aus=[],max=Math.min(PLATZ-12-hinweis.length,Math.ceil(x.length/16000*9)+20),ende=x.length/16000;let zeit=0,offen=true,log=0;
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
/** Zerlegt einen kurzen Text in die Marken des Schreibwerks, immer mit dem längsten passenden Stück. Für Titel und Namen genügt das. */
function marken(text,worte){
  const u=new TextEncoder().encode(' '+text.trim()),s=a=>{let r='';for(const b of a)r+=String.fromCharCode(b);return r},karte=marken.karte||(marken.karte=new Map(worte.map((w,i)=>[w&&w.length?s(w):null,i]))),aus=[];
  for(let i=0;i<u.length;){let k=Math.min(u.length,i+24);while(k>i&&!karte.has(s(u.subarray(i,k))))k--;if(k===i)return [];aus.push(karte.get(s(u.subarray(i,k))));i=k}return aus.slice(0,30);
}
/** Dieselbe Wortfolge viermal hintereinander, oder eine lange dreimal: Da hängt das Schreibwerk. */
function haengtSchon(t){const l=t.filter(x=>x<ZEIT);for(let n=1;n<=40;n++){const w=n>12?3:4;if(l.length<n*w||n*w<8)continue;let k=l.length-n*(w-1);while(k<l.length&&l[k]===l[k-n])k++;if(k===l.length)return true}return false}
const kern=w=>w.toLowerCase().replace(/[^\p{L}\p{N}]/gu,'');
function abstand(a,b){if(a===b)return 0;let p=Array.from({length:b.length+1},(_,i)=>i);for(let i=1;i<=a.length;i++){const q=[i];for(let j=1;j<=b.length;j++)q.push(Math.min(p[j]+1,q[j-1]+1,p[j-1]+(a[i-1]!==b[j-1]?1:0)));p=q}return p[b.length]}
/** Mehrere Fassungen derselben Stelle stimmen Wort für Wort ab. Jede hat so viel Gewicht, wie sie sich sicher war, auch die Meinung „hier steht nichts“ zählt.
    fassungen: [{stuecke:[[ab,bis,Text],…],guete}, …], die sicherste zuerst, sie gibt die Zeiten vor. Gemessen an sieben Liedern: 15 statt 16 von 100 Wörtern falsch. */
function stimmeAb(fassungen){
  const LEER=.55,LUECKE=.9,erste=fassungen[0];if(fassungen.length<2)return erste.stuecke;let N=[],summe=0;
  const passt=(s,k)=>{if(s.w.has(k))return 0;let m=1.15;for(const q of s.w.keys())if(q)m=Math.min(m,1.15*Math.min(1,abstand(k,q)/Math.max(k.length,q.length)+.25));return m},weg=s=>s.w.has('')?.25:LUECKE;
  fassungen.forEach((f,nr)=>{
    const g=1.3*Math.exp(Math.max(-1.5,f.guete)),h=f.stuecke.flatMap((s,i)=>s[2].split(/\s+/).filter(Boolean).map(w=>({w,i,k:kern(w)}))).filter(x=>x.k),n=N.length,m=h.length,C=N.map(s=>h.map(x=>passt(s,x.k))),D=Array.from({length:n+1},()=>new Float64Array(m+1));
    for(let j=1;j<=m;j++)D[0][j]=j*LUECKE;for(let i=1;i<=n;i++){const o=weg(N[i-1]);D[i][0]=D[i-1][0]+o;for(let j=1;j<=m;j++)D[i][j]=Math.min(D[i-1][j-1]+C[i-1][j-1],D[i-1][j]+o,D[i][j-1]+LUECKE)}
    let i=n,j=m;const neu=[],dazu=(s,k,p,w)=>{const a=s.w.get(k);s.w.set(k,[(a?a[0]:0)+p,a?a[1]:w])};
    while(i||j){
      if(i&&j&&Math.abs(D[i][j]-D[i-1][j-1]-C[i-1][j-1])<1e-9){const s=N[--i],x=h[--j];dazu(s,x.k,g,x.w);neu.push(s)}
      else if(i&&(!j||Math.abs(D[i][j]-D[i-1][j]-weg(N[i-1]))<1e-9)){const s=N[--i];dazu(s,'',g*LEER,'');neu.push(s)}
      else{const x=h[--j],s={w:new Map([['',[summe*LEER,'']],[x.k,[g,x.w]]]),i:nr?null:x.i};neu.push(s)}
    }
    N=neu.reverse();summe+=g;
  });
  const aus=erste.stuecke.map(s=>[s[0],s[1],[]]);let wo=0;
  for(const s of N){if(s.i!=null)wo=s.i;let b=null;for(const [k,[p,w]] of s.w)if(!b||p>b[0])b=[p,k,w];if(b&&b[1]&&aus[wo])aus[wo][2].push(b[2])}
  return aus.filter(s=>s[2].length).map(s=>[s[0],s[1],s[2].join(' ')]);
}
/** Lautstärke je 20 Millisekunden und die Grenze, ab der gesungen wird. */
function lautstaerke(x,r){const h=Math.round(r/50),e=[];for(let a=0;a+h<=x.length;a+=h){let s=0;for(let i=a;i<a+h;i++)s+=x[i]*x[i];e.push(Math.sqrt(s/h))}return {e,g:Math.max(.002,([...e].sort((a,b)=>a-b)[Math.floor(e.length*.95)]||0)*.08)}}
/** Manchmal hört das Schreibwerk mitten in einer Stelle auf. Liefert die Strecken, in denen gesungen wird, aber kein Text steht. */
function luecken(laut,a,z,texte){
  const zu=i=>texte.some(([p,q])=>i/50>=p-.25&&i/50<=q+.25),aus=[];let v=-1,zahl=0,ende=-1;
  for(let i=Math.floor(a*50);i<=Math.ceil(z*50);i++){const frei=i<z*50&&!zu(i);if(frei){if(v<0){v=i;zahl=0;ende=i}if(laut.e[i]>laut.g){zahl++;ende=i}}else if(v>=0){if(zahl>65&&ende-v>80){while(v<ende&&!(laut.e[v]>laut.g))v++;aus.push([v/50,(ende+1)/50])}v=-1}}
  return aus;
}
/** Zusammenhängende Gesangsstellen, höchstens so lang, wie Whisper auf einmal hört. Geteilt wird an der leisesten Stelle. */
function stellen(x,r){
  const {e,g}=lautstaerke(x,r),roh=[];
  for(let i=0;i<e.length;i++){if(e[i]<=g)continue;let l=i,j=i;for(;j<e.length&&j-l<18;j++)if(e[j]>g)l=j;if(l-i>12)roh.push([i,l+1]);i=j-1}
  const teile=[];for(let [a,z] of roh){while(z-a>1300){let k=a+800;for(let i=a+700;i<a+1300;i++)if(e[i]<e[k])k=i;teile.push([a,k]);a=k}teile.push([a,z])}
  const aus=[];for(const [a,z] of teile){const v=aus[aus.length-1];if(v&&z-v[0]<=1300&&a-v[1]<125)v[1]=z;else aus.push([a,z])}return aus.map(([a,z])=>[a/50,z/50]);
}
/** mal: wie oft jede Stelle gehört wird. 1 nimmt die Mischung aus Stimme und Musik, die versteht das große Schreibwerk allein am besten. */
async function aufschreiben(ton16,stimme16,bereiche,sprache,gross,hinweis='',mal=gross?3:2){
  const N1=gross?'small-':'',G1=gross?[12,768]:[6,512];
  const enc=await werk(N1+'encoder',0,3),dec=await werk(N1+'decoder',1,3),t=await hole('tokens.txt',2,3),worte=[];
  for(const z of new TextDecoder().decode(t).split('\n')){const [b,i]=z.split(' ');if(i>=0&&Number(i)<EOT)try{worte[Number(i)]=Uint8Array.from(atob(b),c=>c.charCodeAt(0))}catch(e){worte[Number(i)]=new Uint8Array(0)}}
  const sperr=[...'1,2,7,8,9,10,14,25,26,27,28,29,31,58,59,60,61,62,63,90,91,92,93,359,503,522,542,873,893,902,918,922,931,1350,1853,1982,2460,2627,3246,3253,3268,3536,3846,3961,4183,4667,6585,6647,7273,9061,9383,10428,10929,11938,12033,12331,12562,13793,14157,14635,15265,15618,16553,16604,18362,18956,20075,21675,22520,26130,26161,26435,28279,29464,31650,32302,32470,36865,42863,47425,49870,50254'.split(',').map(Number)],abschnitte=[],st={};
  sag('schreiben',0);
  // Titel und Sänger helfen beim Verstehen, sie kommen im Text oft vor.
  const vor=hinweis?marken(hinweis,worte):[];
  // Die Sprache wird am ganzen Lied bestimmt, nicht an jeder Stelle neu.
  const nimm=(x,a,z)=>x.subarray(Math.max(0,Math.floor((a-.25)*16000)),Math.min(x.length,Math.ceil((z+.3)*16000)));
  if(!sprache&&bereiche.length>1){const l=[...bereiche].sort((p,q)=>q[1]-q[0]-p[1]+p[0]).slice(0,2);for(const [a,z] of l){const r=await schreibe(enc,dec,worte,nimm(stimme16||ton16,a,Math.min(z,a+20)),'',sperr,G1,[],true);if(r.sprache)st[r.sprache]=(st[r.sprache]||0)+z-a}sprache=Object.keys(st).sort((a,b)=>st[b]-st[a])[0]||''}
  const laut=lautstaerke(stimme16||ton16,16000),halb=stimme16?ton16.map((v,i)=>(v+stimme16[i])/2):null;
  // Manchmal schreibt es den Hinweis selbst ab, statt zuzuhören. Dann noch einmal ohne.
  const echo=hinweis.split(/[,.]/).map(kern).filter(x=>x.length>7),ganz=kern(hinweis),abgeschrieben=r=>r.stuecke.some(s=>{const k=kern(s[2]);return k&&(k===ganz||echo.length>1&&k.includes(echo[echo.length-1])&&k.length<ganz.length*1.6)});
  const lies=async(x,a,z)=>{let r=await schreibe(enc,dec,worte,nimm(x,a,z),sprache,sperr,G1,vor);if(vor.length&&abgeschrieben(r))r=await schreibe(enc,dec,worte,nimm(x,a,z),sprache,sperr,G1);return {...r,ab:Math.max(0,a-.25),bis:z+.3}};
  const wert=(r,a,z)=>(r.haengt?-9:0)+r.guete+Math.min(0,(r.stuecke.map(s=>s[2]).join(' ').length/(z-a)-2)*.4);
  const hoere=async(a,z)=>{
    // Dreimal hören: mit Musik, nur die Stimme und halb und halb. Jede Fassung verhört sich woanders, darum stimmen sie ab.
    if(mal===1&&stimme16){const r=await lies(halb,a,z);if(wert(r,a,z)>-.6)return r;const q=await lies(stimme16,a,z);return wert(q,a,z)>wert(r,a,z)?q:r}
    if(mal>2&&stimme16){const l=[await lies(ton16,a,z),await lies(stimme16,a,z)],worte1=l.map(q=>q.stuecke.map(s=>s[2]).join(' ').split(' ').map(kern).join(' '));
      // Sind sich die ersten beiden einig, braucht es keine dritte.
      if(worte1[0]!==worte1[1]||l[0].haengt)l.push(await lies(halb,a,z));const gut=l.filter(q=>!q.haengt).sort((p,q)=>wert(q,a,z)-wert(p,a,z));if(gut.length)return {...(ALLES?{alle:l}:{}),...gut[0],stuecke:gut.length>1?stimmeAb(gut):gut[0].stuecke};return l[0]}
    // Sonst zweimal, und das sicherere Ergebnis gilt.
    const r=await lies(ton16,a,z);if(stimme16&&!(wert(r,a,z)>-.25)){const q=await lies(stimme16,a,z);if(wert(q,a,z)>wert(r,a,z))return q}return r;
  };
  for(let i=0;i<bereiche.length;i++){
    const offen=[[...bereiche[i],0]];
    while(offen.length){
      const [a,z,tief]=offen.shift();let r=await hoere(a,z);
      const zeichen=r.stuecke.map(s=>s[2]).join(' ').length/(z-a);
      // Hängt es, sprudelt es oder kommt fast nichts, hilft Teilen an der leisesten Stelle.
      if(r.haengt||zeichen>30||r.guete<-.9&&zeichen<1.5){if(tief<2&&z-a>4){let m=Math.floor((a*2+z)/3*50);for(let k=m,e=(a+z*2)/3*50;k<e;k++)if(laut.e[k]<laut.e[m])m=k;offen.unshift([a,m/50,tief+1],[m/50,z,tief+1])}continue}
      // Beim zweiten Hinhören zählt nur, was einigermaßen sicher ist. Sonst käme aus Gejohle erfundener Text.
      // „fremd“ allein genügt nicht: Bei Musik hält das Schreibwerk oft klaren Gesang für keine Sprache.
      if(tief&&(r.guete<-1||r.fremd>.6&&r.guete<-.8))continue;
      abschnitte.push(r);if(tief<4)offen.push(...luecken(laut,a,z,r.stuecke.map(s=>[r.ab+s[0],r.ab+s[1]])).map(([p,q])=>[p,q,tief+1]));
    }
    sag('schreiben',(i+1)/bereiche.length);
  }
  abschnitte.sort((p,q)=>p.ab-q.ab);
  await enc.release();await dec.release();return {abschnitte,sprache};
}
/* ---- Stimmabdruck (WeSpeaker): 512 Zahlen, die einen Menschen von einem anderen unterscheiden ---- */
const fft512=fourier(512),BANK=(()=>{const mel=f=>1127*Math.log(1+f/700),a=mel(20),d=(mel(8000)-a)/81;return Array.from({length:80},(_,i)=>{const l=a+i*d,c=l+d,r=c+d,w=[];for(let k=0;k<256;k++){const m=mel(k*31.25),v=m>l&&m<r?(m<=c?(m-l)/d:(r-m)/d):0;if(v>0)w.push([k,v])}return w})})(),HAM=Float32Array.from({length:400},(_,i)=>.54-.46*Math.cos(2*Math.PI*i/399));
async function abdruecke(x,zeilen){
  const m=await werk('abdruck',0,1),aus=[];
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
  const {ortPfad,modelle,links,rechts,nurText,sprache,faeden}=ev.data;MODELLE=modelle||'';ORTPFAD=ortPfad||'';DATEIEN=ev.data.dateien||{};ALLES=!!ev.data.alles;
  try{
    const kern=DATEIEN['ort.wasm.min.mjs']||ortPfad+'ort.wasm.min.mjs',mod=await import(kern);ort=mod.InferenceSession?mod:mod.default;ort.env.wasm.wasmPaths=DATEIEN['ort-wasm-simd-threaded.wasm']?{mjs:DATEIEN['ort-wasm-simd-threaded.mjs'],wasm:DATEIEN['ort-wasm-simd-threaded.wasm']}:ortPfad;ort.env.wasm.numThreads=faeden||1;ort.env.logLevel='error';
    if(ev.data.zeilen){postMessage({art:'fertig',abdruecke:await abdruecke(rate(links,ev.data.rate,16000),ev.data.zeilen)});return}
    if(nurText){const x=rate(links,ev.data.rate,16000);// mix: die ganze Aufnahme dazu, wenn die Stimme schon getrennt vorliegt
      const y=ev.data.mix?rate(ev.data.mix,ev.data.rate,16000):null,r=await aufschreiben(y||x,y&&x,ev.data.stuecke||stellen(x,16000),sprache,ev.data.gross,ev.data.hinweis,ev.data.mal);postMessage({art:'fertig',text:r});return}
    if(ev.data.nurToene){postMessage({art:'fertig',toene:await toene(rate(links,ev.data.rate,16000),p=>sag('toene',p))});return}
    // Drei Stufen: Handys nehmen das kleine Trennwerk. Rechner nehmen ein besseres und holen danach die Hauptstimme aus dem Gesang heraus.
    const stufe=ev.data.stufe||'klein',n=links.length,mono16=(a,b)=>{const m=new Float32Array(n);for(let i=0;i<n;i++)m[i]=(a[i]+b[i])/2;return rate(m,44100,16000)};let a,b,h16=null,neben=null;
    if(stufe==='klein'){const mS=await werk('stimme',0,2),mR=await werk('rest',1,2);[a,b]=await trenne(links,rechts,mS,mR);await mS.release();await mR.release()}
    else{
      const name=stufe==='gross'?'mdx-gross':'mdx-schnell',m=await werk(name,0,2,aufGrafik);[a,b]=await mdx(name,links,rechts,m,p=>sag('trennen',p*.5));await m.release();
      const h=await werk('mdx-haupt',1,2,aufGrafik),[c,d]=await mdx('mdx-haupt',a,b,h,p=>sag('trennen',.5+p*.5));await h.release();const l=new Float32Array(n),r=new Float32Array(n);for(let i=0;i<n;i++){l[i]=a[i]-c[i];r[i]=b[i]-d[i]}h16=mono16(l,r);neben=await toene(mono16(c,d));
    }
    const rest=new Int16Array(n*2);for(let i=0;i<n;i++){rest[2*i]=Math.max(-1,Math.min(1,links[i]-a[i]))*32767;rest[2*i+1]=Math.max(-1,Math.min(1,rechts[i]-b[i]))*32767}
    const s16=mono16(a,b),x16=mono16(links,rechts),m22=new Float32Array(n>>1);for(let i=0;i<m22.length;i++)m22[i]=(a[2*i]+b[2*i]+a[2*i+1]+b[2*i+1])/4;
    postMessage({art:'getrennt',stimme:m22,rest,toene:await toene(s16),haupt:h16?await toene(h16):null,neben,...(ev.data.roh?{s16,h16,x16}:{})},[rest.buffer]);
    if(ev.data.nurTrennen){postMessage({art:'fertig',text:null});return}
    postMessage({art:'fertig',text:await aufschreiben(x16,s16,stellen(s16,16000),sprache,ev.data.textgross??stufe!=='klein',ev.data.hinweis,ev.data.mal||(stufe==='gross'?3:stufe==='schnell'?1:ev.data.textgross?1:2))});
  }catch(e){console.error(e);postMessage({art:'fehler',text:/memory|alloc|OOM|Aborted/i.test(e.message)?'Der Arbeitsspeicher reicht nicht. Schließ andere Apps und nimm ein kürzeres Stück.':e.message})}
};
