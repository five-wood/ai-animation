/* Local frame renderer v1. Little-endian archive, gzip via the browser; no fetch, GPU, or CDN.
   All pose data and displayed chords are from the requested sample, never from a peak frame. */
(function(global){'use strict';
const fail=msg=>{throw Error(msg)}, check=(cond,msg)=>{if(!cond)fail(msg)}, color={bg:'#e5edef',ink:'#264655',one:'#ed883c',two:'#1598ab',line:'#ff3f91',outline:'#66143f'};
const finite=(a,n)=>Array.isArray(a)&&a.length===n&&a.every(Number.isFinite);
async function inflate(text){
 check(typeof DecompressionStream==='function','浏览器不支持离线 gzip 解压，请用新版 Chrome、Edge 或 Firefox 打开。');
 const bin=atob(text),u=new Uint8Array(bin.length);for(let i=0;i<bin.length;i++)u[i]=bin.charCodeAt(i);
 return new Response(new Blob([u]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
}
function readTopology(buf,p){
 const f=p.faceCount,v=p.vertexCount;check(buf.byteLength===20*f,'拓扑块长度不符');const d=new DataView(buf),fs=new Uint32Array(3*f),map=new Map(),mi=new Uint32Array(f);
 for(let i=0;i<3*f;i++){let j=d.getUint32(4*i,true);check(j<v,'三角面顶点越界');fs[i]=j;}
 for(let i=0;i<f;i++){let m=d.getUint32(12*f+4*i,true),q=d.getUint32(16*f+4*i,true);mi[i]=m;const k=m+':'+q;if(!map.has(k))map.set(k,[]);map.get(k).push(i);}
 return {fs,mi,map};
}
function readFrame(buf,p){
 check(buf.byteLength>=64,'帧数据截断');const d=new DataView(buf),v=d.getUint32(4,true),nr=d.getUint32(8,true),ns=d.getUint32(12,true);
 check(d.getUint32(0,true)===1&&v===p.vertexCount&&buf.byteLength===64+6*v+16*nr+12*ns,'帧结构或数据长度不符');
 const lo=[],hi=[],step=[];for(let j=0;j<3;j++){lo[j]=d.getFloat64(16+8*j,true);hi[j]=d.getFloat64(40+8*j,true);check(Number.isFinite(lo[j])&&Number.isFinite(hi[j])&&hi[j]>=lo[j],'无效帧范围');step[j]=(hi[j]-lo[j])/65535;}
 let at=64;function vectors(N){const a=new Float64Array(N*3);for(let i=0;i<N*3;i++,at+=2)a[i]=lo[i%3]+d.getUint16(at,true)*step[i%3];return a;}
 const xyz=vectors(v),rec=new Map();let total=0;
 for(let i=0;i<nr;i++,at+=16){const id=d.getUint32(at,true),o=d.getUint32(at+4,true),n=d.getUint32(at+8,true),k=d.getUint32(at+12,true);check(!rec.has(id)&&n>0&&o+n<=ns&&(k===0||(k===1&&n===1)),'无效事件见证记录');rec.set(id,{o,n,k});total+=n;}
 check(total===ns,'本帧记录数与几何不符');return {xyz,rec,segs:vectors(ns*2),projs:new Map()};
}
function newBox(){return [Infinity,Infinity,-Infinity,-Infinity]}
function addBox(b,x,y){if(!Number.isFinite(x)||!Number.isFinite(y))return;b[0]=Math.min(b[0],x);b[1]=Math.min(b[1],y);b[2]=Math.max(b[2],x);b[3]=Math.max(b[3],y)}
function camProject(cam,view,x,y,z){
 if(!cam)return view==='front'?[x,-z,-y]:[y,-z,x];
 const R=cam.R,T=cam.t,K=cam.K,c0=R[0][0]*x+R[0][1]*y+R[0][2]*z+T[0],c1=R[1][0]*x+R[1][1]*y+R[1][2]*z+T[1],c2=R[2][0]*x+R[2][1]*y+R[2][2]*z+T[2];if(c2<=1e-9)return [NaN,NaN,-Infinity];
 const w=K[2][0]*c0+K[2][1]*c1+K[2][2]*c2;return [(K[0][0]*c0+K[0][1]*c1+K[0][2]*c2)/w,(K[1][0]*c0+K[1][1]*c1+K[1][2]*c2)/w,-c2];
}
function projection(frame,view,cam){let key=cam||view;if(frame.projs.has(key))return frame.projs.get(key);
 const a=frame.xyz,u=new Float64Array(a.length);for(let i=0;i<a.length;i+=3){const v=camProject(cam,view,a[i],a[i+1],a[i+2]);u[i]=v[0];u[i+1]=v[1];u[i+2]=v[2]}
 frame.projs.set(key,u);return u;}
function frameRegion(p,top,item,marks){
 for(const [idx,region] of [item.subject,item.target].entries()){
  check(Array.isArray(region)&&region.length===2&&region.every(Number.isInteger),'事件未绑定原始面片');const [m,id]=region,key=m+':'+id,mask=1<<idx;
  if((marks.seen.get(key)||0)&mask)continue;marks.seen.set(key,(marks.seen.get(key)||0)|mask);
  if(id>=p.singletonBase){const f=id-p.singletonBase;check(f>=0&&f<top.mi.length&&top.mi[f]===m,'单面子片不属于该网格');marks.bits[f]|=mask;}
  else{const fs=top.map.get(key);check(fs,'找不到当帧事件的面区');for(const f of fs)marks.bits[f]|=mask;}
 }
}
function getEvidence(p,top,fr,sel){
 let points=[],lines=[],found=new Set(),marks={seen:new Map(),bits:new Uint8Array(p.faceCount)};const items=sel?(sel.items||[sel]):[];
 for(const it of items){check(/^e\d+$/.test(it.id),'错误的事件编号');const id=Number(it.id.slice(1));if(found.has(id))continue;found.add(id);const r=fr.rec.get(id);if(!r)continue;
  check((it.kind==='contain')===(r.k===1),'事件类型与当帧记录不符');frameRegion(p,top,it,marks);
  for(let j=r.o;j<r.o+r.n;j++){const off=j*6;if(r.k)points.push(fr.segs.subarray(off,off+3));else lines.push(fr.segs.subarray(off,off+6));}
 }
 if(sel&&sel.exactSegments){check(lines.length>=sel.exactSegments.length,'案例子集与本帧记录不符');lines=sel.exactSegments.map(x=>{check(Array.isArray(x)&&x.length===2&&finite(x[0],3)&&finite(x[1],3),'案例交线格式错误');return [...x[0],...x[1]]});}
 return {lines,points,marks:marks.bits};
}
function sizeCanvas(canvas){const rect=canvas.getBoundingClientRect();const w=Math.max(1,Math.round(rect.width||canvas.clientWidth||350)),h=Math.max(1,Math.round(rect.height||canvas.clientHeight||275));const dpr=Math.min(2,Math.max(1,global.devicePixelRatio||1));
 if(canvas.width!==Math.round(w*dpr)||canvas.height!==Math.round(h*dpr)){canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr)}
 const ctx=canvas.getContext('2d');check(ctx,'浏览器无法创建 Canvas 2D');ctx.setTransform(dpr,0,0,dpr,0,0);ctx.fillStyle=color.bg;ctx.fillRect(0,0,w,h);return {ctx,w,h};}
function message(canvas,msg){const {ctx,w,h}=sizeCanvas(canvas);if(!msg)return;ctx.fillStyle='#506978';ctx.font='14px system-ui,sans-serif';ctx.textAlign='center';ctx.textBaseline='middle';ctx.fillText(msg,w/2,h/2,Math.max(10,w-20));}
function orthoWorld(p,view){let a=view==='front'?0:1;return [p.worldMin[a],-p.worldMax[2],p.worldMax[a],-p.worldMin[2]]}
function fit(b,w,h,pad){let bw=Math.max(1e-12,b[2]-b[0]),bh=Math.max(1e-12,b[3]-b[1]),s=Math.min((w-pad*2)/bw,(h-pad*2)/bh);s=Math.max(1e-8,s);return {s,x:w/2-s*(b[0]+b[2])/2,y:h/2-s*(b[1]+b[3])/2};}
function focusBox(box,globalBox){const x=(box[0]+box[2])/2,y=(box[1]+box[3])/2;const ux=Math.max(1e-8,globalBox[2]-globalBox[0]),uy=Math.max(1e-8,globalBox[3]-globalBox[1]);const min=Math.max(ux,uy)*.115;
 const rx=Math.max(box[2]-box[0],min)*.93,ry=Math.max(box[3]-box[1],min)*.93;return [x-rx,y-ry,x+rx,y+ry];}
function addTri(path,ax,ay,bx,by,cx,cy,cross){path.moveTo(ax,ay);if(cross>0){path.lineTo(bx,by);path.lineTo(cx,cy)}else{path.lineTo(cx,cy);path.lineTo(bx,by)}path.closePath();}
function baseMesh(ctx,pt,top,marks,showPatches,hasPlate,w,h){
 const n=top.fs.length/3,fs=top.fs;const paths=[new Path2D(),new Path2D()];const layers=hasPlate?null:Array.from({length:10},()=>Array.from({length:5},()=>new Path2D()));
 let dmin=Infinity,dmax=-Infinity;if(!hasPlate){for(let i=2;i<pt.length;i+=3){dmin=Math.min(dmin,pt[i]);dmax=Math.max(dmax,pt[i]);}}
 for(let i=0;i<n;i++){
  const flag=marks[i];if(hasPlate&&(!flag||!showPatches))continue;
  const a=3*fs[3*i],b=3*fs[3*i+1],c=3*fs[3*i+2],ax=pt[a],ay=pt[a+1],bx=pt[b],by=pt[b+1],cx=pt[c],cy=pt[c+1];
  if(!Number.isFinite(ax+bx+cx)||Math.max(ax,bx,cx)<0||Math.min(ax,bx,cx)>w||Math.max(ay,by,cy)<0||Math.min(ay,by,cy)>h)continue;
  const cross=(bx-ax)*(cy-ay)-(cx-ax)*(by-ay);if(Math.abs(cross)<.014)continue;
  if(!hasPlate){const depth=((pt[a+2]+pt[b+2]+pt[c+2])/3-dmin)/Math.max(1e-12,dmax-dmin);const layer=Math.max(0,Math.min(9,Math.floor(depth*9.98)));
   // Display-only shading from view-space face slope: no influence on recorded collisions.
   const denom=Math.hypot(bx-ax,by-ay)*Math.hypot(cx-ax,cy-ay)||1;const shade=Math.max(0,Math.min(4,Math.floor(1.1+2.4*Math.abs(cross)/denom+(ax+bx+cx)/(6*w))));addTri(layers[layer][shade],ax,ay,bx,by,cx,cy,cross);}
  if(showPatches){if(flag&1)addTri(paths[0],ax,ay,bx,by,cx,cy,cross);if(flag&2)addTri(paths[1],ax,ay,bx,by,cx,cy,cross);}
 }
 if(!hasPlate){const paints=['#8199a2','#94aab1','#a6b8bd','#b4c3c6','#c7d3d3'];for(const layer of layers){for(let i=0;i<5;i++){ctx.fillStyle=paints[i];ctx.fill(layer[i]);}}}
 if(showPatches){ctx.save();ctx.globalAlpha=hasPlate ? 0.24 : 0.64;for(const i of [1,0]){ctx.fillStyle=i?color.two:color.one;ctx.fill(paths[i])}ctx.restore();}
}
function paint(canvas,view,zoom,p,top,f,ev,opts){
 if(zoom&&!ev.lines.length&&!ev.points.length){message(canvas,'本帧没有所选区域的相交证据');return;}
 const {ctx,w,h}=sizeCanvas(canvas),img=view==='front'?opts.plate:null,cam=img?opts.camera:null;
 if(img)check(cam&&cam.width>0&&cam.height>0,'底片缺少相机标定');const globalBox=cam?[0,0,cam.width,cam.height]:orthoWorld(p,view);const pose=projection(f,view,cam);const proj=(x,y,z)=>camProject(cam,view,x,y,z);
 const b=newBox(),lines=[],points=[];
 for(const ln of ev.lines){const a=proj(ln[0],ln[1],ln[2]),z=proj(ln[3],ln[4],ln[5]);if(!Number.isFinite(a[0]+z[0]))continue;lines.push([a[0],a[1],z[0],z[1]]);addBox(b,a[0],a[1]);addBox(b,z[0],z[1]);}
 for(const pt of ev.points){const a=proj(...pt);if(!Number.isFinite(a[0]))continue;points.push(a);addBox(b,a[0],a[1])}
 if(zoom&&b[0]===Infinity){message(canvas,'本视角的见证位于镜头之外');return;}
 const focus=b[0]===Infinity?null:focusBox(b,globalBox);const tr=fit(zoom?focus:globalBox,w,h,zoom?8:(cam?4:10));
 if(img){ctx.drawImage(img,tr.x,tr.y,cam.width*tr.s,cam.height*tr.s)}
 const pt=new Float64Array(pose.length);for(let i=0;i<pose.length;i+=3){pt[i]=pose[i]*tr.s+tr.x;pt[i+1]=pose[i+1]*tr.s+tr.y;pt[i+2]=pose[i+2]}
 baseMesh(ctx,pt,top,ev.marks,opts.showPatches!==false,!!img,w,h);
 if(opts.showLines!==false){const path=new Path2D();for(const l of lines){const x=l[0]*tr.s+tr.x,y=l[1]*tr.s+tr.y,u=l[2]*tr.s+tr.x,v=l[3]*tr.s+tr.y;path.moveTo(x,y);path.lineTo(u,v);if(Math.abs(x-u)+Math.abs(y-v)<.4)path.lineTo(x+.45,y)}
   ctx.lineCap='round';ctx.lineJoin='round';ctx.strokeStyle=color.outline;ctx.lineWidth=zoom?3.5:2.9;ctx.stroke(path);ctx.strokeStyle=color.line;ctx.lineWidth=zoom?1.8:1.5;ctx.stroke(path);
   for(const v of points){let x=v[0]*tr.s+tr.x,y=v[1]*tr.s+tr.y;ctx.beginPath();ctx.arc(x,y,zoom?5:4,0,2*Math.PI);ctx.fillStyle=color.line;ctx.fill();ctx.lineWidth=1.5;ctx.strokeStyle=color.outline;ctx.stroke()}}
 if(!zoom&&focus){let x=focus[0]*tr.s+tr.x,y=focus[1]*tr.s+tr.y,u=focus[2]*tr.s+tr.x,v=focus[3]*tr.s+tr.y;ctx.save();ctx.setLineDash([5,4]);ctx.lineWidth=1.5;ctx.strokeStyle=img?'#ffea99':'#345e68';ctx.strokeRect(x,y,u-x,v-y);ctx.restore();}
}
function create(pack,canv){
 check(pack&&pack.v===1&&Number.isInteger(pack.vertexCount)&&Number.isInteger(pack.faceCount)&&pack.frames?.length===pack.frameCount&&finite(pack.worldMin,3)&&finite(pack.worldMax,3),'不支持或不完整的逐帧显示包');
 const cs=[canv.whole,canv.detail,canv.side];check(cs.every(x=>x&&typeof x.getContext==='function'),'页面缺少画布');
 let gen=0,topology=null,cache=new Map(),last=null,scheduled=false;
 const getTop=()=>topology||(topology=inflate(pack.topology).then(x=>readTopology(x,pack)).catch(e=>{topology=null;throw e}));
 const getFrame=t=>{if(cache.has(t)){const a=cache.get(t);cache.delete(t);cache.set(t,a);return a}const a=inflate(pack.frames[t]).then(b=>readFrame(b,pack));cache.set(t,a);a.catch(()=>{if(cache.get(t)===a)cache.delete(t)});if(cache.size>3)cache.delete(cache.keys().next().value);return a;};
 function clear(msg=''){gen++;last=null;for(const c of cs)message(c,msg);}
 async function draw(frame,selection,options={}){const tick=++gen;last=null;
  try{check(Number.isInteger(frame)&&frame>=0&&frame<pack.frameCount,'源帧超出范围');const [top,fr]=await Promise.all([getTop(),getFrame(frame)]);if(tick!==gen)return {stale:true};
   const ev=getEvidence(pack,top,fr,selection);paint(cs[0],'front',false,pack,top,fr,ev,options);paint(cs[1],'front',true,pack,top,fr,ev,options);paint(cs[2],'side',true,pack,top,fr,ev,options);
   last=[frame,selection,options];const lineCount=ev.lines.length, pointCount=ev.points.length;return{frame,eventId:selection?.id||null,kind:lineCount&&pointCount?'mixed':pointCount?'contain':'cross',count:lineCount+pointCount,lineCount,pointCount,active:lineCount+pointCount>0,mode:options.plate?'plate':'geometry'};
  }catch(e){if(tick!==gen)return {stale:true};clear('无法绘制当帧证据');throw e;}}
 if(typeof ResizeObserver==='function'){const observer=new ResizeObserver(()=>{if(scheduled||!last)return;scheduled=true;requestAnimationFrame(()=>{scheduled=false;if(last)draw(...last).catch(()=>{})})});cs.forEach(c=>observer.observe(c));}
 return {draw,clear};
}
global.ScanViz={create};
})(typeof window==='object'?window:globalThis);
