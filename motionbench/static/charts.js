/* Responsive, dependency-free SVG evidence plots. Missing samples remain gaps. */
import {arr,clamp,elem,finite,fmt,str,svg} from './ui.js';
const names={integrity:'完整性',contact:'足地接触',physics:'动力学',timing:'节奏时序',smoothness:'连续性',pose:'姿态结构',loop:'循环接缝',editability:'可编辑性',fidelity:'参考保真'};
function label(parent,x,y,text,attrs={}){const node=svg('text',{x,y,...attrs});node.textContent=text;parent.append(node);return node;}
function tip(node,text){const t=svg('title');t.textContent=text;node.append(t);}
export function radar(container,dimensions){
  container.replaceChildren();const dims=arr(dimensions),total=dims.length;
  if(total<3){container.append(elem('p','empty-inline','维度不足，无法构成雷达图。'));return;}
  const chart=svg('svg',{viewBox:'0 0 336 203',preserveAspectRatio:'xMidYMid meet','aria-hidden':'true'}),cx=168,cy=101,r=68;
  const point=(i,scale=1)=>{const a=-Math.PI/2+Math.PI*2*i/total;return [cx+Math.cos(a)*r*scale,cy+Math.sin(a)*r*scale];};
  const attrPt=p=>p.map(v=>Number(v.toFixed(2))).join(',');
  const pts=dims.map((d,i)=>({p:point(i,finite(d.score)?clamp(d.score/100,0,1):0),ok:finite(d.score)}));
  for(const frac of [1,.75,.5,.25])chart.append(svg('polygon',{points:dims.map((_,i)=>attrPt(point(i,frac))).join(' '),fill:frac===1?'#fafafd':'none',stroke:'#dfe2ec','stroke-width':.9}));
  dims.forEach((d,i)=>{const [x,y]=point(i);chart.append(svg('line',{x1:cx,y1:cy,x2:x,y2:y,stroke:finite(d.score)?'#e3e5ef':'#b5bac7','stroke-width':.85,'stroke-dasharray':finite(d.score)?'none':'2 3'}));});
  // Adjacent observed axes get a filled wedge, but N/A is not a zero or an interpolated score.
  pts.forEach(({p,ok},i)=>{const next=pts[(i+1)%total];if(ok&&next.ok){chart.append(svg('polygon',{points:`${cx},${cy} ${attrPt(p)} ${attrPt(next.p)}`,fill:'#8e7bdb','fill-opacity':.32,stroke:'none'}));}});
  pts.forEach(({p,ok},i)=>{const next=pts[(i+1)%total];if(ok&&next.ok)chart.append(svg('line',{x1:p[0],y1:p[1],x2:next.p[0],y2:next.p[1],stroke:'#8270ce','stroke-width':1.8}));});
  dims.forEach((d,i)=>{const {p,ok}=pts[i];if(ok){const dot=svg('circle',{cx:p[0],cy:p[1],r:2.6,fill:'#8772d7',stroke:'#fff','stroke-width':.9});tip(dot,`${d.name}：${fmt(d.score)}`);chart.append(dot);}
    const [x,y]=point(i,1.19),dx=x-cx,a=Math.abs(dx)<10?'middle':dx<0?'end':'start';
    const l=label(chart,x,y+3,str(names[d.id]||d.name,d.id),{'text-anchor':a,class:ok?'':'missing'});tip(l,`${d.name}：${fmt(d.score)}${!ok&&d.reason?' · '+d.reason:''}`);
    if(!ok)label(chart,x,y+13,'N/A',{'text-anchor':a,style:'font:8px monospace;fill:#9a99a5'});
  });
  container.setAttribute('aria-label',`维度评分雷达图，满分 100。${dims.map(d=>`${d.name} ${fmt(d.score)}`).join('；')}。缺测轴留空。`);container.append(chart);
}
export function drawCurve(container,curve,frames,fps,onSeek){
  container.replaceChildren();const values=arr(curve?.values).slice(0,frames),valid=values.filter(finite);
  if(!valid.length){container.append(elem('p','empty-inline',curve?'此信号没有有效样本（N/A）。可切换其他曲线，或查看对应维度的证据要求。':'本次报告没有提供运动曲线。'));return null;}
  const W=390,H=151,L=40,R=9,T=12,B=24,dx=W-L-R,dy=H-T-B,n=Math.max(frames-1,1);
  let ymin=Math.min(...valid),ymax=Math.max(...valid);
  if(ymin===ymax){const pad=Math.max(.01,Math.abs(ymin)*.10);ymin-=pad;ymax+=pad;}else{const pad=(ymax-ymin)*.07;ymin-=pad;ymax+=pad;}
  const X=i=>L+clamp(i/n,0,1)*dx,Y=v=>T+dy-(v-ymin)/(ymax-ymin)*dy;
  const c=svg('svg',{viewBox:`0 0 ${W} ${H}`,preserveAspectRatio:'none',role:'slider',tabindex:'0','aria-label':`${str(curve?.name,'运动曲线')}，左右方向键移动一帧`,'aria-valuemin':0,'aria-valuemax':frames-1});
  const gradient=svg('linearGradient',{id:'signal-fill',x1:'0',y1:'0',x2:'0',y2:'1'});gradient.append(svg('stop',{offset:'0%','stop-color':'#57aaa0','stop-opacity':.22}),svg('stop',{offset:'100%','stop-color':'#57aaa0','stop-opacity':.015}));const defs=svg('defs');defs.append(gradient);c.append(defs);
  function tick(v){if(Math.abs(v)>9999 || (v!==0&&Math.abs(v)<.001))return v.toExponential(0);return fmt(v,ymax-ymin<.05?3:ymax-ymin<2?2:1);}
  for(let j=0;j<=3;j++){const y=T+dy*j/3;c.append(svg('line',{x1:L,y1:y,x2:W-R,y2:y,stroke:'#e2e8eb','stroke-width':1,'stroke-dasharray':j===3?'none':'3 3'}));label(c,L-5,y+3,tick(ymax-(ymax-ymin)*j/3),{'text-anchor':'end'});}
  for(let j=0;j<=4;j++){const x=L+dx*j/4;c.append(svg('line',{x1:x,y1:T,x2:x,y2:H-B,stroke:'#eaeef0','stroke-width':.7,'stroke-dasharray':'2 4'}));label(c,x,H-8,`${fmt((frames-1)/fps*j/4,2)}s`,{'text-anchor':j===4?'end':j===0?'start':'middle'});}
  let segment=[];
  function flush(){if(!segment.length)return;const line=segment.map(([i,v],k)=>`${k?'L':'M'}${X(i).toFixed(2)},${Y(v).toFixed(2)}`).join(' ');
    if(segment.length>1){const i=segment[0][0],j=segment.at(-1)[0];c.append(svg('path',{d:`${line} L${X(j)},${H-B} L${X(i)},${H-B} Z`,fill:'url(#signal-fill)'}),svg('path',{d:line,fill:'none',stroke:'#338c83','stroke-width':1.9,'stroke-linejoin':'round','stroke-linecap':'round'}));}
    else c.append(svg('circle',{cx:X(segment[0][0]),cy:Y(segment[0][1]),r:2,fill:'#338c83'}));segment=[];
  }
  values.forEach((v,i)=>{if(finite(v))segment.push([i,v]);else flush();});flush();
  const cursor=svg('line',{y1:T-2,y2:H-B,stroke:'#8373c7','stroke-width':1.3,'stroke-dasharray':'3 2'}),dot=svg('circle',{r:3.3,stroke:'#fff','stroke-width':1.4,fill:'#7160b5'});c.append(cursor,dot);
  function seek(e){const box=c.getBoundingClientRect();if(box.width)onSeek(Math.round(clamp(((e.clientX-box.left)/box.width*W-L)/dx,0,1)*n));}
  c.addEventListener('pointerdown',e=>{if(e.button!==0)return;seek(e);});
  c.addEventListener('keydown',e=>{const i=Number(c.getAttribute('aria-valuenow')||0);if(['ArrowLeft','ArrowRight','Home','End'].includes(e.key)){e.preventDefault();e.stopPropagation();onSeek(e.key==='Home'?0:e.key==='End'?frames-1:i+(e.key==='ArrowRight'?1:-1));}});
  container.append(c);
  return frame=>{const x=X(frame),v=values[frame];cursor.setAttribute('x1',x);cursor.setAttribute('x2',x);dot.setAttribute('visibility',finite(v)?'visible':'hidden');if(finite(v)){dot.setAttribute('cx',x);dot.setAttribute('cy',Y(v));}c.setAttribute('aria-valuenow',frame);c.setAttribute('aria-valuetext',`第 ${frame} 帧，${fmt(v,3)} ${str(curve?.unit)}`);};
}
