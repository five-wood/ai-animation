/* Offline UI: a frame is always explicit. No nearest/peak-frame substitution while scrubbing. */
(()=>{'use strict';
const $=id=>document.getElementById(id), root=$('viewer'), canv={whole:$('whole'),detail:$('detailView'),side:$('side')};
const textBox=$('data'); let d; try{d=JSON.parse(textBox.textContent)}catch(e){$('vizStatus').textContent='报告损坏：无法解析可视化数据。';return} textBox.remove();
const s=d.summary, gs=d.groups, n=s.frame_count, fps=s.fps, byId=new Map(), visibleCap=120;
const names={new:'新交叉',changed:'原交叉变化',contained:'严格包含',at_bind:'绑定已有'};
const bm=d.bookmark||null, album=d.plates||null, mediaCache=new Map(); let viz=null,ticket=0,t=0,group=-1,mode='none',evId='',visible=[],rowCap=visibleCap;
for(let g=0;g<gs.length;g++) {gs[g].index=g;for(const row of gs[g].rows)byId.set(row[4],{row,g});}
const record=id=>{const x=byId.get(id);return x?{id,subject:[x.row[7],x.row[8]],target:[x.row[9],x.row[10]],kind:x.row[11]?'contain':'cross'}:null;};
const covers=(r,f)=>r[0]<=f&&f<=r[1];const sec=f=>(f/fps).toFixed(3);
$('frame').max=$('scrub').max=n-1;
$('clip').textContent=`${n} 个源帧 · ${fps} fps · ${s.face_count.toLocaleString()} 三角面 · ${gs.length} 组面区与类别 · 原动画未修改`;
if(bm){$('bookmark').hidden=false;$('bookmark').textContent=`回到案例 · 第 ${bm.frame} 帧`;
 if(bm.referencePng){$('caseReference').hidden=false;$('caseReference').addEventListener('toggle',()=>{if($('caseReference').open&&!$('caseStill').getAttribute('src'))$('caseStill').src='data:image/png;base64,'+bm.referencePng;});}}
function status(msg,error=false){$('vizStatus').textContent=msg;$('vizStatus').classList.toggle('error',error)}
function erase(msg){if(viz){viz.clear(msg)}else{for(const c of Object.values(canv)){const ctx=c.getContext('2d');if(ctx)ctx.clearRect(0,0,c.width,c.height)}}}
function buttons(){ $('frame').value=String(t);$('scrub').value=String(t);$('prev').disabled=t===0;$('next').disabled=t===n-1;
 $('frameBadge').textContent=`源帧 ${t} / ${n-1}　·　${sec(t)} s　·　原生帧 ${s.native_start+t}`;}
function computeList(){const cat=$('cat').value,str=$('search').value.trim().toLowerCase(),restrict=$('onlyFrame').checked;const res=[];
 for(const g of gs){if(cat==='changes'?g.kind==='at_bind':cat!=='all'&&g.kind!==cat)continue;
 const named=g.labels.join(' ').toLowerCase().includes(str);const rows=g.rows.filter(r=>(named||r[4].toLowerCase().includes(str))&&(!restrict||covers(r,t)));
 if(rows.length)res.push({g,rows});}return res;}
function chooseGroup(entry){group=entry.g.index;mode='group';evId='';rowCap=visibleCap;
 // An explicit selection can open a representative if no event in this group covers the present frame.
 if(!entry.rows.some(r=>covers(r,t))){t=entry.rows[0][2]}sync(false);}
function chooseEvent(row,peak=false){evId=row[4];group=byId.get(evId).g;mode='event';if(peak||!covers(row,t))t=row[2];sync(false);}
function element(tag,cls,text){const e=document.createElement(tag);if(cls)e.className=cls;if(text!=null)e.textContent=text;return e;}
function renderLists(){let fragment=document.createDocumentFragment(),rc=0;
 for(const {g,rows} of visible){rc+=rows.length;const btn=element('button','group');btn.type='button';btn.dataset.group=g.index;btn.setAttribute('aria-pressed',String(g.index===group));btn.append(element('b','',names[g.kind]+'　'),element('span','',g.labels.join(' ↔ ')+'　·　'+rows.length+' 项'));btn.onclick=()=>chooseGroup({g,rows});fragment.append(btn);}
 $('list').replaceChildren(fragment);$('count').textContent=`筛选：${visible.length} 组 / ${rc} 个事件`;
 let entry=visible.find(x=>x.g.index===group);const showRows=entry?entry.rows:[];const wrap=document.createDocumentFragment();
 if(!visible.length){$('list').append(element('div','small','没有符合条件的面区或事件。'));}
 $('chosen').textContent=entry?entry.g.labels.join(' ↔ '):'事件列表';$('info').textContent=entry?`共 ${showRows.length} 项 · 点行看该事件；右侧按钮跳到代表帧。`:'选左侧面区组，可展开事件。';
 for(const r of showRows.slice(0,rowCap)){const line=element('div','eventrow'+(mode==='event'&&r[4]===evId?' selected':''));const btn=element('button','focus');btn.type='button';btn.dataset.event=r[4];btn.setAttribute('aria-pressed',String(mode==='event'&&r[4]===evId));btn.append(element('b','',r[4]+'　·　源帧 '+r[0]+'–'+r[1]),element('small','',`代表三角面 ${r[5]} ↔ ${r[6]}　|　绑定距离 / 尺寸：${r[3]==null?'—':r[3].toFixed(2)+'%'}`));btn.onclick=()=>chooseEvent(r);
 const peak=element('button','peak','看代表帧 '+r[2]);peak.type='button';peak.dataset.peak=r[4];peak.onclick=()=>chooseEvent(r,true);line.append(btn,peak);wrap.append(line);}
 if(showRows.length>rowCap){const more=element('button','','再显示 '+Math.min(visibleCap,showRows.length-rowCap)+' 项');more.type='button';more.onclick=()=>{rowCap+=visibleCap;renderLists()};wrap.append(more);}
 $('rows').replaceChildren(wrap);
}
async function photo(f){if(!album)return null;if(mediaCache.has(f))return mediaCache.get(f);
 const im=new Image();const promise=new Promise((ok,fail)=>{im.onload=()=>ok(im);im.onerror=()=>fail(new Error('底片读取失败'))});im.src='data:image/webp;base64,'+album.images[f];mediaCache.set(f,promise);if(mediaCache.size>4)mediaCache.delete(mediaCache.keys().next().value);return promise;}
function assemble(){let rs=[],title='未选中相交区域',hint='选择面区组或事件查看；源帧编号从 0 开始。',exact=null;
 if(mode==='bookmark'&&bm){rs=bm.events.map(id=>byId.get(id).row).filter(r=>covers(r,t));title=bm.label;hint=`关联 ${rs.length} 个当帧事件。`;
   if(t===bm.frame&&bm.segments){exact=bm.segments;hint=`原案例独立复核子集（${exact.length} 对）。在其他帧只显示关联事件的实际记录。`;}else{hint+=' 当前为关联面区的扫描结果，不沿用案例帧的复核子集。';}}
 else if(mode==='event'&&evId){const x=byId.get(evId);rs=covers(x.row,t)?[x.row]:[];title=`${evId}　${gs[x.g].labels.join(' ↔ ')}`;hint=`源帧区间 ${x.row[0]}–${x.row[1]}，代表帧 ${x.row[2]}。${rs.length?' 显示当帧的实际见证。':' 当前帧不在该事件区间内。'}`;}
 else if(mode==='group'){const v=visible.find(x=>x.g.index===group);if(v){rs=v.rows.filter(r=>covers(r,t));title=v.g.labels.join(' ↔ ');hint=`${names[v.g.kind]}，当前组在源帧 ${t} 有 ${rs.length} 个匹配事件。`;}}
 else if(mode==='frame'){rs=visible.flatMap(x=>x.rows.filter(r=>covers(r,t)));title='本帧所有匹配区域';hint=`按当前类别和搜索条件汇总，不等于全部都是应修的问题。`}
 let sel=null;if(rs.length){const items=rs.map(r=>record(r[4]));sel=mode==='event'?items[0]:{id:mode,kind:items.every(x=>x.kind===items[0].kind)?items[0].kind:'mixed',items,...(exact?{exactSegments:exact}:{})};}
 return {rs,title,hint,sel,exact};}
async function repaint(){const id=++ticket,which=t;const choice=assemble();$('selectionTitle').textContent=choice.title;$('selectionHint').textContent=choice.hint;
 Object.assign(root.dataset,{state:'loading',frame:String(which),event:choice.sel?.id||'',count:'',lineCount:'',pointCount:''});erase('读取当帧…');status(`正在读取源帧 ${which} 的真实姿态…`);
 if(!viz){root.dataset.state='error';status('没有可用的逐帧显示包，请使用带完整图像数据的审阅页。',true);return;}
 try{let img=null;let degraded=false;try{img=await photo(which)}catch(_){degraded=true;}if(id!==ticket)return;
 const result=await viz.draw(which,choice.sel,{showPatches:$('showPatches').checked,showLines:$('showLines').checked,plate:img,camera:img&&album?album.camera:null});if(id!==ticket||result.stale)return;
 const active=!!choice.sel&&result.active!==false&&result.count>0, pc=result.pointCount??(result.kind==='contain'?result.count:0),lc=result.lineCount??(result.kind==='contain'?0:result.count);
 Object.assign(root.dataset,{state:active?'ready':'empty',count:String(result.count||0),lineCount:String(lc||0),pointCount:String(pc||0),mode:result.mode||'geometry'});
 let report=active?`${lc||0} 条相交线段${pc?'，'+pc+' 个严格包含见证点':''}`:'没有该筛选／选择的当帧记录；只显示当帧姿态。';
 status(`源帧 ${which} · ${sec(which)} 秒　|　${report}　|　${img?'带皮底片 + 同机位投影':'原生逐帧几何投影'}${degraded?'（贴图未载入）':''}${!$('showLines').checked?'　·　见证已隐藏':''}`);
 }catch(e){if(id!==ticket)return;erase('无法绘制');root.dataset.state='error';status(`源帧 ${which}：不能显示相交示图。${e.message||e}`,true);}}
function sync(resetSelection){buttons();visible=computeList();if(resetSelection){group=visible.length?visible[0].g.index:-1;evId='';mode=visible.length?'group':'none';rowCap=visibleCap;}
 renderLists();repaint();}
function setFrame(raw){if(raw===''||!Number.isInteger(Number(raw)))return;const k=Math.max(0,Math.min(n-1,Number(raw)));if(t===k){buttons();return;}t=k;buttons();if($('onlyFrame').checked){visible=computeList();renderLists();}repaint();}
function goBookmark(){if(!bm)return;$('cat').value='changes';$('search').value='';$('onlyFrame').checked=false;t=bm.frame;group=byId.get(bm.events[0]).g;mode='bookmark';evId='';rowCap=visibleCap;sync(false);}
for(const id of ['cat','search','onlyFrame'])$(id).addEventListener('input',()=>sync(true));$('frame').addEventListener('input',()=>setFrame($('frame').value));$('frame').addEventListener('change',()=>{setFrame($('frame').value);buttons()});$('scrub').addEventListener('input',()=>setFrame($('scrub').value));
$('prev').onclick=()=>setFrame(t-1);$('next').onclick=()=>setFrame(t+1);$('allFrame').onclick=()=>{mode='frame';evId='';sync(false)};for(const id of ['showPatches','showLines'])$(id).onchange=repaint;
$('bookmark').onclick=goBookmark;$('reset').onclick=()=>{$('cat').value='changes';$('search').value='';$('onlyFrame').checked=false;sync(true)};
try{if(!window.ScanViz)throw Error('缺少绘图组件');viz=window.ScanViz.create(d.visual,canv);}catch(e){erase('无法绘制');status(String(e.message||e),true);root.dataset.state='error';return;}
const params=new URLSearchParams(location.hash.slice(1)),openId=params.get('event'),fRaw=params.get('frame'),given=fRaw!==null&&fRaw!==''&&Number.isInteger(Number(fRaw))&&Number(fRaw)>=0&&Number(fRaw)<n;
if(byId.has(openId)){const x=byId.get(openId);$('cat').value=gs[x.g].kind;group=x.g;mode='event';evId=openId;t=given?Number(fRaw):x.row[2];sync(false);}
else if(bm&&!given){goBookmark();}else{t=given?Number(fRaw):0;visible=computeList();let first=visible.find(x=>x.rows.some(r=>covers(r,t)));if(!first&&visible.length&&!given){first=visible[0];t=first.rows[0][2]}
 group=first?first.g.index:visible.length?visible[0].g.index:-1;mode='frame';sync(false);}
})();
