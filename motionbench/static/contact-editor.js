import {$,api,arr,btn,clamp,elem,message,notify,say} from './ui.js';
import {ANCHORS,LABELS,SIDES,STATES,assessment,comparisonHref,contactSettings,defaultAnchor,fractionText,modeText,orderSpans,reportModeText,reportSpans,rescoreRun,savedId,spanProblem} from './contact-data.js';

const sides=Object.keys(SIDES);
const scoredState = state=>state==='plant'||state==='pivot';
const reportState = (v)=>typeof v==='string' && Object.hasOwn(STATES,v)?v:'na';
const keyFor = (side,anchor)=>side+(anchor==='toe'?'Toe':'Foot');

export function contactEditor({getFrame,seek,pause,acceptRun}) {
  let run=null, spans=[], editing=null, opened=false, draftView=false, busy=false;
  let tracks={}, children=[], lineageError=false;
  const frameCount=()=>run?.sample.positions.length??0;
  const fields=$('contact-fields');
  function error(text='') {const box=$('contact-error');box.textContent=text;box.hidden=!text;}
  function missing(side,anchor){
    const roles=run.report.overlays?.roles??run.sample.roles??{},i=roles[keyFor(side,anchor)];
    return !Number.isInteger(i)||i<0||i>=run.sample.names.length||(anchor==='toe'&&i===roles[keyFor(side,'foot')]);
  }
  function anchorHint(){
    if(!run)return;
    const side=$('contact-side').value,state=$('contact-state').value,anchor=$('contact-anchor').value;
    const n=$('contact-anchor-hint'),absent=missing(side,anchor);
    n.classList.toggle('missing',absent&&scoredState(state));
    n.textContent=!scoredState(state)?`${LABELS[state]}只描述状态，不作为固定支点计滑移分。`:
      absent?`${SIDES[side]}缺少所选 ${anchor}（${ANCHORS[anchor]}）：该区间的锚点滑移为 N/A，不会改用另一关节。`:
      `${SIDES[side]}的评分锚点：${run.sample.names[(run.report.overlays?.roles??run.sample.roles)[keyFor(side,anchor)]]}。转轴默认使用 toe；可按实际支点改正。`;
  }
  function freshFields(resetSide=false){
    editing=null;$('contact-start').value='';$('contact-end').value='';
    if(resetSide){$('contact-side').value='left';$('contact-state').value='plant';$('contact-anchor').value='foot';}
    say('contact-form-title','添加标注区间');say('contact-add','加入区间');anchorHint();
  }
  const hasInput=()=>editing!==null||$('contact-start').value!==''||$('contact-end').value!==''||$('contact-start').validity?.badInput||$('contact-end').validity?.badInput;
  function controls(){
    const pending=!!hasInput(),disabled=!run||busy;
    fields.disabled=disabled;$('contact-open-summary').disabled=$('open-contact').disabled=!run;$('contact-take-start').disabled=$('contact-take-end').disabled=disabled;
    $('contact-cancel').hidden=!pending;$('contact-auto').disabled=disabled;
    $('contact-submit').disabled=disabled||!spans.length||pending;
    $('contact-list').querySelectorAll('button').forEach(b=>b.disabled=disabled);
    const a=$('contact-start').value,b=$('contact-end').value;
    say('contact-range-preview',a||b?`F ${a||'…'} – ${b||'…'}（含）`:'待选起止帧');
    say('contact-submit-hint',busy?'正在用相同采样和参考生成新报告…':pending?'先「加入区间」或保存更改；取消可放弃正在输入的区间。':!spans.length?'人工模式至少需一个已确认区间。不会把自动推断复制成标签。':'生成新报告，保留原报告及人工复核；只有列表中的区间会用于复评。');
  }
  function drawBands(){
    if(!run)return;tracks={};const n=frameCount(),c=assessment(run.report),ov=run.report.overlays||{},draft=opened&&draftView,manual=c?.mode==='annotated';
    say('contact-band-title',run.report.summary?.rigType==='quadruped'?'后爪逐帧状态':'逐帧足地状态');
    say('contact-band-source',draft?'标注草稿':c?reportModeText(run):'旧版 · 无状态序列');
    say('contact-switch-band',draft?'看报告':'看草稿');$('contact-switch-band').setAttribute('aria-pressed',String(draft));
    $('contact-bands').setAttribute('aria-label',`${draft?'标注草稿':'当前报告'}的左右足状态色带，点击定位帧，也可用上方时间轴或逐帧按钮。`);
    for(const side of sides){
      const role=keyFor(side,'foot'),seq=arr(ov.contactStates?.[side]),mask=arr(ov.assessedByLimb?.[role]);
      const labels=Array(n).fill(null);if(draft||manual){for(const s of (draft?spans:reportSpans(run)).filter(s=>s.side===side))labels.fill(s,s.start,s.end+1);}
      const cells=Array.from({length:n},(_,i)=>({state:draft?(labels[i]?.state??'unknown'):(c?reportState(seq[i]):'na'),label:labels[i],scored:draft||!c||typeof mask[i]!=='boolean'?null:mask[i]}));
      tracks[side]=cells;const frag=document.createDocumentFragment();
      for(let i=0;i<n;){const cell=cells[i];let j=i+1;while(j<n&&cells[j].state===cell.state&&cells[j].scored===cell.scored&&cells[j].label===cell.label)j++;
        const seg=elem('i',`contact-swatch state-${cell.state}${cell.scored===true?' assessed':''}`);seg.style.flexGrow=String(j-i);
        seg.title=`${SIDES[side]} F ${i}–${j-1} · ${STATES[cell.state]}${cell.label?' · '+cell.label.anchor:''}${cell.scored===true?' · 已计入滑移评分':cell.scored===false?' · 未计入滑移评分':''}`;
        frag.append(seg);i=j;
      }
      $('contact-band-'+side).querySelector('.contact-segments').replaceChildren(frag);
    }
    update(getFrame());
  }
  function update(frame){
    if(!run)return;const n=frameCount();$('contact-bands').style.setProperty('--contact-cursor',`${(frame+.5)*100/n}%`);say('contact-frame-readout',`F ${frame}`);
    for(const side of sides){const x=tracks[side]?.[frame];if(!x)continue;const out=$('contact-now-'+side),absent=x.label&&scoredState(x.state)&&missing(side,x.label.anchor);
      const state=STATES[x.state],suffix=absent?' · N/A':x.scored===true?' · 已评':'';
      out.textContent=state+suffix;out.title=`第 ${frame} 帧 · ${SIDES[side]} · ${state}${x.label?' · '+x.label.anchor:''}${absent?' · 缺失指定锚点，滑移 N/A':x.scored===true?' · 已计入评分':x.scored===false?' · 不在滑移评分窗':''}`;
    }
  }
  function showEditor(open){
    if(!run)return;opened=open;$('contact-editor').hidden=!open;$('contact-capture').hidden=!open;$('contact-switch-band').hidden=!open;
    $('open-contact').setAttribute('aria-expanded',String(open));if(!open){draftView=false;$('open-contact').focus({preventScroll:true});}
    else if(!busy)pause();drawBands();
  }
  $('open-contact').addEventListener('click',()=>showEditor(!opened));$('contact-collapse').addEventListener('click',()=>{showEditor(false);$('open-contact').scrollIntoView({block:'nearest'});});
  function gotoForm(){showEditor(true);$('contact-editor').scrollIntoView({block:'start'});$('contact-side').focus({preventScroll:true});}
  $('contact-open-summary').addEventListener('click',gotoForm);$('contact-goto-form').addEventListener('click',gotoForm);
  $('contact-switch-band').addEventListener('click',()=>{draftView=!draftView;drawBands();});
  for(const side of sides){$('contact-band-'+side).addEventListener('pointerdown',e=>{if(!run||e.button!==0)return;const rect=e.currentTarget.getBoundingClientRect();if(rect.width)seek(clamp(Math.floor((e.clientX-rect.left)/rect.width*frameCount()),0,frameCount()-1));});}
  function capture(id){if(!run||busy)return;pause();$(id).value=String(getFrame());error();controls();}
  $('contact-take-start').addEventListener('click',()=>capture('contact-start'));$('contact-take-end').addEventListener('click',()=>capture('contact-end'));
  for(const id of ['contact-start','contact-end'])$(id).addEventListener('input',()=>{error();controls();});
  for(const id of ['contact-side','contact-anchor','contact-state'])$(id).addEventListener('change',()=>{if(id==='contact-state')$('contact-anchor').value=defaultAnchor($('contact-state').value);error();anchorHint();controls();});
  function editSpan(s){
    if(busy)return;editing=s;error();$('contact-side').value=s.side;$('contact-state').value=s.state;$('contact-anchor').value=s.anchor;
    $('contact-start').value=s.start;$('contact-end').value=s.end;say('contact-add','保存区间更改');say('contact-form-title',`修改${SIDES[s.side]} F ${s.start}–${s.end}`);
    anchorHint();controls();seek(s.start);$('contact-start').focus({preventScroll:true});
  }
  function removeSpan(s){if(busy)return;spans=spans.filter(item=>item!==s);if(editing===s)freshFields();error();draftView=true;renderList();drawBands();controls();}
  function renderList(){
    const box=$('contact-list'),frag=document.createDocumentFragment();say('contact-draft-coverage',`${spans.length} 段 · 标注覆盖 ${fractionText(spans.reduce((n,s)=>n+s.end-s.start+1,0)/(2*frameCount()))}（双足 × 帧）`);
    if(!spans.length)frag.append(elem('p','contact-empty','尚未添加区间。未标帧保持未知。'));
    for(const s of spans){const row=elem('div','contact-list-row'),dot=elem('i',`contact-key state-${s.state}`),state=elem('strong','contact-list-state');state.append(dot,document.createTextNode(`${SIDES[s.side]} · ${LABELS[s.state]}`));
      const range=btn('text-button contact-range',`F ${s.start}–${s.end}`,()=>seek(s.start));range.title=`定位起帧 ${s.start}`;
      const anchor=elem('span','contact-list-anchor',scoredState(s.state)?`${s.anchor} · ${ANCHORS[s.anchor]}${missing(s.side,s.anchor)?'（缺标记 · N/A）':''}`:'不计固定支点滑移');
      const edit=btn('text-button','修改',()=>editSpan(s)),del=btn('text-button contact-delete','删除',()=>removeSpan(s));
      for(const b of [edit,del])b.setAttribute('aria-label',`${b.textContent}${SIDES[s.side]} F ${s.start}–${s.end}`);
      row.append(state,range,anchor,edit,del);frag.append(row);
    }
    box.replaceChildren(frag);
  }
  $('contact-cancel').addEventListener('click',()=>{freshFields();error();controls();});
  $('contact-form').addEventListener('submit',e=>{
    e.preventDefault();if(!run||busy)return;
    const s={side:$('contact-side').value,state:$('contact-state').value,start:$('contact-start').valueAsNumber,end:$('contact-end').valueAsNumber,anchor:$('contact-anchor').value};
    const proposed=[...spans.filter(item=>item!==editing),s],problem=spanProblem(proposed,frameCount());if(problem){error(problem);return;}
    spans=orderSpans(proposed);error();freshFields();draftView=true;renderList();drawBands();controls();
  });
  async function submit(mode){
    if(!run||busy||(mode==='annotated'&&hasInput()))return;
    const previous=run;
    try{const settings=contactSettings(previous,mode,spans);pause();error();busy=true;controls();const result=await rescoreRun(previous,settings);
      if(run!==previous){notify('复评已保存至历史，当前查看的报告未切换。');return;}
      await acceptRun(result);notify('已生成新报告。原报告、原标注和人工复核均未改动。');
    }catch(err){if(run===previous){error(message(err));$('contact-error').scrollIntoView({block:'nearest'});}}finally{if(run===previous){busy=false;controls();}}
  }
  $('contact-submit').addEventListener('click',()=>submit('annotated'));$('contact-auto').addEventListener('click',()=>submit('auto'));
  function lineage(){
    const host=$('contact-lineage'),frag=document.createDocumentFragment(),base=run.parentId||run.compareBase;
    function link(text,href){const a=elem('a','text-link',text);a.href=href;return a;}
    if(savedId(run.id)&&comparisonHref(run.id,base)){
      frag.append(elem('strong','','复评报告'),link('对照复评前后 →',comparisonHref(run.id,base)));
      if(savedId(base))frag.append(link(`打开原报告 ${base.slice(0,8)}`,`/?run=${base}#workbench`));
    }
    if(children.length){const more=elem('details','contact-children');more.append(elem('summary','',`${children.length} 份派生复评`));
      for(const c of children){const line=elem('div');line.append(link(`${c.id.slice(0,8)} · ${modeText(c.contactMode)}`,`/?run=${c.id}#workbench`),link('与本报告对照 →',comparisonHref(c.id,run.id)));more.append(line);}frag.append(more);
    }
    if(lineageError)frag.append(elem('span','','派生记录读取失败，可到运行历史刷新。'));
    host.replaceChildren(frag);host.hidden=!host.childElementCount;
  }
  function setRun(detail){
    run=detail;spans=orderSpans(reportSpans(detail));busy=false;opened=draftView=false;children=[];lineageError=false;
    $('contact-editor').hidden=$('contact-capture').hidden=$('contact-switch-band').hidden=true;$('open-contact').setAttribute('aria-expanded','false');
    $('contact-start').max=$('contact-end').max=String(frameCount()-1);error();freshFields(true);renderList();drawBands();controls();lineage();
    const c=assessment(detail.report),demo=detail.id==='demo',hint=$('contact-source-hint');
    hint.textContent=demo?(c?.mode==='annotated'?'当前为教学合成样本，已载入样本附带的教学标注，不是用户实片或实测真值。':'当前为教学合成样本。自动报告不会预填教学标签。'):'草稿只属于本次打开的报告。生成标注报告后，可从历史重开并继续修改。';hint.hidden=false;
    if(savedId(run.id))api('/api/reports').then(data=>{if(run!==detail)return;children=arr(data.items).filter(c=>c.parentId===detail.id&&savedId(c.id));lineage();}).catch(()=>{if(run===detail){lineageError=true;lineage();}});
  }
  return {setRun,update};
}
