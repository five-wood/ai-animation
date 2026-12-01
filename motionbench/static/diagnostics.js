import {$,arr,clamp,elem,emptyState,finite,fmt,icon,option,say,str} from './ui.js';
import {drawCurve,radar} from './charts.js';
import {assessment,fractionText,reportModeText} from './contact-data.js';
const ranks={critical:0,warning:1,info:2},severityText={critical:'严重',warning:'警告',info:'提示'};
export function diagnostics(getFrame,seek,highlight=()=>{}){
  let run=null,selectedIssue=null,currentCurve=null,updateCursor=null,issueEntries=[];
  function update(frame){updateCursor?.(frame);const v=currentCurve?.values?.[frame];say('curve-readout',finite(v)?`${fmt(v,3)} ${str(currentCurve?.unit)}`:'N/A');}
  function plot(){const choices=arr(run?.report?.curves);currentCurve=choices[Number($('curve-select').value)]||null;say('curve-name',str(currentCurve?.name,'暂无信号'));updateCursor=drawCurve($('curve-chart'),currentCurve,run.sample.positions.length,run.sample.fps,seek);update(getFrame());}
  function focusEvidence(issue){
    const title=str(issue.title),sideText=title+' '+str(issue.joint);let ids=[];
    if(issue.dimension==='contact'){
      const side=/左前/.test(title)?'leftFront':/右前/.test(title)?'rightFront':/左|left/i.test(sideText)?'left':/右|right/i.test(sideText)?'right':null;
      if(/未判明|原始近地/.test(title))ids=side?[side+'NearFootSpeed',side+'NearToeSpeed','footClearance']:['footClearance'];
      else if(/滑移|滑步/.test(title))ids=side&&!side.endsWith('Front')?[side+'Slip']:[];
      else ids=['footClearance'];
    }else if(issue.dimension==='physics')ids=/离地|无足支撑|飞行|滞空|抛物/.test(title)?['flightResidual','flightAccelG','comHeight']:['supportBW','comHeight'];
    else if(issue.dimension==='smoothness')ids=['reversal','poseStep'];
    else if(issue.dimension==='timing')ids=['motionEnergy','rootSpeed'];
    else if(issue.dimension==='fidelity')ids=['referenceError'];
    const curves=arr(run.report.curves);for(const id of ids){const ix=curves.findIndex(c=>c.id===id&&arr(c.values).slice(issue.start,issue.end+1).some(finite));if(ix>=0){$('curve-select').value=String(ix);plot();break;}}
    highlight(str(issue.joint)||null);
  }
  function filtered(){const severity=$('severity').value;return issueEntries.filter(e=>severity==='all'||e.issue.severity===severity);}
  function markers(){const frag=document.createDocumentFragment(),n=Math.max(run.sample.positions.length-1,1);for(const e of filtered()){const a=clamp(e.issue.start||0,0,n),b=clamp(e.issue.end??a,a,n),m=elem('i',`${e.kind}${e.key===selectedIssue?' active':''}`);m.style.left=`${a/n*100}%`;m.style.width=`${Math.max(0,(b-a)/n*100)}%`;frag.append(m);}$('issue-markers').replaceChildren(frag);}
  function row(e){const {issue,key,kind}=e,item=elem('div','issue-item'),b=elem('button','issue-button'),title=elem('strong','issue-title',str(issue.title,'未命名问题')),a=Number.isInteger(issue.start)?issue.start:0,end=Number.isInteger(issue.end)?issue.end:a;
    b.type='button';b.append(elem('span',`severity ${kind}`,severityText[kind]),title,elem('span','issue-range',a===end?`F ${a}`:`F ${a}–${end}`),icon('chevron'));b.title=`定位到第 ${a} 帧`;const body=elem('div','issue-detail');body.id=`issue-body-${key}`;b.setAttribute('aria-controls',body.id);b.setAttribute('aria-expanded',String(key===selectedIssue));body.hidden=key!==selectedIssue;
    const d=arr(run.report.dimensions).find(x=>x.id===issue.dimension);body.append(elem('p','issue-meta',[str(d?.name,issue.dimension),str(issue.joint),`帧 ${a}–${end}（含）`].filter(Boolean).join(' · ')));
    for(const [k,v] of [['证据',issue.detail],['建议',issue.fix]])if(v){const p=elem('p');p.append(elem('b','',k+'：'),document.createTextNode(str(v)));body.append(p);}
    const jump=elem('button','text-button','在视口查看 ↗');jump.type='button';jump.addEventListener('click',()=>{seek(a);$('viewport-card').scrollIntoView({block:'center'});$('scrubber').focus({preventScroll:true});});body.append(jump);
    if(key===selectedIssue)item.classList.add('selected');b.addEventListener('click',()=>{const was=key===selectedIssue,old=$('issues-list').querySelector('.issue-item.selected');if(old){old.classList.remove('selected');old.querySelector('.issue-detail').hidden=true;old.querySelector('.issue-button').setAttribute('aria-expanded','false');}selectedIssue=was?null:key;if(!was){item.classList.add('selected');body.hidden=false;b.setAttribute('aria-expanded','true');focusEvidence(issue);}else highlight(null);seek(a);markers();});item.append(b,body);return item;
  }
  function issues(){const items=filtered();if(!items.some(e=>e.key===selectedIssue)){selectedIssue=null;highlight(null);}say('issue-count',items.length===issueEntries.length?String(items.length):`${items.length}/${issueEntries.length}`);const list=$('issues-list');list.replaceChildren();if(!items.length){list.append(emptyState(issueEntries.length?'此级别没有问题':'未发现规则触发项',issueEntries.length?'切换其他级别可查看已识别的问题。':'这不等于动作已通过人工验收；请结合覆盖范围与回放判断。',issueEntries.length?'list':'checkcircle'));}else{const f=document.createDocumentFragment();items.forEach(e=>f.append(row(e)));list.append(f);}markers();}
  function dimension(d,index){const outer=elem('details','dimension'),summary=elem('summary'),line=elem('div','dim-row'),bar=elem('span','dim-bar'),fill=elem('i'),scored=finite(d.score);fill.style.width=`${scored?clamp(d.score,0,100):0}%`;bar.append(fill);line.append(elem('span','dim-idx',String(index+1).padStart(2,'0')),elem('strong','dim-name',d.name||d.id),elem('strong',`dim-score${scored?'':' na'}`,fmt(d.score)),icon('down'));summary.append(line,bar);outer.append(summary);const body=elem('div','dim-content');if(d.description)body.append(elem('p','',d.description));if(d.reason)body.append(elem('p',scored?'':'dim-reason',d.reason));if(finite(d.weight))body.append(elem('p','',`本次总分权重：${fmt(d.weight*100,1)}%${!scored?'（不参与汇总）':''}`));
    const c=d.id==='contact'?assessment(run.report):null;
    if(c){
      const scope=c.assessedFraction===0?'无滑移评分窗':c.scope==='partial'||(finite(c.assessedFraction)&&c.assessedFraction<1)?'仅已评窗':'';
      if(scope){const mark=elem('span','contact-scope',scope);mark.title='此分数只描述可测证据，不代表未评分的帧。';line.insertBefore(mark,line.querySelector('.dim-score'));}
      const names={left:'左足',right:'右足',leftFront:'左前爪',rightFront:'右前爪'},quad=run.report.summary?.rigType==='quadruped',n=run.sample.positions.length;
      const perSide=Object.entries(names).filter(([k])=>quad||!k.endsWith('Front')).map(([k,name])=>{const frames=c.perSide?.[k]?.assessedFrames;return `${quad&&!k.endsWith('Front')?name.replace('足','后爪'):name} ${Number.isInteger(frames)?`${frames} / ${n} 帧`:'N/A'}`;});
      body.append(elem('p','contact-side-counts','滑移评分覆盖：'+perSide.join('；')+'。'));
    }
    const dl=elem('dl','metric-list');for(const m of arr(d.metrics)){if(!m)continue;const r=elem('div');const v=finite(m.value)?fmt(m.value,5):str(m.value,'N/A');r.append(elem('dt','',str(m.name,'指标')),elem('dd','',`${v}${m.unit && v!=='N/A'?' '+str(m.unit):''}`));if(m.note)r.append(elem('small','',m.note));dl.append(r);}if(dl.childNodes.length)body.append(dl);outer.append(body);return outer;
  }
  function explanation(report){const data=report.summary||{},box=elem('div','explanation'),body=elem('div','explain-body'),scoreN=report.dimensions.filter(d=>finite(d.score)).length;
    const cover=finite(data.coverage)?`适用权重覆盖 ${fmt(data.coverage*100,1)}%；`:'';
    body.append(elem('p','',`${cover}${scoreN}/${report.dimensions.length} 个维度有分数。未适用或证据不足的维度记为 N/A，不按零分或满分计入。`));
    if(!finite(report.overall)&&data.overallReason)body.append(elem('p','',`无法给出综合分：${data.overallReason}`));
    if(finite(data.cap))body.append(elem('p','',`硬伤上限 ${fmt(data.cap)} 分，未封顶加权分 ${fmt(data.rawOverall)}。${str(data.capReason)}`));
    const detail=elem('details'),warnings=[...new Set([...arr(report.warnings).filter(x=>typeof x==='string'),...[data.aggregation,data.calibration].filter(x=>typeof x==='string'&&x)])];if(warnings.length){detail.append(elem('summary','',`评分依据与注意事项（${warnings.length}）`));const ul=elem('ul');for(const w of warnings)ul.append(elem('li','',w));detail.append(ul);body.append(detail);}
    box.append(icon('info'),body);$('report-explanation').replaceChildren(box);
  }
  function contactSummary(detail){
    const data=assessment(detail.report),box=$('contact-summary'),old=!data;box.classList.toggle('legacy',old);box.querySelector('details').open=old;
    say('contact-mode',old?'旧报告 · 建议按新规复评':reportModeText(detail));
    say('contact-labeled',fractionText(data?.labeledFraction));say('contact-assessed',fractionText(data?.assessedFraction));say('contact-ambiguous',fractionText(data?.ambiguousFraction));
    say('contact-note',old?'旧版报告没有区间状态与评分覆盖记录；原分数保留，不把缺项当作零。请在「接触复核 / 标注支撑」中按新规复评。':`${str(data.note)} ${data.mode==='auto'?'自动推断没有人工标注，标注覆盖记为 N/A。':'标注覆盖是左右足已标的比例；未标是未知，不是离地。'} 色带深色底边表示实际计入滑移评分的帧；标签与可评分证据不是一回事。`);
  }
  function setRun(detail){run=detail;contactSummary(detail);const r=detail.report,dims=arr(r.dimensions);selectedIssue=null;$('severity').value='all';say('overall-score',fmt(r.overall));const tag=$('verdict-tag');tag.hidden=!r.verdict;tag.className='verdict-tag '+(!finite(r.overall)?'':r.overall<60?'bad':r.overall<80||arr(r.summary?.weakDimensions).length||/高风险|优先复核/.test(str(r.verdict))?'warn':'good');say('verdict',r.verdict);radar($('radar'),dims);say('coverage-text',`${dims.filter(d=>finite(d.score)).length} / ${dims.length} 个维度已评分`);explanation(r);$('dimensions-list').replaceChildren(...dims.map(dimension));
    issueEntries=arr(r.issues).filter(i=>i&&typeof i==='object').map((issue,key)=>({issue,key,kind:Object.hasOwn(ranks,issue.severity)?issue.severity:'info'})).sort((a,b)=>ranks[a.kind]-ranks[b.kind]||(a.issue.start||0)-(b.issue.start||0));issues();
    const curves=arr(r.curves),select=$('curve-select');select.replaceChildren(...curves.map((c,i)=>option(i,str(c.name,c.id))));select.disabled=!curves.length;
    if(curves.length){const preferred=curves.findIndex(c=>c.id==='motionEnergy'&&arr(c.values).some(finite));const available=curves.findIndex(c=>arr(c.values).some(finite));select.value=String(preferred>=0?preferred:Math.max(available,0));}else select.append(option('','暂无曲线'));plot();
  }
  $('curve-select').addEventListener('change',plot);$('severity').addEventListener('change',()=>{if(run)issues();});$('see-dimensions').addEventListener('click',()=>{$('dimensions-area').scrollIntoView({block:'start'});$('dimensions-area').querySelector('summary')?.focus({preventScroll:true});});
  return {setRun,update};
}
