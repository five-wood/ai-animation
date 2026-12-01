/* Contact data is report-specific. Never turn detector output or fixture suggestions into user labels. */
import {api,arr,finite,fmt,jsonBody} from './ui.js';

export const SIDES = {left:'左足', right:'右足'};
export const LABELS = {plant:'踩实', pivot:'转轴', glide:'主动滑动', swing:'摆动离地'};
export const STATES = {...LABELS, ambiguous:'待辨', unknown:'未知', na:'N/A'};
export const ANCHORS = {foot:'踝标记', toe:'前掌 / 趾骨'};
export const MAX_SPANS = 512;
export const savedId = id=>typeof id==='string' && /^[a-f0-9]{32}$/.test(id);
const caseSlug = s=>typeof s==='string' && /^[a-z0-9-]{1,80}$/.test(s);
export const assessment = report=>report?.summary?.contactAssessment || null;
export const modeText = mode=>mode==='auto'?'自动推断':mode==='annotated'?'人工标注':'未记录';
export const reportModeText = detail=>detail?.id==='demo'&&detail.case&&assessment(detail.report)?.mode==='annotated'?'合成样本作者标注':modeText(assessment(detail?.report)?.mode);
export const fractionText = n=>finite(n)?`${fmt(100*n,1)}%`:'N/A';
export const defaultAnchor = state=>state==='pivot'?'toe':'foot';
export const orderSpans = spans=>[...spans].sort((a,b)=>a.side.localeCompare(b.side)||a.start-b.start||a.end-b.end);
export const copySpans = spans=>arr(spans).map(({side,state,start,end,anchor})=>({side,state,start,end,anchor:anchor??defaultAnchor(state)}));
export const reportSpans = detail=>detail?.settings?.contactMode==='annotated'?copySpans(detail.settings.contactSpans):[];
export function spanProblem(spans,frames) {
  if(!Array.isArray(spans)||spans.length>MAX_SPANS)return `每份报告最多 ${MAX_SPANS} 个区间。`;
  const sides={left:[],right:[]};
  for(const span of spans){
    if(!span || !Object.hasOwn(SIDES,span.side)||!Object.hasOwn(LABELS,span.state)||!Object.hasOwn(ANCHORS,span.anchor))return '请选择有效的左右足、状态和评分锚点。';
    if(!Number.isInteger(span.start)||!Number.isInteger(span.end)||span.start<0||span.end>=frames||span.start>span.end)return `请输入 0–${frames-1} 内的整数帧号，且起帧不能晚于止帧。`;
    sides[span.side].push(span);
  }
  for(const [side,items] of Object.entries(sides)){
    items.sort((a,b)=>a.start-b.start);
    for(let i=1;i<items.length;i++)if(items[i].start<=items[i-1].end)return `${SIDES[side]}区间重叠：F ${items[i-1].start}–${items[i-1].end} 与 F ${items[i].start}–${items[i].end} 共用帧。起、止帧都计入区间。`;
  }
  return '';
}
export function contactSettings(detail, mode, spans) {
  if(mode!=='auto'&&mode!=='annotated')throw Error('接触评测模式无效。');
  const labels=mode==='annotated'?copySpans(spans):[];
  if(mode==='annotated'&&!labels.length)throw Error('人工标注模式至少需要一个已确认的区间。');
  const problem=spanProblem(labels,detail.sample.positions.length);if(problem)throw Error(problem);
  return {...detail.settings,contactMode:mode,contactSpans:orderSpans(labels)};
}
export function sourceKey(detail) {
  if(savedId(detail?.id))return detail.id;
  if(detail?.id!=='demo')return null;
  if(caseSlug(detail.case))return `case:${detail.case}:${assessment(detail.report)?.mode==='annotated'?'annotated':'auto'}`;
  return 'demo';
}
export function sourcePath(key) {
  if(savedId(key))return '/api/reports/'+key;
  if(key==='demo')return '/api/demo';
  const match=typeof key==='string' && /^case:([a-z0-9-]{1,80}):(auto|annotated)$/.exec(key);
  return match?`/api/cases/${match[1]}${match[2]==='annotated'?'?mode=annotated':''}`:null;
}
export function comparisonHref(child,base) {
  return savedId(child)&&sourcePath(base)?`/?run=${child}&base=${encodeURIComponent(base)}#compare`:null;
}
export async function rescoreRun(detail,settings,reference=detail.reference??null) {
  // For stored, unchanged inputs let the server use their exact validated samples and establish lineage.
  const stored=savedId(detail.id)&&reference===(detail.reference??null);
  const path=stored?`/api/reports/${detail.id}/rescore`:'/api/evaluate';
  const payload=stored?{settings}:{sample:detail.sample,settings,...(reference?{reference}:{})};
  const result=await api(path,jsonBody(payload));
  return {...result,sample:detail.sample,settings:result.settings??result.report?.input?.settings??settings,reference,compareBase:sourceKey(detail)};
}
function maskSignature(report){
  const masks=report?.overlays?.assessedByLimb;
  return masks && JSON.stringify(Object.keys(masks).sort().map(k=>[k,masks[k]]));
}
export function contactDifferences(a,b) {
  const x=assessment(a.report),y=assessment(b.report);
  if(!x||!y)return ['旧报告缺少新版逐帧接触证据，请按新规复评'];
  const reasons=[],validFraction=n=>finite(n)&&n>=0&&n<=1;
  const complete=c=>['auto','annotated'].includes(c.mode)&&validFraction(c.assessedFraction)&&validFraction(c.ambiguousFraction)&&(c.mode==='auto'?c.labeledFraction===null:validFraction(c.labeledFraction));
  if(!complete(x)||!complete(y))reasons.push('接触口径或覆盖未完整记录');
  if(x.mode!==y.mode)reasons.push('接触模式不同');
  if(x.assessedFraction!==y.assessedFraction||x.labeledFraction!==y.labeledFraction||x.ambiguousFraction!==y.ambiguousFraction)reasons.push('足地接触覆盖不同');
  if(x.mode==='annotated'&&y.mode==='annotated'){
    const signature=s=>{
      const raw=s.settings?.contactSpans,frames=s.report.input?.candidate?.frames??s.report.summary?.frames??Number.MAX_SAFE_INTEGER;
      if(!Array.isArray(raw)||!raw.length||raw.length>MAX_SPANS||raw.some(v=>!v||typeof v!=='object'))return null;
      const spans=copySpans(raw);return spanProblem(spans,frames)?null:JSON.stringify(orderSpans(spans));
    };
    const sa=signature(a),sb=signature(b);if(!sa||!sb)reasons.push('人工区间未完整记录');else if(sa!==sb)reasons.push('人工区间、状态或锚点不同');
  }
  const ma=maskSignature(a.report),mb=maskSignature(b.report);
  if(!reasons.length&&ma!==mb)reasons.push('实际评分的足侧或帧窗不同');
  return reasons;
}
