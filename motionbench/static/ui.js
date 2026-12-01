/* Shared DOM helpers. Asset names, errors, notes and report strings are text, never markup. */
export const $ = id => document.getElementById(id);
export const arr = value => Array.isArray(value) ? value : [];
export const str = (value, fallback = '') => (typeof value === 'string' || typeof value === 'number') ? String(value) : fallback;
export const finite = value => typeof value === 'number' && Number.isFinite(value);
export const clamp = (n, lo, hi) => Math.max(lo, Math.min(hi, n));
export const fmt = (value, digits = 1, fallback = 'N/A') => finite(value) ? String(Number(value.toFixed(digits))) : fallback;
export const sec = value => finite(value) ? `${value.toFixed(2)} s` : '—';
export const categories = {general:'通用动作',locomotion:'行进 / 步态',jump:'跳跃',performance:'表演',idle:'待机',interaction:'交互'};
export const reviews = {unreviewed:'待复核',pass:'通过',repair:'需要修复',redo:'建议重做'};
export function elem(tag, cls, text) {
  const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = str(text); return e;
}
export function svg(tag, attrs = {}) {
  const e = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [k,v] of Object.entries(attrs)) e.setAttribute(k, String(v)); return e;
}
export function icon(name) {const e = svg('svg', {class:'ico','aria-hidden':'true'}); e.append(svg('use',{href:`/static/icons.svg#${name}`})); return e;}
export function btn(cls, text, fn, glyph) {const b = elem('button',cls); b.type='button'; if(glyph)b.append(icon(glyph));b.append(document.createTextNode(text));if(fn)b.addEventListener('click',fn);return b;}
export function option(value, text) {const o=elem('option','',text);o.value=value;return o;}
export function emptyState(title, message, glyph = 'info') {
  const box=elem('div','empty-state'),mark=elem('span','empty-icon');mark.append(icon(glyph));box.append(mark,elem('strong','',title),elem('p','',message));return box;
}
export function say(id,text) {$(id).textContent = str(text);}
export function showError(err) {const node=$('global-error');node.querySelector('span').textContent = message(err);node.hidden=false;}
export function clearError(){ $('global-error').hidden=true; }
export function message(err) {return typeof err==='string' ? err : str(err?.message,'操作未完成，请重试。');}
let toastTimer;
export function notify(text){clearTimeout(toastTimer);const n=$('toast');n.textContent=text;n.hidden=false;toastTimer=setTimeout(()=>{n.hidden=true;},3200);}
export async function api(path, options={}) {
  let response;try {response=await fetch(path,{cache:'no-store',...options});} catch {throw new Error('无法连接评测服务。请确认本机服务正在运行，再刷新重试。');}
  const type=response.headers.get('content-type')||'';
  let data=null;if(type.includes('json')) {try{data=await response.json();}catch{throw new Error('评测服务返回了不完整的 JSON，请刷新重试。');}}
  if(!response.ok){const detail=Array.isArray(data?.detail)?data.detail.map(x=>str(x?.msg)).join('；'):str(data?.detail);throw new Error(detail||`请求失败（HTTP ${response.status}），请检查服务或文件后重试。`);}
  if(!data)throw new Error('未取得有效的评测数据。请确认打开的是 MotionBench 服务地址。');return data;
}
export const jsonBody=(value,method='POST')=>({method,headers:{'Content-Type':'application/json'},body:JSON.stringify(value)});
export function validateReport(report) {if(!report || !Array.isArray(report.dimensions) || report.dimensions.length>80 || !('overall' in report) || !(report.overall===null || finite(report.overall)) || !report.dimensions.every(d=>d && typeof d.id==='string' && (d.score===null||finite(d.score)))) throw new Error('不是有效的 MotionBench 报告：需要总分和包含分数的维度数组。');return report;}
export function openDialog(id){const d=$(id);if(!d.open){d.showModal();document.body.classList.add('dialog-open');}}
export function hasRun(detail){return !!(detail?.sample?.positions?.length&&detail?.sample?.names?.length&&finite(detail.sample.fps)&&detail.sample.fps>0&&detail.report);}
export function dateText(d){if(!d)return '';const date=new Date(d);return Number.isNaN(date.valueOf())?'':date.toLocaleString('zh-CN',{year:'numeric',month:'2-digit',day:'2-digit',hour:'2-digit',minute:'2-digit',hour12:false});}
let rigPromise;
export function rigModule(){if(!rigPromise)rigPromise=import('/static/rig.js').catch(e=>{rigPromise=null;throw e;});return rigPromise;}
