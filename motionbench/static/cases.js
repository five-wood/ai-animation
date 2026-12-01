const byId = id => document.getElementById(id);
function node(tag, text, cls) {
  const el = document.createElement(tag);
  if (text != null) el.textContent = text;
  if (cls) el.className = cls;
  return el;
}
const matrix = byId('matrix'), status = byId('status'), run = byId('run');
const legacyTarget = {wave:'contact', slide:'contact', pop:'smoothness', flight:'physics', hover:'physics', seam:'loop', mixed:'contact'};
const state = {plant:'固定', pivot:'转轴', glide:'主动滑行', swing:'非承重摆动'};
let cases = [];

async function get(path) {
  const r = await fetch(path);
  if (!r.ok) throw Error(`${r.status} ${r.statusText}`);
  return r.json();
}
function caseLink(slug, annotated) {
  const params = new URLSearchParams({case:slug});
  if (annotated) params.set('contact','annotated');
  const a = node('a', annotated ? '按示例标注评测 →' : '打开自动评测 →');
  a.href = '/?' + params;
  return a;
}
function showCase(c, i, fps) {
  const box = node('article', null, 'sample'), desc = node('div'), links = node('div', null, 'links');
  box.append(node('span', String(i+1).padStart(2,'0'), 'idx'), desc, links);
  const rig = c.rig === 'short-legs' ? '短腿骨架' : '挥手骨架';
  desc.append(node('h2', c.title), node('span', `${rig} · ${c.frames} 帧 / ${fps} fps`, 'meta'),
    node('p', c.instructions, 'detail'), node('span', c.events.length ?
      c.events.map(x => `${x.event} · F${x.frames.join('–')}`).join(' / ') : '基线：未注入缺陷', 'event'));
  links.append(caseLink(c.slug, false));
  if (c.contactSpans?.length) {
    const details = node('details', null, 'annotation'), list = node('ul');
    details.append(node('summary', `作者接触标注（${c.contactSpans.length} 段）`), list);
    for (const s of c.contactSpans) {
      const side = s.side === 'left' ? '左' : '右', anchor = s.anchor === 'toe' ? '脚尖' : '踝';
      list.append(node('li', `${side} · F${s.start}–${s.end} · ${state[s.state]} · ${anchor}标记`));
    }
    desc.append(details);
    links.append(caseLink(c.slug, true));
  }
  c.result = node('span', '未运行', 'result');
  links.append(c.result); matrix.append(box);
}
try {
  const m = await get('/api/cases');
  cases = m.cases.map(c => ({...c, slug:c.file.replace(/\.bvh$/, '')}));
  cases.forEach((c,i) => showCase(c,i,m.fps));
  byId('download').textContent = `下载 ${cases.length} 段 BVH 与清单`;
  status.textContent = `样本库 v${m.version} · ${cases.length} 段 · ${m.units} / ${m.up}-up。试算将分别显示自动结果和可用的作者标注结果。`;
  run.disabled = false;
} catch (e) { status.textContent = '载入失败：' + e.message; }

async function resultLine(c, annotated) {
  const mode = annotated ? '标注' : '自动';
  try {
    const url = '/api/cases/' + encodeURIComponent(c.slug) + (annotated ? '?mode=annotated' : '');
    const {report} = await get(url);
    const dim = report.dimensions.find(d => d.id === (legacyTarget[c.slug] || 'contact'));
    const assessed = dim.id === 'contact' ? report.summary.contactAssessment?.assessedFraction : null;
    const coverage = Number.isFinite(assessed) ? ` · 实评 ${Math.round(100*assessed)}%` : '';
    const gate = dim.id === 'contact' && report.overall === null ? ' · 整段 N/A' : '';
    return `${mode} · ${dim.name} ${dim.score == null ? 'N/A' : dim.score + ' / 100'}${coverage}${gate}`;
  } catch (e) { return `${mode} · 无法评测：${e.message}`; }
}
run.addEventListener('click', async () => {
  run.disabled = true;
  try {
    for (const [i,c] of cases.entries()) {
      status.textContent = `计算 ${i+1}/${cases.length}：${c.title}`;
      const lines = [await resultLine(c, false)];
      if (c.contactSpans?.length) lines.push(await resultLine(c, true));
      c.result.textContent = lines.join('\n');
    }
    status.textContent = '检查结束。实评比例的分母为全部左右足帧；未评不等于通过。打开评测可复核证据及问题帧。';
  } finally { run.disabled = false; }
});
