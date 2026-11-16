// Frame-rate conversion panel ("换算帧率") for one animation result, e.g. 24fps video -> 30fps 3ds Max.
// Server contract: POST /api/projects/{p}/out/{name}/retime/preview (timing only, no files written)
// and the "retime" job. Algorithm: video2rig/v2r/retime.py. Tested by video2rig/tools/test_retime_panel.cjs.
import { TYPE_LABEL } from "./keyframes-core.js?v=kf-v1";

export const TARGET_FPS = [24, 25, 30, 48, 50, 60];
// Speed change of a segment between two locked keys: |speed - 1|.
export const SPEED_WARN = 0.05, SPEED_BAD = 0.15;
// Which key of a colliding pair stays locked: higher wins, then the earlier one.
const PRIORITY = { start: 9, end: 9, impact: 8, contact: 8, extreme: 7, hold_start: 6, hold_end: 6,
  anticipation: 5, rebound: 5, custom: 4, technical: 2, breakdown: 1 };
const STRUCTURAL_SKIP = new Set(["technical", "breakdown"]);

const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmt = (n, d = 1) => n == null || !Number.isFinite(Number(n)) ? "–" : Number(n).toFixed(d);
const urlPart = (s) => encodeURIComponent(String(s));
const errorText = (e) => e?.message || String(e || "未知错误");
const NAME_RE = /^[A-Za-z0-9][A-Za-z0-9_.-]*$/;

// ------------------------------------------------------------------ pure helpers (tested)
// Same rounding as v2r.retime.to_target / tools/max2026 vf2mf: floor(f * t / s + 0.5).
// Same IEEE operation order as Python, so both sides round identically.
export function toTarget(frame, sfps, tfps) { return Math.floor(frame * tfps / sfps + 0.5); }

export function parseFrames(text, frames) {
  const out = new Set(), bad = [];
  for (const part of String(text || "").split(/[\s,，、]+/).filter(Boolean)) {
    const m = /^(\d+)(?:-(\d+))?$/.exec(part);
    if (!m) { bad.push(part); continue; }
    const a = Number(m[1]), b = m[2] == null ? a : Number(m[2]);
    if (b < a || b - a > 500) { bad.push(part); continue; }
    for (let f = a; f <= b; f++) {
      if (Number.isInteger(frames) && (f < 0 || f > frames - 1)) { bad.push(String(f)); break; }
      out.add(f);
    }
  }
  return { frames: [...out].sort((x, y) => x - y), bad };
}

export function defaultName(source, fps, taken) {
  const base = `${source}_${fps}fps`;
  let name = base, i = 2;
  while (taken.has(name)) name = `${base}_${i++}`;
  return name;
}

export function speedClass(speed) {
  const d = Math.abs(Number(speed) - 1);
  return d > SPEED_BAD ? "bad" : d > SPEED_WARN ? "warn" : "ok";
}

export function speedText(speed) {
  const s = Number(speed);
  if (!Number.isFinite(s)) return "–";
  if (Math.abs(s - 1) < 0.005) return "原速";
  return s > 1 ? `加快 ${fmt((s - 1) * 100, 0)}%` : `放慢 ${fmt((1 - s) * 100, 0)}%`;
}

// Locked source frames: the clip ends, every key not unlocked, extra frames.
export function anchors(keys, unlock, lock, frames) {
  const set = new Set([0, frames - 1, ...lock]);
  for (const k of keys) if (!unlock.has(k.id)) set.add(k.source_frame);
  return [...set].sort((a, b) => a - b);
}

export function collisions(keys, unlock, lock, frames, sfps, tfps) {
  const a = anchors(keys, unlock, lock, frames), out = [];
  for (let i = 1; i < a.length; i++) {
    const t0 = toTarget(a[i - 1], sfps, tfps), t1 = toTarget(a[i], sfps, tfps);
    if (t1 <= t0) out.push({ frames: [a[i - 1], a[i]], target_frame: t0 });
  }
  return out;
}

// Unlock the weaker key of every colliding pair (clip ends and extra frames are never dropped
// when a keyframe can give way). Returns {unlock, lock, changed: [{id|frame, reason}]}.
export function resolveCollisions(keys, unlock, lock, frames, sfps, tfps) {
  const u = new Set(unlock), l = new Set(lock), changed = [];
  for (let guard = 0; guard < 1000; guard++) {
    const c = collisions(keys, u, [...l], frames, sfps, tfps)[0];
    if (!c) break;
    const holders = (f) => keys.filter((k) => k.source_frame === f && !u.has(k.id));
    const score = (f) => {
      if (f === 0 || f === frames - 1) return 100;
      const hs = holders(f);
      return hs.length ? Math.max(...hs.map((k) => PRIORITY[k.type] ?? 3)) : 50;   // extra frame: user's explicit choice
    };
    const [a, b] = c.frames;
    const drop = score(b) <= score(a) ? b : a;   // tie: keep the earlier one
    const hs = holders(drop);
    if (hs.length) for (const k of hs) { u.add(k.id); changed.push({ id: k.id, frame: drop, reason: `与第 ${drop === a ? b : a} 帧落到同一目标帧 ${c.target_frame}` }); }
    else if (l.has(drop)) { l.delete(drop); changed.push({ frame: drop, reason: `额外锁定帧与第 ${drop === a ? b : a} 帧冲突` }); }
    else break;   // only clip ends left (cannot happen for target fps >= 1)
  }
  return { unlock: u, lock: [...l].sort((x, y) => x - y), changed };
}

// Per key: speed of the segment that ends at it and the one that starts at it.
export function keySegments(plan) {
  const before = new Map(), after = new Map();
  for (const s of plan?.segments || []) { after.set(s.from_source_frame, s); before.set(s.to_source_frame, s); }
  return { before, after };
}

// ------------------------------------------------------------------ panel
export function initRetimePanel({ details, api, submit, notify }) {
  details.innerHTML = `
    <summary id="rtTitle">换算帧率 · 例如 24 fps 视频 → 3ds Max 30 fps</summary>
    <p class="hint">在新结果里换算帧率，源结果保留。锁定的关键帧在目标帧率下保留原始姿势（逐帧不变），最多前后挪半个目标帧；关键帧之间的片段会被轻微拉伸或压缩，下面逐段显示快慢变化。请在 stabilize / 锁脚之后最后一步做。</p>
    <form id="rtForm" class="form-grid">
      <label class="field" for="rtFps">目标帧率<select id="rtFps"></select></label>
      <label class="field" for="rtKeys">锁定哪些关键帧<select id="rtKeys">
        <option value="detect">美术标注（没有则用候选）</option><option value="artist">美术标注 keyframes_artist</option>
        <option value="auto">自动候选 keyframes_auto</option><option value="none">不锁关键帧（只对齐首尾，匀速）</option></select></label>
      <label class="field" for="rtName">新结果名称<input id="rtName" required maxlength="120" pattern="[A-Za-z0-9][A-Za-z0-9_.\\-]*" autocomplete="off"></label>
      <label class="field" for="rtLock">额外锁定的视频帧（可选）<input id="rtLock" placeholder="例如 40, 88, 120-122" autocomplete="off"></label>
      <p id="rtHelp" class="hint">帧号是源视频帧（从 0 开始）。名称以字母或数字开头，仅用字母、数字、_、-、.。</p>
      <button id="rtRun" class="primary" type="submit" disabled>生成换算副本</button>
    </form>
    <p id="rtState" class="run-notice" role="status" hidden></p>
    <div id="rtPreview" hidden>
      <div id="rtSummary" class="kv"></div>
      <div class="retime-bar-wrap"><div id="rtBar" class="retime-bar" role="img"></div><div id="rtBarAxis" class="retime-axis hint"></div></div>
      <p class="hint retime-legend"><span class="retime-swatch ok"></span>速度变化 ≤${SPEED_WARN * 100}% <span class="retime-swatch warn"></span>≤${SPEED_BAD * 100}% <span class="retime-swatch bad"></span>&gt;${SPEED_BAD * 100}%（两个关键帧挨得太近：一段 2 个视频帧只能变成 2 或 3 个目标帧）· 竖线 = 锁定帧</p>
      <div class="toolbar">
        <button id="rtAll" type="button">全部锁定</button>
        <button id="rtStruct" type="button" title="不锁技术键和过渡键，只锁起止、接触、发力、极值、停顿等结构键">只锁结构键</button>
        <button id="rtFix" type="button" title="每对冲突里保留更重要的那个（起止 > 发力/接触 > 极值 > … > 技术键 > 过渡键）">自动解决冲突</button>
        <label class="hint"><input id="rtOnlyIssues" type="checkbox"> 只看有问题的关键帧</label>
      </div>
      <div class="retime-table-wrap"><table id="rtTable" class="retime-table"></table></div>
    </div>`;
  const el = Object.fromEntries([...details.querySelectorAll("[id]")].map((n) => [n.id, n]));
  let ctx = null;            // {project, source, fps, frames, taken}
  let unlock = new Set();
  let lock = [];
  let view = null;           // last preview response
  let version = 0, timer = 0, abort = null, busy = false;
  const pending = new Set();

  function state(text, kind = "") { el.rtState.textContent = text; el.rtState.hidden = !text; el.rtState.dataset.kind = kind; }

  function clear(message = "") {
    ++version; clearTimeout(timer); abort?.abort(); abort = null;
    ctx = null; view = null; unlock = new Set(); lock = []; busy = false;
    details.open = false;
    el.rtPreview.hidden = true;
    el.rtTable.innerHTML = ""; el.rtBar.innerHTML = ""; el.rtSummary.innerHTML = "";
    el.rtRun.disabled = true;
    state(message);
  }

  function show({ project, output, outputs }) {
    clear();
    const files = Array.isArray(output?.files) ? output.files : [];
    const fps = Number(output?.summary?.fps), frames = Number(output?.summary?.frames);
    ctx = { project, source: output?.name, fps, frames, taken: new Set((outputs || []).map((o) => o.name)) };
    const ok = files.includes("motion.npz") && fps > 0 && Number.isInteger(frames) && frames >= 2;
    const choices = TARGET_FPS.filter((f) => Math.abs(f - fps) > 1e-9);
    el.rtFps.innerHTML = choices.map((f) => `<option value="${f}">${f} fps${f === 30 ? "（3ds Max / NTSC 默认）" : f === 25 ? "（PAL）" : ""}</option>`).join("");
    el.rtFps.value = choices.includes(30) ? "30" : String(choices[0]);
    el.rtKeys.value = "detect";
    el.rtLock.value = "";
    el.rtName.value = ok ? defaultName(ctx.source, Number(el.rtFps.value), takenNames()) : "";
    for (const n of [el.rtFps, el.rtKeys, el.rtName, el.rtLock]) n.disabled = !ok;
    el.rtTitle.textContent = ok ? `换算帧率 · ${fmt(fps, fps % 1 ? 3 : 0)} fps → ${el.rtFps.value} fps（3ds Max 等）` : "换算帧率";
    if (output?.summary?.retimed_from) state(`这是从“${output.summary.retimed_from}”换算出的副本（${fmt(output.summary.source_fps, 0)} → ${fmt(fps, 0)} fps）。再次换算请回到源结果，避免二次插值。`, "warning");
    else if (!files.includes("motion.npz")) state("此结果没有 motion.npz 求解动作，不能换算帧率。");
    else if (!(fps > 0 && Number.isInteger(frames))) state("此结果的 summary.json 没有帧率或帧数，不能换算帧率。");
    else state(`源结果：${ctx.source}（${frames} 帧 @ ${fmt(fps, fps % 1 ? 3 : 0)} fps）。展开后预览对齐方式。`);
    ctx.ok = ok && !output?.summary?.retimed_from;
    for (const n of [el.rtFps, el.rtKeys, el.rtName, el.rtLock]) n.disabled = !ctx.ok;
  }

  function takenNames() { return new Set([...(ctx?.taken || []), ...[...pending].filter((k) => k.startsWith(`${ctx?.project}/`)).map((k) => k.slice(ctx.project.length + 1))]); }

  function schedule() {
    if (!ctx?.ok || !details.open) return;
    el.rtRun.disabled = true;   // never submit a plan the preview has not shown yet
    clearTimeout(timer);
    timer = setTimeout(load, 200);
  }

  async function load() {
    if (!ctx?.ok) return;
    const parsed = parseFrames(el.rtLock.value, ctx.frames);
    if (parsed.bad.length) { state(`额外锁定帧无法识别或超出 0–${ctx.frames - 1}：${parsed.bad.slice(0, 5).join("、")}`, "error"); el.rtRun.disabled = true; return; }
    lock = parsed.frames;
    const v = ++version, c = ctx;
    abort?.abort();
    const controller = new AbortController();
    abort = controller;
    state("正在计算对齐方式…", "info");
    try {
      const body = { target_fps: Number(el.rtFps.value), keys: el.rtKeys.value, unlock: [...unlock], lock };
      const data = await api(`/api/projects/${urlPart(c.project)}/out/${urlPart(c.source)}/retime/preview`,
        { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), signal: controller.signal });
      if (v !== version || c !== ctx) return;
      view = data;
      render();
    } catch (e) {
      if (v !== version || controller.signal.aborted) return;
      view = null;
      el.rtPreview.hidden = true;
      el.rtRun.disabled = true;
      state(`预览失败：${errorText(e)}`, "error");
    }
  }

  function render() {
    const v = view, plan = v.plan, tfps = Number(v.target_fps);
    el.rtPreview.hidden = false;
    const keys = Array.isArray(v.keys) ? v.keys : [];
    const coll = Array.isArray(v.collisions) ? v.collisions : [];
    const collFrames = new Set(coll.flatMap((c) => c.frames));
    const src = v.keyframe_source && v.keyframe_source !== v.source ? `（来自结果“${v.keyframe_source}”，帧号相同）` : "";
    const fileText = v.keyframe_file ? `${v.keyframe_file}${src} · ${keys.length} 个关键帧，锁定 ${keys.filter((k) => k.locked).length} 个` : (v.keys_mode === "none" ? "不锁关键帧，只对齐首尾（匀速换算）" : "没有关键帧文件，只锁首尾（匀速换算）");
    const rows = [["关键帧来源", fileText]];
    if (plan) {
      const worst = (plan.segments || []).reduce((m, s) => Math.abs(s.playback_speed - 1) > Math.abs(m - 1) ? s.playback_speed : m, 1);
      const bad = (plan.segments || []).filter((s) => speedClass(s.playback_speed) === "bad").length;
      rows.push(["帧数", `${plan.source_frames} 帧 @ ${fmt(plan.source_fps, 0)} fps → ${plan.target_frames} 帧 @ ${fmt(tfps, 0)} fps（时长 ${fmt(plan.source_duration_seconds, 3)}s → ${fmt(plan.target_duration_seconds, 3)}s）`]);
      rows.push(["锁定帧", `${plan.locked.length} 个（含首尾），原始姿势逐帧保留；时间最多挪动 ${fmt(plan.locked_shift_ms_max, 1)} ms（半个目标帧 = ${fmt(500 / tfps, 1)} ms）`]);
      rows.push(["节奏变化", bad ? `${bad} 段变化超过 ${SPEED_BAD * 100}%，最大 ${speedText(worst)}。觉得这些地方节奏不对，可以取消锁定挨得很近的技术键 / 过渡键。` : `所有片段速度变化都在 ${SPEED_BAD * 100}% 以内（最大 ${speedText(worst)}）。`]);
    }
    if (coll.length) rows.push(["冲突", `${coll.length} 处：两个锁定帧会落到同一个 ${fmt(tfps, 0)} fps 帧（${coll.slice(0, 4).map((c) => `视频帧 ${c.frames[0]} 与 ${c.frames[1]} → ${c.target_frame}`).join("；")}${coll.length > 4 ? "…" : ""}）。取消锁定其中一个，或点“自动解决冲突”。`]);
    el.rtSummary.innerHTML = rows.map(([a, b]) => `<b>${esc(a)}</b><span>${esc(b)}</span>`).join("");
    renderBar(plan, coll);
    renderTable(keys, plan, collFrames, tfps);
    el.rtFix.disabled = !coll.length;
    el.rtAll.disabled = !unlock.size;
    el.rtStruct.disabled = !keys.some((k) => STRUCTURAL_SKIP.has(k.type));
    readiness();
  }

  // Button + status line from the current preview and name (does not refetch).
  function readiness(keepMessage = false) {
    const coll = view?.collisions?.length || 0;
    const name = el.rtName.value.trim();
    const nameOk = NAME_RE.test(name) && name !== ctx?.source && !takenNames().has(name);
    el.rtRun.disabled = busy || !view?.plan || coll > 0 || !nameOk;
    if (keepMessage) return;
    state(coll ? "有冲突，不能生成。" : !nameOk ? "新结果名称无效、与源相同或已存在；请换一个名称以保留原结果。" : "预览就绪。生成后在结果列表里出现新的副本，源结果不变。", coll || !nameOk ? "warning" : "success");
  }

  function renderBar(plan, coll) {
    if (!plan) { el.rtBar.innerHTML = `<div class="retime-seg bad" style="flex:1" title="有冲突，无法计算">有冲突，无法计算时间映射</div>`; el.rtBarAxis.textContent = ""; return; }
    const total = Math.max(1, plan.source_frames - 1);
    el.rtBar.setAttribute("aria-label", `关键帧之间 ${plan.segments.length} 段的速度变化`);
    el.rtBar.innerHTML = plan.segments.map((s) => {
      const w = (s.to_source_frame - s.from_source_frame) / total;
      const tip = `视频帧 ${s.from_source_frame}–${s.to_source_frame} → 目标帧 ${s.from_target_frame}–${s.to_target_frame} · ${speedText(s.playback_speed)}`;
      return `<div class="retime-seg ${speedClass(s.playback_speed)}" style="flex:${w} 0 0" title="${esc(tip)}" data-rt-from="${s.from_source_frame}"></div>`;
    }).join("");
    el.rtBarAxis.innerHTML = `<span>视频帧 0 → 目标帧 0</span><span>视频帧 ${plan.source_frames - 1} → 目标帧 ${plan.target_frames - 1}</span>`;
  }

  function renderTable(keys, plan, collFrames, tfps) {
    const { before, after } = keySegments(plan);
    const only = el.rtOnlyIssues.checked;
    const issue = (k) => collFrames.has(k.source_frame) || [before.get(k.source_frame), after.get(k.source_frame)].some((s) => s && k.locked && speedClass(s.playback_speed) === "bad");
    const shown = keys.filter((k) => !only || issue(k));
    const extra = (view.extra_anchors || []).map((f) => ({ id: null, type: "extra", source_frame: f, target_frame: toTarget(f, view.source_fps, tfps), locked: true, shift_ms: (toTarget(f, view.source_fps, tfps) / tfps - f / view.source_fps) * 1000 }));
    const all = [...shown, ...extra.filter((k) => !only || collFrames.has(k.source_frame))].sort((a, b) => a.source_frame - b.source_frame);
    const seg = (s) => s ? `<span class="badge ${speedClass(s.playback_speed) === "ok" ? "" : speedClass(s.playback_speed) === "warn" ? "warning" : "bad"}">${esc(speedText(s.playback_speed))}</span>` : "";
    el.rtTable.innerHTML = `<thead><tr><th scope="col">锁定</th><th scope="col">关键帧</th><th scope="col">视频帧 → ${fmt(tfps, 0)} fps 帧</th><th scope="col">时间挪动</th><th scope="col">前一段 / 后一段</th></tr></thead><tbody>${all.length ? all.map((k) => {
      const c = collFrames.has(k.source_frame);
      const label = k.type === "extra" ? "额外锁定" : `${esc(k.id)} · ${esc(TYPE_LABEL?.[k.type] || k.type)}${k.note ? ` · ${esc(k.note)}` : ""}`;
      const box = k.type === "extra" ? `<button type="button" class="text-button" data-rt-unlock-frame="${k.source_frame}" aria-label="移除额外锁定帧 ${k.source_frame}">移除</button>`
        : `<input type="checkbox" data-rt-key="${esc(k.id)}" ${k.locked ? "checked" : ""} aria-label="锁定 ${esc(k.id)}（视频帧 ${k.source_frame}）">`;
      return `<tr class="${c ? "retime-collide" : ""}${k.locked ? "" : " retime-free"}"><td>${box}</td><td>${label}</td><td>${k.source_frame} → ${k.locked ? `<strong>${k.target_frame}</strong>` : `<span class="hint">不锁（约 ${fmt(k.source_frame * tfps / view.source_fps, 2)}）</span>`}${c ? ' <span class="badge bad">冲突</span>' : ""}</td><td>${k.locked ? `${k.shift_ms >= 0 ? "+" : ""}${fmt(k.shift_ms, 1)} ms` : "–"}</td><td>${k.locked ? `${seg(before.get(k.source_frame))} ${seg(after.get(k.source_frame))}` : ""}</td></tr>`;
    }).join("") : `<tr><td colspan="5" class="hint">${only ? "没有冲突或节奏变化大的关键帧。" : "没有关键帧；只锁首尾，整段匀速换算。"}</td></tr>`}</tbody>`;
  }

  function setUnlock(next) { unlock = next; schedule(); }

  details.addEventListener("toggle", () => { if (details.open) schedule(); });
  el.rtFps.addEventListener("change", () => {
    if (!ctx) return;
    const auto = /_\d+fps(_\d+)?$/.test(el.rtName.value.trim()) || !el.rtName.value.trim();
    if (auto) el.rtName.value = defaultName(ctx.source, Number(el.rtFps.value), takenNames());
    el.rtTitle.textContent = `换算帧率 · ${fmt(ctx.fps, ctx.fps % 1 ? 3 : 0)} fps → ${el.rtFps.value} fps`;
    schedule();
  });
  el.rtKeys.addEventListener("change", () => { unlock = new Set(); schedule(); });
  el.rtLock.addEventListener("input", schedule);
  el.rtName.addEventListener("input", () => { if (view) readiness(); });
  el.rtOnlyIssues.addEventListener("change", () => { if (view) render(); });
  el.rtAll.addEventListener("click", () => setUnlock(new Set()));
  el.rtStruct.addEventListener("click", () => {
    if (!view) return;
    setUnlock(new Set((view.keys || []).filter((k) => STRUCTURAL_SKIP.has(k.type)).map((k) => k.id)));
  });
  el.rtFix.addEventListener("click", () => {
    if (!view) return;
    const r = resolveCollisions(view.keys || [], unlock, lock, view.source_frames, view.source_fps, Number(view.target_fps));
    if (r.lock.join(",") !== lock.join(",")) el.rtLock.value = r.lock.join(", ");
    if (r.changed.length) notify?.(`已取消锁定 ${r.changed.length} 处：${r.changed.slice(0, 6).map((c) => c.id || `帧 ${c.frame}`).join("、")}${r.changed.length > 6 ? "…" : ""}`, "info");
    setUnlock(r.unlock);
  });
  el.rtTable.addEventListener("change", (event) => {
    const box = event.target.closest?.("input[data-rt-key]");
    if (!box) return;
    const next = new Set(unlock);
    if (box.checked) next.delete(box.dataset.rtKey); else next.add(box.dataset.rtKey);
    setUnlock(next);
  });
  el.rtTable.addEventListener("click", (event) => {
    const b = event.target.closest?.("button[data-rt-unlock-frame]");
    if (!b) return;
    const f = Number(b.dataset.rtUnlockFrame);
    el.rtLock.value = lock.filter((x) => x !== f).join(", ");
    schedule();
  });
  el.rtForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (!ctx?.ok || !view?.plan || busy) return;
    const c = ctx, v = version;
    const name = el.rtName.value.trim();
    if (!NAME_RE.test(name) || name === c.source || takenNames().has(name)) { state("请使用新的、合法的结果名称；源结果不会被覆盖。", "error"); return; }
    busy = true;
    el.rtRun.disabled = true;
    state(`正在提交“${name}”…`, "info");
    try {
      const job = await submit(c.project, "retime", { source: c.source, name, target_fps: Number(el.rtFps.value), keys: el.rtKeys.value, unlock: [...unlock], lock });
      if (!job) throw new Error("任务未提交，请检查任务区或重试。");
      pending.add(`${c.project}/${name}`);
      if (c === ctx && v === version) state(`已提交“${name}”${job.id ? `（任务 ${job.id}）` : ""}。完成后刷新结果列表，下载其中的 FBX 导入 Max。源结果不变。`, "success");
      notify?.(`已提交帧率换算 ${name}，源结果 ${c.source} 保留。`, "success");
    } catch (e) {
      if (c === ctx) state(`提交失败：${errorText(e)}`, "error");
    } finally {
      if (c === ctx) { busy = false; readiness(true); }
    }
  });

  return { show, clear };
}
