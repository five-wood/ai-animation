/* Frame-rate conversion panel: pure helpers + panel flow with a DOM mock. No network.
 * Run: node video2rig/tools/test_retime_panel.cjs
 */
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const assert = require("node:assert/strict");

class Node {
  constructor(id = "") { Object.assign(this, { id, hidden: false, value: "", checked: false, disabled: false, dataset: {}, events: {}, textContent: "", innerHTML: "", open: false }); }
  addEventListener(type, cb) { (this.events[type] ??= []).push(cb); }
  async fire(type, target = this) { for (const cb of this.events[type] || []) await cb({ target, preventDefault() {} }); }
  setAttribute() {}
}
const details = new Node("details");
let nodes = {};
Object.defineProperty(details, "innerHTML", {
  set(html) { nodes = {}; for (const [, id] of String(html).matchAll(/id="([^"]+)"/g)) nodes[id] = new Node(id); },
  get() { return ""; },
});
details.querySelectorAll = () => Object.values(nodes);

const timers = [];
const context = { console, AbortController, setTimeout: (fn) => { timers.push(fn); return timers.length; }, clearTimeout() {}, TYPE_LABEL: { technical: "技术键", contact: "接触", extreme: "极值", start: "起始", end: "结束", impact: "发力点", breakdown: "过渡键" } };
vm.createContext(context);
const source = fs.readFileSync(path.join(__dirname, "../web/static/retime-panel.js"), "utf8")
  .replace(/^import .*;\r?\n/gm, "").replace(/^export /gm, "");
new vm.Script(source + "\nglobalThis.M = { toTarget, parseFrames, defaultName, speedClass, speedText, anchors, collisions, resolveCollisions, keySegments, initRetimePanel };").runInContext(context);
const M = context.M;
const plain = (v) => JSON.parse(JSON.stringify(v instanceof Object && v.constructor?.name === "Set" ? [...v] : v));
const deq = (a, b, m) => assert.deepEqual(plain(a), plain(b), m);
const flush = async () => { while (timers.length) await timers.shift()(); await new Promise((r) => setImmediate(r)); };

// ---------------------------------------------------------------- pure helpers
deq([0, 1, 2, 3, 4, 11, 14, 192].map((f) => M.toTarget(f, 24, 30)), [0, 1, 3, 4, 5, 14, 18, 240], "same mapping as v2r.retime / vf2mf");
assert.equal(M.toTarget(12, 24, 25), 13, "x.5 rounds up like Python floor(x+0.5)");
deq(M.parseFrames("40, 88，120-122 7", 193), { frames: [7, 40, 88, 120, 121, 122], bad: [] });
deq(M.parseFrames("abc, 500", 193).bad, ["abc", "500"]);
deq(M.parseFrames("9-3", 193).bad, ["9-3"]);
assert.equal(M.defaultName("clip", 30, new Set(["clip_30fps"])), "clip_30fps_2");
assert.equal(M.speedClass(1.02), "ok");
assert.equal(M.speedClass(0.9), "warn");
assert.equal(M.speedClass(1.25), "bad");
assert.equal(M.speedText(1.25), "加快 25%");
assert.equal(M.speedText(0.833), "放慢 17%");
assert.equal(M.speedText(1), "原速");

const keys = [
  { id: "k001", type: "start", source_frame: 0 },
  { id: "k002", type: "contact", source_frame: 10 },
  { id: "k003", type: "technical", source_frame: 11 },   // 11 -> 14, 10 -> 13: fine at 30fps
  { id: "k004", type: "extreme", source_frame: 50 },
  { id: "k005", type: "end", source_frame: 59 },
];
deq(M.collisions(keys, new Set(), [], 60, 24, 30), [], "24->30 never collides (more target frames)");
// 30 -> 24: frames 10 and 11 -> 8 and 9 (ok); 51 and 52 -> 41 and 42; 1 and 2 -> 1 and 2; but 2 and 3 -> 2 and 2
const dense = [...keys, { id: "k006", type: "technical", source_frame: 12 }, { id: "k007", type: "breakdown", source_frame: 13 }];
const c = M.collisions(dense, new Set(), [], 60, 30, 24);
assert.ok(c.length >= 1, "30->24 dense keys collide");
const fixed = M.resolveCollisions(dense, new Set(), [], 60, 30, 24);
deq(M.collisions(dense, fixed.unlock, fixed.lock, 60, 30, 24), [], "auto-fix leaves no collision");
assert.ok(!fixed.unlock.has("k002"), "contact key outranks technical / breakdown keys");
assert.ok([...fixed.unlock].every((id) => ["k003", "k006", "k007"].includes(id)), "only weaker keys are unlocked");
const withExtra = M.resolveCollisions([{ id: "k1", type: "technical", source_frame: 3 }], new Set(), [2], 10, 30, 24);
assert.ok(withExtra.unlock.has("k1") && withExtra.lock.includes(2), "explicit extra frame outranks a technical key");
deq(M.collisions([], new Set(), [1], 10, 60, 24), [{ frames: [0, 1], target_frame: 0 }], "60->24: frame 1 lands on 0");
const ends = M.resolveCollisions([], new Set(), [1], 10, 60, 24);
deq(ends.lock, [], "clip start always wins over an extra frame");

// ---------------------------------------------------------------- panel flow
(async () => {
  const requests = [], submits = [], notes = [];
  let reply = null;
  const api = (url, opts) => { requests.push({ url, body: JSON.parse(opts.body) }); return Promise.resolve(reply(JSON.parse(opts.body))); };
  const panel = M.initRetimePanel({ details, api, submit: async (...a) => { submits.push(a); return { id: "j1" }; }, notify: (m) => notes.push(m) });
  const plan = (speedBad) => ({ source_fps: 24, target_fps: 30, source_frames: 60, target_frames: 75, source_duration_seconds: 59 / 24, target_duration_seconds: 74 / 30,
    locked: [{ source_frame: 0 }, { source_frame: 10 }, { source_frame: 59 }], locked_shift_ms_max: 8.3,
    segments: [{ from_source_frame: 0, to_source_frame: 10, from_target_frame: 0, to_target_frame: 13, playback_speed: speedBad ? 1.25 : 1.0 },
      { from_source_frame: 10, to_source_frame: 59, from_target_frame: 13, to_target_frame: 74, playback_speed: 1.0 }] });
  reply = (body) => ({ source: "clip", source_fps: 24, source_frames: 60, target_fps: body.target_fps, keys_mode: body.keys, keyframe_file: "keyframes_artist.json", keyframe_source: "clip",
    keys: [{ id: "k002", type: "contact", source_frame: 10, target_frame: 13, locked: !body.unlock.includes("k002"), shift_ms: 8.3 },
      { id: "k003", type: "technical", source_frame: 11, target_frame: 14, locked: !body.unlock.includes("k003"), shift_ms: 0 }],
    extra_anchors: body.lock, collisions: [], plan: plan(true) });

  const out = { name: "clip", files: ["motion.npz", "clip.fbx"], summary: { fps: 24, frames: 60 } };
  panel.show({ project: "P", output: out, outputs: [out, { name: "clip_30fps" }] });
  assert.equal(nodes.rtFps.value, "30", "30 fps preselected for a 24 fps result");
  assert.ok(!nodes.rtFps.innerHTML.includes('value="24"'), "source fps is not offered as a target");
  assert.equal(nodes.rtName.value, "clip_30fps_2", "default name avoids existing results");
  assert.equal(requests.length, 0, "no preview while collapsed");
  details.open = true;
  await details.fire("toggle");
  await flush();
  assert.equal(requests.length, 1);
  assert.match(requests[0].url, /\/api\/projects\/P\/out\/clip\/retime\/preview$/);
  deq(requests[0].body, { target_fps: 30, keys: "detect", unlock: [], lock: [] });
  assert.equal(nodes.rtPreview.hidden, false);
  assert.match(nodes.rtTable.innerHTML, /k002/);
  assert.match(nodes.rtBar.innerHTML, /retime-seg bad/, "fast segment flagged");
  assert.equal(nodes.rtRun.disabled, false, "valid plan and name enable submit");

  // unlock a key from the table -> new preview with unlock list
  const box = new Node(); box.dataset.rtKey = "k003"; box.checked = false; box.closest = (sel) => sel.includes("data-rt-key") ? box : null;
  await nodes.rtTable.fire("change", box);
  assert.equal(nodes.rtRun.disabled, true, "submit disabled until the new preview arrives");
  await flush();
  deq(requests.at(-1).body.unlock, ["k003"]);

  // extra frames: invalid text blocks, valid text is sent
  nodes.rtLock.value = "40, x";
  await nodes.rtLock.fire("input"); await flush();
  assert.match(nodes.rtState.textContent, /无法识别/);
  assert.equal(nodes.rtRun.disabled, true);
  nodes.rtLock.value = "40, 20-21";
  await nodes.rtLock.fire("input"); await flush();
  deq(requests.at(-1).body.lock, [20, 21, 40]);

  // name validation without refetch
  const before = requests.length;
  nodes.rtName.value = "clip";
  await nodes.rtName.fire("input");
  assert.equal(nodes.rtRun.disabled, true, "cannot overwrite the source");
  nodes.rtName.value = "clip_max";
  await nodes.rtName.fire("input");
  assert.equal(nodes.rtRun.disabled, false);
  assert.equal(requests.length, before, "name edits do not refetch");

  await nodes.rtForm.fire("submit");
  assert.equal(submits.length, 1);
  deq(submits[0], ["P", "retime", { source: "clip", name: "clip_max", target_fps: 30, keys: "detect", unlock: ["k003"], lock: [20, 21, 40] }]);
  assert.match(nodes.rtState.textContent, /已提交“clip_max”/, "success message survives");
  nodes.rtName.value = "clip_max";
  await nodes.rtName.fire("input");
  assert.equal(nodes.rtRun.disabled, true, "a submitted name is taken");

  // collisions block submit; auto-fix unlocks the weaker key
  reply = (body) => {
    const both = !body.unlock.includes("k9");
    return { source: "clip", source_fps: 30, source_frames: 10, target_fps: 24, keys_mode: "detect", keyframe_file: "keyframes_artist.json",
      keys: [{ id: "k8", type: "contact", source_frame: 2, target_frame: 2, locked: true, shift_ms: 0 }, { id: "k9", type: "technical", source_frame: 3, target_frame: 2, locked: both, shift_ms: 0 }],
      extra_anchors: [], collisions: both ? [{ frames: [2, 3], target_frame: 2 }] : [], plan: both ? null : plan(false) };
  };
  const out30 = { name: "c30", files: ["motion.npz"], summary: { fps: 30, frames: 10 } };
  panel.show({ project: "P", output: out30, outputs: [out30] });
  nodes.rtFps.value = "24";
  details.open = true;
  await nodes.rtFps.fire("change"); await flush();
  assert.equal(nodes.rtName.value, "c30_24fps", "auto name follows the fps");
  assert.equal(nodes.rtRun.disabled, true, "collision blocks submit");
  assert.match(nodes.rtSummary.innerHTML, /冲突/);
  await nodes.rtFix.fire("click"); await flush();
  deq(requests.at(-1).body.unlock, ["k9"], "technical key gives way to the contact key");
  assert.equal(nodes.rtRun.disabled, false);

  // a retimed copy cannot be retimed again; no motion -> disabled
  panel.show({ project: "P", output: { name: "r", files: ["motion.npz"], summary: { fps: 30, frames: 75, retimed_from: "clip", source_fps: 24 } }, outputs: [] });
  details.open = true; await details.fire("toggle"); const n = requests.length; await flush();
  assert.equal(requests.length, n, "no preview for a retimed copy");
  assert.match(nodes.rtState.textContent, /回到源结果/);
  assert.equal(nodes.rtFps.disabled, true, "inputs disabled on a retimed copy");
  panel.show({ project: "P", output: { name: "x", files: [], summary: { fps: 24, frames: 9 } }, outputs: [] });
  assert.equal(nodes.rtFps.disabled, true);
  assert.match(nodes.rtState.textContent, /motion\.npz/);
  console.log("PASS retime panel: mapping parity, frame parsing, collisions + auto-fix priority, preview requests, unlock/lock, name guard, submit payload, retimed-copy guard");
})().catch((e) => { console.error(e); process.exitCode = 1; });
