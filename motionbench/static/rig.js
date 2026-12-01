// Offline skeletal motion I/O and inspection; nothing from an asset is a fetch URL.
import * as THREE from 'three';
import { FBXLoader } from 'three/addons/loaders/FBXLoader.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const MAX_FRAMES = 1801, MAX_JOINTS = 256, MAX_POSES = 150000;
const FILE_LIMIT = 128 * 1024 * 1024;
const TRS = ['position', 'quaternion', 'scale'];
const LIMBS = ['leftFoot', 'rightFoot', 'leftHand', 'rightHand'];
const UNITS = {m: 1, cm: 0.01, mm: 0.001};
const AXES = [new THREE.Vector3(1, 0, 0), new THREE.Vector3(0, 1, 0), new THREE.Vector3(0, 0, 1)];
const Z_TO_Y = new THREE.Quaternion().setFromAxisAngle(AXES[0], -Math.PI / 2);
const Y_TO_Z = Z_TO_Y.clone().invert();
const bad = message => { throw new Error(message); };
const short = value => String(value ?? '').replace(/[\x00-\x1f]/g, '').slice(0, 150);
const safeInt = n => Number.isSafeInteger(n) && n >= 0;
const pause = () => new Promise(resolve => setTimeout(resolve, 0));

function checkJoints(n) {
  if (!n) bad('文件中没有可识别的骨架关节。请导出包含骨架与动画的文件。');
  if (n > MAX_JOINTS) bad(`骨架有 ${n} 个关节，最多支持 ${MAX_JOINTS} 个；请移除非必要的辅助骨骼。`);
}

// Multiword ROOT/JOINT names are read up to '{', not up to the next space.
// End Sites describe geometrical tips, not animated joints. CHANNELS 0 is legal.
function readBVH(text, clipName) {
  const split = /^\s*MOTION\s*$/im.exec(text);
  if (!split) bad('BVH 缺少 MOTION 段。');
  const words = text.slice(0, split.index).trim().match(/[^\s{}]+|[{}]/g) || [];
  const joints = [], nextWord = () => words[cursor++];
  let cursor = 0, stride = 0;
  function expect(s) { if (nextWord()?.toUpperCase() !== s) bad(`BVH 层级格式错误：需要 ${s}。`); }
  function number() {
    const token = nextWord(), value = Number(token);
    if (!token || !Number.isFinite(value)) bad('BVH 层级包含无效数值。');
    return value;
  }
  function joint(parent) {
    const start = cursor;
    while (cursor < words.length && words[cursor] !== '{') cursor++;
    const name = words.slice(start, cursor).join(' ');
    if (!name || name.length > 512) bad('BVH 关节名称缺少或异常过长。');
    expect('{'); expect('OFFSET');
    const offset = [number(), number(), number()];
    expect('CHANNELS'); const count = number();
    if (!safeInt(count) || count > 6) bad(`BVH 关节「${short(name)}」的通道数无效。`);
    const channels = [], seen = new Set();
    for (let c = 0; c < count; c++) {
      const label = nextWord(), m = /^([xyz])(position|rotation)$/i.exec(label);
      if (!m || seen.has(label.toLowerCase())) bad(`BVH 通道「${short(label)}」不受支持或重复。`);
      seen.add(label.toLowerCase());
      channels.push({axis: 'xyz'.indexOf(m[1].toLowerCase()), rotate: m[2].toLowerCase() === 'rotation', index: stride++});
    }
    const index = joints.length;
    joints.push({parent, name, offset, channels});
    // An identity envelope is not a joint in the exported skeleton. Bound
    // parsing now, then check the exact joint count once children are known.
    if (joints.length > MAX_JOINTS * 2) checkJoints(joints.length);
    while (cursor < words.length) {
      const type = nextWord().toUpperCase();
      if (type === '}') return;
      if (type === 'JOINT') joint(index);
      else if (type === 'END') { expect('SITE'); expect('{'); expect('OFFSET'); number(); number(); number(); expect('}'); }
      else bad(`BVH 关节「${short(name)}」的子层级格式错误。`);
    }
    bad('BVH 层级缺少闭合大括号。');
  }
  expect('HIERARCHY');
  while (cursor < words.length) { expect('ROOT'); joint(-1); }
  const groups = new Set();
  const children = new Uint16Array(joints.length);
  for (const j of joints) if (j.parent >= 0) children[j.parent]++;
  joints.forEach((j,i) => {
    // Blender BVH's __0 is an identity envelope for otherwise independent
    // roots. Its distances to hips/props are NOT bone lengths. Do not infer
    // this from CHANNELS 0 alone: static anatomical roots remain real bones.
    if (j.parent < 0 && j.name === '__0' && children[i] > 1 && !j.channels.length && j.offset.every(v => v === 0)) groups.add(i);
  });
  checkJoints(joints.length - groups.size);
  const motion = text.slice(split.index + split[0].length);
  const header = /^\s*Frames\s*:\s*(\d+)\s+Frame\s+Time\s*:\s*([^\s]+)\s*/i.exec(motion);
  if (!header) bad('BVH 缺少 Frames 或 Frame Time。');
  const frames = Number(header[1]), step = Number(header[2]);
  if (!safeInt(frames) || frames < 2 || !(step > 0) || !Number.isFinite(step)) bad('BVH 至少需要两帧和有效的帧间隔。');
  if (stride === 0) bad('BVH 没有任何动画通道。');
  if (frames * stride > 12_000_000 || frames * stride > motion.length) bad('BVH 源关键帧过多或数据不完整；请截取较短片段后再试。');
  const values = new Float64Array(frames * stride), tokens = /\S+/g;
  tokens.lastIndex = header[0].length;
  let token, n = 0;
  while ((token = tokens.exec(motion))) {
    if (n >= values.length) bad('BVH 动作数据多于所声明的帧数和通道数。');
    const v = Number(token[0]);
    if (!Number.isFinite(v)) bad(`BVH 第 ${Math.floor(n / stride) + 1} 帧有无效通道值。`);
    values[n++] = v;
  }
  if (n !== values.length) bad('BVH 动作数据不完整：帧数与每帧通道数不符。');

  // Some full-translation exporters store the entire local offset again in
  // the position channels. Only recognize this dialect on strong, multi-bone
  // evidence. Standard additive OFFSET remains the default.
  let candidates = 0, coincident = 0;
  for (const j of joints) {
    const pos = j.channels.filter(c => !c.rotate), length = Math.hypot(...j.offset);
    if (j.parent < 0 || pos.length !== 3 || length < 0.001) continue;
    candidates++;
    if (Math.hypot(...pos.map(c => values[c.index] - j.offset[c.axis])) < length * 0.015) coincident++;
  }
  const fullTranslation = candidates >= 6 && coincident / candidates >= 0.90;
  const warnings = fullTranslation ? ['BVH 多个子关节的位置通道已含 OFFSET；按完整局部位移读取，避免重复累加骨长。'] : [];
  if (groups.size) warnings.push('BVH 的 __0 是零位移、无通道的多根容器；保留其变换，不将角色或道具与虚根之间的距离计作骨长。');
  const scene = new THREE.Group(), nodes = [], q = new THREE.Quaternion(), dq = new THREE.Quaternion();
  const times = Float64Array.from({length: frames}, (_, i) => i * step), tracks = [];
  for (const j of joints) {
    const bone = groups.has(nodes.length) ? new THREE.Group() : new THREE.Bone();
    bone.name = `bvh_${nodes.length}`; bone.userData.originalName = j.name;
    bone.position.fromArray(j.offset); (nodes[j.parent] || scene).add(bone); nodes.push(bone);
    const pos = j.channels.filter(c => !c.rotate), rot = j.channels.filter(c => c.rotate);
    const pv = pos.length ? new Float32Array(frames * 3) : null, rv = rot.length ? new Float32Array(frames * 4) : null;
    for (let t = 0; t < frames; t++) {
      const base = t * stride;
      if (pv) {
        pv.set(j.offset, t * 3);
        for (const c of pos) pv[t * 3 + c.axis] = (fullTranslation ? 0 : j.offset[c.axis]) + values[base + c.index];
      }
      if (rv) {
        q.identity();
        for (const c of rot) q.multiply(dq.setFromAxisAngle(AXES[c.axis], values[base + c.index] * Math.PI / 180));
        q.toArray(rv, t * 4);
      }
    }
    if (pv) tracks.push(new THREE.VectorKeyframeTrack(`${bone.name}.position`, times, pv));
    if (rv) tracks.push(new THREE.QuaternionKeyframeTrack(`${bone.name}.quaternion`, times, rv));
  }
  return {scene, animations: [new THREE.AnimationClip(clipName, (frames - 1) * step, tracks)], autoScale: 0.01,
    unitNote: 'BVH 没有长度单位元数据；自动模式按厘米换算为米。', warnings};
}

function localFiles(companions) {
  const files = Array.from(companions || []);
  function resolve(uri) {
    if (typeof uri !== 'string' || !uri || uri.length > 2048) bad('资源路径为空或过长。');
    let path;
    try { path = decodeURIComponent(uri); } catch { bad('资源路径含有无效的转义字符。'); }
    path = path.replace(/\\/g, '/');
    if (/^(?:[a-z][\w+.-]*:|\/)/i.test(path) || /[\x00-\x1f?#]/.test(path) || path.split('/').includes('..')) {
      bad(`只允许选择本地配套文件，不允许网络地址、绝对路径或上级目录引用：「${short(uri)}」。`);
    }
    const pieces = path.split('/').filter(p => p && p !== '.');
    const base = pieces.at(-1), full = pieces.join('/');
    if (!base) bad('资源路径未指定文件名。');
    let matches = files.filter(f => f.webkitRelativePath === full || f.webkitRelativePath?.endsWith('/' + full));
    if (!matches.length) matches = files.filter(f => f.name === base);
    if (!matches.length) bad(`缺少本地配套文件「${short(full)}」。请同时选择主文件和对应的 .bin / 贴图，或导出内嵌资源的 GLB / FBX。`);
    if (matches.length > 1) bad(`配套文件「${short(base)}」重名，无法安全匹配；请改用内嵌资源的 GLB 或明确区分文件名。`);
    if (!matches[0].size || matches[0].size > FILE_LIMIT) bad(`配套文件「${short(base)}」为空或超过 128 MiB。`);
    return matches[0];
  }
  return {resolve};
}

const COMPRESSED = /(?:draco|meshopt|texture_basisu|texture_dds|texture_pvrtc|texture_astc)/i;
const GLTF_EXT = new Set(('KHR_materials_unlit KHR_texture_transform KHR_mesh_quantization KHR_lights_punctual ' +
  'KHR_materials_clearcoat KHR_materials_dispersion KHR_materials_sheen KHR_materials_transmission KHR_materials_volume ' +
  'KHR_materials_ior KHR_materials_emissive_strength KHR_materials_specular KHR_materials_iridescence KHR_materials_anisotropy ' +
  'EXT_materials_bump EXT_texture_webp EXT_texture_avif EXT_mesh_gpu_instancing').split(' '));

function decodeGLTF(buffer, binary) {
  const decoder = new TextDecoder(), view = new DataView(buffer);
  let json, bin;
  if (binary) {
    if (view.byteLength < 20 || view.getUint32(0, true) !== 0x46546c67 || view.getUint32(4, true) !== 2 || view.getUint32(8, true) !== view.byteLength) {
      bad('GLB 文件头无效或未采用 glTF 2.0。');
    }
    for (let off = 12; off < view.byteLength; ) {
      if (off + 8 > view.byteLength) bad('GLB 数据块头损坏。');
      const size = view.getUint32(off, true), type = view.getUint32(off + 4, true);
      off += 8; if (off + size > view.byteLength || size % 4) bad('GLB 数据块长度无效。');
      if (type === 0x4e4f534a && json === undefined && off === 20) json = decoder.decode(new Uint8Array(buffer, off, size));
      else if (type === 0x004e4942 && bin === undefined) bin = new Uint8Array(buffer, off, size);
      else bad('GLB 包含无法处理的额外数据块。');
      off += size;
    }
  } else json = decoder.decode(buffer);
  let doc;
  try { doc = JSON.parse(json); } catch { bad('glTF 的 JSON 描述无效，请检查文件是否完整。'); }
  if (doc?.asset?.version !== '2.0') bad('仅支持 glTF / GLB 2.0。');
  return {doc, bin};
}

function checkGLTF(doc, files) {
  const used = new Set([...(doc.extensionsUsed || []), ...(doc.extensionsRequired || [])]);
  for (const o of [...(doc.bufferViews || []), ...(doc.textures || []), ...(doc.meshes || []).flatMap(m => m.primitives || [])]) {
    for (const e of Object.keys(o.extensions || {})) used.add(e);
  }
  for (const e of used) if (COMPRESSED.test(e)) bad(`当前离线加载器不支持压缩扩展 ${short(e)}，请导出未压缩的 glTF / GLB。`);
  for (const e of doc.extensionsRequired || []) if (!GLTF_EXT.has(e)) bad(`glTF 要求未支持的扩展 ${short(e)}。请导出标准骨架动画。`);
  const images = doc.images || [], buffers = doc.buffers || [];
  for (const b of buffers) {
    if (!safeInt(b.byteLength) || b.byteLength > FILE_LIMIT) bad('glTF 缓冲区过大或 byteLength 无效。');
    if (b.uri !== undefined) {
      if (typeof b.uri !== 'string') bad('glTF 缓冲区 URI 无效。');
      if (/^data:/i.test(b.uri)) {
        if (!/^data:(?:application\/(?:octet-stream|gltf-buffer))?;base64,/i.test(b.uri)) bad('仅支持 Base64 编码的内嵌 glTF 二进制缓冲区。');
      } else if (files.resolve(b.uri).size < b.byteLength) bad(`配套缓冲区「${short(b.uri)}」长度不足。`);
    }
  }
  for (const image of images) {
    if (COMPRESSED.test(image.mimeType || '') || /(?:ktx|dds)/i.test(image.mimeType || '') || /\.(?:ktx2?|dds)(?:$|[?#])/i.test(image.uri || '')) bad('离线加载不支持压缩纹理 KTX / DDS。请导出普通贴图或移除材质。');
    if (image.uri !== undefined) {
      if (typeof image.uri !== 'string') bad('glTF 贴图 URI 无效。');
      if (/^data:/i.test(image.uri)) {
        if (!/^data:image\/(?:png|jpeg|webp|avif);base64,/i.test(image.uri)) bad('未知或不支持的内嵌贴图类型；请使用 PNG / JPEG。');
      } else files.resolve(image.uri);
    } else if (!safeInt(image.bufferView) || !doc.bufferViews?.[image.bufferView]) bad('glTF 贴图缺少可解析的缓冲区引用。');
  }
  // Bound sparse / missing-buffer allocations before Three.js sees them.
  const shape={SCALAR:1,VEC2:2,VEC3:3,VEC4:4,MAT2:4,MAT3:9,MAT4:16}, bytes={5120:1,5121:1,5122:2,5123:2,5125:4,5126:4};
  for (const a of doc.accessors || []) if (!safeInt(a.count) || !Object.hasOwn(shape,a.type) || !Object.hasOwn(bytes,a.componentType) || a.count*shape[a.type]*bytes[a.componentType] > FILE_LIMIT) bad('glTF 访问器类型或长度无效，或数据过大。');
  for (const a of doc.animations || []) for (const ch of a.channels || []) {
    const path=ch.target?.path, sampler=a.samplers?.[ch.sampler];
    if (!['translation','rotation','scale','weights'].includes(path) || ch.target?.extensions?.KHR_animation_pointer) bad('glTF 包含无法可靠解释的动画通道。请烘焙为节点 TRS 轨道。');
    if (!sampler || !['LINEAR','STEP','CUBICSPLINE'].includes(sampler.interpolation ?? 'LINEAR')) bad('glTF 动画采样器缺失或包含不支持的插值类型。');
    const input=doc.accessors?.[sampler.input], output=doc.accessors?.[sampler.output];
    if (!input || input.type!=='SCALAR' || input.componentType!==5126 || !input.count || !output) bad('glTF 动画引用的时间或数值访问器无效。');
    if (path!=='weights' && (output.type!==(path==='rotation'?'VEC4':'VEC3') || output.count!==input.count*(sampler.interpolation==='CUBICSPLINE'?3:1))) bad('glTF 动画的时间键与输出数值形状不匹配。');
  }
  for (const bv of doc.bufferViews || []) if (!buffers[bv.buffer] || !safeInt(bv.byteOffset ?? 0) || !safeInt(bv.byteLength) || (bv.byteOffset ?? 0) + bv.byteLength > buffers[bv.buffer].byteLength) bad('glTF bufferView 超出了本地缓冲区。');
}

async function readGLTF(buffer, binary, files) {
  const {doc, bin} = decodeGLTF(buffer, binary); checkGLTF(doc, files);
  if (!doc.nodes?.length || !doc.animations?.length) bad('glTF 中没有骨架节点或动画片段。');
  for (const n of doc.nodes) {
    for (const [key, width] of [['translation',3],['rotation',4],['scale',3],['matrix',16]]) {
      const v=n[key]; if (v!==undefined && (!Array.isArray(v) || v.length!==width || !v.every(Number.isFinite))) bad(`glTF 节点 ${key} 的形状或数值无效。`);
    }
    if (n.rotation && Math.abs(Math.hypot(...n.rotation)-1)>.02) bad('glTF 节点的静态旋转并非有效单位四元数。');
  }
  const declared = new Set((doc.skins || []).flatMap(s => s.joints || []));
  const parents = new Int32Array(doc.nodes.length).fill(-1);
  for (let i = 0; i < doc.nodes.length; i++) for (const c of doc.nodes[i].children || []) {
    if (!safeInt(c) || c >= parents.length || parents[c] !== -1) bad('glTF 节点层级无效：子节点缺失或有多个父节点。');
    parents[c] = i;
  }
  const roots = Array.from(parents.keys()).filter(i => parents[i] < 0);
  const visited = new Set(), stack = roots.slice();
  while (stack.length) { const i = stack.pop(); if (visited.has(i)) bad('glTF 节点层级存在循环。'); visited.add(i); for (const c of doc.nodes[i].children || []) stack.push(c); }
  if (visited.size !== parents.length) bad('glTF 节点层级存在循环。');
  for (const i of declared) if (!safeInt(i) || !doc.nodes[i]) bad('glTF 皮肤引用了不存在的关节。');
  const selectedScene = doc.scenes?.[doc.scene ?? 0];
  if (doc.scenes?.length && !selectedScene) bad('glTF 默认场景索引无效。');
  const activeRoots = selectedScene?.nodes || roots;
  const active = new Set(), queue = activeRoots.slice();
  while (queue.length) { const n = queue.pop(); if (!doc.nodes[n]) bad('glTF 场景引用了不存在的节点。'); if (active.has(n)) continue; active.add(n); for (const c of doc.nodes[n].children || []) queue.push(c); }
  const bones = new Set([...declared].filter(i => active.has(i)));
  const warnings = [];
  if (!bones.size) {
    // Unskinned transform-only rigs exist. Never mistake one animated prop,
    // a camera or morph target for an articulated character.
    const pure = i => active.has(i) && doc.nodes[i].mesh === undefined && doc.nodes[i].camera === undefined && !doc.nodes[i].extensions?.KHR_lights_punctual;
    const targets = new Set(doc.animations.flatMap(a => (a.channels || []).filter(ch => ['translation', 'rotation', 'scale'].includes(ch.target?.path)).map(ch => ch.target.node)).filter(i => doc.nodes[i] && pure(i)));
    const todo = [...targets];
    while (todo.length) { const n = todo.pop(); if (bones.has(n) || !pure(n)) continue; bones.add(n); for (const c of doc.nodes[n].children || []) todo.push(c); }
    for (const n of targets) for (let p = parents[n]; p >= 0 && pure(p); p = parents[p]) bones.add(p);
    if (bones.size < 2 || ![...bones].some(i => bones.has(parents[i]))) bad('glTF 不含蒙皮关节，也没有可确认的多关节变换层级；不能把单一物体运动当作骨架。');
    warnings.push('glTF 没有蒙皮关节表；按动画指向的变换层级提取关节，请核对骨架角色。');
  }
  checkJoints(bones.size);
  // Project to a transform-only document. No images, meshes, cameras, morphs
  // or optional extension URI can reach the scene loader. Keep every ancestor.
  const allowed = new Set(bones);
  for (const n of bones) for (let p = parents[n]; p >= 0 && !allowed.has(p); p = parents[p]) allowed.add(p);
  const animations = doc.animations.map((a, i) => ({name: a.name || `片段 ${i + 1}`, samplers: a.samplers,
    channels: (a.channels || []).filter(ch => allowed.has(ch.target?.node) && ['translation', 'rotation', 'scale'].includes(ch.target.path))})).filter(a => a.channels.length);
  if (!animations.length) bad('glTF 没有驱动当前场景骨架或其父级的位移、旋转或缩放轨道。');
  const nodes = doc.nodes.map((n, i) => ({name: `node_${i}`, translation: n.translation, rotation: n.rotation, scale: n.scale, matrix: n.matrix, children: (n.children || []).filter(c => allowed.has(c))}));
  const manager = new THREE.LoadingManager(), urls = new Set();
  const blobURL = blob => { const url = URL.createObjectURL(blob); urls.add(url); return url; };
  try {
    const buffers = (doc.buffers || []).map(({uri, byteLength}, i) => {
      if (uri === undefined) {
        if (i !== 0 || !bin || bin.byteLength < byteLength) bad('缺少 GLB 内嵌二进制块；请补全缓冲区。');
        return {byteLength, uri: blobURL(new Blob([bin]))};
      }
      return {byteLength, uri: /^data:/i.test(uri) ? uri : blobURL(files.resolve(uri))};
    });
    const known = new Set(buffers.map(b => b.uri));
    manager.setURLModifier(url => known.has(url) ? url : bad('已阻止未经选择的外部资源请求。'));
    const model = await new GLTFLoader(manager).parseAsync({asset: {version: '2.0'}, scene: 0, scenes: [{nodes: activeRoots.filter(i => allowed.has(i))}],
      nodes, animations, skins: [{joints: [...bones]}], buffers, bufferViews: doc.bufferViews, accessors: doc.accessors}, '');
    model.scene.traverse(n => { const i = model.parser.associations.get(n)?.nodes; if (i !== undefined) n.userData.originalName = doc.nodes[i].name || `关节 ${i + 1}`; });
    return {scene: model.scene, animations: model.animations, autoScale: 1, warnings};
  } finally { for (const url of urls) URL.revokeObjectURL(url); }
}

function readFBX(buffer, files) {
  const manager = new THREE.LoadingManager(), loader = new FBXLoader(manager), warnings = [];
  manager.setURLModifier(() => bad('已阻止 FBX 访问外部资源。请内嵌媒体并烘焙骨骼动画。'));
  let unitScale;
  const labels = new Map();
  loader.prepareTree = tree => {
    const o = tree.Objects;
    if (!o?.Model) bad('FBX 不含模型节点。');
    unitScale = Number(tree.GlobalSettings?.UnitScaleFactor?.value);
    const videos = Object.values(o.Video || {}), textures = Object.values(o.Texture || {});
    const filename = v => v.RelativeFilename || v.Filename || v.FileName;
    const embedded = new Set(videos.filter(v => v.Content?.byteLength || (typeof v.Content === 'string' && v.Content.length)).map(filename));
    for (const n of [...videos, ...textures]) {
      const path = filename(n);
      if (!path) bad('FBX 贴图缺少嵌入内容或可匹配的本地名称。');
      if (!embedded.has(path)) files.resolve(path);
    }
    if (o.CacheFile || o.Cache || o.AnimationCurveNode && Object.values(o.AnimationCurveNode).some(n => /cache/i.test(n.attrName))) bad('FBX 使用了不支持的外部点缓存，请将运动烘焙为骨骼轨道。');
    const layers = new Set(Object.keys(o.AnimationLayer || {}).map(Number));
    const stacks = new Set(Object.keys(o.AnimationStack || {}).map(Number)), count = new Map();
    for (const [from, to] of tree.Connections?.connections || []) if (layers.has(from) && stacks.has(to)) count.set(to, (count.get(to) || 0) + 1);
    if ([...count.values()].some(v => v > 1)) bad('FBX 含有多层叠加动画，离线解析器无法可靠合成；请先烘焙合并图层。');
    // A skinned FBX can have one Cluster for the SAME Model in each mesh.
    // Upstream duplicates the Bone per skin (5 meshes => 5x the joints).
    // Identify joints by model ID and keep the original model transform tree,
    // not mesh-specific bind matrices or invented joints. Distinct models
    // may share a display name; temporary IDs guarantee unambiguous tracks.
    const linked = new Set(), connections = tree.Connections?.connections || [];
    for (const [from, to] of connections) if (o.Model[from] && o.Deformer?.[to]?.attrType === 'Cluster') linked.add(from);
    for (const [id, n] of Object.entries(o.Model)) {
      const bone = linked.has(Number(id)) || ['Root', 'LimbNode'].includes(n.attrType);
      labels.set(Number(id), n.attrName || `节点 ${id}`); n.attrName = `fbx_${id}`; n.attrType = bone ? 'LimbNode' : 'Null';
    }
    const morphs = new Set(Object.keys(o.AnimationCurveNode || {}).filter(k => o.AnimationCurveNode[k].attrName === 'DeformPercent').map(Number));
    if (morphs.size) {
      for (const id of morphs) delete o.AnimationCurveNode[id];
      tree.Connections.connections = connections.filter(([from, to]) => !morphs.has(from) && !morphs.has(to));
    }
    for (const k of ['Texture', 'Video', 'Material', 'Geometry', 'Deformer', 'Pose']) delete o[k];
  };
  const scene = loader.parse(buffer, '');
  scene.traverse(n => { if (labels.has(n.ID)) n.userData.originalName = labels.get(n.ID); });
  const factor = Number(scene.userData.unitScaleFactor ?? unitScale);
  return {scene, animations: scene.animations, autoScale: factor > 0 && Number.isFinite(factor) ? factor / 100 : 0.01,
    unitNote: factor > 0 && Number.isFinite(factor) ? `FBX 自动单位依据 UnitScaleFactor：每文件单位 ${factor} 厘米。` : 'FBX 缺少有效的 UnitScaleFactor；自动模式暂按厘米换算。', warnings};
}

function extractDefinition(source) {
  const {scene, animations} = source;
  const all = [], bones = [];
  scene.traverse(n => { all.push(n); if (n.isBone) bones.push(n); });
  checkJoints(bones.length);
  const relevant = new Set();
  for (const b of bones) for (let n = b; n && !relevant.has(n); n = n.parent) relevant.add(n);
  const nodes = all.filter(n => relevant.has(n)), index = new Map(nodes.map((n, i) => [n, i]));
  const def = nodes.map(n => ({parent: index.get(n.parent) ?? -1, position: n.position.toArray(), quaternion: n.quaternion.toArray(), scale: n.scale.toArray()}));
  const boneIndex = new Map(bones.map((n, i) => [n, i])), joints = bones.map(n => index.get(n));
  const parents = bones.map(b => { for (let n = b.parent; n; n = n.parent) if (boneIndex.has(n)) return boneIndex.get(n); return -1; });
  const names = bones.map((b, i) => String(b.userData.originalName || b.userData.name || b.name || `关节 ${i + 1}`));
  const lookup = new Map();
  for (const n of all) for (const k of new Set([n.uuid, n.name].filter(Boolean))) { if (!lookup.has(k)) lookup.set(k, []); lookup.get(k).push(n); }
  const clips = [];
  for (const c of animations || []) {
    const channels = [], covered = new Set(), unique = new Set(), addresses = new Set(); let keyCount = 0;
    for (const tr of c.tracks) {
      const binding = THREE.PropertyBinding.parseTrackName(tr.name);
      if (!TRS.includes(binding.propertyName)) continue;
      const targets = lookup.get(binding.nodeName) || [];
      if (!targets.some(n => relevant.has(n))) continue;
      if (targets.length !== 1) bad(`轨道「${short(tr.name)}」的关节名称有歧义，请在导出前为同名节点改名。`);
      const n = targets[0], field = binding.propertyName, address = `${index.get(n)}:${field}`;
      if (addresses.has(address)) bad(`同一片段里有多条轨道同时写入「${short(tr.name)}」，请先合并动画层。`);
      addresses.add(address);
      const width = field === 'quaternion' ? 4 : 3, cubic = !!tr.createInterpolant.isInterpolantFactoryMethodGLTFCubicSpline;
      if (tr.getValueSize() !== width * (cubic ? 3 : 1) || !tr.times.length) bad(`轨道「${short(tr.name)}」数据维度错误（FBX 请将三个旋转轴一起烘焙）。`);
      let prev = -Infinity;
      for (const t of tr.times) { if (!Number.isFinite(t) || t < 0 || t < prev) bad('动画关键时刻无效或顺序错误。'); prev = t; }
      if (!tr.values.every(Number.isFinite)) bad('动画关键帧中包含非有限数值。');
      if (field === 'quaternion') for (let a = cubic ? 4 : 0; a < tr.values.length; a += cubic ? 12 : 4) {
        if (Math.abs(Math.hypot(tr.values[a],tr.values[a+1],tr.values[a+2],tr.values[a+3])-1)>.02) bad('动画含有非单位旋转关键帧；请修复源四元数后重试。');
      }
      const sourceTimes = tr.motionBenchSourceTimes || tr.times;
      for (const t of sourceTimes) unique.add(t);
      keyCount += sourceTimes.length; if (boneIndex.has(n)) covered.add(boneIndex.get(n));
      channels.push({track: tr, node: index.get(n), field});
    }
    if (channels.length && c.duration > 0 && Number.isFinite(c.duration)) clips.push({name: String(c.name || `片段 ${clips.length + 1}`), duration: c.duration, channels,
      keyStats: {keyCount, trackCount: channels.length, animatedJoints: covered.size, uniqueTimes: unique.size}});
  }
  if (!clips.length) bad('未找到有时长的骨架动画轨道。静态模型、仅变形目标或仅相机动画不能用作动作样本。');
  const warnings = [...(source.warnings || [])];
  if (nodes.some(n => !boneIndex.has(n) && (n.parent || n.position.lengthSq() || n.quaternion.w !== 1 || n.scale.x !== 1))) {
    warnings.push('已将非骨骼父节点的位移、旋转和缩放纳入正向运动学；局部旋转相对于最近的已导出父关节。');
  }
  return {def, joints, parents, names, clips, autoScale: source.autoScale, unitNote: source.unitNote, warnings};
}

async function sampleClip(model, clip, filename, options) {
  const {fps: targetFps = 30, unit = 'auto', up = 'Y'} = options;
  if (!Number.isFinite(targetFps) || targetFps <= 0) bad('采样帧率必须是大于零的有限数值。');
  if (unit !== 'auto' && !Object.hasOwn(UNITS, unit)) bad('单位须为自动、米、厘米或毫米。');
  if (!['Y', 'Z'].includes(up)) bad('上方向须为 Y 或 Z。');
  const scale = unit === 'auto' ? model.autoScale : UNITS[unit], zUp = up === 'Z';
  const T = Math.max(3, Math.round(clip.duration * targetFps) + 1), J = model.joints.length;
  if (T > MAX_FRAMES || T * J > MAX_POSES) bad(`当前设置将产生 ${T} 帧 × ${J} 关节。上限为 ${MAX_FRAMES} 帧、${MAX_POSES} 个关节采样点；请降低帧率或截取更短片段。`);
  const fps = (T - 1) / clip.duration;
  // Each call owns its rest TRS and interpolants. A concurrent sampler, a
  // different clip, or an exception cannot leave an old property animated.
  const nodes = model.def.map(d => {
    const n = new THREE.Object3D(); n.position.fromArray(d.position); n.quaternion.fromArray(d.quaternion); n.scale.fromArray(d.scale); return n;
  });
  const rots = nodes.map(() => new THREE.Quaternion()), q = new THREE.Quaternion();
  const channels = clip.channels.map(ch => ({target: nodes[ch.node][ch.field], it: ch.track.createInterpolant()}));
  const positions = new Array(T), rotations = new Array(T);
  for (let f = 0; f < T; f++) {
    const t = f === T - 1 ? clip.duration : clip.duration * f / (T - 1);
    for (const ch of channels) ch.target.fromArray(ch.it.evaluate(t));
    for (let k = 0; k < nodes.length; k++) {
      const n = nodes[k], p = model.def[k].parent;
      if (!(n.quaternion.lengthSq() > 1e-20)) bad('动画包含零长度四元数，不能确定关节朝向。');
      n.quaternion.normalize(); n.updateMatrix();
      if (p < 0) { n.matrixWorld.copy(n.matrix); rots[k].copy(n.quaternion); }
      else { n.matrixWorld.multiplyMatrices(nodes[p].matrixWorld, n.matrix); rots[k].multiplyQuaternions(rots[p], n.quaternion).normalize(); }
    }
    const P = [], R = [];
    for (let j = 0; j < J; j++) {
      const k = model.joints[j], p = model.parents[j], e = nodes[k].matrixWorld.elements;
      const xyz = zUp ? [e[12] * scale, e[14] * scale, -e[13] * scale] : [e[12] * scale, e[13] * scale, e[14] * scale];
      if (p < 0) q.copy(rots[k]); else q.copy(rots[model.joints[p]]).invert().multiply(rots[k]);
      if (zUp) q.premultiply(Z_TO_Y).multiply(Y_TO_Z);
      q.normalize(); const xyzw = q.toArray();
      if (!xyz.every(Number.isFinite) || !xyzw.every(Number.isFinite)) bad('正向运动学产生无效数值；请检查骨架变换和动画轨道。');
      // q and -q mean the same rotation. Keep signs continuous for consumers.
      if (f && rotations[f - 1][j].reduce((s, v, a) => s + v * xyzw[a], 0) < 0) for (let a = 0; a < 4; a++) xyzw[a] = -xyzw[a];
      P.push(xyz); R.push(xyzw);
    }
    positions[f] = P; rotations[f] = R;
    if (f && f % 64 === 0) await pause();
  }
  const warnings = model.warnings.slice(); if (unit === 'auto' && model.unitNote) warnings.push(model.unitNote);
  return {name: filename, clip: clip.name, fps, names: model.names.slice(), parents: model.parents.slice(), positions, rotations,
    keyStats: {...clip.keyStats}, warnings, source: {format: filename.split('.').at(-1).toLowerCase(), unit, up, metersPerUnit: scale, requestedFps: targetFps, durationSeconds: clip.duration}};
}

/** Read a local skeletal asset; companions must be Files explicitly chosen by the user. */
export async function loadAsset(file, companions = []) {
  if (!file?.name || typeof file.arrayBuffer !== 'function') bad('请先选择本地动画文件。');
  if (!file.size || file.size > FILE_LIMIT) bad('文件为空或超过 128 MiB；请导出较短的骨架动画。');
  const format = file.name.split('.').at(-1).toLowerCase();
  if (!['bvh', 'fbx', 'gltf', 'glb'].includes(format)) bad('不支持此格式；请选择 BVH、FBX、glTF 或 GLB 骨骼动画。');
  try {
    const files = localFiles(companions), bytes = await file.arrayBuffer();
    const source = format === 'bvh' ? readBVH(new TextDecoder().decode(bytes), file.name.replace(/\.bvh$/i, '')) :
      format === 'fbx' ? readFBX(bytes, files) : await readGLTF(bytes, format === 'glb', files);
    let model = extractDefinition(source);
    const clips = model.clips.map(({name, duration}) => ({name, duration})), filename = file.name;
    return {clips,
      async sample(clipIndex = 0, options = {}) {
        if (!model) bad('动画资源已释放，请重新导入。');
        if (!Number.isInteger(clipIndex) || !model.clips[clipIndex]) bad('所选动画片段不存在。');
        return sampleClip(model, model.clips[clipIndex], filename, options || {});
      },
      dispose() { model = null; }
    };
  } catch (err) {
    if (/[\u3400-\u9fff]/.test(err?.message || '')) throw err;
    throw new Error(`${format.toUpperCase()} 动画解析失败：文件可能损坏、版本不受支持或依赖不完整。${short(err?.message)}`);
  }
}

// ── On-demand skeleton viewport. No avatar, inferred toe point, automatic
// floor correction or fabricated COM. Canvas2D uses the exact same cameras.
const PALETTE = {background: '#121b29', bone: '#88e3e2', joint: '#d8f7fb', com: '#ffad66', contact: '#54e3aa', highlight: '#ff816e', grid: '#293749', major: '#37475a'};
const validPoint = p => p?.length === 3 && p.every(Number.isFinite);
function gridSpacing(n) {
  const power = 10 ** Math.floor(Math.log10(Math.max(n, 1e-9))), k = n / power;
  return (k < 1.5 ? 1 : k < 3 ? 2 : k < 7 ? 5 : 10) * power;
}
function disposeDrawing(obj) {
  if (!obj) return;
  obj.traverse(o => { o.geometry?.dispose(); o.material?.dispose?.(); if (o.isInstancedMesh) o.dispose(); });
  obj.removeFromParent();
}

/** Fixed-frame renderer. Playback and the timeline live in the calling UI.
 *  overlays = {com:T×3, roles:{leftFoot,...}, leftContact:T, rightContact:T, floorY}.
 *  Positions/overlays are already in world metres, Y up. */
export function makeViewer(canvas, onFrame) {
  if (!canvas?.getContext) bad('无法初始化骨架视口：缺少画布。');
  let renderer, ctx;
  try {
    const gl = canvas.getContext('webgl2', {alpha:false, antialias:true, powerPreference:'low-power'});
    if (gl) renderer = new THREE.WebGLRenderer({canvas, context:gl, antialias:true, alpha:false});
  } catch { /* Try software projection. */ }
  if (!renderer) {
    try { ctx = canvas.getContext('2d', {alpha:false}); } catch { /* Surface below. */ }
    if (!ctx) bad('浏览器无法创建 WebGL 或二维画布；骨架暂不可见，仍可查看评分和曲线。');
  }
  const mode = renderer ? 'webgl' : '2d'; canvas.dataset.renderer = mode;
  const scene = new THREE.Scene(), center = new THREE.Vector3(0, .85, 0), span = new THREE.Vector3(.8, 1.7, .5);
  scene.background = new THREE.Color(PALETTE.background);
  const persp = new THREE.PerspectiveCamera(34, 1, .001, 1000), ortho = new THREE.OrthographicCamera(-1, 1, 1, -1, .001, 1000);
  persp.position.set(1.2, 1.1, 3.8); ortho.position.copy(persp.position);
  let camera = persp, controls = new OrbitControls(camera, canvas);
  controls.enableDamping = false; controls.zoomSpeed = .9; controls.rotateSpeed = .75; controls.screenSpacePanning = true;
  let view = 'perspective', data = null, overlays = {}, frame = 0, closed = false;
  let width = 1, height = 1, dpr = 1, body = 1.7, floorY = 0, orthoHalf = 1.2, gridStep = .25, gridLines = [];
  let edges = [], grid = null, figure = null, sticks, dots, comMesh, comLine, comRing, contacts = [];
  let highlightedJoint = -1, highlightMesh;
  const scratch = new THREE.Object3D(), up = new THREE.Vector3(0, 1, 0), a = new THREE.Vector3(), b = new THREE.Vector3(), d = new THREE.Vector3();
  const comAt = () => validPoint(overlays.com?.[frame]) ? overlays.com[frame] : null;
  function activeFoot(limb) {
    const side = limb.startsWith('left') ? 'left' : 'right', hind = limb.endsWith('Foot');
    const byLimb = overlays.contactsByLimb;
    // Side aggregates for a four-legged gait cannot locate an individual paw.
    const active = byLimb ? byLimb[limb]?.[frame] : hind && overlays[side + 'Contact']?.[frame];
    if (active !== true && active !== 1) return null;
    const roles = overlays.roles || data?.roles || {}, P = data?.positions?.[frame];
    const exact = overlays.anchorsByLimb?.[limb]?.[frame];
    if (Number.isInteger(exact) && exact >= 0 && validPoint(P?.[exact])) return P[exact];
    const p = hind && P?.[roles[side+'Toe']] || P?.[roles[limb]];
    return validPoint(p) ? p : null;
  }
  function makeGrid() {
    disposeDrawing(grid); grid = null; gridLines = [];
    // Use a finite floor lattice, centred on rounded WORLD coordinates. Major
    // divisions stay at metric multiples even when the character travels.
    gridStep = gridSpacing(Math.max(body / 7, Math.max(span.x, span.z) / 13));
    const cx = Math.round(center.x / gridStep), cz = Math.round(center.z / gridStep), half = 15;
    const x0 = (cx-half) * gridStep, x1 = (cx+half) * gridStep, z0 = (cz-half)*gridStep, z1 = (cz+half)*gridStep;
    for (let i = -half; i <= half; i++) {
      const x = (cx+i)*gridStep, z = (cz+i)*gridStep;
      gridLines.push([[x,floorY,z0], [x,floorY,z1], (cx+i)%5===0], [[x0,floorY,z],[x1,floorY,z],(cz+i)%5===0]);
    }
    if (!renderer) return;
    const geometry = new THREE.BufferGeometry(), verts = [], colors = [];
    const minor = new THREE.Color(PALETTE.grid).toArray(), major = new THREE.Color(PALETTE.major).toArray();
    for (const [p,q,strong] of gridLines) { verts.push(...p,...q); const c = strong ? major : minor; colors.push(...c,...c); }
    geometry.setAttribute('position', new THREE.Float32BufferAttribute(verts, 3)); geometry.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
    grid = new THREE.LineSegments(geometry, new THREE.LineBasicMaterial({vertexColors:true})); scene.add(grid);
    scene.fog = new THREE.FogExp2(PALETTE.background, .065 / Math.max(body, span.x, span.z, .01));
  }
  function ring(color, opacity) {
    const r = new THREE.Mesh(new THREE.RingGeometry(.86, 1, 40), new THREE.MeshBasicMaterial({color, side:THREE.DoubleSide, transparent:true, opacity, depthWrite:false}));
    r.rotation.x = -Math.PI / 2; return r;
  }
  function makeFigure() {
    disposeDrawing(figure); figure = null; sticks = dots = comMesh = comLine = comRing = highlightMesh = null; contacts = [];
    if (!renderer || !data) return;
    figure = new THREE.Group(); scene.add(figure);
    const inst = (geometry, color, n) => {
      const o = new THREE.InstancedMesh(geometry, new THREE.MeshBasicMaterial({color}), Math.max(1,n));
      o.count = n; o.frustumCulled = false; o.instanceMatrix.setUsage(THREE.DynamicDrawUsage); figure.add(o); return o;
    };
    sticks = inst(new THREE.CylinderGeometry(1,1,1,7), PALETTE.bone, edges.length);
    dots = inst(new THREE.SphereGeometry(1,10,8), PALETTE.joint, data.names.length);
    highlightMesh = new THREE.Mesh(new THREE.SphereGeometry(1,16,10), new THREE.MeshBasicMaterial({color:PALETTE.highlight, depthTest:false}));
    highlightMesh.scale.setScalar(body*.021); highlightMesh.renderOrder=5; figure.add(highlightMesh);
    comMesh = new THREE.Mesh(new THREE.OctahedronGeometry(1), new THREE.MeshBasicMaterial({color: PALETTE.com, depthTest:false}));
    comMesh.renderOrder = 4;
    const leg = new THREE.BufferGeometry(); leg.setAttribute('position', new THREE.BufferAttribute(new Float32Array(6),3));
    comLine = new THREE.Line(leg, new THREE.LineDashedMaterial({color:PALETTE.com, dashSize:body*.018, gapSize:body*.012, transparent:true, opacity:.7, depthTest:false}));
    comLine.frustumCulled = false; comLine.renderOrder = 2; comRing = ring(PALETTE.com,.68);
    figure.add(comMesh,comLine,comRing);
    for (let k=0;k<LIMBS.length;k++) {
      const r = ring(PALETTE.contact,.96), m = new THREE.Mesh(new THREE.SphereGeometry(1,10,8),new THREE.MeshBasicMaterial({color:PALETTE.contact,depthTest:false}));
      m.renderOrder=3; figure.add(r,m); contacts.push([r,m]);
    }
  }
  function updatePose() {
    if (!renderer || !data || !figure) return;
    const P = data.positions[frame], radius = body * .0046, nodeR = body * .010;
    let drawn = 0;
    for (const [i,j] of edges) {
      a.fromArray(P[i]); b.fromArray(P[j]); d.subVectors(b,a); const length = d.length(); if (length < 1e-9) continue;
      scratch.position.copy(a).lerp(b,.5); scratch.quaternion.setFromUnitVectors(up,d.divideScalar(length));
      scratch.scale.set(radius,length,radius); scratch.updateMatrix(); sticks.setMatrixAt(drawn++,scratch.matrix);
    }
    sticks.count=drawn; sticks.instanceMatrix.needsUpdate = true;
    scratch.quaternion.identity(); scratch.scale.setScalar(nodeR);
    for (let j=0;j<P.length;j++) { scratch.position.fromArray(P[j]); scratch.updateMatrix(); dots.setMatrixAt(j,scratch.matrix); }
    dots.instanceMatrix.needsUpdate=true;
    highlightMesh.visible=highlightedJoint>=0; if (highlightMesh.visible) highlightMesh.position.fromArray(P[highlightedJoint]);
    const com=comAt(); comMesh.visible = comLine.visible = comRing.visible = !!com;
    if (com) {
      comMesh.position.fromArray(com); comMesh.scale.setScalar(body*.024);
      const pos = comLine.geometry.attributes.position; pos.setXYZ(0,...com); pos.setXYZ(1,com[0],floorY,com[2]); pos.needsUpdate = true; comLine.computeLineDistances();
      comRing.position.set(com[0],floorY+body*.0009,com[2]); comRing.scale.setScalar(body*.026);
    }
    LIMBS.forEach((limb,k) => {
      const p=activeFoot(limb), [r,m]=contacts[k]; r.visible=m.visible=!!p; if (!p) return;
      r.position.set(p[0],floorY+body*.0015,p[2]); r.scale.setScalar(body*.046); m.position.fromArray(p); m.scale.setScalar(body*.015);
    });
  }
  // Project and clip lines in homogeneous clip space (including the near
  // plane); behind-camera grid lines never become enormous inverted strokes.
  const matrix = new THREE.Matrix4(), va = new THREE.Vector4(), vb = new THREE.Vector4();
  function clipPoint(p,out) { return out.set(p[0],p[1],p[2],1).applyMatrix4(matrix); }
  function project(p) {
    const v=clipPoint(p,va); if (v.w <= 0 || v.z< -v.w || v.z > v.w) return null;
    return [(v.x / v.w + 1)*width/2,(1-v.y / v.w)*height/2,v.z/v.w];
  }
  function projectedLine(p,q) {
    clipPoint(p,va); clipPoint(q,vb); let lo=0,hi=1;
    for (const k of ['x','y','z']) for (const sign of [-1,1]) {
      const f=va.w+sign*va[k], g=vb.w+sign*vb[k]; if (f<0 && g<0) return false;
      if (f<0) lo=Math.max(lo,f/(f-g)); else if (g<0) hi=Math.min(hi,f/(f-g));
    }
    if (lo>hi) return false;
    for (const [n,t] of [[0,lo],[1,hi]]) {
      const w=va.w+(vb.w-va.w)*t; if (w <= 0) return false;
      const x=(1+(va.x+(vb.x-va.x)*t)/w)*width/2,y=(1-(va.y+(vb.y-va.y)*t)/w)*height/2;
      if (n) ctx.lineTo(x,y); else ctx.moveTo(x,y);
    }
    return true;
  }
  function draw2D() {
    ctx.setTransform(dpr,0,0,dpr,0,0); ctx.fillStyle = PALETTE.background; ctx.fillRect(0,0,width,height);
    matrix.multiplyMatrices(camera.projectionMatrix,camera.matrixWorldInverse);
    ctx.lineCap='round';
    for (const strong of [false,true]) {
      ctx.strokeStyle=strong?PALETTE.major:PALETTE.grid; ctx.lineWidth=strong?1:.65; ctx.beginPath();
      for (const [p,q,bold] of gridLines) if (strong===bold) projectedLine(p,q); ctx.stroke();
    }
    if (!data) return;
    const P=data.positions[frame], screen=P.map(project);
    const at=project(center.toArray()), offset=center.clone().addScaledVector(camera.isPerspectiveCamera ? new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld,0) : AXES[0], body*.01);
    // Reference pixel sizes scale with zoom; never drop thin bones below a readable stroke.
    const sidePoint=project(offset.toArray()); const ps=camera.isOrthographicCamera ? body*.01*height*camera.zoom/(2*orthoHalf) : at && sidePoint ? Math.hypot(at[0]-sidePoint[0],at[1]-sidePoint[1]) : 2;
    const point = (p,r,color,diamond=false) => { if (!p) return; ctx.fillStyle=color; ctx.beginPath(); if (diamond) { ctx.moveTo(p[0],p[1]-r);ctx.lineTo(p[0]+r,p[1]);ctx.lineTo(p[0],p[1]+r);ctx.lineTo(p[0]-r,p[1]);ctx.closePath(); } else ctx.arc(p[0],p[1],r,0,2*Math.PI); ctx.fill(); };
    const circle = (p,r,color) => {
      ctx.lineWidth=1.7; ctx.strokeStyle=color; ctx.beginPath(); let prev=[p[0]+r,floorY,p[2]];
      for (let i=1;i<=36;i++) { const angle=i*2*Math.PI/36, next=[p[0]+r*Math.cos(angle),floorY,p[2]+r*Math.sin(angle)]; projectedLine(prev,next); prev=next; } ctx.stroke();
    };
    ctx.strokeStyle=PALETTE.bone; ctx.lineWidth=Math.max(1.3,ps*.95); ctx.beginPath();
    for (const [i,j] of edges) projectedLine(P[i],P[j]); ctx.stroke();
    for (const p of screen) point(p,Math.max(1.7,ps),PALETTE.joint);
    const com=comAt(); if (com) {
      ctx.strokeStyle=PALETTE.com; ctx.lineWidth=1; ctx.setLineDash([3,3]); ctx.beginPath(); projectedLine(com,[com[0],floorY,com[2]]); ctx.stroke(); ctx.setLineDash([]);
      circle(com,body*.026,PALETTE.com); point(project(com),Math.max(3.8,ps*2.4),PALETTE.com,true);
    }
    for (const limb of LIMBS) { const p=activeFoot(limb); if (p) { circle(p,body*.046,PALETTE.contact); point(project(p),Math.max(2.4,ps*1.5),PALETTE.contact); } }
    if (highlightedJoint>=0) point(screen[highlightedJoint],Math.max(3.4,ps*2.1),PALETTE.highlight);
  }
  function render() {
    if (closed) return;
    camera.updateMatrixWorld(); if (renderer) renderer.render(scene,camera); else draw2D();
  }
  function lens() {
    const aspect=width/height;
    persp.aspect=aspect; persp.updateProjectionMatrix();
    ortho.left=-orthoHalf*aspect; ortho.right=orthoHalf*aspect; ortho.top=orthoHalf; ortho.bottom=-orthoHalf; ortho.updateProjectionMatrix();
  }
  function resize() {
    if (closed) return;
    const r=canvas.getBoundingClientRect(); width=Math.max(1,Math.round(r.width||canvas.clientWidth||1)); height=Math.max(1,Math.round(r.height||canvas.clientHeight||1)); dpr=Math.min(globalThis.devicePixelRatio||1,2);
    if (renderer) { renderer.setPixelRatio(dpr); renderer.setSize(width,height,false); }
    else { canvas.width=Math.round(width*dpr); canvas.height=Math.round(height*dpr); }
    lens(); render();
  }
  function resetView(kind) {
    if (!['perspective','front','side','top'].includes(kind)) bad('不支持的视角。');
    view=kind; camera=kind==='perspective'?persp:ortho; controls.object=camera;
    // The orthographic presets stay on their named axis (pan/zoom allowed).
    controls.enableRotate=kind==='perspective'; controls.target.copy(center); camera.zoom=1;
    const aspect=width/height, sideSpan=kind==='side'?span.z:span.x;
    const vert=kind==='top'?span.z:span.y;
    const extent=kind==='perspective'?Math.max(span.y,Math.hypot(span.x,span.z)/aspect,body*.45):Math.max(vert,sideSpan/aspect,body*.32);
    orthoHalf=Math.max(.001,extent*.66);
    const dist=Math.max(orthoHalf/Math.tan(THREE.MathUtils.degToRad(persp.fov/2)),Math.max(span.x,span.z)*.85,body*.9);
    const direction=kind==='front'?[0,0,1]:kind==='side'?[1,0,0]:kind==='top'?[0,1,.000001]:[.43,.26,1];
    camera.position.copy(center).addScaledVector(d.fromArray(direction).normalize(),dist);
    camera.near=Math.max(.00001,body*.0003); camera.far=Math.max(dist+gridStep*80,dist*120,body*50); controls.minDistance=body*.10; controls.maxDistance=camera.far*.65; controls.minZoom=.035; controls.maxZoom=100;
    lens(); controls.update(); render();
  }
  function setData(sample, nextOverlays={}) {
    if (closed) return;
    if (sample && (!sample.positions?.length || !sample.names?.length || sample.names.length!==sample.parents?.length)) bad('骨架预览数据缺失或维度不一致。');
    data=sample || null; overlays=nextOverlays || {}; frame=0; edges=[]; highlightedJoint=-1;
    if (data) {
      const min=[Infinity,Infinity,Infinity], max=[-Infinity,-Infinity,-Infinity];
      let maxBody=0;
      for (const P of data.positions) {
        if (P?.length!==data.names.length) bad('骨架预览的关节数随帧变化。');
        const mn=[Infinity,Infinity,Infinity], mx=[-Infinity,-Infinity,-Infinity];
        for (const p of P) {
          if (!validPoint(p)) bad('骨架预览含无效坐标。');
          for (let k=0;k<3;k++) { mn[k]=Math.min(mn[k],p[k]); mx[k]=Math.max(mx[k],p[k]); }
        }
        for (let k=0;k<3;k++) { min[k]=Math.min(min[k],mn[k]); max[k]=Math.max(max[k],mx[k]); maxBody=Math.max(maxBody,mx[k]-mn[k]); }
      }
      body=Math.max(.001,maxBody);
      floorY=Number.isFinite(overlays.floorY)?overlays.floorY:0;
      for (let j=0;j<data.parents.length;j++) { const p=data.parents[j]; if (Number.isInteger(p) && p>=0 && p<data.names.length && p!==j) edges.push([p,j]); }
      center.set(...min.map((v,k)=>(v+max[k])/2)); span.set(...min.map((v,k)=>max[k]-v));
    } else { body=1.7; center.set(0,.85,0);span.set(.8,1.7,.5); floorY=0; }
    makeGrid(); makeFigure(); updatePose(); resetView(view); if (data) onFrame?.(0);
  }
  function setFrame(i) {
    if (closed || !data) return;
    if (!Number.isFinite(i)) bad('帧号无效。');
    frame=THREE.MathUtils.clamp(Math.round(i),0,data.positions.length-1); updatePose(); render(); onFrame?.(frame);
  }
  const observer=typeof ResizeObserver==='function'?new ResizeObserver(resize):null;
  if (observer) observer.observe(canvas); else globalThis.addEventListener?.('resize',resize);
  controls.addEventListener('change',render); makeGrid(); resize(); resetView(view);
  function setHighlight(name) {
    if (closed) return;
    // A duplicate label is not sufficient evidence to point to one of the nodes.
    const i = data && typeof name==='string' && name !== 'COM' ? data.names.indexOf(name) : -1;
    highlightedJoint = i>=0 && data.names.lastIndexOf(name)===i ? i : -1;
    updatePose(); render();
  }
  return {mode, setData, setFrame, setHighlight, setView(kind) { if (!closed) resetView(kind); }, dispose() {
    if (closed) return; closed=true; observer?.disconnect(); globalThis.removeEventListener?.('resize',resize);
    controls.removeEventListener('change',render); controls.dispose(); disposeDrawing(figure); disposeDrawing(grid); renderer?.dispose();
    data=null; overlays={}; gridLines=[]; edges=[]; contacts=[];
  }};
}
