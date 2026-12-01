// Offline smoke/regression tests, Node 22+; `node motionbench/tests/rig.mjs --fixtures` also
// exercises the three real studio exports if they are present in the workspace.
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {register} from 'node:module';
const vendor = new URL('../static/vendor/', import.meta.url).href;
register('data:text/javascript,' + encodeURIComponent(`export function resolve(k, ctx, next) {
  if (k === 'three') return {url: ${JSON.stringify(vendor)} + 'three.module.js', shortCircuit:true};
  if (k.startsWith('three/addons/')) return {url:${JSON.stringify(vendor)} + k.slice(6), shortCircuit:true};
  return next(k, ctx);
}`), import.meta.url);
if (typeof ProgressEvent === 'undefined') globalThis.ProgressEvent = class { constructor(type, init) { Object.assign(this, {type}, init); } };
const {loadAsset, makeViewer} = await import('../static/rig.js');
const near = (a, b, tol = 1e-5) => { assert.equal(a.length, b.length); for (let i=0; i<a.length; i++) assert.ok(Math.abs(a[i] - b[i]) < tol, `${a} ≠ ${b}`); };
const bv = `HIERARCHY
ROOT World Root { OFFSET 0 0 0 CHANNELS 0
 JOINT L Hip { OFFSET 10 0 0 CHANNELS 3 Zrotation Xrotation Yrotation
  JOINT L Knee { OFFSET 0 20 0 CHANNELS 0 End Site { OFFSET 0 10 0 } } } }
MOTION
Frames: 3
Frame Time: 0.24
0 0 0
45 0 0
90 0 0
`;
const asset = await loadAsset(new File([bv], 'lift.bvh'));
const s = await asset.sample(0, {fps: 5, unit: 'auto', up: 'Y'});
assert.deepEqual(s.names, ['World Root', 'L Hip', 'L Knee']); assert.deepEqual(s.parents, [-1, 0, 1]);
assert.equal(s.positions.length, 3); assert.equal(s.fps, 2 / 0.48); near(s.positions[0][2], [.1, .2, 0]); near(s.positions.at(-1)[2], [-.1, 0, 0]);
assert.deepEqual(s.keyStats, {keyCount:3, trackCount:1, animatedJoints:1, uniqueTimes:3});
assert.deepEqual(s.source, {format:'bvh', unit:'auto', up:'Y', metersPerUnit:.01, requestedFps:5, durationSeconds:.48});
const z = await asset.sample(0, {fps:5, unit:'mm', up:'Z'}); near(z.positions[0][2], [.01, 0, -.02]); near(z.rotations.at(-1)[1], [0, Math.SQRT1_2, 0, Math.SQRT1_2]);
await assert.rejects(asset.sample(0, {fps: 4000}), /上限/); asset.dispose(); await assert.rejects(asset.sample(0), /释放/);
await assert.rejects(loadAsset(new File([bv.replace('90 0 0', '90 0')], 'bad.bvh')), /不完整/);

// Blender's exact multicore envelope is metadata, not a bone to either
// independently translated root. Keep a named static or single-child root.
const forest=`HIERARCHY
ROOT __0 { OFFSET 0 0 0 CHANNELS 0
 JOINT Hips { OFFSET 2 0 0 CHANNELS 1 Xposition
  JOINT Chest { OFFSET 0 30 0 CHANNELS 0 } }
 JOINT Prop { OFFSET 10 0 0 CHANNELS 1 Xposition } }
MOTION
Frames: 3
Frame Time: 0.5
0 0\n2 100\n4 200\n`;
async function fromBVH(text) { const a=await loadAsset(new File([text],'offset.bvh')); try {return await a.sample(0,{fps:2});} finally {a.dispose();} }
const grouped=await fromBVH(forest); assert.deepEqual(grouped.names,['Hips','Chest','Prop']); assert.deepEqual(grouped.parents,[-1,0,-1]);
near(grouped.positions.at(-1)[0],[.06,0,0]); near(grouped.positions.at(-1)[2],[2.1,0,0]);
assert.deepEqual((await fromBVH(forest.replace('ROOT __0','ROOT Pelvis'))).parents,[-1,0,1,0]);
assert.equal((await fromBVH(bv.replace('World Root','__0'))).names[0],'__0');
// Standard BVH: add the nonzero root OFFSET to its delta channel. Complete
// local-translation dialect: a root's XYZ already include its OFFSET, too.
const additive=`HIERARCHY\nROOT Pelvis { OFFSET 10 0 0 CHANNELS 1 Xposition JOINT Tip { OFFSET 0 20 0 CHANNELS 0 } }\nMOTION\nFrames: 2\nFrame Time: 1\n0\n3\n`;
const added=await fromBVH(additive); near(added.positions[0][0],[.10,0,0]); near(added.positions.at(-1)[0],[.13,0,0]);
const childDefs=Array.from({length:6},(_,i)=>`JOINT J${i} { OFFSET 0 10 0 CHANNELS 3 Xposition Yposition Zposition }`).join('\n');
const allTranslations=`HIERARCHY\nROOT Pelvis { OFFSET 10 0 0 CHANNELS 3 Xposition Yposition Zposition\n${childDefs}\n}\nMOTION\nFrames: 2\nFrame Time: 1\n10 0 0 ${'0 10 0 '.repeat(6)}\n13 0 0 ${'0 10 0 '.repeat(6)}\n`;
const absolute=await fromBVH(allTranslations); near(absolute.positions[0][0],[.10,0,0]); near(absolute.positions.at(-1)[1],[.13,.10,0]);

// Two clips animate different properties of a non-bone parent nested between
// declared joints. Only explicitly provided .bin files may resolve.
const data = new Float32Array([0, 1.25,  0, 0, 0, 1, 0, 0, 1, 0,  1, 2, 0, 3, 2, 0]);
const bin = new File([data], 'keys.bin');
const doc = {asset:{version:'2.0'}, scene:0, scenes:[{nodes:[0]}],
  nodes:[{name:'Armature', children:[1], scale:[.5, .5, .5]}, {name:'Hip', children:[2]}, {name:'pivot', translation:[1, 2, 0], children:[3]}, {name:'Hand', translation:[1,0,0]}],
  skins:[{joints:[1,3]}], buffers:[{uri:'assets/keys.bin', byteLength:data.byteLength}],
  bufferViews:[{buffer:0,byteOffset:0,byteLength:8},{buffer:0,byteOffset:8,byteLength:32},{buffer:0,byteOffset:40,byteLength:24}],
  accessors:[{bufferView:0,componentType:5126,count:2,type:'SCALAR'}, {bufferView:1,componentType:5126,count:2,type:'VEC4'}, {bufferView:2,componentType:5126,count:2,type:'VEC3'}],
  animations:[{name:'Rotate helper',samplers:[{input:0,output:1}],channels:[{sampler:0,target:{node:2,path:'rotation'}}]},
    {name:'Move helper',samplers:[{input:0,output:2}],channels:[{sampler:0,target:{node:2,path:'translation'}}]}]};
const gltf = d => new File([JSON.stringify(d)], 'helper.gltf');
let opened = await loadAsset(gltf(doc), [bin]);
assert.deepEqual(opened.clips.map(c => c.name), ['Rotate helper', 'Move helper']);
const [rot, move] = await Promise.all([opened.sample(0, {fps: 100}), opened.sample(1, {fps: 100})]);
assert.deepEqual(rot.parents, [-1, 0]); near(rot.positions.at(-1)[1], [0,1,0]); near(move.positions.at(-1)[1],[2,1,0]);
near(rot.rotations.at(-1)[1],[0,0,1,0]); near(move.rotations.at(-1)[1],[0,0,0,1]);
assert.deepEqual(rot, await opened.sample(0,{fps:100}));
const savedFetch = globalThis.fetch; globalThis.fetch = () => { throw Error('UNEXPECTED NETWORK'); };
try {
  await assert.rejects(loadAsset(gltf(doc)), /缺少本地配套文件/);
  for (const uri of ['https://example.invalid/x.bin', '//example.invalid/x', '../escape.bin', '%2e%2e/escape.bin', 'blob:not-a-selected-file']) {
    const d = structuredClone(doc); d.buffers[0].uri = uri; await assert.rejects(loadAsset(gltf(d), [bin]), /只允许/);
  }
  const d = structuredClone(doc); d.extensionsRequired=['KHR_draco_mesh_compression']; await assert.rejects(loadAsset(gltf(d),[bin]), /压缩扩展/);
} finally { globalThis.fetch = savedFetch; }
opened.dispose();

// The bundled FBX loader must retain the native end time and the winding of
// a sparse, unrolled spin; synthetic quaternion subdivisions are not native keys.
const curveDef=(id,final)=>`\tAnimationCurve: ${id}, "AnimCurve::", "" {\n\t\tKeyTime: *2 {\n\t\t\ta: 0,46186158000\n\t\t}\n\t\tKeyValueFloat: *2 {\n\t\t\ta: 0,${final}\n\t\t}\n\t}`;
const fbx=`;${';'.repeat(256)}\nFBXHeaderExtension: {\n\tFBXVersion: 7400\n}\nGlobalSettings: {\n\tProperties70: {\n\t\tP: "UnitScaleFactor", "double", "Number", "",100\n\t}\n}\nObjects: {\n\tModel: 1, "Model::Hips", "LimbNode" {\n\t}\n\tModel: 2, "Model::Wrist", "LimbNode" {\n\t\tProperties70: {\n\t\t\tP: "Lcl Translation", "Lcl Translation", "", "A",1,0,0\n\t\t}\n\t}\n\tAnimationStack: 3, "AnimStack::spin", "" {\n\t}\n\tAnimationLayer: 4, "AnimLayer::base", "" {\n\t}\n\tAnimationCurveNode: 5, "AnimCurveNode::R", "" {\n\t}\n${curveDef(6,0)}\n${curveDef(7,0)}\n${curveDef(8,360)}\n}\nConnections: {\n\tC: "OO",1,0\n\tC: "OO",2,1\n\tC: "OO",4,3\n\tC: "OO",5,4\n\tC: "OP",5,1,"Lcl Rotation"\n\tC: "OP",6,5,"d|X"\n\tC: "OP",7,5,"d|Y"\n\tC: "OP",8,5,"d|Z"\n}\n`;
const spinner=await loadAsset(new File([fbx],'spin.fbx')); const spin=await spinner.sample(0,{fps:4});
assert.equal(spinner.clips[0].duration,1); near(spin.positions[0][1],[1,0,0]); near(spin.positions[1][1],[0,1,0]); near(spin.positions.at(-1)[1],[1,0,0]);
assert.deepEqual(spin.keyStats,{keyCount:2,trackCount:1,animatedJoints:1,uniqueTimes:2}); assert.equal(spin.source.metersPerUnit,1); spinner.dispose();

// No separate browser process: simulate a surface without WebGL and verify
// the software projection uses the same cameras, per-limb anchors and overlays.
const calls=[];
const ctx=new Proxy({}, {get(o,k) { if (typeof o[k]!=='undefined') return o[k]; return (...args)=>{ if(k==='fill') calls.push(o.fillStyle); }; }});
class DrawSurface extends EventTarget {
  style={}; dataset={}; clientWidth=640; clientHeight=330;
  getContext(kind) {return kind==='2d'?ctx:null;} getRootNode(){return this;}
  getBoundingClientRect() {return {width:this.clientWidth,height:this.clientHeight};}
}
const frames=[], viewer=makeViewer(new DrawSurface(),f=>frames.push(f)); assert.equal(viewer.mode,'2d');
const over={com:[[0,.1,0],[0,.1,0],[0,.1,0]],floorY:0,leftContact:[true,true,true], contactsByLimb:{leftHand:[true,false,true]}, anchorsByLimb:{leftHand:[2,-1,2]}, roles:{leftHand:2}};
viewer.setData(s,over); viewer.setView('side'); viewer.setView('top'); viewer.setView('front'); viewer.setView('perspective');
calls.length=0;viewer.setFrame(1);assert.ok(!calls.includes('#54e3aa')); assert.ok(calls.includes('#ffad66'));
calls.length=0;viewer.setFrame(100);assert.ok(calls.includes('#54e3aa'));assert.deepEqual(frames,[0,1,2]);
for (const [name,visible] of [['L Knee',true],['unknown',false],['COM',false],[null,false]]) {calls.length=0;viewer.setHighlight(name);assert.equal(calls.includes('#ff816e'),visible);}
viewer.setData(null); viewer.dispose(); viewer.dispose();
console.log('PASS local resources, limits, full FK, source provenance, axes/units, exact endpoints, FBX spin/key stats, clip isolation, BVH root grammar, four-view Canvas2D and contact anchors');

if (process.argv.includes('--fixtures')) {
  for (const ext of ['bvh','glb','fbx']) {
    const name=`ladingwu_temporal.${ext}`, bytes = await readFile(new URL('../../work/studio-dev/fixture/out/ladingwu_temporal/'+name, import.meta.url));
    const a = await loadAsset(new File([bytes],name)), v = await a.sample(0,{fps:24});
    assert.equal(v.names.length,176); assert.equal(v.parents.filter(p => p === -1).length,3); assert.ok(!v.names.includes('__0')); assert.ok(v.positions.length >= 190 && v.positions.length <= 200);
    assert.ok(v.positions.flat(2).every(Number.isFinite)); assert.ok(v.rotations.flat(2).every(Number.isFinite));
    const bounds = v.positions[0].reduce((b,p) => [Math.min(b[0],p[1]), Math.max(b[1],p[1])],[Infinity,-Infinity]);
    console.log(`${ext}: ${v.positions.length} frames × ${v.names.length} joints; ${v.fps.toFixed(5)} fps; initial Y range ${bounds.map(n=>n.toFixed(3)).join('…')} m; ${JSON.stringify(v.keyStats)}; ${v.warnings.join(' ')}`); a.dispose();
  }
}
