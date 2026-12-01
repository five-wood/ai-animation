// Run via python -m motionbench.tests.check_suite_assets (generated, labeled skeletons only).
import {readFile,readdir} from 'node:fs/promises';
import {join} from 'node:path';
import {register} from 'node:module';
import assert from 'node:assert/strict';
const vendor=new URL('../static/vendor/',import.meta.url).href;
register('data:text/javascript,'+encodeURIComponent(`export function resolve(k,ctx,next){if(k==='three')return {url:${JSON.stringify(vendor)}+'three.module.js',shortCircuit:true};if(k.startsWith('three/addons/'))return {url:${JSON.stringify(vendor)}+k.slice(6),shortCircuit:true};return next(k,ctx)}`),import.meta.url);
const {loadAsset}=await import('../static/rig.js');
const folder=process.argv[2], files=(await readdir(folder)).filter(s=>s.endsWith('.bvh')).sort();assert.equal(files.length,5);
for (const filename of files){const key=filename.slice(0,-4), expected=JSON.parse(await readFile(join(folder,key+'.expected.json'),'utf8'));const file=new File([await readFile(join(folder,filename))],filename);const a=await loadAsset(file);const s=await a.sample(0,{unit:'auto',up:'Y',fps:30});a.dispose();assert.deepEqual(s.names,expected.names);assert.deepEqual(s.parents,expected.parents);assert.equal(s.positions.length,expected.positions.length);
 let p=0,q=0;for(let i=0;i<s.positions.length;i++)for(let j=0;j<s.names.length;j++){const x=s.positions[i][j],y=expected.positions[i][j];p=Math.max(p,Math.hypot(...x.map((e,k)=>e-y[k])));const u=s.rotations[i][j],v=expected.rotations[i][j];q=Math.max(q,Math.min(Math.hypot(...u.map((e,k)=>e-v[k])),Math.hypot(...u.map((e,k)=>e+v[k]))));}assert.ok(p<3e-6,`${key}: position ${p}`);assert.ok(q<1e-6,`${key}: quat chord ${q}`);console.log(`${key}: ${s.positions.length} × ${s.names.length}; max world error ${(p*1e6).toFixed(2)} µm; max quat chord ${q.toExponential(2)}`);}
