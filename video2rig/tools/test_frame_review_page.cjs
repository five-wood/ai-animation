/* State regression, no browser packages. The renderer's independent wire/geometry tests are separate. */
'use strict';
const fs=require('node:fs'),vm=require('node:vm'),path=require('node:path'),assert=require('node:assert/strict'),test=require('node:test');
const controller=fs.readFileSync(path.join(__dirname,'../v2r/review_frame_page.js'),'utf8');
const turn=()=>new Promise(r=>setImmediate(r));
function node(){return {children:[],dataset:{},textContent:'',value:'',attrs:{},checked:false,className:'',hidden:false,events:{},classList:{toggle(){}},
 append(...c){this.children.push(...c)},replaceChildren(...c){this.children=c},remove(){this.removed=true},setAttribute(n,v){this.attrs[n]=v},getAttribute(n){return this.attrs[n]},addEventListener(n,f){this.events[n]=f},fire(n){return this.events[n]?.()},getContext(){return{clearRect(){}}}};}
function mount(hash=''){
 const nodes=new Map(); const by=id=>{if(!nodes.has(id))nodes.set(id,node());return nodes.get(id)};
 by('cat').value='changes';by('showPatches').checked=true;by('showLines').checked=true;
 const rows=[[1,3,2,2.,'e000001',3,9,0,3,1,7,0],[3,4,4,1.,'e000002',8,1,0,5,1,8,0]];
 const data={summary:{frame_count:6,native_start:7,fps:24,face_count:10},groups:[{kind:'new',labels:['a','b'],rows,score:2}],bookmark:{frame:3,events:rows.map(e=>e[4]),label:'已核验样例',segments:[[[0,0,0],[1,1,1]]]},visual:{},plates:null};by('data').textContent=JSON.stringify(data);
 const doc={getElementById:by,createElement:node,createDocumentFragment:node};const calls=[];
 let blocked=false,pending=[];const drawer={clear(){},async draw(f,sel,opts){calls.push({f,sel,opts});if(blocked)await new Promise(r=>pending.push(r));let c=sel?(sel.exactSegments?.length??sel.items?.length??1):0;return{count:c,active:c>0,mode:'geometry',kind:'cross'};}};
 vm.runInNewContext(controller,{document:doc,window:{ScanViz:{create:()=>drawer}},location:{hash},URLSearchParams});
 return {by,calls,async set(t){by('frame').value=t;by('frame').fire('input');await turn()},async find(x){by('search').value=x;by('search').fire('input');await turn()},setBlocked(v){blocked=v},drain(){pending.forEach(r=>r());pending=[]}};
}
test('bookmark subset applies only on exact frame, navigation does not use peak',async()=>{
 const x=mount();await turn();assert.equal(x.by('viewer').dataset.frame,'3');assert.equal(x.calls.at(-1).sel.exactSegments.length,1);assert.equal(x.by('viewer').dataset.count,'1');
 await x.set(2);assert.equal(x.calls.at(-1).sel.items.length,1);assert.equal(x.calls.at(-1).sel.exactSegments,undefined);
 x.by('bookmark').onclick();await turn();assert.equal(x.by('viewer').dataset.frame,'3');assert.equal(x.calls.at(-1).sel.exactSegments.length,1);
});
test('single event outside its interval, peak shortcut, no match, all-frame mode',async()=>{
 const x=mount('#frame=3&event=e000001');await turn();assert.equal(x.calls.at(-1).sel.id,'e000001');await x.set(5);assert.equal(x.by('viewer').dataset.state,'empty');assert.equal(x.by('viewer').dataset.frame,'5');
 const frag=x.by('rows').children[0];frag.children[0].children[1].onclick();await turn();assert.equal(x.by('viewer').dataset.frame,'2');assert.equal(x.calls.at(-1).sel.id,'e000001');
 await x.find('qnotmatch');assert.equal(x.by('viewer').dataset.count,'0');assert.equal(x.calls.at(-1).sel,null);
 x.by('reset').onclick();await x.set(3);x.by('allFrame').onclick();await turn();assert.equal(x.calls.at(-1).sel.items.length,2);
});
test('last selection wins across slow asynchronous images/geometry',async()=>{
 const x=mount();await turn();x.setBlocked(true);await x.set(2);x.setBlocked(false);await x.set(4);assert.equal(x.by('viewer').dataset.frame,'4');x.drain();await turn();assert.equal(x.by('viewer').dataset.frame,'4');assert.match(x.by('vizStatus').textContent,/源帧 4/);
});
