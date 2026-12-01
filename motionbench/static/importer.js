import {$,api,arr,btn,elem,finite,fmt,icon,jsonBody,message,notify,openDialog,option,rigModule,say,str} from './ui.js';
import {contactSettings,reportSpans,rescoreRun} from './contact-data.js';
const format=/\.(?:bvh|fbx|glb|gltf)$/i;
function slot(){return {seq:0,file:null,companions:[],asset:null,pending:false,failed:false};}
export function importer(getRun,acceptRun,pause){
  const dialog=$('import-dialog'), form=$('import-form'), slots={main:slot(),ref:slot()};let source=null,reused=null,existingRef=null,running=false;
  function error(text){const n=$('import-error');n.textContent=text;n.hidden=!text;if(text)n.scrollIntoView({block:'nearest'});}
  function cleanup(key){const s=slots[key];s.seq++;s.asset?.dispose();s.asset=null;s.file=null;s.companions=[];s.pending=false;s.failed=false;}
  function clearFiles(key){cleanup(key);$(key+'-files').value='';$(key+'-clip').replaceChildren(option('',key==='main'?'未选择资产':'未选择参考'));$(key+'-clip').disabled=true;}
  function state(){const a=slots.main,b=slots.ref,loading=a.pending||b.pending,valid=!!(reused||a.asset)&&!a.failed&&!b.failed&&!loading;
    $('run-evaluation').disabled=running||!valid;
    $('main-pick').disabled=running;$('ref-pick').disabled=running;$('ref-clear').disabled=running;
    dialog.querySelectorAll('[data-close]').forEach(e=>{e.disabled=running;});
    for(const key of ['unit','up','fps'])$(key).disabled=running||!!reused;
    for(const key of ['ref-unit','ref-up'])$(key).disabled=running||!!existingRef||!b.file;
    for(const key of ['category','style','floor','loop','gravity'])$(key).disabled=running;
    $('setup-contact-mode').disabled=running||!source||!reportSpans(source).length;
    $('main-clip').disabled=running||!a.asset;$('ref-clip').disabled=running||!b.asset;
    if(!running)say('import-status',loading?'正在读取文件…':a.failed||b.failed?'请检查文件或依赖后重试':'运行后将保存至历史记录');
    $('ref-clear').hidden=!existingRef&&!b.file&&!b.failed;
    $('main-file-line').querySelectorAll('button').forEach(e=>{e.disabled=running||a.pending;});
  }
  const companions={};for(const key of ['main','ref']){const input=elem('input');input.type='file';input.multiple=true;input.hidden=true;dialog.append(input);companions[key]=input;input.addEventListener('change',()=>{const add=Array.from(input.files||[]);input.value='';if(add.length&&slots[key].file){const merged=new Map(slots[key].companions.map(f=>[f.webkitRelativePath||f.name,f]));for(const f of add)merged.set(f.webkitRelativePath||f.name,f);parse(key,slots[key].file,[...merged.values()]);}});}
  function fileLabel(key){const s=slots[key];const extra=s.companions.length?` · ${s.companions.length} 个依赖文件`:'';const label=s.file?`${s.file.name}${extra}`:'';
    if(key==='main'){const line=$('main-file-line');line.replaceChildren();line.hidden=!s.file;if(s.file){line.append(elem('span','',label));line.append(btn('text-button','补充依赖',()=>companions.main.click()));}}
    else{const box=$('ref-file-name');box.replaceChildren();box.append(document.createTextNode(label||(existingRef?`${str(existingRef.name,'参考')} · 已采样`:'未添加参考')));if(s.file)box.append(btn('text-button','补充依赖',()=>{if(!running)companions.ref.click();}));}
  }
  async function parse(key,file,extras){if(running)return;const s=slots[key];cleanup(key);const ticket=s.seq;s.file=file;s.companions=extras;s.pending=true;if(key==='ref')existingRef=null;fileLabel(key);error('');const select=$(key+'-clip');select.replaceChildren(option('','正在读取片段…'));state();
    try {const rig=await rigModule(),a=await rig.loadAsset(file,extras);if(ticket!==s.seq||!dialog.open){a.dispose();return;}s.asset=a;if(!arr(a.clips).length)throw new Error('未找到可采样的动画片段。');select.replaceChildren(...a.clips.map((c,i)=>option(i,`${str(c.name,`片段 ${i+1}`)}${finite(c.duration)?` · ${fmt(c.duration,2)} s`:''}`)));select.value='0';}
    catch(err){if(ticket!==s.seq)return;s.asset?.dispose();s.asset=null;s.failed=true;select.replaceChildren(option('','解析失败'));error(`${key==='main'?'动作':'参考'}文件：${message(err)}`);}
    finally{if(ticket===s.seq){s.pending=false;state();}}
  }
  function pick(key,files){if(running||!files?.length)return;const all=Array.from(files),primary=all.filter(f=>format.test(f.name));if(primary.length!==1){clearFiles(key);slots[key].failed=true;if(key==='ref')existingRef=null;fileLabel(key);state();error(primary.length?'请为一次评测选择一个主动作文件。参考动作请在「同步参考动作」中另行添加。':'请选择 BVH、FBX、GLB 或 glTF 主文件；.bin 或贴图不能单独采样。');return;}parse(key,primary[0],all.filter(f=>f!==primary[0]));}
  for(const key of ['main','ref']){const p=$(key+'-pick'),f=$(key+'-files');p.addEventListener('click',()=>f.click());f.addEventListener('change',()=>{pick(key,f.files);f.value='';});for(const event of ['dragenter','dragover'])p.addEventListener(event,e=>{e.preventDefault();if(!running)p.classList.add('dragover');});for(const event of ['drop','dragleave'])p.addEventListener(event,e=>{e.preventDefault();p.classList.remove('dragover');if(event==='drop')pick(key,e.dataTransfer?.files);});}
  $('ref-clear').addEventListener('click',()=>{if(running)return;clearFiles('ref');existingRef=null;fileLabel('ref');error('');state();});
  function setupNote(){const mode=$('setup-contact-mode').value;
    say('setup-contact-note',!source?'新导入的动作只按自动模式评测，不沿用其他样本的标签。运行后可在报告中逐帧标注。':mode==='annotated'?'沿用这份报告已保存的区间与锚点，不采用编辑器未提交的草稿；可切回自动模式。':'使用自动推断，不向新报告提交任何人工区间。原报告不变。');
  }
  $('setup-contact-mode').addEventListener('change',setupNote);
  function open(useCurrent=false){if(dialog.open)return;pause();form.reset();error('');clearFiles('main');clearFiles('ref');source=useCurrent?getRun():null;reused=source?.sample||null;existingRef=source?.reference||null;const settings=source?.settings||{};
    const modes=$('setup-contact-mode'),n=reportSpans(source).length;modes.replaceChildren(option('auto','自动推断'));if(n)modes.append(option('annotated',`沿用已保存标注（${n} 段）`));modes.value=n?'annotated':'auto';setupNote();
    $('primary-slot').hidden=!!reused;$('reuse-sample').hidden=!reused;say('import-title',reused?'调整评测设置':'导入并评测');$('reference-settings').open=!!existingRef;
    if(reused){say('reuse-label',`${reused.name} · ${reused.clip}`);$('main-clip').replaceChildren(option('0',str(reused.clip,'已采样片段')));const f=$('fps');f.querySelector('[data-custom]')?.remove();const rounded=String(Number(reused.fps.toFixed(4)));if(![...f.options].some(o=>o.value===rounded)){const extra=option(rounded,rounded);extra.dataset.custom='1';f.append(extra);}f.value=rounded;}
    else {$('fps').querySelector('[data-custom]')?.remove();$('fps').value='30';}
    if(existingRef)$('ref-clip').replaceChildren(option('0',str(existingRef.clip,'已采样参考')));
    $('category').value=settings.category||'general';$('style').value=settings.style||'natural';$('loop').checked=!!settings.loop;$('gravity').value=finite(settings.gravity)?settings.gravity:9.81;$('floor').value=finite(settings.floorY)?settings.floorY:'';
    fileLabel('main');fileLabel('ref');state();openDialog('import-dialog');dialog.querySelector('.dialog-body').scrollTop=0;
  }
  form.addEventListener('submit',async e=>{e.preventDefault();if(running||$('run-evaluation').disabled||!form.reportValidity())return;error('');running=true;state();const oldMain=slots.main,oldRef=slots.ref,rate=reused?.fps||Number($('fps').value);
    try {say('import-status','正在采样动作…');const sample=reused||await oldMain.asset.sample(Number($('main-clip').value),{unit:$('unit').value,up:$('up').value,fps:rate});say('import-status',oldRef.asset?'正在采样参考…':'正在汇总指标…');const reference=existingRef||(oldRef.asset?await oldRef.asset.sample(Number($('ref-clip').value),{unit:$('ref-unit').value,up:$('ref-up').value,fps:rate}):null);
      const contact=source?contactSettings(source,$('setup-contact-mode').value,reportSpans(source)):{contactMode:'auto',contactSpans:[]};
      const settings={...contact,category:$('category').value,style:$('style').value,gravity:Number($('gravity').value),floorY:$('floor').value===''?null:Number($('floor').value),loop:$('loop').checked};say('import-status','正在评测并保存…');
      const result=source?await rescoreRun(source,settings,reference):await api('/api/evaluate',jsonBody({sample,settings,...(reference?{reference}:{})}));
      await acceptRun({...result,sample,settings:result.settings??result.report?.input?.settings??settings,reference});running=false;dialog.close();notify('评测已完成，报告已保存。');
    }catch(err){error(message(err));}finally{running=false;state();}
  });
  dialog.addEventListener('cancel',e=>{if(running)e.preventDefault();});dialog.addEventListener('close',()=>{clearFiles('main');clearFiles('ref');existingRef=null;reused=null;source=null;});
  document.querySelectorAll('[data-import]').forEach(b=>b.addEventListener('click',()=>open(false)));$('edit-settings').addEventListener('click',()=>open(true));return {open};
}
