"""EVALUATOR ONLY, run inside Blender: -- make NEW.blend | anonymize INPUT.blend NEW.blend MAP.json.
Produces a separate diagnostic fixture or a genuinely renamed asset, never a scanner input hint/whitelist.
"""
from pathlib import Path
import hashlib
import json
import sys
import bpy
import numpy as np


def fresh(p):
    p=Path(p).absolute()
    if p.exists() or p.is_symlink():raise FileExistsError(p)
    p.parent.mkdir(parents=True,exist_ok=True);return p


def make(output):
    dst=fresh(output);bpy.ops.wm.read_factory_settings(use_empty=True)
    sc=bpy.context.scene;sc.frame_start=1;sc.frame_end=5;sc.render.fps=24
    arm=bpy.data.objects.new('source_rig',bpy.data.armatures.new('structure'));sc.collection.objects.link(arm)
    bpy.context.view_layer.objects.active=arm;arm.select_set(True);bpy.ops.object.mode_set(mode='EDIT')
    # 6 independently bound appendages, a two-joint long chain, not a person rig.
    centers=[(0,0,.78),(.70,.06,.78),(-.74,0,.73),(.68,-.68,.72),(-.68,-.68,.72),(.68,.68,.72),(-.68,.68,.72),(0,1.23,.7),(0,1.8,.71)]
    names=[f'k{37+i*11:03}' for i in range(len(centers))]
    for i,(x,y,z) in enumerate(centers):
        b=arm.data.edit_bones.new(names[i]);b.head=(x,y,z);b.tail=(x,y+.18,z);b.roll=0.
        if i:b.parent=arm.data.edit_bones[names[7 if i==8 else 0]]
    bpy.ops.object.mode_set(mode='OBJECT')
    faces=[(0,2,1),(0,3,2),(4,5,6),(4,6,7),(0,1,5),(0,5,4),(3,7,6),(3,6,2),(0,4,7),(0,7,3),(1,2,6),(1,6,5)]
    def mesh(label,weights,verts,fs):
        me=bpy.data.meshes.new(label+'_data');me.from_pydata(verts,[],fs);me.update()
        obj=bpy.data.objects.new(label,me);sc.collection.objects.link(obj);obj.parent=arm
        g=obj.vertex_groups.new(name=weights);g.add(list(range(len(verts))),1.,'REPLACE');mod=obj.modifiers.new('skin','ARMATURE');mod.object=arm
    for i,c in enumerate(centers):
        dims=(.38,.34,.34) if i==0 else ((.07,.29,.06) if i>=7 else (.10,.09,.065))
        corners=np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]])
        mesh('part_'+str(i),names[i],(c+corners*np.array(dims)).tolist(),faces)
    # Permanent bind-layer crossing; must not appear as a newly introduced event.
    mesh('layer_a',names[0],[(2,0,0),(3,0,0),(2,1,0)],[(0,1,2)])
    mesh('layer_b',names[0],[(2.25,.14,-.3),(2.25,.14,.3),(2.25,.59,0)],[(0,1,2)])
    # Touch only at t=3 (native 4): outer x=.38, subject's left x=.38.
    poses=[0.,-.34,-.58,-.22,0.]
    for f,dx in enumerate(poses,1):
        pb=arm.pose.bones[names[1]];pb.location=(dx,0.,0.);pb.keyframe_insert('location',frame=f)
    for fc in arm.animation_data.action.fcurves:
        for k in fc.keyframe_points:k.interpolation='LINEAR'
    sc.frame_set(1);bpy.ops.wm.save_as_mainfile(filepath=str(dst),copy=True)


def _geometry(sc,objs):
    hashes=[]
    for t in range(sc.frame_start,sc.frame_end+1):
        sc.frame_set(t);dg=bpy.context.evaluated_depsgraph_get();h=hashlib.sha256()
        for obj in objs:
            ev=obj.evaluated_get(dg);me=ev.data;p=np.empty(len(me.vertices)*3,np.float32);me.vertices.foreach_get('co',p)
            h.update(np.asarray(ev.matrix_world,dtype='<f8').tobytes());h.update(p.astype('<f4',copy=False).tobytes())
        hashes.append(h.hexdigest())
    return hashes


def anonymize(src,dest,mapp):
    src=Path(src).resolve(strict=True);dst=fresh(dest);mp=fresh(mapp)
    if dst==mp or dst.suffix.lower()!='.blend':raise ValueError('Distinct new .blend and map paths required')
    bpy.ops.wm.open_mainfile(filepath=str(src),load_ui=False,use_scripts=False);sc=bpy.context.scene
    arms=[o for o in sc.objects if o.type=='ARMATURE'];assert len(arms)==1;arm=arms[0];objs=[o for o in sc.objects if o.type=='MESH'];saved=sc.frame_current
    before=_geometry(sc,objs); bone_objs=list(arm.data.bones); old_bones=[b.name for b in bone_objs]
    alias=lambda k,i:'x'+hashlib.sha256(f'opaque-7|{k}|{i}'.encode()).hexdigest()[:17]
    bm={name:alias('joint',i) for i,name in enumerate(old_bones)};mm={o.name:alias('mesh',i) for i,o in enumerate(objs)}
    old_groups=[[g.name for g in o.vertex_groups] for o in objs]
    for b,old in zip(bone_objs,old_bones):b.name=bm[old]
    for i,(obj,gnames) in enumerate(zip(objs,old_groups)):
        for j,n in enumerate(gnames):obj.vertex_groups[j].name=bm[n] if n in bm else alias('group'+str(i),j)
        obj.name=mm[obj.name];obj.data.name=alias('data',i)
    arm.name=alias('armature',1);arm.data.name=alias('armature',2)
    for i,act in enumerate(bpy.data.actions):
        act.name=alias('take',i)
        for curve in act.fcurves:
            # RNA normally performs this update; explicitly repair older formats if needed.
            s=curve.data_path
            for old,new in bm.items():
                key='pose.bones["'+bpy.utils.escape_identifier(old)+'"]'
                if key in s:s=s.replace(key,'pose.bones["'+new+'"]')
            if s!=curve.data_path:curve.data_path=s
    after=_geometry(sc,objs)
    if before!=after:raise ValueError('Renaming changed evaluated geometry; invalid equivalence trial')
    sc.frame_set(saved);bpy.ops.wm.save_as_mainfile(filepath=str(dst),copy=True,relative_remap=False)
    with mp.open('x',encoding='utf8') as f:json.dump({'role':'grader_only','meshes':mm,'bones':bm,'geometry_exact_all_native_samples':True,'samples_checked':len(before),'fingerprinted_state':'per object native evaluated vertices + world matrix, source order',
            'geometry_series_digest':hashlib.sha256(''.join(before).encode()).hexdigest()},f,indent=2)

if __name__=='__main__':
    op,*args=sys.argv[sys.argv.index('--')+1:]
    if op=='make':make(*args)
    elif op=='anonymize':anonymize(*args)
    else:raise ValueError(op)
