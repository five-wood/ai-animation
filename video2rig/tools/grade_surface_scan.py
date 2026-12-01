"""POST-SCAN evaluator only. No scanner imports this file or accepts its labels or source frames.
Independent anatomical/ROI oracle is fixed in the earlier probe; only open it AFTER both
complete audits have a commit marker. Compare geometry and events modulo native ID maps.
"""
import argparse
import json
from pathlib import Path
import numpy as np


def read(p): return json.loads(p.read_text(encoding='utf8'))

def grade_renamed(a,b,mapping):
    sa,sb=[read(p/'scan.json') for p in (a,b)];ma,mb=[read(p/'asset.json') for p in (a,b)]
    assert(sa['frame_count'],sa['fps'],sa['native_start'])==(sb['frame_count'],sb['fps'],sb['native_start'])
    assert sa['inputs']['policy']==sb['inputs']['policy']; assert mapping['geometry_exact_all_native_samples']
    ia={(m['name'],i):m['face_offset']+i for m in ma['meshes'] for i in range(m['triangles'])}
    byname={v:k for k,v in mapping['meshes'].items()}; BtoA=np.full(sb['face_count'],-1,int)
    for m in mb['meshes']:
        for i in range(m['triangles']):BtoA[m['face_offset']+i]=ia[byname[m['name']],i]
    assert np.array_equal(np.sort(BtoA),np.arange(sa['face_count']))
    # Same source triangle vertex numbering *within* each evaluated object. Verify,
    # not assume, that mesh order was the only triangle-ID difference after rename.
    with np.load(a/'topology.npz',allow_pickle=False) as za,np.load(b/'topology.npz',allow_pickle=False) as zb:
        la=za['local_vertices'][za['faces']];lb=zb['local_vertices'][zb['faces']]
        assert np.array_equal(la[BtoA],lb)
        patch_map={}; mi_map={m['id']:next(x['id'] for x in ma['meshes'] if x['name']==byname[m['name']]) for m in mb['meshes']}
        pa,pb=za['patch_ids'],zb['patch_ids'];iaa,ibb=za['mesh_ids'],zb['mesh_ids']
        for mi,p in set(zip(map(int,ibb),map(int,pb))):
            ids=BtoA[(ibb==mi)&(pb==p)];va=np.unique(pa[ids]);assert len(va)==1 and np.all(iaa[ids]==mi_map[mi]);patch_map[(mi,p)]=(mi_map[mi],int(va[0]))
        assert len(set(patch_map.values()))==len(patch_map)==sa['patch_count']
    different=0;peak=0.; count=0;matched_frames=0
    for t in range(sa['frame_count']):
        with np.load(a/'samples'/f'{t:06}.npz') as za,np.load(b/'samples'/f'{t:06}.npz') as zb:
            ap,asp=za['face_pairs'],za['segments'];bp=np.sort(BtoA[zb['face_pairs']],axis=1);order=np.lexsort((bp[:,1],bp[:,0]));bc=zb['bind_class'][order]
            if not np.array_equal(ap,bp[order]) or not np.array_equal(za['bind_class'],bc):different+=1;continue
            bs=zb['segments'][order];di=np.linalg.norm(asp-bs,axis=-1).max(-1);df=np.linalg.norm(asp-bs[:,::-1],axis=-1).max(-1)
            peak=max(peak,float(np.minimum(di,df).max(initial=0.)));count+=len(ap);matched_frames+=1
    def region(reg,anon):
        m,p=reg['mesh_id'],reg['patch_id']
        if not anon:return (m,p)
        if p>=sb['singleton_subpatch_base']:
            return mi_map[m],int(BtoA[p-sb['singleton_subpatch_base']])+sa['singleton_subpatch_base']
        return patch_map[(m,p)]
    def event_set(folder,anon):
        ww=read(folder/'witnesses.json');out=[]
        for ev in read(folder/'events.json'):
            subjects=(region(ev['subject'],anon),region(ev['target']['patch'],anon));c=ww[ev['id']]['classification']
            # Direction matters for enclosure. Surface crossings are unordered.
            if not c.startswith('contained_'):subjects=tuple(sorted(subjects))
            out.append((subjects,c,tuple(ev['source_span']),ev['relation'],ev['action']))
        return sorted(out)
    ev_a,ev_b=event_set(a,False),event_set(b,True)
    return {'source_frames':sa['frame_count'],'renamed_meshes':len(byname),'renamed_bones':len(mapping['bones']),
            'all_native_sampled_geometry_exact_before_save':True,'frames_with_different_face_pairs_or_class':different,'matching_frames':matched_frames,
            'matched_face_pair_samples':count,'max_world_chord_endpoint_difference':peak,'event_groups_original':len(ev_a),
            'event_groups_renamed':len(ev_b),'mapped_events_including_spans_identical':ev_a==ev_b,
            'passed':different==0 and peak<=1e-6*sa['scale_world'] and ev_a==ev_b}


def grade_synthetic(p):
    meta=read(p/'asset.json');rows=read(p/'frames.json');assert len(rows)==5
    names=[m['name'] for m in meta['meshes']];m1,m0=names.index('part_1'),names.index('part_0'); layer=[names.index(x) for x in ('layer_a','layer_b')]
    with np.load(p/'topology.npz') as z:mesh=z['mesh_ids']
    vals=[];layer_by_frame=[];contain=[]
    for i,r in enumerate(rows):
        with np.load(p/'samples'/f'{i:06}.npz') as z:
            mids=np.sort(mesh[z['face_pairs']],axis=1); c=z['bind_class'];flag=(mids==sorted((m1,m0))).all(axis=1)
            vals.append(int(np.sum(flag&(c!=2))));near=(mids==sorted(layer)).all(axis=1);layer_by_frame.append(int(np.sum(near&(c==2))))
        if any(h['inner_mesh']==m1 and h['outer_mesh']==m0 for h in r['containments']):contain.append(i)
    return {'source_frames':5,'rig_bones':meta['counts']['bones'],'mesh_count':len(names),
            'fixed_expected_sequence':['separated','proper_crossing','strictly_enclosed','touch_only','separated'],
            'observed_transverse_subject_target_pairs':vals,'strictly_contained_frames':contain,'bind_layer_face_pair_counts':layer_by_frame,
            'false_new_on_negative_frames':sum(rows[t]['new_vs_bind']+rows[t]['changed_vs_bind']+rows[t]['contained_new_vs_bind'] for t in [0,3,4]),
            'passed':vals[1]>0 and sum(vals)==vals[1] and contain==[2] and layer_by_frame==[1]*5 and all(rows[t]['new_vs_bind']+rows[t]['changed_vs_bind']+rows[t]['contained_new_vs_bind']==0 for t in [0,3,4])}


def grade_oracle(scan, archive, oracle, image_camera):
    # Gold is unmodified, previously written for a local DCC audit. Only AFTER scan,
    # convert its mesh/triangle numbering to the compiler's current native ordering.
    sa=read(scan/'scan.json'); m=read(scan/'asset.json'); old=read(archive/'validation.json');cp=read(image_camera); K,R,tr=map(np.asarray,(cp['K'],cp['R'],cp['t']));
    byname={rec['name']:rec for rec in m['meshes']};fmap=[];vmap=[]
    for rec in old['evaluated_meshes']:
        now=byname[rec['name']];assert (rec['triangles'],rec['vertices'])==(now['triangles'],now['vertices'])
        fmap.extend(range(now['face_offset'],now['face_offset']+rec['triangles']));vmap.extend(range(now['vertex_offset'],now['vertex_offset']+rec['vertices']))
    fmap=np.array(fmap);vmap=np.array(vmap);F=sa['face_count'];assert np.array_equal(np.sort(fmap),np.arange(F))
    with np.load(archive/'cache/topology.npz') as o,np.load(scan/'topology.npz') as z:
        assert np.array_equal(vmap[o['indices']],z['faces'][fmap]);patch=z['patch_ids'];mi=z['mesh_ids']
    evs=read(scan/'events.json');ws=read(scan/'witnesses.json');base=sa['singleton_subpatch_base'];prior=read(oracle);items={};intervals=[]
    for frame, gold in prior['frames'].items():
        t=int(frame);fn=scan/'samples'/f'{t:06}.npz'
        with np.load(fn) as z:pp=z['face_pairs']; seg=z['segments'];cl=z['bind_class']
        lookup={tuple(map(int,p)):j for j,p in enumerate(pp)};goldrows=gold['B'];box=prior['red_box_projected_to_plate_approx_xyxy'];max_px=0.;examples=goldrows['example_face_pairs_and_uv'];ids=[];roi_segments=[];category=[]
        # Historical report publishes four face IDs examples, not all pairs. Never
        # call 4/4 matches proof of 114/114; full enumeration is below (separate input).
        for f,g,expected_uv in examples:
            pair=tuple(sorted((int(fmap[f]),int(fmap[g]))));j=lookup.get(pair)
            if j is None:continue
            v=R@seg[j].mean(axis=0)+tr;uv=(K@v)[:2]/v[2];ids.append(pair);max_px=max(max_px,float(np.linalg.norm(uv-expected_uv)))
            assert box[0]<=uv[0]<=box[2] and box[1]<=uv[1]<=box[3]
        q=read(oracle.with_name('oracle_face_ids.json'))[frame];gset={tuple(sorted((int(fmap[f]),int(fmap[g])))) for f,g in q};matched=gset.intersection(lookup)
        classes={str(c):0 for c in range(3)};eventids=set(); cache={}
        for ev in evs:
            if ev['source_span'][0]<=t<=ev['source_span'][1]:
                s,v=ev['subject'],ev['target']['patch'];typ=ws[ev['id']]['classification'];cache[(tuple(sorted(((s['mesh_id'],s['patch_id']),(v['mesh_id'],v['patch_id'])))),typ)]=ev
        for f,g in sorted(matched):
            j=lookup[(f,g)];cc=int(cl[j]);classes[str(cc)]+=1;typ=('new_vs_bind','changed_vs_bind','bind_overlap')[cc];p1,p2=int(patch[f]),int(patch[g]);
            if mi[f]==mi[g] and p1==p2:p1,p2=base+f,base+g
            ev=cache[(tuple(sorted(((int(mi[f]),p1),(int(mi[g]),p2)))),typ)]; eventids.add(ev['id']);roi_segments.append(seg[j].tolist())
        if t==16:
            intervals=[{'id':e['id'],'source_span':e['source_span'],'classification':ws[e['id']]['classification']} for e in evs if e['id'] in eventids]
        items[frame]={'historical_count_in_box':goldrows['projected_inside_box'],'independent_oracle_count':len(gset),'matched':len(matched),'matched_four_published_examples':len(ids),
                     'examples_max_projection_difference_px':max_px,'new_changed_bind_counts':classes,'blind_patch_events':sorted(eventids)}
        if t==16: segment_overlay=roi_segments
    return {'basis':'independent old surface probe, B branch; post-scan comparison only, not unbiased whole-character precision/recall',
            'results':items,'events_at_16':intervals,'passed':all(v['historical_count_in_box']==v['independent_oracle_count']==v['matched'] and v['matched_four_published_examples']==4 and v['examples_max_projection_difference_px']<.2 for v in items.values())},segment_overlay


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('pilot',type=Path);ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2]);ap.add_argument('--out',required=True,type=Path);args=ap.parse_args();root=args.root;p=args.pilot
    if args.out.exists():raise FileExistsError(args.out)
    a=p/'character_full'; b=p/'opaque_full'; assert all((d/'scan.json').is_file() for d in (a,b,p/'six_full')); mapping=read(p/'grader/private_map.json')
    eq=grade_renamed(a,b,mapping);synth=grade_synthetic(p/'six_full');gold,segs=grade_oracle(a,root/'work/rabbit-ab-plates',p/'grader/reference/report.json',root/'work/rabbit-ab-plates/camera.json');
    result={'anonymization':eq,'authored_nonhuman_fixture':synth,'post_scan_development_oracle':gold};args.out.mkdir(parents=True,exist_ok=False)
    (args.out/'verification.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8');(args.out/'frame16_segments.json').write_text(json.dumps(segs),encoding='utf8');print(json.dumps(result,indent=2));
    if not all(r['passed'] for r in result.values()):raise SystemExit('Post-scan checks did not pass')

if __name__=='__main__':main()
