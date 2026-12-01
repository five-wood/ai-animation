"""Read-only, name-blind surface event scan. No action in this module writes an animation.

The numeric interface intentionally receives no bone/mesh labels, contact profiles, chosen
frames, camera boxes or evaluator annotations. Rest is *bind* geometry, not sample zero.
All source samples and all native face pairs are in scope for transverse crossing tests.
"""
from pathlib import Path
import hashlib
import json
import time
import numpy as np

from v2r.solid_probe import ConvexShells


POLICY = {
    'version':'v2r.surface-scan/1', 'mode':'diagnose_only', 'sampling':'all integer source frames',
    'intersection':'transverse triangle interiors; exclude tangency and coplanarity',
    'rest_comparison':'same unordered native triangle IDs; compare intersection chord and material endpoints',
    'chord_growth_scale':1e-5, 'chord_growth_ratio':.25, 'material_endpoint_tolerance':.05,
    'containment':'strict whole-mesh inside separately indexed certified connected convex closed mesh only',
    'containment_product_budget':250_000, 'classification':'rest matches are reported, never blanket exclusions',
    'support_or_automatic_clearance':False,
}

def json_bytes(x):
    return json.dumps(x, sort_keys=True, ensure_ascii=False, separators=(',',':'), allow_nan=False).encode('utf8')

def digest(x): return hashlib.sha256(json_bytes(x)).hexdigest()

def save_json(path, x):
    with Path(path).open('x', encoding='utf8') as f:
        json.dump(x, f, ensure_ascii=False, indent=2, allow_nan=False); f.write('\n')

def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()

def array_hash(h, a, dtype):
    a=np.ascontiguousarray(a,dtype=dtype); h.update(json_bytes([a.dtype.str,list(a.shape)]));h.update(memoryview(a).cast('B'))

def mat_coords(verts, faces, pairs, seg):
    """(pair, half, endpoint, barycentric component); the input points lie strictly inside/on these triangles."""
    tri=verts[faces[pairs]]
    a=tri[:,:,0,:]; e0=tri[:,:,1,:]-a; e1=tri[:,:,2,:]-a; n=np.cross(e0,e1)
    den=np.sum(n*n,axis=-1)[:,:,None]
    if np.any(den<=0.):raise ValueError('Degenerate witness from geometry kernel')
    delta=seg[:,None,:,:]-a[:,:,None,:]
    b=(np.cross(delta,e1[:,:,None,:])*n[:,:,None,:]).sum(-1)/den
    c=(np.cross(e0[:,:,None,:],delta)*n[:,:,None,:]).sum(-1)/den
    return np.stack((1-b-c,b,c),axis=-1)


def _classify(pairs, seg, bcoords, rest_keys, rest_len, rest_coords, count, scale):
    """0 first seen away from bind, 1 changed bind relation, 2 compatible with bind overlap."""
    codes=np.zeros(len(pairs),np.uint8)
    if not len(rest_keys) or not len(pairs):return codes
    ids=pairs[:,0].astype(np.int64)*count+pairs[:,1];ix=np.searchsorted(rest_keys,ids).clip(max=len(rest_keys)-1)
    same=rest_keys[ix]==ids
    if np.any(same):
        bx=ix[same];r=rest_coords[bx];q=bcoords[same]
        # Chord endpoints have no preferred orientation. Compare in *material* coordinates,
        # not world space: a translating character must not turn a bind seam into an event.
        diff=np.minimum(np.max(abs(q-r),axis=(1,2,3)),np.max(abs(q-r[:,:,::-1,:]),axis=(1,2,3)))
        lens=np.linalg.norm(seg[same,1]-seg[same,0],axis=1);base=rest_len[bx]
        changed=(diff>POLICY['material_endpoint_tolerance']) | (lens-base > np.maximum(scale*POLICY['chord_growth_scale'],base*POLICY['chord_growth_ratio']))
        codes[same]=np.where(changed,1,2)
    return codes


class Episodes:
    """Compress consecutive observations of the same material patch pair. Not counts of physical accidents."""
    def __init__(self): self.open={}; self.done=[]

    def frame(self,t,groups):
        active=set()
        for key,r in groups:
            if key in active: raise RuntimeError('Duplicate patch group within sample')
            active.add(key)
            if key not in self.open:
                self.open[key]={'key':key,'start':t,'end':t,'total':0,'peak':None}
            row=self.open[key];row['end']=t;row['total']+=r['pair_count']
            # Peak by intersection chord sum, not triangle density alone; deterministic tie break.
            if row['peak'] is None or row['peak']['strength_world'] < r['strength_world']:
                row['peak']=dict(frame=t,**r)
        for key in set(self.open)-active:self.done.append(self.open.pop(key))

    def finish(self):
        self.done.extend(self.open.values()); self.open.clear()
        return sorted(self.done,key=lambda r:(r['start'],r['key'],r['end']))


TYPES=('new_vs_bind','changed_vs_bind','bind_overlap','contained_new_vs_bind','contained_at_bind')
EXPLAIN=('New proper surface crossing at a sampled pose (not a depth or intent measurement).',
         'Same material faces already crossed in bind, but chord extent or material endpoints changed.',
         'Crossing already present on these material faces at bind; not automatically an error or an allowed seam.',
         'Strict whole-mesh containment not present at bind; possible intentional nesting, review.',
         'Strict whole-mesh containment also present at bind; not an instruction to separate layers.')


def patch_keys(pairs, codes, mesh, patch, leaf_base):
    a,b=pairs.T
    ma,mb=mesh[a],mesh[b]; pa,pb=patch[a].copy(),patch[b].copy()
    # A connected material patch can fold into itself. The contract needs distinct
    # surfaces, so in this case expose two singleton face subpatches (never discard).
    same=(ma==mb)&(pa==pb);pa[same]=leaf_base+a[same];pb[same]=leaf_base+b[same]
    flip=(ma>mb)|((ma==mb)&(pa>pb))
    return np.column_stack((codes,np.where(flip,mb,ma),np.where(flip,pb,pa),np.where(flip,ma,mb),np.where(flip,pa,pb))),flip


def groups_cross(pairs,seg,bc,codes,mesh,patch,local,leaf_base):
    if not len(pairs):return
    keys,flip=patch_keys(pairs,codes,mesh,patch,leaf_base)
    order=np.lexsort(tuple(keys[:,j] for j in range(keys.shape[1]-1,-1,-1))); keys=keys[order]
    starts=np.r_[0, np.flatnonzero(np.any(np.diff(keys,axis=0),axis=1))+1, len(keys)]
    lens=np.linalg.norm(seg[:,1]-seg[:,0],axis=-1)
    for a,b in zip(starts[:-1],starts[1:]):
        take=order[a:b]; best=take[np.argmax(lens[take])]; ways=[1,0] if flip[best] else [0,1]
        ids=pairs[best,ways];yield tuple(map(int,keys[a])),{
            'pair_count':int(b-a),'strength_world':float(lens[take].sum()),'face_ids_global':ids.tolist(),
            'face_ids_local':local[ids].tolist(),'segment_world':seg[best].tolist(),
            'endpoint_barycentric_on_subject_and_target':bc[best,ways].tolist(), 'witness_type':'transverse_chord'}


def scan_arrays(*,rest,faces,mesh_ids,patch_ids,local_faces,vertices,frame_count,fps,source_start,out,
                input_sha256,asset_sha256,candidate_limit=1_200_000, progress=None):
    """Scan, writing evidence to an exclusively owned staging directory. No authoring, no selection options."""
    from v2r.surface_crossings import cross_sections
    out=Path(out);srcdir=out/'samples';srcdir.mkdir(exist_ok=False)
    rest=np.asarray(rest,dtype=float); faces=np.asarray(faces); mesh=np.asarray(mesh_ids);patch=np.asarray(patch_ids);local=np.asarray(local_faces)
    if rest.ndim!=2 or rest.shape[1]!=3 or not np.isfinite(rest).all() or faces.ndim!=2 or faces.shape[1]!=3 or not len(faces):raise ValueError('Invalid source geometry')
    if not np.issubdtype(faces.dtype,np.integer) or faces.min()<0 or faces.max()>=len(rest):raise ValueError('Invalid vertex indices')
    if any(x.shape!=(len(faces),) or not np.issubdtype(x.dtype,np.integer) or x.min()<0 for x in (mesh,patch,local)):
        raise ValueError('Invalid source face mapping')
    if len(np.unique(np.column_stack([mesh,local]),axis=0))!=len(faces):raise ValueError('Mesh-local face IDs must be unique within each mesh')
    if int(frame_count)!=frame_count or frame_count<1 or not np.isfinite(fps) or fps<=0:raise ValueError('Invalid source timebase')
    if type(candidate_limit) is not int or candidate_limit<1:raise ValueError('candidate_limit must be a positive integer')
    leaf_base=int(patch.max())+1;scale=float(np.linalg.norm(np.ptp(rest,axis=0)));F=len(faces)
    if not scale>0 or not np.isfinite(scale):raise ValueError('Invalid bind extent')
    policy=dict(POLICY,candidate_limit=candidate_limit, patch_subfaces='for within-patch hits: leaf_base + global face ID',
                kernel_sha256=file_hash(Path(__file__).with_name('surface_crossings.py')),
                aggregation_sha256=file_hash(Path(__file__)),solid_probe_sha256=file_hash(Path(__file__).with_name('solid_probe.py')))
    save_json(out/'policy.json',policy)
    ep=Episodes();rows=[];start=time.perf_counter();sample_sha=hashlib.sha256();array_hash(sample_sha,np.array([frame_count,source_start]),'<i8');array_hash(sample_sha,np.array([fps]),'<f8')
    base_p,base_s,bind_info=cross_sections(rest,faces,scale=scale,candidate_limit=candidate_limit)
    base_p=np.asarray(base_p,np.int64);ix=np.argsort(base_p[:,0]*F+base_p[:,1]);base_p,base_s=base_p[ix],base_s[ix]
    base_keys=base_p[:,0]*F+base_p[:,1]; base_bc=mat_coords(rest,faces,base_p,base_s);base_len=np.linalg.norm(base_s[:,0]-base_s[:,1],axis=1)
    np.savez_compressed(out/'bind-witnesses.npz',face_pairs=base_p.astype(np.int32),segments=base_s,endpoint_barycentric=base_bc)
    solids=ConvexShells(faces,mesh,scale,max_products=POLICY['containment_product_budget']);base_cont,base_cstats=solids.find(rest)
    contained_at_bind={(x['inner_mesh'],x['outer_mesh']) for x in base_cont}
    save_json(out/'bind.json',{'crossings':len(base_p),'kernel':bind_info,'containment':base_cont,'containment_coverage':base_cstats,
                              'mesh_convex_eligibility':{str(k):v for k,v in solids.eligibility.items()}})
    totals=np.zeros(5,dtype=np.int64)
    for t in range(frame_count):
        xyz=np.asarray(vertices(t),dtype=float)
        if xyz.shape!=rest.shape or not np.isfinite(xyz).all():raise ValueError(f'Invalid geometry at sample {t}')
        array_hash(sample_sha,xyz,'<f8')
        pairs,seg,info=cross_sections(xyz,faces,scale=scale,candidate_limit=candidate_limit)
        bc=mat_coords(xyz,faces,pairs,seg);codes=_classify(pairs,seg,bc,base_keys,base_len,base_bc,F,scale)
        # Store every face-level positive. Events are an index; do not truncate to top-N.
        np.savez_compressed(srcdir/f'{t:06d}.npz',face_pairs=pairs.astype(np.int32),segments=seg.astype(np.float64),bind_class=codes)
        groups=list(groups_cross(pairs,seg,bc,codes,mesh,patch,local,leaf_base))
        ins,cstats=solids.find(xyz); counts=np.bincount(codes,minlength=5).astype(np.int64)
        for h in ins:
            code=4 if (h['inner_mesh'],h['outer_mesh']) in contained_at_bind else 3;counts[code]+=1
            i,j=h['subject_face'],h['target_face'];groups.append(((code,int(mesh[i]),int(patch[i]),int(mesh[j]),int(patch[j])),
                       {'pair_count':1,'strength_world':h['clearance_world'],'witness_type':'strict_convex_enclosure',**h}))
        ep.frame(t,groups);totals+=counts
        rows.append({'source_frame':t,'native_frame':int(source_start)+t,**dict(zip(TYPES,map(int,counts))),
                     'kernel':info,'convex_probe':cstats,'containments':ins})
        if progress is not None and (t==0 or (t+1)%24==0 or t+1==frame_count):progress(t+1,frame_count)
    identities={'asset':asset_sha256,'baseline':input_sha256,'clip_evidence':sample_sha.hexdigest(),'policy':digest(policy)}
    events=[];witnesses={}
    for num, episode in enumerate(ep.finish()):
        c,mi,pi,mj,pj=episode['key'];eid=f'e{num:06d}';peak=episode['peak']
        events.append({'version':'v2r.constraint-event/1','id':eid,'inputs':identities,'source_span':[episode['start'],episode['end']],
                       'subject':{'mesh_id':mi,'patch_id':pi},'target':{'patch':{'mesh_id':mj,'patch_id':pj}},
                       'relation':'penetration' if c in (0,1,3) else 'unknown', 'action':'diagnose_only' if c in (0,1,3) else 'abstain',
                       'evidence':[{'kind':'dcc_surface','group':'native-sampled-geometry','ref':'witnesses.json#/'+eid}], 'reason':EXPLAIN[c]})
        witnesses[eid]={'classification':TYPES[c], 'peak':peak,'total_pair_samples':episode['total'],
                        'source_sample':f'samples/{peak["frame"]:06d}.npz'}
    save_json(out/'frames.json',rows);save_json(out/'events.json',events);save_json(out/'witnesses.json',witnesses)
    summary={'version':'v2r.surface-audit/1','state':'diagnostics_only','inputs':identities,'animation_written':False,
             'frame_count':int(frame_count),'fps':float(fps),'native_start':int(source_start),'face_count':F,'vertex_count':len(rest),
             'scale_world':scale,'scale_measure':'bind bounding box diagonal; native world units (not necessarily meters)',
             'patch_count':len(np.unique(np.column_stack([mesh,patch]),axis=0)),'singleton_subpatch_base':leaf_base,
             'bind_pair_count':len(base_p),'pair_samples_by_class':dict(zip(TYPES,map(int,totals))),
             'episode_groups_by_class':{name:sum(w['classification']==name for w in witnesses.values()) for name in TYPES},
             'status':'review_findings' if len(events) else 'no_sampled_findings',
             'coverage':{'native_sample_frames_processed':len(rows),'transverse_geometry':'all supplied triangles and all native samples, subject to kernel tolerances',
                         'continuous_collision_detection':False,'normal_touch_or_coplanar_overlap':'not counted as transverse crossings',
                         'depth':'not estimated for crossings; a chord length is not penetration depth',
                         'containment':'only entire separate mesh vs certified closed convex mesh within product budget; bind/frames list coverage',
                         'skeletal_and_source_video_identity':'surface-only test: not an audit of video semantics, pressure or motion accuracy',
                         'self_contact_intent':'not inferred; both pre-existing and new relations can be intentional',
                         'environment_contacts':'not classified or solved; no support/ground inference or foot locking'},
             'elapsed_seconds':time.perf_counter()-start}
    save_json(out/'scan.json',summary)
    return summary
