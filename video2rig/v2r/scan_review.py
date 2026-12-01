"""Build a standalone frame-aware review page, only AFTER the name-blind detector is final.
Display labels, photographs and curated bookmarks never enter detection. No remote assets,
fetches or companion server. Encoding precision is for display, not for recomputing verdicts.
"""
from pathlib import Path
import json
import os
import tempfile
import numpy as np

from v2r.general_scan import patch_keys, TYPES

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def review_groups(scan, summary, asset, events, witnesses):
    groups = {}
    with np.load(scan/'topology.npz', allow_pickle=False) as z:
        rest, faces, mesh, carrier = (z[k] for k in ('rest','faces','mesh_ids','face_bone_ids'))
    def label(m,b):
        joint = asset['bones'][b]['name'] if b >= 0 else '—'
        return f"{asset['meshes'][m]['name']} / {joint}"
    for ev in events:
        k = ev['id']; item = witnesses[k]; p = item['peak']; ty = item['classification']; rank = None
        is_solid = p['witness_type'] == 'strict_convex_enclosure'
        if not is_solid:
            i,j = p['face_ids_global']; bc = np.asarray(p['endpoint_barycentric_on_subject_and_target']).mean(axis=1)
            old = np.einsum('ij,ijk->ik', bc, rest[faces[[i,j]]]); rank = 100*float(np.linalg.norm(old[1]-old[0]))/summary['scale_world']
        else:
            i,j = p['subject_face'],p['target_face']
        keys = [(int(mesh[h]), int(carrier[h])) for h in (i,j)]
        if not is_solid: keys.sort()
        category = {'bind_overlap':'at_bind','contained_at_bind':'at_bind','new_vs_bind':'new','changed_vs_bind':'changed','contained_new_vs_bind':'contained'}[ty]
        g = groups.setdefault((category,*keys), {'kind':category,'labels':[label(m,b) for m,b in keys],'carriers':keys,'score':None,'rows':[]})
        if rank is not None: g['score'] = rank if g['score'] is None else max(g['score'],rank)
        subject,target = ev['subject'],ev['target']['patch']
        g['rows'].append([*ev['source_span'],p['frame'],round(rank,5) if rank is not None else None,k,i,j,
                          subject['mesh_id'],subject['patch_id'],target['mesh_id'],target['patch_id'],int(is_solid)])
    result = sorted(groups.values(),key=lambda g:(g['kind']=='at_bind',-(g['score'] or 0.),g['kind'],g['carriers']))
    for g in result:g['rows'].sort(key=lambda r:(-(r[3] or 0),r[0],r[4]))
    return result


def bind_replay(scan, native):
    """Reconcile FBX importer object traversal only, not the geometry. Never fuzzy-match a historic scan.

    Local vertex/triangle IDs within each source mesh must be exactly the same. The packer
    additionally requires byte-identical world-space vertices across the entire native timeline.
    """
    scan=Path(scan); archived=read(scan/'asset.json')['meshes']; fresh=native.meta['meshes']
    named={m['name']:m for m in fresh}
    if len(archived)!=len(fresh) or len(named)!=len(fresh) or {m['name'] for m in archived}!=set(named):
        raise ValueError('Cannot establish the original mesh-to-vertex mapping')
    vp=np.full(len(native.rest),-1,dtype=np.int64);fp=np.full(len(native.faces),-1,dtype=np.int64)
    for old in archived:
        new=named[old['name']]
        if (new['vertices'],new['triangles'])!=(old['vertices'],old['triangles']):raise ValueError('Source mesh topology count changed')
        for target,offset,count in ((vp,'vertex_offset','vertices'),(fp,'face_offset','triangles')):
            a,b,n=old[offset],new[offset],old[count];target[a:a+n]=np.arange(b,b+n)
    if not np.array_equal(np.sort(vp),np.arange(len(vp))) or not np.array_equal(np.sort(fp),np.arange(len(fp))):
        raise ValueError('Source mapping is not one-to-one')
    inverse=np.empty_like(vp);inverse[vp]=np.arange(len(vp))
    with np.load(scan/'topology.npz',allow_pickle=False) as top:
        if not np.array_equal(native.rest[vp],top['rest']) or not np.array_equal(inverse[native.faces[fp]],top['faces']):
            raise ValueError('Source bind coordinates or native local triangle mapping changed')
    return native.vertices if np.array_equal(vp,np.arange(len(vp))) else lambda t:native.vertices(t)[vp]


def validate_extras(scan, summary, events, witnesses, extras):
    """Optional display-only case/material references, bound to the exact committed scan."""
    if not extras:return None,None
    if extras.get('schema')!='v2r.frame-review-extras/1' or extras.get('inputs')!=summary['inputs']:
        raise ValueError('Display annotations belong to a different scan')
    album=extras.get('plates'); bm=extras.get('bookmark')
    if album:
        cam=album['camera']; w,h=cam['width'],cam['height'];k,r,t=(np.asarray(cam[v],float) for v in ('K','R','t'))
        if not (w>0 and h>0 and k.shape==(3,3) and r.shape==(3,3) and t.shape==(3,) and all(np.isfinite(a).all() for a in (k,r,t))
                and np.allclose(r.T@r,np.eye(3),atol=1e-5) and np.linalg.det(r)>0 and k[0,0]>0 and k[1,1]>0):
            raise ValueError('Invalid reference-view calibration')
        if (len(album['images'])!=summary['frame_count'] or album['fps']!=summary['fps'] or album['mime']!='image/webp'
                or any(not isinstance(im,str) or not im.startswith('UklGR') for im in album['images'])):
            raise ValueError('Missing or mistimed reference frames')
    if bm:
        frame=bm['frame']; evs={e['id']:e for e in events}; ids=bm['events']
        if (type(frame) is not int or not 0<=frame<summary['frame_count'] or not ids or len(set(ids))!=len(ids)
                or not all(e in evs and evs[e]['source_span'][0]<=frame<=evs[e]['source_span'][1] for e in ids)):
            raise ValueError('Invalid review bookmark or source frame')
        # Optional independently verified subset (NOT automatically all patch-pair members).
        # Require that every raw segment is a distinct recorded hit in the bookmark's exact frame/events.
        if 'segments' in bm:
            from collections import Counter
            with np.load(scan/'topology.npz',allow_pickle=False) as z: mesh,patch=z['mesh_ids'],z['patch_ids']
            with np.load(scan/'samples'/f'{frame:06d}.npz',allow_pickle=False) as z:
                seg=z['segments'];keys,_=patch_keys(z['face_pairs'],z['bind_class'],mesh,patch,summary['singleton_subpatch_base'])
            allowed=set()
            for i in ids:
                e=evs[i];a,b=e['subject'],e['target']['patch'];allowed.add((TYPES.index(witnesses[i]['classification']),a['mesh_id'],a['patch_id'],b['mesh_id'],b['patch_id']))
            picked=np.asarray(bm['segments'],float)
            if picked.ndim!=3 or picked.shape[1:]!=(2,3) or len(picked)==0 or not np.isfinite(picked).all():raise ValueError('Invalid exact-subset coordinates')
            def token(s):return tuple(sorted((tuple(s[0]),tuple(s[1]))))
            source=Counter(token(s) for key,s in zip(keys,seg) if tuple(key) in allowed)
            if Counter(token(s) for s in picked)-source: raise ValueError('Bookmarked intersection is not an actual member of the selected frame/events')
    return album,bm


def _stream_json(obj, stream):
    for s in json.JSONEncoder(ensure_ascii=False, allow_nan=False, separators=(',',':')).iterencode(obj):
        stream.write(s.replace('<','\\u003c').replace('>','\\u003e').replace('&','\\u0026').replace('\u2028','\\u2028').replace('\u2029','\\u2029'))


def make_review(scan, dest, *, vertices, extras=None, replace=False):
    """Create (or explicitly refresh only an existing generated review.html) atomically."""
    from v2r.scan_visual_pack import build_visual_pack
    scan=Path(scan).resolve(); dest=Path(dest).absolute()
    summary=read(scan/'scan.json'); events=read(scan/'events.json'); witnesses=read(scan/'witnesses.json')
    stamp=None
    if dest.is_symlink():raise ValueError('Refusing a symlink as the review destination')
    if dest.exists():
        if not replace or dest.resolve()!=scan/'review.html':raise FileExistsError(f'Will not overwrite {dest}')
        with dest.open('rb') as old:header=old.read(420)
        if (b'<!doctype html>' not in header.lower() or not any(s.encode('utf8') in header for s in ('表面交叉 · 只读审阅','表面交叉 · 逐帧审阅'))):
            raise ValueError('Refusing to replace a file not recognized as a generated review')
        stamp=(dest.stat().st_size,dest.stat().st_mtime_ns)
    groups=review_groups(scan,summary,read(scan/'asset.json'),events,witnesses)
    album,bm=validate_extras(scan,summary,events,witnesses,extras)
    if album:
        # Check the rendered surface itself on *every* sample. Knowing file names or
        # matching FPS alone is not enough to superimpose lines on a textured plate.
        reg=extras['registration']; ids=np.asarray(reg['vertex_ids']); expected=np.asarray(reg['world_sample'],float)
        if (ids.ndim!=1 or ids.dtype.kind not in 'iu' or not len(ids) or len(np.unique(ids))!=len(ids) or ids.min()<0
                or ids.max()>=summary['vertex_count'] or expected.shape!=(summary['frame_count'],len(ids),3) or not np.isfinite(expected).all()):
            raise ValueError('Invalid plate-to-skin registration samples')
        native_pose=vertices
        def registered(t):
            xyz=native_pose(t)
            if np.linalg.norm(np.asarray(xyz)[ids]-expected[t],axis=1).max()>summary['scale_world']*1e-5:
                raise ValueError(f'Plate and native geometry disagree at source frame {t}')
            return xyz
        vertices=registered
    visual=build_visual_pack(scan,vertices,events=events)
    data={'summary':summary,'groups':groups,'visual':visual,'plates':album,'bookmark':bm}
    template=(HERE/'review_frame_page.html').read_text(encoding='utf8'); head,tail=template.split('@@DATA@@')
    tail=tail.replace('@@DRAW_JS@@',(HERE/'review_frame_viz.js').read_text(encoding='utf8')).replace('@@PAGE_JS@@',(HERE/'review_frame_page.js').read_text(encoding='utf8'))
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent,prefix='.review-page-') as td:
        tmp=Path(td)/'page.html'
        with tmp.open('x',encoding='utf8',newline='\n') as f:
            f.write(head);_stream_json(data,f);f.write(tail)
        if stamp is not None:
            if dest.is_symlink() or (dest.stat().st_size,dest.stat().st_mtime_ns)!=stamp:raise RuntimeError('Existing review changed during rebuild')
            os.replace(tmp,dest)
        else:os.link(tmp,dest)  # no replace if a concurrent writer published first
    return len(groups)


def main():
    import argparse,subprocess
    ap=argparse.ArgumentParser(description='Rebuild only an existing scan’s visual review; does not run detection.')
    ap.add_argument('scan',type=Path);ap.add_argument('--asset',help='original file if moved; content hash must match')
    ap.add_argument('--blender',default=os.environ.get('V2R_BLENDER','blender'));ap.add_argument('--out',type=Path)
    ap.add_argument('--replace',action='store_true',help='explicitly refresh this scan’s review.html');ap.add_argument('--extras',type=Path)
    args=ap.parse_args();scan=args.scan.resolve(strict=True);src=Path(args.asset or read(scan/'asset.json')['source']).resolve(strict=True)
    dst=(args.out or scan/'review.html').absolute();cmd=[args.blender,'-b','--factory-startup','--disable-autoexec','--python-exit-code','1','--python',str(HERE/'blender'/'refresh_scan_review.py'),'--',str(scan),str(src),str(dst)]
    if args.replace:cmd.append('--replace')
    if args.extras:cmd.extend(['--extras',str(args.extras.resolve(strict=True))])
    subprocess.run(cmd,check=True)

if __name__=='__main__':main()
