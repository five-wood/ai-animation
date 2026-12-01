"""Read-only witness viewer, run inside Blender AFTER scan-surfaces. Writes one standalone SVG.
blender -b --factory-startup --disable-autoexec --python-exit-code 1 --python THIS -- ASSET AUDIT EVENT OUT.svg [SOURCE_FRAME]
Picking a reported event/frame changes only this view; it never restricts the scan. X-ray views
show geometric evidence even on the far side of an opaque surface; they are NOT video overlays.
"""
from pathlib import Path
from html import escape
import json
import sys
import numpy as np

HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE));sys.path.insert(0,str(HERE.parents[1]))
from v2r.general_scan import file_hash, patch_keys, TYPES
from scan_asset import NativeAsset


def draw_triangles(uv,indices,fill, box):
    tri=uv[indices]; xy=tri[:,1:]-tri[:,:1];det=xy[:,0,0]*xy[:,1,1]-xy[:,0,1]*xy[:,1,0]
    keep=(np.abs(det)>0.15)&(tri.max(axis=1)>=box[:2]).all(axis=1)&(tri.min(axis=1)<=box[2:]).all(axis=1)
    tri=tri[keep];tri[det[keep]<0]=tri[det[keep]<0,::-1]; pts=np.rint(tri).astype(int).reshape(-1,6)
    return '<path fill="'+fill+'" d="'+''.join('M%d %dL%d %d %d %dZ'%tuple(row) for row in pts)+'"/>'


def main():
    args=sys.argv[sys.argv.index('--')+1:];source,scan,eid,dest=args[:4];dest=Path(dest);scan=Path(scan)
    if len(args) not in (4,5) or dest.suffix.lower()!='.svg' or dest.exists():raise ValueError('Expected a new SVG destination')
    def read(name):return json.loads((scan/name).read_text(encoding='utf8'))
    meta=read('scan.json');raw=read('run.json');ev=next(x for x in read('events.json') if x['id']==eid);w=read('witnesses.json')[eid]
    if ev['inputs']!=meta['inputs'] or file_hash(source)!=meta['inputs']['baseline'] or file_hash(scan/'topology.npz')!=raw['asset_manifest']['topology.npz']:
        raise ValueError('Evidence/asset fingerprint mismatch')
    t=int(args[4]) if len(args)==5 else w['peak']['frame']
    if not ev['source_span'][0]<=t<=ev['source_span'][1]:raise ValueError('Frame outside the event')
    with NativeAsset(source) as asset, np.load(scan/'topology.npz',allow_pickle=False) as top:
        if not np.array_equal(asset.faces,top['faces']) or not np.array_equal(asset.rest,top['rest']) or not np.array_equal(asset.patch_ids,top['patch_ids']):
            raise ValueError('Native source indexing or rest changed')
        v=asset.vertices(t);faces=asset.faces;mi=asset.mesh_ids;pa=asset.patch_ids;base=meta['singleton_subpatch_base']
        key=np.array([TYPES.index(w['classification']),ev['subject']['mesh_id'],ev['subject']['patch_id'],ev['target']['patch']['mesh_id'],ev['target']['patch']['patch_id']])
        def mask(m,p):
            return (mi==m)&((pa==p) if p<base else (np.arange(len(pa))==p-base))
        ms,mt=mask(*key[1:3]),mask(*key[3:5]);assert ms.any() and mt.any()
        solid=w['peak']['witness_type']=='strict_convex_enclosure'
        if solid:
            rr=read('frames.json')[t]['containments'];hit=next(r for r in rr if r['inner_mesh']==key[1] and r['outer_mesh']==key[3]);vtx=v[hit['closest_subject_vertex']];seg=np.array([[vtx,vtx]])
        else:
            with np.load(scan/'samples'/f'{t:06}.npz',allow_pickle=False) as z:
                keys,_=patch_keys(z['face_pairs'],z['bind_class'],mi,pa,base);seg=z['segments'][(keys==key).all(axis=1)]
        if not len(seg):raise ValueError('No face evidence at selected frame')
        css='<style>text{font-family:system-ui,sans-serif;fill:#193749}.small{font-size:15px;fill:#4f6878}.sub{font-size:19px;font-weight:650}</style>'
        art=['<svg xmlns="http://www.w3.org/2000/svg" width="1250" height="760" viewBox="0 0 1250 760">',css,'<rect width="1250" height="760" fill="#f3f6f7"/>']
        art+=['<text x="30" y="41" font-size="28" font-weight="700">原生蒙皮 · 面区证据（只读）</text>',f'<text x="31" y="70" class="small">{escape(eid)}　|　源帧 {t}（{t/asset.fps:.3f} s）　|　事件窗 {ev["source_span"][0]}–{ev["source_span"][1]}　|　{escape(w["classification"])}</text>']
        for k,(axis,zoom) in enumerate(((0,False),(0,True),(1,True))):
            x=25+410*k;y=120;box=np.array([x,y,x+380,y+467]); ext=np.ptp(v[:,[axis,2]],axis=0);sg=seg[:,:,[axis,2]]
            if zoom:
                focus=sg.reshape(-1,2);center=.5*(focus.max(axis=0)+focus.min(axis=0));span=np.maximum(np.ptp(focus,axis=0)*2.4,meta['scale_world']*.17)
            else:center=.5*(v[:,[axis,2]].min(axis=0)+v[:,[axis,2]].max(axis=0));span=ext*1.09
            s=min(380/max(span[0],1e-12),467/max(span[1],1e-12));off=np.array([x+190,y+233.5]);project=lambda u:(u-center)*[s,-s]+off;uv=project(v[:,[axis,2]]);su=project(sg)
            art.append(f'<text class="sub" x="{x}" y="103">{("全身 · X/Z", "局部 · X/Z", "局部 · Y/Z")[k]}</text><clipPath id="p{k}"><rect x="{x}" y="{y}" width="380" height="467"/></clipPath><rect x="{x}" y="{y}" width="380" height="467" rx="5" fill="#e0e7ea"/><g clip-path="url(#p{k})">')
            art.append(draw_triangles(uv,faces,'#b8c6cc',box));art.append(draw_triangles(uv,faces[mt],'#5a9aac',box));art.append(draw_triangles(uv,faces[ms],'#e4a279',box))
            if solid:art.append(f'<circle cx="{su[0,0,0]:.2f}" cy="{su[0,0,1]:.2f}" r="5" fill="#a20f56"/>')
            else:
                pth=''.join('M%.2f %.2fL%.2f %.2f'%tuple(b.flat) for b in su);art.append(f'<path d="{pth}" fill="none" stroke="#9b104d" stroke-width="3" stroke-linecap="round"/>')
            art.append('</g>')
        detail=('严格包含；圆点为内部网格上的见证顶点。' if solid else f'紫线：此帧该匿名区域对的 {len(seg)} 条相交线段。交线长度不是穿入深度。')
        art.extend([f'<text x="30" y="630" class="sub">{detail}</text>',f'<text x="30" y="665" class="small">橙色：mesh {key[1]} / patch {key[2]}　·　青色：mesh {key[3]} / patch {key[4]}　·　灰色：其余蒙皮。</text>',
                    '<text x="30" y="703" class="small">固定世界轴正投影，表面透视显示，不是视频机位；可显示被挡住的交线。扫描时不读取当前选择。</text></svg>'])
        with dest.open('x',encoding='utf8') as f:f.write(''.join(art))
    print('Saved read-only witness:',dest)

if __name__=='__main__':main()
