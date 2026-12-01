"""Blender worker for `v2r scan-surfaces`. Reads one animated scene and writes diagnostics to a private stage."""
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE));sys.path.insert(0,str(HERE.parents[1]))
from v2r.general_scan import scan_arrays, file_hash, save_json, digest


def run(source, out, limit):
    import bpy
    from scan_asset import NativeAsset
    source=Path(source);out=Path(out);source_before=file_hash(source)
    adapter=NativeAsset(source)
    try:
        adapter.write_asset(out)
        asset_parts={name:file_hash(out/name) for name in ('asset.json','topology.npz')}
        asset_parts['adapter_sha256']=file_hash(HERE/'scan_asset.py')
        sumry=scan_arrays(rest=adapter.rest,faces=adapter.faces,mesh_ids=adapter.mesh_ids,patch_ids=adapter.patch_ids,
                          local_faces=adapter.local_faces,vertices=adapter.vertices,frame_count=adapter.frame_count,
                          fps=adapter.fps,source_start=adapter.source_start,out=out,input_sha256=source_before,
                          asset_sha256=digest(asset_parts),candidate_limit=limit,
                          progress=lambda n,t: print(f'[scan] {n}/{t} sampled',flush=True))
        if file_hash(source)!=source_before:raise RuntimeError('Source changed during scan; do not publish this result')
        save_json(out/'run.json',{'version':1,'worker':'blender_native_read_only','blender_version':bpy.app.version_string,
                                  'source_filename':source.name,'source_bytes_sha256':source_before,
                                  'source_bytes_unchanged':True,'asset_manifest':asset_parts,'checksums':sumry['inputs']})
        # Only after committing numerical evidence within the private stage, replay the
        # actual sampled poses. No visual selection can affect the detector or prior hash.
        from v2r.scan_review import make_review
        make_review(out, out/'review.html', vertices=adapter.vertices)
    finally:
        adapter.close()
    print(f"[scan] complete: {sumry['frame_count']} frames, {sumry['face_count']} triangles; diagnostic only",flush=True)


if __name__=='__main__':
    path,out,limit=sys.argv[sys.argv.index('--')+1:];run(path,out,int(limit))
