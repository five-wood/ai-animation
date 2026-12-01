"""Presentation-only add-on for the worked rabbit example; not part of scan detection.
Encode a small WebP for each verified B frame. Bind the video, camera, clock and native
surface landmarks to this scan before permitting footage under geometry overlays. The
numerical viewer also works on other rigs with *no* photos, camera, bookmarks or OpenCV.
"""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np


def load(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2]);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    if a.out.exists() or a.out.is_symlink():raise FileExistsError(a.out)
    r=a.root;pl=r/'work/rabbit-ab-plates';q=r/'work/surface_scan_verified';sc=q/'character_full';scan=load(sc/'scan.json');asset=load(sc/'asset.json');old=load(pl/'validation.json');checks=load(pl/'delivery_validation.json');rpt=load(pl/'render_report.json');source=pl/'B_refined.mp4';camfile=pl/'camera.json';cam=load(camfile);ab=load(r/'work/rabbit-motion-compare/plate-audit.json')['sha256'];T=scan['frame_count']
    if not (checks['B_zip_equals_delivered_motion'] and checks['status']=='pass' and sha(source)==ab['B']==rpt['cases']['B']['file_sha256'] and sha(camfile)==ab['camera'] and
            checks['same_file_sha256']==ab['B_motion']==sha(r/'work/mujoco_trial/rabbit_delivery/motion.npz') and scan['inputs']['baseline']==sha(Path(asset['source']))):
        raise ValueError('Frozen source/footage/calibration failed identity checks')
    clip=cv2.VideoCapture(str(source)); images=[]
    try:
        if not clip.isOpened() or int(clip.get(cv2.CAP_PROP_FRAME_COUNT))!=T or abs(clip.get(cv2.CAP_PROP_FPS)-scan['fps'])>1e-5:raise ValueError('Different video clock')
        for _ in range(T):
            ok,im=clip.read()
            if not ok or im.shape[:2]!=(cam['height'],cam['width']):raise ValueError('Different camera raster')
            # Keep original calibration coordinates. Each photo is isotropically resized;
            # the viewer maps them via native camera width/height, never event-by-event.
            im=cv2.resize(im,(648,720),interpolation=cv2.INTER_AREA);ok,encoded=cv2.imencode('.webp',im,[cv2.IMWRITE_WEBP_QUALITY,78]);assert ok
            images.append(base64.b64encode(encoded).decode('ascii'))
        if clip.read()[0]:raise ValueError('Extra undecoded input frames')
    finally:clip.release()
    source_meshes=old['evaluated_meshes'];mesh_by_name={m['name']:m for m in asset['meshes']}; old_idx=[];native_idx=[];off=0
    if set(mesh_by_name)!={m['name'] for m in source_meshes}:raise ValueError('Source mesh names differ')
    for m in source_meshes:
        this=mesh_by_name[m['name']];count=m['vertices'];assert count==this['vertices']
        ids=np.linspace(0,count-1,min(56,count),dtype=int);old_idx.extend((off+ids).tolist());native_idx.extend((this['vertex_offset']+ids).tolist());off+=count
    rendered=np.load(pl/'cache/B_skin.npy',mmap_mode='r',allow_pickle=False);assert rendered.shape[:2]==(T,off)
    gt=load(q/'validation/verification.json')['post_scan_development_oracle']['results']['16']; oracle=load(q/'validation/frame16_segments.json');assert gt['matched']==gt['independent_oracle_count']==len(oracle)
    reference_image=(q/'validation/rabbit_frame_16.png').read_bytes();
    rr={'schema':'v2r.frame-review-extras/1','inputs':scan['inputs'],
        'plates':{'fps':scan['fps'],'mime':'image/webp','camera':cam,'images':images,'sourceMovieSHA256':ab['B'],'cameraSHA256':ab['camera']},
        'registration':{'vertex_ids':native_idx,'world_sample':rendered[:,old_idx,:3].astype(float).tolist()},
        'bookmark':{'label':'案例：兔子右手与背心','frame':16,'events':gt['blind_patch_events'],'segments':oracle,
                    'referencePng':base64.b64encode(reference_image).decode('ascii')},
        'provenance':'photographs are independent indexed frames from the frozen B camera; bookmark is post-scan grading only'}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open('x',encoding='utf8') as f:json.dump(rr,f,ensure_ascii=False,separators=(',',':'),allow_nan=False)
    print(f'{T} independent photos; {len(native_idx)} projected surface registration samples per frame; {len(oracle)} oracle lines')

if __name__=='__main__':main()
