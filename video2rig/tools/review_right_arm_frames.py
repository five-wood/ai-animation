"""Audit right-arm projections on actual decoded ladingwu frames; no fitting or video writes.

From the repository root, with video2rig dependencies:
    python video2rig/tools/review_right_arm_frames.py --reading-only
    python video2rig/tools/review_right_arm_frames.py
By default, use benchmark_right_arm's work/right_arm_155_rig_ranges/solutions.npz;
write figures/ next to it. Reading-only review uses its own output and needs no solve.
Frame ids are zero-based.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'video2rig'))
from v2r.read import split_views  # production splitter, including panel order and letterbox

F = 155
WINDOW = np.arange(140, 164)
DEFAULT_RUN = ROOT / 'work/right_arm_155_rig_ranges'
METHOD = dict(euler='Euler', estimated='Estimated cone', estimated_soft='Estimated cone + soft')
PAPER, INK, MUTED, ACCENT = '#f5f3ee', '#182b39', '#445763', '#006d78'
OBS, RAW, PRED, OUTLINE = '#ffca47', '#f69de7', '#43ede7', '#23303d'


class Typography:
    """Prefer bundled/environment CJK if found; otherwise English + Pillow's built-in font."""
    def __init__(self, root):
        candidates = [root / 'fonts' / 'NotoSansCJKsc-Regular.otf',
                      Path(os.environ.get('WINDIR', 'C:/Windows')) / 'Fonts' / 'msyh.ttc',
                      Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')]
        self.path = next((p for p in candidates if p.is_file()), None)
        self.cache = {}

    def txt(self, cn, en):
        return cn if self.path else en

    def font(self, size):
        if size not in self.cache:
            self.cache[size] = ImageFont.truetype(str(self.path), size) if self.path else ImageFont.load_default(size=size)
        return self.cache[size]

    def put(self, draw, xy, cn, en, size=18, color=INK):
        draw.text(xy, self.txt(cn, en), font=self.font(size), fill=color, anchor='lt')


def integer_xy(points):
    return np.round(np.asarray(points, float), 6).tolist()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def fits_reader_space(rd, joints, mirrors):
    """Infer effective calibration applied to saved arrays, not an undocumented fx or a new calibration."""
    src, raw, used = [rd[key] for key in ('uv_reader', 'uv_raw', 'uv')]
    calibrations, sources = [], []
    for v in range(src.shape[1]):
        x = src[:, v].reshape(-1, 2).astype(float)
        y = raw[:, v].reshape(-1, 2).astype(float)
        cx, cy = x.mean(0), y.mean(0)
        s = ((x - cx) * (y - cy)).sum() / np.square(x - cx).sum()
        d = cy - s * cx
        residual = np.linalg.norm(x * s + d - y, axis=-1).max()
        if not (s > 0 and residual < 0.002):
            raise ValueError(f'Cannot invert a uniform view-wise calibration, view={v}: {residual=}')
        calibrations.append(dict(scale=float(s), shift=d.tolist(), max_fit_px=float(residual),
                                 reader_equals_raw=bool(np.array_equal(x, y))))
        # Infer only the three requested solver labels, by exact saved-point equality.
        # A general nearest-neighbour assignment silently fails on nearly coincident arms.
        a = (used[:, v, joints] == raw[:, v, joints]).all(-1)
        b = (used[:, v, joints] == raw[:, v, mirrors]).all(-1)
        if not (a ^ b).all():
            raise ValueError(f'Cannot identify each right-arm input uniquely, view={v}')
        sources.append(np.where(a, np.asarray(joints), np.asarray(mirrors)))
    return calibrations, np.stack(sources, axis=1)


def reference_frame(rd, ids, joints):
    # res[T,K,V] is the saved check-stage ray residual, conf_fit[T,V,K] the solve weight.
    ray = rd['res'][ids][:, joints[1:], :]
    w = rd['conf_fit'][ids][:, :, joints[1:]]
    q = w.min(axis=(1, 2)); r = ray.max(axis=(1, 2))
    finite = np.isfinite(r) & np.isfinite(q) & (ray >= 0).all(axis=(1, 2))
    good = finite & (r <= 5)
    if not finite.any():
        raise ValueError('No finite reference candidates')
    # If no one passes the ray gate, return the best finite weight, labelled fallback.
    chosen = int(ids[np.argmax(np.where(good if good.any() else finite, q, -np.inf))])
    return chosen, dict(window=ids.tolist(), ray_gate_px=5, gate_points='E,W x both views',
                        rank_by='max min(conf_fit for E,W x both views); earliest tie',
                        eligible=ids[good].tolist(), fallback=not bool(good.any()), selected=chosen,
                        candidates={str(f): dict(min_weight=float(q[i]), max_ray_px=float(r[i]))
                                    for i, f in enumerate(ids)})


def decode(source, ids, summary, studio):
    ids = set(ids); cap = cv2.VideoCapture(str(source))
    if not cap.isOpened(): raise ValueError(f'Cannot open {source}')
    frames, all_boxes, hashes = {}, {}, {}
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS)); count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if count != summary['frames'] or abs(fps - summary['fps']) > 1e-4:
            raise ValueError('The source and cached reading have different timing')
        for f in range(max(ids) + 1):
            ok, bgr = cap.read()
            if not ok: raise ValueError(f'Cannot decode frame {f}')
            if f not in ids: continue
            panels, boxes = split_views(bgr, summary['split_x'], studio, summary['swap'])
            boxes = [dict(b, nw=round((b['x1'] - b['x0']) * b['scale']), nh=round(bgr.shape[0] * b['scale'])) for b in boxes]
            # Verify the content area actually equals the resized source rectangle in production.
            for panel, b in zip(panels, boxes):
                x, y = b['ox'], b['oy']; original = bgr[:, b['x0']:b['x1']]
                resized = cv2.resize(original, (b['nw'], b['nh']), interpolation=cv2.INTER_AREA)
                if not np.array_equal(resized, panel[y:y + b['nh'], x:x + b['nw']]):
                    raise ValueError('Letterbox geometry does not match the production splitter')
            if all_boxes and boxes != all_boxes: raise ValueError('Moving split requires per-frame coordinates')
            all_boxes = boxes
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB); frames[f] = Image.fromarray(rgb)
            import hashlib
            hashes[str(f)] = hashlib.sha256(rgb.tobytes()).hexdigest()
    finally: cap.release()
    return frames, all_boxes, dict(width=frames[F].width, height=frames[F].height, frames=count, fps=fps,
                                  rgb24_sha256=hashes)


def to_original(pts, v, cal, box, height, space='solver'):
    """Map studio/solver px to original video px (NOT half-local px). No relabelling of projections.

    Decoder / crop matrices define coordinates in pixel-edge space; use integer resize extent
    rather than nominal scale for nonintegral rounded output. For this clip the resize is 1:1.
    """
    p = np.asarray(pts, dtype=float)
    if space == 'solver': p = (p - cal[v]['shift']) / cal[v]['scale']
    b = box[v]; sx, sy = b['nw'] / (b['x1'] - b['x0']), b['nh'] / height
    return (p - [b['ox'], b['oy']]) / [sx, sy] + [b['x0'], 0]


def load_predictions(path, frames, rd, joints):
    with np.load(path, allow_pickle=False) as sol:
        ids = sol['frames']; jj = sol['joints']
        if not (np.array_equal(ids, frames) and np.array_equal(jj, joints)):
            raise ValueError(f'Wrong frame range / joint order: {ids=}, {jj=}')
        expected = rd['uv'][ids]; expected_w = rd['conf_fit'][ids]
        # Explicitly support both full-rig and arm-only archives; verify against canonical arrays.
        if sol['uv'].shape[2] == 3:
            expected = expected[:, :, joints]; expected_w = expected_w[:, :, joints]
        if sol['uv'].shape != expected.shape or not np.allclose(sol['uv'], expected, rtol=0, atol=1e-4):
            raise ValueError('solutions.uv does not match the post-swap solver observations')
        if sol['weights'].shape != expected_w.shape or not np.allclose(sol['weights'], expected_w, rtol=0, atol=1e-6):
            raise ValueError('solutions.weights does not match conf_fit')
        modes = {k[5:] for k in sol.files if k.startswith('pred_')}
        if modes not in ({'euler', 'estimated'}, set(METHOD)):
            raise ValueError(f'Expected Euler and estimated cone fits (optionally estimated_soft); found {sorted(modes)}')
        answer = {}
        for mode in METHOD:
            if mode not in modes: continue
            p = sol['pred_' + mode]
            if p.shape != expected.shape or not np.isfinite(p).all(): raise ValueError(f'Invalid prediction: {mode}')
            answer[mode] = p[:, :, joints] if p.shape[2] != 3 else p
    return answer


def roi(chains, b, height, aspect=1.95, minwidth=270):
    p = np.concatenate(chains, axis=0); lo, hi = p.min(0), p.max(0)
    w = math.ceil(max(minwidth, hi[0] - lo[0] + 74, (hi[1] - lo[1] + 60) * aspect))
    w = min(w, b['x1'] - b['x0'], int(height * aspect)); h = round(w / aspect)
    x = int(np.clip(round((lo[0] + hi[0] - w) / 2), b['x0'], b['x1'] - w))
    y = int(np.clip(round((lo[1] + hi[1] - h) / 2), 0, height - h))
    if ((p < [x, y]) | (p >= [x+w, y+h])).any(): raise ValueError('Source ROI clips a projected point')
    return (x, y, x+w, y+h)


def chain(draw, pts, color, dashed=False, tags=False, typ=None):
    # Draw at 2x the output-cell resolution, then antialias; dark outlines keep gold/cyan visible on white fur.
    w = 4; q = [tuple(p) for p in pts]
    for p, n in zip(pts[:-1], pts[1:]):
        d = n - p; length = np.linalg.norm(d)
        if length < .01: continue
        for a in (np.arange(0, length, 22) if dashed else [0]):
            e = min(length, a + 12) if dashed else length
            seg = [tuple(p + d * a / length), tuple(p + d * e / length)]
            draw.line(seg, fill=OUTLINE, width=w+4); draw.line(seg, fill=color, width=w)
    for i, (x, y) in enumerate(q):
        r = 11 if dashed else 7
        if dashed:
            draw.ellipse((x-r,y-r,x+r,y+r), outline=OUTLINE, width=6)
            draw.ellipse((x-r+1,y-r+1,x+r-1,y+r-1), outline=color, width=3)
        else:
            draw.polygon([(x,y-r),(x+r,y),(x,y+r),(x-r,y)], fill=color, outline=OUTLINE, width=2)
        if tags:
            draw.text((x+13,y-31),'SEW'[i],fill=color,font=typ.font(26),anchor='lt',stroke_width=3,stroke_fill=OUTLINE)


def image_cell(frame, rectangle, wh, types, typ):
    w, h = wh; x,y,x1,y1=rectangle
    im=frame.crop(rectangle).resize((w*2,h*2),Image.Resampling.LANCZOS); d=ImageDraw.Draw(im)
    for pts,color,dashed,tags in types:
        p=(np.asarray(pts)-[x,y])*[2*w/(x1-x),2*h/(y1-y)]
        chain(d,p,color,dashed,tags,typ)
    return im.resize((w,h),Image.Resampling.LANCZOS)


def header(draw, typ, width, number, cn, en, sub_cn, sub_en):
    draw.rectangle((0,0,width,7), fill=ACCENT)
    typ.put(draw,(24,20),number,number,15,ACCENT)
    typ.put(draw,(24,44),cn,en,29)
    typ.put(draw,(24,90),sub_cn,sub_en,18,MUTED)


def source_board(out, frames, boxes, src, used, cuts, typ, weights, source_ids):
    im=Image.new('RGB',(1140,1088),PAPER); d=ImageDraw.Draw(im)
    header(d,typ,im.width,'01   /   IMAGE AUDIT', '第 155 帧　原片与读取链', 'Frame 155   |   Source & reader identity',
           '原片（帧号从 0 起）　左：front 相机　右：side 相机；相机名不代表角色此时面向镜头。',
           'Source frame (0-based). Camera names refer to the studio, not the character\'s current orientation.')
    for v,(cn,en) in enumerate([('前视','FRONT'),('侧视','SIDE')]):
        x=24+v*557; b=boxes[v]; f=frames[F]
        typ.put(d,(x,130),f'{cn}  /  完整半幅 · 无标记',f'{en}   /   Full half, no overlays',19)
        # Contain, never stretch, the full source half. All headers outside original content.
        half=f.crop((b['x0'],0,b['x1'],f.height)); half.thumbnail((536,421),Image.Resampling.LANCZOS)
        d.rectangle((x,158,x+535,578),fill='#e4e4df'); im.paste(half,(x+(536-half.width)//2,158))
        typ.put(d,(x,596),f'{cn}  /  放大：读取器原始右标签 vs 求解输入',f'{en}   /   Raw right vs solver input (enlarged)',18)
        layers=[(src[F,v],RAW,True,False),(used[F,v],OBS,True,True)]
        # Raw-before-swap and same-position used reads are indistinguishable: declare this in labels rather than jitter.
        im.paste(image_cell(f,cuts[v],(536,275),layers,typ),(x,623))
        ids='/'.join(map(str,source_ids[F,v])); w=weights[F,v]
        typ.put(d,(x,912),f'求解 S/E/W ← 原始通道 {ids}',f'Solver S/E/W <- original reader channels {ids}',19)
        typ.put(d,(x,944),f'拟合权重　S {w[0]:.3f}　E {w[1]:.3f}　W {w[2]:.3f}',f'Fit weight:  S {w[0]:.3f}    E {w[1]:.3f}    W {w[2]:.3f}',17,MUTED)
    d.line((24,986,1114,986),fill='#b1b9b8',width=1)
    typ.put(d,(24,1001),'金环：求解使用的观测　　粉环：原始右标签（前视完全重合）　　S 肩 / E 肘 / W 腕',
            'Gold ring = solver observation; pink ring = raw right label (front coincides).   S shoulder / E elbow / W wrist.',18)
    typ.put(d,(24,1038),'标记是骨骼关节点的像素投影，不是可见皮肤上的人工真值。','#155 points are skeletal landmarks, not manually verified skin-surface labels.',17,MUTED)
    im.save(out/'fig01_source_reader.png')


def comparison_board(out, frames, v, obs, pred, cut, typ, weights, res):
    frame=frames[F]; left=(v==0); num=2+v; cn,en=('前视','FRONT') if left else ('侧视','SIDE')
    rows = (2 + len(pred) + 1) // 2
    footer = 143 + rows * 319
    im=Image.new('RGB',(1140,footer+96),PAPER); d=ImageDraw.Draw(im)
    header(d,typ,im.width,f'0{num}   /   IMAGE AUDIT',f'第 155 帧　{cn}相机：{len(pred)} 组解',f'Frame 155   |   {en} camera: {len(pred)} solves',
           '同一幅原片、同一裁切与比例。金色虚线 / 圆环：读点；青色实线 / 菱形：投影。',
           'Identical source crop & scale. Gold dashed/rings = observed. Cyan solid/diamonds = projected.')
    names=[('01　原片局部（无覆盖）','01   Source (untouched)'),('02　仅显示读点','02   Observations only')]+[(f'0{i+3}　{METHOD[m]}',f'0{i+3}   {METHOD[m]}') for i,m in enumerate(pred)]
    layers=[[],[(obs,OBS,True,True)]]+[[(obs,OBS,True,False),(pred[m],PRED,False,False)] for m in pred]
    for i,((cn1,en1),types) in enumerate(zip(names,layers)):
        x=24+(i%2)*557; y=130+(i//2)*319
        typ.put(d,(x,y),cn1,en1,19); im.paste(image_cell(frame,cut,(536,275),types,typ),(x,y+31))
    d.line((24,footer,1114,footer),fill='#b1b9b8',width=1)
    w=weights; e=res
    typ.put(d,(24,footer+18),f'该视图肘 / 腕：拟合权重 {w[1]:.3f} / {w[2]:.3f}；读点三角化残差 {e[1]:.2f} / {e[2]:.2f} px。',
            f'Elbow / wrist here: fit weight {w[1]:.3f} / {w[2]:.3f}; observed triangulation residual {e[1]:.2f} / {e[2]:.2f} px.',17)
    typ.put(d,(24,footer+56),'接近金环只说明贴合观测；不单独证明关节落在真实位置。',
            'Closeness to a ring measures fit to a reading, not anatomical ground truth.',17,MUTED)
    im.save(out/f'fig0{num}_f155_{en.lower()}.png')


def reference_board(out, frames, ref, obs, pred, cuts, neighbor_cuts, ref_meta, typ):
    im=Image.new('RGB',(1504,1094),PAPER); d=ImageDraw.Draw(im)
    stats=ref_meta['candidates'][str(ref)]; accepted=len(ref_meta['eligible'])
    q=stats['min_weight']; ray=stats['max_ray_px']; flag='回退' if ref_meta['fallback'] else '通过'
    header(d,typ,im.width,'04   /   IMAGE AUDIT',f'第 {ref} 帧　双视图高权重参照',f'Frame {ref}   |   Two-view reference',
           f'筛选 {flag}：24 帧中 {accepted} 帧满足肘腕双视图残差均 ≤ 5 px；所选帧肘腕权重下限 {q:.3f}，肘腕最大残差 {ray:.2f} px。',
           f'Gate: {accepted}/24 pass both views at E/W (<=5 px). Selected min E/W weight {q:.3f}, max E/W ray {ray:.2f} px. Fallback: {ref_meta["fallback"]}.')
    for v,(cn,en) in enumerate([('前视','FRONT'),('侧视','SIDE')]):
        y=140+v*206
        cell = (im.width - 48) // (1 + len(pred))
        for i,m in enumerate([None,*pred]):
            x=24+i*cell; title=METHOD[m] if m else typ.txt('仅读点','Read only'); typ.put(d,(x,y),f'{cn} / {title}',f'{en} / {title}',17)
            types=[(obs[ref,v],OBS,True,not m)] + ([(pred[m][v],PRED,False,False)] if m else [])
            im.paste(image_cell(frames[ref],cuts[v],(280,144),types,typ),(x,y+30))
    typ.put(d,(24,536),'相邻三帧　同一视图固定取景、不画任何标记', 'Three adjacent frames   |   Fixed source crop per view, no overlays',24)
    typ.put(d,(24,579),'连续画面可提示快速转身和遮挡，不把相邻帧当作第 155 帧真值。',
            'Adjacent frames show the turn and occlusion; they are not #155 ground truth.',17,MUTED)
    for v,(cn,en) in enumerate([('前视','FRONT'),('侧视','SIDE')]):
        y=622+v*220
        for i,f in enumerate([F-1,F,F+1]):
            x=24+i*489; typ.put(d,(x,y),f'{cn} / {f}',f'{en} / {f}',18)
            im.paste(image_cell(frames[f],neighbor_cuts[v],(452,166),[],typ),(x,y+29))
    im.save(out/'fig04_reference_context.png')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--video',type=Path,default=ROOT/'ladingwu.mp4'); ap.add_argument('--cache',type=Path,default=ROOT/'work/maxkeys/m11101_tex_ladingwu')
    ap.add_argument('--solutions', type=Path, default=DEFAULT_RUN/'solutions.npz', help='archive from benchmark_right_arm')
    ap.add_argument('--out', type=Path, help='new or empty directory (default: figures next to --solutions, or work/right_arm_155_reader_only)')
    ap.add_argument('--reading-only',action='store_true',help='Publish original + reader-only plate; no fitted archive needed.')
    args=ap.parse_args()
    out = args.out or (ROOT/'work/right_arm_155_reader_only' if args.reading_only else args.solutions.parent/'figures')
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        ap.error('choose a new or empty output directory')
    rig,studio,summary=[read_json(args.cache/(n+'.json')) for n in ('rig','studio','summary')]
    if args.video.name!=Path(summary['source_video']).name: raise ValueError('Source basename differs from run summary')
    names=[k['name'] for k in rig['keypoints']]; joints=[names.index('Bip001 R '+n) for n in ('UpperArm','Forearm','Hand')]
    mirrors=[rig['keypoints'][j]['mirror'] for j in joints]
    with np.load(args.cache/'reading.npz',allow_pickle=False) as a:
        rd={k:a[k] for k in ('uv_reader','uv_raw','uv','res','conf_fit')}
    if rd['uv'].shape[:3]!=(summary['frames'],len(studio['cams']),len(names)): raise ValueError('Mismatched reading shape')
    cal,sources=fits_reader_space(rd,joints,mirrors); ref,ref_meta=reference_frame(rd,WINDOW,joints)
    inspected=sorted({F-1,F,F+1,ref}); frames,boxes,vid=decode(args.video,inspected,summary,studio)
    typ=Typography(ROOT); h=vid['height']; uv=rd['uv'][:, :, joints]; w=rd['conf_fit'][:,:,joints]; ray=rd['res'][:,joints].transpose(0,2,1)
    def original(pts,space='solver'):
        return np.stack([to_original(pts[:,v],v,cal,boxes,h,space) for v in range(2)],axis=1)
    src=original(rd['uv_reader'][:,:,joints],'reader'); used=original(uv)
    direct=np.take_along_axis(original(rd['uv_reader'],'reader'),sources[...,None],axis=2)
    closing=np.linalg.norm(used-direct,axis=-1).max()
    if closing>0.002: raise ValueError(f'Failed post-swap inverse calibration vs direct reader source: {closing}')
    pred=({} if args.reading_only else {k:original(p) for k,p in load_predictions(args.solutions,WINDOW,rd,joints).items()})
    def data_at(f):
        return {k:values[f-int(WINDOW[0])] for k,values in pred.items()}
    def make_cut(f,v):
        return roi([src[f,v],used[f,v]]+[p[v] for p in data_at(f).values()],boxes[v],h)
    cuts={f:[make_cut(f,v) for v in range(2)] for f in [F,ref]}
    near=[roi([src[f,v] for f in [F-1,F,F+1]]+[used[f,v] for f in [F-1,F,F+1]],boxes[v],h,aspect=452/166,minwidth=343) for v in range(2)]
    out.mkdir(parents=True, exist_ok=True)
    frames[F].save(out/'source_f155.png')
    source_board(out,frames,boxes,src,used,cuts[F],typ,w,sources)
    if pred:
        for v in range(2): comparison_board(out,frames,v,used[F,v],{k:p[v] for k,p in data_at(F).items()},cuts[F][v],typ,w[F,v],ray[F,v])
        reference_board(out,frames,ref,used,data_at(ref),cuts[ref],near,ref_meta,typ)
    audit=dict(frame_numbering='zero-based source presentation frames',source=args.video.name,decoder='cv2.VideoCapture, sequential read (same as v2r.read.read_video_frames)',
               source_video=vid, cache=args.cache.name, cache_solver=summary['solver'], reviewed_modes=list(pred), view_order=[c['name'] for c in studio['cams']],
               split_x=summary['split_x'],swap_views=summary['swap'],studio_panel_wh=[studio['panel_w'],studio['panel_h']],
               production_boxes=boxes,source_to_panel_pixel_check='content area equals source half resized by cv2.INTER_AREA, all reviewed frames/views',
               effective_reader_to_solver_calibration=cal,calibration_derivation='least-squares common scale + xy shift: uv_reader -> uv_raw, all frames/joints per view; no claim about whether disabled or judged unnecessary',
               xy_mapping='solver uv -> inverse effective calibration -> subtract letterbox offset -> undo resizing (rounded output extents) -> add original half x0',
               permutation_check='exact equality of each saved solver right marker with either original right or mirrored left in uv_raw across all frames/views; ambiguous matches rejected. No second permutation on predictions.',
               inverse_vs_direct_reader_max_error_source_px=float(closing), arm_joints=joints, mirror_joints=mirrors,
               all_arm_swapped_frames_by_view={studio['cams'][v]['name']:np.where(np.any(sources[:,v]!=joints,axis=-1))[0].tolist() for v in range(2)},
               summary_all_limb_swaps=summary['check']['label_swaps_fixed'],reference_rule=ref_meta,
               original_xy_convention='full original 1280x720 for this clip, origin top-left, +x right, +y down; crops (left,top,right,bottom), right/bottom exclusive',
               figure_crops_full_source_xyxy={str(f):cuts[f] for f in cuts},neighbor_fixed_crops=near,
               reading_only=bool(args.reading_only),frames={})
    for f in inspected:
        record=[]
        for v,c in enumerate(studio['cams']):
            record.append(dict(view=c['name'],solver_to_raw_label=sources[f,v].tolist(), original_right_label_xy=integer_xy(src[f,v]),
                               observed_solver_xy=integer_xy(uv[f,v]), observed_full_source_xy=integer_xy(used[f,v]),
                               conf_fit=w[f,v].tolist(),check_stage_ray_residual_px=ray[f,v].tolist(),
                               prediction_full_source_xy={k:integer_xy(p[v]) for k,p in data_at(f).items()}))
        audit['frames'][str(f)]=record
    (out/'image_coordinates.json').write_text(json.dumps(audit,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf-8')
    print(f'Frame {F}, reference {ref} ({len(ref_meta["eligible"])} pass), {closing=:g} px; output {out}')


if __name__=='__main__':
    main()
