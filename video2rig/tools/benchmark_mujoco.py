"""Reproducible paired real-clip trial; no model inference, default pipeline changes or deployment.

From the checkout root (with numpy, scipy, Pillow and the optional MuJoCo bridge):
    python -B video2rig/tools/benchmark_mujoco.py --case both --audit-only
    python -B video2rig/tools/benchmark_mujoco.py --case both --run ab_01 --preview-glb --source-image

Every run reserves a NEW directory under work/mujoco_trial. Byte-identical archived
inputs and explicit, pre-fit fixtures are required. A = source temporal motion; B = one
refine call, same rig/FPS/observations. A plant proposal is NOT measured ground truth.
"""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# Don't litter source or optional dependency directories with interpreter caches.
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS.parent))
# These are small CPU problems. Do not change this process's thread counts after import.
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_key] = '1'

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.distance import pdist
from scipy.spatial.transform import Rotation


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def checked_input(spec):
    name, expected = spec
    path = (ROOT / name).resolve(strict=True)
    if not path.is_relative_to(ROOT) or digest(path) != expected:
        raise ValueError(f'Input fingerprint mismatch: {name}; do not silently mix clips/versions')
    return path


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def dump(path, value):
    with path.open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write('\n')


def arrays(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def stats(a):
    x = np.asarray(a, dtype=float).ravel()
    if not np.isfinite(x).all():
        raise ValueError('Nonfinite metric: refusing to discard samples after seeing a fit')
    return {'n': x.size, **dict(zip(('median', 'p90', 'max'),
                                    map(float, np.percentile(x, [50, 90, 100])) if x.size else [None]*3))}


def per_frame_percentile(values, mask, p):
    # All-absent frames remain gaps. Do not introduce zero errors into the curves.
    return np.array([np.percentile(row[m], p) if np.any(m) else np.nan for row, m in zip(values, mask)])


def masks(fix, rig, studio, reading):
    uv = np.asarray(reading['uv'], dtype=float)
    key = 'conf_fit' if 'conf_fit' in reading else 'conf'
    conf = np.asarray(reading[key], dtype=float)
    T, K = fix['frames'], len(rig['keypoints'])
    if len(studio['cams']) != 2 or uv.shape != (T, 2, K, 2) or conf.shape != uv.shape[:-1]:
        raise ValueError('Expected exactly two panel-local views, matching the rig and source frames')
    ok = np.isfinite(uv).all(-1) & np.isfinite(conf) & (conf >= fix['dual_view_conf_min'])
    for v, cam in enumerate(studio['cams']):
        wh = [cam['w'], cam['h']]
        ok[:, v] &= ((uv[:, v] >= 0) & (uv[:, v] < wh)).all(-1)
    return ok.all(axis=1), key


def project(studio, points):
    out = []
    for cam in studio['cams']:
        xyz = points @ np.asarray(cam['R']).T + cam['t']
        uvd = xyz @ np.asarray(cam['K']).T
        if not np.isfinite(uvd).all() or (uvd[..., 2] <= 0).any():
            raise ValueError('Nonfinite or behind-camera prediction: do NOT drop or redefine mask')
        out.append(uvd[..., :2] / uvd[..., 2:])  # panel-local; do not add camera.x0
    return np.stack(out, axis=1)


def rig_fk(rig, motion):
    bones, kps = rig['bones'], rig['keypoints']
    W = np.asarray(rig['world_matrix']); M = np.array([b['rest'] for b in bones]); T = len(motion['kp'])
    q = np.asarray(motion['quat'], float); norm = np.linalg.norm(q, axis=-1)
    if not np.isfinite(norm).all() or np.max(np.abs(norm - 1)) > 2e-4:
        raise ValueError('Missing or invalid source quaternion')
    R = Rotation.from_quat(q.reshape(-1, 4)[:, [1, 2, 3, 0]]).as_matrix().reshape(T, len(bones), 3, 3)
    local = np.broadcast_to(np.eye(4), (T, len(bones), 4, 4)).copy()
    local[..., :3, :3] = R
    world = np.empty_like(local)
    for i, b in enumerate(bones):
        parent = b['parent']
        if not -1 <= parent < i:
            raise ValueError('Bones must be a parent-first hierarchy')
        base = motion['G'] @ W @ M[i] if parent < 0 else world[:, parent] @ np.linalg.solve(M[parent], M[i])
        world[:, i] = base @ local[:, i]
    kp = []
    for k in kps:
        bone = k['bone']; typ = k['type']
        loc = k['local'] if typ == 'offaxis' else [0, k.get('tail_len', bones[bone]['length']) if typ == 'tail' else 0, 0]
        kp.append((world[:, bone] @ [*loc, 1])[:, :3])
    return world, np.stack(kp, axis=1)


def load_case(name):
    fixture_path = TOOLS / 'fixtures' / f'mujoco_{name}.json'
    fix = read_json(fixture_path); cfg = fix['config']
    paths = {k: checked_input(v) for k, v in fix['inputs'].items()}
    rig, studio, source, reading = read_json(paths['rig']), read_json(paths['studio']), arrays(paths['motion']), arrays(paths['reading'])
    T = fix['frames']; names = [k['name'] for k in rig['keypoints']]; F = list(cfg['feet'])
    if not (len(names) == len(set(names)) and source['kp'].shape == (T, len(names), 3) and np.shape(source['fps']) == () and float(source['fps']) == fix['fps']):
        raise ValueError('Input rig/NPZ/timebase mismatch')
    if not all(abs(z * cfg['meters_per_unit'] - cfg['ground_z_m']) < 1e-8 for z in (rig['ground_z'], studio['ground_z'], rig['bbox'][0][2])):
        raise ValueError('Configured ground is not this rig/studio reference plane')
    foot_ids = [names.index(p) for p in F]
    for p, k in zip(F, foot_ids):
        z = rig['keypoints'][k]['rest_world'][2]
        if cfg['feet'][p] != round((z - rig['ground_z']) * cfg['meters_per_unit'], 3):
            raise ValueError(f'Sphere-radius rule disagrees for {p}')
    plant = np.zeros((T, len(F)), bool)
    for ev in cfg['contacts']:
        p, a, b = ev['point'], ev['start'], ev['end']
        if ev['state'] != 'plant' or not 0 <= a <= b < T or plant[a:b+1, F.index(p)].any():
            raise ValueError(f'Invalid inclusive source interval: {ev}')
        plant[a:b+1, F.index(p)] = True
    if name == 'rabbit':
        evidence = read_json(paths['evidence'])
        observed = [{'point': f'Bip001 {side} Foot', 'start': v['start'], 'end': v['end'], 'state': 'plant'}
                    for side, evs in evidence['feet'].items() for v in evs if v['kind'] == 'planted']
        if (evidence['reviewed'] is not False or evidence['source_fps'] != fix['fps'] or evidence['frames'] != T or observed != cfg['contacts']):
            raise ValueError('Secondary fixture must use ALL archived unreviewed auto plant spans verbatim')
    mask, conf_key = masks(fix, rig, studio, reading)
    if not mask.any():
        raise ValueError('No paired image evidence at the prespecified gate')
    _, fk_kp = rig_fk(rig, source)
    fkerr = float(np.linalg.norm(fk_kp - source['kp'], axis=-1).max())
    if fkerr > rig['size'] * 1e-4:
        raise ValueError(f'Source quaternion/rig/NPZ mismatch: max FK distance = {fkerr}')
    audit = dict(fixture_sha256=digest(fixture_path), inputs=fix['inputs'], frames=T, fps=fix['fps'], sample_span_s=(T-1)/fix['fps'],
                 bones=len(rig['bones']), kp_count=len(names), views=[c['name'] for c in studio['cams']],
                 conf_field=conf_key, gate_min_in_both_views=fix['dual_view_conf_min'], all_frame_points=mask.size,
                 selected_frame_points=int(mask.sum()), selected_view_residuals=int(2*mask.sum()),
                 edited_candidate_frames=int(plant.any(1).sum()), source_fk_max_world_units=fkerr,
                 feet={p: dict(keypoint=k, type=rig['keypoints'][k]['type'], bone=rig['keypoints'][k]['bone'],
                               rest_world_z=rig['keypoints'][k]['rest_world'][2], radius_m=cfg['feet'][p],
                               dual_view_frames=int(mask[:, k].sum()), proposed_frames=int(plant[:, j].sum()),
                               dual_view_frames_in_own_spans=int((mask[:, k] & plant[:, j]).sum()))
                       for j, (p, k) in enumerate(zip(F, foot_ids))})
    return fix, rig, studio, source, reading, mask, foot_ids, plant, audit, paths


def clearance_summary(clear_mm):
    # Denominator includes zeros: combining point-samples, not claiming any ground-truth penetrations.
    x = clear_mm.ravel(); depth = np.maximum(0., -x)
    return {'samples': len(x), 'below_plane_samples': int((x < 0).sum()), 'mean_depth_mm': float(depth.mean()) if len(x) else None,
            'max_depth_mm': float(depth.max()) if len(x) else None, 'signed_clearance_mm': stats(x)}


def branch(fix, rig, studio, motion, reading, mask, ids, plant):
    cfg = fix['config']; pts = np.asarray(motion['kp'], float); units_mm = cfg['meters_per_unit'] * 1000
    px = project(studio, pts); errs = np.linalg.norm(px - reading['uv'], axis=-1)
    mask_v = np.broadcast_to(mask[:, None, :], errs.shape)
    active = plant.any(axis=1); F = list(cfg['feet']); views = [x['name'] for x in studio['cams']]
    clear = (pts[:, ids, 2]*cfg['meters_per_unit'] - cfg['ground_z_m'] - np.array(list(cfg['feet'].values()))) * 1000
    def images(included):
        m = mask & included[:, None]; mv = np.broadcast_to(m[:, None], errs.shape)
        return {'selected_frame_points': int(m.sum()), 'pooled_views_px': stats(errs[mv]),
                'per_view_px': {v: stats(errs[:, i][m]) for i, v in enumerate(views)}}
    result = dict(reprojection={'full_clip': images(np.ones_like(active)), 'any_plant_frame': images(active)},
                  possible_proxy_penetration={'full_clip_all_feet': clearance_summary(clear),
                      'any_plant_frame_all_feet': clearance_summary(clear[active]), 'named_plant_foot_samples': clearance_summary(clear[plant]),
                      'by_foot_full_clip': {p: clearance_summary(clear[:, j]) for j, p in enumerate(F)}}, events=[])
    drift_curves = np.full(clear.shape, np.nan)
    for ev in cfg['contacts']:
        a, b, p = ev['start'], ev['end'], ev['point']; j = F.index(p); k = ids[j]; sl = slice(a, b+1)
        xy = pts[sl, k, :2]*units_mm; rel = xy - xy[0]; d = np.linalg.norm(rel, axis=1)
        drift_curves[sl, j] = d
        use = np.broadcast_to(mask[sl, k, None], (len(xy), 2))
        result['events'].append(dict(**ev, frames=len(xy), dual_view_foot_frames=int(mask[sl,k].sum()),
            paired_foot_reprojection_px=stats(errs[sl, :, k][use]), clearance=clearance_summary(clear[sl, j]),
            max_xy_from_own_first_mm=float(d.max()), xy_diameter_mm=float(pdist(xy).max()) if len(xy)>1 else 0.,
            xy_path_mm=float(np.linalg.norm(np.diff(xy, axis=0), axis=-1).sum()),
            end_xy_from_own_first_mm=float(d[-1]), first_center_world_mm=(pts[a,k]*units_mm).tolist()))
    curve = dict(px_p50=per_frame_percentile(errs, mask_v, 50), px_p90=per_frame_percentile(errs, mask_v, 90),
                 clearance=clear, drift=drift_curves, projected_px=px, errors=errs)
    return result, curve


def changes(fix, rig, before, after, active):
    s = fix['config']['meters_per_unit'] * 1000; T = fix['frames']
    # Validate the exportable representation is the same one being plotted, not a loose cloud.
    for field in ('G','quat','eul','kp','fps'):
        b, a = np.asarray(before[field]), np.asarray(after[field])
        if b.shape != a.shape or not np.isfinite(a).all():
            raise ValueError(f'Bad returned motion {field}: shape/nonfinite')
    if float(before['fps']) != float(after['fps']):
        raise ValueError('Refinement changed the source timebase')
    same = {k: np.array_equal(before[k][~active], after[k][~active]) for k in ('G','quat','eul','kp')}
    _, fk_after = rig_fk(rig, after); fkerr = float(np.linalg.norm(fk_after-after['kp'], axis=-1).max())
    if fkerr > rig['size'] * 1e-4:
        raise ValueError(f'Returned FK/quat/kp mismatch: {fkerr}')
    kp_mm = np.linalg.norm(np.asarray(after['kp'],float)-before['kp'], axis=-1)*s
    # Use relative rotation, robust to q and -q; NOT Euler component deltas. Active bones only.
    bone_ids = [i for i,b in enumerate(rig['bones']) if b['active']]
    def rot(q):
        return Rotation.from_quat(np.asarray(q[:,bone_ids],float).reshape(-1,4)[:, [1,2,3,0]])
    angles = np.rad2deg((rot(after['quat'])*rot(before['quat']).inv()).magnitude()).reshape(T, len(bone_ids))
    amin = np.unravel_index(np.argmax(angles), angles.shape)
    def center(m):
        return m['G'][:,:3,:3] @ np.asarray(rig['center']) + m['G'][:,:3,3]
    center_mm = np.linalg.norm(center(after)-center(before),axis=-1)*s
    return dict(kp_shift_mm_full_clip=stats(kp_mm), kp_shift_mm_plant_frames=stats(kp_mm[active]),
                active_local_SO3_deg_plant_frames=stats(angles[active]),
                largest_local_rotation={'name':rig['bones'][bone_ids[amin[1]]]['name'],'source_frame':int(amin[0]),'degrees':float(angles[amin])},
                root_pivot_shift_mm_plant_frames=stats(center_mm[active]), each_unmarked_channel_exactly_equal=same,
                unmarked_frames=int((~active).sum()), result_fk_max_world_units=fkerr), kp_mm.max(axis=1), center_mm


def save_csv(path, fix, mask, plant, curves, max_pos, center):
    F = list(fix['config']['feet']); header = ['source_frame','time_s','paired_kp_count','any_plant_proposed','max_kp_change_mm','pivot_change_mm']
    for tag in ('A','B'):
        header += [tag+':dual_view_p50_px', tag+':dual_view_p90_px']
        for p in F:
            header += [f'{tag}:{p}:sphere_bottom_minus_plane_mm', f'{tag}:{p}:xy_from_event_first_mm']
    with path.open('x', newline='', encoding='utf-8') as f:
        wr = csv.writer(f); wr.writerow(header)
        for t in range(fix['frames']):
            row = [t,t/fix['fps'],int(mask[t].sum()),int(plant[t].any()),max_pos[t],center[t]]
            for c in curves:
                row += [c['px_p50'][t],c['px_p90'][t]]
                for j in range(len(F)):
                    row += [c['clearance'][t,j],c['drift'][t,j]]
            wr.writerow(['' if not np.isfinite(x) else f'{x:.9g}' for x in row])


# Figures have common A/B scales (computed for presentation only, never used as solver gates).
BG, INK, SUB, GRID, A, B, BAND, POINT = '#f4f6f8','#18334a','#465c68','#d9e1e5','#aa4e17','#006d87','#f2e9cf','#514989'


def font(size, bold=False):
    names = ('DejaVuSans-Bold.ttf','arialbd.ttf') if bold else ('DejaVuSans.ttf','arial.ttf')
    for n in names:
        try: return ImageFont.truetype(n, size)
        except OSError: pass
    return ImageFont.load_default(size=size)


def fmt(n, digits=3):
    return 'n/a' if n is None else f'{n:.{digits}f}'


def chart(draw, box, title, unit, tx, lines, spans):
    l,t,r,b = box; draw.rounded_rectangle(box, radius=14, fill='white'); draw.text((l+18,t+14),title,font=font(22,True),fill=INK)
    draw.text((l+18,t+48),unit,font=font(15),fill=SUB); L,R,U,D = l+72,r-23,t+77,b-34
    vals = np.concatenate([np.asarray(y)[np.isfinite(y)] for y,_ in lines]); tx = np.asarray(tx)
    if not vals.size:
        draw.text((L,U+30),'No frame with paired observations at the fixed gate.',font=font(18),fill=SUB); return
    lo,hi = min(float(vals.min()),0.),max(float(vals.max()),0.); pad=(hi-lo)*.06 or 1.
    lo = lo-pad if lo<0 else 0.; hi += pad
    xx = lambda v: L+(v-tx[0])*(R-L)/max(1.,tx[-1]-tx[0]); yy = lambda v: D-(v-lo)*(D-U)/(hi-lo)
    for a,z in spans:
        if z>=tx[0] and a<=tx[-1]: draw.rectangle((xx(max(tx[0],a-.5)),U,xx(min(tx[-1],z+.5)),D),fill=BAND)
    for v in np.linspace(lo,hi,4):
        y=yy(v); draw.line((L,y,R,y),fill=GRID); draw.text((L-8,y),f'{v:.2g}',font=font(14),fill=SUB,anchor='rm')
    if lo<0: draw.line((L,yy(0),R,yy(0)),fill='#717a84',width=2)
    for v in np.unique(np.round(np.linspace(tx[0],tx[-1],5)).astype(int)):
        draw.text((xx(v),D+7),str(v),anchor='mt',font=font(14),fill=SUB)
    for y,color in lines:
        last=None
        for x,value in zip(tx,y):
            if not np.isfinite(value): last=None; continue
            xy=(xx(x),yy(float(value)))
            if last is not None: draw.line((last,xy),fill=color,width=3)
            else: draw.ellipse((xy[0]-2,xy[1]-2,xy[0]+2,xy[1]+2),fill=color)
            last=xy


def draw_figure(path, fix, rig, summary, curves, mx, center, plant):
    W,H=1440,910; im=Image.new('RGB',(W,H),BG); d=ImageDraw.Draw(im)
    d.text((34,23),fix['title']+'   |   contact trial',font=font(34,True),fill=INK)
    d.text((35,76),'A  source temporal fit',font=font(20,True),fill=A); d.text((316,76),'B  MuJoCo refinement',font=font(20,True),fill=B)
    d.text((638,77),'Shaded = proposed support. Unshaded does NOT mean airborne.',font=font(18),fill=SUB)
    t=np.arange(fix['frames']); ev=fix['config']['contacts'][fix['focus_event']]; a,b,p=ev['start'],ev['end'],ev['point']; j=list(fix['config']['feet']).index(p)
    tags=[A,B]; focus=slice(a,b+1); ranges=[(x['start'],x['end']) for x in fix['config']['contacts']]
    own=[(x['start'],x['end']) for x in fix['config']['contacts'] if x['point']==p]
    chart(d,(24,122,710,433),'01   Reprojection to reliable 2-view reads','px, per-frame pooled median; gaps = no eligible points',t,
          [(c['px_p50'],color) for c,color in zip(curves,tags)],ranges)
    chart(d,(730,122,1416,433),'02   Height relative to assumed plane','mm, signed sphere-bottom clearance at '+p+'; zero = proxy tangent',t,
          [(c['clearance'][:,j],color) for c,color in zip(curves,tags)],own)
    chart(d,(24,451,710,762),'03   Horizontal drift in the focus proposal',f'mm XY from own first sample; {p}, frames {a} to {b}',t[focus],
          [(c['drift'][focus,j],color) for c,color in zip(curves,tags)],[(a,b)])
    chart(d,(730,451,1416,762),'04   How far did the pose change?','mm; purple = largest keypoint change, gray = transformed rig pivot',t,
          [(mx,POINT),(center,'#67747b')],ranges)
    m=summary['input_audit']; f=m['feet'][p]; e=summary['before']['events'][fix['focus_event']]
    d.text((34,787),f"Dual-view coverage: {m['selected_frame_points']}/{m['all_frame_points']} frame-points ({m['conf_field']} >= {fix['dual_view_conf_min']} in both).  Focus foot: {e['dual_view_foot_frames']}/{e['frames']} paired frames in the shown proposal.",font=font(19,True),fill=INK)
    d.text((34,827),f"Frame indices are source 0-based at {fix['fps']:g} fps. Geometry: horizontal plane and {f['radius_m']*1000:g} mm sphere at {p}; not the deformed skin.",font=font(17),fill=SUB)
    d.text((34,858),'Shared observations, not ground truth. Focus drift is a constraint diagnostic, not independent contact verification.',font=font(17),fill=SUB)
    im.save(path)


def versions():
    return {'python':platform.python_version(),'platform':platform.platform(),'threads':1,
            **{k:importlib.metadata.version(k) for k in ('numpy','scipy','Pillow','mujoco')},
            'code_sha256':{p.name:digest(p) for p in (Path(__file__),TOOLS.parent/'v2r'/'mujoco_refine.py',
                             TOOLS.parent/'v2r'/'mujoco_proxy.py',TOOLS.parent/'v2r'/'mujoco_diagnostics.py',
                             TOOLS.parent/'v2r'/'retime.py',TOOLS/'fixtures'/'mujoco_glb_preview.py',
                             TOOLS/'fixtures'/'mujoco_source_figure.py') if p.is_file()}}


def run(case, root_out, glb=False, source_image=False):
    fix,rig,studio,source,reading,mask,ids,plant,audit,paths=case
    out=root_out/fix['id']; out.mkdir(exist_ok=False)
    dump(out/'config.json',fix['config']); dump(out/'assumptions.json',fix['assumptions'])
    # Pass copies: even a broken in-place solver cannot bias branch A or the metrics.
    from v2r.mujoco_refine import refine
    t0=time.perf_counter()
    result, report, xml=refine(rig,{k:v.copy() for k,v in source.items()},fix['config'],studio=studio,reading={k:v.copy() for k,v in reading.items()})
    elapsed=time.perf_counter()-t0
    delta,mx,center=changes(fix,rig,source,result,plant.any(1))
    before,ca=branch(fix,rig,studio,source,reading,mask,ids,plant); after,cb=branch(fix,rig,studio,result,reading,mask,ids,plant)
    s={'id':fix['id'],'definition':'A = archived solved motion, B = single refinement of A. No GT, inference, retraining, filtering or retiming.',
       'input_audit':audit,'environment':versions(),'wall_s_refine':elapsed,'assumptions':fix['assumptions'],'config':fix['config'],
       'metric_definitions':{'reprojection':'L2 pixels on calibrated panel-local reading.uv; finite in bounds AND both views conf_fit>=0.5 (else conf only when conf_fit absent); unweighted fixed mask. In-sample, not GT.',
          'clearance':'1000*(kp.z*meters_per_unit - ground_z_m - radius_m); negative = possible proxy penetration, fraction denominator explicitly reported. Not whole-body mesh collision.',
          'drift':'Euclidean ground-plane XY displacement from each trajectory\'s own first sample within its explicit inclusive interval. Also report maximum pairwise distance (diameter), endpoint, total path and absolute first position.',
          'pose':'Magnitude of world-kp displacement B-A; active local quaternion SO(3) shortest angle B vs A; root pivot is the rig.center transformed by G, not a measured COM.',
          'empty':'Zero count gives null metrics (never filled with zeros). Unannotated frames are unknown contact state, not flight.'},
       'before':before,'after':after,'pose_cost':delta}
    # Keep an exact copy of A, the full NPZ B, independent curves and unmodified backend report.
    shutil.copyfile(paths['motion'],out/'A_source.npz'); np.savez_compressed(out/'B_refined.npz',**result)
    (out/'proxy.xml').write_text(xml,encoding='utf-8'); dump(out/'backend_report.json',report)
    np.savez_compressed(out/'paired_readings.npz',paired_frame_points=mask,frame=np.arange(len(mask)),
                        calibrated_uv=reading['uv'],A_projected=ca['projected_px'],B_projected=cb['projected_px'])
    save_csv(out/'frames.csv',fix,mask,plant,[ca,cb],mx,center)
    draw_figure(out/'comparison.png',fix,rig,s,[ca,cb],mx,center,plant)
    if source_image and fix['id']=='lizard':
        from fixtures.mujoco_source_figure import lizard_source_figure, SOURCE
        s['source_image']=lizard_source_figure(out/'source_overlay.png',checked_input(SOURCE),rig,reading,mask,
                                                ca['projected_px'],cb['projected_px'],font)
    if glb and 'preview_template' in fix:
        from fixtures.mujoco_glb_preview import preview_pair
        s['preview_readback']=preview_pair(checked_input(fix['preview_template']),out,rig,source,result)
    # Check source fingerprints again AFTER the solver and reject any array change outside windows.
    for spec in fix['inputs'].values(): checked_input(spec)
    if not all(delta['each_unmarked_channel_exactly_equal'].values()):
        raise ValueError('Unmarked frame changed; artifacts retained for diagnosis but not a successful trial')
    s['output_sha256']={p.name:digest(p) for p in sorted(out.iterdir()) if p.is_file()}
    dump(out/'metrics.json',s); return s


def main():
    ap=argparse.ArgumentParser(description=__doc__.splitlines()[0]); ap.add_argument('--case',choices=['lizard','rabbit','both'],default='both')
    ap.add_argument('--run',help='fresh subdirectory name under work/mujoco_trial; defaults to a UTC timestamp')
    ap.add_argument('--audit-only',action='store_true',help='verify/fingerprint inputs, fixed windows and data coverage; write nothing')
    ap.add_argument('--preview-glb',action='store_true',help='also write/read back the optional skinned lizard previews (not production exports)')
    ap.add_argument('--source-image',action='store_true',help='illustrate the real source-frame crop using the archived labeled xiyi2 sheet; display only')
    args=ap.parse_args(); cases=['lizard','rabbit'] if args.case=='both' else [args.case]
    loaded=[load_case(c) for c in cases]
    if args.audit_only:
        print(json.dumps([v[8] for v in loaded],indent=2,ensure_ascii=True)); return
    label=args.run if args.run is not None else datetime.now(timezone.utc).strftime('ab_%Y%m%dT%H%M%S_%fZ')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,95}',label): ap.error('--run must be a plain new directory name (letters, digits, underscores, hyphens)')
    base=(ROOT/'work'/'mujoco_trial'); out=base/label
    if base.resolve() != base or out.resolve() != out: raise ValueError('Output symlink/junction not permitted')
    out.mkdir(parents=True,exist_ok=False)
    for c in loaded:
        s=run(c,out,args.preview_glb,args.source_image); print(f"{s['id']}: {out/s['id']/'metrics.json'} ({s['wall_s_refine']:.2f} s, {s['input_audit']['selected_frame_points']} paired frame-points)",flush=True)


if __name__=='__main__':
    main()
