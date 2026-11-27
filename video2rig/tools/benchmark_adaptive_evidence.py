"""Seed-fixed CPU GT ablation of fit_temporal(..., adaptive_evidence=False/True).

From the repository root (no assets, checkpoints, downloads or GPU required):
  work/.venv-soft-limits/Scripts/python -B video2rig/tools/benchmark_adaptive_evidence.py

One deterministic input-only legacy fit per case. Both refinements see exact copies of
that same pose, calibrated cameras, confidence, UV, raw DLT, and iteration caps.
Ground truth is used only for rendering synthetic readings and evaluation. In particular,
unknown depths at a dropout are NOT triangulated from the uncorrupted/GT pixels.
The camera projection and GT FK below are independent NumPy implementations. All
regression checks are evaluated, and the report saved, before returning a failure.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'video2rig'))
from v2r.geom import Cams
from v2r.solve import fit as legacy_fit, triangulate_all
from v2r.solve_temporal import fit_temporal


SEED = 20261127
FPS, T, SIGMA = 30, 41, .35
WARM_ITERS, REFINE_ITERS = 240, 200
CASES = ('clean_fast', 'axial_stretch', 'wrong_one_view', 'missing_one_view', 'short_stereo_gap')
PEAK_WINDOW = np.arange(17, 26)  # Contains the unique fast excursion; inclusive frames 17..25.
GAP = np.arange(16, 19)  # Rising flank, not the unobservable apex. 3 missing frames = 100 ms.


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def unit(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def rx(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[1., 0., 0.], [0., c, -s], [0., s, c]])


def rz(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def xform(R, t=(0., 0., 0.)):
    H = np.eye(4)
    H[:3, :3], H[:3, 3] = R, t
    return H


def bone(name, parent, head, tail, active):
    # Blender bone Y is its anatomical axis; positive local X lifts Y towards world up.
    y = unit(np.asarray(tail) - head)
    x = unit(np.cross(y, [0., 0., 1.]))
    M = xform(np.stack((x, y, np.cross(x, y)), axis=1), head)
    return dict(name=name, parent=parent, rest=M.tolist(), length=float(np.linalg.norm(np.asarray(tail)-head)),
                active=active, limits=[[-80., 80.], [-45., 45.], [-65., 65.]])


def make_rig():
    sh, elbow, tip = (0., 0., 0.), (.32, .52, .14), (.79, .42, .10)
    # The moving elbow is NOT fixed to a rigid body/root. Rotating the upper link can
    # move the elbow towards a false endpoint; ground-truth upper and lower are noncollinear.
    bones = [bone('body', -1, (-.18, -.65, -.10), sh, False),
             bone('upper', 0, sh, elbow, True), bone('lower', 1, elbow, tip, True)]
    for name, head, tail in [
        ('left', (-.15, -.35, .12), (-.72, -.17, .36)),
        ('rear', (-.09, -.54, -.04), (-.15, -1.02, .22)),
        ('right', (.02, -.38, -.10), (.50, -.55, -.36)),
        ('nose', (-.08, -.02, .10), (-.43, .27, .48)),
        ('keel', (-.13, -.31, -.05), (-.37, -.11, -.48)),
    ]:
        bones.append(bone(name, 0, head, tail, False))
    markers, idx = [], {}
    heads, tails, edges = {}, {}, []
    for b, row in enumerate(bones):
        M = np.array(row['rest'])
        for which in (['head', 'tail'] if b >= 2 else ['head']):
            name = row['name'] + '.' + which
            i = idx[name] = len(markers)
            p = M[:3, 3] + (M[:3, 1] * row['length'] if which == 'tail' else 0.)
            markers.append(dict(name=name, bone=b, type=which, rest_world=p.tolist(),
                                side='L' if b in (1, 2) else 'M', mirror=-1))
            (heads if which == 'head' else tails)[b] = i
        if row['parent'] >= 0:
            edges.append([heads[row['parent']], heads[b]])
        if b in tails:
            edges.append([heads[b], tails[b]])
    rest = np.array([k['rest_world'] for k in markers])
    rig = dict(world_matrix=np.eye(4).tolist(), center=((rest.min(0)+rest.max(0))*.5).tolist(),
               size=float(np.ptp(rest, axis=0).max()), bones=bones, keypoints=markers, edges=edges)
    return rig, (idx['upper.head'], idx['lower.head'], idx['lower.tail'])


def make_cameras():
    # CV conventions: x right, y down, z forward. K in *per-panel* pixels, no pixel offset for view 2.
    K = [[760., 0., 320.], [0., 760., 240.], [0., 0., 1.]]
    rows = []
    for eye, name in [((2.6, -3.5, 1.45), 'oblique-A'), ((-3.2, -2.65, 1.10), 'oblique-B')]:
        z = unit(np.array([0., -.19, .02]) - eye)
        x = unit(np.cross(z, [0., 0., 1.]))
        R = np.stack((x, np.cross(z, x), z))
        np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-12)
        require(np.linalg.det(R) > .99999, 'Left-handed camera')
        rows.append(dict(name=name, K=K, R=R.tolist(), t=(-R @ eye).tolist()))
    return dict(panel_w=640, panel_h=480, cams=rows)


def project(studio, points):
    views, depths = [], []
    for cam in studio['cams']:
        xyz = points @ np.array(cam['R']).T + cam['t']
        xyw = xyz @ np.array(cam['K']).T
        views.append(xyw[..., :2] / xyw[..., 2:])
        depths.append(xyz[..., 2])
    return np.stack(views, axis=1), np.stack(depths, axis=1)


def generate_gt(rig):
    # Independent double-precision FK, analytic feasible local rotations, slow upper /
    # fast lower. No randomness in the motion, no GT pose exposed to the solver.
    rest = np.array([b['rest'] for b in rig['bones']])
    rel = [rest[b] if row['parent'] < 0 else np.linalg.solve(rest[row['parent']], rest[b])
           for b, row in enumerate(rig['bones'])]
    markers = rig['keypoints']
    result = []
    for f in range(T):
        wave = np.sin(2*np.pi*f/(T-1))
        bump = np.exp(-.5*((f-21)/3.4)**2)
        G = xform(rz(.035*wave) @ rx(.025*np.cos(.12*f)), (.04*wave, .001*f, .02*np.sin(.16*f)))
        world = []
        for b, row in enumerate(rig['bones']):
            local = np.eye(3)
            if b == 1:
                local = rz(-.16+.06*wave) @ rx(.10+.07*np.sin(.14*f))
            if b == 2:
                local = rz(-.08+.04*np.sin(.12*f)) @ rx(-.24+1.02*bump)
            parent = G if row['parent'] < 0 else world[row['parent']]
            world.append(parent @ rel[b] @ xform(local))
        result.append([(world[m['bone']] @ [0., rig['bones'][m['bone']]['length'] if m['type']=='tail' else 0., 0., 1.])[:3]
                       for m in markers])
    return np.array(result)


def digest(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(f'{a.dtype}:{a.shape}:'.encode())
        h.update(a.tobytes())
    return h.hexdigest()


def angle_deg(a, b):
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), (a*b).sum(axis=-1)))


def fixture_checks(rig, studio, ids, gt, uv, depths, noise):
    shoulder, elbow, tip = ids
    require(len(gt[0]) >= 12 and depths.min() > 1., 'Too few controls or nonpositive depth')
    require((uv > 3).all() and (uv < [637, 477]).all(), 'A marker outside a view')
    require((np.linalg.norm(noise, axis=-1) > 0.).all(), 'Perfect pixels may trigger legacy sqrt(0)')
    cams = Cams(studio)
    np.testing.assert_allclose(np.moveaxis(cams.project_np(gt), 0, 1)[..., :2], uv, atol=1e-9)
    X, _ = triangulate_all(cams, uv, np.ones(uv.shape[:-1]))
    np.testing.assert_allclose(X, gt, atol=1e-9)
    lengths = []
    for a,b in rig['edges']:
        d0 = np.array(rig['keypoints'][a]['rest_world']) - rig['keypoints'][b]['rest_world']
        d = np.linalg.norm(gt[:, a] - gt[:, b], axis=-1)
        np.testing.assert_allclose(d, np.linalg.norm(d0), atol=1e-10)
        lengths.append(float(d[0]))
    arm = gt[:, elbow]-gt[:, shoulder]
    forearm = gt[:, tip]-gt[:, elbow]
    opening = angle_deg(arm, forearm)
    projected = np.linalg.norm(uv[:, :, tip]-uv[:, :, elbow], axis=-1)
    cams_xyz = [-np.array(c['R']).T @ c['t'] for c in studio['cams']]
    ray_angle = angle_deg(gt[:, tip]-cams_xyz[0], gt[:, tip]-cams_xyz[1])
    require((opening > 20).all() and (opening < 160).all(), 'Upper link cannot compensate')
    require(projected.min() > 12 and ray_angle.min() > 20 and ray_angle.max() < 160, 'Degenerate image/ray geometry')
    u = unit(forearm)
    peak = int(np.argmax(u[:, 2]))
    require(peak in PEAK_WINDOW and np.ptp(u[:, 2]) > .5, 'No distinct vertical excursion')
    return dict(marker_count=len(gt[0]), fixed_head_to_direct_child_head=len(rig['bones'])-1,
                fixed_head_to_own_tail=sum(k['type']=='tail' for k in rig['keypoints']),
                shortest_edge_3d=min(lengths), target_segment_length=float(np.linalg.norm(forearm[0])),
                projected_target_segment_min_px=float(projected.min()), min_camera_depth=float(depths.min()),
                min_target_ray_angle_deg=float(ray_angle.min()), max_target_ray_angle_deg=float(ray_angle.max()),
                upper_lower_angle_range_deg=[float(opening.min()),float(opening.max())],
                clean_dlt_max_abs_error=float(np.abs(X-gt).max()), gt_angular_speed_peak_deg_per_frame=float(angle_deg(u[1:],u[:-1]).max()),
                gt_peak_frame=peak, noise_rms_per_coordinate_px=float(np.sqrt(np.mean(noise**2))))


def observations(case, studio, gt, clean, noise, ids):
    _, elbow, tip = ids
    uv = clean + noise
    w = np.full(uv.shape[:-1], .95)
    frames = GAP if case == 'short_stereo_gap' else PEAK_WINDOW
    corrupted = np.zeros(w.shape, bool)
    if case == 'axial_stretch':
        # Extend 55% along the actual *3D* joint-to-tip axis, then render both views.
        # Rays intersect at the same false 3D location. Both projected directions remain true.
        unreal = gt[frames, tip] + .55*(gt[frames, tip]-gt[frames, elbow])
        fake,_ = project(studio, unreal)
        uv[frames, :, tip] = fake + noise[frames, :, tip]
        corrupted[frames, :, tip] = True
    if case == 'wrong_one_view':
        uv[frames, 1, tip] += [24., -18.]
        w[frames, 1, tip] = .10  # weak, but decidedly nonzero (different from missing)
        corrupted[frames, 1, tip] = True
    if case in ('missing_one_view','short_stereo_gap'):
        view = 1 if case=='missing_one_view' else slice(None)
        # Mimic a reader holding the last visible value. No GT UV or depth in missing entries.
        uv[frames, view, tip] = uv[frames[0]-1, view, tip]
        w[frames, view, tip] = 0.
        corrupted[frames, view, tip] = True
    np.testing.assert_array_equal(uv[~corrupted], (clean+noise)[~corrupted])
    np.testing.assert_array_equal(w[~corrupted], .95)
    X, res = triangulate_all(Cams(studio), uv, w)
    l = np.linalg.norm(gt[0, tip]-gt[0, elbow])
    lrat = np.linalg.norm(X[frames, tip]-X[frames, elbow],axis=-1)/l
    if case=='axial_stretch':
        require(lrat.min() > 1.48 and res[frames, tip].max() < 2., 'Axial case should have healthy stereo rays but impossible lengths')
    desc = dict(frames_zero_based=frames.tolist(), changed_uv_or_weight_count=int(corrupted.sum()),
                input_sha256=digest(uv, w, X), DLT_recipe='raw weighted triangulate_all on THIS UV/weights (also for missing entries)',
                DLT_endpoint_length_relative_to_rest_mean=float(lrat.mean()),
                DLT_endpoint_max_view_residual_px_mean=float(res[frames,tip].max(-1).mean()),
                endpoint_view_weights=w[frames[0],:,tip].tolist())
    return uv, w, X, frames, desc


def metrics(pred, gt, rig, studio, ids, frames, readings):
    require(np.isfinite(pred).all(), 'Nonfinite fitted 3D markers')
    shoulder, elbow, tip = ids
    at = np.asarray(frames)
    def direction(x, a, b):
        return unit(x[:, b]-x[:, a])
    pa, ga = direction(pred, elbow,tip), direction(gt,elbow,tip)
    da = angle_deg(pa,ga)
    upper = angle_deg(direction(pred,shoulder,elbow),direction(gt,shoulder,elbow))
    size_err = np.linalg.norm(pred-gt,axis=-1) * (100./rig['size'])
    projected,_ = project(studio,pred)
    true_uv,_ = project(studio,gt)
    peak_gt, peak_fit = int(np.argmax(ga[:,2])), int(np.argmax(pa[:,2]))
    controls = [k for k in range(len(pred[0])) if k not in (elbow,tip)]
    return dict(direction_deg=float(da[at].mean()), endpoint_pct_size=float(size_err[at,tip].mean()),
                direction_worst_deg=float(da[at].max()), endpoint_worst_pct_size=float(size_err[at,tip].max()),
                elbow_pct_size=float(size_err[at,elbow].mean()), upper_direction_deg=float(upper[at].mean()),
                unaffected_mean_pct_size=float(size_err[at][:,controls].mean()),
                clip_mean_pct_size=float(size_err.mean()), full_clip_target_direction_deg=float(da.mean()),
                full_clip_endpoint_pct_size=float(size_err[:,tip].mean()),
                view0_endpoint_px_to_GT=float(np.linalg.norm(projected[at,0,tip]-true_uv[at,0,tip],axis=-1).mean()),
                view0_endpoint_px_to_reading=float(np.linalg.norm(projected[at,0,tip]-readings[at,0,tip],axis=-1).mean()),
                peak_gt_frame=peak_gt, peak_fit_frame=peak_fit, peak_lag_frames=peak_fit-peak_gt,
                peak_direction_z=float(pa[peak_fit,2]), peak_gt_direction_z=float(ga[peak_gt,2]),
                gt_to_fit_peak_direction_z_abs_diff=float(abs(ga[peak_gt,2]-pa[peak_fit,2])))


def regression(case, off, on):
    """Pre-specified criteria; not fit to outcomes. Failures are kept with raw numerics."""
    checks = []
    def at_most(name, value, limit):
        checks.append(dict(check=name, actual=float(value), maximum=float(limit), passed=bool(value<=limit)))
    at_most('unchanged markers: no visible collateral damage (percentage points of size)',
            on['unaffected_mean_pct_size']-off['unaffected_mean_pct_size'], .10)
    at_most('preserve peak timing (frames relative to GT)', abs(on['peak_lag_frames']), 1)
    if case == 'axial_stretch':
        for metric in ('direction_deg','endpoint_pct_size','elbow_pct_size','upper_direction_deg'):
            at_most('stereo stretch: at least 10% improvement in '+metric,on[metric],.90*off[metric])
    else:
        # A fit may already be correct with only a single view or smoothness; explicitly
        # report both values. Tolerance is a non-regression claim, NOT evidence of a gain.
        at_most('target 3D direction: no regression (degrees)',on['direction_deg']-off['direction_deg'],.55)
        at_most('target 3D endpoint: no regression (percentage points of size)',on['endpoint_pct_size']-off['endpoint_pct_size'],.18)
        if case in ('wrong_one_view','missing_one_view'):
            at_most('retain good-view position (pixels relative to GT)',on['view0_endpoint_px_to_GT']-off['view0_endpoint_px_to_GT'], .60)
        if case=='clean_fast':
            at_most('clean peak amplitude not attenuated (direction Z, error growth)',
                    on['gt_to_fit_peak_direction_z_abs_diff']-off['gt_to_fit_peak_direction_z_abs_diff'],.015)
            at_most('clean fit is meaningful: absolute target direction (degrees)',on['direction_deg'],4.)
        if case=='short_stereo_gap':
            at_most('100 ms missing: bounded angular error (degrees)',on['direction_deg'],7.)
    return checks


def save(path, report):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out',type=Path,default=ROOT/'work/adaptive_evidence/synthetic.json')
    args = ap.parse_args(argv)
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    rig, ids = make_rig()
    studio = make_cameras()
    gt = generate_gt(rig)
    clean,depths = project(studio,gt)
    noise = np.random.default_rng(SEED).normal(0., SIGMA, clean.shape)
    checks = fixture_checks(rig,studio,ids,gt,clean,depths,noise)
    report = dict(schema='adaptive-evidence-synthetic-v1',seed=SEED,frames=T,fps=FPS,
                  environment=dict(python=sys.version.split()[0], numpy=np.__version__, torch=torch.__version__, threads=1,device='cpu'),
                  config=dict(legacy_iters=WARM_ITERS,refine_iters=REFINE_ITERS,equal_optimizer_caps=True,
                              shared_legacy_start_per_case=True, sigma_per_coordinate_px=SIGMA,
                              position_strength=400.,local_strength=24.,root_strength=40.,depth_mode='off',
                              notes='No silhouette/depth/order/soft limits/filter. Canonical temporal settings. Identical noise in all cases.'),
                  protocol='Affected-frame mean unless labelled full clip, worst, or peak. 3D distances = percentage of rig size; directions = angles between true and fitted anatomical endpoints; peak = world vertical component of lower-bone unit vector (whole clip). Upper direction and elbow location measure parent compensation. View0 is unchanged in the two single-view cases.',
                  rig=rig,studio=studio,target=dict(shoulder=ids[0],elbow=ids[1],tip=ids[2]),
                  fixture=checks,gt_sha256=digest(gt),complete=False,cases={})
    for case in CASES:
        uv,w,X,frames,desc = observations(case,studio,gt,clean,noise,ids)
        print(f'[{case}] warm-start (input {desc["input_sha256"][:10]})', flush=True)
        initial = legacy_fit(rig,studio,uv.copy(),w.copy(),X.copy(),depth=None,iters=WARM_ITERS,
                             device='cpu',verbose=False,fps=FPS)
        keys = ['G','eul'] + (['local_rot'] if 'local_rot' in initial else [])
        start = {k:initial[k].copy() for k in keys}
        require(all(np.isfinite(a).all() for a in start.values()),'Nonfinite shared start in '+case)
        row = dict(input=desc, start_sha256=digest(*start.values()),
                   warm=metrics(initial['kp'],gt,rig,studio,ids,frames,uv))
        for flag,label in [(False,'off'),(True,'on')]:
            sol = fit_temporal(rig,studio,uv.copy(),w.copy(),X.copy(),FPS,depth=None,depth_mode='off',
                               initial={k:v.copy() for k,v in start.items()},iters=REFINE_ITERS,warm_iters=WARM_ITERS,
                               position_strength=400.,local_strength=24.,root_strength=40.,
                               device='cpu',verbose=False,adaptive_evidence=flag)
            row[label] = metrics(sol['kp'],gt,rig,studio,ids,frames,uv)
            row[label+'_solver_info'] = sol['solver_info']
            print(f'  {label} direction={row[label]["direction_deg"]:.3f} deg  endpoint={row[label]["endpoint_pct_size"]:.3f}%  peak={row[label]["peak_fit_frame"]}',flush=True)
        row['checks'] = regression(case,row['off'],row['on'])
        report['cases'][case] = row
        save(args.out,report)
    failures = [f'{c}: {v["check"]} ({v["actual"]:.6g} > {v["maximum"]:.6g})'
                for c,r in report['cases'].items() for v in r['checks'] if not v['passed']]
    report.update(complete=True,passed=not failures,failures=failures)
    save(args.out,report)
    if failures:
        for item in failures:
            print('FAIL',item)
        return 1
    print('PASS',args.out)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
