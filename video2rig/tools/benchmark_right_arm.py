"""Right-upper-arm Euler vs estimated cone (optionally soft), from one cached temporal input and budget.

From repository root:
  python video2rig/tools/benchmark_right_arm.py work/maxkeys/m11101_tex_ladingwu work/right_arm_155_rig_ranges --include-soft
No video detection, retraining, Blender, or rig writes. The whole pose may adapt;
only the right upper arm's constraint varies. Errors refer to detector observations, not GT.
"""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from v2r.geom import Skeleton, euler_xyz_np
from v2r.joint_cones import decompose, limit_excess, project_to_limits
from v2r.pose_limits import PoseLimits, configure_rig, cone_spec
from v2r.solve_temporal import fit_temporal

ARM = 'Bip001 R UpperArm'
CHAIN = [ARM, 'Bip001 R Forearm', 'Bip001 R Hand']
CHECK = ['Bip001 R Clavicle', 'Bip001 Spine', 'Bip001 Spine1', 'Bip001 R Forearm']


def angles(R, Q):
    tr = np.einsum('...ij,...ij->...', R, Q)
    return np.rad2deg(np.arccos(np.clip((tr - 1) * .5, -1, 1)))


def aim_excess(R, spec):
    a, rad, bounds, center, angle = cone_spec(spec)
    swing, twist = decompose(R, axis=a)
    base_s, _ = project_to_limits(swing, twist, rad, bounds, swing_center=center, swing_angle=angle)
    _, te = limit_excess(swing, twist, rad, bounds, swing_center=center, swing_angle=angle)
    return np.degrees(np.linalg.norm(swing-base_s, axis=-1)), np.degrees(te)


def rig_cases(base, include_soft):
    if any('joint_cone' in b for b in base['bones']):
        raise ValueError('Expected a prepared rig with its original Euler ranges')
    # Isolate the right arm: other eligible bones keep their original hard Euler limits.
    i = next(i for i,b in enumerate(base['bones']) if b['name'] == ARM)
    spec = configure_rig(base, model='cone')['bones'][i].get('joint_cone')
    if spec is None:
        raise ValueError(f'Cannot estimate a cone for {ARM} from this rig')
    arm_rig = deepcopy(base)
    arm_rig['bones'][i]['joint_cone'] = spec
    cases = [('euler', configure_rig(base), None), ('estimated', arm_rig, None)]
    if include_soft:
        cases.append(('estimated_soft', arm_rig, {'weight': .03, 'bones': [ARM]}))
    return cases, spec


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('cache', type=Path)
    p.add_argument('output', type=Path, help='new or empty diagnostics directory')
    p.add_argument('--include-soft', action='store_true', help='also fit a soft estimated right-upper-arm cone')
    p.add_argument('--start', type=int, default=140)
    p.add_argument('--stop', type=int, default=164, help='exclusive source frame index')
    p.add_argument('--focus', type=int, default=155)
    p.add_argument('--iters', type=int, default=240)
    a = p.parse_args()
    if not 0 <= a.start <= a.focus < a.stop or a.iters < 1:
        p.error('invalid interval, focus, or iteration count')
    torch.set_num_threads(1)
    torch.manual_seed(0)
    data = a.cache / 'reading.npz'
    mot = a.cache / 'motion_temporal.npz'
    rigpath, studiopath = a.cache/'rig.json', a.cache/'studio.json'
    rig, studio = [json.loads(f.read_text(encoding='utf-8')) for f in (rigpath, studiopath)]
    views = [c['name'] for c in studio['cams']]
    if views != ['front','side']:
        p.error('this character audit expects front and side cameras in that order')
    cases, estimated_spec = rig_cases(rig, a.include_soft)
    sk = Skeleton(rig)
    active = [rig['bones'][i]['name'] for i in sk.active]
    j = active.index(ARM)
    kpnames = [k['name'] for k in rig['keypoints']]
    shoulder, elbow, wrist = chain = [kpnames.index(n) for n in CHAIN]
    sl = slice(a.start,a.stop)
    frames = np.arange(a.start, a.stop)
    with np.load(data) as z, np.load(mot) as m:
        if len(m['eul']) < a.stop or len(z['uv']) != len(m['eul']):
            p.error('cache frame range mismatch')
        fps = float(m['fps'])
        uv, weights, X, dep, ray = (z[n][sl] for n in ('uv','conf_fit','X_fit','depth','res'))
        initial = {n:m[n][sl] for n in ('G','eul')}
    arm_ids = [elbow, wrist]
    score = weights[:,:,arm_ids].min((1,2))
    gated = ray[:,arm_ids,:].max((1,2)) <= 5
    iref = int(np.argmax(np.where(gated, score, -1))) if gated.any() else int(np.argmax(score))
    good = gated & (score >= .5)
    focus = a.focus-a.start
    files = {k:a.output/k for k in ('solutions.npz', 'comparison.json')}
    a.output.mkdir(exist_ok=True, parents=True)
    if any(a.output.iterdir()):
        p.error('choose a new or empty output directory')
    result = {'schema':'v2r.ab.right-upper-arm/2', 'source_frame_indices':frames.tolist(), 'fps':fps,
              'excess_reference':'estimated cone derived from the rig Euler ranges, for all cases',
              'focus_frame':a.focus, 'reference_frame':int(frames[iref]),
              'reference_rule':'max min(front/side elbow/wrist conf_fit) with max ray residual <= 5 px; if none, highest min weight',
              'reference_gated':bool(gated.any()), 'reliable_frames':frames[good].tolist(),
              'reliable_rule':'all four elbow/wrist weights >= 0.5, all four ray residuals <= 5 px',
              'inputs_sha256':{n:hashlib.sha256(f.read_bytes()).hexdigest() for n,f in
                                [('rig',rigpath),('studio',studiopath),('observations',data),('initial',mot)]},
              'method':{'initial':'same cached full pose, then mapped into the feasible domain of each run',
                        'fps':fps, 'refine_adam_iters':a.iters,'lbfgs_max_iters':70, 'matrix_trust':True,
                        'robust_pos':.003,'robust_rot':.02,'vary_only_limit_on':ARM,
                        'note':'Other constraints remain identical hard Euler; other joint and root rotations are refitted, not frozen. Errors are image distances to reader output, not motion truth.'},
              'focus_and_reference_observations':{}, 'cases':{}}
    for idx in (focus,iref):
        result['focus_and_reference_observations'][str(frames[idx])] = {
            k:{v:{'weight':float(weights[idx,i,b]), 'ray_px':float(ray[idx,b,i])} for i,v in enumerate(views)}
            for k,b in zip(('shoulder','elbow','wrist'),chain)}
    arrays = dict(frames=frames, uv=uv, weights=weights, joints=chain, reliable_mask=good)
    ref_R = None
    hard_domain = PoseLimits(sk)
    for name, r, soft in cases:
        lookup = [b['name'] for b in r['bones'] if 'joint_cone' in b]
        assert lookup == ([] if name == 'euler' else [ARM])
        assert all(b == b0 for b,b0 in zip(r['bones'],rig['bones']) if b0['name'] != ARM)
        model = PoseLimits(Skeleton(r), soft)
        assert torch.equal(model.mid[model.plain], hard_domain.mid[model.plain])
        assert torch.equal(model.half[model.plain], hard_domain.half[model.plain])
        s = fit_temporal(r, studio, uv, weights, X, fps, depth=dep, initial=initial, device='cpu', iters=a.iters,
                         robust_pos=.003, robust_rot=.02, soft_limits=soft, matrix_trust=True, verbose=False)
        E = s['eul'].astype(float)
        R = euler_xyz_np(E)
        if 'local_rot' in s and not np.allclose(R, s['local_rot'], atol=2e-6):
            raise ValueError('compatibility Euler does not reconstruct fit rotations')
        nidx = [ii for ii in range(sk.A) if ii != j]
        orig = sk.limits[sk.active]
        assert np.all(E[:,nidx] >= orig[nidx,:,0]-2e-6) and np.all(E[:,nidx] <= orig[nidx,:,1]+2e-6)
        if ref_R is None:
            ref_R = R.copy()  # no absolute pose ground truth; only compare adaptation to the Euler result
        err = np.linalg.norm(s['proj'] - uv, axis=-1)
        if not np.isfinite(err).all():
            raise RuntimeError('non-finite reprojection')
        swings, twists = aim_excess(R[:,j], estimated_spec)
        if name == 'estimated':
            assert max(swings.max(), twists.max()) < 1e-3
        local_delta = angles(R, ref_R)
        per_view = {}
        for vi,view in enumerate(views):
            per_view[view] = {}
            for k,ki in zip(('shoulder','elbow','wrist'),chain):
                e = err[:,vi,ki]
                per_view[view][k] = {'median_px':float(np.median(e)), 'p90_px':float(np.percentile(e,90)),
                                     'focus_px':float(e[focus]),'reference_px':float(e[iref]),
                                     'reliable_median_px':float(np.median(e[good])) if good.any() else None}
        # Geometric proxy for the apex: wrist height relative to ipsilateral shoulder, not global motion.
        height = (s['kp'][:,wrist,2]-s['kp'][:,shoulder,2])/sk.size*100
        arm = s['kp'][:,elbow]-s['kp'][:,shoulder]
        elev = np.rad2deg(np.arcsin(np.clip(arm[:,2]/np.linalg.norm(arm,axis=1),-1,1)))
        this = {'cone':r['bones'][sk.active[j]].get('joint_cone'), 'soft_opts':model.soft['opts'] if soft else None,
                'all_median_px':float(np.median(err)), 'all_p90_px':float(np.percentile(err,90)),
                'elbow_wrist_median_px':float(np.median(err[:,:,arm_ids])),
                'reliable_elbow_wrist_median_px':float(np.median(err[good][:,:,arm_ids])) if good.any() else None,
                'per_view':per_view, 'local_rotation_diff_vs_euler_deg':{
                    b:{'median':float(np.median(local_delta[:,active.index(b)])),
                       'peak':float(local_delta[:,active.index(b)].max()), 'focus':float(local_delta[focus,active.index(b)])}
                    for b in CHECK+[ARM]},
                'estimated_cone_swing_outside_count_gt_half_deg':int((swings>.5).sum()),
                'estimated_cone_swing_excess_peak_deg':float(swings.max()),'estimated_cone_swing_excess_at_focus_deg':float(swings[focus]),
                'estimated_cone_twist_outside_count_gt_half_deg':int((twists>.5).sum()),
                'relative_wrist_z_peak_pct_body_size':float(height.max()), 'relative_wrist_z_peak_frame':int(frames[height.argmax()]),
                'upper_arm_elevation_peak_deg':float(elev.max()),'upper_arm_elevation_peak_frame':int(frames[elev.argmax()]),
                'objective_terms':s['solver_info']['terms']}
        result['cases'][name] = this
        arrays.update({f'pred_{name}':s['proj'], f'local_R_{name}':R, f'root_{name}':s['G'],
                       f'relative_wrist_z_{name}':height, f'arm_elevation_{name}':elev,
                       f'arm_swing_excess_{name}':swings, f'arm_twist_excess_{name}':twists})
        print(name, this['all_median_px'], this['elbow_wrist_median_px'], flush=True)
    np.savez_compressed(files['solutions.npz'], **arrays)
    files['comparison.json'].write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
