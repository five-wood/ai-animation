"""Offline opt-in MuJoCo flat-ground contact pass. No reader, training, GPU or renderer.

Optimize corrections to the source root translation and bounded leg Euler channels on
explicit point-plant intervals. MuJoCo provides articulated FK, geometry and mass-weighted
COM/Jacobians. A COM acceleration outside the aggregate unilateral friction cone costs
extra on interior support samples. This is a necessary translational-dynamics condition,
not full forward simulation, angular balance, inferred contacts or identified forces.
"""
import json
import math
import os
import re
import shutil
import tempfile
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from v2r.retime import RigFK, euler_xyz_mat, quat_mat


def _number(value, label, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, (float, int, np.number)) or not np.isfinite(value):
        raise ValueError(f'{label} must be a finite number')
    if positive and value <= 0:
        raise ValueError(f'{label} must be positive')
    return float(value)


def _settings(cfg, T):
    required = {'meters_per_unit', 'ground_z_m', 'total_mass_kg', 'feet', 'contacts'}
    if not isinstance(cfg, dict) or not required.issubset(cfg) or set(cfg) - required - {'friction'}:
        raise ValueError('Expected meters_per_unit, ground_z_m, total_mass_kg, feet, contacts; optional: friction')
    feet = cfg['feet']
    if not isinstance(feet, dict) or not feet or not all(isinstance(k, str) and k for k in feet):
        raise ValueError('feet must map keypoint names to sphere radii in meters')
    feet = {k: _number(v, f'foot radius: {k}', positive=True) for k, v in feet.items()}
    if not isinstance(cfg['contacts'], list):
        raise ValueError('contacts must be a list of explicitly proposed plant intervals')
    spans, occupied = [], set()
    for c in cfg['contacts']:
        if not isinstance(c, dict) or set(c) != {'point', 'start', 'end', 'state'} or c['state'] != 'plant':
            raise ValueError('v1 accepts only {point, start, end, state: plant}; omit unconfirmed, glide or swing intervals')
        p, a, b = c['point'], c['start'], c['end']
        if p not in feet or type(a) is not int or type(b) is not int or not 0 <= a <= b < T:
            raise ValueError(f'Invalid point or inclusive source-frame interval: {c}')
        cells = {(p, t) for t in range(a, b + 1)}
        if occupied & cells:
            raise ValueError(f'Overlapping intervals for point {p}')
        occupied.update(cells)
        spans.append((p, a, b))
    mu = _number(cfg.get('friction', 0.8), 'friction')
    if mu < 0:
        raise ValueError('friction must be nonnegative')
    return dict(meters_per_unit=_number(cfg['meters_per_unit'], 'meters_per_unit', positive=True),
                ground_z_m=_number(cfg['ground_z_m'], 'ground_z_m'), feet=feet,
                total_mass_kg=_number(cfg['total_mass_kg'], 'total_mass_kg', positive=True), friction=mu), sorted(spans)


def _motion(rig, source):
    if 'joint_cones_json' in source:
        raise ValueError('MuJoCo v1 supports prepared hard Euler boxes, not cone-limited motions')
    if not {'G', 'quat', 'eul', 'kp', 'fps'} <= set(source):
        raise ValueError('Expected solved motion with G, quat, eul, kp and scalar fps')
    fk = RigFK(rig)
    G, Q, E, P = (np.asarray(source[k]) for k in ('G', 'quat', 'eul', 'kp'))
    T = len(G)
    if T < 1 or G.shape != (T, 4, 4) or Q.shape != (T, len(fk.parent), 4) or E.shape != (T, len(fk.active), 3) or P.shape != (T, len(fk.kp_bone), 3):
        raise ValueError('Motion shapes do not match the prepared rig')
    if not all(np.issubdtype(v.dtype, np.floating) and np.isfinite(v).all() for v in (G, Q, E, P)):
        raise ValueError('Nonfinite or non-floating motion channels')
    if np.shape(source['fps']) != ():
        raise ValueError('fps is not a scalar')
    fps = _number(float(source['fps']), 'fps', positive=True)
    if (np.abs(np.linalg.norm(Q, axis=-1) - 1) > 2e-4).any():
        raise ValueError('Invalid source quaternion')
    if fk.active and not np.allclose(euler_xyz_mat(E.astype(float)), quat_mat(Q[:, fk.active]), atol=2e-4, rtol=0):
        raise ValueError('Source Euler and quaternion channels disagree')
    if np.any(E < fk.limits[..., 0] - 2e-6) or np.any(E > fk.limits[..., 1] + 2e-6):
        raise ValueError('Source motion exceeds the prepared Euler boxes (soft/widened limits not supported)')
    fk_err = float(np.abs(fk.keypoints(G, Q) - P).max())
    if fk_err > 1e-4 * rig['size'] + 1e-5:
        raise ValueError(f'Input rig/motion FK mismatch: {fk_err:.6g} world units')
    return fk, G, Q, E, P, fps, fk_err


class Observations:
    """Use fixed reliable per-view pixel observations. Reprojection is not 3D ground truth."""
    def __init__(self, studio, reading, T, K, scale):
        self.s = scale
        cams = studio['cams']
        self.A = np.array([np.asarray(c['K']) @ np.column_stack((c['R'], c['t'])) for c in cams])
        self.diag = float(np.hypot(studio['panel_w'], studio['panel_h']))
        self.uv = np.asarray(reading['uv'], float)
        self.w = np.asarray(reading['conf_fit'] if 'conf_fit' in reading else reading['conf'], float)
        if self.uv.shape != (T, len(cams), K, 2) or self.w.shape != self.uv.shape[:-1] or not np.isfinite(self.A).all() or not self.diag > 0:
            raise ValueError('Reading/camera dimensions do not match source frame rate and keypoints')
        self.valid = (np.isfinite(self.uv).all(axis=-1) & np.isfinite(self.w) & (self.w >= .5)
                      & (self.uv >= 0).all(axis=-1) & (self.uv < [studio['panel_w'], studio['panel_h']]).all(axis=-1))

    def pixels(self, t, points_m):
        h = np.einsum('vij,kj->vki', self.A[:, :, :3], points_m / self.s) + self.A[:, None, :, 3]
        # Camera crossing is an invalid trial, not a way to disappear from the cost.
        if np.any((h[..., 2] <= 1e-8) & self.valid[t]):
            raise ValueError('Reliable image observation is behind the camera')
        depth = np.maximum(h[..., 2], 1e-8)
        uv = h[..., :2] / depth[..., None]
        deriv = (self.A[:, None, :2, :3] - uv[..., None] * self.A[:, None, 2:3, :3]) / (depth[..., None, None] * self.s)
        v, k = np.where(self.valid[t])
        return uv[v, k] - self.uv[t, v, k], deriv[v, k], k

    def metrics(self, points, ids):
        values = [np.linalg.norm(self.pixels(t, points[t])[0], axis=-1) for t in ids]
        v = np.concatenate(values) if values else np.empty(0)
        return {'count': len(v), 'median_px': float(np.median(v)) if len(v) else None,
                'p90_px': float(np.percentile(v, 90)) if len(v) else None}


def _body_rates(euler):
    """d(Blender Rz Ry Rx)/d(x,y,z) as local angular velocity at current pose."""
    x, y, _ = euler
    cx, sx, cy, sy = np.cos(x), np.sin(x), np.cos(y), np.sin(y)
    return np.array([[1, 0, -sy], [0, cx, sx * cy], [0, -sx, cx * cy]])


def _cone(com, fps, mu, g):
    """Unilateral and friction violations for required net contact acceleration / g; gives local derivatives."""
    support = (com[0] - 2 * com[1] + com[2]) * (fps**2 / g) + [0., 0., 1.]
    xy = np.linalg.norm(support[:2]); z = support[2]
    cone = xy - mu * max(0., z)
    jac = np.zeros((2, 3))
    if z < 0:
        jac[0, 2] = -1.
    if cone > 0:
        jac[1, :2] = support[:2] / max(xy, 1e-12)
        jac[1, 2] = -mu if z > 0 else 0.
    return np.array([max(-z, 0.), max(cone, 0.)]), jac


class _Rows:
    def __init__(self, frames, D):
        self.lookup, self.D = {t: i for i, t in enumerate(frames)}, D
        self.r, self.i, self.j, self.v, self.n = [], [], [], [], 0

    def add(self, res, blocks):
        r = np.atleast_1d(res).ravel()
        if not len(r):
            return
        self.r.append(r)
        for t, block in blocks:
            if t in self.lookup:
                row, col = np.nonzero(block)
                self.i.append(row + self.n); self.j.append(col + self.D * self.lookup[t]); self.v.append(block[row, col])
        self.n += len(r)

    def finish(self, free):
        coo = sparse.coo_matrix((np.concatenate(self.v), (np.concatenate(self.i), np.concatenate(self.j))),
                                shape=(self.n, len(self.lookup) * self.D))
        return np.concatenate(self.r), coo.tocsr()[:, free]


def _q_wxyz(e):
    return Rotation.from_euler('xyz', e).as_quat()[..., [3, 0, 1, 2]]


def _range(points):
    return float(np.linalg.norm(points[:, :2] - points[:1, :2], axis=1).max() * 1000)


def refine(rig, motion, config, *, studio=None, reading=None):
    """Return a new export-compatible motion, JSON diagnostics and the physical model (MJCF)."""
    import mujoco
    from v2r.mujoco_proxy import Proxy
    fk, G, Q, E, P, fps, fk_err = _motion(rig, motion)
    T = len(G)
    kw, spans = _settings(config, T)
    proxy = Proxy(rig, **kw)
    s, H, ground, mu = kw['meters_per_unit'], proxy.size_m, kw['ground_z_m'], kw['friction']
    g = -float(proxy.model.opt.gravity[2])
    obs = None
    if reading is not None:
        if studio is None:
            raise ValueError('Reading cache supplied without project cameras')
        obs = Observations(studio, reading, T, len(proxy.kp_names), s)
    base_q = np.array([proxy.pose(a, b) for a, b in zip(G, Q)])
    base_p, base_c = [], []
    for q in base_q:
        proxy.set_pose(q)
        base_p.append(proxy.points().copy()); base_c.append(proxy.com().copy())
    base_p, base_c = np.array(base_p), np.array(base_c)
    proxy_error = float(np.max(abs(base_p - P * s)))
    if proxy_error > H * 2e-4 + 1e-7:
        raise ValueError(f'MuJoCo FK does not match source points: {proxy_error:g} m')

    feet = kw['feet']; index = {p: proxy.kp_names.index(p) for p in feet}
    targets = {}; chains = {}; windows = []
    for p, a, b in spans:
        k = index[p]; rec = rig['keypoints'][k]; bi = rec['bone']
        if rec['type'] == 'head':
            bi = fk.parent[bi]
        chain = []
        while bi >= 0 and len(chain) < 2:
            if bi in proxy.bone_dofs:
                chain.append(bi)
            bi = fk.parent[bi]
        chains[p] = chain
        anchor = np.r_[np.median(base_p[a:b + 1, k, :2], axis=0), ground + feet[p]]
        windows.append((p, a, b, anchor))
        for t in range(a, b + 1):
            targets.setdefault(t, {})[p] = anchor
    frames = sorted(targets); lookup = {t: i for i, t in enumerate(frames)}
    bones = sorted({b for v in chains.values() for b in v}); ac = [fk.active.index(b) for b in bones]
    D = 3 + 3 * len(bones); dcap = .025 * H / np.sqrt(3.); angcap = math.radians(12.)
    E0 = E.astype(float); Id = np.eye(D)
    lo = np.empty((len(frames), D)); hi = lo.copy()
    lo[:, :3] = -dcap; hi[:, :3] = dcap
    for i, t in enumerate(frames):
        enabled = {b for p in targets[t] for b in chains[p]}
        for j, (bone, ai) in enumerate(zip(bones, ac)):
            sl = slice(3 + j * 3, 6 + j * 3)
            lo[i, sl] = np.maximum(-angcap, fk.limits[ai, :, 0] - E0[t, ai]) if bone in enabled else 0.
            hi[i, sl] = np.minimum(angcap, fk.limits[ai, :, 1] - E0[t, ai]) if bone in enabled else 0.
    free = np.flatnonzero((hi - lo).ravel() > 2e-6)
    def build(flat):
        arr = np.zeros((len(frames), D)); arr.flat[free] = flat
        return arr
    reg = np.r_[np.ones(3), np.full(D - 3, .11 * H)]
    triplets = [t for t in frames if t - 1 in targets and t + 1 in targets]
    first_diff = sorted({i for t in frames for i in (t, t + 1) if 1 <= i < T})
    second_diff = sorted({i for t in frames for i in (t - 1, t, t + 1) if 1 <= i < T - 1})
    zero = np.zeros(D); dfps = fps / 30.
    from functools import lru_cache

    @lru_cache(maxsize=1)
    def system(xbytes):
        x = build(np.frombuffer(xbytes, dtype=float)); rows = _Rows(frames, D); centers = {}; cj = {}
        for i, t in enumerate(frames):
            off = x[i]; e = E0[t, ac] + off[3:].reshape(-1, 3)
            qrot = Q[t].copy()
            if bones:
                qrot[bones] = _q_wxyz(e)
            root = G[t].astype(float); root[:3, 3] += off[:3] / s
            proxy.set_pose(proxy.pose(root, qrot))
            pos = proxy.points(); centers[t] = proxy.com().copy()
            # Chain rule between our bounded XYZ channel changes and MuJoCo's local ball velocities.
            M = np.zeros((proxy.model.nv, D)); M[:3, :3] = np.eye(3)
            for j, b in enumerate(bones):
                M[proxy.bone_dofs[b], 3 + 3*j:6 + 3*j] = _body_rates(e[j])
            cj[t] = proxy.jac_com() @ M
            J = np.array([proxy.jac_point(name) @ M for name in proxy.kp_names])
            for p, anchor in targets[t].items():
                k = index[p]; rows.add(5. * (pos[k] - anchor), [(t, 5. * J[k])])
            # Only modify frames with a named plant. Other proxy feet can avoid the plane
            # in those frames, but are never pinned or interpreted as airborne.
            for p, k in index.items():
                dist = pos[k, 2] - ground - feet[p]
                rows.add([6. * min(0., dist)], [(t, (6. if dist < 0 else 0.) * J[k, 2:3])])
            track = 1. / np.sqrt(len(pos))
            rows.add(track * (pos - base_p[t]), [(t, track * J.reshape(-1, D))])
            rows.add(reg * off, [(t, reg[:, None] * Id)])
            if obs is not None:
                err, project_jac, ids = obs.pixels(t, pos)
                # Robustified residual relative to the source fit: already inconsistent
                # pixels don't become strong pulls merely because we open a contact window.
                orig, _, _ = obs.pixels(t, base_p[t]); w = (2.2 * H / obs.diag / max(1., np.sqrt(len(ids)))
                                                          / np.sqrt(1. + (np.linalg.norm(orig, axis=1) / 6.)**2))
                rows.add((err - orig) * w[:, None], [(t, ((project_jac @ J[ids]) * w[:, None, None]).reshape(-1, D))])
        for t in triplets:
            viol, dv = _cone([centers[t-1], centers[t], centers[t+1]], fps, mu, g)
            # Dimensionless force / body weight -> soft cost in meters, not a measurement.
            w = .012 * H
            rows.add(w * viol, [(j, (w * fps**2 / g * f) * (dv @ cj[j])) for j, f in ((t-1, 1), (t, -2), (t+1, 1))])
        for samples, coeffs, weight in ((first_diff, (-1, 1), 1.2 * dfps), (second_diff, (1, -2, 1), 1.7 * dfps**2)):
            for t in samples:
                js = range(t - 1, t - 1 + len(coeffs)); scale = weight * reg
                val = sum(c * (x[lookup[j]] if j in lookup else zero) for j, c in zip(js, coeffs))
                rows.add(scale * val, [(j, (c * scale)[:, None] * Id) for j, c in zip(js, coeffs)])
        return rows.finish(free)

    x = np.zeros(len(free)); opt_report = {'evaluations': 0, 'termination': 'no declared contact; exact no-op'}
    if frames:
        # Slight source round-off at a hard bound is allowed by the input gate.
        l, h = np.minimum(lo.ravel()[free], 0.), np.maximum(hi.ravel()[free], 0.)
        def fun(y): return system(y.tobytes())[0]
        def jac(y): return system(y.tobytes())[1]
        opt = least_squares(fun, x, jac=jac, bounds=(l, h), method='trf', tr_solver='lsmr',
                            x_scale='jac', ftol=1e-6, xtol=1e-7, gtol=1e-7, max_nfev=45)
        if not np.isfinite(opt.x).all() or not np.isfinite(opt.cost):
            raise ValueError('Non-finite contact solution; refusing output')
        x = opt.x
        opt_report = {'evaluations': int(opt.nfev), 'converged': bool(opt.success), 'termination': str(opt.message),
                      'initial_cost': float(.5 * np.sum(fun(np.zeros_like(x))**2)), 'final_cost': float(opt.cost)}
    result = {k: np.array(v, copy=True) for k, v in motion.items()}
    delta = build(x); actual_q = base_q.copy(); final_c = base_c.copy(); final_p = base_p.copy()
    for i, t in enumerate(frames):
        result['G'][t, :3, 3] += delta[i, :3] / s
        for j, (b, ai) in enumerate(zip(bones, ac)):
            de = delta[i, 3 + 3*j:6 + 3*j]
            if np.any(de):
                result['eul'][t, ai] += de
                q = _q_wxyz(result['eul'][t, ai].astype(float)); result['quat'][t, b] = q if q @ Q[t, b] >= 0 else -q
        actual_q[t] = proxy.pose(result['G'][t], result['quat'][t]); proxy.set_pose(actual_q[t])
        final_p[t] = proxy.points(); final_c[t] = proxy.com()
    if frames:
        # Export source-rig FK, not approximate physical-proxy coordinates.
        result['kp'][frames] = fk.keypoints(result['G'][frames], result['quat'][frames])
    def physics_summary(pos, com, qs):
        viol = np.array([_cone(com[t-1:t+2], fps, mu, g)[0] for t in triplets]); root_forces = []
        # Independent diagnostic: contact-inclusive inverse dynamics, no hidden root actuation.
        # This is a residual hypothetical extra root force, not a measured ground reaction.
        v0, v1 = np.zeros(proxy.model.nv), np.zeros(proxy.model.nv)
        mass = float(proxy.model.body_mass.sum())
        for t in triplets:
            mujoco.mj_differentiatePos(proxy.model, v0, 1./fps, qs[t-1], qs[t]); mujoco.mj_differentiatePos(proxy.model, v1, 1./fps, qs[t], qs[t+1])
            proxy.data.qpos[:] = qs[t]; proxy.data.qvel[:] = .5 * (v0 + v1); proxy.data.qacc[:] = fps * (v1 - v0)
            mujoco.mj_inverse(proxy.model, proxy.data)
            root_forces.append(float(np.linalg.norm(proxy.data.qfrc_inverse[:3]) / (mass * g)))
        gaps = [pos[t, k, 2] - ground - feet[p] for t in frames for p, k in index.items()]
        return {'max_proxy_penetration_mm_edited_frames': float(1000 * max(0., -min(gaps))) if gaps else None,
                'net_force_cone_violation_p90_bw': float(np.percentile(np.linalg.norm(viol, axis=1), 90)) if len(viol) else None,
                'inverse_root_external_force_p90_bw': float(np.percentile(root_forces, 90)) if root_forces else None}
    segments = [{'point': p, 'start': a, 'end': b, 'anchor_world_m': anchor.tolist(),
                 'source_drift_mm': _range(base_p[a:b+1, index[p]]), 'result_drift_mm': _range(final_p[a:b+1, index[p]])}
                for p, a, b, anchor in windows]
    report = {'version': 1, 'experimental': True, 'mujoco_version': mujoco.__version__, 'frames': T, 'fps': fps,
              'config': config, 'scope': 'declared flat-ground plant windows only; no full-body forward tracking or contact inference',
              'input_fk_max_world_units': fk_err, 'proxy_fk_max_m': proxy_error, 'edited_window_frames': len(frames),
              'support_interior_samples': len(triplets), 'segments': segments, 'optimizer': opt_report,
              'adjustable_bones': [rig['bones'][b]['name'] for b in bones], 'root_displacement_max_mm': float(np.max(np.linalg.norm(delta[:, :3], axis=1), initial=0.)*1000),
              'max_local_channel_change_deg': float(np.degrees(np.max(abs(delta[:, 3:]), initial=0.))),
              'before': physics_summary(base_p, base_c, base_q), 'after': physics_summary(final_p, final_c, actual_q),
              'image_evidence': None if obs is None else {'definition': 'per-view fit confidence >= 0.5, in panel; edited windows only',
                       'before': obs.metrics(P * s, frames), 'after': obs.metrics(result['kp'] * s, frames)}}
    from v2r.mujoco_diagnostics import forward_probe
    report['before']['unactuated_root_one_frame'] = forward_probe(proxy, base_q, base_p, base_c, triplets, fps)
    report['after']['unactuated_root_one_frame'] = forward_probe(proxy, actual_q, final_p, final_c, triplets, fps)
    flags = []
    if obs is not None:
        a, b = (report['image_evidence'][key]['p90_px'] for key in ('before', 'after'))
        if a is not None and b > a + 1.: flags.append('per_view_p90_increased_over_1px')
    if any(row['result_drift_mm'] > row['source_drift_mm'] + 1. for row in segments):
        flags.append('at_least_one_plant_drift_increased_over_1mm')
    if report['before']['inverse_root_external_force_p90_bw'] is not None and (
        report['after']['inverse_root_external_force_p90_bw'] > report['before']['inverse_root_external_force_p90_bw'] + .1):
        flags.append('inverse_root_force_residual_increased_over_0.1_body_weights')
    if any(report[key]['unactuated_root_one_frame']['unstable_samples'] for key in ('before', 'after')):
        flags.append('unstable_forward_probe')
    if opt_report.get('converged') is False: flags.append('optimizer_did_not_converge')
    report['review_flags'] = flags  # descriptive screening thresholds; never quality acceptance
    return result, report, proxy.xml


def refine_project(project, source, name, profile, *, export=False):
    """Read one existing result and publish a sibling, never modifying the source or default pipeline."""
    if not all(isinstance(n, str) and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', n) for n in (source, name)) or source == name:
        raise ValueError('Use distinct safe source/output names')
    project = Path(project).resolve(); parent = project / 'out'; src, dst = parent / source, parent / name
    if dst.exists():
        raise FileExistsError(f'Will not overwrite {dst}')
    def load(p): return json.loads(p.read_text(encoding='utf-8'))
    def arrays(p):
        with np.load(p, allow_pickle=False) as z: return {k: z[k] for k in z.files}
    def dump(p, obj): p.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + '\n', encoding='utf-8')
    rig, motion, config = load(project / 'rig.json'), arrays(src / 'motion.npz'), load(Path(profile))
    studio = load(project / 'studio.json') if (project / 'studio.json').is_file() else None
    reading = arrays(src / 'reading.npz') if (src / 'reading.npz').is_file() else None
    source_summary = load(src / 'summary.json') if (src / 'summary.json').is_file() else {}
    result, report, xml = refine(rig, motion, config, studio=studio, reading=reading)
    report['source_result'] = source
    with tempfile.TemporaryDirectory(dir=parent, prefix='.v2r-mj-') as td:
        stage = Path(td); np.savez_compressed(stage / 'motion.npz', **result)
        dump(stage / 'physics.json', report); (stage / 'proxy.xml').write_text(xml, encoding='utf-8')
        if reading is not None: shutil.copyfile(src / 'reading.npz', stage / 'reading.npz')
        if export:
            from v2r.cli import run_blender
            run_blender('export_anim.py', str(project), str(stage / 'motion.npz'), str(stage),
                        json.dumps({'name': name, 'fps': report['fps'], 'render': False, 'check_physics_fbx': True}), log=str(stage / 'export.log'))
            if not (stage / (name + '.fbx')).is_file() or not (stage / (name + '.fbx')).stat().st_size:
                raise RuntimeError('Blender returned without an FBX; result not published')
            checked = stage / 'fbx_readback.json'
            run_blender('verify_mujoco_fbx.py', str(project), str(stage), name, str(checked), log=str(stage / 'readback.log'))
            if not checked.is_file() or load(checked).get('passed') is not True:
                raise RuntimeError('FBX readback failed; refusing to publish a mismatched animation')
        summary = {k: source_summary[k] for k in ('source_video','forced','swap','split_x') if k in source_summary}
        summary.update(status='forced_preview' if source_summary.get('forced') else 'experimental_physics_preview',
                       experimental=True, physics_from=source, source_status=source_summary.get('status'),
                       frames=report['frames'], fps=report['fps'], blender_export=bool(export))
        dump(stage / 'summary.json', summary)
        dst.mkdir(exist_ok=False)  # exclusive reservation; no replacing directories created by another run
        for p in sorted(stage.iterdir(), key=lambda f: f.name == 'summary.json'): os.replace(p, dst / p.name)
    return dst, report
