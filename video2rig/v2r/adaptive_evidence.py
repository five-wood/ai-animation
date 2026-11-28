"""Conservative, offline evidence substitution for the two-view temporal solver.

No changes to the rig, the raw observations or their identities. Gates depend on
camera/reader evidence, never on agreement with the optimizing pose. An unambiguous
rigid segment can supply direction when its measured length is incompatible; short
bracketed gaps can borrow an orientation, not an absolute position, from nearby frames.
"""
import numpy as np
import torch

from v2r.geom import Cams
from v2r.occlusion import LOW_SUPPORT


def _ramp(x, lo, hi):
    return np.clip((x - lo) / (hi - lo), 0., 1.)


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-10)


def _similarity(M):
    gram = M.T @ M
    scale2 = np.trace(gram) / 3
    return scale2 > 1e-14 and np.max(np.abs(gram / scale2 - np.eye(3))) < 1e-3


def rigid_segments(rig):
    """Directed head->immediate child head / own tail. Never assume drawing edges are rigid.

    Skeleton FK permits inherited scale. Reject nonuniform/sheared rest frames because
    the world length can then genuinely depend on pose.
    """
    bones, kps = rig['bones'], rig['keypoints']
    heads = {}
    for i, k in enumerate(kps):
        if k['type'] == 'head':
            heads.setdefault(k['bone'], []).append(i)
    if not _similarity(np.asarray(rig['world_matrix'], float)[:3, :3]):
        return []
    safe = []
    for b in bones:
        safe.append(_similarity(np.asarray(b['rest'], float)[:3, :3]) and (b['parent'] < 0 or safe[b['parent']]))
    segments = []
    for d, k in enumerate(kps):
        i = k['bone']
        p = bones[i]['parent'] if k['type'] == 'head' else i if k['type'] == 'tail' else -1
        if p < 0 or not safe[i] or len(heads.get(p, ())) != 1:
            continue
        s = heads[p][0]
        L = np.linalg.norm(np.subtract(kps[d]['rest_world'], kps[s]['rest_world']))
        if np.isfinite(L) and L > .012 * rig['size']:
            segments.append((s, d, L))
    return segments


def _short_bridge(anchor, directions, fps):
    """Only interpolate between two nearby, mutually compatible stereo directions.

    No extrapolation across clip ends, long gaps or opposite directions. Interpolate
    rigid directions in world space, so root translation cannot move the target.
    """
    target = np.zeros_like(directions)
    strength = np.zeros(anchor.shape)
    for j in range(anchor.shape[1]):
        valid = np.flatnonzero(anchor[:, j])
        for l, r in zip(valid[:-1], valid[1:]):
            dt = (r - l) / fps
            if r <= l + 1 or dt > .22:
                continue
            v0, v1 = directions[l, j], directions[r, j]
            agree = float(_ramp(v0 @ v1, .45, .85))
            if not agree:
                continue
            f = np.arange(l + 1, r)
            alpha = ((f - l) / (r - l))[:, None]
            target[f, j] = _unit((1 - alpha) * v0 + alpha * v1)
            strength[f, j] = agree * (1 - .5 * dt / .22)
    return target, strength


def _evidence(rig, studio, uv, weights, X, fps, segments):
    s, d, length = [np.asarray(a) for a in zip(*segments)]
    T, V, K = weights.shape
    cams = Cams(studio)
    # Evaluate the triangulation independently of the fit. Only *positive-depth*,
    # well-separated rays with endpoints in frame can establish a metric length.
    # An unsupported DLT point may sit on/behind the camera. Treat it as unavailable,
    # not as a very certain but enormous bone.
    with np.errstate(divide='ignore', invalid='ignore'):
        projected = np.moveaxis(cams.project_np(X), 0, 1)
    centers = -np.einsum('vji,vj->vi', cams.R, cams.t)
    ray = _unit(X[:, None] - centers[None, :, None])
    sin_parallax = np.linalg.norm(np.cross(ray[:, 0], ray[:, 1]), axis=-1)
    residual = np.linalg.norm(projected[..., :2] - uv, axis=-1)
    pix = max(2., .004 * np.hypot(cams.w, cams.h))
    in_view = ((uv[..., 0] >= 0) & (uv[..., 0] < cams.w) & (uv[..., 1] >= 0) & (uv[..., 1] < cams.h))
    pair_w = np.minimum(weights[:, :, s], weights[:, :, d]) * (in_view[:, :, s] & in_view[:, :, d])
    two_view_w = pair_w.min(1)
    world_seg = X[:, d] - X[:, s]
    measured = np.linalg.norm(world_seg, axis=-1)
    direction = _unit(world_seg)
    world_error = np.abs(measured - length)
    seg_uv = uv[:, :, d] - uv[:, :, s]
    seg_px = np.linalg.norm(seg_uv, axis=-1)
    # Pixel noise propagated to the 3D endpoints (coarse conservative scale).
    fmin = np.min(np.diagonal(cams.K[:, :2, :2], axis1=1, axis2=2), axis=-1)
    depth = projected[..., 2]
    pos_ok = (depth > 1e-6).all(1)
    depth_scale = np.maximum(depth, 0.) / fmin[None, :, None]
    noise3 = pix * depth_scale.max(1) / np.maximum(sin_parallax, .08)
    discrepancy = world_error / np.maximum(length, 1e-10)
    point_res = residual.max(axis=1)
    point_stereo = pos_ok & (sin_parallax > .20) & (point_res < 1.5 * pix)
    stereo_ok = point_stereo[:,s] & point_stereo[:,d]
    supported = stereo_ok & (two_view_w >= .30)
    # The endpoint uncertainty floor matters especially on short bones. A vanishing
    # projected edge has no reliable screen direction even if 3D length is wrong.
    noise_allow = np.hypot(noise3[:, s], noise3[:, d])
    mismatch = _ramp((world_error - noise_allow) / length, .12, .32) * supported
    view_dir = _unit(seg_uv)
    view_gate = mismatch[:, None] * _ramp(seg_px, 2 * pix, 6 * pix)
    pos_mix = np.ones((T,V,K))
    pos_mix[:, :, d] = 1. - .98 * view_gate
    tri_mix = np.ones((T,K))
    tri_mix[:, d] = 1. - .98 * mismatch
    # Distinguish (a) a missing view, from (b) two strong views contradicting the
    # metric rig. Do not choose a 'correct' view when only their disagreement is known.
    endpoint_w = weights[:, :, d] * in_view[:, :, d]
    # A weak *parent* alone is not evidence against a confidently observed child.
    # Conversely two endpoints seen in different views do not establish a 2D direction.
    single = (endpoint_w.min(1) < LOW_SUPPORT) & (pair_w.max(1) >= .30)
    missing = endpoint_w.max(1) < LOW_SUPPORT
    # High detector confidence does not guarantee metric depth (bad baseline,
    # negative depth or inconsistent rays). Abstain on derived 3D even when we
    # cannot identify which image is wrong. Distinguish from occlusion in stats.
    ambiguous_depth = ((endpoint_w.min(1) >= .30) &
                       ((~pos_ok[:,d]) | (sin_parallax[:,d] < .12) | (point_res[:,d] > 3 * pix)))
    anchor = supported & (discrepancy < .18) & (seg_px.max(1) > 4 * pix)
    history, hist_w = _short_bridge(anchor, direction, fps)
    # In the single-view case keep full 2D position evidence; interpolate just the
    # otherwise weakly observed component along the supported camera's line of sight.
    best_view = pair_w.argmax(1)
    # Use an observed pixel, not unreliable triangulated depth, for this ray.
    uv1 = np.concatenate([uv[:, :, d], np.ones((T,V,len(d),1))], -1)
    dirs_cam = np.einsum('vij,tvej->tvei', np.linalg.inv(cams.K), uv1)
    dirs_world = _unit(np.einsum('vji,tvej->tvei', cams.R, dirs_cam))
    best_ray = dirs_world[np.arange(T)[:,None],best_view,np.arange(len(d))[None,:]]
    bridge_w = hist_w * (single | missing | ambiguous_depth)
    # 3D reconstructed from a very weak second view is not additional independent
    # evidence. The surviving original 2D weights are NOT reduced.
    tri_mix[:, d] *= np.where(single | missing | ambiguous_depth, .1, 1.)
    # The parent's pixel must be trustworthy too for a relative screen direction.
    dir_w = .98 * pair_w * view_gate
    depth_mix = np.ones((T,K))
    depth_mix[:,d] = 1. - .98 * mismatch  # only confirmed length conflict, not a single poor view
    return dict(s=s, d=d, length=length, pos_mix=pos_mix, tri_mix=tri_mix, depth_mix=depth_mix, view_dir=view_dir,
                dir_w=dir_w, history=history, bridge_w=bridge_w, single=single, missing=missing,
                ambiguous_depth=ambiguous_depth, best_ray=best_ray,
                mismatch=mismatch, seg_px=seg_px)


class AdaptiveEvidence:
    """Fixed, per-run gates; torch evaluates residuals but cannot learn to deactivate them."""

    def __init__(self, rig, studio, uv, weights, X, fps, device, destinations=None):
        self.summary = {'enabled': True, 'version': 1, 'rigid_segments': 0, 'direction_segment_frames': 0,
                        'single_view_segment_frames': 0, 'short_depth_bridges': 0, 'short_direction_bridges': 0,
                        'ambiguous_stereo_depth': 0, 'unbridged_low_support': 0, 'active': False}
        self.active = False
        seg = rigid_segments(rig)
        if destinations is not None:
            keep = set(destinations)
            seg = [edge for edge in seg if edge[1] in keep]
        self.summary['rigid_segments'] = len(seg)
        if len(studio['cams']) != 2 or not seg:
            return
        data = _evidence(rig, studio, uv, weights, X, fps, seg)
        bridge = data['bridge_w'] > 0
        self.summary.update(direction_segment_frames=int((data['dir_w'].max(1)>0).sum()),
                            single_view_segment_frames=int(data['single'].sum()),
                            short_depth_bridges=int((bridge & data['single']).sum()),
                            short_direction_bridges=int((bridge & (data['missing'] | data['ambiguous_depth'])).sum()),
                            ambiguous_stereo_depth=int(data['ambiguous_depth'].sum()),
                            unbridged_low_support=int(((~bridge) & (data['missing'] | data['ambiguous_depth'])).sum()))
        self.active = bool(bridge.any() or (data['tri_mix'] < 1).any())
        self.summary['active'] = self.active
        if not self.active:
            return
        for k in ('s','d','length','pos_mix','tri_mix','depth_mix','view_dir','dir_w','history','bridge_w','single','best_ray'):
            dt = torch.long if k in ('s','d') else torch.bool if k == 'single' else torch.float32
            setattr(self,k,torch.as_tensor(data[k], dtype=dt, device=device))
        self.has_dir = bool((data['dir_w'] > 0).any())
        self.has_bridge = bool(bridge.any())

    def extra_terms(self, pred, kp, scale_px, weight_norm, body_size, npoints=None):
        terms = {}
        npoints = pred.shape[2] if npoints is None else npoints
        if self.has_dir:
            # Remove radial pressure, retain orthogonal displacement AND polarity.
            # Replace (not duplicate) the weakened point evidence. An extra sign
            # term rejects a reversed edge without enforcing the observed length.
            delta = pred[:,:,self.d] - pred[:,:,self.s]
            along = (delta * self.view_dir).sum(-1)
            perp = delta - along[...,None] * self.view_dir
            e2 = (perp.square().sum(-1) + torch.relu(-along).square()) / scale_px**2
            rho = .03**2 * 1000 * e2 / (e2 + .03**2)
            terms['segment_direction'] = ((self.dir_w * rho).sum(-1) / npoints).mean() / weight_norm
        if self.has_bridge:
            delta = (kp[:,self.d] - kp[:,self.s]) - self.history * self.length[None,:,None]
            # A bounded prior, never a hard interpolation or endpoint constraint.
            e2 = torch.where(self.single, (delta*self.best_ray).sum(-1).square(), delta.square().sum(-1)) / body_size**2
            rho = e2 / (e2 + .06**2) * .06**2
            terms['short_direction_prior'] = (self.bridge_w * rho).sum(-1).mean() * (80. / npoints)
        return terms
