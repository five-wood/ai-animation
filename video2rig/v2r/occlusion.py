"""Sparse-observation fallback, internal to the opt-in adaptive solver.

A heatmap peak is not a visibility label. Abstain only when *no* view has usable
position evidence. A local rotation is unsupported only if *every* marker it can
move is unsupported. Decisions are fixed before fitting, not inferred from the pose.
"""
import numpy as np
import torch


LOW_SUPPORT = .12  # same evidence boundary as the adaptive single-view/short-gap gates


def usable_views(studio, uv, weights):
    dims = np.array([[c.get('w', studio['panel_w']), c.get('h', studio['panel_h'])]
                     for c in studio['cams']])
    inside = ((uv >= 0) & (uv < dims[None, :, None, :])).all(-1)
    return inside & (weights >= LOW_SUPPORT)


def moved_keypoints(sk, bone_ids):
    """FK dependencies, independent of labels, drawing edges and skeleton proportions.

    A head is at its own pivot; a nonzero tail/offaxis offset isn't. Skip chains
    of coincident pivots too. Sum link lengths rather than using rest head-to-point
    distance: a folded chain can put a movable descendant at the pivot *at rest*.
    """
    result = {b: [] for b in bone_ids}
    head = (sk.W @ sk.M)[:, :3, 3]
    eps = sk.size * 1e-6
    for k, owner in enumerate(sk.kp_bone):
        b = owner
        reach = np.linalg.norm((sk.W @ sk.M[b])[:3, :3] @ sk.kp_local[k])
        while b >= 0:
            if b in result and reach > eps:
                result[b].append(k)
            p = sk.parent[b]
            if p >= 0:
                reach += np.linalg.norm(head[b] - head[p])
            b = p
    return result


class OcclusionFallback:
    def __init__(self, sk, studio, uv, weights, fps, columns=None):
        self.fps = float(fps)
        usable = usable_views(studio, uv, weights)
        self.missing = ~usable.any(1)  # T,K; one surviving view vetoes abstention
        self.has_missing = bool(self.missing.any())
        self.stereo = usable.sum(1) >= 2
        td = lambda x: torch.as_tensor(x, dtype=sk.dtype, device=sk.device)
        self.scale_px = None
        if self.has_missing:
            # Do not let an unobserved heatmap argmax define the image scale or
            # the relative-depth origin of *other* joints. A singleton has no extent.
            hi = np.where(usable[..., None], uv, -np.inf).max(2)
            lo = np.where(usable[..., None], uv, np.inf).min(2)
            spans = (hi - lo).max(-1)[usable.sum(2) >= 2]
            fallback_span = .5 * min(studio['panel_w'], studio['panel_h'])
            self.scale_px = max(float(np.median(spans)) if spans.size else fallback_span, 1.)
            ref = np.where(usable, weights, 0.)
            self.depth_ref = td(ref / np.maximum(ref.sum(2, keepdims=True), 1e-12))
            self.has_depth_ref = torch.as_tensor(usable.any(2, keepdims=True), device=sk.device)
            self.recenter = torch.as_tensor(self.missing.any(1)[:, None, None], device=sk.device)
            present = ~self.missing
            self.acc_valid = td(present[:-2] & present[1:-1] & present[2:])

        bone_ids = sk.active if columns is None else [sk.active[i] for i in columns]
        moved = moved_keypoints(sk, bone_ids)
        gap = np.ones((len(uv), len(bone_ids)), bool)
        for j, b in enumerate(bone_ids):
            if moved[b]:
                gap[:, j] = self.missing[:, moved[b]].all(1)
        self.has_gap = bool(gap.any())
        self.gap = torch.as_tensor(gap, device=sk.device)
        self.whole = np.flatnonzero(gap.all(0)).tolist()
        if self.whole:
            # With no observations don't use a widened soft-limit envelope as the
            # reference. Some rigs have hinges/cones whose legal range excludes zero.
            from v2r.geom import euler_xyz_t
            from v2r.pose_limits import PoseLimits
            hard = PoseLimits(sk, columns=columns)
            zero = sk.t_lim.new_zeros(1, len(bone_ids), 3)
            self.rest_e, rest_r, _ = hard.decode(hard.encode(zero, margin=1e-5))
            self.rest_r = euler_xyz_t(self.rest_e) if rest_r is None else rest_r
        steps = gap[1:] | gap[:-1]
        self.steps = td(steps) if steps.any() else None
        ranges = {}
        source = np.broadcast_to(np.arange(len(uv))[:, None], gap.shape).copy()
        for j in np.flatnonzero(gap.any(0)):
            starts, ends = np.flatnonzero(np.diff(np.r_[False, gap[:, j], False])).reshape(-1, 2).T
            ranges[sk.rig['bones'][bone_ids[j]]['name']] = np.stack([starts, ends - 1], axis=1).tolist()
            seen = np.flatnonzero(~gap[:, j])
            if seen.size:
                source[:seen[0], j] = seen[0]
                source[seen[-1]+1:, j] = seen[-1]
        self.seed_frame = torch.as_tensor(source, device=sk.device, dtype=torch.long) if self.has_gap else None
        self.summary = {'min_view_support': LOW_SUPPORT, 'missing_point_frames': int(self.missing.sum()),
                        'unsupported_rotation_frames': int(gap.sum()),
                        'unsupported_ranges_inclusive': ranges,
                        'whole_clip_bones': [sk.rig['bones'][bone_ids[j]]['name'] for j in self.whole]}

    def inputs(self, uv, weights, X3, depth):
        """Finite dummies with exactly zero loss weight; raw readings stay untouched."""
        if not self.has_missing:
            return uv, weights, X3, depth
        m = self.missing[:, None]
        return (np.where(m[..., None], 0., uv), np.where(m, 0., weights),
                np.where(self.missing[..., None], 0., X3),
                None if depth is None else np.where(m, 0., depth))

    def depth_residual(self, z, target, size):
        # Reader depth is relative to the full point-set mean. Removing markers
        # requires changing the origin on BOTH sides, and only on affected frames.
        ordinary = (z - z.mean(-1, keepdim=True)) / size - target
        z0 = (z * self.depth_ref).sum(-1, keepdim=True)
        d0 = (target * self.depth_ref).sum(-1, keepdim=True)
        centered = (z - z0) / size - (target - d0)
        return torch.where(self.recenter, centered.masked_fill(~self.has_depth_ref, 0.), ordinary)

    def seed(self, encoded, domain):
        """Initial values only, not keys or targets: clip ends start at the nearest
        supported warm pose, channels unsupported throughout start near feasible rest.
        Gather feasible parameters without averaging across Euler/cone branch cuts.
        """
        params = encoded.gather(0, self.seed_frame[..., None].expand_as(encoded))
        if self.whole:
            neutral = domain.encode(self.rest_e, self.rest_r)
            params[:, self.whole] = neutral[:, self.whole]
        return params

    def local_terms(self, R):
        """Soft priors on parent-relative SO(3), never world-space pose locks.

        An acceleration prior alone permits a constant wrong angular velocity. Penalising
        speed on edges touching unsupported frames limits that drift and naturally uses
        either/both supported boundaries. A completely unanchored channel instead prefers
        rest, within the existing pose domain. No guessed angular velocity is extrapolated.
        """
        terms = {}
        if self.steps is not None:
            step2 = .5 * (R[1:] - R[:-1]).square().sum((-1, -2))
            terms['unsupported_local_speed'] = (self.steps * step2).mean() * (2. * (self.fps / 30.) ** 2)
        if self.whole:
            dist2 = .5 * (R[:, self.whole] - self.rest_r[:, self.whole]).square().sum((-1, -2))
            terms['unanchored_local_rest'] = .2 * dist2.sum(1).mean() / R.shape[1]
        return terms
