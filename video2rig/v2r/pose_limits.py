"""Mixed Euler/elliptical swing-twist domains for the fitting optimizers.

The geometry path uses rest-local rotation matrices for FK and costs. XYZ Euler is
only a compatibility representation for exported cone rotations.
"""
import re

import numpy as np
import torch

from v2r import limits
from v2r.geom import euler_xyz_t


MAX_SWING_DEG = 179.5


def cone_spec(record):
    """Validated cone parameters, radians except for the unit anatomical axis."""
    def number(key, shape):
        q = np.asarray(record[key], dtype=float)
        if q.shape != shape or not np.isfinite(q).all():
            raise ValueError(f"{key} must have shape {shape} and be finite")
        return q

    axis = number("axis", (3,))
    norm = np.linalg.norm(axis)
    if not np.isclose(norm, 1.0, atol=1e-5):
        raise ValueError("cone axis must be unit-length in the bone's rest-local frame")
    radii = number("swing_radii_deg", (2,))
    center = number("swing_center_deg", (2,))
    angle = number("swing_angle_deg", ())
    twist = number("twist_bounds_deg", (2,))
    if (radii <= 0).any() or np.linalg.norm(center) + radii.max() >= MAX_SWING_DEG:
        raise ValueError(f"ellipse radii must be positive and the swing chart must stay below {MAX_SWING_DEG:g} degrees")
    if not 0 <= twist[1] - twist[0] <= 360 or abs(twist.mean()) > 360:
        raise ValueError("twist must be an ordered range no wider than 360 degrees; wrap it near zero")
    return (axis / norm, np.radians(radii), np.radians(twist), np.radians(center), np.radians(angle))


def _estimated_cones(rig):
    """Approximate the prepared rig's existing Euler limits with cones.

    Use the bone's direction toward its descendants, not Blender +Y by convention.
    Project the two transverse range centers and flexion magnitudes onto a swing chart.
    Single-axis joints, manual overrides and ambiguous axes are left unchanged.
    """
    from v2r.geom import Skeleton
    from v2r.joint_cones import swing_basis

    sk = Skeleton(rig)
    axes, sources = sk.limb_axes()
    out = {}
    for i in sk.active:
        b = rig["bones"][i]
        if b.get("hinge") or b.get("joint") in {"elbow", "knee"} or b.get("limits_source") == "override":
            continue
        if re.search(r"\b(forearm|calf)\b", b["name"], re.I):
            continue
        axis = axes[i]
        if sources[i] == "y":
            # No observable child axis: use the rig's explicit anatomical axis if known.
            match = re.search(r"twist=([XYZ])", b.get("limits_note", ""))
            if not match:
                continue
            axis = np.eye(3)["XYZ".index(match[1])]
        k = int(np.abs(axis).argmax())
        if abs(axis[k]) < 0.85:
            continue  # no reliable association between current scalar priors and this oblique axis
        uv = [j for j in range(3) if j != k]
        lim = np.asarray(b["limits"], dtype=float)
        span = np.diff(lim, axis=1).ravel()
        if not np.isfinite(lim).all() or (span < 0).any() or (span[uv] < 5).any():
            continue
        basis = swing_basis(axis)
        P = basis.T[:, uv]
        # Image of the transverse ellipse in the orthonormal swing chart.
        U, radii, _ = np.linalg.svd(P * (span[uv] / 2))
        center = P @ lim[uv].mean(axis=1)
        ang = np.degrees(np.arctan2(U[1, 0], U[0, 0]))
        twist = lim[k] if axis[k] > 0 else -lim[k, ::-1]
        spec = {"axis": axis.tolist(), "swing_radii_deg": radii.tolist(),
                "swing_center_deg": center.tolist(), "swing_angle_deg": float(ang),
                "twist_bounds_deg": twist.tolist(), "source": "estimated_from_existing_euler_prior",
                "axis_source": sources[i] if sources[i] != "y" else "rig_twist_axis"}
        try:
            cone_spec(spec)
        except ValueError:
            continue
        out[b["name"]] = spec
    return out


def configure_rig(rig, model="euler"):
    """Choose the prepared Euler limits or convert them to cones on a per-run copy."""
    if model == "euler":
        return rig
    if model != "cone":
        raise ValueError("joint limit model must be euler or cone")
    active = {b["name"] for b in rig["bones"] if b["active"]}
    cones = _estimated_cones(rig)
    bones = [dict(b) for b in rig["bones"]]
    for b in bones:
        if b["name"] in cones:
            b["joint_cone"] = cones[b["name"]]
        else:
            b.pop("joint_cone", None)
    return dict(rig, bones=bones, joint_limit_config={
        "requested_model": model, "active_bones": len(active), "cone_bones": sorted(cones),
        "euler_fallback_bones": sorted(active - cones.keys()),
    })


def require_euler_motion(motion, operation):
    """Guard legacy post-processes that would silently apply obsolete Euler boxes."""
    if "joint_cones_json" in motion:
        raise ValueError(f"{operation} does not yet support swing/twist-limited results; "
                         "use the original export or an Euler-only solve")


class PoseLimits:
    """One unconstrained 3-vector per active bone, either Euler box or swing(2)+twist(1)."""

    def __init__(self, sk, soft_limits=None, columns=None):
        self.sk = sk
        self.soft = limits.soft_box(sk, soft_limits, columns=columns)
        self.mid, self.half = limits.box(sk, self.soft, columns=columns)
        chosen = sk.active if columns is None else [sk.active[i] for i in columns]
        records = [sk.rig["bones"][i].get("joint_cone") for i in chosen]
        self.cone = [i for i, r in enumerate(records) if r is not None]
        self.plain = [i for i, r in enumerate(records) if r is None]
        if not self.cone:
            return
        from v2r import joint_cones as jc

        self.jc = jc
        params = [np.asarray(x) for x in zip(*(cone_spec(records[i]) for i in self.cone))]
        to_tensor = lambda x: torch.as_tensor(x, dtype=sk.dtype, device=sk.device)
        self.axis, self.radii, self.twist, self.center, self.angle = map(to_tensor, params)
        # Use the same float64 chart as cone estimation and reporting, even on GPU.
        self.axes = {"axis": self.axis, "basis": to_tensor(jc.swing_basis(params[0]))}
        self.geom = {"swing_center": self.center, "swing_angle": self.angle}
        self.box_radii, self.box_twist = self.radii, self.twist
        if self.soft is not None:
            # Preserve thin axes and give each other semi-axis a finite safety envelope.
            opts = self.soft["opts"]
            margin = np.radians(opts["margin_deg"])
            narrow = np.radians(opts["hard_below_deg"])
            cap = np.radians(MAX_SWING_DEG) - torch.linalg.vector_norm(self.center, dim=-1, keepdim=True)
            widened = torch.minimum(self.radii * (1.0 + 2.0 * opts["margin_frac"]) + margin, cap)
            self.box_radii = torch.where(2.0 * self.radii >= narrow, widened, self.radii)
            tw_span = self.twist[:, 1] - self.twist[:, 0]
            tw_mid = self.twist.mean(-1)
            tw_half = torch.minimum(tw_span * (0.5 + opts["margin_frac"]) + margin,
                                    torch.full_like(tw_span, np.pi))
            tw_half = torch.where((tw_span > 0) & (tw_span >= narrow), tw_half, tw_span * 0.5)
            self.box_twist = torch.stack((tw_mid - tw_half, tw_mid + tw_half), -1)
            selected = self.soft["selected"]
            if selected is not None:
                on = selected[self.cone, None]
                self.box_radii = torch.where(on, self.box_radii, self.radii)
                self.box_twist = torch.where(on, self.box_twist, self.twist)
            self.euler_soft = dict(self.soft, lo=self.soft["lo"][self.plain], hi=self.soft["hi"][self.plain],
                                   selected=None if selected is None else selected[self.plain])

    def encode(self, E, R=None, margin=.0001, cone_outside_margin=None):
        raw = torch.atanh(((E - self.mid) / self.half.clamp(min=1e-6)).clamp(-1 + margin, 1 - margin))
        if self.cone:
            cone_R = euler_xyz_t(E[..., self.cone, :]) if R is None else R[..., self.cone, :, :]
            swing, twist = self.jc.decompose(cone_R, **self.axes)
            a, b = self.jc.unbounded_parameters(swing, twist, self.box_radii, self.box_twist,
                                                margin=margin, **self.geom)
            if cone_outside_margin is not None:
                # Initializing a newly out-of-domain rotation almost on the hard boundary
                # leaves very little gradient. Preserve feasible warm starts, but back off
                # a little on the precise DOF that had to be truncated.
                s_ex, t_ex = self.jc.limit_excess(swing, twist, self.box_radii, self.box_twist, **self.geom)
                s0, t0 = self.jc.unbounded_parameters(swing, twist, self.box_radii, self.box_twist,
                                                       margin=cone_outside_margin, **self.geom)
                a = torch.where((s_ex > 1e-6)[..., None], s0, a)
                b = torch.where(t_ex > 1e-6, t0, b)
            raw[..., self.cone, :] = torch.cat((a, b[..., None]), -1)
        return raw

    def decode(self, raw):
        E = self.mid + self.half * torch.tanh(raw)
        if not self.cone:
            return E, None, None
        c = raw[..., self.cone, :]
        swing, twist = self.jc.bounded_parameters(c[..., :2], c[..., 2], self.box_radii, self.box_twist, **self.geom)
        R = euler_xyz_t(E)
        R[..., self.cone, :, :] = self.jc.compose(swing, twist, **self.axes)
        return E, R, (swing, twist)

    def penalty(self, E, st):
        if not self.cone:
            return limits.penalty(E, self.soft)
        if self.soft is None or self.soft["weight"] == 0:
            return E.sum() * 0
        swing, twist = st
        swing_base, _ = self.jc.project_to_limits(swing, twist, self.radii, self.twist, **self.geom)
        _, twist_out = self.jc.limit_excess(swing, twist, self.radii, self.twist, **self.geom)
        sq = (swing - swing_base).square().sum(-1) + twist_out.square()
        if self.soft["selected"] is not None:
            sq = sq * self.soft["selected"][self.cone]
        return limits.penalty(E[..., self.plain, :], self.euler_soft) + (
            sq.sum(-1).mean() * (self.soft["weight"] / limits.SCALE ** 2))

    def output_euler(self, E, R):
        if not self.cone:
            return E
        E = E.clone()
        E[..., self.cone, :] = self.jc.euler_from_matrix(R[..., self.cone, :, :])
        return E

    def legacy_acceleration(self, E, R):
        if not self.cone:
            return (E[2:] - 2 * E[1:-1] + E[:-2]).pow(2).mean()
        a = E[:, self.plain]
        ea = (a[2:] - 2 * a[1:-1] + a[:-2]).square().sum((-1, -2))
        m = R[:, self.cone]
        d = m[:-1].transpose(-1, -2) @ m[1:]
        ra = (d[1:] - d[:-1]).square().sum((-1, -2, -3)) * .5
        return (ea + ra).mean() / (3 * E.shape[1])
