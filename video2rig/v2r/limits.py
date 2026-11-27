"""Soft joint limits for the solvers (opt-in; the default is the original hard box).

Hard limits (the original behaviour): every Euler channel is E = mid + half * tanh(p) with [mid - half,
mid + half] = the rig's limit range, so a channel can never leave its range; a reader error that pulls past
the range just leaves the joint pinned at the edge, silently.

Soft limits: the tanh box is widened by margin = margin_frac * span + margin_deg on both sides (only the
expansion is capped at +-180 deg). The loss is zero inside the rig range and quadratic outside:
    weight * sum_over_channels((excess / 10 deg) ** 2), averaged over frames.
Locked channels and narrow channels (span < hard_below_deg, e.g. Biped hinge axes) stay hard.
limit_report() tells which joints left their range, how often and how far (it does not say who is wrong: a
reader error and a range that is too tight for this character look the same).
"""
from collections.abc import Mapping

import numpy as np
import torch

DEFAULTS = {"weight": 0.03, "margin_deg": 20.0, "margin_frac": 0.25, "hard_below_deg": 5.0}
SCALE = np.radians(10.0)


def resolve_options(opts):
    """None selects hard limits; a mapping (including {}) selects soft limits with defaults."""
    if opts is None:
        return None
    if not isinstance(opts, Mapping) or set(opts) - (DEFAULTS.keys() | {"bones"}):
        raise ValueError(f"soft limits must be a mapping with options from {', '.join(DEFAULTS)}, bones")
    resolved = {}
    if "bones" in opts:
        names = opts["bones"]
        if not isinstance(names, (list, tuple)) or not names or not all(isinstance(n, str) and n for n in names):
            raise ValueError("soft limit bones must be a nonempty list of exact bone names")
        resolved["bones"] = sorted(set(names))
    for name, default in DEFAULTS.items():
        value = opts.get(name, default)
        try:
            value = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"soft limit {name} must be finite and nonnegative") from exc
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"soft limit {name} must be finite and nonnegative")
        resolved[name] = value
    return resolved


def soft_box(sk, opts=None, columns=None):
    """Rig and widened bounds in radians, optionally selected/reordered by active-bone columns."""
    o = resolve_options(opts)
    if o is None:
        return None
    lim = sk.t_lim if columns is None else sk.t_lim[columns]
    lo, hi = lim.unbind(-1)
    span = hi - lo
    if not torch.isfinite(lim).all() or (span < 0).any():
        raise ValueError("rig limits must be finite, ordered pairs")
    m = (span.double() * o["margin_frac"] + np.radians(o["margin_deg"])).to(span.dtype)
    m = torch.where((span <= 0) | (span < float(np.radians(o["hard_below_deg"]))), torch.zeros_like(m), m)
    selected = None
    if "bones" in o:
        named = set(o["bones"])
        all_names = [b["name"] for b in sk.rig["bones"]]
        if named - set(all_names):
            raise ValueError(f"unknown soft limit bones: {sorted(named - set(all_names))}")
        ids = sk.active if columns is None else [sk.active[i] for i in columns]
        selected = torch.tensor([all_names[i] in named for i in ids], device=m.device, dtype=torch.bool)
        m = torch.where(selected[:, None], m, 0.0)
    cap = float(np.pi)
    return {"lo": lo, "hi": hi, "selected": selected, "box_lo": torch.minimum(lo, (lo - m).clamp(min=-cap)),
            "box_hi": torch.maximum(hi, (hi + m).clamp(max=cap)), "weight": o["weight"], "opts": o}


def box(sk, soft, columns=None):
    """(mid, half) of the solver's tanh box: the rig range (hard) or the widened box (soft)."""
    if soft is not None:
        lo, hi = soft["box_lo"], soft["box_hi"]
    else:
        lim = sk.t_lim if columns is None else sk.t_lim[columns]
        lo, hi = lim.unbind(-1)
    return (lo + hi) / 2, (hi - lo) / 2


def penalty(E, soft):
    """E (T,A,3) radians -> scalar soft-limit cost (0 inside the rig range)."""
    if not soft or soft["weight"] <= 0:
        return E.sum() * 0
    ex = torch.relu(soft["lo"][None] - E) + torch.relu(E - soft["hi"][None])
    if soft.get("selected") is not None:
        ex = ex * soft["selected"][None, :, None]
    return (ex / SCALE).square().sum((-1, -2)).mean() * soft["weight"]


def _violation_ranges(excess_deg, tol_deg, fps):
    """Runs above tolerance (one side at a time), with the peak excess in each run."""
    above = excess_deg > tol_deg
    changes = np.flatnonzero(np.diff(np.r_[False, above, False]))
    for start, stop in zip(changes[::2], changes[1::2]):
        peak = start + int(np.argmax(excess_deg[start:stop]))
        row = {"start_frame": int(start), "end_frame": int(stop - 1), "peak_frame": int(peak),
               "max_excess_deg": float(excess_deg[peak])}
        if fps is not None:
            row.update(start_seconds=float(start / fps), end_seconds=float(stop / fps),
                       peak_seconds=float(peak / fps))
        yield row


def limit_report(E, rig, soft=None, tol_deg=0.5, fps=None, local_rot=None):
    """Diagnose mixed local rotations; frame indices are zero-based, ends inclusive.

    Cone joints use rest-local matrices (or reconstructed Euler if not supplied).

    Edge counts exclude reported violations; they include tiny excursions within numerical/reporting
    tolerance. An edge-only channel is included when it spends >5% of the clip there.
    """
    bones = [b for b in rig["bones"] if b["active"]]
    lim = np.array([b["limits"] for b in bones], float).reshape(-1, 3, 2)
    E = np.asarray(E, dtype=float)
    if E.ndim != 3 or E.shape[1:] != (len(bones), 3) or not len(E) or not np.isfinite(E).all():
        raise ValueError("limit report needs finite eul (frames, active bones, 3) with at least one frame")
    if not np.isfinite(lim).all() or (lim[..., 0] > lim[..., 1]).any():
        raise ValueError("rig limits must be finite, ordered pairs")
    if not np.isfinite(tol_deg) or tol_deg < 0:
        raise ValueError("limit report tolerance must be finite and nonnegative")
    if fps is not None and (not np.isfinite(fps) or fps <= 0):
        raise ValueError("fps must be finite and positive")
    angles = np.degrees(E)
    lo, hi = lim[..., 0], lim[..., 1]
    out_lo, out_hi = lo - angles, angles - hi
    excess = np.maximum(out_lo, out_hi)
    outside = excess > tol_deg
    span = hi - lo
    edge = (excess >= -0.03 * span) & (span > 5.0) & ~outside
    rows = []
    any_mask = np.zeros(len(E), dtype=bool)
    cones = [j for j, b in enumerate(bones) if b.get("joint_cone") is not None]
    for j, bone in enumerate(bones):
        if j in cones:
            continue
        any_mask |= outside[:, j].any(-1)
        for a, axis in enumerate("XYZ"):
            n_out = int(outside[:, j, a].sum())
            frac_pin = float(edge[:, j, a].mean())
            if not n_out and frac_pin <= 0.05:
                continue
            low, high = out_lo[:, j, a], out_hi[:, j, a]
            peak = int(excess[:, j, a].argmax())
            ranges = [dict(r, side=side) for side, values in (("lo", low), ("hi", high))
                      for r in _violation_ranges(values, tol_deg, fps)]
            ranges.sort(key=lambda r: r["start_frame"])
            rows.append({"bone": bone["name"], "axis": axis, "range_deg": lim[j, a].tolist(),
                         "frames_outside": n_out / len(E), "outside_frame_count": n_out,
                         "max_excess_deg": float(max(excess[peak, j, a], 0.0)),
                         "peak_frame": peak if n_out else None,
                         "side": "lo" if low[peak] > high[peak] else "hi", "frames_at_edge": frac_pin,
                         "outside_ranges": ranges})
    result = {"version": 1, "mode": "soft" if soft is not None else "hard",
              "options": soft["opts"] if soft is not None else None,
              "frames": len(E), "fps": float(fps) if fps is not None else None, "tol_deg": float(tol_deg),
              "meaning": "Limit violations are evidence for review, not proof of reader error or incorrect limits."}
    if cones:
        from v2r.geom import euler_xyz_np
        from v2r.joint_cones import decompose, project_to_limits
        from v2r.pose_limits import cone_spec

        if local_rot is None:
            R = euler_xyz_np(E[:, cones])
        else:
            mats = np.asarray(local_rot, dtype=float)
            if mats.shape != (*E.shape[:2], 3, 3) or not np.isfinite(mats).all():
                raise ValueError("limit report needs finite rest-local rotation matrices for all active bones")
            R = mats[:, cones]
        for col, j in enumerate(cones):
            bone = bones[j]
            spec = bone["joint_cone"]
            axis, radii, tw, center, angle = cone_spec(spec)
            swing, twist = decompose(R[:, col], axis=axis)
            swing_base, _ = project_to_limits(swing, twist, radii, tw, swing_center=center, swing_angle=angle)
            swing_out = np.degrees(np.linalg.norm(swing - swing_base, axis=-1))
            xy = swing - center
            c, s = np.cos(angle), np.sin(angle)
            radius = np.linalg.norm(np.stack((c * xy[:, 0] + s * xy[:, 1], -s * xy[:, 0] + c * xy[:, 1]), -1) / radii,
                                    axis=-1)
            tw_mid = float(np.mean(tw))
            twist = tw_mid + (twist - tw_mid + np.pi) % (2 * np.pi) - np.pi
            tw_low, tw_high = np.degrees(tw[0] - twist), np.degrees(twist - tw[1])
            for kind, sides, at_edge, bound in (
                    ("swing", {"radial": swing_out}, radius >= .97,
                     {"axis_local": spec["axis"],
                      **{k: spec[k] for k in ("swing_radii_deg", "swing_center_deg", "swing_angle_deg")}}),
                    ("twist", {"lo": tw_low, "hi": tw_high},
                     (np.maximum(tw_low, tw_high) >= -.03 * np.degrees(np.ptp(tw))) & (np.ptp(tw) > np.radians(5)),
                     {"range_deg": spec["twist_bounds_deg"], "axis_local": spec["axis"]})):
                side_names = list(sides)
                values = np.stack(list(sides.values()))
                max_out = values.max(0)
                mask = max_out > tol_deg
                n, frac_edge = int(mask.sum()), float(np.mean(at_edge & ~mask))
                any_mask |= mask
                if not n and frac_edge <= .05:
                    continue
                peak = int(max_out.argmax())
                ranges = sorted((dict(r, side=side) for side, v in sides.items() for r in _violation_ranges(v, tol_deg, fps)),
                                key=lambda r: r["start_frame"])
                rows.append({**bound, "bone": bone["name"], "axis": kind,
                             "source": spec.get("source"), "frames_outside": n / len(E), "outside_frame_count": n,
                             "max_excess_deg": float(max(max_out[peak], 0.0)), "peak_frame": peak if n else None,
                             "side": side_names[int(values[:, peak].argmax())], "frames_at_edge": frac_edge,
                             "outside_ranges": ranges})
        result.update(version=2, model="mixed" if len(cones) < len(bones) else "cone",
                      cone_excess="Swing degrees are radial excess in the swing chart, not geodesic distance to the cone.")
    rows.sort(key=lambda r: (not r["outside_frame_count"],
                             -r["max_excess_deg"] if r["outside_frame_count"] else -r["frames_at_edge"],
                             -r["outside_frame_count"]))
    any_outside = int(any_mask.sum())
    result.update(frames_any_outside=any_outside / len(E), outside_frame_count=any_outside, channels=rows)
    if rig.get("joint_limit_config") is not None:
        result["joint_limit_config"] = rig["joint_limit_config"]
    return result
