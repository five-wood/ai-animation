"""Rest-local swing/twist rotations and limits in angular swing coordinates.

Rotations act on column vectors, R = R_swing @ R_twist (twist acts first).
Quaternions are wxyz; Blender XYZ Euler input means Rz @ Ry @ Rx, as in
:mod:`v2r.geom`. All angles are radians. The swing is the axis-angle log of
the shortest rotation from the rest bone axis to its rotated direction,
represented by two coordinates in the plane orthogonal to the rest axis.
For local +Y the default coordinates are about +X and +Z, respectively.

All functions accept NumPy arrays or Torch tensors, preserve the primary
input's floating dtype/device, and broadcast leading dimensions (e.g. poses
(T,A,...) with per-bone parameters (A,...)). Differentiation in Torch does
not use an Euler inverse. The genuine geometric ambiguities are an exact
180-degree swing (the bone points backwards) and the signed twist branch
cut at +/-pi; these are not Euler gimbal lock.
"""
import math

import numpy as np
import torch

from .geom import euler_xyz_np, euler_xyz_t


_DEFAULT_AXIS = (0.0, 1.0, 0.0)


def _torch(x):
    return isinstance(x, torch.Tensor)


def _float(x):
    if _torch(x):
        return x if x.is_floating_point() else x.to(torch.get_default_dtype())
    x = np.asarray(x)
    return x if np.issubdtype(x.dtype, np.floating) else x.astype(float)


def _like(x, ref):
    if _torch(ref):
        return torch.as_tensor(x, dtype=ref.dtype, device=ref.device)
    return np.asarray(x, dtype=ref.dtype)


def _shape(x, trailing, name):
    if x.shape[-len(trailing):] != trailing:
        raise ValueError(f"{name} must have shape (...,{','.join(map(str, trailing))})")
    return x


def _eps(x):
    return (torch.finfo if _torch(x) else np.finfo)(x.dtype).eps


def _stack(xs, axis=-1):
    return (torch.stack if _torch(xs[0]) else np.stack)(xs, axis)


def _cat(xs):
    return (torch.cat if _torch(xs[0]) else np.concatenate)(xs, -1)


def _where(c, x, y):
    return (torch.where if _torch(c) else np.where)(c, x, y)


def _broadcast(x, y):
    return (torch.broadcast_tensors if _torch(x) else np.broadcast_arrays)(x, y)


def _broadcast_pair(swing, twist):
    if swing.shape[:-1] != twist.shape:
        swing, t = _broadcast(swing, twist[..., None])
        twist = t[..., 0]
    return swing, twist


def _norm(x):
    return (torch.linalg.vector_norm if _torch(x) else np.linalg.norm)(x, axis=-1)


def _amax(x):
    return (torch.amax if _torch(x) else np.amax)(x, -1, keepdims=True)


def _sqrt(x):
    return (torch.sqrt if _torch(x) else np.sqrt)(x)


def _sin(x):
    return (torch.sin if _torch(x) else np.sin)(x)


def _cos(x):
    return (torch.cos if _torch(x) else np.cos)(x)


def _atan2(y, x):
    return (torch.atan2 if _torch(y) else np.arctan2)(y, x)


def _clip(x, lo, hi):
    return (torch.clamp if _torch(x) else np.clip)(x, lo, hi)


def _positive(x):
    return x.clamp_min(0.0) if _torch(x) else np.maximum(x, 0.0)


def _unit(x):
    # Scale before the norm, even for non-unit quaternions with large/small magnitudes.
    x = x / _amax(abs(x))
    return x / _norm(x)[..., None]


def _dot(x, y):
    return (x * y).sum(-1)


def _cross(x, y):
    # Broadcast even when only one operand has batch dimensions.
    return _stack((x[..., 1] * y[..., 2] - x[..., 2] * y[..., 1],
                   x[..., 2] * y[..., 0] - x[..., 0] * y[..., 2],
                   x[..., 0] * y[..., 1] - x[..., 1] * y[..., 0]))


def _make_basis(a, reference=None):
    eye = _like(((1, 0, 0), (0, 1, 0), (0, 0, 1)), a)
    normal = _cross(eye[abs(a).argmin(-1)], a)
    if reference is not None:
        ref = _shape(_like(reference, a), (3,), "reference")
        scale = _amax(abs(ref))
        ref = ref / _where(scale > 0, scale, 1.0)
        ref_normal = _cross(ref, a)
        normal = _where((_norm(ref_normal) > 4 * _eps(a))[..., None], ref_normal, normal)
    # a x (ref x a) is the projected reference. Computing it this way
    # avoids a longitudinal residual for an almost parallel reference.
    u = _unit(_cross(a, normal))
    return _stack((u, _cross(u, a)), axis=-1)


def swing_basis(axis=_DEFAULT_AXIS, reference=None):
    """Build an orthonormal basis (...,3,2) for the plane normal to `axis`.

    The first column is the projection of `reference` if given and not
    parallel; otherwise use the least-aligned Cartesian axis (X/Y/Z tie
    order). The second column is column1 cross axis. For a changing axis,
    supply a stable, non-parallel reference to avoid basis-switch seams.
    `axis` must be finite and nonzero but need not be unit length.
    """
    return _make_basis(_unit(_shape(_float(axis), (3,), "axis")), reference)


def _axis_basis(x, axis, basis):
    a = _unit(_shape(_like(axis, x), (3,), "axis"))
    b = _make_basis(a) if basis is None else _shape(_like(basis, x), (3, 2), "basis")
    return a, b[..., 0], b[..., 1]


def _quat_from_matrix(R):
    # Select the largest quaternion component to avoid degeneracy near pi or
    # tiny trace. Each row is its corresponding 4*q_i*q. No unsafe square
    # roots or divisions on discarded branches (important for autograd).
    xx, yy, zz = R[..., 0, 0], R[..., 1, 1], R[..., 2, 2]
    ww, xi = (1 + xx) + (yy + zz), (1 + xx) - (yy + zz)
    yi, zi = (1 - xx) + (yy - zz), (1 - xx) - (yy - zz)
    wx, wy, wz = R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]
    xy, xz, yz = R[..., 0, 1] + R[..., 1, 0], R[..., 0, 2] + R[..., 2, 0], R[..., 1, 2] + R[..., 2, 1]
    idx = _stack((ww, xi, yi, zi)).argmax(-1)[..., None]
    v = _where(idx == 0, _stack((ww, wx, wy, wz)),
               _where(idx == 1, _stack((wx, xi, xy, xz)),
                      _where(idx == 2, _stack((wy, xy, yi, yz)), _stack((wz, xz, yz, zi)))))
    return _unit(v)


def _matrix_from_quat(q):
    w, x, y, z = (q[..., i] for i in range(4))
    return _stack((1 - 2 * (y*y + z*z), 2 * (x*y - w*z), 2 * (x*z + w*y),
                   2 * (x*y + w*z), 1 - 2 * (x*x + z*z), 2 * (y*z - w*x),
                   2 * (x*z - w*y), 2 * (y*z + w*x), 1 - 2 * (x*x + y*y))).reshape(q.shape[:-1] + (3, 3))


def decompose(rotation, *, axis=_DEFAULT_AXIS, representation="matrix", basis=None):
    """Rotation -> (swing (...,2), signed twist (...,), in [-pi, pi)).

    `representation` is 'matrix' (proper SO(3), no scale), 'quat' (nonzero
    wxyz, either sign), or 'euler' (Blender XYZ). If supplied, `basis` is an
    orthonormal (...,3,2) basis perpendicular to `axis`, e.g. `swing_basis`.
    At a backwards-pointing bone the split is non-unique: set twist to zero
    and choose the sign of the pi swing so its dominant coordinate is
    nonnegative (first coordinate breaks ties).
    """
    rotation = _float(rotation)
    if representation == "euler":
        _shape(rotation, (3,), "rotation")
        rotation = (euler_xyz_t if _torch(rotation) else euler_xyz_np)(rotation)
        representation = "matrix"
    if representation == "matrix":
        q = _quat_from_matrix(_shape(rotation, (3, 3), "rotation"))
    elif representation == "quat":
        q = _unit(_shape(rotation, (4,), "rotation"))
    else:
        raise ValueError("representation must be 'matrix', 'quat' or 'euler'")
    a, u, v = _axis_basis(q, axis, basis)
    w, qv = q[..., 0], q[..., 1:]
    p = _dot(qv, a)
    # w + p*a is the unnormalized twist quaternion. If both components
    # vanish the minimal swing is pi; treat roundoff-sized values as zero.
    w, p = _broadcast(w, p)
    r = _norm(_stack((w, p)))
    pole = r <= 4 * _eps(q)
    norm = _where(pole, 1.0, r)
    tw, tp = _where(pole, 1.0, w) / norm, _where(pole, 0.0, p) / norm
    # Canonicalize the twist only; independent of the input quaternion sign.
    flip = (tw < 0) | ((tw == 0) & (tp > 0))
    twist = 2 * _atan2(_where(flip, -tp, tp), _where(flip, -tw, tw))
    twist = _where(twist >= math.pi, twist - math.tau, twist)

    # q_swing = q * inverse(q_twist), using the *uncanonicalized* tw,tp.
    # Both factors flip under q -> -q, leaving q_swing unchanged with
    # nonnegative scalar r. Discard the numerical residual along the axis.
    perp = qv - p[..., None] * a
    sv = tw[..., None] * perp - tp[..., None] * _cross(perp, a)
    su, sv = _dot(sv, u), _dot(sv, v)
    dominant = _where(abs(su) >= abs(sv), su, sv)
    flip_swing = pole & (dominant < 0)
    swing_sin = _stack((_where(flip_swing, -su, su), _where(flip_swing, -sv, sv)))
    s2 = _dot(swing_sin, swing_sin)
    small = s2 < 1e-6
    s = _sqrt(_where(small, 1.0, s2))
    # Near identity use 2*asin(s)/s series with the correct derivative.
    factor = _where(small, 2 + s2 / 3 + 0.15 * s2 * s2,
                    2 * _atan2(s, _where(pole, 0.0, r)) / s)
    return _broadcast_pair(factor[..., None] * swing_sin, twist)


def compose(swing, twist, *, axis=_DEFAULT_AXIS, representation="matrix", basis=None):
    """Compose R_swing @ R_twist to a 'matrix' or wxyz 'quat'.

    `swing` is (...,2) in the plane basis; `twist` is scalar or (...,).
    Quaternion output has unit length but its sign is not canonicalized.
    For a unique shortest swing chart use ||swing|| < pi; larger coordinates
    still compose but no longer round-trip as unique parameters.
    """
    swing = _shape(_float(swing), (2,), "swing")
    twist = _like(twist, swing)
    a, u, v = _axis_basis(swing, axis, basis)
    rotvec = swing[..., 0, None] * u + swing[..., 1, None] * v
    theta2 = _dot(rotvec, rotvec)
    small = theta2 < 1e-4
    theta = _sqrt(_where(small, 1.0, theta2))
    sh = _where(small, 0.5 - theta2 / 48 + theta2 * theta2 / 3840, _sin(0.5 * theta) / theta)
    ws = _where(small, 1 - theta2 / 8 + theta2 * theta2 / 384, _cos(0.5 * theta))
    vs = sh[..., None] * rotvec
    wt, vt = _cos(0.5 * twist), _sin(0.5 * twist)[..., None] * a
    qw = ws * wt - _dot(vs, vt)
    qv = ws[..., None] * vt + wt[..., None] * vs + _cross(vs, vt)
    q = _cat((qw[..., None], qv))
    if representation == "quat":
        return q
    if representation == "matrix":
        return _matrix_from_quat(q)
    raise ValueError("representation must be 'matrix' or 'quat'")


def euler_from_matrix(rotation):
    """Extract Blender XYZ Euler angles for compatibility/export, not fitting.

    The middle angle is in [-pi/2, pi/2]. At its singularity, choose z=0
    and put the coupled x/z rotation into x so Rz @ Ry @ Rx still reconstructs
    the original rotation (within floating-point precision).
    """
    R = _shape(_float(rotation), (3, 3), "rotation")
    cy = _norm(R[..., :2, 0])
    lock = cy <= 4 * _eps(R)
    y = _atan2(-R[..., 2, 0], cy)
    z = _atan2(_where(lock, 0.0, R[..., 1, 0]), _where(lock, 1.0, R[..., 0, 0]))
    # Use the second row of Rz(-z) @ R, where cos(x) and -sin(x) are
    # unscaled. Separately inferring x from the (small) bottom row near
    # a pole can amplify roundoff independently of z and spoil reconstruction.
    cz, sz = _cos(z), _sin(z)
    x = _atan2(sz * R[..., 0, 2] - cz * R[..., 1, 2], cz * R[..., 1, 1] - sz * R[..., 0, 1])
    return _stack((x, y, z))


def _ellipse(swing, radii, center, angle):
    swing = _shape(_float(swing), (2,), "swing")
    radii = _shape(_like(radii, swing), (2,), "swing_radii")
    center = _shape(_like(center, swing), (2,), "swing_center")
    angle = _like(angle, swing)
    return swing, radii, center, _cos(angle), _sin(angle)


def _to_unit_ellipse(swing, radii, center, c, s):
    d = swing - center
    return _stack((c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1])) / radii


def _from_unit_ellipse(z, radii, center, c, s):
    p = z * radii
    return center + _stack((c * p[..., 0] - s * p[..., 1], s * p[..., 0] + c * p[..., 1]))


def _interval(twist, bounds, ref):
    t = _like(twist, ref)
    bounds = _shape(_like(bounds, ref), (2,), "twist_bounds")
    lo, hi = bounds[..., 0], bounds[..., 1]
    half = (hi - lo) / 2
    mid = lo + half
    return t, lo, hi, mid, half


def _align_twist(t, lo, hi, mid):
    floor = torch.floor if _torch(t) else np.floor
    k = floor((t - mid + math.pi) / math.tau)
    # Preserve exact inputs on this interval, including both endpoints on
    # a full turn. Otherwise use the representative closest to its center.
    return _where((lo <= t) & (t <= hi), t, t - math.tau * k)


def limit_excess(swing, twist, swing_radii, twist_bounds, *, swing_center=(0, 0), swing_angle=0):
    """Return nonnegative (normalized swing radial excess, twist excess in radians).

    The ellipse is given by two positive `swing_radii`, a `swing_center`
    in the original swing coordinates, and `swing_angle` from the first
    coordinate toward the second, placing the first principal semi-axis
    along (cos(angle), sin(angle)). Use an ellipse contained in ||swing|| < pi
    for an unambiguous constraint in rotation space.

    `twist_bounds=(lo, hi)` is a continuous real interval, 0 <= hi-lo <= 2*pi;
    a crossing may be written [170,190] degrees (converted to radians).
    Twist is periodic and compared using the representative nearest the
    interval center. A zero-width interval locks the twist. Inputs and
    limit parameters must be finite; numeric bounds are caller-validated.
    """
    ellipse = _ellipse(swing, swing_radii, swing_center, swing_angle)
    swing_excess = _positive(_norm(_to_unit_ellipse(*ellipse)) - 1)
    t, lo, hi, mid, _ = _interval(twist, twist_bounds, ellipse[0])
    t = _align_twist(t, lo, hi, mid)
    return _broadcast(swing_excess, _positive(lo - t) + _positive(t - hi))


def project_to_limits(swing, twist, swing_radii, twist_bounds, *, swing_center=(0, 0), swing_angle=0):
    """Radially project swing from the ellipse center and clamp periodic twist.

    The swing projection is *not* a Euclidean nearest-point projection.
    Returned twist uses the configured interval's real-valued branch.
    Parameters and units are as in `limit_excess`.
    """
    ellipse = _ellipse(swing, swing_radii, swing_center, swing_angle)
    z = _to_unit_ellipse(*ellipse)
    r = _norm(z)
    outside = r > 1
    projected = _from_unit_ellipse(z / _where(outside, r, 1.0)[..., None], *ellipse[1:])
    t, lo, hi, mid, _ = _interval(twist, twist_bounds, ellipse[0])
    swing = _where(outside[..., None], projected, ellipse[0])
    return _broadcast_pair(swing, _clip(_align_twist(t, lo, hi, mid), lo, hi))


def bounded_parameters(raw_swing, raw_twist, swing_radii, twist_bounds, *, swing_center=(0, 0), swing_angle=0):
    """Smooth hard-limit parameters (compose the returned swing and twist).

    The raw unconstrained swing is mapped to the open unit disk by
    z = raw / sqrt(1 + ||raw||^2), then transformed to the ellipse.
    Raw twist uses tanh mapped to the configured interval. The closure
    may be reached at finite precision. A zero-width twist is constant.
    """
    raw, radii, center, c, s = _ellipse(raw_swing, swing_radii, swing_center, swing_angle)
    scale = _clip(_amax(abs(raw)), 1.0, None)
    scaled = raw / scale
    z = scaled / _sqrt(_dot(scaled, scaled) + (1.0 / scale[..., 0])**2)[..., None]
    t, lo, hi, mid, half = _interval(raw_twist, twist_bounds, raw)
    tanh = torch.tanh if _torch(t) else np.tanh
    return _broadcast_pair(_from_unit_ellipse(z, radii, center, c, s), _clip(mid + half * tanh(t), lo, hi))


def unbounded_parameters(swing, twist, swing_radii, twist_bounds, *, swing_center=(0, 0), swing_angle=0, margin=1e-4):
    """Invert `bounded_parameters` for finite initialization of hard limits.

    Boundary/outside swing and twist are brought into normalized radius and
    twist <= 1-margin in absolute value, then inverted. The effective
    margin is at least two machine epsilons. A locked twist initializes to
    raw zero. Interior points farther than the margin round-trip unchanged.
    """
    if not 0 < margin < 1:
        raise ValueError("margin must be strictly between zero and one")
    ellipse = _ellipse(swing, swing_radii, swing_center, swing_angle)
    cap = 1.0 - max(margin, 2 * _eps(ellipse[0]))
    z = _to_unit_ellipse(*ellipse)
    r = _norm(z)
    z = z / _where(r > cap, r / cap, 1.0)[..., None]
    r = _clip(r, None, cap)
    raw_s = z / _sqrt((1 - r) * (1 + r))[..., None]
    t, lo, hi, mid, half = _interval(twist, twist_bounds, ellipse[0])
    d = (_align_twist(t, lo, hi, mid) - mid) / _where(half > 0, half, 1.0)
    d = _where(half > 0, _clip(d, -cap, cap), 0.0)
    atanh = torch.atanh if _torch(d) else np.arctanh
    return _broadcast_pair(raw_s, atanh(d))
