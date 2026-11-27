"""Frame-rate conversion of a solved motion with locked keyframes (e.g. 24fps video -> 30fps Max scene).

Each locked source frame a_i (artist/auto keyframes, clip start and end) is snapped to the nearest
target frame A_i = round(a_i * tfps / sfps) and keeps its exact source pose there (bit-identical
G / quat / eul / kp). Target frames between two locked frames read the source at the time given by a
piecewise-linear map through (A_i, a_i):
    s(j) = a_i + (j - A_i) * (a_{i+1} - a_i) / (A_{i+1} - A_i)
so the timing of a locked frame moves by at most half a target frame (16.7 ms at 30fps). A segment
between two locked frames is stretched or compressed by at most one target frame in total: a few
percent for long segments, up to 20-25% local speed change for keys only 2-3 source frames apart
(retime.json lists every segment's playback speed).

Sampling a fractional source time: local bone rotations slerp between the two neighbouring source
frames; the root rotation slerps and its rotation centre moves linearly (G = T(c+t) R T(-c), as in
stabilize.py); Euler channels are recomputed from the rotations, picking the branch nearest to the
source values, and clipped to the joint limits (a slerp can leave the Euler box by a fraction of a
degree; those joints get their rotation rebuilt from the clipped Euler); keypoints come from numpy
FK (same as geom.Skeleton, checked on the source frames).

Run this LAST: stabilize / contact / visual_refine read per-video-frame data (reading.npz) and must
work on the source frame rate. The original result is never modified.
"""
import json
import os
import re
import shutil
import time
import numpy as np

KEY_FILES = {"artist": "keyframes_artist.json", "auto": "keyframes_auto.json"}


# ----------------------------------------------------------------------------- math (numpy only)
def quat_mat(q):
    """(...,4) wxyz -> (...,3,3)."""
    q = np.asarray(q, float)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                     2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                     2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1
                    ).reshape(q.shape[:-1] + (3, 3))


def mat_quat(R):
    """(...,3,3) -> (...,4) wxyz (Bar-Itzhack: robust for every rotation)."""
    R = np.asarray(R, float)
    flat = R.reshape(-1, 3, 3)
    out = np.empty((len(flat), 4))
    for n, m in enumerate(flat):
        K = np.array([
            [m[0, 0] - m[1, 1] - m[2, 2], m[1, 0] + m[0, 1], m[2, 0] + m[0, 2], m[2, 1] - m[1, 2]],
            [m[1, 0] + m[0, 1], m[1, 1] - m[0, 0] - m[2, 2], m[2, 1] + m[1, 2], m[0, 2] - m[2, 0]],
            [m[2, 0] + m[0, 2], m[2, 1] + m[1, 2], m[2, 2] - m[0, 0] - m[1, 1], m[1, 0] - m[0, 1]],
            [m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1], m[0, 0] + m[1, 1] + m[2, 2]]]) / 3.0
        _, v = np.linalg.eigh(K)
        x, y, z, s = v[:, -1]
        out[n] = [s, x, y, z]
    return out.reshape(R.shape[:-2] + (4,))


def slerp(q0, q1, u):
    """Shortest-arc slerp. q0, q1 (N,...,4) wxyz; u (N,) in [0,1]."""
    q0 = np.asarray(q0, float)
    q1 = np.asarray(q1, float)
    u = np.asarray(u, float).reshape((-1,) + (1,) * (q0.ndim - 1))
    dot = np.sum(q0 * q1, -1, keepdims=True)
    q1 = np.where(dot < 0, -q1, q1)
    dot = np.clip(np.abs(dot), 0.0, 1.0)
    theta = np.arccos(dot)
    sin = np.sin(theta)
    near = sin < 1e-6
    safe = np.where(near, 1.0, sin)
    a = np.where(near, 1 - u, np.sin((1 - u) * theta) / safe)
    b = np.where(near, u, np.sin(u * theta) / safe)
    out = a * q0 + b * q1
    return out / np.linalg.norm(out, axis=-1, keepdims=True)


def euler_xyz_mat(e):
    """Blender Euler XYZ (radians) -> Rz Ry Rx (same as geom.euler_xyz_np)."""
    x, y, z = e[..., 0], e[..., 1], e[..., 2]
    cx, sx, cy, sy, cz, sz = np.cos(x), np.sin(x), np.cos(y), np.sin(y), np.cos(z), np.sin(z)
    return np.stack([cy * cz, sx * sy * cz - cx * sz, cx * sy * cz + sx * sz,
                     cy * sz, sx * sy * sz + cx * cz, cx * sy * sz - sx * cz,
                     -sy, sx * cy, cx * cy], -1).reshape(e.shape[:-1] + (3, 3))


def mat_euler_near(R, ref):
    """Rotation (...,3,3) -> Euler XYZ, choosing among the two equivalent branches and 2*pi
    wraps the one closest to ref (...,3)."""
    sy = np.clip(-R[..., 2, 0], -1, 1)
    e1 = np.stack([np.arctan2(R[..., 2, 1], R[..., 2, 2]), np.arcsin(sy),
                   np.arctan2(R[..., 1, 0], R[..., 0, 0])], -1)
    e2 = np.stack([e1[..., 0] + np.pi, np.pi - e1[..., 1], e1[..., 2] + np.pi], -1)

    def wrap(e):
        return e + 2 * np.pi * np.round((ref - e) / (2 * np.pi))
    e1, e2 = wrap(e1), wrap(e2)
    pick = (np.sum((e2 - ref) ** 2, -1) < np.sum((e1 - ref) ** 2, -1))[..., None]
    return np.where(pick, e2, e1)


# ----------------------------------------------------------------------------- rig FK (numpy)
class RigFK:
    """Numpy forward kinematics equal to geom.Skeleton.fk_rot, driven by per-bone local quaternions."""

    def __init__(self, rig):
        bones = rig["bones"]
        self.parent = [b["parent"] for b in bones]
        if any(p >= i for i, p in enumerate(self.parent)):
            raise ValueError("rig bones must be parent-first")
        self.W = np.array(rig["world_matrix"], float)
        self.M = np.array([b["rest"] for b in bones], float)
        self.off = np.array([np.linalg.solve(self.M[p], self.M[i]) if p >= 0 else self.M[i]
                             for i, p in enumerate(self.parent)])
        self.active = [i for i, b in enumerate(bones) if b["active"]]
        self.limits = np.radians(np.array([b["limits"] for b in bones], float))[self.active]
        self.center = np.array(rig["center"], float)
        kps = rig["keypoints"]
        self.kp_bone = np.array([k["bone"] for k in kps])
        loc = np.ones((len(kps), 4))
        for n, k in enumerate(kps):
            if k["type"] == "offaxis":
                loc[n, :3] = k["local"]
            elif k["type"] == "tail":
                loc[n, :3] = [0.0, k.get("tail_len", bones[k["bone"]]["length"]), 0.0]
            else:
                loc[n, :3] = 0.0
        self.kp_local = loc

    def keypoints(self, G, quat):
        """G (T,4,4), quat (T,B,4) wxyz -> keypoints (T,K,3)."""
        T, B = quat.shape[:2]
        Q = np.broadcast_to(np.eye(4), (T, B, 4, 4)).copy()
        Q[..., :3, :3] = quat_mat(quat)
        GW = np.linalg.inv(self.W) @ G @ self.W
        A = np.empty_like(Q)
        for i, p in enumerate(self.parent):
            A[:, i] = (GW if p < 0 else A[:, p]) @ self.off[i] @ Q[:, i]
        world = self.W @ A
        return np.einsum("tkij,kj->tki", world[:, self.kp_bone], self.kp_local)[..., :3]


# ----------------------------------------------------------------------------- time map
def to_target(frame, sfps, tfps):
    """Nearest target frame (round half up, same as tools/max2026 vf2mf)."""
    return int(np.floor(frame * tfps / sfps + 0.5))


class FrameCollision(ValueError):
    """Two locked source frames land on the same target frame."""

    def __init__(self, a0, a1, target):
        super().__init__(f"source frames {a0} and {a1} both land on target frame {target}; "
                         "unlock one of them (too close for the target frame rate)")
        self.frames, self.target = (int(a0), int(a1)), int(target)


def time_map(T, sfps, tfps, anchors):
    """Locked source frames -> (anchor table, fractional source time for every target frame).

    anchors: iterable of source frame indices; 0 and T-1 are always added."""
    if T < 2:
        raise ValueError("need at least two source frames")
    if not (np.isfinite(sfps) and np.isfinite(tfps) and sfps > 0 and tfps > 0):
        raise ValueError("fps must be positive and finite")
    src = sorted({0, T - 1} | {int(a) for a in anchors})
    if src[0] < 0 or src[-1] > T - 1:
        raise ValueError(f"locked frames must be within 0..{T - 1}")
    tgt = [to_target(a, sfps, tfps) for a in src]
    for (a0, b0), (a1, b1) in zip(zip(src, tgt), zip(src[1:], tgt[1:])):
        if b1 <= b0:
            raise FrameCollision(a0, a1, b0)
    j = np.arange(tgt[-1] + 1, dtype=float)
    s = np.interp(j, np.array(tgt, float), np.array(src, float))
    # exact integers at the locked frames (np.interp already returns them; make it explicit)
    s[np.array(tgt)] = np.array(src, float)
    table = [{"source_frame": a, "target_frame": b,
              "source_seconds": a / sfps, "target_seconds": b / tfps,
              "shift_ms": (b / tfps - a / sfps) * 1000.0} for a, b in zip(src, tgt)]
    return table, s


# ----------------------------------------------------------------------------- resample
def resample(rig, motion, s):
    """Sample motion (G, quat, eul, kp, fps) at fractional source times s (J,)."""
    if "joint_cones_json" in motion:
        # This standalone NumPy module must not import the PyTorch solver on its default path.
        raise ValueError("retime does not yet support swing/twist-limited results; use the original export or an Euler-only solve")
    fk = RigFK(rig)
    G = np.asarray(motion["G"], float)
    Q = np.asarray(motion["quat"], float)
    E = np.asarray(motion["eul"], float)
    T = len(G)
    if Q.shape[:2] != (T, len(fk.parent)) or E.shape != (T, len(fk.active), 3):
        raise ValueError("motion does not match the prepared rig")
    s = np.asarray(s, float)
    if s.min() < 0 or s.max() > T - 1:
        raise ValueError("source times outside the clip")
    i0 = np.minimum(np.floor(s).astype(int), T - 2)
    u = s - i0
    i1 = i0 + 1
    exact = np.isclose(u, 0.0, atol=1e-12) | np.isclose(u, 1.0, atol=1e-12)
    src_idx = np.where(np.isclose(u, 1.0, atol=1e-12), i1, i0)

    quat = slerp(Q[i0], Q[i1], u)
    # root: rotation slerp, rotation centre linear (G = T(c+t) R T(-c))
    rq = mat_quat(G[:, :3, :3])
    for t in range(1, T):
        if np.dot(rq[t], rq[t - 1]) < 0:
            rq[t] = -rq[t]
    R = quat_mat(slerp(rq[i0], rq[i1], u))
    centres = np.einsum("tij,j->ti", G[:, :3, :3], fk.center) + G[:, :3, 3]
    c = centres[i0] * (1 - u)[:, None] + centres[i1] * u[:, None]
    Gs = np.broadcast_to(np.eye(4), (len(s), 4, 4)).copy()
    Gs[:, :3, :3] = R
    Gs[:, :3, 3] = c - np.einsum("tij,j->ti", R, fk.center)
    ref = E[i0] * (1 - u)[:, None, None] + E[i1] * u[:, None, None]
    eul = mat_euler_near(quat_mat(quat[:, fk.active]), ref)
    # slerp may leave a joint's Euler box by a fraction of a degree (the box is not convex in
    # rotation space); clip like the solver / stabilize do and rebuild those rotations from Euler
    lo, hi = fk.limits[..., 0], fk.limits[..., 1]
    out_box = np.any((eul < lo) | (eul > hi), -1)
    if out_box.any():
        eul = np.clip(eul, lo, hi)
        t_idx, a_idx = np.nonzero(out_box)
        quat[t_idx, np.array(fk.active)[a_idx]] = mat_quat(euler_xyz_mat(eul[t_idx, a_idx]))
    kp = fk.keypoints(Gs, quat)

    # locked / integer source times: exact copies of the source frame
    k = src_idx[exact]
    Gs[exact], quat[exact], eul[exact] = G[k], Q[k], E[k]
    kp[exact] = np.asarray(motion["kp"], float)[k]
    quat = continuous(quat, keep=exact)
    return {"G": Gs, "quat": quat, "eul": eul, "kp": kp}, exact, int(out_box[~exact].sum())


def continuous(q, keep=None):
    """Sign-continuous quaternions along time; frames in `keep` stay exactly as given."""
    q = q.copy()
    for t in range(1, len(q)):
        if keep is not None and keep[t]:
            continue
        q[t] *= np.where(np.sum(q[t] * q[t - 1], -1, keepdims=True) < 0, -1, 1)
    return q


def plan(T, sfps, tfps, anchors):
    """Timing only (no motion data): locked frames, per-segment playback speed. Cheap; used by
    the web preview and by retime_arrays. Raises FrameCollision / ValueError."""
    sfps, tfps = float(sfps), float(tfps)
    table, s = time_map(int(T), sfps, tfps, anchors)
    segments = []
    for a, b in zip(table, table[1:]):
        src_span = (b["source_frame"] - a["source_frame"]) / sfps
        tgt_span = (b["target_frame"] - a["target_frame"]) / tfps
        segments.append({"from_source_frame": a["source_frame"], "to_source_frame": b["source_frame"],
                         "from_target_frame": a["target_frame"], "to_target_frame": b["target_frame"],
                         "from_seconds": a["source_seconds"], "to_seconds": b["source_seconds"],
                         "playback_speed": src_span / tgt_span})
    dev = [abs(x["playback_speed"] - 1) for x in segments]
    return {
        "source_fps": sfps, "target_fps": tfps,
        "source_frames": int(T), "target_frames": len(s),
        "source_duration_seconds": (T - 1) / sfps, "target_duration_seconds": (len(s) - 1) / tfps,
        "locked": table,
        "locked_shift_ms_max": max(abs(r["shift_ms"]) for r in table),
        "segment_speed_deviation_max": max(dev) if dev else 0.0,
        "segments": segments,
    }, s


def retime_arrays(rig, motion, target_fps, anchors):
    """Pure function: returns (motion at target fps, report)."""
    sfps = float(motion["fps"])
    T = len(motion["G"])
    timing, s = plan(T, sfps, float(target_fps), anchors)
    out, exact, clipped = resample(rig, motion, s)
    out["fps"] = float(target_fps)
    fk = RigFK(rig)
    fk_err = float(np.abs(fk.keypoints(np.asarray(motion["G"], float), np.asarray(motion["quat"], float))
                          - np.asarray(motion["kp"], float)).max())
    size = float(rig.get("size", 1.0))
    if fk_err > 1e-4 * max(size, 1e-9) + 1e-5:
        raise ValueError(f"numpy FK does not reproduce the source keypoints (max {fk_err:.3g}); rig/motion mismatch")
    lo, hi = fk.limits[..., 0], fk.limits[..., 1]
    outside = (out["eul"] < lo - 1e-6) | (out["eul"] > hi + 1e-6)
    report = dict(timing)
    report.update({
        "mapping": f"locked frame f -> floor(f * {target_fps:g}/{sfps:g} + 0.5); piecewise-linear time between locked frames",
        "interpolation": "local rotations slerp; root rotation slerp + rotation centre linear; Euler recomputed; keypoints by FK",
        "exact_source_frames_in_target": int(exact.sum()),
        "fk_check_max": fk_err,
        "euler_outside_limits_channels": int(outside.sum()),
        "joints_clipped_to_limits": clipped,
        "source_time_of_target_frame": [round(float(x), 6) for x in s],
    })
    return out, report


# ----------------------------------------------------------------------------- keyframe files
def load_locked_frames(src_dir, keys="detect"):
    """Source frames to lock, from keyframes_artist.json / keyframes_auto.json.

    keys: "detect" (artist if present, else auto, else none), "artist", "auto" or "none"."""
    if keys == "none":
        return [], None, []
    order = ["artist", "auto"] if keys == "detect" else [keys]
    for kind in order:
        path = os.path.join(src_dir, KEY_FILES[kind])
        if not os.path.isfile(path):
            if keys != "detect":
                raise ValueError(f"{KEY_FILES[kind]} not found in {src_dir}")
            continue
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
        rows = [r for r in (doc.get("keyframes") or [])
                if isinstance(r, dict) and isinstance(r.get("frame"), int) and not isinstance(r.get("frame"), bool)]
        frames = [int(r["frame"]) for r in rows]
        return frames, KEY_FILES[kind], rows
    return [], None, []


def choose_anchors(rows, skip_ids=(), extra_anchors=()):
    """Locked source frames = keyframe rows not in skip_ids + extra frames."""
    skip = {str(x) for x in skip_ids}
    return sorted({int(r["frame"]) for r in rows if str(r.get("id")) not in skip} | {int(a) for a in extra_anchors})


def find_collisions(T, sfps, tfps, anchors):
    """Every pair of neighbouring locked frames that lands on the same target frame."""
    src = sorted({0, T - 1} | {int(a) for a in anchors})
    out = []
    for a0, a1 in zip(src, src[1:]):
        b0, b1 = to_target(a0, sfps, tfps), to_target(a1, sfps, tfps)
        if b1 <= b0:
            out.append({"frames": [a0, a1], "target_frame": b0})
    return out


# Which keyframe of a colliding pair stays locked (same order as web/static/retime-panel.js).
PRIORITY = {"start": 9, "end": 9, "impact": 8, "contact": 8, "extreme": 7, "hold_start": 6, "hold_end": 6,
            "anticipation": 5, "rebound": 5, "custom": 4, "technical": 2, "breakdown": 1}


def resolve_collisions(rows, T, sfps, tfps, skip_ids=()):
    """Unlock the weaker keyframe of every pair that lands on one target frame (clip ends always win;
    tie keeps the earlier one). Returns (skip_ids set, dropped rows [{id, frame, type, with_frame}])."""
    skip, dropped = {str(x) for x in skip_ids}, []
    for _ in range(len(rows) + 2):
        c = find_collisions(T, sfps, tfps, choose_anchors(rows, skip))
        if not c:
            return skip, dropped
        a, b = c[0]["frames"]

        def holders(f):
            return [r for r in rows if int(r["frame"]) == f and str(r.get("id")) not in skip]

        def score(f):
            if f in (0, T - 1):
                return 100
            return max((PRIORITY.get(r.get("type"), 3) for r in holders(f)), default=50)
        drop = b if score(b) <= score(a) else a
        hs = holders(drop)
        if not hs:
            raise FrameCollision(a, b, c[0]["target_frame"])
        for r in hs:
            skip.add(str(r.get("id")))
            dropped.append({"id": r.get("id"), "frame": drop, "type": r.get("type"), "with_frame": a if drop == b else b})
    raise FrameCollision(*c[0]["frames"], c[0]["target_frame"])


def preview(T, sfps, tfps, rows, skip_ids=(), extra_anchors=()):
    """Web preview: per-keyframe target frame / locked state and the timing plan, or the
    collisions that prevent it. Pure; no motion data needed."""
    T, sfps, tfps = int(T), float(sfps), float(tfps)
    skip = {str(x) for x in skip_ids}
    extra = sorted({int(a) for a in extra_anchors})
    bad = [a for a in extra if not 0 <= a <= T - 1]
    if bad:
        raise ValueError(f"extra locked frames outside 0..{T - 1}: {bad}")
    anchors = choose_anchors(rows, skip, extra)
    keys = [{"id": r.get("id"), "type": r.get("type"), "note": r.get("note", ""), "origin": r.get("origin"),
             "source_frame": int(r["frame"]), "target_frame": to_target(int(r["frame"]), sfps, tfps),
             "locked": str(r.get("id")) not in skip,
             "shift_ms": (to_target(int(r["frame"]), sfps, tfps) / tfps - int(r["frame"]) / sfps) * 1000.0}
            for r in rows]
    collisions = find_collisions(T, sfps, tfps, anchors)
    result = {"keys": keys, "extra_anchors": extra, "collisions": collisions, "plan": None}
    if not collisions:
        result["plan"], _ = plan(T, sfps, tfps, anchors)
    return result


def keyframe_source(project, source, keys_from=None):
    """Directory whose keyframe files are used: keys_from if given, else the source result, else the
    nearest ancestor in the processing chain (stabilize / contact / visual_refine copies do not copy
    keyframe files, but they keep the frame numbering of the result they were made from)."""
    out = os.path.join(project, "out")
    if keys_from:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", keys_from):
            raise ValueError("keys_from must be a safe output directory name")
        return keys_from
    # Breadth-first over the copy chain: summary.json is copied along, so a copy of a copy can name
    # both its parent and its grandparent; nearest first, every one shares the frame numbering.
    queue, seen = [source], set()
    while queue:
        name = queue.pop(0)
        if name in seen or not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
            continue
        seen.add(name)
        d = os.path.join(out, name)
        if any(os.path.isfile(os.path.join(d, f)) for f in KEY_FILES.values()):
            return name
        try:
            with open(os.path.join(d, "summary.json")) as f:
                s = json.load(f)
        except (OSError, ValueError):
            continue
        if not isinstance(s, dict) or s.get("retimed_from"):
            continue  # a retimed copy has other frame numbers; never borrow across it
        queue += [s.get(k) for k in ("contact_from", "visual_refined_from", "stabilized_from") if s.get(k)]
    return source


def check_keyframe_source(project, source, keys_from, T, sfps):
    """keys_from must describe the same frames as source (same count, same fps, no retime between)."""
    if keys_from == source:
        return
    try:
        with open(os.path.join(project, "out", keys_from, "summary.json")) as f:
            s = json.load(f)
    except (OSError, ValueError):
        raise ValueError(f"keyframe source {keys_from} has no summary.json; cannot check its frame numbering")
    if s.get("retimed_from") or s.get("frames") != T or abs(float(s.get("fps") or 0) - sfps) > 1e-6:
        raise ValueError(f"keyframe source {keys_from} ({s.get('frames')} frames @ {s.get('fps')} fps) does not "
                         f"match {source} ({T} frames @ {sfps:g} fps)")


def retime(project, source, name=None, target_fps=30.0, keys="detect", extra_anchors=(),
           export=True, render=False, skip_ids=(), keys_from=None):
    project = os.path.abspath(project)
    name = name or f"{source}_{target_fps:g}fps"
    for n in (source, name):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", n):
            raise ValueError("source/name must be a safe output directory name")
    if source == name:
        raise ValueError("Do not overwrite the original result")
    src = os.path.join(project, "out", source)
    dst = os.path.join(project, "out", name)
    if os.path.exists(dst):
        raise ValueError("Output already exists; choose another name to preserve previous results")
    with open(os.path.join(project, "rig.json")) as f:
        rig = json.load(f)
    with np.load(os.path.join(src, "motion.npz")) as z:
        motion = {k: z[k].copy() for k in z.files}
    summary = {}
    if os.path.isfile(os.path.join(src, "summary.json")):
        with open(os.path.join(src, "summary.json")) as f:
            summary = json.load(f)
    t0 = time.time()
    keys_from = keyframe_source(project, source, keys_from)
    check_keyframe_source(project, source, keys_from, len(motion["G"]), float(motion["fps"]))
    frames, key_file, rows = load_locked_frames(os.path.join(project, "out", keys_from), keys)
    skip = {str(x) for x in skip_ids}
    unknown = skip - {str(r.get("id")) for r in rows}
    if unknown:
        raise ValueError(f"unlocked keyframe ids not in {key_file or 'any keyframe file'}: {sorted(unknown)}")
    anchors = choose_anchors(rows, skip, extra_anchors)
    out, report = retime_arrays(rig, motion, target_fps, anchors)
    sfps = report["source_fps"]
    report.update({"source": source, "keyframe_file": key_file, "keyframe_source": keys_from, "extra_anchors": sorted({int(a) for a in extra_anchors}),
                   "unlocked_keyframe_ids": sorted(skip)})
    retimed_keys = [{"id": r.get("id"), "type": r.get("type"), "note": r.get("note", ""),
                     "source_frame": int(r["frame"]), "target_frame": to_target(int(r["frame"]), sfps, target_fps),
                     "locked": str(r.get("id")) not in skip}
                    for r in rows]

    os.makedirs(dst)
    np.savez(os.path.join(dst, "motion.npz"), **out)
    with open(os.path.join(dst, "retime.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1, ensure_ascii=False)
    with open(os.path.join(dst, "keyframes_retimed.json"), "w", encoding="utf-8") as f:
        json.dump({"schema": "v2r.keyframes.retimed/1", "source": source, "keyframe_source": keys_from, "source_file": key_file,
                   "source_fps": sfps, "target_fps": float(target_fps), "frames": report["target_frames"],
                   "keyframes": retimed_keys}, f, indent=1, ensure_ascii=False)
    if export:
        from v2r.cli import run_blender
        run_blender("export_anim.py", project, os.path.join(dst, "motion.npz"), dst,
                    json.dumps({"name": name, "fps": float(target_fps), "render": bool(render)}),
                    log=os.path.join(dst, "export.log"))
    summary.update({"status": "retimed", "retimed_from": source, "frames": report["target_frames"],
                    "fps": float(target_fps), "source_fps": sfps, "locked_keyframes": len(report["locked"]),
                    "seconds": time.time() - t0})
    with open(os.path.join(dst, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(f"[v2r] retime done; retimed {source} ({report['source_frames']} @ {sfps:g}fps) -> {name} "
          f"({report['target_frames']} @ {target_fps:g}fps); {len(report['locked'])} locked frames from "
          f"{key_file or 'clip ends only'}, max shift {report['locked_shift_ms_max']:.1f} ms, "
          f"max segment speed change {report['segment_speed_deviation_max'] * 100:.1f}%")
    return report
