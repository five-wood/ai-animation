"""Layered solve: Biped bones first, secondary bones after, without feedback.

Stage A solves the root motion and the primary (3ds Max Biped) bones with the existing legacy or
temporal solver on a copy of the rig that has only the primary keypoints: keypoints whose position
depends on the rotation of a secondary bone (hair chains, skirt, ...) are removed, so the secondary
motion in the video cannot pull the head, spine or pelvis, not even through image scale, depth
centring or observation weights (primary_weights).  Keypoints that ride rigidly with Biped bones
(helper bones, the pivot of a hair chain) stay and inform stage A.

Stage B keeps the root motion and every primary rotation exactly as stage A left them and fits only
the secondary bones to all keypoints of the secondary layer (same robust image term and
fps-normalised temporal regularisation as the temporal solver).  A secondary bone that carries a
primary bone in the hierarchy would move it, so such a bone is promoted to primary.

Primary bones are selected by name (default: 3ds Max Biped "Bip001 Pelvis", not "Bip001_L_Hand_Bone").
Bones that are inactive in rig.json (folded, helpers) stay inactive; this module adds no keypoints.
"""
import copy
import re

import numpy as np
import torch

from v2r.geom import Skeleton, Cams, euler_xyz_t
from v2r import limits
from v2r.pose_limits import PoseLimits
from v2r.solve_temporal import rotation_acceleration_loss, robust_square

BIPED_RE = r"^Bip\d+( |$)"


def subset_rig(rig, keep):
    """Copy of rig with only the keypoints `keep` (sorted indices); edges / mirrors remapped."""
    keep = [int(i) for i in keep]
    new = {o: n for n, o in enumerate(keep)}
    out = copy.deepcopy(rig)
    out["keypoints"] = []
    for o in keep:
        k = copy.deepcopy(rig["keypoints"][o])
        if "mirror" in k:
            k["mirror"] = new.get(k["mirror"], -1)
        out["keypoints"].append(k)
    out["edges"] = [[new[a], new[b]] for a, b in rig.get("edges", []) if a in new and b in new]
    return out


def split_layers(rig, primary_re=BIPED_RE):
    """Which active bones are primary / secondary, and which keypoints depend on a secondary bone."""
    bones, kps = rig["bones"], rig["keypoints"]
    rx = re.compile(primary_re)
    active = [i for i, b in enumerate(bones) if b["active"]]
    primary = {i for i in active if rx.search(bones[i]["name"])}
    if not primary:
        raise ValueError(f"no active bone matches the primary pattern {primary_re!r}")
    promoted = []
    for i, b in enumerate(bones):
        if not rx.search(b["name"]):
            continue
        p = b["parent"]
        while p >= 0:
            if bones[p]["active"] and p not in primary:
                primary.add(p)
                promoted.append(bones[p]["name"])
            p = bones[p]["parent"]
    secondary = [i for i in active if i not in primary]
    sec = set(secondary)
    kp_secondary = np.zeros(len(kps), bool)
    for n, k in enumerate(kps):
        b = k["bone"]
        # a head keypoint sits at the bone's pivot: its own rotation does not move it
        chain = [] if k["type"] == "head" else [b]
        p = bones[b]["parent"]
        while p >= 0:
            chain.append(p)
            p = bones[p]["parent"]
        kp_secondary[n] = any(c in sec for c in chain)
    keep = np.flatnonzero(~kp_secondary)
    rig_primary = subset_rig(rig, keep)
    for i in secondary:
        rig_primary["bones"][i]["active"] = False
    return {"primary": sorted(primary), "secondary": secondary, "promoted": sorted(set(promoted)),
            "kp_secondary": kp_secondary, "kp_primary_idx": keep, "rig_primary": rig_primary}


def primary_weights(rig, lay, make_weights, uv, *per_kp, **kw):
    """Observation weights where the primary keypoints' weights are computed from primary keypoints only.

    make_weights(rig, uv, *per_kp, **kw) -> (T,V,K) weights for the given rig (e.g. a closure around
    observations.observation_weights or the legacy bad-frame + clean_tracks path).  per_kp: further arrays
    whose axis 2 (or axis 1 for (T,K,...) arrays, given as ("tk", array)) is the keypoint axis."""
    full = make_weights(rig, uv, *[a[1] if isinstance(a, tuple) else a for a in per_kp], **kw)
    p = lay["kp_primary_idx"]
    sub_args = [a[1][:, p] if isinstance(a, tuple) else a[:, :, p] for a in per_kp]
    sub = make_weights(lay["rig_primary"], uv[:, :, p], *sub_args, **kw)
    out = np.array(full, float, copy=True)
    out[:, :, p] = sub
    return out


def solve_layered(rig, studio, uv, weights, X3, fps, depth=None, mode="legacy", device="cuda",
                  primary_re=BIPED_RE, iters=None, secondary_iters=600, verbose=True,
                  position_strength=400., local_strength=24., depth_strength=.025,
                  robust_pos=.003, robust_rot=.02, soft_limits=None, adaptive_evidence=False, **temporal_kw):
    """Return the usual solver output plus layered metadata in solver_info.

    Soft limits apply to the primary solve and to the trainable secondary channels in stage B.
    """
    if mode not in ("legacy", "temporal"):
        raise ValueError("mode must be legacy or temporal")
    if adaptive_evidence and mode != 'temporal':
        raise ValueError('adaptive_evidence requires the temporal solver')
    if fps is None or not np.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be finite and positive")
    soft_limits = limits.resolve_options(soft_limits)
    uv, weights, X3 = np.asarray(uv, float), np.asarray(weights, float), np.asarray(X3, float)
    lay = split_layers(rig, primary_re)
    ksec, p = lay["kp_secondary"], lay["kp_primary_idx"]
    names = [b["name"] for b in rig["bones"]]
    if verbose:
        print(f"[v2r] layered solve: {len(lay['primary'])} primary bones, secondary "
              f"{[names[i] for i in lay['secondary']]}; {int(ksec.sum())}/{len(ksec)} keypoints follow secondary bones"
              + (f"; promoted to primary (they carry Biped bones): {lay['promoted']}" if lay["promoted"] else ""))
    # ------------------------------------------------------------------ stage A: Biped only, primary keypoints only
    dep_a = None
    if depth is not None:
        # the reader's depth is relative to the mean of all its keypoints: re-centre on the kept ones
        dep_a = np.asarray(depth, float)[:, :, p]
        center = dep_a.mean(-1, keepdims=True)
        if adaptive_evidence:
            # On frames with a missing primary point stage A re-centres both sides
            # on supported points. Don't contaminate those targets with a hidden
            # depth (or lose precision subtracting a large common offset first).
            from v2r.occlusion import usable_views
            supported = usable_views(studio, uv[:, :, p], weights[:, :, p]).any(1)
            center = np.where(supported.all(1)[:, None, None], center, 0.)
        dep_a = dep_a - center
    uv_a, w_a, X_a = uv[:, :, p], weights[:, :, p], X3[:, p]
    if mode == "legacy":
        from v2r.solve import fit
        a = fit(lay["rig_primary"], studio, uv_a, w_a, X_a, depth=dep_a, device=device, iters=iters or 1500,
                verbose=verbose, soft_limits=soft_limits)
    else:
        from v2r.solve_temporal import fit_temporal
        a = fit_temporal(lay["rig_primary"], studio, uv_a, w_a, X_a, fps, depth=dep_a, device=device,
                         verbose=verbose, robust_pos=robust_pos, robust_rot=robust_rot, iters=iters or 850,
                          soft_limits=soft_limits, adaptive_evidence=adaptive_evidence, **temporal_kw)
    sk = Skeleton(rig, device=device)
    T = uv.shape[0]
    pos = {b: j for j, b in enumerate(sk.active)}
    E = np.zeros((T, sk.A, 3))
    for j, b in enumerate(lay["primary"]):
        E[:, pos[b]] = a["eul"][:, j]
    info = {"mode": f"layered-{mode}", "primary_re": primary_re, "soft_limits": soft_limits,
            "primary_bones": [names[i] for i in lay["primary"]],
            "secondary_bones": [names[i] for i in lay["secondary"]],
            "promoted": lay["promoted"],
            "secondary_keypoints": [k["name"] for k, s in zip(rig["keypoints"], ksec) if s],
            "stage_a": a.get("solver_info", {"mode": "legacy", "iters": iters or 1500})}
    td = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32, device=device)
    cams = Cams(studio, device=device)
    G = td(a["G"])
    prim_pos = [pos[b] for b in lay["primary"]]
    sec_pos = [pos[b] for b in lay["secondary"]]
    # Unobserved secondary joints keep a legal, hard-limited pose near rest.
    domain = PoseLimits(sk, soft_limits if ksec.any() else None, columns=sec_pos)
    R_fixed = None
    if domain.cone or "local_rot" in a:
        R_fixed = euler_xyz_t(td(E))
        if "local_rot" in a:
            R_fixed[:, prim_pos] = td(a["local_rot"])
    if not ksec.any():
        lo, hi = sk.limits[lay["secondary"]].transpose(2, 0, 1)
        E[:, sec_pos] = np.clip(0.0, lo, hi)
        with torch.no_grad():
            if R_fixed is None:
                world, kp = sk.fk(G, td(E))
            else:
                R_fixed[:, sec_pos] = euler_xyz_t(td(E[:, sec_pos]))
                if domain.cone:
                    rest = td(np.zeros((T, len(sec_pos), 3)))
                    Es, R_sec, _ = domain.decode(domain.encode(rest))
                    R_fixed[:, sec_pos] = R_sec
                    E[:, sec_pos] = domain.output_euler(Es, R_sec).cpu().numpy()
                world, kp = sk.fk_active_rot(G, R_fixed)
            pred, _ = cams.project_t(kp)
        world, kp, pred = [x.cpu().numpy() for x in (world, kp, pred)]
        info["check"] = {"primary_eul_max_change_rad": 0.0,
                         "primary_world_max_change": float(np.abs(world[:, lay["primary"]] - a["world"][:, lay["primary"]]).max())}
        result = {"G": a["G"], "eul": E, "world": world, "kp": kp, "proj": pred,
                  "rep_px": np.linalg.norm(pred - uv, axis=-1), "skeleton": sk, "layered": info, "solver_info": info}
        if R_fixed is not None:
            result["local_rot"] = R_fixed.cpu().numpy()
        return result
    # ------------------------------------------------------------------ stage B: secondary bones only
    E_fixed = td(E)
    sidx = torch.tensor(sec_pos, dtype=torch.long, device=device)
    ks = torch.tensor(np.flatnonzero(ksec), dtype=torch.long, device=device)
    raw_uv = uv
    evidence = occlusion = None
    if adaptive_evidence:
        from v2r.adaptive_evidence import AdaptiveEvidence
        from v2r.occlusion import OcclusionFallback
        occlusion = OcclusionFallback(sk, studio, uv, weights, fps, columns=sec_pos)
        uv, weights, X3, depth = occlusion.inputs(uv, weights, X3, depth)
        evidence = AdaptiveEvidence(rig, studio, uv, weights, X3, fps, device, destinations=np.flatnonzero(ksec))
    masked = occlusion is not None and occlusion.has_missing
    gap = occlusion is not None and occlusion.has_gap
    with torch.no_grad():
        start = domain.encode(td(np.zeros((T, len(sec_pos), 3))), margin=.05)
        pe = torch.nn.Parameter(occlusion.seed(start, domain) if gap else start)
    acc_valid = occlusion.acc_valid[:, ks] if masked else None
    w_s = weights[:, :, ksec]
    t_uv, t_w = td(uv[:, :, ksec]), td(w_s)
    norm = max(float(np.mean(w_s)), .05)
    w3 = t_w.min(1).values
    active_evidence = evidence is not None and evidence.active
    image_w = t_w * evidence.pos_mix[:,:,ks] if active_evidence else t_w
    depth_w = t_w * evidence.depth_mix[:,None,ks] if active_evidence else t_w
    if active_evidence:
        w3 = w3 * evidence.tri_mix[:,ks]
    t_X = td(X3[:, ksec])
    dep = td(depth) if depth is not None else None
    scale_px = occlusion.scale_px if masked else max(float(np.median(np.ptp(uv.reshape(-1, uv.shape[2], 2), axis=1).max(-1))), 1.)
    dt2 = (fps / 30.) ** 2

    def forward():
        Es, Rs, limits_pose = domain.decode(pe)
        if R_fixed is None:
            world, kp = sk.fk(G, E_fixed.index_copy(1, sidx, Es))
        else:
            R = R_fixed.index_copy(1, sidx, euler_xyz_t(Es) if Rs is None else Rs)
            world, kp = sk.fk_active_rot(G, R)
        return Es, Rs, limits_pose, world, kp

    def objective():
        Es, Rs, limits_pose, world, kp = forward()
        pred, z = cams.project_t(kp)
        e2 = ((pred[:, :, ks] - t_uv) / scale_px).square().sum(-1)
        image = (image_w * (e2 / (e2 + .03 ** 2)) * .03 ** 2 * 1000).mean() / norm
        pos3 = (w3 * ((kp[:, ks] - t_X).square().sum(-1) / sk.size ** 2).clamp(max=.04)).mean() * .5 / norm
        total = image + pos3
        terms = {"image": image, "tri3d": pos3}
        if active_evidence:
            extra = evidence.extra_terms(pred, kp, scale_px, norm, sk.size, len(ks))
            total = total + sum(extra.values())
            terms.update(extra)
        local = euler_xyz_t(Es) if Rs is None else Rs
        if gap:
            fallback = occlusion.local_terms(local)
            total = total + sum(fallback.values())
            terms.update(fallback)
        if T > 2:
            acc = (kp[2:, ks] - 2 * kp[1:-1, ks] + kp[:-2, ks]) / sk.size * dt2
            acc2 = robust_square(acc.square().sum(-1), robust_pos)
            world_acc = (acc2 * acc_valid if masked else acc2).mean() * position_strength
            local_acc = rotation_acceleration_loss(local, fps, robust_rot) * local_strength
            total = total + world_acc + local_acc
            terms.update(world_acc=world_acc, local_acc=local_acc)
        if dep is not None and depth_strength > 0:
            dz = (occlusion.depth_residual(z, dep, sk.size) if masked else
                  (z - z.mean(-1, keepdim=True)) / sk.size - dep)
            d = (depth_w * dz[:, :, ks].square()).mean() * depth_strength / norm
            total = total + d
            terms["depth"] = d
        if domain.soft is not None:
            terms["limits"] = domain.penalty(Es, limits_pose)
            total = total + terms["limits"]
        mid_cost = pe.square()
        total = total + 1e-3 * (mid_cost.masked_fill(occlusion.gap[..., None], 0.) if gap else mid_cost).mean()
        return total, terms

    opt = torch.optim.Adam([pe], lr=.03)
    for i in range(secondary_iters):
        for g in opt.param_groups:
            g["lr"] = .03 * (.15 + .85 * (1 - i / max(secondary_iters, 1)))
        opt.zero_grad()
        loss, terms = objective()
        loss.backward()
        opt.step()
        if verbose and (i % 200 == 0 or i == secondary_iters - 1):
            print(f"[v2r] secondary it {i} loss {loss.item():.5f} " +
                  " ".join(f"{k}={v.item():.5f}" for k, v in terms.items()), flush=True)
    polish = torch.optim.LBFGS([pe], lr=.6, max_iter=60, tolerance_grad=1e-8, tolerance_change=1e-10,
                               line_search_fn="strong_wolfe")

    def closure():
        polish.zero_grad()
        l, _ = objective()
        l.backward()
        return l

    polish.step(closure)
    with torch.no_grad():
        Es, Rs, _, world, kp = forward()
        loss, terms = objective()
        pred, _ = cams.project_t(kp)
        E_out = E_fixed.index_copy(1, sidx, domain.output_euler(Es, Rs))
        R_out = None if R_fixed is None else R_fixed.index_copy(1, sidx, euler_xyz_t(Es) if Rs is None else Rs)
    E_out, world, kp, pred = [x.detach().cpu().numpy() for x in (E_out, world, kp, pred)]
    # checks: Biped rotations untouched, Biped bone world matrices identical to stage A
    if not (np.isfinite(E_out).all() and np.isfinite(a["G"]).all()):
        raise RuntimeError("layered solve produced non-finite rotations")
    eul_diff = float(np.abs(E_out[:, prim_pos] - a["eul"]).max())
    wdiff = float(np.abs(world[:, lay["primary"]] - a["world"][:, lay["primary"]]).max())
    if eul_diff != 0.0:
        raise RuntimeError(f"layered solve changed a primary rotation by {eul_diff}")
    rep_px = np.linalg.norm(pred - raw_uv, axis=-1)
    info.update(stage_b={"iters": secondary_iters, "objective": float(loss),
                         "adaptive_evidence": evidence.summary if evidence is not None else {'enabled': False},
                         "terms": {k: float(v) for k, v in terms.items()},
                         "position_strength": position_strength, "local_strength": local_strength,
                         "depth_strength": depth_strength, "robust_pos": robust_pos, "robust_rot": robust_rot},
                check={"primary_eul_max_change_rad": eul_diff, "primary_world_max_change": wdiff},
                reproj_px={"primary_median": float(np.median(rep_px[:, :, ~ksec])),
                           "primary_p90": float(np.percentile(rep_px[:, :, ~ksec], 90)),
                           "secondary_median": float(np.median(rep_px[:, :, ksec])),
                           "secondary_p90": float(np.percentile(rep_px[:, :, ksec], 90))})
    if occlusion is not None:
        info['stage_b']['occlusion_fallback'] = occlusion.summary
    if verbose:
        print(f"[v2r] layered: primary bones unchanged by stage B (world max change {wdiff:.2e}); reprojection "
              f"primary median {info['reproj_px']['primary_median']:.2f}px, secondary median "
              f"{info['reproj_px']['secondary_median']:.2f}px")
    result = {"G": a["G"], "eul": E_out, "world": world, "kp": kp, "proj": pred, "rep_px": rep_px,
              "skeleton": sk, "layered": info, "solver_info": info}
    if R_out is not None:
        result["local_rot"] = R_out.cpu().numpy()
    return result
