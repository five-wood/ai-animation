"""video -> checked -> joints -> 3D -> skeleton -> FBX/GLB/BVH + side-by-side lab video."""
import os
import json
import time
import subprocess
import numpy as np
import cv2

from v2r.geom import Cams, mat_to_quat_np
from v2r.read import load_reader, read_video_frames, find_split, split_views, run_reader, write_video
from v2r.solve import fix_swaps, triangulate_all, consistency_report, fit, clean_tracks
from v2r.viz import draw_kps, put_title, composite_bg
from v2r.cli import run_blender
from v2r.diagnostics import build_diagnostics, save_reading, make_diagnostic_video
from v2r.limits import limit_report, resolve_options, soft_box


def smooth_quats_sign(q):
    """q (T,B,4): make consecutive quaternions use the same hemisphere."""
    q = q.copy()
    for t in range(1, q.shape[0]):
        s = np.sign((q[t] * q[t - 1]).sum(-1, keepdims=True))
        s[s == 0] = 1
        q[t] *= s
    return q


def calibrate_first_frame(project, rig, uv, conf, n0=3):
    """Seedance starts from our reference picture, so the first frames show the rest pose.
    Fit a per-view 2D similarity (scale + shift) mapping the reader's rest-pose joints onto
    the studio projection; apply only if the first frames really match the rest pose and the
    correction is meaningful (video re-framed / resized by the generator)."""
    path = os.path.join(project, "rest_kp2d.json")
    if not os.path.exists(path):
        return None
    rest = json.load(open(path))
    studio = json.load(open(os.path.join(project, "studio.json")))
    views = []
    params = []
    for v, c in enumerate(studio["cams"]):
        tgt = np.array(rest["proj"][c["name"]])[:, :2]
        src = uv[:n0, v].mean(0)
        w = conf[:n0, v].min(0)
        w = w / max(w.sum(), 1e-9)
        ms, mt = (w[:, None] * src).sum(0), (w[:, None] * tgt).sum(0)
        ss = np.sqrt((w * ((src - ms) ** 2).sum(1)).sum())
        st_ = np.sqrt((w * ((tgt - mt) ** 2).sum(1)).sum())
        s = st_ / max(ss, 1e-9)
        res = np.sqrt((w * (((src - ms) * s + mt - tgt) ** 2).sum(1)).sum())
        size = np.ptp(tgt, 0).max()
        ok = res < 0.06 * size  # first frames really are the rest pose
        shift = (mt - ms * s)
        meaningful = abs(s - 1) > 0.02 or np.linalg.norm(mt - ms) > 0.02 * size
        views.append({"view": c["name"], "scale": float(s), "tx": float(mt[0] - ms[0]), "ty": float(mt[1] - ms[1]),
                      "rest_match_px": float(res), "used": bool(ok and meaningful)})
        params.append((s, shift, ok and meaningful))
    if not any(p[2] for p in params):
        return None

    def apply(u):
        u = u.copy()
        for v, (s, shift, use) in enumerate(params):
            if use:
                u[:, v] = u[:, v] * s + shift
        return u

    return {"views": views, "apply": apply}


def animate(project, video, name=None, split="auto", swap=False, fps=None, max_frames=None, force=False,
            device="cuda", render=True, iters=1500, calib_mode="auto", solver="legacy", tta=1,
            layered=False, primary_re=None, soft_layer=None, soft_limits=None,
            limit_model="euler"):
    """layered: solve the Biped bones (primary_re, default 3ds Max "Bip001 ...") first without the keypoints
    of secondary bones, then the secondary bones with the Biped motion fixed (v2r.solve_layered).
    soft_layer (0..1, None = off): one joint solve, but keypoints that follow secondary bones (ears, hair) pass
    only this fraction of their pull to the root and the Biped bones (geom.Skeleton soft_layer).
    soft_limits (dict, None = hard limits): v2r.limits soft joint limits. Solved runs write limits.json."""
    t0 = time.time()
    soft_limits = resolve_options(soft_limits)
    if solver not in ("legacy", "temporal", "adaptive"):
        raise ValueError("Unknown solver mode")
    temporal = solver in ("temporal", "adaptive")
    adaptive_evidence = solver == "adaptive"
    experimental = (temporal or layered or soft_layer is not None or soft_limits is not None
                    or limit_model != "euler")
    with open(os.path.join(project, "rig.json"), encoding="utf-8") as f:
        rig = json.load(f)
    with open(os.path.join(project, "studio.json"), encoding="utf-8") as f:
        studio = json.load(f)
    if limit_model != "euler":
        from v2r.pose_limits import configure_rig
        rig = configure_rig(rig, limit_model)
        config = rig["joint_limit_config"]
        print(f"[v2r] joint limits: {len(config['cone_bones'])} swing cones estimated from rig limits, "
              f"{len(config['euler_fallback_bones'])} unchanged Euler joints")
    if soft_layer is not None:
        if layered:
            raise ValueError("soft_layer and layered are alternatives")
        from v2r.geom import BIPED_RE as _BRE
        rig = dict(rig, soft_layer={"influence": float(soft_layer), "primary_re": primary_re or _BRE})
    name = name or os.path.splitext(os.path.basename(video))[0]
    out = os.path.join(project, "out", name)
    if experimental and os.path.isfile(os.path.join(out, "motion.npz")):
        raise ValueError("Use a new output name for experimental results; original animation is preserved")
    os.makedirs(out, exist_ok=True)
    cams = Cams(studio)

    # ---------------------------------------------------------------- read
    frames, vfps = read_video_frames(video, max_frames)
    fps = fps or vfps
    sp = find_split(frames) if split == "auto" else (frames[0].shape[1] // 2 if split == "half" else int(split))
    panels, boxes = [], None
    for f in frames:
        p, boxes = split_views(f, sp, studio, swap)
        panels.append(p)
    print(f"[v2r] video {video}: {len(frames)} frames @ {fps:.2f} fps, {frames[0].shape[1]}x{frames[0].shape[0]}, "
          f"split at x={sp}")
    model, st = load_reader(project, device)
    t1 = time.time()
    heat_quality = None
    if temporal:
        uv, conf, dep, heat_quality = run_reader(model, st, panels, device, return_quality=True, tta=tta)
    else:
        uv, conf, dep = run_reader(model, st, panels, device, tta=tta)
    print(f"[v2r] joints read in {time.time() - t1:.1f}s" + (f" ({tta} averaged reads per panel)" if tta > 1 else ""))
    del model
    uv_reader = uv.copy()
    calib = calibrate_first_frame(project, rig, uv, conf) if calib_mode != "off" else None
    if calib is not None:
        uv = calib["apply"](uv)
        if heat_quality is not None:
            for v, view in enumerate(calib["views"]):
                if view["used"]:
                    heat_quality["spread_px"][:,v] *= view["scale"]
        print(f"[v2r] frame-0 calibration: " + "; ".join(
            f"{c['view']} scale {c['scale']:.3f} shift ({c['tx']:.1f},{c['ty']:.1f})px" for c in calib["views"]))
    # ---------------------------------------------------------------- check + 3D
    uv_raw = uv.copy()
    if temporal:
        uv, conf, n_sw, permutation = fix_swaps(cams, rig, uv, conf, return_permutation=True)
        dep = np.take_along_axis(dep, permutation, axis=2)
        if heat_quality is not None:
            heat_quality = {k: np.take_along_axis(v, permutation, axis=2) for k,v in heat_quality.items()}
    else:
        uv, conf, n_sw = fix_swaps(cams, rig, uv, conf)
    X, res = triangulate_all(cams, uv, conf)
    rep = consistency_report(cams, rig, X, res, conf, uv)
    rep["label_swaps_fixed"] = n_sw
    rep["forced"] = bool(force and not rep["same_move"])
    rep["status"] = "consistent" if rep["same_move"] else "needs_review"
    diagnostics = build_diagnostics(rig, studio, uv, conf, res, rep, fps)
    diagnostics["calibration"] = calib["views"] if calib is not None else []
    print(f"[v2r] check: two-view consistency passed = {rep['same_move']} "
          f"(bad frames {rep['bad_frames']}/{len(frames)}, median ray miss {100 * rep['median_residual_rel']:.2f}% "
          f"of body size), near/far swaps fixed: {n_sw}")
    with open(os.path.join(out, "check.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1)
    with open(os.path.join(out, "diagnostics.json"), "w", encoding="utf-8") as f:
        json.dump(diagnostics, f, indent=1)
    save_reading(out, uv, uv_raw, conf, dep, X, res, uv_reader=uv_reader)
    make_diagnostic_video(out, panels, uv, conf, res, rep, rig, studio, fps)
    if not rep["same_move"] and not force:
        # Do not present an old successful export as the result of this rejected run.
        json.dump({"frames": len(frames), "fps": fps, "status": "needs_review", "forced": False,
                   "seconds": time.time() - t0,
                   "message": "Consistency check did not pass. Inspect diagnostic.mp4 and diagnostics.json; "
                              "possible causes include occlusion, detector errors, re-framing or unsynchronised motion."},
                  open(os.path.join(out, "summary.json"), "w"), indent=1)
        raise SystemExit("[v2r] NEEDS_REVIEW: two-view observations disagree under the reference cameras. "
                         "Diagnostic video and per-joint report were saved. Review them before regenerating "
                         "the video or using --force for an approximate result.")
    # ---------------------------------------------------------------- solve
    t2 = time.time()
    if temporal:
        from v2r.observations import observation_weights
        from v2r.solve_temporal import fit_temporal
        conf_s, weight_details = observation_weights(rig, studio, uv, conf, res, fps, heat_quality)
        np.savez(os.path.join(out,"observation_weights.npz"), **weight_details)
        if layered:
            # Biped keypoint weights must not depend on secondary keypoints (edge / common-motion evidence)
            from v2r.solve_layered import split_layers, primary_weights, BIPED_RE
            lay = split_layers(rig, primary_re or BIPED_RE)
            hq = heat_quality or {}
            names = [n for n in ("ambiguity_ratio", "spread_px") if n in hq]
            conf_s = primary_weights(
                rig, lay,
                lambda r, u, c, rr, *h: observation_weights(r, studio, u, c, rr, fps, dict(zip(names, h)))[0],
                uv, conf, ("tk", res), *[hq[n] for n in names])
        X_fit, _ = triangulate_all(cams, uv, conf_s)
        # robust acceleration penalties keep abrupt stops (impacts) sharp; see
        # work/analyze/research/前沿对照与优化路线.md for the A/B on m11101 and lizard
        if layered:
            from v2r.solve_layered import solve_layered, BIPED_RE
            sol = solve_layered(rig, studio, uv, conf_s, X_fit, fps, depth=dep, mode="temporal", device=device,
                                primary_re=primary_re or BIPED_RE, soft_limits=soft_limits, adaptive_evidence=adaptive_evidence)
        else:
            sol = fit_temporal(rig,studio,uv,conf_s,X_fit,fps,depth=dep,device=device,
                               robust_pos=0.003,robust_rot=0.02,soft_limits=soft_limits,adaptive_evidence=adaptive_evidence)
        with open(os.path.join(out,"solver.json"),"w") as f:
            json.dump(sol["solver_info"],f,indent=1)
        print(f"[v2r] experimental reliability weights: median {np.median(conf_s):.3f}; "
              f"<0.2 fraction {np.mean(conf_s<.2):.1%}; no automatic contact")
    else:
        # frames that failed the check get less trust; jumping / non-crossing detections too
        conf_s = conf * np.where(np.array(rep["bad_mask"])[:, None, None], 0.3, 1.0)
        conf_s, n_jump, n_miss = clean_tracks(uv, conf_s, res)
        if layered:
            # Biped keypoint weights from Biped keypoints only: bad frames, jump and ray checks without hair etc.
            from v2r.solve_layered import split_layers, primary_weights, BIPED_RE
            lay = split_layers(rig, primary_re or BIPED_RE)

            def legacy_weights(r, u, c, rr):
                X_, res_ = triangulate_all(cams, u, c)
                bad = np.array(consistency_report(cams, r, X_, res_, c, u)["bad_mask"])
                return clean_tracks(u, c * np.where(bad[:, None, None], 0.3, 1.0), rr)[0]

            conf_s = primary_weights(rig, lay, legacy_weights, uv, conf, ("tk", res))
        print(f"[v2r] down-weighted {n_jump} jumping and {n_miss} non-crossing detections "
              f"of {conf.size}")
        X_fit, _ = triangulate_all(cams, uv, conf_s)
        if layered:
            from v2r.solve_layered import solve_layered, BIPED_RE
            sol = solve_layered(rig, studio, uv, conf_s, X_fit, fps, depth=dep, mode="legacy", device=device,
                                primary_re=primary_re or BIPED_RE, iters=iters, soft_limits=soft_limits)
            with open(os.path.join(out, "solver.json"), "w") as f:
                json.dump(sol["solver_info"], f, indent=1)
        else:
            sol = fit(rig, studio, uv, conf_s, X_fit, depth=dep, device=device, iters=iters, soft_limits=soft_limits)
    sk = sol["skeleton"]
    local_rot = sol.get("local_rot")
    lrep = limit_report(sol["eul"], rig, soft_box(sk, soft_limits), fps=fps, local_rot=local_rot)
    with open(os.path.join(out, "limits.json"), "w", encoding="utf-8") as f:
        json.dump(lrep, f, indent=1, allow_nan=False)
    limit_summary = {k: lrep[k] for k in ("mode", "tol_deg", "outside_frame_count", "frames_any_outside")}
    limit_summary["report"] = "limits.json"
    if "joint_limit_config" in lrep:
        limit_summary.update(model=lrep.get("model", "euler"), **lrep["joint_limit_config"])
    diagnostics["joint_limits"] = limit_summary
    with open(os.path.join(out, "diagnostics.json"), "w", encoding="utf-8") as f:
        json.dump(diagnostics, f, indent=1)
    detail = ""
    if lrep["channels"]:
        top = lrep["channels"][0]
        label = f"{top['bone']} {top['axis']}"
        if lrep["outside_frame_count"]:
            detail = f"; worst: {label}, {top['max_excess_deg']:.2f} deg at frame {top['peak_frame']} (zero-based)"
        else:
            detail = f"; most at edge: {label} ({top['frames_at_edge']:.0%})"
    print(f"[v2r] limits ({lrep['mode']}): {lrep['outside_frame_count']}/{lrep['frames']} frames outside "
          f"(>{lrep['tol_deg']:g} deg){detail}")
    quat = smooth_quats_sign(sk.local_quats(sol["eul"]) if local_rot is None else sk.local_quats_from_rot(local_rot))
    rep_px = sol["rep_px"]
    print(f"[v2r] solved in {time.time() - t2:.1f}s; reprojection error median {np.median(rep_px):.2f}px "
          f"p90 {np.percentile(rep_px, 90):.2f}px")
    limit_metadata = {}
    if local_rot is not None:
        limit_metadata["joint_cones_json"] = json.dumps({b["name"]: b["joint_cone"] for b in rig["bones"]
                                                         if b.get("active") and b.get("joint_cone") is not None},
                                                        allow_nan=False)
    np.savez(os.path.join(out, "motion.npz"), G=sol["G"], quat=quat, eul=sol["eul"], kp=sol["kp"], fps=fps,
             **limit_metadata)
    save_reading(out, uv, uv_raw, conf, dep, X, res, uv_reader=uv_reader, X_fit=X_fit, conf_fit=conf_s)
    # ---------------------------------------------------------------- export + preview
    t3 = time.time()
    run_blender("export_anim.py", os.path.abspath(project), os.path.abspath(os.path.join(out, "motion.npz")),
                os.path.abspath(out), json.dumps({"name": name, "fps": fps, "render": render}),
                log=os.path.join(out, "export.log"))
    print(f"[v2r] exported FBX/GLB/BVH in {time.time() - t3:.1f}s -> {out}")
    if render:
        make_lab_video(project, out, panels, uv, conf, sol["proj"], fps, rig, studio)
    summary = {"frames": len(frames), "fps": fps,
               "source_video": os.path.abspath(video), "split_x": sp, "swap": bool(swap),
               "solver": solver, "experimental": experimental,
               "layered": bool(layered), "soft_layer": soft_layer, "soft_limits": soft_limits,
               "joint_limits": limit_summary,
               "status": "forced_preview" if rep["forced"] else "complete", "forced": rep["forced"],
               "check": {k: rep[k] for k in
                                                            ("same_move", "bad_frames", "median_residual_rel",
                                                             "label_swaps_fixed")},
               "reproj_px_median": float(np.median(rep_px)), "reproj_px_p90": float(np.percentile(rep_px, 90)),
               "seconds": time.time() - t0}
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    print(f"[v2r] done in {time.time() - t0:.0f}s: {out}")
    return out, sol, summary


def make_lab_video(project, out, panels, uv, conf, proj, fps, rig, studio):
    """Top: the input video with the joints read. Bottom: our model with the solved motion."""
    prev = os.path.join(out, "preview_frames")
    frames = []
    T, V = uv.shape[:2]
    for t in range(T):
        top, bot = [], []
        for v, c in enumerate(studio["cams"]):
            a = draw_kps(panels[t][v], uv[t, v], rig, conf=conf[t, v], r=3)
            put_title(a, f"VIDEO {c['name']}  #{t}")
            top.append(a)
            fn = os.path.join(prev, f"{t:05d}_{c['name']}.png")
            im = cv2.imread(fn, cv2.IMREAD_UNCHANGED)
            im = composite_bg(im) if im is not None else np.zeros_like(a)
            im = draw_kps(im, proj[t, v], rig, r=2)
            put_title(im, f"OUR MODEL {c['name']}")
            bot.append(im)
        f = np.concatenate([np.concatenate(top, 1), np.concatenate(bot, 1)], 0)
        frames.append(cv2.resize(f, (f.shape[1] // 2 * 2 * 3 // 4 // 2 * 2, f.shape[0] * 3 // 4 // 2 * 2)))
    write_video(os.path.join(out, "lab.mp4"), frames, fps)
