"""Compare rig-derived joint domains from identical cached observations and initial pose (CPU).

Hard Euler vs hard estimated cones; --include-soft also softens just the estimated cones.
Does not read a video, train, modify the source cache or treat reader observations as GT.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from v2r.limits import limit_report, soft_box
from v2r.pose_limits import configure_rig
from v2r.solve_temporal import fit_temporal


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path, help="dir with rig.json, studio.json, reading.npz, motion_temporal.npz")
    p.add_argument("--output", type=Path, required=True, help="new or empty diagnostics directory")
    p.add_argument("--include-soft", action="store_true", help="also fit the estimated cones with a soft boundary")
    p.add_argument("--start", type=int, default=140)
    p.add_argument("--count", type=int, default=24)
    p.add_argument("--iters", type=int, default=24)
    a = p.parse_args(argv)
    torch.set_num_threads(1)
    rig, studio = [json.loads((a.cache / f).read_text(encoding="utf-8")) for f in ("rig.json", "studio.json")]
    if any("joint_cone" in b for b in rig["bones"]):
        p.error("expected a prepared rig with its original Euler ranges")
    sl = slice(a.start, a.start + a.count)
    with np.load(a.cache / "reading.npz", allow_pickle=False) as r, np.load(a.cache / "motion_temporal.npz", allow_pickle=False) as m:
        if a.start < 0 or a.count < 2 or sl.stop > len(m["eul"]) or len(r["uv"]) != len(m["eul"]) or a.iters < 0:
            p.error("invalid frame range, cache length or budget")
        uv, weights, X, depth = (r[k][sl] for k in ("uv", "conf_fit", "X_fit", "depth"))
        fps = float(m["fps"])
        initial = {k: m[k][sl] for k in ("G", "eul")}
    estimated = configure_rig(rig, model="cone")
    cone_bones = [b["name"] for b in estimated["bones"] if "joint_cone" in b]
    if not cone_bones:
        p.error("this rig has no eligible bones for an estimated cone comparison")
    cases = [("hard_euler", configure_rig(rig), None), ("hard_cone", estimated, None)]
    if a.include_soft:
        cases.append(("soft_cone", estimated, {"weight": .03, "bones": cone_bones}))
    a.output.mkdir(parents=True, exist_ok=True)
    if any(a.output.iterdir()):
        p.error("choose a new or empty output directory")
    results = {"source": str(a.cache), "fps": fps, "source_frames_zero_based": [sl.start, sl.stop - 1],
               "refine_adam_iters": a.iters, "matrix_trust": True,
               "note": "Cached detector observations, not motion GT. All modes started from a common cached pose. Results apply only to this window.",
               "cases": {}}
    for name, r, opts in cases:
        sol = fit_temporal(r, studio, uv, weights, X, fps, depth=depth, device="cpu", verbose=False,
                           robust_pos=.003, robust_rot=.02, initial=initial, iters=a.iters, soft_limits=opts, matrix_trust=True)
        report = limit_report(sol["eul"], r, soft_box(sol["skeleton"], opts), fps=fps, local_rot=sol.get("local_rot"))
        (a.output / f"{name}.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        summary = {"median_px": float(np.median(sol["rep_px"])), "p90_px": float(np.percentile(sol["rep_px"], 90)),
                   "limit_frames": report["outside_frame_count"], "cone_count": 0 if name == "hard_euler" else len(cone_bones)}
        results["cases"][name] = summary
        print(name, summary, flush=True)
    (a.output / "comparison.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
