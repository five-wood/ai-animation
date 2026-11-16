"""Collect exam reports and real-clip checks of every arm into one table (and results.json)."""
import json, os
import numpy as np
E = "/data/video2rig/experiments/dinov3/projects"
ARMS = ["v2prod", "v2re", "v2reb", "v3", "v3b"]
out = {}


def load(p):
    return json.load(open(p)) if os.path.exists(p) else None


print("== synthetic exams (known answer). joint err % size mean/p90, bone angle mean/median/p90 deg, twist, root, reproj px")
for proj in ["lizard", "dog_v2", "m11101_tex"]:
    for tag in ["exam", "exam_strike"]:
        for a in ARMS:
            r = load(f"{E}/{proj}__{a}/{tag}/exam_report.json")
            if not r:
                continue
            out.setdefault("exam", {}).setdefault(f"{proj}/{tag}", {})[a] = {
                k: r.get(k) for k in ("joint_err_mean_pct_of_size", "joint_err_p90_pct_of_size", "pose_err_mean_pct_of_size",
                                      "bone_angle_mean_deg", "bone_angle_median_deg", "bone_angle_p90_deg", "twist_mean_deg",
                                      "root_angle_mean_deg", "frames_all_bones_within_15deg", "reproj_px_median", "impact",
                                      "passed")}
            im = r.get("impact") or {}
            print(f"{proj:11s} {tag:11s} {a:6s} joint {r['joint_err_mean_pct_of_size']:.3f}/{r['joint_err_p90_pct_of_size']:.3f}"
                  f"  bone {r['bone_angle_mean_deg']:.2f}/{r['bone_angle_median_deg']:.2f}/{r['bone_angle_p90_deg']:.2f}"
                  f"  twist {r['twist_mean_deg']:.2f} root {r['root_angle_mean_deg']:.2f} all<15 {r['frames_all_bones_within_15deg']:.2f}"
                  f"  reproj {r['reproj_px_median']:.2f}"
                  + (f"  impact speed {im['peak_speed_ratio']:.2f} over {im['overshoot_pct_of_size']:.2f} lag {im['stop_lag_frames']:.2f}"
                     if im.get('peak_speed_ratio') is not None else ""))

print("\n== real clips (no ground truth): two-view check and solve residuals")
for proj, clips in [("lizard", ["xiyi2", "xiyi3", "xiyi"]), ("m11101_tex", ["ladingwu"])]:
    for c in clips:
        for a in ARMS:
            d = f"{E}/{proj}__{a}/out/{c}"
            ck, sm = load(d + "/check.json"), load(d + "/summary.json")
            if not ck:
                continue
            row = {"bad_frames": ck.get("bad_frames"), "median_ray_miss_pct": 100 * ck.get("median_residual_rel", np.nan),
                   "swaps": ck.get("label_swaps_fixed"), "status": (sm or {}).get("status"),
                   "reproj_med": (sm or {}).get("reproj_px_median"), "reproj_p90": (sm or {}).get("reproj_px_p90")}
            rd = d + "/reading.npz"
            if os.path.exists(rd):
                z = np.load(rd)
                res, conf = z["res"], z["conf"]
                # triangulation reprojection residual (px, T x K x V): how well the two views agree
                row["tri_res_px_med"] = float(np.nanmedian(res))
                row["tri_res_px_p90"] = float(np.nanpercentile(res, 90))
                row["conf_mean"] = float(conf.mean())
                uv = z["uv_reader"] if "uv_reader" in z.files else z["uv"]
                acc = np.linalg.norm(uv[2:] - 2 * uv[1:-1] + uv[:-2], axis=-1)  # 2D jitter of the raw reading
                row["reader_accel_px_med"] = float(np.median(acc))
                row["reader_accel_px_p95"] = float(np.percentile(acc, 95))
            out.setdefault("real", {}).setdefault(f"{proj}/{c}", {})[a] = row
            print(f"{proj:11s} {c:9s} {a:6s} " + " ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}"
                                                        for k, v in row.items()))
json.dump(out, open("/data/video2rig/experiments/dinov3/results.json", "w"), indent=1)
