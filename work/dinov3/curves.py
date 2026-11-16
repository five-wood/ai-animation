"""Per-epoch validation curves of all arms side by side."""
import json, os, sys
R = "/data/video2rig"
E = R + "/experiments/dinov3/projects"
arms = {"v2prod": "{p}/model", "v2re": "{p}__v2re/model", "v2reb": "{p}__v2reb/model", "v3": "{p}__v3/model",
        "v3b": "{p}__v3b/model"}
for proj in sys.argv[1:] or ["lizard", "dog_v2", "m11101_tex"]:
    print(f"== {proj}: val px mean / median / p90 / visible-median / depth-order")
    rows = {}
    for a, tpl in arms.items():
        base = R + "/projects" if a == "v2prod" else E
        f = os.path.join(base, tpl.format(p=proj), "train_log.jsonl")
        if os.path.exists(f):
            rows[a] = [json.loads(l) for l in open(f) if l.strip()]
    n = max((len(r) for r in rows.values()), default=0)
    for ep in range(n):
        line = f"ep{ep:3d}"
        for a, r in rows.items():
            if ep < len(r):
                x = r[ep]
                line += f" | {a:6s} {x['px_mean']:6.2f} {x['px_med']:5.2f} {x['px_p90']:6.2f} {x['px_med_vis']:5.2f} {x['depth_order']:.3f}"
        print(line)
    for a, r in rows.items():
        if r:
            b = min(r, key=lambda x: x.get("px_mean_vis", x["px_mean"]) if proj == "m11101_tex" else x["px_mean"])
            print(f"   best {a}: ep {b['epoch']} px_mean {b['px_mean']:.3f} med {b['px_med']:.3f} p90 {b['px_p90']:.3f} "
                  f"vis_med {b['px_med_vis']:.3f} depth {b['depth_order']:.4f} min {b['minutes']:.1f}")
