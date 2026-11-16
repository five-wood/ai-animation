import json, sys
E = "/data/video2rig/experiments/dinov3/projects"
arms = [("prod", "/data/video2rig/projects/lizard/model/train_log.jsonl")] + [
    (a, f"{E}/lizard__{a}/model/train_log.jsonl") for a in sys.argv[1:] or ["v2re", "v2reb", "v2nockpt"]]
for n, f in arms:
    try:
        r = [json.loads(l) for l in open(f)]
    except FileNotFoundError:
        continue
    print(f"{n:9s}", " ".join(f"{x['px_mean']:5.2f}" for x in r))
