cd /data/video2rig
echo "== HF cache dinov2"
find ~/.cache/huggingface/hub/models--timm--vit_base_patch14_dinov2.lvd142m -printf "%TY-%Tm-%Td_%TH:%TM %s %p -> %l\n" 2>/dev/null
ls -la --time-style=+%F_%T ~/.cache/torch/hub/checkpoints 2>/dev/null | head
echo "== code backups"
ls -d /data/video2rig/code* /data/video2rig/*bak* /data/video2rig/deploy* 2>/dev/null
ls /data/video2rig/
echo "== train curves per epoch: train_hm / val px_mean"
.venv/bin/python - <<'EOF'
import json
R="/data/video2rig"; E=R+"/experiments/dinov3/projects"
for proj in ["lizard","dog_v2","m11101_tex"]:
    arms={"prod":f"{R}/projects/{proj}/model","re":f"{E}/{proj}__v2re/model","reb":f"{E}/{proj}__v2reb/model"}
    rows={}
    for a,d in arms.items():
        try: rows[a]=[json.loads(l) for l in open(d+"/train_log.jsonl")]
        except FileNotFoundError: pass
    print("==",proj)
    for ep in range(0,max(len(r) for r in rows.values()),2 if proj!="m11101_tex" else 5):
        print(f"ep{ep:3d} "+" | ".join(f"{a} hm {r[ep]['train_hm']:.4f} dep {r[ep]['train_depth']:.4f} val {r[ep]['px_mean']:6.2f}" for a,r in rows.items() if ep<len(r)))
EOF
echo "== step-level loss of first 600 steps"
for f in projects/lizard/train.log experiments/dinov3/logs/train_lizard_v2re.log experiments/dinov3/logs/train_lizard_v2reb.log; do echo "-- $f"; grep -a "step " $f | sed -n '1p;2p;4p;6p;10p;20p;40p;70p' | cut -c1-80; done
