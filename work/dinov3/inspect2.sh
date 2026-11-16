cd /data/video2rig
head -5 projects/lizard/train.log
grep -m3 -iE "steps|epochs|train items" projects/lizard/train.log
head -c 400 projects/lizard/run_all.log; echo
cat projects/lizard/prepare_opts.json; echo
nproc; free -g | head -2
.venv/bin/python - <<'EOF'
import timm, inspect
from timm.models import eva
src = inspect.getsource(eva.Eva.forward_features)
print(src)
print(inspect.getsource(eva.Eva._pos_embed)[:3000])
import torch
st = torch.load("projects/lizard/model/best.pt", map_location="cpu", weights_only=False)
print({k: v for k, v in st.items() if k not in ("model",)})
EOF
ls /data/video2rig/experiments 2>/dev/null
cat /data/video2rig/jobs/*.json 2>/dev/null | tail -c 300
