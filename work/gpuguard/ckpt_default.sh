set -e
cd /data/video2rig/code
I=../experiments/gpuguard/incoming
if pgrep -f "v2r\.cli (gen|train|exam|animate|prepare) " >/dev/null; then echo BUSY; exit 1; fi
TS=$(date +%Y%m%d-%H%M%S)
tar czf ../backups/code-before-ckpt-default-$TS.tgz v2r/cli.py v2r/train.py README.md
cp $I/cli.py $I/train.py v2r/
cp $I/README.md README.md
echo "$TS gradient checkpointing default ON (backup ../backups/code-before-ckpt-default-$TS.tgz)" >> DEPLOYED_LOCAL_CHANGES
PY=../.venv/bin/python
echo "== argparse"
PYTHONPATH=. $PY - <<'EOF'
import argparse, v2r.cli as c
from unittest import mock
seen = {}
with mock.patch("v2r.train.train", side_effect=lambda *a, **k: seen.update(k)), \
     mock.patch("v2r.gpuguard.reserve_bad_memory"):
    c.main(["train", "/tmp/x"]); print("default      grad_ckpt =", seen["grad_ckpt"])
    c.main(["train", "/tmp/x", "--grad-ckpt"]); print("--grad-ckpt    grad_ckpt =", seen["grad_ckpt"])
    c.main(["train", "/tmp/x", "--no-grad-ckpt"]); print("--no-grad-ckpt grad_ckpt =", seen["grad_ckpt"])
import inspect, v2r.train as t
print("train() default grad_ckpt =", inspect.signature(t.train).parameters["grad_ckpt"].default)
EOF
echo "== tests"
V2R_GPU_GUARD_EXPECT_BAD=1 $PY tools/test_gpu_guard.py 2>&1 | tail -1
$PY tools/test_dense.py 2>&1 | tail -1
grep -c "Gradient checkpointing is ON by default" README.md
