set -e
cd /data/video2rig/code
if pgrep -f "v2r\.cli (gen|train|exam|animate|prepare) " >/dev/null; then echo BUSY; exit 1; fi
TS=$(date +%Y%m%d-%H%M%S)
tar czf ../backups/code-before-gpuguard-peakfix-$TS.tgz v2r/gpuguard.py tools/test_gpu_guard.py
cp ../experiments/gpuguard/incoming/gpuguard.py v2r/
cp ../experiments/gpuguard/incoming/test_gpu_guard.py tools/
echo "$TS gpuguard peak-stat fix (backup ../backups/code-before-gpuguard-peakfix-$TS.tgz)" >> DEPLOYED_LOCAL_CHANGES
V2R_GPU_GUARD_EXPECT_BAD=1 ../.venv/bin/python tools/test_gpu_guard.py 2>&1 | tail -3
PYTHONPATH=. V2R_GPU_HEALTH_LOG=/tmp/mb.jsonl ../.venv/bin/python -c "
from v2r import gpuguard; import torch
gpuguard.reserve_bad_memory()
print('peak after guard scan now', round(torch.cuda.max_memory_allocated() / 2**30, 2), 'GiB')"
