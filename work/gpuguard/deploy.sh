#!/bin/bash
# Deploy the GPU memory guard + gradient spike guard into the production code (backup first).
# Files: v2r/gpuguard.py (new), v2r/cli.py (deployed version + guard only), v2r/train.py, v2r/data.py, v2r/model.py
# (data/model: backward-compatible patch-size support that train.py now imports), tools/test_gpu_guard.py.
set -e
R=/data/video2rig
C=$R/code
I=$R/experiments/gpuguard/incoming
TS=$(date +%Y%m%d-%H%M%S)
if pgrep -f "v2r\.cli (gen|train|exam|animate|prepare|stabilize|retime|contact) " >/dev/null; then echo "BUSY, abort"; exit 1; fi
B=$R/backups/code-before-gpuguard-$TS.tgz
tar czf $B -C $C v2r/cli.py v2r/train.py v2r/data.py v2r/model.py tools README.md
echo "backup: $B"
cp $I/gpuguard.py $I/cli.py $I/train.py $I/data.py $I/model.py $C/v2r/
cp $I/test_gpu_guard.py $C/tools/
cp $I/README.md $C/README.md
echo "$TS gpuguard: v2r/gpuguard.py cli.py train.py data.py model.py tools/test_gpu_guard.py README.md (backup $B)" \
  >> $C/DEPLOYED_LOCAL_CHANGES
cd $C && ../.venv/bin/python -c "import v2r.cli, v2r.train, v2r.gpuguard, v2r.read, v2r.pipeline; print('imports ok')"
