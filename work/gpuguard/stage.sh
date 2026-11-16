#!/bin/bash
# Stage = copy of the deployed production code + the guard changes, in an isolated directory.
set -e
R=/data/video2rig
S=$R/experiments/gpuguard/code
rm -rf $S; mkdir -p $S
cp -r $R/code/v2r $R/code/tools $S/
# train.py also needs the (backward-compatible) patch-size support in data.py / model.py
cp $R/experiments/gpuguard/incoming/gpuguard.py $R/experiments/gpuguard/incoming/train.py \
   $R/experiments/gpuguard/incoming/cli.py $R/experiments/gpuguard/incoming/data.py \
   $R/experiments/gpuguard/incoming/model.py $S/v2r/
cp $R/experiments/gpuguard/incoming/test_gpu_guard.py $S/tools/
cd $S
echo "== diff vs production"
diff -u $R/code/v2r/train.py v2r/train.py | grep -c '^[+-]' || true
diff -u $R/code/v2r/cli.py v2r/cli.py | grep '^[+-]' | head -30
