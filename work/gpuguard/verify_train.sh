#!/bin/bash
# lizard, the production command (NO --grad-ckpt, ~18 GiB), staged code with both guards.
# Unguarded no-ckpt runs reached val px mean 5.38 / 5.40 / 5.12; ckpt runs 4.57-4.62.
R=/data/video2rig
E=$R/experiments/gpuguard
PY=$R/.venv/bin/python
d=$E/projects/lizard__guarded
mkdir -p $d/out $d/exam $d/exam_strike $d/model
for f in $R/projects/lizard/*; do b=$(basename $f)
  case $b in model|out|exam|exam_strike|logs|*.log|*.md|*benchmark*|*comparison*) ;; *) ln -sfn $f $d/$b ;; esac
done
ln -sfn $R/projects/lizard/exam/frames $d/exam/frames
ln -sfn $R/projects/lizard/exam_strike/frames $d/exam_strike/frames
mkdir -p $E/logs
export V2R_GPU_HEALTH_LOG=$E/logs/gpu_health.jsonl
cd $E/code
echo "$(date +%F_%T) start" >> $E/logs/progress.log
PYTHONPATH=$E/code $PY -m v2r.cli train $d --epochs 20 > $E/logs/train_lizard_guarded.log 2>&1
PYTHONPATH=$E/code $PY -m v2r.cli exam $d --reuse > $E/logs/exam_lizard_guarded.log 2>&1
PYTHONPATH=$E/code $PY -m v2r.cli exam $d --reuse --style strike > $E/logs/exam_strike_lizard_guarded.log 2>&1
echo "$(date +%F_%T) ALL FINISHED" >> $E/logs/progress.log
