#!/bin/bash
# Why is the DINOv2 retrain better than production?  Isolate gradient checkpointing (the only flag that differs
# from the production command): lizard, unmodified production code, exact production command (no --grad-ckpt).
R=/data/video2rig
E=$R/experiments/dinov3
PY=$R/.venv/bin/python
d=$E/projects/lizard__v2nockpt
mkdir -p $d/out $d/exam $d/exam_strike $d/model
for f in $R/projects/lizard/*; do b=$(basename $f)
  case $b in model|out|exam|exam_strike|logs|*.log|*.md|*benchmark*|*comparison*) ;; *) ln -sfn $f $d/$b ;; esac
done
ln -sfn $R/projects/lizard/exam/frames $d/exam/frames
ln -sfn $R/projects/lizard/exam_strike/frames $d/exam_strike/frames
cd $R/code
echo "$(date +%F_%T) start nockpt" >> $E/logs/progress4.log
$PY -m v2r.cli train $d --epochs 20 > $E/logs/train_lizard_v2nockpt.log 2>&1
$PY -m v2r.cli exam $d --reuse > $E/logs/exam_lizard_v2nockpt.log 2>&1
$PY -m v2r.cli exam $d --reuse --style strike > $E/logs/exam_strike_lizard_v2nockpt.log 2>&1
echo "$(date +%F_%T) ALL4 FINISHED" >> $E/logs/progress4.log
