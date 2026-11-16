#!/bin/bash
# 2x2 on lizard: {production code, experiment code} x {--grad-ckpt, none}.  Already have: prod-code/no-ckpt
# (v2nockpt) and exp-code/ckpt (v2re, v2reb).  Missing: prod-code/ckpt (v2prodckpt) and exp-code/no-ckpt (v2expnockpt).
R=/data/video2rig
E=$R/experiments/dinov3
PY=$R/.venv/bin/python
mk() {
  d=$E/projects/lizard__$1; mkdir -p $d/out $d/exam $d/exam_strike $d/model
  for f in $R/projects/lizard/*; do b=$(basename $f)
    case $b in model|out|exam|exam_strike|logs|*.log|*.md|*benchmark*|*comparison*) ;; *) ln -sfn $f $d/$b ;; esac
  done
  ln -sfn $R/projects/lizard/exam/frames $d/exam/frames
  ln -sfn $R/projects/lizard/exam_strike/frames $d/exam_strike/frames
}
run() {  # run <arm> <code dir> <extra train args>
  local a=$1 code=$2; shift 2
  mk $a
  echo "$(date +%F_%T) start $a" >> $E/logs/progress5.log
  (cd $code && PYTHONPATH=$code $PY -m v2r.cli train $E/projects/lizard__$a --epochs 20 "$@" > $E/logs/train_lizard_$a.log 2>&1)
  (cd $code && PYTHONPATH=$code $PY -m v2r.cli exam $E/projects/lizard__$a --reuse > $E/logs/exam_lizard_$a.log 2>&1)
  (cd $code && PYTHONPATH=$code $PY -m v2r.cli exam $E/projects/lizard__$a --reuse --style strike > $E/logs/exam_strike_lizard_$a.log 2>&1)
  echo "$(date +%F_%T) done $a" >> $E/logs/progress5.log
}
run v2prodckpt  $R/code      --grad-ckpt
run v2expnockpt $E/code      --backbone vit_base_patch14_dinov2.lvd142m --img 448
echo "$(date +%F_%T) ALL5 FINISHED" >> $E/logs/progress5.log
