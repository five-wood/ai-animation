#!/bin/bash
# m11101_tex DINOv2 retrain with the production recipe: run-to-run noise baseline for the one case where v3 looked better.
R=/data/video2rig
E=$R/experiments/dinov3
PY=$R/.venv/bin/python
export PYTHONPATH=$E/code
cd $E/code
while ! grep -q "ALL2 FINISHED" $E/logs/progress2.log 2>/dev/null; do sleep 60; done
step() {
  local n=$1; shift
  if [ -f $E/logs/$n.done ]; then echo "skip $n"; return; fi
  echo "$(date +%F_%T) start $n: $*" | tee -a $E/logs/progress3.log
  if "$@" > $E/logs/$n.log 2>&1; then touch $E/logs/$n.done; echo "$(date +%F_%T) done $n" | tee -a $E/logs/progress3.log
  else echo "$(date +%F_%T) FAILED $n" | tee -a $E/logs/progress3.log; fi
}
P=$E/projects
d=$P/m11101_tex__v2re; mkdir -p $d/out $d/exam $d/exam_strike $d/model
for f in $R/projects/m11101_tex/*; do b=$(basename $f)
  case $b in model|out|exam|exam_strike|logs|*.log|*.md|*benchmark*|*comparison*) ;; *) ln -sfn $f $d/$b ;; esac
done
ln -sfn $R/projects/m11101_tex/exam/frames $d/exam/frames
ln -sfn $R/projects/m11101_tex/exam_strike/frames $d/exam_strike/frames
step train_m11101_tex_v2re $PY -m v2r.cli train $d --steps 9000 --hidden-empty --smear 0.3 --grad-ckpt \
  --backbone vit_base_patch14_dinov2.lvd142m --img 448
step exam_m11101_tex_v2re        $PY -m v2r.cli exam $d --reuse
step exam_strike_m11101_tex_v2re $PY -m v2r.cli exam $d --reuse --style strike
step real_m11101_tex_v2re_ladingwu $PY -m v2r.cli animate $d $R/videos/ladingwu.mp4 --name ladingwu --solver temporal
echo "$(date +%F_%T) ALL3 FINISHED" | tee -a $E/logs/progress3.log
