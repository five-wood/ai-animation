#!/bin/bash
# Second training run per backbone on lizard (head init / data order differ run to run): run-to-run noise.
R=/data/video2rig
E=$R/experiments/dinov3
PY=$R/.venv/bin/python
export PYTHONPATH=$E/code
cd $E/code
while ! grep -q "ALL FINISHED" $E/logs/progress.log; do sleep 60; done
V3="--backbone vit_base_patch16_dinov3.lvd1689m --img 512"
V2="--backbone vit_base_patch14_dinov2.lvd142m --img 448"
step() {
  local n=$1; shift
  if [ -f $E/logs/$n.done ]; then echo "skip $n"; return; fi
  echo "$(date +%F_%T) start $n: $*" | tee -a $E/logs/progress2.log
  if "$@" > $E/logs/$n.log 2>&1; then touch $E/logs/$n.done; echo "$(date +%F_%T) done $n" | tee -a $E/logs/progress2.log
  else echo "$(date +%F_%T) FAILED $n" | tee -a $E/logs/progress2.log; fi
}
P=$E/projects
for a in v3b v2reb; do
  d=$P/lizard__$a; mkdir -p $d/out $d/exam $d/exam_strike $d/model
  for f in $R/projects/lizard/*; do b=$(basename $f)
    case $b in model|out|exam|exam_strike|logs|*.log|*.md|*benchmark*|*comparison*) ;; *) ln -sfn $f $d/$b ;; esac
  done
  ln -sfn $R/projects/lizard/exam/frames $d/exam/frames
  ln -sfn $R/projects/lizard/exam_strike/frames $d/exam_strike/frames
done
step train_lizard_v3b   $PY -m v2r.cli train $P/lizard__v3b   --epochs 20 --grad-ckpt $V3
step train_lizard_v2reb $PY -m v2r.cli train $P/lizard__v2reb --epochs 20 --grad-ckpt $V2
for a in v3b v2reb; do
  step exam_lizard_$a        $PY -m v2r.cli exam $P/lizard__$a --reuse
  step exam_strike_lizard_$a $PY -m v2r.cli exam $P/lizard__$a --reuse --style strike
  for c in xiyi2 xiyi3 xiyi; do step real_lizard_${a}_$c $PY -m v2r.cli animate $P/lizard__$a $R/videos/$c.mp4 --name $c; done
done
echo "$(date +%F_%T) ALL2 FINISHED" | tee -a $E/logs/progress2.log
