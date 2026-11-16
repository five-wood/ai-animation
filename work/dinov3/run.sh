#!/bin/bash
# DINOv3 vs DINOv2 controlled comparison.  Sequential on the one GPU; every step leaves a .done marker so the
# script can be restarted.  Only writes under experiments/dinov3.
R=/data/video2rig
E=$R/experiments/dinov3
PY=$R/.venv/bin/python
export PYTHONPATH=$E/code
cd $E/code
V3="--backbone vit_base_patch16_dinov3.lvd1689m --img 512"
V2="--backbone vit_base_patch14_dinov2.lvd142m --img 448"

step() {  # step <name> <command...>
  local n=$1; shift
  if [ -f $E/logs/$n.done ]; then echo "skip $n"; return; fi
  echo "$(date +%F_%T) start $n: $*" | tee -a $E/logs/progress.log
  if "$@" > $E/logs/$n.log 2>&1; then
    touch $E/logs/$n.done; echo "$(date +%F_%T) done $n" | tee -a $E/logs/progress.log
  else
    echo "$(date +%F_%T) FAILED $n (rc $?)" | tee -a $E/logs/progress.log
  fi
}
P=$E/projects
# strike exam frames as well (lizard, m11101_tex)
for p in lizard m11101_tex; do for a in v2prod v3 v2re; do
  [ -d $P/${p}__$a ] && mkdir -p $P/${p}__$a/exam_strike && ln -sfn $R/projects/$p/exam_strike/frames $P/${p}__$a/exam_strike/frames
done; done

# 1. lizard: production recipe (20 epochs)
step train_lizard_v3   $PY -m v2r.cli train $P/lizard__v3   --epochs 20 --grad-ckpt $V3
step train_lizard_v2re $PY -m v2r.cli train $P/lizard__v2re --epochs 20 --grad-ckpt $V2
for a in v2prod v3 v2re; do
  step exam_lizard_$a        $PY -m v2r.cli exam $P/lizard__$a --reuse
  step exam_strike_lizard_$a $PY -m v2r.cli exam $P/lizard__$a --reuse --style strike
done
# 2. dog_v2: the weakest existing reader (20 epochs)
step train_dog_v2_v3   $PY -m v2r.cli train $P/dog_v2__v3   --epochs 20 --grad-ckpt $V3
step train_dog_v2_v2re $PY -m v2r.cli train $P/dog_v2__v2re --epochs 20 --grad-ckpt $V2
for a in v2prod v3 v2re; do
  step exam_dog_v2_$a $PY -m v2r.cli exam $P/dog_v2__$a --reuse
done
# 3. real lizard clips
for a in v2prod v3 v2re; do
  for c in xiyi2 xiyi3 xiyi; do
    step real_lizard_${a}_$c $PY -m v2r.cli animate $P/lizard__$a $R/videos/$c.mp4 --name $c
  done
done
# 4. m11101_tex: its production recipe (9000 steps, hidden-empty, smear 0.3)
step train_m11101_tex_v3 $PY -m v2r.cli train $P/m11101_tex__v3 --steps 9000 --hidden-empty --smear 0.3 --grad-ckpt $V3
for a in v2prod v3; do
  step exam_m11101_tex_$a        $PY -m v2r.cli exam $P/m11101_tex__$a --reuse
  step exam_strike_m11101_tex_$a $PY -m v2r.cli exam $P/m11101_tex__$a --reuse --style strike
  step real_m11101_tex_${a}_ladingwu $PY -m v2r.cli animate $P/m11101_tex__$a $R/videos/ladingwu.mp4 --name ladingwu --solver temporal
done
echo "$(date +%F_%T) ALL FINISHED" | tee -a $E/logs/progress.log
