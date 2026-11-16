#!/bin/bash
# Isolated DINOv3 experiment: code copy + project copies that only LINK the production inputs.
# Nothing under /data/video2rig/code or /data/video2rig/projects is written.
set -e
R=/data/video2rig
E=$R/experiments/dinov3
mkdir -p $E/code $E/projects $E/logs
rm -rf $E/code/v2r
cp -r $R/code/v2r $E/code/v2r
cp $E/incoming/model.py $E/incoming/data.py $E/incoming/train.py $E/code/v2r/

# mkproj <source project> <arm name> [link-model]
mkproj() {
  local src=$R/projects/$1 dst=$E/projects/$1__$2
  mkdir -p $dst/out $dst/exam
  for f in $src/*; do
    b=$(basename $f)
    case $b in model|out|exam|exam_strike|logs|*.log|*.md|*benchmark*|*comparison*) ;;
      *) ln -sfn $f $dst/$b ;;
    esac
  done
  ln -sfn $src/exam/frames $dst/exam/frames
  if [ "$3" = "link-model" ]; then ln -sfn $src/model $dst/model; else mkdir -p $dst/model; fi
}
for p in lizard dog_v2 m11101_tex; do
  mkproj $p v2prod link-model
  mkproj $p v3
done
mkproj lizard v2re
mkproj dog_v2 v2re
ls -la $E/projects/lizard__v3
