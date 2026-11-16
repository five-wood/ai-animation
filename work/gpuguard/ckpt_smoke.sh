cd /data/video2rig/code
d=/data/video2rig/experiments/gpuguard/projects/lizard__ckptdefault
mkdir -p $d/model
for f in /data/video2rig/projects/lizard/*; do b=$(basename $f)
  case $b in model|out|exam|exam_strike|logs|*.log|*.md|*benchmark*|*comparison*) ;; *) ln -sfn $f $d/$b ;; esac
done
# plain production command, no flags: must use checkpointing
V2R_GPU_HEALTH_LOG=/tmp/ck.jsonl ../.venv/bin/python -m v2r.cli train $d --steps 300 2>&1 \
  | grep -a -E 'checkpointing|peak GPU|== epoch|training done' | cut -c1-160
