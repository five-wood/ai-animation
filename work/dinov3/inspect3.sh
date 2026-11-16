cd /data/video2rig
for p in lizard m11101_tex dog_v2; do
  echo "== $p"
  grep -m6 -E "train items|optimiser steps|gradient|peak GPU|training done" projects/$p/train.log
  wc -l < projects/$p/model/train_log.jsonl
  ls -la --time-style=+%F_%T projects/$p/model/best.pt projects/$p/exam/exam_report.json
  ls projects/$p/exam | head
  ls projects/$p/out | head -30
done
cd code && git log --oneline -3 2>/dev/null; md5sum v2r/model.py v2r/data.py v2r/train.py v2r/read.py v2r/exam.py v2r/pipeline.py
ls /data/video2rig/jobs | tail -3
