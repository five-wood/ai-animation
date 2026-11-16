cd /data/video2rig/projects
for p in m11101 m11101_tex lizard dog_v2; do
  echo "== $p"
  ls $p
  ls $p/model 2>/dev/null
  head -c 1200 $p/exam/exam_report.json 2>/dev/null
  echo
  ls $p/train_data | wc -l
  tail -n 1 $p/model/train_log.jsonl 2>/dev/null
  cat $p/model/train_args.json 2>/dev/null
done
