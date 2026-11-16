cd /data/video2rig
echo "== model / data timestamps"
for p in lizard dog_v2 m11101_tex; do
  echo "-- $p"
  ls -la --time-style=+%F_%T projects/$p/model/best.pt projects/$p/train.log projects/$p/gen.log 2>/dev/null
  ls -la --time-style=+%F_%T projects/$p/train_data | sort -k6 | sed -n '2p;$p'
  ls projects/$p/train_data | sed 's/_[0-9]*\..*//' | sort | uniq -c
  find projects/$p/train_data -newer projects/$p/model/best.pt -type f | wc -l
done
echo "== venv package mtimes"
ls -la --time-style=+%F_%T .venv/lib/python3.11/site-packages | grep -iE "^d.* (torch|timm|numpy|opencv|cv2)" | head
ls -la --time-style=+%F_%T .venv/lib/python3.11/site-packages | grep -iE "dist-info" | grep -iE "torch-|timm-|numpy-|opencv" 
echo "== production train.log heads"
for p in lizard dog_v2 m11101_tex; do echo "-- $p"; grep -a "\[v2r\]" projects/$p/train.log | head -4; done
echo "== retrain log heads"
for n in train_lizard_v2re train_dog_v2_v2re train_m11101_tex_v2re; do echo "-- $n"; grep -a "\[v2r\]" experiments/dinov3/logs/$n.log | head -5; done
echo "== code versions on server at training time?"
ls -la --time-style=+%F_%T code/v2r/*.py | head -40
ls code/.git 2>/dev/null | head -2
