cd /data/video2rig
grep -l "m11101_tex" jobs/*.json 2>/dev/null | xargs grep -l '"train"' 2>/dev/null | head -3
for f in $(grep -l '"train"' jobs/*.json 2>/dev/null | xargs grep -l "m11101_tex" 2>/dev/null | head -2); do python3 -c "import json,sys;d=json.load(open('$f'));print(d.get('argv'))"; done
head -3 projects/m11101_tex/train.log
grep -h -o '"source_video": "[^"]*"' projects/lizard/out/*/summary.json projects/m11101_tex/out/*/summary.json projects/dog_v2/out/*/summary.json | sort | uniq -c
for d in projects/lizard/out/xiyi2 projects/lizard/out/xiyi3 projects/lizard/out/xiyi projects/m11101_tex/out/ladingwu_temporal projects/m11101_tex/out/st_w3_59abef projects/dog_v2/out/*; do echo "-- $d"; python3 -c "
import json;s=json.load(open('$d/summary.json'));c=json.load(open('$d/check.json'))
print(s.get('solver'),s.get('status'),s.get('frames'),'bad',c.get('bad_frames'),'miss',round(c.get('median_residual_rel',0)*100,3),'reproj',s.get('reproj_px_median'),s.get('reproj_px_p90'))
" 2>&1 | tail -1; done
ls videos | head -40
