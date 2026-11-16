#!/bin/bash
# Isolated check of the studio retime export with the production Python + Blender.
# Uses a COPY of works/3 (m11101_tex/st_w3_59abef) in /tmp. Live studio, DB and projects untouched.
set -eu
SRC=/tmp/v2r-studio-validation
rm -rf $SRC; mkdir -p $SRC; tar -xzf /tmp/v2r-studio-validation.tar.gz -C $SRC
C=/data/video2rig/code
mkdir -p $SRC/code; cp -r $C/v2r $C/web $C/tools $SRC/code/
cp -r $SRC/stage/studio $SRC/code/studio
cp $SRC/stage/v2r/retime.py $SRC/code/v2r/retime.py
PY=/data/video2rig/.venv/bin/python
P=/data/video2rig/projects/m11101_tex
R=st_w3_59abef
W=$SRC/root; mkdir -p $W/projects/m11101_tex/out/$R $W/jobs
cp $P/rig.json $P/studio.json $P/prepare_opts.json $W/projects/m11101_tex/
for f in motion.npz summary.json keyframes_artist.json keyframes_auto.json; do [ -f $P/out/$R/$f ] && cp $P/out/$R/$f $W/projects/m11101_tex/out/$R/; done
ls $W/projects/m11101_tex/out/$R/
before=$(cd $P/out/$R && sha256sum * 2>/dev/null | sha256sum)
cd $SRC/code
echo "== py_compile"; $PY -m py_compile studio/app.py v2r/retime.py && echo ok
echo "== retime unit tests"; $PY $SRC/stage/tools/test_retime.py 2>&1 | grep -E '^(OK|FAILED|Ran)'
V2R_ROOT=$W STUDIO_DATA=$W/studio STUDIO_DISABLE_WORKER=1 STUDIO_ENGINE=v2r $PY - <<'EOF'
import json, os, sys, time
sys.path.insert(0, os.getcwd())
from studio import app as A
db = A.db
t = time.time()
uid = db.create_user('check', 'secret1')
cid = db.run("INSERT INTO characters (name, project, status, published, created, updated) VALUES ('x', 'm11101_tex', 'ready', 1, ?, ?)", t, t)
vid = db.run("INSERT INTO videos (user_id, character_id, file, orig_name, size, created) VALUES (?, ?, '/dev/null', 'v.mp4', 1, ?)", uid, cid, t)
wid = db.run("INSERT INTO works (user_id, character_id, video_id, title, project, result_name, status, created, updated) VALUES (?, ?, ?, '挥拳', 'm11101_tex', 'st_w3_59abef', 'ready', ?, ?)", uid, cid, vid, t, t)
u = db.one('SELECT * FROM users WHERE id = ?', uid)
p = A.retime_preview(wid, 30, u)
print('preview', {k: p[k] for k in ('source_fps', 'target_fps', 'frames', 'target_frames', 'keys', 'kept')}, 'merged', len(p['merged']), 'speed', round(p['max_speed_change'], 3))
for body in ({'format': 'fbx', 'range': 'full', 'fps': 30}, {'format': 'fbx', 'range': 'keys', 'fps': 30, 'interp': 'smooth'}):
    e = A.create_export(wid, body, u)
    row = db.one('SELECT * FROM exports WHERE id = ?', e['id'])
    t0 = time.time(); f = A.run_export(row); dt = time.time() - t0
    rj = json.load(open(os.path.join(os.path.dirname(f), 'retime.json')))
    print(body['range'], os.path.basename(f), f'{os.path.getsize(f)/1e6:.1f}MB', f'{dt:.0f}s', 'frames', rj['target_frames'], 'locked', len(rj['locked']), 'merged', len(rj['merged_keys']))
    db.update('exports', e['id'], status='done', file=f)
    print('OUT', body['range'], f)
EOF
cat > $SRC/readfbx.py <<'EOF'
import bpy, sys
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=sys.argv[-1])
arm = [o for o in bpy.data.objects if o.type == 'ARMATURE'][0]
act = arm.animation_data.action
per = [len(fc.keyframe_points) for fc in act.fcurves]
fr = sorted({round(k.co.x, 4) for fc in act.fcurves for k in fc.keyframe_points})
sc = bpy.context.scene
print('FBXCHECK', sys.argv[-1].rsplit('/', 1)[-1], 'fps', sc.render.fps / sc.render.fps_base, 'distinct key frames', len(fr), 'max keys/curve', max(per), 'range', fr[0], fr[-1], 'integer', all(abs(f - round(f)) < 1e-3 for f in fr))
EOF
for f in $W/studio/exports/e*/*.fbx; do /opt/unimate/blender-4.0.2-linux-x64/blender -b --factory-startup --python $SRC/readfbx.py -- $f 2>&1 | grep FBXCHECK; done
after=$(cd $P/out/$R && sha256sum * 2>/dev/null | sha256sum)
[ "$before" = "$after" ] && echo "production work files unchanged"
echo "STUDIO VALIDATION DONE"
