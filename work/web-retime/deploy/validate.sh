#!/bin/bash
# Isolated validation in /tmp with the production Python env + Blender.
# Does not touch /data/video2rig/code, the projects directory or the service.
set -eu
SRC=/tmp/v2r-web-validation-retime
rm -rf "$SRC"; mkdir -p "$SRC"
tar -xzf /tmp/v2r-retime-validation.tar.gz -C "$SRC"
C=/data/video2rig/code
# full code tree = production code + the staged files (cli.py staged = production HEAD + retime only)
mkdir -p "$SRC/code"; cp -r $C/v2r $C/web $SRC/code/
cp "$SRC/video2rig/v2r/retime.py" "$SRC/video2rig/v2r/cli.py" "$SRC/code/v2r/"
cp "$SRC/video2rig/web/server.py" "$SRC/video2rig/web/task_monitor.py" "$SRC/code/web/"
touch "$SRC/video2rig/web/__init__.py"
PY=/data/video2rig/.venv/bin/python
echo "== staged cli.py vs production: only additions"
diff <(tr -d '\r' < $C/v2r/cli.py) "$SRC/code/v2r/cli.py" | grep -c '^<' || true
echo "== py_compile"; $PY -m py_compile $SRC/code/v2r/retime.py $SRC/code/v2r/cli.py $SRC/code/web/server.py $SRC/code/web/task_monitor.py && echo ok
echo "== tests"
cd "$SRC"
for t in test_retime test_web_retime test_web_keyframes test_web_tasks test_project_store test_task_monitor; do printf '%s: ' $t; $PY video2rig/tools/$t.py 2>&1 | tail -1; done
echo "== real retime + Blender export on a COPY of m11101_tex/ladingwu_temporal"
W=$(mktemp -d /tmp/v2r-retime-run-XXXX)
P=/data/video2rig/projects/m11101_tex
mkdir -p $W/proj/out/ladingwu_temporal
cp $P/rig.json $P/studio.json $W/proj/; [ -f $P/prepare_opts.json ] && cp $P/prepare_opts.json $W/proj/
for f in motion.npz summary.json keyframes_artist.json keyframes_auto.json; do cp $P/out/ladingwu_temporal/$f $W/proj/out/ladingwu_temporal/; done
before=$(cd $P/out/ladingwu_temporal && sha256sum motion.npz summary.json keyframes_artist.json | sha256sum)
cd $SRC/code
/usr/bin/time -f "   %es %MKB" $PY -m v2r.cli retime $W/proj ladingwu_temporal --name ladingwu_temporal_30fps --fps 30 --keys detect --unlock k027,k029 2>&1 | grep -E '^\[v2r\]|KB|Error|Traceback' | tail -5
ls $W/proj/out/ladingwu_temporal_30fps/
$PY - <<EOF
import json, numpy as np
o='$W/proj/out/ladingwu_temporal_30fps'
r=json.load(open(o+'/retime.json')); m=np.load(o+'/motion.npz'); s=np.load('$W/proj/out/ladingwu_temporal/motion.npz')
print('frames', r['source_frames'], '->', r['target_frames'], 'locked', len(r['locked']), 'shift ms', round(r['locked_shift_ms_max'],1))
bad=[x['source_frame'] for x in r['locked'] if not np.array_equal(m['quat'][x['target_frame']], s['quat'][x['source_frame']])]
print('locked poses bit-identical:', not bad, bad[:5])
print('summary', {k: json.load(open(o+'/summary.json'))[k] for k in ('fps','frames','retimed_from','status')})
EOF
grep -E "keyed|exported|export done|Error" $W/proj/out/ladingwu_temporal_30fps/export.log | head -5
# Read the exported FBX back in Blender: scene fps and keyed frame range
cat > $W/readfbx.py <<'EOF'
import bpy, sys
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=sys.argv[-1])
arm=[o for o in bpy.data.objects if o.type=='ARMATURE'][0]
act=arm.animation_data.action
fr=sorted({round(k.co.x,4) for fc in act.fcurves for k in fc.keyframe_points})
sc=bpy.context.scene
print('FBXCHECK fps', sc.render.fps/sc.render.fps_base, 'keys', len(fr), 'range', fr[0], fr[-1], 'all integer', all(abs(f-round(f))<1e-3 for f in fr))
EOF
/opt/unimate/blender-4.0.2-linux-x64/blender -b --factory-startup --python $W/readfbx.py -- $W/proj/out/ladingwu_temporal_30fps/ladingwu_temporal_30fps.fbx 2>&1 | grep FBXCHECK
after=$(cd $P/out/ladingwu_temporal && sha256sum motion.npz summary.json keyframes_artist.json | sha256sum)
[ "$before" = "$after" ] && echo "production source result unchanged"
rm -rf "$W"
echo "VALIDATION DONE"
