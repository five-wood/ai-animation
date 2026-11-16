#!/bin/bash
# Read-only preflight for the retime (换算帧率) Web release. Changes nothing.
C=/data/video2rig/code
echo "== service"; systemctl is-active video2rig-web; systemctl show video2rig-web -p MainPID -p ActiveEnterTimestamp | sed 's/^/  /'
echo "== deployed commit"; cat $C/DEPLOYED_COMMIT 2>/dev/null || echo "(none)"
echo "== hashes"
cd $C && sha256sum web/server.py web/task_monitor.py web/project_store.py web/keyframes_store.py web/static/index.html v2r/cli.py v2r/train.py v2r/data.py v2r/model.py v2r/gpuguard.py v2r/retime.py v2r/stabilize.py 2>&1
echo "== static entry refs"; grep -o '/static/releases/[^"]*' $C/web/static/index.html | sort -u
echo "== releases"; ls $C/web/static/releases/
echo "== cli has retime / gpuguard?"; grep -c "retime\|GPU_COMMANDS\|spike" $C/v2r/cli.py; grep -n "GPU_COMMANDS\|spike_factor\|reserve_bad_memory" $C/v2r/cli.py | head
echo "== blender"; grep -n '^BLENDER' $C/v2r/cli.py; ls -la /opt/unimate/blender-4.0.2-linux-x64/blender 2>&1 | head -1
echo "== tasks"; curl -s http://127.0.0.1:8600/api/jobs | /data/video2rig/.venv/bin/python -c "import sys,json;j=json.load(sys.stdin);print('active web jobs:',[(x['id'],x['status']) for x in j if x['status'] in ('queued','running')])"
curl -s http://127.0.0.1:8600/api/tasks | /data/video2rig/.venv/bin/python -c "import sys,json;t=json.load(sys.stdin);print('monitor:',t['monitor']);print('active:',[(x['id'],x['cmd'],x['status']) for x in t['tasks'] if x['status'] in ('queued','running','unknown')])"
echo "== gpu procs"; nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>&1 | head
echo "== disk"; df -h /data | tail -1
