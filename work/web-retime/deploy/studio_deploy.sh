#!/bin/bash
# Deploy studio/ (8700) + the additive v2r/retime.py update. Backup first; roll back on failed health check.
set -eu
C=/data/video2rig/code
SRC=/tmp/v2r-studio-validation/stage
B=/data/video2rig/web-release-backups/studio-retime-$(date +%Y%m%d-%H%M%S)
PY=/data/video2rig/.venv/bin/python
echo "== idle check (studio exports / keyframe jobs / works in progress)"
$PY - <<'EOF'
import sqlite3
c = sqlite3.connect('file:/data/video2rig/studio/studio.db?mode=ro', uri=True)
ex = c.execute("select count(*) from exports where status in ('waiting','running')").fetchone()[0]
kf = c.execute("select count(*) from works where kf_status in ('waiting','running') and deleted=0").fetchone()[0]
wk = c.execute("select count(*) from works where status in ('waiting','queued','running') and deleted=0").fetchone()[0]
ch = c.execute("select count(*) from characters where inspect_status in ('waiting','running')").fetchone()[0]
print('exports', ex, 'keyframe jobs', kf, 'works generating', wk, 'inspections', ch)
assert ex == 0 and kf == 0 and ch == 0, 'studio busy: abort'
EOF
mkdir -p $B
tar -czf $B/studio.tgz -C $C --exclude=__pycache__ studio
cp $C/v2r/retime.py $B/retime.py
sha256sum $B/studio.tgz $B/retime.py | cut -c1-16
# retime.py: new version only adds functions (8600 imports it per request; no restart needed)
cp $SRC/v2r/retime.py $C/v2r/retime.py.next && mv $C/v2r/retime.py.next $C/v2r/retime.py
rm -rf $C/studio.next && cp -r $SRC/studio $C/studio.next
rm -rf $C/studio.prev && mv $C/studio $C/studio.prev && mv $C/studio.next $C/studio
systemctl restart video2rig-studio
ok=0
for i in $(seq 1 40); do sleep 0.5; if curl -fsS http://127.0.0.1:8700/healthz >/dev/null 2>&1; then ok=1; break; fi; done
if [ $ok != 1 ]; then
  echo "HEALTH FAILED: rolling back"; rm -rf $C/studio && mv $C/studio.prev $C/studio; cp $B/retime.py $C/v2r/retime.py
  systemctl restart video2rig-studio; exit 1
fi
curl -fsS http://127.0.0.1:8700/healthz; echo
curl -s -o /dev/null -w "bench.js v10: %{http_code}\n" "http://127.0.0.1:8700/static/bench.js?v=10"
grep -c "fps-select" $C/studio/static/bench.js
grep -o 'main.js?v=[0-9]*' $C/studio/static/index.html
systemctl is-active video2rig-studio video2rig-web; systemctl show video2rig-studio -p MainPID
echo "backup $B"
rm -rf /tmp/v2r-studio-validation /tmp/v2r-studio-validation.tar.gz /tmp/v2r-studio-validate.sh
echo "DEPLOYED"
