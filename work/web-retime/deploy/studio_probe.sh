#!/bin/bash
# Read-only look at the studio data.
/data/video2rig/.venv/bin/python - <<'EOF'
import sqlite3, numpy
print('numpy', numpy.__version__)
c = sqlite3.connect('file:/data/video2rig/studio/studio.db?mode=ro', uri=True)
print('exports', c.execute('select kind, status, count(*) from exports group by 1, 2').fetchall())
print('ready works', c.execute("select count(*) from works where status='ready' and deleted=0").fetchone())
print('sample', c.execute("select id, project, result_name, user_id from works where status='ready' and deleted=0 order by id desc limit 3").fetchall())
EOF
du -sh /data/video2rig/studio/exports
