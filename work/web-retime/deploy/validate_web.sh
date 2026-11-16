#!/bin/bash
# Re-run the web tests with the full production v2r tree + staged files. /tmp only.
set -eu
SRC=/tmp/v2r-web-validation-retime
C=/data/video2rig/code
for f in $(cd $C/v2r && ls); do [ -e "$SRC/video2rig/v2r/$f" ] || cp -r "$C/v2r/$f" "$SRC/video2rig/v2r/"; done
cp "$SRC/code/v2r/cli.py" "$SRC/video2rig/v2r/cli.py"
PY=/data/video2rig/.venv/bin/python
cd "$SRC"
for t in test_retime test_web_retime test_web_keyframes test_web_tasks test_project_store test_task_monitor; do printf '%s: ' $t; $PY video2rig/tools/$t.py 2>&1 | grep -E '^(OK|FAILED|Ran)|Error' | tr '\n' ' '; echo; done
