#!/bin/bash
# Archive the superseded static release into this release's non-public backup; remove this deploy's temp files.
set -eu
S=/data/video2rig/code/web/static
LIVE=ui-v1-0db383345ba7
OLD=ui-v1-290ca5592cf5
B=/data/video2rig/web-release-backups/$LIVE
grep -q "/static/releases/$LIVE/app.js" "$S/index.html"
! grep -q "$OLD" "$S/index.html"
mkdir -p "$B/previous-static"; test ! -e "$B/previous-static/$OLD"
mv -- "$S/releases/$OLD" "$B/previous-static/$OLD"
ls "$S/releases/"
rm -f -- /tmp/v2r-retime-validation.tar.gz /tmp/v2r-retime-validate.sh /tmp/v2r-retime-validate-web.sh /tmp/v2r-retime-deploy.py /tmp/ui-v1-0db383345ba7.tar.gz
rm -rf -- /tmp/v2r-web-validation-retime
ls -d /tmp/v2r-retime* /tmp/v2r-web-validation-retime 2>/dev/null || echo "tmp clean"
curl -s -o /dev/null -w "old release public path: %{http_code}\n" http://127.0.0.1:8600/static/releases/$OLD/app.js
curl -s -o /dev/null -w "new release: %{http_code}\n" http://127.0.0.1:8600/static/releases/$LIVE/retime-panel.js
systemctl is-active video2rig-web; systemctl show video2rig-web -p MainPID
