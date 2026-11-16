#!/bin/bash
# Read-only: live static release + export scripts hashes.
C=/data/video2rig/code
cat $C/web/static/releases/ui-v1-290ca5592cf5/manifest.json
cd $C && sha256sum v2r/blender/export_anim.py v2r/blender/common.py v2r/geom.py v2r/__init__.py tools/package_web_ui.py 2>&1
ls /data/video2rig/projects/m11101_tex/out/ladingwu_temporal/ | head -40
/data/video2rig/.venv/bin/python -c "import numpy,fastapi;print('numpy',numpy.__version__,'fastapi',fastapi.__version__)"
which node 2>/dev/null || echo "no node"
