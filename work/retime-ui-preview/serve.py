"""Local visual check of the 换算帧率 panel only (not a deployment).

python work/retime-ui-preview/serve.py   -> http://127.0.0.1:8611
Temporary data root with a copy of work/maxkeys/m11101_tex_ladingwu; job worker disabled;
cv2 stubbed (only the training-sample image routes need it).
"""
import json
import os
import shutil
import sys
import types
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "work/retime-ui-preview/data"
SAMPLE = REPO / "work/maxkeys/m11101_tex_ladingwu"
if ROOT.exists():
    shutil.rmtree(ROOT)
proj = ROOT / "projects/m11101"
out = proj / "out/ladingwu_temporal"
out.mkdir(parents=True)
for f in ("rig.json", "studio.json", "prepare_opts.json"):
    shutil.copy2(SAMPLE / f, proj / f)
shutil.copy2(SAMPLE / "motion_temporal.npz", out / "motion.npz")
for f in ("summary.json", "check.json", "keyframes_artist.json", "keyframes_auto.json", "lab.mp4"):
    shutil.copy2(SAMPLE / f, out / f)
stable = proj / "out/ladingwu_temporal_stable"
stable.mkdir()
shutil.copy2(SAMPLE / "motion_temporal.npz", stable / "motion.npz")
s = json.loads((SAMPLE / "summary.json").read_text())
s.update(status="stabilized", stabilized_from="ladingwu_temporal")
(stable / "summary.json").write_text(json.dumps(s))

os.environ.update(V2R_ROOT=str(ROOT), V2R_DISABLE_WORKER="1")
cv2 = types.ModuleType("cv2")
cv2.IMWRITE_JPEG_QUALITY, cv2.LINE_AA = 1, 16
sys.modules["cv2"] = cv2
sys.path.insert(0, str(REPO / "video2rig"))
from web import server  # noqa: E402
server.task_snapshot = lambda: {"tasks": [], "observed_at": 0, "monitor": {"available": True}}
server.TASK_MONITOR.snapshot = lambda jobs: {"tasks": [], "observed_at": 0, "monitor": {"available": True}}

from fastapi.staticfiles import StaticFiles  # noqa: E402
# three.js vendor files live only on the deployed server; use the local copy for this check.
server.app.routes.insert(0, __import__("starlette.routing", fromlist=["Mount"]).Mount(
    "/static/vendor", StaticFiles(directory=str(REPO / "work/studio-dev/vendor")), name="vendor"))
import uvicorn  # noqa: E402
uvicorn.run(server.app, host="127.0.0.1", port=8611, log_level="warning")
