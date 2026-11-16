"""Deploy the 换算帧率 (retime) feature. Runs ON the server. Dry run unless --apply.

Touches only: code/web/server.py, code/web/task_monitor.py, code/v2r/cli.py (production + retime
subcommand only), code/v2r/retime.py (new), code/web/static/index.html, plus the new static
release directory. No algorithms, data, models or service configuration. One web restart, only
when the Web queue and the CLI monitor are idle. Rolls back the code files on any failure.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument('--release', required=True)
ap.add_argument('--apply', action='store_true')
a = ap.parse_args()
root = Path('/data/video2rig').resolve(strict=True)
code = (root / 'code').resolve(strict=True)
src = Path('/tmp/v2r-web-validation-retime/code').resolve(strict=True)
static = code / 'web/static'
release = (static / 'releases' / a.release).resolve(strict=True)
assert release.parent == static / 'releases' and a.release.startswith('ui-v1-') and len(a.release) == 18
manifest = json.loads((release / 'manifest.json').read_text())
for name, digest in manifest['files'].items():
    assert hashlib.sha256((release / name).read_bytes()).hexdigest() == digest, name
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()  # noqa: E731
EXPECTED = {'web/server.py': 'ce815804439b2ccde80ea7d9363ca45f685fe4750fd963e435f1837a44f87498',
            'web/task_monitor.py': 'b4e5037849475e490dda6c64a339662119ad693c34b1cc1c4f3aced7ddba6958',
            'v2r/cli.py': 'a0d417ffbc93e465e7c273a14f396a1aed4a1b6fbeabb478d90a4f1545503d6c',
            'web/static/index.html': '986836ad0b0059524bec4ab699e00b5374775002d2ee92438e3cba4b7e8072db'}
for rel, digest in EXPECTED.items():
    assert sha(code / rel) == digest, f'{rel} changed since preflight: stop and inspect'
assert not (code / 'v2r/retime.py').exists(), 'v2r/retime.py already exists: stop and inspect'
FILES = ['web/server.py', 'web/task_monitor.py', 'v2r/cli.py', 'v2r/retime.py']
sys.path.insert(0, str(src))
from web.task_monitor import TaskMonitor  # noqa: E402


def get(path, timeout=10):
    with urllib.request.urlopen('http://127.0.0.1:8600' + path, timeout=timeout) as r:
        return json.load(r)


def idle_check():
    jobs = get('/api/jobs', 20)
    assert not any(j['status'] in ('queued', 'running') for j in jobs), 'Web tasks exist; abort without restart'
    snap = TaskMonitor(root / 'projects', root / 'jobs').snapshot(jobs)
    assert snap['monitor']['available'], snap['monitor']['warning']
    assert not any(t['status'] in ('running', 'queued', 'unknown') for t in snap['tasks']), 'CLI tasks exist; abort without restart'
    print('idle: no Web or CLI tasks')


idle_check()
if not a.apply:
    print('dry run passed; nothing changed')
    raise SystemExit(0)
backup = root / 'web-release-backups' / a.release
assert not backup.exists(), 'backup exists; inspect before retry'
(backup / 'v2r').mkdir(parents=True)
(backup / 'web').mkdir()
existed = {}
for rel in FILES:
    existed[rel] = (code / rel).exists()
    if existed[rel]:
        shutil.copy2(code / rel, backup / rel)
shutil.copy2(static / 'index.html', backup / 'index.html')
pid_before = subprocess.check_output(['systemctl', 'show', 'video2rig-web', '-p', 'MainPID'], text=True).strip()
(backup / 'record.json').write_text(json.dumps({'release': a.release, 'existed': existed, 'before': EXPECTED,
                                                'service_pid_before': pid_before, 'at': time.strftime('%F %T')}, indent=2))
idle_check()  # again, right before touching files


def restart_and_check():
    subprocess.run(['systemctl', 'restart', 'video2rig-web'], check=True)
    for _ in range(60):
        try:
            if get('/api/capabilities', 3).get('version') == 2:
                return
        except Exception:
            pass
        time.sleep(.5)
    raise RuntimeError('backend not ready')


try:
    for rel in FILES:
        target = code / rel
        tmp = target.with_name(target.name + '.next.tmp')
        tmp.write_bytes((src / rel).read_bytes())
        os.replace(tmp, target)
    tmp = static / 'index.next.tmp'
    tmp.write_bytes((release / 'index.html').read_bytes())
    os.replace(tmp, static / 'index.html')
    restart_and_check()
    paths = get('/openapi.json')['paths']
    assert '/api/projects/{p}/out/{name}/retime/preview' in paths, 'retime route missing'
    assert '/api/projects/{p}/out/{name}/keyframes' in paths, 'keyframe route missing'
    snap = get('/api/tasks')
    assert snap['monitor']['available']
    out = subprocess.run([str(root / '.venv/bin/python'), '-m', 'v2r.cli', 'retime', '-h'], cwd=code, capture_output=True, text=True)
    assert out.returncode == 0 and '--unlock' in out.stdout, out.stderr[-500:]
    subprocess.run(['systemctl', 'is-active', '--quiet', 'video2rig-web'], check=True)
    print('DEPLOYED', a.release, 'pid', subprocess.check_output(['systemctl', 'show', 'video2rig-web', '-p', 'MainPID'], text=True).strip())
    print('backup', backup)
    for rel in FILES + ['web/static/index.html']:
        print(sha(code / rel)[:12], rel)
except Exception:
    for rel in FILES:
        if existed[rel]:
            shutil.copy2(backup / rel, code / rel)
        elif (code / rel).exists():
            (code / rel).unlink()
    shutil.copy2(backup / 'index.html', static / 'index.html')
    subprocess.run(['systemctl', 'restart', 'video2rig-web'], check=True)
    print('ROLLED BACK after failure', file=sys.stderr)
    raise
