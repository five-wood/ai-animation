"""CLI side of the isolated read-only geometry audit. Does not require torch, NumPy, or MuJoCo."""
import json
from pathlib import Path
import subprocess
import tempfile


def run(source, output, *, blender, candidate_limit=1_200_000):
    src=Path(source).expanduser().resolve(strict=True); dst=Path(output).expanduser().absolute()
    if not src.is_file() or src.suffix.lower() not in ('.blend','.fbx'):
        raise ValueError('Expected an animated single-character .blend or .fbx file')
    if dst.is_symlink() or dst.exists():raise FileExistsError(f'Refusing to overwrite {dst}')
    if type(candidate_limit) is not int or candidate_limit<1:raise ValueError('candidate limit must be positive')
    dst.parent.mkdir(parents=True,exist_ok=True)
    # Reserve the requested path exclusively. scan.json is the final commit marker;
    # an unsuccessful run has failure.json + worker log, NEVER a success manifest.
    dst.mkdir(exist_ok=False)
    here=Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory(prefix='.scan-stage-',dir=dst.parent) as temp:
        stage=Path(temp);worker=here/'blender'/'scan_surfaces.py';log=dst/'worker.log'
        cmd=[str(blender),'-b','--factory-startup','--disable-autoexec','--python-exit-code','1','--python',str(worker),'--',str(src),str(stage),str(candidate_limit)]
        try:
            with log.open('xb') as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
            summ=json.loads((stage/'scan.json').read_text(encoding='utf-8'));run_info=json.loads((stage/'run.json').read_text(encoding='utf-8'))
            if summ['coverage']['native_sample_frames_processed']!=summ['frame_count'] or not run_info['source_bytes_unchanged'] or summ['animation_written'] is not False:
                raise RuntimeError('Incomplete or unexpected worker output')
            for item in sorted(stage.iterdir(),key=lambda p:p.name=='scan.json'):item.rename(dst/item.name)
        except (OSError,subprocess.CalledProcessError,KeyError,ValueError,RuntimeError) as exc:
            (dst/'failure.json').write_text(json.dumps({'status':'failed','reason':str(exc),'output_valid':False,'log':'worker.log'},indent=2),encoding='utf-8');raise
    print(f"[v2r] diagnostics only: {summ['frame_count']} sampled frames -> {dst}; {summ['status']}; no source animation changed")
    return summ
