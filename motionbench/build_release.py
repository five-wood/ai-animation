"""Package standalone sources, third-party notices and synthetic samples. Never read user runs."""
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
from .suite import archive

ROOT=Path(__file__).resolve().parent

def main():
    out=ROOT/'release'; out.mkdir(exist_ok=True)
    dest=out/'MotionBench-v1.1-local.zip'
    suite_name='motionbench-suite-v1.1.zip'
    suite_bytes=archive(); (out/suite_name).write_bytes(suite_bytes)
    # Explicit source roots only; SQLite, user assets, VCS metadata and verification scratch are excluded.
    files=list(ROOT.glob('*.py'))+[ROOT/n for n in ('README.md','BENCHMARK.md','VERIFICATION.md','requirements.txt','start.ps1','.gitignore')]
    for folder,extensions in (('static',{'.js','.mjs','.svg','.html','.css','.license','.md'}),('tests',{'.py','.mjs'})):
        files.extend(p for p in sorted((ROOT/folder).rglob('*')) if p.is_file() and (p.suffix.lower() in extensions or p.name=='LICENSE'))
    with ZipFile(dest,'w') as z:
        def put(name,data):
            i=ZipInfo(name,(2020,1,1,0,0,0)); i.compress_type=ZIP_DEFLATED; z.writestr(i,data)
        for p in sorted(set(files)): put('motionbench/'+p.relative_to(ROOT).as_posix(),p.read_bytes())
        put('motionbench/release/'+suite_name,suite_bytes)
        put('START-HERE.txt',('MotionBench / 本地动画评测平台\n\n从解压后的本目录运行（Python 3.10+）：\n  python -m pip install -r motionbench/requirements.txt\n  python -m motionbench.server --port 8790\n访问 http://127.0.0.1:8790/ 。\n包含引擎、工作台、完整规范、测试和可下载基准小样；不包含上传记录或原项目角色。\n').encode('utf8'))
    print(dest)

if __name__=='__main__': main()
