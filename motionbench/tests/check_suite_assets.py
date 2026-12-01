"""Prove that the downloadable BVHs implement the same fixture as the labeled in-memory scorer.
Optional integration check requiring Node 22+: python -m motionbench.tests.check_suite_assets
"""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import json, subprocess
from motionbench import demo
from motionbench.suite import archive, manifest


def main():
    js=Path(__file__).with_name('suite-roundtrip.mjs')
    with TemporaryDirectory(prefix='motionbench-bvh-qa-') as temp, ZipFile(BytesIO(archive())) as z:
        folder=Path(temp)
        for c in manifest()['cases']:
            if not c.get('contactSpans'): continue
            key=Path(c['file']).stem
            (folder/c['file']).write_bytes(z.read(c['file']))
            (folder/(key+'.expected.json')).write_text(json.dumps(demo.example(False,key),ensure_ascii=False),encoding='utf-8')
        subprocess.run(['node',str(js),str(folder)],check=True)

if __name__=='__main__':main()
