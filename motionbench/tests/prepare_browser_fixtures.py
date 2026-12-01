"""Generate local upload fixtures; optional split a real, self-contained GLB for browser QA.
Run (repository root): python -m motionbench.tests.prepare_browser_fixtures --glb work/dl/exam.glb
Writes only the named QA fixtures under motionbench/data/browser-qa (ignored).
"""
from pathlib import Path
from struct import unpack_from
import argparse, json
from motionbench.demo import bvh


def run(glb=None):
    out=Path(__file__).resolve().parents[1]/'data'/'browser-qa'; out.mkdir(exist_ok=True,parents=True)
    for k in ('clean','faulty'): (out/('qa-'+k+'.bvh')).write_text(bvh(k=='faulty'),encoding='utf-8')
    if glb:
        s=Path(glb).read_bytes(); assert s[:4]==b'glTF' and unpack_from('<2I',s,4)==(2,len(s))
        pos=12; doc=None; bindata=None
        while pos<len(s):
            l,typ=unpack_from('<2I',s,pos); data=s[pos+8:pos+8+l]
            if typ==0x4e4f534a: doc=json.loads(data)
            if typ==0x004e4942: bindata=data
            pos+=8+l
        assert doc and bindata and len(doc['buffers'])==1 and not doc['buffers'][0].get('uri')
        doc['buffers'][0]['uri']='qa-companion.bin'; (out/'qa-companion.bin').write_bytes(bindata)
        (out/'qa-external.gltf').write_text(json.dumps(doc,ensure_ascii=False),encoding='utf-8')
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--glb');print(run(p.parse_args().glb))
