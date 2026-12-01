"""Local-first MotionBench service. Run: python -m motionbench.server"""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, closing
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit
import asyncio, gzip, hashlib, json, os, re, sqlite3, uuid
import mistune
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, Response, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
from . import demo, validation as v

BASE = Path(__file__).resolve().parent
ID = re.compile(r'^[a-f0-9]{32}$')
REVIEW = {'decision':'unreviewed','minutes':None,'note':''}


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(',',':')).encode('utf-8')


def pack(obj):
    return gzip.compress(compact(obj), compresslevel=2, mtime=0)


def unpack(b):
    return json.loads(gzip.decompress(b))


def dbfile():
    return Path(os.environ.get('MOTIONBENCH_DB', str(BASE/'data'/'motionbench.sqlite3')))


def connect():
    return sqlite3.connect(dbfile(),timeout=15)


def initdb():
    dbfile().parent.mkdir(parents=True,exist_ok=True)
    with closing(connect()) as db:
        db.execute('pragma journal_mode=WAL')
        db.execute('begin immediate')
        db.execute('create table if not exists runs (id text primary key,created text not null,name text,clip text,category text,overall real,verdict text,payload blob not null,review text)')
        # Sidecar only: the nine-column v1 table and every stored blob stay byte-for-byte compatible.
        # Even the old writer's INSERT ... VALUES (9 fields) continues to work if reverted.
        db.execute('create table if not exists run_lineage (id text primary key,version text not null,contact_mode text not null,parent_id text)')
        db.execute('create index if not exists lineage_parent_index on run_lineage(parent_id)')
        db.execute('''create trigger if not exists remove_run_lineage after delete on runs
                      begin delete from run_lineage where id=old.id; end''')
        db.commit()


@asynccontextmanager
async def lifespan(app):
    initdb(); app.state.workers=ThreadPoolExecutor(max_workers=2,thread_name_prefix='motionbench')
    try: yield
    finally: app.state.workers.shutdown(wait=True,cancel_futures=True)

app=FastAPI(title='MotionBench · 动作质检台',version='1.1',lifespan=lifespan,docs_url=None,redoc_url=None,openapi_url=None)
# Local evaluator, not a multi-user hosting service.
app.add_middleware(TrustedHostMiddleware,allowed_hosts=['127.0.0.1','localhost','[::1]','testserver'])


@app.middleware('http')
async def local_write(request,call_next):
    origin=request.headers.get('origin')
    if request.method not in ('GET','HEAD','OPTIONS') and origin and urlsplit(origin).netloc.lower()!=request.headers.get('host','').lower():
        return JSONResponse({'detail':'拒绝来自其他网站的写操作。'},status_code=403)
    resp=await call_next(request)
    resp.headers['X-Content-Type-Options']='nosniff'; resp.headers['Referrer-Policy']='no-referrer'
    # Self-contained evaluator: even malformed asset URIs must not contact remote hosts.
    resp.headers['Content-Security-Policy']="default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' blob: data:; connect-src 'self' blob: data:; worker-src 'self' blob:; object-src 'none'; frame-ancestors 'none'; base-uri 'none'"
    resp.headers['Cache-Control']='no-store' if request.url.path.startswith('/api/') else 'no-cache'
    return resp


async def body(request, limit=v.MAX_BODY):
    if request.headers.get('content-type','').split(';')[0].strip().lower()!='application/json':
        raise HTTPException(415,'需要 application/json。')
    n=request.headers.get('content-length')
    if n and (not n.isdigit() or len(n)>12 or int(n)>limit): raise HTTPException(413,'数据包太大，请降低采样率或裁短动作。')
    buf=bytearray()
    async for part in request.stream():
        if len(buf)+len(part)>limit: raise HTTPException(413,'数据包过大。')
        buf.extend(part)
    return buf


def parse(data):
    try: raw=json.loads(data)
    except (ValueError,RecursionError,TypeError): raise v.Invalid('请求不是有效的 JSON。')
    if not isinstance(raw,dict): raise v.Invalid('期望 JSON 对象。')
    return raw


@app.exception_handler(v.Invalid)
async def validation_error(request,exc): return JSONResponse({'detail':str(exc)},status_code=422)


def score(sample,settings,reference):
    from .engine import evaluate
    report=evaluate(sample,settings,reference)
    warnings=list(report.get('warnings',[]))
    for w in sample.get('warnings',[]):
        if w not in warnings: warnings.append(w)
    report['warnings']=warnings
    def identity(s):
        return {'name':s['name'],'clip':s['clip'],'frames':len(s['positions']),'joints':len(s['names']),'fps':s['fps'],
                'sha256':hashlib.sha256(compact(s)).hexdigest(),'sampling':s.get('source')}
    report['input']={'candidate':identity(sample),'reference':identity(reference) if reference else None,'settings':settings}
    return report


def save_run(sample,settings,reference,parent=None):
    report=score(sample,settings,reference); key=uuid.uuid4().hex; now=stamp()
    parent_id=None if parent is None else parent['id']
    if parent is not None:
        report['lineage']={'parentId':parent_id,'parentVersion':parent['report'].get('version'),
                           'source':'stored-samples','sameSample':True}
    payload=pack({'sample':sample,'settings':settings,'report':report,'reference':reference})
    with closing(connect()) as db, db:
        db.execute('begin immediate')
        if parent_id and not db.execute('select 1 from runs where id=?',(parent_id,)).fetchone():
            raise HTTPException(409,'原报告已被移除，请重新选择动作。')
        if db.execute('select count(*) from runs').fetchone()[0]>=300: raise HTTPException(409,'已保存 300 次评测，请先导出并删除不再使用的报告。')
        db.execute('insert into runs (id,created,name,clip,category,overall,verdict,payload,review) values(?,?,?,?,?,?,?,?,?)',
                   (key,now,sample['name'],sample['clip'],settings['category'],report['overall'],report['verdict'],payload,None))
        db.execute('insert into run_lineage values(?,?,?,?)',(key,report['version'],settings['contactMode'],parent_id))
    return {'id':key,'created':now,'settings':settings,'report':report,'parentId':parent_id,'review':REVIEW}


def create_run(data):
    raw=parse(data); sample=v.sample(raw.get('sample')); settings=v.settings(raw.get('settings',{}),len(sample['positions']))
    reference=v.sample(raw['reference']) if raw.get('reference') is not None else None
    return save_run(sample,settings,reference)


def rescore(key,data):
    # Keep original numeric types and serialized field order: old hashes are reproducible byte for byte.
    old=get_report(key); raw=parse(data)
    if set(raw)!={'settings'}: raise v.Invalid('复评仅接受 settings；采样、时基和参考沿用原报告。')
    settings=v.settings(raw['settings'],len(old['sample']['positions']))
    return save_run(old['sample'],settings,old.get('reference'),parent=old)


@lru_cache(maxsize=1)
def demo_run():
    sample=demo.example(True); reference=demo.example(False); settings=v.settings(demo.SETTINGS,len(sample['positions']))
    return {'id':'demo','sample':sample,'reference':reference,'settings':settings,'report':score(sample,settings,reference), 'review':REVIEW}


@app.get('/api/health')
def health():
    from .engine import VERSION
    return {'ok':True,'service':'MotionBench','schema':2,'version':VERSION,'contactProtocol':'1.1'}


@app.get('/api/demo')
def get_demo(): return demo_run()


@lru_cache(maxsize=24)
def case_run(slug,mode='auto'):
    from .suite import CASES, case_spans
    records={r[0]:r for r in CASES}
    if slug not in records: raise HTTPException(404,'没有此基准样本。')
    def build(k):
        r=records[k]; s=demo.example(k=='mixed',r[2]); s['name']=r[1]; s['clip']=k
        s['warnings']=['教学合成基准：'+r[6]]; return s
    r=records[slug]; s=build(slug); ref=build(r[3]) if r[3] else None
    labels=case_spans(slug)
    if mode=='annotated' and not labels: raise v.Invalid('此基准没有作者提供的支撑标注；可查看自动结果，或自行标注为新报告。')
    st=v.settings({**demo.SETTINGS,'category':r[4],'loop':r[5],'contactMode':mode,
                   'contactSpans':labels if mode=='annotated' else []},len(s['positions']))
    return {'id':'demo','case':slug,'sample':s,'settings':st,'reference':ref,'fixtureSpans':labels,'report':score(s,st,ref),'review':REVIEW}


@app.get('/api/cases')
def cases_index():
    from .suite import manifest
    return manifest()


@app.get('/api/cases/{slug}')
def cases_get(slug:str,mode:str='auto'): return case_run(slug,mode)


@app.get('/cases',response_class=HTMLResponse)
def cases_page(): return FileResponse(BASE/'static'/'cases.html',media_type='text/html')


@app.get('/api/contact-validation')
def contact_validation_json():
    from .contact_validation import audit
    return audit()


@app.get('/contact-validation',response_class=HTMLResponse)
def contact_validation_page():
    from .contact_validation import view
    return view()


@app.get('/api/benchmark-suite.zip')
def benchmark_suite():
    from .suite import archive
    return Response(archive(), media_type='application/zip',headers={'Content-Disposition':'attachment; filename="motionbench-suite-v1.1.zip"'})


@app.get('/api/examples/{example}')
def example(example:str):
    if example not in ('clean.bvh','faulty.bvh'): raise HTTPException(404,'没有此样例。')
    return Response(demo.bvh(example=='faulty.bvh'),media_type='application/octet-stream',headers={'Content-Disposition':f'attachment; filename="wave-{example}"'})


@app.post('/api/evaluate',status_code=201)
async def evaluate(request:Request):
    data=await body(request)
    return await asyncio.get_running_loop().run_in_executor(app.state.workers,create_run,data)


@app.get('/api/reports')
def list_reports():
    with closing(connect()) as db:
        db.row_factory=sqlite3.Row
        rows=db.execute('''select r.id,r.name,r.clip,r.created,r.overall,r.verdict,r.category,r.review,
                           coalesce(g.version,'motionbench-1.0.0-provisional') as version,
                           coalesce(g.contact_mode,'auto') as contactMode,g.parent_id as parentId
                           from runs r left join run_lineage g on r.id=g.id order by r.created desc,r.rowid desc limit 300''').fetchall()
    return {'items':[{**dict(r),'review':json.loads(r['review']) if r['review'] else REVIEW} for r in rows]}


def check(key):
    if not ID.fullmatch(key): raise HTTPException(404,'找不到该报告。')


@app.get('/api/reports/{key}')
def get_report(key:str):
    if key=='demo': return demo_run()
    check(key)
    with closing(connect()) as db:
        r=db.execute('select r.created,r.payload,r.review,g.parent_id from runs r left join run_lineage g on r.id=g.id where r.id=?',(key,)).fetchone()
    if r is None: raise HTTPException(404,'报告已移除或不存在。')
    return {'id':key,'created':r[0],**unpack(r[1]),'parentId':r[3],'review':json.loads(r[2]) if r[2] else REVIEW}


@app.post('/api/reports/{key}/rescore',status_code=201)
async def rescore_saved(key:str,request:Request):
    check(key); data=await body(request,160*1024)
    return await asyncio.get_running_loop().run_in_executor(app.state.workers,rescore,key,data)


@app.patch('/api/reports/{key}/review')
async def set_review(key:str,request:Request):
    check(key); review=v.review(parse(await body(request,16000)))
    with closing(connect()) as db, db:
        if not db.execute('update runs set review=? where id=?',(json.dumps(review,ensure_ascii=False),key)).rowcount: raise HTTPException(404,'找不到报告。')
    return {'review':review}


@app.delete('/api/reports/{key}')
def remove_report(key:str):
    check(key)
    with closing(connect()) as db, db:
        if not db.execute('delete from runs where id=?',(key,)).rowcount: raise HTTPException(404,'找不到报告。')
    return {'deleted':key}


@app.get('/',response_class=HTMLResponse)
def home(): return FileResponse(BASE/'static'/'index.html',media_type='text/html')


@app.get('/spec',response_class=HTMLResponse)
def spec():
    md=mistune.create_markdown(escape=True,plugins=['table'])
    content=md((BASE/'BENCHMARK.md').read_text(encoding='utf-8'))
    return '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>MotionBench · 评测规范</title><style>
    :root{color-scheme:light}*{box-sizing:border-box}body{margin:0;background:#f6f6f1;color:#202f36;font:16px/1.8 system-ui,"Microsoft YaHei",sans-serif}main{max-width:1060px;margin:auto;padding:28px clamp(16px,4vw,64px) 72px}nav{display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #bacbc5;font:600 13px system-ui;letter-spacing:.08em;padding-bottom:18px;color:#39715e}a{color:#16624c}h1{font-size:clamp(26px,5vw,43px);line-height:1.2}h2{margin-top:44px;border-top:1px solid #ccdad3;padding-top:24px;font-size:22px}h3{font-size:17px}table{display:block;overflow:auto;max-width:100%;border-collapse:collapse;font-size:14px;line-height:1.6}th,td{text-align:left;padding:10px;border:1px solid #ced9d3}th{background:#e7ede7}blockquote{margin:18px 0;background:#e9f0e7;border-left:4px solid #41775b;padding:4px 20px}code{background:#eaece8;padding:1px 4px}li{margin-bottom:5px}</style><main><nav><a href="/">← 返回动作质检台</a><span>MOTIONBENCH / PROTOCOL</span></nav>'''+content+'</main></html>'


app.mount('/static',StaticFiles(directory=BASE/'static',check_dir=False),name='static')

if __name__=='__main__':
    import argparse, uvicorn
    parser=argparse.ArgumentParser(description='启动本机 MotionBench 动作评测工作台')
    parser.add_argument('--port',default=8790,type=int); args=parser.parse_args()
    uvicorn.run(app,host='127.0.0.1',port=args.port,log_level='info')
