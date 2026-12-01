"""Integration tests with real HTTP over a throwaway loopback port and sqlite file."""
from __future__ import annotations
import json, os, tempfile, threading, time, unittest
from http.client import HTTPConnection
from pathlib import Path
from unittest.mock import patch
import socket
import uvicorn
from motionbench import demo
from motionbench.server import app


class Api(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory(); cls.env=patch.dict(os.environ,{'MOTIONBENCH_DB':str(Path(cls.temp.name)/'tests.db')}); cls.env.start()
        sock=socket.socket(); sock.bind(('127.0.0.1',0)); cls.port=sock.getsockname()[1]
        cls.server=uvicorn.Server(uvicorn.Config(app,host='127.0.0.1',port=cls.port,log_level='error'))
        cls.thread=threading.Thread(target=lambda:cls.server.run(sockets=[sock]),daemon=True); cls.thread.start()
        for _ in range(150):
            if cls.server.started: break
            if not cls.thread.is_alive(): raise RuntimeError('Test server died during startup')
            threading.Event().wait(.02)
        if not cls.server.started: raise RuntimeError('Test server did not become ready')

    @classmethod
    def tearDownClass(cls):
        cls.server.should_exit=True; cls.thread.join(5); cls.env.stop(); cls.temp.cleanup()

    def req(self,method,path,payload=None,headers=None):
        conn=HTTPConnection('127.0.0.1',self.port,timeout=10)
        try:
            body=json.dumps(payload,ensure_ascii=False).encode() if payload is not None else None
            conn.request(method,path,body,{'content-type':'application/json',**(headers or {})}); res=conn.getresponse(); data=res.read()
            return res.status,json.loads(data) if res.getheader('content-type','').startswith('application/json') else data
        finally: conn.close()

    def test_review_history_and_delete(self):
        faulty,clean=demo.example(),demo.example(False)
        s,doc=self.req('POST','/api/evaluate',{'sample':faulty,'settings':demo.SETTINGS,'reference':clean}); self.assertEqual(s,201,doc)
        key=doc['id']; self.assertEqual(len(doc['report']['dimensions']),9); self.assertEqual(doc['report']['input']['reference']['frames'],121)
        s,row=self.req('GET','/api/reports/'+key); self.assertEqual(s,200); self.assertEqual(row['sample']['positions'][5],faulty['positions'][5]); self.assertEqual(row['reference']['clip'],'Wave')
        s,out=self.req('GET','/api/reports'); self.assertIn(key,[i['id'] for i in out['items']])
        s,rev=self.req('PATCH',f'/api/reports/{key}/review',{'decision':'repair','minutes':11,'note':'修 53 帧跳变'}); self.assertEqual(s,200,rev)
        _,updated=self.req('GET','/api/reports/'+key); self.assertEqual(updated['review']['minutes'],11); self.assertEqual(updated['report']['overall'],doc['report']['overall'])
        self.assertEqual(self.req('DELETE','/api/reports/'+key)[0],200); self.assertEqual(self.req('GET','/api/reports/'+key)[0],404)

    def test_demo_spec_and_downloads(self):
        self.assertEqual(self.req('GET','/api/health')[1]['service'],'MotionBench')
        s,out=self.req('GET','/api/demo'); self.assertEqual(s,200,out); self.assertEqual(out['id'],'demo'); self.assertEqual(len(out['sample']['positions']),121)
        for v in ('clean','faulty'):
            s,data=self.req('GET','/api/examples/'+v+'.bvh'); self.assertEqual(s,200); self.assertIn(b'Frames: 121',data)
        s,data=self.req('GET','/spec'); self.assertEqual(s,200); self.assertIn('评测'.encode(),data)
        s,blob=self.req('GET','/api/benchmark-suite.zip'); self.assertEqual(s,200)
        import io, zipfile
        with zipfile.ZipFile(io.BytesIO(blob)) as z:
            m=json.loads(z.read('manifest.json')); self.assertEqual(m['version'],'1.1')
            files={c['file'] for c in m['cases']}
            self.assertTrue({'wave.bvh','slide.bvh','pop.bvh','flight.bvh','hover.bvh','seam.bvh','mixed.bvh','toe-pivot.bvh','pivot-drift.bvh','low-step.bvh','active-glide.bvh','plant-drag.bvh'}<=files)
            for c in m['cases']: self.assertIn(b'MOTION',z.read(c['file']))
        code,cases=self.req('GET','/api/cases'); self.assertEqual(code,200); self.assertEqual(cases,m)
        _,pa=self.req('GET','/api/cases/toe-pivot'); self.assertEqual(pa['settings']['contactMode'],'auto'); self.assertEqual(pa['settings']['contactSpans'],[]); self.assertTrue(pa['fixtureSpans'])
        code,pm=self.req('GET','/api/cases/toe-pivot?mode=annotated'); self.assertEqual(code,200,pm); self.assertEqual(pm['settings']['contactMode'],'annotated'); self.assertTrue(pm['settings']['contactSpans']);self.assertEqual(pa['report']['input']['candidate']['sha256'],pm['report']['input']['candidate']['sha256'])
        self.assertEqual(self.req('GET','/api/cases/wave?mode=annotated')[0],422)
        code,pop=self.req('GET','/api/cases/pop'); self.assertEqual(code,200); self.assertEqual(pop['case'],'pop')
        self.assertTrue(any(i['start'] <= 53 <= i['end'] and i['severity']=='critical' for i in pop['report']['issues']))
        self.assertEqual(self.req('GET','/api/cases/missing')[0],404)
        self.assertEqual(self.req('DELETE','/api/reports/demo')[0],404)

    def test_rescore_creates_child_preserves_review_and_source(self):
        raw={'sample':demo.example(True),'reference':demo.example(False),'settings':demo.SETTINGS}
        code,doc=self.req('POST','/api/evaluate',raw); self.assertEqual(code,201,doc); parent=doc['id']
        note={'decision':'repair','minutes':16,'note':'本次父评判保留'}; self.assertEqual(self.req('PATCH',f'/api/reports/{parent}/review',note)[0],200)
        _,original=self.req('GET','/api/reports/'+parent)
        st={**original['settings'],'contactMode':'annotated','contactSpans':[dict(side='right',state='plant',anchor='toe',start=15,end=55)]}
        code,out=self.req('POST',f'/api/reports/{parent}/rescore',{'settings':st}); self.assertEqual(code,201,out); child=out['id']; self.assertNotEqual(parent,child)
        self.assertEqual(out['parentId'],parent); self.assertEqual(out['report']['lineage']['parentVersion'],original['report']['version']); self.assertEqual(out['review']['decision'],'unreviewed')
        _,reopened=self.req('GET','/api/reports/'+child); self.assertEqual(reopened['sample'],original['sample']); self.assertEqual(reopened['reference'],original['reference']); self.assertEqual(reopened['settings']['contactSpans'],st['contactSpans'])
        for input_ in ('candidate','reference'):
            self.assertEqual(out['report']['input'][input_]['sha256'],original['report']['input'][input_]['sha256'])
        _,after=self.req('GET','/api/reports/'+parent); self.assertEqual(original,after); self.assertEqual(after['review'],note)
        _,lst=self.req('GET','/api/reports'); item=next(i for i in lst['items'] if i['id']==child); self.assertEqual(item['parentId'],parent); self.assertEqual(item['contactMode'],'annotated')
        before=len(lst['items']); bad={**st,'contactSpans':[{**st['contactSpans'][0],'end':len(raw['sample']['positions'])}]}
        self.assertEqual(self.req('POST',f'/api/reports/{parent}/rescore',{'settings':bad})[0],422)
        self.assertEqual(self.req('POST',f'/api/reports/{parent}/rescore',{'settings':st,'sample':raw['sample']})[0],422)
        self.assertEqual(self.req('POST','/api/reports/00000000000000000000000000000000/rescore',{'settings':st})[0],404)
        self.assertEqual(len(self.req('GET','/api/reports')[1]['items']),before)
        # Deleting an old report must not cascade to other saved reports.
        self.assertEqual(self.req('DELETE','/api/reports/'+parent)[0],200); self.assertEqual(self.req('GET','/api/reports/'+child)[0],200)
        self.assertEqual(self.req('DELETE','/api/reports/'+child)[0],200)

    def test_contact_validation_is_read_only_and_separates_intent(self):
        before=self.req('GET','/api/reports')[1]
        code,page=self.req('GET','/contact-validation');self.assertEqual(code,200,page);self.assertIn('漏判足帧'.encode(),page)
        code,out=self.req('GET','/api/contact-validation');self.assertEqual(code,200,out);self.assertEqual(len(out['cases']),5);self.assertEqual(out['micro']['counts']['labeled'],5*2*121)
        m={r['case']:r for r in out['cases']};self.assertEqual(m['active-glide']['autoScore'],m['plant-drag']['autoScore']);self.assertNotEqual(m['active-glide']['annotatedScore'],m['plant-drag']['annotatedScore'])
        self.assertEqual(self.req('GET','/api/reports')[1],before)

    def test_reject_invalid_without_saving(self):
        _,before=self.req('GET','/api/reports'); asset=demo.example(); asset['parents'][0]=0
        s,out=self.req('POST','/api/evaluate',dict(sample=asset)); self.assertEqual(s,422,out)
        asset['parents'][0]=-1; asset['positions'][0][0][0]=float('nan'); self.assertEqual(self.req('POST','/api/evaluate',dict(sample=asset))[0],422)
        self.assertEqual(self.req('POST','/api/evaluate',{},headers={'origin':'https://other.example'})[0],403)
        self.assertEqual(self.req('POST','/api/evaluate',{},headers={'content-type':'text/plain'})[0],415)
        _,after=self.req('GET','/api/reports'); self.assertEqual(before,after)


if __name__=='__main__': unittest.main()
