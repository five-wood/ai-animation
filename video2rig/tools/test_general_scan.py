"""Asset-independent regression for reporting and event semantics, not just triangle math."""
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from v2r.general_scan import scan_arrays
from v2r.scan_command import run
from v2r.solid_probe import ConvexShells


def run_scan(tmp, rest, frames, tri=None, mesh=None, ps=None, limit=1000):
    d=Path(tmp);d.mkdir(exist_ok=True)
    tri=np.arange(len(rest),dtype=int).reshape(-1,3) if tri is None else tri
    mesh=np.arange(len(tri)) if mesh is None else np.array(mesh); ps=np.arange(len(tri)) if ps is None else np.array(ps)
    kw=dict(rest=rest,faces=tri,mesh_ids=mesh,local_faces=np.arange(len(tri)),patch_ids=ps,frame_count=len(frames),fps=24.,
            vertices=lambda t:frames[t],source_start=7,out=d,input_sha256='1'*64,asset_sha256='2'*64,candidate_limit=limit)
    rep=scan_arrays(**kw);r=lambda n:json.loads((d/n).read_text());return rep,r('events.json'),r('witnesses.json'),r('frames.json')


def triangle_fixture():
    hit=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[.25,.1,-.2],[.25,.1,.3],[.25,.7,.3]])
    rest=hit.copy();rest[3:,0]+=2.
    return rest,hit


class AuditTests(unittest.TestCase):
    def test_events_are_consecutive_and_replayable(self):
        rest,hit=triangle_fixture(); sequence=[rest.copy(),hit,hit,rest.copy(),hit]
        with tempfile.TemporaryDirectory() as tmp:
            rep,ev,w,rows=run_scan(tmp,rest,sequence,mesh=[0,0],ps=[3,3]);self.assertEqual(rep['native_start'],7)
            self.assertEqual([e['source_span'] for e in ev],[[1,2],[4,4]])
            self.assertEqual([r['new_vs_bind'] for r in rows],[0,1,1,0,1]);self.assertFalse(rep['animation_written']);self.assertFalse(rep['coverage']['continuous_collision_detection'])
            for e in ev:
                self.assertEqual(e['relation'],'penetration');self.assertEqual(e['action'],'diagnose_only')
                self.assertNotEqual(e['target']['patch'], e['subject']);self.assertEqual(e['evidence'][0]['ref'], 'witnesses.json#/'+e['id']);
                row=w[e['id']];peak=row['peak'];self.assertTrue((Path(tmp)/row['source_sample']).is_file());
                bc=np.array(peak['endpoint_barycentric_on_subject_and_target']);fs=np.array(peak['face_ids_global']);tri=sequence[peak['frame']].reshape(-1,3,3)[fs]
                points=np.einsum('sij,sjd->sid',bc,tri); np.testing.assert_allclose(points[0],peak['segment_world'],atol=1e-12);np.testing.assert_allclose(points[1],points[0],atol=1e-12)
    def test_bind_and_changed_overlap_not_whitelisted(self):
        _,hit=triangle_fixture();m=hit.copy();m[3:,0]+=.34
        with tempfile.TemporaryDirectory() as tmp:
            _,ev,_,r=run_scan(tmp,hit,[hit,hit+[10.,-8.,3.],m]);self.assertEqual([x['bind_overlap'] for x in r],[1,1,0]);self.assertEqual([x['changed_vs_bind'] for x in r],[0,0,1]);self.assertIn('abstain',[v['action'] for v in ev])
    def test_scale_and_triangle_order(self):
        rest,hit=triangle_fixture(); seq=[rest,hit,rest];t=np.arange(6).reshape(2,3)
        with tempfile.TemporaryDirectory() as tmp:
            a=run_scan(Path(tmp)/'one',rest,seq,t,mesh=[2,0],ps=[8,7]); b=run_scan(Path(tmp)/'two',rest*100,[(q*100) for q in seq],t[::-1,::-1],mesh=[0,2],ps=[7,8]);self.assertEqual(a[0]['pair_samples_by_class'],b[0]['pair_samples_by_class'])
            signs=lambda es:[(e['source_span'],e['subject'],e['target'],e['action']) for e in es]
            self.assertEqual(signs(a[1]),signs(b[1]));x=np.array(next(iter(a[2].values()))['peak']['segment_world']);y=np.array(next(iter(b[2].values()))['peak']['segment_world'])/100
            self.assertLess(min(np.max(abs(x-y)),np.max(abs(x-y[::-1]))),1e-10)
    def test_coplanar_slide_and_disjoint_projections_have_no_anchor(self):
        v=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[.1,.1,0.],[.8,.1,0.],[.1,.8,0.]])
        seq=[v.copy(),v.copy()];seq[0][3:,2]+=.01;seq[1][3:,0]+=.01
        with tempfile.TemporaryDirectory() as tmp:
            rep,ev,_,_=run_scan(tmp,v,seq);self.assertEqual(ev,[]);self.assertEqual(rep['status'],'no_sampled_findings');self.assertNotIn('pass',rep['status'])
    def test_convex_enclosure_and_open_shell(self):
        v=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.],[.1,.1,.1],[.2,.1,.1],[.1,.2,.1]])
        t=np.array([[0,2,1],[0,1,3],[1,2,3],[2,0,3],[4,5,6]]);m=np.array([0,0,0,0,1])
        for tri in (t,t[:,::-1]):
            found,_=ConvexShells(tri,m,1).find(v);self.assertEqual([(x['inner_mesh'],x['outer_mesh']) for x in found],[(1,0)])
        s=ConvexShells(t[1:],m[1:],1);self.assertEqual(s.eligibility[0],'open_or_unoriented');self.assertEqual(s.find(v)[0],[])
    def test_failed_budget_does_not_commit(self):
        _,hit=triangle_fixture();v=np.concatenate((hit,hit+[.01,0.,0.]));
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError,'candidate_limit'):run_scan(tmp,v,[v],limit=1)
            self.assertFalse((Path(tmp)/'scan.json').exists())
    def test_cli_refuses_overwrite_and_no_success_without_worker(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);src=p/'x.blend';src.write_bytes(b'test');out=p/'out'
            with patch('subprocess.run'), self.assertRaises(FileNotFoundError):run(src,out,blender='not-called')
            self.assertTrue((out/'failure.json').exists()); self.assertFalse((out/'scan.json').exists())
            with self.assertRaises(FileExistsError):run(src,out,blender='not-called')
            self.assertEqual(src.read_bytes(),b'test')

if __name__=='__main__':unittest.main()
