"""End-to-end publisher checks on a small numbered archive; no Blender/browser needed."""
from pathlib import Path
import json
import re
import sys
import tempfile
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from v2r.general_scan import scan_arrays, file_hash
from v2r.scan_review import make_review, validate_extras, read, bind_replay


class FramePage(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup);self.d=d=Path(tmp.name)
        hit=np.array([[0,0,0],[1,0,0],[0,1,0],[.25,.1,-.2],[.25,.1,.3],[.25,.7,.3]],float)
        rest=hit.copy();rest[3:,0]+=2;self.frames=[rest,hit,hit+[.05,.02,.01]]
        face=np.arange(6).reshape(2,3);mi=np.array([0,1]);pa=np.array([5,6]);
        np.savez(d/'topology.npz',faces=face,mesh_ids=mi,patch_ids=pa,rest=rest,face_bone_ids=[0,1]);
        (d/'asset.json').write_text(json.dumps({'meshes':[{'name':'</script><script>injected()'}, {'name':'box'}], 'bones':[{'name':'x'},{'name':'y'}]}),encoding='utf8')
        self.summary=scan_arrays(rest=rest,faces=face,mesh_ids=mi,patch_ids=pa,local_faces=np.array([0,0]),vertices=self.frames.__getitem__,frame_count=3,fps=25.,source_start=9,out=d,input_sha256='1'*64,asset_sha256=file_hash(d/'topology.npz'))
        self.events=read(d/'events.json'); self.w=read(d/'witnesses.json');self.path=d/'review.html'

    def test_standalone_html_and_selected_frame_bindings(self):
        self.assertEqual(make_review(self.d,self.path,vertices=self.frames.__getitem__),1)
        html=self.path.read_text(encoding='utf8'); self.assertNotIn('<script>injected()',html);self.assertNotIn('@@',html)
        packed=json.loads(re.search(r'<script type="application/json" id="data">(.*?)</script>',html,re.S).group(1))
        self.assertEqual(packed['visual']['frameCount'],3);self.assertEqual(len(packed['visual']['frames']),3);self.assertIsNone(packed['plates']);self.assertIsNone(packed['bookmark'])
        r=packed['groups'][0]['rows'][0];e=self.events[0];a,b=e['subject'],e['target']['patch'];self.assertEqual(r[:2],[1,2]);self.assertEqual(r[7:],[a['mesh_id'],a['patch_id'],b['mesh_id'],b['patch_id'],0]);
        self.assertIn('id="whole"',html);self.assertIn('id="detailView"',html);self.assertIn('id="side"',html);self.assertNotRegex(html,r'<script[^>]+src=')

    def test_failed_visual_update_cannot_destroy_old_page(self):
        make_review(self.d,self.path,vertices=self.frames.__getitem__);before=file_hash(self.path)
        with self.assertRaises(FileExistsError):make_review(self.d,self.path,vertices=self.frames.__getitem__)
        with self.assertRaises(ValueError):make_review(self.d,self.path,vertices=lambda t:self.frames[t]+.3,replace=True)
        self.assertEqual(before,file_hash(self.path));self.assertFalse(list(self.d.glob('.review-page-*')))
        alt=self.d/'other.html';alt.write_text('must survive')
        with self.assertRaises(FileExistsError):make_review(self.d,alt,vertices=self.frames.__getitem__,replace=True)
        self.assertEqual(alt.read_text(),'must survive')
        make_review(self.d,self.path,vertices=self.frames.__getitem__,replace=True)

    def test_reordered_fbx_objects_require_exact_bind_and_local_topology(self):
        from types import SimpleNamespace
        d=self.d
        # The native importer may swap two objects. This is an exact ID rebind, not a spatial match.
        with np.load(d/'topology.npz') as top:xyz=top['rest'];faces=top['faces']
        names=['a','b'];ms=lambda ns:[dict(name=n,vertices=3,triangles=1,vertex_offset=3*i,face_offset=i) for i,n in enumerate(ns)]
        (d/'asset.json').write_text(json.dumps({'meshes':ms(names)}),encoding='utf8')
        perm=[3,4,5,0,1,2]; native=SimpleNamespace(meta={'meshes':ms(names[::-1])},rest=xyz[perm],faces=faces.copy(),vertices=lambda t:self.frames[t][perm])
        pose=bind_replay(d,native);np.testing.assert_array_equal(pose(1),self.frames[1]);native.faces[0]=native.faces[0][::-1]
        with self.assertRaisesRegex(ValueError,'triangle mapping'):bind_replay(d,native)

    def test_only_exact_verified_frame_subset_is_allowed(self):
        event=self.events[0];s=self.summary;e=self.events;w=self.w;d=self.d
        with np.load(d/'samples/000001.npz') as z:segments=z['segments'].tolist()
        bm={'label':'sample','frame':1,'events':[event['id']],'segments':segments};ex={'schema':'v2r.frame-review-extras/1','inputs':s['inputs'],'bookmark':bm}
        self.assertEqual(validate_extras(d,s,e,w,ex)[1]['segments'],segments)
        for diff in ({'segments':segments*2},{'segments':(np.asarray(segments)+.2).tolist()},{'frame':0},{'events':['e999999']}):
            with self.subTest(diff=diff),self.assertRaises(ValueError):validate_extras(d,s,e,w,{**ex,'bookmark':{**bm,**diff}})
        with self.assertRaises(ValueError):validate_extras(d,s,e,w,{**ex,'inputs':{}})

if __name__=='__main__':unittest.main()
