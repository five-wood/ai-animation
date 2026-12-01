"""Wire-format and scope guardrails. These tests do not touch a service or DB."""
import unittest
from motionbench import validation as v


def simple():
    return dict(name='a',clip='b',fps=30,names=['root','end'],parents=[-1,0],positions=[[[0,0,0],[0,1,0]]]*4)


class InputContract(unittest.TestCase):
    def test_shape_limits_and_precision(self):
        for field,value in [('positions',[[[0,0,0]],[[0,1,0]],[[0,2,0]]]),('positions',[[[0,0,0],[0,1,0]]]*(v.MAX_FRAMES+1)),('fps',0),('fps',True),('parents',[0,1]),('parents',[-1,8])]:
            with self.subTest(field=field),self.assertRaises(v.Invalid): v.sample({**simple(),field:value})
        s=simple(); s['rotations']=[[[1,0,0,0],[0,0,0,.0001]]]*4
        with self.assertRaises(v.Invalid):v.sample(s)

    def test_record_sampling_and_defaults(self):
        s=simple(); s['source']={'format':'bvh','unit':'cm','up':'Z','metersPerUnit':.01,'requestedFps':30,'durationSeconds':.1}
        self.assertEqual(v.sample(s)['source'],s['source']); self.assertIsNone(v.settings({})['floorY'])
        for invalid in [dict(floorY=float('nan')),dict(loop=1),dict(gravity=-9.81),dict(category='unknown')]:
            with self.assertRaises(v.Invalid):v.settings(invalid)

    def test_contact_spans_are_bound_to_the_existing_timebase(self):
        span={'side':'left','state':'pivot','anchor':'toe','start':2,'end':8}
        def normalize(rows,mode='annotated'): return v.settings({'contactMode':mode,'contactSpans':rows},10)
        for bad in ([{**span,'end':10}],[{**span,'start':False}],[{**span,'start':9}],
                    [{**span,'state':'auto'}],[{**span,'anchor':'heel'}],[{**span,'side':'both'}],
                    [span,{**span,'start':8,'end':9}], [], [span]*513):
            with self.subTest(data=type(bad)),self.assertRaises(v.Invalid):normalize(bad)
        with self.assertRaises(v.Invalid):normalize([span],'auto')
        valid=[{**span,'start':9,'end':9},{**span,'side':'right'},span]
        normal=normalize(valid); self.assertEqual(normal['contactSpans'],[{**span,'end':9},{**span,'side':'right'}]);self.assertEqual(valid[2]['end'],8)
        self.assertEqual(normalize([],'auto')['contactSpans'],[])
        self.assertEqual(normalize([{k:value for k,value in span.items() if k!='anchor'}])['contactSpans'][0]['anchor'],'toe')

    def test_missing_rotation_is_not_fabricated(self):
        s=simple(); s['keyStats']={'uniqueTimes':None,'keyCount':'many'}
        r=v.sample(s); self.assertNotIn('rotations',r); self.assertEqual(r['keyStats'],{})
        self.assertNotIn('roles',r); self.assertNotIn('source',r)
