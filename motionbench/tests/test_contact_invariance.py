"""Contact decisions must come from motion, not names of assets, author notes or stage origin."""
from copy import deepcopy
import unittest
import numpy as np
from motionbench import demo
from motionbench.engine import evaluate


def _contact(r): return next(d for d in r['dimensions'] if d['id']=='contact')


class Invariance(unittest.TestCase):
    def test_rename_and_global_translation_do_not_change_auto_segment_scoring(self):
        s=demo.example(False,'pivot-drift'); opts={**demo.SETTINGS,'contactMode':'auto','contactSpans':[]}
        a=evaluate(s,opts); other=deepcopy(s);other.update(name='unknown_take_6',clip='untitled',warnings=[])
        # Absolute metre coordinates and named file identity are irrelevant; move the plane with the character.
        other['positions']=(np.asarray(s['positions'],float)+[5.3,-2.7,9.1]).tolist(); b=evaluate(other,{**opts,'floorY':-2.7})
        self.assertEqual(_contact(a)['score'],_contact(b)['score'])
        self.assertEqual(a['overlays']['contactStates'],b['overlays']['contactStates'])
        self.assertEqual(a['overlays']['anchorsByLimb'],b['overlays']['anchorsByLimb'])

    def test_measure_real_two_foot_drag_across_rates_with_small_vertical_noise(self):
        # Independent clip conditions: resized body, sub-millimetre floor noise, unequal source/render fps.
        source=demo.example(False); s0=np.asarray(source['positions']); q0=np.asarray(source['rotations']); old_t=np.arange(len(s0))/source['fps']; by_rate=[]
        for fps in (15,30,60):
            t=np.arange(round(old_t[-1]*fps)+1)/fps
            def interp(x): return np.stack([np.interp(t,old_t,v) for v in x.reshape(len(x),-1).T],axis=1).reshape((len(t),)+x.shape[1:])
            p=.61*interp(s0);p[:,:,1]+=(.0007*np.sin(2*np.pi*2.1*t))[:,None]; q=interp(q0);q/=np.linalg.norm(q,axis=2,keepdims=True)
            results=[]
            for distance in (0.,.04,.12):
                x=p.copy();x[:,:,0]+=(np.clip((t-.7)/1.2,0,1)*distance)[:,None]
                sample={**source,'positions':x,'rotations':q,'fps':fps,'name':'different-rig-and-rate'}
                r=evaluate(sample,{**demo.SETTINGS,'contactMode':'auto','contactSpans':[]}); a=r['summary']['contactAssessment'];results.append(_contact(r)['score'])
                self.assertGreater(a['assessedFraction'],.95);self.assertAlmostEqual(a['perSide']['left']['maxDriftM'],distance,places=4)
            self.assertGreater(results[0],results[1]);self.assertGreater(results[1],results[2]);by_rate.append(results)
        np.testing.assert_allclose(by_rate,np.tile(by_rate[0],(3,1)),atol=3.)

    def test_same_continuous_fixed_marker_cannot_erase_drift_by_retyping_it(self):
        s=demo.example(False);p=np.asarray(s['positions']);p[:,:,0]+=np.linspace(0,.16,len(p))[:,None];s['positions']=p
        def go(chunks):
            spans=[dict(side=side,state=st,start=a,end=b,anchor='toe') for side in ('left','right') for a,b,st in chunks]
            return evaluate(s,{**demo.SETTINGS,'contactMode':'annotated','contactSpans':spans})
        single=go([(0,120,'plant')]); chopped=go([(a,min(120,a+9),'plant' if a%20==0 else 'pivot') for a in range(0,121,10)])
        self.assertAlmostEqual(_contact(single)['score'],_contact(chopped)['score'],delta=.2)
        self.assertAlmostEqual(chopped['summary']['contactAssessment']['perSide']['left']['maxDriftM'],.16,places=5)
        self.assertEqual(chopped['overlays']['contactStates']['left'][15],'pivot')

    def test_near_floor_does_not_hide_missing_contact_during_stepping(self):
        # There ARE clear takeoff/landing envelopes in this source. A reviewer labels only the left side.
        # Treating unknown on the right as implicit swing would manufacture flight.
        s=demo.example(False,'flight')
        span=lambda side,state,a,b:dict(side=side,state=state,anchor='toe',start=a,end=b)
        labels=[span('left','plant',0,35),span('left','swing',36,60),span('left','plant',61,120)]
        r=evaluate(s,{**demo.SETTINGS,'category':'jump','contactMode':'annotated','contactSpans':labels})
        self.assertEqual(r['summary']['flightSegments'],0); self.assertIsNone(next(d['score'] for d in r['dimensions'] if d['id']=='physics'))
        self.assertTrue(all(st=='unknown' for st in r['overlays']['contactStates']['right']));self.assertIsNone(r['overall'])
        for name in ('flightAccelG','supportBW'):
            vals=next(c['values'] for c in r['curves'] if c['id']==name);self.assertTrue(all(x is None for x in vals[39:58]))

    def test_authored_support_is_not_force_measurement_on_an_incompatible_plane(self):
        s=demo.example(False);p=np.array(s['positions']);p[:,:,1]+=.45;s['positions']=p
        st={**demo.SETTINGS,'floorY':0.,'contactMode':'annotated','contactSpans':[dict(side=k,state='plant',start=0,end=120,anchor='toe') for k in ('left','right')]}
        r=evaluate(s,st);self.assertIsNone(r['overall']);self.assertIsNone(next(x['score'] for x in r['dimensions'] if x['id']=='physics'))
        self.assertTrue(any(i['dimension']=='contact' and '地面' in i['title'] for i in r['issues']));self.assertTrue(all(x is None for x in next(c['values'] for c in r['curves'] if c['id']=='supportBW')))
        # Kinematics can still say the requested marker did not drift in XZ.
        self.assertAlmostEqual(r['summary']['contactAssessment']['perSide']['left']['maxDriftM'],0.)

    def test_author_intent_information_never_leaks_into_auto(self):
        g=demo.example(False,'active-glide');d=demo.example(False,'plant-drag');self.assertEqual(g['positions'],d['positions']);self.assertEqual(g['rotations'],d['rotations'])
        opts={**demo.SETTINGS,'contactMode':'auto','contactSpans':[]}
        a=evaluate(g,opts); b=evaluate(d,opts,demo.example(False,'low-step'))
        # A synchronized pose reference may change fidelity, NEVER the fixed-foothold score or states.
        # Adding fidelity legitimately changes normalized weights, not the metric itself.
        for field in ('score','reason','metrics'): self.assertEqual(_contact(a)[field],_contact(b)[field])
        self.assertEqual(a['overlays']['contactStates'],b['overlays']['contactStates'])
        self.assertEqual(a['summary']['contactAssessment']['assessedFraction'],b['summary']['contactAssessment']['assessedFraction'])
