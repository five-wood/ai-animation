"""Regression fixtures in metres with known contact, acceleration, timing and pose errors.
Run: python -B -m unittest motionbench.tests.test_engine -v (only Python/NumPy needed).
The contrasts validate rule behavior, not observer agreement or a universal quality scale.
"""
from __future__ import annotations

import json
import unittest
from copy import deepcopy

import numpy as np

from motionbench.engine import evaluate


NAMES = ['Hips','Spine','Head','LeftUpLeg','LeftLeg','LeftFoot','LeftToeBase',
         'RightUpLeg','RightLeg','RightFoot','RightToeBase','LeftArm','LeftHand','RightArm','RightHand']
PARENTS = [-1,0,1,0,3,4,5,0,7,8,9,1,11,1,13]
BIND = np.array([[0,.95,0],[0,1.28,0],[0,1.64,0], [.11,.93,0],[.11,.50,0],[.11,.07,0],[.11,0,.15],
                 [-.11,.93,0],[-.11,.50,0],[-.11,.07,0],[-.11,0,.15], [.21,1.37,0],[.57,1.37,0],[-.21,1.37,0],[-.57,1.37,0]])
SET = dict(category='general',gravity=9.81,floorY=0.,loop=False,style='natural')


def actor(fps=30, n=None, motion=True):
    n = 2*fps+1 if n is None else n
    p = np.broadcast_to(BIND, (n,len(BIND),3)).copy()
    q = np.zeros((n,len(BIND),4)); q[...,3] = 1
    if motion:
        angle = .45*np.sin(np.arange(n)/fps * np.pi)
        p[:,12,0] = BIND[11,0]+.36*np.cos(angle)
        p[:,12,1] = BIND[11,1]+.36*np.sin(angle)
        q[:,11,2], q[:,11,3] = np.sin(angle/2), np.cos(angle/2)
    return dict(name='Test',clip='wave',fps=fps,names=list(NAMES),parents=list(PARENTS),positions=p,rotations=q)


def scores(r):
    return {d['id']:d['score'] for d in r['dimensions']}


def metric(r, dim, name):
    return next(m['value'] for d in r['dimensions'] if d['id']==dim for m in d['metrics'] if name in m['name'])


def curve(r, name):
    return next(c['values'] for c in r['curves'] if c['id']==name)


def eval_(x, ref=None, **setting):
    return evaluate(x,{**SET,**setting},ref)


def jump(fps, g=9.81):
    s = actor(fps,n=2*fps+1,motion=False)
    u = np.arange(len(s['positions']))/fps - .5
    flight_time = .69
    dy = np.where((u>0)&(u<flight_time), .5*g*u*(flight_time-u), 0.)
    s['positions'][:,:,1] += dy[:,None]
    return s


def quad():
    s = actor(motion=False)
    names = ['Pelvis','Spine','Head','LeftHindPaw','RightHindPaw','LeftFrontPaw','RightFrontPaw','Tail']
    bind = [[0,.62,-.22],[0,.67,.30],[0,.85,.56],[.18,0,-.25],[-.18,0,-.25],[.18,0,.37],[-.18,0,.37],[0,.60,-.48]]
    return dict(name='wolf',clip='stand',fps=30,names=names,parents=[-1,0,1,0,0,1,1,0],positions=np.broadcast_to(bind,(len(s['positions']),8,3)).copy())


class Contract(unittest.TestCase):
    def assert_contract(self, r, n, j):
        json.dumps(r, allow_nan=False)
        self.assertEqual(set(r),{'version','overall','verdict','dimensions','issues','curves','overlays','summary','warnings'})
        self.assertEqual(list(scores(r)),['integrity','contact','physics','timing','smoothness','pose','loop','editability','fidelity'])
        vals = [v['weight'] for v in r['dimensions']]
        self.assertTrue(sum(vals) == 0 or abs(sum(vals)-1)<1e-6)
        for v in r['dimensions']:
            self.assertTrue(v['reason']); self.assertTrue(v['description']); self.assertIsInstance(v['metrics'],list)
            self.assertTrue(v['score'] is None or 0<=v['score']<=100)
            if v['score'] is None: self.assertEqual(v['weight'],0)
            for m in v['metrics']:
                self.assertEqual(set(m),{'name','value','unit','note'}); self.assertTrue(m['note'])
        ids = set()
        for c in r['curves']:
            self.assertNotIn(c['id'],ids); ids.add(c['id']); self.assertEqual(len(c['values']),n)
            self.assertTrue(all(x is None or (isinstance(x,(float,int)) and np.isfinite(x)) for x in c['values']))
        self.assertEqual(np.asarray(r['overlays']['com']).shape,(n,3)); self.assertIsInstance(r['overlays']['floorY'], float)
        self.assertTrue(all(isinstance(i,int) and 0<=i<j for i in r['overlays']['roles'].values()))
        for k in ['leftContact','rightContact']:
            self.assertEqual(len(r['overlays'][k]),n); self.assertTrue(all(type(v) is bool for v in r['overlays'][k]))
        for i in r['issues']:
            self.assertTrue(0<=i['start']<=i['end']<n); self.assertIn(i['severity'],{'info','warning','critical'})
            self.assertIn(i['dimension'],scores(r)); self.assertTrue(i['detail'] and i['fix'])

    def test_report_schema_determinism_and_no_mutation(self):
        s=actor(); p=s['positions'].copy(); q=s['rotations'].copy()
        r=eval_(s); self.assert_contract(r,len(p),len(s['names']))
        self.assertEqual(r,eval_(s)); np.testing.assert_equal(s['positions'],p); np.testing.assert_equal(q,s['rotations'])
        self.assertGreater(r['overall'],90); self.assertIsNone(scores(r)['editability']); self.assertIsNone(scores(r)['fidelity'])

    def test_one_to_five_samples_missing_roles_always_strict_json(self):
        for n in (1,2,3,4,5):
            for j in (1,2):
                with self.subTest(n=n,j=j):
                    p=np.zeros((n,j,3)); p[:,0,0]=np.arange(n)/30; s=dict(name='x',clip='x',parents=[-1,0][:j],names=['A','B'][:j],positions=p,fps=30)
                    r=eval_(s,loop=True); self.assert_contract(r,n,j); self.assertIsNone(r['overall'])
                    self.assertIsNone(scores(r)['physics']); self.assertIsNone(scores(r)['contact']); self.assertEqual(r['overlays']['leftContact'],[False]*n)

    def test_static_motion_is_not_a_smoothness_or_general_quality_win(self):
        s=actor(motion=False); r=eval_(s)
        self.assertIsNone(r['overall']); self.assertIsNone(scores(r)['smoothness']); self.assertIsNone(scores(r)['timing'])
        self.assertGreater(scores(r)['contact'],90); self.assertGreater(scores(r)['physics'],90)
        self.assertIsNotNone(eval_(s,category='idle')['overall'])
        sbw=[x for x in curve(r,'supportBW') if x is not None]; np.testing.assert_allclose(sbw,1,atol=1e-6)

    def test_effective_weights_coverage_and_category(self):
        s=actor(); r=eval_(s); plain=scores(r)
        self.assertLess(r['summary']['coverage'],1); self.assertEqual(plain['loop'],None)
        actual=sum(d['score']*d['weight'] for d in r['dimensions'] if d['score'] is not None)
        self.assertAlmostEqual(r['summary']['rawOverall'],actual,places=1)
        rg=eval_(s,category='jump',loop=True)
        self.assertGreater(rg['summary']['profileWeights']['physics'],r['summary']['profileWeights']['physics'])
        self.assertGreater(rg['summary']['profileWeights']['loop'],0); self.assertIsNone(rg['summary']['cap'])


class SemanticsAndSupport(unittest.TestCase):
    def test_mixamo_biped_and_bvh_aliases(self):
        s=actor()
        for kind, names in [('Mixamo',['mixamorig:'+n for n in NAMES]), ('Biped',['Bip01 Pelvis','Bip01 Spine','Bip01 Head','Bip01 L Thigh','Bip01 L Calf','Bip01 L Foot','Bip01 L Toe0','Bip01 R Thigh','Bip01 R Calf','Bip01 R Foot','Bip01 R Toe0','Bip01 L UpperArm','Bip01 L Hand','Bip01 R UpperArm','Bip01 R Hand']),('BVH/humanoid',NAMES)]:
            with self.subTest(kind=kind):
                s['names']=names; r=eval_(s); self.assertEqual(r['summary']['rigType'],kind)
                self.assertEqual(r['overlays']['roles']['leftFoot'],5); self.assertEqual(r['overlays']['roles']['rightKnee'],8)
                self.assertGreater(scores(r)['contact'],90); self.assertEqual(r['summary']['comMethod'],'segment-weighted')

    def test_ambiguous_names_and_supplied_role_override(self):
        s=actor(); s['names'][6]=s['names'][5]; s['names'][10]='unknown'
        r=eval_(s); self.assertNotIn('leftFoot',r['overlays']['roles']); self.assertNotIn('leftToe',r['overlays']['roles']); self.assertIsNone(scores(r)['physics'])
        s['roles']={'leftFoot':5,'leftToe':6,'rightToe':10}; rr=eval_(s); self.assertEqual(rr['overlays']['roles']['leftFoot'],5); self.assertGreater(scores(rr)['physics'],90)

    def test_four_paws_are_needed_to_call_a_flight(self):
        s=quad(); s['positions'][15:43,3:5,1]+=.3
        r=eval_(s,category='idle'); self.assertEqual(r['summary']['rigType'],'quadruped'); self.assertIsNone(scores(r)['pose'])
        self.assertEqual(r['summary']['flightSegments'],0); self.assertTrue(all(r['overlays']['leftContact']))
        self.assertEqual(r['overlays']['roles']['rightHand'],6); self.assertEqual(max(curve(r,'leftFrontContact')),1)
        self.assertTrue(r['overlays']['contactsByLimb']['leftHand'][32]); self.assertFalse(r['overlays']['contactsByLimb']['leftFoot'][32]); self.assertEqual(r['overlays']['anchorsByLimb']['leftHand'][32],5); self.assertEqual(r['overlays']['anchorsByLimb']['leftFoot'][32],-1)

    def test_quad_abbreviations_and_ambiguous_wrist_ankle_rig(self):
        s=quad(); s['names'][3:7]=['paw.HL','paw.HR','paw.FL','paw.FR']; r=eval_(s); self.assertEqual(r['summary']['rigType'],'quadruped'); self.assertEqual(r['overlays']['roles']['leftHand'],5)
        s=actor(); s['names'][13]='TailBase'; r=eval_(s); self.assertEqual(r['summary']['rigType'],'ambiguous-support'); self.assertIsNone(scores(r)['physics']); self.assertIsNone(scores(r)['pose'])
        # A prone human or an ambiguously named four-legged rig: neither justifies two-foot physics.
        s=actor(motion=False); p=s['positions']; p[:,2]=[0,.96,.80]; p[:,12,1]=p[:,14,1]=.02
        r=eval_(s); self.assertEqual(r['summary']['rigType'],'ambiguous-support'); self.assertIsNone(scores(r)['physics'])

    def test_roles_on_separate_unrelated_root_cannot_infer_com(self):
        s=actor(); s['parents'][7]=-1; r=eval_(s); self.assertIsNone(scores(r)['physics']); self.assertNotIn('rightFoot',r['overlays']['roles'])

    def test_sliding_is_measured_after_contact_not_selected_away(self):
        clean=actor(); baseline=eval_(clean); vals=[]
        for distance in (0,.06,.14,.28):
            s=deepcopy(clean); s['positions'][:,:,0]+=np.linspace(0,distance,len(s['positions']))[:,None]
            r=eval_(s); vals.append(scores(r)['contact'])
            self.assertEqual(r['overlays']['leftContact'],baseline['overlays']['leftContact'])
            if distance:
                expected=distance/2; self.assertAlmostEqual(metric(r,'contact','左足支撑水平速度'),expected,places=4)
        self.assertGreater(vals[0],vals[1]); self.assertGreater(vals[1],vals[2]); self.assertGreater(vals[2],vals[3]); self.assertLess(vals[-1],30)

    def test_toe_pivot_does_not_turn_ankle_motion_into_slip(self):
        s=actor(); angle=.58*np.sin(np.arange(len(s['positions']))/30*np.pi)**2
        # Rotate the ankle around the toe; toe is genuinely planted throughout.
        x=.15*np.sin(angle); z=-.15*np.cos(angle)
        s['positions'][:,5,0]=BIND[6,0]+x; s['positions'][:,5,2]=BIND[6,2]+z
        r=eval_(s); self.assertGreater(scores(r)['contact'],95); self.assertAlmostEqual(metric(r,'contact','左足支撑水平速度'),0)

    def test_in_place_gait_is_diagnostic_without_treadmill_speed(self):
        s=actor(); t=np.arange(len(s['positions']))/30
        for side, phase in [(slice(5,7),0),(slice(9,11),np.pi)]:
            wave=np.sin(2*np.pi*t+phase); s['positions'][:,side,1]+=.22*np.maximum(0,wave)[:,None]; s['positions'][:,side,2]+=.16*np.cos(2*np.pi*t+phase)[:,None]
        r=eval_(s,category='locomotion'); self.assertIsNone(scores(r)['contact']); self.assertTrue(any('原地步态' in v for v in r['warnings']))
        self.assertTrue(any(x is not None and x>.1 for x in curve(r,'leftSlip')))

    def test_floor_estimation_and_absolute_penetration_are_not_conflated(self):
        s=actor(); s['positions'][:,:,1]-=.10
        known=eval_(s); inferred=eval_(s,floorY=None)
        self.assertAlmostEqual(inferred['overlays']['floorY'],-.10); self.assertEqual(inferred['summary']['floorSource'],'foot-p05')
        self.assertTrue(any('地面下' in i['title'] for i in known['issues'])); self.assertFalse(any('地面下' in i['title'] for i in inferred['issues']))
        self.assertLess(scores(known)['contact'],scores(inferred)['contact']); self.assertIsNone(known['summary']['cap'])

    def test_only_one_foot_or_entire_clip_airborne_is_not_fitted(self):
        s=jump(30); s['names'][9:11]=['x9','x10']; r=eval_(s); self.assertEqual(0,r['summary']['flightSegments']); self.assertTrue(all(x is None for x in curve(r,'flightAccelG')))
        s=actor(); s['positions'][:,:,1]+=.5; r=eval_(s); self.assertEqual(0,r['summary']['flightSegments']); self.assertIsNone(scores(r)['physics']); self.assertIsNone(scores(r)['contact'])


class DynamicsAndContinuity(unittest.TestCase):
    def test_ballistic_with_nonzero_launch_velocity_and_custom_gravity(self):
        for fps in (24,30,60):
            for g in (4.905,9.81):
                with self.subTest(fps=fps,g=g):
                    r=eval_(jump(fps,g),category='jump',gravity=g)
                    self.assertEqual(r['summary']['flightSegments'],1); self.assertGreater(scores(r)['physics'],95)
                    self.assertAlmostEqual(metric(r,'physics','离地拟合加速度'),-1,places=4)
                    self.assertLess(metric(r,'physics','固定重力轨迹 RMS'),1e-3)
                    for f,v in enumerate(curve(r,'flightResidual')):
                        if v is not None: self.assertFalse(r['overlays']['leftContact'][f]); self.assertIsNone(curve(r,'supportBW')[f])

    def test_hover_vs_writing_off_stylized_or_interacting_actions(self):
        s=actor(); n=len(s['positions']); x=np.arange(n)/30
        rise=np.clip((x-.50)/.10,0,1)*np.clip((1.38-x)/.10,0,1); s['positions'][:,:,1]+=(.23*rise)[:,None]
        r=eval_(s,category='jump'); self.assertEqual(r['summary']['flightSegments'],1); self.assertLess(scores(r)['physics'],35)
        self.assertTrue(any(i['dimension']=='physics' and i['severity']=='warning' for i in r['issues'])); self.assertIsNone(r['summary']['cap'])
        for rule in ({'style':'stylized'},{'category':'interaction'}):
            rr=eval_(s,**rule); self.assertIsNone(scores(rr)['physics']); self.assertEqual(next(d['weight'] for d in rr['dimensions'] if d['id']=='physics'),0)

    def test_negative_required_support_and_no_muscle_claims(self):
        s=actor(fps=60); t=np.arange(len(s['positions']))/60
        upper=[0,1,2,3,7,11,12,13,14]; # marker COM intentionally accelerates downward during an observed stance.
        s['positions'][:,upper,1]+=(.15*np.sin(2*np.pi*2.4*t))[:,None]
        r=eval_(s); self.assertLess(metric(r,'physics','支撑合力最小值'),-.3); self.assertTrue(any('合力出现负值' in i['title'] for i in r['issues']))
        self.assertTrue(any(v is None for v in curve(r,'supportBW'))); self.assertIsNone(r['summary']['cap'])

    def test_rotation_sign_flip_not_an_orientation_error(self):
        ref=actor(); s=deepcopy(ref); s['rotations'][1::2]*=-1
        r=eval_(s,ref); self.assertEqual(scores(r)['smoothness'],100); self.assertEqual(scores(r)['fidelity'],100); self.assertIsNone(r['summary']['cap'])

    def test_single_frame_rotation_pop_is_local_and_capped(self):
        s=actor(); s['rotations'][23,13]=[0,0,np.sin(np.deg2rad(60)),np.cos(np.deg2rad(60))]
        r=eval_(s); self.assertLessEqual(r['overall'],59); self.assertEqual(r['summary']['cap'],59); self.assertGreater(r['summary']['rawOverall'],59)
        self.assertTrue(any(i['severity']=='critical' and i['joint']=='RightArm' and (i['start'],i['end'])==(23,23) for i in r['issues']))
        rr=eval_(s,style='stylized'); self.assertIsNone(rr['summary']['cap']); self.assertLess(scores(rr)['smoothness'],100)

    def test_bone_length_damage_has_a_separate_hard_gate(self):
        s=actor(); s['positions'][19,12,0]+=.50
        r=eval_(s); self.assertEqual(r['summary']['cap'],49); self.assertLess(scores(r)['integrity'],40)
        self.assertTrue(any(i['dimension']=='integrity' and i['start']==19 and i['joint']=='LeftHand' for i in r['issues']))

    def test_monotonic_fast_local_rotation_is_not_an_out_and_back(self):
        s=actor(motion=False); a=np.deg2rad(115)*np.arange(len(s['positions'])); s['rotations'][:,13,0]=np.sin(a/2); s['rotations'][:,13,3]=np.cos(a/2)
        r=eval_(s); self.assertEqual(scores(r)['smoothness'],100); self.assertIsNone(r['summary']['cap'])

    def test_jump_without_a_bracketed_flight_is_only_diagnostic(self):
        r=eval_(actor(),category='jump'); self.assertIsNone(scores(r)['physics']); self.assertTrue(any(v is not None for v in curve(r,'supportBW')))
        self.assertEqual(r['summary']['flightSegments'],0)

    def test_airborne_horizontal_acceleration_is_incompatible_with_a_ballistic_arc(self):
        s=jump(60); t=np.arange(len(s['positions']))/60-.5; span=.69
        # Parabolic Y is exact but introduces an isolated lateral deflection while both feet are in air.
        s['positions'][:,:,2]+=np.where((t>0)&(t<span), .45*np.sin(np.pi*t/span)**2, 0.)[:,None]
        r=eval_(s,category='jump'); self.assertAlmostEqual(metric(r,'physics','离地拟合加速度'),-1,places=4); self.assertGreater(metric(r,'physics','水平匀速拟合 RMS'),9); self.assertLess(scores(r)['physics'],50)

    def test_high_speed_one_way_translation_is_not_reversal_jitter(self):
        s=actor(motion=False); n=len(s['positions']); s['positions'][:,:,0]+=np.arange(n)[:,None]*.14
        r=eval_(s); self.assertEqual(scores(r)['smoothness'],100); self.assertIsNone(r['summary']['cap'])

    def test_periodic_frame_holds_not_continuous_fast_motion_affect_timing(self):
        s=actor(); t=np.arange(len(s['positions'])); x=np.floor(t/2)/30*.01
        s['positions'][:]=BIND; s['positions'][:,:,0]+=x[:,None]*30; s.pop('rotations')
        r=eval_(s); self.assertLess(scores(r)['timing'],40); self.assertTrue(any(i['dimension']=='timing' for i in r['issues']))
        s=actor(motion=False); s['positions'][9:20,:,0]+=np.linspace(0,.2,11)[:,None]; s['positions'][20:,:,0]+=.2
        self.assertEqual(scores(eval_(s))['timing'],100)

    def test_knee_fold_proxy_does_not_accuse_a_straight_leg(self):
        s=actor(); self.assertEqual(scores(eval_(s))['pose'],100)
        # Rotate left lower limb around the knee; lengths unchanged, ~5° internal angle.
        j,k=4,5; rad=np.deg2rad(175.); R=np.array([[np.cos(rad),-np.sin(rad),0],[np.sin(rad),np.cos(rad),0],[0,0,1]])
        for tip in (k,6):
            s['positions'][:,tip]=BIND[j]+R@(BIND[tip]-BIND[j])
        r=eval_(s); self.assertLess(scores(r)['pose'],45); self.assertEqual(scores(r)['integrity'],100); self.assertIsNone(r['summary']['cap'])


class LoopsAndReference(unittest.TestCase):
    def test_travelling_loop_and_endpoint_velocity(self):
        s=actor(); p=s['positions']; p[:,:,2]+=np.arange(len(p))[:,None]/30*.8
        r=eval_(s,loop=True); self.assertGreater(scores(r)['loop'],97); self.assertAlmostEqual(metric(r,'loop','水平根锚净位移'),1.6)
        s['positions'][-1,14,1]+=.22; bad=eval_(s,loop=True); self.assertLess(scores(bad)['loop'],55)
        self.assertIsNone(scores(eval_(s))['loop']); self.assertTrue(any(i['dimension']=='loop' and i['end']==len(p)-1 for i in bad['issues']))

    def test_half_open_cycle_and_rotation_only_seam(self):
        s=actor(n=60); r=eval_(s,loop=True); self.assertGreater(scores(r)['loop'],95)
        s['rotations'][-1,13]=[.55,0,0,np.sqrt(1-.55**2)]; r=eval_(s,loop=True); self.assertLess(scores(r)['loop'],65)

    def test_high_average_cannot_mask_one_severe_but_not_certain_seam(self):
        s=actor(); a=np.linspace(0,1.25,len(s['positions'])); s['rotations'][:,13,0]=np.sin(a/2); s['rotations'][:,13,3]=np.cos(a/2)
        r=eval_(s,loop=True); self.assertGreater(r['overall'],80); self.assertIsNone(r['summary']['cap']); self.assertIn('loop',r['summary']['weakDimensions']); self.assertIn('局部高风险',r['verdict'])

    def test_key_stats_are_source_not_resampling_density(self):
        d=actor(); self.assertIsNone(scores(eval_(d))['editability'])
        for s, keys in [(d,{'keyCount':910,'trackCount':10,'uniqueTimes':91}), (d,{'keyCount':90,'trackCount':10,'uniqueTimes':17})]:
            s['keyStats']=keys; result=scores(eval_(s))['editability']; self.assertTrue(result<50 if keys['keyCount']>100 else result>90)
        d['keyStats']={'keyCount':1000,'trackCount':2,'uniqueTimes':3}; self.assertIsNone(scores(eval_(d))['editability'])

    def test_synchronized_reference_reordering_and_world_displacement(self):
        ref=actor(); s=deepcopy(ref); order=np.arange(len(NAMES))[::-1]; inv=np.argsort(order)
        ref['positions']=ref['positions'][:,order]; ref['rotations']=ref['rotations'][:,order]; ref['names']=[NAMES[i] for i in order]
        ref['parents']=[int(inv[PARENTS[i]]) if PARENTS[i]>=0 else -1 for i in order]
        r=eval_(s,ref); self.assertEqual(scores(r)['fidelity'],100); self.assertEqual(metric(r,'fidelity','世界关节 MPJPE'),0)
        s['positions'][:,:,0]+=.16; neg=eval_(s,ref); self.assertAlmostEqual(metric(neg,'fidelity','根锚世界 RMS'),16); self.assertEqual(metric(neg,'fidelity','去根相对姿态 RMS'),0)
        self.assertLess(scores(neg)['fidelity'],60)

    def test_incompatible_reference_is_na_not_a_zero_or_retarget(self):
        for mode in ['fps','size','name','length','topology','duplicate']:
            with self.subTest(mode=mode):
                s=actor(); ref=deepcopy(s)
                if mode=='fps': ref['fps']=24
                if mode=='size': ref['positions']=ref['positions'][:-1]
                if mode=='name': ref['names'][5]='OtherFoot'
                if mode=='length': ref['positions']*=1.35
                if mode=='topology': ref['parents'][12]=0
                if mode=='duplicate': ref['names'][7]=ref['names'][3]
                r=eval_(s,ref); self.assertIsNone(scores(r)['fidelity']); self.assertTrue(all(v is None for v in curve(r,'referenceError'))); self.assertLess(r['summary']['coverage'],1)

    def test_reference_event_lag_is_not_warped_away(self):
        s=actor(fps=60,motion=False); ref=deepcopy(s); t=np.arange(len(s['positions']))/60
        for obj,shift in [(s,.15),(ref,0.)]:
            a=1.2/(1+np.exp(-(t-.95-shift)/.055)); p=obj['positions']; p[:,12,0]=BIND[11,0]+.36*np.cos(a); p[:,12,1]=BIND[11,1]+.36*np.sin(a)
        equal=eval_(ref,ref); r=eval_(s,ref); self.assertEqual(scores(equal)['fidelity'],100)
        self.assertAlmostEqual(metric(r,'fidelity','可辨主峰时差'),150,delta=17); self.assertLess(scores(r)['fidelity'],90)
        self.assertAlmostEqual(metric(r,'fidelity','主峰速度保留率'),100,delta=1); self.assertGreater(max(curve(r,'leftHandSpeed')),1.); self.assertEqual(max(curve(r,'rightHandSpeed')),0)

    def test_anonymous_rig_is_not_assigned_anatomy(self):
        s=actor(); s['names']=[f'node_{j}' for j in range(len(NAMES))]; r=eval_(s,floorY=None)
        for k in ['physics','pose','contact']: self.assertIsNone(scores(r)[k]); self.assertEqual(r['summary']['floorSource'],'display-only')
        self.assertEqual(set(r['overlays']['roles']),{'root'}); self.assertEqual(r['summary']['comMethod'],'joint-median (overlay)')


if __name__=='__main__':
    unittest.main()
