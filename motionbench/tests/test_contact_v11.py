"""Synthetic contact protocol controls; source geometry is the oracle, not a report.

Run: python -B -m unittest motionbench.tests.test_contact_v11 -v
An authored support *intention* on these clips is not a measured load, and is not
available for a production upload. Positive and negative should be measured on the
same rig/timebase; no threshold below reads calibration constants from the engine.
"""
import io
import json
import re
import unittest
import zipfile

import numpy as np

from motionbench import demo, suite
from motionbench.engine import evaluate


NEW = ('toe-pivot', 'pivot-drift', 'low-step', 'active-glide', 'plant-drag')


def asset(variant):
    s = demo.example(False, variant=variant)
    # The rule has to work blind to file/clip name, manifest and teaching notes.
    s.update(name='untitled', clip='take', warnings=[])
    return s


def report(s, spans=None):
    settings = {**demo.SETTINGS, 'contactMode':'auto' if spans is None else 'annotated'}
    if spans is not None:
        settings['contactSpans'] = spans
    return evaluate(s, settings)


def dim(r):
    return next(d for d in r['dimensions'] if d['id'] == 'contact')


def mask(r, side):
    return np.asarray(r['overlays']['assessedByLimb'][side+'Foot'], dtype=bool)


def measure(r):
    return r['summary']['contactAssessment']


def toe(s, side='Left'):
    return np.asarray(s['positions'])[:, s['names'].index(side+'ToeBase')]


def authored_span(side, state, a, b, anchor='toe'):
    return dict(side=side, state=state, start=a, end=b, anchor=anchor)


def fixed_issues(r, joint, a, b):
    return [i for i in r['issues'] if i['dimension']=='contact' and i['severity'] in ('warning','critical')
            and i['joint']==joint and i['start']<=b and i['end']>=a]


def bvh_positions(text):
    """Small independent reader for our rigid, single-root fixture grammar.

    Read the hierarchy, units, emitted channel names/order and ALL frames. This
    test deliberately doesn't call the writer's quaternion/FK or use its rig.
    """
    hierarchy, body = text.split('\nMOTION\n')
    tokens = iter(re.findall(r'[^\s{}]+|[{}]', hierarchy))
    def expect(word):
        got = next(tokens)
        if got != word:
            raise AssertionError(f'expected {word}, got {got}')
    joints = []
    def visit(parent):
        name = next(tokens); expect('{'); expect('OFFSET')
        offset = np.array([float(next(tokens)) for _ in range(3)]) * .01
        expect('CHANNELS'); channels = [next(tokens) for _ in range(int(next(tokens)))]
        j = len(joints); joints.append((name, parent, offset, channels))
        for tag in tokens:
            if tag == '}':
                return
            if tag == 'JOINT':
                visit(j)
            elif tag == 'End':
                expect('Site'); expect('{'); expect('OFFSET')
                for _ in range(3): float(next(tokens))
                expect('}')
            else:
                raise AssertionError(tag)
        raise AssertionError('unterminated joint')
    expect('HIERARCHY'); expect('ROOT'); visit(-1)
    if list(tokens):
        raise AssertionError('trailing hierarchy')
    count, time, *rows = body.splitlines(); n = int(count.removeprefix('Frames: '))
    step = float(time.removeprefix('Frame Time: ')); values = np.loadtxt(rows)
    if values.shape != (n, sum(len(ch) for _,_,_,ch in joints)):
        raise AssertionError('declared frames/channels do not match motion data')
    pos = np.empty((n, len(joints), 3)); orientations = []; col = 0
    for j, (_, parent, bind, channels) in enumerate(joints):
        local = np.tile(np.eye(3), (n,1,1)); offset = np.tile(bind, (n,1))
        for ch in channels:
            axis = 'XYZ'.index(ch[0]); v = values[:, col]; col += 1
            if ch.endswith('position'):
                if parent >= 0:
                    raise AssertionError('rigid test fixture exported a translated child')
                offset[:,axis] += .01*v
            else:
                if not ch.endswith('rotation'):
                    raise AssertionError(ch)
                a,b = (axis+1)%3, (axis+2)%3
                r = np.tile(np.eye(3), (n,1,1)); c = np.cos(np.radians(v)); s = np.sin(np.radians(v))
                r[:,a,a] = r[:,b,b] = c; r[:,b,a] = s; r[:,a,b] = -s
                local = local @ r
        if parent < 0:
            pos[:,j] = offset; orientations.append(local)
        else:
            pos[:,j] = pos[:,parent] + np.einsum('tij,tj->ti', orientations[parent], offset)
            orientations.append(orientations[parent] @ local)
    return [v[0] for v in joints], [v[1] for v in joints], pos, step


class FixtureGeometry(unittest.TestCase):
    def test_download_reproduces_all_five_short_rig_clips_in_world_metres(self):
        with zipfile.ZipFile(io.BytesIO(suite.archive())) as z:
            m = json.loads(z.read('manifest.json'))
            cases = {c['file']:c for c in m['cases']}
            self.assertEqual(set(cases), {n for n in z.namelist() if n.endswith('.bvh')})
            self.assertEqual(z.read('active-glide.bvh'), z.read('plant-drag.bvh'))
            for slug in NEW:
                with self.subTest(slug=slug):
                    c = cases[slug+'.bvh']; names, parents, pos, step = bvh_positions(z.read(c['file']).decode())
                    s = asset(slug); self.assertEqual(names, s['names']); self.assertEqual(parents, s['parents'])
                    self.assertEqual(pos.shape, (121,21,3)); self.assertAlmostEqual(step, 1/30, places=10)
                    np.testing.assert_allclose(pos, s['positions'], rtol=0, atol=6e-7)
                    # Real short legs and an unscaled torso: changing a display label or
                    # scaling a standard skeleton cannot satisfy these lengths.
                    for a,b,length in [('LeftUpLeg','LeftLeg',.25), ('LeftLeg','LeftFoot',.25), ('Hips','Spine',.20)]:
                        L = np.linalg.norm(pos[:,names.index(a)]-pos[:,names.index(b)], axis=1)
                        np.testing.assert_allclose(L, length, atol=5e-8)
                    # Truth exists only in the test suite, never in the sampled animation.
                    self.assertNotIn('contactSpans', s)
                    for side in ('left','right'):
                        visited = np.zeros(len(pos), dtype=int)
                        for span in c['contactSpans']:
                            if span['side'] == side:
                                self.assertTrue(0 <= span['start'] <= span['end'] < len(pos))
                                visited[span['start']:span['end']+1] += 1
                        np.testing.assert_array_equal(visited, 1)
            self.assertNotIn('contactSpans', cases['wave.bvh'])

    def test_true_toe_pivot_not_translation_of_an_ankle(self):
        s = asset('toe-pivot'); d = asset('pivot-drift'); p = np.asarray(s['positions']); q = np.asarray(d['positions'])
        foot = p[:,s['names'].index('LeftFoot')]; fixed = toe(s)
        np.testing.assert_allclose(fixed - fixed[0], 0., atol=1e-6)
        self.assertAlmostEqual(fixed[0,1], 0., places=6); self.assertGreater(toe(s,'Right')[:,1].min(), .15)
        # The horizontal ankle lever maintains its radius and turns through 140°.
        v = (foot-fixed)[:,[0,2]]; norms = np.linalg.norm(v,axis=1)
        np.testing.assert_allclose(norms, .105, atol=1e-6)
        self.assertAlmostEqual(np.degrees(np.arccos(np.dot(v[12], v[108])/(norms[12]*norms[108]))), 140., places=3)
        self.assertGreater(np.linalg.norm(foot[108]-foot[12]), .19)
        np.testing.assert_equal(s['rotations'], d['rotations'])
        # The ONLY change in the mate is a bounded root translation; not an unrelated rotation.
        delta = q-p; np.testing.assert_allclose(delta - delta[:,:1], 0., atol=2.1e-6)
        np.testing.assert_allclose(delta[:37], 0., atol=1e-6)
        np.testing.assert_allclose(delta[:,:,1:], 0., atol=1e-6)
        np.testing.assert_allclose(delta[78:,:,0], .16, atol=1e-6)
        self.assertTrue(np.all(np.diff(toe(d)[36:79,0]) > 0))

    def test_low_swing_is_a_real_step_and_drag_occurs_during_a_different_window(self):
        clean, glide, drag = (asset(k) for k in ('low-step','active-glide','plant-drag'))
        np.testing.assert_equal(glide['positions'], drag['positions']); np.testing.assert_equal(glide['rotations'], drag['rotations'])
        p = np.asarray(clean['positions']); np.testing.assert_allclose(np.ptp(p[:,0], axis=0), 0., atol=1e-6)
        for s,a,b,stance in [('Right',12,42,'Left'), ('Left',78,108,'Right')]:
            moving = toe(clean,s)[a:b+1]; other = toe(clean,stance)[a:b+1]
            self.assertAlmostEqual(abs(moving[-1,2]-moving[0,2]), .14, places=6)
            self.assertAlmostEqual(moving[:,1].max(), .016, places=6)
            np.testing.assert_allclose(other-other[0], 0., atol=1e-6)
        for s,distance in [(clean,0.), (drag,.12)]:
            p = toe(s)[48:73]; self.assertAlmostEqual(p[-1,2]-p[0,2], distance, places=6)
            np.testing.assert_allclose(p[:,1], 0., atol=1e-6)


class ContactProtocol(unittest.TestCase):
    def test_explicit_pivot_measures_the_named_world_anchor_even_while_turning(self):
        good, bad = (report(asset(k), suite.case_spans(k)) for k in ('toe-pivot','pivot-drift'))
        self.assertGreater(dim(good)['score'], 95); self.assertLess(dim(bad)['score'], dim(good)['score']-40)
        for r, expected in [(good,0.), (bad,.16)]:
            self.assertTrue(mask(r,'left').all()); self.assertFalse(mask(r,'right').any())
            indices = r['overlays']['anchorsByLimb']['leftFoot'][12:109]
            self.assertEqual(set(indices), {r['overlays']['roles']['leftToe']})
            window = next(w for w in measure(r)['windows'] if w['side']=='left' and w['start']==12 and w['end']==108)
            self.assertAlmostEqual(window['maxDriftM'], expected, places=4)
        self.assertFalse(fixed_issues(good,'LeftToeBase',12,108)); self.assertTrue(fixed_issues(bad,'LeftToeBase',36,78))
        # A deliberately WRONG anchor is not rescued by searching for the slower marker.
        ankle = report(asset('toe-pivot'), [authored_span('left','pivot',12,108,'foot')])
        self.assertEqual(set(ankle['overlays']['anchorsByLimb']['leftFoot'][12:109]), {ankle['overlays']['roles']['leftFoot']})
        self.assertLess(dim(ankle)['score'], dim(good)['score']-40)

    def test_auto_recognizes_the_turn_without_excusing_an_unknown_world_direction_of_drift(self):
        clean, drift = asset('toe-pivot'), asset('pivot-drift')
        # A second presentation of the SAME physical pair: yaw the world frame,
        # offset its origin, and omit optional orientations. Neither the file name,
        # facing axis nor a quaternion channel is itself an observed support label.
        yaw = np.radians(73); c,s = np.cos(yaw),np.sin(yaw)
        rot = np.array([[c,0,s],[0,1,0],[-s,0,c]])
        reframed = [{**clip, 'positions':(np.asarray(clip['positions']) @ rot.T + [2.1,0,-.7]).tolist()}
                    for clip in (clean, drift)]
        for clip in reframed: clip.pop('rotations')
        for pair in [(clean,drift), reframed]:
            good,bad = (report(clip) for clip in pair)
            self.assertGreater(dim(good)['score'], 95); self.assertLess(dim(bad)['score'], dim(good)['score']-40)
            for r in (good,bad):
                self.assertTrue(mask(r,'left')[36:79].all()); self.assertFalse(mask(r,'right').any())
                self.assertEqual(set(r['overlays']['anchorsByLimb']['leftFoot'][36:79]), {r['overlays']['roles']['leftToe']})
            self.assertAlmostEqual(measure(bad)['perSide']['left']['maxDriftM'], .16, places=4)
            self.assertTrue(fixed_issues(bad,'LeftToeBase',36,78))

    def test_low_swing_and_intentional_glide_are_not_fixed_foot_skate(self):
        clean, glide, drag = (report(asset(k), suite.case_spans(k)) for k in ('low-step','active-glide','plant-drag'))
        self.assertGreater(dim(clean)['score'], 95); self.assertGreater(dim(glide)['score'], 95)
        self.assertLess(dim(drag)['score'], dim(glide)['score']-35)
        for r in (clean,glide,drag):
            for side,a,b in [('right',13,41), ('left',79,107)]:
                self.assertFalse(mask(r,side)[a:b+1].any())
                self.assertFalse(fixed_issues(r,side.title()+'ToeBase',a,b))
        self.assertFalse(mask(glide,'left')[48:73].any()); self.assertTrue(mask(drag,'left')[48:73].all())
        self.assertFalse(fixed_issues(glide,'LeftToeBase',48,72)); self.assertTrue(fixed_issues(drag,'LeftToeBase',48,72))
        self.assertEqual(int(mask(clean,'left').sum()+mask(clean,'right').sum()), 184)
        self.assertAlmostEqual(measure(glide)['assessedFraction'], 159/242, places=4)
        self.assertAlmostEqual(measure(drag)['assessedFraction'], 184/242, places=4)

    def test_auto_cannot_read_intent_and_must_not_assess_the_peak_of_each_low_swing(self):
        glide = report(asset('active-glide')); drag = report(asset('plant-drag'))
        # Identity removed; intent alone changed. Only the annotated pair may separate.
        self.assertEqual(dim(glide), dim(drag)); self.assertEqual(measure(glide), measure(drag))
        self.assertEqual(glide['overlays']['contactStates'], drag['overlays']['contactStates'])
        # Rejecting the fast unilateral movement must not quietly 'pass' the take.
        self.assertGreater(measure(drag)['unresolvedMotionFrames'], 0)
        self.assertFalse(mask(glide,'left')[55:66].any()); self.assertIsNone(drag['overall'])
        clean = report(asset('low-step'))
        for side,a,b in [('right',21,33), ('left',87,99)]:
            # Swing is 1.6 cm at most, visibly translating near its apex. Near-floor
            # diagnostics are fine; a scored fixed anchor here would be a false lock.
            self.assertFalse(mask(clean,side)[a:b+1].any()); self.assertFalse(fixed_issues(clean,side.title()+'ToeBase',a,b))
        # Distinguish a useful conservative rule from never measuring any foot at all.
        self.assertTrue(mask(clean,'left')[:12].any()); self.assertTrue(mask(clean,'right')[109:].any())

    def test_blank_nonfixed_or_missing_designated_marker_is_not_a_contact_pass(self):
        s = asset('pivot-drift')
        # Renaming removes the designated toe role but deliberately leaves a perfectly
        # usable moving LeftFoot. The expert did NOT annotate the ankle.
        missing = asset('pivot-drift'); missing['names'][missing['names'].index('LeftToeBase')] = 'marker_16'
        # Explicit swing/glide can cover every frame without specifying ANY fixed anchor.
        nonfixed = [authored_span('left','glide',0,120), authored_span('right','swing',0,120)]
        for sample,spans,labeled in [(s,[],0.), (s,nonfixed,1.), (missing,[authored_span('left','pivot',12,108)],97/242)]:
            with self.subTest(spans=spans):
                r = report(sample,spans)
                self.assertIsNone(dim(r)['score']); self.assertEqual(dim(r)['weight'], 0.); self.assertIsNone(r['overall'])
                self.assertEqual(measure(r)['assessedFraction'], 0.)
                self.assertAlmostEqual(measure(r)['labeledFraction'], labeled, places=4)
                self.assertFalse(mask(r,'left').any()); self.assertFalse(mask(r,'right').any())
                self.assertEqual(r['summary']['flightSegments'], 0)
        self.assertEqual(report(s,[])['overlays']['contactStates']['left'], ['unknown']*121)

    def test_progressive_annotations_measure_only_the_labeled_side_and_time(self):
        s = asset('pivot-drift')
        # The same 16 cm fault can be hidden by labeling ONLY a quiet early period.
        # A local high score may be valid; calling that evidence for the whole take is not.
        quiet = report(s,[authored_span('left','plant',0,11), authored_span('left','pivot',12,30)])
        core = report(s,[authored_span('left','pivot',36,78)])
        full = report(s,suite.case_spans('pivot-drift'))
        self.assertGreater(dim(quiet)['score'], 95); self.assertLess(dim(core)['score'], dim(quiet)['score']-40)
        for r,a,b in [(quiet,0,30),(core,36,78)]:
            expected = np.zeros(121, dtype=bool); expected[a:b+1] = True
            np.testing.assert_array_equal(mask(r,'left'), expected); self.assertFalse(mask(r,'right').any())
            self.assertAlmostEqual(measure(r)['labeledFraction'], (b-a+1)/242, places=4)
            self.assertAlmostEqual(measure(r)['assessedFraction'], (b-a+1)/242, places=4)
            self.assertIsNone(r['overall']); self.assertEqual(r['summary']['flightSegments'], 0)
        self.assertEqual(measure(full)['labeledFraction'], 1.); self.assertAlmostEqual(measure(full)['assessedFraction'], .5, places=4)

    def test_legacy_injected_bilateral_slide_is_not_excluded_for_being_fast(self):
        clean = report(asset(None)); bad = report(asset('slide'))
        self.assertGreater(dim(clean)['score'], 95); self.assertLess(dim(bad)['score'], dim(clean)['score']-50)
        for side in ('left','right'):
            self.assertTrue(mask(bad,side)[29:41].all())
            self.assertTrue(fixed_issues(bad,side.title()+'ToeBase',23,47))
            windows = [w for w in measure(bad)['windows'] if w['side']==side and w['assessed']]
            self.assertAlmostEqual(max(w['maxDriftM'] for w in windows), .26, places=4)


if __name__ == '__main__':
    unittest.main()
