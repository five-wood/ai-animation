"""Small solver-level CPU regression, not an occlusion detector or a real-video score.

From the repository root:
  work/.venv-soft-limits/Scripts/python -B video2rig/tools/test_occlusion_fallback.py -v

Both views of the affected markers can return the *same wrong limb*, at nonzero
weight, for much longer than a short bridge. True local forearm rotation is
constant in two carry fixtures. In a counterexample it really changes and a
visible descendant constrains it. There is no reason to expect reconstruction
of an arbitrary unobserved local excursion. The independent NumPy FK is used to
render the inputs and score outputs only, never to initialise either optimiser.
The paired control is current temporal with adaptive_evidence=False, NOT a
frozen older implementation of adaptive. No assets, files, CUDA or Blender.
"""
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_adaptive_evidence as fixture
from v2r.geom import Cams, Skeleton
from v2r.occlusion import OcclusionFallback, LOW_SUPPORT
from v2r.solve_layered import solve_layered
from v2r.solve import triangulate_all
from v2r.solve_temporal import fit_temporal


T, FPS = 37, 30
INTERIOR = np.arange(9, 28)
CLIP_END = np.arange(16, T)
LOW, HIGH = .035, .95
SEED = 16183
# One CPU thread; equal budgets, and fixed before comparing implementations.
FIT = dict(iters=70, warm_iters=85, device='cpu', verbose=False, initial=None,
           robust_pos=.003, robust_rot=.02, depth_mode='off', depth=None)


def rig_and_cameras():
    r, (shoulder, elbow, tip) = fixture.make_rig()
    upper, lower = (r['keypoints'][j]['bone'] for j in (shoulder, elbow))
    # Two noncollinear markings on the upper arm keep its moving coordinate
    # system observable even when the elbow and distal segment disappear.
    for i, p in enumerate(([.18, .27, .14], [-.14, .37, -.045])):
        m = np.asarray(r['bones'][upper]['rest'])
        r['keypoints'].append(dict(name='upper.surface'+str(i), bone=upper,
                                   type='offaxis', local=p, rest_world=(m[:3,:3] @ p + m[:3,3]).tolist(),
                                   side='L', mirror=-1))
    # An inactive child carries a distinct tip away from the forearm axis. When
    # visible, this marker really does constrain the active parent's rotation.
    head = np.asarray(r['keypoints'][tip]['rest_world'])
    tail = head + [.14, .08, .16]
    child = len(r['bones'])
    r['bones'].append(fixture.bone('distal', lower, head, tail, False))
    leaf = len(r['keypoints'])
    r['keypoints'].append(dict(name='distal.tip', bone=child, type='tail', rest_world=tail.tolist(),
                               side='L', mirror=-1))
    return r, fixture.make_cameras(), (shoulder, elbow, tip, leaf)


def fk_clip(rig, moving_forearm, decoy=False, hidden_peak=0.):
    """Double precision analytic, feasible motion. Camera and fitter see only UV/w/DLT."""
    bones = rig['bones']; rest = np.array([b['rest'] for b in bones])
    rel = [rest[i] if b['parent'] < 0 else np.linalg.solve(rest[b['parent']], rest[i])
           for i, b in enumerate(bones)]
    local_kp = [np.r_[k['local'] if k['type'] == 'offaxis' else
                      [0., bones[k['bone']]['length'] if k['type'] == 'tail' else 0., 0.], 1.]
                for k in rig['keypoints']]
    kp = []
    for f in range(T):
        u = f / (T-1)
        g = fixture.xform(fixture.rz(.22*np.sin(np.pi*u)), [.13*u, -.08*u, .06*np.sin(np.pi*u)])
        # ~55 degrees in upper-arm swivel plus a lift and a moving character.
        az, ax = -.48+.96*u, .28*np.sin(2*np.pi*u)
        lx = .32 + (.62*np.sin(2*np.pi*u) if moving_forearm else 0.)
        if INTERIOR[0] <= f <= INTERIOR[-1]:
            phase = (f-INTERIOR[0]+1) / (len(INTERIOR)+1)
            lx += hidden_peak * np.sin(np.pi*phase)**2
        if decoy:
            # An internally consistent, but different, feasible arm in both cameras.
            # Even the elbow moves away from its true pixels. Neither triangulation
            # quality, implausible length, nor an exact zero confidence gives it away.
            az += .20
            lx += .44+.13*np.sin(3*np.pi*u)
        world = []
        for i, b in enumerate(bones):
            rot = (fixture.rz(az) @ fixture.rx(ax) if i == 1 else
                   fixture.rx(lx) if i == 2 else np.eye(3))
            p = g if b['parent'] < 0 else world[b['parent']]
            world.append(p @ rel[i] @ fixture.xform(rot))
        kp.append([(world[k['bone']] @ p)[:3] for k, p in zip(rig['keypoints'], local_kp)])
    return np.array(kp)


def make_case(name, hidden_peak=0.):
    rig, studio, ids = rig_and_cameras()
    _, elbow, tip, leaf = ids
    desc_visible = name == 'visible_descendant'
    gt = fk_clip(rig, desc_visible, hidden_peak=hidden_peak)
    decoy = fk_clip(rig, desc_visible, decoy=True)
    clean, _ = fixture.project(studio, gt)
    wrong, _ = fixture.project(studio, decoy)
    # 19-frame interior hole (two usable sides), or the final 21 frames (only
    # past anchors). Both are much longer than the pre-existing 220 ms bridge.
    gap = INTERIOR if name == 'interior' else CLIP_END
    weak = [elbow, tip] if desc_visible else [elbow, tip, leaf]
    weak_mask = np.zeros(clean.shape[:-1], bool)
    weak_mask[np.ix_(gap, [0, 1], weak)] = True
    noise = np.random.default_rng(SEED).normal(0., .16, size=clean.shape)
    uv = np.where(weak_mask[...,None], wrong, clean) + noise
    w = np.where(weak_mask, LOW, HIGH)
    X, _ = triangulate_all(Cams(studio), uv, w)
    return rig, studio, ids, gt, uv, w, X, gap, weak


def scores(pred, gt, ids, gap, weak, size):
    _, elbow, tip, leaf = ids
    unit = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)
    want, got = [unit(x[:,tip]-x[:,elbow]) for x in (gt, pred)]
    pos = np.linalg.norm(pred - gt, axis=-1) * 100 / size
    controls = [j for j in range(pos.shape[1]) if j not in weak]
    return dict(direction_deg=float(fixture.angle_deg(got[gap], want[gap]).mean()),
                tip_pct=float(pos[gap,tip].mean()), visible_pct=float(pos[np.ix_(gap, controls)].mean()),
                visible_p90_pct=float(np.percentile(pos[np.ix_(gap, controls)], 90)),
                distal_pct=float(pos[gap,leaf].mean()))


class FullOcclusion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        before = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, before)

    def compare(self, case):
        rig, studio, ids, gt, uv, w, X, gap, weak = make_case(case)
        shoulder, elbow, tip, leaf = ids
        # Ensure we are exercising sustained weak wrong readings in *both* views,
        # not missing ground truth fed in as low-weight triangulated anchors.
        self.assertTrue(np.all(w[np.ix_(gap, [0,1], weak)] == LOW))
        self.assertTrue(np.all(w > 0))
        if case == 'visible_descendant':
            self.assertTrue((w[:,:,leaf] == HIGH).all())
        self.assertGreater(np.linalg.norm(X[gap,tip]-gt[gap,tip],axis=1).mean()/rig['size'], .08)
        u = gt[gap,elbow] - gt[gap,shoulder]
        self.assertGreater(fixture.angle_deg(u[0], u[-1]), 18.)
        self.assertTrue(((uv > 0) & (uv < [studio['panel_w'],studio['panel_h']])).all())
        result = []
        for adaptive in (False, True):
            sol = fit_temporal(rig, studio, uv.copy(), w.copy(), X.copy(), FPS,
                               adaptive_evidence=adaptive, **FIT)
            self.assertTrue(np.isfinite(sol['kp']).all())
            model_len = np.linalg.norm(sol['kp'][:,tip] - sol['kp'][:,elbow], axis=1)
            truth_len = np.linalg.norm(gt[:,tip] - gt[:,elbow], axis=1)
            np.testing.assert_allclose(model_len, truth_len, atol=2e-6)
            result.append(scores(sol['kp'], gt, ids, gap, weak, rig['size']))
        old, new = result
        print(f'\n{case} F{gap[0]}-{gap[-1]} (temporal -> adaptive; affected frames, deg / % rig size): ' +
              ', '.join(f'{k}={old[k]:.3f}->{new[k]:.3f}' for k in new), flush=True)
        # Guard collateral damage before claiming an improvement. A small
        # difference in the optimum or rounding is not a visible-control failure.
        self.assertLess(new['visible_pct'], old['visible_pct']+.10)
        self.assertLess(new['visible_p90_pct'], old['visible_p90_pct']+.25)
        return old, new

    def test_different_hidden_motion_has_identical_inputs(self):
        # The successful carry tests cannot show a unique hidden motion. Hide an
        # actual +/-15 degree local excursion: both feasible truths yield exactly
        # the same complete solver evidence. No optimisation is needed to prove it.
        neg = make_case('interior', -np.deg2rad(15.))
        pos = make_case('interior', +np.deg2rad(15.))
        for a, b in zip(neg[4:7], pos[4:7]):  # post-corruption UV, w and full DLT
            np.testing.assert_array_equal(a, b)
        _, e, t, _ = neg[2]
        peak = INTERIOR[len(INTERIOR)//2]
        a, b = [c[3][peak,t]-c[3][peak,e] for c in (neg, pos)]
        self.assertAlmostEqual(fixture.angle_deg(a, b), 30., places=7)
        self.assertGreater(np.linalg.norm(a-b) / neg[0]['size'], .16)

    def test_offaxis_and_one_view_veto_rotation_fallback(self):
        rig, studio, (_, elbow, tip, leaf), _, uv, w, *_ = make_case('interior')
        sk = Skeleton(rig)
        w[:] = 0.
        w[:, :, elbow] = HIGH     # lower.head moves with upper, not lower
        w[1, 0, leaf] = LOW_SUPPORT  # a single usable descendant is enough
        w[2, 0, tip] = HIGH
        uv[2, 0, tip, 0] = -1.   # outside the panel isn't support
        w[3, 0, -2] = HIGH       # nonzero own offaxis marker on upper
        w[3, :, elbow] = 0.
        mask = OcclusionFallback(sk, studio, uv, w, FPS)
        np.testing.assert_array_equal(mask.gap[:4].numpy(), [[0,1], [0,0], [0,1], [0,1]])
        self.assertEqual(mask.summary['unsupported_ranges_inclusive']['lower'], [[0,0], [2,T-1]])

    def test_whole_clip_and_masked_placeholders_do_not_move_any_bone(self):
        rig, studio, (_, elbow, tip, leaf), _, uv, w, X, *_ = make_case('interior')
        rig['bones'][2]['limits'] = [[20., 50.], [0., 0.], [0., 0.]]  # zero is NOT feasible rest
        uv, w, X = (a[:6].copy() for a in (uv, w, X))
        w[:, :, [tip,leaf]] = LOW
        w[2, :, elbow] = LOW  # a primary missing point too, to exercise stage A depth centring
        dep = np.random.default_rng(8).normal(0, .05, w.shape)
        opts = dict(device='cpu', adaptive_evidence=True, iters=8, warm_iters=8, verbose=False,
                    soft_limits={'weight': 0.})
        saved = tuple(a.copy() for a in (uv, w, X, dep))
        def run(u, x, d, layered):
            if layered:
                return solve_layered(rig, studio, u, w, x, FPS, depth=d, mode='temporal',
                                     primary_re='^upper$', secondary_iters=8, **opts)
            return fit_temporal(rig, studio, u, w, x, FPS, depth=d, **opts)
        for layered in (False, True):
            sol = run(uv, X, dep, layered)
            u2, x2, d2 = uv.copy(), X.copy(), dep.copy()
            missing = (w.max(1) < LOW_SUPPORT)
            np.copyto(u2, -1024., where=missing[:,None,:,None])
            np.copyto(x2, 1.e9, where=missing[...,None])
            np.copyto(d2, -1.e9, where=missing[:,None])
            other = run(u2, x2, d2, layered)
            for key in ('G','eul','kp'):
                np.testing.assert_array_equal(sol[key], other[key])
            np.testing.assert_allclose(other['rep_px'], np.linalg.norm(other['proj'] - u2, axis=-1))
            info = sol['solver_info']
            if layered:
                self.assertEqual(info['check']['primary_eul_max_change_rad'], 0.)
                info = info['stage_b']
            self.assertEqual(info['occlusion_fallback']['whole_clip_bones'], ['lower'])
            np.testing.assert_allclose(np.degrees(sol['eul'][:,1,0]), 20., atol=.03)
        for a, old in zip((uv, w, X, dep), saved):
            np.testing.assert_array_equal(a, old)

    def test_unanchored_cone_and_no_supported_clip(self):
        from v2r.pose_limits import configure_rig
        rig, studio, (_, _, tip, leaf), _, uv, w, X, *_ = make_case('interior')
        rig = configure_rig(rig, 'cone')
        uv, w, X = (a[:4].copy() for a in (uv, w, X))
        w[:, :, [tip, leaf]] = LOW
        opts = dict(device='cpu', adaptive_evidence=True, warm_iters=6, iters=4, verbose=False)
        sol = fit_temporal(rig, studio, uv, w, X, FPS, **opts)
        self.assertIn('joint_cone', rig['bones'][2])
        self.assertTrue(np.isfinite(sol['kp']).all())
        np.testing.assert_allclose(sol['local_rot'][:,1], np.tile(np.eye(3), (4,1,1)), atol=1e-5)
        with self.assertRaisesRegex(ValueError, 'no supported keypoint'):
            fit_temporal(rig, studio, uv, np.full_like(w, LOW), X, FPS, **opts)

    def test_long_interior_carry(self):
        old, new = self.compare('interior')
        self.assertLess(new['direction_deg'], .85*old['direction_deg'])
        self.assertLess(new['tip_pct'], .85*old['tip_pct'])

    def test_clip_end_carry(self):
        old, new = self.compare('clip_end')
        self.assertLess(new['direction_deg'], .85*old['direction_deg'])
        self.assertLess(new['tip_pct'], .85*old['tip_pct'])

    def test_visible_descendant_not_locked(self):
        old, new = self.compare('visible_descendant')
        self.assertLess(new['distal_pct'], 1.)
        self.assertLess(new['distal_pct'], old['distal_pct']+.20)


if __name__ == '__main__':
    unittest.main()
