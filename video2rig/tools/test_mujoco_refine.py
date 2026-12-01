"""CPU regression for the opt-in real MuJoCo pass. Run with requirements-mujoco installed."""
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from v2r.mujoco_refine import Observations, _cone, refine, refine_project
from v2r.retime import RigFK, euler_xyz_mat, quat_mat


def clip(T=31):
    # Bent three-bone leg: sole site only on the foot. An unrelated waving arm
    # cannot be used by the solver to repair the sole.
    bones, kps = [], []
    for i, (nm, parent, point, active) in enumerate([
        ('body', -1, [0., 0., .85], False), ('thigh', 0, [0., 0., .80], True),
        ('shin', 1, [0., .15, .45], True), ('foot', 2, [0., 0., .03], False),
        ('arm', 0, [.25, 0., .85], True)]):
        M = np.eye(4); M[:3, 3] = point
        bones.append({'name': nm, 'parent': parent, 'rest': M.tolist(), 'length': .18, 'active': active,
                      'limits': [[-75., 75.], [0., 0.], [-60., 60.]]})
        kps.append({'name':nm,'bone':i, 'type':'head', 'rest_world':point})
    rig = dict(world_matrix=np.eye(4).tolist(), bones=bones, keypoints=kps, center=[0, 0, .45], size=1.)
    G = np.tile(np.eye(4), (T, 1, 1)); t = np.arange(T)
    G[:, 0, 3] = .014 * np.sin(2 * np.pi * t / T); G[:, 2, 3] = -.011
    E = np.zeros((T, 3, 3)); E[:, 2, 0] = .26 * np.sin(t * .3)
    Q = np.zeros((T, 5, 4)); Q[..., 0] = 1.
    Q[:, 4, 0] = np.cos(E[:, 2, 0] / 2); Q[:, 4, 1] = np.sin(E[:, 2, 0] / 2)
    m = dict(G=G, eul=E, quat=Q, kp=RigFK(rig).keypoints(G, Q), fps=np.float64(24.))
    cfg = dict(meters_per_unit=1., ground_z_m=0., total_mass_kg=8., feet={'foot': .03},
               contacts=[dict(point='foot', start=4, end=T-5, state='plant')])
    return rig, m, cfg


class RefineTests(unittest.TestCase):
    def test_contact_improves_but_preserves_unselected_channels(self):
        rig, m, cfg = clip(); out, rep, xml = refine(rig, m, cfg)
        s = rep['segments'][0]; self.assertLess(s['result_drift_mm'], s['source_drift_mm'] * .35)
        self.assertLess(rep['after']['max_proxy_penetration_mm_edited_frames'], rep['before']['max_proxy_penetration_mm_edited_frames'] * .35)
        self.assertGreater(rep['support_interior_samples'], 0); self.assertIn('<mujoco', xml)
        self.assertTrue(np.isfinite(rep['after']['inverse_root_external_force_p90_bw']))
        for which in ('before', 'after'):
            probe = rep[which]['unactuated_root_one_frame']
            self.assertEqual(probe['samples_completed'], rep['support_interior_samples']); self.assertEqual(probe['unstable_samples'], 0)
            self.assertTrue(np.isfinite(probe['com_next_error_p90_mm']))
        self.assertEqual(float(out['fps']), float(m['fps'])); self.assertEqual(set(out), set(m))
        for k in ('G', 'eul', 'quat', 'kp'):
            np.testing.assert_array_equal(out[k][:4], m[k][:4]); np.testing.assert_array_equal(out[k][-4:], m[k][-4:])
        np.testing.assert_array_equal(out['quat'][:, 4], m['quat'][:, 4]); np.testing.assert_array_equal(out['G'][:, :3, :3], m['G'][:, :3, :3])
        np.testing.assert_array_equal(out['eul'][:, :, 1], m['eul'][:, :, 1]); self.assertLessEqual(rep['max_local_channel_change_deg'], 12.00001)
        np.testing.assert_allclose(out['kp'], RigFK(rig).keypoints(out['G'], out['quat']), atol=1e-10)
        np.testing.assert_allclose(euler_xyz_mat(out['eul']), quat_mat(out['quat'][:, [1, 2, 4]]), atol=1e-10)
        json.dumps(rep, allow_nan=False)

    def test_no_contact_preserves_even_deliberate_sliding(self):
        rig, m, cfg = clip(); cfg['contacts'] = []
        out, rep, _ = refine(rig, m, cfg)
        for k in m: np.testing.assert_array_equal(out[k], m[k]); self.assertFalse(np.shares_memory(out[k], m[k]))
        self.assertEqual(rep['support_interior_samples'], 0); self.assertIsNone(rep['after']['net_force_cone_violation_p90_bw'])

    def test_reject_mismatch_cones_invalid_spans_units(self):
        rig, m, cfg = clip()
        for patch_cfg in ({'meters_per_unit': 0}, {'feet': {'missing': .03}}, {'friction': float('nan')},
                          {'contacts': cfg['contacts'] * 2}, {'contacts': [dict(cfg['contacts'][0], start=-1)]},
                          {'contacts': [dict(cfg['contacts'][0], state='glide')]}, {'ground_z_m':True}):
            with self.subTest(patch_cfg=patch_cfg), self.assertRaises((KeyError, ValueError)): refine(rig, m, {**cfg, **patch_cfg})
        for k, v in [('joint_cones_json', '{}'), ('kp', m['kp'] + .04), ('fps', float('nan')), ('eul', m['eul']+.1)]:
            with self.subTest(k=k), self.assertRaises(ValueError): refine(rig, {**m, k:v}, cfg)

    def test_friction_condition_and_analytic_derivative(self):
        c = np.array([[0.,0.,0.], [0.,0.,0.], [.030,.015,.001]])
        v, dv = _cone(c, 24, .7, 9.81); self.assertEqual(v[0], 0.); self.assertGreater(v[1], 0.)
        for j in range(3):
            got, _ = _cone(c + np.outer([0,0,1], np.eye(3)[j] * 1e-8), 24, .7, 9.81)
            np.testing.assert_allclose((got-v)/1e-8, dv[:,j]*24**2/9.81, atol=2e-5)
        u, _ = _cone(np.array([[0., 0., 0.], [0., 0., 0.], [0., 0., -.03]]), 24, .7, 9.81)
        self.assertGreater(u[0], 0.); self.assertEqual(u[1], 0.)

    def test_no_reading_mismatch_or_pixel_invention(self):
        rig, m, cfg = clip(15); k = len(rig['keypoints']); n = len(m['G'])
        cams = {'panel_w':100, 'panel_h':100,'cams':[dict(K=[[45,0,50],[0,45,50],[0,0,1]],R=np.eye(3).tolist(),t=[0,0,2])]}
        uv = np.full((n,1,k,2),50.); w = np.ones((n,1,k)); uv[:,0,2] = np.nan; w[:,0,1] = .2
        # conf_fit is used even if the unused raw peak was confident.
        reading = dict(uv=uv, conf_fit=w, conf=np.ones_like(w)); out, r, _ = refine(rig,m,cfg,studio=cams,reading=reading)
        self.assertEqual(r['image_evidence']['after']['count'], (n - 8) * (k-2))
        self.assertTrue(np.isfinite(out['kp']).all())
        with self.assertRaises(ValueError): Observations(cams, dict(uv=uv[:-1],conf=w), n, k, 1.)

    def test_file_roundtrip_no_overwrite_and_blender_failure(self):
        rig, m, cfg = clip(12); cfg['contacts'] = []
        with tempfile.TemporaryDirectory() as d:
            p = Path(d); src = p/'out'/'raw'; src.mkdir(parents=True)
            np.savez(src/'motion.npz', **m); (p/'rig.json').write_text(json.dumps(rig)); (p/'p.json').write_text(json.dumps(cfg))
            (src/'summary.json').write_text(json.dumps({'status':'forced_preview','forced':True}))
            sha = hashlib.sha256((src/'motion.npz').read_bytes()).digest()
            cmd = [sys.executable, '-m', 'v2r.cli','physics', str(p), 'raw', '--name', 'new', '--profile', str(p/'p.json')]
            subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True)
            dst = p/'out'/'new'; self.assertTrue((dst/'physics.json').exists()); self.assertTrue((dst/'proxy.xml').exists())
            self.assertEqual(json.loads((dst/'summary.json').read_text())['status'], 'forced_preview')
            with np.load(dst/'motion.npz', allow_pickle=False) as z: np.testing.assert_array_equal(z['G'], m['G'])
            with self.assertRaises(FileExistsError): refine_project(p,'raw','new',p/'p.json')
            with self.assertRaises(ValueError): refine_project(p,'raw','../unsafe',p/'p.json')
            with patch('v2r.cli.run_blender', return_value=None), self.assertRaises(RuntimeError):
                refine_project(p,'raw','badexport',p/'p.json',export=True)
            self.assertFalse((p/'out'/'badexport').exists())
            def exporter_only(script, *args, **kwargs):
                if script == 'export_anim.py': (Path(args[2])/'unverified.fbx').write_bytes(b'not a verified FBX')
            with patch('v2r.cli.run_blender', side_effect=exporter_only), self.assertRaisesRegex(RuntimeError, 'readback failed'):
                refine_project(p,'raw','unverified',p/'p.json',export=True)
            self.assertFalse((p/'out'/'unverified').exists()); self.assertEqual(hashlib.sha256((src/'motion.npz').read_bytes()).digest(),sha)


if __name__ == '__main__':
    unittest.main()
