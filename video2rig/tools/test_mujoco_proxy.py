"""Standalone CPU regression. Run: python video2rig/tools/test_mujoco_proxy.py

Requires mujoco==3.3.7, NumPy and SciPy; no torch, renderer, assets, or simulator
service. If the two local work/ fixtures exist, check their real frames as well.
"""
from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as Rot

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'video2rig'))
from v2r.mujoco_proxy import Proxy


def tf(euler, t, scale=1.0):
    out = np.eye(4)
    out[:3, :3] = scale * Rot.from_euler('xyz', euler).as_matrix()
    out[:3, 3] = t
    return out


def synthetic():
    # Two interleaved trees, an active source root, a fixed intermediate, and
    # one zero-length active helper with an off-axis site but no capsule mass.
    parents = [-1, -1, 0, 1, 2, 4, 5, 3, 2]
    lengths = [18, 12, 16, 5, 11, 11, 6, 0, .0001]
    bones = [dict(name=f'b{i}', parent=p, active=i in (1, 2, 5, 7), deform=i != 7,
                  length=l, rest=tf([.13*i, -.27*i, .31*i],
                                    [.3 + i, (-1)**i * 2*i, 4 - .4*i]).tolist())
             for i, (p, l) in enumerate(zip(parents, lengths))]
    return dict(bones=bones, size=1.12,
                world_matrix=tf([.77, -.43, .28], [.14, -.33, .65], .01).tolist(),
                keypoints=[dict(name='toes/fixed', bone=6, type='tail', tail_len=3.4),
                           dict(name='Pivot', bone=2, type='head'),
                           dict(name='whole tail', bone=4, type='tail'),
                           dict(name='aux skin', bone=7, type='offaxis', local=[1.3, -.34, .9]),
                           dict(name='side skin', bone=3, type='offaxis', local=[-1.2, .22, 3.9]),
                           dict(name='first root', bone=0, type='head'),
                           dict(name='second root', bone=1, type='head')])


def make(rig, **kw):
    opts = dict(meters_per_unit=2.5, ground_z_m=-2., feet={}, total_mass_kg=7.)
    opts.update(kw)
    return Proxy(rig, **opts)


def sample(rig):
    q = np.zeros((len(rig['bones']), 4))
    q[:, 0] = -1  # -identity is a valid inactive rotation
    active = [i for i, b in enumerate(rig['bones']) if b['active']]
    if active:
        rng = np.random.default_rng(41)
        q[active] = Rot.from_rotvec(rng.normal(size=(len(active), 3))).as_quat(scalar_first=True)
    G = tf([.51, -1.24, .77], [3.1, -1.4, 2.7])
    return G, q


def source_fk(rig, G, q):
    """Independent video2rig recurrence: full raw 4x4s (no polar repair/welding)."""
    W = np.asarray(rig['world_matrix'])
    bones = rig['bones']
    M = np.array([b['rest'] for b in bones])
    arm = []
    for i, b in enumerate(bones):
        p = b['parent']
        r = np.eye(4)
        r[:3, :3] = Rot.from_quat(q[i], scalar_first=True).as_matrix()
        base = (np.linalg.inv(W) @ G @ W) if p < 0 else (arm[p] @ np.linalg.inv(M[p]))
        arm.append(base @ M[i] @ r)
    result = []
    for k in rig['keypoints']:
        i = k['bone']
        local = {'head': [0, 0, 0], 'tail': [0, k.get('tail_len', bones[i]['length']), 0],
                 'offaxis': k.get('local')}[k['type']]
        result.append((W @ arm[i] @ [*local, 1.0])[:3])
    return np.array(result)


class ProxyTest(unittest.TestCase):
    def test_native_model_fk_and_roundtrip(self):
        rig = synthetic()
        p = make(rig)
        self.assertIsInstance(p.model, mujoco.MjModel)
        self.assertIsInstance(p.data, mujoco.MjData)
        self.assertEqual(p.kp_names, [k['name'] for k in rig['keypoints']])
        self.assertEqual(p.kp_sites.dtype.kind, 'i')
        self.assertEqual(p.size_m, rig['size'] * 2.5)
        np.testing.assert_array_equal(p.float_dof, np.arange(6))
        np.testing.assert_array_equal(p.translation_dofs, np.arange(3))
        self.assertEqual(set(p.bone_dofs), {1, 2, 5, 7})
        self.assertEqual(p.model.nv, 6 + 3 * 4)
        self.assertEqual(p.model.nq, 7 + 4 * 4)
        # Compiled IDs of the joints differ from source order on this fixture.
        self.assertEqual(sorted(d for s in p.bone_dofs.values() for d in range(s.start, s.stop)),
                         list(range(6, p.model.nv)))
        G, q = sample(rig)
        state = p.pose(G, 1.7 * q)
        np.testing.assert_allclose(state[:3], G[:3, 3] * 2.5)
        p.set_pose(state)
        np.testing.assert_allclose(p.points(), source_fk(rig, G, q) * 2.5, atol=3e-13, rtol=0)
        G1, q1 = p.decode(state)
        np.testing.assert_allclose(G1, G, atol=2e-15)
        np.testing.assert_allclose(abs((q * q1).sum(axis=1)), 1., atol=2e-15)
        np.testing.assert_allclose(q1[[0, 3, 4, 6, 8]], np.tile([1, 0, 0, 0], (5, 1)))
        np.testing.assert_allclose(p.pose(G1, q1), state, atol=2e-15)
        # No Python FK callback / custom assets needed after saving the XML.
        m = mujoco.MjModel.from_xml_string(p.xml)
        d = mujoco.MjData(m)
        d.qpos[:] = state
        mujoco.mj_forward(m, d)
        np.testing.assert_allclose(p.points(), d.site_xpos[p.kp_sites], atol=1e-14)
        mujoco.mj_step(m, d)
        self.assertTrue(np.isfinite(d.qpos).all() and np.isfinite(d.qacc).all())

    def test_float32_nonorthogonal_rest(self):
        rig = synthetic()
        M = np.asarray(rig['bones'][2]['rest'], dtype=np.float32)
        M[:3, 0] *= 1.000028  # actual lizard max singular-value deviation: 2.93e-5
        M[:3, 1] += .000015 * M[:3, 2]
        rig['bones'][2]['rest'] = M.tolist()
        p = make(rig)
        G, q = sample(rig)
        p.set_pose(p.pose(G, q))
        np.testing.assert_allclose(p.points(), source_fk(rig, G, q) * 2.5, atol=3e-5*p.size_m, rtol=0)

    def test_jacobians_velocity_frames_and_subtree_com(self):
        rig = synthetic()
        p = make(rig)
        G, q = sample(rig)
        state = p.pose(G, q)
        p.set_pose(state)
        mass = p.model.body_mass
        self.assertAlmostEqual(mass.sum(), 7.)
        np.testing.assert_allclose(p.com(), (p.data.xipos * mass[:, None]).sum(0) / mass.sum(), atol=1e-14)
        points = np.stack([p.jac_point(n) for n in p.kp_names])
        com = p.jac_com()
        expected = np.concatenate([points, com[None]])
        np.testing.assert_allclose(expected[:, :, :3], np.tile(np.eye(3), (len(expected), 1, 1)), atol=1e-14)
        eps = 1e-6
        for j in range(p.model.nv):
            dx = np.eye(p.model.nv)[j]
            vals = []
            for dt in (eps, -eps):
                step = state.copy()
                mujoco.mj_integratePos(p.model, step, dx, dt)
                p.set_pose(step)
                vals.append(np.vstack([p.points(), p.com()]))
            np.testing.assert_allclose((vals[0] - vals[1]) / (2*eps), expected[:, :, j], atol=4e-9, rtol=0)
        # Explicit body-rate convention: free angular and ball velocities
        # right-multiply the CURRENT orientation, whereas free xyz is world m/s.
        vel = np.linspace(-.9, 1.2, p.model.nv)
        step, dt = state.copy(), .13
        mujoco.mj_integratePos(p.model, step, vel, dt)
        G1, q1 = p.decode(step)
        np.testing.assert_allclose((G1[:3, 3] - G[:3, 3]) * 2.5, dt * vel[:3], atol=1e-14)
        np.testing.assert_allclose(G1[:3, :3], G[:3, :3] @ Rot.from_rotvec(dt*vel[3:6]).as_matrix(), atol=1e-14)
        for i, dofs in p.bone_dofs.items():
            before = Rot.from_quat(q[i], scalar_first=True)
            actual = Rot.from_quat(q1[i], scalar_first=True)
            wanted = before * Rot.from_rotvec(dt * vel[dofs])
            np.testing.assert_allclose(actual.as_matrix(), wanted.as_matrix(), atol=1e-14)

    def test_contacts_mass_and_no_self_collisions(self):
        rig = synthetic()
        feet = {'toes/fixed': .65, 'aux skin': .8}  # deliberately overlapping spheres
        p = make(rig, feet=feet, ground_z_m=2., friction=.42)
        m, d = p.model, p.data
        self.assertEqual(m.opt.cone, mujoco.mjtCone.mjCONE_ELLIPTIC)
        self.assertEqual(m.npair, 2)
        self.assertEqual(d.ncon, 2)
        pairs = {frozenset(c.geom) for c in d.contact}
        self.assertEqual(pairs, {frozenset([p.ground_geom, gid]) for gid in p.foot_geoms.values()})
        self.assertEqual(set(feet), set(p.foot_geoms))
        for name, geom in p.foot_geoms.items():
            center = p.points()[p.kp_names.index(name)]
            np.testing.assert_allclose(d.geom_xpos[geom], center, atol=1e-15)
            self.assertAlmostEqual(m.geom_size[geom, 0], feet[name])
            self.assertAlmostEqual(m.geom_friction[geom, 0], .42)
        self.assertAlmostEqual(m.geom_friction[p.ground_geom, 0], .42)
        for c in d.contact:
            np.testing.assert_allclose(c.friction[:2], [.42, .42])
        # Foot mass cannot silently bias COM when its size changes. Neither
        # tiny length gets a capsule, even the active helper, which keeps a DOF.
        capsule = m.geom_type == mujoco.mjtGeom.mjGEOM_CAPSULE
        self.assertEqual(capsule.sum(), 7)
        self.assertAlmostEqual(m.body('bone_7').mass.item(), 7e-6)
        nofeet = make(rig, feet={}, ground_z_m=2.)
        self.assertEqual(nofeet.data.ncon, 0)
        np.testing.assert_allclose(p.com(), nofeet.com(), atol=1e-15)
        np.testing.assert_allclose(p.model.body_mass, nofeet.model.body_mass, atol=1e-15)

    def test_no_active_bones(self):
        rig = synthetic()
        for b in rig['bones']:
            b['active'] = False
        p = make(rig)
        self.assertEqual(p.model.nv, 6)
        self.assertEqual(p.bone_dofs, {})
        G, q = sample(rig)
        state = p.pose(G, q)
        p.set_pose(state)
        np.testing.assert_allclose(p.points(), source_fk(rig, G, q) * 2.5, atol=3e-13, rtol=0)
        np.testing.assert_allclose(p.decode(state)[1][:, 0], 1.)

    def test_reject_invalid_input(self):
        # Reject bad transformations instead of letting scipy project shear,
        # singularity, or a left-handed basis into a plausible-looking pose.
        for source in ('world_matrix', 'rest', 'G'):
            for flaw in ('shear', 'reflection', 'nonuniform', 'singular', 'non-affine', 'non-finite'):
                with self.subTest(source=source, flaw=flaw):
                    rig = synthetic()
                    G, q = sample(rig)
                    m = np.array(rig['world_matrix'] if source == 'world_matrix' else
                                 rig['bones'][1]['rest'] if source == 'rest' else G)
                    if flaw == 'shear':
                        m[:3, 0] += .07 * m[:3, 1]
                    elif flaw == 'reflection':
                        m[:3, :3] *= -1
                    elif flaw == 'nonuniform':
                        m[:3, 0] *= 1.1
                    elif flaw == 'singular':
                        m[:3, 2] = 0
                    elif flaw == 'non-affine':
                        m[3, 1] = .12
                    else:
                        m[1, 0] = np.nan
                    with self.assertRaises(ValueError):
                        if source == 'rest':
                            rig['bones'][1]['rest'] = m
                            make(rig)
                        elif source == 'world_matrix':
                            rig['world_matrix'] = m
                            make(rig)
                        else:
                            make(rig).pose(m, q)
        base = synthetic()
        for group, i, key, val in [('bones', 0, 'parent', 1), ('bones', 1, 'parent', 1),
                                    ('bones', 0, 'parent', -2), ('bones', 1, 'parent', 1.5),
                                    ('bones', 1, 'name', 'b0'), ('bones', 1, 'length', -1),
                                    ('keypoints', 1, 'name', 'toes/fixed'), ('keypoints', 0, 'bone', 100),
                                    ('keypoints', 0, 'type', 'unknown'), ('keypoints', 3, 'local', [1, 2])]:
            with self.subTest(group=group, key=key, value=val), self.assertRaises(ValueError):
                rig = deepcopy(base)
                rig[group][i][key] = val
                make(rig)
        for kw in (dict(meters_per_unit=-1), dict(feet={'not a name': .02}), dict(feet={'Pivot': 0}),
                   dict(feet={'Pivot': np.nan}), dict(total_mass_kg=0), dict(ground_z_m=np.inf),
                   dict(friction=-.1), dict(ground_z_m=True)):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                make(base, **kw)
        p = make(base)
        G, q = sample(base)
        for bad in (q[:1], q * 0, q * np.nan):
            with self.assertRaises(ValueError):
                p.pose(G, bad)
        q[0] = [0, 0, 1, 0]
        with self.assertRaisesRegex(ValueError, 'inactive'):
            p.pose(G, q)
        with self.assertRaises(ValueError):
            p.set_pose(np.zeros(p.model.nq))

    def check_fixture(self, rigfile, motionfile):
        if not rigfile.is_file():
            self.skipTest(f'optional local {rigfile.parent.name} fixture absent')
        with rigfile.open(encoding='utf-8') as f:
            rig = json.load(f)
        p = make(rig, meters_per_unit=1.)
        rest = np.array([k['rest_world'] for k in rig['keypoints']])
        np.testing.assert_allclose(p.points(), rest, atol=1e-5*p.size_m, rtol=0)
        G, q = sample(rig)
        p.set_pose(p.pose(G, q))
        np.testing.assert_allclose(p.points(), source_fk(rig, G, q), atol=5e-5*p.size_m, rtol=0)
        if motionfile.is_file():
            with np.load(motionfile, allow_pickle=False) as z:
                all_G, all_q, stored = z['G'], z['quat'], z['kp']
            for i, (G, q, kp) in enumerate(zip(all_G, all_q, stored, strict=True)):
                p.set_pose(p.pose(G, q))
                np.testing.assert_allclose(p.points(), kp, atol=5e-5*p.size_m, rtol=0, err_msg=f'frame {i}')

    def test_real_lizard_if_present(self):
        folder = ROOT / 'work/analyze/left_hind'
        self.check_fixture(folder / 'rig.json', folder / 'temporal/motion.npz')

    def test_real_rabbit_if_present(self):
        folder = ROOT / 'work/maxkeys/m11101_tex_ladingwu'
        self.check_fixture(folder / 'rig.json', folder / 'motion_temporal.npz')


if __name__ == '__main__':
    unittest.main(verbosity=2)
