"""CPU-only mathematical tests for rest-local joint cones (no rig/data/Blender)."""
import math
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from v2r import joint_cones as jc  # noqa: E402
from v2r.geom import euler_xyz_np, euler_xyz_t, mat_to_quat_np, quat_to_mat_np  # noqa: E402


def rodrigues(rotvec):
    """Independent, single-rotation reference; active, right-handed."""
    angle = np.linalg.norm(rotvec)
    if angle == 0:
        return np.eye(3)
    x, y, z = rotvec / angle
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


class TestSwingTwist(unittest.TestCase):
    def test_local_axis_sign_and_composition_order(self):
        np.testing.assert_array_equal(jc.swing_basis(), [[1, 0], [0, 0], [0, 1]])
        swing = np.array([0.61, -0.52])
        twist = -1.31
        S, T = rodrigues(np.array([swing[0], 0, swing[1]])), rodrigues(np.array([0, twist, 0]))
        self.assertGreater(np.max(np.abs(S @ T - T @ S)), 0.25)
        np.testing.assert_allclose(jc.compose(swing, twist), S @ T, atol=1e-14)
        np.testing.assert_allclose(quat_to_mat_np(jc.compose(swing, twist, representation="quat")), S @ T, atol=1e-14)
        np.testing.assert_allclose(S @ T @ [0, 1, 0], S @ [0, 1, 0], atol=1e-14)
        s, t = jc.decompose(S @ T)
        np.testing.assert_allclose(s, swing, atol=1e-14)
        self.assertAlmostEqual(t, twist, places=14)
        for angle in (0.0, 0.35, -0.35, math.pi - 1e-9, -math.pi + 1e-9):
            with self.subTest(angle=angle):
                s, t = jc.decompose(euler_xyz_np(np.array([0, angle, 0])))
                np.testing.assert_allclose(s, [0, 0], atol=1e-14)
                self.assertAlmostEqual(t, angle, places=13)

    def test_quaternion_sign_scale_and_twist_branch_cut(self):
        for q, expected in (([0.0, 0, 1, 0], -math.pi), ([0.0, 0, -1, 0], -math.pi),
                            ([1.0, 0, -1, 0], -math.pi / 2), ([-1.0, 0, -1, 0], math.pi / 2)):
            s, t = jc.decompose(q, representation="quat")
            np.testing.assert_allclose(s, 0, atol=1e-14)
            self.assertAlmostEqual(t, expected, places=14)
        q = jc.compose([0.73, -0.19], 3.0, representation="quat")
        for mult in (1.0, -1.0, 1e200, -1e-200):
            for backend in (np.asarray, torch.as_tensor):
                s, t = jc.decompose(backend(mult * q), representation="quat")
                np.testing.assert_allclose(s, [0.73, -0.19], atol=1e-14)
                self.assertAlmostEqual(float(t), 3.0, places=14)

    def test_antipodal_swing_is_deterministic_and_reconstructs(self):
        q = np.array([0.0, -0.6, 0.0, 0.8])  # pi about an axis orthogonal to +Y
        R = quat_to_mat_np(q)
        for backend in (np.asarray, torch.as_tensor):
            for rep, value in (("quat", q), ("quat", -q), ("matrix", R)):
                s, t = jc.decompose(backend(value), representation=rep)
                self.assertEqual(float(t), 0.0)
                np.testing.assert_allclose(s, math.pi * q[[1, 3]], atol=1e-14)
                np.testing.assert_allclose(jc.compose(s, t), R, atol=1e-14)
        for gap in (1e-4, 1e-8):
            swing = (math.pi-gap) * q[[1, 3]]
            R = jc.compose(swing, 0.71)
            s, t = jc.decompose(R)
            np.testing.assert_allclose(s, swing, atol=2e-8, rtol=0)
            self.assertAlmostEqual(float(t), 0.71, places=7)
            np.testing.assert_allclose(jc.compose(s, t), R, atol=1e-14)

    def test_custom_axis_and_reference_broadcast_across_time(self):
        rng = np.random.default_rng(23)
        axis = np.array([[1.0, -0.3, 2.0], [0.0, 0.0, 1.0], [0.0, -2.0, 0.0]])
        ref = np.array([[0.1, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 10.0, 0.0]])
        basis = jc.swing_basis(axis, reference=ref)
        unit_axis = axis / np.linalg.norm(axis, axis=-1, keepdims=True)
        np.testing.assert_allclose(np.einsum("ai,aij->aj", unit_axis, basis), 0, atol=1e-14)
        np.testing.assert_allclose(basis.transpose(0, 2, 1) @ basis, np.tile(np.eye(2), (3, 1, 1)), atol=1e-14)
        np.testing.assert_allclose(basis[1, :, 0], [1 / math.sqrt(2), 1 / math.sqrt(2), 0])
        np.testing.assert_allclose(basis[2, :, 0], [1, 0, 0])  # parallel reference falls back
        swing = rng.uniform(-1.9, 1.9, (7, 3, 2))
        twist = rng.uniform(-2.9, 2.9, (7, 3))
        S = np.array([[rodrigues(basis[b] @ swing[f, b]) for b in range(3)] for f in range(7)])
        T = np.array([[rodrigues(unit_axis[b] * twist[f, b]) for b in range(3)] for f in range(7)])
        R = jc.compose(swing, twist, axis=axis, basis=basis)
        np.testing.assert_allclose(R, S @ T, atol=2e-14)
        for backend in (np.asarray, torch.as_tensor):
            s, t = jc.decompose(backend(R), axis=backend(axis), basis=backend(basis))
            np.testing.assert_allclose(s, swing, atol=2e-14)
            np.testing.assert_allclose(t, twist, atol=2e-14)
            np.testing.assert_allclose(jc.compose(s, t, axis=axis, basis=basis), R, atol=2e-14)

    def test_euler_conversion_matches_geom_and_reconstructs_at_gimbal_lock(self):
        rng = np.random.default_rng(19)
        euler = rng.uniform(-math.pi, math.pi, (200, 3))
        # Exact Euler gimbal locks and nearby angles on both sides. These
        # rotations are still unambiguous in the chosen swing-twist chart.
        euler = np.concatenate((euler, [[0.4, sign * math.pi / 2 + gap, 0.7]
                                        for sign in (-1, 1) for gap in (0, -1e-9, 1e-9)]))
        for dtype, tol in ((np.float64, 2e-14), (np.float32, 1e-6)):
            R = euler_xyz_np(euler.astype(dtype))
            for backend, euler_to_mat in ((np.asarray, euler_xyz_np), (torch.as_tensor, euler_xyz_t)):
                E, M = backend(euler.astype(dtype)), backend(R)
                s, t = jc.decompose(E, representation="euler")
                self.assertEqual(s.dtype, E.dtype)
                self.assertEqual(t.dtype, E.dtype)
                np.testing.assert_allclose(jc.compose(s, t), R, atol=tol, rtol=0)
                s2, t2 = jc.decompose(M)
                np.testing.assert_allclose(s, s2, atol=tol, rtol=0)
                np.testing.assert_allclose(t, t2, atol=tol, rtol=0)
                angles = jc.euler_from_matrix(M)
                self.assertEqual(angles.dtype, E.dtype)
                np.testing.assert_allclose(euler_to_mat(angles), R, atol=tol, rtol=0)
                self.assertEqual(float(angles[-6, 2]), 0.0)
                self.assertEqual(float(angles[-3, 2]), 0.0)
        s, t = jc.decompose(mat_to_quat_np(euler_xyz_np(euler)), representation="quat")
        np.testing.assert_allclose(jc.compose(s, t), euler_xyz_np(euler), atol=2e-14, rtol=0)

    def test_euler_export_near_lock_from_float32_composed_rotations(self):
        rng = np.random.default_rng(1)
        euler = rng.uniform(-math.pi, math.pi, (300, 3)).astype(np.float32)
        euler[:, 1] = rng.choice((-1, 1), size=len(euler)) * math.pi / 2 + rng.normal(0, 1e-6, len(euler))
        for backend, euler_to_mat in ((np.asarray, euler_xyz_np), (torch.as_tensor, euler_xyz_t)):
            # Composed matrices carry independent roundoff in their almost
            # zero entries, unlike matrices generated directly from Euler.
            R = jc.compose(*jc.decompose(backend(euler), representation="euler"))
            np.testing.assert_allclose(euler_to_mat(jc.euler_from_matrix(R)), R, atol=1.5e-6, rtol=0)

    def test_torch_gradchecks_at_identity_and_regular_rotations(self):
        for values in ((0, 0, 0), (0.72, -0.37, 2.7), (math.pi-0.03, 0, -1.9)):
            p = torch.tensor(values, dtype=torch.float64, requires_grad=True)
            for rep in ("matrix", "quat"):
                with self.subTest(input=values, representation=rep):
                    def round_trip(x):
                        R = jc.compose(x[:2], x[2], representation=rep)
                        s, t = jc.decompose(R, representation=rep)
                        return torch.cat((s, t[None]))

                    self.assertTrue(torch.autograd.gradcheck(round_trip, (p,)))
                    J = torch.autograd.functional.jacobian(round_trip, p)
                    torch.testing.assert_close(J, torch.eye(3, dtype=p.dtype), atol=2e-12, rtol=0)
        # Euler input is also usable at its gimbal lock; we don't invert it
        # in this route. The Euler parametrization itself is rank-deficient.
        euler = torch.tensor([0.2, math.pi/2, 0.4], dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lambda x: jc.decompose(x, representation="euler"), (euler,)))


class TestConeLimits(unittest.TestCase):
    def test_offset_rotated_anisotropic_ellipse_and_independent_twist(self):
        center = np.array([0.17, -0.25])
        angle = 0.71
        u, v = np.array([math.cos(angle), math.sin(angle)]), np.array([-math.sin(angle), math.cos(angle)])
        radii = np.array([0.4, 0.13])
        diag = (0.4 * u + 0.13 * v) / math.sqrt(2)
        swing = center + np.stack((u * 0.2, u * 0.5, v * 0.26, diag * 1.35, diag * 0.8))
        t = np.array([0.55, 0.0, -0.9, 0.0, -0.15])
        bounds = (-0.4, 0.3)
        for backend in (np.asarray, torch.as_tensor):
            args = (backend(swing), backend(t), radii, bounds)
            kw = {"swing_center": center, "swing_angle": angle}
            se, te = jc.limit_excess(*args, **kw)
            np.testing.assert_allclose(se, [0, 0.25, 1, 0.35, 0], atol=2e-14)
            np.testing.assert_allclose(te, [0.25, 0, 0.5, 0, 0], atol=2e-14)
            sp, tp = jc.project_to_limits(*args, **kw)
            np.testing.assert_allclose(sp, center + np.stack((u*0.2, u*0.4, v*0.13, diag, diag*0.8)), atol=2e-14)
            np.testing.assert_allclose(tp, [0.3, 0, -0.4, 0, -0.15], atol=2e-14)
            for excess in jc.limit_excess(sp, tp, radii, bounds, **kw):
                np.testing.assert_allclose(excess, 0, atol=2e-14)

    def test_twist_interval_crosses_pi_and_accepts_equivalent_turns(self):
        t = np.deg2rad([-175.0, 175.0, -150.0, 150.0, 530.0, -530.0, -180, 180])
        swing = np.zeros((len(t), 2))
        for backend in (np.asarray, torch.as_tensor):
            for center in (180, -180, 540):
                bounds = np.deg2rad([center - 10, center + 10])
                _, excess = jc.limit_excess(backend(swing), backend(t), [0.3, 0.3], bounds)
                _, projected = jc.project_to_limits(backend(swing), backend(t), [0.3, 0.3], bounds)
                np.testing.assert_allclose(np.rad2deg(np.asarray(excess)), [0, 0, 20, 20, 0, 0, 0, 0], atol=1e-12)
                np.testing.assert_allclose(np.rad2deg(np.asarray(projected)), center + np.array([5, -5, 10, -10, -10, 10, 0, 0]),
                                           atol=1e-12)
            _, excess = jc.limit_excess(backend(swing), backend(t), [0.3, 0.3], (-math.pi, math.pi))
            np.testing.assert_allclose(excess, 0, atol=2e-14)
            _, projected = jc.project_to_limits(backend(swing), backend(t), [0.3, 0.3], (0.4, 0.4))
            np.testing.assert_allclose(projected, 0.4)
            R = jc.compose(backend(swing), backend(t))
            s, angle = jc.decompose(R)
            _, excess = jc.limit_excess(s, angle, [0.3, 0.3], np.deg2rad([170, 190]))
            np.testing.assert_allclose(np.rad2deg(np.asarray(excess)), [0, 0, 20, 20, 0, 0, 0, 0], atol=1e-12)

    def test_bounded_mapping_inverse_broadcast_and_boundary_warm_start(self):
        rng = np.random.default_rng(13)
        r = np.array([[0.21, 0.47], [1.0, 0.31], [0.19, 0.81]])
        b = np.array([[-0.7, 0.5], [3.0, 3.5], [-1.2, -1.2]])
        kw = {"swing_center": [[0.37, -0.9], [0, 0], [0.2, 0.3]], "swing_angle": [0.29, -0.8, 1.31]}
        raw_s = rng.normal(size=(6, 3, 2))
        raw_t = rng.normal(size=(6, 3))
        raw_t[:, 2] = 0
        for backend in (np.asarray, torch.as_tensor):
            s, t = jc.bounded_parameters(backend(raw_s), backend(raw_t), r, b, **kw)
            for excess in jc.limit_excess(s, t, r, b, **kw):
                np.testing.assert_allclose(excess, 0, atol=2e-14)
            us, ut = jc.unbounded_parameters(s, t, r, b, **kw)
            np.testing.assert_allclose(us, raw_s, atol=2e-14)
            np.testing.assert_allclose(ut, raw_t, atol=2e-14)
            # Simulate initialization using the canonical signed twist from
            # decompose; the [3.0,3.5] channel must align this back correctly.
            sr, tr = jc.decompose(jc.compose(s, t))
            us, ut = jc.unbounded_parameters(sr, tr, r, b, **kw)
            np.testing.assert_allclose(us, raw_s, atol=2e-14)
            np.testing.assert_allclose(ut, raw_t, atol=2e-14)

            radii, bounds, margin = (0.2, 0.6), (0.2, 0.6), 0.01
            us, ut = jc.unbounded_parameters(backend(np.array([[0.7, 0], [0, 0.6]])), backend(np.array([1.1, 0.2])),
                                               radii, bounds, margin=margin)
            s, t = jc.bounded_parameters(us, ut, radii, bounds)
            np.testing.assert_allclose(s, [[0.198, 0], [0, 0.594]], atol=2e-14)
            np.testing.assert_allclose(t, [0.598, 0.202], atol=2e-14)

            s, t = jc.bounded_parameters(backend(np.array([1e200, -1e200])), backend(np.array(-1e200)), radii, bounds)
            np.testing.assert_allclose(s, np.array([0.2, -0.6]) / math.sqrt(2), atol=2e-14)
            self.assertAlmostEqual(float(t), 0.2, places=14)

    def test_limit_pairs_share_the_broadcast_batch(self):
        for backend in (np.asarray, torch.as_tensor):
            swing = backend(np.array([[[0.1, 0.05]], [[0.0, 0.2]]]))
            twist = backend(np.array([0.2, -0.3, 0.44]))
            for f in (jc.limit_excess, jc.project_to_limits, jc.bounded_parameters, jc.unbounded_parameters):
                with self.subTest(backend=backend, function=f):
                    s, t = f(swing, twist, (0.35, 0.4), (-0.5, 0.5))
                    self.assertEqual(tuple(s.shape), (2, 3) if f is jc.limit_excess else (2, 3, 2))
                    self.assertEqual(tuple(t.shape), (2, 3))
                    for i in range(2):
                        for b in range(3):
                            s0, t0 = f(swing[i, 0], twist[b], (0.35, 0.4), (-0.5, 0.5))
                            np.testing.assert_allclose(s[i, b], s0, atol=1e-14)
                            np.testing.assert_allclose(t[i, b], t0, atol=1e-14)

    def test_torch_limit_gradients(self):
        dtype = torch.float64
        bounds = (-0.31, 0.47)
        radii = (0.55, 0.13)
        center = (0.17, -0.21)
        kw = {"swing_center": center, "swing_angle": -0.35}
        for point in ((0.0, 0.0, 0.0), (0.35, -0.2, -0.5), (1.5, -0.3, 0.9)):
            x = torch.tensor(point, dtype=dtype, requires_grad=True)
            self.assertTrue(torch.autograd.gradcheck(lambda a: jc.bounded_parameters(a[:2], a[2], radii, bounds, **kw), (x,)))
        for point in ((*center, 0.0), (0.95, 0.37, 0.91)):
            x = torch.tensor(point, dtype=dtype, requires_grad=True)
            for f in (jc.limit_excess, jc.project_to_limits, jc.unbounded_parameters):
                self.assertTrue(torch.autograd.gradcheck(lambda a: f(a[:2], a[2], radii, bounds, **kw), (x,)))
        x = torch.tensor([0.95, 0.37, 0.91], requires_grad=True, dtype=dtype)
        s, t = jc.decompose(jc.compose(x[:2], x[2]))
        se, te = jc.limit_excess(s, t, radii, bounds, **kw)
        loss = se.square() + te.square()
        loss.backward()
        self.assertTrue(bool(torch.isfinite(x.grad).all()))
        # The gradient points away from the feasible swing center and to
        # larger signed twist; gradient descent moves back into bounds.
        self.assertGreater(float(x.grad[:2] @ (x[:2].detach() - torch.tensor(center, dtype=dtype))), 0.0)
        self.assertGreater(float(x.grad[2]), 0.0)


if __name__ == "__main__":
    unittest.main()
