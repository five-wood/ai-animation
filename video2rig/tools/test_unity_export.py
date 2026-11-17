"""Pure numpy regression tests for original-skeleton coordinate restoration."""
import os
import sys
import unittest
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from v2r.unity_export import root_basis, require_rigid_basis, validate_source_rig
from studio.orient import UP_ROTATIONS


def transform(rotation=None, translation=(0, 0, 0), scale=1):
    m = np.eye(4)
    if rotation is not None:
        m[:3, :3] = rotation
    m[:3, :3] *= scale
    m[:3, 3] = translation
    return m


def rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


class UnityExportMathTests(unittest.TestCase):
    def test_all_up_root_trajectory_and_twist(self):
        for rotation in UP_ROTATIONS.values():
            U = transform(rotation)
            W0 = transform(rz(.21), (3, -2, 1), 0.01)
            W = U @ W0
            R = transform(rz(.37), (0.1, .3, -.4))
            Q = transform(rz(-.18))
            G = transform(rz(.63), (1, 2, 3))
            B = require_rigid_basis(root_basis(W, R, G, Q))
            np.testing.assert_allclose(W0 @ R @ B, np.linalg.inv(U) @ G @ W @ R @ Q, atol=1e-12)
            np.testing.assert_allclose(root_basis(W, R, np.eye(4), np.eye(4)), np.eye(4), atol=1e-12)

    def test_multiple_roots_use_same_world_motion(self):
        U = transform(UP_ROTATIONS['-X'])
        W0 = transform(rz(.2), (1, 2, 3), .01)
        W = U @ W0
        G = transform(rz(.7), (.1, -.3, .2))
        for pos in ((0, 0, 0), (.4, -.2, .7)):
            R = transform(rz(-.3), pos)
            Q = transform(rz(.1))
            basis = require_rigid_basis(root_basis(W, R, G, Q))
            np.testing.assert_allclose(W0 @ R @ basis, np.linalg.inv(U) @ G @ W @ R @ Q, atol=1e-12)

    def test_reject_nonuniform_root_shear(self):
        W = np.diag([1., 2., 3., 1.])
        with self.assertRaisesRegex(ValueError, 'NON_RIGID_ROOT'):
            require_rigid_basis(root_basis(W, np.eye(4), transform(rz(.5)), np.eye(4)))

    def test_reject_reflection_and_nan(self):
        for m in (np.diag([-1., 1., 1., 1.]), np.full((4, 4), np.nan)):
            with self.assertRaises(ValueError):
                require_rigid_basis(m)

    def test_invalid_source_matrix(self):
        rig = {'world_matrix': np.eye(4), 'bones': []}
        for m in (np.zeros((4, 4)), np.full((4, 4), np.nan), np.eye(3)):
            with self.assertRaisesRegex(ValueError, 'INVALID_SOURCE_MATRIX'):
                validate_source_rig(rig, m, {}, np.eye(4))

    def test_source_fingerprint(self):
        bones = [{'name': 'root', 'parent': -1, 'rest': np.eye(4).tolist()},
                 {'name': 'child', 'parent': 0, 'rest': transform(translation=(0, 1, 0)).tolist()}]
        rig = {'world_matrix': np.eye(4).tolist(), 'bones': bones}
        source = {b['name']: {'parent': None if b['parent'] < 0 else 'root', 'rest': b['rest']} for b in bones}
        validate_source_rig(rig, np.eye(4), source, np.eye(4))
        with self.assertRaisesRegex(ValueError, 'SOURCE_WORLD_MISMATCH'):
            validate_source_rig(rig, transform(translation=(1, 0, 0)), source, np.eye(4))
        source['child']['parent'] = None
        with self.assertRaisesRegex(ValueError, 'SOURCE_RIG_MISMATCH'):
            validate_source_rig(rig, np.eye(4), source, np.eye(4))


if __name__ == '__main__':
    unittest.main()
