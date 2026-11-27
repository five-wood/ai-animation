"""Soft layering (geom.Skeleton rig["soft_layer"]): same FK values, secondary keypoints pass only a fraction of
their gradient to the root / primary (Biped) bones and the full gradient to their own bones.  CPU only."""
import os
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from v2r.geom import Skeleton, layer_masks  # noqa: E402
from test_layered import toy  # noqa: E402


class TestSoftLayer(unittest.TestCase):
    def setUp(self):
        self.rig, _ = toy()

    def grads(self, influence):
        rig = dict(self.rig, soft_layer={"influence": influence}) if influence is not None else self.rig
        sk = Skeleton(rig)
        torch.manual_seed(0)
        E = (torch.randn(3, sk.A, 3) * 0.2).requires_grad_(True)
        G = torch.eye(4).repeat(3, 1, 1).requires_grad_(True)
        world, kp = sk.fk(G, E)
        _, ks = layer_masks(self.rig)
        target = kp.detach() + 0.1
        (kp[:, torch.tensor(ks)] - target[:, torch.tensor(ks)]).square().sum().backward()
        return kp.detach(), world.detach(), E.grad.clone(), G.grad.clone(), sk

    def test_values_unchanged_and_gradient_scaled(self):
        kp0, w0, gE0, gG0, sk = self.grads(None)
        kp1, w1, gE1, gG1, _ = self.grads(0.25)
        self.assertTrue(torch.allclose(kp0, kp1, atol=1e-6))
        self.assertTrue(torch.equal(w0, w1))
        prim, _ = layer_masks(self.rig)
        pc = [sk.active.index(b) for b in prim]
        sc = [j for j in range(sk.A) if j not in pc]
        # primary channels and the root: 25 % of the pull of the secondary keypoints
        self.assertTrue(torch.allclose(gE1[:, pc], 0.25 * gE0[:, pc], atol=1e-6))
        self.assertTrue(torch.allclose(gG1, 0.25 * gG0, atol=1e-6))
        # secondary bones (hair): full gradient
        self.assertTrue(torch.allclose(gE1[:, sc], gE0[:, sc], atol=1e-6))
        self.assertGreater(float(gE0[:, sc].abs().sum()), 0)

    def test_influence_one_is_plain(self):
        kp0, _, gE0, gG0, _ = self.grads(None)
        kp1, _, gE1, gG1, _ = self.grads(1.0)
        self.assertTrue(torch.equal(gE0, gE1))
        self.assertTrue(torch.equal(gG0, gG1))

    def test_no_grad_path(self):
        sk = Skeleton(dict(self.rig, soft_layer={"influence": 0.2}))
        w, k = sk.fk_np(np.eye(4)[None], np.zeros((1, sk.A, 3)))
        self.assertTrue(np.isfinite(k).all())


if __name__ == "__main__":
    unittest.main()
