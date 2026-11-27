"""Unit tests of the layered (Biped first, secondary after) solve, CPU only, synthetic rig."""
import os
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from v2r.geom import Skeleton, Cams  # noqa: E402
from v2r.solve_layered import split_layers, solve_layered  # noqa: E402


def bone(name, parent, pos, length, active=True):
    m = np.eye(4)
    m[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]  # local +Y along world +Z
    m[:3, 3] = pos
    return {"name": name, "parent": parent, "rest": m.tolist(), "length": length, "active": active,
            "limits": [[-60, 60]] * 3}


def toy():
    """Pelvis -> Spine -> Head (Biped) with a two-bone hair chain on the head, and a Biped arm."""
    bones = [bone("Bip001", -1, [0, 0, 0], .2, active=False),
             bone("Bip001 Pelvis", 0, [0, 0, 1.0], .3),
             bone("Bip001 Spine", 1, [0, 0, 1.3], .4),
             bone("Bip001 Head", 2, [0, 0, 1.7], .3),
             bone("Hair01", 3, [0.15, 0, 2.0], .2),
             bone("Hair02", 4, [0.15, 0, 2.2], .2),
             bone("Bip001 L UpperArm", 2, [0.3, 0, 1.6], .3),
             bone("Bip001_L_UpperArm_Bone", 6, [0.3, 0, 1.6], .3, active=False)]
    kp = lambda n, b, t, w, ox=0.: {"name": n, "bone": b, "type": t, "rest_world": w, "side": "M",
                                     "mirror": -1, **({"tail_len": bones[b]["length"]} if t == "tail" else {})}
    kps = [kp("root", 0, "head", [0, 0, 0]), kp("pelvis", 1, "head", [0, 0, 1.0]),
           kp("spine", 2, "head", [0, 0, 1.3]), kp("head", 3, "head", [0, 0, 1.7]),
           kp("head.tip", 3, "tail", [0, 0, 2.0]), kp("hair1", 4, "head", [0.15, 0, 2.0]),
           kp("hair2", 5, "head", [0.15, 0, 2.2]), kp("hair2.tip", 5, "tail", [0.15, 0, 2.4]),
           kp("arm", 6, "head", [0.3, 0, 1.6]), kp("arm.tip", 6, "tail", [0.3, 0, 1.9]),
           {"name": "side", "bone": 1, "type": "offaxis", "local": [0.3, 0.1, 0.0], "rest_world": [0.3, -0.1, 1.0],
            "side": "M", "mirror": -1},
           {"name": "chest", "bone": 2, "type": "offaxis", "local": [0.0, 0.2, 0.2], "rest_world": [0.0, -0.2, 1.5],
            "side": "M", "mirror": -1}]
    rig = {"bones": bones, "keypoints": kps, "edges": [], "world_matrix": np.eye(4).tolist(),
           "center": [0, 0, 1.2], "size": 2.4}
    K = [[300.0, 0, 64], [0, 300.0, 64], [0, 0, 1]]
    cams = [{"name": "front", "K": K, "R": [[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]], "t": [0, 1.2, 12.0],
             "w": 128, "h": 128},
            {"name": "side", "K": K, "R": [[0, 1.0, 0], [0, 0, -1.0], [-1.0, 0, 0]], "t": [0, 1.2, 12.0],
             "w": 128, "h": 128}]
    return rig, {"cams": cams, "panel_w": 128, "panel_h": 128}


def observe(rig, studio, eul_by_name, T=8):
    sk = Skeleton(rig)
    names = [rig["bones"][i]["name"] for i in sk.active]
    E = np.zeros((T, sk.A, 3))
    for n, f in eul_by_name.items():
        E[:, names.index(n)] = [f(t) for t in range(T)]
    G = np.tile(np.eye(4), (T, 1, 1))
    _, kp = sk.fk_np(G, E)
    uv = np.moveaxis(Cams(studio).project_np(kp)[..., :2], 0, 1)  # (T,V,K,2)
    # small fixed noise: the legacy image term's sqrt has no gradient at an exactly zero residual
    uv = uv + np.random.RandomState(1).randn(*uv.shape) * 0.2
    return uv, kp, E


class TestLayered(unittest.TestCase):
    def setUp(self):
        self.rig, self.studio = toy()

    def test_split(self):
        lay = split_layers(self.rig)
        names = lambda ix: [self.rig["bones"][i]["name"] for i in ix]
        self.assertEqual(names(lay["primary"]), ["Bip001 Pelvis", "Bip001 Spine", "Bip001 Head", "Bip001 L UpperArm"])
        self.assertEqual(names(lay["secondary"]), ["Hair01", "Hair02"])
        sec = [k["name"] for k, s in zip(self.rig["keypoints"], lay["kp_secondary"]) if s]
        # hair1 is the pivot of Hair01: it rides with the head and stays a Biped observation
        self.assertEqual(sec, ["hair2", "hair2.tip"])
        self.assertFalse(lay["rig_primary"]["bones"][4]["active"])
        self.assertTrue(self.rig["bones"][4]["active"])  # input rig not mutated

    def test_promotes_secondary_parent_of_biped(self):
        rig = dict(self.rig)
        rig["bones"] = [dict(b) for b in self.rig["bones"]]
        rig["bones"][6] = dict(rig["bones"][6], parent=5)  # Biped arm hangs below the hair chain
        lay = split_layers(rig)
        self.assertEqual(lay["promoted"], ["Hair01", "Hair02"])
        self.assertEqual(lay["secondary"], [])

    def run_solve(self, uv, mode, w=None):
        T = uv.shape[0]
        w = np.ones(uv.shape[:3]) if w is None else w
        X3 = np.zeros((T, uv.shape[2], 3))
        from v2r.solve import triangulate_all
        X3, _ = triangulate_all(Cams(self.studio), uv, w)
        torch.manual_seed(0)
        return solve_layered(self.rig, self.studio, uv, w, X3, 30.0, mode=mode, device="cpu", iters=300,
                             secondary_iters=300, warm_iters=200, verbose=False) if mode == "temporal" else \
            solve_layered(self.rig, self.studio, uv, w, X3, 30.0, mode=mode, device="cpu", iters=300,
                          secondary_iters=300, verbose=False)

    def test_secondary_cannot_move_biped_and_still_follows_video(self):
        motion = {"Bip001 Spine": lambda t: [0, 0, 0.04 * t], "Bip001 Head": lambda t: [0.03 * t, 0, 0],
                  "Hair01": lambda t: [0, 0, 0.12 * t], "Hair02": lambda t: [0.1 * t, 0, 0.05 * t]}
        uv, kp_gt, _ = observe(self.rig, self.studio, motion)
        for mode in ("legacy", "temporal"):
            sol = self.run_solve(uv, mode)
            info = sol["layered"]
            self.assertEqual(info["check"]["primary_eul_max_change_rad"], 0.0)
            # the same video with a wild, different hair motion: the Biped answer must be identical
            wild = dict(motion, Hair01=lambda t: [0.2 * t, 0, -0.15 * t], Hair02=lambda t: [-0.1 * t, 0, 0])
            uv2, _, _ = observe(self.rig, self.studio, wild)
            sol2 = self.run_solve(uv2, mode)
            prim = [sol["skeleton"].active.index(i) for i in split_layers(self.rig)["primary"]]
            self.assertTrue(np.array_equal(sol["eul"][:, prim], sol2["eul"][:, prim]), mode)
            self.assertTrue(np.array_equal(sol["G"], sol2["G"]), mode)
            # hair follows the video (keypoint error small compared with the hair motion of ~0.2)
            ks = split_layers(self.rig)["kp_secondary"]
            err = np.linalg.norm(sol["kp"][:, ks] - kp_gt[:, ks], axis=-1).max()
            self.assertLess(err, 0.03, mode)


    def test_primary_weights_ignore_secondary_observations(self):
        from v2r.observations import observation_weights
        from v2r.solve import triangulate_all
        lay = split_layers(self.rig)
        rig = dict(self.rig, edges=[[3, 4], [4, 5], [5, 6], [6, 7], [2, 8], [8, 9]])
        lay = split_layers(rig)
        uv, _, _ = observe(rig, self.studio, {"Hair01": lambda t: [0, 0, 0.1 * t]}, T=12)
        uv2 = uv.copy()
        ks = lay["kp_secondary"]
        uv2[5:, :, ks] += 25.0  # the hair keypoints jump far away (reader failure)
        conf = np.ones(uv.shape[:3])
        out = []
        for u in (uv, uv2):
            _, res = triangulate_all(Cams(self.studio), u, conf)
            w = observation_weights(rig, self.studio, u, conf, res, 30.0)[0]
            wp = __import__("v2r.solve_layered", fromlist=["x"]).primary_weights(
                rig, lay, lambda r, uu, c, rr: observation_weights(r, self.studio, uu, c, rr, 30.0)[0],
                u, conf, ("tk", res))
            out.append((w, wp))
        p = lay["kp_primary_idx"]
        self.assertFalse(np.array_equal(out[0][0][:, :, p], out[1][0][:, :, p]))  # plain weights leak
        self.assertTrue(np.array_equal(out[0][1][:, :, p], out[1][1][:, :, p]))   # layered weights do not


if __name__ == "__main__":
    unittest.main()
