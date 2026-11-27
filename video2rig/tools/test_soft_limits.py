"""Soft joint limits (v2r.limits): off = bit-identical to the hard box; on = a joint pulled past its range by the
observations follows them at a cost, and limit_report names it.  CPU only, synthetic rig."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from v2r.geom import Skeleton, Cams  # noqa: E402
from v2r import limits  # noqa: E402
from v2r.solve import fit, triangulate_all  # noqa: E402
from v2r.solve_layered import solve_layered  # noqa: E402
from v2r.solve_temporal import fit_temporal  # noqa: E402
from test_layered import toy, observe  # noqa: E402


class TestSoftLimits(unittest.TestCase):
    def setUp(self):
        self.rig, self.studio = toy()
        # narrow range on the arm's Z channel (+-20 deg), the observed motion goes to 40 deg
        self.rig["bones"][6]["limits"] = [[-60, 60], [-60, 60], [-20, 20]]

    def data(self):
        uv, kp, E = observe(self.rig, self.studio, {"Bip001 L UpperArm": lambda t: [0, 0, np.radians(5 * t)]}, T=9)
        w = np.ones(uv.shape[:3])
        X3, _ = triangulate_all(Cams(self.studio), uv, w)
        return uv, w, X3

    def test_box_and_penalty(self):
        sk = Skeleton(self.rig)
        soft = limits.soft_box(sk, {"weight": 1.0})
        j = sk.active.index(6)
        self.assertGreater(float(soft["box_hi"][j, 2]), float(sk.t_lim[j, 2, 1]))
        E = torch.zeros(1, sk.A, 3)
        self.assertEqual(float(limits.penalty(E, soft)), 0.0)
        E[0, j, 2] = np.radians(30)
        self.assertAlmostEqual(float(limits.penalty(E, soft)), 1.0, places=4)  # 10 deg outside -> 1 * weight
        self.assertIsNone(limits.soft_box(sk, None))

    def test_penalty_gradient_points_inside_only_when_outside(self):
        sk = Skeleton(self.rig, dtype=torch.float64)
        soft = limits.soft_box(sk, {"weight": 1})
        j = sk.active.index(6)
        E = torch.zeros(5, sk.A, 3, dtype=torch.float64)
        E[:, j, 2] = torch.deg2rad(torch.tensor([-40, -30, 0, 20, 30], dtype=torch.float64))
        E.requires_grad_()
        loss = limits.penalty(E, soft)
        loss.backward()
        np.testing.assert_allclose(E.grad[:, j, 2].numpy() * (5 * limits.SCALE / 2), [-2, -1, 0, 0, 1], atol=1e-12)
        self.assertAlmostEqual(float(loss.detach()), 1.2)

    def test_solver_box_keeps_hinges_locked_axes_and_existing_bounds(self):
        self.rig["bones"][6]["limits"] = [[-1, 1], [192, 192], [150, 190]]
        sk = Skeleton(self.rig)
        j = sk.active.index(6)
        soft = limits.soft_box(sk, {})
        self.assertEqual(soft["opts"], limits.DEFAULTS)
        np.testing.assert_allclose(soft["box_lo"][j].rad2deg().numpy(), [-1, 192, 120], atol=2e-5)
        np.testing.assert_allclose(soft["box_hi"][j].rad2deg().numpy(), [1, 192, 190], atol=2e-5)
        self.assertEqual(float(limits.soft_box(sk, {"hard_below_deg": 0})["box_hi"][j, 1]), float(sk.t_lim[j, 1, 1]))
        for key in limits.DEFAULTS:
            for value in (-1, float("nan"), float("inf")):
                with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                    limits.soft_box(sk, {key: value})
        with self.assertRaises(ValueError):
            limits.soft_box(sk, {"typo": 1})

    def test_report_ranks_violations_and_locates_both_sides(self):
        sk = Skeleton(self.rig)
        E = np.zeros((6, sk.A, 3))
        j = sk.active.index(6)
        E[:, j, 2] = np.radians([20.2, 23, 27, -26, 0, -22])
        E[:, sk.active.index(2), 0] = np.radians(59)
        rep = limits.limit_report(E, self.rig, limits.soft_box(sk, {}), fps=20)
        self.assertEqual(rep["outside_frame_count"], 4)
        self.assertAlmostEqual(rep["frames_any_outside"], 4 / 6)
        arm, spine = rep["channels"]
        self.assertEqual((arm["bone"], arm["axis"], arm["peak_frame"], arm["side"]),
                         ("Bip001 L UpperArm", "Z", 2, "hi"))
        self.assertAlmostEqual(arm["frames_at_edge"], 1 / 6)
        ranges = arm["outside_ranges"]
        self.assertEqual([(r["start_frame"], r["end_frame"], r["side"]) for r in ranges],
                         [(1, 2, "hi"), (3, 3, "lo"), (5, 5, "lo")])
        self.assertEqual((ranges[0]["start_seconds"], ranges[0]["end_seconds"], ranges[0]["peak_seconds"]),
                         (.05, .15, .1))
        self.assertAlmostEqual(ranges[0]["max_excess_deg"], 7.0)
        self.assertEqual(spine["frames_at_edge"], 1)
        self.assertEqual(spine["outside_ranges"], [])
        json.dumps(rep, allow_nan=False)
        E[0] = np.nan
        with self.assertRaisesRegex(ValueError, "finite eul"):
            limits.limit_report(E, self.rig)

    def test_off_is_identical(self):
        uv, w, X3 = self.data()
        torch.manual_seed(0)
        a = fit(self.rig, self.studio, uv, w, X3, iters=60, device="cpu", verbose=False)
        torch.manual_seed(0)
        b = fit(self.rig, self.studio, uv, w, X3, iters=60, device="cpu", verbose=False, soft_limits=None)
        self.assertTrue(np.array_equal(a["eul"], b["eul"]))

    def test_soft_follows_and_reports(self):
        uv, w, X3 = self.data()
        sk = Skeleton(self.rig)
        j = sk.active.index(6)
        hard = fit(self.rig, self.studio, uv, w, X3, iters=400, device="cpu", verbose=False)
        soft = fit(self.rig, self.studio, uv, w, X3, iters=400, device="cpu", verbose=False,
                   soft_limits={"weight": 0.003})
        zh, zs = np.degrees(hard["eul"][-1, j, 2]), np.degrees(soft["eul"][-1, j, 2])
        self.assertLessEqual(zh, 20.01)  # hard: pinned at the edge
        # soft: follows the video past the range (truth 40 deg; the penalty and smoothness still pull back partway)
        self.assertGreater(zs, 24.0)
        rep = limits.limit_report(soft["eul"], self.rig, limits.soft_box(sk, {"weight": 0.003}))
        top = rep["channels"][0]
        self.assertEqual((top["bone"], top["axis"], top["side"]), ("Bip001 L UpperArm", "Z", "hi"))
        self.assertAlmostEqual(top["max_excess_deg"], zs - 20.0, places=2)
        self.assertGreater(top["max_excess_deg"], 4.0)
        rep_h = limits.limit_report(hard["eul"], self.rig)
        self.assertEqual(rep_h["channels"][0]["bone"], "Bip001 L UpperArm")
        self.assertGreater(rep_h["channels"][0]["frames_at_edge"], 0.2)


    def test_temporal_applies_penalty_in_warm_start_and_refinement(self):
        uv, w, X3 = self.data()
        opts = {"weight": 0.003}
        cfg = dict(device="cpu", warm_iters=280, iters=180, verbose=False, robust_pos=.003, robust_rot=.02)
        hard = fit_temporal(self.rig, self.studio, uv, w, X3, 30, **cfg)
        soft = fit_temporal(self.rig, self.studio, uv, w, X3, 30, soft_limits=opts, **cfg)
        j = soft["skeleton"].active.index(6)
        self.assertLessEqual(float(np.degrees(hard["eul"][:, j, 2].max())), 20.01)
        self.assertGreater(float(np.degrees(soft["eul"][:, j, 2].max())), 24)
        self.assertGreater(soft["solver_info"]["terms"]["limits"], 0)
        self.assertEqual(soft["solver_info"]["soft_limits"]["weight"], .003)

    def test_layered_applies_penalty_in_both_layers(self):
        self.rig["bones"][4]["limits"] = [[0, 0], [0, 0], [-20, 20]]
        self.rig["bones"][5]["limits"] = [[0, 0]] * 3
        motion = {name: (lambda t: [0, 0, np.radians(5 * t)]) for name in ("Bip001 L UpperArm", "Hair01")}
        uv, _, _ = observe(self.rig, self.studio, motion, T=9)
        w = np.ones(uv.shape[:3])
        X3, _ = triangulate_all(Cams(self.studio), uv, w)
        cfg = dict(device="cpu", iters=320, secondary_iters=200, verbose=False)
        opts = {"weight": 0.0008}
        sol = solve_layered(self.rig, self.studio, uv, w, X3, 30, soft_limits=opts, **cfg)
        sk = sol["skeleton"]
        for bone in (4, 6):
            peak = np.degrees(sol["eul"][:, sk.active.index(bone), 2]).max()
            self.assertGreater(peak, 23, msg=self.rig["bones"][bone]["name"])
        self.assertGreater(sol["solver_info"]["stage_b"]["terms"]["limits"], 0)
        self.assertEqual(sol["solver_info"]["check"]["primary_eul_max_change_rad"], 0)
        self.assertTrue(np.all(sol["eul"][:, sk.active.index(5)] == 0))

    def test_layered_keeps_unobserved_secondary_bones_within_rig_range(self):
        self.rig["keypoints"] = [kp for kp in self.rig["keypoints"] if kp["bone"] != 5]
        self.rig["bones"][5]["limits"] = [[0, 0], [0, 0], [20, 30]]
        uv, w, X3 = self.data()
        sol = solve_layered(self.rig, self.studio, uv, w, X3, 30, soft_limits={}, device="cpu", iters=10, verbose=False)
        self.assertNotIn("stage_b", sol["solver_info"])
        np.testing.assert_allclose(np.degrees(sol["eul"][:, sol["skeleton"].active.index(5), 2]), 20)
        self.assertTrue(np.isfinite(sol["kp"]).all())


class TestAnimateLimits(unittest.TestCase):
    def test_write_and_preserve_limit_reports(self):
        from v2r import pipeline

        rig, studio = toy()
        rig["bones"][6]["limits"][2] = [-20, 20]
        rig["edges"] = [[0, 1], [1, 2], [2, 3], [3, 4], [8, 9]]
        uv, kp, E = observe(rig, studio, {"Bip001 L UpperArm": lambda t: [0, 0, np.radians(t * 10)]}, T=4)
        conf = np.ones(uv.shape[:3])
        frame = np.zeros((128, 256, 3), dtype=np.uint8)
        sol = {"skeleton": Skeleton(rig), "G": np.tile(np.eye(4), (4, 1, 1)), "eul": E,
               "kp": kp, "rep_px": np.zeros(uv.shape[:3])}
        with tempfile.TemporaryDirectory() as folder:
            project = Path(folder)
            for fn, obj in (("rig.json", rig), ("studio.json", studio)):
                (project / fn).write_text(json.dumps(obj), encoding="utf-8")
            with patch.multiple(pipeline, read_video_frames=unittest.mock.DEFAULT,
                                load_reader=unittest.mock.DEFAULT, run_reader=unittest.mock.DEFAULT,
                                make_diagnostic_video=unittest.mock.DEFAULT, fit=unittest.mock.DEFAULT,
                                run_blender=unittest.mock.DEFAULT) as mocks:
                mocks["read_video_frames"].return_value = [frame] * 4, 30
                mocks["load_reader"].return_value = None, None
                mocks["run_reader"].return_value = uv, conf, np.zeros_like(conf)
                mocks["fit"].return_value = sol
                args = (project, "clip.mp4")
                out, _, summary = pipeline.animate(*args, split="half", render=False, soft_limits={})
                out = Path(out)
                data = json.loads((out / "limits.json").read_text(encoding="utf-8"))
                diagnostics = json.loads((out / "diagnostics.json").read_text(encoding="utf-8"))
                self.assertEqual(data["mode"], "soft")
                self.assertEqual(data["outside_frame_count"], 1)
                self.assertEqual(diagnostics["joint_limits"], summary["joint_limits"])
                self.assertEqual(summary["joint_limits"]["report"], "limits.json")
                self.assertEqual(mocks["fit"].call_args.kwargs["soft_limits"], limits.DEFAULTS)
                with np.load(out / "motion.npz") as motion:
                    np.testing.assert_array_equal(motion["eul"], E)
                with self.assertRaisesRegex(ValueError, "new output name"):
                    pipeline.animate(*args, split="half", render=False, soft_limits={})
                self.assertEqual(mocks["read_video_frames"].call_count, 1)
                self.assertEqual(json.loads((out / "limits.json").read_text(encoding="utf-8")), data)


if __name__ == "__main__":
    unittest.main()
