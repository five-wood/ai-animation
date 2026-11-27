"""CPU tests of mixed Euler/cone limits, solvers and export on synthetic rigs."""
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from test_layered import observe, toy
from v2r.geom import Cams, Skeleton, euler_xyz_np, quat_to_mat_np
from v2r.joint_cones import compose, decompose, euler_from_matrix, limit_excess
from v2r.limits import limit_report, soft_box
from v2r.pose_limits import PoseLimits, cone_spec, configure_rig
from v2r.solve import fit, triangulate_all
from v2r.solve_layered import solve_layered, split_layers
from v2r.solve_temporal import fit_temporal


ARM = "Bip001 L UpperArm"


def spec(axis=(0, 1, 0)):
    return {"axis": list(axis), "swing_radii_deg": [20, 20], "swing_center_deg": [0, 0],
            "swing_angle_deg": 0, "twist_bounds_deg": [-15, 15], "source": "fixture"}


def toy_with_cones(joints):
    """Give only the named toy bones a cone; leave the remaining Euler boxes alone."""
    rig, studio = toy()
    bones = {b["name"]: b for b in rig["bones"]}
    for name, rule in joints.items():
        bones[name]["joint_cone"] = rule
    return rig, studio


def constrained_report(out, rig, soft=None):
    return limit_report(out["eul"], rig, soft_box(out["skeleton"], soft), fps=30, local_rot=out["local_rot"])


class TestPoseLimits(unittest.TestCase):
    def test_configure_rig_converts_existing_ranges_only_on_opt_in(self):
        rig, _ = toy()
        # The arm's tail points along local +Y. Choose asymmetric X/Z ranges
        # so that both the ellipse's centre and its orientation are testable.
        rig["bones"][6]["limits"] = [[-10, 30], [-15, 25], [-35, 25]]
        rig["bones"][6]["limits_note"] = "twist=Y"
        rig["bones"][4]["limits_source"] = "override"
        rig["bones"][5]["hinge"] = "X"
        original = deepcopy(rig)

        for euler in (configure_rig(rig), configure_rig(rig, model="euler")):
            self.assertEqual(euler, original)
            self.assertFalse(PoseLimits(Skeleton(euler)).cone)
        with self.assertRaisesRegex(ValueError, "model"):
            configure_rig(rig, model="unknown")

        r = configure_rig(rig, model="cone")
        self.assertEqual(rig, original)
        axis, radii, twist, center, angle = cone_spec(r["bones"][6]["joint_cone"])
        np.testing.assert_allclose(axis, [0, 1, 0])
        np.testing.assert_allclose(np.degrees(twist), [-15, 25])
        np.testing.assert_allclose(np.degrees(center), [10, -5])
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        np.testing.assert_allclose(rotation @ np.diag(np.degrees(radii)**2) @ rotation.T,
                                   np.diag([20**2, 30**2]), atol=1e-8)
        # A manually configured Euler box and a hinge must not be replaced by cones.
        for i in (4, 5):
            self.assertEqual(r["bones"][i], original["bones"][i])
            self.assertIn(r["bones"][i]["name"], r["joint_limit_config"]["euler_fallback_bones"])
        self.assertIn(ARM, r["joint_limit_config"]["cone_bones"])

    def test_invalid_synthetic_cone_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "swing chart"):
            cone_spec(dict(spec(), swing_center_deg=[170, 0]))

    def test_selective_soft_limit_leaves_other_cones_and_boxes_hard(self):
        rig, _ = toy_with_cones({ARM: spec(), "Hair01": spec()})
        sk = Skeleton(rig)
        arm = sk.active.index(6)
        hard = PoseLimits(sk)
        soft = PoseLimits(sk, {'weight':1, 'bones':[ARM]})
        raw = torch.full((2,sk.A,3), 2.0)
        E0, R0, _ = hard.decode(raw)
        E, R, st = soft.decode(raw)
        rest = [k for k in range(sk.A) if k != arm]
        self.assertTrue(torch.equal(E[:,rest], E0[:,rest]))
        self.assertTrue(torch.equal(R[:,rest], R0[:,rest]))
        self.assertFalse(torch.equal(R[:,arm], R0[:,arm]))
        self.assertGreater(float(soft.penalty(E,st)), 0)
        subset = PoseLimits(sk, {'weight':1, 'bones':[ARM]}, columns=[arm,rest[0]])
        self.assertEqual(subset.soft['selected'].tolist(), [True,False])
        with self.assertRaisesRegex(ValueError,'unknown soft limit bones'):
            PoseLimits(sk, {'bones':['missing']})

    def test_downstream_cannot_silently_reapply_an_euler_box(self):
        from v2r.retime import resample

        with self.assertRaisesRegex(ValueError, "swing/twist-limited"):
            resample(None, {"joint_cones_json": json.dumps({ARM: spec()})}, [])

    def test_hard_cone_excludes_diagonal_euler_corner_without_changing_twist(self):
        rig, _ = toy_with_cones({ARM: spec()})
        sk = Skeleton(rig)
        j = sk.active.index(6)
        shape = (3, sk.A, 3)
        desired = np.tile(np.eye(3), (*shape[:2], 1, 1))
        desired[:, j] = compose(np.radians([[20, 20], [19, 0], [0, 0]]), np.radians([12, 12, 12]))
        eul = torch.as_tensor(euler_from_matrix(desired), dtype=sk.dtype)
        R0 = torch.as_tensor(desired, dtype=sk.dtype)
        hard = PoseLimits(sk)
        E, R, coords = hard.decode(hard.encode(eul, R0, margin=.01))
        swing, twist = coords
        np.testing.assert_allclose(twist.numpy(), np.radians(12), atol=1e-6)
        self.assertLess(float(torch.linalg.vector_norm(swing[0, 0])), np.radians(20))
        np.testing.assert_allclose(R[1:, j], R0[1:, j], atol=1e-6)
        np.testing.assert_allclose(euler_xyz_np(hard.output_euler(E, R).numpy()), R.numpy(), atol=1e-6)
        # A larger box may follow the same diagonal; the loss is zero only inside the ellipse.
        soft = PoseLimits(sk, {"weight": .03})
        pe = soft.encode(eul, R0).detach().requires_grad_(True)
        E, R, coords = soft.decode(pe)
        self.assertAlmostEqual(float(soft.penalty(E, coords)), .03 * ((20 * np.sqrt(2) - 20) / 10)**2 / 3, places=6)
        soft.penalty(E, coords).backward()
        self.assertTrue(torch.isfinite(pe.grad).all())
        self.assertGreater(float(pe.grad[0, j, :2].sum()), 0)
        self.assertTrue(torch.all(pe.grad[1:] == 0))
        rep = limit_report(soft.output_euler(E, R).detach().numpy(), rig, soft.soft, fps=30, local_rot=R.detach().numpy())
        self.assertEqual(rep["outside_frame_count"], 1)
        self.assertEqual((rep["channels"][0]["bone"], rep["channels"][0]["axis"], rep["channels"][0]["peak_frame"]),
                         (ARM, "swing", 0))

    def test_wrapped_twist_preserves_feasible_rotations_and_reports_both_sides(self):
        rule = dict(spec(), twist_bounds_deg=[170, 190])
        rig, _ = toy_with_cones({ARM: rule})
        sk = Skeleton(rig)
        j = sk.active.index(6)
        R = np.tile(np.eye(3), (4, sk.A, 1, 1))
        R[:, j] = compose(np.zeros((4, 2)), np.radians([178, -175, 161, -159]))
        hard = PoseLimits(sk)
        target = torch.as_tensor(R, dtype=sk.dtype)
        E = torch.as_tensor(euler_from_matrix(R), dtype=sk.dtype)
        _, projected, (_, twist) = hard.decode(hard.encode(E, target))
        np.testing.assert_allclose(projected[:2, j], target[:2, j], atol=1e-6)
        np.testing.assert_allclose(np.degrees(twist[:, 0].numpy()), [178, 185, 170, 190], atol=.01)
        rep = limit_report(E.numpy(), rig, fps=30, local_rot=R)
        self.assertEqual(rep["outside_frame_count"], 2)
        self.assertEqual(rep["channels"][0]["axis"], "twist")
        self.assertEqual([r["side"] for r in rep["channels"][0]["outside_ranges"]], ["lo", "hi"])

    def test_animate_cone_exports_rotations_limits_and_diagnostics(self):
        from v2r import pipeline

        rig, studio = toy()
        rig["edges"] = [[0, 1], [1, 2], [2, 3], [3, 4], [8, 9]]
        rig["bones"][6].update(limits=[[-20, 20], [-15, 15], [-20, 20]], limits_note="twist=Y")
        rig["bones"][4]["limits_source"] = "override"
        motion = {ARM: lambda t: euler_from_matrix(compose(np.radians([8 * t, 4 * t]), 0.0))}
        uv, _, _ = observe(rig, studio, motion, T=4)
        conf = np.ones(uv.shape[:-1])
        frame = np.zeros((128, 256, 3), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            root.joinpath("rig.json").write_text(json.dumps(rig), encoding="utf-8")
            root.joinpath("studio.json").write_text(json.dumps(studio), encoding="utf-8")
            with (patch.object(pipeline, "read_video_frames", return_value=([frame] * 4, 30)),
                  patch.object(pipeline, "load_reader", return_value=(None, None)),
                  patch.object(pipeline, "run_reader", return_value=(uv, conf, np.zeros_like(conf))),
                  patch.object(pipeline, "make_diagnostic_video"), patch.object(pipeline, "run_blender") as export):
                out, sol, summary = pipeline.animate(root, "clip.mp4", split="half", device="cpu",
                                                      iters=8, render=False, limit_model="cone")
            out = Path(out)
            limits = summary["joint_limits"]
            with np.load(out / "motion.npz") as motion:
                cones = json.loads(str(motion["joint_cones_json"]))
                self.assertCountEqual(cones, limits["cone_bones"])
                self.assertEqual(cones[ARM]["twist_bounds_deg"], [-15, 15])
                self.assertNotIn("Hair01", cones)
                np.testing.assert_allclose(quat_to_mat_np(motion["quat"][:, sol["skeleton"].active]),
                                           sol["local_rot"], atol=1e-6)
            self.assertEqual(limits["requested_model"], "cone")
            self.assertIn("Hair01", limits["euler_fallback_bones"])
            self.assertEqual(json.loads((out / "diagnostics.json").read_text())["joint_limits"], limits)
            report = json.loads((out / limits["report"]).read_text())
            self.assertEqual(report["model"], "mixed")
            self.assertEqual(report["outside_frame_count"], 0)
            export.assert_called_once()
            self.assertEqual(json.loads((root / "rig.json").read_text()), rig)

    def test_solvers_preserve_matrices_and_layered_primary(self):
        rig, studio = toy_with_cones({ARM: spec(), "Hair01": spec()})
        motion = {ARM: lambda t: euler_from_matrix(compose(np.radians([3 * t, 3 * t]), 0.0)),
                  "Hair01": lambda t: euler_from_matrix(compose(np.radians([2 * t, -2 * t]), 0.0))}
        uv, _, _ = observe(rig, studio, motion, T=9)
        weights = np.ones(uv.shape[:-1])
        X, _ = triangulate_all(Cams(studio), uv, weights)
        static = dict(device="cpu", verbose=False)
        legacy = fit(rig, studio, uv, weights, X, iters=160, **static)
        temporal = fit_temporal(rig, studio, uv, weights, X, 30, iters=70, initial=legacy, **static)
        layered = solve_layered(rig, studio, uv, weights, X, 30, iters=160, secondary_iters=120, **static)
        lay = split_layers(rig)
        self.assertEqual(layered["solver_info"]["check"]["primary_eul_max_change_rad"], 0)
        self.assertLess(layered["solver_info"]["check"]["primary_world_max_change"], 3e-7)
        primary = [legacy["skeleton"].active.index(i) for i in lay["primary"]]
        self.assertEqual(len(primary), 4)
        for sol in (legacy, temporal, layered):
            R, s = sol["local_rot"], sol["skeleton"]
            self.assertTrue(np.isfinite(sol["rep_px"]).all())
            self.assertEqual(constrained_report(sol, rig)["outside_frame_count"], 0)
            np.testing.assert_allclose(euler_xyz_np(sol["eul"]), R, atol=2e-6)
            np.testing.assert_allclose(quat_to_mat_np(s.local_quats_from_rot(R)[:, s.active]), R, atol=2e-6)
            j = s.active.index(6)
            a, radii, tw, center, angle = cone_spec(spec())
            swing, twist = decompose(R[:, j], axis=a)
            ex = limit_excess(swing, twist, radii, tw, swing_center=center, swing_angle=angle)
            self.assertLess(max(np.max(ex[0]), np.max(ex[1])), 2e-6)


if __name__ == "__main__":
    unittest.main()
