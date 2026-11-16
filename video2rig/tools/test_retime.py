"""Frame-rate conversion with locked keyframes (v2r.retime). NumPy only; no Blender, no GPU.

Run: python video2rig/tools/test_retime.py
"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from v2r import retime as rt  # noqa: E402

SAMPLE = HERE.parents[1] / "work/maxkeys/m11101_tex_ladingwu"


def chain_rig(n=4):
    """A straight chain of n bones along +Y, one keypoint at every head and the last tail."""
    bones = []
    for i in range(n):
        M = np.eye(4)
        M[1, 3] = i * 0.25
        bones.append({"name": f"b{i}", "parent": i - 1, "rest": M.tolist(), "length": 0.25, "active": i > 0,
                      "limits": [[-170, 170]] * 3})
    kps = [{"bone": i, "type": "head"} for i in range(n)] + [{"bone": n - 1, "type": "tail"}]
    return {"bones": bones, "keypoints": kps, "world_matrix": np.eye(4).tolist(), "center": [0, 0.5, 0], "size": 1.0}


def axis_quat(axis, ang):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    return np.concatenate([[np.cos(ang / 2)], np.sin(ang / 2) * axis])


def synthetic_motion(rig, T=49, fps=24.0):
    B = len(rig["bones"])
    active = [i for i, b in enumerate(rig["bones"]) if b["active"]]
    t = np.arange(T) / fps
    quat = np.zeros((T, B, 4))
    quat[..., 0] = 1
    for i in active:
        for f in range(T):
            quat[f, i] = axis_quat([np.sin(i), 0.3, np.cos(i)], 0.8 * np.sin(2 * np.pi * 0.7 * t[f] + i))
    G = np.broadcast_to(np.eye(4), (T, 4, 4)).copy()
    for f in range(T):
        G[f, :3, :3] = rt.quat_mat(axis_quat([0, 0, 1], 0.5 * t[f]))
        G[f, :3, 3] = [0.1 * t[f], 0.02 * np.sin(6 * t[f]), 0]
    eul = rt.mat_euler_near(rt.quat_mat(quat[:, active]), np.zeros((T, len(active), 3)))
    kp = rt.RigFK(rig).keypoints(G, quat)
    return {"G": G, "quat": quat, "eul": eul, "kp": kp, "fps": np.float64(fps)}


class TimeMapTests(unittest.TestCase):
    def test_no_extra_anchors_is_uniform(self):
        table, s = rt.time_map(193, 24, 30, [])
        self.assertEqual(len(s), 241)
        np.testing.assert_allclose(s, np.arange(241) * 24 / 30, atol=1e-12)
        self.assertEqual([r["target_frame"] for r in table], [0, 240])

    def test_locked_frames_land_on_integer_frames(self):
        anchors = [11, 14, 23, 35, 101]
        table, s = rt.time_map(193, 24, 30, anchors)
        for a in anchors:
            j = rt.to_target(a, 24, 30)
            self.assertEqual(s[j], float(a), f"source frame {a} must be sampled exactly at target {j}")
            self.assertLessEqual(abs(j / 30 - a / 24), 0.5 / 30 + 1e-12, "shift at most half a target frame")
        self.assertTrue(np.all(np.diff(s) > 0), "time map is strictly increasing")
        self.assertEqual(s[0], 0)
        self.assertEqual(s[-1], 192)

    def test_collision_rejected(self):
        # 60 -> 24: source frames 0 and 1 both round to target 0
        with self.assertRaises(ValueError):
            rt.time_map(20, 60, 24, [1])
        with self.assertRaises(ValueError):
            rt.time_map(20, 24, 30, [25])

    def test_same_fps_is_identity(self):
        _, s = rt.time_map(30, 30, 30, [3, 17])
        np.testing.assert_array_equal(s, np.arange(30))


class ResampleTests(unittest.TestCase):
    def setUp(self):
        self.rig = chain_rig()
        self.motion = synthetic_motion(self.rig)

    def test_locked_poses_are_bit_identical(self):
        anchors = [5, 13, 30]
        out, rep = rt.retime_arrays(self.rig, self.motion, 30, anchors)
        self.assertEqual(rep["target_frames"], 61)
        self.assertAlmostEqual(rep["target_duration_seconds"], rep["source_duration_seconds"])
        for a in [0, 48] + anchors:
            j = rt.to_target(a, 24, 30)
            for k in ("G", "quat", "eul", "kp"):
                np.testing.assert_array_equal(out[k][j], self.motion[k][a], f"{k} at source {a} / target {j}")

    def test_in_between_frames_are_consistent(self):
        out, rep = rt.retime_arrays(self.rig, self.motion, 30, [5, 13, 30])
        fk = rt.RigFK(self.rig)
        np.testing.assert_allclose(fk.keypoints(out["G"], out["quat"]), out["kp"], atol=1e-9)
        active = fk.active
        np.testing.assert_allclose(rt.quat_mat(out["quat"][:, active]), rt.euler_xyz_mat(out["eul"]), atol=1e-9)
        np.testing.assert_allclose(np.linalg.norm(out["quat"], axis=-1), 1, atol=1e-9)
        dots = np.sum(out["quat"][1:] * out["quat"][:-1], -1)
        self.assertTrue(np.all(dots > 0), "quaternions stay sign-continuous")
        # in-betweens stay close to the true motion sampled at the same time
        s = np.array(rep["source_time_of_target_frame"])
        mid = np.flatnonzero(np.abs(s - np.round(s)) > 1e-6)
        truth = synthetic_motion(self.rig, T=481, fps=240.0)    # 10x denser, same curves
        dense = truth["kp"][np.round(s[mid] * 10).astype(int)]
        err = np.abs(out["kp"][mid] - dense).max()
        self.assertLess(err, 0.01, "slerp in-betweens within 1% of body size of the true motion")

    def test_root_centre_moves_linearly(self):
        out, rep = rt.retime_arrays(self.rig, self.motion, 30, [])
        c = np.array(self.rig["center"])
        centre = lambda G: np.einsum("tij,j->ti", G[:, :3, :3], c) + G[:, :3, 3]  # noqa: E731
        s = np.array(rep["source_time_of_target_frame"])
        src = centre(self.motion["G"])
        expect = np.stack([np.interp(s, np.arange(len(src)), src[:, d]) for d in range(3)], 1)
        np.testing.assert_allclose(centre(out["G"]), expect, atol=1e-9)

    def test_rig_mismatch_rejected(self):
        bad = dict(self.motion)
        bad["kp"] = bad["kp"] + 0.1
        with self.assertRaises(ValueError):
            rt.retime_arrays(self.rig, bad, 30, [])

    def test_euler_branch_follows_reference(self):
        e = np.array([[2.9, 0.3, -2.8]])
        R = rt.euler_xyz_mat(e)
        np.testing.assert_allclose(rt.mat_euler_near(R, e + 0.05), e, atol=1e-9)
        np.testing.assert_allclose(rt.mat_euler_near(R, e + 2 * np.pi), e + 2 * np.pi, atol=1e-9)


class RetimeDirectoryTests(unittest.TestCase):
    def test_writes_new_result_and_keeps_source(self):
        rig = chain_rig()
        motion = synthetic_motion(rig)
        with tempfile.TemporaryDirectory() as root:
            proj = Path(root)
            (proj / "rig.json").write_text(json.dumps(rig))
            src = proj / "out/clip"
            src.mkdir(parents=True)
            np.savez(src / "motion.npz", **motion)
            (src / "summary.json").write_text(json.dumps({"frames": 49, "fps": 24.0}))
            keys = {"schema": "v2r.keyframes.artist/1", "keyframes": [
                {"id": "k001", "frame": 0, "type": "start"}, {"id": "k002", "frame": 9, "type": "extreme"},
                {"id": "a001", "frame": 22, "type": "custom", "note": "x"}, {"id": "k003", "frame": 48, "type": "end"}]}
            (src / "keyframes_artist.json").write_text(json.dumps(keys))
            before = (src / "motion.npz").read_bytes()
            rep = rt.retime(str(proj), "clip", target_fps=30, extra_anchors=[30], export=False)
            dst = proj / "out/clip_30fps"
            self.assertEqual((src / "motion.npz").read_bytes(), before)
            self.assertEqual(rep["keyframe_file"], "keyframes_artist.json")
            self.assertEqual([r["source_frame"] for r in rep["locked"]], [0, 9, 22, 30, 48])
            with np.load(dst / "motion.npz") as z:
                out = {k: z[k] for k in z.files}
            self.assertEqual(float(out["fps"]), 30.0)
            self.assertEqual(len(out["G"]), 61)
            np.testing.assert_array_equal(out["quat"][rt.to_target(22, 24, 30)], motion["quat"][22])
            kr = json.loads((dst / "keyframes_retimed.json").read_text(encoding="utf-8"))
            self.assertEqual([(k["source_frame"], k["target_frame"]) for k in kr["keyframes"]],
                             [(0, 0), (9, 11), (22, 28), (48, 60)])
            self.assertEqual(json.loads((dst / "summary.json").read_text())["fps"], 30.0)
            with self.assertRaises(ValueError):
                rt.retime(str(proj), "clip", target_fps=30, export=False)   # never overwrites
            with self.assertRaises(ValueError):
                rt.retime(str(proj), "clip", name="clip", export=False)


class PreviewAndUnlockTests(unittest.TestCase):
    ROWS = [{"id": "k1", "frame": 0, "type": "start"}, {"id": "k2", "frame": 9, "type": "contact"},
            {"id": "k3", "frame": 10, "type": "technical"}, {"id": "k4", "frame": 48, "type": "end"}]

    def test_preview_matches_retime_plan(self):
        p = rt.preview(49, 24, 30, self.ROWS, skip_ids=["k3"], extra_anchors=[20])
        self.assertEqual(p["collisions"], [])
        self.assertEqual([r["source_frame"] for r in p["plan"]["locked"]], [0, 9, 20, 48])
        self.assertEqual([k["locked"] for k in p["keys"]], [True, True, False, True])
        _, rep = rt.retime_arrays(chain_rig(), synthetic_motion(chain_rig()), 30, [9, 20])
        self.assertEqual(p["plan"]["segments"], rep["segments"], "web preview == what the job does")

    def test_collisions_listed_not_raised(self):
        p = rt.preview(49, 60, 24, self.ROWS)
        self.assertEqual(p["collisions"], [{"frames": [9, 10], "target_frame": 4}])
        self.assertIsNone(p["plan"])
        with self.assertRaises(rt.FrameCollision):
            rt.time_map(49, 60, 24, [9, 10])
        with self.assertRaises(ValueError):
            rt.preview(49, 24, 30, self.ROWS, extra_anchors=[49])

    def test_resolve_collisions_matches_web_priority(self):
        rows = self.ROWS + [{"id": "k5", "frame": 11, "type": "breakdown"}]
        skip, dropped = rt.resolve_collisions(rows, 49, 60, 24)
        self.assertEqual(rt.find_collisions(49, 60, 24, rt.choose_anchors(rows, skip)), [])
        self.assertNotIn("k2", skip, "contact outranks technical / breakdown")
        self.assertTrue(skip <= {"k3", "k5"})
        self.assertTrue(all(d["frame"] in (10, 11) for d in dropped))
        self.assertEqual(rt.resolve_collisions(self.ROWS, 49, 24, 30), (set(), []), "24->30 never collides")

    def test_retime_unlock_and_parent_keys(self):
        rig = chain_rig()
        motion = synthetic_motion(rig)
        with tempfile.TemporaryDirectory() as root:
            proj = Path(root)
            (proj / "rig.json").write_text(json.dumps(rig))
            for name, summary in [("clip", {"frames": 49, "fps": 24.0}),
                                  ("clip_stable", {"frames": 49, "fps": 24.0, "stabilized_from": "clip"}),
                                  ("clip_contact", {"frames": 49, "fps": 24.0, "stabilized_from": "clip", "contact_from": "clip_stable"})]:
                (proj / "out" / name).mkdir(parents=True)
                np.savez(proj / "out" / name / "motion.npz", **motion)
                (proj / "out" / name / "summary.json").write_text(json.dumps(summary))
            (proj / "out/clip/keyframes_artist.json").write_text(json.dumps({"keyframes": self.ROWS}))
            self.assertEqual(rt.keyframe_source(str(proj), "clip_contact"), "clip", "walks contact -> stable -> clip")
            rep = rt.retime(str(proj), "clip_contact", target_fps=30, skip_ids=["k3"], export=False)
            self.assertEqual(rep["keyframe_source"], "clip")
            self.assertEqual([r["source_frame"] for r in rep["locked"]], [0, 9, 48])
            kr = json.loads((proj / "out/clip_contact_30fps/keyframes_retimed.json").read_text(encoding="utf-8"))
            self.assertEqual([k["locked"] for k in kr["keyframes"]], [True, True, False, True])
            with self.assertRaises(ValueError):
                rt.retime(str(proj), "clip", name="n2", skip_ids=["nope"], export=False)
            (proj / "out/clip_stable/summary.json").write_text(json.dumps({"frames": 40, "fps": 24.0}))
            with self.assertRaises(ValueError):
                rt.retime(str(proj), "clip_contact", name="n3", keys_from="clip_stable", export=False)


@unittest.skipUnless((SAMPLE / "motion_temporal.npz").is_file(), "sample not present")
class RealSampleTests(unittest.TestCase):
    """ladingwu: 193 frames @ 24fps, 34 artist keyframes -> 241 frames @ 30fps."""

    def test_artist_keys_exact(self):
        rig = json.loads((SAMPLE / "rig.json").read_text(encoding="utf-8"))
        with np.load(SAMPLE / "motion_temporal.npz") as z:
            motion = {k: z[k].copy() for k in z.files}
        art = json.loads((SAMPLE / "keyframes_artist.json").read_text(encoding="utf-8"))
        frames = [k["frame"] for k in art["keyframes"]]
        out, rep = rt.retime_arrays(rig, motion, 30, frames)
        self.assertEqual(rep["target_frames"], 241)
        self.assertLess(rep["fk_check_max"], 1e-4)
        self.assertLessEqual(rep["locked_shift_ms_max"], 1000 / 60 + 1e-9)
        for f in frames:
            j = rt.to_target(f, 24, 30)
            for k in ("G", "quat", "eul", "kp"):
                np.testing.assert_array_equal(out[k][j], motion[k][f])
        fk = rt.RigFK(rig)
        err = np.abs(fk.keypoints(out["G"], out["quat"]) - out["kp"]).max()
        self.assertLess(err, 1e-4 * rig["size"] + 1e-5)
        # no new jumps: largest per-frame keypoint step at 30fps vs 24fps scaled by 24/30
        step = lambda kp: np.linalg.norm(np.diff(kp, axis=0), axis=-1).max()  # noqa: E731
        self.assertLess(step(out["kp"]), step(motion["kp"]) * 1.1)
        lo, hi = fk.limits[..., 0], fk.limits[..., 1]
        self.assertTrue(np.all(out["eul"] >= lo - 1e-9) and np.all(out["eul"] <= hi + 1e-9), "joint limits kept")
        self.assertEqual(rep["euler_outside_limits_channels"], 0)
        np.testing.assert_allclose(rt.quat_mat(out["quat"][:, fk.active]), rt.euler_xyz_mat(out["eul"]), atol=1e-6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
