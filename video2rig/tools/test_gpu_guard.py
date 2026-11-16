"""Gradient spike guard (train.SpikeGuard) and GPU memory guard (gpuguard).

CPU-only parts always run.  The memory scan tests run only with a GPU; with V2R_GPU_GUARD_EXPECT_BAD=1 the test
also requires that the scan finds bad memory (use on the server with the known faulty card)."""
import os
import sys
import json
import math
import tempfile
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from v2r.train import SpikeGuard  # noqa: E402
from v2r import gpuguard  # noqa: E402

try:
    import torch
    HAVE_GPU = torch.cuda.is_available()
except ImportError:
    HAVE_GPU = False


class TestSpikeGuard(unittest.TestCase):
    def test_warmup_accepts_everything_finite(self):
        g = SpikeGuard(factor=20, warmup=10)
        for i, n in enumerate([1.0, 500.0, 2.0, 1e6] + [1.0] * 6):
            self.assertTrue(g.check(n, i))
        self.assertEqual(g.skipped, 0)

    def test_nonfinite_always_skipped(self):
        g = SpikeGuard(factor=20, warmup=100)
        self.assertFalse(g.check(float("nan"), 0))
        self.assertFalse(g.check(float("inf"), 1))
        self.assertEqual(g.skipped, 2)
        g0 = SpikeGuard(factor=0)
        self.assertFalse(g0.check(float("nan"), 0))

    def test_spike_skipped_normal_kept(self):
        rng = np.random.default_rng(0)
        g = SpikeGuard(factor=20, warmup=50, window=100)
        for i in range(200):
            self.assertTrue(g.check(float(rng.uniform(3, 10)), i))
        ref = g.ref()
        self.assertTrue(3 < ref < 10)
        self.assertTrue(g.check(15 * ref, 200))     # large but plausible: applied
        self.assertFalse(g.check(25 * ref, 201))    # spike: skipped
        self.assertFalse(g.check(1e7, 202))
        self.assertEqual(g.skipped, 2)
        # skipped norms do not enter the reference
        self.assertAlmostEqual(g.ref(), ref, delta=ref * 0.2)
        s = g.epoch_summary()
        self.assertEqual(s["skipped_steps"], 2)
        self.assertEqual(s["skipped_steps_total"], 2)
        self.assertGreater(s["grad_norm_max"], 1e6)
        self.assertEqual(g.epoch_summary()["skipped_steps"], 0)  # per-epoch counter resets
        self.assertEqual(len(g.events), 2)
        self.assertEqual(g.events[1]["step"], 202)

    def test_factor_zero_disables_spike_check(self):
        g = SpikeGuard(factor=0, warmup=0)
        for i in range(10):
            g.check(1.0, i)
        self.assertTrue(g.check(1e9, 10))

    def test_reference_follows_slow_drift(self):
        g = SpikeGuard(factor=20, warmup=10, window=50)
        n = 10.0
        for i in range(2000):  # gradients shrink 100x over training: never skipped
            n *= 0.9977
            self.assertTrue(g.check(n, i))
        self.assertEqual(g.skipped, 0)


class TestGuardSwitches(unittest.TestCase):
    def test_disabled_by_env(self):
        with mock.patch.dict(os.environ, {"V2R_GPU_GUARD": "0"}):
            self.assertIsNone(gpuguard.reserve_bad_memory())

    def test_abort_when_too_much_bad_memory(self):
        fake = {"bad_chunks": 40, "bad_mb": 2560, "bad_words": 9, "tested_mb": 20000, "seconds": 1.0}
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.dict(os.environ, {"V2R_GPU_GUARD": "1", "V2R_GPU_MAX_BAD_MB": "1024",
                                             "V2R_GPU_HEALTH_LOG": os.path.join(d, "h.jsonl")}), \
                mock.patch.object(gpuguard, "scan", return_value=dict(fake)), \
                mock.patch.object(gpuguard, "_REPORT", None), \
                mock.patch("torch.cuda.is_available", return_value=True):
            with self.assertRaises(SystemExit) as cm:
                gpuguard.reserve_bad_memory(quiet=True)
            self.assertIn("GPU MEMORY FAULT", str(cm.exception))
            with open(os.path.join(d, "h.jsonl")) as f:
                rec = json.loads(f.read().splitlines()[-1])
            self.assertEqual(rec["action"], "abort")

    def test_reserved_logged(self):
        fake = {"bad_chunks": 1, "bad_mb": 64, "bad_words": 2600, "tested_mb": 20000, "seconds": 1.0}
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.dict(os.environ, {"V2R_GPU_GUARD": "1", "V2R_GPU_HEALTH_LOG": os.path.join(d, "h.jsonl")}), \
                mock.patch.object(gpuguard, "scan", return_value=dict(fake)), \
                mock.patch.object(gpuguard, "_REPORT", None), \
                mock.patch("torch.cuda.is_available", return_value=True):
            rep = gpuguard.reserve_bad_memory(quiet=True)
            self.assertEqual(rep["action"], "reserved")
            with open(os.path.join(d, "h.jsonl")) as f:
                self.assertEqual(json.loads(f.read())["bad_mb"], 64)


@unittest.skipUnless(HAVE_GPU, "needs a GPU")
class TestScanOnGPU(unittest.TestCase):
    def test_scan_holds_bad_and_frees_good(self):
        before = torch.cuda.memory_allocated()
        rep = gpuguard.scan(hold=False, margin_mb=1024)
        self.assertGreater(rep["tested_mb"], 0)
        self.assertEqual(torch.cuda.memory_allocated(), before)  # nothing kept with hold=False
        # the scan's own allocation does not count as the job's peak memory
        self.assertLess(torch.cuda.max_memory_allocated() - before, 64 * 2 ** 20)
        if os.environ.get("V2R_GPU_GUARD_EXPECT_BAD") == "1":
            self.assertGreater(rep["bad_chunks"], 0, "the known faulty card should show bad memory")

    def test_reserved_memory_is_not_reused(self):
        """The real check: after reserving, a second scan of ALL remaining free memory finds no bad memory
        (the bad physical memory is held, so nothing else can be given it)."""
        n0 = len(gpuguard._HELD)
        rep = gpuguard.scan(hold=True, margin_mb=1024)
        self.assertEqual(len(gpuguard._HELD) - n0, rep["bad_chunks"])
        again = [gpuguard.scan(hold=False, margin_mb=1024) for _ in range(2)]
        for r in again:
            self.assertEqual(r["bad_chunks"], 0, f"bad memory still reachable after reserving: {r}")
        del gpuguard._HELD[n0:]
        torch.cuda.empty_cache()
        if rep["bad_chunks"]:  # released again: the next scan sees it again
            self.assertGreater(gpuguard.scan(hold=False, margin_mb=1024)["bad_chunks"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
