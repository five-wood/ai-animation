"""Standalone, asset-free unit tests for v2r.surface_crossings.

Run with ``python -B video2rig/tools/test_surface_crossings.py``. Add
``--benchmark`` to also time one synthetic, 46,208-triangle folded sheet.
No animation/scene is opened, rendered, modified or needed.
"""
from fractions import Fraction
from itertools import combinations, permutations
from pathlib import Path
import sys
import time
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from v2r.surface_crossings import CandidateLimitExceeded, cross_sections


def _chords(a, b, c, d, x=0):
    """In planes z=0 and y=0, exact x-chords are [a,b] and [c,d]."""
    return np.array([[a+x, 1, 0], [a+x, -1, 0], [2*b-a+x, 1, 0],
                     [c+x, 0, 1], [c+x, 0, -1], [2*d-c+x, 0, 1]], dtype=float)


_TWO = np.arange(6).reshape(2, 3)


def _exact_pair(u, v):
    """Independent scalar oracle for tiny integer triangles (rational math).

    Intersect the edges with the other plane and keep the points inside
    the other CLOSED triangle via its 2D projection. It doesn't use the
    implementation's common-line interval/barycentric midpoint algorithm.
    """
    def sub(p, q):
        return tuple(x-y for x, y in zip(p, q))

    def cross(p, q):
        return (p[1]*q[2] - p[2]*q[1], p[2]*q[0] - p[0]*q[2], p[0]*q[1] - p[1]*q[0])

    def dot(p, q):
        return sum(x*y for x, y in zip(p, q))

    nu, nv = (cross(sub(t[1], t[0]), sub(t[2], t[0])) for t in (u, v))
    du = [dot(sub(p, v[0]), nv) for p in u]
    dv = [dot(sub(p, u[0]), nu) for p in v]
    if not (min(du) < 0 < max(du) and min(dv) < 0 < max(dv)):
        return None
    pts = set()
    for src, distances, dst, normal in ((u, du, v, nv), (v, dv, u, nu)):
        axis = max(range(3), key=lambda k: abs(normal[k]))
        a, b = (axis+1) % 3, (axis+2) % 3
        for i in range(3):
            j = (i+1) % 3
            if distances[i] == 0:
                h = src[i]
            elif distances[i]*distances[j] < 0:
                t = Fraction(distances[i], distances[i]-distances[j])
                h = tuple(x + t*(y-x) for x, y in zip(src[i], src[j]))
            else:
                continue
            orient = [(q[a]-p[a])*(h[b]-p[b]) - (q[b]-p[b])*(h[a]-p[a])
                      for p, q in zip(dst, dst[1:] + dst[:1])]
            if min(orient) >= 0 or max(orient) <= 0:
                pts.add(h)
    if len(pts) < 2:
        return None
    assert len(pts) == 2
    return np.asarray(sorted(pts), dtype=np.float64)


class SurfaceCrossingsTest(unittest.TestCase):
    def assertNoHits(self, v, f, **kwargs):
        p, s, info = cross_sections(v, f, scale=kwargs.pop('scale', 1), **kwargs)
        self.assertEqual((0, 2), p.shape)
        self.assertEqual((0, 2, 3), s.shape)
        self.assertTrue(np.issubdtype(p.dtype, np.integer))
        self.assertTrue(np.issubdtype(s.dtype, np.floating))
        self.assertEqual(info['coverage'], 'complete')
        return info

    def assertChord(self, v, f, expected, scale=1):
        p, s, info = cross_sections(v, f, scale=scale)
        np.testing.assert_array_equal(p, [[0, 1]])
        self.assertEqual(info['broad_candidates'], 1)
        self.assertEqual(info['degenerate'], 0)
        # The API does not require a particular orientation of a chord.
        expected = np.asarray(expected)
        if np.linalg.norm(s[0, 0] / scale - expected[1] / scale) < np.linalg.norm(s[0, 0] / scale - expected[0] / scale):
            s = s[:, ::-1]
        np.testing.assert_allclose(s[0] / scale, expected / scale, rtol=4e-14, atol=8e-14)
        return s[0]

    def test_interval_endpoints_partial_nested_and_coincident(self):
        # With both triangles transverse, some/all boundary hits can be
        # coincident. Never return the union of the chords or a midpoint.
        for a, b, c, d in [(0, 4, 1, 5), (-4, 4, -1, 2), (-2, 3, -2, 3), (3, 5, 1, 6)]:
            with self.subTest(bounds=(a, b, c, d)):
                v = _chords(a, b, c, d)
                self.assertChord(v, _TWO, [[max(a, c), 0, 0], [min(b, d), 0, 0]])

    def test_separated_or_point_only_despite_boxes_and_plane_straddles(self):
        for end in (3, 3.25):
            info = self.assertNoHits(_chords(1, 3, end, 4), _TWO)
            self.assertEqual(info['broad_candidates'], 1)

    def test_single_shared_crossing_vertex_is_not_a_veto(self):
        v = [[0, 0, 0], [3, -1, 0], [3, 1, 0], [2, 0, -2], [2, 0, 2]]
        want = [[0, 0, 0], [2, 0, 0]]
        for ia, ib in zip(permutations([0, 1, 2]), permutations([0, 3, 4])):
            self.assertChord(v, [ia, ib], want)
        # Distinct IDs at identical positions are also valid.
        self.assertChord(np.asarray(v)[[0, 1, 2, 0, 4, 3]], _TWO, want)
        v[3][0] = v[4][0] = -2
        self.assertEqual(self.assertNoHits(v, [[0, 1, 2], [0, 3, 4]])['broad_candidates'], 1)

    def test_contacts_shared_edges_and_coplanarity(self):
        a = [[-2, -1, 0], [2, -1, 0], [0, 3, 0]]
        for desc, v, f in [
            ('indexed hinge', a + [[0, 0, 2]], [[0, 1, 2], [1, 0, 3]]),
            ('split UV seam hinge', a + a[:2] + [[0, 0, 2]], _TWO),
            ('nonadjacent edge flush on interior', a + [[-1, 0, 0], [1, 0, 0], [0, 0, 2]], _TWO),
            ('vertex tangent in interior', a + [[0, 0, 0], [1, 0, 1], [0, 1, 1]], _TWO),
            ('overlapping coplanar interiors', a + [[-1, -2, 0], [1, -2, 0], [0, 1, 0]], _TWO),
            ('reversed coincident faces', a, [[0, 1, 2], [2, 1, 0]]),
        ]:
            with self.subTest(desc=desc):
                self.assertEqual(self.assertNoHits(v, f)['broad_candidates'], 1)

    def test_strict_containment_is_not_a_crossing(self):
        shell = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
        tet = np.array(list(combinations(range(4), 3)))
        info = self.assertNoHits(np.vstack((4*shell, shell)), np.vstack((tet, 4+tet)))
        self.assertEqual(info['broad_candidates'], 28)  # Even all cross-shell boxes overlap.

    def test_original_indices_sorting_and_readonly_inputs(self):
        v = np.vstack((_chords(0, 4, 1, 5), _chords(0, 4, 1, 5, x=100)))
        # First hit is in the second spatial cluster. An unused degenerate
        # face interrupts numbering. Pairs and segments must sort together.
        f = np.array([[9, 11, 10], [3, 4, 5], [0, 0, 0], [6, 7, 8], [0, 1, 2]], np.int32)
        vv, ff = v.copy(), f.copy()
        v.setflags(write=False)
        f.setflags(write=False)
        p, s, info = cross_sections(v, f, scale=1)
        self.assertEqual(info['degenerate'], 1)
        self.assertEqual(info['broad_candidates'], 2)
        np.testing.assert_array_equal(p, [[0, 3], [1, 4]])
        np.testing.assert_allclose(s, [[[101, 0, 0], [104, 0, 0]], [[1, 0, 0], [4, 0, 0]]])
        np.testing.assert_array_equal(v, vv)
        np.testing.assert_array_equal(f, ff)

    def test_scale_rotation_translation_and_winding(self):
        v = _chords(-2, 3, 1, 4)
        # Fixed orthogonal 3D transform, not axis-aligned.
        r, _ = np.linalg.qr(np.array([[1., -2, 4], [1., 3, 1], [-2., 2, 1]]))
        v = v @ r + [2, 5, -3]
        want = np.array([[1., 0, 0], [3., 0, 0]]) @ r + [2, 5, -3]
        for k in (1e-180, 1e-9, 1., 1e8, 1e180):
            for f in (_TWO, _TWO[::-1], _TWO[:, ::-1], [[1, 0, 2], [5, 3, 4]]):
                self.assertChord(v*k, f, want*k, scale=k)
        # Opposing planes/endpoint averages must not use world-origin dots.
        offset = np.array([1., 2., -1.])*2**35
        p, s, _ = cross_sections(_chords(-2, 3, 1, 4) + offset, _TWO, scale=4)
        np.testing.assert_array_equal(p, [[0, 1]])
        np.testing.assert_array_equal(s[0] - offset, [[1, 0, 0], [3, 0, 0]])

    def test_disparate_face_sizes_not_global_absolute_epsilon(self):
        v = _chords(-1, 2, -.5, .5)
        v[3:] *= 2**-34
        self.assertChord(v, _TWO, [[-(2**-35), 0, 0], [2**-35, 0, 0]])
        # A near-coplanar BUT resolvable angle must not just be treated as parallel.
        v = _chords(0, 4, 1, 5)
        v[3:, 1] = v[3:, 2]
        v[3:, 2] *= 1e-8
        self.assertChord(v, _TWO, [[1, 0, 0], [4, 0, 0]])

    def test_empty_degenerate_and_exact_budget_boundaries(self):
        self.assertEqual(self.assertNoHits(np.empty((0, 3)), np.empty((0, 3), int), candidate_limit=0)['faces'], 0)
        self.assertEqual(self.assertNoHits([[0, 0, 0], [1, 1, 1], [2, 2, 2]],
                                          [[0, 0, 1], [0, 1, 2]], candidate_limit=0)['degenerate'], 2)
        v = _chords(0, 4, 1, 5)
        with self.assertRaises(CandidateLimitExceeded) as err:
            cross_sections(v, _TWO, scale=1, candidate_limit=0)
        self.assertEqual(err.exception.candidate_limit, 0)
        self.assertGreaterEqual(err.exception.observed_at_least, 1)
        self.assertEqual(cross_sections(v, _TWO, scale=1, candidate_limit=1)[2]['crossings'], 1)
        # Budget applies BEFORE narrow phase, even if there would be NO hits.
        f = np.tile(_TWO[0], (117, 1))
        count = len(f)*(len(f)-1)//2
        self.assertEqual(self.assertNoHits(v, f, candidate_limit=count)['broad_candidates'], count)
        with self.assertRaises(CandidateLimitExceeded):
            cross_sections(v, f, scale=1, candidate_limit=count-1)

    def test_input_validation(self):
        v = _chords(0, 2, 1, 3)
        for scale in (0, np.nan, -1, np.inf, [1]):
            with self.assertRaises((TypeError, ValueError)):
                cross_sections(v, _TWO, scale=scale)
        for f in ([[0, 1]], _TWO.astype(float), [[0, -1, 1]], [[0, 1, 6]]):
            with self.assertRaises((TypeError, ValueError, IndexError)):
                cross_sections(v, f, scale=1)
        for vbad in (v[:, :2], v * np.nan, v.astype(complex)):
            with self.assertRaises((TypeError, ValueError)):
                cross_sections(vbad, _TWO, scale=1)
        for limit in (-1, .5, True):
            with self.assertRaises((TypeError, ValueError)):
                cross_sections(v, _TWO, scale=1, candidate_limit=limit)

    def test_rational_edge_plane_oracle_and_bruteforce_aabb_count(self):
        rng = np.random.default_rng(20260728)
        v = rng.integers(-7, 8, size=(59, 3))
        f = np.array([rng.choice(len(v), size=3, replace=False) for _ in range(37)])
        t = v[f]
        active = np.flatnonzero(np.cross(t[:, 1]-t[:, 0], t[:, 2]-t[:, 0]).any(axis=1))
        lo, hi = t.min(axis=1), t.max(axis=1)
        triangles = [[tuple(map(int, pt)) for pt in face] for face in t]
        hits, chords = [], []
        candidates = 0
        for i, j in combinations(active, 2):
            candidates += bool((lo[i] <= hi[j]).all() and (lo[j] <= hi[i]).all())
            chord = _exact_pair(triangles[i], triangles[j])
            if chord is not None:
                hits.append((i, j))
                chords.append(chord)
        p, s, info = cross_sections(v, f, scale=14)
        self.assertGreater(len(hits), 20)
        self.assertEqual(info['broad_candidates'], candidates)
        np.testing.assert_array_equal(p, hits)
        for segment, chord in zip(s, chords):
            if np.linalg.norm(segment[0]-chord[1]) < np.linalg.norm(segment[0]-chord[0]):
                segment = segment[::-1]
            np.testing.assert_allclose(segment, chord, rtol=0, atol=3e-12)


def benchmark():
    n = 152
    ids = np.arange((n+1)**2).reshape(n+1, n+1)
    x, y = np.meshgrid(np.linspace(-1, 1, n+1), np.linspace(-1, 1, n+1))
    z = np.cos(2*y) * np.sin(3*x) / 5
    v = np.stack((x, y, z), axis=-1).reshape(-1, 3)
    a, b, c, d = ids[:-1, :-1], ids[1:, :-1], ids[1:, 1:], ids[:-1, 1:]
    f = np.stack((np.stack((a, b, c), -1), np.stack((a, c, d), -1)), axis=-2).reshape(-1, 3)
    start = time.perf_counter()
    p, _, info = cross_sections(v, f, scale=2)
    elapsed = time.perf_counter() - start
    assert len(p) == 0 and info['faces'] == 46208
    print(f"synthetic 46k single frame: {elapsed:.3f} s, {info}", flush=True)


if __name__ == '__main__':
    # Blender passes its own command-line flags; don't feed them to unittest.
    if '--benchmark' in sys.argv:
        benchmark()
    unittest.main(argv=[__file__], verbosity=2)
