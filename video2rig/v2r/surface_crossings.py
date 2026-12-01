"""Unlabelled, two-sided *surface* crossings of one triangle mesh in world space.

The broad phase is a conservative float64 AABB BVH, also inside Blender. It does
not rely on a polygon overlap API's treatment of adjacency or float32 rounding.
A hit is a positive-length noncoplanar chord with relative interior in BOTH
triangles. Containment, proximity, coplanar overlap and boundary contact alone
are not hits. This is a floating-point predicate, not exact arithmetic.
"""
import math
import operator

import numpy as np

__all__ = ["cross_sections", "CandidateLimitExceeded"]

_REL = 64.0 * np.finfo(np.float64).eps
_LEAF = 8
_NODE_BATCH = 1024
_LEAF_BATCH = 256


class CandidateLimitExceeded(RuntimeError):
    """The number of unique nondegenerate closed-AABB pairs exceeds the budget."""

    def __init__(self, limit, observed):
        self.candidate_limit = limit
        self.observed_at_least = observed
        super().__init__(f"broad-phase candidate_limit={limit} exceeded "
                         f"(at least {observed} unique pairs); no partial result")


def _dot(a, b):
    return np.einsum('...i,...i->...', a, b)


def _face_geometry(tri):
    # Rescale EACH face before squaring: small faces in a big mesh aren't
    # degenerate merely because the mesh (or the supplied scale) is large.
    ab = tri[:, 1] - tri[:, 0]
    ac = tri[:, 2] - tri[:, 0]
    bc = tri[:, 2] - tri[:, 1]
    unit = np.maximum.reduce([np.abs(d).max(axis=1) for d in (ab, ac, bc)])
    divisor = np.where(unit > 0, unit, 1.0)[:, None]
    ab /= divisor
    ac /= divisor
    bc /= divisor
    longest2 = np.maximum.reduce([_dot(d, d) for d in (ab, ac, bc)])
    normal = np.cross(ab, ac)
    area2 = np.sqrt(_dot(normal, normal))
    ok = area2 > _REL * longest2
    normal /= np.where(ok, area2, 1.0)[:, None]
    return np.flatnonzero(ok), normal, unit * np.sqrt(longest2), area2 / np.where(ok, longest2, 1.0)


def _bvh(lo, hi, active):
    """Complete binary tree of median-split groups; padding is only in leaves."""
    nleaves = 1 << max(0, ((len(active) - 1) // _LEAF).bit_length())
    # Balance the last, partially filled leaves without duplicating face IDs.
    # Partition a power-of-two set of slots level-by-level along the largest
    # centroid spread of each node. Sentinels sort to the end of each group.
    width = (len(active) + nleaves - 1) // nleaves
    count = width * nleaves
    centers = (lo + hi) * 0.5
    ids = np.full((1, count), -1, dtype=np.intp)
    ids[0, :len(active)] = active
    for _ in range(nleaves.bit_length() - 1):
        c = centers[ids]
        valid = ids >= 0
        # Padded nodes can be wholly empty after some splits.
        upper = np.where(valid[..., None], c, -np.inf).max(axis=1)
        lower = np.where(valid[..., None], c, np.inf).min(axis=1)
        axis = (upper - lower).argmax(axis=1)
        key = np.take_along_axis(c, axis[:, None, None], axis=2)[..., 0]
        key = np.where(valid, key, np.inf)
        half = ids.shape[1] // 2
        order = np.argpartition(key, half, axis=1)
        ids = np.take_along_axis(ids, order, axis=1).reshape(-1, half)

    bounds_lo = np.empty((2 * nleaves, 3), dtype=np.float64)
    bounds_hi = np.empty_like(bounds_lo)
    bounds_lo[nleaves:] = np.where(ids[..., None] >= 0, lo[ids], np.inf).min(axis=1)
    bounds_hi[nleaves:] = np.where(ids[..., None] >= 0, hi[ids], -np.inf).max(axis=1)
    end = nleaves
    while end > 1:
        bounds_lo[end // 2:end] = np.minimum(bounds_lo[end:2*end:2], bounds_lo[end+1:2*end:2])
        bounds_hi[end // 2:end] = np.maximum(bounds_hi[end:2*end:2], bounds_hi[end+1:2*end:2])
        end //= 2
    return ids, bounds_lo, bounds_hi


def _aabb_pairs(lo, hi, active):
    """Stream unique unordered closed face-AABB pairs, with bounded work arrays."""
    leaves, tree_lo, tree_hi = _bvh(lo, hi, active)
    n = len(leaves)
    upper = np.triu(np.ones((leaves.shape[1], leaves.shape[1]), dtype=bool), 1)

    def visit(a, b):
        # All pairs in this call have the same depth. a == b visits LL, LR,
        # RR; a != b visits all four children. Thus no reverse duplicates.
        if a[0] < n:
            ca = np.column_stack((2*a, 2*a, 2*a+1, 2*a+1)).ravel()
            cb = np.column_stack((2*b, 2*b+1, 2*b, 2*b+1)).ravel()
            keep = ((ca <= cb) & (tree_lo[ca] <= tree_hi[cb]).all(axis=1)
                    & (tree_lo[cb] <= tree_hi[ca]).all(axis=1))
            ca, cb = ca[keep], cb[keep]
            for start in range(0, len(ca), _NODE_BATCH):
                yield from visit(ca[start:start+_NODE_BATCH], cb[start:start+_NODE_BATCH])
            return
        for start in range(0, len(a), _LEAF_BATCH):
            x, y = a[start:start+_LEAF_BATCH], b[start:start+_LEAF_BATCH]
            i, j = leaves[x-n], leaves[y-n]
            keep = (i[:, :, None] >= 0) & (j[:, None, :] >= 0)
            keep &= (x != y)[:, None, None] | upper
            # Test closed (unexpanded) boxes in float64. Comparison by axis
            # avoids a (batch, leaf, leaf, 3) temporary in this hot loop.
            for k in range(3):
                keep &= lo[i, k][:, :, None] <= hi[j, k][:, None, :]
                keep &= hi[i, k][:, :, None] >= lo[j, k][:, None, :]
            group, p, q = np.nonzero(keep)
            if len(group):
                u, v = i[group, p], j[group, q]
                yield np.minimum(u, v), np.maximum(u, v)

    root = np.array([1], dtype=np.intp)
    yield from visit(root, root)


def _plane_chord(t, d):
    """Both signs are present. Join singleton-side vertex to the other two.

    A vertex ON the plane is included, not thrown away as a zero-distance
    edge case. Interpolate from the nearer endpoint to avoid cancellation.
    """
    m = np.arange(len(t))
    s = np.where((d > 0).sum(axis=1) == 1, d.argmax(axis=1), d.argmin(axis=1))
    others = (s[:, None] + [1, 2]) % 3
    p, q = t[m, s][:, None], t[m[:, None], others]
    a, b = d[m, s][:, None], d[m[:, None], others]
    denom = a - b
    return np.where((np.abs(a) <= np.abs(b))[..., None],
                    p + (a / denom)[..., None] * (q - p),
                    q + (-b / denom)[..., None] * (p - q))


def _interior(t, mid, n, area2):
    # Each oriented subtriangle's doubled area / the full doubled area
    # equals the barycentric weight opposite that edge. No Gram determinant.
    edges = t[:, [1, 2, 0]] - t
    oriented = _dot(np.cross(edges, mid[:, None] - t), n[:, None])
    return (oriented > (_REL * area2)[:, None]).all(axis=1)


def _narrow(i, j, tri, faces, normal, longest, shape_area, exponent):
    line = np.cross(normal[i], normal[j])
    sine = np.sqrt(_dot(line, line))
    ok = sine > _REL
    if not ok.any():
        return None
    i, j, line = i[ok], j[ok], line[ok] / sine[ok, None]
    same = faces[i, :, None] == faces[j, None, :]
    # Sharing TWO vertices confines the intersection of distinct planes to
    # the shared edge. Sharing ONE vertex emphatically does not.
    ok = same.any(axis=2).sum(axis=1) < 2
    if not ok.any():
        return None
    i, j, line, same = i[ok], j[ok], line[ok], same[ok]

    unit = np.maximum(longest[i], longest[j])
    u0, v0 = tri[i], tri[j]
    anchor = u0[:, :1]
    u = (u0 - anchor) / unit[:, None, None]
    v = (v0 - anchor) / unit[:, None, None]
    da = _dot((u0 - v0[:, :1]) / unit[:, None, None], normal[j, None])
    db = _dot(v, normal[i, None])
    da[same.any(axis=2)] = 0.0
    db[same.any(axis=1)] = 0.0
    ru, rv = longest[i] / unit, longest[j] / unit
    ta, tb = _REL * ru, _REL * rv
    ok = ((da.min(axis=1) < -ta) & (da.max(axis=1) > ta)
          & (db.min(axis=1) < -tb) & (db.max(axis=1) > tb))
    if not ok.any():
        return None
    i, j, u, v, line = i[ok], j[ok], u[ok], v[ok], line[ok]
    # Canonical line direction (largest-magnitude component positive), so
    # changing a winding does not reverse the returned segment.
    row = np.arange(len(line))
    line[line[row, np.abs(line).argmax(axis=1)] < 0] *= -1
    a, b = _plane_chord(u, da[ok]), _plane_chord(v, db[ok])
    za, zb = _dot(a, line[:, None]), _dot(b, line[:, None])
    a0, a1 = za.argmin(axis=1), za.argmax(axis=1)
    b0, b1 = zb.argmin(axis=1), zb.argmax(axis=1)
    az0, az1, bz0, bz1 = za[row, a0], za[row, a1], zb[row, b0], zb[row, b1]
    good = np.minimum(az1, bz1) - np.maximum(az0, bz0) > _REL
    if not good.any():
        return None
    p = np.where((az0 >= bz0)[:, None], a[row, a0], b[row, b0])[good]
    q = np.where((az1 <= bz1)[:, None], a[row, a1], b[row, b1])[good]
    i, j = i[good], j[good]
    mid = (p + q) * 0.5
    inside = (_interior(u[good], mid, normal[i], shape_area[i] * ru[ok][good]**2)
              & _interior(v[good], mid, normal[j], shape_area[j] * rv[ok][good]**2))
    if not inside.any():
        return None
    seg = np.stack((p[inside], q[inside]), axis=1)
    seg = np.ldexp(anchor[ok][good][inside] + seg * unit[ok][good][inside, None, None], exponent)
    if not np.isfinite(seg).all() or (seg[:, 0] == seg[:, 1]).all(axis=1).any():
        raise FloatingPointError("crossing endpoints are not representable in float64 world coordinates")
    return np.column_stack((i[inside], j[inside])), seg


def cross_sections(vertices, faces, *, scale, candidate_limit=1200000):
    """Return ``(pairs[N,2], segments[N,2,3], info)`` without modifying input.

    ``vertices[V,3]`` are finite world coordinates, ``faces[F,3]`` integer
    indices in the original face order. All faces enter; no mesh, patch, rig,
    frame, winding or other label is consulted. ``pairs`` contains unique
    lexicographically sorted original IDs (i < j); endpoints are in world
    units. This measures surface crossings, NOT solid intersection or depth.

    ``scale`` must be a positive finite reference length. A nearby power of
    two conditions coordinates without introducing division rounding. All
    geometric tolerances are dimensionless: 64 * eps64 for face area2 /
    longest_edge**2, plane-angle sine, sidedness / each tested face's edge,
    common chord length / larger edge, and the midpoint barycentric weights.
    Values at numerical resolution (e.g. an almost coplanar contact) need not
    be classified as crossings. World coordinates must resolve the endpoints.

    ``info['degenerate']`` counts unusable faces; ``broad_candidates`` counts
    every unordered pair of nondegenerate faces with overlapping CLOSED AABBs
    before any topology/narrow tests. ``coverage == 'complete'`` means the
    entire input was checked under this policy. Exceeding ``candidate_limit``
    raises CandidateLimitExceeded instead of returning partial coverage.
    """
    if isinstance(candidate_limit, (bool, np.bool_)):
        raise TypeError("candidate_limit must be a nonnegative integer")
    limit = operator.index(candidate_limit)
    if limit < 0:
        raise ValueError("candidate_limit must be nonnegative")
    if np.ndim(scale) != 0 or isinstance(scale, (bool, np.bool_)):
        raise ValueError("scale must be a positive finite length")
    scale = float(scale)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be a positive finite length")
    v = np.asarray(vertices)
    f = np.asarray(faces)
    if v.ndim != 2 or v.shape[1] != 3 or v.dtype.kind not in 'fiu':
        raise ValueError("vertices must be a numeric (V, 3) array")
    if f.ndim != 2 or f.shape[1] != 3 or f.dtype.kind not in 'iu':
        raise ValueError("faces must be an integer (F, 3) array")
    v = np.asarray(v, dtype=np.float64)
    if not np.isfinite(v).all():
        raise ValueError("vertices must be finite")
    if f.size and (f.min() < 0 or f.max() >= len(v)):
        raise IndexError("face vertex index out of bounds")
    f = np.asarray(f, dtype=np.intp)
    exponent = math.frexp(scale)[1]
    if v.size:
        # Keep ample exponent headroom even for an unrelated reference scale.
        e = math.frexp(float(np.abs(v).max()))[1]
        exponent = max(e - 450, min(e + 450, exponent))
    xyz = np.ldexp(v, -exponent)
    if ((v != 0) & (xyz == 0)).any():
        raise FloatingPointError("coordinate dynamic range exceeds float64 normalization")
    tri = xyz[f]
    active, normal, longest, area2 = _face_geometry(tri)
    count, pairs, segments = 0, [], []
    if len(active) > 1:
        for i, j in _aabb_pairs(tri.min(axis=1), tri.max(axis=1), active):
            count += len(i)
            if count > limit:
                raise CandidateLimitExceeded(limit, count)
            result = _narrow(i, j, tri, f, normal, longest, area2, exponent)
            if result is not None:
                pairs.append(result[0])
                segments.append(result[1])
    if pairs:
        pairs, segments = np.concatenate(pairs), np.concatenate(segments)
        order = np.lexsort((pairs[:, 1], pairs[:, 0]))
        pairs, segments = pairs[order], segments[order]
    else:
        pairs = np.empty((0, 2), dtype=np.intp)
        segments = np.empty((0, 2, 3), dtype=np.float64)
    info = dict(backend='numpy_aabb_bvh', coverage='complete', faces=len(f),
                degenerate=len(f) - len(active), broad_candidates=count,
                candidate_limit=limit, crossings=len(pairs), relative_tolerance=float(_REL))
    return pairs, segments, info
