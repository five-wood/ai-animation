"""Pack an existing native surface scan for an offline viewer. No detector or file writes.

V1: standard base64 of one gzip member per block, little endian, NO padding.
Topology: u32 faces[F,3], mesh_ids[F], patch_ids[F] (original face order).
Frame t: u32[4] = 1,V,R,S; f64[6] = min.xyz,max.xyz; u16 vertices[V,3];
u32 records[R,4] = event number, first segment, segment count, kind; then
u16 segments[S,2,3]. A record can be unaligned! Kind 0 is all source chords;
kind 1 is ONE repeated current inner witness vertex, not a penetration vector.
Decode in float64 as min + (q / 65535) * (max - min); a flat axis stays at min.
Only the camera uses the whole-clip bounds. A very short chord can round to a
dot but still has a kind-0 record. Quantization is for display, not a replacement
for the scanner's float64 evidence or a penetration-depth estimate.
"""
import base64
from collections import Counter, defaultdict
import gzip
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import re
import struct

import numpy as np

from v2r.general_scan import TYPES, array_hash, digest, file_hash, patch_keys


_U32 = 2**32 - 1
_Q = 65535
_HEADER = struct.Struct('<4I6d')


def _read(scan, filename):
    with (scan / filename).open(encoding='utf-8') as f:
        return json.load(f)


def _integer(value, name, low=0, high=_U32):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f'{name} must be an integer in [{low}, {high}], got {value!r}')
    return value


def _indices(a, shape, maximum, name):
    if (a.shape != shape or a.dtype.kind not in 'iu' or
            (a.size and (int(a.min()) < 0 or int(a.max()) > maximum))):
        raise ValueError(f'Invalid {name}: expected integer {shape} in [0, {maximum}]')
    # patch_keys adds the singleton base to face IDs: do not do this in i32/u32.
    return a.astype(np.int64, copy=False)


def _points(a, shape, name):
    a = np.asarray(a)
    if a.shape != shape or a.dtype.kind not in 'fiu':
        raise ValueError(f'{name}: expected numeric {shape}, got {a.shape} {a.dtype}')
    with np.errstate(over='ignore'):
        a = np.asarray(a, dtype=np.float64)
    if not np.isfinite(a).all():
        raise ValueError(f'{name}: non-finite coordinates')
    return a


def _encode(raw):
    # Level 4 keeps the full-clip export practical; no timestamps or side files.
    return base64.b64encode(gzip.compress(raw, compresslevel=4, mtime=0)).decode('ascii')


def _topology(scan, inputs, v, f):
    # Hash and load the SAME bytes (including the rest/other source arrays, not
    # just the three columns we display). No trust in a standalone adjacent
    # asset.json: swapping that file together with the topology must also fail.
    raw = (scan / 'topology.npz').read_bytes()
    top_hash = hashlib.sha256(raw).hexdigest()
    if (scan / 'run.json').exists():
        run = _read(scan, 'run.json')
        manifest = run['asset_manifest']
        if (run['checksums'] != inputs or digest(manifest) != inputs['asset'] or
                manifest['topology.npz'] != top_hash or
                manifest['asset.json'] != file_hash(scan / 'asset.json')):
            raise ValueError('run.json asset manifest / scan fingerprint mismatch')
    elif top_hash != inputs['asset']:
        # Numeric callers of scan_arrays may explicitly identify the topology
        # by content hash alone. For an old Blender scan, try the actual worker
        # recipe; an unknown historical adapter is NOT a reason to skip checks.
        adapter = Path(__file__).with_name('blender') / 'scan_asset.py'
        if not (scan / 'asset.json').is_file() or not adapter.is_file():
            raise ValueError('Missing asset manifest: cannot verify topology fingerprint without original run.json')
        manifest = {'topology.npz': top_hash, 'asset.json': file_hash(scan / 'asset.json'),
                    'adapter_sha256': file_hash(adapter)}
        if digest(manifest) != inputs['asset']:
            raise ValueError('Cannot verify topology fingerprint without the matching original run.json')
    with np.load(BytesIO(raw), allow_pickle=False) as z:
        faces = _indices(z['faces'], (f, 3), v - 1, 'faces')
        mesh = _indices(z['mesh_ids'], (f,), _U32, 'mesh_ids')
        patch = _indices(z['patch_ids'], (f,), _U32, 'patch_ids')
    packed = _encode(b''.join(a.astype('<u4').tobytes() for a in (faces, mesh, patch)))
    return faces, mesh, patch, packed


def _event_index(scan, events, summary, n):
    # Optional input is the complete ORIGINAL list (a reordered list is OK), not
    # a UI filter. Check supplied IDs/rows against the scan before referencing
    # them from binary records, even if two episodes happen to have equal totals.
    original = _read(scan, 'events.json')
    if events is None:
        events = original
    else:
        canonical = {e['id']: e for e in original}
        if (len(events) != len(original) or len(canonical) != len(original) or
                any(canonical.get(e['id']) != e for e in events)):
            raise ValueError('events must match the complete original scan event list')
        del canonical
    del original  # don't retain a second copy alongside a large witnesses.json
    witnesses = _read(scan, 'witnesses.json')
    starts, stops = defaultdict(list), defaultdict(list)
    counts, remaining = Counter(), {}
    for e in events:
        eid = e['id']
        if not isinstance(eid, str) or not re.fullmatch(r'e[0-9]{1,10}', eid):
            raise ValueError(f'Invalid decimal event ID: {eid!r}')
        number = _integer(int(eid[1:]), 'event number')
        if number in remaining or eid not in witnesses:
            raise ValueError(f'{eid}: duplicate event number or missing witness')
        if e['inputs'] != summary['inputs'] or not any(
                r['kind'] == 'dcc_surface' and r['ref'] == 'witnesses.json#/' + eid for r in e['evidence']):
            raise ValueError(f'{eid}: scan inputs or witness reference mismatch')
        start, stop = e['source_span']
        _integer(start, f'{eid} start', 0, n - 1)
        _integer(stop, f'{eid} end', start, n - 1)
        w = witnesses[eid]
        code = TYPES.index(w['classification'])  # keep all FIVE classes distinct
        counts[TYPES[code]] += 1
        remaining[number] = _integer(w['total_pair_samples'], f'{eid} total_pair_samples',
                                     stop - start + 1, n * _U32)
        subject, target = e['subject'], e['target']['patch']
        key = (code, _integer(subject['mesh_id'], 'subject mesh'), _integer(subject['patch_id'], 'subject patch'),
               _integer(target['mesh_id'], 'target mesh'), _integer(target['patch_id'], 'target patch'))
        starts[start].append((key, number))
        stops[stop + 1].append(key)
    if (len(witnesses) != len(events) or
            any(counts[name] != summary['episode_groups_by_class'][name] for name in TYPES)):
        raise ValueError('Event/witness inventory does not match scan counts')
    return starts, stops, remaining


def _solid_key(hit, faces, mesh, patch):
    """Containment is DIRECTED. Its witness vertex and supporting faces may change each frame."""
    i = _integer(hit['subject_face'], 'containment subject face', 0, len(faces) - 1)
    j = _integer(hit['target_face'], 'containment target face', 0, len(faces) - 1)
    inner = _integer(hit['inner_mesh'], 'inner mesh')
    outer = _integer(hit['outer_mesh'], 'outer mesh')
    vertex = _integer(hit['closest_subject_vertex'], 'closest_subject_vertex')
    if inner == outer or mesh[i] != inner or mesh[j] != outer or vertex not in faces[i]:
        raise ValueError('Containment mesh/face/inner witness vertex mismatch')
    return (inner, int(patch[i]), outer, int(patch[j])), vertex


def _evidence(scan, t, row, xyz, faces, mesh, patch, leaf_base, bind_solids, active, remaining):
    with np.load(scan / 'samples' / f'{t:06d}.npz', allow_pickle=False) as z:
        pairs = z['face_pairs']
        k = len(pairs)
        _integer(k, 'crossing count')
        pairs = _indices(pairs, (k, 2), len(faces) - 1, 'face_pairs')
        codes = _indices(z['bind_class'], (k,), 2, 'bind_class')
        seg = _points(z['segments'], (k, 2, 3), 'crossing segments')
    hits = row['containments']
    size = _HEADER.size + 6 * len(xyz) + 16 * len(active) + 12 * (k + len(hits))
    _integer(size, 'uncompressed frame byte length')
    if k:
        # The scanner saves unique lexicographically sorted pairs with i < j.
        i, j = pairs.T
        if ((i >= j).any() or (i[1:] < i[:-1]).any() or
                ((i[1:] == i[:-1]) & (j[1:] <= j[:-1])).any()):
            raise ValueError('Unordered or duplicate source face_pairs')
        if (seg[:, 0] == seg[:, 1]).all(axis=1).any():
            raise ValueError('Zero-length source crossing chord before display quantization')
    records, seen = [], set()
    counts = np.bincount(codes, minlength=len(TYPES))

    def record(key, offset, count, kind):
        if key not in active or key in seen:
            raise ValueError(f'Unmatched or duplicate evidence group {key} at frame {t}')
        number = active[key]
        seen.add(key)
        records.append((number, offset, count, kind))
        remaining[number] -= count

    if k:
        # One vectorized sort, NOT a pass over all face pairs for each event.
        # The stable lexsort also preserves source segment order within a record.
        keys, _ = patch_keys(pairs, codes, mesh, patch, leaf_base)
        order = np.lexsort(keys.T[::-1])
        keys = keys[order]
        seg = seg[order]
        starts = np.r_[0, np.flatnonzero((keys[1:] != keys[:-1]).any(axis=1)) + 1]
        ends = np.r_[starts[1:], k]
        for key, a, b in zip(keys[starts].tolist(), starts.tolist(), ends.tolist()):
            record(tuple(key), a, b - a, 0)
    inner_vertices = []
    for hit in hits:
        key, vertex = _solid_key(hit, faces, mesh, patch)
        code = 4 if (key[0], key[2]) in bind_solids else 3
        record((code, *key), k + len(inner_vertices), 1, 1)
        counts[code] += 1
        inner_vertices.append(vertex)
    if len(seen) != len(active):
        missing = next(key for key in active if key not in seen)
        raise ValueError(f'Missing evidence for event {active[missing]} at frame {t}')
    if any(row[name] != int(c) for name, c in zip(TYPES, counts)):
        raise ValueError(f'Per-class evidence counts disagree with frames.json at frame {t}')
    if inner_vertices:
        points = xyz[inner_vertices]
        seg = np.concatenate((seg, np.stack((points, points), axis=1)))
    return np.asarray(records, dtype='<u4').reshape(-1, 4), seg, counts


def _extent(lo, hi):
    with np.errstate(over='ignore'):
        span = hi - lo
    if not np.isfinite(span).all():
        raise ValueError('World AABB extent is not representable in float64')
    return span


def _quantize(points, lo, hi, span, roundoff):
    if not points.size:
        return np.empty(points.shape, dtype='<u2'), np.zeros(3)
    # A face chord can miss a boundary by a few binary64 rounding units. Reject
    # material overshoots (never silently wrap/saturate unrelated coordinates).
    bounded = np.clip(points, lo, hi)
    if np.any(np.abs(points - bounded) > np.where(span == 0, 0, roundoff)):
        raise ValueError('Witness coordinates outside the evaluated frame AABB')
    q = np.rint(((bounded - lo) / np.where(span == 0, 1, span)) * _Q).astype('<u2')
    decoded = lo + (q.astype(np.float64) / _Q) * span
    error = np.abs(decoded - points).reshape(-1, 3).max(axis=0)
    if not np.isfinite(error).all():
        raise ValueError('Unrepresentable decoded world coordinate')
    return q, error


def build_visual_pack(scan, vertices, events=None):
    """Return a complete JSON-serializable v1 pack, or raise (never return a partial pack).

    ``vertices(t)`` supplies the same evaluated world (V,3) as scan_arrays, once
    per zero-based source sample, including frames without findings. ``events``
    may be the caller's complete, unmodified event list. Bind labels/peak geometry
    are never used in place of per-frame segments or per-frame containment hits.
    Only base64 frame strings accumulate; uncompressed geometry is frame-local.
    A v1 producer limits each raw block to 2**32-1 bytes (gzip ISIZE/browser).
    """
    scan = Path(scan)
    summary = _read(scan, 'scan.json')
    n = _integer(summary['frame_count'], 'frame_count', 1)
    v = _integer(summary['vertex_count'], 'vertex_count', 1)
    f = _integer(summary['face_count'], 'face_count', 1)
    native = _integer(summary['native_start'], 'native_start', -(2**63), 2**63 - 1)
    fps = summary['fps']
    if type(fps) not in (float, int) or not math.isfinite(fps) or fps <= 0:
        raise ValueError('Invalid native fps')
    _integer(20 * f, 'uncompressed topology byte length')
    _integer(_HEADER.size + 6 * v, 'minimum frame byte length')
    inputs = summary['inputs']
    if not all(isinstance(inputs[name], str) and re.fullmatch('[0-9a-f]{64}', inputs[name])
               for name in ('asset', 'baseline', 'clip_evidence', 'policy')):
        raise ValueError('Invalid scan input fingerprint')
    faces, mesh, patch, topology = _topology(scan, inputs, v, f)
    leaf_base = _integer(summary['singleton_subpatch_base'], 'singleton patch base', 1)
    if leaf_base != int(patch.max()) + 1:
        raise ValueError('Topology and scan singleton patch base disagree')
    rows = _read(scan, 'frames.json')
    if len(rows) != n or summary['coverage']['native_sample_frames_processed'] != n:
        raise ValueError('Incomplete source frame inventory')
    starts, stops, remaining = _event_index(scan, events, summary, n)
    bind_solids = set()
    for hit in _read(scan, 'bind.json')['containment']:
        key, _ = _solid_key(hit, faces, mesh, patch)
        bind_solids.add((key[0], key[2]))

    stream = hashlib.sha256()
    array_hash(stream, [n, native], '<i8')
    array_hash(stream, [fps], '<f8')
    frames, active = [], {}
    world_min = np.full(3, np.inf)
    world_max = -world_min
    half_steps, max_bounds, measured = np.zeros((3, 3))
    max_point_bound = 0.0
    class_counts = [0] * len(TYPES)
    nr = ns = frame_bytes = 0
    max_r = max_s = 0
    for t, row in enumerate(rows):
        if row['source_frame'] != t or row['native_frame'] != native + t:
            raise ValueError(f'Source/native frame identity mismatch at frame {t}')
        for key in stops.get(t, ()):
            del active[key]
        for key, number in starts.get(t, ()):
            if key in active:
                raise ValueError(f'Ambiguous event spans for {key} at frame {t}')
            active[key] = number
        xyz = _points(vertices(t), (v, 3), f'vertices({t})')
        array_hash(stream, xyz, '<f8')
        lo, hi = xyz.min(axis=0), xyz.max(axis=0)
        span = _extent(lo, hi)
        records, segments, counts = _evidence(scan, t, row, xyz, faces, mesh, patch, leaf_base,
                                               bind_solids, active, remaining)
        # Half a lattice step per coordinate, plus an allowance for boundary
        # roundoff and binary64 encode/decode. Flat axes are represented exactly.
        magnitude = np.maximum(np.maximum(np.abs(lo), np.abs(hi)), span)
        roundoff = magnitude * (16 * np.finfo(np.float64).eps) + 16 * math.ulp(0.0)
        half = span / (2 * _Q)
        bound = np.where(span == 0, 0, half + 2 * roundoff)
        qv, err_v = _quantize(xyz, lo, hi, span, roundoff)
        qs, err_s = _quantize(segments, lo, hi, span, roundoff)
        observed = np.maximum(err_v, err_s)
        if (observed > bound).any():
            raise ValueError(f'Quantization error exceeds the stated bound at frame {t}')
        r, s = len(records), len(segments)
        header = _HEADER.pack(1, v, r, s, *lo, *hi)
        raw = b''.join((header, qv.tobytes(), records.tobytes(), qs.tobytes()))
        frames.append(_encode(raw))
        world_min = np.minimum(world_min, lo)
        world_max = np.maximum(world_max, hi)
        half_steps = np.maximum(half_steps, half)
        max_bounds = np.maximum(max_bounds, bound)
        max_point_bound = max(max_point_bound, math.hypot(*bound))
        measured = np.maximum(measured, observed)
        nr += r
        ns += s
        max_r, max_s = max(max_r, r), max(max_s, s)
        frame_bytes += len(raw)
        class_counts = [a + int(b) for a, b in zip(class_counts, counts)]
    if stream.hexdigest() != inputs['clip_evidence']:
        raise ValueError('Evaluated vertex stream fingerprint does not match scan.inputs.clip_evidence')
    _extent(world_min, world_max)
    if any(remaining.values()) or any(summary['pair_samples_by_class'][name] != count
                                      for name, count in zip(TYPES, class_counts)):
        raise ValueError('Per-event or per-class total_pair_samples disagree with the scan')
    return {
        'v': 1, 'compression': 'gzip', 'frames': frames, 'topology': topology,
        'vertexCount': v, 'faceCount': f, 'frameCount': n, 'singletonBase': leaf_base,
        'worldMin': world_min.tolist(), 'worldMax': world_max.tolist(),
        'quantization': {'bitsPerAxis': 16, 'maxAxisHalfStepWorld': half_steps.tolist(),
                         'maxAxisErrorWorld': max_bounds.tolist(), 'maxPointErrorWorld': max_point_bound,
                         'measuredMaxAxisErrorWorld': measured.tolist()},
        'stats': {'eventCount': len(remaining), 'recordCount': nr, 'segmentCount': ns,
                  'crossSegments': sum(class_counts[:3]), 'containmentPoints': sum(class_counts[3:]),
                  'maxRecordsPerFrame': max_r, 'maxSegmentsPerFrame': max_s,
                  'rawFrameBytes': frame_bytes, 'rawTopologyBytes': 20 * f,
                  'base64Chars': len(topology) + sum(map(len, frames))},
        'limits': {'uint32Max': _U32, 'maxRawBlockBytes': _U32, 'quantizedMax': _Q},
    }
