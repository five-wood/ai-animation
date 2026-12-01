"""Small synthetic scans; verify the v1 wire independently of the producer (no Blender)."""
import base64
from collections import Counter
from copy import deepcopy
import gzip
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from v2r.general_scan import TYPES, digest, file_hash, scan_arrays
from v2r.scan_visual_pack import build_visual_pack


def read(d, name):
    return json.loads((d / name).read_text(encoding='utf-8'))


def write(d, name, value):
    (d / name).write_text(json.dumps(value, allow_nan=False), encoding='utf-8')


def sample(d, t):
    with np.load(d / 'samples' / f'{t:06d}.npz', allow_pickle=False) as z:
        return {name: z[name] for name in z.files}


def scan_fixture(d, rest, frames, faces, mesh, patch, worker=False):
    faces, mesh, patch = map(np.asarray, (faces, mesh, patch))
    np.savez_compressed(d / 'topology.npz', faces=faces, rest=rest, mesh_ids=mesh, patch_ids=patch)
    top = file_hash(d / 'topology.npz')
    if worker:
        write(d, 'asset.json', {'topology': {'file': 'topology.npz', 'sha256': top}})
        adapter = Path(__file__).resolve().parents[1] / 'v2r' / 'blender' / 'scan_asset.py'
        manifest = {'topology.npz': top, 'asset.json': file_hash(d / 'asset.json'), 'adapter_sha256': file_hash(adapter)}
    rep = scan_arrays(rest=rest, vertices=frames.__getitem__, frame_count=len(frames), source_start=-8,
                      fps=24000 / 1001, faces=faces, mesh_ids=mesh, patch_ids=patch,
                      local_faces=np.arange(len(faces)), out=d, input_sha256='1' * 64,
                      asset_sha256=digest(manifest) if worker else top)
    if worker:
        write(d, 'run.json', {'asset_manifest': manifest, 'checksums': rep['inputs']})
    return rep


def cross_fixture(d, **kw):
    # Two new chords and one bind chord on the SAME patch pair, plus a
    # self-fold on one patch. The loose vertex gives an unaligned record table.
    h = np.array([[0., 0, 0], [1., 0, 0], [0, 1., 0], [.25, .1, -.2], [.25, .1, .3], [.25, .7, .3]])
    hit = np.concatenate((h, h[3:] + [.13, 0, 0], h + [6, 0, 0], h[3:] + [.24, 0, 0], [[2, 0, 0]]))
    rest = hit.copy()
    rest[3:9, 0] += 2
    changed = hit.copy()
    changed[12:15, 0] += .14
    seq = [rest.copy(), hit.copy(), changed + [12000, -8300, 100], rest.copy(), hit.copy()]
    f = np.arange(18, dtype=np.int32).reshape(-1, 3)
    m, p = np.array([9, 1, 1, 3, 3, 1]), np.array([40, 21, 21, 7, 7, 21])
    scan_fixture(d, rest, seq, f, m, p, **kw)
    return seq, f, m, p


def solid_fixture(d):
    rest = np.array([[0., 0, 0], [1., 0, 0], [0, 1., 0], [0, 0, 1.],
                     [.018, .13, .13], [.18, .18, .22], [.17, .21, .21],
                     [2.4, .02, .14], [2.5, .12, .19], [2.4, .14, .19]])
    inside = rest.copy()
    inside[7:, 0] -= 2
    changed = inside + [5., -1, 2.]
    changed[[4, 5, 7, 8]] = changed[[5, 4, 8, 7]]  # different closest vertex, SAME patch event
    # A separate bind chord in every frame forces both record kinds to share
    # the same segment table (the containment point must NOT have offset 0).
    chord = np.array([[0., 0, 0], [1., 0, 0], [0, 1., 0], [.25, .1, -.2], [.25, .1, .3], [.25, .7, .3]]) + 9
    faces = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12], [13, 14, 15]])
    seq = [np.vstack((x, chord)) for x in (rest, inside, changed)]
    scan_fixture(d, seq[0], seq, faces, [1, 1, 1, 1, 8, 9, 6, 7], [32, 32, 32, 32, 74, 24, 33, 34])
    return seq


def empty_fixture(d, **kw):
    rest = np.array([[0., 0., .25], [1., 0., .25], [.36, 1., .25]])
    seq = [rest, rest * [1., 3., 1.] + [1e5, -700, 0]]
    scan_fixture(d, rest, seq, [[0, 1, 2]], [2], [9], **kw)
    return seq


def inflate(value):
    return gzip.decompress(base64.b64decode(value, validate=True))


def decode(pack, t):
    raw = inflate(pack['frames'][t])
    v1, v, r, s = struct.unpack_from('<4I', raw, 0)
    if v1 != 1 or v != pack['vertexCount'] or len(raw) != 64 + 6 * v + 16 * r + 12 * s:
        raise AssertionError('Incorrect header or padded/truncated frame')
    lo, hi = np.frombuffer(raw, '<f8', count=6, offset=16).reshape(2, 3)
    q = np.frombuffer(raw, '<u2', count=v * 3, offset=64).reshape(v, 3)
    records = [struct.unpack_from('<4I', raw, 64 + 6 * v + 16 * i) for i in range(r)]
    qs = np.frombuffer(raw, '<u2', offset=64 + 6 * v + 16 * r).reshape(s, 2, 3)
    return lo, hi, lo + (q / 65535.) * (hi - lo), records, lo + (qs / 65535.) * (hi - lo)


class VisualPackTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)

    def test_all_frames_all_segments_index_by_span_and_decimal_id(self):
        d = self.d
        frames, faces, mesh, patch = cross_fixture(d, worker=True)
        events, w = read(d, 'events.json'), read(d, 'witnesses.json')
        # Distinguish decimal ID suffix from array position; event rows may be reordered.
        for i, event in enumerate(events):
            old = event['id']
            event['id'] = f'e{540017 + i * 19:06d}'
            event['evidence'][0]['ref'] = 'witnesses.json#/' + event['id']
            w[event['id']] = w.pop(old)
        write(d, 'events.json', events)
        write(d, 'witnesses.json', w)
        called = []
        def evaluate(t):
            called.append(t)
            # Same float64 values from a non-C-contiguous big-endian source.
            return np.asfortranarray(frames[t], dtype='>f8')
        def inventory():
            return {p: (p.stat().st_mtime_ns, file_hash(p)) for p in d.rglob('*') if p.is_file()}
        before = inventory()
        pack = build_visual_pack(d, evaluate, events[::-1])
        self.assertEqual(inventory(), before)
        self.assertEqual(called, list(range(len(frames))))
        self.assertEqual(pack, json.loads(json.dumps(pack, allow_nan=False)))
        self.assertEqual(pack['frameCount'], len(pack['frames']))
        self.assertEqual(pack['v'], 1)
        self.assertEqual(pack['faceCount'], len(faces))
        top = np.frombuffer(inflate(pack['topology']), '<u4')
        np.testing.assert_array_equal(top, np.r_[faces.ravel(), mesh, patch])
        np.testing.assert_array_equal(pack['worldMin'], np.min(frames, axis=(0, 1)))
        np.testing.assert_array_equal(pack['worldMax'], np.max(frames, axis=(0, 1)))
        self.assertEqual(pack['singletonBase'], max(patch) + 1)
        totals = Counter()
        for t in reversed(range(len(frames))):  # random-access decoding, no previous frame needed
            lo, hi, v, records, seg = decode(pack, t)
            np.testing.assert_array_equal(lo, frames[t].min(axis=0))
            np.testing.assert_array_equal(hi, frames[t].max(axis=0))
            self.assertTrue((np.abs(v - frames[t]) <= pack['quantization']['maxAxisErrorWorld']).all())
            active = {int(e['id'][1:]): e for e in events if e['source_span'][0] <= t <= e['source_span'][1]}
            self.assertCountEqual([r[0] for r in records], active.keys())
            z = sample(d, t)
            cursor = 0
            for number, offset, count, kind in records:
                self.assertEqual((offset, kind), (cursor, 0))
                self.assertGreater(count, 0)
                cursor += count
                e = active[number]
                expect = []
                for (a, b), c, chord in zip(z['face_pairs'], z['bind_class'], z['segments']):
                    akey, bkey = (mesh[a], patch[a]), (mesh[b], patch[b])
                    if akey == bkey:
                        akey, bkey = (mesh[a], pack['singletonBase'] + a), (mesh[b], pack['singletonBase'] + b)
                    subject, target = sorted((akey, bkey))
                    if (TYPES[c] == w[e['id']]['classification'] and
                            e['subject'] == dict(mesh_id=subject[0], patch_id=subject[1]) and
                            e['target']['patch'] == dict(mesh_id=target[0], patch_id=target[1])):
                        expect.append(chord)
                self.assertEqual(count, len(expect))
                diff = np.linalg.norm(seg[offset:offset + count] - expect, axis=-1)
                self.assertLessEqual(diff.max(), pack['quantization']['maxPointErrorWorld'])
                totals[e['id']] += count
            self.assertEqual(cursor, len(seg))
            self.assertEqual(cursor, len(z['segments']))
        self.assertEqual(totals, {eid: item['total_pair_samples'] for eid, item in w.items()})
        self.assertEqual({x['classification'] for x in w.values()}, set(TYPES[:3]))
        self.assertEqual(pack['stats']['maxSegmentsPerFrame'], 4)
        self.assertEqual(pack['stats']['segmentCount'], sum(totals.values()))

    def test_strict_containment_is_this_frames_inner_vertex_not_peak(self):
        d = self.d
        seq = solid_fixture(d)
        pack = build_visual_pack(d, seq.__getitem__)
        rows, events, w = read(d, 'frames.json'), read(d, 'events.json'), read(d, 'witnesses.json')
        self.assertEqual({x['classification'] for x in w.values()}, set(TYPES[2:]))
        self.assertNotEqual([h['closest_subject_vertex'] for h in rows[1]['containments']],
                            [h['closest_subject_vertex'] for h in rows[2]['containments']])
        for t in range(len(seq)):
            _, _, verts, records, seg = decode(pack, t)
            active = {int(e['id'][1:]): e for e in events if e['source_span'][0] <= t <= e['source_span'][1]}
            self.assertCountEqual([r[0] for r in records], active.keys())
            self.assertEqual(len(seg), 1 + len(rows[t]['containments']))
            for number, offset, count, kind in records:
                if w[active[number]['id']]['classification'] == 'bind_overlap':
                    self.assertEqual((offset, count, kind), (0, 1, 0))
                    continue
                self.assertGreater(offset, 0)
                self.assertEqual((count, kind), (1, 1))
                hit, = [h for h in rows[t]['containments'] if h['inner_mesh'] == active[number]['subject']['mesh_id']]
                vertex = verts[hit['closest_subject_vertex']]
                np.testing.assert_array_equal(seg[offset], [vertex, vertex])
        self.assertEqual(pack['stats']['containmentPoints'], 5)
        self.assertEqual(pack['stats']['crossSegments'], len(seq))

    def test_empty_frames_flat_axis_and_complete_stream_hash(self):
        d = self.d
        frames = empty_fixture(d)
        pack = build_visual_pack(d, frames.__getitem__, [])
        self.assertEqual(pack['quantization']['maxAxisErrorWorld'][2], 0.)
        lo, hi, xyz, records, seg = decode(pack, 1)
        self.assertEqual((lo[2], hi[2]), (.25, .25))
        np.testing.assert_array_equal(xyz[:, 2], frames[1][:, 2])
        self.assertFalse(records)
        self.assertFalse(len(seg))
        changed = frames[1].copy()
        changed[2, 0] = np.nextafter(changed[2, 0], np.inf)  # Invisible at u16 precision, still rejected.
        with self.assertRaisesRegex(ValueError, 'clip_evidence'):
            build_visual_pack(d, [frames[0], changed].__getitem__)
        summary, rows = read(d, 'scan.json'), read(d, 'frames.json')
        for key, value in [('fps', 24.), ('native_start', 11), ('frame_count', 1)]:
            with self.subTest(key=key):
                s, r = deepcopy(summary), deepcopy(rows)
                s[key] = value
                if key == 'native_start':
                    for t, row in enumerate(r):
                        row['native_frame'] = value + t
                if key == 'frame_count':
                    r = r[:1]
                    s['coverage']['native_sample_frames_processed'] = 1
                write(d, 'scan.json', s)
                write(d, 'frames.json', r)
                with self.assertRaisesRegex(ValueError, 'clip_evidence'):
                    build_visual_pack(d, frames.__getitem__)

    def test_original_manifest_or_trusted_content_hash_required(self):
        d = self.d
        frames = empty_fixture(d, worker=True)
        run = read(d, 'run.json')
        (d / 'run.json').unlink()  # exact legacy input manifest can be reconstructed
        build_visual_pack(d, frames.__getitem__)
        write(d, 'asset.json', {'topology': {'sha256': file_hash(d / 'topology.npz')}})
        with self.assertRaisesRegex(ValueError, 'original run.json'):
            build_visual_pack(d, frames.__getitem__)
        run['asset_manifest']['asset.json'] = file_hash(d / 'asset.json')  # adjacent self-report doesn't anchor to scan
        write(d, 'run.json', run)
        with self.assertRaisesRegex(ValueError, 'manifest'):
            build_visual_pack(d, frames.__getitem__)
        (d / 'run.json').unlink()
        (d / 'topology.npz').write_bytes(b'wrong topology')
        with self.assertRaisesRegex(ValueError, 'fingerprint'):
            build_visual_pack(d, frames.__getitem__)

    def test_reject_incomplete_ambiguous_or_out_of_window_events(self):
        d = self.d
        frames, *_ = cross_fixture(d)
        events = read(d, 'events.json')
        with self.assertRaisesRegex(ValueError, 'complete original'):
            build_visual_pack(d, frames.__getitem__, events[:-1])
        w = read(d, 'witnesses.json')
        new = [e for e in events if w[e['id']]['classification'] == 'new_vs_bind']
        self.assertEqual([e['source_span'] for e in new], [[1, 2], [4, 4]])
        target = events.index(new[0])
        baseline_summary = read(d, 'scan.json')
        for name, tweak, error in [
                ('wrong start', lambda x: x[target].update(source_span=[2, 2]), 'Unmatched'),
                ('too long', lambda x: x[target].update(source_span=[1, 3]), 'Missing evidence'),
                ('overlap', lambda x: x.append(dict(x[target], id='e000099')), 'Ambiguous'),
                ('id over u32', lambda x: x[target].update(id='e4294967296'), 'event number'),
                ('duplicate id', lambda x: x.append(x[target]), 'duplicate event'),
                ('witness ref', lambda x: x[target]['evidence'][0].update(ref='witnesses.json#/e999999'), 'reference'),
                ('wrong inputs', lambda x: x[target]['inputs'].update(policy='4' * 64), 'inputs')]:
            with self.subTest(case=name):
                write(d, 'witnesses.json', w)
                write(d, 'scan.json', baseline_summary)
                es = deepcopy(events)
                tweak(es)
                write(d, 'events.json', es)
                if name == 'overlap':
                    es[-1]['evidence'] = [{'kind': 'dcc_surface', 'ref': 'witnesses.json#/e000099'}]
                    write(d, 'events.json', es)
                    write(d, 'witnesses.json', {**w, 'e000099': w[new[0]['id']]})
                    summary = read(d, 'scan.json')
                    summary['episode_groups_by_class']['new_vs_bind'] += 1
                    write(d, 'scan.json', summary)
                with self.assertRaisesRegex(ValueError, error):
                    build_visual_pack(d, frames.__getitem__)

    def test_bad_coordinates_indices_class_and_silent_segment_loss_refused(self):
        d = self.d
        frames, *_ = cross_fixture(d)
        for value, error in [(frames[0][:-1], 'expected numeric'), (frames[0] + np.nan, 'non-finite')]:
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                build_visual_pack(d, lambda t: value)
        z = sample(d, 1)
        path = d / 'samples' / '000001.npz'
        for key, value, error in [('segments', 1e10, 'outside'), ('segments', -np.inf, 'non-finite'),
                                  ('face_pairs', -1, 'face_pairs'), ('bind_class', 4, 'bind_class')]:
            with self.subTest(key=key, value=value):
                a = z[key].copy()
                a.flat[0] = value
                np.savez_compressed(path, **{**z, key: a})
                with self.assertRaisesRegex(ValueError, error):
                    build_visual_pack(d, frames.__getitem__)
        np.savez_compressed(path, **{name: a[1:] for name, a in z.items()})  # still one chord in event
        with self.assertRaisesRegex(ValueError, 'counts'):
            build_visual_pack(d, frames.__getitem__)

    def test_refuse_unrepresentable_block_extent_and_indices(self):
        d = self.d
        frames = empty_fixture(d)
        huge = frames[0].copy()
        huge[:2, 0] = [-np.finfo('f8').max, np.finfo('f8').max]
        with self.assertRaisesRegex(ValueError, 'extent'):
            build_visual_pack(d, lambda t: huge)
        summary = read(d, 'scan.json')
        write(d, 'scan.json', {**summary, 'vertex_count': 2**31})
        with self.assertRaisesRegex(ValueError, 'frame byte length'):
            build_visual_pack(d, frames.__getitem__)
        with np.load(d / 'topology.npz', allow_pickle=False) as z:
            original = {k: z[k] for k in z.files}
        for name, bad in [('faces', [[-1, 1, 2]]), ('faces', [[0, 1, 3]]),
                          ('mesh_ids', [2**32]), ('patch_ids', [-1]), ('patch_ids', [.5])]:
            with self.subTest(name=name, bad=bad):
                np.savez_compressed(d / 'topology.npz', **{**original, name: bad})
                # Authentic, but cannot be represented/indexed in this wire version.
                summary['inputs']['asset'] = file_hash(d / 'topology.npz')
                write(d, 'scan.json', summary)
                with self.assertRaisesRegex(ValueError, name):
                    build_visual_pack(d, frames.__getitem__)

    def test_bad_containment_vertex_refused(self):
        d = self.d
        frames = solid_fixture(d)
        rows = read(d, 'frames.json')
        rows[1]['containments'][0]['closest_subject_vertex'] = 0  # on host, not subject
        write(d, 'frames.json', rows)
        with self.assertRaisesRegex(ValueError, 'inner witness vertex'):
            build_visual_pack(d, frames.__getitem__)


if __name__ == '__main__':
    unittest.main()
