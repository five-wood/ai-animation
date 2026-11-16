"""Frame-rate conversion web API: preview endpoint, job validation, argv, outputs list, monitor.

Run: python video2rig/tools/test_web_retime.py
Direct FastAPI handler calls on temporary data; worker disabled; no process is started.
"""
import asyncio
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

REPO = Path(__file__).resolve().parents[2]
CODE = REPO / 'video2rig'
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / 'tools'))
from test_retime import chain_rig, synthetic_motion  # noqa: E402


def load_server():
    stubs = {}
    if importlib.util.find_spec('cv2') is None:
        cv2 = types.ModuleType('cv2')
        cv2.IMWRITE_JPEG_QUALITY = 1
        cv2.LINE_AA = 16
        stubs['cv2'] = cv2
    with tempfile.TemporaryDirectory() as root, mock.patch.dict(sys.modules, stubs), \
            mock.patch.dict(os.environ, {'V2R_ROOT': root, 'V2R_DISABLE_WORKER': '1'}):
        spec = importlib.util.spec_from_file_location('retime_test_server', CODE / 'web/server.py')
        server = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(server)
        return server


server = load_server()


class RetimeWebTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        values = {'ROOT': str(self.root)}
        for name, folder in [('PROJ', 'projects'), ('INPUTS', 'inputs'), ('VIDEOS', 'videos'), ('JOBS_DIR', 'jobs')]:
            (self.root / folder).mkdir()
            values[name] = str(self.root / folder)
        self.added = []
        values['JOBS'] = mock.Mock(**{'list.return_value': [], 'add.side_effect': lambda p, c, a: self.added.append((p, c, a)) or {'id': 'j1', 'project': p, 'cmd': c, 'args': a}})
        patch = mock.patch.multiple(server, **values)
        patch.start()
        self.addCleanup(patch.stop)
        for target, kwargs in [(server, {'task_snapshot': mock.Mock(return_value={'tasks': [], 'monitor': {'available': True}})}),
                               (server.subprocess, {'Popen': mock.Mock(side_effect=AssertionError('No real process'))})]:
            patch = mock.patch.multiple(target, **kwargs)
            patch.start()
            self.addCleanup(patch.stop)
        self.proj = self.root / 'projects/alpha'
        self.out = self.proj / 'out/clip'
        self.out.mkdir(parents=True)
        rig = chain_rig()
        (self.proj / 'rig.json').write_text(json.dumps(rig))
        np.savez(self.out / 'motion.npz', **synthetic_motion(rig))
        self.summary('clip', {'frames': 49, 'fps': 24.0})
        self.keys('clip', 'keyframes_artist.json', [('k001', 0, 'start'), ('k002', 9, 'contact'), ('k003', 10, 'technical'),
                                                    ('k004', 30, 'extreme'), ('k005', 48, 'end')])

    def summary(self, name, value):
        d = self.proj / 'out' / name
        d.mkdir(parents=True, exist_ok=True)
        (d / 'summary.json').write_text(json.dumps(value))

    def keys(self, name, file, rows):
        doc = {'keyframes': [{'id': i, 'frame': f, 'type': t, 'note': ''} for i, f, t in rows]}
        (self.proj / 'out' / name / file).write_text(json.dumps(doc), encoding='utf-8')

    def preview(self, body, name='clip'):
        return server.retime_preview('alpha', name, body)

    def submit(self, args):
        return asyncio.run(server.new_job({'project': 'alpha', 'cmd': 'retime', 'args': args}))

    def err(self, call):
        with self.assertRaises(server.HTTPException) as raised:
            call()
        return raised.exception

    # ------------------------------------------------------------ preview
    def test_preview_plan_and_keys(self):
        data = self.preview({'target_fps': 30})
        self.assertEqual(data['keyframe_file'], 'keyframes_artist.json')
        self.assertEqual(data['keys_mode'], 'detect')
        self.assertEqual([(k['id'], k['source_frame'], k['target_frame'], k['locked']) for k in data['keys']],
                         [('k001', 0, 0, True), ('k002', 9, 11, True), ('k003', 10, 13, True), ('k004', 30, 38, True), ('k005', 48, 60, True)])
        self.assertEqual(data['collisions'], [])
        self.assertEqual(data['plan']['target_frames'], 61)
        self.assertLessEqual(data['plan']['locked_shift_ms_max'], 1000 / 60 + 1e-9)
        self.assertFalse(list(self.out.glob('retime*')), 'preview writes nothing')

    def test_preview_unlock_and_extra(self):
        data = self.preview({'target_fps': 30, 'unlock': ['k003'], 'lock': [20]})
        self.assertFalse(next(k for k in data['keys'] if k['id'] == 'k003')['locked'])
        self.assertEqual([r['source_frame'] for r in data['plan']['locked']], [0, 9, 20, 30, 48])
        self.assertEqual(data['extra_anchors'], [20])

    def test_preview_collision_reported(self):
        self.summary('clip', {'frames': 49, 'fps': 60.0})
        data = self.preview({'target_fps': 24})
        self.assertEqual(data['collisions'], [{'frames': [9, 10], 'target_frame': 4}])
        self.assertIsNone(data['plan'])
        self.assertIsNotNone(self.preview({'target_fps': 24, 'unlock': ['k003']})['plan'])

    def test_preview_validation(self):
        cases = {'bad fps': {'target_fps': 29.97}, 'same fps': {'target_fps': 24}, 'fps text': {'target_fps': 'x'},
                 'bad mode': {'keys': 'all'}, 'unknown id': {'unlock': ['k999']}, 'bad id': {'unlock': ['../x']},
                 'lock out of range': {'lock': [49]}, 'lock not int': {'lock': ['3']}, 'lock bool': {'lock': [True]},
                 'missing auto file': {'keys': 'auto'}}
        for label, body in cases.items():
            with self.subTest(label):
                self.assertEqual(self.err(lambda: self.preview({'target_fps': 30, **body})).status_code, 400, label)
        self.assertEqual(self.err(lambda: self.preview({}, name='../x')).status_code, 400)
        self.assertEqual(self.err(lambda: self.preview({}, name='nope')).status_code, 404)
        self.summary('clip', {'fps': 24.0})
        self.assertEqual(self.err(lambda: self.preview({'target_fps': 30})).status_code, 400, 'frames required')

    def test_keyframes_from_stabilize_parent(self):
        """A stabilize copy has no keyframe files; the parent's (same frames) are used."""
        self.summary('clip_stable', {'frames': 49, 'fps': 24.0, 'stabilized_from': 'clip'})
        np.savez(self.proj / 'out/clip_stable/motion.npz', **synthetic_motion(chain_rig()))
        data = self.preview({'target_fps': 30}, name='clip_stable')
        self.assertEqual((data['keyframe_source'], len(data['keys'])), ('clip', 5))
        self.submit({'source': 'clip_stable'})
        self.assertEqual(self.added[-1][2]['keys_from'], 'clip')
        argv = server.Jobs._argv(mock.Mock(), {'project': 'alpha', 'cmd': 'retime', 'args': self.added[-1][2]})
        self.assertIn('--keys-from', argv)
        self.assertEqual(argv[argv.index('--keys-from') + 1], 'clip')
        # mismatched numbering is refused
        self.summary('clip_stable', {'frames': 40, 'fps': 24.0, 'stabilized_from': 'clip'})
        self.assertIn('不一致', self.err(lambda: self.preview({'target_fps': 30}, name='clip_stable')).detail)
        # never borrow across a retimed copy
        self.summary('clip_stable', {'frames': 49, 'fps': 24.0, 'stabilized_from': 'clip_30fps'})
        self.summary('clip_30fps', {'frames': 61, 'fps': 30.0, 'retimed_from': 'clip'})
        self.assertIsNone(self.preview({'target_fps': 30}, name='clip_stable')['keyframe_file'])

    # ------------------------------------------------------------ job
    def test_submit_normalises_args_and_argv(self):
        job = self.submit({'source': 'clip', 'target_fps': 30, 'unlock': ['k003', 'k003'], 'lock': [20, 5], 'extra': '--evil'})
        self.assertEqual(job['cmd'], 'retime')
        args = self.added[-1][2]
        self.assertEqual(args, {'source': 'clip', 'name': 'clip_30fps', 'target_fps': 30.0, 'keys': 'detect',
                                'unlock': ['k003'], 'lock': [5, 20], 'keys_from': 'clip'})
        argv = server.Jobs._argv(mock.Mock(), {'project': 'alpha', 'cmd': 'retime', 'args': args})
        self.assertEqual(argv, [server.PY, '-m', 'v2r.cli', 'retime', str(self.proj), 'clip', '--name', 'clip_30fps',
                                '--fps', '30', '--keys', 'detect', '--unlock', 'k003', '--lock', '5,20'])

    def test_submit_guards(self):
        self.assertEqual(self.err(lambda: self.submit({'source': 'clip', 'name': 'clip'})).status_code, 400, 'no overwrite')
        (self.proj / 'out/clip_30fps').mkdir()
        self.assertEqual(self.err(lambda: self.submit({'source': 'clip'})).status_code, 409, 'existing output kept')
        self.assertEqual(self.err(lambda: self.submit({'source': 'clip', 'name': '../x'})).status_code, 400)
        self.assertEqual(self.err(lambda: self.submit({'source': 'nope'})).status_code, 404)
        (self.out / 'motion.npz').unlink()
        self.assertIn('motion.npz', self.err(lambda: self.submit({'source': 'clip', 'name': 'n2'})).detail)
        self.assertEqual(self.added, [])

    def test_submit_collision_rejected(self):
        self.summary('clip', {'frames': 49, 'fps': 60.0})
        e = self.err(lambda: self.submit({'source': 'clip', 'name': 'c24', 'target_fps': 24}))
        self.assertEqual(e.status_code, 400)
        self.assertIn('同一个目标帧', e.detail)
        self.submit({'source': 'clip', 'name': 'c24', 'target_fps': 24, 'unlock': ['k003']})
        self.assertEqual(len(self.added), 1)

    def test_outputs_carry_retime_summary(self):
        d = self.proj / 'out/clip_30fps'
        d.mkdir()
        (d / 'retime.json').write_text(json.dumps({'source': 'clip', 'target_fps': 30, 'segments': [], 'source_time_of_target_frame': [0.0] * 61}))
        rows = {r['name']: r for r in server.outputs('alpha')}
        self.assertEqual(rows['clip_30fps']['retime']['source'], 'clip')
        self.assertNotIn('source_time_of_target_frame', rows['clip_30fps']['retime'], 'long table stays out of the list')
        self.assertIsNone(rows['clip']['retime'])

    def test_monitor_knows_retime(self):
        from web.task_monitor import classify_argv, parse_progress, LABELS
        self.assertEqual(LABELS['retime'], '换算帧率')
        code = str(CODE)
        argv = ['python', '-m', 'v2r.cli', 'retime', str(self.proj), 'clip', '--name', 'x', '--fps', '30',
                '--keys', 'detect', '--unlock', 'k003', '--lock', '5', '--keys-from', 'clip']
        task = classify_argv(argv, code, str(self.root / 'projects'), (code,))
        self.assertEqual((task['project'], task['cmd'], task['args']['source'], task['args']['name']), ('alpha', 'retime', 'clip', 'x'))
        phase = parse_progress(['[v2r] retime done; retimed clip (49 @ 24fps) -> x (61 @ 30fps)', '[v2r] keyed 61 frames'], 'retime')['phase']
        self.assertEqual(phase['key'], 'export')


if __name__ == '__main__':
    unittest.main(verbosity=2)
