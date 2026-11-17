"""Studio Unity export API/dispatch regression tests; no Blender or Unity required.

Run: python -m unittest discover -s tools -p test_studio_unity_api.py -v
"""
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class UnityExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.env = patch.dict(os.environ, {'V2R_ROOT': str(cls.root),
                                         'STUDIO_DATA': str(cls.root / 'studio'),
                                         'STUDIO_DISABLE_WORKER': '1'})
        cls.env.start()
        cls.a = importlib.import_module('studio.app')

    @classmethod
    def tearDownClass(cls):
        cls.env.stop()
        cls.temp.cleanup()

    def setUp(self):
        a = self.a
        self.db = a.DB(str(self.root / 'test.db'))
        for table in ('exports', 'works'):
            self.db.run('DELETE FROM ' + table)
        self.patches = [patch.object(a, 'db', self.db), patch.object(a.config, 'ENGINE', 'v2r'),
                        patch.object(a.config, 'PROJ', str(self.root / 'projects')),
                        patch.object(a.config, 'EXPORTS', str(self.root / 'exports'))]
        for p in self.patches:
            p.start()
        self.addCleanup(lambda: [p.stop() for p in reversed(self.patches)])
        self.project = self.root / 'projects' / 'test'
        self.out = self.project / 'out' / 'clip'
        self.out.mkdir(parents=True, exist_ok=True)
        self.model = self.project / 'source.fbx'
        self.model.write_bytes(b'source fixture, not a real FBX')
        self.write_json(self.project / 'rig.json', {'model': str(self.model)})
        self.write_json(self.out / 'summary.json', {'fps': 24, 'frames': 25})
        self.write_json(self.out / a.keyframes_store.ARTIST_FILE,
                        {'revision': 2, 'keyframes': [{'frame': 0}, {'frame': 24}]})
        (self.out / 'motion.npz').write_bytes(b'mocked motion')
        self.db.run("INSERT INTO works (id,user_id,character_id,video_id,title,project,result_name,status,created,updated) "
                    "VALUES (1,1,1,1,'clip','test','clip','ready',0,0)")
        a.app.dependency_overrides[a.current_user] = lambda: {'id': 1, 'role': 'user'}
        self.addCleanup(a.app.dependency_overrides.clear)
        self.client = TestClient(a.app)

    @staticmethod
    def write_json(path, data):
        path.write_text(json.dumps(data), encoding='utf-8')

    def post(self, **options):
        return self.client.post('/api/works/1/exports', headers={'X-Studio': '1'},
                                json={'format': 'fbx', 'range': 'full', **options})

    def test_default_studio_same_fps_still_direct_download(self):
        r = self.post()
        self.assertEqual(r.status_code, 400)
        self.assertIn('直接下载', r.json()['detail'])
        r = self.post(range='keys')
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()['options']['target'], 'studio')

    def test_unity_full_same_fps_is_queued_and_listed(self):
        r = self.post(target='unity', fps=24)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()['status'], 'waiting')
        self.assertIsNone(r.json()['options']['fps'])
        self.assertEqual(self.client.get('/api/works/1/exports').json()[0]['options']['target'], 'unity')
        self.assertEqual(self.post(target='unity').status_code, 400)  # pending export guard

    def test_unity_keys_requires_two_saved_keys(self):
        self.write_json(self.out / self.a.keyframes_store.ARTIST_FILE, {'keyframes': [{'frame': 0}]})
        r = self.post(target='unity', range='keys')
        self.assertEqual(r.status_code, 400)
        self.assertIn('2 个关键帧', r.json()['detail'])

    def test_invalid_target_and_non_fbx_rejected(self):
        for opts in ({'target': 'bogus'}, {'target': None}, {'target': 'unity', 'format': 'glb'},
                     {'target': 'unity', 'format': 'bvh'}):
            with self.subTest(opts=opts):
                self.assertEqual(self.post(**opts).status_code, 400)

    def test_source_must_be_existing_fbx(self):
        for model in (str(self.model.with_suffix('.glb')), str(self.project / 'missing.fbx'), None):
            with self.subTest(model=model):
                self.write_json(self.project / 'rig.json', {'model': model})
                self.assertEqual(self.post(target='unity').status_code, 400)

    def test_fake_rejected_in_api_and_worker(self):
        with patch.object(self.a.config, 'ENGINE', 'fake'), patch.object(self.a.shutil, 'copy2') as copy:
            self.assertEqual(self.post(target='unity').status_code, 400)
            with self.assertRaises(self.a.HTTPException):
                self.a.run_export({'id': 1, 'work_id': 1, 'kind': 'full',
                                   'options': json.dumps({'format': 'fbx', 'target': 'unity'})})
            copy.assert_not_called()

    def dispatch(self, kind, fps=None):
        r = self.post(target='unity', range=kind, fps=fps)
        self.assertEqual(r.status_code, 200, r.text)
        e = self.db.one('SELECT * FROM exports WHERE id = ?', r.json()['id'])
        calls = []

        def blender(cmd, **kwargs):
            calls.append(cmd)
            Path(cmd[-2]).write_bytes(b'mocked Unity FBX')
            return type('Result', (), {'returncode': 0})()

        with patch.object(self.a.subprocess, 'run', side_effect=blender), \
                patch.object(self.a, 'retime_motion', return_value=([0, 30], {'target_frames': 31})) as retime:
            output = self.a.run_export(e)
            self.assertEqual(retime.call_count, 1 if fps else 0)
        cmd = calls[0]
        self.assertEqual(cmd[3:5], ['--python-exit-code', '1'])
        script_index = cmd.index('--python') + 1
        self.assertTrue(cmd[script_index].endswith(os.path.join('v2r', 'blender', 'export_unity.py')))
        self.assertEqual(cmd[script_index + 1], '--')
        self.assertEqual(cmd[script_index + 2], str(self.project))
        self.assertIn('_unity', Path(output).name)
        options = json.loads(cmd[-1])
        self.assertEqual(options['range'], kind)
        self.assertEqual(options['fps'], fps or 24)
        self.assertEqual(options['interp'], 'BEZIER')
        self.assertEqual(options['name'], Path(output).stem)
        self.db.update('exports', e['id'], file=output, status='done')
        response = self.client.get(f'/api/exports/{e["id"]}/download')
        self.assertEqual(response.status_code, 200)
        self.assertIn('_unity', response.headers['content-disposition'])
        return cmd, options

    def test_unity_full_dispatch(self):
        _, options = self.dispatch('full')
        self.assertNotIn('frames', options)

    def test_unity_keys_dispatch_zero_based(self):
        _, options = self.dispatch('keys')
        self.assertEqual(options['frames'], [0, 24])

    def test_unity_retime_before_dispatch(self):
        cmd, options = self.dispatch('keys', 30)
        self.assertEqual(options['frames'], [0, 30])
        self.assertTrue(cmd[-3].endswith('motion_retimed.npz'))

    def test_worker_blender_failure_not_success(self):
        r = self.post(target='unity')
        e = self.db.one('SELECT * FROM exports WHERE id = ?', r.json()['id'])
        with patch.object(self.a.subprocess, 'run', return_value=type('Result', (), {'returncode': 1})()):
            with self.assertRaisesRegex(RuntimeError, 'blender rc=1'):
                self.a.run_export(e)


if __name__ == '__main__':
    unittest.main()
