"""Blender 4.0.2 integration tests for native-asset compilation (small generated data only).

blender -b --factory-startup --disable-autoexec --python-exit-code 1 --python tools/test_scan_asset.py
No source asset or shared scene is opened, saved, renamed or used as a fixture.
"""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

try:
    import bpy
except ModuleNotFoundError:
    bpy = None

if bpy is not None:
    import numpy as np
    from mathutils import Matrix

    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'v2r' / 'blender'))
    from scan_asset import NativeAsset, UnsupportedAsset


def _mesh(scene, name, coords, faces):
    data = bpy.data.meshes.new(name)
    data.from_pydata(coords, [], faces)
    data.update()
    obj = bpy.data.objects.new(name, data)
    scene.collection.objects.link(obj)
    return obj


def _native_points(objs):
    # Independent direct Blender reference, obtained in the ORIGINAL fixture
    # before import or before any clip keys have been authored (rest).
    bpy.context.view_layer.update()
    graph = bpy.context.evaluated_depsgraph_get()
    result = {}
    for o in objs:
        ev = o.evaluated_get(graph)
        result[o.name] = np.array([tuple(ev.matrix_world @ v.co) for v in ev.data.vertices])
    return result


def _fixture(blend, fbx):
    previous = set(bpy.data.user_map())
    window = bpy.context.window
    host, layer = window.scene, window.view_layer
    scene = bpy.data.scenes.new('M0 fixture')
    window.scene = scene
    try:
        scene.frame_start, scene.frame_end = 19, 22
        scene.render.fps = 30
        scene.unit_settings.system = 'METRIC'
        scene.unit_settings.scale_length = 0.1
        ad = bpy.data.armatures.new('tree')
        arm = bpy.data.objects.new('rig', ad)
        scene.collection.objects.link(arm)
        arm.location = (3, -2, 1.75)
        arm.rotation_euler[2] = 0.44
        arm.scale = (1.5,) * 3
        bpy.context.view_layer.objects.active = arm
        arm.select_set(True)
        bpy.ops.object.mode_set(mode='EDIT')
        # Bigger, unrelated root first. The actual driver is *not* its child.
        parent = None
        for i in range(14):
            b = ad.edit_bones.new(f'unused_{i}')
            b.head = (3, i, 0); b.tail = (3, i + 1, 0)
            b.parent = parent
            parent = b
        root = ad.edit_bones.new('hinge')
        root.head = (0, 0, 0); root.tail = (0, 1, 0)
        child_names = []
        for i in range(9):
            b = ad.edit_bones.new(f'w{i}')
            b.head = (i * .2, 1, 0); b.tail = (i * .2, 1.3, 0); b.parent = root
            child_names.append(b.name)
        bpy.ops.object.mode_set(mode='OBJECT')
        # First two triangles (quad) share an edge. Next shares only ONE
        # vertex, next shares none. Each has the same dominant skin influence.
        co = [(0, 0, 0), (0.8, 0, 0), (.6, .8, .03), (0, .9, .01),
              (-.8, 1.2, .2), (-.6, 1.5, .2), (2, 0, .1), (3, 0, .1), (2, 1, .1), (0, 0, 2)]
        body = _mesh(scene, 'z_skin', co, [(0, 1, 2, 3), (3, 4, 5), (6, 7, 8)])
        body.parent = arm
        body.location = (.3, -.1, .125)
        body.scale = (.8,) * 3
        mod = body.modifiers.new('opaque deformation', 'ARMATURE'); mod.object = arm
        body.vertex_groups.new(name='hinge').add(list(range(9)), .75, 'REPLACE')
        # 10 nonzero influences on a single vertex INCLUDING a very small one.
        # No top-k truncation, epsilon pruning, or silent normalization of raw storage.
        for j, name in enumerate(child_names):
            body.vertex_groups.new(name=name).add([0], 1e-8 if j == 0 else .03, 'REPLACE')
        mask = body.vertex_groups.new(name='paint mask'); mask.lock_weight = True
        mask.add([0, 9], .7, 'REPLACE')  # includes vertex with no actual bone driver
        # Rigid prop behind a transform node, bone parent inverse is not identity.
        socket = bpy.data.objects.new('socket', None)
        scene.collection.objects.link(socket)
        socket.parent = arm; socket.parent_type = 'BONE'; socket.parent_bone = 'hinge'
        socket.matrix_parent_inverse = Matrix.Translation((-.31, .01, .11))
        socket.location = (.1, .55, .2)
        prop = _mesh(scene, 'a_prop', [(0, 0, 0), (.2, 0, 0), (0, .2, 0)], [(0, 1, 2)])
        prop.parent = socket
        shell = _mesh(scene, 'b_object_attachment', [(0, 0, 0), (0, .3, 0), (0, 0, .3)], [(0, 1, 2)])
        shell.parent = arm; shell.location = (0, -.7, 0)
        world = _mesh(scene, 'background', [(-8, -8, -1), (8, -8, -1), (0, 8, -1)], [(0, 1, 2)])
        # Coincident text is NOT a binding on an unrelated mesh.
        world.vertex_groups.new(name='hinge').add([0], 1, 'REPLACE')
        meshes = (body, prop, shell)
        rest = _native_points(meshes)
        pb = arm.pose.bones['hinge']
        pb.lock_rotation = (False, True, True); pb.lock_ik_z = True
        for frame, loc in ((19, (.5, .25, .125)), (22, (1.2, -.2, .5))):
            pb.location = loc; pb.keyframe_insert(data_path='location', frame=frame)
        ref = {}
        for f in (19, 21, 22):
            scene.frame_set(f)
            ref[f] = _native_points(meshes)
        # Stored at a POSED intermediate frame, with a non-rest first pose.
        scene.frame_set(21)
        bpy.data.libraries.write(str(blend), {scene})
        # FBX smoke test: one take, only the pure-skinned part of the fixture.
        bpy.ops.object.select_all(action='DESELECT'); arm.select_set(True); body.select_set(True)
        bpy.ops.export_scene.fbx(filepath=str(fbx), use_selection=True, object_types={'ARMATURE', 'MESH'},
                                 add_leaf_bones=False, bake_anim=True, bake_anim_use_all_actions=False,
                                 bake_anim_use_nla_strips=False, bake_anim_simplify_factor=0.0)
        return rest, ref
    finally:
        window.scene = host
        window.view_layer = layer
        bpy.data.batch_remove(ids=set(bpy.data.user_map()) - previous)


def _contents(directory):
    return {p.name: (p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest())
            for p in directory.iterdir() if p.is_file()}


@unittest.skipUnless(bpy is not None, 'run inside background Blender')
class NativeAssetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix='test-native-asset-')
        cls.dir = Path(cls.temp.name)
        source = cls.dir / 'input'; source.mkdir()
        cls.blend, cls.fbx = source / 'motion.blend', source / 'motion.fbx'
        cls.rest, cls.frames = _fixture(cls.blend, cls.fbx)
        cls.contents = _contents(source)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def setUp(self):
        self.host_scene = bpy.context.scene
        self.host_frame = self.host_scene.frame_current
        self.host_active = bpy.context.view_layer.objects.active
        self.host_selection = set(bpy.context.selected_objects)
        self.host_ids = set(bpy.data.user_map())

    def tearDown(self):
        self.assertEqual(_contents(self.blend.parent), self.contents)
        self.assertEqual(self.host_ids, set(bpy.data.user_map()))
        self.assertEqual((self.host_scene, self.host_frame, self.host_active, self.host_selection),
                         (bpy.context.scene, bpy.context.scene.frame_current,
                          bpy.context.view_layer.objects.active, set(bpy.context.selected_objects)))

    def test_native_bind_animation_and_complete_csr(self):
        with NativeAsset(self.blend) as a:
            self.assertEqual((a.source_start, a.frame_count, a.fps), (19, 4, 30.))
            self.assertEqual(a.meta['counts']['unbound_environment_meshes'], 1)
            self.assertEqual(a.meta['counts']['bones'], 24)
            scene_meshes = [o.name for o in a.scene.objects if o.name in self.rest]
            self.assertEqual([m['name'] for m in a.meta['meshes']], scene_meshes)
            self.assertEqual(set(scene_meshes), set(self.rest))
            self.assertEqual(next(x for x in a.meta['inventory'] if x['name'] == 'background')['scope'],
                             'unbound_environment')
            self.assertNotEqual(a.scene, self.host_scene)
            self.assertEqual(bpy.context.scene, self.host_scene)
            named = {m['name']: m for m in a.meta['meshes']}
            for name, m in named.items():
                vs = slice(m['vertex_offset'], m['vertex_offset'] + m['vertices'])
                np.testing.assert_allclose(a.rest[vs], self.rest[name], atol=3e-6)
                for f in (22, 19, 21):  # random access, not stateful integration
                    np.testing.assert_allclose(a.vertices(f - 19)[vs], self.frames[f][name], atol=3e-6)
            self.assertGreater(np.max(abs(a.vertices(0) - a.rest)), .1)
            self.assertAlmostEqual(a.meta['units']['meters_per_unit'], .1)
            self.assertEqual(named['a_prop']['binding'], 'rigid_bone')
            self.assertEqual(named['b_object_attachment']['binding'], 'rigid_object')
            ib = next(b for b in a.meta['bones'] if b['name'] == 'hinge')
            self.assertGreater(ib['id'], 0); self.assertEqual(ib['parent_id'], -1)
            self.assertEqual(ib['locks']['rotation'], [False, True, True]); self.assertTrue(ib['ik_locks'][2])
            out = self.dir / 'audit'; a.write_asset(out)
            manifest = json.loads((out / 'asset.json').read_text(encoding='utf-8'))
            self.assertEqual(manifest['topology']['sha256'], hashlib.sha256((out / 'topology.npz').read_bytes()).hexdigest())
            before = _contents(out)
            with self.assertRaises(FileExistsError): a.write_asset(out)
            self.assertEqual(_contents(out), before)
            occupied = self.dir / 'occupied'; occupied.mkdir(); (occupied / 'asset.json').write_bytes(b'keep')
            with self.assertRaises(FileExistsError): a.write_asset(occupied)
            self.assertEqual((occupied / 'asset.json').read_bytes(), b'keep')
            self.assertFalse((occupied / 'topology.npz').exists())
            with np.load(out / 'topology.npz', allow_pickle=False) as z:
                self.assertEqual(z['rest'].dtype, np.float64)
                self.assertEqual(len(z['weight_offsets']), len(a.rest) + 1)
                self.assertEqual(z['weight_offsets'][-1], len(z['weight_indices']))
                self.assertEqual(z['group_offsets'][-1], len(z['group_indices']))
                body = named['z_skin']; start = body['vertex_offset']
                w = z['weight_values'][z['weight_offsets'][start]:z['weight_offsets'][start + 1]]
                self.assertEqual(len(w), 10); self.assertGreater(w.min(), 0); self.assertLess(w.min(), 1e-7)
                self.assertEqual(z['group_offsets'][start + 1] - z['group_offsets'][start], 11)
                self.assertEqual(z['weight_offsets'][start + 9], z['weight_offsets'][start + 10])
                sec = z['mesh_ids'] == body['id']
                np.testing.assert_array_equal(z['local_faces'][sec], [0, 1, 2, 3])
                np.testing.assert_array_equal(z['local_polygons'][sec], [0, 0, 1, 2])
                np.testing.assert_array_equal(z['face_bone_ids'][sec], [ib['id']] * 4)
                p = a.patch_ids[sec]
                self.assertEqual(p[0], p[1]); self.assertEqual(len(set(p)), 3)
                mr = named['a_prop']; start = mr['vertex_offset']
                np.testing.assert_array_equal(z['weight_indices'][z['weight_offsets'][start]:z['weight_offsets'][start + 3]], [ib['id']] * 3)
                j = named['b_object_attachment']['vertex_offset']
                self.assertEqual(z['weight_offsets'][j], z['weight_offsets'][j + 3])
                np.testing.assert_allclose((z['bone_rest_world'] @ z['bone_inverse_bind_world']),
                                           np.broadcast_to(np.eye(4), (24, 4, 4)), atol=1e-10)
            with self.assertRaises(IndexError): a.vertices(-1)
            with self.assertRaises(IndexError): a.vertices(a.frame_count)
            with self.assertRaises(TypeError): a.vertices(.5)

    def test_true_postscan_rename_same_private_asset(self):
        with NativeAsset(self.blend) as a:
            # Capture numeric scan FIRST. No fixture names influence anonymization.
            before = [a.rest.copy(), a.faces.copy(), a.mesh_ids.copy(), a.patch_ids.copy(),
                      a.local_faces.copy(), a.vertices(2).copy()]
            orig_names = [m['name'] for m in a.meta['meshes']]
            a.write_asset(self.dir / 'blind-before')
            for i, b in enumerate(list(a.armature.data.bones)):
                b.name = f'k_{1200-i:04d}'
            for i, m in enumerate(a.mesh_objects):
                m.name = f'o_{180-i:03d}'; m.data.name = f'd_{i:03d}'
            a.rescan()
            self.assertNotEqual(orig_names, [m['name'] for m in a.meta['meshes']])
            after = [a.rest, a.faces, a.mesh_ids, a.patch_ids, a.local_faces, a.vertices(2)]
            for x, y in zip(before, after): np.testing.assert_array_equal(x, y)
            a.write_asset(self.dir / 'blind-after')
            with np.load(self.dir / 'blind-before' / 'topology.npz', allow_pickle=False) as x, \
                 np.load(self.dir / 'blind-after' / 'topology.npz', allow_pickle=False) as y:
                for k in x.files:
                    if k not in {'mesh_names', 'bone_names'}: np.testing.assert_array_equal(x[k], y[k])

    def reject(self, expected, mutation):
        with NativeAsset(self.blend) as a:
            mutation(a)
            with self.assertRaises(UnsupportedAsset) as err:
                a.rescan()
            self.assertEqual(err.exception.code, expected, str(err.exception))

    def test_scope_failures(self):
        self.reject('UNSUPPORTED_AFFINE', lambda a: setattr(a.armature, 'scale', (2, 1, 1)))
        self.reject('UNSUPPORTED_MODIFIER', lambda a: a.mesh_objects[0].modifiers.new('same on first frame', 'SUBSURF'))
        self.reject('NO_REPLAYABLE_CHARACTER_ANIMATION', lambda a: a.armature.animation_data_clear())
        def remove_skin(a):
            m = next(o for o in a.mesh_objects if len(o.modifiers))
            m.modifiers.remove(m.modifiers[0])
        self.reject('UNDRIVEN_BINDING', remove_skin)
        def object_motion(a):
            a.armature.keyframe_insert(data_path='location', frame=19)
            a.armature.location.x += 2
            a.armature.keyframe_insert(data_path='location', frame=22)
        self.reject('MISSING_WORLD_BIND', object_motion)
        def ambiguous_nla(a):
            anim = a.armature.animation_data
            anim.nla_tracks.new().strips.new('second timeline', 20, anim.action)
        self.reject('AMBIGUOUS_NLA', ambiguous_nla)
        with NativeAsset(self.blend) as a:
            copy = a.armature.copy(); a.scene.collection.objects.link(copy)
            try:
                with self.assertRaises(UnsupportedAsset) as e: a.rescan()
                self.assertEqual(e.exception.code, 'ARMATURE_COUNT')
            finally:
                bpy.data.objects.remove(copy, do_unlink=True)

    def test_parenting_to_nonparented_skin_is_still_inventoried(self):
        with NativeAsset(self.blend) as a:
            skin = next(o for o in a.mesh_objects if len(o.modifiers))
            shell = next(o for o, m in zip(a.mesh_objects, a.meta['meshes']) if m['binding'] == 'rigid_object')
            skin.parent = None
            shell.parent = skin
            a.rescan()
            self.assertEqual(a.meta['counts']['meshes'], 3)
            self.assertEqual(a.meta['counts']['unbound_environment_meshes'], 1)
            self.assertTrue(any(x['reason'] == 'OBJECT_ONLY_ATTACHMENT' for x in a.meta['limitations_present']))

    def test_nonuniform_pose_is_rejected_when_sampled(self):
        with NativeAsset(self.blend) as a:
            pb = next(p for p in a.armature.pose.bones if p.lock_ik_z)
            pb.scale = (1, 1, 1); pb.keyframe_insert(data_path='scale', frame=19)
            pb.scale = (1, 1.3, 1); pb.keyframe_insert(data_path='scale', frame=22)
            a.rescan(); a.vertices(0)
            with self.assertRaises(UnsupportedAsset) as e: a.vertices(3)
            self.assertEqual(e.exception.code, 'UNSUPPORTED_AFFINE')

    def test_animated_fbx_frame_range_and_no_sidecars(self):
        with NativeAsset(self.fbx) as a:
            self.assertEqual((a.source_start, a.frame_count, a.fps), (19, 4, 30.))
            self.assertGreater(np.max(abs(a.vertices(0) - a.rest)), .01)
            self.assertGreater(np.max(abs(a.vertices(3) - a.vertices(0))), .01)
            self.assertEqual(a.meta['counts']['meshes'], 1)


if __name__ == '__main__':
    # Blender supplies its own CLI argv. --python-exit-code catches exceptions,
    # not all SystemExit cases, so explicitly fail the script on test failures.
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(NativeAssetTests))
    if not result.wasSuccessful():
        raise RuntimeError('native asset integration tests failed')
