"""Blender integration regression for animation-only same-source FBX export.
Run with Blender --background --factory-startup --python this.py -- <scratch>.
Builds its own FBX (including an ancestor Empty); never modifies real projects.
"""
import os
import sys
import json
import math
import importlib.util

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
sys.path.insert(0, os.path.join(CODE, 'v2r', 'blender'))
from common import *
from export_unity import export, source_rest_fbx_patch


def make_source(path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    parent = bpy.data.objects.new('CharacterRoot', None)
    bpy.context.collection.objects.link(parent)
    parent.location = (0.3, -0.4, 0.2)
    parent.rotation_euler = (0.0, 0.0, 0.2)
    data = bpy.data.armatures.new('SourceSkeleton')
    arm = bpy.data.objects.new('Creature', data)
    bpy.context.collection.objects.link(arm)
    arm.parent = parent
    arm.location = (0.1, 0.2, 0.3)
    bpy.context.view_layer.objects.active = arm
    arm.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT')
    root = data.edit_bones.new('Root')
    root.head, root.tail = (0, 0, 0), (0, 1, 0)
    child = data.edit_bones.new('Limb')
    child.head, child.tail, child.parent = (0, 1, 0), (0.3, 2, 0.2), root
    child.roll = 0.4
    other = data.edit_bones.new('AccessoryRoot')
    other.head, other.tail = (1, 0, 0), (1, 0.5, 0)
    bpy.ops.object.mode_set(mode='OBJECT')
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.export_scene.fbx(filepath=path, add_leaf_bones=False, bake_anim=False)


def import_source(path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=path, use_anim=False)
    arm = next(o for o in bpy.context.scene.objects if o.type == 'ARMATURE')
    bpy.context.view_layer.update()
    return arm


def run(scratch):
    import io_scene_fbx.fbx_utils as fu
    import io_scene_fbx.export_fbx_bin as fb
    from sparse_fbx import sparse_fbx_patch
    original_simplify = fu.AnimationCurveNodeWrapper.simplify
    original_array_writer = fb.elem_data_single_int32_array
    original_elements = fb.fbx_data_object_elements
    original_tx = fu.ObjectWrapper.fbx_object_tx
    try:
        with source_rest_fbx_patch():
            raise RuntimeError('intentional rest patch cleanup test')
    except RuntimeError:
        pass
    assert fb.fbx_data_object_elements is original_elements
    assert fu.ObjectWrapper.fbx_object_tx is original_tx
    # Exercise cleanup on exceptions as well as successful sparse exports.
    try:
        with sparse_fbx_patch([0, 3, 6], 'LINEAR'):
            raise RuntimeError('intentional patch cleanup test')
    except RuntimeError:
        pass
    assert fu.AnimationCurveNodeWrapper.simplify is original_simplify
    assert fb.elem_data_single_int32_array is original_array_writer
    os.makedirs(scratch, exist_ok=True)
    source = os.path.join(scratch, 'source.fbx')
    make_source(source)
    reports = []
    for up in ('+Z', '-Z', '+Y', '-Y', '+X', '-X'):
        arm = import_source(source)
        W0 = mat_np(arm.matrix_world)
        U = mat_np(up_matrix(up))
        W = U @ W0
        bones = list(arm.data.bones)
        names = [b.name for b in bones]
        rig = {'armature': arm.name, 'model': source, 'world_matrix': W.tolist(),
               'bones': [{'name': b.name, 'parent': names.index(b.parent.name) if b.parent else -1,
                          'rest': mat_np(b.matrix_local).tolist()} for b in bones]}
        project = os.path.join(scratch, up.replace('+', 'p').replace('-', 'n'))
        os.makedirs(project, exist_ok=True)
        save_json(os.path.join(project, 'rig.json'), rig)
        save_json(os.path.join(project, 'prepare_opts.json'), {'up': up})
        T = 7
        G = np.tile(np.eye(4), (T, 1, 1))
        Q = np.zeros((T, len(bones), 4))
        Q[:, :, 0] = 1
        for t in range(T):
            G[t] = mat_np(Matrix.Translation((t * 0.05, t * 0.03, t * 0.01)) @ Matrix.Rotation((t + 1) * 0.13, 4, 'Z'))
            Q[t, names.index('Limb')] = list(Quaternion((1, 0, 0), (t + 1) * 0.1))
        motion = os.path.join(project, 'motion.npz')
        np.savez(motion, G=G, quat=Q)
        # Source-space oracle uses identical local basis, not exported rest axes.
        expected = []
        for pb in arm.pose.bones:
            pb.rotation_mode = 'QUATERNION'
            pb.matrix_basis = Matrix.Identity(4)
        for t in range(T):
            apply_pose(arm, rig, G[t], Q[t])
            bpy.context.view_layer.update()
            expected.append({b.name: mat_np(arm.matrix_world @ arm.pose.bones[b.name].matrix) for b in bones})
        for kind in ('full', 'keys'):
            dest = os.path.join(project, kind + '.fbx')
            export(project, motion, dest, {'range': kind, 'frames': [0, 3, 6], 'fps': 24, 'interp': 'LINEAR'})
            assert fb.fbx_data_object_elements is original_elements, 'rest writer leaked'
            assert fu.ObjectWrapper.fbx_object_tx is original_tx, 'transform writer leaked'
            assert fu.AnimationCurveNodeWrapper.simplify is original_simplify, 'sparse simplify leaked'
            assert fb.elem_data_single_int32_array is original_array_writer, 'sparse flags leaked'
            bpy.ops.wm.read_factory_settings(use_empty=True)
            bpy.ops.import_scene.fbx(filepath=dest, use_anim=True, anim_offset=0)
            out = next(o for o in bpy.context.scene.objects if o.type == 'ARMATURE')
            assert out.parent and out.parent.name == 'CharacterRoot', 'ancestor path lost'
            assert set(out.data.bones.keys()) == set(names), 'bone names changed'
            # FBX import may re-express rest axes. Correct with rest delta, but
            # compare full matrices to catch twists, not only joint head positions.
            # Ensure object channels are evaluated before sampling static rest.
            bpy.context.scene.frame_set(2)
            out_rest = {b.name: mat_np(out.matrix_world @ b.matrix_local) for b in out.data.bones}
            raw = import_source(source)
            src_rest = {b.name: mat_np(raw.matrix_world @ b.matrix_local) for b in raw.data.bones}
            rest_error = max(float(np.max(np.abs(out_rest[n] - src_rest[n]))) for n in names)
            assert rest_error < 2e-4, ('source rest changed', up, kind, rest_error)
            bpy.ops.wm.read_factory_settings(use_empty=True)
            bpy.ops.import_scene.fbx(filepath=dest, use_anim=True, anim_offset=0)
            out = next(o for o in bpy.context.scene.objects if o.type == 'ARMATURE')
            scene = bpy.context.scene
            scene.render.fps = 24
            scene.render.fps_base = 1
            # anim_offset=0 maps FBX time zero to Blender scene frame zero.
            errors = []
            raw_errors = []
            for t in (range(T) if kind == 'full' else [0, 3, 6]):
                scene.frame_set(t)
                for name in names:
                    actual = mat_np(out.matrix_world @ out.pose.bones[name].matrix)
                    raw_errors.append(float(np.max(np.abs(actual - expected[t][name]))))
                    corrected = actual @ np.linalg.inv(out_rest[name]) @ src_rest[name]
                    error = float(np.max(np.abs(corrected - expected[t][name])))
                    errors.append(error)
                    if error > 2e-4 and name == 'Root':
                        print('DEBUG_ROOT', t, 'range', list(out.animation_data.action.frame_range), 'actual', corrected.tolist(), 'expected', expected[t][name].tolist())
            max_error = max(errors)
            reports.append({'up': up, 'range': kind, 'max_matrix_error': max_error,
                            'max_raw_matrix_error': max(raw_errors), 'max_rest_matrix_error': rest_error})
            assert max(raw_errors) < 2e-4, reports[-1]
            assert max_error < 2e-4, reports[-1]
    save_json(os.path.join(scratch, 'validation.json'), {'passed': True, 'cases': reports, 'unity_editor_verified': False})
    print('UNITY_BLENDER_TEST_PASSED', json.dumps(reports))


if __name__ == '__main__':
    run(script_args()[0])
