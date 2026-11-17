"""Export same-source FBX animation, preserving original object/rest hierarchy.

blender -b --factory-startup --python export_unity.py -- project motion.npz out.fbx options-json
Unlike load_model(), raw FBX import keeps ancestor empties/other armatures and
never rotates or reparents the source. Select only the target armature + ancestors
for animation-only delivery. Source materials/meshes are not needed by Unity.
"""
import os
import sys
import json
from contextlib import contextmanager, nullcontext

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from common import *  # noqa: E402,F403
from v2r.unity_export import validate_source_rig, root_basis, require_rigid_basis


@contextmanager
def source_rest_fbx_patch():
    """Write bone Model defaults from rest, not the current animated pose.

    Animation-only FBX has no skinned mesh/bind pose. Importers therefore use
    these defaults to reconstruct rest axes; baking frame zero here corrupts
    the rest skeleton whenever the clip starts with a non-identity pose.
    Also avoid Blender 4.0.2 quaternion-to-Euler instability at gimbal lock:
    derive XYZ angles from float64 orthogonalized matrices, then check the
    original TRS reconstruction so shear cannot be silently projected away.
    Patches apply before animation sampling and are restored even on failure.
    """
    import inspect
    import io_scene_fbx.export_fbx_bin as fb
    import io_scene_fbx.fbx_utils as fu
    if (bpy.app.version != (4, 0, 2)
            or list(inspect.signature(fu.ObjectWrapper.fbx_object_tx).parameters)
            != ['self', 'scene_data', 'rest', 'rot_euler_compat']
            or list(inspect.signature(fb.fbx_data_object_elements).parameters)
            != ['root', 'ob_obj', 'scene_data']):
        raise RuntimeError('UNSUPPORTED_FBX_EXPORTER: Unity export requires verified Blender 4.0.2 internals')
    original_elements = fb.fbx_data_object_elements
    original_tx = fu.ObjectWrapper.fbx_object_tx
    written_arms = set()

    def stable_tx(self, scene_data, rest=False, rot_euler_compat=None):
        matrix = self.fbx_object_matrix(scene_data, rest=rest)
        loc, quat, scale = matrix.decompose()
        rotation = quat.to_matrix()
        r = mat_np(matrix)[:3, :3] / np.asarray(scale)[None, :]
        u, _, vt = np.linalg.svd(r)
        r = u @ vt  # project float32 evaluation noise onto SO(3) in float64
        cy = float(np.hypot(r[0, 0], r[1, 0]))
        if cy > 1e-7:
            xyz = (np.arctan2(r[2, 1], r[2, 2]), np.arctan2(-r[2, 0], cy),
                   np.arctan2(r[1, 0], r[0, 0]))
        else:
            xyz = (np.arctan2(-r[1, 2], r[1, 1]), np.arctan2(-r[2, 0], cy), 0.0)
        rot = Euler(tuple(float(v) for v in xyz), 'XYZ')
        if rot_euler_compat is not None:
            rot.make_compatible(rot_euler_compat)
        # Never serialize a numerically invalid Euler branch or hidden shear.
        rebuilt = mat_np(Matrix.LocRotScale(loc, rot, scale))
        if not np.allclose(rebuilt, mat_np(matrix), atol=2e-5, rtol=2e-6):
            raise ValueError('UNREPRESENTABLE_FBX_TRANSFORM: ' + self.name)
        return loc, rot, scale, matrix, rotation

    def rest_tx(self, scene_data, rest=False, rot_euler_compat=None):
        return stable_tx(self, scene_data, rest=rest or self.is_bone,
                         rot_euler_compat=rot_euler_compat)

    def elements(root, ob_obj, scene_data):
        # This writer only serializes static Model defaults, not animation.
        fu.ObjectWrapper.fbx_object_tx = rest_tx
        try:
            result = original_elements(root, ob_obj, scene_data)
        finally:
            fu.ObjectWrapper.fbx_object_tx = stable_tx
        if ob_obj.type == 'ARMATURE' and not ob_obj.is_bone and ob_obj.key not in written_arms:
            written_arms.add(ob_obj.key)
            bones = [item for item in scene_data.objects if item.is_bone and item.armature == ob_obj]
            fb.fbx_data_bindpose_element(root, ob_obj, ob_obj.bdata, scene_data, bones=bones)
        return result

    fu.ObjectWrapper.fbx_object_tx = stable_tx
    fb.fbx_data_object_elements = elements
    try:
        yield
    finally:
        fb.fbx_data_object_elements = original_elements
        fu.ObjectWrapper.fbx_object_tx = original_tx


def export(project, motion_path, output, opt):
    rig = load_json(os.path.join(project, 'rig.json'))
    opts_path = os.path.join(project, 'prepare_opts.json')
    popt = load_json(opts_path) if os.path.isfile(opts_path) else {}
    source = rig['model']
    if os.path.splitext(source)[1].lower() != '.fbx' or not os.path.isfile(source):
        raise ValueError('UNITY_SOURCE_REQUIRED: original FBX is missing')
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=os.path.abspath(source), use_anim=False)
    arms = [o for o in bpy.context.scene.objects if o.type == 'ARMATURE']
    # Match the prepare importer, but retain all ancestors instead of deleting them.
    arm = max(arms, key=lambda a: len(a.data.bones)) if arms else None
    if arm is None or arm.name != rig['armature']:
        raise ValueError('SOURCE_RIG_MISMATCH: original armature not found')
    bpy.context.view_layer.update()
    source_world = mat_np(arm.matrix_world)
    source_bones = {b.name: {'parent': b.parent.name if b.parent else None,
                             'rest': mat_np(b.matrix_local)} for b in arm.data.bones}
    U = mat_np(up_matrix(popt.get('up', '+Z')))
    validate_source_rig(rig, source_world, source_bones, U)
    selected = [arm]
    parent = arm.parent
    while parent:
        if parent.type != 'EMPTY':
            raise ValueError('UNSUPPORTED_SOURCE_PARENT: animated/bone parent requires explicit retargeting')
        selected.append(parent)
        parent = parent.parent
    if arm.parent_type != 'OBJECT':
        raise ValueError('UNSUPPORTED_SOURCE_PARENT: bone-parented armature')
    for obj in selected:
        if obj.constraints or obj.animation_data and obj.animation_data.drivers:
            raise ValueError('UNSUPPORTED_SOURCE_DRIVER: constrained source hierarchy')
        obj.animation_data_clear()
    for pb in arm.pose.bones:
        if pb.constraints:
            raise ValueError('UNSUPPORTED_SOURCE_CONSTRAINT: ' + pb.name)
        b = pb.bone
        if not b.use_inherit_rotation or not b.use_local_location or b.inherit_scale != 'FULL':
            raise ValueError('UNSUPPORTED_BONE_INHERITANCE: ' + pb.name)
        pb.rotation_mode = 'QUATERNION'
        pb.matrix_basis = Matrix.Identity(4)
    bpy.context.view_layer.update()
    with np.load(motion_path) as z:
        G, Q = z['G'].copy(), z['quat'].copy()
    T = len(G)
    if T < 1 or G.shape != (T, 4, 4) or Q.shape != (T, len(rig['bones']), 4):
        raise ValueError('INVALID_MOTION: shape mismatch')
    if not np.isfinite(G).all() or not np.isfinite(Q).all() or not np.allclose(np.linalg.norm(Q, axis=-1), 1, atol=1e-4):
        raise ValueError('INVALID_MOTION: rotations must be finite unit quaternions')
    fps = float(opt.get('fps', 30))
    if not np.isfinite(fps) or not 1 <= fps <= 240:
        raise ValueError('INVALID_FPS')
    kind = opt.get('range', 'full')
    if kind not in ('full', 'keys'):
        raise ValueError('INVALID_RANGE')
    frames = list(range(T)) if kind == 'full' else sorted({0, T - 1} | {int(f) for f in opt.get('frames', []) if 0 <= int(f) < T})
    sc = bpy.context.scene
    sc.render.fps = int(round(fps))
    sc.render.fps_base = sc.render.fps / fps
    sc.frame_start, sc.frame_end = 0, T - 1
    arm.animation_data_create()
    act = bpy.data.actions.new(opt.get('name', 'clip'))
    arm.animation_data.action = act
    # W remains the production world matrix. This keeps the exact same local
    # channels while exporting the original W0: W0 * P = U^-1 * W * P.
    # No extra facing yaw: prepare uses facing to place cameras, not to rotate FBX.
    for t in range(T):
        for i, b in enumerate(rig['bones']):
            if b['parent'] < 0:
                q = Quaternion([float(x) for x in Q[t, i]])
                require_rigid_basis(root_basis(rig['world_matrix'], b['rest'], G[t], mat_np(q.to_matrix().to_4x4())))
    for t in frames:
        for i, b in enumerate(rig['bones']):
            pb = arm.pose.bones[b['name']]
            q = Quaternion([float(x) for x in Q[t, i]])
            if b['parent'] < 0:
                basis = require_rigid_basis(root_basis(rig['world_matrix'], b['rest'], G[t], mat_np(q.to_matrix().to_4x4())))
                loc, rot, _ = np_mat(basis).decompose()
                pb.location = loc
            else:
                rot = q
                pb.location = (0, 0, 0)
            if pb.rotation_quaternion.dot(rot) < 0:
                rot.negate()
            pb.rotation_quaternion = rot
            pb.scale = (1, 1, 1)
            pb.keyframe_insert('location', frame=t)
            pb.keyframe_insert('rotation_quaternion', frame=t)
    interp = opt.get('interp', 'BEZIER') if kind == 'keys' else 'LINEAR'
    if interp not in ('LINEAR', 'BEZIER'):
        raise ValueError('INVALID_INTERPOLATION')
    for fc in act.fcurves:
        for kp in fc.keyframe_points:
            kp.interpolation = interp
            if interp == 'BEZIER':
                kp.handle_left_type = kp.handle_right_type = 'AUTO_CLAMPED'
    sc.frame_set(0)
    bpy.context.view_layer.update()
    bpy.ops.object.select_all(action='DESELECT')
    for obj in selected:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = arm
    # Scope Blender exporter monkey patches to this call, including failures.
    # Otherwise a keys export also sparsifies subsequent full exports.
    from sparse_fbx import sparse_fbx_patch
    patch = sparse_fbx_patch(frames, interp) if kind == 'keys' else nullcontext()
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    with source_rest_fbx_patch(), patch:
        bpy.ops.export_scene.fbx(
            filepath=os.path.abspath(output), use_selection=True, object_types={'ARMATURE', 'EMPTY'},
            axis_forward='-Z', axis_up='Y', global_scale=1.0, apply_unit_scale=True,
            apply_scale_options='FBX_SCALE_NONE', use_space_transform=True, bake_space_transform=False,
            add_leaf_bones=False, use_armature_deform_only=False, armature_nodetype='NULL',
            bake_anim=True, bake_anim_use_all_actions=False, bake_anim_use_nla_strips=False,
            bake_anim_force_startend_keying=True, bake_anim_step=1.0,
            bake_anim_simplify_factor=1.0 if kind == 'keys' else 0.0)
    report = {'target': 'unity', 'source': os.path.basename(source), 'armature': arm.name,
              'ancestors': [o.name for o in selected[1:]], 'bones': len(rig['bones']),
              'production_up': popt.get('up', '+Z'), 'source_world': source_world.tolist(),
              'production_world': rig['world_matrix'], 'range': kind, 'key_frames': frames,
              'fps': fps, 'unity_editor_verified': False,
              'note': 'Animation-only FBX; use the original skeleton/Avatar. Unity import validation is still required.'}
    save_json(os.path.splitext(output)[0] + '.json', report)
    print('[v2r] exported original-skeleton Unity animation', output)


if __name__ == '__main__':
    args = script_args()
    export(args[0], args[1], args[2], json.loads(args[3]) if len(args) > 3 else {})
