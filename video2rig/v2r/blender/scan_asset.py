"""M0: read an animated *native* character in background Blender (tested with 4.0.2).

NativeAsset(path) owns a private scene. It never opens/resets/saves the caller's
file, clears animation, repairs missing skins, picks a root, or reads a label to
classify a surface. Use it in Blender's main thread, preferably with
``--background --disable-autoexec``. ``vertices(i)`` is lazy, not a clip cache.
``rescan()`` recompiles the same private scene, e.g. after an independent rename
test. ``close()`` or ``with NativeAsset(...)`` releases imported datablocks.

Scope: exactly one explicit armature and one unambiguous playback timeline;
armature vertex-group deformation (linear or preserve-volume), rigid object /
bone parent chains. We refuse rather than approximate unsupported deformation,
ambiguous bind placement, instancing, or undriven bindings. Positions come from
the native dependency graph, NOT a Python reimplementation of skinning. For
n-gons the rest tessellation is frozen: local triangle IDs do not jump between
diagonals when the polygon moves. The original polygon/corner map is exported.
"""
from collections import defaultdict
from contextlib import contextmanager
import hashlib
import json
import math
import operator
from pathlib import Path
import shutil
import tempfile

import bpy
import numpy as np


class UnsupportedAsset(ValueError):
    """A concrete, machine-readable reason this asset cannot be certified."""

    def __init__(self, code, detail):
        self.code, self.detail = code, detail
        super().__init__(f"{code}: {detail}")


def _require(ok, code, detail):
    if not ok:
        raise UnsupportedAsset(code, detail)


def _ids():
    # Unlike orphans_purge(), this lets us clean up only IDs *this* import created.
    return set(bpy.data.user_map())


def _get(items, prop, dtype, width=1):
    out = np.empty(len(items) * width, dtype=dtype)
    if len(out):
        items.foreach_get(prop, out)
    return out if width == 1 else out.reshape(-1, width)


def _indices(items, prop, width=1):
    return _get(items, prop, np.int32, width)


def _coords(mesh, matrix):
    # foreach_get matches Blender's native float32 storage; never round, weld or
    # subsample. Promote BEFORE multiplying by the complete native affine matrix.
    xyz = _get(mesh.vertices, 'co', np.float32, 3).astype(np.float64)
    xyz = xyz @ matrix[:3, :3].T + matrix[:3, 3]
    _require(np.isfinite(xyz).all(), 'NONFINITE_GEOMETRY', mesh.name)
    return xyz


def _matrix(value, label):
    a = np.array(value, dtype=np.float64)
    _require(np.isfinite(a).all(), 'NONFINITE_TRANSFORM', label)
    linear = a[:3, :3]
    metric = linear.T @ linear
    scale2 = np.trace(metric) / 3.0
    _require(scale2 > 0 and np.linalg.det(linear) > 0 and
             np.max(np.abs(metric / scale2 - np.eye(3))) <= 1e-4,
             'UNSUPPORTED_AFFINE', f'{label}: non-uniform scale, shear, reflection or singular transform')
    return a


def _parents(obj):
    p = obj.parent
    while p is not None:
        yield p
        p = p.parent


def _plane_topology(me):
    return (_indices(me.loops, 'vertex_index'), _indices(me.polygons, 'loop_start'),
            _indices(me.polygons, 'loop_total'))


def _check_topology(obj, ev, n, topo):
    # Counts alone would miss a reorder or a face rewrite with the same count.
    me = ev.data
    _require(len(me.vertices) == n and all(np.array_equal(x, y) for x, y in
             zip(topo, _plane_topology(me))), 'TOPOLOGY_CHANGED', obj.name)


def _action(id_block):
    ad = id_block.animation_data
    return ad.action if ad else None


def _is_constant(fc):
    if fc.modifiers:
        return False
    points = fc.keyframe_points
    sampled = fc.sampled_points
    if not (points or sampled):
        return False
    ref = (points[0] if points else sampled[0]).co[1]
    if not all(k.co[1] == ref for k in points) or not all(k.co[1] == ref for k in sampled):
        return False
    # Equal Bezier key values need not make a constant function.
    for i in range(len(points) - 1):
        if points[i].interpolation == 'BEZIER' and (
                points[i].handle_right[1] != ref or points[i + 1].handle_left[1] != ref):
            return False
    if points and fc.extrapolation == 'LINEAR' and (
            points[0].handle_left[1] != ref or points[-1].handle_right[1] != ref):
        return False
    return True


def _validate_anim(id_block):
    ad = id_block.animation_data
    if ad is None:
        return
    _require(not ad.drivers, 'UNSUPPORTED_DRIVER', id_block.name)
    _require(not ad.use_tweak_mode and not (ad.use_nla and any(
        not t.mute and len(t.strips) for t in ad.nla_tracks)),
        'AMBIGUOUS_NLA', f'{id_block.name}: bake the desired timeline to an active action')
    if ad.action:
        _require(ad.action_blend_type == 'REPLACE' and ad.action_influence == 1.0,
                 'UNSUPPORTED_ACTION_BLEND', id_block.name)


def _valid_integer(x, label):
    _require(math.isfinite(x) and abs(round(x) - x) <= 1e-4, 'NONINTEGRAL_NATIVE_RANGE', label)
    return int(round(x))


def _lock_data(p):
    return {'location': list(p.lock_location), 'rotation': list(p.lock_rotation),
            'rotation_w': bool(p.lock_rotation_w), 'rotations_4d': bool(p.lock_rotations_4d),
            'scale': list(p.lock_scale)}


def _constraint_data(c, obj_id, bone_id, arm):
    out = {'type': c.type, 'name': c.name, 'mute': c.mute, 'influence': float(c.influence),
           'owner_space': c.owner_space, 'target_space': c.target_space}
    target = getattr(c, 'target', None)
    if target:
        out['target_scene_object_id'] = obj_id.get(target)
        if target == arm:
            out['target_bone_id'] = bone_id.get(arm.data.bones.get(getattr(c, 'subtarget', '')))
    for axis in 'xyz':
        for prefix in ('use_limit_', 'use_min_', 'use_max_', 'min_', 'max_'):
            k = prefix + axis
            if hasattr(c, k):
                out[k] = getattr(c, k)
    return out


def _patches(faces, carriers):
    """Components of same-carrier triangles sharing an *edge*, not a point.

    Iterate in native triangle order. On a tie upstream, native bone ID wins.
    IDs follow first triangle, independent of hash iteration / labels.
    """
    parent = list(range(len(faces)))

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    prev = {}
    for i, (tri, carrier) in enumerate(zip(faces.tolist(), carriers.tolist())):
        a, b, c = tri
        for a, b in ((a, b), (b, c), (c, a)):
            if a == b:
                continue
            key = (min(a, b), max(a, b), carrier)
            j = prev.setdefault(key, i)
            if j != i:
                parent[root(i)] = root(j)
    lut = {}
    return np.fromiter((lut.setdefault(root(i), len(lut)) for i in range(len(faces))),
                       dtype=np.int32, count=len(faces))


class NativeAsset:
    def __init__(self, path):
        self.path = Path(path).expanduser().resolve(strict=True)
        self._ext = self.path.suffix.lower()
        _require(self._ext in ('.blend', '.fbx'), 'UNSUPPORTED_FORMAT', self.path.suffix)
        _require(bpy.app.background and bpy.context.mode == 'OBJECT', 'BACKGROUND_REQUIRED',
                 'use a dedicated Blender background process in object mode')
        _require(not any(getattr(bpy.app.handlers, event) for event in ('frame_change_pre', 'frame_change_post',
                     'depsgraph_update_pre', 'depsgraph_update_post')), 'SHARED_EVALUATION_HANDLER',
                 'use a dedicated background process; do not trigger application-wide animation handlers')
        self._owned = set()
        self.scene = None
        before = _ids()
        try:
            try:
                self._load()
            finally:
                self._owned = _ids() - before
            self._before = before
            self.rescan()
        except BaseException:
            self.close()
            raise

    def _load(self):
        if self._ext == '.blend':
            def append_scene(filename):
                with bpy.data.libraries.load(str(filename), link=False) as (src, dst):
                    _require(len(src.scenes) == 1, 'AMBIGUOUS_SCENE', f'{len(src.scenes)} scenes in file')
                    dst.scenes = src.scenes[:]
                return dst.scenes[0]

            # Never call open_mainfile, even if the caller already has the
            # input open. Appending from Main's own path is disallowed by bpy;
            # append a byte-for-byte private copy in that case. Assets relying
            # on other linked geometry/animation datablocks are out of scope.
            if bpy.data.filepath and Path(bpy.data.filepath).resolve() == self.path:
                with tempfile.TemporaryDirectory(prefix='native-asset-blend-') as temp:
                    copy = Path(temp) / self.path.name
                    shutil.copyfile(self.path, copy)
                    self.scene = append_scene(copy)
            else:
                self.scene = append_scene(self.path)
            _require(self.scene is not None, 'SCENE_LOAD_FAILED', str(self.path))
        else:
            self.scene = bpy.data.scenes.new('NativeAsset import')
            # 4.0.2's FBX operator needs a real window scene for edit bones.
            # A scene-only temp_override can silently edit the wrong armature.
            # Switch JUST the background window, restore in finally. No caller
            # objects are selected/unlinked/posed and no factory reset is used.
            window = bpy.context.window
            _require(window is not None, 'NO_BACKGROUND_WINDOW', 'FBX import needs an operator context')
            old_scene, old_layer = window.scene, window.view_layer
            with tempfile.TemporaryDirectory(prefix='native-asset-fbx-') as temp:
                private = Path(temp) / self.path.name
                shutil.copyfile(self.path, private)
                try:
                    window.scene = self.scene
                    result = bpy.ops.import_scene.fbx(filepath=str(private), use_anim=True,
                            anim_offset=0.0, use_image_search=False, use_subsurf=False,
                            automatic_bone_orientation=False, ignore_leaf_bones=False)
                    _require(result == {'FINISHED'}, 'FBX_IMPORT_FAILED', str(result))
                finally:
                    window.scene = old_scene
                    window.view_layer = old_layer

    @contextmanager
    def _context(self):
        _require(self.scene is not None, 'CLOSED_ASSET', str(self.path))
        with bpy.context.temp_override(scene=self.scene, view_layer=self.scene.view_layers[0]):
            yield

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        # Never purge the host's or another adapter's IDs, even if orphaned.
        if self._owned:
            bpy.data.batch_remove(ids=self._owned)
            self._owned.clear()
        self.scene = None
        self._before = None

    def _inventory(self):
        sc = self.scene
        _require(len(sc.view_layers) == 1, 'AMBIGUOUS_VIEW_LAYER', 'export one evaluation view layer')
        self._objects = list(sc.objects)  # same traversal as the render package; NEVER name-sort
        oi = self._obj_id = {o: i for i, o in enumerate(self._objects)}
        arms = [o for o in self._objects if o.type == 'ARMATURE']
        _require(len(arms) == 1, 'ARMATURE_COUNT', f'expected one armature, found {len(arms)}; never choose largest')
        arm = self.armature = arms[0]
        # Animating the private scene must not move even a library-linked
        # object shared with a different scene/file.
        for o in self._objects:
            _require(o in self._owned and not o.library and not o.override_library and
                     (o.data is None or (o.data not in self._before and not o.data.library)),
                     'SHARED_OR_LINKED_SCENE_DATA', o.name)
            _require(not o.instance_collection and o.instance_type == 'NONE' and not o.particle_systems,
                     'UNSUPPORTED_INSTANCING', o.name)
            _require(not o.rigid_body and not o.rigid_body_constraint, 'UNSUPPORTED_DYNAMICS', o.name)
        self.mesh_objects = []
        self._binding = []
        # A skinned mesh need not be parented to the armature object. Include
        # its explicitly parented accessories too; object parenting follows
        # the parent's *object transform*, not its deformed surface vertices.
        anchors = {arm} | {m for m in self._objects if m.type == 'MESH' and
                            any(md.type == 'ARMATURE' and md.object == arm for md in m.modifiers)}
        related = {obj for obj in self._objects if obj in anchors or anchors.intersection(_parents(obj))}
        inv = []
        for o in self._objects:
            rec = {'scene_object_id': oi[o], 'name': o.name, 'type': o.type,
                   'parent_object_id': oi.get(o.parent), 'parent_type': o.parent_type,
                   'hide_viewport': o.hide_viewport, 'hide_render': o.hide_render}
            parents = list(_parents(o))
            character_parent = any(p in anchors for p in parents)
            if o == arm:
                rec['scope'] = 'armature'
            elif o.type != 'MESH':
                _require(not (character_parent and o.type not in ('EMPTY', 'CAMERA', 'LIGHT', 'SPEAKER')),
                         'UNSUPPORTED_CHARACTER_GEOMETRY', f'{o.type} {o.name}')
                rec['scope'] = 'attachment_transform' if character_parent else 'scene_nonmesh'
            else:
                mods = [m for m in o.modifiers if m.type == 'ARMATURE']
                for m in mods:
                    _require(m.object == arm, 'AMBIGUOUS_ARMATURE_MODIFIER', o.name)
                if not (mods or character_parent):
                    # A constraint target is not an auditable native rigid bind.
                    # Do not silently report such a candidate as background.
                    for node in (o, *parents):
                        for con in node.constraints:
                            target = getattr(con, 'target', None)
                            if target and not con.mute:
                                _require(target not in related, 'UNSUPPORTED_CONSTRAINT_ATTACHMENT', o.name)
                        ad = node.animation_data
                        if ad:
                            for fc in ad.drivers:
                                _require(not any(t.id in related for var in fc.driver.variables for t in var.targets),
                                         'UNSUPPORTED_DRIVER_ATTACHMENT', o.name)
                    # Group strings on something with NO relationship to the rig
                    # are not bindings. Never use a coincident name to classify it.
                    rec['scope'] = 'unbound_environment'
                    rec['reason'] = 'no armature modifier or parent chain to character'
                else:
                    _require(len(mods) <= 1, 'MULTIPLE_DEFORMERS', o.name)
                    # No topology-altering or unverifiable modifier is accepted,
                    # even when it happens to preserve vertex count on one frame.
                    _require(all(m.type == 'ARMATURE' for m in o.modifiers), 'UNSUPPORTED_MODIFIER',
                             f'{o.name}: {[m.type for m in o.modifiers]}')
                    _require(not o.data.shape_keys, 'UNSUPPORTED_SHAPE_KEYS', o.name)
                    rigid_bone = None
                    for child in [o, *parents]:
                        if child.parent is None:
                            continue
                        _require(child.parent_type in ('OBJECT', 'BONE'), 'UNSUPPORTED_PARENTING', child.name)
                        if child.parent_type == 'BONE':
                            _require(child.parent == arm, 'AMBIGUOUS_BONE_PARENT', child.name)
                            rigid_bone = arm.data.bones.get(child.parent_bone)
                            _require(rigid_bone is not None, 'MISSING_BONE_PARENT', child.name)
                    md = mods[0] if mods else None
                    if md:
                        _require(md.show_render and md.show_viewport, 'DISABLED_DEFORMER', o.name)
                        _require(md.use_vertex_groups and not md.use_bone_envelopes and not md.vertex_group and
                                 not md.use_multi_modifier, 'UNSUPPORTED_SKIN_MODE', o.name)
                        _require(rigid_bone is None, 'COMPOUND_BONE_AND_SKIN_BIND', o.name)
                        kind = 'skinned'
                    else:
                        kind = 'rigid_bone' if rigid_bone is not None else 'rigid_object'
                    rec.update(scope='character_mesh', mesh_id=len(self.mesh_objects), binding=kind)
                    self.mesh_objects.append(o)
                    self._binding.append((kind, md, rigid_bone))
                rec['vertices'] = len(o.data.vertices)
                rec['polygons'] = len(o.data.polygons)
            inv.append(rec)
        _require(self.mesh_objects, 'NO_CHARACTER_MESH', 'no mesh explicitly bound to the armature')
        self._ancestry = {arm, *_parents(arm)}
        for obj in self.mesh_objects:
            self._ancestry.update([obj, *_parents(obj)])
        for obj in self._ancestry:
            _require(obj in oi and obj in self.scene.view_layers[0].objects[:],
                     'MISSING_EVALUATION_DEPENDENCY', obj.name)
            _require(obj.visible_get(view_layer=sc.view_layers[0]),
                     'HIDDEN_EVALUATION_DEPENDENCY', obj.name)
            _require(not any(not c.mute for c in obj.constraints), 'UNSUPPORTED_OBJECT_CONSTRAINT', obj.name)
            _require(obj.parent is None or obj.parent_type in ('OBJECT', 'BONE'),
                     'UNSUPPORTED_PARENTING', obj.name)
        _require(not arm.modifiers, 'UNSUPPORTED_ARMATURE_MODIFIER_STACK', arm.name)
        # Reject external controllers/caches rather than sampling a disconnected
        # append graph or triggering a simulation. Ordinary native bone limits
        # and internal same-armature constraints are evaluated by Blender.
        for pb in arm.pose.bones:
            for c in pb.constraints:
                if c.mute:
                    continue
                target = getattr(c, 'target', None)
                _require(c.type in {'LIMIT_LOCATION', 'LIMIT_ROTATION', 'LIMIT_SCALE', 'COPY_LOCATION',
                         'COPY_ROTATION', 'COPY_SCALE', 'COPY_TRANSFORMS', 'DAMPED_TRACK', 'TRACK_TO', 'IK'} and
                         target in (None, arm) and getattr(c, 'pole_target', None) in (None, arm),
                         'UNSUPPORTED_POSE_CONSTRAINT', f'{pb.name}: {c.type} or external controller')
        self._inv = inv

    def _timeline(self):
        arm, sc = self.armature, self.scene
        _require(arm.data.pose_position == 'POSE', 'NO_POSE_PLAYBACK', arm.name)
        _require(sc.render.frame_map_old == sc.render.frame_map_new, 'UNSUPPORTED_TIME_REMAP', sc.name)
        self.fps = float(sc.render.fps / sc.render.fps_base)
        _require(math.isfinite(self.fps) and self.fps > 0, 'INVALID_FPS', str(self.fps))
        # io_scene_fbx 4.0.2 converts key times at integer scene.render.fps,
        # not fps/fps_base. Don't claim exact native timing for NTSC FBX.
        _require(self._ext != '.fbx' or sc.render.fps_base == 1.0,
                 'UNSUPPORTED_FRACTIONAL_FBX_TIMING', f'{self.fps} fps; supply a native baked .blend')
        for id_block in {sc, *(o for o in self._ancestry), *(o.data for o in self._ancestry if o.data)}:
            _validate_anim(id_block)
            if id_block not in self._ancestry:
                _require(not _action(id_block), 'UNSUPPORTED_DATA_ANIMATION', id_block.name)
        ranges, bound_paths = [], {}
        object_channels = {'location', 'rotation_euler', 'rotation_quaternion', 'rotation_axis_angle', 'scale',
                           'delta_location', 'delta_rotation_euler', 'delta_rotation_quaternion', 'delta_scale'}
        # Only Blender RNA binding paths, never a semantic label lookup.
        for b in arm.pose.bones:
            for prop in ('location', 'scale', 'rotation_quaternion', 'rotation_euler', 'rotation_axis_angle'):
                bound_paths[b.path_from_id(prop)] = (b.bone, prop)
        varying_bones = set()
        for o in self._ancestry:
            ac = _action(o)
            if ac is None:
                continue
            for fc in ac.fcurves:
                if fc.mute or (fc.group and fc.group.mute):
                    continue
                path = fc.data_path
                if path in object_channels:
                    _require(_is_constant(fc), 'MISSING_WORLD_BIND',
                             f'{o.name}: animated object/ancestor placement has no independent world bind')
                elif o == arm and path in bound_paths:
                    b, prop = bound_paths[path]
                    if not _is_constant(fc):
                        varying_bones.add(b)
                else:
                    raise UnsupportedAsset('UNSUPPORTED_ANIMATION_CHANNEL', f'{o.name}: {path}')
            if o == arm:
                # Constant transform curves on a parent/helper can extend far
                # outside the authored FBX take. They prove static placement,
                # not a longer motion clip.
                ranges.append(tuple(float(x) for x in ac.frame_range))
        _require(varying_bones, 'NO_REPLAYABLE_CHARACTER_ANIMATION',
                 'no varying active native pose channels; a default scene timeline is not an animation')
        self._animated_bones = varying_bones
        if self._ext == '.blend':
            self.source_start, end = sc.frame_start, sc.frame_end
            frame_source = 'authored Blender scene.frame_start..frame_end inclusive (not preview or orphan actions)'
        else:
            _require(all(ac.users > int(ac.use_fake_user) for ac in self._owned if isinstance(ac, bpy.types.Action)),
                     'AMBIGUOUS_FBX_TAKES', 'unassigned imported actions; export one baked take')
            # The FBX operator leaves the scene end at its factory default. Use
            # only the assigned character animation, with no importer +1 offset.
            self.source_start = _valid_integer(min(x for x, _ in ranges), 'FBX action start')
            end = _valid_integer(max(y for _, y in ranges), 'FBX action end')
            frame_source = 'assigned native FBX character action range inclusive; import anim_offset=0'
        self.frame_count = int(end - self.source_start + 1)
        _require(self.frame_count >= 2 and any(y >= self.source_start and x <= end and y > x for x, y in ranges),
                 'NO_REPLAYABLE_RANGE', f'clip {self.source_start}..{end}, actions {ranges}')
        return frame_source

    def _bones(self, arm_world):
        arm = self.armature
        bones = self._bone_list = list(arm.data.bones)
        _require(bones, 'NO_BONES', arm.name)
        ids = self._bone_id = {b: i for i, b in enumerate(bones)}
        mats, heads, tails, info = [], [], [], []
        for i, b in enumerate(bones):
            p = arm.pose.bones[b.name]  # native ID-to-pose binding, not a classifier
            mat = arm_world @ np.array(b.matrix_local, np.float64)
            head = arm_world[:3, :3] @ b.head_local[:] + arm_world[:3, 3]
            tail = arm_world[:3, :3] @ b.tail_local[:] + arm_world[:3, 3]
            mats.append(mat); heads.append(head); tails.append(tail)
            info.append({'id': i, 'name': b.name, 'parent_id': ids.get(b.parent, -1), 'deform': b.use_deform,
                         'connected': b.use_connect, 'inherit_scale': b.inherit_scale,
                         'rotation_mode': p.rotation_mode, 'locks': _lock_data(p),
                         'ik_locks': [p.lock_ik_x, p.lock_ik_y, p.lock_ik_z],
                         'ik_limits_enabled': [p.use_ik_limit_x, p.use_ik_limit_y, p.use_ik_limit_z],
                         'ik_min': [p.ik_min_x, p.ik_min_y, p.ik_min_z],
                         'ik_max': [p.ik_max_x, p.ik_max_y, p.ik_max_z],
                         'collections': [c.name for c in b.collections], 'bbone_segments': b.bbone_segments,
                         'constraints': [_constraint_data(c, self._obj_id, ids, arm) for c in p.constraints]})
        mats = np.array(mats, np.float64)
        _require(np.isfinite(mats).all(), 'NONFINITE_BONE_BIND', arm.name)
        self._arrays.update(bone_rest_world=mats, bone_inverse_bind_world=np.linalg.inv(mats),
                            bone_rest_head_world=np.array(heads), bone_rest_tail_world=np.array(tails),
                            bone_rest_armature=np.array([np.array(b.matrix_local) for b in bones]),
                            bone_parents=np.array([x['parent_id'] for x in info], np.int32),
                            bone_names=np.array([b.name for b in bones], dtype=str), armature_rest_world=arm_world)
        return info

    def _geometry(self, dg):
        parts, offsets, faces, local, meshes, poly, corners, cmats = [], [0], [], [], [], [], [], []
        weight_ptr, weight_col, weight_val = [0], [], []
        group_ptr, group_col, group_val, groups = [0], [], [], []
        carriers, mesh_meta, face_offsets, self._checks, driven = [], [], [0], [], set()
        for mi, (obj, (kind, md, rigid)) in enumerate(zip(self.mesh_objects, self._binding)):
            me, ev = obj.data, obj.evaluated_get(dg)
            n = len(me.vertices)
            mat = _matrix(ev.matrix_world, obj.name)
            cmats.append(mat)
            # Original bind-space vertices, under the static object transform or
            # Blender's native REST bone-parent transform (including tail offset
            # and matrix_parent_inverse). No pose/clip sample supplies XYZ.
            pts = _coords(me, mat)
            topo = _plane_topology(me)
            _check_topology(obj, ev, n, topo)
            self._checks.append((n, topo))
            me.calc_loop_triangles()
            tri = _indices(me.loop_triangles, 'vertices', 3)
            _require(n and len(tri), 'EMPTY_CHARACTER_SURFACE', obj.name)
            lid = _indices(me.loop_triangles, 'loops', 3)
            _require(np.array_equal(topo[0][lid], tri), 'UNSTABLE_TRIANGLE_MAP', obj.name)
            parts.append(pts); faces.append(tri + offsets[-1]); offsets.append(offsets[-1] + n)
            corners.append(lid); poly.append(_indices(me.loop_triangles, 'polygon_index'))
            local.append(np.arange(len(tri), dtype=np.int32)); meshes.append(np.full(len(tri), mi, np.int32))
            face_offsets.append(face_offsets[-1] + len(tri))
            raw_start = len(groups)
            group_bone = {}
            for g in obj.vertex_groups:
                b = self.armature.data.bones.get(g.name)
                bi = self._bone_id.get(b, -1)
                groups.append({'id': len(groups), 'mesh_id': mi, 'local_group': g.index, 'name': g.name,
                               'bone_id': bi, 'locked': g.lock_weight})
                if b is not None and b.use_deform:
                    group_bone[g.index] = bi
            weights, empty = [], 0
            for v in me.vertices:
                ww = {}
                for g in v.groups:
                    val = float(g.weight)
                    _require(math.isfinite(val) and 0 <= val <= 1, 'INVALID_VERTEX_WEIGHT', obj.name)
                    group_col.append(raw_start + g.group); group_val.append(val)
                    if g.group in group_bone and val > 0:
                        ww[group_bone[g.group]] = val
                group_ptr.append(len(group_col))
                if kind == 'skinned':
                    if not ww:
                        empty += 1  # native Armature leaves these vertices in object space
                else:
                    _require(not ww, 'UNDRIVEN_BINDING', f'{obj.name}: bone weights without a skin modifier')
                    if rigid is not None:
                        ww = {self._bone_id[rigid]: 1.0}
                for bi, val in sorted(ww.items()):  # native numeric IDs only
                    weight_col.append(bi); weight_val.append(val); driven.add(self._bone_list[bi])
                weight_ptr.append(len(weight_col))
                total = sum(ww.values())
                weights.append([(bi, w / total) for bi, w in ww.items()] if total else [])
            _require(kind != 'skinned' or empty < n, 'UNDRIVEN_BINDING', f'{obj.name}: skin has no positive deform weights')
            cc = []
            for a, b, c in tri.tolist():
                votes = defaultdict(float)
                for v in (a, b, c):
                    for j, w in weights[v]:
                        votes[j] += w
                cc.append(min(votes, key=lambda k: (-votes[k], k)) if votes else -1)
            carriers.extend(cc)
            mesh_meta.append({'id': mi, 'name': obj.name, 'data_name': me.name, 'scene_object_id': self._obj_id[obj],
                              'binding': kind, 'rigid_bone_id': self._bone_id.get(rigid),
                              'driver': {'skinned': 'native vertex-group armature modifier', 'rigid_bone': 'native bone-parent transform',
                                         'rigid_object': 'object transforms only; no bone driver, never assigned a guessed root'}[kind],
                              'skinning': ('dual_quaternion' if md.use_deform_preserve_volume else 'linear') if md else None,
                              'vertices': n, 'triangles': len(tri), 'polygons': len(me.polygons),
                              'unweighted_skin_vertices': empty, 'vertex_offset': offsets[-2],
                              'face_offset': face_offsets[-2], 'locks': _lock_data(obj),
                              'parent_inverse': np.array(obj.matrix_parent_inverse).tolist(),
                              'materials': [slot.material.name if slot.material else None for slot in obj.material_slots]})
        # Include ancestors and internal solver targets when proving that an
        # animated rig actually drives this geometry (not an unrelated root).
        # Merely having a constraint on some arbitrary bone proves nothing.
        dependencies = {b: ({b.parent} if b.parent else set()) for b in self._bone_list}
        for p in self.armature.pose.bones:
            for c in p.constraints:
                if c.mute or c.influence <= 0:
                    continue
                targets = set()
                for obj_field, bone_field in (('target', 'subtarget'), ('pole_target', 'pole_subtarget')):
                    if getattr(c, obj_field, None) == self.armature:
                        target = self.armature.data.bones.get(getattr(c, bone_field, ''))
                        if target:
                            targets.add(target)
                dependencies[p.bone].update(targets)
                if c.type == 'IK':
                    chain = [p.bone, *p.bone.parent_recursive]
                    for member in chain[:c.chain_count or None]:
                        dependencies[member].update(targets)
        pending, affected = list(driven), set()
        while pending:
            bone = pending.pop()
            if bone not in affected:
                affected.add(bone)
                pending.extend(dependencies[bone] - affected)
        _require(affected & self._animated_bones, 'UNDRIVEN_CHARACTER',
                 'no animated ancestor or constraint target of any skin influence or rigid bone')
        self.rest, self.faces = np.concatenate(parts), np.concatenate(faces)
        self.mesh_ids, self.local_faces = np.concatenate(meshes), np.concatenate(local)
        carriers = np.array(carriers, np.int32)
        self.patch_ids = _patches(self.faces, carriers)
        first, counts = np.unique(self.patch_ids, return_index=True, return_counts=True)[1:]
        patch_meta = [{'id': i, 'mesh_id': int(self.mesh_ids[f]), 'bone_id': int(carriers[f]),
                       'first_face': int(f), 'triangles': int(counts[i])} for i, f in enumerate(first)]
        va = np.array(offsets, np.int64)
        self._arrays.update(rest=self.rest, faces=self.faces, mesh_ids=self.mesh_ids, patch_ids=self.patch_ids,
                local_faces=self.local_faces, face_bone_ids=carriers, local_polygons=np.concatenate(poly),
                local_corner_loops=np.concatenate(corners), mesh_vertex_offsets=va,
                mesh_face_offsets=np.array(face_offsets, np.int64), mesh_rest_world=np.array(cmats),
                mesh_names=np.array([m.name for m in self.mesh_objects], dtype=str),
                vertex_mesh_ids=np.repeat(np.arange(len(parts), dtype=np.int32), np.diff(va)),
                local_vertices=np.concatenate([np.arange(n, dtype=np.int32) for n in np.diff(va)]),
                weight_offsets=np.array(weight_ptr, np.int64), weight_indices=np.array(weight_col, np.int32),
                weight_values=np.array(weight_val, np.float32), group_offsets=np.array(group_ptr, np.int64),
                group_indices=np.array(group_col, np.int32), group_values=np.array(group_val, np.float32))
        return mesh_meta, groups, patch_meta

    def rescan(self):
        """Re-inventory this already-loaded private scene (no import or clip scan)."""
        # If validation fails midway, do not serve an earlier successful map
        # against the now different (unverified) Blender scene.
        self._compiled = False
        with self._context():
            self._inventory()
            frame_source = self._timeline()
            sc, arm = self.scene, self.armature
            old_frame, subframe, old_pose = sc.frame_current, sc.frame_subframe, arm.data.pose_position
            try:
                # Resolve the native bone-rest parent graph, not ANY clip pose.
                # Object/ancestor placements are proven static by _timeline.
                # Refresh constant object curves in REST at the original saved
                # time (there is no seek to the clip start or any probe frame).
                arm.data.pose_position = 'REST'
                sc.frame_set(old_frame, subframe=subframe)
                bpy.context.view_layer.update()
                dg = bpy.context.evaluated_depsgraph_get()
                _require(dg.scene_eval.original == sc, 'WRONG_DEPSGRAPH', sc.name)
                arm_world = _matrix(arm.evaluated_get(dg).matrix_world, arm.name)
                self._arrays = {}
                bones = self._bones(arm_world)
                meshes, groups, patches = self._geometry(dg)
            finally:
                arm.data.pose_position = old_pose
                sc.frame_set(old_frame, subframe=subframe)
                bpy.context.view_layer.update()
            u = sc.unit_settings
            self.meta = {
                'schema': 'v2r.native-asset/1', 'source': str(self.path), 'format': self._ext[1:],
                'blender_version': bpy.app.version_string, 'fps': self.fps, 'frame_count': self.frame_count,
                'source_start': self.source_start, 'source_end': self.source_start + self.frame_count - 1,
                'frame_source': frame_source, 'frame_convention': 'vertices(t): integer t=0..frame_count-1, native_frame=source_start+t',
                'rest_source': 'original full-resolution mesh data + explicit native armature REST bone/parent transforms; static world placement; NOT a clip pose',
                'coordinate_system': 'native right-handed Blender world (+Z up); no recenter, heuristic scale or axis conversion',
                'units': {'system': u.system, 'scale_length': float(u.scale_length), 'length_unit': u.length_unit,
                          'coordinates': 'Blender units (not rescaled)', 'meters_per_unit': None if u.system == 'NONE' else float(u.scale_length)},
                'counts': {'vertices': len(self.rest), 'triangles': len(self.faces), 'bones': len(bones),
                           'meshes': len(meshes), 'patches': len(patches), 'weight_entries': len(self._arrays['weight_indices']),
                           'unbound_environment_meshes': sum(o['scope'] == 'unbound_environment' for o in self._inv)},
                'armature': {'name': arm.name, 'scene_object_id': self._obj_id[arm], 'locks': _lock_data(arm)},
                'inventory': self._inv, 'meshes': meshes, 'bones': bones, 'groups': groups, 'patches': patches,
                'limitations_present': [dict(mesh_id=m['id'], reason='OBJECT_ONLY_ATTACHMENT') for m in meshes
                                        if m['binding'] == 'rigid_object'] + [dict(mesh_id=m['id'],
                                        reason='UNWEIGHTED_VERTICES_REMAIN_IN_OBJECT_SPACE', vertices=m['unweighted_skin_vertices'])
                                        for m in meshes if m['unweighted_skin_vertices']],
                'mapping': {'mesh_order': 'native scene.objects traversal filtered by explicit binding, never name sorted',
                            'bone_order': 'armature.data.bones native order; names are native binding/display labels only',
                            'triangles': 'original bind mesh.calc_loop_triangles order, frozen across frames; local_corner_loops/local_polygons index native mesh',
                            'weights': 'per global vertex weight_offsets/weight_indices/weight_values CSR; raw positive deform values, including ALL influences; rigid bone = 1; no guessed root',
                            'groups': 'group_offsets/group_indices/group_values retain ALL assigned native groups, even zero or nondeforming; group_indices index asset.groups',
                            'patches': 'largest sum of per-vertex normalized skin influences on triangle (ties: lower native bone ID); same carrier and edge connectivity within mesh',
                            'locks': 'native local DCC channel/IK locks, not a guarantee of inferred physical joint limits'},
                'scope': {'evaluated': 'private Blender viewport depsgraph at integer native frames; original bind tessellation',
                          'visibility': 'all explicitly bound meshes, including render-hidden; visibility is not a body-part classifier',
                          'fbx': 'post-Blender native import semantics, not a promise of identical evaluation in the originating DCC; embedded materials ignored for geometry',
                          'limits': 'one local scene / view layer / armature / playable pose timeline, static object-level placement, no topology modifiers, shape keys, simulations, scripted drivers or external constraint dependencies',
                          'audit': 'rest, metadata, topology compiled once; sample-time geometry/scale checks in vertices(t); no pre-scan of the clip'}}
            self._compiled = True
            return self

    def vertices(self, t):
        _require(self._compiled, 'INVALIDATED_SCAN', 'repair the private scene and rescan before sampling')
        if isinstance(t, (bool, np.bool_)):
            raise TypeError('t must be an integer source sample, not bool')
        i = operator.index(t)
        if not 0 <= i < self.frame_count:
            raise IndexError(f'source sample {i} outside [0, {self.frame_count})')
        with self._context():
            self.scene.frame_set(self.source_start + i)
            dg = bpy.context.evaluated_depsgraph_get()
            arm_eval = self.armature.evaluated_get(dg)
            _matrix(arm_eval.matrix_world, self.armature.name)
            # Explicitly reject time-varying non-rigid scales/shear on sampled
            # bones. No need to re-scan or pre-play the full clip to load it.
            for p in arm_eval.pose.bones:
                _matrix(p.matrix, p.name)
            out = []
            for obj, (n, topo) in zip(self.mesh_objects, self._checks):
                ev = obj.evaluated_get(dg)
                _check_topology(obj, ev, n, topo)
                out.append(_coords(ev.data, _matrix(ev.matrix_world, obj.name)))
            return np.concatenate(out)

    def write_asset(self, directory):
        """Write the review products only. Never save a .blend or overwrite input."""
        _require(self._compiled, 'INVALIDATED_SCAN', 'cannot write an incomplete scan')
        path = Path(directory).resolve()
        path.mkdir(parents=True, exist_ok=True)
        top = path / 'topology.npz'
        manifest = path / 'asset.json'
        if any(p.exists() or p.is_symlink() for p in (top, manifest)):
            raise FileExistsError('native-asset audit products already exist; supply a fresh directory')
        # Publish on the SAME filesystem using no-replace links. Unlike a
        # check + replace, a concurrent publisher cannot clobber the first.
        with tempfile.TemporaryDirectory(dir=path, prefix='.native-asset-') as temp:
            tmp_npz, tmp_json = Path(temp) / top.name, Path(temp) / manifest.name
            np.savez_compressed(tmp_npz, **self._arrays)
            self.meta['topology'] = {'file': top.name, 'sha256': hashlib.sha256(tmp_npz.read_bytes()).hexdigest(),
                                     'arrays': {k: {'shape': list(a.shape), 'dtype': str(a.dtype)} for k, a in self._arrays.items()}}
            tmp_json.write_text(json.dumps(self.meta, ensure_ascii=False, allow_nan=False, indent=2) + '\n', encoding='utf-8')
            top.hardlink_to(tmp_npz)
            try:
                manifest.hardlink_to(tmp_json)
            except OSError:
                # Roll back only the file we just published, not an unrelated
                # entry substituted by the caller in the interim.
                if top.exists() and top.samefile(tmp_npz):
                    top.unlink()
                raise
