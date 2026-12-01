"""Inside Blender: blender -b --factory-startup --python-exit-code 1 --python THIS -- PROJECT OUTPUT_DIR NAME REPORT.json

Re-import one exported animation, check every sample against the NPZ via the imported
bones, not the original FK. Use rest-space landmarks to account for FBX bone-roll and
leaf-tail conventions. This does not certify Max controllers, Unity or mesh deformation.
"""
import json
import sys
from pathlib import Path

import bpy
import numpy as np


def main():
    project, directory, name, output = sys.argv[sys.argv.index('--') + 1:]
    project = Path(project); out = Path(directory)
    report_path = Path(output)
    if report_path.exists(): raise FileExistsError(report_path)
    rig = json.loads((project / 'rig.json').read_text(encoding='utf-8'))
    with np.load(out / 'motion.npz', allow_pickle=False) as z:
        reference = z['kp']; fps = float(z['fps'])
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = int(round(fps)); scene.render.fps_base = scene.render.fps / fps
    bpy.ops.import_scene.fbx(filepath=str(out / (name + '.fbx')), use_anim=True, ignore_leaf_bones=False)
    arm = max((o for o in scene.objects if o.type == 'ARMATURE'), key=lambda o: len(o.data.bones))
    action = arm.animation_data.action
    names = [b['name'] for b in rig['bones']]; parents = [b['parent'] for b in rig['bones']]
    if set(arm.data.bones.keys()) != set(names) or any((arm.data.bones[n].parent.name if arm.data.bones[n].parent else None) != (names[p] if p >= 0 else None) for n, p in zip(names, parents)):
        raise ValueError('Exported FBX has a different bone hierarchy')
    start, end = action.frame_range; scene_fps = scene.render.fps / scene.render.fps_base
    if abs(scene_fps - fps) > 1e-4 or abs((end-start) - (len(reference)-1)) > .001:
        raise ValueError(f'Animation sample range/fps mismatch: {start}..{end} at {scene_fps}')
    kps = rig['keypoints']; ids = [k['bone'] for k in kps]; src_world = np.asarray(rig['world_matrix'])
    W = np.array(arm.matrix_world); rest = np.array([W @ np.asarray(arm.data.bones[n].matrix_local) for n in names]);
    src_rest = src_world @ np.asarray([b['rest'] for b in rig['bones']]); rest_head_err = float(np.linalg.norm(rest[:, :3, 3] - src_rest[:, :3, 3], axis=-1).max())
    mark = np.ones((len(kps), 4))
    for i, (k, b) in enumerate(zip(kps, ids)):
        v = k['local'] if k['type'] == 'offaxis' else [0., k.get('tail_len', rig['bones'][b]['length']) if k['type'] == 'tail' else 0., 0.]
        mark[i] = np.linalg.solve(rest[b], src_rest[b] @ np.r_[v, 1.])
    pb = [arm.pose.bones[names[b]] for b in ids]; errs = []
    for t in range(len(reference)):
        scene.frame_set(int(np.floor(start)) + t, subframe=float(start % 1)); bpy.context.view_layer.update()
        posed = np.asarray(arm.matrix_world) @ np.array([np.asarray(p.matrix) for p in pb]); kp = np.einsum('kij,kj->ki', posed, mark)[:, :3]
        errs.append(np.linalg.norm(kp - reference[t], axis=-1))
    e = np.asarray(errs); meshes = [o for o in scene.objects if o.type == 'MESH' and any(m.type == 'ARMATURE' and m.object == arm for m in o.modifiers)]
    tol = float(rig['size']) * 1e-4 + 1e-5
    record = {'blender': bpy.app.version_string, 'result': name, 'fps': float(scene_fps), 'frames': len(reference), 'seconds': float((end-start)/fps),
              'bone_count': len(names), 'hierarchy_matches': True, 'skinned_mesh_objects': len(meshes), 'sampled_keypoints': len(kps),
              'frame_range': [float(start),float(end)], 'rest_head_max_world_units': rest_head_err,
              'landmark_max_world_units':float(e.max()), 'landmark_p90_world_units':float(np.percentile(e,90)), 'tolerance_world_units':tol,
              'passed': bool(len(meshes) and np.isfinite(e).all() and max(rest_head_err, e.max()) < tol)}
    with report_path.open('x', encoding='utf-8') as f: json.dump(record, f, indent=2, allow_nan=False)
    print(json.dumps(record))
    if not record['passed']: raise ValueError('FBX readback outside tolerance')


if __name__ == '__main__':
    main()
