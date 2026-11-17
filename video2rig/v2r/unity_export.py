"""Validation/math for same-source FBX animation export (no Blender dependency).

Making a model upright is an object-space rotation U, not a change to bone rest
axes. Keep the original rest hierarchy and the solved local channels: the source
world trajectory is U^-1 times the production world trajectory, including root
translation. Do not undo facing: facing chooses cameras, not an object rotation.
"""
import numpy as np


def validate_source_rig(rig, source_world, source_bones, up_rotation, atol=1e-5):
    """Fail closed if the current FBX no longer describes the prepared skeleton.

    source_bones maps names to {parent: name|None, rest: 4x4} in armature space.
    """
    bones = rig['bones']
    for value in (source_world, up_rotation, rig['world_matrix'],
                  *(b['rest'] for b in bones), *(b['rest'] for b in source_bones.values())):
        m = np.asarray(value, dtype=float)
        if (m.shape != (4, 4) or not np.isfinite(m).all()
                or abs(np.linalg.det(m[:3, :3])) < 1e-12
                or not np.allclose(m[3], [0, 0, 0, 1], atol=atol)):
            raise ValueError('INVALID_SOURCE_MATRIX: expected finite invertible affine transform')
    if set(source_bones) != {b['name'] for b in bones}:
        raise ValueError('SOURCE_RIG_MISMATCH: bone names/count changed; prepare the original FBX again')
    for b in bones:
        actual = source_bones[b['name']]
        parent = bones[b['parent']]['name'] if b['parent'] >= 0 else None
        if actual['parent'] != parent or not np.allclose(actual['rest'], b['rest'], atol=atol, rtol=1e-6):
            raise ValueError('SOURCE_RIG_MISMATCH: rest/hierarchy changed: ' + b['name'])
    expected = np.asarray(up_rotation) @ np.asarray(source_world)
    if not np.allclose(expected, rig['world_matrix'], atol=atol, rtol=1e-6):
        raise ValueError('SOURCE_WORLD_MISMATCH: source transform differs from preparation')


def root_basis(world, rest, global_motion, local_rotation):
    """Root pose basis in the unchanged source bone axes (production W is required)."""
    W, R = np.asarray(world), np.asarray(rest)
    return np.linalg.inv(R) @ np.linalg.inv(W) @ np.asarray(global_motion) @ W @ R @ np.asarray(local_rotation)


def require_rigid_basis(matrix, atol=2e-5):
    """Reject shear/scale instead of silently dropping it during quaternion baking."""
    m = np.asarray(matrix, dtype=float)
    if m.shape != (4, 4) or not np.isfinite(m).all():
        raise ValueError('INVALID_MOTION: non-finite root basis')
    r = m[:3, :3]
    if (not np.allclose(r.T @ r, np.eye(3), atol=atol, rtol=0)
            or abs(np.linalg.det(r) - 1) > atol
            or not np.allclose(m[3], [0, 0, 0, 1], atol=atol, rtol=0)):
        raise ValueError('NON_RIGID_ROOT: source scale/shear cannot be represented losslessly as rotation; normalize source rig first')
    return m
