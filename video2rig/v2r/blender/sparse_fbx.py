# Shared sparse FBX curve writer (Blender 4.0 exporter internals).
from contextlib import contextmanager


@contextmanager
def sparse_fbx_patch(key_frames, interp):
    """Blender's FBX exporter always samples every frame (bake) and its 'simplify' only drops samples whose value
    barely changes, so a plain export still has one key per frame per bone (verified in 3ds Max 2026: 193 keys).
    Patch it so that ONLY our keyframe frames are written, and so the FBX key interpolation flag says cubic
    (auto tangents, smooth in Max/Maya/Unity) or linear instead of Blender's fixed linear flag."""
    import io_scene_fbx.fbx_utils as fu
    import io_scene_fbx.export_fbx_bin as fb
    keep = sorted(key_frames)

    def simplify(self, fac, step, force_keep=False):
        if self._frame_times_array is None:
            return
        # Sample i is scene frame frame_start + i (bake step 1) = video frame i.
        mask = self._frame_write_mask_array
        mask[:] = False
        idx = [i for i in keep if i < mask.shape[1]]
        mask[:, idx] = True

    original_simplify = fu.AnimationCurveNodeWrapper.simplify
    # FbxAnimCurveDef: interpolation constant 0x2 / linear 0x4 / cubic 0x8; tangent auto 0x100,
    # generic time-independent 0x2000 + clamp progressive 0x4000.
    flags = (0x8 if interp == 'BEZIER' else 0x4) | 0x100 | 0x2000 | 0x4000
    orig = fb.elem_data_single_int32_array

    def int32_array(elem, name, value):
        if name == b'KeyAttrFlags':
            value = (flags,)
        return orig(elem, name, value)

    # The exporter modules live for the entire Blender process. A permanent
    # patch silently sparsifies later full exports and stacks flag wrappers.
    fu.AnimationCurveNodeWrapper.simplify = simplify
    fb.elem_data_single_int32_array = int32_array
    try:
        yield
    finally:
        fu.AnimationCurveNodeWrapper.simplify = original_simplify
        fb.elem_data_single_int32_array = orig
