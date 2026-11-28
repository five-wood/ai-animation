"""Fixed cached Latin dance A/B against reader observations (not ground truth).

    work/.venv-soft-limits/Scripts/python -B video2rig/tools/benchmark_adaptive_clip.py --check-inputs
    work/.venv-soft-limits/Scripts/python -B video2rig/tools/benchmark_adaptive_clip.py
"""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'video2rig'))
from v2r.geom import Skeleton, euler_xyz_np
from v2r.solve_temporal import fit_temporal

CACHE = ROOT / 'work/maxkeys/m11101_tex_ladingwu'
OUT = ROOT / 'work/adaptive_clip_rig_ranges'
# Pin the complete, independently audited inputs, not another fit's outputs.
INPUT_SHA256 = {
    'rig': '5afa3b494e3e5887bea3343eee97abf68deb8b9fccc4638287aa903ae73de684',
    'studio': '5aee7a751d25aac7714c80dfd4b1e9c3c073858bd588d3b99138ccc22963879c',
    'observations': 'bae379fa23744c2d44b8e951c01da1ba631b589c4914b91c7ea95f55aca9fcf8',
    'initial': '34a57197122026ab76fd5f90a37426c1af6f6c53b510ce5d63492bd40f89118c',
}
RGB24_SHA256 = {
    '143': '2a0d82a59b3333009dc2d4fde9e04a89068156744d7b1eb9dc54809a9000c2d0',
    '155': '91222b569e62f0cb10c4b6ba900126fef2599a922bbf7e7c527eceac19cc2a65',
}
FRAMES = np.arange(140, 164)
REVIEW = (143, 155)
VIEWS = ('front', 'side')
ARM_LABELS = ('shoulder', 'elbow', 'wrist')
CHAIN = ('Bip001 R UpperArm', 'Bip001 R Forearm', 'Bip001 R Hand')
ROTATIONS = ('Bip001 R Clavicle', 'Bip001 R Forearm')
FIT = dict(device='cpu', iters=240, matrix_trust=True, robust_pos=.003, robust_rot=.02,
           soft_limits=None, depth_mode='numeric', verbose=False)


def test_metrics():
    # The raw residual has a different view axis from conf_fit. Require all four
    # E/W readings, including edge equality; unrelated joints must not veto the frame.
    w = np.ones((5, 2, 4)); ray = np.zeros((5, 4, 2))
    w[0, 0, 2] = .499; ray[1, 3, 1] = 5.001
    ray[2, 0, 0] = 100; w[2, 1, 1] = 0
    w[3, 1, 3] = .5; ray[3, 2, 0] = 5
    ray[4, 2, 0] = np.nan
    np.testing.assert_array_equal(reliable_frames(w, ray, [2, 3]), [False, False, True, True, False])
    # Rotation change is in SO(3), not Euclidean differences of Euler branches.
    a = np.deg2rad([[0., 0., 179.], [80., 0., 0.]])
    b = np.deg2rad([[0., 0., -179.], [80., 0., 0.]])
    np.testing.assert_allclose(local_distance_deg(euler_xyz_np(a), euler_xyz_np(b)), [2., 0.], atol=2e-6)


def checked_images(c, cache, video):
    """Reconstruct the source-image map from the reading and the production video splitter."""
    from review_right_arm_frames import decode, fits_reader_space, reference_frame

    if c['fps'] != 24 or any('joint_cone' in b for b in c['rig']['bones']):
        raise ValueError('Expected the 24 fps original Euler cache')
    if tuple(cam['name'] for cam in c['studio']['cams']) != VIEWS:
        raise ValueError('Unexpected view order')
    np.testing.assert_array_equal(FRAMES[c['good']], [140, 141, 142, 143, 144, 145, 146, 147, 156])
    summary = json.loads((cache / 'summary.json').read_text(encoding='utf-8'))
    if (summary['frames'], summary['fps'], summary['split_x'], summary['swap']) != (193, 24, 640, False):
        raise ValueError('Unexpected source timing or panel split')
    frames, boxes, source = decode(video, REVIEW, summary, c['studio'])
    if source['rgb24_sha256'] != RGB24_SHA256:
        raise ValueError('Decoded reference frames differ from the audited RGB pixels')
    mirrors = [c['rig']['keypoints'][j]['mirror'] for j in c['chain']]
    with np.load(cache / 'reading.npz', allow_pickle=False) as rd:
        cal, _ = fits_reader_space(rd, c['chain'], mirrors)
        ref, _ = reference_frame(rd, FRAMES, c['chain'])
    if ref != REVIEW[0]:
        raise ValueError(f'Unexpected two-view reference frame: {ref}')
    return frames, boxes, source, cal


def reliable_frames(weights, ray, ew):
    w, r = weights[:, :, ew], ray[:, ew, :]
    return ((np.isfinite(w) & (w >= .5)).all(axis=(1, 2)) &
            (np.isfinite(r) & (r >= 0) & (r <= 5)).all(axis=(1, 2)))


def local_distance_deg(a, b):
    tr = np.einsum('...ij,...ij->...', a, b)
    return np.rad2deg(np.arccos(np.clip((tr - 1) * .5, -1, 1)))


def stats(values):
    if not values.size or not np.isfinite(values).all():
        raise ValueError('Cannot summarise nonfinite / empty residuals')
    return dict(n=int(values.size), median_px=float(np.median(values)), p90_px=float(np.percentile(values, 90)))


def aggregates(err, ew, good):
    arm = err[:, :, ew]
    return {k: stats(a) for k, a in [('all', err), ('elbow_wrist', arm), ('reliable_elbow_wrist', arm[good]),
                                     ('other_elbow_wrist', arm[~good])]}


def load_clip(cache):
    paths = {'rig': cache/'rig.json', 'studio': cache/'studio.json',
             'observations': cache/'reading.npz', 'initial': cache/'motion_temporal.npz'}
    hashes = {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in paths.items()}
    mismatched = [k for k, digest in hashes.items() if digest != INPUT_SHA256[k]]
    if mismatched:
        raise ValueError(f'Not the audited fixed cache; SHA-256 mismatch for: {", ".join(mismatched)}')
    c = {k: json.loads(paths[k].read_text(encoding='utf-8')) for k in ('rig', 'studio')}
    c.update(sha256=hashes, cache=cache.as_posix())
    with np.load(paths['observations'], allow_pickle=False) as r, np.load(paths['initial'], allow_pickle=False) as m:
        if len(m['eul']) != len(r['uv']) or FRAMES.max() >= len(r['uv']):
            raise ValueError('Inconsistent cache length')
        # Both cases use these exact samples. No interpolation or reading pass.
        for key, src in [('uv', 'uv'), ('weights', 'conf_fit'), ('X3', 'X_fit'), ('depth', 'depth'), ('ray', 'res')]:
            c[key] = r[src][FRAMES]
        c['fps'] = float(m['fps']); c['initial'] = {k: m[k][FRAMES] for k in ('G', 'eul')}
    names = [p['name'] for p in c['rig']['keypoints']]
    c['chain'] = [names.index(name) for name in CHAIN]
    c['good'] = reliable_frames(c['weights'], c['ray'], c['chain'][1:])
    return c


def observations(c):
    return {str(f): {view: {k: {'conf_fit': float(c['weights'][f-FRAMES[0], v, j]),
                                 'ray_residual_px': float(c['ray'][f-FRAMES[0], j, v])}
                             for k, j in zip(ARM_LABELS, c['chain'])} for v, view in enumerate(VIEWS)} for f in REVIEW}


def solve(c, enabled):
    sk = Skeleton(c['rig'])
    torch.manual_seed(0)
    # Give each call its own copies so there is no mutable state shared between the runs.
    s = fit_temporal(deepcopy(c['rig']), deepcopy(c['studio']), c['uv'].copy(), c['weights'].copy(),
                     c['X3'].copy(), c['fps'], depth=c['depth'].copy(), initial=deepcopy(c['initial']),
                     adaptive_evidence=enabled, **FIT)
    info = s['solver_info']; ae = info['adaptive_evidence']
    if not isinstance(ae, dict) or ae.get('enabled') is not enabled:
        raise RuntimeError('Expected adaptive_evidence summary with matching enabled flag')
    eul = s['eul'].astype(float); limits = sk.limits[sk.active]
    if not (np.isfinite(eul).all() and (eul >= limits[..., 0]-2e-6).all() and (eul <= limits[..., 1]+2e-6).all()):
        raise RuntimeError('Fit exceeded original hard Euler limits')
    err = np.linalg.norm(s['proj'] - c['uv'], axis=-1)
    sh, _, wrist = c['chain']; good = c['good']
    height = (s['kp'][:, wrist, 2] - s['kp'][:, sh, 2]) / sk.size * 100
    result = {'aggregates': aggregates(err, c['chain'][1:], good),
              'per_view': {v: {k: {'all': stats(err[:, i, j]), 'reliable': stats(err[good, i, j]),
                                    'review_px': {str(f): float(err[f - FRAMES[0], i, j]) for f in REVIEW}}
                                 for k, j in zip(ARM_LABELS, c['chain'])} for i, v in enumerate(VIEWS)},
              'peak_relative_wrist_z_pct_size': float(height.max()), 'peak_frame': int(FRAMES[height.argmax()]),
              'adaptive_evidence': ae, 'occlusion_fallback': info.get('occlusion_fallback'),
              'final_objective_terms': info['terms']}
    arrays = {'proj': s['proj'], 'G': s['G'], 'eul': s['eul'], 'kp': s['kp'], 'relative_wrist_z_pct': height}
    return result, arrays


def trace_arm_gates(c, summary):
    """Replay fixed pre-fit gates (not another fit) for exact frame/segment attribution."""
    from v2r.adaptive_evidence import AdaptiveEvidence
    from v2r.occlusion import OcclusionFallback
    uv, w, X = (c[key].astype(float) for key in ('uv', 'weights', 'X3'))
    fallback = OcclusionFallback(Skeleton(c['rig']), c['studio'], uv, w, c['fps'])
    uv, w, X, _ = fallback.inputs(uv, w, X, None)
    e = AdaptiveEvidence(c['rig'], c['studio'], uv, w, X, c['fps'], 'cpu')
    if e.summary != summary:
        raise RuntimeError('Replayed gates do not reproduce the solver-reported counts')
    trace = {}
    if e.active:
        for k, label in enumerate(('shoulder_to_elbow', 'elbow_to_wrist')):
            a, b = c['chain'][k:k+2]
            idx = np.flatnonzero((e.s.numpy() == a) & (e.d.numpy() == b))
            if len(idx) != 1:
                raise ValueError(f'Expected exactly one rigid edge {a}->{b}')
            j = idx[0]; direction = e.dir_w[:, :, j].numpy(); bridge = e.bridge_w[:, j].numpy()
            single = e.single[:, j].numpy()
            trace[label] = {'single_view_frames': FRAMES[single].tolist(),
                            'direction_substitution_frames': FRAMES[direction.max(1) > 0].tolist(),
                            'short_depth_bridge_frames': FRAMES[(bridge > 0) & single].tolist(),
                            'short_direction_bridge_frames': FRAMES[(bridge > 0) & ~single].tolist(),
                            'review': {}}
            for f in REVIEW:
                i = f - FRAMES[0]
                trace[label]['review'][str(f)] = {
                    'both_views_abstained': bool(fallback.missing[i, b]),
                    'single_view': bool(single[i]), 'bridge_weight': float(bridge[i]),
                    'tri_weight_multiplier': float(e.tri_mix[i, b]),
                    'numeric_depth_weight_multiplier': float(e.depth_mix[i, b]),
                    'view_pos_multipliers': e.pos_mix[i, :, b].tolist(), 'view_dir_weights': direction[i].tolist()}
    return trace


def implementation_sha256():
    return {n: hashlib.sha256((ROOT/'video2rig/v2r'/n).read_bytes()).hexdigest()
            for n in ('adaptive_evidence.py', 'solve_temporal.py', 'occlusion.py')}


def benchmark(c):
    stamps = implementation_sha256()
    result = {'schema': 'v2r.benchmark.adaptive-clip/2', 'source': 'ladingwu.mp4 (0-based presentation frames)',
              'cache': c['cache'], 'inputs_sha256': c['sha256'], 'review_rgb24_sha256': RGB24_SHA256,
              'frames': FRAMES.tolist(), 'fps': c['fps'], 'method': {**FIT, 'warm': 'same cached G/eul; no warm solve',
                  'lbfgs_max_iters': 70, 'seed_each_call': 0, 'torch_threads': 1, 'joint_domain': 'original hard Euler',
                  'only_changed_arg': 'adaptive_evidence'}, 'software': {'torch': str(torch.__version__), 'numpy': np.__version__},
              'residuals': 'unweighted L2 in studio panel pixels vs post-swap cached reader; both views pooled',
              'peak_metric': 'world wrist Z minus ipsilateral shoulder Z, percent rig size; max in the local window',
              'selection': 'same pre-solve frame mask: right E/W in BOTH views conf_fit >= 0.5 and 0 <= res <= 5 px',
              'reliable_frames': FRAMES[c['good']].tolist(), 'observations': observations(c), 'cases': {},
              'caveat': 'No 3D ground truth. Reader fit, apex and local changes are diagnostic, not anatomical accuracy.'}
    arrays = {'frames': FRAMES, 'chain': c['chain'], 'uv': c['uv'], 'weights': c['weights'], 'ray': c['ray'],
              'reliable_mask': c['good']}
    for key, enabled in [('off', False), ('on', True)]:
        metrics, a = solve(c, enabled)
        result['cases'][key] = metrics
        arrays.update({k+'_'+key: v for k, v in a.items()})
        print(f'{key}:', metrics['aggregates'], flush=True)
    result['on_arm_gates'] = trace_arm_gates(c, result['cases']['on']['adaptive_evidence'])
    if stamps != implementation_sha256():
        raise RuntimeError('Solver implementation changed during A/B; rerun on one version')
    result['implementation_sha256'] = stamps
    active = [b['name'] for b in c['rig']['bones'] if b['active']]
    off, on = (euler_xyz_np(arrays['eul_'+k].astype(float)) for k in ('off', 'on'))
    delta = local_distance_deg(off, on)
    result['local_rot_diff_on_vs_off_deg'] = {}
    for name in ROTATIONS:
        series = delta[:, active.index(name)]
        result['local_rot_diff_on_vs_off_deg'][name] = {
            'median': float(np.median(series)), 'max': float(series.max()), 'max_frame': int(FRAMES[series.argmax()]),
            'review': {str(f): float(series[f-FRAMES[0]]) for f in REVIEW}}
    return result, arrays


def comparison_board(c, arrays, images):
    """Same verified decoded frames, pixel map and crop per pair."""
    from PIL import Image, ImageDraw
    from review_right_arm_frames import Typography, image_cell, roi, to_original, OBS, PRED, PAPER, INK, MUTED, ACCENT

    frames, boxes, source, cal = images
    typ = Typography(ROOT)
    im = Image.new('RGB', (1060, 1110), PAPER); d = ImageDraw.Draw(im)
    d.rectangle((0, 0, im.width, 6), fill=ACCENT)
    typ.put(d, (20, 23), '拉丁舞右臂　｜　固定缓存的时序 A/B', 'Latin dance  |  Fixed-cache temporal A/B', 28)
    typ.put(d, (20, 70), '同一原片裁切。金色虚线与圆环：读取器输入；青色实线与菱形：拟合的肩、肘、腕。',
            'Same source crop. Gold dashed rings: solver observations. Cyan diamonds: fitted shoulder, elbow, wrist.', 17, MUTED)
    for n, (f, vi) in enumerate([(f, v) for f in REVIEW for v in range(2)]):
        i = f - FRAMES[0]; view = VIEWS[vi]; y = 113 + n*237
        points = {k: to_original(arrays[arr][i, vi, c['chain']], vi, cal, boxes, source['height'])
                  for k, arr in [('obs', 'uv'), ('off', 'proj_off'), ('on', 'proj_on')]}
        rect = roi(list(points.values()), boxes[vi], source['height'], aspect=500/176)
        purpose = '双视图参照' if f == REVIEW[0] else '遮挡 / 视图冲突'
        view_cn = ['前视', '侧视'][vi]; purpose_en = 'two-view reference' if f == REVIEW[0] else 'occlusion / view conflict'
        typ.put(d, (20, y), f'第 {f} 帧 · {view_cn}　{purpose}', f'F{f}  /  {view}   |   {purpose_en}', 17, INK)
        for col, key in enumerate(('off', 'on')):
            x = 20 + 520*col
            err = np.linalg.norm(arrays['proj_'+key][i, vi, c['chain'][1:]] - arrays['uv'][i, vi, c['chain'][1:]], axis=1)
            typ.put(d, (x, y+27), f'{key.upper()}　肘 / 腕残差 {err[0]:.1f} / {err[1]:.1f} px',
                    f'{key.upper()}   E/W {err[0]:.1f} / {err[1]:.1f} px', 15, ACCENT)
            layers = [(points['obs'], OBS, True, False), (points[key], PRED, False, False)]
            im.paste(image_cell(frames[f], rect, (500, 176), layers, typ), (x, y+50))
    typ.put(d, (20, 1072), '图中更贴近读点，不等同于更接近真实三维姿态。',
            'Fitting the readings more closely is not proof of greater 3D accuracy.', 17, MUTED)
    return im


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check-inputs', action='store_true', help='Verify fixed cache hashes, metrics, reliable subset, decoded RGB and pixel mapping; no fit or output.')
    p.add_argument('--cache', type=Path, default=CACHE, help='audited prepared clip cache')
    p.add_argument('--video', type=Path, default=ROOT/'ladingwu.mp4', help='original clip for source-image checks')
    p.add_argument('--out', type=Path, default=OUT, help='new or empty output directory')
    args = p.parse_args()
    test_metrics()
    c = load_clip(args.cache)
    images = checked_images(c, args.cache, args.video)
    print('Verified cache hashes, decoded RGB, pixel map and reliable subset:', FRAMES[c['good']].tolist(), flush=True)
    if args.check_inputs:
        return
    args.out.mkdir(exist_ok=True, parents=True)
    if any(args.out.iterdir()):
        p.error('choose a new or empty output directory')
    torch.set_num_threads(1)
    result, arrays = benchmark(c)
    comparison_board(c, arrays, images).save(args.out/'real_frames.png')
    np.savez_compressed(args.out/'real_solutions.npz', **arrays)
    (args.out/'real_comparison.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
