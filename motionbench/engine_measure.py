"""Numerical and semantic measurements for the MotionBench kinematic audit (NumPy only)."""
from __future__ import annotations

import re
import numpy as np

ROLE_KEYS = ('root', 'pelvis', 'head', 'spine', 'leftFoot', 'rightFoot', 'leftToe', 'rightToe',
             'leftHand', 'rightHand', 'leftKnee', 'rightKnee')


def norm(x):
    return np.linalg.norm(x, axis=-1)


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def runs(mask):
    """Yield inclusive (start, end) intervals."""
    edges = np.diff(np.r_[False, mask, False].astype(np.int8))
    return zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1)


def centered_filter(x, width):
    """Short, edge-padded triangular low-pass, preserving shape/time. Not used for jump seams."""
    width = int(width)
    if width <= 0 or len(x) < 3:
        return x.copy()
    width = min(width, (len(x) - 1) // 2, 24)
    offsets = np.arange(-width, width + 1)
    weights = (width + 1 - np.abs(offsets)).astype(float)
    padded = np.pad(x, [(width, width)] + [(0, 0)] * (x.ndim - 1), mode='edge')
    return sum(w * padded[i:i + len(x)] for i, w in enumerate(weights / weights.sum()))


def velocity(x, fps):
    return np.gradient(x, axis=0) * fps if len(x) > 1 else np.zeros_like(x)


def vertical_accel(y, fps):
    """Least-squares acceleration over ~0.14 s; never differentiate replicated endpoints."""
    radius = max(2, int(round(.07 * fps)))
    out = np.full(len(y), np.nan)
    if len(y) <= 2 * radius:
        return out
    dt = np.arange(-radius, radius + 1) / fps
    kernel = np.linalg.pinv(np.column_stack((np.ones(len(dt)), dt, .5 * dt**2)))[2]
    out[radius:-radius] = np.correlate(y, kernel, mode='valid')
    return out


def quat_angle(q, r):
    """Shortest orientation distance, radians. q and -q are the same local frame."""
    q = q / np.maximum(norm(q)[..., None], 1e-12)
    r = r / np.maximum(norm(r)[..., None], 1e-12)
    # Chord form retains small angles better than acos(dot).
    return 4 * np.arcsin(np.clip(np.minimum(norm(q - r), norm(q + r)) * .5, 0, 1))


def duration_width(seconds, fps, minimum=1):
    return max(minimum, int(np.ceil(seconds * fps - 1e-9)))


def remove_short(mask, n):
    clean = mask.copy()
    for a, b in runs(mask):
        if b - a + 1 < n:
            clean[a:b + 1] = False
    return clean


def ancestors(j, parents):
    seen = set()
    while j is not None and j >= 0 and j not in seen:
        seen.add(j)
        j = int(parents[j])
        if j >= 0 and j not in seen:
            yield j


def _parts(name):
    leaf = re.split(r'[|:/\\]', str(name))[-1]
    words = re.sub(r'([a-z0-9])([A-Z])', r'\1 \2', leaf).lower()
    tokens = re.findall('[a-z]+|[0-9]+', words)
    compact = ''.join(tokens)
    compact = re.sub(r'^(?:mixamorig[0-9]*|bip(?:ed)?[0-9]*|armature|jnt)', '', compact)
    tokens = [s for s in tokens if s not in ('mixamorig', 'bip', 'biped', 'armature', 'jnt') and not s.isdigit()]
    side = None
    for s1, s2 in (('left', 'l'), ('right', 'r')):
        if (s1 in compact or s2 in tokens or re.match(s2 + r'(?:foot|toe|ankle|hand|wrist|shin|knee|calf|leg|paw|hoof|front|hind|fore|rear|back)', compact)):
            if side is not None:
                return None, '', tokens
            side = s1
            compact = compact.replace(s1, '')
            if s2 in tokens or (compact.startswith(s2) and s1 not in ''.join(tokens)):
                if compact.startswith(s2):
                    compact = compact[1:]
                elif compact.endswith(s2):
                    compact = compact[:-1]
    # Common quadruped suffixes/prefixes: paw.FL, FR_hoof, foot_LF, RR_foot.
    if side is None:
        abbrev = {'fl': ('left','front'), 'lf': ('left','front'), 'fr': ('right','front'), 'rf': ('right','front'),
                  'hl': ('left','hind'), 'lh': ('left','hind'), 'hr': ('right','hind'), 'rh': ('right','hind'),
                  'rl': ('left','rear'), 'rr': ('right','rear'), 'bl': ('left','back'), 'br': ('right','back')}
        for token in tokens:
            if token in abbrev:
                body = compact.removeprefix(token) if compact.startswith(token) else compact.removesuffix(token)
                if body in ('foot', 'paw', 'hoof', 'toe', 'leg'):
                    side, pair = abbrev[token]
                    compact = pair + body
                    break
    return side, compact, tokens


_SEMANTICS = {
    'pelvis': {'hips': 4, 'pelvis': 4, 'hip': 3, 'hipjoint': 2},
    'root': {'root': 5, 'rootmotion': 5, 'master': 3, 'reference': 2, '': 1},
    'head': {'head': 5, 'skull': 4},
    'spine': {'chest': 7, 'upperchest': 6, 'spine2': 5, 'spine02': 5, 'spine3': 5, 'spine03': 5,
              'spine1': 4, 'spine01': 4, 'spine': 3, 'torso': 4, 'back': 2},
    'Foot': {'foot': 6, 'ankle': 5, 'anklejoint': 5, 'footjoint': 5, 'hindpaw': 5, 'rearfoot': 5,
             'hindfoot': 5, 'hindhoof': 5, 'rearpaw': 5, 'backpaw': 5, 'backfoot': 5, 'rearhoof': 5},
    'Toe': {'toebase': 6, 'toe0': 5, 'toe': 5, 'ball': 5, 'toes': 5, 'toe1': 3, 'toe01': 3,
            'hindtoe': 5, 'reartoe': 5, 'backtoe': 5},
    'Hand': {'hand': 6, 'wrist': 5, 'handjoint': 5, 'frontpaw': 5, 'frontfoot': 5, 'forefoot': 5,
             'forepaw': 5, 'fronthoof': 5, 'forehoof': 5},
    'Knee': {'knee': 6, 'shin': 5, 'calf': 5, 'lowerleg': 5, 'leg': 4, 'hindknee': 5, 'rearknee': 5},
}
_QUAD_NAMES = re.compile(r'(?:fore|hind|front|rear|back)(?:foot|hoof|paw|leg|toe)|(?:foot|hoof|paw)(?:fore|hind|front|rear)')


def detect_roles(names, parents, supplied):
    issues = []
    parsed = [_parts(n) for n in names]
    quad_names = {i for i, (_, stem, _) in enumerate(parsed) if _QUAD_NAMES.search(stem)}
    quad = len(quad_names) >= 2
    candidates = {key: [] for key in ROLE_KEYS}
    for j, (side, stem, _) in enumerate(parsed):
        if side is None:
            for key in ('root', 'pelvis', 'spine', 'head'):
                strength = _SEMANTICS[key].get(stem, 0)
                if strength and (key != 'root' or strength > 1 or parents[j] < 0):
                    candidates[key].append((strength, j))
        else:
            if quad:
                for prefix, role in (('front', 'Hand'), ('fore', 'Hand'), ('rear', 'Foot'), ('hind', 'Foot'), ('back', 'Foot')):
                    if stem in {word + prefix for word in ('foot', 'paw', 'hoof')}:
                        candidates[side + role].append((5, j))
            for role in ('Foot', 'Toe', 'Hand', 'Knee'):
                if stem in _SEMANTICS[role]:
                    candidates[side + role].append((_SEMANTICS[role][stem], j))
    found = {}
    explicit = supplied or {}
    ambiguous = set()
    for role, opts in candidates.items():
        if role in explicit and isinstance(explicit[role], (int, np.integer)) and not isinstance(explicit[role], (bool, np.bool_)) and 0 <= explicit[role] < len(names):
            found[role] = int(explicit[role])
        elif opts:
            best = [j for v, j in opts if v == max(s for s, _ in opts)]
            if len(set(best)) == 1:
                found[role] = best[0]
            else:
                ambiguous.add(role)
    roots = np.flatnonzero(parents < 0)
    if 'root' not in found and len(roots) == 1:
        found['root'] = int(roots[0])
    # Never count one tracked point as two independent limbs.
    for suffix in ('Foot', 'Toe', 'Hand', 'Knee'):
        l, r = 'left' + suffix, 'right' + suffix
        if l in found and r in found and found[l] == found[r]:
            del found[l], found[r]
            ambiguous.update((l, r))
    # A name alone cannot attach an IK control in another tree to the actor's leg.
    if 'pelvis' in found:
        pelvis = found['pelvis']
        skeleton_root = list(ancestors(pelvis, parents))[-1:] or [pelvis]
        for k, j in list(found.items()):
            root = list(ancestors(j, parents))[-1:] or [j]
            if root != skeleton_root:
                del found[k]
                ambiguous.add(k)
    for side in ('left','right'):
        ankle, toe, knee = (found.get(side+k) for k in ('Foot','Toe','Knee'))
        # Toes can be siblings on control rigs, so keep contact labels there. A knee used
        # for a body-mass model, however, must actually belong above the ankle/toe.
        distal = ankle if ankle is not None else toe
        if knee is not None and distal is not None and knee not in ancestors(distal, parents):
            del found[side+'Knee']
            ambiguous.add(side+'Knee')
    if ambiguous:
        issues.append('角色候选不唯一、重复或层级不相容；未使用角色：' + '、'.join(sorted(ambiguous)))
    articulated = ('pelvis' in found and 'head' in found and all(side + 'Foot' in found or side + 'Toe' in found for side in ('left', 'right')))
    rig = 'quadruped' if quad else ('humanoid' if articulated else 'unknown')
    if rig == 'humanoid':
        raw = ' '.join(names).lower()
        if 'mixamorig' in raw:
            rig = 'Mixamo'
        elif re.search(r'\bbip(?:ed)?[0-9]*\s', raw):
            rig = 'Biped'
        elif any(stem == 'upleg' for _, stem, _ in parsed) or ('hips' in raw and 'chest' in raw):
            rig = 'BVH/humanoid'
    if rig != 'quadruped' and any(re.search(r'(?:tail(?:base|[0-9]+)?|paw|hoof|muzzle|hock)$', stem) for _,stem,_ in parsed):
        rig = 'ambiguous-support'
        issues.append('尾/爪/蹄等命名但四足对应不明；不按人形质量比例或双足腾空假设评分。')
    return found, rig, issues


def possible_other_support(pos, roles, rig, scale):
    """A horizontal trunk plus both wrists at foot height is NOT proof of four-legged anatomy.
    It IS reason to abstain from a two-foot mass/support model (e.g. a crawl or push-up).
    """
    if rig in ('quadruped', 'unknown', 'ambiguous-support') or not all(k in roles for k in ('head','pelvis','leftHand','rightHand')):
        return False
    feet = [roles.get(s+'Toe',roles.get(s+'Foot')) for s in ('left','right')]
    if None in feet:
        return False
    f_y = np.min(pos[:,feet,1], axis=1)
    hands_y = np.max(pos[:,[roles['leftHand'],roles['rightHand']],1], axis=1)
    trunk = pos[:,roles['head']]-pos[:,roles['pelvis']]
    confusing = (hands_y < f_y+.20*scale) & (np.abs(trunk[:,1]) < .55*norm(trunk))
    return np.mean(confusing) >= .60


def skeleton_measure(pos, parents):
    first = pos[0]
    extent = np.ptp(first, axis=0)
    # A world-axis facing change must not change the scale; the primary measure is standing Y span.
    raw = max(float(extent[1]), .6 * float(norm(extent)))
    scale = raw if raw > .03 else 1.  # For a single marker, use the metre, not an invented body height.
    child = np.flatnonzero(parents >= 0)
    lengths = norm(pos[:, child] - pos[:, parents[child]]) if len(child) else np.empty((len(pos), 0))
    med = np.median(lengths, axis=0)
    # Zero-length twist/helper bones are legal. Include a transiently collapsed normally long link.
    useful = med > max(.002, .008 * scale)
    return scale, child[useful], lengths[:, useful], med[useful]


def center_of_mass(pos, roles, rig):
    """Segment midpoint model: HAT 50+8%, arms 2x5%, thighs 2x10%, shank+foot 2x6%."""
    if rig not in ('quadruped','ambiguous-support','unknown') and all(k in roles for k in ('pelvis', 'head', 'leftKnee', 'rightKnee')) and all(s + 'Foot' in roles or s + 'Toe' in roles for s in ('left', 'right')):
        pelvis, head = pos[:, roles['pelvis']], pos[:, roles['head']]
        trunk_top = pos[:, roles['spine']] if 'spine' in roles else pelvis * .3 + head * .7
        trunk = .52 * pelvis + .48 * trunk_top
        cm = .50 * trunk + .08 * head
        for side in ('left', 'right'):
            knee = pos[:, roles[side + 'Knee']]
            foot = pos[:, roles.get(side + 'Foot', roles.get(side + 'Toe'))]
            hand = pos[:, roles[side + 'Hand']] if side + 'Hand' in roles else trunk_top
            cm += .05 * (.45 * trunk_top + .55 * hand) + .10 * (.57 * pelvis + .43 * knee) + .06 * (.48 * knee + .52 * foot)
        return cm, 'segment-weighted', True
    if rig == 'quadruped' and 'pelvis' in roles and 'spine' in roles:
        return .42 * pos[:, roles['pelvis']] + .58 * pos[:, roles['spine']], 'quadruped-trunk-midpoint', True
    if 'pelvis' in roles:
        return pos[:, roles['pelvis']].copy(), 'pelvis-only (overlay)', False
    return np.median(pos, axis=1), 'joint-median (overlay)', False


def legacy_foot_tracks(pos, roles, rig, fps, scale, explicit_floor):
    """Frozen v1.0 near-floor baseline, for comparison only (never a v1.1 support mask)."""
    groups = {}
    for side in ('left', 'right'):
        keys = [k for k in (side + 'Foot', side + 'Toe') if k in roles]
        if keys:
            groups[side] = keys
        if rig == 'quadruped' and side + 'Hand' in roles:
            groups[side + 'Front'] = [side + 'Hand']
    q = {k: float(np.percentile(pos[:, roles[k], 1], 5)) for keys in groups.values() for k in keys}
    floor = float(explicit_floor) if explicit_floor is not None else (min(q.values()) if q else float(np.min(pos[:, :, 1])))
    floor_source = 'provided' if explicit_floor is not None else ('foot-p05' if q else 'display-only')
    n = len(pos)
    enter = max(.012, .026 * scale)
    leave = 1.6 * enter
    vlim = max(.12, .30 * scale)
    tracks = {}
    for side, keys in groups.items():
        proxies = []
        for key in keys:
            j = roles[key]
            # Calibrate plausible marker-to-sole offset only. A floating origin 0.5 m high must not become a sole.
            max_offset = (.026 if key.endswith('Toe') else .072) * scale
            offset = np.clip(q[key] - floor, 0., max_offset)
            y = pos[:, j, 1] - offset
            dy = velocity(centered_filter(y, max(0, round(.025 * fps))), fps)
            proxies.append((j, y, dy))
        height = np.min([y - floor for _, y, _ in proxies], axis=0)
        # One anchor per stance, not whichever is slowest each frame. Prefer the distal toe at equal coverage.
        near = np.array([(np.abs(y - floor) <= enter) & (np.abs(dy) < vlim) for _, y, dy in proxies])
        loose = np.array([(np.abs(y - floor) <= leave) & (np.abs(dy) < 1.45 * vlim) for _, y, dy in proxies])
        support = np.zeros(n, bool)
        for a, b in runs(loose.any(axis=0)):
            hits = np.flatnonzero(near[:, a:b + 1].any(axis=0))
            if len(hits):
                support[a + hits[0]:b + 1] = True
        support = remove_short(support, duration_width(.045, fps, 2))
        speed = np.full(n, np.nan)
        drift = np.full(n, np.nan)
        anchors = np.full(n, -1, int)
        for a, b in runs(support):
            i = max(range(len(keys)), key=lambda z: (int(near[z, a:b + 1].sum()), int(keys[z].endswith('Toe'))))
            j = proxies[i][0]
            xy = pos[a:b + 1, j][:, (0, 2)]
            # Do not contaminate stance speed with the swing immediately before/after it.
            v = norm(np.diff(xy, axis=0)) * fps
            speed[a:b + 1] = np.r_[v[0], v] if len(v) else 0.
            drift[a:b + 1] = norm(xy - xy[0])
            anchors[a:b + 1] = j
        tracks[side] = dict(support=support, height=height, speed=speed, drift=drift, anchors=anchors)
    return tracks, floor, floor_source, enter


def reference_order(names, parents, pos, ref, fps, scale):
    """Synchronized same rig only, allowing permutation but no alignment, warping, or retargeting."""
    if not ref:
        return None, '未提供配对参考。'
    try:
        rn = list(ref['names'])
        rpos = np.asarray(ref['positions'], float)
        rp = np.asarray(ref['parents'], int)
        rfps = float(ref['fps'])
        if len(rn) != len(names) or set(rn) != set(names) or len(set(rn)) != len(rn):
            return None, '参考骨架须与目标具有相同且唯一的关节名；未重定向。'
        order_map = {name: i for i, name in enumerate(rn)}
        order = [order_map[n] for n in names]
        if rpos.shape != pos.shape or not np.isclose(fps, rfps, rtol=1e-5, atol=1e-6):
            return None, '参考时基不一致：必须具有相同帧数与采样率、共同 t=0；未重采样。'
        if not np.isfinite(rpos).all() or rp.shape != parents.shape or np.any(rp < -1) or np.any(rp >= len(names)):
            return None, '参考包含无效父索引或非有限位置。'
        if any((None if parents[i] < 0 else names[parents[i]]) != (None if rp[k] < 0 else rn[rp[k]]) for i, k in enumerate(order)):
            return None, '参考父子拓扑不同；未重定向。'
        aligned = rpos[:, order]
        child = np.flatnonzero(parents >= 0)
        if len(child):
            a = np.median(norm(pos[:, child] - pos[:, parents[child]]), axis=0)
            b = np.median(norm(aligned[:, child] - aligned[:, parents[child]]), axis=0)
            if np.any(np.abs(a - b) > .008 * scale + .08 * np.maximum(a, b)):
                return None, '参考骨长/比例不兼容（8% 骨长 + 0.8% 尺度容差）；不同绑定或单位不比较。'
        return order, ''
    except (KeyError, TypeError, ValueError, IndexError, OverflowError):
        return None, '参考采样数据不完整，无法作同步比较。'
