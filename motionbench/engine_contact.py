"""MotionBench contact v1.1: separate floor observations, support hypotheses and slip tests.

The vertical band is a search region, never a load label. A measured world point is chosen
from sole geometry/turn evidence BEFORE testing its motion. No minimum-speed anchor or
framewise minimum of ankle/toe speed. Unknown is not flight. NumPy only, Y-up, metres.
"""
from __future__ import annotations

import numpy as np

from .engine_measure import (ancestors, centered_filter, duration_width, legacy_foot_tracks,
                             norm, remove_short, runs, velocity)


SIDES = ('left', 'right')
LABEL = {'left': '左足', 'right': '右足', 'leftFront': '左前足', 'rightFront': '右前足'}
LIMB = {'left': 'leftFoot', 'right': 'rightFoot', 'leftFront': 'leftHand', 'rightFront': 'rightHand'}
FIXED = ('plant', 'pivot')


def _num(x):
    return round(float(x), 6) if x is not None and np.isfinite(x) else None


def _p90(x):
    finite = np.asarray(x)[np.isfinite(x)]
    return float(np.percentile(finite, 90)) if len(finite) else None


def _risk(x, low, high):
    return float(np.clip((x-low)/(high-low), 0., 1.))


def _changes(values):
    """Inclusive runs of equal values (including integer joint ids / str states)."""
    starts = np.r_[0, np.flatnonzero(values[1:] != values[:-1]) + 1]
    return zip(starts, np.r_[starts[1:] - 1, len(values) - 1])


def _envelope(x, radius, maximum=True):
    win = np.lib.stride_tricks.sliding_window_view(np.pad(x, radius, mode='edge'), 2*radius+1)
    return np.max(win, axis=-1) if maximum else np.min(win, axis=-1)


def _travel(x, fps, seconds=.20):
    """Magnitude of a centered excursion (not a choice among feet or anchors)."""
    rad = max(1, round(seconds*fps*.5))
    i = np.arange(len(x))
    return norm(x[np.minimum(i+rad, len(x)-1)] - x[np.maximum(i-rad, 0)])


def _measure(xz, fps):
    """Within ONE physically consistent window only; no derivative across a replant."""
    step = norm(np.diff(xz, axis=0))*fps
    speed = np.r_[step[0], step] if len(step) else np.array([np.nan])
    return speed, norm(xz - xz[0])


def _scale(c, side, foot, toe):
    """Leg arc length from upper-leg origin through knee to ankle, not height incl. hair.

    Walk the actual ancestry to include twist/roll helpers and skip zero-length parents.
    If a leg is not mapped, use a declared lower-confidence geometry fallback.
    """
    p, roles = c.p, c.roles
    distal = foot if foot is not None else toe
    def length(a, b):
        return float(np.median(norm(p[:, a]-p[:, b])))
    foot_len = length(foot, toe) if None not in (foot, toe) else 0.
    leg, source = None, ''
    knee = roles.get(side+'Knee')
    if knee is not None and knee in ancestors(distal, c.parents):
        lower = length(knee, distal)
        # Intermediate roll bones can lie half way up the upper leg; find its
        # proximal origin up to (but not through) the shared pelvis.
        upper = []
        for a in ancestors(knee, c.parents):
            if a in (roles.get('pelvis'), roles.get('root')):
                break
            upper.append(a)
        if lower > 1e-5 and upper:
            leg = length(upper[-1], knee) + lower
            source = 'hip–knee–distal'
    if not leg and 'pelvis' in roles:
        j = roles.get('spine', roles['pelvis']) if side.endswith('Front') else roles['pelvis']
        reach = length(j, distal)
        if reach > 1e-4:
            leg, source = reach, 'trunk–distal reach (proxy)'
    if not leg:
        leg, source = (4.*foot_len, 'foot-length proxy') if foot_len > 1e-5 else (.45*c.h, 'body-scale fallback')
    leg = max(.005, leg)
    # No toe lever means no geometric pivot inference. Use a proxy size ONLY to
    # set search tolerances, never to manufacture a scored toe or a virtual contact.
    size = foot_len if foot_len > .001*leg else .20*leg
    return leg, size, source


def _observations(c, side, old):
    foot = c.roles.get(LIMB[side]); toe = c.roles.get(side+'Toe')
    if toe == foot:
        toe = None  # a point is not a lever arm
    leg, size, source = _scale(c, side, foot, toe)
    band = max(.001, .014*leg+.045*size)
    vz_limit = max(.018, .35*leg+.20*size)
    markers = {'foot': foot, 'toe': toe}
    markers = {k: j for k, j in markers.items() if j is not None}
    ys, strong, loose, offsets = {}, {}, {}, {}
    # A foot origin can lie well above its sole. If a toe exists, calibrate the
    # anatomical ankle–toe offset in *level, low-toe* postures. Do not level each
    # limb to its own P05: that would erase a foot held aloft the entire shot.
    # Use a common low reference across matching left/right markers. Independent
    # per-foot P05 offsets would calibrate away an entire step or held-raised foot.
    peer = side.replace('left','right') if side.startswith('left') else side.replace('right','left')
    def common_low(j, peer_j):
        own = np.percentile(c.p[:, j, 1], 5)
        return min(own, np.percentile(c.p[:, peer_j, 1], 5)) if peer_j is not None else own
    toe_cap = min(.18*size, .055*leg) if toe is not None else 0.
    toe_offset = np.clip(common_low(toe, c.roles.get(peer+'Toe'))-c.floor, 0., toe_cap) if toe is not None else 0.
    for kind, j in markers.items():
        y = c.p[:, j, 1]
        if kind == 'toe':
            offset = toe_offset
        elif toe is not None:
            ytoe = c.p[:, toe, 1]
            low = ytoe <= np.percentile(ytoe, 20)
            # An ankle's correction consists of the *actual* toe correction plus
            # the observed ankle-to-toe height, not an additional full toe cap.
            # In particular both markers elevated on a step must stay elevated.
            cap = min(.86*size, .45*leg, toe_offset+max(0., np.median((y-ytoe)[low]))+.25*band)
            offset = np.clip(np.percentile(y, 5)-c.floor, 0., cap)
        else:
            offset = np.clip(common_low(j, c.roles.get(LIMB[peer]))-c.floor, 0., min(.55*size, .10*leg))
        height = y-c.floor-offset
        vy = np.abs(velocity(centered_filter(height, round(.025*c.fps)), c.fps))
        ys[kind], offsets[kind] = height, float(offset)
        strong[kind] = (np.abs(height) <= band) & (vy < vz_limit)
        loose[kind] = (np.abs(height) <= 1.55*band) & (vy < 1.45*vz_limit)
    height = np.min(list(ys.values()), axis=0)
    near = np.zeros(c.n, bool)
    enter = np.any(list(strong.values()), axis=0)
    for a, b in runs(np.any(list(loose.values()), axis=0)):
        hits = np.flatnonzero(enter[a:b+1])
        if len(hits):
            near[a+hits[0]:b+1] = True
    near = remove_short(near, duration_width(.045, c.fps, 2))
    # The raw trajectory is a named observed marker, not a fastest/slowest-foot
    # selector. Report both markers separately as well for an unmodelled roll.
    repr_joint = foot if foot is not None else toe
    xz = c.p[:, repr_joint][:, (0, 2)]
    raw = {}
    for kind, j in markers.items():
        raw_speed, raw_drift = np.full(c.n, np.nan), np.full(c.n, np.nan)
        for a, b in runs(near):
            raw_speed[a:b+1], raw_drift[a:b+1] = _measure(c.p[a:b+1, j][:, (0, 2)], c.fps)
        raw[kind] = (raw_speed, raw_drift)
    # Separate three propositions: outside the search band; a modest *resolved*
    # lift and return; and unequivocal high clearance. A few mm above the P05 of
    # a noisy/sloping floor do NOT turn a whole low plateau into a leg swing.
    contour = np.zeros(c.n, bool)
    y = centered_filter(height, round(.025*c.fps))
    for a, b in runs(y > max(.0004, .065*band)):
        if a == 0 or b == c.n-1 or (b-a+1)/c.fps > 1.40:
            continue
        trace = y[a-1:b+2]
        rise = np.max(trace)-max(trace[0], trace[-1])
        # A single smooth low excursion travels up and down once, not like
        # sustained hovering/noise with many extrema. Require real displacement
        # relative to leg scale and measurement uncertainty before admitting it.
        if rise > max(.010*leg, 1.12*band) and np.abs(np.diff(trace)).sum() < 2.8*rise:
            contour[a:b+1] = True
    high = remove_short(height > max(2.6*band, .085*leg, .36*size), duration_width(.06, c.fps, 2))
    elevated = high | contour  # independent candidate for an opposite-foot cue
    turn = np.zeros(c.n)
    level = np.zeros(c.n)
    if foot is not None and toe is not None:
        lever = c.p[:, foot]-c.p[:, toe]
        turn = _travel(lever, c.fps)/max(size, 1e-6)
        level = lever[:, 1]
    return dict(markers=markers, y=ys, offsets=offsets, near=near, loose=loose,
                height=height, elevated=elevated, contour=contour, high=high, band=band, leg=leg, size=size, scaleSource=source,
                xz=xz, level=level, turn=turn, raw=raw, legacy=old,
                states=np.full(c.n, 'unknown', dtype='<U12'), support=np.zeros(c.n, bool),
                assessed=np.zeros(c.n, bool), anchors=np.full(c.n, -1, int),
                speed=np.full(c.n, np.nan), drift=np.full(c.n, np.nan), windows=[])


def _auto(c, side, tr):
    """Choose a support hypothesis from geometry + time context, not low world speed.

    Evidence channels: vertical history; opposite-foot clearance + pelvis load transfer;
    compatible double-stance shape (also fires when BOTH feet drag); ground-facing toe
    rotation. A relative re-step/weight/roll contradiction stops the old ankle window.
    """
    n, fps = c.n, c.fps
    opposite = ('right' if side.startswith('left') else 'left') + ('Front' if side.endswith('Front') else '')
    other = c.tracks.get(opposite)
    states, near, band = tr['states'], tr['near'], tr['band']
    # A weak lift / pose just outside the band is unresolved, not evidence of
    # a free leg. Even for a much higher marker, require the opposite low limb
    # or its own observed takeoff/landing before classifying an actual swing.
    states[near | (np.abs(tr['height']) <= max(2.6*band, .085*tr['leg'], .36*tr['size']))] = 'ambiguous'
    if c.rig in ('unknown', 'ambiguous-support') or other is None:
        return
    horizon = duration_width(.32, fps, 2)
    swing = np.zeros(n, bool)
    for a, b in runs(tr['high']):
        own_departure = near[max(0, a-horizon):a].any() or near[b+1:b+1+horizon].any()
        # An elevated but stationary leg on an unseen step cannot be distinguished
        # from a pose held aloft purely from its absolute height. Look for travel
        # relative to the peer, or a bilateral, bracketed takeoff and landing.
        relative = tr['xz'][a:b+1]-other['xz'][a:b+1]
        moves = norm(relative-relative[0]).max() > .025*tr['leg'] or np.ptp(tr['height'][a:b+1]) > 1.25*band
        peer_near = other['near'][a:b+1].any()
        bilateral = own_departure and other['high'][a:b+1].any()
        if bilateral or (peer_near and (own_departure or moves)):
            swing[a:b+1] = True
    # Low lift needs its own bounded contour AND a level opposite foot AND a
    # distinguishable motion relative to that foot. Expand by at most a small
    # transition neighbourhood; weak residual heights outside remain unresolved.
    for a, b in runs(tr['contour'] & ~swing):
        dx = tr['xz'][a:b+1]-other['xz'][a:b+1]
        if other['near'][a:b+1].any() and norm(dx-dx[0]).max() > .025*tr['leg']:
            rad = duration_width(.085, fps)
            swing[max(0, a-rad):min(n, b+rad+1)] = True
    states[swing] = 'swing'
    low = near & ~swing
    both_low = low & other['near'] & ~other['elevated']
    own = tr['xz']; peer = other['xz']; span = own-peer
    # Load is only a geometry cue. Project the pelvis (front trunk on a four-paw
    # rig) onto the feet line; no inferred per-foot mass, force or pressure.
    body_j = c.roles.get('spine' if side.endswith('Front') else 'pelvis')
    if body_j is None:
        return
    body = c.p[:, body_j][:, (0, 2)]
    sep2 = np.sum(span*span, axis=1)
    load = np.sum((body-peer)*span, axis=1)/np.maximum(sep2, (.08*tr['leg'])**2)
    above_pair = norm(body-(peer+np.clip(load, 0, 1)[:, None]*span)) < .70*tr['leg']+.60*tr['size']
    above_pair &= (c.p[:, body_j, 1] > c.floor+.18*tr['leg'])
    # Centered relative geometry, independent of world translation. These tests
    # therefore cannot throw away a whole-body skating translation as "too fast".
    geom_tol = .012*tr['leg']+.055*tr['size']
    own_change = _travel(own-body, fps)
    peer_change = _travel(peer-body, fps)
    shape_change = _travel(span, fps)
    load_shift = _envelope(load, max(1, round(.10*fps)))-_envelope(load, max(1, round(.10*fps)), False)
    separate = other['height']/other['band'] - tr['height']/band
    peer_lift = other['elevated'] & (separate > .65)
    bearing = low & peer_lift & above_pair & (load > .18)
    # At extreme crossed-foot separation the pelvis projection is ill-conditioned;
    # an own vertical stance bounded by a visible lift is another source of evidence.
    landing = np.zeros(n, bool)
    for a, b in runs(low):
        entry = tr['elevated'][max(0, a-horizon):a].any()
        exit_ = tr['elevated'][b+1:b+1+horizon].any()
        # Do not propagate a boundary cue indefinitely along a floor-hugging ankle.
        if entry:
            landing[a:min(b+1, a+horizon)] = True
        if exit_:
            landing[max(a, b-horizon+1):b+1] = True
    weight_cue = low & above_pair & (load > .62) & ((separate > .30) | (load_shift > .075))
    # A standard double stance is compatible with balanced body alignment and
    # stable INTER-limb geometry; no stationary-world test anywhere. A foot held
    # while its partner re-steps may also contribute. Slipping a single foot can
    # break this test → that interval retains raw risk, not a pass.
    double = both_low & above_pair & (load > .15) & (load < .85) & (shape_change < geom_tol)
    held_side = both_low & above_pair & (load > .30) & (own_change < geom_tol) & (peer_change > 1.6*geom_tol)
    separate_step = (own_change > 1.6*geom_tol) & (peer_change < .57*own_change) & ~peer_lift
    # Strong rotation is NOT by itself a reason to forgive translation. Validate
    # that the actual toe is on the ground-facing side with opposite/load/entry
    # evidence; it then remains the anchor even as it starts to drift.
    mk = tr['markers']
    pivot = np.zeros(n, bool)
    if 'toe' in mk and 'foot' in mk:
        toe_low = tr['loose']['toe'] & (c.p[:, mk['toe'], 1] < c.p[:, mk['foot'], 1]+.08*tr['size'])
        turning = tr['turn'] > .040
        # Toe fixation witness: an initial/ending, resolving rotation has a small
        # common-translation residual at the anatomical toe. This can ONLY seed
        # an independent geometric turning bout, never shorten it to its slow bits.
        # In single support the opposite raised foot supplies the witness regardless
        # of toe residual (so a pivot dragging from start to end stays testable).
        residual = _travel(c.p[:, mk['toe']][:, (0, 2)], fps)
        seed = bearing | weight_cue | (above_pair & (load > .23) & (residual < .018*tr['size']+.003*tr['leg']))
        # Brief zero angular velocity at a direction reversal should not break
        # a rocking/pivot bout. No horizontal residual enters the bout extent.
        rotating = _envelope(turning, max(1, round(.05*fps)))
        for a, b in runs(low & toe_low & rotating):
            if np.any((seed & turning)[a:b+1]):
                pivot[a:b+1] = True
        # A turn with uncertain fulcrum contradicts a long fixed ankle hypothesis.
        separate_step |= turning & ~pivot & (shape_change > geom_tol)
    supported = low & ((bearing | weight_cue | double | held_side | (landing & above_pair & (load > .25))) & ~separate_step | pivot)
    supported = remove_short(supported, duration_width(.055, fps, 2))
    states[supported], states[supported & pivot] = 'plant', 'pivot'
    # Plant anchor from vertical anatomy. Prefer the distal point on a level/
    # forefoot sole, use ankle only on heel contact or with no observed toe.
    # Anchor transitions partition derivative/drift windows without a cross-step.
    if 'toe' in mk and 'foot' in mk:
        toe_ok = tr['loose']['toe'] & (tr['level'] >= -.08*tr['size'])
        chosen = np.where(toe_ok | pivot, mk['toe'], mk['foot'])
    else:
        chosen = np.full(n, next(iter(mk.values())))
    tr['anchors'][supported] = chosen[supported]
    tr['support'][:] = supported


def _record_window(c, tr, side, a, b, anchor):
    """Display window. Never let a mere change of state name reset the SCORE."""
    joint = tr['markers'].get(anchor)
    state = str(tr['states'][a]); p90 = drift = None
    if state in FIXED and joint is not None:
        tr['anchors'][a:b+1] = joint
        tr['support'][a:b+1] = True
        v, ds = _measure(c.p[a:b+1, joint][:, (0, 2)], c.fps)
        p90, drift = _p90(v), np.max(ds)
    tr['windows'].append(dict(side=side, state=state, start=int(a), end=int(b), anchor=anchor,
                              joint=c.names[joint] if joint is not None else None, assessed=False,
                              speedP90Mps=_num(p90), maxDriftM=_num(drift)))


def _score_runs(c, tr, can_score):
    # One physically fixed world point, irrespective of author's cuts or plant
    # vs pivot name. Replant/swing/glide/unknown/missing anchor has joint=-1.
    tr['scoreRuns'] = []
    for a, b in _changes(tr['anchors']):
        j = tr['anchors'][a]
        if j < 0:
            continue
        v, ds = _measure(c.p[a:b+1, j][:, (0, 2)], c.fps)
        tr['speed'][a:b+1], tr['drift'][a:b+1] = v, ds
        if can_score and b-a+1 >= duration_width(.085, c.fps, 3):
            tr['assessed'][a:b+1] = True
            tr['scoreRuns'].append(dict(start=int(a), end=int(b), joint=c.names[j],
                                        speedP90Mps=_num(_p90(v)), maxDriftM=_num(np.max(ds))))
    for w in tr['windows']:
        w['assessed'] = bool(tr['assessed'][w['start']])


def _manual(c, spans, supported_rig):
    if not supported_rig:
        return
    for s in spans:
        side, state, anchor, a, b = (s[k] for k in ('side', 'state', 'anchor', 'start', 'end'))
        tr = c.tracks[side]
        tr['states'][a:b+1] = state
        if state in FIXED and anchor not in tr['markers']:
            c.warnings.append(f'{LABEL[side]} F{a}–{b} 指定 {anchor} 锚未映射；保留作者标签，该窗不可测，不改测另一关节。')
        _record_window(c, tr, side, a, b, anchor)


def _legacy_summary(tr):
    old = tr['legacy']; ds = old['drift']
    return dict(nearFraction=_num(np.mean(old['support'])), speedP90Mps=_num(_p90(old['speed'])),
                maxDriftM=_num(np.nanmax(ds)) if np.isfinite(ds).any() else None)


def assess_contact(c, settings):
    """Populate common report curves/overlays and the independent physics evidence masks."""
    d, parts = 'contact', []
    n, fps, h = c.n, c.fps, c.h
    mode = settings.get('contactMode', 'auto')
    old, c.floor, c.floor_src, _ = legacy_foot_tracks(c.p, c.roles, c.rig, fps, h, settings.get('floorY'))
    if c.floor_src == 'foot-p05':
        c.warnings.append('地面用足端低位第5百分位估计；绝对悬浮、穿地及移动地面不可靠。可手动设置 floorY。')
    c.tracks = {side: _observations(c, side, legacy) for side, legacy in old.items()}
    expected = SIDES+('leftFront', 'rightFront') if c.rig == 'quadruped' else SIDES
    c.complete_feet = all(k in c.tracks for k in expected)
    c.min_height = np.min([tr['height'] for tr in c.tracks.values()], axis=0) if c.tracks else np.full(n, np.nan)
    enough = n >= 4 and c.dur >= .10 and fps >= 8
    supported_rig = c.rig not in ('quadruped', 'ambiguous-support', 'unknown') and c.complete_feet
    # Absolute floor speed is not known for an in-place locomotion cycle; only
    # conditional measurements. Annotated mode, in contrast, declares the anchor
    # should hold in these world coordinates; that explicit claim is testable.
    c.in_place = bool(mode == 'auto' and c.cat == 'locomotion' and c.complete_feet and
                      norm(c.root[:, (0, 2)]-c.root[0, (0, 2)]).max() < .065*h and
                      all(np.ptp(c.tracks[k]['height']) > .04*h for k in SIDES))
    if c.in_place:
        c.warnings.append('疑似原地步态：缺少运行时根速/地面速度，输出足速但不按固定地面给滑步分。')
    if mode == 'annotated':
        _manual(c, settings.get('contactSpans') or [], supported_rig)
    else:
        for side, tr in c.tracks.items():
            _auto(c, side, tr)
            for a, b in _changes(tr['states']):
                if tr['states'][a] in FIXED:
                    for u, v in _changes(tr['anchors'][a:b+1]):
                        joint = tr['anchors'][a+u]
                        anchor = next(k for k, j in tr['markers'].items() if j == joint)
                        _record_window(c, tr, side, a+u, a+v, anchor)
    for tr in c.tracks.values():
        _score_runs(c, tr, enough and not c.in_place)
        # A declared fixed point gives a conditional HORIZONTAL test, not a
        # measured vertical support. Do not feed a floating foot/step/underground
        # label into a force or a flight bracket on the configured plane.
        ground = np.zeros(n, bool)
        for kind, j in tr['markers'].items():
            at_plane = np.abs(tr['y'][kind]) <= max(2.0*tr['band'], .012*tr['leg'])
            ground |= (tr['anchors']==j) & at_plane
        tr['groundSupport'] = tr['support'] & ground
        tr['groundConflict'] = tr['support'] & ~ground
    c.curve('footClearance', '最低足端离地估计', 'm', c.min_height)
    for k in SIDES:
        arr = c.tracks[k]['speed'] if k in c.tracks else np.full(n, np.nan)
        c.curve(k+'Slip', LABEL[k]+'支点窗水平速度', 'm/s', arr)
    # An unchecked/unknown foot is NOT in flight. Glide represents an intent
    # not to fix the anchor; neither a no-contact nor an inferred load label.
    c.support = np.any([tr['groundSupport'] for tr in c.tracks.values()], axis=0) if c.tracks else np.zeros(n, bool)
    c.all_swing = np.all([tr['states'] == 'swing' for tr in c.tracks.values()], axis=0) if c.complete_feet else np.zeros(n, bool)
    c.contact_gate = ''
    windows, per_side, unratified = [], {}, 0
    denom = len(expected)*n
    c.contact_states = {k: c.tracks[k]['states'].tolist() if k in c.tracks else ['unknown']*n for k in expected}
    c.metric(d, '支撑辨识 / 地面', f'{"人工标注" if mode == "annotated" else "自动证据"} / {c.floor:.3f}', 'm', '先判状态、再在同一实测锚窗独立测滑；原始近地及 v1.0 基线不等于承重，不进滑步分。')
    for side, tr in c.tracks.items():
        label = LABEL[side]
        if side.endswith('Front'):
            c.curve(side+'Contact', label+'支撑候选', '0/1', tr['support'].astype(float))
        band, leg, size = tr['band'], tr['leg'], tr['size']
        # Normalize slip to a leg/sole length, not the head/arms/ornaments.
        # ~1.7 m on a typical human leg; very broad feet must not dilute risk.
        scale = 2.*leg + .25*min(size, .50*leg)
        assessed = tr['assessed']; states = tr['states']
        p90 = _p90(tr['speed'][assessed]); peak = np.max(tr['drift'][assessed]) if assessed.any() else None
        wins = tr['windows']; windows.extend(wins)
        legacy = _legacy_summary(tr)
        raw = {}; unresolved = np.zeros(n, bool)
        for kind, (v, drift) in tr['raw'].items():
            raw[kind] = dict(joint=c.names[tr['markers'][kind]], speedP90Mps=_num(_p90(v)),
                             maxDriftM=_num(np.nanmax(drift)) if np.isfinite(drift).any() else None)
            c.curve(side+'Near'+kind.title()+'Speed', label+'近地原始'+('踝' if kind=='foot' else '趾')+'速（非评分）', 'm/s', v)
            # Detect unresolved near-floor travel without borrowing accumulated
            # displacement from prior assessed stances or a previous swing.
            for a, b in runs(tr['near'] & ~assessed & ~np.isin(states, ('swing', 'glide'))):
                j = tr['markers'][kind]
                vs, ds = _measure(c.p[a:b+1, j][:, (0, 2)], fps)
                if b-a+1 >= duration_width(.09, fps, 3) and (np.max(ds) > .018*scale or (_p90(vs) or 0.) > .11*scale):
                    unresolved[a:b+1] = True
        unratified += int(unresolved.sum())
        per_side[side] = dict(legLengthM=_num(leg), footSizeM=_num(size), scaleSource=tr['scaleSource'],
                              bandM=_num(band), slipScaleM=_num(scale), soleOffsetsM={k:_num(v) for k,v in tr['offsets'].items()},
                              nearFraction=_num(tr['near'].mean()), assessedFraction=_num(assessed.mean()),
                              assessedFrames=int(assessed.sum()), speedP90Mps=_num(p90), maxDriftM=_num(peak),
                              unresolvedMotionFrames=int(unresolved.sum()),
                              stateFrames={s:int(np.sum(states==s)) for s in ('plant','pivot','swing','glide','ambiguous','unknown')},
                              groundConflictFrames=int(tr['groundConflict'].sum()), scoreRuns=tr['scoreRuns'],
                              legacy=legacy, rawNearFloor=raw)
        c.metric(d, label+'近地带 / 腿长 / 足长', f'{band*100:.2f} / {leg*100:.1f} / {size*100:.1f}', 'cm', '进入带=max(1 mm,0.014×腿长+0.045×足长)，退出带1.55倍；还需足够独立支撑证据。缺关节使用注明的尺度代理，不虚构锚。')
        c.metric(d, label+'可评分支撑占比', 100*assessed.mean(), '%', '只计进入滑步评分的固定支点窗；不是负载测量或整片可信度。')
        c.metric(d, label+'支撑水平速度 P90', p90, 'm/s', '仅在所选足/趾的同一可评分区间内差分；不选速度最小点。')
        c.metric(d, label+'窗内最大净漂移', None if peak is None else 100*peak, 'cm', '连续固定同一实测锚时，距起点的最远水平位移；只在换实际锚或释放/未知时重置。plant↔pivot 标签切换不清零。')
        c.metric(d, label+'旧近地候选占比 / 最大净漂移', f'{legacy["nearFraction"]*100:.1f} / {100*legacy["maxDriftM"]:.2f}' if legacy['maxDriftM'] is not None else '无可比窗', '% / cm', '冻结 v1.0 的身高宽带与单锚。仅作旧判法诊断对照，不加入新分。')
        if assessed.any():
            # Use the strongest supported window, protecting localized true slips
            # against the many zero-speed samples of another foot or a long shot.
            worst = max(max(_risk(w['speedP90Mps']/scale, .028, .26), _risk(w['maxDriftM']/scale, .018, .14)) for w in tr['scoreRuns'])
            parts.append((worst, 1.))
            speed, drift = tr['speed'], tr['drift']
            bad = remove_short(assessed & (speed > .0476*scale) & (drift > .012*scale), duration_width(.065, fps, 2))
            # Also locate slow persistent drift; high absolute speed is not necessary for a long skid.
            bad |= assessed & (drift > .030*scale) & (speed > .002*scale)
            c.spans(d, 'warning', bad, np.nan_to_num(drift), lambda i:c.names[tr['anchors'][i]], label+'支点窗疑似滑移',
                    lambda i:f'{states[i]}：固定锚窗内速度 {speed[i]:.3f} m/s、距本窗起点 {100*drift[i]:.1f} cm；以静止地面为条件，不是承重真值。',
                    '回放此窗，核对支点、移动地面和意图；若确应固定，再调整 IK 或根运动。')
        if mode == 'annotated' and tr['groundConflict'].any():
            c.spans(d, 'warning', tr['groundConflict'], np.abs(tr['height']), lambda i:c.names[tr['anchors'][i]], label+'标注锚与地面高度不符',
                    lambda _: '仍可检验作者指定锚是否水平固定，但不能把它当此平面的支撑合力或起落依据。',
                    '检查 floorY、台阶、道具和足底偏置；核实支撑平面后再解释物理曲线。')
        if unresolved.any():
            c.spans(d, 'warning', unresolved, np.nan_to_num(next(iter(tr['raw'].values()))[0]), '', label+'未判明的近地运动（非滑步定论）',
                    lambda _: '有可观的原始近地位移，但这段缺少独立固定支点证据或有效标注；没有按静止脚扣分，也不能据此通过。',
                    '查看原始踝/趾速度、对侧和骨盆；标注固定、绕点、滑行或摆动意图后复评。')
    count = sum(int(tr['assessed'].sum()) for tr in c.tracks.values())
    unknown = sum(v.count('unknown') for v in c.contact_states.values())
    ambiguous = sum(v.count('ambiguous') for v in c.contact_states.values())
    if mode == 'annotated':
        # The published manual schema is two-foot only. No silent backfill from auto.
        labeled = (2*n - sum(c.contact_states[k].count('unknown') for k in SIDES))/(2*n) if supported_rig else 0.
        if not supported_rig:
            note = '人工标注仅支持有双足映射的双足角色；本骨架不适用。未回退自动支撑。'
        else:
            note = '仅检验作者标出的 plant/pivot 与指定世界锚；glide/swing 仅展示，未标帧是 unknown，不推断锁足或飞行。'
            if labeled < 1.:
                note += f' 只标注了 {labeled:.1%} 双足帧；局部结果不代表整片。'
        conflict = sum(int(tr['groundConflict'].sum()) for tr in c.tracks.values())
        if conflict:
            note += f' {conflict} 个足帧的指定固定锚显著偏离地面，只检验水平锚定，不推断地面支撑。'
        if not supported_rig or labeled < .70 or not count or conflict:
            c.contact_gate = '人工足地证据不足以给整片总分：'+note
    else:
        labeled = None
        note = '支撑是平地运动学假设，不是负载真值；按腿足尺度、垂直履历、对侧/重心及足段旋转判窗。另列原始近地与旧口径。'
        if c.rig == 'quadruped':
            note += ' 四足主占比只指左右后爪（2T）；全肢占比及覆盖门槛按四爪（4T），另列两前爪。'
        # In particular, if accepting only the slow fraction would turn unknown
        # travel into a good grade, refuse the WHOLE-CLIP grade; keep local scores.
        if unratified:
            note += f' {unratified}/{denom} 个足帧有未判明的近地运动，不能把未测区当作无滑步。'
            if not count or unratified/denom >= .10:
                c.contact_gate = '未判明近地运动范围较大或没有可评分支点；不以局部/缺失接触分给全片放行。'
        if c.complete_feet and (count/denom < .15 or (ambiguous+unknown)/denom >= .50):
            c.contact_gate = '可评分支点只覆盖少量足帧，或至少一半足帧状态未定；局部足地分不能代表全片。'
        if c.in_place:
            c.contact_gate = '疑似原地步态且缺运行时地速：足地仅诊断，不能给全片固定地面总分。'
    # Actual joint penetration remains an independent auto check. In annotated
    # mode do not score swing/glide/unknown (or unsupported rigs) via this back door.
    if c.floor_src == 'provided' and c.tracks and enough:
        peak = np.zeros(n); culprit = np.full(n, -1, int)
        for tr in c.tracks.values():
            valid = tr['assessed'] if mode=='annotated' else np.ones(n, bool)
            for j in tr['markers'].values():
                dep = c.floor-c.p[:, j, 1]
                use = valid & (dep > peak)
                culprit[use], peak[use] = j, dep[use]
        if mode != 'annotated' or count:
            c.metric(d, '已知平面下最深关节', peak.max()*100, 'cm', '真实关节原点；人工模式只在该侧可评分窗检查，未知/滑行不补分。')
            if count or np.any(peak > .012*h):
                parts.append((_risk(peak.max()/h, .012, .09), .7))
            c.spans(d, 'warning', peak > .018*h, peak, lambda i:c.names[culprit[i]], '足部关节位于设置地面下',
                    lambda i:f'真实关节低于显式平面 {100*peak[i]:.1f} cm。', '复核地面及鞋底偏置，勿将骨骼中心当鞋底。')
    # Ambiguous AND unknown are unresolved, distinguished explicitly from swing
    # and from each other via the counts/fractions below.
    pair_n = 2*n
    pair_count = sum(per_side.get(k, {}).get('assessedFrames', 0) for k in SIDES)
    pair_unknown = sum(c.contact_states[k].count('unknown') for k in SIDES)
    pair_amb = sum(c.contact_states[k].count('ambiguous') for k in SIDES)
    c.summary['contactAssessment'] = dict(mode=mode, assessedFraction=_num(pair_count/pair_n), labeledFraction=_num(labeled),
        ambiguousFraction=_num((pair_amb+pair_unknown)/pair_n), unknownFraction=_num(pair_unknown/pair_n),
        ambiguousStateFraction=_num(pair_amb/pair_n), limbFrames=pair_n, assessedLimbFrames=pair_count,
        allLimbFrames=denom, allLimbFractions=dict(assessed=_num(count/denom), ambiguousOrUnknown=_num((ambiguous+unknown)/denom)),
        unresolvedMotionFrames=unratified, unresolvedMotionFraction=_num(unratified/denom),
        scope='partial' if c.contact_gate or unknown or ambiguous else 'observed', note=note,
        perSide=per_side, windows=windows)
    if c.contact_gate:
        c.warnings.append(c.contact_gate)
    reason = (f'本次只测 {count}/{denom} 个足帧；' if parts else 'N/A：') + note
    if not parts and (supported_rig or mode=='auto'):
        reason += ' 缺足端、有效锚或足够时长的可评分支点。'
    c.finish(d, parts, reason)
