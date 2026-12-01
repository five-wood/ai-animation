"""Authored rigid-BVH fixtures, not mocap. Downloads and API poses use the same channels."""
import math
import numpy as np

# Root, parent index, bind offset in metres; hierarchically contiguous for BVH.
BONES = [
 ('Hips',-1,[0,0,0]),('Spine',0,[0,.20,0]),('Chest',1,[0,.21,0]),('Neck',2,[0,.15,0]),('Head',3,[0,.13,0]),
 ('LeftShoulder',2,[.12,.09,0]),('LeftArm',5,[.10,0,0]),('LeftForeArm',6,[0,-.27,0]),('LeftHand',7,[0,-.24,0]),
 ('RightShoulder',2,[-.12,.09,0]),('RightArm',9,[-.10,0,0]),('RightForeArm',10,[0,-.27,0]),('RightHand',11,[0,-.24,0]),
 ('LeftUpLeg',0,[.115,-.01,0]),('LeftLeg',13,[0,-.43,0]),('LeftFoot',14,[0,-.43,0]),('LeftToeBase',15,[0,-.08,.14]),
 ('RightUpLeg',0,[-.115,-.01,0]),('RightLeg',17,[0,-.43,0]),('RightFoot',18,[0,-.43,0]),('RightToeBase',19,[0,-.08,.14])]
# Same 21-joint topology, deliberately different proportions. A reference for this
# family must use this binding too, not a downscaled copy of the wave animation.
_SHORT_OFFSETS = {
    'LeftUpLeg': [.085, -.01, 0], 'RightUpLeg': [-.085, -.01, 0],
    'LeftLeg': [0, -.25, 0], 'RightLeg': [0, -.25, 0],
    'LeftFoot': [0, -.25, 0], 'RightFoot': [0, -.25, 0],
    'LeftToeBase': [0, -.035, .105], 'RightToeBase': [0, -.035, .105],
}
SHORT_BONES = [(name, parent, _SHORT_OFFSETS.get(name, off)) for name, parent, off in BONES]
SHORT_CASES = frozenset(('toe-pivot', 'pivot-drift', 'low-step', 'active-glide', 'plant-drag'))
FPS, T = 30, 121
SETTINGS = dict(category='performance',gravity=9.81,floorY=0.,loop=False,style='natural')


def _wave_channels(faulty, variant):
    time=np.arange(T)/FPS
    rad=np.zeros((T,len(BONES)))  # only Z rotations, in local space
    xz=np.zeros((T,3)); xz[:,1]=.95
    phase=np.clip((time-.30)/.55,0,1)*np.clip((3.60-time)/.55,0,1)
    amp=phase**2*(3-2*phase)
    rad[:,1]=.035*np.sin(time*np.pi)*amp
    rad[:,6]=-.12; rad[:,7]=.06
    rad[:,10]=-1.45*amp; rad[:,11]=-(.82+.43*np.sin(time*8.5))*amp
    rad[:,12]=.18*np.sin(time*8.5)*amp
    if faulty:
        # Studio-style translation artifact: both supposedly planted feet slide.
        k=np.clip((time-.75)/.8,0,1); xz[:,0]+=.26*k*k*(3-2*k)
        # Short unsupported plateau, not a ballistic jump; sharply changes from grounded.
        u=np.clip((time-2.1)/.12,0,1)*np.clip((2.95-time)/.12,0,1); xz[:,1]+=.15*u*u*(3-2*u)
        rad[53,10]+=1.85
    if variant == 'slide':
        k=np.clip((time-.75)/.8,0,1); xz[:,0]+=.26*k*k*(3-2*k)
    elif variant == 'pop':
        rad[53,10]+=1.85
    elif variant == 'flight' or variant == 'hover':
        k=np.clip(time-1.2,0,.8); height=.5*9.81*k*(.8-k)
        xz[:,1]+=height if variant=='flight' else np.minimum(height,.45)
    elif variant == 'seam':
        k=np.clip((time-3.4)/.6,0,1); rad[:,10]-=1.20*k*k*(3-2*k)
    return xz,rad


def _ease(frame, start, end):
    u = np.clip((frame - start) / (end - start), 0., 1.)
    return u*u*(3. - 2.*u)


def _short_channels(variant):
    """Root translation plus conventional local Z-X-Y Euler channels in radians.

    Solve hips/knees to targets; never translate individual joints or patch sampled
    world positions. That would not survive export as a rigid BVH.
    """
    frame = np.arange(T)
    xyz = np.zeros((T, 3))
    angles = np.zeros((T, len(SHORT_BONES), 3))  # channel order, not world axes
    j = {bone[0]: i for i, bone in enumerate(SHORT_BONES)}
    def offset(name):
        return np.asarray(SHORT_BONES[j[name]][2])

    if variant in ('toe-pivot', 'pivot-drift'):
        # Turn 140° about LeftToeBase on the floor. Rotate the WHOLE body and
        # counter-translate the root by (I-Ry)*toe; ankle now sweeps an actual arc.
        toe = sum(offset(name) for name in ('LeftUpLeg', 'LeftLeg', 'LeftFoot', 'LeftToeBase'))
        yaw = np.deg2rad(140.) * _ease(frame, 12, 108)
        c, s = np.cos(yaw), np.sin(yaw)
        xyz[:, 0] = toe[0] - (c*toe[0] + s*toe[2])
        xyz[:, 1] = -toe[1]
        xyz[:, 2] = toe[2] - (-s*toe[0] + c*toe[2])
        angles[:, j['Hips'], 2] = yaw
        # Free leg held aloft by rotating hip and knee; no phantom second support.
        angles[:, j['RightUpLeg'], 1] = -.85
        angles[:, j['RightLeg'], 1] = 1.65
        angles[:, j['RightFoot'], 1] = -.80
        if variant == 'pivot-drift':
            xyz[:, 0] += .16 * _ease(frame, 36, 78)
    else:
        # Two 25 cm links, a level foot, and a fixed root. In the sagittal plane
        # the analytic two-link IK has link angles direction ± acos(reach/2L).
        # Alternating 1.6 cm clearance intentionally lies INSIDE a typical low
        # marker band: these are not trivial high lifts disguised as near-floor.
        xyz[:, 1] = .49
        right_step = _ease(frame, 12, 42)
        left_step = _ease(frame, 78, 108)
        extra = .12 * _ease(frame, 48, 72) if variant in ('active-glide', 'plant-drag') else 0.
        for side, step in [('Right', right_step), ('Left', left_step)]:
            # z is relative to the hip, shared by ankle and level toe up to a
            # constant lever arm. All variants land at the same endpoint.
            z = -.07 + .14*step if side == 'Right' else .07 - .14*step + extra*(1-step)
            y = -offset(side+'ToeBase')[1] + .016*np.sin(np.pi*step)**2
            down = xyz[:, 1] + offset(side+'UpLeg')[1] - y
            L = -offset(side+'Leg')[1]
            half_bend = np.arccos(np.hypot(z, down) / (2*L))
            direction = np.arctan2(-z, down)
            angles[:, j[side+'UpLeg'], 1] = direction - half_bend
            angles[:, j[side+'Leg'], 1] = 2*half_bend
            angles[:, j[side+'Foot'], 1] = -(direction + half_bend)

    # Articulated torso/arms keep this a dance and help the viewer read the turn.
    beat = np.sin(2*np.pi*frame / 60)
    angles[:, j['Spine'], 0] = .045*beat
    angles[:, j['LeftArm'], 0] = .55 + .20*beat
    angles[:, j['RightArm'], 0] = -.55 + .20*beat
    return xyz, angles


def _motion(faulty, variant):
    if variant in SHORT_CASES:
        return SHORT_BONES, *_short_channels(variant)
    xyz, z = _wave_channels(faulty, variant)
    return BONES, xyz, np.stack((z, np.zeros_like(z), np.zeros_like(z)), axis=-1)


def _qmul(a, b):
    """Hamilton product of broadcastable xyzw rotations."""
    av, aw, bv, bw = a[..., :3], a[..., 3:], b[..., :3], b[..., 3:]
    return np.concatenate((aw*bv + bw*av + np.cross(av, bv),
                           aw*bw - np.sum(av*bv, axis=-1, keepdims=True)), axis=-1)


def _sample_fk(bones, xyz, angles):
    # Start with Rz directly. Skipping empty channels also preserves the signed
    # zeroes in archived v1.0 wave packets whose JSON was used for input hashes.
    q = np.zeros((*angles.shape[:2], 4))
    q[..., 2] = np.sin(angles[..., 0]/2); q[..., 3] = np.cos(angles[..., 0]/2)
    for k, axis in enumerate((0, 1), start=1):  # BVH: local Rz * Rx * Ry
        half = angles[..., k] / 2
        if not np.any(half):
            continue
        dq = np.zeros_like(q); dq[..., axis] = np.sin(half); dq[..., 3] = np.cos(half)
        q = _qmul(q, dq)
    world = np.empty_like(q)
    pos = np.empty_like(angles)
    for i, (_, parent, offset) in enumerate(bones):
        if parent < 0:
            pos[:, i] = xyz + offset; world[:, i] = q[:, i]
        else:
            pv, pw = world[:, parent, :3], world[:, parent, 3:]
            t = 2.*np.cross(pv, offset)
            pos[:, i] = pos[:, parent] + offset + pw*t + np.cross(pv, t)
            world[:, i] = _qmul(world[:, parent], q[:, i])
    return pos, q


def example(faulty=True, variant=None):
    bones, xyz, angles = _motion(faulty, variant)
    p, q = _sample_fk(bones, xyz, angles)
    if variant in SHORT_CASES:
        name, clip = '短腿舞步 · '+variant, variant
        warnings = ['短腿角色合成小样；支撑意图只在配套示例标注中提供，不是测力数据。']
    else:
        name, clip = ('挥手练习 · 注入缺陷' if faulty else '挥手练习 · 干净基线'), 'Wave'
        warnings = ['教学合成动作，不是人体测力数据。根位移、支撑中断与手臂跳帧用于演示问题定位。'] if faulty else ['人工构造的同骨架基线，不是测力数据。']
    return {'name':name, 'clip':clip, 'fps':FPS, 'names':[b[0] for b in bones],
            'parents':[b[1] for b in bones],'positions':p.round(6).tolist(),'rotations':q.round(7).tolist(),
            'keyStats':{'trackCount':len(bones)+1,'keyCount':T*(len(bones)+1),'uniqueTimes':T,'animatedJoints':len(bones)},
            'warnings':warnings}


def bvh(faulty, variant=None):
    # BVH has no length metadata: write centimetres, the UI default.
    bones,xyz,angles=_motion(faulty,variant); lines=['HIERARCHY']; order=[]
    def visit(i,level):
        name,parent,off=bones[i]; sp='  '*level
        lines.extend([sp+('ROOT ' if parent<0 else 'JOINT ')+name,sp+'{',sp+'  OFFSET '+' '.join(f'{v*100:g}' for v in off),
                      sp+('  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation' if parent<0 else '  CHANNELS 3 Zrotation Xrotation Yrotation')]); order.append(i)
        children=[j for j,b in enumerate(bones) if b[1]==i]
        for j in children: visit(j,level+1)
        if not children: lines.extend([sp+'  End Site',sp+'  {',sp+'    OFFSET 0 0 0',sp+'  }'])
        lines.append(sp+'}')
    visit(0,0); lines.extend(['MOTION',f'Frames: {T}',f'Frame Time: {1/FPS:.12f}'])
    for k in range(T):
        row=[f'{v*100:.7f}' for v in xyz[k]]
        for j in order:
            z,x,y = angles[k,j]
            row.extend([f'{math.degrees(z):.7f}', f'{math.degrees(x):.7f}' if x else '0',
                        f'{math.degrees(y):.7f}' if y else '0'])
        lines.append(' '.join(row))
    return '\n'.join(lines)+'\n'
