"""MotionBench: evidence-gated, provisional scoring of one sampled animation asset.

Public API: evaluate(sample, settings, reference=None).  Coordinates are world metres,
Y-up, local quaternions xyzw, time i/fps.  These are review rules, not a calibrated
human preference model, a force plate, a physical simulator or a release decision.
"""
from __future__ import annotations

import numpy as np

from .engine_contact import LIMB, assess_contact
from .engine_measure import (ancestors, center_of_mass, centered_filter, detect_roles,
                             duration_width, norm, possible_other_support, quat_angle, reference_order,
                             remove_short, rms, runs, skeleton_measure, velocity, vertical_accel)

VERSION = 'motionbench-1.1.0-provisional'
DIMENSIONS = {
    'integrity': ('数据完整性', '检查非零父子骨段的长度稳定性和已提供的局部旋转。'),
    'contact': ('足地接触', '区分近地、可能支撑与作者支点意图；只在可评分的同锚窗测水平运动，另报未决风险及覆盖。'),
    'physics': ('动力学代理', '以估计质心检查支撑合力与有证据的飞行段；不是单足力、肌肉力或关节力矩。'),
    'timing': ('节奏与时序', '测量运动量、峰速时刻及可识别的周期/孤立采样停顿，不评价表演力度。'),
    'smoothness': ('运动连续性', '定位短时高频反向跳点及旋转往返；不把有意快速但连续的运动视为抖动。'),
    'pose': ('姿态结构', '有语义、拓扑和可用骨长的腿链才测膝部折叠；不臆测膝反向或美感。'),
    'loop': ('循环接缝', '声明循环时比较首尾相对根姿态和速度；允许累积水平根位移。'),
    'editability': ('可编辑性', '按源文件键轨统计估算键负担，不从重采样帧数推断源键或控制器质量。'),
    'fidelity': ('同步参考保真', '仅比较同名同层级、同尺度、同一时间轴的参考；不重定向、不拟合时移。'),
}
BASE = dict(zip(DIMENSIONS, (18, 17, 15, 12, 15, 9, 9, 5, 18)))
PROFILES = {
    'general': {}, 'locomotion': {'contact': 24, 'timing': 16, 'loop': 12},
    'jump': {'physics': 29, 'contact': 17, 'timing': 14},
    'performance': {'timing': 16, 'smoothness': 20, 'contact': 13, 'physics': 11},
    'idle': {'smoothness': 23, 'contact': 19, 'physics': 10},
    'interaction': {'contact': 12, 'fidelity': 24, 'pose': 13},
}


# Human-readable scorecard included in each report. Ranges below are the low/high
# knots of clip((x-good)/(bad-good), 0, 1); raw measurements and issue windows remain available.
POLICY_NOTES = {
    'integrity': '骨长扣除 max(0.8mm,0.15%H) 噪声带，偏离自身中位骨长 2.5–24%（风格化阈值×1.6）；单位四元数范数误差 0.002–0.04。',
    'contact': '进入带 max(1mm,0.014L+0.045F)，L=腿长、F=足长；独立支撑证据之后才评。同锚窗 P90 速 0.028–0.26 S/s、最大净漂移 0.018–0.14 S，S=2L+0.25 min(F,0.5L)；按最坏窗，不累加换锚。显式穿地仍为 0.012–0.09H。标注只测 plant/pivot；未标不默认固定，拒绝以稀疏标注或未决近地运动冒充整片总分。',
    'physics': '支撑窗内 y″ 局部二次拟合，所需负支持 <−0.22 BW 持续≥65ms 才扣，至−1.5 BW 风险饱和；不扣正冲击峰。腾空曲率容差 0.22–0.95g，固定重力RMS 0.009–0.052H、水平匀速RMS 0.016–0.085H。',
    'timing': '只罚运动间 ≤90ms 的全身近乎精确重复采样，占动态步间比例 3.5–32%；匀速且≥4次同侧落足时，周期CV 22–65%。未提供动作意图不评价出力顺序。',
    'smoothness': '方向折返峰值 0.020–0.14H、P90 0.004–0.035H；局部角度反向往返 14–80°。高速单向运动不是缺陷；风格化阈值×1.6。',
    'pose': '人形膝夹角持续≥90ms 小于18°才提示，至3°饱和；风格化警戒角除以1.6。不推断反膝、损伤或美感。',
    'loop': '仅声明循环；首尾相对姿态 0.017–0.16H、相对速度矢量差 0.18–1.65H/s、竖直根差 0.012–0.10H、根速差 0.14–1.2H/s、局部角度 5–48° 与角速度差 45–330°/s。',
    'editability': '源键间隔率(每轨−1)/时长 8–36次/s；按同步占用 30–95% 调节最多35%的惩罚幅度，总风险不超 0.65；不是运行时成本。',
    'fidelity': '世界 MPJPE 0.006–0.095H，根世界 RMS 0.012–0.17H，去根RMS 0.006–0.09H，末端P95 0.012–0.16H；局部旋转RMS 2–22°。保留罕见最坏偏差和唯一主峰时差。',
    'gates': '临时校准：自然刚性骨长相对>35%且绝对>0.06H → 49；≥24fps 平稳邻帧间≥100°单帧反向往返、两步直差≤10°、两侧邻步≤12° → 59；严重非单位旋转 → 39。代理诊断不封顶；关键维度<40单列局部风险。',
}


def num(x, digits=5):
    if x is None or not np.isfinite(x):
        return None
    v = round(float(x), digits)
    return 0. if v == 0 else v


def risk(x, good, bad):
    return float(np.clip((x - good) / (bad - good), 0., 1.))


def quant(x, p):
    x = np.asarray(x)
    return float(np.percentile(x[np.isfinite(x)], p)) if np.isfinite(x).any() else None


def score(parts):
    """(risk in [0,1], weight) pairs. Do not let rare, severe cases disappear in an average."""
    if not parts:
        return None
    values, weights = map(np.array, zip(*parts))
    return num(100 * (1 - .65 * max(values) - .35 * np.average(values, weights=weights)), 1)


class Audit:
    def __init__(self, sample, settings):
        self.s = sample
        self.p = np.asarray(sample['positions'], dtype=float)
        self.n, self.j, _ = self.p.shape
        self.names = list(sample['names'])
        self.parents = np.asarray(sample['parents'], int)
        self.fps = float(sample['fps'])
        self.dur = (self.n - 1) / self.fps
        self.q = np.asarray(sample['rotations'], dtype=float) if sample.get('rotations') is not None else None
        self.cat = settings.get('category', 'general')
        self.style = settings.get('style', 'natural')
        self.factor = 1.6 if self.style == 'stylized' else 1.
        self.gravity = float(settings.get('gravity', 9.81))
        self.loop = bool(settings.get('loop', False))
        self.roles, self.rig, warnings = detect_roles(self.names, self.parents, sample.get('roles'))
        self.warnings = list(sample.get('warnings') or []) + warnings
        self.h, self.children, self.lens, self.med = skeleton_measure(self.p, self.parents)
        if possible_other_support(self.p, self.roles, self.rig, self.h):
            self.rig = 'ambiguous-support'
            self.warnings.append('头盆近水平且双手长期接近足底；可能是四足、匍匐或手撑，不按双足质量/腾空假设评分。')
        self.com, self.cm_method, self.cm_ok = center_of_mass(self.p, self.roles, self.rig)
        root_index, pelvis_index = self.roles.get('root'), self.roles.get('pelvis')
        # A static scene wrapper / ground dummy above Hips is not motion extraction. If the
        # actual root moves or rotates, compare that root and keep pelvic error in relative pose.
        self.base = pelvis_index if pelvis_index is not None else root_index
        if root_index is not None and (pelvis_index is None or root_index==pelvis_index or
                norm(self.p[:,root_index]-self.p[0,root_index]).max() > .001*self.h or
                (self.q is not None and np.max(quat_angle(self.q[:,root_index],self.q[0,root_index])) > .015)):
            self.base = root_index
        self.root = self.p[:, self.base] if self.base is not None else np.median(self.p, axis=1)
        self.rel = self.p - self.root[:, None, :]
        self.t = np.arange(self.n) / self.fps
        self.dims = {k: dict(id=k, name=v[0], description=v[1], score=None, weight=0., metrics=[], reason='') for k, v in DIMENSIONS.items()}
        self.curves, self.issues, self.caps = [], [], []
        self.summary = {}
        if self.rig == 'quadruped':
            self.warnings.append('四足检测：足地证据含可辨前/后足；不使用人形膝限位。质心仅用躯干近似。')
        elif self.cm_ok:
            self.warnings.append('双足模型由骨名与层级推测；请确认不是四足、手撑或骑乘，模型不含道具/平台和外力。')
        if not self.cm_ok:
            self.warnings.append('缺可靠的全身质心映射：叠加轨仅供定位，不作为测力或飞行评分输入。')
        if self.cat == 'interaction':
            self.warnings.append('未输入道具、手部支点或外力：交互命中/抓握及无足支撑时的动力学不作推断。')
        if self.style == 'stylized':
            self.warnings.append('风格化：放宽连续性和姿态阈值，飞行/支撑动力学仅诊断，不作写实扣分。')

    def metric(self, dim, name, value, unit, note):
        if value is not None and not isinstance(value, str):
            value = num(value)
        self.dims[dim]['metrics'].append(dict(name=name, value=value, unit=unit, note=note))

    def finish(self, dim, parts, reason):
        self.dims[dim].update(score=score(parts), reason=reason)

    def curve(self, key, name, unit, x):
        self.curves.append(dict(id=key, name=name, unit=unit, values=[num(v) for v in x]))

    def issue(self, dim, severity, start, end, joint, title, detail, fix):
        self.issues.append(dict(dimension=dim, severity=severity, start=int(start), end=int(end), joint=joint, title=title, detail=detail, fix=fix))

    def spans(self, dim, severity, mask, strength, joint, title, detail, fix, count=3):
        intervals = sorted(runs(mask), key=lambda ab: -float(np.max(strength[ab[0]:ab[1] + 1])))[:count]
        for a, b in sorted(intervals):
            i = int(a + np.argmax(strength[a:b + 1]))
            self.issue(dim, severity, a, b, joint(i) if callable(joint) else joint, title, detail(i), fix)


def integrity(c):
    d, parts = 'integrity', []
    if c.n >= 2 and len(c.children):
        delta = np.abs(c.lens - c.med)
        rel = delta / c.med
        # An absolute tolerance avoids micron-scale helpers dominating the audit.
        effective = np.maximum(0., delta - max(.0008, .0015 * c.h)) / c.med
        peak = float(effective.max())
        c.metric(d, '骨长相对偏差·最坏', 100 * rel.max(), '%', '相对每段时间中位骨长；先扣 0.15%H / 0.8 mm 噪声带再评分。')
        c.metric(d, '参与检查的非零骨段', len(c.children), '段', '中位长 > max(2 mm, 0.8%H)；忽略零长末端/辅助骨。')
        parts.append((risk(peak, .025 * c.factor, .24 * c.factor), 1.))
        hard = (rel > .35) & (delta > .06 * c.h)
        if hard.any() and c.style == 'natural':
            vals = np.where(hard, rel, 0.)
            c.spans(d, 'critical', hard.any(axis=1), vals.max(axis=1), lambda i: c.names[c.children[vals[i].argmax()]], '刚性骨段长度突变',
                    lambda i: f'当前长度偏离该骨段中位值 {vals[i].max():.0%}，且绝对偏差超过 6% 角色尺度。', '核对该骨及父级的缩放/位移通道；若是有意伸缩请按风格化复核。')
            c.caps.append((49, '自然刚性骨段同时偏差 >35% 且 >6%H。'))
        mask = (effective.max(axis=1) > .06 * c.factor) & ~hard.any(axis=1) if c.style == 'natural' else effective.max(axis=1) > .06 * c.factor
        c.spans(d, 'warning', mask, effective.max(axis=1), lambda i: c.names[c.children[effective[i].argmax()]], '骨段长度不稳',
                lambda i: f'相对中位骨长最大偏差 {rel[i].max():.1%}。', '检查缩放继承、重定向和平移曲线，确认是否故意伸缩。')
    if c.q is not None:
        qerr = np.abs(norm(c.q) - 1)
        c.metric(d, '局部四元数范数误差·最坏', qerr.max(), '', '理想为 0；q 与 −q 表示同一姿态，不处罚换号。')
        parts.append((risk(qerr.max(), .002, .04), .25))
        if np.any(qerr > .5):
            i, j = np.unravel_index(qerr.argmax(), qerr.shape)
            c.issue(d, 'critical', i, i, c.names[j], '无效旋转长度', '四元数范数偏离单位长度超过 0.5，无法作为可信旋转。', '从源轨重导出有效单位四元数。')
            c.caps.append((39, '存在严重非单位或零四元数。'))
    c.finish(d, parts, '按可测骨长及四元数范数计分；不会把采样密度冒作数据质量。' if parts else '无可比较的非零父子骨段或局部旋转。')


def physics(c):
    d, parts = 'physics', []
    n, h, fps, g = c.n, c.h, c.fps, c.gravity
    ay = vertical_accel(c.com[:, 1], fps) if c.cm_ok and fps >= 12 else np.full(n, np.nan)
    bw = 1 + ay / g
    # Hide differentiator windows that straddle a landing or takeoff: their averaged
    # acceleration cannot be assigned to support or flight without a contact measurement.
    support_interior = np.zeros(n,bool)
    radius = max(2,int(round(.07*fps)))
    for a,b in runs(c.support):
        if b-a >= 2*radius:
            support_interior[a+radius:b-radius+1] = True
    sbw = np.where(support_interior, bw, np.nan)
    c.curve('comHeight', '质心代理离地高度', 'm', c.com[:, 1] - c.floor)
    c.curve('comSpeed', '质心代理速度', 'm/s', norm(velocity(centered_filter(c.com, round(.025 * fps)), fps)) if n > 1 else np.full(n, np.nan))
    c.curve('supportBW', '支撑时所需竖直合力 / 体重', 'BW', sbw)
    c.metric(d, '质心方法', c.cm_method, '', ('四足躯干质心≈0.42×骨盆+0.58×脊椎/胸，非四肢质量模型。' if c.rig=='quadruped' else '人形分段模型使用躯干/头 50%+8%、双臂 2×5%、双大腿 2×10%、双小腿足 2×6%；缺证据仅叠加。') + '非实测质量/惯量。')
    c.metric(d, '候选支撑所需竖直合力 P95', quant(sbw, 95), 'BW', '1 + c_y″/g；约 0.14 s 二次局部拟合，整个窗口须处于支撑，边界未估。总竖直合力代理，不按脚分配。')
    c.metric(d, '支撑合力最小值', quant(sbw, 0), 'BW', '负值表示简单地面支撑假设不相容，也可能来自质心误差、手部牵引或滤波。')
    enough = c.cm_ok and fps >= 12 and c.dur >= .27
    can_score = enough and c.cat != 'interaction' and c.style == 'natural'
    has_support = np.isfinite(sbw).sum() >= duration_width(.14, fps, 3)
    if enough and has_support:
        neg = remove_short(np.isfinite(sbw) & (sbw < -.22), duration_width(.065, fps, 2))
        # Positive impact magnitudes are informative, not punishable from kinematics alone.
        if can_score:
            neg_risk = risk(float(-np.nanmin(sbw[neg])), .22, 1.5) if neg.any() else 0.
            parts.append((neg_risk, .7))
        c.spans(d, 'warning' if can_score else 'info', neg, np.nan_to_num(-sbw), 'COM', '支撑所需合力出现负值',
                lambda i: f'局部二次拟合给出 {sbw[i]:.2f} BW，足地单侧推力假设下异常，并非测力结果。', '检查重心跳点与支撑时序，核对外力/其他支点，不直接修改“肌肉力”。')
    # Clearance must be corroborated by support before AND after. Do not fit an arc to every unlabelled frame.
    flight_resid, flight_a = np.full(n, np.nan), np.full(n, np.nan)
    c.flight = np.zeros(n, bool)
    arc_losses, accs, horizontal_errors = [], [], []
    # For complex interactions an unobserved hand/object can carry the body. Do not label a flight there.
    if enough and c.complete_feet and c.cat != 'interaction':
        clear = (c.min_height > max(.035, .052 * h)) & c.all_swing & ~c.support
        bound = duration_width(.29, fps, 2)
        for a, b in runs(clear):
            span = (b - a) / fps
            if b - a + 1 < 5 or span < .18 or not np.any(c.support[max(0, a-bound):a]) or not np.any(c.support[b+1:b+bound+1]):
                continue
            ys = c.com[a:b+1, 1]
            t = c.t[a:b+1] - (c.t[a] + c.t[b]) * .5
            A = np.column_stack((np.ones(len(t)), t))
            # A plausible arc must match the configured gravity AND have credible free curvature.
            # Always fit the unknown launch height and initial velocity; never use a zero-speed drop.
            residual = ys - (A @ np.linalg.lstsq(A, ys + .5 * g * t**2, rcond=None)[0] - .5 * g * t**2)
            acc = float(np.linalg.lstsq(np.column_stack((A, .5*t**2)), ys, rcond=None)[0][-1])
            free_noise = rms(ys - np.polyval(np.polyfit(t, ys, 2), t))
            # Only estimate gravity when the signal-to-noise/curvature budget permits it.
            if g * span**2 / 8 < max(.012 * h, 2.5 * free_noise):
                continue
            c.flight[a:b+1] = True
            flight_resid[a:b+1] = residual
            flight_a[a:b+1] = acc / g
            accs.append(acc / g)
            xz = c.com[a:b+1][:,(0,2)]
            xz_error = rms(norm(xz - A @ np.linalg.lstsq(A,xz,rcond=None)[0]))
            horizontal_errors.append(xz_error)
            loss = max(risk(abs(acc + g) / g, .22, .95), risk(rms(residual) / h, .009, .052), risk(xz_error / h, .016, .085))
            arc_losses.append(loss)
            if loss > .25:
                c.issue(d, 'warning' if can_score else 'info', a, b, 'COM', '无足支撑候选段不符合自由抛物线',
                        f'两端有支撑、足端均明显抬高；自由拟合 a_y/g={acc/g:.2f}（预期 −1），指定重力竖直 RMS={rms(residual)*100:.1f} cm，水平匀速 RMS={xz_error*100:.1f} cm。',
                        '核对隐藏支点、游戏重力和有意滞空；若是自然跳跃，再调整起跳速度与空中重心轨迹。')
    if arc_losses and can_score:
        parts.append((max(arc_losses), 1.))
    c.curve('flightResidual', '候选飞行段固定重力拟合残差', 'm', flight_resid)
    c.curve('flightAccelG', '候选飞行段拟合竖直加速度', 'g', flight_a)
    c.metric(d, '具足够证据的离地段', len(accs), '段', '双侧均高于 max(3.5 cm,5.2%H)，前后0.29 s内各有支撑；至少5帧/0.18 s，曲率须超过尺度和拟合噪声底。四足须四爪。')
    c.metric(d, '离地拟合加速度·偏离最大', max(accs, key=lambda v: abs(v+1)) if accs else None, 'g', '拟合截距与初速；自然无外力期应约 −1。没有完整起落/无可辨曲率不作结论。')
    c.metric(d, '固定重力轨迹 RMS', rms(flight_resid[np.isfinite(flight_resid)])*100 if accs else None, 'cm', '在每个可辨候选窗内拟合 y0+v0·t−g·t²/2，再汇总残差。')
    c.metric(d, '飞行水平匀速拟合 RMS·最坏段', 100*max(horizontal_errors) if horizontal_errors else None, 'cm', '每段 XZ 各自由拟合初始位置与速度；没有已知推进/风力时才应用匀速模型。')
    if c.cat=='jump' and not accs:
        c.warnings.append('跳跃类别未取得完整可辨的起落/腾空窗；支撑力曲线可供参考，但不给整段跳跃动力学分。')
        c.finish(d, [], '未取得可辨完整腾空窗；仅凭站立或片头/片尾的支撑不能评价本次跳跃。')
    else:
        c.finish(d, parts, ('有支撑或候选腾空证据；不把支撑窗外一律当失重，不用冲击峰值判软硬。' if parts else ('风格化/可能有外部支点：只显示诊断，不用写实模板评分。' if enough and not can_score else '质心模型、采样时长或支撑/起落证据不足；不推断发力。')))
    c.summary.update(flightSegments=len(accs), supportedFrames=int(c.support.sum()), flightCandidateFrames=int(c.flight.sum()))


def timing(c):
    d, parts = 'timing', []
    n, fps, h = c.n, c.fps, c.h
    if n > 1:
        ds = norm(np.diff(c.p, axis=0))
        energy = np.sqrt(np.mean(ds**2, axis=1)) * fps
        max_step = ds.max(axis=1)
        rot_step = np.max(quat_angle(c.q[1:], c.q[:-1]), axis=1) if c.q is not None else np.zeros(n-1)
    else:
        energy = max_step = rot_step = np.empty(0)
    c.motion = bool(len(energy) and (max(norm(c.p - c.p[0]).max(), 0.) > .003*h or (c.q is not None and np.max(quat_angle(c.q, c.q[:1])) > .018)))
    c.curve('motionEnergy', '关节步间速度 RMS', 'm/s', np.r_[np.nan, energy])
    c.curve('rootSpeed', '骨盆/根锚速度', 'm/s', norm(velocity(c.root, fps)) if n > 1 and c.base is not None else np.full(n, np.nan))
    c.metric(d, '步间关节 RMS 速度 P95', quant(energy, 95), 'm/s', '全身世界位置每步 RMS 速度，非焦耳；停顿、慢速或更低峰值本身不扣分。')
    c.metric(d, '运动量最大时刻', (1 + int(np.argmax(energy))) / fps if c.motion and len(energy) and max(energy) > .008*h else None, 's', '每步速度记在后一个采样时刻；不是作者意图中的发力点。')
    for role in ('pelvis', 'spine', 'leftHand', 'rightHand'):
        if role in c.roles and n >= 5:
            v = norm(velocity(centered_filter(c.p[:, c.roles[role]], round(.035*fps)), fps))
            label = {'pelvis':'骨盆世界速度', 'spine':'躯干世界速度', 'leftHand':'左手末端速度', 'rightHand':'右手末端速度'}[role]
            if c.rig == 'quadruped' and role.endswith('Hand'):
                label = ('左' if role.startswith('left') else '右') + '前足末端速度'
            c.curve(role+'Speed', label, 'm/s', v)
            c.metric(d, role + ' 世界峰速时刻', float(c.t[v.argmax()]) if v.max() > .04*h else None, 's', '同一时间轴的运动事件代理；不预设骨盆、躯干、手部的峰值顺序。')
    active = (max_step * fps > .025*h) | (rot_step * fps > .10)
    enough = c.motion and n >= 7 and fps >= 12 and c.dur >= .25 and active.sum() >= duration_width(.13, fps, 4)
    if enough:
        holds = (max_step < .00006*h) & (rot_step < .0002)
        short_holds = np.zeros(n - 1, bool)
        for a, b in runs(holds):
            # Only isolated repeated samples flanked by actual travel; sustained performance holds excluded.
            if a < 1 or b >= n-2 or (b-a+1)/fps > .09 or not (active[a-1] and active[b+1]):
                continue
            short_holds[a:b+1] = True
        incidence = float(short_holds.sum() / (active.sum() + short_holds.sum()))
        c.metric(d, '运动中孤立重复采样占比', incidence*100, '%', '只计 ≤90 ms 且两边均在运动的全身近乎精确重复；长停顿/端点停顿不计。')
        parts.append((risk(incidence, .035*c.factor, .32*c.factor), 1.))
        if incidence > .06*c.factor:
            c.spans(d, 'warning', np.r_[False,short_holds], np.r_[0.,short_holds.astype(float)], '', '运动中反复出现短暂停采',
                    lambda _: f'在动态区内 {incidence:.1%} 的步间样本近乎完全重复；可能是降帧或刻意顿帧。', '对照源帧率与定格意图；检查重复采样或错误的阶梯插值。')
        # Repetition alone does not define an ideal cadence. Restrict scoring to enough recurrent,
        # nearly steady travel; accelerations, starts/stops, or sparse foot events remain descriptive.
        cycles = []
        if c.cat == 'locomotion':
            for k in ('left', 'right'):
                if k in c.tracks:
                    starts = [a for a, _ in runs(c.tracks[k]['support']) if a > 0]
                    if len(starts) >= 4:
                        cycles.extend(np.diff(starts) / fps)
        cv = float(np.std(cycles) / np.mean(cycles)) if cycles else None
        if c.cat == 'locomotion':
            c.metric(d, '同侧接触周期变异', cv*100 if cv is not None else None, '% CV', '每侧至少4次可见新接触；变速/转向/刻意变拍时只供复核。')
        if cv is not None and c.base is not None and not c.in_place:
            root_v = velocity(centered_filter(c.root[:, (0,2)], round(.075*fps)), fps)
            avg = np.mean(root_v, axis=0)
            steady = norm(avg) > .10*h and rms(norm(root_v-avg)) < .20 * norm(avg)
            if steady:
                parts.append((.70*risk(cv, .22*c.factor, .65*c.factor), .5))
    c.finish(d, parts, '对可见运动中的抽样停顿计分；可重复的匀速步态才参与节奏比较。' if parts else '未见足够动态样本或片段过短；缺少事件/意图时不评价节奏好坏。')


def smoothness(c):
    d, parts = 'smoothness', []
    n, fps, h = c.n, c.fps, c.h
    c.curve('poseStep', '相邻姿态最大关节位移', 'm', np.r_[np.nan, norm(np.diff(c.p, axis=0)).max(axis=1)] if n > 1 else [np.nan])
    if not c.motion or n < 5 or c.dur < .14 or fps < 12:
        c.finish(d, [], '无可辨运动、采样过稀或相邻帧不足，不能从静止推断动作被平滑得好。')
        return
    v = np.diff(c.p, axis=0)
    a, b = v[:-1], v[1:]
    al, bl = norm(a), norm(b)
    # A severe singleton reverses immediately. A single high but one-directional speed is not a pop.
    cosine = np.sum(a*b, axis=-1) / np.maximum(al*bl, 1e-15)
    excursion = np.minimum(al, bl) * np.maximum(-cosine, 0.)
    rev = np.pad(excursion, [(1,1),(0,0)])
    pk = rev.max(axis=1)
    loc = rev.argmax(axis=1)
    c.curve('reversal', '单帧折返最大幅度', 'm', np.r_[np.nan, pk[1:-1], np.nan])
    c.metric(d, '单帧反向位移峰值', pk.max()*100, 'cm', 'min(前步长,后步长)×max(−方向余弦,0)，只取折返量，不处罚连续单向高速运动。')
    c.metric(d, '反向位移 P90', quant(pk[1:-1], 90)*100, 'cm', '各帧最坏关节；持续小抖和单帧大跳分别检测。')
    parts.extend([(risk(pk.max()/h, .020*c.factor, .14*c.factor), 1.), (risk(quant(pk[1:-1],90)/h, .004*c.factor, .035*c.factor), .7)])
    c.spans(d, 'warning', pk > .033*h*c.factor, pk, lambda i: c.names[loc[i]], '单帧位置折返',
            lambda i: f'前进后立即反向，关节折返量 {100*pk[i]:.1f} cm（{pk[i]/h:.1%}H）。', '叠看前后姿态和局部旋转；先区分撞击/有意顿帧，再修正跳点而非全段模糊。')
    if c.q is not None:
        step = np.degrees(quat_angle(c.q[1:], c.q[:-1]))
        across = np.degrees(quat_angle(c.q[2:], c.q[:-2]))
        # An uninterrupted spin may travel through >180° over two samples: chord shortening
        # alone is ambiguous. Require opposed body-frame angular increments to call it a reversal.
        rv = rotation_vector(c.q[:-1], c.q[1:])
        opposed = np.sum(rv[:-1]*rv[1:],axis=-1) < 0.
        backtrack = np.maximum(0., .5 * (step[1:] + step[:-1] - across)) * opposed
        ang = np.pad(backtrack, [(1,1),(0,0)])
        ak = ang.max(axis=1)
        aj = ang.argmax(axis=1)
        c.metric(d, '局部旋转单帧往返峰值', ak.max(), '°', '用最短四元数弧长；(前后两步角度之和−越过本帧的角度)/2；不惩罚 q 符号翻转。')
        parts.append((risk(ak.max(), 14*c.factor, 80*c.factor), 1.))
        # Strict structural gate, unlike a diagnostic speed or force spike: a sampled ≥100° out-and-back,
        # returning within 10° in two frames, with quiet same-joint flanks (≤12°), natural assets only.
        hard = np.zeros_like(ang, dtype=bool)
        if fps >= 24 and c.style == 'natural':
            hard[2:-2] = (opposed[1:-1] & (np.minimum(step[1:-2],step[2:-1]) >= 100.) & (across[1:-1] <= 10.) & (step[:-3] <= 12.) & (step[3:] <= 12.))
        if hard.any():
            hardang = np.where(hard, ang, 0.)
            c.spans(d, 'critical', hard.any(axis=1), hardang.max(axis=1), lambda i: c.names[hardang[i].argmax()], '已确认的单帧大角度往返',
                    lambda i: f'该局部通道在相邻平稳样本间单帧跳出又返回，往返角度 {hardang[i].max():.1f}°，相隔两帧姿态差 ≤10°。', '核对该帧源旋转/约束切换；若这是设计中的顿帧，可切换风格化并人工复核。')
            c.caps.append((59, '自然动作出现 ≥100° 单帧往返，且邻帧稳定、两步后回到原朝向附近。'))
        c.spans(d, 'warning', (ak > 22*c.factor) & ~hard.any(axis=1), ak, lambda i: c.names[aj[i]], '局部旋转短时折返',
                lambda i: f'姿态通道的单帧往返量为 {ak[i]:.1f}°。', '核对插值、原始旋转及预期重击；不要只平滑世界位置。')
    c.finish(d, parts, '由位移和可用局部旋转的折返量计算。未标注冲击/特效时普通峰值只作复核。')


def pose(c):
    d, parts = 'pose', []
    if c.rig not in ('quadruped', 'ambiguous-support'):
        for side, label in (('left','左'), ('right','右')):
            knee = c.roles.get(side+'Knee')
            foot = c.roles.get(side+'Foot', c.roles.get(side+'Toe'))
            if knee is None or foot is None or knee not in ancestors(foot, c.parents):
                continue
            upper = next((a for a in ancestors(knee, c.parents) if np.median(norm(c.p[:,a]-c.p[:,knee])) > .035*c.h), None)
            if upper is None:
                continue
            u, v = c.p[:,upper]-c.p[:,knee], c.p[:,foot]-c.p[:,knee]
            lengths = norm(u)*norm(v)
            valid = (norm(u) > .024*c.h) & (norm(v) > .024*c.h)
            degrees = np.full(c.n, np.nan)
            degrees[valid] = np.degrees(np.arccos(np.clip(np.sum(u[valid]*v[valid], axis=-1) / lengths[valid], -1, 1)))
            if not valid.any():
                continue
            c.metric(d, label+'膝最小夹角', quant(degrees, 0), '°', '髋侧−膝−踝中心线夹角；180°为伸直。只能测折叠，不能由距离判断反膝或解剖限位。')
            c.metric(d, label+'膝运动范围 P95−P05', quant(degrees,95)-quant(degrees,5), '°', '角色自身的角度分布，较小的活动范围不一定是缺陷。')
            if c.n >= 3 and valid.sum() >= .75*c.n:
                warn_at = 18./c.factor
                extreme = remove_short(valid & (degrees < warn_at), duration_width(.09,c.fps,2))
                lowest = np.nanmin(degrees[extreme]) if extreme.any() else warn_at
                parts.append((.85 * risk(warn_at-lowest, 0., warn_at-3.), 1.))
                c.spans(d, 'warning', extreme, np.nan_to_num(180-degrees), c.names[knee], label+'膝持续深折叠',
                        lambda i: f'腿段夹角低至 {degrees[i]:.1f}°，中心线接近折叠；不是已知角色的解剖限位。', '侧视检视膝与脚踝、是否穿插或刻意跪姿；以角色限位为准。')
    if 'head' in c.roles and 'pelvis' in c.roles:
        delta = c.p[:,c.roles['head']] - c.p[:,c.roles['pelvis']]
        ok = norm(delta) > .05*c.h
        if ok.any():
            tilt = np.degrees(np.arccos(np.clip(delta[ok,1] / norm(delta[ok]), -1, 1)))
            c.metric(d, '头盆轴倾角 P95', quant(tilt,95), '°', '与世界竖直的夹角，仅描述姿态；鞠躬、翻滚、水平躯干不据此扣分。')
    c.finish(d, parts, '只检查可辨腿链的持续极端折叠；未定义角色专属角限位或美术姿势基准。' if parts else '没有拓扑和长度可信的人形膝链，或采样不足；不臆测姿态好坏。')


def rotation_vector(a, b):
    """Shortest log of conjugate(a) times b, as a local rotation vector, radians."""
    a = a / np.maximum(norm(a)[...,None],1e-12)
    b = b / np.maximum(norm(b)[...,None],1e-12)
    av, aw = a[..., :3], a[..., 3:]
    bv, bw = b[..., :3], b[..., 3:]
    xyz = aw*bv - bw*av - np.cross(av,bv)
    w = (aw*bw).squeeze(-1) + np.sum(av*bv, axis=-1)
    xyz = np.where((w < 0)[...,None], -xyz, xyz)
    mag = norm(xyz)
    return xyz * (2 * np.arctan2(mag,np.abs(w)) / np.maximum(mag,1e-12))[...,None]


def loop(c):
    d = 'loop'
    if not c.loop:
        c.finish(d, [], '未声明循环；信号两端不必相同。')
        return
    if c.base is None or c.n < 5 or c.dur < .20 or c.fps < 8:
        c.finish(d, [], '缺少可信根锚、足够帧数或可分辨的接缝速度。')
        return
    # Compare both inclusive (last == first) and half-open sampling, using ONE convention for the entire rig.
    # Do not excuse a discontinuity by picking a different phase for each joint.
    a = c.rel[1] - c.rel[0]
    b = c.rel[-1] - c.rel[-2]
    raw = c.rel[0] - c.rel[-1]
    da, db = c.root[1]-c.root[0], c.root[-1]-c.root[-2]
    y = c.root[0,1] - c.root[-1,1]
    rel_error = [raw, raw - .5*(a+b)]
    yerr = [y, y - .5*(da[1]+db[1])]
    rv_gap = rv_step = None
    if c.q is not None:
        rv_gap = rotation_vector(c.q[-1], c.q[0])
        rv_step = .5*(rotation_vector(c.q[0],c.q[1]) + rotation_vector(c.q[-2], c.q[-1]))
    costs = [rms(norm(rel_error[k]))/c.h + abs(yerr[k])/c.h + (.1*rms(norm(rv_gap-k*rv_step)) if rv_gap is not None else 0.) for k in (0,1)]
    mode = int(costs[1] < costs[0])
    pose_err = float(max(norm(rel_error[mode]))) / c.h
    rate_err = max(norm((a-b)*c.fps)) / c.h
    root_dv = norm((da-db)*c.fps)
    parts = [(risk(pose_err,.017,.16),1.), (risk(rate_err,.18,1.65),.7), (risk(abs(yerr[mode])/c.h,.012,.10),.8), (risk(root_dv/c.h,.14,1.2),.7)]
    c.metric(d, '接缝取样解释', '首尾重复' if mode == 0 else '开区间（余一步）', '', '整套骨架统一选择闭合或欠一个正常步长的解释；不逐关节寻找最佳相位。')
    c.metric(d, '相对根姿态接缝·最坏', pose_err*c.h*100, 'cm', '根/骨盆相对位置；不要求有根运动的走跑首尾回到相同世界XZ。')
    c.metric(d, '相对根末端速度接缝·最坏', rate_err*c.h, 'm/s', '末两帧与首两帧的相对速度矢量差。')
    c.metric(d, '根锚速度矢量接缝', root_dv, 'm/s', '比较端点速度而非要求根位移为零；转弯循环请单独审阅累积航向。')
    c.metric(d, '水平根锚净位移', norm((c.root[-1]-c.root[0])[[0,2]]), 'm', '根运动交付可有意累积；此量本身不扣分。')
    if rv_gap is not None:
        angular = max(np.degrees(norm(rv_gap-mode*rv_step)))
        angular_dv = float(max(np.degrees(norm(rotation_vector(c.q[0],c.q[1])-rotation_vector(c.q[-2],c.q[-1]))) * c.fps))
        parts.extend([(risk(angular,5*c.factor,48*c.factor),.85), (risk(angular_dv,45*c.factor,330*c.factor),.55)])
        c.metric(d, '局部旋转接缝·最坏', angular, '°', '含局部朝向；不消去累积航向，非平移循环须人工确认。')
        c.metric(d, '局部角速度向量接缝·最坏', angular_dv, '°/s', '同一关节首/末两个步间的最短角增量（局部空间）之差；包括原地旋转及末端骨。')
    if max(v for v,_ in parts) > .22:
        c.issue(d, 'warning', c.n-1, c.n-1, c.names[int(np.argmax(norm(rel_error[mode])))], '末帧回到第 0 帧存在接缝',
                f'检查末帧 → 0；最坏相对姿态差 {pose_err*c.h*100:.1f} cm，根速度差 {root_dv:.2f} m/s。', '连播三个周期，分别对齐相对姿势、端点切线与根运动；保留有意的循环位移。')
    c.finish(d, parts, '循环启用；按相对根姿态、竖直闭合、端点速度和可用的局部旋转计分。')


def editability(c):
    d = 'editability'
    keys = c.s.get('keyStats') or {}
    for k,label in [('keyCount','源键数'), ('trackCount','源轨道数'), ('animatedJoints','有动画通道的关节'), ('uniqueTimes','源唯一键时刻')]:
        val = keys.get(k)
        c.metric(d,label, val if isinstance(val,(int,np.integer)) else None, '个', '来自源文件轨道统计，不按工作台重采样帧数计算。')
    k, tracks, u = (keys.get(x) for x in ('keyCount','trackCount','uniqueTimes'))
    if any(not isinstance(x,(int,np.integer)) or x <= 0 for x in (k,tracks,u)) or k < max(tracks,u) or k > tracks*u or c.dur <= 0 or u < 2:
        c.finish(d, [], '缺少/不相容的源键、轨道、唯一时刻统计，或时长不足；不推断原始键密度。')
        return
    rate = (k/tracks-1)/c.dur
    occupancy = k/(tracks*u)
    c.metric(d, '单轨平均源键间隔率', rate, '次/s', '(总键数/轨数−1)/时长；反映潜在重键成本，不是运行时开销。')
    c.metric(d, '源时刻平均占用', occupancy*100, '%', '总键数/(轨数×唯一键时刻数)；稠密同步键不等价于不合格。')
    burden = .65 * risk(rate,8,36) * (.65+.35*risk(occupancy,.30,.95))
    c.finish(d, [(burden,1.)], '源键整理负担代理，最多扣65分；不能知道约束、曲线控制器或实际修改时间。')
    if burden > .24:
        c.issue(d,'info',0,c.n-1,'','源键较密，检查交付用途', f'平均每轨每秒 {rate:.1f} 个键间隔；满帧运行时资产可能正是预期交付。', '若需动画师续修，保留控制源或试做保真减键并比较末端误差。')


def dominant_peak(speed, fps, scale):
    if len(speed) < 7 or speed.max() < .08*scale:
        return None
    i = int(np.argmax(speed))
    if i in (0,len(speed)-1):
        return None
    # Reject plateaus and ambiguous repeated events rather than invent a phase correspondence.
    wide_top = np.flatnonzero(speed >= .99*speed[i])
    if (wide_top[-1]-wide_top[0])/fps > .14:
        return None
    maxima = np.r_[False,(speed[1:-1] >= speed[:-2]) & (speed[1:-1] > speed[2:]),False]
    other = speed[maxima & (np.abs(np.arange(len(speed))-i) > .16*fps)]
    if other.size and other.max() > .83*speed[i] or speed[i] < 1.45*np.median(speed):
        return None
    return i


def fidelity(c, ref):
    d = 'fidelity'
    order, reason = reference_order(c.names,c.parents,c.p,ref,c.fps,c.h)
    if order is None:
        c.finish(d, [], reason)
        c.curve('referenceError','参考世界关节误差均值','m',np.full(c.n,np.nan))
        if ref is not None:
            c.warnings.append(reason)
        return
    rp = np.asarray(ref['positions'],dtype=float)[:,order]
    world_err = norm(c.p-rp)
    c.curve('referenceError','参考世界关节误差均值','m', world_err.mean(axis=1))
    mpjpe = float(world_err.mean())
    c.metric(d,'世界关节 MPJPE',mpjpe*100,'cm','所有帧/关节等量的绝对欧氏距离平均；不去首帧偏置、不做时间拟合。')
    parts = [(risk(mpjpe/c.h,.006,.095),1.)]
    if c.base is not None:
        refroot = rp[:,c.base]
        rel_err = norm(c.rel - (rp-refroot[:,None,:]))
        root_rms = rms(norm(c.root-refroot))
        root_traj = rms(norm((c.root-c.root[0])-(refroot-refroot[0])))
        er = rms(rel_err)
        c.metric(d,'根锚世界 RMS',root_rms*100,'cm','保留起点差及轨迹差；场景放置不同须先确认。')
        c.metric(d,'根锚净轨迹 RMS',root_traj*100,'cm','仅在这项诊断中减去各自起点；不抵消主要世界误差。')
        c.metric(d,'去根相对姿态 RMS',er*100,'cm','仅去同帧根平移，不去朝向或缩放；同名关节逐时比较。')
        parts.extend([(risk(root_rms/c.h,.012,.17),.8),(risk(er/c.h,.006,.09),1.)])
    ends = list(dict.fromkeys(c.roles[k] for k in ('leftHand','rightHand','leftToe','rightToe','leftFoot','rightFoot','head') if k in c.roles))
    if ends:
        eerr = world_err[:,ends]
        tip = float(np.percentile(eerr,95))
        c.metric(d,'末端世界误差 P95',tip*100,'cm','仅使用可辨的头、手与足端；不靠大量静态辅助关节稀释。')
        parts.append((risk(tip/c.h,.012,.16),1.))
    rq0 = ref.get('rotations')
    angular_frame = np.zeros(c.n)
    angular_worst = np.zeros(c.n,int)
    if c.q is not None and rq0 is not None:
        try:
            rq = np.asarray(rq0,dtype=float)
            good = rq.shape == c.q.shape and np.isfinite(rq).all() and np.all(np.abs(norm(rq)-1) <= .02)
        except (TypeError,ValueError,OverflowError):
            good = False
        if good:
            angles = np.degrees(quat_angle(c.q,rq[:,order]))
            angular_frame = angles.max(axis=1)
            angular_worst = angles.argmax(axis=1)
            armse = rms(angles)
            c.metric(d,'局部朝向 RMS',armse,'°','同名关节的最短角距离（双覆盖等价）；另以单帧最坏朝向保护短异常。')
            parts.extend([(risk(armse,2,22),.7),(.70*risk(angles.max(),12,95),.4)])
        else:
            c.warnings.append('参考局部旋转不可用；保真度只使用同轴位置。')
    # Inspect localized deviations even when the global average is very low.
    worst = world_err.max(axis=1)
    parts.append((.75*risk(worst.max()/c.h,.040,.23),.5))
    mix = np.maximum(worst/(.05*c.h), angular_frame/23.)
    def who(i):
        return c.names[angular_worst[i] if angular_frame[i]/23. > worst[i]/(.05*c.h) else world_err[i].argmax()]
    c.spans(d,'warning',mix>1.,mix,who,'同步参考出现局部偏差',lambda i:f'同帧最大世界关节误差 {100*worst[i]:.1f} cm；未使用配准或时间扭曲。','同时播放本段与参考，先查场景放置和关键事件，再核对局部姿态。')
    if c.base is not None:
        c.metric(d,'参考根锚关节',c.names[c.base],'','优先有位移或转动的根；当顶层只是静止包装节点时以骨盆作锚。')
    lag = peak_ratio = None
    lag_name = ''
    if ends and c.n >= 7 and c.fps >= 12:
        # Pick an identifiable reference event, not a candidate event chosen to minimize time error.
        candidates = []
        for j in ends:
            vref = norm(velocity(centered_filter(rp[:,j],round(.04*c.fps)),c.fps))
            at = dominant_peak(vref,c.fps,c.h)
            if at is not None:
                candidates.append((vref[at],j,at))
        if candidates:
            reference_peak, j, at = max(candidates)
            vc = norm(velocity(centered_filter(c.p[:,j],round(.04*c.fps)),c.fps))
            when = dominant_peak(vc,c.fps,c.h)
            if when is not None:
                lag = (when-at)/c.fps
                peak_ratio = vc[when]/reference_peak
                lag_name = c.names[j]
                parts.append((.70*risk(abs(lag),max(.045,1.1/c.fps),.32),.5))
    c.metric(d,'可辨主峰时差',lag*1000 if lag is not None else None,'ms',f'{lag_name or "无可唯一匹配末端事件"}；目标减参考，正值表示晚；重复峰/平台峰不估算时移。')
    c.metric(d,'可辨主峰速度保留率',100*peak_ratio if peak_ratio is not None else None,'%',f'{lag_name or "无可唯一匹配末端事件"}；目标峰速/参考峰速。同一动作事件的运动学对比，不是肌力或冲击力。')
    c.finish(d,parts,'同名同层级及骨长相容，同帧率/帧数，t=0 同步；只按名字重排，不重定向、相位搜索或动态时间规整。')


def evaluate(sample: dict, settings: dict, reference: dict | None = None) -> dict:
    """Evaluate one validated sample. The returned dictionary serializes with allow_nan=False."""
    c = Audit(sample, settings)
    integrity(c)
    assess_contact(c, settings)
    physics(c)
    timing(c)
    smoothness(c)
    pose(c)
    loop(c)
    editability(c)
    fidelity(c,reference)
    weights = {**BASE, **PROFILES.get(c.cat,{})}
    if not c.loop:
        weights['loop'] = 0
    if reference is None:
        weights['fidelity'] = 0
    if c.style == 'stylized' or c.cat == 'interaction':
        weights['physics'] = 0
    available = [k for k,v in c.dims.items() if v['score'] is not None and weights[k] > 0]
    total = sum(weights[k] for k in available)
    for k in available:
        c.dims[k]['weight'] = round(weights[k]/total, 8)
    coverage = total / sum(weights.values())
    raw = (sum(weights[k]*c.dims[k]['score'] for k in available)/total) if total else None
    limit = min(c.caps, key=lambda v:v[0]) if c.caps else None
    # A few descriptive metrics or a static pose do not license an overall animation score.
    gate = ''
    if c.n < 5 or c.dur < .20 or c.fps < 8:
        gate = '片段过短或采样过稀（至少5帧、0.20 s、8 fps）。'
    elif len([k for k in available if k != 'editability']) < 3 or coverage < .40:
        gate = '至少需要3个非键密度维度且覆盖≥40%，当前证据不足。'
    elif not c.motion and c.cat != 'idle' and 'fidelity' not in available:
        gate = '未测到可辨运动；未指定待机且无可比参考，不以静止代替高质量。'
    elif c.contact_gate:
        gate = c.contact_gate
    overall = None if gate else num(min(raw,limit[0]) if limit else raw,1)
    weak = sorted((k for k in available if k != 'editability' and c.dims[k]['score'] < 40), key=lambda k:c.dims[k]['score'])
    verdict = ('证据不足，建议人工复核' if overall is None else '检测到硬伤，优先修复' if limit else '优先排查' if overall < 60 else
               '局部高风险，优先复核：' + '、'.join(c.dims[k]['name'] for k in weak) if weak else
               '有风险，建议复核' if overall < 80 else '当前规则下低风险，仍需复核')
    if gate:
        c.warnings.append(gate)
    c.summary.update(frames=c.n,joints=c.j,fps=num(c.fps),duration=num(c.dur),category=c.cat,style=c.style,rigType=c.rig,
                     rootAnchor=c.names[c.base] if c.base is not None else None,
                     floorSource=c.floor_src,comMethod=c.cm_method,scaleMeters=num(c.h),gravity=num(c.gravity),loop=c.loop,
                     scoredDimensions=len(available),applicableDimensions=sum(v>0 for v in weights.values()),coverage=num(coverage),
                     profileWeights=weights,thresholds=dict(POLICY_NOTES),weakDimensions=weak,rawOverall=num(raw,1),cap=limit[0] if limit else None,capReason=limit[1] if limit else '',
                     overallReason=gate or ('加权均分与确定性硬伤上限取低。' if limit else '只汇总有证据的维度。'),
                     calibration='试用阈值 v1.1，合成正负对照回归；未用行业/实测人评留出集标定。H 为首帧角色尺寸（主取Y跨度，兼顾平卧/水平骨架）。',
                     aggregation='指标用分段线性风险0–1；维度分=100×(1−0.65×最大风险−0.35×加权平均风险)。总分按有证据维度重新归一化；缺项不作满分或零分。')
    def side_mask(side):
        arr = [v['support'] for k,v in c.tracks.items() if k.startswith(side)]
        return np.logical_or.reduce(arr).tolist() if arr else [False]*c.n
    limb_contacts = {LIMB[k]:v['support'].tolist() for k,v in c.tracks.items()}
    anchors = {LIMB[k]:v['anchors'].tolist() for k,v in c.tracks.items()}
    assessed = {LIMB[k]:v['assessed'].tolist() for k,v in c.tracks.items()}
    ground = {LIMB[k]:v['groundSupport'].tolist() for k,v in c.tracks.items()}
    order = {'critical':0,'warning':1,'info':2}
    c.issues.sort(key=lambda item:(order[item['severity']],item['start'],item['end'],item['dimension']))
    return dict(version=VERSION,overall=overall,verdict=verdict,dimensions=list(c.dims.values()),issues=c.issues,curves=c.curves,
                overlays=dict(com=c.com.round(6).tolist(),leftContact=side_mask('left'),rightContact=side_mask('right'),floorY=num(c.floor,7),roles=c.roles,
                              contactsByLimb=limb_contacts,anchorsByLimb=anchors,assessedByLimb=assessed,contactStates=c.contact_states,
                              groundSupportByLimb=ground),
                summary=c.summary,warnings=list(dict.fromkeys(c.warnings)))
