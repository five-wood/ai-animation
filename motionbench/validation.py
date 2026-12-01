"""Boundary of the local evaluator: meters, world Y-up, seconds, local xyzw."""
from __future__ import annotations
import math
import numpy as np

MAX_BODY = 40 * 1024 * 1024
MAX_FRAMES, MAX_JOINTS, MAX_POSES = 1801, 256, 150000
CATEGORIES = {'general', 'locomotion', 'jump', 'performance', 'idle', 'interaction'}


class Invalid(ValueError):
    pass


def text(v, label, maximum=200, empty=False):
    if not isinstance(v, str) or len(v) > maximum or (not v.strip() and not empty):
        raise Invalid(f'{label}必须是最长 {maximum} 个字符的文本。')
    return v.strip()


def number(v, lo, hi, label):
    if type(v) not in (int, float) or not math.isfinite(v) or not lo <= v <= hi:
        raise Invalid(f'{label}必须是 {lo:g}–{hi:g} 之间的有限数值。')
    return float(v)


MAX_CONTACT_SPANS = 512


def contact_spans(mode, spans, frames=None):
    """Canonical intervals: per-side, inclusive frame indices in this specific sampling."""
    if mode not in ('auto','annotated'):
        raise Invalid('接触模式须为自动推断或人工标注。')
    if not isinstance(spans,list) or len(spans)>MAX_CONTACT_SPANS:
        raise Invalid(f'接触标注须为数组，每段动作至多 {MAX_CONTACT_SPANS} 个区间。')
    if mode=='auto' and spans:
        raise Invalid('自动模式不接受人工区间；请切换为标注复评或清空区间。')
    if mode=='annotated' and not spans:
        raise Invalid('人工模式至少需要一个明确标注的区间；未标的帧保持未知。')
    end_limit=MAX_FRAMES if frames is None else frames
    rows=[]
    for i,row in enumerate(spans,1):
        if not isinstance(row,dict): raise Invalid(f'第 {i} 项标注格式错误。')
        side,state=row.get('side'),row.get('state'); a,b=row.get('start'),row.get('end')
        anchor=row.get('anchor','toe' if state=='pivot' else 'foot')
        if side not in ('left','right') or state not in ('plant','pivot','glide','swing') or anchor not in ('foot','toe'):
            raise Invalid(f'第 {i} 项须指定左右脚、接触类型和有效支点。')
        if not (type(a) is int and type(b) is int and 0<=a<=b<end_limit):
            raise Invalid(f'第 {i} 项帧窗越界或倒序；须为 0–{end_limit-1} 的整数，含两端。')
        rows.append(dict(side=side,state=state,anchor=anchor,start=a,end=b))
    rows.sort(key=lambda r:(r['side'],r['start'],r['end']))
    out=[]
    for row in rows:
        prev=out[-1] if out and row['side']==out[-1]['side'] else None
        if prev and row['start']<=prev['end']: raise Invalid('同一只脚的标注区间不能重叠；左右脚可以同时标注。')
        # Splitting one declared stance into adjacent identical labels cannot reset its drift anchor.
        if prev and row['start']==prev['end']+1 and (row['state'],row['anchor'])==(prev['state'],prev['anchor']):
            prev['end']=row['end']
        else: out.append(row)
    return out


def settings(raw, frames=None):
    if not isinstance(raw, dict):
        raise Invalid('评测设置必须是对象。')
    c, st = raw.get('category', 'general'), raw.get('style', 'natural')
    if not isinstance(c, str) or c not in CATEGORIES or st not in ('natural', 'stylized'):
        raise Invalid('未知的动作类型或风格。')
    loop = raw.get('loop', False)
    if type(loop) is not bool:
        raise Invalid('循环标记必须是布尔值。')
    fl = raw.get('floorY')
    mode=raw.get('contactMode','auto')
    return dict(category=c, style=st, loop=loop, gravity=number(raw.get('gravity', 9.81), .1, 100, '重力'),
                floorY=None if fl is None else number(fl, -10000, 10000, '地面高度'),
                contactMode=mode,contactSpans=contact_spans(mode, raw.get('contactSpans',[]), frames))


def _vectors(raw, shape, label):
    if not isinstance(raw, list) or len(raw) != shape[0]:
        raise Invalid(f'{label}的帧数不匹配。')
    try:
        arr = np.asarray(raw)
        if arr.shape != shape or arr.dtype.kind not in 'ifu':
            raise Invalid(f'{label}维度或元素类型错误，预期 {shape}。')
        arr = arr.astype(np.float64, copy=False)
    except (TypeError, ValueError, OverflowError) as ex:
        raise Invalid(f'{label}不是有效的矩形数值数组，预期 {shape}。') from ex
    if not np.isfinite(arr).all() or np.max(np.abs(arr)) > 100000:
        raise Invalid(f'{label}含非有限数或数值过大，请确认单位/导出设置。')
    return arr


def sample(raw):
    if not isinstance(raw, dict):
        raise Invalid('请上传并选择一个可采样的动画片段。')
    names, parents, pos = (raw.get(k) for k in ('names','parents','positions'))
    if not isinstance(names, list) or not 2 <= len(names) <= MAX_JOINTS:
        raise Invalid(f'需要 2–{MAX_JOINTS} 个骨骼节点。')
    j = len(names)
    names = [text(n, '关节名', 256) for n in names]
    if not isinstance(parents, list) or len(parents) != j or any(type(p) is not int or not -1 <= p < j for p in parents):
        raise Invalid('父关节表与骨架不匹配。')
    for i in range(j):
        seen = set()
        while i != -1:
            if i in seen:
                raise Invalid('骨架存在父子循环。')
            seen.add(i); i = parents[i]
    if not isinstance(pos, list) or not 3 <= len(pos) <= MAX_FRAMES or len(pos) * j > MAX_POSES:
        raise Invalid(f'片段需 3–{MAX_FRAMES} 帧，帧数 × 骨骼数不超过 {MAX_POSES}。请降低采样率或裁短片段。')
    t = len(pos)
    _vectors(pos, (t,j,3), '关节位置')
    result = dict(name=text(raw.get('name', '未命名资产'), '资产名', 300), clip=text(raw.get('clip', '动作'), '片段名', 300),
                  fps=number(raw.get('fps'), .1, 300, '采样帧率'), names=names, parents=parents, positions=pos)
    if raw.get('rotations') is not None:
        r = _vectors(raw['rotations'], (t,j,4), '局部四元数')
        if np.max(np.abs(np.linalg.norm(r,axis=2)-1)) > .02:
            raise Invalid('局部旋转不是单位四元数，无法安全评估。')
        result['rotations'] = raw['rotations']
    if isinstance(raw.get('source'),dict):
        src=raw['source']; info={}
        for k in ('format','unit','up'):
            if isinstance(src.get(k),str): info[k]=text(src[k],'采样来源',32)
        for k,lo,hi in [('metersPerUnit',1e-12,1e8),('requestedFps',.1,300),('durationSeconds',1e-6,36000)]:
            if k in src: info[k]=number(src[k],lo,hi,'采样信息 '+k)
        result['source']=info
    if isinstance(raw.get('roles'), dict):
        result['roles'] = {k:v for k,v in raw['roles'].items() if isinstance(k,str) and len(k)<=32 and type(v) is int and 0<=v<j}
    if isinstance(raw.get('keyStats'), dict):
        ks = raw['keyStats']; result['keyStats'] = {k:ks[k] for k in ('keyCount','trackCount','animatedJoints','uniqueTimes') if type(ks.get(k)) is int and 0 <= ks[k] <= 100000000}
    if isinstance(raw.get('warnings'), list):
        result['warnings'] = [s[:500] for s in raw['warnings'][:12] if isinstance(s,str)]
    return result


def review(raw):
    if not isinstance(raw, dict) or raw.get('decision') not in ('unreviewed','pass','repair','redo'):
        raise Invalid('请选择未复核、可用、需修或重做。')
    minutes = raw.get('minutes')
    return dict(decision=raw['decision'], minutes=None if minutes is None else number(minutes,0,100000,'修复分钟数'),
                note=text(raw.get('note',''), '复核记录', 2000, empty=True))
