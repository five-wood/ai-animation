"""Small deterministic diagnostic suite. It is not a production benchmark population."""
from __future__ import annotations
from functools import lru_cache
from io import BytesIO
from zipfile import ZipFile, ZIP_DEFLATED, ZipInfo
import json
from . import demo

CASES = [
    ('wave','干净挥手',None,None,'performance',False,'对照：左右脚从头到尾保持位置；没有设置真实地面反力。',[]),
    ('slide','支撑脚平移','slide','wave','performance',False,'水平平移 0.26 m，脚仍靠近地面。',[{'event':'滑步注入窗','frames':[23,47]}]),
    ('pop','单帧手臂跳变','pop','wave','performance',False,'右上臂在第 53 帧额外旋转 1.85 rad，下一帧恢复。',[{'event':'右上臂跳变','frames':[53,53]}]),
    ('flight','已知重力的腾空段','flight',None,'jump',False,'只验证 36–60 帧之间的质心弧线（g=9.81）；起落瞬间是人为边界，没有真实腿部缓冲，不能当上线动作。',[{'event':'解析抛物线','frames':[36,60]}]),
    ('hover','腾空顶点削平','hover','flight','jump',False,'把相同飞行轨迹截在 0.45 m，使无支撑期出现非弹道平台。',[{'event':'腾空高度被截断','frames':[41,55]}]),
    ('seam','循环接缝错位','seam','wave','performance',True,'最后 0.6 秒逐渐改变右臂朝向，首尾局部姿态不再相同。',[{'event':'接缝错位','frames':[102,120]}]),
    ('mixed','组合缺陷（首页练习）',None,'wave','performance',False,'滑步、支撑中断和孤立手臂跳帧混合。',[{'event':'滑步','frames':[23,47]},{'event':'手臂跳变','frames':[53,53]},{'event':'架空','frames':[64,88]}]),
    ('toe-pivot','短腿转身 · 固定脚尖','toe-pivot',None,'performance',False,
     '左脚尖 LeftToeBase 固定在同一世界点，转身 140°；脚踝扫过约 19.7 cm，右足离地。评的是脚尖，不是移动的脚踝。',
     [{'event':'左脚尖转轴','frames':[12,108]}]),
    ('pivot-drift','同一转身 · 支点漂移','pivot-drift','toe-pivot','performance',False,
     '与固定脚尖版逐帧同姿态、同转角，仅在转身中给根加 16 cm 水平位移。即使脚在旋转，左脚尖漂移也不应获豁免。',
     [{'event':'左脚尖漂移 16 cm','frames':[36,78]}]),
    ('low-step','短腿换步 · 贴地摆动','low-step',None,'performance',False,
     '骨盆不平移；两脚交替挪步各 14 cm，摆动时只抬高 1.6 cm，另一脚守住支点。贴近地面不代表正在承重。',
     [{'event':'右足低摆','frames':[13,41]},{'event':'左足低摆','frames':[79,107]}]),
    ('active-glide','贴地舞步 · 主动滑行','active-glide',None,'performance',False,
     '在换步间隙，左脚贴地滑行 12 cm，右脚支撑。与「支撑脚拖移」运动通道相同；作者在此明确允许滑行，单看骨架不能证明意图。',
     [{'event':'左脚主动滑行 12 cm','frames':[48,72]}]),
    ('plant-drag','贴地舞步 · 支撑脚拖移','plant-drag','low-step','performance',False,
     '换步意图仍要求中段左脚尖固定，却从干净换步额外拖出 12 cm；稍后随左脚换步收回。位置与主动滑行版完全相同，此处作者要求锁脚。',
     [{'event':'应定住的左脚尖拖移 12 cm','frames':[48,72]}]),
]

SUITE_VERSION = '1.1'


def case_spans(slug):
    """Independent authored intent in inclusive, original 30 Hz sample frames.

    These labels never come from an evaluated report. Return fresh objects so a
    caller's partial annotation experiment cannot change the downloadable truth.
    The legacy suite and production assets have no such bundled annotations.
    """
    if slug in ('toe-pivot', 'pivot-drift'):
        rows = [('left','plant',0,11), ('left','pivot',12,108), ('left','plant',109,120),
                ('right','swing',0,120)]
    elif slug in ('low-step', 'active-glide', 'plant-drag'):
        left = ([('plant',0,47), ('glide',48,72), ('plant',73,78)] if slug=='active-glide'
                else [('plant',0,78)])
        rows = [('left', *span) for span in [*left, ('swing',79,107), ('plant',108,120)]]
        rows += [('right','plant',0,12), ('right','swing',13,41), ('right','plant',42,120)]
    else:
        return []
    return [dict(side=side, state=state, start=start, end=end, anchor='toe')
            for side, state, start, end in rows]


def manifest():
    cases = []
    for k,title,variant,ref,category,loop,note,events in CASES:
        c = dict(file=k+'.bvh', title=title, reference=ref+'.bvh' if ref else None,
                 category=category, loop=loop, instructions=note, events=events,
                 rig='short-legs' if variant in demo.SHORT_CASES else 'wave', frames=demo.T)
        spans = case_spans(k)
        if spans:
            c['contactSpans'] = spans
        cases.append(c)
    return {'name':'MotionBench · 可复现诊断小样','version':SUITE_VERSION,'license':'本项目为评测生成的合成数据，可在本项目中使用和修改。',
            'units':'cm','up':'Y','fps':demo.FPS,'frameConvention':'0-based, inclusive','groundMeters':0,
            'contactSpanSource':'仅这批合成舞步有作者指定的接触意图；不是测力、自动识别或生产素材真值。',
            'cases':cases}


@lru_cache(maxsize=1)
def archive():
    out=BytesIO()
    with ZipFile(out,'w') as z:
        def put(name,s):
            i=ZipInfo(name,(2020,1,1,0,0,0)); i.compress_type=ZIP_DEFLATED; z.writestr(i,s.encode('utf8'))
        put('manifest.json',json.dumps(manifest(),indent=2,ensure_ascii=False))
        put('README.txt',f'MotionBench 小样套件 / v{SUITE_VERSION}\n\n'
            '逐个导入 BVH：厘米、Y-up、30 fps、地面 0 m。manifest.json 给出绑定、参考和动作意图；帧号从 0 起，两端均含。\n'
            '把配对参考放在「同步参考动作」而不是主文件框。wave 对 slide/pop/seam，flight 对 hover；不同身材不互作参考。\n'
            'toe-pivot 对 pivot-drift：整个人绕固定左脚尖转，不要误把移动的脚踝当作支点。故障版只有支点横移。\n'
            'low-step 对 plant-drag：区分低摆与支撑期拖脚。active-glide 与 plant-drag 逐帧相同，但作者对滑行的意图相反。\n'
            '下载的 contactSpans 是合成夹具的作者意图（anchor=toe 指 Left/RightToeBase），不是自动评分的输入真值。先用 auto，\n'
            '再在同一 30 fps 时间轴上用 annotated + contactSpans 对照。任一侧未标的帧都是未知，不代表着地或腾空。\n'
            '该清单不为上传动画提供真值，不替代实际测力、项目标定或独立盲评。\n')
        for k,_,variant,*_rest in CASES: put(k+'.bvh',demo.bvh(k=='mixed',variant))
    return out.getvalue()
