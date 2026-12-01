"""Small, labeled, synthetic contact audit. Not a generalization or real-motion leaderboard."""
from __future__ import annotations
from functools import lru_cache
from html import escape


def _fractions(counts):
    def frac(a,b): return round(a/b,4) if b else None
    a,b,c,d=counts['fixedCorrect'],counts['falseLock'],counts['expectedFixed'],counts['labeled']
    return dict(fixedPrecision=frac(a,a+b),fixedRecall=frac(a,c),falseLockRate=frac(b,d-c),
                abstentionRate=frac(counts['abstained'],d),pivotAnchorMatch=frac(counts['pivotAnchorCorrect'],counts['pivotPredictedFixed']))


def compare_frames(n, spans, overlays):
    """Denominator = labeled left/right foot × frame, independent of the duration of other clips.
    'Fixed' is the intended world anchor, NOT pressure/ground contact; sliding is not a negative support label.
    Abstained fixed frames are misses (to prevent 'reject all' from winning). Pivot match is conditional.
    """
    counts=dict(labeled=0,expectedFixed=0,fixedCorrect=0,falseLock=0,abstained=0,pivotAnchorCorrect=0,pivotPredictedFixed=0)
    labels={s:[None]*n for s in ('left','right')}
    for row in spans:
        side,lo,hi=row['side'],row['start'],row['end']
        if not (side in labels and 0<=lo<=hi<n) or any(labels[side][i] is not None for i in range(lo,hi+1)):
            raise ValueError('诊断夹具的参考窗冲突或越界')
        for i in range(lo,hi+1): labels[side][i]=row
    states=overlays.get('contactStates') or {}; anchors=overlays.get('anchorsByLimb') or {}; roles=overlays.get('roles') or {}
    # Summarize disagreements by contiguous windows; no per-frame accuracy on unlabeled samples.
    windows=[]
    for side,truth in labels.items():
        estimated=states.get(side)
        if not isinstance(estimated,list) or len(estimated)!=n: raise ValueError('新版接触状态与夹具长度不匹配。')
        actual_anchors=anchors.get(side+'Foot',[-1]*n); last=None
        for f,row in enumerate(truth):
            if row is None:
                last=None; continue
            want=row['state'] in ('plant','pivot'); st=estimated[f]; predicted=st in ('plant','pivot')
            counts['labeled']+=1;counts['expectedFixed']+=int(want);counts['fixedCorrect']+=int(want and predicted)
            counts['falseLock']+=int(not want and predicted);counts['abstained']+=int(st in ('ambiguous','unknown'))
            if row['state']=='pivot' and predicted:
                counts['pivotPredictedFixed']+=1
                counts['pivotAnchorCorrect']+=int(roles.get(side+('Toe' if row['anchor']=='toe' else 'Foot'),-2)==actual_anchors[f])
            kind=('不该锁却锁了' if predicted and not want else '应锁但未判定' if want and not predicted else None)
            if kind:
                if last and (last['kind'],last['prediction'],last['truth'])==(kind,st,row['state']): last['end']=f
                else:
                    last=dict(side=side,start=f,end=f,kind=kind,prediction=st,truth=row['state']);windows.append(last)
            else:last=None
    return {'counts':counts,**_fractions(counts),'windows':windows}


@lru_cache(maxsize=1)
def audit():
    from .engine import VERSION
    from .server import case_run
    from .suite import CASES, case_spans
    rows=[];totals={}
    def foot_score(d):return next(x for x in d['report']['dimensions'] if x['id']=='contact')['score']
    for k,title,*_ in CASES:
        truth=case_spans(k)
        if not truth: continue
        auto,tag=case_run(k),case_run(k,'annotated');r=auto['report'];n=len(auto['sample']['positions'])
        measured=compare_frames(n,truth,r['overlays']);c=measured['counts']
        for key,val in c.items():totals[key]=totals.get(key,0)+val
        rows.append({'case':k,'title':title,'frames':n,'autoScore':foot_score(auto),'annotatedScore':foot_score(tag),
                     'autoOverall':r['overall'],'annotatedOverall':tag['report']['overall'],
                     'autoAssessedFraction':r['summary']['contactAssessment']['assessedFraction'],
                     'annotatedAssessedFraction':tag['report']['summary']['contactAssessment']['assessedFraction'],**measured})
    return {'version':VERSION,'unit':'labeled-foot-frame','cases':rows,'micro':{'counts':totals,**_fractions(totals)} if totals else None,
            'note':'参考来自合成作者的固定/非固定支点意图，不是测力；仅计有作者标签的足×帧。相邻帧相关，不能当成独立真实视频。'}


def view():
    data=audit(); rate=lambda x: 'N/A' if x is None else f'{100*x:.1f}%'
    score=lambda x:'N/A' if x is None else f'{x:g}'
    body=[]
    for r in data['cases']:
        k=escape(r['case']); c=r['counts']; wins=r['windows']; detail='；'.join(('左' if w['side']=='left' else '右')+f" F{w['start']}–{w['end']}：{w['kind']}（{w['prediction']}）" for w in wins[:12]); detail+=(f'；另有 {len(wins)-12} 窗' if len(wins)>12 else '')
        auto_note=' · 整段 N/A' if r['autoOverall'] is None else ''
        body.append(f'''<tr><td><a href="/?case={k}">{escape(r['title'])}</a></td><td>{c['labeled']}</td><td>{score(r['autoScore'])}{auto_note}<br><em>实评 {rate(r['autoAssessedFraction'])}</em></td><td><a href="/?case={k}&amp;contact=annotated">{score(r['annotatedScore'])}</a><br><em>实评 {rate(r['annotatedAssessedFraction'])}</em></td><td>{c['falseLock']}</td><td>{c['expectedFixed']-c['fixedCorrect']}</td><td>{rate(r['abstentionRate'])}</td><td>{rate(r['pivotAnchorMatch'])}</td></tr>''')
        if detail:body.append(f'<tr><td colspan="8"><details><summary>查看与作者意图不符的帧窗</summary><p>{escape(detail)}</p></details></td></tr>')
    m=data['micro'] or {};c=m.get('counts',{}); cards=''.join(f'<article><b>{escape(t)}</b><strong>{escape(v)}</strong></article>' for t,v in [('配对样本',str(len(data['cases']))),('有标注足帧',str(c.get('labeled',0))),('固定段查全率',rate(m.get('fixedRecall'))),('非固定段误锁率',rate(m.get('falseLockRate')))])
    return '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>足地规则验证 · MotionBench</title><link rel="icon" href="/static/brand.svg"><style>
    *{box-sizing:border-box}body{margin:0;background:#f5f6f8;color:#202635;font:15px/1.7 system-ui,'Microsoft YaHei',sans-serif}main{max-width:1100px;margin:auto;padding:24px clamp(16px,4vw,55px) 56px}nav{display:flex;justify-content:space-between;border-bottom:1px solid #ccd2df;padding-bottom:16px}a{color:#5041a5}small{display:block;color:#736b90;letter-spacing:.13em;margin-top:32px;font-weight:650}h1{font-size:clamp(28px,5vw,42px);line-height:1.2;margin:8px 0}h2{font-size:21px;margin-top:32px}.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(143px,1fr));gap:10px;margin:20px 0}article,.scroll{background:white;border:1px solid #d7dce6;border-radius:9px;padding:13px}article b{font-size:12px;color:#676e7d}article strong{display:block;font-size:26px}table{border-collapse:collapse;min-width:650px;width:100%;font-size:13px}th,td{text-align:left;padding:9px 6px;border-bottom:1px solid #e6e8ef}th{color:#53586c}.scroll{overflow:auto;padding:10px}details{font-size:12px;color:#575f6b}summary{cursor:pointer}footer{color:#65707c;margin-top:24px}</style><main><nav><a href="/cases">← 基准样本</a><a href="/spec">评测规范</a></nav><small>CONTACT PROTOCOL / LAB</small><h1>足地规则验证</h1><p>在同一份采样上先盲测，再用作者事先定义的支点帧窗复测。两栏的区别是证据，不是换了一条动画。</p><div class="stats">'''+cards+'''</div><div class="scroll"><table><thead><tr><th>合成对照题</th><th>标注足帧</th><th>自动足地分</th><th>按作者标注</th><th>误锁足帧</th><th>漏判足帧</th><th>有标注帧中拒判</th><th>转轴选对支点</th></tr></thead><tbody>'''+''.join(body)+'''</tbody></table></div><h2>怎样读这些数</h2><ul><li>一只脚的一个采样帧记作一个足帧。标注“踩实、转轴”表示该支点应固定；“主动滑、摆动”都不该被当成固定世界锚。滑行可以承重，不等于飞行。</li><li>误锁率 = 非固定标注中被自动判为固定的比例；查全率 = 固定标注中被自动识别为固定的比例。拒判不算误锁，但在应固定的帧上算漏判。不能靠什么都不判换取高查全率。转轴支点命中率只在作者标为转轴且自动判为固定的足帧上统计；没有交集记 N/A。</li><li>一模一样的骨骼轨迹可以有不同表演意图。对比“主动滑”和“实际拖脚”，自动结果应相同；作者标注的改变是独立证据。足地分检验所选支点有没有漂移，<b>不是</b>接触分类准确率。</li><li>帧是相关的；这是规则回归，不是行业准确率，也不是拉丁舞实片的真值。未标的真实动作不进入本表。</li></ul><footer><a href="/api/contact-validation">完整计数与帧窗（JSON）</a> · <a href="/api/benchmark-suite.zip">下载 BVH 与区间标注</a></footer></main></html>'''
