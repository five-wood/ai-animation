"""Read-only comparison of already saved reports (no rescore). python -m motionbench.compare_contact OLD_ID NEW_ID"""
from __future__ import annotations
import argparse,json
from pathlib import Path
from .server import get_report


def brief(row):
    r=row['report'];c=next(d for d in r['dimensions'] if d['id']=='contact');sm=r.get('summary',{}); a=sm.get('contactAssessment') or {}
    old_masks=r['overlays'].get('contactsByLimb',{})
    return dict(id=row['id'],parentId=row.get('parentId'),version=r.get('version'),mode=row['settings'].get('contactMode','auto'),
                overall=r.get('overall'),verdict=r.get('verdict'),contactScore=c['score'],contactReason=c['reason'],
                candidate=r['input']['candidate'],reference=r['input']['reference'],
                assessedFraction=a.get('assessedFraction'),labeledFraction=a.get('labeledFraction'),
                ambiguousFraction=a.get('ambiguousFraction'),assessmentNote=a.get('note'),
                footMasks={k:{'positive':sum(v),'frames':len(v)} for k,v in old_masks.items()},
                metrics=c['metrics'],settings=row['settings'],issues=[i for i in r['issues'] if i['dimension']=='contact'])


def compare(old,new):
    a,b=brief(old),brief(new)
    same_sample=a['candidate']['sha256']==b['candidate']['sha256']
    same_reference=(a['reference'] or {}).get('sha256')==(b['reference'] or {}).get('sha256')
    return {'sampleIdentical':same_sample,'referenceIdentical':same_reference,
            'interpretation':'同输入的评测变化不是修复效果。v1.0 的低位候选覆盖不等于 v1.1 的可计分覆盖；没有支撑真值不能断言哪版更准。',
            'before':a,'after':b}


def main():
    p=argparse.ArgumentParser(description='只读对比两份已保存报告的足地证据和评分口径。不重算，不改库。');p.add_argument('before');p.add_argument('after');p.add_argument('--out');args=p.parse_args()
    out=json.dumps(compare(get_report(args.before),get_report(args.after)),ensure_ascii=False,indent=2,allow_nan=False)
    if args.out:
        dest=Path(args.out); dest.parent.mkdir(parents=True,exist_ok=True)
        # This tool never replaces an existing user report.
        with dest.open('x',encoding='utf8') as f:f.write(out+'\n')
        print(dest)
    else:print(out)

if __name__=='__main__': main()
