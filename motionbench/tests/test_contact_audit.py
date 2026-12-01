"""Counter sanity: never award abstentions as correct support, never penalize unannotated time."""
import unittest
from motionbench.contact_validation import compare_frames


class ContactAuditCounts(unittest.TestCase):
    def test_predicted_fixed_vs_authored_fixed_anchor_intent(self):
        labels=[dict(side='left',start=0,end=2,state='pivot',anchor='toe'),dict(side='right',start=0,end=1,state='glide',anchor='foot')]
        ov={'contactStates':{'left':['pivot','unknown','plant','swing'],'right':['plant','ambiguous','plant','plant']},
            'roles':{'leftToe':2,'leftFoot':1},'anchorsByLimb':{'leftFoot':[2,-1,1,-1]}}
        r=compare_frames(4,labels,ov); self.assertEqual(r['counts'],dict(labeled=5,expectedFixed=3,fixedCorrect=2,falseLock=1,abstained=2,pivotAnchorCorrect=1,pivotPredictedFixed=2))
        self.assertEqual(r['fixedRecall'],.6667); self.assertEqual(r['falseLockRate'],.5); self.assertEqual(r['pivotAnchorMatch'],.5)
        self.assertEqual({(w['side'],w['start'],w['end']) for w in r['windows']},{('left',1,1),('right',0,0)})

    def test_empty_or_unmeasurable_is_not_one_hundred(self):
        r=compare_frames(3,[],{'contactStates':{'left':['unknown']*3,'right':['unknown']*3}})
        self.assertIsNone(r['fixedPrecision']);self.assertIsNone(r['abstentionRate']);self.assertIsNone(r['falseLockRate'])
