"""POST-SCAN grader: replay the frozen historical, anatomy-specific oracle, not the scanner.
Inside Blender: -b CHECKED.blend --python-exit-code 1 --python THIS -- PILOT_ROOT
The old report only listed four example pairs, so retain all its face IDs without rewriting it.
"""
import ast
import hashlib
import json
from pathlib import Path
import sys


def main():
    pilot=Path(sys.argv[sys.argv.index('--')+1]).resolve(); root=Path(__file__).resolve().parents[2]
    for n in ('character_full','opaque_full','six_full'):
        if not (pilot/n/'scan.json').is_file():raise ValueError('Both blind reports and the nonhuman fixture must already be frozen')
    old=root/'work/mujoco_trial/rabbit_hand_check/probe.py'; hist=old.with_name('report.json');dest=pilot/'grader/reference'
    if hashlib.sha256(old.read_bytes()).hexdigest()!='de214bc04174f0fe0b41ddf2f1fec5a35f230cb141175be704d79c60efebe2d2':
        raise ValueError('Changed historical evaluator; do not blindly execute it')
    if hashlib.sha256(hist.read_bytes()).hexdigest()!='bb33625ce9c6efea6021f909223c59580a9c4fd609ffafa9e11db6c1270bb0a2':raise ValueError('Historical report changed')
    # The frozen prefix initializes the original DCC/index mapping and defines audit();
    # omit the original __main__-style writer (it would overwrite the historical report).
    tree=ast.parse(old.read_text(encoding='utf8'));stop=next(i for i,n in enumerate(tree.body) if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='qa');tree.body=tree.body[:stop];ctx={'__file__':str(old),'__name__':'frozen_evaluator'};exec(compile(tree,str(old),'exec'),ctx)
    expected=json.loads(hist.read_text()); full={}
    for t in expected['frames']:
        _,hits,stats=ctx['audit'](ctx['B'][int(t)])
        # The old in-memory examples are tuples; JSON serialized them as lists.
        if json.loads(json.dumps(stats))!=expected['frames'][t]['B']:
            raise ValueError(f'Historical oracle did not reproduce at {t}: {stats}')
        full[t]=[list(x[:2]) for x in hits]
    dest.mkdir(parents=True,exist_ok=False);(dest/'report.json').write_bytes(hist.read_bytes());(dest/'oracle_face_ids.json').write_text(json.dumps(full),encoding='utf8');print('independent expected hits', {t:len(x) for t,x in full.items()})

if __name__=='__main__':main()
