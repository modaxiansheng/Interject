"""Materialize one single-perturbation task at a time with upstream code, no simulator."""
import sys,contextlib,io,csv,json,hashlib,collections,yaml,re
from pathlib import Path
root=Path(sys.argv[1]).resolve()
up=root/'upstream'
sys.path.insert(0,str(up))
from perturbation import BDDLCombinedPerturbator,PerturbFlags
config=yaml.safe_load((up/'evaluation_config.yaml').read_text())
codes={k:str(up/v) for k,v in config['ood_task_configs'].items()}
assert all(Path(f).exists() for f in codes.values())
base=root/'generated'
base.mkdir(exist_ok=True)
# Upstream fe3b7f80a37a removed a key while removing the short-cabinet variants.
# Restore the one identifier from the published preceding file. Retain all current values.
bad=Path(codes['object']).read_bytes()
assert bad.count(b'    :\r\n')==1
# A historical file check established the missing wooden_cabinet identifier.
fallback=root/'ood_object_fixed.yaml'
fallback.write_bytes(bad.replace(b'    :\r\n',b'    wooden_cabinet:\r\n'))
codes['object']=str(fallback)
# Follow the syntax of the other 37 tasks; preserve all predicate arguments.
bad=Path(codes['task']).read_bytes()
assert bad.count(b'goal: (On akita_black_bowl_2 plate_1))')==2 and bad.count(b'goal: And (Turnon flat_stove_1)')==1
q=root/'ood_task_fixed.yaml'
q.write_bytes(bad.replace(b'goal: (On akita_black_bowl_2 plate_1))',b'goal: (And (On akita_black_bowl_2 plate_1))').replace(b'goal: And (Turnon flat_stove_1)',b'goal: (And (Turnon flat_stove_1)'))
codes['task']=str(q)
meta=[]
for k,suffix in config['perturbation_mapping'].items():
 for suite in ('libero_goal','libero_object','libero_spatial','libero_10'):
    group=suite+'_'+suffix
    dest=base/group;dest.mkdir(exist_ok=True)
    for p in sorted((up/'libero/libero/bddl_files'/suite).glob('*.bddl')):
        import random
        random.seed(28)  # upstream swap uses the module RNG
        raw=p.read_text()
        with contextlib.redirect_stdout(io.StringIO()) as log:
            b=BDDLCombinedPerturbator(codes).perturb_content(content=raw,task_suite_name=suite,task_name=p.stem,flags=PerturbFlags(**{k:True}),seed=28)
        assert b.count('(')==b.count(')'),p
        (dest/p.name).write_text(b)
        normal=lambda text:re.sub(r'\s+',' ',text).strip()
        meta.append(dict(group=group,task=p.stem,changed=normal(raw)!=normal(b),
                         same=None,
                         digest=hashlib.sha256(b.encode()).hexdigest(),log=log.getvalue().strip()[:300]))
assert len(meta)==200
(base/'stimuli.json').write_text(json.dumps(meta,indent=1,ensure_ascii=False))
for group in sorted({s['group'] for s in meta}):
 q=[r for r in meta if r['group']==group]
 print(group,len(q),'changed',sum(r['changed'] for r in q),'same cache',sum(r['same']==True for r in q))

