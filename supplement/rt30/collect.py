"""Integrity checks and a blind export for the pilot. Never export terminal labels for pilot starts."""
import json,sys,hashlib,collections
from pathlib import Path as P
mode,expected=sys.argv[1:]
assert mode in ('pilot','formal')
p=P.cwd()
assert p.name=='ij_reach_'+mode+'30'
g=p/'runs'
def sha(x):return hashlib.sha256(x.read_bytes()).hexdigest()
def load(f):return json.loads(f.read_text())
def rows(f):return [json.loads(l)for l in f.read_text().splitlines() if l.strip()]
assert sha(p/'SHA256SUMS')==expected
full=mode=='formal'
n=10 if full else 1
assert len(list((g/'done').glob('*.json')))==60*n
tset=load(p/'tasks.json')
cfgs={'clean':'demo_clean','rand':'demo_randomized'}
data={};batch={}
for b in range(n):
 for t in tset:
  for c in cfgs:
   z=f'{b}.{c}.{t}'
   cache=g/'cache'/('plain.'+z+'.jsonl')
   screened=rows(cache)
   accepted={r['key']for r in screened if r['ok']}
   assert len(accepted)==10 and len({r['key'] for r in screened})==len(screened)
   batch[z]=dict(screened=len(screened),cache=sha(cache))
   for a in ['plain','rule','reach']:
    f=g/'out'/(a+'.'+z+'.jsonl')
    d=load(g/'done'/(a+'.'+z+'.json'))
    ident=load(g/'ident'/(a+str(b)+'.json'))
    assert d['sha']==sha(f) and ident['manifest']==expected and d['ident_sha']==ident['ident_sha']
    assert ident['policy_sha256']=='12153da33b2712d1e17a35a334596f205bb95b6dcd6ad8725ef5d27d6d968752'
    batch[z][a]=d['sha']
    raw=rows(f)
    assert len(raw)==10 and not d['rollout_errors']
    for idx,r in enumerate(raw):
     key=t+'|'+cfgs[c]+'|'+str(r['seed'])
     assert r['task']==t and r['config']==c and r['idx']==idx and r['ident_sha']==ident['ident_sha']
     assert r['split']=='test_unseen' and not r['smoke'] and r['paired']==(a!='plain')
     assert r['render_guard']['name']=='nan_origin_miss' and r['seed']//100000==70+int(full)+b and key in accepted
     assert not r['rollout_error'] and 0<r['steps']<=r['cap']
     x=r['clock_audit']; q=r['queries']
     assert x['group']==a and len(q)==r['n_queries']==x['used']==x['stalls']<=1
     assert r['n_interv']==len(r['interventions'])<=len(q)
     eligible=x['eligible'];first=next((h for h,flag,ad,dig in eligible if flag),None)
     assert [j['step']for j in q]==[h for h,flag,ad,dig in eligible if ad]
     if a=='plain':assert not q
     else:assert bool(first)==bool(q)
     e=dict(first=first,go=False,act='continue',phrase=False)
     if q:
      i=q[0]
      assert not i.get('error') and i['scores']['arm']==a and i['stalled'] and i['step']==first
      assert 100<=first<=r['cap']-100
      e['go']=bool(i['pregrasp_in_menu'])
      e['phrase']=bool(i['vpg'].get('phrase'))
      if 'intervention' in i:e['act']=i['action']['action']
      assert (e['act']!='continue')==bool(r['n_interv'])
      if a=='rule':assert e['act']=='retry'
      if a=='reach':
       assert i['action']['action']==('pregrasp' if e['go'] else 'continue')
       assert e['act'] in ('pregrasp','continue')
       if e['go']:assert e['phrase']
     if full:
      assert r['success'] in (0,1)
      e.update(y=int(r['success']),s=r['steps'])
     meta=dict(task=t,condition=c,seed=r['seed'],cap=r['cap'],language=hashlib.sha256(r['instruction'].encode()).hexdigest())
     item=data.setdefault(key,dict(**meta,arms={}))
     assert all(item[k]==w for k,w in meta.items()) and a not in item['arms']
     item['arms'][a]=e
assert len(data)==n*200 and all(len(r['arms'])==3 for r in data.values())
print(json.dumps(dict(manifest=expected,mode=mode,starts=data,batches=batch),separators=(',',':'),sort_keys=True))
