"""Show the 20 suite/axis means and the pre-declared sensitivity after complete data collection."""
from pathlib import Path as P
from prepare import audit,L,sha
import argparse,collections,gzip,json,csv
def summarize(d):
    plan,cases=audit();pin=sha(L/'SHA256SUMS')
    rows=[];ids=set()
    for i,jobs in enumerate(plan['items']):
        path=d/'ranks'/str(i)
        assert (path/'FINISHED').read_text().strip()==pin
        expected={tuple(z)for u in jobs for z in u};got=set()
        for f in sorted((path/'interject').glob('out_*.jsonl')):
            for line in f.open():
                assert line.endswith('}\n')
                r=json.loads(line);key=r['index'],r['init_state'];x=cases[key[0]]
                assert r['id']not in ids and key in expected and key not in got
                assert r['policy']=='interject' and r['phase']=='rank' and r['manifest']==pin and r['weights']==plan['weights']
                assert r['bddl_sha']==x['digest']and r['task']==x['task']and r['suite']==x['group']
                assert r['env_seed']==key[1] and len(r['checks'])<=3 and all(a['event']!='probe'for a in r['checks'])
                assert type(r['success'])is bool and r['program_error']is None and 0<r['steps']<=r['steps_cap']
                assert r['success'] or r['steps']==r['steps_cap']
                rows.append(r);ids.add(r['id']);got.add(key)
        assert got==expected
    assert len(rows)==len(ids)==10000
    def rate(v):
        n=len(v);ok=sum(z['success']for z in v)
        return dict(trials=n,success=ok,percentage=round(100*ok/n,5),actions=sum(z['intervened']for z in v),checks=sum(len(z['checks'])for z in v))
    per=[]
    for k in sorted({x['group']for x in cases}):
        v=[r for r in rows if r['suite']==k];assert len(v)==500
        per.append(dict(condition=k,**rate(v)))
    assert len(per)==20
    ans=dict(local_full=rate(rows),sensitivity_without_117=rate([x for x in rows if x['index']!=117]),conditions=per)
    (d/'summary.json').write_text(json.dumps(ans,indent=1)+'\n')
    (d/'rollouts.json.gz').write_bytes(gzip.compress(json.dumps(rows,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode(),mtime=0))
    with (d/'conditions.csv').open('w',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(per[0]));w.writeheader();w.writerows(per)
    print(json.dumps(ans,indent=1))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--work',type=P,default=L/'work')
    summarize(ap.parse_args().work.resolve())
