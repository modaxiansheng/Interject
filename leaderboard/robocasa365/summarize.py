"""Write scores only after all scheduled episodes for the requested comparison pass validation."""
from pathlib import Path as P
import csv,json,gzip,argparse,collections
from audit import ROOT,sha,verified
from evaluate import audit_shard,vec_jobs,expected
def collect(tag,path,include=False):
    q=ROOT/tag;arm='plain' if tag=='rc_base'else 'interject'
    pin=sha(q/'SHA256SUMS');allrows=[]
    for j,f in enumerate(vec_jobs(q,arm)):
        prefix=path/tag/str(j)
        assert (prefix/'FINISHED').read_text().strip()==pin
        shards,order=expected(f)
        for k in order:
            output=prefix/f'out_{k:04d}.jsonl'
            audit_shard(output,shards[k],pin,arm,True)
            if include:
                for l in output.open():
                    x=json.loads(l);x.pop('host',None);x.pop('job',None)
                    assert len(x['checks'])<=3 and all(c['event']!='probe'for c in x['checks'])
                    assert sum(c['choice']=='retry'for c in x['checks'])==int(x['intervened'])
                    allrows.append(x)
    if not include:return
    assert len(allrows)==len({r['id']for r in allrows})==2500
    return sorted(allrows,key=lambda x:x['id'])
def main():
    pa=argparse.ArgumentParser()
    pa.add_argument('--out',type=P,default=ROOT/'runs');pa.add_argument('--paired',action='store_true')
    a=pa.parse_args();verified();path=a.out.resolve()
    tags=['rc_rank','rc_base'] if a.paired else ['rc_rank']
    for tag in tags:collect(tag,path)
    res=path/'results';res.mkdir(exist_ok=True)
    def emit(p,b):
        if p.exists()and p.read_bytes()!=b:raise FileExistsError(f'Existing analysis differs: {p}')
        if not p.exists():p.write_bytes(b)
    originals={}
    for tag in tags:
        rows=collect(tag,path,True)
        originals[tag]=rows
        emit(res/(tag+'.json.gz'),gzip.compress(json.dumps(rows,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode(),mtime=0))
        ans={}
        for key,n in [('atomic_seen',900),('composite_seen',800),('composite_unseen',800),('all',2500)]:
            r=[x for x in rows if key=='all'or x['category']==key]
            assert len(r)==n and set(collections.Counter(a['task']for a in r).values())=={50}
            s=sum(a['success']for a in r)
            ans[key]=dict(trials=n,success=s,percentage=round(100*s/n,6),interventions=sum(a['intervened']for a in r))
        print(tag,ans)
        emit(res/(tag+'_rates.json'),(json.dumps(ans,indent=1)+'\n').encode())
    from camera import sensitivity
    scope=sensitivity(originals)
    emit(res/('camera_paired_diagnostics.json' if a.paired else 'camera_diagnostics.json'),(json.dumps(scope,sort_keys=True,indent=2)+'\n').encode())
    if a.paired:
        import paired_rc
        paired_rc.D=res
        paired_rc.report('official')
if __name__=='__main__':main()
