"""Summarize clean and randomized success on all admitted starts."""
import csv,json,collections,hashlib,argparse,gzip
from evaluate import validate_one
from prepare import P,L,sha,sources,check_files
def summary(work):
    spec=sources();check_files(work)
    pin=sha(work/'plan.json');plan=json.load(open(work/'plan.json'));units=json.load(open(work/'units.json'))
    ledgers=[validate_one(work,i,sha(L/'SHA256SUMS'))for i in range(100)]
    groups=collections.defaultdict(list);guarded=set();shaders=set()
    for j,parts in enumerate(plan['items']):
        p=work/'runs'/str(j);assert (p/'FINISHED').read_text().strip()==pin
        expected={tuple(x)for w in parts for x in w};seen=set()
        traces=sorted((p/'interject').glob('trace_*.jsonl'))
        if traces:
            for w,worker in enumerate(parts):
                if not worker:continue
                pos=0;failed=collections.Counter();prior=collections.Counter()
                for line in (p/'interject'/f'trace_{w}.jsonl').open():
                    e=json.loads(line);a,b=e['begin'],e['end']
                    assert 0<=a==pos<=b<=len(worker)and e['manifest']==pin and e['worker']==w
                    if e['guard']:
                        assert a<len(worker)and b<=a+1 and failed[a]>=2
                        assert P(e['job']).name==e['job']
                        checks=[json.load(open(p/('probe_'+suffix+'_'+e['job']+'.json')))for suffix in ('native','guard','ok')]
                        orig,fixed,mark=checks
                        assert orig['tests']==fixed['tests']and len(orig['tests'])==mark['matches']==4
                        assert all(z['manifest']==pin for z in checks)
                        assert mark['shader']==fixed['guard']==e['shader']
                        if e['job'].endswith('-secondary'):
                            assert worker[a]==[66,42]and prior[a]>=4 and e['shader']==['6552d4f1f36f98a5','19f4f8cdd31ce35f']
                        else:
                            assert fixed['guard'][0]==json.load(open(L/'probe.json'))['shader']
                            if e['kind']=='camera'and a==b:prior[a]+=1
                        shaders.add(tuple(e['shader']))
                        if b>a:guarded.add(tuple(worker[a]))
                    elif e['kind']=='camera':failed[b]+=1
                    pos=b
                assert pos==len(worker)
        for f in sorted((p/'interject').glob('out_*.jsonl')):
            for s in f.open():
                assert s.endswith('}\n')
                a=json.loads(s)
                i,k=a['index'],a['init_state']
                assert (i,k)in expected and (i,k)not in seen;seen.add((i,k))
                assert (a['env_seed'],a['instruction'])==ledgers[i][1][k]
                assert plan['ledgers'][str(i)]==ledgers[i][0]
                assert [a['task'],a['config']]==units[i] and a['suite']==a['config']
                assert a['manifest']==pin and a['phase']=='rank'and a['weights']==plan['weights']
                assert a['id']==f"rank|{a['config']}|{a['task']}|{k:03d}" and a['expert_manifest']==plan['expert_manifest']
                assert a['policy']=='interject'and a['program_error']is None and type(a['success'])is bool
                assert 0<a['steps']<=a['steps_cap']==spec['caps'][a['task']]
                assert a['success']or a['steps']==a['steps_cap']
                assert len(a['checks'])<=3 and not any(c['event']=='probe' for c in a['checks'])
                groups[i].append(a)
        assert seen==expected
    rows=[x for i in range(100)for x in groups[i]]
    assert len(rows)==len({x['id']for x in rows})==10000
    stats={}
    for i,(task,cond)in enumerate(units):
        r=groups[i];assert len(r)==len({x['env_seed']for x in r})==100
        stats.setdefault(task,{})[cond]=sum(x['success']for x in r)
    table=[dict(task=task,clean_pct=x['demo_clean'],randomized_pct=x['demo_randomized'],mean_pct=sum(x.values())/2)for task,x in sorted(stats.items())]
    assert len(table)==50
    with (work/'task_rates.csv').open('w',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
    avg={s:sum(r[s]for r in table)/50 for s in ['clean_pct','randomized_pct','mean_pct']}
    avg.update(n=10000,checks=sum(len(r['checks'])for r in rows),interventions=sum(int(r['intervened'])for r in rows))
    native=sum(int(r['success'])for r in rows if (r['index'],r['init_state'])not in guarded)
    avg.update(guarded=len(guarded),guarded_starts=sorted(guarded),shader_pairs=sorted(shaders),
               guarded_outcome_range_pct=[native/100,(native+len(guarded))/100])
    (work/'rollouts.json.gz').write_bytes(gzip.compress(json.dumps(rows,ensure_ascii=False,separators=(',',':'),sort_keys=True).encode(),mtime=0))
    (work/'summary.json').write_text(json.dumps(avg,indent=1)+'\n')
    print(avg)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--work',type=P,default=L/'work')
    summary(ap.parse_args().work.resolve())
