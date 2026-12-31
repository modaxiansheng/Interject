"""Optional, conservative reporting for a single uniform image warning in an otherwise healthy run."""
import os,collections,statistics
def camera_check(r):
    health=r['frame_health_img'];phase=health['phases']['main']
    if phase['n_bad']==0:return
    assert os.getenv('RC_CAMERA_REVIEW')=='single-uniform', 'Nonzero camera warnings. Retain the record and review it before reporting.'
    assert phase['n_bad']==1 and phase['why']=={'uniform':1} and phase['first_bad_call']>0
    render=r['render_fix'];st=render['stats']
    assert st['reads']>0 and st['faults']==st['rebuilt']==render['attempt']==0
    assert health['depth']['n_bad_renders']==health['depth']['n_gate_bad_depth']==0
    print('Camera warning retained',r['id'],r['policy'],phase['why'])
def sensitivity(results):
    warnings={k:{r['id'] for r in rows if r['frame_health_img']['phases']['main']['n_bad']}for k,rows in results.items()}
    pairs=set().union(*warnings.values())
    bounds={};mean={}
    for tag,rows in results.items():
        lo=sum(r['success']for r in rows if r['id'] not in warnings[tag])
        bounds[tag]=[100*x/len(rows)for x in (lo,lo+len(warnings[tag]))]
        buckets=collections.defaultdict(list)
        for r in rows:
            if r['id'] not in pairs:buckets[r['task']].append(int(r['success']))
        assert len(buckets)==50
        mean[tag]=100*statistics.mean(map(statistics.mean,buckets.values()))
    return dict(strict_zero_alerts=not pairs,alerts={k:sorted(v)for k,v in warnings.items()},
        removed_start_ids=sorted(pairs),equal_task_pct_without_union=mean,full_range_pct=bounds)
