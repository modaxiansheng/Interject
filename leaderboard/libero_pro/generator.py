"""Run the official constructor on one BDDL at a time. No policy or oracle is involved."""
from pathlib import Path as P
import os,sys,time,json,hashlib,random,contextlib,tempfile,zipfile,pickle,traceback
import concurrent.futures as cf,multiprocessing as mp
from boot import boot
Q=P(os.environ['ROOT']);out=P(os.environ['RUN']);source=P(os.environ['SIM_SOURCE'])/'generated'
sub=out/'states';logs=out/'tasks'
def sha(b):return hashlib.sha256(b).hexdigest()
def stop():return (Q/'STOP').exists() or (out/'STOP').exists()
def start():
    boot()
    import generate_init_states,libero.libero.envs
    assert P(os.environ['SIM_SOURCE']) in P(generate_init_states.__file__).parents
def unit(arg):
    metric=lambda:time.monotonic()
    t=metric();idx,r=arg
    if stop():return ('paused',idx)
    import numpy as np
    from generate_init_states import generate_init_states
    from libero.libero.envs.bddl_utils import get_problem_info
    key=r['group']+'/'+r['task']
    b=source/(key+'.bddl');assert sha(b.read_bytes())==r['digest']
    root=sub/r['group'];root.mkdir(exist_ok=True,parents=True)
    final=sub/(key+'.pruned_init');log=logs/(str(idx)+'.log');receipt=logs/(str(idx)+'.json')
    if final.is_file() and receipt.is_file() and json.load(receipt.open())['sha256']==sha(final.read_bytes()):return ('kept',idx)
    s=int(sha(('lp-rank30/'+key).encode())[:8],16)
    random.seed(s);np.random.seed(s)
    try:
        with tempfile.TemporaryDirectory() as tmp,log.open('a')as g,contextlib.redirect_stdout(g),contextlib.redirect_stderr(g):
            w=P(tmp);(w/b.name).symlink_to(b)
            info=get_problem_info(str(b))
            assert info['language_instruction']
            data=[];attempts=0;failed=0;shapes=[]
            # The official writer catches its own construction errors. A failed construction
            # is never a policy trial. Retain every emitted state in generation order.
            while len(data)<50 and attempts<4:
                need=50-len(data);attempts+=1
                here=w/str(attempts)
                generate_init_states(str(w),str(here),num_inits=need,height=128,width=128)
                with zipfile.ZipFile(here/final.name,'r')as z:
                    v=pickle.loads(z.read('archive/data.pkl'))
                shapes.append(list(v.shape))
                assert 0<=len(v)<=need and np.isfinite(v).all()
                failed+=need-len(v)
                if len(v)==0:raise RuntimeError('zero valid initializations')
                data.extend(v)
            data=np.asarray(data)
            assert data.ndim==2 and len(data)==50 and np.isfinite(data).all(),data.shape
            unique=len(set(row.tobytes()for row in data))
            assert unique>1,('constant initial states',unique)
            target=root/('.'+final.name+'.tmp')
            with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED)as z:
                for name,byte in [('archive/data.pkl',pickle.dumps(data)),('archive/version',b'1')]:
                    h=zipfile.ZipInfo(name,date_time=(2020,1,1,0,0,0));h.compress_type=zipfile.ZIP_DEFLATED;z.writestr(h,byte)
            os.replace(target,final)
            doc=dict(idx=idx,id=key,manifest=os.environ['PIN'],seed=s,sha256=sha(final.read_bytes()),state_sha=sha(data.tobytes()),bddl_sha=r['digest'],shape=list(data.shape),attempts=attempts,failed=failed,unique=unique,wall_s=round(metric()-t,2),**info)
            receipt.write_text(json.dumps(doc,ensure_ascii=False))
            return ('ok',idx,len(data),unique,failed,doc['wall_s'])
    except Exception as e:
        with log.open('a')as fp:traceback.print_exc(file=fp)
        return ('issue',idx,repr(e)[:175])
def main():
    sub.mkdir(exist_ok=True);logs.mkdir(exist_ok=True);a=json.load((source/'stimuli.json').open())
    assert len(a)==200 and len({(x['group'],x['task'])for x in a})==200
    assert len({r['group']for r in a})==20 and len({r['task'] for r in a})<=40
    plan=list(enumerate(a));plan.sort(key=lambda x:sha(x[1]['digest'].encode()))
    # Spread the first wave over all five axes.
    sample=[]
    for k in ['env','swap','object','lan','task','env']:
        item=next(x for x in plan if x[1]['group'].endswith('_'+k));sample.append(item);plan.remove(item)
    failed=[];cnt=0
    with cf.ProcessPoolExecutor(6,mp_context=mp.get_context('spawn'),initializer=start)as e:
        for group in [sample]+[plan[i:i+24]for i in range(0,len(plan),24)]:
            if stop():raise SystemExit(8)
            for f in cf.as_completed([e.submit(unit,x)for x in group]):
                result=f.result()
                if result[0] in ('ok','kept'):cnt+=1
                else:failed.append(result)
                print(time.strftime('%FT%T'),cnt,result,flush=True)
            if len(failed)>=6:break
    print('groups',cnt,'problems',failed,flush=True)
    if cnt!=200 or failed:raise SystemExit(3)
    r=[json.loads((logs/f'{i}.json').read_text())for i in range(200)]
    assert sum(x['shape'][0]for x in r)==10000
    (out/'states.json').write_text(json.dumps(r,indent=1,ensure_ascii=False))
if __name__=='__main__':main()
