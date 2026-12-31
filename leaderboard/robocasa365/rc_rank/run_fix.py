"""Online evaluation. Benchmark termination is handled outside the controller."""
import argparse,base64,csv,faulthandler,hashlib,io,json,os,socket,sys,time,traceback
from collections import deque
from pathlib import Path
H=Path(__file__).resolve().parent
S=H.parent
XR=S.parent/'src'/'Xiaomi-Robotics-1'
sys.path[:0]=[str(S/'fix_c1225'),str(S),str(XR/'eval_robocasa365')]
import rfx_common as X
import gate
def sha(b):return hashlib.sha256(b).hexdigest()
def encode(arr):
    from PIL import Image
    im=Image.fromarray(arr);im.thumbnail((384,384))
    b=io.BytesIO();im.save(b,format='PNG',compress_level=1)
    return base64.b64encode(b.getvalue()).decode('ascii')

def query(frames,goal):
    imgs=[encode(f) for f in frames]
    votes=[];times=[]
    for prompt in gate.questions(goal):
        with socket.create_connection(('127.0.0.1',47861),timeout=360) as c:
            c.sendall(json.dumps(dict(images=imgs,prompt=prompt)).encode()+b'\n')
            rep=json.loads(c.makefile('rb').readline(16384))
        if 'error' in rep:raise RuntimeError('Qwen runtime error: '+rep['error'][:250])
        votes.append(rep['choice']);times.append(rep['seconds'])
    return tuple(votes),times,[sha(i.encode()) for i in imgs]

def run_episode(job,client,entry,sim,gym,convert,get_horizon,rec):
    import numpy as np
    horizon=int(job['horizon']); name=job['task']
    assert horizon==get_horizon(name) and job['split']=='pretrain'
    env=gym.make('robocasa/'+name,split='pretrain',seed=7)
    try:
        obs,_=entry.reset_env(env,int(job['ep_seed']))
        goal=str(obs['annotation.human.task_description'])
        state=sim.PolicyState(obs,4,2,entry.observation_to_state)
        tr=sim.Tracker(obs);home=sim.proprio(obs)[0].copy()
        images=deque([state.img[sim.CAMERA_KEYS[0]][-1]],maxlen=7)
        switches=deque([0],maxlen=7);empty_history=0
        digest=hashlib.sha256()
        class LoopEnd(Exception):pass
        steps=calls=0;win=False;stop=False;last=-1000;checks=[];intervened=False
        def advance(act,scripted=False):
            nonlocal steps,win,stop
            if stop or steps>=horizon:raise LoopEnd
            arr=np.asarray(act,dtype=np.float32)
            assert arr.shape==(12,) and np.isfinite(arr).all()
            digest.update(arr.astype('<f4').tobytes())
            new,_,done,trunc,info=env.step(convert(arr))
            steps+=1;state.push(new);tr.on_step(arr,new,scripted)
            win=bool(info.get('success',False))
            stop=bool(win or done or trunc or steps>=horizon)
            if stop:raise LoopEnd
        def retreat():
            for _ in range(6):advance(np.zeros(12),True)
            up=sim.proprio(state.last)[0].copy();up[2]=max(up[2],home[2])
            for target,budget in ((up,40),(home,60)):
                dist=[]
                for _ in range(budget):
                    err=target-sim.proprio(state.last)[0];mag=float(np.linalg.norm(err))
                    if mag<0.015:break
                    dist.append(mag)
                    if len(dist)>=15 and dist[-15]-mag<.003:break
                    a=np.zeros(12);a[:3]=np.clip(err/.05,-1.,1.)
                    advance(a,True)
        try:
            while not stop:
                if steps:
                    images.append(state.img[sim.CAMERA_KEYS[0]][-1]);switches.append(tr.n_switch)
                if rec['policy']=='interject' and not intervened and len(checks)<3 and steps+112<=horizon:
                    empty_history=empty_history+1 if tr.gcmd>=.5 and tr.width<.006 else 0
                    signals=dict(step=steps,last=last,delta48=tr.move_cm(tr.eef,48),delta96=tr.move_cm(tr.eef,96),
                                 base48=tr.move_cm(tr.base,48),base96=tr.move_cm(tr.base,96),switches=tr.n_switch-switches[0],empty_history=empty_history,
                                 closed=bool(tr.gcmd>=.5),width=tr.width)
                    event=gate.guard(signals)
                    if event:
                        last=steps
                        votes,seconds,image_hashes=query([images[0],images[-1],state.img[sim.CAMERA_KEYS[2]][-1]],goal)
                        why=gate.reason(event,votes,tr.width,tr.gcmd>=0.5,signals,checks)
                        choice=gate.decide(event,votes,tr.width,tr.gcmd>=0.5,signals,checks)
                        checks.append(dict(step=steps,event=event,votes=votes,seconds=seconds,choice=choice,reason=why,signals=signals,action_prefix=digest.hexdigest(),
                                           width=tr.width,closed=bool(tr.gcmd>=.5),image_hashes=image_hashes))
                        if choice=='retry':
                            intervened=True
                            try:retreat()
                            finally:checks[-1]['recovery_steps']=steps-last
                X.HC.measure(state)
                states,frames=state.history(entry.sample_history)
                client.client.noise=sim.stream_seed('rank1/'+str(job['ep_seed']),calls)
                actions=client.infer(states,frames,goal)
                assert len(actions)>=16
                calls+=1
                for act in actions[:16]:advance(act)
        except LoopEnd:pass
        assert stop and 0<steps<=horizon
        rec.update(steps=steps,n_calls=calls,action_sha=digest.hexdigest(),checks=checks,intervened=intervened,
                   success=win,instruction=goal)
    finally:
        env.close()


class Seeded:
    """Reproducible policy noise per episode and call, independent of scheduling."""
    def __init__(self,client):
        self.client=client
        self.client.client_socket.settimeout(600)
        self.noise=None
    def __call__(self,**req):
        return self.client(sup_seed=int(self.noise),**req)
    def close(self):self.client.close()

def validate(rows,table,registry,get_horizon):
    assert rows and len(rows)==len({o['id'] for o in rows})
    assert table in ('pilot','official','practice')
    for job in rows:
        task=job['task'];idx=int(job['task_index']);seed=int(job['ep_seed'])
        assert int(job['build_seed'])==7 and int(job['horizon'])==get_horizon(task)
        assert job['split']=='pretrain' and task==registry['target50'][idx]
        if table!='official':
            assert task in registry['pretrain300'] and task not in registry['composite_unseen']
            assert seed>=6000000 and job['id']==f'{table}|{task}|{seed}'
        else:
            e=seed-7-idx*50
            assert 0<=e<50 and job['id']==f'pretrain|s7|{task}|{e:03d}'

def main():
    ap=argparse.ArgumentParser()
    for key in ('jobs','out','table','shard','policy','img','audit','xr-port'):
        ap.add_argument('--'+key,required=True)
    a=ap.parse_args()
    import gymnasium as gym,robocasa,entry,rc_sim as sim
    from robocasa.utils.env_utils import convert_action
    from robocasa.utils.dataset_registry_utils import get_task_horizon
    from robocasa.utils.dataset_registry import TASK_SET_REGISTRY
    assert entry.CAMERA_KEYS==sim.CAMERA_KEYS or list(entry.CAMERA_KEYS)==list(sim.CAMERA_KEYS)
    assert a.policy=='plain' and a.audit=='0'
    arm=os.environ['RCV_ARM'];assert arm in ('plain','interject')
    pin=sha((H/'SHA256SUMS').read_bytes());assert pin==os.environ['PIN']
    assert Path(a.jobs).read_bytes()==(H/('jobs_'+os.environ['SLOT']+'.csv')).read_bytes()
    rows=list(csv.DictReader(open(a.jobs)))
    validate(rows,a.table,TASK_SET_REGISTRY,get_task_horizon)
    k,n=map(int,a.shard.split('/'));assert 0<=k<n
    seen=set()
    if Path(a.out).exists():
        for line in open(a.out):
            try:r=json.loads(line)
            except ValueError:continue
            if r.get('success') is not None:
                assert r['manifest']==pin and r['policy']==arm and r['id'] not in seen
                seen.add(r['id'])
    X.ident();F=X.install()
    ec=entry.EvalClient(model_path=os.environ['SUP_RC_XR_MODEL'],host='127.0.0.1',port=int(a.xr_port),robot_type=entry.ROBOT_TYPE,crop_ratio=.95)
    ec.client=Seeded(ec.client)
    try:
        for row in rows[k::n]:
            if row['id'] in seen:continue
            if (H/'STOP').exists():sys.exit(8)
            t=time.monotonic();X.HC.reset('main');X.CUR.update(id=row['id'],shard=a.shard)
            rec=dict(**row,phase=a.table,policy=arm,manifest=pin,host=os.uname().nodename,
                program_error=None,success=None,noise='rank1',xr_sha=os.environ['SUP_RC_XR_WEIGHTS_SHA'],
                attention=os.environ['SUP_RC_XR_ATTN'],job=os.environ['CLUSTERX_JOB_NAME'])
            print('BEGIN',row['id'],arm,flush=True)
            Path(a.out+'.beat').write_text(row['id'])
            faulthandler.dump_traceback_later(3600,exit=True)
            try:
                run_episode(row,ec,entry,sim,gym,convert_action,get_task_horizon,rec)
                X.finish(rec,F,None,[])
                assert isinstance(rec['success'],bool)
            except F.RenderFault:
                X.requeue_exit(F,str(Path(a.out).parent))
            except Exception as e:
                traceback.print_exc()
                with open(a.out+'.error','a') as f:f.write(json.dumps({'id':row['id'],'error':repr(e)[:280]})+'\n')
                sys.exit(1)
            finally:faulthandler.cancel_dump_traceback_later()
            rec['wall_s']=round(time.monotonic()-t,3)
            with open(a.out,'a') as f:f.write(json.dumps(rec,ensure_ascii=False)+'\n')
            print('END',row['id'],rec['wall_s'],'s',flush=True)
    finally:ec.close()

if __name__=='__main__':
    if sys.argv[1:2]==['--rfx-child']:
        del sys.argv[1];main()
    else:sys.exit(X.supervise(str(H/'run_fix.py'),sys.argv[1:],4))

