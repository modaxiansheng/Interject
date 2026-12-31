"""One unprivileged simulator process. Privileged fields never cross the policy boundary."""
from pathlib import Path as P
import os,sys,time,json,hashlib,random,zipfile,pickle,traceback,faulthandler,collections
import numpy as np
from decide import action_stream
def sha(b):return hashlib.sha256(b).hexdigest()
def main(k,channel,items,policy,smoke):
    base=P(os.environ['ROOT'])
    dest=P(os.environ['RUN'])/policy
    path=dest/f'out_{k}.jsonl'
    pin=os.environ['PIN']
    src=P(os.environ['SIM_SOURCE'])/'generated'
    cases=json.load(open(src/'stimuli.json'))
    ident=json.loads((base/'plan.json').read_text())
    sys.path[:0]=os.environ['SIM_PATH'].split(':')
    os.environ['PYTHONPATH']=os.environ['SIM_PATH']+':'+os.environ.get('BASE_PATH','')
    from boot import boot
    boot()
    from libero.libero.envs import OffScreenRenderEnv
    from libero.libero.envs.bddl_utils import get_problem_info
    previous=set()
    if path.is_file():
        for line in path.open():
            r=json.loads(line)
            assert r['manifest']==pin and r['policy']==policy and r['id'] not in previous and type(r['success'])==bool
            previous.add(r['id'])
    current={};j=None
    for ix,num in items:
        if (base/'STOP').exists() or (dest/'STOP').exists():sys.exit(8)
        x=cases[ix]
        slug=x['group']+'/'+x['task']
        stage='smoke' if smoke else 'rank'
        uid=f'{stage}|{slug}|{num:02d}'
        if uid in previous:continue
        t=time.monotonic()
        faulthandler.dump_traceback_later(900,exit=True)
        b=src/(slug+'.bddl')
        goal=get_problem_info(str(b))['language_instruction'].strip()
        assert goal and sha(b.read_bytes())==x['digest']
        cap=ident['caps'][x['group'].split('_')[1]]
        if not smoke:
            if j!=ix:
                g=P(os.environ['INIT'])
                receipt_pin=os.environ['PIN']
                archive=g/'states'/(slug+'.pruned_init')
                r=json.load(open(g/'tasks'/f'{ix}.json'))
                assert r['manifest']==receipt_pin and r['id']==slug and r['bddl_sha']==x['digest']
                assert sha(archive.read_bytes())==r['sha256'] and goal==r['language_instruction']
                with zipfile.ZipFile(archive) as z:init=pickle.loads(z.read('archive/data.pkl'))
                assert len(init)==50 and sha(init.tobytes())==r['state_sha']
                j=ix
            initial=init[num].copy()
        seed=7710000+ix*100+num if smoke else num
        np.random.seed(seed);random.seed(seed)
        print('BEGIN',uid,flush=True)
        env=OffScreenRenderEnv(bddl_file_name=str(b),camera_heights=256,camera_widths=256)
        try:
            env.seed(seed)
            obs=env.reset()
            if smoke:initial=env.get_sim_state().copy()
            obs=env.set_init_state(initial)
            zero=np.zeros(7,dtype=np.float32);zero[6]=-1.
            for _ in range(15):obs,_,_,_=env.step(zero)
            for key in ('agentview_image','robot0_eye_in_hand_image'):
                if np.asarray(obs[key]).std()<.5:raise RuntimeError('empty camera observation '+key)
            def advance(a):
                o,_,done,_=env.step(a)
                return o,bool(done)
            def infer(im,wrist,state,instr,call):
                noise=int(sha(('lp01/'+uid+'/'+str(call)).encode())[:8],16)
                channel.send((im,wrist,state,instr,noise))
                return channel.recv()
            ans=action_stream(obs,goal,cap,policy,infer,advance,smoke)
            ans.update(id=uid,suite=x['group'],task=x['task'],index=ix,init_state=num,env_seed=seed,
                init_sha=sha(initial.tobytes()),bddl_sha=x['digest'],policy=policy,manifest=pin,steps_cap=cap,render=[256,256],
                job='portable',instruction=goal,phase=stage,noise='lp01',program_error=None,weights=ident['weights'])
        finally:env.close()
        faulthandler.cancel_dump_traceback_later()
        ans['wall_s']=round(time.monotonic()-t,4)
        with path.open('a')as f:f.write(json.dumps(ans,ensure_ascii=False)+'\n')
        print('END',uid,ans['wall_s'],'s',flush=True)
    channel.send(None)
    channel.close()
def worker(k,channel,items,policy,smoke):
    root=P(os.environ['RUN'])/policy
    root.mkdir(exist_ok=True)
    with open(root/f'worker_{k}.log','a',buffering=1)as f:
        os.dup2(f.fileno(),1);os.dup2(f.fileno(),2)
        try:main(k,channel,items,policy,smoke)
        except BaseException:
            traceback.print_exc()
            with open(root/f'worker_{k}.error','a')as g:traceback.print_exc(file=g)
            raise
