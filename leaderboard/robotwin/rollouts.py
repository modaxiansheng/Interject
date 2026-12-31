"""RoboTwin round trip on the official simulator. Only the evaluation loop sees termination."""
import os,sys,time,hashlib,json,faulthandler,traceback,contextlib,collections
from pathlib import Path as P
import numpy as np
import eval_policy_xpolicylab as ep
from envs.utils.create_actor import UnStableError
import controller
Q=P(os.environ['Q']);RUN=P(os.environ['RUN'])
plan=json.loads((Q/'plan.json').read_text());units=json.loads((Q/'units.json').read_text())
arm=sys.argv[1];worker=int(sys.argv[2]);slot=int(os.environ['SLOT']);phase=plan['stage'];pin=os.environ['PIN']
tasks=plan['items'][slot][worker]
assert arm in plan['arms'] and phase in ('rank','smoke')
def sha(b):return hashlib.sha256(b).hexdigest()
def stopped():return (Q/'STOP').exists() or (Q/'validity/STOP').exists()
def config(task,cfg):
    a=dict(task_name=task,task_config=cfg,policy_name='Evo_1',ckpt_name='Evo1_RoboTwin2_clean',seed=0)
    args,_=ep.load_task_args(a);itype=ep.resolve_eval_instruction(a,args)
    args.update(eval_instruction=itype,eval_video_log=False,eval_mode=True,render_freq=0)
    assert args['embodiment']==['aloha-agilex']
    return args
def smoke_input(env,args,i,idx):
    assert phase=='smoke'
    # Cache expert-approved off-stream starts, never the policy outcome.
    cache=Q/'runs'/str(slot)/'smoke_inputs'
    cache.mkdir(exist_ok=True,parents=True)
    record=cache/f'{i}_{idx}.json'
    if record.is_file():
        x=json.loads(record.read_text())
        assert (pin,i,idx,args['eval_instruction'])==(x['pin'],x['index'],x['rank'],x['kind'])
        assert 0<=x['seed']-3000000-i*1000-idx*150<150 and x['instruction'].strip()
        return x['seed'],x['instruction']
    for seed in range(3000000+i*1000+idx*150,3000000+i*1000+idx*150+150):
        try:
            env.setup_demo(now_ep_num=idx,seed=seed,is_test=True,**args)
            info=env.play_once()
            env.close_env()
        except UnStableError:
            ep.safe_close_env(env);continue
        except Exception as e:
            ep.safe_close_env(env)
            if isinstance(e,(OSError,ImportError,RuntimeError)):raise
            traceback.print_exc()
            continue
        if env.plan_success and env.check_success():
            instruction=ep.build_instruction(args,info,args['eval_instruction'],100,seed)
            assert instruction.strip()
            tmp=record.with_suffix(f'.part.{os.getpid()}')
            tmp.write_text(json.dumps(dict(pin=pin,index=i,rank=idx,kind=args['eval_instruction'],seed=seed,instruction=instruction)))
            os.replace(tmp,record)
            return seed,instruction
    raise RuntimeError('no admissible smoke seed')
def valid(i):
    path=Q/'validity'/('%03d.jsonl'%i)
    ledger=json.loads(path.with_suffix('.ok').read_text())
    assert ledger['manifest']==plan['expert_manifest'] and ledger['sha256']==sha(path.read_bytes()) and ledger['n']==100
    assert plan['ledgers'][str(i)]==ledger['sha256']
    v=[]
    for n,line in enumerate(path.open()):
        x=json.loads(line)
        assert [x['task'],x['config']]==units[i] and x['seed']==100000+n
        assert x['manifest']==ledger['manifest'] and x['index']==len(v)
        if x['ok']:v.append((x['seed'],x['instruction'],x['instruction_type']))
    assert len(v)==100 and len({x[0]for x in v})==100
    return v
def intermediate_state(env):
    # Preserve the render-state sync, RNG draws and both arms' joint observations.
    # No model consumes intermediate RGB. Reacquire it after the last step in every chunk.
    assert env.eval_video_path is None and not env.render_freq
    env._update_render()
    end=dict(left_gripper=env.robot.get_left_gripper_val(),right_gripper=env.robot.get_right_gripper_val(),
             left_endpose=env.get_arm_pose("left"),right_endpose=env.get_arm_pose("right"))
    a=env.robot.get_left_arm_jointState();b=env.robot.get_right_arm_jointState()
    joint=dict(left_arm=a[:-1],left_gripper=a[-1],right_arm=b[:-1],right_gripper=b[-1])
    obs=ep.convert_state(dict(joint_action=joint,endpose=end),task_env=env)
    q=np.concatenate([np.asarray(obs[k]).reshape(-1) for k in controller.KEYS]).astype(np.float32)
    assert q.shape==(14,) and np.isfinite(q).all()
    return q
def callbacks(env,instruction):
    def obs():
        u=env.get_obs()
        x=ep.robotwin_obs_to_xpolicylab(u,instruction=instruction,env_idx=0,frequency=30,task_env=env)
        rgb=tuple(np.asarray(x['vision'][k]['color']) for k in controller.VIEWS)
        q=np.concatenate([np.asarray(x['state'][k]).reshape(-1)for k in controller.KEYS]).astype(np.float32)
        xyz=np.stack([np.asarray(u['endpose'][s+'_endpose'][:3],np.float32)for s in ('left','right')])
        assert q.shape==(14,) and xyz.shape==(2,3) and np.isfinite(q).all()and np.isfinite(xyz).all()
        assert all(a.dtype==np.uint8 and a.ndim==3 and a.shape[2]==3 for a in rgb)
        return rgb,q,xyz
    def do(a):
        before=env.take_action_cnt
        b,kind=ep.xpolicylab_action_to_robotwin(a,action_type='joint')
        assert kind=='qpos' and np.array_equal(a,b)
        env.take_action(b,action_type=kind)
        assert env.take_action_cnt==before+1
        return bool(env.eval_success)
    return obs,do
def evaluate(env,task,uid,instruction):
    assert env.take_action_cnt==0 and not env.eval_success
    env.set_instruction(instruction=instruction)
    obs,do=callbacks(env,instruction)
    r=controller.run(obs,do,instruction,task,uid,int(env.step_lim),arm,phase=='smoke',intermediate=(None if os.getenv('RT_CAPTURE_EVERY_STEP')=='1' else lambda:intermediate_state(env)))
    assert r['steps']==env.take_action_cnt and ep.is_episode_end(env)
    return r
def main():
    d=RUN/arm;output=d/f'out_{worker}.jsonl';seen=set()
    if output.exists():
        for l in output.open():
            r=json.loads(l);assert r['manifest']==pin and r['policy']==arm and r['id']not in seen
            seen.add(r['id'])
    prev=None
    for ix,rank in tasks:
        if stopped():sys.exit(8)
        task,cfg=units[ix]
        uid=f'{phase}|{cfg}|{task}|{rank:03d}'
        if uid in seen:continue
        print('BEGIN',uid,flush=True)
        t=time.monotonic();faulthandler.dump_traceback_later(1250,exit=True)
        if ix!=prev:
            args=config(task,cfg)
            env=ep.class_decorator(task);env.suc=0;env.test_num=0
            if phase=='rank':ledger=valid(ix)
            prev=ix
        if phase=='smoke':seed,instruction=smoke_input(env,args,ix,rank)
        else:
            seed,instruction,itype=ledger[rank]
            assert args['eval_instruction']==itype and 0<=rank<100
        env.setup_demo(now_ep_num=rank,seed=seed,is_test=True,**args)
        try:
            assert instruction.strip()
            assert int(env.step_lim)==plan['caps'][task], (task,env.step_lim)
            r=evaluate(env,task,uid,instruction)
        finally:env.close_env(clear_cache=((rank+1)%int(args['clear_cache_freq'])==0))
        faulthandler.cancel_dump_traceback_later()
        r.update(id=uid,task=task,suite=cfg,config=cfg,phase=phase,index=ix,init_state=rank,env_seed=seed,
            instruction=instruction,manifest=pin,expert_manifest=plan['expert_manifest'],weights=plan['weights'],policy=arm,
            noise='evo01',job='portable',program_error=None,wall_s=round(time.monotonic()-t,4))
        with output.open('a')as f:f.write(json.dumps(r,ensure_ascii=False)+'\n')
        print('END',uid,r['wall_s'],'s',flush=True)
if __name__=='__main__':main()
