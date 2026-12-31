"""Validity and instruction materialization. No actions from any evaluated policy."""
import os,sys,hashlib,time,json,traceback,signal,faulthandler
from pathlib import Path as P
q=P(os.environ['Q']);i=int(sys.argv[1]);task,cfg=json.load(open(q/'units.json'))[i]
assert i in json.load(open(q/'assignment.json'))[int(os.environ['SLOT'])]
from envs.utils.create_actor import UnStableError
import eval_policy_xpolicylab as ep
u=dict(task_name=task,task_config=cfg,policy_name='Evo_1',ckpt_name='Evo1_RoboTwin2_clean',seed=0)
args,_=ep.load_task_args(u)
itype=ep.resolve_eval_instruction(u,args)
args.update(eval_instruction=itype,eval_video_log=False,eval_mode=True,render_freq=0)
assert args['embodiment']==['aloha-agilex'] and cfg in ('demo_clean','demo_randomized')
path=q/'validity'/('%03d.jsonl'%i)
pin=os.environ['PIN']
records=[];n=0
if path.exists():
    for l in path.open():
        x=json.loads(l)
        assert x['manifest']==pin and x['task']==task and x['config']==cfg and x['seed']==100000+len(records) and x['index']==n
        records.append(x);n+=int(x['ok'])
env=ep.class_decorator(task);env.suc=0;env.test_num=0
def stopped():
    return (q/'STOP').exists() or (q/'validity/STOP').exists()
def check(sid):
    global env
    try:
        env.setup_demo(now_ep_num=n,seed=sid,is_test=True,**args)
        info=env.play_once()
        env.close_env()
    except UnStableError:
        ep.safe_close_env(env);return 'unstable',None,None
    except Exception as e:
        traceback.print_exc();ep.safe_close_env(env)
        return 'expert_error',type(e).__name__+': '+str(e)[:180],None
    if not (env.plan_success and env.check_success()):return 'expert_failed',None,None
    try:
        env.setup_demo(now_ep_num=n,seed=sid,is_test=True,**args)
    except UnStableError:
        ep.safe_close_env(env);return 'eval_unstable',None,None
    except Exception as e:
        traceback.print_exc();ep.safe_close_env(env)
        return 'eval_error',type(e).__name__+': '+str(e)[:180],None
    try:
        text=ep.build_instruction(args,info,itype,100,sid)
        assert isinstance(text,str) and text.strip()
    finally:env.close_env(clear_cache=((n+1)%int(args['clear_cache_freq'])==0))
    return 'valid',None,text
t0=time.monotonic()
with path.open('a',buffering=1) as f:
    while n<100:
        if stopped():sys.exit(8)
        assert len(records)<5000
        t=time.monotonic();s=100000+len(records)
        faulthandler.dump_traceback_later(650,exit=True)
        why,diag,text=check(s)
        faulthandler.cancel_dump_traceback_later()
        row=dict(seed=s,index=n,ok=(why=='valid'),status=why,error=diag,instruction=text,task=task,config=cfg,instruction_type=itype,manifest=pin,seconds=round(time.monotonic()-t,3))
        if why.endswith('error'):
            severe=['ModuleNotFoundError','ImportError','FileNotFoundError','OSError','CUDA error','out of memory','not compiled','undefined symbol','cuBLAS','Device lost','illegal memory','No module named','cannot import','CUDNN_STATUS','stream capture']
            if any(k in diag for k in severe) or (len(records)>=3 and all(r['error']==diag for r in records[-3:])):
                raise RuntimeError('Technical failure during validation: '+diag)
        f.write(json.dumps(row,ensure_ascii=False)+'\n')
        records.append(row);n+=int(row['ok'])
        if len(records)%10==1:print('CHECKED',task,cfg,len(records),n,round(time.monotonic()-t0,1),flush=True)
assert n==100
receipt=dict(n=n,candidates=len(records),task=task,config=cfg,manifest=pin,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
tmp=path.with_suffix('.tmp')
tmp.write_text(json.dumps(receipt));os.replace(tmp,path.with_suffix('.ok'))
