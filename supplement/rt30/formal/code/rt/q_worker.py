"""Execute one 10-start unit with the established guarded runner. Read only frozen sources."""
import hashlib,sys,os,json,time
from pathlib import Path
Q=Path(__file__).resolve().parent
sys.path.insert(0,str(Q))
from schedule import offset
E=os.environ
V=Path(E['V']); SR=V/'sup_rt'
sys.path[:0]=[str(V.parent/'rule_c1225'),str(SR/'vpg_cl_c'),str(SR/'vpg_rt'),str(SR)]
import rule_rt as rule
M=rule.M
RC=M.RC
import rt_sim as RS
args=sys.argv
arg=lambda k:args[args.index(k)+1]
ident=json.load(open(arg('--identity')))
name=ident['schedule']
b=ident['block']
low=offset(b)
assert __debug__ and name in ('plain','rule','reach')
assert ident['set']=='ij_reach_formal30' and ident['seed0']==int(arg('--seed0'))==low
assert ident['n']==int(arg('--n'))==10 and RC.EVAL_SEED0==100000
assert arg('--arm')==('none' if name=='plain' else 'sup')
assert arg('--task') in RC.holdout_tasks() and arg('--config') in RC.CONFIGS
assert (RC.CHUNK,RC.CK_GRID,RC.CK_MIN,RC.MIN_LEFT)==(50,100,100,100)
assert ident['manifest']==hashlib.sha256((Q/'SHA256SUMS').read_bytes()).hexdigest()
# New evaluation offsets are confined to this process. Preserve the frozen training split.
RC.EVAL_SEED0=low
audit={'seed':None}
orig_expert=M.CL.expert_cached
def expert(renv,seed,path):
    assert low<=seed<low+100000
    if name!='plain':
        key='%s|%s|%d'%(renv.task,renv.cfg_name,seed)
        assert any(v['key']==key and v['ok'] for v in map(json.loads,open(path)))
    return orig_expert(renv,seed,path)
M.CL.expert_cached=expert
orig_key=RC.cl_noise_key
def episode(task,cfg,seed):
    audit.clear()
    audit.update(seed=int(seed),group=name,block=b,eligible=[],used=0,stalls=0)
    return orig_key(task,cfg,seed)
RC.cl_noise_key=episode
raw_trigger=RC.ck_trigger
# A decision depends on current motion and budget only. Digests are for audit after execution.
def note(t,s,h,admitted):
    if 100<=t<=h-100:
        st=state[0]
        audit['eligible'].append([int(t),int(s),int(bool(admitted)),RS.chunks_digest(st['chunks'])])
    if admitted:
        audit['used']+=1
        audit['stalls']+=int(s)
memo={};VA=rule.VA

tag=arg('--task')
def timed(step,stalled,cap,*a,**kw):
    raw=raw_trigger(step,stalled,cap,*a,**kw)
    result=raw if stalled and audit['used']==0 else None
    note(step,stalled,cap,result)
    if result:
        memo.clear();memo.update(step=step)
    return result
def ask(port,q,timeout=600.):
    if q['mode']=='ping':return dict(ident['server'],ok=True)
    if q['mode']!='score':raise RuntimeError('unexpected request')
    assert memo['step']==q['obs']['progress']['step']
    a={'action':'continue'}
    if name=='rule':a={'action':'retry'}
    if name=='reach' and q['cands']['pregrasp']:
        assert len(q['cands']['pregrasp'])==1
        a=dict(action='pregrasp',object=q['cands']['pregrasp'][0])
    return dict(action=a,raw_action=a,scores=dict(memo,arm=name),margin=None,tau=None,gate=M.GV.VERSION,score_mode=ident['server']['score_mode'],vis_mode='image' if name=='reach' else None,n_images=int(name=='reach'),latency_s=0.)
if name!='plain':
    RC.ck_trigger=timed
    RC.ask_server=ask

# Record the unmodified plain path without submitting any query or calling a model.
state=[None]
base_run=RS.run_policy
def tracked(renv,pol,st,render='chunk',on_chunk=None,until=None):
    def chunk(obs,st_):
        state[0]=st_
        if name=='plain' and 100<=renv.steps<=renv.cap-100:
            mv,ch=RS.motion(st_,1)
            note(renv.steps,RC.stalled(mv,ch) if mv['left'] is not None else False,renv.cap,False)
        return on_chunk(obs,st_) if on_chunk else False
    return base_run(renv,pol,st,render=render,on_chunk=chunk,until=until)
RS.run_policy=tracked
class Record:
    def __getattr__(self,k):return getattr(json,k)
    def dumps(self,obj,*a,**kw):
        if isinstance(obj,dict) and 'digest' in obj and 'idx' in obj:
            assert obj['seed']==audit['seed'] and audit['used']==obj['n_queries']<=1
            assert audit['stalls']==audit['used']
            assert 0<=obj['n_interv']<=min(1,audit['used'])
            assert sum('intervention' in x for x in obj['queries'])==obj['n_interv']
            assert all(x['stalled'] and x['scores']['arm']==name for x in obj['queries'])
            if name=='rule':assert obj['n_interv']==audit['used']
            obj=dict(obj,clock_audit=dict(audit))
        return json.dumps(obj,*a,**kw)
M.json=Record()
M.main()
