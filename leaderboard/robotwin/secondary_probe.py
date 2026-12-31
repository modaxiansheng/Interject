"""Off-stream, hash-only comparison for simulator compatibility. No episode results."""
from pathlib import Path as P
import sys,os,json,hashlib,random,time,faulthandler
import numpy as np
side=sys.argv.pop()
assert side in ('native','guard')
from secondary_guard import install
import rollouts as r
def sha(b):return hashlib.sha256(b).hexdigest()
def fingerprint(xs):
    h=hashlib.sha256()
    for a in xs:
        h.update(repr((a.dtype.str,a.shape)).encode());h.update(a.tobytes())
    return h.hexdigest()
assert r.phase=='rank' and r.arm=='interject'
plan=json.loads((P(__file__).resolve().parent/'secondary_probe.json').read_text())
assert len(plan['samples'])==4
guard=None
if side=='guard':
    guard=install()
    assert guard[0]==plan['shader']
faulthandler.dump_traceback_later(640,exit=True)
out=[]
for x in plan['samples']:
    assert x['pin']==plan['source'] and x['rank']==0
    task,cfg=r.units[x['index']];assert task in ('open_microwave','stack_blocks_two')
    seed=x['seed']
    assert 0<=seed-3000000-x['index']*1000<150
    random.seed(0);np.random.seed(0)
    args=r.config(task,cfg);assert args['eval_instruction']==x['kind']
    env=r.ep.class_decorator(task);env.suc=0;env.test_num=0
    env.setup_demo(now_ep_num=0,seed=seed,is_test=True,**args)
    try:
        uid=f'smoke|{cfg}|{task}|000'
        def noise(i):return int(sha(f'evo01/{uid}/{i}'.encode())[:8],16)
        text=x['instruction'];env.set_instruction(instruction=text);obs,do=r.callbacks(env,text)
        rgb,q,xyz=obs();states=[q.copy()];poses=[xyz.copy()];images=[a.copy()for a in rgb]
        actions,_=r.controller.act(rgb,q,task,text,noise(0))
        for j,b in enumerate(actions):
            assert not do(b)
            if j==len(actions)-1:
                rgb,q,xyz=obs()
            else:q=r.intermediate_state(env)
            states.append(q.copy())
        poses.append(xyz);images.extend(rgb)
        other,_=r.controller.act(rgb,q,task,text,noise(1))
        mt=np.random.get_state()
        rng=sha(mt[1].tobytes()+repr((mt[0],*mt[2:],random.getstate())).encode())
        assert len(images)==6 and len(states)==38
        result=dict(task=task,cfg=cfg,seed=seed,images=fingerprint(images),poses=fingerprint(poses),
                    joints=fingerprint(states),proposals=fingerprint([actions,other]),rng=rng)
        out.append(result)
        print('IMAGE_CHECK',side,task,cfg,flush=True)
    finally:env.close_env()
faulthandler.cancel_dump_traceback_later()
(r.RUN/('probe_'+side+'_'+os.environ['RUN_LABEL']+'.json')).write_text(json.dumps(dict(manifest=r.pin,guard=guard,tests=out),sort_keys=True)+'\n')

