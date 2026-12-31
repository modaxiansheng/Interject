"""Frozen policy inference. Row-specific normal draws are independent of request order."""
from pathlib import Path as P
import os,time,multiprocessing as mp,multiprocessing.connection as ipc,sys,json,hashlib
import numpy as np
from simulate import worker
base=P(os.environ['ROOT']);out=P(os.environ['RUN'])
recipe=json.load((base/'plan.json').open())
def load():
    sys.path.insert(0,os.environ['RPENT_ROOT'])
    import torch
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    assert torch.cuda.device_count()==1
    from rpent.robots.components.pi05_vla_server import PI05_EMBODIMENTS,build_model_cfg
    from rlinf.models.embodiment.openpi import get_model
    p=P(os.environ['PI05_CHECKPOINT_PATH'])
    cfg=build_model_cfg(model_path=str(p),emb_cfg=PI05_EMBODIMENTS['libero'])
    assert (p/'model.safetensors.sha256').read_text().split()[0]==recipe['weights']
    model=get_model(cfg,torch_dtype=None).cuda().eval()
    assert not model.training and not model.config.use_dsrl
    model.requires_grad_(False)
    original=model.sample_noise
    seeds=[];draw=0
    def seeded(shape,device):
        nonlocal draw
        assert int(shape[0])==len(seeds)
        per=(1,)+tuple(shape)[1:]
        values=[]
        for s in seeds:
            sk=(s+draw*2654435761)%(2**32)
            torch.cuda.manual_seed(sk)
            values.append(original(per,device))
        draw+=1
        return torch.cat(values,dim=0)
    model.sample_noise=seeded
    @torch.no_grad()
    def run(requests):
        nonlocal draw
        a,b,s,instr,z=zip(*requests)
        seeds[:]=list(z);draw=0
        o=dict(main_images=np.stack(a),wrist_images=np.stack(b),extra_view_images=None,states=np.stack(s),task_descriptions=list(instr))
        actions,_=model.predict_action_batch(o,mode='eval')
        ans=actions.detach().float().cpu().numpy()
        assert draw>0 and ans.shape==(len(requests),5,7), (draw,ans.shape)
        assert np.isfinite(ans).all()
        return ans
    print('POLICY READY',torch.cuda.get_device_name(),torch.__version__,torch.cuda.memory_allocated(),flush=True)
    return run
def serve(policy,smoke,parts,infer):
    dst=out/policy;dst.mkdir(exist_ok=True)
    groups={};ctx=mp.get_context('spawn')
    for k,chunk in enumerate(parts):
        if not chunk:continue
        a,b=ctx.Pipe();p=ctx.Process(target=worker,args=(k,b,chunk,policy,smoke));p.start();b.close()
        groups[a]=p
    pending=set(groups);n=0;t=time.monotonic();stamp=t;last=t
    try:
        while pending:
            ready=ipc.wait(pending,timeout=1.)
            if not ready:
                if time.monotonic()-last>900:raise TimeoutError('simulation detached')
                continue
            last=time.monotonic()
            req=[];dsts=[]
            start=last
            while ready:
                for c in ready:
                    payload=c.recv()
                    if payload is None:
                        pending.remove(c);continue
                    dsts.append(c);req.append(payload)
                left=pending-set(dsts)
                if not left:break
                ready=ipc.wait(left,timeout=max(0.,.007-(time.monotonic()-start)))
            if req:
                t0=time.monotonic();y=infer(req);dt=time.monotonic()-t0;n+=len(req)
                for c,chunk in zip(dsts,y):c.send((chunk,(len(req),dt)))
                if time.monotonic()-stamp>=100 or n<=6:
                    print('INFER',policy,n,'chunks',round(time.monotonic()-t,2),'s',len(pending),'active',flush=True);stamp=time.monotonic()
        for c,p in groups.items():
            p.join(60);assert p.exitcode==0,(p.pid,p.exitcode)
        seen=set()
        for f in dst.glob('out_*.jsonl'):
            for l in f.open():
                r=json.loads(l);key=(r['index'],r['init_state'])
                assert r['manifest']==os.environ['PIN'] and r['policy']==policy and key not in seen
                seen.add(key)
        assert seen=={tuple(j)for ch in parts for j in ch}
        (dst/'FINISHED').touch()
        print('ARM DONE',policy,len(seen),'seconds',round(time.monotonic()-t,1),flush=True)
    finally:
        for c,p in groups.items():
            c.close()
            if p.is_alive():p.terminate()
        for p in groups.values():
            p.join(6)
            if p.is_alive():p.kill();p.join(20)
def main():
    parts=recipe['items'][int(os.environ['SLOT'])]
    assert recipe['stage'] in ('rank','smoke')
    model=load()
    for policy in recipe['arms']:
        if not (out/policy/'FINISHED').exists():serve(policy,recipe['stage']=='smoke',parts,model)
if __name__=='__main__':main()
