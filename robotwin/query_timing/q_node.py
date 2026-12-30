"""Single-device launcher. The scheduler can also share a run across isolated devices."""
from pathlib import Path
import argparse
import json
import os
import sys

if not __debug__:
    raise SystemExit("Run without -O so that all integrity checks are active.")
E = os.environ
Q = Path(__file__).resolve().parent
H = Q.parent / "render_guard"
sys.path[:0] = [str(Q), str(Q.parent / "controls")]
import r_node as RN
from query_schedule import offset
from identity import manifest, templates, WEIGHT_SHA
N, C = RN.N, RN.CN
T = sorted(C.RC.holdout_tasks())
assert len(T) == 10
tag = manifest()


class Clock:
    def __init__(self,base,root,task=None,condition=None,block=None):
        self.base=base
        self.rss_gb=16.0
        self.root=str(Path(root).resolve())
        self.p=Path(self.root)
        self.cached=set()
        self.deadline={}
        for sub in ('ident','out','cache','done','claim'):(self.p/sub).mkdir(parents=True,exist_ok=True)
        self.ident={}
        proto = templates(C, RN)
        for b in range(10):
            for a in ('plain','first','reserve'):
                q=proto[int(a!='plain')].copy()
                q.update(set='independent1227',schedule=a,block=b,n=10,seed0=offset(b),manifest=tag)
                if a!='plain':q['plain_ident']=self.ident['plain',b]['ident_sha']
                self.ident[a,b]=C.seal(q);C.bind(self.ip(a,b),q)
        # Long tasks and expensive expert screens go first. Never order by policy outcome.
        order=['put_object_cabinet','put_bottles_dustbin','open_microwave','place_burger_fries',
               'move_stapler_pad','place_a2b_left','place_a2b_right','place_phone_stand','place_mouse_pad','place_empty_cup']
        assert set(order)==set(T)
        # Alternate the two priority orders. Release both comparisons after the plain block.
        self.units=[]
        for t in order:
            triples=[(b,c,t) for b in range(10) for c in ('rand','clean')]
            self.units+=[(a,)+u for u in triples for a in (('first','reserve') if u[0]%2==0 else ('reserve','first'))]
            self.units+=[('plain',)+u for u in triples]
        assert len(set(self.units))==600
        self.units = [(a,b,c,t) for a,b,c,t in self.units
                      if (task is None or task == t)
                      and (condition is None or condition == c)
                      and (block is None or block == b)]
        assert self.units
    def ip(self,a,b):return str(self.p/'ident'/(a+str(b)+'.json'))
    def name(self,u):return '.'.join(map(str,u))
    def out(self,u):return str(self.p/'out'/(self.name(u)+'.jsonl'))
    def done(self,u):
        if u in self.cached:return True
        if (self.p/'done'/(self.name(u)+'.json')).is_file():
            record = json.loads((self.p/'done'/(self.name(u)+'.json')).read_text())
            if (record["ident_sha"] != self.ident[u[:2]]["ident_sha"] or record["rows"] != 10
                    or record["sha"] != C.fsha(self.out(u)) or record["rollout_errors"]):
                raise RuntimeError(f"Invalid completed block {u}. Use a new RT_RUNS directory.")
            self.cached.add(u);return True
        return False
    def ready(self,u):
        if self.done(u):return False
        if u[0]!='plain' and not self.done(('plain',)+u[1:]):return False
        return True
    def blocked(self,cl):
        return any(not self.done(('plain',)+u[1:]) and cl.fresh(self.name(('plain',)+u[1:])) and (self.p/'claim'/self.name(('plain',)+u[1:])).exists() for u in self.units if u[0]=='plain')
    def start(self,u,s,g,log):
        a,b,c,t=u
        assert g==0 and self.ready(u)
        out=self.out(u)
        plain=('plain',b,c,t)
        cache=str(self.p/'cache'/(self.name(plain)+'.jsonl'))
        if a=='plain':N.close_line(cache)
        else:assert Path(cache).is_file()
        cmd=[E['PY_ROBOTWIN'],'-u',str(H/'gx_worker.py'),str(Q/'q_worker.py'),'run',
             '--task',t,'--config',c,'--arm','none' if a=='plain' else 'sup','--out',out,'--n','10',
             '--policy-port',str(self.base),'--identity',self.ip(a,b),'--label',a,'--expert-cache',cache,
             '--max-episodes','10','--seed0',str(offset(b)),'--img-dir',N.L+'/img/'+self.name(u)]
        if a!='plain':cmd+=['--pair-with',self.out(plain),'--strict','--sup-port','1','--arms','cont,retry']
        return N.spawn(cmd,log,N.sim_env(g,RULE_SR=str(Q.parent),VPGCL_ALLOW_EVAL='1'),E['ROBOTWIN_ROOT'])
    def finish(self,u,rc,txt,last):
        p=Path(self.out(u))
        info=dict(ident_sha=self.ident[u[:2]]['ident_sha'])
        if rc!=0 or 'WORKER_END' not in txt[-3000:]:return 'fail',dict(info,rc=rc,reason='interrupted')
        data=[json.loads(r) for r in p.read_text().splitlines() if r.strip()]
        assert len(data)==10
        for j,x in enumerate(data):
            assert x['idx']==j and x['ident_sha']==info['ident_sha'] and x['clock_audit']['group']==u[0]
            assert x['task']==u[3] and x['config']==u[2] and offset(u[1])<=x['seed']<offset(u[1])+100000
            assert x['render_guard']['name']=='nan_origin_miss' and x['steps']>0
        if any(x['rollout_error'] for x in data):
            raise RuntimeError(f"Simulator error for {u}. Check the run log.")
        return 'done',dict(info,rows=len(data),sha=C.fsha(str(p)),rollout_errors=sum(bool(x['rollout_error']) for x in data))

def main():
    import tempfile
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--plan', action='store_true', help='validate identities and show the roster on CPU')
    mode.add_argument('--run', action='store_true', help='evaluate on a dedicated, isolated GPU')
    mode.add_argument('--check', action='store_true', help='verify a completed run without a simulator')
    parser.add_argument('--task', choices=T)
    parser.add_argument('--condition', choices=['clean', 'rand'])
    parser.add_argument('--block', type=int, choices=range(10))
    args = parser.parse_args()
    subset = args.task, args.condition, args.block
    if args.plan:
        with tempfile.TemporaryDirectory() as tmp:
            w = Clock(0, tmp, *subset)
            assert len(w.units) == (1 if args.task else 10) * (1 if args.condition else 2) * (1 if args.block is not None else 10) * 3
            assert all(w.ready(u) == (u[0] == 'plain') for u in w.units)
            print(f"{len(w.units)} units, {10*len(w.units)} episodes, {len(w.units)//3*10} paired starts")
            print("tasks:", ", ".join(sorted(set(u[-1] for u in w.units))))
            print("block offsets:", sorted(set(offset(u[1]) for u in w.units)))
            print("code manifest:", tag)
            return 0
    root = Path(E['RT_RUNS'])/'query_timing'
    if args.check:
        from check_run import check
        return check(root, subset)
    if E.get("C_NGPU") != "1":
        parser.error("Run one process per single-GPU allocation.")
    sims = int(E.get('VC_SIMS', '3'))
    if not 1 <= sims <= 3:
        parser.error("VC_SIMS must be 1, 2 or 3")
    weights = Path(E['RT_CKPT_DIR'])/'lingbot_rep_view'/'model.safetensors'
    if C.fsha(weights) != WEIGHT_SHA:
        parser.error("LingBot-VLA weight SHA-256 mismatch")
    base = N.free_base(40)
    w = Clock(base, root, *subset)
    if all(w.done(u) for u in w.units):
        print("All requested units already verified")
        return 0
    logs = N.L+'/logs'
    os.makedirs(logs, exist_ok=True)
    server = [N.policy_server(0, base, logs)]
    try:
        N.wait_ready(server)
        N.say('QUERY_STUDY', tag, 'units', len(w.units), 'slots', sims)
        return N.drive(w, server, [0]*sims)
    finally:
        for proc in server:
            if proc.poll() is None:
                N.stop(proc)


if __name__ == '__main__':
    sys.exit(main())
