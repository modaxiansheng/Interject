import argparse, os, sys
H = os.path.dirname(os.path.abspath(__file__)); RCD = os.path.dirname(H); sys.path.insert(0, os.path.join(RCD,"fix_c1225"))
import rfx_common as X  # noqa: E402
NEW = "stall_retry_any"


import json
ARM=os.environ['RCV_ARM']
priors=json.load(open(os.path.join(H,'prior.json')))
def visual(files,prompt,long=False):
    import socket,json
    with socket.create_connection(('127.0.0.1',47861),timeout=360) as c:
        c.sendall(json.dumps({'files':files,'prompt':prompt,'long':long}).encode()+b'\n')
        r=json.loads(c.makefile('rb').readline())
        if 'error' in r:raise RuntimeError(r)
        return dict(r,prompt=prompt)

def install_matched(W):
    import rclogic as L, copy
    ref=json.load(open(os.path.join(H,'hist.json')))
    arms=('plain','rule','lookup','clock','interject')
    def episode(a,si,sim,genv,runner,infer,obs,uid,cap,rec):
        goal=rec['instruction'];t=rec['task'];home=sim.proprio(obs)[0].copy()
        ps=sim.PolicyState(obs,W.G.OBS_H,W.G.OBS_I,a.to_state);tr=W.make_trace(sim,obs)
        steps=nc=0;last=-1000000;ok=False;prev=obs;prior=priors[t]['net']>0
        pending={h:[] for h in arms};assigned={};branches={};forks={};n=0
        def propose(trigger,stall):
            o=tr.observe(steps,cap);risk=L.score(t,o,ref)
            late=steps>=ref['time'].get(t,cap*.5)
            a0='retry' if stall else 'continue'
            a1='retry' if stall and prior else 'continue'
            a2='retry' if stall and risk>=.007 else 'continue'
            a3='continue';score={};cue=''
            if 'interject' not in assigned and (stall or late):
                first=W.G.save_imgs(a.img,uid,steps,prev,tag='before')
                now=W.G.save_imgs(a.img,uid,steps,ps.last)
                paths=[os.path.join(a.img,z) for z in (first['agentview_left'],now['agentview_left'],now['eye_in_hand'])]
                prompts=L.questions(goal)
                f,g=[visual(paths,q) for q in prompts[:2]]
                v=L.votes(f['choice'],g['choice'])
                score=dict(v=v,votes=f['choice']+g['choice'],seconds=f['seconds']+g['seconds'],images=[W.fsha(z)for z in paths])
                a3=L.decide(stall,late,risk,v)
                if a3=='subgoal':
                    u=visual(paths,prompts[2],True);cue=u['text'].split('\n')[0].strip('" ')
                    score['seconds']+=u['seconds']
                    if not 2<=len(cue.split())<=18 or any(k in cue for k in '<>{}:'):a3='continue';cue=''
            return zip(arms[1:],(a0,a1,a2,a3)),o,risk,late,score,cue
        # Run the common prefix once. Freeze all choices from current observations before
        # any intervention suffix is executed. No branch has a second intervention.
        while steps<cap and not ok:
            if not ps.plan:
                stall=tr.stalled(steps,last)
                trigger=W.CL.query_trigger(steps,0,cap,stall,-1,0,n,W.UG.MAX_I,W.UG.MAX_Q)
                if trigger and len(assigned)<4:
                    last=steps;n+=1
                    acts,o,risk,late,score,cue=propose(trigger,stall)
                    for h,act in acts:
                        if h in assigned:continue
                        pending[h].append(dict(step=steps,stalled=bool(stall),risk=risk,late=bool(late),visual=score if h=='interject' else {},act=act,obs=o))
                        if act=='continue':continue
                        tag=str(steps)+'/'+act
                        if steps not in forks:forks[steps]=W.fork(sim,genv,ps,tr,steps,nc)
                        assigned[h]=tag
                        branches[tag]=(steps,act,cue if act=='subgoal' else '')
                prev=ps.last
                ps.plan.extend(infer(ps,goal,sim.stream_seed(uid,nc)));nc+=1;tr.n_calls+=1
            _,ok,dn=runner.step(ps.plan.popleft(),ps,tr);steps+=1
            if dn:break
        ends={'trunk':dict(success=bool(ok),steps=steps,digest=tr.digest.hexdigest())}
        rec.update(success=bool(ok),steps=steps,n_queries=n,action_sha=tr.digest.hexdigest())
        a.trace=[]
        # The caller supplies a state digest check and restores the Python/NumPy RNGs.
        for tag,(start,act,cue) in sorted(branches.items()):
            f=forks[start];W.back(sim,genv,f)
            assert sim.phys_digest(genv)==f['crc']
            b=f['ps'].copy();v=copy.copy(f['tr']);v.eef=list(v.eef);v.base=list(v.base);v.digest=v.digest.copy()
            j=start;calls=f['nc'];win=False
            if act=='retry':j,win=runner.retry(b,v,j,cap,home)
            else:assert act=='subgoal' and cue
            end=j
            while j<cap and not win:
                if not b.plan:
                    instr=cue if cue and j<start+W.G.SUBH else goal
                    b.plan.extend(infer(b,instr,sim.stream_seed(uid,calls)));calls+=1;v.n_calls+=1
                _,win,dn=runner.step(b.plan.popleft(),b,v);j+=1
                if dn:break
            ends[tag]=dict(success=bool(win),steps=j,digest=v.digest.hexdigest(),fork_crc=int(f['crc']),prefix=f['tr'].digest.hexdigest(),end_action=end,cue=cue)
        rec.update(arms={h:dict(key=assigned.get(h,'trunk'),q=pending[h])for h in arms},ends=ends)
    W.episode=episode

def child(argv):
    ap = argparse.ArgumentParser(allow_abbrev=False, add_help=False); ap.add_argument("--rule"); ap.add_argument("--rule-p", type=float); ap.add_argument("--rule-seed", type=int); ap.add_argument("--out"); a, rest = ap.parse_known_args(argv); rest += ["--out", a.out]
    sys.path[:0] = [os.path.join(RCD, "rule_cl_c1225"), os.path.join(RCD, "vpg_rc_train/cl")]; X.ident(("run_fix.py", "queue_fix.py"))
    assert not a.rule and ARM=='interject'
    import run_rcv as W
    install_matched(W)
    def cohort(R,kind):
        import csv
        expected=list(csv.DictReader(open(os.path.join(H,'jobs_'+os.environ['SLOT']+'.csv'))))
        official={x['id']:x for x in W.CL.episodes('pretrain',15007,50,per_task=18)}
        if kind!='matched15007' or expected!=R or len(R)!=150 or len({x['id']for x in R})!=150:raise ValueError('manifest')
        for r in R:
            q=official[r['id']]
            if q['task']!=r['task'] or r['split']!='pretrain' or int(r['build_seed'])!=15007 or int(r['ep_seed'])!=q['ep_seed']:raise ValueError('seed')
        return R
    W.check_table=cohort
    F = X.install(); id1, ep1, co1 = W.identity, W.episode, W.control

    def identity(b): d, si = id1(b); d.update(live_arm=ARM,live_manifest=W.fsha(os.path.join(H,"SHA256SUMS"))); d["render_fix"] = dict(X.RFID); d["env"] = dict(d["env"], render_fix=dict(X.RFID)); return d, si

    def episode(b, si, sim, genv, runner, infer, obs, uid, cap, rec):
        X.CUR.update(id=uid, shard=b.shard); X.HC.reset("main")
        try: ep1(b, si, sim, genv, runner, X.HC.wrap(infer), obs, uid, cap, rec)
        finally: X.finish(rec, F, genv, [i.get("vpg") for i in rec.get("interventions", [])])

    def control(*x): X.HC.phase("control"); return co1(*x)
    W.identity, W.episode, W.control = identity, episode, control; sys.argv = [W.__file__] + rest
    try: W.main()
    except F.RenderFault: X.requeue_exit(F, os.path.dirname(os.path.abspath(a.out)))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["--rfx-child"]: child(a[1:])
    else: sys.exit(X.supervise(os.path.abspath(__file__), a, 4))
