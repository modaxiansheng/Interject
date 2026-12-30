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

def install_any(W):
    t1, q1, e1 = W.CL.query_trigger, W.query, W.episode; Q = {}

    def trigger(steps, shift, cap, stall, *a, **k):
        r = t1(steps, shift, cap, stall, *a, **k); Q.update(step=steps, stall=bool(stall), trig=r); return r

    def query(a, si, sim, genv, uid, steps, cap, instr0, ps, tr, trig):
        v, act, iv = q1(a, si, sim, genv, uid, steps, cap, instr0, ps, tr, trig)
        if Q.get("step") != steps or Q.get("trig") != trig or (trig == "stall" and not Q["stall"]): raise W.Stop(4, NEW, "trigger bookkeeping", Q, steps, trig)
        iv["stalled"] = Q["stall"]
        iv["grid_and_stalled"] = trig=="grid" and Q["stall"]
        prior=priors[uid.split('|')[2]]['net']>0
        act={'action':'continue'}
        iv.update(arm=ARM,visual=None,prior=prior)
        if Q["stall"]:
            import contact
            grip=iv['obs']['gripper']
            hit=contact.deploy(grip['closed'],grip['width'],steps,cap)
            iv['conflict']=hit
            assert ARM in ('sensor','contact')
            if ARM=='contact' and not hit:
                rel=W.G.save_imgs(a.img,uid,steps,ps.last)
                files=[os.path.join(a.img,rel[k]) for k in ('agentview_left','agentview_right','eye_in_hand')]
                qa,qb=[visual(files,t) for t in contact.prompts(instr0)]
                iv.update(visual=qa,empty_view=qb,img_sha={k:W.fsha(os.path.join(a.img,p))[:16] for k,p in rel.items()})
                hit=contact.deploy(grip['closed'],grip['width'],steps,cap,qa['choice'],qb['choice'])
            if hit:act={'action':'retry'}
        iv['decision']=act
        return v,act,iv
    def episode(a, si, sim, genv, runner, infer, obs, uid, cap, rec):
        e1(a, si, sim, genv, runner, infer, obs, uid, cap, rec)
        rec["arm"]=ARM
        if any((i["executed"] != "continue") and not i["stalled"] for i in rec["interventions"]): raise W.Stop(4, NEW, "broke its own rule")
    W.CL.query_trigger, W.query, W.episode = trigger, query, episode


def child(argv):
    ap = argparse.ArgumentParser(allow_abbrev=False, add_help=False); ap.add_argument("--rule"); ap.add_argument("--rule-p", type=float); ap.add_argument("--rule-seed", type=int); ap.add_argument("--out"); a, rest = ap.parse_known_args(argv); rest += ["--out", a.out]
    sys.path[:0] = [os.path.join(RCD, "rule_cl_c1225"), os.path.join(RCD, "vpg_rc_train/cl")]; X.ident(("run_fix.py", "queue_fix.py"))
    if a.rule:
        import run_rule as U
        W = U.W; U.RULES = tuple(U.RULES) + ((NEW,) if a.rule == NEW else ()); U.install(a.rule, a.rule_p, a.rule_seed); rest += ["--policy", "sup"]
        if a.rule == NEW: install_any(W)
    else: import run_rcv as W
    def cohort(R,kind):
        import csv
        expected=list(csv.DictReader(open(os.path.join(H,'jobs_'+os.environ['SLOT']+'.csv'))))
        official={x['id']:x for x in W.CL.episodes('pretrain',5007,50,per_task=6)}
        if kind!='matched5007' or expected!=R or len(R)!=100 or len({x['id']for x in R})!=100:raise ValueError('manifest')
        for r in R:
            q=official[r['id']]
            if q['task']!=r['task'] or r['split']!='pretrain' or int(r['build_seed'])!=5007 or int(r['ep_seed'])!=q['ep_seed']:raise ValueError('seed')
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
