"""Closed-loop worker with the render fix. Runs the UNCHANGED run_rcv.py (plain, supervisor, untrained) or the UNCHANGED run_rule.py (--rule ...), same arguments.
Before the first env: rfx_common.install(). In-process additions, none changes a decision or an action:
  identity.render_fix and identity.env.render_fix = version + file hashes (so identity_sha256 AND env_sha256 differ from every run without the fix; the unchanged resume check refuses a mix, exit 7);
  every record (all arms, also plain and supervisor): render_fix (identity + STATS of this episode incl. env build / reset / same-state control) and frame_health_img (phases main / control).
New rule tag  --rule stall_retry_any  (the old tag stall_retry stays available and unchanged):
  query points = those of the supervisor arm (closed_loop_rc.query_trigger, unchanged; at most 3 queries, 1 intervention).  At a query point the arm retries iff the stall detector fired there,
  i.e. iff Tracker.stalled(step, step of the previous query) is true (step >= 48, >= 48 steps since the previous query, net movement of the end effector AND of the base over the last 48 steps
  each < 1.5 cm) - whatever label the trigger has.  The base code labels a grid step "grid" even when the detector fired; stall_retry continues there, stall_retry_any retries.  Otherwise continue.
  Logged per query: interventions[].stalled (the detector value passed to query_trigger), .grid_and_stalled (true where the two rules differ), .trigger (unchanged label), .still (as before).
RenderFault -> exit 77 -> the parent runs the shard again (valid episodes are skipped, the faulted episode has no record); after RFX_RETRY reruns LOUD_STOP + exit 4 (the queue stops the arm, exit 6)."""
import argparse, os, sys
H = os.path.dirname(os.path.abspath(__file__)); RCD = os.path.dirname(H); sys.path.insert(0, RCD)
import rfx_common as X  # noqa: E402
NEW = "stall_retry_any"


def install_any(W):
    t1, q1, e1 = W.CL.query_trigger, W.query, W.episode; Q = {}

    def trigger(steps, shift, cap, stall, *a, **k):
        r = t1(steps, shift, cap, stall, *a, **k); Q.update(step=steps, stall=bool(stall), trig=r); return r

    def query(a, si, sim, genv, uid, steps, cap, instr0, ps, tr, trig):
        v, act, iv = q1(a, si, sim, genv, uid, steps, cap, instr0, ps, tr, trig)
        if Q.get("step") != steps or Q.get("trig") != trig or (trig == "stall" and not Q["stall"]): raise W.Stop(4, NEW, "trigger bookkeeping", Q, steps, trig)
        iv["stalled"] = Q["stall"]
        if Q["stall"] and act["action"] != "retry": act = {"action": "retry"}; iv["decision"] = act; iv["grid_and_stalled"] = True
        return v, act, iv

    def episode(a, si, sim, genv, runner, infer, obs, uid, cap, rec):
        e1(a, si, sim, genv, runner, infer, obs, uid, cap, rec)
        if any((i["executed"] == "retry") != i["stalled"] for i in rec["interventions"]): raise W.Stop(4, NEW, "broke its own rule")
    W.CL.query_trigger, W.query, W.episode = trigger, query, episode


def child(argv):
    ap = argparse.ArgumentParser(allow_abbrev=False, add_help=False); ap.add_argument("--rule"); ap.add_argument("--rule-p", type=float); ap.add_argument("--rule-seed", type=int); ap.add_argument("--out"); a, rest = ap.parse_known_args(argv); rest += ["--out", a.out]
    sys.path[:0] = [H]; X.ident(("closed_loop/run_fix.py", "closed_loop/queue_fix.py"))
    if a.rule:
        import run_rule as U
        W = U.W; U.RULES = tuple(U.RULES) + ((NEW,) if a.rule == NEW else ()); U.install(a.rule, a.rule_p, a.rule_seed); rest += ["--policy", "sup"]
        if a.rule == NEW: install_any(W)
    else: import run_rcv as W
    F = X.install(); id1, ep1, co1 = W.identity, W.episode, W.control

    def identity(b): d, si = id1(b); d["render_fix"] = dict(X.RFID); d["env"] = dict(d["env"], render_fix=dict(X.RFID)); return d, si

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
