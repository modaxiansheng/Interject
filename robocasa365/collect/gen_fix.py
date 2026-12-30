"""Generator worker with the render fix: runs the UNCHANGED gen_vpg_rc.py (which patches the unchanged gen_branches_rc.py in memory). Same arguments as gen_vpg_rc.py.
Before the first env: rfx_common.install() (render_fix_rc.install() + counters). In-process additions, none changes a decision or an action:
  vexec_rc.INFO (record field vpg_cfg) gets the key render_fix = identity; each trunk record gets render_fix (identity + STATS) and frame_health_img.
  The trunk record is the local `rec` of gen_branches_rc.run at the time it calls gym.make; the counters are written when the unchanged code closes the env (just before it dumps the record).
RenderFault -> exit 77 -> the parent runs the shard again (finished trunks are skipped); after RFX_RETRY reruns: marker <out dir>/RENDER_FAULT_PERSISTENT.<shard>, exit 7 (vqueue_fix.py stops the queue)."""
import os, runpy, sys
H = os.path.dirname(os.path.abspath(__file__)); RCD = os.path.dirname(H); G = os.path.join(H, "gen_vpg_rc.py"); sys.path.insert(0, RCD)
import rfx_common as X  # noqa: E402


def child(args):
    sys.path[:0] = [H]; X.ident(("collect/gen_fix.py", "collect/vqueue_fix.py")); F = X.install()
    import gymnasium, rc_sim, vexec_rc as VX

    class M(type(VX)):
        def __setattr__(s, k, v): super().__setattr__(k, dict(v, render_fix=dict(X.RFID)) if k == "INFO" else v)
    VX.__class__ = M; make0, restore0, loud0 = gymnasium.make, rc_sim.restore, VX.loud

    def make(*a, **k):
        env = make0(*a, **k); fr = sys._getframe(1); rec = fr.f_locals.get("rec") if fr.f_code.co_name == "run" else None
        if isinstance(rec, dict) and "id" in rec and "cfg" in rec:
            X.CUR.update(id=rec["id"]); X.HC.reset("trunk"); u = env.unwrapped; close0 = u.close

            def close():
                try: X.finish(rec, F, u, [c.get("vpg") for c in rec.get("checkpoints") or []])
                except Exception as e: print("RFX_FINISH_ERROR", repr(e)[:300], flush=True)  # noqa: BLE001
                return close0()
            u.close = close
        return env

    def restore(g, s): X.HC.phase("branch"); return restore0(g, s)
    gymnasium.make = make; rc_sim.restore = restore; VX.loud = lambda inf, ec: X.HC.wrap(loud0(inf, ec))
    sys.argv = [G] + args
    try: runpy.run_path(G, run_name="__main__")
    except F.RenderFault: X.requeue_exit(F, os.path.dirname(os.path.abspath(args[2])))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["--rfx-child"]: child(a[1:])
    else: sys.exit(X.supervise(os.path.abspath(__file__), a, 7, os.path.join(os.path.dirname(os.path.abspath(a[2])), "RENDER_FAULT_PERSISTENT.%s" % os.environ.get("SUP_SHARD", "0/1").split("/")[0])))
