"""gen_branches_rc.py + the vpregrasp arm. The original file is not changed: its source is read, each replacement below must match exactly once, and the result is executed in memory.
usage (same as gen_branches_rc.py run): VPG_PORT=<localiser port> python gen_vpg_rc.py run <jobs.csv> <out.jsonl> --xr-port .. --cand-source llm --cand-port ..
Gate refused -> the arm does nothing. Same snapshot + same noise stream = the cont branch j, so its result is copied (vpg.copied_from_cont=true) instead of simulated twice; VPG_VERIFY=1 really re-runs j=0 and records the comparison."""
import hashlib, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); F = os.path.join(HERE, "gen_branches_rc.py")
sys.path.insert(0, HERE); os.environ.setdefault("SUP_RC_ARMS", "cont,retry,rephrase,subgoal,vpregrasp")
import vexec_rc as VX
sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()[:16]
SRC_SHA = "c4ff3ed80cc83455"; assert sha(F) == SRC_SHA, "gen_branches_rc.py changed: " + sha(F)
VX.INFO = {"gate": VX.VG.VERSION, "hover": VX.HOVER, "safe": VX.SAFE, "sha": {f: sha(os.path.join(HERE, f)) for f in ("gen_vpg_rc.py", "vexec_rc.py", "vgate.py", "vserve_rc.py")}}
VX.PORT = int(os.environ["VPG_PORT"]); VX.VERIFY = os.environ.get("VPG_VERIFY") == "1"


def decide_at(genv, sv, instr, uid, rc_sim, imgroot):
    rc_sim.restore(genv, sv["snap"]); v = VX.decide(genv, instr, VX.PORT, os.path.join(imgroot, uid.replace("|", "_"), "loc%04d" % sv["step"])); sv["vpg"] = v; sv["vpg_truth"] = VX.truth(genv, v); return v


def degraded(sv, run_, j, execute):
    c = dict(sv["cont_res"][j]); g = {"executed": False, "why": sv["vpg"]["why"], "copied_from_cont": True}
    if VX.VERIFY and j == 0:
        r = execute(sv, ("cont", None, 0, "fixed", None), j); g["verify_same"] = (r["success"], r["steps"]) == (c["success"], c["steps"])
    c.update(arm="vpregrasp", cand=run_[1], ci=run_[2], cand_source=run_[3], wall_s=0.0, vpg=g); return c


VX.decide_at = decide_at; VX.degraded = degraded
REP = [
 ('infer = make_infer(ec, entry)\n    print("model ready', 'infer = VX.loud(make_infer(ec, entry), ec)\n    print("model ready'),
 ('"tag": "sup_gen_rc", "cfg": cfg,', '"tag": "sup_gen_rc_vpg", "gen_variant": "vpg_rc_v1", "vpg_cfg": VX.INFO, "cfg": cfg,'),
 ('                cnt["fb"] += info.get("n_fallback", 0)\n', '                VX.check_cand(info); cnt["fb"] += info.get("n_fallback", 0); vp = VX.decide_at(genv, sv, instr, uid, rc_sim, imgroot)\n'
  '                meta = meta + [{"arm": "vpregrasp", "ci": 0, "text": vp["phrase"], "cand_source": "camera"}]\n'),
 ('"cand_info": info, "imgs": sv["imgs"]}', '"cand_info": info, "imgs": sv["imgs"], "vpg": vp, "vpg_truth_log": sv["vpg_truth"]}'),
 ('                arm, cand, ai, csrc, _ = run_\n', '                arm, cand, ai, csrc, _ = run_\n                if arm == "vpregrasp" and not sv["vpg"]["pass"]: return VX.degraded(sv, run_, j, execute)\n'),
 ('                else: raise ValueError(arm)\n', '''                elif arm == "vpregrasp":
                    st2, ok, b["vpg"] = VX.execute(R.runner, ps2, tr2, st2, end, sv["vpg"]["target_base"], rc_sim.proprio); b["interv_end_step"] = st2; e_ = rc_sim.proprio(ps2.last)[0].copy()
                    if BRANCH_MAX > 0: end = min(cap, end + (st2 - sv["step"]))
                    if not ok and st2 < end: st2, ok, nv = vla_run(R, infer, ps2, tr2, instr, st2, end, stream); b["vpg"].update(policy_calls_after=nv)
                    b["vpg"].update(vla_steps_after=st2 - b["interv_end_step"], eef_moved_after_cm=round(100 * max([float(np.linalg.norm(x - e_)) for x in tr2.eef[-(st2 - b["interv_end_step"]):]] if st2 > b["interv_end_step"] else [0.0]), 1))
                else: raise ValueError(arm)
'''),
 ('                         goal_frac=None, wall_s=round(time.time() - tb, 1))\n                return b\n', '                         goal_frac=None, wall_s=round(time.time() - tb, 1))\n                if arm == "cont": sv.setdefault("cont_res", {})[j] = dict(b)\n                return b\n'),
]
src = open(F, encoding="utf-8").read()
for a, b in REP:
    if src.count(a) != 1: raise SystemExit("gen_vpg_rc: patch target found %d times: %r" % (src.count(a), a[:80]))
    src = src.replace(a, b)
if __name__ == "__main__":
    if sys.argv[1:] == ["--dump"]: print(src); sys.exit()
    sys.argv[0] = F; exec(compile(src, F, "exec"), {"__name__": "__main__", "__file__": F, "__builtins__": __builtins__, "VX": VX})
