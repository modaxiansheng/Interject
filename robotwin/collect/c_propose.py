"""Branch generator: which text the rephrase / subgoal proposer is given. One switch, recorded in every row (rec["proposer"]).
  clean (default)  exactly the closed-loop proposer: request mode "propose_cam" of closed_loop/serve_vpg_cl.py built by the SAME function cl_vpg_rt.cam_sender
                   (instruction + whitelisted proprioception / progress; no object list); rule fallbacks get an empty object table.
  objnames         the older generator: a server infer_rt.py, mode "propose", with the simulator's object display names (only reproduced old data; that server is not part of the release)."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(1, os.path.join(os.path.dirname(HERE), "closed_loop"))
MODES = ("clean", "objnames")
NOTE = {"clean": "rephrase / subgoal candidates: instruction + proprioception / progress text only (the closed-loop proposer); no simulator object names",
        "objnames": "rephrase / subgoal candidates see the task-definition object names (older generator)"}


def describe(RC, mode, source, port):
    """Checked once at worker start; the result goes into cfg and into every row."""
    d = {"mode": mode, "source": source, "object_names_sent": mode == "objnames"}
    if source != "llm": return d
    p = RC.ask_server(port, {"mode": "ping"}, timeout=120)
    if mode == "clean":
        if not str(p.get("gate", "")).startswith("uni_v1") or p.get("propose_img") is not False or p.get("adapter"): raise SystemExit("REFUSE: --proposer clean needs serve_vpg_cl.py without adapter / VPGCL_PROPOSE_IMG on --cand-port, got %r" % p)
        d.update(server="serve_vpg_cl.py", server_sha=p.get("sha"))
    else:
        if p.get("gate"): raise SystemExit("REFUSE: --proposer objnames needs infer_rt.py on --cand-port, got %r" % p)
        d.update(server="infer_rt.py", prompt_version=p.get("prompt_version"))
    return d


def candidates(RC, mode, source, instr, obs, disp, nr, ns, np_, port, seed, n_samples):
    if mode == "objnames": return RC.make_candidates(source, instr, obs, disp, nr, ns, np_, port=port, seed=seed, n_samples=n_samples)
    from cl_vpg_rt import cam_sender
    assert np_ == 0, "clean proposer has no object candidates"
    return RC.make_candidates(source, instr, obs, {}, nr, ns, 0, port=port, seed=seed, n_samples=n_samples, sender=cam_sender([]))
