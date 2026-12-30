"""CPU checks of the RoboCasa code (pure functions, no simulator, no GPU): rule candidates, limits of the prompt information, job table, checkpoint selection / adaptive number of repeats,
fraction of successful trunks kept, episode table of the closed loop equal to the official numbering, McNemar, noise floor, rc_build_pairs on synthetic data
(flip pairs across trunks of one scene, no comparison across scenes, one scene on one side of the split, truncated checkpoints dropped, held-out tasks not leaked), subgoal similarity filter, dependency hashes."""
import json, os, subprocess, sys, tempfile

T = os.path.dirname(os.path.abspath(__file__)); S = os.path.dirname(T); sys.path[:0] = [os.path.join(S, "collect"), os.path.join(S, "closed_loop")]
os.environ.setdefault("SUP_ADAPTIVE", "1")
import rc_common as RC  # noqa: E402
SC = RC.patch_sup_common()
import gen_branches as GB  # noqa: E402
import gen_branches_rc as G  # noqa: E402
import closed_loop_rc as CL  # noqa: E402

n_ok = 0


def ok(c, msg):
    global n_ok
    if not c: raise SystemExit("FAIL: " + msg)
    n_ok += 1


# ---- rule candidates and prompt
INS = ["Pick the apple from the counter and place it in the cabinet.", "Open the microwave door.", "Turn on the sink faucet.",
       "Pick the mug from the counter and place it under the coffee machine, then press the start button.", "Navigate to the stove."]
for ins in INS:
    c = RC.rule_candidates(ins)
    ok(c["pregrasp"] == [], "rule pregrasp empty")
    ok(1 <= len(c["rephrase"]) <= 2 and all(SC.norm_instruction(x) != SC.norm_instruction(ins) for x in c["rephrase"]), "rephrase %s" % c)
    ok(all(len(x.split()) >= 2 for x in c["subgoal"]), "subgoal words")
c = RC.rule_candidates(INS[3]); ok(len(c["subgoal"]) == 2 and c["subgoal"][0].startswith("pick the mug"), "clauses split %s" % c)
ok(RC.too_similar("open the microwave", "Open the microwave door.") and not RC.too_similar("navigate to the microwave", "Open the microwave door."), "too_similar")
c = RC.rule_candidates("Open the microwave door."); ok(all(not RC.too_similar(x, "Open the microwave door.") for x in c["subgoal"]), "rule subgoal filtered %s" % c)
ok(RC.DEP_SHA["psup_dir"].endswith("libero_pro/sup") and all(RC.DEP_SHA[f] for f in RC.DEP_FILES), "vendored deps + sha %s" % RC.DEP_SHA["psup_dir"])
obs = {"progress": {"step": 192, "cap": 600, "n_vla_calls": 12, "eef_move_cm_48": 0.8, "eef_move_cm_96": 3.1, "base_move_cm_96": 0.0, "n_gripper_switch": 2},
       "gripper": {"closed": True, "width": 0.031}, "eef": [0.51, -0.02, 0.93], "base": [1.2, 0.4, 0.0]}
cands, meta, info = RC.make_candidates_rc("rule", INS[0], obs, 2, 2)
ok(len(cands["rephrase"]) == 2 and len(cands["subgoal"]) >= 1 and not cands["pregrasp"], "make_candidates_rc rule %s" % cands)
ok(all(m["cand_source"] == "rule" for m in meta) and info["n_pregrasp"] == 0, "meta sources")
msgs = SC.build_messages(INS[0], obs, cands)
txt = json.dumps(msgs)
for bad in ("Objects", "offset", "pregrasp", "Holding", "Goal", "obj_pos", "success"):
    ok(bad not in txt, "prompt has no %r" % bad)
ok("looks stalled" in txt and "mobile manipulator" in txt and "relative to the robot base" in txt, "prompt content")
pm = SC.build_propose_messages(INS[0], obs); ok("rephrase" in pm[0]["content"] and "pregrasp" not in json.dumps(pm), "propose prompt")
ok(SC.PROMPT_VERSION == "rc_prompt_v1" and SC.PRIVILEGED_STATE == [], "patched constants")
pr = SC.parse_proposals('{"rephrase": ["grab the apple from the counter and put it in the cabinet"], "subgoal": ["open the cabinet door", "x"]}', {})
ok(pr and pr["subgoal"] == ["open the cabinet door"] and pr["pregrasp"] == [], "parse proposals %s" % pr)
ok(set(SC.menu_lines(cands)) >= {'{"action": "continue"}', '{"action": "retry"}'} and not any("pregrasp" in x for x in SC.menu_lines(cands)), "menu")

# ---- job table
idx = {"OpenOven": 30, "CloseDrawer": 5, "WashFish": 200}; hz = {"OpenOven": 450, "CloseDrawer": 300, "WashFish": 1200}
rows = G.order_jobs(list(idx), hz, 3, idx)
ok(len(rows) == 9 and [r["horizon"] for r in rows] == sorted(r["horizon"] for r in rows), "jobs sorted by horizon")
ok(all(r["ep_seed"] >= RC.GEN_SEED_BASE and not RC.seed_is_eval(r["ep_seed"]) for r in rows), "seeds disjoint")
ok(len({r["id"] for r in rows}) == 9, "unique ids")
rows2 = G.order_jobs(list(idx), hz, 3, idx, trunks_per_seed=2)
ok(len(rows2) == 18 and len({r["id"] for r in rows2}) == 18 and len({(r["task"], r["ep_seed"]) for r in rows2}) == 9, "2 trunks per scene")
ok({r["id"] for r in rows} <= {r["id"] for r in rows2} and all(r["id"].endswith("|r1") == (r["rep"] == 1) for r in rows2), "rep ids")
try: G.order_jobs(["OpenDrawer"], {"OpenDrawer": 450}, 1, {"OpenDrawer": 1}); ok(False, "target50 refused")
except SystemExit as e: ok("REFUSE" in str(e), "target50 refused")
ok(RC.seed_is_eval(7) and RC.seed_is_eval(2506) and not RC.seed_is_eval(2507) and RC.seed_is_eval(5007) and RC.seed_is_eval(7506), "eval seed ranges")
ok(len(RC.TARGET50) == 50 and len(set(RC.TARGET50)) == 50 and len(RC.TARGET50_COMPOSITE_UNSEEN) == 16, "target50 lists")

# ---- checkpoints (RoboCasa parameters)
ok([RC.ck_grid(h) for h in (300, 400, 600, 1500, 1809, 3000)] == [96, 96, 144, 368, 448, 736], "ck_grid %s" % [RC.ck_grid(h) for h in (300, 400, 600, 1500, 1809, 3000)])
trig = [s for s in range(0, 1500, 16) if G.trunk_trigger(s, False, 1500)]
ok(trig == [368, 736, 1104] and max(trig) <= 1500 - 160 and 0 not in trig, "grid ck (horizon 1500) %s" % trig)
trig300 = [s for s in range(0, 300, 16) if G.trunk_trigger(s, False, 300)]
ok(trig300 == [96], "grid ck (horizon 300) %s" % trig300)
ok(GB.ck_trigger(400, True, 1500, grid=96, min_left=160, adaptive=True) == "stall" and GB.ck_trigger(1400, True, 1500, grid=96, min_left=160, adaptive=True) is None, "stall / min_left")
cks = [{"step": s, "trigger": "grid"} for s in trig] + [{"step": 400, "trigger": "stall"}]; cks.sort(key=lambda x: x["step"])
sel = GB.select_checkpoints(cks, maxck=3, adaptive=True, min_gap=96); ok(len(sel) == 3 and any(cks[i]["trigger"] == "stall" for i in sel), "select %s" % sel)
runs = [("cont", None, 0, "fixed", None), ("retry", None, 0, "fixed", None), ("rephrase", "a b", 0, "rule", None), ("rephrase", "c d", 1, "rule", None),
        ("subgoal", "e f", 0, "rule", None), ("subgoal", "g h", 1, "rule", None)]
f1, top = GB.split_rounds(runs, 2, True, G.kof); ok(len(f1) == 12 and len(top) == 8, "12 + 8 branches")


def fake(pattern):
    calls = []

    def prepare(sv): return {"step": sv["step"]}, runs, []

    def execute(sv, run, j):
        calls.append((sv["step"], run[0], j)); return {"ck": sv["step"], "arm": run[0], "j": j, "success_in_cap": pattern(sv["step"], run, j)}
    return prepare, execute, calls


p, e, calls = fake(lambda s, r, j: r[0] == "retry")
out, br, info = GB.process_checkpoints([{"step": 96}, {"step": 192}], p, e, adaptive=True, k1=2, abandon_n=2, kof=G.kof)
ok(len(br) == 40 and info["n_topped_up"] == 2, "topup both (%d)" % len(br))
p, e, calls = fake(lambda s, r, j: False)
out, br, info = GB.process_checkpoints([{"step": 96}, {"step": 192}, {"step": 288}], p, e, adaptive=True, k1=2, abandon_n=2, kof=G.kof)
ok(len(br) == 24 and info["abandoned_after_ck"] == 192 and info["abandoned_ck_steps"] == [288], "abandon")
kept = sum(G.keep_success_trunk("rcgen|pretrain|X|%d" % i) for i in range(3000)) / 3000.0
ok(0.30 < kept < 0.38, "succ keep %.3f" % kept)

# ---- closed-loop episode table, McNemar
E5 = CL.episodes("pretrain", 7, 50, per_task=5); ok(len(E5) == 250 and all(e["episode"] < 5 for e in E5), "noise-floor subset 250")
E = CL.episodes("pretrain", 7, 50); ok(len(E) == 2500 and E[0]["ep_seed"] == 7 and E[-1]["ep_seed"] == 7 + 2499, "episodes")
ok([e["ep_seed"] for e in E if e["task"] == "OpenDrawer"][0] == 7 + RC.TARGET50.index("OpenDrawer") * 50, "official seed formula")
ok(sum(e["category"] == "composite_unseen" for e in E) == 800, "categories")
ok(abs(CL.mcnemar_exact(10, 2) - 0.03857) < 1e-4 and CL.mcnemar_exact(0, 0) == 1.0, "mcnemar")
base = {e["id"]: {"success": i % 2 == 0, "category": e["category"], "task": e["task"]} for i, e in enumerate(E[:100])}
ours = {k: dict(v, success=True) for k, v in base.items()}
res = CL.compare_groups(base, ours); ok(res["all"]["ours_only"] == 50 and res["all"]["base_only"] == 0 and res["all"]["diff"] == 0.5, "compare")
nf = CL.noise_floor(base, {k: dict(v, success=(v["success"] if i % 10 else not v["success"])) for i, (k, v) in enumerate(base.items())})
ok(nf["all"]["n"] == 100 and nf["all"]["disagree"] == 10 and nf["all"]["disagree_rate"] == 0.1, "noise floor %s" % nf["all"])

# ---- rc_build_pairs on synthetic data
tmp = tempfile.mkdtemp(prefix="rcbp_", dir=os.environ.get("TMPDIR"))
recs = []
INSTR = "pick the apple from the counter and place it in the cabinet"


def mkrec(task, cat, ti, seed, rr, best96, eef192, trunc=False):
    uid = "rcgen|pretrain|%s|%d" % (task, seed) + ("|r%d" % rr if rr else ""); cks = []; brs = []
    for step, best, eef in ((96, best96, [0.5, 0.0, 0.9]), (192, "cont", eef192)):
        o = dict(obs, progress=dict(obs["progress"], step=step)); o["eef"] = eef
        orc = {"success": False, "obj_pos": {"obj": [1.0, 2.0, 0.9]}}
        c, meta, _ = RC.make_candidates_rc("rule", INSTR, o, 2, 2)
        cks.append({"step": step, "trigger": "grid", "obs": o, "oracle": orc, "cands": {k: c[k] for k in ("rephrase", "subgoal")}, "cand_meta": meta, "topped_up": True})
        for arm, cand, ai in [("cont", None, 0), ("retry", None, 0)] + [(m["arm"], m["text"], m["ci"]) for m in meta]:
            for j in range(G.kof(arm, ai)):
                okb = arm == best
                b = {"ck": step, "arm": arm, "cand": cand, "ci": ai, "j": j, "cand_source": "rule" if cand else "fixed", "success": okb, "success_in_cap": okb, "steps": step + 100}
                if trunc and step == 192 and arm == "retry" and j == 0: b["window_truncated"] = True
                brs.append(b)
    return {"id": uid, "suite": "rc_%s_pretrain" % cat, "task": 100 + ti, "task_name": task, "split": "pretrain", "env_seed": seed, "init_state": seed,
            "scene": "pretrain|%s|%d" % (task, seed), "rep": rr, "cap": 600, "instruction": INSTR, "prompt_version": RC.PROMPT_VERSION,
            "cfg": {"adaptive": True, "k1": 2}, "checkpoints": cks, "branches": brs, "trunk_success_in_cap": False, "dep_sha256": RC.DEP_SHA}


# two trunks per scene (task, seed): r0 has cont best at ck96, r1 has retry best in the same state -> one flip pair per scene across trunks;
# the state at ck192 is far from ck96 (20 cm), so no pair within a trunk; other seed = other scene, not compared. r1 of the last scene has one truncated branch at ck192 -> that checkpoint is dropped.
TASKS = [("OpenOven", "atomic"), ("CloseDrawer", "atomic"), ("WashFish", "composite"), ("MakeTea", "composite"), ("OpenFridge", "atomic")]
for ti, (task, cat) in enumerate(TASKS):
    for sd in range(2):
        for rr in range(2):
            recs.append(mkrec(task, cat, ti, 1000000 + 1000 * ti + sd, rr, "cont" if rr == 0 else "retry", [0.7, 0.0, 0.9],
                              trunc=(ti == len(TASKS) - 1 and sd == 1 and rr == 1)))
with open(os.path.join(tmp, "out_0.jsonl"), "w") as f:
    for r in recs: f.write(json.dumps(r) + "\n")
with open(os.path.join(tmp, "out_1.jsonl"), "w") as f:   # repeated ok records and error records with the same id: pair building removes duplicates by id
    for r in recs[:2]: f.write(json.dumps(r) + "\n")
    f.write(json.dumps({"id": recs[2]["id"], "error": "x"}) + "\n")
outd = os.path.join(tmp, "pairs")
p = subprocess.run([sys.executable, os.path.join(S, "pairs", "rc_build_pairs.py"), "--gen", os.path.join(tmp, "out_*.jsonl"), "--out", outd, "--holdout-frac", "0.4"],
                   capture_output=True, text=True)
ok(p.returncode == 0, "rc_build_pairs rc=%d %s" % (p.returncode, p.stderr[-800:]))
st = json.load(open(os.path.join(outd, "stats.json")))
ok(all(k.split(":")[0] in ("atomic", "composite") for k in st["task_keys"]) and st["holdout_tasks"], "task keys / holdout %s" % st["holdout_tasks"])
flips = 0
for fn in os.listdir(outd):
    if fn.endswith(".jsonl"):
        for l in open(os.path.join(outd, fn)):
            x = json.loads(l); t = json.dumps(x.get("messages", ""))
            ok("Objects" not in t and "pregrasp" not in t, "pairs prompt boundary")
            if "flip" in json.dumps(x.get("meta", x)): flips += 1
nsc = len({r["scene"] for r in recs})
ok(st["flips"] == nsc, "one flip per scene (cross-trunk, same scene): %s vs %d scenes" % (st["flips"], nsc))
ok(st["flip_rule"]["rejected_candidates"].get("incomparable(gripper/goal_sat/objects)", 0) > 0, "cross-scene states not compared")
sp_by_scene = {}
for fn in os.listdir(outd):
    if fn.startswith(("groups_", "pairs_", "sft_")):
        for l in open(os.path.join(outd, fn)):
            m = json.loads(l).get("meta") or {}
            if m.get("id"): sp_by_scene.setdefault(m["id"].split("|r")[0], set()).add(fn.split("_", 1)[1].rsplit(".", 1)[0])
ok(sp_by_scene and all(len(v) == 1 for v in sp_by_scene.values()), "scene -> one split %s" % {k: v for k, v in sp_by_scene.items() if len(v) > 1})
rs = json.load(open(os.path.join(outd, "rc_stats.json")))
ok(rs["checkpoints_dropped_truncated"] == 1 and rs["truncated_branches_by_arm"].get("retry") == 1 and rs["scenes"] == nsc and rs["trunks"] == len(recs), "truncation drop %s" % rs)
ok(rs["dep_sha256_this_run"]["sup_common.py"] == RC.DEP_SHA["sup_common.py"], "dep sha in rc_stats")
ok(rs.get("duplicate_ids_dropped") == 2, "duplicate ok records dropped by id (%s)" % rs.get("duplicate_ids_dropped"))
# ---- resume scans the whole folder, compare: consistency and missing episodes, number of proposal samples
d2 = tempfile.mkdtemp(prefix="rcplan_", dir=os.environ.get("TMPDIR"))
rows3 = G.order_jobs(list(idx), hz, 2, idx)   # 6 rows: horizon 300 x 2, 450 x 2, 1200 x 2
with open(os.path.join(d2, "jobs.csv"), "w") as f:
    f.write("id,task,task_index,category,split,build_seed,ep_seed,horizon,rep\n")
    for r in rows3: f.write("%s,%s,%d,%s,pretrain,7,%d,%d,0\n" % (r["id"], r["task"], r["task_index"], "composite" if r["task"] == "WashFish" else "atomic", r["ep_seed"], r["horizon"]))
with open(os.path.join(d2, "out_0of99.jsonl"), "w") as f:   # a file with another shard naming must be recognised too
    f.write(json.dumps({"id": rows3[0]["id"]}) + "\n" + json.dumps({"id": rows3[1]["id"], "error": "x"}) + "\n")
ok(G.done_ids([os.path.join(d2, "out_*.jsonl")], ok=lambda r: "error" not in r) == {rows3[0]["id"]}, "done_ids scans whole dir")
ok(RC.make_candidates_rc("rule", INS[0], obs, 2, 2)[2]["n_samples"] == 1, "propose n_samples default 1 (gen = closed loop)")
ex = CL.episodes("pretrain", 7, 2)
mk = lambda e, **kw: dict({"id": e["id"], "task": e["task"], "category": e["category"], "success": True, "site": "cluster", "xr_attn": "sdpa",
                           "code_sha256": CL.CL_SHA, "dep_sha": RC.DEP_SHA_DIGEST, "xr_weights_sha": "w", "max_interventions": 3, "ck_rule": "auto",
                           "propose_n": 1, "program_error": None}, **kw)
B = {e["id"]: dict(mk(e), _good=True) for e in ex}
O = {e["id"]: dict(mk(e), _good=True) for e in ex[:-3]}
ok(CL.consistency({"base": B, "ours": O})["ok"], "consistency ok")
O2 = dict(O); O2[ex[0]["id"]] = dict(O[ex[0]["id"]], xr_attn="flash_attention_2")
cc = CL.consistency({"base": B, "ours": O2}); ok(not cc["ok"] and "xr_attn" in cc["mismatch"], "consistency detects xr_attn mismatch %s" % cc["mismatch"])
raw = dict(O); raw[ex[-3]["id"]] = dict(mk(ex[-3], program_error="boom", success=None), _good=False)
cv = CL.coverage("ours", raw, {e["id"]: e["category"] for e in ex})
ok(cv["all"] == {"expected": 100, "valid": 97, "program_error": 1, "missing": 2}, "coverage %s" % cv["all"])
print("FLIPS", st["flips"], st["flip_rule"]["rejected_candidates"])
print("RC_CPU_OK", n_ok)
