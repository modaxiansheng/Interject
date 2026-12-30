"""RoboCasa365 branch data with the camera pregrasp (collect/gen_vpg_rc.py) -> supervisor pairs / groups. CPU only. Modelled on libero_pro/pairs/build_pairs_vpg2.py. The pipeline runs it through build.py.
Runs the unchanged rc_build_pairs.py + main() of libero_pro/sup/build_pairs.py (pair margin / confidence / weights from pair_rule_args.json); patched in memory:
 load     a vpregrasp branch that did not execute (vpg.executed != true; it is a copy of continue) is marked skipped: no statistics, no pair, no menu line. truth fields are removed before anything else runs.
 prompt   strict_rc_vpg.messages (whitelist). action text {"action": "pregrasp", "object": phrase}.
 splits   the 30 held-out tasks must not occur at all (stop); a trunk goes to val if int(sha256(id)[:8], 16) % 4 == 0, else train (rule fixed before the data existed).
usage: python build_pairs_rcv.py --gen '<dir>/out_*.jsonl' --out <folder> [--min-conf X --margin X --smoke : test data only]"""
import argparse, collections, glob, hashlib, json, os, sys, tarfile
H = os.path.dirname(os.path.abspath(__file__)); RCD = os.path.dirname(H); sys.path[:0] = [H, os.path.join(RCD, "collect")]
ap = argparse.ArgumentParser(); ap.add_argument("--gen", nargs="+", required=True); ap.add_argument("--out", required=True); ap.add_argument("--min-conf", type=float); ap.add_argument("--margin", type=float); ap.add_argument("--smoke", action="store_true"); A = ap.parse_args(); sys.argv = sys.argv[:1]
import strict_rc_vpg as SV, rc_build_pairs as RB  # noqa: E402
BP, RC, SC = RB.BP, RB.RC, SV.SC; assert BP.SC is SC
ARM = "vpregrasp"; KEYS = ("label", "margin", "min_conf", "pair_weight", "k1", "flip_margin", "flip_min_n", "max_pairs_per_state", "flip_dist", "split_seed", "min_step", "min_left", "holdout_frac", "holdout_mode", "val_frac", "val_mode")
REF = json.load(open(os.path.join(H, "pair_rule_args.json"))); HOLD = set(json.load(open(os.path.join(RCD, "heldout_task_keys.json")))["holdout_tasks"]); HNAMES = set(json.load(open(os.path.join(RCD, "heldout_task_names.json")))); assert len(HOLD) == len(HNAMES) == 30
C = collections.Counter(); ST = {}; act = lambda t: json.loads(t)["action"]
is_val = lambda i: int(hashlib.sha256(i.encode()).hexdigest()[:8], 16) % 4 == 0


def stop(*x): raise SystemExit("BUILD_STOP " + " ".join(map(str, x)))


def prep(r):
    if r.get("gen_variant") != "vpg_rc_v1": stop("not vpg_rc data", r["id"])
    if BP.task_key(r) in HOLD or r["task_name"] in HNAMES: stop("held-out task", r["id"])
    if r["task_name"] in RC.TARGET50 or int(r["env_seed"]) < RC.GEN_SEED_BASE or RC.seed_is_eval(r["env_seed"]) or r["split"] != "pretrain": stop("evaluation setting", r["id"])
    ST.setdefault("code", collections.Counter())[json.dumps(r["vpg_cfg"]["sha"], sort_keys=True)] += 1; ST.setdefault("cfg", collections.Counter())[json.dumps(r["cfg"] | {"cand_port": 0}, sort_keys=True)] += 1
    by = collections.defaultdict(list)
    for b in r["branches"]:
        if b["arm"] == "pregrasp": stop("privileged pregrasp", r["id"])
        if b["arm"] == ARM: by[b["ck"]].append(b)
    for c in r["checkpoints"]:
        c.pop("vpg_truth_log", None); v = c["vpg"]; bs = by.pop(c["step"], []); ex = {b["vpg"].get("executed") is True and not b["vpg"].get("copied_from_cont") for b in bs}; C["checkpoints"] += 1; C["gate:%s" % v["why"]] += 1
        if not bs or len(ex) != 1 or ex != {bool(v["pass"])} or "pregrasp" in {m["arm"] for m in c["cand_meta"]} or c["cands"].get("pregrasp") or {b["cand"] for b in bs} != {v["phrase"]}: stop("inconsistent vpregrasp record", r["id"], c["step"])
        if ex == {True}: c["cands"][ARM] = [v["phrase"]]; C["ck_vpregrasp_executed"] += 1; C["branches_vpregrasp_executed"] += len(bs)
        else:
            C["branches_vpregrasp_copies_dropped"] += len(bs)
            for b in bs: b["skipped"] = "vpg_not_executed:%s" % v["why"]
    if by: stop("vpregrasp branch without checkpoint", r["id"])


load0, as_dict0, states0 = BP.load, SC.action_dict, BP.states


def load(a):
    R = load0(a); ST["recs"] = R
    for r in R: prep(r)
    if len(ST["code"]) != 1 or len(ST["cfg"]) != 1:
        if not A.smoke: stop("records made by different code / settings", ST["code"], ST["cfg"])
    return R


def build_messages(instruction, obs, cands=None, menu=True, goal_status=False, oracle=None):
    if not menu or goal_status or oracle is not None: stop("option not supported")
    return SV.messages(instruction, obs, {k: v for k, v in (cands or {}).items() if k != "pregrasp"})


def states(R, a): S, k = states0(R, a); ST["S"] = S; return S, k


def assign(R, hold, inf, a): ST["sp"] = {r["id"]: "val" if is_val(r["id"]) else "train" for r in R}; return ST["sp"]


BP.load, BP.states, BP.assign_splits = load, states, assign; SC.build_messages = build_messages; SC.PROMPT_VERSION = SV.PROMPT_VERSION
SC.action_dict = lambda arm, cand=None: json.loads(SV.menu_line(cand)) if arm == ARM else as_dict0(arm, cand)
BP.COST = dict(BP.COST, **{ARM: BP.COST["pregrasp"]})


def images(gens):
    """(relative path) set of every image in the tar files next to the jsonl files."""
    s = set()
    for g in gens:
        for t in sorted(glob.glob(os.path.join(os.path.dirname(g), "img", "*.tar"))):
            with tarfile.open(t) as f: s |= {os.path.normpath(n) for n in f.getnames()}
    return s


def extra(out):
    S, R, sp = ST["S"], ST["recs"], ST["sp"]; sysp = SV.system_prompt(); E = {"prep": dict(sorted(C.items())), "prompt_version": SV.PROMPT_VERSION, "system_prompt": sysp, "gen_code": dict(ST["code"]), "gen_cfg": dict(ST["cfg"])}
    pm = collections.Counter(); rows = {}; exe = {(r["id"], c["step"]) for r in R for c in r["checkpoints"] if c["vpg"]["pass"]}
    for s in ("train", "val", "test_unseen"):
        for kind in ("pairs", "groups", "sft"):
            X = [json.loads(l) for l in open(os.path.join(out, "%s_%s.jsonl" % (kind, s)))]; rows["%s_%s" % (kind, s)] = len(X)
            for x in X:
                m = x["meta"]; menu = SV.validate(x["messages"], sysp); ts = [x["chosen"], x["rejected"]] if kind == "pairs" else [y["text"] for y in x["actions"]] if kind == "groups" else [x["target"]]
                if sp[m["id"]] != s or m["task_key"] in HOLD or any(t not in menu for t in ts): stop("row check", kind, s, m["id"])
                if any(act(t) == "pregrasp" for t in menu) != ((m["id"], m["ck"]) in exe): stop("menu shows pregrasp without execution (or the reverse)", m["id"], m["ck"])
                if kind == "pairs": pm["%s: %s > %s" % (s, act(x["chosen"]), act(x["rejected"]))] += 1
    have = images(A.gen); need = {(x["meta"]["id"], x["meta"]["ck"]): x["meta"]["imgs"] for x in S}; miss = [k for k, v in need.items() if not v or len(v) != 3 or any(os.path.normpath(p) not in have for p in v.values())]
    sc = collections.defaultdict(set); [sc[RB.scene_of(r)].add(sp[r["id"]]) for r in R]; vp = collections.Counter()
    for x in S:
        p = {y["arm"]: y["p"] for y in x["acts"] if y["arm"] in ("cont", ARM)}
        if len(p) == 2: vp["n"] += 1; vp["above" if p[ARM] > p["cont"] else "below" if p[ARM] < p["cont"] else "equal"] += 1
    E.update(rows=rows, pairs_by_chosen_rejected=dict(pm.most_common()), trunks=dict(collections.Counter(sp.values())), scenes=len(sc), scenes_in_both_train_and_val=sum(len(v) > 1 for v in sc.values()), vpregrasp_vs_continue=dict(vp),
             images={"checkpoints": len(need), "without_all_three_images": len(miss), "examples": miss[:5]}, trunk_success=round(sum(bool(r["trunk_success_in_cap"]) for r in R) / len(R), 4), val_rule="int(sha256(id)[:8],16)%4==0", smoke=A.smoke, all_prompts_pass_whitelist=True)
    return E, miss


a1 = dict(REF["args"]); over = {k: getattr(A, k) for k in ("min_conf", "margin") if getattr(A, k) is not None}
if over and not A.smoke: stop("pair rule changes need --smoke")
a1.update(over); sys.argv = ["rc_build_pairs.py", "--gen"] + A.gen + ["--out", A.out, "--holdout", ",".join(sorted(HOLD))]
for k in KEYS: sys.argv += ["--" + k.replace("_", "-"), str(a1[k])]
print("argv", " ".join(sys.argv), flush=True); RB.main(); E, miss = extra(A.out); f = os.path.join(A.out, "stats.json"); st = json.load(open(f)); st["vpg_rc"] = E; json.dump(st, open(f, "w"), ensure_ascii=False, indent=1)
print("==== vpg_rc"); print(json.dumps({k: v for k, v in E.items() if k not in ("system_prompt", "gen_cfg")}, ensure_ascii=False, indent=1))
if miss and not A.smoke: stop("images missing for", len(miss), "checkpoints")
print("BUILD_PAIRS_RCV_OK", A.out)
