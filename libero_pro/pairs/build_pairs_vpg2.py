"""Builder: LIBERO-PRO branch records WITH the camera-based pregrasp ("vpregrasp") -> supervisor training files (CPU only).
It imports sup/build_pairs.py and runs its main(), so pair margin / confidence / weight, per-state pair limit, flip handling, group / sft format and K1 statistics are those
of that module.  What is patched in this process:
  1. load()           : a vpregrasp candidate that did not execute at a checkpoint (branch vpg.executed != true, or checkpoint vpg.status != "ok")
                        gets skipped="vpg_not_executed:<why>" on ALL its branches.  Skipped branches are ignored everywhere (no action statistics, not merged into
                        continue, removed from the menu of that checkpoint) and counted in stats.skipped_branches.
                        Records must contain no old privileged pregrasp arm / candidate (asserted).
  2. prompt           : sup_common.build_messages -> strict_lp_vpg.messages (strict whitelist + camera pregrasp option + menu line; see that file).
  3. action text      : arm "vpregrasp" -> {"action": "pregrasp", "object": "<phrase stored in the record>"}; tie-break cost = that of pregrasp (3).
  4. splits           : test_unseen tasks = holdout_tasks of <v1>/stats.json (passed as --holdout).  --val-rule inherit (default): every trunk of the reference
                        build (--v1, default $INTERJECT_DATA/pairs_v1) keeps its split; a trunk that the reference build does not know goes to test_unseen if its
                        task is held out, otherwise to val if int(first 8 hex digits of sha256(id)) % 4 == 0, else to train; these are counted.
                        --val-rule fresh: the stratified rule of build_pairs.py on the new data alone.
After main(): every written prompt is validated again, image files are checked, and extra counts are added to stats.json under "vis".
Rows carry meta.id (trunk id) and meta.ck (checkpoint step).
Needs the reference build: <v1>/stats.json and <v1>/{groups,pairs}_<split>.jsonl, and $INTERJECT_DATA/split_v1.json ({"split": {trunk id: split}, "hold": [...], "args": {...}})
or, without that file, the branch records from which the reference build was made.
Usage: python libero_pro/pairs/build_pairs_vpg2.py --gen "$INTERJECT_DATA/gen_vis2/out_*.jsonl" "$INTERJECT_DATA/gen_visr/out_*.jsonl" --out $INTERJECT_DATA/pairs_vis2"""
import argparse, collections, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); LP = os.path.dirname(HERE)
DATA = os.environ.get("INTERJECT_DATA") or os.path.join(os.environ.get("INTERJECT_ROOT") or os.path.dirname(LP), "data")
sys.path[:0] = [os.path.join(LP, "sup"), os.path.join(LP, "gate"), HERE]
import build_pairs as BP, sup_common as SC, strict_lp_vpg as SV  # noqa: E402

SPLITS = ("train", "val", "test_unseen"); ARM = "vpregrasp"
PAIR_ARGS = ("label", "margin", "min_conf", "pair_weight", "k1", "flip_margin", "flip_min_n", "max_pairs_per_state", "flip_dist", "split_seed", "min_step", "min_left",
             "holdout_frac", "holdout_mode", "val_frac", "val_mode")
ap_ = lambda p: p if os.path.isabs(p) else os.path.join(DATA, p[len("sup/data/"):] if p.startswith("sup/data/") else p)      # paths recorded in stats.json
act = lambda t: json.loads(t)["action"]


def old_split(v1):
    """Trunk id -> split exactly as in pairs_v1: rerun the old code on the old data with the recorded arguments, then check against the files."""
    J = os.path.join(DATA, "split_v1.json")   # stored trunk -> split table of the reference build; checked line by line against its files
    if os.path.exists(J):
        d = json.load(open(J)); st = json.load(open(os.path.join(v1, "stats.json"))); sp = d["split"]; hold = set(d["hold"]); chk = 0
        if hold != set(st["holdout_tasks"]) or d["args"] != st["args"]: raise SystemExit("split_v1.json does not belong to this pairs_v1")
        for s_ in SPLITS:
            for kind in ("groups", "pairs"):
                for l in open(os.path.join(v1, "%s_%s.jsonl" % (kind, s_))):
                    if sp[json.loads(l)["meta"]["id"]] != s_: raise SystemExit("split differs from pairs_v1 files")
                    chk += 1
        return sp, hold, st, {"trunks": dict(collections.Counter(sp.values())), "rows_checked_against_files": chk, "source": J}
    st = json.load(open(os.path.join(v1, "stats.json"))); A = argparse.Namespace(**st["args"]); A.gen = [ap_(g) for g in A.gen]; A.legacy = [ap_(g) for g in A.legacy]
    if A.no_menu or A.goal_status or A.sft_all_success or A.exclude_cand_source or A.holdout: raise SystemExit("pairs_v1 was built with options this builder does not reproduce")
    recs = BP.load(A); hold = set(st["holdout_tasks"]); keys = sorted({BP.task_key(r) for r in recs})
    if BP.pick_holdout(keys, A.holdout_frac, A.split_seed, A.holdout_mode) != hold: raise SystemExit("holdout rule does not reproduce pairs_v1 holdout_tasks")
    S, _ = BP.states(recs, A)
    sp = BP.assign_splits(recs, hold, {s["meta"]["id"] for s in S if BP.informative_pairs(s["acts"], A)}, A)
    n = collections.Counter(sp.values()); chk = 0; diff = {}
    for s in SPLITS:
        d = n[s] - st["split_table"][s]["trunks"]; diff[s] = d   # the branch records may contain more trunks than the reference build (reported, not fatal for test_unseen)
        if d < 0 or (d and s != "test_unseen"): raise SystemExit("recomputed train / val sizes differ from pairs_v1: %s" % dict(n))
        for kind in ("groups", "pairs"):
            for l in open(os.path.join(v1, "%s_%s.jsonl" % (kind, s))):
                if sp[json.loads(l)["meta"]["id"]] != s: raise SystemExit("recomputed split differs from pairs_v1 files")
                chk += 1
    return sp, hold, st, {"trunks": dict(n), "rows_checked_against_files": chk, "trunks_more_than_pairs_v1": diff}


def prep(r, C):
    """Mark non-executed vpregrasp candidates as skipped; assert there is no old privileged pregrasp."""
    if not str(r.get("gen_variant", "")).startswith("vpg_lp"): raise SystemExit("record %s is not vpg_lp data (gen_variant=%r)" % (r["id"], r.get("gen_variant")))
    if r["id"].startswith("gen2|"):   # reseeded trunk: official_* in the job table belongs to another seed of the same initial state, so use this trunk's own outcome (calibration weights by it)
        r["official_success"] = bool(r["trunk_success_in_cap"]); C["gen2_success_from_trunk"] += 1
    cks = {c["step"]: c for c in r["checkpoints"]}; bad = {}; by = collections.defaultdict(list)
    for c in r["checkpoints"]:
        if (c.get("cands") or {}).get("pregrasp") or any(m["arm"] == "pregrasp" for m in c.get("cand_meta") or []): raise SystemExit("old pregrasp candidate in %s" % r["id"])
        C["ck_vpg_status:%s" % ((c.get("vpg") or {}).get("status"),)] += 1
    for b in r["branches"]:
        if b["arm"] == "pregrasp": raise SystemExit("old pregrasp branch in %s" % r["id"])
        if b["arm"] != ARM: continue
        v = b.get("vpg") or {}; ckv = (cks[b["ck"]].get("vpg") or {}); by[(b["ck"], b["cand"])].append(b)
        if v.get("executed") is not True: bad.setdefault((b["ck"], b["cand"]), str(v.get("why") or v.get("test_forced") or "not_executed"))
        elif ckv.get("status") != "ok" or ckv.get("test_forced"): bad.setdefault((b["ck"], b["cand"]), "ck_status_%s" % (ckv.get("test_forced") or ckv.get("status")))
    for k, bs in by.items():
        ex = sum(1 for b in bs if (b.get("vpg") or {}).get("executed") is True)
        C["vpg_ck_candidates"] += 1; C["vpg_branches"] += len(bs)
        if k not in bad: SV.vpg_phrase(k[1])   # executed candidates must carry a well-formed phrase
        if k in bad:
            C["vpg_ck_candidates_dropped"] += 1; C["vpg_branches_dropped"] += len(bs); C["vpg_drop_why:" + bad[k]] += 1; C["vpg_ck_mixed_executed"] += int(0 < ex)
            for b in bs: b["skipped"] = "vpg_not_executed:" + bad[k]
    for c in r["checkpoints"]:   # a checkpoint whose record lists a vpregrasp candidate that has no branch at all (unfinished) cannot occur in a complete line
        for x in (c.get("cands") or {}).get(ARM, []):
            if (c["step"], x) not in by: raise SystemExit("vpregrasp candidate without branches in %s ck %s" % (r["id"], c["step"]))


def install(sp_old, hold, val_rule, C, stash):
    load0, bm0, ad0, as0, st0 = BP.load, SC.build_messages, SC.action_dict, BP.assign_splits, BP.states

    def load(a):
        recs = load0(a)
        for r in recs: prep(r, C)
        return recs

    def build_messages(instruction, obs, cands=None, menu=True, goal_status=False, oracle=None):
        if not menu or goal_status or oracle is not None: raise SystemExit("strict vpg prompt: --no-menu / --goal-status are not supported")
        return SV.messages(instruction, obs, cands, build=bm0)

    def action_dict(arm, cand=None):
        if arm == "pregrasp": raise ValueError("old privileged pregrasp")
        if arm == ARM: return {"action": "pregrasp", "object": SV.vpg_phrase(cand)}
        return ad0(arm, cand)

    def assign_splits(recs, hold_, inf_ids, a):
        if set(hold_) != set(hold): raise SystemExit("holdout changed")
        if val_rule == "fresh": sp = as0(recs, hold_, inf_ids, a)
        else:
            sp = {}
            for r in recs:
                held = BP.task_key(r) in hold
                if r["id"] in sp_old: sp[r["id"]] = sp_old[r["id"]]
                else:   # new trunks: sha256(id), first 8 hex digits, % 4 == 0 -> val (larger calibration set), else train
                    import hashlib
                    sp[r["id"]] = "test_unseen" if held else ("val" if int(hashlib.sha256(r["id"].encode()).hexdigest()[:8], 16) % 4 == 0 else "train"); C["trunks_not_in_pairs_v1"] += 1; C["new_trunks_to_" + sp[r["id"]]] += 1
        for r in recs:
            if (BP.task_key(r) in hold) != (sp[r["id"]] == "test_unseen"): raise SystemExit("split of %s contradicts the held-out task list" % r["id"])
        stash["sp"] = sp; stash["recs"] = recs; return sp

    def states(recs, a):
        S, sk = st0(recs, a); stash["S"] = S; return S, sk

    BP.load, SC.build_messages, SC.action_dict, BP.assign_splits, BP.states = load, build_messages, action_dict, assign_splits, states
    BP.COST = dict(BP.COST, **{ARM: BP.COST["pregrasp"]}); SC.PROMPT_VERSION = SV.PROMPT_VERSION
    SC.PRIVILEGED_STATE = ["none of the simulator object state: no object list, poses, offsets, lift, Holding, goal status. "
                           "In the prompt: instruction, step / budget, end-effector displacement over the last 30 / 60 steps, gripper open/closed and toggle count, candidate menu"]


def extra(out, stash, C, system):
    """Re-validate every written row, check images, and compute the extra counts."""
    S, recs, sp = stash["S"], stash["recs"], stash["sp"]; E = {"prep": dict(sorted(C.items())), "prompt_version": SV.PROMPT_VERSION}
    rows = {}; pm = collections.defaultdict(collections.Counter); notmenu = collections.Counter()
    for s in SPLITS:
        for kind in ("pairs", "groups", "sft"):
            R = [json.loads(l) for l in open(os.path.join(out, "%s_%s.jsonl" % (kind, s)))]; rows[(kind, s)] = len(R)
            for x in R:
                menu = SV.validate(x["messages"], system); m = x["meta"]
                if m["split"] != s or sp[m["id"]] != s or "id" not in m or "ck" not in m: raise SystemExit("row split / key problem")
                ts = [x["chosen"], x["rejected"]] if kind == "pairs" else [y["text"] for y in x["actions"]] if kind == "groups" else [x["target"]]
                for t in ts:
                    if t not in menu:
                        notmenu[act(t)] += 1
                        if act(t) == "pregrasp": raise SystemExit("pregrasp action not in its checkpoint's menu")
                if kind == "pairs": pm[s][act(x["chosen"]) + " > " + act(x["rejected"])] += 1; pm["all"][act(x["chosen"]) + " > " + act(x["rejected"])] += 1
    E["pairs_by_chosen_rejected"] = {k: dict(sorted(v.items(), key=lambda t: -t[1])) for k, v in pm.items()}; E["row_actions_not_in_menu"] = dict(notmenu)
    E["all_written_prompts_pass_whitelist"] = True
    T = {}
    for s in SPLITS:
        ss = [x for x in S if x["split"] == s]
        T[s] = {"tasks": len({BP.task_key(r) for r in recs if sp[r["id"]] == s}), "trunks": sum(1 for r in recs if sp[r["id"]] == s), "trunks_with_checkpoints": len({x["meta"]["id"] for x in ss}),
                "checkpoints": len(ss), "groups": rows[("groups", s)], "pairs": rows[("pairs", s)], "sft": rows[("sft", s)],
                "pairs_with_pregrasp": sum(v for k, v in pm[s].items() if "pregrasp" in k), "checkpoints_with_executed_vpregrasp": sum(1 for x in ss if any(y["arm"] == ARM for y in x["acts"]))}
    E["per_split"] = T
    miss = 0; nimg = 0
    for x in S:
        im = x["meta"].get("imgs") or {}
        for k in ("main", "wrist"):
            nimg += 1; miss += int(not (im.get(k) and os.path.isfile(im[k])))
    E["images"] = {"checked": nimg, "missing": miss}

    def summ(ss):
        best_u = collections.Counter(); top = collections.Counter(); first = collections.Counter(); n = len(ss); flat = 0; nc = 0; beat = collections.Counter(); xo = collections.defaultdict(list)
        vp = collections.Counter()
        for x in ss:
            A = x["acts"]; t = [y for y in A if y["p"] == A[0]["p"]]; first[A[0]["arm"]] += 1
            if len(t) == len(A): flat += 1
            else:
                for arm in {y["arm"] for y in t}: top[arm] += 1
                if len({y["arm"] for y in t}) == 1: best_u[t[0]["arm"]] += 1
            c = [y for y in A if y["arm"] == "cont"]
            if not c: continue
            nc += 1; pc = c[0]["p"]; oth = [y for y in A if y["arm"] != "cont"]
            beat["any_p_above_continue"] += int(any(y["p"] > pc for y in oth))
            beat["any_confident_pair_over_continue"] += int(any(q[1]["arm"] == "cont" for q in x.get("ipairs") or []))
            for arm in sorted({y["arm"] for y in oth}): beat[arm + "_p_above_continue"] += int(max(y["p"] for y in oth if y["arm"] == arm) > pc)
            v = [y for y in A if y["arm"] == ARM]
            if v: vp["n"] += 1; vp["above"] += int(v[0]["p"] > pc); vp["equal"] += int(v[0]["p"] == pc); vp["below"] += int(v[0]["p"] < pc)
            k1 = x["meta"]["k1"]; q = {nm: BP.cross_oracle(A, arms, jmax=k1) for nm, arms in (("cont", {"cont"}), ("no_vpregrasp", {"cont", "retry", "rephrase", "subgoal"}), ("all", None))}
            if None not in q.values():
                for nm, val in q.items(): xo[nm].append(val)
                if v:
                    for nm, val in q.items(): xo["vpgck_" + nm].append(val)
        avg = lambda L: round(sum(L) / len(L), 4) if L else None
        r = {"checkpoints": n, "all_actions_equal": flat, "unique_best_action_type": dict(best_u), "action_type_in_top_set(not all equal)": dict(top), "builder_first_ranked(ties by shrink, gf, cost)": dict(first),
             "checkpoints_with_continue": nc, "beats_continue": dict(beat), "share_any_p_above_continue": round(beat["any_p_above_continue"] / nc, 4) if nc else None,
             "share_confident_over_continue": round(beat["any_confident_pair_over_continue"] / nc, 4) if nc else None, "vpregrasp_vs_continue_all_branches": dict(vp),
             "split_half_k1": {"n": len(xo["cont"]), "cont": avg(xo["cont"]), "best_without_vpregrasp": avg(xo["no_vpregrasp"]), "best_of_all": avg(xo["all"]),
                               "gain_all_minus_cont": round(avg(xo["all"]) - avg(xo["cont"]), 4) if xo["cont"] else None,
                               "gain_from_adding_vpregrasp": round(avg(xo["all"]) - avg(xo["no_vpregrasp"]), 4) if xo["cont"] else None,
                               "on_checkpoints_with_executed_vpregrasp": {"n": len(xo["vpgck_cont"]), "cont": avg(xo["vpgck_cont"]), "best_without_vpregrasp": avg(xo["vpgck_no_vpregrasp"]), "best_of_all": avg(xo["vpgck_all"])},
                               "note": "old cross_oracle, j<K1 only: j=0 picks the action, j=1 estimates it, swapped and averaged (no selection bias; a lower bound on the true oracle)"}}
        return r
    E["all"] = summ(S)
    for s in SPLITS: E[s] = summ([x for x in S if x["split"] == s])
    E["by_base_suite"] = {b: summ([x for x in S if x["meta"]["suite"].split("_")[1] == b]) for b in sorted({x["meta"]["suite"].split("_")[1] for x in S})}
    return E


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", nargs="+", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--v1", default=os.path.join(DATA, "pairs_v1"), help="the build whose split and pair rule are kept")
    ap.add_argument("--val-rule", choices=["inherit", "fresh"], default="inherit")
    a = ap.parse_args()
    sp_old, hold, st1, chk = old_split(a.v1)
    print("pairs_v1 split reproduced:", json.dumps(chk), "holdout", sorted(hold), flush=True)
    C = collections.Counter(); stash = {}; install(sp_old, hold, a.val_rule, C, stash)
    system = SV.system_prompt(SV.SL.strict_system(SC.SYSTEM))
    argv = ["build_pairs.py", "--gen"] + a.gen + ["--out", a.out, "--holdout", ",".join(sorted(hold))]
    for k in PAIR_ARGS: argv += ["--" + k.replace("_", "-"), str(st1["args"][k])]
    print("old builder argv:", " ".join(argv), flush=True)
    sys.argv = argv; BP.main()
    E = extra(a.out, stash, C, system); E["val_rule"] = a.val_rule; E["split_source"] = dict(chk, dir=a.v1); E["system_prompt"] = system
    f = os.path.join(a.out, "stats.json"); st = json.load(open(f)); st["vis"] = E; st["holdout_mode"] = "explicit (= pairs_v1 holdout_tasks)"
    json.dump(st, open(f, "w"), ensure_ascii=False, indent=1)
    print("==== vis extra"); print(json.dumps({k: E[k] for k in ("prep", "per_split", "images", "pairs_by_chosen_rejected", "row_actions_not_in_menu", "all", "by_base_suite")}, ensure_ascii=False, indent=1))
    print("BUILD_PAIRS_VPG_OK", a.out)


if __name__ == "__main__":
    main()
