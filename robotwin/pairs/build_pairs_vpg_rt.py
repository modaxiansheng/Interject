"""RoboTwin 2.0: branch data WITH the camera-only pregrasp arm ("vpregrasp", collect/gen_branches_vpg_c.py) -> supervisor training files (CPU only).

This file does not re-implement the builder. It imports build_pairs_rt.py and calls its build(); pair gate (margin, Beta confidence),
pair weight, flip detection, group / sft format, the K1 statistics and the split rule are therefore the code the earlier training sets were made with
(build_pairs_rt.build, val_families, split_for, p_greater). Only four names of that module are replaced in memory, each asserted below:
  states_of      wrapper: (a) vpregrasp branches that did not execute are removed before the original states_of counts anything,
                 (b) the executed vpregrasp candidate is put into the menu under the key "pregrasp" (the original only knows rephrase / subgoal / pregrasp).
  act_text       arm "vpregrasp" -> {"action": "pregrasp", "object": "<phrase Qwen produced at generation time>"} (asserted equal to the stored cand_text).
  COST           tie-break cost of vpregrasp = the old pregrasp's (3: after rephrase, before retry).
  RC             a copy of the rt_common namespace with ALL_ARMS + ("vpregrasp",) and build_messages = build_messages_vis (same user text as
                 rt_common.build_messages; in the system prompt only the pregrasp clause is replaced by an honest description of the camera-only action).
The old privileged arm "pregrasp" is refused (a record that has such a branch stops the build).

Degraded vpregrasp branches (vpg.executed is not true: no_box / no_depth / implausible_point / plan_failed / loc_server_error / no_phrase / test_forced, or
exec_skipped set): the scripted motion did nothing, the policy just continued. They are
  * NOT vpregrasp samples (dropped; if no repeat of the candidate executed at a checkpoint, the candidate is not in that checkpoint's menu), and
  * NOT added to continue: build_pairs_rt counts for continue only branches whose arm is "cont" (it has no notion of repeats of another arm), so nothing
    is double-counted. Their number is in stats.json -> vis.degraded.
For the analysis only (analysis.json, never in the training rows) an "intention to treat" view also exists: choosing pregrasp = outcome of the branch
whether or not the motion executed (what a deployed supervisor would get).

Prompt contents (asserted on every written row by check_rows): task instruction, progress counters, per-arm gripper state / end-effector position /
recent motion / gripper toggles, the menu. No object list, no object poses, no goal or success signal, no gt_log / vpg fields. The pregrasp phrase is the
one Qwen produced from the instruction + head RGB (cand_info.vpg_phrase.phrase); the builder never reads vpg.gt_log, vpg.box, vpg.point or "objects".

Row keys: pairs / groups / sft rows carry "id" (trunk id) and "ck" (checkpoint step) -> closed_loop/vis_sup_rtv.py row_key finds the camera images.

Usage (CPU; pairs/build_pairs.sh calls it):
  python build_pairs_vpg_rt.py --gen '<folder of the branch data>/out_*.jsonl' --out <pair folder>
  options: the thresholds of build_pairs_rt.py with the same defaults; --show N prints N full example prompts.
  Extra outputs: stats.json gets a "vis" section; analysis.json (counts, pair table, best-action table, K1 cross oracle).
"""
import argparse, collections, glob, hashlib, json, os, re, sys, types

HERE = os.path.dirname(os.path.abspath(__file__)); BASE = os.path.join(os.path.dirname(HERE), "collect")
sys.path.insert(0, BASE); sys.path.insert(0, HERE)
import rt_common as RC            # noqa: E402  (unchanged)
import build_pairs_rt as B        # noqa: E402  (unchanged; reused, see header)

VARM = "vpregrasp"
ARMS = ("cont", "retry", "rephrase", "subgoal", VARM)
ALLOWED = ("continue", "retry", "rephrase", "subgoal", "pregrasp")
OLD_CLAUSE = "pregrasp (a scripted motion moves a gripper in front of the named object, then the policy continues). "
NEW_CLAUSE = ("pregrasp (you locate the named object in the head camera image; a scripted motion then opens the gripper of the arm on that side of the table "
              "and moves it to about 10 cm above the object, and the policy continues with the original instruction; if the object cannot be located or "
              "the motion cannot be planned, nothing is done). ")
assert RC.SYSTEM.count(OLD_CLAUSE) == 1, "rt_common.SYSTEM changed: pregrasp clause not found exactly once"
SYSTEM_VIS = RC.SYSTEM.replace(OLD_CLAUSE, NEW_CLAUSE)
assert SYSTEM_VIS != RC.SYSTEM and "in front of the named object" not in SYSTEM_VIS
PROMPT_TAG = "rt_sup_prompt_v2+vpg1"      # RC.PROMPT_VERSION of the records stays rt_sup_prompt_v2; this tags the system prompt used here
for _n in ("states_of", "act_text", "COST", "RC", "build", "val_families", "split_for", "p_greater"): assert hasattr(B, _n), "build_pairs_rt.%s missing" % _n
assert B.RC is RC and VARM not in RC.ALL_ARMS and "pregrasp" in B.COST
BASE_SHA = hashlib.sha256(open(os.path.join(HERE, "build_pairs_rt.py"), "rb").read()).hexdigest()[:16]
RC_SHA = hashlib.sha256(open(os.path.join(BASE, "rt_common.py"), "rb").read()).hexdigest()[:16]


def build_messages_vis(instruction, obs, cands=None):
    """Supervisor prompt with the camera-only pregrasp option. cands: {"rephrase": [...], "subgoal": [...], "pregrasp": [phrase] or []}.
    (Closed-loop code must build the prompt with this function to match the training rows.)"""
    m = RC.build_messages(instruction, obs, cands or {}, allowed=ALLOWED)
    assert m[0]["role"] == "system" and m[0]["content"] == RC.SYSTEM and len(m) == 2
    return [{"role": "system", "content": SYSTEM_VIS}, m[1]]


def degrade_reason(b):
    """None if the scripted motion of this vpregrasp branch executed, else the reason (the branch is then a copy of continue)."""
    v = b.get("vpg") or {}
    if b.get("test_forced") or v.get("test_forced"): return "test_forced"
    if b.get("exec_skipped"): return str(b["exec_skipped"]).replace("vpregrasp_degraded:", "")
    if v.get("executed") is not True: return str(v.get("why") or "not_executed")
    return None


DEG = collections.Counter(); VINFO = {}; _orig_states_of = B.states_of; _orig_act_text = B.act_text


def states_of(rec, k1, arms=ARMS, dropped=None):
    kept = []; itt = collections.defaultdict(dict); phrase_of = {}
    for ck in rec.get("checkpoints") or []:
        ph = ((ck.get("cand_info") or {}).get("vpg_phrase") or {}).get("phrase"); phrase_of[ck["step"]] = ph
        if (ck.get("cands") or {}).get("pregrasp"): raise SystemExit("REFUSE: %s ck %s has old privileged pregrasp candidates" % (rec["id"], ck["step"]))
    for b in rec.get("branches") or []:
        if b.get("arm") == "pregrasp": raise SystemExit("REFUSE: %s has a branch of the old privileged pregrasp arm" % rec["id"])
        if b.get("arm") == VARM and not b.get("skipped"):
            if b.get("cand") != phrase_of.get(b["ck"]) or not b.get("cand"):
                raise SystemExit("PHRASE_MISMATCH: %s ck %s: branch cand %r != cand_info.vpg_phrase %r" % (rec["id"], b["ck"], b.get("cand"), phrase_of.get(b["ck"])))
            if b.get("cand_text") != RC.action_text(RC.action_dict("pregrasp", b["cand"])):
                raise SystemExit("CAND_TEXT_MISMATCH: %s ck %s" % (rec["id"], b["ck"]))
            why = degrade_reason(b); itt[b["ck"]][b["j"]] = (bool(b.get("success_in_cap")), why is None)
            if why is not None: DEG[why] += 1; continue
        kept.append(b)
    out = _orig_states_of(dict(rec, branches=kept), k1, arms, dropped)
    for st in out:
        ph = [x["cand"] for x in st["acts"].values() if x["arm"] == VARM]; assert len(ph) <= 1
        st["menu"]["pregrasp"] = ph                 # menu key of rt_common.menu_lines; the old arm is refused above, so this is the camera-only one
        VINFO[(rec["id"], st["ck"])] = {"itt": itt.get(st["ck"], {}), "phrase": phrase_of.get(st["ck"]), "in_menu": bool(ph), "task": rec["task"], "config": rec["config"],
                                        "acts": [{"arm": x["arm"], "ci": x["ci"], "outs": dict(x["outs"]), "s": x["s"], "n": x["n"]} for x in st["acts"].values()]}
    return out


def act_text(a):
    if a["arm"] == VARM: return RC.action_text(RC.action_dict("pregrasp", a["cand"]))
    return _orig_act_text(a)


def install():
    ns = types.SimpleNamespace(**{k: v for k, v in vars(RC).items() if not k.startswith("__")})
    ns.ALL_ARMS = tuple(RC.ALL_ARMS) + (VARM,); ns.build_messages = lambda instruction, obs, cands=None, **kw: build_messages_vis(instruction, obs, cands)
    B.RC = ns; B.states_of = states_of; B.act_text = act_text; B.COST = dict(B.COST, **{VARM: B.COST["pregrasp"]})


# ---------------------------------------------------------------- checks on the written rows (whitelist of the whole prompt)
RE_INSTR = re.compile(r'^Task instruction given to the policy: ".*"$')
RE_PROG = re.compile(r"^Progress: step \d+ of \d+ \(\d+%\), \d+ policy calls so far\.$")
RE_ARM = re.compile(r"^(Left|Right) arm: gripper (open|closed|half-open) \(\d\.\d\d\); end-effector at \([+-]\d+, [+-]\d+, [+-]\d+\) cm; "
                    r"moved (\?|\d+\.\d) cm in the last 50 steps and (\?|\d+\.\d) cm in the last 100 steps; gripper toggled \d+ times\.$")
ROW_KEYS = {"pairs": {"messages", "chosen", "rejected", "weight", "flip", "conf", "p_chosen", "p_rejected", "n_chosen", "n_rejected", "id", "ck", "task", "config"},
            "groups": {"messages", "actions", "untied", "id", "ck", "task", "config"}, "sft": {"messages", "target", "id", "ck"}}
ACT_KEYS = {"continue": {"action"}, "retry": {"action"}, "rephrase": {"action", "instruction"}, "subgoal": {"action", "instruction"}, "pregrasp": {"action", "object"}}


def check_action(t, where):
    a = json.loads(t)
    if a.get("action") not in ACT_KEYS or set(a) != ACT_KEYS[a["action"]]: raise SystemExit("ROW_CHECK %s: bad action %r" % (where, t))
    return a


def check_messages(m, where, phrase):
    if len(m) != 2 or m[0] != {"role": "system", "content": SYSTEM_VIS} or m[1]["role"] != "user": raise SystemExit("ROW_CHECK %s: system / roles" % where)
    L = m[1]["content"].split("\n")
    if not (RE_INSTR.match(L[0]) and RE_PROG.match(L[1]) and RE_ARM.match(L[2]) and L[2].startswith("Left") and RE_ARM.match(L[3]) and L[3].startswith("Right")
            and L[4] == "Menu:" and L[-1] == "Your choice:"): raise SystemExit("ROW_CHECK %s: user text is not instruction / progress / two arm lines / menu:\n%s" % (where, m[1]["content"]))
    menu = L[5:-1]; acts = [check_action(x, where) for x in menu]
    if menu[0] != '{"action": "continue"}' or len(set(menu)) != len(menu): raise SystemExit("ROW_CHECK %s: menu" % where)
    pg = [a["object"] for a in acts if a["action"] == "pregrasp"]
    if len(pg) > 1 or (pg and pg[0] != phrase): raise SystemExit("ROW_CHECK %s: pregrasp object %r is not the generation-time phrase %r" % (where, pg, phrase))
    return set(menu)


def check_rows(out):
    n = collections.Counter()
    for sp in ("train", "val", "test_unseen"):
        for kind in ("pairs", "groups", "sft"):
            p = os.path.join(out, "%s_%s.jsonl" % (kind, sp))
            for i, l in enumerate(open(p, encoding="utf-8")):
                x = json.loads(l); where = "%s:%d" % (os.path.basename(p), i)
                if set(x) != ROW_KEYS[kind]: raise SystemExit("ROW_CHECK %s: keys %s" % (where, sorted(set(x) ^ ROW_KEYS[kind])))
                vi = VINFO.get((x["id"], int(x["ck"]))) if VINFO else None
                menu = check_messages(x["messages"], where, vi["phrase"] if vi else next((json.loads(t)["object"] for t in x["messages"][1]["content"].split("\n")
                                                                                         if t.startswith('{"action": "pregrasp"')), None))
                texts = [x["chosen"], x["rejected"]] if kind == "pairs" else [y["text"] for y in x["actions"]] if kind == "groups" else [x["target"]]
                for t in texts:
                    check_action(t, where)
                    if t not in menu: raise SystemExit("ROW_CHECK %s: action %r not in the menu of its prompt" % (where, t))
                if kind == "groups" and set(texts) != menu: raise SystemExit("ROW_CHECK %s: group actions != menu" % where)
                n[kind + "_" + sp] += 1
    return dict(n)


# ---------------------------------------------------------------- analysis (reads only what build() saw: VINFO and the written files)
def analysis(out, stats):
    R = {}; rj = lambda p: [json.loads(l) for l in open(p, encoding="utf-8")]; name = lambda t: json.loads(t)["action"]
    hold = set(stats["holdout_tasks"]); vt = set(stats["val_tasks"]); sp_of = lambda t: "test_unseen" if t in hold else "val" if t in vt else "train"
    for sp in ("train", "val", "test_unseen"):
        P = rj(os.path.join(out, "pairs_%s.jsonl" % sp)); G = rj(os.path.join(out, "groups_%s.jsonl" % sp))
        pc = collections.Counter("%s > %s" % (name(p["chosen"]), name(p["rejected"])) for p in P)
        top = collections.Counter()
        for g in G:
            best = [name(a["text"]) for a in g["actions"] if a["p"] == g["actions"][0]["p"]]
            top["untied:" + best[0] if len(best) == 1 else "tied:" + "+".join(sorted(set(best)))] += 1
        R[sp] = {"trunks": stats["counts"].get("trunks_" + sp, 0), "checkpoints": stats["counts"].get("states_" + sp, 0), "groups": len(G), "pairs": len(P),
                 "sft": sum(1 for _ in open(os.path.join(out, "sft_%s.jsonl" % sp))), "pairs_with_pregrasp": sum(1 for p in P if "pregrasp" in (name(p["chosen"]), name(p["rejected"]))),
                 "groups_with_pregrasp": sum(1 for g in G if any(name(a["text"]) == "pregrasp" for a in g["actions"])), "groups_untied": sum(1 for g in G if g["untied"]),
                 "tasks_with_groups": len({g["task"] for g in G}), "trunks_with_groups": len({g["id"] for g in G}),
                 "pairs_by_chosen_rejected": dict(pc.most_common()), "group_top_action": dict(top.most_common()), "sum_pair_weight": round(sum(p["weight"] for p in P), 2)}
    # every checkpoint (not only the informative ones). "as trained" = executed vpregrasp only; "itt" = choosing pregrasp incl. degraded repeats
    for sp in ("all", "train", "val"):
        c = collections.Counter(); k1 = collections.defaultdict(list); nexec = collections.Counter()
        for (rid, ck), v in sorted(VINFO.items()):
            if sp != "all" and sp_of(v["task"]) != sp: continue
            c["checkpoints"] += 1; p = {}
            for x in v["acts"]: p[x["arm"]] = max(p.get(x["arm"], -1), x["s"] / x["n"])       # best candidate of each action type
            if "cont" not in p: c["no_continue"] += 1; continue
            mx = max(p.values()); best = sorted(k for k, q in p.items() if q == mx)
            c["best_unique:" + best[0] if len(best) == 1 else "best_tied_incl_continue" if "cont" in best else "best_tied_excl_continue"] += 1
            for k in best: c["among_best:" + k] += 1
            c["some_action_beats_continue"] += mx > p["cont"]; c["some_action_beats_continue_by_0.5"] += mx - p["cont"] >= 0.5
            c["non_pregrasp_action_beats_continue"] += max(q for k, q in p.items() if k != VARM) > p["cont"]
            c["pregrasp_beats_continue"] += p.get(VARM, -1) > p["cont"]; c["pregrasp_strictly_best"] += best == [VARM]
            c["pregrasp_worse_than_continue"] += VARM in p and p[VARM] < p["cont"]
            c["has_vpregrasp_phrase"] += bool(v["phrase"]); c["pregrasp_in_menu"] += v["in_menu"]
            if v["itt"]: nexec["%d of %d repeats executed" % (sum(e for _, e in v["itt"].values()), len(v["itt"]))] += 1
            # K1 cross estimate (same rule as build_pairs_rt: select on j=0, score on j=1, and swapped; ties by cost), three menus
            A4 = [(B.COST[x["arm"]], x["outs"]) for x in v["acts"] if x["arm"] != VARM]
            Ai = A4 + ([(B.COST[VARM], {j: o for j, (o, _) in v["itt"].items()})] if v["itt"] else [])
            Ae = [(B.COST[x["arm"]], x["outs"]) for x in v["acts"]]
            cont = next(x["outs"] for x in v["acts"] if x["arm"] == "cont")
            if all(0 in o and 1 in o for _, o in Ai):
                k1["cont"].append((cont[0] + cont[1]) / 2)
                for nm, A in (("menu4", A4), ("menu5_itt", Ai)):
                    k1["naive_" + nm].append(max((o[0] + o[1]) / 2 for _, o in A))
                    k1["cross_" + nm].append(sum(float(max(A, key=lambda t: (t[1][s], -t[0]))[1][e]) for s, e in ((0, 1), (1, 0))) / 2)
                if all(0 in o and 1 in o for _, o in Ae):
                    k1["cross_menu5_executed_only_subset"].append(sum(float(max(Ae, key=lambda t: (t[1][s], -t[0]))[1][e]) for s, e in ((0, 1), (1, 0))) / 2)
                    k1["cont_on_that_subset"].append((cont[0] + cont[1]) / 2)
        m = {k: round(sum(x) / len(x), 4) for k, x in k1.items()}
        R["checkpoints_" + sp] = {"counts": dict(sorted(c.items())), "vpregrasp_repeats": dict(sorted(nexec.items())), "oracle_k1": m, "oracle_k1_n": {k: len(x) for k, x in k1.items()},
                                  "oracle_gain_cross_minus_continue": {k[6:]: round(m[k] - m["cont"], 4) for k in ("cross_menu4", "cross_menu5_itt") if k in m}}
    R["oracle_note"] = ("cross_* = select each checkpoint's action from repeat j=0 and score it on the independent repeat j=1 (and swapped): unbiased for 'pick after seeing one "
                        "outcome per action', so selection noise is removed; naive_* selects and scores on the same repeats (optimistic). menu5_itt: choosing pregrasp gets the "
                        "branch outcome whether or not the motion executed. Checkpoint-weighted, not episode-weighted; failed trunks are over-represented by the quota.")
    return R


def show(out, n):
    G = [json.loads(l) for l in open(os.path.join(out, "groups_train.jsonl"), encoding="utf-8")]
    pick = [g for g in G if any(json.loads(a["text"])["action"] == "pregrasp" for a in g["actions"])][:max(0, n - 1)] + \
           [g for g in G if not any(json.loads(a["text"])["action"] == "pregrasp" for a in g["actions"])][:1]
    for g in pick[:n]:
        print("=" * 30, "EXAMPLE", g["id"], "ck", g["ck"]); print("[system]\n" + g["messages"][0]["content"]); print("[user]\n" + g["messages"][1]["content"])
        print("[candidates: text | measured success rate | n]")
        for a in g["actions"]: print("  %s | p=%.2f | n=%d" % (a["text"], a["p"], a["n"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", nargs="+", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--margin", type=float, default=0.5); ap.add_argument("--min-conf", type=float, default=0.85); ap.add_argument("--max-pairs-per-state", type=int, default=6)
    ap.add_argument("--k1", type=int, default=RC.K1); ap.add_argument("--val-frac", type=float, default=0.2); ap.add_argument("--sft-all-success", action="store_true")
    ap.add_argument("--flip-joint", type=float, default=0.05); ap.add_argument("--flip-step", type=int, default=100); ap.add_argument("--flip-margin", type=float, default=0.75)
    ap.add_argument("--flip-min-n", type=int, default=4); ap.add_argument("--show", type=int, default=0)
    a = ap.parse_args(); a.arms = ",".join(ARMS)
    files = sorted(f for g in a.gen for f in glob.glob(g))
    if not files: raise SystemExit("no input files: %s" % a.gen)
    inp = collections.Counter()
    for f in files:
        for l in open(f, encoding="utf-8"):
            if not l.endswith("\n"): inp["unfinished_last_line"] += 1; continue
            try: r = json.loads(l)
            except ValueError: inp["unparsable_line"] += 1; continue
            inp["rows"] += 1; inp["rows_error"] += bool(r.get("error")); inp["rows_expert_skipped"] += bool(r.get("skipped")); inp["rows_branched"] += bool(r.get("branched"))
            inp["rows_trunk_only"] += (not r.get("error") and not r.get("skipped") and not r.get("branched"))
            if r.get("branched") and VARM not in (r.get("cfg") or {}).get("arms", []): inp["branched_rows_generated_without_vpregrasp"] += 1
    install(); B.build(a)                    # the unchanged builder writes pairs_* / groups_* / sft_* / flips_* / stats.json
    sp = os.path.join(a.out, "stats.json"); stats = json.load(open(sp, encoding="utf-8"))
    rows = check_rows(a.out); A = analysis(a.out, stats)
    stats["vis"] = {"builder": "pairs/build_pairs_vpg_rt.py", "base_builder_sha": BASE_SHA, "rt_common_sha": RC_SHA, "prompt_tag": PROMPT_TAG, "system": SYSTEM_VIS,
                    "menu_line": '{"action": "pregrasp", "object": "<phrase>"}', "input_files": [os.path.abspath(f) for f in files], "input": dict(inp),
                    "degraded": dict(DEG), "degraded_note": "vpregrasp branches whose motion did not execute: dropped (not vpregrasp samples, not added to continue)",
                    "rows_checked": rows, "row_check": "system == SYSTEM_VIS; user text = instruction, progress, two arm lines, menu; every action in its menu; pregrasp object == cand_info.vpg_phrase.phrase"}
    json.dump(stats, open(sp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump(A, open(os.path.join(a.out, "analysis.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\nINPUT", json.dumps(dict(inp))); print("DEGRADED_DROPPED", json.dumps(dict(DEG))); print("ROWS_CHECKED_OK", json.dumps(rows))
    print("VAL_TASKS", stats["val_tasks"]); print("ANALYSIS", json.dumps(A, ensure_ascii=False, indent=1))
    if a.show: show(a.out, a.show)
    print("BUILD_VIS_OK", a.out)


if __name__ == "__main__":
    main()
