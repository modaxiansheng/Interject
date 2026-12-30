"""RoboTwin: branch results -> contrastive training samples of the supervisor (CPU). Same output format as the LIBERO-PRO builder, can be used by train_sup.py (--data = output folder):
  pairs_<split>.jsonl   {messages, chosen, rejected, weight, flip, conf, p_chosen, p_rejected, n_chosen, n_rejected, id, ck, task, config}
  groups_<split>.jsonl  {messages, actions:[{text, p, n, arm, cand_source}], untied, id, ck, task, config} (only states where the actions differ)
  sft_<split>.jsonl     {messages, target} (best intervention of the state; ties: first (s+1)/(n+2), then the cost continue<subgoal<rephrase<pregrasp<retry)
  flips_<split>.jsonl   decision flips: same task and config, almost equal proprioception (joints of both arms L-inf <= --flip-joint rad, same gripper states, step difference <= --flip-step),
                        best interventions exchanged (each by >= --flip-margin), all four success rates from >= --flip-min-n samples; the pairs involved get flip=true.
                        "Same state" uses policy observations only (proprioception), no object pose.
  stats.json            counts, success rate per intervention and oracle (naive / cross) from the first K1 repeats only (independent of added repeats), split table, held-out leak check.
Split: held-out tasks (rt_common.holdout_tasks) -> test_unseen; of the other task families the share --val-frac, chosen by hash, -> val (whole families, no result is read), the rest -> train. Flip pairs across splits are dropped.
Arms: --arms (default: strict set of four cont,retry,rephrase,subgoal). A pregrasp branch in the input is dropped by default: not in the menu, not in the training data;
      for the additional arm of five give --arms cont,retry,rephrase,subgoal,pregrasp. stats.json records the arms and the number of dropped branches.
Refused: records with another prompt_version (an older menu had the side of the objects), records with a non-whitelisted field in a checkpoint observation (LEAK_OBS).
Pair gate and weight as in the LIBERO-PRO builder: difference >= --margin (0.5), conf = P(theta_chosen > theta_rejected | Beta(1,1) prior) >= --min-conf (0.85),
weight = difference x (2 conf - 1); at most --max-pairs-per-state (6) per state, pairs in a flip are not limited.
Used through build_pairs_vpg_rt.py, which adds the camera-only pregrasp.
"""
import argparse, collections, glob, json, math, os, sys, zlib

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(HERE), "collect")); sys.path.insert(0, HERE)
import rt_common as RC  # noqa: E402

COST = {"cont": 0, "subgoal": 1, "rephrase": 2, "pregrasp": 3, "retry": 4}


def p_greater(s1, n1, s2, n2, grid=2000):
    """P(theta1 > theta2), theta_i ~ Beta(si+1, ni-si+1) independent (numerical integration)."""
    def pdf(x, a, b): return math.exp((a - 1) * math.log(x) + (b - 1) * math.log(1 - x) - (math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)))
    a1, b1, a2, b2 = s1 + 1, n1 - s1 + 1, s2 + 1, n2 - s2 + 1; h = 1.0 / grid; cdf2 = 0.0; tot = 0.0; prev2 = 0.0
    for i in range(grid):
        x = (i + 0.5) * h; f2 = pdf(x, a2, b2); cdf2 += 0.5 * (prev2 + f2) * h if i else f2 * h * 0.5; prev2 = f2
        tot += pdf(x, a1, b1) * cdf2 * h
    return min(1.0, max(0.0, tot))


def val_families(hold, val_frac, salt="rt_val_v2"):
    """val = whole task families (families of the training tasks sorted by the hash of their name, the first round(val_frac x number of families); no result is read),
    so the best checkpoint is chosen on tasks that were not trained on, like the held-out test."""
    fams = sorted({RC.family_of(t) for t in RC.TASKS if t not in hold}, key=lambda f: (zlib.crc32(("%s|%s" % (salt, f)).encode()), f))
    return set(fams[:max(1, int(round(val_frac * len(fams))))]) if val_frac > 0 else set()


def split_for(rec, hold, val_frac, vfams=None):
    if rec["task"] in hold: return "test_unseen"
    vf = val_families(hold, val_frac) if vfams is None else vfams
    return "val" if RC.family_of(rec["task"]) in vf else "train"


def states_of(rec, k1, arms=RC.STRICT_ARMS, dropped=None):
    """Trunk record -> one state per checkpoint: {acts: {key: {arm, cand, cand_source, s, n, s1, n1, outs1}}, menu_cands, obs, ...}
    Branches of other arms than `arms` (by default pregrasp) are dropped and not in the menu; dropped (Counter) counts them."""
    out = []
    by_ck = collections.defaultdict(list)
    for b in rec.get("branches") or []:
        if b.get("skipped"): continue
        if b["arm"] not in arms:
            if dropped is not None: dropped[b["arm"]] += 1
            continue
        by_ck[b["ck"]].append(b)
    for ck in rec.get("checkpoints") or []:
        acts = {}
        for b in by_ck.get(ck["step"], []):
            key = (b["arm"], b.get("cand")); a = acts.setdefault(key, {"arm": b["arm"], "cand": b.get("cand"), "ci": b.get("ci", 0), "cand_source": b.get("cand_source"),
                                                                       "s": 0, "n": 0, "s1": 0, "n1": 0, "outs": {}})
            ok = bool(b.get("success_in_cap")); a["s"] += ok; a["n"] += 1; a["outs"][b["j"]] = ok
            if b["j"] < k1: a["s1"] += ok; a["n1"] += 1
        if not acts: continue
        ran = {(x["arm"], x["cand"]) for x in acts.values()}
        menu = {k: [c for c in (ck.get("cands") or {}).get(k, []) if (k, c) in ran] for k in ("rephrase", "subgoal", "pregrasp") if k in arms}
        out.append({"ck": ck["step"], "obs": ck["obs"], "acts": acts, "menu": menu, "topped_up": ck.get("topped_up")})
    return out


def act_text(a): return RC.action_text(RC.action_dict(a["arm"], a["cand"]))


def build(a):
    hold = set(RC.holdout_tasks()); recs = []; seen = set(); dup = 0
    for g in a.gen:
        for f in sorted(glob.glob(g)):
            for l in open(f, encoding="utf-8"):
                try: r = json.loads(l)
                except ValueError: continue
                if r.get("error") or r.get("skipped") or not r.get("branched"): continue
                if r.get("prompt_version") != RC.PROMPT_VERSION:
                    raise SystemExit("REFUSE: %s has prompt_version=%r, not %s (the older menu had the side of the objects and must not be used for training)" % (r["id"], r.get("prompt_version"), RC.PROMPT_VERSION))
                for ck in r.get("checkpoints") or []:
                    try: RC.check_supervisor_obs(ck["obs"])
                    except ValueError as e: raise SystemExit("LEAK_OBS: %s step %s: %s" % (r["id"], ck.get("step"), e))
                if r["id"] in seen: dup += 1; continue
                seen.add(r["id"]); recs.append(r)
    os.makedirs(a.out, exist_ok=True)
    files = {}; cnt = collections.Counter(); k1_arm = collections.defaultdict(lambda: [0, 0]); oracle = collections.defaultdict(list)

    def output_file(key):
        # Opening with "w" in setdefault would truncate existing rows on every call.
        if key not in files:
            files[key] = open(os.path.join(a.out, key + ".jsonl"), "w", encoding="utf-8")
        return files[key]

    allstates = []; arms = tuple(x for x in a.arms.split(",") if x); dropped = collections.Counter()
    if "cont" not in arms or any(x not in RC.ALL_ARMS for x in arms): raise SystemExit("--arms must contain cont and be a subset of %s: %s" % (",".join(RC.ALL_ARMS), a.arms))
    vfams = val_families(hold, a.val_frac)
    for r in recs:
        sp = split_for(r, hold, a.val_frac, vfams); cnt["trunks_" + sp] += 1
        for st in states_of(r, a.k1, arms, dropped):
            cnt["states_" + sp] += 1; acts = list(st["acts"].values())
            msgs = RC.build_messages(r["instruction"], st["obs"], st["menu"])
            for x in acts:
                k1_arm[x["arm"]][0] += x["s1"]; k1_arm[x["arm"]][1] += x["n1"]
            # oracle from the first K1 repeats: naive = the same j<K1 repeats select and estimate; cross = j=0 selects, j=1 estimates, then exchanged
            if all(x["n1"] >= 1 for x in acts):
                oracle["cont_k1"].append(next((x["s1"] / x["n1"] for x in acts if x["arm"] == "cont"), None))
                oracle["naive_k1"].append(max(x["s1"] / x["n1"] for x in acts))
                if all(0 in x["outs"] and 1 in x["outs"] for x in acts):
                    c = []
                    for sel, est in ((0, 1), (1, 0)):
                        best = max(acts, key=lambda x: (x["outs"][sel], -COST[x["arm"]])); c.append(float(best["outs"][est]))
                    oracle["cross_k1"].append(sum(c) / 2)
            pairs = []
            for x in acts:
                for y in acts:
                    if x is y: continue
                    px, py = x["s"] / x["n"], y["s"] / y["n"]
                    if px - py < a.margin: continue
                    conf = p_greater(x["s"], x["n"], y["s"], y["n"])
                    if conf < a.min_conf: continue
                    pairs.append({"messages": msgs, "chosen": act_text(x), "rejected": act_text(y), "weight": round((px - py) * (2 * conf - 1), 4), "flip": False,
                                  "conf": round(conf, 4), "p_chosen": px, "p_rejected": py, "n_chosen": x["n"], "n_rejected": y["n"], "id": r["id"], "ck": st["ck"],
                                  "task": r["task"], "config": r["config"]})
            pairs.sort(key=lambda p: -(p["p_chosen"] - p["p_rejected"]))
            st.update(rec=r, split=sp, msgs=msgs, pairs=pairs); allstates.append(st)
    # ---------------- flips
    nflip = 0; by_tc = collections.defaultdict(list)
    for st in allstates: by_tc[(st["rec"]["task"], st["rec"]["config"])].append(st)

    def best(st):
        acts = [x for x in st["acts"].values() if x["n"] >= a.flip_min_n]
        return {act_text(x): x["s"] / x["n"] for x in acts}
    for _, L in by_tc.items():
        for i in range(len(L)):
            for j in range(i + 1, len(L)):
                A, B = L[i], L[j]
                if A["split"] != B["split"] or A["rec"]["id"] == B["rec"]["id"] and A["ck"] == B["ck"]: continue
                if abs(A["ck"] - B["ck"]) > a.flip_step: continue
                ja = A["obs"]["arms"]; jb = B["obs"]["arms"]
                if any(abs(u - v) > a.flip_joint for s in ("left", "right") for u, v in zip(ja[s]["joints"], jb[s]["joints"])): continue
                if any((ja[s]["gripper"] > 0.5) != (jb[s]["gripper"] > 0.5) for s in ("left", "right")): continue
                pa, pb = best(A), best(B); common = set(pa) & set(pb)
                for x in common:
                    for y in common:
                        if x != y and pa[x] - pa[y] >= a.flip_margin and pb[y] - pb[x] >= a.flip_margin:
                            nflip += 1
                            for S, c_, r_ in ((A, x, y), (B, y, x)):
                                for p in S["pairs"]:
                                    if p["chosen"] == c_ and p["rejected"] == r_: p["flip"] = True
                            fo = output_file("flips_" + A["split"])
                            fo.write(json.dumps({"a": [A["rec"]["id"], A["ck"]], "b": [B["rec"]["id"], B["ck"]], "x": x, "y": y, "pa": [pa[x], pa[y]], "pb": [pb[x], pb[y]]}) + "\n")
    # ---------------- output
    for st in allstates:
        sp = st["split"]; keep = [p for k, p in enumerate(st["pairs"]) if k < a.max_pairs_per_state or p["flip"]]
        fo = output_file("pairs_" + sp)
        for p in keep: fo.write(json.dumps(p, ensure_ascii=False) + "\n")
        cnt["pairs_" + sp] += len(keep)
        acts = sorted(st["acts"].values(), key=lambda x: (-x["s"] / x["n"], -(x["s"] + 1) / (x["n"] + 2), COST[x["arm"]]))
        if keep:
            cnt["informative_states_" + sp] += 1
            top = acts[0]["s"] / acts[0]["n"]
            g = {"messages": st["msgs"], "actions": [{"text": act_text(x), "p": round(x["s"] / x["n"], 4), "n": x["n"], "arm": x["arm"], "cand_source": x["cand_source"]} for x in acts],
                 "untied": sum(1 for x in acts if x["s"] / x["n"] == top) == 1, "id": st["rec"]["id"], "ck": st["ck"], "task": st["rec"]["task"], "config": st["rec"]["config"]}
            fo = output_file("groups_" + sp); fo.write(json.dumps(g, ensure_ascii=False) + "\n")
        if keep or a.sft_all_success and all(x["s"] == x["n"] for x in acts):
            tgt = act_text(acts[0]) if keep else RC.action_text({"action": "continue"})
            fo = output_file("sft_" + sp)
            fo.write(json.dumps({"messages": st["msgs"], "target": tgt, "id": st["rec"]["id"], "ck": st["ck"]}, ensure_ascii=False) + "\n")
        cnt["best_" + acts[0]["arm"]] += bool(keep)
    for f in files.values(): f.close()
    for sp in ("train", "val", "test_unseen"):   # train_sup needs the file to exist
        for k in ("pairs", "groups", "sft"):
            p = os.path.join(a.out, "%s_%s.jsonl" % (k, sp))
            if not os.path.exists(p): open(p, "w").close()
    leak = sorted({st["rec"]["task"] for st in allstates if st["split"] != "test_unseen" and st["rec"]["task"] in hold})
    mean = lambda v: round(sum(x for x in v if x is not None) / max(1, len([x for x in v if x is not None])), 4) if v else None
    stats = {"trunks": len(recs), "duplicate_ids_dropped": dup, "arms": list(arms), "strict": "pregrasp" not in arms,
             "branches_dropped_by_arm": dict(dropped), "counts": dict(cnt), "flip_events": nflip,
             "arm_success_rate_k1": {k: round(v[0] / v[1], 4) if v[1] else None for k, v in k1_arm.items()},
             "oracle_per_state_k1": {k: mean(v) for k, v in oracle.items()}, "n_states_oracle": {k: len(v) for k, v in oracle.items()},
             "holdout_tasks": sorted(hold), "leak_check_holdout_in_train_or_val": leak, "val_families": sorted(vfams),
             "val_tasks": sorted(t for t in RC.TASKS if RC.family_of(t) in vfams and t not in hold), "prompt_version": RC.PROMPT_VERSION,
             "params": {k: getattr(a, k) for k in ("margin", "min_conf", "max_pairs_per_state", "k1", "val_frac", "flip_joint", "flip_step", "flip_margin", "flip_min_n")},
             "estimator_note": "values from the first K1 repeats do not depend on added repeats; cross_k1 is an unbiased estimate of the true success rate of 'look at one result per intervention, then choose', naive_k1 is optimistic"}
    json.dump(stats, open(os.path.join(a.out, "stats.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(stats, ensure_ascii=False)[:2000])
    if leak: raise SystemExit("LEAK: held-out tasks in train/val: %s" % leak)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", nargs="+", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--margin", type=float, default=0.5); ap.add_argument("--min-conf", type=float, default=0.85); ap.add_argument("--max-pairs-per-state", type=int, default=6)
    ap.add_argument("--k1", type=int, default=RC.K1); ap.add_argument("--val-frac", type=float, default=0.2); ap.add_argument("--sft-all-success", action="store_true")
    ap.add_argument("--flip-joint", type=float, default=0.05); ap.add_argument("--flip-step", type=int, default=100); ap.add_argument("--flip-margin", type=float, default=0.75)
    ap.add_argument("--flip-min-n", type=int, default=4)
    ap.add_argument("--arms", default=RC.DEFAULT_ARMS, help="use only the branches of these interventions (default: strict set of four; the additional arm of five adds pregrasp)")
    build(ap.parse_args())


if __name__ == "__main__":
    main()
