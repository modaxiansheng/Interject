"""Turn branch outcomes into same-state training pairs for the supervisor (CPU only).
build_pairs_vpg2.py runs this module's main() for data with the camera pregrasp; see there for the prompt that the final supervisor uses.
Input: branch records (--gen, one or more globs), optionally old measurement records (--legacy folder: only cont / retry, no state observation).
For every checkpoint (one simulator state): the K repeats of each intervention (arm + candidate text) -> success rate p (success within the step limit; --label ext: within limit + extra steps)
and mean fraction of goal conditions gf.
Output (one jsonl per split, in --out):
  pairs_<split>.jsonl  pairs from the same state with p(chosen) - p(rejected) >= --margin (default 0.5); weight: see below; pairs that belong to a decision flip have flip=true.
                       At most --max-pairs-per-state per state (largest difference first); flip pairs beyond the limit are kept (counts.flip_pairs_added_beyond_cap_<split>).
  groups_<split>.jsonl all interventions of a state with p / n / gf / cand_source (for ranking, scoring and evaluation); only informative states;
                       untied=true: exactly one intervention has the highest p.
  sft_<split>.jsonl    plain SFT control: target = best intervention of the state (ties: higher gf, then lower cost: continue < subgoal < rephrase < pregrasp < retry);
                       only informative states; --sft-all-success also adds states where every intervention succeeds (target = continue).
  flips_<split>.jsonl  decision flips: same cell and task, almost the same world state (end-effector and object positions differ by <= --flip-dist m, same gripper and goal status),
                       but the best intervention changes (in A, x beats y by >= --flip-margin; in B, y beats x by >= --flip-margin; default 0.75),
                       and all four success rates have at least --flip-min-n repeats (default 4).
  stats.json           counts, how often each intervention is best, candidate sources, oracle success rates (cont only / cont+retry / all):
                       naive = the same repeats choose and estimate (selection bias, optimistic);
                       cross = even repeats choose, odd repeats estimate, then swapped and averaged (no selection bias).
Prompt: no BDDL goal status unless --goal-status (ablation); --no-menu does not list the candidates.
--exclude-cand-source drops the branches of these candidate sources and removes the candidates from the menu in the prompt.
Skipped branches (candidates that were not executed) enter no statistics, are removed from the menu of their checkpoint and are counted in stats.json, skipped_branches.
The label side (never the prompt) uses the BDDL goal in two places: ties of the SFT target are broken by goal_frac (gf); a flip needs equal goal status in both states.
Split: tasks (base suite + task number, with all perturbation cells of the task) are held out for test_unseen (--holdout-frac or --holdout);
      of the other tasks, --val-frac of the trunks (trunk = one episode of the plain policy, from which the branches start) become val; flips across splits are dropped.
      So val has the same tasks as train but other trunks (used to choose the checkpoint); only test_unseen has unseen tasks.
      --holdout-mode stratified (default): round(--holdout-frac x tasks) in every base suite. --val-mode stratified (default): inside each perturbation cell, --val-frac of the
      informative trunks (rounded up) and of the other trunks. split_table gives the sizes; leak_check makes sure that no held-out task is in train / val.
Several sources: --gen may list several globs. Every trunk gets source = "<folder of the file>:<scheme>", scheme = adaptive (cfg.adaptive true: K1 = 2 repeats first, informative checkpoints
  filled up to K) / fixed_k (always K repeats) / legacy_measure (--legacy). Labels mean the same in all schemes; only the number of repeats n differs, and n is stored in pairs / groups.
  If an id occurs in several files, the first one read is kept (order of --gen, then file name); duplicate_ids_dropped counts the others. by_source counts per source.
  --min-step / --min-left drop checkpoints before step min-step or fewer than min-left steps before the limit (default 0 = keep all); see checkpoints_filtered.
Bias of adaptive repeats: whether a checkpoint gets more repeats depends on its first round (j < K1), and that round is also part of "all branches". So rates and oracles over all branches
  are biased. stats.json also has the K1 version, which uses only j < K1: arm_success_rate_k1, oracle_success_per_state_k1 (naive_k1 / cross_k1), k1_by_ck_index.
  Rates of the K1 version are unbiased for the population of processed checkpoints; cross_k1 estimates without bias the success rate of "choose after one repeat each", which is not above
  the true oracle; naive_k1 is optimistic. The true oracle lies between them. Quote the K1 version (see estimator_note).
Pair labels use all branches. Confidence conf = P(theta_chosen > theta_rejected | data) with independent Beta(1,1) priors, exact sum. Pairs with conf < --min-conf (default 0.85) are dropped:
  these differ by a single outcome (1/2 vs 0/2 and 2/2 vs 1/2: 0.80; 2/2 vs 2/4 and 2/4 vs 0/2: 0.82). Kept pairs have conf >= 0.89 (1/2 vs 0/4: 0.893; 3/4 vs 1/4: 0.897; 2/4 vs 0/4: 0.917;
  2/2 vs 0/2: 0.95; 4/4 vs 0/4: 0.996).
  weight = difference x (2 conf - 1) (--pair-weight conf, default; diff = difference only). Informative state = at least one such pair (--min-conf 0 --pair-weight diff turns this filter off).
  Order of equal success rates (SFT target): shrunken estimate (s+1)/(n+2) (4/4 before 2/2), then gf, then cost.
  pair_replication: pairs chosen from the first round only, checked on the additional repeats only; an unbiased check of the label noise.
  pair_replication_selected_pairs: the same check on the training pairs; not independent, because these were chosen with all repeats.
Early stop: if every intervention fails at the first checkpoints of a trunk, its later checkpoints are skipped; see truncation. Late states of such trunks are missing in the training data.
flip_rule.rejected_candidates counts at which filter each near pair of states drops out.
Usage: python libero_pro/sup/build_pairs.py --gen '<data>/<folder>/out_*.jsonl' [more globs] --out <data>/<pairs folder>
"""
import argparse, collections, glob, json, math, os, sys, zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sup_common as SC  # noqa: E402

COST = {"cont": 0, "subgoal": 1, "rephrase": 2, "pregrasp": 3, "retry": 4}
ORACLE_NOTE = ("naive: the same repeats are used both to pick the best intervention and to estimate its success (selection bias, optimistic); "
               "cross: repeats with even j pick the intervention, repeats with odd j estimate its success rate, then the halves are swapped and averaged "
               "(cross-estimate, no selection bias; actions with an empty half are skipped in that direction)")


ESTIMATOR_NOTE = ("All-branch numbers (arm_success_rate, naive and cross of oracle_success_per_state) are biased for adaptive data: the first round j<K1 decides whether a state gets more repeats, "
                  "such states are sampled more often, and their first round was kept because the interventions differed. K1 numbers (arm_success_rate_k1 / oracle_success_per_state_k1, only branches j<K1) "
                  "do not depend on the extra repeats: intervention rates and the cont baseline are unbiased for the processed checkpoints; cross_k1 (choose with j=0, estimate with j=1, swap, average) is an unbiased estimate of the success rate of choosing after one repeat each, "
                  "which is not above the true oracle; naive_k1 is optimistic. The true oracle lies between cross_k1 and naive_k1. Quote the K1 numbers. "
                  "The population of both is limited by the checkpoint rule and the early stop (see truncation): no step 0, no checkpoints within min_left steps of the limit, no later checkpoints of abandoned trunks.")
TRUNC_NOTE = ("Early stop: if every intervention fails in the first round at the first abandon_n checkpoints of a trunk, its other checkpoints are skipped (no candidates, no branches). "
              "So the training data has no late states of trunks that no intervention could save early on; the supervisor has no training signal there, and such states are out of distribution in the closed loop.")


def beta_gt(s1, n1, s2, n2):
    """P(theta1 > theta2 | data), theta1 ~ Beta(s1+1, n1-s1+1) and theta2 ~ Beta(s2+1, n2-s2+1) independent (uniform priors). Exact sum for integer parameters."""
    a1, b1, a2, b2 = s1 + 1, n1 - s1 + 1, s2 + 1, n2 - s2 + 1
    lb = lambda x, y: math.lgamma(x) + math.lgamma(y) - math.lgamma(x + y)
    # P(θ2 > θ1) = Σ_{i=0}^{a2-1} B(a1+i, b1+b2) / ((b2+i) B(1+i, b2) B(a1, b1))
    q = sum(math.exp(lb(a1 + i, b1 + b2) - math.log(b2 + i) - lb(1 + i, b2) - lb(a1, b1)) for i in range(a2))
    return min(1.0, max(0.0, 1.0 - q))


def pair_conf(x, y):
    """Confidence of the pair (chosen=x, rejected=y): P(theta_x > theta_y | successes / repeats of both)."""
    return beta_gt(sum(o for o, _ in x["outcomes"]), x["n"], sum(o for o, _ in y["outcomes"]), y["n"])


def pair_weight(x, y, conf, mode):
    d = x["p"] - y["p"]
    return d if mode == "diff" else d * max(0.0, 2 * conf - 1)


def k1_of(r, default):
    """Repeats K1 of the first round of this trunk (cfg.k1 for adaptive records; otherwise --k1, default 2: also the first K1 repeats of each intervention, independent of the outcome)."""
    return int((r.get("cfg") or {}).get("k1") or default)


def half(x, k1, top=False):
    """Outcomes of intervention x with j < k1 (first round) or j >= k1 (additional repeats)."""
    return [o for o, j in x["outcomes"] if (j >= k1 if top else j < k1)]


def base_suite(key): return key.split(":")[0]


def pick_holdout(keys, frac, seed, mode):
    """Held-out tasks. hash: round(frac x tasks) of all tasks by hash; stratified: round(frac x tasks of the suite) in every base suite."""
    h = lambda k: zlib.crc32(("hold|%d|" % seed + k).encode())
    if mode == "hash": return set(sorted(keys, key=h)[:int(round(frac * len(keys)))])
    out = set(); by = collections.defaultdict(list)
    for k in keys: by[base_suite(k)].append(k)
    for b, ks in by.items(): out |= set(sorted(ks, key=h)[:int(round(frac * len(ks)))])
    return out


def assign_splits(recs, hold, inf_ids, a):
    """Trunk id -> split. Held-out tasks -> test_unseen. Others: hash = val_frac by the hash of the id;
    stratified = inside every perturbation cell, informative trunks (inf_ids) and the others are sorted by hash separately; ceil(val_frac x n) of the first (at least 1 if n >= 2) and round(val_frac x n) of the second become val."""
    hv = lambda i: zlib.crc32(("val|%d|" % a.split_seed + i).encode()); sp = {}
    rest = collections.defaultdict(lambda: ([], []))
    for r in recs:
        if task_key(r) in hold: sp[r["id"]] = "test_unseen"
        elif a.val_mode == "hash": sp[r["id"]] = "val" if hv(r["id"]) % 1000 < a.val_frac * 1000 else "train"
        else: rest[r["suite"]][0 if r["id"] in inf_ids else 1].append(r["id"])
    for cell, (inf, oth) in rest.items():
        for ids, up in ((inf, True), (oth, False)):
            ids = sorted(ids, key=hv)
            n = (int(math.ceil(a.val_frac * len(ids) - 1e-9)) if len(ids) >= 2 else 0) if up else int(round(a.val_frac * len(ids)))
            if a.val_frac <= 0: n = 0
            for k, i in enumerate(ids): sp[i] = "val" if k < n else "train"
    return sp


def scheme_of(r):
    """How the trunk was collected: adaptive (adaptive number of repeats) / fixed_k (cfg has no adaptive, or it is false) / legacy_measure."""
    if r.get("legacy"): return "legacy_measure"
    return "adaptive" if (r.get("cfg") or {}).get("adaptive") else "fixed_k"


def load(a):
    recs = []; seen = set(); a.duplicate_ids_dropped = 0
    for g in a.gen:
        for f in sorted(glob.glob(g)):
            d = os.path.basename(os.path.dirname(os.path.abspath(f)))
            for l in open(f):
                try: r = json.loads(l)
                except ValueError: continue
                if "error" in r: continue
                if r["id"] in seen: a.duplicate_ids_dropped += 1; continue   # the same trunk in several sources: keep the first one read
                seen.add(r["id"]); r["_source"] = "%s:%s" % (d, scheme_of(r)); recs.append(r)
    for d in a.legacy:
        for f in sorted(glob.glob(os.path.join(d, "out_*.jsonl"))):
            for l in open(f):
                try: r = json.loads(l)
                except ValueError: continue
                if "error" in r: continue
                r["legacy"] = True; r["id"] = "legacy|%s|t%d|s%d" % (r["suite"], r["task"], r["seed"]); r["init_state"] = r["seed"]
                r["checkpoints"] = [{"step": int(s), "trigger": "grid", "imgs": None, "cands": {},
                                     "obs": {"progress": {"step": int(s), "cap": r["cap"], "n_vla_calls": (int(s) + 4) // 5}, "eef": e}}
                                    for s, e in sorted(r.get("ck_eef", {}).items(), key=lambda x: int(x[0]))]
                for b in r["branches"]: b.setdefault("cand", None); b.setdefault("ci", 0)
                r["_source"] = "%s:legacy_measure" % os.path.basename(os.path.abspath(d)); recs.append(r)
    return recs


def task_key(r): return "%s:%d" % (r["suite"].split("_")[1], int(r["task"]))   # e.g. goal:3; the lan / object / swap / task perturbation cells of a task count as one task


def cand_src(b, r):
    if b["arm"] in ("cont", "retry"): return "fixed"
    if b.get("cand_source"): return b["cand_source"]
    return "bddl_oracle(v1)" if r.get("prompt_version", "sup_prompt_v1") == "sup_prompt_v1" else "unknown"


def oracle_of(ck):
    """BDDL goal information of a checkpoint: v2 records have it in ck["oracle"], v1 records in obs."""
    if ck.get("oracle"): return ck["oracle"]
    o = ck.get("obs") or {}
    return {"goal": o.get("goal"), "goal_sat": o.get("goal_sat")} if o.get("goal") is not None else None


def menu_sources(ck, r):
    """Source of every menu candidate of a checkpoint, {(arm, text): cand_source}: from cand_meta; without it (v1 / old data) from the branches of the checkpoint, then guessed from the version."""
    m = {}
    for x in ck.get("cand_meta") or []: m[(x["arm"], x["text"])] = x.get("cand_source")
    for b in r.get("branches", []):
        if b.get("ck") == ck["step"] and b["arm"] not in ("cont", "retry"): m.setdefault((b["arm"], b.get("cand")), cand_src(b, r))
    dflt = "bddl_oracle(v1)" if r.get("prompt_version", "sup_prompt_v1") == "sup_prompt_v1" else "unknown"
    for arm, xs in (ck.get("cands") or {}).items():
        for x in xs: m.setdefault((arm, x), dflt)
    return m


def filter_menu(ck, r, excl, skipped=()):
    """Remove from the menu the candidates whose source is in excl and the candidates that were skipped (not executed) at this checkpoint, skipped={(arm, text)}.
    Returns (new menu, number removed because of excl)."""
    cands = ck.get("cands") or {}
    if not excl and not skipped: return cands, 0
    src = menu_sources(ck, r) if excl else {}; out = {}; n = 0
    for arm, xs in cands.items():
        keep = [x for x in xs if src.get((arm, x)) not in excl]; n += len(xs) - len(keep)
        out[arm] = [x for x in keep if (arm, x) not in skipped]
    return out, n


def states(recs, a):
    """One entry per checkpoint: outcome statistics of the interventions + prompt."""
    out = []; skipped = collections.Counter(); a.menu_removed = 0; a.skipped_branches = collections.Counter(); a.ck_filtered = collections.Counter()
    excl = set(filter(None, a.exclude_cand_source.split(",")))
    for r in recs:
        by_ck = collections.defaultdict(lambda: collections.defaultdict(list)); src = {}; skip_ck = collections.defaultdict(set)
        for b in r["branches"]:
            if b.get("skipped"):   # not executed (e.g. the pregrasp object could not be resolved): not an outcome, and removed from the menu of this checkpoint
                a.skipped_branches[str(b["skipped"])] += 1; skip_ck[b["ck"]].add((b["arm"], b.get("cand"))); continue
            cs = cand_src(b, r)
            if cs in excl: skipped[cs] += 1; continue
            ok = b["success_in_cap"] if a.label == "cap" else b["success"]
            lst = by_ck[b["ck"]][(b["arm"], b.get("cand"))]
            lst.append((bool(ok), b.get("goal_frac"), int(b["j"]) if "j" in b else len(lst)))   # old data without j: numbered in order of appearance
            src[(b["ck"], b["arm"], b.get("cand"))] = cs
        for ck in r["checkpoints"]:
            if ck["step"] < a.min_step: a.ck_filtered["step<min_step"] += 1; continue
            if a.min_left and int(r.get("cap", 10 ** 9)) - ck["step"] < a.min_left: a.ck_filtered["left<min_left"] += 1; continue
            acts = []
            for (arm, cand), v in by_ck.get(ck["step"], {}).items():
                gfs = [g for _, g, _ in v if g is not None]
                acts.append({"arm": arm, "cand": cand, "text": SC.action_text(SC.action_dict(arm, cand)), "n": len(v),
                             "p": sum(o for o, _, _ in v) / len(v), "gf": sum(gfs) / len(gfs) if gfs else None,
                             "outcomes": [(o, j) for o, _, j in v], "cand_source": src.get((ck["step"], arm, cand))})
            if len(acts) < 2: continue
            # equal success rate: compare the shrunken estimate (s+1)/(n+2) (4/4 before 2/2; more stable with mixed n), then gf, then cost
            acts.sort(key=lambda x: (-x["p"], -(x["p"] * x["n"] + 1) / (x["n"] + 2), -(x["gf"] or 0), COST.get(x["arm"], 9)))
            orc = oracle_of(ck)
            menu, nrm = filter_menu(ck, r, excl, skip_ck.get(ck["step"], ())); a.menu_removed += nrm
            msgs = SC.build_messages(r["instruction"], ck["obs"], menu, menu=not a.no_menu, goal_status=a.goal_status,
                                     oracle=orc if a.goal_status else None)
            out.append({"rec": r, "ck": ck, "acts": acts, "messages": msgs, "oracle": orc,
                        "meta": {"id": r["id"], "ck": ck["step"], "trigger": ck.get("trigger"), "suite": r["suite"], "task": r["task"], "task_key": task_key(r),
                                 "official_success": r.get("official_success", r.get("trunk_success_in_cap")), "legacy": bool(r.get("legacy")),
                                 "source": r.get("_source"), "topped_up": ck.get("topped_up"), "k1": k1_of(r, a.k1),
                                 "imgs": ck.get("imgs"), "prompt_version": SC.PROMPT_VERSION, "goal_status_in_prompt": bool(a.goal_status)}})
    return out, skipped


def sdist(s1, s2):
    """Distance (m) between the world states of two checkpoints; None if they cannot be compared (different scene / gripper state / goal status).
    (The BDDL goal status is used only to decide that two states are the same; this is label side and never in the prompt.)"""
    r1, r2 = s1["rec"], s2["rec"]
    if (r1["suite"], r1["task"]) != (r2["suite"], r2["task"]): return None
    o1, o2 = s1["ck"]["obs"], s2["ck"]["obs"]
    g1 = (s1["oracle"] or {}).get("goal_sat"); g2 = (s2["oracle"] or {}).get("goal_sat")
    if (o1.get("gripper") or {}).get("closed") != (o2.get("gripper") or {}).get("closed") or g1 != g2: return None
    if not o1.get("eef") or not o2.get("eef"): return None
    d = max(abs(x - y) for x, y in zip(o1["eef"], o2["eef"]))
    ob1, ob2 = o1.get("objects") or {}, o2.get("objects") or {}
    if set(ob1) != set(ob2): return None
    for n in ob1: d = max(d, max(abs(x - y) for x, y in zip(ob1[n]["pos"], ob2[n]["pos"])))
    return d


def cross_oracle(acts, arms=None, jmax=None):
    """Cross-estimate of the oracle success rate: half of the repeats (even j) choose the intervention, the other half (odd j) estimate its success rate; then swapped, mean of both.
    jmax: use only repeats j < jmax (K1 version: with jmax=K1=2, j=0 chooses and j=1 estimates, then swapped)."""
    vals = []
    for sel, est in ((0, 1), (1, 0)):
        best = None
        for x in acts:
            if arms is not None and x["arm"] not in arms: continue
            oc = [(o, j) for o, j in x["outcomes"] if jmax is None or j < jmax]
            hs = [o for o, j in oc if j % 2 == sel]; he = [o for o, j in oc if j % 2 == est]
            if not hs or not he: continue
            key = (-(sum(hs) / len(hs)), COST.get(x["arm"], 9), x["text"])
            if best is None or key < best[0]: best = (key, sum(he) / len(he))
        if best is not None: vals.append(best[1])
    return sum(vals) / len(vals) if vals else None


def pregrasp_fill(recs):
    """Sources of the pregrasp candidates and the share filled by rules (only records with cand_meta)."""
    c = collections.Counter(); why = collections.Counter(); n_ck = 0
    for r in recs:
        for ck in r.get("checkpoints", []):
            ms = [m for m in ck.get("cand_meta") or [] if m["arm"] == "pregrasp"]
            if not ck.get("cand_meta"): continue
            n_ck += 1
            for m in ms:
                c[m["cand_source"]] += 1
                if m["cand_source"] == "rule": why[str(m.get("why"))] += 1
    tot = sum(c.values())
    return {"checkpoints": n_ck, "n": tot, "by_source": dict(c), "rule_frac": round(c["rule"] / tot, 4) if tot else None,
            "rule_reason": dict(why), "per_checkpoint": round(tot / n_ck, 3) if n_ck else None}


def informative_pairs(acts, a):
    """Usable pairs of a state, [(chosen, rejected, conf)]: difference >= margin and conf >= min_conf, sorted by difference, then conf (largest first)."""
    out = []
    for i, x in enumerate(acts):
        for y in acts[i + 1:]:
            if x["p"] - y["p"] >= a.margin:
                c = pair_conf(x, y)
                if c >= a.min_conf: out.append((x, y, c))
    out.sort(key=lambda t: (-(t[0]["p"] - t[1]["p"]), -t[2]))
    return out


def replication_state(acts, k1, margin, cnt, dsum):
    """Independent check: choose ordered pairs with difference >= margin from the first round (j<k1) only, then take direction and difference from the additional repeats (j>=k1) only; added to cnt / dsum.
    Different repeats choose and estimate; for interventions with equal true success rates, agree and contradict have the same expectation."""
    for x in acts:
        for y in acts:
            if x is y: continue
            fx, fy, tx, ty = half(x, k1), half(y, k1), half(x, k1, True), half(y, k1, True)
            if not (fx and fy and tx and ty): continue
            fd = sum(fx) / len(fx) - sum(fy) / len(fy)
            if fd < margin: continue
            td = sum(tx) / len(tx) - sum(ty) / len(ty)
            cnt["n"] += 1; cnt["agree" if td > 0 else ("tie" if td == 0 else "contradict")] += 1; dsum[0] += fd; dsum[1] += td


def k1_stats(S, a):
    """K1 version (only branches j < K1) of the success rate per intervention and the oracle per state, also by checkpoint index."""
    arm = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0])); orc = collections.defaultdict(list)
    by_idx = collections.defaultdict(lambda: collections.defaultdict(list)); idx = collections.Counter()
    for s in S:
        k1 = s["meta"]["k1"]; ci = idx[s["meta"]["id"]]; idx[s["meta"]["id"]] += 1   # index of this (processed) checkpoint in its trunk
        A = [dict(x, o1=half(x, k1)) for x in s["acts"]]; A = [x for x in A if x["o1"]]
        for x in A:
            for key in ("ALL", s["meta"]["source"]):
                y = arm[key][x["arm"]]; y[0] += sum(x["o1"]); y[1] += len(x["o1"])
        pc = collections.defaultdict(float)
        for x in A: pc[x["arm"]] = max(pc[x["arm"]], sum(x["o1"]) / len(x["o1"]))
        if "cont" not in pc: continue
        v = {"naive_k1/cont": pc["cont"], "naive_k1/cont+retry": max(pc["cont"], pc.get("retry", 0.0)), "naive_k1/all": max(pc.values())}
        for nm, arms in (("cont", {"cont"}), ("cont+retry", {"cont", "retry"}), ("all", None)):
            c = cross_oracle(s["acts"], arms, jmax=k1)
            if c is not None: v["cross_k1/" + nm] = c
        for k, x in v.items(): orc[k].append(x); by_idx[min(ci, 3)][k].append(x)
    rate = {k: {ar: {"succ": v[0], "n": v[1], "rate": round(v[0] / v[1], 4)} for ar, v in sorted(d.items())} for k, d in sorted(arm.items())}
    avg = lambda d: {k: round(sum(v) / len(v), 4) for k, v in sorted(d.items()) if v}
    return rate, avg(orc), {k: len(v) for k, v in sorted(orc.items())}, {str(i): dict(avg(d), n_states=len(d.get("naive_k1/cont", []))) for i, d in sorted(by_idx.items())}


def truncation_stats(recs, S):
    """States missing because of the early stop."""
    fr = lambda step, cap: min(3, int(4 * step / max(1, cap))); bins = ("0-25%", "25-50%", "50-75%", "75-100%")
    ab = [r for r in recs if r.get("abandoned_after_ck") is not None]
    kept = collections.Counter(bins[fr(s["meta"]["ck"], int(s["rec"].get("cap", 10 ** 9)))] for s in S)
    skip = collections.Counter(bins[fr(st, int(r["cap"]))] for r in ab for st in r.get("abandoned_ck_steps") or [])
    return {"trunks": len(recs), "trunks_abandoned": len(ab), "checkpoints_skipped_by_abandon": sum(len(r.get("abandoned_ck_steps") or []) for r in ab),
            "trunks_abandoned_by_suite": dict(sorted(collections.Counter(r["suite"] for r in ab).items())),
            "trunks_abandoned_official_success": sum(bool(r.get("official_success")) for r in ab),
            "trunks_without_checkpoint": sum(1 for r in recs if not r.get("checkpoints")),
            "kept_state_step_over_cap_hist": {b: kept.get(b, 0) for b in bins}, "skipped_checkpoint_step_over_cap_hist": {b: skip.get(b, 0) for b in bins},
            "note": TRUNC_NOTE}


def split_table(recs, S, W, sp_of, hold):
    """Size of each split and coverage of the perturbation cells."""
    T = {}
    for sp in ("train", "val", "test_unseen"):
        rs = [r for r in recs if sp_of[r["id"]] == sp]; ss = [s for s in S if s["split"] == sp]
        cells = collections.Counter(s["meta"]["suite"] for s in ss if s.get("informative"))
        T[sp] = {"tasks": len({task_key(r) for r in rs}), "trunks": len(rs), "states": len(ss), "informative_states": sum(1 for s in ss if s.get("informative")),
                 "informative_untied": sum(1 for s in ss if s.get("informative") and s.get("untied")),
                 "pairs": len(W.get("pairs_" + sp, [])), "flip_pairs": sum(1 for x in W.get("pairs_" + sp, []) if x["flip"]),
                 "groups": len(W.get("groups_" + sp, [])), "sft": len(W.get("sft_" + sp, [])),
                 "cells_with_informative": len(cells), "informative_by_cell": dict(sorted(cells.items())),
                 "trunks_by_cell": dict(sorted(collections.Counter(r["suite"] for r in rs).items()))}
    leak = sorted({x["meta"]["task_key"] for k, v in W.items() if k.endswith(("_train", "_val")) for x in (v if not k.startswith("flips_") else [y["a"] for y in v] + [y["b"] for y in v])} & set(hold))
    return T, {"holdout_tasks_in_train_or_val_outputs": leak, "ok": not leak}


def print_split_table(T, cells, hold, f=sys.stdout):
    print("==== split table   held-out tasks: %s" % ",".join(sorted(hold)), file=f)
    print("%-12s %5s %6s %6s %8s %7s %6s %5s %7s" % ("split", "tasks", "trunks", "states", "informat", "untied", "pairs", "flips", "cells"), file=f)
    for sp, t in T.items():
        print("%-12s %5d %6d %6d %8d %7d %6d %5d %4d/%d" % (sp, t["tasks"], t["trunks"], t["states"], t["informative_states"], t["informative_untied"],
                                                              t["pairs"], t["flip_pairs"], t["cells_with_informative"], len(cells)), file=f)
    print("informative states / trunks per cell (train | val | test_unseen):", file=f)
    for c in cells:
        print("  %-24s " % c + " | ".join("%3d /%3d" % (T[sp]["informative_by_cell"].get(c, 0), T[sp]["trunks_by_cell"].get(c, 0)) for sp in T), file=f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", nargs="*", default=[]); ap.add_argument("--legacy", nargs="*", default=[]); ap.add_argument("--out", required=True)
    ap.add_argument("--label", choices=["cap", "ext"], default="cap"); ap.add_argument("--margin", type=float, default=0.5)
    ap.add_argument("--min-conf", type=float, default=0.85, help="lowest confidence P(theta_chosen > theta_rejected) of a pair (Beta(1,1) priors); 0 = no filter")
    ap.add_argument("--pair-weight", choices=["conf", "diff"], default="conf", help="conf: difference x (2 conf - 1) (default); diff: difference only")
    ap.add_argument("--k1", type=int, default=2, help="the K1 numbers use the first K1 repeats of each intervention (cfg.k1 of the record has priority)")
    ap.add_argument("--flip-margin", type=float, default=0.75); ap.add_argument("--flip-min-n", type=int, default=4)
    ap.add_argument("--max-pairs-per-state", type=int, default=6); ap.add_argument("--flip-dist", type=float, default=0.03)
    ap.add_argument("--holdout-frac", type=float, default=0.2); ap.add_argument("--holdout", default="", help="explicit held-out tasks, e.g. goal:3,10:7 (overrides --holdout-frac)")
    ap.add_argument("--holdout-mode", choices=["stratified", "hash"], default="stratified", help="stratified: holdout-frac of the tasks in every base suite (default); hash: over all tasks")
    ap.add_argument("--val-frac", type=float, default=0.2); ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--val-mode", choices=["stratified", "hash"], default="stratified", help="stratified: val trunks are taken inside every perturbation cell (default); hash: over all trunks")
    ap.add_argument("--no-menu", action="store_true"); ap.add_argument("--sft-all-success", action="store_true")
    ap.add_argument("--goal-status", action="store_true", help="add the BDDL goal status to the prompt (ablation; off by default)")
    ap.add_argument("--no-goal-status", action="store_true", help="(old switch, now the default; kept for compatibility)")
    ap.add_argument("--min-step", type=int, default=0, help="drop checkpoints before this step (default 0 = keep all; 1 = drop checkpoints at step 0)")
    ap.add_argument("--min-left", type=int, default=0, help="drop checkpoints fewer than this many steps before the limit (default 0 = keep all; branch collection uses 80)")
    ap.add_argument("--exclude-cand-source", default="", help="drop the branches of these candidate sources and remove the candidates from the menu, e.g. bddl_oracle,bddl_oracle(v1)")
    a = ap.parse_args()
    if a.goal_status and a.no_goal_status: raise SystemExit("--goal-status and --no-goal-status exclude each other")
    recs = load(a)
    if not recs: raise SystemExit("no usable branch records")
    keys = sorted({task_key(r) for r in recs})
    hold = set(a.holdout.split(",")) if a.holdout else pick_holdout(keys, a.holdout_frac, a.split_seed, a.holdout_mode)
    S, skipped = states(recs, a)
    for s in S:   # informative = at least one usable pair (difference >= margin and conf >= min_conf)
        s["ipairs"] = informative_pairs(s["acts"], a); s["informative"] = bool(s["ipairs"])
        s["untied"] = sum(1 for x in s["acts"] if x["p"] == s["acts"][0]["p"]) == 1
    sp_of = assign_splits(recs, hold, {s["meta"]["id"] for s in S if s["informative"]}, a)
    for s in S: s["split"] = sp_of[s["meta"]["id"]]
    os.makedirs(a.out, exist_ok=True)
    W = collections.defaultdict(list)
    st = collections.Counter(); best_arm = collections.Counter(); orc = collections.defaultdict(list); csrc = collections.Counter()
    conf_hist = collections.Counter(); nmix = collections.Counter(); repl = collections.Counter(); repl_d = [0.0, 0.0]
    rep2 = collections.Counter(); rep2_d = [0.0, 0.0]   # independent check: the first round (j<K1) gives the direction, the additional repeats (j>=K1) test it
    for s in S:
        acts = s["acts"]; sp = s["split"]; base = {"messages": s["messages"], "meta": dict(s["meta"], split=sp)}
        for x in acts: csrc[str(x["cand_source"])] += 1
        pc = {x["arm"]: max(y["p"] for y in acts if y["arm"] == x["arm"]) for x in acts}
        orc["naive/cont"].append(pc.get("cont", 0.0)); orc["naive/cont+retry"].append(max(pc.get("cont", 0.0), pc.get("retry", 0.0))); orc["naive/all"].append(acts[0]["p"])
        for nm, arms in (("cont", {"cont"}), ("cont+retry", {"cont", "retry"}), ("all", None)):
            v = cross_oracle(acts, arms)
            if v is not None: orc["cross/" + nm].append(v)
        st["states_" + sp] += 1
        if s["meta"].get("topped_up"): replication_state(acts, s["meta"]["k1"], a.margin, rep2, rep2_d)
        spread = acts[0]["p"] - acts[-1]["p"]; untied = s["untied"]
        if spread >= a.margin and not s["informative"]: st["spread_but_low_conf_" + sp] += 1   # the only differences have low confidence (one outcome): not informative
        nlow = sum(1 for i, x in enumerate(acts) for y in acts[i + 1:] if x["p"] - y["p"] >= a.margin) - len(s["ipairs"]); st["pairs_dropped_low_conf_" + sp] += nlow
        if s["informative"]:
            st["informative_" + sp] += 1; best_arm[acts[0]["arm"]] += 1; st["informative_untied_" + sp] += int(untied)
            pairs = s["ipairs"]; k1 = s["meta"]["k1"]

            def mk(x, y, c):
                d = dict(base, chosen=x["text"], rejected=y["text"], weight=round(pair_weight(x, y, c, a.pair_weight), 3), weight_diff=round(x["p"] - y["p"], 3),
                         conf=round(c, 4), flip=False, p_chosen=x["p"], p_rejected=y["p"], n_chosen=x["n"], n_rejected=y["n"],
                         src_chosen=x["cand_source"], src_rejected=y["cand_source"])
                tx, ty = half(x, k1, True), half(y, k1, True)   # direction from the additional repeats (j >= K1) only
                if tx and ty and s["meta"].get("topped_up"):
                    dd = sum(tx) / len(tx) - sum(ty) / len(ty); d["top_half_diff"] = round(dd, 3)
                return d
            for x, y, c in pairs:   # statistics of confidence / mixed n / replication over all usable pairs, before the limit per state
                conf_hist["%.2f-%.2f" % (math.floor(c * 20) / 20, math.floor(c * 20) / 20 + 0.05) if c < 1 else "1.00"] += 1
                nmix["n%d_vs_n%d" % (x["n"], y["n"])] += 1
                tx, ty = half(x, k1, True), half(y, k1, True)
                if tx and ty and s["meta"].get("topped_up"):
                    dd = sum(tx) / len(tx) - sum(ty) / len(ty)
                    repl["n"] += 1; repl["agree" if dd > 0 else ("tie" if dd == 0 else "contradict")] += 1; repl_d[0] += x["p"] - y["p"]; repl_d[1] += dd
            for x, y, c in pairs[:a.max_pairs_per_state]: W["pairs_" + sp].append(mk(x, y, c))
            st["pairs_cut_by_cap_" + sp] += max(0, len(pairs) - a.max_pairs_per_state)
            # keep the pairs cut by --max-pairs-per-state for now: those in a decision flip are added back below
            s["cut_pairs"] = {(x["text"], y["text"]): mk(x, y, c) for x, y, c in pairs[a.max_pairs_per_state:]}
            W["groups_" + sp].append(dict(base, untied=untied, actions=[{k: x[k] for k in ("text", "arm", "p", "n", "gf", "cand_source")} for x in acts]))
            W["sft_" + sp].append(dict(base, target=acts[0]["text"], p_target=acts[0]["p"], n_target=acts[0]["n"]))
        elif a.sft_all_success and acts[-1]["p"] == 1.0:
            W["sft_" + sp].append(dict(base, target=SC.action_text({"action": "continue"}), p_target=1.0)); st["all_success_" + sp] += 1
        else:
            st["uninformative_" + sp] += 1
    # decision flips (stricter: margin >= flip_margin, and all four success rates have at least flip_min_n repeats)
    by_task = collections.defaultdict(list)
    for i, s in enumerate(S): by_task[(s["rec"]["suite"], s["rec"]["task"])].append(i)
    flips = []; flip_rej = collections.Counter()
    for idx in by_task.values():
        for ii, i in enumerate(idx):
            for j in idx[ii + 1:]:
                s1, s2 = S[i], S[j]
                # every filter is counted (rejected_candidates), so that zero flips can be explained
                if s1["split"] != s2["split"]: flip_rej["split_differs"] += 1; continue
                d = sdist(s1, s2)
                if d is None: flip_rej["incomparable(gripper/goal_sat/objects)"] += 1; continue
                if d > a.flip_dist: flip_rej["dist>flip_dist"] += 1; continue
                A1 = {x["text"]: x for x in s1["acts"]}; A2 = {x["text"]: x for x in s2["acts"]}
                b1, b2 = s1["acts"][0]["text"], s2["acts"][0]["text"]
                if b1 == b2: flip_rej["near_same_best(consistent)"] += 1; continue
                if b2 not in A1 or b1 not in A2: flip_rej["best_text_not_in_other_state"] += 1; continue
                if not (A1[b1]["p"] - A1[b2]["p"] >= a.margin and A2[b2]["p"] - A2[b1]["p"] >= a.margin): flip_rej["margin<margin"] += 1; continue
                if not (A1[b1]["p"] - A1[b2]["p"] >= a.flip_margin and A2[b2]["p"] - A2[b1]["p"] >= a.flip_margin): flip_rej["margin<flip_margin"] += 1; continue
                if min(A1[b1]["n"], A1[b2]["n"], A2[b1]["n"], A2[b2]["n"]) < a.flip_min_n: flip_rej["n<flip_min_n"] += 1; continue
                flips.append((i, j, d, b1, b2))
    fl_keys = set()
    for i, j, d, b1, b2 in flips:
        s1, s2 = S[i], S[j]; sp = s1["split"]; s1["in_flip"] = s2["in_flip"] = True
        fl_keys |= {(s1["meta"]["id"], s1["meta"]["ck"], b1, b2), (s2["meta"]["id"], s2["meta"]["ck"], b2, b1)}
        for sx, bx, by_ in ((s1, b1, b2), (s2, b2, b1)):   # add a flip pair back if the limit per state removed it (once)
            x = (sx.get("cut_pairs") or {}).pop((bx, by_), None)
            if x is not None: W["pairs_" + sp].append(x); st["flip_pairs_added_beyond_cap_" + sp] += 1
        W["flips_" + sp].append({"dist_m": round(d, 4), "a": {"messages": s1["messages"], "meta": s1["meta"], "best": b1, "other": b2},
                                 "b": {"messages": s2["messages"], "meta": s2["meta"], "best": b2, "other": b1}})
    for k in list(W):
        if k.startswith("pairs_"):
            for x in W[k]:
                if (x["meta"]["id"], x["meta"]["ck"], x["chosen"], x["rejected"]) in fl_keys: x["flip"] = True; st["flip_pairs_" + k[6:]] += 1
    # counts per source
    BS = collections.defaultdict(collections.Counter)
    for r in recs:
        c = BS[r["_source"]]; c["records"] += 1; c["checkpoints"] += len(r.get("checkpoints", []))
        c["branches"] += sum(1 for b in r["branches"] if not b.get("skipped"))
        c["checkpoints_topped_up"] += sum(1 for ck in r.get("checkpoints", []) if ck.get("topped_up"))
        c["trunks_abandoned"] += int(r.get("abandoned_after_ck") is not None)
        c["checkpoints_skipped_by_abandon"] += len(r.get("abandoned_ck_steps") or [])
        c["checkpoints_step0"] += sum(1 for ck in r.get("checkpoints", []) if ck["step"] == 0)
    for s in S:
        c = BS[s["meta"]["source"]]
        c["states"] += 1; c["informative_states"] += int(s["informative"]); c["states_in_flips"] += int(bool(s.get("in_flip")))
        c["states_all_fail"] += int(s["acts"][0]["p"] == 0.0); c["states_all_success"] += int(s["acts"][-1]["p"] == 1.0)
    for k in W:
        if k.startswith("pairs_"):
            for x in W[k]: BS[x["meta"]["source"]]["pairs"] += 1; BS[x["meta"]["source"]]["flip_pairs"] += int(x["flip"])
    # success rate per intervention type: sum of successes / repeats (label as in --label), in total and per source. All branches, so biased for adaptive data (see estimator_note)
    arm_rate = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0]))
    for s in S:
        for x in s["acts"]:
            for key in ("ALL", s["meta"]["source"]):
                y = arm_rate[key][x["arm"]]; y[0] += sum(o for o, _ in x["outcomes"]); y[1] += x["n"]
    arm_rate = {k: {arm: {"succ": v[0], "n": v[1], "rate": round(v[0] / v[1], 4)} for arm, v in sorted(d.items())} for k, d in sorted(arm_rate.items())}
    arm_k1, orc_k1, orc_k1_n, k1_idx = k1_stats(S, a)
    T, leak = split_table(recs, S, W, sp_of, hold); cells = sorted({r["suite"] for r in recs})
    if not leak["ok"]: raise SystemExit("LEAK: held-out tasks in the train / val output: %s" % leak["holdout_tasks_in_train_or_val_outputs"])
    for k, v in W.items():
        with open(os.path.join(a.out, k + ".jsonl"), "w") as f:
            for x in v: f.write(json.dumps(x, ensure_ascii=False) + "\n")
    for sp in ("train", "val", "test_unseen"):   # also write empty files for splits without samples (later steps read them by name)
        for kind in ("pairs", "groups", "sft"):
            p_ = os.path.join(a.out, "%s_%s.jsonl" % (kind, sp))
            if not os.path.exists(p_): open(p_, "w").close()
    stats = {"records": len(recs), "legacy_records": sum(bool(r.get("legacy")) for r in recs), "states": len(S), "label": a.label, "margin": a.margin,
             "pair_rule": {"margin": a.margin, "min_conf": a.min_conf, "pair_weight": a.pair_weight,
                           "conf": "P(theta_chosen > theta_rejected | data), independent Beta(1,1) priors; weight = diff * (2*conf-1) when pair_weight=conf",
                           "examples": {"4/4_vs_0/4": round(beta_gt(4, 4, 0, 4), 4), "2/2_vs_0/2": round(beta_gt(2, 2, 0, 2), 4), "2/4_vs_0/4": round(beta_gt(2, 4, 0, 4), 4),
                                        "3/4_vs_1/4": round(beta_gt(3, 4, 1, 4), 4), "2/2_vs_2/4": round(beta_gt(2, 2, 2, 4), 4), "1/2_vs_0/4": round(beta_gt(1, 2, 0, 4), 4),
                                        "1/2_vs_0/2": round(beta_gt(1, 2, 0, 2), 4), "2/2_vs_1/2": round(beta_gt(2, 2, 1, 2), 4), "4/4_vs_1/2": round(beta_gt(4, 4, 1, 2), 4)}},
             "pair_conf_hist": dict(sorted(conf_hist.items())), "pair_n_mix": dict(sorted(nmix.items())),
             "pair_replication": {"n_pairs": rep2["n"], "agree": rep2["agree"], "tie": rep2["tie"], "contradict": rep2["contradict"],
                                  "mean_diff_first_round": round(rep2_d[0] / rep2["n"], 4) if rep2["n"] else None,
                                  "mean_diff_top_half": round(rep2_d[1] / rep2["n"], 4) if rep2["n"] else None,
                                  "note": "Independent check: in states with additional repeats, pairs with difference >= margin are chosen from the first round (j<K1) only (ordered, including pairs that are not used for training), "
                                          "and direction and difference are taken from the additional repeats (j>=K1) only. Different repeats choose and estimate, so agree / contradict is an unbiased check whether first-round differences replicate; "
                                          "the drop from mean_diff_first_round to mean_diff_top_half is the winner's curse of the first round. Covers only interventions with additional repeats (cont / retry / first candidate of each type)."},
             "pair_replication_selected_pairs": {"n_pairs_with_top_half": repl["n"], "agree": repl["agree"], "tie": repl["tie"], "contradict": repl["contradict"],
                                  "mean_diff_all_branches": round(repl_d[0] / repl["n"], 4) if repl["n"] else None,
                                  "mean_diff_top_half_only": round(repl_d[1] / repl["n"], 4) if repl["n"] else None,
                                  "note": "Not an unbiased check: the usable training pairs were chosen from all branches, including the additional repeats, "
                                          "so the additional repeats are not independent here; with margin 0.5 and conf 0.85, pairs with n=4 on both sides cannot reverse on the additional repeats. See pair_replication."},
             "flip_rule": {"flip_margin": a.flip_margin, "flip_min_n": a.flip_min_n, "flip_dist_m": a.flip_dist, "rejected_candidates": dict(flip_rej)},
             "goal_status_in_prompt": bool(a.goal_status), "privileged_state_in_prompt": SC.PRIVILEGED_STATE,
             "task_keys": keys, "holdout_tasks": sorted(hold), "holdout_mode": "explicit" if a.holdout else a.holdout_mode, "val_mode": a.val_mode,
             "split_table": T, "leak_check": leak, "cells": cells,
             "counts": dict(st), "files": {k: len(v) for k, v in sorted(W.items())},
             "best_arm_on_informative_states": dict(best_arm), "cand_source_counts": dict(csrc), "excluded_branches_by_source": dict(skipped),
             "menu_candidates_removed_by_exclude": a.menu_removed, "skipped_branches": dict(a.skipped_branches),
             "pregrasp_candidates": pregrasp_fill(recs),
             "by_source": {k: dict(v) for k, v in sorted(BS.items())}, "duplicate_ids_dropped": a.duplicate_ids_dropped,
             "checkpoints_filtered": dict(a.ck_filtered), "arm_success_rate": arm_rate, "arm_success_rate_k1": arm_k1,
             "flips": len(flips),
             "oracle_success_per_state": {k: round(sum(v) / len(v), 4) for k, v in sorted(orc.items()) if v},
             "oracle_n_states": {k: len(v) for k, v in sorted(orc.items())},
             "oracle_success_per_state_k1": orc_k1, "oracle_n_states_k1": orc_k1_n, "k1_by_ck_index": k1_idx,
             "unbiased_estimator": "k1 (arm_success_rate_k1 / oracle_success_per_state_k1)", "estimator_note": ESTIMATOR_NOTE,
             "truncation": truncation_stats(recs, S),
             "oracle_note": ORACLE_NOTE,
             "args": {k: v for k, v in vars(a).items() if k not in ("skipped_branches", "ck_filtered")}}
    json.dump(stats, open(os.path.join(a.out, "stats.json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: stats[k] for k in ("records", "legacy_records", "states", "holdout_tasks", "counts", "files", "best_arm_on_informative_states",
                                            "cand_source_counts", "excluded_branches_by_source", "menu_candidates_removed_by_exclude", "skipped_branches",
                                            "pregrasp_candidates", "by_source", "duplicate_ids_dropped", "checkpoints_filtered", "arm_success_rate", "arm_success_rate_k1",
                                            "flips", "flip_rule", "pair_rule", "pair_n_mix", "pair_replication", "pair_replication_selected_pairs", "oracle_success_per_state", "oracle_n_states",
                                            "oracle_success_per_state_k1", "oracle_n_states_k1", "k1_by_ck_index", "truncation")}, ensure_ascii=False, indent=1))
    print_split_table(T, cells, hold)
    fmt = lambda d: "  ".join("%s %d/%d=%.3f" % (k, v["succ"], v["n"], v["rate"]) for k, v in d.items())
    print("==== two versions of the rates (K1 is the unbiased one)")
    print("success rate per intervention  K1 (j<K1):", fmt(arm_k1.get("ALL", {})))
    print("success rate per intervention  all branches (biased):", fmt(arm_rate.get("ALL", {})))
    print("mean per state                 K1:", json.dumps(orc_k1), " states", orc_k1_n.get("naive_k1/cont"))
    print("mean per state                 all branches (biased):", json.dumps(stats["oracle_success_per_state"]))
    tr = stats["truncation"]
    print("==== early stop: trunks %d, abandoned %d, skipped checkpoints %d, trunks without checkpoint %d" % (tr["trunks"], tr["trunks_abandoned"], tr["checkpoints_skipped_by_abandon"], tr["trunks_without_checkpoint"]))
    print("BUILD_PAIRS_OK", a.out)


if __name__ == "__main__":
    main()
