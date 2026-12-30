"""Data (CPU).  mk_obj.py p1 | p2count | p2      (P2_RELAX=1 with p2count / p2: two more donor steps, NOT in the plan, see donors())
Each line of P0's files ($INTERJECT_RUNS/transfer/data/f*/) is copied byte for byte with one insertion: the Holding line and the Objects block that sup_common.state_text prints from the
record's obs, directly after the "Gripper is ..." line, which is where state_text prints them (the menu follows).  P1: the state's own obs.
P2: the block of a donor state: same file, same suite (perturbation included) and task, same trigger, another trunk, same set of displayed names; smallest sha256(id|ck|donor id|donor ck).
No donor with this trigger -> any trigger (counted); none at all -> stop.  The donor's block is taken whole, so left / right names agree with the donor's own positions.
Checks after writing: removing the insertion gives P0's bytes back; parsed rows differ in the user text only; same order and number."""
import collections, glob, hashlib, json, os, re, shutil, sys
import obj_common as O
import sup_common as SC, strict_lp_vpg as S
C = O.C; MENU = "\nCandidate decisions (you may also write your own instruction):"; esc = lambda s: json.dumps(s, ensure_ascii=False)[1:-1]
key = lambda x: (x["meta"]["id"], int(x["meta"]["ck"]))


def p0():
    F = C.folds(); R = {}
    for f in C.FOLDS:
        C.check_fold(f)
        for n in O.FILES: R[f, n] = [(l, json.loads(l)) for l in open(C.H + "/data/f%d/%s.jsonl" % (f, n))]
    return R


def blocks(R):
    """state -> (block text, displayed names).  Records of other trunks (held-out tasks included) are not parsed."""
    need = {key(x): x for v in R.values() for _, x in v}; ids = {k[0] for k in need}; obs = {}
    for g in sorted(glob.glob(C.GEN)):
        for l in open(g):
            if re.search(r'"id": "([^"]+)"', l)[1] not in ids: continue
            r = json.loads(l); C.base_task(r); assert r["id"] in ids
            for c in r["checkpoints"]:
                k = (r["id"], int(c["step"])); assert k not in obs; obs[k] = c["obs"]
    miss = sorted(k for k in need if not (obs.get(k) or {}).get("objects")); print("states", len(need), "without obs.objects", len(miss))
    if miss: raise SystemExit("states without objects must be removed from all versions first (PROTOCOL.md): %s" % miss[:5])
    B = {}
    for k, x in need.items():
        L = SC.state_text(obs[k]).split("\n"); h = [l for l in L if l.startswith(("Progress:", "Gripper moved", "Gripper is"))]; b = [l for l in L if l.startswith("Holding:")] + L[L.index(O.HEADER):]
        if h + b != L or len(h) != 3 or len(b) != 2 + len(obs[k]["objects"]): raise SystemExit("unexpected state text of %s" % (k,))
        u = x["messages"][-1]["content"]
        if "\n" + "\n".join(h) + MENU not in u or "Holding:" in u or "Objects" in u: raise SystemExit("P0 prompt does not fit its record: %s" % (k,))
        names = sorted(l[4:].split(": offset")[0] for l in b[2:]); assert len(set(names)) == len(names)
        B[k] = ("\n".join(b), tuple(names))
    return B


def donors(rows, B, more):
    """Donor steps, the first that has a candidate: 1 same file, suite, task and trigger; 2 same file, suite and task.  These two are the plan.
    Proposed amendment (P2_RELAX=1): 3 the other training / validation files of the fold (more), same suite and task; 4 the same with any perturbation of the task."""
    U = {key(x): x["meta"] for _, x in rows}; V = {key(x): x["meta"] for _, x in more}; D = {}; n = collections.Counter()
    for k, m in U.items():
        fit = lambda P, t: [d for d, q in P.items() if d[0] != k[0] and B[d][1] == B[k][1] and t(q)]; same = lambda q: q["suite"] == m["suite"] and q["task"] == m["task"]
        steps = [(U, lambda q: same(q) and q["trigger"] == m["trigger"]), (U, same)] + ([(V, same), ({**V, **U}, lambda q: q["task_key"] == m["task_key"])] if V else []); n["states"] += 1
        for i, (P, t) in enumerate(steps, 1):
            c = fit(P, t)
            if c: break
        if not c: n["NO DONOR"] += 1; continue
        n["step %d" % i] += 1; d = D[k] = min(c, key=lambda d: hashlib.sha256(("%s|%d|%s|%d" % (k + d)).encode()).hexdigest()); n["same block text as own"] += B[d][0] == B[k][0]
    return D, dict(n)


def build(ver, write):
    R = p0(); B = blocks(R); d = O.root(ver); info = {}
    if write:
        if os.path.exists(O.OBJ + "/FROZEN.txt") and ver == "p1": raise SystemExit("FROZEN.txt exists: the data are frozen")
        os.makedirs(d + "/data", exist_ok=True); shutil.copy(C.CODE + "/folds.json", d); shutil.copy(C.H + "/data/base_rate.json", d + "/data/")
    for (f, n), rows in R.items():
        more = [y for q in ("pairs_train", "states_val") for y in R[f, q]] if os.environ.get("P2_RELAX") == "1" and n != "states_out" else []
        D, c = donors(rows, B, more) if ver == "p2" else (None, dict(states=len({key(x) for _, x in rows})))
        info["f%d/%s" % (f, n)] = c = dict(c, rows=len(rows)); print(f, n, c)
        if not write: continue
        if c.get("NO DONOR"): raise SystemExit("states without donor: decide the donor rule first (PROTOCOL.md)")
        out = []
        for l, x in rows:
            b = "\n" + B[D[key(x)] if D else key(x)][0]; m = esc(MENU)
            if l.count(m) != 1: raise SystemExit("menu header not found once")
            y = l.replace(m, esc(b) + m)
            z = json.loads(y); u = z["messages"][-1]; assert u["content"].count(b) == 1; u["content"] = u["content"].replace(b, "")
            assert y.replace(esc(b), "") == l and z == x      # the only difference is the added text
            S.validate(json.loads(y)["messages"]); out.append(y)
        os.makedirs(d + "/data/f%d" % f, exist_ok=True); open(d + "/data/f%d/%s.jsonl" % (f, n), "w").write("".join(out))
    if not write: return
    for (f, n), rows in R.items():      # once more from disk: same order; images, menu, actions, labels, weights, meta equal
        W = C.read(d + "/data/f%d/%s.jsonl" % (f, n)); assert len(W) == len(rows)
        for w, (_, x) in zip(W, rows):
            assert {k: v for k, v in w.items() if k != "messages"} == {k: v for k, v in x.items() if k != "messages"} and w["messages"][0] == x["messages"][0]
            a, b = w["messages"][1]["content"].split("\n"), x["messages"][1]["content"].split("\n"); assert [l for l in a if not any(r.match(l) for r in O.OBJ_LINES)] == b and len(w["messages"]) == 2
    C.H = d; [C.check_fold(f) for f in C.FOLDS]; json.dump(info, open(d + "/data/info.json", "w"), indent=1); print("MK_OBJ_OK", ver, "coordinate states of the test", sum(O.has_coord(x) for f in C.FOLDS for _, x in R[f, "states_out"]))
    if ver == "p1":
        for k in ((2, 0), (3, 200), (5, 400)): print("\n===== example fold %d row %d\n" % k + C.read(d + "/data/f%d/states_out.jsonl" % k[0])[k[1]]["messages"][1]["content"])


if __name__ == "__main__":
    O.allow_object_lines(); a = sys.argv[1]; build(a[:2], a != "p2count")
