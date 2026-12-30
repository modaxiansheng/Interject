"""Refusal check of the branch data.   python3 -I gate.py        exit 0 and manifest.json only if ALL of:
 1. every one of the 160 units is done in exactly one collection root, and its rows are read from that folder only;
 2. every line parses; ids, tasks, configs and seeds are those of the unit's jobs; no held-out task; no job with two good rows; an error row that the generator redid with a good row is counted;
    a job WITHOUT a good row (no row, or only error rows) = "not run", accepted only where both quotas of the unit are full: from then on the generator skips every job, so an earlier error is never redone.
    Refused all the same: an error row that holds the outcome of a finished trunk (trunk_success), because dropping it would drop a known outcome from the base rate.  Ids are stored in the manifest;
 3. every branched trunk has its checkpoints, three images per checkpoint that exist, and repeats 0 and 1 of every action;
 4. one generator identity (code, prompt version, proposer, configuration without port numbers), at most one render_guard identity;
 5. no source file changed in the last 5 minutes.
The manifest holds the folder of every unit and the sha256 of every record file, done marker and referenced image; build.py and run.sh compare with it.  Prints counts and ids, never an outcome.
Use RT_GEN_EXTRA only when some complete units were regenerated in a second folder.
The manifest is never replaced. Later steps validate its checksums before using it.
"""

import argparse, collections, json, os, re, sys, time

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rules as U  # noqa: E402

PORTS = {"cand_port", "policy_port", "loc_port"}
strip = (
    lambda x: {k: strip(v) for k, v in x.items() if k not in PORTS} if isinstance(x, dict) else x
)


def unit(root, u, jobs, hold):
    """-> problems, counts, images, identities, render guards, jobs not run whose only rows are error rows"""
    bad = []
    n = collections.Counter()
    im = set()
    idn = set()
    grd = set()
    lost = []
    J = {j["id"]: j for j in jobs}
    try:
        mk = json.load(open("%s/done/%d.json" % (root, u)))
        R = U.parse("%s/out_%d.jsonl" % (root, u))
    except (OSError, ValueError) as e:
        return ["unit %d: %s" % (u, e)], n, im, idn, grd, lost
    if mk.get("unit") != u:
        bad.append("done marker of another unit")
    good = collections.Counter(r["id"] for r in R if "error" not in r)
    err = {r["id"] for r in R if "error" in r}
    n["rows"] = len(R)
    n["error_rows_redone"] = sum("error" in r and r["id"] in good for r in R)
    lost = sorted((err - set(good)) & set(J))
    n["jobs_not_run_only_error_rows"] = len(lost)
    if max(good.values(), default=0) > 1:
        bad.append("jobs with two good rows: %s" % [i for i, k in good.items() if k > 1])
    for r in R:
        j = J.get(r["id"])
        if j is None or (r.get("task"), r.get("config"), str(r.get("seed"))) != (
            j["task"],
            j["config"],
            j["seed"],
        ):
            bad.append("row of another unit: %s" % r["id"])
            continue
        if r["task"] in hold:
            bad.append("held-out task: %s" % r["id"])
        idn.add(
            json.dumps(
                [
                    r.get("code_sha"),
                    r.get("base_vpg_sha"),
                    r.get("prompt_version"),
                    strip(r.get("proposer") or {}),
                    strip(r.get("cfg") or {}),
                ],
                sort_keys=True,
            )
        )
        if r.get("render_guard") is not None:
            grd.add(json.dumps(r["render_guard"], sort_keys=True))
            n["rows_with_render_guard"] += 1
        if "error" in r:
            continue
        if r.get("skipped"):
            n["jobs_without_trunk"] += 1
            continue
        n["trunks"] += 1
        if not (
            isinstance(r.get("trunk_success"), bool)
            and isinstance(r.get("n_ck_candidates"), int)
            and isinstance(r.get("branched"), bool)
        ):
            bad.append("incomplete trunk %s" % r["id"])
            continue
        n["trunks_never_at_a_checkpoint"] += r["n_ck_candidates"] == 0
        if not r["branched"]:
            n["trunks_thinned"] += r["n_ck_candidates"] > 0
            if (
                r.get("not_branched_why") not in ("quota_full", "no_checkpoint")
                or (r["n_ck_candidates"] > 0)
                and r["not_branched_why"] != "quota_full"
            ):
                bad.append("not branched for an unknown reason: %s" % r["id"])
            continue
        ck = r.get("checkpoints") or []
        n["trunks_branched"] += 1
        n["checkpoints"] += len(ck)
        n["trunks_with_unmatched_replay"] += r.get("state_match_all") is not True
        if not ck or len(ck) != r.get("n_ck"):
            bad.append("checkpoints missing: %s" % r["id"])
        rep = collections.defaultdict(set)
        for b in r.get("branches") or []:
            if b.get("skipped"):
                continue
            if not isinstance(b.get("success_in_cap"), bool):
                bad.append("branch without outcome: %s" % r["id"])
            if b["j"] in rep[b["ck"], b["arm"], b.get("cand")]:
                bad.append("repeat stored twice: %s" % r["id"])
            rep[b["ck"], b["arm"], b.get("cand")].add(b["j"])
        for c in ck:
            want = [("cont", None), ("retry", None)] + [
                (a, x)
                for a in ("rephrase", "subgoal", "vpregrasp")
                for x in (c.get("cands") or {}).get(a) or []
            ]
            if any(not {0, 1} <= rep.get((c["step"], a, x), set()) for a, x in want):
                bad.append("repeats 0 and 1 missing: %s ck %s" % (r["id"], c["step"]))
            p = {k: U.image(v, root) for k, v in (c.get("imgs") or {}).items()}
            if set(p) != set(U.CAMS) or not all(p.values()):
                bad.append("image missing: %s ck %s" % (r["id"], c["step"]))
            im |= {x for x in p.values() if x}
        if {k[0] for k in rep} - {c["step"] for c in ck}:
            bad.append("branch without checkpoint: %s" % r["id"])
    G = [r for r in R if "error" not in r and r.get("branched")]
    nr = set(J) - set(good) - set(lost)
    n["jobs_not_run_no_row"] = len(nr)
    full = (
        bool(G)
        and sum(not r["trunk_success"] for r in G) >= G[0]["cfg"]["fail_quota"]
        and sum(r["trunk_success"] for r in G) >= G[0]["cfg"]["succ_quota"]
    )
    ran = sorted({r["id"] for r in R if "error" in r and "trunk_success" in r} & set(lost))
    if nr and not full:
        bad.append("jobs without a row although a quota was open: %d" % len(nr))
    for ok, q in (
        (True, "succ_quota"),
        (False, "fail_quota"),
    ):  # the generator counts a trunk before its branches run: after an error its unit can hold thinned trunks although the quota is not filled.  Accepted (amendment 1 covers it), listed without the outcome
        if any(
            "error" not in r
            and not r.get("skipped")
            and r["trunk_success"] == ok
            and not r["branched"]
            and r["n_ck_candidates"] > 0
            for r in R
        ) and sum(r["trunk_success"] == ok for r in G) < (G[0]["cfg"][q] if G else 1):
            n["thinned_below_quota_in_unit_%d" % u] += 1
    if lost and not full:
        bad.append("error rows never redone although a quota was open: %s" % lost)
    if ran and full:
        bad.append("only error rows, but the trunk was finished: %s" % ran)
    return ["unit %d: %s" % (u, b) for b in dict.fromkeys(bad)], n, im, idn, grd, lost


def scan(src, say=print):
    """-> list of problems, manifest"""
    F, hold = U.split()
    W = U.units()
    place = collections.defaultdict(list)
    bad = []
    n = collections.Counter()
    im = set()
    idn = set()
    grd = set()
    left = []
    lost = {}
    for k, d in src.items():
        if open(d + "/jobs.csv", encoding="utf-8").read() != open(U.JOBS, encoding="utf-8").read():
            bad.append("%s: another job table" % k)
        for f in sorted(os.listdir(d + "/done")):
            if not re.fullmatch(r"\d+\.json", f) or int(f[:-5]) not in W:
                bad.append("%s: unknown done marker %s" % (k, f))
                continue
            place[int(f[:-5])].append(k)
        say("GATE folder %s: %d units done" % (k, sum(k in v for v in place.values())))
    none = sorted(set(W) - set(place))
    both = sorted(u for u, v in place.items() if len(v) > 1)
    if none:
        bad.append("%d of %d units not done: %s" % (len(none), len(W), none))
    if both:
        bad.append("units done in more than one folder: %s" % both)
    source = {u: v[0] for u, v in sorted(place.items()) if len(v) == 1}
    for u, k in list(source.items()):
        b, c, i, a, g, e = unit(src[k], u, W[u], hold)
        bad += b
        n += c
        im |= i
        idn |= a
        grd |= g
        lost.update({str(u): e} if e else {})
    ok_img = tuple(os.path.realpath(d) + "/img/" for d in src.values())
    if any(not os.path.realpath(x).startswith(ok_img) for x in im):
        bad.append("image outside the collection")
    if len(idn) != 1:
        bad.append("%d generator identities" % len(idn))
    if len(grd) > 1:
        bad.append("%d render_guard identities" % len(grd))
    files = [
        "%s/%s" % (src[k], x % u)
        for u, k in source.items()
        for x in ("out_%d.jsonl", "done/%d.json")
    ]
    new = max([os.path.getmtime(f) for f in files] or [time.time()])
    say("GATE last write %.0f s ago" % (time.time() - new))
    if time.time() - new < 300:
        bad.append("a source file changed less than 5 minutes ago")
    say(
        "GATE units read %d of %d, from %s"
        % (len(source), len(W), dict(collections.Counter(source.values())))
    )
    say("GATE counts", json.dumps(dict(sorted(n.items()))))
    say("GATE images", len(im), "identities", len(idn), "render guards", len(grd))
    if lost:
        say(
            "GATE jobs not run, only error rows, both quotas full:"
            if not bad
            else "GATE jobs with only error rows:",
            json.dumps(lost),
        )
    if left:
        say("GATE left out of this TEST:", "; ".join(left))
    return (
        bad,
        dict(
            src=src,
            partial=False,
            source={str(u): k for u, k in source.items()},
            counts=dict(sorted(n.items())),
            identity=sorted(idn),
            render_guard=sorted(grd),
            jobs_only_error_rows=lost,
            left_out=left,
        ),
        files,
        sorted(im),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.parse_args()
    if os.path.exists(U.MANIFEST):
        U.verify_source(json.load(open(U.MANIFEST)))
        print("GATE_OK existing verified manifest", U.MANIFEST)
        return
    for folder in U.SRC.values():
        if not os.path.isdir(os.path.join(folder, "done")) or not os.path.isfile(
            os.path.join(folder, "jobs.csv")
        ):
            sys.exit("Missing done/ or jobs.csv in " + folder + ". Finish branch collection first.")
    bad, M, files, images = scan(U.SRC)
    if bad:
        print("GATE_REFUSE", len(bad), "problems")
        print("\n".join("  - " + b[:500] for b in bad[:15]))
        sys.exit(1)
    M.update(
        test_only=False,
        recipe=U.recipe(),
        files=U.shas(files + [d + "/jobs.csv" for d in U.SRC.values()]),
        images=U.shas(images),
    )
    os.makedirs(U.OUT, exist_ok=True)
    out = U.MANIFEST + ".tmp." + str(os.getpid())
    with open(out, "x") as f:
        json.dump(M, f, indent=1)
    try:
        os.link(out, U.MANIFEST)
    finally:
        os.unlink(out)
    print("GATE_OK", U.MANIFEST, U.sha(U.MANIFEST))


if __name__ == "__main__":
    main()
