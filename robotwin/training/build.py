"""Build pairs, all validation menus and full trunk coverage for one task-family fold.

The pair builder applies its ordinary menu and confidence rules. Only the validation
families change. Validation includes states with equal outcomes. Every original
trunk remains in the denominator, even if it never produced a checkpoint.
"""

import argparse, collections, contextlib, io, json, os, sys

H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H)
import rules as U  # noqa: E402

sys.path.insert(0, U.RT + "/pairs")
import build_pairs_vpg_rt as BV  # noqa: E402

B = BV.B
RC = BV.RC
stop = lambda *x: sys.exit("BUILD_STOP " + " ".join(map(str, x)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True, choices=range(U.NFOLD))
    a = ap.parse_args()
    a.manifest = U.MANIFEST
    out = os.path.join(U.OUT, "pairs", "f%d" % a.fold)
    if os.path.exists(out):
        stop("exists:", out)
    M = json.load(open(a.manifest))
    U.verify_source(M)
    F, hold = U.split()
    src = {int(u): "%s/out_%s.jsonl" % (M["src"][k], u) for u, k in M["source"].items()}
    fam = {RC.family_of(t) for t in F if F[t] == a.fold}
    load = json.loads
    # ---- the unchanged builder with fold f as validation side
    CAP = []
    orig = BV.states_of

    def states_of(rec, k1, arms=BV.ARMS, dropped=None):
        x = orig(rec, k1, arms, dropped)
        CAP.extend(x)
        return x  # the builder adds rec, split, msgs and pairs to these same objects

    BV.states_of = states_of
    B.val_families = lambda hold_, frac, **k: set(fam)
    BV.analysis = lambda *k: dict(omitted="best-action tables are not computed by crossfit")
    sys.argv = [BV.__file__, "--gen", *[src[u] for u in sorted(src)], "--out", out, "--k1", "0"]
    log = io.StringIO()
    try:
        with contextlib.redirect_stdout(log):
            BV.main()
    except SystemExit as e:
        stop("builder:", e)
    if "BUILD_VIS_OK" not in log.getvalue():
        stop("builder did not finish")
    # ---- trunks of all units and the consistency of what the builder kept
    REC = {}
    unit = {}
    for u in sorted(src):
        for l in open(src[u], encoding="utf-8"):
            r = load(l)
            if "error" in r or r.get("skipped"):
                continue
            if r["id"] in REC:
                stop("trunk twice", r["id"])
            REC[r["id"]] = r
            unit[r["id"]] = u
    side = lambda t: "val" if F[t] == a.fold else "train"
    if {r["task"] for r in REC.values()} & hold or any(
        s["split"] != side(s["rec"]["task"]) for s in CAP
    ):
        stop("split")
    nck = sum(len(r["checkpoints"]) for r in REC.values() if r["branched"])
    if nck != len(CAP) or len({(s["rec"]["id"], s["ck"]) for s in CAP}) != nck:
        stop("checkpoints %d but states %d: some checkpoint was dropped" % (nck, len(CAP)))
    n = collections.Counter()
    with open(out + "/states_val.jsonl", "w", encoding="utf-8") as f:
        for s in CAP:
            r = s["rec"]
            sd = s["split"]
            key = (r["id"], s["ck"])
            V = BV.VINFO[key]
            n["states_" + sd] += 1
            n["informative_states_" + sd] += bool(s["pairs"])
            n["states_with_pregrasp_line_" + sd] += V["in_menu"]
            if sd != "val":
                continue
            BV.check_messages(s["msgs"], str(key), V["phrase"])
            menu = s["msgs"][1]["content"].split("\n")[5:-1]
            by = {BV.act_text(x): x for x in s["acts"].values()}
            A = []
            if (
                set(menu) != set(by)
                or len(by) != len(s["acts"])
                or menu != RC.menu_lines(s["menu"], BV.ALLOWED)
            ):
                stop("menu and executed actions differ", key)
            for t in menu:
                x = by[t]
                o = dict(x["outs"])
                if (
                    x["arm"] == BV.VARM
                ):  # the menu has the line because the motion was carried out; a repeat in which it was not is still an outcome of choosing it
                    o = {j: ok for j, (ok, _) in V["itt"].items()}
                    n["pregrasp_lines_with_a_repeat_not_carried_out"] += len(o) != x["n"]
                if not {0, 1} <= set(o):
                    stop("repeats 0 and 1 missing", key, t)
                A.append(
                    dict(
                        text=t,
                        arm=x["arm"],
                        p=x["s"] / x["n"],
                        n=x["n"],
                        cand_source=x["cand_source"],
                        p2=(o[0] + o[1]) / 2,
                        outcomes=[[j, int(o[j])] for j in sorted(o)],
                    )
                )
            n["equal_outcome_states_val"] += len({x["p2"] for x in A}) == 1
            f.write(
                json.dumps(
                    dict(
                        messages=s["msgs"],
                        meta=dict(
                            id=r["id"], ck=s["ck"], task=r["task"], config=r["config"], split="val"
                        ),
                        informative=bool(s["pairs"]),
                        actions=A,
                    ),
                    ensure_ascii=False,
                )
                + "\n"
            )
    with open(out + "/trunks.jsonl", "w") as f:
        for i, r in sorted(REC.items()):
            k = len(r["checkpoints"]) if r["branched"] else 0
            q = dict(
                id=i,
                task_key=r["task"],
                config=r["config"],
                unit=unit[i],
                fold=F[r["task"]],
                side=side(r["task"]),
                success=r["trunk_success"],
                n_ck_candidates=r["n_ck_candidates"],
                n_ck=k,
                thinned=k == 0 and r["n_ck_candidates"] > 0,
                abandoned_ck=len(r.get("abandoned_ck_steps") or []),
            )
            f.write(json.dumps(q) + "\n")
            s = q["side"]
            n["trunks_" + s] += 1
            n["trunks_thinned_" + s] += q["thinned"]
            n["trunks_never_at_a_checkpoint_" + s] += q["n_ck_candidates"] == 0
            n["abandoned_later_checkpoints_" + s] += q["abandoned_ck"]
    tk = {
        s: sorted({r["task"] for r in REC.values() if side(r["task"]) == s})
        for s in ("train", "val")
    }
    for kind in ("pairs", "groups"):
        for s in ("train", "val"):
            x = {
                json.loads(l)["task"]
                for l in open("%s/%s_%s.jsonl" % (out, kind, s), encoding="utf-8")
            }
            if not x <= set(tk[s]):
                stop("task on the wrong side", kind, s)
    if any(
        os.path.getsize("%s/%s_test_unseen.jsonl" % (out, k)) for k in ("pairs", "groups", "sft")
    ):
        stop("held-out rows")
    ns = sum(r["trunk_success"] for r in REC.values())
    ms = U.sha(a.manifest)
    st = json.load(open(out + "/stats.json"))
    cnt = {
        k: v for k, v in st["counts"].items() if not k.startswith("best_")
    }  # best_<arm> = how often an arm was best: dropped
    if any(n[k] != v for k, v in cnt.items() if k.startswith(("states_", "informative_"))):
        stop("counts differ from the builder's")
    flips = dict(
        events=st["flip_events"],
        pairs=sum(
            json.loads(l)["flip"]
            for s in ("train", "val")
            for l in open("%s/pairs_%s.jsonl" % (out, s), encoding="utf-8")
        ),
        rule="same task and config, joints within 0.05 rad, same gripper states: robot state only",
    )
    for k in ("arm_success_rate_k1", "oracle_per_state_k1", "n_states_oracle", "estimator_note"):
        st.pop(k, None)
    st.update(
        counts=cnt,
        crossfit=dict(
            fold=a.fold,
            tasks=tk,
            families_val=sorted(fam),
            counts=dict(sorted(n.items())),
            flips=flips,
            test_only=False,
            synthetic_outcomes=False,
            manifest=os.path.abspath(a.manifest),
            manifest_sha256=ms,
            sources=[src[u] for u in sorted(src)],
            code={x: U.sha(H + "/" + x) for x in ("rules.py", "build.py")},
        ),
    )
    st["params"]["val_frac"] = "not used: validation families = fold %d of split.json" % a.fold
    json.dump(st, open(out + "/stats.json", "w"), ensure_ascii=False, indent=1)
    with open(out + "/base.json.tmp", "w") as f:
        json.dump(
            dict(
                base=ns / len(REC),
                successes=ns,
                trunks=len(REC),
                manifest_sha256=ms,
                test_only=False,
                synthetic_outcomes=False,
                note="success of ALL trunks of the generation, before branches were thinned",
            ),
            f,
            indent=1,
        )
    os.replace(out + "/base.json.tmp", out + "/base.json")
    print(
        "FOLD %d" % a.fold,
        json.dumps(
            dict(sorted({**cnt, **n}.items()), tasks={k: len(v) for k, v in tk.items()}), indent=1
        ),
    )
    print("FLIPS", json.dumps(flips))
    print("BASE %d / %d = %.6f" % (ns, len(REC), ns / len(REC)))
    print("BUILD_OK", out)


if __name__ == "__main__":
    main()
