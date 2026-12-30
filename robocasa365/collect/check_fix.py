"""python check_fix.py <dir with out_*.jsonl> [<dir> ...]   (generator output or closed-loop arm directories; a run directory is expanded to its arm directories)
Every record must carry render_fix (version, file hashes, STATS) and frame_health_img, the same identity inside vpg_cfg / identity, and ONE identity over all directories given.
Prints the summed STATS, the image-only frame-health counts, the depth counts and the requeue log. Exit 1 on a record without the fix, on mixed identities, or on an empty directory."""
import collections, glob, json, os, sys
ALL = collections.Counter(); bad = 0; D = []
for d in sys.argv[1:]: D += [d] if glob.glob(os.path.join(d, "out_*.jsonl")) else sorted(x[:-1] for x in glob.glob(os.path.join(d, "*/")) if glob.glob(x + "out_*.jsonl"))
for d in D:
    n = miss = void = 0; S = collections.Counter(); HB = collections.Counter(); DP = collections.Counter(); ids = collections.Counter(); att = collections.Counter(); rs = 0.0; B = []
    for f in sorted(glob.glob(os.path.join(d, "out_*.jsonl"))):
        for l in open(f):
            try: r = json.loads(l)
            except ValueError: continue
            n += 1; x = r.get("render_fix") or {}; void += bool("error" in r or r.get("program_error")); I = r.get("identity")
            if not x.get("version") or not isinstance(x.get("stats"), dict) or "frame_health_img" not in r: miss += 1; continue
            if ("vpg_cfg" in r and (r["vpg_cfg"].get("render_fix") or {}).get("sha256") != x["sha256"]) or (I is not None and ((I.get("render_fix") or {}).get("sha256") != x["sha256"] or I["env"].get("render_fix") != I["render_fix"])): miss += 1; continue
            ids[x["version"] + " " + json.dumps(x["sha256"], sort_keys=True)] += 1; att[x["attempt"]] += 1; rs += x["read_s"]
            if x.get("bench"): B.append(x["bench"])
            for k, v in x["stats"].items(): S[k] += v
            for ph, c in r["frame_health_img"]["phases"].items():
                HB[ph + ".policy_calls"] += c["n_policy_calls"]; HB[ph + ".bad"] += c["n_bad"]
                for k, v in c["why"].items(): HB[ph + ".why." + k] += v
            for k, v in r["frame_health_img"]["depth"].items(): DP[k] += v
    q = [json.loads(l) for l in open(os.path.join(d, "render_requeue.jsonl"))] if os.path.exists(os.path.join(d, "render_requeue.jsonl")) else []
    ok = n > 0 and miss == 0 and len(ids) == 1; bad += not ok; ALL.update(ids)
    print("FIXCHECK", "OK" if ok else "FAIL", d); print("  records %d (voided / error %d) without fix fields %d identities %d attempts %s" % (n, void, miss, len(ids), dict(att)))
    print("  STATS sum", dict(S), "seconds inside checked reads %.1f" % rs); print("  frame health (image only)", dict(HB)); print("  depth", dict(DP))
    print("  requeued after a render fault: %d %s" % (len(q), [(x["id"], x["attempt"]) for x in q][:20]), "persistent markers", [os.path.basename(x) for x in glob.glob(os.path.join(d, "RENDER_FAULT_PERSISTENT.*"))])
    if B: print("  bench", B[:8])
if len(ALL) > 1: bad += 1; print("FIXCHECK FAIL: more than one render_fix identity over the directories given:", len(ALL))
for k, v in ALL.items(): print("identity", v, k[:200])
print("FIXCHECK_ALL", "FAIL" if bad or not D else "OK"); sys.exit(1 if bad or not D else 0)
