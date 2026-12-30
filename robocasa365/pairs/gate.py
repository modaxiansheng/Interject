"""Refusal check of the collected data before pairs are built (CPU):   python gate.py        exit 0 only if ALL of:
 1. the records without error are exactly the 324 ids of the job table;   2. nothing in the directory changed in the last 5 minutes (stop the collection first);
 3. collect/check_fix.py passes and reports ONE render_fix identity, equal to the fix files on disk.
Then $INTERJECT_DATA/robocasa365/gate_<name>.json is written with the sha256 of every record file and image tar; build.py and train/train.sh compare against it. No outcome is read or printed.
python gate.py --dir D --test : for tests only, never writes the gate file"""
import argparse, glob, json, os, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import rules as U


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", default=U.GEN); ap.add_argument("--test", action="store_true"); a = ap.parse_args(); G = os.path.abspath(a.dir); bad = []; test = a.test or G != U.GEN
    want = {j["id"] for j in U.jobs()}; ok = set(); n = err = torn = 0; idn = set()
    files = sorted(glob.glob(G + "/out_*.jsonl")); tars = sorted(glob.glob(G + "/img/*.tar"))
    for f in files:
        for l in open(f, encoding="utf-8"):
            try: r = json.loads(l)
            except ValueError: torn += 1; continue
            if "error" in r: err += 1; continue
            n += 1; ok.add(r["id"]); x = r.get("render_fix") or {}; idn.add(json.dumps([x.get("version"), x.get("sha256")], sort_keys=True))
    print("GATE records %d distinct ids %d of %d, error records %d, duplicates %d (builder keeps the first), unreadable lines %d, image tars %d" % (n, len(ok), len(want), err, n - len(ok), torn, len(tars)))
    if ok != want or len(want) != U.N_TRUNKS: bad.append("ids: %d missing, %d unknown" % (len(want - ok), len(ok - want)))
    if n != len(ok): bad.append("%d duplicate records" % (n - len(ok)))
    if len(idn) != 1: bad.append("%d render_fix identities" % len(idn))
    else:
        v, s = json.loads(next(iter(idn))); D = U.H + "/"
        if not v or not s or any(not os.path.isfile(D + k) or not U.sha(D + k).startswith(h) for k, h in s.items()): bad.append("identity is not that of the fix files on disk")
    new = max([os.path.getmtime(f) for f in files + tars + glob.glob(G + "/node_*.log")] or [time.time()]); print("GATE last write %.0f s ago" % (time.time() - new))
    if time.time() - new < 300: bad.append("directory changed less than 5 minutes ago")
    p = subprocess.run([sys.executable, "-I", "-B", U.H + "/collect/check_fix.py", G], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True); L = p.stdout.strip().split("\n")
    print("GATE check_fix rc=%d %s" % (p.returncode, L[-1][:200]))
    if p.returncode or L[-1] != "FIXCHECK_ALL OK": bad.append("check_fix.py")
    if bad: print("GATE_REFUSE", "; ".join(bad)); sys.exit(1)
    if test: print("GATE_TEST_ONLY (no gate file written)"); return
    o = U.DATA + "/robocasa365/gate_%s.json" % os.path.basename(G)
    if os.path.exists(o): print("GATE_REFUSE gate file exists: %s" % o); sys.exit(1)
    M = dict(gen=G, time=time.strftime("%F %T %z"), n_ids=len(ok), identity=json.loads(next(iter(idn))), check_fix=[l[:400] for l in L], jobs_csv_sha256=U.sha(U.JOBS), files={os.path.relpath(f, G): U.sha(f) for f in files + tars})
    json.dump(M, open(o + ".tmp", "w"), indent=1); os.replace(o + ".tmp", o); print("GATE_OK", o)


if __name__ == "__main__": main()
