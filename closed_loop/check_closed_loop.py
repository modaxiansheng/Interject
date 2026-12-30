"""Offline paired audit. Execute with Python 3.10+ and SciPy, without -O."""
import csv, hashlib, json, subprocess, sys
from collections import Counter
from pathlib import Path
from analyze import compare, A, B, read
from robust import sensitivity

D = Path(__file__).resolve().parent
def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

def load_file(f, key):
    return json.loads(f.read_text(encoding="utf8"))[key]

def registered(f, key, origin):
    logged = load_file(f, key)
    path = D / "protocols" / origin
    manifest = path / "SHA256SUMS"
    assert sha(manifest) == logged["manifest"], origin
    hashes = {name: h for h,name in (line.split(maxsplit=1) for line in manifest.read_text().splitlines())}
    assert hashes["study.md"] == sha(path / "study.md")
    return list(logged["starts"].values())

def reset(arm):
    return next(((q[0], q[-1]) for q in arm["q"] if q[-1] != "continue"), None)

def report(study, data, arms):
    assert all(set(x["arms"])==set(arms) for x in data)
    assert len(set(Counter(x["task"] for x in data).values())) == 1
    totals = [sum(x["arms"][arm]["y"] for x in data) for arm in arms]
    print(study,len(data),"solved",*totals)
    for b in arms[:-1]:
        v=compare(data, "interject", b)
        pairs.append(dict(study=study, starts=len(data), visual_success=totals[-1],
                          other_success=totals[arms.index(b)], **v))
        if study.startswith("primary_") and b!="clock":
            primary.append(v)

def partition(name, data):
    stats = {k:Counter() for k in ("reset_or_time","cue_only","same_decisions")}
    for x in data:
        h=x["arms"]["clock"]
        v=x["arms"]["interject"]
        assert h["cues"] == 0
        kind="reset_or_time" if reset(v)!=reset(h) else ("cue_only" if v["cues"] else "same_decisions")
        stats[kind][v["y"]-h["y"]] += 1
    for group,c in stats.items():
        pieces.append(dict(study=name,group=group,starts=sum(c.values()),wins=c[1],losses=c[-1],ties=c[0]))
    assert sum(sum(z.values()) for z in stats.values())==len(data)

def write_csv(name,rows):
    with (D/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def rt_keys(rows):
    keys={(r["task"],r["condition"],r["seed"]) for r in rows}
    assert not (seen & keys) and len(keys)==len(rows)
    seen.update(keys)

if __name__=="__main__":
    if not __debug__: raise RuntimeError("Run Python without -O")
    for f in ("analyze", "robust", "typeset", "figure"):
        out=subprocess.check_output([sys.executable,str(D/(f+".py"))], cwd=D)
        if f in ("typeset","figure"):
            dest = "live.tex" if f=="typeset" else "motivation.tex"
            assert out==(D/"expected"/dest).read_bytes(),dest
            (D/dest).write_bytes(out)
    seen,primary,pairs,pieces=set(),[],[],[]
    for k in B:
        data=registered(D/(k+".json"),k,k)
        assert data==read(k)
        report("primary_"+k,data,A)
        if k=="rt":
            rt_keys(data)
            partition("primary_rt",data)
    assert len(primary)==9
    print("Primary positive / tied / negative / lower above zero:",
          *[sum(v["net"]*s>0 for v in primary) if s else sum(v["net"]==0 for v in primary) for s in [1,0,-1]],
          sum(v["lower"]>0 for v in primary))
    assert [sum(v["net"]>0 for v in primary),sum(v["net"]==0 for v in primary),
            sum(v["net"]<0 for v in primary),sum(v["lower"]>0 for v in primary)]==[7,1,1,3]
    for name,n in [("recovery",800),("fixed",1200)]:
        data=registered(D/"followups"/(name+".json"),"rt",name)
        assert len(data)==n and len(set(x["task"] for x in data))==10
        assert all(0 < a["s"] <= x["cap"] and a["y"] in (0,1) and len(a["q"])<=3
                   and sum(q[-1]!="continue" for q in a["q"])<=1 for x in data for a in x["arms"].values())
        rt_keys(data)
        report(name,data,A)
        partition(name,data)
    for k in B:
        data=list(load_file(D/"development"/(k+".json"),k)["starts"].values())
        report("development_"+k,data,("plain","rule","lookup","interject"))
        if k=="rt":rt_keys(data)
        if k=="rc":
            for r in data:
                r["arms"]["fork"]={"y":r["arms"]["interject"]["control"]}
            v=compare(data,"interject","fork")
            pairs.append(dict(study="development_rc",starts=len(data),
                              visual_success=sum(r["arms"]["interject"]["y"] for r in data),
                              other_success=sum(r["arms"]["fork"]["y"] for r in data),**v))
    dispatch=list(load_file(D/"development"/"residual.json","residual")["starts"].values())
    for available in [True,False]:
        group=[r for r in dispatch if bool(r["prior"])==available]
        print("dispatch, lookup available",available,len(group), "net vs VLA",
              sum(r["arms"]["interject"]["y"]-r["arms"]["plain"]["y"] for r in group))
    write_csv("all_contrasts.csv",pairs)
    write_csv("reset_and_cue.csv",pieces)
    print("Distinct RoboTwin (task, condition, seed) keys including development:",len(seen))
    print("Extended comparison and web panels agree with the recorded estimates.")

    subprocess.run([sys.executable,str(D/"analysis/closed_loop.py")],cwd=D,check=True,stdout=subprocess.DEVNULL)
    for name in ("live_main.tex","live_rounds.tex","live_followup.tex"):
        assert (D/"tables"/name).read_bytes()==(D/"expected"/name).read_bytes(), name
    print("Verified all three manuscript controller tables.")
