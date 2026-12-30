"""Removes privileged simulator information from the LIBERO-PRO prompt (one function, shared by data conversion and the online server).
Removed: scene object list, Holding, position / lift of every object, the description and the candidates of the old pregrasp.
Kept: instruction, progress, end-effector displacement, gripper open / closed.
Command line: strict_lp.py <pairs folder> <new folder> converts the files of build_pairs.py."""
import json, re, sys, os, hashlib
PG = re.compile(r"; pregrasp \(.*?\)\. Answer", re.S)
DROP = ("Objects in the scene:", "Holding:", "Objects (offset", "  - ")
KEEP = ("Task instruction given to the policy:", "Progress:", "Gripper moved", "Gripper is", "Candidate decisions", "Your decision:", "Proposals (JSON):")


def strict_system(s):
    t, n = PG.subn(". Answer", s)
    if n > 1 or "pregrasp" in t: raise ValueError("system prompt not cleaned")
    return t


def strict_user(u):
    out = []; menu = False
    for l in u.split("\n"):
        if l.startswith("Candidate decisions"): menu = True
        if l.startswith("  {"):
            if not menu: raise ValueError("menu line before menu: " + l[:80])
            if json.loads(l)["action"] != "pregrasp": out.append(l)
        elif l.startswith(KEEP): out.append(l)
        elif l.startswith(DROP): continue
        else: raise ValueError("unknown prompt line: " + l[:100])      # whitelist: better to fail on an unknown line than to let it through
    return "\n".join(out)


def strict_messages(m):
    return [dict(x, content=strict_system(x["content"]) if x["role"] == "system" else strict_user(x["content"])) for x in m]


def act(t): return json.loads(t)["action"]


def convert(src, dst):
    os.makedirs(dst, exist_ok=True); st = {}
    for f in sorted(os.listdir(src)):
        if not f.endswith(".jsonl"): continue
        n = k = 0
        with open(os.path.join(dst, f), "w") as o:
            for l in open(os.path.join(src, f)):
                x = json.loads(l); n += 1; x["messages"] = strict_messages(x["messages"])
                if f.startswith("pairs_"):
                    if "pregrasp" in (act(x["chosen"]), act(x["rejected"])): continue
                elif f.startswith("groups_"):
                    x["actions"] = [a for a in x["actions"] if act(a["text"]) != "pregrasp"]
                    p = [a["p"] for a in x["actions"]]
                    if len(p) < 2: continue
                    x["untied"] = len(set(p)) > 1
                else:
                    key = [q for q in ("response", "chosen", "target", "text", "completion") if q in x]
                    if len(key) != 1: raise ValueError("sft keys %s" % list(x))
                    if act(x[key[0]]) == "pregrasp": continue
                o.write(json.dumps(x, ensure_ascii=False) + "\n"); k += 1
        st[f] = [n, k]; print(f, n, "->", k)
    json.dump({"src": src, "counts": st, "code_sha": hashlib.sha256(open(__file__, "rb").read()).hexdigest()}, open(os.path.join(dst, "stats.json"), "w"), indent=1)


if __name__ == "__main__": convert(*sys.argv[1:3])
