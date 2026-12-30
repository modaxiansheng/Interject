"""RoboTwin training protocol from 2026-12-25. See THRESHOLD_RULE.md and RULES_AMENDMENT_1.md.
SPLIT   robotwin/split.json, read as it is (sha256 pinned): whole task families, 4 folds.  Model f is trained without fold f and scores every checkpoint of fold f.
SOURCE  A unit (16 jobs of one task and config, column "shard") is read from exactly one folder: the one where done/<unit>.json exists.  Reject missing units or duplicate completion markers.
python3 -I rules.py      prints the split counts"""

import collections, csv, hashlib, json, os, sys
from concurrent.futures import ThreadPoolExecutor

sys.dont_write_bytecode = True  # the imported folders stay untouched
from pathlib import Path

H = os.path.dirname(os.path.abspath(__file__))
RT = os.path.dirname(H)
C = os.path.dirname(RT)
SR = os.path.join(RT, "collect")
FZ = RT
DATA = os.path.abspath(
    os.environ.get("RT_DATA")
    or os.path.join(os.environ.get("INTERJECT_DATA", os.path.join(C, "data")), "robotwin")
)
OUT = os.path.abspath(os.environ.get("RT_FIT_DIR") or os.path.join(DATA, "crossfit"))
MANIFEST = os.path.join(OUT, "manifest.json")
SRC = {"collection": os.path.abspath(os.environ.get("RT_GEN_DIR") or os.path.join(DATA, "gen_vpg"))}
if os.environ.get("RT_GEN_EXTRA"):
    SRC["recovered"] = os.path.abspath(os.environ["RT_GEN_EXTRA"])
JOBS = os.path.join(SR, "jobs.csv")
N_UNITS = 160
UNIT_JOBS = 16
NFOLD = 4
CAMS = ("head", "left", "right")
PINNED = {
    JOBS: "7d7a1d4e82b292c030df5b158b055c077aadecddb735b7fd66c6d707e24d688c",
    FZ + "/split.json": "cb587e511716cbafddc6c723a63800e176c8ca849c4d8737a448f8c7f356dafd",
    H + "/RULES_AMENDMENT_1.md": "70dbca5202c78fe584a3c5f3885d1c11c6e2ba1b99271ba273f37e84c40c2320",
    FZ + "/THRESHOLD_RULE.md": "2af4d1403f386757e87e1a3979121b4aaeae743470fa1816dfb60750f120a763",
}
OUTCOME = "p2"  # RULES 4: mean of repeats 0 and 1, which every action has; "p" = all repeats, reported only
BOUND = "simultaneous"  # RULES 5: 5% bound that holds for all thresholds together; "pointwise" is reported only
DEPLOY_FOLD = (
    0  # RULES 7: closed loop = pooled tau with the adapter of fold 0; image version primary
)
sys.path.insert(0, SR)
import rt_common as RC  # noqa: E402


def sha(f):
    h = hashlib.sha256()
    with open(f, "rb") as x:
        for b in iter(lambda: x.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def recipe():
    """Bind the gate, builder, trainer, serving code and protocol to a single revision."""
    files = set(PINNED)
    for folder in (
        H,
        SR,
        RT + "/pairs",
        RT + "/closed_loop",
        C + "/libero_pro/sup",
        C + "/libero_pro/gate",
    ):
        files.update(str(p) for p in Path(folder).glob("*.py"))
    files.add(H + "/run.sh")
    return {os.path.relpath(p, C): sha(p) for p in sorted(files)}


def verify_source(manifest):
    if manifest.get("recipe") != recipe():
        raise SystemExit("Different code or protocol. Use a new RT_FIT_DIR for a new run.")
    if manifest["src"] != SRC or manifest.get("test_only") or manifest["partial"]:
        raise SystemExit("Source roots or data qualification differ from the complete collection")
    if set(manifest["source"]) != {str(k) for k in range(N_UNITS)}:
        raise SystemExit("Incomplete unit list")
    bad = changed(manifest)
    if bad:
        raise SystemExit("Collection changed after inspection: " + bad[0])


def shas(files):
    with ThreadPoolExecutor(8) as ex:
        return dict(zip(files, ex.map(sha, files)))


def units():
    """unit -> its jobs in the order of the table"""
    u = collections.defaultdict(list)
    for j in csv.DictReader(open(JOBS, encoding="utf-8")):
        u[int(j["shard"])].append(j)
    if (
        sorted(u) != list(range(N_UNITS))
        or any(
            len(v) != UNIT_JOBS or len({(j["task"], j["config"]) for j in v}) != 1
            for v in u.values()
        )
        or len({j["id"] for v in u.values() for j in v}) != N_UNITS * UNIT_JOBS
    ):
        raise SystemExit("RULES_STOP job table")
    return dict(u)


def split():
    """-> {task: fold}, set of held-out tasks"""
    for f, s in PINNED.items():
        if sha(f) != s:
            raise SystemExit("RULES_STOP changed: " + f)
    x = json.load(open(FZ + "/split.json"))
    F = x["task_fold"]
    hold = set(x["heldout"])
    fam = {k: {RC.family_of(t) for t in F if F[t] == k} for k in range(NFOLD)}
    if (
        hold != set(RC.holdout_tasks())
        or set(F) != set(RC.TASKS) - hold
        or len(F) != 40
        or set(F.values()) != set(range(NFOLD))
        or any(fam[a] & fam[b] for a in fam for b in fam if a < b)
        or {j["task"] for v in units().values() for j in v} != set(F)
    ):
        raise SystemExit("RULES_STOP split")
    return F, hold


def parse(path):
    """all rows of one record file; a line that does not parse or has no end is an error, never skipped"""
    R = []
    for i, l in enumerate(open(path, encoding="utf-8")):
        if not l.endswith("\n"):
            raise ValueError("line %d has no end" % i)
        try:
            r = json.loads(l)
        except ValueError:
            raise ValueError("line %d does not parse" % i) from None
        if not isinstance(r, dict) or "id" not in r:
            raise ValueError("line %d is not a record" % i)
        R.append(r)
    return R


def image(v, root):
    """path of a stored image, found exactly as vis_sup_rtv.img_index does; None = missing"""
    d = root + "/img"
    return next(
        (
            x
            for x in (v, os.path.join(d, v), os.path.join(d, str(v).split("/img/")[-1]))
            if v and os.path.isfile(x)
        ),
        None,
    )


def changed(M):
    """files of a manifest that are gone or differ"""
    want = {**M["files"], **M["images"]}
    gone = [f for f in want if not os.path.isfile(f)]
    now = shas([f for f in want if os.path.isfile(f)])
    return gone + [f for f, s in now.items() if s != want[f]]


if __name__ == "__main__":
    F, hold = split()
    U = units()
    for f in range(NFOLD):
        t = [x for x in F if F[x] == f]
        print(
            "fold",
            f,
            "tasks",
            len(t),
            "families",
            len({RC.family_of(x) for x in t}),
            "units",
            sum(v[0]["task"] in t for v in U.values()),
        )
    print("held-out tasks", len(hold), "| units", len(U), "jobs", sum(map(len, U.values())))
