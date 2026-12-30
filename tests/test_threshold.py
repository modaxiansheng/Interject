"""Choice of the threshold tau on synthetic scores (libero_pro/gate/calibrate.py and cal2.py), including the case that must give tau = inf.
Usage: python tests/test_threshold.py   (or pytest)"""
import json, os, random, re, subprocess, sys, tempfile
GATE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "libero_pro", "gate")
ACTS = ('{"action": "continue"}', '{"action": "retry"}', '{"action": "pregrasp", "object": "bowl"}')


def scores(path, kind, n=120):
    """One checkpoint per trunk.  helps: a high retry score marks the trunks that retry rescues.  harms: no action ever beats continue.  noise: the score says nothing and the actions change nothing on average."""
    rng = random.Random(1)
    with open(path, "w") as f:
        for i in range(n):
            ok = i % 2 == 0; need = not ok and i % 4 == 1; pc = 1.0 if ok else 0.0
            if kind == "helps": p = (pc, 1.0 if need else 0.0, 0.0); s = (0.0, (2.0 if need else -2.0) + rng.uniform(-.5, .5), -3.0)
            elif kind == "harms": p = (1.0, 0.5, 0.0); s = (0.0, rng.uniform(-2, 2), rng.uniform(-2, 2))
            else: p = (0.5, rng.choice((0.0, 0.5, 1.0)), 0.5); s = (0.0, 0.0, -1.0)
            for split in ("groups_val", "groups_test_unseen"):
                f.write(json.dumps({"key": "%s.jsonl|%d" % (split, i), "meta": {"id": "%s%d" % (split, i), "ck": 60, "official_success": ok},
                                    "actions": [{"text": t, "p": q} for t, q in zip(ACTS, p)], "la": list(s), "lb": [0.0] * 3}) + "\n")


def tau(kind, script="cal2.py", **env):
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "scores.jsonl"); scores(f, kind)
        r = subprocess.run([sys.executable, os.path.join(GATE, script), f, "0.5", "groups_val", "groups_test"], capture_output=True, text=True, env=dict(os.environ, **env)); assert r.returncode == 0, r.stderr
    line = next(l for l in r.stdout.splitlines() if l.startswith("reward")); return float(re.search(r"tau\* (\S+)", line).group(1)), r.stdout


def test_a_clear_gain_gives_a_finite_tau():
    t, out = tau("helps"); assert -2.6 <= t < 1.6, out              # separates the rescued trunks (score about 2) from the others (about -2)
    assert "act_on_ok 0" in [l for l in out.splitlines() if "tau*" in l and "check" in l][0], out


def test_no_gain_gives_infinite_tau():
    for kind in ("harms", "noise"): t, out = tau(kind); assert t == float("inf"), (kind, out)


def test_without_pregrasp_the_two_programs_agree(): assert tau("helps", CAL_PG="0")[1] == tau("helps", "calibrate.py")[1]


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"): f(); print("ok", k)
