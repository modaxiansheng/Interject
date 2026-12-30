"""Preference pairs from a tiny synthetic set of branch records, built with scripts/libero_pro/03_build_pairs.sh and an empty reference build.
Usage: python tests/test_pairs.py   (or pytest).  Needs bash; the image files are not needed here."""
import json, os, subprocess, sys, tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VP = '{"action": "pregrasp", "object": "black bowl"}'
ARGS = {"label": "cap", "margin": 0.5, "min_conf": 0.85, "pair_weight": "conf", "k1": 2, "flip_margin": 0.75, "flip_min_n": 4, "max_pairs_per_state": 6, "flip_dist": 0.03, "holdout_frac": 0.2,
        "holdout_mode": "stratified", "val_frac": 0.2, "split_seed": 0, "val_mode": "stratified", "min_step": 1, "min_left": 80}      # the options of the paper's build


def record(task, state, wins, executed=True):
    """One trunk with one checkpoint; wins = successes out of 4 repeats of every action."""
    ob = {"progress": {"step": 60, "cap": 300, "n_vla_calls": 12, "eef_move_cm_30": 0.4, "eef_move_cm_60": 5.0, "n_gripper_switch": 1}, "gripper": {"closed": False, "width": 0.08}, "eef": [0, 0, 1.0], "holding": None,
          "objects": {"bowl_1": {"pos": [0.1 * state, 0, 1], "rel": [0, 0, 0], "dist": 0.1, "lift": 0.0}}, "scene": {"names": {"bowl_1": "black bowl"}, "movable": ["bowl_1"]}}
    text = {"cont": None, "retry": None, "rephrase": "place the bowl on the plate", "subgoal": "grasp the bowl", "vpregrasp": VP}; B = []
    for arm, n in wins.items():
        for j in range(4):
            b = {"ck": 60, "arm": arm, "cand": text[arm], "ci": 0, "j": j, "cand_source": "llm", "success": j < n, "success_in_cap": j < n, "steps": 200, "goal_frac": 1.0 if j < n else 0.0}
            if arm == "vpregrasp": b["vpg"] = {"executed": executed, "why": None if executed else "no_box"}
            B.append(b)
    return {"id": "gen2|libero_goal_lan|t%d|s%d|e%d|r0" % (task, state, state + 50), "suite": "libero_goal_lan", "perturbation": "lan", "task": task, "init_state": state, "env_seed": state + 50, "cap": 300,
            "official_success": True, "trunk_success_in_cap": wins["cont"] >= 2, "instruction": "put the bowl on the plate", "gen_variant": "vpg_lp", "prompt_version": "sup_prompt_v2", "cfg": {"adaptive": True, "k1": 2},
            "checkpoints": [{"step": 60, "trigger": "grid", "topped_up": True, "obs": ob, "imgs": None, "vpg": {"status": "ok" if executed else "degraded"}, "cand_meta": [],
                             "cands": {"rephrase": [text["rephrase"]], "subgoal": [text["subgoal"]], "vpregrasp": [VP]}}], "branches": B}


def build(records):
    with tempfile.TemporaryDirectory() as d:
        D = os.path.join(d, "data"); os.makedirs(D + "/pairs_v1"); os.makedirs(D + "/gen_vis2"); hold = ["goal:9"]
        json.dump({"holdout_tasks": hold, "args": ARGS}, open(D + "/pairs_v1/stats.json", "w")); json.dump({"split": {}, "hold": hold, "args": ARGS}, open(D + "/split_v1.json", "w"))
        for k in ("pairs", "groups"):
            for s in ("train", "val", "test_unseen"): open("%s/pairs_v1/%s_%s.jsonl" % (D, k, s), "w").close()
        with open(D + "/gen_vis2/out_0.jsonl", "w") as f: f.writelines(json.dumps(r) + "\n" for r in records)
        env = dict(os.environ, INTERJECT_ROOT=ROOT, INTERJECT_DATA=D, INTERJECT_RUNS=d + "/runs", PY=sys.executable, PYTHONDONTWRITEBYTECODE="1")
        r = subprocess.run(["bash", ROOT + "/scripts/libero_pro/03_build_pairs.sh"], capture_output=True, text=True, env=env); assert r.returncode == 0, r.stdout + r.stderr
        return {f[:-6]: [json.loads(l) for l in open(D + "/pairs_vis2/" + f)] for f in os.listdir(D + "/pairs_vis2") if f.endswith(".jsonl")}


def test_pairs():
    good = {"cont": 0, "retry": 0, "rephrase": 0, "subgoal": 4, "vpregrasp": 4}      # continue fails, two actions rescue the episode
    same = {k: 4 for k in good}                                                      # every action succeeds: nothing to learn from
    W = build([record(1, s, good) for s in range(8)] + [record(2, 0, same), record(9, 0, good), record(3, 0, good, executed=False)])
    P = [x for s in ("train", "val", "test_unseen") for x in W["pairs_" + s]]; act = lambda t: json.loads(t)["action"]
    assert P and all(x["p_chosen"] - x["p_rejected"] >= 0.5 and x["conf"] >= 0.85 and 0 < x["weight"] <= 1 for x in P)
    assert {(act(x["chosen"]), act(x["rejected"])) for x in P} == {(a, b) for a in ("subgoal", "pregrasp") for b in ("continue", "retry", "rephrase")}
    assert not any("|t2|" in x["meta"]["id"] for x in P)
    assert {x["meta"]["task_key"] for x in W["pairs_test_unseen"]} == {"goal:9"} and not any(x["meta"]["task_key"] == "goal:9" for s in ("train", "val") for x in W["pairs_" + s])      # held-out tasks stay apart
    deg = [x for x in P if "|t3|" in x["meta"]["id"]]; assert deg and not any("pregrasp" in (act(x["chosen"]), act(x["rejected"])) or '"pregrasp"' in x["messages"][1]["content"] for x in deg)      # a pregrasp that did not run is no action
    assert not any("Objects" in x["messages"][1]["content"] for x in P)


if __name__ == "__main__": test_pairs(); print("ok test_pairs")
