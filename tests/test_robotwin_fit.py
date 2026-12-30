"""Compare the released training calibrator to the paper's compact evidence and bootstrap.
No robot assets, checkpoints, training buffers or simulator are needed.
"""

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "robotwin/training"
DATA = ROOT / "analysis/evidence"
sys.path.insert(0, str(TRAIN))
sys.dont_write_bytecode = True
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import cal_task as cal
import rules


def check(got, expected):
    assert set(got) == set(expected)
    for field, value in expected.items():
        if field == "bound":
            assert got[field] == value
        else:
            assert math.isclose(float(got[field]), float(value), abs_tol=1e-10), (
                field,
                got[field],
                value,
            )


def compare(mode, data, expected):
    # Compact branch status 0 = no checkpoint, 1 = branched, 2 = sampled out by quota.
    rows = data["rows"]
    assert len(rows) == 1841
    assert sum(len(row[4]) for row in rows) == 915
    assert sum(row[2] for row in rows) == 1622
    t = [
        dict(
            id=i,
            task_key=task,
            unit=u,
            success=bool(ok),
            n_ck_candidates=int(state != 0),
            n_ck=len(events),
            thinned=state == 2,
        )
        for i, (task, u, ok, state, events) in enumerate(rows)
    ]
    w = cal.weights_unit(t, data["base"])
    labels = {i: r[0] for i, r in enumerate(rows)}
    tasks = sorted(set(labels.values()))
    assert len(tasks) == 40
    for expected_index, scorer, bound in [
        (0, 0, "simultaneous"),
        (1, 1, "simultaneous"),
        (5, 0, "pointwise"),
    ]:
        x = []
        for i, row in enumerate(rows):
            for j, checkpoint in enumerate(row[4]):
                margin, gain, _ = checkpoint[scorer]
                x.append((i, w[i], margin, gain, None, None, None, j))
        result = cal.find_tau(x, labels, tasks, bound=bound)
        check(result, expected[expected_index])
    print(
        f"{mode} OK. Four folds, 1,841 trunks, 915 checkpoints. Trained tau {expected[0]['tau']}."
    )


def refuse_bad_inputs():
    with tempfile.TemporaryDirectory() as temp:
        env = {k: v for k, v in os.environ.items() if not k.startswith(("RT_", "INTERJECT_"))}
        env.update(
            INTERJECT_DATA=temp + "/data", INTERJECT_RUNS=temp + "/runs", PY_NODE=sys.executable
        )
        cmd = ["bash", str(TRAIN / "run.sh")]
        plan = subprocess.check_output([*cmd, "plan"], env=env, cwd=temp, text=True)
        assert "held-out tasks 10" in plan and "units 160 jobs 2560" in plan
        assert "--epochs 3" in plan and "--loss dpo_sft" in plan and "--fwd-chunk 2" in plan
        for args, message in [
            (["prepare"], "Finish branch collection"),
            (["train", "image", "4"], "invalid choice"),
            (["calibrate", "image"], "manifest.json"),
        ]:
            run = subprocess.run([*cmd, *args], cwd=temp, env=env, text=True, capture_output=True)
            assert run.returncode and message in run.stderr, (args, run.stderr[-400:])
        d = Path(temp) / "scores"
        d.mkdir()
        (d / "base.json").write_text("{}")
        (d / "trunks.jsonl").write_text(
            json.dumps(dict(side="val", id=1, task_key="a", n_ck=1)) + "\n"
        )
        state = dict(meta=dict(id=1, ck=10), actions=[dict(text="continue")])
        (d / "states_val.jsonl").write_text(json.dumps(state) + "\n")
        score = dict(state, key="states_val.jsonl|0", la=[0.0], lb=[0.0])
        path = d / "scores.jsonl"
        for rows in (
            [],
            [score, score],
            [dict(score, la=[float("nan")])],
            [dict(score, meta=dict(id=1, ck=11))],
            [dict(score, key="states_val.jsonl|-1")],
        ):
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            try:
                cal.load([(str(d), str(path))])
            except SystemExit as e:
                assert "CAL_STOP" in str(e)
            else:
                raise AssertionError("Invalid score file accepted")


if __name__ == "__main__":
    folds, holdout = rules.split()
    assert len(holdout) == 10 and len(folds) == 40
    counts = [sum(i == f for i in folds.values()) for f in range(4)]
    assert counts == [10] * 4
    bins = json.loads((DATA / "pool_bins.json").read_text())
    expected = json.loads((DATA / "pool_expected.json").read_text())
    for name in ("image", "text"):
        compare(name, bins[name], expected[name])
    refuse_bad_inputs()
    print("Training input and calibration checks passed.")
