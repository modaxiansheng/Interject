"""Run the four fixed RoboTwin folds or verify their inputs without an accelerator."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rules as U

OUT = Path(U.OUT)
ARGS = [
    "--loss",
    "dpo_sft",
    "--bsz",
    "2",
    "--accum",
    "8",
    "--fwd-chunk",
    "2",
    "--epochs",
    "3",
    "--select-metric",
    "top1",
    "--max-len",
    "2048",
]
FOLDS = range(U.NFOLD)
MODES = ("image", "text")


def ensure(condition, why):
    if not condition:
        raise SystemExit(str(why))


def read(path):
    ensure(path.is_file(), f"Required file missing: {path}")
    return json.loads(path.read_text())


def lock(where):
    where.mkdir(exist_ok=True, parents=True)
    handle = (where / ".lock").open("a+b")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"Already running in {where}") from None
    return handle


def hashes(paths):
    return {str(p.relative_to(OUT)): U.sha(p) for p in sorted(paths)}


def write_new(path, value):
    # Link only a complete file. Never replace another run's marker.
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("x") as f:
        json.dump(value, f, indent=2, sort_keys=True)
    try:
        os.link(tmp, path)
    finally:
        tmp.unlink()


def cpu(script, *args, **kwargs):
    subprocess.run([sys.executable, "-B", "-I", HERE / script, *args], check=True, **kwargs)


def pairs(fold):
    return OUT / "pairs" / f"f{fold}"


def run_dir(mode, fold):
    return OUT / "runs" / f"{mode}_f{fold}"


def sources():
    manifest = read(Path(U.MANIFEST))
    U.verify_source(manifest)
    return manifest


def check_fold(fold, seal=False):
    directory = pairs(fold)
    b = read(directory / "base.json")
    x = read(directory / "stats.json")["crossfit"]
    ensure(
        x["fold"] == fold and not (x["test_only"] or b["test_only"]), "Wrong fold or test inputs"
    )
    ensure(U.sha(U.MANIFEST) == b["manifest_sha256"] == x["manifest_sha256"], "Manifest mismatch")
    split, heldout = U.split()
    for side in ("train", "val"):
        tasks = set(x["tasks"][side])
        expected = {task for task, f in split.items() if (f == fold) == (side == "val")}
        ensure(tasks == expected and tasks.isdisjoint(heldout), f"Task split mismatch in {side}")
    digest = hashes([directory / "stats.json", directory / "base.json", *directory.glob("*.jsonl")])
    mark = directory / "READY.json"
    if seal:
        write_new(mark, digest)
    ensure(read(mark) == digest, f"Changed fold files in {directory}")
    return digest


def prepare():
    with lock(OUT):
        cpu("gate.py")
        for fold in FOLDS:
            p = pairs(fold)
            new = not p.exists()
            if new:
                cpu("build.py", "--fold", str(fold))
                cpu("vis_rt.py", "cover", env=dict(os.environ, RTT_DATA=str(p)))
            check_fold(fold, seal=new)
            print("READY", p, flush=True)


def validate_scores(data, scores):
    import cal_task
    from fwd_chunk import FWD

    rows, trunks, _ = cal_task.load([(str(data), str(scores))])
    ensure(rows and trunks, "Empty score or trunk table")
    ensure(
        {r["key"] for r in rows} == {f"states_val.jsonl|{i}" for i in range(len(rows))},
        "Incorrect score keys",
    )
    ensure(
        all(r.get("fwd_chunk") == FWD for r in rows), "Mismatched offline and serving chunk size"
    )


def sealed(mode, fold):
    dest = run_dir(mode, fold)
    state = read(dest / "DONE.json")
    ensure(state["mode"] == mode and state["fold"] == fold, "Mode or fold mismatch")
    ensure(state["data"] == check_fold(fold), "Fold data changed")
    files = [
        dest / "scores.jsonl",
        dest / "train_meta.json",
        dest / "final" / "lora.pt",
        dest / "final" / "lora_config.json",
    ]
    ensure(state["files"] == hashes(files), f"Changed scores or adapter in {dest}")
    validate_scores(pairs(fold), dest / "scores.jsonl")
    return state


def train(mode, fold):
    sources()
    fold_hashes = check_fold(fold)
    data = pairs(fold)
    model = Path(os.environ["SUP_MODEL"]).resolve()
    out = run_dir(mode, fold)
    with lock(out):
        if (out / "DONE.json").is_file():
            checked = sealed(mode, fold)
            ensure(checked["model"] == str(model), "Completed with a different base model")
            print("Already verified", out)
            return
        ensure(model.is_dir(), f"Set SUP_MODEL to a local Qwen3.5-4B checkpoint. Missing {model}")
        ensure(
            not any(p.name != ".lock" for p in out.iterdir()),
            f"Unsealed output in {out}. Move it aside before retrying this fold.",
        )
        env = dict(
            os.environ,
            RTT_DATA=str(data),
            VIS_MODE=mode,
            VIS_SIDE="384",
            TOKENIZERS_PARALLELISM="false",
            OMP_NUM_THREADS="4",
            PYTHONDONTWRITEBYTECODE="1",
            PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
        )
        for key in (
            "RANK",
            "WORLD_SIZE",
            "LOCAL_RANK",
            "MASTER_ADDR",
            "MASTER_PORT",
            "SUP_LOGP_IMPL",
            "VIS_RTV_GEN",
            "VPGCL_FWD_CHUNK",
        ):
            env.pop(key, None)
        for var in ("PYTHONPATH", "LD_LIBRARY_PATH"):
            if env.get("QWEN_" + var):
                env[var] = env["QWEN_" + var]
        # Keep the scheduler's device mask. The trainer uses the first visible device.
        py = [env["PY_SUP"], "-B", "-u", HERE / "vis_rt.py"]
        subprocess.run(py + ["cover"], check=True, env=env)
        with (out / "train.log").open("x") as log:
            subprocess.run(
                py + ["train", "--model", model, "--data", data, "--out", out, *ARGS],
                check=True,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        lines = (out / "train.log").read_text()
        ensure("TRAIN_END" in lines, "Trainer exited without TRAIN_END")
        ensure(
            re.search(r"train pairs kept [1-9][0-9]*, skipped without image 0", lines),
            "Expected training pairs with full image coverage",
        )
        trained = read(out / "train_meta.json")["args"]
        for name, value in zip(ARGS[::2], ARGS[1::2]):
            key = name[2:].replace("-", "_")
            ensure(
                trained[key] == (value if isinstance(trained[key], str) else int(value)),
                f"Training option changed: {name}",
            )
        final = out / "final"
        adapter = final / "lora.pt"
        ensure(adapter.is_file() and adapter.stat().st_size, "Missing final adapter")
        scores = out / "scores.jsonl"
        with (out / "score.log").open("x") as log:
            subprocess.run(
                py + ["score", model, final, scores, data / "states_val.jsonl"],
                check=True,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        validate_scores(data, scores)
        files = [scores, out / "train_meta.json", adapter, final / "lora_config.json"]
        ensure(check_fold(fold) == fold_hashes, "Data changed during training")
        sources()
        with (out / "RESULT_SHA.txt").open("x") as f:
            for path in files:
                print(U.sha(path), str(path), file=f)
        write_new(
            out / "DONE.json",
            dict(fold=fold, mode=mode, data=fold_hashes, model=str(model), files=hashes(files)),
        )
        sealed(mode, fold)
        print("TRAINED AND SCORED", out)


def calibrate(mode):
    sources()
    dest = OUT / "runs" / f"pool_{mode}"
    with lock(dest):
        states = [sealed(mode, fold) for fold in FOLDS]
        ensure(len({x["model"] for x in states}) == 1, "Different base model roots")
        runs = []
        for fold in FOLDS:
            runs.extend(["--run", pairs(fold), run_dir(mode, fold) / "scores.jsonl"])
        cal = dest / "cal.json"
        cpu("cal_task.py", "run", "--out", cal, *runs)
        info = read(cal)
        ensure(not info["TEST_ONLY"] and info["n_tasks"] == 40, "Incomplete calibration")
        ensure(
            info["adapters_sha256"] == [U.sha(run_dir(mode, f) / "final/lora.pt") for f in FOLDS],
            "Adapter fingerprint mismatch",
        )
        with (dest / "sensitivity.txt").open("x") as report:
            cpu("cal_task.py", "sensitivity", "--cal", cal, stdout=report)
        print("Threshold", info["tau"], "fold-0 adapter", run_dir(mode, U.DEPLOY_FOLD) / "final")
        if float(info["tau"]) == float("inf"):
            print(
                "No threshold passed the joint bound. The selected policy continues uninterrupted."
            )


def main():
    if not __debug__:
        raise SystemExit("Use ordinary Python without -O.")
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("plan", help="show the fixed split and recipe")
    sub.add_parser("prepare", help="check 160 units and write the four folds")
    t = sub.add_parser("train", help="train and score one fold")
    t.add_argument("mode", choices=MODES)
    t.add_argument("fold", type=int, choices=FOLDS)
    c = sub.add_parser("calibrate", help="pool four disjoint score tables")
    c.add_argument("mode", choices=MODES)
    a = p.parse_args()
    if a.action == "plan":
        cpu("rules.py")
        print("Collection", U.SRC, "\nOutput", OUT)
        print("Recipe", *ARGS)
        print(
            "Calibration",
            U.OUTCOME,
            U.BOUND,
            "500 task bootstrap draws, deployment fold",
            U.DEPLOY_FOLD,
        )
    elif a.action == "prepare":
        prepare()
    elif a.action == "train":
        train(a.mode, a.fold)
    else:
        calibrate(a.mode)


if __name__ == "__main__":
    main()
