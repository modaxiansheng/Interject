"""Reconstruct the post-study RoboTwin checks. Repeats never enter the estimates."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
BLOCKS = ROOT / "robotwin/tests/repeats"
STUDY = ROOT / "analysis/evidence/independent_bins.json"
TASKS = ("place_burger_fries", "open_microwave")
sys.path.insert(0, str(ROOT))
from robotwin.query_timing.verify import replay  # noqa: E402
from robotwin.query_timing.query_schedule import offset  # noqa: E402


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def index_block(data, prefix):
    """Validate the ordinal against its own roster before pairing by seed."""
    expert = [x for x in data["expert"] if tuple(x[:3]) == prefix]
    assert len(expert) == 1
    verdicts = expert[0][3]
    assert verdicts[-1] == "accepted"
    accepted = [offset(prefix[2]) + i for i, status in enumerate(verdicts) if status == "accepted"]
    rows = [r for r in data["starts"] if (r["task"], r["condition"], r["block"]) == prefix]
    assert len(accepted) == len(rows) == 10
    by_seed = {r["seed"]: r for r in rows}
    assert len(by_seed) == 10 and sorted(by_seed) == accepted
    for i, seed in enumerate(accepted):
        assert by_seed[seed]["index"] == i
    return verdicts, by_seed


def check_block(raw, pilot, name, frozen=False):
    assert pilot["tasks"] == raw["tasks"]
    assert len(pilot["expert"]) == 1 and len(pilot["starts"]) == 10
    prefix = (raw["tasks"].index(name), "clean", 0)
    roster, original = index_block(raw, prefix)
    fresh, repeated = index_block(pilot, prefix)
    if frozen:
        assert fresh == roster, "the fixed expert cache changed"
    shared = sorted(original.keys() & repeated.keys())
    assert shared, "no common starts"
    stats = dict(starts=len(shared), outcomes=0, queries=0, resets=0, exact_triplets=0)
    stats["original_only"] = sorted(original.keys() - repeated.keys())
    stats["repeat_only"] = sorted(repeated.keys() - original.keys())
    stats["screen_changes"] = [
        [offset(prefix[2]) + i, a, b] for i, (a, b) in enumerate(zip(roster, fresh)) if a != b
    ]
    for seed, row in repeated.items():
        ref = original.get(seed)
        if ref is not None:
            assert ref["limit"] == row["limit"]
            # A change in expert eligibility shifts later ordinals, but not their RNG keys.
            stats["exact_triplets"] += dict(row, index=ref["index"]) == ref
        for arm in ("plain", "first", "reserve"):
            trial = row[arm]
            assert not trial["error"] and trial["y"] in (0, 1)
            if arm == "plain":
                assert not trial["queries"] and not trial["reset"]
            else:
                reset, queries = replay(arm, trial, row["limit"])
                assert (reset, queries) == (trial["reset"], trial["queries"])
                assert queries == [step for step, _, selected in trial["ticks"] if selected]
            if ref is None:
                continue
            prior = ref[arm]
            assert not prior["error"]
            stats["outcomes"] += trial["y"] == prior["y"]
            if arm != "plain":
                stats["queries"] += trial["queries"] == prior["queries"]
                # A zero reset step means the policy continued without a reset.
                stats["resets"] += trial["reset"] == prior["reset"]
    return stats


def summarize(directory, fixed=True):
    if not __debug__:
        raise RuntimeError("Run without -O to keep all checks enabled")
    raw = read(STUDY)
    assert len(raw["starts"]) == 2000
    details = {name: check_block(raw, read(directory / (name + ".json")), name) for name in TASKS}
    total = {k: sum(row[k] for row in details.values())
             for k in ("starts", "outcomes", "queries", "resets", "exact_triplets")}
    output = dict(n=3 * total["starts"], n_rules=2 * total["starts"], attempted=60,
                  **total, by_task=details)
    if fixed:
        data = read(directory / "open_microwave_fixed.json")
        output["fixed"] = check_block(raw, data, "open_microwave", frozen=True)
    return output


# Only scene metadata and eligibility from the first clean microwave block.
# Each item gives the microwave asset variant at the corresponding candidate
# seed. None means the expert raised the planning exception below. No policy
# outputs, motion data or actions are required to reconstruct this screen.
VARIANTS = (None, 1, 1, 0, 0, 1, 0, 0, None, 0, 0, 1)
SCREEN_SHA256 = "91f45b62ff7ad1d5dc3a3bc05dfd573af72aaf0391134ec8d776b7d61047dc0c"


def fixed_screen():
    rows = []
    for i, variant in enumerate(VARIANTS):
        ok = variant is not None
        info = None
        if ok:
            info = {
                "cluttered_table_info": [],
                "texture_info": {"wall_texture": None, "table_texture": None},
                "info": {"{A}": f"044_microwave/base{variant}", "{a}": "left"},
            }
        why = None if ok else "expert_error: AssertionError('target_pose cannot be None for move action.')"
        row = dict(key=f"open_microwave|demo_clean|{offset(0)+i}", ok=ok, why=why, info=info)
        rows.append(json.dumps(row) + "\n")
    data = "".join(rows).encode("utf-8")
    if hashlib.sha256(data).hexdigest() != SCREEN_SHA256:
        raise ValueError("Unexpected microwave screen digest")
    return data


def prepare_fixed_run(root):
    data = fixed_screen()
    root.mkdir(parents=True, exist_ok=False)
    cache = root / "query_timing/cache/plain.0.clean.open_microwave.jsonl"
    cache.parent.mkdir(parents=True, exist_ok=False)
    with cache.open("xb") as f:
        f.write(data)
    return cache


def check_screen():
    screen = [json.loads(line) for line in fixed_screen().splitlines()]
    original = read(STUDY)
    i = original["tasks"].index("open_microwave")
    roster, _ = index_block(original, (i, "clean", 0))
    assert [("accepted" if row["ok"] else "other_error") for row in screen] == roster


def test_archived_repeats():
    check_screen()
    actual = summarize(BLOCKS)
    assert actual == read(BLOCKS / "expected.json"), actual


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--directory", type=Path, help="Compare new pilot JSON exports with the study")
    cli.add_argument("--fresh-only", action="store_true", help="Do not require a fixed-cache rerun")
    cli.add_argument("--prepare-fixed-run", type=Path, metavar="NEW_RT_RUNS",
                     help="Create only the original microwave screening cache in a new run directory")
    args = cli.parse_args()
    if args.prepare_fixed_run is not None:
        if args.directory is not None or args.fresh_only:
            cli.error("--prepare-fixed-run cannot be combined with a comparison")
        if args.prepare_fixed_run.exists():
            cli.error("choose a new run directory to protect existing files")
        print(prepare_fixed_run(args.prepare_fixed_run), SCREEN_SHA256)
        sys.exit(0)
    check_screen()
    report = summarize(args.directory or BLOCKS, fixed=not args.fresh_only)
    if not args.directory and not args.fresh_only:
        assert report == read(BLOCKS / "expected.json")
    print(json.dumps(report, indent=2))
