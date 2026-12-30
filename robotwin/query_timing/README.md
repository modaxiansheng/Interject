# One query left

When the robot stalls at step 350 of a 700-step episode, can a supervisor still act? First-three has used its three slots. Reserve keeps the last one available. This directory contains the schedule used in the study, the live runner, and checks for the paired comparison.

[Results by task](../../docs/robotwin-query.csv) · [Study plan](study.md) · [Release data](../../analysis/evidence/independent_bins.json) · [Estimator](../../analysis/control/independent.py)

## 1. Reproduce the published comparison on CPU

Run from the repository root. Python 3.10+ and the standard library suffice for these checks.

```bash
python3 reproduce.py --query-only
python3 tests/test_query_launcher.py
bash robotwin/query_timing/run.sh --plan
```

The first command reads all 2,000 triplets, reconstructs queries and retries from motion flags, and compares the results with the 20 published task and condition rows. It checks the paired effect, its 95% interval and the two sensitivity tests. The launcher test uses synthetic rows in a temporary directory. The plan lists 600 units without running the simulator.

## 2. Trace the controller from observations

The robot executes 50 actions per chunk. It reports the motion of both end effectors and whether either gripper changed state. The detector uses net displacement in centimeters, rounded to two decimals. Both tips must move less than 1.5 cm with neither gripper changing state. No simulator failure event, future success label or language-model call enters this rule. A flag can fire during an intentional pause.

```python
from robotwin.query_timing.controller import QueryController

for schedule in ("first", "reserve"):
    q = QueryController(schedule, limit=700)
    for step in range(50, 601, 50):
        # A single illustrative stall at step 350.
        q.observe(step, 0.2 if step == 350 else 3.0, 0.4, False)
    print(schedule, q.queries, q.reset)
# first   [100, 200, 300] 0
# reserve [100, 200, 350] 350
```

Only nonterminal chunk boundaries from step 100 through H−100 are eligible. A grid point occurs every 100 steps. A stall also creates a candidate at an off-grid boundary. First-three accepts the first three candidates. Reserve accepts the first two, then waits for the first stall or the last eligible grid point. Both reset once at most, including a stall on the grid. The reset moves the robot within the current episode and consumes steps. It never restores the task or time limit.

The **query** is an admission to the full checkpoint procedure. A **motion check** only evaluates the detector. Waiting can require additional motion checks even though the maximum number of queries stays at three. With a limit of 400, both schedules necessarily make identical decisions on an identical history.

## 3. Run a live pilot

Use a dedicated single-GPU allocation with a ray-tracing capable NVIDIA Vulkan driver. Follow [RoboTwin setup](../README.md#setup) to obtain RoboTwin, its assets, cuRobo, XPolicyLab and the LingBot-VLA checkpoints. The simulation and policy use separate Python environments. The third process is the scheduler. This comparison requires no Qwen3.5 supervisor. The Qwen2.5-VL files in the policy installation are part of the policy stack.

```bash
# On a prepared machine, verify the resources first.
bash robotwin/setup/get_resources.sh
export RT_RUNS="$PWD/runs/query-pilot"
ARGS=(--task place_burger_fries --condition clean --block 0)
bash robotwin/query_timing/run.sh --plan "${ARGS[@]}"
bash robotwin/query_timing/run.sh --run "${ARGS[@]}"
bash robotwin/query_timing/run.sh --check "${ARGS[@]}" > pilot.json
```

This runs ten starts three times, using a fresh plain execution and separate First-three and Reserve executions. Only expert eligibility is cached. Compare each policy on the same accepted seeds and instructions. The log records all observed motion checks, authorized queries, resets, and final success. The launcher checks the policy file SHA-256 against [resources.tsv](../setup/resources.tsv) and binds the run to the portable source tree. The paths and source hashes therefore differ from the cluster launch. Local shader, driver, expert planner or execution differences can change individual outcomes.

### Check the two repeated blocks

The [repeat records](../tests/repeats/) cover the first clean block of `place_burger_fries` and `open_microwave`. Each block includes ten accepted starts, each executed separately under Plain, First-three and Reserve. We ran both blocks with fresh expert screening, then repeated the microwave block with the original screen. These 90 executions are separate from the 2,000 starts used to estimate the effect.

Run the [checker](../../tests/test_release_repeats.py) offline with Python 3.10 or later.

```bash
python3 -I -B tests/test_release_repeats.py
```

| Screen | Matched starts | Same outcome | Same query times | Same reset decision and timing |
| --- | ---: | ---: | ---: | ---: |
| Fresh, two tasks | 19/20 | 57/57 | 38/38 | 38/38 |
| Original, microwave | 10/10 | 30/30 | 20/20 | 20/20 |

The checker validates each start against its own expert roster and reconstructs each rule from the motion flags. It pairs by task, condition, block and seed. The plain arm makes no queries. A fresh expert call raised a planning exception on microwave seed 200004 because the target pose was missing. Seed 200012 entered the block in its place. Matching the two by position would compare different scenes. We exclude them from agreement rates and report both unmatched seeds.

To test your own run, follow the pilot above for both tasks with a fresh `RT_RUNS`. Save the `--check` outputs as `place_burger_fries.json` and `open_microwave.json` in a new export directory. Adjust the path below.

```bash
export REPEATS="$PWD/exports"
python3 tests/test_release_repeats.py --fresh-only --directory "$REPEATS"
```

To hold expert screening fixed, use the following commands on a prepared machine. The first command below the export creates a **new** run directory containing only the original clean microwave eligibility and scene metadata. It verifies their SHA-256 digest. The run executes all three policies again without reading saved policy outputs.

```bash
set -e
export RT_RUNS="$PWD/runs/microwave-fixed"
python3 -I -B tests/test_release_repeats.py --prepare-fixed-run "$RT_RUNS"
ARGS=(--task open_microwave --condition clean --block 0)
bash robotwin/query_timing/run.sh --run "${ARGS[@]}"
bash robotwin/query_timing/run.sh --check "${ARGS[@]}" > "$REPEATS/open_microwave_fixed.json"
python3 tests/test_release_repeats.py --directory "$REPEATS"
```

A zero reset step means the robot kept going. The fixed comparison requires the original set of starts. The fresh comparison reports changes in screening separately from differences in execution.

## 4. Re-run the full independent study

```bash
export RT_RUNS="$PWD/runs/query-full"
bash robotwin/query_timing/run.sh --run
bash robotwin/query_timing/run.sh --check > new-starts.json
python3 -m pip install -r requirements/analysis.txt
python3 reproduce.py --from-run new-starts.json --out runs/new-estimates.json
```

Use a fresh directory for every changed build. To resume an interrupted run, use the same directory, sources and command. Several isolated single-GPU jobs may share this directory on a filesystem with atomic hard links. Each job needs a distinct `RT_NODE_NAME` and local working directory. Set `VC_SIMS` to 1, 2 or 3 per job. The full check requires 600 completed units, each with ten rows, and refuses a wrong digest, invalid pairing, guard mismatch or rollout error. Run the check after all jobs exit. The estimator writes new results separately from the paper evidence.

### Design and interpretation

Each of ten held-out task identities has 100 clean and 100 randomized starts. The tasks were already used to design the rule. The independent unit here is a fresh start. For each task and condition, block b runs the first ten evaluable expert-approved seeds beginning at 100000 × (b + 2), for b from 0 through 9. Both treatment arms receive the same ordered list from the plain run. A gain is a Reserve-only success and a loss is a First-three-only success.

Average the paired differences first **within task** and then across tasks. The primary interval is a two-sided Student interval on nine degrees of freedom. The exact task sign-swap and paired episode tests answer different questions. The latter ignores clustering. The [mechanism](mechanism.md) and [short-horizon](short_tasks.md) diagnostics were specified after launch, before looking at outcomes. They are secondary to the full ten-task contrast. The development replay and the original 2,000 paired starts are separate studies.

### Files

| File | Role |
| --- | --- |
| [query_schedule.py](query_schedule.py) | Exact admission function and seed offsets used on the cluster |
| [controller.py](controller.py) | Standalone observation adapter for the illustration |
| [q_worker.py](q_worker.py) | Connects the clock to the existing guarded simulator and retry rule |
| [q_node.py](q_node.py), [identity.py](identity.py) | Plan, verify weights, dispatch units and resume |
| [check_run.py](check_run.py) | Check fresh raw rows and export de-identified triplets |
| [verify.py](verify.py) | Rebuild the published comparison from the released records with Python alone |
