# Reproducing the experiments

## Start from the paper

In a clean clone, run the following commands from the repository root.

```bash
python3 reproduce.py --query-only
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements/analysis.txt
python3 reproduce.py
```

The first command checks the query schedule and paired test with Python 3.10+ alone. The full command verifies the [analysis sources and data](../analysis/) against the [standalone archive](analysis.zip) and its SHA-256 manifest. It runs the estimators in a temporary directory, compares numerical results with the archived values, and checks the generated report against [NUMBERS.md](../results/NUMBERS.md). The output is `runs/RESULTS.md`. Choose `--out NEW_FILE` if that file contains a different report.

| Question | Input and executable |
| --- | --- |
| How often does a robot recover on its own? | [Checkpoint and continuation analyses](../analysis/README.md) |
| How does a fixed supervisor transfer? | [LIBERO-PRO transfer study](../experiments/transfer/) |
| What does the stall rule change over an episode? | [Three-benchmark totals](../results/NUMBERS.md) |
| Does delaying the last query help? | [2,000 fresh starts](../analysis/evidence/independent_bins.json), [estimator](../analysis/control/independent.py), [simulation instructions](../robotwin/query_timing/README.md) |

The CPU analysis uses de-identified sufficient statistics and paired records, including all query timings in the independent test. It does not run a simulator. For an independent implementation check, install [test dependencies](../requirements/tests.txt) and run `python3 tests/run_all.py --slow`.

## Generate new trajectories

Use [install.md](install.md) and the benchmark-specific setup guides. Commands below start at the repository root after `. scripts/env.sh`. The release adapts the original experiment drivers to a portable tree. New data collection can vary with simulation, planner builds and numerical execution. Model weights, external assets, complete training buffers and trained adapters are separate dependencies. The portable training recipes do not guarantee a byte-identical checkpoint.

**Rule for all comparisons:** conditions that are compared run on one kind of machine with one renderer. The simulators and policies are not bit-identical across GPUs, drivers and render libraries.

## LIBERO-PRO

`data/` and `runs/` stand for `$INTERJECT_DATA` and `$INTERJECT_RUNS`. The scripts are in `scripts/libero_pro/`.

| Step | Script | Input | Output | GPU memory |
|---|---|---|---|---|
| 1 | `01_evaluate_policy.sh` | policy weights, task files | `runs/full_official/out_*.jsonl`, `data/jobs_full.csv` | 10 GB planned per process; 7.1 GiB measured |
| 2 | `02_collect_branches.sh` | step 1, Qwen3.5-4B | `data/gen_vis2/`, `data/gen_visr/` with `img/` | about 23 GB for the two servers, plus 10 GB planned per process |
| 3 | `03_build_pairs.sh` | step 2 and the reference build | `data/pairs_vis2/` | CPU |
| 4 | `04_train_supervisor.sh` | step 3, the images of step 2 | `runs/lpv2_image/best_val/` | about 12 to 13 GB |
| 5 | `05_calibrate.sh` | step 4 | `runs/lpv2_image/scores.jsonl`, `tau.txt` | one GPU; not recorded |
| 6 | `06_closed_loop.sh` | adapter and tau | `runs/closed_loop/<name>/<arm>/out_*.jsonl` | planned: 14,000 MiB supervisor, 12,000 MiB localiser, 10,000 MiB per worker |

### 1. Evaluate the plain policy

```bash
bash scripts/libero_pro/01_evaluate_policy.sh
```

16 cells (4 suites x 4 perturbations), 10 tasks each, 50 episodes per task: 8,000 episodes. The table is written by `libero_pro/make_eval_table.py`.

### 2. Collect branches

```bash
POOL=reseed   bash scripts/libero_pro/02_collect_branches.sh     # new seeds, tasks that are not held out -> gen_vis2
POOL=official bash scripts/libero_pro/02_collect_branches.sh     # unused evaluation episodes of the same tasks -> gen_visr
```

At a checkpoint the simulator state is saved; from this one state every action (continue, retry, rephrase, subgoal, pregrasp) runs to the end of the episode twice. If the success rates of the actions are not all the same, more runs are added, up to four per action (two for further candidates of the same type). The episodes of the second command must be left out when results on all 8,000 episodes are reported (`--exclude-ids` in step 6).

The job tables depend on which episodes succeed in step 1, so on another machine they contain other trunks than ours.

### 3. Build the preference pairs

The task split and the pair rule come from a reference build, `data/pairs_v1/` and `data/split_v1.json`. The original build is not distributed. This writes an empty one with the same rule and the same held-out tasks; new trunks are then divided into training and validation by a hash of their id, so that split differs from ours.

```bash
"$PY" - <<'PY'
import json, os
D = os.environ["INTERJECT_DATA"]; os.makedirs(D + "/pairs_v1", exist_ok=True)
hold = json.load(open(os.environ["INTERJECT_ROOT"] + "/splits/libero_pro_holdout_tasks.json"))["holdout_tasks"]
args = {"label": "cap", "margin": 0.5, "min_conf": 0.85, "pair_weight": "conf", "k1": 2, "flip_margin": 0.75, "flip_min_n": 4, "max_pairs_per_state": 6, "flip_dist": 0.03,
        "holdout_frac": 0.2, "holdout_mode": "stratified", "val_frac": 0.2, "split_seed": 0, "val_mode": "stratified", "min_step": 1, "min_left": 80}
json.dump({"holdout_tasks": hold, "args": args}, open(D + "/pairs_v1/stats.json", "x"))
json.dump({"split": {}, "hold": hold, "args": args}, open(D + "/split_v1.json", "x"))
for kind in ("pairs", "groups"):
    for split in ("train", "val", "test_unseen"): open("%s/pairs_v1/%s_%s.jsonl" % (D, kind, split), "x").close()
PY
bash scripts/libero_pro/03_build_pairs.sh
```

A pair is kept if the two success rates differ by at least 0.5 and the probability that the better action is really better (Beta(1,1) prior) is at least 0.85. See [data_format.md](data_format.md).

### 4. Train the supervisor

```bash
bash scripts/libero_pro/04_train_supervisor.sh image     # with the two camera images
bash scripts/libero_pro/04_train_supervisor.sh text      # the same without images
```

Qwen3.5-4B with LoRA (rank 32), loss = DPO + 0.2 x SFT. `best_val/` is the checkpoint with the best validation result. A stopped training run starts again from the beginning. `train.log` must report 0 pairs skipped without an image.

### 5. Choose tau

```bash
bash scripts/libero_pro/05_calibrate.sh image            # the value "tau*" is in runs/lpv2_image/tau.txt
```

This simple rule uses the validation episodes of the training tasks, not new tasks. It weights successful and failed episodes to the success rate of the plain policy. Set `BASE_SUCCESS` to your own result of step 1: the default 0.52 is the value the original script used, not the 58.9% of the full evaluation.

`tau* inf` means that no threshold has a reliable gain; the supervisor then never interrupts. The stricter rule for the final supervisor needs the transfer experiment below: [threshold_rule.md](threshold_rule.md).

### 6. Closed loop

```bash
VCL_RUN=eval VCL_JOBS=data/jobs_full.csv VCL_TABLE=official VCL_TAU=<tau> VCL_ADAPTER=runs/lpv2_image/best_val \
  VCL_ARMS="plain sup" bash scripts/libero_pro/06_closed_loop.sh

R=runs/closed_loop/eval
python libero_pro/closed_loop/cl_vpg.py compare --base "$R/plain/out_*.jsonl" --ours "$R/sup/out_*.jsonl" \
  --holdout-from "$INTERJECT_DATA/pairs_v1" --exclude-ids "$INTERJECT_DATA"/gen_vis*/out_*.jsonl
```

Always run the arm `plain` in the same call. Its simulator runs in the same process as in the supervisor arm, which is not the case in step 1. The main comparison is the held-out tasks (1,600 episodes). `libero_pro/closed_loop/jobs_pilot.csv` is a smaller table of held-out tasks with other seeds (`VCL_TABLE=pilot`).

## Experiments on LIBERO-PRO

| Question | Protocol, fixed before the runs | Commands |
|---|---|---|
| When does interrupting help or harm? | - | `python experiments/when_to_interrupt/effects.py runs/effects LP`, `python experiments/when_to_interrupt/gain_cost.py --bench LP` (`RC` for RoboCasa365; `effects.py` also takes `RT`) |
| Does same-state contrast train a better supervisor than success labels without contrast? | `experiments/training_signal/PROTOCOL.md` | `run.sh heldout`, `data`, `freeze`, `all`, `analyze` |
| Does the supervisor know when to interrupt on new tasks? | `experiments/transfer/PROTOCOL.md` | `run.sh data`, `freeze`, `all`, `analyze` |
| Do object positions in the prompt help on new tasks? (diagnosis) | `experiments/object_positions/PROTOCOL.md` | `run.sh data p1`, `freeze`, `all p1`, `analyze` |

Order: steps 1 to 4 first, then training signal (`data` and `freeze` are enough), transfer, object positions. `freeze` writes hashes of code and data; the runs and the analysis stop if one of the files changes. The training-signal experiment has 51 training runs, the other two 12 runs per version. For one transfer run the protocol estimates about 4.7 to 5.1 hours on one 80 GB data-centre GPU.

`folds.json`, `raw_index.jsonl` and `heldout_jobs.csv` in these folders belong to our branch data. With newly collected data, `data` stops or gives other sets; see the protocols.

The recorded outputs of the first row are in `results/`. The underlying training buffers are not included.

## RoboCasa365

See [robocasa365/README.md](../robocasa365/README.md) and `robocasa365/PROTOCOL.md`.

```bash
bash robocasa365/setup/setup.sh
bash robocasa365/collect/run_collect.sh
bash robocasa365/pairs/build_folds.sh
for f in 0 1 2 3; do bash robocasa365/train/train.sh image $f; done
bash robocasa365/train/calibrate.sh image
# closed loop: command in robocasa365/README.md
```

In our run the calibration gave tau = inf for the image version, the text version and the untrained model ([record](../results/robocasa365_calibration.txt)).

The renderer needed a correction (`robocasa365/render_fix_rc.py`). Results made without it are not comparable.

## RoboTwin 2.0

For a paired pilot or a new 6,000-episode test, follow [Query timing](../robotwin/query_timing/README.md). For general collection, pair construction and the supervisor server, see [robotwin/README.md](../robotwin/README.md). For the trained supervisor, see [Four-fold training and calibration](../robotwin/training/README.md). Use `bash robotwin/training/run.sh plan` to inspect the recipe and `python3 tests/test_robotwin_fit.py` to check both threshold decisions against the compact records. The learned gate selected uninterrupted execution in both modalities.
