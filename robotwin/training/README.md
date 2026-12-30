# Train and calibrate a RoboTwin supervisor

The training question is whether a Qwen3.5-4B supervisor can choose an intervention with a reliable benefit over continuing. Each training example compares possible actions from a single saved state. A held-out fold supplies scores for calibration. The [independent timing study](../query_timing/README.md) tests a fixed motion rule with a frozen LingBot-VLA policy and runs without Qwen.

## Verify the paper result on CPU

From the repository root, use Python 3.10 or later, NumPy and Bash on Linux.

```bash
bash robotwin/training/run.sh plan
python3 -I -B tests/test_robotwin_fit.py
```

The test reconstructs the decision from the [compact checkpoint records](../../analysis/evidence/pool_bins.json) using the same weighting and threshold selector as training. It checks trained and base-model scores in image and text mode, plus the pointwise diagnostic. For the full sensitivity table run `python3 reproduce.py`.

**Paper result.** No finite threshold had a positive simultaneous lower bound. The rule returned `inf` in both modalities, so the chosen policy keeps executing the original VLA. The same criterion applied to the base scores also returned `inf`. Choosing the best threshold after looking at held-out robot episodes would answer a different question.

## Rebuild the four folds

Use the [RoboTwin setup](../README.md#setup) for simulation and the [Qwen environment](../../docs/install.md) for the trainer. Set `PY_NODE` to a Python installation with NumPy and `PY_SUP` to the Python executable with PyTorch and Qwen3.5 support. Put the base model at `checkpoints/Qwen3.5-4B` or set `SUP_MODEL` to its absolute path. Use a fresh output folder per reconstruction. The repository carries the job list, split and compact evidence. You supply the simulator assets, weights and new branch collection.

```bash
# Skip collection when the complete generation directory is already available.
bash robotwin/collect/run_collect.sh
bash robotwin/training/run.sh prepare
```

The default collection is `$RT_DATA/gen_vpg`. Set `RT_GEN_DIR` to use a different root. Use `RT_GEN_EXTRA` only for a second folder containing complete replacement units. Keep these settings unchanged for all stages. The gate checks 160 units against [jobs.csv](../collect/jobs.csv), requires complete lines and two attempts for every available action, and validates head, left and right camera images. Allow five minutes after the last generation write before preparing the folds. It rejects duplicate or missing units, recently changed files and changed identities. The gate records hashes of the code and input files. Later commands stop on a mismatch.

The split groups related task families. Each model trains on 30 tasks, then scores every checkpoint from the other 10. A further ten task identities in [split.json](../split.json) never enter training or calibration.

| Fold | Training pairs in the paper | Validation checkpoints |
| --- | ---: | ---: |
| 0 | 1,572 | 206 |
| 1 | 1,431 | 185 |
| 2 | 1,470 | 242 |
| 3 | 1,341 | 282 |

Training sets overlap. Validation checkpoints occur once. The archived collection contained **1,841 trunks, 1,622 plain successes, 915 checkpoints and 2,745 camera images**. On the original collection, this portable preparation reproduced all 44 JSONL tables record by record. The archived image and text score files reproduced both original threshold decisions. New simulator runs can give different counts.

## Compare training and deployment inputs

After `prepare`, run [the input check](../tests/check_supervisor_inputs.py) on CPU in the Qwen environment. Keep the original generation files and images in place. This test needs a local Qwen processor and the four prepared folds. It constructs the same request the client sends to the supervisor. A recorder captures the input immediately before scoring, so the test runs without loading model weights.

```bash
set -e
. robotwin/env.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VIS_SIDE=384
for mode in image text; do
  for fold in f0 f1 f2 f3; do
    "$PY_SUP" -B robotwin/tests/check_supervisor_inputs.py "$fold" --mode "$mode"
  done
done
```

For each modality, the four runs checked prompt tokens on 915 validation checkpoints and 5,814 training pairs, counting overlapping training folds separately. For validation the action order and response tokens matched. Both responses of each training pair were present in the menu. The image tensors matched element by element. Input agreement alone says nothing about which action the supervisor will choose.

## Fit new adapters and score each validation fold

Run on a compatible accelerator within the device allocation for your job. The launcher respects the existing device mask. The reference fit uses BF16, 384-pixel images, LoRA rank 32, scale 64, dropout 0.05, learning rate 0.0001, seed 0, and a DPO objective with a supervised term. Each update accumulates eight batches of two preference pairs. The training forward pass processes two responses at a time.

```bash
set -e
for mode in image text; do
  for fold in 0 1 2 3; do
    bash robotwin/training/run.sh train "$mode" "$fold"
  done
  bash robotwin/training/run.sh calibrate "$mode"
done
```

The last epoch (3) supplies the adapter, regardless of intermediate validation metrics. Independent folds can use separate allocations. Each fold writes a log, a final adapter and a score for every validation checkpoint, including ties. Scoring and serving use four menu lines per forward pass and the same ordered FP32 sum of token log probabilities. The trainer keeps the differentiable sum. The code verifies score keys, actions, record identities, adapter hashes and fold coverage before pooling. A completed fold is checked on reuse. If a run stops partway, preserve its directory and move it aside before retrying that fold.

## Read the calibration

The calibration also writes the secondary comparisons to `sensitivity.txt`. The default root is `$RT_DATA/crossfit`. Set `RT_FIT_DIR` before preparing data to use another root. For image mode, read the following files.

| File under that root | Contents |
| --- | --- |
| `manifest.json` | Unit sources and input hashes |
| `pairs/f0/states_val.jsonl` | Validation menus and outcomes for fold 0 |
| `runs/image_f0/final/` | Fixed adapter for deployment |
| `runs/image_f0/scores.jsonl` | Per-action log probabilities with and without the adapter |
| `runs/pool_image/cal.json` | `tau` for the trained supervisor and `tau_untrained` for the base model |

At each checkpoint the gate compares the strongest eligible action to continuing. The trained score is the change in log probability induced by the adapter. Use the first margin strictly above the threshold, with at most one intervention per episode. Calibration uses repeats 0 and 1, 500 task bootstrap draws and a simultaneous lower bound over the candidate thresholds. Trunks without a checkpoint count toward the denominator. For trunks omitted by the generation quota see [the weighting amendment](RULES_AMENDMENT_1.md) and [the original rules](../THRESHOLD_RULE.md).

To evaluate a new finite threshold, first run `bash robotwin/closed_loop/run_plain.sh`. Then pass the pooled threshold and the fold-0 adapter to the [supervisor launcher](../closed_loop/run_supervisor.sh). With `inf`, the plain policy implements the selected decision directly.

```bash
. robotwin/env.sh
fit="${RT_FIT_DIR:-$RT_DATA/crossfit}"
tau="$("$PY_NODE" -c 'import json,sys; print(json.load(open(sys.argv[1]))["tau"])' "$fit/runs/pool_image/cal.json")" || exit 1
if [ "$tau" = inf ]; then
  echo "The calibrated policy continues without a reset."
else
  VIS_MODE=image UNI_TAU="$tau" CL_ADAPTER="$fit/runs/image_f0/final" \
    bash robotwin/closed_loop/run_supervisor.sh
fi
```

The paper tables can be recomputed without new model training. Exact checkpoint bytes and identical simulator trajectories can depend on hardware, libraries and planner builds.
