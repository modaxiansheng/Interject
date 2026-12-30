# How the threshold tau is chosen

At a checkpoint the supervisor scores every action in the menu. The score of an action is `logp(adapter) - logp(base model)`. The margin is the best score of an action other than *continue* minus the score of *continue*. The supervisor interrupts the policy only if the margin is above tau, at most once per episode. `tau = inf` means that it never interrupts, which is the plain policy.

Tau is never chosen on test episodes. There is a simple rule for a single model, and a rule for the final LIBERO-PRO supervisor, which was fixed in writing before the results it uses existed. A third section covers the untrained control arm.

## Simple rule (`libero_pro/gate/calibrate.py`, `cal2.py`)

- **Value of a threshold t:** success rate of the chosen action minus success rate of *continue*, at the first checkpoint of each episode whose margin is above t, and 0 if there is none.
- **Weights:** successful and failed episodes are weighted so that together they have the natural success rate of the plain policy.
- **Choice:** the t whose lower 5% bootstrap bound of the value is largest (episodes resampled, 500 draws). The bound must be above 0; otherwise tau = inf.

`cal2.py` is the same program, but the camera-based pregrasp may be chosen. `scripts/libero_pro/05_calibrate.sh` runs it.

## Rule for the final supervisor (`libero_pro/gate/final_tau.py`)

This is the rule as it was frozen. It is reworded slightly so that it can be read on its own; the short original wording is in the docstring of the script.

The rule applies to the adapter `f2_s0` of the transfer experiment (`experiments/transfer/`): fold 2, seed 0, trained on 24 of the 32 training tasks. That experiment trains one model per fold and seed; each fold leaves out 8 tasks.

**Before the change.** Item 3 of the plan of the transfer experiment said: the final model is run `f2_s0`, with tau from its own scores on the 8 left-out tasks of fold 2 "by the same rule", that is, the simple rule with tasks resampled instead of episodes. No fold or seed is picked by its result.

**When it was changed.** While 0 of the 12 runs of the transfer experiment were finished and before any result of it existed.

**Why.** The old rule takes the best of many thresholds. With exactly no effect it gives a finite tau in 51-55% of simulated worlds (600 worlds with the real structure of tasks, episodes and checkpoints), not in 5%. The new rule does so in 7-8%.

**The new rule.**

1. The decision of the transfer experiment comes first and is unchanged. If it is "not justified", tau = inf.
2. If it is "justified", tau comes from the seed-0 scores of all four folds together: 32 tasks, each scored by the model that did not train on it. Tasks are resampled, 500 draws, and the bound must hold for all thresholds together:

   `bound(t) = value(t) - q95 over the draws of max over t of (bootstrap value(t) - value(t))`

   Tau is the t with the largest bound. This bound must be above 0; otherwise tau = inf.
3. The adapter is `f2_s0`, as named before.

Outcomes (repeats 0 and 1 of every action), weights and margin are those of `experiments/transfer/analyze.py`, whose functions are imported. The tau of the old rule is printed next to it, but only reported.

**Limits.** Tau comes from four models and is applied to one of them; their margin scales may differ. The training epoch of the adapters was chosen on validation episodes of their own training tasks, never on the tasks used here.

### When is the transfer experiment "justified"?

For every fold, tau comes from the other three folds by the simple rule with tasks resampled, and the gain at this tau is measured on the 8 left-out tasks of the fold. The gains are pooled over the 32 tasks and averaged over 3 seeds. The result is "justified" only if both conditions hold:

- the lower end of the 95% interval of the pooled gain (2000 draws of the tasks) is above 0;
- the pooled gain is above that of the best rule that does not look at the state (for example, always the same action), as a point estimate.

Otherwise the recipe gets tau = inf on new tasks. "Positive, but the lower end is below 0" counts as otherwise.

## Rule for the untrained control arm (all three benchmarks)

Fixed on 2026-12-25 at 18:15, before the image calibration of RoboCasa365 was run, before any analysis of the transfer experiment (8 of 12 runs were done) and before any RoboTwin 2.0 supervisor score existed.

**Seen before writing:** the text calibration of RoboCasa365, where the same number for the untrained model is tau = inf (always acting: -10.9 points), and older LIBERO-PRO closed-loop runs of an untrained supervisor with another prompt. The rule is the one already used for the trained arm, applied to the untrained model's own scores. No threshold of the trained arm is copied.

- **Arm:** the base model without adapter; same prompt, images, menu, gate and limits (at most 3 queries, 1 intervention) as the trained arm of the image version.
- **Score:** the base model's log-probability of the text of an action. The margin is the best action other than *continue* minus *continue*.
- **Tau:** the threshold with the largest lower bound, found by the same search and code as for the trained arm of the benchmark: same states, same weights, tasks resampled, 500 draws. The bound holds for all thresholds together and must be above 0; otherwise tau = inf.
- **Once:** one calibration, no change afterwards. With tau = inf the arm never acts and equals the plain policy. It is then not run in the closed loop, and it is reported as such.

| Benchmark | Where the number comes from |
|---|---|
| RoboCasa365 | field `logp_reported_only.tau` in the `cal.json` of the image version. The name is older than this rule; the field sets this arm and nothing else |
| RoboTwin 2.0 | the same field of its pooled image calibration, implemented in [cal_task.py](../robotwin/training/cal_task.py) |
| LIBERO-PRO | step 2 of the final rule above, applied to the base-model log-probabilities in the score files of the transfer experiment (field `lb`, seed 0). Step 1 does not apply, because nothing is trained |

The decisions for the trained arm do not read these numbers.

## Running the final rule

```bash
. scripts/env.sh
python libero_pro/gate/final_tau.py selftest     # synthetic data, a few seconds

# before the results of the transfer experiment exist: write down the hash of the rule
mkdir -p "$INTERJECT_RUNS/final_tau"
sha256sum "$INTERJECT_ROOT/libero_pro/gate/final_tau.py" > "$INTERJECT_RUNS/final_tau/FROZEN.txt"

# after experiments/transfer has written its result
python libero_pro/gate/final_tau.py run          # once; writes $INTERJECT_RUNS/final_tau/final_tau.json
```

`run` refuses to start if a file listed in `FROZEN.txt` (here or in the working folder of the transfer experiment) has changed, and if a result already exists.
