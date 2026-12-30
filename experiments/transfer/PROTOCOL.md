# Transfer: leave-tasks-out test of the pilot recipe, inside the 32 training tasks (offline, LIBERO-PRO)

> **This is an English translation of the original protocol** (English with a Chinese summary; written before any of the 12 models was trained). Every rule, number, date and later change is kept.
> Only names were changed: internal folders, scripts, job and machine names are replaced by the names of this repository or by a description, and the commands are those of this repository.
> The checks describe the day they were made; files in `logs/` and the smoke and parity folders that they mention are not part of the release.
> Working folder: `$INTERJECT_RUNS/transfer`. The threshold rule for the final model (item 3 of the changes at the end) was later replaced, before any result existed; see `docs/threshold_rule.md`.
> The power table was computed with `analyze.py` before the changes listed at the end; `power.py` does not run with the released `analyze.py`.

**This analysis was designed on 2026-12-25 AFTER seeing the negative result of the closed-loop pilot** (400 pairs on the 8 held-out base tasks: 213 -> 191 successes, -5.5 points) and after a diagnosis of that result.
It is a follow-up check of the same recipe, not a pre-planned test. It is fixed (FROZEN.txt) before any of its 12 models is trained.

Question: does the pilot recipe (Qwen3.5-4B LoRA, two camera images, dpo_sft on same-state branch outcomes, all actions), trained on 24 tasks, know WHEN to intervene on 8 tasks it never saw?

## Held-out rule
10:0 10:4 goal:2 goal:6 object:0 object:4 spatial:3 spatial:7 have no role here: not in training, validation, checkpoint choice, tau, blind rules, base rate or test. Every row is checked on its base task, recomputed from suite + task number, task_key and trunk id (`lto_common.base_task`), when the data are built, before every training and in the analysis.
Neither the branches of the held-out tasks (`gen_ho`) nor the pilot records are read. The image index that the scorer builds (file names per trunk id) covers all branch records, held-out ones included; no row that uses them exists here.

## Design
- Folds 2-5 of the training-signal experiment (`folds.json`, copied): 8 tasks each, 2 per suite, 32 in all.
- Training for fold f: the pilot's own trainer and command line (`lto.py` imports vis_sup_lpv.py / train_sup.py); only --data, --out, --seed differ, and train_meta.json is compared with the pilot's after training and again in the analysis. Steps as in train_sup: ceil(ceil(pairs / 2) / 8) x 3 epochs.
- Pairs: the existing builder is run again on the branch records of the other 24 tasks; its output is byte-identical to the rows of these tasks in pairs_vis2. Original train / validation trunk split.
- Checkpoint: the original rule (epoch 1, 2 or 3 by top1 on the outcome-filtered validation groups, ties -> lower regret, then earlier), on validation trunks of the 24 tasks only.
- Scored: ALL states of the 8 left-out tasks (train and validation trunks, whether or not the actions differ in outcome), and all states of the validation trunks of the 24 tasks.
- Seeds 0, 1, 2; 12 runs, seed 0 of all folds first.

| fold | training pairs | steps | validation groups (checkpoint) | validation states / trunks | left-out states / trunks (success / failure) |
|---|---|---|---|---|---|
| 2 | 2261 | 426 | 104 | 258 / 121 | 402 / 190 (84 / 106) |
| 3 | 2130 | 402 | 116 | 276 / 128 | 404 / 181 (82 / 99) |
| 4 | 2180 | 411 | 123 | 307 / 141 | 402 / 190 (86 / 104) |
| 5 | 2333 | 438 | 119 | 287 / 132 | 405 / 188 (70 / 118) |

## Decision rule (analyze.py `primary`, fixed before training)
1. For fold f and seed s: tau = the calibrate.py rule (largest 5% bootstrap bound of the value, must be > 0, else inf) with TASKS resampled instead of trunks, on the out-of-task scores of the other three folds at the same seed.
2. The gain at that tau is assessed on fold f: success(chosen) - success(continue) at the first checkpoint above tau, one intervention per episode. Pooled over 32 tasks, mean of 3 seeds, 95% interval from 2000 draws of the tasks.
3. **A new closed-loop pilot is justified only if the lower bound is > 0 AND the pooled gain is above the best state-blind rule** (one constant action; one action per trigger; one action per "looks stalled" flag; one per perturbation type; one per perturbation type x stalled flag; each chosen on the other three folds; "never intervene" = 0 is always included), as a point estimate.
4. **Otherwise this recipe gets tau = inf on new tasks and there is no new closed-loop pilot.** "Positive but the bound is below 0" counts as otherwise.

Weights: stored trunks were chosen by quota (322 successes, 427 failures), so inside each fold successful trunks share the natural success rate and failed ones the rest; every fold weighs 1. Natural rate = **0.601875** = 3852 / 6400 plain episodes of the official protocol on the 32 training tasks ($INTERJECT_RUNS/full_official, same policy weights as the branch data; by fold 0.619 / 0.635 / 0.601 / 0.553). The old 0.52 and each fold's own rate are sensitivity results. 79 of the 3852 successes ended by step 60, where the supervisor never acts; this is not corrected.

Repeats: success = mean of repeats 0 and 1, which every action has; repeats 2-3 were added only where the first two made the state look interesting, so including them would bias the average. Out of task, tau and blind rules are chosen on other tasks than those assessed, so no outcome is used both to choose and to assess. For the in-task gain three numbers are given: apparent (optimistic), tau chosen without the assessed task, and tau chosen on one repeat and assessed on the other. The checkpoint was chosen on the same validation trunks, so the last two are still slightly optimistic.

Reported, never deciding: gain with a tau chosen in task (tasks resampled; trunks resampled as in the pilot); AUC of the margin for "continue fails" in and out of task; gains by action, stalled / not stalled, trigger, first / later checkpoint, fold, task, seed; in-task gain of the same models and the generalisation gap; number of runs with tau = inf; tau 0 and always intervene; other base rates; all repeats.

## What may and may not be concluded
- Passing would mean: on these 32 tasks, offline, the recipe transfers across tasks well enough to be worth a new closed-loop pilot. It would NOT show a closed-loop gain, would not undo the negative pilot, and a second run on the same 8 held-out tasks would have to be disclosed as a second look.
- Not passing would mean: no evidence that this recipe helps on new tasks; it is used with tau = inf (= plain policy). It would not prove that contrastive training in general cannot transfer. A small gain can be missed (power below).
- A large in-task gain together with no out-of-task gain would show the generalisation gap directly. It would not prove that the pilot failed for this reason.
- No tau, action subset or subgroup found in this result may be tuned and then called confirmed.

## Limits
- The 32 tasks were used to develop the recipe; they are "not used to train the model that is scored", not "unseen in development".
- Any two inner models share 16 of their 24 training tasks. tau for fold f comes from models that trained on fold f's tasks, so the nested tau is **not fully independent** of the assessed tasks. A strict version needs models that leave out two folds.
- tau is moved between different models; their margin scales may differ. It is a tau for the recipe, not for one adapter.
- The task interval keeps tau fixed and treats the 32 tasks as independent; it is probably somewhat too narrow.
- 24 instead of 32 training tasks: a model trained on all 32 might transfer slightly better.
- Instructions and goals are partly shared between tasks of different folds (the training-signal protocol counts them).
- Outcomes are stored branches from restored snapshots and generation-time candidate texts; the closed loop uses the live simulator and another text proposer.

## Approximate power (power.py)
60 simulated experiments per level, from the stored outcomes; the noise levels are assumptions (training noise has not been measured).
| true pooled gain (points) | 0.0 | 1.2 | 4.2 | 7.3 | 10.4 |
|---|---|---|---|---|---|
| chance of "justified" | 0% | 25% | 82% | 100% | 100% |

So about 4 points for 80%. Probably optimistic: the simulation does not redraw tasks. A true gain of 1-2 points will usually not pass. For orientation: the pilot adapter's in-task gain was worth +6.9 to +9.2 points over all validation trunks (bounds from the diagnosis, base 0.52).

## Run
    bash experiments/transfer/run.sh data                  # fold data and base rate (CPU)
    bash experiments/transfer/run.sh freeze                # FROZEN.txt, before the first training
    bash experiments/transfer/run.sh all                   # the 12 runs in order, seed 0 of all folds first; or "train F S" for single runs on several GPUs
    bash experiments/transfer/run.sh analyze               # once, after all 12 runs are DONE -> result.json
A run killed in training restarts at step 0; one killed in scoring continues after the last complete row. (Originally the runs were submitted to a scheduler by a queue, at most 4 queued or running, seed 0 first; after a kill, wait 10 minutes for the stale lock.)
Cost, estimated from the pilot run (23,467 s for 558 steps and 3 evaluations, about 1.75 s per scored state): about 4.7-5.1 h training and 0.3 h scoring per run, about **63 GPU hours** for 12 runs. Disk: only the chosen adapter is kept (244 MB per run), about 3 GB in all (limit 6 GB; the queue stops at 5.5 GB).

## Summary
This analysis was designed only **after** the negative result of the closed-loop pilot (-5.5 points) had been seen, but it was frozen before the 12 models were trained. Method: inside the 32 training tasks, leave out 8 tasks each time, train with the original recipe on the other 24 tasks, then score all states of the left-out tasks; the threshold tau is chosen on the out-of-task scores of the other three folds.
Only if "the lower 95% bound of the pooled gain is > 0 and the gain is above the best rule that does not look at the state" is another closed-loop pilot worthwhile; otherwise this recipe gets tau = inf (no intervention) on new tasks. The 8 formal held-out tasks are not used at all.

## Checks done (2026-12-25)
- mk_data.py: for all 4 folds the re-run builder gives exactly the original rows of the 24 tasks; 1613 left-out states in all, each in one fold (logs/mk_data.log, logs/build_f*.log).
- analyze.py selftest (logs/analyze.log): value and trunk-bootstrap tau equal calibrate.main; hand-computed cases; planted state signal -> justified; no signal, task-lookup-only signal (in-task gain +28 points, out of task -0.4) and a gain that a state-blind rule also reaches -> not justified; 0 of 40 no-signal and 0 of 40 lookup worlds justified; refusals (unfinished, incomplete scores, second analysis, held-out task).
- Smoke, fold 2, seed 0, one GPU, 251 s: 4 steps, original evaluation on 3 validation groups, best_val, scoring of 3 validation states, a cut last line, resume with an identical file. FROZEN.txt was written before it and nothing frozen changed afterwards. No left-out state has been scored.
- Parity check (one job, 2.6 minutes): 20 stored training-task states, 140 actions, pilot adapter, unmodified closed-loop server against the offline scorer: prompts identical 20 of 20; largest score difference 4.8e-6, largest margin difference 9.5e-7 (0 with the actions in menu order); no chosen action and no side of the pilot tau changed. It does not test live image capture, the online text proposer or the localiser: images and candidates were the stored ones.

Not tested: a full run; training restart after a kill; scoring of left-out states; analyze.py run on real score files of finished runs.

## Files
lto_common.py (held-out guard), mk_data.py (data), lto.py (trainer wrapper), analyze.py (frozen analysis; `selftest`), power.py, folds.json (copied from the training-signal experiment), run.sh (replaces the original job, submission, queue, freeze and lock scripts). Not in the release: the separate check of online against offline scores, logs.

## Changes made before any full training (2026-12-25; FROZEN.txt written again)
1. State-blind rules: two families added (perturbation type; perturbation type x stalled flag). On the stored outcomes of these 32 tasks, the second reaches about +1.6 points. This only raises the bar. Primary number, tau rule and both conditions are unchanged.
2. Reported in addition, never deciding: the margin scale of every model (tau is moved between models); whether gain minus every state-blind family has a lower bound above 0. Only then may the paper write "better than state-blind rules"; otherwise "higher point estimate".
3. Final model of the closed-loop experiment on LIBERO-PRO, named now: run f2_s0 (24 training tasks), tau from its own scores on fold 2's 8 left-out tasks by the same rule. No fold or seed is picked by result and no model is retrained on all 32 tasks. It is used only if this test justifies a new pilot. With 8 tasks, tau = inf is likely.

Self-test after these changes: ANALYZE_SELFTEST_PASS (logs/analyze_after_review.log).
