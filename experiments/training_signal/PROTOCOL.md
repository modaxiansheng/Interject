# Training signal (LIBERO-PRO, offline), second design: 5-fold cross-test over the 40 base tasks

> **This is an English translation of the original protocol** (English with Chinese parts), as it stood when the rules were frozen on 2026-12-25, before any full training. Every rule, number, date and change is kept.
> Only names were changed: internal folders, scripts, job and machine names are replaced by the names of this repository or by a description, and "Run" gives the commands of this repository.
> "Status", "Checks done" and "Not tested" describe that day; files in `logs/`, `smoke/` and the feasibility study that they mention are not part of the release.
> Working folder of the experiment: `$INTERJECT_RUNS/training_signal`, called `W` below; the first design is `W/first_design`.

Question: at equal branch budget, does same-state contrast (**BR**) teach a supervisor WHEN to intervene better than ordinary outcome labels (**AR**)?
Primary comparison: **BR - AR**. Secondary only: **BRo** (B' in the paper: the data of BR with the loss of AR), C, D.
This experiment is an extended copy of the first design (kept byte for byte as its record; sha256 of all its files before this build: `logs/E_before.sha`). Nothing outside its own folder is modified.

**Status (2026-12-25): built, frozen, smoke-tested. No full training has been submitted. No adapter has been scored on any test state.**

| file | purpose |
|---|---|
| folds.json | task -> fold (from the feasibility study) |
| mk_folds.py | fold data `data/f1..f5` with all assertions; `data/folds_info.json` (sizes, budget, overlap, sha256) |
| mk_ho.py | fold 1's 185 evaluation-only trunks (`data/f1/states_ho_new.jsonl`), `data/heldout_flags.json`, `HELDOUT.txt` |
| mk_data.py | the first design's builder, unchanged; run once for `W/first_design`, then used as a library only (contrast, dump) |
| exp2.py | trainer (`train --group G --fold F --seed S`) and loss-direction check (`check`) |
| run.sh train G F S | one run on one GPU: train, choose the validation point, score the fold's test states |
| run.sh all | all 51 runs in order; replaces the original job submission and queue scripts |
| analyze.py | frozen analysis: `selftest`, or `run runs result.json` once, after all 51 runs are DONE |
| power_cv.py | power of the final rule on the real split (helper files in power_sim/; output in `W/power/`) |
| test_loss.py | CPU test of the outcome loss |
| run.sh freeze | writes FROZEN.txt (originally a separate script; the run lock is now in ../score.sh) |
| FROZEN.txt, HELDOUT.txt | sha256 of code, fold data, test sets and imported code. Runs and the analysis refuse if anything differs |

## Groups and runs (51)
| group | data | loss | runs |
|---|---|---|---|
| AR | N states, one action each: exactly half continue, half one uniformly random executed intervention | class-weighted outcome loss on the soft label = mean of repeats 0,1 | 5 folds x 3 seeds |
| BR | N/2 states, continue AND one random intervention | dpo_sft on the untied pairs (tied states count in the budget and give no gradient) | 5 folds x 3 seeds |
| BRo (B') | exactly the sampled states of BR, both sequences of every state, tied states included | the loss of AR (class-weighted, soft label = mean of repeats 0,1) | 5 folds x 3 seeds |
| C, D | all actions of all training states | outcome loss / dpo_sft on the original pairs file | fold 1 only x 3 seeds |

Everything else is as in the first design and the same in every fold and group: 558 steps, 32 sequences per step, validation at steps 30 / 60 / 120 / 186 / 372 / 558, chosen point = highest validation gain at tau = 0 (ties -> earlier), tau per run by the calibrate.py rule on all validation states of the run's own fold (may be inf), base success 0.52, sampling strings `exp2|AR|seed`, `exp2|BR|seed` as in mk_data.py. Inside a fold AR, BR and BRo always have the same number of branch runs (2N).

## Folds (data/folds_info.json, logs/mk_folds.log, logs/mk_ho.log)
Fold 1 = the 8 original held-out tasks; its train, validation, test, AR and BR files are byte-identical to the first design (asserted, 12 files). Folds 2-5: 2 tasks per suite each; a trunk of the other 32 tasks keeps its train / validation label; trunks of the 8 original tasks get one draw by the repository's rule for new trunks (sha256(id)[:8] % 4 == 0 -> validation). No trimming to equal size.
Asserted: every state and every task is tested exactly once; no task and no trunk is shared between a fold's train / validation and its test; no trunk is in both train and validation; the 185 new trunks are in no fold's train or validation data.

| fold | test tasks | train states / trunks | validation states / trunks (success / failure) | test states / trunks (success / failure) | N |
|---|---|---|---|---|---|
| 1 | 10:0 10:4 goal:2 goal:6 object:0 object:4 spatial:3 spatial:7 | 1237 / 575 | 376 / 174 (80 / 94) | 126 + 383 new = 509 / 61 + 185 new = 246 (23 + 74 / 38 + 111) | 1236 |
| 2 | 10:3 10:8 goal:5 goal:7 object:6 object:7 spatial:1 spatial:8 | 1057 / 487 | 280 / 133 (61 / 72) | 402 / 190 (84 / 106) | 1056 |
| 3 | 10:1 10:2 goal:1 goal:8 object:8 object:9 spatial:2 spatial:9 | 1037 / 489 | 298 / 140 (63 / 77) | 404 / 181 (82 / 99) | 1036 |
| 4 | 10:5 10:9 goal:0 goal:9 object:1 object:2 spatial:0 spatial:4 | 1008 / 467 | 329 / 153 (65 / 88) | 402 / 190 (86 / 104) | 1008 |
| 5 | 10:6 10:7 goal:3 goal:4 object:3 object:5 spatial:5 spatial:6 | 1025 / 478 | 309 / 144 (67 / 77) | 405 / 188 (70 / 118) | 1024 |

Test set in all: 2,122 states, 995 trunks, 40 tasks. Branch runs per sample: 2N = 2472 / 2112 / 2072 / 2016 / 2048 (C and D on fold 1: 22,704).

BR: untied pairs per seed 0 / 1 / 2 (of N/2 sampled states; continue better + intervention better):
| fold | states | seed 0 | seed 1 | seed 2 |
|---|---|---|---|---|
| 1 | 618 | 104 (65 + 39) | 96 (59 + 37) | 99 (65 + 34) |
| 2 | 528 | 75 (45 + 30) | 87 (53 + 34) | 91 (58 + 33) |
| 3 | 518 | 70 (47 + 23) | 81 (53 + 28) | 79 (54 + 25) |
| 4 | 504 | 76 (45 + 31) | 71 (46 + 25) | 89 (66 + 23) |
| 5 | 512 | 93 (66 + 27) | 86 (59 + 27) | 89 (57 + 32) |

BRo trains on all 2 x N/2 = N sequences of the same states (so 83-87% of its states have two equal labels). In 558 steps AR and BRo pass their N sequences about 14-18 times, BR its 70-104 pairs about 86-128 times.

Overlap that remains (we do not claim there is none). Test states / trunks whose instruction also occurs in the same fold's train or validation states: 43 / 18, 46 / 25, 57 / 28, 61 / 28, 46 / 23 for folds 1-5 (253 of the 1,739 old states); with fold 1's new trunks: 69 of its 246 trunks. Test states / trunks whose goal string also occurs there: 58 / 28, 115 / 67, 127 / 66, 129 / 71, 83 / 52 (old states). One condition of the verdict and one sensitivity result drop the trunks with a shared instruction.

## How the result is read (fixed 2026-12-25, before any full training and any test score; code: `verdict()` in analyze.py)
Primary number: the gain at each run's own tau* (per episode: success of the chosen action minus success of continue at the first checkpoint above tau, one intervention per episode, 0 if none; success = repeats 0,1), **BR - AR, pooled over the 40 tasks**. Every task is scored by the three models (seeds) of the fold that did not train on it; the group value of an episode is the mean of the 3 seeds.
- Weights: calibrate.py inside each fold with base 0.52: the fold's successful test trunks share 0.52, its failed ones 0.48 (fold 1: 61 old and 185 new trunks together). Every fold therefore has weight 1 and the pooled value is the plain mean of the five fold values; **fold sizes do not enter**.
- Task interval: 95%, 2,000 draws of the 40 **tasks** with replacement (not folds, trunks or states), tau fixed, the same draws for both groups.
- Fold-level interval (the condition simulated in the feasibility study and its cross-check): d_f = BR - AR of fold f (seed mean, weights above), f = 1..5; interval = mean(d) -/+ 2.7764 x SD(d) / sqrt(5) (Student t, 4 degrees of freedom, SD with n - 1). Each fold counts once, whatever its size; with the weights above its centre equals the pooled difference.

Verdict, in this order:
1. **undecided** if AR or BR has fewer than 10 of its 15 runs with tau* below inf (a run with tau* = inf never intervenes). The counts are reported. This comes first, so a group that gave no usable supervisor can produce neither "support" nor "no support".
2. **no support** if the upper bound of the task interval is below +2 points ("AR is better" if it is below 0). Two points is the threshold we accepted for "practically the same".
3. **support** only if all five hold: lower bound of the task interval > 0; lower bound of the fold-level interval > 0; BR's own pooled gain > 0 (point estimate); the pooled difference stays > 0 without test trunks whose instruction also occurs in their fold's train or validation states; the pooled difference is > 0 for at least 2 of the 3 seeds.
4. otherwise **undecided**.

"Undecided" must never be reported as support, as a trend or as "consistent in direction".
Reported as well, never changing the verdict: BRo - AR (is contrast in the data useful?) and BR - BRo (is the contrastive loss useful?) with task intervals and the labels higher / lower / not resolved; fold 1 alone with the analysis and rule of the first design, including D - C and its sensitivity results; each fold alone; tasks and seeds resampled together (seeds redrawn per group and fold); the pairwise balanced accuracy "continue or this intervention" over untied items (each checkpoint weight 1; defined in the feasibility study) against always-continue, which is 0.5 by construction; gain at tau = 0, intervention and harm rates; pooled sensitivity: all repeats, base 0.5888, no shared instruction, without the 185 new trunks.
If BR is supported, the wording is "this same-state training signal is better at equal budget"; whether the data or the loss does it is what BRo is for, and that is secondary.

### How to read the result (short version)
Primary number: BR - AR pooled over the 40 tasks (gain at each run's own tau*; every task is scored by the 3 models of the fold that did not train on it). Decided in this order:
1. Fewer than 10 of the 15 trainings of AR or of BR have a tau other than inf -> **undecided** (and state the counts).
2. Upper bound of the 95% interval (tasks resampled) < +2 points -> **no support**.
3. **Support** only if all five hold: lower bound of the task interval > 0; lower bound of the fold-level interval (differences of the 5 folds, t distribution, 4 degrees of freedom) > 0; BR's own gain > 0; the difference stays > 0 without the test trunks whose instruction also occurs in their fold's training / validation data; at least 2 of the 3 seeds are positive.
4. Otherwise -> **undecided**. "Undecided" must not be written as "support", nor as "there is a trend". B' (name in the code: BRo) is only reported as B' - A and B - B'; it does not enter the decision.

## What must be disclosed with the result
- This is the **second change of plan**, made after seeing power estimates and before any full training run and before any test score of an experiment 2 adapter.
- Folds 2-5 are **cross-tested, not untouched**: their 32 tasks were used to develop the recipe, the number of steps and the validation points. Only fold 1's 8 tasks were held out from the start. Write "base tasks not used to train the model that is scored", not "unseen during development".
- Any two folds share 24 of their 32 training tasks, and the 5 validation sets overlap, so the 40 task values are not independent and the **task interval is too narrow**. Simulated chance of a false "support" when there is no true difference: with the task interval alone 3-22% (feasibility study, sim2) and 3-23% (power_cv.py, real split); 22% in the cross-check with the other engine. With the fold-level condition 1-10% in the study, and 0-4% for the full final rule on the real split.
- Instructions and goal strings are shared between folds as counted above.
- BR and AR differ in more than "within-state against between-state": the loss form (dpo_sft has an SFT term of 0.2; AR is a two-class loss), the number of states (N/2 against N) and the number of passes over the data.

## Power of the final rule (power_cv.py, 510 simulated experiments per row, real fold split and validation trunks; logs/power_cv.txt)
The size of training noise has not been measured; low / mid / high are assumptions. The simulation does not model BRo.
| if AR itself gains | noise | false "support" at no difference | "no support" / "undecided" at no difference | "support" at a true difference of 2 / 3 / 5 points | smallest difference with 80% "support" |
|---|---|---|---|---|---|
| about 4 points | low | 1.8% | 66% / 32% | 28% / 52% / 88% | 4.5 |
| about 4 points | mid | 3.7% | 47% / 49% | 20% / 32% / 64% | 6.1 |
| about 4 points | high | 3.5% | 24% / 72% | 12% / 17% / 35% | not reached (41% at 5.6) |
| about 0.3-1.4 points | low / mid / high | 0.4% / 0% / 0% | 4% / 95%, 1% / 99%, 5% / 95% | 6% / 10% / 15%, 3% / 5% / 10%, 3% / 4% / 10% | not reached (18% at 8.3, 13% at 7.4, 12% at 5.6) |

- The feasibility study estimated 4.4-7.5 points for the smallest difference found with 80% power; on the real split the final rule gives 4.5-6.1 or more. **A true difference of 2-3 points will mostly not be confirmed.**
- **Rule 1 decides the last row.** If ordinary labels give a weak supervisor (AR gain around 1 point: in the simulation only 6-8 of its 15 runs get a tau below inf), the reading is "undecided" in 67-97% of the simulated experiments whatever BR does. Then the experiment cannot show support. Whether AR lands in the first rows or in the last is not known before training.
- "Undecided" is a likely outcome in every row.

## History of design changes
1. 2026-12-24, first version: groups A (one random action per state) and B (two random actions), 8 held-out tasks, reading "B higher / A higher / not resolved".
2. 2026-12-25, about 02:30, **first change of plan** (the first design, frozen): primary pair AR / BR instead of A / B (in the literal B only 12-15 pairs per seed involved continue, so it said almost nothing about WHEN to intervene); B's confidence cut-off removed; validation at 6 points instead of 3; held-out set enlarged by 185 new trunks on the same 8 tasks; the reading became support / no support / undecided with a 2-point margin; lock, repair and hash checks. Reason: the first version could not answer the question. Made before any full training.
3. 2026-12-25, about 02:30-04:00, power estimates: on 8 tasks the smallest difference found with 80% power was 5-8.5 points (an earlier 9.7 was too high), a false "support" in 4-19%. Then a feasibility study of testing on all 40 base tasks, and a note that compared the options.
4. 2026-12-25, about 03:50-04:10, **second change of plan** (this experiment), decided by the authors after seeing those estimates and before any full training and any test score: 5-fold cross-test over all 40 base tasks; a stricter rule for "support" (fold-level interval added; "undecided" when a group has fewer than 10 of 15 usable runs, which replaces "all six tau are inf" and now also precedes "no support"); the group BRo added as a secondary comparison; fold sizes not trimmed; the 2-point margin kept. C and D stay on fold 1. A and B of the first design are not run.
5. What did not change: model, prompt, recipe, 558 steps, validation points, epoch rule, tau rule, base success 0.52, sampling seeds, the losses of AR / BR / C / D, fold 1's data.

## Run
    bash experiments/training_signal/run.sh heldout        # branches of the 185 evaluation-only trunks
    bash experiments/training_signal/run.sh data           # first design, five folds, test sets
    bash experiments/training_signal/run.sh freeze         # FROZEN.txt, before the first full training
    bash experiments/training_signal/run.sh all            # the 51 runs in order; or "train G F S" for single runs on several GPUs
    bash experiments/training_signal/run.sh analyze        # once, after all 51 runs are DONE (CPU; not timed on real files); refuses on unfinished runs or an existing result
A run killed during training restarts from step 0; a run that stopped during scoring continues after the last complete row. (Originally: after a kill wait 10 minutes for the stale lock; the queue then submits the run again with the tag r1.)
Disk: the limit for the experiment's folder was 12 GB. One best adapter is 244 MB (243,901,149 bytes, measured in the smokes), so keeping the best adapter of every run would end at about 12.4 GB for 51 runs: **more than the limit**. The original queue could therefore delete the 15 adapters of the secondary group BRo, each once all its score files had passed the row check (36 adapters stay, about 8.8 GB; about 11 GB at the peak with 8 jobs), or delete every adapter. The sha256 of a deleted adapter stays in the log; a deleted adapter cannot be scored again. The queue submitted nothing while the folder was above 11,000 MB. run.sh keeps every adapter.
To delete adapters of finished runs by hand: only `runs/<run>/best` of runs that have `DONE`.

## Checks done (2026-12-25)
- mk_folds.py: all assertions passed; fold 1 byte-identical to the first design in 12 of 12 files; pair counts, fold sizes and overlap counts equal the feasibility study's independent implementation (logs/mk_folds.log).
- mk_ho.py: 185 of 185 planned trunks complete, no error record, no half-written line; 383 new states, all with both camera images (766 files) in the scorer's index; a second run is refused (logs/mk_ho.log).
- First design: sha256 of all 123 files unchanged after this build (logs/E_before.sha, logs/E_after.txt).
- analyze.py selftest: the first design's tests; every branch of the verdict rule; pooled numbers against a hand calculation (weights inside the fold, fold-level interval, seeds, filter, pairwise accuracy); the whole `run` on synthetic experiments in the real file layout (planted BR >> AR -> support; AR >> BR -> no support; no usable supervisor, and AR unusable while BR is good -> undecided); refusal of a second analysis, of an unfinished run and of an incomplete score file (logs/selftest.log).
- test_loss.py and the test of the run lock pass (logs/).
- Smokes on fold 2, seed 0, validation states only, one GPU each (smoke/*/job.log): AR, BR, BRo: 4 steps, validation at steps 2 and 4 on 3 validation states, best adapter, scoring of 3 validation states, a cut last score line and resume with an identical file, lock released, adapter deleted after the row check. About 39 s per step, 12.1 GB GPU memory, 211-393 s in all. BR read 75 pairs, BRo 1,056 sequences of 528 states, AR 1,056, as in data/folds_info.json.
- BRo loss-direction check on the real model (smoke/BRo_f2_s0/check.json): CHECK_OK. On two real BRo states (continue better in one, the intervention in the other) the loss gradient is negative for the two label-1 sequences and positive for the two label-0 sequences, and after 6 steps the better action's score is above the worse one's in both states (+2.1 against -45.3; +3.7 against -49.2); the synthetic cases mixed, all 1, all 0, all 0.5 also pass.
- FROZEN.txt was written before the three smokes; every smoke verified it (FROZEN_OK) and no frozen file changed afterwards.

## Not tested
- No full 558-step run, so the time per run (the first design estimated about 7 GPU hours) and the behaviour of the six validation points on full validation sets are not measured here.
- Scoring of test states and of fold 1's new trunks has not been run with any adapter (by rule); the image index of all 383 new states was checked on CPU.
- The queue script was run only as a dry run; submission by the queue, retries and the disk guard were not exercised on real jobs.
- Deleting every adapter on a full run; analyze.py on real score files (it was tested on synthetic runs in the same file layout).
- power_cv.py does not simulate BRo, and its noise levels are assumptions.
