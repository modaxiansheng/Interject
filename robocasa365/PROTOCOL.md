# RoboCasa365: from the finished regeneration of the branch data to a calibrated supervisor (image and text)

> **This is the English text of the original protocol** (it was written in English; frozen on 2026-12-25 before any gain, model or calibration of the new data was read). Every rule, number, date and later change is kept; times of day and the time zone were removed.
> Only names were changed: internal folders, scripts, job and machine names are replaced by the names of this repository or by a description, and the commands are those of this repository.
> The checks describe the day they were made; files in `logs/` and the smoke and parity folders that they mention are not part of the release.
> The branch data had to be generated again because of a render fault; the corrected renderer is `render_fix_rc.py`. Below, "gate" is `pairs/gate.py`, "build" is `pairs/build.py`, "the pair builder" is `pairs/build_pairs_rcv.py` and "the training job" is `train/train.sh`; the job submission scripts of the original are not in the release.

Written 2026-12-25 while the regeneration was still running. No outcome of the regenerated data was read to write any rule here. 

## Rules fixed before the new data, model and calibration existed
- (a) Calibrate on ALL validation states, including states whose actions have equal outcomes.
- (b) Calibrate on TASKS the supervisor was not trained on: the validation split is by task.
- (c) The natural success weight is the regenerated trunks' own success rate (base.json, all 324 trunks), not 0.575.
- No choice may be made by looking at which option gives a better gain.
- tau: bootstrap 5% lower bound > 0, else inf = plain VLA.  Reward score, pregrasp allowed (as cal2.py).
- Pairs only from exactly 324 distinct trunk ids without error and ONE render_fix identity.
- The recipe (pair rule, prompt, trainer, command line, --flip-weight 2.0) is unchanged; the epoch rule changed (decision 4).

## Split (rules.py, split.json)
Tasks grouped by (category, trunks per task), groups in sorted order, inside a group sorted by sha256("rcv_task_split_c1225|" + task_key) (this string is the salt in rules.py and must stay as it is), dealt 0,1,2,3,0,... Uses the job table only. Each fold is the validation side of one model.

| fold | tasks (atomic) | trunks | scenes |
|---|---|---|---|
| 0 | 19 (4) | 84 | 42 |
| 1 | 19 (4) | 84 | 42 |
| 2 | 18 (4) | 78 | 39 |
| 3 | 18 (3) | 78 | 39 |

The number of states is known only after the generation; the build step prints it. None of the 30 held-out or 50 evaluation tasks occurs (checked in rules.py, in the pair builder per record and per output row, and again in the build step).

## Weights of trunks without a scored state (cal_task.py)
calibrate.py / cal2.py only see trunks that have a row in the score file; the whole mass `base` (or 1 - base) is shared among those, so every other trunk is silently dropped and its weight goes to trunks where an intervention can act. There are two kinds, and they need different treatment:
1. **Never at a checkpoint** (the VLA finished early, n_ck_candidates = 0): the supervisor is never asked. Now keeps its weight with gain 0. Rare: 1 of 324 in the old test data.
2. **Thinned successes** (branch_skipped = trunk_success): the generator keeps the branches of only a share of the successful trunks (hash of the id, succ_keep 0.34). These trunks DID reach checkpoints; the supervisor would be asked and the gain is unknown. 96 of 217 successes in the old test data. Giving them gain 0 would hide harm done to successes, so their weight goes to the branched successes. The hash does not look at outcomes.
Trunks abandoned after two all-failed checkpoints have an unmeasured later checkpoint; it counts as "no intervention" (gain 0). Not corrected.
The bootstrap unit is the task: all its trunks together, weights fixed, also tasks without any scored state.

## Decisions (2026-12-25; before any gain, model or calibration of the new data was seen; reasons: simulation and independent review.  Seen before: action gains, calibrations and closed-loop results of the OLD data, damaged by the render fault)
1. **BOUND = simultaneous.** The pointwise rule takes the best of many thresholds: with exactly no effect it gives a finite tau in 25% (1 fold) / 29% (4 folds) of synthetic worlds, not 5%. The simultaneous bound: 4%. The pointwise result is reported beside it.
2. **OUTCOME = p2** (repeats 0 and 1, which every action has). "p" is biased, because repeats 2-3 exist only where the first two differed.
3. **Cross-fitting over 4 task folds.** Model f never saw the tasks of fold f; the four unseen-task score files are pooled (74 tasks, 324 trunks) for one tau. Closed loop: this tau with the adapter of FOLD 0, fixed now. Not checked: the four models may have different score scales.
4. **Fixed last epoch (3).** The old recipe picked the best epoch on the tasks that then set tau. best_val is not used.
5. Primary version: image. Text is reported as an ablation.
These rules are stricter than the rules of LIBERO-PRO's transfer experiment in the bound and in the epoch (that experiment uses best_val, chosen on validation trunks of its own training tasks); the paper must state each benchmark's rule. The old rules stay available as `sensitivity`, reported only.

Share of synthetic worlds (assumed effects, real task structure) with a finite tau, outcome p2, see logs/cal_selftest_p2_simultaneous.log (100 worlds each):

| share of states where retry helps | pointwise, 1 fold | pointwise, 4 folds | simultaneous, 1 fold | simultaneous, 4 folds |
|---|---|---|---|---|
| 0 (exactly no effect) | 25% | 29% | 4% | 4% |
| 0.05 | 55% | 97% | 1% | 3% |
| 0.10 | 83% | 100% | 9% | 54% |
| 0.20 | 95% | 100% | 52% | 99% |
| 0.35 | 99% | 100% | 90% | 100% |

In the simulated cross-fitting all folds are scored with one common margin scale, which is optimistic.

## Flip pairs
build_pairs.py marks pairs of near-identical states (same scene, object positions within 3 cm, same goal satisfaction) whose best actions are reversed; train_sup.py doubles their weight. Count on RoboCasa365: **0** in the first pair set (878 states) and **0** in the old branch data under this split (449 states). So the simulator-state weighting had no effect there. The build step prints FLIP_PAIRS for the new data; if it is not 0, the paper must say that simulator state was used for training weights. The recipe is unchanged.

## Steps of the real run
Freeze the rules once, after the open decisions; then:

    python robocasa365/pairs/gate.py                        # must end with GATE_OK
    bash robocasa365/pairs/build_folds.sh                   # the 4 folds
    bash robocasa365/train/train.sh <image|text> <fold>     # 4 image + 4 text runs, folds 0-3; trains and scores
    bash robocasa365/train/calibrate.sh image               # once each, when the 4 runs are DONE -> cal.json, field "tau"
    bash robocasa365/train/calibrate.sh text
Afterwards, reported only: python robocasa365/cal_task.py sensitivity --cal <cal.json of the image version>

## Tests
- logs/cal_selftest.log: weights by hand; equal to calibrate.py when the unit is the trunk and nothing is missing; worlds helps / none / zero / task identity. The first version (logs/cal_selftest_first_version_failed.log) asserted tau = inf for ONE seed of the task-identity world and failed: the pointwise rule gives a finite tau there about as often as with no effect at all (26 and 31 of 100). The assertion now tests rates over 100 seeds. The task-identity world fools the old trunk split in 100 of 100 cases.
- logs/test_refuse_v2.log (after the change that refuses duplicates; the older logs/test_refuse.log shows one accepted): gate, build, submit (script not in this repository) and calibration refuse missing, unknown, mixed, incomplete or changed input.
- logs/gate_while_running.log: the gate refused the unfinished generation.
- Build and smoke on the old branch data, damaged by the render fault. **Code tests only, never a result.** Smoke: image version, one card, 4 steps, 6 states, 243 s, finished.

## Limits
- Offline and online checkpoints differ: the generator scores at most 3 checkpoints per trunk and prefers stalls, the closed loop asks at the first 3 triggers (33% of the branched trunks had more candidates than scored). The calibrated value is not a forecast of the closed-loop gain.
- Validation tasks are unseen by the trained model, but some have near relatives among the training tasks (same verbs and objects).
- Outcomes are stored branches with the candidate texts of the generation, not a closed loop. A finite tau is not a closed-loop gain.
- Weights and base rate are fixed inside the bootstrap; their own uncertainty is not included.
- Text smoke (4 steps, old data) finished with this code. Not run: the frozen (non-smoke) path of the training job, the gate and the build step on the finished new data, a restart after a kill (training starts again at step 0).

- A job resubmitted under another name is refused until runs/<run>/lock is removed by hand. (Original job script. `train/train.sh` of this repository uses a file lock that is released when the process ends.)
- RESULT_SHA.txt is written per run but the calibration step does not compare it.

## Files
rules.py (split, constants), split.json (its output; the text of "rule" is the wording at the freeze), pairs/gate.py (refusal check), pairs/build.py (patches pairs/build_pairs_rcv.py in memory), cal_task.py (calibration, self-test), train/train.sh, train/calibrate.sh, tests/test_refuse.py, jobs.csv (the 324 trunks), heldout_task_keys.json and heldout_task_names.json (the 30 held-out tasks). Corrected renderer: render_fix_rc.py, frame_health_rc.py, rfx_common.py.
