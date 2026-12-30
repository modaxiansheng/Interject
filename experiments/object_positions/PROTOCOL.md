# Object positions: does the supervisor choose better on new tasks when it is told where the objects are?

> **This is the English text of the original protocol** (it was written in English; frozen before any result of the transfer experiment had been seen). Every rule, number, date and later change is kept.
> Only names were changed: internal folders, scripts, job and machine names are replaced by the names of this repository or by a description, and the commands are those of this repository.
> The checks describe the day they were made; files in `logs/` and the smoke and parity folders that they mention are not part of the release.
> A follow-up version with positions estimated from camera images has its own rule, fixed on 2026-12-25 before any result of this experiment. That version has not been started and its rule is not included here.
> Working folder: `$INTERJECT_RUNS/object_positions`. P0 is the transfer experiment (`experiments/transfer/`).

State: independent review passed 2026-12-25 (safe to freeze); after it only the queue's waiting rule, the freeze list (two environment files) and one limit were changed. The transfer experiment had 0 of 12 runs DONE and no result.json at the freeze (logs/freeze_state.txt).
The plan was written in a separate document (2026-12-25). This is a **diagnosis**: P1 reads simulator state, so it is not our method, never runs in the closed loop and sets no tau of a real model.

## Versions
| version | input | training |
|---|---|---|
| P0 | as now: images, instruction, progress, menu | the 12 models of the transfer experiment, not trained again |
| P1 | P0 + `Holding:` line + `Objects` block (offset, distance, lift of every object), as `sup_common.state_text` prints them | 12 new runs: folds 2-5 x seeds 0, 1, 2 |
| P2 | P0 + the same block taken from another trunk | 12 runs, only after the verdict "helps"; data not built |

- No goal conditions and no goal status in any version. The block stands where state_text prints it: after the "Gripper is ..." line, before the menu.
- P1's files are P0's lines byte for byte with this one insertion: same images, menu, actions, labels, weights, order, meta, folds, steps, seeds, checkpoint rule (asserted in mk_obj.py; rebuilt with the final code, all files identical).
- States without `obs["objects"]`: **0 of 1,613**, so nothing is removed from any version.
- The 8 held-out base tasks are not used (guard of lto_common.py on every row).
- Tokens with the longest answer: P0 at most 843 (mean 790), P1 at most 1,069 (mean 989), limit 2,048; 288 image tokens and the same pixels in both. 3 full example prompts: logs/mk_p1.log. Ranges over all left-out states: logs/obj_ranges.txt (distance 0-140 cm, lift -20 to +36 cm, distance always the length of the offset).

## Rule (analyze_obj.py, in this order)
Difference = gain of P1 minus gain of P0 in success points. tau, gain, episode weights and the bootstrap over the 32 tasks are ../transfer/analyze.py by import; both versions use the same draws.
1. P1 has a finite tau in fewer than 8 of its 12 (fold, seed) runs -> **undetermined**: "even with the object state, this training often finds no threshold". Not "positions are useless".
2. Lower 95% bound > 0 -> **knowing the object state helps**; then P2.
3. Upper bound < +2 points -> **helps by less than 2 points** (also the verdict if P1 is worse than P0; the paper must then say so).
4. Otherwise -> **undetermined**.

**P0's finite tau block nothing.** A P0 run with tau = inf never intervenes, is the plain VLA and gains 0, so the difference is then P1's own gain. Both counts are reported. (The first wording of rule 1 also asked for 8 finite tau of P0; it would have called "P0 never dares, P1 works" undetermined. Changed in the plan before the freeze.)

Reported, never deciding: whether P1 passes the rule of the transfer experiment; AUC of "best other action minus continue" for "continue fails", inside each task, then averaged over tasks; gain of the best non-continue action without a threshold; split by action, stalled flag, perturbation; tau and gain of each run;
the comparison without the 39 states that have coordinate or length text in a candidate (the 38 found by a separate check of the candidate texts and one "forward by 5-10 cm").
After P2: only if the lower bound of P1 - P2 is also > 0 may the text say "the help comes from the actual positions"; otherwise "better with object-state text added, reason not separated".

## Power (simulation; its script is not in the release)
Simulated from the stored outcomes with the skill model of ../transfer/power.py. **Noise, seed share and correlation rho between P0 and P1 are assumptions, not measurements.** 300 simulations per cell, standard error at most 0.03.
Each cell shows the lowest - highest chance over the 7 noise settings (noise 0.15 / 0.4, seed share 0.3 / 0.6 / 0.9, rho 0 / 0.5 / 0.9, tasks redrawn).

| true P0 gain | true P1 - P0 | 1 undetermined, few tau of P1 | 2 helps | 3 less than 2 | 4 undetermined |
|---|---|---|---|---|---|
| about 0 | 0 | 0.99 - 1.00 | 0.00 - 0.00 | 0.00 - 0.01 | 0.00 - 0.00 |
| about 0 | 2 | 0.02 - 0.11 | 0.41 - 0.58 | 0.08 - 0.13 | 0.31 - 0.42 |
| about 0 | 4 | 0.00 - 0.01 | **0.75 - 0.94** | 0.00 - 0.02 | 0.06 - 0.22 |
| about 0 | 6 | 0.00 - 0.00 | 0.93 - 0.99 | 0.00 - 0.00 | 0.01 - 0.07 |
| about 2 | 0 | 0.02 - 0.11 | 0.08 - 0.12 | 0.33 - 0.54 | 0.30 - 0.50 |
| about 2 | 2 | 0.00 - 0.01 | 0.34 - 0.50 | 0.05 - 0.15 | 0.34 - 0.55 |
| about 2 | 4 | 0.00 - 0.00 | **0.71 - 0.88** | 0.00 - 0.02 | 0.12 - 0.28 |
| about 2 | 6 | 0.00 - 0.00 | 0.94 - 1.00 | 0.00 - 0.00 | 0.00 - 0.06 |

- **At a true difference of 4 points "helps" has a chance of at least one half in every setting, 14 of 14: 0.71 to 0.94.** So the plan's condition for starting is met, within these assumptions.
- At 2 points it is 0.34 to 0.58: from a third to a little over one half. "Undetermined" at a true 2 points is normal.
- **False "helps".** Two equal recipes with a true P0 gain of about 2 still give "helps" in 8% to 12% of the simulations, not 2.5%. In those cases the simulated P1 models really are better, by luck of training and tau (2.1 points on average). The interval resamples tasks only: it speaks about these 24 trained models, not about training them again. A lower bound just above 0 is weak evidence for the recipe; report the three seeds separately.

## Limits
1. **P0 is not free of object information.** A separate check of the candidate texts found: every rephrase / subgoal candidate written by the language model, in training and test menus of P0 AND P1, came from a proposer that saw the simulator's object list, Holding and every object's offset, distance and lift. 38 of 1,613 test states show coordinates; an estimated 623 (39%) show some hint (side word, holding word, unnamed scene object, coordinates).
   - The comparison is therefore "object state as exact text, on top of a menu that already carries some of it", not "with against without object information". P0 may already use part of it, which **can shrink P1 - P0**.
   - So "less than 2 points" or "undetermined" must not be read as "seeing the scene is not the problem".
   - "Helps" stays valid for these menus, but its size may differ with a clean proposer: P1 can also check the leaked candidate texts against the true positions, which has no counterpart in the closed loop.
   - Dropping the 39 states removes visible coordinates only, not this influence. No subset of states is free of it. Only new branches with a clean proposer would be.
   - A further analysis (frozen, report-only; not in the release) repeats the transfer analysis with continue / retry / camera pregrasp as the only choices. It covers P0 only, and its prompt still shows the other texts.
   - The added text is object POSITIONS, not the full state: drawers, doors, stove switches and orientation never appear; lift of every fixture is 0.0. 339 of 1,613 states (tasks 10:2, 10:3, 10:8, 10:9, goal:0, goal:7) have a goal with open / close / turn on. Write "object positions" in the paper.
2. P1 adds names, Holding and about 200 tokens as well as positions; only P2 can separate them.
3. All limits of the transfer experiment hold: 32 development tasks, tau moved between models that share training tasks, stored branches instead of the live simulator, 24 training tasks.
4. **P2's donor rule is not executable as written.** Same file, suite and task (any trigger) leaves, counted per fold, 90 training states without a donor (21 / 22 / 26 / 21 in folds 2-5), 306 validation states (186 in the checkpoint groups) and 1 test state. With the two extra steps proposed in mk_obj.py (P2_RELAX=1: other files of the fold; any perturbation) 15 training states, 3 validation states and 1 test state remain (logs/p2count.log, logs/p2count_relax.log). mk_obj.py stops in both cases. Needed: a decision on these states before P2.

## What may be written
- Yes: "on these 32 tasks and with this training, adding simulator object state to the prompt changed / did not detectably change the offline gain on new tasks", with the interval, both counts of finite tau and limit 1.
- No: "perception is the only cause"; "positions are useless"; "our method reaches P1's gain"; "with against without object information"; any closed-loop claim.

## Commands
    bash experiments/object_positions/run.sh data p1       # P1's files, from those of the transfer experiment
    bash experiments/object_positions/run.sh freeze        # after the review, before any result of the transfer experiment is seen -> FROZEN.txt
    bash experiments/object_positions/run.sh all p1        # the 12 runs of P1; or "train p1 F S" for single runs on several GPUs
    bash experiments/object_positions/run.sh analyze       # once, after 12 runs of P0 and 12 of P1 are DONE -> result_p1.json
    ... run.sh data p2; run.sh freeze p2; run.sh all p2; run.sh analyze2      # only after "helps" and a decision on limit 4
    ... run.sh test                                        # self-test of the analysis
Originally the runs were submitted by a queue with the lowest priority: one job per round, at most 6 at a time, and only when all 12 runs of the transfer experiment were DONE, no run of the training-signal experiment still waited to be submitted and no other job of the group was queuing.
Cost, estimated and not measured: the transfer experiment expected about 63 GPU hours for 12 runs; the longer prompt adds at most about a quarter. Disk about 3 GB.

## Checks done
- analyze_obj.py selftest (logs/analyze_selftest.log): same scores -> 3; P1 better -> 2; all tau inf -> 1; **P0 all inf and P1 works -> 2, the difference equals P1's own gain**; P0 works and P1 all inf -> 1; within-task AUC ignores task identity; refusals (unfinished P0 or P1, cut file, second run).
- Smoke, fold 2 seed 0, one GPU, 280 s: 4 steps, 3 validation states scored, cut line repaired, resume identical. No left-out state scored. After it, the job script changed in one line (the check that P2 needs the verdict "helps") and obj_common.py in one comment.
- Queue logic on a fake tree with a fake scheduler (logs/queue_test.log). Without FROZEN.txt a real run and the analysis refuse.
- power_obj.json: the verdicts were recomputed for the new rule from the stored simulations; 12 simulations run again gave identical numbers (logs/power_repro.log).
- Files of the transfer experiment outside runs/ are unchanged (logs/lto_before.sha).

Not checked: a full run and its time; scoring of left-out states; the queue with real jobs; the analysis on real score files; P2's data; the power assumptions against real training noise.
