# Interject numerical results

Changes are in percentage points with 95% task intervals unless a column is a count or rate. Each benchmark is evaluated separately. Results below are computed from the released aggregates.

## Credit for a reset at a restored checkpoint

One continuation selects likely failures. Compare the reset against a second continuation under the same deadline. Break-even precision assumes the measured conditional gains and costs remain fixed. The shift is the adjusted precision minus the raw precision.

| Benchmark | Checkpoints | Raw recovery | Recovery on continuing | Net gain | Precision shift |
|---|---:|---:|---:|---:|---:|
| LIBERO-PRO | 1739 | 6.22% | 5.72% | +0.50 [-1.54, 2.41] | +10.52 [6.88, 13.87] |
| RoboCasa365 | 456 | 12.97% | 10.84% | +2.13 [-2.47, 6.60] | +20.07 [11.78, 28.85] |
| RoboTwin 2.0 | 915 | 20.98% | 10.42% | +10.55 [0.70, 19.08] | +13.05 [4.87, 30.18] |

For this table all intervals use 20,000 paired task resamples. The initial full-action estimates used 2,000 draws. For the RoboCasa365 reset, the original interval is [-2.3, 6.6]. See original_rates_results.json for all seven rows.

## Picking a required correction at the first offline opportunity

The first two comparisons change how actions are ranked. The last holds the original sequence-based choice fixed and changes the reference to continuing.

| Benchmark | Log ratio vs. base | Both per token | Log ratio vs. continuing |
|---|---:|---:|---:|
| LIBERO-PRO | +20.67 [15.26, 26.84] | +18.46 [12.26, 25.40] | -0.85 [-4.08, 2.44] |
| RoboCasa365 | +8.90 [3.03, 15.23] | +1.26 [-3.41, 5.94] | -3.28 [-7.37, 0.61] |
| RoboTwin 2.0 | +10.59 [5.09, 16.35] | +3.94 [0.13, 8.08] | +1.26 [-1.89, 4.63] |

## Fixed supervisor on fresh LIBERO-PRO starts

| Tasks | Starts | Plain | Qwen | Up | Down | Change |
|---|---:|---:|---:|---:|---:|---:|
| Familiar | 1024 | 618 | 682 | 85 | 21 | +6.25 [2.35, 10.15] |
| Held out | 384 | 206 | 191 | 15 | 30 | -3.91 [-11.44, 3.62] |

Familiar minus held-out change (Welch interval over tasks) is +10.16 [2.10, 18.21]. The advantage over a task-variant lookup on familiar tasks is +0.39 [-1.77, 2.55].

A separate test holds 186 offline rollouts fixed. The advantage of including the evaluated task in training is +3.00 [1.62, 4.39].

## Two distinct training comparisons

- Adding a simulator object list to the original prompt, on 32 development tasks, changes offline success by +0.57 [-0.81, 2.08].
- At equal simulation budget, comparing training recipe B with A across five folds changes offline success by +0.57 [-0.99, 2.08].

## First-stall rule against a fresh ordinary run

These are full episodes. A program attempts one reset at the first check with the stall flag. The separately calibrated image supervisors always continue, making their reference the new plain run. The fixed supervisor in the previous section uses different calibration.

| Benchmark | Starts | Plain | Stall | Resets | Up | Down | Change |
|---|---:|---:|---:|---:|---:|---:|
| LIBERO-PRO | 1600 | 842 | 799 | 779 | 25 | 68 | -2.69 [-6.05, 0.67] |
| RoboCasa365 | 2500 | 1451 | 1432 | 837 | 180 | 199 | -0.76 [-2.56, 1.04] |
| RoboTwin 2.0 | 2000 | 1629 | 1642 | 285 | 33 | 20 | +0.65 [-0.18, 1.48] |

On LIBERO-PRO the change for the first-stall rule against resetting at step 60 is +13.00 [5.66, 20.34]. This contrast changes both timing and frequency.

## When the three checks run out

Post hoc. These fresh plain runs failed and the paired rule never reset. Counts in the four middle columns distinguish how many checks the rule actually logged. The final two columns consider starts with three checks.

| Benchmark | Unreached | 0 | 1 | 2 | 3 | Third by midpoint | Reached episode limit |
|---|---:|---:|---:|---:|---:|---:|---:|
| LIBERO-PRO | 171 | 0 | 4 | 66 | 101 | 0 | 101 |
| RoboCasa365 | 530 | 4 | 57 | 68 | 401 | 0 | 387 |
| RoboTwin 2.0 | 117 | 0 | 0 | 0 | 117 | 61 | 117 |

On the bottle task all 42 unreached starts run to the limit. Their final check leaves 1,400 steps without a further check.

On RoboTwin the last held-out check is at step 300. The table below describes **different tasks** used to develop the method. It cannot predict what moving a check would do. The time split uses the same absolute step across tasks. Each weight share is within a flag category.

| Development flag | Steps | Tasks | Checkpoints | Weight | Reset minus continue (points) |
|---|---|---:|---:|---:|---:|
| regular | up to 300 | 37 | 462 | 91.9% | -28.15 |
| regular | after 300 | 8 | 61 | 8.1% | -1.85 |
| stall | up to 300 | 24 | 241 | 67.0% | +17.54 |
| stall | after 300 | 16 | 151 | 33.0% | +10.60 |

## Reserving one query on the same RoboTwin development trajectories

Of 1,841 plain rollouts, 204 have a candidate with a stall. The first three candidates reach 146 of these first stalls. Reserving the last query reaches 58 more, using the same cap of three. The latter design keeps screening motion after passing two candidates. On these paths, eligible motion screens rise from 3,875 to 4,766 while formal checks fall from 2,605 to 2,424. These counts describe a replay of the schedule.

| First flag | Rollouts | Sampled | Tasks sampled | Continue | Reset | Task signs (+/=/-) |
|---|---:|---:|---:|---:|---:|---:|
| Within original budget | 146 | 117 | 24 | 11/234 | 42/234 | 9/12/3 |
| Newly covered | 58 | 57 | 12 | 3/114 | 12/114 | 4/7/1 |

Both actions use two branch trials at each sampled first flag. These are unweighted counts. The two repeats share a state. This exploratory replay informed the separate fresh-start study below.

## Independent test of reserving a query on fresh starts

These are 2,000 new matched starts on the same ten RoboTwin tasks, with three full executions per start. The previous rollouts were used to design the schedules. All 2,000 new starts count in each contrast.

| Comparison | Up | Down | Unchanged | Difference in success (points) |
|---|---:|---:|---:|---:|
| Reserve minus First-three (primary) | 13 | 6 | 1981 | +0.35 [-0.33, 1.03] |
| First-three minus Plain | 38 | 16 | 1946 | +1.10 [-0.36, 2.56] |
| Reserve minus Plain | 46 | 17 | 1937 | +1.45 [-0.60, 3.50] |

The primary interval is a paired Student interval on 9 degrees of freedom. The exact task sign-swap gives p = 0.5. An episode-level exact McNemar test gives p = 0.16707 if pairs are independent.

| Program | Successes | Resets | Queries | Eligible motion tests | Plain failures reached |
|---|---:|---:|---:|---:|---:|
| First-three | 1669 | 266 | 3429 | 5090 | 243 |
| Reserve | 1676 | 313 | 3186 | 6754 | 288 |

The following groups use the first eligible flag on each passive plain trajectory, recorded without intervention. Each contribution has the full denominator.

| Passive first flag | Starts | Reserve wins | Reserve losses | Contribution (points) |
|---|---:|---:|---:|---:|
| Through step 300 | 266 | 3 | 6 | -0.15 |
| Later | 47 | 10 | 0 | +0.50 |
| Absent | 1687 | 0 | 0 | +0.00 |

On passive paths the deployed scheduler and a direct formula agree in all 1,069 possible combinations of horizon, prefix length and first stall. Reserve saves a query on 243 of the 2,000 recorded paths and adds 47 resets. Relative to these predictions, 0 starts have a different query, reset or screen count in an actual rerun.

### Which decisions changed?

Post hoc breakdown of the reset at the first stall on RoboTwin. Counts show the same paired outcomes, separated by whether the reset decision changed. Each row contains 200 starts.

| Task | Extra resets | Gains there | Losses there | Other gains | Other losses |
|---|---:|---:|---:|---:|---:|
| move_stapler_pad | 0 | 0 | 0 | 0 | 0 |
| open_microwave | 13 | 9 | 0 | 3 | 6 |
| place_a2b_left | 0 | 0 | 0 | 0 | 0 |
| place_a2b_right | 0 | 0 | 0 | 0 | 0 |
| place_burger_fries | 0 | 0 | 0 | 0 | 0 |
| place_empty_cup | 1 | 0 | 0 | 0 | 0 |
| place_mouse_pad | 0 | 0 | 0 | 0 | 0 |
| place_phone_stand | 0 | 0 | 0 | 0 | 0 |
| put_bottles_dustbin | 22 | 1 | 0 | 0 | 0 |
| put_object_cabinet | 11 | 0 | 0 | 0 | 0 |
