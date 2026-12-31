# Interject full benchmark evaluations

[Research paper](https://arxiv.org/abs/2612.48327) · [350 task and condition rows](evidence/tasks.csv) · [RoboTwin breakdown](evidence/robotwin.csv)

These are author-run results for leaderboard review. The three evaluations use 22,500 starts. A separate RoboCasa365 reference run adds 2,500 paired starts. The earlier [paper experiments](../closed_loop/) used other cohorts and controllers. The methods below describe the exact inference rules for the full runs. Each controller uses a frozen VLA, a frozen Qwen3.5-4B judge and only current-episode information.

| Benchmark | Base policy | Successes | Success | Report | Runner | Records |
| --- | --- | ---: | ---: | --- | --- | --- |
| LIBERO-PRO | π0.5 LIBERO | 5,523 / 10,000 | 55.23% | [Five axes](reports/libero_pro.md) | [Source](libero_pro/) | [ZIP](evidence/Interject-LIBERO-PRO-evaluation.zip) |
| RoboCasa365 | Xiaomi-Robotics-1 | 1,463 / 2,500 | 58.52% | [Three task groups](reports/robocasa365.md) | [Source](robocasa365/) | [ZIP](evidence/Interject-RoboCasa365-evaluation.zip) |
| RoboTwin 2.0 | Evo-1 clean | 3,720 / 10,000 | 37.20% | [Clean and randomized](reports/robotwin.md) | [Source](robotwin/) | [ZIP](evidence/Interject-RoboTwin-evaluation.zip) |

## Verify the records on CPU

From the repository root with Python 3.10 or later, run

```bash
python3 -I -B leaderboard/evidence/verify.py
```

The verifier uses the standard library. It checks the episode and decision records, the 350 task groups, the paired control, RoboTwin expert admission, camera records and the archived source files. It never executes the code in an archive. Each single-benchmark download also includes its own verifier and a source snapshot. Use the case and episode indices together to join tables.

## Run the policy

For RoboCasa365, read the [machine and storage requirements](robocasa365/README.md#run). On an isolated compatible worker with Python 3.11 and one visible accelerator, run the following from the repository root.

```bash
RC_CAMERA_REVIEW=single-uniform bash leaderboard/robocasa365/run.sh
```

The explicit flag retains a single near-uniform frame warning only after the buffer and depth checks pass. The default strict export stops on any alert. The launcher prepares a separate pinned support checkout and evaluates the hybrid policy on all 50 tasks. Use `bash leaderboard/robocasa365/run.sh audit` for an offline check or `RC_CAMERA_REVIEW=single-uniform bash leaderboard/robocasa365/run.sh both` to include the control. [LIBERO-PRO](libero_pro/README.md#run) and [RoboTwin](robotwin/README.md#procedure) use their own simulators and pinned dependencies. The original authors provide the third-party weights, assets and training code under their respective terms. No additional model training is needed for these evaluations.

## Interpretation

- LIBERO-PRO uses regenerated task files and scene-specific initial states. Of the 160 comparable files, 127 match the published archive byte for byte. The archive lacked the 40 environment files.
- For RoboCasa365 our previous research included unseen tasks. The separate controller used here has no outcome table. Practice was confined to the 34 seen tasks. The reference run scored 1,462/2,500. A single additional success does not establish a benefit.
- RoboTwin scored 63.76% on clean scenes and 10.64% on randomized scenes. A camera compatibility procedure was used on 69 starts after repeated failures. All outcomes remain in the denominator.

The respective maintainers determine listing eligibility. The measured percentages are separate benchmarks and are never pooled into a single rank.
