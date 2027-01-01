<div align="center">

<img src="docs/assets/interject.svg" alt="Interject" width="445">

# Measuring the Value of Interrupting a Robot Policy

Ziying Song<sup>1,&#42;</sup> · Zejian Kang<sup>2,3,&#42;</sup> · Lei Yang<sup>1,&#42;</sup> · Lin Liu<sup>4</sup> · Shaoqing Xu<sup>5</sup> · Mingyu Ma<sup>6</sup> · Helong Huang<sup>1</sup> · Peiliang Wu<sup>7</sup> · Caiyan Jia<sup>8</sup> · Xiangru Huang<sup>3</sup> · Chen Lv<sup>1,†</sup>

<sup>1</sup>Nanyang Technological University · <sup>2</sup>Zhejiang University · <sup>3</sup>Westlake University · <sup>4</sup>Dalian University of Technology · <sup>5</sup>University of Macau · <sup>6</sup>Northwestern Polytechnical University · <sup>7</sup>Yanshan University · <sup>8</sup>Beijing Jiaotong University<br>
<sup>&#42;</sup>Equal contribution · <sup>†</sup>Corresponding author

**Would the robot have recovered on its own?**<br>
We replay matched robot decisions to separate spontaneous recovery from the effect of a correction. In 2,048 LIBERO-PRO starts, training with the evaluated task added **6.40 points [2.61, 10.19]** relative to training without it.

[arXiv:2612.48327](https://arxiv.org/abs/2612.48327) · [Cite](#citation) · [Paper PDF](docs/paper.pdf) · [LaTeX source](docs/paper-source.zip) · [Project page](https://modaxiansheng.github.io/Interject-Project/) · [Videos](https://modaxiansheng.github.io/Interject-Project/#films) · [GitHub](https://github.com/modaxiansheng/Interject) · [ModelScope](https://www.modelscope.ai/models/songziying/Interject-VLA) · [Results](results/NUMBERS.md) · [Full benchmark evaluations](leaderboard/) · [Quick start](#quick-start)

<img src="docs/assets/performance.png" width="98%" alt="Five controllers on the tasks with the largest visual-gate gains and on all matched starts, with Qwen check times">

</div>

The largest observed task gains of the visual gate over the VLA alone were **+41.67 points** on LIBERO-PRO Object 8 (24 starts), **+11.11** across four tied RoboCasa365 tasks (72 starts) and **+12.50** on RoboTwin Open microwave (40 starts). We selected these tasks after comparing all 100. The history gate matched the visual gate on all 136 outcomes. Object 8 required no Qwen checks. The **All** column reports all 2,260 starts across the three benchmarks.

On LIBERO-PRO task changes, the learned supervisor raised success from 22.66% to 41.02% (**+18.36 points**) on 256 familiar-task starts. The visual gate raised success from 25.00% to 39.58% (**+14.58 points**) on a separate set of 240 starts. Each gain uses the VLA alone on the same starts as its baseline.

Median Qwen time per visual check was 1.46 s on LIBERO-PRO, 0.72 s on RoboCasa365 and 0.81 s on RoboTwin 2.0. The timers include both answer orders and any cue generation. They exclude queueing and robot motion. [Reproduce Figure 1](docs/figure-source.zip)

**Interject** compares a correction with what the same frozen robot policy can do from the same checkpoint. One continuation identifies likely failures. A second, independent continuation estimates how often the robot can still finish before the deadline.

<img src="docs/assets/replay.png" width="100%" alt="One saved state, two futures, the value of interrupting, and a supervisor in closed loop">

## What changes in closed loop?

Five controllers share the same starts and deadlines. The visual gate uses a frozen Qwen contact judgment and changes the decision rule. The trained action scorer is a separate experiment. Rates below are percentages.

| Benchmark | Starts | VLA alone | Stall rule | Task lookup | History gate | Visual gate | Δ vs. history (95% interval, pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LIBERO-PRO | 960 | 58.75 | 55.94 | 62.71 | 63.23 | 63.65 | 0.42 [-0.86, 1.69] |
| RoboCasa365 | 900 | 60.56 | 59.89 | 60.33 | 60.89 | 61.33 | 0.44 [0.01, 0.88] |
| RoboTwin 2.0 | 400 | 82.50 | 84.50 | 84.25 | 85.50 | 84.25 | -1.25 [-4.20, 1.70] |

The three primary controls were the unassisted VLA, the stall rule and task lookup. Seven of the nine contrasts favored the visual gate. On RoboTwin it tied lookup and trailed the rule by one success. Three intervals had positive lower endpoints. The prespecified criterion of nine positive effects was unmet.

The 800-start and 1,200-start RoboTwin follow-ups used revised decision rules on distinct starts. The visual gate solved 682 and 996 episodes. The history gate solved 683 and 998. The paired records retain both studies separately.

## Which information helps a supervisor?

On identical starts, a Qwen supervisor trained with the task solved 1,331 of 2,048 episodes. Its counterpart trained without it solved 1,200. The familiar adapter intervened 44 fewer times. Each adapter trained on 24 tasks and served in both roles.

<img src="docs/assets/rotation.png" width="100%" alt="Four adapters, each trained without one group of tasks, and the three runs of every start">

| Comparison | Starts | Gain | Loss | Change in points [95% CI] |
| --- | ---: | ---: | ---: | ---: |
| Familiar − held out | 2,048 | 176 | 45 | +6.40 [2.61, 10.19] |
| Familiar − VLA alone | 2,048 | 109 | 28 | +3.96 [1.22, 6.69] |
| Held out − VLA alone | 2,048 | 53 | 103 | −2.44 [−6.24, 1.36] |
| Current − shuffled views | 1,280 | 11 | 16 | −0.39 [−1.18, 0.40] |
| Task only − labeled lookup | 1,024 | 16 | 51 | −3.42 [−6.11, −0.73] |

A lookup solved 35 additional episodes when given the perturbation type (Holm-adjusted p = 0.029). Under a fixed decision rule, the current view offered no clear advantage over a view from another start. Only 300 of 1,280 fallback trajectories had a matched opportunity for the judge to change a request.

The two input tests share starts. Within each task and perturbation, camera windows move between starts at the same check index. The policy and the object localizer keep their own views. A separate repeat of the current-view controller changed 20 outcomes. Shuffling changed 27.

### Sensitivity to training seeds

On a separate fixed panel of 1,024 familiar and 384 held-out starts, we average gains across three training seeds within each task. The familiar minus held-out gap is +2.77 [−1.13, 6.66] points. The interval measures task variation. Each threshold uses 128 calibration starts.

| Training seed | Threshold | Familiar gain | Held-out gain | Gap in points [95% CI] |
| --- | ---: | ---: | ---: | ---: |
| 0 | 46.12 | +5.47 | +0.78 | +4.69 [0.85, 8.52] |
| 1 | 30.79 | +3.22 | -0.52 | +3.74 [−1.05, 8.54] |
| 2 | 19.08 | +2.73 | +2.86 | −0.13 [−6.05, 5.79] |

Running the no-image arm on its own solved 820 of 1,280 starts, compared with 818 in the original batch. In the 632 starts that never called the judge, it solved 621 in both runs. The shortfall there cannot be attributed to a visual intervention. The rerun is descriptive.

## What happens when the robot reaches for the object at its first stall?

On RoboTwin 2.0, each of ten tasks contributes 100 clean starts and 100 randomized starts. Every policy uses the same instructions, initial states and step limits. When a pregrasp cannot be planned, the robot keeps acting without a second attempt.

| Condition | Starts | VLA alone | Reset | Pregrasp policy | Pregrasp − VLA [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: |
| All | 2,000 | 1642 | 1676 | 1648 | +0.30 [−1.42, 2.02] |
| Clean | 1,000 | 837 | 858 | 836 | −0.10 [−2.24, 2.04] |
| Randomized | 1,000 | 805 | 818 | 812 | +0.70 [−0.69, 2.09] |

We observed 343 eligible stalls in the pregrasp arm and executed 173 pregrasps. The primary contrast includes all 2,000 starts. The pregrasp policy gained 21 episodes and lost 15 against the VLA alone. The task-level interval is in percentage points. Relative to the reset policy, the change was −1.40 [−5.04, 2.24] points. We excluded all 200 feasibility starts before evaluating either contrast.

Pregrasp ran on 8.65% of starts. At that rate, the checkpoint estimate predicts a gain of 4.03 points. Its uncertainty alone puts the forecast between 0.3 and 6.0 points. We observed a gain of 0.30 points for pregrasp and 1.70 for reset, against a reset forecast of 2.61.

Holding the source estimate fixed, pregrasp fell 3.73 points short of the forecast (observed minus predicted, −3.73 [−6.80, −0.66]). Excluding the bell task from the source gives a forecast of +2.41 and an error of −2.11 [−4.37, 0.14].

Among the 173 starts with a pregrasp, the VLA alone failed on 157 and succeeded on 16. Pregrasp reversed 21 failures and 15 successes. This post hoc breakdown uses one run per policy per start.

[Paired outcomes, protocols and independent checks](docs/supplement.zip) · Extract the archive and run `python3 verify.py` with NumPy and SciPy.

[Extended comparison](docs/comparison.pdf) · [Paired episodes and code](docs/closed-loop.zip) · [Interactive results](https://modaxiansheng.github.io/Interject-Project/#controllers)

Extract the paired archive and run the following commands at its root with Python 3.10+ and SciPy.

```bash
python3 check_closed_loop.py
```

## Watch the robot act

[Compare two runs from the same checkpoint](https://modaxiansheng.github.io/Interject-Project/) and switch between front and wrist cameras. In **Stove**, a pregrasp helps the robot finish. In **Two pots**, the policy can finish on its own. The [video gallery](https://modaxiansheng.github.io/Interject-Project/#films) follows all three policies through their tasks from multiple viewpoints.

The [public companion repository](https://github.com/modaxiansheng/Interject-Project) contains the website, recorded simulation clips, manuscript and numerical analysis package. The clips are illustrative replays. The benchmark estimates come from the paired studies below.

## Three benchmarks

The upper rows compare the same starting states in closed loop. The final row asks a separate question in replay. At checkpoints where one continuation fails, how much does a reset add over a fresh continuation?

| Measure | LIBERO-PRO | RoboCasa365 | RoboTwin 2.0 |
| --- | ---: | ---: | ---: |
| Paired starts | 1,600 | 2,500 | 2,000 |
| VLA alone | 52.63% | 58.04% | 81.45% |
| VLA with a reset at a queried stall | 49.94% | 57.28% | 82.10% |
| Closed-loop change in points | −2.69 | −0.76 | +0.65 |
| Net reset gain at likely failures in replay, points | +0.50 | +2.13 | +10.55 |

## How the supervisor acts

<img src="docs/assets/pipeline.png" width="100%" alt="Offline replay, preference learning, threshold calibration and the budgeted Qwen decision in closed loop">

The visual gate asks a frozen Qwen3.5-4B about contact twice, with the answers in both orders, and combines the replies with hand motion and earlier runs.

<img src="docs/assets/supervisor.png" width="100%" alt="The visual gate: two camera views, two answer orders, and the decision to continue or interrupt">

The three-benchmark stall rule uses motion alone. In the separate LIBERO-PRO experiment, a timer or a stall can prompt a query. Qwen sees camera images, the task and robot progress. It intervenes only when a correction clears the calibrated margin over continuing.

To regenerate the figures, unpack the [figure sources](docs/figure-source.zip) and run the scripts in `manuscript/figures/` as shown in the included README. In the same archive, install ReportLab and run `python3 evidence-views/effects.py` to check the paired outcomes by condition and the independent task intervals. Use `python3 evidence-views/plates.py` to reproduce the task plot and five pages of camera sequences.

## Quick start

Clone the repository and run the check from the root.

```bash
git clone https://github.com/modaxiansheng/Interject.git
cd Interject
python3 reproduce.py --query-only
```

Python 3.10+ and the standard library suffice to verify the recorded RoboTwin decisions on **2,000 independent starts**. The [paper](docs/paper.pdf) and [illustrations](docs/figures.pdf) show how the response to a reset depends on the task.

| Goal | Run from the root | Requirements |
| --- | --- | --- |
| [Rebuild the paper tables](docs/reproduce.md) | `python3 reproduce.py` | NumPy and SciPy |
| [Inspect the experiment plan](robotwin/query_timing/README.md) | `bash robotwin/query_timing/run.sh --plan` | Bash and Python |
| [Run the CPU test suite](tests/README.md) | `python3 tests/run_all.py --slow` | [Test requirements](requirements/tests.txt) |
| [Recheck the trained RoboTwin gate](robotwin/training/README.md) | `python3 tests/test_robotwin_fit.py` | NumPy and Bash |
| [Replay a real block in simulation](robotwin/query_timing/README.md#3-run-a-live-pilot) | Three arms on ten starts | RoboTwin assets, LingBot-VLA and a compatible GPU |
| [Open the interactive demo](docs/index.html) | Open `docs/index.html` locally | Any modern browser |

For the full numerical checks, install the CPU dependencies in an isolated environment. On CPython 3.12, [the pinned CPU environment](requirements/cpu-py312.txt) also includes the test suite dependencies.

```bash
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements/analysis.txt
python3 reproduce.py
```

On RoboTwin, the pooled threshold selects uninterrupted execution for both the image and text supervisor. The timing comparison below uses a motion rule and calls no language model.

The regenerated file `runs/RESULTS.md` must match [the published tables](results/NUMBERS.md). The [standalone analysis ZIP](docs/analysis.zip) contains the same [readable Python sources and inputs](analysis/). It can be extracted and run separately.

## What earns credit for a recovery?

On RoboCasa365, resets succeed on 12.97% of likely failures. Continuing from the same checkpoints succeeds on 10.84%. The estimated benefit is **2.13 points**, with a 95% task interval from −2.47 to 6.60.

| Benchmark | Checkpoints | Reset success | Success on continuing | Net gain in points [95% interval] | Increase in break-even precision |
| --- | ---: | ---: | ---: | ---: | ---: |
| LIBERO-PRO | 1,739 | 6.22% | 5.72% | +0.50 [−1.54, 2.41] | +10.52 pp |
| RoboCasa365 | 456 | 12.97% | 10.84% | +2.13 [−2.47, 6.60] | +20.07 pp |
| RoboTwin 2.0 | 915 | 20.98% | 10.42% | +10.55 [0.70, 19.08] | +13.05 pp |

Break-even precision is the estimated fraction of flagged states that must be likely failures for the benefits of resetting to offset harm elsewhere. This calculation extrapolates from checkpoint averages under two different assumptions about spontaneous recovery. It does not estimate the effect of deploying a detector. Full episodes also depend on when the supervisor queries, how often it acts and which states it visits.

## Do corrections help over a whole episode?

The first-stall rule below can execute one reset. It uses motion signals and a three-query budget. Each row compares the rule with an uninterrupted run on the same starts.

| Benchmark | Policy | Starts | Plain | First-stall | Change in points [95% task interval] |
| --- | --- | ---: | ---: | ---: | ---: |
| LIBERO-PRO | π₀.₅ | 1,600 | 842 | 799 | −2.69 [−6.05, 0.67] |
| RoboCasa365 | Xiaomi-Robotics-1 | 2,500 | 1,451 | 1,432 | −0.76 [−2.56, 1.04] |
| RoboTwin 2.0 | LingBot-VLA | 2,000 | 1,629 | 1,642 | +0.65 [−0.18, 1.48] |

The single-adapter LIBERO-PRO evaluation used a different threshold from the three-seed analysis. At that operating point, the **Qwen3.5-4B supervisor** intervenes on a third of the familiar starts. It gains 64 successes in 1,024 pairs on familiar tasks (+6.25 points) and loses 15 in 384 pairs on held-out tasks (−3.91 points). The contrast is 10.16 points [2.10, 18.21]. The corresponding advantage over a lookup on familiar tasks is 0.39 points [−1.77, 2.55].

## Which stalls respond to a reset?

The first stall identifies a point where a robot may need help. Interject measures whether a correction changes the outcome at that point. The controller checks arm motion between queries and keeps its last query available for a stall. It reads no simulator failure label.

Across 2,000 RoboTwin starts, saving a query for a stall solved 1,676 episodes. Spending the first three queries immediately solved 1,669. The prespecified difference was +0.35 points [−0.33, 1.03]. Against uninterrupted execution (1,647 successes), saving a query gained 46 episodes and lost 17.

On these starts, the first stall arrives late in 47 cases. The robot fails unaided in 45 of them. Resetting the arm recovers ten of those failures. Opening the microwave accounts for nine rescues. Discarding bottles produces the most late stalls and just one rescue.

[View the complete figure gallery](docs/figures.pdf) · [Check the stall counts](docs/robotwin-stalls.csv) · [Replay instructions](robotwin/query_timing/README.md#check-the-two-repeated-blocks)

[Query protocol and code](robotwin/query_timing/) · [Task and scene conditions](docs/robotwin-stalls.csv) · [Paired records](analysis/evidence/independent_bins.json) · [Estimator](analysis/control/independent.py)

## Code and reproducibility

- **Numerical results.** [Analysis notes](analysis/README.md) describe the input granularity, estimators, uncertainty and checks. The repository verifies both hashes and numerical results.
- **Simulation.** Follow [LIBERO-PRO](docs/reproduce.md#libero-pro), [RoboCasa365](robocasa365/README.md) or [RoboTwin 2.0](robotwin/README.md). See the [installation guide](docs/install.md), [record formats](docs/data_format.md) and [calibration rule](docs/threshold_rule.md).
- **Training.** The [RoboTwin supervisor recipe](robotwin/training/README.md) builds all four task-family folds, trains the adapters and calibrates a single threshold. Run `python3 tests/test_robotwin_fit.py` to verify the decision on CPU. Raw training buffers, model weights and trained adapters are separate inputs.
- **Paper and graphics.** Download the [TeX source](docs/paper-source.zip) and [figure sources](docs/figure-source.zip). The [static website](docs/index.html) works offline, except for the videos. The two remote mirrors preserve the same code and evidence.

## Citation

**[Interject: Measuring the Value of Interrupting a Robot Policy](https://arxiv.org/abs/2612.48327)**<br>
Ziying Song, Zejian Kang, Lei Yang, Lin Liu, Shaoqing Xu, Mingyu Ma, Helong Huang, Peiliang Wu, Caiyan Jia, Xiangru Huang, and Chen Lv. *arXiv:2612.48327* [cs.RO], 2026.

[DOI: 10.48550/arXiv.2612.48327](https://doi.org/10.48550/arXiv.2612.48327) · [BibTeX file](docs/interject.bib) · [Export from arXiv](https://arxiv.org/bibtex/2612.48327)

```bibtex
@misc{song2026interjectmeasuringvalueinterrupting,
      title={Interject: Measuring the Value of Interrupting a Robot Policy},
      author={Ziying Song and Zejian Kang and Lei Yang and Lin Liu and Shaoqing Xu and Mingyu Ma and Helong Huang and Peiliang Wu and Caiyan Jia and Xiangru Huang and Chen Lv},
      year={2026},
      eprint={2612.48327},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2612.48327},
}
```

## License

The code is released under the [Apache License 2.0](LICENSE). Short passages adapted from other projects keep their licences, listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Simulators, policies, model weights and assets are not included and have their own terms, some of them non-commercial. The licence does not cover rendered simulator frames and videos, which show third-party 3D models.

## Acknowledgements

This work builds on:

- **Benchmarks and simulators:** LIBERO and LIBERO-PRO, RoboTwin 2.0, RoboCasa365, robosuite, MuJoCo, SAPIEN
- **Policies:** pi0.5 and openpi, LingBot-VLA, Xiaomi-Robotics-1
- **Models and tools:** Qwen3.5, RPent and RLinf, XPolicyLab, LeRobot, PyTorch, Hugging Face Transformers

We thank their authors for releasing their work.
