# Interject on RoboCasa365

[Run the policy](../robocasa365/README.md) · [Episode records and checksums](../evidence/Interject-RoboCasa365-evaluation.zip) · [All tasks](../evidence/tasks.csv) · [Paper](https://arxiv.org/abs/2612.48327)

## Scope

We keep the base policy and [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a) frozen. A motion or gripper event can trigger a visual check. The policy receives at most one intervention per episode. All recovery actions consume the original step budget. Each episode starts without a history of prior outcomes. The [research paper](https://arxiv.org/abs/2612.48327) studies interruption on paired samples. The leaderboard experiments use a separate inference-only implementation.

The base policy is [Xiaomi-Robotics-1-RoboCasa365](https://huggingface.co/XiaomiRobotics/Xiaomi-Robotics-1-RoboCasa365). The harness compares the current workspace and hand image against a previous observation. Grasp protection and motion history constrain a brief recovery. The controller consumes no success flags. The simulator evaluates termination.

Earlier research included target-task outcomes, including composite unseen tasks. The current candidate reads no task-specific lookup table or previous trial outcomes. The preflight used the 34 seen tasks. We request review of the distinction under the [agentic eligibility rules](https://github.com/robocasa-benchmark/leaderboard#agentic-submissions) before listing.

## Interruption rule

Every 16 actions the frozen base policy requests a new action chunk. The [monitor](../robocasa365/rc_rank/gate.py) uses motion over 48 and 96 steps, gripper switches and a history of attempted empty closures. It waits at least 96 steps between checks, protects closed grasps wider than 12 mm and requires 112 steps left in the task. The judge compares two workspace views with the current wrist view. We reverse the order of two answers and decode greedily with thinking disabled.

There are two routes to a retry. Both answers can indicate a clear miss. Alternatively, an ambiguous decision can recur after 96 steps with at least six consecutive empty-closure observations, a closed gripper narrower than 6 mm and a stationary or pinching event. An explicit agreement to keep going vetoes a retry. The [recovery](../robocasa365/rc_rank/run_fix.py) issues six neutral commands, lifts towards the initial height for up to 40 steps, then returns toward the initial hand position for up to 60. All actions are charged to the task horizon. The policy resumes from the new observation. Each episode allows three visual checks and one intervention.

Of 1,985 checks, 328 triggered a retry through agreement about a miss and 28 through the empty-closure rule. The first answer was B on every check. With this response imbalance the result cannot isolate a benefit from visual reasoning. No failure label enters the monitor. This run has no closed API, online training or inter-episode updates.

### Overlap with previous experiments

The earlier paper included a 900-start paired RoboCasa365 comparison and a separate stall-rule study. All 2,500 identifiers in this full evaluation also occur in the [stall-rule start table](../../robocasa365/closed_loop/jobs_official2500.csv). We ran the hybrid and base trajectories again. We make no claim of previously unseen test identifiers. The controller has no access to the prior outcomes. The organizers determine whether the prior exposure is compatible with the track.

To reproduce the full-sample reporting rule, run `RC_CAMERA_REVIEW=single-uniform bash leaderboard/robocasa365/run.sh` from the repository root. Strict mode without this variable stops on any diagnostic warning. The reported run retained the single BreadSelection warning at seed 1848. The camera check runs outside the policy.

## Results

| Split | Episodes | Interject |
| --- | ---: | ---: |
| atomic_seen | 900 | 81.33% |
| composite_seen | 800 | 58.63% |
| composite_unseen | 800 | 32.75% |
| All tasks | 2500 | 58.52% |

The matched base-policy control obtained 58.48% on the same 2,500 start identifiers. This control is for analysis only.

The average difference across 50 tasks was +0.04 percentage points (descriptive 95% task-level t interval -1.65 to +1.73). The instructions matched in 2,487 pairs. This comparison does not establish that intervention improves performance.

| Candidate decision | Pairs | Base failed, candidate succeeded | Base succeeded, candidate failed |
| --- | ---: | ---: | ---: |
| Intervened | 356 | 31 | 46 |
| No intervention | 2,144 | 146 | 130 |

The candidate queried the judge in 1,172 episodes. Interventions depend on the observed trajectory. Both policies ran independently. Outcome changes also occur without intervention, so neither direction of change identifies a causal effect.

### Camera diagnostic

The zero-alert check failed. The near-uniform image diagnostic flagged 1 candidate and 0 control episodes. The render buffer checks on those episodes recorded no faults. We retained every original rollout. Excluding the flagged pair yields a task-weighted 58.534% against 58.491%. Allowing every flagged candidate outcome to vary bounds the complete candidate mean between 58.52% and 58.56%.

## Reproduction

The [evaluation download](../evidence/Interject-RoboCasa365-evaluation.zip) includes `Interject-RoboCasa365-reproduction.tar.gz`, SHA-256 `120bfe6c778700299458b2e425e8df6260ff69db36ed8981fb11535a86cf1f2c`.

The launcher replaces our scheduler with portable commands. The policy and score tables passed offline verification. The measured rollouts came from the original cluster run. Reproducing the complete simulation on a fresh installation remains an independent check.

Cluster summary SHA-256 `5624e4577209ec92dc77c34ce07628f6ccddba6074869c3404584169b29efe56`.
