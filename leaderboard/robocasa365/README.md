# Interject on RoboCasa365

This kit runs the two frozen policies on 50 target tasks in pretraining kitchens. Each task has 50 reset seeds. The input tables are identical across the two arms after sorting by start identifier. Use the agent arm to obtain the three component rates requested by the [RoboCasa365 agentic track](https://github.com/robocasa-benchmark/leaderboard#agentic-submissions). Use both arms to estimate a paired difference. An official rank requires independent verification.

## Run

Use a fresh Linux worker with Python 3.11, venv, pip, Git, curl, a CUDA 12.8 compatible driver, EGL and one visible accelerator. The original workers each had 12 CPU cores, an 80 GB GPU, 200 GB RAM and 64 GB shared memory. Allow substantial local storage for the two checkpoints and the simulator assets. Check the publisher terms before fetching these files. Use a private container or VM. The local Xiaomi inference server uses a pickle protocol on loopback, so untrusted processes must not share its network namespace.

From this directory use `RC_CAMERA_REVIEW=single-uniform bash run.sh` to reproduce the reporting rule for the full sample. Without the environment variable, the default strict export stops on a warning. This clones the [Interject release](https://github.com/modaxiansheng/Interject/tree/04f3b34fa91508fa292679bd51130dbd3333cc67), installs the simulator and inference environments, verifies the two models, evaluates the 2,500 agent episodes and writes `runs/results/rc_rank_rates.json`. No training, access tokens, prior outcome tables or external model service are used.

- `bash run.sh audit` checks source integrity and the two full start tables without a GPU or network.
- `bash run.sh prepare` prepares dependencies and validates job assignments without starting a simulation.
- `bash run.sh both` also evaluates the independent baseline. It writes the 5,000 records in two compressed files plus per-task and per-category comparisons under `runs/results/`.
- `PREPARED=1 bash run.sh both` reuses installed environments. Set `INTERJECT_ROOT` to an existing clean checkout at the revision in `sources.json`. Set `PY_SUP`, `PY_ROBOCASA`, `PY_XR`, `SUP_MODEL` and `SUP_RC_XR_MODEL` to use existing environments and checkpoints. Use `RESULTS` to change the run directory. Reuse a directory only when resuming the same experiment.

For parallel execution, prepare once on shared storage. Run `python3.11 evaluate.py --upstream /path/to/Interject --arm interject --slot 0` on one isolated worker per slot. Use slot IDs 0–2 for interject and 0–3 for plain. Use the same output path on all workers. After all slots finish run `python3.11 summarize.py` for the agent, or `/path/to/Interject/envs/qwen/bin/python summarize.py --paired` for both. An incomplete shard fails the coverage check. Preserve technical failures and resume only uncompleted identifiers.

For the paired analysis with the same diagnostic rule use `RC_CAMERA_REVIEW=single-uniform bash run.sh both`. A fresh setup pins judge packages in requirements-judge.txt. The judge uses the PyPI CUDA 12.6 build of PyTorch 2.7.1. The simulator and base-policy environments use their own pinned CUDA 12.8 packages. The setup command verifies weights, source commits and runtime imports. A separate support checkout is necessary even if you already cloned the current Interject repository.

## Experimental boundary

The simulator is RoboCasa 1.0.1, pinned at 7bfc60c9. The base policy is [Xiaomi-Robotics-1-RoboCasa365](https://huggingface.co/XiaomiRobotics/Xiaomi-Robotics-1-RoboCasa365), with four observations at interval two, crop 0.95, SDPA and replanning every 16 actions. The random noise stream is keyed by episode seed and policy call. Initial construction uses seed 7. Each episode uses its original task horizon and one of the reset seeds 7–2506.

[Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a) is frozen. At an eligible motion or gripper event the agent shows the judge two workspace views from different times and the latest wrist view. It asks two order-balanced questions with greedy decoding and thinking disabled. Subject to grasp protection, the agent can act on agreement about a miss or on a repeated empty closure with ambiguous votes. It checks at most three times and intervenes at most once. All recovery actions consume the original budget. The stopping logic reads the evaluator's success and timeout conditions. The decision rule receives only the instruction, camera images, robot observations and the current episode's recent commands.

The prior research used target-task histories. This evaluation uses a separate inference-only rule with no access to those tables or cross-episode outcomes. A preflight covered six different practice seeds on each of the 34 seen tasks. No held-out composite task had a special-case rule. Disclose that history to the organizers when requesting eligibility review.

The three component denominators are 900, 800 and 800. The pooled score weights each of the 50 tasks equally. In the paired analysis, report both directions of an outcome change with and without an action, plus agreement of text instructions. Replay noise can change the outcome even with no intervention. Do not attribute every changed outcome to the judge.

## Provenance

The kit retains the evaluated gate, model-facing code and job lists. It replaces the private scheduler with a portable launcher. The versioned repository provides the renderer checks and model service. Only the online observation utilities from the simulator helper are included. The artifact manifest is separate from the cluster deployment signatures recorded in `sources.json`. Dependency files in that pinned repository specify the Python package versions, simulator assets and model checksums. The portable setup and the two environments may differ in their system drivers and execution order. Exact numerical replay across hosts is not guaranteed.

## Camera diagnostic

The default export requires zero diagnostic alerts. The original cluster run triggered a uniform-image alert at a policy call. Such an alert reports a view dominated by one color. It cannot establish a rendering failure on its own. The evaluation records simulator buffer errors independently. The policy and endpoint never change in response to this diagnostic.

For the separately reported sensitivity analysis use `RC_CAMERA_REVIEW=single-uniform bash run.sh both`. This retains every completed rollout. The extra review accepts only one uniform-image warning per affected episode and requires zero buffer faults, rebuilds, retries and bad depth readings. Other anomalies stop export. The optional review applies to both arms. `camera_diagnostics.json` for a single policy or `camera_paired_diagnostics.json` for both lists the affected identifiers, rates obtained by removing those pairs with equal task weights, and bounds if every flagged outcome changes. Report these alongside the complete sample. A nonempty list of alerts fails the zero-alert check.
