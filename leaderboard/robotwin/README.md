# Interject on RoboTwin 2.0

The policy is the released [MINT-SJTU Evo-1 RoboTwin clean checkpoint](https://huggingface.co/MINT-SJTU/Evo1_RoboTwin2_clean/tree/ce8c583724706fbf7a03c17237761c65bf6813a7) and a frozen [Qwen3.5-4B judge](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a). The checkpoint author reports 50 clean demonstrations per task across all 50 tasks. This evaluation adds no training. The [XPolicyLab adapter](https://github.com/XPolicyLab/XPolicyLab/tree/51f42a51f8a22f5368679798a6cb84680940c215/policy/Evo_1) contains data preparation, training and deployment entry points. The [InternVL3-1B release](https://huggingface.co/OpenGVLab/InternVL3-1B/tree/4415a3b810e636d11dfa86b0e9ba40bb00535aa8) provides the backbone configuration and tokenizer. The policy loads every retained parameter from the final checkpoint. No alternate backbone weights are used to fill missing tensors.

## Dependencies

Use an isolated one-device worker with an 80 GB accelerator, 200 GB RAM, 12 CPU cores, a Vulkan driver, SAPIEN and cuRobo. The simulator uses the official renderer, expert and robot. Prepare clean checkouts and set absolute paths for the following shell variables.

| Variable | Source |
| --- | --- |
| RT | [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin/tree/11702113eb0ef07d57222e2de88770d020b925c5) at 11702113, including the official embodiment, object and background assets. Run scripts/update_embodiment_config_path.py as directed by that repository. |
| XPL | [XPolicyLab](https://github.com/XPolicyLab/XPolicyLab/tree/51f42a51f8a22f5368679798a6cb84680940c215) at 51f42a51 |
| EVO | [Evo-1](https://github.com/MINT-SJTU/Evo-1/tree/5fd14b015013c4fd0aacf5f8f48f868ca9b870a2) at 5fd14b01 |

Set `PY_RT` to the simulator Python and `PY_EVO` to the policy Python. The base Python 3.11 environments match [the pinned Interject dependency lists](https://github.com/modaxiansheng/Interject/tree/04f3b34fa91508fa292679bd51130dbd3333cc67/robotwin/setup). Use the policy package environment specified by requirements_lingbot.txt, without loading a LingBot model. The adapter loads the pinned transformers 4.39.0, tokenizers and timm wheels listed in pypi_ext.json in an isolated temporary directory. Set `PY_SUP` to the [supervisor Python](https://github.com/modaxiansheng/Interject/blob/04f3b34fa91508fa292679bd51130dbd3333cc67/requirements/supervisor.txt), and `SUP_MODEL` to the Qwen snapshot. Export the four runtime variables. Check publisher licenses before downloading models, code and assets.

## Procedure

Run from the unpacked directory. Python 3.11 with huggingface_hub is sufficient for the downloader. Use fresh private work storage. The commands download the pinned Evo-1 checkpoint, the required InternVL metadata and adapter wheels from the original publishers. They execute code from the pinned local checkouts. Model inference uses offline paths.

```bash
"$PY_SUP" prepare.py --xpl "$XPL" --evo "$EVO" --rt "$RT" --download
python3.11 evaluate.py admit --rt "$RT" --slot 0
python3.11 evaluate.py admit --rt "$RT" --slot 1
python3.11 evaluate.py seal --slots 1
python3.11 evaluate.py policy --rt "$RT" --slot 0
python3.11 summarize.py
```

The two expert slots may run concurrently on separate workers. Use the same shared `--work` directory throughout. To parallelize inference set `--slots` to a value from 1 to 10 when sealing, then run one isolated policy job for each zero-based slot. Keep the same slot assignment when resuming a technical failure. Running `prepare.py` without arguments verifies the fixed inputs. Adding only `--xpl` and `--evo` reproduces and verifies the adapter code without downloading models.

## Scoring and scope

Each task has two conditions on Aloha-AgileX, demo_clean and demo_randomized. Evaluate the first 100 expert-valid seeds in each condition starting from 100000. Keep failed and unstable expert candidates in the eligibility ledger. Their inclusion there is separate from policy success. Cache successful instructions and seeds under an immutable hash. The portable launcher seals all ledgers at once. The cluster launcher can schedule disjoint batches as each ledger reaches 100 accepted seeds. Both use the same ordered selection rule and full 10,000-start denominator.

Evo-1 uses 14 joint values, three RGB cameras, per-task normalization, a nine-step smoothing kernel and 37-step action chunks. The controller checks motion and gripper behavior. A visual intervention can briefly rephrase a subgoal or reverse a short open-hand path. At most three checks and one intervention are allowed within the original action budget. No success signal, expert action or hidden object pose enters the policy. The evaluator alone handles the episode end condition.

The output contains the 50 task rates for both environments, their equal average and a private trajectory archive. All percentages must be interpreted as local until the [organizers](https://robotwin-platform.github.io/leaderboard.html) verify the entry. A published clean-only result for Evo-1 is not a same-run control.

## Image acquisition

The actuator executes each joint command in order. Each step advances the original physics and termination checks, synchronizes the renderer and reads joint state. The original shader is the default. Illumination and image resolution retain the benchmark settings. The adapter overwrites its observation buffer on each update. This runner omits intermediate camera captures within an action chunk whose images would be overwritten before the next inference. The last observation of every action chunk and any recovery path uses the full camera pipeline. The agent sees none of the simulated task state used by the expert.

Use `RT_CAPTURE_EVERY_STEP=1` on a separate empty output directory for the slower diagnostic that requests intermediate images too. Never combine the two acquisition schedules within one evaluation.
## Camera timeouts

The default supervisor tries the original SAPIEN renderer. If a camera call stops advancing, it confirms the blocked camera stack twice. Two failed native attempts on the same incomplete start enable the [published compatibility shader](https://github.com/modaxiansheng/Interject/tree/04f3b34fa91508fa292679bd51130dbd3333cc67/robotwin/render_guard) for that start alone. The guard handles rays whose origin contains a NaN by sending them to the miss shader. It changes a temporary copy. See SHADER_LICENSE.txt. A Vulkan ErrorDeviceLost exception at the same camera stack also counts as a camera failure. Other exceptions do not qualify.

Before a guarded trial the runner compares the two shaders on four separate technical inputs in probe.json. It requires byte-identical model images, joint paths, end-effector positions and action proposals as well as matching random-state signatures. Probe outcomes never enter the benchmark table. The program records checks in probe_*.json and worker ranges in interject/trace_*.jsonl. Each range includes its beginning and excludes its end. Disclose any use of this fix when requesting a listing. Equivalence on four prefixes cannot establish equivalence for every scene.

Set RT_NATIVE_ONLY=1 before running the policy to disable all camera recovery for a separate native-only diagnostic. Use a fresh work directory when switching settings. A stalled frame can leave the diagnostic incomplete. The original runs used the benchmark renderer with its 1,250-second hard timeout before this issue appeared. Later launches also check for unresponsive camera calls after 210 seconds of inactivity. All pre-existing completed rows have been retained.

### Device-lost diagnostics

One original worker stopped at the same unfinished place_mouse_pad observation twice. Both traces ended in camera.take_picture. The first supervisor recognized Vulkan Queue::submit device loss but logged the Device::waitIdle form as a process error. The recovery check matched both recorded output hashes to the failed camera calls before admitting that start to the four-input shader test. The implementation here also recognizes the waitIdle form automatically when the process aborts with signal 6 in that exact camera stack. It still requires two failed native attempts on one uncompleted start. An error outside camera acquisition never qualifies.

The portable runner schedules the full set in one plan. The cluster originally used disjoint waves and continuation jobs to preserve finished records. Task order, batching and the timing of hardware faults can differ on another machine. Report those differences alongside the seeds, image checks and results.


## Exceptional retry of a right-wrist camera capture

The release includes one conditional extension for randomized move_stapler_pad, case index 66, zero-based valid start 42. The other inputs cannot enter this path. The cluster evaluation retained all complete trajectories, including failures. It moved unfinished suffixes to separate manifests. This portable runner uses the original worker ledger and restarts the same slot instead. Keep the work directory and signed input plan. Do not remove trace records or change seeds.

When both native attempts and two attempts with the published guard have stopped on this input, verify in the worker log that the latter two failed in right-camera acquisition at command 74. Only after exit, run the same policy command on a fresh slot with RT_RETRY_042=fresh. It repeats the independent four-input check and permits two further guarded camera attempts. If these both fail at exactly the same acquisition with no outcome, check both stacks and restart with RT_RETRY_042=secondary. The conditional code checks for the preceding failures and repeats the off-stream comparison with the extended shader. All other inputs continue to use the standard modes. Each label has its own checks. An existing output row is never repeated.

The renderer leaves the closest-hit and lighting programs unchanged. A secondary camera ray with zero accumulated attenuation and invalid direction (all zero or containing NaN) takes the miss path. This can affect subsequent random numbers. Input equivalence on all scenes is unknown. An earlier attempt to change the lighting code failed the four held-out comparisons. The supervisor rejected it before running any scored episode. Identify this episode separately and report its contribution bounds, plus bounds across all guarded starts, in addition to any full result. A single episode can change the overall result by at most 0.01 percentage points. Ask the organizers whether they accept this rendering procedure.
