# RoboTwin 2.0

Policy: LingBot-VLA 4B (`lingbot-vla-4b-posttrain-robotwin`), 50 tasks, configurations clean (`demo_clean`) and rand (`demo_randomized`). The policy is paused at checkpoints; from the same simulator state the actions continue, retry, rephrase, subgoal and pregrasp are branched. Pregrasp is camera-only: Qwen3.5-4B names an object, finds its box in the head image, and depth and camera matrices give the 3D point.

## Choose a workflow

| Goal | Entry point |
| --- | --- |
| Recompute the numerical comparison on CPU | `python3 reproduce.py --query-only` from the repository root |
| Run independent plain, First-three and Reserve episodes | [Query timing](query_timing/README.md) |
| Inspect the original stall-rule comparison | [Results](../results/NUMBERS.md) and [controls](controls/README.md) |
| Generate counterfactual branches or train an alternative | Setup and pipeline steps below |

The paper evaluates the first-stall rule on 2,000 pairs and the independent query-timing contrast on a separate 2,000 triplets. Both use ten task identities with clean and randomized scenes. The three-arm test runs a frozen LingBot-VLA with a programmed decision rule. It does not require a trained supervisor.

The [training guide](training/README.md) covers the branch collection, four task-family folds, final-epoch adapters and threshold selection. The [original protocol](THRESHOLD_RULE.md) records the design before data collection finished. Its final status line describes that date. The [weighting amendment](training/RULES_AMENDMENT_1.md) and training code implement the subsequent calibration. Both supervised variants selected uninterrupted execution on the archived data.

### Additions to XPolicyLab

`policy_adapter/` holds the files that the policy server needs besides the upstream checkouts. `setup/build_env.sh` copies them into the XPolicyLab checkout and `setup/get_resources.sh download` puts the checkpoint configuration in place.

- `XPolicyLab/setup_policy_server_shared.py`: one copy of the weights serves several simulator processes, with separate observations and random numbers per process.
- `XPolicyLab/policy/LingBot_VLA_rep/`: adapter for the published checkpoint. The reordering of states and actions is adapted from a script of the LingBot-VLA authors, see `THIRD_PARTY.md`.
- `lingbot_rep_view/config.json`: the configuration of the published checkpoint without the line `"dtype": "float32"`.

`collect/run_common.sh` checks that they are in place and stops with `MISSING` otherwise.

## Folders

- `env.sh`: all paths and defaults of this part. It sources `../scripts/env.sh`.
- `setup/`: `build_env.sh` (checkouts, two Python environments, compiled parts), `get_resources.sh` with `resources.tsv` (assets and weights with sha256), package lists.
- `policy_adapter/`: additions to XPolicyLab and the checkpoint configuration (above).
- `collect/`: branch collection. `node.py` (scheduler: claims, retries, stop rules), `gen_branches_vpg_c.py` (one worker), `rt_common.py` (tasks, checkpoint rule, prompts, noise keys), `rt_sim.py` (simulator side), `vpg_arm.py`, `loc_cam.py`, `vpg_server.py` (camera-only pregrasp and its server), `vpg_gtlog.py` (ground truth for error analysis; written to the log only), `policy_server_sup.py`, `c_loud.py`, `c_propose.py`, `c_make_jobs.py` and `jobs.csv`.
- `pairs/`: `build_pairs_vpg_rt.py` on top of `build_pairs_rt.py`; `split_rt.py`.
- `closed_loop/`: `cl_node.py` (scheduler), `cl_vpg_rt.py` (one worker), `closed_loop_rt.py` (shared functions), `serve_vpg_cl.py` (supervisor and proposer server), `gate_vpg.py` (the threshold rule), `vis_sup_rtv.py` (image supervisor: training entry, offline scoring), `fwd_chunk.py`.
- `controls/`: rule arms instead of the supervisor.
- `render_guard/`: guarded copy of SAPIEN's ray-tracing shader, and the starters that put it in front of every simulator worker.
- `tests/`: CPU tests.

The supervisor code in `../libero_pro/sup` (tokeniser, loss, LoRA) is shared: the copies used here had the same code. `../libero_pro/gate/uni_gate.py` is only used by the self-test of `gate_vpg.py`.

## Setup

1. `CUDA_HOME=... CC=... CXX=... bash robotwin/setup/build_env.sh` (cuRobo at the pinned commit and Qwen2.5-VL-3B-Instruct allow non-commercial or research use only, see [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md))
2. `bash robotwin/setup/get_resources.sh download` (about 39 GB). Without `download` it only checks sizes and sha256.
3. For experiments that use the language model, set `SUP_MODEL` (Qwen3.5-4B) and `PY_SUP` (a transformers version that knows Qwen3.5) as for LIBERO-PRO. `PY_SUP`, `PY_ROBOTWIN` and `PY_LINGBOT` must be different paths.

`build_env.sh` compiles the five curobo libraries. They are not byte-identical to the ones used for the paper; curobo plans the motions of the expert check, so in rare cases another seed could be skipped.

SAPIEN needs a working NVIDIA Vulkan driver with ray tracing.

## Steps for the branch and supervisor pipeline

| step | command | input | output |
|---|---|---|---|
| 1 collect | `bash robotwin/collect/run_collect.sh` | `collect/jobs.csv` (40 training tasks, seeds 50016-50047) | `$RT_DATA/gen_vpg/out_<unit>.jsonl`, `img/` |
| 2 prepare | `bash robotwin/training/run.sh prepare` | step 1 and `split.json` | Four folds under `$RT_DATA/crossfit/pairs/` |
| 3 train, calibrate | [Four-fold commands](training/README.md#fit-new-adapters-and-score-each-validation-fold) | step 2 and Qwen3.5-4B | Last-epoch adapters and pooled threshold |
| 4 plain policy | `bash robotwin/closed_loop/run_plain.sh` | none | `$RT_RUNS/plain/` |
| 5 supervisor | `UNI_TAU=<tau> CL_ADAPTER=<folder> bash robotwin/closed_loop/run_supervisor.sh` | steps 3, 4 | `$RT_RUNS/sup/` |
| 6 controls | `RULE_ARMS=stall_retry,fixed_retry bash robotwin/controls/run_rules.sh` | step 4 | `$RT_RUNS/rules/` |

Steps 1, 4, 5 and 6 resume with the same command. Steps 2 and 3 verify their inputs and completed outputs. Steps 4 to 6 start from the official evaluation seed range (100000 onward). `CL_SET=train` uses training tasks and seeds 50000–50015, disjoint from branch generation.

For a single exploratory split, `bash robotwin/pairs/build_pairs.sh` uses the held-out tasks and a 20% family validation split. The paper uses the four folds prepared in step 2.

## Variables

Set them before a script is started; use absolute paths.

| variable | meaning | default |
|---|---|---|
| `RT_DATA`, `RT_RUNS` | branch data and pairs; closed-loop results | `$INTERJECT_DATA/robotwin`, `$INTERJECT_RUNS/robotwin` |
| `RT_WORK` | local folder for logs, guarded shader and query images | a new folder below `TMPDIR` for every start; delete it afterwards |
| `RT_HOME` | where `setup/` builds | `$INTERJECT_ROOT/third_party/robotwin_env` |
| `ROBOTWIN_ROOT`, `XPOLICYLAB_ROOT`, `XPL_IMPORT_SHIM` | checkouts, and a folder with a link named `XPolicyLab` | below `RT_HOME` |
| `PY_ROBOTWIN`, `PY_LINGBOT`, `PY_NODE` | python of simulator, policy, schedulers | below `RT_HOME`; `python3` |
| `RT_CKPT_DIR`, `RT_POLICY_NAME` | weights folder, name of the policy checkpoint | `$INTERJECT_ROOT/checkpoints/robotwin` |
| `QWEN_PYTHONPATH`, `QWEN_LD_LIBRARY_PATH` | extra paths for the Qwen servers, which do not inherit the usual ones | empty |
| `C_NGPU`, `VC_SIMS`, `VC_CAND_CARDS`, `VC_LOC_CARDS` | number of GPUs, simulators per GPU, GPUs of the Qwen servers | from `nvidia-smi`; 1 and 8 GPUs were used, other numbers were never tried |
| `VC_*`, `CL_*`, `GX_*`, `G_*`, `RULE_*`, `UNI_TAU`, `VIS_*` | tuning, described in `node.py`, `cl_node.py`, `gx_node.py`, `g_node.py`, `r_node.py` and the run scripts | |

## Renderer guard

With pure black surfaces the official `rt` shader of SAPIEN can produce rays with a NaN origin; enough of them make a frame exceed the GPU time limit, and the simulator then hangs. `rt_guard.py` makes a copy of the installed shader in `RT_WORK` in which such rays go to the miss shader; the installed files are not changed. Every row records the guard and the shader hashes in `render_guard`. All run scripts use it.

`run_check.sh` repeats finished episodes of a run without the guard and compares them. `g_node.py` with `G_SEED=1` and `merge.py` are needed only if a run without the guard has to be continued; `units11.txt` lists the eleven units for which this was done.

## Identity files

`ident_none.json` and `ident_<tag>.json` hold the settings, weights hash and code hashes of an arm; every row carries `ident_sha`, and a run with other values is refused. The files here differ from the lab's frozen files in comments, messages, paths, the points listed under "Differences", and nothing else, so their hashes are different: rows made with the lab's files cannot be mixed with rows made with these. The keys under `code` are paths below `robotwin/`. `rule_c1225`, `rt_family_split_c1225` and `sup_gen_rt_vpg` are salts or record values and must stay as they are.

## Differences from the lab's files

- The check that only GPU 0-3 may be used was removed (`rt_sim.py`, `closed_loop_rt.py`).
- `base_vpg_sha` in the branch rows is a constant (hash of an older generator that is not included) instead of being computed from that file.
- The simulator processes use the time zone `TZ` or UTC; this only affects time strings in the rows.
- The hook that started a faulty policy server for a failure test was removed from `node.py`.
- Explanatory values in the output were translated or carry the new paths: `executor_privileged` in the branch rows, `estimator_note` and `builder` in `stats.json`, and the proposer note for `VC_PROPOSER=objnames` in `c_propose.py`. No script here reads them.
- The `worker` text in the summary of `merge.py` no longer says "frozen".
- `vis_sup_rtv.py` knows the data sets `rtv` and `lp` only; the entries for two older data sets were removed.
- `VC_PROPOSER=objnames` (an older proposer that saw object names) needs a server that is not included; the run scripts refuse it.

## Tests (CPU)

```
python3 robotwin/tests/test_node_fake.py <empty folder>      # scheduler: dead servers, take-over, two schedulers at once
python3 robotwin/tests/test_launch_fake.py <empty folder>    # run scripts of steps 1, 4, 5, 6 with fake servers and simulators, resume, refusals
python3 robotwin/tests/test_rules.py <empty folder>          # rule arms
python3 robotwin/closed_loop/gate_vpg.py                     # threshold rule, compared with libero_pro/gate/uni_gate.py
```

Third-party code and text: `THIRD_PARTY.md`.
