# RoboCasa365

Code for the RoboCasa365 part of the paper: branch collection, preference pairs, training of the supervisor, calibration of the threshold tau, and the closed loop with its control arms.
The policy is Xiaomi-Robotics-1 (RoboCasa365 weights). The rules that were fixed before the data were read are in `PROTOCOL.md`. Apart from the outcome of the calibration (see Status), this folder contains no results.

## Folders

| Place | Contents |
|---|---|
| `env.sh` | settings; sources `../scripts/env.sh` |
| `setup/` | `setup.sh` (code at fixed commits, two Python environments, assets, policy weights) and the pinned package lists |
| `collect/` | policy server, simulator worker, camera pregrasp (localiser, gate, execution), queue, `run_collect.sh` |
| `pairs/` | `gate.py` (is the collection complete and made with one version of the render fix?), `build.py` and the pair builder, `build_folds.sh` |
| `train/` | `vis_sup_rcv.py` (trainer and offline scorer), `train.sh`, `calibrate.sh` |
| `closed_loop/` | supervisor server, episode worker, rule arms, queue, `run_closed_loop.sh`, record checks, table of the 2500 evaluation episodes |
| `tests/` | CPU tests |
| this folder | rules and split (`rules.py`, `split.json`), calibration (`cal_task.py`), job table of the collection (`jobs.csv`), held-out tasks, render fix and frame checks (`render_fix_rc.py`, `frame_health_rc.py`, `rfx_common.py`) |

Shared with `libero_pro/`: `sup/` (prompts, tokenisation, pair builder, trainer), `pairs/vis_sup_lpv.py`, `pregrasp/vserve.py`, `closed_loop/vcl_serve.py`, `vcl_common.py`, `uni_gate_vpg.py`, and `gate/`.

Several files run another file unchanged and only replace parts of it in memory, and check its sha256 first:
`gen_fix.py` -> `gen_vpg_rc.py` -> `gen_branches_rc.py`; `vqueue_fix.py` -> `vqueue.py`; `build.py` -> `build_pairs_rcv.py` -> `rc_build_pairs.py`; `queue_fix.py` -> `queue_rule.py`; `run_fix.py` -> `run_rcv.py` or `run_rule.py`.
If you edit one of the checked files, even a comment, update the hash in `gen_vpg_rc.py` (`SRC_SHA`), `build.py` (`SRC_SHA`) `run_rcv.py` (`PIN`) or `rfx_common.py` (`PIN`, for `render_fix_rc.py` and `frame_health_rc.py`).

## Steps

All commands start in the repository root. One machine with one or more GPUs; running the same command again resumes.

0. **Setup.** `bash robocasa365/setup/setup.sh`. The environment of the supervisor (`PY_SUP`) and the Qwen3.5-4B weights (`SUP_MODEL`) are set up separately.
1. **Collect.** `bash robocasa365/collect/run_collect.sh`
   Input: `jobs.csv` (324 trunks). Output: `$INTERJECT_DATA/robocasa365/gen_vpg/out_*.jsonl`, `img/*.tar`.
2. **Gate and pairs.** `bash robocasa365/pairs/build_folds.sh` (at least 5 minutes after the collection has ended)
   Output: `$INTERJECT_DATA/robocasa365/gate_gen_vpg.json` and `pairs/pairs_f0` to `pairs_f3`, each with training pairs, `states_val.jsonl` (all states of the validation tasks), `trunks.jsonl`, `base.json`, `stats.json`.
3. **Train and score.** `bash robocasa365/train/train.sh <image|text> <fold>`, for folds 0 to 3. One GPU per run.
   Output: `$INTERJECT_RUNS/robocasa365/train/<mode>_pairs_f<fold>/final/` (adapter) and `scores.jsonl`.
4. **Calibrate.** `bash robocasa365/train/calibrate.sh <image|text>`
   Output: `$INTERJECT_RUNS/robocasa365/pool_<mode>/cal.json`; the field `tau` is the threshold. `inf` means never intervene.
5. **Closed loop.** With tau from step 4 and the adapter of fold 0:

   ```bash
   A="$PWD/runs/robocasa365/train/image_pairs_f0/final"; TAU=...     # field "tau" of cal.json
   TAU_BASE=...                                                      # own threshold of the untrained arm, see Arms
   RCV_RUN=eval RCV_JOBS="$PWD/robocasa365/closed_loop/jobs_official2500.csv" RCV_TABLE=official RCV_ALLOW_OFFICIAL=1 RCV_NSHARD=500 \
     RFX_PLAN="plain sup:$TAU:$A untrained:$TAU_BASE stall_retry stall_retry_any fixed_retry random_action:<p>:<seed>" bash robocasa365/closed_loop/run_closed_loop.sh
   ```

   Output: `$INTERJECT_RUNS/robocasa365/<run>/<arm>/out_*.jsonl`, one line per episode, with a control from the same simulator state for every episode with an intervention.
   `python robocasa365/closed_loop/check_cl.py <run folder>` prints a summary; `check_rule.py <run folder>` checks every record against the rules of its arm. For `stall_retry_any` it makes only the general checks; the rule of that arm is enforced in `run_fix.py` while the episode runs.

### Arms

`plain` policy alone. `sup` trained supervisor. `untrained` base model without adapter. Its scores are on another scale than those of the trained arm (log-probability of the base model, not the difference between adapter and base model), so **do not copy the trained tau**; its tau is the field `logp_reported_only.tau` of the image version's `cal.json`: the same search, applied to its own scores (`docs/threshold_rule.md`, "Rule for the untrained control arm"). This was fixed on 2026-12-25 before the image version was calibrated; the field name is older. `stall_retry` retries when a query was triggered by a standstill; on grid steps it continues, even if the robot stands still there. `stall_retry_any` retries at every query at which the standstill detector fired. `fixed_retry` retries once at the first grid step. `random_action` draws a random action from the menu with probability p per query.
No pilot table is shipped. To make one: `gen_branches_rc.py make-jobs`, then `RC_JOBS_GEN=<that table> python robocasa365/closed_loop/mk_tables.py pilot <n> <out.csv>`, and run with `RCV_TABLE=pilot`.
To give `random_action` the intervention rate of another arm: `check_rule.py --p-for-rate <rate per episode> <arm folder> ...` prints the range of p. An episode is cut off at its first intervention, so p is only known within bounds.

## Variables

Set them before starting a script; defaults are in `env.sh` and `../scripts/env.sh`.

| Variable | Meaning |
|---|---|
| `INTERJECT_ROOT`, `INTERJECT_DATA`, `INTERJECT_RUNS` | repository, data, runs; use absolute paths |
| `PY_ROBOCASA`, `PY_XR`, `PY_SUP` | Python of the simulator, the policy server and the supervisor |
| `SUP_RC_XR_REPO`, `SUP_RC_XR_MODEL`, `SUP_MODEL` | Xiaomi-Robotics-1 checkout, its RoboCasa365 weights, Qwen3.5-4B |
| `SUP_RC_XR_ATTN` | attention of the policy server; default `flash_attention_2` if installed, else `sdpa`. All arms of a comparison must use the same one |
| `SUP_RC_XR_WEIGHTS_SHA` | digest of the policy weights, computed by `env.sh` if not set |
| `C_NGPU` | number of GPUs; the GPUs 0 to `C_NGPU`-1 are used (default all) |
| `RC_TMP` | local temporary folder (images, training output) |
| `RC_JOB_NAME` | name of this copy; must differ between machines that share the output folders |
| `RC_JOBS_GEN` | generation job table from which `mk_tables.py pilot` draws a pilot table |
| `RC_TEST_PAIRS` | folder with pairs; switches on the calibration part of `test_refuse.py` |
| `VR_*`, `RCV_*`, `RFX_*` | queue settings, listed in the headers of `run_collect.sh`, `run_closed_loop.sh` and `queue_rule.py` |
| `SUP_*` | settings of the branch generator, see `gen_branches_rc.py`. The closed loop refuses values other than the defaults |

The servers listen on 127.0.0.1 only, on fixed ports: 15881 + 8g + x (policy), 47701 + g (proposer), 47801 + g (localiser), 47901 + g (supervisor), for GPU g. The policy server uses pickle; do not expose its port.

## Two versions of infer_sup.py

`collect/infer_sup.py` is an earlier version of `libero_pro/sup/infer_sup.py`. It is the proposer of the collection and of the closed loop. The later version adds scoring in chunks (`SUP_SCORE_CHUNK`), a warm-up and a hash of its own code, and its ping reply has two more fields. The earlier one is kept so that the proposals are made by the same code as in the collected data. The other modules of `libero_pro/sup` have the same code as the ones used for RoboCasa365 and are imported from there.
`collect/gen_branches.py` holds only the functions of the LIBERO generator that RoboCasa365 uses (checkpoint selection, number of repeats).

## Relation to the files used in the lab

The lab's frozen files differ from these in comments, messages and paths, and in removed parts: restrictions to certain GPU numbers, cluster submission, an older scheduler and diagnostic modes. The frozen hash lists are not shipped. Two consequences:
- Every record stores the sha256 of the code that made it. Data collected with the lab's files therefore have another identity, and `gate.py` refuses them. The records also name the render-fix files by their place in this folder (`collect/gen_fix.py`).
- `SUP_RC_XR_WEIGHTS_SHA` is computed in another way than in the lab, so its value cannot be compared with lab records.

Some record strings keep their old form (`sup_rc/...`, `train_c1225`, `render_fix_c1225_v1`), because they are part of the data format.

## Status

**Runs in the lab, with the original files**
- The collection with the render fix ran to its end in the lab with the original files (324 trunks). The image version (the main version) and the text version are trained and calibrated. Both, and the untrained model, got tau = inf: they never intervene and equal the plain policy. So the arms `sup` and `untrained` have nothing to run with the decided thresholds.
- Two closed-loop studies in the paper used the original files: the stall rule against the plain policy on 2,500 starts, and five controllers on 900 starts. Their records are in [`analysis/`](../analysis/) and [`closed_loop/`](../closed_loop/). The control arms `fixed_retry` and `random_action` have not been run as full studies.

**Tested in the lab, with the original files and in short runs on one GPU only**: with the render fix, the closed-loop arms `plain` and `stall_retry_any`; without it, the supervisor loop with extreme thresholds and the arms `untrained`, `stall_retry`, `fixed_retry` and `random_action`; training for a few steps.

**Not tested in the lab**: the closed loop on 8 GPUs, several copies that share one queue, the arms `sup`, `untrained`, `stall_retry`, `fixed_retry` and `random_action` through the render-fix wrapper, the official and pilot tables, a real render fault that cannot be repaired (only forced ones), a pregrasp drawn by `random_action`, and a restart of the training script after a kill.

**This release**: the Python files are **not identical** to the originals. Paths, environment variables, messages and file names were changed, and code that only served the cluster was removed. The syntax trees were compared to find such differences; the search for tau is unchanged. The files were compiled and the CPU tests below were run. Nothing of it was run with the real simulator, policy or models. The shell scripts are new. `run_collect.sh` and `run_closed_loop.sh` were only started with stand-ins for the servers; `build_folds.sh`, `train.sh` and `calibrate.sh` only up to their refusal of missing input; `setup.sh` was not run.

**Before you publish data made with this code**: records hold the host name (`host`) and absolute paths (`psup_dir`, `weights.dir`), and the image archives carry `RC_JOB_NAME`, by default the host name. Set `RC_JOB_NAME` to a neutral name and remove these fields. The gate file holds hashes of the archives, so renaming them later means running the gate again.

**Limits**
- The value found by the calibration is not a forecast of the closed-loop gain: the collection scores at most 3 checkpoints per trunk, the closed loop asks at the first 3 triggers.
- Rendering is not reproducible bit by bit, so two runs of the same arm can differ.
- A training run that was stopped starts again at step 0.

## Tests

CPU only; numpy is needed. The first six run without a simulator.

```bash
T=robocasa365/tests
python $T/test_requeue_cpu.py /tmp/requeue_test; python $T/test_dead.py; python $T/test_loud.py; python $T/test_refuse.py; python $T/cpu_rc_test.py; python $T/cpu_timing_test.py
python $T/test_rule_cpu.py; python $T/test_any_cpu.py          # also without a simulator, some minutes
$PY_ROBOCASA $T/cpu_snapshot_test.py                           # needs robosuite and robocasa with assets; not run for this release
python robocasa365/pairs/strict_rc_vpg.py                      # self-test of the prompt whitelist
```

Text and data from other projects: `THIRD_PARTY.md`.
