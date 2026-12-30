# Data format

All records are JSON lines: one object per line, UTF-8. A line without a final newline is unfinished. Tables are CSV. This page describes the LIBERO-PRO files; RoboCasa365 and RoboTwin 2.0 use the same structure with their own task and policy fields.

## Job tables

`id, suite, task, init_state, env_seed, max_steps`; the collection tables also have `official_success, official_steps`. `suite` is `libero_<goal|spatial|object|10>_<lan|object|swap|task>`: the LIBERO suite and the perturbation (instruction wording, object attributes, object positions, task). The torch seed of an episode is `crc32(id)`.

## Branch records (`gen_vis2/out_*.jsonl`)

Written by `libero_pro/pregrasp/collect_branches.py`, one line per trunk. A **trunk** is one episode of the plain policy; a **checkpoint** is a saved state in it; a **branch** is one run of one action from a checkpoint to the end of the episode.

| Field | Meaning |
|---|---|
| `id`, `suite`, `perturbation`, `task`, `init_state`, `env_seed`, `policy_seed`, `instruction` | the episode |
| `cap`, `limit` | step budget of the suite; branches may run to `limit` = `cap` + 150 so that late successes are seen |
| `official_success`, `official_steps` | result of the same episode in the job table |
| `trunk_success_in_cap`, `trunk_steps`, `trunk_matches_official` | result of the trunk in this run |
| `goal`, `scene_names`, `movable`, `privileged_state`, `goal_info_use` | simulator information and how it was used; not part of the supervisor prompt |
| `weights`, `code_sha256`, `vpg_code_sha256`, `prompt_version`, `gen_variant`, `cfg`, `vpg_cfg`, `gpu`, `time`, `wall_s`, `gpu_mem_gib` | how the record was made |
| `n_ck_candidates`, `n_ck_selected`, `n_ck`, `n_topped_up`, `abandoned_after_ck`, `abandoned_ck_steps` | counts of checkpoints; the remaining checkpoints of a trunk are skipped if every run failed at its first ones |
| `cand_fallback_count`, `n_skipped_branches`, `pregrasp_fill`, `vpg_fill` | how often a candidate came from a template, was skipped or was missing |
| `checkpoints`, `branches` | lists, see below |
| `error`, `tb` | only if the trunk failed; such lines are ignored and the trunk is run again |

**Checkpoint**

| Field | Meaning |
|---|---|
| `step`, `trigger`, `stalled` | environment step; `grid` (every 60 steps) or `stall` (the gripper hardly moved) |
| `obs` | observation in numbers: `progress`, `gripper`, `eef`, and simulator state (`holding`, `objects`, `scene`). The prompt uses only progress and gripper |
| `oracle` | simulator information for labels only |
| `cands`, `cand_meta`, `cand_info` | candidate texts of `rephrase` and `subgoal`, the `vpregrasp` action, and where they came from |
| `imgs` | `main` and `wrist`: path of the image file as it was written. After a move the readers look in `img/` next to the records. Remove private paths before you publish records |
| `vpg` | camera-based target of pregrasp: `phrase`, `box1000` (box in 0 to 1000 units), `point`, `target` (`xy`, `z_base`), `status` (`ok` or `degraded`), `why` |
| `vpg_truth_log` | true object position, for error statistics only |
| `k1`, `topped_up` | success rates after the first two runs per action, and whether more runs were added |

**Branch**

| Field | Meaning |
|---|---|
| `ck`, `arm`, `cand`, `ci`, `j` | step of the checkpoint; `cont`, `retry`, `rephrase`, `subgoal` or `vpregrasp`; its text; index of the candidate; index of the repeat |
| `success_in_cap` | **the label**: success within the step budget; the steps of the intervention count |
| `success`, `steps`, `goal_frac` | success within `limit`, step at the end, fraction of goal conditions that hold at the end |
| `cand_source`, `interv_end_step`, `switch_back_step`, `wall_s` | source of the candidate; when the motion ended and when the original instruction came back |
| `vpg` | for pregrasp: `executed`, `why`, `steps_charged` and details of the motion. A pregrasp that was not executed is not counted as an action |
| `skipped` | reason, if the branch was not run or must be ignored |

## Pair files (`pairs_vis2/`)

Written by `libero_pro/pairs/build_pairs_vpg2.py` for the splits `train`, `val` and `test_unseen` (held-out tasks). Every row has `messages` (system and user text for the supervisor) and `meta` (`id`, `ck`, `trigger`, `suite`, `task`, `task_key`, `official_success`, `source`, `topped_up`, `k1`, `imgs`, `prompt_version`, `goal_status_in_prompt`, `split`).

| File | Further fields |
|---|---|
| `pairs_<split>.jsonl` | `chosen`, `rejected` (actions as JSON text), `p_chosen`, `p_rejected`, `n_chosen`, `n_rejected`, `src_chosen`, `src_rejected`, `conf`, `weight`, `weight_diff`, `flip` |
| `groups_<split>.jsonl` | one row per state: `actions` = list of `text`, `arm`, `p` (success rate), `n` (runs), `gf` (mean `goal_frac`), `cand_source`; `untied` |
| `sft_<split>.jsonl` | `target` (best action), `p_target`, `n_target` |
| `flips_<split>.jsonl` | pairs of similar states with opposite best actions: `dist_m`, `a`, `b` |
| `stats.json` | options, held-out tasks and counts |

`conf` is the probability that the success rate of `chosen` is higher than that of `rejected`, with a uniform Beta(1,1) prior for each. A pair needs a difference of at least 0.5 and `conf` of at least 0.85. `weight` = difference x (2 `conf` - 1).

Actions: `{"action": "continue"}`, `{"action": "retry"}`, `{"action": "rephrase", "instruction": "..."}`, `{"action": "subgoal", "instruction": "..."}`, `{"action": "pregrasp", "object": "..."}`.

## Scores (`scores.jsonl`)

One row per state: `key` (`<file>|<row number>`), `meta`, `actions`, `la` and `lb` = log-probability of every action with and without the adapter. The score of an action is `la - lb`.

## Evaluation records (step 1)

`id, tag, suite, perturbation, task, init_state, env_seed, max_steps, cond, policy_seed, gpu, weights, code_sha256, task_files, time, instruction, success, steps, program_error, wall_s, gpu_mem_gib`.

`program_error` is null for a valid episode. **Identify the policy by `weights.sha256`**, not by `weights.repo`: the program writes a fixed text there, which names another checkpoint than the one used for the results of the paper.

## Closed-loop records (step 6)

All fields of the evaluation records, and:

| Field | Meaning |
|---|---|
| `identity`, `jobs_sha256`, `adapter_sha256`, `supervisor`, `prompt_version`, `env_impl`, `variant`, `camera_only_inputs` | what was run. `identity` is a hash of code, weights, adapter, tau, settings and job table; a run refuses to continue a file with another identity |
| `hostname`, `gpu` | where it ran; **not** part of `identity`. `cl_vpg.py compare` reports pairs from different hosts (`CROSS_SITE_PAIRS`). Remove host names before you publish records |
| `query_timing`, `n_queries`, `n_interventions`, `n_queries_skipped_budget`, `n_pregrasp_unresolved`, `n_pregrasp_no_position`, `sup_retries` | counts |
| `interventions` | one entry per **query**, also if the decision was to continue |

An entry of `interventions` holds the state (`step`, `trigger`, `stalled`, `obs`, `imgs`, `imgs_sha`, `vpg`), the menu (`cands`, `cand_meta`, `cand_info`, `chosen_cand_source`), the decision (`scores`, `logp_adapter`, `logp_base`, `margin`, `tau`, `gate`, `raw_action`, `decision`, `source`), what was done (`executed`, `interv_end_step`, `switch_back_step`, `vpg_exec`), the input (`prompt_user`, `prompt_sha`, `n_images`, `vis_mode`, `score_mode`) and times (`latency_s`, `wall_s`, `retry_errors`).

If a server fails for good, the episode has `success` = null and `program_error` = `supervisor_unavailable`. It is never counted as "continue"; it is run again on resume and left out of comparisons.
