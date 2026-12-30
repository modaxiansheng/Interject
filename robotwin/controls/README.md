# Control arms with fixed rules

The control arms run the closed-loop runner `closed_loop/cl_vpg_rt.py` with `--arm sup`; only the supervisor's score request is replaced by a rule (`rule_rt.py` does this inside the process, no file is changed). Episode loop, seeds, step limit, query times, stall detector, budget (3 queries, 1 intervention per episode), menu, executor, step charging and row format are those of the supervisor arm.

Query times (`rt_common.ck_trigger`): every 100 steps from step 100, and 50-step boundaries where the stall detector fires; never within 100 steps of the step limit.

## Arms (`RULE_ARMS`, comma list)

- `stall_retry`: retry at the first query whose trigger is "stall". A stall that falls on a 100-step grid checkpoint is labelled "grid" and does not count.
- `stall_retry:detector` (tag `stall_retry_det`): retry at the first query where the same detector fires, grid checkpoints included. This is the reading used by the LIBERO-PRO `stall_retry`. The two readings gave different steps in a small test; choose one before looking at results.
- `fixed_retry`: retry at the first grid checkpoint (step 100) for every task. Stated in advance, not tuned. The runner stops if the first query of an episode is not that checkpoint. An episode that ends before step 100 has no query.
- `random_action:<p>:<seed>`: at each query, with probability p one line is drawn uniformly from the non-continue lines of the supervisor's own menu (1 retry, up to 2 rephrase, up to 2 subgoal, 0 or 1 pregrasp; uniform over lines, not over action types), otherwise continue. The draws are `sha256("rule_c1225|seed|task|config|episode seed|query index|act or pick")`, a pure function of episode and seed. The string `rule_c1225` is the salt; do not change it.
- Untrained supervisor: no code of its own. Use `closed_loop/run_supervisor.sh` with `CL_ADAPTER=base`. Scores are then log-probabilities of the base model, on another scale than the trained reward, so the tau of the trained arm must not be used. Its own tau is the field `logp_reported_only.tau` of the pooled image calibration, by the fixed rule in `docs/threshold_rule.md` ("Rule for the untrained control arm"). See [training and calibration](../training/README.md).

`stall_retry` and `fixed_retry` start no language model: the menu is continue / retry, and any proposer or localisation request raises. `random_action` starts the proposer and localisation servers, because its menu must be the supervisor's menu.

## Pairing with the plain rows

The plain folder is only read. Before anything runs, the plain identity of this machine (set, first seed, n, policy name, sha256 of the policy weights, hashes of the 6 plain code files) must equal `ident_none.json` of the plain folder in every field, and every plain row used must carry that `ident_sha`. The runner then checks per unit: seeds, instruction text, expert check. A rule unit starts only when its plain unit is done, and runs exactly its seeds. Machine, GPU and time are not compared.

## Rows

`results/<config>/<rule tag>/<task>.jsonl`, one line per episode, in the format of the runner:

| what | where |
|---|---|
| arm | `label` (= rule tag; `arm` is "sup" for every arm except the plain one) |
| parameters of the rule | `identity.rule`, `identity.rule_tag` |
| intervention | `interventions[0].step`, `.arm` (vpregrasp = pregrasp); `n_interv` is 0 or 1 |
| queries | `queries[i]`: step, trigger, stalled, menu, action, scores (for random_action u, p, v, pick, n) |
| code | `identity.code`, `code_sha`, `ident_sha`, `identity.plain_ident`, `render_guard` |

`python3 r_summary.py table <folder> ...` prints these columns for every arm and the achieved intervention rates.

## Choosing p of random_action

p is a probability per query, not per episode. The expected rate per episode is the mean of 1 - (1 - p)^Q_i, where Q_i (0-3) is the number of query times of episode i when nobody intervenes. `python3 r_summary.py p <target> <folder> <label>` solves for p; `<label>` is an arm that never intervened (`random_action:0.0:<seed>`, or a supervisor run with tau = inf) for exact Q_i, or `none` (plain rows), where Q_i is only bounded and two values of p are printed. Episodes with Q_i = 0 can never be intervened on. Report the achieved rate, not the target.

## Resume and failures

Run the same command again. Finished units are skipped; a unit continues after its last complete row. p and seed are part of the tag, so other values get their own files. The same tag with another n, set, policy, plain identity or code hash is refused. A failing server, a simulator error before the first action of a paired seed or a failed pairing check stops the worker with a non-zero code; nothing is recorded as continue. More than 2 rows with `rollout_error` make a unit fail.

## Which comparison to reproduce

The original paired first-stall evaluation uses the detector variant, `stall_retry:detector`. Its comparison with ordinary execution appears in [the numerical tables](../../results/NUMBERS.md). The independent study tests when to make the third query. Run [the three-arm launcher](../query_timing/README.md) for that comparison. It uses fresh seed offsets, a guarded renderer and the same intervention rule for both schedules.

The earlier smoke checks below concern this generic launcher. They do not describe the sample size of either study.

- Tested with the original code on one GPU: two training tasks, clean and rand, training seeds, 2 episodes per unit. Decisions recomputed from the rows agreed with the executed step and action; episodes without an intervention were bit-identical to the plain rows; p = 0 never intervened and p = 1 intervened at the first query (rand only).
- Outside those smoke checks were the held-out evaluation, multi-GPU runs, 0 < p < 1 in the simulator, resuming a unit and the untrained supervisor with a finite tau. The random and untrained control arms have not been run as full studies. The controllers compared in the paper are in [`closed_loop/`](../../closed_loop/).
- `../tests/test_rules.py` (CPU) checks decisions, draw frequencies and refusals.
