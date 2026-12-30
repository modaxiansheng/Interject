# Interject · matched supervisor studies

Use a normal Python 3.10+ process with NumPy and SciPy. The checks were tested on Python 3.12 with SciPy 1.11.4. From this folder run

    sha256sum --quiet -c SHA256SUMS
    python verify.py

The verifier checks the supplied records against the analysis decisions, recomputes the 85th-percentile calibration thresholds from the archived per-start maxima and runs two analyses of the same data. It compares the numerical estimates and endpoints. Use python analyze.py to regenerate results/summary.json in a working copy. SciPy versions may affect the last digits.

## Reading the evidence

The first two questions share a sample. The third and fourth ask different questions about task exposure. Do not sum all rows as independent scenes.

| Question | File under results | Matched starts | Primary comparison |
| --- | --- | ---: | --- |
| Does the judge benefit from the right view? | vision.json.gz | 1,280 | Current minus within-cell shuffled camera windows |
| Does the lookup benefit from the perturbation type? | vision.json.gz | 1,024 familiar | Task only minus task and perturbation |
| Does the training composition matter on the same starts? | rotation.json.gz | 2,048 | Training set includes versus excludes the tested task |
| Does the familiar vs held-out gap persist across seeds? | seed.json.gz | 1,408 | Mean gain difference over tasks, averaging three seeds within task |

The 1,280 reruns in repeat.json.gz repeat the real-view arm. Keep them separate from the primary effect. Both input tests use two-sided Holm adjustment across the pair. Intervals are marginal. Training uses a Welch interval over two sets of tasks. The rotation uses a paired task interval conditional on four adapters. They share training data. Removing one fold, excluding Object and restricting to reachable cells are sensitivity checks.

Each gzip file holds a JSON object with starts indexed by rollout ID. Each row records task, condition, state, policy and environment seeds, cap and arm-specific terminal success y, steps s and ordered queries q. An empty query list counts. A non-continue action records a correction. The reference includes shadow checks. The visual judge sees current, shuffled or no camera windows, while the policy and localization always see the real scene. The task lookup uses no image judgment. The action history alone cannot diagnose a contact failure.

## Scope

The included records support offline replication of the reported effects, including paired gains, losses, interventions, thresholds and diagnostic contrasts. The individual study directories preserve protocols and selected analysis and decision source files for inspection. They refer to the training and simulator environments of the original study. This archive omits simulator assets, camera frames, model checkpoints, cluster-specific paths and job launchers. Its offline entry point needs neither a GPU nor network access.

The files in receipts bind the analysis to the study manifests. metadata.json includes the two lookup tables, task history, fold membership, adapter digests, calibration margins and numerical training settings. Its seed field describes the first newly trained adapter. The three adapter identities appear in the seed record. A null calibration peak means no scored action was available. auxiliary.md covers the additional diagnostics fixed after launch and before reading terminal results. The primary definitions remain in the respective protocol files.

## Additional checks

The reruns are descriptive and remain separate. Run the following in a working copy after verifying the archive hash list at its root.

    python report_absent.py
    python pilot_check.py
    python rt30/report.py --formal
    python rt30/check.py
    python analysis/inputs.py
    python analysis/seeds.py
    python analysis/rotation.py

The first command checks the isolated no-image rerun and the subgroup that never asks for a judgment. It uses all 1,280 aligned starts and the original reference. These data do not identify why some outcomes changed. The validation calculation in pilot_check.py uses the 174 validation episodes in receipts/pilot.json, with mission-level successes and failures reweighted to 52% and 48%. The two printed lines use episodes with scored candidates and all validation episodes, respectively. Neither the validation sample nor the descriptive reruns enter the tests above.

The RoboTwin study uses a separate sample. The pilot file excludes outcomes and records only first-stall coverage and feasibility for 200 matched starts. The formal file contains three assigned arms for each of 2,000 further starts. The script reconstructs both, checks seed streams and computes paired contrasts over ten tasks. The three records per start are aligned by task, condition, simulator seed and instruction hash. Forecasters scale the checkpoint estimate by the fraction that actually executed the action. Their intervals omit uncertainty in the fixed multipliers. See rt30/study.md for the decision rule. In each code/rt subdirectory, SHA256SUMS records the complete original deployment identity, including omitted cluster launchers. Use the top-level SHA256SUMS for the released subset.

The last three commands write the tables in tables/. The lookup and camera analyses share starts and differ in their information sets. The seed comparison recalibrates every adapter and uses a different operating point from the first single-adapter study. The paired rotation holds evaluation starts fixed and changes which tasks enter training.
