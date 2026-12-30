# Amendment 1 to THRESHOLD_RULE.md, rule 6 (RoboTwin 2.0), 2026-12-25

State when written: 65 of 160 units generated; no RoboTwin camera-version supervisor trained, scored or calibrated. The original protocol itself is unchanged.

Known before: interim best-action gains of an unfinished part of the RoboTwin data (experiment 1), as the original protocol records. No real outcome was used for this amendment; the effect of either weighting on the real data has not been computed.

**Changed.** A trunk that reached a checkpoint but was not branched because the quota of its unit was full (2 successes, 4 failures) gives its weight to the branched trunks of the SAME outcome in its OWN unit, for successes and for failures. A unit is one shard of the job table: one task, one config, one block of 16 scene seeds; every task and config has two units, 160 in all. Rule 6 as first written gave it to the branched successes of all units and did not mention failures.

If its unit has no branched trunk of that outcome, the branched trunks of the same outcome of the same TASK take the weight, and if there is none either, those of all units; the number of such trunks is written into cal.json. (Fallback added the same evening, after the chain test on made-up outcomes ran into this case and before the freeze; none of the 65 finished units has it.)

**Reason.** Rule 6 was copied from RoboCasa365, where branches were thinned by a random hash. RoboTwin thins by a quota per unit, so the thinned share depends on the success rate of the task, and pooling misweights tasks.

**Check, synthetic data only** (300 worlds each, gain depends on task and outcome only): pooled weights overestimate the mean gain by 0.8 to 1.7 points in three designs; weights inside the unit have no error there. Gains that vary inside a unit add noise, which the bootstrap over tasks covers.

Independent check with the final code (synthetic): pooled weights can err in either direction; where harm and benefit are in different tasks and the true value is 0, they give a finite tau in up to 11% of the worlds, unit weights in up to 5.5%. Price: less power for a very small effect (17% against 28% when retry helps in 5% of the states, 96% against 99% at 10%).

**Not changed, to be disclosed.** Tasks are weighted by the trunks that were run, not equally: a unit stops when both quotas are full, so tasks with a middle success rate count up to about 27% less. `sensitivity` also reports the result with the same total weight for every task.

**Unchanged.** Everything else, including the base rate over the trunks that were run and the bound for all thresholds together. Applies to the trained and to the untrained arm.

**Reported beside the decision:** the result with the pooled weights of rule 6 as first written (cal_task.py sensitivity).

**Accepted as it is:** a job with only error rows counts as not run if both quotas of its unit are full; if its trunk was finished, or a quota is open, the unit is refused and generated again.
