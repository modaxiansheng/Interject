# RoboTwin 2.0 supervisor: training and calibration rules (fixed 2026-12-25)

> **This is the English text of the original rules** (they were written in English). Every rule, number and date is kept; times of day and the time zone were removed; only internal folder names are replaced by a description. "State when fixed" and the last line describe that day.

State when fixed: the branch generation (160 units) is still running; no RoboTwin camera-version supervisor has been trained, scored or calibrated. Interim best-action gains of an unfinished part of the RoboTwin branch data had been seen for the analysis of when an intervention pays (a provisional column of its table). They were not used here: the rules are copied from RoboCasa365 (`robocasa365/PROTOCOL.md`).

1. Data: 40 training tasks only; the 10 held-out tasks (`heldout` in split.json) never enter training, calibration or any choice.
2. Four folds of whole task FAMILIES (`split.json`; from task names only). Model f trains without fold f and scores every checkpoint of fold f.
3. Recipe as on the other benchmarks (pair rule margin 0.5 / confidence 0.85, dpo_sft, 3 epochs). FIXED last epoch; no choice of epoch on validation data.
4. Outcome in the calibration: mean of repeats 0 and 1, which every action has.
5. ONE tau from the four unseen-task score files pooled: first checkpoint above tau, one intervention per episode; tasks resampled, 500 draws; the 5% bound must hold for all thresholds together (corrects for choosing the best one) and be > 0, else tau = inf (= plain VLA).
6. Weights: success rate of the regenerated trunks themselves; trunks that never reach a checkpoint keep their weight with gain 0; successes whose branches were thinned by the generator give their weight to the branched successes.
7. Closed loop: this tau with the adapter of fold 0. Image version primary; text version ablation.
Not written yet: the training and calibration scripts. They must implement these rules and be reviewed before use.
