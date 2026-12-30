# Results and provenance

[NUMBERS.md](NUMBERS.md) contains the current paper tables. [The analysis directory](../analysis/) provides the evidence and estimators. Run `python3 reproduce.py` at the repository root to regenerate these tables and check their contents. The [RoboTwin task CSV](../docs/robotwin-query.csv) is derived separately from the same 2,000 triplets.

## Earlier collection diagnostics

Text output of the statistics scripts, copied as it was printed; only comment lines (`#`) at the top were added and two internal data names were removed.

| file | made by | data |
|---|---|---|
| `effects.txt` | `experiments/when_to_interrupt/effects.py` | LIBERO-PRO; also RoboCasa365 (first data, superseded) and RoboTwin 2.0 (unfinished collection, provisional) |
| `effects_robocasa365.txt` | the same script | RoboCasa365, collected again with the corrected renderer |
| `gain_cost_libero_pro.txt` | `experiments/when_to_interrupt/gain_cost.py` | LIBERO-PRO |
| `gain_cost_robocasa365.txt` | the same script, `--bench RC` | RoboCasa365, corrected renderer |
| `robocasa365_calibration.txt` | `robocasa365/train/calibrate.sh` | RoboCasa365, corrected renderer: threshold of the image version, the text version and the untrained model |
| `robocasa365_counts.txt` | a script that is not in the release | RoboCasa365, first and corrected data: counts, localisation error in cm, render check |

Rounding: `effects_robocasa365.txt` prints -0.084 for the average over all interruptions. The stored value is -0.0835, reported as -8.3 points in the earlier descriptive table.

The older collection summaries do not include every raw trajectory. The two page examples use stored frames and counts for five actions with four trials per action. They illustrate possible decisions and are not population estimates.

How to read the tables: the docstrings of the two scripts. `effects*.txt` gives rates and differences as fractions (0.053 = 5.3 points), `gain_cost*.txt` in percentage points. Intervals in brackets are 95% intervals from 2,000 bootstrap draws of the tasks. LP, RC, RT = LIBERO-PRO, RoboCasa365, RoboTwin 2.0.
