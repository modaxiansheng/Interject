# Interject paired controller audit

Run `python check_closed_loop.py` in this folder with Python 3.10+ and SciPy. Tested with Python 3.12 and SciPy 1.11.4. No model, simulator, network or accelerator is needed. The program writes only to this folder. Use standard Python with assertions enabled.

## Which comparison counts

The primary sample consists of lp.json (960 LIBERO-PRO starts), rc.json (900 RoboCasa365) and rt.json (400 RoboTwin 2.0). Each start contributes one terminal outcome per controller including episodes without any intervention. The archival key interject means the frozen visual gate. clock means the history gate. Other keys are plain (VLA alone), rule (stall rule) and lookup (task lookup). Interject names the measurement protocol in the manuscript.

The primary comparison is visual gate minus each of plain, rule and lookup in each benchmark. The clock contrast addresses a different question. Seven primary effects are positive, one is tied and one is negative. Three of nine lower limits are positive. The prespecified joint criterion fails.

The two RoboTwin follow-ups use 800 and 1,200 disjoint starts. Earlier outcomes informed their designs. They do not enter the primary comparison. The four-controller development study includes another 400 RoboTwin starts. The primary and development samples have distinct task-condition-seed keys. No inference here requires treating the same task as a new independent task when it recurs across studies.

## Files and checks

- `all_contrasts.csv` gives wins, losses, net successes, changes in percentage points and paired 95% t intervals over task means. The fork row uses the no-intervention control recorded at the decision point in the kitchen development study. The plain row uses the separate VLA rollout.
- `reset_and_cue.csv` partitions visual versus history pairs by reset action or time, by language only, and by matching decisions. These are observed decisions. The data cannot isolate the causal effect of the images.
- `paired.csv`, `estimates.json` and `robust.json` give stratified primary estimates and sensitivity checks. Comparisons with an identical arm are mechanical zeros. The script also prints the dispatch counts.
- analysis/closed_loop.py rebuilds all three manuscript tables in tables/. The main check compares their exact text. The two top-level TeX files live.tex and motivation.tex give an extended comparison for the website. The paper source is a separate archive. See CALIBRATION.md for the policy folders.
- `protocols/` preserves five study notes and the original file manifests. The program checks the digest of each manifest against the recorded run identifier and checks each study note against its manifest. These historical notes retain the original controller names. A hash binds files to a recorded version and alone cannot establish when a study was designed.
- The analysis covers paired controller results, both follow-ups and the development runs. The trained-adapter studies and checkpoint experiments use separate records. This package does not rerun training or physics. The underlying launcher files named in the historical manifests are outside this audit.
