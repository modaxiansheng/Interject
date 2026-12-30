# CPU tests

`test_robotwin_fit.py` uses the four-fold trainer's calibrator to check the image and text decisions on 1,841 trunks and 915 checkpoints. It also checks rejection of incomplete collections, invalid folds, duplicate scores, nonfinite scores and mismatched checkpoint identities.

## Release checks

[The repeatability test](test_release_repeats.py) compares three reruns covering two pilot blocks in [robotwin/tests/repeats](../robotwin/tests/repeats/) with the original study. It runs with the standard library and is part of the fast suite. The separate [supervisor input check](../robotwin/training/README.md#compare-training-and-deployment-inputs) needs the original camera files, prepared folds and a local processor, so it runs separately.

## Query timing

`test_query_schedule.py` exhausts 1,069 horizon, episode-end and first-flag combinations. `test_query_launcher.py` constructs one temporary three-arm fixture, checks the 600-unit roster, tests resume and pair validation, and confirms that a modified row fails verification. Neither test invokes a GPU. Use `python3 reproduce.py --query-only` to check the real paired data as well.


```bash
pip install -r requirements/tests.txt
python tests/run_all.py          # under a minute
python tests/run_all.py --slow   # also the self-tests of the experiment analyses and the launcher tests; about 12 minutes
```

No GPU, simulator, model weights or data are needed. `pytest` also works, but it runs only the files in this folder.

| file | what it checks |
|---|---|
| `test_gate.py` | the decision rule: margin above tau, tau = inf, camera-based pregrasp, refusal of bad input |
| `test_threshold.py` | choice of tau on synthetic scores: a clear gain gives a finite tau, no gain gives tau = inf |
| `test_prompt.py` | the supervisor prompt holds only whitelisted lines and no simulator state |
| `test_localization.py` | 3D point from a box and a computed depth image, and every reason for giving no point |
| `test_pairs.py` | `scripts/libero_pro/03_build_pairs.sh` on a few synthetic branch records |
| `test_closed_loop_cpu.py` | server, requests, retries, record identity and resume of the closed loop, with a fake scorer (local ports 47993 to 47996) |

`run_all.py` also runs the CPU tests in `robocasa365/` and `robotwin/`. The tests do not cover the simulators, the policies, or training and inference with Qwen3.5-4B.

## Automatic tests on GitHub

`github_actions.yml` runs the fast tests on every push. To activate it in a fork, copy it to `.github/workflows/tests.yml`.
