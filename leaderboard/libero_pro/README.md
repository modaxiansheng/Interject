# Interject on LIBERO-PRO

This kit runs the frozen π0.5 LIBERO base with a frozen Qwen3.5-4B judge. The experiment covers 40 source tasks, five single perturbations and 50 initial states per condition. It evaluates 10,000 episodes. Report the 20 suite and perturbation rates, the full mean and the prespecified sensitivity separately. The results require maintainer review before public ranking.

## Inputs and software

1. Use an isolated one-GPU Linux container with Python 3.11, EGL and the policy and judge environments specified by [Interject at 04f3b34](https://github.com/modaxiansheng/Interject/blob/04f3b34fa91508fa292679bd51130dbd3333cc67/docs/install.md). Use the RPent and openpi commits in [the dependency manifest](https://github.com/modaxiansheng/Interject/blob/04f3b34fa91508fa292679bd51130dbd3333cc67/libero_pro/third_party_COMMITS.txt). The RPent policy wrapper provides π0.5 inference. The simulator for this evaluation comes from the original benchmark repository below. The older four-axis paper simulator and its episode tables are excluded.
2. Set `PY` to the absolute path of the policy Python, `PY_SUP` to the judge Python, `RPENT_ROOT` to the RPent checkout, `PI05_CHECKPOINT_PATH` to the [LIBERO base checkpoint](https://huggingface.co/lerobot/pi05_libero_base) with its normalization statistics, and `SUP_MODEL` to [Qwen3.5-4B at 851bf6e](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a). The policy file must match the digest in plan.json. In that checkpoint directory run `sha256sum model.safetensors > model.safetensors.sha256` to create the local receipt. Qwen files are checked against qwen_meta.json. No fitting or network inference is performed.
3. Clone [Zxy-MLlab/LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO/tree/eafdb809426b13153aa1e4c42d6601844217dfec) including assets, and check out `eafdb809426b13153aa1e4c42d6601844217dfec`. Use a clean checkout with LF/CRLF conversion disabled. Set `BENCHMARK` to its path. Check the terms of the source projects and models. Use a private work directory. The initialization code reads locally generated Python objects, so never use state archives supplied by an untrusted party.

### Normalization and start files

The [OpenPI normalization file](https://storage.googleapis.com/openpi-assets/checkpoints/pi05_libero/assets/physical-intelligence/libero/norm_stats.json) is a separate input. Place it under the checkpoint directory as shown. Its SHA-256 must be `b3a44bb2810436fb62917decaea58bd4d9110255df527dea21e8fd40c960bd84`.

```bash
set -e
dir="$PI05_CHECKPOINT_PATH/physical-intelligence/libero"
mkdir -p "$dir"
if [ ! -f "$dir/norm_stats.json" ]; then
    tmp="$(mktemp "$dir/norm.XXXXXX")"
    curl --fail --location --proto '=https' https://storage.googleapis.com/openpi-assets/checkpoints/pi05_libero/assets/physical-intelligence/libero/norm_stats.json -o "$tmp"
    echo "b3a44bb2810436fb62917decaea58bd4d9110255df527dea21e8fd40c960bd84  $tmp" | sha256sum -c -
    mv "$tmp" "$dir/norm_stats.json"
fi
echo "b3a44bb2810436fb62917decaea58bd4d9110255df527dea21e8fd40c960bd84  $dir/norm_stats.json" | sha256sum -c -
```

The policy stage compares regenerated state archives against the hashes for all 200 original conditions. If any differ, keep the artifacts and report the differences before considering a comparison with the measured starts.

## Run

```bash
"$PY" prepare.py --checkout "$BENCHMARK" --conditions-only
"$PY" prepare.py --checkout "$BENCHMARK"
"$PY" evaluate.py states
"$PY" evaluate.py policy
"$PY" summarize.py
```

The first command is an offline check of the generated task bytes. The second verifies 864 official assets, generates the same 200 BDDL files and installs the pinned compatibility packages from PyPI into the local work directory. Those versions are robosuite 1.4.0, bddl 1.0.1 and gym 0.25.2. The state constructor is the official notebooks/generate_init_states.py called once per condition with an independent deterministic seed. The release launcher constructs all 200 corrected inputs in one run. The original deployment constructed one condition separately after an initialization error.

Use `--work` consistently to choose a different directory. After generating states, policy slots 0 through 4 can run separately on isolated workers sharing the same work directory. For example, `"$PY" evaluate.py policy --slot 2` handles one slot. The plan partitions the 10,000 starts into 3,200 and four sets of 1,700. Retain every completed trial. Resume on technical failure with the same plan. The summary requires all five slots. Outputs include conditions.csv, summary.json and rollouts.json.gz.

## Evaluation boundary

The agent gets the BDDL instruction, RGB and proprioception. The supervisor receives no perturbation identifier, task-level success history or simulator failure labels. It queries on a motion or gripper event and can supply a brief cue or initiate a bounded recovery. Only the evaluator reads the termination condition. The π0.5 actor uses 5-action chunks. The limits for spatial, object, goal and long-horizon tasks are 220, 280, 300 and 520 actions.

The generator restores one missing cabinet key and three malformed goal expressions. It preserves the upstream room generator, including five initially unchanged room conditions. In LIVING_ROOM_SCENE5 under the object perturbation, the two mug classes map to the same white porcelain type. Sequential replacement produced the nonexistent white_white_porcelain_mug, so the correction keeps both configured types and gives the two instances distinct numbers. Initial regions, original language and left/right goals are retained. That language still describes a color difference that is unavailable in the image. The full metric includes this condition. The sensitivity excludes its 50 trials. These differences must accompany a request for inclusion on the benchmark table.

The portable harness retains the original policy, prompt and query code. Storage paths, process launching and artifact manifests differ from the private scheduler. The standalone input audit checks all 200 task digests. It does not establish cross-machine numerical determinism.

## How the task files compare with the published archive

This run uses the single-perturbation generator at [eafdb809](https://github.com/Zxy-MLlab/LIBERO-PRO/tree/eafdb809426b13153aa1e4c42d6601844217dfec) with the repairs documented above. The [released data snapshot](https://huggingface.co/datasets/zhouxueyang/LIBERO-Pro/tree/c86fc3b8293185a6f373677018ff3e37f8391602) contains 160 corresponding task files. We verified all 160 Git blob IDs against that snapshot before comparing the files with our generated inputs.

| Perturbation | Identical task files | Different task files | No matching file in snapshot |
| --- | ---: | ---: | ---: |
| Object | 31 | 9 | 0 |
| Position | 16 | 24 | 0 |
| Language | 40 | 0 | 0 |
| Task | 40 | 0 | 0 |
| Environment | 0 | 0 | 40 |

Every condition uses locally generated initial states, including conditions with byte-identical task definitions. The [input manifest](lp_stimulus_provenance.csv) lists the task file SHA-256, the archive's Git blob ID where available, and the original run's state file SHA-256. A match of the task definitions alone does not establish identical initial states. Cite the generator revision and the corrections with these results. The maintainers determine eligibility for the public table.
