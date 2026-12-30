# Installation

For numerical reproduction, install Python 3.10+ and run `python3 -m pip install -r requirements/analysis.txt` from the repository root. The [three-arm timing check](../robotwin/query_timing/README.md) requires only the standard library. Neither workflow needs downloaded weights. See [reproduction](reproduce.md) for the exact commands.

## Test environments

The repository tests use NumPy, Pillow and bash. The simulator sections below describe live GPU runs.

```bash
pip install -r requirements/tests.txt
python tests/run_all.py
```

**What was tested.** The experiments ran on Linux with NVIDIA GPUs. The scripts of this repository are cleaned copies of the ones used there. In this layout only the CPU tests have been run. The installation from source described below was put together from the recorded versions and has not been tried on an empty machine.

## Two Python environments

| Variable | Used for | Packages |
|---|---|---|
| `PY` | LIBERO-PRO simulator and the pi0.5 policy | `requirements/policy.txt`: Python 3.11 (3.11.14 was used), torch 2.7.1 with CUDA 12.6, transformers 4.57.6, mujoco 3.3.0, robosuite 1.5.2 |
| `PY_SUP` | everything that loads Qwen3.5-4B | `requirements/supervisor.txt`: the same, but transformers 5.14.0 and huggingface_hub 1.33.0 |

They cannot be one environment: the policy code needs transformers 4.57.6, and Qwen3.5 needs 5.2.0 or later. If you try other versions, transformers 5.14.0 needs tokenizers 0.22 to 0.23.0, and transformers 5.16 or later needs tokenizers 0.23.1 or later. torch 2.7.1 does not support NVIDIA Blackwell GPUs (RTX 50 series); they need a newer torch, which we have not tested.

RoboCasa365 and RoboTwin 2.0 have their own environments: `robocasa365/setup/setup.sh` and `robotwin/setup/build_env.sh`.

### LIBERO-PRO simulator and policy

```bash
python3.11 -m venv envs/policy
export PY="$PWD/envs/policy/bin/python"
"$PY" -m pip install --no-deps --prefer-binary -r requirements/policy.txt

# third-party code at the commits of libero_pro/third_party_COMMITS.txt
mkdir -p third_party && cd third_party
get() { git clone "https://github.com/RLinf/$1" "$1" && git -C "$1" checkout "$2"; }
get RPent      886b3b274d3dd30bbc15615ea512d65ae90bc8b3
get openpi     a560f4dd8205b8423ecd4c8a0fabb5f54140b8a0
get LIBERO     a8323074d93a09e32bd898630a70531b1f51bc77
get LIBERO-PRO d1e11fb181b8544487d27742c0caa3a4d46452ad
get sam3       c1f6b1e83967c912f675d8975d437ccdc41e17d8
"$PY" -m pip install --no-deps ./openpi ./openpi/packages/openpi-client ./LIBERO ./LIBERO-PRO ./sam3
"$PY" -m pip install --no-deps -e ./RPent
cd ..
```

### Supervisor

```bash
python3.11 -m venv envs/supervisor
export PY_SUP="$PWD/envs/supervisor/bin/python"
"$PY_SUP" -m pip install -r requirements/supervisor.txt
```

The experiments used a copy of the policy environment in which only transformers and huggingface_hub were replaced. The short list above holds the direct requirements at the same versions; its other dependencies are not pinned.

## Weights and assets

All scripts read weights from local folders and set the Hugging Face libraries to offline mode. Download first, then run.

| What | Source | Place |
|---|---|---|
| pi0.5 policy for LIBERO | Hugging Face `lerobot/pi05_libero_base`, revision `5fcf06fc`; `model.safetensors`, 14,467,165,872 bytes | `$PI05_CHECKPOINT_PATH` (default `checkpoints/pi05_libero`) |
| normalisation statistics of the policy | `norm_stats.json` of the official pi0.5 LIBERO checkpoint; we did not record the download address, so check the hash | `$PI05_CHECKPOINT_PATH/physical-intelligence/libero/norm_stats.json` |
| PaliGemma tokenizer | `gs://big_vision/paligemma_tokenizer.model` | `~/.cache/openpi/big_vision/paligemma_tokenizer.model` |
| Qwen3.5-4B | Hugging Face `Qwen/Qwen3.5-4B` | `$SUP_MODEL` (default `checkpoints/Qwen3.5-4B`) |
| LIBERO-PRO scene assets | Hugging Face dataset `RLinf/LIBERO-PRO-assets`, 865 files, about 644 MB; the revision was not recorded | the `assets` folder named in the LIBERO `config.yaml` |

```text
21b8711787c4a75861b02cff6aa81675a3a943d32b435a68262ac4461e476ba4  model.safetensors
b3a44bb2810436fb62917decaea58bd4d9110255df527dea21e8fd40c960bd84  norm_stats.json
8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6  paligemma_tokenizer.model
```

The scripts need a file with the hash of the policy weights next to the weights:

```bash
( cd "$PI05_CHECKPOINT_PATH" && sha256sum model.safetensors > model.safetensors.sha256 )
```

Compare it with the list above. The records copy the hash from this file, so it must be the hash of the file you really use. The policy code downloads the tokenizer at the first start if it is missing; on a machine without network this can look like a hang.

## LIBERO configuration

`$LIBERO_CONFIG_PATH` (default `third_party/libero_cfg`) is a folder with a file `config.yaml` that points to the LIBERO-PRO task files. It has five keys, each an absolute path:

```yaml
benchmark_root: <installed LIBERO-PRO package>
bddl_files: <its bddl files>
init_states: <its initial states>
datasets: <any folder; no demonstrations are read>
assets: <the scene assets from the table above>
```

## Graphics and process checks

- Rendering uses EGL on the GPU (`MUJOCO_GL=egl`). In a container, the NVIDIA runtime must expose the graphics capability, not only compute.
- The evaluation programs check with `nvidia-smi pmon` and `ps` that rendering and inference run on the chosen GPU, and stop with `WRONG_GPU` otherwise. In a container this needs `ps` and the process numbers of the host (for example `--pid=host`; we have not tested this).
- Servers listen on 127.0.0.1 only. Do not make their ports reachable from other machines.

## Settings

`scripts/env.sh` holds every path. Set a variable before you start a script to replace its default.

| Variable | Default |
|---|---|
| `INTERJECT_ROOT` | the repository |
| `INTERJECT_DATA` | `$INTERJECT_ROOT/data`: job tables, branch data, pairs |
| `INTERJECT_RUNS` | `$INTERJECT_ROOT/runs`: training runs and results |
| `PI05_CHECKPOINT_PATH`, `SUP_MODEL` | `checkpoints/pi05_libero`, `checkpoints/Qwen3.5-4B` |
| `PY`, `PY_SUP` | `python`, and the value of `PY` |
| `RPENT_ROOT`, `LIBERO_CONFIG_PATH` | `third_party/RPent`, `third_party/libero_cfg` |

Continue with [reproduce.md](reproduce.md).
