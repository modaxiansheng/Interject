# Interject on LIBERO-PRO

[Run the policy](../libero_pro/README.md) · [Episode records and checksums](../evidence/Interject-LIBERO-PRO-evaluation.zip) · [All tasks](../evidence/tasks.csv) · [Paper](https://arxiv.org/abs/2612.48327)

## Scope

We keep the base policy and [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a) frozen. A motion or gripper event can trigger a visual check. The policy receives at most one intervention per episode. All recovery actions consume the original step budget. Each episode starts without a history of prior outcomes. The [research paper](https://arxiv.org/abs/2612.48327) studies interruption on paired samples. The leaderboard experiments use a separate inference-only implementation.

The base is [π0.5 LIBERO](https://github.com/Physical-Intelligence/openpi). Each of 40 source tasks has five single-axis perturbations with 50 regenerated states per condition. The evaluation uses the [source generator](https://github.com/Zxy-MLlab/LIBERO-PRO/tree/eafdb809426b13153aa1e4c42d6601844217dfec). It restores a missing cabinet key, corrects three goal expressions and numbers two same-type mugs separately while retaining the original color references. Five environment cases retain the original room.

We checked the [published snapshot](https://huggingface.co/datasets/zhouxueyang/LIBERO-Pro/tree/c86fc3b8293185a6f373677018ff3e37f8391602). Among 160 corresponding task files, 127 match byte for byte. Nine object and 24 position files differ. The snapshot lacks the 40 environment conditions. The kit includes a file-level manifest. Please confirm eligibility for the [public table](https://github.com/Zxy-MLlab/LIBERO-PRO#-libero-pro-model-leaderboard) with these differences.

The controller takes the instruction from the generated BDDL body. The [filename route](https://github.com/Zxy-MLlab/LIBERO-PRO/issues/27) can hide the requested change. All 40 semantic variants and all 40 task variants have instructions that differ from the corresponding unchanged-language condition. A recovery cue may temporarily replace that instruction. We initialize each task with states generated for that exact scene, including the [environment perturbations](https://github.com/Zxy-MLlab/LIBERO-PRO/pull/37).

The [left/right convention for the moka pot](https://github.com/Zxy-MLlab/LIBERO-PRO/issues/38) has been questioned upstream. We retained the published left-pot instruction and its goal for KITCHEN_SCENE8, including all 50 trials. Differences in prompt routing, state generation and object mapping limit comparisons with other reported scores.

## Controller and inputs

The actor uses five-action chunks. It receives the perturbed instruction, RGB images and proprioception. The [monitor](../libero_pro/decide.py) looks for arrested motion or repeated gripper activity without access to the perturbation name, task history or failure labels. For each event it asks about earlier and current images with the options in two different orders. Agreement can trigger a bounded retreat or a short instruction. A cue expires after 45 steps. There are at most three checks and one intervention in the original horizon.

A total of 4,398 episodes contained a query. Of 8,056 checks, 6,987 yielded inconsistent answers after matching the options by meaning. The controller changed the action or instruction in 283 episodes, of which 27 ended successfully. The study has no paired base-policy run on these 10,000 starts.

Each cell has 500 trials. The [file comparison](../libero_pro/lp_stimulus_provenance.csv) reports per-condition task and state hashes. Every initial state came from the scene-specific generator. The evaluation retains all five environment perturbations that kept the original room. See the [exact input changes](../libero_pro/README.md#evaluation-boundary) for the color ambiguity and generator repairs.

### Environment setting and seeds

The pinned generator targets `living_room_table`. In the environment column, five cases already using that room contributed 240/250 successes and the 35 changed cases contributed 818/1,750. The [maintainer described simulator instability](https://github.com/Zxy-MLlab/LIBERO-PRO/issues/9#issuecomment-3630591656) for this axis. The first four axes together give 4,465/8,000 (55.8125%). This subtotal supplements the five-axis score.

We used each initial-state index from 0 through 49 as the simulator seed. The [maintainer's example](https://github.com/Zxy-MLlab/LIBERO-PRO/issues/14#issuecomment-3729605781) fixes the seed to zero and cautions that placement can depend on it. Both the seed convention and the generator differences matter when comparing scores.

## Results

The scale is 0 to 1. The primary mean covers 10,000 episodes.

| Suite | Object | Position | Semantics | Task | Environment | Mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| goal | 0.9740 | 0.2600 | 0.9420 | 0.2160 | 0.2900 | 0.5364 |
| spatial | 0.9820 | 0.3000 | 0.9760 | 0.5460 | 0.3900 | 0.6388 |
| 10 | 0.5000 | 0.0980 | 0.9200 | 0.1660 | 0.7100 | 0.4788 |
| object | 0.9180 | 0.0280 | 0.9960 | 0.1080 | 0.7260 | 0.5552 |
| all | 0.8435 | 0.1715 | 0.9585 | 0.2590 | 0.5290 | 0.5523 |

Excluding the repaired mug condition gives 0.55055 over 9,950 episodes. This prespecified sensitivity analysis is separate from the primary mean.

## Reproduction

The [evaluation download](../evidence/Interject-LIBERO-PRO-evaluation.zip) includes `Interject-LIBERO-PRO-reproduction.tar.gz`, SHA-256 `a3796432743da8e6197dbc4d14b042e44aa9654ecafa735a5812973eeb87a551`.

The launcher replaces our scheduler with portable commands. The policy and score tables passed offline verification. The measured rollouts came from the original cluster run. Reproducing the complete simulation on a fresh installation remains an independent check.

Cluster summary SHA-256 `4a69aa0e58bfa69d08b5b88803780d2b76c88fc3c064e1c9c402adb16d12877f`.
