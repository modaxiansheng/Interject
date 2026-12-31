# Interject on RoboTwin 2.0

[Run the policy](../robotwin/README.md) · [Episode records and checksums](../evidence/Interject-RoboTwin-evaluation.zip) · [All tasks](../evidence/tasks.csv) · [Paper](https://arxiv.org/abs/2612.48327)

## Scope

We keep the base policy and [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a) frozen. A motion or gripper event can trigger a visual check. The policy receives at most one intervention per episode. All recovery actions consume the original step budget. Each episode starts without a history of prior outcomes. The [research paper](https://arxiv.org/abs/2612.48327) studies interruption on paired samples. The leaderboard experiments use a separate inference-only implementation.

The [Evo-1 checkpoint](https://huggingface.co/MINT-SJTU/Evo1_RoboTwin2_clean/tree/ce8c583724706fbf7a03c17237761c65bf6813a7) is the clean-data release for Aloha-AgileX. Its authors report 50 clean demonstrations for each of 50 tasks. The release uses [InternVL3-1B](https://huggingface.co/OpenGVLab/InternVL3-1B/tree/4415a3b810e636d11dfa86b0e9ba40bb00535aa8). The [upstream adapter](https://github.com/XPolicyLab/XPolicyLab/tree/51f42a51f8a22f5368679798a6cb84680940c215/policy/Evo_1) provides training and deployment code. The original action horizon is 37 with a nine-step smoothing kernel. For each task and configuration the evaluator keeps the first 100 expert-valid seeds from 100000 onward. Only the evaluator sees the expert verdict.

The [listing policy](https://robotwin-platform.github.io/leaderboard.html) calls for clean and randomized results, a report, code and weights. The packaged adapter and this note accompany the upstream checkpoints.

## Controller and inputs

This is one shared frozen policy on 50 tasks. Evo-1 consumes three RGB streams and a 14-value joint observation. The policy receives no depth, point clouds, expert actions or simulator object poses. The [controller](../robotwin/controller.py) monitors hand displacement and gripper switches across action chunks. It asks a question at most three times, with at least 74 commands between queries. A check uses an earlier workspace image, the current workspace and a close-up. Two orderings of the answer options must agree in meaning to change control.

For an agreed retreat, both hands must be open and the recorded trajectory must have a usable open-hand suffix. The recovery reverses at most 32 recorded joint targets. A short instruction can guide the base policy for up to 74 commands. If retreat is unavailable the controller can issue just the instruction. A missing usable instruction in that case leaves the policy in control.

Across 6,090 checks, 5,816 valid pairs disagreed and 46 had an invalid answer. Another 223 agreed on continuing. Five agreed on retreat. One led to trajectory reversal, three to a cue alone and one to no change. None of the four episodes with an intervention succeeded. This evaluation has no matched Evo-1 control. The table measures system performance and cannot establish a gain from intervention.

[Per-task percentages for the two environments](../evidence/robotwin.csv) · [Deployment instructions](../robotwin/README.md) · [Upstream Evo-1](https://github.com/MINT-SJTU/Evo-1/tree/5fd14b015013c4fd0aacf5f8f48f868ca9b870a2)

### Training provenance and deployment settings

We use the downloaded Evo-1 RoboTwin clean weights without any additional post-training. The upstream authors document [initialization from InternVL3-1B with a randomly initialized action expert](https://github.com/MINT-SJTU/Evo-1/issues/42#issuecomment-7553174968), their [training procedure](https://github.com/MINT-SJTU/Evo-1/blob/5fd14b015013c4fd0aacf5f8f48f868ca9b870a2/README.md#-training-on-your-own-dataset) and [trainer](https://github.com/MINT-SJTU/Evo-1/blob/5fd14b015013c4fd0aacf5f8f48f868ca9b870a2/Evo_1/scripts/train.py). The RoboTwin adapter includes [data preparation](https://github.com/XPolicyLab/XPolicyLab/blob/51f42a51f8a22f5368679798a6cb84680940c215/policy/Evo_1/process_data.sh), a [training launcher](https://github.com/XPolicyLab/XPolicyLab/blob/51f42a51f8a22f5368679798a6cb84680940c215/policy/Evo_1/train.sh) and [deployment code](https://github.com/XPolicyLab/XPolicyLab/blob/51f42a51f8a22f5368679798a6cb84680940c215/policy/Evo_1/model.py). The [adapter authors](https://github.com/XPolicyLab/XPolicyLab/blob/51f42a51f8a22f5368679798a6cb84680940c215/policy/Evo_1/README.md#training) describe example training defaults. The exact training recipe behind the downloaded weights remains unverified.

For policy inference we index the noise seed by episode identifier and action-chunk request number. This differs from a single seed at model startup. The camera sampling schedule and the additional conditional renderer checks appear below. The per-episode archive records which starts needed compatibility handling.

## Results

| Environment | Episodes | Successes | Rate | Asked | Intervened | Success with intervention |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| demo_clean | 5,000 | 3,188 | 63.76% | 1,322 | 0 | 0 |
| demo_randomized | 5,000 | 532 | 10.64% | 1,840 | 4 | 0 |
| Equal mean | 10,000 | 3,720 | 37.20% | 3,162 | 4 | 0 |

Each count refers to episodes. Multiple checks in the same episode count once in the Asked column. A successful episode that includes an intervention cannot establish whether the robot would have succeeded without help. The two environments have equal weight.

Across 69 starts we logged 144 incomplete technical attempts. The native renderer ultimately completed 0 of those starts. The other 69 used the compatibility procedure. If every start with an incomplete attempt is counted first as a failure and then as a success, the average ranges from 37.18% to 37.87%. This diagnostic leaves the primary score unchanged.

On rank / demo_randomized / move_stapler_pad / 042, native capture stalled twice after 0 commands and the guard stalled twice after 74. The worker had written 77 completed episodes. We preserved that prefix and scheduled only the 33 incomplete or unstarted assignments on a fresh slot. Its first worker isolated the stalled start. A fresh four-input check preceded reuse of the same guard. Both sets of interruptions are included above.

Two native camera calls at the same uncompleted start on place_mouse_pad raised a Vulkan device-lost error in waitIdle. That spelling was initially recorded as a process exception. We verified both original child log digests, the two matched input IDs and camera stacks before moving only the unfinished portion. The continuation supervisor also recognizes that camera error. The same four-input comparison and two-failure threshold apply.

One input required a further repair. On randomized move_stapler_pad 042, both attempts in the isolated worker stopped in right-wrist capture after command 74, matching the previous two guarded stalls. An attempted change to shadow handling failed all four input comparisons. No scored input used that change. Only this input used an extra guard for a secondary camera ray with zero accumulated attenuation and a direction that is zero or contains a NaN. It leaves shadow and hit code unchanged. Terminating a zero-contribution path may change the random sequence. A fresh four-input comparison passed before execution. The completed episode failed. Without that repair there are 9,999 outcomes and one missing value. Setting that value first to zero and then to one yields 37.20% to 37.21% across all starts. The comparison checks sampled frames only.

### Seed validation and camera capture

The evaluator considered 15,181 candidates. It recorded 3,258 failed expert attempts, 1,916 unstable starts and 7 other expert errors before reaching 100 valid starts in each group. These decisions precede policy evaluation. The expert ledger includes all attempts.

Every simulator command and termination check ran. The adapter rendered the three cameras at each observation consumed by the policy. It skipped only discarded frame captures between model queries. The original task logic and camera settings were retained.

### Renderer compatibility

The shader signatures were native `19f4f8cdd31ce35f` and guarded `565c8989a8e28716`, native `19f4f8cdd31ce35f` and guarded `6552d4f1f36f98a5`. Each pair in the machine-readable audit lists the guard first. The episode source table and camera audit give the deployment and checks for each exception.

The native SAPIEN renderer encountered timeouts and Vulkan device errors while acquiring camera images. For 69 specific starts with at least two documented camera failures, we enabled the [published shader guard](https://github.com/modaxiansheng/Interject/tree/04f3b34fa91508fa292679bd51130dbd3333cc67/robotwin/render_guard). It sends rays with a NaN origin to the miss shader. Each affected job first checked the native and guarded camera inputs and two proposed action chunks for exact agreement over four independent, unscored starts. The original simulator task logic, scenes and seeds are unchanged.

The complete result includes 292 episodes on continuation jobs and retains all completed original episodes. The guard subset recorded 2 successes. Assigning all guarded outcomes first to failure and then to success puts the full mean between 37.18% and 37.87%. We request an eligibility check for this handling.

## Reproduction

The [evaluation download](../evidence/Interject-RoboTwin-evaluation.zip) includes `Interject-RoboTwin-reproduction.tar.gz`, SHA-256 `0e1282108f079f422f3619e148535fbd2b666c0e031a2fa4cda9dc20305abdb5`.

The launcher replaces our scheduler with portable commands. The policy and score tables passed offline verification. The measured rollouts came from the original cluster run. Reproducing the complete simulation on a fresh installation remains an independent check.

Cluster summary SHA-256 `d1abf5a84c98b8e66cdd4d281a22847ec75699c6452649b4559604113de2ad12`.

## Per-task results

Each cell reports the number of successes among 100 starts. The final column averages those percentages.

| Task | Clean | Randomized | Mean |
| --- | ---: | ---: | ---: |
| adjust_bottle | 100 | 48 | 74.0% |
| beat_block_hammer | 77 | 11 | 44.0% |
| blocks_ranking_rgb | 88 | 15 | 51.5% |
| blocks_ranking_size | 61 | 10 | 35.5% |
| click_alarmclock | 98 | 19 | 58.5% |
| click_bell | 99 | 34 | 66.5% |
| dump_bin_bigbin | 96 | 0 | 48.0% |
| grab_roller | 97 | 22 | 59.5% |
| handover_block | 65 | 3 | 34.0% |
| handover_mic | 100 | 2 | 51.0% |
| hanging_mug | 14 | 0 | 7.0% |
| lift_pot | 80 | 5 | 42.5% |
| move_can_pot | 64 | 2 | 33.0% |
| move_pillbottle_pad | 74 | 3 | 38.5% |
| move_playingcard_away | 81 | 1 | 41.0% |
| move_stapler_pad | 2 | 0 | 1.0% |
| open_laptop | 83 | 0 | 41.5% |
| open_microwave | 65 | 1 | 33.0% |
| pick_diverse_bottles | 40 | 22 | 31.0% |
| pick_dual_bottles | 74 | 42 | 58.0% |
| place_a2b_left | 52 | 8 | 30.0% |
| place_a2b_right | 34 | 4 | 19.0% |
| place_bread_basket | 67 | 15 | 41.0% |
| place_bread_skillet | 57 | 11 | 34.0% |
| place_burger_fries | 95 | 27 | 61.0% |
| place_can_basket | 47 | 2 | 24.5% |
| place_cans_plasticbox | 68 | 10 | 39.0% |
| place_container_plate | 93 | 6 | 49.5% |
| place_dual_shoes | 9 | 0 | 4.5% |
| place_empty_cup | 73 | 14 | 43.5% |
| place_fan | 33 | 0 | 16.5% |
| place_mouse_pad | 19 | 0 | 9.5% |
| place_object_basket | 73 | 5 | 39.0% |
| place_object_scale | 52 | 0 | 26.0% |
| place_object_stand | 80 | 9 | 44.5% |
| place_phone_stand | 73 | 2 | 37.5% |
| place_shoe | 35 | 7 | 21.0% |
| press_stapler | 79 | 43 | 61.0% |
| put_bottles_dustbin | 73 | 1 | 37.0% |
| put_object_cabinet | 40 | 8 | 24.0% |
| rotate_qrcode | 36 | 0 | 18.0% |
| scan_object | 28 | 0 | 14.0% |
| shake_bottle | 91 | 27 | 59.0% |
| shake_bottle_horizontally | 98 | 28 | 63.0% |
| stack_blocks_three | 5 | 0 | 2.5% |
| stack_blocks_two | 99 | 4 | 51.5% |
| stack_bowls_three | 78 | 19 | 48.5% |
| stack_bowls_two | 95 | 32 | 63.5% |
| stamp_seal | 16 | 0 | 8.0% |
| turn_switch | 32 | 10 | 21.0% |
