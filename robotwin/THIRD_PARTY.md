# Third-party text in this folder

Each licence below was read in the licence file of the pinned upstream version (`setup/build_env.sh`, `setup/requirements_robotwin.txt`) on 2026-12-30. The files of this folder were compared with the upstream files by token sequences.
The notices and licence texts are in [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).

| Upstream | Version | Licence | Licence file |
|---|---|---|---|
| XPolicyLab | `fa431ecd893ee706883e64fe5fe1464ec8cd928d` | Apache-2.0 (copyright line of the licence file not filled in) | <https://github.com/XPolicyLab/XPolicyLab/blob/fa431ecd893ee706883e64fe5fe1464ec8cd928d/LICENSE> |
| LingBot-VLA, as contained in XPolicyLab | same commit, `policy/LingBot_VLA/lingbot_vla` | Apache-2.0, Copyright [2026] [Robbyant Team] | <https://github.com/XPolicyLab/XPolicyLab/blob/fa431ecd893ee706883e64fe5fe1464ec8cd928d/policy/LingBot_VLA/lingbot_vla/LICENSE> |
| RoboTwin | `ea8b21121ebb3cd201ff5b3fe361944ac94eda3f` | MIT, Copyright (c) 2025 Tianxing Chen (陈天行) | <https://github.com/RoboTwin-Platform/RoboTwin/blob/ea8b21121ebb3cd201ff5b3fe361944ac94eda3f/LICENSE> |
| SAPIEN | `3.0.0b1` | MIT, Copyright (c) 2020 SU Lab, UCSD (later versions: Apache-2.0) | <https://github.com/haosulab/SAPIEN/blob/3.0.0b1/LICENSE> |
| checkpoint `robbyant/lingbot-vla-4b-posttrain-robotwin` | current model card | Apache-2.0 according to the model card; no licence file in the model repository | <https://huggingface.co/robbyant/lingbot-vla-4b-posttrain-robotwin> |

| file | lines | source | what |
|---|---|---|---|
| `policy_adapter/XPolicyLab/policy/LingBot_VLA_rep/model.py` | whole file | LingBot-VLA, `deploy/lingbot_robotwin_policy_rep.py`; XPolicyLab, `policy/LingBot_VLA/model.py` | **adapted, large parts identical** (`select_action`, `get_model`, `infer`: about 70% of the tokens). Our changes: written as a subclass of the XPolicyLab adapter, optional cast to bfloat16 in main memory, attention implementation from `LINGBOT_ATTN`, mapping of the name `bounds_99`, log lines |
| `policy_adapter/XPolicyLab/policy/LingBot_VLA_rep/deploy.yml` | whole file | XPolicyLab, `policy/LingBot_VLA/deploy.yml` | copied; changed: `policy_name` and the first comment |
| `policy_adapter/XPolicyLab/setup_policy_server_shared.py` | whole file | XPolicyLab, `setup_policy_server.py` | our file; start-up and protocol follow the original server, whose classes are imported |
| `policy_adapter/lingbot_rep_view/config.json` | whole file | checkpoint `lingbot-vla-4b-posttrain-robotwin`, `config.json` | copied; the line `"dtype": "float32"` removed |
| `render_guard/rt_guard.py` | 13-15 | SAPIEN 3.0.0b1, `vulkan_shader/rt/ray.glsl` and `camera.rgen` | a few lines of the shader source, used as search and replacement text; the replacement text is changed by us. At run time the installed shader folder is copied to `RT_WORK` on the user's machine |
| `collect/rt_common.py` | 19-25, 35 | RoboTwin, task and configuration names | list of the 50 task names (also in `collect/jobs.csv`, `split.json`, `render_guard/units*.txt`) and two configuration names |
| `collect/rt_sim.py` | 49-130, 172-177, 293-321, 367-398 | RoboTwin, `scripts/eval_policy_xpolicylab.py`, `envs/_base_task.py` | same calls in the same order; own text, no long identical passage found |
| `collect/vpg_arm.py` | 28-34, 71-82 | RoboTwin, `envs/robot/robot.py`, `envs/_base_task.py`, `envs/_GLOBAL_CONFIGS.py`, `envs/camera/camera.py` | constants, names of gripper orientations, one identical statement (conversion to 8-bit colour) |
| `collect/policy_server_sup.py` | 61-80 | XPolicyLab, `setup_policy_server.py` | start-up follows the original server |
| `collect/node.py` | 46-47 | XPolicyLab | names of the options of its policy server |
| `closed_loop/closed_loop_rt.py` | 73-161 | RoboTwin, `scripts/eval_policy_xpolicylab.py` | episode loop and some log lines follow the official script; own text |
| `closed_loop/cl_vpg_rt.py` | 96-272 | RoboTwin, `scripts/eval_policy_xpolicylab.py` | the same episode loop |
| `setup/build_env.sh` | 44-45 | RoboTwin, `scripts/_install.sh` | copied: two `sed` edits of the installed sapien and mplib files |
| `setup/resources.tsv` | all | Hugging Face and ModelScope repositories named in the file | names, sizes and hashes only; the files are downloaded by the user |

`collect/vpg_server.py` and `collect/loc_cam.py`: no copied passage was found. The box prompt asks for `bbox_2d` in 0-1000 coordinates, the format of the Qwen-VL models.

## Not included, but installed or downloaded at run time

Each has its own terms. **Two of them allow non-commercial use only:**

- **cuRobo** at the pinned commit `d64c4b005459db10c5dd867d8b30a87d5bda9bdb`: NVIDIA License, non-commercial use only ("research or evaluation purposes only", section 3.3). Later versions are Apache-2.0.
- **Qwen2.5-VL-3B-Instruct**: Qwen RESEARCH LICENSE AGREEMENT. The LingBot-VLA checkpoint uses its tokenizer and configuration.

Others: RoboTwin (MIT; its asset repository says MIT, and the RoboTwin 2.0 paper names Objaverse and SAPIEN PartNet-Mobility as sources of some objects), XPolicyLab and LingBot-VLA (Apache-2.0), lerobot (Apache-2.0), pytorch3d (BSD), SAPIEN 3.0.0b1 (MIT), mplib (MIT), flash-attention (BSD-3-Clause), Qwen3.5-4B (Apache-2.0).
