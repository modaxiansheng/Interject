# Text and data taken from, or closely following, other projects (robocasa365/)

Each licence below was read in the licence file of the pinned upstream commit (`setup/setup.sh`) on 2026-12-30. The files of this folder were compared with the upstream files by token sequences.
The notices and licence texts are in [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md). Line numbers are those of this version.

| Upstream | Commit | Licence | Licence file |
|---|---|---|---|
| Xiaomi-Robotics-1 | `0dd7aef8dc87296246aae812a1f59ccb708e5546` | Apache-2.0, Copyright 2026 Xiaomi Corporation | <https://github.com/XiaomiRobotics/Xiaomi-Robotics-1/blob/0dd7aef8dc87296246aae812a1f59ccb708e5546/LICENSE> |
| robosuite | `5ce6643f3092639d08f7b0f90ed1c6a84f50552c` | MIT, Copyright (c) 2022 Stanford Vision and Learning Lab and UT Robot Perception and Learning Lab | <https://github.com/ARISE-Initiative/robosuite/blob/5ce6643f3092639d08f7b0f90ed1c6a84f50552c/LICENSE> |
| robocasa | `7bfc60c9d26c02506d4265cbe0e86b35e6e25d42` | code MIT, Copyright (c) 2026 the RoboCasa Team; assets and datasets CC BY 4.0 (README) | <https://github.com/robocasa/robocasa/blob/7bfc60c9d26c02506d4265cbe0e86b35e6e25d42/LICENSE> |

| File | Lines | What | Source | Result of the comparison |
|---|---|---|---|---|
| `collect/xr_server.py` | 15-49, 52-75 | wire protocol (4-byte length + pickle), receive loop, model loading and forward call; seeding, threads and the sdpa switch are ours | Xiaomi-Robotics-1, `deploy/server.py` | adapted; short identical statements |
| `collect/gen_branches_rc.py` | 149-163 (`make_infer`) | how state history, images and instruction are turned into a policy request and actions | Xiaomi-Robotics-1, `eval_robocasa365/entry.py` (`infer`) | adapted; same statements, partly identical |
| `collect/gen_branches_rc.py` | trunk loop in `run` | order of environment creation, reset, history and 16-step chunks | Xiaomi-Robotics-1, `eval_robocasa365/entry.py` (`evaluate_task`) | same order, own text |
| `closed_loop/closed_loop_rc.py` | episode loop | same loop and settings as the official evaluation | Xiaomi-Robotics-1, `eval_robocasa365/entry.py` (`evaluate_task`) | same order, own text |
| `collect/rc_sim.py` | 133-153 (`PolicyState`) | observation history with interval and action buffer of the evaluation loop | Xiaomi-Robotics-1, `eval_robocasa365/entry.py` | same logic, own text |
| `collect/rc_sim.py` | 23 | constant 0.05 m per unit of end-effector action | robosuite, `controllers/config/robots/default_pandaomron.json` | one number |
| `collect/rc_common.py` | 50-59 | names and grouping of the 50 evaluation tasks | robocasa, `utils/dataset_registry.py` | copied list of names |
| `closed_loop/closed_loop_rc.py` | 40-50 (`episodes`), 225-234 (`load_official`) | numbering and seeds of the official evaluation, format of its result files | Xiaomi-Robotics-1, `eval_robocasa365` | same rule, own text |
| `closed_loop/jobs_official2500.csv`, `jobs.csv`, `split.json`, `heldout_task_names.json` | all | task names, task indices, order and horizons | robocasa, dataset registry; Xiaomi-Robotics-1, `eval_robocasa365` | names and numbers |
| `render_fix_rc.py` | whole file | replaces methods of `MjRenderContext` and repeats short parts of them | robosuite, `utils/binding_utils.py` | adapted; signatures and single statements identical |
| `tests/cpu_snapshot_test.py` | 22-43 (`make`, `env_action`) | arguments of `robosuite.make` and assembly of the action vector | robocasa, `wrappers/gym_wrapper.py` (`RoboCasaGymEnv`) | adapted; short identical statements |
| `setup/requirements_*.txt` | all | package versions of the two environments, a list made by us | - | the packages have their own licences |

Changes: the passages were shortened, merged with our own code and, for the server, extended by seeds and threads.

Not copied, but imported or downloaded at run time, under their own terms: Xiaomi-Robotics-1 code and weights (Apache-2.0; its model code is executed with `trust_remote_code`), robosuite (MIT), robocasa (MIT; assets CC BY 4.0), the two Lightwheel asset packages (mirror `IIFAN/robocasa365-lightwheel-*`, whose card says Apache-2.0; the original publisher's terms were not found), MuJoCo (Apache-2.0), Qwen3.5-4B (Apache-2.0), flash-attention (BSD-3-Clause).

`rules.py`, `rfx_common.py`, `frame_health_rc.py`, `cal_task.py`, the prompts in `collect/rc_common.py`, `collect/vserve_rc.py` and `pairs/strict_rc_vpg.py`: no copied passage was found. The example phrases in the prompts follow the style of robocasa task descriptions.
