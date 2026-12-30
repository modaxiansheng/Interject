# Third-party notices

The code of this repository is released under the Apache License 2.0 (see [LICENSE](LICENSE)). It contains some passages that were adapted or copied from the projects below. Those passages stay under the licence of their project. The tables in [robocasa365/THIRD_PARTY.md](robocasa365/THIRD_PARTY.md) and [robotwin/THIRD_PARTY.md](robotwin/THIRD_PARTY.md) name every file, the source and the changes.

Licence files were read on 2026-12-30 at the versions given here.

## 1. Code and text contained in this repository

### Apache License 2.0

The full text of the licence is in [LICENSE](LICENSE). None of these projects has a NOTICE file at the version given.

- **Xiaomi-Robotics-1**, commit `0dd7aef8dc87296246aae812a1f59ccb708e5546`, <https://github.com/XiaomiRobotics/Xiaomi-Robotics-1>. Copyright 2026 Xiaomi Corporation.
  Used in modified form in `robocasa365/collect/xr_server.py`, `robocasa365/collect/gen_branches_rc.py`, `robocasa365/collect/rc_sim.py` and `robocasa365/closed_loop/closed_loop_rc.py`.
- **LingBot-VLA**, as contained in XPolicyLab commit `fa431ecd893ee706883e64fe5fe1464ec8cd928d`, <https://github.com/Robbyant/lingbot-vla>. Copyright 2026 Robbyant Team.
  Used in modified form in `robotwin/policy_adapter/XPolicyLab/policy/LingBot_VLA_rep/model.py`. `robotwin/policy_adapter/lingbot_rep_view/config.json` is the configuration of the published checkpoint `robbyant/lingbot-vla-4b-posttrain-robotwin` (Apache-2.0 according to its model card) without the line `dtype`.
- **XPolicyLab**, commit `fa431ecd893ee706883e64fe5fe1464ec8cd928d`, <https://github.com/XPolicyLab/XPolicyLab>. The licence file names no copyright holder; copyright the XPolicyLab authors.
  Used in modified form in `robotwin/policy_adapter/XPolicyLab/` and `robotwin/collect/policy_server_sup.py`.
- **RPent**, commit `886b3b274d3dd30bbc15615ea512d65ae90bc8b3`, <https://github.com/RLinf/RPent>. The licence file names no copyright holder; copyright the RLinf authors.
  A few statements of `robots/libero/env_server.py` (`make_env`) are used in modified form in `libero_pro/branch/br_env.py` (`make_inproc`).

### MIT License

- **RoboTwin**, commit `ea8b21121ebb3cd201ff5b3fe361944ac94eda3f`, <https://github.com/RoboTwin-Platform/RoboTwin>. Copyright (c) 2025 Tianxing Chen (陈天行).
  Task and configuration names, two `sed` commands of the installation script, and short passages that follow the evaluation script, in `robotwin/`.
- **robosuite**, commit `5ce6643f3092639d08f7b0f90ed1c6a84f50552c`, <https://github.com/ARISE-Initiative/robosuite>. Copyright (c) 2022 Stanford Vision and Learning Lab and UT Robot Perception and Learning Lab.
  Short passages of `utils/binding_utils.py` in `robocasa365/render_fix_rc.py`. The licence file of robosuite adds: "This software includes the partial implementation of Deepmind Mujoco https://github.com/deepmind/mujoco. Deepmind Mujoco is licensed under the Apache License, Version 2.0".
- **RoboCasa**, commit `7bfc60c9d26c02506d4265cbe0e86b35e6e25d42`, <https://github.com/robocasa/robocasa>. Copyright (c) 2026 the RoboCasa Team.
  Names and grouping of the evaluation tasks, and short passages of `wrappers/gym_wrapper.py` in `robocasa365/tests/cpu_snapshot_test.py`. The licence file has the same addition about MuJoCo.
- **SAPIEN**, version 3.0.0b1, <https://github.com/haosulab/SAPIEN>. Copyright (c) 2020 SU Lab, UCSD.
  A few lines of the files `ray.glsl` and `camera.rgen` in `robotwin/render_guard/rt_guard.py`.

The following text applies to each of the four projects, with the copyright line given above:

```text
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## 2. Images and figures rendered in simulators

**The Apache License of this repository does not cover the rendered simulator frames**: the photographs in `docs/assets/`, the frames inside `docs/paper.pdf`, `docs/figures.pdf`, `docs/figure-source.zip` and `docs/paper-source.zip`, and the videos on the project page. We recorded them, but they show 3D models made by others. We give no permission on behalf of the owners of those models. The 3D models themselves are not included.

| Frames | Assets shown | Terms stated by the publisher |
|---|---|---|
| LIBERO-PRO | LIBERO, <https://github.com/Lifelong-Robot-Learning/LIBERO>, Copyright (c) 2023 Lifelong Robot Learning, and LIBERO-PRO, <https://github.com/Zxy-MLlab/LIBERO-PRO> | code MIT, datasets CC BY 4.0 |
| LIBERO-PRO, scenes with grocery items (`pudding_*`, `sauce_*`) or the cookie box (`ramekin_*`, `cabinet_*`) | objects from the LIBERO folder `stable_hope_objects`, whose name points to the HOPE dataset (LIBERO does not state the origin), <https://github.com/swtyree/hope-dataset>, Copyright (C) 2021 NVIDIA Corporation | CC BY-NC-SA 4.0, <https://creativecommons.org/licenses/by-nc-sa/4.0/>; **use these frames for non-commercial purposes only** |
| RoboCasa365 | RoboCasa assets, <https://github.com/robocasa/robocasa>, the RoboCasa Team | CC BY 4.0, <https://creativecommons.org/licenses/by/4.0/> |
| RoboTwin 2.0 | RoboTwin assets, <https://huggingface.co/datasets/TianxingChen/RoboTwin2.0>. The RoboTwin 2.0 paper names Rodin, Objaverse and SAPIEN PartNet-Mobility as sources | MIT for the asset repository; the original sources have their own terms (for PartNet-Mobility, see the publisher) |

Changes: the frames were rendered, selected, cropped, scaled and combined with labels. Brand names and logos visible on objects belong to their owners and imply no endorsement.

## 3. Paper sources and fonts

`docs/paper-source.zip` contains `algorithm.sty` and `algorithmic.sty` (Copyright 1994 Peter Williams; CTAN lists the package `algorithms` under LGPL 2.1), unchanged. The figure package `docs/figure-source.zip` contains the font Carlito (Copyright (c) 2010-2013 tyPoland Lukasz Dziedzic, SIL Open Font License 1.1). The PDF files embed subsets of Carlito, Liberation, DejaVu Sans, Nimbus and Computer Modern/AMS fonts.

## 4. Software, weights and assets that are not included

The setup scripts and instructions download these items from their publishers. Each has its own terms, and you have to accept them yourself. Items with a restriction:

| Item | Terms |
|---|---|
| cuRobo, commit `d64c4b005459db10c5dd867d8b30a87d5bda9bdb` (RoboTwin) | NVIDIA License, **non-commercial use only** (section 3.3) |
| Qwen2.5-VL-3B-Instruct (RoboTwin policy) | **Qwen RESEARCH LICENSE AGREEMENT** |
| pi0.5 checkpoint `lerobot/pi05_libero_base` and the PaliGemma tokenizer (LIBERO-PRO) | Gemma terms of use |
| SAM 3, `RLinf/sam3` commit `c1f6b1e83967c912f675d8975d437ccdc41e17d8` (LIBERO-PRO) | SAM License; publications that use it must say so |
| HOPE objects inside the LIBERO and LIBERO-PRO assets | CC BY-NC-SA 4.0 |

Without such a restriction: Xiaomi-Robotics-1 code and RoboCasa365 weights, LingBot-VLA, XPolicyLab, RPent, RLinf, openpi, LeRobot, MuJoCo, Qwen3.5-4B (Apache-2.0); RoboTwin, RoboCasa, robosuite, LIBERO, LIBERO-PRO, SAPIEN 3.0.0b1, MPlib (MIT, code); PyTorch3D and flash-attention (BSD).
