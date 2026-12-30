# LingBot_VLA_rep: XPolicyLab adapter for the published checkpoint lingbot-vla-4b-posttrain-robotwin.
# Reason: LingBot_VLA/model.py of XPolicyLab follows the default script deploy/lingbot_robotwin_policy.py (14 values [left arm 6, left gripper, right arm 6, right gripper] go straight into the model),
#   but the README of LingBot-VLA names deploy/lingbot_robotwin_policy_rep.py for reproducing the published checkpoint. The differences between the two scripts are ADAPTED FROM THAT SCRIPT here:
#   1. The state is reordered to [left arm 6, right arm 6, left gripper, right gripper] before normalisation (statistics data_type='robotwin_rep', file robotwin_all_new.json).
#   2. After padding to 75 values it is reordered again: values 0-11 are the arms, 12 and 13 stay empty, 14 and 15 are the grippers.
#   3. Model output [0..5,14,6..11,15] gives [left arm 6, left gripper, right arm 6, right gripper]; the first 14 values are unnormalised.
#   4. The training configuration lingbotvla_cli.yaml is in the checkpoint folder; the base model path is QWEN25_PATH; the model is built with eval=True; attention implementation 'eager'.
# One name has to be mapped: the checkpoint says norm_type bounds_99, the transform.py that comes with XPolicyLab knows only bounds_99_woclip.
#   In the lingbot-vla repository bounds_99 has the same formula (no clipping), so the values do not change.
# Everything else (image processing, prompt, executing the whole chunk of 50 steps) is as in LingBot_VLA/model.py. No official file is changed.
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml
from torch import Tensor
from transformers import AutoConfig
from lerobot.configs.policies import PreTrainedConfig

from XPolicyLab.policy.LingBot_VLA import model as base
from XPolicyLab.policy.LingBot_VLA.model import (
    LingbotVlaPolicy, Normalizer, build_processor, load_model_weights, merge_qwen_config,
    prepare_images, prepare_language, prepare_state,
)

LINGBOT_ROOT = Path(base.__file__).resolve().parent / "lingbot_vla"


class RepPreprocessMixin:

    @torch.no_grad
    def select_action(self, observation: dict[str, Tensor], use_bf16: bool = False, vlm_causal: bool = False, noise: Tensor | None = None):
        self.eval()
        device = 'cuda'
        dtype = torch.bfloat16 if use_bf16 else torch.float32
        s1 = time.time()
        if len(observation['images'].shape) == 4:
            observation['images'] = observation['images'].unsqueeze(0)
            observation['img_masks'] = observation['img_masks'].unsqueeze(0)
        state_indices = list(range(12)) + list(range(73, 75)) + list(range(12, 14)) + list(range(14, 73))
        observation['state'] = observation['state'][state_indices]
        actions = self.model.sample_actions(
            observation['images'].to(dtype=dtype, device=device),
            observation['img_masks'].to(device=device),
            observation['lang_tokens'].unsqueeze(0).to(device=device),
            observation['lang_masks'].unsqueeze(0).to(device=device),
            observation['state'].unsqueeze(0).to(dtype=dtype, device=device),
            vlm_causal=vlm_causal,
        )
        action_indices = list(range(6)) + [14] + list(range(6, 12)) + [15]
        actions = actions[:, :, action_indices]
        print(f'sample_actions cost {time.time() - s1} s')
        observation['action'] = actions.squeeze(0)[:, :14].to(dtype=torch.float32, device='cpu')
        if use_bf16:
            observation['state'] = observation['state'].to(dtype=torch.float32)
        return self.normalizer.unnormalize(observation)


class LingBotVlaRepInferencePolicy(RepPreprocessMixin, LingbotVlaPolicy):
    pass


class Model(base.Model):

    def __init__(self, model_cfg) -> None:
        # saves GPU memory only: the official code moves the float32 model to the GPU (peak about 17 GB) and then casts to bfloat16; here it is cast in main memory first (about 9 GB). Same values.
        self._rep_cast_on_cpu = not model_cfg.get("use_fp32", False)
        super().__init__(model_cfg)

    def get_model(self, checkpoint_path) -> LingbotVlaPolicy:
        print(f"[rep] loading model from: {checkpoint_path}")
        config = PreTrainedConfig.from_pretrained(checkpoint_path)
        with open(Path(checkpoint_path) / 'lingbotvla_cli.yaml', 'r') as f:
            training_config = yaml.safe_load(f)
        training_model_config = training_config['model']
        training_model_config.update(training_config['train'])
        for k, v in training_model_config.items():
            v = getattr(config, k, training_model_config[k])
            setattr(config, k, v)
        config.attention_implementation = os.environ.get('LINGBOT_ATTN', 'eager')

        base_model_path = os.environ.get('QWEN25_PATH', './Qwen2.5-VL-3B-Instruct/')
        if 'qwen2' not in base_model_path.lower():
            raise ValueError(f"QWEN25_PATH should point to Qwen2.5-VL-3B-Instruct, got {base_model_path}")
        config.tokenizer_path = base_model_path
        self.model_name = 'lingbotvla'
        qwen_config = AutoConfig.from_pretrained(base_model_path)
        config = merge_qwen_config(config, qwen_config)
        if 'vocab_size' in training_config['model'] and training_config['model']['vocab_size'] != 0:
            config.vocab_size = training_config['model']['vocab_size']
        self.processor = build_processor(base_model_path)
        self.language_tokenizer = self.processor.tokenizer
        self.image_processor = self.processor.image_processor
        data_config = SimpleNamespace(**training_config['data'])
        if data_config.norm_type == 'bounds_99':
            data_config.norm_type = 'bounds_99_woclip'  # same formula, see the top of this file

        print('[rep] Initializing model ... ')
        policy = LingBotVlaRepInferencePolicy(config, tokenizer_path=base_model_path, eval=True)
        load_model_weights(policy, checkpoint_path, strict=True)

        policy.feature_transform = None
        self.data_config = data_config
        self.config = config
        self.joint_max_dim = training_config['train']['max_action_dim']
        self.action_dim = 14
        self.chunk_size = training_config['train']['chunk_size']
        policy.action_dim = self.action_dim
        policy.chunk_size = self.chunk_size
        self.norm_stats_file = LINGBOT_ROOT / 'assets/norm_stats/robotwin_all_new.json'
        self.use_depth_align = False
        with open(self.norm_stats_file) as f:
            self.norm_stats = json.load(f)
        policy.normalizer = Normalizer(
            norm_stats=self.norm_stats['norm_stats'],
            from_file=True,
            data_type='robotwin_rep',
            norm_type={
                "observation.images.cam_high": "identity",
                "observation.images.cam_left_wrist": "identity",
                "observation.images.cam_right_wrist": "identity",
                "observation.state": self.data_config.norm_type,
                "action": self.data_config.norm_type,
            },
        )
        if getattr(self, "_rep_cast_on_cpu", False):
            policy = policy.to(torch.bfloat16)
        print(f'[rep] Model initialized: attn={config.attention_implementation} norm={self.data_config.norm_type} stats={self.norm_stats_file.name}')
        return policy

    def infer(self, observation, center_crop=True):
        if 'reset' in observation and observation['reset']:
            self.reset(checkpoint_path=observation['checkpoint_path'] if 'checkpoint_path' in observation else None)
            return dict(action=None)
        self.resize_image(observation)
        for k, v in observation.items():
            if isinstance(v, np.ndarray):
                observation[k] = torch.from_numpy(v)
        indices = list(range(6)) + list(range(7, 13)) + [6] + [13]
        observation["observation.state"] = observation["observation.state"][indices]
        normalized_observation = self.vla.normalizer.normalize(observation)
        base_image = (normalized_observation["observation.images.cam_high"] * 255).to(torch.uint8)
        left_wrist_image = (normalized_observation["observation.images.cam_left_wrist"] * 255).to(torch.uint8)
        right_wrist_image = (normalized_observation["observation.images.cam_right_wrist"] * 255).to(torch.uint8)
        obs_dict = {
            "image": {"base_0_rgb": base_image, "left_wrist_0_rgb": left_wrist_image, "right_wrist_0_rgb": right_wrist_image},
            "state": normalized_observation["observation.state"].to(torch.float32),
            "prompt": [observation["task"]],
        }
        state = prepare_state(self.config, obs_dict)
        lang_tokens, lang_masks = prepare_language(self.config, self.language_tokenizer, obs_dict)
        images, img_masks, _ = prepare_images(self.config, self.image_processor, obs_dict)
        observation = {'images': images, 'img_masks': img_masks, 'state': state, 'lang_tokens': lang_tokens, 'lang_masks': lang_masks}
        if self.use_bf16:
            observation['state'] = observation['state'].to(torch.bfloat16)
        action = self.vla.select_action(observation, self.use_bf16, self.config.vlm_causal)['action']
        action = action.float().cpu().numpy()[..., :self.action_dim]
        return dict(action=action)
