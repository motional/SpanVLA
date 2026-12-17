from __future__ import annotations

import contextlib
import os
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn.functional as F
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from transformers.generation.logits_process import LogitsProcessor, LogitsProcessorList
from transformers.generation.stopping_criteria import (
    StoppingCriteria,
    StoppingCriteriaList,
)
from transformers.modeling_outputs import CausalLMOutputWithPast

from models.action_tokenizer import ActionTokenizer
from models.efficient_bridge import EfficientBridge
from models.utils import load_policy
from models.utils.grpo import group_baseline, policy_surrogate


def build_messages(input_features, video_conf, use_cot=False):
    images = input_features["images"]
    min_pixels = video_conf.get("min_pixels", 28 * 28 * 140)
    max_pixels = video_conf.get("max_pixels", 28 * 28 * 140)
    camera_images = {}
    camera_types = ["front_camera", "front_left_camera", "front_right_camera"]
    if input_features["sensor_data_path"]:
        for camera_type in camera_types:
            camera_images[camera_type] = []
            for i in range(4):
                img = images[camera_type][i]
                camera_images[camera_type].append(
                    os.path.join(input_features["sensor_data_path"], img)
                )
    else:
        camera_images = images
    front_camera_1, front_camera_2, front_camera_3, front_camera_4 = camera_images[
        "front_camera"
    ]
    (
        front_left_camera_1,
        front_left_camera_2,
        front_left_camera_3,
        front_left_camera_4,
    ) = camera_images["front_left_camera"]
    (
        front_right_camera_1,
        front_right_camera_2,
        front_right_camera_3,
        front_right_camera_4,
    ) = camera_images["front_right_camera"]
    velocity = input_features["vehicle_velocity"]
    if isinstance(velocity, list) or isinstance(velocity, np.ndarray):
        velocity_x = velocity[0]
        velocity_y = velocity[1]
        velocity = np.sqrt(velocity_x**2 + velocity_y**2)
    acceleration = input_features["vehicle_acceleration"]
    if isinstance(acceleration, list) or isinstance(acceleration, np.ndarray):
        acceleration_x = acceleration[0]
        acceleration_y = acceleration[1]
        acceleration = np.sqrt(acceleration_x**2 + acceleration_y**2)
    his_traj = input_features["his_trajectory"]
    traj = np.array(his_traj, dtype=np.float32)
    proprio = np.zeros((traj.shape[0] - 1, 3), dtype=np.float32)
    proprio[:, :2] = traj[1:, :2] - traj[:-1, :2]
    proprio[:, 2] = traj[1:, 2]
    instruction = input_features["driving_command"].lower()
    if his_traj is not None:
        his_traj_str = ""
        for i in range(len(his_traj)):
            his_traj_str += f"({his_traj[i][0]:.3f},{his_traj[i][1]:.3f})"
    else:
        his_traj_str = "None"
    his_velocity_str = ""
    for i in range(len(his_traj) - 1):
        his_velocity_str += (
            f"({(his_traj[i + 1][0] - his_traj[i][0]) / 0.5:.3f},"
            + f"{(his_traj[i + 1][1] - his_traj[i][1]) / 0.5:.3f})"
        )
    user_content = [
        {
            "type": "text",
            "text": "The autonomous vehicle is equipped with three cameras mounted at the front, left, and right, enabling a comprehensive perception of the surrounding environment.",
        },
        {
            "type": "text",
            "text": "The first video presents the front view of the vehicle, comprising four sequential frames sampled at 2 Hz.",
        },
        {
            "type": "video",
            "min_pixels": min_pixels,
            "max_pixels": max_pixels,
            "video": [
                f"file://{front_camera_1}",
                f"file://{front_camera_2}",
                f"file://{front_camera_3}",
                f"file://{front_camera_4}",
            ],
        },
        {
            "type": "text",
            "text": "The second video presents the front-left view of the vehicle, comprising four sequential frames sampled at 2 Hz.",
        },
        {
            "type": "video",
            "min_pixels": min_pixels,
            "max_pixels": max_pixels,
            "video": [
                f"file://{front_left_camera_1}",
                f"file://{front_left_camera_2}",
                f"file://{front_left_camera_3}",
                f"file://{front_left_camera_4}",
            ],
        },
        {
            "type": "text",
            "text": "The third video presents the front-right view of the vehicle, comprising four sequential frames sampled at 2 Hz.",
        },
        {
            "type": "video",
            "min_pixels": min_pixels,
            "max_pixels": max_pixels,
            "video": [
                f"file://{front_right_camera_1}",
                f"file://{front_right_camera_2}",
                f"file://{front_right_camera_3}",
                f"file://{front_right_camera_4}",
            ],
        },
        {
            "type": "text",
            "text": f"Here is the information about the vehicle: The current velocity of the vehicle is {velocity:.3f} m/s, and the current acceleration is {acceleration:.3f} m/s^2. The vehicle's past driving trajectory (waypoints at 0.5s interval) is: {his_traj_str} meters. The past driving velocity is: {his_velocity_str}m/s. The driving instruction is: {instruction}. Based on the videos and the information, plan the actions for the autonomous vehicle over the next five seconds.",
        },
    ]
    if use_cot:
        system_content = [
            {
                "type": "text",
                "text": "You are an Advanced Full Self-Driving System. You will receive visual observations from the ego vehicle's cameras and dynamic information about the vehicle's current state. Your task is to predict the safe and accurate driving action for the next five seconds.\n\nFirst, carefully analyze the surrounding environment by considering traffic lights, the movements of other vehicles and pedestrians, lane markings, and any other relevant factors.\n\nIf necessary, use step-by-step reasoning (Chain-of-Thought) to arrive at the best driving action. Otherwise, you may directly predict the final driving action.\n\nPresent the final action clearly after your reasoning steps.",
            }
        ]
    else:
        system_content = [
            {
                "type": "text",
                "text": "You are an Advanced Full Self-Driving System. You will be provided with video observations from the ego vehicle's surrounding cameras, along with the vehicle's current dynamic states. Your task is to predict the most safe and accurate driving action for the next five seconds.",
            }
        ]
    messages = [
        {"role": "system", "content": system_content},
        {"role": "user", "content": user_content},
    ]
    return (messages, proprio)


class ExpertLogitsProcessor(LogitsProcessor):
    """Masks out the logits for discrete action tokens during CoT generation."""

    def __init__(self, action_token_offset: int, action_vocab_size: int):
        super().__init__()
        self.action_token_offset = action_token_offset
        self.action_vocab_size = action_vocab_size

    def __call__(
        self, input_ids: torch.LongTensor, scores: torch.FloatTensor
    ) -> torch.FloatTensor:
        scores[
            :,
            self.action_token_offset : self.action_token_offset
            + self.action_vocab_size,
        ] = float("-inf")
        return scores


class StopAfterEOS(StoppingCriteria):
    """Stop generation after EOS token is generated, but allow one more token for KV cache update."""

    def __init__(self, eos_token_id: int, extra_tokens: int = 1):
        super().__init__()
        self.eos_token_id = eos_token_id
        self.extra_tokens = extra_tokens
        self.eos_positions = None

    def __call__(
        self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs
    ) -> bool:
        batch_size = input_ids.shape[0]
        if self.eos_positions is None:
            self.eos_positions = torch.full((batch_size,), -1, device=input_ids.device)
        last_tokens = input_ids[:, -1]
        newly_found_eos = (last_tokens == self.eos_token_id) & (
            self.eos_positions == -1
        )
        self.eos_positions[newly_found_eos] = input_ids.shape[1] - 1
        all_done = (self.eos_positions != -1).all()
        if not all_done:
            return False
        tokens_after_eos = input_ids.shape[1] - 1 - self.eos_positions
        return (tokens_after_eos >= self.extra_tokens).all().item()


class SpanVLA(torch.nn.Module):

    def __init__(self, config, inference=False, device="cpu"):
        super().__init__()
        self.device = device
        model = config["model"]
        self.vlm = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model["pretrained_model_path"],
            torch_dtype=torch.bfloat16,
            attn_implementation=model.get("attn_implementation", "sdpa"),
        )
        self.processor = AutoProcessor.from_pretrained(model["pretrained_model_path"])
        self.action_tokenizer = ActionTokenizer(self.processor.tokenizer, model)
        self.vlm.resize_token_embeddings(
            len(self.processor.tokenizer), mean_resizing=False
        )
        self.video_conf = model["video"]
        self.action_start_id = model["tokens"]["action_start_id"]
        self.use_cot = model["use_cot"]
        self.gen_conf = config["inference"]["sample"]
        self.use_bridge = model.get("use_efficient_bridge", False)
        if self.use_bridge:
            cfg = model["efficient_bridge"]
            self.bridge = EfficientBridge(cfg, cfg["action_space"]).to(
                dtype=torch.bfloat16
            )
            self.action_space = self.bridge.action_space
            self.action_start_token = self.action_tokenizer.action_generation_start_id

    def predict(self, input_features):
        inputs = self.get_prompt(input_features)
        proprio = torch.as_tensor(inputs["proprio"]).unsqueeze(0).to(self.device)
        model_inputs = {
            k: v.to(self.device)
            for k, v in inputs.items()
            if isinstance(v, torch.Tensor) and k != "proprio"
        }
        if self.use_bridge:
            xy, extra = self.predict_with_bridge(
                model_inputs, proprio, return_extra=True
            )
            poses = self.add_heading_to_traj(xy[0].float().cpu().numpy()).to(
                self.device
            )
            return (poses, extra["cot_text"][0])
        outputs = self.vlm.generate(
            **model_inputs,
            do_sample=True,
            max_length=self.gen_conf["max_length"],
            temperature=self.gen_conf["temperature"],
            top_k=self.gen_conf["top_k"],
            top_p=self.gen_conf["top_p"],
            eos_token_id=self.get_generation_eos_token_ids(),
        )
        completion = outputs[0, inputs.input_ids.shape[1] :].cpu()
        action_ids = completion[
            (completion >= self.action_start_id)
            & (completion < self.action_start_id + self.action_tokenizer.n_bins)
        ]
        if action_ids.numel() == 0:
            raise RuntimeError("The model generated no action tokens")
        poses = self.action_tokenizer.decode_token_ids_to_trajectory(action_ids)[0, 1:]
        return (poses, self.processor.decode(completion))

    def get_prompt(self, input_features):
        messages, proprio = build_messages(
            input_features, self.video_conf, self.use_cot
        )
        image_inputs, video_inputs = process_vision_info(messages)
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, add_vision_id=True
        )
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        inputs["proprio"] = proprio
        return inputs

    def forward(self, inputs, use_cache=False):
        """Forward pass through the VLM."""
        inputs.pop("gt_trajectory", None)
        inputs.pop("gt_action", None)
        inputs.pop("has_cot", None)
        inputs.pop("proprio", None)
        outputs: CausalLMOutputWithPast = self.vlm(**inputs, use_cache=use_cache)
        return outputs

    @staticmethod
    def add_heading_to_traj(output, static_thresh=0.07):
        trajectory = np.array(output, dtype=float)
        pts_x = [0.0, *trajectory[:, 0].tolist()]
        pts_y = [0.0, *trajectory[:, 1].tolist()]
        n = len(pts_x)
        gt_head_raw = []
        dists = []
        if n >= 2:
            for i in range(1, n):
                dx = pts_x[i] - pts_x[i - 1]
                dy = pts_y[i] - pts_y[i - 1]
                d = np.hypot(dx, dy)
                dists.append(d)
                head = float(np.arctan2(dy, dx + 0.0001))
                gt_head_raw.append(head)
        else:
            gt_head_raw = [0.0] * (n - 1)
            dists = [0.0] * (n - 1)
        is_static = [d < static_thresh for d in dists]
        for i, static in enumerate(is_static):
            if not static:
                continue
            l = i - 1
            while l >= 0 and is_static[l]:
                l -= 1
            r = i + 1
            while r < len(is_static) and is_static[r]:
                r += 1
            if l >= 0:
                fill_head = gt_head_raw[l]
            elif r < len(is_static):
                fill_head = gt_head_raw[r]
            else:
                fill_head = 0.0
            gt_head_raw[i] = fill_head
        headings = np.array(gt_head_raw, dtype=float)
        trajectory_with_heading = np.hstack([trajectory, headings.reshape(-1, 1)])
        return torch.from_numpy(trajectory_with_heading)

    def get_generation_eos_token_ids(self):
        """Stop generation at either tokenizer EOS or the action answer terminator."""
        eos_token_ids = [
            self.processor.tokenizer.eos_token_id,
            self.action_tokenizer.action_generation_end_id,
        ]
        return list(
            dict.fromkeys(
                (token_id for token_id in eos_token_ids if token_id is not None)
            )
        )

    def predict_with_bridge(
        self,
        model_inputs: Dict[str, Any],
        proprio: torch.Tensor | None = None,
        return_extra: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, Dict]:
        """Generate reasoning, then predict a trajectory from the VLM KV cache."""
        assert self.use_bridge, "Bridge must be enabled to use this method"
        device = model_inputs["input_ids"].device
        input_ids = model_inputs["input_ids"]
        input_ids.shape[0]
        generation_config = self.vlm.generation_config
        generation_config.top_p = self.gen_conf["top_p"]
        generation_config.temperature = self.gen_conf["temperature"]
        generation_config.do_sample = True
        generation_config.num_return_sequences = 1
        generation_config.max_new_tokens = self.gen_conf["max_length"]
        generation_config.output_logits = True
        generation_config.return_dict_in_generate = True
        generation_config.top_k = self.gen_conf["top_k"]
        generation_config.pad_token_id = self.processor.tokenizer.pad_token_id
        stopping_criteria = StoppingCriteriaList(
            [StopAfterEOS(eos_token_id=self.action_start_token, extra_tokens=0)]
        )
        logits_processor = LogitsProcessorList(
            [
                ExpertLogitsProcessor(
                    action_token_offset=self.action_start_id,
                    action_vocab_size=self.action_tokenizer.n_bins,
                )
            ]
        )
        vlm_outputs = self.vlm.generate(
            **model_inputs,
            generation_config=generation_config,
            stopping_criteria=stopping_criteria,
            logits_processor=logits_processor,
        )
        kv_cache = vlm_outputs.past_key_values
        b_star = vlm_outputs.sequences.shape[0]
        action_start_mask = vlm_outputs.sequences == self.action_start_token
        has_action_start = action_start_mask.any(dim=1)
        action_start_positions = torch.where(
            has_action_start,
            action_start_mask.int().argmax(dim=1) + 1,
            torch.full((b_star,), vlm_outputs.sequences.shape[1], device=device),
        )
        if hasattr(kv_cache, "get_seq_length"):
            seq_len = kv_cache.get_seq_length()
        elif isinstance(kv_cache, (list, tuple)) and len(kv_cache) > 0:
            seq_len = kv_cache[0][0].shape[2]
        else:
            seq_len = 0
        kv_mask = torch.zeros(b_star, 1, 1, seq_len, device=device)
        for i in range(b_star):
            valid_len = action_start_positions[i].item()
            if valid_len < seq_len:
                kv_mask[i, :, :, valid_len:] = float("-inf")
        bridge_dtype = next(self.bridge.parameters()).dtype
        if proprio is None:
            proprio = torch.zeros(b_star, 3, 3, device=device, dtype=bridge_dtype)
        elif isinstance(proprio, np.ndarray):
            proprio = torch.from_numpy(proprio).to(device=device, dtype=bridge_dtype)
        else:
            proprio = proprio.to(device=device, dtype=bridge_dtype)
        proprio = self.bridge.action_space.normalize_proprio(proprio)
        bridge_result = self.bridge.predict_action(
            kv_cache=kv_cache,
            proprio=proprio,
            gt_action=None,
            phase="inference",
            kv_mask=kv_mask,
        )
        sampled_action = bridge_result["action"]
        pred_xy = self.action_space.action_to_traj(sampled_action)
        if return_extra:
            generated_text = self.processor.batch_decode(
                vlm_outputs.sequences[:, input_ids.shape[1] :], skip_special_tokens=True
            )
            extra = {"cot_text": generated_text, "vlm_sequences": vlm_outputs.sequences}
            return (pred_xy, extra)
        return pred_xy


class SFTSpanVLA(pl.LightningModule):

    def __init__(self, config):
        super().__init__()
        self.cfg = config
        self.save_hyperparameters()
        self.autovla = SpanVLA(config)
        self.train_bridge_only = config["model"].get("train_bridge_only", False)
        self.bridge_loss_weight = config["training"].get("bridge_loss_weight", 1.0)
        self.ignore_index = config["model"]["tokens"]["ignore_index"]
        self._train_vision_backbone = config["model"]["train_vision_backbone"]
        self._train_llm_backbone = config["model"]["train_lm_backbone"]
        if self.train_bridge_only:
            self.autovla.vlm.requires_grad_(False)
        elif not self._train_vision_backbone:
            self.autovla.vlm.visual.requires_grad_(False)

    def training_step(self, batch):
        return self._step(batch, "train")

    def validation_step(self, batch):
        return self._step(batch, "val")

    def _step(self, batch, prefix):
        inputs = {k: v for k, v in batch.items() if k != "labels"}
        labels = batch["labels"]
        size = labels.shape[0]
        if self.train_bridge_only:
            bridge_inputs = self._prepare_bridge_inputs(
                labels, inputs, batch["proprio"]
            )
            loss = (
                self._compute_bridge_loss(
                    batch["gt_trajectory"],
                    labels,
                    inputs,
                    batch["proprio"],
                    bridge_inputs,
                )
                * self.bridge_loss_weight
            )
            if prefix == "val":
                ade, fde = self._compute_bridge_ade_fde(
                    batch["gt_trajectory"],
                    labels,
                    inputs,
                    batch["proprio"],
                    bridge_inputs,
                )
                self.log("val_ade", ade, batch_size=size, sync_dist=True, prog_bar=True)
                self.log("val_fde", fde, batch_size=size, sync_dist=True)
        else:
            output = self.autovla(inputs)
            logits = output.logits[..., :-1, :].contiguous()
            targets = labels[..., 1:].contiguous()
            loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                targets.reshape(-1),
                ignore_index=self.ignore_index,
            )
            if prefix == "train" and batch["has_cot"][0]:
                action_mask = (targets >= self.autovla.action_start_id) & (
                    targets
                    < self.autovla.action_start_id
                    + self.autovla.action_tokenizer.n_bins
                )
                action_losses = F.cross_entropy(
                    logits.transpose(1, 2),
                    targets,
                    reduction="none",
                    ignore_index=self.ignore_index,
                )
                loss = (
                    loss * 5 + action_losses[action_mask].mean()
                    if action_mask.any()
                    else loss * 5
                )
        self.log(f"{prefix}_loss", loss, batch_size=size, sync_dist=True, prog_bar=True)
        return loss

    def _compute_bridge_loss(
        self, gt_trajectory, labels, forward_batch, proprio=None, bridge_inputs=None
    ):
        if bridge_inputs is None:
            bridge_inputs = self._prepare_bridge_inputs(labels, forward_batch, proprio)
        bridge = self.autovla.bridge
        target = bridge.action_space.traj_to_action(gt_trajectory).to(
            next(bridge.parameters()).dtype
        )
        result = bridge.predict_action(
            kv_cache=bridge_inputs["kv_cache"],
            proprio=bridge_inputs["proprio"],
            kv_mask=bridge_inputs["kv_mask"],
            gt_action=target,
            phase="training",
        )
        return result["loss"]

    def _prepare_bridge_inputs(
        self,
        labels: torch.Tensor,
        forward_batch: dict,
        proprio: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | Any]:
        """Build bridge inputs shared by bridge loss and bridge trajectory metrics."""
        device = labels.device
        B = labels.shape[0]
        gen_start_mask = labels == self.autovla.action_start_token
        has_gen_start = gen_start_mask.any(dim=1)
        gen_start_pos = torch.where(
            has_gen_start,
            gen_start_mask.int().argmax(dim=1),
            torch.full((B,), labels.shape[1] - 1, device=device),
        )
        if not has_gen_start.all():
            print(
                f"[Bridge] Warning: {(~has_gen_start).sum().item()} samples missing <answer> token"
            )
        truncate_length = (gen_start_pos + 1).max().item()
        action_start_positions = gen_start_pos + 1
        truncated_batch = {
            "input_ids": forward_batch["input_ids"][:, :truncate_length],
            "attention_mask": forward_batch["attention_mask"][:, :truncate_length],
        }
        for vk in (
            "pixel_values",
            "image_grid_thw",
            "pixel_values_videos",
            "video_grid_thw",
        ):
            if vk in forward_batch:
                truncated_batch[vk] = forward_batch[vk]
        vlm_model = self.autovla.vlm.model
        gc_was_enabled = getattr(vlm_model, "gradient_checkpointing", False)
        if gc_was_enabled:
            vlm_model.gradient_checkpointing_disable()
        try:
            with torch.no_grad():
                cache_output = self.autovla.vlm(**truncated_batch, use_cache=True)
            kv_cache = cache_output.past_key_values
        finally:
            if gc_was_enabled:
                vlm_model.gradient_checkpointing_enable()
        getattr(self.autovla.vlm.model, "rope_deltas", None)
        S = truncate_length
        kv_mask = torch.zeros(B, 1, 1, S, device=device)
        for i in range(B):
            valid_len = action_start_positions[i].item()
            if valid_len < S:
                kv_mask[i, :, :, valid_len:] = float("-inf")
        bridge_dtype = next(self.autovla.bridge.parameters()).dtype
        if proprio is None:
            proprio = torch.zeros(B, 3, 3, device=device, dtype=bridge_dtype)
        else:
            proprio = proprio.to(dtype=bridge_dtype)
        proprio = self.autovla.bridge.action_space.normalize_proprio(proprio)
        return {"kv_cache": kv_cache, "proprio": proprio, "kv_mask": kv_mask}

    @torch.no_grad()
    def _compute_bridge_ade_fde(
        self,
        gt_trajectory: torch.Tensor,
        labels: torch.Tensor,
        forward_batch: dict,
        proprio: torch.Tensor | None = None,
        bridge_inputs: dict[str, torch.Tensor | Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict bridge trajectory and compute batch-mean ADE/FDE in XY space."""
        if bridge_inputs is None:
            bridge_inputs = self._prepare_bridge_inputs(
                labels=labels, forward_batch=forward_batch, proprio=proprio
            )
        bridge_result = self.autovla.bridge.predict_action(
            kv_cache=bridge_inputs["kv_cache"],
            proprio=bridge_inputs["proprio"],
            gt_action=None,
            phase="inference",
            kv_mask=bridge_inputs["kv_mask"],
        )
        pred_action = bridge_result["action"]
        pred_xy = self.autovla.bridge.action_space.action_to_traj(pred_action)
        gt_xy = gt_trajectory[..., :2]
        horizon = min(pred_xy.shape[1], gt_xy.shape[1])
        if horizon == 0:
            zero = torch.zeros(
                1, device=gt_trajectory.device, dtype=gt_trajectory.dtype
            ).squeeze()
            return (zero, zero)
        pred_xy = pred_xy[:, :horizon]
        gt_xy = gt_xy[:, :horizon]
        point_errors = torch.norm(pred_xy - gt_xy, dim=-1)
        ade = point_errors.mean()
        fde = point_errors[:, -1].mean()
        return (ade, fde)

    def on_train_start(self):
        fixed = 0
        for opt in self.trainer.optimizers:
            for group in opt.param_groups:
                for p in group["params"]:
                    state = opt.state.get(p)
                    if not state:
                        continue
                    for k, v in state.items():
                        if (
                            k != "step"
                            and torch.is_tensor(v)
                            and (v.numel() == p.numel())
                            and (v.shape != p.shape)
                        ):
                            state[k] = v.reshape(p.shape)
                            fixed += 1
        if fixed and self.global_rank == 0:
            print(
                f"[resume] reshaped {fixed} restored optimizer state tensors to the sharded parameter view shapes"
            )

    def configure_optimizers(self):
        base_lr = float(self.cfg["training"]["learning_rate"])
        bridge_lr_scale = self.cfg["training"].get("bridge_lr_scale", 3.0)
        gate_lr_scale = self.cfg["training"].get("gate_lr_scale", 10.0)
        if self.train_bridge_only:
            for param in self.autovla.vlm.parameters():
                param.requires_grad = False
            gate_params = []
            other_bridge_params = []
            for name, param in self.autovla.bridge.named_parameters():
                if not param.requires_grad:
                    continue
                if "gate" in name:
                    gate_params.append(param)
                else:
                    other_bridge_params.append(param)
            assert (
                len(other_bridge_params) + len(gate_params) > 0
            ), "No bridge parameters to update"
            param_groups = [
                {"params": other_bridge_params, "lr": base_lr * bridge_lr_scale}
            ]
            if gate_params:
                param_groups.append(
                    {
                        "params": gate_params,
                        "lr": base_lr * bridge_lr_scale * gate_lr_scale,
                    }
                )
        else:
            if not self._train_vision_backbone:
                for param in self.autovla.vlm.visual.parameters():
                    param.requires_grad = False
            if not self._train_llm_backbone:
                for param in self.autovla.vlm.model.parameters():
                    param.requires_grad = False
            vlm_params_to_update = [
                p for p in self.autovla.vlm.parameters() if p.requires_grad
            ]
            bridge_params_to_update = []
            if self.autovla.use_bridge:
                bridge_params_to_update = [
                    p for p in self.autovla.bridge.parameters() if p.requires_grad
                ]
            all_params_to_update = vlm_params_to_update + bridge_params_to_update
            assert len(all_params_to_update) > 0, "No parameters to update"
            param_groups = [{"params": vlm_params_to_update, "lr": base_lr}]
            if bridge_params_to_update:
                param_groups.append(
                    {"params": bridge_params_to_update, "lr": base_lr * bridge_lr_scale}
                )
        optimizer = torch.optim.AdamW(
            param_groups,
            lr=base_lr,
            weight_decay=self.cfg["training"].get("weight_decay", 0.0),
        )
        lr_warmpup_step = self.cfg["training"]["lr_warmup_step"]
        lr_step_freq = self.cfg["training"]["lr_step_frequency"]
        lr_step_gamma = self.cfg["training"]["lr_step_gamma"]

        def lr_update(step, warmup_step, step_size, gamma):
            if step < warmup_step:
                lr_scale = 1 - (warmup_step - step) / warmup_step * 0.95
            else:
                n = (step - warmup_step) // step_size
                lr_scale = gamma**n
            if lr_scale < 0.01:
                lr_scale = 0.01
            elif lr_scale > 1:
                lr_scale = 1
            return lr_scale

        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=lambda step: lr_update(
                step, lr_warmpup_step, lr_step_freq, lr_step_gamma
            ),
        )
        return ([optimizer], [{"scheduler": scheduler, "interval": "step"}])


class _VisionShare:
    """Run the frozen vision tower once on the prompt's images; inside the block the tower returns the"""

    def __init__(self, vlm, pixel_values_videos, video_grid_thw):
        self.vis = _find_visual(vlm)
        self.pv = pixel_values_videos
        self.grid = video_grid_thw
        self.orig = None

    def __enter__(self):
        if self.vis is not None and self.pv is not None and (self.grid is not None):
            with torch.no_grad():
                cached = self.vis(self.pv, grid_thw=self.grid)
            base_rows = self.grid.shape[0]
            self.orig = self.vis.forward

            def patched(pixel_values, grid_thw=None, **kw):
                if (
                    grid_thw is None
                    or base_rows == 0
                    or grid_thw.shape[0] % base_rows != 0
                ):
                    return self.orig(pixel_values, grid_thw=grid_thw, **kw)
                return cached.repeat(grid_thw.shape[0] // base_rows, 1)

            self.vis.forward = patched
        return self

    def __exit__(self, *a):
        if self.orig is not None:
            self.vis.forward = self.orig


class GRPOSpanVLA(pl.LightningModule):

    def __init__(self, config):
        from nuplan.planning.simulation.trajectory.trajectory_sampling import (
            TrajectorySampling,
        )

        from dataset_utils.rft_dataset import training_sources
        from models.utils.alignment import ActionReasoningAlignment
        from models.utils.score import PDM_Reward

        super().__init__()
        self.cfg = config
        self.use_cot = config["model"]["use_cot"]
        self.save_hyperparameters()
        self.trajectory_sampling = TrajectorySampling(
            num_poses=config["model"]["trajectory"]["num_poses"],
            interval_length=config["model"]["trajectory"]["interval_length"],
        )
        self.action_start_id = config["model"]["tokens"]["action_start_id"]
        self.assistant_id = torch.tensor(config["model"]["tokens"]["assistant_id"])
        self.autovla = SpanVLA(config)
        self.reference_model = SpanVLA(config)
        load_policy(
            self.reference_model,
            config["model"]["sft_model_path"],
            config["model"].get("lora"),
        )
        self.reference_model.eval().requires_grad_(False)
        self._train_vision_backbone = config["model"]["train_vision_backbone"]
        self._train_llm_backbone = config["model"]["train_lm_backbone"]
        self._sample_generation_temperature = config["training"]["sample"]
        sources = training_sources(config["data"]["train"])
        self.train_critics = {
            name: PDM_Reward(
                Path(source["metric_cache_path"]),
                metric_cache_memo_size=config["rl"]["reward"].get("metric_cache_memo", 1),
                reward_config=config["rl"]["reward"],
            )
            for name, source in sources.items()
        }
        alignment = config["rl"].get("alignment", {})
        self.alignment = (
            ActionReasoningAlignment(alignment) if alignment.get("use", False) else None
        )
        self.window_size = config["rl"]["reward"].get("sliding_window_size", 100)
        self.register_buffer("training_reward_buffer", torch.zeros(self.window_size))
        self.register_buffer("sliding_idx", torch.zeros(1, dtype=torch.long))
        self.register_buffer("window_count", torch.zeros(1, dtype=torch.long))

    def get_per_token_logps(
        self, model, input_ids, attention_mask, pixel_values_videos, video_grid_thw
    ):
        logits = model(
            input_ids,
            attention_mask=attention_mask,
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=video_grid_thw,
        ).logits[:, :-1]
        return (
            logits.log_softmax(-1).gather(2, input_ids[:, 1:].unsqueeze(-1)).squeeze(-1)
        )

    def training_step(self, batch):
        scenes = (
            batch["scenes"]
            if isinstance(batch, dict) and "scenes" in batch
            else [batch]
        )
        losses = [self._train_one_scene(scene) for scene in scenes]
        return torch.stack(losses).mean()

    def _train_one_scene(self, batch):
        if batch.get("skip_sample", False):
            return torch.tensor(
                0.0, device=next(self.parameters()).device, requires_grad=True
            )
        device = next(self.parameters()).device
        num_generations = self.cfg["rl"].get("num_generations", 1)
        num_rounds = self.cfg["rl"].get("num_sampling_rounds", 1)
        reward_scale = self.cfg["rl"]["reward"].get("scale", 1.0)
        clip = self.cfg["rl"].get("clip", {})
        max_resample = self.cfg["rl"].get("max_resample_attempts", 3)
        if min(max_resample, num_generations, num_rounds) < 1:
            raise ValueError("Rollout counts must be positive")
        self.autovla.eval()
        self.reference_model.eval()
        _vs_ctx = contextlib.nullcontext()
        if self.cfg["rl"].get("vision_share", False):
            _vs_inp = self.autovla.get_prompt(batch["input_features"])
            if _vs_inp is not None:
                _vs_mi = {
                    k: v.to(device)
                    for k, v in _vs_inp.items()
                    if isinstance(v, torch.Tensor)
                }
                _vs_ctx = _VisionShare(
                    self.autovla.vlm,
                    _vs_mi.get("pixel_values_videos"),
                    _vs_mi.get("video_grid_thw"),
                )
        with torch.no_grad(), _vs_ctx:
            for resample_idx in range(max_resample):
                samples = []
                local_rewards = []
                driving_rewards = []
                n_total = num_rounds * num_generations
                gen_samples = self.generate_samples_batched(
                    batch,
                    model=self.autovla,
                    device=device,
                    n=n_total,
                    resample_idx=resample_idx,
                )
                if gen_samples is None:
                    gen_samples = [None] * n_total
                for sample in gen_samples:
                    if sample is None:
                        continue
                    reward, driving, skip = self.reward_function(sample)
                    if skip:
                        continue
                    samples.append(sample)
                    local_rewards.append(reward.float())
                    driving_rewards.append(driving)

                # Gather rewards and validity masks across ranks.
                rows = torch.zeros(n_total, 3, device=device, dtype=torch.float32)
                count = len(samples)
                if count:
                    rows[:count, 0] = torch.stack(local_rewards)
                    rows[:count, 1] = torch.tensor(driving_rewards, device=device)
                    rows[:count, 2] = 1
                group = self.all_gather(rows).reshape(-1, n_total, 3)
                if not group[:, :, 2].any(dim=1).all():
                    if resample_idx + 1 == max_resample:
                        raise RuntimeError(f"No valid rollouts on a rank for {batch['token']}")
                    continue
                group = group[group[:, :, 2].bool()]
                totals, driving = group[:, 0], group[:, 1]
                if not (driving == 0).all():
                    break
            self.log(
                "group/resample_attempts",
                float(resample_idx + 1),
                sync_dist=False,
                on_step=True,
                on_epoch=False,
            )
            baseline, anchored = group_baseline(totals, driving, self.cfg["rl"])
            self.log("group/virtual_anchor_active", float(anchored), sync_dist=False)
            advantages = torch.stack(local_rewards).sub(baseline).mul(reward_scale)
            grouped_rewards = totals * reward_scale
            grp_std_raw = grouped_rewards.std(unbiased=False)
            self.log(
                "group/reward_std",
                grp_std_raw,
                sync_dist=False,
                on_step=True,
                on_epoch=False,
            )
            self.log(
                "group/reward_max",
                grouped_rewards.max(),
                sync_dist=False,
                on_step=True,
                on_epoch=False,
            )
            self.log(
                "group/reward_min",
                grouped_rewards.min(),
                sync_dist=False,
                on_step=True,
                on_epoch=False,
            )
            self.log(
                "group/zero_count",
                (grouped_rewards == 0).sum().float(),
                sync_dist=False,
                on_step=True,
                on_epoch=False,
            )
        if not self.cfg["rl"].get("empty_cache_each_generate", True):
            torch.cuda.empty_cache()
        old_logps = None
        if clip.get("type") == "asy":
            # Snapshot the rollout policy in eval mode before enabling LoRA dropout.
            with torch.no_grad():
                old_logps, _ = self._batched_per_token_logps(self.autovla.vlm, samples)
        self.autovla.train()
        kl_beta = self.cfg["rl"].get("kl_beta", 0.0)
        logps, mask = self._batched_per_token_logps(self.autovla.vlm, samples)
        with torch.no_grad():
            ref, _ = self._batched_per_token_logps(self.reference_model.vlm, samples)
        surrogate = policy_surrogate(logps, advantages[:, None], clip, old_logps)
        delta = ref - logps
        kl = kl_beta * (torch.exp(delta) - delta - 1)
        lengths = mask.sum(dim=1).clamp_min(1)
        total_loss = (((kl - surrogate) * mask).sum(dim=1) / lengths).mean()
        self.log("loss", total_loss, sync_dist=True, prog_bar=True)
        self.log("kl_divergence", ((kl * mask).sum(1) / lengths).mean(), sync_dist=True)
        self.log("group/advantage", advantages.mean(), sync_dist=True)
        self.training_buffer_record(grouped_rewards.mean())
        return total_loss

    def training_buffer_record(self, step_reward):
        idx = self.sliding_idx.item()
        self.training_reward_buffer[idx] = step_reward
        new_idx = (idx + 1) % self.window_size
        self.sliding_idx.fill_(new_idx)
        new_count = min(self.window_count.item() + 1, self.window_size)
        self.window_count.fill_(new_count)
        if new_count >= self.window_size:
            sliding_avg = self.training_reward_buffer.mean()
            self.log("avg_train_reward", sliding_avg, sync_dist=False, prog_bar=True)

    def reward_function(self, sample):
        """Keep the driving score separate from behavior and reasoning terms."""
        device = next(self.parameters()).device
        label = sample["label"]
        critic = self.train_critics[sample["source"]]
        reward_val, driving, in_cache = critic.rl_pdm_score(
            sample["trajectory"], sample["token"], label
        )
        if not in_cache:
            return None, None, True
        reward = torch.tensor(reward_val, device=device, dtype=torch.float32)
        self.log(f"reward_{label}", reward, sync_dist=False, on_step=True, on_epoch=False)
        if self.use_cot:
            cot_conf = self.cfg["rl"]["cot_penalty"]
            cot_penalty_coef = cot_conf["coef"]
            center = cot_conf["center"]
            cot_penalty_weight = cot_conf["weight"]
            cot_penalties = torch.stack(
                [
                    (
                        torch.sigmoid(
                            torch.tensor(
                                (len(text) - center) * cot_penalty_coef,
                                device=device,
                                dtype=reward.dtype,
                            )
                        )
                        if "challenging scenario" in text.lower()
                        else torch.tensor(0.0, device=device, dtype=reward.dtype)
                    )
                    for text in sample["completion_texts"]
                ]
            )
            if self.alignment is not None:
                checks = [
                    self.alignment.check(
                        text,
                        sample["trajectory_raw"],
                        self.trajectory_sampling.interval_length,
                    )
                    for text in sample["completion_texts"]
                ]
                mismatch = torch.tensor(
                    [aligned is False for aligned, _, _ in checks], device=device
                )
                cot_penalties = torch.where(
                    mismatch,
                    torch.full_like(cot_penalties, self.alignment.penalty),
                    cot_penalties,
                )
                checked = float(
                    np.mean([aligned is not None for aligned, _, _ in checks])
                )
                self.log(
                    "align/checked",
                    checked,
                    sync_dist=False,
                    on_step=True,
                    on_epoch=False,
                )
                self.log(
                    "align/mismatch",
                    mismatch.float().mean(),
                    sync_dist=False,
                    on_step=True,
                    on_epoch=False,
                )
            reward = reward - cot_penalty_weight * cot_penalties.mean()
        else:
            cot_penalties = torch.tensor(0.0, device=device, dtype=reward.dtype)
        self.log(
            "train_reward",
            reward,
            sync_dist=False,
            prog_bar=True,
            on_step=True,
            on_epoch=False,
        )
        self.log(
            "cot_penalty",
            cot_penalties.mean(),
            sync_dist=False,
            prog_bar=True,
            on_step=True,
            on_epoch=False,
        )
        return reward, driving, False

    def _stack_padded(self, samples, pad_id):
        """Right-pad a group of same-prompt samples to a [g, L_max] batch. Returns stacked tensors +"""
        Lmax = max((s["input_ids"].size(1) for s in samples))
        Lcmax = max((s["completion_mask"].size(1) for s in samples))
        ids, attn, cm, pv, grid = ([], [], [], [], [])
        for s in samples:
            L = s["input_ids"].size(1)
            ids.append(F.pad(s["input_ids"], (0, Lmax - L), value=pad_id))
            attn.append(F.pad(s["attention_mask"], (0, Lmax - L), value=0))
            Lc = s["completion_mask"].size(1)
            cm.append(F.pad(s["completion_mask"], (0, Lcmax - Lc), value=0))
            pv.append(s["pixel_values_videos"])
            grid.append(s["video_grid_thw"])
        return {
            "input_ids": torch.cat(ids, dim=0),
            "attention_mask": torch.cat(attn, dim=0),
            "completion_mask": torch.cat(cm, dim=0),
            "pixel_values_videos": torch.cat(pv, dim=0),
            "video_grid_thw": torch.cat(grid, dim=0),
            "prompt_length": samples[0]["prompt_length"],
        }

    def _batched_per_token_logps(self, vlm, samples):
        """One batched forward over the padded group with vision-share. Returns (logps[g, Lc_max],"""
        pad_id = self.autovla.processor.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self.autovla.processor.tokenizer.eos_token_id
        st = self._stack_padded(samples, pad_id)
        with _VisionShare(vlm, st["pixel_values_videos"], st["video_grid_thw"]):
            logps = self.get_per_token_logps(
                vlm,
                st["input_ids"],
                st["attention_mask"],
                st["pixel_values_videos"],
                st["video_grid_thw"],
            )
        logps = logps[:, st["prompt_length"] - 1 :]
        cm = st["completion_mask"][:, : logps.size(1)]
        return (logps, cm)

    def generate_samples_batched(self, data, model, device, n, resample_idx=0):
        from navsim.common.dataclasses import Trajectory

        "Generate n rollouts for one scene with one generate() call (num_return_sequences)."
        inputs = model.get_prompt(data["input_features"])
        if inputs is None:
            return None
        model_inputs = {
            k: v.to(device) for k, v in inputs.items() if isinstance(v, torch.Tensor)
        }
        device_id = int(str(device).split(":")[-1])
        torch.manual_seed(
            self.global_step * 100000 + resample_idx * 10000 + device_id * 100
        )
        eos_token_ids = model.get_generation_eos_token_ids()
        pad_token_id = model.processor.tokenizer.pad_token_id
        if pad_token_id is None:
            pad_token_id = model.processor.tokenizer.eos_token_id
        gc_base = (
            model.vlm.get_base_model()
            if hasattr(model.vlm, "get_base_model")
            else model.vlm
        )
        gc_was_enabled = getattr(gc_base, "is_gradient_checkpointing", False)
        gen_batch_size = int(self.cfg["rl"].get("gen_batch_size", n) or n)
        prompt_length = inputs.input_ids.size(1)
        prompt_mask = model_inputs["attention_mask"]
        action_end_id = self.action_start_id + self.autovla.action_tokenizer.n_bins
        num_poses = self.trajectory_sampling.num_poses
        eos_token_ids_t = torch.tensor(eos_token_ids, device=device)
        samples = []
        with torch.no_grad():
            if gc_was_enabled:
                gc_base.gradient_checkpointing_disable()
            try:
                remaining = n
                while remaining > 0:
                    cur = min(gen_batch_size, remaining)
                    prompt_completion_ids = model.vlm.generate(
                        **model_inputs,
                        do_sample=True,
                        num_return_sequences=cur,
                        max_length=self._sample_generation_temperature["max_length"],
                        temperature=self._sample_generation_temperature["temperature"],
                        top_k=self._sample_generation_temperature["top_k"],
                        top_p=self._sample_generation_temperature["top_p"],
                        eos_token_id=eos_token_ids,
                        pad_token_id=pad_token_id,
                    )
                    completion_ids = prompt_completion_ids[:, prompt_length:]
                    completion_texts = model.processor.batch_decode(completion_ids)
                    is_eos = (
                        completion_ids.unsqueeze(-1)
                        == eos_token_ids_t.to(completion_ids.dtype)
                    ).any(dim=-1)
                    eos_idx = torch.full(
                        (is_eos.size(0),),
                        is_eos.size(1),
                        dtype=torch.long,
                        device=device,
                    )
                    has_eos = is_eos.any(dim=1)
                    eos_idx[has_eos] = is_eos.int().argmax(dim=1)[has_eos]
                    seq_idx = torch.arange(is_eos.size(1), device=device).expand(
                        is_eos.size(0), -1
                    )
                    completion_mask = (seq_idx <= eos_idx.unsqueeze(1)).int()
                    cur_prompt_mask = prompt_mask.expand(completion_ids.size(0), -1)
                    attention_mask = torch.cat(
                        [cur_prompt_mask, completion_mask], dim=1
                    )
                    for i in range(completion_ids.size(0)):
                        row = completion_ids[i]
                        a_mask = (row >= self.action_start_id) & (row < action_end_id)
                        a_tokens = row[a_mask]
                        if len(a_tokens) > num_poses:
                            a_tokens = a_tokens[:num_poses]
                        elif len(a_tokens) < num_poses:
                            a_tokens = torch.cat(
                                [
                                    a_tokens,
                                    torch.zeros(num_poses - len(a_tokens)).to(device),
                                ]
                            ).long()
                        trajectory_raw = self.autovla.action_tokenizer.decode_token_ids_to_trajectory(
                            a_tokens.cpu()
                        )[
                            0, 1:
                        ]
                        samples.append(
                            {
                                "trajectory": Trajectory(
                                    trajectory_raw.cpu().numpy(),
                                    self.trajectory_sampling,
                                ),
                                "trajectory_raw": trajectory_raw,
                                "token": data["token"],
                                "label": data["label"],
                                "source": data["source"],
                                "completion_texts": [completion_texts[i]],
                                "prompt_length": prompt_length,
                                "input_ids": prompt_completion_ids[i : i + 1],
                                "completion_ids": completion_ids[i : i + 1],
                                "attention_mask": attention_mask[i : i + 1],
                                "completion_mask": completion_mask[i : i + 1],
                                "pixel_values_videos": model_inputs[
                                    "pixel_values_videos"
                                ],
                                "video_grid_thw": model_inputs["video_grid_thw"],
                            }
                        )
                    remaining -= cur
            finally:
                if gc_was_enabled:
                    gc_base.gradient_checkpointing_enable(
                        gradient_checkpointing_kwargs={"use_reentrant": False}
                    )
        if self.cfg["rl"].get("empty_cache_each_generate", True):
            torch.cuda.empty_cache()
        return samples

    def configure_optimizers(self):
        if not self._train_vision_backbone:
            for param in self.autovla.vlm.visual.parameters():
                param.requires_grad = False
        if not self._train_llm_backbone:
            for param in self.autovla.vlm.model.parameters():
                param.requires_grad = False
        params_to_update = []
        for param in self.autovla.vlm.parameters():
            if param.requires_grad == True:
                params_to_update.append(param)
        assert len(params_to_update) > 0, "No parameters to update"
        lr = float(self.cfg["training"]["learning_rate"])
        wd = float(self.cfg["training"].get("weight_decay", 0.0))
        optimizer = torch.optim.AdamW(params_to_update, lr=lr, weight_decay=wd)
        return optimizer

    def configure_gradient_clipping(
        self, optimizer, gradient_clip_val, gradient_clip_algorithm
    ):
        params_with_grad = [p for p in self.parameters() if p.grad is not None]
        if params_with_grad:
            torch.nn.utils.clip_grad_norm_(params_with_grad, max_norm=gradient_clip_val)

    def on_save_checkpoint(self, checkpoint: dict):
        sd = checkpoint.get("state_dict", {})
        for k in list(sd):
            if k.startswith("reference_model."):
                sd.pop(k)


def _find_visual(vlm_model):
    """Locate the Qwen2.5-VL vision tower through a PEFT/LoRA wrapper."""
    for name, mod in vlm_model.named_modules():
        if name.endswith("visual") or mod.__class__.__name__.startswith(
            "Qwen2_5_VisionTransformer"
        ):
            return mod
    return None
