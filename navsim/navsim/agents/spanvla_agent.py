from __future__ import annotations

import math
from typing import Optional

import torch
from omegaconf import DictConfig
from torch import Tensor
from torch.distributions import Categorical


@torch.no_grad()
def cal_polygon_contour(pos: Tensor, head: Tensor, width_length: Tensor) -> Tensor:
    x, y = (pos[..., 0], pos[..., 1])
    width, length = (width_length[..., 0], width_length[..., 1])
    half_cos = 0.5 * head.cos()
    half_sin = 0.5 * head.sin()
    length_cos = length * half_cos
    length_sin = length * half_sin
    width_cos = width * half_cos
    width_sin = width * half_sin
    left_front_x = x + length_cos - width_sin
    left_front_y = y + length_sin + width_cos
    left_front = torch.stack((left_front_x, left_front_y), dim=-1)
    right_front_x = x + length_cos + width_sin
    right_front_y = y + length_sin - width_cos
    right_front = torch.stack((right_front_x, right_front_y), dim=-1)
    right_back_x = x - length_cos + width_sin
    right_back_y = y - length_sin - width_cos
    right_back = torch.stack((right_back_x, right_back_y), dim=-1)
    left_back_x = x - length_cos - width_sin
    left_back_y = y - length_sin + width_cos
    left_back = torch.stack((left_back_x, left_back_y), dim=-1)
    polygon_contour = torch.stack(
        (left_front, right_front, right_back, left_back), dim=-2
    )
    return polygon_contour


def transform_to_global(
    pos_local: Tensor, head_local: Optional[Tensor], pos_now: Tensor, head_now: Tensor
) -> tuple[Tensor, Optional[Tensor]]:
    cos, sin = (head_now.cos(), head_now.sin())
    rot_mat = torch.zeros((head_now.shape[0], 2, 2), device=head_now.device)
    rot_mat[:, 0, 0] = cos
    rot_mat[:, 0, 1] = sin
    rot_mat[:, 1, 0] = -sin
    rot_mat[:, 1, 1] = cos
    pos_global = torch.bmm(pos_local, rot_mat)
    pos_global = pos_global + pos_now.unsqueeze(1)
    if head_local is None:
        head_global = None
    else:
        head_global = head_local + head_now.unsqueeze(1)
    return (pos_global, head_global)


def wrap_angle(
    angle: torch.Tensor, min_val: float = -math.pi, max_val: float = math.pi
) -> torch.Tensor:
    return min_val + (angle + max_val) % (max_val - min_val)


import pickle
import random
from typing import Dict, List, Tuple

import numpy as np
import torch
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

from dataset_utils.pos_neg_rec_label import sample_label
from models.spanvla import SpanVLA
from models.utils import load_config
from navsim.agents.abstract_agent import AbstractAgent
from navsim.common.dataclasses import SensorConfig, Trajectory
from navsim.planning.training.abstract_feature_target_builder import (
    AbstractFeatureBuilder,
    AbstractTargetBuilder,
)


class TokenProcessor(torch.nn.Module):

    def __init__(self, agent_token_file: str, agent_token_sampling: DictConfig) -> None:
        super(TokenProcessor, self).__init__()
        self.agent_token_sampling = agent_token_sampling
        self.init_agent_token(agent_token_file)
        self.n_token_agent = self.agent_token_all_veh.shape[0]

    def __call__(self, data: torch.Tensor) -> Tuple[Dict[str, Tensor]]:
        tokenized_agent = self.tokenize_agent(data)
        return tokenized_agent

    def init_agent_token(self, agent_token_path: str) -> None:
        agent_token_data = pickle.load(open(agent_token_path, "rb"))
        for k, v in agent_token_data["token_all"].items():
            v = torch.tensor(v, dtype=torch.float32)
            self.register_buffer(f"agent_token_all_{k}", v, persistent=False)

    def tokenize_agent(self, data: torch.Tensor) -> Dict[str, Tensor]:
        """Args: data["agent"]: Dict"""
        agent_shape, token_traj_all, token_traj = self._get_agent_shape_and_token_traj()
        tokenized_agent = {"gt_pos_raw": data[:, :2], "gt_head_raw": data[:, -1]}
        heading = data[None, :, -1]
        pos = data[None, :, :2]
        token_dict = self._match_agent_token(
            pos=pos, heading=heading, agent_shape=agent_shape, token_traj=token_traj
        )
        tokenized_agent.update(token_dict)
        return tokenized_agent

    def _match_agent_token(
        self, pos: Tensor, heading: Tensor, agent_shape: Tensor, token_traj: Tensor
    ) -> Dict[str, Tensor]:
        """n_step_token=n_step//5"""
        num_k = self.agent_token_sampling.num_k if self.training else 1
        n_step = pos.shape[1]
        prev_pos, prev_head = (torch.tensor([[0, 0]]), torch.tensor([0]))
        prev_pos_sample, prev_head_sample = (torch.tensor([[0, 0]]), torch.tensor([0]))
        out_dict = {
            "gt_idx": [],
            "gt_pos": [],
            "gt_heading": [],
            "sampled_idx": [],
            "sampled_pos": [],
            "sampled_heading": [],
        }
        for i in range(n_step):
            gt_contour = cal_polygon_contour(pos[:, i], heading[:, i], agent_shape)
            gt_contour = gt_contour.unsqueeze(1)
            token_world_gt = transform_to_global(
                pos_local=token_traj.flatten(1, 2),
                head_local=None,
                pos_now=prev_pos,
                head_now=prev_head,
            )[0].view(*token_traj.shape)
            token_idx_gt = torch.argmin(
                torch.norm(token_world_gt - gt_contour, dim=-1).sum(-1), dim=-1
            )
            token_contour_gt = token_world_gt[0, token_idx_gt]
            prev_head = heading[:, i].clone()
            dxy = token_contour_gt[:, 0] - token_contour_gt[:, 3]
            prev_head = torch.arctan2(dxy[:, 1], dxy[:, 0])
            prev_pos = pos[:, i].clone()
            prev_pos = token_contour_gt.mean(1)
            out_dict["gt_idx"].append(token_idx_gt)
            out_dict["gt_pos"].append(prev_pos)
            out_dict["gt_heading"].append(prev_head)
            if num_k == 1:
                out_dict["sampled_idx"].append(out_dict["gt_idx"][-1])
                out_dict["sampled_pos"].append(out_dict["gt_pos"][-1])
                out_dict["sampled_heading"].append(out_dict["gt_heading"][-1])
            else:
                token_world_sample = transform_to_global(
                    pos_local=token_traj.flatten(1, 2),
                    head_local=None,
                    pos_now=prev_pos_sample,
                    head_now=prev_head_sample,
                )[0].view(*token_traj.shape)
                dist = torch.norm(token_world_sample - gt_contour, dim=-1).mean(-1)
                topk_dists, topk_indices = torch.topk(
                    dist, num_k, dim=-1, largest=False, sorted=False
                )
                topk_logits = -1.0 * topk_dists / self.agent_token_sampling.temp
                _samples = Categorical(logits=topk_logits).sample()
                token_idx_sample = topk_indices[0, _samples]
                token_contour_sample = token_world_sample[0, token_idx_sample]
                prev_head_sample = heading[:, i].clone()
                dxy = token_contour_sample[:, 0] - token_contour_sample[:, 3]
                prev_head_sample = torch.arctan2(dxy[:, 1], dxy[:, 0])
                prev_pos_sample = pos[:, i].clone()
                prev_pos_sample = token_contour_sample.mean(1)
                out_dict["sampled_idx"].append(token_idx_sample)
                out_dict["sampled_pos"].append(prev_pos_sample)
                out_dict["sampled_heading"].append(prev_head_sample)
        out_dict = {k: torch.stack(v, dim=1) for k, v in out_dict.items()}
        return out_dict

    @staticmethod
    def _clean_heading(valid: Tensor, heading: Tensor) -> Tensor:
        valid_pairs = valid[:, :-1] & valid[:, 1:]
        for i in range(heading.shape[1] - 1):
            heading_diff = torch.abs(wrap_angle(heading[:, i] - heading[:, i + 1]))
            change_needed = (heading_diff > 1.5) & valid_pairs[:, i]
            heading[:, i + 1][change_needed] = heading[:, i][change_needed]
        return heading

    def _get_agent_shape_and_token_traj(self) -> Tuple[Tensor, Tensor, Tensor]:
        """agent_shape: [2]"""
        width = 2.0
        length = 4.8
        agent_shape = torch.tensor([[width, length]])
        token_traj_all = getattr(self, "agent_token_all_veh").unsqueeze(0)
        token_traj = token_traj_all[:, :, -1, :, :].contiguous()
        return (agent_shape, token_traj_all, token_traj)


class SpanVLAFeatureBuilder(AbstractFeatureBuilder):
    """Build SpanVLA inputs."""

    def __init__(self, sensor_data_path: Optional[str] = None):
        """Initializes the feature builder."""
        self.sensor_data_path = sensor_data_path

    def get_unique_name(self) -> str:
        """Inherited, see superclass."""
        return "vla_input_features"

    def compute_features(self, scene_data) -> Dict:
        """Inherited, see superclass."""
        command = scene_data["instruction"]
        velocity = scene_data["velocity"]
        acceleration = scene_data["acceleration"]
        gt_trajectory = scene_data["gt_trajectory"]
        history_trajectory = scene_data["his_trajectory"]
        dataset_name = scene_data["dataset_name"]
        images = {
            f"{camera}_camera": scene_data[f"{camera}_camera_paths"]
            for camera in ("front", "front_left", "front_right")
        }
        features = {
            "vehicle_velocity": velocity,
            "vehicle_acceleration": acceleration,
            "driving_command": command,
            "images": images,
            "dataset_name": dataset_name,
            "label": sample_label(scene_data),
            "gt_trajectory": gt_trajectory,
            "history_trajectory": history_trajectory,
            "his_trajectory": history_trajectory,
            "sensor_data_path": self.sensor_data_path,
        }
        return features


class TrajectoryTargetBuilder(AbstractTargetBuilder):
    """Build SpanVLA inputs."""

    def __init__(
        self,
        trajectory_sampling: TrajectorySampling,
        codebook_cache_path: Optional[str] = None,
    ):
        """Initializes the target builder."""
        agent_token_sampling = DictConfig({"num_k": 1, "temp": 1.0})
        self.token_processor = TokenProcessor(
            agent_token_file=codebook_cache_path,
            agent_token_sampling=agent_token_sampling,
        )
        self._trajectory_sampling = trajectory_sampling

    def get_unique_name(self) -> str:
        """Inherited, see superclass."""
        return "trajectory_target"

    def compute_targets(self, scene_data) -> Dict:
        """Inherited, see superclass."""
        gt_trajectory = np.array(scene_data["gt_trajectory"])
        future_trajectory = Trajectory(
            gt_trajectory,
            TrajectorySampling(
                num_poses=len(gt_trajectory),
                interval_length=self._trajectory_sampling.interval_length,
            ),
        )
        traj = torch.tensor(future_trajectory.poses, dtype=torch.float32)
        tokenized_agent = self.token_processor(traj)
        return tokenized_agent


from models.utils import load_policy


class SpanVLAAgent(AbstractAgent):

    def __init__(
        self,
        trajectory_sampling,
        checkpoint_path=None,
        sensor_data_path=None,
        codebook_cache_path=None,
        lora_conf=None,
        config_path=None,
        device="cuda",
        skip_model_load=False,
    ):
        try:
            super().__init__(trajectory_sampling=trajectory_sampling)
        except TypeError:
            super().__init__()
        self._trajectory_sampling = trajectory_sampling
        self._checkpoint_path = checkpoint_path
        self.sensor_data_path = sensor_data_path
        self.lora_conf = lora_conf or {}
        self.last_stats = {}
        config = load_config(config_path) if config_path else None
        self._codebook_cache_path = (
            codebook_cache_path or config["model"]["codebook_cache_path"]
        )
        self._seed = (config or {}).get("inference", {}).get("seed", 42)
        if not skip_model_load:
            self.autovla = SpanVLA(config, device=device).eval()

    def initialize(self):
        lora = {
            "r": self.lora_conf.get("r", 8),
            "alpha": self.lora_conf.get("lora_alpha", 8),
        }
        load_policy(self.autovla, self._checkpoint_path, lora)
        self.autovla.to(self.autovla.device)

    def compute_trajectory(self, scene_data):
        features = {}
        for builder in self.get_feature_builders():
            features.update(builder.compute_features(scene_data))
        if self.sensor_data_path:
            features["sensor_data_path"] = self.sensor_data_path
        random.seed(self._seed)
        np.random.seed(self._seed)
        torch.manual_seed(self._seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self._seed)
        with torch.no_grad():
            poses, cot = self.autovla.predict(features)
        poses = poses[: self._trajectory_sampling.num_poses]
        if isinstance(poses, torch.Tensor):
            poses = poses.cpu().numpy()
        self.last_stats = {"n_poses_generated": len(poses)}
        if len(poses) != self._trajectory_sampling.num_poses:
            raise RuntimeError(
                f"Expected {self._trajectory_sampling.num_poses} poses, got {len(poses)}"
            )
        return (Trajectory(poses, self._trajectory_sampling), cot)

    def name(self) -> str:
        """Inherited, see superclass."""
        return self.__class__.__name__

    def get_sensor_config(self) -> SensorConfig:
        """Inherited, see superclass."""
        config = SensorConfig.build_no_sensors()
        config.cam_f0 = config.cam_l0 = config.cam_r0 = True
        return config

    def get_target_builders(self) -> List[AbstractTargetBuilder]:
        """Inherited, see superclass."""
        return [
            TrajectoryTargetBuilder(
                trajectory_sampling=self._trajectory_sampling,
                codebook_cache_path=self._codebook_cache_path,
            )
        ]

    def get_feature_builders(self) -> List[AbstractFeatureBuilder]:
        """Inherited, see superclass."""
        return [SpanVLAFeatureBuilder(sensor_data_path=self.sensor_data_path)]
