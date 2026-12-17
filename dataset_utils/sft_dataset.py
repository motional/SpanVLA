from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from navsim.agents.spanvla_agent import SpanVLAAgent
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from qwen_vl_utils import process_vision_info
from torch.utils.data import Dataset
from transformers import AutoProcessor

from models.action_tokenizer import ActionTokenizer
from models.spanvla import build_messages


class SFTDataset(Dataset):

    def __init__(self, data_config, model_config, processor, using_cot=False):
        data_paths = data_config["json_dataset_path"]
        sensor_paths = data_config.get("sensor_data_path")
        sample_counts = data_config.get("dataset_sample_count", None)
        if isinstance(data_paths, (str, Path)):
            self.data_paths = [Path(data_paths)]
        else:
            self.data_paths = [Path(path) for path in data_paths]
        if isinstance(sensor_paths, (str, Path)) or sensor_paths is None:
            self.sensor_paths = [sensor_paths] * len(self.data_paths)
        else:
            self.sensor_paths = sensor_paths
        if sample_counts is None:
            self.sample_counts = [None] * len(self.data_paths)
        elif isinstance(sample_counts, int):
            self.sample_counts = [sample_counts] * len(self.data_paths)
        else:
            self.sample_counts = sample_counts
        if len(self.sensor_paths) != len(self.data_paths):
            raise ValueError(
                f"Number of sensor paths ({len(self.sensor_paths)}) must match number of data paths ({len(self.data_paths)})"
            )
        self.processor = processor
        self.action_tokenizer = ActionTokenizer(
            self.processor.tokenizer, model_config=model_config
        )
        self.using_cot = using_cot
        trajectory_sampling = TrajectorySampling(
            time_horizon=model_config["trajectory"]["time_horizon"],
            interval_length=model_config["trajectory"]["interval_length"],
        )
        nuplan_agent = SpanVLAAgent(
            trajectory_sampling=trajectory_sampling,
            sensor_data_path=None,
            codebook_cache_path=model_config["codebook_cache_path"],
            skip_model_load=True,
        )
        self._agent = nuplan_agent
        self.scenes = []
        for i, (data_path, sensor_path) in enumerate(
            zip(self.data_paths, self.sensor_paths)
        ):
            path_scenes = sorted(list(data_path.glob("*.json")))
            limit = self.sample_counts[i]
            if limit is not None and len(path_scenes) > limit:
                g = torch.Generator()
                g.manual_seed(42 + i)
                indices = torch.randperm(len(path_scenes), generator=g)[:limit].tolist()
                path_scenes = [path_scenes[j] for j in indices]
            for scene in path_scenes:
                self.scenes.append((scene, sensor_path))
        if not self.scenes:
            raise ValueError(
                f"No JSON files found in any of the provided data paths: {self.data_paths}"
            )
        self.video_conf = model_config["video"]

    def __len__(self):
        return len(self.scenes)

    def __getitem__(self, index):
        scene_path, sensor_path = self.scenes[index]
        with scene_path.open() as file:
            scene = json.load(file)
        if not scene.get("gt_trajectory_available", True):
            raise ValueError(f"GT trajectory unavailable: {scene.get('token')}")
        features, targets = ({}, {})
        for builder in self._agent.get_feature_builders():
            features.update(builder.compute_features(scene))
        for builder in self._agent.get_target_builders():
            targets.update(builder.compute_targets(scene))
        features["sensor_data_path"] = sensor_path
        messages, proprio = build_messages(features, self.video_conf, self.using_cot)
        cot = scene.get("cot_output")
        cot = cot.get("Reasoning trace") if isinstance(cot, dict) else cot
        has_cot = self.using_cot and isinstance(cot, str)
        answer = (
            "<answer>\n" + self.action_tokenizer(targets["gt_idx"][0]) + "\n</answer>"
        )
        if self.using_cot:
            reasoning = (
                "This is a complex scenario requiring additional reasoning.\n" + cot
                if has_cot
                else "Directly predict the final action."
            )
            answer = "<think>\n" + reasoning + "\n</think>\n" + answer
        messages.append(
            {"role": "assistant", "content": [{"type": "text", "text": answer}]}
        )
        image_inputs, video_inputs = process_vision_info(messages)
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False, add_vision_id=True
        )
        return {
            "text": text,
            "image_inputs": image_inputs,
            "video_inputs": video_inputs,
            "gt_trajectory": targets["gt_pos_raw"],
            "gt_action": targets["gt_idx"],
            "has_cot": has_cot,
            "proprio": proprio,
        }


@dataclass
class DataCollator:
    processor: AutoProcessor
    ignore_index: int = -100
    assistant_id: Optional[List[int]] = None

    def __post_init__(self):
        if self.assistant_id is None:
            self.assistant_id = [151644, 77091]

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        text = [batch["text"] for batch in features]
        video_inputs = []
        image_inputs = []
        has_cot = []
        for batch in features:
            video_inputs.extend(batch["video_inputs"])
            batch_images = batch["image_inputs"]
            image_inputs.append(batch_images)
            batch_has_cot = batch["has_cot"]
            has_cot.append(batch_has_cot)
        batch = self.processor(
            text=text,
            images=image_inputs if image_inputs[0] is not None else None,
            videos=video_inputs if video_inputs[0] is not None else None,
            padding=True,
            return_tensors="pt",
        )
        labels = batch["input_ids"].clone()
        assistant_id = torch.tensor(self.assistant_id)
        for i in range(labels.shape[0]):
            start_idx = 0
            for j in range(len(labels[i]) - len(assistant_id) + 1):
                if torch.equal(labels[i][j : j + len(assistant_id)], assistant_id):
                    start_idx = j
                    break
            labels[i, :start_idx] = self.ignore_index
        labels[batch["attention_mask"] == 0] = self.ignore_index
        batch["labels"] = labels
        batch["gt_trajectory"] = torch.stack([f["gt_trajectory"] for f in features])
        batch["gt_action"] = torch.stack([f["gt_action"] for f in features])
        batch["has_cot"] = torch.tensor(has_cot)
        if "proprio" in features[0]:
            batch["proprio"] = torch.stack(
                [torch.as_tensor(f["proprio"]) for f in features]
            )
        return batch
