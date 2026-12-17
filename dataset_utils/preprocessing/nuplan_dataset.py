from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm import tqdm

from dataset_utils.pos_neg_rec_label import sample_label

CAMERAS = {"front": "CAM_F0", "front_left": "CAM_L0", "front_right": "CAM_R0"}
COMMANDS = ["turn left", "keep forward", "turn right", "unknown"]


def scene_record(scene, frames, sensor_root, stage=None):
    history = scene.get_agent_input().ego_statuses
    ego = history[-1]
    future = []
    if getattr(scene.scene_metadata, "num_future_frames", 0) and len(
        scene.frames
    ) > len(history):
        future = [
            [float(value) for value in pose]
            for pose in scene.get_future_trajectory().poses
        ]
    if stage is None and len(future) < 10:
        raise ValueError("NuPlan training records require ten GT waypoints")
    poses = [pose.copy() for pose in future[:10]]
    while len(poses) < 10:
        if len(poses) >= 2:
            delta = np.subtract(poses[-1][:2], poses[-2][:2])
            poses.append(
                [
                    poses[-1][0] + float(delta[0]),
                    poses[-1][1] + float(delta[1]),
                    poses[-1][2],
                ]
            )
        else:
            poses.append(poses[-1].copy() if poses else [0.0, 0.0, 0.0])
    record = {
        "token": scene.scene_metadata.initial_token,
        "dataset_name": "nuplan",
        "label": sample_label({"label": getattr(scene.scene_metadata, "label", None)}),
        "log_name": str(scene.scene_metadata.log_name),
        "cot_output": [],
        "velocity": [float(value) for value in ego.ego_velocity],
        "acceleration": [float(value) for value in ego.ego_acceleration],
        "instruction": COMMANDS[int(np.argmax(ego.driving_command))],
        "his_trajectory": [
            [float(value) for value in item.ego_pose] for item in history
        ],
        "gt_trajectory": poses,
        "gt_trajectory_available": len(future) >= 10,
    }
    if stage is not None:
        record.update(
            stage=stage, sensor_root=str(sensor_root), gt_trajectory_raw=future
        )
    for name, camera in CAMERAS.items():
        paths = []
        for frame in frames[: len(history)]:
            cameras = frame.get("cams") or frame.get("camera_dict") or {}
            entry = cameras.get(camera) or cameras.get(camera.lower()) or {}
            path = entry.get("data_path")
            if path is None:
                raise ValueError(f"Missing {camera} path")
            paths.append(str(path))
        if len(paths) != 4:
            raise ValueError("Expected four history frames per camera")
        record[f"{name}_camera_paths"] = paths
    return record


class NuPlanDataset(Dataset):
    """Scene records for NAVSIM v1 or NavHard v2 preprocessing."""

    def __init__(
        self,
        logs=None,
        sensors=None,
        scene_filter=None,
        *,
        navhard_config=None,
        stages=(1, 2),
        shard=0,
        num_shards=1,
        limit=None,
    ):
        if not 0 <= shard < num_shards:
            raise ValueError("shard must be smaller than num_shards")
        from navsim.common.dataclasses import SensorConfig
        from navsim.common.dataloader import SceneLoader

        if navhard_config is None:
            self.loader = SceneLoader(
                data_path=Path(logs),
                sensor_blobs_path=Path(sensors),
                scene_filter=scene_filter,
                sensor_config=SensorConfig.build_no_sensors(),
            )
            self.entries = [(token, None) for token in self.loader.tokens]
            self.sensors = {None: str(sensors)}
        else:
            config = navhard_config
            self.loader = SceneLoader(
                data_path=Path(config.navsim_log_path),
                original_sensor_path=Path(config.original_sensor_path),
                synthetic_sensor_path=Path(config.synthetic_sensor_path),
                synthetic_scenes_path=Path(config.synthetic_scenes_path),
                scene_filter=scene_filter,
                sensor_config=SensorConfig.build_no_sensors(),
            )
            self.entries = []
            if 1 in stages:
                self.entries += [
                    (token, 1) for token in sorted(self.loader.tokens_stage_one)
                ]
            if 2 in stages:
                self.entries += [
                    (token, 2)
                    for token in sorted(self.loader.reactive_tokens_stage_two or [])
                ]
            self.sensors = {
                1: config.original_sensor_path,
                2: config.synthetic_sensor_path,
            }
        self.entries = self.entries[shard::num_shards]
        if limit is not None:
            self.entries = self.entries[:limit]
        if not self.entries:
            raise ValueError("No scenes found for preprocessing")

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, index):
        token, stage = self.entries[index]
        scene = self.loader.get_scene_from_token(token)
        if stage == 2:
            with open(self.loader.synthetic_scenes[token][0], "rb") as file:
                frames = pickle.load(file)["frames"]
        else:
            frames = self.loader.scene_frames_dicts[token]
        record = scene_record(scene, frames, self.sensors[stage], stage)
        record["token"] = token
        return record


def export_json(dataset, output, overwrite=False, workers=0):
    output = Path(output)
    pending = []
    for index, (token, stage) in enumerate(dataset.entries):
        folder = output / f"stage{stage}" if stage is not None else output
        path = folder / f"{token}.json"
        if overwrite or not path.exists():
            pending.append(index)
    written, skipped = 0, len(dataset.entries) - len(pending)
    loader = DataLoader(Subset(dataset, pending), batch_size=None, num_workers=workers)
    for index, record in zip(pending, tqdm(loader, desc="Preprocessing")):
        token, stage = dataset.entries[index]
        folder = output / f"stage{stage}" if stage is not None else output
        path = folder / f"{token}.json"
        folder.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        with temporary.open("w") as file:
            json.dump(record, file)
        temporary.replace(path)
        written += 1
    print(f"Exported {written} scenes; {skipped} already existed")
    return written, skipped
