from __future__ import annotations

import json
from pathlib import Path

import torch
import yaml
from torch.utils.data import Dataset

from dataset_utils.pos_neg_rec_label import sample_label


def training_sources(config):
    sources = config.get("paths") or {"positive": config}
    specs = config.get("training_samples", [(key, None) for key in sources])
    return {name: sources[name] for name, count in specs if count != 0}


def _files(data_config):
    scenes = sorted(Path(data_config["json_dataset_path"]).glob("*.json"))
    scene_filter = data_config.get("scene_filter")
    if scene_filter:
        with open(scene_filter) as file:
            split = yaml.safe_load(file)
        tokens = {str(token) for token in split.get("tokens", []) or []}
        logs = split.get("log_names", []) or []
        if tokens:
            scenes = [
                path
                for path in scenes
                if path.stem in tokens or path.stem.rsplit("_", 1)[-1] in tokens
            ]
        elif logs:
            selected = []
            for path in scenes:
                with path.open() as file:
                    sample = json.load(file)
                if sample.get("log_name") in logs or any(
                    (log in path.name for log in logs)
                ):
                    selected.append(path)
            scenes = selected
    return scenes


def training_records(config):
    """Shuffle each source and then mix identical scene groups on all ranks."""
    sources = training_sources(config)
    generator = torch.Generator().manual_seed(config.get("shuffle_seed", 42))

    def shuffled(items):
        return [items[i] for i in torch.randperm(len(items), generator=generator).tolist()]

    records = []
    specs = config.get("training_samples", [(key, None) for key in sources])
    for name, count in specs:
        if count == 0:
            continue
        if count is not None and count < 0:
            raise ValueError("Negative training sample count")
        source = sources[name]
        files = shuffled(_files(source))[:count]
        if not files:
            raise ValueError(f"No training scenes found for {name}")
        records.extend((path, source["sensor_data_path"], name) for path in files)
    if not records:
        raise ValueError("No training scenes found")
    return shuffled(records)


class RFTDataset(Dataset):

    def __init__(self, data_config, model_config):
        from navsim.agents.spanvla_agent import SpanVLAAgent
        from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

        self.scenes = training_records(data_config)
        self.agent = SpanVLAAgent(
            trajectory_sampling=TrajectorySampling(**model_config["trajectory"]),
            codebook_cache_path=model_config["codebook_cache_path"],
            skip_model_load=True,
        )

    def __len__(self):
        return len(self.scenes)

    def __getitem__(self, index):
        path, sensor_root, source = self.scenes[index]
        with path.open() as file:
            scene = json.load(file)
        features = {}
        for builder in self.agent.get_feature_builders():
            features.update(builder.compute_features(scene))
        features["sensor_data_path"] = sensor_root
        label = sample_label(scene)
        if source in ("negative", "recover", "recovery") and label != sample_label(
            {"label": source}
        ):
            raise ValueError(f"Missing or inconsistent label in {path}")
        return {
            "input_features": features,
            "source": source,
            "token": scene["token"],
            "label": label,
            "skip_sample": False,
        }

    @staticmethod
    def collate_fn(batch):
        return {"scenes": batch}
