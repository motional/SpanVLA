from __future__ import annotations

import os
import re
from pathlib import Path

import torch
import yaml

_UNUSED_BRIDGE_WEIGHTS = {
    f"autovla.bridge.flow_timestep_proj.{layer}.{tensor}"
    for layer in (0, 2)
    for tensor in ("weight", "bias")
}
_LEGACY_FLOW_FREQUENCIES = (
    "autovla.bridge.action_fourier_encoders.0.freqs",
    "autovla.bridge.action_fourier_encoders.1.freqs",
    "autovla.bridge.flow_timestep_encoder.freqs",
)


def normalize_checkpoint_state_dict(state_dict, lora_config=None):
    """Return policy weights with any LoRA adapters merged."""
    lora_config = lora_config or {}
    weights, adapters_a, adapters_b = ({}, {}, {})
    for name, value in state_dict.items():
        name = name.replace("drivevla.", "autovla.", 1)
        if name in _UNUSED_BRIDGE_WEIGHTS:
            continue
        if not name.startswith("autovla."):
            continue
        if ".lora_A." in name:
            adapters_a[name.split(".lora_A.")[0]] = value
        elif ".lora_B." in name:
            adapters_b[name.split(".lora_B.")[0]] = value
        else:
            name = name.replace("base_model.model.", "").replace(".base_layer.", ".")
            weights[name] = value
    if any(name in weights for name in _LEGACY_FLOW_FREQUENCIES):
        destination = "autovla.bridge.flow_features.freqs"
        if destination in weights or not all(
            name in weights for name in _LEGACY_FLOW_FREQUENCIES
        ):
            raise ValueError("Incomplete or mixed Fourier frequency buffers")
        weights[destination] = torch.cat(
            [weights.pop(name) for name in _LEGACY_FLOW_FREQUENCIES]
        )
    if adapters_a.keys() != adapters_b.keys():
        raise ValueError("Checkpoint contains unpaired LoRA weights")
    for stem, a in adapters_a.items():
        name = (
            stem.replace("base_model.model.", "").replace(".base_layer.", ".")
            + ".weight"
        )
        if name not in weights:
            raise ValueError(f"Missing base weight for {stem}")
        rank = a.shape[0]
        if lora_config.get("r", rank) != rank:
            raise ValueError(f"LoRA rank mismatch for {stem}: checkpoint has r={rank}")
        if "alpha" not in lora_config:
            raise ValueError("LoRA alpha is required to merge this checkpoint")
        base = weights[name]
        delta = adapters_b[stem].float() @ a.float()
        weights[name] = (base.float() + delta * (lora_config["alpha"] / rank)).to(
            base.dtype
        )
    return weights


def load_policy(model, path, lora_config=None, allow_missing_bridge=False):
    """Load a full policy or an RFT backbone into an unwrapped model."""
    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=False)
    if lora_config is None:
        saved = checkpoint.get("hyper_parameters", {})
        saved = saved.get("config", saved)
        saved_model = saved.get("model", {})
        lora_config = saved_model.get("lora") or saved_model.get("backbone_lora")
    weights = normalize_checkpoint_state_dict(checkpoint["state_dict"], lora_config)
    weights = {name.removeprefix("autovla."): value for name, value in weights.items()}
    if not weights:
        raise ValueError(f"No policy weights found in {path}")
    result = model.load_state_dict(weights, strict=False)
    missing = [
        name
        for name in result.missing_keys
        if not (allow_missing_bridge and name.startswith(("bridge.", "action_space.")))
    ]
    if missing or result.unexpected_keys:
        raise RuntimeError(
            f"Checkpoint mismatch: missing={missing[:5]}, unexpected={result.unexpected_keys[:5]}"
        )
    print(f"Loaded {len(weights)} policy tensors from {path}")


ROOT = Path(__file__).resolve().parents[2]


def check_numpy_runtime():
    """Check NumPy's pseudoinverse accuracy."""
    import numpy as np

    sample = np.random.RandomState(42).randn(40, 40)
    matrix = np.einsum("ki,kj->ij", sample, sample) + np.eye(40) * 1e-4
    inverse = np.linalg.pinv(matrix)
    restored = np.einsum("ij,jk,kl->il", matrix, inverse, matrix, optimize=False)
    residual = np.sqrt(np.sum((restored - matrix) ** 2) / np.sum(matrix**2))
    if not np.isfinite(residual) or residual > 1e-8:
        raise RuntimeError(
            "NumPy/OpenBLAS failed its numerical check. Source env.sh or set "
            "OPENBLAS_CORETYPE=Haswell before starting Python. Rebuild caches "
            "generated with the failing backend."
        )
    return float(residual)


def load_config(path):
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    with path.open() as file:
        config = yaml.safe_load(file)

    def resolve(value):
        if isinstance(value, dict):
            return {key: resolve(item) for key, item in value.items()}
        if isinstance(value, list):
            return [resolve(item) for item in value]
        if isinstance(value, str):
            value = value.replace("${SPANVLA_ROOT}", str(ROOT))
            for variable in re.findall("\\$\\{(\\w+)\\}", value):
                if variable not in os.environ:
                    raise ValueError(f"Set {variable} before loading {path.name}")
                value = value.replace("${" + variable + "}", os.environ[variable])
        return value

    return resolve(config)
