from __future__ import annotations

import hashlib
import inspect
import json
import os
from pathlib import Path


def prepare_run(output, checkpoint, config, inputs):
    """Save and verify evaluation run metadata."""
    from models.utils import ROOT

    output, checkpoint = Path(output), Path(checkpoint).resolve()
    files = [
        *ROOT.glob("models/**/*.py"),
        *ROOT.glob("tools/eval/*.py"),
        ROOT / "navsim/navsim/agents/spanvla_agent.py",
    ]
    digest = hashlib.sha256()
    for path in sorted(files):
        digest.update(path.relative_to(ROOT).as_posix().encode())
        digest.update(path.read_bytes())
    stat = checkpoint.stat()
    run = {
        "checkpoint": str(checkpoint),
        "bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "config": config,
        "inputs": inputs,
        "code_sha256": digest.hexdigest(),
    }
    marker = output.with_name(output.name + ".run.json")
    if marker.exists():
        if json.loads(marker.read_text()) != run:
            raise ValueError(
                "Existing results use different settings or code; choose a new output"
            )
    elif output.exists():
        raise ValueError("Existing results have no run metadata; choose a new output")
    output.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps(run, indent=2) + "\n")


def load_evaluation(split, experiment):
    import navsim.agents
    from hydra import compose, initialize_config_dir
    from navsim.common.dataloader import SceneLoader

    import navsim
    from models.utils import ROOT

    if "synthetic_sensor_path" not in inspect.signature(SceneLoader).parameters:
        raise RuntimeError("Set NAVSIM_V2_ROOT to the NAVSIM v2 devkit")

    agent_path = str(ROOT / "navsim/navsim/agents")
    if agent_path not in navsim.agents.__path__:
        navsim.agents.__path__.append(agent_path)
    root = Path(navsim.__file__).resolve().parents[1]
    config_dir = root / "navsim/planning/script/config/pdm_scoring"
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        config = compose(
            config_name="default_run_pdm_score",
            overrides=[f"train_test_split={split}", f"experiment_name={experiment}"],
        )
    for key, variable in {
        "original_sensor_path": "NAVSIM_ORIGINAL_SENSOR_PATH",
        "synthetic_sensor_path": "NAVSIM_SYNTHETIC_SENSOR_PATH",
        "synthetic_scenes_path": "NAVSIM_SYNTHETIC_SCENES_PATH",
    }.items():
        if variable in os.environ:
            config[key] = os.environ[variable]
    return config
