from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import pandas as pd
from hydra.utils import instantiate
from navsim.agents.spanvla_agent import SpanVLAAgent
from navsim.common.dataloader import MetricCacheLoader
from navsim.evaluate.pdm_score import pdm_score
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from omegaconf import OmegaConf

from models.utils import ROOT, check_numpy_runtime, load_config
from tools.eval.utils import prepare_run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/eval/spanvla.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--json-root", required=True)
    parser.add_argument("--sensor-root", required=True)
    parser.add_argument("--metric-cache", required=True)
    parser.add_argument("--output", default="exp/navtest.csv")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    args = parser.parse_args()
    check_numpy_runtime()
    if not 0 <= args.shard < args.num_shards:
        parser.error("--shard must be smaller than --num-shards")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    config = load_config(args.config)
    metrics = OmegaConf.load(
        ROOT
        / "navsim/navsim/planning/script/config/pdm_scoring/default_scoring_parameters.yaml"
    )
    simulator, scorer = (instantiate(metrics.simulator), instantiate(metrics.scorer))
    cache = MetricCacheLoader(Path(args.metric_cache))
    tokens = {path.stem for path in Path(args.json_root).glob("*.json")}
    missing = tokens - set(cache.tokens)
    if not tokens or missing:
        raise ValueError(
            f"Missing JSON records or metric caches: {len(missing)} missing caches"
        )
    tokens = sorted(tokens)[args.shard :: args.num_shards]
    tokens = tokens[: args.limit] if args.limit else tokens
    output = Path(args.output)
    prepare_run(
        output,
        args.checkpoint,
        config,
        {
            "json_root": args.json_root,
            "sensor_root": args.sensor_root,
            "metric_cache": args.metric_cache,
            "shard": args.shard,
            "num_shards": args.num_shards,
        },
    )
    rows = []
    if output.exists():
        previous = pd.read_csv(output)
        if previous.token.duplicated().any() or set(previous.token) - set(tokens):
            raise ValueError("Existing results contain duplicate or unrequested scenes")
        rows = previous[previous.valid.eq(True)].to_dict("records")
    done = {row["token"] for row in rows}
    work = [token for token in tokens if token not in done]
    if work:
        agent = SpanVLAAgent(
            TrajectorySampling(**config["model"]["trajectory"]),
            checkpoint_path=args.checkpoint,
            sensor_data_path=args.sensor_root,
            config_path=args.config,
        )
        agent.initialize()
    for index, token in enumerate(work):
        row = {"token": token, "valid": False, "score": 0.0}
        try:
            with (Path(args.json_root) / f"{token}.json").open() as file:
                scene = json.load(file)
            started = time.perf_counter()
            trajectory, cot = agent.compute_trajectory(scene)
            row.update(
                inference_seconds=time.perf_counter() - started,
                trajectory=json.dumps(trajectory.poses.tolist()),
                cot=cot,
            )
            score = pdm_score(
                metric_cache=cache.get_from_token(token),
                model_trajectory=trajectory,
                future_sampling=simulator.proposal_sampling,
                simulator=simulator,
                scorer=scorer,
            )
            row.update(asdict(score), valid=True)
        except Exception as error:
            row["error"] = str(error)
            print(f"{token}: {error}")
        rows.append(row)
        if (index + 1) % 25 == 0 or index + 1 == len(work):
            temporary = output.with_name(output.name + ".tmp")
            pd.DataFrame(rows).to_csv(temporary, index=False)
            temporary.replace(output)
    result = pd.DataFrame(rows)
    print(f"{result.valid.sum()}/{len(result)} valid; PDMS={result.score.mean():.6f}")


if __name__ == "__main__":
    main()
