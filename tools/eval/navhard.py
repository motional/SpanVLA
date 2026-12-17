"""Evaluate and aggregate the standard NAVSIM v2 NavHard protocol."""

import argparse
import json
import pickle
import time
from dataclasses import fields
from pathlib import Path

import pandas as pd
import torch

from models.utils import check_numpy_runtime, load_config
from tools.eval.utils import load_evaluation, prepare_run


def _validate_rows(frame, mappings):
    if frame.empty or frame["token"].duplicated().any():
        raise ValueError("Evaluation rows are empty or contain duplicate tokens")
    if not frame["valid"].eq(True).all():
        raise ValueError("Some scenes failed; rerun evaluation before aggregation")
    if not mappings:
        raise ValueError("No two-stage mappings found")
    required = {
        token
        for (original, previous), pairs in mappings.items()
        for token in (original, previous, *(token for pair in pairs for token in pair))
    }
    missing = required - set(frame["token"])
    if missing:
        raise ValueError(f"Missing {len(missing)} scenes from the two-stage evaluation")
    return required


def aggregate_results(paths, config, output):
    from hydra.utils import instantiate
    from navsim.common.dataclasses import PDMResults
    from navsim.planning.script.run_pdm_score import (
        calculate_individual_mapping_scores,
        compute_final_scores,
        create_scene_aggregators,
    )

    rows = []
    for path in paths:
        with path.open("rb") as file:
            rows.extend(pickle.load(file))
    if not rows:
        raise ValueError("No evaluation results found")
    frame = pd.concat(rows, ignore_index=True)
    mappings = {
        (original, previous): [tuple(pair) for pair in pairs]
        for original, previous, pairs in config.train_test_split.reactive_all_mapping
    }
    required = _validate_rows(frame, mappings)
    sampling = instantiate(config.simulator.proposal_sampling)
    scored = create_scene_aggregators(
        mappings, frame[frame.token.isin(required)].copy(), sampling
    )
    scored = compute_final_scores(scored)
    columns = [
        column
        for column in scored.columns
        if (
            any(field.name in column for field in fields(PDMResults))
            or column in ("two_frame_extended_comfort", "score")
        )
        and column not in ("pdm_score", "weighted_metrics", "weighted_metrics_array")
    ]
    overall, stage_one, stage_two = calculate_individual_mapping_scores(
        scored[columns + ["token", "weight"]], mappings
    )
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {"overall": overall, "stage_one": stage_one, "stage_two": stage_two}
    ).to_csv(output / "summary.csv")
    scored[columns + ["token", "weight"]].to_csv(output / "scores.csv", index=False)
    print(f"NavHard EPDMS={overall['score']:.6f}; {len(frame)} valid scenes")
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", "--config-path", dest="config", default="config/eval/spanvla.yaml"
    )
    parser.add_argument("--checkpoint")
    parser.add_argument("--json-root")
    parser.add_argument("--metric-cache")
    parser.add_argument("--sensor-root")
    parser.add_argument("--out-dir", default="exp/navhard")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args()
    check_numpy_runtime()
    config = load_evaluation("navhard_two_stage", "spanvla")
    output = Path(args.out_dir)
    if args.aggregate_only:
        paths = sorted(output.glob("shard_*/rows.pkl")) or list(output.glob("rows.pkl"))
        return aggregate_results(paths, config, output)
    if not all((args.checkpoint, args.json_root, args.metric_cache)):
        parser.error("--checkpoint, --json-root and --metric-cache are required")
    if not 0 <= args.shard < args.num_shards:
        parser.error("--shard must be smaller than --num-shards")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    from hydra.utils import instantiate
    from navsim.agents.spanvla_agent import SpanVLAAgent
    from navsim.common.dataclasses import PDMResults, SensorConfig
    from navsim.common.dataloader import MetricCacheLoader, SceneLoader
    from navsim.evaluate.pdm_score import pdm_score
    from nuplan.common.actor_state.state_representation import StateSE2
    from nuplan.common.geometry.convert import relative_to_absolute_poses
    from nuplan.planning.simulation.trajectory.trajectory_sampling import (
        TrajectorySampling,
    )

    loader = SceneLoader(
        synthetic_sensor_path=Path(config.synthetic_sensor_path),
        original_sensor_path=Path(config.original_sensor_path),
        data_path=Path(config.navsim_log_path),
        synthetic_scenes_path=Path(config.synthetic_scenes_path),
        scene_filter=instantiate(config.train_test_split.scene_filter),
        sensor_config=SensorConfig.build_no_sensors(),
    )
    cache = MetricCacheLoader(Path(args.metric_cache))
    work = [(token, 1) for token in sorted(loader.tokens_stage_one)]
    work += [(token, 2) for token in sorted(loader.reactive_tokens_stage_two or [])]
    missing = {token for token, _ in work} - set(cache.tokens)
    if missing:
        raise ValueError(f"Metric cache is missing {len(missing)} scenes")
    work = work[args.shard :: args.num_shards]
    work = work[: args.limit] if args.limit else work
    shard = output / f"shard_{args.shard}" if args.num_shards > 1 else output
    shard.mkdir(parents=True, exist_ok=True)
    path = shard / "rows.pkl"
    prepare_run(
        path,
        args.checkpoint,
        load_config(args.config),
        {
            "json_root": args.json_root,
            "sensor_root": args.sensor_root,
            "metric_cache": args.metric_cache,
            "shard": args.shard,
            "num_shards": args.num_shards,
        },
    )
    rows = []
    if path.exists():
        with path.open("rb") as file:
            rows = [row for row in pickle.load(file) if row["valid"].iloc[0]]
    done = {row["token"].iloc[0] for row in rows}
    work = [(token, stage) for token, stage in work if token not in done]
    if work:
        simulator, scorer = instantiate(config.simulator), instantiate(config.scorer)
        traffic = instantiate(
            config.traffic_agents_policy.reactive, simulator.proposal_sampling
        )
        agent = SpanVLAAgent(
            TrajectorySampling(time_horizon=5, interval_length=0.5),
            checkpoint_path=args.checkpoint,
            config_path=args.config,
            device="cuda" if torch.cuda.is_available() else "cpu",
        )
        agent.initialize()
        for index, (token, stage) in enumerate(work):
            try:
                with (
                    Path(args.json_root) / f"stage{stage}" / f"{token}.json"
                ).open() as file:
                    scene = json.load(file)
                agent.sensor_data_path = scene.get("sensor_root", args.sensor_root)
                metric = cache.get_from_token(token)
                started = time.perf_counter()
                trajectory, cot = agent.compute_trajectory(scene)
                inference_seconds = time.perf_counter() - started
                row, states = pdm_score(
                    metric_cache=metric,
                    model_trajectory=trajectory,
                    future_sampling=simulator.proposal_sampling,
                    simulator=simulator,
                    scorer=scorer,
                    traffic_agents_policy=traffic,
                )
                row["valid"] = True
                row["log_name"], row["frame_type"] = metric.log_name, metric.scene_type
                row["start_time"] = metric.timepoint.time_s
                endpoint = StateSE2(*trajectory.poses[-1])
                absolute = relative_to_absolute_poses(
                    metric.ego_state.rear_axle, [endpoint]
                )[0]
                row["endpoint_x"], row["endpoint_y"] = absolute.x, absolute.y
                row["start_point_x"] = metric.ego_state.rear_axle.x
                row["start_point_y"] = metric.ego_state.rear_axle.y
                row["ego_simulated_states"] = [states]
                row["inference_seconds"] = inference_seconds
                row["trajectory"], row["cot"] = (
                    json.dumps(trajectory.poses.tolist()),
                    cot,
                )
            except Exception as error:
                print(f"{token}: {error}")
                row = pd.DataFrame([PDMResults.get_empty_results()])
                row["valid"] = False
                row["error"] = str(error)
            row["token"] = token
            rows.append(row)
            if (index + 1) % 25 == 0 or index + 1 == len(work):
                with path.with_suffix(".tmp").open("wb") as file:
                    pickle.dump(rows, file)
                path.with_suffix(".tmp").replace(path)
    if args.num_shards == 1 and args.limit is None:
        return aggregate_results([path], config, output)
    print(f"Saved {len(rows)} scenes to {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
