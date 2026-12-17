import argparse

from tools.eval.utils import load_evaluation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--stages", default="1,2")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    from hydra.utils import instantiate

    from dataset_utils.preprocessing import NuPlanDataset, export_json

    config = load_evaluation("navhard_two_stage", "preprocessing")
    dataset = NuPlanDataset(
        scene_filter=instantiate(config.train_test_split.scene_filter),
        navhard_config=config,
        stages=tuple(int(stage) for stage in args.stages.split(",")),
        shard=args.shard,
        num_shards=args.num_shards,
        limit=args.limit,
    )
    export_json(dataset, args.out_root, args.overwrite, args.workers)


if __name__ == "__main__":
    main()
