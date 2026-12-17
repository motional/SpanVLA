import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["navtrain", "navtest"], required=True)
    parser.add_argument("--logs", required=True)
    parser.add_argument("--sensors", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    from dataset_utils.preprocessing import NuPlanDataset, export_json
    from models.utils import ROOT

    split = (
        ROOT
        / f"navsim/navsim/planning/script/config/common/train_test_split/scene_filter/{args.split}.yaml"
    )
    dataset = NuPlanDataset(
        args.logs, args.sensors, instantiate(OmegaConf.load(split)), limit=args.limit
    )
    export_json(dataset, args.output, args.overwrite, args.workers)


if __name__ == "__main__":
    main()
