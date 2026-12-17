from __future__ import annotations

import argparse
import functools
from pathlib import Path

import torch
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger, TensorBoardLogger
from pytorch_lightning.strategies import FSDPStrategy
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from torch.utils.data import DataLoader
from transformers import AutoProcessor
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLDecoderLayer

from dataset_utils.sft_dataset import DataCollator, SFTDataset
from models.efficient_bridge import SparseKVCrossAttentionBlock
from models.spanvla import SFTSpanVLA
from models.utils import load_config, load_policy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/training/sft.yaml")
    parser.add_argument("--devices", type=int, default=8)
    parser.add_argument("--num-nodes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume")
    parser.add_argument("--limit-train-batches", type=int)
    args = parser.parse_args()
    seed_everything(args.seed)
    torch.set_float32_matmul_precision("high")
    config = load_config(args.config)
    bridge = bool(config["model"].get("train_bridge_only", False))
    processor = AutoProcessor.from_pretrained(config["model"]["pretrained_model_path"])
    collator = DataCollator(
        processor,
        config["model"]["tokens"]["ignore_index"],
        config["model"]["tokens"]["assistant_id"],
    )
    loaders = {}
    for split in ("train", "val"):
        data = SFTDataset(
            config["data"][split],
            config["model"],
            processor,
            using_cot=config["model"]["use_cot"],
        )
        loaders[split] = DataLoader(
            data,
            batch_size=(
                config["training"]["batch_size"]
                if split == "train"
                else config["inference"]["batch_size"]
            ),
            shuffle=split == "train",
            num_workers=config["training"]["num_workers"],
            collate_fn=collator,
            pin_memory=True,
        )
    model = SFTSpanVLA(config)
    if bridge:
        load_policy(
            model.autovla,
            config["model"]["backbone_model_path"],
            config["model"].get("backbone_lora"),
            allow_missing_bridge=True,
        )
    else:
        model.autovla.vlm.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    model.autovla.vlm.enable_input_require_grads() if not bridge else None
    train = config["training"]
    output = Path(train["default_root_dir"])
    monitor = "val_ade" if bridge else "val_loss"
    wrap = functools.partial(
        transformer_auto_wrap_policy,
        transformer_layer_cls={Qwen2_5_VLDecoderLayer, SparseKVCrossAttentionBlock},
    )
    strategy = (
        FSDPStrategy(
            auto_wrap_policy=wrap, use_orig_params=True, state_dict_type="full"
        )
        if args.devices * args.num_nodes > 1
        else "auto"
    )
    trainer = Trainer(
        accelerator="gpu",
        devices=args.devices,
        num_nodes=args.num_nodes,
        strategy=strategy,
        precision="bf16-mixed",
        max_epochs=train["epochs"],
        accumulate_grad_batches=train.get("accumulate_grad_batches", 1),
        gradient_clip_val=1.0,
        gradient_clip_algorithm="value",
        default_root_dir=output,
        limit_train_batches=args.limit_train_batches or 1.0,
        limit_val_batches=1 if args.limit_train_batches else 1.0,
        callbacks=[
            ModelCheckpoint(
                dirpath=output / "checkpoints",
                monitor=monitor,
                mode="min",
                save_top_k=3,
                save_last=True,
                filename="epoch{epoch}-step{step}",
                auto_insert_metric_name=False,
            ),
            LearningRateMonitor(logging_interval="step"),
        ],
        logger=[CSVLogger(output), TensorBoardLogger(output)],
    )
    trainer.fit(model, loaders["train"], loaders["val"], ckpt_path=args.resume)


if __name__ == "__main__":
    main()
