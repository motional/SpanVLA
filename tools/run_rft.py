from __future__ import annotations

import argparse

import torch
from peft import LoraConfig, TaskType, get_peft_model
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger, TensorBoardLogger
from torch.distributed import is_initialized
from torch.utils.data import DataLoader, DistributedSampler

from dataset_utils.rft_dataset import RFTDataset
from models.spanvla import GRPOSpanVLA
from models.utils import load_config, load_policy


class GroupSampler(DistributedSampler):
    """Present the same scene to every rank for group rollouts."""

    def __init__(self, dataset):
        super().__init__(
            dataset,
            shuffle=False,
            **{} if is_initialized() else {"num_replicas": 1, "rank": 0},
        )

    def __iter__(self):
        return iter(range(len(self.dataset)))

    def __len__(self):
        return len(self.dataset)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/training/rft.yaml")
    parser.add_argument("--devices", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume")
    parser.add_argument("--limit-train-batches", type=int)
    args = parser.parse_args()
    seed_everything(args.seed)
    config = load_config(args.config)
    train = config["training"]
    dataset = RFTDataset(config["data"]["train"], config["model"])
    loader = DataLoader(
        dataset,
        batch_size=train["batch_size"],
        sampler=GroupSampler(dataset),
        num_workers=train["num_workers"],
        collate_fn=dataset.collate_fn,
    )
    model = GRPOSpanVLA(config)
    load_policy(
        model.autovla, config["model"]["sft_model_path"], config["model"]["lora"]
    )
    model.autovla.vlm.visual.requires_grad_(False)
    model.autovla.vlm.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model.autovla.vlm.enable_input_require_grads()
    lora = config["model"]["lora"]
    model.autovla.vlm = get_peft_model(
        model.autovla.vlm,
        LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            target_modules=lora["target_modules"],
            r=lora["r"],
            lora_alpha=lora["alpha"],
            lora_dropout=lora["dropout"],
            bias="none",
        ),
    )
    model = model.to(torch.bfloat16)
    output = train["default_root_dir"]
    model.strict_loading = False
    trainer = Trainer(
        accelerator="gpu",
        devices=args.devices,
        strategy="ddp" if args.devices > 1 else "auto",
        use_distributed_sampler=False,
        precision="bf16-mixed",
        max_epochs=train["epochs"],
        default_root_dir=output,
        gradient_clip_val=1.0,
        gradient_clip_algorithm="norm",
        log_every_n_steps=1,
        limit_train_batches=args.limit_train_batches or 1.0,
        callbacks=[
            ModelCheckpoint(
                dirpath=f"{output}/checkpoints",
                filename="step{step}",
                auto_insert_metric_name=False,
                save_top_k=-1,
                save_last=True,
                every_n_train_steps=train["save_every_n_steps"],
                save_on_train_epoch_end=False,
            )
        ],
        logger=[CSVLogger(output), TensorBoardLogger(output)],
    )
    trainer.fit(model, loader, ckpt_path=args.resume)


if __name__ == "__main__":
    main()
