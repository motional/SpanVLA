from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

REPO_ID = "Zewei-Zhou/SpanVLA"
REVISION = "b44f512d837e611356490c3938c34e4fd5d02025"
QWEN_REVISION = "66285546d2b821cf421d4f5eb2576359d3770cd3"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="checkpoints")
    parser.add_argument("--model", choices=["navtest", "navhard", "all"], default="all")
    qwen = parser.add_mutually_exclusive_group()
    qwen.add_argument("--qwen", action="store_true")
    qwen.add_argument(
        "--qwen-only", action="store_true",
        help="Download only the training backbone and processor",
    )
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if args.qwen or args.qwen_only:
        qwen_dir = output / "Qwen2.5-VL-3B-Instruct"
        if args.qwen_only:
            qwen_dir = Path(os.environ.get("QWEN_MODEL_PATH", qwen_dir))
        snapshot_download(
            "Qwen/Qwen2.5-VL-3B-Instruct",
            revision=QWEN_REVISION,
            local_dir=qwen_dir,
        )
    if args.qwen_only:
        return
    for name in ("navtest", "navhard"):
        if args.model in (name, "all"):
            hf_hub_download(
                REPO_ID,
                filename=f"spanvla_{name}.ckpt",
                revision=REVISION,
                local_dir=output,
            )


if __name__ == "__main__":
    main()
