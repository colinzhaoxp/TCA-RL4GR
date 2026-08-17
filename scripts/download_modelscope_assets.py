#!/usr/bin/env python3
"""Download the public datasets and matching SFT checkpoints used by TCA-GRPO."""

import argparse
from pathlib import Path

from modelscope.hub.snapshot_download import dataset_snapshot_download, snapshot_download


REPO_ROOT = Path(__file__).resolve().parents[1]
DATASETS = {
    "nq": ("Acaller03/nq_related", REPO_ROOT / "data/nq-pq"),
    "msmarco": ("Acaller03/msmarco-tu", REPO_ROOT / "data/ms-tu"),
}
MODELS = {
    "nq": ("Acaller03/nq-pq-sft", REPO_ROOT / "checkpoints/nq-pq-sft"),
    "msmarco": ("Acaller03/ms-tu-sft", REPO_ROOT / "checkpoints/ms-tu-sft"),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", choices=["datasets", "models", "all"], default="all")
    parser.add_argument("--dataset", choices=["nq", "msmarco", "all"], default="all")
    parser.add_argument("--max-workers", type=int, default=4)
    args = parser.parse_args()

    selected = list(DATASETS) if args.dataset == "all" else [args.dataset]
    if args.kind in ("datasets", "all"):
        for name in selected:
            repo_id, target = DATASETS[name]
            print(f"Downloading dataset {repo_id} -> {target}")
            dataset_snapshot_download(repo_id, local_dir=str(target), max_workers=args.max_workers)
    if args.kind in ("models", "all"):
        for name in selected:
            repo_id, target = MODELS[name]
            print(f"Downloading model {repo_id} -> {target}")
            snapshot_download(repo_id, local_dir=str(target), max_workers=args.max_workers)


if __name__ == "__main__":
    main()
