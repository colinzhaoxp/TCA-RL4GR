"""Distributed gold-trajectory builder for unified TCA-GRPO profiles."""

import argparse
import os
import shutil

import torch
from accelerate import Accelerator
from datasets import disable_caching

from profiles import get_profile, require_paths
from utils import (
    build_gold_feature_entries, create_dataset_from_qrels, create_dataset_with_ranking_list,
    create_gold_feature_payload, create_train_dataset_from_qrels, disable_dropout_in_model,
    load_encoded_docids_and_create_map, load_generative_retrieval_model, prepare_gold_feature_rows,
)

disable_caching()


def parse_args():
    parser = argparse.ArgumentParser(description="Build TCA gold trajectories for one dataset/DocID profile.")
    parser.add_argument("--dataset", required=True, choices=["nq", "msmarco"])
    parser.add_argument("--encoding", required=True, choices=["tu", "pq"])
    parser.add_argument("--train_data_format", choices=["auto", "qrels", "ranking"], default="auto")
    parser.add_argument("--train_queries_file")
    parser.add_argument("--train_qrels_file")
    parser.add_argument("--train_rankings_file")
    parser.add_argument("--encoded_docid_path")
    parser.add_argument("--checkpoint_path")
    parser.add_argument("--pretrain_model_path")
    parser.add_argument("--gold_feature_path")
    parser.add_argument("--gold_feature_batch_size", type=int, default=32)
    parser.add_argument("--max_prompt_length", type=int)
    parser.add_argument("--max_train_samples", type=int)
    parser.add_argument("--rebuild_gold_features", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    profile = get_profile(args.dataset, args.encoding)
    args.train_queries_file = args.train_queries_file or str(profile.train_queries_file)
    args.train_qrels_file = args.train_qrels_file or (str(profile.train_qrels_file) if profile.train_qrels_file else None)
    args.train_rankings_file = args.train_rankings_file or (str(profile.train_rankings_file) if profile.train_rankings_file else None)
    args.encoded_docid_path = args.encoded_docid_path or str(profile.encoded_docid_path)
    args.checkpoint_path = args.checkpoint_path or str(profile.checkpoint_path)
    args.gold_feature_path = args.gold_feature_path or str(profile.gold_feature_path)
    args.max_prompt_length = args.max_prompt_length or profile.max_prompt_length
    if args.train_data_format == "auto":
        args.train_data_format = profile.train_data_format
    require_paths(
        train_queries_file=args.train_queries_file, encoded_docid_path=args.encoded_docid_path,
        checkpoint_path=args.checkpoint_path,
        train_qrels_file=args.train_qrels_file if args.train_data_format == "qrels" else None,
        train_rankings_file=args.train_rankings_file if args.train_data_format == "ranking" else None,
    )
    accelerator = Accelerator()
    if os.path.exists(args.gold_feature_path) and not args.rebuild_gold_features:
        accelerator.print(f"Gold feature file already exists, skip rebuild: {args.gold_feature_path}")
        return
    shard_dir = f"{args.gold_feature_path}.shards"
    if accelerator.is_main_process:
        os.makedirs(os.path.dirname(args.gold_feature_path), exist_ok=True)
        if args.rebuild_gold_features and os.path.isdir(shard_dir):
            shutil.rmtree(shard_dir)
    accelerator.wait_for_everyone()
    model, tokenizer = load_generative_retrieval_model(args)
    disable_dropout_in_model(model)
    model.to(accelerator.device).eval()
    _, original_to_encoded, _ = load_encoded_docids_and_create_map(
        args.encoded_docid_path, args.dataset, args.encoding
    )
    if args.dataset == "nq":
        dataset = create_train_dataset_from_qrels(
            args.train_queries_file, args.train_qrels_file, args.max_train_samples,
            original_to_encoded, "nq",
        )
    elif args.train_data_format == "ranking":
        dataset = create_dataset_with_ranking_list(
            args.train_queries_file, args.train_rankings_file, args.max_train_samples,
            original_to_encoded_list=original_to_encoded,
        )
    else:
        dataset = create_dataset_from_qrels(
            args.train_queries_file, args.train_qrels_file, args.max_train_samples,
            original_to_encoded, "msmarco",
        )
    dataset = dataset.filter(lambda row: len(row["gold_docid_token_ids"]) > 0)
    rows = prepare_gold_feature_rows(dataset)
    rank, world_size = accelerator.process_index, accelerator.num_processes
    local_entries = build_gold_feature_entries(
        model, tokenizer, rows[rank::world_size], args.gold_feature_batch_size,
        args.max_prompt_length, accelerator.device, f"Rank {rank} building features",
    )
    if accelerator.is_main_process:
        os.makedirs(shard_dir, exist_ok=True)
    accelerator.wait_for_everyone()
    torch.save(local_entries, os.path.join(shard_dir, f"rank_{rank:02d}.pt"))
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        merged = {}
        for shard_rank in range(world_size):
            merged.update(torch.load(os.path.join(shard_dir, f"rank_{shard_rank:02d}.pt"), map_location="cpu"))
        metadata = {
            "dataset": args.dataset, "encoding": args.encoding, "train_data_format": args.train_data_format,
            "train_queries_file": args.train_queries_file, "encoded_docid_path": args.encoded_docid_path,
            "checkpoint_path": args.checkpoint_path, "hidden_state_alignment": "pre_action",
        }
        payload = create_gold_feature_payload(
            merged, int(model.get_input_embeddings().num_embeddings), int(len(tokenizer)), metadata
        )
        torch.save(payload, args.gold_feature_path)
        print(f"Saved {payload['num_entries']} entries to {args.gold_feature_path}")


if __name__ == "__main__":
    main()
