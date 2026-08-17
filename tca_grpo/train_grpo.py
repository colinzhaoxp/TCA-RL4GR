"""Unified TCA-GRPO training entry point for NQ/MS MARCO and TU/PQ DocIDs."""

import argparse
import os
from pathlib import Path

import torch
import transformers
import trl
from datasets import disable_caching
from trl import GRPOConfig

from evaluate import evaluator
from profiles import get_profile, require_paths
from rewarder import RewardScorer
from t5_grpo_trainer import Seq2SeqGRPOTrainer
from utils import (
    build_gold_feature_cache,
    build_partial_trie,
    create_dataset_from_qrels,
    create_dataset_with_ranking_list,
    create_eval_dataset_from_qrels,
    create_train_dataset_from_qrels,
    disable_dropout_in_model,
    get_docid_decoder,
    load_encoded_docids_and_create_map,
    load_generative_retrieval_model,
    load_qrels_for_dataset,
)

disable_caching()
os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("SWANLAB_DISABLED", "false")


EXPERIMENT_CONFIGS = {
    "tca_token_absolute_hit_global": (True, True, "mi_token_absolute_hit_global"),
    "mi_token_delta": (True, True, "mi_token"),
    "mi_token_absolute": (True, True, "mi_token_absolute"),
    "mi_token_absolute_hit_global": (True, True, "mi_token_absolute_hit_global"),
    "mi_sequence_delta": (False, True, "mi_sequence"),
    "mi_sequence_absolute": (False, True, "mi_sequence_absolute"),
    "standard_sequence": (False, False, "standard_sequence"),
}
EXPERIMENT_ALIASES = {
    "tca": "tca_token_absolute_hit_global", "current": "tca_token_absolute_hit_global",
    "default": "tca_token_absolute_hit_global",
    "baseline": "mi_token_delta", "path": "mi_token_delta", "mi": "mi_token_delta",
    "token": "mi_token_delta", "mi_token": "mi_token_delta", "delta": "mi_token_delta",
    "abs": "mi_token_absolute", "absolute": "mi_token_absolute", "mi_abs": "mi_token_absolute",
    "hit_global": "mi_token_absolute_hit_global", "mi_hit_global": "mi_token_absolute_hit_global",
    "seq": "mi_sequence_delta", "mi_sequence": "mi_sequence_delta", "standard": "standard_sequence",
}


def parse_args():
    parser = argparse.ArgumentParser(description="TCA-GRPO training for generative document retrieval.")
    parser.add_argument("--dataset", required=True, choices=["nq", "msmarco"])
    parser.add_argument("--encoding", required=True, choices=["tu", "pq"])
    parser.add_argument("--train_data_format", choices=["auto", "qrels", "ranking"], default="auto")
    parser.add_argument("--train_queries_file")
    parser.add_argument("--train_qrels_file")
    parser.add_argument("--train_rankings_file")
    parser.add_argument("--dev_queries_file")
    parser.add_argument("--dev_qrels_file")
    parser.add_argument("--dev_rankings_file")
    parser.add_argument("--encoded_docid_path")
    parser.add_argument("--eval_docid_path")
    parser.add_argument("--pretrain_model_path")
    parser.add_argument("--checkpoint_path")
    parser.add_argument("--gold_feature_path")
    parser.add_argument("--output_dir")
    parser.add_argument("--experiment_mode", default="tca_token_absolute_hit_global")
    parser.add_argument("--eval_compare_mode", choices=["original_docid", "encoded_docid"], default="original_docid")
    parser.add_argument("--max_prompt_length", type=int)
    parser.add_argument("--max_completion_length", type=int)
    parser.add_argument("--num_generations", type=int)
    parser.add_argument("--beta", type=float)
    parser.add_argument("--num_train_epochs", type=float)
    parser.add_argument("--max_steps", type=int, default=-1)
    parser.add_argument("--max_train_samples", type=int)
    parser.add_argument("--max_eval_samples", type=int)
    parser.add_argument("--per_device_train_batch_size", type=int)
    parser.add_argument("--per_device_eval_batch_size", type=int)
    parser.add_argument("--gradient_accumulation_steps", type=int)
    parser.add_argument("--learning_rate", type=float)
    parser.add_argument("--logging_steps", type=int, default=1)
    parser.add_argument("--eval_steps", type=int)
    parser.add_argument("--save_steps", type=int)
    parser.add_argument("--report_to", default="none")
    parser.add_argument("--num_iterations", type=int)
    parser.add_argument("--eval_num_beams", type=int)
    parser.add_argument("--skip_initial_eval", action="store_true")
    parser.add_argument("--sampling_temperature", type=float, default=1.0)
    parser.add_argument("--sampling_top_p", type=float, default=1.0)
    parser.add_argument("--sampling_top_k", type=int, default=0)
    parser.add_argument("--gold_feature_batch_size", type=int, default=32)
    parser.add_argument("--rebuild_gold_features", action="store_true")
    parser.add_argument("--build_gold_features_only", action="store_true")
    parser.add_argument("--validate_only", action="store_true")
    parser.add_argument("--disable_train_constraints", action="store_true")
    parser.add_argument("--illegal_token_penalty", type=float, default=-1.0)
    parser.add_argument("--overflow_penalty", type=float, default=-0.5)
    parser.add_argument("--terminal_match_reward", type=float)
    parser.add_argument("--token_hit_global_reward", type=float, default=2.0)
    return parser.parse_args()


def apply_profile(args):
    profile = get_profile(args.dataset, args.encoding)
    defaults = {
        "train_queries_file": profile.train_queries_file, "train_qrels_file": profile.train_qrels_file,
        "train_rankings_file": profile.train_rankings_file, "dev_queries_file": profile.dev_queries_file,
        "dev_qrels_file": profile.dev_qrels_file, "dev_rankings_file": profile.dev_rankings_file,
        "encoded_docid_path": profile.encoded_docid_path, "eval_docid_path": profile.encoded_docid_path,
        "checkpoint_path": profile.checkpoint_path, "gold_feature_path": profile.gold_feature_path,
    }
    for name, value in defaults.items():
        if getattr(args, name) is None and value is not None:
            setattr(args, name, str(value))
    scalars = {
        "max_prompt_length": profile.max_prompt_length, "max_completion_length": profile.max_completion_length,
        "beta": profile.beta, "num_iterations": profile.num_iterations, "eval_steps": profile.eval_steps,
        "save_steps": profile.eval_steps, "eval_num_beams": profile.eval_num_beams,
        "terminal_match_reward": profile.terminal_match_reward,
        "num_train_epochs": profile.num_train_epochs,
        "per_device_train_batch_size": profile.per_device_train_batch_size,
        "per_device_eval_batch_size": profile.per_device_eval_batch_size,
        "gradient_accumulation_steps": profile.gradient_accumulation_steps,
        "learning_rate": profile.learning_rate,
        "num_generations": profile.num_generations,
    }
    for name, value in scalars.items():
        if getattr(args, name) is None:
            setattr(args, name, value)
    if args.train_data_format == "auto":
        args.train_data_format = profile.train_data_format
    args.experiment_mode = EXPERIMENT_ALIASES.get(args.experiment_mode.lower(), args.experiment_mode.lower())
    if args.experiment_mode not in EXPERIMENT_CONFIGS:
        raise ValueError(f"Unknown experiment_mode {args.experiment_mode!r}; choose from {sorted(EXPERIMENT_CONFIGS)}")
    return profile


def build_datasets(args, original_to_encoded):
    if args.dataset == "nq":
        train = create_train_dataset_from_qrels(
            args.train_queries_file, args.train_qrels_file, args.max_train_samples, original_to_encoded, "nq"
        )
        dev = create_eval_dataset_from_qrels(args.dev_queries_file, args.dev_qrels_file, args.max_eval_samples)
        return train, dev
    if args.train_data_format == "ranking":
        train = create_dataset_with_ranking_list(
            args.train_queries_file, args.train_rankings_file, args.max_train_samples,
            original_to_encoded_list=original_to_encoded,
        )
    else:
        train = create_dataset_from_qrels(
            args.train_queries_file, args.train_qrels_file, args.max_train_samples, original_to_encoded, "msmarco"
        )
    dev_qrels = load_qrels_for_dataset(args.dev_qrels_file, "msmarco")
    if args.dev_rankings_file:
        dev = create_dataset_with_ranking_list(
            args.dev_queries_file, args.dev_rankings_file, args.max_eval_samples,
            qrels_map=dev_qrels, original_to_encoded_list=original_to_encoded,
        )
    else:
        dev = create_dataset_from_qrels(
            args.dev_queries_file, args.dev_qrels_file, args.max_eval_samples, original_to_encoded, "msmarco"
        )
    return train, dev


def get_reward_function(scorer, name):
    return {
        "mi_token": scorer.reward_function_mi_token,
        "mi_token_absolute": scorer.reward_function_mi_token_absolute,
        "mi_token_absolute_hit_global": scorer.reward_function_mi_token_absolute_hit_global,
        "mi_sequence": scorer.reward_function_mi_sequence,
        "mi_sequence_absolute": scorer.reward_function_mi_sequence_absolute,
        "standard_sequence": scorer.reward_function_standard_sequence,
    }[name]


def main():
    args = parse_args()
    profile = apply_profile(args)
    print(args)
    require_paths(
        train_queries_file=args.train_queries_file, dev_queries_file=args.dev_queries_file,
        dev_qrels_file=args.dev_qrels_file, encoded_docid_path=args.encoded_docid_path,
        eval_docid_path=args.eval_docid_path,
        train_qrels_file=args.train_qrels_file if args.train_data_format == "qrels" else None,
        train_rankings_file=args.train_rankings_file if args.train_data_format == "ranking" else None,
        dev_rankings_file=args.dev_rankings_file if args.dataset == "msmarco" else None,
    )
    print(f"Profile: {profile.name}; train format: {args.train_data_format}")
    print(f"TRL={trl.__version__}; Transformers={transformers.__version__}; Torch={torch.__version__}")

    encoded_to_original, original_to_encoded, all_encoded = load_encoded_docids_and_create_map(
        args.encoded_docid_path, args.dataset, args.encoding
    )
    eval_encoded_to_original, _, eval_encoded = load_encoded_docids_and_create_map(
        args.eval_docid_path, args.dataset, args.encoding
    )
    append_eos = args.dataset == "nq" and args.encoding == "tu"
    docid_trie = build_partial_trie([[0] + row + ([1] if append_eos else []) for row in all_encoded])

    def normalize_prefix(sent):
        prefix = [int(token) for token in sent.tolist()]
        if args.encoding == "pq":
            while len(prefix) > 1 and prefix[0] == 0 and prefix[1] == 0:
                prefix = prefix[1:]
        return prefix

    def prefix_allowed_tokens_fn(_batch_id, sent):
        return docid_trie.get(normalize_prefix(sent)) or [1]

    eval_trie = build_partial_trie([[0] + row for row in eval_encoded])

    def eval_prefix_allowed_tokens_fn(_batch_id, sent):
        fallback = 0 if args.dataset == "nq" and args.encoding == "tu" else 1
        return eval_trie.get(normalize_prefix(sent)) or [fallback]

    train_dataset, dev_dataset = build_datasets(args, original_to_encoded)
    train_dataset = train_dataset.filter(
        lambda row: len(row["gold_docid_token_ids"]) > 0,
        desc="Filtering train examples without encodable gold DocIDs",
    )
    if len(train_dataset) == 0:
        raise ValueError("No training examples have encodable gold DocIDs.")
    print(f"Validated rows: train={len(train_dataset)}, eval={len(dev_dataset)}, docids={len(all_encoded)}")
    if args.validate_only:
        return
    if not args.output_dir and not args.build_gold_features_only:
        raise ValueError("--output_dir is required for training (run through run.sh or provide it explicitly).")
    require_paths(checkpoint_path=args.checkpoint_path)

    model, tokenizer = load_generative_retrieval_model(args)
    disable_dropout_in_model(model)
    gold_store = build_gold_feature_cache(
        model, tokenizer, train_dataset, args.gold_feature_path, args.gold_feature_batch_size,
        args.max_prompt_length, args.rebuild_gold_features,
        {"dataset": args.dataset, "encoding": args.encoding, "train_data_format": args.train_data_format,
         "train_queries_file": args.train_queries_file, "encoded_docid_path": args.encoded_docid_path,
         "checkpoint_path": args.checkpoint_path, "hidden_state_alignment": "pre_action"},
    )
    if args.build_gold_features_only:
        print(f"Built {gold_store.get('num_entries', 0)} gold feature entries at {args.gold_feature_path}")
        return

    token_level, reward_requires_hidden, reward_name = EXPERIMENT_CONFIGS[args.experiment_mode]
    scorer = RewardScorer(
        encoded_to_original, original_to_encoded, gold_store,
        args.illegal_token_penalty, args.overflow_penalty,
        args.terminal_match_reward, args.token_hit_global_reward,
        require_eos_for_exact_match=args.encoding != "pq",
    )
    eval_length_kwargs = (
        {"max_new_tokens": args.max_completion_length}
        if args.dataset == "msmarco" and args.encoding == "pq"
        else {"max_length": args.max_completion_length + (1 if args.dataset == "nq" else 0)}
    )
    config = GRPOConfig(
        disable_dropout=True, model_init_kwargs={"device_map": None, "torch_dtype": torch.float32},
        num_iterations=args.num_iterations, half_precision_backend=False, bf16=False, fp16=False,
        ddp_find_unused_parameters=False, output_dir=args.output_dir, num_train_epochs=args.num_train_epochs,
        max_steps=args.max_steps, per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps, learning_rate=args.learning_rate,
        max_grad_norm=1.0, lr_scheduler_type="cosine", warmup_steps=500,
        logging_steps=args.logging_steps, report_to=args.report_to, log_completions=False,
        eval_strategy="steps", eval_steps=args.eval_steps, save_strategy="steps", save_steps=args.save_steps,
        save_total_limit=2, load_best_model_at_end=True, metric_for_best_model="eval_R@1",
        greater_is_better=True, remove_unused_columns=False, beta=args.beta,
        num_generations=args.num_generations, max_prompt_length=args.max_prompt_length,
        max_completion_length=args.max_completion_length, seed=42,
    )
    trainer = Seq2SeqGRPOTrainer(
        train_generation_strategy="beam_search", token_level_rewards=token_level,
        reward_requires_hidden_states=reward_requires_hidden,
        prefix_allowed_tokens_fn=None if args.disable_train_constraints else prefix_allowed_tokens_fn,
        sampling_temperature=args.sampling_temperature, sampling_top_p=args.sampling_top_p,
        sampling_top_k=args.sampling_top_k, model=model, args=config,
        reward_funcs=[get_reward_function(scorer, reward_name)], train_dataset=train_dataset,
        eval_dataset=dev_dataset, processing_class=tokenizer, evaluator=evaluator(),
        encoded_key_to_original=eval_encoded_to_original,
        original_to_encoded_list=original_to_encoded,
        eval_compare_mode=args.eval_compare_mode,
        docid_decoder=get_docid_decoder(args.dataset, args.encoding),
        docid_collision_order=profile.docid_collision_order,
        eval_generation_kwargs={
            "prefix_allowed_tokens_fn": eval_prefix_allowed_tokens_fn,
            "num_beams": args.eval_num_beams, "num_return_sequences": args.eval_num_beams,
            "do_sample": False, **eval_length_kwargs,
        },
    )
    if not args.skip_initial_eval:
        trainer.evaluate()
    trainer.train()
    print(trainer.evaluate())
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    final_path = Path(args.output_dir) / "grpo_model_final.pkl"
    torch.save(trainer.accelerator.unwrap_model(trainer.model).state_dict(), final_path)
    print(f"Final model saved to {final_path}")


if __name__ == "__main__":
    main()
