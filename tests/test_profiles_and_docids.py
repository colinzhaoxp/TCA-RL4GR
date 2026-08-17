import importlib.util
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


def load_module(module_name: str):
    source_dir = ROOT / "tca_grpo"
    sys.path.insert(0, str(source_dir))
    try:
        spec = importlib.util.spec_from_file_location(
            f"tca_grpo_{module_name}", source_dir / f"{module_name}.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.pop(0)


def test_available_profiles_keep_dataset_specific_defaults():
    profiles = load_module("profiles")
    nq = profiles.get_profile("nq", "pq")
    msmarco = profiles.get_profile("msmarco", "tu")
    nq_tu = profiles.get_profile("nq", "tu")
    msmarco_pq = profiles.get_profile("msmarco", "pq")

    assert nq.train_data_format == "qrels"
    assert nq.max_prompt_length == 64
    assert nq.max_completion_length == 24
    assert nq.encoded_docid_path.name == "pq_nq_docids.txt"
    assert nq.beta == 0.0
    assert nq.num_train_epochs == 4.0
    assert nq.per_device_train_batch_size == 256
    assert nq.gradient_accumulation_steps == 1
    assert nq.num_generations == 8
    assert nq.docid_collision_order == "preserve"
    assert nq.name == "nq-pq"
    assert msmarco.train_data_format == "ranking"
    assert msmarco.max_prompt_length == 32
    assert msmarco.max_completion_length == 100
    assert msmarco.encoded_docid_path.name == "tu_msmarco_docids.txt"
    assert msmarco.beta == 0.01
    assert msmarco.num_train_epochs == 4.0
    assert msmarco.per_device_train_batch_size == 256
    assert msmarco.gradient_accumulation_steps == 1
    assert msmarco.num_generations == 8
    assert msmarco.docid_collision_order == "sorted"
    assert msmarco.name == "ms-tu"
    assert nq_tu.beta == 0.01
    assert msmarco_pq.beta == 0.0


def test_dataset_specific_docid_decoders():
    utils = load_module("utils")

    assert utils.get_docid_decoder("nq", "pq")([0, 12, 13, 1]) == "12,13"
    assert utils.get_docid_decoder("msmarco", "tu")([0, 12, 13, 1, 99]) == "12,13,1"
    assert utils.get_docid_decoder("msmarco", "pq")([0, 12, 13, 1]) == "12,13"


def test_pq_and_tu_exact_match_rules_are_preserved():
    rewarder = load_module("rewarder")
    mapping = {"doc": [12, 13]}
    pq = rewarder.RewardScorer({}, mapping, require_eos_for_exact_match=False)
    tu = rewarder.RewardScorer({}, mapping, require_eos_for_exact_match=True)

    assert pq._is_exact_match([12, 13], [12, 13])
    assert tu._is_exact_match([12, 13, 1], [12, 13, 1])
    assert not tu._is_exact_match([12, 13], [12, 13, 1])


def test_paper_experiment_name_keeps_the_validated_reward_logic():
    train_grpo = load_module("train_grpo")

    assert train_grpo.EXPERIMENT_CONFIGS["tca_token_absolute_hit_global"] == (
        True,
        True,
        "mi_token_absolute_hit_global",
    )
    assert train_grpo.EXPERIMENT_ALIASES["tca"] == "tca_token_absolute_hit_global"
