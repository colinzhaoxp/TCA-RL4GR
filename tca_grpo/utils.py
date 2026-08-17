"""Shared TCA-GRPO data, model, and gold-trajectory utilities."""

import gzip
import os
from collections import defaultdict
from typing import Any, Dict, List, Optional, Set, Union

import torch
from datasets import Dataset
from tqdm.auto import tqdm
from transformers import PreTrainedModel, PreTrainedTokenizer, T5ForConditionalGeneration, T5Tokenizer, T5TokenizerFast

from trie import Trie


def smart_open(path, mode="r", encoding="utf-8"):
    if path.endswith(".gz"):
        if "b" in mode:
            return gzip.open(path, mode)
        text_mode = mode.replace("r", "rt").replace("w", "wt")
        return gzip.open(path, text_mode, encoding=encoding)
    return open(path, mode, encoding=None if "b" in mode else encoding)


def normalize_docid(docid: str, dataset: str = "nq") -> str:
    docid = str(docid).strip()
    if docid.startswith("[") and docid.endswith("]"):
        docid = docid[1:-1]
    if dataset == "msmarco":
        docid = docid.upper()
        if docid.isdigit():
            docid = f"D{docid}"
    return docid


def strip_boundary_tokens(token_ids: List[int]) -> List[int]:
    normalized = [int(x) for x in token_ids]
    while normalized and normalized[0] in (0, 1):
        normalized = normalized[1:]
    while normalized and normalized[-1] in (0, 1):
        normalized = normalized[:-1]
    return normalized


def convert_token_ids_to_key(token_ids: List[int]) -> str:
    clean_ids = strip_boundary_tokens(token_ids)
    if not clean_ids:
        return ""
    return ",".join(str(int(token)) for token in clean_ids) + ",1"


def docid2string_nq(ids: List[int]) -> str:
    return ",".join(str(int(x)) for x in ids if int(x) not in (0, 1))


def docid2string_msmarco(ids: List[int]) -> str:
    """Decode TU ids exactly as stored, including the first EOS token."""
    result = []
    for token in (int(x) for x in ids):
        if token == 0:
            continue
        result.append(token)
        if token == 1:
            break
    return ",".join(str(token) for token in result)


def docid2string_msmarco_pq(ids: List[int]) -> str:
    return ",".join(str(token) for token in strip_boundary_tokens(ids))


def get_docid_decoder(dataset: str, encoding: str):
    if dataset == "nq":
        return docid2string_nq
    if encoding == "tu":
        return docid2string_msmarco
    return docid2string_msmarco_pq


def encoded_docid_to_eval_key(token_ids: List[int]) -> str:
    return ",".join(str(int(x)) for x in strip_boundary_tokens(token_ids))


def original_docid_to_eval_key(
    original_docid: str,
    original_to_encoded_list: Dict[str, List[int]],
) -> str:
    encoded = original_to_encoded_list.get(normalize_docid(original_docid), [])
    return encoded_docid_to_eval_key(encoded)


def safe_lookup(
    key: str,
    table: Dict[str, Union[str, List[str]]],
    fallback: bool = False,
    alt_key: Optional[str] = None,
) -> List[str]:
    def to_list(value):
        if isinstance(value, list):
            return value
        return [value]

    if key in table:
        return to_list(table[key])
    if fallback and alt_key is not None and alt_key in table:
        return to_list(table[alt_key])
    return []


def build_partial_trie(sequences_chunk):
    return Trie(sequences_chunk)


def load_tokenizer_with_fallback(model_path: str):
    for tokenizer_cls, kwargs in (
        (T5TokenizerFast, {}),
        (T5Tokenizer, {"legacy": False}),
        (T5Tokenizer, {"legacy": True}),
    ):
        try:
            tokenizer = tokenizer_cls.from_pretrained(model_path, **kwargs)
            print(f"Successfully loaded {tokenizer_cls.__name__} from {model_path}")
            return tokenizer
        except Exception as exc:
            print(f"{tokenizer_cls.__name__} load failed with {kwargs}: {exc}")
    raise RuntimeError(f"All tokenizer loading strategies failed for {model_path}")


def max_docid_token_id_from_files(*paths: Optional[str]) -> int:
    max_token_id = -1
    for path in paths:
        if not path or not os.path.exists(path):
            continue
        with smart_open(path, "r", encoding="utf-8") as handle:
            for line in handle:
                parts = line.rstrip("\n").split("\t")
                if len(parts) != 2:
                    continue
                for token in parts[1].split(","):
                    if token:
                        max_token_id = max(max_token_id, int(token))
    return max_token_id


def align_model_embeddings_with_tokenizer(model: T5ForConditionalGeneration, tokenizer, max_allowed_id: int):
    current_size = model.get_input_embeddings().num_embeddings
    tokenizer_size = len(tokenizer)
    if tokenizer_size < current_size:
        tokenizer.add_tokens(
            [f"<extra_token_{index}>" for index in range(current_size - tokenizer_size)]
        )
        tokenizer_size = len(tokenizer)
        print(f"Tokenizer padded to the model vocabulary: {tokenizer_size}")
    if max_allowed_id >= tokenizer_size:
        raise ValueError(
            f"Docid token id {max_allowed_id} is outside tokenizer vocab size {tokenizer_size}. "
            "Check the docid file and tokenizer checkpoint."
        )
    if current_size < tokenizer_size:
        print(f"Expanding token embeddings: {current_size} -> {tokenizer_size}")
        model.resize_token_embeddings(tokenizer_size)
        if hasattr(model, "tie_weights"):
            model.tie_weights()

    sanity = {
        "model.config.vocab_size": int(model.config.vocab_size),
        "tokenizer_size": int(len(tokenizer)),
        "input_embeddings.num_embeddings": int(model.get_input_embeddings().num_embeddings),
        "lm_head.shape": tuple(model.lm_head.weight.shape),
        "max_allowed_id_from_docids": int(max_allowed_id),
    }
    print(f"Model/tokenizer sanity: {sanity}")
    return model


def load_generative_retrieval_model(args):
    tokenizer = load_tokenizer_with_fallback(args.checkpoint_path)
    model = T5ForConditionalGeneration.from_pretrained(
        args.checkpoint_path,
        torch_dtype=torch.float32,
        device_map=None,
        low_cpu_mem_usage=False,
    )
    max_allowed_id = max_docid_token_id_from_files(
        getattr(args, "encoded_docid_path", None),
        getattr(args, "eval_docid_path", None),
    )
    model = align_model_embeddings_with_tokenizer(model, tokenizer, max_allowed_id)
    return model, tokenizer


def load_query_texts(path: str) -> Dict[str, str]:
    mapping = {}
    with smart_open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.rstrip("\n").split("\t", 1)
            if len(parts) == 2:
                mapping[parts[0]] = parts[1]
    return mapping


def choose_gold_docid(
    docids: List[str],
    original_to_encoded_list: Optional[Dict[str, List[int]]] = None,
) -> Optional[str]:
    normalized = [normalize_docid(docid) for docid in docids if docid]
    if not normalized:
        return None
    if original_to_encoded_list is None:
        return normalized[0]
    for docid in normalized:
        if docid in original_to_encoded_list:
            return docid
    return normalized[0]


def load_qrels(path: str) -> Dict[str, Set[str]]:
    return load_qrels_for_dataset(path, dataset="nq")


def load_qrels_for_dataset(path: str, dataset: str) -> Dict[str, Set[str]]:
    qrels = defaultdict(set)
    with smart_open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.strip().split()
            if len(parts) == 4:
                qid, _, docid, rel = parts
            else:
                parts = line.strip().split("\t")
                if len(parts) != 4:
                    continue
                qid, _, docid, rel = parts
            if int(rel) > 0:
                qrels[qid].add(normalize_docid(docid, dataset))
    return qrels


def create_eval_dataset_from_qrels(
    queries_path: str,
    qrels_path: str,
    max_samples: Optional[int] = None,
):
    queries_dict = load_query_texts(queries_path)
    qrels_map = load_qrels(qrels_path)
    data_list = []

    for qid, prompt in tqdm(queries_dict.items(), desc=f"Building eval dataset from {os.path.basename(queries_path)}"):
        ground_truth = list(qrels_map.get(qid, set()))
        if not ground_truth:
            continue
        data_list.append(
            {
                "prompt": prompt,
                "qid": qid,
                "ground_truth_original_docids": ground_truth,
            }
        )
        if max_samples is not None and len(data_list) >= max_samples:
            break

    if not data_list:
        raise ValueError(f"No valid eval samples were created from {queries_path} and {qrels_path}.")
    return Dataset.from_list(data_list)


def create_train_dataset_from_qrels(
    queries_path: str,
    qrels_path: str,
    max_samples: Optional[int] = None,
    original_to_encoded_list: Optional[Dict[str, List[int]]] = None,
    dataset: str = "nq",
):
    queries_dict = load_query_texts(queries_path)
    qrels_map = load_qrels_for_dataset(qrels_path, dataset)
    data_list = []

    for qid, prompt in tqdm(queries_dict.items(), desc=f"Building train dataset from {os.path.basename(qrels_path)}"):
        relevant_docids = list(qrels_map.get(qid, set()))
        if not relevant_docids:
            continue
        gold_docid = choose_gold_docid(relevant_docids, original_to_encoded_list)
        data_list.append(
            {
                "prompt": prompt,
                "qid": qid,
                "relevant_docid_set": list(set(relevant_docids)),
                "gold_docid": gold_docid or "",
                "gold_docid_token_ids": (
                    list(original_to_encoded_list.get(gold_docid, []))
                    if original_to_encoded_list is not None and gold_docid is not None
                    else []
                ),
            }
        )
        if max_samples is not None and len(data_list) >= max_samples:
            break

    if not data_list:
        raise ValueError(f"No valid train samples were created from {queries_path} and {qrels_path}.")
    return Dataset.from_list(data_list)


def create_dataset_from_qrels(
    queries_path: str,
    qrels_path: str,
    max_samples: Optional[int] = None,
    original_to_encoded_list: Optional[Dict[str, List[int]]] = None,
    dataset: str = "msmarco",
):
    queries = load_query_texts(queries_path)
    qrels = load_qrels_for_dataset(qrels_path, dataset)
    rows = []
    for qid, prompt in tqdm(queries.items(), desc=f"Creating dataset from {os.path.basename(qrels_path)}"):
        docids = sorted(qrels.get(qid, set()), key=lambda value: int("".join(c for c in value if c.isdigit()) or 0))
        if not docids:
            continue
        item = {"prompt": prompt, "qid": qid, "ground_truth_original_docids": docids}
        if original_to_encoded_list is not None:
            item["ground_truth_encoded_docids"] = [
                encoded_docid_to_eval_key(original_to_encoded_list[docid])
                for docid in docids
                if docid in original_to_encoded_list
            ]
            gold_docid = choose_gold_docid(docids, original_to_encoded_list)
            item.update(
                relevant_docid_set=docids,
                gold_docid=gold_docid or "",
                gold_docid_token_ids=list(original_to_encoded_list.get(gold_docid, [])) if gold_docid else [],
            )
        rows.append(item)
        if max_samples is not None and len(rows) >= max_samples:
            break
    if not rows:
        raise ValueError(f"No valid samples were created from {queries_path} and {qrels_path}.")
    return Dataset.from_list(rows)


def create_dataset_with_ranking_list(
    queries_path: str,
    rankings_path: str,
    max_samples: Optional[int] = None,
    qrels_map: Optional[Dict[str, Set[str]]] = None,
    original_to_encoded_list: Optional[Dict[str, List[int]]] = None,
):
    queries = load_query_texts(queries_path)
    rows = []
    with smart_open(rankings_path, "r", encoding="utf-8") as handle:
        next(handle, None)
        for line in tqdm(handle, desc=f"Processing {os.path.basename(rankings_path)}"):
            parts = line.rstrip("\n").split("\t")
            if len(parts) != 3:
                continue
            qid, relevant_raw, ranked_raw = parts
            prompt = queries.get(qid)
            if not prompt:
                continue
            item = {"prompt": prompt, "qid": qid}
            if qrels_map is None:
                relevant = [normalize_docid(docid, "msmarco") for docid in relevant_raw.split(",") if docid]
                gold_docid = choose_gold_docid(relevant, original_to_encoded_list)
                item.update(
                    relevant_docid_set=list(set(relevant)),
                    top_100_docids=[normalize_docid(docid, "msmarco") for docid in ranked_raw.split(",")[:100]],
                    gold_docid=gold_docid or "",
                    gold_docid_token_ids=list(original_to_encoded_list.get(gold_docid, [])) if original_to_encoded_list is not None and gold_docid else [],
                )
            else:
                truth = list(qrels_map.get(qid, set()))
                item["ground_truth_original_docids"] = truth
                if original_to_encoded_list is not None:
                    item["ground_truth_encoded_docids"] = [
                        encoded_docid_to_eval_key(original_to_encoded_list[docid])
                        for docid in truth
                        if docid in original_to_encoded_list
                    ]
            rows.append(item)
            if max_samples is not None and len(rows) >= max_samples:
                break
    if not rows:
        raise ValueError(f"No valid samples were created from {queries_path} and {rankings_path}.")
    return Dataset.from_list(rows)


def load_encoded_docids_and_create_map(path: str, dataset: str = "nq", encoding: str = "pq"):
    encoded_key_to_original = {}
    original_to_encoded_list = {}
    all_encoded_sequences = []

    with open(path, "r", encoding="utf-8") as handle:
        for line in tqdm(handle, desc="Loading encoded docIDs"):
            parts = line.rstrip("\n").split("\t")
            if len(parts) != 2:
                continue

            original_docid = normalize_docid(parts[0], dataset)
            raw_token_ids = [int(x) for x in parts[1].split(",") if x]
            encoded_list = raw_token_ids if dataset == "msmarco" else strip_boundary_tokens(raw_token_ids)
            if not encoded_list:
                continue

            if dataset == "msmarco" and encoding == "tu":
                encoded_key = ",".join(str(token) for token in encoded_list)
            else:
                encoded_key = ",".join(str(token) for token in strip_boundary_tokens(encoded_list))
            existing_value = encoded_key_to_original.get(encoded_key)
            if existing_value is None:
                encoded_key_to_original[encoded_key] = original_docid
            elif isinstance(existing_value, list):
                existing_value.append(original_docid)
            else:
                encoded_key_to_original[encoded_key] = [existing_value, original_docid]

            original_to_encoded_list[original_docid] = encoded_list
            all_encoded_sequences.append(encoded_list)

    return encoded_key_to_original, original_to_encoded_list, all_encoded_sequences


def disable_dropout_in_model(model: torch.nn.Module):
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
        if hasattr(module, "dropout") and isinstance(module.dropout, float):
            module.dropout = 0.0
        if hasattr(module, "dropout_rate") and isinstance(module.dropout_rate, float):
            module.dropout_rate = 0.0
        if hasattr(module, "attention_dropout") and isinstance(module.attention_dropout, float):
            module.attention_dropout = 0.0
    if hasattr(model, "config") and hasattr(model.config, "dropout_rate"):
        model.config.dropout_rate = 0.0


def build_gold_feature_cache(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    dataset: Dataset,
    output_path: str,
    batch_size: int = 32,
    max_prompt_length: int = 64,
    force_rebuild: bool = False,
    cache_metadata: Optional[Dict[str, Any]] = None,
):
    model_vocab_size = int(model.get_input_embeddings().num_embeddings)
    tokenizer_size = int(len(tokenizer))
    if os.path.exists(output_path) and not force_rebuild:
        print(f"Loading cached gold features from {output_path}")
        payload = torch.load(output_path, map_location="cpu")
        if (
            payload.get("model_vocab_size") == model_vocab_size
            and payload.get("tokenizer_size") == tokenizer_size
            and payload.get("cache_metadata") == (cache_metadata or {})
        ):
            return payload
        print(
            "Gold feature cache metadata does not match current model/tokenizer; "
            f"rebuilding cache. cache_model_vocab={payload.get('model_vocab_size')} "
            f"cache_tokenizer={payload.get('tokenizer_size')} "
            f"cache_metadata={payload.get('cache_metadata')} "
            f"current_model_vocab={model_vocab_size} current_tokenizer={tokenizer_size} "
            f"current_metadata={cache_metadata or {}}"
        )

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    model_device = next(model.parameters()).device
    was_training = model.training
    model.eval()

    ordered_rows = prepare_gold_feature_rows(dataset)
    feature_entries = build_gold_feature_entries(
        model=model,
        tokenizer=tokenizer,
        rows=ordered_rows,
        batch_size=batch_size,
        max_prompt_length=max_prompt_length,
        device=model_device,
    )
    payload = create_gold_feature_payload(
        feature_entries,
        model_vocab_size=model_vocab_size,
        tokenizer_size=tokenizer_size,
        cache_metadata=cache_metadata or {},
    )
    torch.save(payload, output_path)

    if was_training:
        model.train()

    print(f"Saved {len(feature_entries)} gold feature entries to {output_path}")
    return payload


def prepare_gold_feature_rows(dataset: Dataset) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for example in dataset:
        gold_docid = example.get("gold_docid", "")
        gold_tokens = example.get("gold_docid_token_ids", [])
        if gold_docid and gold_tokens:
            rows.append(
                {
                    "qid": str(example["qid"]),
                    "prompt": example["prompt"],
                    "gold_docid": gold_docid,
                    "gold_token_ids": list(gold_tokens),
                }
            )

    deduped_rows: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        deduped_rows.setdefault(row["qid"], row)
    return list(deduped_rows.values())


def build_gold_feature_entries(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    rows: List[Dict[str, Any]],
    batch_size: int,
    max_prompt_length: int,
    device: torch.device,
    progress_desc: str = "Building gold feature cache",
) -> Dict[str, Dict[str, Any]]:
    feature_entries: Dict[str, Dict[str, Any]] = {}
    decoder_start = model.config.decoder_start_token_id

    for start in tqdm(range(0, len(rows), batch_size), desc=progress_desc):
        batch_rows = rows[start : start + batch_size]
        if not batch_rows:
            continue

        prompts = [row["prompt"] for row in batch_rows]
        gold_token_lists = [row["gold_token_ids"] for row in batch_rows]

        encoder_inputs = tokenizer(
            text=prompts,
            padding=True,
            truncation=True,
            max_length=max_prompt_length,
            return_tensors="pt",
        )
        encoder_inputs = {key: value.to(device) for key, value in encoder_inputs.items()}

        max_gold_len = max(len(tokens) for tokens in gold_token_lists)
        labels = torch.full(
            (len(batch_rows), max_gold_len),
            tokenizer.pad_token_id,
            dtype=torch.long,
            device=device,
        )
        for row_idx, token_ids in enumerate(gold_token_lists):
            labels[row_idx, : len(token_ids)] = torch.tensor(token_ids, dtype=torch.long, device=device)

        decoder_input_ids = labels.new_full(labels.shape, tokenizer.pad_token_id)
        decoder_input_ids[:, 0] = decoder_start
        if labels.size(1) > 1:
            decoder_input_ids[:, 1:] = labels[:, :-1]

        decoder_attention_mask = torch.zeros_like(decoder_input_ids)
        for row_idx, token_ids in enumerate(gold_token_lists):
            decoder_attention_mask[row_idx, : len(token_ids)] = 1

        with torch.no_grad():
            outputs = model(
                input_ids=encoder_inputs["input_ids"],
                attention_mask=encoder_inputs["attention_mask"],
                decoder_input_ids=decoder_input_ids,
                decoder_attention_mask=decoder_attention_mask,
                output_hidden_states=True,
                use_cache=False,
            )

        final_hidden = outputs.decoder_hidden_states[-1].detach().cpu()
        for row_idx, row in enumerate(batch_rows):
            gold_len = len(row["gold_token_ids"])
            feature_entries[row["qid"]] = {
                "qid": row["qid"],
                "gold_docid": row["gold_docid"],
                "gold_token_ids": list(row["gold_token_ids"]),
                "gold_hidden_states": final_hidden[row_idx, :gold_len].clone(),
            }

    return feature_entries


def create_gold_feature_payload(
    feature_entries: Dict[str, Dict[str, Any]],
    model_vocab_size: Optional[int] = None,
    tokenizer_size: Optional[int] = None,
    cache_metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "version": 1,
        "num_entries": len(feature_entries),
        "model_vocab_size": model_vocab_size,
        "tokenizer_size": tokenizer_size,
        "cache_metadata": cache_metadata or {},
        "hidden_size": int(next(iter(feature_entries.values()))["gold_hidden_states"].size(-1))
        if feature_entries
        else 0,
        "entries": feature_entries,
    }
