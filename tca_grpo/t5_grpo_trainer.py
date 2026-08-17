"""Sequence-to-sequence TCA-GRPO trainer shared by all data profiles."""

from typing import Dict, List, Optional

import torch
from accelerate import logging
from datasets import Dataset
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from trl.extras.profiling import profiling_context
from trl.models.utils import disable_gradient_checkpointing, unwrap_model_for_generation
from trl.trainer.grpo_trainer import (
    GRPOTrainer,
    entropy_from_logits,
    gather_object,
    pad,
    selective_log_softmax,
)

from utils import docid2string_nq, safe_lookup


logger = logging.get_logger(__name__)


def simple_collate_fn(batch):
    return batch


class Seq2SeqGRPOTrainer(GRPOTrainer):
    def __init__(
        self,
        *,
        train_generation_strategy: str = "beam_search",
        token_level_rewards: bool = False,
        reward_requires_hidden_states: bool = False,
        prefix_allowed_tokens_fn=None,
        evaluator=None,
        encoded_key_to_original=None,
        original_to_encoded_list=None,
        eval_compare_mode: str = "original_docid",
        docid_decoder=None,
        docid_collision_order: str = "preserve",
        eval_generation_kwargs=None,
        sampling_temperature: float = 1.0,
        sampling_top_p: float = 1.0,
        sampling_top_k: int = 0,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.train_generation_strategy = train_generation_strategy
        self.beam_search = train_generation_strategy == "beam_search"
        self.token_level_rewards = token_level_rewards
        self.reward_requires_hidden_states = reward_requires_hidden_states
        self.prefix_allowed_tokens_fn = prefix_allowed_tokens_fn
        self.evaluator = evaluator
        self.encoded_key_to_original = encoded_key_to_original
        self.original_to_encoded_list = original_to_encoded_list or {}
        self.eval_compare_mode = eval_compare_mode
        self.docid_decoder = docid_decoder or docid2string_nq
        if docid_collision_order not in {"preserve", "sorted"}:
            raise ValueError(f"Unsupported DocID collision order: {docid_collision_order}")
        self.docid_collision_order = docid_collision_order
        self.eval_generation_kwargs = eval_generation_kwargs or {}
        self.sampling_temperature = sampling_temperature
        self.sampling_top_p = sampling_top_p
        self.sampling_top_k = sampling_top_k

    def _get_per_token_logps_and_entropies(
        self,
        model,
        input_ids,
        attention_mask,
        logits_to_keep,
        batch_size=None,
        compute_entropy=False,
        return_hidden_states=False,
        **kwargs,
    ):
        decoder_input_ids = kwargs.pop("decoder_input_ids", None)
        decoder_attention_mask = kwargs.pop("decoder_attention_mask", None)
        target_ids = kwargs.get("completion_ids_for_logps")

        if decoder_input_ids is None:
            raise ValueError("Seq2SeqGRPOTrainer requires decoder_input_ids.")

        batch_size = batch_size or input_ids.size(0)
        all_logps = []
        all_entropies = []
        all_hidden_states = []

        for start in range(0, input_ids.size(0), batch_size):
            end = start + batch_size
            model_inputs = {
                "input_ids": input_ids[start:end],
                "attention_mask": attention_mask[start:end],
                "decoder_input_ids": decoder_input_ids[start:end],
                "use_cache": False,
            }
            if decoder_attention_mask is not None:
                model_inputs["decoder_attention_mask"] = decoder_attention_mask[start:end]
            if return_hidden_states:
                model_inputs["output_hidden_states"] = True

            outputs = model(**model_inputs)
            logits = outputs.logits[:, -logits_to_keep:, :]
            logits = logits / self.temperature

            if target_ids is not None:
                target_batch = target_ids[start:end]
            else:
                target_batch = decoder_input_ids[start:end, 1:]
                target_batch = target_batch[:, -logits_to_keep:]

            logps = selective_log_softmax(logits, target_batch)
            all_logps.append(logps)

            if compute_entropy:
                with torch.no_grad():
                    all_entropies.append(entropy_from_logits(logits))
            if return_hidden_states:
                all_hidden_states.append(outputs.decoder_hidden_states[-1][:, -logits_to_keep:, :].detach())

        logps = torch.cat(all_logps, dim=0)
        entropies = torch.cat(all_entropies, dim=0) if compute_entropy else None
        hidden_states = torch.cat(all_hidden_states, dim=0) if return_hidden_states else None
        return logps, entropies, hidden_states

    def _build_decoder_input_ids(self, completion_ids):
        model = self.accelerator.unwrap_model(self.model)
        decoder_start = model.config.decoder_start_token_id
        start_tokens = completion_ids.new_full((completion_ids.size(0), 1), decoder_start)
        return torch.cat([start_tokens, completion_ids[:, :-1]], dim=1)

    def _generate_and_score_completions(self, inputs):
        device = self.accelerator.device
        mode = "train" if self.model.training else "eval"
        prompts = [sample["prompt"] for sample in inputs]

        (
            prompt_ids_list,
            completion_ids_list,
            _tool_mask_list,
            completions,
            num_items_in_batch,
            _sampling_per_token_logps_list,
            _extra_fields,
        ) = self._generate(prompts)

        prompt_ids = [torch.tensor(ids, device=device, dtype=torch.long) for ids in prompt_ids_list]
        prompt_mask = [torch.ones_like(ids, dtype=torch.long) for ids in prompt_ids]
        prompt_ids = pad(prompt_ids, padding_value=self.pad_token_id, padding_side="right")
        prompt_mask = pad(prompt_mask, padding_value=0, padding_side="right")

        completion_ids = [torch.tensor(ids, device=device, dtype=torch.long) for ids in completion_ids_list]
        completion_mask = [torch.ones_like(ids, dtype=torch.long) for ids in completion_ids]
        completion_ids = pad(completion_ids, padding_value=self.pad_token_id, padding_side="right")
        completion_mask = pad(completion_mask, padding_value=0, padding_side="right")

        if self.mask_truncated_completions:
            eos_and_pad = [self.eos_token_id, self.pad_token_id]
            is_truncated = torch.tensor(
                [ids[-1] not in eos_and_pad for ids in completion_ids_list],
                device=device,
                dtype=torch.bool,
            )
            completion_mask = completion_mask * (~is_truncated).unsqueeze(1).long()

        local_bsz = completion_ids.size(0)
        local_seq_len = completion_ids.size(1)
        hard_max_len = self.max_completion_length

        def pad_or_truncate(tensor, target_len, pad_value):
            current_len = tensor.size(1)
            if current_len < target_len:
                pad_tensor = torch.full(
                    (tensor.size(0), target_len - current_len),
                    pad_value,
                    dtype=tensor.dtype,
                    device=tensor.device,
                )
                return torch.cat([tensor, pad_tensor], dim=1)
            return tensor[:, :target_len]

        fixed_completion_mask = pad_or_truncate(completion_mask, hard_max_len, 0)

        decoder_input_ids = self._build_decoder_input_ids(completion_ids)
        decoder_attention_mask = torch.cat(
            [
                torch.ones((local_bsz, 1), dtype=torch.long, device=device),
                completion_mask[:, :-1],
            ],
            dim=1,
        )

        logits_to_keep = completion_ids.size(1)
        batch_size = (
            self.args.per_device_train_batch_size
            if mode == "train"
            else self.args.per_device_eval_batch_size
        )

        with torch.no_grad(), disable_gradient_checkpointing(
            self.model, self.args.gradient_checkpointing_kwargs
        ):
            old_per_token_logps, _, completion_hidden_states = self._get_per_token_logps_and_entropies(
                self.model,
                prompt_ids,
                prompt_mask,
                logits_to_keep,
                batch_size=batch_size,
                return_hidden_states=self.reward_requires_hidden_states,
                decoder_input_ids=decoder_input_ids,
                decoder_attention_mask=decoder_attention_mask,
                completion_ids_for_logps=completion_ids,
            )

            if self.beta != 0.0:
                if self.ref_model is not None:
                    ref_per_token_logps, _, _ = self._get_per_token_logps_and_entropies(
                        self.ref_model,
                        prompt_ids,
                        prompt_mask,
                        logits_to_keep,
                        batch_size=batch_size,
                        decoder_input_ids=decoder_input_ids,
                        decoder_attention_mask=decoder_attention_mask,
                        completion_ids_for_logps=completion_ids,
                    )
                else:
                    with self.accelerator.unwrap_model(self.model).disable_adapter():
                        ref_per_token_logps, _, _ = self._get_per_token_logps_and_entropies(
                            self.model,
                            prompt_ids,
                            prompt_mask,
                            logits_to_keep,
                            batch_size=batch_size,
                            decoder_input_ids=decoder_input_ids,
                            decoder_attention_mask=decoder_attention_mask,
                            completion_ids_for_logps=completion_ids,
                        )
            else:
                ref_per_token_logps = None

        prompts_text = self.processing_class.batch_decode(prompt_ids, skip_special_tokens=True)
        completions_text = self.processing_class.batch_decode(completion_ids, skip_special_tokens=True)
        rewards_per_func = self._calculate_rewards(
            inputs,
            prompts,
            completions,
            completion_ids_list,
            completion_hidden_states=completion_hidden_states,
            fixed_completion_mask=fixed_completion_mask,
        )

        num_generations = self.num_generations if mode == "train" else self.num_generations_eval

        if self.token_level_rewards:
            from accelerate.utils import gather as accel_gather

            global_mask = accel_gather(fixed_completion_mask).float()
            reward_weights = self.reward_weights.to(device).view(1, -1, 1)
            rewards = (rewards_per_func * reward_weights).nansum(dim=1)
            rewards = rewards * global_mask

            global_batch_size = rewards.size(0)
            if global_batch_size % num_generations != 0:
                raise ValueError(
                    f"Global batch size ({global_batch_size}) is not divisible by "
                    f"num_generations ({num_generations})."
                )

            num_groups = global_batch_size // num_generations
            grouped_rewards = rewards.view(num_groups, num_generations, hard_max_len)
            grouped_mask = global_mask.view(num_groups, num_generations, hard_max_len)

            valid_counts = grouped_mask.sum(dim=1)
            reward_sums = grouped_rewards.sum(dim=1)
            mean_grouped_rewards = reward_sums / valid_counts.clamp(min=1.0)
            mean_expanded = mean_grouped_rewards.repeat_interleave(num_generations, dim=0)
            advantages = (rewards - mean_expanded) * global_mask

            if self.scale_rewards in ["group", "none"]:
                centered = (grouped_rewards - mean_grouped_rewards.unsqueeze(1)) * grouped_mask
                var_grouped = (centered ** 2).sum(dim=1) / valid_counts.clamp(min=1.0)
                std_grouped = torch.sqrt(var_grouped + 1e-8)
                std_expanded = std_grouped.repeat_interleave(num_generations, dim=0)
            elif self.scale_rewards == "batch":
                active_rewards = rewards[global_mask > 0]
                batch_std = (
                    active_rewards.std(unbiased=False)
                    if active_rewards.numel() > 1
                    else torch.tensor(1.0, device=device)
                )
                std_expanded = batch_std.expand_as(rewards)
            else:
                raise ValueError(f"Invalid scale_rewards: {self.scale_rewards}")

            is_std_zero = torch.isclose(std_expanded, torch.zeros_like(std_expanded))
            if self.scale_rewards != "none":
                advantages = advantages / (std_expanded + 1e-8)
            advantages = advantages * global_mask

            process_slice = slice(
                self.accelerator.process_index * local_bsz,
                (self.accelerator.process_index + 1) * local_bsz,
            )
            local_advantages = advantages[process_slice, :local_seq_len]

            for reward_idx, reward_func_name in enumerate(self.reward_func_names):
                func_rewards = rewards_per_func[:, reward_idx, :]
                func_masked_mean = (func_rewards * global_mask).sum() / global_mask.sum().clamp(min=1.0)
                self._metrics[mode][f"rewards/{reward_func_name}/mean"].append(func_masked_mean.item())

            masked_reward_mean = rewards.sum() / global_mask.sum().clamp(min=1.0)
            masked_std_mean = (std_expanded * global_mask).sum() / global_mask.sum().clamp(min=1.0)
        else:
            rewards = (rewards_per_func * self.reward_weights.to(device).unsqueeze(0)).nansum(dim=1)
            if rewards.dim() > 1:
                rewards = rewards.squeeze(-1)

            global_batch_size = rewards.size(0)
            if global_batch_size % num_generations != 0:
                raise ValueError(
                    f"Global batch size ({global_batch_size}) is not divisible by "
                    f"num_generations ({num_generations})."
                )

            grouped_rewards = rewards.view(-1, num_generations)
            mean_grouped_rewards = grouped_rewards.mean(dim=1).repeat_interleave(num_generations, dim=0)
            advantages = rewards - mean_grouped_rewards

            if self.scale_rewards in ["group", "none"]:
                std_grouped = grouped_rewards.std(dim=1, unbiased=False)
                std_expanded = std_grouped.repeat_interleave(num_generations, dim=0)
            elif self.scale_rewards == "batch":
                std_expanded = rewards.std(unbiased=False).expand_as(rewards)
            else:
                raise ValueError(f"Invalid scale_rewards: {self.scale_rewards}")

            is_std_zero = torch.isclose(std_expanded, torch.zeros_like(std_expanded))
            if self.scale_rewards != "none":
                advantages = advantages / (std_expanded + 1e-8)

            process_slice = slice(
                self.accelerator.process_index * local_bsz,
                (self.accelerator.process_index + 1) * local_bsz,
            )
            local_advantages = advantages[process_slice]

            for reward_idx, reward_func_name in enumerate(self.reward_func_names):
                self._metrics[mode][f"rewards/{reward_func_name}/mean"].append(
                    torch.nanmean(rewards_per_func[:, reward_idx]).item()
                )

            masked_reward_mean = rewards.mean()
            masked_std_mean = std_expanded.mean()

        self._metrics[mode]["reward"].append(masked_reward_mean.item())
        self._metrics[mode]["reward_std"].append(masked_std_mean.item())
        self._metrics[mode]["frac_reward_zero_std"].append(is_std_zero.float().mean().item())

        self._logs["prompt"].extend(gather_object(prompts_text))
        self._logs["completion"].extend(gather_object(completions_text))
        for reward_idx, name in enumerate(self.reward_func_names):
            self._logs["rewards"][name].extend(rewards_per_func[:, reward_idx].tolist())
        self._logs["advantages"].extend(advantages.tolist())

        output = {
            "prompt_ids": prompt_ids,
            "prompt_mask": prompt_mask,
            "completion_ids": completion_ids,
            "completion_mask": completion_mask,
            "decoder_input_ids": decoder_input_ids,
            "decoder_attention_mask": decoder_attention_mask,
            "advantages": local_advantages,
            "num_items_in_batch": num_items_in_batch,
        }
        if old_per_token_logps is not None:
            output["old_per_token_logps"] = old_per_token_logps
        if ref_per_token_logps is not None:
            output["ref_per_token_logps"] = ref_per_token_logps
        return output

    def _compute_loss(self, model, inputs):
        prompt_ids = inputs["prompt_ids"]
        prompt_mask = inputs["prompt_mask"]
        completion_ids = inputs["completion_ids"]
        completion_mask = inputs["completion_mask"]
        decoder_input_ids = inputs["decoder_input_ids"]
        decoder_attention_mask = inputs["decoder_attention_mask"]
        logits_to_keep = completion_ids.size(1)

        per_token_logps, entropies = self._get_per_token_logps_and_entropies(
            model,
            prompt_ids,
            prompt_mask,
            logits_to_keep,
            compute_entropy=True,
            decoder_input_ids=decoder_input_ids,
            decoder_attention_mask=decoder_attention_mask,
            completion_ids_for_logps=completion_ids,
        )[:2]

        advantages = inputs["advantages"]
        if advantages.dim() == 1:
            advantages = advantages.unsqueeze(1)

        old_per_token_logps = inputs.get("old_per_token_logps")
        if old_per_token_logps is None:
            old_per_token_logps = per_token_logps.detach()

        log_ratio = per_token_logps - old_per_token_logps
        coef_1 = torch.exp(log_ratio)

        if self.beta != 0.0:
            ref_per_token_logps = inputs["ref_per_token_logps"]
            per_token_kl = (
                torch.exp(ref_per_token_logps - per_token_logps)
                - (ref_per_token_logps - per_token_logps)
                - 1
            )

        if self.loss_type in ["grpo", "bnpo", "dr_grpo", "dapo"]:
            coef_2 = torch.clamp(coef_1, 1 - self.epsilon_low, 1 + self.epsilon_high)
            per_token_loss = -torch.min(coef_1 * advantages, coef_2 * advantages)
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")

        if self.beta != 0.0:
            per_token_loss = per_token_loss + self.beta * per_token_kl

        mask = completion_mask
        if self.loss_type == "grpo":
            loss = ((per_token_loss * mask).sum(-1) / mask.sum(-1).clamp(min=1.0)).mean()
            loss = loss / self.current_gradient_accumulation_steps
        elif self.loss_type == "bnpo":
            loss = (per_token_loss * mask).sum() / mask.sum().clamp(min=1.0)
            loss = loss / self.current_gradient_accumulation_steps
        elif self.loss_type == "dr_grpo":
            loss = (per_token_loss * mask).sum() / (per_token_loss.size(0) * self.max_completion_length)
            loss = loss / self.current_gradient_accumulation_steps
        elif self.loss_type == "dapo":
            normalizer = inputs["num_items_in_batch"] / self.accelerator.num_processes
            loss = (per_token_loss * mask).sum() / normalizer
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")

        mode = "train" if self.model.training else "eval"
        completion_token_count = mask.sum().clamp(min=1.0)

        def masked_batch_mean(x):
            return (x * mask).sum() / completion_token_count

        if self.beta != 0.0:
            mean_kl = masked_batch_mean(per_token_kl)
            self._metrics[mode]["kl"].append(self.accelerator.gather(mean_kl).nanmean().item())

        mean_entropy = masked_batch_mean(entropies)
        self._metrics[mode]["entropy"].append(self.accelerator.gather(mean_entropy).nanmean().item())

        if self.loss_type in ["grpo", "bnpo", "dr_grpo", "dapo"]:
            clip_ratio = ((coef_1 > 1 + self.epsilon_high) | (coef_1 < 1 - self.epsilon_low)).float().mean()
            self._metrics[mode]["clip_ratio"].append(self.accelerator.gather(clip_ratio).mean().item())

        return loss

    def _generate_single_turn(self, prompts):
        mode = "train" if self.model.training else "eval"
        if mode != "train":
            return super()._generate_single_turn(prompts)
        if self.train_generation_strategy == "beam_search":
            return self._generate_single_turn_beam_search(prompts)
        if self.train_generation_strategy == "sampling":
            return self._generate_single_turn_sampling(prompts)
        raise ValueError(f"Unsupported train_generation_strategy: {self.train_generation_strategy}")

    def _generate_single_turn_beam_search(self, prompts):
        return self._generate_multiple_completions(prompts, do_sample=False)

    def _generate_single_turn_sampling(self, prompts):
        return self._generate_multiple_completions(prompts, do_sample=True)

    def _generate_multiple_completions(self, prompts, *, do_sample: bool):
        device = self.accelerator.device
        mode = "train" if self.model.training else "eval"
        num_generations = self.num_generations if mode == "train" else self.num_generations_eval
        unique_prompts = prompts[::num_generations]

        generate_inputs = self.processing_class(
            text=unique_prompts,
            padding=True,
            padding_side="left",
            return_tensors="pt",
        )
        generate_inputs = super(GRPOTrainer, self)._prepare_inputs(generate_inputs)

        with (
            unwrap_model_for_generation(
                self.model_wrapped,
                self.accelerator,
                gather_deepspeed3_params=self.args.ds3_gather_for_generation,
                generation_kwargs=self.generation_kwargs,
            ) as unwrapped_model,
            torch.no_grad(),
        ):
            from transformers import GenerationConfig

            if do_sample:
                generation_kwargs = {
                    "max_new_tokens": self.max_completion_length,
                    "num_return_sequences": num_generations,
                    "num_beams": 1,
                    "eos_token_id": self.eos_token_id,
                    "pad_token_id": self.pad_token_id,
                    "decoder_start_token_id": unwrapped_model.config.decoder_start_token_id,
                    "temperature": self.sampling_temperature,
                    "top_p": self.sampling_top_p,
                }
                if self.sampling_top_k > 0:
                    generation_kwargs["top_k"] = self.sampling_top_k

                generation_config = GenerationConfig(**generation_kwargs)
                generated_ids = unwrapped_model.generate(
                    do_sample=True,
                    **generate_inputs,
                    generation_config=generation_config,
                    prefix_allowed_tokens_fn=self.prefix_allowed_tokens_fn,
                )
            else:
                generation_config = GenerationConfig(
                    max_new_tokens=self.max_completion_length,
                    num_beams=num_generations,
                    num_return_sequences=num_generations,
                    eos_token_id=self.eos_token_id,
                    pad_token_id=self.pad_token_id,
                    decoder_start_token_id=unwrapped_model.config.decoder_start_token_id,
                )
                generated_ids = unwrapped_model.generate(
                    do_sample=False,
                    **generate_inputs,
                    generation_config=generation_config,
                    prefix_allowed_tokens_fn=self.prefix_allowed_tokens_fn,
                )

        model_cfg = self.accelerator.unwrap_model(self.model).config
        if generated_ids.size(1) > 0 and generated_ids[0, 0].item() == model_cfg.decoder_start_token_id:
            completion_ids = generated_ids[:, 1:]
        else:
            completion_ids = generated_ids
        if completion_ids.size(1) > self.max_completion_length:
            completion_ids = completion_ids[:, : self.max_completion_length]

        if num_generations > 0 and completion_ids.size(0) % num_generations == 0:
            grouped = completion_ids.detach().cpu().reshape(-1, num_generations, completion_ids.size(-1))
            unique_ratios = []
            for group in grouped:
                unique_count = len({tuple(row.tolist()) for row in group})
                unique_ratios.append(unique_count / num_generations)
            if unique_ratios:
                unique_ratio = sum(unique_ratios) / len(unique_ratios)
                self._metrics[mode]["completions/unique_ratio"].append(unique_ratio)
                self._metrics[mode]["completions/duplicate_ratio"].append(1.0 - unique_ratio)

        enc_ids = generate_inputs["input_ids"]
        enc_mask = generate_inputs["attention_mask"]
        prompt_ids_expanded = enc_ids.repeat_interleave(num_generations, dim=0)
        prompt_mask_expanded = enc_mask.repeat_interleave(num_generations, dim=0)

        is_eos = completion_ids == self.eos_token_id
        eos_idx = torch.full((is_eos.size(0),), is_eos.size(1), dtype=torch.long, device=device)
        eos_idx[is_eos.any(dim=1)] = is_eos.int().argmax(dim=1)[is_eos.any(dim=1)]
        seq_indices = torch.arange(is_eos.size(1), device=device).expand(is_eos.size(0), -1)
        completion_mask = (seq_indices <= eos_idx.unsqueeze(1)).int()

        prompt_ids_list = [p[m].tolist() for p, m in zip(prompt_ids_expanded, prompt_mask_expanded.bool())]
        completion_ids_list = [c[m].tolist() for c, m in zip(completion_ids, completion_mask.bool())]
        logprobs = None
        extra_fields = {}
        return prompt_ids_list, completion_ids_list, logprobs, extra_fields

    def evaluate(
        self,
        eval_dataset: Optional[Dataset] = None,
        ignore_keys: Optional[List[str]] = None,
        metric_key_prefix: str = "eval",
    ) -> Dict[str, float]:
        if self.evaluator is None or self.encoded_key_to_original is None:
            return super().evaluate(eval_dataset, ignore_keys, metric_key_prefix)

        if eval_dataset is None and self.eval_dataset is None:
            raise ValueError("Evaluation requires an eval_dataset.")
        eval_dataset = eval_dataset if eval_dataset is not None else self.eval_dataset

        if "_eval_index" not in eval_dataset.column_names:
            eval_dataset = eval_dataset.map(
                lambda _, idx: {"_eval_index": idx},
                with_indices=True,
                desc="Adding index for consistent evaluation",
            )

        eval_dataloader = DataLoader(
            eval_dataset,
            batch_size=self.args.per_device_eval_batch_size,
            shuffle=False,
            drop_last=False,
            collate_fn=simple_collate_fn,
            num_workers=4,
        )
        eval_dataloader = self.accelerator.prepare(eval_dataloader)

        unwrapped_model = self.accelerator.unwrap_model(self.model)
        unwrapped_model.eval()
        local_results = []

        for batch in tqdm(
            eval_dataloader,
            total=len(eval_dataloader),
            desc="Evaluating",
            disable=not self.accelerator.is_local_main_process,
        ):
            prompts = [sample["prompt"] for sample in batch]
            if self.eval_compare_mode == "encoded_docid":
                truths = [sample.get("ground_truth_encoded_docids", []) for sample in batch]
            else:
                truths = [sample["ground_truth_original_docids"] for sample in batch]
            indices = [sample["_eval_index"] for sample in batch]

            model_inputs = self.processing_class(
                text=prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                add_special_tokens=True,
            )
            model_inputs = {key: value.to(self.accelerator.device) for key, value in model_inputs.items()}

            with torch.no_grad():
                generated_ids = unwrapped_model.generate(
                    **model_inputs,
                    **self.eval_generation_kwargs,
                    disable_compile=True,
                )

            num_return_sequences = self.eval_generation_kwargs.get(
                "num_return_sequences",
                self.eval_generation_kwargs.get("num_beams", 1),
            )
            for row_idx in range(len(batch)):
                ranked_list = []
                beam_outputs = generated_ids[
                    row_idx * num_return_sequences : (row_idx + 1) * num_return_sequences
                ]
                for output_ids in beam_outputs:
                    key_primary = self.docid_decoder(output_ids.cpu().tolist())
                    if self.eval_compare_mode == "encoded_docid":
                        found_docids = [key_primary] if key_primary else []
                    else:
                        alt_key = key_primary[:-2] if key_primary.endswith(",1") else f"{key_primary},1"
                        found_docids = safe_lookup(
                            key_primary,
                            self.encoded_key_to_original,
                            fallback=True,
                            alt_key=alt_key,
                        )
                    if len(found_docids) > 1:
                        found_docids = found_docids.copy()
                        if self.docid_collision_order == "sorted":
                            found_docids.sort()
                    for doc_id in found_docids:
                        if doc_id and doc_id not in ranked_list:
                            ranked_list.append(doc_id)

                local_results.append(
                    {
                        "index": indices[row_idx],
                        "preds": ranked_list,
                        "truth": set(truths[row_idx]),
                    }
                )

        all_results = gather_object(local_results)
        unique_results = {
            item["index"]: {"preds": item["preds"], "truth": item["truth"]}
            for item in all_results
        }
        sorted_indices = sorted(unique_results.keys())
        final_preds = [unique_results[idx]["preds"] for idx in sorted_indices]
        final_truth = [unique_results[idx]["truth"] for idx in sorted_indices]

        results = self.evaluator.evaluate_ranking(final_truth, final_preds) if final_preds else {}
        results = self._normalize_eval_results(results)

        if self.accelerator.is_main_process and len(results) > 0:
            print(f"\n[Eval Result] Count: {len(final_preds)}")
            print(
                "mrr@10: "
                f"{float(results.get('MRR@10', 0.0)):.4f}, "
                f"mrr: {float(results.get('MRR', 0.0)):.4f}"
            )
            print(
                "r@1: "
                f"{float(results.get('R@1', 0.0)):.4f}, "
                f"r@5: {float(results.get('R@5', 0.0)):.4f}, "
                f"r@10: {float(results.get('R@10', 0.0)):.4f}, "
                f"r@100: {float(results.get('R@100', 0.0)):.4f}"
            )
            self.log(
                {
                    f"{metric_key_prefix}_{key}": value.item() if hasattr(value, "item") else value
                    for key, value in results.items()
                }
            )

        return {
            f"{metric_key_prefix}_{key}": value.item() if hasattr(value, "item") else value
            for key, value in results.items()
        }

    def _normalize_eval_results(self, results) -> Dict[str, float]:
        if results is None:
            return {}
        if isinstance(results, dict):
            return results
        if hasattr(results, "to_dict"):
            try:
                if hasattr(results, "iloc"):
                    if len(results) == 0:
                        return {}
                    row = results.iloc[0]
                    return row.to_dict() if hasattr(row, "to_dict") else dict(row)
                converted = results.to_dict()
                if isinstance(converted, dict):
                    return converted
            except Exception:
                pass
        try:
            return dict(results)
        except Exception as exc:
            raise TypeError(f"Unsupported evaluation results type: {type(results)!r}") from exc

    def _calculate_rewards(self, inputs, prompts, completions, completion_ids_list, **extra_kwargs):
        if self.token_level_rewards:
            return self._calculate_rewards_token_level(
                inputs,
                prompts,
                completions,
                completion_ids_list,
                **extra_kwargs,
            )
        return self._calculate_rewards_sequence_level(
            inputs,
            prompts,
            completions,
            completion_ids_list,
            **extra_kwargs,
        )

    def _calculate_rewards_sequence_level(
        self,
        inputs,
        prompts,
        completions,
        completion_ids_list,
        completion_hidden_states=None,
        **_extra_kwargs,
    ):
        device = self.accelerator.device
        mode = "train" if self.model.training else "eval"
        rewards_per_func = torch.zeros(
            len(prompts),
            len(self.reward_funcs),
            device=device,
        )

        keys = [key for key in inputs[0] if key not in ["prompt", "completion", "completion_ids"]]
        reward_kwargs = {key: [example[key] for example in inputs] for key in keys}
        reward_kwargs["trainer_state"] = self.state
        reward_kwargs["beam_group_size"] = self.num_generations if mode == "train" else self.num_generations_eval
        if completion_hidden_states is not None:
            reward_kwargs["completion_hidden_states"] = completion_hidden_states

        for reward_idx, (reward_func, _reward_processing_class, reward_func_name) in enumerate(
            zip(self.reward_funcs, self.reward_processing_classes, self.reward_func_names, strict=True)
        ):
            with profiling_context(self, reward_func_name):
                output_reward_func = reward_func(
                    prompts=prompts,
                    completions=completions,
                    completion_ids=completion_ids_list,
                    **reward_kwargs,
                )
                rewards_per_func[:, reward_idx] = torch.tensor(
                    [reward if reward is not None else torch.nan for reward in output_reward_func],
                    dtype=torch.float32,
                    device=device,
                )

        if torch.isnan(rewards_per_func).all(dim=1).any():
            nan_row_idx = torch.isnan(rewards_per_func).all(dim=1).nonzero(as_tuple=True)[0][0]
            row_reward_kwargs = {
                key: value[nan_row_idx] for key, value in reward_kwargs.items() if key != "trainer_state"
            }
            row_reward_kwargs["prompt"] = prompts[nan_row_idx]
            row_reward_kwargs["completion"] = completions[nan_row_idx]
            logger.warning(
                f"All reward functions returned None for the following kwargs:\n{row_reward_kwargs}\n"
                "Please ensure that at least one reward function returns a valid reward."
            )

        from accelerate.utils import gather as accel_gather

        return accel_gather(rewards_per_func)

    def _calculate_rewards_token_level(
        self,
        inputs,
        prompts,
        completions,
        completion_ids_list,
        completion_hidden_states=None,
        fixed_completion_mask=None,
    ):
        device = self.accelerator.device
        mode = "train" if self.model.training else "eval"
        rewards_per_func = torch.zeros(
            len(prompts),
            len(self.reward_funcs),
            self.max_completion_length,
            device=device,
        )

        keys = [key for key in inputs[0] if key not in ["prompt", "completion", "completion_ids"]]
        reward_kwargs = {key: [example[key] for example in inputs] for key in keys}
        reward_kwargs["trainer_state"] = self.state
        reward_kwargs["beam_group_size"] = self.num_generations if mode == "train" else self.num_generations_eval
        if completion_hidden_states is not None:
            reward_kwargs["completion_hidden_states"] = completion_hidden_states

        for reward_idx, (reward_func, _reward_processing_class, reward_func_name) in enumerate(
            zip(self.reward_funcs, self.reward_processing_classes, self.reward_func_names, strict=True)
        ):
            with profiling_context(self, reward_func_name):
                output_reward_func = reward_func(
                    prompts=prompts,
                    completions=completions,
                    completion_ids=completion_ids_list,
                    **reward_kwargs,
                )

                for sample_idx, rewards in enumerate(output_reward_func):
                    rewards = [reward if reward is not None else torch.nan for reward in rewards]
                    rewards_per_func[sample_idx, reward_idx, : len(rewards)] = torch.tensor(
                    rewards,
                    dtype=torch.float32,
                    device=device,
                    )

        if fixed_completion_mask is not None:
            rewards_per_func = rewards_per_func * fixed_completion_mask.unsqueeze(1).to(device)

        if torch.isnan(rewards_per_func).all(dim=1).any():
            nan_row_idx = torch.isnan(rewards_per_func).all(dim=1).nonzero(as_tuple=True)[0][0]
            row_reward_kwargs = {
                key: value[nan_row_idx] for key, value in reward_kwargs.items() if key != "trainer_state"
            }
            row_reward_kwargs["prompt"] = prompts[nan_row_idx]
            row_reward_kwargs["completion"] = completions[nan_row_idx]
            logger.warning(
                f"All reward functions returned None for the following kwargs:\n{row_reward_kwargs}\n"
                "Please ensure that at least one reward function returns a valid reward."
            )

        from accelerate.utils import gather as accel_gather

        return accel_gather(rewards_per_func)
