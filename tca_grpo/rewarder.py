"""TCA reward functions shared by every dataset/DocID profile."""

from typing import Dict, List, Optional, Sequence, Union

import torch
import torch.nn.functional as F


class RewardScorer:
    def __init__(
        self,
        encoded_key_to_original_docid: Dict[str, Union[str, List[str]]],
        original_to_encoded_list: Dict[str, List[int]],
        gold_feature_store: Optional[Dict] = None,
        illegal_token_penalty: float = -1.0,
        overflow_penalty: float = -0.5,
        terminal_match_reward: float = 2.0,
        token_hit_global_reward: float = 2.0,
        require_eos_for_exact_match: bool = True,
    ):
        self.encoded_key_to_original_docid = encoded_key_to_original_docid
        self.original_to_encoded_list = original_to_encoded_list
        self.gold_feature_store = gold_feature_store or {"entries": {}}
        self.illegal_token_penalty = illegal_token_penalty
        self.overflow_penalty = overflow_penalty
        self.terminal_match_reward = terminal_match_reward
        self.token_hit_global_reward = token_hit_global_reward
        self.require_eos_for_exact_match = require_eos_for_exact_match

        self.pad_id = 0
        self.eos_id = 1
        self.valid_docid_token_ids = {
            int(token)
            for token_ids in original_to_encoded_list.values()
            for token in token_ids
        }

    def _content_tokens(self, token_ids: Sequence[int]) -> List[int]:
        content: List[int] = []
        for token in token_ids:
            token = int(token)
            if token in (self.pad_id, self.eos_id):
                continue
            content.append(token)
        return content

    def _normalize_gold_tokens(self, gold_token_ids: Sequence[int]) -> List[int]:
        normalized: List[int] = []
        for token in gold_token_ids:
            token = int(token)
            if token == self.pad_id:
                continue
            if token == self.eos_id:
                break
            normalized.append(token)
        return normalized

    def _strip_leading_start_token(
        self,
        token_ids: Sequence[int],
        hidden_states: Optional[torch.Tensor] = None,
    ):
        if token_ids and int(token_ids[0]) == self.pad_id:
            trimmed_tokens = list(token_ids[1:])
            if hidden_states is not None:
                return trimmed_tokens, hidden_states[1:]
            return trimmed_tokens, hidden_states
        return list(token_ids), hidden_states

    def _resolve_gold_entry(
        self,
        qid: Optional[str],
        fallback_docid: str,
        fallback_gold_token_ids: Optional[Sequence[int]] = None,
    ) -> Dict:
        entries = self.gold_feature_store.get("entries", {})
        if qid is not None and qid in entries:
            return entries[qid]

        gold_docid = fallback_docid or ""
        gold_token_ids = list(fallback_gold_token_ids or self.original_to_encoded_list.get(gold_docid, []))
        return {
            "qid": qid,
            "gold_docid": gold_docid,
            "gold_token_ids": gold_token_ids,
            "gold_hidden_states": None,
        }

    def _is_exact_match(self, token_ids: Sequence[int], gold_token_ids: Sequence[int]) -> bool:
        if not token_ids:
            return False
        generated_content = self._content_tokens(token_ids)
        normalized_gold = self._normalize_gold_tokens(gold_token_ids)
        if normalized_gold != generated_content:
            return False
        return not self.require_eos_for_exact_match or int(token_ids[-1]) == self.eos_id

    def _compute_similarity_delta(
        self,
        sample_hidden_states: torch.Tensor,
        gold_hidden_states: Optional[torch.Tensor],
        step_idx: int,
        prev_similarity: float,
    ) -> tuple[float, float]:
        if gold_hidden_states is None or step_idx >= gold_hidden_states.size(0):
            return 0.0, prev_similarity

        current_similarity = F.cosine_similarity(
            sample_hidden_states[step_idx].unsqueeze(0),
            gold_hidden_states[step_idx].unsqueeze(0),
            dim=-1,
        ).item()
        return current_similarity - prev_similarity, current_similarity

    def _compute_similarity_score(
        self,
        sample_hidden_states: torch.Tensor,
        gold_hidden_states: Optional[torch.Tensor],
        step_idx: int,
    ) -> float:
        if gold_hidden_states is None or step_idx >= gold_hidden_states.size(0):
            return 0.0
        return F.cosine_similarity(
            sample_hidden_states[step_idx].unsqueeze(0),
            gold_hidden_states[step_idx].unsqueeze(0),
            dim=-1,
        ).item()

    def reward_function_mi_token(self, prompts, completions, completion_ids, **kwargs):
        return self._reward_function_mi_token_impl(
            prompts,
            completions,
            completion_ids,
            use_delta=True,
            **kwargs,
        )

    def reward_function_mi_token_absolute(self, prompts, completions, completion_ids, **kwargs):
        return self._reward_function_mi_token_impl(
            prompts,
            completions,
            completion_ids,
            use_delta=False,
            **kwargs,
        )

    def reward_function_mi_token_absolute_hit_global(self, prompts, completions, completion_ids, **kwargs):
        return self._reward_function_mi_token_impl(
            prompts,
            completions,
            completion_ids,
            use_delta=False,
            add_hit_global_reward=True,
            **kwargs,
        )

    def _reward_function_mi_token_impl(
        self,
        prompts,
        completions,
        completion_ids,
        *,
        use_delta: bool,
        add_hit_global_reward: bool = False,
        **kwargs,
    ):
        qids = kwargs.get("qid", [])
        gold_docids = kwargs.get("gold_docid", [""] * len(completion_ids))
        gold_docid_token_ids = kwargs.get("gold_docid_token_ids", [[] for _ in completion_ids])
        completion_hidden_states = kwargs.get("completion_hidden_states")

        if completion_hidden_states is None:
            raise ValueError("reward_function_mi_token requires completion_hidden_states.")

        batch_token_rewards: List[List[float]] = []

        for sample_idx, token_ids in enumerate(completion_ids):
            qid = str(qids[sample_idx]) if sample_idx < len(qids) else None
            gold_entry = self._resolve_gold_entry(
                qid=qid,
                fallback_docid=gold_docids[sample_idx] if sample_idx < len(gold_docids) else "",
                fallback_gold_token_ids=(
                    gold_docid_token_ids[sample_idx] if sample_idx < len(gold_docid_token_ids) else []
                ),
            )

            gold_tokens = list(gold_entry.get("gold_token_ids", []))
            gold_len = len(gold_tokens)
            gold_hidden_states = gold_entry.get("gold_hidden_states")
            if gold_hidden_states is not None and not isinstance(gold_hidden_states, torch.Tensor):
                gold_hidden_states = torch.tensor(gold_hidden_states, dtype=torch.float32)

            sample_hidden = completion_hidden_states[sample_idx][: len(token_ids)].detach().float().cpu()
            token_ids, sample_hidden = self._strip_leading_start_token(token_ids, sample_hidden)

            rewards: List[float] = []
            prev_similarity = 0.0
            generated_content_count = 0

            for step_idx, token_id in enumerate(token_ids):
                token_id = int(token_id)
                reward = 0.0

                if token_id not in (self.pad_id, self.eos_id):
                    generated_content_count += 1

                    if token_id not in self.valid_docid_token_ids:
                        reward += self.illegal_token_penalty

                    if use_delta:
                        sim_reward, prev_similarity = self._compute_similarity_delta(
                            sample_hidden,
                            gold_hidden_states,
                            generated_content_count - 1,
                            prev_similarity,
                        )
                    else:
                        sim_reward = self._compute_similarity_score(
                            sample_hidden,
                            gold_hidden_states,
                            generated_content_count - 1,
                        )
                    reward += sim_reward

                    if generated_content_count > gold_len:
                        reward += self.overflow_penalty

                rewards.append(float(reward))

            is_hit = self._is_exact_match(token_ids, gold_tokens)
            if is_hit and rewards:
                if add_hit_global_reward:
                    rewards = [reward + self.token_hit_global_reward for reward in rewards]
                else:
                    rewards[-1] += self.terminal_match_reward

            batch_token_rewards.append(rewards)

        return batch_token_rewards

    def reward_function_mi_sequence(self, prompts, completions, completion_ids, **kwargs):
        token_rewards = self.reward_function_mi_token(
            prompts,
            completions,
            completion_ids,
            **kwargs,
        )
        return [float(sum(rewards)) for rewards in token_rewards]

    def reward_function_mi_sequence_absolute(self, prompts, completions, completion_ids, **kwargs):
        token_rewards = self.reward_function_mi_token_absolute(
            prompts,
            completions,
            completion_ids,
            **kwargs,
        )
        return [float(sum(rewards)) for rewards in token_rewards]

    def reward_function_mi_sequence_absolute_hit_global(self, prompts, completions, completion_ids, **kwargs):
        token_rewards = self.reward_function_mi_token_absolute_hit_global(
            prompts,
            completions,
            completion_ids,
            **kwargs,
        )
        return [float(sum(rewards)) for rewards in token_rewards]

    def reward_function_standard_sequence(self, prompts, completions, completion_ids, **kwargs):
        gold_docids = kwargs.get("gold_docid", [""] * len(completion_ids))
        gold_docid_token_ids = kwargs.get("gold_docid_token_ids", [[] for _ in completion_ids])
        rewards: List[float] = []

        for sample_idx, token_ids in enumerate(completion_ids):
            token_ids, _ = self._strip_leading_start_token(token_ids, None)
            gold_docid = gold_docids[sample_idx] if sample_idx < len(gold_docids) else ""
            gold_tokens = (
                gold_docid_token_ids[sample_idx]
                if sample_idx < len(gold_docid_token_ids)
                else self.original_to_encoded_list.get(gold_docid, [])
            )
            rewards.append(self.terminal_match_reward if self._is_exact_match(token_ids, gold_tokens) else 0.0)

        return rewards
