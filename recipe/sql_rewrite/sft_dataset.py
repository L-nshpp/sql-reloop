"""Full-conversation SFT with loss on the final assistant by default."""

from __future__ import annotations

import json
import re

import torch
from verl.utils.dataset.multiturn_sft_dataset import MultiTurnSFTDataset

from .prepare_data import supervision_indices


def encode_audited_conversation(
    tokenizer, messages, tools, supervised_indices, *, max_length, pad_mode="no_padding"
):
    assistant_indices = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
    supervised = set(supervised_indices)
    if not supervised or not supervised.issubset(assistant_indices):
        raise ValueError("Supervision must select nonempty assistant message indices")
    for message in messages:
        if any(marker in (message.get("content") or "") for marker in ("<|im_start|>", "<|im_end|>")):
            raise ValueError("Conversation contains an embedded role delimiter")
    rendered = tokenizer.apply_chat_template(
        messages,
        tools=tools,
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False,
    )
    headers = list(re.finditer(re.escape("<|im_start|>assistant\n"), rendered))
    if len(headers) != len(assistant_indices):
        raise ValueError("Rendered assistant boundaries do not match messages")
    spans = []
    for index, header in zip(assistant_indices, headers):
        end = rendered.find("<|im_end|>", header.end())
        if end < 0:
            raise ValueError("Unclosed assistant message")
        if index in supervised:
            spans.append((header.end(), end + len("<|im_end|>")))
    encoded = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    ids = encoded["input_ids"]
    if len(ids) > max_length:
        raise ValueError(f"Full trajectory has {len(ids)} tokens, limit {max_length}; truncation forbidden")
    mask = [
        int(any(left <= start < end <= right for left, right in spans))
        for start, end in encoded["offset_mapping"]
    ]
    if not any(mask):
        raise ValueError("No supervised tokens")
    attention = [1] * len(ids)
    positions = list(range(len(ids)))
    if pad_mode == "right":
        n = max_length - len(ids)
        ids += [tokenizer.pad_token_id or 0] * n
        mask += [0] * n
        attention += [0] * n
        positions += [0] * n
    elif pad_mode != "no_padding":
        raise ValueError(f"Unsupported padding: {pad_mode}")
    result = dict(
        input_ids=torch.tensor(ids, dtype=torch.long),
        position_ids=torch.tensor(positions, dtype=torch.long),
        loss_mask=torch.tensor(mask, dtype=torch.long),
    )
    if pad_mode == "right":
        result["attention_mask"] = torch.tensor(attention, dtype=torch.long)
    return result


class AuditedMultiTurnSFTDataset(MultiTurnSFTDataset):
    """SFT dataset with assistant-target loss masks."""

    def __getitem__(self, item):
        row = self.dataframe.iloc[item].to_dict()
        messages = self._build_messages(row)
        tools = self.tools[item] if self.tools is not None else None
        if isinstance(tools, str):
            tools = json.loads(tools) if tools else None
        indices = supervision_indices(messages, row.get("supervised_message_indices"))
        if self.truncation != "error":
            raise ValueError("Audited multiturn data requires truncation=error")
        return encode_audited_conversation(
            self.tokenizer,
            messages,
            tools,
            list(indices),
            max_length=self.max_length,
            pad_mode=self.pad_mode,
        )
