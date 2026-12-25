"""Qwen3.5 chess model with native move logits + scalar value head."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from qmodel import ChessQwen, build_base  # noqa: F401


class ChessQwenTopK(ChessQwen):
    def __init__(self, base, maps):
        super().__init__(base, maps)
        d = base.config.text_config.hidden_size
        self.value_head = nn.Linear(d, 1)
        nn.init.zeros_(self.value_head.bias)

    def forward(self, b, return_logits: bool = False):
        x = self._embeds(b)
        mask = torch.ones(x.shape[:2], dtype=torch.long, device=x.device)
        hidden = self.base.model.language_model(
            inputs_embeds=x, attention_mask=mask, use_cache=False
        ).last_hidden_state
        logits = F.linear(hidden[:, -2], self.base.lm_head.weight[self.move_ids])
        if return_logits:
            return logits
        v = torch.tanh(self.value_head(hidden[:, -1]).squeeze(-1))
        return logits, v
