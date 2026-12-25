"""Minimal adapter around Qwen3.5: board tokens -> native LM head move logits."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ChessQwen(nn.Module):
    def __init__(self, base, maps):
        super().__init__()
        self.base = base
        d = base.config.text_config.hidden_size
        self.piece_emb = nn.Embedding(13, d)
        self.attw_emb = nn.Embedding(64, d)
        self.attb_emb = nn.Embedding(64, d)
        self.def_emb = nn.Embedding(64, d)
        self.pin_emb = nn.Embedding(9, d)
        self.hang_emb = nn.Embedding(3, d)
        self.pawn_emb = nn.Embedding(65, d)
        self.kingw_emb = nn.Embedding(8, d)
        self.kingb_emb = nn.Embedding(8, d)
        self.mob_emb = nn.Embedding(16, d)
        self.open_emb = nn.Embedding(3, d)

        self.register_buffer("sq_ids", torch.tensor(maps["sq"], dtype=torch.long))
        self.register_buffer("move_ids", torch.tensor(maps["move"], dtype=torch.long))
        self.register_buffer("value_ids", torch.tensor(maps["value"], dtype=torch.long))
        self.register_buffer("move_special", torch.tensor([maps["move_special"]], dtype=torch.long))
        self.register_buffer("value_special", torch.tensor([maps["value_special"]], dtype=torch.long))
        self.feature_flags = {}

    def _embeds(self, b):
        B = b["pieces"].shape[0]
        tok = self.base.get_input_embeddings()
        x = tok(self.sq_ids).unsqueeze(0).expand(B, -1, -1)
        x = x + self.piece_emb(b["pieces"]).to(x.dtype)
        if self.feature_flags.get("attw", True):
            x = x + self.attw_emb(b["attw"]).to(x.dtype)
        if self.feature_flags.get("attb", True):
            x = x + self.attb_emb(b["attb"]).to(x.dtype)
        if self.feature_flags.get("def", True):
            x = x + self.def_emb(b["def"]).to(x.dtype)
        if self.feature_flags.get("pin", True):
            x = x + self.pin_emb(b["pin"]).to(x.dtype)
        if self.feature_flags.get("hang", True):
            x = x + self.hang_emb(b["hang"]).to(x.dtype)
        if self.feature_flags.get("pawn", True):
            x = x + self.pawn_emb(b["pawn"]).to(x.dtype)
        if self.feature_flags.get("kingw", True):
            x = x + self.kingw_emb(b["kingw"]).to(x.dtype)
        if self.feature_flags.get("kingb", True):
            x = x + self.kingb_emb(b["kingb"]).to(x.dtype)
        if self.feature_flags.get("mob", True):
            x = x + self.mob_emb(b["mob"]).to(x.dtype)
        if self.feature_flags.get("open", True):
            x = x + self.open_emb(b["open"]).to(x.dtype)
        g = tok(b["gids"].long())
        m = tok(self.move_special).unsqueeze(0).expand(B, -1, -1)
        v = tok(self.value_special).unsqueeze(0).expand(B, -1, -1)
        return torch.cat([x, g, m, v], dim=1)

    def forward(self, b, return_logits: bool = False):
        x = self._embeds(b)
        mask = torch.ones(x.shape[:2], dtype=torch.long, device=x.device)
        hidden = self.base.model.language_model(
            inputs_embeds=x, attention_mask=mask, use_cache=False
        ).last_hidden_state
        # <MOVE> is second-to-last; <VALUE> is last. Both use the native LM head.
        last = hidden[:, -2]
        logits = F.linear(last, self.base.lm_head.weight[self.move_ids])
        if return_logits:
            return logits
        vlogits = F.linear(hidden[:, -1], self.base.lm_head.weight[self.value_ids])
        loss = F.cross_entropy(logits, b["target"].long())
        vloss = F.cross_entropy(vlogits, b["wdl"].long())
        return loss, vloss, logits, vlogits


def build_base(model_dir: str, tokenizer_len: int):
    from transformers import Qwen3_5ForConditionalGeneration

    base = Qwen3_5ForConditionalGeneration.from_pretrained(
        model_dir, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True
    )
    base.resize_token_embeddings(tokenizer_len)
    # Vision tower is unused for chess; freeze it to keep DDP light.
    if hasattr(base.model, "visual"):
        for p in base.model.visual.parameters():
            p.requires_grad = False
    return base
