"""Grouped-token board encoder: piece / attack / defense / structure streams."""
from __future__ import annotations

import torch
import torch.nn as nn

from qmodel_topk import ChessQwenTopK


class ChessQwenSplit(ChessQwenTopK):
    def __init__(self, base, maps):
        super().__init__(base, maps)
        d = base.config.text_config.hidden_size
        self.group_emb = nn.Embedding(4, d)
        nn.init.normal_(self.group_emb.weight, std=0.02)

    def _embeds(self, b):
        B = b["pieces"].shape[0]
        tok = self.base.get_input_embeddings()
        sq = tok(self.sq_ids).unsqueeze(0).expand(B, -1, -1)
        x0 = sq + self.piece_emb(b["pieces"]).to(sq.dtype) + self.group_emb.weight[0]
        x1 = (sq + self.attw_emb(b["attw"]).to(sq.dtype)
              + self.attb_emb(b["attb"]).to(sq.dtype) + self.group_emb.weight[1])
        x2 = (sq + self.def_emb(b["def"]).to(sq.dtype)
              + self.pin_emb(b["pin"]).to(sq.dtype)
              + self.hang_emb(b["hang"]).to(sq.dtype) + self.group_emb.weight[2])
        x3 = (sq + self.pawn_emb(b["pawn"]).to(sq.dtype)
              + self.kingw_emb(b["kingw"]).to(sq.dtype)
              + self.kingb_emb(b["kingb"]).to(sq.dtype)
              + self.mob_emb(b["mob"]).to(sq.dtype)
              + self.open_emb(b["open"]).to(sq.dtype) + self.group_emb.weight[3])
        x = torch.cat([x0, x1, x2, x3], dim=1)
        g = tok(b["gids"].long())
        m = tok(self.move_special).unsqueeze(0).expand(B, -1, -1)
        v = tok(self.value_special).unsqueeze(0).expand(B, -1, -1)
        return torch.cat([x, g, m, v], dim=1)
