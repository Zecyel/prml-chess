"""PRML final PJ chess harness: Qwen3.5-0.8B + 73-plane move tokens.

Only depends on python-chess, torch, transformers and the submitted model.
"""
import os
import sys

import chess
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qtokens as q  # noqa: E402
from encoding import board_to_row, global_values  # noqa: E402
from qmodel_topk import ChessQwenTopK  # noqa: E402
from transformers import Qwen3_5ForConditionalGeneration  # noqa: E402


class Player:
    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        self.tok = q.build_tokenizer(model_dir)
        self.maps = q.token_maps(self.tok)
        base = Qwen3_5ForConditionalGeneration.from_pretrained(
            model_dir, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
        base.resize_token_embeddings(len(self.tok))
        self.model = ChessQwenTopK(base, self.maps)
        extra = os.path.join(model_dir, "extra.pt")
        if os.path.exists(extra):
            state = torch.load(extra, map_location="cpu", weights_only=False)
            self.model.load_state_dict(state["extra"], strict=False)
        else:
            state = torch.load(os.path.join(model_dir, "adapter.pt"),
                               map_location="cpu", weights_only=False)
            self.model.load_state_dict(state["model"], strict=False)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device).eval()
        self._cache = {}

    def _encode(self, board: chess.Board):
        row = board_to_row(board, rep=0, result=0, cp=0, move=0, labeled=1)
        # training shards had rule50=0, rep=0, and ply duplicated stm
        row[67] = 0
        row[68] = 0
        row[77] = row[64]
        pieces = row[:64].copy()
        g = global_values(row.reshape(1, 80))[0]
        feat, extra = q.features(pieces, g)
        gc = q.global_categories(g)
        gids = []
        for j in range(8):
            gids.append(self.maps["glob"][j][int(gc[j])])
        for j in range(8):
            gids.append(self.maps["glob"][8 + j][int(extra[j])])
        dev = self.device
        b = {
            "pieces": torch.tensor(pieces, dtype=torch.long, device=dev).unsqueeze(0),
            "glob": torch.tensor(g, dtype=torch.long, device=dev).unsqueeze(0),
            "gids": torch.tensor(gids, dtype=torch.long, device=dev).unsqueeze(0),
        }
        for k in ("attw", "attb", "def", "pin", "hang", "pawn",
                  "kingw", "kingb", "mob", "open"):
            b[k] = torch.tensor(feat[k], dtype=torch.long, device=dev).unsqueeze(0)
        return b

    @torch.inference_mode()
    def act(self, board: chess.Board) -> chess.Move:
        try:
            b = self._encode(board)
            with torch.autocast(device_type=self.device.type,
                                dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                logits, _ = self.model(b)
            legal = list(board.legal_moves)
            if not legal:
                raise ValueError("no legal moves")
            acts = [q.move_to_action(board, m) for m in legal]
            idx = torch.tensor(acts, dtype=torch.long, device=logits.device)
            best = int(torch.argmax(logits[0].index_select(0, idx)))
            return legal[best]
        except Exception:
            legal = list(board.legal_moves)
            if not legal:
                raise
            return legal[0]
