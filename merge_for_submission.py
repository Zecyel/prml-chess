#!/usr/bin/env python3
"""Merge the full chess state dict into a standard HF base + extra.pt."""
import os, sys, shutil, torch
sys.path.insert(0, "/mnt/data/chess/submission")
import qtokens as q
from qmodel_topk import ChessQwenTopK
from transformers import Qwen3_5ForConditionalGeneration

SRC = "/mnt/data/chess/submission/model"
ADAPTER = "/mnt/data/chess/qwen-movetoken/ckpt/e1v3_topk_10m_v2/adapter.pt"
OUT = "/mnt/data/chess/submission/model_merged"

tok = q.build_tokenizer(SRC)
maps = q.token_maps(tok)
base = Qwen3_5ForConditionalGeneration.from_pretrained(SRC, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
base.resize_token_embeddings(len(tok))
model = ChessQwenTopK(base, maps)
ck = torch.load(ADAPTER, map_location="cpu", weights_only=False)
model.load_state_dict(ck["model"], strict=False)
model.eval()

os.makedirs(OUT, exist_ok=True)
base.save_pretrained(OUT)
tok.save_pretrained(OUT)
extra = {k: v for k, v in model.state_dict().items() if not k.startswith("base.")}
torch.save({"extra": extra, "tokenizer_len": len(tok)}, os.path.join(OUT, "extra.pt"))
print("saved", OUT, "extra keys", len(extra))
