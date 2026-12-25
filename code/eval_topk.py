#!/usr/bin/env python3
"""Eval top-K model: legal-masked top1/top5, KL over K, value MAE/corr."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import qtokens as q
from qdata_topk import TopKDataset
from qmodel_topk import ChessQwenTopK, build_base
from qmodel_split import ChessQwenSplit
from qmodel_mlp import ChessQwenMLP


def load_model(ckpt: str, model_dir: str, split: bool = False, mlp: bool = False):
    tok = q.build_tokenizer(model_dir)
    maps = q.token_maps(tok)
    base = build_base(model_dir, len(tok))
    wrapper = (ChessQwenMLP(base, maps) if mlp else (ChessQwenSplit(base, maps) if split else ChessQwenTopK(base, maps)))
    state = torch.load(Path(ckpt) / "adapter.pt", map_location="cpu", weights_only=False)
    missing, unexpected = wrapper.load_state_dict(state["model"], strict=False)
    if missing or unexpected:
        print(f"missing={len(missing)} unexpected={len(unexpected)}")
    wrapper.cuda().eval()
    return wrapper


@torch.inference_mode()
def evaluate(wrapper, val_path: str, limit: int = 5000, batch_size: int = 32, temp: float = 100.0):
    ds = TopKDataset(val_path)
    n = min(limit, len(ds))
    ds.data = {k: ds.data[k][:n] for k in ds.keys}
    ds.n = n
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    top1 = top5 = total = 0
    v_abs = 0.0
    v_pred = []
    v_true = []
    kl_sum = 0.0
    lat = []
    for b in loader:
        b = {k: v.cuda() for k, v in b.items()}
        t0 = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, v = wrapper(b)
        torch.cuda.synchronize()
        lat.append((time.perf_counter() - t0) / b["target"].shape[0])
        for j in range(b["target"].shape[0]):
            board = q.row_to_board(b["pieces"][j].cpu().numpy(),
                                   b["glob"][j].cpu().numpy())
            legal = q.legal_actions(board)
            if len(legal) == 0:
                continue
            masked = torch.full_like(logits[j], float("-inf"))
            li = torch.tensor(legal, device=logits.device)
            masked[li] = logits[j][li]
            tgt = int(b["target"][j].item())
            vals, idx = torch.topk(masked, min(5, len(legal)))
            if int(idx[0].item()) == tgt:
                top1 += 1
            if tgt in set(idx.tolist()):
                top5 += 1
            # KL over the K soft targets (masked, renormalized)
            kk = int(b["mask"][j].sum().item())
            if kk >= 2:
                tids = b["targets"][j, :kk].long()
                lk = logits[j].gather(0, tids)
                qs = torch.softmax(b["cps"][j, :kk].float() / temp, dim=0)
                kl_sum += float((qs * (torch.log(qs.clamp_min(1e-9)) -
                                       torch.log_softmax(lk, dim=0))).sum().item())
            v_pred.append(float(v[j].item()))
            v_true.append(float(b["value"][j].item()))
            total += 1
    vp = np.array(v_pred)
    vt = np.array(v_true)
    v_mae = float(np.mean(np.abs(vp - vt))) if total else None
    v_corr = float(np.corrcoef(vp, vt)[0, 1]) if total > 2 else None
    return {"n": total, "top1": top1 / max(total, 1), "top5": top5 / max(total, 1),
            "kl_k": kl_sum / max(total, 1), "value_mae": v_mae, "value_corr": v_corr,
            "latency_ms_per_pos": float(np.mean(lat) * 1000),
            "latency_p50_ms": float(np.percentile(lat, 50) * 1000)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--model", default="/mnt/data/chess/models/Qwen3.5-0.8B")
    ap.add_argument("--val", required=True)
    ap.add_argument("--limit", type=int, default=5000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--out", default="")
    ap.add_argument("--split-tokens", action="store_true")
    ap.add_argument("--mlp-fusion", action="store_true")
    a = ap.parse_args()
    w = load_model(a.ckpt, a.model, a.split_tokens, a.mlp_fusion)
    out = evaluate(w, a.val, a.limit, a.batch)
    print(json.dumps(out, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
