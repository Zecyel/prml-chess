#!/usr/bin/env python3
"""Run the 204M teacher over a top-K npz and dump top-8 from-to policy + cp.

Output: npz with
  ids  (N,8) int16   from*64+to, -1 = padding
  prob (N,8) float16 softmax over the 8 kept logits
  cp   (N,)  float32 teacher cp (stm POV, tanh(cp/2000)*2000)
"""
import argparse
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/mnt/data/chess/repo")
from chessnet.model import build  # noqa: E402


def load_teacher(path, dev):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    a = ck["args"]
    m = build(dim=a["dim"], layers=a["layers"], n_heads=a["heads"],
              n_kv=a["kv"], ffn=a["ffn"]).to(dev).eval()
    m.load_state_dict(ck["model"])
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/mnt/data/chess/qwen-movetoken/data/train_10m_topk.npz")
    ap.add_argument("--ckpt", default="/mnt/data/chess/ckpt/teacher_204m/keep_ckpt_0006884.pt")
    ap.add_argument("--out", default="/mnt/data/chess/qwen-movetoken/data/teacher_top8_10m_raw.npz")
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--topk", type=int, default=8)
    a = ap.parse_args()

    dev = torch.device("cuda:0")
    teacher = load_teacher(a.ckpt, dev)
    z = np.load(a.data)
    pieces = z["pieces"]
    glob = z["glob"]
    n = len(pieces) if not a.limit else min(a.limit, len(pieces))
    print(f"rows={n:,} topk={a.topk}", flush=True)

    ids = np.full((n, a.topk), -1, dtype=np.int16)
    prob = np.zeros((n, a.topk), dtype=np.float16)
    cp = np.zeros(n, dtype=np.float32)
    t0 = time.time()
    with torch.inference_mode():
        for s in range(0, n, a.batch):
            e = min(s + a.batch, n)
            p = torch.from_numpy(pieces[s:e].astype(np.int64)).to(dev, non_blocking=True)
            g = torch.from_numpy(glob[s:e].astype(np.int64)).to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = teacher(p, g)
            logits = out["policy"].float().reshape(e - s, -1)
            v, idx = torch.topk(logits, a.topk, dim=1)
            q = torch.softmax(v, dim=1)
            ids[s:e] = idx.cpu().numpy().astype(np.int16)
            prob[s:e] = q.cpu().numpy().astype(np.float16)
            cp[s:e] = out["cp"].float().cpu().numpy()
            if (s // a.batch) % 50 == 0:
                done = e
                el = time.time() - t0
                print(f"{done:,}/{n:,} {done/max(el,1):.0f}/s elapsed={el:.0f}s", flush=True)
    np.savez(a.out, ids=ids, prob=prob, cp=cp)
    print(f"SAVED {a.out} rows={n:,} elapsed={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
