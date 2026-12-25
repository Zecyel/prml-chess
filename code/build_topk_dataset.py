#!/usr/bin/env python3
"""topk_*.npz (fen -> K moves/cps) -> training npz with features + soft targets."""
import argparse
import sys
import time

import numpy as np
import chess

sys.path.insert(0, "/mnt/data/chess/qwen-movetoken")
sys.path.insert(0, "/mnt/data/chess/repo")
import qtokens as q
from chessnet.encoding import board_to_row, global_values

_G = {}


def _init(maps):
    _G["maps"] = maps


def _work(args):
    fens, moves, cps, mask = args
    maps = _G["maps"]
    n = len(fens)
    keys = ("pieces", "attw", "attb", "def", "pin", "hang",
            "pawn", "kingw", "kingb", "mob", "open")
    out = {k: np.zeros((n, 64), dtype=np.uint8) for k in keys}
    glob = np.zeros((n, 8), dtype=np.uint8)
    gids = np.zeros((n, 16), dtype=np.uint16)
    target = np.zeros(n, dtype=np.uint16)
    targets = np.zeros((n, moves.shape[1]), dtype=np.uint16)
    cps_out = np.zeros((n, moves.shape[1]), dtype=np.int16)
    mask_out = np.zeros((n, moves.shape[1]), dtype=bool)
    value = np.zeros(n, dtype=np.float32)
    keep = 0
    for i in range(n):
        try:
            b = chess.Board(str(fens[i]))
        except Exception:
            continue
        row = board_to_row(b, rep=0, result=0, cp=int(cps[i, 0]),
                           move=int(moves[i, 0]), labeled=1)
        pieces = row[:64].copy()
        g = global_values(row.reshape(1, 80))[0]
        feats, extra = q.features(pieces, g)
        gc = q.global_categories(g)
        ok = 0
        for j in range(moves.shape[1]):
            if not mask[i, j]:
                continue
            mv = q.move_from_shard(b, int(moves[i, j]))
            if not b.is_legal(mv):
                continue
            targets[keep, ok] = q.move_to_action(b, mv)
            cps_out[keep, ok] = int(cps[i, j])
            mask_out[keep, ok] = True
            ok += 1
        if ok < 2:
            continue
        out["pieces"][keep] = pieces
        glob[keep] = g
        for k in ("attw", "attb", "def", "pin", "hang", "pawn",
                  "kingw", "kingb", "mob", "open"):
            out[k][keep] = feats[k]
        for j in range(8):
            gids[keep, j] = maps["glob"][j][int(gc[j])]
            gids[keep, 8 + j] = maps["glob"][8 + j][int(extra[j])]
        target[keep] = targets[keep, 0]
        value[keep] = np.tanh(float(cps_out[keep, 0]) / 400.0)
        keep += 1
    merged = {**out, "glob": glob, "gids": gids, "target": target,
              "targets": targets, "cps": cps_out, "mask": mask_out,
              "value": value}
    return {k: v[:keep] for k, v in merged.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--topk", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    z = np.load(a.topk, allow_pickle=True)
    fens, moves, cps, mask = z["fens"], z["moves"], z["cps"], z["mask"]
    if a.limit:
        fens, moves, cps, mask = (fens[:a.limit], moves[:a.limit],
                                  cps[:a.limit], mask[:a.limit])
    print("input", len(fens), flush=True)
    tok = q.build_tokenizer("/mnt/data/chess/models/Qwen3.5-0.8B")
    maps = q.token_maps(tok)
    import multiprocessing as mp
    chunks = np.array_split(np.arange(len(fens)), a.workers * 4)
    args = [(fens[c], moves[c], cps[c], mask[c]) for c in chunks if len(c)]
    t0 = time.time()
    with mp.Pool(a.workers, initializer=_init, initargs=(maps,)) as pool:
        parts = pool.map(_work, args)
    merged = {}
    for k in parts[0]:
        merged[k] = np.concatenate([p[k] for p in parts if len(p[k])])
    np.savez_compressed(a.out, **merged)
    print("saved", a.out, "N", len(merged["target"]),
          "elapsed", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
