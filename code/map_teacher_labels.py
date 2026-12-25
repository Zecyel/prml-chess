#!/usr/bin/env python3
"""Map teacher top-8 from-to labels to the 4672 move-token ids, filtering illegal moves.

Reads the raw teacher dump (ids/prob) and the position npz (pieces/glob).
Writes t_ids (N,8) int16 (-1 pad), t_p (N,8) float16, t_n (N,) uint8.
"""
import argparse
import multiprocessing as mp
import sys
import time

import chess
import numpy as np

sys.path.insert(0, "/mnt/data/chess/qwen-movetoken")
import qtokens as q  # noqa: E402

_G = {}
K = 8


def _init(pieces, glob, ids, prob):
    _G["pieces"] = pieces
    _G["glob"] = glob
    _G["ids"] = ids
    _G["prob"] = prob


def _work(rng):
    lo, hi = rng
    pieces, glob, ids, prob = _G["pieces"], _G["glob"], _G["ids"], _G["prob"]
    n = hi - lo
    oid = np.full((n, K), -1, dtype=np.int16)
    op = np.zeros((n, K), dtype=np.float16)
    on = np.zeros(n, dtype=np.uint8)
    for k in range(n):
        i = lo + k
        b = q.row_to_board(pieces[i], glob[i])
        legal = set(b.legal_moves)
        row_ids, row_p = [], []
        for j in range(K):
            raw = int(ids[i, j])
            if raw < 0:
                continue
            f, t = divmod(raw, 64)
            piece = int(pieces[i, f])
            mv = chess.Move(f, t)
            if piece in (1, 7) and chess.square_rank(t) in (0, 7):
                mv = chess.Move(f, t, promotion=chess.QUEEN)
            elif piece in (6, 12) and abs(chess.square_file(t) - chess.square_file(f)) >= 2 \
                    and chess.square_rank(t) == chess.square_rank(f):
                side = 1 if chess.square_file(t) > chess.square_file(f) else -1
                mv = chess.Move(f, chess.square(chess.square_file(f) + 2 * side,
                                                chess.square_rank(f)))
            if mv not in legal:
                continue
            row_ids.append(q.move_to_action(b, mv))
            row_p.append(float(prob[i, j]))
        if row_ids:
            s = sum(row_p)
            for j, (a, p) in enumerate(zip(row_ids, row_p)):
                oid[k, j] = a
                op[k, j] = p / s
            on[k] = len(row_ids)
    return lo, oid, op, on


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/mnt/data/chess/qwen-movetoken/data/train_10m_topk.npz")
    ap.add_argument("--raw", default="/mnt/data/chess/qwen-movetoken/data/teacher_top8_10m_raw.npz")
    ap.add_argument("--out", default="/mnt/data/chess/qwen-movetoken/data/teacher_top8_10m.npz")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--chunk", type=int, default=100000)
    a = ap.parse_args()

    z = np.load(a.data)
    pieces, glob = z["pieces"], z["glob"]
    r = np.load(a.raw)
    ids, prob = r["ids"], r["prob"]
    n = len(ids)
    print(f"rows={n:,}", flush=True)

    t_ids = np.full((n, K), -1, dtype=np.int16)
    t_p = np.zeros((n, K), dtype=np.float16)
    t_n = np.zeros(n, dtype=np.uint8)
    ranges = [(s, min(s + a.chunk, n)) for s in range(0, n, a.chunk)]
    t0 = time.time()
    with mp.Pool(a.workers, initializer=_init, initargs=(pieces, glob, ids, prob)) as pool:
        for done, (lo, oid, op, on) in enumerate(pool.imap(_work, ranges)):
            hi = lo + len(oid)
            t_ids[lo:hi] = oid
            t_p[lo:hi] = op
            t_n[lo:hi] = on
            if done % 5 == 0:
                print(f"{hi:,}/{n:,} elapsed={time.time()-t0:.0f}s", flush=True)
    np.savez(a.out, t_ids=t_ids, t_p=t_p, t_n=t_n)
    print("kept per row:", np.bincount(t_n, minlength=K + 1).tolist(), flush=True)
    print(f"SAVED {a.out} elapsed={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
