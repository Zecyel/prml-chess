#!/usr/bin/env python3
"""Lichess evals parquet -> per-FEN top-K moves + cp (cheap multi-move targets)."""
import argparse, glob, json, time
import numpy as np
import pyarrow.parquet as pq
import chess

def cp_stm(fen, cp, mate):
    if mate is not None and mate != 0:
        v = (30000 - abs(int(mate))) * (1 if mate > 0 else -1)
    else:
        v = int(cp or 0)
    return -v if fen.split()[1] == "b" else v

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-fens", type=int, default=500000)
    ap.add_argument("--min-depth", type=int, default=10)
    ap.add_argument("--k", type=int, default=4)
    a = ap.parse_args()
    t0 = time.time()
    # fen -> {move: (depth, knodes, cp_stm)}
    tab = {}
    rows = 0
    for f in sorted(glob.glob(a.parquet)):
        pf = pq.ParquetFile(f)
        for batch in pf.iter_batches(batch_size=200000, columns=["fen","line","cp","mate","depth","knodes"]):
            d = batch.to_pydict()
            for fen, line, cp, mate, dep, kn in zip(d["fen"],d["line"],d["cp"],d["mate"],d["depth"],d["knodes"]):
                rows += 1
                if dep is None or dep < a.min_depth or not line:
                    continue
                u = line.split()[0]
                if len(u) < 4:
                    continue
                try:
                    mv = chess.Move.from_uci(u)
                except Exception:
                    continue
                key = (int(dep), int(kn or 0))
                cur = tab.get(fen)
                if cur is None:
                    if len(tab) >= a.max_fens:
                        continue
                    cur = {}
                    tab[fen] = cur
                old = cur.get(u)
                if old is None or key > (old[0], old[1]):
                    cur[u] = (key[0], key[1], cp_stm(fen, cp, mate))
            if len(tab) >= a.max_fens and rows > a.max_fens * 4:
                break
        if len(tab) >= a.max_fens and rows > a.max_fens * 4:
            break
    print(f"rows={rows} fens={len(tab)} elapsed={time.time()-t0:.1f}s", flush=True)
    N = len(tab)
    K = a.k
    fens = np.empty(N, dtype=object)
    moves = np.zeros((N,K), dtype=np.uint16)
    cps = np.zeros((N,K), dtype=np.int16)
    mask = np.zeros((N,K), dtype=bool)
    for i,(fen, mv) in enumerate(tab.items()):
        fens[i] = fen
        items = sorted(mv.items(), key=lambda kv: kv[1][2], reverse=True)[:K]
        for j,(u,(dep,kn,cp)) in enumerate(items):
            m = chess.Move.from_uci(u)
            moves[i,j] = m.from_square * 64 + m.to_square
            cps[i,j] = cp
            mask[i,j] = True
    np.savez_compressed(a.out, fens=fens, moves=moves, cps=cps, mask=mask)
    print(f"saved {a.out} N={N} K={K} avg_moves={mask.sum()/N:.2f}", flush=True)

if __name__ == "__main__":
    main()
