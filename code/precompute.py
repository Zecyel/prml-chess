#!/usr/bin/env python3
"""Precompute 73-plane targets + A-group square features from 80-byte shards."""
from __future__ import annotations

import argparse
import glob
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qtokens as q

_G = {}


def _init(maps):
    _G["maps"] = maps


def _process(args):
    pieces, glob, moves, cps, results = args
    maps = _G["maps"]
    n = len(pieces)
    attw = np.zeros((n, 64), dtype=np.uint8)
    attb = np.zeros((n, 64), dtype=np.uint8)
    dfn = np.zeros((n, 64), dtype=np.uint8)
    pin = np.zeros((n, 64), dtype=np.uint8)
    hang = np.zeros((n, 64), dtype=np.uint8)
    pawn = np.zeros((n, 64), dtype=np.uint8)
    kingw = np.zeros((n, 64), dtype=np.uint8)
    kingb = np.zeros((n, 64), dtype=np.uint8)
    mob = np.zeros((n, 64), dtype=np.uint8)
    openf = np.zeros((n, 64), dtype=np.uint8)
    gids = np.zeros((n, 16), dtype=np.int64)
    target = np.zeros(n, dtype=np.int64)
    cpout = np.zeros(n, dtype=np.int16)
    wdl = np.zeros(n, dtype=np.uint8)
    keep = 0
    for i in range(n):
        try:
            b = q.row_to_board(pieces[i], glob[i])
            mv = q.move_from_shard(b, int(moves[i]))
            if not b.is_legal(mv):
                continue
            tgt = q.move_to_action(b, mv)
        except Exception:
            continue
        feat, extra = q.features(pieces[i], glob[i])
        attw[keep] = feat["attw"]; attb[keep] = feat["attb"]
        dfn[keep] = feat["def"]; pin[keep] = feat["pin"]; hang[keep] = feat["hang"]
        pawn[keep] = feat["pawn"]; kingw[keep] = feat["kingw"]; kingb[keep] = feat["kingb"]
        mob[keep] = feat["mob"]; openf[keep] = feat["open"]
        gc = q.global_categories(glob[i])
        for j in range(8):
            gids[keep, j] = maps["glob"][j][int(gc[j])]
        for j in range(8):
            gids[keep, 8 + j] = maps["glob"][8 + j][int(extra[j])]
        target[keep] = tgt
        cpout[keep] = cps[i]
        r = int(results[i])
        if r == 1:
            wdl[keep] = 1
        elif r == 2:
            wdl[keep] = 0 if int(glob[i][0]) == 0 else 2
        elif r == 3:
            wdl[keep] = 2 if int(glob[i][0]) == 0 else 0
        else:
            wdl[keep] = 1
        keep += 1
    return {
        "pieces": pieces[:keep].copy(),
        "glob": glob[:keep].copy(),
        "attw": attw[:keep], "attb": attb[:keep], "def": dfn[:keep],
        "pin": pin[:keep], "hang": hang[:keep],
        "pawn": pawn[:keep], "kingw": kingw[:keep], "kingb": kingb[:keep],
        "mob": mob[:keep], "open": openf[:keep],
        "gids": gids[:keep].astype(np.uint16),
        "target": target[:keep].astype(np.uint16),
        "cp": cpout[:keep], "wdl": wdl[:keep],
        "move": moves[:keep].astype(np.uint16),
    }


def _read_shard(path):
    raw = np.fromfile(path, dtype=np.uint8)
    if raw.size % 80:
        raise ValueError(f"bad shard {path}: {raw.size}")
    raw = raw.reshape(-1, 80)
    pieces = raw[:, :64]
    glob = q_global_values(raw)
    move = raw[:, 74:76].copy().view(np.uint16).ravel()
    cp = raw[:, 72:74].copy().view(np.int16).ravel()
    result = raw[:, 70].copy()
    labeled = raw[:, 76] == 1
    return pieces, glob, move, cp, result, labeled


def q_global_values(raw):
    # Same as chessnet.encoding.global_values, kept local to avoid dependency.
    stm = raw[:, 64].astype(np.uint8)
    castling = raw[:, 65].astype(np.uint8)
    ep = raw[:, 66].astype(np.uint8)
    ep = np.where(ep == 255, 8, ep).astype(np.uint8)
    rule50 = np.clip(raw[:, 67], 0, 63).astype(np.uint8)
    rep = np.clip(raw[:, 68], 0, 2).astype(np.uint8)
    ply = np.clip(raw[:, 77], 0, 63).astype(np.uint8)
    phase = np.clip(raw[:, 69].astype(np.int16) - 2, 0, 32).astype(np.uint8)
    chk = raw[:, 71].astype(np.uint8)
    return np.stack([stm, castling, ep, rule50, rep, ply, phase, chk], axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/mnt/data/chess/models/Qwen3.5-0.8B")
    ap.add_argument("--shards", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=1_000_000)
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--max-shards", type=int, default=0)
    a = ap.parse_args()

    tok = q.build_tokenizer(a.model)
    maps = q.token_maps(tok)
    print(f"tokenizer {len(tok)} new={len(q.ALL_NEW_TOKENS)}", flush=True)

    files = sorted(glob.glob(str(Path(a.shards) / "*.bin")))
    if a.max_shards:
        files = files[:a.max_shards]
    if not files:
        raise FileNotFoundError(a.shards)

    pool = mp.Pool(a.workers, initializer=_init, initargs=(maps,))
    parts = []
    total = 0
    t0 = time.time()
    for f in files:
        if total >= a.limit:
            break
        pieces, garr, move, cp, result, labeled = _read_shard(f)
        idx = np.where(labeled & (move > 0))[0]
        if not len(idx):
            continue
        take = min(len(idx), a.limit - total)
        idx = idx[:take]
        for off in range(0, len(idx), a.chunk):
            ids = idx[off:off + a.chunk]
            parts.append((pieces[ids], garr[ids], move[ids], cp[ids], result[ids]))
        print(f"{Path(f).name}: queued {take:,} total_target={total + len(idx):,}", flush=True)
        total += take
    print(f"processing {total:,} rows in {len(parts)} chunks...", flush=True)

    out = []
    done = 0
    for r in pool.imap_unordered(_process, parts, chunksize=1):
        if len(r["target"]):
            out.append(r)
            done += len(r["target"])
        if done % 50000 < 2048:
            print(f"  features {done:,}/{total:,}  {time.time()-t0:.1f}s", flush=True)
    pool.close()
    pool.join()

    if not out:
        raise RuntimeError("no valid rows")
    merged = {}
    for k in out[0].keys():
        merged[k] = np.concatenate([r[k] for r in out], axis=0)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, **merged)
    print(f"saved {len(merged['target']):,} rows -> {a.out}  {time.time()-t0:.1f}s", flush=True)
    print({k: (v.shape, str(v.dtype)) for k, v in merged.items()}, flush=True)


if __name__ == "__main__":
    main()
