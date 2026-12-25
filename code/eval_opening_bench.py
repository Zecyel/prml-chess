#!/usr/bin/env python3
"""Rank the SF-best move on a fixed opening benchmark (FEN + SAN).

Usage: python eval_opening_bench.py --ckpt ckpt/... --bench bench_opening_20261123.json
"""
import argparse
import json
import statistics
import sys

import chess

sys.path.insert(0, "/mnt/data/chess/qwen-movetoken")
import qtokens as q  # noqa: E402
from arena_alphabeta import Engine  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--model", default="/mnt/data/chess/models/Qwen3.5-0.8B")
    ap.add_argument("--bench", default="/mnt/data/chess/qwen-movetoken/bench_opening_20261123.json")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    rows = json.load(open(a.bench))
    eng = Engine(a.ckpt, a.model)
    recs = []
    for r in rows:
        board = chess.Board(r["fen"])
        logits, _ = eng.infer(board)
        scored = []
        for m in board.legal_moves:
            try:
                scored.append((float(logits[q.move_to_action(board, m)]), m))
            except Exception:
                continue
        scored.sort(key=lambda x: x[0], reverse=True)
        try:
            best = board.parse_san(r["sf_best"])
        except Exception:
            continue
        order = [m for _, m in scored]
        rank = order.index(best) + 1 if best in order else None
        recs.append({"game": r["game"], "color": r["color"], "ply": r["ply"],
                     "rank": rank, "loss": r["loss"], "san": r["san"]})

    def agg(x):
        if not x:
            return {"n": 0}
        ranks = [r["rank"] for r in x if r["rank"]]
        return {
            "n": len(x),
            "top1": sum(1 for v in ranks if v == 1) / len(x),
            "top5": sum(1 for v in ranks if v <= 5) / len(x),
            "median_rank": statistics.median(ranks) if ranks else None,
            "old_median_loss": statistics.median([r["loss"] for r in x]),
        }

    out = {
        "ckpt": a.ckpt,
        "black": agg([r for r in recs if r["color"] == "black"]),
        "white": agg([r for r in recs if r["color"] == "white"]),
        "all": agg(recs),
        "rows": recs,
    }
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))
    if a.out:
        open(a.out, "w").write(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
