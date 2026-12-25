#!/usr/bin/env python3
"""Build a training npz from labeled DAgger positions + replay rows."""
import argparse, json, sys
import numpy as np, chess

sys.path.insert(0, "/mnt/data/chess/repo")
sys.path.insert(0, "/mnt/data/chess/qwen-movetoken")
import qtokens as q
from chessnet.encoding import board_to_row


def build_rows(items, maps):
    n = len(items)
    P = np.zeros((n, 64), np.uint8); G = np.zeros((n, 8), np.uint8)
    GIDS = np.zeros((n, 16), np.uint16)
    TGT = np.zeros(n, np.uint16); CP = np.zeros(n, np.int16); VAL = np.zeros(n, np.float32)
    F = {k: np.zeros((n, 64), np.uint8) for k in
         ("attw", "attb", "def", "pin", "hang", "pawn", "kingw", "kingb", "mob", "open")}
    keep = 0
    for it in items:
        try:
            b = chess.Board(it["fen"])
            mv = chess.Move.from_uci(it["sf_best"])
            if mv not in b.legal_moves:
                continue
            row = board_to_row(b, rep=0, result=0, cp=int(it["cp"]), move=0, labeled=1)
            row[67] = 0; row[68] = 0; row[77] = row[64]
            pieces = row[:64].copy(); glob = row[64:72].copy()
            feat, extra = q.features(pieces, glob)
            gc = q.global_categories(glob)
            for j in range(8):
                GIDS[keep, j] = maps["glob"][j][int(gc[j])]
                GIDS[keep, 8 + j] = maps["glob"][8 + j][int(extra[j])]
            for k in F:
                F[k][keep] = feat[k]
            P[keep] = pieces; G[keep] = glob
            TGT[keep] = q.move_to_action(b, mv)
            CP[keep] = int(it["cp"])
            VAL[keep] = np.tanh(np.clip(it["cp"], -4000, 4000) / 400.0)
            keep += 1
        except Exception:
            continue
    out = {"pieces": P[:keep], "glob": G[:keep], "gids": GIDS[:keep],
           "target": TGT[:keep], "value": VAL[:keep]}
    for k in F:
        out[k] = F[k][:keep]
    out["targets"] = np.zeros((keep, 4), np.uint16)
    out["targets"][:, 0] = TGT[:keep]
    out["cps"] = np.zeros((keep, 4), np.int16)
    out["cps"][:, 0] = CP[:keep]
    out["mask"] = np.zeros((keep, 4), bool)
    out["mask"][:, 0] = True
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labeled", required=True)
    ap.add_argument("--train", default="/mnt/data/chess/qwen-movetoken/data/train_10m_topk.npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-loss", type=int, default=100)
    ap.add_argument("--repeat", type=int, default=20)
    ap.add_argument("--replay", type=int, default=200000)
    ap.add_argument("--model", default="/mnt/data/chess/models/Qwen3.5-0.8B")
    a = ap.parse_args()

    items = [json.loads(l) for l in open(a.labeled) if l.strip()]
    items = [r for r in items if "error" not in r and r.get("sf_best") and r["loss"] >= a.min_loss]
    print("hard items", len(items), flush=True)
    tok = q.build_tokenizer(a.model); maps = q.token_maps(tok)
    d = build_rows(items, maps)
    n = len(d["target"])
    print("converted", n, flush=True)
    rep = {k: np.tile(v, (a.repeat, 1) if v.ndim > 1 else a.repeat) for k, v in d.items()}
    z = np.load(a.train)
    idx = np.random.default_rng(0).choice(len(z["target"]), size=min(a.replay, len(z["target"])), replace=False)
    idx.sort()
    for k in ("pieces", "glob", "attw", "attb", "def", "pin", "hang", "pawn",
              "kingw", "kingb", "mob", "open", "gids", "target", "targets",
              "cps", "mask", "value"):
        rep[k] = np.concatenate([rep[k], z[k][idx]], axis=0)
    print("total", len(rep["target"]), flush=True)
    np.savez(a.out, **rep)
    print("saved", a.out, flush=True)


if __name__ == "__main__":
    main()
