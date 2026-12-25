#!/usr/bin/env python3
"""Alpha-beta arena for the top-K chess model (value head + policy ordering)."""
import argparse
import math
import random
import sys
import time

import chess
import chess.engine
import chess.pgn
import numpy as np
import torch

sys.path.insert(0, "/mnt/data/chess/qwen-movetoken")
sys.path.insert(0, "/mnt/data/chess/repo")
import qtokens as q
from chessnet.encoding import board_to_row, global_values
from qmodel_topk import ChessQwenTopK, build_base

MATE = 100000
OPENING_SEQS = ["e2e4 e7e5", "d2d4 d7d5", "c2c4 e7e5"]


class Engine:
    def __init__(self, ckpt, model_dir, depth=2, topk=8, qdepth=1, scale=400.0):
        self.tok = q.build_tokenizer(model_dir)
        self.maps = q.token_maps(self.tok)
        base = build_base(model_dir, len(self.tok))
        self.model = ChessQwenTopK(base, self.maps)
        state = torch.load(f"{ckpt}/adapter.pt", map_location="cpu", weights_only=False)
        missing, unexpected = self.model.load_state_dict(state["model"], strict=False)
        if missing or unexpected:
            print(f"missing={len(missing)} unexpected={len(unexpected)}")
        self.model.cuda().eval()
        self.depth = depth
        self.topk = topk
        self.qdepth = qdepth
        self.scale = scale
        self.value_weight = 1.0
        self.leaf_value_only = False
        self.tta_color = False
        self.fast = False
        self.hybrid = False
        self.margin = 50
        self.opponent_all = False
        self.root_color = None
        self.leaf_sf = False
        self.leaf_nodes = 20
        self.sf_leaf = None
        self.nodes = 0
        self.cache = {}

    def encode(self, board):
        row = board_to_row(board, rep=0, result=0, cp=0, move=0, labeled=1)
        # match training shards: rule50=0, rep=0, ply duplicates stm (0/1)
        row[67] = 0
        row[68] = 0
        row[77] = row[64]
        pieces = row[:64].copy()
        g = global_values(row.reshape(1, 80))[0]
        feat, extra = q.features(pieces, g)
        gc = q.global_categories(g)
        gids = np.zeros(16, dtype=np.int64)
        for j in range(8):
            gids[j] = self.maps["glob"][j][int(gc[j])]
            gids[8 + j] = self.maps["glob"][8 + j][int(extra[j])]
        b = {"pieces": pieces, "glob": g, "gids": gids}
        for k in ("attw", "attb", "def", "pin", "hang", "pawn",
                  "kingw", "kingb", "mob", "open"):
            b[k] = feat[k]
        out = {}
        for k, v in b.items():
            t = torch.tensor(np.asarray(v), dtype=torch.long, device="cuda")
            out[k] = t.unsqueeze(0)
        return out

    @torch.inference_mode()
    def infer(self, board):
        key = board.fen()
        if key in self.cache:
            return self.cache[key]
        b = self.encode(board)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, v = self.model(b)
        self.nodes += 1
        vv = float(v[0].float().cpu())
        vv = max(-0.999, min(0.999, vv))
        vv = math.atanh(vv) * self.scale  # value head is stm POV (trained against b['value'])
        out = (logits[0].float().cpu(), vv)
        self.cache[key] = out
        return out

    def infer_tta(self, board):
        lg, _ = self.infer(board)
        mb = board.mirror()
        lgm, _ = self.infer(mb)
        out = lg.clone()
        for m in board.legal_moves:
            try:
                a = q.move_to_action(board, m)
                mm = chess.Move(chess.square_mirror(m.from_square),
                                chess.square_mirror(m.to_square), promotion=m.promotion)
                am = q.move_to_action(mb, mm)
            except Exception:
                continue
            out[a] = 0.5 * (lg[a] + lgm[am])
        return out, None

    def material(self, board):
        vals = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330,
                chess.ROOK: 500, chess.QUEEN: 900}
        s = 0
        for sq, p in board.piece_map().items():
            v = vals.get(p.piece_type, 0)
            s += v if p.color == chess.WHITE else -v
        return s if board.turn == chess.WHITE else -s

    def leaf_eval(self, board, value):
        if self.leaf_value_only:
            return value
        return self.material(board) + self.value_weight * value

    def ordered(self, board, logits):
        moves = list(board.legal_moves)
        scored = []
        for m in moves:
            try:
                a = q.move_to_action(board, m)
            except Exception:
                continue
            scored.append((float(logits[a]), m))
        scored.sort(key=lambda x: x[0], reverse=True)
        if self.opponent_all and self.root_color is not None and board.turn != self.root_color:
            return [m for _, m in scored]
        chosen = [m for _, m in (scored[: self.topk] if self.topk > 0 else scored)]
        # always include captures, so shallow search doesn't miss tactics
        seen = set(chosen)
        for m in moves:
            if m not in seen and board.is_capture(m):
                chosen.append(m)
                seen.add(m)
        return chosen

    def quiesce(self, board, alpha, beta, qd):
        if self.fast:
            stand = self.material(board)
            logits = None
        else:
            logits, value = self.infer(board)
            stand = self.leaf_eval(board, value)
        if stand >= beta:
            return beta
        if stand > alpha:
            alpha = stand
        if qd <= 0:
            return alpha
        caps = [m for m in board.legal_moves if board.is_capture(m)]
        if logits is not None:
            caps = self.ordered(board, logits)
            caps = [m for m in caps if board.is_capture(m)][:6]
        else:
            caps = caps[:6]
        for m in caps:
            board.push(m)
            score = -self.quiesce(board, -beta, -alpha, qd - 1)
            board.pop()
            if score >= beta:
                return beta
            if score > alpha:
                alpha = score
        return alpha

    def sf_eval(self, board):
        info = self.sf_leaf.analyse(board, chess.engine.Limit(nodes=self.leaf_nodes))
        return info["score"].pov(board.turn).score(mate_score=30000)

    def search(self, board, depth, alpha, beta, ply=0):
        if board.is_checkmate():
            return -MATE + ply
        if board.is_stalemate() or board.is_insufficient_material():
            return 0
        if depth <= 0:
            if self.leaf_sf:
                return self.sf_eval(board)
            if self.fast:
                return self.material(board)
            return self.quiesce(board, alpha, beta, self.qdepth)
        logits, _ = self.infer(board)
        best = -MATE * 2
        for m in self.ordered(board, logits):
            board.push(m)
            score = -self.search(board, depth - 1, -beta, -alpha, ply + 1)
            board.pop()
            if score > best:
                best = score
            if score > alpha:
                alpha = score
            if alpha >= beta:
                break
        return best

    def eval_move(self, board, m, depth):
        board.push(m)
        score = -self.search(board, depth, -MATE * 2, MATE * 2, 1)
        board.pop()
        return score

    def move(self, board):
        self.cache.clear()
        self.root_color = board.turn
        self.nodes = 0
        t0 = time.perf_counter()
        logits, _ = self.infer_tta(board) if self.tta_color else self.infer(board)
        ordered = self.ordered(board, logits)
        if self.hybrid:
            self.fast = True
            base = ordered[0]
            base_score = self.eval_move(board, base, max(1, self.depth - 1))
            best, best_score = base, base_score
            cands = list(ordered)
            for m in board.legal_moves:
                if board.is_capture(m) and m not in cands:
                    cands.append(m)
            for m in cands:
                if m == base:
                    continue
                sc = self.eval_move(board, m, max(1, self.depth - 1))
                if sc > best_score:
                    best_score, best = sc, m
            if best_score >= base_score + self.margin:
                return best, time.perf_counter() - t0, self.nodes
            return base, time.perf_counter() - t0, self.nodes
        best, best_score = None, -MATE * 2
        alpha, beta = -MATE * 2, MATE * 2
        for m in self.ordered(board, logits):
            board.push(m)
            score = -self.search(board, self.depth - 1, -beta, -alpha, 1)
            board.pop()
            if score > best_score:
                best_score, best = score, m
            if score > alpha:
                alpha = score
        return best, time.perf_counter() - t0, self.nodes


def elo(score):
    if score <= 0:
        return -800.0
    if score >= 1:
        return 800.0
    return 400.0 * math.log10(score / (1 - score))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/mnt/data/chess/qwen-movetoken/ckpt/e1v3_topk_pilot")
    ap.add_argument("--model", default="/mnt/data/chess/models/Qwen3.5-0.8B")
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--qdepth", type=int, default=1)
    ap.add_argument("--scale", type=float, default=400.0)
    ap.add_argument("--value-weight", type=float, default=0.5)
    ap.add_argument("--leaf-value-only", action="store_true")
    ap.add_argument("--tta-color", action="store_true")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--hybrid", action="store_true")
    ap.add_argument("--fixed-openings", action="store_true")
    ap.add_argument("--openings-file", default="")
    ap.add_argument("--pgn", default="")
    ap.add_argument("--adjudicate", action="store_true")
    ap.add_argument("--leaf-sf", action="store_true")
    ap.add_argument("--opponent-all", action="store_true")
    ap.add_argument("--leaf-nodes", type=int, default=20)
    ap.add_argument("--margin", type=float, default=50.0)
    ap.add_argument("--sf-nodes", type=int, default=20)
    ap.add_argument("--sf", default="/usr/games/stockfish")
    ap.add_argument("--max-plies", type=int, default=160)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    eng = Engine(a.ckpt, a.model, a.depth, a.topk, a.qdepth, a.scale)
    eng.value_weight = a.value_weight
    eng.leaf_value_only = a.leaf_value_only
    eng.tta_color = a.tta_color
    eng.fast = a.fast
    eng.hybrid = a.hybrid
    eng.margin = a.margin
    eng.leaf_sf = a.leaf_sf
    eng.opponent_all = a.opponent_all
    eng.leaf_nodes = a.leaf_nodes
    if a.leaf_sf:
        eng.sf_leaf = chess.engine.SimpleEngine.popen_uci(a.sf)
        eng.sf_leaf.configure({"Threads": 1, "Hash": 16})
    sf = chess.engine.SimpleEngine.popen_uci(a.sf)
    adj_sf = chess.engine.SimpleEngine.popen_uci(a.sf) if a.adjudicate else None
    if adj_sf is not None:
        adj_sf.configure({"Threads": 1, "Hash": 32})
    rng = random.Random(7)
    wins = draws = losses = 0
    our_move_times = []
    n_nodes = []
    t0 = time.time()
    pgn_fh = open(a.pgn, "w") if a.pgn else None
    for g in range(a.games):
        board = chess.Board()
        our_color = chess.WHITE if g % 2 == 0 else chess.BLACK
        opening = "random"
        if a.fixed_openings:
            seqs = OPENING_SEQS
            if a.openings_file:
                seqs = [l.strip() for l in open(a.openings_file)
                        if l.strip() and not l.startswith("#")]
            opening = seqs[(g // 2) % len(seqs)]
            for u in opening.split():
                board.push_uci(u)
        else:
            for _ in range(2):
                if board.is_game_over():
                    break
                board.push(rng.choice(list(board.legal_moves)))
        while not board.is_game_over() and board.ply() < a.max_plies:
            if board.turn == our_color:
                mv, dt, nodes = eng.move(board)
                our_move_times.append(dt)
                n_nodes.append(nodes)
            else:
                mv = sf.play(board, chess.engine.Limit(nodes=a.sf_nodes)).move
            if mv is None:
                break
            board.push(mv)
        res = board.result()
        if res == "*" and a.adjudicate and not board.is_game_over():
            info = adj_sf.analyse(board, chess.engine.Limit(depth=12))
            sc = info["score"].pov(our_color).score(mate_score=10000)
            if sc >= 200:
                res = "1-0" if our_color == chess.WHITE else "0-1"
            elif sc <= -200:
                res = "0-1" if our_color == chess.WHITE else "1-0"
            else:
                res = "1/2-1/2"
            print(f"adjudicate game {g+1}: eval={sc} -> {res}", flush=True)
        if res == "1-0":
            wins += 1 if our_color == chess.WHITE else 0
            losses += 1 if our_color == chess.BLACK else 0
        elif res == "0-1":
            wins += 1 if our_color == chess.BLACK else 0
            losses += 1 if our_color == chess.WHITE else 0
        else:
            draws += 1
        if pgn_fh:
            pg = chess.pgn.Game.from_board(board)
            pg.headers["Event"] = "qwen-policy-arena"
            pg.headers["Site"] = "pro6k"
            pg.headers["Date"] = time.strftime("%Y.%m.%d")
            pg.headers["White"] = "qwen" if our_color == chess.WHITE else f"sf{a.sf_nodes}"
            pg.headers["Black"] = "qwen" if our_color == chess.BLACK else f"sf{a.sf_nodes}"
            pg.headers["Result"] = res
            pg.headers["Opening"] = opening
            pg.headers["OurColor"] = "white" if our_color == chess.WHITE else "black"
            print(pg, file=pgn_fh)
            print(file=pgn_fh)
            pgn_fh.flush()
        print(f"game {g+1}/{a.games} color={'W' if our_color else 'B'} result={res} "
              f"plies={board.ply()} elapsed={time.time()-t0:.1f}s", flush=True)
    if pgn_fh:
        pgn_fh.close()
    sf.quit()
    if adj_sf is not None:
        adj_sf.quit()
    if eng.sf_leaf is not None:
        eng.sf_leaf.quit()
    n = wins + draws + losses
    score = (wins + 0.5 * draws) / max(n, 1)
    out = {
        "games": n, "wins": wins, "draws": draws, "losses": losses,
        "score": score, "elo": elo(score),
        "depth": a.depth, "topk": a.topk, "qdepth": a.qdepth,
        "sf_nodes": a.sf_nodes, "scale": a.scale, "value_weight": a.value_weight,
        "hybrid": a.hybrid, "margin": a.margin,
        "adjudicate": a.adjudicate,
        "leaf_sf": a.leaf_sf, "leaf_nodes": a.leaf_nodes, "opponent_all": a.opponent_all,
        "mean_move_s": float(np.mean(our_move_times)) if our_move_times else None,
        "p95_move_s": float(np.percentile(our_move_times, 95)) if our_move_times else None,
        "mean_nodes": float(np.mean(n_nodes)) if n_nodes else None,
        "elapsed": time.time() - t0,
    }
    print(out, flush=True)
    if a.out:
        import json
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
