#!/usr/bin/env python3
"""Head-to-head: teacher 204M board2hidden (raw policy) vs Qwen 0.8B move-token (raw policy)."""
import argparse
import json
import math
import sys

import chess
import chess.engine
import chess.pgn
import numpy as np
import torch

sys.path.insert(0, "/mnt/data/chess/qwen-movetoken")
sys.path.insert(0, "/mnt/data/chess/repo")
import qtokens as q
from arena_alphabeta import Engine
from chessnet.encoding import board_to_row, global_values
from chessnet.model import build


def load_teacher(path, dev):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    a = ck["args"]
    m = build(dim=a["dim"], layers=a["layers"], n_heads=a["heads"],
              n_kv=a["kv"], ffn=a["ffn"]).to(dev).eval()
    m.load_state_dict(ck["model"])
    return m


@torch.no_grad()
def teacher_move(m, dev, board):
    row = board_to_row(board, rep=0, result=0, cp=0, move=0, labeled=1)
    row[67] = row[68] = row[77] = 0
    p = torch.from_numpy(row[:64].astype("int64"))[None].to(dev)
    g = torch.from_numpy(global_values(row[None])[0].astype("int64"))[None].to(dev)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = m(p, g)
    logits = out["policy"][0].reshape(-1)
    legal = list(board.legal_moves)
    idx = torch.tensor([x.from_square * 64 + x.to_square for x in legal], device=dev)
    return legal[int(torch.argmax(logits[idx]).item())]


def qwen_move(eng, board):
    logits, _ = eng.infer(board)
    legal = list(board.legal_moves)
    acts = [q.move_to_action(board, m) for m in legal]
    vals = [float(logits[a]) for a in acts]
    return legal[int(np.argmax(vals))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="/mnt/data/chess/ckpt/teacher_204m/keep_ckpt_0006884.pt")
    ap.add_argument("--ckpt", default="/mnt/data/chess/qwen-movetoken/ckpt/e1v3_topk_10m_v2")
    ap.add_argument("--model", default="/mnt/data/chess/models/Qwen3.5-0.8B")
    ap.add_argument("--openings", default="/mnt/data/chess/qwen-movetoken/openings12.txt")
    ap.add_argument("--games", type=int, default=24)
    ap.add_argument("--sf", default="/usr/games/stockfish")
    ap.add_argument("--pgn", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    dev = torch.device("cuda:0")
    teacher = load_teacher(a.teacher, dev)
    qwen = Engine(a.ckpt, a.model)
    seqs = [l.strip() for l in open(a.openings) if l.strip() and not l.startswith("#")]
    sf = chess.engine.SimpleEngine.popen_uci(a.sf)
    sf.configure({"Threads": 1, "Hash": 32})
    pgn_fh = open(a.pgn, "w") if a.pgn else None

    wins = draws = losses = 0
    rows = []
    for g in range(a.games):
        board = chess.Board()
        opening = seqs[(g // 2) % len(seqs)]
        for u in opening.split():
            board.push_uci(u)
        teacher_white = (g % 2 == 0)
        while not board.is_game_over(claim_draw=True) and board.ply() < 160:
            t_turn = (board.turn == chess.WHITE) == teacher_white
            mv = teacher_move(teacher, dev, board) if t_turn else qwen_move(qwen, board)
            if mv not in board.legal_moves:
                mv = next(iter(board.legal_moves))
            board.push(mv)
        res = board.result(claim_draw=True)
        adjud = None
        if res == "*" or board.outcome(claim_draw=True) is None:
            info = sf.analyse(board, chess.engine.Limit(depth=12))
            sc = info["score"].pov(chess.WHITE).score(mate_score=10000)
            adjud = sc
            res = "1-0" if sc >= 200 else ("0-1" if sc <= -200 else "1/2-1/2")
        if res == "1-0":
            w, l = teacher_white, not teacher_white
        elif res == "0-1":
            w, l = not teacher_white, teacher_white
        else:
            w = l = False
        wins += bool(w)
        losses += bool(l)
        draws += res == "1/2-1/2"
        rows.append({"game": g, "opening": opening, "teacher_white": teacher_white,
                     "result": res, "plies": board.ply(), "adjudicate_cp": adjud})
        if pgn_fh:
            pg = chess.pgn.Game.from_board(board)
            pg.headers["White"] = "teacher" if teacher_white else "qwen"
            pg.headers["Black"] = "qwen" if teacher_white else "teacher"
            pg.headers["Result"] = res
            print(pg, file=pgn_fh)
            print(file=pgn_fh)
            pgn_fh.flush()
        print(f"game {g + 1}/{a.games} teacher_white={teacher_white} result={res} "
              f"plies={board.ply()} adj={adjud}", flush=True)
    sf.quit()
    if pgn_fh:
        pgn_fh.close()
    n = wins + draws + losses
    score = (wins + 0.5 * draws) / max(n, 1)
    elo = -400 * math.log10(1 / score - 1) if 0 < score < 1 else None
    out = {"n": n, "teacher_wins": wins, "draws": draws, "teacher_losses": losses,
           "teacher_score": score, "elo_teacher_minus_qwen": elo, "games": rows}
    print(json.dumps({k: v for k, v in out.items() if k != "games"}, indent=1))
    if a.out:
        open(a.out, "w").write(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
