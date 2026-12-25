#!/usr/bin/env python3
"""Head-to-head between two Qwen move-token checkpoints (raw policy)."""
import argparse, json, math, sys
import chess, chess.engine, chess.pgn

sys.path.insert(0, "/mnt/data/chess/qwen-movetoken")
from arena_alphabeta import Engine


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--model", default="/mnt/data/chess/models/Qwen3.5-0.8B")
    ap.add_argument("--openings", default="/mnt/data/chess/qwen-movetoken/openings24.txt")
    ap.add_argument("--games", type=int, default=96)
    ap.add_argument("--sf", default="/usr/games/stockfish")
    ap.add_argument("--pgn", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    ea, eb = Engine(a.a, a.model), Engine(a.b, a.model)
    for e in (ea, eb):
        e.hybrid, e.margin, e.depth, e.topk, e.qdepth = True, 1e6, 2, 8, 1
    seqs = [l.strip() for l in open(a.openings) if l.strip() and not l.startswith("#")]
    sf = chess.engine.SimpleEngine.popen_uci(a.sf)
    sf.configure({"Threads": 1, "Hash": 32})
    pgn_fh = open(a.pgn, "w") if a.pgn else None
    wins = draws = losses = 0
    for g in range(a.games):
        board = chess.Board()
        op = seqs[(g // 2) % len(seqs)]
        for u in op.split():
            board.push_uci(u)
        a_white = (g % 2 == 0)
        while not board.is_game_over(claim_draw=True) and board.ply() < 160:
            eng = ea if (board.turn == chess.WHITE) == a_white else eb
            mv, _, _ = eng.move(board)
            if mv is None:
                break
            board.push(mv)
        res = board.result(claim_draw=True)
        if res == "*" or board.outcome(claim_draw=True) is None:
            info = sf.analyse(board, chess.engine.Limit(depth=12))
            sc = info["score"].pov(chess.WHITE).score(mate_score=10000)
            res = "1-0" if sc >= 200 else ("0-1" if sc <= -200 else "1/2-1/2")
        if res == "1-0":
            w, l = a_white, not a_white
        elif res == "0-1":
            w, l = not a_white, a_white
        else:
            w = l = False
        wins += bool(w); losses += bool(l); draws += (res == "1/2-1/2")
        if pgn_fh:
            pg = chess.pgn.Game.from_board(board)
            pg.headers["White"] = "A" if a_white else "B"
            pg.headers["Black"] = "B" if a_white else "A"
            pg.headers["Result"] = res
            print(pg, file=pgn_fh); print(file=pgn_fh); pgn_fh.flush()
        print(f"game {g+1}/{a.games} a_white={a_white} result={res} plies={board.ply()}", flush=True)
    sf.quit()
    if pgn_fh:
        pgn_fh.close()
    n = wins + draws + losses
    score = (wins + 0.5 * draws) / max(n, 1)
    se = math.sqrt(max(score * (1 - score), 1e-9) / max(n, 1))
    out = {"a": a.a, "b": a.b, "n": n, "a_wins": wins, "draws": draws,
           "a_losses": losses, "a_score": score, "se": se,
           "elo": (-400 * math.log10(1 / score - 1)) if 0 < score < 1 else None,
           "ci95": [score - 1.96 * se, score + 1.96 * se]}
    print(json.dumps(out, indent=1))
    if a.out:
        open(a.out, "w").write(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
