#!/usr/bin/env python3
"""Label DAgger positions with SF depth: eval before, SF best, eval after model move."""
import argparse, json, multiprocessing as mp, sys
import chess, chess.engine

_G = {}


def _init(rows, depth):
    _G["rows"] = rows
    _G["depth"] = depth
    _G["sf"] = chess.engine.SimpleEngine.popen_uci("/tmp/stockfish")
    _G["sf"].configure({"Threads": 1, "Hash": 32})


def _work(rng):
    lo, hi = rng
    sf = _G["sf"]
    out = []
    for i in range(lo, hi):
        r = _G["rows"][i]
        b = chess.Board(r["fen"])
        our = chess.WHITE if r["color"] == "white" else chess.BLACK
        try:
            info = sf.analyse(b, chess.engine.Limit(depth=_G["depth"]))
            before = info["score"].pov(our).score(mate_score=10000)
            best = (info.get("pv") or [None])[0]
            mv = chess.Move.from_uci(r["move"])
            b.push(mv)
            info2 = sf.analyse(b, chess.engine.Limit(depth=_G["depth"]))
            after = info2["score"].pov(our).score(mate_score=10000)
            loss = before - after
            out.append({"fen": r["fen"], "move": r["move"],
                        "sf_best": best.uci() if best else None,
                        "loss": loss, "cp": before, "color": r["color"],
                        "ply": r["ply"], "game": r["game"], "opening": r["opening"]})
        except Exception as e:
            out.append({"fen": r["fen"], "move": r["move"], "error": str(e)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--depth", type=int, default=10)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--chunk", type=int, default=100)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.inp) if l.strip()]
    print("rows", len(rows), flush=True)
    ranges = [(s, min(s + a.chunk, len(rows))) for s in range(0, len(rows), a.chunk)]
    out = []
    with mp.Pool(a.workers, initializer=_init, initargs=(rows, a.depth)) as pool:
        for i, part in enumerate(pool.imap(_work, ranges)):
            out.extend(part)
            if i % 5 == 0:
                print(f"{min((i+1)*a.chunk, len(rows))}/{len(rows)}", flush=True)
    ok = [r for r in out if "error" not in r]
    with open(a.out, "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    print("labeled", len(ok), "errors", len(out) - len(ok), flush=True)


if __name__ == "__main__":
    main()
