import time, chess
from player import Player

p = Player("model")
boards = [chess.Board()]
b = chess.Board()
for u in "e2e4 e7e5 g1f3 b8c6".split(): b.push_uci(u)
boards.append(b)
b2 = chess.Board()
for u in "d2d4 g8f6 c2c4 e7e6".split(): b2.push_uci(u)
boards.append(b2)
for i, bd in enumerate(boards):
    t = time.perf_counter(); mv = p.act(bd); dt = time.perf_counter() - t
    print(i, bd.fen(), "->", mv.uci(), "legal", mv in bd.legal_moves, f"{dt*1000:.1f}ms")
