"""固定 80 字节局面记录格式（unlabeled / labeled 共用）。

offset  bytes  field
0       64     pieces[64]  0 empty, 1..6 = white P N B R Q K, 7..12 = black p n b r q k
64      1      stm        0 white, 1 black
65      1      castling   bitmask 1=WK 2=WQ 4=BK 8=BQ
66      1      ep         255 = none, else file 0..7
67      1      rule50     min(255, halfmove clock)
68      1      rep        occurrences of this position in the game so far (0,1,2+ -> 2)
69      1      phase      number of pieces on board (2..32)
70      1      result     0 unknown, 1 draw, 2 white win, 3 black win
71      1      flags      bit0 = side to move in check
72      2      cp         int16, from side-to-move POV, clipped +-32000
74      2      move       uint16 = from*64+to  (promotions default to queen)
76      1      labeled    0/1
77      3      reserved
"""
import numpy as np

REC_BYTES = 80
EMPTY = 0
PIECE_CHARS = ".PNBRQKpnbrqk"
CHAR_TO_CODE = {c: i for i, c in enumerate(PIECE_CHARS)}
CODE_TO_CHAR = {i: c for i, c in enumerate(PIECE_CHARS)}

N_PIECE = 13          # 0 empty + 12
N_SQUARE = 64
GLOBAL_SLOTS = 8
# vocab per global slot (values are clipped into range)
GLOBAL_VOCAB = (2, 16, 9, 64, 3, 64, 33, 2)
# slot order: stm, castling, ep, rule50, rep, ply, phase, in_check


def board_to_row(board, rep: int = 0, result: int = 0, cp: int = 0,
                 move: int = 0, labeled: int = 0) -> np.ndarray:
    """python-chess Board -> 80 byte uint8 row."""
    row = np.zeros(REC_BYTES, dtype=np.uint8)
    pieces = row[:64]
    pmap = board.piece_map()
    for sq, piece in pmap.items():
        pieces[sq] = CHAR_TO_CODE[piece.symbol()]
    row[64] = 0 if board.turn else 1
    row[65] = ((board.castling_rights >> 0) & 1) | (((board.castling_rights >> 7) & 1) << 1) \
        | (((board.castling_rights >> 56) & 1) << 2) | (((board.castling_rights >> 63) & 1) << 3)
    ep = board.ep_square
    row[66] = 255 if ep is None else (ep & 7)
    row[67] = min(255, board.halfmove_clock)
    row[68] = min(2, rep)
    row[69] = len(pmap)
    row[70] = result
    row[71] = 1 if board.is_check() else 0
    row[72:74] = np.frombuffer(np.int16(np.clip(cp, -32000, 32000)).tobytes(), dtype=np.uint8)
    row[74:76] = np.frombuffer(np.uint16(move).tobytes(), dtype=np.uint8)
    row[76] = labeled
    row[77] = min(63, board.ply())
    return row


def parse_labels(rows: np.ndarray):
    """[N,80] uint8 -> (cp int16, move uint16, result uint8, labeled uint8)."""
    cp = rows[:, 72:74].copy().view(np.int16).ravel()
    mv = rows[:, 74:76].copy().view(np.uint16).ravel()
    return cp, mv, rows[:, 70], rows[:, 76]


def global_values(rows: np.ndarray) -> np.ndarray:
    """[N,80] uint8 -> [N,8] int64 clipped to each slot's vocab."""
    stm = rows[:, 64].astype(np.int64)
    castling = rows[:, 65].astype(np.int64)
    ep = rows[:, 66].astype(np.int64)
    ep = np.where(ep == 255, 8, ep)                      # 8 = no ep
    rule50 = np.clip(rows[:, 67].astype(np.int64), 0, 63)
    rep = np.clip(rows[:, 68].astype(np.int64), 0, 2)
    ply = np.clip(rows[:, 77].astype(np.int64), 0, 63)
    phase = np.clip(rows[:, 69].astype(np.int64) - 2, 0, 32)
    chk = rows[:, 71].astype(np.int64)
    return np.stack([stm, castling, ep, rule50, rep, ply, phase, chk], axis=1)
