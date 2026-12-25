"""Chess tokenisation / features / 73-plane action mapping for Qwen3.5 E1.

No Qwen internals are modified: we only add tokenizer entries and build
inputs_embeds for the existing causal text model.
"""
from __future__ import annotations

import chess
import numpy as np
from transformers import AutoTokenizer

PIECE_CHARS = ".PNBRQKpnbrqk"
N_PIECE = 13
N_SQUARE = 64

# 8 directions, (df, dr). 0=E, 1=NE, 2=N, 3=NW, 4=W, 5=SW, 6=S, 7=SE.
DIRS = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]
KNIGHT_DELTAS = [(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)]

SQUARE_TOKENS = [f"<sq_{chess.square_name(sq)}>" for sq in range(64)]

# Global slots: stm, castling, ep, rule50, rep, ply, phase, check
GLOBAL_SLOTS = [
    [f"<stm_{i}>" for i in range(2)],
    [f"<castle_{i}>" for i in range(16)],
    [f"<ep_{i}>" for i in range(9)],           # 8 = no ep
    [f"<rule50_{i}>" for i in range(64)],
    [f"<rep_{i}>" for i in range(3)],
    [f"<ply_{i}>" for i in range(64)],
    [f"<phase_{i}>" for i in range(33)],
    [f"<check_{i}>" for i in range(2)],
    # B group: global NNUE-ish summaries
    [f"<mat_{i}>" for i in range(33)],          # material diff, -16..16 offset
    [f"<passedw_{i}>" for i in range(9)],
    [f"<passedb_{i}>" for i in range(9)],
    [f"<ksw_{i}>" for i in range(16)],
    [f"<ksb_{i}>" for i in range(16)],
    [f"<mobw_{i}>" for i in range(65)],         # clipped total attacks 0..64
    [f"<mobb_{i}>" for i in range(65)],
    [f"<openf_{i}>" for i in range(9)],
]
GLOBAL_TOKENS = [t for slot in GLOBAL_SLOTS for t in slot]

# 73 planes x 64 from-squares.
MOVE_TOKENS = [f"<mv_{i:04d}>" for i in range(64 * 73)]
VALUE_TOKENS = ["<wdl_win>", "<wdl_draw>", "<wdl_loss>"]
SPECIAL_TOKENS = ["<MOVE>", "<VALUE>"]

ALL_NEW_TOKENS = SQUARE_TOKENS + GLOBAL_TOKENS + MOVE_TOKENS + VALUE_TOKENS + SPECIAL_TOKENS


def build_tokenizer(model_dir: str):
    tok = AutoTokenizer.from_pretrained(model_dir)
    existing = set(tok.get_vocab().keys())
    to_add = [t for t in ALL_NEW_TOKENS if t not in existing]
    if to_add:
        tok.add_special_tokens({"additional_special_tokens": to_add})
    return tok


def token_maps(tok):
    sq_ids = np.array([tok.convert_tokens_to_ids(t) for t in SQUARE_TOKENS], dtype=np.int64)
    glob_ids = []
    for slot in GLOBAL_SLOTS:
        glob_ids.append(np.array([tok.convert_tokens_to_ids(t) for t in slot], dtype=np.int64))
    move_ids = np.array([tok.convert_tokens_to_ids(t) for t in MOVE_TOKENS], dtype=np.int64)
    value_ids = np.array([tok.convert_tokens_to_ids(t) for t in VALUE_TOKENS], dtype=np.int64)
    move_special = tok.convert_tokens_to_ids("<MOVE>")
    value_special = tok.convert_tokens_to_ids("<VALUE>")
    return {
        "sq": sq_ids,
        "glob": glob_ids,
        "move": move_ids,
        "value": value_ids,
        "move_special": int(move_special),
        "value_special": int(value_special),
    }


def row_to_board(pieces: np.ndarray, g: np.ndarray) -> chess.Board:
    b = chess.Board(None)
    for sq, c in enumerate(pieces):
        if c:
            b.set_piece_at(int(sq), chess.Piece.from_symbol(PIECE_CHARS[int(c)]))
    b.turn = bool(int(g[0]) == 0)  # 0 = white to move
    cr = int(g[1])
    b.castling_rights = 0
    if cr & 1: b.castling_rights |= chess.BB_A1
    if cr & 2: b.castling_rights |= chess.BB_H1
    if cr & 4: b.castling_rights |= chess.BB_A8
    if cr & 8: b.castling_rights |= chess.BB_H8
    ep = int(g[2])
    b.ep_square = None if ep == 8 else chess.square(ep, 5 if b.turn else 2)
    b.halfmove_clock = int(g[3])
    b.fullmove_number = 1
    return b


def global_categories(g: np.ndarray) -> np.ndarray:
    """[8] uint8 raw record globals -> categories clipped to each slot."""
    out = np.zeros(8, dtype=np.int64)
    out[0] = int(g[0])                        # 0/1
    out[1] = int(g[1])                        # 0..15
    ep = int(g[2])
    out[2] = 8 if ep == 255 else ep           # 0..8
    out[3] = min(int(g[3]), 63)               # rule50
    out[4] = min(int(g[4]), 2)                # rep
    out[5] = min(int(g[5]), 63)               # ply
    out[6] = max(0, min(int(g[6]), 32))       # phase (global_values already pieces-2)
    out[7] = int(g[7])                        # check
    return out


def _mask_from_attackers(b: chess.Board, color: chess.Color, sq: int) -> int:
    mask = 0
    for a in b.attackers(color, sq):
        p = b.piece_at(a)
        if p is not None:
            mask |= 1 << (p.piece_type - 1)
    return mask


def _dir_index(df: int, dr: int) -> int:
    sdf = (df > 0) - (df < 0)
    sdr = (dr > 0) - (dr < 0)
    for i, (a, c) in enumerate(DIRS):
        if (a, c) == (sdf, sdr):
            return i
    return 0


def _pawn_state(b: chess.Board, sq: int, file_counts_w, file_counts_b):
    p = b.piece_at(sq)
    if p is None or p.piece_type != chess.PAWN:
        return 0, 0
    color = p.color
    f, r = chess.square_file(sq), chess.square_rank(sq)
    own_pawns = b.pieces(chess.PAWN, color)
    enemy = not color
    enemy_pawns = b.pieces(chess.PAWN, enemy)
    own_counts = file_counts_w if color == chess.WHITE else file_counts_b
    flags = 0
    # passed: no enemy pawn on same/adjacent file ahead
    passed = True
    for ef in (f - 1, f, f + 1):
        if 0 <= ef < 8:
            for esq in chess.SquareSet(enemy_pawns & chess.BB_FILES[ef]):
                er = chess.square_rank(esq)
                if (color == chess.WHITE and er > r) or (color == chess.BLACK and er < r):
                    passed = False
                    break
        if not passed:
            break
    if passed: flags |= 1
    # isolated: no own pawn on adjacent files
    isolated = True
    for of in (f - 1, f + 1):
        if 0 <= of < 8 and (own_pawns & chess.BB_FILES[of]):
            isolated = False
            break
    if isolated: flags |= 2
    if own_counts[f] > 1: flags |= 4
    # backward: no own pawn on adjacent file at/behind this rank
    backward = True
    for of in (f - 1, f + 1):
        if 0 <= of < 8:
            for osq in chess.SquareSet(own_pawns & chess.BB_FILES[of]):
                orank = chess.square_rank(osq)
                if (color == chess.WHITE and orank <= r) or (color == chess.BLACK and orank >= r):
                    backward = False
                    break
        if not backward:
            break
    if backward and not isolated:
        flags |= 8
    fr = r + (1 if color == chess.WHITE else -1)
    if 0 <= fr <= 7 and b.piece_at(chess.square(f, fr)) is not None:
        flags |= 16
    if b.attackers(color, sq) & own_pawns:
        flags |= 32
    return 1 + flags, (1 if passed else 0)


def features(pieces: np.ndarray, g: np.ndarray):
    """Per-square A+B features + 8 extra global categories."""
    b = row_to_board(pieces, g)
    att_w = np.zeros(64, dtype=np.uint8)
    att_b = np.zeros(64, dtype=np.uint8)
    defender = np.zeros(64, dtype=np.uint8)
    pin = np.zeros(64, dtype=np.uint8)
    hanging = np.zeros(64, dtype=np.uint8)
    pawn = np.zeros(64, dtype=np.uint8)
    kingw = np.zeros(64, dtype=np.uint8)
    kingb = np.zeros(64, dtype=np.uint8)
    mobility = np.zeros(64, dtype=np.uint8)
    open_file = np.zeros(64, dtype=np.uint8)

    kw, kb = b.king(chess.WHITE), b.king(chess.BLACK)
    pawns_w = b.pieces(chess.PAWN, chess.WHITE)
    pawns_b = b.pieces(chess.PAWN, chess.BLACK)
    counts_w = [0] * 8
    counts_b = [0] * 8
    for sq in chess.SquareSet(pawns_w):
        counts_w[chess.square_file(sq)] += 1
    for sq in chess.SquareSet(pawns_b):
        counts_b[chess.square_file(sq)] += 1
    file_state = []
    for f in range(8):
        if counts_w[f] == 0 and counts_b[f] == 0:
            file_state.append(2)
        elif counts_w[f] == 0 or counts_b[f] == 0:
            file_state.append(1)
        else:
            file_state.append(0)
    passed_w = passed_b = 0
    mob_w = mob_b = 0
    for sq in range(64):
        aw = _mask_from_attackers(b, chess.WHITE, sq)
        ab = _mask_from_attackers(b, chess.BLACK, sq)
        att_w[sq] = aw
        att_b[sq] = ab
        if kw is not None:
            kingw[sq] = max(abs(chess.square_file(sq) - chess.square_file(kw)),
                            abs(chess.square_rank(sq) - chess.square_rank(kw)))
        else:
            kingw[sq] = 7
        if kb is not None:
            kingb[sq] = max(abs(chess.square_file(sq) - chess.square_file(kb)),
                            abs(chess.square_rank(sq) - chess.square_rank(kb)))
        else:
            kingb[sq] = 7
        open_file[sq] = file_state[chess.square_file(sq)]
        p = b.piece_at(sq)
        if p is None:
            continue
        own = aw if p.color == chess.WHITE else ab
        opp = ab if p.color == chess.WHITE else aw
        defender[sq] = own
        n = int(opp).bit_count()
        hanging[sq] = 0 if n == 0 else (1 if n == 1 else 2)
        if b.is_pinned(p.color, sq):
            k = b.king(p.color)
            if k is not None:
                pin[sq] = 1 + _dir_index(chess.square_file(sq) - chess.square_file(k),
                                         chess.square_rank(sq) - chess.square_rank(k))
        # mobility of the piece on this square (pseudo-legal attacks)
        n_mob = len(b.attacks(sq))
        mobility[sq] = min(n_mob, 15)
        if p.color == chess.WHITE:
            mob_w += n_mob
        else:
            mob_b += n_mob
        if p.piece_type == chess.PAWN:
            ps, passed = _pawn_state(b, sq, counts_w, counts_b)
            pawn[sq] = ps
            if p.color == chess.WHITE:
                passed_w += passed
            else:
                passed_b += passed

    vals = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}
    material = 0
    for sq in chess.SquareSet(b.occupied):
        p = b.piece_at(sq)
        if p is not None:
            material += vals[p.piece_type] * (1 if p.color == chess.WHITE else -1)
    ks_w = ks_b = 0
    if kw is not None:
        ring = [s for s in chess.SquareSet(chess.BB_KING_ATTACKS[kw])]
        ks_w = sum(1 for s in ring if b.attackers(chess.BLACK, s))
    if kb is not None:
        ring = [s for s in chess.SquareSet(chess.BB_KING_ATTACKS[kb])]
        ks_b = sum(1 for s in ring if b.attackers(chess.WHITE, s))
    open_files = sum(1 for f in range(8) if counts_w[f] == 0 and counts_b[f] == 0)
    extra = np.array([
        max(0, min(material + 16, 32)),
        min(passed_w, 8), min(passed_b, 8),
        min(ks_w, 15), min(ks_b, 15),
        min(mob_w, 64), min(mob_b, 64),
        min(open_files, 8),
    ], dtype=np.int64)
    return {
        "attw": att_w, "attb": att_b, "def": defender, "pin": pin, "hang": hanging,
        "pawn": pawn, "kingw": kingw, "kingb": kingb, "mob": mobility, "open": open_file,
    }, extra

def _promo_plane(board: chess.Board, f: int, t: int, promo: int) -> int:
    df = chess.square_file(t) - chess.square_file(f)
    side = 1 if board.turn == chess.WHITE else -1
    if df == 0:
        d = 0
    elif df * side > 0:
        d = 1
    else:
        d = 2
    idx = {chess.KNIGHT: 0, chess.BISHOP: 1, chess.ROOK: 2}[promo]
    return 64 + idx * 3 + d


def _normalize_castle(board: chess.Board, move: chess.Move) -> chess.Move:
    if board.is_castling(move):
        k = board.king(board.turn)
        if k is not None:
            rook = move.to_square
            to = chess.square(6 if chess.square_file(rook) > chess.square_file(k) else 2,
                              chess.square_rank(k))
            return chess.Move(k, to)
    return move


def move_to_action(board: chess.Board, move: chess.Move) -> int:
    move = _normalize_castle(board, move)
    f, t = move.from_square, move.to_square
    df = chess.square_file(t) - chess.square_file(f)
    dr = chess.square_rank(t) - chess.square_rank(f)
    p = board.piece_at(f)
    promo = move.promotion
    if promo is None and p is not None and p.piece_type == chess.PAWN:
        if chess.square_rank(t) in (0, 7):
            promo = chess.QUEEN
    if promo in (chess.KNIGHT, chess.BISHOP, chess.ROOK):
        plane = _promo_plane(board, f, t, promo)
    elif abs(df) == 1 and abs(dr) == 2 or abs(df) == 2 and abs(dr) == 1:
        plane = 56 + KNIGHT_DELTAS.index((df, dr))
    else:
        di = _dir_index(df, dr)
        dist = max(abs(df), abs(dr))
        if dist < 1 or dist > 7:
            raise ValueError(f"bad move {move.uci()} {f}->{t}")
        plane = di * 7 + (dist - 1)
    return f * 73 + plane


def move_from_shard(board: chess.Board, mv: int) -> chess.Move:
    """80-byte shard stores from*64+to; promotions default queen."""
    if mv <= 0:
        raise ValueError("empty move")
    f, t = divmod(int(mv), 64)
    p = board.piece_at(f)
    promo = None
    if p is not None and p.piece_type == chess.PAWN and chess.square_rank(t) in (0, 7):
        promo = chess.QUEEN
    mv = chess.Move(f, t, promotion=promo)
    return _normalize_castle(board, mv)


def target_action(pieces: np.ndarray, g: np.ndarray, mv: int) -> int:
    b = row_to_board(pieces, g)
    return move_to_action(b, move_from_shard(b, mv))


def legal_actions(board: chess.Board) -> np.ndarray:
    return np.array([move_to_action(board, m) for m in board.legal_moves], dtype=np.int64)


def action_uci(board: chess.Board, action: int) -> str:
    """Debug helper: action id -> UCI (requires searching legal moves)."""
    for m in board.legal_moves:
        if move_to_action(board, m) == action:
            return m.uci()
    return "?"
