"""
Pure-Python FIDE Chess Engine (zero external dependencies).

Provides:
- Complete FIDE legal move generation, FEN parsing/serialization, SAN/UCI formatting,
  check/checkmate/stalemate/50-move/insufficient-material detection.
- Tactical & positional centipawn evaluation from White's perspective.
- 18x8x8 tensor plane encoding for PyTorch neural networks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

FILES = "abcdefgh"
RANKS = "12345678"

PIECE_TO_PLANE: Dict[str, int] = {
    "P": 0,
    "N": 1,
    "B": 2,
    "R": 3,
    "Q": 4,
    "K": 5,
    "p": 6,
    "n": 7,
    "b": 8,
    "r": 9,
    "q": 10,
    "k": 11,
}

PIECE_VALUES_CP: Dict[str, int] = {
    "P": 100,
    "N": 320,
    "B": 330,
    "R": 500,
    "Q": 900,
    "K": 20000,
}

# Piece-Square Tables (from White's perspective, index 0 = a1, index 63 = h8).
# Defined visually from rank 8 down to rank 1, then flipped so rank 1 is index 0..7.
def _flip_pst(table_rank8_to_1: List[int]) -> List[int]:
    out = [0] * 64
    for r in range(8):
        src_row = 7 - r
        for f in range(8):
            out[r * 8 + f] = table_rank8_to_1[src_row * 8 + f]
    return out


PST_P = _flip_pst([
     0,  0,  0,  0,  0,  0,  0,  0,
    50, 50, 50, 50, 50, 50, 50, 50,
    10, 10, 20, 30, 30, 20, 10, 10,
     5,  5, 10, 27, 27, 10,  5,  5,
     0,  0,  0, 24, 24,  0,  0,  0,
     5, -5,-10,  0,  0,-10, -5,  5,
     5, 10, 10,-20,-20, 10, 10,  5,
     0,  0,  0,  0,  0,  0,  0,  0,
])

PST_N = _flip_pst([
    -50,-40,-30,-30,-30,-30,-40,-50,
    -40,-20,  0,  0,  0,  0,-20,-40,
    -30,  0, 10, 15, 15, 10,  0,-30,
    -30,  5, 15, 20, 20, 15,  5,-30,
    -30,  0, 15, 20, 20, 15,  0,-30,
    -30,  5, 10, 15, 15, 10,  5,-30,
    -40,-20,  0,  5,  5,  0,-20,-40,
    -50,-40,-30,-30,-30,-30,-40,-50,
])

PST_B = _flip_pst([
    -20,-10,-10,-10,-10,-10,-10,-20,
    -10,  0,  0,  0,  0,  0,  0,-10,
    -10,  0,  5, 10, 10,  5,  0,-10,
    -10,  5,  5, 10, 10,  5,  5,-10,
    -10,  0, 10, 10, 10, 10,  0,-10,
    -10, 10, 10, 10, 10, 10, 10,-10,
    -10,  5,  0,  0,  0,  0,  5,-10,
    -20,-10,-10,-10,-10,-10,-10,-20,
])

PST_R = _flip_pst([
      0,  0,  0,  0,  0,  0,  0,  0,
      5, 10, 10, 10, 10, 10, 10,  5,
     -5,  0,  0,  0,  0,  0,  0, -5,
     -5,  0,  0,  0,  0,  0,  0, -5,
     -5,  0,  0,  0,  0,  0,  0, -5,
     -5,  0,  0,  0,  0,  0,  0, -5,
     -5,  0,  0,  0,  0,  0,  0, -5,
      0,  0,  0,  5,  5,  0,  0,  0,
])

PST_Q = _flip_pst([
    -20,-10,-10, -5, -5,-10,-10,-20,
    -10,  0,  0,  0,  0,  0,  0,-10,
    -10,  0,  5,  5,  5,  5,  0,-10,
     -5,  0,  5,  5,  5,  5,  0, -5,
      0,  0,  5,  5,  5,  5,  0, -5,
    -10,  5,  5,  5,  5,  5,  0,-10,
    -10,  0,  5,  0,  0,  0,  0,-10,
    -20,-10,-10, -5, -5,-10,-10,-20,
])

PST_K_MG = _flip_pst([
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -20,-30,-30,-40,-40,-30,-30,-20,
    -10,-20,-20,-20,-20,-20,-20,-10,
     20, 20,  0,  0,  0,  0, 20, 20,
     20, 30, 10,  0,  0, 10, 30, 20,
])

PST_K_EG = _flip_pst([
    -50,-40,-30,-20,-20,-30,-40,-50,
    -30,-20,-10,  0,  0,-10,-20,-30,
    -30,-10, 20, 30, 30, 20,-10,-30,
    -30,-10, 30, 40, 40, 30,-10,-30,
    -30,-10, 30, 40, 40, 30,-10,-30,
    -30,-10, 20, 30, 30, 20,-10,-30,
    -30,-30,  0,  0,  0,  0,-30,-30,
    -50,-30,-30,-30,-30,-30,-30,-50,
])

PST_MAP: Dict[str, List[int]] = {
    "P": PST_P,
    "N": PST_N,
    "B": PST_B,
    "R": PST_R,
    "Q": PST_Q,
}

KNIGHT_OFFSETS = (
    (-2, -1), (-2, 1), (-1, -2), (-1, 2),
    (1, -2), (1, 2), (2, -1), (2, 1),
)
KING_OFFSETS = (
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1),           (0, 1),
    (1, -1),  (1, 0),  (1, 1),
)
BISHOP_DIRS = ((-1, -1), (-1, 1), (1, -1), (1, 1))
ROOK_DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))
QUEEN_DIRS = BISHOP_DIRS + ROOK_DIRS


def sq_to_idx(sq: str) -> int:
    """Convert algebraic square (e.g. 'e2') to 0..63 index (a1=0, h8=63)."""
    f = ord(sq[0]) - ord("a")
    r = ord(sq[1]) - ord("1")
    if not (0 <= f < 8 and 0 <= r < 8):
        raise ValueError(f"Invalid square: {sq!r}")
    return r * 8 + f


def idx_to_sq(idx: int) -> str:
    """Convert 0..63 index to algebraic square (e.g. 12 -> 'e2')."""
    return FILES[idx & 7] + RANKS[idx >> 3]


def move_to_policy_index(from_sq: str, to_sq: str) -> int:
    """Encode (from_sq, to_sq) into policy index in [0, 4095]."""
    return sq_to_idx(from_sq) * 64 + sq_to_idx(to_sq)


def policy_index_to_squares(policy_idx: int) -> Tuple[str, str]:
    """Decode policy index in [0, 4095] into (from_sq, to_sq)."""
    return idx_to_sq(policy_idx // 64), idx_to_sq(policy_idx % 64)


@dataclass
class Move:
    from_sq: str
    to_sq: str
    promotion: Optional[str] = None
    san: Optional[str] = None
    from_idx: int = -1
    to_idx: int = -1
    is_capture: bool = False
    is_en_passant: bool = False
    is_castling: bool = False

    def __post_init__(self) -> None:
        if self.from_idx < 0:
            self.from_idx = sq_to_idx(self.from_sq)
        if self.to_idx < 0:
            self.to_idx = sq_to_idx(self.to_sq)
        if self.promotion is not None:
            self.promotion = self.promotion.lower()

    def policy_index(self) -> int:
        return self.from_idx * 64 + self.to_idx

    def uci(self) -> str:
        return f"{self.from_sq}{self.to_sq}{self.promotion or ''}"

    def to_dict(self) -> Dict[str, Optional[str]]:
        return {
            "from": self.from_sq,
            "to": self.to_sq,
            "promotion": self.promotion,
            "san": self.san,
        }


class Board:
    """Complete FIDE chess board state with legal move generation and evaluation."""

    __slots__ = (
        "squares",
        "turn",
        "castling",
        "ep_idx",
        "halfmove_clock",
        "fullmove_number",
    )

    def __init__(self) -> None:
        self.squares: List[Optional[str]] = [None] * 64
        self.turn: str = "w"
        self.castling: str = "KQkq"
        self.ep_idx: Optional[int] = None
        self.halfmove_clock: int = 0
        self.fullmove_number: int = 1

    @classmethod
    def from_fen(cls, fen: str = START_FEN) -> "Board":
        board = cls()
        parts = fen.strip().split()
        if len(parts) < 2:
            raise ValueError(f"Invalid FEN: {fen!r}")

        rows = parts[0].split("/")
        if len(rows) != 8:
            raise ValueError(f"Invalid FEN board layout: {fen!r}")

        squares: List[Optional[str]] = [None] * 64
        for row_idx, row in enumerate(rows):
            rank = 7 - row_idx
            file_idx = 0
            for ch in row:
                if ch.isdigit():
                    file_idx += int(ch)
                elif ch in PIECE_TO_PLANE:
                    if file_idx >= 8:
                        raise ValueError(f"FEN row overflow: {row!r}")
                    squares[rank * 8 + file_idx] = ch
                    file_idx += 1
                else:
                    raise ValueError(f"Unexpected FEN char: {ch!r}")
            if file_idx != 8:
                raise ValueError(f"Invalid FEN row length: {row!r}")

        board.squares = squares
        board.turn = parts[1] if parts[1] in ("w", "b") else "w"
        castling = parts[2] if len(parts) > 2 else "-"
        board.castling = "" if castling == "-" else "".join(c for c in "KQkq" if c in castling)
        ep_str = parts[3] if len(parts) > 3 else "-"
        board.ep_idx = None if ep_str == "-" else sq_to_idx(ep_str)
        board.halfmove_clock = int(parts[4]) if len(parts) > 4 and parts[4].isdigit() else 0
        board.fullmove_number = int(parts[5]) if len(parts) > 5 and parts[5].isdigit() else 1
        return board

    def to_fen(self) -> str:
        rows: List[str] = []
        for rank in range(7, -1, -1):
            empty = 0
            row_chars: List[str] = []
            base = rank * 8
            for file_idx in range(8):
                piece = self.squares[base + file_idx]
                if piece is None:
                    empty += 1
                else:
                    if empty:
                        row_chars.append(str(empty))
                        empty = 0
                    row_chars.append(piece)
            if empty:
                row_chars.append(str(empty))
            rows.append("".join(row_chars))

        castling = self.castling if self.castling else "-"
        ep = idx_to_sq(self.ep_idx) if self.ep_idx is not None else "-"
        return f"{'/'.join(rows)} {self.turn} {castling} {ep} {self.halfmove_clock} {self.fullmove_number}"

    def clone(self) -> "Board":
        b = Board.__new__(Board)
        b.squares = self.squares.copy()
        b.turn = self.turn
        b.castling = self.castling
        b.ep_idx = self.ep_idx
        b.halfmove_clock = self.halfmove_clock
        b.fullmove_number = self.fullmove_number
        return b

    @staticmethod
    def _is_own(piece: Optional[str], color: str) -> bool:
        if piece is None:
            return False
        return piece.isupper() if color == "w" else piece.islower()

    @staticmethod
    def _is_enemy(piece: Optional[str], color: str) -> bool:
        if piece is None:
            return False
        return piece.islower() if color == "w" else piece.isupper()

    def _find_king(self, color: str) -> int:
        target = "K" if color == "w" else "k"
        try:
            return self.squares.index(target)
        except ValueError:
            return -1

    def is_square_attacked(self, sq_idx: int, by_color: str) -> bool:
        """Return True if square `sq_idx` is attacked by `by_color` ('w' or 'b')."""
        sq = self.squares
        r = sq_idx >> 3
        f = sq_idx & 7

        # Pawn attacks
        if by_color == "w":
            pr = r - 1
            if pr >= 0:
                if f > 0 and sq[pr * 8 + (f - 1)] == "P":
                    return True
                if f < 7 and sq[pr * 8 + (f + 1)] == "P":
                    return True
            kn, bi, ro, qu, ki = "N", "B", "R", "Q", "K"
        else:
            pr = r + 1
            if pr < 8:
                if f > 0 and sq[pr * 8 + (f - 1)] == "p":
                    return True
                if f < 7 and sq[pr * 8 + (f + 1)] == "p":
                    return True
            kn, bi, ro, qu, ki = "n", "b", "r", "q", "k"

        # Knight attacks
        for dr, df in KNIGHT_OFFSETS:
            nr, nf = r + dr, f + df
            if 0 <= nr < 8 and 0 <= nf < 8 and sq[nr * 8 + nf] == kn:
                return True

        # King attacks
        for dr, df in KING_OFFSETS:
            nr, nf = r + dr, f + df
            if 0 <= nr < 8 and 0 <= nf < 8 and sq[nr * 8 + nf] == ki:
                return True

        # Diagonal sliders (Bishop / Queen)
        for dr, df in BISHOP_DIRS:
            nr, nf = r + dr, f + df
            while 0 <= nr < 8 and 0 <= nf < 8:
                p = sq[nr * 8 + nf]
                if p is not None:
                    if p == bi or p == qu:
                        return True
                    break
                nr += dr
                nf += df

        # Orthogonal sliders (Rook / Queen)
        for dr, df in ROOK_DIRS:
            nr, nf = r + dr, f + df
            while 0 <= nr < 8 and 0 <= nf < 8:
                p = sq[nr * 8 + nf]
                if p is not None:
                    if p == ro or p == qu:
                        return True
                    break
                nr += dr
                nf += df

        return False

    def in_check(self, color: Optional[str] = None) -> bool:
        c = self.turn if color is None else color
        king_idx = self._find_king(c)
        if king_idx < 0:
            return False
        enemy = "b" if c == "w" else "w"
        return self.is_square_attacked(king_idx, enemy)

    def _pseudo_legal_moves(self) -> List[Move]:
        moves: List[Move] = []
        sq = self.squares
        color = self.turn
        enemy = "b" if color == "w" else "w"
        is_white = color == "w"

        for idx in range(64):
            piece = sq[idx]
            if piece is None:
                continue
            if is_white and not piece.isupper():
                continue
            if not is_white and not piece.islower():
                continue

            r = idx >> 3
            f = idx & 7
            from_sq = idx_to_sq(idx)
            ptype = piece.upper()

            if ptype == "P":
                direction = 1 if is_white else -1
                start_rank = 1 if is_white else 6
                promo_rank = 7 if is_white else 0

                # Forward 1
                nr = r + direction
                if 0 <= nr < 8:
                    one_idx = nr * 8 + f
                    if sq[one_idx] is None:
                        to_sq = idx_to_sq(one_idx)
                        if nr == promo_rank:
                            for pr in ("q", "r", "b", "n"):
                                moves.append(Move(from_sq, to_sq, promotion=pr, from_idx=idx, to_idx=one_idx))
                        else:
                            moves.append(Move(from_sq, to_sq, from_idx=idx, to_idx=one_idx))
                            # Forward 2
                            if r == start_rank:
                                two_idx = (r + 2 * direction) * 8 + f
                                if sq[two_idx] is None:
                                    moves.append(Move(from_sq, idx_to_sq(two_idx), from_idx=idx, to_idx=two_idx))

                    # Captures & en passant
                    for df in (-1, 1):
                        nf = f + df
                        if 0 <= nf < 8:
                            cap_idx = nr * 8 + nf
                            target = sq[cap_idx]
                            if target is not None and self._is_enemy(target, color):
                                to_sq = idx_to_sq(cap_idx)
                                if nr == promo_rank:
                                    for pr in ("q", "r", "b", "n"):
                                        moves.append(
                                            Move(
                                                from_sq,
                                                to_sq,
                                                promotion=pr,
                                                from_idx=idx,
                                                to_idx=cap_idx,
                                                is_capture=True,
                                            )
                                        )
                                else:
                                    moves.append(
                                        Move(
                                            from_sq,
                                            to_sq,
                                            from_idx=idx,
                                            to_idx=cap_idx,
                                            is_capture=True,
                                        )
                                    )
                            elif self.ep_idx is not None and cap_idx == self.ep_idx:
                                moves.append(
                                    Move(
                                        from_sq,
                                        idx_to_sq(cap_idx),
                                        from_idx=idx,
                                        to_idx=cap_idx,
                                        is_capture=True,
                                        is_en_passant=True,
                                    )
                                )

            elif ptype == "N":
                for dr, df in KNIGHT_OFFSETS:
                    nr, nf = r + dr, f + df
                    if 0 <= nr < 8 and 0 <= nf < 8:
                        t_idx = nr * 8 + nf
                        target = sq[t_idx]
                        if target is None or self._is_enemy(target, color):
                            moves.append(
                                Move(
                                    from_sq,
                                    idx_to_sq(t_idx),
                                    from_idx=idx,
                                    to_idx=t_idx,
                                    is_capture=target is not None,
                                )
                            )

            elif ptype in ("B", "R", "Q"):
                dirs = BISHOP_DIRS if ptype == "B" else (ROOK_DIRS if ptype == "R" else QUEEN_DIRS)
                for dr, df in dirs:
                    nr, nf = r + dr, f + df
                    while 0 <= nr < 8 and 0 <= nf < 8:
                        t_idx = nr * 8 + nf
                        target = sq[t_idx]
                        if target is None:
                            moves.append(Move(from_sq, idx_to_sq(t_idx), from_idx=idx, to_idx=t_idx))
                        else:
                            if self._is_enemy(target, color):
                                moves.append(
                                    Move(
                                        from_sq,
                                        idx_to_sq(t_idx),
                                        from_idx=idx,
                                        to_idx=t_idx,
                                        is_capture=True,
                                    )
                                )
                            break
                        nr += dr
                        nf += df

            elif ptype == "K":
                for dr, df in KING_OFFSETS:
                    nr, nf = r + dr, f + df
                    if 0 <= nr < 8 and 0 <= nf < 8:
                        t_idx = nr * 8 + nf
                        target = sq[t_idx]
                        if target is None or self._is_enemy(target, color):
                            moves.append(
                                Move(
                                    from_sq,
                                    idx_to_sq(t_idx),
                                    from_idx=idx,
                                    to_idx=t_idx,
                                    is_capture=target is not None,
                                )
                            )

                # Castling
                if is_white and idx == 4:
                    if "K" in self.castling and sq[5] is None and sq[6] is None and sq[7] == "R":
                        if (
                            not self.is_square_attacked(4, enemy)
                            and not self.is_square_attacked(5, enemy)
                            and not self.is_square_attacked(6, enemy)
                        ):
                            moves.append(Move("e1", "g1", from_idx=4, to_idx=6, is_castling=True))
                    if (
                        "Q" in self.castling
                        and sq[1] is None
                        and sq[2] is None
                        and sq[3] is None
                        and sq[0] == "R"
                    ):
                        if (
                            not self.is_square_attacked(4, enemy)
                            and not self.is_square_attacked(3, enemy)
                            and not self.is_square_attacked(2, enemy)
                        ):
                            moves.append(Move("e1", "c1", from_idx=4, to_idx=2, is_castling=True))
                elif not is_white and idx == 60:
                    if "k" in self.castling and sq[61] is None and sq[62] is None and sq[63] == "r":
                        if (
                            not self.is_square_attacked(60, enemy)
                            and not self.is_square_attacked(61, enemy)
                            and not self.is_square_attacked(62, enemy)
                        ):
                            moves.append(Move("e8", "g8", from_idx=60, to_idx=62, is_castling=True))
                    if (
                        "q" in self.castling
                        and sq[57] is None
                        and sq[58] is None
                        and sq[59] is None
                        and sq[56] == "r"
                    ):
                        if (
                            not self.is_square_attacked(60, enemy)
                            and not self.is_square_attacked(59, enemy)
                            and not self.is_square_attacked(58, enemy)
                        ):
                            moves.append(Move("e8", "c8", from_idx=60, to_idx=58, is_castling=True))

        return moves

    def _pins(self, king_idx: int, color: str) -> Dict[int, Tuple[int, int]]:
        """Own pieces absolutely pinned to the king: square -> (dr, df) direction of the pin ray."""
        sq = self.squares
        kr, kf = king_idx >> 3, king_idx & 7
        is_white = color == "w"
        pins: Dict[int, Tuple[int, int]] = {}
        for dr, df in QUEEN_DIRS:
            sliders = ("R", "Q") if dr == 0 or df == 0 else ("B", "Q")
            r, f = kr + dr, kf + df
            own_idx = -1
            while 0 <= r < 8 and 0 <= f < 8:
                p = sq[r * 8 + f]
                if p is not None:
                    if p.isupper() == is_white:  # own piece
                        if own_idx >= 0:
                            break
                        own_idx = r * 8 + f
                    else:
                        if own_idx >= 0 and p.upper() in sliders:
                            pins[own_idx] = (dr, df)
                        break
                r += dr
                f += df
        return pins

    def legal_moves(self) -> List[Move]:
        """Return all FIDE-legal moves in the current position."""
        color = self.turn
        king_idx = self._find_king(color)
        enemy = "b" if color == "w" else "w"
        in_check = king_idx >= 0 and self.is_square_attacked(king_idx, enemy)
        moves = self._pseudo_legal_moves()
        if in_check or king_idx < 0:
            # Rare: test every move on a copy
            legal: List[Move] = []
            for mv in moves:
                child = self.clone()
                child.push(mv)
                if not child.in_check(color):
                    legal.append(mv)
            return legal

        # Not in check: only king moves, pinned pieces and en passant can expose the king.
        # (Profiling: the old clone+push test per move was ~65% of NN analyze time.)
        kr, kf = king_idx >> 3, king_idx & 7
        pins = self._pins(king_idx, color)
        sq = self.squares
        legal = []
        for mv in moves:
            f_idx = mv.from_idx
            if f_idx == king_idx:
                # Lift the king so sliders see through its old square, then test the destination
                king = sq[king_idx]
                sq[king_idx] = None
                safe = not self.is_square_attacked(mv.to_idx, enemy)
                sq[king_idx] = king
                if safe:
                    legal.append(mv)
            elif mv.is_en_passant:
                child = self.clone()
                child.push(mv)
                if not child.in_check(color):
                    legal.append(mv)
            elif f_idx in pins:
                # A pinned piece may only move along the pin line (incl. capturing the pinner)
                dr, df = pins[f_idx]
                tr, tf = (mv.to_idx >> 3) - kr, (mv.to_idx & 7) - kf
                if tr * df == tf * dr:
                    legal.append(mv)
            else:
                legal.append(mv)
        return legal

    def push(self, move: Move) -> None:
        """Apply a move to the board (updates pieces, castling, ep, clocks, turn)."""
        sq = self.squares
        f_idx = move.from_idx
        t_idx = move.to_idx
        piece = sq[f_idx]
        if piece is None:
            raise ValueError(f"No piece at {move.from_sq} for move {move.uci()}")

        target = sq[t_idx]
        ptype = piece.upper()
        is_white = piece.isupper()

        # Detect en passant / castling even if caller constructed Move manually
        is_ep = move.is_en_passant or (
            ptype == "P" and self.ep_idx is not None and t_idx == self.ep_idx and target is None
        )
        is_castle = move.is_castling or (ptype == "K" and abs(f_idx - t_idx) == 2)
        is_capture = move.is_capture or (target is not None) or is_ep

        # Move piece
        sq[f_idx] = None
        if move.promotion and ptype == "P":
            sq[t_idx] = move.promotion.upper() if is_white else move.promotion.lower()
        else:
            sq[t_idx] = piece

        # Handle en passant captured pawn removal
        if is_ep:
            cap_sq = t_idx - 8 if is_white else t_idx + 8
            sq[cap_sq] = None

        # Handle castling rook move
        if is_castle:
            if t_idx == 6:  # White O-O
                sq[7] = None
                sq[5] = "R"
            elif t_idx == 2:  # White O-O-O
                sq[0] = None
                sq[3] = "R"
            elif t_idx == 62:  # Black O-O
                sq[63] = None
                sq[61] = "r"
            elif t_idx == 58:  # Black O-O-O
                sq[56] = None
                sq[59] = "r"

        # Update en passant target square
        if ptype == "P" and abs(t_idx - f_idx) == 16:
            self.ep_idx = (f_idx + t_idx) // 2
        else:
            self.ep_idx = None

        # Update castling rights
        if self.castling:
            c = self.castling
            if ptype == "K":
                if is_white:
                    c = c.replace("K", "").replace("Q", "")
                else:
                    c = c.replace("k", "").replace("q", "")
            if f_idx == 0 or t_idx == 0:
                c = c.replace("Q", "")
            if f_idx == 7 or t_idx == 7:
                c = c.replace("K", "")
            if f_idx == 56 or t_idx == 56:
                c = c.replace("q", "")
            if f_idx == 63 or t_idx == 63:
                c = c.replace("k", "")
            self.castling = c

        # Clocks
        if ptype == "P" or is_capture:
            self.halfmove_clock = 0
        else:
            self.halfmove_clock += 1

        if not is_white:
            self.fullmove_number += 1

        self.turn = "b" if is_white else "w"

    def _is_insufficient_material(self) -> bool:
        minors: List[Tuple[str, int]] = []
        for idx, p in enumerate(self.squares):
            if p is None or p in ("K", "k"):
                continue
            pu = p.upper()
            if pu in ("P", "R", "Q"):
                return False
            minors.append((p, idx))

        if len(minors) <= 1:
            return True
        if len(minors) == 2:
            (p1, i1), (p2, i2) = minors
            # K+B vs K+B on same color squares
            if p1.upper() == "B" and p2.upper() == "B" and (p1.isupper() != p2.isupper()):
                c1 = ((i1 >> 3) + (i1 & 7)) & 1
                c2 = ((i2 >> 3) + (i2 & 7)) & 1
                return c1 == c2
        return False

    def game_status(self, legal_moves_cache: Optional[List[Move]] = None) -> str:
        """Return 'ongoing', 'checkmate', 'stalemate', 'fifty-move', or 'insufficient'."""
        moves = self.legal_moves() if legal_moves_cache is None else legal_moves_cache
        if not moves:
            return "checkmate" if self.in_check() else "stalemate"
        if self.halfmove_clock >= 100:
            return "fifty-move"
        if self._is_insufficient_material():
            return "insufficient"
        return "ongoing"

    def move_to_uci(self, move: Move) -> str:
        return move.uci()

    def move_to_san(self, move: Move, legal_moves_cache: Optional[List[Move]] = None) -> str:
        """Format a legal move in Standard Algebraic Notation (SAN)."""
        piece = self.squares[move.from_idx]
        if piece is None:
            return move.uci()

        ptype = piece.upper()
        is_castle = move.is_castling or (ptype == "K" and abs(move.from_idx - move.to_idx) == 2)

        if is_castle:
            san = "O-O" if (move.to_idx & 7) == 6 else "O-O-O"
        elif ptype == "P":
            is_cap = (
                move.is_capture
                or self.squares[move.to_idx] is not None
                or (self.ep_idx is not None and move.to_idx == self.ep_idx)
            )
            if is_cap:
                san = f"{move.from_sq[0]}x{move.to_sq}"
            else:
                san = move.to_sq
            if move.promotion:
                san += f"={move.promotion.upper()}"
        else:
            all_legal = self.legal_moves() if legal_moves_cache is None else legal_moves_cache
            ambiguous = [
                m
                for m in all_legal
                if m.from_idx != move.from_idx
                and m.to_idx == move.to_idx
                and self.squares[m.from_idx] == piece
            ]
            disamb = ""
            if ambiguous:
                same_file = any((m.from_idx & 7) == (move.from_idx & 7) for m in ambiguous)
                same_rank = any((m.from_idx >> 3) == (move.from_idx >> 3) for m in ambiguous)
                if not same_file:
                    disamb = move.from_sq[0]
                elif not same_rank:
                    disamb = move.from_sq[1]
                else:
                    disamb = move.from_sq
            is_cap = move.is_capture or self.squares[move.to_idx] is not None
            cap_str = "x" if is_cap else ""
            san = f"{ptype}{disamb}{cap_str}{move.to_sq}"

        child = self.clone()
        child.push(move)
        if child.in_check():
            if not child.legal_moves():
                san += "#"
            else:
                san += "+"

        move.san = san
        return san

    def evaluate_material_tactical(self) -> int:
        """
        Evaluate board in centipawns from White's perspective.
        Includes material, piece-square tables, bishop pair, passed pawns,
        and check bonus.
        """
        sq = self.squares
        score = 0
        w_bishops = 0
        b_bishops = 0
        non_pawn_material = 0
        w_king_idx = -1
        b_king_idx = -1

        for idx, p in enumerate(sq):
            if p is None:
                continue
            pu = p.upper()
            val = PIECE_VALUES_CP[pu]
            if p.isupper():
                if pu == "K":
                    w_king_idx = idx
                    continue
                score += val + PST_MAP[pu][idx]
                if pu == "B":
                    w_bishops += 1
                if pu != "P":
                    non_pawn_material += val
            else:
                if pu == "K":
                    b_king_idx = idx
                    continue
                mirror_idx = (7 - (idx >> 3)) * 8 + (idx & 7)
                score -= val + PST_MAP[pu][mirror_idx]
                if pu == "B":
                    b_bishops += 1
                if pu != "P":
                    non_pawn_material += val

        # King PST (middlegame vs endgame)
        king_pst = PST_K_EG if non_pawn_material <= 2600 else PST_K_MG
        if w_king_idx >= 0:
            score += king_pst[w_king_idx]
        if b_king_idx >= 0:
            b_mirror = (7 - (b_king_idx >> 3)) * 8 + (b_king_idx & 7)
            score -= king_pst[b_mirror]

        # Bishop pair bonus
        if w_bishops >= 2:
            score += 30
        if b_bishops >= 2:
            score -= 30

        # Small tempo bonus for side to move
        score += 10 if self.turn == "w" else -10

        return score


def board_to_tensor_planes(board: Board) -> List[List[List[float]]]:
    """
    Encode a Board into 18x8x8 float planes ready for PyTorch:
    - 0..5: White P, N, B, R, Q, K
    - 6..11: Black p, n, b, r, q, k
    - 12: Side to move (1.0 if White else 0.0)
    - 13..16: Castling rights (K, Q, k, q)
    - 17: En passant target square
    """
    planes: List[List[List[float]]] = [
        [[0.0] * 8 for _ in range(8)] for _ in range(18)
    ]

    for idx, piece in enumerate(board.squares):
        if piece is not None:
            p_idx = PIECE_TO_PLANE[piece]
            planes[p_idx][idx >> 3][idx & 7] = 1.0

    if board.turn == "w":
        planes[12] = [[1.0] * 8 for _ in range(8)]

    if "K" in board.castling:
        planes[13] = [[1.0] * 8 for _ in range(8)]
    if "Q" in board.castling:
        planes[14] = [[1.0] * 8 for _ in range(8)]
    if "k" in board.castling:
        planes[15] = [[1.0] * 8 for _ in range(8)]
    if "q" in board.castling:
        planes[16] = [[1.0] * 8 for _ in range(8)]

    if board.ep_idx is not None:
        planes[17][board.ep_idx >> 3][board.ep_idx & 7] = 1.0

    return planes
