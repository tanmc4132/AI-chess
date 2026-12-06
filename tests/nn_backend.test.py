"""
Comprehensive test suite for the PyTorch CUDA Neural Network Chess Backend.

Tests:
1. ai-server/chess_logic.py (pure Python, zero dependencies):
   - Starting position legal moves = 20
   - Perft(2) = 400
   - FEN round-trip (start position + complex midgame position)
   - Castling (kingside & queenside), en passant capture, pawn promotion
   - Checkmate detection (Fool's mate) and stalemate detection
   - board_to_tensor_planes shape = (18, 8, 8) and plane encoding accuracy
2. ai-server/nn_model.py & ai-server/server.py (when PyTorch is installed):
   - Upgraded ChessResNet (10 SE-ResBlocks x 128 channels) on CUDA with paramCount > 10_000_000
   - Batched MCTS analyze_position: time budget & nps on RTX 5060, Mate-in-1 (Qxf7#),
     hanging Queen capture, and Mate-in-1 blunder avoidance filter
   - Legacy checkpoint migration (mismatched old checkpoint archived to chess_nn_legacy.pt)
   - Mixed-precision learn_from_game on CUDA: finite loss, loss reduction, and checkpoint reload
   - HTTP GET /health endpoint includes paramCount, architecture, and precision
"""

from __future__ import annotations

import json
import math
import shutil
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
AI_SERVER_DIR = ROOT_DIR / "ai-server"
if str(AI_SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(AI_SERVER_DIR))

import chess_logic as py_rules  # noqa: E402  (pure-Python reference rules)
from chess_core import (  # noqa: E402  (Rust rules used by the engine)
    START_FEN,
    Board,
    Move,
    encode_boards,
    move_to_policy_index,
)


def board_to_tensor_planes(board) -> list:
    """Reference encoding: chess_logic's planes for the same position."""
    return py_rules.board_to_tensor_planes(py_rules.Board.from_fen(board.to_fen()))

try:
    import torch  # type: ignore

    TORCH_AVAILABLE = True
except ImportError:
    torch = None
    TORCH_AVAILABLE = False


passed = 0
failed = 0
skipped = 0


def run_test(name: str, fn) -> None:
    global passed, failed
    try:
        fn()
        passed += 1
        print(f"  [PASS] {name}")
    except Exception as exc:
        failed += 1
        print(f"  [FAIL] {name}: {exc}")


def skip_test(name: str, reason: str) -> None:
    global skipped
    skipped += 1
    print(f"  [SKIP] {name} ({reason})")


def find_move(board: Board, from_sq: str, to_sq: str, promotion: str | None = None) -> Move:
    for m in board.legal_moves():
        if m.from_sq == from_sq and m.to_sq == to_sq and m.promotion == promotion:
            return m
    raise AssertionError(f"Legal move {from_sq}{to_sq}{promotion or ''} not found in FEN: {board.to_fen()}")


def perft(board: Board, depth: int) -> int:
    if depth == 0:
        return 1
    moves = board.legal_moves()
    if depth == 1:
        return len(moves)
    total = 0
    for mv in moves:
        child = board.clone()
        child.push(mv)
        total += perft(child, depth - 1)
    return total


# ============================================================
# 1. Pure-Python chess_logic.py Tests
# ============================================================


def test_start_position_legal_moves() -> None:
    board = Board.from_fen(START_FEN)
    moves = board.legal_moves()
    assert len(moves) == 20, f"Expected 20 legal moves, got {len(moves)}"
    assert board.game_status(legal_moves_cache=moves) == "ongoing"
    assert not board.in_check()


def test_perft_depth_2() -> None:
    board = Board.from_fen(START_FEN)
    nodes = perft(board, 2)
    assert nodes == 400, f"Expected Perft(2) == 400, got {nodes}"


# Standard perft suite (chessprogramming.org): exercises pins, checks, en passant, castling, promotions.
PERFT_SUITE = [
    ("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 2, 2039),  # Kiwipete
    ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 4, 43238),  # pins + en passant along rank
    ("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 3, 9467),
    ("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 2, 1486),
]


def test_perft_suite() -> None:
    for fen, depth, expected in PERFT_SUITE:
        nodes = perft(Board.from_fen(fen), depth)
        assert nodes == expected, f"Perft({depth}) of {fen}: expected {expected}, got {nodes}"


def test_fen_round_trip() -> None:
    fens = [
        START_FEN,
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 b - - 4 27",
    ]
    for fen in fens:
        board = Board.from_fen(fen)
        out = board.to_fen()
        assert out == fen, f"FEN mismatch:\n  expected: {fen}\n  actual:   {out}"


def test_castling_kingside_and_queenside() -> None:
    fen = "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"

    # White kingside castle
    b_oo = Board.from_fen(fen)
    mv_oo = find_move(b_oo, "e1", "g1")
    san_oo = b_oo.move_to_san(mv_oo)
    assert san_oo == "O-O", f"Expected O-O, got {san_oo}"
    b_oo.push(mv_oo)
    assert b_oo.squares[6] == "K" and b_oo.squares[5] == "R", "White kingside castling squares wrong"
    assert "K" not in b_oo.castling and "Q" not in b_oo.castling

    # White queenside castle
    b_ooo = Board.from_fen(fen)
    mv_ooo = find_move(b_ooo, "e1", "c1")
    san_ooo = b_ooo.move_to_san(mv_ooo)
    assert san_ooo == "O-O-O", f"Expected O-O-O, got {san_ooo}"
    b_ooo.push(mv_ooo)
    assert b_ooo.squares[2] == "K" and b_ooo.squares[3] == "R", "White queenside castling squares wrong"
    assert "K" not in b_ooo.castling and "Q" not in b_ooo.castling


def test_en_passant_capture() -> None:
    # White plays 1.e4 a6 2.e5 d5 -> White can capture exd6 e.p.
    board = Board.from_fen("rnbqkbnr/1pp1pppp/p7/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3")
    mv = find_move(board, "e5", "d6")
    assert mv.is_en_passant, "Expected move to be flagged as en passant"
    san = board.move_to_san(mv)
    assert san == "exd6", f"Expected SAN exd6, got {san}"
    board.push(mv)
    # Captured black pawn on d5 (rank 4, file 3 -> idx 4*8+3 = 35) must be removed
    assert board.squares[35] is None, "En passant captured pawn on d5 was not removed"
    # White pawn now on d6 (rank 5, file 3 -> idx 5*8+3 = 43)
    assert board.squares[43] == "P", "White pawn not placed on d6 after en passant"


def test_pawn_promotion() -> None:
    fen = "4k3/P7/8/8/8/8/8/4K3 w - - 0 1"
    board = Board.from_fen(fen)
    promo_moves = [m for m in board.legal_moves() if m.from_sq == "a7" and m.to_sq == "a8"]
    promos = sorted(m.promotion for m in promo_moves if m.promotion is not None)
    assert promos == ["b", "n", "q", "r"], f"Expected 4 promotion choices, got {promos}"

    q_move = find_move(board, "a7", "a8", "q")
    san = board.move_to_san(q_move)
    assert san.startswith("a8=Q"), f"Expected a8=Q(+), got {san}"
    board.push(q_move)
    assert board.squares[56] == "Q", "Promoted piece on a8 should be White Queen"
    assert board.in_check(), "Black king on e8 should be in check from a8=Q"


def test_fools_mate_checkmate() -> None:
    board = Board.from_fen(START_FEN)
    sequence = [("f2", "f3"), ("e7", "e5"), ("g2", "g4"), ("d8", "h4")]
    last_san = ""
    for f_sq, t_sq in sequence:
        mv = find_move(board, f_sq, t_sq)
        last_san = board.move_to_san(mv)
        board.push(mv)

    assert last_san == "Qh4#", f"Expected Qh4#, got {last_san}"
    assert board.in_check(), "White king should be in check in Fool's mate"
    assert len(board.legal_moves()) == 0, "Expected 0 legal moves in checkmate"
    assert board.game_status() == "checkmate", f"Expected checkmate, got {board.game_status()}"


def test_board_to_tensor_planes() -> None:
    board = Board.from_fen("rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3")
    planes = board_to_tensor_planes(board)
    assert len(planes) == 18, f"Expected 18 planes, got {len(planes)}"
    for p_idx, plane in enumerate(planes):
        assert len(plane) == 8, f"Plane {p_idx} has {len(plane)} rows, expected 8"
        for r_idx, row in enumerate(plane):
            assert len(row) == 8, f"Plane {p_idx} row {r_idx} has {len(row)} cols, expected 8"

    # Total pieces across planes 0..11 should be 32
    total_pieces = sum(planes[p][r][c] for p in range(12) for r in range(8) for c in range(8))
    assert total_pieces == 32.0, f"Expected 32 pieces on board, got {total_pieces}"

    # Plane 12: White to move -> all 1.0
    assert sum(planes[12][r][c] for r in range(8) for c in range(8)) == 64.0
    # Planes 13..16: All 4 castling rights KQkq -> all 1.0
    for cp in range(13, 17):
        assert sum(planes[cp][r][c] for r in range(8) for c in range(8)) == 64.0
    # Plane 17: En passant target d6 (rank 5, file 3) -> single 1.0
    assert planes[17][5][3] == 1.0, "Expected en passant plane bit at d6 (rank=5, file=3)"
    assert sum(planes[17][r][c] for r in range(8) for c in range(8)) == 1.0

    # Policy index sanity
    idx = move_to_policy_index("e2", "e4")
    assert 0 <= idx < 4096, f"Policy index out of bounds: {idx}"


def _parity_positions() -> list:
    """~2,000 FENs: seeded random playouts + the first Lichess games when the PGN is on disk."""
    import os
    import random

    rng = random.Random(1234)
    fens: list = []
    for _ in range(200):
        b = py_rules.Board.from_fen(py_rules.START_FEN)
        for _ply in range(rng.randint(1, 60)):
            moves = b.legal_moves()
            if not moves:
                break
            fens.append(b.to_fen())
            b.push(rng.choice(moves))
        fens.append(b.to_fen())
    pgn = Path(os.environ.get("APPDATA", "")) / "TroLyCoVua" / "lichess-train" / "elite_2025-07_06.pgn"
    if pgn.exists():
        games = 0
        moves_text: list = []
        with pgn.open(encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("[Event ") and moves_text:
                    games += 1
                    fens.extend(_pgn_fens(" ".join(moves_text)))
                    moves_text = []
                    if games >= 100:
                        break
                elif line.strip() and not line.startswith("["):
                    moves_text.append(line.strip())
    return fens


def _pgn_fens(text: str) -> list:
    import re

    text = re.sub(r"\{[^}]*\}|\([^)]*\)|\d+\.(\.\.)?|1-0|0-1|1/2-1/2|\*", " ", text)
    b = py_rules.Board.from_fen(py_rules.START_FEN)
    out = []
    for san in text.split():
        legal = b.legal_moves()
        mv = next((m for m in legal if b.move_to_san(m, legal).rstrip("+#") == san.rstrip("+#!?")), None)
        if mv is None:
            break
        out.append(b.to_fen())
        b.push(mv)
    return out


def _assert_same_position(fen: str) -> None:
    pb = py_rules.Board.from_fen(fen)
    rb = Board.from_fen(fen)
    assert rb.to_fen() == pb.to_fen(), f"FEN differs: {rb.to_fen()} vs {pb.to_fen()}"
    p_moves = pb.legal_moves()
    r_moves = rb.legal_moves()
    assert [m.uci() for m in r_moves] == [m.uci() for m in p_moves], f"legal moves differ at {fen}"
    assert rb.game_status(legal_moves_cache=r_moves) == pb.game_status(legal_moves_cache=p_moves), fen
    assert rb.in_check() == pb.in_check(), fen
    assert rb.evaluate_material_tactical() == pb.evaluate_material_tactical(), f"eval differs at {fen}"
    assert encode_boards([rb])[0].tolist() == py_rules.board_to_tensor_planes(pb), f"encoding differs at {fen}"
    for pm, rm in zip(p_moves, r_moves):
        assert (rm.is_capture, rm.is_en_passant, rm.is_castling) == (pm.is_capture, pm.is_en_passant, pm.is_castling), (fen, rm.uci())
        assert rb.move_to_san(rm, legal_moves_cache=r_moves) == pb.move_to_san(pm, legal_moves_cache=p_moves), (fen, rm.uci())
        pc, rc = pb.clone(), rb.clone()
        pc.push(pm)
        rc.push(rm)
        assert rc.to_fen() == pc.to_fen(), f"FEN after {rm.uci()} differs at {fen}"


def test_rules_parity_random() -> None:
    fens = _parity_positions()
    assert len(fens) >= 2000, f"only {len(fens)} parity positions"
    for fen in fens:
        _assert_same_position(fen)
    print(f"    ({len(fens)} positions identical in chess_core and chess_logic)")


def test_rules_parity_odd_fens() -> None:
    for fen in [
        "8/8/8/8/8/8/8/k7 w - - 0 1",  # no white king
        "4k3/8/8/8/8/8/8/R3K2R b KQ - 0 1",
        "r3k3/8/8/8/8/8/8/4K3 w KQkq - 0 1",  # castling rights without rooks
        "4k3/8/8/8/8/8/8/4K3 w - e6 0 1",  # en passant square with no pawn
        "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1",
        "K6k/8/8/8/8/8/8/K7 b - - 0 1",  # two white kings
        "4k3/8/8/8/8/8/8/4K3 w - - 150 1",  # fifty-move clock already past 100
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR x KQkq - zz 1",  # bad turn and clock
    ]:
        _assert_same_position(fen)


def test_fen_fuzz_no_panic() -> None:
    import random

    rng = random.Random(99)
    alphabet = "rnbqkpRNBQKP12345678/ wb-KQkq0123456789"
    seeds = [START_FEN] + [fen for fen, _d, _n in PERFT_SUITE]
    accepted = 0
    for i in range(5000):
        if i % 2:
            s = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 80)))
        else:  # a valid FEN with 1-3 characters replaced: many still parse, into odd positions
            chars = list(rng.choice(seeds))
            for _ in range(rng.randint(1, 3)):
                chars[rng.randrange(len(chars))] = rng.choice(alphabet)
            s = "".join(chars)
        try:
            b = Board.from_fen(s)
        except ValueError:
            continue
        accepted += 1
        moves = b.legal_moves()
        b.to_fen()
        b.game_status(legal_moves_cache=moves)
        for mv in moves:
            b.move_to_san(mv, legal_moves_cache=moves)
            c = b.clone()
            c.push(mv)
            c.legal_moves()
    assert accepted >= 300, f"fuzz too weak: only {accepted} strings parsed"
    print(f"    ({accepted} of 5000 random strings parsed, the rest raised ValueError)")


def test_move_uppercase_promotion() -> None:
    m = Move("a7", "a8", "Q")
    assert m.promotion == "q"
    board = Board.from_fen("4k3/P7/8/8/8/8/8/4K3 w - - 0 1")
    assert m in board.legal_moves()
    assert m.uci() == "a7a8q" and m.policy_index() == move_to_policy_index("a7", "a8")


# --- Reference copies of the pure-Python tactics (nn_model.py before the Rust port) ---
def _ref_prior(board, move) -> float:
    score = 1.0
    moving = board.squares[move.from_idx]
    target = board.squares[move.to_idx]
    if target is not None and moving is not None:
        victim_val = py_rules.PIECE_VALUES_CP.get(target.upper(), 100)
        attacker_val = py_rules.PIECE_VALUES_CP.get(moving.upper(), 100)
        score += 3.0 + (victim_val - 0.1 * attacker_val) / 200.0
    elif move.is_en_passant:
        score += 3.2
    if move.promotion:
        score += {"q": 6.0, "r": 3.5, "b": 2.5, "n": 2.5}.get(move.promotion, 2.0)
    if move.is_castling:
        score += 1.8
    tf, tr = move.to_idx & 7, move.to_idx >> 3
    if 2 <= tf <= 5 and 2 <= tr <= 5:
        score += 0.45
    return max(0.1, score)


def _ref_mvv_lva(board, move) -> int:
    score = 0
    if move.promotion:
        score += {"q": 9000, "r": 5000, "b": 3300, "n": 3200}.get(move.promotion, 2000)
    target = board.squares[move.to_idx]
    moving = board.squares[move.from_idx]
    if target is not None:
        victim_val = py_rules.PIECE_VALUES_CP.get(target.upper(), 100)
        attacker_val = py_rules.PIECE_VALUES_CP.get(moving.upper(), 100) if moving else 100
        score += victim_val * 10 - attacker_val
    elif move.is_en_passant:
        score += 100 * 10 - 100
    return score


def _ref_mate1(board):
    for mv in board.legal_moves():
        cb = board.clone()
        cb.push(mv)
        if cb.in_check() and not cb.legal_moves():
            return mv
    return None


def _ref_mate2(child_board) -> bool:
    opp_moves = child_board.legal_moves()
    if not opp_moves:
        return False
    if not child_board.in_check() and len(opp_moves) > 10:
        return False
    for opp_mv in opp_moves:
        after = child_board.clone()
        after.push(opp_mv)
        if _ref_mate1(after) is None:
            return False
    return True


def _ref_quiescence(board, alpha: int, beta: int, depth_left: int = 2) -> int:
    stand_pat = board.evaluate_material_tactical()
    if board.turn == "b":
        stand_pat = -stand_pat
    if stand_pat >= beta:
        return beta
    if stand_pat > alpha:
        alpha = stand_pat
    if depth_left <= 0:
        return alpha
    legal = board.legal_moves()
    if not legal:
        return -99000 - depth_left if board.in_check() else 0
    tactical = [m for m in legal if m.is_capture or m.is_en_passant or m.promotion]
    if not tactical:
        return alpha
    tactical.sort(key=lambda m: _ref_mvv_lva(board, m), reverse=True)
    for mv in tactical[:6]:
        cb = board.clone()
        cb.push(mv)
        score = -_ref_quiescence(cb, -beta, -alpha, depth_left - 1)
        if score >= beta:
            return beta
        if score > alpha:
            alpha = score
    return alpha


def test_tactics_parity() -> None:
    import chess_core

    fens = _parity_positions()[::4] + [
        "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4",  # Qxf7#
        "4r1k1/5pp1/7p/q7/8/8/5PPP/R5K1 w - - 0 1",  # back-rank
        "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1",  # Ra8#
        "r5k1/5ppp/8/8/8/8/8/1Q4K1 w - - 0 1",  # mate-in-2 tries via checks
    ]
    m1 = m2 = 0
    for fen in fens:
        pb, rb = py_rules.Board.from_fen(fen), Board.from_fen(fen)
        for pm, rm in zip(pb.legal_moves(), rb.legal_moves()):
            assert abs(chess_core.tactical_move_prior_score(rb, rm) - _ref_prior(pb, pm)) < 1e-9, (fen, rm.uci())
            assert chess_core.mvv_lva_key(rb, rm) == _ref_mvv_lva(pb, pm), (fen, rm.uci())
            pc, rc = pb.clone(), rb.clone()
            pc.push(pm)
            rc.push(rm)
            if pc.in_check():
                got, want = chess_core.is_forced_mate_in_2(rc, None), _ref_mate2(pc)
                assert got == want, ("mate2", fen, rm.uci())
                m2 += want
        ref = _ref_mate1(pb)
        got = chess_core.has_mate_in_1(rb)
        assert (got.uci() if got else None) == (ref.uci() if ref else None), ("mate1", fen)
        m1 += ref is not None
        assert chess_core.quiescence_cp(rb, -30000, 30000, 2, None) == _ref_quiescence(pb, -30000, 30000, 2), ("qs", fen)
    assert chess_core.quiescence_cp(rb, -30000, 30000, 2, 0.0) is not None  # a past deadline still returns
    print(f"    ({len(fens)} positions; {m1} with mate-in-1, {m2} forced mate-in-2 replies)")


# ============================================================
# 2. PyTorch / CUDA SE-ResNet nn_model.py & server.py Tests
# ============================================================


def test_se_resnet_architecture_and_cuda_forward() -> None:
    from nn_model import ChessResNet, SEBlock, get_compute_device

    device, cuda_ok, device_name = get_compute_device()
    expected_type = "cuda" if torch.cuda.is_available() else "cpu"
    assert device.type == expected_type, f"Device mismatch: {device.type} vs {expected_type}"

    model = ChessResNet().to(device)
    model.eval()

    # Verify 15 SE-ResBlocks x 192 channels body with a convolutional policy head
    assert model.num_blocks == 15, f"Expected 15 residual blocks, got {model.num_blocks}"
    assert len(model.res_blocks) == 15, f"Expected 15 res_blocks modules, got {len(model.res_blocks)}"
    assert model.channels == 192, f"Expected 192 channels, got {model.channels}"
    assert not hasattr(model, "policy_fc"), "Policy head should be convolutional, not a 2048x4096 FC layer"
    body = sum(p.numel() for p in model.res_blocks.parameters())
    assert body > 0.8 * model.param_count(), f"Body should hold most parameters, got {body:,}"
    for i, blk in enumerate(model.res_blocks):
        assert hasattr(blk, "se") and isinstance(blk.se, SEBlock), f"Block {i} missing SEBlock"

    param_count = model.param_count()
    exact_count = sum(p.numel() for p in model.parameters())
    assert param_count == exact_count, f"param_count() mismatch: {param_count} vs {exact_count}"
    assert param_count > 10_000_000, f"Expected paramCount > 10,000,000, got {param_count:,}"

    board = Board.from_fen(START_FEN)
    planes = board_to_tensor_planes(board)
    x = torch.tensor([planes] * 16, dtype=torch.float32, device=device)
    assert tuple(x.shape) == (16, 18, 8, 8)

    with torch.no_grad():
        if cuda_ok:
            amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                logits, values = model(x)
        else:
            logits, values = model(x)

    assert logits.device.type == device.type
    assert values.device.type == device.type
    assert tuple(logits.shape) == (16, 4096), f"Unexpected logits shape: {tuple(logits.shape)}"
    assert tuple(values.shape) == (16,), f"Unexpected values shape: {tuple(values.shape)}"
    assert torch.isfinite(logits.float()).all().item(), "Policy logits contain non-finite values"
    assert torch.isfinite(values.float()).all().item(), "Value outputs contain non-finite values"
    assert float(values.float().min().item()) >= -1.0001 and float(values.float().max().item()) <= 1.0001
    print(f"    (device={device.type}, cuda={cuda_ok}, name={device_name}, params={param_count:,})")


def test_batched_mcts_tactics_and_blunder_filter() -> None:
    from nn_model import NeuralChessEngine, _has_mate_in_1

    tmp_dir = Path(tempfile.mkdtemp(prefix="chess_nn_test_analyze_"))
    try:
        engine = NeuralChessEngine(data_dir=tmp_dir)

        # 1) Starting position schema & RTX 5060 time budget (420 sims, 1000ms budget)
        res = engine.analyze_position(START_FEN, time_limit_ms=1000, top_n=3, simulations=420)
        required_keys = [
            "bestMove",
            "evalCp",
            "mateIn",
            "topMoves",
            "depthReached",
            "nodes",
            "nps",
            "timeMs",
            "fromBook",
            "engine",
            "deviceName",
        ]
        for k in required_keys:
            assert k in res, f"Missing key '{k}' in analyze_position output"

        assert res["bestMove"] is not None
        assert len(res["topMoves"]) >= 1
        top0 = res["topMoves"][0]
        for k in ("move", "evalCp", "mateIn", "pv", "reason", "policyProb"):
            assert k in top0, f"Missing key '{k}' in topMoves[0]"
        for k in ("from", "to", "promotion", "san"):
            assert k in top0["move"], f"Missing key '{k}' in topMoves[0]['move']"
        assert res["engine"] in ("cuda-nn", "cpu-nn")
        assert isinstance(top0["reason"], str) and len(top0["reason"]) > 0
        assert res["nps"] > 0, f"Expected positive nps, got {res['nps']}"
        assert len(engine._eval_cache) > 0, "Expected NN eval cache to be populated after MCTS"
        if engine.cuda_available:
            assert res["timeMs"] <= 1400, (
                f"Batched MCTS exceeded budget on CUDA: {res['timeMs']}ms (nodes={res['nodes']}, nps={res['nps']})"
            )

        # 2) Mate-in-1 detection (Scholar's mate position: Qxf7#)
        scholar_fen = "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4"
        mate_res = engine.analyze_position(scholar_fen, time_limit_ms=1000, top_n=3, simulations=420)
        assert mate_res["bestMove"]["from"] == "h5" and mate_res["bestMove"]["to"] == "f7", (
            f"Expected Qxf7# (h5->f7), got {mate_res['bestMove']}"
        )
        assert mate_res["mateIn"] == 1, f"Expected mateIn=1, got {mate_res['mateIn']}"

        # 3) Capturing a hanging Queen (Black Queen undefended on d5; White Knight on c3 or Pawn on e4 captures it)
        hanging_q_fen = "r1b1kbnr/pppp1ppp/2n5/3q4/4P3/2N5/PPPP1PPP/R1BQKBNR w KQkq - 0 4"
        q_res = engine.analyze_position(hanging_q_fen, time_limit_ms=1000, top_n=3, simulations=420)
        assert q_res["bestMove"]["to"] == "d5", (
            f"Expected capture of hanging Queen on d5, got {q_res['bestMove']}"
        )
        assert q_res["evalCp"] > 400, f"Expected strong positive eval after winning Queen, got {q_res['evalCp']}"

        # 4) Blunder filter: avoid walking into opponent Mate-in-1
        # White Rook on a1 defends the 1st rank against Re1#. Capturing the tempting free Queen on a5 (Rxa5)
        # leaves the back rank undefended and walks into Re1#!
        blunder_fen = "4r1k1/5pp1/7p/q7/8/8/5PPP/R5K1 w - - 0 1"
        b_res = engine.analyze_position(blunder_fen, time_limit_ms=1000, top_n=3, simulations=420)
        chosen = b_res["bestMove"]
        assert not (chosen["from"] == "a1" and chosen["to"] == "a5"), (
            f"Blunder filter failed: engine walked into Re1# with {chosen}"
        )
        after_board = Board.from_fen(blunder_fen)
        chosen_mv = find_move(after_board, chosen["from"], chosen["to"], chosen.get("promotion"))
        after_board.push(chosen_mv)
        opp_m1 = _has_mate_in_1(after_board)
        assert opp_m1 is None, (
            f"Blunder filter failed: chosen move {chosen['san']} allows opponent Mate-in-1 ({opp_m1.uci()})"
        )

        print(
            f"    (start: {res['timeMs']}ms/{res['nodes']}n/{res['nps']}nps/d{res['depthReached']}; "
            f"M1={mate_res['bestMove']['san']} {mate_res['timeMs']}ms; "
            f"hangQ={q_res['bestMove']['san']} {q_res['timeMs']}ms; "
            f"antiBlunder={chosen['san']} {b_res['timeMs']}ms)"
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_conv_policy_index_mapping() -> None:
    from nn_model import ChessResNet

    # planes[b, to, from_row, from_col] = from*64 + to must land at flat index from*64 + to
    planes = torch.zeros(2, 64, 8, 8)
    for frm in range(64):
        for to in range(64):
            planes[:, to, frm >> 3, frm & 7] = frm * 64 + to
    logits = ChessResNet.policy_planes_to_logits(planes)
    assert tuple(logits.shape) == (2, 4096)
    assert torch.equal(logits[0], torch.arange(4096, dtype=torch.float32)), "Policy index mapping is wrong"
    # Square index convention must match board_to_tensor_planes (idx >> 3 = row, idx & 7 = col)
    e2e4 = Move("e2", "e4")
    assert logits[1, e2e4.policy_index()].item() == e2e4.from_idx * 64 + e2e4.to_idx


def test_legacy_checkpoint_migration() -> None:
    from nn_model import ChessResNet, NeuralChessEngine

    tmp_dir = Path(tempfile.mkdtemp(prefix="chess_nn_test_migrate_"))
    try:
        # Write a legacy 4-block x 64-channel checkpoint to chess_nn.pt
        legacy_model = ChessResNet(in_channels=18, channels=64, num_blocks=4)
        ckpt_path = tmp_dir / "chess_nn.pt"
        torch.save(
            {
                "model_state_dict": legacy_model.state_dict(),
                "metadata": {"games_learned": 12, "training_steps": 99, "last_loss": 1.23},
            },
            ckpt_path,
        )
        assert ckpt_path.exists()

        # Instantiating NeuralChessEngine must NOT crash; it should archive to chess_nn_legacy.pt
        engine = NeuralChessEngine(data_dir=tmp_dir)
        legacy_backup = tmp_dir / "chess_nn_legacy.pt"
        assert engine.model_loaded is True
        assert engine.param_count > 10_000_000
        assert engine.model.num_blocks == 15 and engine.model.channels == 192
        assert engine.games_learned == 0 and engine.training_steps == 0
        assert legacy_backup.exists(), "Expected mismatched legacy checkpoint to be moved to chess_nn_legacy.pt"
        assert not ckpt_path.exists(), "Old incompatible chess_nn.pt should have been moved aside"
        print(f"    (migrated 4x64 -> 15x192 SE-ResNet, archived chess_nn_legacy.pt)")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_per_move_value_overrides_result() -> None:
    from nn_model import NeuralChessEngine

    E = NeuralChessEngine
    moves = [
        {"fen": START_FEN, "from": "e2", "to": "e4", "value": 0.3},
        {"fen": START_FEN, "from": "e2", "to": "e4", "value": 5},  # clamped
        {"fen": START_FEN, "from": "e2", "to": "e4", "value": "x"},  # ignored -> game result
    ]
    vals = [smp["value"] for smp in E._game_samples(E, moves, "0-1")]
    assert vals == [0.3, 1.0, -1.0], vals


def test_learn_from_game_mixed_precision_and_checkpoint_reload() -> None:
    from nn_model import NeuralChessEngine

    tmp_dir = Path(tempfile.mkdtemp(prefix="chess_nn_test_learn_"))
    try:
        engine = NeuralChessEngine(data_dir=tmp_dir)
        assert engine.games_learned == 0
        assert engine.training_steps == 0
        if engine.cuda_available:
            assert engine.precision in ("bf16", "fp16"), f"Expected CUDA AMP precision, got {engine.precision}"

        # Populate eval cache to ensure training clears stale entries
        engine.analyze_position(START_FEN, time_limit_ms=300, top_n=2, simulations=32)
        assert len(engine._eval_cache) > 0

        # Build a valid 4-ply game (Fool's mate)
        board = Board.from_fen(START_FEN)
        moves_payload = []
        for f_sq, t_sq in [("f2", "f3"), ("e7", "e5"), ("g2", "g4"), ("d8", "h4")]:
            mv = find_move(board, f_sq, t_sq)
            moves_payload.append(
                {
                    "fen": board.to_fen(),
                    "from": mv.from_sq,
                    "to": mv.to_sq,
                    "promotion": mv.promotion,
                }
            )
            board.push(mv)

        # First learning call
        res1 = engine.learn_from_game(moves_payload, "0-1", batch_size=4, train_steps=4)
        assert res1["ok"] is True
        assert res1["gamesLearned"] == 1
        assert res1["trainingSteps"] >= 1
        assert res1["loss"] is not None and math.isfinite(res1["loss"]), f"Non-finite loss: {res1['loss']}"
        assert len(engine._eval_cache) == 0, "Expected eval cache to be cleared after training"
        assert (tmp_dir / "chess_nn.pt").exists(), "Checkpoint file chess_nn.pt was not saved"
        assert (tmp_dir / "replay_buffer.jsonl").exists(), "Replay buffer file was not saved"

        # Repeated learning on the same small dataset should reduce loss
        first_loss = float(res1["loss"])
        last_loss = first_loss
        for _ in range(4):
            res_n = engine.learn_from_game(moves_payload, "0-1", batch_size=4, train_steps=4)
            assert res_n["loss"] is not None and math.isfinite(res_n["loss"])
            last_loss = float(res_n["loss"])

        assert last_loss < first_loss, (
            f"Expected loss to decrease on repeated training, got first={first_loss:.5f}, last={last_loss:.5f}"
        )

        # Capture model parameter checksum before reload
        saved_steps = engine.training_steps
        saved_games = engine.games_learned
        saved_loss = engine.last_loss
        orig_weight = engine.model.value_wdl.weight.detach().cpu().clone()

        # Reload into a brand-new engine pointing at the same temp dir
        reloaded = NeuralChessEngine(data_dir=tmp_dir)
        assert reloaded.model_loaded is True
        assert reloaded.games_learned == saved_games, f"games_learned mismatch: {reloaded.games_learned} vs {saved_games}"
        assert reloaded.training_steps == saved_steps, f"training_steps mismatch: {reloaded.training_steps} vs {saved_steps}"
        assert reloaded.last_loss == saved_loss, f"last_loss mismatch: {reloaded.last_loss} vs {saved_loss}"
        reloaded_weight = reloaded.model.value_wdl.weight.detach().cpu()
        assert torch.allclose(orig_weight, reloaded_weight, atol=1e-6), "Reloaded weights do not match saved weights"
        print(f"    (precision={engine.precision}, loss {first_loss:.4f} -> {last_loss:.4f}, steps={saved_steps})")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_http_health_endpoint_fields() -> None:
    from nn_model import NeuralChessEngine
    from server import create_server

    tmp_dir = Path(tempfile.mkdtemp(prefix="chess_nn_test_http_"))
    server = None
    thread = None
    try:
        engine = NeuralChessEngine(data_dir=tmp_dir)
        server = create_server(host="127.0.0.1", port=0, engine=engine)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        url = f"http://127.0.0.1:{port}/health"
        with urllib.request.urlopen(url, timeout=5) as resp:
            assert resp.status == 200, f"Expected HTTP 200, got {resp.status}"
            cors = resp.headers.get("Access-Control-Allow-Origin")
            assert cors == "*", f"Expected CORS '*', got {cors}"
            data = json.loads(resp.read().decode("utf-8"))

        assert data.get("ok") is True
        assert isinstance(data.get("paramCount"), int) and data["paramCount"] > 10_000_000, (
            f"Invalid paramCount in /health: {data.get('paramCount')}"
        )
        assert isinstance(data.get("architecture"), str) and "15x192" in data["architecture"], (
            f"Invalid architecture in /health: {data.get('architecture')}"
        )
        assert data.get("precision") in ("bf16", "fp16", "fp32"), (
            f"Invalid precision in /health: {data.get('precision')}"
        )
        print(
            f"    (/health: paramCount={data['paramCount']:,}, "
            f"arch='{data['architecture']}', precision='{data['precision']}')"
        )
    finally:
        if server is not None:
            server.shutdown()
            server.server_close()
        if thread is not None:
            thread.join(timeout=2)
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_policy_target_validation() -> None:
    from nn_model import NeuralChessEngine

    clean = NeuralChessEngine._clean_policy_target
    assert clean(None) is None and clean([]) is None
    assert clean([[12, 3], [40, 1]]) == [[12, 0.75], [40, 0.25]], "Must renormalize visit counts"
    assert clean([[12, 0.5], [40, 0.0]]) == [[12, 1.0]], "Zero-probability entries are dropped"
    for bad in ([[4096, 1.0]], [[-1, 1.0]], [["12", 1.0]], [[12, -0.5]], [[12, float("nan")]], [[12]], [[True, 1.0]], [[12, 0.0]]):
        assert clean(bad) is None, f"Should reject {bad!r}"


def test_learns_mcts_visit_distribution() -> None:
    from nn_model import NeuralChessEngine

    import random

    tmp_dir = Path(tempfile.mkdtemp(prefix="chess_nn_test_pi_"))
    try:
        # Seeded init + batch sampling: unseeded, 30 steps landed anywhere in P(e4) 0.5-0.85 (flaky)
        torch.manual_seed(0)
        random.seed(0)
        engine = NeuralChessEngine(data_dir=tmp_dir)
        board = Board.from_fen(START_FEN)
        e4 = Move("e2", "e4").policy_index()
        d4 = Move("d2", "d4").policy_index()
        entry = {"fen": START_FEN, "from": "e2", "to": "e4", "pi": [[e4, 3], [d4, 1]]}
        for _ in range(30):
            engine.learn_from_game([entry], "1/2-1/2")

        assert engine._replay_buffer[-1]["pi"] == [[e4, 0.75], [d4, 0.25]]
        probs = torch.softmax(engine._evaluate_nn_single(board)[0], dim=0)
        p_e4, p_d4 = float(probs[e4]), float(probs[d4])
        ratio = p_e4 / max(p_d4, 1e-9)
        assert p_e4 + p_d4 > 0.5, f"Policy should concentrate on the visited moves, got {p_e4 + p_d4:.3f}"
        # 30 Adam steps from a random init land anywhere around the 0.75/0.25 target (ratio seen 1.6-3.7),
        # so check a soft distribution favouring e4 rather than an exact ratio: one-hot would give P(d4) ~ 0.
        assert 0.55 < p_e4 < 0.92, f"P(e4) should approach 0.75, got {p_e4:.3f}"
        assert 0.08 < p_d4 < 0.42, f"P(d4) should approach 0.25 (not collapse to one-hot), got {p_d4:.3f}"
        print(f"    (after 30 steps: P(e4)={p_e4:.3f}, P(d4)={p_d4:.3f}, ratio={ratio:.2f} -> target 3.0)")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_selfplay_stores_visit_distribution() -> None:
    from nn_model import NeuralChessEngine

    tmp_dir = Path(tempfile.mkdtemp(prefix="chess_nn_test_selfplay_pi_"))
    try:
        engine = NeuralChessEngine(data_dir=tmp_dir)
        engine.run_self_play(num_games=1, simulations=32, max_plies=6, parallel=1)
        samples = list(engine._replay_buffer)
        assert len(samples) == 6, f"Expected 6 samples, got {len(samples)}"
        for smp in samples:
            pi = smp.get("pi")
            assert pi, "Self-play samples must carry the MCTS visit distribution"
            assert abs(sum(p for _, p in pi) - 1.0) < 0.01
            assert smp["move_idx"] in [idx for idx, _ in pi], "Played move must be among visited moves"
            legal = {m.policy_index() for m in Board.from_fen(smp["fen"]).legal_moves()}
            assert all(idx in legal for idx, _ in pi), "Visit distribution must only cover legal moves"
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_replay_file_compaction() -> None:
    import nn_model

    tmp_dir = Path(tempfile.mkdtemp(prefix="chess_nn_test_replay_"))
    saved = nn_model.MAX_REPLAY_BUFFER
    nn_model.MAX_REPLAY_BUFFER = 10
    try:
        engine = nn_model.NeuralChessEngine(data_dir=tmp_dir)
        sample = {"fen": START_FEN, "move_idx": 796, "value": 0.0}
        line_counts = []
        for _ in range(5):
            engine._append_replay_samples([dict(sample) for _ in range(5)])
            line_counts.append(len(engine.replay_path.read_text(encoding="utf-8").splitlines()))
        # Appends up to 2x capacity (20 lines), then compacts down to the 10 buffered samples
        assert line_counts == [5, 10, 15, 20, 10], f"Unexpected replay file sizes {line_counts}"
        reloaded = nn_model.NeuralChessEngine(data_dir=tmp_dir)
        assert len(reloaded._replay_buffer) == 10 and reloaded._replay_lines_on_disk == 10
    finally:
        nn_model.MAX_REPLAY_BUFFER = saved
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_mcts_tree_reuse() -> None:
    from nn_model import NeuralChessEngine

    tmp_dir = Path(tempfile.mkdtemp(prefix="chess_nn_test_reuse_"))
    try:
        engine = NeuralChessEngine(data_dir=tmp_dir)
        board = Board.from_fen(START_FEN)
        root, _, _, sims = engine._run_mcts_multi([board], simulations=64, time_limit_ms=10_000)[0]
        assert sims == 64 and root.visits == 64

        child = max(root.children, key=lambda c: c.visits)
        kept = child.visits
        assert kept > 1, "Most-visited child should carry a subtree"
        next_board = board.clone()
        next_board.push(child.move)
        priors_before = [ch.prior for ch in child.children]

        root2, _, _, new_sims = engine._run_mcts_multi(
            [next_board], simulations=64, time_limit_ms=10_000, add_dirichlet=True, reuse_roots=[child]
        )[0]
        assert root2 is child, "Reused subtree must become the new root"
        assert child.parent is None, "Reused root must be detached from the old tree"
        assert root2.board.to_fen() == next_board.to_fen()
        assert new_sims == 64 - kept, f"Only missing sims should run: {new_sims} vs {64 - kept}"
        assert root2.visits == 64, f"Total-visit budget should be 64, got {root2.visits}"
        priors_after = [ch.prior for ch in child.children]
        assert abs(sum(priors_after) - sum(priors_before)) < 1e-6 and priors_after != priors_before, (
            "Dirichlet noise must be re-mixed into a reused root"
        )

        # Budget already met by reused visits: no new simulations
        _, _, _, none_needed = engine._run_mcts_multi([next_board], simulations=32, reuse_roots=[root2])[0]
        assert none_needed == 0
        print(f"    (reused {kept}/64 visits -> ran {new_sims} new simulations)")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


class _RefNode:
    """Reference: the pure-Python _MCTSNode (nn_model.py before the Rust port)."""

    def __init__(self, board, parent=None, move=None, prior=0.0):
        self.board, self.parent, self.move, self.prior = board, parent, move, prior
        self.visits, self.value_sum, self.children, self.is_expanded, self.terminal_value = 0, 0.0, [], False, None

    def ensure_board(self):
        if self.board is None:
            cb = self.parent.ensure_board().clone()
            cb.push(self.move)
            self.board = cb
        return self.board

    def q_value(self):
        return self.value_sum / self.visits if self.visits > 0 else 0.0


def _ref_expand(node) -> float:
    """_expand_nodes_batch with w_nn = 0: tactical value and priors only."""
    board = node.ensure_board()
    legal = board.legal_moves()
    status = board.game_status(legal_moves_cache=legal)
    if status == "checkmate":
        node.is_expanded, node.terminal_value = True, -1.0
        return -1.0
    if status != "ongoing":
        node.is_expanded, node.terminal_value = True, 0.0
        return 0.0
    cp = board.evaluate_material_tactical()
    val = math.tanh((cp if board.turn == "w" else -cp) / 450.0)
    scores = [_ref_prior(board, m) for m in legal]
    tot = sum(scores) or 1.0
    node.children = [_RefNode(None, node, m, 0.0 * (1.0 / len(legal)) + 1.0 * (s / tot)) for m, s in zip(legal, scores)]
    node.is_expanded = True
    return val


def _ref_mcts(fen: str, sims: int, batch: int = 16):
    root = _RefNode(py_rules.Board.from_fen(fen))
    _ref_expand(root)
    done = 0
    while root.children and done < sims:
        paths, leaves, pending = [], [], set()
        for _ in range(min(batch, sims - done)):
            node, path = root, [root]
            while node.is_expanded and node.children:
                sp = math.sqrt(node.visits + 1)
                best, best_c = -1e9, node.children[0]
                for ch in node.children:
                    sc = -ch.q_value() + 1.6 * ch.prior * (sp / (1 + ch.visits))
                    if sc > best:
                        best, best_c = sc, ch
                node = best_c
                path.append(node)
            if not node.is_expanded and node.terminal_value is None and id(node) in pending:
                break
            root.visits += 1
            for n in path[1:]:
                n.visits += 1
                n.value_sum += 1.0
            paths.append(path)
            leaves.append(node)
            if not node.is_expanded and node.terminal_value is None:
                pending.add(id(node))
        vals = []
        for leaf in leaves:
            if leaf.terminal_value is not None:
                vals.append(leaf.terminal_value)
            else:
                vals.append(_ref_expand(leaf))
        for path, v in zip(paths, vals):
            root.visits -= 1
            for n in path[1:]:
                n.visits -= 1
                n.value_sum -= 1.0
            for n in reversed(path):
                n.visits += 1
                n.value_sum += v
                v = -v
        done += len(paths)
    return root


def test_mcts_parity_stats() -> None:
    from nn_model import NeuralChessEngine

    fens = [START_FEN, "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4",
            "4r1k1/5pp1/7p/q7/8/8/5PPP/R5K1 w - - 0 1"] + [fen for fen, _d, _n in PERFT_SUITE] + [
            "8/8/8/4k3/8/8/4P3/4K3 w - - 0 1", "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1",
            "rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR w KQkq c6 0 2"]
    tmp_dir = Path(tempfile.mkdtemp(prefix="chess_nn_test_parity_"))
    try:
        engine = NeuralChessEngine(data_dir=tmp_dir)
        engine.nn_blend_weight = lambda: 0.0  # tactical-only search: deterministic, no network influence
        diffs = 0
        for fen in fens:
            root, _n, _d, sims = engine._run_mcts_multi([Board.from_fen(fen)], simulations=128, time_limit_ms=60_000)[0]
            ref = _ref_mcts(fen, 128)
            got = [(c.move.uci(), c.visits) for c in root.children]
            want = [(c.move.uci(), c.visits) for c in ref.children]
            if got != want:
                diffs += 1
                print(f"    differs at {fen}:\n      rust {sorted(got, key=lambda x: -x[1])[:5]}\n      py   {sorted(want, key=lambda x: -x[1])[:5]}")
            assert sims == min(128, sims) and root.visits == ref.visits, (fen, root.visits, ref.visits)
        assert diffs == 0, f"{diffs}/{len(fens)} positions with different visit counts"
        print(f"    ({len(fens)} positions: identical child visit counts after 128 simulations)")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_mcts_invariants() -> None:
    from nn_model import NeuralChessEngine

    tmp_dir = Path(tempfile.mkdtemp(prefix="chess_nn_test_invariants_"))
    try:
        engine = NeuralChessEngine(data_dir=tmp_dir)
        boards = [Board.from_fen(START_FEN), Board.from_fen("r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4")]
        results = engine._run_mcts_multi(boards, simulations=200, time_limit_ms=60_000, add_dirichlet=[True, False])
        for root, nodes, depth, sims in results:
            assert sims == 200 and root.visits == 200, (sims, root.visits)
            assert root.parent is None and root.move is None
            stack = [root]
            while stack:
                n = stack.pop()
                kids = n.children
                if kids:
                    # each visit of n went to one child, except the visit that expanded n
                    assert sum(c.visits for c in kids) in (n.visits - 1, n.visits), (n.visits, sum(c.visits for c in kids))
                    assert abs(sum(c.prior for c in kids) - 1.0) < 1e-6
                assert n.visits >= 0 and -1.0 - 1e-9 <= n.q_value() <= 1.0 + 1e-9
                stack.extend(kids)
            assert nodes > 1 and depth >= 1
            assert len(root.children[0].pv_san(6)) >= 1
        # a checkmated root: no children, no simulations
        mated = Board.from_fen("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")
        root, _n, _d, sims = engine._run_mcts_multi([mated], simulations=32)[0]
        assert sims == 0 and root.children == [] and root.terminal_value == -1.0
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_analyze_from_thread_during_selfplay() -> None:
    from nn_model import NeuralChessEngine

    tmp_dir = Path(tempfile.mkdtemp(prefix="chess_nn_test_threads_"))
    try:
        engine = NeuralChessEngine(data_dir=tmp_dir)
        errors: list = []

        def selfplay() -> None:
            try:
                engine.run_self_play(num_games=2, simulations=32, max_plies=20, parallel=2)
            except Exception as exc:  # pragma: no cover - reported below
                errors.append(exc)

        t = threading.Thread(target=selfplay, daemon=True)
        t.start()
        for _ in range(5):
            res = engine.analyze_position(START_FEN, time_limit_ms=600, top_n=3)
            mv = res["bestMove"]
            assert mv is not None and find_move(Board.from_fen(START_FEN), mv["from"], mv["to"], mv.get("promotion"))
        t.join(timeout=120)
        assert not t.is_alive(), "self-play did not finish"
        assert not errors, errors
        assert engine.games_learned == 2
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_wdl_value_head() -> None:
    from nn_model import ChessResNet, NeuralChessEngine

    model = ChessResNet().eval()
    x = torch.tensor([board_to_tensor_planes(Board.from_fen(START_FEN))] * 4, dtype=torch.float32)
    with torch.no_grad():
        logits, wdl_logits = model.forward_wdl(x)
        _, value = model(x)
    assert tuple(wdl_logits.shape) == (4, 3), f"Unexpected WDL shape {tuple(wdl_logits.shape)}"
    probs = torch.softmax(wdl_logits, dim=1)
    assert torch.allclose(value, probs[:, 0] - probs[:, 2], atol=1e-5), "value must equal P(win) - P(loss)"

    # Learning: a won position should move toward "win", a drawn one toward "draw"
    tmp_dir = Path(tempfile.mkdtemp(prefix="chess_nn_test_wdl_"))
    try:
        engine = NeuralChessEngine(data_dir=tmp_dir)
        won_fen = "6k1/5ppp/8/8/8/8/5PPP/3QR1K1 w - - 0 1"  # White to move, queen + rook up
        drawn_fen = "8/8/4k3/8/8/4K3/4P3/8 b - - 0 1"  # Black to move, K vs K+P on e-file
        for _ in range(25):
            engine.learn_from_game([{"fen": won_fen, "from": "d1", "to": "d8"}], "1-0")
            engine.learn_from_game([{"fen": drawn_fen, "from": "e6", "to": "e5"}], "1/2-1/2")
        engine.model.eval()
        with torch.no_grad():
            xb = torch.tensor(
                [board_to_tensor_planes(Board.from_fen(f)) for f in (won_fen, drawn_fen)],
                dtype=torch.float32,
                device=engine.device,
            )
            _, wdl = engine.model.forward_wdl(xb)
            wdl = torch.softmax(wdl.float(), dim=1).cpu()
        assert wdl[0, 0] > 0.6, f"Won position should predict win, got WDL {wdl[0].tolist()}"
        assert wdl[1, 1] > 0.6, f"Drawn position should predict draw, got WDL {wdl[1].tolist()}"
        print(f"    (won WDL={[round(v, 2) for v in wdl[0].tolist()]}, drawn WDL={[round(v, 2) for v in wdl[1].tolist()]})")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_analyze_reports_wdl() -> None:
    from nn_model import NeuralChessEngine, _wdl_white

    # LC0 convention: W = (1 + Q - D) / 2, L = (1 - Q - D) / 2, then mirrored for Black to move
    assert _wdl_white(0.5, 0.2, True) == {"white": 0.65, "draw": 0.2, "black": 0.15}
    assert _wdl_white(0.5, 0.2, False) == {"white": 0.15, "draw": 0.2, "black": 0.65}
    assert _wdl_white(-1.0, 1.0, True)["black"] >= 0.0, "Inconsistent Q/D must be clamped, not negative"

    tmp_dir = Path(tempfile.mkdtemp(prefix="chess_nn_test_wdl_ui_"))
    try:
        engine = NeuralChessEngine(data_dir=tmp_dir)
        cases = {
            "start": (START_FEN, None),
            "mate_in_1": ("r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4", "white"),
            "checkmated": ("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3", "black"),
            "stalemate": ("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", "draw"),
        }
        for name, (fen, certain) in cases.items():
            res = engine.analyze_position(fen, time_limit_ms=400)
            wdl = res.get("wdl")
            assert isinstance(wdl, dict) and set(wdl) == {"white", "draw", "black"}, f"{name}: missing wdl"
            assert abs(sum(wdl.values()) - 1.0) < 0.01 and min(wdl.values()) >= 0.0, f"{name}: bad wdl {wdl}"
            if certain is not None:
                assert wdl[certain] == 1.0, f"{name}: expected certain {certain}, got {wdl}"
            for tm in res["topMoves"]:
                assert abs(sum(tm["wdl"].values()) - 1.0) < 0.01, f"{name}: bad top-move wdl {tm['wdl']}"
            if certain is None:
                # Displayed WDL must agree with the displayed eval's sign
                eval_cp = res["evalCp"]
                if eval_cp > 50:
                    assert wdl["white"] > wdl["black"], f"eval {eval_cp} but wdl {wdl}"
                elif eval_cp < -50:
                    assert wdl["black"] > wdl["white"], f"eval {eval_cp} but wdl {wdl}"
                print(f"    (start: evalCp={eval_cp}, wdl={wdl})")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_data_dir_from_env() -> None:
    import os
    from nn_model import NeuralChessEngine, default_data_dir

    tmp_dir = Path(tempfile.mkdtemp(prefix="chess_nn_test_datadir_"))
    saved = os.environ.get("CHESS_NN_DATA_DIR")
    try:
        os.environ.pop("CHESS_NN_DATA_DIR", None)
        assert default_data_dir() == AI_SERVER_DIR / "data", "Dev default must stay ai-server/data"
        target = tmp_dir / "user" / "ai-data"
        os.environ["CHESS_NN_DATA_DIR"] = str(target)
        engine = NeuralChessEngine()
        assert engine.data_dir == target and target.is_dir(), f"Engine used {engine.data_dir}"
        assert engine.health_info()["dataDir"] == str(target)
    finally:
        if saved is None:
            os.environ.pop("CHESS_NN_DATA_DIR", None)
        else:
            os.environ["CHESS_NN_DATA_DIR"] = saved
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_js_distillation_batch_and_arena_gate() -> None:
    from nn_model import NeuralChessEngine

    tmp_dir = Path(tempfile.mkdtemp(prefix="chess_nn_test_distill_"))
    try:
        engine = NeuralChessEngine(data_dir=tmp_dir)
        import random
        from unittest import mock
        import nn_model

        start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
        other = "rnbqkbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBQKBNR b KQkq - 0 1"
        engine.learn_from_games([([{"fen": other, "from": "d7", "to": "d5"}], "1/2-1/2")] * 300, save=False)
        sampled = []
        real_sample = random.sample

        def spy(pop, k):
            batch = real_sample(pop, k)
            sampled.extend(item["fen"] for item in batch)
            return batch

        game = ([{"fen": start, "from": "e2", "to": "e4"}], "1-0")
        with mock.patch.object(nn_model.random, "sample", spy):
            res = engine.learn_from_games([game] * 100, batch_size=64, sample_reuse=2.0, save=False, fresh_only=True)
        assert res["samplesAdded"] == 100 and res["bufferSize"] == 400
        assert len(sampled) == 4 * 64, f"steps should be ceil(100*2/64)=4, sampled {len(sampled)}"
        assert set(sampled) == {start}, "fresh_only must not draw batches from the old replay buffer"

        assert engine.health_info()["arena"] is None
        a = engine.record_arena(0, 0, 12)
        assert a["passed"] is False and a["score"] == 0.0
        b = engine.record_arena(7, 2, 3)
        assert b["passed"] is True and abs(b["score"] - 0.6667) < 1e-3
        assert engine.record_arena(5, 0, 0)["passed"] is False, "Too few games must not pass"
        engine.record_arena(7, 2, 3)
        reloaded = NeuralChessEngine(data_dir=tmp_dir)
        assert reloaded.health_info()["arena"]["passed"] is True, "Arena result must persist in the checkpoint"
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_selfplay_weights_publish_and_reload() -> None:
    from nn_model import NeuralChessEngine

    tmp_dir = Path(tempfile.mkdtemp(prefix="chess_nn_test_weights_"))
    try:
        main = NeuralChessEngine(data_dir=tmp_dir)
        main.training_steps = 123
        path = tmp_dir / "selfplay_weights.pt"
        assert main._publish_selfplay_weights(path) and path.exists()

        worker = NeuralChessEngine(data_dir=tmp_dir, load_state=False)
        mtime = worker._load_selfplay_weights(path, -1)
        assert mtime == path.stat().st_mtime_ns and worker.training_steps == 123
        for (name, a), b in zip(main.model.state_dict().items(), worker.model.state_dict().values()):
            assert torch.equal(a.cpu(), b.cpu()), f"Weight {name} not reloaded"
        assert worker._load_selfplay_weights(path, mtime) == mtime, "Unchanged file must not be reloaded"
        assert worker._load_selfplay_weights(tmp_dir / "missing.pt", mtime) == mtime, "Missing file keeps weights"
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_multiprocess_selfplay() -> None:
    import multiprocessing
    from nn_model import NeuralChessEngine

    tmp_dir = Path(tempfile.mkdtemp(prefix="chess_nn_test_mp_"))
    try:
        engine = NeuralChessEngine(data_dir=tmp_dir)
        res = engine.run_self_play_multi(
            workers=2, num_games=4, simulations=16, max_plies=6, parallel=2, publish_every_s=0.5
        )
        prog = engine.selfplay_progress
        assert res["gamesPlayed"] == 4 and engine.games_learned == 4, f"Expected 4 games, got {res['gamesPlayed']}"
        assert prog["status"] == "completed" and prog["errors"] == [], f"Progress: {prog}"
        assert prog["workers"] == 2 and prog["workersAlive"] == 0
        assert sum(prog["results"].values()) == 4
        assert (tmp_dir / "selfplay_weights.pt").exists() and (tmp_dir / "chess_nn.pt").exists()
        assert all(smp.get("pi") for smp in engine._replay_buffer), "Worker games must carry pi"
        assert not engine.is_training

        # Continuous mode: runs until stopped, then every worker process is gone
        t = threading.Thread(
            target=engine.run_self_play_multi,
            kwargs={"workers": 2, "simulations": 16, "max_plies": 4, "parallel": 2, "continuous": True},
            daemon=True,
        )
        t.start()
        deadline = time.time() + 120
        while engine.selfplay_progress.get("gamesDone", 0) < 3 and time.time() < deadline:
            time.sleep(0.1)
        assert engine.selfplay_progress.get("gamesDone", 0) >= 3, f"Workers too slow: {engine.selfplay_progress}"
        assert engine.stop_self_play() is True
        t.join(timeout=60)
        assert not t.is_alive(), "Multi-process self-play did not stop"
        assert engine.selfplay_progress["status"] == "stopped"
        assert multiprocessing.active_children() == [], "Worker processes left running"
        print(f"    (continuous: {engine.selfplay_progress['gamesDone']} games from 2 worker processes before stop)")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_boards_to_tensor_matches_planes() -> None:
    from nn_model import boards_to_tensor

    fens = [START_FEN] + [fen for fen, _d, _n in PERFT_SUITE] + [
        "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",  # en passant square
    ]
    boards = [Board.from_fen(f) for f in fens]
    batched = boards_to_tensor(boards)
    expected = torch.tensor([board_to_tensor_planes(b) for b in boards], dtype=torch.float32)
    assert batched.shape == expected.shape == (len(fens), 18, 8, 8)
    assert torch.equal(batched, expected), "boards_to_tensor differs from board_to_tensor_planes"


def test_parallel_selfplay_and_stop() -> None:
    from nn_model import NeuralChessEngine

    tmp_dir = Path(tempfile.mkdtemp(prefix="chess_nn_test_selfplay_"))
    try:
        engine = NeuralChessEngine(data_dir=tmp_dir)
        res = engine.run_self_play(num_games=3, simulations=16, max_plies=6, parallel=2)
        assert res["gamesPlayed"] == 3, f"Expected 3 games, got {res['gamesPlayed']}"
        assert engine.games_learned == 3, f"Expected 3 games learned, got {engine.games_learned}"
        prog = engine.selfplay_progress
        assert prog["status"] == "completed" and prog["gamesDone"] == 3
        assert sum(prog["results"].values()) == 3
        assert isinstance(prog["liveFen"], str) and len(prog["liveFen"].split()) == 6
        assert not engine.is_training

        # Continuous mode runs until stopped, then reports "stopped"
        t = threading.Thread(
            target=engine.run_self_play,
            kwargs={"simulations": 16, "max_plies": 4, "parallel": 3, "continuous": True},
            daemon=True,
        )
        t.start()
        deadline = time.time() + 60
        while engine.selfplay_progress.get("gamesDone", 0) < 3 and time.time() < deadline:
            time.sleep(0.05)
        assert engine.stop_self_play() is True
        t.join(timeout=30)
        assert not t.is_alive(), "Continuous self-play did not stop"
        assert engine.selfplay_progress["status"] == "stopped"
        assert engine.selfplay_progress["gamesDone"] >= 3
        assert not engine.is_training
        print(f"    (continuous run learned {engine.selfplay_progress['gamesDone']} games before stop)")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> int:
    print("=== Running AI Server Neural Backend Tests ===")
    print("\n[1] Pure-Python chess_logic.py:")
    run_test("starting position has 20 legal moves", test_start_position_legal_moves)
    run_test("Perft(2) from start position == 400", test_perft_depth_2)
    run_test("Perft suite: Kiwipete, pins, en passant, castling, promotions", test_perft_suite)
    run_test("FEN round-trip preservation", test_fen_round_trip)
    run_test("castling kingside (O-O) & queenside (O-O-O)", test_castling_kingside_and_queenside)
    run_test("en passant capture & board state update", test_en_passant_capture)
    run_test("pawn promotion (q/r/b/n) & check detection", test_pawn_promotion)
    run_test("Fool's mate checkmate detection (Qh4#)", test_fools_mate_checkmate)
    run_test("board_to_tensor_planes shape (18, 8, 8) & encoding", test_board_to_tensor_planes)
    run_test("Rust rules == chess_logic on ~2,000 positions", test_rules_parity_random)
    run_test("Rust rules == chess_logic on odd FENs (no king, bad rights, ...)", test_rules_parity_odd_fens)
    run_test("5,000 random FEN strings: ValueError or success, never a panic", test_fen_fuzz_no_panic)
    run_test("Move('a7','a8','Q') == legal a7a8q", test_move_uppercase_promotion)
    run_test("Rust tactics (prior, MVV-LVA, mate-in-1/2, quiescence) == Python", test_tactics_parity)

    print("\n[2] PyTorch CUDA SE-ResNet nn_model.py & server.py:")
    if TORCH_AVAILABLE:
        run_test("SE-ResNet 15x192 conv-policy CUDA forward pass & paramCount > 10M", test_se_resnet_architecture_and_cuda_forward)
        run_test("Conv policy head maps (to-channel, from-square) -> from*64+to", test_conv_policy_index_mapping)
        run_test("Batched MCTS tactics, Mate-in-1, hanging Queen & blunder filter", test_batched_mcts_tactics_and_blunder_filter)
        run_test("Legacy checkpoint migration (4x64 -> 15x192)", test_legacy_checkpoint_migration)
        run_test("Mixed-precision learn_from_game loss reduction & checkpoint reload", test_learn_from_game_mixed_precision_and_checkpoint_reload)
        run_test("GET /health includes paramCount, architecture, precision", test_http_health_endpoint_fields)
        run_test("Batched boards_to_tensor == board_to_tensor_planes", test_boards_to_tensor_matches_planes)
        run_test("Parallel self-play (2 AI sides) + continuous mode stop", test_parallel_selfplay_and_stop)
        run_test("Policy target (pi) validation & normalization", test_policy_target_validation)
        run_test("Learns MCTS visit distribution (soft cross-entropy)", test_learns_mcts_visit_distribution)
        run_test("Self-play stores MCTS visit distribution per move", test_selfplay_stores_visit_distribution)
        run_test("Replay file appends, compacts at 2x capacity", test_replay_file_compaction)
        run_test("MCTS tree reuse: detached root, total-visit budget, root noise", test_mcts_tree_reuse)
        run_test("Rust MCTS == old Python MCTS visit counts (tactical-only, 10 positions)", test_mcts_parity_stats)
        run_test("MCTS invariants: visit budget, child sums, priors, terminal root", test_mcts_invariants)
        run_test("analyze from another thread while self-play runs", test_analyze_from_thread_during_selfplay)
        run_test("WDL value head: value = P(win) - P(loss), learns wins & draws", test_wdl_value_head)
        run_test("analyze_position reports WDL (search-backed, certain on mate/stalemate)", test_analyze_reports_wdl)
        run_test("Data dir from CHESS_NN_DATA_DIR (desktop) or ai-server/data (dev)", test_data_dir_from_env)
        run_test("Self-play weights publish & worker reload", test_selfplay_weights_publish_and_reload)
        run_test("Multi-process self-play: quota, learning, continuous stop, no leftover workers", test_multiprocess_selfplay)
        run_test("JS distillation (/learn/games fresh_only) & arena gate persists", test_js_distillation_batch_and_arena_gate)
        run_test("Per-move value (Stockfish label) overrides game result", test_per_move_value_overrides_result)
    else:
        skip_test("SE-ResNet 15x192 conv-policy CUDA forward pass & paramCount > 10M", "PyTorch not installed")
        skip_test("Conv policy head maps (to-channel, from-square) -> from*64+to", "PyTorch not installed")
        skip_test("Batched MCTS tactics, Mate-in-1, hanging Queen & blunder filter", "PyTorch not installed")
        skip_test("Legacy checkpoint migration (4x64 -> 15x192)", "PyTorch not installed")
        skip_test("Mixed-precision learn_from_game loss reduction & checkpoint reload", "PyTorch not installed")
        skip_test("GET /health includes paramCount, architecture, precision", "PyTorch not installed")
        skip_test("Batched boards_to_tensor == board_to_tensor_planes", "PyTorch not installed")
        skip_test("Parallel self-play (2 AI sides) + continuous mode stop", "PyTorch not installed")
        skip_test("Policy target (pi) validation & normalization", "PyTorch not installed")
        skip_test("Learns MCTS visit distribution (soft cross-entropy)", "PyTorch not installed")
        skip_test("Self-play stores MCTS visit distribution per move", "PyTorch not installed")
        skip_test("Replay file appends, compacts at 2x capacity", "PyTorch not installed")
        skip_test("MCTS tree reuse: detached root, total-visit budget, root noise", "PyTorch not installed")
        skip_test("WDL value head: value = P(win) - P(loss), learns wins & draws", "PyTorch not installed")
        skip_test("analyze_position reports WDL (search-backed, certain on mate/stalemate)", "PyTorch not installed")
        skip_test("Data dir from CHESS_NN_DATA_DIR (desktop) or ai-server/data (dev)", "PyTorch not installed")
        skip_test("Self-play weights publish & worker reload", "PyTorch not installed")
        skip_test("Multi-process self-play: quota, learning, continuous stop, no leftover workers", "PyTorch not installed")

    total = passed + failed
    print(f"\n=== Summary: {passed}/{total} passed, {failed} failed, {skipped} skipped ===")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
