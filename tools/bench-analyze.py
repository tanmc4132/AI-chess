"""Speed of NN analyze (/analyze at the app's 900 ms) on 20 fixed positions.

    python tools/bench-analyze.py [AI_SERVER_DIR]      (env BENCH_BATCH=32 to try another MCTS batch)

Loads a temp copy of the real checkpoint (%APPDATA%\TroLyCoVua\ai-data\chess_nn.pt); the original
is never written. AI_SERVER_DIR defaults to ./ai-server (point it at an older copy to compare).
"""
import os
import shutil
import statistics
import sys
import tempfile
from pathlib import Path

server_dir = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "ai-server")
sys.path.insert(0, str(server_dir))
import nn_model  # noqa: E402
from nn_model import NeuralChessEngine  # noqa: E402

if os.environ.get("BENCH_BATCH"):  # e.g. BENCH_BATCH=32: MCTS leaves per GPU pass (default 16)
    nn_model.DEFAULT_MCTS_BATCH_SIZE = int(os.environ["BENCH_BATCH"])

FENS = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
    "r1b1kbnr/pppp1ppp/2n5/3q4/4P3/2N5/PPPP1PPP/R1BQKBNR w KQkq - 0 4",
    "4r1k1/5pp1/7p/q7/8/8/5PPP/R5K1 w - - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "rnbqkb1r/pp2pppp/3p1n2/8/3NP3/2N5/PPP2PPP/R1BQKB1R b KQkq - 2 5",
    "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 7",
    "rnbqk2r/ppp1bppp/4pn2/3p4/2PP4/2N2N2/PP2PPPP/R1BQKB1R w KQkq - 4 5",
    "r2q1rk1/pp2bppp/2n1pn2/3p4/3P4/2NBPN2/PP3PPP/R2Q1RK1 w - - 0 10",
    "2r2rk1/pp1qbppp/2n1pn2/3p4/3P4/P1NBPN2/1P1Q1PPP/2R2RK1 w - - 4 14",
    "r4rk1/pp3ppp/2n1pn2/q2p4/3P4/P1N1PN2/1P3PPP/R2Q1RK1 b - - 0 13",
    "8/5pk1/6p1/3P4/5P2/6P1/5K2/8 w - - 0 45",
    "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 30",
    "3r2k1/5ppp/8/8/2B5/8/5PPP/6K1 w - - 0 32",
    "8/8/4k3/8/3PK3/8/8/8 w - - 0 60",
    "r1bqk2r/pp2bppp/2nppn2/8/3NP3/2N1B3/PPPQ1PPP/R3KB1R w KQkq - 2 8",
]

src = Path(os.environ["APPDATA"]) / "TroLyCoVua" / "ai-data" / "chess_nn.pt"
tmp = Path(tempfile.mkdtemp(prefix="bench_analyze_"))
try:
    shutil.copy2(src, tmp / "chess_nn.pt")
    engine = NeuralChessEngine(data_dir=tmp)
    engine.analyze_position(FENS[0], time_limit_ms=900)  # warm-up: CUDA graph capture
    rows = []
    for fen in FENS:
        engine._eval_cache.clear()  # each position from a cold cache, as a fresh app position
        r = engine.analyze_position(fen, time_limit_ms=900, top_n=3)
        rows.append((r["nodes"], r["nps"], r["timeMs"]))
    for name, i in (("nodes", 0), ("nps", 1), ("timeMs", 2)):
        vals = [row[i] for row in rows]
        print(f"{name:7s} median {statistics.median(vals):9.1f}  mean {statistics.mean(vals):9.1f}  min {min(vals)}  max {max(vals)}")
finally:
    shutil.rmtree(tmp, ignore_errors=True)
