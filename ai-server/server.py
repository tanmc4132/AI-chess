"""
HTTP Server for the PyTorch CUDA Neural Chess Engine.

Listens on 127.0.0.1:8765 (override with CHESS_NN_PORT env var).
Endpoints:
- GET  /health
- POST /analyze         { fen, timeLimitMs?, topN?, simulations? }
- POST /learn/game      { moves: [{ fen, from, to, promotion? }], result }
- POST /learn/games     { games: [{ moves, result }], sampleReuse? }  batched (JS-engine distillation)
- POST /arena           { wins, draws, losses }  NN-vs-JS result; gates NN suggestions in the app
- POST /train/selfplay  { games?, simulations?, parallel?, continuous?, workers? }
                         workers > 1 runs self-play in that many worker processes
- POST /train/stop
"""

from __future__ import annotations

import json
import os
import sys
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional
from urllib.parse import urlparse

# Ensure sibling modules (chess_logic, nn_model) import cleanly from any CWD
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from nn_model import ANALYZE_MAX_SIMULATIONS, NeuralChessEngine  # noqa: E402


class ChessNNHandler(BaseHTTPRequestHandler):
    engine: NeuralChessEngine  # attached on server class / subclass
    server_version = "ChessNNServer/1.0"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        if os.environ.get("CHESS_NN_QUIET") == "1":
            return
        sys.stderr.write(f"[chess-nn] {self.address_string()} - {format % args}\n")

    def _send_cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")

    def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self._send_cors_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> Dict[str, Any]:
        length_hdr = self.headers.get("Content-Length", "0")
        try:
            length = int(length_hdr)
        except ValueError:
            raise ValueError("Invalid Content-Length header")
        if length <= 0:
            return {}
        if length > 20 * 1024 * 1024:
            raise ValueError("Request body too large")
        raw = self.rfile.read(length)
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object")
        return data

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(204)
        self._send_cors_headers()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path.rstrip("/") or "/"
        if path == "/health":
            self._send_json(200, self.engine.health_info())
            return
        self._send_json(404, {"ok": False, "error": f"Not found: {path}"})

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path.rstrip("/") or "/"
        try:
            body = self._read_json_body()
        except Exception as exc:
            self._send_json(400, {"ok": False, "error": f"Invalid JSON: {exc}"})
            return

        try:
            if path == "/analyze":
                fen = body.get("fen")
                if not fen or not isinstance(fen, str):
                    self._send_json(400, {"ok": False, "error": "Missing required 'fen' string"})
                    return
                time_limit_ms = int(body.get("timeLimitMs", 1000))
                top_n = int(body.get("topN", 3))
                simulations = int(body.get("simulations", ANALYZE_MAX_SIMULATIONS))
                result = self.engine.analyze_position(
                    fen=fen,
                    time_limit_ms=time_limit_ms,
                    top_n=top_n,
                    simulations=simulations,
                )
                self._send_json(200, result)
                return

            if path == "/learn/game":
                moves = body.get("moves")
                game_result = body.get("result", "1/2-1/2")
                if not isinstance(moves, list):
                    self._send_json(400, {"ok": False, "error": "Missing required 'moves' array"})
                    return
                res = self.engine.learn_from_game(moves_list=moves, result=game_result)
                self._send_json(200, res)
                return

            if path == "/learn/games":
                games = body.get("games")
                if not isinstance(games, list) or not games:
                    self._send_json(400, {"ok": False, "error": "Missing required 'games' array"})
                    return
                pairs = [(g.get("moves"), g.get("result", "1/2-1/2")) for g in games
                         if isinstance(g, dict) and isinstance(g.get("moves"), list)]
                reuse = min(max(float(body.get("sampleReuse", 1.5)), 0.1), 8.0)
                res = self.engine.learn_from_games(pairs, sample_reuse=reuse, save=True, fresh_only=True)
                self._send_json(200, res)
                return

            if path == "/arena":
                res = self.engine.record_arena(body.get("wins", 0), body.get("draws", 0), body.get("losses", 0))
                self._send_json(200, {"ok": True, "arena": res})
                return

            if path == "/train/selfplay":
                games = int(body.get("games", 2))
                simulations = int(body.get("simulations", 64))
                parallel = int(body.get("parallel", 4))
                continuous = bool(body.get("continuous", False))
                workers = int(body.get("workers", 1))
                if self.engine.is_training:
                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "started": False,
                            "alreadyRunning": True,
                            "selfplayProgress": dict(self.engine.selfplay_progress),
                        },
                    )
                    return

                def _bg_train() -> None:
                    try:
                        if workers > 1:
                            self.engine.run_self_play_multi(
                                workers=workers,
                                num_games=games,
                                simulations=simulations,
                                parallel=parallel,
                                continuous=continuous,
                            )
                        else:
                            self.engine.run_self_play(
                                num_games=games,
                                simulations=simulations,
                                parallel=parallel,
                                continuous=continuous,
                            )
                    except Exception:
                        traceback.print_exc()

                t = threading.Thread(target=_bg_train, name="chess-nn-selfplay", daemon=True)
                t.start()
                self._send_json(200, {"ok": True, "started": True})
                return

            if path == "/train/stop":
                was_running = self.engine.stop_self_play()
                self._send_json(200, {"ok": True, "wasRunning": was_running})
                return

            self._send_json(404, {"ok": False, "error": f"Not found: {path}"})
        except ValueError as exc:
            self._send_json(400, {"ok": False, "error": str(exc)})
        except Exception as exc:
            traceback.print_exc()
            self._send_json(500, {"ok": False, "error": str(exc)})


def create_server(
    host: str = "127.0.0.1",
    port: Optional[int] = None,
    engine: Optional[NeuralChessEngine] = None,
) -> ThreadingHTTPServer:
    resolved_port = port if port is not None else int(os.environ.get("CHESS_NN_PORT", "8765"))
    eng = engine if engine is not None else NeuralChessEngine()

    class _BoundHandler(ChessNNHandler):
        pass

    _BoundHandler.engine = eng
    server = ThreadingHTTPServer((host, resolved_port), _BoundHandler)
    return server


def main() -> None:
    host = os.environ.get("CHESS_NN_HOST", "127.0.0.1")
    port = int(os.environ.get("CHESS_NN_PORT", "8765"))
    engine = NeuralChessEngine()
    server = create_server(host=host, port=port, engine=engine)
    info = engine.health_info()
    print(
        f"[chess-nn] Listening on http://{host}:{port} | "
        f"device={info['device']} ({info['deviceName']}) | "
        f"arch={info['architecture']} ({info['paramCount'] / 1e6:.2f}M params) | "
        f"torch={info['torchVersion']} | "
        f"games={info['gamesLearned']} steps={info['trainingSteps']} | data={info['dataDir']}",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[chess-nn] Shutting down...", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
