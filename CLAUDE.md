# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

"Trợ Lý Cờ Vua" (TroLyCoVua) — a Vietnamese-language chess assistant. It's a dependency-free ES-module web app that's also packaged as a portable Windows Electron exe. It has an optional Python/PyTorch neural-net engine. UI strings and user-facing messages are in Vietnamese.

`dist/` is **electron-builder output**: don't edit it. `dist/win-unpacked/resources/ai-server/` is a stale copy of `ai-server/`, so always edit the root sources and rebuild.

## Commands

```bash
npm start                 # static server for the web app at http://127.0.0.1:3000 (PORT/HOST env override)
npm run desktop           # run as Electron app
npm run build:core        # cargo build chess-core/ (Rust) -> ai-server/chess_core.pyd; needed before nn:server/tests after Rust changes
npm run build:exe         # build:core + electron-builder portable x64 -> dist/TroLyCoVua.exe
npm test                  # JS engine tests (tests/engine.test.mjs: perft, rules, AI)
node tests/screen-tracker.test.mjs   # screen-vision tests (synthetic RGBA boards); not part of npm test
node tests/data-dir.test.mjs         # Electron AI data-folder migration
npm run nn:server         # Python NN server on 127.0.0.1:8765
python tests/nn_backend.test.py      # Python tests; torch-dependent ones are skipped if torch missing
cd chess-core && cargo test --release --lib   # Rust perft/rules tests
python tools/bench-analyze.py [AI_SERVER_DIR] # analyze speed on 20 positions (temp copy of the real checkpoint)
node tools/train-from-js.mjs         # teach the NN from the JS engine + NN-vs-JS arena (needs the NN server up; --arena-only, --rounds, --games)
node tools/train-from-js.mjs --pgn f.pgn --max-games 100000   # supervised learning from human games (e.g. Lichess Elite Database); only [Termination "Normal"] games
powershell ai-server/setup_cuda.ps1  # create ai-server/.venv with CUDA 12.4 torch
```

Tests are plain scripts with a hand-rolled `test(name, fn)` / `run_test(...)` harness, not a framework. To run a single test, comment out the others or call that function directly. There is no linter or bundler: the browser loads `src/*.js` as-is via `<script type="module" src="./src/app.js">`.

## Architecture

**Browser app (`src/`)**
- `rules.js`: `ChessGame` (64-square array, index 0 = a8, `(7-rank)*8+file`; FEN, legal moves, make/undo, Zobrist hashing). `squareToIdx`/`idxToSquare` are the board-index helpers.
- `ai.js`: `ChessAI`, a built-in JS engine using alpha-beta search with quiescence, a TT (a `Map` that's cleared above 40k entries), killer moves and a time deadline (`performance.now()`). It also has a small opening book and `evaluateBoard`/`formatEval`, and generates Vietnamese move explanations.
- `screen-tracker.js`: computer vision that reads a chessboard from a screen capture. It covers ROI auto-detect (`autoDetectBoardRoi`), per-square features (`extractSquareFeatures`) and move/position inference (`ScreenBoardTracker`). Calibrated piece templates are saved in `localStorage`.
- `app.js` (~3k lines): all UI state, rendering, modes, drag/drop, eval bar, arrows, blunder check and screen-share flow. It also contains the NN-server client.
- `pieces.js` (SVG pieces, Vietnamese names) and `sound.js` (sound effects).

**Two engines.** `app.js` polls `http://127.0.0.1:8765/health`. When the NN server is up, it calls `POST /analyze` and maps the NN moves back onto legal JS moves (`mapNnMoveToLegal`). Otherwise it falls back to the in-browser `ChessAI`. When a game finishes, the moves can be sent to `POST /learn/game`. `POST /train/selfplay {continuous, parallel, workers}` starts background self-play and `POST /train/stop` stops it. `/health` → `selfplayProgress.liveFen` feeds the mini board in the UI.

**NN gate.** The app suggests NN moves only if `/health` → `arena.passed` (NN scored ≥55% over ≥10 games vs the JS engine at app settings). Otherwise it uses the JS engine even when "nn-cuda" is selected. `tools/train-from-js.mjs` writes that result (`POST /arena`, stored in checkpoint metadata). Why: after 19k self-play games the NN still lost 12-0 to the JS engine. The same tool distills: it plays JS-vs-JS games on worker threads and sends them to `POST /learn/games`, which calls `learn_from_games(fresh_only=True)` so batches come only from the new games rather than the old self-play replay buffer.

**Self-play internals:**
- `_selfplay_game_stream` is the shared game loop. It runs `parallel` games at once through `_run_mcts_multi`, which does one GPU forward pass per round for the leaves of every game.
- It reuses the played subtree as the next root (`reuse_roots`). `simulations` is a total-visit budget per root, so a reused root only runs the missing simulations.
- `workers` ≤ 1 runs it in-process (`run_self_play`) and learns each game as it ends.
- `workers` > 1 calls `run_self_play_multi`. It spawns `_selfplay_worker_main` processes, each using one CPU core (`torch.set_num_threads(1)`) and its own model copy.
  - Workers send finished games back over an `mp.Queue`. The main process drains the queue and learns everything waiting in one go (`learn_from_games`: batch 256, about 1.5× reuse per sample).
  - Every 10 s it publishes `selfplay_weights.pt` (workers reload it between games) and saves the checkpoint.
  - Why: in-process self-play is CPU-bound on a single core. 4 workers give about 3.4× moves/s on the dev machine; 8 are slower because the GPU time-slices between processes.
- While self-play is running, `analyze_position` takes the lock first (`_priority_lock`). Training gives the lock up between steps (`_yield_lock_to_analyze`). Checkpoint and weights files are snapshotted under the lock but written to disk without it. Together these keep analyze under the UI's 2.5 s timeout.

**Performance notes (measured, keep them in mind when changing hot code):**
- NN inference (`_infer`) replays one CUDA Graph per batch size, because eager mode of the ~90-module SE-ResNet is bound by Python launch overhead. Graphs read live parameter memory, so replace weights in place: use `load_state_dict` and never reassign `self.model`.
- Rules, encoding, tactics and the MCTS tree run in Rust (`chess-core/`, see below). Measured with `tools/bench-analyze.py` (RTX 5060, 900 ms): median 1,826 nodes per analyze in pure Python → 4,996 with Rust (2.7×). With Rust the search is now mostly waiting on sequential batch-16 GPU passes (~2.6 ms each), Larger MCTS batches were measured on 2026-12-03 (491k-step model): nodes per analyze 5,016 / 6,531 / 7,812 at batch 16 / 32 / 64, but the 50-game arena gave 76% / 74% / 75%, so there is no strength gain and the default stays 16 (`BENCH_BATCH` env in bench-analyze, `MCTS_BATCH` in `lichess-train/distill_real.py`).
- Legal-move generation (Rust and `chess_logic.py` alike), when not in check, computes absolute pins once. It tests king moves by lifting the king. Only en passant and in-check positions use clone+push. Perft (cargo test) and the parity tests guard this.
- `/analyze` has no simulation cap by default (`ANALYZE_MAX_SIMULATIONS`), so the time limit decides. The old 420 cap stopped the search at about 0.3–0.5 s of the app's 0.9 s budget.
- `boards_to_tensor` (nn_model) wraps Rust `encode_boards` and must stay equal to `chess_logic.board_to_tensor_planes`; a test checks this.
- JS `ChessAI`: the root uses a top-N fail-low window, and `_negamax` uses PVS, LMR and a check extension. App analysis is capped at depth 4 on purpose, since the JS search runs on the UI thread. To compare strength, run the Win At Chess set at a fixed time per position.

**Python NN server (`ai-server/`)**: stdlib `ThreadingHTTPServer` with CORS (`server.py`). Env vars: `CHESS_NN_HOST`, `CHESS_NN_PORT`, `CHESS_NN_QUIET=1`, `CHESS_NN_DATA_DIR`.
- `chess_core.pyd` (built from `chess-core/`, Rust + PyO3 abi3, toolchain stable-x86_64-pc-windows-gnu linked with MSYS2 ucrt64 gcc; the .pyd only needs Windows system DLLs + python3.dll): `Board`/`Move` (same API as `chess_logic`), `encode_boards`, tactics (`has_mate_in_1`, `is_forced_mate_in_2`, `quiescence_cp`, ...), `EvalCache` (Zobrist-keyed, FIFO 20k), `Search` (select → Python runs `_infer` → expand) and `Node` handles. `nn_model._run_mcts_multi` drives `Search`; a reused root's subtree is copied into a new arena and the same Node object is re-pointed to it.
- `chess_logic.py`: the old pure-Python rules, now only the reference for parity tests (`tests/nn_backend.test.py` checks Rust == Python on ~16k positions, tactics, and MCTS visit counts). The engine does not import it.
- `nn_model.py` → `NeuralChessEngine`: batched MCTS, tactical safety checks (mate-in-1, quiescence, blunder filter), and mixed-precision training on CUDA with a CPU fallback.
- Network: an SE-ResNet (15 blocks × 192 channels).
  - Conv policy head: 64 to-square planes over from-squares, giving index `from*64+to` (see `ChessResNet.policy_planes_to_logits`).
  - WDL value head: `forward_wdl` returns win/draw/loss logits for the side to move. Training uses soft CE against `[max(v,0), 1-|v|, max(-v,0)]`.
  - `forward` returns `value = P(win) - P(loss)`. MCTS and the CUDA Graphs use this.
- MCTS keeps a draw probability (`draw_sum`) next to Q. `analyze_position` turns Q/D into `wdl: {white, draw, black}` using LC0's `W=(1+Q-D)/2`. The value is certain once a mate or stalemate is found. The UI shows it in `#wdl-row` and hides it for the JS engine.
- Data dir: holds `chess_nn.pt` and `replay_buffer.jsonl`.
  - It is `CHESS_NN_DATA_DIR` if set. The desktop app sets that to `%APPDATA%\TroLyCoVua\ai-data`, because the portable exe unpacks `ai-server/` into a temp folder that gets wiped.
  - Otherwise it is `ai-server/data` (dev `npm run nn:server`).
  - On first start with an empty data dir, `electron/data-dir.cjs` copies any old `ai-server/data` files over once.
- Replay sample: `{fen, move_idx, value, pi?}`.
  - Self-play moves carry `pi`, the root MCTS visit distribution as `[[policy_idx, prob], ...]`. Training uses soft cross-entropy against it.
  - Samples without `pi` (human games from `/learn/game`) use a one-hot `move_idx` instead.
  - `pi` that arrives over HTTP is validated by `_clean_policy_target`.
  - The file is append-only and is compacted only at 2× `MAX_REPLAY_BUFFER` lines.
- A checkpoint whose architecture doesn't match is archived to `chess_nn_legacy.pt` and training starts fresh. The replay buffer stays compatible.

**Electron (`electron/`)**
- `main.cjs` serves the app over its own loopback HTTP server on a random port, because ES modules can't load from `file://`. On startup it spawns `ai-server/server.py`, using `ai-server/.venv/Scripts/python.exe` if that exists and system `python` otherwise. It kills the server on quit.
- `preload.cjs` exposes `window.desktopAPI`: list or select capture sources, and toggle always-on-top. Screen capture goes through `setDisplayMediaRequestHandler` with the source the user selected.
- The packaged app ships `ai-server/` as `extraResources`, excluding `.venv`, `__pycache__` and `data/`, so the exe needs Python and torch installed on the user's machine.

The JS rules (`rules.js`) and the Rust rules (`chess-core/src/rules.rs`, with `chess_logic.py` as its test reference) are separate implementations, so a rules fix usually needs to be made in all of them.

## Đang bàn (2026-12-03): thêm cờ tướng, cờ vây và huấn luyện trên 2 máy

Chưa có code nào cho phần này; mới bàn hướng đi.
- Người dùng muốn có model chơi cả cờ tướng và cờ vây, ngoài cờ vua. Đề xuất: mỗi trò **một model riêng** (như AlphaZero), dùng chung khung: MCTS Rust (tách luật cờ ra một interface chung), vòng huấn luyện PyTorch, server, đấu thử mở cổng.
- Thứ tự đề xuất: **cờ tướng trước** (gần cờ vua; bàn 9×10, luật cấm chiếu/đuổi dai rắc rối; dữ liệu ván công khai, Pikafish làm thầy/đối thủ), **cờ vây sau** (công sức lớn; mạng lớn hơn nhiều; nên bắt đầu bàn 9×9; KataGo/GNU Go làm đối thủ, SGF hoặc dữ liệu KataGo để học).
- Người dùng có thêm 1 máy và muốn mỗi máy train một model. Đề xuất: mỗi máy sở hữu một model, **không** train cùng một model trên 2 máy. Máy B cần Python + `setup_cuda.ps1`, Node.js; không cần Rust nếu chép sẵn `ai-server/chess_core.pyd` (Windows x64). Mỗi model một `CHESS_NN_DATA_DIR` riêng (vd `ai-data`, `ai-data-xiangqi`). Đồng bộ code: đề xuất `git init` + repo GitHub riêng tư (dự án chưa phải repo git; chưa làm).
- Trong lúc viết phần cờ tướng, máy B có thể học tiếp cờ vua bằng Lichess Elite 05/2025 trở về trước.
- **Còn chờ người dùng trả lời:** (1) mục đích: trợ lý gợi ý nước (giao diện, đọc màn hình, giải thích tiếng Việt) hay chủ yếu train AI mạnh; (2) máy B: card đồ họa, VRAM, có phải Windows; (3) có đồng ý `git init` không.

## Việc đã xong (2026-12-03): học hết file elite_2025-07_06.pgn (trạng thái mới nhất)

Học nốt ~67.600 ván còn lại (`--skip 400000`, 68 lô, 40 phút, exit 0, không lỗi): 468.305 → 491.643 bước. Đấu thử 50 ván: 32T-12H-6B = **76%, ĐẠT**. Log `run3_skip400000.log`; sao lưu trước đợt: `chess_nn.before-lichess5.pt`.
- File `elite_2025-07_06.pgn` đã học **hết**, không chạy lại. Đã học Lichess Elite 06–11/2025; tháng chưa học: 05/2025 trở về trước.

## Việc đã xong (2026-12-03): lõi Rust cho NN server

Luật cờ, mã hóa, chiến thuật và cây MCTS đã chuyển sang Rust (`chess-core/` → `ai-server/chess_core.pyd`); PyTorch, huấn luyện, checkpoint và API HTTP vẫn là Python. Phân tích 0,9 s: trung vị 1.826 → 4.996 node (2,7×). Test: 36/36 Python + cargo test. Exe đã build lại.
- Đấu thử 50 ván với lõi Rust (model 468.305 bước, không học thêm): 25T-19H-6B = **69%, ĐẠT** (log `lichess-train/arena_rust.log`). Sao lưu trước đó: `chess_nn.before-rust.pt`.

## Việc đã xong (2026-12-03): huấn luyện thêm 400.000 ván Lichess

Xong 05:35, exit 0, không lỗi, 331.776 → 468.305 bước. Đấu thử 50 ván: sau lô 200 = 21T-16H-13B (58%), sau lô 400 = 21T-22H-7B (**64%, ĐẠT**) → cổng NN mở, app gợi ý bằng NN khi chọn NN.
- Đã học 400.000 ván đầu của `elite_2025-07_06.pgn` (tháng 07 rồi 06/2025, 467.647 ván Normal); **không chạy lại từ đầu** (học trùng). Phần còn lại đã học ở đợt sau (xem trên).
- Sao lưu trước đợt này: `chess_nn.before-lichess4.pt`. Log `run2_skip0.log`.
- Nguồn Lichess Elite mới nhất là 11/2025 (đã học); tháng chưa học: 05/2025 trở về trước.

## Việc đã xong (2026-12-03): huấn luyện NN bằng ván Lichess

Huấn luyện đã học xong toàn bộ file (2026-12-02 23:32, exit 0, không lỗi). **Không chạy lại lệnh `--pgn elite_3m.pgn`** (sẽ học trùng).
- Model thật: `%APPDATA%\TroLyCoVua\ai-data\chess_nn.pt`, 331.704 bước sau lô cuối. Bản sao lưu: `chess_nn.before-lichess.pt` (trước mọi lần học Lichess), `chess_nn.before-lichess3.pt` (trước file 3 tháng), `chess_nn.before-js-distill.pt`.
- Đã học: hết file tháng 11/2025 (~227k ván) + hết `elite_3m.pgn` (Lichess Elite tháng 10+9+8/2025 gộp, ~691k ván Termination Normal).
- Dữ liệu + script: `%APPDATA%\TroLyCoVua\lichess-train\` (`distill_real.py` = server NN in-process cổng 8799 trên data dir thật + chạy `tools/train-from-js.mjs`). Log lượt cuối: `run_skip411000.log`.
- Đấu thử NN vs JS, 12 ván mỗi lần: 8% → 13% → 25% → 29% → 33% → 13% → 46% → 71% → 63% (7T-1H-4B, lượt cuối, ĐẠT).
- Sự cố đã gặp: Claude Code tự kill tác vụ nền khi RAM thấp; một lần lỗi CUDA illegal memory access trong `optimizer.step` ở lô 320 lượt trước (chạy lại qua được, chưa rõ nguyên nhân).

Đấu thử 50 ván trước đợt 400.000 ván ở trên (xong 2026-12-03 00:02, log `arena50.log`): 14T-21H-15B = **49%, chưa đạt 55%** (đã bị kết quả 64% ghi đè). Đấu thử lại (đóng app trước): `python distill_real.py --arena-only --arena-games 50`.

Thay đổi code trong đợt này (đã có trong `tools/train-from-js.mjs`): `--pgn` không còn dừng sớm khi đạt 55%, `--skip N`, đấu thử cuối khi file hết trước `--max-games`, `--arena-games N` (25 khai cuộc × 2 màu). Exe chưa build lại sau các thay đổi này (chỉ là tool, không nằm trong app).
