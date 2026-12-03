# Rust MCTS Core Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Move the CPU-bound parts of the NN server (rules, board encoding, MCTS tree, tactical checks) into a Rust Python extension `chess_core`, keeping PyTorch, training, checkpoints and the HTTP API unchanged.

**Architecture:** A PyO3 `cdylib` crate at `chess-core/`. It builds `chess_core.pyd` (abi3, one file for Python ≥3.8) and copies it into `ai-server/`. `nn_model.py` imports `Board`, `Move`, encoding, tactics and the MCTS search from it. Python still owns the model and `_infer`. Each search round: Rust selects leaves and returns an encoded batch, Python runs the GPU, Rust expands and backs up.

**Tech Stack:** Rust stable `x86_64-pc-windows-gnu` (linker: MSYS2 ucrt64 gcc/dlltool, already installed), pyo3 (features `extension-module`, `abi3-py38`, `generate-import-lib`), numpy (rust-numpy), rand, rand_distr; Python 3.12 + torch 2.15 + numpy 2.5 (installed).

**Spec:** `docs/superpowers/specs/2026-12-03-rust-mcts-core-design.md`

## Global Constraints

- Same algorithm as today: c_puct 1.6, virtual loss (+1 visit, +1.0 value_sum on the path below root), Dirichlet α 0.3 mixed 0.75/0.25, `nn_blend_weight` passed in from Python, eval cache max 20,000 entries, MCTS batch 16, inference padded to a multiple of 16 on CUDA.
- Rules results must equal `ai-server/chess_logic.py` exactly: move set and order-independent equality, FEN, SAN, `game_status`, `evaluate_material_tactical`, 18×8×8 encoding. Square index a1=0, `policy_index = from*64+to`.
- Python-facing API keeps the names `nn_model.py` and the tests use today. Promotion letters are stored lowercase.
- Rust code must never panic on any FEN string. Bad FEN raises `ValueError`, the same as `Board.from_fen` today.
- Rust objects are used from several Python threads (HTTP threads, self-play thread). No `#[pyclass(unsendable)]`.
- Never touch `%APPDATA%\TroLyCoVua\ai-data` except in Task 7, after backing up `chess_nn.pt`. All tests use temp dirs.
- The crate lives at `chess-core/`, not inside `ai-server/`. Only `ai-server/chess_core.pyd` ships.
- Not a git repo: the "Commit" step of each task is replaced by "tests pass + note in the task's checkbox".

## Review Focus

1. **Odd FENs from the screen reader** (no king, side not to move in check, castling rights without rook): must behave like `chess_logic` (no crash, same legal moves). Test: `test_rules_parity_odd_fens` in Task 3.
2. **Rust panic inside a request**: PyO3 turns it into `PanicException`, which `server.py` would report as a 500 error. A panic must never happen on user input. Test: fuzz 5,000 random FEN-like strings into `Board.from_fen`, expecting only `ValueError` or success (Task 3).
3. **Analyze running while self-play/learning uses the same engine on another thread**: cache and trees must stay consistent. Test: `test_analyze_from_thread_during_selfplay` in Task 5.
4. **Weights change → stale cache**: `_eval_cache.clear()` must still empty the Rust cache. Existing test `test_learn_from_game...` asserts `len(engine._eval_cache) == 0` (Task 5).
5. **Promotion given as uppercase or missing over HTTP** (`Move("a7","a8","Q")`): must match lowercase legal moves. Test in Task 3.

---

### Task 1: Toolchain and crate skeleton

**Files:**
- Create: `chess-core/Cargo.toml`, `chess-core/src/lib.rs`, `chess-core/build.mjs`
- Modify: `package.json` (scripts `build:core`, `build:exe` → `npm run build:core && electron-builder --win portable --x64`)
- Modify: `.gitignore` is absent; nothing to do.

**Interfaces:**
- Produces: Python module `chess_core` with `chess_core.__version__ = "0.1.0"`, importable from `ai-server/` after `npm run build:core`.

- [ ] **Step 0:** Copy `ai-server/` (without `data/`, `.venv/`, `__pycache__/`) to `%TEMP%\ai-server-py-baseline`, for the Task 6 speed baseline and as a rollback copy.
- [ ] **Step 1:** Install rustup with default host `x86_64-pc-windows-gnu`, toolchain stable, profile minimal (`rustup-init.exe -y --default-host x86_64-pc-windows-gnu --profile minimal`). Verify: `cargo --version` prints a version.
- [ ] **Step 2:** `Cargo.toml`: `[lib] name="chess_core" crate-type=["cdylib","rlib"]`; deps `pyo3 = { features=["extension-module","abi3-py38","generate-import-lib"] }`, `numpy`, `rand`, `rand_distr`; `[profile.release] lto="fat", codegen-units=1, panic="unwind"`. Use the latest compatible versions (`cargo add`).
- [ ] **Step 3:** `build.mjs` runs `cargo build --release` in `chess-core/` with MSYS2 `C:\msys64\ucrt64\bin` prepended to PATH, then copies `target/release/chess_core.dll` to `ai-server/chess_core.pyd`.
- [ ] **Step 4:** Verify: `npm run build:core` then `python -c "import sys; sys.path.insert(0,'ai-server'); import chess_core; print(chess_core.__version__)"` prints `0.1.0`. If linking against MSVC Python fails with the GNU toolchain, stop and ask the user before installing MSVC Build Tools (spec).

### Task 2: Rules in Rust

**Files:**
- Create: `chess-core/src/rules.rs` (board, moves, FEN, attacks, pins, legal moves, push, status, SAN, Zobrist), `chess-core/src/eval.rs` (`evaluate_material_tactical`, PST tables copied from `chess_logic.py` lines 56–131 incl. the `_flip_pst` orientation)

**Interfaces:**
- Produces (Rust): `pub struct Board { squares: [u8; 64] /* 0 = empty, else ASCII piece letter */, white_to_move: bool, castling: u8 /* bits K=1,Q=2,k=4,q=8 */, ep: Option<u8>, halfmove: u32, fullmove: u32 }`; `pub struct Mv { from: u8, to: u8, promo: Option<u8> /* b'q'|b'r'|b'b'|b'n' */, capture: bool, ep: bool, castle: bool }`;
  `Board::from_fen(&str) -> Result<Board, String>`, `to_fen(&self) -> String`, `legal_moves(&self) -> Vec<Mv>` (same generation order as Python: square 0..63, then piece-specific order), `push(&mut self, Mv)`, `in_check(&self, white: bool) -> bool`, `status(&self, legal: &[Mv]) -> Status { Ongoing, Checkmate, Stalemate, FiftyMove, Insufficient }`, `san(&self, Mv, legal: &[Mv]) -> String`, `zobrist(&self) -> u64` (squares+turn+castling+ep only, as `_board_cache_key`), `eval::evaluate(&Board) -> i32`.

- [ ] **Step 1: Write failing `cargo test` perft tests** in `rules.rs` (`#[cfg(test)]`): start position d1=20, d2=400, d3=8902, d4=197281; Kiwipete `r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1pPPPBBPPP/R3K2R w KQkq - 0 1` d1=48 d2=2039 d3=97862; position 3 `8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1` d1=14 d2=191 d3=2812 d4=43238; position 4 `r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1` d3=9467; position 5 `rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8` d3=62379; also every perft entry already in `tests/nn_backend.test.py::test_perft_suite`.
- [ ] **Step 2:** Run `cargo test` in `chess-core/` → fails (not implemented).
- [ ] **Step 3:** Implement as a direct port of `chess_logic.py` (mailbox, same pin logic, king-lift, ep via clone+push, in-check via clone+push). Port semantics exactly: FEN parsing rules (castling filtered to "KQkq" order, bad ep → error, non-digit clocks default 0/1), missing king → `legal_moves` keeps all pseudo-legal moves that don't leave a present king in check (Python: `king_idx < 0` path), insufficient-material rule, SAN disambiguation and `+`/`#`.
- [ ] **Step 4:** `cargo test` → all perft pass.

### Task 3: Python bindings for Board/Move + encoding, switch `nn_model` to them

**Files:**
- Create: `chess-core/src/py_rules.rs`
- Modify: `chess-core/src/lib.rs` (register classes/functions)
- Modify: `ai-server/nn_model.py:37-44` (import from `chess_core`), `ai-server/nn_model.py:67-90` (`boards_to_tensor` body)
- Modify: `tests/nn_backend.test.py` (rules tests run against both modules; parity tests)

**Interfaces:**
- Consumes: Task 2 Rust API.
- Produces (Python, module `chess_core`): constants `START_FEN`, `PIECE_TO_PLANE`, `PIECE_VALUES_CP`; functions `move_to_policy_index(from_sq, to_sq) -> int`, `sq_to_idx(str) -> int`, `idx_to_sq(int) -> str`, `encode_boards(list[Board]) -> numpy.ndarray[float32, (B,18,8,8)]`;
  class `Move(from_sq: str, to_sq: str, promotion: str|None = None)` with read-only attrs `from_sq, to_sq, promotion, from_idx, to_idx, is_capture, is_en_passant, is_castling`, read/write `san`, methods `policy_index() -> int`, `uci() -> str`, `to_dict() -> dict`, `__eq__` on (from, to, promotion);
  class `Board` with `Board.from_fen(fen: str = START_FEN) -> Board` (classmethod/staticmethod), `to_fen()`, `clone()`, `legal_moves() -> list[Move]`, `push(Move)`, `in_check(color: str|None = None)`, `game_status(legal_moves_cache=None) -> str` ('ongoing'|'checkmate'|'stalemate'|'fifty-move'|'insufficient'), `move_to_san(Move, legal_moves_cache=None)`, `evaluate_material_tactical() -> int`, read-only attrs `turn` ('w'|'b'), `castling` (str), `ep_idx` (int|None), `halfmove_clock`, `fullmove_number`, `squares` (list[str|None], a copy).
  `nn_model.boards_to_tensor(boards) = torch.from_numpy(chess_core.encode_boards(boards))`.

- [ ] **Step 1: Write failing tests** in `tests/nn_backend.test.py`:
  - Run each existing rules test (`test_start_position_legal_moves` … `test_board_to_tensor_planes`) for `RULES in (chess_logic, chess_core)`. Refactor them to take the module (`def test_x(R)` and `R.Board.from_fen`). For `chess_core`, `board_to_tensor_planes(b)` is `encode_boards([b])[0].tolist()`.
  - `test_rules_parity_random`: 2,000 positions = 200 random playouts × up to 60 plies (seeded `random.Random(1234)`), plus the first 100 games of `%APPDATA%\TroLyCoVua\lichess-train\elite_2025-07_06.pgn` if the file exists (read-only). For each position: same FEN, same set of `uci()` legal moves, same `game_status`, same `evaluate_material_tactical`, same `move_to_san` for every legal move, `encode_boards` equal to `board_to_tensor_planes`, and same FEN after each `push`.
  - `test_rules_parity_odd_fens`: `"8/8/8/8/8/8/8/k7 w - - 0 1"` (no white king), `"4k3/8/8/8/8/8/8/R3K2R b KQ - 0 1"`, castling rights with the rook missing (`"r3k3/8/8/8/8/8/8/4K3 w KQkq - 0 1"`), en passant square with no pawn: same legal moves and status in both modules.
  - `test_fen_fuzz_no_panic`: 5,000 random strings built from `"rnbqkpRNBQKP12345678/ wb-KQkq0123456789"`, lengths 0–80, seeded: `chess_core.Board.from_fen` either returns or raises `ValueError`. Any other exception fails.
  - `test_move_uppercase_promotion`: `chess_core.Move("a7","a8","Q").promotion == "q"` and it equals the legal `a7a8q` move.
- [ ] **Step 2:** Run `python tests/nn_backend.test.py` → the new tests fail (`chess_core` lacks the classes).
- [ ] **Step 3:** Implement the bindings. `Board`/`Move` are `#[pyclass(frozen)]` or hold their state in `Mutex`; the choice is the builder's, provided they are `Send + Sync`. Switch `nn_model.py` imports to `chess_core`. Keep `chess_logic.py` untouched (test reference only).
- [ ] **Step 4:** `npm run build:core && python tests/nn_backend.test.py` → all tests pass, including the existing MCTS/analyze/self-play tests (MCTS still Python, now on Rust boards).

### Task 4: Tactics in Rust

**Files:**
- Create: `chess-core/src/tactics.rs`
- Modify: `ai-server/nn_model.py:328-451` (replace `_tactical_move_prior_score`, `_mvv_lva_key`, `_has_mate_in_1`, `_is_forced_mate_in_2`, `_quiescence_cp` with thin aliases to `chess_core`)

**Interfaces:**
- Produces (Python): `chess_core.tactical_move_prior_score(board, move) -> float`, `mvv_lva_key(board, move) -> int`, `has_mate_in_1(board) -> Move|None`, `is_forced_mate_in_2(child_board, deadline_s: float|None) -> bool`, `quiescence_cp(board, alpha: int, beta: int, depth_left: int = 2, deadline_s: float|None = None) -> int`. `deadline_s` is an absolute `time.perf_counter()` value. Rust reads the same clock by calling Python's `time.perf_counter` once, then uses `std::time::Instant` for the remaining budget.

- [ ] **Step 1: Write failing test** `test_tactics_parity`: on the 2,000 positions from Task 3, for every legal move compare `tactical_move_prior_score` (abs diff < 1e-9) and `mvv_lva_key` with the Python originals (copy the Python functions into the test file as the reference); compare `has_mate_in_1` (same move or both None), `is_forced_mate_in_2` (no deadline) on every checking move, `quiescence_cp(b, -30000, 30000, 2)` with no deadline.
- [ ] **Step 2:** Run → fails.
- [ ] **Step 3:** Port. Quiescence keeps the same move filter (`is_capture or is_en_passant or promotion`), the stable sort by MVV-LVA descending, the top-6 cut and the `-99000 - depth_left` mate score.
- [ ] **Step 4:** Build and run the whole test file → pass.

### Task 5: MCTS in Rust

**Files:**
- Create: `chess-core/src/mcts.rs` (arena tree, eval cache, select/expand/backprop, Dirichlet, subtree extraction), `chess-core/src/py_mcts.rs`
- Modify: `ai-server/nn_model.py`: delete `_MCTSNode`, `_mix_dirichlet`, `_board_cache_key`, `_cache_put`; rewrite `_evaluate_nn_batch`/`_expand_nodes_batch`/`_run_mcts_multi`/`_select_leaves`/`_backprop`/`_extract_pv` around `chess_core.Search`; `analyze_position` and `_selfplay_game_stream` use node handles; `self._eval_cache = chess_core.EvalCache(MAX_NN_CACHE)`.

**Interfaces:**
- Produces (Python):
  - `EvalCache(capacity: int)`: `__len__`, `clear()`. FIFO eviction like `_cache_put`. Values: (value, {policy_idx: prob}, draw).
  - `Node` handle: attrs `move: Move|None`, `prior: float`, `visits: int`, `is_expanded: bool`, `terminal_value: float|None`, `children: list[Node]`, `parent: Node|None`; methods `q_value()`, `d_value()`, `ensure_board() -> Board`, `pv_san(max_plies: int = 6) -> list[str]` (same rule as `_extract_pv`). Handles stay valid while any handle of the tree is alive.
  - `Search(boards: list[Board], add_dirichlet: list[bool], simulations: int, batch_size: int, c_puct: float, cache: EvalCache, reuse_roots: list[Node|None])`:
    - `select() -> numpy.ndarray|None`: float32 (N,18,8,8) of the leaves that need the NN this round (cache hits and terminals are resolved inside). `None` when no tree is active.
    - `expand(logits: numpy float32 (N,4096), wdl: numpy float32 (N,3), w_nn: float) -> None`: expands those leaves (`expand` with N=0 arrays is allowed) and backs up the whole round.
    - `roots() -> list[tuple[Node, int nodes, int max_depth, int new_sims]]`, the same tuple as today's `_run_mcts_multi`.
    - Root priming (fresh roots expanded with Dirichlet per flag, reused roots re-noised when flagged and already expanded) happens in the first `select`/`expand` pair.
  - `nn_model._run_mcts_multi` keeps its signature and return type. Its loop is: build `Search`, then `while (x := s.select()) is not None and not (time_up and some sims done): logits, wdl = self._infer(pad16(torch.from_numpy(x).to(device))); s.expand(logits[:n].float().cpu().numpy(), wdl[:n].float().cpu().numpy(), self.nn_blend_weight())`. Return `s.roots()`.

- [ ] **Step 1: Write failing tests:**
  - `test_mcts_invariants`: 200 simulations from start on a fresh engine. Root `visits` == 200 (plus 0 for a fresh root, like today); sum of children visits == root visits − 1; no node has visits < 0 or `value_sum` drift (q in [−1, 1]); after the search, every `_run_mcts_multi` root reports `new_sims == 200`.
  - Existing `test_mcts_tree_reuse` and `test_batched_mcts_tactics_and_blunder_filter` pass unchanged. They use `root.children`, `child.visits`, `child.prior` and `reuse_roots=[child]`.
  - `test_analyze_from_thread_during_selfplay`: start `run_self_play(num_games=2, simulations=32, parallel=2)` on a thread, and meanwhile call `analyze_position(START_FEN, 600)` 5 times from the main thread. All return a legal `bestMove`, no exception, and self-play finishes.
  - `test_mcts_parity_stats`: with the NN weight forced to 0 (`w_nn=0` via monkeypatching `nn_blend_weight`), the search is deterministic (no Dirichlet). Rust and the old Python `_run_mcts_multi` (copied into the test as the reference, with `_MCTSNode`) give identical child visit counts after 128 simulations on 10 positions.
- [ ] **Step 2:** Run → fail.
- [ ] **Step 3:** Implement. Algorithm notes not fixed by the interface:
  - Selection ties keep the first child with the strictly highest score (same as Python's `>`).
  - The batch stops early when virtual loss routes to a leaf already pending in this round, as today.
  - Reusing a root copies its subtree into a new arena. The old tree is freed when no handle refers to it.
- [ ] **Step 4:** Build and run the whole test file → pass.

### Task 6: Speed measurement, packaging, docs

**Files:**
- Create: `tools/bench-analyze.py`
- Modify: `CLAUDE.md` (architecture: `chess-core/`, build command, performance notes; remove "pure-Python move generation dominates")

- [ ] **Step 1:** `tools/bench-analyze.py`: loads `NeuralChessEngine` on a temp copy of the real checkpoint (copy `chess_nn.pt` to a temp dir; never write the original), runs `analyze_position(fen, 900)` on 20 fixed FENs (start, the 3 test FENs, 16 from the first Lichess game positions), prints median and mean `nodes`, `nps`, `timeMs`.
- [ ] **Step 2:** Run it against `%TEMP%\ai-server-py-baseline` (Task 1 Step 0) and against `ai-server/`. Report both, unrounded.
- [ ] **Step 3:** `npm run build:exe`. The portable exe contains `resources/ai-server/chess_core.pyd`. Verify by listing `dist/win-unpacked/resources/ai-server/`.
- [ ] **Step 4:** Update `CLAUDE.md` with the measured numbers.

### Task 7: Strength check and app check

- [ ] **Step 1:** Back up `%APPDATA%\TroLyCoVua\ai-data\chess_nn.pt` to `chess_nn.before-rust.pt` and verify with `cmp`. App must be closed.
- [ ] **Step 2:** `python distill_real.py --arena-only --arena-games 50` from `%APPDATA%\TroLyCoVua\lichess-train` (uses the root `ai-server/`, now Rust-backed). Expected: score ≥ 55%. If below, stop and report to the user. The arena result has already closed the app's NN gate at that point.
- [ ] **Step 3:** `npm run desktop`: `/health` responds, and the app suggests NN moves on the start position. Close the app.
