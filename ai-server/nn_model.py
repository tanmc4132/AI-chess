"""
PyTorch CUDA Neural Chess Engine & Self-Learning Module.

Architecture:
- ChessResNet: LC0/AlphaZero-style 10-block x 128-channel SE-ResNet
  (18x8x8 -> Squeeze-and-Excitation Residual Tower -> Policy 4096 + Value [-1, 1])
- RTX Tensor Core acceleration (BF16/FP16 AMP, cuDNN benchmark, TF32 matmul)
- Batched GPU PUCT/MCTS Search (batch_size=16, virtual loss, in-memory eval cache)
- Tactical Backbone: Mate-in-1, Mate-in-2, and 2-ply capture-quiescence blunder filter
- Online learning from played games + background self-play reinforcement loop
- Persistent checkpointing with safe legacy migration (ai-server/data/chess_nn.pt)
  and replay buffer (ai-server/data/replay_buffer.jsonl, max 50,000 positions).
"""

from __future__ import annotations

import json
import math
import os
import contextlib
import multiprocessing as mp
import pickle
import queue
import traceback
import platform
import random
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable, Deque, Dict, Iterator, List, Optional, Tuple

import chess_core
import torch
import torch.nn as nn
import torch.nn.functional as F

from chess_core import (  # Rust rules (chess-core/); chess_logic.py is the test reference
    PIECE_TO_PLANE,
    PIECE_VALUES_CP,
    START_FEN,
    Board,
    Move,
    encode_boards,
    move_to_policy_index,
)

MAX_REPLAY_BUFFER = 50_000
MAX_NN_CACHE = 20_000
DEFAULT_SIMULATIONS = 420
# analyze: the time limit decides (a 420 cap stopped the search at ~0.3 s of a 0.9 s budget)
ANALYZE_MAX_SIMULATIONS = 100_000
DEFAULT_TIME_LIMIT_MS = 1000
DEFAULT_MCTS_BATCH_SIZE = 16
# Worker processes for run_self_play_multi: one CPU core + ~0.5 GB of GPU memory each
MAX_SELFPLAY_WORKERS = max(1, min(12, (os.cpu_count() or 2) - 2))



def default_data_dir() -> Path:
    """CHESS_NN_DATA_DIR (the desktop app sets a per-user folder) or ai-server/data for dev runs."""
    env = os.environ.get("CHESS_NN_DATA_DIR")
    return Path(env) if env else Path(__file__).resolve().parent / "data"


_CUDA_WARMED_UP = False


def boards_to_tensor(boards: List[Board]) -> torch.Tensor:
    """(B, 18, 8, 8) float32 CPU tensor, encoded in Rust (== chess_logic.board_to_tensor_planes)."""
    return torch.from_numpy(encode_boards(boards))


def get_compute_device() -> Tuple[torch.device, bool, str]:
    """Select CUDA GPU automatically when available, falling back to CPU."""
    cuda_ok = bool(torch.cuda.is_available())
    if cuda_ok:
        device = torch.device("cuda")
        try:
            device_name = torch.cuda.get_device_name(0)
        except Exception:
            device_name = "CUDA GPU"
        return device, True, device_name
    cpu_name = platform.processor() or platform.machine() or "CPU"
    return torch.device("cpu"), False, cpu_name


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention block (LC0-style)."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        hidden = max(16, channels // reduction)
        self.fc1 = nn.Linear(channels, hidden)
        self.fc2 = nn.Linear(hidden, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = x.mean(dim=(2, 3))
        s = F.relu(self.fc1(s), inplace=True)
        s = torch.sigmoid(self.fc2(s)).unsqueeze(-1).unsqueeze(-1)
        return x * s


class ResidualBlock(nn.Module):
    """Residual convolutional block with Squeeze-and-Excitation channel attention."""

    def __init__(self, channels: int = 128, se_reduction: int = 4) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.se = SEBlock(channels, reduction=se_reduction)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        return F.relu(out + x, inplace=True)


class ChessResNet(nn.Module):
    """
    LC0/AlphaZero-style 15x192 SE-ResNet for chess policy (4096 = from*64+to) and value ([-1, 1]).

    The policy head is convolutional (LC0 "conv policy"): a 3x3 conv then a 1x1 conv to 64 planes,
    where plane = destination square and spatial position = origin square. A 2048->4096 FC head
    (the previous design) spent ~70% of all parameters on learning every from/to pair separately;
    those parameters now go to the residual body. 15x192 was picked by measured latency on an
    RTX 5060 (CUDA Graphs, ~2.6ms per batch of 16), small next to the CPU-bound MCTS.
    """

    def __init__(
        self,
        in_channels: int = 18,
        channels: int = 192,
        num_blocks: int = 15,
        se_reduction: int = 4,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.channels = channels
        self.num_blocks = num_blocks
        self.se_reduction = se_reduction

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.res_blocks = nn.ModuleList(
            [ResidualBlock(channels, se_reduction=se_reduction) for _ in range(num_blocks)]
        )

        # Policy Head: (B, C, 8, 8) -> Conv(C->C, 3x3) + BN + ReLU -> Conv(C->64, 1x1) -> (B, 4096)
        self.policy_conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.policy_bn = nn.BatchNorm2d(channels)
        self.policy_out = nn.Conv2d(channels, 64, kernel_size=1)

        # Value Head (WDL): (B, C, 8, 8) -> Conv(C->32, 1x1) + BN + ReLU -> Linear(2048, 256) -> ReLU
        # -> Linear(256, 3) = win/draw/loss logits for the side to move. A scalar tanh head can't
        # tell "dead draw" from "50/50 sharp position"; WDL learns draws as their own outcome.
        self.value_conv = nn.Conv2d(channels, 32, kernel_size=1, bias=False)
        self.value_bn = nn.BatchNorm2d(32)
        self.value_fc1 = nn.Linear(32 * 64, 256)
        self.value_wdl = nn.Linear(256, 3)

    @staticmethod
    def policy_planes_to_logits(planes: torch.Tensor) -> torch.Tensor:
        """(B, 64 to-planes, 8, 8 from-squares) -> (B, 4096) with index from*64 + to."""
        return planes.flatten(2).transpose(1, 2).reshape(planes.shape[0], 4096)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """(policy_logits (B, 4096), value (B,) = P(win) - P(loss) in [-1, 1], side to move)."""
        policy_logits, wdl_logits = self.forward_wdl(x)
        wdl = torch.softmax(wdl_logits.float(), dim=1)
        return policy_logits, wdl[:, 0] - wdl[:, 2]

    def forward_wdl(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """(policy_logits (B, 4096), wdl_logits (B, 3) ordered win/draw/loss for the side to move)."""
        h = self.stem(x)
        for block in self.res_blocks:
            h = block(h)

        p = F.relu(self.policy_bn(self.policy_conv(h)), inplace=True)
        policy_logits = self.policy_planes_to_logits(self.policy_out(p))

        v = F.relu(self.value_bn(self.value_conv(h)), inplace=True)
        v = v.flatten(1)
        v = F.relu(self.value_fc1(v), inplace=True)
        return policy_logits, self.value_wdl(v)


def _cpu_copy(obj: Any) -> Any:
    """Deep copy of a (nested) state dict with every tensor cloned to CPU."""
    if isinstance(obj, torch.Tensor):
        return obj.detach().to("cpu", copy=True)
    if isinstance(obj, dict):
        return {k: _cpu_copy(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_cpu_copy(v) for v in obj)
    return obj


def _wdl_white(val_stm: float, draw: float, white_to_move: bool) -> Dict[str, float]:
    """
    Win/draw/loss for display, White's perspective, from a side-to-move value Q in [-1, 1] and a
    draw probability D (LC0 convention): W = (1 + Q - D) / 2, L = (1 - Q - D) / 2.
    """
    d = min(max(draw, 0.0), 1.0)
    win = max(0.0, (1.0 + val_stm - d) / 2.0)
    loss = max(0.0, (1.0 - val_stm - d) / 2.0)
    total = (win + d + loss) or 1.0
    win, d, loss = win / total, d / total, loss / total
    if not white_to_move:
        win, loss = loss, win
    return {"white": round(win, 3), "draw": round(d, 3), "black": round(loss, 3)}


def _wdl_decided(white_wins: Optional[bool]) -> Dict[str, float]:
    """Certain result: True = White wins, False = Black wins, None = draw."""
    if white_wins is None:
        return {"white": 0.0, "draw": 1.0, "black": 0.0}
    return {"white": 1.0, "draw": 0.0, "black": 0.0} if white_wins else {"white": 0.0, "draw": 0.0, "black": 1.0}


def _cp_to_value(cp_side_to_move: float) -> float:
    """Smoothly map centipawns (from side-to-move perspective) to [-1, +1]."""
    return math.tanh(cp_side_to_move / 450.0)


def _value_to_cp(val_white: float) -> int:
    """Map White-perspective value in (-1, +1) to centipawns."""
    clamped = max(-0.995, min(0.995, val_white))
    return int(round(450.0 * math.atanh(clamped)))


# Tactical helpers run in Rust (chess-core/src/tactics.rs); deadlines are time.perf_counter() values
_tactical_move_prior_score = chess_core.tactical_move_prior_score
_mvv_lva_key = chess_core.mvv_lva_key
_has_mate_in_1 = chess_core.has_mate_in_1


def _is_forced_mate_in_2(child_board: Board, deadline: Optional[float] = None) -> bool:
    return chess_core.is_forced_mate_in_2(child_board, deadline)


def _quiescence_cp(board: Board, alpha: int, beta: int, depth_left: int = 2, deadline: Optional[float] = None) -> int:
    return chess_core.quiescence_cp(board, alpha, beta, depth_left, deadline)


class NeuralChessEngine:
    """Manages the PyTorch CUDA SE-ResNet, batched MCTS search, tactical backbone, and training."""

    def __init__(self, data_dir: Optional[Path] = None, load_state: bool = True) -> None:
        """load_state=False skips checkpoint + replay buffer (self-play workers get weights published)."""
        self.data_dir = Path(data_dir) if data_dir is not None else default_data_dir()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_path = self.data_dir / "chess_nn.pt"
        self.replay_path = self.data_dir / "replay_buffer.jsonl"

        self.device, self.cuda_available, self.device_name = get_compute_device()
        if self.cuda_available:
            torch.backends.cudnn.benchmark = True
            torch.set_float32_matmul_precision("high")
            try:
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
            except Exception:
                pass
            if torch.cuda.is_bf16_supported():
                self.precision = "bf16"
                self.amp_dtype = torch.bfloat16
            else:
                self.precision = "fp16"
                self.amp_dtype = torch.float16
        else:
            self.precision = "fp32"
            self.amp_dtype = torch.float32

        self.model = ChessResNet().to(self.device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-3, weight_decay=1e-4)
        self.scaler = torch.amp.GradScaler(
            "cuda", enabled=(self.cuda_available and self.precision == "fp16")
        )

        self.param_count: int = self.model.param_count()
        device_tag = "CUDA" if self.cuda_available else "CPU"
        self.architecture: str = (
            f"SE-ResNet {self.model.num_blocks}x{self.model.channels} WDL "
            f"({self.precision.upper()} {device_tag})"
        )

        self.games_learned: int = 0
        self.training_steps: int = 0
        self.last_loss: Optional[float] = None
        self.model_loaded: bool = False
        # Last arena vs the JS engine (record_arena); the app only suggests NN moves once passed
        self.arena: Optional[Dict[str, Any]] = None

        self.is_training: bool = False
        self.selfplay_progress: Dict[str, Any] = {
            "status": "idle",
            "currentGame": 0,
            "totalGames": 0,
            "movesPlayed": 0,
        }

        self._lock = threading.RLock()
        # CUDA Graphs per inference batch size (None = disabled / CPU); see _infer
        self._graphs: Optional[Dict[int, Any]] = {} if self.cuda_available else None
        self._selfplay_stop = threading.Event()
        # Count of analyze requests waiting for _lock; self-play yields to them so the UI stays responsive.
        self._analyze_waiting = 0
        self._waiting_lock = threading.Lock()
        self._replay_buffer: Deque[Dict[str, Any]] = deque(maxlen=MAX_REPLAY_BUFFER)
        self._replay_lines_on_disk = 0
        # Bounded NN evaluation cache (Rust, keyed by Zobrist hash): position -> (value, policy, draw)
        self._eval_cache = chess_core.EvalCache(MAX_NN_CACHE)

        if load_state:
            self._load_checkpoint()
            self._load_replay_buffer()
        else:
            self.model_loaded = True
        self._warmup_cuda()

    @torch.no_grad()
    def _warmup_cuda(self) -> None:
        """Warm up cuDNN benchmark kernels for B=1 and B=16 so the first analyze_position call never stalls."""
        if not self.cuda_available:
            return
        try:
            self.model.eval()
            for bs in (1, DEFAULT_MCTS_BATCH_SIZE):
                dummy = torch.zeros((bs, self.model.in_channels, 8, 8), dtype=torch.float32, device=self.device)
                with torch.amp.autocast("cuda", dtype=self.amp_dtype):
                    self.model(dummy)
            torch.cuda.synchronize()
        except Exception:
            pass
        self._warmup_cuda_once()

    @torch.no_grad()
    def _warmup_cuda_once(self) -> None:
        """Warm up cuDNN autotuner once per process for B=1 and B=16 so first /analyze is fast."""
        global _CUDA_WARMED_UP
        if not self.cuda_available or _CUDA_WARMED_UP:
            return
        try:
            self.model.eval()
            with torch.amp.autocast("cuda", dtype=self.amp_dtype):
                for bs in (1, DEFAULT_MCTS_BATCH_SIZE):
                    dummy = torch.zeros(
                        (bs, self.model.in_channels, 8, 8),
                        dtype=torch.float32,
                        device=self.device,
                    )
                    self.model(dummy)
            torch.cuda.synchronize()
            _CUDA_WARMED_UP = True
        except Exception:
            pass

    def _load_checkpoint(self) -> None:
        if not self.checkpoint_path.exists():
            self.model_loaded = True
            return
        try:
            ckpt = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(ckpt["model_state_dict"], strict=True)
            if "optimizer_state_dict" in ckpt:
                try:
                    self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
                except Exception:
                    pass
            meta = ckpt.get("metadata", {})
            self.games_learned = int(meta.get("games_learned", 0))
            self.training_steps = int(meta.get("training_steps", 0))
            self.last_loss = meta.get("last_loss", None)
            self.arena = meta.get("arena")
            self.model_loaded = True
        except Exception:
            # Architecture mismatch (e.g., legacy 4x64) or corrupted file:
            # archive old checkpoint to chess_nn_legacy.pt and start cleanly.
            legacy_path = self.checkpoint_path.with_name("chess_nn_legacy.pt")
            try:
                os.replace(self.checkpoint_path, legacy_path)
            except OSError:
                pass
            self.model = ChessResNet(
                in_channels=self.model.in_channels,
                channels=self.model.channels,
                num_blocks=self.model.num_blocks,
                se_reduction=self.model.se_reduction,
            ).to(self.device)
            self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-3, weight_decay=1e-4)
            self.games_learned = 0
            self.training_steps = 0
            self.last_loss = None
            self.model_loaded = True

    def _checkpoint_payload(self) -> Dict[str, Any]:
        """Snapshot model + optimizer as CPU copies (call under _lock); safe to write after releasing it."""
        return {
            "model_state_dict": _cpu_copy(self.model.state_dict()),
            "optimizer_state_dict": _cpu_copy(self.optimizer.state_dict()),
            "metadata": {
                "games_learned": self.games_learned,
                "training_steps": self.training_steps,
                "last_loss": self.last_loss,
                "architecture": self.architecture,
                "param_count": self.param_count,
                "precision": self.precision,
                "arena": self.arena,
            },
        }

    def _write_checkpoint(self, payload: Dict[str, Any]) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = self.checkpoint_path.with_suffix(".pt.tmp")
        torch.save(payload, tmp_path)
        os.replace(tmp_path, self.checkpoint_path)

    def _save_checkpoint(self) -> None:
        self._write_checkpoint(self._checkpoint_payload())

    def _load_replay_buffer(self) -> None:
        if not self.replay_path.exists():
            return
        try:
            with self.replay_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    self._replay_lines_on_disk += 1
                    try:
                        item = json.loads(line)
                        if "fen" in item and "move_idx" in item and "value" in item:
                            self._replay_buffer.append(item)
                    except json.JSONDecodeError:
                        continue
        except OSError:
            pass

    def _append_replay_samples(self, samples: List[Dict[str, Any]]) -> None:
        if not samples:
            return
        self.data_dir.mkdir(parents=True, exist_ok=True)
        for s in samples:
            self._replay_buffer.append(s)

        # Append normally; compact the file down to the in-memory buffer only once it holds
        # 2x the buffer capacity, so a full buffer doesn't trigger a full rewrite every game.
        if self._replay_lines_on_disk + len(samples) > 2 * MAX_REPLAY_BUFFER:
            tmp = self.replay_path.with_suffix(".jsonl.tmp")
            with tmp.open("w", encoding="utf-8") as fh:
                for item in self._replay_buffer:
                    fh.write(json.dumps(item, separators=(",", ":")) + "\n")
            os.replace(tmp, self.replay_path)
            self._replay_lines_on_disk = len(self._replay_buffer)
        else:
            with self.replay_path.open("a", encoding="utf-8") as fh:
                for item in samples:
                    fh.write(json.dumps(item, separators=(",", ":")) + "\n")
            self._replay_lines_on_disk += len(samples)

    def nn_blend_weight(self) -> float:
        """Smoothly shift trust toward NN as training_steps grows (0.15 -> 0.85)."""
        return min(0.85, 0.15 + 0.70 * (1.0 - math.exp(-self.training_steps / 500.0)))

    @torch.no_grad()
    def _infer(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Inference forward pass. On CUDA, replays a captured CUDA Graph per batch size: the
        SE-ResNet is ~90 small modules, so eager mode is bound by Python/kernel-launch overhead,
        not GPU math. Graphs read the live parameter memory, so in-place optimizer updates and
        load_state_dict are picked up. Outputs are reused buffers: copy them before the next call.
        Falls back to eager mode if capture fails.
        """
        if self.model.training:
            self.model.eval()
        if not self.cuda_available:
            return self._wdl_forward(x)
        if self._graphs is not None:
            try:
                g = self._graphs.get(x.shape[0])
                if g is None:
                    g = self._capture_graph(x.shape[0])
                graph, static_in, static_out = g
                static_in.copy_(x)
                graph.replay()
                return static_out
            except Exception as exc:  # pragma: no cover - driver/feature dependent
                print(f"[chess-nn] CUDA Graphs disabled ({exc}); using eager inference", flush=True)
                self._graphs = None
        with torch.amp.autocast("cuda", dtype=self.amp_dtype):
            return self._wdl_forward(x)

    def _wdl_forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """(policy_logits (B, 4096), WDL probabilities (B, 3) for the side to move)."""
        logits, wdl_logits = self.model.forward_wdl(x)
        return logits, torch.softmax(wdl_logits.float(), dim=1)

    def _capture_graph(self, batch: int) -> Tuple[Any, torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        static_in = torch.zeros((batch, self.model.in_channels, 8, 8), dtype=torch.float32, device=self.device)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):  # warm-up on a side stream, as capture requires
            for _ in range(2):
                with torch.amp.autocast("cuda", dtype=self.amp_dtype):
                    self._wdl_forward(static_in)
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            with torch.amp.autocast("cuda", dtype=self.amp_dtype):
                static_out = self._wdl_forward(static_in)
        entry = (graph, static_in, static_out)
        self._graphs[batch] = entry
        return entry

    @torch.no_grad()
    def _evaluate_nn_single(self, board: Board) -> Tuple[torch.Tensor, float]:
        """Run forward pass on a single board; returns (policy_logits[4096] on CPU, value float)."""
        logits, wdl = self._infer(boards_to_tensor([board]).to(self.device))
        return logits[0].detach().float().cpu(), float((wdl[0, 0] - wdl[0, 2]).item())

    def _run_mcts(
        self,
        board: Board,
        simulations: int = DEFAULT_SIMULATIONS,
        time_limit_ms: int = DEFAULT_TIME_LIMIT_MS,
        add_dirichlet: bool = False,
        batch_size: int = DEFAULT_MCTS_BATCH_SIZE,
    ) -> Tuple[Any, int, int, int]:
        """Batched PUCT MCTS from `board`. Returns (root Node, nodes_visited, max_depth, sims_completed)."""
        return self._run_mcts_multi(
            [board],
            simulations=simulations,
            time_limit_ms=time_limit_ms,
            add_dirichlet=add_dirichlet,
            batch_size=batch_size,
        )[0]

    @torch.no_grad()
    def _run_mcts_multi(
        self,
        boards: List[Board],
        simulations: int = DEFAULT_SIMULATIONS,
        time_limit_ms: int = DEFAULT_TIME_LIMIT_MS,
        add_dirichlet: Any = False,
        batch_size: int = DEFAULT_MCTS_BATCH_SIZE,
        reuse_roots: Optional[List[Optional[Any]]] = None,
    ) -> List[Tuple[Any, int, int, int]]:
        """
        Independent MCTS searches for several boards at once (chess_core.Search, in Rust): each
        step Rust selects up to `batch_size` leaves per tree with virtual loss, this method runs
        ONE GPU forward pass for all leaves that miss the eval cache, and Rust expands and backs
        up. `add_dirichlet` is a bool or a per-board list of bools.

        `reuse_roots[i]`, when given, is the Node kept from the previous move (the child that was
        played; it must hold `boards[i]`). Its subtree becomes the new detached root (the same
        Node object), its existing visits count toward `simulations` (a total-visit budget per
        root), and Dirichlet noise is re-mixed into its priors when its flag is set.
        Returns one (root Node, nodes_visited, max_depth, new_sims_completed) per board.
        """
        flags = add_dirichlet if isinstance(add_dirichlet, list) else [bool(add_dirichlet)] * len(boards)
        search = chess_core.Search(
            boards, flags, int(simulations), max(1, int(batch_size)), 1.6, float(time_limit_ms),
            self.nn_blend_weight(), self._eval_cache, reuse_roots,
        )
        while (x := search.select()) is not None:
            n = x.shape[0]
            model_in = torch.from_numpy(x).to(self.device)
            # Pad variable inference batches up to a multiple of 16 on CUDA so cuDNN benchmark /
            # CUDA Graphs only see B=1, 16, 32, ... (multi-game batches exceed 16).
            pad_n = -n % DEFAULT_MCTS_BATCH_SIZE
            if self.cuda_available and n > 1 and pad_n:
                model_in = torch.cat([model_in, model_in.new_zeros((pad_n, *model_in.shape[1:]))], dim=0)
            logits, wdl = self._infer(model_in)
            search.expand(logits[:n].float().cpu().numpy(), wdl[:n].float().cpu().numpy())
        return search.roots()

    def _reason_vi(
        self,
        board: Board,
        move: Move,
        is_mate_1: bool,
        is_mate_2: bool,
        gives_check: bool,
    ) -> str:
        prefix = "SE-ResNet GPU" if self.cuda_available else "SE-ResNet CPU"
        if is_mate_1:
            return f"{prefix}: Chiếu hết!"
        if is_mate_2:
            return f"{prefix}: Chiếu hết bắt buộc trong 2 nước!"
        if move.promotion:
            return f"{prefix}: Phong cấp quân mạnh"
        if move.is_capture or move.is_en_passant or board.squares[move.to_idx] is not None:
            return f"{prefix}: Ăn quân lợi thế"
        if gives_check:
            return f"{prefix}: Chiếu vua gây áp lực"
        if move.is_castling:
            return f"{prefix}: Nhập thành bảo vệ vua"
        return f"{prefix}: Thế trận tối ưu"

    def analyze_position(
        self,
        fen: str,
        time_limit_ms: int = DEFAULT_TIME_LIMIT_MS,
        top_n: int = 3,
        simulations: int = ANALYZE_MAX_SIMULATIONS,
    ) -> Dict[str, Any]:
        """Analyze a FEN position using Batched GPU SE-ResNet MCTS + Tactical Backbone."""
        t0 = time.perf_counter()
        board = Board.from_fen(fen)
        legal_moves = board.legal_moves()

        engine_tag = "cuda-nn" if self.cuda_available else "cpu-nn"

        if not legal_moves:
            status = board.game_status(legal_moves_cache=legal_moves)
            eval_cp = 0
            mate_in = None
            if status == "checkmate":
                eval_cp = -100000 if board.turn == "w" else 100000
                mate_in = 0
            elapsed_ms = max(1, int(round((time.perf_counter() - t0) * 1000)))
            return {
                "bestMove": None,
                "evalCp": eval_cp,
                "mateIn": mate_in,
                "wdl": _wdl_decided(None if status != "checkmate" else board.turn == "b"),
                "topMoves": [],
                "depthReached": 0,
                "nodes": 1,
                "nps": 0,
                "timeMs": elapsed_ms,
                "fromBook": False,
                "engine": engine_tag,
                "deviceName": self.device_name,
            }

        is_white_turn = board.turn == "w"
        eff_time_ms = max(100, int(time_limit_ms))
        eff_sims = max(16, int(simulations))
        total_deadline = t0 + eff_time_ms / 1000.0

        # Fast-path: Instant Mate-in-1 check before MCTS (returns in <5ms when forced M1 exists)
        root_children_boards: List[Tuple[Move, Board, bool, bool]] = []
        mate1_moves: List[Tuple[Move, Board]] = []
        for mv in legal_moves:
            cb = board.clone()
            cb.push(mv)
            in_chk = cb.in_check()
            is_m1 = in_chk and (not cb.legal_moves())
            root_children_boards.append((mv, cb, in_chk, is_m1))
            if is_m1:
                mate1_moves.append((mv, cb))

        if mate1_moves:
            top_moves_out: List[Dict[str, Any]] = []
            # Mate-in-1 moves first, then remaining moves by quick static eval
            ordered = sorted(
                root_children_boards,
                key=lambda item: (
                    1 if item[3] else 0,
                    item[1].evaluate_material_tactical() if is_white_turn else -item[1].evaluate_material_tactical(),
                ),
                reverse=True,
            )
            for mv, cb, in_chk, is_m1 in ordered[: max(1, int(top_n))]:
                san = board.move_to_san(mv, legal_moves_cache=legal_moves)
                if is_m1:
                    mv_eval_cp = 100000 if is_white_turn else -100000
                    mv_mate_in: Optional[int] = 1 if is_white_turn else -1
                    mv_wdl = _wdl_decided(is_white_turn)
                else:
                    mv_eval_cp = cb.evaluate_material_tactical()
                    mv_mate_in = None
                    cp_stm = mv_eval_cp if is_white_turn else -mv_eval_cp
                    mv_wdl = _wdl_white(_cp_to_value(cp_stm), 0.0, is_white_turn)
                top_moves_out.append(
                    {
                        "move": {
                            "from": mv.from_sq,
                            "to": mv.to_sq,
                            "promotion": mv.promotion,
                            "san": san,
                        },
                        "evalCp": mv_eval_cp,
                        "mateIn": mv_mate_in,
                        "pv": [san],
                        "reason": self._reason_vi(board, mv, is_m1, False, in_chk),
                        "policyProb": 1.0 if is_m1 else 0.0,
                        "wdl": mv_wdl,
                    }
                )
            elapsed_sec = max(0.001, time.perf_counter() - t0)
            elapsed_ms = int(round(elapsed_sec * 1000))
            return {
                "bestMove": top_moves_out[0]["move"],
                "evalCp": top_moves_out[0]["evalCp"],
                "mateIn": top_moves_out[0]["mateIn"],
                "wdl": top_moves_out[0]["wdl"],
                "topMoves": top_moves_out,
                "depthReached": 1,
                "nodes": len(legal_moves),
                "nps": int(round(len(legal_moves) / elapsed_sec)),
                "timeMs": elapsed_ms,
                "fromBook": False,
                "engine": engine_tag,
                "deviceName": self.device_name,
            }

        # Reserve ~120ms for root tactical verification (Mate-in-2 + blunder quiescence)
        mcts_time_ms = max(80, min(eff_time_ms - 120, int(eff_time_ms * 0.85)))

        with self._priority_lock():
            root, nodes_visited, max_depth, sims_done = self._run_mcts(
                board,
                simulations=eff_sims,
                time_limit_ms=mcts_time_ms,
                add_dirichlet=False,
                batch_size=DEFAULT_MCTS_BATCH_SIZE,
            )

        # Tactical Backbone at Root:
        # 1. Reuse precomputed root child boards & check flags
        # 2. Fast forced Mate-in-2 detection on checking moves (strict time cap)
        # 3. Blunder check (walks into opponent Mate-in-1 + 2-ply capture quiescence) on top candidates
        precomputed_by_uci = {mv.uci(): (cb, in_chk, is_m1) for mv, cb, in_chk, is_m1 in root_children_boards}
        mate1_flags: Dict[int, bool] = {}
        mate2_flags: Dict[int, bool] = {}
        walks_into_mate1: Dict[int, bool] = {}
        check_flags: Dict[int, bool] = {}
        tac_cp_stm: Dict[int, int] = {}

        for idx, ch in enumerate(root.children):
            mv = ch.move
            assert mv is not None
            entry = precomputed_by_uci.get(mv.uci())
            if entry is not None:
                cb, in_chk, is_m1 = entry
            else:
                cb = ch.ensure_board()
                in_chk = cb.in_check()
                is_m1 = in_chk and (not cb.legal_moves())
            check_flags[idx] = in_chk
            mate1_flags[idx] = is_m1
            mate2_flags[idx] = False
            walks_into_mate1[idx] = False
            if is_m1:
                tac_cp_stm[idx] = 100000

        # Phase A: Check all checking moves for forced Mate-in-2 first (typically 1-5 moves, <15ms)
        m2_deadline = min(total_deadline, time.perf_counter() + 0.08)
        for idx, ch in enumerate(root.children):
            if time.perf_counter() >= m2_deadline:
                break
            if check_flags[idx] and not mate1_flags[idx]:
                cb = ch.ensure_board()
                if _is_forced_mate_in_2(cb, deadline=m2_deadline):
                    mate2_flags[idx] = True
                    tac_cp_stm[idx] = 99500
                    break

        # Phase B: Blunder check (walks into opponent Mate-in-1 + 2-ply capture quiescence) on top candidates
        by_visits = sorted(
            range(len(root.children)),
            key=lambda i: (root.children[i].visits, -root.children[i].q_value(), root.children[i].prior),
            reverse=True,
        )
        verify_set: List[int] = []
        seen_v: set[int] = set()
        for i in by_visits[:8]:
            verify_set.append(i)
            seen_v.add(i)
        # Also include top 4 tactical captures/promotions by MVV-LVA
        cap_candidates = [
            i for i, ch in enumerate(root.children)
            if i not in seen_v and ch.move is not None and (ch.move.is_capture or ch.move.promotion)
        ]
        cap_candidates.sort(
            key=lambda i: _mvv_lva_key(board, root.children[i].move),  # type: ignore[arg-type]
            reverse=True,
        )
        for i in cap_candidates[:4]:
            verify_set.append(i)
            seen_v.add(i)

        tac_deadline = max(total_deadline, time.perf_counter() + 0.08)
        for idx in verify_set:
            if mate1_flags[idx] or mate2_flags[idx]:
                continue
            if time.perf_counter() >= tac_deadline:
                break
            ch = root.children[idx]
            cb = ch.ensure_board()

            # Check if move walks into opponent Mate-in-1
            if _has_mate_in_1(cb) is not None:
                walks_into_mate1[idx] = True
                tac_cp_stm[idx] = -99000
                continue

            # 2-ply capture-quiescence tactical score (catches hanging pieces & bad trades)
            if not cb.legal_moves():
                tac_cp_stm[idx] = 0
            else:
                tac_cp_stm[idx] = -_quiescence_cp(cb, -30000, 30000, depth_left=2, deadline=tac_deadline)

        for idx, ch in enumerate(root.children):
            if idx not in tac_cp_stm:
                cb = ch.ensure_board()
                cp_w = cb.evaluate_material_tactical()
                tac_cp_stm[idx] = cp_w if is_white_turn else -cp_w

        safe_tac_scores = [
            tac_cp_stm[i]
            for i in range(len(root.children))
            if not walks_into_mate1[i] and not mate1_flags[i] and not mate2_flags[i]
        ]
        best_safe_tac = max(safe_tac_scores) if safe_tac_scores else 0

        total_visits = sum(ch.visits for ch in root.children) or 1
        w_nn = self.nn_blend_weight()
        w_tac = 1.0 - w_nn

        def _move_rank_key(idx: int) -> Tuple[int, float, int, float]:
            ch = root.children[idx]
            if mate1_flags[idx]:
                return (4, 1e6, ch.visits, ch.prior)
            if mate2_flags[idx]:
                return (3, 9e5, ch.visits, ch.prior)
            if walks_into_mate1[idx]:
                return (0, -1e6, ch.visits, ch.prior)

            t_cp = tac_cp_stm[idx]
            is_blunder = (best_safe_tac - t_cp) >= 180
            tier = 1 if is_blunder else 2

            mcts_val = -ch.q_value() if ch.visits > 0 else _cp_to_value(t_cp)
            t_val = _cp_to_value(t_cp)
            visit_share = ch.visits / total_visits
            blended = w_nn * mcts_val + w_tac * t_val + 0.25 * visit_share
            return (tier, blended, ch.visits, ch.prior)

        ranked_indices = sorted(range(len(root.children)), key=_move_rank_key, reverse=True)

        # Safety guard: if the top-ranked move wasn't in verify_set, verify it for mate-in-1 / quiescence
        verified_set = set(verify_set)
        for _ in range(min(4, len(ranked_indices))):
            top_idx = ranked_indices[0]
            if top_idx in verified_set or mate1_flags[top_idx] or mate2_flags[top_idx]:
                break
            verified_set.add(top_idx)
            cb = root.children[top_idx].ensure_board()
            if _has_mate_in_1(cb) is not None:
                walks_into_mate1[top_idx] = True
                tac_cp_stm[top_idx] = -99000
            elif not cb.legal_moves():
                tac_cp_stm[top_idx] = 0
            else:
                tac_cp_stm[top_idx] = -_quiescence_cp(cb, -30000, 30000, depth_left=2, deadline=tac_deadline)
            ranked_indices = sorted(range(len(root.children)), key=_move_rank_key, reverse=True)

        top_moves_out: List[Dict[str, Any]] = []
        for orig_idx in ranked_indices[: max(1, int(top_n))]:
            ch = root.children[orig_idx]
            mv = ch.move
            assert mv is not None
            san = board.move_to_san(mv, legal_moves_cache=legal_moves)
            is_m1 = mate1_flags[orig_idx]
            is_m2 = mate2_flags[orig_idx]
            gives_check = check_flags[orig_idx]

            t_cp = tac_cp_stm[orig_idx]
            mcts_val = -ch.q_value() if ch.visits > 0 else _cp_to_value(t_cp)
            t_val = _cp_to_value(t_cp)
            val_stm = w_nn * mcts_val + w_tac * t_val
            val_white = val_stm if is_white_turn else -val_stm

            if is_m1:
                mv_eval_cp = 100000 if is_white_turn else -100000
                mv_mate_in: Optional[int] = 1 if is_white_turn else -1
            elif is_m2:
                mv_eval_cp = 99500 if is_white_turn else -99500
                mv_mate_in = 2 if is_white_turn else -2
            elif walks_into_mate1[orig_idx]:
                mv_eval_cp = -99000 if is_white_turn else 99000
                mv_mate_in = -1 if is_white_turn else 1
            else:
                mv_eval_cp = _value_to_cp(val_white)
                mv_mate_in = None
            if mv_mate_in is not None:
                mv_wdl = _wdl_decided(mv_mate_in > 0)
            else:
                # Same blend as the displayed eval; the tactical half carries no draw mass
                mv_wdl = _wdl_white(val_stm, w_nn * ch.d_value(), is_white_turn)

            pv = ch.pv_san(6)
            policy_prob = round(ch.visits / total_visits, 4) if ch.visits > 0 else round(ch.prior, 4)

            top_moves_out.append(
                {
                    "move": {
                        "from": mv.from_sq,
                        "to": mv.to_sq,
                        "promotion": mv.promotion,
                        "san": san,
                    },
                    "evalCp": mv_eval_cp,
                    "mateIn": mv_mate_in,
                    "pv": pv,
                    "reason": self._reason_vi(board, mv, is_m1, is_m2, gives_check),
                    "policyProb": policy_prob,
                    "wdl": mv_wdl,
                }
            )

        best_entry = top_moves_out[0]
        elapsed_sec = max(0.001, time.perf_counter() - t0)
        elapsed_ms = int(round(elapsed_sec * 1000))
        nps = int(round(max(sims_done, nodes_visited) / elapsed_sec))

        return {
            "bestMove": best_entry["move"],
            "evalCp": best_entry["evalCp"],
            "mateIn": best_entry["mateIn"],
            "wdl": best_entry["wdl"],
            "topMoves": top_moves_out,
            "depthReached": max(1, max_depth),
            "nodes": nodes_visited,
            "nps": nps,
            "timeMs": elapsed_ms,
            "fromBook": False,
            "engine": engine_tag,
            "deviceName": self.device_name,
        }

    @staticmethod
    def _parse_result_white_score(result: Any) -> float:
        if isinstance(result, (int, float)):
            if result > 0:
                return 1.0
            if result < 0:
                return -1.0
            return 0.0
        s = str(result).strip().lower()
        if s in ("1-0", "white", "w", "+1", "1"):
            return 1.0
        if s in ("0-1", "black", "b", "-1"):
            return -1.0
        return 0.0

    @staticmethod
    def _clean_policy_target(pi: Any) -> Optional[List[List[float]]]:
        """
        Validate an MCTS visit distribution [[policy_idx, prob], ...] (it can arrive over HTTP)
        and renormalize it. Returns None when absent or unusable, so the sample falls back to
        a one-hot target on the move played.
        """
        if not isinstance(pi, list) or not pi or len(pi) > 4096:
            return None
        out: List[List[float]] = []
        for pair in pi:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                return None
            idx, prob = pair
            if isinstance(idx, bool) or not isinstance(idx, int) or not 0 <= idx < 4096:
                return None
            if isinstance(prob, bool) or not isinstance(prob, (int, float)) or not math.isfinite(prob) or prob < 0:
                return None
            if prob > 0:
                out.append([idx, float(prob)])
        total = sum(p for _, p in out)
        if total <= 0:
            return None
        return [[idx, round(p / total, 4)] for idx, p in out]

    def learn_from_game(
        self,
        moves_list: List[Dict[str, Any]],
        result: Any,
        batch_size: int = 32,
        train_steps: int = 4,
        save: bool = True,
    ) -> Dict[str, Any]:
        """
        Learn one completed game: replay samples appended to replay_buffer.jsonl, a few
        mixed-precision AdamW updates, eval cache cleared, chess_nn.pt persisted (if save).
        """
        samples = self._game_samples(moves_list, result)
        steps = max(1, min(train_steps, len(samples) // 4 + 1))
        return self._learn_samples(samples, games=1, batch_size=batch_size, steps=steps, save=save)

    def learn_from_games(
        self,
        games: List[Tuple[List[Dict[str, Any]], Any]],
        batch_size: int = 256,
        sample_reuse: float = 1.5,
        save: bool = False,
        fresh_only: bool = False,
    ) -> Dict[str, Any]:
        """
        Learn several finished games in one go (multi-process self-play). Per-game training with
        batch 32 could not keep up with 6 workers (it capped throughput at ~80 games/min vs ~190
        generated); large batches sized so each new sample is trained ~sample_reuse times can.
        """
        samples = [smp for moves, result in games for smp in self._game_samples(moves, result)]
        steps = max(1, math.ceil(len(samples) * sample_reuse / batch_size))
        # fresh_only (JS-engine distillation): batches come from these samples only, so each is
        # trained ~sample_reuse times instead of being diluted by the 50k-sample replay buffer
        return self._learn_samples(samples, games=len(games), batch_size=batch_size, steps=steps, save=save,
                                   pool=samples if fresh_only else None)

    def _game_samples(self, moves_list: List[Dict[str, Any]], result: Any) -> List[Dict[str, Any]]:
        """Replay samples {fen, move_idx, value (side to move), pi?} for one finished game."""
        white_outcome = self._parse_result_white_score(result)
        samples: List[Dict[str, Any]] = []
        for entry in moves_list:
            fen = entry.get("fen")
            from_sq = entry.get("from")
            to_sq = entry.get("to")
            if not fen or not from_sq or not to_sq:
                continue
            try:
                turn = fen.strip().split()[1]
                val_target = white_outcome if turn == "w" else -white_outcome
                # per-position value (side to move), e.g. a Stockfish label, overrides the game result
                v = entry.get("value")
                if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
                    val_target = max(-1.0, min(1.0, float(v)))
                p_idx = move_to_policy_index(from_sq, to_sq)
                sample: Dict[str, Any] = {"fen": fen, "move_idx": p_idx, "value": float(val_target)}
                pi = self._clean_policy_target(entry.get("pi"))
                if pi is not None:
                    sample["pi"] = pi
                samples.append(sample)
            except Exception:
                continue
        return samples

    def _learn_samples(
        self,
        samples: List[Dict[str, Any]],
        games: int,
        batch_size: int,
        steps: int,
        save: bool,
        pool: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Append samples to the replay buffer and run `steps` updates on random batches of `pool` (default: replay)."""
        with self._lock:
            self._append_replay_samples(samples)
            self.games_learned += games

            loss_val: Optional[float] = self.last_loss
            buf_len = len(self._replay_buffer)
            if buf_len > 0:
                self.model.train()
                buf_list = pool if pool else list(self._replay_buffer)
                buf_len = len(buf_list)
                total_loss = 0.0
                steps_done = 0
                use_fp16_scaler = self.cuda_available and self.precision == "fp16"

                for _ in range(steps):
                    if self._analyze_waiting > 0:
                        self._yield_lock_to_analyze()
                        self.model.train()  # analyze switched the model to eval mode
                    k = min(batch_size, buf_len)
                    batch = random.sample(buf_list, k)
                    xs: List[Board] = []
                    ys_value: List[float] = []
                    # Sparse policy targets: MCTS visit distribution if stored, else one-hot move played
                    t_rows: List[int] = []
                    t_cols: List[int] = []
                    t_vals: List[float] = []

                    for item in batch:
                        try:
                            b = Board.from_fen(item["fen"])
                            pi = item.get("pi") or [[int(item["move_idx"]), 1.0]]
                            value = float(item["value"])
                        except Exception:
                            continue
                        row = len(xs)
                        xs.append(b)
                        ys_value.append(value)
                        for idx, prob in pi:
                            t_rows.append(row)
                            t_cols.append(int(idx))
                            t_vals.append(float(prob))

                    if not xs:
                        continue

                    x_t = boards_to_tensor(xs).to(self.device)
                    p_t = torch.zeros((len(xs), 4096), dtype=torch.float32)
                    p_t[t_rows, t_cols] = torch.tensor(t_vals, dtype=torch.float32)
                    p_t = p_t.to(self.device)
                    v_t = torch.tensor(ys_value, dtype=torch.float32, device=self.device)

                    # Avoid multi-second cuDNN backward autotune on tiny variable partial batches
                    prev_benchmark = torch.backends.cudnn.benchmark if self.cuda_available else False
                    if self.cuda_available and len(xs) != batch_size:
                        torch.backends.cudnn.benchmark = False

                    try:
                        self.optimizer.zero_grad(set_to_none=True)
                        if self.cuda_available:
                            with torch.amp.autocast("cuda", dtype=self.amp_dtype):
                                pred_logits, pred_wdl = self.model.forward_wdl(x_t)
                        else:
                            pred_logits, pred_wdl = self.model.forward_wdl(x_t)
                        # Soft cross-entropy (AlphaZero): -sum(pi * log p); equals plain CE for one-hot pi
                        log_p = F.log_softmax(pred_logits.float(), dim=1)
                        policy_loss = -(p_t * log_p).sum(dim=1).mean()
                        # WDL target from the side-to-move outcome v in [-1, 1]:
                        # win [1,0,0], draw [0,1,0], loss [0,0,1]; fractional v splits between neighbours
                        wdl_t = torch.stack([v_t.clamp(min=0), 1 - v_t.abs(), (-v_t).clamp(min=0)], dim=1)
                        value_loss = -(wdl_t * F.log_softmax(pred_wdl.float(), dim=1)).sum(dim=1).mean()
                        loss = policy_loss + value_loss

                        if use_fp16_scaler:
                            self.scaler.scale(loss).backward()
                            self.scaler.unscale_(self.optimizer)
                            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 2.0)
                            self.scaler.step(self.optimizer)
                            self.scaler.update()
                        else:
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 2.0)
                            self.optimizer.step()
                    finally:
                        if self.cuda_available:
                            torch.backends.cudnn.benchmark = prev_benchmark

                    total_loss += float(loss.item())
                    steps_done += 1
                    self.training_steps += 1

                if steps_done > 0:
                    loss_val = round(total_loss / steps_done, 5)
                    self.last_loss = loss_val
                    # Invalidate cached NN evaluations because weights changed
                    self._eval_cache.clear()

            if save:  # multi-process self-play saves periodically instead of every game
                self._save_checkpoint()

            return {
                "ok": True,
                "gamesLearned": self.games_learned,
                "trainingSteps": self.training_steps,
                "loss": loss_val,
                "samplesAdded": len(samples),
                "bufferSize": len(self._replay_buffer),
                "deviceName": self.device_name,
            }

    @staticmethod
    def _selfplay_outcome(board: Board, plies: int, max_plies: int) -> Optional[str]:
        """Result string if this self-play game is over (adjudicated by material at max_plies), else None."""
        status = board.game_status(legal_moves_cache=board.legal_moves())
        if status == "checkmate":
            return "0-1" if board.turn == "w" else "1-0"
        if status != "ongoing":
            return "1/2-1/2"
        if plies >= max_plies:
            cp = board.evaluate_material_tactical()
            return "1-0" if cp >= 250 else "0-1" if cp <= -250 else "1/2-1/2"
        return None

    def _yield_lock_to_analyze(self) -> None:
        """
        Called while holding _lock exactly once (inside a single `with self._lock`): release it so
        waiting analyze requests run, then take it back. Keeps the UI's 2.5 s analyze timeout safe
        while a long batched training run is in progress.
        """
        self._lock.release()
        try:
            deadline = time.monotonic() + 5.0
            while self._analyze_waiting > 0 and time.monotonic() < deadline:
                time.sleep(0.002)
        finally:
            self._lock.acquire()

    @contextlib.contextmanager
    def _priority_lock(self):
        """Acquire _lock while flagging a waiting analyze request (see run_self_play)."""
        with self._waiting_lock:
            self._analyze_waiting += 1
        try:
            self._lock.acquire()
        finally:
            with self._waiting_lock:
                self._analyze_waiting -= 1
        try:
            yield
        finally:
            self._lock.release()

    def stop_self_play(self) -> bool:
        """Ask a running self-play loop to stop after the current search step. Returns whether one was running."""
        self._selfplay_stop.set()
        return self.is_training

    def _selfplay_game_stream(
        self,
        parallel: int,
        simulations: int,
        max_plies: int,
        want_more: Callable[[int], bool],
        stop: Any,
        on_live: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Iterator[Tuple[int, List[Dict[str, Any]], str]]:
        """
        Core self-play loop shared by the in-process and worker-process modes. Keeps `parallel`
        games running (both sides = this network), searches all of them with one batched MCTS per
        move step (with tree reuse), and yields (game_id, moves, result) as each game ends.
        New games start while want_more(games_started) is true; `stop` (has is_set()) ends the
        stream after the current step, discarding unfinished games. on_live(game) is called after
        each move step with the lowest-numbered active game.
        """
        games: List[Dict[str, Any]] = []
        started = 0
        while True:
            while len(games) < parallel and want_more(started) and not stop.is_set():
                started += 1
                games.append({"id": started, "board": Board.from_fen(START_FEN), "moves": [], "root": None})
            if not games:
                return

            finished = [
                (gm, out)
                for gm in games
                if (out := self._selfplay_outcome(gm["board"], len(gm["moves"]), max_plies)) is not None
            ]
            for gm, outcome in finished:
                games.remove(gm)
                yield gm["id"], gm["moves"], outcome
            if finished:
                continue
            if stop.is_set():
                return

            while self._analyze_waiting > 0 and not stop.is_set():
                time.sleep(0.005)  # let a pending UI analyze request take the lock first
            with self._lock:
                searches = self._run_mcts_multi(
                    [gm["board"] for gm in games],
                    simulations=simulations,
                    time_limit_ms=600,
                    add_dirichlet=[len(gm["moves"]) < 16 for gm in games],
                    batch_size=DEFAULT_MCTS_BATCH_SIZE,
                    reuse_roots=[gm["root"] for gm in games],
                )

            for gm, (root, _, _, _) in zip(games, searches):
                if not root.children:
                    continue  # no legal moves: _selfplay_outcome ends it next step
                if len(gm["moves"]) < 16:
                    # Temperature-1 sampling proportional to visits (AlphaZero): an unvisited move is
                    # never played, so the played move is always inside the stored pi target
                    weights = [ch.visits for ch in root.children]
                    if sum(weights) == 0:
                        weights = [max(ch.prior, 1e-9) for ch in root.children]
                    chosen = random.choices(root.children, weights=weights, k=1)[0]
                else:
                    chosen = max(root.children, key=lambda c: (c.visits, -c.q_value()))
                mv = chosen.move
                assert mv is not None
                board: Board = gm["board"]
                total_visits = sum(ch.visits for ch in root.children) or 1
                pi = [
                    [ch.move.policy_index(), round(ch.visits / total_visits, 4)]
                    for ch in root.children
                    if ch.visits > 0 and ch.move is not None
                ]
                gm["moves"].append(
                    {"fen": board.to_fen(), "from": mv.from_sq, "to": mv.to_sq, "promotion": mv.promotion, "pi": pi}
                )
                board.push(mv)
                gm["root"] = chosen  # tree reuse: the played subtree seeds the next search

            if on_live is not None:
                on_live(games[0])

    @staticmethod
    def _live_fields(game: Dict[str, Any]) -> Dict[str, Any]:
        last = game["moves"][-1] if game["moves"] else None
        return {
            "currentGame": game["id"],
            "movesPlayed": len(game["moves"]),
            "liveFen": game["board"].to_fen(),
            "lastMove": {"from": last["from"], "to": last["to"]} if last else None,
        }

    def run_self_play(
        self,
        num_games: int = 2,
        simulations: int = 64,
        max_plies: int = 120,
        parallel: int = 4,
        continuous: bool = False,
    ) -> Dict[str, Any]:
        """
        In-process self-play training: `parallel` games at once on this engine, each finished game
        learned immediately. `continuous=True` keeps going until stop_self_play(). Unfinished games
        are discarded on stop. See run_self_play_multi for the multi-process version.
        """
        num_games = max(1, min(50, int(num_games)))
        simulations = max(16, min(600, int(simulations)))
        parallel = max(1, min(16, int(parallel)))
        max_plies = max(1, int(max_plies))

        self._selfplay_stop.clear()
        self.is_training = True
        tally = {"1-0": 0, "0-1": 0, "1/2-1/2": 0}
        progress: Dict[str, Any] = {
            "status": "running",
            "continuous": bool(continuous),
            "parallel": parallel,
            "workers": 1,
            "currentGame": 0,
            "totalGames": 0 if continuous else num_games,
            "gamesDone": 0,
            "movesPlayed": 0,
            "results": tally,
            "liveFen": START_FEN,
            "lastMove": None,
        }
        self.selfplay_progress = progress

        results_summary: List[str] = []
        try:
            for _gid, moves, outcome in self._selfplay_game_stream(
                parallel,
                simulations,
                max_plies,
                want_more=lambda started: continuous or started < num_games,
                stop=self._selfplay_stop,
                on_live=lambda game: progress.update(self._live_fields(game)),
            ):
                self.learn_from_game(moves, outcome)
                results_summary.append(outcome)
                tally[outcome] += 1
                progress["gamesDone"] = len(results_summary)
        finally:
            progress["status"] = "stopped" if self._selfplay_stop.is_set() else "completed"
            self.is_training = False

        return {
            "ok": True,
            "gamesPlayed": len(results_summary),
            "results": results_summary,
            "gamesLearned": self.games_learned,
            "trainingSteps": self.training_steps,
            "lastLoss": self.last_loss,
            "deviceName": self.device_name,
        }

    def _weights_payload(self) -> Dict[str, Any]:
        """Weights + training_steps (sets the NN/tactical blend) for workers; call under _lock."""
        return {"model_state_dict": _cpu_copy(self.model.state_dict()), "training_steps": self.training_steps}

    def _publish_selfplay_weights(self, path: Path, payload: Optional[Dict[str, Any]] = None) -> bool:
        """
        Write weights for self-play workers: tmp file + atomic replace. On Windows the replace
        fails while a worker has the file open, so retry briefly, then skip (the next publish
        will catch up). Pass a payload snapshotted under _lock to do the disk write without it.
        """
        if payload is None:
            payload = self._weights_payload()
        tmp = path.with_suffix(".pt.tmp")
        torch.save(payload, tmp)
        for _ in range(20):
            try:
                os.replace(tmp, path)
                return True
            except PermissionError:
                time.sleep(0.05)
        return False

    def _load_selfplay_weights(self, path: Path, last_mtime: int) -> int:
        """Worker side: reload weights if `path` changed since last_mtime. Returns the mtime now loaded."""
        try:
            mtime = path.stat().st_mtime_ns
            if mtime == last_mtime:
                return last_mtime
            payload = torch.load(path, map_location=self.device, weights_only=False)
            with self._lock:
                self.model.load_state_dict(payload["model_state_dict"])  # in place: CUDA Graphs stay valid
                self.training_steps = int(payload.get("training_steps", 0))
                self._eval_cache.clear()
            return mtime
        except (OSError, RuntimeError, EOFError, KeyError, pickle.UnpicklingError):
            return last_mtime  # being replaced right now, or partial: keep current weights, retry later

    def run_self_play_multi(
        self,
        workers: int = 4,
        num_games: int = 8,
        simulations: int = 64,
        max_plies: int = 120,
        parallel: int = 4,
        continuous: bool = False,
        publish_every_s: float = 10.0,
    ) -> Dict[str, Any]:
        """
        Multi-process self-play: `workers` spawned processes each run `parallel` games with their
        own copy of the network (one CPU core each; the in-process loop is CPU-bound on one core).
        Finished games come back over a queue and are learned here; every `publish_every_s` the
        trained weights are published to selfplay_weights.pt (workers reload between games) and
        the checkpoint is saved. Stops on stop_self_play(), after num_games when not continuous,
        or when every worker has died. Games still in flight on stop are discarded.
        """
        workers = max(1, min(MAX_SELFPLAY_WORKERS, int(workers)))
        num_games = max(1, min(10_000, int(num_games)))
        simulations = max(16, min(600, int(simulations)))
        parallel = max(1, min(16, int(parallel)))
        max_plies = max(1, int(max_plies))

        self._selfplay_stop.clear()
        self.is_training = True
        tally = {"1-0": 0, "0-1": 0, "1/2-1/2": 0}
        progress: Dict[str, Any] = {
            "status": "starting",
            "continuous": bool(continuous),
            "parallel": parallel,
            "workers": workers,
            "workersAlive": 0,
            "currentGame": 0,
            "totalGames": 0 if continuous else num_games,
            "gamesDone": 0,
            "movesPlayed": 0,
            "results": tally,
            "liveFen": START_FEN,
            "lastMove": None,
            "errors": [],
        }
        self.selfplay_progress = progress

        ctx = mp.get_context("spawn")  # CUDA needs spawn; it is also the only method on Windows
        out_q = ctx.Queue()
        stop_ev = ctx.Event()
        weights_path = self.data_dir / "selfplay_weights.pt"
        procs: List[Any] = []
        results_summary: List[str] = []
        learned_since_save = 0

        def receive(timeout: float) -> None:
            """Take everything waiting on the queue and learn its finished games as one batch."""
            nonlocal learned_since_save
            msgs: List[Dict[str, Any]] = []
            try:
                msgs.append(out_q.get(timeout=timeout))
                while len(msgs) < 512:
                    msgs.append(out_q.get_nowait())
            except queue.Empty:
                pass
            games: List[Tuple[List[Dict[str, Any]], Any]] = []
            for msg in msgs:
                kind = msg.get("type")
                if kind == "game":
                    if not continuous and len(results_summary) + len(games) >= num_games:
                        continue  # quota reached; extra games from other workers are dropped
                    games.append((msg["moves"], msg["result"]))
                elif kind == "live":
                    alive_ids = [i for i, pr in enumerate(procs) if pr.is_alive()]
                    if alive_ids and msg.get("worker") == alive_ids[0]:
                        progress.update(msg["fields"])
                elif kind == "error":
                    progress["errors"] = (progress["errors"] + [f"worker {msg.get('worker')}: {msg.get('error')}"])[-5:]
            if games:
                self.learn_from_games(games)
                for _moves, result in games:
                    results_summary.append(result)
                    tally[result] += 1
                progress["gamesDone"] = len(results_summary)
                learned_since_save += len(games)

        try:
            with self._lock:
                self._publish_selfplay_weights(weights_path)
            cfg = {"parallel": parallel, "simulations": simulations, "max_plies": max_plies}
            for wid in range(workers):
                pr = ctx.Process(
                    target=_selfplay_worker_main,
                    args=(wid, str(self.data_dir), str(weights_path), cfg, out_q, stop_ev),
                    name=f"chess-nn-selfplay-{wid}",
                    daemon=True,
                )
                pr.start()
                procs.append(pr)
            progress["status"] = "running"
            last_publish = time.monotonic()

            while not self._selfplay_stop.is_set():
                if not continuous and len(results_summary) >= num_games:
                    break
                receive(timeout=0.5)
                progress["workersAlive"] = sum(1 for pr in procs if pr.is_alive())
                if progress["workersAlive"] == 0:
                    progress["errors"] = (progress["errors"] + ["all self-play workers exited"])[-5:]
                    break
                if time.monotonic() - last_publish >= publish_every_s:
                    # Snapshot under the lock, write 100+ MB to disk without it (analyze stays responsive)
                    with self._lock:
                        weights = self._weights_payload()
                        ckpt = self._checkpoint_payload() if learned_since_save else None
                    self._publish_selfplay_weights(weights_path, weights)
                    if ckpt is not None:
                        self._write_checkpoint(ckpt)
                        learned_since_save = 0
                    last_publish = time.monotonic()
        finally:
            stop_ev.set()
            # Drain while workers exit: a process that put items on a Queue can't exit until they
            # are read. Completed games that still arrive are learned (when within the quota).
            deadline = time.monotonic() + 30.0
            while any(pr.is_alive() for pr in procs) and time.monotonic() < deadline:
                receive(timeout=0.2)
            for pr in procs:
                if pr.is_alive():
                    pr.terminate()
                pr.join(timeout=5)
            if learned_since_save:
                with self._lock:
                    ckpt = self._checkpoint_payload()
                self._write_checkpoint(ckpt)
            progress["workersAlive"] = 0
            if progress["errors"] and not results_summary:
                progress["status"] = "error"
            else:
                progress["status"] = "stopped" if self._selfplay_stop.is_set() else "completed"
            self.is_training = False

        return {
            "ok": True,
            "gamesPlayed": len(results_summary),
            "results": results_summary,
            "gamesLearned": self.games_learned,
            "trainingSteps": self.training_steps,
            "lastLoss": self.last_loss,
            "deviceName": self.device_name,
        }

    def health_info(self) -> Dict[str, Any]:
        return {
            "ok": True,
            "device": "cuda" if self.cuda_available else "cpu",
            "deviceName": self.device_name,
            "cudaAvailable": self.cuda_available,
            "torchVersion": torch.__version__,
            "paramCount": self.param_count,
            "architecture": self.architecture,
            "precision": self.precision,
            "gamesLearned": self.games_learned,
            "trainingSteps": self.training_steps,
            "modelLoaded": self.model_loaded,
            "lastLoss": self.last_loss,
            "isTraining": self.is_training,
            "dataDir": str(self.data_dir),
            "selfplayProgress": dict(self.selfplay_progress),
            "arena": self.arena,
        }

    def record_arena(self, wins: int, draws: int, losses: int, pass_score: float = 0.55) -> Dict[str, Any]:
        """Store an NN-vs-JS match result (NN's view); passed = enough games and score >= pass_score."""
        wins, draws, losses = max(0, int(wins)), max(0, int(draws)), max(0, int(losses))
        games = wins + draws + losses
        score = (wins + draws / 2) / games if games else 0.0
        with self._lock:
            self.arena = {
                "wins": wins, "draws": draws, "losses": losses, "games": games,
                "score": round(score, 4), "passed": games >= 10 and score >= pass_score,
                "trainingSteps": self.training_steps, "time": int(time.time()),
            }
            ckpt = self._checkpoint_payload()
        self._write_checkpoint(ckpt)
        return dict(self.arena)


def _selfplay_worker_main(
    worker_id: int,
    data_dir: str,
    weights_path: str,
    cfg: Dict[str, Any],
    out_q: Any,
    stop_ev: Any,
) -> None:
    """
    Self-play worker process (spawned by run_self_play_multi). Builds its own inference engine,
    loads the published weights, streams finished games to `out_q` and reloads weights between
    games. Sends throttled live-board updates and reports any crash as an "error" message.
    """
    try:
        # One core per worker: torch's default intra-op pool (= all cores) in every process
        # oversubscribes the CPU and made 6+ workers slower than 4.
        torch.set_num_threads(1)
        engine = NeuralChessEngine(data_dir=Path(data_dir), load_state=False)
        wpath = Path(weights_path)
        mtime = engine._load_selfplay_weights(wpath, -1)
        last_live = 0.0

        def on_live(game: Dict[str, Any]) -> None:
            nonlocal last_live
            now = time.monotonic()
            if now - last_live >= 0.25:
                last_live = now
                out_q.put({"type": "live", "worker": worker_id, "fields": NeuralChessEngine._live_fields(game)})

        for _gid, moves, outcome in engine._selfplay_game_stream(
            cfg["parallel"],
            cfg["simulations"],
            cfg["max_plies"],
            want_more=lambda _started: True,
            stop=stop_ev,
            on_live=on_live,
        ):
            out_q.put({"type": "game", "worker": worker_id, "moves": moves, "result": outcome})
            mtime = engine._load_selfplay_weights(wpath, mtime)
    except Exception:
        out_q.put({"type": "error", "worker": worker_id, "error": traceback.format_exc()[-600:]})
