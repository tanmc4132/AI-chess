import { ChessGame, START_FEN } from './rules.js';
import { ChessAI, formatEval } from './ai.js';
import { getPieceSvg, PIECE_NAMES_VI } from './pieces.js';
import { sound } from './sound.js';
import { ScreenBoardTracker, extractSquareFeatures, autoDetectBoardRoi } from './screen-tracker.js';

const FILES = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h'];
const PROMO_PIECES = ['q', 'r', 'b', 'n'];
const VISION_TEMPLATES_KEY = 'chess_assistant_vision_templates';
const TRACK_POLL_MS = 250;
const OFFSCREEN_MAX_DIM = 960;

const NN_SERVER_URL = 'http://127.0.0.1:8765';
const NN_ANALYZE_TIMEOUT_MS = 2500;
const NN_HEALTH_TIMEOUT_MS = 1800;
const NN_LEARN_TIMEOUT_MS = 10000;
const NN_HEALTH_POLL_IDLE_MS = 8000;
const NN_HEALTH_POLL_TRAINING_MS = 800; // fast enough to watch the live self-play board
const NN_SELFPLAY_PARALLEL = 4; // games per worker process, batched on the GPU together
// Worker processes (one CPU core each). Measured on a 16-thread CPU + RTX 5060: 4 workers ~3.3x the
// moves/s of in-process self-play; 6 adds only ~11% for +1 GB GPU memory; 8 is slower (GPU time-slicing).
const NN_SELFPLAY_WORKERS = 4;

const ARROW_STYLES = [
  { color: '#22c55e', opacity: 0.86, width: 15, headLen: 34, headWidth: 34 }, // #1 Best
  { color: '#38bdf8', opacity: 0.58, width: 12, headLen: 28, headWidth: 28 }, // #2 Candidate
  { color: '#f59e0b', opacity: 0.50, width: 11, headLen: 26, headWidth: 26 }, // #3 Candidate
];

const REASON_MAP = {
  checkmate: 'Chiếu hết',
  stalemate: 'Hòa cờ (Hết nước đi)',
  'fifty-move': 'Hòa cờ (Luật 50 nước)',
  fifty_move: 'Hòa cờ (Luật 50 nước)',
  threefold: 'Hòa cờ (Lặp lại thế cờ 3 lần)',
  threefold_repetition: 'Hòa cờ (Lặp lại thế cờ 3 lần)',
  insufficient: 'Hòa cờ (Không đủ lực lượng chiếu hết)',
  insufficient_material: 'Hòa cờ (Không đủ lực lượng chiếu hết)',
};

const LEVEL_NAMES_VI = {
  easy: 'Dễ',
  medium: 'Trung bình',
  hard: 'Khó',
  master: 'Cao thủ',
};

const desktopAPI = typeof window !== 'undefined' && window.desktopAPI?.isDesktop ? window.desktopAPI : null;
const isDesktopApp = Boolean(desktopAPI);

// Application State
const game = new ChessGame();
const ai = new ChessAI();
const tracker = new ScreenBoardTracker({ flipped: false, stabilityFrames: 3, diffThreshold: 14 });

// Auto-load saved piece templates from localStorage if available
try {
  const savedTemplates = localStorage.getItem(VISION_TEMPLATES_KEY);
  if (savedTemplates) {
    tracker.importTemplates(JSON.parse(savedTemplates));
  }
} catch (err) {
  console.warn('Không thể tải mẫu hiệu chuẩn đã lưu:', err);
}

const offscreenCanvas = document.createElement('canvas');
const offscreenCtx = offscreenCanvas.getContext('2d', { willReadFrequently: true });

const state = {
  mode: isDesktopApp ? 'screen' : 'play', // 'play' | 'assist' | 'screen'
  playerSide: 'w', // 'w' | 'b'
  difficulty: 'medium', // 'easy' | 'medium' | 'hard' | 'master'
  autoHint: true,
  flipped: false,
  alwaysOnTop: false,

  selectedSq: null,
  legalMovesForSelected: [],
  pendingPromotion: null, // { from, to, color }

  isThinking: false,
  thinkingLabel: 'Đang phân tích...',
  requestId: 0,

  evalCp: 0,
  mateIn: null,
  evalBeforeLastMove: null, // { cp, mateIn, moverColor }
  lastMoveQuality: null, // { level, badge, text }

  suggestions: [], // [{ move, evalCp, mateIn, pv, reason }]
  analysisMeta: null, // { depthReached, fromBook, timeMs }
  wdl: null, // { white, draw, black } probabilities from the NN server, null for the JS engine
  hoveredSuggestionIdx: -1,

  // Drag state
  drag: null,

  // PyTorch CUDA Neural Network Backend state
  nn: {
    selectedEngine: 'nn-cuda', // 'nn-cuda' | 'js-cpu'
    online: false,
    device: null, // 'cuda' | 'cpu' | null
    deviceName: '',
    cudaAvailable: false,
    torchVersion: '',
    paramCount: null,
    architecture: '',
    precision: '',
    lastNps: null,
    gamesLearned: 0,
    trainingSteps: 0,
    modelLoaded: false,
    lastLoss: null,
    isTraining: false,
    selfplayProgress: null,
    arena: null, // last NN-vs-JS result from /health; gates NN suggestions
    healthTimer: null,
    learningInFlight: false,
    selfplayStarting: false,
    liveBoardKey: null,
    autoLearnedGameKey: null,
  },

  // Screen Tracker state
  screen: {
    stream: null,
    sharing: false,
    tracking: false,
    hasReference: false,
    sourcePickerOpen: false,
    selectingSource: false,
    rafId: null,
    pollTimer: null,
    roi: null, // Normalized { x, y, w, h } in [0..1]
    videoWidth: 0,
    videoHeight: 0,
    drawRect: { x: 0, y: 0, width: 0, height: 0 }, // In CSS pixels of preview canvas
    roiDrag: null,
    statusKind: 'idle', // 'idle' | 'ready' | 'tracking' | 'matched' | 'warn' | 'error'
    statusText: 'Chưa chia sẻ màn hình',
    lastFps: 0,
    lastPollTs: 0,
    lastMatchedUntil: 0,
    consecutiveMismatchCount: 0,
  },
};

// DOM Elements
const els = {
  modePlayBtn: document.getElementById('mode-play-btn'),
  modeAssistBtn: document.getElementById('mode-assist-btn'),
  modeScreenBtn: document.getElementById('mode-screen-btn'),
  playControls: document.getElementById('play-controls'),
  assistControls: document.getElementById('assist-controls'),
  screenControls: document.getElementById('screen-controls'),

  screenVideo: document.getElementById('screen-video'),
  screenStatusBadge: document.getElementById('screen-status-badge'),
  screenStatusDot: document.getElementById('screen-status-dot'),
  screenStatusText: document.getElementById('screen-status-text'),
  screenCalibBadge: document.getElementById('screen-calib-badge'),
  btnScreenShare: document.getElementById('btn-screen-share'),
  btnScreenStop: document.getElementById('btn-screen-stop'),
  screenPreviewWrap: document.getElementById('screen-preview-wrap'),
  screenPreviewCanvas: document.getElementById('screen-preview-canvas'),
  screenPreviewPlaceholder: document.getElementById('screen-preview-placeholder'),
  btnScreenAutodetect: document.getElementById('btn-screen-autodetect'),
  screenOrientationSelector: document.getElementById('screen-orientation-selector'),
  btnScreenToggleTrack: document.getElementById('btn-screen-toggle-track'),
  btnScreenCalibrate: document.getElementById('btn-screen-calibrate'),
  btnScreenSyncRef: document.getElementById('btn-screen-sync-ref'),
  btnScreenRecognize: document.getElementById('btn-screen-recognize'),

  sideSelector: document.getElementById('side-selector'),
  difficultySelector: document.getElementById('difficulty-selector'),
  btnHint: document.getElementById('btn-hint'),
  autoHintToggle: document.getElementById('auto-hint-toggle'),
  btnAnalyzeNow: document.getElementById('btn-analyze-now'),

  btnUndo: document.getElementById('btn-undo'),
  btnRedo: document.getElementById('btn-redo'),
  btnNewGame: document.getElementById('btn-new-game'),
  btnFlip: document.getElementById('btn-flip'),
  btnFlipHeader: document.getElementById('btn-flip-header'),
  btnAlwaysOnTop: document.getElementById('btn-always-on-top'),
  alwaysOnTopLabel: document.getElementById('always-on-top-label'),
  btnSound: document.getElementById('btn-sound'),
  soundIcon: document.getElementById('sound-icon'),
  soundLabel: document.getElementById('sound-label'),

  sourcePickerModal: document.getElementById('source-picker-modal'),
  sourcePickerBackdrop: document.getElementById('source-picker-backdrop'),
  btnSourceRefresh: document.getElementById('btn-source-refresh'),
  btnSourceClose: document.getElementById('btn-source-close'),
  sourcePickerLoading: document.getElementById('source-picker-loading'),
  sourcePickerError: document.getElementById('source-picker-error'),
  sourcePickerEmpty: document.getElementById('source-picker-empty'),
  sourceScreensSection: document.getElementById('source-screens-section'),
  sourceScreensGrid: document.getElementById('source-screens-grid'),
  sourceWindowsSection: document.getElementById('source-windows-section'),
  sourceWindowsGrid: document.getElementById('source-windows-grid'),

  boardWrapper: document.getElementById('board-wrapper'),
  board: document.getElementById('board'),
  arrowOverlay: document.getElementById('arrow-overlay'),

  promotionModal: document.getElementById('promotion-modal'),
  promotionChoices: document.getElementById('promotion-choices'),
  promotionCancel: document.getElementById('promotion-cancel'),

  evalBar: document.getElementById('eval-bar'),
  evalFillWhite: document.getElementById('eval-fill-white'),
  evalLabelTop: document.getElementById('eval-label-top'),
  evalLabelBottom: document.getElementById('eval-label-bottom'),

  topSideDot: document.getElementById('top-side-dot'),
  topPlayerName: document.getElementById('top-player-name'),
  topTurnPill: document.getElementById('top-turn-pill'),
  topCaptured: document.getElementById('top-captured'),
  topMaterialDiff: document.getElementById('top-material-diff'),

  bottomSideDot: document.getElementById('bottom-side-dot'),
  bottomPlayerName: document.getElementById('bottom-player-name'),
  bottomTurnPill: document.getElementById('bottom-turn-pill'),
  bottomCaptured: document.getElementById('bottom-captured'),
  bottomMaterialDiff: document.getElementById('bottom-material-diff'),

  statusBanner: document.getElementById('status-banner'),
  statusText: document.getElementById('status-text'),
  thinkingBadge: document.getElementById('thinking-badge'),
  thinkingText: document.getElementById('thinking-text'),

  analysisEvalBadge: document.getElementById('analysis-eval-badge'),
  analysisDepthBadge: document.getElementById('analysis-depth-badge'),
  wdlRow: document.getElementById('wdl-row'),
  wdlSegWhite: document.getElementById('wdl-seg-white'),
  wdlSegDraw: document.getElementById('wdl-seg-draw'),
  wdlSegBlack: document.getElementById('wdl-seg-black'),
  wdlText: document.getElementById('wdl-text'),
  moveQualityBanner: document.getElementById('move-quality-banner'),
  qualityBadge: document.getElementById('quality-badge'),
  qualityText: document.getElementById('quality-text'),
  suggestionsList: document.getElementById('suggestions-list'),

  selectAiEngine: document.getElementById('select-ai-engine'),
  nnStatusBadge: document.getElementById('nn-status-badge'),
  nnStatsText: document.getElementById('nn-stats-text'),
  btnNnSelfplay: document.getElementById('btn-nn-selfplay'),
  nnLive: document.getElementById('nn-live'),
  nnLiveBoard: document.getElementById('nn-live-board'),
  nnLiveCaption: document.getElementById('nn-live-caption'),
  btnNnLearnGame: document.getElementById('btn-nn-learn-game'),

  moveCountBadge: document.getElementById('move-count-badge'),
  historyScroll: document.getElementById('history-scroll'),
  moveHistory: document.getElementById('move-history'),

  fenInput: document.getElementById('fen-input'),
  btnLoadFen: document.getElementById('btn-load-fen'),
  btnCopyFen: document.getElementById('btn-copy-fen'),
  btnCopyPgn: document.getElementById('btn-copy-pgn'),
  fenError: document.getElementById('fen-error'),

  toast: document.getElementById('toast'),
};

let toastTimer = null;

function showToast(message) {
  if (!els.toast) return;
  els.toast.textContent = message;
  els.toast.classList.remove('hidden');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    els.toast.classList.add('hidden');
  }, 2400);
}

function escapeHtml(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function coordsToSq(row, col) {
  return FILES[col] + String(8 - row);
}

function sqToVisualCenter(sq) {
  const file = sq.charCodeAt(0) - 97;
  const rank = parseInt(sq[1], 10) - 1;
  const col = state.flipped ? 7 - file : file;
  const row = state.flipped ? rank : 7 - rank;
  return { x: col * 100 + 50, y: row * 100 + 50 };
}

function canUserInteractWithColor(color) {
  const status = game.getStatus();
  if (status.isOver) return false;
  if (state.pendingPromotion) return false;
  if (color !== status.turn) return false;
  if (state.mode === 'play') {
    if (state.isThinking) return false;
    return color === state.playerSide;
  }
  return true;
}

function cancelAsyncWork() {
  state.requestId += 1;
  state.isThinking = false;
  renderThinking();
}

function clearSelection() {
  state.selectedSq = null;
  state.legalMovesForSelected = [];
}

function clearSuggestions() {
  state.suggestions = [];
  state.analysisMeta = null;
  state.wdl = null;
  state.hoveredSuggestionIdx = -1;
}

// ============================================================
// Rendering
// ============================================================

function renderAll() {
  renderBoard();
  renderArrows();
  renderPlayerBars();
  renderStatus();
  renderEvalBar();
  renderSuggestions();
  renderMoveQuality();
  renderHistory();
  renderControls();
  renderScreenControls();
  renderNnPanel();
  syncFenInput();
  renderSoundButton();
  renderAlwaysOnTopButton();
}

function renderBoard() {
  const boardData = game.getBoard();
  const status = game.getStatus();
  const history = game.getHistory();
  const lastMove = history.length > 0 ? history[history.length - 1] : null;
  const kingInCheckSq = status.inCheck ? game.getKingSquare(status.turn) : null;

  const legalTargetMap = new Map();
  for (const m of state.legalMovesForSelected) {
    if (!legalTargetMap.has(m.to)) {
      legalTargetMap.set(m.to, m);
    }
  }

  const fragment = document.createDocumentFragment();

  for (let visRow = 0; visRow < 8; visRow++) {
    for (let visCol = 0; visCol < 8; visCol++) {
      const boardRow = state.flipped ? 7 - visRow : visRow;
      const boardCol = state.flipped ? 7 - visCol : visCol;
      const sq = coordsToSq(boardRow, boardCol);
      const isLight = (boardRow + boardCol) % 2 === 0;

      const sqEl = document.createElement('div');
      sqEl.className = `square ${isLight ? 'light' : 'dark'}`;
      sqEl.dataset.sq = sq;
      sqEl.setAttribute('role', 'gridcell');
      sqEl.setAttribute('aria-label', sq);

      if (lastMove) {
        if (lastMove.from === sq) sqEl.classList.add('last-from');
        if (lastMove.to === sq) sqEl.classList.add('last-to');
      }
      if (state.selectedSq === sq) {
        sqEl.classList.add('selected');
      }
      if (kingInCheckSq === sq) {
        sqEl.classList.add('in-check');
      }

      // Rank coordinate on left-most visual column
      if (visCol === 0) {
        const rankEl = document.createElement('span');
        rankEl.className = 'coord-rank';
        rankEl.textContent = String(8 - boardRow);
        sqEl.appendChild(rankEl);
      }
      // File coordinate on bottom-most visual row
      if (visRow === 7) {
        const fileEl = document.createElement('span');
        fileEl.className = 'coord-file';
        fileEl.textContent = FILES[boardCol];
        sqEl.appendChild(fileEl);
      }

      // Piece
      const piece = boardData[boardRow]?.[boardCol];
      if (piece) {
        const pieceEl = document.createElement('div');
        pieceEl.className = 'piece';
        pieceEl.dataset.sq = sq;
        pieceEl.dataset.color = piece.color;
        pieceEl.dataset.type = piece.type;
        pieceEl.innerHTML = getPieceSvg(piece.color, piece.type);
        sqEl.appendChild(pieceEl);
      }

      // Legal move indicator
      const legalMove = legalTargetMap.get(sq);
      if (legalMove) {
        const isCapture = Boolean(legalMove.captured) || Boolean(piece) || String(legalMove.flags || '').includes('e');
        const indicator = document.createElement('span');
        indicator.className = isCapture ? 'legal-ring' : 'legal-dot';
        sqEl.appendChild(indicator);
      }

      fragment.appendChild(sqEl);
    }
  }

  els.board.innerHTML = '';
  els.board.appendChild(fragment);
}

function buildArrowPath(fromSq, toSq, style) {
  const start = sqToVisualCenter(fromSq);
  const end = sqToVisualCenter(toSq);
  const dx = end.x - start.x;
  const dy = end.y - start.y;
  const dist = Math.hypot(dx, dy);
  if (dist < 1) return '';

  const ux = dx / dist;
  const uy = dy / dist;
  const px = -uy;
  const py = ux;

  // Shorten slightly at start & end so arrow sits cleanly inside squares
  const startOffset = 18;
  const endOffset = 10;
  const sx = start.x + ux * startOffset;
  const sy = start.y + uy * startOffset;
  const ex = end.x - ux * endOffset;
  const ey = end.y - uy * endOffset;

  const headLen = Math.min(style.headLen, dist * 0.45);
  const bx = ex - ux * headLen;
  const by = ey - uy * headLen;

  const halfW = style.width / 2;
  const halfHead = style.headWidth / 2;

  const p1x = sx + px * halfW;
  const p1y = sy + py * halfW;
  const p2x = bx + px * halfW;
  const p2y = by + py * halfW;
  const p3x = bx + px * halfHead;
  const p3y = by + py * halfHead;
  const p5x = bx - px * halfHead;
  const p5y = by - py * halfHead;
  const p6x = bx - px * halfW;
  const p6y = by - py * halfW;
  const p7x = sx - px * halfW;
  const p7y = sy - py * halfW;

  return `M ${p1x.toFixed(1)} ${p1y.toFixed(1)} L ${p2x.toFixed(1)} ${p2y.toFixed(1)} L ${p3x.toFixed(1)} ${p3y.toFixed(1)} L ${ex.toFixed(1)} ${ey.toFixed(1)} L ${p5x.toFixed(1)} ${p5y.toFixed(1)} L ${p6x.toFixed(1)} ${p6y.toFixed(1)} L ${p7x.toFixed(1)} ${p7y.toFixed(1)} Z`;
}

function renderArrows() {
  if (!state.suggestions || state.suggestions.length === 0) {
    els.arrowOverlay.innerHTML = '';
    return;
  }

  // Draw rank 3 -> 2 -> 1 so best move (#1) is always on top
  const items = state.suggestions.slice(0, 3);
  const parts = [];
  for (let i = items.length - 1; i >= 0; i--) {
    const item = items[i];
    if (!item?.move?.from || !item?.move?.to) continue;
    const style = ARROW_STYLES[i] || ARROW_STYLES[2];
    const d = buildArrowPath(item.move.from, item.move.to, style);
    if (!d) continue;

    let extraClass = '';
    if (state.hoveredSuggestionIdx >= 0) {
      extraClass = state.hoveredSuggestionIdx === i ? ' highlighted' : ' dimmed';
    }
    parts.push(
      `<path class="hint-arrow${extraClass}" data-rank="${i}" d="${d}" fill="${style.color}" fill-opacity="${style.opacity}" stroke="#0f172a" stroke-opacity="0.35" stroke-width="1.5" stroke-linejoin="round" />`
    );
  }

  els.arrowOverlay.innerHTML = parts.join('');
}

function renderPlayerBars() {
  const status = game.getStatus();
  const captured = game.getCapturedPieces();
  const topColor = state.flipped ? 'w' : 'b';
  const bottomColor = state.flipped ? 'b' : 'w';

  const getLabel = (color) => {
    const colorName = color === 'w' ? 'Trắng' : 'Đen';
    if (state.mode === 'assist') return colorName;
    if (state.mode === 'screen') return `${colorName} (Màn hình)`;
    if (color === state.playerSide) return `${colorName} (Bạn)`;
    return `${colorName} (AI · ${LEVEL_NAMES_VI[state.difficulty] || state.difficulty})`;
  };

  // Top bar
  els.topSideDot.className = `side-dot ${topColor === 'w' ? 'side-white' : 'side-black'}`;
  els.topPlayerName.textContent = getLabel(topColor);
  els.topTurnPill.classList.toggle('hidden', status.isOver || status.turn !== topColor);

  // Bottom bar
  els.bottomSideDot.className = `side-dot ${bottomColor === 'w' ? 'side-white' : 'side-black'}`;
  els.bottomPlayerName.textContent = getLabel(bottomColor);
  els.bottomTurnPill.classList.toggle('hidden', status.isOver || status.turn !== bottomColor);

  // Captured pieces: captured.w = black pieces captured by White; captured.b = white pieces captured by Black
  const renderCapturedInto = (container, list, capturedPieceColor) => {
    container.innerHTML = (list || [])
      .map((pType) => `<span class="captured-piece-icon">${getPieceSvg(capturedPieceColor, pType)}</span>`)
      .join('');
  };

  renderCapturedInto(els.topCaptured, captured[topColor], topColor === 'w' ? 'b' : 'w');
  renderCapturedInto(els.bottomCaptured, captured[bottomColor], bottomColor === 'w' ? 'b' : 'w');

  // Material diff: positive means White is ahead
  const diff = captured.materialDiff || 0;
  const topAdv = topColor === 'w' ? diff : -diff;
  const bottomAdv = bottomColor === 'w' ? diff : -diff;

  if (topAdv > 0) {
    els.topMaterialDiff.textContent = `+${topAdv}`;
    els.topMaterialDiff.classList.remove('hidden');
  } else {
    els.topMaterialDiff.classList.add('hidden');
  }

  if (bottomAdv > 0) {
    els.bottomMaterialDiff.textContent = `+${bottomAdv}`;
    els.bottomMaterialDiff.classList.remove('hidden');
  } else {
    els.bottomMaterialDiff.classList.add('hidden');
  }
}

function renderStatus() {
  const status = game.getStatus();
  els.statusBanner.classList.remove('is-check', 'is-over');

  if (status.isOver) {
    els.statusBanner.classList.add('is-over');
    const reasonVi = REASON_MAP[status.reason] || status.reason || 'Kết thúc ván cờ';
    if (status.result === '1-0') {
      els.statusText.textContent = `Trắng thắng (1-0) · ${reasonVi}`;
    } else if (status.result === '0-1') {
      els.statusText.textContent = `Đen thắng (0-1) · ${reasonVi}`;
    } else {
      els.statusText.textContent = `Hòa cờ (½-½) · ${reasonVi}`;
    }
  } else {
    const turnName = status.turn === 'w' ? 'Trắng' : 'Đen';
    if (status.inCheck) {
      els.statusBanner.classList.add('is-check');
      els.statusText.textContent = `Chiếu tướng! Lượt ${turnName} đi`;
    } else {
      els.statusText.textContent = `Lượt ${turnName} đi`;
    }
  }

  renderThinking();
}

function renderThinking() {
  els.thinkingBadge.classList.toggle('hidden', !state.isThinking);
  els.thinkingText.textContent = state.thinkingLabel;
}

function computeWhiteEvalPercent(evalCp, mateIn) {
  const status = game.getStatus();
  if (status.isOver) {
    if (status.result === '1-0') return 100;
    if (status.result === '0-1') return 0;
    return 50;
  }
  if (mateIn !== null && mateIn !== undefined) {
    return mateIn > 0 ? 98 : 2;
  }
  const cp = Number.isFinite(evalCp) ? evalCp : 0;
  const pct = 50 + 46 * Math.tanh(cp / 450);
  return Math.max(4, Math.min(96, pct));
}

function renderEvalBar() {
  const status = game.getStatus();
  const whitePct = computeWhiteEvalPercent(state.evalCp, state.mateIn);
  els.evalBar.classList.toggle('flipped', state.flipped);
  els.evalFillWhite.style.height = `${whitePct.toFixed(1)}%`;

  let labelText = formatEval(state.evalCp, state.mateIn);
  if (status.isOver) {
    if (status.result === '1-0') labelText = '1-0';
    else if (status.result === '0-1') labelText = '0-1';
    else labelText = '½-½';
  }

  const whiteAhead = whitePct >= 50;
  // When not flipped: White is bottom, Black is top.
  // When flipped: White is top, Black is bottom.
  const labelOnBottom = (!state.flipped && whiteAhead) || (state.flipped && !whiteAhead);
  els.evalLabelBottom.textContent = labelOnBottom ? labelText : '';
  els.evalLabelTop.textContent = labelOnBottom ? '' : labelText;

  // Analysis panel eval badge
  els.analysisEvalBadge.textContent = labelText;
  els.analysisEvalBadge.classList.remove('adv-white', 'adv-black');
  if (whitePct > 54) {
    els.analysisEvalBadge.classList.add('adv-white');
  } else if (whitePct < 46) {
    els.analysisEvalBadge.classList.add('adv-black');
  }

  renderWdl();

  if (state.analysisMeta) {
    els.analysisDepthBadge.classList.remove('hidden');
    if (state.analysisMeta.fromBook) {
      els.analysisDepthBadge.textContent = 'Khai cuộc chuẩn';
    } else if (state.analysisMeta.engine && state.analysisMeta.engine !== 'js-cpu') {
      const depthVal = state.analysisMeta.depthReached;
      const npsVal = state.analysisMeta.nps;
      const prefix = state.nn.cudaAvailable || state.nn.device === 'cuda' ? 'GPU NN' : 'PyTorch NN';
      const parts = [prefix];
      if (depthVal) parts.push(`Độ sâu ${depthVal}`);
      if (Number.isFinite(npsVal) && npsVal > 0) parts.push(`${npsVal} nps`);
      els.analysisDepthBadge.textContent = parts.join(' · ');
    } else {
      els.analysisDepthBadge.textContent = `Độ sâu ${state.analysisMeta.depthReached || '?'}`;
    }
  } else {
    els.analysisDepthBadge.classList.add('hidden');
  }
}

function renderWdl() {
  if (!els.wdlRow) return;
  const wdl = state.wdl;
  els.wdlRow.classList.toggle('hidden', !wdl);
  if (!wdl) return;

  // Rounded percentages that still add up to 100 (draw absorbs the rounding)
  const w = Math.round(wdl.white * 100);
  const b = Math.round(wdl.black * 100);
  const d = Math.max(0, 100 - w - b);
  els.wdlSegWhite.style.width = `${w}%`;
  els.wdlSegDraw.style.width = `${d}%`;
  els.wdlSegBlack.style.width = `${b}%`;
  const text = `Trắng thắng ${w}% · Hòa ${d}% · Đen thắng ${b}%`;
  els.wdlText.textContent = text;
  els.wdlRow.setAttribute('aria-label', `Xác suất kết quả: ${text}`);
}

function formatPvLine(pv) {
  if (!pv) return '';
  if (typeof pv === 'string') return pv;
  if (Array.isArray(pv)) {
    return pv
      .slice(0, 6)
      .map((item) => (typeof item === 'string' ? item : item?.san || `${item?.from || ''}${item?.to || ''}`))
      .filter(Boolean)
      .join(' ');
  }
  return '';
}

function renderSuggestions() {
  const status = game.getStatus();
  if (status.isOver) {
    els.suggestionsList.innerHTML = `<div class="empty-state">Ván cờ đã kết thúc. Nhấn <strong>Ván mới</strong> để chơi tiếp.</div>`;
    return;
  }

  if (!state.suggestions || state.suggestions.length === 0) {
    if (state.mode === 'play') {
      els.suggestionsList.innerHTML = `<div class="empty-state">Nhấn <strong>Gợi ý nước đi</strong> để AI phân tích 3 phương án tốt nhất.</div>`;
    } else if (state.mode === 'screen') {
      els.suggestionsList.innerHTML = `<div class="empty-state">Chia sẻ màn hình và nhấn <strong>Bắt đầu theo dõi</strong> để tự động phân tích nước đi tốt nhất.</div>`;
    } else {
      els.suggestionsList.innerHTML = `<div class="empty-state">Nhấn <strong>Phân tích ngay</strong> hoặc bật <strong>Tự động gợi ý</strong> để xem đề xuất.</div>`;
    }
    return;
  }

  const cardsHtml = state.suggestions
    .slice(0, 3)
    .map((item, idx) => {
      const rank = idx + 1;
      const mv = item.move || {};
      const san = mv.san || `${mv.from || ''}-${mv.to || ''}`;
      const uci = mv.from && mv.to ? `${mv.from}→${mv.to}${mv.promotion ? '=' + mv.promotion.toUpperCase() : ''}` : '';
      const scoreStr = formatEval(item.evalCp, item.mateIn);
      const pvStr = formatPvLine(item.pv);
      const reason = item.reason || 'Cải thiện vị trí quân';

      return `
        <div class="suggestion-card rank-${rank}" data-idx="${idx}" role="button" tabindex="0" title="Nhấn để đi nước ${escapeHtml(san)}">
          <div class="suggestion-top">
            <div class="suggestion-move-group">
              <span class="rank-pill">#${rank}</span>
              <span class="suggestion-san">${escapeHtml(san)}</span>
              <span class="suggestion-uci">${escapeHtml(uci)}</span>
            </div>
            <span class="suggestion-eval">${escapeHtml(scoreStr)}</span>
          </div>
          <div class="suggestion-reason">${escapeHtml(reason)}</div>
          ${pvStr ? `<div class="suggestion-pv">Biến: ${escapeHtml(pvStr)}</div>` : ''}
        </div>
      `;
    })
    .join('');

  els.suggestionsList.innerHTML = cardsHtml;
}

function renderMoveQuality() {
  const q = state.lastMoveQuality;
  if (!q) {
    els.moveQualityBanner.classList.add('hidden');
    return;
  }
  els.moveQualityBanner.className = `move-quality-banner quality-${q.level}`;
  els.qualityBadge.textContent = q.badge;
  els.qualityText.textContent = q.text;
}

function renderHistory() {
  const history = game.getHistory();
  els.moveCountBadge.textContent = `${history.length} nước`;

  if (history.length === 0) {
    els.moveHistory.innerHTML = `<div class="empty-state">Chưa có nước đi nào.</div>`;
    return;
  }

  // Group into fullmove rows; handle starting from Black's turn via FEN
  const rows = [];
  let i = 0;
  let moveNum = 1;

  if (history[0].color === 'b') {
    rows.push({
      num: moveNum++,
      white: '...',
      black: history[0].san,
      whiteLatest: false,
      blackLatest: history.length === 1,
    });
    i = 1;
  }

  while (i < history.length) {
    const wMove = history[i];
    const bMove = history[i + 1];
    rows.push({
      num: moveNum++,
      white: wMove ? wMove.san : '',
      black: bMove ? bMove.san : '',
      whiteLatest: i === history.length - 1,
      blackLatest: i + 1 === history.length - 1,
    });
    i += 2;
  }

  els.moveHistory.innerHTML = rows
    .map(
      (r) => `
      <div class="history-row">
        <span class="history-num">${r.num}.</span>
        <span class="history-move${r.whiteLatest ? ' latest' : ''}">${escapeHtml(r.white)}</span>
        <span class="history-move${r.blackLatest ? ' latest' : ''}">${escapeHtml(r.black)}</span>
      </div>
    `
    )
    .join('');

  els.historyScroll.scrollTop = els.historyScroll.scrollHeight;
}

function renderControls() {
  els.modePlayBtn.classList.toggle('active', state.mode === 'play');
  els.modePlayBtn.setAttribute('aria-selected', String(state.mode === 'play'));
  els.modeAssistBtn.classList.toggle('active', state.mode === 'assist');
  els.modeAssistBtn.setAttribute('aria-selected', String(state.mode === 'assist'));
  els.modeScreenBtn.classList.toggle('active', state.mode === 'screen');
  els.modeScreenBtn.setAttribute('aria-selected', String(state.mode === 'screen'));

  els.playControls.classList.toggle('hidden', state.mode !== 'play');
  els.assistControls.classList.toggle('hidden', state.mode !== 'assist');
  els.screenControls.classList.toggle('hidden', state.mode !== 'screen');

  for (const btn of els.sideSelector.querySelectorAll('.seg-btn')) {
    btn.classList.toggle('active', btn.dataset.side === state.playerSide);
  }
  for (const btn of els.difficultySelector.querySelectorAll('.seg-btn')) {
    btn.classList.toggle('active', btn.dataset.level === state.difficulty);
  }

  els.autoHintToggle.checked = state.autoHint;
  els.btnUndo.disabled = !game.canUndo();
  els.btnRedo.disabled = !game.canRedo();

  const status = game.getStatus();
  els.btnHint.disabled = status.isOver || state.isThinking;
  els.btnAnalyzeNow.disabled = status.isOver || state.isThinking;
}

function syncFenInput() {
  if (document.activeElement !== els.fenInput) {
    els.fenInput.value = game.toFen();
  }
}

function renderSoundButton() {
  const muted = sound.isMuted();
  els.btnSound.classList.toggle('muted', muted);
  els.soundIcon.textContent = muted ? '🔇' : '🔊';
  els.soundLabel.textContent = muted ? 'Đã tắt' : 'Âm thanh';
}

function renderAlwaysOnTopButton() {
  if (!els.btnAlwaysOnTop) return;
  if (!isDesktopApp) {
    els.btnAlwaysOnTop.classList.add('hidden');
    return;
  }
  els.btnAlwaysOnTop.classList.remove('hidden');
  els.btnAlwaysOnTop.classList.toggle('active', state.alwaysOnTop);
  els.btnAlwaysOnTop.setAttribute('aria-pressed', String(state.alwaysOnTop));
  if (els.alwaysOnTopLabel) {
    els.alwaysOnTopLabel.textContent = state.alwaysOnTop ? 'Đã ghim' : 'Ghim cửa sổ';
  }
}

// ============================================================
// Promotion Modal
// ============================================================

function openPromotionModal(from, to, color) {
  state.pendingPromotion = { from, to, color };
  els.promotionChoices.innerHTML = PROMO_PIECES.map(
    (p) => `
      <button type="button" class="promo-btn" data-promo="${p}" aria-label="Phong ${PIECE_NAMES_VI[p]}">
        ${getPieceSvg(color, p)}
        <span>${PIECE_NAMES_VI[p]}</span>
      </button>
    `
  ).join('');
  els.promotionModal.classList.remove('hidden');
}

function closePromotionModal() {
  state.pendingPromotion = null;
  els.promotionModal.classList.add('hidden');
}

// ============================================================
// PyTorch CUDA Neural Network Server Integration
// ============================================================

async function fetchJsonWithTimeout(url, options = {}, timeoutMs = 2500) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const resp = await fetch(url, {
      ...options,
      signal: controller.signal,
      headers: {
        'Content-Type': 'application/json',
        ...(options.headers || {}),
      },
    });
    if (!resp.ok) {
      throw new Error(`HTTP ${resp.status}`);
    }
    return await resp.json();
  } finally {
    clearTimeout(timer);
  }
}

function formatSelfplayProgress(progress) {
  if (!progress) return '';
  if (typeof progress === 'string') return progress;
  if (typeof progress === 'object') {
    if (Number.isFinite(progress.gamesDone)) {
      const r = progress.results || {};
      const total = progress.totalGames > 0 ? `/${progress.totalGames}` : '';
      const workers = progress.workers > 1 ? `${progress.workers} tiến trình × ` : '';
      const head = progress.status === 'starting' ? 'Đang khởi động tiến trình... ' : '';
      return `${head}${progress.gamesDone}${total} ván xong, ${workers}${progress.parallel || 1} ván song song • Trắng thắng ${r['1-0'] ?? 0} • Hòa ${r['1/2-1/2'] ?? 0} • Đen thắng ${r['0-1'] ?? 0}`;
    }
    const done =
      progress.currentGame ??
      progress.completedGames ??
      progress.gamesDone ??
      progress.done ??
      progress.current;
    const total = progress.totalGames ?? progress.gamesTotal ?? progress.total;
    if (Number.isFinite(done) && Number.isFinite(total) && total > 0) {
      return `${done}/${total} ván`;
    }
    if (typeof progress.status === 'string' && progress.status) {
      return progress.status;
    }
  }
  return '';
}

function formatParamCount(paramCount) {
  if (!Number.isFinite(paramCount) || paramCount <= 0) return '';
  if (paramCount >= 1_000_000) return `${(paramCount / 1_000_000).toFixed(1)}M params`;
  if (paramCount >= 1_000) return `${(paramCount / 1_000).toFixed(0)}K params`;
  return `${paramCount} params`;
}

function renderNnPanel() {
  const nn = state.nn;
  if (els.selectAiEngine && els.selectAiEngine.value !== nn.selectedEngine) {
    els.selectAiEngine.value = nn.selectedEngine;
  }

  if (els.nnStatusBadge) {
    if (nn.online && (nn.device === 'cuda' || nn.cudaAvailable)) {
      els.nnStatusBadge.className = 'nn-status-badge nn-cuda';
      els.nnStatusBadge.textContent = `🟢 CUDA GPU: ${nn.deviceName || 'CUDA'}`;
    } else if (nn.online) {
      els.nnStatusBadge.className = 'nn-status-badge nn-cpu';
      els.nnStatusBadge.textContent = `🟡 PyTorch CPU: ${nn.deviceName || 'CPU'}`;
    } else {
      els.nnStatusBadge.className = 'nn-status-badge nn-offline';
      els.nnStatusBadge.textContent = '⚪ JS CPU (Server NN chưa bật)';
    }
  }

  if (els.nnStatsText) {
    const gamesCount = Number.isFinite(nn.gamesLearned) ? nn.gamesLearned : 0;
    const stepsCount = Number.isFinite(nn.trainingSteps) ? nn.trainingSteps : 0;
    const lossStr = Number.isFinite(nn.lastLoss) ? nn.lastLoss.toFixed(4) : '--';
    const statParts = [];
    const paramStr = formatParamCount(nn.paramCount);
    if (paramStr) statParts.push(paramStr);
    if (nn.architecture) statParts.push(nn.architecture);
    statParts.push(`Đã học: ${gamesCount} ván`);
    statParts.push(`Bước: ${stepsCount}`);
    statParts.push(`Loss: ${lossStr}`);
    if (nn.online) {
      const a = nn.arena;
      const score = a ? `${a.wins}T-${a.draws}H-${a.losses}B (${Math.round(a.score * 100)}%)` : 'chưa đấu';
      statParts.push(
        a?.passed ? `Đấu thử vs JS: ${score} ✓` : `Đấu thử vs JS: ${score} — chưa đủ mạnh, đang gợi ý bằng JS`
      );
    }
    if (Number.isFinite(nn.lastNps) && nn.lastNps > 0) {
      statParts.push(`${nn.lastNps} nps`);
    }
    if (nn.isTraining) {
      const prog = formatSelfplayProgress(nn.selfplayProgress);
      statParts.push(prog ? `Đang tự học (${prog})` : 'Đang tự học...');
    }
    els.nnStatsText.textContent = statParts.join(' • ');
  }

  if (els.btnNnSelfplay) {
    els.btnNnSelfplay.disabled = !nn.online || nn.selfplayStarting;
    els.btnNnSelfplay.textContent = nn.isTraining ? '⏹ Dừng tự học' : '⚡ Tự học liên tục (GPU)';
  }

  renderNnLiveBoard();

  if (els.btnNnLearnGame) {
    const hasMoves = game.getHistory().length > 0;
    els.btnNnLearnGame.disabled = !nn.online || nn.learningInFlight || !hasMoves;
    els.btnNnLearnGame.textContent = nn.learningInFlight ? '⏳ Đang học...' : '🧠 Học ván này';
  }
}

// Read-only mini board showing one of the running self-play games (FEN from /health).
function renderNnLiveBoard() {
  if (!els.nnLive || !els.nnLiveBoard) return;
  const prog = state.nn.selfplayProgress;
  const fen = state.nn.online && state.nn.isTraining && prog && typeof prog.liveFen === 'string' ? prog.liveFen : '';
  els.nnLive.hidden = !fen;
  if (!fen) {
    state.nn.liveBoardKey = null;
    return;
  }

  const last = prog.lastMove || {};
  if (els.nnLiveCaption) {
    els.nnLiveCaption.textContent =
      `Ván #${prog.currentGame} • nước ${prog.movesPlayed}` + (last.from ? ` • ${last.from}→${last.to}` : '');
  }

  const key = `${fen}|${last.from}|${last.to}`;
  if (key === state.nn.liveBoardKey) return;
  state.nn.liveBoardKey = key;

  // FEN order: index 0 = a8
  const sqIdx = (sq) =>
    typeof sq === 'string' && sq.length === 2 ? (56 - sq.charCodeAt(1)) * 8 + (sq.charCodeAt(0) - 97) : -1;
  const fromIdx = sqIdx(last.from);
  const toIdx = sqIdx(last.to);
  const cells = [];
  for (const ch of fen.split(' ')[0].replace(/\//g, '')) {
    if (/\d/.test(ch)) {
      for (let k = 0; k < Number(ch); k++) cells.push('');
    } else {
      cells.push(getPieceSvg(ch === ch.toUpperCase() ? 'w' : 'b', ch));
    }
  }
  els.nnLiveBoard.innerHTML = cells
    .slice(0, 64)
    .map((svg, i) => {
      const shade = ((i >> 3) + (i & 7)) % 2 === 0 ? 'light' : 'dark';
      const hl = i === fromIdx ? ' last-from' : i === toIdx ? ' last-to' : '';
      return `<div class="nn-live-sq ${shade}${hl}">${svg}</div>`;
    })
    .join('');
}

function scheduleNnHealthPoll() {
  if (state.nn.healthTimer !== null) {
    clearTimeout(state.nn.healthTimer);
    state.nn.healthTimer = null;
  }
  const delay = state.nn.isTraining ? NN_HEALTH_POLL_TRAINING_MS : NN_HEALTH_POLL_IDLE_MS;
  state.nn.healthTimer = setTimeout(() => {
    pollNnHealth();
  }, delay);
}

async function pollNnHealth() {
  const wasTraining = state.nn.isTraining;
  try {
    const data = await fetchJsonWithTimeout(
      `${NN_SERVER_URL}/health`,
      { method: 'GET' },
      NN_HEALTH_TIMEOUT_MS
    );

    if (data && data.ok) {
      state.nn.online = true;
      state.nn.device = data.device || (data.cudaAvailable ? 'cuda' : 'cpu');
      state.nn.deviceName = data.deviceName || '';
      state.nn.cudaAvailable = Boolean(data.cudaAvailable);
      state.nn.torchVersion = data.torchVersion || '';
      state.nn.paramCount = Number.isFinite(data.paramCount) ? data.paramCount : state.nn.paramCount;
      state.nn.architecture = typeof data.architecture === 'string' ? data.architecture : state.nn.architecture;
      state.nn.precision = typeof data.precision === 'string' ? data.precision : state.nn.precision;
      state.nn.gamesLearned = Number.isFinite(data.gamesLearned) ? data.gamesLearned : state.nn.gamesLearned;
      state.nn.trainingSteps = Number.isFinite(data.trainingSteps) ? data.trainingSteps : state.nn.trainingSteps;
      state.nn.modelLoaded = Boolean(data.modelLoaded);
      state.nn.lastLoss = Number.isFinite(data.lastLoss) ? data.lastLoss : state.nn.lastLoss;
      state.nn.isTraining = Boolean(data.isTraining);
      state.nn.selfplayProgress = data.selfplayProgress ?? null;
      state.nn.arena = data.arena ?? null;

      if (wasTraining && !state.nn.isTraining) {
        const prog = state.nn.selfplayProgress;
        if (prog && prog.status === 'error') {
          showToast('Tự học bị dừng: các tiến trình tự đấu gặp lỗi (xem log server).');
          console.warn('Self-play worker errors:', prog.errors);
        } else {
          const lossStr = Number.isFinite(state.nn.lastLoss) ? state.nn.lastLoss.toFixed(4) : '--';
          showToast(`Hoàn tất tự học GPU! Đã học ${state.nn.gamesLearned} ván • Loss: ${lossStr}`);
        }
      }
    } else {
      state.nn.online = false;
      state.nn.isTraining = false;
    }
  } catch {
    state.nn.online = false;
    state.nn.isTraining = false;
  }

  renderNnPanel();
  scheduleNnHealthPoll();
}

function mapNnMoveToLegal(nnMove, legalMoves) {
  if (!nnMove || !Array.isArray(legalMoves) || legalMoves.length === 0) return null;

  let from = '';
  let to = '';
  let promotion = null;

  if (typeof nnMove === 'string') {
    const uci = nnMove.trim().toLowerCase();
    if (uci.length >= 4) {
      from = uci.slice(0, 2);
      to = uci.slice(2, 4);
      promotion = uci.length >= 5 ? uci[4] : null;
    }
  } else if (typeof nnMove === 'object') {
    from = String(nnMove.from || '').toLowerCase();
    to = String(nnMove.to || '').toLowerCase();
    promotion = nnMove.promotion ? String(nnMove.promotion).toLowerCase() : null;
  }

  if (!from || !to) return null;

  const exact = legalMoves.find(
    (m) =>
      m.from === from &&
      m.to === to &&
      (m.promotion ? m.promotion.toLowerCase() : null) === promotion
  );
  if (exact) return exact;

  // Fallback if promotion omitted on a promotion square (default to queen or first match)
  const sameSquares = legalMoves.filter((m) => m.from === from && m.to === to);
  if (sameSquares.length === 0) return null;
  return sameSquares.find((m) => m.promotion === 'q') || sameSquares[0];
}

async function analyzeWithNnServer(snapshot, { timeLimitMs = 900, topN = 3 } = {}) {
  const data = await fetchJsonWithTimeout(
    `${NN_SERVER_URL}/analyze`,
    {
      method: 'POST',
      body: JSON.stringify({
        fen: snapshot.toFen(),
        timeLimitMs,
        topN,
      }),
    },
    NN_ANALYZE_TIMEOUT_MS
  );

  if (!data || typeof data !== 'object') return null;

  const legalMoves = snapshot.getLegalMoves();
  const mappedTopMoves = [];
  const rawTopMoves = Array.isArray(data.topMoves) ? data.topMoves : [];

  for (const item of rawTopMoves) {
    const legal = mapNnMoveToLegal(item?.move ?? item, legalMoves);
    if (!legal) continue;
    mappedTopMoves.push({
      move: {
        ...legal,
        san: legal.san || item?.move?.san || `${legal.from}-${legal.to}`,
      },
      evalCp: Number.isFinite(item?.evalCp) ? item.evalCp : Number.isFinite(data.evalCp) ? data.evalCp : 0,
      mateIn: item?.mateIn ?? null,
      pv: item?.pv || [legal.san],
      reason:
        item?.reason ||
        (Number.isFinite(item?.policyProb)
          ? `Mạng nơ-ron đề xuất (${Math.round(item.policyProb * 100)}%)`
          : 'Phân tích từ mạng nơ-ron GPU'),
      policyProb: item?.policyProb ?? null,
    });
  }

  if (mappedTopMoves.length === 0 && data.bestMove) {
    const legalBest = mapNnMoveToLegal(data.bestMove, legalMoves);
    if (legalBest) {
      mappedTopMoves.push({
        move: legalBest,
        evalCp: Number.isFinite(data.evalCp) ? data.evalCp : 0,
        mateIn: data.mateIn ?? null,
        pv: [legalBest.san],
        reason: 'Nước đi tối ưu từ mạng nơ-ron GPU',
        policyProb: null,
      });
    }
  }

  if (mappedTopMoves.length === 0) return null;

  if (Number.isFinite(data.nps)) {
    state.nn.lastNps = data.nps;
  }

  return {
    bestMove: mappedTopMoves[0].move,
    evalCp: Number.isFinite(data.evalCp) ? data.evalCp : mappedTopMoves[0].evalCp,
    mateIn: data.mateIn ?? mappedTopMoves[0].mateIn ?? null,
    topMoves: mappedTopMoves.slice(0, topN),
    depthReached: data.depthReached ?? 0,
    nodes: data.nodes ?? 0,
    nps: Number.isFinite(data.nps) ? data.nps : null,
    timeMs: data.timeMs ?? 0,
    fromBook: Boolean(data.fromBook),
    engine: data.engine || 'nn-cuda',
    deviceName: data.deviceName || state.nn.deviceName || '',
    wdl: parseWdl(data.wdl),
  };
}

// Server WDL is untrusted JSON: accept only three finite, non-negative numbers, renormalized.
function parseWdl(raw) {
  if (!raw || typeof raw !== 'object') return null;
  const vals = [raw.white, raw.draw, raw.black];
  if (!vals.every((v) => Number.isFinite(v) && v >= 0)) return null;
  const total = vals[0] + vals[1] + vals[2];
  if (total <= 0) return null;
  return { white: vals[0] / total, draw: vals[1] / total, black: vals[2] / total };
}

function buildGameMovesForLearning() {
  const history = game.getHistory();
  if (!history || history.length === 0) return [];

  const replay = new ChessGame(game.initialFen || START_FEN);
  const moves = [];

  for (const h of history) {
    if (!h?.from || !h?.to) break;
    const fenBefore = replay.toFen();
    moves.push({
      fen: fenBefore,
      from: h.from,
      to: h.to,
      promotion: h.promotion || null,
    });
    const ok = replay.makeMove({
      from: h.from,
      to: h.to,
      promotion: h.promotion || undefined,
    });
    if (!ok) break;
  }

  return moves;
}

function estimateGameResult() {
  const status = game.getStatus();
  if (
    status.isOver &&
    (status.result === '1-0' || status.result === '0-1' || status.result === '1/2-1/2')
  ) {
    return status.result;
  }
  if (state.mateIn !== null && state.mateIn !== undefined) {
    return state.mateIn > 0 ? '1-0' : '0-1';
  }
  if (Number.isFinite(state.evalCp)) {
    if (state.evalCp >= 120) return '1-0';
    if (state.evalCp <= -120) return '0-1';
  }
  return '1/2-1/2';
}

async function learnCurrentGame({ automatic = false } = {}) {
  if (!state.nn.online) {
    if (!automatic) {
      showToast('Server mạng nơ-ron chưa bật — không thể học ván cờ.');
    }
    return false;
  }

  const moves = buildGameMovesForLearning();
  if (moves.length === 0) {
    if (!automatic) {
      showToast('Chưa có nước đi nào để học.');
    }
    return false;
  }

  const result = estimateGameResult();
  const gameKey = `${game.initialFen || START_FEN}|${moves.map((m) => `${m.from}${m.to}${m.promotion || ''}`).join(',')}|${result}`;
  if (automatic && state.nn.autoLearnedGameKey === gameKey) {
    return false;
  }
  if (state.nn.learningInFlight) return false;

  if (automatic) {
    state.nn.autoLearnedGameKey = gameKey;
  }

  state.nn.learningInFlight = true;
  renderNnPanel();

  try {
    const data = await fetchJsonWithTimeout(
      `${NN_SERVER_URL}/learn/game`,
      {
        method: 'POST',
        body: JSON.stringify({ moves, result }),
      },
      NN_LEARN_TIMEOUT_MS
    );

    if (data && data.ok) {
      if (Number.isFinite(data.gamesLearned)) state.nn.gamesLearned = data.gamesLearned;
      if (Number.isFinite(data.trainingSteps)) state.nn.trainingSteps = data.trainingSteps;
      if (Number.isFinite(data.loss)) state.nn.lastLoss = data.loss;
      if (data.deviceName) state.nn.deviceName = data.deviceName;
      state.nn.autoLearnedGameKey = gameKey;

      const lossStr = Number.isFinite(data.loss) ? data.loss.toFixed(4) : '--';
      if (automatic) {
        showToast(`AI đã tự học ván vừa kết thúc! (${state.nn.gamesLearned} ván • Loss: ${lossStr})`);
      } else {
        showToast(`Đã học ván cờ (${result})! Tổng: ${state.nn.gamesLearned} ván • Loss: ${lossStr}`);
      }
      return true;
    }

    if (!automatic) {
      showToast('Server mạng nơ-ron không phản hồi kết quả học hợp lệ.');
    }
    return false;
  } catch (err) {
    if (automatic) {
      state.nn.autoLearnedGameKey = null;
    } else {
      showToast('Không thể gửi ván cờ cho mạng nơ-ron học.');
    }
    console.warn('NN learn/game failed:', err);
    return false;
  } finally {
    state.nn.learningInFlight = false;
    renderNnPanel();
  }
}

function maybeAutoLearnFinishedGame() {
  const status = game.getStatus();
  if (!status.isOver) return;
  if (!state.nn.online) return;
  if (game.getHistory().length === 0) return;
  learnCurrentGame({ automatic: true });
}

// Toggle: start continuous parallel self-play, or ask the server to stop it.
async function handleNnSelfplay() {
  if (!state.nn.online || state.nn.selfplayStarting) return;

  state.nn.selfplayStarting = true;
  renderNnPanel();

  if (state.nn.isTraining) {
    try {
      await fetchJsonWithTimeout(`${NN_SERVER_URL}/train/stop`, { method: 'POST' }, NN_LEARN_TIMEOUT_MS);
      showToast('Đang dừng tự học (các ván dở sẽ bị bỏ)...');
      setTimeout(() => pollNnHealth(), 450);
    } catch (err) {
      showToast('Lỗi khi dừng tự học.');
      console.warn('NN train/stop failed:', err);
    } finally {
      state.nn.selfplayStarting = false;
      renderNnPanel();
    }
    return;
  }

  try {
    const data = await fetchJsonWithTimeout(
      `${NN_SERVER_URL}/train/selfplay`,
      {
        method: 'POST',
        body: JSON.stringify({
          continuous: true,
          workers: NN_SELFPLAY_WORKERS,
          parallel: NN_SELFPLAY_PARALLEL,
          simulations: 48,
        }),
      },
      NN_LEARN_TIMEOUT_MS
    );

    if (data && data.ok) {
      state.nn.isTraining = true;
      showToast(
        `Đã bắt đầu tự học liên tục: ${NN_SELFPLAY_WORKERS} tiến trình × ${NN_SELFPLAY_PARALLEL} ván song song trên GPU...`
      );
      renderNnPanel();
      scheduleNnHealthPoll();
      setTimeout(() => pollNnHealth(), 450);
    } else {
      showToast('Không thể khởi động GPU Self-Play lúc này.');
    }
  } catch (err) {
    showToast('Lỗi khi gọi tự học GPU Self-Play.');
    console.warn('NN train/selfplay failed:', err);
  } finally {
    state.nn.selfplayStarting = false;
    renderNnPanel();
  }
}

// ============================================================
// Move Execution & AI Orchestration
// ============================================================

function evaluateBlunderAfterAnalysis(newEvalCp, newMateIn) {
  const prev = state.evalBeforeLastMove;
  if (!prev) {
    state.lastMoveQuality = null;
    return;
  }

  const prevScore = prev.mateIn ? (prev.mateIn > 0 ? 1500 : -1500) : prev.cp;
  const newScore = newMateIn ? (newMateIn > 0 ? 1500 : -1500) : newEvalCp;

  // Positive loss means the side that just moved lost advantage
  const loss = prev.moverColor === 'w' ? prevScore - newScore : newScore - prevScore;

  if (loss >= 260) {
    state.lastMoveQuality = {
      level: 'blunder',
      badge: 'Sai lầm nghiêm trọng (??)',
      text: `Mất khoảng ${(loss / 100).toFixed(1)} điểm ưu thế sau nước đi vừa rồi.`,
    };
  } else if (loss >= 130) {
    state.lastMoveQuality = {
      level: 'mistake',
      badge: 'Sai lầm (?)',
      text: `Giảm khoảng ${(loss / 100).toFixed(1)} điểm ưu thế — xem gợi ý để cải thiện.`,
    };
  } else if (loss >= 65) {
    state.lastMoveQuality = {
      level: 'inaccuracy',
      badge: 'Thiếu chính xác (?!)',
      text: `Hơi yếu hơn phương án tối ưu (~${(loss / 100).toFixed(1)} điểm).`,
    };
  } else {
    state.lastMoveQuality = null;
  }
}

function attemptMove(from, to, promotion = null) {
  const legal = game.getLegalMoves(from).filter((m) => m.to === to);
  if (legal.length === 0) return false;

  const isPromo = legal.some((m) => Boolean(m.promotion));
  if (isPromo && !promotion) {
    const piece = game.getPiece(from);
    openPromotionModal(from, to, piece?.color || game.getTurn());
    return true;
  }

  // Record eval before this move so assist mode can detect blunders
  const moverColor = game.getTurn();
  state.evalBeforeLastMove = {
    cp: state.evalCp,
    mateIn: state.mateIn,
    moverColor,
  };
  state.lastMoveQuality = null;

  const moveObj = promotion ? { from, to, promotion } : { from, to };
  const result = game.makeMove(moveObj);
  if (!result) return false;

  cancelAsyncWork();
  clearSelection();
  clearSuggestions();
  els.fenError.classList.add('hidden');

  const status = game.getStatus();
  sound.playForMove(result, status);
  renderAll();

  if (status.isOver) {
    maybeAutoLearnFinishedGame();
    return true;
  }

  if (state.mode === 'play') {
    if (game.getTurn() !== state.playerSide) {
      triggerAiMove();
    }
  } else if (state.mode === 'assist' && state.autoHint) {
    runAnalysis({ checkBlunder: true });
  } else if (state.mode === 'screen') {
    syncTrackerAfterBoardChange({ silent: true });
    runAnalysis({ checkBlunder: true });
  }

  return true;
}

function triggerAiMove() {
  const status = game.getStatus();
  if (status.isOver) return;

  cancelAsyncWork();
  const reqId = state.requestId;
  state.isThinking = true;
  state.thinkingLabel = 'AI đang suy nghĩ...';
  renderThinking();
  renderControls();

  setTimeout(() => {
    if (reqId !== state.requestId) return;
    try {
      const snapshot = game.clone();
      const res = ai.chooseMove(snapshot, state.difficulty);
      if (reqId !== state.requestId) return;

      state.isThinking = false;
      if (res && res.move) {
        if (Number.isFinite(res.evalCp)) state.evalCp = res.evalCp;
        state.mateIn = res.mateIn ?? null;
        state.analysisMeta = {
          depthReached: res.depthReached || (state.difficulty === 'master' ? 4 : 3),
          fromBook: Boolean(res.fromBook),
        };

        const executed = game.makeMove({
          from: res.move.from,
          to: res.move.to,
          promotion: res.move.promotion || undefined,
        });
        if (executed) {
          sound.playForMove(executed, game.getStatus());
        }
      }
      renderAll();
      if (game.getStatus().isOver) {
        maybeAutoLearnFinishedGame();
      }
    } catch (err) {
      state.isThinking = false;
      renderAll();
      showToast('Lỗi khi AI tính toán nước đi.');
      console.error(err);
    }
  }, 45);
}

function runAnalysis({ checkBlunder = false } = {}) {
  const status = game.getStatus();
  if (status.isOver) return;

  cancelAsyncWork();
  const reqId = state.requestId;
  // Gate: NN suggestions only after it has beaten the JS engine in an arena (tools/train-from-js.mjs)
  const useNn = state.nn.selectedEngine === 'nn-cuda' && state.nn.online && Boolean(state.nn.arena?.passed);

  state.isThinking = true;
  state.thinkingLabel = useNn
    ? state.nn.cudaAvailable || state.nn.device === 'cuda'
      ? 'Đang phân tích (CUDA GPU)...'
      : 'Đang phân tích (PyTorch)...'
    : 'Đang phân tích...';
  renderThinking();
  renderControls();

  const depth = state.mode === 'assist' ? 4 : 4;
  const timeLimitMs = state.mode === 'screen' ? 750 : state.mode === 'assist' ? 900 : 1100;

  const applyAnalysisResult = (result) => {
    state.isThinking = false;
    if (result) {
      if (Number.isFinite(result.evalCp)) state.evalCp = result.evalCp;
      state.mateIn = result.mateIn ?? null;
      state.suggestions = Array.isArray(result.topMoves) ? result.topMoves.slice(0, 3) : [];
      state.wdl = result.wdl ?? null;
      state.analysisMeta = {
        depthReached: result.depthReached,
        fromBook: Boolean(result.fromBook),
        timeMs: result.timeMs,
        nps: result.nps ?? null,
        engine: result.engine || 'js-cpu',
        deviceName: result.deviceName || '',
      };
      if (checkBlunder) {
        evaluateBlunderAfterAnalysis(state.evalCp, state.mateIn);
      }
    }
    renderAll();
  };

  setTimeout(async () => {
    if (reqId !== state.requestId) return;
    const snapshot = game.clone();

    if (useNn) {
      try {
        const nnResult = await analyzeWithNnServer(snapshot, { timeLimitMs, topN: 3 });
        if (reqId !== state.requestId) return;
        if (nnResult && Array.isArray(nnResult.topMoves) && nnResult.topMoves.length > 0) {
          applyAnalysisResult(nnResult);
          return;
        }
      } catch (err) {
        if (reqId !== state.requestId) return;
        console.warn('NN server analyze fallback to JS CPU:', err?.message || err);
      }
    }

    try {
      if (reqId !== state.requestId) return;
      const result = ai.analyze(snapshot, { depth, timeLimitMs, topN: 3 });
      if (reqId !== state.requestId) return;
      applyAnalysisResult(result ? { ...result, engine: 'js-cpu' } : null);
    } catch (err) {
      state.isThinking = false;
      renderAll();
      showToast('Không thể phân tích thế cờ hiện tại.');
      console.error(err);
    }
  }, 35);
}

// ============================================================
// Board Click & Pointer Drag-and-Drop
// ============================================================

function selectSquare(sq) {
  const piece = game.getPiece(sq);
  if (piece && canUserInteractWithColor(piece.color)) {
    state.selectedSq = sq;
    state.legalMovesForSelected = game.getLegalMoves(sq);
    renderBoard();
    return true;
  }
  return false;
}

function handleSquareClick(sq) {
  if (state.selectedSq) {
    if (state.selectedSq === sq) {
      clearSelection();
      renderBoard();
      return;
    }
    const isLegalTarget = state.legalMovesForSelected.some((m) => m.to === sq);
    if (isLegalTarget) {
      attemptMove(state.selectedSq, sq);
      return;
    }
  }

  if (!selectSquare(sq)) {
    clearSelection();
    renderBoard();
  }
}

function getSquareFromPoint(clientX, clientY) {
  const rect = els.board.getBoundingClientRect();
  if (
    clientX < rect.left ||
    clientX > rect.right ||
    clientY < rect.top ||
    clientY > rect.bottom
  ) {
    return null;
  }
  const visCol = Math.min(7, Math.max(0, Math.floor(((clientX - rect.left) / rect.width) * 8)));
  const visRow = Math.min(7, Math.max(0, Math.floor(((clientY - rect.top) / rect.height) * 8)));
  const boardRow = state.flipped ? 7 - visRow : visRow;
  const boardCol = state.flipped ? 7 - visCol : visCol;
  return coordsToSq(boardRow, boardCol);
}

function cleanupDrag() {
  if (!state.drag) return;
  if (state.drag.ghostEl) {
    state.drag.ghostEl.remove();
  }
  if (state.drag.sourcePieceEl) {
    state.drag.sourcePieceEl.classList.remove('dragging');
  }
  for (const el of els.board.querySelectorAll('.square.drag-over')) {
    el.classList.remove('drag-over');
  }
  state.drag = null;
}

els.board.addEventListener('pointerdown', (e) => {
  if (e.button !== 0) return;
  const sqEl = e.target.closest('.square');
  if (!sqEl) return;
  const sq = sqEl.dataset.sq;
  const piece = game.getPiece(sq);

  // If clicking a legal target of already-selected piece, let pointerup/click handle it
  if (state.selectedSq && state.legalMovesForSelected.some((m) => m.to === sq)) {
    handleSquareClick(sq);
    return;
  }

  if (!piece || !canUserInteractWithColor(piece.color)) {
    handleSquareClick(sq);
    return;
  }

  // Select this piece immediately so legal targets show during drag
  const wasAlreadySelected = state.selectedSq === sq;
  selectSquare(sq);

  const pieceEl = els.board.querySelector(`.square[data-sq="${sq}"] .piece`);
  state.drag = {
    fromSq: sq,
    piece,
    startX: e.clientX,
    startY: e.clientY,
    started: false,
    wasAlreadySelected,
    ghostEl: null,
    sourcePieceEl: pieceEl,
    lastOverSq: null,
  };
});

window.addEventListener('pointermove', (e) => {
  if (!state.drag) return;
  const d = state.drag;
  const dist = Math.hypot(e.clientX - d.startX, e.clientY - d.startY);

  if (!d.started && dist > 5) {
    d.started = true;
    const sqRect = els.board.getBoundingClientRect();
    const size = sqRect.width / 8;

    const ghost = document.createElement('div');
    ghost.innerHTML = getPieceSvg(d.piece.color, d.piece.type);
    Object.assign(ghost.style, {
      position: 'fixed',
      width: `${size * 0.95}px`,
      height: `${size * 0.95}px`,
      pointerEvents: 'none',
      zIndex: '999',
      transform: 'translate(-50%, -50%) scale(1.08)',
      left: `${e.clientX}px`,
      top: `${e.clientY}px`,
    });
    document.body.appendChild(ghost);
    d.ghostEl = ghost;
    if (d.sourcePieceEl) d.sourcePieceEl.classList.add('dragging');
  }

  if (d.started && d.ghostEl) {
    d.ghostEl.style.left = `${e.clientX}px`;
    d.ghostEl.style.top = `${e.clientY}px`;

    const overSq = getSquareFromPoint(e.clientX, e.clientY);
    if (overSq !== d.lastOverSq) {
      if (d.lastOverSq) {
        els.board.querySelector(`.square[data-sq="${d.lastOverSq}"]`)?.classList.remove('drag-over');
      }
      if (overSq && state.legalMovesForSelected.some((m) => m.to === overSq)) {
        els.board.querySelector(`.square[data-sq="${overSq}"]`)?.classList.add('drag-over');
      }
      d.lastOverSq = overSq;
    }
  }
});

window.addEventListener('pointerup', (e) => {
  if (!state.drag) return;
  const d = state.drag;
  const wasDragging = d.started;
  const fromSq = d.fromSq;
  const wasAlreadySelected = d.wasAlreadySelected;
  cleanupDrag();

  if (wasDragging) {
    const dropSq = getSquareFromPoint(e.clientX, e.clientY);
    if (dropSq && dropSq !== fromSq && state.legalMovesForSelected.some((m) => m.to === dropSq)) {
      attemptMove(fromSq, dropSq);
    } else {
      renderBoard();
    }
  } else if (wasAlreadySelected) {
    clearSelection();
    renderBoard();
  }
});

window.addEventListener('pointercancel', () => {
  if (state.drag) {
    cleanupDrag();
    renderBoard();
  }
});

// ============================================================
// UI Event Bindings
// ============================================================

// Mode switcher
function setMode(newMode) {
  if (state.mode === newMode) return;
  if (state.mode === 'screen' && newMode !== 'screen') {
    stopScreenShare({ fromTrackEnded: false });
  }
  cancelAsyncWork();
  state.mode = newMode;
  clearSelection();
  clearSuggestions();
  state.lastMoveQuality = null;
  if (newMode === 'screen') {
    tracker.setFlipped(state.flipped);
  }
  renderAll();

  if (newMode === 'assist' && state.autoHint && !game.getStatus().isOver) {
    runAnalysis({ checkBlunder: false });
  } else if (newMode === 'play' && !game.getStatus().isOver && game.getTurn() !== state.playerSide) {
    triggerAiMove();
  }
}

els.modePlayBtn.addEventListener('click', () => setMode('play'));
els.modeAssistBtn.addEventListener('click', () => setMode('assist'));
els.modeScreenBtn.addEventListener('click', () => setMode('screen'));

// Side choice in Play mode
els.sideSelector.addEventListener('click', (e) => {
  const btn = e.target.closest('.seg-btn');
  if (!btn) return;
  const side = btn.dataset.side;
  if (side !== 'w' && side !== 'b') return;

  cancelAsyncWork();
  state.playerSide = side;
  state.flipped = side === 'b';
  clearSelection();
  clearSuggestions();
  renderAll();

  if (!game.getStatus().isOver && game.getTurn() !== state.playerSide) {
    triggerAiMove();
  }
});

// Difficulty choice
els.difficultySelector.addEventListener('click', (e) => {
  const btn = e.target.closest('.seg-btn');
  if (!btn) return;
  const level = btn.dataset.level;
  if (!level) return;
  state.difficulty = level;
  renderPlayerBars();
  renderControls();
});

// Hint & Analyze buttons
els.btnHint.addEventListener('click', () => runAnalysis({ checkBlunder: false }));
els.btnAnalyzeNow.addEventListener('click', () => runAnalysis({ checkBlunder: false }));

els.autoHintToggle.addEventListener('change', () => {
  state.autoHint = els.autoHintToggle.checked;
  if (state.autoHint && state.mode === 'assist' && !game.getStatus().isOver) {
    runAnalysis({ checkBlunder: false });
  }
});

// Suggestion card hover & click
els.suggestionsList.addEventListener('mouseover', (e) => {
  const card = e.target.closest('.suggestion-card');
  const nextIdx = card ? Number(card.dataset.idx) : -1;
  if (nextIdx !== state.hoveredSuggestionIdx) {
    state.hoveredSuggestionIdx = nextIdx;
    renderArrows();
  }
});

els.suggestionsList.addEventListener('mouseleave', () => {
  if (state.hoveredSuggestionIdx !== -1) {
    state.hoveredSuggestionIdx = -1;
    renderArrows();
  }
});

els.suggestionsList.addEventListener('click', (e) => {
  const card = e.target.closest('.suggestion-card');
  if (!card) return;
  const idx = Number(card.dataset.idx);
  const item = state.suggestions[idx];
  if (!item?.move) return;
  if (!canUserInteractWithColor(game.getTurn())) return;
  attemptMove(item.move.from, item.move.to, item.move.promotion || null);
});

els.suggestionsList.addEventListener('keydown', (e) => {
  if (e.key !== 'Enter' && e.key !== ' ') return;
  const card = e.target.closest('.suggestion-card');
  if (!card) return;
  e.preventDefault();
  card.click();
});

// Promotion modal actions
els.promotionChoices.addEventListener('click', (e) => {
  const btn = e.target.closest('.promo-btn');
  if (!btn || !state.pendingPromotion) return;
  const promo = btn.dataset.promo;
  const { from, to } = state.pendingPromotion;
  closePromotionModal();
  attemptMove(from, to, promo);
});

els.promotionCancel.addEventListener('click', () => {
  closePromotionModal();
  clearSelection();
  renderBoard();
});

// Undo / Redo / New Game / Flip / Sound
function handleUndo() {
  if (!game.canUndo()) return;
  cancelAsyncWork();
  clearSelection();
  clearSuggestions();
  state.lastMoveQuality = null;
  state.evalBeforeLastMove = null;
  state.nn.autoLearnedGameKey = null;

  if (state.mode === 'play' && game.getTurn() === state.playerSide && game.getHistory().length >= 2) {
    game.undo();
    game.undo();
  } else {
    game.undo();
  }

  renderAll();
  if (state.mode === 'assist' && state.autoHint && !game.getStatus().isOver) {
    runAnalysis({ checkBlunder: false });
  } else if (state.mode === 'screen') {
    syncTrackerAfterBoardChange({ silent: true });
    if (!game.getStatus().isOver) {
      runAnalysis({ checkBlunder: false });
    }
  }
}

function handleRedo() {
  if (!game.canRedo()) return;
  cancelAsyncWork();
  clearSelection();
  clearSuggestions();
  state.lastMoveQuality = null;

  const moved = game.redo();
  if (moved) {
    sound.playForMove(moved, game.getStatus());
  }
  renderAll();

  if (state.mode === 'assist' && state.autoHint && !game.getStatus().isOver) {
    runAnalysis({ checkBlunder: false });
  } else if (state.mode === 'screen') {
    syncTrackerAfterBoardChange({ silent: true });
    if (!game.getStatus().isOver) {
      runAnalysis({ checkBlunder: false });
    }
  }
}

function handleNewGame() {
  cancelAsyncWork();
  closePromotionModal();
  game.reset();
  clearSelection();
  clearSuggestions();
  state.evalCp = 0;
  state.mateIn = null;
  state.evalBeforeLastMove = null;
  state.lastMoveQuality = null;
  state.nn.autoLearnedGameKey = null;
  els.fenError.classList.add('hidden');
  renderAll();

  if (state.mode === 'play' && state.playerSide === 'b') {
    triggerAiMove();
  } else if (state.mode === 'assist' && state.autoHint) {
    runAnalysis({ checkBlunder: false });
  } else if (state.mode === 'screen') {
    syncTrackerAfterBoardChange({ silent: true });
  }
}

function setBoardFlipped(nextFlipped) {
  state.flipped = Boolean(nextFlipped);
  tracker.setFlipped(state.flipped);
  renderBoard();
  renderArrows();
  renderPlayerBars();
  renderEvalBar();
  renderScreenControls();
  if (state.mode === 'screen' && state.screen.sharing) {
    syncTrackerAfterBoardChange({ silent: true });
  }
}

function handleFlip() {
  setBoardFlipped(!state.flipped);
}

els.btnUndo.addEventListener('click', handleUndo);
els.btnRedo.addEventListener('click', handleRedo);
els.btnNewGame.addEventListener('click', handleNewGame);
els.btnFlip.addEventListener('click', handleFlip);
els.btnFlipHeader.addEventListener('click', handleFlip);

els.btnSound.addEventListener('click', () => {
  sound.toggleMute();
  renderSoundButton();
  if (!sound.isMuted()) sound.playMove();
});

// FEN & PGN tools
async function copyTextToClipboard(text, successMsg) {
  try {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      await navigator.clipboard.writeText(text);
    } else {
      const ta = document.createElement('textarea');
      ta.value = text;
      ta.style.position = 'fixed';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      document.execCommand('copy');
      ta.remove();
    }
    showToast(successMsg);
  } catch {
    showToast('Không thể sao chép vào bộ nhớ tạm.');
  }
}

els.btnLoadFen.addEventListener('click', () => {
  const fen = els.fenInput.value.trim() || START_FEN;
  const res = game.loadFen(fen);
  if (!res || !res.ok) {
    els.fenError.textContent = `FEN không hợp lệ: ${res?.error || 'Định dạng sai'}`;
    els.fenError.classList.remove('hidden');
    return;
  }

  cancelAsyncWork();
  closePromotionModal();
  clearSelection();
  clearSuggestions();
  state.evalCp = 0;
  state.mateIn = null;
  state.evalBeforeLastMove = null;
  state.lastMoveQuality = null;
  state.nn.autoLearnedGameKey = null;
  els.fenError.classList.add('hidden');
  renderAll();
  showToast('Đã tải thế cờ từ FEN.');

  if (!game.getStatus().isOver) {
    if (state.mode === 'assist' && state.autoHint) {
      runAnalysis({ checkBlunder: false });
    } else if (state.mode === 'play' && game.getTurn() !== state.playerSide) {
      triggerAiMove();
    } else if (state.mode === 'screen') {
      syncTrackerAfterBoardChange({ silent: true });
      runAnalysis({ checkBlunder: false });
    }
  } else if (state.mode === 'screen') {
    syncTrackerAfterBoardChange({ silent: true });
  }
});

els.fenInput.addEventListener('keydown', (e) => {
  if (e.key === 'Enter') {
    e.preventDefault();
    els.btnLoadFen.click();
  }
});

els.btnCopyFen.addEventListener('click', () => {
  copyTextToClipboard(game.toFen(), 'Đã sao chép FEN!');
});

els.btnCopyPgn.addEventListener('click', () => {
  const pgn = game.toPgn();
  copyTextToClipboard(pgn || '', 'Đã sao chép PGN!');
});

// Keyboard shortcuts
window.addEventListener('keydown', (e) => {
  const tag = document.activeElement?.tagName;
  const isTyping = tag === 'INPUT' || tag === 'TEXTAREA';

  if (e.key === 'Escape') {
    if (state.screen.sourcePickerOpen) {
      closeSourcePickerModal();
      return;
    }
    if (state.pendingPromotion) {
      closePromotionModal();
    }
    clearSelection();
    renderBoard();
    return;
  }

  if (isTyping) return;

  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
    e.preventDefault();
    handleUndo();
  } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'y') {
    e.preventDefault();
    handleRedo();
  } else if (e.key.toLowerCase() === 'f' && !e.ctrlKey && !e.metaKey && !e.altKey) {
    handleFlip();
  }
});

// ============================================================
// Screen Tracker Mode (getDisplayMedia + Vision Pipeline)
// ============================================================

function setScreenStatus(kind, text) {
  state.screen.statusKind = kind;
  state.screen.statusText = text;
  if (!els.screenStatusBadge || !els.screenStatusText) return;
  els.screenStatusBadge.className = `screen-status-badge status-${kind}`;
  els.screenStatusText.textContent = text;
}

function renderScreenControls() {
  const sc = state.screen;
  if (!els.screenControls) return;

  // Status badge
  els.screenStatusBadge.className = `screen-status-badge status-${sc.statusKind}`;
  els.screenStatusText.textContent = sc.statusText;

  // Calibration badge
  const hasCalib = tracker.hasTemplates();
  els.screenCalibBadge.textContent = hasCalib ? 'Đã hiệu chuẩn' : 'Chưa hiệu chuẩn';
  els.screenCalibBadge.classList.toggle('calibrated', hasCalib);

  // Placeholder visibility
  els.screenPreviewPlaceholder.classList.toggle('hidden', sc.sharing);

  // Orientation segmented buttons synced with state.flipped
  for (const btn of els.screenOrientationSelector.querySelectorAll('.seg-btn')) {
    const isFlippedBtn = btn.dataset.flipped === 'true';
    btn.classList.toggle('active', isFlippedBtn === state.flipped);
  }

  // Buttons enabled/disabled states
  els.btnScreenStop.disabled = !sc.sharing;
  els.btnScreenAutodetect.disabled = !sc.sharing;
  els.btnScreenToggleTrack.disabled = !sc.sharing;
  els.btnScreenCalibrate.disabled = !sc.sharing;
  els.btnScreenSyncRef.disabled = !sc.sharing;
  els.btnScreenRecognize.disabled = !sc.sharing;

  // Toggle tracking button appearance
  if (sc.tracking) {
    els.btnScreenToggleTrack.textContent = '⏸ Tạm dừng';
    els.btnScreenToggleTrack.classList.remove('btn-primary');
    els.btnScreenToggleTrack.classList.add('btn-amber');
  } else {
    els.btnScreenToggleTrack.textContent = '▶ Bắt đầu theo dõi';
    els.btnScreenToggleTrack.classList.remove('btn-amber');
    els.btnScreenToggleTrack.classList.add('btn-primary');
  }
}

function initDefaultRoi(vw, vh) {
  if (!vw || !vh) return;
  const side = Math.round(Math.min(vw, vh) * 0.68);
  const x = Math.round((vw - side) / 2);
  const y = Math.round((vh - side) / 2);
  state.screen.roi = {
    x: x / vw,
    y: y / vh,
    w: side / vw,
    h: side / vh,
  };
}

function getRoiVideoPixels() {
  const { roi, videoWidth: vw, videoHeight: vh } = state.screen;
  if (!roi || !vw || !vh) return null;
  return {
    x: roi.x * vw,
    y: roi.y * vh,
    width: roi.w * vw,
    height: roi.h * vh,
  };
}

function setRoiFromVideoPixels(x, y, side) {
  const { videoWidth: vw, videoHeight: vh } = state.screen;
  if (!vw || !vh) return;
  const minSide = Math.max(48, Math.min(vw, vh) * 0.12);
  const maxSide = Math.min(vw, vh);
  const clampedSide = Math.max(minSide, Math.min(maxSide, side));
  const clampedX = Math.max(0, Math.min(vw - clampedSide, x));
  const clampedY = Math.max(0, Math.min(vh - clampedSide, y));
  state.screen.roi = {
    x: clampedX / vw,
    y: clampedY / vh,
    w: clampedSide / vw,
    h: clampedSide / vh,
  };
}

function captureVideoImageData() {
  const video = els.screenVideo;
  if (!state.screen.sharing || !video || video.readyState < 2) return null;
  const vw = video.videoWidth;
  const vh = video.videoHeight;
  if (!vw || !vh) return null;

  state.screen.videoWidth = vw;
  state.screen.videoHeight = vh;
  if (!state.screen.roi) {
    initDefaultRoi(vw, vh);
  }

  const scale = Math.min(1, OFFSCREEN_MAX_DIM / Math.max(vw, vh));
  const cw = Math.max(64, Math.round(vw * scale));
  const ch = Math.max(64, Math.round(vh * scale));
  if (offscreenCanvas.width !== cw || offscreenCanvas.height !== ch) {
    offscreenCanvas.width = cw;
    offscreenCanvas.height = ch;
  }

  offscreenCtx.drawImage(video, 0, 0, cw, ch);
  const imageData = offscreenCtx.getImageData(0, 0, cw, ch);
  return { imageData, width: cw, height: ch };
}

function captureCurrentFrameFeatures() {
  const captured = captureVideoImageData();
  if (!captured || !state.screen.roi) return null;
  const { imageData, width, height } = captured;
  const r = state.screen.roi;
  const roiPixels = {
    x: Math.max(0, Math.round(r.x * width)),
    y: Math.max(0, Math.round(r.y * height)),
    width: Math.max(16, Math.round(r.w * width)),
    height: Math.max(16, Math.round(r.h * height)),
  };
  roiPixels.width = Math.min(roiPixels.width, width - roiPixels.x);
  roiPixels.height = Math.min(roiPixels.height, height - roiPixels.y);

  const features = extractSquareFeatures(imageData, roiPixels);
  return { imageData, features, roiPixels, frameWidth: width, frameHeight: height };
}

function drawPreviewArrow(ctx, fromSq, toSq, rx, ry, rw, rh) {
  if (!fromSq || !toSq || fromSq.length < 2 || toSq.length < 2) return;
  const sqToCanvas = (sq) => {
    const file = sq.charCodeAt(0) - 97;
    const rank = parseInt(sq[1], 10) - 1;
    const col = state.flipped ? 7 - file : file;
    const row = state.flipped ? rank : 7 - rank;
    return {
      x: rx + ((col + 0.5) / 8) * rw,
      y: ry + ((row + 0.5) / 8) * rh,
    };
  };

  const start = sqToCanvas(fromSq);
  const end = sqToCanvas(toSq);
  const dx = end.x - start.x;
  const dy = end.y - start.y;
  const dist = Math.hypot(dx, dy);
  if (dist < 2) return;

  const ux = dx / dist;
  const uy = dy / dist;
  const px = -uy;
  const py = ux;

  const sqSize = Math.min(rw, rh) / 8;
  const startOffset = sqSize * 0.16;
  const endOffset = sqSize * 0.1;
  const sx = start.x + ux * startOffset;
  const sy = start.y + uy * startOffset;
  const ex = end.x - ux * endOffset;
  const ey = end.y - uy * endOffset;

  const headLen = Math.min(sqSize * 0.48, dist * 0.45);
  const bx = ex - ux * headLen;
  const by = ey - uy * headLen;

  const halfW = Math.max(2.5, sqSize * 0.13);
  const halfHead = Math.max(5.5, sqSize * 0.28);

  ctx.save();
  ctx.beginPath();
  ctx.moveTo(sx + px * halfW, sy + py * halfW);
  ctx.lineTo(bx + px * halfW, by + py * halfW);
  ctx.lineTo(bx + px * halfHead, by + py * halfHead);
  ctx.lineTo(ex, ey);
  ctx.lineTo(bx - px * halfHead, by - py * halfHead);
  ctx.lineTo(bx - px * halfW, by - py * halfW);
  ctx.lineTo(sx - px * halfW, sy - py * halfW);
  ctx.closePath();

  ctx.fillStyle = 'rgba(34, 197, 94, 0.88)';
  ctx.strokeStyle = 'rgba(6, 20, 14, 0.85)';
  ctx.lineWidth = 1.5;
  ctx.lineJoin = 'round';
  ctx.fill();
  ctx.stroke();
  ctx.restore();
}

function getPreviewRoiCanvasRect() {
  const { roi, drawRect } = state.screen;
  if (!roi || drawRect.width <= 0 || drawRect.height <= 0) return null;
  return {
    x: drawRect.x + roi.x * drawRect.width,
    y: drawRect.y + roi.y * drawRect.height,
    w: roi.w * drawRect.width,
    h: roi.h * drawRect.height,
  };
}

function renderScreenPreviewFrame() {
  const canvas = els.screenPreviewCanvas;
  const video = els.screenVideo;
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  const wrapRect = els.screenPreviewWrap.getBoundingClientRect();
  const cssW = Math.max(240, Math.round(wrapRect.width || 360));
  const cssH = Math.max(150, Math.round(wrapRect.height || 225));
  const dpr = Math.min(window.devicePixelRatio || 1, 2);

  if (canvas.width !== Math.round(cssW * dpr) || canvas.height !== Math.round(cssH * dpr)) {
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);
  }

  ctx.save();
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, cssW, cssH);
  ctx.fillStyle = '#060b16';
  ctx.fillRect(0, 0, cssW, cssH);

  if (!state.screen.sharing || !video || video.readyState < 2 || !video.videoWidth || !video.videoHeight) {
    ctx.restore();
    return;
  }

  const vw = video.videoWidth;
  const vh = video.videoHeight;
  state.screen.videoWidth = vw;
  state.screen.videoHeight = vh;
  if (!state.screen.roi) {
    initDefaultRoi(vw, vh);
  }

  // Fit video inside canvas (letterbox)
  const scale = Math.min(cssW / vw, cssH / vh);
  const dw = vw * scale;
  const dh = vh * scale;
  const dx = (cssW - dw) / 2;
  const dy = (cssH - dh) / 2;
  state.screen.drawRect = { x: dx, y: dy, width: dw, height: dh };

  ctx.drawImage(video, dx, dy, dw, dh);

  const roiRect = getPreviewRoiCanvasRect();
  if (roiRect) {
    const { x: rx, y: ry, w: rw, h: rh } = roiRect;

    // Dim area outside ROI
    ctx.fillStyle = 'rgba(2, 6, 23, 0.56)';
    ctx.fillRect(0, 0, cssW, Math.max(0, ry));
    ctx.fillRect(0, ry + rh, cssW, Math.max(0, cssH - (ry + rh)));
    ctx.fillRect(0, ry, Math.max(0, rx), rh);
    ctx.fillRect(rx + rw, ry, Math.max(0, cssW - (rx + rw)), rh);

    // 8x8 Grid lines
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.42)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let i = 1; i < 8; i++) {
      const gx = rx + (rw * i) / 8;
      const gy = ry + (rh * i) / 8;
      ctx.moveTo(gx, ry);
      ctx.lineTo(gx, ry + rh);
      ctx.moveTo(rx, gy);
      ctx.lineTo(rx + rw, gy);
    }
    ctx.stroke();

    // Best move (#1) green arrow directly on mirrored board preview
    const topSuggestion = state.suggestions && state.suggestions[0];
    if (topSuggestion?.move?.from && topSuggestion?.move?.to) {
      drawPreviewArrow(ctx, topSuggestion.move.from, topSuggestion.move.to, rx, ry, rw, rh);
    }

    // Crisp ROI border
    const borderColor = state.screen.tracking ? '#22c55e' : '#38bdf8';
    ctx.strokeStyle = borderColor;
    ctx.lineWidth = 2;
    ctx.strokeRect(rx, ry, rw, rh);

    // Rank & File labels (a-h, 1-8) respecting state.flipped
    const sqW = rw / 8;
    const sqH = rh / 8;
    const fontSize = Math.max(8, Math.min(11, Math.floor(Math.min(sqW, sqH) * 0.34)));
    ctx.font = `700 ${fontSize}px Inter, system-ui, sans-serif`;
    ctx.textBaseline = 'top';

    for (let r = 0; r < 8; r++) {
      const rankLabel = state.flipped ? String(r + 1) : String(8 - r);
      const lx = rx + 2.5;
      const ly = ry + r * sqH + 2;
      ctx.fillStyle = 'rgba(2, 6, 23, 0.72)';
      ctx.fillRect(lx - 1, ly - 1, fontSize * 0.85, fontSize + 1);
      ctx.fillStyle = '#f8fafc';
      ctx.fillText(rankLabel, lx, ly);
    }

    ctx.textBaseline = 'bottom';
    for (let c = 0; c < 8; c++) {
      const fileLabel = state.flipped ? FILES[7 - c] : FILES[c];
      const lx = rx + (c + 1) * sqW - fontSize * 0.78;
      const ly = ry + rh - 1.5;
      ctx.fillStyle = 'rgba(2, 6, 23, 0.72)';
      ctx.fillRect(lx - 1.5, ly - fontSize, fontSize * 0.9, fontSize + 1);
      ctx.fillStyle = '#f8fafc';
      ctx.fillText(fileLabel, lx, ly);
    }

    // 4 Corner resize handles
    const corners = [
      { x: rx, y: ry },
      { x: rx + rw, y: ry },
      { x: rx, y: ry + rh },
      { x: rx + rw, y: ry + rh },
    ];
    for (const pt of corners) {
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, 5.5, 0, Math.PI * 2);
      ctx.fillStyle = '#f8fafc';
      ctx.fill();
      ctx.lineWidth = 2;
      ctx.strokeStyle = borderColor;
      ctx.stroke();
    }
  }

  ctx.restore();
}

function startPreviewLoop() {
  stopPreviewLoop();
  const loop = () => {
    if (!state.screen.sharing) {
      state.screen.rafId = null;
      return;
    }
    renderScreenPreviewFrame();
    state.screen.rafId = requestAnimationFrame(loop);
  };
  state.screen.rafId = requestAnimationFrame(loop);
}

function stopPreviewLoop() {
  if (state.screen.rafId !== null) {
    cancelAnimationFrame(state.screen.rafId);
    state.screen.rafId = null;
  }
}

// Interactive ROI drag & resize on preview canvas
function getCanvasLocalPoint(e) {
  const rect = els.screenPreviewCanvas.getBoundingClientRect();
  return {
    x: e.clientX - rect.left,
    y: e.clientY - rect.top,
  };
}

function hitTestRoi(cx, cy) {
  const r = getPreviewRoiCanvasRect();
  if (!r) return null;
  const hitRadius = 13;
  if (Math.hypot(cx - r.x, cy - r.y) <= hitRadius) return 'nw';
  if (Math.hypot(cx - (r.x + r.w), cy - r.y) <= hitRadius) return 'ne';
  if (Math.hypot(cx - r.x, cy - (r.y + r.h)) <= hitRadius) return 'sw';
  if (Math.hypot(cx - (r.x + r.w), cy - (r.y + r.h)) <= hitRadius) return 'se';
  if (cx >= r.x && cx <= r.x + r.w && cy >= r.y && cy <= r.y + r.h) return 'move';
  return null;
}

function cursorForRoiMode(mode) {
  if (mode === 'nw' || mode === 'se') return 'nwse-resize';
  if (mode === 'ne' || mode === 'sw') return 'nesw-resize';
  if (mode === 'move') return 'move';
  return 'default';
}

els.screenPreviewCanvas.addEventListener('pointerdown', (e) => {
  if (!state.screen.sharing || e.button !== 0) return;
  const pt = getCanvasLocalPoint(e);
  const mode = hitTestRoi(pt.x, pt.y);
  if (!mode) return;
  const startRoi = getRoiVideoPixels();
  if (!startRoi) return;

  e.preventDefault();
  try {
    els.screenPreviewCanvas.setPointerCapture(e.pointerId);
  } catch {
    // Ignore if pointer capture is unsupported
  }
  state.screen.roiDrag = {
    mode,
    startX: pt.x,
    startY: pt.y,
    startRoi,
  };
});

els.screenPreviewCanvas.addEventListener('pointermove', (e) => {
  if (!state.screen.sharing) return;
  const pt = getCanvasLocalPoint(e);

  if (!state.screen.roiDrag) {
    const hoverMode = hitTestRoi(pt.x, pt.y);
    els.screenPreviewCanvas.style.cursor = cursorForRoiMode(hoverMode);
    return;
  }

  const { mode, startX, startY, startRoi } = state.screen.roiDrag;
  const { drawRect, videoWidth: vw, videoHeight: vh } = state.screen;
  if (!drawRect.width || !drawRect.height || !vw || !vh) return;

  const dxVid = ((pt.x - startX) / drawRect.width) * vw;
  const dyVid = ((pt.y - startY) / drawRect.height) * vh;

  if (mode === 'move') {
    setRoiFromVideoPixels(startRoi.x + dxVid, startRoi.y + dyVid, startRoi.width);
    return;
  }

  // Keep ROI square while resizing from any of the 4 corners
  const s0 = startRoi.width;
  const right0 = startRoi.x + s0;
  const bottom0 = startRoi.y + s0;
  const minSide = Math.max(48, Math.min(vw, vh) * 0.12);

  if (mode === 'se') {
    const delta = (dxVid + dyVid) / 2;
    const maxSide = Math.min(vw - startRoi.x, vh - startRoi.y);
    const nextSide = Math.max(minSide, Math.min(maxSide, s0 + delta));
    setRoiFromVideoPixels(startRoi.x, startRoi.y, nextSide);
  } else if (mode === 'nw') {
    const delta = (-dxVid - dyVid) / 2;
    const maxSide = Math.min(right0, bottom0);
    const nextSide = Math.max(minSide, Math.min(maxSide, s0 + delta));
    setRoiFromVideoPixels(right0 - nextSide, bottom0 - nextSide, nextSide);
  } else if (mode === 'ne') {
    const delta = (dxVid - dyVid) / 2;
    const maxSide = Math.min(vw - startRoi.x, bottom0);
    const nextSide = Math.max(minSide, Math.min(maxSide, s0 + delta));
    setRoiFromVideoPixels(startRoi.x, bottom0 - nextSide, nextSide);
  } else if (mode === 'sw') {
    const delta = (-dxVid + dyVid) / 2;
    const maxSide = Math.min(right0, vh - startRoi.y);
    const nextSide = Math.max(minSide, Math.min(maxSide, s0 + delta));
    setRoiFromVideoPixels(right0 - nextSide, startRoi.y, nextSide);
  }
});

function finishRoiDrag() {
  if (!state.screen.roiDrag) return;
  state.screen.roiDrag = null;
  if (state.screen.sharing && (state.screen.tracking || state.screen.hasReference)) {
    syncTrackerAfterBoardChange({ silent: true });
  }
}

els.screenPreviewCanvas.addEventListener('pointerup', finishRoiDrag);
els.screenPreviewCanvas.addEventListener('pointercancel', finishRoiDrag);

function waitForFirstVideoFrame(video, timeoutMs = 2000) {
  return new Promise((resolve) => {
    if (!video) {
      resolve(false);
      return;
    }

    let settled = false;
    const finish = (ready) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      video.removeEventListener('loadeddata', onReady);
      video.removeEventListener('playing', onReady);
      if (ready) {
        requestAnimationFrame(() => resolve(true));
      } else {
        resolve(false);
      }
    };

    const onReady = () => {
      if (video.readyState >= 2 && video.videoWidth > 0 && video.videoHeight > 0) {
        finish(true);
      }
    };

    const timer = setTimeout(() => {
      finish(video.readyState >= 2 && video.videoWidth > 0 && video.videoHeight > 0);
    }, timeoutMs);

    if (video.readyState >= 2 && video.videoWidth > 0 && video.videoHeight > 0) {
      finish(true);
      return;
    }

    video.addEventListener('loadeddata', onReady);
    video.addEventListener('playing', onReady);
  });
}

function renderSourceCards(container, sources) {
  container.innerHTML = sources
    .map((src) => {
      const isScreen = src.type === 'screen';
      const badgeText = isScreen ? 'Màn hình' : 'Cửa sổ';
      const thumbHtml = src.thumbnail
        ? `<img class="source-thumb" src="${escapeHtml(src.thumbnail)}" alt="${escapeHtml(src.name)}" loading="lazy" />`
        : `<div class="source-thumb-fallback" aria-hidden="true">${isScreen ? '🖥' : '🪟'}</div>`;
      return `
        <button type="button" class="source-card" data-source-id="${escapeHtml(src.id)}" title="${escapeHtml(src.name)}">
          <div class="source-thumb-wrap">${thumbHtml}</div>
          <div class="source-card-meta">
            <span class="source-type-badge${isScreen ? ' is-screen' : ''}">${badgeText}</span>
            <span class="source-name">${escapeHtml(src.name)}</span>
          </div>
        </button>
      `;
    })
    .join('');
}

async function loadDesktopCaptureSources() {
  if (!desktopAPI) return;

  els.sourcePickerLoading.classList.remove('hidden');
  els.sourcePickerError.classList.add('hidden');
  els.sourcePickerEmpty.classList.add('hidden');
  els.sourceScreensSection.classList.add('hidden');
  els.sourceWindowsSection.classList.add('hidden');
  els.sourceScreensGrid.innerHTML = '';
  els.sourceWindowsGrid.innerHTML = '';
  els.btnSourceRefresh.disabled = true;

  try {
    const sources = await desktopAPI.listCaptureSources();
    const list = Array.isArray(sources) ? sources : [];
    const screens = list.filter((s) => s.type === 'screen');
    const windows = list.filter((s) => s.type !== 'screen');

    if (screens.length === 0 && windows.length === 0) {
      els.sourcePickerEmpty.classList.remove('hidden');
      return;
    }

    if (screens.length > 0) {
      renderSourceCards(els.sourceScreensGrid, screens);
      els.sourceScreensSection.classList.remove('hidden');
    }

    if (windows.length > 0) {
      renderSourceCards(els.sourceWindowsGrid, windows);
      els.sourceWindowsSection.classList.remove('hidden');
    }
  } catch (err) {
    els.sourcePickerError.textContent = `Không thể tải danh sách màn hình / cửa sổ: ${err?.message || 'Lỗi không xác định'}`;
    els.sourcePickerError.classList.remove('hidden');
    console.error(err);
  } finally {
    els.sourcePickerLoading.classList.add('hidden');
    els.btnSourceRefresh.disabled = false;
  }
}

function openSourcePickerModal() {
  if (!desktopAPI || !els.sourcePickerModal) return;
  state.screen.sourcePickerOpen = true;
  state.screen.selectingSource = false;
  els.sourcePickerModal.classList.remove('hidden');
  loadDesktopCaptureSources();
}

function closeSourcePickerModal() {
  if (!els.sourcePickerModal) return;
  state.screen.sourcePickerOpen = false;
  state.screen.selectingSource = false;
  els.sourcePickerModal.classList.add('hidden');
}

async function handleSelectCaptureSource(sourceId) {
  if (!desktopAPI || !sourceId || state.screen.selectingSource) return;
  state.screen.selectingSource = true;
  try {
    await desktopAPI.selectCaptureSource(sourceId);
    closeSourcePickerModal();
    await startScreenShare({ fromDesktopPicker: true });
  } catch (err) {
    state.screen.selectingSource = false;
    setScreenStatus('error', 'Không thể chọn nguồn màn hình');
    showToast(`Lỗi khi chọn nguồn chia sẻ: ${err?.message || 'Không xác định'}`);
    console.error(err);
  }
}

async function startScreenShare({ fromDesktopPicker = false } = {}) {
  if (!navigator.mediaDevices || typeof navigator.mediaDevices.getDisplayMedia !== 'function') {
    setScreenStatus('error', 'Trình duyệt không hỗ trợ chia sẻ màn hình');
    showToast('Trình duyệt không hỗ trợ getDisplayMedia. Hãy dùng Chrome, Edge hoặc Firefox bản mới.');
    return;
  }

  try {
    const mediaConstraints = fromDesktopPicker || isDesktopApp
      ? { video: true, audio: false }
      : { video: { cursor: 'never' }, audio: false };
    const stream = await navigator.mediaDevices.getDisplayMedia(mediaConstraints);

    // Clean up any existing stream before attaching new one
    if (state.screen.stream) {
      stopScreenShare({ fromTrackEnded: false });
    }

    state.screen.stream = stream;
    state.screen.sharing = true;
    state.screen.hasReference = false;
    state.screen.roi = null;
    els.screenVideo.srcObject = stream;

    const videoTrack = stream.getVideoTracks()[0];
    if (videoTrack) {
      videoTrack.addEventListener('ended', () => {
        stopScreenShare({ fromTrackEnded: true });
      });
    }

    await els.screenVideo.play().catch(() => {});

    if (els.screenVideo.videoWidth && els.screenVideo.videoHeight) {
      state.screen.videoWidth = els.screenVideo.videoWidth;
      state.screen.videoHeight = els.screenVideo.videoHeight;
      initDefaultRoi(els.screenVideo.videoWidth, els.screenVideo.videoHeight);
    }

    tracker.setFlipped(state.flipped);
    tracker.reset();
    setScreenStatus('ready', 'Đã kết nối màn hình — Căn chỉnh khung 8×8');
    startPreviewLoop();
    renderScreenControls();

    if (isDesktopApp) {
      const frameReady = await waitForFirstVideoFrame(els.screenVideo, 2200);
      if (frameReady && state.screen.sharing && state.screen.stream === stream) {
        const autoDetected = handleScreenAutoDetect({ silentIfNotFound: true });
        if (!autoDetected) {
          showToast('Đã kết nối màn hình! Kéo khung 8×8 hoặc nhấn "Tự động tìm bàn cờ".');
        }
      } else if (state.screen.sharing && state.screen.stream === stream) {
        showToast('Đã kết nối màn hình! Kéo khung 8×8 hoặc nhấn "Tự động tìm bàn cờ".');
      }
    } else {
      showToast('Đã kết nối màn hình! Kéo khung 8×8 hoặc nhấn "Tự động tìm bàn cờ".');
    }
  } catch (err) {
    if (err && (err.name === 'NotAllowedError' || err.name === 'AbortError')) {
      showToast('Đã hủy chọn màn hình.');
    } else {
      setScreenStatus('error', 'Không thể chia sẻ màn hình');
      showToast(`Lỗi chia sẻ màn hình: ${err?.message || 'Không xác định'}`);
    }
  }
}

function stopScreenShare({ fromTrackEnded = false } = {}) {
  stopScreenTracking({ silent: true });
  stopPreviewLoop();

  if (state.screen.stream) {
    for (const track of state.screen.stream.getTracks()) {
      try {
        track.stop();
      } catch {
        // Ignore
      }
    }
    state.screen.stream = null;
  }

  if (els.screenVideo) {
    els.screenVideo.srcObject = null;
  }

  state.screen.sharing = false;
  state.screen.hasReference = false;
  state.screen.consecutiveMismatchCount = 0;
  state.screen.roiDrag = null;
  state.screen.videoWidth = 0;
  state.screen.videoHeight = 0;
  tracker.reset();

  setScreenStatus('idle', 'Chưa chia sẻ màn hình');
  renderScreenPreviewFrame();
  renderScreenControls();

  if (fromTrackEnded) {
    showToast('Đã dừng chia sẻ màn hình.');
  }
}

function handleScreenAutoDetect({ silentIfNotFound = false } = {}) {
  const captured = captureVideoImageData();
  if (!captured) {
    if (!silentIfNotFound) {
      showToast('Chưa có khung hình từ màn hình chia sẻ.');
    }
    return false;
  }

  const detected = autoDetectBoardRoi(captured.imageData);
  if (!detected || detected.width < 24 || detected.height < 24) {
    if (!silentIfNotFound) {
      showToast('Không tìm thấy bàn cờ tự động — hãy kéo khung 8×8 thủ công.');
    }
    return false;
  }

  const side = Math.min(detected.width, detected.height);
  const cx = detected.x + detected.width / 2;
  const cy = detected.y + detected.height / 2;
  const sx = Math.max(0, Math.min(captured.width - side, cx - side / 2));
  const sy = Math.max(0, Math.min(captured.height - side, cy - side / 2));

  state.screen.roi = {
    x: sx / captured.width,
    y: sy / captured.height,
    w: side / captured.width,
    h: side / captured.height,
  };

  if (state.screen.tracking || state.screen.hasReference) {
    syncTrackerAfterBoardChange({ silent: true });
  }
  setScreenStatus('ready', 'Đã tự động căn chỉnh khung bàn cờ');
  showToast('Đã tự động tìm và căn chỉnh khung bàn cờ!');
  return true;
}

function handleScreenCalibrate() {
  const frame = captureCurrentFrameFeatures();
  if (!frame) {
    showToast('Chưa có khung hình để hiệu chuẩn.');
    return;
  }

  tracker.setFlipped(state.flipped);
  const res = tracker.calibrateFromStartPosition(frame.features);
  if (!res || !res.ok) {
    showToast('Hiệu chuẩn thất bại — kiểm tra lại khung 8×8 trên màn hình.');
    return;
  }

  try {
    const exported = tracker.exportTemplates();
    localStorage.setItem(VISION_TEMPLATES_KEY, JSON.stringify(exported));
  } catch (err) {
    console.warn('Không thể lưu mẫu hiệu chuẩn vào localStorage:', err);
  }

  cancelAsyncWork();
  closePromotionModal();
  game.reset();
  clearSelection();
  clearSuggestions();
  state.evalCp = 0;
  state.mateIn = null;
  state.evalBeforeLastMove = null;
  state.lastMoveQuality = null;
  els.fenError.classList.add('hidden');

  tracker.setReferenceFrame(frame.features);
  state.screen.hasReference = true;
  state.screen.consecutiveMismatchCount = 0;
  state.screen.lastMatchedUntil = performance.now() + 2400;
  setScreenStatus('matched', 'Đã hiệu chuẩn thế cờ ban đầu');
  renderAll();
  showToast(`Đã hiệu chuẩn bộ quân cờ (${res.pieceCount || 12} mẫu) và đặt lại thế ban đầu!`);
}

function handleScreenSyncReference({ silent = false } = {}) {
  const frame = captureCurrentFrameFeatures();
  if (!frame) {
    if (!silent) showToast('Chưa có khung hình để đặt mốc.');
    return false;
  }
  tracker.setFlipped(state.flipped);
  tracker.setReferenceFrame(frame.features);
  state.screen.hasReference = true;
  state.screen.consecutiveMismatchCount = 0;
  if (!silent) {
    if (!state.screen.tracking) {
      setScreenStatus('ready', 'Đã đặt mốc khung hình hiện tại');
    }
    showToast('Đã đặt mốc khung hình hiện tại!');
  }
  return true;
}

function syncTrackerAfterBoardChange({ silent = true } = {}) {
  if (!state.screen.sharing) {
    tracker.reset();
    state.screen.hasReference = false;
    return;
  }
  handleScreenSyncReference({ silent });
}

function inferCastlingRightsFromPlacement(fenPlacement) {
  const ranks = String(fenPlacement || '').split('/');
  if (ranks.length !== 8) return '-';
  const expandRank = (rankStr) => {
    const out = [];
    for (const ch of rankStr) {
      if (ch >= '1' && ch <= '8') {
        for (let i = 0; i < Number(ch); i++) out.push(null);
      } else {
        out.push(ch);
      }
    }
    return out;
  };
  const rank8 = expandRank(ranks[0]);
  const rank1 = expandRank(ranks[7]);
  let rights = '';
  if (rank1[4] === 'K') {
    if (rank1[7] === 'R') rights += 'K';
    if (rank1[0] === 'R') rights += 'Q';
  }
  if (rank8[4] === 'k') {
    if (rank8[7] === 'r') rights += 'k';
    if (rank8[0] === 'r') rights += 'q';
  }
  return rights || '-';
}

function handleScreenRecognizeFullBoard() {
  if (!tracker.hasTemplates()) {
    showToast('Chưa hiệu chuẩn! Hãy nhấn "Hiệu chuẩn (Thế ban đầu)" trước.');
    return;
  }

  const frame = captureCurrentFrameFeatures();
  if (!frame) {
    showToast('Chưa có khung hình để nhận diện.');
    return;
  }

  tracker.setFlipped(state.flipped);
  const res = tracker.recognizeFullBoard(frame.features);
  if (!res || !res.ok || !res.fenPlacement) {
    showToast(res?.error || 'Không thể nhận diện toàn bàn cờ.');
    return;
  }

  const turn = game.getTurn();
  const castling = inferCastlingRightsFromPlacement(res.fenPlacement);
  const fullFen = `${res.fenPlacement} ${turn} ${castling} - 0 1`;

  const loaded = game.loadFen(fullFen);
  if (!loaded || !loaded.ok) {
    showToast(`Thế cờ nhận diện chưa hợp lệ: ${loaded?.error || 'Kiểm tra lại khung 8×8'}`);
    return;
  }

  cancelAsyncWork();
  closePromotionModal();
  clearSelection();
  clearSuggestions();
  state.evalCp = 0;
  state.mateIn = null;
  state.evalBeforeLastMove = null;
  state.lastMoveQuality = null;
  els.fenError.classList.add('hidden');

  tracker.setReferenceFrame(frame.features);
  state.screen.hasReference = true;
  state.screen.consecutiveMismatchCount = 0;
  const confPct = Math.round((res.confidence ?? 0) * 100);
  state.screen.lastMatchedUntil = performance.now() + 2500;
  setScreenStatus('matched', `Đã nhận diện toàn bàn cờ (${confPct}%)`);
  renderAll();
  showToast(`Đã nhận diện toàn bàn cờ (độ tin cậy ${confPct}%).`);

  if (!game.getStatus().isOver) {
    runAnalysis({ checkBlunder: false });
  }
}

function inferTurnFromBoardDiff(prevBoard, nextBoard, currentTurn) {
  let whiteAppeared = 0;
  let blackAppeared = 0;
  let whiteVacated = 0;
  let blackVacated = 0;

  for (let r = 0; r < 8; r++) {
    for (let c = 0; c < 8; c++) {
      const a = prevBoard?.[r]?.[c] || null;
      const b = nextBoard?.[r]?.[c] || null;
      const aCode = a ? a.color + a.type : null;
      const bCode = b ? b.color + b.type : null;
      if (aCode === bCode) continue;

      if (b && b.color === 'w') whiteAppeared++;
      else if (b && b.color === 'b') blackAppeared++;

      if (a && !b) {
        if (a.color === 'w') whiteVacated++;
        else if (a.color === 'b') blackVacated++;
      }
    }
  }

  const whiteActive = whiteAppeared > 0 || whiteVacated > 0;
  const blackActive = blackAppeared > 0 || blackVacated > 0;

  if (whiteActive && !blackActive) return 'b';
  if (blackActive && !whiteActive) return 'w';
  if (whiteActive && blackActive) return currentTurn;
  return currentTurn === 'w' ? 'b' : 'w';
}

function attemptAutoFullBoardResync(features) {
  if (!tracker.hasTemplates()) return false;
  tracker.setFlipped(state.flipped);
  const res = tracker.recognizeFullBoard(features);
  if (!res || !res.ok || !res.fenPlacement || !Array.isArray(res.board)) {
    return false;
  }
  if ((res.confidence ?? 0) < 0.65) {
    return false;
  }

  // Validate exactly one white king and one black king
  let wKings = 0;
  let bKings = 0;
  for (let r = 0; r < 8; r++) {
    for (let c = 0; c < 8; c++) {
      const cell = res.board[r][c];
      if (cell?.type === 'k') {
        if (cell.color === 'w') wKings++;
        else if (cell.color === 'b') bKings++;
      }
    }
  }
  if (wKings !== 1 || bKings !== 1) {
    return false;
  }

  const currentPlacement = game.toFen().split(' ')[0];
  if (res.fenPlacement === currentPlacement) {
    // Board already matches screen; refresh stale reference frame
    tracker.setReferenceFrame(features);
    state.screen.hasReference = true;
    state.screen.consecutiveMismatchCount = 0;
    return true;
  }

  // Reject transient mid-drag states where only 1 square changed (a piece lifted off the board)
  const prevBoard = game.getBoard();
  let changedSqCount = 0;
  for (let r = 0; r < 8; r++) {
    for (let c = 0; c < 8; c++) {
      const a = prevBoard?.[r]?.[c] || null;
      const b = res.board?.[r]?.[c] || null;
      const aCode = a ? a.color + a.type : null;
      const bCode = b ? b.color + b.type : null;
      if (aCode !== bCode) changedSqCount++;
    }
  }
  if (changedSqCount < 2) {
    return false;
  }

  const inferredTurn = inferTurnFromBoardDiff(prevBoard, res.board, game.getTurn());
  const castling = inferCastlingRightsFromPlacement(res.fenPlacement);
  const fullFen = `${res.fenPlacement} ${inferredTurn} ${castling} - 0 1`;

  const loaded = game.loadFen(fullFen);
  if (!loaded || !loaded.ok) {
    return false;
  }

  cancelAsyncWork();
  closePromotionModal();
  clearSelection();
  clearSuggestions();
  state.evalCp = 0;
  state.mateIn = null;
  state.evalBeforeLastMove = null;
  state.lastMoveQuality = null;
  els.fenError.classList.add('hidden');

  tracker.setReferenceFrame(features);
  state.screen.hasReference = true;
  state.screen.consecutiveMismatchCount = 0;
  const confPct = Math.round((res.confidence ?? 0) * 100);
  state.screen.lastMatchedUntil = performance.now() + 2600;
  setScreenStatus('matched', `Đã tự động đồng bộ bàn cờ (${confPct}%)`);
  renderAll();

  if (!game.getStatus().isOver) {
    runAnalysis({ checkBlunder: false });
  }
  return true;
}

function pollScreenFrame() {
  const sc = state.screen;
  if (!sc.sharing || !sc.tracking || state.mode !== 'screen') return;

  const gStatus = game.getStatus();
  if (gStatus.isOver) {
    setScreenStatus('ready', 'Ván cờ đã kết thúc');
    return;
  }

  const now = performance.now();
  if (sc.lastPollTs > 0) {
    const dt = (now - sc.lastPollTs) / 1000;
    if (dt > 0.05) {
      const instFps = 1 / dt;
      sc.lastFps = sc.lastFps > 0 ? sc.lastFps * 0.7 + instFps * 0.3 : instFps;
    }
  }
  sc.lastPollTs = now;

  const frame = captureCurrentFrameFeatures();
  if (!frame) return;

  if (!sc.hasReference) {
    tracker.setFlipped(state.flipped);
    tracker.setReferenceFrame(frame.features);
    sc.hasReference = true;
    sc.consecutiveMismatchCount = 0;
    return;
  }

  const result = tracker.detectMove(frame.features, game);
  if (!result) return;

  const matchedMoves =
    result.status === 'matched'
      ? Array.isArray(result.moves) && result.moves.length > 0
        ? result.moves
        : result.move
          ? [result.move]
          : []
      : [];

  if (result.status === 'matched' && matchedMoves.length > 0) {
    sc.consecutiveMismatchCount = 0;
    const isRevised = Boolean(result.revised && result.undoCount > 0);
    if (isRevised) {
      for (let u = 0; u < result.undoCount; u++) {
        if (game.canUndo()) {
          game.undo();
        }
      }
    }

    const moverColor = game.getTurn();
    state.evalBeforeLastMove = {
      cp: state.evalCp,
      mateIn: state.mateIn,
      moverColor,
    };
    state.lastMoveQuality = null;

    const executedMoves = [];
    for (const m of matchedMoves) {
      if (!m || !m.from || !m.to) break;
      const executed = game.makeMove({
        from: m.from,
        to: m.to,
        promotion: m.promotion || undefined,
      });
      if (!executed) break;
      executedMoves.push(executed);
    }

    if (executedMoves.length > 0) {
      cancelAsyncWork();
      clearSelection();
      clearSuggestions();
      els.fenError.classList.add('hidden');

      const nextStatus = game.getStatus();
      sound.playForMove(executedMoves[executedMoves.length - 1], nextStatus);

      const confPct = Math.round((result.confidence ?? 0) * 100);
      const sanLabel = executedMoves.map((m) => m.san).join(' → ');
      sc.lastMatchedUntil = performance.now() + 2600;
      const prefix = isRevised ? 'Đã hiệu chỉnh' : 'Đã nhận diện';
      setScreenStatus('matched', `${prefix}: ${sanLabel} (${confPct}%)`);
      renderAll();

      if (!nextStatus.isOver) {
        runAnalysis({ checkBlunder: executedMoves.length === 1 });
      } else {
        maybeAutoLearnFinishedGame();
      }
    }
  } else if (result.status === 'unstable') {
    setScreenStatus('warn', 'Đang chờ nước đi ổn định...');
  } else if (result.status === 'ambiguous' || result.status === 'no_match') {
    sc.consecutiveMismatchCount = (sc.consecutiveMismatchCount || 0) + 1;
    if (sc.consecutiveMismatchCount >= 5 && tracker.hasTemplates()) {
      if (attemptAutoFullBoardResync(frame.features)) {
        return;
      }
    }
    if (result.status === 'ambiguous') {
      setScreenStatus('warn', 'Nước đi mơ hồ — đang chờ khung ổn định...');
    } else {
      setScreenStatus('warn', 'Chưa khớp nước hợp lệ — kiểm tra khung hoặc đặt mốc');
    }
  } else if (result.status === 'unchanged') {
    sc.consecutiveMismatchCount = 0;
    if (now > sc.lastMatchedUntil) {
      const fpsLabel = sc.lastFps > 0 ? `${sc.lastFps.toFixed(1)} FPS` : '...';
      setScreenStatus('tracking', `Đang theo dõi (${fpsLabel})...`);
    }
  }
}

function startScreenTracking() {
  if (!state.screen.sharing) {
    showToast('Hãy chọn màn hình / cửa sổ trước.');
    return;
  }

  tracker.setFlipped(state.flipped);
  if (!state.screen.hasReference) {
    handleScreenSyncReference({ silent: true });
  }

  state.screen.tracking = true;
  state.screen.consecutiveMismatchCount = 0;
  state.screen.lastPollTs = performance.now();
  state.screen.lastFps = 0;
  setScreenStatus('tracking', 'Đang theo dõi...');

  clearInterval(state.screen.pollTimer);
  state.screen.pollTimer = setInterval(pollScreenFrame, TRACK_POLL_MS);
  renderScreenControls();

  if (!game.getStatus().isOver && state.suggestions.length === 0) {
    runAnalysis({ checkBlunder: false });
  }
}

function stopScreenTracking({ silent = false } = {}) {
  if (state.screen.pollTimer !== null) {
    clearInterval(state.screen.pollTimer);
    state.screen.pollTimer = null;
  }
  state.screen.tracking = false;
  if (!silent && state.screen.sharing) {
    setScreenStatus('ready', 'Đã tạm dừng theo dõi');
  }
  renderScreenControls();
}

function toggleScreenTracking() {
  if (state.screen.tracking) {
    stopScreenTracking({ silent: false });
  } else {
    startScreenTracking();
  }
}

// Desktop Always-On-Top & Source Picker UI Bindings
if (els.btnAlwaysOnTop) {
  els.btnAlwaysOnTop.addEventListener('click', async () => {
    if (!desktopAPI) return;
    try {
      const next = await desktopAPI.setAlwaysOnTop(!state.alwaysOnTop);
      state.alwaysOnTop = Boolean(next);
      renderAlwaysOnTopButton();
      showToast(state.alwaysOnTop ? 'Đã ghim cửa sổ luôn nổi trên cùng.' : 'Đã bỏ ghim cửa sổ.');
    } catch (err) {
      showToast('Không thể thay đổi trạng thái ghim cửa sổ.');
      console.error(err);
    }
  });
}

if (els.sourcePickerBackdrop) {
  els.sourcePickerBackdrop.addEventListener('click', closeSourcePickerModal);
}
if (els.btnSourceClose) {
  els.btnSourceClose.addEventListener('click', closeSourcePickerModal);
}
if (els.btnSourceRefresh) {
  els.btnSourceRefresh.addEventListener('click', loadDesktopCaptureSources);
}
if (els.sourcePickerModal) {
  els.sourcePickerModal.addEventListener('click', (e) => {
    const card = e.target.closest('.source-card');
    if (!card) return;
    const sourceId = card.dataset.sourceId;
    if (sourceId) {
      handleSelectCaptureSource(sourceId);
    }
  });
}

// Screen Tracker UI Bindings
els.btnScreenShare.addEventListener('click', () => {
  if (isDesktopApp) {
    openSourcePickerModal();
  } else {
    startScreenShare();
  }
});
els.btnScreenStop.addEventListener('click', () => stopScreenShare({ fromTrackEnded: false }));
els.btnScreenAutodetect.addEventListener('click', () => handleScreenAutoDetect());
els.btnScreenToggleTrack.addEventListener('click', toggleScreenTracking);
els.btnScreenCalibrate.addEventListener('click', handleScreenCalibrate);
els.btnScreenSyncRef.addEventListener('click', () => handleScreenSyncReference({ silent: false }));
els.btnScreenRecognize.addEventListener('click', handleScreenRecognizeFullBoard);

els.screenOrientationSelector.addEventListener('click', (e) => {
  const btn = e.target.closest('.seg-btn');
  if (!btn) return;
  const nextFlipped = btn.dataset.flipped === 'true';
  if (nextFlipped !== state.flipped) {
    setBoardFlipped(nextFlipped);
  }
});

// NN GPU Engine UI Bindings
if (els.selectAiEngine) {
  els.selectAiEngine.addEventListener('change', () => {
    const nextEngine = els.selectAiEngine.value === 'js-cpu' ? 'js-cpu' : 'nn-cuda';
    state.nn.selectedEngine = nextEngine;
    renderNnPanel();
    if (nextEngine === 'nn-cuda' && !state.nn.online) {
      showToast('Server NN chưa bật — sẽ tự động dùng JS CPU cho đến khi server sẵn sàng.');
    }
    if (!game.getStatus().isOver && (state.mode === 'assist' || state.mode === 'screen')) {
      runAnalysis({ checkBlunder: false });
    }
  });
}

if (els.btnNnSelfplay) {
  els.btnNnSelfplay.addEventListener('click', () => {
    handleNnSelfplay();
  });
}

if (els.btnNnLearnGame) {
  els.btnNnLearnGame.addEventListener('click', () => {
    learnCurrentGame({ automatic: false });
  });
}

window.addEventListener('beforeunload', () => {
  stopScreenShare({ fromTrackEnded: false });
  if (state.nn.healthTimer !== null) {
    clearTimeout(state.nn.healthTimer);
    state.nn.healthTimer = null;
  }
});

// Desktop startup sync
if (isDesktopApp) {
  tracker.setFlipped(state.flipped);
  if (typeof desktopAPI.getAlwaysOnTop === 'function') {
    desktopAPI
      .getAlwaysOnTop()
      .then((flag) => {
        state.alwaysOnTop = Boolean(flag);
        renderAlwaysOnTopButton();
      })
      .catch(() => {});
  }
}

// Initial Render & NN Server Health Polling
renderAll();
pollNnHealth();
