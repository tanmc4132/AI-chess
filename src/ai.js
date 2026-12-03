import { ChessGame, idxToSquare } from './rules.js';

const MATE_SCORE = 100000;
const MATE_THRESHOLD = MATE_SCORE - 1000;
const INF = 1000000;

const PIECE_VALUES = {
  p: 100,
  n: 320,
  b: 330,
  r: 500,
  q: 900,
  k: 20000,
};

// Piece-Square Tables (from White's perspective: row 0 = rank 8, row 7 = rank 1)
const PST_P = [
   0,  0,  0,  0,  0,  0,  0,  0,
  50, 50, 50, 50, 50, 50, 50, 50,
  10, 10, 20, 30, 30, 20, 10, 10,
   5,  5, 10, 27, 27, 10,  5,  5,
   0,  0,  0, 24, 24,  0,  0,  0,
   5, -5,-10,  0,  0,-10, -5,  5,
   5, 10, 10,-22,-22, 10, 10,  5,
   0,  0,  0,  0,  0,  0,  0,  0,
];

const PST_N = [
 -50,-40,-30,-30,-30,-30,-40,-50,
 -40,-20,  0,  0,  0,  0,-20,-40,
 -30,  0, 10, 15, 15, 10,  0,-30,
 -30,  5, 15, 20, 20, 15,  5,-30,
 -30,  0, 15, 20, 20, 15,  0,-30,
 -30,  5, 10, 15, 15, 10,  5,-30,
 -40,-20,  0,  5,  5,  0,-20,-40,
 -50,-40,-30,-30,-30,-30,-40,-50,
];

const PST_B = [
 -20,-10,-10,-10,-10,-10,-10,-20,
 -10,  0,  0,  0,  0,  0,  0,-10,
 -10,  0,  5, 10, 10,  5,  0,-10,
 -10,  5,  5, 10, 10,  5,  5,-10,
 -10,  0, 10, 10, 10, 10,  0,-10,
 -10, 10, 10, 10, 10, 10, 10,-10,
 -10,  5,  0,  0,  0,  0,  5,-10,
 -20,-10,-10,-10,-10,-10,-10,-20,
];

const PST_R = [
   0,  0,  0,  0,  0,  0,  0,  0,
   5, 10, 10, 10, 10, 10, 10,  5,
  -5,  0,  0,  0,  0,  0,  0, -5,
  -5,  0,  0,  0,  0,  0,  0, -5,
  -5,  0,  0,  0,  0,  0,  0, -5,
  -5,  0,  0,  0,  0,  0,  0, -5,
  -5,  0,  0,  0,  0,  0,  0, -5,
   0,  0,  0,  5,  5,  0,  0,  0,
];

const PST_Q = [
 -20,-10,-10, -5, -5,-10,-10,-20,
 -10,  0,  0,  0,  0,  0,  0,-10,
 -10,  0,  5,  5,  5,  5,  0,-10,
  -5,  0,  5,  5,  5,  5,  0, -5,
   0,  0,  5,  5,  5,  5,  0, -5,
 -10,  5,  5,  5,  5,  5,  0,-10,
 -10,  0,  5,  0,  0,  0,  0,-10,
 -20,-10,-10, -5, -5,-10,-10,-20,
];

const PST_K_MG = [
 -30,-40,-40,-50,-50,-40,-40,-30,
 -30,-40,-40,-50,-50,-40,-40,-30,
 -30,-40,-40,-50,-50,-40,-40,-30,
 -30,-40,-40,-50,-50,-40,-40,-30,
 -20,-30,-30,-40,-40,-30,-30,-20,
 -10,-20,-20,-20,-20,-20,-20,-10,
  20, 20,  0,  0,  0,  0, 20, 20,
  20, 30, 10,  0,  0, 10, 30, 20,
];

const PST_K_EG = [
 -50,-40,-30,-20,-20,-30,-40,-50,
 -30,-20,-10,  0,  0,-10,-20,-30,
 -30,-10, 20, 30, 30, 20,-10,-30,
 -30,-10, 30, 40, 40, 30,-10,-30,
 -30,-10, 30, 40, 40, 30,-10,-30,
 -30,-10, 20, 30, 30, 20,-10,-30,
 -30,-30,  0,  0,  0,  0,-30,-30,
 -50,-30,-30,-30,-30,-30,-30,-50,
];

const PST = { p: PST_P, n: PST_N, b: PST_B, r: PST_R, q: PST_Q };

const CENTER_SQUARES = new Set([27, 28, 35, 36]); // d5, e5, d4, e4
const EXTENDED_CENTER = new Set([18, 19, 20, 21, 26, 29, 34, 37, 42, 43, 44, 45]);

function mirrorIdx(idx) {
  return (7 - (idx >> 3)) * 8 + (idx & 7);
}

/**
 * Static board evaluation in centipawns from White's perspective.
 */
export function evaluateBoard(game) {
  const board = game.board;
  let score = 0;

  let wBishops = 0;
  let bBishops = 0;
  let nonPawnMaterial = 0;

  const wPawnFiles = new Int8Array(8);
  const bPawnFiles = new Int8Array(8);
  const wPawns = [];
  const bPawns = [];

  for (let i = 0; i < 64; i++) {
    const p = board[i];
    if (!p) continue;
    const val = PIECE_VALUES[p.type];
    const isWhite = p.color === 'w';
    const pstIdx = isWhite ? i : mirrorIdx(i);

    if (p.type === 'p') {
      const col = i & 7;
      if (isWhite) {
        score += val + PST_P[pstIdx];
        wPawnFiles[col]++;
        wPawns.push(i);
      } else {
        score -= val + PST_P[pstIdx];
        bPawnFiles[col]++;
        bPawns.push(i);
      }
    } else if (p.type === 'k') {
      // King PST handled below with game phase
    } else {
      nonPawnMaterial += val;
      const pstBonus = PST[p.type][pstIdx];
      let mobBonus = 0;

      // Lightweight center control & mobility heuristic
      if (CENTER_SQUARES.has(i)) mobBonus += 8;
      else if (EXTENDED_CENTER.has(i)) mobBonus += 4;

      if (p.type === 'b') {
        if (isWhite) wBishops++;
        else bBishops++;
      } else if (p.type === 'r') {
        // Rook on 7th rank bonus
        const r = i >> 3;
        if (isWhite && r === 1) mobBonus += 20;
        if (!isWhite && r === 6) mobBonus += 20;
      }

      if (isWhite) {
        score += val + pstBonus + mobBonus;
      } else {
        score -= val + pstBonus + mobBonus;
      }
    }
  }

  // Bishop pair bonus
  if (wBishops >= 2) score += 30;
  if (bBishops >= 2) score -= 30;

  // Game phase (0 = endgame, 1 = middlegame)
  const phase = Math.min(1, nonPawnMaterial / 5200);

  // Tapered King PST
  const wkIdx = game.kingSquares.w;
  const bkIdx = mirrorIdx(game.kingSquares.b);
  score += Math.round(PST_K_MG[wkIdx] * phase + PST_K_EG[wkIdx] * (1 - phase));
  score -= Math.round(PST_K_MG[bkIdx] * phase + PST_K_EG[bkIdx] * (1 - phase));

  // King safety: pawn shield in middlegame
  if (phase > 0.35) {
    const wKr = wkIdx >> 3;
    const wKc = wkIdx & 7;
    if (wKr === 7 && (wKc >= 5 || wKc <= 2)) {
      let shield = 0;
      for (let dc = -1; dc <= 1; dc++) {
        const fc = wKc + dc;
        if (fc < 0 || fc > 7) continue;
        const p1 = board[6 * 8 + fc];
        const p2 = board[5 * 8 + fc];
        if (p1 && p1.color === 'w' && p1.type === 'p') shield += 12;
        else if (p2 && p2.color === 'w' && p2.type === 'p') shield += 6;
        else shield -= 10;
      }
      score += Math.round(shield * phase);
    }

    const bKr = game.kingSquares.b >> 3;
    const bKc = game.kingSquares.b & 7;
    if (bKr === 0 && (bKc >= 5 || bKc <= 2)) {
      let shield = 0;
      for (let dc = -1; dc <= 1; dc++) {
        const fc = bKc + dc;
        if (fc < 0 || fc > 7) continue;
        const p1 = board[1 * 8 + fc];
        const p2 = board[2 * 8 + fc];
        if (p1 && p1.color === 'b' && p1.type === 'p') shield += 12;
        else if (p2 && p2.color === 'b' && p2.type === 'p') shield += 6;
        else shield -= 10;
      }
      score -= Math.round(shield * phase);
    }
  }

  // Pawn structure: doubled, isolated, passed pawns & rook on open/semi-open file
  for (let f = 0; f < 8; f++) {
    if (wPawnFiles[f] > 1) score -= 12 * (wPawnFiles[f] - 1);
    if (bPawnFiles[f] > 1) score += 12 * (bPawnFiles[f] - 1);

    if (wPawnFiles[f] > 0) {
      const hasNeighbor = (f > 0 && wPawnFiles[f - 1] > 0) || (f < 7 && wPawnFiles[f + 1] > 0);
      if (!hasNeighbor) score -= 12 * wPawnFiles[f];
    }
    if (bPawnFiles[f] > 0) {
      const hasNeighbor = (f > 0 && bPawnFiles[f - 1] > 0) || (f < 7 && bPawnFiles[f + 1] > 0);
      if (!hasNeighbor) score += 12 * bPawnFiles[f];
    }
  }

  // Passed pawns
  const passedBonus = [0, 60, 40, 25, 15, 10, 5, 0];
  for (let i = 0; i < wPawns.length; i++) {
    const idx = wPawns[i];
    const r = idx >> 3;
    const c = idx & 7;
    let passed = true;
    for (let j = 0; j < bPawns.length; j++) {
      const bIdx = bPawns[j];
      const br = bIdx >> 3;
      const bc = bIdx & 7;
      if (br < r && Math.abs(bc - c) <= 1) {
        passed = false;
        break;
      }
    }
    if (passed) score += passedBonus[r];
  }
  for (let i = 0; i < bPawns.length; i++) {
    const idx = bPawns[i];
    const r = idx >> 3;
    const c = idx & 7;
    let passed = true;
    for (let j = 0; j < wPawns.length; j++) {
      const wIdx = wPawns[j];
      const wr = wIdx >> 3;
      const wc = wIdx & 7;
      if (wr > r && Math.abs(wc - c) <= 1) {
        passed = false;
        break;
      }
    }
    if (passed) score -= passedBonus[7 - r];
  }

  // Rooks on open / semi-open files
  for (let i = 0; i < 64; i++) {
    const p = board[i];
    if (!p || p.type !== 'r') continue;
    const f = i & 7;
    if (p.color === 'w') {
      if (wPawnFiles[f] === 0) score += bPawnFiles[f] === 0 ? 18 : 10;
    } else {
      if (bPawnFiles[f] === 0) score -= wPawnFiles[f] === 0 ? 18 : 10;
    }
  }

  return score;
}

/**
 * Format centipawn evaluation or mate score into human-readable string.
 * Examples: "+1.45", "-0.30", "0.00", "M2", "-M3"
 */
export function formatEval(evalCp, mateIn) {
  if (mateIn !== null && mateIn !== undefined && mateIn !== 0) {
    return mateIn > 0 ? `M${mateIn}` : `-M${Math.abs(mateIn)}`;
  }
  const cp = Number(evalCp) || 0;
  if (Math.abs(cp) < 0.5) return '0.00';
  const pawns = (cp / 100).toFixed(2);
  return cp > 0 ? `+${pawns}` : pawns;
}

// Compact Opening Book (22 classic opening lines)
const OPENING_LINES = [
  // Italian Game (Giuoco Piano & Two Knights)
  ['e4', 'e5', 'Nf3', 'Nc6', 'Bc4', 'Bc5', 'c3', 'Nf6', 'd3'],
  ['e4', 'e5', 'Nf3', 'Nc6', 'Bc4', 'Nf6', 'd3', 'Bc5', 'O-O'],
  // Ruy Lopez
  ['e4', 'e5', 'Nf3', 'Nc6', 'Bb5', 'a6', 'Ba4', 'Nf6', 'O-O', 'Be7'],
  ['e4', 'e5', 'Nf3', 'Nc6', 'Bb5', 'Nf6', 'O-O', 'Nxe4'],
  // Scotch Game
  ['e4', 'e5', 'Nf3', 'Nc6', 'd4', 'exd4', 'Nxd4', 'Bc5'],
  // Petrov Defense
  ['e4', 'e5', 'Nf3', 'Nf6', 'Nxe5', 'd6', 'Nf3', 'Nxe4'],
  // Sicilian Defense (Najdorf, Classical, Dragon, Rossolimo)
  ['e4', 'c5', 'Nf3', 'd6', 'd4', 'cxd4', 'Nxd4', 'Nf6', 'Nc3', 'a6'],
  ['e4', 'c5', 'Nf3', 'd6', 'd4', 'cxd4', 'Nxd4', 'Nf6', 'Nc3', 'g6'],
  ['e4', 'c5', 'Nf3', 'Nc6', 'd4', 'cxd4', 'Nxd4', 'Nf6', 'Nc3'],
  ['e4', 'c5', 'Nf3', 'Nc6', 'Bb5', 'g6', 'O-O', 'Bg7'],
  ['e4', 'c5', 'Nf3', 'e6', 'd4', 'cxd4', 'Nxd4', 'Nc6'],
  // French Defense
  ['e4', 'e6', 'd4', 'd5', 'Nc3', 'Nf6', 'Bg5', 'Be7'],
  ['e4', 'e6', 'd4', 'd5', 'Nd2', 'Nf6', 'e5', 'Nfd7'],
  // Caro-Kann Defense
  ['e4', 'c6', 'd4', 'd5', 'Nc3', 'dxe4', 'Nxe4', 'Bf5'],
  ['e4', 'c6', 'd4', 'd5', 'e5', 'Bf5', 'Nf3', 'e6'],
  // Queen's Gambit (Declined, Slav, Accepted)
  ['d4', 'd5', 'c4', 'e6', 'Nc3', 'Nf6', 'Bg5', 'Be7'],
  ['d4', 'd5', 'c4', 'c6', 'Nf3', 'Nf6', 'Nc3', 'dxc4'],
  ['d4', 'd5', 'c4', 'dxc4', 'Nf3', 'Nf6', 'e3'],
  // London System
  ['d4', 'd5', 'Bf4', 'Nf6', 'e3', 'c5', 'c3', 'Nc6'],
  // King's Indian Defense
  ['d4', 'Nf6', 'c4', 'g6', 'Nc3', 'Bg7', 'e4', 'd6', 'Nf3', 'O-O'],
  // Nimzo-Indian Defense
  ['d4', 'Nf6', 'c4', 'e6', 'Nc3', 'Bb4', 'e3', 'O-O'],
  // English Opening & Reti
  ['c4', 'e5', 'Nc3', 'Nf6', 'Nf3', 'Nc6', 'g3'],
  ['Nf3', 'd5', 'g3', 'Nf6', 'Bg2', 'c6', 'O-O'],
];

function bookKey(game) {
  const parts = game.toFen().split(' ');
  return `${parts[0]} ${parts[1]} ${parts[2]}`;
}

function buildOpeningBook() {
  const book = new Map();
  for (const line of OPENING_LINES) {
    const g = new ChessGame();
    for (const san of line) {
      const key = bookKey(g);
      const played = g.makeMove(san);
      if (!played) break;
      if (!book.has(key)) book.set(key, new Map());
      const entries = book.get(key);
      const moveId = `${played.from}${played.to}${played.promotion || ''}`;
      const existing = entries.get(moveId);
      if (existing) {
        existing.weight++;
      } else {
        entries.set(moveId, {
          from: played.from,
          to: played.to,
          promotion: played.promotion || null,
          san: played.san,
          weight: 1,
        });
      }
    }
  }
  return book;
}

const OPENING_BOOK = buildOpeningBook();

// Transposition Table flags
const TT_EXACT = 0;
const TT_LOWER = 1;
const TT_UPPER = 2;

function moveKey(m) {
  return (m.fromIdx << 10) | (m.toIdx << 4) | (m.promotion ? 'qrbn'.indexOf(m.promotion) + 1 : 0);
}

function convertScoreToWhite(score, turn) {
  const whiteScore = turn === 'w' ? score : -score;
  if (Math.abs(whiteScore) >= MATE_THRESHOLD) {
    const plies = Math.max(1, MATE_SCORE - Math.abs(whiteScore));
    const moves = Math.max(1, Math.ceil(plies / 2));
    return {
      evalCp: whiteScore > 0 ? 10000 : -10000,
      mateIn: whiteScore > 0 ? moves : -moves,
    };
  }
  return {
    evalCp: Math.round(whiteScore),
    mateIn: null,
  };
}

function explainMove(game, publicMove, mateIn, isBook) {
  const isWhite = publicMove.color === 'w';
  if (mateIn !== null) {
    const winningMate = (isWhite && mateIn > 0) || (!isWhite && mateIn < 0);
    if (winningMate) {
      return Math.abs(mateIn) === 1 ? 'Chiếu hết!' : `Ép chiếu hết trong ${Math.abs(mateIn)} nước`;
    }
  }

  if (publicMove.san.endsWith('#')) return 'Chiếu hết!';
  if (publicMove.promotion) return 'Phong cấp';
  if (publicMove.flags === 'k' || publicMove.flags === 'q') return 'Nhập thành an toàn';
  if (isBook) return 'Khai cuộc chuẩn';
  if (publicMove.san.endsWith('+')) return 'Chiếu vua';

  if (publicMove.captured) {
    const capVal = PIECE_VALUES[publicMove.captured] || 100;
    const ownVal = PIECE_VALUES[publicMove.piece] || 100;
    if (capVal > ownVal) return 'Ăn quân lời chất';
    // Check if target square is undefended after capture
    const clone = game.clone();
    clone.makeMove({ from: publicMove.from, to: publicMove.to, promotion: publicMove.promotion });
    const toIdx = (8 - Number(publicMove.to[1])) * 8 + (publicMove.to.charCodeAt(0) - 97);
    const enemyColor = isWhite ? 'b' : 'w';
    if (!clone._isSquareAttacked(toIdx, enemyColor)) {
      return 'Ăn quân lời chất';
    }
    return 'Trao đổi quân';
  }

  const toIdx = (8 - Number(publicMove.to[1])) * 8 + (publicMove.to.charCodeAt(0) - 97);
  if (CENTER_SQUARES.has(toIdx) && (publicMove.piece === 'p' || publicMove.piece === 'n' || publicMove.piece === 'b')) {
    return 'Kiểm soát trung tâm';
  }

  const fromRank = Number(publicMove.from[1]);
  if ((publicMove.piece === 'n' || publicMove.piece === 'b') && ((isWhite && fromRank === 1) || (!isWhite && fromRank === 8))) {
    return 'Phát triển quân';
  }

  return 'Cải thiện vị trí';
}

export class ChessAI {
  constructor() {
    this.tt = new Map();
    this.killers = Array.from({ length: 64 }, () => [0, 0]);
    this.nodes = 0;
    this.deadline = 0;
    this.aborted = false;
  }

  _clearSearchState(timeLimitMs) {
    this.nodes = 0;
    this.deadline = performance.now() + timeLimitMs;
    this.aborted = false;
    if (this.tt.size > 40000) {
      this.tt.clear();
    }
    for (let i = 0; i < this.killers.length; i++) {
      this.killers[i][0] = 0;
      this.killers[i][1] = 0;
    }
  }

  _checkTime() {
    if ((this.nodes & 2047) === 0) {
      if (performance.now() >= this.deadline) {
        this.aborted = true;
      }
    }
    return this.aborted;
  }

  _scoreMove(m, ttMoveKey, ply) {
    const key = moveKey(m);
    if (key === ttMoveKey) return 1000000;

    let score = 0;
    if (m.promotion) {
      score += 50000 + (PIECE_VALUES[m.promotion] || 0);
    }
    if (m.captured) {
      // MVV-LVA
      score += 10000 + (PIECE_VALUES[m.captured] || 0) * 10 - (PIECE_VALUES[m.piece] || 0);
    } else {
      if (ply < 64) {
        if (key === this.killers[ply][0]) score += 9000;
        else if (key === this.killers[ply][1]) score += 8000;
      }
      if (m.flags === 'k' || m.flags === 'q') score += 500;
      if (CENTER_SQUARES.has(m.toIdx)) score += 60;
    }
    return score;
  }

  _orderMoves(moves, ttMoveKey, ply) {
    const scored = moves.map((m) => ({ m, s: this._scoreMove(m, ttMoveKey, ply) }));
    scored.sort((a, b) => b.s - a.s);
    return scored.map((x) => x.m);
  }

  _quiescence(game, alpha, beta, qDepth) {
    this.nodes++;
    if (this._checkTime()) return 0;

    const standPat = game.turn === 'w' ? evaluateBoard(game) : -evaluateBoard(game);
    if (standPat >= beta) return beta;
    if (standPat > alpha) alpha = standPat;
    if (qDepth <= 0) return alpha;

    const captures = this._orderMoves(game._getLegalMovesFast(true), 0, 63);
    for (let i = 0; i < captures.length; i++) {
      const m = captures[i];
      // Delta pruning for hopeless captures
      const gain = (m.captured ? PIECE_VALUES[m.captured] : 0) + (m.promotion ? 800 : 0);
      if (standPat + gain + 200 < alpha) continue;

      const undo = game._applyRawMove(m);
      const score = -this._quiescence(game, -beta, -alpha, qDepth - 1);
      game._unapplyRawMove(undo);

      if (this.aborted) return 0;
      if (score >= beta) return beta;
      if (score > alpha) alpha = score;
    }

    return alpha;
  }

  _negamax(game, depth, alpha, beta, ply) {
    this.nodes++;
    if (this._checkTime()) return 0;

    // 50-move rule or insufficient material inside search
    if (ply > 0) {
      if (game.halfmoveClock >= 100 || game._isInsufficientMaterial()) {
        return 0;
      }
    }

    const origAlpha = alpha;
    const zKey = game._getZobristKey();
    const ttEntry = this.tt.get(zKey);
    let ttMoveKey = 0;

    if (ttEntry) {
      ttMoveKey = ttEntry.bestMoveKey;
      if (ttEntry.depth >= depth && ply > 0) {
        let ttScore = ttEntry.score;
        if (ttScore > MATE_THRESHOLD) ttScore -= ply;
        else if (ttScore < -MATE_THRESHOLD) ttScore += ply;

        if (ttEntry.flag === TT_EXACT) return ttScore;
        if (ttEntry.flag === TT_LOWER) alpha = Math.max(alpha, ttScore);
        else if (ttEntry.flag === TT_UPPER) beta = Math.min(beta, ttScore);
        if (alpha >= beta) return ttScore;
      }
    }

    const inCheck = game.inCheck(game.turn);
    // Check extension: quiescence ignores check evasions, so never stop the search while in check.
    const searchDepth = inCheck && ply < 32 ? depth + 1 : depth;

    if (searchDepth <= 0) {
      return this._quiescence(game, alpha, beta, 5);
    }

    const legalMoves = game._getLegalMovesFast(false);
    if (legalMoves.length === 0) {
      if (inCheck) {
        return -(MATE_SCORE - ply);
      }
      return 0; // Stalemate
    }

    const ordered = this._orderMoves(legalMoves, ttMoveKey, ply);
    let bestScore = -INF;
    let bestMoveKey = moveKey(ordered[0]);
    const killers = ply < 64 ? this.killers[ply] : null;

    for (let i = 0; i < ordered.length; i++) {
      const m = ordered[i];
      const undo = game._applyRawMove(m);
      let score;
      if (i === 0) {
        score = -this._negamax(game, searchDepth - 1, -beta, -alpha, ply + 1);
      } else {
        // PVS: later moves only need to prove they don't beat alpha (null window).
        // LMR: late quiet moves are searched shallower first, re-searched at full depth if they look good.
        let reduction = 0;
        if (searchDepth >= 3 && i >= 3 && !inCheck && !m.captured && !m.promotion) {
          const mk = moveKey(m);
          const isKiller = killers !== null && (killers[0] === mk || killers[1] === mk);
          if (!isKiller && !game.inCheck(game.turn)) reduction = i >= 8 ? 2 : 1;
        }
        score = -this._negamax(game, searchDepth - 1 - reduction, -alpha - 1, -alpha, ply + 1);
        if (score > alpha && reduction > 0) {
          score = -this._negamax(game, searchDepth - 1, -alpha - 1, -alpha, ply + 1);
        }
        if (score > alpha && score < beta) {
          score = -this._negamax(game, searchDepth - 1, -beta, -alpha, ply + 1);
        }
      }
      game._unapplyRawMove(undo);

      if (this.aborted) return 0;

      if (score > bestScore) {
        bestScore = score;
        bestMoveKey = moveKey(m);
      }
      if (score > alpha) {
        alpha = score;
      }
      if (alpha >= beta) {
        if (!m.captured && !m.promotion && ply < 64) {
          const mk = moveKey(m);
          if (this.killers[ply][0] !== mk) {
            this.killers[ply][1] = this.killers[ply][0];
            this.killers[ply][0] = mk;
          }
        }
        break;
      }
    }

    // Store in TT
    let storeScore = bestScore;
    if (storeScore > MATE_THRESHOLD) storeScore += ply;
    else if (storeScore < -MATE_THRESHOLD) storeScore -= ply;

    let flag = TT_EXACT;
    if (bestScore <= origAlpha) flag = TT_UPPER;
    else if (bestScore >= beta) flag = TT_LOWER;

    this.tt.set(zKey, { depth, score: storeScore, flag, bestMoveKey });
    return bestScore;
  }

  _extractPv(game, firstRawMove, maxLen = 6) {
    const pv = [];
    const clone = game.clone();
    const seen = new Set();

    let currentMove = firstRawMove;
    for (let step = 0; step < maxLen && currentMove; step++) {
      const allLegal = clone._getLegalMovesFast(false);
      let matched = null;
      for (let i = 0; i < allLegal.length; i++) {
        if (
          allLegal[i].fromIdx === currentMove.fromIdx &&
          allLegal[i].toIdx === currentMove.toIdx &&
          allLegal[i].promotion === currentMove.promotion
        ) {
          matched = allLegal[i];
          break;
        }
      }
      if (!matched) break;

      const san = clone._buildSan(matched, allLegal);
      pv.push(san);
      clone._applyRawMove(matched);

      const zKey = clone._getZobristKey();
      if (seen.has(zKey)) break;
      seen.add(zKey);

      const ttEntry = this.tt.get(zKey);
      if (!ttEntry || !ttEntry.bestMoveKey) break;

      const nextLegal = clone._getLegalMovesFast(false);
      currentMove = nextLegal.find((m) => moveKey(m) === ttEntry.bestMoveKey) || null;
    }

    return pv;
  }

  _getBookMoves(game) {
    const key = bookKey(game);
    const entries = OPENING_BOOK.get(key);
    if (!entries || entries.size === 0) return [];
    return Array.from(entries.values()).sort((a, b) => b.weight - a.weight);
  }

  analyze(game, { depth = 3, timeLimitMs = 1200, topN = 3 } = {}) {
    const startTime = performance.now();
    const workGame = game.clone();
    const allRawLegal = workGame._getLegalMovesFast(false);

    if (allRawLegal.length === 0) {
      const status = workGame.getStatus();
      let evalCp = 0;
      let mateIn = null;
      if (status.reason === 'checkmate') {
        evalCp = workGame.turn === 'w' ? -10000 : 10000;
        mateIn = workGame.turn === 'w' ? -1 : 1;
      }
      return {
        bestMove: null,
        evalCp,
        mateIn,
        topMoves: [],
        depthReached: 0,
        nodes: 0,
        timeMs: Math.round(performance.now() - startTime),
        fromBook: false,
      };
    }

    // Build lookup of public Move objects for root
    const publicMovesMap = new Map();
    for (let i = 0; i < allRawLegal.length; i++) {
      const m = allRawLegal[i];
      const san = workGame._buildSan(m, allRawLegal);
      publicMovesMap.set(moveKey(m), {
        raw: m,
        pub: workGame._toPublicMove(m, san),
      });
    }

    // Check opening book
    const bookEntries = this._getBookMoves(workGame);
    const bookMoveKeys = new Set();
    for (const b of bookEntries) {
      for (const [k, v] of publicMovesMap.entries()) {
        if (v.pub.from === b.from && v.pub.to === b.to && (v.pub.promotion || null) === b.promotion) {
          bookMoveKeys.add(k);
        }
      }
    }

    // If we have book moves covering the position, do a quick shallow search so evals & topN are rich and accurate
    const effectiveDepth = bookMoveKeys.size > 0 ? Math.min(depth, 2) : depth;
    const effectiveTime = bookMoveKeys.size > 0 ? Math.min(timeLimitMs, 300) : timeLimitMs;

    this._clearSearchState(effectiveTime);

    let rootMoves = this._orderMoves(allRawLegal, 0, 0);
    let completedResults = null;
    let depthReached = 0;

    // Only the top-N scores are reported, so once N moves are scored every other root move just has
    // to prove it is no better than the N-th best (fail-low bound) instead of getting an exact score.
    // Book positions keep exact scores because book ordering can surface any move.
    const keepExact = Math.max(1, topN);
    const useRootWindow = bookMoveKeys.size === 0;

    for (let d = 1; d <= effectiveDepth; d++) {
      const iterResults = [];
      const bestScores = []; // descending, length <= keepExact
      let completedAll = true;

      for (let i = 0; i < rootMoves.length; i++) {
        const m = rootMoves[i];
        const floor = useRootWindow && bestScores.length >= keepExact ? bestScores[keepExact - 1] : -INF;
        const undo = workGame._applyRawMove(m);
        const score = -this._negamax(workGame, d - 1, -INF, -floor, 1);
        workGame._unapplyRawMove(undo);
        if (score > floor) {
          let k = bestScores.length;
          while (k > 0 && bestScores[k - 1] < score) k--;
          bestScores.splice(k, 0, score);
          if (bestScores.length > keepExact) bestScores.pop();
        }

        if (this.aborted && d > 1) {
          completedAll = false;
          break;
        }
        iterResults.push({ raw: m, score });
      }

      if (completedAll && iterResults.length > 0) {
        iterResults.sort((a, b) => b.score - a.score);
        completedResults = iterResults;
        depthReached = d;
        rootMoves = iterResults.map((r) => r.raw);

        // Stop early if forced mate-in-1 found and we already ranked top moves
        if (iterResults[0].score >= MATE_SCORE - 2 && d >= 2) {
          break;
        }
      } else {
        break;
      }
    }

    // Fallback if depth 1 somehow didn't complete
    if (!completedResults) {
      completedResults = rootMoves.map((m) => {
        const undo = workGame._applyRawMove(m);
        const s = -(workGame.turn === 'w' ? evaluateBoard(workGame) : -evaluateBoard(workGame));
        workGame._unapplyRawMove(undo);
        return { raw: m, score: s };
      });
      completedResults.sort((a, b) => b.score - a.score);
      depthReached = 1;
    }

    // If book moves exist and no forced mate is on the board, prioritize book moves
    let fromBook = false;
    if (bookMoveKeys.size > 0 && completedResults[0].score < MATE_THRESHOLD) {
      fromBook = true;
      const bookOrder = new Map();
      bookEntries.forEach((b, idx) => {
        bookOrder.set(`${b.from}${b.to}${b.promotion || ''}`, idx);
      });
      completedResults.sort((a, b) => {
        const aKey = moveKey(a.raw);
        const bKey = moveKey(b.raw);
        const aIsBook = bookMoveKeys.has(aKey);
        const bIsBook = bookMoveKeys.has(bKey);
        if (aIsBook && !bIsBook) return -1;
        if (!aIsBook && bIsBook) return 1;
        if (aIsBook && bIsBook) {
          const aPub = publicMovesMap.get(aKey).pub;
          const bPub = publicMovesMap.get(bKey).pub;
          const aOrd = bookOrder.get(`${aPub.from}${aPub.to}${aPub.promotion || ''}`) ?? 99;
          const bOrd = bookOrder.get(`${bPub.from}${bPub.to}${bPub.promotion || ''}`) ?? 99;
          return aOrd - bOrd;
        }
        return b.score - a.score;
      });
    }

    const limit = Math.max(1, Math.min(topN, completedResults.length));
    const topMoves = [];

    for (let i = 0; i < limit; i++) {
      const item = completedResults[i];
      const key = moveKey(item.raw);
      const pub = publicMovesMap.get(key).pub;
      const { evalCp, mateIn } = convertScoreToWhite(item.score, workGame.turn);
      const pv = this._extractPv(workGame, item.raw, Math.max(4, depthReached + 1));
      const isBookMove = bookMoveKeys.has(key);
      const reason = explainMove(workGame, pub, mateIn, isBookMove);

      topMoves.push({
        move: pub,
        evalCp,
        mateIn,
        pv,
        reason,
      });
    }

    const best = topMoves[0];
    return {
      bestMove: best.move,
      evalCp: best.evalCp,
      mateIn: best.mateIn,
      topMoves,
      depthReached,
      nodes: this.nodes,
      timeMs: Math.round(performance.now() - startTime),
      fromBook,
    };
  }

  chooseMove(game, level = 'medium') {
    const config = {
      easy: { depth: 1, timeLimitMs: 250, topN: 5, useBook: false },
      medium: { depth: 2, timeLimitMs: 500, topN: 3, useBook: true },
      hard: { depth: 3, timeLimitMs: 900, topN: 3, useBook: true },
      master: { depth: 4, timeLimitMs: 1300, topN: 3, useBook: true },
    }[level] || { depth: 2, timeLimitMs: 500, topN: 3, useBook: true };

    const analysis = this.analyze(game, {
      depth: config.depth,
      timeLimitMs: config.timeLimitMs,
      topN: config.topN,
    });

    if (!analysis.bestMove || analysis.topMoves.length === 0) {
      return {
        move: null,
        evalCp: analysis.evalCp,
        mateIn: analysis.mateIn,
        pv: [],
        fromBook: false,
      };
    }

    let chosen = analysis.topMoves[0];

    if (level === 'easy' && analysis.topMoves.length > 1) {
      // Take mate-in-1 if obvious, otherwise pick among top candidates with bias toward slightly weaker moves
      const isMate1 = chosen.mateIn !== null && Math.abs(chosen.mateIn) === 1;
      if (!isMate1) {
        const pool = analysis.topMoves.slice(0, Math.min(4, analysis.topMoves.length));
        const idx = Math.floor(Math.random() * pool.length);
        chosen = pool[idx];
      }
    } else if (level === 'medium' && analysis.topMoves.length > 1 && !analysis.fromBook) {
      const top = analysis.topMoves[0];
      const second = analysis.topMoves[1];
      if (top.mateIn === null && second.mateIn === null && Math.abs(top.evalCp - second.evalCp) <= 30) {
        chosen = Math.random() < 0.35 ? second : top;
      }
    } else if (analysis.fromBook && analysis.topMoves.length > 1 && level !== 'master') {
      // Pick randomly among book moves for opening variety
      const bookChoices = analysis.topMoves.filter((m) => m.reason === 'Khai cuộc chuẩn');
      if (bookChoices.length > 1) {
        chosen = bookChoices[Math.floor(Math.random() * bookChoices.length)];
      }
    }

    return {
      move: chosen.move,
      evalCp: chosen.evalCp,
      mateIn: chosen.mateIn,
      pv: chosen.pv,
      fromBook: analysis.fromBook && chosen.reason === 'Khai cuộc chuẩn',
    };
  }
}
