export const START_FEN = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1';

const FILES = 'abcdefgh';
const PIECE_VALUES = { p: 1, n: 3, b: 3, r: 5, q: 9, k: 0 };
const CAPTURE_SORT_ORDER = { q: 0, r: 1, b: 2, n: 3, p: 4 };

const KNIGHT_OFFSETS = [
  [-2, -1], [-2, 1], [-1, -2], [-1, 2],
  [1, -2], [1, 2], [2, -1], [2, 1],
];

const KING_OFFSETS = [
  [-1, -1], [-1, 0], [-1, 1],
  [0, -1],           [0, 1],
  [1, -1],  [1, 0],  [1, 1],
];

const BISHOP_DIRS = [[-1, -1], [-1, 1], [1, -1], [1, 1]];
const ROOK_DIRS = [[-1, 0], [1, 0], [0, -1], [0, 1]];
const QUEEN_DIRS = [...BISHOP_DIRS, ...ROOK_DIRS];

// Castling bitmask
const CASTLE_WK = 1;
const CASTLE_WQ = 2;
const CASTLE_BK = 4;
const CASTLE_BQ = 8;

// Deterministic PRNG (SplitMix64-style) for Zobrist keys
function createZobrist() {
  let state = 0x9e3779b97f4a7c15n;
  const mask64 = (1n << 64n) - 1n;
  function next64() {
    state = (state + 0x9e3779b97f4a7c15n) & mask64;
    let z = state;
    z = ((z ^ (z >> 30n)) * 0xbf58476d1ce4e5b9n) & mask64;
    z = ((z ^ (z >> 27n)) * 0x94d049bb133111ebn) & mask64;
    return (z ^ (z >> 31n)) & mask64;
  }

  const pieceIndex = {
    wp: 0, wn: 1, wb: 2, wr: 3, wq: 4, wk: 5,
    bp: 6, bn: 7, bb: 8, br: 9, bq: 10, bk: 11,
  };

  const pieces = Array.from({ length: 12 }, () =>
    Array.from({ length: 64 }, () => next64())
  );
  const side = next64();
  const castling = Array.from({ length: 16 }, () => next64());
  const epFile = Array.from({ length: 9 }, () => next64()); // 0..7 files, 8 = none

  return { pieceIndex, pieces, side, castling, epFile };
}

const ZOBRIST = createZobrist();

export function squareToIdx(square) {
  if (typeof square !== 'string' || square.length !== 2) return -1;
  const file = square.charCodeAt(0) - 97; // 'a' = 97
  const rank = square.charCodeAt(1) - 49; // '1' = 49
  if (file < 0 || file > 7 || rank < 0 || rank > 7) return -1;
  return (7 - rank) * 8 + file;
}

export function idxToSquare(idx) {
  const row = idx >> 3;
  const col = idx & 7;
  return FILES[col] + String(8 - row);
}

function opposite(color) {
  return color === 'w' ? 'b' : 'w';
}

export class ChessGame {
  constructor(fen = START_FEN) {
    this.board = new Array(64).fill(null);
    this.turn = 'w';
    this.castling = 0;
    this.enPassant = -1;
    this.halfmoveClock = 0;
    this.fullmoveNumber = 1;
    this.kingSquares = { w: 60, b: 4 };
    this.initialFen = START_FEN;
    this.history = [];
    this.redoStack = [];
    this.positionCounts = new Map();

    const res = this.loadFen(fen);
    if (!res.ok) {
      this.loadFen(START_FEN);
    }
  }

  reset() {
    this.loadFen(START_FEN);
  }

  loadFen(fen) {
    if (typeof fen !== 'string') {
      return { ok: false, error: 'FEN must be a string' };
    }
    const trimmed = fen.trim();
    const parts = trimmed.split(/\s+/);
    if (parts.length !== 4 && parts.length !== 6) {
      return { ok: false, error: 'FEN must have 4 or 6 space-separated fields' };
    }

    const [placement, turnPart, castlingPart, epPart, halfPart = '0', fullPart = '1'] = parts;

    const ranks = placement.split('/');
    if (ranks.length !== 8) {
      return { ok: false, error: 'FEN board must have 8 ranks' };
    }

    const newBoard = new Array(64).fill(null);
    let wKing = -1;
    let bKing = -1;
    let wKings = 0;
    let bKings = 0;

    for (let r = 0; r < 8; r++) {
      let c = 0;
      for (const ch of ranks[r]) {
        if (ch >= '1' && ch <= '8') {
          c += ch.charCodeAt(0) - 48;
        } else {
          const lower = ch.toLowerCase();
          if (!'pnbrqk'.includes(lower)) {
            return { ok: false, error: `Invalid piece character: ${ch}` };
          }
          if (c >= 8) {
            return { ok: false, error: `Rank ${8 - r} has too many squares` };
          }
          const color = ch === lower ? 'b' : 'w';
          const idx = r * 8 + c;
          newBoard[idx] = { type: lower, color };
          if (lower === 'k') {
            if (color === 'w') {
              wKing = idx;
              wKings++;
            } else {
              bKing = idx;
              bKings++;
            }
          }
          c++;
        }
      }
      if (c !== 8) {
        return { ok: false, error: `Rank ${8 - r} does not sum to 8 squares` };
      }
    }

    if (wKings !== 1 || bKings !== 1) {
      return { ok: false, error: 'Board must contain exactly one White king and one Black king' };
    }

    if (turnPart !== 'w' && turnPart !== 'b') {
      return { ok: false, error: 'Active color must be "w" or "b"' };
    }

    let newCastling = 0;
    if (castlingPart !== '-') {
      if (!/^[KQkq]+$/.test(castlingPart)) {
        return { ok: false, error: 'Invalid castling availability field' };
      }
      if (castlingPart.includes('K')) newCastling |= CASTLE_WK;
      if (castlingPart.includes('Q')) newCastling |= CASTLE_WQ;
      if (castlingPart.includes('k')) newCastling |= CASTLE_BK;
      if (castlingPart.includes('q')) newCastling |= CASTLE_BQ;
    }

    let newEp = -1;
    if (epPart !== '-') {
      if (!/^[a-h][36]$/.test(epPart)) {
        return { ok: false, error: 'Invalid en passant target square' };
      }
      newEp = squareToIdx(epPart);
    }

    const newHalf = Number(halfPart);
    const newFull = Number(fullPart);
    if (!Number.isInteger(newHalf) || newHalf < 0) {
      return { ok: false, error: 'Invalid halfmove clock' };
    }
    if (!Number.isInteger(newFull) || newFull < 1) {
      return { ok: false, error: 'Invalid fullmove number' };
    }

    this.board = newBoard;
    this.turn = turnPart;
    this.castling = newCastling;
    this.enPassant = newEp;
    this.halfmoveClock = newHalf;
    this.fullmoveNumber = newFull;
    this.kingSquares = { w: wKing, b: bKing };
    this.history = [];
    this.redoStack = [];
    this.initialFen = this.toFen();
    this.positionCounts = new Map();
    const key = this._getPositionKey();
    this.positionCounts.set(key, 1);

    return { ok: true };
  }

  toFen() {
    const rows = [];
    for (let r = 0; r < 8; r++) {
      let empty = 0;
      let str = '';
      for (let c = 0; c < 8; c++) {
        const cell = this.board[r * 8 + c];
        if (!cell) {
          empty++;
        } else {
          if (empty > 0) {
            str += empty;
            empty = 0;
          }
          str += cell.color === 'w' ? cell.type.toUpperCase() : cell.type;
        }
      }
      if (empty > 0) str += empty;
      rows.push(str);
    }

    let castleStr = '';
    if (this.castling & CASTLE_WK) castleStr += 'K';
    if (this.castling & CASTLE_WQ) castleStr += 'Q';
    if (this.castling & CASTLE_BK) castleStr += 'k';
    if (this.castling & CASTLE_BQ) castleStr += 'q';
    if (!castleStr) castleStr = '-';

    const epStr = this.enPassant === -1 ? '-' : idxToSquare(this.enPassant);
    return `${rows.join('/')} ${this.turn} ${castleStr} ${epStr} ${this.halfmoveClock} ${this.fullmoveNumber}`;
  }

  toPgn() {
    const status = this.getStatus();
    const headers = [];
    if (this.initialFen !== START_FEN) {
      headers.push('[SetUp "1"]');
      headers.push(`[FEN "${this.initialFen}"]`);
    }

    const tokens = [];
    const initParts = this.initialFen.split(' ');
    let moveNum = Number(initParts[5]) || 1;
    let startsWithBlack = initParts[1] === 'b';

    for (let i = 0; i < this.history.length; i++) {
      const m = this.history[i].move;
      if (m.color === 'w') {
        tokens.push(`${moveNum}. ${m.san}`);
      } else {
        if (i === 0 && startsWithBlack) {
          tokens.push(`${moveNum}... ${m.san}`);
        } else {
          tokens.push(m.san);
        }
        moveNum++;
      }
    }

    tokens.push(status.result);
    const moveText = tokens.join(' ');
    if (headers.length > 0) {
      return `${headers.join('\n')}\n\n${moveText}`;
    }
    return moveText;
  }

  getTurn() {
    return this.turn;
  }

  getBoard() {
    const grid = [];
    for (let r = 0; r < 8; r++) {
      const row = [];
      for (let c = 0; c < 8; c++) {
        const cell = this.board[r * 8 + c];
        row.push(cell ? { type: cell.type, color: cell.color } : null);
      }
      grid.push(row);
    }
    return grid;
  }

  getPiece(square) {
    const idx = squareToIdx(typeof square === 'string' ? square.toLowerCase() : '');
    if (idx === -1) return null;
    const cell = this.board[idx];
    return cell ? { type: cell.type, color: cell.color } : null;
  }

  getKingSquare(color) {
    const c = color || this.turn;
    return idxToSquare(this.kingSquares[c]);
  }

  inCheck(color) {
    const c = color || this.turn;
    return this._isSquareAttacked(this.kingSquares[c], opposite(c));
  }

  _isSquareAttacked(sqIdx, byColor) {
    const r = sqIdx >> 3;
    const c = sqIdx & 7;
    const board = this.board;

    // Pawn attacks
    // If byColor is 'w', white pawns attack upward (from r+1 to r).
    // If byColor is 'b', black pawns attack downward (from r-1 to r).
    const pawnRow = byColor === 'w' ? r + 1 : r - 1;
    if (pawnRow >= 0 && pawnRow < 8) {
      if (c > 0) {
        const p = board[pawnRow * 8 + (c - 1)];
        if (p && p.color === byColor && p.type === 'p') return true;
      }
      if (c < 7) {
        const p = board[pawnRow * 8 + (c + 1)];
        if (p && p.color === byColor && p.type === 'p') return true;
      }
    }

    // Knight attacks
    for (let i = 0; i < 8; i++) {
      const nr = r + KNIGHT_OFFSETS[i][0];
      const nc = c + KNIGHT_OFFSETS[i][1];
      if (nr >= 0 && nr < 8 && nc >= 0 && nc < 8) {
        const p = board[nr * 8 + nc];
        if (p && p.color === byColor && p.type === 'n') return true;
      }
    }

    // King attacks
    for (let i = 0; i < 8; i++) {
      const kr = r + KING_OFFSETS[i][0];
      const kc = c + KING_OFFSETS[i][1];
      if (kr >= 0 && kr < 8 && kc >= 0 && kc < 8) {
        const p = board[kr * 8 + kc];
        if (p && p.color === byColor && p.type === 'k') return true;
      }
    }

    // Bishop / Queen diagonal attacks
    for (let i = 0; i < 4; i++) {
      const dr = BISHOP_DIRS[i][0];
      const dc = BISHOP_DIRS[i][1];
      let nr = r + dr;
      let nc = c + dc;
      while (nr >= 0 && nr < 8 && nc >= 0 && nc < 8) {
        const p = board[nr * 8 + nc];
        if (p) {
          if (p.color === byColor && (p.type === 'b' || p.type === 'q')) return true;
          break;
        }
        nr += dr;
        nc += dc;
      }
    }

    // Rook / Queen orthogonal attacks
    for (let i = 0; i < 4; i++) {
      const dr = ROOK_DIRS[i][0];
      const dc = ROOK_DIRS[i][1];
      let nr = r + dr;
      let nc = c + dc;
      while (nr >= 0 && nr < 8 && nc >= 0 && nc < 8) {
        const p = board[nr * 8 + nc];
        if (p) {
          if (p.color === byColor && (p.type === 'r' || p.type === 'q')) return true;
          break;
        }
        nr += dr;
        nc += dc;
      }
    }

    return false;
  }

  _hasLegalEnPassantCapture() {
    if (this.enPassant === -1) return false;
    const ep = this.enPassant;
    const epRow = ep >> 3;
    const epCol = ep & 7;
    const color = this.turn;
    const pawnRow = color === 'w' ? epRow + 1 : epRow - 1;
    if (pawnRow < 0 || pawnRow > 7) return false;

    for (const dc of [-1, 1]) {
      const pc = epCol + dc;
      if (pc < 0 || pc > 7) continue;
      const fromIdx = pawnRow * 8 + pc;
      const p = this.board[fromIdx];
      if (p && p.color === color && p.type === 'p') {
        const move = {
          fromIdx,
          toIdx: ep,
          piece: 'p',
          color,
          captured: 'p',
          promotion: null,
          flags: 'e',
        };
        const undo = this._applyRawMove(move);
        const legal = !this._isSquareAttacked(this.kingSquares[color], opposite(color));
        this._unapplyRawMove(undo);
        if (legal) return true;
      }
    }
    return false;
  }

  _getPositionKey() {
    let key = '';
    for (let i = 0; i < 64; i++) {
      const p = this.board[i];
      if (!p) {
        key += '.';
      } else {
        key += p.color === 'w' ? p.type.toUpperCase() : p.type;
      }
    }
    const epKey = this._hasLegalEnPassantCapture() ? this.enPassant : -1;
    return `${key}|${this.turn}|${this.castling}|${epKey}`;
  }

  _getZobristKey() {
    let h = 0n;
    const board = this.board;
    for (let i = 0; i < 64; i++) {
      const p = board[i];
      if (p) {
        const pIdx = ZOBRIST.pieceIndex[p.color + p.type];
        h ^= ZOBRIST.pieces[pIdx][i];
      }
    }
    if (this.turn === 'b') h ^= ZOBRIST.side;
    h ^= ZOBRIST.castling[this.castling];
    h ^= ZOBRIST.epFile[this.enPassant === -1 ? 8 : (this.enPassant & 7)];
    return h;
  }

  _generatePseudoMoves(onlyCaptures = false) {
    const moves = [];
    const board = this.board;
    const color = this.turn;
    const enemy = opposite(color);

    for (let idx = 0; idx < 64; idx++) {
      const p = board[idx];
      if (!p || p.color !== color) continue;

      const r = idx >> 3;
      const c = idx & 7;

      if (p.type === 'p') {
        const dir = color === 'w' ? -1 : 1;
        const startRow = color === 'w' ? 6 : 1;
        const promoRow = color === 'w' ? 0 : 7;
        const nextRow = r + dir;

        if (nextRow >= 0 && nextRow < 8) {
          // Forward 1
          const fwd1 = nextRow * 8 + c;
          if (!board[fwd1]) {
            if (nextRow === promoRow) {
              const promos = onlyCaptures ? ['q'] : ['q', 'r', 'b', 'n'];
              for (const pr of promos) {
                moves.push({
                  fromIdx: idx, toIdx: fwd1, piece: 'p', color,
                  captured: null, promotion: pr, flags: 'p',
                });
              }
            } else if (!onlyCaptures) {
              moves.push({
                fromIdx: idx, toIdx: fwd1, piece: 'p', color,
                captured: null, promotion: null, flags: 'n',
              });
              // Forward 2
              if (r === startRow) {
                const fwd2 = (r + dir * 2) * 8 + c;
                if (!board[fwd2]) {
                  moves.push({
                    fromIdx: idx, toIdx: fwd2, piece: 'p', color,
                    captured: null, promotion: null, flags: 'b',
                  });
                }
              }
            }
          }

          // Captures & en passant
          for (const dc of [-1, 1]) {
            const nc = c + dc;
            if (nc < 0 || nc > 7) continue;
            const targetIdx = nextRow * 8 + nc;
            const target = board[targetIdx];
            if (target && target.color === enemy) {
              if (nextRow === promoRow) {
                for (const pr of ['q', 'r', 'b', 'n']) {
                  moves.push({
                    fromIdx: idx, toIdx: targetIdx, piece: 'p', color,
                    captured: target.type, promotion: pr, flags: 'cp',
                  });
                }
              } else {
                moves.push({
                  fromIdx: idx, toIdx: targetIdx, piece: 'p', color,
                  captured: target.type, promotion: null, flags: 'c',
                });
              }
            } else if (targetIdx === this.enPassant) {
              moves.push({
                fromIdx: idx, toIdx: targetIdx, piece: 'p', color,
                captured: 'p', promotion: null, flags: 'e',
              });
            }
          }
        }
      } else if (p.type === 'n') {
        for (let i = 0; i < 8; i++) {
          const nr = r + KNIGHT_OFFSETS[i][0];
          const nc = c + KNIGHT_OFFSETS[i][1];
          if (nr < 0 || nr > 7 || nc < 0 || nc > 7) continue;
          const toIdx = nr * 8 + nc;
          const target = board[toIdx];
          if (!target) {
            if (!onlyCaptures) {
              moves.push({
                fromIdx: idx, toIdx, piece: 'n', color,
                captured: null, promotion: null, flags: 'n',
              });
            }
          } else if (target.color === enemy) {
            moves.push({
              fromIdx: idx, toIdx, piece: 'n', color,
              captured: target.type, promotion: null, flags: 'c',
            });
          }
        }
      } else if (p.type === 'b' || p.type === 'r' || p.type === 'q') {
        const dirs = p.type === 'b' ? BISHOP_DIRS : p.type === 'r' ? ROOK_DIRS : QUEEN_DIRS;
        for (let i = 0; i < dirs.length; i++) {
          const dr = dirs[i][0];
          const dc = dirs[i][1];
          let nr = r + dr;
          let nc = c + dc;
          while (nr >= 0 && nr < 8 && nc >= 0 && nc < 8) {
            const toIdx = nr * 8 + nc;
            const target = board[toIdx];
            if (!target) {
              if (!onlyCaptures) {
                moves.push({
                  fromIdx: idx, toIdx, piece: p.type, color,
                  captured: null, promotion: null, flags: 'n',
                });
              }
            } else {
              if (target.color === enemy) {
                moves.push({
                  fromIdx: idx, toIdx, piece: p.type, color,
                  captured: target.type, promotion: null, flags: 'c',
                });
              }
              break;
            }
            nr += dr;
            nc += dc;
          }
        }
      } else if (p.type === 'k') {
        for (let i = 0; i < 8; i++) {
          const nr = r + KING_OFFSETS[i][0];
          const nc = c + KING_OFFSETS[i][1];
          if (nr < 0 || nr > 7 || nc < 0 || nc > 7) continue;
          const toIdx = nr * 8 + nc;
          const target = board[toIdx];
          if (!target) {
            if (!onlyCaptures) {
              moves.push({
                fromIdx: idx, toIdx, piece: 'k', color,
                captured: null, promotion: null, flags: 'n',
              });
            }
          } else if (target.color === enemy) {
            moves.push({
              fromIdx: idx, toIdx, piece: 'k', color,
              captured: target.type, promotion: null, flags: 'c',
            });
          }
        }

        // Castling
        if (!onlyCaptures) {
          if (color === 'w' && idx === 60) {
            if (
              (this.castling & CASTLE_WK) &&
              !board[61] && !board[62] &&
              board[63] && board[63].color === 'w' && board[63].type === 'r' &&
              !this._isSquareAttacked(60, 'b') &&
              !this._isSquareAttacked(61, 'b') &&
              !this._isSquareAttacked(62, 'b')
            ) {
              moves.push({
                fromIdx: 60, toIdx: 62, piece: 'k', color: 'w',
                captured: null, promotion: null, flags: 'k',
              });
            }
            if (
              (this.castling & CASTLE_WQ) &&
              !board[59] && !board[58] && !board[57] &&
              board[56] && board[56].color === 'w' && board[56].type === 'r' &&
              !this._isSquareAttacked(60, 'b') &&
              !this._isSquareAttacked(59, 'b') &&
              !this._isSquareAttacked(58, 'b')
            ) {
              moves.push({
                fromIdx: 60, toIdx: 58, piece: 'k', color: 'w',
                captured: null, promotion: null, flags: 'q',
              });
            }
          } else if (color === 'b' && idx === 4) {
            if (
              (this.castling & CASTLE_BK) &&
              !board[5] && !board[6] &&
              board[7] && board[7].color === 'b' && board[7].type === 'r' &&
              !this._isSquareAttacked(4, 'w') &&
              !this._isSquareAttacked(5, 'w') &&
              !this._isSquareAttacked(6, 'w')
            ) {
              moves.push({
                fromIdx: 4, toIdx: 6, piece: 'k', color: 'b',
                captured: null, promotion: null, flags: 'k',
              });
            }
            if (
              (this.castling & CASTLE_BQ) &&
              !board[3] && !board[2] && !board[1] &&
              board[0] && board[0].color === 'b' && board[0].type === 'r' &&
              !this._isSquareAttacked(4, 'w') &&
              !this._isSquareAttacked(3, 'w') &&
              !this._isSquareAttacked(2, 'w')
            ) {
              moves.push({
                fromIdx: 4, toIdx: 2, piece: 'k', color: 'b',
                captured: null, promotion: null, flags: 'q',
              });
            }
          }
        }
      }
    }

    return moves;
  }

  _applyRawMove(m) {
    const board = this.board;
    const undo = {
      move: m,
      prevCastling: this.castling,
      prevEnPassant: this.enPassant,
      prevHalfmove: this.halfmoveClock,
      prevFullmove: this.fullmoveNumber,
      prevKingW: this.kingSquares.w,
      prevKingB: this.kingSquares.b,
      movedPiece: board[m.fromIdx],
      capturedPiece: board[m.toIdx],
      capturedSq: m.toIdx,
    };

    // Move piece
    board[m.fromIdx] = null;
    if (m.promotion) {
      board[m.toIdx] = { type: m.promotion, color: m.color };
    } else {
      board[m.toIdx] = undo.movedPiece;
    }

    // En passant capture removal
    if (m.flags === 'e') {
      const capSq = m.color === 'w' ? m.toIdx + 8 : m.toIdx - 8;
      undo.capturedPiece = board[capSq];
      undo.capturedSq = capSq;
      board[capSq] = null;
    }

    // Castling rook movement
    if (m.flags === 'k') {
      if (m.color === 'w') {
        board[61] = board[63];
        board[63] = null;
      } else {
        board[5] = board[7];
        board[7] = null;
      }
    } else if (m.flags === 'q') {
      if (m.color === 'w') {
        board[59] = board[56];
        board[56] = null;
      } else {
        board[3] = board[0];
        board[0] = null;
      }
    }

    // Update king square
    if (m.piece === 'k') {
      this.kingSquares[m.color] = m.toIdx;
    }

    // Update castling rights
    if (m.fromIdx === 60 || m.toIdx === 60) this.castling &= ~(CASTLE_WK | CASTLE_WQ);
    if (m.fromIdx === 4 || m.toIdx === 4) this.castling &= ~(CASTLE_BK | CASTLE_BQ);
    if (m.fromIdx === 63 || m.toIdx === 63) this.castling &= ~CASTLE_WK;
    if (m.fromIdx === 56 || m.toIdx === 56) this.castling &= ~CASTLE_WQ;
    if (m.fromIdx === 7 || m.toIdx === 7) this.castling &= ~CASTLE_BK;
    if (m.fromIdx === 0 || m.toIdx === 0) this.castling &= ~CASTLE_BQ;

    // Update en passant square
    if (m.flags === 'b') {
      this.enPassant = (m.fromIdx + m.toIdx) >> 1;
    } else {
      this.enPassant = -1;
    }

    // Update clocks
    if (m.piece === 'p' || m.captured) {
      this.halfmoveClock = 0;
    } else {
      this.halfmoveClock++;
    }
    if (m.color === 'b') {
      this.fullmoveNumber++;
    }

    this.turn = opposite(m.color);
    return undo;
  }

  _unapplyRawMove(undo) {
    const m = undo.move;
    const board = this.board;

    this.turn = m.color;
    this.castling = undo.prevCastling;
    this.enPassant = undo.prevEnPassant;
    this.halfmoveClock = undo.prevHalfmove;
    this.fullmoveNumber = undo.prevFullmove;
    this.kingSquares.w = undo.prevKingW;
    this.kingSquares.b = undo.prevKingB;

    // Undo castling rook
    if (m.flags === 'k') {
      if (m.color === 'w') {
        board[63] = board[61];
        board[61] = null;
      } else {
        board[7] = board[5];
        board[5] = null;
      }
    } else if (m.flags === 'q') {
      if (m.color === 'w') {
        board[56] = board[59];
        board[59] = null;
      } else {
        board[0] = board[3];
        board[3] = null;
      }
    }

    board[m.fromIdx] = undo.movedPiece;
    if (m.flags === 'e') {
      board[m.toIdx] = null;
      board[undo.capturedSq] = undo.capturedPiece;
    } else {
      board[m.toIdx] = undo.capturedPiece;
    }
  }

  _getLegalMovesFast(onlyCaptures = false) {
    const pseudo = this._generatePseudoMoves(onlyCaptures);
    const legal = [];
    const color = this.turn;
    const enemy = opposite(color);

    for (let i = 0; i < pseudo.length; i++) {
      const m = pseudo[i];
      const undo = this._applyRawMove(m);
      if (!this._isSquareAttacked(this.kingSquares[color], enemy)) {
        legal.push(m);
      }
      this._unapplyRawMove(undo);
    }
    return legal;
  }

  _hasAnyLegalMove() {
    const pseudo = this._generatePseudoMoves(false);
    const color = this.turn;
    const enemy = opposite(color);
    for (let i = 0; i < pseudo.length; i++) {
      const undo = this._applyRawMove(pseudo[i]);
      const ok = !this._isSquareAttacked(this.kingSquares[color], enemy);
      this._unapplyRawMove(undo);
      if (ok) return true;
    }
    return false;
  }

  _buildSan(m, allLegalMoves) {
    let san = '';
    if (m.flags === 'k') {
      san = 'O-O';
    } else if (m.flags === 'q') {
      san = 'O-O-O';
    } else {
      const fromSq = idxToSquare(m.fromIdx);
      const toSq = idxToSquare(m.toIdx);

      if (m.piece === 'p') {
        if (m.captured) {
          san += fromSq[0] + 'x';
        }
        san += toSq;
        if (m.promotion) {
          san += '=' + m.promotion.toUpperCase();
        }
      } else {
        san += m.piece.toUpperCase();

        // Disambiguation
        let sameFile = false;
        let sameRank = false;
        let ambiguous = false;
        for (let i = 0; i < allLegalMoves.length; i++) {
          const other = allLegalMoves[i];
          if (
            other.fromIdx !== m.fromIdx &&
            other.toIdx === m.toIdx &&
            other.piece === m.piece
          ) {
            ambiguous = true;
            if ((other.fromIdx & 7) === (m.fromIdx & 7)) sameFile = true;
            if ((other.fromIdx >> 3) === (m.fromIdx >> 3)) sameRank = true;
          }
        }
        if (ambiguous) {
          if (!sameFile) {
            san += fromSq[0];
          } else if (!sameRank) {
            san += fromSq[1];
          } else {
            san += fromSq;
          }
        }

        if (m.captured) san += 'x';
        san += toSq;
      }
    }

    // Check / Checkmate suffix
    const undo = this._applyRawMove(m);
    const opponentInCheck = this._isSquareAttacked(this.kingSquares[this.turn], m.color);
    if (opponentInCheck) {
      san += this._hasAnyLegalMove() ? '+' : '#';
    }
    this._unapplyRawMove(undo);

    return san;
  }

  _toPublicMove(m, san) {
    const out = {
      from: idxToSquare(m.fromIdx),
      to: idxToSquare(m.toIdx),
      piece: m.piece,
      color: m.color,
      flags: m.flags,
      san,
    };
    if (m.captured) out.captured = m.captured;
    if (m.promotion) out.promotion = m.promotion;
    return out;
  }

  getLegalMoves(fromSquare) {
    const allLegal = this._getLegalMovesFast(false);
    let filterIdx = -1;
    if (fromSquare !== undefined && fromSquare !== null) {
      filterIdx = squareToIdx(String(fromSquare).toLowerCase());
      if (filterIdx === -1) return [];
    }

    const result = [];
    for (let i = 0; i < allLegal.length; i++) {
      const m = allLegal[i];
      if (filterIdx !== -1 && m.fromIdx !== filterIdx) continue;
      const san = this._buildSan(m, allLegal);
      result.push(this._toPublicMove(m, san));
    }
    return result;
  }

  _executeLegalMove(rawMove, san, clearRedo = true) {
    const publicMove = this._toPublicMove(rawMove, san);
    const undoRecord = this._applyRawMove(rawMove);
    const posKey = this._getPositionKey();
    this.positionCounts.set(posKey, (this.positionCounts.get(posKey) || 0) + 1);

    undoRecord.publicMove = publicMove;
    undoRecord.posKey = posKey;
    // Keep alias `.move` as publicMove for history convenience, rawMove in `.rawMove`
    undoRecord.rawMove = rawMove;
    undoRecord.move = publicMove;

    this.history.push(undoRecord);
    if (clearRedo) {
      this.redoStack = [];
    }
    return publicMove;
  }

  makeMove(moveInput) {
    if (!moveInput) return null;

    const allLegal = this._getLegalMovesFast(false);

    if (typeof moveInput === 'string') {
      const cleaned = moveInput
        .trim()
        .replace(/0-0-0/g, 'O-O-O')
        .replace(/0-0/g, 'O-O')
        .replace(/[+#!?]+$/g, '');

      for (let i = 0; i < allLegal.length; i++) {
        const m = allLegal[i];
        const san = this._buildSan(m, allLegal);
        const sanClean = san.replace(/[+#]+$/g, '');
        if (san === moveInput.trim() || sanClean === cleaned) {
          return this._executeLegalMove(m, san, true);
        }
      }
      return null;
    }

    if (typeof moveInput === 'object') {
      const fromIdx = squareToIdx(String(moveInput.from || '').toLowerCase());
      const toIdx = squareToIdx(String(moveInput.to || '').toLowerCase());
      if (fromIdx === -1 || toIdx === -1) return null;

      const reqPromo = moveInput.promotion ? String(moveInput.promotion).toLowerCase() : null;

      let matched = null;
      for (let i = 0; i < allLegal.length; i++) {
        const m = allLegal[i];
        if (m.fromIdx === fromIdx && m.toIdx === toIdx) {
          if (m.promotion) {
            if (reqPromo ? m.promotion === reqPromo : m.promotion === 'q') {
              matched = m;
              break;
            }
          } else if (!reqPromo) {
            matched = m;
            break;
          }
        }
      }

      if (!matched) return null;
      const san = this._buildSan(matched, allLegal);
      return this._executeLegalMove(matched, san, true);
    }

    return null;
  }

  undo() {
    if (this.history.length === 0) return null;
    const record = this.history.pop();

    // Decrement position count
    const count = this.positionCounts.get(record.posKey) || 0;
    if (count <= 1) {
      this.positionCounts.delete(record.posKey);
    } else {
      this.positionCounts.set(record.posKey, count - 1);
    }

    // Unapply raw move
    record.move = record.rawMove;
    this._unapplyRawMove(record);
    record.move = record.publicMove;

    this.redoStack.push(record.publicMove);
    return record.publicMove;
  }

  redo() {
    if (this.redoStack.length === 0) return null;
    const nextMove = this.redoStack.pop();
    const allLegal = this._getLegalMovesFast(false);
    const fromIdx = squareToIdx(nextMove.from);
    const toIdx = squareToIdx(nextMove.to);
    const reqPromo = nextMove.promotion || null;

    let matched = null;
    for (let i = 0; i < allLegal.length; i++) {
      const m = allLegal[i];
      if (m.fromIdx === fromIdx && m.toIdx === toIdx && (m.promotion || null) === reqPromo) {
        matched = m;
        break;
      }
    }
    if (!matched) return null;
    const san = this._buildSan(matched, allLegal);
    return this._executeLegalMove(matched, san, false);
  }

  canUndo() {
    return this.history.length > 0;
  }

  canRedo() {
    return this.redoStack.length > 0;
  }

  getHistory() {
    return this.history.map((r) => ({ ...r.publicMove }));
  }

  _isInsufficientMaterial() {
    const pieces = { w: [], b: [] };
    for (let i = 0; i < 64; i++) {
      const p = this.board[i];
      if (!p || p.type === 'k') continue;
      if (p.type === 'p' || p.type === 'r' || p.type === 'q') return false;
      pieces[p.color].push({ type: p.type, sqColor: ((i >> 3) + (i & 7)) & 1 });
    }

    const total = pieces.w.length + pieces.b.length;
    if (total === 0) return true; // K vs K
    if (total === 1) return true; // K+B vs K or K+N vs K
    if (
      total === 2 &&
      pieces.w.length === 1 &&
      pieces.b.length === 1 &&
      pieces.w[0].type === 'b' &&
      pieces.b[0].type === 'b' &&
      pieces.w[0].sqColor === pieces.b[0].sqColor
    ) {
      return true; // K+B vs K+B same color bishops
    }
    return false;
  }

  getStatus() {
    const inCheck = this.inCheck(this.turn);
    const hasMoves = this._hasAnyLegalMove();

    if (!hasMoves) {
      if (inCheck) {
        return {
          isOver: true,
          result: this.turn === 'w' ? '0-1' : '1-0',
          reason: 'checkmate',
          inCheck: true,
          turn: this.turn,
        };
      }
      return {
        isOver: true,
        result: '1/2-1/2',
        reason: 'stalemate',
        inCheck: false,
        turn: this.turn,
      };
    }

    if (this.halfmoveClock >= 100) {
      return {
        isOver: true,
        result: '1/2-1/2',
        reason: 'fifty-move',
        inCheck,
        turn: this.turn,
      };
    }

    const posKey = this._getPositionKey();
    if ((this.positionCounts.get(posKey) || 0) >= 3) {
      return {
        isOver: true,
        result: '1/2-1/2',
        reason: 'threefold',
        inCheck,
        turn: this.turn,
      };
    }

    if (this._isInsufficientMaterial()) {
      return {
        isOver: true,
        result: '1/2-1/2',
        reason: 'insufficient',
        inCheck,
        turn: this.turn,
      };
    }

    return {
      isOver: false,
      result: '*',
      reason: 'ongoing',
      inCheck,
      turn: this.turn,
    };
  }

  getCapturedPieces() {
    const w = [];
    const b = [];
    for (let i = 0; i < this.history.length; i++) {
      const m = this.history[i].publicMove;
      if (m.captured) {
        if (m.color === 'w') w.push(m.captured);
        else b.push(m.captured);
      }
    }
    w.sort((a, c) => (CAPTURE_SORT_ORDER[a] ?? 9) - (CAPTURE_SORT_ORDER[c] ?? 9));
    b.sort((a, c) => (CAPTURE_SORT_ORDER[a] ?? 9) - (CAPTURE_SORT_ORDER[c] ?? 9));

    let whiteMat = 0;
    let blackMat = 0;
    for (let i = 0; i < 64; i++) {
      const p = this.board[i];
      if (!p) continue;
      const val = PIECE_VALUES[p.type] || 0;
      if (p.color === 'w') whiteMat += val;
      else blackMat += val;
    }

    return {
      w,
      b,
      materialDiff: whiteMat - blackMat,
    };
  }

  clone() {
    const copy = Object.create(ChessGame.prototype);
    copy.board = this.board.map((cell) => (cell ? { type: cell.type, color: cell.color } : null));
    copy.turn = this.turn;
    copy.castling = this.castling;
    copy.enPassant = this.enPassant;
    copy.halfmoveClock = this.halfmoveClock;
    copy.fullmoveNumber = this.fullmoveNumber;
    copy.kingSquares = { w: this.kingSquares.w, b: this.kingSquares.b };
    copy.initialFen = this.initialFen;
    copy.positionCounts = new Map(this.positionCounts);
    copy.redoStack = this.redoStack.map((m) => ({ ...m }));
    copy.history = this.history.map((r) => ({
      ...r,
      movedPiece: r.movedPiece ? { ...r.movedPiece } : null,
      capturedPiece: r.capturedPiece ? { ...r.capturedPiece } : null,
      rawMove: { ...r.rawMove },
      publicMove: { ...r.publicMove },
      move: { ...r.publicMove },
    }));
    return copy;
  }
}
