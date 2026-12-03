import assert from 'node:assert/strict';
import { ChessGame, START_FEN } from '../src/rules.js';
import { ChessAI, evaluateBoard, formatEval } from '../src/ai.js';

let passed = 0;
let failed = 0;

function test(name, fn) {
  try {
    fn();
    passed++;
    console.log(`  PASS  ${name}`);
  } catch (err) {
    failed++;
    console.error(`  FAIL  ${name}`);
    console.error(`        ${err.message}`);
  }
}

function perft(game, depth) {
  if (depth === 0) return 1;
  const moves = game.getLegalMoves();
  if (depth === 1) return moves.length;
  let nodes = 0;
  for (const m of moves) {
    const made = game.makeMove(m);
    assert.ok(made, `Expected legal move to succeed: ${m.from}${m.to}${m.promotion || ''}`);
    nodes += perft(game, depth - 1);
    game.undo();
  }
  return nodes;
}

console.log('=== Rules: Basics & Perft ===');

test('START_FEN and initial board state', () => {
  const game = new ChessGame();
  assert.equal(game.toFen(), START_FEN);
  assert.equal(game.getTurn(), 'w');
  assert.equal(game.getKingSquare('w'), 'e1');
  assert.equal(game.getKingSquare('b'), 'e8');
  assert.equal(game.inCheck(), false);

  const board = game.getBoard();
  assert.equal(board.length, 8);
  assert.equal(board[0].length, 8);
  assert.deepEqual(board[0][0], { type: 'r', color: 'b' });
  assert.deepEqual(board[7][4], { type: 'k', color: 'w' });
  assert.equal(board[4][4], null);
  assert.deepEqual(game.getPiece('e1'), { type: 'k', color: 'w' });
  assert.equal(game.getPiece('e4'), null);
});

test('Perft(1)=20, Perft(2)=400, Perft(3)=8902 from START_FEN', () => {
  const game = new ChessGame(START_FEN);
  assert.equal(perft(game, 1), 20);
  assert.equal(perft(game, 2), 400);
  assert.equal(perft(game, 3), 8902);
  assert.equal(game.toFen(), START_FEN, 'FEN must be unchanged after perft undo');
});

test('loadFen validation, reset, clone, SAN and object makeMove', () => {
  const game = new ChessGame();
  assert.equal(game.loadFen('not a valid fen').ok, false);

  const valid = game.loadFen('rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1');
  assert.equal(valid.ok, true);
  assert.equal(game.getTurn(), 'b');

  const cloned = game.clone();
  const move = cloned.makeMove('e5');
  assert.ok(move);
  assert.equal(move.from, 'e7');
  assert.equal(move.to, 'e5');
  // Original unaffected
  assert.equal(game.getPiece('e5'), null);
  assert.equal(cloned.getPiece('e5')?.type, 'p');

  // Illegal move returns null
  assert.equal(game.makeMove({ from: 'e7', to: 'e4' }), null);

  game.reset();
  assert.equal(game.toFen(), START_FEN);
});

console.log('\n=== Rules: Special Moves ===');

test('Kingside and queenside castling execution', () => {
  // White O-O
  const g1 = new ChessGame('r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1');
  const m1 = g1.makeMove({ from: 'e1', to: 'g1' });
  assert.ok(m1);
  assert.deepEqual(g1.getPiece('g1'), { type: 'k', color: 'w' });
  assert.deepEqual(g1.getPiece('f1'), { type: 'r', color: 'w' });
  assert.equal(g1.getPiece('e1'), null);
  assert.equal(g1.getPiece('h1'), null);

  // Black O-O-O
  const m2 = g1.makeMove({ from: 'e8', to: 'c8' });
  assert.ok(m2);
  assert.deepEqual(g1.getPiece('c8'), { type: 'k', color: 'b' });
  assert.deepEqual(g1.getPiece('d8'), { type: 'r', color: 'b' });
  assert.equal(g1.getPiece('e8'), null);
  assert.equal(g1.getPiece('a8'), null);

  // White O-O-O
  const g2 = new ChessGame('r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1');
  const m3 = g2.makeMove({ from: 'e1', to: 'c1' });
  assert.ok(m3);
  assert.deepEqual(g2.getPiece('c1'), { type: 'k', color: 'w' });
  assert.deepEqual(g2.getPiece('d1'), { type: 'r', color: 'w' });
});

test('Castling legality: blocked, in-check, through-check, and lost rights', () => {
  // Blocked kingside by bishop on f1
  const blocked = new ChessGame('4k3/8/8/8/8/8/8/R3KB1R w KQ - 0 1');
  assert.equal(blocked.makeMove({ from: 'e1', to: 'g1' }), null);
  assert.ok(blocked.makeMove({ from: 'e1', to: 'c1' }));

  // In check from rook on e8
  const inChk = new ChessGame('4r2k/8/8/8/8/8/8/R3K2R w KQ - 0 1');
  assert.equal(inChk.inCheck('w'), true);
  assert.equal(inChk.makeMove({ from: 'e1', to: 'g1' }), null);
  assert.equal(inChk.makeMove({ from: 'e1', to: 'c1' }), null);

  // Passing through attacked square f1 (rook on f8)
  const throughChk = new ChessGame('5r1k/8/8/8/8/8/8/R3K2R w KQ - 0 1');
  assert.equal(throughChk.makeMove({ from: 'e1', to: 'g1' }), null);
  assert.ok(throughChk.makeMove({ from: 'e1', to: 'c1' }));

  // Destination square g1 attacked (rook on g8)
  const destChk = new ChessGame('6rk/8/8/8/8/8/8/R3K2R w KQ - 0 1');
  assert.equal(destChk.makeMove({ from: 'e1', to: 'g1' }), null);

  // Rights lost after rook moves
  const lostRights = new ChessGame('4k3/8/8/8/8/8/8/R3K2R w KQ - 0 1');
  assert.ok(lostRights.makeMove({ from: 'h1', to: 'h2' }));
  assert.ok(lostRights.makeMove({ from: 'e8', to: 'd8' }));
  assert.ok(lostRights.makeMove({ from: 'h2', to: 'h1' }));
  assert.ok(lostRights.makeMove({ from: 'd8', to: 'e8' }));
  assert.equal(lostRights.makeMove({ from: 'e1', to: 'g1' }), null);
});

test('En passant capture, expiration, and horizontal pin edge case', () => {
  const g = new ChessGame();
  assert.ok(g.makeMove('e4'));
  assert.ok(g.makeMove('a6'));
  assert.ok(g.makeMove('e5'));
  assert.ok(g.makeMove('d5'));
  const ep = g.makeMove({ from: 'e5', to: 'd6' });
  assert.ok(ep, 'En passant move e5->d6 should be legal');
  assert.deepEqual(g.getPiece('d6'), { type: 'p', color: 'w' });
  assert.equal(g.getPiece('d5'), null, 'Captured pawn on d5 must be removed');

  // En passant expires after one turn
  const gExp = new ChessGame();
  assert.ok(gExp.makeMove('e4'));
  assert.ok(gExp.makeMove('a6'));
  assert.ok(gExp.makeMove('e5'));
  assert.ok(gExp.makeMove('d5'));
  assert.ok(gExp.makeMove('a3'));
  assert.ok(gExp.makeMove('a5'));
  assert.equal(gExp.makeMove({ from: 'e5', to: 'd6' }), null, 'Expired en passant must be illegal');

  // Horizontal pin edge case: White K on a5, White P on b5, Black P on c5 (just double-pushed), Black R on h5
  const pinned = new ChessGame('8/8/8/KPp4r/8/8/8/6k1 w - c6 0 1');
  const epPinned = pinned.makeMove({ from: 'b5', to: 'c6' });
  assert.equal(epPinned, null, 'En passant that exposes king to horizontal rook pin must be illegal');
});

test('Pawn promotion to all 4 piece types (q, r, b, n)', () => {
  for (const promo of ['q', 'r', 'b', 'n']) {
    const g = new ChessGame('7k/4P3/8/8/8/8/8/4K3 w - - 0 1');
    const m = g.makeMove({ from: 'e7', to: 'e8', promotion: promo });
    assert.ok(m, `Promotion to ${promo} should succeed`);
    assert.equal(m.promotion, promo);
    assert.deepEqual(g.getPiece('e8'), { type: promo, color: 'w' });
  }
});

console.log('\n=== Rules: Game Over Conditions ===');

test("Checkmate: Fool's mate, Scholar's mate, and Back-rank mate", () => {
  // Fool's mate
  const fools = new ChessGame();
  for (const san of ['f3', 'e5', 'g4', 'Qh4#']) {
    assert.ok(fools.makeMove(san), `Fool's mate move ${san} failed`);
  }
  const s1 = fools.getStatus();
  assert.equal(s1.isOver, true);
  assert.equal(s1.result, '0-1');
  assert.equal(s1.reason, 'checkmate');
  assert.equal(s1.inCheck, true);

  // Scholar's mate
  const scholars = new ChessGame();
  for (const san of ['e4', 'e5', 'Qh5', 'Nc6', 'Bc4', 'Nf6', 'Qxf7#']) {
    assert.ok(scholars.makeMove(san), `Scholar's mate move ${san} failed`);
  }
  const s2 = scholars.getStatus();
  assert.equal(s2.isOver, true);
  assert.equal(s2.result, '1-0');
  assert.equal(s2.reason, 'checkmate');
  assert.equal(s2.inCheck, true);

  // Back-rank mate
  const backRank = new ChessGame('6k1/5ppp/8/8/8/8/8/3R2K1 w - - 0 1');
  assert.ok(backRank.makeMove({ from: 'd1', to: 'd8' }));
  const s3 = backRank.getStatus();
  assert.equal(s3.isOver, true);
  assert.equal(s3.result, '1-0');
  assert.equal(s3.reason, 'checkmate');
});

test('Stalemate detection', () => {
  const g = new ChessGame('7k/5Q2/6K1/8/8/8/8/8 b - - 0 1');
  const s = g.getStatus();
  assert.equal(s.isOver, true);
  assert.equal(s.result, '1/2-1/2');
  assert.equal(s.reason, 'stalemate');
  assert.equal(s.inCheck, false);
});

test('Insufficient material detection', () => {
  const drawFens = [
    '4k3/8/8/8/8/8/8/4K3 w - - 0 1',       // K vs K
    '4k3/8/8/8/8/8/3B4/4K3 w - - 0 1',     // K+B vs K
    '4k3/8/8/8/8/8/3N4/4K3 w - - 0 1',     // K+N vs K
    '4k3/8/2b5/8/8/5B2/8/4K3 w - - 0 1',   // K+B vs K+B same color
  ];
  for (const fen of drawFens) {
    const g = new ChessGame(fen);
    const s = g.getStatus();
    assert.equal(s.isOver, true, `Expected insufficient material for ${fen}`);
    assert.equal(s.result, '1/2-1/2');
    assert.equal(s.reason, 'insufficient');
  }

  // K+R vs K is NOT insufficient
  const sufficient = new ChessGame('4k3/8/8/8/8/8/3R4/4K3 w - - 0 1');
  assert.equal(sufficient.getStatus().isOver, false);
});

test('Threefold repetition detection', () => {
  const g = new ChessGame();
  const seq = ['Nf3', 'Nf6', 'Ng1', 'Ng8', 'Nf3', 'Nf6', 'Ng1', 'Ng8'];
  for (const san of seq) {
    assert.ok(g.makeMove(san), `Move ${san} failed`);
  }
  const s = g.getStatus();
  assert.equal(s.isOver, true);
  assert.equal(s.result, '1/2-1/2');
  assert.equal(s.reason, 'threefold');
});

test('50-move rule detection', () => {
  const g = new ChessGame('4k3/8/8/8/8/8/R7/4K3 w - - 99 60');
  assert.equal(g.getStatus().isOver, false);
  assert.ok(g.makeMove({ from: 'a2', to: 'a3' }));
  const s = g.getStatus();
  assert.equal(s.isOver, true);
  assert.equal(s.result, '1/2-1/2');
  assert.equal(s.reason, 'fifty-move');
});

console.log('\n=== Rules: Undo/Redo, Captured Pieces, FEN & PGN ===');

test('Undo/redo full state restoration across captures and castling', () => {
  const g = new ChessGame();
  const fens = [g.toFen()];
  const moves = ['e4', 'e5', 'Nf3', 'Nc6', 'Bb5', 'a6', 'Bxc6', 'dxc6', 'O-O'];

  for (const san of moves) {
    assert.ok(g.makeMove(san), `Move ${san} failed`);
    fens.push(g.toFen());
  }

  assert.equal(g.canUndo(), true);
  assert.equal(g.canRedo(), false);
  assert.equal(g.getHistory().length, moves.length);

  // Undo all
  for (let i = moves.length - 1; i >= 0; i--) {
    const undone = g.undo();
    assert.ok(undone);
    assert.equal(g.toFen(), fens[i]);
  }
  assert.equal(g.canUndo(), false);
  assert.equal(g.canRedo(), true);

  // Redo all
  for (let i = 1; i <= moves.length; i++) {
    const redone = g.redo();
    assert.ok(redone);
    assert.equal(g.toFen(), fens[i]);
  }
  assert.equal(g.canRedo(), false);

  // New move after undo clears redo stack
  g.undo();
  assert.equal(g.canRedo(), true);
  assert.ok(g.makeMove('d3'));
  assert.equal(g.canRedo(), false);
});

test('getCapturedPieces and materialDiff', () => {
  const g = new ChessGame();
  // White captures Black queen
  g.loadFen('4k3/8/8/3q4/8/8/3R4/4K3 w - - 0 1');
  assert.ok(g.makeMove({ from: 'd2', to: 'd5' }));
  const cap = g.getCapturedPieces();
  assert.ok(Array.isArray(cap.w));
  assert.ok(Array.isArray(cap.b));
  assert.ok(cap.w.includes('q'), 'White captured list should include q');
  assert.ok(cap.materialDiff > 0, 'White should be ahead in material');
});

test('FEN round-trip and PGN output', () => {
  const fen = 'r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4';
  const g1 = new ChessGame(fen);
  const g2 = new ChessGame(g1.toFen());
  assert.equal(g2.toFen(), fen);

  const pgnGame = new ChessGame();
  for (const san of ['e4', 'e5', 'Nf3', 'Nc6']) {
    pgnGame.makeMove(san);
  }
  const pgn = pgnGame.toPgn();
  assert.ok(pgn.includes('1. e4 e5'), `PGN missing move 1: ${pgn}`);
  assert.ok(pgn.includes('2. Nf3 Nc6'), `PGN missing move 2: ${pgn}`);
});

console.log('\n=== AI: Evaluation, Tactics & Levels ===');

test('formatEval formatting for centipawns and mates', () => {
  assert.equal(formatEval(145, null), '+1.45');
  assert.equal(formatEval(-30, null), '-0.30');
  assert.equal(formatEval(0, 2), 'M2');
  assert.equal(formatEval(0, -3), '-M3');
});

test('evaluateBoard reflects material advantage', () => {
  const start = new ChessGame();
  const startEval = evaluateBoard(start);
  assert.ok(Math.abs(startEval) < 120, `Start eval should be near 0, got ${startEval}`);

  const whiteUpQ = new ChessGame('4k3/8/8/8/8/8/3Q4/4K3 w - - 0 1');
  assert.ok(evaluateBoard(whiteUpQ) > 500, 'White up a queen should evaluate > +500cp');

  const blackUpQ = new ChessGame('4k3/3q4/8/8/8/8/8/4K3 w - - 0 1');
  assert.ok(evaluateBoard(blackUpQ) < -500, 'Black up a queen should evaluate < -500cp');
});

test('AI finds mate-in-1 for White and Black', () => {
  const ai = new ChessAI();

  const whiteMate = new ChessGame('6k1/5ppp/8/8/8/8/8/3R2K1 w - - 0 1');
  const resW = ai.analyze(whiteMate, { depth: 3, timeLimitMs: 1200, topN: 3 });
  assert.ok(resW.bestMove, 'Expected bestMove for White mate-in-1');
  assert.equal(resW.bestMove.from, 'd1');
  assert.equal(resW.bestMove.to, 'd8');
  assert.ok(resW.mateIn > 0, `Expected positive mateIn, got ${resW.mateIn}`);

  const blackMate = new ChessGame('3r2k1/8/8/8/8/8/5PPP/6K1 b - - 0 1');
  const resB = ai.analyze(blackMate, { depth: 3, timeLimitMs: 1200, topN: 3 });
  assert.ok(resB.bestMove, 'Expected bestMove for Black mate-in-1');
  assert.equal(resB.bestMove.from, 'd8');
  assert.equal(resB.bestMove.to, 'd1');
  assert.ok(resB.mateIn < 0, `Expected negative mateIn, got ${resB.mateIn}`);
});

test('AI captures hanging queen', () => {
  const ai = new ChessAI();
  const game = new ChessGame('4k3/8/8/3q4/8/8/3R4/4K3 w - - 0 1');
  const res = ai.analyze(game, { depth: 3, timeLimitMs: 1200, topN: 3 });
  assert.ok(res.bestMove);
  assert.equal(res.bestMove.from, 'd2');
  assert.equal(res.bestMove.to, 'd5');
  assert.ok(res.evalCp > 400, `Expected strong positive evalCp, got ${res.evalCp}`);
});

test('AI analyze returns valid topMoves with evalCp and Vietnamese reasons', () => {
  const ai = new ChessAI();
  const game = new ChessGame('r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3');
  const res = ai.analyze(game, { depth: 3, timeLimitMs: 1200, topN: 3 });

  assert.ok(res.bestMove);
  assert.equal(typeof res.evalCp, 'number');
  assert.ok(Array.isArray(res.topMoves));
  assert.ok(res.topMoves.length >= 1 && res.topMoves.length <= 3);

  const legal = game.getLegalMoves();
  for (const item of res.topMoves) {
    assert.ok(item.move);
    assert.ok(
      legal.some((m) => m.from === item.move.from && m.to === item.move.to),
      `Suggested move ${item.move.from}${item.move.to} must be legal`
    );
    assert.equal(typeof item.evalCp, 'number');
    assert.ok(Array.isArray(item.pv));
    assert.equal(typeof item.reason, 'string');
    assert.ok(item.reason.trim().length > 0, 'Reason must be a non-empty Vietnamese string');
  }
});

test('AI chooseMove works across all 4 difficulty levels quickly', () => {
  const ai = new ChessAI();
  const fen = 'r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/3P1N2/PPP2PPP/RNBQK2R b KQkq - 0 4';

  for (const level of ['easy', 'medium', 'hard', 'master']) {
    const game = new ChessGame(fen);
    const legal = game.getLegalMoves();
    const t0 = Date.now();
    const choice = ai.chooseMove(game, level);
    const elapsed = Date.now() - t0;

    assert.ok(choice && choice.move, `chooseMove(${level}) must return a move`);
    assert.ok(
      legal.some((m) => m.from === choice.move.from && m.to === choice.move.to),
      `chooseMove(${level}) returned illegal move ${choice.move.from}${choice.move.to}`
    );
    assert.ok(elapsed < 4000, `chooseMove(${level}) took too long: ${elapsed}ms`);
  }
});

console.log(`\nSummary: ${passed} passed, ${failed} failed (total ${passed + failed})`);
if (failed > 0) {
  process.exit(1);
}
