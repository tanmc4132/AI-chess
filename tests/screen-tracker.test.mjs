import assert from 'node:assert/strict';
import { ChessGame, START_FEN } from '../src/rules.js';
import { ChessAI } from '../src/ai.js';
import {
  extractSquareFeatures,
  autoDetectBoardRoi,
  ScreenBoardTracker,
} from '../src/screen-tracker.js';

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

// ============================================================================
// Synthetic RGBA Board Renderer
// ============================================================================

const LIGHT_SQ = [240, 217, 181];
const DARK_SQ = [181, 136, 99];

/**
 * Determine whether normalized pixel (u, v) in [0, 1]^2 lies inside a piece silhouette.
 * Returns 0 (outside), 1 (outline), or 2 (fill).
 * Distinct geometric silhouettes for each of the 6 piece types (p, r, n, b, q, k).
 */
function pieceMask(type, u, v) {
  const dx = u - 0.5;

  const inRect = (x0, y0, x1, y1) => u >= x0 && u <= x1 && v >= y0 && v <= y1;
  const inCircle = (cx, cy, r) => (u - cx) ** 2 + (v - cy) ** 2 <= r * r;

  let inside = false;
  switch (type) {
    case 'p': {
      // Small round head + narrow neck + medium base
      inside =
        inCircle(0.5, 0.34, 0.13) ||
        inRect(0.42, 0.44, 0.58, 0.66) ||
        inRect(0.28, 0.66, 0.72, 0.80);
      break;
    }
    case 'r': {
      // Crenellated top + thick rectangular tower + wide base
      inside =
        inRect(0.24, 0.20, 0.34, 0.34) ||
        inRect(0.45, 0.20, 0.55, 0.34) ||
        inRect(0.66, 0.20, 0.76, 0.34) ||
        inRect(0.24, 0.32, 0.76, 0.42) ||
        inRect(0.32, 0.42, 0.68, 0.72) ||
        inRect(0.22, 0.72, 0.78, 0.84);
      break;
    }
    case 'n': {
      // Asymmetric knight facing left: snout + curved neck + base
      inside =
        inRect(0.22, 0.28, 0.56, 0.42) ||
        inRect(0.42, 0.20, 0.68, 0.54) ||
        inRect(0.48, 0.46, 0.72, 0.72) ||
        inRect(0.26, 0.72, 0.76, 0.84);
      break;
    }
    case 'b': {
      // Pointed mitre diamond + ball on top + base
      const diamond = Math.abs(dx) * 1.9 + Math.abs(v - 0.48) < 0.30;
      const slash = Math.abs((u - 0.52) - (v - 0.45)) < 0.035 && v > 0.34 && v < 0.56;
      inside =
        (inCircle(0.5, 0.21, 0.06) || diamond || inRect(0.28, 0.72, 0.72, 0.84)) && !slash;
      break;
    }
    case 'q': {
      // 3 crown spikes + wide flared body + wide base
      const leftSpike = u >= 0.20 && u <= 0.32 && v >= 0.20 && v <= 0.46;
      const midSpike = u >= 0.44 && u <= 0.56 && v >= 0.16 && v <= 0.46;
      const rightSpike = u >= 0.68 && u <= 0.80 && v >= 0.20 && v <= 0.46;
      const skirt = v >= 0.44 && v <= 0.76 && Math.abs(dx) <= 0.18 + (v - 0.44) * 0.42;
      inside =
        leftSpike ||
        midSpike ||
        rightSpike ||
        inCircle(0.26, 0.20, 0.055) ||
        inCircle(0.50, 0.16, 0.055) ||
        inCircle(0.74, 0.20, 0.055) ||
        skirt ||
        inRect(0.22, 0.76, 0.78, 0.86);
      break;
    }
    case 'k': {
      // Cross on top + broad oval torso + wide base
      const cross = inRect(0.46, 0.12, 0.54, 0.32) || inRect(0.38, 0.18, 0.62, 0.25);
      const torso = ((u - 0.5) / 0.28) ** 2 + ((v - 0.54) / 0.20) ** 2 <= 1;
      inside = cross || torso || inRect(0.24, 0.72, 0.76, 0.85);
      break;
    }
  }

  return inside ? 2 : 0;
}

/**
 * Render an 8x8 ChessGame (or 8x8 board array) into a synthetic RGBA imageData buffer.
 */
function renderBoard(gameOrBoard, opts = {}) {
  const {
    boardSize = 256,
    flipped = false,
    offsetX = 0,
    offsetY = 0,
    frameWidth = boardSize + offsetX * 2,
    frameHeight = boardSize + offsetY * 2,
    bgColor = [24, 26, 32],
    seed = 0,
    noiseAmp = 0,
    partialOverlay = null, // { row, col, color: [r,g,b], alpha }
    highlights = null, // { e2: { color: [r,g,b], alpha: 0.65 }, ... }
    legalDots = null, // { e6: { color: [0,0,0], alpha: 0.25, radius: 0.16 }, ... }
  } = opts;

  const board = typeof gameOrBoard.getBoard === 'function' ? gameOrBoard.getBoard() : gameOrBoard;
  const data = new Uint8ClampedArray(frameWidth * frameHeight * 4);

  // Fill background
  for (let i = 0; i < frameWidth * frameHeight; i++) {
    const idx = i * 4;
    data[idx] = bgColor[0];
    data[idx + 1] = bgColor[1];
    data[idx + 2] = bgColor[2];
    data[idx + 3] = 255;
  }

  // Deterministic pseudo-random noise helper
  let rng = (seed * 1664525 + 1013904223) >>> 0;
  const nextNoise = () => {
    if (!noiseAmp) return 0;
    rng = (rng * 1664525 + 1013904223) >>> 0;
    return (((rng >>> 16) / 65535) * 2 - 1) * noiseAmp;
  };

  const sqSize = boardSize / 8;

  for (let vRow = 0; vRow < 8; vRow++) {
    for (let vCol = 0; vCol < 8; vCol++) {
      const cRow = flipped ? 7 - vRow : vRow;
      const cCol = flipped ? 7 - vCol : vCol;
      const isLight = (cRow + cCol) % 2 === 0;
      const baseSqColor = isLight ? LIGHT_SQ : DARK_SQ;
      const sqName = 'abcdefgh'[cCol] + String(8 - cRow);
      let sqColor = baseSqColor;
      if (highlights && highlights[sqName]) {
        const hl = highlights[sqName];
        if (Array.isArray(hl)) {
          sqColor = hl;
        } else {
          const a = hl.alpha ?? 0.65;
          sqColor = [
            Math.round(baseSqColor[0] * (1 - a) + hl.color[0] * a),
            Math.round(baseSqColor[1] * (1 - a) + hl.color[1] * a),
            Math.round(baseSqColor[2] * (1 - a) + hl.color[2] * a),
          ];
        }
      }
      const piece = board[cRow][cCol];

      const xStart = Math.round(offsetX + vCol * sqSize);
      const yStart = Math.round(offsetY + vRow * sqSize);
      const xEnd = Math.round(offsetX + (vCol + 1) * sqSize);
      const yEnd = Math.round(offsetY + (vRow + 1) * sqSize);

      for (let py = yStart; py < yEnd; py++) {
        if (py < 0 || py >= frameHeight) continue;
        const v = (py - yStart + 0.5) / (yEnd - yStart);
        for (let px = xStart; px < xEnd; px++) {
          if (px < 0 || px >= frameWidth) continue;
          const u = (px - xStart + 0.5) / (xEnd - xStart);

          let r = sqColor[0];
          let g = sqColor[1];
          let b = sqColor[2];

          if (piece) {
            const m = pieceMask(piece.type, u, v);
            if (m > 0) {
              // Check neighbor for simple 1px dark/light outline
              const step = 1 / sqSize;
              const isEdge =
                pieceMask(piece.type, u - step, v) === 0 ||
                pieceMask(piece.type, u + step, v) === 0 ||
                pieceMask(piece.type, u, v - step) === 0 ||
                pieceMask(piece.type, u, v + step) === 0;

              if (piece.color === 'w') {
                if (isEdge) {
                  r = 35; g = 35; b = 38;
                } else {
                  r = 250; g = 250; b = 248;
                }
              } else {
                if (isEdge) {
                  r = 185; g = 185; b = 195;
                } else {
                  r = 28; g = 30; b = 36;
                }
              }
            }
          }

          if (legalDots && legalDots[sqName]) {
            const dot = legalDots[sqName];
            const dotRadius = dot.radius ?? 0.16;
            const du = u - 0.5;
            const dv = v - 0.5;
            if (du * du + dv * dv <= dotRadius * dotRadius) {
              const a = dot.alpha ?? 0.28;
              const col = dot.color ?? [20, 20, 20];
              r = r * (1 - a) + col[0] * a;
              g = g * (1 - a) + col[1] * a;
              b = b * (1 - a) + col[2] * a;
            }
          }

          if (partialOverlay && partialOverlay.row === vRow && partialOverlay.col === vCol) {
            const a = partialOverlay.alpha ?? 0.6;
            r = r * (1 - a) + partialOverlay.color[0] * a;
            g = g * (1 - a) + partialOverlay.color[1] * a;
            b = b * (1 - a) + partialOverlay.color[2] * a;
          }

          const n = nextNoise();
          const idx = (py * frameWidth + px) * 4;
          data[idx] = Math.max(0, Math.min(255, Math.round(r + n)));
          data[idx + 1] = Math.max(0, Math.min(255, Math.round(g + n)));
          data[idx + 2] = Math.max(0, Math.min(255, Math.round(b + n)));
          data[idx + 3] = 255;
        }
      }
    }
  }

  return { data, width: frameWidth, height: frameHeight };
}

function fullRoi(size = 256) {
  return { x: 0, y: 0, width: size, height: size };
}

// ============================================================================
// 1. extractSquareFeatures
// ============================================================================

console.log('=== Vision: extractSquareFeatures ===');

test('extracts valid 8x8 features from cropped ROI inside larger 400x300 frame', () => {
  const game = new ChessGame();
  const roi = { x: 72, y: 22, width: 256, height: 256 };
  const frame = renderBoard(game, {
    boardSize: 256,
    offsetX: roi.x,
    offsetY: roi.y,
    frameWidth: 400,
    frameHeight: 300,
  });

  const features = extractSquareFeatures(frame, roi);
  assert.equal(features.length, 8);
  for (let r = 0; r < 8; r++) {
    assert.equal(features[r].length, 8);
    for (let c = 0; c < 8; c++) {
      const f = features[r][c];
      assert.ok(f.luma instanceof Float32Array, 'luma should be Float32Array');
      assert.equal(f.luma.length, 144, 'default gridSampleSize=12 -> 144 samples');
      assert.ok(f.rgb instanceof Float32Array, 'rgb should be Float32Array');
      assert.equal(typeof f.centerLuma, 'number');
      assert.equal(typeof f.edgeEnergy, 'number');
      assert.equal(typeof f.meanR, 'number');
      assert.equal(typeof f.meanG, 'number');
      assert.equal(typeof f.meanB, 'number');
    }
  }

  // Empty light square e4 (row 4, col 4) should be brighter than empty dark square d4 (row 4, col 3)
  const e4 = features[4][4];
  const d4 = features[4][3];
  assert.ok(e4.centerLuma > d4.centerLuma + 20, `Light square luma (${e4.centerLuma}) should exceed dark (${d4.centerLuma})`);
  assert.ok(e4.meanR > d4.meanR + 20);

  // Occupied square e1 (row 7, col 4: white king) should have much higher edge energy than empty e4
  const e1 = features[7][4];
  assert.ok(e1.edgeEnergy > e4.edgeEnergy + 5, `Occupied square edgeEnergy (${e1.edgeEnergy}) should exceed empty (${e4.edgeEnergy})`);
});

test('supports custom gridSampleSize', () => {
  const game = new ChessGame();
  const frame = renderBoard(game, { boardSize: 256 });
  const features = extractSquareFeatures(frame, fullRoi(256), 8);
  assert.equal(features[0][0].luma.length, 64);
});

// ============================================================================
// 2. autoDetectBoardRoi
// ============================================================================

console.log('\n=== Vision: autoDetectBoardRoi ===');

test('locates synthetic 8x8 checkerboard inside larger dark-background frame', () => {
  const emptyBoard = Array.from({ length: 8 }, () => Array(8).fill(null));
  const expected = { x: 96, y: 48, width: 256, height: 256 };
  const frame = renderBoard(emptyBoard, {
    boardSize: expected.width,
    offsetX: expected.x,
    offsetY: expected.y,
    frameWidth: 480,
    frameHeight: 360,
    bgColor: [18, 20, 26],
  });

  const detected = autoDetectBoardRoi(frame);
  assert.ok(detected, 'autoDetectBoardRoi should detect the checkerboard');
  assert.ok(Math.abs(detected.x - expected.x) <= 28, `x=${detected.x} expected ~${expected.x}`);
  assert.ok(Math.abs(detected.y - expected.y) <= 28, `y=${detected.y} expected ~${expected.y}`);
  assert.ok(Math.abs(detected.width - expected.width) <= 36, `width=${detected.width} expected ~${expected.width}`);
  assert.ok(Math.abs(detected.height - expected.height) <= 36, `height=${detected.height} expected ~${expected.height}`);
});

test('locates starting position board with pieces inside larger dark frame', () => {
  const game = new ChessGame();
  const expected = { x: 80, y: 40, width: 256, height: 256 };
  const frame = renderBoard(game, {
    boardSize: expected.width,
    offsetX: expected.x,
    offsetY: expected.y,
    frameWidth: 480,
    frameHeight: 360,
    bgColor: [16, 18, 24],
  });

  const detected = autoDetectBoardRoi(frame);
  assert.ok(detected, 'autoDetectBoardRoi should detect starting position board');
  assert.ok(Math.abs(detected.x - expected.x) <= 32, `x=${detected.x} expected ~${expected.x}`);
  assert.ok(Math.abs(detected.y - expected.y) <= 32, `y=${detected.y} expected ~${expected.y}`);
  assert.ok(Math.abs(detected.width - expected.width) <= 40, `width=${detected.width} expected ~${expected.width}`);
  assert.ok(Math.abs(detected.height - expected.height) <= 40, `height=${detected.height} expected ~${expected.height}`);
});

test('returns null on blank solid-color frame', () => {
  const width = 320;
  const height = 240;
  const data = new Uint8ClampedArray(width * height * 4);
  for (let i = 0; i < width * height; i++) {
    data[i * 4] = 30;
    data[i * 4 + 1] = 32;
    data[i * 4 + 2] = 38;
    data[i * 4 + 3] = 255;
  }
  const detected = autoDetectBoardRoi({ data, width, height });
  assert.equal(detected, null);
});

// ============================================================================
// 3. ScreenBoardTracker: Calibration & Template Persistence
// ============================================================================

console.log('\n=== Vision: Calibration & Persistence ===');

test('calibrateFromStartPosition and exportTemplates/importTemplates round-trip', () => {
  const game = new ChessGame();
  const frame = renderBoard(game, { boardSize: 256 });
  const features = extractSquareFeatures(frame, fullRoi(256));

  const tracker = new ScreenBoardTracker();
  assert.equal(tracker.hasTemplates(), false);
  const uncal = tracker.recognizeFullBoard(features);
  assert.equal(uncal.ok, false);

  const cal = tracker.calibrateFromStartPosition(features);
  assert.equal(cal.ok, true);
  assert.ok(cal.pieceCount >= 12, `Expected >=12 piece templates, got ${cal.pieceCount}`);
  assert.equal(tracker.hasTemplates(), true);

  // JSON round-trip (simulating localStorage)
  const exported = tracker.exportTemplates();
  const serialized = JSON.stringify(exported);
  const parsed = JSON.parse(serialized);

  const tracker2 = new ScreenBoardTracker();
  assert.equal(tracker2.hasTemplates(), false);
  tracker2.importTemplates(parsed);
  assert.equal(tracker2.hasTemplates(), true);

  const rec = tracker2.recognizeFullBoard(features);
  assert.equal(rec.ok, true);
  assert.equal(rec.fenPlacement, START_FEN.split(' ')[0]);
});

// ============================================================================
// 4. ScreenBoardTracker: detectMove (Standard, Capture, Castling, EP, Promotion)
// ============================================================================

console.log('\n=== Vision: Move Detection ===');

function feedUntilMatched(tracker, game, frameOpts = {}, stabilityFrames = 2) {
  const frame = renderBoard(game, { boardSize: 256, ...frameOpts });
  const features = extractSquareFeatures(frame, fullRoi(256));
  let res = null;
  for (let i = 0; i < stabilityFrames; i++) {
    res = tracker.detectMove(features, game);
  }
  return res;
}

test('detectMove returns unchanged when board has not changed', () => {
  const game = new ChessGame();
  const tracker = new ScreenBoardTracker({ stabilityFrames: 2 });
  const f0 = extractSquareFeatures(renderBoard(game, { boardSize: 256 }), fullRoi(256));
  tracker.setReferenceFrame(f0);

  const res = tracker.detectMove(f0, game);
  assert.equal(res.status, 'unchanged');
  assert.deepEqual(res.changedSquares, []);
});

test('detectMove detects opening sequence e2-e4, e7-e5, Ng1-f3', () => {
  const simGame = new ChessGame();
  const visualGame = new ChessGame();
  const tracker = new ScreenBoardTracker({ stabilityFrames: 2 });

  const fStart = extractSquareFeatures(renderBoard(visualGame, { boardSize: 256 }), fullRoi(256));
  tracker.calibrateFromStartPosition(fStart);
  tracker.setReferenceFrame(fStart);

  const moves = [
    { from: 'e2', to: 'e4' },
    { from: 'e7', to: 'e5' },
    { from: 'g1', to: 'f3' },
  ];

  for (const expected of moves) {
    assert.ok(visualGame.makeMove(expected));
    const frame = renderBoard(visualGame, { boardSize: 256 });
    const features = extractSquareFeatures(frame, fullRoi(256));

    // Frame 1 -> unstable, Frame 2 -> matched
    const r1 = tracker.detectMove(features, simGame);
    assert.equal(r1.status, 'unstable', `Expected unstable on 1st frame of ${expected.from}-${expected.to}`);

    const r2 = tracker.detectMove(features, simGame);
    assert.equal(r2.status, 'matched', `Expected matched on 2nd frame of ${expected.from}-${expected.to}, got ${r2.status}`);
    assert.equal(r2.move.from, expected.from);
    assert.equal(r2.move.to, expected.to);
    assert.ok(simGame.makeMove(r2.move));
  }
});

test('detectMove detects captures', () => {
  const simGame = new ChessGame();
  const visualGame = new ChessGame();
  const tracker = new ScreenBoardTracker({ stabilityFrames: 2 });

  const fStart = extractSquareFeatures(renderBoard(visualGame, { boardSize: 256 }), fullRoi(256));
  tracker.calibrateFromStartPosition(fStart);

  // Set up Scandinavian: 1. e4 d5
  for (const m of ['e4', 'd5']) {
    simGame.makeMove(m);
    visualGame.makeMove(m);
  }
  tracker.setReferenceFrame(extractSquareFeatures(renderBoard(visualGame, { boardSize: 256 }), fullRoi(256)));

  // Now White plays exd5
  assert.ok(visualGame.makeMove({ from: 'e4', to: 'd5' }));
  const fAfter = extractSquareFeatures(renderBoard(visualGame, { boardSize: 256 }), fullRoi(256));
  tracker.detectMove(fAfter, simGame);
  const res = tracker.detectMove(fAfter, simGame);

  assert.equal(res.status, 'matched');
  assert.equal(res.move.from, 'e4');
  assert.equal(res.move.to, 'd5');
  assert.equal(res.move.captured, 'p');
});

test('detectMove detects kingside castling (O-O)', () => {
  const fen = 'r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4';
  const simGame = new ChessGame(fen);
  const visualGame = new ChessGame(fen);
  const tracker = new ScreenBoardTracker({ stabilityFrames: 2 });

  // Calibrate from start position first
  const startFeatures = extractSquareFeatures(renderBoard(new ChessGame(), { boardSize: 256 }), fullRoi(256));
  tracker.calibrateFromStartPosition(startFeatures);
  tracker.setReferenceFrame(extractSquareFeatures(renderBoard(visualGame, { boardSize: 256 }), fullRoi(256)));

  assert.ok(visualGame.makeMove('O-O'));
  const fAfter = extractSquareFeatures(renderBoard(visualGame, { boardSize: 256 }), fullRoi(256));
  tracker.detectMove(fAfter, simGame);
  const res = tracker.detectMove(fAfter, simGame);

  assert.equal(res.status, 'matched', `Expected castling match, got ${res.status}`);
  assert.equal(res.move.from, 'e1');
  assert.equal(res.move.to, 'g1');
  assert.equal(res.move.san, 'O-O');
});

test('detectMove detects en passant capture', () => {
  const fen = 'rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3';
  const simGame = new ChessGame(fen);
  const visualGame = new ChessGame(fen);
  const tracker = new ScreenBoardTracker({ stabilityFrames: 2 });

  const startFeatures = extractSquareFeatures(renderBoard(new ChessGame(), { boardSize: 256 }), fullRoi(256));
  tracker.calibrateFromStartPosition(startFeatures);
  tracker.setReferenceFrame(extractSquareFeatures(renderBoard(visualGame, { boardSize: 256 }), fullRoi(256)));

  assert.ok(visualGame.makeMove({ from: 'e5', to: 'd6' }));
  const fAfter = extractSquareFeatures(renderBoard(visualGame, { boardSize: 256 }), fullRoi(256));
  tracker.detectMove(fAfter, simGame);
  const res = tracker.detectMove(fAfter, simGame);

  assert.equal(res.status, 'matched', `Expected en passant match, got ${res.status}`);
  assert.equal(res.move.from, 'e5');
  assert.equal(res.move.to, 'd6');
});

test('detectMove detects pawn promotion (Queen and underpromotion to Knight)', () => {
  const fen = '8/4P2k/8/8/8/8/8/4K3 w - - 0 1';
  const startFeatures = extractSquareFeatures(renderBoard(new ChessGame(), { boardSize: 256 }), fullRoi(256));

  // Queen promotion
  {
    const simGame = new ChessGame(fen);
    const visualGame = new ChessGame(fen);
    const tracker = new ScreenBoardTracker({ stabilityFrames: 2 });
    tracker.calibrateFromStartPosition(startFeatures);
    tracker.setReferenceFrame(extractSquareFeatures(renderBoard(visualGame, { boardSize: 256 }), fullRoi(256)));

    assert.ok(visualGame.makeMove({ from: 'e7', to: 'e8', promotion: 'q' }));
    const fAfter = extractSquareFeatures(renderBoard(visualGame, { boardSize: 256 }), fullRoi(256));
    tracker.detectMove(fAfter, simGame);
    const res = tracker.detectMove(fAfter, simGame);

    assert.equal(res.status, 'matched');
    assert.equal(res.move.from, 'e7');
    assert.equal(res.move.to, 'e8');
    assert.equal(res.move.promotion, 'q');
  }

  // Knight underpromotion (when calibrated)
  {
    const simGame = new ChessGame(fen);
    const visualGame = new ChessGame(fen);
    const tracker = new ScreenBoardTracker({ stabilityFrames: 2 });
    tracker.calibrateFromStartPosition(startFeatures);
    tracker.setReferenceFrame(extractSquareFeatures(renderBoard(visualGame, { boardSize: 256 }), fullRoi(256)));

    assert.ok(visualGame.makeMove({ from: 'e7', to: 'e8', promotion: 'n' }));
    const fAfter = extractSquareFeatures(renderBoard(visualGame, { boardSize: 256 }), fullRoi(256));
    tracker.detectMove(fAfter, simGame);
    const res = tracker.detectMove(fAfter, simGame);

    assert.equal(res.status, 'matched');
    assert.equal(res.move.from, 'e7');
    assert.equal(res.move.to, 'e8');
    assert.equal(res.move.promotion, 'n');
  }
});

test('detectMove works with flipped = true (Black at bottom)', () => {
  const simGame = new ChessGame();
  const visualGame = new ChessGame();
  const tracker = new ScreenBoardTracker({ flipped: true, stabilityFrames: 2 });
  assert.equal(tracker.getFlipped(), true);

  const fStart = extractSquareFeatures(
    renderBoard(visualGame, { boardSize: 256, flipped: true }),
    fullRoi(256)
  );
  const cal = tracker.calibrateFromStartPosition(fStart);
  assert.equal(cal.ok, true);
  tracker.setReferenceFrame(fStart);

  for (const expected of [
    { from: 'e2', to: 'e4' },
    { from: 'e7', to: 'e5' },
    { from: 'g1', to: 'f3' },
  ]) {
    assert.ok(visualGame.makeMove(expected));
    const fNext = extractSquareFeatures(
      renderBoard(visualGame, { boardSize: 256, flipped: true }),
      fullRoi(256)
    );
    tracker.detectMove(fNext, simGame);
    const res = tracker.detectMove(fNext, simGame);
    assert.equal(res.status, 'matched', `Flipped move ${expected.from}-${expected.to} failed: ${res.status}`);
    assert.equal(res.move.from, expected.from);
    assert.equal(res.move.to, expected.to);
    assert.ok(simGame.makeMove(res.move));
  }
});

test('stability debouncing rejects single noisy/intermediate frame and confirms after stabilityFrames', () => {
  const simGame = new ChessGame();
  const visualGame = new ChessGame();
  const tracker = new ScreenBoardTracker({ stabilityFrames: 3 });

  const fStart = extractSquareFeatures(renderBoard(visualGame, { boardSize: 256 }), fullRoi(256));
  tracker.calibrateFromStartPosition(fStart);
  tracker.setReferenceFrame(fStart);

  // Intermediate/noisy frame: overlay cursor/drag artifact on e3 while e2-e4 hasn't settled
  const noisyFrame = renderBoard(visualGame, {
    boardSize: 256,
    partialOverlay: { row: 5, col: 4, color: [255, 40, 40], alpha: 0.75 },
  });
  const fNoisy = extractSquareFeatures(noisyFrame, fullRoi(256));
  const rNoisy = tracker.detectMove(fNoisy, simGame);
  assert.equal(rNoisy.status, 'unstable');

  // Now play e2-e4 cleanly
  assert.ok(visualGame.makeMove({ from: 'e2', to: 'e4' }));
  const fClean = extractSquareFeatures(renderBoard(visualGame, { boardSize: 256 }), fullRoi(256));

  const r1 = tracker.detectMove(fClean, simGame);
  assert.equal(r1.status, 'unstable', 'Frame 1/3 should be unstable');

  const r2 = tracker.detectMove(fClean, simGame);
  assert.equal(r2.status, 'unstable', 'Frame 2/3 should be unstable');

  const r3 = tracker.detectMove(fClean, simGame);
  assert.equal(r3.status, 'matched', 'Frame 3/3 should be matched');
  assert.equal(r3.move.from, 'e2');
  assert.equal(r3.move.to, 'e4');
});

// ============================================================================
// 5. recognizeFullBoard
// ============================================================================

console.log('\n=== Vision: recognizeFullBoard ===');

test('recognizeFullBoard reconstructs a mid-game board accurately (normal and flipped)', () => {
  const midFen = 'r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 7';
  const midGame = new ChessGame(midFen);
  const expectedPlacement = midFen.split(' ')[0];

  // Normal orientation
  {
    const tracker = new ScreenBoardTracker({ flipped: false });
    const fStart = extractSquareFeatures(renderBoard(new ChessGame(), { boardSize: 256 }), fullRoi(256));
    tracker.calibrateFromStartPosition(fStart);

    const fMid = extractSquareFeatures(renderBoard(midGame, { boardSize: 256 }), fullRoi(256));
    const rec = tracker.recognizeFullBoard(fMid);
    assert.equal(rec.ok, true);
    assert.equal(rec.fenPlacement, expectedPlacement);
    assert.ok(rec.confidence > 0.7, `Expected high confidence, got ${rec.confidence}`);
  }

  // Flipped orientation
  {
    const tracker = new ScreenBoardTracker({ flipped: true });
    const fStart = extractSquareFeatures(
      renderBoard(new ChessGame(), { boardSize: 256, flipped: true }),
      fullRoi(256)
    );
    tracker.calibrateFromStartPosition(fStart);

    const fMid = extractSquareFeatures(
      renderBoard(midGame, { boardSize: 256, flipped: true }),
      fullRoi(256)
    );
    const rec = tracker.recognizeFullBoard(fMid);
    assert.equal(rec.ok, true);
    assert.equal(rec.fenPlacement, expectedPlacement);
  }
});

const gridOf = (game) => game.getBoard().map((row) => row.map((c) => (c ? c.color + c.type : null)));

test('calibrateFromGrid learns templates from a mid-game position (joining a game in progress)', () => {
  const midGame = new ChessGame('r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 7');
  const later = new ChessGame('r1bq1rk1/ppp2ppp/2n2n2/2bpp3/2B1P3/2NP1N2/PPP2PPP/R1BQR1K1 w - - 0 8');
  for (const flipped of [false, true]) {
    const tracker = new ScreenBoardTracker({ flipped });
    const fMid = extractSquareFeatures(renderBoard(midGame, { boardSize: 256, flipped }), fullRoi(256));
    assert.equal(tracker.calibrateFromGrid(fMid, gridOf(midGame)).ok, true);
    const fLater = extractSquareFeatures(renderBoard(later, { boardSize: 256, flipped }), fullRoi(256));
    assert.equal(tracker.recognizeFullBoard(fLater).fenPlacement, later.toFen().split(' ')[0]);
  }
});

test('calibrateFromGrid reports missing piece types, and reuses existing templates for them', () => {
  const noQueens = new ChessGame('r1b2rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1B2RK1 w - - 0 9');
  const fNoQ = extractSquareFeatures(renderBoard(noQueens, { boardSize: 256 }), fullRoi(256));

  const fresh = new ScreenBoardTracker();
  const res = fresh.calibrateFromGrid(fNoQ, gridOf(noQueens));
  assert.equal(res.ok, false);
  assert.deepEqual(res.missing.sort(), ['bq', 'wq']);
  assert.equal(fresh.hasTemplates(), false);

  const tracker = new ScreenBoardTracker();
  tracker.calibrateFromStartPosition(extractSquareFeatures(renderBoard(new ChessGame(), { boardSize: 256 }), fullRoi(256)));
  assert.equal(tracker.calibrateFromGrid(fNoQ, gridOf(noQueens)).ok, true);
  assert.equal(tracker.recognizeFullBoard(fNoQ).fenPlacement, noQueens.toFen().split(' ')[0]);
});

// ============================================================================
// 6. End-to-End Pipeline: ScreenBoardTracker -> ChessGame -> ChessAI
// ============================================================================

console.log('\n=== Vision: End-to-End Pipeline ===');

test('synthetic frame sequence -> detectMove -> ChessGame -> ChessAI.analyze', () => {
  const simGame = new ChessGame();
  const visualGame = new ChessGame();
  const ai = new ChessAI();
  const tracker = new ScreenBoardTracker({ stabilityFrames: 2 });

  const roi = { x: 40, y: 30, width: 256, height: 256 };
  const renderOpts = { boardSize: 256, offsetX: roi.x, offsetY: roi.y, frameWidth: 360, frameHeight: 320 };

  const f0 = extractSquareFeatures(renderBoard(visualGame, renderOpts), roi);
  tracker.calibrateFromStartPosition(f0);
  tracker.setReferenceFrame(f0);

  const sequence = ['e4', 'e5', 'Nf3', 'Nc6', 'Bc4', 'Nf6'];
  for (const san of sequence) {
    const played = visualGame.makeMove(san);
    assert.ok(played, `Visual move ${san} must be legal`);

    const fNext = extractSquareFeatures(renderBoard(visualGame, renderOpts), roi);
    const r1 = tracker.detectMove(fNext, simGame);
    assert.equal(r1.status, 'unstable');
    const r2 = tracker.detectMove(fNext, simGame);
    assert.equal(r2.status, 'matched', `Pipeline failed to detect ${san}: ${r2.status}`);
    assert.equal(r2.move.san, played.san);

    const applied = simGame.makeMove(r2.move);
    assert.ok(applied);

    const analysis = ai.analyze(simGame, { depth: 2, timeLimitMs: 500, topN: 3 });
    assert.ok(analysis.bestMove, `AI should produce bestMove after ${san}`);
    assert.ok(Array.isArray(analysis.topMoves) && analysis.topMoves.length >= 1);
  }

  assert.equal(simGame.toFen(), visualGame.toFen());
  assert.equal(simGame.getHistory().length, sequence.length);
});

// ============================================================================
// 7. Real-World Regression Tests: Highlights, Check, 2-Ply Jump, Non-Suggested
// ============================================================================

console.log('\n=== Vision: Real-World Regression Tests ===');

// Chess.com / Lichess style yellow last-move tint and red check glow
const LAST_MOVE_YELLOW = { color: [246, 246, 105], alpha: 0.65 };
const CHECK_RED = { color: [235, 64, 52], alpha: 0.72 };

function makeLastMoveHighlights(from, to, extra = {}) {
  return {
    [from]: LAST_MOVE_YELLOW,
    [to]: LAST_MOVE_YELLOW,
    ...extra,
  };
}

test('Chess.com/Lichess last-move yellow highlights: tracks e2-e4, d7-d5, Ng1-f3 (calibrated AND uncalibrated)', () => {
  for (const calibrated of [true, false]) {
    const simGame = new ChessGame();
    const visualGame = new ChessGame();
    const tracker = new ScreenBoardTracker({ stabilityFrames: 2 });

    const fStart = extractSquareFeatures(renderBoard(visualGame, { boardSize: 256 }), fullRoi(256));
    if (calibrated) {
      tracker.calibrateFromStartPosition(fStart);
    }
    tracker.setReferenceFrame(fStart);

    const sequence = [
      { from: 'e2', to: 'e4' },
      { from: 'd7', to: 'd5' },
      { from: 'g1', to: 'f3' },
    ];

    for (const expected of sequence) {
      assert.ok(visualGame.makeMove(expected));
      // Only the latest move's from/to squares are highlighted yellow; previous move's yellow is removed
      const highlights = makeLastMoveHighlights(expected.from, expected.to);
      const frame = renderBoard(visualGame, { boardSize: 256, highlights });
      const features = extractSquareFeatures(frame, fullRoi(256));

      const r1 = tracker.detectMove(features, simGame);
      assert.equal(
        r1.status,
        'unstable',
        `[${calibrated ? 'cal' : 'uncal'}] Expected unstable on 1st frame of ${expected.from}-${expected.to}, got ${r1.status}`
      );

      const r2 = tracker.detectMove(features, simGame);
      assert.equal(
        r2.status,
        'matched',
        `[${calibrated ? 'cal' : 'uncal'}] Expected matched on 2nd frame of ${expected.from}-${expected.to}, got ${r2.status}`
      );
      assert.equal(r2.move.from, expected.from);
      assert.equal(r2.move.to, expected.to);
      assert.ok(simGame.makeMove(r2.move));
    }

    assert.equal(simGame.toFen(), visualGame.toFen());
  }
});

test('Check highlight interference: red king highlight appears on check and clears on reply (calibrated AND uncalibrated)', () => {
  for (const calibrated of [true, false]) {
    const simGame = new ChessGame();
    const visualGame = new ChessGame();
    const tracker = new ScreenBoardTracker({ stabilityFrames: 2 });

    const fStart = extractSquareFeatures(renderBoard(visualGame, { boardSize: 256 }), fullRoi(256));
    if (calibrated) {
      tracker.calibrateFromStartPosition(fStart);
    }

    // Reach 1. e4 f6 (ready for 2. Qh5+ giving check to Black king on e8)
    for (const m of [{ from: 'e2', to: 'e4' }, { from: 'f7', to: 'f6' }]) {
      assert.ok(simGame.makeMove(m));
      assert.ok(visualGame.makeMove(m));
    }
    const fBeforeCheck = extractSquareFeatures(
      renderBoard(visualGame, {
        boardSize: 256,
        highlights: makeLastMoveHighlights('f7', 'f6'),
      }),
      fullRoi(256)
    );
    tracker.setReferenceFrame(fBeforeCheck);

    // Move delivering check: 2. Qh5+ -> f7/f6 yellow removed, d1/h5 yellow added, e8 king turns red
    assert.ok(visualGame.makeMove({ from: 'd1', to: 'h5' }));
    assert.equal(visualGame.inCheck('b'), true);
    const fCheck = extractSquareFeatures(
      renderBoard(visualGame, {
        boardSize: 256,
        highlights: makeLastMoveHighlights('d1', 'h5', { e8: CHECK_RED }),
      }),
      fullRoi(256)
    );
    tracker.detectMove(fCheck, simGame);
    const rCheck = tracker.detectMove(fCheck, simGame);
    assert.equal(
      rCheck.status,
      'matched',
      `[${calibrated ? 'cal' : 'uncal'}] Check move d1-h5 failed: ${rCheck.status}`
    );
    assert.equal(rCheck.move.from, 'd1');
    assert.equal(rCheck.move.to, 'h5');
    assert.ok(simGame.makeMove(rCheck.move));

    // Check-evading reply: 2... g6 -> d1/h5 yellow removed, e8 red removed, g7/g6 yellow added
    assert.ok(visualGame.makeMove({ from: 'g7', to: 'g6' }));
    assert.equal(visualGame.inCheck('b'), false);
    const fAfterReply = extractSquareFeatures(
      renderBoard(visualGame, {
        boardSize: 256,
        highlights: makeLastMoveHighlights('g7', 'g6'),
      }),
      fullRoi(256)
    );
    tracker.detectMove(fAfterReply, simGame);
    const rReply = tracker.detectMove(fAfterReply, simGame);
    assert.equal(
      rReply.status,
      'matched',
      `[${calibrated ? 'cal' : 'uncal'}] Check reply g7-g6 failed: ${rReply.status}`
    );
    assert.equal(rReply.move.from, 'g7');
    assert.equal(rReply.move.to, 'g6');
    assert.ok(simGame.makeMove(rReply.move));
    assert.equal(simGame.toFen(), visualGame.toFen());
  }
});

test('2-ply fast reply jump: detects 1. e4 e5 in a single board update and syncs game cleanly', () => {
  for (const calibrated of [true, false]) {
    const simGame = new ChessGame();
    const visualGame = new ChessGame();
    const tracker = new ScreenBoardTracker({ stabilityFrames: 2 });

    const fStart = extractSquareFeatures(renderBoard(visualGame, { boardSize: 256 }), fullRoi(256));
    if (calibrated) {
      tracker.calibrateFromStartPosition(fStart);
    }
    tracker.setReferenceFrame(fStart);

    // Frame jumps straight from starting position to after 1. e4 e5 (with last-move highlights on e7-e5)
    assert.ok(visualGame.makeMove({ from: 'e2', to: 'e4' }));
    assert.ok(visualGame.makeMove({ from: 'e7', to: 'e5' }));

    const fJump = extractSquareFeatures(
      renderBoard(visualGame, {
        boardSize: 256,
        highlights: makeLastMoveHighlights('e7', 'e5'),
      }),
      fullRoi(256)
    );

    const r1 = tracker.detectMove(fJump, simGame);
    assert.equal(r1.status, 'unstable');

    const r2 = tracker.detectMove(fJump, simGame);
    assert.equal(
      r2.status,
      'matched',
      `[${calibrated ? 'cal' : 'uncal'}] Expected 2-ply match for 1. e4 e5, got ${r2.status}`
    );
    assert.ok(Array.isArray(r2.moves) && r2.moves.length === 2, `Expected 2 moves, got ${r2.moves?.length}`);
    assert.equal(r2.moves[0].from, 'e2');
    assert.equal(r2.moves[0].to, 'e4');
    assert.equal(r2.moves[1].from, 'e7');
    assert.equal(r2.moves[1].to, 'e5');

    for (const mv of r2.moves) {
      assert.ok(simGame.makeMove(mv));
    }
    assert.equal(simGame.toFen(), visualGame.toFen());
    assert.equal(simGame.getTurn(), 'w');
    assert.equal(simGame.getHistory().length, 2);
  }
});

test('Non-suggested move tracking: playing moves different from AI #1 suggestion with highlights syncs and refreshes ChessAI.analyze()', () => {
  const simGame = new ChessGame();
  const visualGame = new ChessGame();
  const ai = new ChessAI();
  const tracker = new ScreenBoardTracker({ stabilityFrames: 2 });

  const fStart = extractSquareFeatures(renderBoard(visualGame, { boardSize: 256 }), fullRoi(256));
  tracker.calibrateFromStartPosition(fStart);
  tracker.setReferenceFrame(fStart);

  // Ask AI for #1 suggestion from starting position, then deliberately play a DIFFERENT legal opening move
  const initAnalysis = ai.analyze(simGame, { depth: 2, timeLimitMs: 500, topN: 3 });
  assert.ok(initAnalysis.bestMove);
  const nonSuggestedWhite =
    initAnalysis.bestMove.from === 'd2' && initAnalysis.bestMove.to === 'd4'
      ? { from: 'c2', to: 'c4' }
      : { from: 'd2', to: 'd4' };

  assert.ok(visualGame.makeMove(nonSuggestedWhite));
  const fAfterWhite = extractSquareFeatures(
    renderBoard(visualGame, {
      boardSize: 256,
      highlights: makeLastMoveHighlights(nonSuggestedWhite.from, nonSuggestedWhite.to),
    }),
    fullRoi(256)
  );
  tracker.detectMove(fAfterWhite, simGame);
  const resWhite = tracker.detectMove(fAfterWhite, simGame);
  assert.equal(resWhite.status, 'matched', `Failed to detect non-suggested White move: ${resWhite.status}`);
  assert.equal(resWhite.move.from, nonSuggestedWhite.from);
  assert.equal(resWhite.move.to, nonSuggestedWhite.to);
  assert.ok(simGame.makeMove(resWhite.move));
  assert.equal(simGame.toFen(), visualGame.toFen());

  // AI should now analyze Black's turn for the new position
  const blackAnalysis = ai.analyze(simGame, { depth: 2, timeLimitMs: 500, topN: 3 });
  assert.ok(blackAnalysis.bestMove, 'AI should suggest a Black reply after non-suggested White move');
  assert.equal(blackAnalysis.bestMove.color, 'b');

  // Deliberately play a DIFFERENT legal Black move (e.g. c7-c5 or e7-e6)
  const nonSuggestedBlack =
    blackAnalysis.bestMove.from === 'c7' && blackAnalysis.bestMove.to === 'c5'
      ? { from: 'e7', to: 'e6' }
      : { from: 'c7', to: 'c5' };

  assert.ok(visualGame.makeMove(nonSuggestedBlack));
  const fAfterBlack = extractSquareFeatures(
    renderBoard(visualGame, {
      boardSize: 256,
      highlights: makeLastMoveHighlights(nonSuggestedBlack.from, nonSuggestedBlack.to),
    }),
    fullRoi(256)
  );
  tracker.detectMove(fAfterBlack, simGame);
  const resBlack = tracker.detectMove(fAfterBlack, simGame);
  assert.equal(resBlack.status, 'matched', `Failed to detect non-suggested Black move: ${resBlack.status}`);
  assert.equal(resBlack.move.from, nonSuggestedBlack.from);
  assert.equal(resBlack.move.to, nonSuggestedBlack.to);
  assert.ok(simGame.makeMove(resBlack.move));
  assert.equal(simGame.toFen(), visualGame.toFen());

  // AI should produce fresh legal optimal suggestions for White in the new position
  const freshWhiteAnalysis = ai.analyze(simGame, { depth: 2, timeLimitMs: 500, topN: 3 });
  assert.ok(freshWhiteAnalysis.bestMove, 'AI should suggest a White move after non-suggested Black reply');
  assert.equal(freshWhiteAnalysis.bestMove.color, 'w');
  const legalMoves = simGame.getLegalMoves();
  const isLegal = legalMoves.some(
    (m) => m.from === freshWhiteAnalysis.bestMove.from && m.to === freshWhiteAnalysis.bestMove.to
  );
  assert.ok(isLegal, 'Fresh AI suggestion must be legal in the synced position');
});

// ============================================================================
// 8. Targeted Regression Tests: e7->e5 vs e7->e6, e2->e4 vs e2->e3,
//    Legal-Move Dots, Drag-Over & Last-Move Revision
// ============================================================================

console.log('\n=== Vision: Pawn 2-Square Push & Drag-Over Regression Tests ===');

const LEGAL_DOT_STYLE = { color: [0, 0, 0], alpha: 0.32, radius: 0.16 };

test('Black pawn 2-square push e7->e5 (dark-to-dark): normal & flipped, calibrated & uncalibrated, with & without yellow highlights', () => {
  for (const flipped of [false, true]) {
    for (const calibrated of [true, false]) {
      for (const withHighlights of [false, true]) {
        const tag = `[flip=${flipped} cal=${calibrated} hl=${withHighlights}]`;
        const simGame = new ChessGame();
        const visualGame = new ChessGame();
        const tracker = new ScreenBoardTracker({ flipped, stabilityFrames: 2 });

        const fStart = extractSquareFeatures(
          renderBoard(visualGame, { boardSize: 256, flipped }),
          fullRoi(256)
        );
        if (calibrated) {
          assert.equal(tracker.calibrateFromStartPosition(fStart).ok, true);
        }

        // Reach position after 1. e4 so it is Black's turn to play 1... e5
        assert.ok(simGame.makeMove({ from: 'e2', to: 'e4' }));
        assert.ok(visualGame.makeMove({ from: 'e2', to: 'e4' }));
        const fAfterE4 = extractSquareFeatures(
          renderBoard(visualGame, {
            boardSize: 256,
            flipped,
            highlights: withHighlights ? makeLastMoveHighlights('e2', 'e4') : null,
          }),
          fullRoi(256)
        );
        tracker.setReferenceFrame(fAfterE4);

        // Black plays 1... e7->e5 (dark square -> dark square)
        assert.ok(visualGame.makeMove({ from: 'e7', to: 'e5' }));
        const fAfterE5 = extractSquareFeatures(
          renderBoard(visualGame, {
            boardSize: 256,
            flipped,
            highlights: withHighlights ? makeLastMoveHighlights('e7', 'e5') : null,
          }),
          fullRoi(256)
        );

        const r1 = tracker.detectMove(fAfterE5, simGame);
        assert.equal(r1.status, 'unstable', `${tag} 1st frame should be unstable, got ${r1.status}`);
        const r2 = tracker.detectMove(fAfterE5, simGame);
        assert.equal(r2.status, 'matched', `${tag} 2nd frame should match e7->e5, got ${r2.status}`);
        assert.equal(r2.move.from, 'e7', `${tag} expected from=e7, got ${r2.move.from}`);
        assert.equal(r2.move.to, 'e5', `${tag} expected to=e5 (NEVER e6), got ${r2.move.to}`);
        assert.ok(simGame.makeMove(r2.move));
        assert.equal(simGame.toFen(), visualGame.toFen(), `${tag} FEN mismatch after e7->e5`);
      }
    }
  }
});

test('White pawn 2-square push e2->e4 (light-to-light): normal & flipped, calibrated & uncalibrated, with & without yellow highlights', () => {
  for (const flipped of [false, true]) {
    for (const calibrated of [true, false]) {
      for (const withHighlights of [false, true]) {
        const tag = `[flip=${flipped} cal=${calibrated} hl=${withHighlights}]`;
        const simGame = new ChessGame();
        const visualGame = new ChessGame();
        const tracker = new ScreenBoardTracker({ flipped, stabilityFrames: 2 });

        const fStart = extractSquareFeatures(
          renderBoard(visualGame, { boardSize: 256, flipped }),
          fullRoi(256)
        );
        if (calibrated) {
          assert.equal(tracker.calibrateFromStartPosition(fStart).ok, true);
        }
        tracker.setReferenceFrame(fStart);

        // White plays 1. e2->e4 (light square -> light square)
        assert.ok(visualGame.makeMove({ from: 'e2', to: 'e4' }));
        const fAfterE4 = extractSquareFeatures(
          renderBoard(visualGame, {
            boardSize: 256,
            flipped,
            highlights: withHighlights ? makeLastMoveHighlights('e2', 'e4') : null,
          }),
          fullRoi(256)
        );

        const r1 = tracker.detectMove(fAfterE4, simGame);
        assert.equal(r1.status, 'unstable', `${tag} 1st frame should be unstable, got ${r1.status}`);
        const r2 = tracker.detectMove(fAfterE4, simGame);
        assert.equal(r2.status, 'matched', `${tag} 2nd frame should match e2->e4, got ${r2.status}`);
        assert.equal(r2.move.from, 'e2', `${tag} expected from=e2, got ${r2.move.from}`);
        assert.equal(r2.move.to, 'e4', `${tag} expected to=e4 (NEVER e3), got ${r2.move.to}`);
        assert.ok(simGame.makeMove(r2.move));
        assert.equal(simGame.toFen(), visualGame.toFen(), `${tag} FEN mismatch after e2->e4`);
      }
    }
  }
});

test('Click/hover legal-move dots on e6 and e5 do NOT falsely commit e7->e6, and landing on e5 matches e7->e5', () => {
  for (const calibrated of [true, false]) {
    const tag = `[cal=${calibrated}]`;
    const simGame = new ChessGame();
    const visualGame = new ChessGame();
    const tracker = new ScreenBoardTracker({ stabilityFrames: 2 });

    const fStart = extractSquareFeatures(renderBoard(visualGame, { boardSize: 256 }), fullRoi(256));
    if (calibrated) {
      tracker.calibrateFromStartPosition(fStart);
    }

    // 1. e4 is already on the board; Black is to move
    assert.ok(simGame.makeMove({ from: 'e2', to: 'e4' }));
    assert.ok(visualGame.makeMove({ from: 'e2', to: 'e4' }));
    const fAfterE4 = extractSquareFeatures(
      renderBoard(visualGame, {
        boardSize: 256,
        highlights: makeLastMoveHighlights('e2', 'e4'),
      }),
      fullRoi(256)
    );
    tracker.setReferenceFrame(fAfterE4);

    // Phase A: User clicks/selects e7 -> e7 still has Black pawn (with selection highlight) + small legal-move dots on e6 and e5
    const fSelectedWithDots = extractSquareFeatures(
      renderBoard(visualGame, {
        boardSize: 256,
        highlights: makeLastMoveHighlights('e2', 'e4', { e7: LAST_MOVE_YELLOW }),
        legalDots: { e6: LEGAL_DOT_STYLE, e5: LEGAL_DOT_STYLE },
      }),
      fullRoi(256)
    );
    for (let i = 0; i < 4; i++) {
      const r = tracker.detectMove(fSelectedWithDots, simGame);
      assert.notEqual(
        r.status,
        'matched',
        `${tag} Phase A (e7 still occupied + dots on e6/e5) must NOT falsely commit a move (got ${r.move?.from}->${r.move?.to})`
      );
    }

    // Phase B: User lifts pawn off e7 while dots remain on e6 and e5 (e7 is now empty, only small dots on e6/e5)
    const liftedBoard = visualGame.getBoard().map((row) => row.slice());
    liftedBoard[1][4] = null; // remove pawn from e7 (row 1, col 4)
    const fLiftedWithDots = extractSquareFeatures(
      renderBoard(liftedBoard, {
        boardSize: 256,
        highlights: makeLastMoveHighlights('e2', 'e4', { e7: LAST_MOVE_YELLOW }),
        legalDots: { e6: LEGAL_DOT_STYLE, e5: LEGAL_DOT_STYLE },
      }),
      fullRoi(256)
    );
    for (let i = 0; i < 4; i++) {
      const r = tracker.detectMove(fLiftedWithDots, simGame);
      assert.notEqual(
        r.status,
        'matched',
        `${tag} Phase B (e7 lifted + only small dots on e6/e5) must NOT falsely commit a move (got ${r.move?.from}->${r.move?.to})`
      );
    }

    // Phase C: Pawn finally lands on e5 -> must cleanly match e7->e5
    assert.ok(visualGame.makeMove({ from: 'e7', to: 'e5' }));
    const fLandedE5 = extractSquareFeatures(
      renderBoard(visualGame, {
        boardSize: 256,
        highlights: makeLastMoveHighlights('e7', 'e5'),
      }),
      fullRoi(256)
    );
    const r1 = tracker.detectMove(fLandedE5, simGame);
    assert.equal(r1.status, 'unstable', `${tag} Expected unstable on 1st landed frame`);
    const r2 = tracker.detectMove(fLandedE5, simGame);
    assert.equal(r2.status, 'matched', `${tag} Expected matched on 2nd landed frame, got ${r2.status}`);
    assert.equal(r2.move.from, 'e7');
    assert.equal(r2.move.to, 'e5');
    assert.ok(simGame.makeMove(r2.move));
    assert.equal(simGame.toFen(), visualGame.toFen());
  }
});

test('Drag-over e6 to e5: transient drag frame does not stick on e6, and slow drag-over triggers last-move revision to e5', () => {
  // Sub-case 1: Transient drag-over e6 (fewer than stabilityFrames) -> directly commits e7->e5
  for (const calibrated of [true, false]) {
    const tag = `[transient cal=${calibrated}]`;
    const simGame = new ChessGame();
    const visualGame = new ChessGame();
    const tracker = new ScreenBoardTracker({ stabilityFrames: 3 });

    const fStart = extractSquareFeatures(renderBoard(visualGame, { boardSize: 256 }), fullRoi(256));
    if (calibrated) tracker.calibrateFromStartPosition(fStart);

    assert.ok(simGame.makeMove({ from: 'e2', to: 'e4' }));
    assert.ok(visualGame.makeMove({ from: 'e2', to: 'e4' }));
    tracker.setReferenceFrame(
      extractSquareFeatures(
        renderBoard(visualGame, {
          boardSize: 256,
          highlights: makeLastMoveHighlights('e2', 'e4'),
        }),
        fullRoi(256)
      )
    );

    // 1 transient frame with Black pawn hovered directly over e6
    const dragGame = visualGame.clone();
    assert.ok(dragGame.makeMove({ from: 'e7', to: 'e6' }));
    const fDragE6 = extractSquareFeatures(
      renderBoard(dragGame, {
        boardSize: 256,
        highlights: makeLastMoveHighlights('e2', 'e4', { e7: LAST_MOVE_YELLOW }),
      }),
      fullRoi(256)
    );
    const rDrag = tracker.detectMove(fDragE6, simGame);
    assert.equal(rDrag.status, 'unstable', `${tag} Transient drag frame over e6 must remain unstable`);

    // Pawn lands on e5 for stabilityFrames (3) frames
    assert.ok(visualGame.makeMove({ from: 'e7', to: 'e5' }));
    const fLandedE5 = extractSquareFeatures(
      renderBoard(visualGame, {
        boardSize: 256,
        highlights: makeLastMoveHighlights('e7', 'e5'),
      }),
      fullRoi(256)
    );
    assert.equal(tracker.detectMove(fLandedE5, simGame).status, 'unstable');
    assert.equal(tracker.detectMove(fLandedE5, simGame).status, 'unstable');
    const rFinal = tracker.detectMove(fLandedE5, simGame);
    assert.equal(rFinal.status, 'matched', `${tag} Expected matched on e7->e5, got ${rFinal.status}`);
    assert.equal(rFinal.move.from, 'e7');
    assert.equal(rFinal.move.to, 'e5');
    assert.ok(simGame.makeMove(rFinal.move));
    assert.equal(simGame.getPiece('e6'), null);
    assert.deepEqual(simGame.getPiece('e5'), { color: 'b', type: 'p' });
    assert.equal(simGame.toFen(), visualGame.toFen());
  }

  // Sub-case 2: Slow drag-over where pawn pauses on e6 long enough to commit e7->e6, then lands on e5 -> last-move revision amends to e7->e5
  for (const calibrated of [true, false]) {
    const tag = `[revision cal=${calibrated}]`;
    const simGame = new ChessGame();
    const visualGame = new ChessGame();
    const tracker = new ScreenBoardTracker({ stabilityFrames: 2 });

    const fStart = extractSquareFeatures(renderBoard(visualGame, { boardSize: 256 }), fullRoi(256));
    if (calibrated) tracker.calibrateFromStartPosition(fStart);

    assert.ok(simGame.makeMove({ from: 'e2', to: 'e4' }));
    assert.ok(visualGame.makeMove({ from: 'e2', to: 'e4' }));
    tracker.setReferenceFrame(
      extractSquareFeatures(
        renderBoard(visualGame, {
          boardSize: 256,
          highlights: makeLastMoveHighlights('e2', 'e4'),
        }),
        fullRoi(256)
      )
    );

    // Pause on e6 for 2 stable frames -> tracker prematurely commits e7->e6
    const dragE6Game = visualGame.clone();
    assert.ok(dragE6Game.makeMove({ from: 'e7', to: 'e6' }));
    const fPauseE6 = extractSquareFeatures(
      renderBoard(dragE6Game, {
        boardSize: 256,
        highlights: makeLastMoveHighlights('e7', 'e6'),
      }),
      fullRoi(256)
    );
    assert.equal(tracker.detectMove(fPauseE6, simGame).status, 'unstable');
    const rPremature = tracker.detectMove(fPauseE6, simGame);
    assert.equal(rPremature.status, 'matched', `${tag} Expected premature commit on e7->e6`);
    assert.equal(rPremature.move.from, 'e7');
    assert.equal(rPremature.move.to, 'e6');
    assert.ok(simGame.makeMove(rPremature.move));
    assert.deepEqual(simGame.getPiece('e6'), { color: 'b', type: 'p' });

    // Now pawn finishes landing on e5 (e6 becomes empty, e5 has Black pawn)
    assert.ok(visualGame.makeMove({ from: 'e7', to: 'e5' }));
    const fLandedE5 = extractSquareFeatures(
      renderBoard(visualGame, {
        boardSize: 256,
        highlights: makeLastMoveHighlights('e7', 'e5'),
      }),
      fullRoi(256)
    );
    const rRev1 = tracker.detectMove(fLandedE5, simGame);
    assert.equal(rRev1.status, 'unstable', `${tag} 1st landed frame should be unstable`);
    const rRev2 = tracker.detectMove(fLandedE5, simGame);
    assert.equal(rRev2.status, 'matched', `${tag} Expected last-move revision match, got ${rRev2.status}`);
    assert.equal(rRev2.revised, true, `${tag} Expected revised=true`);
    assert.equal(rRev2.undoCount, 1, `${tag} Expected undoCount=1`);
    assert.equal(rRev2.move.from, 'e7');
    assert.equal(rRev2.move.to, 'e5');

    // Apply revision exactly as src/app.js does: undo undoCount moves, then apply revised move
    for (let u = 0; u < (rRev2.undoCount || 0); u++) {
      assert.ok(simGame.undo(), `${tag} simGame.undo() should succeed`);
    }
    assert.ok(simGame.makeMove(rRev2.move));

    // Final tracked board must have pawn on e5 (NOT stuck on e6) and match visualGame FEN
    assert.equal(simGame.getPiece('e6'), null, `${tag} e6 must be empty after revision`);
    assert.deepEqual(simGame.getPiece('e5'), { color: 'b', type: 'p' }, `${tag} e5 must have Black pawn`);
    assert.equal(simGame.toFen(), visualGame.toFen(), `${tag} FEN must match visualGame after revision`);
  }
});

// ============================================================================
// Summary
// ============================================================================

console.log(`\n=== Screen Tracker Results: ${passed} passed, ${failed} failed ===`);
if (failed > 0) {
  process.exit(1);
}
