const FILES = 'abcdefgh';

const PIECE_CODES = [
  'wp', 'wn', 'wb', 'wr', 'wq', 'wk',
  'bp', 'bn', 'bb', 'br', 'bq', 'bk',
];

const START_POSITION_GRID = [
  ['br', 'bn', 'bb', 'bq', 'bk', 'bb', 'bn', 'br'],
  ['bp', 'bp', 'bp', 'bp', 'bp', 'bp', 'bp', 'bp'],
  [null, null, null, null, null, null, null, null],
  [null, null, null, null, null, null, null, null],
  [null, null, null, null, null, null, null, null],
  [null, null, null, null, null, null, null, null],
  ['wp', 'wp', 'wp', 'wp', 'wp', 'wp', 'wp', 'wp'],
  ['wr', 'wn', 'wb', 'wq', 'wk', 'wb', 'wn', 'wr'],
];

function clamp(val, min, max) {
  return val < min ? min : val > max ? max : val;
}

function squareToIdx(square) {
  if (typeof square !== 'string' || square.length !== 2) return -1;
  const file = square.charCodeAt(0) - 97;
  const rank = square.charCodeAt(1) - 49;
  if (file < 0 || file > 7 || rank < 0 || rank > 7) return -1;
  return (7 - rank) * 8 + file;
}

function idxToSquare(idx) {
  const row = idx >> 3;
  const col = idx & 7;
  return FILES[col] + String(8 - row);
}

function visualToBoard(row, col, flipped) {
  return flipped ? [7 - row, 7 - col] : [row, col];
}

function boardToVisual(boardRow, boardCol, flipped) {
  return flipped ? [7 - boardRow, 7 - boardCol] : [boardRow, boardCol];
}

function isLightBoardSquare(boardRow, boardCol) {
  return ((boardRow + boardCol) & 1) === 0;
}

function isValidSquareFeatures(features) {
  if (!Array.isArray(features) || features.length !== 8) return false;
  for (let r = 0; r < 8; r++) {
    if (!Array.isArray(features[r]) || features[r].length !== 8) return false;
    for (let c = 0; c < 8; c++) {
      const f = features[r][c];
      if (!f || !f.luma || !f.rgb || f.luma.length === 0) return false;
    }
  }
  return true;
}

function sampleBilinearRGBA(data, width, height, x, y, out) {
  const cx = clamp(x, 0, width - 1);
  const cy = clamp(y, 0, height - 1);
  const x0 = Math.floor(cx);
  const y0 = Math.floor(cy);
  const x1 = x0 + 1 < width ? x0 + 1 : x0;
  const y1 = y0 + 1 < height ? y0 + 1 : y0;
  const fx = cx - x0;
  const fy = cy - y0;

  const w00 = (1 - fx) * (1 - fy);
  const w10 = fx * (1 - fy);
  const w01 = (1 - fx) * fy;
  const w11 = fx * fy;

  const i00 = (y0 * width + x0) * 4;
  const i10 = (y0 * width + x1) * 4;
  const i01 = (y1 * width + x0) * 4;
  const i11 = (y1 * width + x1) * 4;

  out[0] = data[i00] * w00 + data[i10] * w10 + data[i01] * w01 + data[i11] * w11;
  out[1] = data[i00 + 1] * w00 + data[i10 + 1] * w10 + data[i01 + 1] * w01 + data[i11 + 1] * w11;
  out[2] = data[i00 + 2] * w00 + data[i10 + 2] * w10 + data[i01 + 2] * w01 + data[i11 + 2] * w11;
}

/**
 * Extracts compact per-square visual features from an RGBA image buffer within a board ROI.
 * @param {{ data: Uint8ClampedArray, width: number, height: number }} imageData
 * @param {{ x: number, y: number, width: number, height: number }} roi
 * @param {number} [gridSampleSize=12]
 * @returns {Array<Array<{ luma: Float32Array, rgb: Float32Array, centerLuma: number, edgeEnergy: number, meanR: number, meanG: number, meanB: number }>>}
 */
export function extractSquareFeatures(imageData, roi, gridSampleSize = 12) {
  if (!imageData || !imageData.data || !imageData.width || !imageData.height) {
    throw new Error('Invalid imageData');
  }
  if (!roi || roi.width <= 0 || roi.height <= 0) {
    throw new Error('Invalid ROI');
  }

  const { data, width, height } = imageData;
  const n = Math.max(2, Math.floor(gridSampleSize || 12));
  const totalSamples = n * n;
  const sqW = roi.width / 8;
  const sqH = roi.height / 8;

  // Inner crop avoids square borders, grid lines, and corner coordinates
  const margin = 0.14;
  const innerSpan = 1 - 2 * margin;
  const centerStart = Math.floor(n * 0.25);
  const centerEnd = Math.max(centerStart + 1, Math.ceil(n * 0.75));
  const pixelBuf = [0, 0, 0];

  const grid = new Array(8);
  for (let row = 0; row < 8; row++) {
    const rowArr = new Array(8);
    const sqY = roi.y + row * sqH;

    for (let col = 0; col < 8; col++) {
      const sqX = roi.x + col * sqW;
      const luma = new Float32Array(totalSamples);
      const rgb = new Float32Array(totalSamples * 3);

      let sumR = 0;
      let sumG = 0;
      let sumB = 0;
      let centerSum = 0;
      let centerCount = 0;

      for (let sy = 0; sy < n; sy++) {
        const py = sqY + (margin + ((sy + 0.5) / n) * innerSpan) * sqH;
        const inCenterY = sy >= centerStart && sy < centerEnd;
        for (let sx = 0; sx < n; sx++) {
          const px = sqX + (margin + ((sx + 0.5) / n) * innerSpan) * sqW;
          sampleBilinearRGBA(data, width, height, px, py, pixelBuf);

          const r = pixelBuf[0];
          const g = pixelBuf[1];
          const b = pixelBuf[2];
          const yVal = 0.299 * r + 0.587 * g + 0.114 * b;

          const idx = sy * n + sx;
          luma[idx] = yVal;
          const rgbIdx = idx * 3;
          rgb[rgbIdx] = r;
          rgb[rgbIdx + 1] = g;
          rgb[rgbIdx + 2] = b;

          sumR += r;
          sumG += g;
          sumB += b;

          if (inCenterY && sx >= centerStart && sx < centerEnd) {
            centerSum += yVal;
            centerCount++;
          }
        }
      }

      let gradSum = 0;
      let gradCount = 0;
      for (let sy = 0; sy < n - 1; sy++) {
        const base = sy * n;
        for (let sx = 0; sx < n - 1; sx++) {
          const v = luma[base + sx];
          gradSum += Math.abs(luma[base + sx + 1] - v) + Math.abs(luma[base + n + sx] - v);
          gradCount += 2;
        }
      }

      rowArr[col] = {
        luma,
        rgb,
        centerLuma: centerCount > 0 ? centerSum / centerCount : 0,
        edgeEnergy: gradCount > 0 ? gradSum / gradCount : 0,
        meanR: sumR / totalSamples,
        meanG: sumG / totalSamples,
        meanB: sumB / totalSamples,
      };
    }

    grid[row] = rowArr;
  }

  return grid;
}

// ---------- Auto ROI Detection ----------

function buildDownscaledLuma(imageData, maxDim = 320) {
  const { data, width, height } = imageData;
  const longest = Math.max(width, height);
  const scale = longest > maxDim ? maxDim / longest : 1;
  const w = Math.max(16, Math.round(width * scale));
  const h = Math.max(16, Math.round(height * scale));
  const luma = new Float32Array(w * h);

  const scaleX = width / w;
  const scaleY = height / h;
  for (let y = 0; y < h; y++) {
    const sy = Math.min(height - 1, Math.floor((y + 0.5) * scaleY));
    const rowOff = sy * width;
    const outOff = y * w;
    for (let x = 0; x < w; x++) {
      const sx = Math.min(width - 1, Math.floor((x + 0.5) * scaleX));
      const p = (rowOff + sx) * 4;
      luma[outOff + x] = 0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2];
    }
  }

  return { luma, w, h, scaleX, scaleY };
}

function medianOf8(a) {
  a.sort((u, v) => u - v);
  return 0.5 * (a[3] + a[4]);
}

function evaluateBoardCandidate(luma, w, h, x, y, size) {
  if (x < 0 || y < 0 || size < 32 || x + size > w || y + size > h) {
    return null;
  }

  const sq = size / 8;
  const sqVals = new Float32Array(64);
  // Sample near the 4 corners of each square where background is visible even with pieces
  const sampleOffsets = [
    [0.09, 0.09], [0.91, 0.09], [0.09, 0.91], [0.91, 0.91],
    [0.16, 0.16], [0.84, 0.16], [0.16, 0.84], [0.84, 0.84],
  ];
  const tmp = new Array(8);
  const lightVals = new Array(32);
  const darkVals = new Array(32);
  let li = 0;
  let di = 0;

  for (let r = 0; r < 8; r++) {
    const syBase = y + r * sq;
    for (let c = 0; c < 8; c++) {
      const sxBase = x + c * sq;
      for (let k = 0; k < 8; k++) {
        const px = clamp(Math.round(sxBase + sampleOffsets[k][0] * sq), 0, w - 1);
        const py = clamp(Math.round(syBase + sampleOffsets[k][1] * sq), 0, h - 1);
        tmp[k] = luma[py * w + px];
      }
      const val = medianOf8(tmp);
      sqVals[r * 8 + c] = val;

      if (((r + c) & 1) === 0) {
        lightVals[li++] = val;
      } else {
        darkVals[di++] = val;
      }
    }
  }

  lightVals.sort((a, b) => a - b);
  darkVals.sort((a, b) => a - b);

  const medA = 0.5 * (lightVals[15] + lightVals[16]);
  const medB = 0.5 * (darkVals[15] + darkVals[16]);
  const contrast = Math.abs(medA - medB);
  if (contrast < 10) return null;

  const iqrA = lightVals[24] - lightVals[8];
  const iqrB = darkVals[24] - darkVals[8];

  const expectedSign = medA >= medB ? 1 : -1;
  let altGood = 0;
  const totalPairs = 112; // 56 horizontal + 56 vertical
  for (let r = 0; r < 8; r++) {
    for (let c = 0; c < 8; c++) {
      const v = sqVals[r * 8 + c];
      const paritySign = ((r + c) & 1) === 0 ? expectedSign : -expectedSign;
      if (c < 7) {
        const diff = v - sqVals[r * 8 + c + 1];
        if (diff * paritySign > contrast * 0.25) altGood++;
      }
      if (r < 7) {
        const diff = v - sqVals[(r + 1) * 8 + c];
        if (diff * paritySign > contrast * 0.25) altGood++;
      }
    }
  }
  const altRatio = altGood / totalPairs;
  if (altRatio < 0.72) return null;

  // Measure grid-line edge strength vs mid-square edge strength inside this candidate box
  const step = Math.max(1, Math.floor(sq / 4));
  let gridEdge = 0;
  let gridCount = 0;
  let midEdge = 0;
  let midCount = 0;

  for (let k = 1; k <= 7; k++) {
    const gx = Math.round(x + k * sq);
    const mx = Math.round(x + (k - 0.5) * sq);
    if (gx >= 1 && gx < w - 1) {
      for (let py = Math.round(y + 2); py < Math.round(y + size - 2); py += step) {
        gridEdge += Math.abs(luma[py * w + gx] - luma[py * w + gx - 1]);
        gridCount++;
      }
    }
    if (mx >= 1 && mx < w - 1) {
      for (let py = Math.round(y + 2); py < Math.round(y + size - 2); py += step) {
        midEdge += Math.abs(luma[py * w + mx] - luma[py * w + mx - 1]);
        midCount++;
      }
    }

    const gy = Math.round(y + k * sq);
    const my = Math.round(y + (k - 0.5) * sq);
    if (gy >= 1 && gy < h - 1) {
      for (let px = Math.round(x + 2); px < Math.round(x + size - 2); px += step) {
        gridEdge += Math.abs(luma[gy * w + px] - luma[(gy - 1) * w + px]);
        gridCount++;
      }
    }
    if (my >= 1 && my < h - 1) {
      for (let px = Math.round(x + 2); px < Math.round(x + size - 2); px += step) {
        midEdge += Math.abs(luma[my * w + px] - luma[(my - 1) * w + px]);
        midCount++;
      }
    }
  }

  // Also reward alignment with outer board borders (k = 0 and k = 8)
  const borderXs = [Math.round(x), Math.round(x + size)];
  const borderYs = [Math.round(y), Math.round(y + size)];
  for (let bi = 0; bi < 2; bi++) {
    const bx = borderXs[bi];
    if (bx >= 1 && bx < w - 1) {
      for (let py = Math.round(y + 2); py < Math.round(y + size - 2); py += step) {
        gridEdge += 0.5 * Math.abs(luma[py * w + bx] - luma[py * w + bx - 1]);
        gridCount += 0.5;
      }
    }
    const by = borderYs[bi];
    if (by >= 1 && by < h - 1) {
      for (let px = Math.round(x + 2); px < Math.round(x + size - 2); px += step) {
        gridEdge += 0.5 * Math.abs(luma[by * w + px] - luma[(by - 1) * w + px]);
        gridCount += 0.5;
      }
    }
  }

  const avgGridEdge = gridCount > 0 ? gridEdge / gridCount : 0;
  const avgMidEdge = midCount > 0 ? midEdge / midCount : 0;
  const edgeRatio = (avgGridEdge + 0.5) / (avgMidEdge + 1.5);

  const separation = contrast / (iqrA + iqrB + 4);
  const contrastFactor = Math.min(1, contrast / 40);
  const score =
    altRatio * 3.0 +
    Math.min(2.5, separation * 0.5) +
    Math.min(2.0, edgeRatio * 0.45) +
    contrastFactor * 0.5;

  return {
    score,
    altRatio,
    contrast,
    separation,
    edgeRatio,
    x,
    y,
    size,
  };
}

function findTopGridStarts(edgeProfile, len, boardSize, maxCandidates = 6) {
  const sq = boardSize / 8;
  const maxStart = Math.floor(len - boardSize);
  if (maxStart < 0) return [];

  const scores = new Float32Array(maxStart + 1);
  for (let start = 0; start <= maxStart; start++) {
    let onGrid = 0;
    let offGrid = 0;
    for (let k = 1; k <= 7; k++) {
      const gx = Math.round(start + k * sq);
      onGrid += edgeProfile[gx];
      if (gx > 0) onGrid += 0.35 * edgeProfile[gx - 1];
      if (gx + 1 < len) onGrid += 0.35 * edgeProfile[gx + 1];

      const mx = Math.round(start + (k - 0.5) * sq);
      offGrid += edgeProfile[mx];
    }
    // Include outer border edges with smaller weight
    const b0 = Math.round(start);
    const b1 = Math.min(len - 1, Math.round(start + boardSize));
    onGrid += 0.4 * (edgeProfile[b0] + edgeProfile[b1]);
    scores[start] = onGrid - offGrid * 0.25;
  }

  // Pick top local maxima separated by at least sq * 0.6
  const minSep = Math.max(3, Math.floor(sq * 0.6));
  const picked = [];
  for (let pass = 0; pass < maxCandidates; pass++) {
    let bestIdx = -1;
    let bestVal = -Infinity;
    for (let i = 0; i <= maxStart; i++) {
      if (scores[i] > bestVal) {
        let tooClose = false;
        for (let j = 0; j < picked.length; j++) {
          if (Math.abs(i - picked[j]) < minSep) {
            tooClose = true;
            break;
          }
        }
        if (!tooClose) {
          bestVal = scores[i];
          bestIdx = i;
        }
      }
    }
    if (bestIdx === -1) break;
    picked.push(bestIdx);
  }
  return picked;
}

/**
 * Lightweight heuristic to detect an 8x8 chessboard ROI in an RGBA image.
 * @param {{ data: Uint8ClampedArray, width: number, height: number }} imageData
 * @returns {{ x: number, y: number, width: number, height: number } | null}
 */
export function autoDetectBoardRoi(imageData) {
  if (!imageData || !imageData.data || !imageData.width || !imageData.height) {
    return null;
  }

  const { width, height } = imageData;
  if (width < 32 || height < 32) return null;

  const { luma, w, h, scaleX, scaleY } = buildDownscaledLuma(imageData, 320);

  // Compute 1D vertical and horizontal edge profiles
  const colEdge = new Float32Array(w);
  const rowEdge = new Float32Array(h);

  for (let y = 1; y < h; y++) {
    const rowOff = y * w;
    const prevOff = (y - 1) * w;
    let rSum = 0;
    for (let x = 1; x < w; x++) {
      const gx = Math.abs(luma[rowOff + x] - luma[rowOff + x - 1]);
      const gy = Math.abs(luma[rowOff + x] - luma[prevOff + x]);
      colEdge[x] += gx;
      rSum += gy;
    }
    rowEdge[y] = rSum;
  }

  const minDim = Math.min(w, h);
  const minSize = Math.max(32, Math.floor(minDim * 0.25));
  const stepSize = Math.max(2, Math.round(minDim / 64));

  let best = null;

  // Test candidate board sizes from minSize up to minDim
  const candidateSizes = [];
  for (let s = minSize; s <= minDim; s += stepSize) {
    candidateSizes.push(s);
  }
  if (candidateSizes[candidateSizes.length - 1] !== minDim) {
    candidateSizes.push(minDim);
  }

  for (let si = 0; si < candidateSizes.length; si++) {
    const size = candidateSizes[si];
    const xs = findTopGridStarts(colEdge, w, size, 6);
    const ys = findTopGridStarts(rowEdge, h, size, 6);

    // Also include centered and origin anchors when board nearly fills a dimension
    if (w - size <= 8 && !xs.includes(0)) xs.push(0);
    if (h - size <= 8 && !ys.includes(0)) ys.push(0);

    for (let xi = 0; xi < xs.length; xi++) {
      for (let yi = 0; yi < ys.length; yi++) {
        const res = evaluateBoardCandidate(luma, w, h, xs[xi], ys[yi], size);
        if (res && (!best || res.score > best.score)) {
          best = res;
        }
      }
    }
  }

  if (!best) return null;

  // Local refinement on downscaled image
  let cur = best;
  const deltas = [4, 2, 1];
  for (let di = 0; di < deltas.length; di++) {
    const d = deltas[di];
    let improved = true;
    while (improved) {
      improved = false;
      const neighbors = [
        [cur.x - d, cur.y, cur.size],
        [cur.x + d, cur.y, cur.size],
        [cur.x, cur.y - d, cur.size],
        [cur.x, cur.y + d, cur.size],
        [cur.x, cur.y, cur.size - d],
        [cur.x, cur.y, cur.size + d],
        [cur.x - d, cur.y - d, cur.size + 2 * d],
        [cur.x + d, cur.y + d, cur.size - 2 * d],
      ];
      for (let ni = 0; ni < neighbors.length; ni++) {
        const [nx, ny, ns] = neighbors[ni];
        if (ns < minSize || ns > minDim) continue;
        const cand = evaluateBoardCandidate(luma, w, h, nx, ny, ns);
        if (cand && cand.score > cur.score + 1e-4) {
          cur = cand;
          improved = true;
        }
      }
    }
  }

  // Final acceptance thresholds
  if (cur.altRatio < 0.8 || cur.contrast < 12 || cur.separation < 1.1) {
    return null;
  }

  // Map back to original image pixel coordinates
  const origX = Math.round(cur.x * scaleX);
  const origY = Math.round(cur.y * scaleY);
  const origW = Math.round(cur.size * scaleX);
  const origH = Math.round(cur.size * scaleY);
  const origSize = Math.min(origW, origH, width - origX, height - origY);

  if (origSize < 32) return null;

  return {
    x: clamp(origX, 0, width - origSize),
    y: clamp(origY, 0, height - origSize),
    width: origSize,
    height: origSize,
  };
}

// ---------- Feature Comparison & Template Helpers ----------

function computeFeatureDiff(a, b) {
  const lumaA = a.luma;
  const lumaB = b.luma;
  const rgbA = a.rgb;
  const rgbB = b.rgb;
  const n = Math.min(lumaA.length, lumaB.length);
  if (n === 0) return 0;

  const side = Math.round(Math.sqrt(n));
  const isSquareGrid = side * side === n && side >= 4;
  const cStart = isSquareGrid ? Math.floor(side * 0.25) : 0;
  const cEnd = isSquareGrid ? Math.ceil(side * 0.75) : 0;

  let lumaSum = 0;
  let rgbSum = 0;
  let centerRgbSum = 0;
  let centerCount = 0;

  for (let i = 0; i < n; i++) {
    lumaSum += Math.abs(lumaA[i] - lumaB[i]);
    const k = i * 3;
    const pixelRgb =
      Math.abs(rgbA[k] - rgbB[k]) +
      Math.abs(rgbA[k + 1] - rgbB[k + 1]) +
      Math.abs(rgbA[k + 2] - rgbB[k + 2]);
    rgbSum += pixelRgb;

    if (isSquareGrid) {
      const sy = (i / side) | 0;
      const sx = i - sy * side;
      if (sy >= cStart && sy < cEnd && sx >= cStart && sx < cEnd) {
        centerRgbSum += pixelRgb;
        centerCount++;
      }
    }
  }

  const lumaMad = lumaSum / n;
  const rgbMad = rgbSum / (n * 3);
  const centerRgbMad = centerCount > 0 ? centerRgbSum / (centerCount * 3) : 0;
  return Math.max(lumaMad, rgbMad, centerRgbMad * 0.85);
}

function computeLumaMean(f) {
  return 0.299 * f.meanR + 0.587 * f.meanG + 0.114 * f.meanB;
}

function computeLumaDev(f) {
  const luma = f.luma;
  const n = luma.length;
  if (n === 0) return 0;
  const mean = computeLumaMean(f);
  let sum = 0;
  for (let i = 0; i < n; i++) {
    sum += Math.abs(luma[i] - mean);
  }
  return sum / n;
}

function isFlatSquare(f) {
  return f.edgeEnergy < 4.5 && computeLumaDev(f) < 4.5;
}

/**
 * Measures foreground piece occupancy relative to the square's own 4 inner-crop corners.
 * Invariant to uniform square highlight tints (yellow/green/red) and distinguishes
 * actual chess pieces (including small pawns) from centered legal-move dots.
 */
function measureSquareOccupancy(feat) {
  const luma = feat.luma;
  const rgb = feat.rgb;
  const n = luma.length;
  if (n === 0) {
    return { fgRatio: 0, outerFgRatio: 0, rowSpan: 0, colSpan: 0, isDotLike: false, hasPiece: false };
  }

  const side = Math.round(Math.sqrt(n));
  if (side * side !== n || side < 4) {
    const hasPiece = !isFlatSquare(feat);
    return { fgRatio: hasPiece ? 0.3 : 0, outerFgRatio: hasPiece ? 0.15 : 0, rowSpan: hasPiece ? 0.7 : 0, colSpan: hasPiece ? 0.7 : 0, isDotLike: false, hasPiece };
  }

  // Estimate local square background from the 4 corners of the inner crop (always background for chess pieces)
  const corners = [0, side - 1, (side - 1) * side, n - 1];
  const cR = [rgb[corners[0] * 3], rgb[corners[1] * 3], rgb[corners[2] * 3], rgb[corners[3] * 3]];
  const cG = [rgb[corners[0] * 3 + 1], rgb[corners[1] * 3 + 1], rgb[corners[2] * 3 + 1], rgb[corners[3] * 3 + 1]];
  const cB = [rgb[corners[0] * 3 + 2], rgb[corners[1] * 3 + 2], rgb[corners[2] * 3 + 2], rgb[corners[3] * 3 + 2]];
  cR.sort((a, b) => a - b);
  cG.sort((a, b) => a - b);
  cB.sort((a, b) => a - b);
  const bgR = 0.5 * (cR[1] + cR[2]);
  const bgG = 0.5 * (cG[1] + cG[2]);
  const bgB = 0.5 * (cB[1] + cB[2]);
  const bgLuma = 0.299 * bgR + 0.587 * bgG + 0.114 * bgB;

  const center = (side - 1) * 0.5;
  const dotRadius2 = (side * 0.25) * (side * 0.25);
  const fgThresh = 14;

  let fgCount = 0;
  let outerFgCount = 0;
  let minRow = side;
  let maxRow = -1;
  let minCol = side;
  let maxCol = -1;

  for (let sy = 0; sy < side; sy++) {
    const dy = sy - center;
    const rowOff = sy * side;
    for (let sx = 0; sx < side; sx++) {
      const idx = rowOff + sx;
      const k = idx * 3;
      const diffRgb =
        (Math.abs(rgb[k] - bgR) + Math.abs(rgb[k + 1] - bgG) + Math.abs(rgb[k + 2] - bgB)) / 3;
      const diffLuma = Math.abs(luma[idx] - bgLuma);
      if (Math.max(diffRgb, diffLuma) >= fgThresh) {
        fgCount++;
        if (sy < minRow) minRow = sy;
        if (sy > maxRow) maxRow = sy;
        if (sx < minCol) minCol = sx;
        if (sx > maxCol) maxCol = sx;

        const dx = sx - center;
        if (dx * dx + dy * dy > dotRadius2) {
          outerFgCount++;
        }
      }
    }
  }

  const fgRatio = fgCount / n;
  const outerFgRatio = outerFgCount / n;
  const rowSpan = fgCount > 0 ? (maxRow - minRow + 1) / side : 0;
  const colSpan = fgCount > 0 ? (maxCol - minCol + 1) / side : 0;

  // A legal-move dot is a small centered circle with virtually no pixels outside the center dot region
  const isDotLike = fgCount > 0 && outerFgRatio < 0.03 && rowSpan <= 0.52 && colSpan <= 0.52;
  const hasPiece =
    !isFlatSquare(feat) &&
    !isDotLike &&
    fgRatio >= 0.12 &&
    (outerFgRatio >= 0.04 || rowSpan >= 0.55) &&
    feat.edgeEnergy >= 4.5;

  return { fgRatio, outerFgRatio, rowSpan, colSpan, isDotLike, hasPiece };
}

function computeBorderBgDiff(feat, bg) {
  const rgbA = feat.rgb;
  const rgbB = bg.rgb;
  const n = Math.min(feat.luma.length, bg.luma.length);
  if (n === 0) return 0;
  const side = Math.round(Math.sqrt(n));
  if (side * side !== n || side < 3) {
    return (
      (Math.abs(feat.meanR - bg.meanR) +
        Math.abs(feat.meanG - bg.meanG) +
        Math.abs(feat.meanB - bg.meanB)) /
      3
    );
  }

  let sum = 0;
  let count = 0;
  for (let sy = 0; sy < side; sy++) {
    for (let sx = 0; sx < side; sx++) {
      if (sy === 0 || sy === side - 1 || sx === 0 || sx === side - 1) {
        const k = (sy * side + sx) * 3;
        sum +=
          Math.abs(rgbA[k] - rgbB[k]) +
          Math.abs(rgbA[k + 1] - rgbB[k + 1]) +
          Math.abs(rgbA[k + 2] - rgbB[k + 2]);
        count++;
      }
    }
  }
  return count > 0 ? sum / (count * 3) : 0;
}

/**
 * Computes both raw RGB/luma diff and structure-only diff between two square features.
 * Structure diff distinguishes piece arrivals/departures/captures from pure highlight/tint shifts.
 */
function computeSquareDiffMetrics(a, b) {
  const lumaA = a.luma;
  const lumaB = b.luma;
  const rgbA = a.rgb;
  const rgbB = b.rgb;
  const n = Math.min(lumaA.length, lumaB.length);
  if (n === 0) {
    return { rawDiff: 0, structDiff: 0, corr: 1, edgeDiff: 0, isBothFlat: true };
  }

  const side = Math.round(Math.sqrt(n));
  const isSquareGrid = side * side === n && side >= 4;
  const cStart = isSquareGrid ? Math.floor(side * 0.25) : 0;
  const cEnd = isSquareGrid ? Math.ceil(side * 0.75) : 0;

  const meanLA = computeLumaMean(a);
  const meanLB = computeLumaMean(b);

  let lumaSum = 0;
  let rgbSum = 0;
  let centerRgbSum = 0;
  let centerCount = 0;

  let zmLumaSum = 0;
  let zmRgbSum = 0;
  let devASum = 0;
  let devBSum = 0;
  let dotAB = 0;
  let normA2 = 0;
  let normB2 = 0;

  for (let i = 0; i < n; i++) {
    const la = lumaA[i];
    const lb = lumaB[i];
    lumaSum += Math.abs(la - lb);

    const da = la - meanLA;
    const db = lb - meanLB;
    zmLumaSum += Math.abs(da - db);
    devASum += Math.abs(da);
    devBSum += Math.abs(db);
    dotAB += da * db;
    normA2 += da * da;
    normB2 += db * db;

    const k = i * 3;
    const ra = rgbA[k];
    const ga = rgbA[k + 1];
    const ba = rgbA[k + 2];
    const rb = rgbB[k];
    const gb = rgbB[k + 1];
    const bb = rgbB[k + 2];

    const pixelRgb = Math.abs(ra - rb) + Math.abs(ga - gb) + Math.abs(ba - bb);
    rgbSum += pixelRgb;

    zmRgbSum +=
      Math.abs((ra - a.meanR) - (rb - b.meanR)) +
      Math.abs((ga - a.meanG) - (gb - b.meanG)) +
      Math.abs((ba - a.meanB) - (bb - b.meanB));

    if (isSquareGrid) {
      const sy = (i / side) | 0;
      const sx = i - sy * side;
      if (sy >= cStart && sy < cEnd && sx >= cStart && sx < cEnd) {
        centerRgbSum += pixelRgb;
        centerCount++;
      }
    }
  }

  let signedGradSum = 0;
  let signedGradCount = 0;
  if (isSquareGrid) {
    for (let sy = 0; sy < side - 1; sy++) {
      const base = sy * side;
      for (let sx = 0; sx < side - 1; sx++) {
        const idx = base + sx;
        const gxA = lumaA[idx + 1] - lumaA[idx];
        const gxB = lumaB[idx + 1] - lumaB[idx];
        const gyA = lumaA[idx + side] - lumaA[idx];
        const gyB = lumaB[idx + side] - lumaB[idx];
        signedGradSum += Math.abs(gxA - gxB) + Math.abs(gyA - gyB);
        signedGradCount += 2;
      }
    }
  }

  const lumaMad = lumaSum / n;
  const rgbMad = rgbSum / (n * 3);
  const centerRgbMad = centerCount > 0 ? centerRgbSum / (centerCount * 3) : 0;
  const rawDiff = Math.max(lumaMad, rgbMad, centerRgbMad * 0.85);

  const zmLumaMad = zmLumaSum / n;
  const zmRgbMad = zmRgbSum / (n * 3);
  const signedGradMad = signedGradCount > 0 ? signedGradSum / signedGradCount : zmLumaMad;
  const edgeDiff = Math.abs(a.edgeEnergy - b.edgeEnergy);
  const devA = devASum / n;
  const devB = devBSum / n;
  const isBothFlat = devA < 4.5 && devB < 4.5 && a.edgeEnergy < 4.5 && b.edgeEnergy < 4.5;

  const denom = Math.sqrt(normA2 * normB2);
  const corr = denom > 1e-3 ? dotAB / denom : isBothFlat ? 1 : 0;

  let structDiff;
  if (isBothFlat) {
    structDiff = Math.max(zmLumaMad, signedGradMad, edgeDiff);
  } else {
    const baseStruct = Math.max(
      zmLumaMad * 1.1,
      zmRgbMad * 0.95,
      signedGradMad * 1.05,
      edgeDiff * 1.2
    );
    const maxEdge = Math.max(a.edgeEnergy, b.edgeEnergy, 1);
    if (corr > 0.88 && a.edgeEnergy >= 4.5 && b.edgeEnergy >= 4.5 && edgeDiff < maxEdge * 0.28) {
      const damp = clamp((1 - corr) / 0.12, 0.12, 1);
      structDiff = baseStruct * damp;
    } else {
      structDiff = baseStruct;
    }
  }

  return { rawDiff, structDiff, corr, edgeDiff, isBothFlat };
}

function averageFeatures(list) {
  const count = list.length;
  const n = list[0].luma.length;
  const luma = new Float32Array(n);
  const rgb = new Float32Array(n * 3);
  let centerLuma = 0;
  let edgeEnergy = 0;
  let meanR = 0;
  let meanG = 0;
  let meanB = 0;

  for (let j = 0; j < count; j++) {
    const f = list[j];
    for (let i = 0; i < n; i++) {
      luma[i] += f.luma[i];
      const k = i * 3;
      rgb[k] += f.rgb[k];
      rgb[k + 1] += f.rgb[k + 1];
      rgb[k + 2] += f.rgb[k + 2];
    }
    centerLuma += f.centerLuma;
    edgeEnergy += f.edgeEnergy;
    meanR += f.meanR;
    meanG += f.meanG;
    meanB += f.meanB;
  }

  const inv = 1 / count;
  for (let i = 0; i < n; i++) {
    luma[i] *= inv;
    const k = i * 3;
    rgb[k] *= inv;
    rgb[k + 1] *= inv;
    rgb[k + 2] *= inv;
  }

  return {
    luma,
    rgb,
    centerLuma: centerLuma * inv,
    edgeEnergy: edgeEnergy * inv,
    meanR: meanR * inv,
    meanG: meanG * inv,
    meanB: meanB * inv,
  };
}

function buildPieceTemplate(samples, emptyLight, emptyDark) {
  const n = samples[0].feat.luma.length;
  const fgMask = new Float32Array(n);
  const fgRgb = new Float32Array(n * 3);
  const fgWeightSum = new Float32Array(n);

  const lightSamples = [];
  const darkSamples = [];

  for (let s = 0; s < samples.length; s++) {
    const { feat, isLight } = samples[s];
    const bg = isLight ? emptyLight : emptyDark;
    if (isLight) lightSamples.push(feat);
    else darkSamples.push(feat);

    const pixelDiffs = new Float32Array(n);
    let maxD = 0;
    for (let i = 0; i < n; i++) {
      const k = i * 3;
      const d =
        (Math.abs(feat.rgb[k] - bg.rgb[k]) +
          Math.abs(feat.rgb[k + 1] - bg.rgb[k + 1]) +
          Math.abs(feat.rgb[k + 2] - bg.rgb[k + 2])) /
        3;
      pixelDiffs[i] = d;
      if (d > maxD) maxD = d;
    }

    const denom = Math.max(12, maxD * 0.45);
    for (let i = 0; i < n; i++) {
      const alpha = maxD < 8 ? 0 : clamp((pixelDiffs[i] - 5) / denom, 0, 1);
      fgMask[i] += alpha;
      const w = alpha + 0.05;
      const k = i * 3;
      fgRgb[k] += feat.rgb[k] * w;
      fgRgb[k + 1] += feat.rgb[k + 1] * w;
      fgRgb[k + 2] += feat.rgb[k + 2] * w;
      fgWeightSum[i] += w;
    }
  }

  const invCount = 1 / samples.length;
  for (let i = 0; i < n; i++) {
    fgMask[i] *= invCount;
    const invW = fgWeightSum[i] > 0 ? 1 / fgWeightSum[i] : 0;
    const k = i * 3;
    fgRgb[k] *= invW;
    fgRgb[k + 1] *= invW;
    fgRgb[k + 2] *= invW;
  }

  const avg = averageFeatures(samples.map((s) => s.feat));

  return {
    luma: avg.luma,
    rgb: avg.rgb,
    fgMask,
    fgRgb,
    centerLuma: avg.centerLuma,
    edgeEnergy: avg.edgeEnergy,
    meanR: avg.meanR,
    meanG: avg.meanG,
    meanB: avg.meanB,
    byParity: {
      light: lightSamples.length > 0 ? averageFeatures(lightSamples) : null,
      dark: darkSamples.length > 0 ? averageFeatures(darkSamples) : null,
    },
  };
}

function computeForegroundTemplateDistance(feat, tpl) {
  const n = Math.min(feat.luma.length, tpl.fgMask.length);
  if (n === 0) return Infinity;

  let weightSum = 0;
  let rgbSum = 0;
  let lumaSum = 0;
  for (let i = 0; i < n; i++) {
    const a = tpl.fgMask[i];
    if (a < 0.25) continue;
    const k = i * 3;
    const rDiff = Math.abs(feat.rgb[k] - tpl.fgRgb[k]);
    const gDiff = Math.abs(feat.rgb[k + 1] - tpl.fgRgb[k + 1]);
    const bDiff = Math.abs(feat.rgb[k + 2] - tpl.fgRgb[k + 2]);
    const fgY = 0.299 * tpl.fgRgb[k] + 0.587 * tpl.fgRgb[k + 1] + 0.114 * tpl.fgRgb[k + 2];
    rgbSum += ((rDiff + gDiff + bDiff) / 3) * a;
    lumaSum += Math.abs(feat.luma[i] - fgY) * a;
    weightSum += a;
  }

  if (weightSum < 1e-3) return Infinity;
  let dist = Math.max(rgbSum / weightSum, lumaSum / weightSum);

  // Penalize mismatch in edge energy so empty highlighted squares don't match white pieces
  const edgeRatio = tpl.edgeEnergy > 1 ? feat.edgeEnergy / tpl.edgeEnergy : 1;
  if (edgeRatio < 0.45) {
    dist += (0.45 - edgeRatio) * 80;
  } else {
    dist += Math.abs(feat.edgeEnergy - tpl.edgeEnergy) * 0.25;
  }
  return dist;
}

function computeTemplateDistance(feat, tpl, bg, parityKey) {
  let rawDist;
  if (tpl.byParity && tpl.byParity[parityKey]) {
    rawDist = computeFeatureDiff(feat, tpl.byParity[parityKey]);
  } else {
    // Synthesize expected appearance of piece template over the current square's background
    const n = Math.min(feat.luma.length, tpl.fgMask.length);
    if (n === 0) return Infinity;

    let lumaSum = 0;
    let rgbSum = 0;
    for (let i = 0; i < n; i++) {
      const a = tpl.fgMask[i];
      const invA = 1 - a;
      const k = i * 3;

      const expR = a * tpl.fgRgb[k] + invA * bg.rgb[k];
      const expG = a * tpl.fgRgb[k + 1] + invA * bg.rgb[k + 1];
      const expB = a * tpl.fgRgb[k + 2] + invA * bg.rgb[k + 2];
      const expY = 0.299 * expR + 0.587 * expG + 0.114 * expB;

      lumaSum += Math.abs(feat.luma[i] - expY);
      rgbSum +=
        Math.abs(feat.rgb[k] - expR) +
        Math.abs(feat.rgb[k + 1] - expG) +
        Math.abs(feat.rgb[k + 2] - expB);
    }

    rawDist = Math.max(lumaSum / n, rgbSum / (n * 3));
  }

  // If the square's background border is tinted (e.g. last-move or check highlight),
  // rely on foreground-masked comparison so the highlight doesn't inflate distance.
  if (bg && computeBorderBgDiff(feat, bg) >= 12) {
    const fgDist = computeForegroundTemplateDistance(feat, tpl);
    return Math.min(rawDist, fgDist * 1.05);
  }

  return rawDist;
}

function serializeFeature(f) {
  if (!f) return null;
  return {
    luma: Array.from(f.luma),
    rgb: Array.from(f.rgb),
    centerLuma: f.centerLuma,
    edgeEnergy: f.edgeEnergy,
    meanR: f.meanR,
    meanG: f.meanG,
    meanB: f.meanB,
  };
}

function deserializeFeature(obj) {
  if (!obj || !Array.isArray(obj.luma) || !Array.isArray(obj.rgb)) return null;
  return {
    luma: new Float32Array(obj.luma),
    rgb: new Float32Array(obj.rgb),
    centerLuma: Number(obj.centerLuma) || 0,
    edgeEnergy: Number(obj.edgeEnergy) || 0,
    meanR: Number(obj.meanR) || 0,
    meanG: Number(obj.meanG) || 0,
    meanB: Number(obj.meanB) || 0,
  };
}

function getExpectedChangedSquares(move, game) {
  const fromIdx = squareToIdx(move.from);
  const toIdx = squareToIdx(move.to);
  if (fromIdx === -1 || toIdx === -1) return [];

  const flags = typeof move.flags === 'string' ? move.flags : '';
  const fromRow = fromIdx >> 3;
  const fromCol = fromIdx & 7;
  const toCol = toIdx & 7;

  // Castling
  const isKingCastle =
    flags.includes('k') || (move.piece === 'k' && toCol - fromCol === 2);
  const isQueenCastle =
    flags.includes('q') || (move.piece === 'k' && fromCol - toCol === 2);

  if (isKingCastle) {
    const rookFrom = fromRow * 8 + 7;
    const rookTo = fromRow * 8 + 5;
    return [fromIdx, toIdx, rookFrom, rookTo];
  }
  if (isQueenCastle) {
    const rookFrom = fromRow * 8 + 0;
    const rookTo = fromRow * 8 + 3;
    return [fromIdx, toIdx, rookFrom, rookTo];
  }

  // En passant
  const isEnPassant =
    flags.includes('e') ||
    (move.piece === 'p' &&
      fromCol !== toCol &&
      typeof game.getPiece === 'function' &&
      !game.getPiece(move.to));

  if (isEnPassant) {
    const capIdx = fromRow * 8 + toCol;
    return [fromIdx, toIdx, capIdx];
  }

  return [fromIdx, toIdx];
}

export class ScreenBoardTracker {
  constructor({ flipped = false, stabilityFrames = 2, diffThreshold = 14 } = {}) {
    this.flipped = Boolean(flipped);
    this.stabilityFrames = Math.max(1, Math.floor(stabilityFrames || 2));
    this.diffThreshold =
      typeof diffThreshold === 'number' && diffThreshold > 0 ? diffThreshold : 14;
    this.referenceFrame = null;
    this.templates = null;
    this._pendingFrame = null;
    this._pendingKey = '';
    this._stableCount = 0;
    this._prevReferenceFrame = null;
    this._lastCommittedMove = null;
  }

  setFlipped(flipped) {
    this.flipped = Boolean(flipped);
  }

  getFlipped() {
    return this.flipped;
  }

  setReferenceFrame(squareFeatures) {
    this.referenceFrame = squareFeatures || null;
    this._pendingFrame = null;
    this._pendingKey = '';
    this._stableCount = 0;
    this._prevReferenceFrame = null;
    this._lastCommittedMove = null;
  }

  reset() {
    this.referenceFrame = null;
    this._pendingFrame = null;
    this._pendingKey = '';
    this._stableCount = 0;
    this._prevReferenceFrame = null;
    this._lastCommittedMove = null;
  }

  hasTemplates() {
    if (!this.templates) return false;
    if (!this.templates.empty_light || !this.templates.empty_dark) return false;
    for (let i = 0; i < PIECE_CODES.length; i++) {
      if (!this.templates[PIECE_CODES[i]]) return false;
    }
    return true;
  }

  calibrateFromStartPosition(squareFeatures) {
    return this.calibrateFromGrid(squareFeatures, START_POSITION_GRID);
  }

  /**
   * Learn templates from any known position. grid[boardRow][boardCol] is a code like 'wp' or null (row 0 = rank 8).
   * Piece types absent from the grid keep their existing template; if there is none, returns { ok: false, missing }.
   */
  calibrateFromGrid(squareFeatures, grid) {
    if (!isValidSquareFeatures(squareFeatures) || !Array.isArray(grid) || grid.length !== 8) {
      return { ok: false, pieceCount: 0 };
    }

    const emptyLightSamples = [];
    const emptyDarkSamples = [];
    const pieceSamples = {};
    for (let i = 0; i < PIECE_CODES.length; i++) {
      pieceSamples[PIECE_CODES[i]] = [];
    }

    for (let row = 0; row < 8; row++) {
      for (let col = 0; col < 8; col++) {
        const [boardRow, boardCol] = visualToBoard(row, col, this.flipped);
        const code = grid[boardRow]?.[boardCol] || null;
        const isLight = isLightBoardSquare(boardRow, boardCol);
        const feat = squareFeatures[row][col];

        if (!code) {
          if (isLight) emptyLightSamples.push(feat);
          else emptyDarkSamples.push(feat);
        } else if (pieceSamples[code]) {
          pieceSamples[code].push({ feat, isLight });
        } else {
          return { ok: false, pieceCount: 0, missing: [] };
        }
      }
    }

    if (emptyLightSamples.length === 0 || emptyDarkSamples.length === 0) {
      return { ok: false, pieceCount: 0 };
    }

    const emptyLight = averageFeatures(emptyLightSamples);
    const emptyDark = averageFeatures(emptyDarkSamples);

    const templates = {
      empty_light: emptyLight,
      empty_dark: emptyDark,
    };

    let pieceCount = 0;
    const missing = [];
    for (let i = 0; i < PIECE_CODES.length; i++) {
      const code = PIECE_CODES[i];
      if (pieceSamples[code].length > 0) {
        templates[code] = buildPieceTemplate(pieceSamples[code], emptyLight, emptyDark);
        pieceCount++;
      } else if (this.templates?.[code]) {
        templates[code] = this.templates[code];
      } else {
        missing.push(code);
      }
    }

    if (missing.length > 0) {
      return { ok: false, pieceCount, missing };
    }

    this.templates = templates;
    return { ok: true, pieceCount, missing };
  }

  exportTemplates() {
    if (!this.hasTemplates()) return null;

    const out = {
      version: 1,
      empty_light: serializeFeature(this.templates.empty_light),
      empty_dark: serializeFeature(this.templates.empty_dark),
      pieces: {},
    };

    for (let i = 0; i < PIECE_CODES.length; i++) {
      const code = PIECE_CODES[i];
      const tpl = this.templates[code];
      out.pieces[code] = {
        ...serializeFeature(tpl),
        fgMask: Array.from(tpl.fgMask),
        fgRgb: Array.from(tpl.fgRgb),
        byParity: {
          light: serializeFeature(tpl.byParity.light),
          dark: serializeFeature(tpl.byParity.dark),
        },
      };
    }

    return out;
  }

  importTemplates(data) {
    if (!data || typeof data !== 'object' || !data.empty_light || !data.empty_dark || !data.pieces) {
      return false;
    }

    const emptyLight = deserializeFeature(data.empty_light);
    const emptyDark = deserializeFeature(data.empty_dark);
    if (!emptyLight || !emptyDark) return false;

    const templates = {
      empty_light: emptyLight,
      empty_dark: emptyDark,
    };

    for (let i = 0; i < PIECE_CODES.length; i++) {
      const code = PIECE_CODES[i];
      const raw = data.pieces[code];
      const base = deserializeFeature(raw);
      if (!base || !Array.isArray(raw.fgMask) || !Array.isArray(raw.fgRgb)) {
        return false;
      }
      templates[code] = {
        ...base,
        fgMask: new Float32Array(raw.fgMask),
        fgRgb: new Float32Array(raw.fgRgb),
        byParity: {
          light: raw.byParity && raw.byParity.light ? deserializeFeature(raw.byParity.light) : null,
          dark: raw.byParity && raw.byParity.dark ? deserializeFeature(raw.byParity.dark) : null,
        },
      };
    }

    this.templates = templates;
    return true;
  }

  _estimateEmptyStatsFromBoard(squareFeatures, game) {
    const emptyLight = [];
    const emptyDark = [];
    if (game && typeof game.getPiece === 'function') {
      for (let idx = 0; idx < 64; idx++) {
        const sq = idxToSquare(idx);
        if (!game.getPiece(sq)) {
          const boardRow = idx >> 3;
          const boardCol = idx & 7;
          const [vr, vc] = boardToVisual(boardRow, boardCol, this.flipped);
          if (isLightBoardSquare(boardRow, boardCol)) {
            emptyLight.push(squareFeatures[vr][vc]);
          } else {
            emptyDark.push(squareFeatures[vr][vc]);
          }
        }
      }
    }
    return {
      light: emptyLight.length > 0 ? averageFeatures(emptyLight) : null,
      dark: emptyDark.length > 0 ? averageFeatures(emptyDark) : null,
    };
  }

  _classifySquare(feat, isLight) {
    const parityKey = isLight ? 'light' : 'dark';
    const bg = isLight ? this.templates.empty_light : this.templates.empty_dark;

    let bestLabel = 'empty';
    const rawEmptyDist = computeFeatureDiff(feat, bg);
    let bestDist = isFlatSquare(feat) ? Math.min(rawEmptyDist, 2.5) : rawEmptyDist;
    let secondDist = Infinity;

    for (let i = 0; i < PIECE_CODES.length; i++) {
      const code = PIECE_CODES[i];
      const dist = computeTemplateDistance(feat, this.templates[code], bg, parityKey);
      if (dist < bestDist) {
        secondDist = bestDist;
        bestDist = dist;
        bestLabel = code;
      } else if (dist < secondDist) {
        secondDist = dist;
      }
    }

    const margin = secondDist - bestDist;
    const conf =
      secondDist === Infinity
        ? 1
        : clamp(margin / Math.max(8, bestDist + 8), 0, 1);

    return { label: bestLabel, dist: bestDist, secondDist, confidence: conf };
  }

  recognizeFullBoard(squareFeatures) {
    if (!this.hasTemplates()) {
      return { ok: false, error: 'Chưa hiệu chuẩn bộ quân cờ' };
    }
    if (!isValidSquareFeatures(squareFeatures)) {
      return { ok: false, error: 'Dữ liệu ô cờ không hợp lệ' };
    }

    const board = Array.from({ length: 8 }, () => new Array(8).fill(null));
    let confSum = 0;

    for (let row = 0; row < 8; row++) {
      for (let col = 0; col < 8; col++) {
        const [boardRow, boardCol] = visualToBoard(row, col, this.flipped);
        const isLight = isLightBoardSquare(boardRow, boardCol);
        const res = this._classifySquare(squareFeatures[row][col], isLight);
        confSum += res.confidence;

        if (res.label !== 'empty') {
          board[boardRow][boardCol] = {
            color: res.label[0],
            type: res.label[1],
          };
        }
      }
    }

    const ranks = [];
    for (let r = 0; r < 8; r++) {
      let empty = 0;
      let str = '';
      for (let c = 0; c < 8; c++) {
        const cell = board[r][c];
        if (!cell) {
          empty++;
        } else {
          if (empty > 0) {
            str += String(empty);
            empty = 0;
          }
          str += cell.color === 'w' ? cell.type.toUpperCase() : cell.type;
        }
      }
      if (empty > 0) str += String(empty);
      ranks.push(str);
    }

    return {
      ok: true,
      board,
      fenPlacement: ranks.join('/'),
      confidence: clamp(confSum / 64, 0, 1),
    };
  }

  _snapshotBoardCodes(game) {
    const board = game.getBoard();
    const codes = new Array(64);
    for (let r = 0; r < 8; r++) {
      const row = board[r];
      const base = r * 8;
      for (let c = 0; c < 8; c++) {
        const cell = row[c];
        codes[base + c] = cell ? cell.color + cell.type : null;
      }
    }
    return codes;
  }

  _scoreSquareAppearance(squareFeatures, idx, expectedCode, hasTpl, fallbackEmpty, refFrame = this.referenceFrame) {
    const boardRow = idx >> 3;
    const boardCol = idx & 7;
    const [vr, vc] = boardToVisual(boardRow, boardCol, this.flipped);
    const newFeat = squareFeatures[vr][vc];
    const refFeat = refFrame[vr][vc];
    const isLight = isLightBoardSquare(boardRow, boardCol);
    const occ = measureSquareOccupancy(newFeat);

    if (hasTpl) {
      if (!expectedCode) {
        if (isFlatSquare(newFeat) || occ.isDotLike) {
          return 0.12;
        }
        const cls = this._classifySquare(newFeat, isLight);
        return cls.label === 'empty' ? 0.12 : -0.08;
      }
      const bg = isLight ? this.templates.empty_light : this.templates.empty_dark;
      const parityKey = isLight ? 'light' : 'dark';
      const expectedTpl = this.templates[expectedCode];
      if (!expectedTpl) return 0;
      if (isFlatSquare(newFeat) || occ.isDotLike || !occ.hasPiece) {
        return -0.22;
      }
      const pieceDist = computeTemplateDistance(newFeat, expectedTpl, bg, parityKey);
      const emptyDist = computeFeatureDiff(newFeat, bg);
      if (pieceDist < emptyDist) {
        const matchQuality = clamp(1 - pieceDist / Math.max(18, emptyDist + 8), 0, 1);
        return 0.16 * matchQuality;
      }
      return -0.10;
    }

    // Uncalibrated appearance heuristics (highlight-tolerant & legal-move-dot-resistant)
    const emptyRef = isLight ? fallbackEmpty.light : fallbackEmpty.dark;
    if (!expectedCode) {
      if (isFlatSquare(newFeat) || occ.isDotLike || !occ.hasPiece || newFeat.edgeEnergy < refFeat.edgeEnergy * 0.55) {
        return 0.1;
      }
      if (emptyRef) {
        const newDistToEmpty = computeFeatureDiff(newFeat, emptyRef);
        const oldDistToEmpty = computeFeatureDiff(refFeat, emptyRef);
        if (newDistToEmpty < oldDistToEmpty * 0.7 || newDistToEmpty < this.diffThreshold) {
          return 0.1;
        }
      }
      return -0.06;
    }

    if (isFlatSquare(newFeat) || occ.isDotLike || !occ.hasPiece) {
      return -0.22;
    }
    if (newFeat.edgeEnergy >= 4.5) {
      return 0.10;
    }
    if (emptyRef) {
      const toDistFromEmpty = computeFeatureDiff(newFeat, emptyRef);
      if (toDistFromEmpty >= this.diffThreshold * 0.8) {
        return 0.08;
      }
    }
    return -0.06;
  }

  _detectTwoPlyMove(squareFeatures, game, effectiveDiffs, excess, totalExcess, legalMoves, hasTpl, fallbackEmpty) {
    if (
      !game ||
      typeof game.clone !== 'function' ||
      typeof game.makeMove !== 'function' ||
      typeof game.undo !== 'function' ||
      typeof game.getBoard !== 'function'
    ) {
      return null;
    }

    const minHot = this.diffThreshold * 0.5;
    const hotEntries = [];
    for (let i = 0; i < 64; i++) {
      if (effectiveDiffs[i] >= minHot) {
        hotEntries.push({ idx: i, diff: effectiveDiffs[i] });
      }
    }
    if (hotEntries.length < 2) return null;

    hotEntries.sort((a, b) => b.diff - a.diff);
    const hotSet = new Set(hotEntries.slice(0, 10).map((e) => e.idx));

    // Filter candidate first moves whose origin square changed significantly
    const cand1Map = new Map();
    for (let i = 0; i < legalMoves.length; i++) {
      const m1 = legalMoves[i];
      const f1 = squareToIdx(m1.from);
      if (!hotSet.has(f1)) continue;
      // Keep queen promotion (and knight if calibrated) to avoid 4x blowup
      if (m1.promotion && m1.promotion !== 'q' && (!hasTpl || m1.promotion !== 'n')) continue;
      const t1 = squareToIdx(m1.to);
      const priority = effectiveDiffs[f1] + effectiveDiffs[t1];
      const key = `${m1.from}:${m1.to}:${m1.promotion || ''}`;
      if (!cand1Map.has(key)) {
        cand1Map.set(key, { move: m1, priority });
      }
    }

    const cand1List = Array.from(cand1Map.values())
      .sort((a, b) => b.priority - a.priority)
      .slice(0, 24);
    if (cand1List.length === 0) return null;

    const boardBefore = this._snapshotBoardCodes(game);
    const sim = game.clone();
    const groupedPairs = new Map();

    for (let i = 0; i < cand1List.length; i++) {
      const move1 = cand1List[i].move;
      if (!sim.makeMove({ from: move1.from, to: move1.to, promotion: move1.promotion || undefined })) {
        continue;
      }

      const legalMoves2 = sim.getLegalMoves();
      for (let j = 0; j < legalMoves2.length; j++) {
        const move2 = legalMoves2[j];
        const f2 = squareToIdx(move2.from);
        const t2 = squareToIdx(move2.to);
        if (!hotSet.has(f2) || !hotSet.has(t2)) continue;
        if (move2.promotion && move2.promotion !== 'q' && (!hasTpl || move2.promotion !== 'n')) continue;

        if (!sim.makeMove({ from: move2.from, to: move2.to, promotion: move2.promotion || undefined })) {
          continue;
        }

        const boardAfter = this._snapshotBoardCodes(sim);
        const expectedIdxs = [];
        for (let sqIdx = 0; sqIdx < 64; sqIdx++) {
          if (boardBefore[sqIdx] !== boardAfter[sqIdx]) {
            expectedIdxs.push(sqIdx);
          }
        }

        if (expectedIdxs.length >= 2) {
          let expectedExcess = 0;
          let minExpectedDiff = Infinity;
          let sumExpectedDiff = 0;
          let hitCount = 0;

          for (let k = 0; k < expectedIdxs.length; k++) {
            const idx = expectedIdxs[k];
            const d = effectiveDiffs[idx];
            expectedExcess += excess[idx];
            sumExpectedDiff += d;
            if (d < minExpectedDiff) minExpectedDiff = d;
            if (d >= this.diffThreshold * 0.6) hitCount++;
          }

          const energyRatio = totalExcess > 0 ? expectedExcess / totalExcess : 0;
          const meanExpectedDiff = sumExpectedDiff / expectedIdxs.length;
          const hitRatio = hitCount / expectedIdxs.length;
          const minRatio = clamp(minExpectedDiff / Math.max(this.diffThreshold, meanExpectedDiff * 0.65), 0, 1);

          let score = energyRatio * 0.62 + hitRatio * 0.23 + minRatio * 0.15;
          if (minExpectedDiff < this.diffThreshold * 0.45) {
            score *= 0.45;
          }

          // Average appearance bonus across all expected changed squares
          let appSum = 0;
          let missingPiece = false;
          for (let k = 0; k < expectedIdxs.length; k++) {
            const idx = expectedIdxs[k];
            const expCode = boardAfter[idx];
            if (expCode) {
              const [vr, vc] = boardToVisual(idx >> 3, idx & 7, this.flipped);
              if (!measureSquareOccupancy(squareFeatures[vr][vc]).hasPiece) {
                missingPiece = true;
              }
            }
            appSum += this._scoreSquareAppearance(
              squareFeatures,
              idx,
              expCode,
              hasTpl,
              fallbackEmpty
            );
          }
          if (missingPiece) {
            score *= 0.35;
          }
          score += (appSum / expectedIdxs.length) * 2.0;

          const pairKey = `${move1.from}:${move1.to}|${move2.from}:${move2.to}`;
          const prev = groupedPairs.get(pairKey);
          if (!prev || score > prev.score) {
            groupedPairs.set(pairKey, { move1, move2, score, energyRatio, minExpectedDiff });
          }
        }

        sim.undo();
      }

      sim.undo();
    }

    const ranked = Array.from(groupedPairs.values()).sort((a, b) => b.score - a.score);
    if (ranked.length === 0) return null;

    const best = ranked[0];
    const second = ranked.length > 1 ? ranked[1] : null;
    const margin = second ? best.score - second.score : best.score;

    if (best.score < 0.60 || best.energyRatio < 0.65) return null;
    if (second && margin < 0.06) return null;

    return best;
  }

  _computeDiffArrays(squareFeatures, refFrame, game) {
    // Build discount mask for squares prone to non-move highlights (previous move from/to, kings)
    const discountMask = new Uint8Array(64);
    if (game && typeof game.getHistory === 'function') {
      const hist = game.getHistory();
      if (hist && hist.length > 0) {
        const last = hist[hist.length - 1];
        const lf = squareToIdx(last.from);
        const lt = squareToIdx(last.to);
        if (lf >= 0) discountMask[lf] = 1;
        if (lt >= 0) discountMask[lt] = 1;
      }
    }
    if (game && typeof game.getKingSquare === 'function') {
      const wk = squareToIdx(game.getKingSquare('w'));
      const bk = squareToIdx(game.getKingSquare('b'));
      if (wk >= 0) discountMask[wk] = 1;
      if (bk >= 0) discountMask[bk] = 1;
    }

    const rawDiffs = new Float32Array(64);
    const structDiffs = new Float32Array(64);
    const effectiveDiffs = new Float32Array(64);
    let maxRawDiff = 0;
    let maxStructDiff = 0;
    let maxEffectiveDiff = 0;
    const rawChangedEntries = [];
    const structChangedEntries = [];

    for (let row = 0; row < 8; row++) {
      for (let col = 0; col < 8; col++) {
        const m = computeSquareDiffMetrics(squareFeatures[row][col], refFrame[row][col]);
        const [boardRow, boardCol] = visualToBoard(row, col, this.flipped);
        const idx = boardRow * 8 + boardCol;
        rawDiffs[idx] = m.rawDiff;
        structDiffs[idx] = m.structDiff;

        let eff = m.structDiff;
        if (discountMask[idx] === 1 && (m.structDiff < this.diffThreshold * 0.9 || m.corr > 0.82)) {
          eff = m.structDiff * 0.2;
        }
        effectiveDiffs[idx] = eff;

        if (m.rawDiff > maxRawDiff) maxRawDiff = m.rawDiff;
        if (m.structDiff > maxStructDiff) maxStructDiff = m.structDiff;
        if (eff > maxEffectiveDiff) maxEffectiveDiff = eff;

        if (m.rawDiff >= this.diffThreshold) {
          rawChangedEntries.push({ idx, sq: idxToSquare(idx), diff: m.rawDiff });
        }
        if (eff >= this.diffThreshold * 0.7) {
          structChangedEntries.push({ idx, sq: idxToSquare(idx), diff: eff });
        }
      }
    }

    rawChangedEntries.sort((a, b) => b.diff - a.diff);
    structChangedEntries.sort((a, b) => b.diff - a.diff);

    const noiseFloor = this.diffThreshold * 0.38;
    let totalExcess = 0;
    const excess = new Float32Array(64);
    for (let i = 0; i < 64; i++) {
      const e = effectiveDiffs[i] > noiseFloor ? effectiveDiffs[i] - noiseFloor : 0;
      excess[i] = e;
      totalExcess += e;
    }

    return {
      rawDiffs,
      structDiffs,
      effectiveDiffs,
      maxRawDiff,
      maxStructDiff,
      maxEffectiveDiff,
      rawChangedEntries,
      structChangedEntries,
      excess,
      totalExcess,
    };
  }

  _rankSinglePlyMoves(
    squareFeatures,
    refFrame,
    game,
    effectiveDiffs,
    excess,
    totalExcess,
    legalMoves,
    hasTpl,
    fallbackEmpty,
    excludeMove = null
  ) {
    // Group promotion variants by (from, to) so they don't cause false ambiguity
    const groupedByKey = new Map();

    for (let mi = 0; mi < legalMoves.length; mi++) {
      const move = legalMoves[mi];
      if (excludeMove && move.from === excludeMove.from && move.to === excludeMove.to) {
        continue;
      }

      const expectedIdxs = getExpectedChangedSquares(move, game);
      if (expectedIdxs.length === 0) continue;

      let expectedExcess = 0;
      let minExpectedDiff = Infinity;
      let sumExpectedDiff = 0;
      let hitCount = 0;

      for (let j = 0; j < expectedIdxs.length; j++) {
        const idx = expectedIdxs[j];
        const d = effectiveDiffs[idx];
        expectedExcess += excess[idx];
        sumExpectedDiff += d;
        if (d < minExpectedDiff) minExpectedDiff = d;
        if (d >= this.diffThreshold * 0.6) hitCount++;
      }

      const energyRatio = totalExcess > 0 ? expectedExcess / totalExcess : 0;
      const meanExpectedDiff = sumExpectedDiff / expectedIdxs.length;
      const hitRatio = hitCount / expectedIdxs.length;
      const minRatio = clamp(minExpectedDiff / Math.max(this.diffThreshold, meanExpectedDiff * 0.65), 0, 1);

      // Base geometric score in [0, 1]
      let score = energyRatio * 0.62 + hitRatio * 0.23 + minRatio * 0.15;

      // Penalize strongly if any expected square barely changed
      if (minExpectedDiff < this.diffThreshold * 0.45) {
        score *= 0.45;
      }

      const fromIdx = expectedIdxs[0];
      const toIdx = expectedIdxs[1];
      const [fromVr, fromVc] = boardToVisual(fromIdx >> 3, fromIdx & 7, this.flipped);
      const [toVr, toVc] = boardToVisual(toIdx >> 3, toIdx & 7, this.flipped);
      const fromOcc = measureSquareOccupancy(squareFeatures[fromVr][fromVc]);
      const toOcc = measureSquareOccupancy(squareFeatures[toVr][toVc]);

      // Reject empty / legal-move-dot destinations and un-vacated origins
      if (!toOcc.hasPiece) {
        score *= 0.35;
      }
      if (fromOcc.hasPiece) {
        score *= 0.45;
      }

      // Appearance bonus for `from` (should look empty) and `to` (should look like moving piece)
      const expectedPieceCode = move.color + (move.promotion || move.piece);

      score += this._scoreSquareAppearance(squareFeatures, fromIdx, null, hasTpl, fallbackEmpty, refFrame);
      score += this._scoreSquareAppearance(
        squareFeatures,
        toIdx,
        expectedPieceCode,
        hasTpl,
        fallbackEmpty,
        refFrame
      );

      // Default promotion tie-breaker to Queen when uncalibrated
      if (!hasTpl && move.promotion === 'q') {
        score += 0.02;
      }

      const groupKey = `${move.from}:${move.to}`;
      const prev = groupedByKey.get(groupKey);
      if (!prev || score > prev.score) {
        groupedByKey.set(groupKey, {
          move,
          score,
          energyRatio,
          minExpectedDiff,
          toHasPiece: toOcc.hasPiece,
        });
      }
    }

    return Array.from(groupedByKey.values()).sort((a, b) => b.score - a.score);
  }

  _tryReviseLastMove(squareFeatures, game, hasTpl, changedSquares) {
    if (!this._prevReferenceFrame || !this._lastCommittedMove) return null;
    if (
      !game ||
      typeof game.clone !== 'function' ||
      typeof game.undo !== 'function' ||
      typeof game.getHistory !== 'function'
    ) {
      return null;
    }

    const hist = game.getHistory();
    if (!hist || hist.length === 0 || hist.length !== this._lastCommittedMove.histLen) {
      return null;
    }

    const last = hist[hist.length - 1];
    if (!last || last.from !== this._lastCommittedMove.from || last.to !== this._lastCommittedMove.to) {
      return null;
    }

    const sim = game.clone();
    if (!sim.undo()) return null;

    const prevDiffs = this._computeDiffArrays(squareFeatures, this._prevReferenceFrame, sim);
    if (prevDiffs.maxEffectiveDiff < this.diffThreshold * 0.55) {
      return null;
    }

    const legalMoves = typeof sim.getLegalMoves === 'function' ? sim.getLegalMoves() : [];
    if (!legalMoves || legalMoves.length === 0) return null;

    const fallbackEmpty = hasTpl ? null : this._estimateEmptyStatsFromBoard(squareFeatures, sim);
    const ranked = this._rankSinglePlyMoves(
      squareFeatures,
      this._prevReferenceFrame,
      sim,
      prevDiffs.effectiveDiffs,
      prevDiffs.excess,
      prevDiffs.totalExcess,
      legalMoves,
      hasTpl,
      fallbackEmpty,
      { from: last.from, to: last.to }
    );

    const best = ranked.length > 0 ? ranked[0] : null;
    const second = ranked.length > 1 ? ranked[1] : null;
    const margin = best ? (second ? best.score - second.score : best.score) : 0;

    if (!best || !best.toHasPiece || best.score < 0.60 || best.energyRatio < 0.70) {
      return null;
    }
    if (second && margin < 0.08) {
      return null;
    }

    // Amend last committed move (keep _prevReferenceFrame so further drag adjustments remain recoverable)
    this.referenceFrame = squareFeatures;
    this._lastCommittedMove = {
      from: best.move.from,
      to: best.move.to,
      histLen: hist.length,
    };
    this._pendingFrame = null;
    this._pendingKey = '';
    this._stableCount = 0;

    return {
      status: 'matched',
      revised: true,
      undoCount: 1,
      move: best.move,
      moves: [best.move],
      confidence: clamp(best.score, 0, 1),
      changedSquares,
    };
  }

  detectMove(squareFeatures, game) {
    if (!isValidSquareFeatures(squareFeatures)) {
      return { status: 'no_match', confidence: 0, changedSquares: [] };
    }

    if (!this.referenceFrame) {
      this.setReferenceFrame(squareFeatures);
      return { status: 'unchanged', confidence: 1, changedSquares: [] };
    }

    const {
      effectiveDiffs,
      maxRawDiff,
      maxStructDiff,
      maxEffectiveDiff,
      rawChangedEntries,
      structChangedEntries,
      excess,
      totalExcess,
    } = this._computeDiffArrays(squareFeatures, this.referenceFrame, game);

    const primaryEntries = structChangedEntries.length > 0 ? structChangedEntries : rawChangedEntries;
    const changedSquares = primaryEntries.map((e) => e.sq);

    if (maxRawDiff < this.diffThreshold && maxStructDiff < this.diffThreshold * 0.75) {
      this._pendingFrame = null;
      this._pendingKey = '';
      this._stableCount = 0;
      return { status: 'unchanged', confidence: 1, changedSquares: [] };
    }

    // Stability debouncing across consecutive frames
    const sigKey = changedSquares.slice(0, 6).slice().sort().join(',');
    let frameClose = false;
    if (this._pendingFrame) {
      let maxInterFrameDiff = 0;
      for (let row = 0; row < 8; row++) {
        for (let col = 0; col < 8; col++) {
          const im = computeSquareDiffMetrics(squareFeatures[row][col], this._pendingFrame[row][col]);
          const d = Math.max(im.structDiff, im.rawDiff * 0.45);
          if (d > maxInterFrameDiff) maxInterFrameDiff = d;
        }
      }
      const interThresh = Math.max(6, this.diffThreshold * 0.55);
      frameClose = maxInterFrameDiff < interThresh && sigKey === this._pendingKey;
    }

    if (frameClose) {
      this._stableCount += 1;
    } else {
      this._stableCount = 1;
      this._pendingKey = sigKey;
    }
    this._pendingFrame = squareFeatures;

    if (this._stableCount < this.stabilityFrames) {
      return { status: 'unstable', confidence: 0, changedSquares };
    }

    // If the stable change is purely a background tint/highlight shift (no structural piece change),
    // treat as unchanged so clicking/hovering a piece doesn't trigger false mismatches.
    if (maxEffectiveDiff < this.diffThreshold * 0.55) {
      return { status: 'unchanged', confidence: 1, changedSquares: [] };
    }

    const legalMoves = game && typeof game.getLegalMoves === 'function' ? game.getLegalMoves() : [];
    const hasTpl = this.hasTemplates();
    if (!legalMoves || legalMoves.length === 0) {
      const revised = this._tryReviseLastMove(squareFeatures, game, hasTpl, changedSquares);
      if (revised) return revised;
      return { status: 'no_match', confidence: 0, changedSquares };
    }

    const fallbackEmpty = hasTpl ? null : this._estimateEmptyStatsFromBoard(squareFeatures, game);
    const ranked = this._rankSinglePlyMoves(
      squareFeatures,
      this.referenceFrame,
      game,
      effectiveDiffs,
      excess,
      totalExcess,
      legalMoves,
      hasTpl,
      fallbackEmpty
    );

    const best = ranked.length > 0 ? ranked[0] : null;
    const second = ranked.length > 1 ? ranked[1] : null;
    const margin = best ? (second ? best.score - second.score : best.score) : 0;

    const singleWeak =
      !best ||
      best.score < 0.55 ||
      (second && margin < 0.08) ||
      (best.energyRatio < 0.68 && structChangedEntries.length >= 3);

    if (singleWeak) {
      const twoPly = this._detectTwoPlyMove(
        squareFeatures,
        game,
        effectiveDiffs,
        excess,
        totalExcess,
        legalMoves,
        hasTpl,
        fallbackEmpty
      );
      if (
        twoPly &&
        (!best || twoPly.score > best.score + 0.05 || best.score < 0.55 || best.energyRatio < 0.68)
      ) {
        this._prevReferenceFrame = null;
        this._lastCommittedMove = null;
        this.referenceFrame = squareFeatures;
        this._pendingFrame = null;
        this._pendingKey = '';
        this._stableCount = 0;

        return {
          status: 'matched',
          move: twoPly.move1,
          moves: [twoPly.move1, twoPly.move2],
          confidence: clamp(twoPly.score, 0, 1),
          changedSquares,
        };
      }
    }

    if (!best || best.score < 0.55) {
      const revised = this._tryReviseLastMove(squareFeatures, game, hasTpl, changedSquares);
      if (revised) return revised;
      return {
        status: 'no_match',
        confidence: best ? clamp(best.score, 0, 1) : 0,
        changedSquares,
      };
    }

    if (second && margin < 0.08) {
      const revised = this._tryReviseLastMove(squareFeatures, game, hasTpl, changedSquares);
      if (revised) return revised;
      return {
        status: 'ambiguous',
        confidence: clamp(margin, 0, 1),
        changedSquares,
      };
    }

    // Confirmed 1-ply match: save previous reference for potential drag-over revision, then advance
    const prevHistLen = game && typeof game.getHistory === 'function' ? game.getHistory().length : 0;
    this._prevReferenceFrame = this.referenceFrame;
    this._lastCommittedMove = {
      from: best.move.from,
      to: best.move.to,
      histLen: prevHistLen + 1,
    };
    this.referenceFrame = squareFeatures;
    this._pendingFrame = null;
    this._pendingKey = '';
    this._stableCount = 0;

    return {
      status: 'matched',
      move: best.move,
      moves: [best.move],
      confidence: clamp(best.score, 0, 1),
      changedSquares,
    };
  }
}
