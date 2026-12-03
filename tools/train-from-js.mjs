// Teach the NN from the JS engine (distillation) and gate it with NN-vs-JS arenas.
// Needs the NN server running (the desktop app, or `npm run nn:server`).
//
//   node tools/train-from-js.mjs [--rounds 10] [--games 200] [--depth 4] [--time 400]
//                                [--workers N] [--arena-every 5] [--reuse 1.5] [--arena-only] [--arena-games 12] [--server URL]
//
// Each round: JS-vs-JS games on worker threads (random pick among near-equal top moves in the
// first plies for variety) -> POST /learn/games (each sample trained ~--reuse times; the GPU trains
// a round while the CPU generates the next). Every --arena-every rounds and at the end:
// 12 NN-vs-JS games at the app's settings -> POST /arena (the app suggests NN moves only once passed).
//
//   node tools/train-from-js.mjs --pgn games.pgn [--max-games 100000] [--chunk 1000] [--reuse 1] [--skip N]
//
// --pgn: learn from human games instead (e.g. the Lichess Elite Database). Only games with
// [Termination "Normal"] are used (time forfeits say nothing about the position); --arena-every
// then counts chunks.
import http from 'node:http';
import fs from 'node:fs';
import os from 'node:os';
import readline from 'node:readline';
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';
import { ChessGame } from '../src/rules.js';
import { ChessAI } from '../src/ai.js';

const MAX_PLIES = 200;
const RANDOM_PLIES = 10; // pick among top moves within RANDOM_MARGIN_CP of the best for this many plies
const RANDOM_MARGIN_CP = 40;

function playJsGame({ depth, timeMs }) {
  const g = new ChessGame();
  const ai = new ChessAI();
  const moves = [];
  let status = g.getStatus();
  while (!status.isOver && moves.length < MAX_PLIES) {
    const r = ai.analyze(g, { depth, timeLimitMs: timeMs, topN: 4 });
    const top = r.topMoves || [];
    if (!top.length) break;
    let pick = top[0];
    if (moves.length < RANDOM_PLIES) {
      const near = top.filter((t) => Math.abs((t.evalCp ?? 0) - (top[0].evalCp ?? 0)) <= RANDOM_MARGIN_CP);
      pick = near[Math.floor(Math.random() * near.length)];
    }
    const { from, to, promotion } = pick.move;
    moves.push({ fen: g.toFen(), from, to, promotion: promotion || null });
    if (!g.makeMove({ from, to, promotion: promotion || undefined })) throw new Error(`illegal JS move at ${g.toFen()}`);
    status = g.getStatus();
  }
  return { moves, result: status.isOver ? status.result : '1/2-1/2' };
}

if (!isMainThread) {
  for (;;) parentPort.postMessage(playJsGame(workerData));
}

// ---------------------------------------------------------------- main thread
const args = process.argv.slice(2);
const opt = (name, def) => {
  const i = args.indexOf(`--${name}`);
  return i >= 0 && args[i + 1] !== undefined ? args[i + 1] : def;
};
const SERVER = opt('server', 'http://127.0.0.1:8765');
const ROUNDS = Number(opt('rounds', 10));
const GAMES = Number(opt('games', 200));
const DEPTH = Number(opt('depth', 4));
const TIME_MS = Number(opt('time', 400));
const WORKERS = Number(opt('workers', Math.max(1, Math.min(12, os.cpus().length - 2))));
const ARENA_EVERY = Number(opt('arena-every', 5));
const REUSE = Number(opt('reuse', 1.5));
const ARENA_ONLY = args.includes('--arena-only');
const PGN = opt('pgn', null);
const MAX_GAMES = Number(opt('max-games', 100000));
const CHUNK = Number(opt('chunk', 1000));
const SKIP = Number(opt('skip', 0)); // --pgn: skip the first N usable games (already learned)

const RESULTS = new Set(['1-0', '0-1', '1/2-1/2']);

// One PGN game (headers + movetext) -> { moves: [{fen, from, to, promotion}], result } or null
function pgnToGame(lines) {
  let result = null;
  let normal = false;
  const text = [];
  for (const line of lines) {
    if (line.startsWith('[')) {
      const m = /^\[(\w+) "(.*)"\]/.exec(line);
      if (m && m[1] === 'Result') result = m[2];
      if (m && m[1] === 'Termination') normal = m[2] === 'Normal';
    } else text.push(line);
  }
  if (!normal || !RESULTS.has(result)) return null;
  const tokens = text
    .join(' ')
    .replace(/\{[^}]*\}/g, ' ')
    .replace(/\([^)]*\)/g, ' ')
    .replace(/\d+\.(\.\.)?/g, ' ')
    .split(/\s+/)
    .filter((t) => t && !RESULTS.has(t) && t !== '*' && !t.startsWith('$'));
  const g = new ChessGame();
  const moves = [];
  for (const san of tokens) {
    const fen = g.toFen();
    const mv = g.makeMove(san);
    if (!mv) return null; // unparsable game: skip it whole
    moves.push({ fen, from: mv.from, to: mv.to, promotion: mv.promotion || null });
  }
  return moves.length ? { moves, result } : null;
}

async function* pgnGames(file) {
  const rl = readline.createInterface({ input: fs.createReadStream(file, 'utf8'), crlfDelay: Infinity });
  let lines = [];
  for await (const line of rl) {
    if (line.startsWith('[Event ') && lines.length) {
      const game = pgnToGame(lines);
      if (game) yield game;
      lines = [];
    }
    if (line.trim()) lines.push(line);
  }
  const game = lines.length ? pgnToGame(lines) : null;
  if (game) yield game;
}

// node:http, not fetch: fetch gives up after 300 s without response headers, and a big
// /learn/games batch can train longer than that
function post(path, body) {
  const payload = JSON.stringify(body);
  return new Promise((resolve, reject) => {
    const req = http.request(
      new URL(path, SERVER),
      { method: 'POST', headers: { 'Content-Type': 'application/json', 'Content-Length': Buffer.byteLength(payload) } },
      (res) => {
        let text = '';
        res.setEncoding('utf8');
        res.on('data', (c) => (text += c));
        res.on('end', () => {
          try {
            const data = JSON.parse(text);
            if (res.statusCode !== 200 || data.ok === false) reject(new Error(`${path}: ${data.error || res.statusCode}`));
            else resolve(data);
          } catch (e) {
            reject(e);
          }
        });
      }
    );
    req.on('error', reject);
    req.end(payload);
  });
}

function generateGames(n) {
  return new Promise((resolve, reject) => {
    const games = [];
    const workers = [];
    const done = () => workers.forEach((w) => w.terminate());
    for (let i = 0; i < Math.min(WORKERS, n); i++) {
      const w = new Worker(new URL(import.meta.url), { workerData: { depth: DEPTH, timeMs: TIME_MS } });
      w.on('message', (game) => {
        if (games.length >= n) return;
        games.push(game);
        process.stdout.write(`\r  sinh ván JS: ${games.length}/${n}`);
        if (games.length === n) {
          done();
          process.stdout.write('\n');
          resolve(games);
        }
      });
      w.on('error', (e) => {
        done();
        reject(e);
      });
      workers.push(w);
    }
  });
}

// Same conditions as the app: NN 900 ms/move, JS depth 4 / 1100 ms. 6 openings x both colours.
const ARENA_OPENINGS = [
  [],
  ['e4', 'e5', 'Nf3', 'Nc6', 'Bc4'],
  ['e4', 'c5', 'Nf3', 'd6'],
  ['d4', 'd5', 'c4', 'e6'],
  ['e4', 'e6', 'd4', 'd5'],
  ['c4', 'e5', 'Nc3', 'Nf6'],
  // extra openings for --arena-games > 12
  ['e4', 'c6', 'd4', 'd5'],
  ['d4', 'Nf6', 'c4', 'g6', 'Nc3', 'Bg7'],
  ['e4', 'e5', 'Nf3', 'Nc6', 'Bb5'],
  ['d4', 'Nf6', 'c4', 'e6', 'Nc3', 'Bb4'],
  ['e4', 'c5', 'Nc3', 'Nc6'],
  ['d4', 'd5', 'c4', 'c6'],
  ['Nf3', 'd5', 'g3', 'Nf6'],
  ['e4', 'd5', 'exd5', 'Qxd5'],
  ['d4', 'Nf6', 'Bf4', 'd5'],
  ['e4', 'g6', 'd4', 'Bg7'],
  ['e4', 'e5', 'Nf3', 'Nf6'],
  ['d4', 'f5', 'g3', 'Nf6'],
  ['e4', 'c5', 'Nf3', 'e6', 'd4', 'cxd4', 'Nxd4'],
  ['d4', 'Nf6', 'c4', 'c5', 'd5', 'e6'],
  ['e4', 'Nf6', 'e5', 'Nd5'],
  ['c4', 'c5', 'Nf3', 'Nf6'],
  ['e4', 'e5', 'f4', 'exf4'],
  ['d4', 'd5', 'Nf3', 'Nf6', 'e3', 'e6'],
  ['e4', 'd6', 'd4', 'Nf6', 'Nc3', 'g6'],
];

const ARENA_GAMES = Number(opt('arena-games', 12)); // 2 per opening, up to 2 x ARENA_OPENINGS.length

async function arena() {
  const score = { wins: 0, draws: 0, losses: 0 };
  for (const opening of ARENA_OPENINGS.slice(0, Math.ceil(ARENA_GAMES / 2))) {
    for (const nnWhite of [true, false]) {
      const g = new ChessGame();
      for (const san of opening) g.makeMove(san);
      const ai = new ChessAI();
      let status = g.getStatus();
      let plies = 0;
      while (!status.isOver && plies < MAX_PLIES) {
        const nnTurn = (g.getTurn() === 'w') === nnWhite;
        const mv = nnTurn
          ? (await post('/analyze', { fen: g.toFen(), timeLimitMs: 900, topN: 1 })).bestMove
          : ai.analyze(g, { depth: 4, timeLimitMs: 1100, topN: 1 }).bestMove;
        if (!mv || !g.makeMove({ from: mv.from, to: mv.to, promotion: mv.promotion || undefined })) {
          throw new Error(`${nnTurn ? 'NN' : 'JS'} illegal move ${JSON.stringify(mv)} at ${g.toFen()}`);
        }
        plies++;
        status = g.getStatus();
      }
      const result = status.isOver ? status.result : '1/2-1/2';
      if (result === '1/2-1/2') score.draws++;
      else if ((result === '1-0') === nnWhite) score.wins++;
      else score.losses++;
      process.stdout.write(`\r  đấu thử NN vs JS: thắng ${score.wins} · hòa ${score.draws} · thua ${score.losses}`);
    }
  }
  process.stdout.write('\n');
  const { arena: a } = await post('/arena', score);
  console.log(`  => điểm NN ${(a.score * 100).toFixed(0)}% — ${a.passed ? 'ĐẠT: app sẽ dùng NN để gợi ý' : 'chưa đạt (cần ≥55%): app vẫn gợi ý bằng JS'}`);
  return a;
}

try {
  await fetch(SERVER + '/health');
} catch {
  console.error(`Không kết nối được server NN ở ${SERVER}. Hãy mở app (hoặc npm run nn:server) trước.`);
  process.exit(1);
}

if (ARENA_ONLY) {
  await arena();
} else if (PGN) {
  const reuse = Number(opt('reuse', 1));
  const arenaEvery = Number(opt('arena-every', 50));
  const totalChunks = Math.ceil(MAX_GAMES / CHUNK);
  console.log(`Học từ ván PGN: ${MAX_GAMES} ván (${totalChunks} lô × ${CHUNK}), mỗi thế cờ học ~${reuse} lần`);
  let training = Promise.resolve();
  let chunk = [];
  let chunkNo = 0;
  let seen = 0;
  let arenaAt = 0; // chunk the last arena ran after
  const t0 = Date.now();
  const flush = async () => {
    chunkNo++;
    const games = chunk;
    chunk = [];
    await training; // the GPU trains one chunk while the next is parsed
    const no = chunkNo;
    training = post('/learn/games', { games, sampleReuse: reuse }).then((res) =>
      console.log(
        `  [lô ${no}/${totalChunks}] ${res.samplesAdded} thế cờ, loss ${res.loss} (tổng ${res.trainingSteps} bước) — ${((Date.now() - t0) / 60000).toFixed(1)} phút`
      )
    );
    if (no % arenaEvery === 0 || seen >= MAX_GAMES) {
      await training;
      arenaAt = no;
      await arena(); // no early stop: a pass keeps training on the rest of the file
    }
  };
  let skipped = 0;
  for await (const game of pgnGames(PGN)) {
    if (skipped < SKIP) {
      skipped++;
      continue;
    }
    chunk.push(game);
    seen++;
    if (chunk.length === CHUNK || seen >= MAX_GAMES) {
      await flush();
      if (seen >= MAX_GAMES) break;
    }
  }
  if (chunk.length) await flush();
  await training;
  if (arenaAt !== chunkNo) await arena(); // the file ran out before --max-games
} else {
  console.log(`Học từ engine JS: ${ROUNDS} vòng × ${GAMES} ván, độ sâu ${DEPTH}, ${WORKERS} luồng`);
  const learn = (round, games, t0) =>
    post('/learn/games', { games, sampleReuse: REUSE }).then((res) =>
      console.log(
        `  [vòng ${round}] đã học ${res.samplesAdded} thế cờ, loss ${res.loss} (tổng ${res.gamesLearned} ván, ${res.trainingSteps} bước) — ${((Date.now() - t0) / 1000).toFixed(0)}s`
      )
    );
  let training = Promise.resolve();
  for (let round = 1; round <= ROUNDS; round++) {
    console.log(`Vòng ${round}/${ROUNDS}`);
    const t0 = Date.now();
    const games = await generateGames(GAMES);
    await training; // one round training at a time; it overlapped this round's generation
    training = learn(round, games, t0);
    if (round % ARENA_EVERY === 0 || round === ROUNDS) {
      await training; // arena on the freshly trained weights, CPU free for the JS side
      const a = await arena();
      if (a.passed) break;
    }
  }
  await training;
}
