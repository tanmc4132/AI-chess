import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { prepareDataDir } = require('../electron/data-dir.cjs');

let failed = 0;
function test(name, fn) {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'chess-data-dir-'));
  try {
    fn(root);
    console.log(`  PASS  ${name}`);
  } catch (err) {
    failed++;
    console.error(`  FAIL  ${name}\n        ${err.message}`);
  } finally {
    fs.rmSync(root, { recursive: true, force: true });
  }
}

test('copies legacy data into an empty data dir', (root) => {
  const legacy = path.join(root, 'legacy');
  const dest = path.join(root, 'appdata', 'ai-data');
  fs.mkdirSync(legacy);
  fs.writeFileSync(path.join(legacy, 'chess_nn.pt'), 'model');
  fs.writeFileSync(path.join(legacy, 'replay_buffer.jsonl'), 'replay');
  assert.deepEqual(prepareDataDir(dest, legacy), ['chess_nn.pt', 'replay_buffer.jsonl']);
  assert.equal(fs.readFileSync(path.join(dest, 'chess_nn.pt'), 'utf8'), 'model');
  assert.ok(fs.existsSync(path.join(legacy, 'chess_nn.pt')), 'legacy files must be kept (copy, not move)');
});

test('never overwrites a data dir that already has data', (root) => {
  const legacy = path.join(root, 'legacy');
  const dest = path.join(root, 'dest');
  fs.mkdirSync(legacy);
  fs.mkdirSync(dest);
  fs.writeFileSync(path.join(legacy, 'chess_nn.pt'), 'old');
  fs.writeFileSync(path.join(legacy, 'replay_buffer.jsonl'), 'old');
  fs.writeFileSync(path.join(dest, 'replay_buffer.jsonl'), 'current');
  assert.deepEqual(prepareDataDir(dest, legacy), []);
  assert.equal(fs.readFileSync(path.join(dest, 'replay_buffer.jsonl'), 'utf8'), 'current');
  assert.ok(!fs.existsSync(path.join(dest, 'chess_nn.pt')));
});

test('creates the data dir when there is no legacy data', (root) => {
  const dest = path.join(root, 'a', 'b');
  assert.deepEqual(prepareDataDir(dest, path.join(root, 'missing')), []);
  assert.ok(fs.statSync(dest).isDirectory());
});

if (failed > 0) process.exit(1);
