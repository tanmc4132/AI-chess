'use strict';

const fs = require('node:fs');
const path = require('node:path');

const DATA_FILES = ['chess_nn.pt', 'replay_buffer.jsonl'];

/**
 * Make sure the persistent AI data folder exists. If it holds none of the data files yet,
 * copy them once from `legacyDir` (the old `ai-server/data` next to server.py, which for the
 * portable exe lives in a temp folder that is wiped). Never overwrites existing files.
 * Returns the names of the files copied.
 */
function prepareDataDir(dataDir, legacyDir) {
  fs.mkdirSync(dataDir, { recursive: true });
  if (DATA_FILES.some((name) => fs.existsSync(path.join(dataDir, name)))) return [];

  const copied = [];
  for (const name of DATA_FILES) {
    const src = path.join(legacyDir, name);
    if (fs.existsSync(src)) {
      fs.copyFileSync(src, path.join(dataDir, name), fs.constants.COPYFILE_EXCL);
      copied.push(name);
    }
  }
  return copied;
}

module.exports = { prepareDataDir, DATA_FILES };
