// Before `electron-builder`: copy the trained NN (chess_nn.pt) into build-model/, which the exe ships
// as resources/ai-server/data/. On first run electron/data-dir.cjs copies it into the user's empty
// AI data folder, so other machines start with the trained model (arena gate result included).
import fs from 'node:fs';
import path from 'node:path';

const dataDir = process.env.CHESS_NN_DATA_DIR || path.join(process.env.APPDATA || '', 'TroLyCoVua', 'ai-data');
const src = path.join(dataDir, 'chess_nn.pt');
if (!fs.existsSync(src)) {
  console.error(`Không thấy model đã train: ${src}`);
  process.exit(1);
}
fs.mkdirSync('build-model', { recursive: true });
fs.copyFileSync(src, path.join('build-model', 'chess_nn.pt'));
console.log(`Đã chép model vào build-model/ (${(fs.statSync(src).size / 1e6).toFixed(0)} MB) từ ${src}`);
