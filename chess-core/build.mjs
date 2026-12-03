// Build the Rust core (release) and copy it into ai-server/ as chess_core.pyd.
// Toolchain: rustup stable x86_64-pc-windows-gnu, linked with MSYS2 ucrt64 gcc.
import { execFileSync } from 'node:child_process';
import { copyFileSync } from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const env = { ...process.env };
const extra = [path.join(os.homedir(), '.cargo', 'bin'), 'C:\\msys64\\ucrt64\\bin'];
const key = Object.keys(env).find((k) => k.toUpperCase() === 'PATH') || 'PATH';
env[key] = [...extra, env[key]].join(path.delimiter);

execFileSync('cargo', ['build', '--release'], { cwd: here, env, stdio: 'inherit' });
const out = path.join(here, '..', 'ai-server', 'chess_core.pyd');
copyFileSync(path.join(here, 'target', 'release', 'chess_core.dll'), out);
console.log(`copied -> ${out}`);
