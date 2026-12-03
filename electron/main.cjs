'use strict';

const { app, BrowserWindow, ipcMain, desktopCapturer, session } = require('electron');
const { spawn } = require('node:child_process');
const http = require('node:http');
const fs = require('node:fs');
const path = require('node:path');
const { prepareDataDir } = require('./data-dir.cjs');

const MIME_TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.webp': 'image/webp',
  '.ico': 'image/x-icon',
  '.woff2': 'font/woff2',
};

let mainWindow = null;
let staticServer = null;
let serverUrl = null;
let selectedSourceId = null;
let nnServerProcess = null;

function resolveNnServerScript() {
  const candidates = [];
  if (process.resourcesPath) {
    candidates.push(path.join(process.resourcesPath, 'ai-server', 'server.py'));
  }
  candidates.push(path.join(__dirname, '..', 'ai-server', 'server.py'));

  for (const scriptPath of candidates) {
    try {
      if (fs.existsSync(scriptPath)) {
        return scriptPath;
      }
    } catch {
      // Ignore fs check errors
    }
  }
  return null;
}

function resolvePythonBinary(aiServerDir) {
  const venvCandidates = [
    path.join(aiServerDir, '.venv', 'Scripts', 'python.exe'),
    path.join(__dirname, '..', 'ai-server', '.venv', 'Scripts', 'python.exe'),
  ];

  for (const binPath of venvCandidates) {
    try {
      if (fs.existsSync(binPath)) {
        return binPath;
      }
    } catch {
      // Ignore fs check errors
    }
  }
  return 'python';
}

function startNnServer() {
  if (nnServerProcess && !nnServerProcess.killed) return;

  const serverScript = resolveNnServerScript();
  if (!serverScript) {
    return;
  }

  const aiServerDir = path.dirname(serverScript);
  const pythonBin = resolvePythonBinary(aiServerDir);

  // Learned model + replay buffer live in a per-user folder: the portable exe unpacks
  // ai-server/ into a temp folder that is wiped, so data next to server.py would be lost.
  const dataDir = path.join(app.getPath('appData'), 'TroLyCoVua', 'ai-data');
  try {
    const copied = prepareDataDir(dataDir, path.join(aiServerDir, 'data'));
    if (copied.length) console.log(`[nn-server] Migrated ${copied.join(', ')} to ${dataDir}`);
  } catch (err) {
    console.warn('[nn-server] Could not prepare AI data folder:', err?.message || err);
  }

  try {
    const child = spawn(pythonBin, [serverScript], {
      cwd: aiServerDir,
      detached: false,
      windowsHide: true,
      stdio: ['ignore', 'pipe', 'pipe'],
      env: { ...process.env, PYTHONUNBUFFERED: '1', CHESS_NN_DATA_DIR: dataDir },
    });

    nnServerProcess = child;

    child.stdout?.on('data', (chunk) => {
      const text = String(chunk || '').trim();
      if (text) console.log(`[nn-server] ${text}`);
    });

    child.stderr?.on('data', (chunk) => {
      const text = String(chunk || '').trim();
      if (text) console.warn(`[nn-server] ${text}`);
    });

    child.on('error', (err) => {
      console.warn('[nn-server] Could not start Python AI server:', err?.message || err);
      if (nnServerProcess === child) {
        nnServerProcess = null;
      }
    });

    child.on('exit', () => {
      if (nnServerProcess === child) {
        nnServerProcess = null;
      }
    });
  } catch (err) {
    console.warn('[nn-server] Failed to spawn Python AI server:', err?.message || err);
    nnServerProcess = null;
  }
}

function stopNnServer() {
  if (!nnServerProcess) return;
  const child = nnServerProcess;
  nnServerProcess = null;
  try {
    if (!child.killed) {
      child.kill();
    }
  } catch {
    // Ignore errors during shutdown
  }
}

function startStaticServer() {
  const appRoot = app.getAppPath();
  const normalizedRoot = path.resolve(appRoot);

  return new Promise((resolve, reject) => {
    const server = http.createServer((req, res) => {
      try {
        const rawUrl = req.url || '/';
        const urlPath = rawUrl.split('?')[0];
        let relPath = decodeURIComponent(urlPath === '/' ? '/index.html' : urlPath);
        if (relPath.startsWith('/')) relPath = relPath.slice(1);

        const filePath = path.resolve(normalizedRoot, relPath);
        if (!filePath.startsWith(normalizedRoot + path.sep) && filePath !== normalizedRoot) {
          res.writeHead(403, { 'Content-Type': 'text/plain; charset=utf-8' });
          res.end('Forbidden');
          return;
        }

        fs.readFile(filePath, (err, data) => {
          if (err) {
            res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' });
            res.end('Not Found');
            return;
          }

          const ext = path.extname(filePath).toLowerCase();
          const contentType = MIME_TYPES[ext] || 'application/octet-stream';
          res.writeHead(200, {
            'Content-Type': contentType,
            'Cache-Control': 'no-cache',
          });
          res.end(data);
        });
      } catch (_err) {
        res.writeHead(400, { 'Content-Type': 'text/plain; charset=utf-8' });
        res.end('Bad Request');
      }
    });

    server.on('error', reject);
    server.listen(0, '127.0.0.1', () => {
      const addr = server.address();
      if (!addr || typeof addr === 'string') {
        reject(new Error('Failed to bind local HTTP server'));
        return;
      }
      resolve({ server, url: `http://127.0.0.1:${addr.port}` });
    });
  });
}

function registerIpcHandlers() {
  ipcMain.handle('chess:list-sources', async () => {
    const sources = await desktopCapturer.getSources({
      types: ['window', 'screen'],
      thumbnailSize: { width: 320, height: 180 },
    });

    return sources.map((source) => ({
      id: source.id,
      name: source.name,
      thumbnail: source.thumbnail ? source.thumbnail.toDataURL() : '',
      type: source.id.startsWith('screen:') ? 'screen' : 'window',
    }));
  });

  ipcMain.handle('chess:select-source', (_event, sourceId) => {
    selectedSourceId = typeof sourceId === 'string' && sourceId.length > 0 ? sourceId : null;
  });

  ipcMain.handle('chess:set-always-on-top', (event, flag) => {
    const win = BrowserWindow.fromWebContents(event.sender) || mainWindow;
    if (!win || win.isDestroyed()) return false;
    win.setAlwaysOnTop(!!flag, 'screen-saver');
    return win.isAlwaysOnTop();
  });

  ipcMain.handle('chess:get-always-on-top', (event) => {
    const win = BrowserWindow.fromWebContents(event.sender) || mainWindow;
    if (!win || win.isDestroyed()) return false;
    return win.isAlwaysOnTop();
  });
}

function configureDisplayMediaHandler() {
  session.defaultSession.setDisplayMediaRequestHandler(async (_request, callback) => {
    try {
      const sources = await desktopCapturer.getSources({ types: ['screen', 'window'] });
      let chosenSource = null;

      if (selectedSourceId) {
        chosenSource = sources.find((source) => source.id === selectedSourceId) || null;
      }
      if (!chosenSource) {
        chosenSource =
          sources.find((source) => source.id.startsWith('screen:')) || sources[0] || null;
      }

      if (chosenSource) {
        callback({ video: chosenSource });
      } else {
        callback({});
      }
    } catch (err) {
      console.error('DisplayMediaRequestHandler error:', err);
      callback({});
    }
  });
}

function createWindow(url) {
  mainWindow = new BrowserWindow({
    width: 1320,
    height: 860,
    minWidth: 980,
    minHeight: 680,
    backgroundColor: '#0f172a',
    autoHideMenuBar: true,
    title: 'Trợ Lý Cờ Vua',
    webPreferences: {
      preload: path.join(__dirname, 'preload.cjs'),
      contextIsolation: true,
      nodeIntegration: false,
    },
  });

  mainWindow.loadURL(url);

  mainWindow.on('closed', () => {
    mainWindow = null;
  });
}

app.whenReady().then(async () => {
  registerIpcHandlers();
  configureDisplayMediaHandler();
  startNnServer();

  const started = await startStaticServer();
  staticServer = started.server;
  serverUrl = started.url;

  createWindow(serverUrl);

  app.on('activate', () => {
    if (BrowserWindow.getAllWindows().length === 0 && serverUrl) {
      createWindow(serverUrl);
    }
  });
});

app.on('window-all-closed', () => {
  if (process.platform !== 'darwin') {
    app.quit();
  }
});

app.on('will-quit', () => {
  stopNnServer();
  if (staticServer) {
    staticServer.close();
    staticServer = null;
  }
});
