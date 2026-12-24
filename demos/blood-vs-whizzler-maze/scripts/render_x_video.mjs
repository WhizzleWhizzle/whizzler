#!/usr/bin/env node
/**
 * Deterministic 1080p 60fps H.264 MP4 renderer for the 3D BFS Maze Race demo.
 * Uses an ephemeral local static server, headless Chrome CDP frame stepping,
 * and native macOS AVAssetWriter (frames_to_mp4.swift) for X-ready MP4 output.
 */

import http from 'node:http';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawn, spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DEMO_ROOT = path.resolve(__dirname, '..');
const WEB_ROOT = path.join(DEMO_ROOT, 'web');
const SWIFT_ENCODER = path.join(__dirname, 'frames_to_mp4.swift');

const CHROME_BIN = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const PRESET = process.argv[2] || '31x31';
const ASPECT = process.argv[3] || '16:9';
const FPS = 60;
const WIDTH = ASPECT === '9:16' ? 1080 : 1920;
const HEIGHT = ASPECT === '9:16' ? 1920 : 1080;
const OUT_MP4 =
  process.argv[4] ||
  path.join(DEMO_ROOT, `whizzler-v1.0.4-maze-race-${PRESET}-${WIDTH}x${HEIGHT}-${FPS}fps.mp4`);

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
};

function startStaticServer() {
  return new Promise((resolve, reject) => {
    const server = http.createServer((req, res) => {
      const reqPath = (req.url || '/').split('?')[0];
      const safeRel = path.normalize(reqPath === '/' ? '/index.html' : reqPath).replace(/^(\.\.[/\\])+/, '');
      const fullPath = path.join(WEB_ROOT, safeRel);
      if (!fullPath.startsWith(WEB_ROOT) || !fs.existsSync(fullPath)) {
        res.writeHead(404);
        res.end('Not found');
        return;
      }
      const ext = path.extname(fullPath).toLowerCase();
      res.writeHead(200, { 'Content-Type': MIME[ext] || 'application/octet-stream', 'Cache-Control': 'no-store' });
      fs.createReadStream(fullPath).pipe(res);
    });
    server.on('error', reject);
    server.listen(0, '127.0.0.1', () => {
      const addr = server.address();
      resolve({ server, port: addr.port });
    });
  });
}

class CDPClient {
  constructor(wsUrl) {
    this.wsUrl = wsUrl;
    this.nextId = 1;
    this.pending = new Map();
  }

  async connect() {
    this.ws = new WebSocket(this.wsUrl);
    await new Promise((resolve, reject) => {
      this.ws.addEventListener('open', resolve, { once: true });
      this.ws.addEventListener('error', reject, { once: true });
    });
    this.ws.addEventListener('message', (ev) => {
      const msg = JSON.parse(ev.data.toString());
      if (msg.id && this.pending.has(msg.id)) {
        const { resolve, reject } = this.pending.get(msg.id);
        this.pending.delete(msg.id);
        if (msg.error) reject(new Error(`${msg.error.message} (${msg.error.code})`));
        else resolve(msg.result);
      }
    });
  }

  send(method, params = {}) {
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.ws.send(JSON.stringify({ id, method, params }));
    });
  }

  async eval(expression) {
    const res = await this.send('Runtime.evaluate', {
      expression,
      awaitPromise: true,
      returnByValue: true,
    });
    if (res.exceptionDetails) {
      throw new Error(`Page eval error: ${JSON.stringify(res.exceptionDetails)}`);
    }
    return res.result?.value;
  }

  close() {
    try { this.ws?.close(); } catch {}
  }
}

async function waitForDevTools(port, timeoutMs = 15000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    try {
      const res = await fetch(`http://127.0.0.1:${port}/json/list`);
      if (res.ok) {
        const list = await res.json();
        const page = list.find((t) => t.type === 'page' && t.webSocketDebuggerUrl);
        if (page) return page.webSocketDebuggerUrl;
      }
    } catch {}
    await new Promise((r) => setTimeout(r, 120));
  }
  throw new Error('Timed out waiting for Chrome DevTools');
}

async function main() {
  const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'wz-xvideo-'));
  const framesDir = path.join(tmpRoot, 'frames');
  const profileDir = path.join(tmpRoot, 'chrome-profile');
  fs.mkdirSync(framesDir);
  fs.mkdirSync(profileDir);

  const { server, port } = await startStaticServer();
  const debugPort = 19222 + Math.floor(Math.random() * 8000);
  const url = `http://127.0.0.1:${port}/?preset=${encodeURIComponent(PRESET)}&aspect=${encodeURIComponent(ASPECT)}&record=1`;

  console.log(`Static server on 127.0.0.1:${port}, launching Chrome (${WIDTH}x${HEIGHT} @ ${FPS}fps)...`);
  const chrome = spawn(
    CHROME_BIN,
    [
      '--headless=new',
      `--remote-debugging-port=${debugPort}`,
      `--user-data-dir=${profileDir}`,
      `--window-size=${WIDTH},${HEIGHT}`,
      '--force-device-scale-factor=1',
      '--hide-scrollbars',
      '--use-gl=angle',
      '--use-angle=metal',
      '--enable-webgl',
      '--ignore-gpu-blocklist',
      '--disable-background-timer-throttling',
      '--disable-renderer-backgrounding',
      '--no-first-run',
      '--no-default-browser-check',
      'about:blank',
    ],
    { stdio: ['ignore', 'ignore', 'pipe'] }
  );

  let cdp = null;
  try {
    const wsUrl = await waitForDevTools(debugPort);
    cdp = new CDPClient(wsUrl);
    await cdp.connect();

    await cdp.send('Page.enable');
    await cdp.send('Runtime.enable');
    await cdp.send('Emulation.setDeviceMetricsOverride', {
      width: WIDTH,
      height: HEIGHT,
      deviceScaleFactor: 1,
      mobile: false,
    });

    await cdp.send('Page.navigate', { url });

    // Wait for deterministic recorder hook + fonts + images
    for (let i = 0; i < 200; i++) {
      const ready = await cdp.eval(`(async () => {
        if (!window.__recordReady) return false;
        await document.fonts.ready;
        const imgs = Array.from(document.images);
        if (!imgs.every(im => im.complete)) return false;
        return true;
      })()`);
      if (ready) break;
      await new Promise((r) => setTimeout(r, 80));
    }

    const readyCheck = await cdp.eval('Boolean(window.__recordReady)');
    if (!readyCheck) throw new Error('Demo did not become ready for recording');

    const dt = 1 / FPS;
    const leadInFrames = 12;   // 0.20s crisp intro beat
    const holdFrames = 150;    // 2.50s final victory hold for X viewers
    let frameIdx = 0;

    async function snapFrame(stepDt, advanceSim) {
      const state = await cdp.eval(`(() => {
        const s = window.__renderRecordFrame(${stepDt}, ${advanceSim});
        return s;
      })()`);
      // Let compositor commit the updated DOM + WebGL frame
      await cdp.eval(`new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))`);
      const { data } = await cdp.send('Page.captureScreenshot', {
        format: 'png',
        fromSurface: true,
      });
      const fname = `frame_${String(frameIdx).padStart(6, '0')}.png`;
      fs.writeFileSync(path.join(framesDir, fname), Buffer.from(data, 'base64'));
      frameIdx += 1;
      return state;
    }

    const tStart = Date.now();
    // 1. Lead-in frames
    for (let i = 0; i < leadInFrames; i++) {
      await snapFrame(i === 0 ? 0 : dt, false);
    }

    // 2. Full race + glowing shortest-path reveal
    let state = { done: false };
    while (!state.done && frameIdx < 1200) {
      state = await snapFrame(dt, true);
      if (frameIdx % 60 === 0) {
        console.log(`  captured ${frameIdx} frames (${(frameIdx / FPS).toFixed(1)}s sim)...`);
      }
    }

    // 3. Victory hold frames (goal caps hover gently, all 5 final times visible)
    for (let i = 0; i < holdFrames; i++) {
      await snapFrame(dt, false);
      if (frameIdx % 60 === 0) {
        console.log(`  captured ${frameIdx} frames (${(frameIdx / FPS).toFixed(1)}s sim)...`);
      }
    }

    const captureSec = ((Date.now() - tStart) / 1000).toFixed(1);
    console.log(`Captured ${frameIdx} lossless 1080p frames in ${captureSec}s. Encoding H.264 MP4...`);

    const enc = spawnSync('swift', [SWIFT_ENCODER, framesDir, OUT_MP4, String(FPS)], {
      encoding: 'utf-8',
      stdio: 'inherit',
    });
    if (enc.status !== 0) {
      throw new Error(`Swift MP4 encoder failed with exit code ${enc.status}`);
    }
  } finally {
    cdp?.close();
    chrome.kill('SIGTERM');
    server.close();
    await new Promise((r) => setTimeout(r, 300));
    try { fs.rmSync(tmpRoot, { recursive: true, force: true }); } catch {}
    // Clean any macOS AVAssetWriter safe-save sidecar left beside OUT_MP4
    try {
      const outDir = path.dirname(OUT_MP4);
      const base = path.basename(OUT_MP4) + '.sb-';
      for (const f of fs.readdirSync(outDir)) {
        if (f.startsWith(base)) fs.rmSync(path.join(outDir, f), { force: true });
      }
    } catch {}
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
