import { makeFrame, makeRoute } from './board.js';
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

// ==================== SCULPTURAL ANODIZED 3D HARDWARE BOARDS ====================
const ENGINE_ORDER = ['whizzler', 'rattle', 'blood', 'forge', 'cargo_llvm'];

const CHASSIS = {
  wallColor: 0x1c1d21,       // Sleek matte obsidian-black 3D walls so colored paths leap out
  wallCapColor: 0x36383f,    // Subtle satin-charcoal top lip catching raking studio light
  tileIdle: new THREE.Color(0x0a0a0d),
};

const ENGINE_STYLES = {
  whizzler: {
    key: 'whizzler',
    displayName: 'Rust - Whizzler',
    plinthLabel: 'RUST - WHIZZLER',
    accentCss: '#3b82f6',
    accentHex: 0x3b82f6,
    tileWaveHot: new THREE.Color(0x60a5fa),
    tileWaveMid: new THREE.Color(0x2563eb),
    tileWaveCool: new THREE.Color(0x163166),
  },
  rattle: {
    key: 'rattle',
    displayName: 'Rattle',
    plinthLabel: 'RATTLE',
    accentCss: '#10b981',
    accentHex: 0x10b981,
    tileWaveHot: new THREE.Color(0x34d399),
    tileWaveMid: new THREE.Color(0x10b981),
    tileWaveCool: new THREE.Color(0x0c4230),
  },
  blood: {
    key: 'blood',
    displayName: 'Blood',
    plinthLabel: 'BLOOD',
    accentCss: '#e11d48',
    accentHex: 0xe11d48,
    tileWaveHot: new THREE.Color(0xf43f5e),
    tileWaveMid: new THREE.Color(0xe11d48),
    tileWaveCool: new THREE.Color(0x5c1026),
  },
  forge: {
    key: 'forge',
    displayName: 'Rust - Forge',
    plinthLabel: 'RUST - FORGE',
    accentCss: '#f97316',
    accentHex: 0xf97316,
    tileWaveHot: new THREE.Color(0xfb923c),
    tileWaveMid: new THREE.Color(0xf97316),
    tileWaveCool: new THREE.Color(0x66290b),
  },
  cargo_llvm: {
    key: 'cargo_llvm',
    displayName: 'Rust - Cargo',
    plinthLabel: 'RUST - CARGO',
    accentCss: '#a855f7',
    accentHex: 0xa855f7,
    tileWaveHot: new THREE.Color(0xc084fc),
    tileWaveMid: new THREE.Color(0x9333ea),
    tileWaveCool: new THREE.Color(0x3f176b),
  },
};

const BASE_RACE_SECONDS = 6.8;
const PATH_REVEAL_SECONDS = 1.05;

// ==================== DOM REFS ====================
const els = {
  shell: document.getElementById('viewport-shell'),
  stage: document.getElementById('stage'),
  canvasHost: document.getElementById('canvas-host'),
  heroSubtitle: document.getElementById('hero-subtitle'),
  slowmoCaption: document.getElementById('slowmo-caption'),
  summaryResult: document.getElementById('summary-result'),
  footnote: document.getElementById('footnote'),
  btnPlay: document.getElementById('btn-play'),
  btnReplay: document.getElementById('btn-replay'),
  btnClean: document.getElementById('btn-clean'),
  btnRestoreDock: document.getElementById('btn-restore-dock'),
  cards: Object.fromEntries(
    ENGINE_ORDER.map((k) => [
      k,
      {
        card: document.getElementById(`card-${k}`),
        status: document.getElementById(`status-${k}`),
        timer: document.getElementById(`timer-${k}`),
        delta: document.getElementById(`delta-${k}`),
        progress: document.getElementById(`progress-${k}`),
        cells: document.getElementById(`cells-${k}`),
        rate: document.getElementById(`rate-${k}`),
      },
    ])
  ),
};

// ==================== STATE ====================
let raceData = null;
let currentPreset = null;
let currentAspect = '16:9';
let currentCamMode = 'cinematic';
let playbackSpeed = 1.0;

let isPlaying = false;
let simTimeUs = 0;
let slowMoFactor = 1000;
let wallClock = 0;
let finishCount = 0;
let winnerShown = false;

let scene, camera, renderer, controls;
let arenas = {};

const tmpMat = new THREE.Matrix4();
const tmpPos = new THREE.Vector3();
const tmpScale = new THREE.Vector3();
const tmpQuat = new THREE.Quaternion();
const tmpColor = new THREE.Color();

// ==================== ARCHITECTURAL 3D STUDIO SETUP ====================
function initThree() {
  scene = new THREE.Scene();
  scene.background = new THREE.Color(0x0d0d0f);


  const w = els.canvasHost.clientWidth || 1280;
  const h = els.canvasHost.clientHeight || 720;

  camera = new THREE.PerspectiveCamera(35, w / h, 0.1, 360);
  camera.position.set(0, 40, 56);

  renderer = new THREE.WebGLRenderer({
    antialias: true,
    powerPreference: 'high-performance',
    alpha: false,
  });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(w, h, false);
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.autoUpdate = false;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.18;
  els.canvasHost.appendChild(renderer.domElement);

  controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.06;
  controls.maxPolarAngle = Math.PI * 0.48;
  controls.minDistance = 16;
  controls.maxDistance = 165;
  controls.enabled = false;

  // Raking 3/4 sculptural studio lighting so every wall face, bevel, and plinth side pops in 3D
  const hemi = new THREE.HemisphereLight(0xf4f4f8, 0x141418, 0.85);
  scene.add(hemi);

  const keyLight = new THREE.DirectionalLight(0xffffff, 2.0);
  keyLight.position.set(30, 34, 28);
  keyLight.castShadow = true;
  keyLight.shadow.mapSize.set(2048, 2048);
  keyLight.shadow.camera.near = 8;
  keyLight.shadow.camera.far = 165;
  const d = 50;
  keyLight.shadow.camera.left = -d;
  keyLight.shadow.camera.right = d;
  keyLight.shadow.camera.top = d;
  keyLight.shadow.camera.bottom = -d;
  keyLight.shadow.bias = -0.00035;
  keyLight.shadow.normalBias = 0.018;
  scene.add(keyLight);

  // Crisp cool-white rim light from back-left to catch the outer machined edges of all 5 boards
  const rimLight = new THREE.DirectionalLight(0xe4e4ec, 1.05);
  rimLight.position.set(-32, 22, -30);
  scene.add(rimLight);

  // Subtle front-low fill so the front vertical faces of the thick 3D plinths read cleanly
  const frontFill = new THREE.DirectionalLight(0xa1a1aa, 0.45);
  frontFill.position.set(0, 8, 42);
  scene.add(frontFill);

  // Matte obsidian studio tabletop receiving real contact shadows under every board
  const floorGeo = new THREE.PlaneGeometry(360, 360);
  const floorMat = new THREE.MeshStandardMaterial({
    color: 0x0b0b0d,
    roughness: 0.9,
    metalness: 0.06,
  });
  const floor = new THREE.Mesh(floorGeo, floorMat);
  floor.rotation.x = -Math.PI / 2;
  floor.position.y = -0.96;
  floor.receiveShadow = true;
  scene.add(floor);

  const ro = new ResizeObserver(() => handleResize());
  const header = document.querySelector('.top-stack');
  const dock = document.querySelector('.bottom-bar');
  const fitStage = new ResizeObserver(() => {
    els.canvasHost.style.top = (header.offsetTop + header.offsetHeight + 4) + 'px';
    els.canvasHost.style.bottom = (els.stage.clientHeight - dock.offsetTop + 4) + 'px';
  });
  for (const element of [header, dock, els.stage]) fitStage.observe(element);
  ro.observe(els.canvasHost);
}

function handleResize() {
  if (!renderer || !camera) return;
  const w = Math.max(1, els.canvasHost.clientWidth);
  const h = Math.max(1, els.canvasHost.clientHeight);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  renderer.setSize(w, h, false);
  if (arenas.whizzler) {
    updateCamera(0, true);
    renderer.render(scene, camera);
  }
}

// ==================== SILKSCREEN MONO FLOOR LABEL ====================
function makePlinthLabelMesh(text, accentCss, boardWidth) {
  const canvas = document.createElement('canvas');
  canvas.width = 920;
  canvas.height = 124;
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  ctx.font = '700 62px "SF Mono", ui-monospace, Menlo, monospace';
  ctx.textBaseline = 'middle';
  const metrics = ctx.measureText(text);
  const sq = 22;
  const gap = 18;
  const totalW = sq + gap + metrics.width;
  const startX = (canvas.width - totalW) / 2;

  ctx.fillStyle = accentCss;
  ctx.beginPath();
  ctx.roundRect(startX, canvas.height / 2 - sq / 2, sq, sq, 5);
  ctx.fill();

  ctx.fillStyle = '#f4f4f5';
  ctx.fillText(text, startX + sq + gap, canvas.height / 2 + 2);

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 4;
  const mat = new THREE.MeshBasicMaterial({
    map: tex,
    transparent: true,
    depthWrite: false,
  });
  const plateW = Math.min(boardWidth * 1.04, 13.6);
  const plateH = plateW * (canvas.height / canvas.width);
  const mesh = new THREE.Mesh(new THREE.PlaneGeometry(plateW, plateH), mat);
  mesh.rotation.x = -Math.PI / 2;
  return { mesh, tex };
}

// ==================== SOLID 3D MACHINED HARDWARE MAZE BOARD ====================
function disposeArena(arena) {
  if (!arena) return;
  scene.remove(arena.group);
  if (arena.labelTex) arena.labelTex.dispose();
  arena.group.traverse((obj) => {
    if (obj.geometry) obj.geometry.dispose();
    if (obj.material) {
      if (Array.isArray(obj.material)) obj.material.forEach((m) => m.dispose());
      else obj.material.dispose();
    }
  });
}

function cellWorldPos(cellIdx, width, height, cellSize) {
  const r = Math.floor(cellIdx / width);
  const c = cellIdx % width;
  const x = (c - (width - 1) / 2) * cellSize;
  const z = (r - (height - 1) / 2) * cellSize;
  return { x, z };
}

function buildArena(engineKey, preset) {
  const style = ENGINE_STYLES[engineKey];
  const group = new THREE.Group();

  const width = preset.width;
  const height = preset.height;
  const count = preset.count;
  const boardSpan = 12.2;
  const cellSize = boardSpan / width;
  const wallThick = cellSize * .205;
  const wallHeight = .08 + cellSize * .68;
  const slabOuter = 13.74;
  const {trim, spill} = makeFrame(group, style);

  const { mesh: labelMesh, tex: labelTex } = makePlinthLabelMesh(
    style.plinthLabel,
    style.accentCss,
    slabOuter
  );
  labelMesh.position.set(0, -0.92, slabOuter / 2 + 1.05);
  group.add(labelMesh);

  // 6. Instanced tactile floor tiles
  const tileGeo = new THREE.BoxGeometry(cellSize * 0.97, 0.1, cellSize * 0.97);
  const tileMat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    roughness: 0.45,
    metalness: 0.08,
  });
  const tileMesh = new THREE.InstancedMesh(tileGeo, tileMat, count);
  tileMesh.receiveShadow = true;

  for (let i = 0; i < count; i++) {
    const { x, z } = cellWorldPos(i, width, height, cellSize);
    tmpPos.set(x, 0.03, z);
    tmpScale.set(1, 1, 1);
    tmpMat.compose(tmpPos, tmpQuat, tmpScale);
    tileMesh.setMatrixAt(i, tmpMat);
    tileMesh.setColorAt(i, CHASSIS.tileIdle);
  }
  tileMesh.instanceMatrix.needsUpdate = true;
  tileMesh.instanceColor.needsUpdate = true;
  group.add(tileMesh);

  // 7. Tall sculpted 3D graphite maze walls + crisp satin top edge
  const wallSegments = [];
  const masks = preset.open_masks;
  for (let r = 0; r < height; r++) {
    for (let c = 0; c < width; c++) {
      const idx = r * width + c;
      const mask = masks[idx];
      const { x, z } = cellWorldPos(idx, width, height, cellSize);
      if (r === 0 || (mask & 1) === 0) {
        wallSegments.push({ x, z: z - cellSize / 2, lenX: cellSize + wallThick, lenZ: wallThick });
      }
      if (c === 0 || (mask & 8) === 0) {
        wallSegments.push({ x: x - cellSize / 2, z, lenX: wallThick, lenZ: cellSize + wallThick });
      }
      if (r === height - 1) {
        wallSegments.push({ x, z: z + cellSize / 2, lenX: cellSize + wallThick, lenZ: wallThick });
      }
      if (c === width - 1) {
        wallSegments.push({ x: x + cellSize / 2, z, lenX: wallThick, lenZ: cellSize + wallThick });
      }
    }
  }

  const unitBox = new THREE.BoxGeometry(1, 1, 1);
  const wallMat = new THREE.MeshStandardMaterial({
    color: CHASSIS.wallColor,
    roughness: 0.44,
    metalness: 0.22,
  });
  const wallMesh = new THREE.InstancedMesh(unitBox, wallMat, wallSegments.length);
  wallMesh.castShadow = true;
  wallMesh.receiveShadow = true;

  const capMat = new THREE.MeshStandardMaterial({
    color: CHASSIS.wallCapColor,
    roughness: 0.32,
    metalness: 0.24,
  });
  const capMesh = new THREE.InstancedMesh(unitBox, capMat, wallSegments.length);

  for (let i = 0; i < wallSegments.length; i++) {
    const seg = wallSegments[i];
    tmpPos.set(seg.x, wallHeight / 2, seg.z);
    tmpScale.set(seg.lenX, wallHeight, seg.lenZ);
    tmpMat.compose(tmpPos, tmpQuat, tmpScale);
    wallMesh.setMatrixAt(i, tmpMat);

    tmpPos.set(seg.x, wallHeight + 0.018, seg.z);
    tmpScale.set(seg.lenX * 0.98, 0.032, seg.lenZ * 0.98);
    tmpMat.compose(tmpPos, tmpQuat, tmpScale);
    capMesh.setMatrixAt(i, tmpMat);
  }
  wallMesh.instanceMatrix.needsUpdate = true;
  capMesh.instanceMatrix.needsUpdate = true;
  group.add(wallMesh);
  group.add(capMesh);

  // 8. Machined Start & Goal pins rising cleanly above wall height
  const startPos = cellWorldPos(preset.start, width, height, cellSize);
  const pinR = cellSize * .28;
  const startPin = new THREE.Mesh(
    new THREE.CylinderGeometry(pinR, pinR, wallHeight * 1.15, 20),
    new THREE.MeshStandardMaterial({ color: 0xe4e4e7, roughness: 0.28, metalness: 0.55 })
  );
  startPin.position.set(startPos.x, wallHeight * 0.575, startPos.z);
  startPin.castShadow = true;
  group.add(startPin);

  const goalPos = cellWorldPos(preset.goal, width, height, cellSize);
  const goalGroup = new THREE.Group();
  goalGroup.position.set(goalPos.x, 0, goalPos.z);

  const goalPin = new THREE.Mesh(
    new THREE.CylinderGeometry(pinR * 0.72, pinR * 0.85, wallHeight + 0.38, 20),
    new THREE.MeshStandardMaterial({ color: 0x52525b, roughness: 0.32, metalness: 0.6 })
  );
  goalPin.position.y = (wallHeight + 0.38) / 2;
  goalPin.castShadow = true;
  goalGroup.add(goalPin);

  const goalCap = new THREE.Mesh(
    new THREE.SphereGeometry(pinR * 0.98, 20, 20),
    new THREE.MeshStandardMaterial({
      color: style.accentHex,
      emissive: style.accentHex,
      emissiveIntensity: 0.75,
      roughness: 0.22,
    })
  );
  goalCap.position.y = wallHeight + 0.44;
  goalGroup.add(goalCap);

  const shockRing = new THREE.Mesh(
    new THREE.RingGeometry(0.23, 0.27, 48),
    new THREE.MeshBasicMaterial({
      color: style.accentHex,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0,
    })
  );
  shockRing.rotation.x = -Math.PI / 2;
  shockRing.position.y = wallHeight + 0.12;
  goalGroup.add(shockRing);

  group.add(goalGroup);

  // 9. Saturated 3D shortest-path conduit in each engine's own signature hue
  const pathCoords = preset.path.map(idx => cellWorldPos(idx, width, height, cellSize));
  const reveal = makeRoute(group, pathCoords, wallHeight + .012, cellSize, style);

  scene.add(group);

  return {
    key: engineKey,
    style,
    group,
    labelTex,
    width,
    height,
    count,
    cellSize,
    wallHeight,
    reveal,
    tileMesh,
    trim,
    spill,
    goalCap,
    shockRing,
    visitTime: new Float32Array(count).fill(-1),
    lastStepShown: 0,
    finished: false,
    finishClock: -1,
    finishRank: 0,
  };
}

// 3-over-2 Olympic layout for 16:9; 2-2-1 centered vertical stack for 9:16
function positionArenasForAspect() {
  if (!arenas.whizzler) return;
  const slots =
    currentAspect === '16:9'
      ? {
          whizzler: [-15.4, -8.8],
          rattle: [0.0, -8.8],
          blood: [15.4, -8.8],
          forge: [-7.7, 9.0],
          cargo_llvm: [7.7, 9.0],
        }
      : {
          whizzler: [-7.6, -15.8],
          rattle: [7.6, -15.8],
          blood: [-7.6, 0.4],
          forge: [7.6, 0.4],
          cargo_llvm: [0.0, 16.6],
        };

  for (const key of ENGINE_ORDER) {
    const [x, z] = slots[key];
    arenas[key].group.position.set(x, 0, z);
  }
  renderer.shadowMap.needsUpdate = true;

}

// ==================== PRESET & RACE LIFECYCLE ====================
function formatRate(n) {
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(2)}M/s`;
  if (n >= 10_000) return `${Math.round(n / 1000)}k/s`;
  return `${(n / 1000).toFixed(1)}k/s`;
}

function updateCardMeta(key, visited) {
  const stats = currentPreset.results[key];
  els.cards[key].cells.textContent = `${visited}/${currentPreset.visited_count}`;
  els.cards[key].rate.textContent = formatRate(stats.solves_per_sec);
}

function loadPreset(presetId, autoPlay = true) {
  const preset = raceData.presets.find((p) => p.id === presetId) || raceData.presets[0];
  currentPreset = preset;

  document.querySelectorAll('[data-preset]').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.preset === preset.id);
  });

  for (const key of ENGINE_ORDER) {
    disposeArena(arenas[key]);
  }
  arenas = {};
  for (const key of ENGINE_ORDER) {
    arenas[key] = buildArena(key, preset);
  }
  positionArenasForAspect();

  const allUs = ENGINE_ORDER.map((k) => preset.results[k].per_solve_us);
  const maxUs = Math.max(...allUs);
  slowMoFactor = Math.round((BASE_RACE_SECONDS * 1e6) / maxUs);

  els.heroSubtitle.textContent =
    `${preset.width}×${preset.height} (${preset.count.toLocaleString()} CELLS) · LINUX X86-64 CORE 0 · 5/5 SHA-256 PARITY`;
  els.slowmoCaption.textContent =
    `RUNTIME PER SOLVE · OPTIMIZED BUILDS · ${Math.round(slowMoFactor / 1000).toLocaleString()}K× SLOW-MO`;
  els.slowmoCaption.title =
    `Final times in µs use the median of ${raceData.methodology.measured_runs} runs divided by ${preset.repeats.toLocaleString()} solves per run. ` +
    'Rust and Blood use release builds. Rattle uses -O3. Compilation time is excluded.';

  els.footnote.textContent =
    `MEDIAN OF ${raceData.methodology.measured_runs} INTERLEAVED RUNS (${preset.repeats.toLocaleString()}×) · ` +
    `${preset.path_length}-CELL OPTIMAL BFS · SHA-256 ${preset.trace_sha256.slice(0, 10).toUpperCase()}`;

  resetRace(autoPlay);
}

function resetRace(autoPlay = true) {
  simTimeUs = 0;
  finishCount = 0;
  winnerShown = false;
  els.summaryResult.classList.remove('visible');
  els.summaryResult.textContent = '';

  for (const key of ENGINE_ORDER) {
    const arena = arenas[key];
    const ui = els.cards[key];
    if (!arena) continue;

    arena.visitTime.fill(-1);
    arena.lastStepShown = 0;
    arena.finished = false;
    arena.finishClock = -1;
    arena.finishRank = 0;
    arena.reveal(0);
    arena.trim.color.setHex(arena.style.accentHex).multiplyScalar(.42);
    arena.spill.uniforms.power.value = .085;
    arena.shockRing.material.opacity = 0;

    for (let i = 0; i < arena.count; i++) {
      const { x, z } = cellWorldPos(i, arena.width, arena.height, arena.cellSize);
      tmpPos.set(x, 0.03, z);
      tmpScale.set(1, 1, 1);
      tmpMat.compose(tmpPos, tmpQuat, tmpScale);
      arena.tileMesh.setMatrixAt(i, tmpMat);
      arena.tileMesh.setColorAt(i, CHASSIS.tileIdle);
    }
    arena.tileMesh.instanceMatrix.needsUpdate = true;
    arena.tileMesh.instanceColor.needsUpdate = true;

    ui.card.classList.remove('is-winner');
    ui.status.textContent = autoPlay ? 'RACING' : 'READY';
    ui.timer.textContent = '0.000';
    ui.delta.className = 'col-delta';
    ui.delta.textContent = '';
    ui.progress.style.width = '0%';
    updateCardMeta(key, 0);
  }

  setPlaying(autoPlay);
}

function setPlaying(val) {
  isPlaying = val;
  els.btnPlay.textContent = isPlaying ? 'Pause' : 'Play';
  els.btnPlay.classList.toggle('active', isPlaying);
  for (const key of ENGINE_ORDER) {
    const arena = arenas[key];
    const ui = els.cards[key];
    if (arena && !arena.finished) {
      ui.status.textContent = isPlaying ? 'RACING' : 'PAUSED';
    }
  }
}

// ==================== PER-FRAME SIMULATION ====================
function updateArena(arena) {
  const stats = currentPreset.results[arena.key];
  const targetUs = stats.per_solve_us;
  const trace = currentPreset.trace;
  const totalSteps = trace.length;
  const ui = els.cards[arena.key];

  const frac = Math.min(1, simTimeUs / targetUs);
  const desiredSteps = Math.min(totalSteps, Math.floor(frac * totalSteps));

  if (desiredSteps > arena.lastStepShown) {
    for (let s = arena.lastStepShown; s < desiredSteps; s++) {
      const cellIdx = trace[s][0];
      if (arena.visitTime[cellIdx] < 0) {
        arena.visitTime[cellIdx] = wallClock;
      }
    }
    arena.lastStepShown = desiredSteps;
  }

  let dirtyMatrix = false;
  let dirtyColor = false;
  for (let i = 0; i < arena.count; i++) {
    const vt = arena.visitTime[i];
    if (vt < 0) continue;
    const age = wallClock - vt;
    if (age <= 0.85) {
      const pop = age < 0.14
        ? Math.sin((age / 0.14) * Math.PI * 0.5)
        : Math.max(0, 1 - (age - 0.14) / 0.48);
      const yLift = 0.03 + pop * arena.cellSize * .32;
      const scaleY = 1 + pop * 1.1;
      const { x, z } = cellWorldPos(i, arena.width, arena.height, arena.cellSize);
      tmpPos.set(x, yLift, z);
      tmpScale.set(1, scaleY, 1);
      tmpMat.compose(tmpPos, tmpQuat, tmpScale);
      arena.tileMesh.setMatrixAt(i, tmpMat);
      dirtyMatrix = true;

      if (age < 0.14) {
        tmpColor.copy(arena.style.tileWaveHot).lerp(arena.style.tileWaveMid, age / 0.14);
      } else {
        const t = Math.min(1, (age - 0.14) / 0.65);
        tmpColor.copy(arena.style.tileWaveMid).lerp(arena.style.tileWaveCool, t);
      }
      arena.tileMesh.setColorAt(i, tmpColor);
      dirtyColor = true;
    }
  }
  if (dirtyMatrix) arena.tileMesh.instanceMatrix.needsUpdate = true;
  if (dirtyColor) arena.tileMesh.instanceColor.needsUpdate = true;

  if (!arena.finished && frac >= 1) {
    arena.finished = true;
    arena.finishClock = wallClock;
    finishCount += 1;
    const rank = currentPreset.ranking.indexOf(arena.key) + 1 || finishCount;
    arena.finishRank = rank;

    const bestUs = currentPreset.results[currentPreset.winner].per_solve_us;
    const diffUs = Math.max(0, targetUs - bestUs);

    ui.status.textContent = `#${rank}`;

    arena.trim.color.setHex(arena.style.accentHex);

    if (rank === 1) {
      ui.card.classList.add('is-winner');
      ui.delta.textContent = `${currentPreset.speedup_vs_llvm.toFixed(2)}× vs Cargo`;
      ui.delta.className = 'col-delta lead visible';
      showSummaryResult();
    } else {
      ui.delta.textContent = `+${diffUs.toFixed(2)} µs`;
      ui.delta.className = 'col-delta visible';
    }
  }

  const shownUs = arena.finished ? targetUs : Math.min(targetUs, simTimeUs);
  ui.timer.textContent = shownUs.toFixed(3);
  ui.progress.style.width = `${(frac * 100).toFixed(1)}%`;
  updateCardMeta(arena.key, arena.lastStepShown);

  arena.goalCap.position.y = arena.wallHeight + 0.44 + Math.sin(wallClock * 2.2) * 0.035;

  if (arena.finished) {
    const sinceFinish = wallClock - arena.finishClock;

    if (sinceFinish < 0.9) {
      const p = sinceFinish / 0.9;
      const ease = 1 - Math.pow(1 - p, 3);
      const s = 1 + ease * 4;
      arena.shockRing.scale.set(s, s, 1);
      arena.shockRing.material.opacity = (1 - p) * 0.6;
    } else {
      arena.shockRing.material.opacity = 0;
    }

    if (sinceFinish <= PATH_REVEAL_SECONDS + .06) {
      const progress = Math.min(1, sinceFinish / PATH_REVEAL_SECONDS);
      arena.reveal(progress);
      arena.spill.uniforms.power.value = .23 + .25 * (1 - progress) ** 2;
    }
  }
}

function showSummaryResult() {
  if (winnerShown) return;
  winnerShown = true;
  const winKey = currentPreset.winner;
  const winName = ENGINE_STYLES[winKey].displayName.toUpperCase();
  const winUs = currentPreset.results[winKey].per_solve_us;

  els.summaryResult.textContent =
    `#1 ${winName} · ${winUs.toFixed(3)} µs · ${currentPreset.speedup_vs_llvm.toFixed(2)}× FASTER THAN RUST - CARGO`;
  els.summaryResult.classList.add('visible');
}

// Fit the projected corners, including labels, inside the unobstructed canvas.
function getCameraPose() {
  const portrait = currentAspect === '9:16';
  const top = currentCamMode === 'top';
  const pitch = THREE.MathUtils.degToRad(top ? 89.95 : portrait ? 55 : THREE.MathUtils.clamp(68 - 14 * camera.aspect, 39, 55));
  const azimuth = top ? 0 : .045 * Math.sin(wallClock * .16);
  const direction = new THREE.Vector3(Math.sin(azimuth) * Math.cos(pitch),
    Math.sin(pitch), Math.cos(azimuth) * Math.cos(pitch));
  const right = new THREE.Vector3().crossVectors(camera.up, direction).normalize();
  const up = new THREE.Vector3().crossVectors(direction, right);
  const lookAt = new THREE.Vector3(0, 0, portrait ? 2.4 : 2.6);
  const slope = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
  let distance = 1;
  const point = new THREE.Vector3();
  for (const {group} of Object.values(arenas)) {
    for (const x of [-6.9, 6.9]) {
      for (const [y,z] of [[.85,-6.9],[-.96,6.9],[-.92,8.65]]) {
        point.set(x,y,z).add(group.position).sub(lookAt);
        const projected = Math.max(Math.abs(point.dot(right)) / camera.aspect, Math.abs(point.dot(up)));
        distance = Math.max(distance, point.dot(direction) + projected / slope);
      }
    }
  }
  const pad = els.stage.classList.contains('record-mode') ? 1.15 : 1.07;
  const targetPos = direction.multiplyScalar(distance * pad).add(lookAt);
  return {targetPos, lookAt};
}

function updateCamera(dt, snap = false) {
  if (currentCamMode === 'orbit') {
    controls.enabled = true;
    controls.update();
    return;
  }

  controls.enabled = false;
  const { targetPos, lookAt } = getCameraPose();
  if (snap) {
    camera.position.copy(targetPos);
  } else {
    const lerpAlpha = 1 - Math.exp(-3.0 * dt);
    camera.position.lerp(targetPos, lerpAlpha);
  }
  camera.lookAt(lookAt);
}

let prevTime = performance.now();
function animate(now) {
  requestAnimationFrame(animate);
  const dt = Math.min(0.05, (now - prevTime) / 1000);
  prevTime = now;
  if (isPlaying) wallClock += dt;

  if (currentPreset && arenas.whizzler) {
    if (isPlaying) {
      const allUs = ENGINE_ORDER.map((k) => currentPreset.results[k].per_solve_us);
      const maxUs = Math.max(...allUs);
      const usPerSecond = maxUs / BASE_RACE_SECONDS;
      simTimeUs += dt * usPerSecond * playbackSpeed;

      const allFinished = ENGINE_ORDER.every((k) => arenas[k].finished);
      if (allFinished) {
        const lastFinish = Math.max(...ENGINE_ORDER.map((k) => arenas[k].finishClock));
        if (wallClock - lastFinish > PATH_REVEAL_SECONDS + 0.35) {
          isPlaying = false;
          els.btnPlay.textContent = 'Play';
          els.btnPlay.classList.remove('active');
        }
      }
    }

    for (const key of ENGINE_ORDER) {
      updateArena(arenas[key]);
    }
  }

  updateCamera(dt);
  renderer.render(scene, camera);
}

// ==================== CONTROLS & SHORTCUTS ====================
function setAspect(aspect) {
  currentAspect = aspect;
  els.shell.dataset.aspect = aspect;
  els.stage.dataset.aspect = aspect;
  document.querySelectorAll('button[data-aspect]').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.aspect === aspect);
  });
  positionArenasForAspect();
  handleResize();
  updateCamera(0, true);
  setTimeout(() => { handleResize(); updateCamera(0, true); }, 340);
}

function setCamMode(mode) {
  currentCamMode = mode;
  document.querySelectorAll('[data-cam]').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.cam === mode);
  });
  if (mode === 'orbit') {
    controls.target.set(0, 0, 2.6);
    controls.update();
  }
}

function setSpeed(spd) {
  playbackSpeed = spd;
  document.querySelectorAll('[data-speed]').forEach((btn) => {
    btn.classList.toggle('active', Number(btn.dataset.speed) === spd);
  });
}

function toggleCleanMode() {
  els.stage.classList.toggle('clean-mode');
}

function bindEvents() {
  els.btnPlay.addEventListener('click', () => {
    if (ENGINE_ORDER.every((k) => arenas[k]?.finished)) {
      resetRace(true);
    } else {
      setPlaying(!isPlaying);
    }
  });

  els.btnReplay.addEventListener('click', () => resetRace(true));
  els.btnClean.addEventListener('click', toggleCleanMode);
  els.btnRestoreDock.addEventListener('click', toggleCleanMode);

  document.querySelectorAll('[data-preset]').forEach((btn) => {
    btn.addEventListener('click', () => loadPreset(btn.dataset.preset, true));
  });

  document.querySelectorAll('button[data-aspect]').forEach((btn) => {
    btn.addEventListener('click', () => setAspect(btn.dataset.aspect));
  });

  document.querySelectorAll('[data-cam]').forEach((btn) => {
    btn.addEventListener('click', () => setCamMode(btn.dataset.cam));
  });

  document.querySelectorAll('[data-speed]').forEach((btn) => {
    btn.addEventListener('click', () => setSpeed(Number(btn.dataset.speed)));
  });

  window.addEventListener('keydown', (e) => {
    if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') return;
    if (e.code === 'Space') {
      e.preventDefault();
      els.btnPlay.click();
    } else if (e.key === 'r' || e.key === 'R') {
      resetRace(true);
    } else if (e.key === 'h' || e.key === 'H') {
      toggleCleanMode();
    } else if (e.key === '1') {
      loadPreset('21x21', true);
    } else if (e.key === '2') {
      loadPreset('31x31', true);
    } else if (e.key === '3') {
      loadPreset('51x51', true);
    }
  });
}

// ==================== BOOT ====================
async function main() {
  initThree();
  bindEvents();

  const res = await fetch('./data/race_data.json');
  if (!res.ok) throw new Error(`Failed to load race_data.json (${res.status})`);
  raceData = await res.json();

  const wzVerEl = document.getElementById('ver-whizzler');
  const wzVerMatch = raceData.environment?.whizzler?.match(/\bv\d+\.\d+\.\d+\b/);
  if (wzVerEl && wzVerMatch) {
    wzVerEl.textContent = wzVerMatch[0];
  }

  const params = new URLSearchParams(window.location.search);
  const recordMode = params.get('record') === '1';
  const initAspect = params.get('aspect') === '9:16' ? '9:16' : '16:9';
  const initPreset = params.get('preset') || raceData.default_preset || '31x31';
  if (params.get('clean') === '1') {
    els.stage.classList.add('clean-mode');
  }
  if (recordMode) {
    els.stage.classList.add('record-mode');
    renderer.setPixelRatio(1);
  }

  els.stage.style.transition = 'none';
  setAspect(initAspect);
  loadPreset(initPreset, true);
  if (params.get('camera') === 'top') setCamMode('top');
  updateCamera(0, true);
  if (params.get('camera') === 'orbit') setCamMode('orbit');
  handleResize();

  if (recordMode) {
    window.__renderRecordFrame = (dt, advanceSim = true) => {
      if (dt > 0) wallClock += dt;
      if (currentPreset && arenas.whizzler) {
        if (advanceSim && isPlaying) {
          const allUs = ENGINE_ORDER.map((k) => currentPreset.results[k].per_solve_us);
          const maxUs = Math.max(...allUs);
          const usPerSecond = maxUs / BASE_RACE_SECONDS;
          simTimeUs += dt * usPerSecond * playbackSpeed;
        }
        for (const key of ENGINE_ORDER) {
          updateArena(arenas[key]);
        }
        const allFinished = ENGINE_ORDER.every((k) => arenas[k].finished);
        const lastFinish = allFinished
          ? Math.max(...ENGINE_ORDER.map((k) => arenas[k].finishClock))
          : null;
        const done = allFinished && wallClock - lastFinish > PATH_REVEAL_SECONDS + 0.35;
        if (done) isPlaying = false;
        updateCamera(dt, true);
        renderer.render(scene, camera);
        return { allFinished, done, wallClock, simTimeUs };
      }
      renderer.render(scene, camera);
      return { allFinished: false, done: false, wallClock, simTimeUs };
    };
    window.__renderRecordFrame(0, false);
    window.__recordReady = true;
    return;
  }

  requestAnimationFrame(() => {
    els.stage.style.transition = '';
    requestAnimationFrame(animate);
  });
}

main().catch((err) => {
  console.error(err);
  els.slowmoCaption.textContent = `ERROR: ${err.message}`;
});
