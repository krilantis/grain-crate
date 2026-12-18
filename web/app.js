// Grain Crate — Main Application (UI, 2D Sample Map, 3 Circles, Web Audio Graph, AI Brain)

const CIRCLE_COLORS = [
  { stroke: "#38bdf8", fill: "rgba(56, 189, 248, 0.16)", label: "C1" },
  { stroke: "#f59e0b", fill: "rgba(245, 158, 11, 0.16)", label: "C2" },
  { stroke: "#e879f9", fill: "rgba(232, 121, 249, 0.16)", label: "C3" },
];

const PC_KEYS = [
  { code: "KeyA", semi: 0, hint: "A" },
  { code: "KeyW", semi: 1, hint: "W" },
  { code: "KeyS", semi: 2, hint: "S" },
  { code: "KeyE", semi: 3, hint: "E" },
  { code: "KeyD", semi: 4, hint: "D" },
  { code: "KeyF", semi: 5, hint: "F" },
  { code: "KeyT", semi: 6, hint: "T" },
  { code: "KeyG", semi: 7, hint: "G" },
  { code: "KeyY", semi: 8, hint: "Y" },
  { code: "KeyH", semi: 9, hint: "H" },
  { code: "KeyU", semi: 10, hint: "U" },
  { code: "KeyJ", semi: 11, hint: "J" },
  { code: "KeyK", semi: 12, hint: "K" },
  { code: "KeyO", semi: 13, hint: "O" },
  { code: "KeyL", semi: 14, hint: "L" },
  { code: "KeyP", semi: 15, hint: "P" },
  { code: "Semicolon", semi: 16, hint: ";" },
  { code: "Quote", semi: 17, hint: "'" },
];

const NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];

const state = {
  manifest: null,
  gridLookup: new Map(),
  sampleById: new Map(),
  circles: [
    { id: 0, enabled: true, x: 0.35, y: 0.50, radius: 0.16 },
    { id: 1, enabled: false, x: 0.68, y: 0.36, radius: 0.14 },
    { id: 2, enabled: false, x: 0.55, y: 0.72, radius: 0.13 },
  ],
  selectedCircle: 0,
  breathe: false,
  breathePhase: 0,
  poolIds: [],
  grain: {
    mode: "blend",
    size_ms: 140,
    density: 22,
    jitter: 0.35,
    spread: 0.70,
    attack_ms: 120,
    release_ms: 700,
  },
  fx: {
    reverb: 0.38,
    delay_mix: 0.22,
    delay_time: 0.36,
    delay_feedback: 0.36,
    volume: 0.80,
  },
  progression: {
    bpm: 82,
    beats_per_chord: 4,
    chords: [
      { name: "Dm9", notes: [50, 53, 57, 60, 64] },
      { name: "Bbmaj7", notes: [46, 50, 53, 57, 62] },
      { name: "Gm7", notes: [43, 50, 53, 55, 62] },
      { name: "A7sus4", notes: [45, 50, 52, 55, 64] },
    ],
  },
  baseOctave: 4,
  hold: false,
  activeNotes: new Set(),
  heldNotes: new Set(),
  glowMap: new Map(),
  progPlaying: false,
  progTimer: null,
  progStep: 0,
  prevSnapshot: null,
};

const audio = {
  ctx: null,
  worklet: null,
  ready: false,
  initPromise: null,
  loadedSamples: new Set(),
  loadingSamples: new Set(),
  reverbGain: null,
  delayNode: null,
  delayFeedback: null,
  delayWet: null,
  masterGain: null,
};

function createImpulseResponse(ctx, duration = 2.4, decay = 2.6) {
  const rate = ctx.sampleRate;
  const len = Math.floor(rate * duration);
  const buf = ctx.createBuffer(2, len, rate);
  for (let ch = 0; ch < 2; ch++) {
    const data = buf.getChannelData(ch);
    for (let i = 0; i < len; i++) {
      const env = Math.pow(1 - i / len, decay);
      data[i] = (Math.random() * 2 - 1) * env * 0.55;
    }
  }
  return buf;
}

async function ensureAudio() {
  if (audio.ready) {
    if (audio.ctx.state === "suspended") await audio.ctx.resume();
    return true;
  }
  if (audio.initPromise) return audio.initPromise;

  audio.initPromise = (async () => {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    const ctx = new AudioCtx();
    audio.ctx = ctx;

    await ctx.audioWorklet.addModule("grain-worklet.js");
    const worklet = new AudioWorkletNode(ctx, "grain-crate-processor", {
      numberOfInputs: 0,
      numberOfOutputs: 1,
      outputChannelCount: [2],
    });

    const dryGain = ctx.createGain();
    dryGain.gain.value = 0.85;

    const delayNode = ctx.createDelay(1.5);
    delayNode.delayTime.value = state.fx.delay_time;
    const delayFilter = ctx.createBiquadFilter();
    delayFilter.type = "lowpass";
    delayFilter.frequency.value = 3200;
    const delayFeedback = ctx.createGain();
    delayFeedback.gain.value = state.fx.delay_feedback;
    const delayWet = ctx.createGain();
    delayWet.gain.value = state.fx.delay_mix;

    worklet.connect(delayNode);
    delayNode.connect(delayFilter);
    delayFilter.connect(delayFeedback);
    delayFeedback.connect(delayNode);
    delayFilter.connect(delayWet);

    const convolver = ctx.createConvolver();
    convolver.buffer = createImpulseResponse(ctx, 2.5, 2.8);
    const reverbGain = ctx.createGain();
    reverbGain.gain.value = state.fx.reverb;
    worklet.connect(convolver);
    convolver.connect(reverbGain);

    const comp = ctx.createDynamicsCompressor();
    comp.threshold.value = -10;
    comp.knee.value = 12;
    comp.ratio.value = 4;

    const masterGain = ctx.createGain();
    masterGain.gain.value = state.fx.volume;

    worklet.connect(dryGain);
    dryGain.connect(comp);
    delayWet.connect(comp);
    reverbGain.connect(comp);
    comp.connect(masterGain);
    masterGain.connect(ctx.destination);

    worklet.port.onmessage = (e) => {
      if (e.data && e.data.type === "activeGrains") {
        for (const id of e.data.ids) {
          state.glowMap.set(id, 1.0);
        }
      }
    };

    audio.worklet = worklet;
    audio.reverbGain = reverbGain;
    audio.delayNode = delayNode;
    audio.delayFeedback = delayFeedback;
    audio.delayWet = delayWet;
    audio.masterGain = masterGain;
    audio.ready = true;

    if (ctx.state === "suspended") await ctx.resume();
    syncWorkletParams();
    syncPoolToWorklet();
    preloadPoolSamples();
    return true;
  })();

  return audio.initPromise;
}

function syncWorkletParams() {
  if (!audio.ready) return;
  audio.worklet.port.postMessage({
    type: "params",
    params: {
      grainSizeMs: state.grain.size_ms,
      density: state.grain.density,
      jitter: state.grain.jitter,
      spread: state.grain.spread,
      attackMs: state.grain.attack_ms,
      releaseMs: state.grain.release_ms,
      mode: state.grain.mode,
    },
  });
}

function syncFxParams() {
  if (!audio.ready) return;
  const now = audio.ctx.currentTime;
  audio.reverbGain.gain.setTargetAtTime(state.fx.reverb, now, 0.03);
  audio.delayWet.gain.setTargetAtTime(state.fx.delay_mix, now, 0.03);
  audio.delayNode.delayTime.setTargetAtTime(state.fx.delay_time, now, 0.04);
  audio.delayFeedback.gain.setTargetAtTime(state.fx.delay_feedback, now, 0.03);
  audio.masterGain.gain.setTargetAtTime(state.fx.volume, now, 0.02);
}

async function loadSample(sample) {
  if (!sample || audio.loadedSamples.has(sample.id) || audio.loadingSamples.has(sample.id)) return;
  audio.loadingSamples.add(sample.id);
  try {
    const resp = await fetch(sample.file);
    if (!resp.ok) return;
    const arr = await resp.arrayBuffer();
    const buf = await audio.ctx.decodeAudioData(arr);
    const pcm = buf.getChannelData(0);
    const copy = new Float32Array(pcm.length);
    copy.set(pcm);
    audio.worklet.port.postMessage(
      { type: "sample", id: sample.id, pcm: copy, sampleRate: buf.sampleRate, f0: sample.f0 },
      [copy.buffer]
    );
    audio.loadedSamples.add(sample.id);
  } catch (err) {
    console.warn("Sample load failed:", sample.id, err);
  } finally {
    audio.loadingSamples.delete(sample.id);
  }
}

function preloadPoolSamples() {
  if (!audio.ready) return;
  const toLoad = state.poolIds.filter((id) => !audio.loadedSamples.has(id) && !audio.loadingSamples.has(id));
  const batch = toLoad.slice(0, 32);
  for (const id of batch) {
    loadSample(state.sampleById.get(id));
  }
}

function getEffectiveRadius(circle) {
  if (!state.breathe) return circle.radius;
  const mod = 1.0 + 0.24 * Math.sin(state.breathePhase + circle.id * 1.7);
  return Math.max(0.05, Math.min(0.40, circle.radius * mod));
}

function recomputePool() {
  if (!state.manifest) return;
  const cols = state.manifest.grid_cols;
  const rows = state.manifest.grid_rows;
  const ids = [];
  for (const s of state.manifest.samples) {
    const nx = (s.gx + 0.5) / cols;
    const ny = (s.gy + 0.5) / rows;
    for (const c of state.circles) {
      if (!c.enabled) continue;
      const r = getEffectiveRadius(c);
      const dx = nx - c.x;
      const dy = ny - c.y;
      if (dx * dx + dy * dy <= r * r) {
        ids.push(s.id);
        break;
      }
    }
  }
  state.poolIds = ids;
  updateStatsPill();
  syncPoolToWorklet();
  preloadPoolSamples();
}

function syncPoolToWorklet() {
  if (!audio.ready) return;
  audio.worklet.port.postMessage({ type: "pool", ids: state.poolIds });
}

function updateStatsPill() {
  const el = document.getElementById("stats-pill");
  if (!state.manifest) return;
  el.textContent = state.manifest.samples.length + " sounds · pool " + state.poolIds.length;
}

async function noteOn(midi, velocity = 0.85) {
  await ensureAudio();
  if (!state.poolIds.length) {
    if (state.manifest && state.manifest.samples.length) {
      const s0 = state.manifest.samples[0];
      state.poolIds = [s0.id];
      syncPoolToWorklet();
      await loadSample(s0);
    }
  }
  const hasLoaded = state.poolIds.some((id) => audio.loadedSamples.has(id));
  if (!hasLoaded && state.poolIds.length) {
    await loadSample(state.sampleById.get(state.poolIds[0]));
  }
  state.activeNotes.add(midi);
  state.heldNotes.add(midi);
  audio.worklet.port.postMessage({ type: "noteOn", midi, velocity });
  highlightKey(midi, true);
}

function noteOff(midi) {
  state.activeNotes.delete(midi);
  if (state.hold) return;
  state.heldNotes.delete(midi);
  if (audio.ready) {
    audio.worklet.port.postMessage({ type: "noteOff", midi });
  }
  highlightKey(midi, false);
}

function panicStop() {
  stopProgression();
  state.activeNotes.clear();
  state.heldNotes.clear();
  if (audio.ready) {
    audio.worklet.port.postMessage({ type: "allNotesOff" });
  }
  document.querySelectorAll(".key-white.active, .key-black.active, .chord-pad.active").forEach((el) => {
    el.classList.remove("active");
  });
}

async function previewSample(sample) {
  if (!sample) return;
  const info = document.getElementById("sample-info");
  info.textContent = sample.genre + " · " + sample.stem + " · " + sample.note + " (" + sample.f0 + " Hz) · " + sample.song;
  await ensureAudio();
  if (!audio.loadedSamples.has(sample.id)) {
    await loadSample(sample);
  }
  audio.worklet.port.postMessage({ type: "preview", id: sample.id });
  state.glowMap.set(sample.id, 1.0);
}

const canvas = document.getElementById("map-canvas");
const ctx2d = canvas.getContext("2d");
let dragCircleId = null;
let dragMoved = false;
let pointerDownPos = null;

function resizeCanvas() {
  const wrap = document.getElementById("map-wrap");
  const rect = wrap.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.max(200, Math.floor(rect.width * dpr));
  canvas.height = Math.max(200, Math.floor(rect.height * dpr));
}

function renderMap() {
  const w = canvas.width;
  const h = canvas.height;
  ctx2d.clearRect(0, 0, w, h);

  if (!state.manifest) {
    ctx2d.fillStyle = "#8b99b2";
    ctx2d.font = "14px sans-serif";
    ctx2d.fillText("Loading sound map...", 20, 32);
    return;
  }

  const cols = state.manifest.grid_cols;
  const rows = state.manifest.grid_rows;
  const cellW = w / cols;
  const cellH = h / rows;
  const gap = Math.max(1, Math.min(2.5, cellW * 0.08));
  const poolSet = new Set(state.poolIds);

  for (const s of state.manifest.samples) {
    const x = s.gx * cellW + gap * 0.5;
    const y = s.gy * cellH + gap * 0.5;
    const tw = Math.max(2, cellW - gap);
    const th = Math.max(2, cellH - gap);

    const inPool = poolSet.has(s.id);
    const glow = state.glowMap.get(s.id) || 0;

    ctx2d.globalAlpha = inPool ? 0.92 : 0.42;
    ctx2d.fillStyle = s.color;
    ctx2d.fillRect(x, y, tw, th);

    if (glow > 0.02) {
      ctx2d.globalAlpha = Math.min(1, glow * 0.95);
      ctx2d.fillStyle = "#ffffff";
      ctx2d.fillRect(x, y, tw, th);
      state.glowMap.set(s.id, glow * 0.86);
      if (glow * 0.86 < 0.02) state.glowMap.delete(s.id);
    }
  }
  ctx2d.globalAlpha = 1.0;

  const minDim = Math.min(w, h);
  for (const c of state.circles) {
    if (!c.enabled) continue;
    const cx = c.x * w;
    const cy = c.y * h;
    const rPx = getEffectiveRadius(c) * minDim;
    const style = CIRCLE_COLORS[c.id];
    const isSel = c.id === state.selectedCircle;

    ctx2d.beginPath();
    ctx2d.arc(cx, cy, rPx, 0, Math.PI * 2);
    ctx2d.fillStyle = style.fill;
    ctx2d.fill();
    ctx2d.lineWidth = isSel ? Math.max(2.5, w * 0.0055) : Math.max(1.5, w * 0.003);
    ctx2d.strokeStyle = style.stroke;
    ctx2d.stroke();

    ctx2d.beginPath();
    ctx2d.arc(cx, cy, Math.max(6, w * 0.015), 0, Math.PI * 2);
    ctx2d.fillStyle = style.stroke;
    ctx2d.fill();

    ctx2d.fillStyle = "#06101b";
    ctx2d.font = "700 " + Math.max(9, Math.round(w * 0.019)) + "px sans-serif";
    ctx2d.textAlign = "center";
    ctx2d.textBaseline = "middle";
    ctx2d.fillText(style.label, cx, cy + 0.5);
  }
}

let lastBreathePoolUpdate = 0;
function animLoop(ts) {
  if (state.breathe) {
    state.breathePhase += 0.028;
    if (ts - lastBreathePoolUpdate > 120) {
      lastBreathePoolUpdate = ts;
      recomputePool();
    }
  }
  renderMap();
  requestAnimationFrame(animLoop);
}

function pointerNorm(e) {
  const rect = canvas.getBoundingClientRect();
  return {
    nx: Math.max(0.02, Math.min(0.98, (e.clientX - rect.left) / rect.width)),
    ny: Math.max(0.02, Math.min(0.98, (e.clientY - rect.top) / rect.height)),
  };
}

canvas.addEventListener("pointerdown", (e) => {
  e.preventDefault();
  canvas.setPointerCapture(e.pointerId);
  const { nx, ny } = pointerNorm(e);
  pointerDownPos = { nx, ny };
  dragMoved = false;

  let hit = null;
  let bestDist = Infinity;
  for (const c of state.circles) {
    if (!c.enabled) continue;
    const d = Math.hypot(nx - c.x, ny - c.y);
    const r = getEffectiveRadius(c);
    if (d <= Math.max(r, 0.07) && d < bestDist) {
      bestDist = d;
      hit = c;
    }
  }

  if (hit) {
    dragCircleId = hit.id;
    selectCircle(hit.id);
  } else {
    dragCircleId = null;
  }
});

canvas.addEventListener("pointermove", (e) => {
  if (dragCircleId === null) return;
  const { nx, ny } = pointerNorm(e);
  if (pointerDownPos && Math.hypot(nx - pointerDownPos.nx, ny - pointerDownPos.ny) > 0.01) {
    dragMoved = true;
  }
  const c = state.circles[dragCircleId];
  c.x = nx;
  c.y = ny;
  recomputePool();
});

canvas.addEventListener("pointerup", (e) => {
  const { nx, ny } = pointerNorm(e);
  if (!dragMoved && state.manifest) {
    const gx = Math.min(state.manifest.grid_cols - 1, Math.max(0, Math.floor(nx * state.manifest.grid_cols)));
    const gy = Math.min(state.manifest.grid_rows - 1, Math.max(0, Math.floor(ny * state.manifest.grid_rows)));
    const sample = state.gridLookup.get(gx + "," + gy);
    if (sample) previewSample(sample);
  }
  dragCircleId = null;
  pointerDownPos = null;
});

function selectCircle(id) {
  state.selectedCircle = id;
  updateCircleUI();
}

function updateCircleUI() {
  const c = state.circles[state.selectedCircle];
  document.getElementById("ctrl-radius").value = c.radius.toFixed(3);
  document.querySelectorAll(".circle-pill").forEach((btn) => {
    const id = Number(btn.dataset.circle);
    const ci = state.circles[id];
    btn.classList.toggle("active", id === state.selectedCircle);
    btn.classList.toggle("enabled", ci.enabled);
    btn.style.opacity = ci.enabled ? "1" : "0.52";
  });
  document.getElementById("btn-breathe").classList.toggle("active", state.breathe);
}

document.querySelectorAll(".circle-pill").forEach((btn) => {
  btn.addEventListener("click", () => {
    const id = Number(btn.dataset.circle);
    const ci = state.circles[id];
    if (state.selectedCircle === id && id > 0) {
      ci.enabled = !ci.enabled;
    } else {
      if (!ci.enabled) ci.enabled = true;
      state.selectedCircle = id;
    }
    updateCircleUI();
    recomputePool();
  });
});

document.getElementById("ctrl-radius").addEventListener("input", (e) => {
  state.circles[state.selectedCircle].radius = parseFloat(e.target.value);
  recomputePool();
});

document.getElementById("btn-breathe").addEventListener("click", () => {
  state.breathe = !state.breathe;
  updateCircleUI();
  recomputePool();
});

document.querySelectorAll(".mode-pill").forEach((btn) => {
  btn.addEventListener("click", () => {
    state.grain.mode = btn.dataset.mode;
    syncAllSlidersUI();
    syncWorkletParams();
  });
});

function bindSlider(id, getter, setter, formatter) {
  const el = document.getElementById(id);
  const out = document.getElementById(id.replace("ctrl-", "val-"));
  const update = () => {
    const v = parseFloat(el.value);
    setter(v);
    if (out) out.textContent = formatter(v);
  };
  el.addEventListener("input", update);
  return () => {
    const v = getter();
    el.value = v;
    if (out) out.textContent = formatter(v);
  };
}

const uiSyncers = [
  bindSlider("ctrl-size", () => state.grain.size_ms, (v) => { state.grain.size_ms = v; syncWorkletParams(); }, (v) => Math.round(v) + " ms"),
  bindSlider("ctrl-density", () => state.grain.density, (v) => { state.grain.density = v; syncWorkletParams(); }, (v) => Math.round(v) + " /s"),
  bindSlider("ctrl-jitter", () => state.grain.jitter, (v) => { state.grain.jitter = v; syncWorkletParams(); }, (v) => Math.round(v * 100) + "%"),
  bindSlider("ctrl-spread", () => state.grain.spread, (v) => { state.grain.spread = v; syncWorkletParams(); }, (v) => Math.round(v * 100) + "%"),
  bindSlider("ctrl-attack", () => state.grain.attack_ms, (v) => { state.grain.attack_ms = v; syncWorkletParams(); }, (v) => Math.round(v) + " ms"),
  bindSlider("ctrl-release", () => state.grain.release_ms, (v) => { state.grain.release_ms = v; syncWorkletParams(); }, (v) => Math.round(v) + " ms"),
  bindSlider("ctrl-reverb", () => state.fx.reverb, (v) => { state.fx.reverb = v; syncFxParams(); }, (v) => Math.round(v * 100) + "%"),
  bindSlider("ctrl-delay-mix", () => state.fx.delay_mix, (v) => { state.fx.delay_mix = v; syncFxParams(); }, (v) => Math.round(v * 100) + "%"),
  bindSlider("ctrl-delay-time", () => state.fx.delay_time, (v) => { state.fx.delay_time = v; syncFxParams(); }, (v) => Math.round(v * 1000) + " ms"),
  bindSlider("ctrl-delay-fb", () => state.fx.delay_feedback, (v) => { state.fx.delay_feedback = v; syncFxParams(); }, (v) => Math.round(v * 100) + "%"),
  bindSlider("ctrl-volume", () => state.fx.volume, (v) => { state.fx.volume = v; syncFxParams(); }, (v) => Math.round(v * 100) + "%"),
];

function syncAllSlidersUI() {
  for (const fn of uiSyncers) fn();
  document.querySelectorAll(".mode-pill").forEach((b) => {
    b.classList.toggle("active", b.dataset.mode === state.grain.mode);
  });
  updateCircleUI();
}

document.getElementById("btn-hold").addEventListener("click", () => {
  state.hold = !state.hold;
  document.getElementById("btn-hold").classList.toggle("active", state.hold);
  if (!state.hold) {
    for (const midi of Array.from(state.heldNotes)) {
      if (!state.activeNotes.has(midi)) {
        state.heldNotes.delete(midi);
        if (audio.ready) audio.worklet.port.postMessage({ type: "noteOff", midi });
        highlightKey(midi, false);
      }
    }
  }
});

document.getElementById("btn-panic").addEventListener("click", panicStop);

let activeChordNotes = [];

async function playChord(notes, padEl) {
  stopActiveChord();
  activeChordNotes = notes.slice();
  if (padEl) padEl.classList.add("active");
  for (const n of activeChordNotes) {
    await noteOn(n, 0.72);
  }
}

function stopActiveChord(padEl) {
  for (const n of activeChordNotes) {
    noteOff(n);
  }
  activeChordNotes = [];
  if (padEl) padEl.classList.remove("active");
  document.querySelectorAll(".chord-pad.active").forEach((el) => el.classList.remove("active"));
}

function renderChordPads() {
  const container = document.getElementById("chord-pads");
  container.innerHTML = "";
  document.getElementById("prog-bpm").textContent = state.progression.bpm + " BPM";
  state.progression.chords.forEach((ch, idx) => {
    const btn = document.createElement("button");
    btn.className = "chord-pad";
    btn.dataset.chordIdx = String(idx);
    btn.textContent = ch.name;
    btn.addEventListener("pointerdown", (e) => {
      e.preventDefault();
      stopProgression();
      playChord(ch.notes, btn);
    });
    btn.addEventListener("pointerup", () => stopActiveChord(btn));
    btn.addEventListener("pointercancel", () => stopActiveChord(btn));
    btn.addEventListener("pointerleave", (e) => {
      if (e.buttons > 0) stopActiveChord(btn);
    });
    container.appendChild(btn);
  });
}

function startProgression() {
  stopProgression();
  state.progPlaying = true;
  state.progStep = 0;
  const btn = document.getElementById("btn-prog-play");
  btn.textContent = "■ Stop Chords";
  btn.classList.add("active");

  const stepMs = Math.max(900, Math.round((60000 / state.progression.bpm) * state.progression.beats_per_chord));
  const trigger = () => {
    if (!state.progPlaying) return;
    const chords = state.progression.chords;
    if (!chords.length) return;
    const idx = state.progStep % chords.length;
    const pad = document.querySelector('.chord-pad[data-chord-idx="' + idx + '"]');
    playChord(chords[idx].notes, pad);
    state.progStep += 1;
  };
  trigger();
  state.progTimer = setInterval(trigger, stepMs);
}

function stopProgression() {
  state.progPlaying = false;
  if (state.progTimer) {
    clearInterval(state.progTimer);
    state.progTimer = null;
  }
  stopActiveChord();
  const btn = document.getElementById("btn-prog-play");
  btn.textContent = "▶ Play Chords";
  btn.classList.remove("active");
}

document.getElementById("btn-prog-play").addEventListener("click", () => {
  if (state.progPlaying) stopProgression();
  else startProgression();
});

function buildKeyboard() {
  const kb = document.getElementById("keyboard");
  kb.innerHTML = "";
  const isNarrow = window.innerWidth < 600;
  const numSemis = isNarrow ? 13 : 18;
  const baseMidi = (state.baseOctave + 1) * 12;
  document.getElementById("oct-label").textContent = "C" + state.baseOctave;

  const whites = [];
  const blacks = [];
  for (let i = 0; i < numSemis; i++) {
    const midi = baseMidi + i;
    const pc = midi % 12;
    const isBlack = [1, 3, 6, 8, 10].includes(pc);
    const keyInfo = PC_KEYS.find((k) => k.semi === i);
    const hint = keyInfo ? keyInfo.hint : "";
    if (!isBlack) {
      whites.push({ midi, pc, hint, whiteIdx: whites.length });
    } else {
      blacks.push({ midi, pc, hint, afterWhiteIdx: whites.length - 1 });
    }
  }

  for (const w of whites) {
    const el = document.createElement("div");
    el.className = "key-white";
    el.dataset.midi = String(w.midi);
    el.innerHTML = "<span>" + NOTE_NAMES[w.pc] + (Math.floor(w.midi / 12) - 1) + "</span>" + (w.hint ? '<span class="key-hint">' + w.hint + "</span>" : "");
    attachKeyEvents(el, w.midi);
    kb.appendChild(el);
  }

  const whiteWidthPct = 100 / whites.length;
  for (const b of blacks) {
    const el = document.createElement("div");
    el.className = "key-black";
    el.dataset.midi = String(b.midi);
    const wPct = whiteWidthPct * 0.62;
    el.style.width = wPct + "%";
    el.style.left = ((b.afterWhiteIdx + 1) * whiteWidthPct - wPct / 2) + "%";
    el.innerHTML = b.hint ? '<span class="key-hint">' + b.hint + "</span>" : "";
    attachKeyEvents(el, b.midi);
    kb.appendChild(el);
  }
}

function attachKeyEvents(el, midi) {
  el.addEventListener("pointerdown", (e) => {
    e.preventDefault();
    el.setPointerCapture(e.pointerId);
    noteOn(midi, 0.85);
  });
  el.addEventListener("pointerup", () => noteOff(midi));
  el.addEventListener("pointercancel", () => noteOff(midi));
}

function highlightKey(midi, on) {
  const el = document.querySelector('.keyboard [data-midi="' + midi + '"]');
  if (el) el.classList.toggle("active", on);
}

document.getElementById("btn-oct-down").addEventListener("click", () => {
  state.baseOctave = Math.max(2, state.baseOctave - 1);
  buildKeyboard();
});
document.getElementById("btn-oct-up").addEventListener("click", () => {
  state.baseOctave = Math.min(5, state.baseOctave + 1);
  buildKeyboard();
});

const pcDown = new Set();
window.addEventListener("keydown", (e) => {
  if (e.target && (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA")) return;
  if (e.repeat) return;
  if (e.code === "KeyZ") {
    state.baseOctave = Math.max(2, state.baseOctave - 1);
    buildKeyboard();
    return;
  }
  if (e.code === "KeyX") {
    state.baseOctave = Math.min(5, state.baseOctave + 1);
    buildKeyboard();
    return;
  }
  if (e.code === "Space") {
    e.preventDefault();
    document.getElementById("btn-hold").click();
    return;
  }
  const match = PC_KEYS.find((k) => k.code === e.code);
  if (match && !pcDown.has(e.code)) {
    pcDown.add(e.code);
    const midi = (state.baseOctave + 1) * 12 + match.semi;
    noteOn(midi, 0.85);
  }
});

window.addEventListener("keyup", (e) => {
  const match = PC_KEYS.find((k) => k.code === e.code);
  if (match && pcDown.has(e.code)) {
    pcDown.delete(e.code);
    const midi = (state.baseOctave + 1) * 12 + match.semi;
    noteOff(midi);
  }
});

function snapshotState() {
  return JSON.parse(JSON.stringify({
    circles: state.circles,
    breathe: state.breathe,
    grain: state.grain,
    fx: state.fx,
    progression: state.progression,
  }));
}

function restoreSnapshot(snap) {
  if (!snap) return;
  state.circles = snap.circles;
  state.breathe = snap.breathe;
  state.grain = snap.grain;
  state.fx = Object.assign({}, state.fx, snap.fx);
  state.progression = snap.progression;
  syncAllSlidersUI();
  syncWorkletParams();
  syncFxParams();
  recomputePool();
  renderChordPads();
}

function formatPatchDiff(before, after) {
  const parts = [];
  const enabled = after.circles.filter((c) => c.enabled);
  const cStr = enabled.map((c) => "C" + (c.id + 1) + "@" + c.x.toFixed(2) + "," + c.y.toFixed(2) + " r=" + c.radius.toFixed(2)).join(" · ");
  parts.push("Circles (" + enabled.length + "): " + cStr);
  if (before.grain.mode !== after.grain.mode) parts.push("Mode: " + before.grain.mode + "→" + after.grain.mode);
  else parts.push("Mode: " + after.grain.mode);
  parts.push("Size " + after.grain.size_ms + "ms · Dens " + after.grain.density + "/s · Env " + after.grain.attack_ms + "/" + after.grain.release_ms + "ms");
  parts.push("FX: Rev " + Math.round(after.fx.reverb * 100) + "% · Dly " + Math.round(after.fx.delay_mix * 100) + "%");
  parts.push("Chords: " + after.progression.chords.map((c) => c.name).join(" → ") + " (" + after.progression.bpm + " BPM)");
  return parts.join(" | ");
}

function showBrainBanner(title, explanation, diff, isError = false) {
  const banner = document.getElementById("brain-banner");
  banner.classList.remove("hidden", "error");
  if (isError) banner.classList.add("error");
  document.getElementById("brain-title").textContent = title;
  document.getElementById("brain-explanation").textContent = explanation;
  document.getElementById("brain-diff").textContent = diff || "";
  document.getElementById("btn-brain-undo").style.display = isError || !state.prevSnapshot ? "none" : "inline-block";
}

async function runBrain(mode) {
  const input = document.getElementById("brain-input");
  const prompt = input.value.trim();
  if (mode === "prompt" && !prompt) {
    input.focus();
    return;
  }
  const btns = ["btn-brain-go", "btn-brain-evolve", "btn-brain-surprise"].map((id) => document.getElementById(id));
  btns.forEach((b) => (b.disabled = true));
  const goBtn = document.getElementById("btn-brain-go");
  const origLabel = goBtn.textContent;
  goBtn.textContent = "Thinking…";

  try {
    const before = snapshotState();
    const resp = await fetch("/api/brain", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt, mode, current_state: before }),
    });
    const data = await resp.json();
    if (!resp.ok) {
      showBrainBanner("AI Brain Unavailable", data.message || "Request failed", "", true);
      return;
    }

    state.prevSnapshot = before;
    state.circles = data.circles;
    state.breathe = Boolean(data.breathe);
    state.grain = data.grain;
    state.fx = Object.assign({}, state.fx, data.fx);
    state.progression = data.progression;

    syncAllSlidersUI();
    syncWorkletParams();
    syncFxParams();
    recomputePool();
    renderChordPads();

    const diff = formatPatchDiff(before, snapshotState());
    const meta = data._meta ? " (" + data._meta.elapsed_s + "s)" : "";
    showBrainBanner(data.title + meta, data.explanation, diff, false);

    if (audio.ready && state.progression.chords.length) {
      const firstChord = state.progression.chords[0];
      const pad = document.querySelector('.chord-pad[data-chord-idx="0"]');
      playChord(firstChord.notes, pad);
      setTimeout(() => {
        if (!state.progPlaying) stopActiveChord(pad);
      }, 1800);
    }
  } catch (err) {
    showBrainBanner("AI Brain Error", String(err), "", true);
  } finally {
    btns.forEach((b) => (b.disabled = false));
    goBtn.textContent = origLabel;
  }
}

document.getElementById("btn-brain-go").addEventListener("click", () => runBrain("prompt"));
document.getElementById("btn-brain-evolve").addEventListener("click", () => runBrain("evolve"));
document.getElementById("btn-brain-surprise").addEventListener("click", () => runBrain("surprise"));
document.getElementById("brain-input").addEventListener("keydown", (e) => {
  if (e.key === "Enter") runBrain("prompt");
});

document.getElementById("btn-brain-undo").addEventListener("click", () => {
  if (!state.prevSnapshot) return;
  restoreSnapshot(state.prevSnapshot);
  state.prevSnapshot = null;
  showBrainBanner("Reverted", "Restored previous patch state.", "", false);
});

document.getElementById("btn-brain-dismiss").addEventListener("click", () => {
  document.getElementById("brain-banner").classList.add("hidden");
});

const micBtn = document.getElementById("btn-mic");
const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
if (SpeechRec) {
  const rec = new SpeechRec();
  rec.lang = "en-US";
  rec.interimResults = false;
  rec.maxAlternatives = 1;
  let listening = false;

  micBtn.addEventListener("click", () => {
    if (listening) {
      rec.stop();
      return;
    }
    listening = true;
    micBtn.classList.add("listening");
    rec.start();
  });
  rec.onresult = (e) => {
    const transcript = (e.results && e.results[0] && e.results[0][0] && e.results[0][0].transcript) || "";
    if (transcript) {
      document.getElementById("brain-input").value = transcript;
      runBrain("prompt");
    }
  };
  rec.onend = () => {
    listening = false;
    micBtn.classList.remove("listening");
  };
  rec.onerror = () => {
    listening = false;
    micBtn.classList.remove("listening");
  };
} else {
  micBtn.disabled = true;
  micBtn.title = "Speech-to-Text not supported in this browser";
}


// AI Song Maker (arranger + latent sounds + offline render)
let songPoll = null;

function setSongStatus(text, isError = false) {
  const el = document.getElementById("song-status");
  el.textContent = text;
  el.classList.toggle("error", isError);
}

async function pollSong(id, startedAt) {
  try {
    const r = await fetch("/api/song/" + encodeURIComponent(id));
    const job = await r.json();
    const secs = Math.round((Date.now() - startedAt) / 1000);
    if (job.stage === "done") {
      clearInterval(songPoll);
      songPoll = null;
      document.getElementById("btn-song-make").disabled = false;
      setSongStatus(job.title + " · " + job.key + " · " + job.bpm + " BPM · " + Math.round(job.duration_s) + " s");
      const audioEl = document.getElementById("song-audio");
      audioEl.src = job.mp3;
      audioEl.classList.remove("hidden");
      const mp3 = document.getElementById("song-mp3");
      const wav = document.getElementById("song-wav");
      mp3.href = job.mp3;
      wav.href = job.wav;
      mp3.download = id + ".mp3";
      wav.download = id + ".wav";
      document.querySelector(".song-links").classList.remove("hidden");
      document.getElementById("song-summary").textContent = job.summary || "";
      window.__grainCrate.lastSong = job;
      return;
    }
    if (job.stage === "error") {
      clearInterval(songPoll);
      songPoll = null;
      document.getElementById("btn-song-make").disabled = false;
      setSongStatus(job.message || "Song failed.", true);
      return;
    }
    setSongStatus((job.message || "Working...") + " (" + secs + " s)");
  } catch (err) {
    // transient network error: keep polling
  }
}

async function makeSong() {
  const input = document.getElementById("song-input");
  const prompt = input.value.trim();
  if (!prompt) {
    input.focus();
    return;
  }
  const btn = document.getElementById("btn-song-make");
  btn.disabled = true;
  document.getElementById("song-result").classList.remove("hidden");
  document.getElementById("song-audio").classList.add("hidden");
  document.querySelector(".song-links").classList.add("hidden");
  document.getElementById("song-summary").textContent = "";
  setSongStatus("Sending to the arranger brain...");
  try {
    const r = await fetch("/api/song", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt }),
    });
    const data = await r.json();
    if (!r.ok) {
      btn.disabled = false;
      setSongStatus(data.message || "Could not start the song.", true);
      return;
    }
    const startedAt = Date.now();
    if (songPoll) clearInterval(songPoll);
    songPoll = setInterval(() => pollSong(data.id, startedAt), 2500);
  } catch (err) {
    btn.disabled = false;
    setSongStatus(String(err), true);
  }
}

document.getElementById("btn-song-make").addEventListener("click", makeSong);
document.getElementById("song-input").addEventListener("keydown", (e) => {
  if (e.key === "Enter") makeSong();
});

function showEmptyBank() {
  state.manifest = { grid_cols: 1, grid_rows: 1, samples: [] };
  const msg = "No sound bank yet. Build one from your own audio: python build_bank.py /path/to/your/audio (see README).";
  const pill = document.getElementById("stats-pill");
  if (pill) pill.textContent = "No sound bank";
  const hint = document.querySelector(".map-hint");
  if (hint) hint.textContent = msg;
  requestAnimationFrame(() => {
    const w = canvas.width, h = canvas.height;
    ctx2d.clearRect(0, 0, w, h);
    ctx2d.fillStyle = "#8b99b2";
    ctx2d.font = Math.round(15 * (window.devicePixelRatio || 1)) + "px sans-serif";
    ctx2d.textAlign = "center";
    const words = msg.split(" ");
    let line = "", y = h / 2 - 20;
    for (const word of words) {
      if ((line + " " + word).trim().length > 34) {
        ctx2d.fillText(line.trim(), w / 2, y);
        line = word;
        y += 24 * (window.devicePixelRatio || 1);
      } else {
        line += " " + word;
      }
    }
    ctx2d.fillText(line.trim(), w / 2, y);
    ctx2d.textAlign = "start";
  });
}

async function init() {
  resizeCanvas();
  window.addEventListener("resize", () => {
    resizeCanvas();
    buildKeyboard();
  });

  syncAllSlidersUI();
  renderChordPads();
  buildKeyboard();

  try {
    const stResp = await fetch("/api/brain/status");
    if (stResp.ok) {
      const st = await stResp.json();
      const badge = document.getElementById("brain-badge");
      if (st.configured) {
        badge.textContent = "AI Brain · 1214";
        badge.title = "Connected: " + st.model;
      } else {
        badge.textContent = "AI Brain · Key Missing";
        badge.classList.add("missing");
        badge.title = "SYNTHETIC_API_KEY missing in /etc/grain-crate/brain.env";
      }
    }
  } catch {
    // ignore
  }

  const resp = await fetch("data/manifest.json");
  const manifestData = resp.ok ? await resp.json() : null;
  if (!manifestData || manifestData.empty || !manifestData.samples || !manifestData.samples.length) {
    showEmptyBank();
    window.__grainCrate = { state, audio, ensureAudio, noteOn, noteOff, playChord, stopActiveChord, recomputePool, runBrain, emptyBank: true };
    return;
  }
  const manifest = manifestData;
  state.manifest = manifest;
  for (const s of manifest.samples) {
    state.gridLookup.set(s.gx + "," + s.gy, s);
    state.sampleById.set(s.id, s);
  }
  recomputePool();
  requestAnimationFrame(animLoop);

  window.__grainCrate = { state, audio, ensureAudio, noteOn, noteOff, playChord, stopActiveChord, recomputePool, runBrain };
}

init().catch((err) => {
  console.error("Grain Crate init error:", err);
  document.getElementById("stats-pill").textContent = "Load error";
});
