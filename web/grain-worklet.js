// Grain Crate — Real-Time Polyphonic Granular AudioWorkletProcessor
// Clean-room implementation: pitch-shifted Hann/Tukey-windowed grains, 3 modes (blend, swarm, chop)

class GrainCrateProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.samples = new Map();
    this.pool = [];
    this.voices = new Map();
    this.grains = [];
    this.previews = [];
    this.maxVoices = 12;
    this.maxGrains = 96;
    this.params = {
      grainSizeMs: 140,
      density: 22,
      jitter: 0.35,
      spread: 0.70,
      attackMs: 120,
      releaseMs: 700,
      mode: "blend",
    };
    this.reportCounter = 0;
    this.recentGrainIds = new Set();

    this.port.onmessage = (e) => {
      const msg = e.data;
      if (!msg || !msg.type) return;
      switch (msg.type) {
        case "sample":
          this.samples.set(msg.id, {
            pcm: msg.pcm,
            sr: msg.sampleRate || sampleRate,
            f0: msg.f0 || 261.63,
          });
          break;
        case "pool":
          this.pool = Array.isArray(msg.ids) ? msg.ids : [];
          break;
        case "params":
          Object.assign(this.params, msg.params || {});
          break;
        case "noteOn":
          this.noteOn(msg.midi, msg.velocity ?? 0.85);
          break;
        case "noteOff":
          this.noteOff(msg.midi);
          break;
        case "allNotesOff":
          for (const v of this.voices.values()) {
            if (v.stage !== "release") {
              v.stage = "release";
              v.releaseStartEnv = v.env;
            }
          }
          break;
        case "preview":
          this.startPreview(msg.id);
          break;
      }
    };
  }

  startPreview(id) {
    const s = this.samples.get(id);
    if (!s || !s.pcm || s.pcm.length < 16) return;
    if (this.previews.length >= 2) this.previews.shift();
    this.previews.push({
      id,
      pcm: s.pcm,
      pos: 0,
      rate: s.sr / sampleRate,
      gain: 0.75,
    });
    this.recentGrainIds.add(id);
  }

  noteOn(midi, velocity) {
    if (this.voices.size >= this.maxVoices && !this.voices.has(midi)) {
      const oldestKey = this.voices.keys().next().value;
      this.voices.delete(oldestKey);
    }
    const freq = 440.0 * Math.pow(2.0, (midi - 69) / 12.0);
    this.voices.set(midi, {
      midi,
      freq,
      velocity: Math.max(0.1, Math.min(1.0, velocity)),
      stage: "attack",
      env: 0.0,
      releaseStartEnv: 0.0,
      spawnAcc: 1.0,
    });
  }

  noteOff(midi) {
    const v = this.voices.get(midi);
    if (v && v.stage !== "release") {
      v.stage = "release";
      v.releaseStartEnv = v.env;
    }
  }

  pickPoolSample() {
    if (!this.pool.length) return null;
    for (let i = 0; i < 6; i++) {
      const id = this.pool[(Math.random() * this.pool.length) | 0];
      const s = this.samples.get(id);
      if (s && s.pcm && s.pcm.length > 64) return { id, sample: s };
    }
    for (let i = 0; i < this.pool.length; i++) {
      const id = this.pool[i];
      const s = this.samples.get(id);
      if (s && s.pcm && s.pcm.length > 64) return { id, sample: s };
    }
    return null;
  }

  spawnGrain(voice, mode) {
    if (this.grains.length >= this.maxGrains) return;
    const picked = this.pickPoolSample();
    if (!picked) return;
    const { id, sample } = picked;
    const pcm = sample.pcm;

    let sizeMs = this.params.grainSizeMs;
    let detuneCents = 0;
    let windowType = 0;

    if (mode === "swarm") {
      sizeMs *= 0.65 + Math.random() * 0.45;
      detuneCents = (Math.random() * 2 - 1) * 14.0;
    } else if (mode === "chop") {
      sizeMs = Math.max(30, sizeMs * 0.55);
      windowType = 1;
    } else {
      detuneCents = (Math.random() * 2 - 1) * 4.0;
    }

    const grainSamples = Math.max(256, Math.min(Math.floor((sizeMs / 1000) * sampleRate), sampleRate));
    const pitchRatio = (voice.freq / Math.max(30, sample.f0)) * Math.pow(2.0, detuneCents / 1200.0);
    const clampedRatio = Math.max(0.18, Math.min(5.5, pitchRatio));
    const rate = clampedRatio * (sample.sr / sampleRate);

    const needed = grainSamples * rate;
    const maxStart = Math.max(0, pcm.length - Math.min(needed, pcm.length * 0.85) - 2);
    const center = maxStart * 0.35;
    const jitterAmt = this.params.jitter * (mode === "swarm" ? 1.0 : 0.85);
    const offset = (Math.random() * 2 - 1) * maxStart * 0.5 * jitterAmt;
    const startPos = Math.max(0, Math.min(maxStart, center + offset));

    const pan = (Math.random() * 2 - 1) * this.params.spread * (mode === "swarm" ? 1.0 : 0.85);
    const panAngle = (pan + 1) * 0.25 * Math.PI;
    const gainL = Math.cos(panAngle);
    const gainR = Math.sin(panAngle);

    this.grains.push({
      id,
      pcm,
      pos: startPos,
      rate,
      age: 0,
      length: grainSamples,
      gainL,
      gainR,
      voiceMidi: voice.midi,
      amp: voice.velocity * (mode === "chop" ? 0.42 : 0.32),
      windowType,
    });
    this.recentGrainIds.add(id);
  }

  process(_inputs, outputs) {
    const out = outputs[0];
    if (!out || !out.length) return true;
    const outL = out[0];
    const outR = out[1] || out[0];
    const blockLen = outL.length;

    outL.fill(0);
    if (outR !== outL) outR.fill(0);

    const attackRate = 1.0 / Math.max(1, (this.params.attackMs / 1000) * sampleRate);
    const releaseRate = 1.0 / Math.max(1, (this.params.releaseMs / 1000) * sampleRate);
    const mode = this.params.mode || "blend";
    const baseDensity = this.params.density * (mode === "swarm" ? 1.55 : mode === "chop" ? 0.85 : 1.0);
    const spawnPerSample = baseDensity / sampleRate;

    const toDelete = [];
    for (const [midi, v] of this.voices.entries()) {
      for (let i = 0; i < blockLen; i++) {
        if (v.stage === "attack") {
          v.env += attackRate;
          if (v.env >= 1.0) {
            v.env = 1.0;
            v.stage = "sustain";
          }
        } else if (v.stage === "release") {
          v.env -= releaseRate * Math.max(0.15, v.releaseStartEnv);
          if (v.env <= 0.0005) {
            v.env = 0.0;
            toDelete.push(midi);
            break;
          }
        }
      }

      if (v.env > 0.002) {
        if (mode === "chop") {
          v.spawnAcc += spawnPerSample * blockLen;
          if (v.spawnAcc >= 1.0) {
            v.spawnAcc -= 1.0;
            this.spawnGrain(v, mode);
            if (Math.random() < 0.45) this.spawnGrain(v, mode);
          }
        } else {
          v.spawnAcc += spawnPerSample * blockLen * (0.85 + Math.random() * 0.3);
          while (v.spawnAcc >= 1.0) {
            v.spawnAcc -= 1.0;
            this.spawnGrain(v, mode);
          }
        }
      }
    }
    for (const midi of toDelete) {
      this.voices.delete(midi);
    }

    const voiceScale = 1.0 / Math.sqrt(Math.max(1, this.voices.size));
    let writeIdx = 0;
    for (let gIdx = 0; gIdx < this.grains.length; gIdx++) {
      const g = this.grains[gIdx];
      const v = this.voices.get(g.voiceMidi);
      const voiceEnv = v ? v.env : 0.15;
      const pcm = g.pcm;
      const pcmLen = pcm.length;

      let alive = true;
      for (let i = 0; i < blockLen; i++) {
        if (g.age >= g.length) {
          alive = false;
          break;
        }
        const phase = g.age / g.length;
        let win;
        if (g.windowType === 1) {
          if (phase < 0.12) win = 0.5 * (1 - Math.cos(Math.PI * phase / 0.12));
          else if (phase > 0.88) win = 0.5 * (1 - Math.cos(Math.PI * (1 - phase) / 0.12));
          else win = 1.0;
        } else {
          win = 0.5 * (1.0 - Math.cos(2.0 * Math.PI * phase));
        }

        if (g.pos >= pcmLen - 2) {
          g.pos = g.pos % Math.max(1, pcmLen - 2);
        }
        const idx0 = g.pos | 0;
        const frac = g.pos - idx0;
        const sVal = pcm[idx0] + (pcm[idx0 + 1] - pcm[idx0]) * frac;

        const val = sVal * win * g.amp * voiceEnv * voiceScale;
        outL[i] += val * g.gainL;
        if (outR !== outL) outR[i] += val * g.gainR;

        g.pos += g.rate;
        g.age += 1;
      }

      if (alive) {
        this.grains[writeIdx++] = g;
      }
    }
    this.grains.length = writeIdx;

    let pWrite = 0;
    for (let pIdx = 0; pIdx < this.previews.length; pIdx++) {
      const p = this.previews[pIdx];
      const pcm = p.pcm;
      const pcmLen = pcm.length;
      let alive = true;
      for (let i = 0; i < blockLen; i++) {
        if (p.pos >= pcmLen - 2) {
          alive = false;
          break;
        }
        const idx0 = p.pos | 0;
        const frac = p.pos - idx0;
        const sVal = (pcm[idx0] + (pcm[idx0 + 1] - pcm[idx0]) * frac) * p.gain;
        outL[i] += sVal;
        if (outR !== outL) outR[i] += sVal;
        p.pos += p.rate;
      }
      if (alive) {
        this.previews[pWrite++] = p;
      }
    }
    this.previews.length = pWrite;

    for (let i = 0; i < blockLen; i++) {
      outL[i] = Math.tanh(outL[i]);
      if (outR !== outL) outR[i] = Math.tanh(outR[i]);
    }

    this.reportCounter += blockLen;
    if (this.reportCounter >= sampleRate / 12) {
      this.reportCounter = 0;
      if (this.recentGrainIds.size > 0) {
        this.port.postMessage({
          type: "activeGrains",
          ids: Array.from(this.recentGrainIds),
          grainCount: this.grains.length,
        });
        this.recentGrainIds.clear();
      }
    }

    return true;
  }
}

registerProcessor("grain-crate-processor", GrainCrateProcessor);
