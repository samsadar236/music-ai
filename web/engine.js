/*
 * Beat Agent synth engine (Part 3). No DOM. Runs in a browser, in headless Chromium
 * (OfflineAudioContext render) and in Node (pure parts: decodeScore, voices, planning).
 *
 * Layers, each testable on its own:
 *   decodeScore(json)      untrusted JSON -> clamped, defaulted Score (or a rejection)
 *   voices[name](p)        pure function -> VoiceSpec (plain data; nothing touches Web Audio)
 *   renderVoice(ctx, ...)  the ONLY place a VoiceSpec becomes Web Audio nodes
 *   planLoop(score)        loop length + the flat, time-sorted event list
 *   renderOffline(...)     schedule everything on an OfflineAudioContext
 *   createPlayer(...)      live playback: lookahead scheduler against the audio clock
 *
 * The engine never sees the original audio. It only consumes a Score.
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.BeatSynth = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  var clamp = function (x, lo, hi) { return Math.min(hi, Math.max(lo, x)); };
  var isNum = function (x) { return typeof x === "number" && isFinite(x); };

  // ------------------------------------------------------------------ decodeScore
  var LIMITS = { tempo: [30, 300], bars: [1, 64], tracks: 16, notes: 5000, dur: [0.01, 30], pitch: [0, 127], vel: [1, 127] };

  function beatsPerBar(score) {
    if (isNum(score.beats_per_bar) && score.beats_per_bar >= 1) return Math.round(score.beats_per_bar);
    var m = /^(\d{1,2})\/(\d{1,2})$/.exec(String(score.time_signature || "4/4"));
    if (!m) return 4;
    var num = +m[1], den = +m[2];
    // compound meters (6/8, 9/8, 12/8) are felt in dotted-quarter beats
    if (den === 8 && num % 3 === 0 && num >= 6) return num / 3;
    return num;
  }

  /**
   * Treat input as untrusted: clamp, fill defaults, drop unreadable parts, reject non-scores.
   * Returns { ok, score, warnings, error }.
   */
  function decodeScore(input) {
    var warnings = [];
    var raw = input;
    if (typeof input === "string") {
      try { raw = JSON.parse(input); } catch (e) { return { ok: false, error: "not valid JSON", warnings: warnings }; }
    }
    if (!raw || typeof raw !== "object" || Array.isArray(raw)) return { ok: false, error: "not a score object", warnings: warnings };
    if (!Array.isArray(raw.tracks)) return { ok: false, error: "score has no tracks array", warnings: warnings };

    var tempo = isNum(raw.tempo_bpm) ? clamp(raw.tempo_bpm, LIMITS.tempo[0], LIMITS.tempo[1]) : 120;
    if (!isNum(raw.tempo_bpm)) warnings.push("tempo_bpm missing: defaulted to 120");
    else if (tempo !== raw.tempo_bpm) warnings.push("tempo_bpm clamped to " + tempo);
    var ts = /^\d{1,2}\/\d{1,2}$/.test(String(raw.time_signature)) ? String(raw.time_signature) : "4/4";
    var bars = isNum(raw.bars) ? Math.round(clamp(raw.bars, LIMITS.bars[0], LIMITS.bars[1])) : 4;
    var score = { tempo_bpm: tempo, time_signature: ts, bars: bars, tracks: [] };
    if (isNum(raw.beats_per_bar)) score.beats_per_bar = Math.round(clamp(raw.beats_per_bar, 1, 16));

    raw.tracks.slice(0, LIMITS.tracks).forEach(function (t, ti) {
      if (!t || typeof t !== "object" || !Array.isArray(t.notes)) { warnings.push("track " + ti + " dropped (unreadable)"); return; }
      var name = typeof t.name === "string" && t.name ? t.name.slice(0, 32) : "track" + ti;
      var voice = typeof t.voice === "string" && VOICES[t.voice] ? t.voice : (name === "drums" ? "kit808" : "saw_bass");
      if (t.voice !== voice) warnings.push("track " + name + ": unknown voice, using " + voice);
      var notes = [], dropped = 0;
      t.notes.slice(0, LIMITS.notes).forEach(function (n) {
        if (!n || !isNum(n.start) || !isNum(n.pitch) || n.start < 0) { dropped++; return; }
        notes.push({
          start: n.start,
          dur: isNum(n.dur) ? clamp(n.dur, LIMITS.dur[0], LIMITS.dur[1]) : 0.25,
          pitch: Math.round(clamp(n.pitch, LIMITS.pitch[0], LIMITS.pitch[1])),
          vel: Math.round(clamp(isNum(n.vel) ? n.vel : 100, LIMITS.vel[0], LIMITS.vel[1])),
        });
      });
      if (dropped) warnings.push("track " + name + ": dropped " + dropped + " unreadable notes");
      notes.sort(function (a, b) { return a.start - b.start; });
      score.tracks.push({ name: name, voice: voice, notes: notes });
    });
    if (!score.tracks.length) return { ok: false, error: "no readable tracks", warnings: warnings };
    return { ok: true, score: score, warnings: warnings };
  }

  // ------------------------------------------------------------------ voices (pure data)
  // VoiceSpec: { dur, level, layers: [ osc | noise ] }
  //   osc:   { type:"osc", wave, f0, f1, fTime, gain:{peak, attack, decay}, filter? }
  //   noise: { type:"noise", filter:{type, freq, q}, gain:{peak, attack, decay} }
  // gain envelopes are exponential: ~0 -> peak over `attack`, -> ~0 over `decay`.
  var midiHz = function (m) { return 440 * Math.pow(2, (m - 69) / 12); };

  function kick(p) {
    var v = p.vel / 127;
    return { dur: 0.45, level: 0.9 * v, layers: [
      { type: "osc", wave: "sine", f0: 150, f1: 45, fTime: 0.09, gain: { peak: 1.0, attack: 0.002, decay: 0.4 } },
      { type: "noise", filter: { type: "lowpass", freq: 3000, q: 0.7 }, gain: { peak: 0.35, attack: 0.001, decay: 0.012 } },
    ] };
  }
  function snare(p) {
    var v = p.vel / 127, snappy = 0.6;
    return { dur: 0.3, level: 0.6 * v, layers: [
      { type: "osc", wave: "triangle", f0: 220, f1: 170, fTime: 0.05, gain: { peak: 0.55, attack: 0.001, decay: 0.12 } },
      { type: "osc", wave: "triangle", f0: 330, f1: 260, fTime: 0.05, gain: { peak: 0.35, attack: 0.001, decay: 0.09 } },
      { type: "noise", filter: { type: "highpass", freq: 1800, q: 0.7 }, gain: { peak: 0.9 * snappy + 0.2, attack: 0.001, decay: 0.2 } },
    ] };
  }
  var HAT_RATIOS = [2, 3, 4.16, 5.43, 6.79, 8.21];
  function hat(p, open) {
    var v = p.vel / 127, decay = open ? 0.35 : 0.05;
    var layers = HAT_RATIOS.map(function (r) {
      return { type: "osc", wave: "square", f0: 40 * r * 4, f1: 40 * r * 4, fTime: 0.01, gain: { peak: 0.08, attack: 0.001, decay: decay }, filter: { type: "highpass", freq: 7000, q: 0.7 } };
    });
    layers.push({ type: "noise", filter: { type: "highpass", freq: 8000, q: 0.7 }, gain: { peak: 0.3, attack: 0.001, decay: decay } });
    return { dur: decay + 0.05, level: 0.98 * v, layers: layers };
  }
  function clap(p) {
    var v = p.vel / 127;
    return { dur: 0.25, level: 1.75 * v, layers: [{ type: "noise", filter: { type: "bandpass", freq: 1500, q: 1.2 }, gain: { peak: 1, attack: 0.002, decay: 0.15 } }] };
  }
  function tom(p, f) {
    var v = p.vel / 127;
    return { dur: 0.4, level: 0.85 * v, layers: [{ type: "osc", wave: "sine", f0: f * 1.6, f1: f, fTime: 0.1, gain: { peak: 1, attack: 0.002, decay: 0.3 } }] };
  }
  // General-MIDI drum map -> voice (everything unknown falls back to the closest kind)
  function kit808(p) {
    var n = p.pitch;
    if (n === 35 || n === 36) return kick(p);
    if (n === 38 || n === 40 || n === 37) return snare(p);
    if (n === 39) return clap(p);
    if (n === 46 || n === 49 || n === 51 || n === 57) return hat(p, true);
    if (n === 42 || n === 44 || n === 54 || n === 70) return hat(p, false);
    if (n >= 41 && n <= 50) return tom(p, 80 + (n - 41) * 14);
    return n < 40 ? kick(p) : n < 44 ? snare(p) : hat(p, false);
  }

  function pitched(wave, cutoff, attack, decay, sustain, release, level) {
    return function (p) {
      var v = p.vel / 127, hz = midiHz(p.pitch), hold = Math.max(0.03, p.dur);
      return { dur: hold + release, level: level * v, layers: [
        { type: "osc", wave: wave, f0: hz, f1: hz, fTime: 0.01, hold: hold,
          gain: { peak: 1, attack: attack, decay: decay, sustain: sustain, release: release },
          filter: { type: "lowpass", freq: Math.min(18000, cutoff + hz * 4), q: 1.5 } },
        { type: "osc", wave: wave, f0: hz * 1.004, f1: hz * 1.004, fTime: 0.01, hold: hold,
          gain: { peak: 0.5, attack: attack, decay: decay, sustain: sustain, release: release },
          filter: { type: "lowpass", freq: Math.min(18000, cutoff + hz * 4), q: 1.5 } },
      ] };
    };
  }

  var VOICES = {
    kit808: kit808,
    saw_bass: pitched("sawtooth", 500, 0.005, 0.15, 0.6, 0.08, 0.43),
    square_lead: pitched("square", 2500, 0.01, 0.1, 0.7, 0.1, 0.4),
    pluck: pitched("triangle", 3500, 0.002, 0.25, 0.15, 0.12, 0.5),
  };
  // alias used by evals
  var voice = function (name, p) { return (VOICES[name] || VOICES.saw_bass)({ pitch: p.pitch, vel: p.vel, dur: p.dur || 0.25 }); };

  // ------------------------------------------------------------------ renderer (the only Web Audio touch)
  var noiseCache = new WeakMap();
  function noiseBuffer(ctx) {
    if (noiseCache.has(ctx)) return noiseCache.get(ctx);
    var len = Math.floor(ctx.sampleRate * 1.0), buf = ctx.createBuffer(1, len, ctx.sampleRate), d = buf.getChannelData(0);
    var s = 22222; // fixed LCG seed: the offline render is deterministic
    for (var i = 0; i < len; i++) { s = (s * 1664525 + 1013904223) >>> 0; d[i] = (s / 4294967296) * 2 - 1; }
    noiseCache.set(ctx, buf);
    return buf;
  }

  function applyGain(param, g, t0, level, holdFor) {
    var floor = 0.0001, pk = Math.max(floor, g.peak * level), a = Math.max(0.001, g.attack);
    param.setValueAtTime(floor, t0);
    param.exponentialRampToValueAtTime(pk, t0 + a);
    if (isNum(g.sustain)) { // ADSR for pitched voices
      var sus = Math.max(floor, pk * g.sustain);
      param.exponentialRampToValueAtTime(sus, t0 + a + g.decay);
      var tEnd = t0 + Math.max(holdFor || 0, a + g.decay);
      param.setValueAtTime(sus, tEnd);
      param.exponentialRampToValueAtTime(floor, tEnd + (g.release || 0.05));
      return tEnd + (g.release || 0.05);
    }
    param.exponentialRampToValueAtTime(floor, t0 + a + g.decay);
    return t0 + a + g.decay;
  }

  /** Turn a VoiceSpec into nodes feeding `dest`, starting at audio time `when`. Returns the end time. */
  function renderVoice(ctx, spec, when, dest) {
    var end = when;
    spec.layers.forEach(function (L) {
      var g = ctx.createGain(), src, last;
      if (L.type === "osc") {
        src = ctx.createOscillator();
        src.type = L.wave;
        src.frequency.setValueAtTime(L.f0, when);
        if (L.f1 !== L.f0) src.frequency.exponentialRampToValueAtTime(Math.max(1, L.f1), when + L.fTime);
      } else {
        src = ctx.createBufferSource();
        src.buffer = noiseBuffer(ctx);
        src.loop = true;
      }
      last = src;
      if (L.filter) {
        var f = ctx.createBiquadFilter();
        f.type = L.filter.type; f.frequency.value = L.filter.freq; f.Q.value = L.filter.q;
        last.connect(f); last = f;
      }
      last.connect(g); g.connect(dest);
      var e = applyGain(g.gain, L.gain, when, spec.level, L.hold);
      src.start(when);
      src.stop(e + 0.02);
      end = Math.max(end, e);
    });
    return end;
  }

  // ------------------------------------------------------------------ planning & scheduling
  function loopSeconds(score) {
    return score.bars * beatsPerBar(score) * (60 / score.tempo_bpm);
  }

  /** Flat, time-sorted events of one loop: [{t, track, note}] (notes at/after the loop end are dropped). */
  function planLoop(score) {
    var L = loopSeconds(score), ev = [];
    score.tracks.forEach(function (tr, ti) {
      tr.notes.forEach(function (n) { if (n.start < L) ev.push({ t: n.start, track: ti, note: n }); });
    });
    ev.sort(function (a, b) { return a.t - b.t || a.track - b.track; });
    return { loopSeconds: L, events: ev };
  }

  // Zero-latency soft clipper. (A DynamicsCompressorNode has a fixed ~6 ms internal lookahead:
  // as a master limiter it delayed every hit by 5.6 ms, measured against the original.)
  var softClipCurve = (function () {
    var n = 2048, c = new Float32Array(n), k = 1.25, norm = Math.tanh(k);
    for (var i = 0; i < n; i++) { var x = (i / (n - 1)) * 2 - 1; c[i] = Math.tanh(k * x) / norm; }
    return c;
  })();

  function makeMaster(ctx, score) {
    var master = ctx.createGain(); master.gain.value = 0.8;
    var clip = ctx.createWaveShaper(); clip.curve = softClipCurve; clip.oversample = "none";
    master.connect(clip); clip.connect(ctx.destination);
    var trackGains = score.tracks.map(function () { var g = ctx.createGain(); g.connect(master); return g; });
    return { master: master, trackGains: trackGains };
  }

  function scheduleNote(ctx, score, bus, ev, when) {
    var tr = score.tracks[ev.track];
    var spec = VOICES[tr.voice]({ pitch: ev.note.pitch, vel: ev.note.vel, dur: ev.note.dur });
    return renderVoice(ctx, spec, when, bus.trackGains[ev.track]);
  }

  /** Render `loops` repetitions (plus tails) on an OfflineAudioContext; resolves to an AudioBuffer. */
  function renderOffline(ctx, score, opts) {
    opts = opts || {};
    var loops = opts.loops || 1, plan = planLoop(score), bus = makeMaster(ctx, score);
    for (var c = 0; c < loops; c++) {
      plan.events.forEach(function (ev) { scheduleNote(ctx, score, bus, ev, c * plan.loopSeconds + ev.t); });
    }
    return ctx.startRendering();
  }

  /** Live player: a short timer schedules ahead against the audio clock (setInterval alone is too jittery). */
  function createPlayer(ctx, score, opts) {
    opts = opts || {};
    var lookahead = opts.lookahead || 0.12, tick = opts.tick || 25;
    var plan = planLoop(score), bus = makeMaster(ctx, score);
    var timer = null, cycle = 0, idx = 0, t0 = 0, playing = false;
    function pump() {
      if (!plan.events.length) return;
      var horizon = ctx.currentTime + lookahead;
      while (true) {
        var ev = plan.events[idx], when = t0 + cycle * plan.loopSeconds + ev.t;
        if (when > horizon) break;
        if (when >= ctx.currentTime - 0.01) scheduleNote(ctx, score, bus, ev, Math.max(when, ctx.currentTime));
        idx++;
        if (idx >= plan.events.length) { idx = 0; cycle++; if (!opts.loop && opts.loop !== undefined) { api.stop(); return; } }
      }
    }
    var api = {
      loopSeconds: plan.loopSeconds,
      start: function () {
        if (playing) return;
        if (ctx.resume) ctx.resume();
        playing = true; cycle = 0; idx = 0; t0 = ctx.currentTime + 0.08;
        pump(); timer = setInterval(pump, tick);
      },
      stop: function () { playing = false; if (timer) clearInterval(timer); timer = null; },
      isPlaying: function () { return playing; },
      setTrackGain: function (name, g) {
        score.tracks.forEach(function (t, i) { if (t.name === name) bus.trackGains[i].gain.value = clamp(g, 0, 1.5); });
      },
    };
    return api;
  }

  return { decodeScore: decodeScore, beatsPerBar: beatsPerBar, VOICES: VOICES, voice: voice, midiHz: midiHz,
    renderVoice: renderVoice, loopSeconds: loopSeconds, planLoop: planLoop, renderOffline: renderOffline, createPlayer: createPlayer, LIMITS: LIMITS };
});
