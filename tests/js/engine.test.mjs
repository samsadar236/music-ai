// Node tests for the pure parts of web/engine.js (no Web Audio needed).
import test from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";
const E = createRequire(import.meta.url)("../../web/engine.js");

const good = (over = {}) => ({ tempo_bpm: 120, time_signature: "4/4", bars: 4,
  tracks: [{ name: "drums", voice: "kit808", notes: [{ start: 0, dur: 0.1, pitch: 36, vel: 100 }] }], ...over });

test("decodeScore accepts a valid score unchanged", () => {
  const r = E.decodeScore(JSON.stringify(good()));
  assert.equal(r.ok, true);
  assert.equal(r.score.tempo_bpm, 120);
  assert.equal(r.score.tracks[0].notes[0].pitch, 36);
  assert.deepEqual(r.warnings, []);
});

test("decodeScore rejects things that are not scores", () => {
  for (const bad of ["not json", "{", "[]", "42", "null", '{"tempo_bpm":120}', '{"tracks":"x"}', { tracks: {} }, null, undefined, 7]) {
    const r = E.decodeScore(bad);
    assert.equal(r.ok, false, JSON.stringify(bad));
    assert.ok(r.error);
  }
});

test("decodeScore rejects a score with no readable tracks", () => {
  const r = E.decodeScore({ tempo_bpm: 120, tracks: [null, { notes: "x" }, 5] });
  assert.equal(r.ok, false);
  assert.match(r.error, /no readable tracks/);
});

test("decodeScore clamps and fills defaults instead of trusting input", () => {
  const r = E.decodeScore({ tempo_bpm: 99999, bars: 5000, time_signature: "<script>", tracks: [
    { name: "x".repeat(500), voice: "evil()", notes: [{ start: 1, dur: 9999, pitch: 400, vel: -5 }, { start: -1, pitch: 40 }, { start: "a", pitch: 40 }, null, { start: 2, pitch: NaN }, { start: Infinity, pitch: 40 }] }] });
  assert.equal(r.ok, true);
  const s = r.score;
  assert.equal(s.tempo_bpm, 300); assert.equal(s.bars, 64); assert.equal(s.time_signature, "4/4");
  assert.equal(s.tracks[0].name.length, 32);
  assert.ok(E.VOICES[s.tracks[0].voice], "unknown voice replaced by a real one");
  assert.deepEqual(s.tracks[0].notes, [{ start: 1, dur: 30, pitch: 127, vel: 1 }]);
  assert.ok(r.warnings.some((w) => /dropped 5 unreadable notes/.test(w)));
});

test("decodeScore keeps only known fields (no prototype pollution, no passthrough)", () => {
  const evil = JSON.parse('{"tempo_bpm":120,"bars":2,"__proto__":{"polluted":1},"onload":"alert(1)","tracks":[{"name":"a","voice":"kit808","notes":[{"start":0,"pitch":36,"fn":"x"}],"html":"<img>"}]}');
  const r = E.decodeScore(evil);
  assert.equal(r.ok, true);
  assert.equal(({}).polluted, undefined);
  assert.deepEqual(Object.keys(r.score).sort(), ["bars", "time_signature", "tempo_bpm", "tracks"].sort());
  assert.deepEqual(Object.keys(r.score.tracks[0]).sort(), ["name", "notes", "voice"]);
  assert.deepEqual(Object.keys(r.score.tracks[0].notes[0]).sort(), ["dur", "pitch", "start", "vel"]);
});

test("decodeScore caps track and note counts", () => {
  const tracks = Array.from({ length: 40 }, (_, i) => ({ name: "t" + i, voice: "pluck", notes: Array.from({ length: 6000 }, (_, k) => ({ start: k * 0.01, pitch: 60 })) }));
  const r = E.decodeScore({ tempo_bpm: 120, bars: 4, tracks });
  assert.equal(r.score.tracks.length, E.LIMITS.tracks);
  assert.equal(r.score.tracks[0].notes.length, E.LIMITS.notes);
});

test("voices are pure data: JSON round-trips, finite numbers, no functions", () => {
  for (const name of Object.keys(E.VOICES)) {
    for (let pitch = 0; pitch <= 127; pitch += 1) {
      const spec = E.voice(name, { pitch, vel: 100, dur: 0.3 });
      assert.deepEqual(JSON.parse(JSON.stringify(spec)), spec, name);
      const walk = (o) => { for (const v of Object.values(o)) { assert.notEqual(typeof v, "function"); if (typeof v === "number") assert.ok(Number.isFinite(v), `${name}/${pitch}`); else if (v && typeof v === "object") walk(v); } };
      walk(spec);
      assert.ok(spec.layers.length >= 1 && spec.dur > 0 && spec.level > 0);
    }
  }
});

test("velocity scales a voice's level monotonically", () => {
  for (const [name, pitch] of [["kit808", 36], ["kit808", 38], ["kit808", 42], ["saw_bass", 40]]) {
    const lv = [20, 60, 100, 127].map((vel) => E.voice(name, { pitch, vel, dur: 0.3 }).level);
    assert.deepEqual([...lv].sort((a, b) => a - b), lv);
  }
});

test("GM drum map picks the right voice kinds", () => {
  const kind = (p) => E.voice("kit808", { pitch: p, vel: 100 });
  assert.equal(kind(36).layers[0].wave, "sine");            // kick: sine with pitch drop
  assert.ok(kind(36).layers[0].f1 < kind(36).layers[0].f0);
  assert.equal(kind(42).layers.filter((l) => l.wave === "square").length, 6); // hat: inharmonic squares
  assert.ok(kind(46).dur > kind(42).dur);                    // open hat rings longer
});

test("planLoop: loop length, ordering, and notes beyond the loop are dropped", () => {
  const s = E.decodeScore(good({ bars: 2, tracks: [
    { name: "a", voice: "kit808", notes: [{ start: 3.9, pitch: 38 }, { start: 0, pitch: 36 }, { start: 4.0, pitch: 36 }, { start: 9, pitch: 36 }] },
    { name: "b", voice: "saw_bass", notes: [{ start: 1, pitch: 40 }] }] })).score;
  const p = E.planLoop(s);
  assert.equal(p.loopSeconds, 4); // 2 bars x 4 beats x 0.5 s
  assert.deepEqual(p.events.map((e) => e.t), [0, 1, 3.9]);
});

test("beatsPerBar: simple meters use the numerator, compound meters the dotted-quarter pulse", () => {
  const bpb = (ts) => E.beatsPerBar({ time_signature: ts });
  assert.deepEqual(["4/4", "3/4", "5/4", "2/4", "6/8", "9/8", "12/8", "7/8"].map(bpb), [4, 3, 5, 2, 2, 3, 4, 7]);
  assert.equal(E.beatsPerBar({ time_signature: "6/8", beats_per_bar: 6 }), 6); // an explicit value wins
  assert.equal(E.loopSeconds({ bars: 4, tempo_bpm: 90, time_signature: "6/8" }), 4 * 2 * (60 / 90));
});

// ---- fake Web Audio, enough to see WHEN things are scheduled
function fakeCtx() {
  const log = { starts: [], stops: [], nodes: 0 };
  const param = () => ({ value: 0, setValueAtTime() {}, exponentialRampToValueAtTime() {} });
  const node = (extra = {}) => { log.nodes++; return { connect() {}, ...extra }; };
  const ctx = {
    sampleRate: 44100, currentTime: 0, destination: {},
    createGain: () => node({ gain: param() }),
    createOscillator: () => node({ frequency: param(), start(t) { log.starts.push(t); }, stop(t) { log.stops.push(t); } }),
    createBufferSource: () => node({ start(t) { log.starts.push(t); }, stop(t) { log.stops.push(t); } }),
    createBiquadFilter: () => node({ frequency: param(), Q: param() }),
    createWaveShaper: () => node({}),
    createBuffer: (c, n) => ({ getChannelData: () => new Float32Array(n) }),
    resume() {},
  };
  return { ctx, log };
}

test("renderVoice starts every layer at the requested audio time and ends after it", () => {
  const { ctx, log } = fakeCtx();
  const end = E.renderVoice(ctx, E.voice("kit808", { pitch: 36, vel: 100 }), 1.25, ctx.destination);
  assert.ok(log.starts.length >= 2 && log.starts.every((t) => t === 1.25));
  assert.ok(end > 1.25 && log.stops.every((t) => t > 1.25));
});

test("player schedules ahead of the audio clock, in order, and wraps seamlessly at the loop point", () => {
  const { ctx, log } = fakeCtx();
  const score = E.decodeScore({ tempo_bpm: 120, bars: 1, tracks: [{ name: "d", voice: "kit808", notes: [{ start: 0, pitch: 36 }, { start: 1, pitch: 38 }] }] }).score; // loop = 2 s
  let tick; const realSet = globalThis.setInterval, realClear = globalThis.clearInterval;
  globalThis.setInterval = (fn) => { tick = fn; return 1; }; globalThis.clearInterval = () => {};
  try {
    const p = E.createPlayer(ctx, score, { loop: true });
    p.start(); // t0 = 0.08
    const first = (t) => log.starts.filter((s) => Math.abs(s - t) < 1e-9).length;
    assert.ok(first(0.08) >= 1, "first note scheduled at start + 0.08 s");
    assert.equal(first(1.08), 0, "a note 1 s ahead is NOT scheduled yet (lookahead only)");
    for (let t = 0; t <= 6; t += 0.025) { ctx.currentTime = t; tick(); }
    for (const when of [0.08, 1.08, 2.08, 3.08, 4.08, 5.08]) assert.ok(first(when) >= 1, "scheduled at " + when);
    const kicks = log.starts.filter((s) => Math.abs(s - 0.08) < 1e-9 || Math.abs(s - 2.08) < 1e-9);
    p.stop();
    assert.equal(p.isPlaying(), false);
    assert.ok(kicks.length >= 2);
  } finally { globalThis.setInterval = realSet; globalThis.clearInterval = realClear; }
});
