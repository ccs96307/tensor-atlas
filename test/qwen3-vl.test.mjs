import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';

import { modelTopology } from '../dist/model-map.mjs';
import { operationExample, operationMath } from '../dist/flow-math.mjs';
import { models } from '../dist/models.mjs';
import { rasterPatch } from '../dist/qwen3-vl.mjs';
import { restoreSnapshot } from '../dist/trace.mjs';

const fixture = JSON.parse(await readFile(new URL('../dist/qwen3_vl-pytorch-example.json', import.meta.url)));

test('Qwen3-VL restores the terminal image merger, multimodal positions and three DeepStack additions', () => {
  const { model, trace, ids } = restoreSnapshot(models, fixture);
  assert.equal(model.steps.length, 40);
  assert.deepEqual(modelTopology(model).lanes[0].keys, ['image', 'v1', 'v2', 'v3', 'projector']);
  assert.deepEqual(ids.slice(0, 5), [0, 259, 259, 259, 259]);
  assert.deepEqual(trace.pixels.dims, [16, 96]);
  assert.deepEqual([0, 1, 2, 3, 4, 5, 6, 7].map(index => rasterPatch(index)), [0, 1, 4, 5, 2, 3, 6, 7]);
  assert.deepEqual(trace.fusion.rows.slice(1, 5), trace.project.rows);
  assert.deepEqual(trace.mrope.rows.map(row => row.slice(1, 5)), [[1, 1, 1, 1], [1, 1, 2, 2], [1, 2, 1, 2]]);
  for (const link of model.deepstackLinks) {
    const [after, before, addend] = trace[link.step].variants;
    assert.deepEqual(addend.rows, trace['v' + link.vision + '-deepstack'].rows);
    assert.notDeepEqual(after.rows.slice(1, 5), before.rows.slice(1, 5));
    assert.deepEqual(after.rows.slice(5), before.rows.slice(5));
    assert.equal(trace[link.step].capture.line, 847);
  }
  assert.equal(trace['d4-inject'], undefined);
  assert.equal(trace['v3-attn'].variants[3].rows[0].length, 16);
  assert.equal(trace['d4-attn'].variants[3].rows[0][5], 0);
});

test('Qwen3-VL rejects corrupt image slots, positions and DeepStack values', () => {
  function corrupt(mutate, error) {
    const copy = structuredClone(fixture);
    mutate(copy, id => copy.steps.find(step => step.id === id));
    assert.throws(() => restoreSnapshot(models, copy), error);
  }
  corrupt(s => { s.inputs.image.rgb[0] ^= 255; }, /patches do not match/);
  corrupt((_, step) => { step('fusion').values[1][0] += 1; }, /fusion/);
  corrupt((_, step) => { step('mrope').values[2][4]++; }, /positions/);
  corrupt((_, step) => { step('d2-inject').variants[2].values[0][0] += 1; }, /DeepStack addition/);
});

const video = JSON.parse(await readFile(new URL('../dist/qwen3_vl-video-pytorch-example.json', import.meta.url)));

test('Qwen3-VL explains every image and video step with the correct branch sources', () => {
  for (const snapshot of [fixture, video]) {
    const { model, trace } = restoreSnapshot(models, snapshot);
    const media = model.config.media;
    const byId = new Map(model.steps.map(step => [step.id, step]));
    const math = id => operationMath(model, byId.get(id));
    const sources = id => math(id).inputs.map(([, key]) => key);
    const seen = new Set();
    for (const step of model.steps) {
      assert(math(step.id)?.math, step.id);
      for (const source of sources(step.id)) {
        if (source) assert(seen.has(source), step.id + ' needs ' + source);
      }
      seen.add(step.id);
    }
    assert.deepEqual(sources('v1-attn'), ['vision-pos', media + '-grid']);
    assert.deepEqual(sources('v2-out'), ['v1-out', 'v2-attn']);
    assert.deepEqual(sources('d1-norm'), ['fusion']);
    assert.deepEqual(sources('d4-norm'), ['d3-inject']);
    assert.deepEqual(sources('d4-out'), ['d3-inject', 'd4-attn', 'd4-norm', 'd4-mlp']);
    assert.deepEqual(sources('norm'), ['d4-out']);
    assert.deepEqual(sources('head'), ['norm']);
    assert.match(math('v1-attn').note, media === 'video' ? /8 × 8/ : /16 patches/);
    const position = trace[media + '-mask'].rows.findIndex(row => row[0]);
    const sample = operationExample(model, byId.get('d1-inject'), trace);
    assert(sample.includes('[' + position + ', 0]'));
    assert(sample.includes(trace['d1-inject'].rows[position][0].toFixed(5)));
  }
});

test('Qwen3-VL restores two temporal groups, time coordinates and video-only DeepStack additions', () => {
  const { model, trace, ids, inputs } = restoreSnapshot(models, video);
  const slots = ids.flatMap((id, i) => id === 260 ? [i] : []);
  assert.equal(model.config.media, 'video');
  assert.deepEqual(inputs.video.timestampsMs, [0, 1000, 2000, 3000]);
  assert.deepEqual(trace['video-grid'].rows, [[2, 2, 4]]);
  assert.deepEqual(trace.pixels.variants.map(view => view.label), ['Frame 1', 'Frame 2', 'Frame 3', 'Frame 4']);
  assert.deepEqual(trace['v1-attn'].variants.map(view => view.dims), Array(8).fill([8, 8]));
  assert.equal(trace['v1-attn'].variants[4].label, 'Group 2 · H1');
  assert.deepEqual(slots, [15, 16, 32, 33]);
  assert.deepEqual(slots.map(i => trace.mrope.rows[0][i]), [15, 15, 32, 32]);
  assert.deepEqual(slots.map(i => trace.fusion.rows[i]), trace.project.rows);
  for (const { step } of model.deepstackLinks) {
    const [after, before] = trace[step].variants;
    assert.notDeepEqual(after.rows[32], before.rows[32]);
    assert.deepEqual(after.rows[31], before.rows[31]);
  }
});

test('Qwen3-VL rejects inconsistent video frame times, packed inputs or second-group slots', () => {
  function corrupt(mutate, error) {
    const copy = structuredClone(video);
    mutate(copy, id => copy.steps.find(step => step.id === id));
    assert.throws(() => restoreSnapshot(models, copy), error);
  }
  corrupt(s => { s.inputs.video.timestampsMs[3] = 3900; }, /input IDs/);
  corrupt(s => { s.inputs.video.frames[3][0] ^= 255; }, /input media/);
  corrupt((_, step) => { step('mrope').values[0][33]++; }, /multimodal positions/);
  corrupt((_, step) => { step('d3-inject').values[33][0] += 1; }, /DeepStack addition/);
});
