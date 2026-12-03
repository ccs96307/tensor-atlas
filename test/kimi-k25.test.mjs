import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';

import { models } from '../dist/models.mjs';
import { modelTopology } from '../dist/model-map.mjs';
import { restoreSnapshot } from '../dist/trace.mjs';

const fixture = JSON.parse(await readFile(new URL('../dist/kimi_k25-pytorch-example.json', import.meta.url)));

test('Kimi K2.5 preserves the actual image and text branches and the joined decoder input', () => {
  const { model, trace, ids, inputs } = restoreSnapshot(models, fixture);
  assert.equal(model.steps.length, 25);
  assert.deepEqual(modelTopology(model).lanes.map(lane => lane.keys), [
    ['image', 'v1', 'v2', 'projector'], ['text'], ['fusion', 'd1', 'd2', 'output'],
  ]);
  assert.deepEqual(ids.slice(0, 5), [0, 259, 259, 259, 259]);
  assert.equal(inputs.image.rgb.length, 768);
  assert.deepEqual(trace.pixels.dims, [16, 3, 4, 4]);
  assert.deepEqual(trace['vision-merge'].dims, [4, 4, 32]);
  assert.deepEqual(trace.project.dims, [4, 1, 32]);
  assert.deepEqual(trace.fusion.rows.slice(1, 5), trace.project.rows);
  assert.deepEqual(trace.fusion.rows.slice(5), trace.embed.rows.slice(5));
  assert.equal(trace['v1-attn'].causal, false);
  assert.equal(trace['v1-attn'].variants[0].capture.file, 'kimi');
  assert.equal(trace['d1-attn'].causal, true);
  assert.equal(trace['d1-attn'].variants[0].capture.file, 'text');
  assert(trace['d2-router'].routes[0].every(route => route.weight > 1));
  assert.equal(trace.head.dims.at(-1), 260);
});

test('Kimi K2.5 rejects mismatched inputs, routing and upstream provenance', () => {
  const corrupt = (modify, message) => {
    const snapshot = structuredClone(fixture);
    const step = id => snapshot.steps.find(item => item.id === id);
    modify(snapshot, step);
    assert.throws(() => restoreSnapshot(models, snapshot), message);
  };
  corrupt(s => { s.runtime.textSourceSha256 = s.runtime.sourceSha256; }, /runtime or source/);
  corrupt((_, step) => { step('d1-attn').variants[0].capture.file = 'kimi'; }, /provenance/);
  corrupt((_, step) => { step('d2-router').routes[0][0].weight = 0; }, /router tensors/);
  corrupt((_, step) => { step('image-mask').values[1][0] = false; }, /fusion/);
  corrupt(s => { s.inputs.image.rgb[0] = 255 - s.inputs.image.rgb[0]; }, /input image/);
  corrupt(s => { s.tokens[1] = 0; }, /input IDs/);
});
