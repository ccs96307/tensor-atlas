import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { models } from '../dist/models.mjs';
import { restoreSnapshot, maxTraceBytes } from '../dist/trace.mjs';
import { operationMath, operationExample } from '../dist/flow-math.mjs';
import { layers } from '../dist/gemma4.mjs';

const raw = await readFile(new URL('../dist/gemma4-pytorch-example.json', import.meta.url));
const sample = JSON.parse(raw);
const restore = () => restoreSnapshot(models, sample);

test('Gemma 4 E2B IT: 35 layers, pretrained text pass, formulas with navigable dependencies', () => {
  const { model, trace, ids, top } = restore();
  assert(raw.length <= maxTraceBytes);
  assert.equal(model.steps.length, 635);
  assert.equal(ids[0], 2);
  assert.equal(top.length, 5);
  assert.equal(sample.runtime.weights, 'pretrained');
  assert.equal(sample.runtime.useCache, false);
  assert.equal(sample.runtime.checkpoint, 'google/gemma-4-E2B-it');
  assert.equal(sample.runtime.seed, undefined);
  assert.deepEqual(trace.embed.dims, [1, ids.length, 1536]);
  assert.deepEqual(trace.head.dims, [1, ids.length, 262144]);
  const seen = new Set();
  for (const step of model.steps) {
    const formula = operationMath(model, step);
    assert(formula.math && formula.output);
    for (const [,id] of formula.inputs) assert(seen.has(id), step.id + ' ← ' + id);
    assert(!seen.has(step.id));
    seen.add(step.id);
    const example = operationExample(model, step, trace);
    if (step.id.endsWith('-sum')) assert(example.includes('≈'));
  }
});

test('Each layer selects the right PLE slot and the last 20 reuse both original KV tensors', () => {
  const {trace, ids} = restore();
  const shared = layers.filter(layer => layer.source);
  assert.equal(shared.filter(layer => layer.source === 14).length, 16);
  assert.deepEqual(shared.filter(layer => layer.source === 15).map(layer => layer.number), [20,25,30,35]);
  for (const {number: i, source} of layers) {
    const d = key => trace['d' + i + '-' + key];
    assert.deepEqual(d('slice').dims, [1, ids.length, 256]);
    assert.deepEqual(d('slice').rows, d('ple').rows);
    assert.deepEqual(d('q').dims, [1, 8, ids.length, i % 5 ? 256 : 512]);
    assert.equal(d('attn').variants.length, 8);
    assert.equal(d('sum').dims[2], 1536);
    if (source) for (const key of ['k', 'v']) {
      assert.deepEqual(d(key).rows, trace['d' + source + '-' + key].rows);
      assert.equal(d(key).capture.line, 1214);
    }
  }
});

test('Reject altered provenance, KV routing, PLE and residual samples', () => {
  const changed = (object, field, value) => {
    const old = object[field];
    try { object[field] = value; assert.throws(restore); } finally { object[field] = old; }
  };
  changed(sample.runtime, 'checkpointSha256', '0'.repeat(64));
  changed(sample.runtime, 'weights', 'seeded-random');
  changed(sample.inputs.kvSources, 15, 15);
  for (const id of ['d16-k', 'd35-v', 'd20-ple', 'd1-product', 'd15-sum', 'd35-out']) {
    const row = sample.steps.find(step => step.id === id).values[0];
    changed(row, 0, row[0] + 1);
  }
});
