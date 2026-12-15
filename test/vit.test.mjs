import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';

import { modelTopology } from '../dist/model-map.mjs';
import { operationExample, operationMath } from '../dist/flow-math.mjs';
import { models } from '../dist/models.mjs';
import { restoreSnapshot } from '../dist/trace.mjs';

const fixture = JSON.parse(await readFile(new URL('../dist/vit-pytorch-example.json', import.meta.url)));

test('ViT derivations cover every recorded step and link the actual tensor producers', () => {
  const { model, trace } = restoreSnapshot(models, fixture);
  const steps = new Map(model.steps.map(step => [step.id, step]));
  const derivation = id => operationMath(model, steps.get(id));
  for (const step of steps.values()) {
    const math = derivation(step.id);
    assert(math?.math, step.id);
    for (const [, id] of math.inputs) {
      if (id) assert(steps.has(id) && trace[id], step.id + ' → ' + id);
    }
  }
  const sources = id => derivation(id).inputs.map(([, source]) => source).filter(Boolean);
  assert.deepEqual(sources('conv'), ['pixels']);
  assert.deepEqual(sources('patch-embed'), ['conv']);
  assert.deepEqual(sources('v1-attn-residual'), ['positions', 'v1-projection']);
  assert.deepEqual(sources('v2-projection'), ['v2-attn', 'v2-qkv']);
  assert.deepEqual(sources('v3-out'), ['v3-attn-residual', 'v3-fc2']);
  assert.deepEqual(sources('classification'), ['cls-readout']);
  assert.match(operationExample(model, steps.get('patch-embed'), trace), /token \[0,6,3\]/);
  assert.match(operationExample(model, steps.get('v2-attn'), trace), /row softmax .*captured/);
});

test('ViT restores image patches, full attention in every block, and classification output', () => {
  const { model, trace, ids, top } = restoreSnapshot(models, fixture);
  assert.equal(model.steps.length, 42);
  assert.equal(modelTopology(model).lanes[0].label, 'Image classification path');
  assert.deepEqual(ids, []);
  assert.deepEqual(trace.pixels.dims, [1, 3, 16, 16]);
  assert.equal(trace.patches.capture.kind, 'derived');
  assert.deepEqual(trace.patches.variants.map(x => x.label), ['Red', 'Green', 'Blue']);
  assert.deepEqual(trace.conv.dims, [1, 32, 4, 4]);
  assert.deepEqual(trace['patch-embed'].dims, [1, 16, 32]);
  assert.deepEqual(trace['cls-embed'].dims, [1, 17, 32]);
  for (let layer = 1; layer <= 3; layer++) {
    const group = 'v' + layer;
    assert.deepEqual(trace[group + '-qkv'].dims, [1, 4, 17, 8]);
    const { causal, variants } = trace[group + '-attn'];
    assert.equal(causal, false);
    assert.equal(variants.length, 4);
    assert(variants.every(head => head.rows.length === 17 && head.rows[0].length === 17 && head.rows[0][16] > 0));
    assert.deepEqual(trace[group + '-gelu'].dims, [1, 17, 64]);
    assert.deepEqual(trace[group + '-out'].dims, [1, 17, 32]);
  }
  assert.deepEqual(trace['cls-readout'].rows[0], trace.norm.rows[0]);
  assert.equal(top.length, 5);
  assert(Math.abs(top.reduce((sum, x) => sum + x.p, 0) - 1) < 1e-6);
});

test('ViT rejects captures inconsistent with their inputs, attention, provenance or classifier', () => {
  const mutate = (modify, reason) => {
    const snapshot = structuredClone(fixture);
    modify(snapshot, id => snapshot.steps.find(step => step.id === id));
    assert.throws(() => restoreSnapshot(models, snapshot), reason);
  };
  mutate(s => { s.inputs.image.rgb[0] ^= 255; }, /input image/);
  mutate(s => { s.tokens = [0]; }, /trace inputs/);
  mutate((_, step) => { step('patches').capture.kind = 'input'; }, /provenance/);
  mutate((_, step) => { step('v2-attn').variants[1].values[16][16] = 0; }, /attention does not match/);
  mutate((_, step) => { step('cls-readout').values[0][0] += 1; }, /CLS readout/);
  mutate(s => { s.output.classes[0].p = 0; }, /class probabilities/);
});
