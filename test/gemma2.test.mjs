import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';

import { models } from '../dist/models.mjs';
import { restoreSnapshot } from '../dist/trace.mjs';

const fixture = JSON.parse(await readFile(new URL('../dist/gemma2-pytorch-example.json', import.meta.url)));

test('Gemma 2 pairs the captured local and global masks for the same query', () => {
  const { model, inputs, trace } = restoreSnapshot(models, fixture);
  assert.equal(model.steps.length, 57);
  assert.deepEqual(inputs.layerTypes, ['sliding_attention', 'full_attention', 'sliding_attention', 'full_attention']);
  const keys = id => trace[id].rows[9].flatMap((value, index) => value === 0 ? [index] : []);
  for (const [local, global] of [[1, 2], [3, 4]]) {
    assert.equal(model.groups.find(group => group.key === 'd' + local).compareWith, 'd' + global);
    assert.deepEqual(keys('d' + local + '-mask'), [4, 5, 6, 7, 8, 9]);
    assert.deepEqual(keys('d' + global + '-mask'), [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
    assert.equal(trace['d' + local + '-attn'].variants[3].rows[9][0], 0);
    assert(trace['d' + global + '-attn'].variants[3].rows[9][0] > 0);
    assert.equal(trace['d' + global + '-attn'].variants[3].rows[9][10], 0);
    assert.equal(trace['d' + global + '-mask'].capture.line, 200);
  }
  assert.equal(trace.head.capture.line, 523);
});

test('Gemma 2 rejects mismatched layer schedules, masks, and soft-cap captures', () => {
  const corrupt = (mutate, reason) => {
    const snapshot = structuredClone(fixture);
    mutate(snapshot, id => snapshot.steps.find(step => step.id === id));
    assert.throws(() => restoreSnapshot(models, snapshot), reason);
  };
  corrupt(s => { s.inputs.layerTypes[1] = 'sliding_attention'; }, /layer order/);
  corrupt((_, step) => { step('d2-mask').values[9][0] = -3.4028234663852886e38; }, /configured causal mask/);
  corrupt((_, step) => { step('d2-attn').variants[3].values[9][0] += 0.1; }, /captured mask/);
  corrupt((_, step) => { step('d2-softcap').variants[3].values[9][0] += 0.1; }, /soft-capped attention scores/);
  corrupt((_, step) => { step('head').values[0][0] += 1; }, /final soft cap/);
});
