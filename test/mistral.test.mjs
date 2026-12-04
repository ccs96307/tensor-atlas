import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';

import { models } from '../dist/models.mjs';
import { restoreSnapshot } from '../dist/trace.mjs';

const fixture = JSON.parse(await readFile(new URL('../dist/mistral-pytorch-example.json', import.meta.url)));

test('Mistral restores each layer’s actual window mask and attention probabilities', () => {
  const { model, inputs, ids, trace } = restoreSnapshot(models, fixture);
  assert.equal(model.steps.length, 34);
  assert.equal(inputs.slidingWindow, 6);
  assert(ids.length > inputs.slidingWindow);
  for (let layer = 1; layer <= 3; layer++) {
    const mask = trace['d' + layer + '-mask'];
    const attention = trace['d' + layer + '-attn'];
    assert.deepEqual(mask.dims, [1, 1, ids.length, ids.length]);
    assert.equal(mask.capture.line, 111);
    assert.equal(attention.windowMask, mask.rows);
    for (const query of [0, 5, 6, 9, ids.length - 1]) {
      const row = mask.rows[query];
      const first = Math.max(0, query - 5);
      assert.deepEqual(row.flatMap((value, i) => value === 0 ? [i] : []),
        Array.from({ length: query - first + 1 }, (_, i) => first + i));
      for (const { rows } of attention.variants) {
        assert(rows[query].slice(first, query + 1).every(weight => weight > 0));
        assert(rows[query].slice(0, first).every(weight => weight === 0));
        assert(rows[query].slice(query + 1).every(weight => weight === 0));
      }
    }
    assert.deepEqual(trace['d' + layer + '-qkv'].variants[1].dims, [1, 2, ids.length, 8]);
  }
});

test('Mistral rejects imported windows, masks and weights that disagree with the trace', () => {
  function mutate(update, expected) {
    const copy = structuredClone(fixture);
    update(copy, id => copy.steps.find(step => step.id === id));
    assert.throws(() => restoreSnapshot(models, copy), expected);
  }
  mutate(s => { s.inputs.slidingWindow = 0; }, /Invalid trace inputs/);
  mutate(s => { s.inputs.slidingWindow = 5; }, /configured sliding window/);
  mutate((_, step) => { step('d3-mask').values[9][3] = 0; }, /configured sliding window/);
  mutate((_, step) => { step('d2-attn').variants[1].values[9][3] = 0.01; }, /captured mask/);
});
