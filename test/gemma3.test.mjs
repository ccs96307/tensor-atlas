import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';

import { modelTopology } from '../dist/model-map.mjs';
import { models } from '../dist/models.mjs';
import { restoreSnapshot } from '../dist/trace.mjs';

const fixture = JSON.parse(await readFile(new URL('../dist/gemma3-pytorch-example.json', import.meta.url)));

test('Gemma 3 restores SigLIP, projection and the exact multimodal decoder input', () => {
  const { model, ids, trace } = restoreSnapshot(models, fixture);
  assert.equal(model.steps.length, 60);
  assert.deepEqual(ids.slice(0, 5), [0, 259, 259, 259, 259]);
  assert.deepEqual(trace['patch-embed'].dims, [1, 24, 4, 4]);
  assert.equal(trace['v2-attn'].capture.file, 'siglip');
  assert.equal(trace['v2-attn'].variants[3].rows.length, 16);
  assert.deepEqual(trace['vision-pool'].dims, [1, 24, 2, 2]);
  assert.deepEqual(trace.project.dims, [1, 4, 32]);
  assert(trace.project.rows.some(row => row.some(value => value !== 0)));
  assert.deepEqual(trace.fusion.rows.slice(1, 5), trace.project.rows);
  assert.deepEqual(modelTopology(model).lanes[2].keys, ['fusion', 'd1', 'd2', 'd3', 'd4', 'd5', 'd6', 'output']);
});

test('Gemma 3 image tokens are bidirectional and global text can see older image tokens', () => {
  const { trace } = restoreSnapshot(models, fixture);
  const keys = (step, q) => trace[step].rows[q].flatMap((value, k) => value === 0 ? [k] : []);
  assert.deepEqual(keys('d5-mask', 1), [0, 1, 2, 3, 4]);
  assert.deepEqual(keys('d6-mask', 1), [0, 1, 2, 3, 4]);
  assert.deepEqual(keys('d5-mask', 10), [5, 6, 7, 8, 9, 10]);
  assert.deepEqual(keys('d6-mask', 10), [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
  assert.equal(trace['d5-attn'].variants[0].rows[10][1], 0);
  assert(trace['d6-attn'].variants[0].rows[10][1] > 0);
  assert(trace['d6-attn'].variants[0].rows[1][4] > 0);
});

test('Gemma 3 rejects inconsistent block masks, projection and vision provenance', () => {
  function corrupt(mutate, error) {
    const copy = structuredClone(fixture);
    mutate(copy, id => copy.steps.find(step => step.id === id));
    assert.throws(() => restoreSnapshot(models, copy), error);
  }
  corrupt(s => { s.runtime.visionSourceSha256 = ''; }, /source version/);
  corrupt(s => { s.inputs.layerTypes.reverse(); }, /trace inputs/);
  corrupt((_, step) => { step('image-block').values[0][4] = -1; }, /image block/);
  corrupt((_, step) => { step('project').values[0][0] = 0; }, /fusion/);
  corrupt((_, step) => { step('d6-mask').values[1][4] = -3.4028234663852886e38; }, /mask does not match/);
});
