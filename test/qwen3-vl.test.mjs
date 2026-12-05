import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';

import { modelTopology } from '../dist/model-map.mjs';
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
  assert.deepEqual([0, 1, 2, 3, 4, 5, 6, 7].map(rasterPatch), [0, 1, 4, 5, 2, 3, 6, 7]);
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
