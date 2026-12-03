import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';

import { filterIndex } from '../dist/architecture-index.mjs';
import { modelTopology } from '../dist/model-map.mjs';
import { models } from '../dist/models.mjs';
import { restoreSnapshot } from '../dist/trace.mjs';

for (const [id, count, operation, line] of [
  ['qwen3', 20, 'd1-qkv', 201],
  ['kimi_k2', 22, 'd2-router', 142],
  ['glm', 20, 'd1-rope', 196],
]) {
  test(id + ' trace matches the explorer topology and exact source', async () => {
    const snapshot = JSON.parse(await readFile(new URL('../dist/' + id + '-pytorch-example.json', import.meta.url)));
    const { model, trace } = restoreSnapshot(models, snapshot);
    assert.equal(model.id, id);
    assert.equal(model.steps.length, count);
    assert.deepEqual(Object.keys(trace), model.steps.map(step => step.id));
    assert.deepEqual(modelTopology(model).lanes.flatMap(lane => lane.keys), model.groups.map(group => group.key));
    assert.equal(trace[operation].capture.line, line);
    assert(trace[operation].variants.length >= 2);
  });
}

test('CLM search resolves the causal language modeling task', () => {
  const registered = [{ id: 'qwen3', tasks: ['causal lm'], config: 'Qwen3Config', classes: [] },
    { id: 'vit', tasks: ['image classification'], config: 'ViTConfig', classes: [] }];
  assert.deepEqual(filterIndex(registered, { query: 'CLM' }).map(model => model.id), ['qwen3']);
  assert.deepEqual(filterIndex(registered, { family: 'Causal language modeling (CLM)' }).map(model => model.id), ['qwen3']);
});
