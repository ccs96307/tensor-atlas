import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';

import { models } from '../dist/models.mjs';
import { restoreSnapshot } from '../dist/trace.mjs';

async function fixture(id) {
  return JSON.parse(await readFile(new URL('../dist/' + id + '-pytorch-example.json', import.meta.url)));
}

test('BERT restores both sides of attention and no next-token predictions', async () => {
  const { trace, top } = restoreSnapshot(models, await fixture('bert'));
  assert.equal(trace.tokens.tokens.at(0), 259);
  assert.equal(trace.tokens.tokens.at(-1), 260);
  assert.equal(trace['e1-attn'].causal, false);
  assert(trace['e1-attn'].variants[0].rows[0][1] > 0);
  assert.deepEqual(top, []);
});

test('T5 keeps source/prefix tokens, bias, and cross-attention shapes distinct', async () => {
  const data = await fixture('t5');
  const { trace } = restoreSnapshot(models, data);
  assert.equal(trace['dec-tokens'].tokens.length, 3);
  assert.deepEqual(trace['d1-cross-attn'].dims, [1, 4, 3, 14]);
  assert.deepEqual(trace['d1-cross-qkv'].variants.map(view => view.dims[2]), [3, 14, 14]);
  assert.equal(trace['d1-cross-attn'].causal, false);
  assert.equal(trace['d1-attn'].causal, true);
  assert.deepEqual(trace['d1-bias'].variants[0].rows, trace['d2-bias'].variants[0].rows);
  data.inputs.decoderPrefix = 'Different';
  assert.throws(() => restoreSnapshot(models, data), /captured tensor|trace tokens/i);
});

test('Mixtral and Qwen2 restore actual PyTorch routes and source anchors', async () => {
  const { trace } = restoreSnapshot(models, await fixture('mixtral'));
  const router = trace['d1-router'];
  assert.equal(router.capture.line, 114);
  for (const row of router.routes) {
    assert.equal(row.length, 2);
    assert(Math.abs(row.reduce((sum, route) => sum + route.weight, 0) - 1) < 1e-6);
  }
  const qwen = restoreSnapshot(models, await fixture('qwen2'));
  assert.equal(qwen.trace['d1-qkv'].variants[0].capture.line, 154);
  assert.equal(qwen.trace['d1-rope'].capture.line, 159);
});
