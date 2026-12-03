import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';

import { models } from '../dist/models.mjs';
import { pytorchRuntime, restoreSnapshot } from '../dist/trace.mjs';

const capture = JSON.parse(await readFile(new URL('../dist/llama-pytorch-example.json', import.meta.url)));

test('the pinned PyTorch example restores all captured tensors and code locations', () => {
  assert.equal(capture.runtime.kind, pytorchRuntime);
  const restored = restoreSnapshot(models, capture);
  assert.equal(restored.model.id, 'llama');
  assert.equal(Object.keys(restored.trace).length, 36);
  const kv = restored.trace['1-qkv'].variants.find(view => view.label === 'K');
  assert.deepEqual(kv.dims, [1, 2, 14, 16]);
  assert.equal(kv.capture.line, 232);
  assert.equal(restored.trace['1-rope'].capture.line, 236);
  assert.equal(restored.trace['1-attn'].capture.line, 185);
  assert.equal(restored.trace['1-post'].capture.line, 301);
  assert.equal(restored.trace.head.capture.line, 569);
  assert.deepEqual(restored.trace.head.rows, capture.steps.at(-1).values);
  assert.deepEqual(restored.top, capture.output.nextTokens);
});

test('PyTorch import rejects a mismatched source or projected tensor', () => {
  const invalid = structuredClone(capture);
  invalid.runtime.sourceSha256 = '0'.repeat(64);
  assert.throws(() => restoreSnapshot(models, invalid), /runtime or source/);
  invalid.runtime.sourceSha256 = capture.runtime.sourceSha256;
  invalid.steps.find(step => step.id === '1-qkv').variants[1].shape = [1, 4, 14, 16];
  assert.throws(() => restoreSnapshot(models, invalid), /layout or provenance/);
});

test('PyTorch import rejects token IDs unrelated to the captured prompt', () => {
  const invalid = { ...capture, inputs: { source: 'Other capture' } };
  assert.throws(() => restoreSnapshot(models, invalid), /recorded prompt/);
});
