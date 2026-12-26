import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';

import { coverage, filterIndex } from '../dist/architecture-index.mjs';
import { decoderLayers, gemma4Variants } from '../dist/gemma-4-architecture.mjs';
import { models } from '../dist/models.mjs';
import { restoreSnapshot } from '../dist/trace.mjs';

async function fixture(file) {
  return JSON.parse(await readFile(new URL('../dist/' + file + '.json', import.meta.url)));
}

const catalog = await fixture('hf-architecture-index');

test('the pinned upstream index contains distinct model types and valid source paths', () => {
  assert.equal(catalog.version, 'v5.27.1');
  assert.match(catalog.commit, /^[a-f0-9]{40}$/);
  assert.equal(new Set(catalog.entries.map(entry => entry.id)).size, 849);
  for (const entry of catalog.entries) {
    assert.match(entry.source, /^src\/transformers\/models\/[a-z0-9_/]+\.py$/);
    assert.equal(typeof entry.config, 'string');
  }
  assert.equal(catalog.entries.find(entry => entry.id === 'gpt-sw3').config, 'GPT2Config');
  assert(catalog.entries.some(entry => entry.id.includes('_text_model')));
});

test('catalog status distinguishes PyTorch, browser demos, and registered-only model types', () => {
  assert.deepEqual(filterIndex(catalog.entries, { status: 'pytorch' }).map(entry => entry.id), ['bert', 'gemma2', 'gemma3', 'gemma4', 'glm', 'gpt2', 'kimi_k25', 'llama', 'mistral', 'mixtral', 'qwen2', 'qwen3', 'qwen3_vl', 't5', 'vit']);
  assert.deepEqual(filterIndex(catalog.entries, { status: 'browser' }).map(entry => entry.id), []);
  assert.equal(coverage('vit'), 'pytorch');
  assert(filterIndex(catalog.entries, { query: 'vit ViTConfig', family: 'Vision' }).some(entry => entry.id === 'vit'));
  assert(filterIndex(catalog.entries, { query: 'wav2vec2', family: 'Audio & speech' }).some(entry => entry.id === 'wav2vec2'));
  assert(filterIndex(catalog.entries, { query: 'Kimi K2.5' }).some(entry => entry.id === 'kimi_k25'));
  assert(filterIndex(catalog.entries, { query: 'Gemma 4 E2B' }).some(entry => entry.id === 'gemma4'));
  assert.equal(filterIndex(catalog.entries, { query: 'not-a-real-model-987654' }).length, 0);
});

test('Gemma 4 maps decoder variants and the E2B PLE and shared KV boundaries', () => {
  assert.deepEqual(gemma4Variants.map(variant => [variant.layerPattern.length, variant.ple]), [
    [35, 256], [42, 256], [48, 0], [30, 0], [60, 0],
  ]);
  const [e2b, e4b, , moe] = gemma4Variants;
  const layers = decoderLayers(e2b);
  assert.equal(layers.filter(layer => layer.kind === 'Global').length, 7);
  assert.equal(layers[14].source, null);
  assert.deepEqual(layers[15], { number: 16, kind: 'Local', source: 14, ffn: 12288, tiedKv: false });
  assert.deepEqual(layers[19], { number: 20, kind: 'Global', source: 15, ffn: 12288, tiedKv: false });
  assert.equal(decoderLayers(e4b)[24].ffn, 10240);
  assert.deepEqual([moe.routed, moe.experts], [8, 128]);
  assert.equal(decoderLayers(moe)[5].tiedKv, true);
  assert.equal(decoderLayers(moe)[4].tiedKv, false);
});

test('the GPT-2 example restores the weights, recorded positions, and exact Q/K/V source', async () => {
  const snapshot = await fixture('gpt2-pytorch-example');
  const { model, trace, top } = restoreSnapshot(models, snapshot);
  assert.equal(model.id, 'gpt2');
  assert.equal(Object.keys(trace).length, 26);
  assert.equal(trace.pos.variants[1].capture.line, 860);
  assert.equal(trace['d1-qkv'].variants[1].capture.line, 294);
  assert.deepEqual(trace['d1-qkv'].variants[1].dims, [1, 4, 14, 8]);
  assert.deepEqual(top, snapshot.output.nextTokens);
  snapshot.steps.at(-1).capture.line = 569;
  assert.throws(() => restoreSnapshot(models, snapshot), /layout or provenance/);
});

test('Gemma 4 checkpoint search never presents the E2B text replay as another checkpoint', () => {
  for (const variant of gemma4Variants) {
    for (const query of [variant.name, 'Gemma 4 ' + variant.name, 'gemma-4-' + variant.id + '-it', 'google/gemma-4-' + variant.id + '-it']) {
      const ids = status => filterIndex(catalog.entries, { query, status }).map(row => row.id);
      assert.deepEqual(ids('all'), ['gemma4'], query);
      assert.deepEqual(ids('pytorch'), variant.id === 'e2b' ? ['gemma4'] : [], query);
      assert.deepEqual(ids('index'), variant.id === 'e2b' ? [] : ['gemma4'], query);
    }
  }
});
