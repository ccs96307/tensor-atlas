import assert from 'node:assert/strict';
import test from 'node:test';

import { models } from '../dist/models.mjs';

const find = id => models.find(model => model.id === id);
const close = (a, b) => Math.abs(a - b) < 1e-6;

for (const model of models.filter(entry => entry.run)) {
  test(model.title + ' delivers the tensors declared by its explorer', () => {
    for (const prompt of ['', 'Go', '你好', 'x'.repeat(model.config.bert ? 38 : 39)]) {
      const { trace, top } = model.run(prompt, 'Hi');
      assert.deepEqual(Object.keys(trace).sort(), model.steps.map(step => step.id).sort());
      assert.equal(new Set(model.steps.map(step => step.id)).size, model.steps.length);
      assert(model.steps.some(step => step.id === model.defaultStep));
      assert(model.steps.every(step => model.groups.some(group => group.key === step.group)));
      for (const value of Object.values(trace)) {
        for (const view of [value, ...(value.variants ?? [])]) {
          assert.equal(view.rows.length * view.rows[0].length,
            view.attention ? view.dims.at(-1) * view.dims.at(-2) : view.dims.reduce((a, b) => a * b));
          assert(view.rows.every(row => row.every(Number.isFinite)));
        }
        if (value.attention) {
          for (const head of value.variants) {
            for (const [query, row] of head.rows.entries()) {
              assert(close(row.reduce((sum, item) => sum + item, 0), 1));
              if (value.causal !== false) assert(row.slice(query + 1).every(item => item === 0));
              else assert(row.every(item => item > 0));
            }
          }
        }
      }
      assert.equal(top.length, model.config.bert ? 0 : 5);
    }
    assert.throws(() => model.run('x'.repeat(40)), RangeError);
  });
}

test('encoder–decoder models independently attend to source and prefix', () => {
  for (const id of ['transformer', 't5']) {
    const model = find(id);
    const first = model.run('Hello', 'A').trace;
    const changed = model.run('Hello', 'ABC').trace;
    const changedSource = model.run('World', 'A').trace;
    assert.deepEqual(first.memory, changed.memory);
    assert.deepEqual(first['d1-cross-attn'].variants[0].dims, [2, 6]);
    assert.deepEqual(changed['d1-cross-attn'].variants[0].dims, [4, 6]);
    assert.notDeepEqual(first['d1-cross-attn'], changedSource['d1-cross-attn']);
    assert.deepEqual(first['d1-attn'].variants[0].dims, [2, 2]);
    assert.throws(() => model.run('Hello', 'x'.repeat(40)), RangeError);
  }
});

test('decoder-only positions are unaffected by subsequent input', () => {
  for (const id of ['gpt2', 'llama', 'mixtral']) {
    const model = find(id);
    const a = model.run('Go').trace.head.rows;
    const b = model.run('Goal').trace.head.rows;
    assert.deepEqual(a, b.slice(0, a.length));
  }
});

test('BERT contextualizes earlier positions using the suffix', () => {
  const model = find('bert');
  const first = model.run('Go').trace.hidden.rows[0];
  const changed = model.run('Goal').trace.hidden.rows[0];
  assert.notDeepEqual(first, changed);
});

test('Mixtral runs two selected experts per token with normalized routing weights', () => {
  const model = find('mixtral');
  const { trace } = model.run('Expert');
  for (let i = 1; i <= model.config.decoderLayers; i++) {
    const router = trace['d' + i + '-router'];
    for (const [token, experts] of router.routes.entries()) {
      assert.equal(experts.length, 2);
      assert.notEqual(experts[0].id, experts[1].id);
      assert(close(experts[0].weight + experts[1].weight, 1));
      const ranked = Array.from(router.rows[token]).map((score, id) => ({ score, id })).sort((a, b) => b.score - a.score);
      assert.deepEqual(experts.map(expert => expert.id), ranked.slice(0, 2).map(expert => expert.id));
    }
  }
});
