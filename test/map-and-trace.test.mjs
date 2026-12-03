import assert from 'node:assert/strict';
import test from 'node:test';

import { modelTopology } from '../dist/model-map.mjs';
import { models } from '../dist/models.mjs';
import { restoreSnapshot, traceSnapshot } from '../dist/trace.mjs';

for (const model of models.filter(entry => entry.run)) {
  test(model.title + ' maps every module to a model path', () => {
    const map = modelTopology(model);
    assert.deepEqual(map.lanes.flatMap(lane => lane.keys), model.groups.map(group => group.key));
    if (model.config.seq2seq) {
      assert.equal(map.lanes[0].keys.at(-1), 'memory');
      assert.equal(map.lanes[1].keys[0], 'decoder-input');
      assert.deepEqual(map.connection, {
        from: 'memory',
        steps: Array.from({ length: model.config.decoderLayers }, (_, index) => 'd' + (index + 1) + '-cross-attn'),
      });
    } else {
      assert.equal(map.connection, null);
    }
  });

  test(model.title + ' exports a serializable trace of the current run', () => {
    const source = 'This is a bound test trace';
    const decoderPrefix = 'Example';
    const inputs = model.config.seq2seq ? { source, decoderPrefix } : { source };
    const result = model.run(source, decoderPrefix);
    const snapshot = JSON.parse(JSON.stringify(traceSnapshot(model, result, inputs)));
    assert.equal(snapshot.format, 'tensor-atlas-trace');
    assert.equal(snapshot.version, 1);
    assert.equal(snapshot.runtime.kind, 'browser-mini');
    assert.deepEqual(snapshot.inputs, inputs);
    assert.deepEqual(snapshot.steps.map(step => step.id), model.steps.map(step => step.id));
    assert.deepEqual(snapshot.output.nextTokens, result.top);
    assert(snapshot.steps.some(step => step.truncated));
    for (const step of snapshot.steps) {
      const runtime = result.trace[step.id];
      for (const [saved, original] of [[step, runtime], ...(step.variants ?? []).map((view, index) => [view, runtime.variants[index]])]) {
        assert.deepEqual(saved.shape, original.dims);
        assert.deepEqual(saved.values[0], Array.from(original.rows[0].slice(0, snapshot.limits.columns)));
        assert(saved.values.length <= snapshot.limits.rows);
        assert(saved.values.every(row => row.length <= snapshot.limits.columns));
      }
    }
  });
}

test('browser snapshots restore tensor views, bounds and run inputs', () => {
  for (const model of models.filter(entry => entry.run)) {
    const inputs = model.config.seq2seq ? { source: '輸入 sequence', decoderPrefix: 'response' } : { source: '輸入 sequence' };
    const run = model.run(inputs.source, inputs.decoderPrefix);
    const snapshot = JSON.parse(JSON.stringify(traceSnapshot(model, run, inputs)));
    const restored = restoreSnapshot(models, snapshot);
    assert.equal(restored.model, model);
    assert.deepEqual(restored.inputs, inputs);
    assert.deepEqual(restored.ids, run.ids);
    assert.deepEqual(Object.keys(restored.trace), model.steps.map(step => step.id));
    assert.deepEqual(restored.trace[model.defaultStep].rows, snapshot.steps.find(step => step.id === model.defaultStep).values);
  }
});

test('trace import rejects unsupported versions and malformed samples', () => {
  const model = models[0];
  const inputs = { source: 'Hello', decoderPrefix: 'Hi' };
  const valid = traceSnapshot(model, model.run(inputs.source, inputs.decoderPrefix), inputs);
  assert.throws(() => restoreSnapshot(models, { ...valid, version: 2 }), /format or version/);
  assert.throws(() => restoreSnapshot(models, { ...valid, steps: valid.steps.slice(1) }), /steps/);
  const misordered = structuredClone(valid);
  misordered.steps.reverse();
  assert.throws(() => restoreSnapshot(models, misordered), /out of order/);
  const oversized = structuredClone(valid);
  oversized.steps[0].shape = [90000];
  assert.throws(() => restoreSnapshot(models, oversized), /dimensions/);
  const malformed = structuredClone(valid);
  malformed.steps[0].values[0][0] = 'text';
  assert.throws(() => restoreSnapshot(models, malformed), /sample/);
});
