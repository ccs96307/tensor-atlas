import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';

import { models } from '../dist/models.mjs';
import { modelTopology } from '../dist/model-map.mjs';
import { restoreSnapshot } from '../dist/trace.mjs';

const fixture = JSON.parse(await readFile(new URL('../dist/kimi_k25-pytorch-example.json', import.meta.url)));

test('Kimi K2.5 preserves the actual image and text branches and the joined decoder input', () => {
  const { model, trace, ids, inputs } = restoreSnapshot(models, fixture);
  assert.equal(model.steps.length, 25);
  assert.deepEqual(modelTopology(model).lanes.map(lane => lane.keys), [
    ['image', 'v1', 'v2', 'projector'], ['text'], ['fusion', 'd1', 'd2', 'output'],
  ]);
  assert.deepEqual(ids.slice(0, 5), [0, 259, 259, 259, 259]);
  assert.equal(inputs.image.rgb.length, 768);
  assert.deepEqual(trace.pixels.dims, [16, 3, 4, 4]);
  assert.deepEqual(trace['vision-merge'].dims, [4, 4, 32]);
  assert.deepEqual(trace.project.dims, [4, 1, 32]);
  assert.deepEqual(trace.fusion.rows.slice(1, 5), trace.project.rows);
  assert.deepEqual(trace.fusion.rows.slice(5), trace.embed.rows.slice(5));
  assert.equal(trace['v1-attn'].causal, false);
  assert.equal(trace['v1-attn'].variants[0].capture.file, 'kimi');
  assert.equal(trace['d1-attn'].causal, true);
  assert.equal(trace['d1-attn'].variants[0].capture.file, 'text');
  assert(trace['d2-router'].routes[0].every(route => route.weight > 1));
  assert.equal(trace.head.dims.at(-1), 260);
});

test('Kimi K2.5 rejects mismatched inputs, routing and upstream provenance', () => {
  const corrupt = (modify, message) => {
    const snapshot = structuredClone(fixture);
    const step = id => snapshot.steps.find(item => item.id === id);
    modify(snapshot, step);
    assert.throws(() => restoreSnapshot(models, snapshot), message);
  };
  corrupt(s => { s.runtime.textSourceSha256 = s.runtime.sourceSha256; }, /runtime or source/);
  corrupt((_, step) => { step('d1-attn').variants[0].capture.file = 'kimi'; }, /provenance/);
  corrupt((_, step) => { step('d2-router').routes[0][0].weight = 0; }, /router tensors/);
  corrupt((_, step) => { step('image-mask').values[1][0] = false; }, /fusion/);
  corrupt(s => { s.inputs.image.rgb[0] = 255 - s.inputs.image.rgb[0]; }, /input image/);
  corrupt(s => { s.tokens[1] = 0; }, /input IDs/);
});

const videoFixture = JSON.parse(await readFile(new URL('../dist/kimi_k25-video-pytorch-example.json', import.meta.url)));

test('Kimi K2.5 video restores full cross-frame attention and actual weighted pooling', () => {
  const { model, inputs, trace, ids } = restoreSnapshot(models, videoFixture);
  assert.equal(model.id, 'kimi_k25');
  assert.equal(model.config.media, 'video');
  assert.equal(model.steps.length, 27);
  assert.deepEqual(ids.slice(0, 3), [0, 260, 260]);
  assert.equal(inputs.video.frames.length, 3);
  assert.deepEqual(trace['video-grid'].rows, [[3, 2, 4]]);
  assert.deepEqual(trace.pixels.variants.map(frame => frame.dims), Array(3).fill([8, 3, 4, 4]));
  assert.deepEqual(trace['merge-index'].rows, Array(3).fill([0, 1, 4, 5, 2, 3, 6, 7]));
  assert.deepEqual(trace['vision-merge'].dims, [2, 4, 32]);
  assert.deepEqual(trace.fusion.rows.slice(1, 3), trace.project.rows);
  assert.equal(trace.fusion.capture.line, 707);
  const head = trace['v1-attn'].variants[0];
  assert.equal(head.truncated, false);
  assert(head.rows[0][23] > 0);
  assert(head.rows[23][0] > 0);
  assert.deepEqual(trace['video-mask'].rows.slice(0, 4), [[false], [true], [true], [false]]);
});

test('Kimi K2.5 video rejects inconsistent frames, merge tensors and example provenance', () => {
  const corrupt = (modify, message) => {
    const snapshot = structuredClone(videoFixture);
    const step = id => snapshot.steps.find(item => item.id === id);
    modify(snapshot, step);
    assert.throws(() => restoreSnapshot(models, snapshot), message);
  };
  corrupt(s => { s.inputs.video.frames[2][0] ^= 255; }, /input video/);
  corrupt((_, step) => { step('merge-index').values[2][0] = 2; }, /pooling inputs/);
  corrupt((_, step) => { step('frame-weight').values[1][0] = 1; }, /pooling inputs/);
  corrupt((_, step) => { step('vision-merge').variants[3].values[0][0] += 1; }, /weighted frame features/);
  corrupt((_, step) => { step('fusion').capture.line = 698; }, /provenance/);
});

const cachedFixtures = await Promise.all(['kimi_k25-cache', 'kimi_k25-video-cache'].map(async id =>
  JSON.parse(await readFile(new URL('../dist/' + id + '-pytorch-example.json', import.meta.url)))));

test('Kimi K2.5 replays multimodal prefill and every greedy decode cache round', () => {
  for (const fixture of cachedFixtures) {
    const { model, trace, ids, rounds } = restoreSnapshot(models, fixture);
    const n = ids.length;
    assert(model.config.cacheReplay);
    assert.deepEqual(rounds.map(round => round.cacheLength), [n, n + 1, n + 2, n + 3]);
    assert.deepEqual(modelTopology(model, 2).lanes[0].keys, ['text', 'd1', 'd2', 'output']);
    assert.equal(trace['d1-cache-write'].capture.file, 'cache');
    assert.equal(trace['d1-cache-reuse'].capture.line, 448);
    assert.deepEqual(trace['d1-cache-write'].dims, [1, 1, n, 8]);
    assert.equal(trace['d1-cache-read'], undefined);
    for (let index = 1; index < rounds.length; index++) {
      const prefix = 'decode-' + index + '-';
      const previous = index === 1 ? '' : 'decode-' + (index - 1) + '-';
      assert.deepEqual(trace[prefix + 'tokens'].tokens, [rounds[index - 1].nextTokens[0].id]);
      assert.deepEqual(trace[prefix + 'positions'].rows, [[n + index - 1]]);
      assert.deepEqual(trace[prefix + 'd1-attn'].dims, [1, 4, 1, n + index]);
      assert(trace[prefix + 'd1-attn'].variants[0].rows[0].at(-1) > 0);
      assert.equal(trace[prefix + 'pixels'], undefined);
      for (const group of ['d1', 'd2']) {
        assert.deepEqual(trace[prefix + group + '-cache-read'].rows, trace[previous + group + '-cache-reuse'].rows);
        assert.deepEqual(trace[prefix + group + '-cache-reuse'].rows.at(-1), trace[prefix + group + '-cache-write'].rows[0]);
        assert.equal(trace[prefix + group + '-cache-reuse'].variants[1].dims.at(-1), 4);
      }
    }
  }
});

test('Kimi K2.5 rejects cache prefixes, appends or decode positions inconsistent with the captured run', () => {
  const mutate = (modify, reason) => {
    const snapshot = structuredClone(cachedFixtures[0]);
    modify(snapshot, id => snapshot.steps.find(step => step.id === id));
    assert.throws(() => restoreSnapshot(models, snapshot), reason);
  };
  mutate(s => { s.runtime.cacheSourceSha256 = ''; }, /runtime/);
  mutate(s => { s.generation.rounds[1].cacheLength++; }, /timeline/);
  mutate((_, step) => { step('decode-2-positions').values[0][0]++; }, /decoder positions/);
  mutate((_, step) => { step('decode-1-d1-cache-read').variants[1].values[0][0] += 1; }, /cache read/);
  mutate((_, step) => { step('decode-2-d2-cache-write').variants[1].values[0][0] += 1; }, /cache reused/);
  mutate((_, step) => { step('decode-3-tokens').tokens[0] = 0; }, /recorded input tensor/);
});
