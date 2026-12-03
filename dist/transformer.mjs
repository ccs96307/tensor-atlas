import { tokenLabel } from './llama.mjs';

const D = 32;
const HEADS = 4;
const HEAD_DIM = D / HEADS;
const HIDDEN = 64;
const VOCAB = 261;
export const context = 40;
const encoder = new TextEncoder();

function parameters(seed) {
  return (size, fanIn) => Float32Array.from({ length: size }, () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return (seed / 4294967296 - 0.5) * 2 * Math.sqrt(2 / fanIn);
  });
}

const add = (a, b) => a.map((row, t) => row.map((value, i) => value + b[t][i]));

function linear(rows, matrix, width) {
  return rows.map(row => Float32Array.from({ length: width }, (_, out) => {
    let sum = 0;
    for (let i = 0; i < row.length; i++) sum += row[i] * matrix[out * row.length + i];
    return sum;
  }));
}

function normalize(rows, rms) {
  return rows.map(row => {
    const mean = rms ? 0 : row.reduce((sum, value) => sum + value, 0) / row.length;
    const variance = row.reduce((sum, value) => sum + (value - mean) ** 2, 0) / row.length;
    return row.map(value => (value - mean) / Math.sqrt(variance + 1e-5));
  });
}

function softmax(row) {
  const max = Math.max(...row);
  const exp = row.map(value => Math.exp(value - max));
  const total = exp.reduce((sum, value) => sum + value, 0);
  return exp.map(value => value / total);
}

function rotary(rows) {
  return rows.map((row, position) => row.map((value, i) => {
    const half = HEAD_DIM / 2, relative = i % HEAD_DIM;
    const angle = position * 10000 ** (-2 * (relative % half) / HEAD_DIM);
    const paired = relative < half ? -row[i + half] : row[i - half];
    return value * Math.cos(angle) + paired * Math.sin(angle);
  }));
}

function relativeBucket(distance, causal) {
  const buckets = causal ? 32 : 16;
  const sign = !causal && distance > 0 ? buckets : 0;
  const absolute = causal ? Math.max(0, -distance) : Math.abs(distance);
  const exact = buckets / 2;
  if (absolute < exact) return sign + absolute;
  return sign + Math.min(buckets - 1, exact + Math.floor(Math.log(absolute / exact) / Math.log(128 / exact) * exact));
}

function attentionParameters(weight, kvHeads) {
  return { q: weight(D * D, D), k: weight(kvHeads * HEAD_DIM * D, D),
    v: weight(kvHeads * HEAD_DIM * D, D), out: weight(D * D, D) };
}

function layerParameters(weight, { kvHeads, cross, experts }) {
  const ff = () => ({ up: weight(HIDDEN * D, D), down: weight(D * HIDDEN, HIDDEN),
    gate: experts ? weight(HIDDEN * D, D) : null });
  return {
    self: attentionParameters(weight, kvHeads),
    cross: cross ? attentionParameters(weight, HEADS) : null,
    ff: experts ? Array.from({ length: experts }, ff) : ff(),
    router: experts ? weight(experts * D, D) : null,
  };
}

const rowShape = rows => [1, rows.length, rows[0].length];
const tensor = (rows, options = {}) => ({ rows, dims: rowShape(rows), ...options });

function attend(query, memory, matrices, config, trace, prefix, causal, bias, rotating) {
  const kvHeads = config.kvHeads;
  let q = linear(query, matrices.q, D), k = linear(memory, matrices.k, kvHeads * HEAD_DIM);
  const v = linear(memory, matrices.v, kvHeads * HEAD_DIM);
  const heads = (label, rows, count) => ({ label, rows, dims: [1, rows.length, count, HEAD_DIM] });
  trace[prefix + '-qkv'] = tensor(q, { variants: [heads('Q', q, HEADS), heads('K', k, kvHeads), heads('V', v, kvHeads)] });
  if (rotating) {
    q = rotary(q);
    k = rotary(k);
    trace[prefix + '-rope'] = tensor(q, { variants: [heads('Q', q, HEADS), heads('K', k, kvHeads)] });
  }
  if (bias) {
    const variants = Array.from({ length: HEADS }, (_, h) => ({
      label: 'H' + (h + 1), dims: [q.length, k.length],
      rows: q.map((_, t) => Float32Array.from(k, (_, s) => bias[h * 32 + relativeBucket(s - t, causal)])),
    }));
    trace[prefix + '-bias'] = tensor(variants[0].rows, { variants });
  }
  const mixed = q.map(() => new Float32Array(D));
  const maps = Array.from({ length: HEADS }, (_, h) => {
    const qOffset = h * HEAD_DIM;
    const kvOffset = Math.floor(h / (HEADS / kvHeads)) * HEAD_DIM;
    const rows = q.map((qr, t) => {
      const visible = causal ? t + 1 : k.length;
      const scores = Array.from({ length: visible }, (_, s) => {
        let dot = 0;
        for (let i = 0; i < HEAD_DIM; i++) dot += qr[qOffset + i] * k[s][kvOffset + i];
        const positionBias = bias ? bias[h * 32 + relativeBucket(s - t, causal)] : 0;
        return dot / config.attentionScale + positionBias;
      });
      const probabilities = softmax(scores);
      const row = new Float32Array(k.length);
      row.set(probabilities);
      for (let s = 0; s < visible; s++) {
        for (let i = 0; i < HEAD_DIM; i++) mixed[t][qOffset + i] += row[s] * v[s][kvOffset + i];
      }
      return row;
    });
    return { label: 'H' + (h + 1), rows, dims: [q.length, k.length] };
  });
  trace[prefix + '-attn'] = { rows: maps[0].rows, dims: [1, HEADS, q.length, k.length], attention: true, causal, variants: maps };
  return linear(mixed, matrices.out, D);
}

const gelu = x => x * 0.5 * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x ** 3)));

function ff(rows, parameters, activation) {
  let hidden = linear(rows, parameters.up, HIDDEN);
  if (parameters.gate) {
    hidden = linear(rows, parameters.gate, HIDDEN).map((row, t) => row.map((value, i) =>
      value / (1 + Math.exp(-value)) * hidden[t][i]));
  } else {
    hidden = hidden.map(row => row.map(activation));
  }
  return linear(hidden, parameters.down, D);
}

function route(rows, parameters, trace, prefix) {
  const expertCount = parameters.ff.length;
  const scores = linear(rows, parameters.router, expertCount);
  const routes = scores.map(row => {
    const selected = softmax(Array.from(row)).map((probability, id) => ({ id, probability }))
      .sort((a, b) => b.probability - a.probability).slice(0, 2);
    const total = selected.reduce((sum, expert) => sum + expert.probability, 0);
    return selected.map(expert => ({ id: expert.id, weight: expert.probability / total }));
  });
  trace[prefix + '-router'] = tensor(scores, { routes });
  return rows.map((row, t) => {
    const outputs = routes[t].map(expert => ff([row], parameters.ff[expert.id])[0].map(value => value * expert.weight));
    return add([outputs[0]], [outputs[1]])[0];
  });
}

function block(x, parameters, config, trace, prefix, { memory, bias, causal }) {
  const save = (suffix, rows) => { trace[prefix + suffix] = tensor(rows); return rows; };
  const norm = rows => normalize(rows, config.rms);
  const input = config.preNorm ? save('-norm', norm(x)) : x;
  let state = add(x, attend(input, input, parameters.self, config, trace, prefix, causal, bias, config.rotating));
  state = save('-post', config.preNorm ? state : norm(state));
  if (memory) {
    const query = config.preNorm ? save('-crossnorm', norm(state)) : state;
    state = add(state, attend(query, memory, parameters.cross, config, trace, prefix + '-cross', false, null, false));
    state = save('-crosspost', config.preNorm ? state : norm(state));
  }
  const mlpInput = config.preNorm ? save('-ffnorm', norm(state)) : state;
  const output = save('-mlp', config.experts ? route(mlpInput, parameters, trace, prefix) : ff(mlpInput, parameters.ff, config.activation));
  const residual = add(state, output);
  return save('-out', config.preNorm ? residual : norm(residual));
}

export function displayToken(id) {
  if (id === 259) return '[CLS]';
  if (id === 260) return '[SEP]';
  return tokenLabel(id);
}

const common = { dimension: D, heads: HEADS, context, kvHeads: HEADS, attentionScale: Math.sqrt(HEAD_DIM) };
export const profiles = {
  transformer: { ...common, seed: 1423, encoderLayers: 2, decoderLayers: 2, seq2seq: true, position: 'sinusoidal', activation: x => Math.max(0, x) },
  gpt2: { ...common, vocab: 259, seed: 7143, decoderLayers: 3, position: 'learned', preNorm: true, activation: gelu },
  bert: { ...common, seed: 3439, encoderLayers: 3, position: 'learned', bert: true, activation: gelu },
  t5: { ...common, seed: 2059, encoderLayers: 2, decoderLayers: 2, seq2seq: true, relative: true, preNorm: true, rms: true, attentionScale: 1, activation: x => Math.max(0, x) },
  mixtral: { ...common, vocab: 259, seed: 2997, decoderLayers: 3, kvHeads: 2, rotating: true, preNorm: true, rms: true, experts: 4 },
};

function positions(length, positionTable, config) {
  return Array.from({ length }, (_, t) => {
    if (config.position === 'learned') return positionTable.slice(t * D, (t + 1) * D);
    return Float32Array.from({ length: D }, (_, i) => {
      const angle = t / 10000 ** (2 * Math.floor(i / 2) / D);
      return i % 2 ? Math.cos(angle) : Math.sin(angle);
    });
  });
}

export function createRunner(config) {
  const weight = parameters(config.seed);
  const vocabularySize = config.bert ? VOCAB : 259;
  const vocabulary = weight(vocabularySize * D, 8);
  const positionTable = config.position === 'learned' ? weight(context * D, D) : null;
  const encoderBias = config.relative ? weight(32 * HEADS, HEADS) : null;
  const decoderBias = config.relative ? weight(32 * HEADS, HEADS) : null;
  const segment = config.bert ? weight(D, D) : null;
  const createStack = (length, cross) => Array.from({ length }, () => layerParameters(weight, { ...config, cross }));
  const encoders = createStack(config.encoderLayers || 0, false);
  const decoders = createStack(config.decoderLayers || 0, config.seq2seq);
  const head = config.experts ? weight(vocabularySize * D, D) : vocabulary;
  return (prompt, prefix = '') => {
    const source = Array.from(encoder.encode(prompt), byte => byte + 3);
    const target = config.seq2seq ? Array.from(encoder.encode(prefix), byte => byte + 3) : [];
    const maximum = config.bert ? context - 2 : context - 1;
    if (source.length > maximum || target.length > context - 1) throw new RangeError('Context limit exceeded.');
    const ids = config.bert ? [259, ...source, 260] : config.seq2seq ? [...source, 1] : [0, ...source];
    const trace = {};
    function embed(tokenIds, key) {
      trace[key + 'tokens'] = { rows: [Float32Array.from(tokenIds)], dims: [1, tokenIds.length], tokens: tokenIds };
      let values = tokenIds.map(id => vocabulary.slice(id * D, (id + 1) * D));
      if (config.position === 'sinusoidal') values = values.map(row => row.map(value => value * Math.sqrt(D)));
      trace[key + 'embed'] = tensor(values);
      if (config.position) {
        const pos = positions(tokenIds.length, positionTable, config);
        values = add(values, pos);
        if (config.bert) values = values.map(row => row.map((value, i) => value + segment[i]));
        trace[key + 'pos'] = tensor(values, { variants: [
          { label: 'Combined', rows: values, dims: rowShape(values) },
          { label: 'Position', rows: pos, dims: rowShape(pos) },
        ] });
      }
      if (config.bert) {
        values = normalize(values, false);
        trace[key + 'embednorm'] = tensor(values);
      }
      return values;
    }
    let hidden = embed(ids, '');
    for (const [i, layer] of encoders.entries()) {
      hidden = block(hidden, layer, config, trace, 'e' + (i + 1), { causal: false, bias: encoderBias });
    }
    if (config.seq2seq) {
      const memory = config.preNorm ? normalize(hidden, config.rms) : hidden;
      trace.memory = tensor(memory);
      hidden = embed([config.relative ? 2 : 0, ...target], 'dec-');
      for (const [i, layer] of decoders.entries()) {
        hidden = block(hidden, layer, config, trace, 'd' + (i + 1), { causal: true, memory, bias: decoderBias });
      }
    } else {
      for (const [i, layer] of decoders.entries()) {
        hidden = block(hidden, layer, config, trace, 'd' + (i + 1), { causal: true, bias: null });
      }
    }
    if (config.bert) {
      trace.hidden = tensor(hidden);
      return { ids, trace, top: [] };
    }
    if (config.preNorm) {
      hidden = normalize(hidden, config.rms);
      trace.norm = tensor(hidden);
    }
    const projected = config.relative ? hidden.map(row => row.map(value => value / Math.sqrt(D))) : hidden;
    const logits = linear(projected, head, vocabularySize);
    trace.head = tensor(logits);
    const top = softmax(Array.from(logits.at(-1))).map((p, id) => ({ p, id, label: displayToken(id) }))
      .sort((a, b) => b.p - a.p).slice(0, 5);
    return { ids, trace, top };
  };
}
