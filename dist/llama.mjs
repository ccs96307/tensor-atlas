// Small browser-native reference implementation of the Llama decoder structure.
export const config = { dimension: 64, hidden: 128, layers: 4, heads: 4, kvHeads: 2, vocab: 259, context: 40, epsilon: 1e-5, theta: 10000 };
const D = config.dimension, H = config.heads, KV = config.kvHeads, HD = D / H;
let seed = 9127;
function weights(size, fanIn) {
  return Float32Array.from({ length: size }, () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return (seed / 4294967296 - 0.5) * 2 * Math.sqrt(2 / fanIn);
  });
}
const embedding = weights(config.vocab * D, 8);
const layers = Array.from({ length: config.layers }, () => ({
  q: weights(D * D, D), k: weights(KV * HD * D, D), v: weights(KV * HD * D, D), o: weights(D * D, D),
  gate: weights(config.hidden * D, D), up: weights(config.hidden * D, D), down: weights(D * config.hidden, config.hidden),
}));
const head = weights(config.vocab * D, D);
const encoder = new TextEncoder();
const decoder = new TextDecoder();
export function tokenLabel(id) {
  if (id === 0) return '⟨BOS⟩';
  if (id === 1) return '⟨EOS⟩';
  if (id === 2) return '⟨PAD⟩';
  const byte = id - 3;
  if (byte === 32) return '␠';
  if (byte >= 33 && byte <= 126) return decoder.decode(Uint8Array.of(byte));
  return '0x' + byte.toString(16).padStart(2, '0').toUpperCase();
}
function project(rows, matrix, width) {
  return rows.map(row => Float32Array.from({ length: width }, (_, output) => {
    let sum = 0;
    const offset = output * row.length;
    for (let i = 0; i < row.length; i++) sum += row[i] * matrix[offset + i];
    return sum;
  }));
}
function rms(rows) {
  return rows.map(row => {
    const gain = 1 / Math.sqrt(row.reduce((sum, x) => sum + x * x, 0) / row.length + config.epsilon);
    return row.map(x => x * gain);
  });
}
function rope(rows) {
  return rows.map((row, position) => {
    const result = new Float32Array(row.length);
    for (let offset = 0; offset < row.length; offset += HD) {
      for (let i = 0; i < HD / 2; i++) {
        const angle = position * config.theta ** (-2 * i / HD);
        const left = offset + i, right = left + HD / 2;
        result[left] = row[left] * Math.cos(angle) - row[right] * Math.sin(angle);
        result[right] = row[right] * Math.cos(angle) + row[left] * Math.sin(angle);
      }
    }
    return result;
  });
}
function softmax(row) {
  const max = Math.max(...row), exp = row.map(x => Math.exp(x - max));
  const sum = exp.reduce((a, b) => a + b, 0);
  return exp.map(x => x / sum);
}
const add = (a, b) => a.map((row, t) => row.map((x, i) => x + b[t][i]));
export function run(prompt) {
  const bytes = encoder.encode(prompt);
  if (bytes.length > config.context - 1) throw new RangeError('Limit the prompt to 39 UTF-8 bytes.');
  const ids = [0, ...Array.from(bytes, byte => byte + 3)];
  const T = ids.length, trace = {};
  const record = (id, rows, dims, options = {}) => { trace[id] = { rows, dims, ...options }; };
  record('tokens', [Float32Array.from(ids)], [1, T]);
  let x = ids.map(id => embedding.slice(id * D, (id + 1) * D));
  record('embed', x, [1, T, D]);
  for (const [index, w] of layers.entries()) {
    const key = String(index + 1), pre = rms(x);
    record(key + '-norm', pre, [1, T, D]);
    const q = project(pre, w.q, D), k = project(pre, w.k, KV * HD), v = project(pre, w.v, KV * HD);
    record(key + '-qkv', q, [1, T, H, HD], { variants: [
      { label: 'Q', rows: q, dims: [1, T, H, HD] },
      { label: 'K', rows: k, dims: [1, T, KV, HD] },
      { label: 'V', rows: v, dims: [1, T, KV, HD] },
    ] });
    const qr = rope(q), kr = rope(k);
    record(key + '-rope', qr, [1, T, H, HD], { variants: [
      { label: 'Q', rows: qr, dims: [1, T, H, HD] },
      { label: 'K', rows: kr, dims: [1, T, KV, HD] },
    ] });
    const attention = [];
    const mixed = Array.from({ length: T }, () => new Float32Array(D));
    for (let h = 0; h < H; h++) {
      const qOffset = h * HD, kvOffset = Math.floor(h / (H / KV)) * HD;
      attention[h] = qr.map((query, t) => {
        const raw = Array.from({ length: t + 1 }, (_, s) => {
          let dot = 0;
          for (let i = 0; i < HD; i++) dot += query[qOffset + i] * kr[s][kvOffset + i];
          return dot / Math.sqrt(HD);
        });
        const probabilities = softmax(raw), row = new Float32Array(T);
        row.set(probabilities);
        for (let s = 0; s <= t; s++) {
          for (let i = 0; i < HD; i++) mixed[t][qOffset + i] += row[s] * v[s][kvOffset + i];
        }
        return row;
      });
    }
    record(key + '-attn', attention[0], [1, H, T, T], { attention: true, variants: attention.map((rows, h) => ({
      label: 'H' + (h + 1), rows, dims: [T, T],
    })) });
    const post = add(x, project(mixed, w.o, D));
    record(key + '-post', post, [1, T, D]);
    const normalized = rms(post);
    record(key + '-ffnorm', normalized, [1, T, D]);
    const gate = project(normalized, w.gate, config.hidden), up = project(normalized, w.up, config.hidden);
    const gated = gate.map((row, t) => row.map((a, i) => a / (1 + Math.exp(-a)) * up[t][i]));
    const mlp = project(gated, w.down, D);
    record(key + '-mlp', mlp, [1, T, D]);
    x = add(post, mlp);
    record(key + '-out', x, [1, T, D]);
  }
  const normalized = rms(x);
  record('norm', normalized, [1, T, D]);
  const logits = project(normalized, head, config.vocab);
  record('head', logits, [1, T, config.vocab]);
  const probabilities = softmax(Array.from(logits.at(-1)));
  const top = probabilities.map((p, id) => ({ p, id, label: tokenLabel(id) })).sort((a, b) => b.p - a.p).slice(0, 5);
  return { ids, trace, top };
}
