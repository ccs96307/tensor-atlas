const heads = 4;
const kvHeads = 2;
const width = 32;
const context = 40;
const preview = { rows: context, columns: context };
const blocked = -3.4028234663852886e38;

export const mistralAdapter = {
  kind: 'hf-mistral-pytorch', className: 'MistralForCausalLM', example: 'mistral-pytorch', slidingWindow: true,
  transformersVersion: '5.25.1',
  sourceHash: '28da84fbf15a182ed8dd0288035678d77ba0cdb263269f876e7c809e3f57d265',
};

function view(layout, shape, display, line, dtype = 'float32') {
  return { layout, shape, display, line, file: line === null ? null : 'mistral', dtype };
}
const sequence = (line, features = width) => view('sequence', n => [1, n, features], n => [n, features], line);
function splitHeads(labels, lines) {
  const variants = labels.map((label, i) => {
    const count = label === 'Q' ? heads : kvHeads;
    const depth = width / heads;
    return { label, ...view('heads', n => [1, count, n, depth], n => [n, count * depth], lines[i]) };
  });
  return { ...variants[0], variants };
}
const square = n => [n, n];
const mask = { ...view('mask', n => [1, 1, n, n], square, 111), preview };
const attention = {
  ...view('attention', n => [1, heads, n, n], square, 113), preview, causal: true,
  variants: Array.from({ length: heads }, (_, i) => ({ label: 'H' + (i + 1), ...view('attention', square, square, 113) })),
};

const steps = [];
function step(group, id, label, badge, glyph, copy, contract, tone = '') {
  steps.push({ id, group, label, badge, glyph, copy, contract, tone });
}

step('input', 'tokens', 'Prompt token IDs', 'UTF-8', 'ID',
  'This demonstration prepends a start token, then encodes the prompt as UTF-8 bytes.',
  view('tokens', n => [1, n], n => [1, n], null, 'int64'));
step('input', 'embed', 'Token embedding', 'LOOKUP', 'E',
  'Each token ID is looked up in the embedding table.', sequence(345));
for (let i = 1; i <= 3; i++) {
  const group = 'd' + i;
  const add = (id, ...args) => step(group, group + '-' + id, ...args);
  add('norm', 'Input RMSNorm', 'NORM', 'σ', 'Normalize each token vector before attention.', sequence(224));
  add('qkv', 'Query, key and value projections', 'Q / K / V', 'Q',
    'Four query heads share two key/value heads. Inspect the original head dimensions before rotary position encoding.',
    splitHeads(['Q', 'K', 'V'], [151, 152, 153]));
  add('rope', 'Rotary position embedding', 'RoPE', '⟳', 'Rotate queries and keys using their positions.',
    splitHeads(['Q', 'K'], [156, 156]));
  add('mask', 'Sliding-window mask', 'WINDOW', '▦',
    'This additive mask is applied to the attention scores in this layer. Zero leaves a key visible. The minimum float32 value blocks it before softmax.',
    mask, 'attention');
  add('attn', 'Windowed attention weights', 'GQA', 'A',
    'The displayed probabilities come from the selected query head after the recorded mask and softmax. All heads in this layer use the same mask.',
    attention, 'attention');
  add('projection', 'Attention output projection', 'LINEAR', 'ƒ',
    'Combine the head outputs and project back to the model width.', sequence(178));
  add('residual', 'Attention residual', 'ADD', '+', 'Add the attention update to the input of this block.', sequence(235), 'output');
  add('ffnorm', 'Feed-forward RMSNorm', 'NORM', 'σ', 'Normalize the hidden state before the feed-forward sublayer.', sequence(239));
  add('mlp', 'SwiGLU feed-forward', 'MLP', 'ƒ', 'The SiLU gate modulates the up-projection before projecting back to the model width.',
    sequence(47), 'mlp');
  add('out', 'Decoder block output', 'ADD', '+', 'Add the feed-forward update to the residual stream.', sequence(241), 'output');
}
step('output', 'norm', 'Final RMSNorm', 'NORM', 'σ', 'Normalize the last decoder state.', sequence(377), 'output');
step('output', 'head', 'Vocabulary logits', 'LOGITS', 'ƒ', 'Project each position to vocabulary logits. The ranking uses the last position.',
  sequence(444, 259), 'output');

export const mistralModel = {
  id: 'mistral', title: 'Mistral', family: 'Windowed decoder', feature: 'Sliding window · GQA', hue: 27,
  description: 'Trace the sliding window through grouped-query attention and see which keys each query can read.',
  reference: 'https://github.com/huggingface/transformers/blob/v5.25.1/src/transformers/models/mistral/modeling_mistral.py',
  captureOnly: true, defaultStep: 'd1-mask', steps,
  config: { context, heads, kvHeads, decoderLayers: 3, slidingWindow: true },
  groups: [
    { key: 'input', label: 'Token embedding', index: 'IN', section: 'INPUT', icon: 'grid' },
    ...Array.from({ length: 3 }, (_, i) => ({
      key: 'd' + (i + 1), label: 'Decoder layer ' + (i + 1), index: i + 1, section: i === 0 ? 'DECODER' : '', icon: 'layers',
    })),
    { key: 'output', label: 'Output projection', index: 'OUT', section: 'OUTPUT', icon: 'output' },
  ],
};

export function validMistralWindow(window) {
  return Number.isInteger(window) && window >= 1 && window <= context;
}

export function validateMistralTrace(trace, window) {
  for (let i = 1; i <= 3; i++) {
    const group = 'd' + i;
    const mask = trace[group + '-mask'], attention = trace[group + '-attn'];
    if (!mask.rows.every((row, query) => row.every((value, key) =>
      value === (key <= query && query - key < window ? 0 : blocked)))) {
      throw new Error('Recorded Mistral mask does not match its configured sliding window.');
    }
    if (JSON.stringify(attention.rows) !== JSON.stringify(attention.variants[0].rows) ||
        !attention.variants.every(head => head.rows.every((row, query) =>
          row.every((weight, key) => mask.rows[query][key] === 0 ? weight > 0 : weight === 0) &&
          Math.abs(row.reduce((sum, value) => sum + value, 0) - 1) < 1e-5))) {
      throw new Error('Recorded Mistral attention does not match the captured mask.');
    }
    mask.windowMask = mask.rows;
    attention.windowMask = mask.rows;
  }
}
