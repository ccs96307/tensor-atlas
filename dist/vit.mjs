const preview = { rows: 17, columns: 17 };
const tokens = 17;
const heads = 4;
const width = 32;
const reference = 'https://github.com/huggingface/transformers/blob/v5.25.1/src/transformers/models/vit/modeling_vit.py';

export const vitAdapter = {
  imageClassifier: true, kind: 'hf-vit-pytorch', example: 'vit-pytorch', className: 'ViTForImageClassification',
  transformersVersion: '5.25.1',
  sourceHash: '918bf2cb437bdcfcff35dc97f3cc9ada55c7acda8f0d5caa6d5e8004a4dc4765',
};

function view(layout, shape, display, line) {
  return { layout, shape: () => shape, display: () => display, line, file: line ? 'vit' : null, dtype: 'float32', preview };
}
const sequence = (line, features = width, length = tokens) => view('sequence', [1, length, features], [length, features], line);

function attention(line, probabilities) {
  const square = [tokens, tokens];
  return {
    ...view('attention', [1, heads, ...square], square, line),
    ...(probabilities ? { causal: false } : {}),
    variants: Array.from({ length: heads }, (_, i) => ({ label: 'H' + (i + 1), ...view('attention', square, square, line) })),
  };
}

const steps = [];
function step(group, id, label, badge, glyph, copy, contract, tone = '') {
  steps.push({ id, group, label, badge, glyph, copy, contract, tone });
}

step('image', 'pixels', 'Normalized RGB image', 'INPUT', '▦',
  'This is the image tensor supplied to the model, channel-first with pixel values scaled to [−1, 1].',
  view('image', [1, 3, 16, 16], [16, 48], null));
step('image', 'patches', 'Split into 4 × 4 patches', 'PATCHES', '⊞',
  'Each row is one patch in raster order. The red, green, and blue views group the very same input values by the receptive fields of the patch convolution.',
  { ...view('patches', [16, 3, 4, 4], [16, 48], null), kind: 'derived',
    variants: ['Red', 'Green', 'Blue'].map(label => ({ label, ...view('patches', [16, 4, 4], [16, 16], null), kind: 'derived' })) });
step('image', 'conv', 'Project the patch grid', 'CONV2D', 'ƒ',
  'A convolution with kernel and stride 4 produces 32 features at every spatial location. Each display row collects the channels at one location.',
  view('conv-grid', [1, width, 4, 4], [16, width], 69));
step('image', 'patch-embed', 'Flatten to patch tokens', 'RESHAPE', '↳',
  'ViT flattens the 4 × 4 projection grid in raster order and transposes it to a sequence of 16 patch tokens.',
  sequence(69, width, 16));
step('image', 'cls-embed', 'Prepend the [CLS] token', 'CONCAT', '+',
  'A learned classification token goes at position 0. The 16 patch tokens follow it.',
  sequence(147));
step('image', 'positions', 'Add spatial positions', 'POSITION', '+',
  'Learned absolute position embeddings identify each patch location and the [CLS] slot.',
  sequence(157));

for (let layer = 1; layer <= 3; layer++) {
  const group = 'v' + layer;
  const add = (id, ...description) => step(group, group + '-' + id, ...description);
  add('norm', 'Attention LayerNorm', 'NORM', 'σ', 'Normalize the hidden features at every position before attention.', sequence(274));
  const qkv = line => view('heads', [1, heads, tokens, width / heads], [tokens, width], line);
  add('qkv', 'Query, key and value projections', 'Q / K / V', 'Q', 'Rows are [CLS] and patch positions. The display concatenates the heads along the features axis.',
    { ...qkv(216), variants: ['Q', 'K', 'V'].map((label, i) => ({ label, ...qkv(216 + i) })) });
  add('scores', 'Scaled attention scores', 'QKᵀ', '◇', 'The raw dot-product score for each query and key, scaled by the inverse square root of the head size.',
    attention(178, false), 'attention');
  add('attn', 'Bidirectional attention', 'SOFTMAX', 'A', 'Each row is a query and each column a key. [CLS] and all patches can attend to one another.',
    attention(183, true), 'attention');
  add('projection', 'Attention output projection', 'LINEAR', 'ƒ', 'The value mixtures from all heads are concatenated and projected to the model width.',
    sequence(236), 'attention');
  add('attn-residual', 'Attention residual', 'ADD', '+', 'Add the attention output back to the layer input.', sequence(277), 'output');
  add('ffnorm', 'Feed-forward LayerNorm', 'NORM', 'σ', 'Normalize the result before the feed-forward sublayer.', sequence(281));
  add('fc1', 'Expand hidden features', 'LINEAR', 'ƒ', 'The feed-forward network expands each position from 32 to 64 features.',
    sequence(250, 64), 'mlp');
  add('gelu', 'Apply GELU', 'GELU', 'ƒ', 'GELU transforms the expanded features independently at every position.',
    sequence(251, 64), 'mlp');
  add('fc2', 'Project back to model width', 'LINEAR', 'ƒ', 'The feed-forward output is projected back to 32 features.', sequence(252), 'mlp');
  add('out', 'Encoder block output', 'ADD', '+', 'Add the feed-forward update to the attention residual stream.', sequence(284), 'output');
}

step('output', 'norm', 'Final LayerNorm', 'NORM', 'σ', 'Normalize the final encoder sequence, including [CLS].', sequence(384), 'output');
step('output', 'cls-readout', 'Read the final [CLS] vector', 'READOUT', '⇥',
  'The classifier reads the vector at position 0. Patch vectors contribute through attention.',
  view('matrix', [1, width], [1, width], 545), 'output');
step('output', 'classification', 'Classification logits', 'CLASSES', 'ƒ',
  'The linear classifier returns a score for each of five demonstration classes. Softmax gives the probabilities shown below.',
  view('matrix', [1, 5], [1, 5], 546), 'output');

export const vitModel = {
  id: 'vit', title: 'Vision Transformer', family: 'Vision encoder', feature: 'ViT · Image classification', hue: 46,
  description: 'Follow an image through patch projection, bidirectional attention, and the [CLS] classifier.',
  config: { imageClassifier: true, encoderLayers: 3, heads, kvHeads: heads },
  captureOnly: true, reference, defaultStep: 'pixels', steps,
  groups: [
    { key: 'image', label: 'Image and patches', index: 'IMG', section: 'INPUT', icon: 'grid' },
    ...Array.from({ length: 3 }, (_, i) => ({ key: 'v' + (i + 1), label: 'Encoder block ' + (i + 1),
      index: i + 1, section: i === 0 ? 'ENCODER' : '', icon: 'layers' })),
    { key: 'output', label: 'Classification head', index: 'OUT', section: 'OUTPUT', icon: 'output' },
  ],
};

export function validViTInputs(inputs, ids) {
  const image = inputs?.image;
  return image?.width === 16 && image.height === 16 && Array.isArray(image.rgb) && image.rgb.length === 768 &&
    image.rgb.every(value => Number.isInteger(value) && value >= 0 && value <= 255) &&
    Array.isArray(ids) && ids.length === 0;
}

const equal = (a, b) => JSON.stringify(a) === JSON.stringify(b);
const close = (a, b) => Math.abs(a - b) < 1e-6;
function softmax(row) {
  const max = Math.max(...row);
  const values = row.map(value => Math.exp(value - max));
  const sum = values.reduce((a, b) => a + b, 0);
  return values.map(value => value / sum);
}

export function validateViTTrace(trace, inputs, classes) {
  const { rgb } = inputs.image;
  const pixels = (x, y, c) => rgb[(y * 16 + x) * 3 + c] / 127.5 - 1;
  if (!trace.pixels.rows.every((row, y) => row.every((value, col) => close(value, pixels(col % 16, y, Math.floor(col / 16))))) ||
      !trace.patches.variants.every((channel, c) => channel.rows.every((row, patch) =>
        row.every((value, i) => close(value, pixels((patch % 4) * 4 + i % 4, Math.floor(patch / 4) * 4 + Math.floor(i / 4), c))))) ||
      !trace.patches.rows.every((row, i) => equal(row, trace.patches.variants.flatMap(channel => channel.rows[i]).slice(0, preview.columns)))) {
    throw new Error('Recorded ViT patches do not match the input image.');
  }
  if (!equal(trace.conv.rows, trace['patch-embed'].rows) ||
      !equal(trace['cls-embed'].rows.slice(1), trace['patch-embed'].rows) ||
      !equal(trace['cls-readout'].rows, trace.norm.rows.slice(0, 1))) {
    throw new Error('Recorded ViT convolution or CLS readout is inconsistent.');
  }
  for (let layer = 1; layer <= 3; layer++) {
    const scores = trace['v' + layer + '-scores'], attn = trace['v' + layer + '-attn'];
    if (!equal(scores.rows, scores.variants[0].rows) || !equal(attn.rows, attn.variants[0].rows) ||
        !scores.variants.every((head, i) => head.rows.every((row, q) =>
          softmax(row).every((p, k) => close(p, attn.variants[i].rows[q][k]))))) {
      throw new Error('Recorded ViT attention does not match its scores.');
    }
  }
  const probabilities = softmax(trace.classification.rows[0]);
  if (!Array.isArray(classes) || classes.length !== probabilities.length ||
      new Set(classes.map(item => item?.id)).size !== probabilities.length ||
      !classes.every((item, i) => Number.isInteger(item?.id) && item.id >= 0 && item.id < probabilities.length &&
        Number.isFinite(item.p) && item.p >= 0 && item.p <= 1 && close(item.p, probabilities[item.id]) &&
        (i === 0 || classes[i - 1].p >= item.p))) {
    throw new Error('Invalid ViT class probabilities.');
  }
}
