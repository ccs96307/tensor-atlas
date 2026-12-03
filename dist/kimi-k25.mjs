const upstream = id => 'https://github.com/huggingface/transformers/blob/v5.25.1/src/transformers/models/' + id + '/modeling_' + id + '.py';
export const kimiSources = {
  kimi: { name: 'modeling_kimi_k25.py', url: upstream('kimi_k25') },
  text: { name: 'modeling_deepseek_v3.py', url: upstream('deepseek_v3') },
};
export const imageToken = 259;
export const imageTokenCount = 4;
export const kimiAdapter = {
  kind: 'hf-kimi_k25-pytorch', example: 'kimi_k25-pytorch', className: 'Kimi_K25ForConditionalGeneration',
  transformersVersion: '5.25.1', multimodal: true, routeScale: 2.827,
  sourceHash: '855a1ffa5ee8c44708dde8b8e8d6d7f3e33b229dec4897506d450f18dfe502e3',
  textSourceHash: '5d7d49e04ff97409400f186879f3464beb6bd2c5a4a562426ebb6e142a331a2e',
};

const steps = [];
let group;
function step(id, label, badge, glyph, copy, contract, tone = '') {
  steps.push({ id, group, label, badge, glyph, copy, contract, tone });
}
const view = (layout, shape, display, line, file = 'kimi', dtype = 'float32') =>
  ({ layout, shape, display, line, file, dtype });
const sequence = (line, file = 'kimi', width = 32, dtype = 'float32') =>
  view('sequence', n => [1, n, width], n => [n, width], line, file, dtype);
const matrix = (height, width, line, file = 'kimi', dtype = 'float32') => {
  const shape = n => [height ?? n, width];
  return view('matrix', shape, shape, line, file, dtype);
};
const flat = (layout, shape, display, line, file) => view(layout, () => shape, () => display, line, file);
function attention(line, file, causal) {
  const grid = n => causal ? [n, n] : [16, 16];
  return {
    ...view('attention', n => [1, 4, ...grid(n)], grid, line, file), causal,
    variants: Array.from({ length: 4 }, (_, i) => ({
      label: 'H' + (i + 1), ...view('attention', grid, grid, line, file),
    })),
  };
}

group = 'text';
step('tokens', 'Prompt and image slots', 'IDS', 'ID',
  'The sequence begins with a start token and four image placeholders, followed by the UTF-8 bytes of the prompt.',
  view('tokens', n => [1, n], n => [1, n], null, null, 'int64'));
step('embed', 'Text embedding', 'LOOKUP', 'E',
  'The text embedding table supplies one vector per position. Kimi looks up token 0 at each image slot before fusion.', sequence(678));
group = 'image';
step('pixels', 'RGB patches', 'RGB', '▦',
  'The image is resized to 16 × 16 and normalized to [−1, 1]. Each row shows one 4 × 4 patch with its channels flattened in RGB order.',
  flat('patches', [16, 3, 4, 4], [16, 48], null, null));
step('image-grid', 'Image grid', 'T × H × W', '⊞',
  'The model receives one frame with four patch rows and four patch columns.',
  matrix(1, 3, null, null, 'int64'));
step('patch-embed', 'Patch and position embedding', 'CONV + POS', 'E',
  'A strided convolution maps each image patch to a vector. The vision tower adds its positional embedding.',
  matrix(16, 32, 154));
for (let i = 1; i <= 2; i++) {
  group = 'v' + i;
  step(group + '-attn', 'Vision self-attention', 'ATTN', 'A',
    'Every patch can attend to every patch in the image. Select a head to examine the attention matrix.',
    attention(279, 'kimi', false), 'attention');
  step(group + '-out', 'Vision block output', 'RESIDUAL', '+',
    'The block adds the attention and feed-forward updates to the patch vectors.', matrix(16, 32, 395), 'output');
}
group = 'projector';
step('vision-norm', 'Vision final LayerNorm', 'NORM', 'σ',
  'The vision tower normalizes each contextualized patch before merging.', matrix(16, 32, 537));
step('vision-merge', 'Merge 2 × 2 patch neighborhoods', 'MERGE', '⊞',
  'Four spatial neighborhoods are packed into four blocks. Each block preserves its four patch vectors in flattened display columns.',
  flat('merged', [4, 4, 32], [4, 128], 538, 'kimi'));
step('project', 'Vision-to-text projection', 'MLP', 'ƒ',
  'The multimodal projector normalizes each group, then transforms its concatenated features into a vector in the text decoder’s hidden space.',
  flat('merged', [4, 1, 32], [4, 32], 563, 'kimi'), 'mlp');
group = 'fusion';
step('image-mask', 'Image placeholder mask', 'MASK', '◇',
  'True marks the sequence positions reserved for image vectors.', sequence(635, 'kimi', 1, 'bool'));
step('fusion', 'Insert image vectors', 'SCATTER', '↳',
  'Masked scatter replaces the four placeholder embeddings with the projected vision vectors. This fused sequence enters the text decoder.', sequence(698), 'output');
for (let i = 1; i <= 2; i++) {
  group = 'd' + i;
  step(group + '-kv', 'MLA compressed KV projection', 'MLA', 'KV',
    'The first eight features hold the compressed KV latent. The last four hold the separate rotary key features.',
    sequence(429, 'text', 12));
  step(group + '-attn', 'Causal self-attention', 'MLA', 'A',
    'Image features and text share the same causal sequence. Each position can attend to itself and preceding positions.',
    attention(253, 'text', true), 'attention');
  if (i === 2) {
    const logits = matrix(null, 4, 134, 'text');
    step('d2-router', 'Select two routed experts', 'TOP-2', '◇',
      'The router picks two experts per position. The recorded mixing weights include the 2.827 routing multiplier, so they can exceed 1.',
      { ...logits, variants: [
        { label: 'Logits', ...logits },
        { label: 'Expert IDs', ...matrix(null, 2, 151, 'text', 'int64') },
        { label: 'Scaled weights', ...matrix(null, 2, 156, 'text') },
      ] }, 'mlp');
  }
  step(group + '-mlp', i === 1 ? 'Dense SwiGLU' : 'Routed and shared experts', 'MLP', 'ƒ',
    i === 1 ? 'The first decoder block uses a dense feed-forward network.' : 'The decoder sums the weighted routed expert output and the shared expert output.',
    sequence(i === 1 ? 513 : 220, 'text'), 'mlp');
  step(group + '-out', 'Decoder block output', 'RESIDUAL', '+',
    'The block adds the feed-forward output back to the sequence.', sequence(514, 'text'), 'output');
}
group = 'output';
step('norm', 'Final RMSNorm', 'NORM', 'σ',
  'The language model normalizes the final sequence features.', sequence(617, 'text'));
step('head', 'LM head', 'LOGITS', 'ƒ',
  'Every position is projected to vocabulary logits. The ranking uses the softmax at the final position.', sequence(838, 'kimi', 260), 'output');

export const kimiModel = {
  id: 'kimi_k25', title: 'Kimi K2.5', family: 'Multimodal MoE', feature: 'Vision · MLA · MoE', hue: 163,
  description: 'Follow an image and a prompt through the vision encoder, patch merger, multimodal projector, and MoE decoder.',
  captureOnly: true, reference: kimiSources.kimi.url, defaultStep: 'tokens', steps,
  config: { multimodal: true, context: 40, reservedTokens: 5, encoderLayers: 2, decoderLayers: 2, heads: 4, kvHeads: 4, experts: 4 },
  groups: [
    ['text', 'Text input', 'TXT', 'INPUTS', 'grid'],
    ['image', 'Image patches', 'IMG', '', 'grid'],
    ['v1', 'Vision block 1', 1, 'VISION ENCODER', 'layers'],
    ['v2', 'Vision block 2', 2, '', 'layers'],
    ['projector', 'Multimodal projector', 'PROJ', '', 'output'],
    ['fusion', 'Image–text fusion', 'JOIN', 'MULTIMODAL DECODER', 'flow'],
    ['d1', 'Dense decoder block', 1, '', 'layers'],
    ['d2', 'MoE decoder block', 2, '', 'layers'],
    ['output', 'Output projection', 'OUT', 'OUTPUT', 'output'],
  ].map(([key, label, index, section, icon]) => ({ key, label, index, section, icon })),
};

const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
export function validKimiImage(image) {
  return image?.width === 16 && image.height === 16 &&
    Array.isArray(image.rgb) && image.rgb.length === 16 * 16 * 3 &&
    image.rgb.every(value => Number.isInteger(value) && value >= 0 && value <= 255);
}

export function validateKimiStep(expected, raw, tensor, n) {
  function verify(data, target, contract) {
    if (data.layout !== contract.layout || data.dtype !== contract.dtype ||
        !same(target.dims, contract.shape(n)) || !same(target.storedView, contract.display(n)) ||
        data.capture?.line !== contract.line || data.capture?.file !== contract.file ||
        data.capture?.kind !== (contract.line === null ? 'input' : 'upstream') ||
        (contract.dtype === 'bool' && !target.rows.every(row => row.every(value => typeof value === 'boolean'))) ||
        (contract.dtype === 'int64' && !target.rows.every(row => row.every(Number.isSafeInteger)))) {
      throw new Error('Invalid Kimi K2.5 tensor layout or provenance.');
    }
    Object.assign(target, { capture: { line: contract.line, file: contract.file }, dtype: contract.dtype, layout: contract.layout });
  }
  const contract = expected.contract;
  verify(raw, tensor, contract);
  if ((tensor.variants?.length ?? 0) !== (contract.variants?.length ?? 0) ||
      (tensor.attention ? tensor.causal : undefined) !== contract.causal ||
      Boolean(tensor.routes) !== (expected.id === 'd2-router')) {
    throw new Error('Invalid Kimi K2.5 tensor variants.');
  }
  contract.variants?.forEach((variant, index) => {
    if (tensor.variants[index].label !== variant.label) throw new Error('Invalid Kimi K2.5 tensor variant.');
    verify(raw.variants[index], tensor.variants[index], variant);
  });
}

export function validateKimiFusion(trace, image, ids) {
  if (!same(trace['image-grid'].rows, [[1, 4, 4]])) throw new Error('Invalid Kimi K2.5 image grid.');
  trace.pixels.rows.forEach((row, patch) => row.forEach((value, col) => {
    const y = Math.floor(patch / 4) * 4 + Math.floor(col % 16 / 4);
    const x = patch % 4 * 4 + col % 4;
    if (Math.abs(value - (image.rgb[(y * 16 + x) * 3 + Math.floor(col / 16)] / 127.5 - 1)) > 1e-6) {
      throw new Error('Recorded patches do not match the input image.');
    }
  }));
  trace.fusion.rows.forEach((row, i) => {
    const slot = ids[i] === imageToken;
    const original = slot ? trace.project.rows[i - 1] : trace.embed.rows[i];
    if (slot !== trace['image-mask'].rows[i][0] || !same(row, original)) {
      throw new Error('Recorded fusion does not match the image mask and input embeddings.');
    }
  });
  const router = trace['d2-router'];
  const [, experts, weights] = router.variants;
  if (!same(router.rows, router.variants[0].rows) ||
      !experts.rows.every((row, i) => row.every((id, j) => id === router.routes[i][j].id && weights.rows[i][j] === router.routes[i][j].weight)) ||
      !router.routes.every(([a, b]) => a.id !== b.id && Math.abs(a.weight + b.weight - kimiAdapter.routeScale) < 1e-5)) {
    throw new Error('Recorded expert routing does not match the router tensors.');
  }
}
