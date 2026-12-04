const upstream = id => 'https://github.com/huggingface/transformers/blob/v5.25.1/src/transformers/models/' + id + '/modeling_' + id + '.py';
export const kimiSources = {
  kimi: { name: 'modeling_kimi_k25.py', url: upstream('kimi_k25') },
  cache: { name: 'cache_utils.py', url: 'https://github.com/huggingface/transformers/blob/v5.25.1/src/transformers/cache_utils.py' },
  text: { name: 'modeling_deepseek_v3.py', url: upstream('deepseek_v3') },
};
export const imageToken = 259;
const videoToken = 260;
const videoFrames = 3;
const patchesPerFrame = 8;
export const kimiVideoExample = 'kimi_k25-video-pytorch';
export const kimiCacheExample = 'kimi_k25-cache-pytorch';
export const kimiVideoCacheExample = 'kimi_k25-video-cache-pytorch';
export const kimiAdapter = {
  kind: 'hf-kimi_k25-pytorch', example: 'kimi_k25-pytorch', extraExamples: [kimiVideoExample, kimiCacheExample, kimiVideoCacheExample], className: 'Kimi_K25ForConditionalGeneration',
  transformersVersion: '5.25.1', multimodal: true, routeScale: 2.827,
  sourceHash: '855a1ffa5ee8c44708dde8b8e8d6d7f3e33b229dec4897506d450f18dfe502e3',
  cacheSourceHash: '3b3a1f2bcddf9c1a125ead1e6c75b374787a1d0a06e681c3900a8a9551a24e27',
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
function attention(line, file, causal, patches = 16) {
  const grid = n => causal ? [n, n] : [patches, patches];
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
  id: 'kimi_k25', title: 'Kimi K2.5', family: 'Multimodal MoE', feature: 'Image · Video · MLA · MoE', hue: 163,
  description: 'Follow an image and a prompt through the vision encoder, patch merger, multimodal projector, and MoE decoder.',
  captureOnly: true, reference: kimiSources.kimi.url, defaultStep: 'tokens', steps,
  config: { multimodal: true, context: 40, reservedTokens: 5, media: 'image', mediaToken: imageToken, encoderLayers: 2, decoderLayers: 2, heads: 4, kvHeads: 4, experts: 4 },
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

const frameViews = contract => Array.from({ length: videoFrames }, (_, i) => ({
  label: 'Frame ' + (i + 1), ...contract,
}));
const framePatchView = flat('patches', [8, 3, 4, 4], [8, 48], null, null);
const videoOverrides = {
  tokens: { label: 'Prompt and video slots', copy: 'A start token and two video placeholders precede the UTF-8 bytes of the prompt. The slots represent two spatial regions pooled across all three frames.' },
  embed: { copy: 'The text embedding table supplies one vector per position. Kimi looks up token 0 at each video slot before fusion.' },
  pixels: { label: 'Video frame patches', copy: 'Three 16 × 8 frames are normalized to [−1, 1] and split into eight 4 × 4 patches each. Choose a frame to see its patch rows.',
    contract: { ...flat('patches', [24, 3, 4, 4], [24, 48], null, null), variants: frameViews(framePatchView) } },
  'image-grid': { id: 'video-grid', label: 'Video grid', copy: 'The model receives three frames, each with two patch rows and four patch columns.' },
  'patch-embed': { copy: 'A strided convolution embeds each patch. The vision tower adds learned spatial positions and a sinusoidal offset for the frame.',
    contract: matrix(24, 32, 154) },
  'vision-norm': { copy: 'Compare the normalized features for a patch at the same position in different frames before pooling.',
    contract: { ...matrix(24, 32, 537), variants: frameViews(matrix(8, 32, 537)) } },
  'vision-merge': { label: 'Pool frames and pack 2 × 2 patches',
    copy: 'Kimi averages corresponding patches across the three frames, then packs four pooled patches into each of the two spatial groups. Offsets 0–3 run in row-major order inside each group.',
    contract: { ...flat('merged', [2, 4, 32], [2, 128], 538, 'kimi'),
      variants: Array.from({ length: 4 }, (_, i) => ({ label: 'Offset ' + i, ...matrix(2, 32, 538) })) } },
  project: { contract: flat('merged', [2, 1, 32], [2, 32], 563, 'kimi') },
  'image-mask': { id: 'video-mask', label: 'Video placeholder mask', copy: 'True marks the two sequence positions reserved for pooled video vectors.',
    contract: sequence(643, 'kimi', 1, 'bool') },
  fusion: { label: 'Insert video vectors', copy: 'Masked scatter replaces the two video placeholder embeddings with projected vectors. This fused sequence enters the text decoder.',
    contract: sequence(707) },
};
for (const group of ['v1', 'v2']) {
  videoOverrides[group + '-attn'] = {
    copy: 'Vision attention spans all 24 patches across the three frames. Query and key indices 0–7, 8–15, and 16–23 correspond to frames 1–3.',
    contract: { ...attention(279, 'kimi', false, 24), preview: { rows: 24, columns: 24 } },
  };
  videoOverrides[group + '-out'] = { contract: matrix(24, 32, 395) };
}
const temporalSteps = [
  { id: 'merge-index', label: 'Scatter destinations', badge: 'INDEX', glyph: '↳', group: 'projector', tone: '',
    copy: 'Rows are frames and columns are patches. Equal destinations identify the patches that contribute to the same pooled position.',
    contract: { ...flat('frame-grid', [24], [3, 8], 470, 'kimi'), dtype: 'int64' } },
  { id: 'frame-weight', label: 'Temporal averaging weights', badge: '1 / T', glyph: '÷', group: 'projector', tone: '',
    copy: 'Each patch contributes one third of its hidden vector to its scatter destination. This is the weight recorded from the upstream temporal merge.',
    contract: flat('frame-grid', [24], [3, 8], 473, 'kimi') },
];

export const kimiVideoModel = {
  ...kimiModel,
  description: 'Follow three video frames through cross-frame attention, temporal pooling, and fusion with text.',
  config: { ...kimiModel.config, media: 'video', mediaToken: videoToken, reservedTokens: 3 },
  steps: kimiModel.steps.flatMap(step => {
    const observed = { ...step, ...videoOverrides[step.id] };
    return step.id === 'vision-merge' ? [...temporalSteps, observed] : [observed];
  }),
  groups: kimiModel.groups.map(group => group.key === 'image' ? { ...group, label: 'Video frame patches', index: 'VID' } :
    group.key === 'fusion' ? { ...group, label: 'Video–text fusion' } : group),
};

const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
const validRgb = (rgb, size) => Array.isArray(rgb) && rgb.length === size &&
  rgb.every(value => Number.isInteger(value) && value >= 0 && value <= 255);

export function validKimiMedia(inputs, media) {
  if (media === 'video') {
    const { video } = inputs;
    return inputs.image === undefined && video?.width === 16 && video.height === 8 &&
      Array.isArray(video.frames) && video.frames.length === videoFrames && video.frames.every(rgb => validRgb(rgb, 16 * 8 * 3));
  }
  const { image } = inputs;
  return inputs.video === undefined && image?.width === 16 && image.height === 16 && validRgb(image.rgb, 16 * 16 * 3);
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
      Boolean(tensor.routes) !== ((expected.operation ?? expected.id) === 'd2-router')) {
    throw new Error('Invalid Kimi K2.5 tensor variants.');
  }
  contract.variants?.forEach((variant, index) => {
    if (tensor.variants[index].label !== variant.label) throw new Error('Invalid Kimi K2.5 tensor variant.');
    verify(raw.variants[index], tensor.variants[index], variant);
  });
  if (contract.layout === 'cache' && !same(tensor.rows, tensor.variants[0].rows)) {
    throw new Error('Invalid cache latent view.');
  }
  if (contract.layout === 'attention' && contract.preview && (!same(tensor.rows, tensor.variants[0].rows) ||
      !tensor.variants.every(head => head.rows.every(row => Math.abs(row.reduce((sum, value) => sum + value, 0) - 1) < 1e-5)))) {
    throw new Error('Invalid cross-frame attention weights.');
  }
}

export function validateKimiFusion(trace, inputs, ids, config) {
  const video = config.media === 'video';
  const frames = video ? inputs.video.frames : [inputs.image.rgb];
  if (!same(trace[config.media + '-grid'].rows, [[frames.length, video ? 2 : 4, 4]])) {
    throw new Error('Invalid Kimi K2.5 media grid.');
  }
  function verifyPatches(rows, rgb) {
    rows.forEach((row, patch) => row.forEach((value, col) => {
      const y = Math.floor(patch / 4) * 4 + Math.floor(col % 16 / 4);
      const x = patch % 4 * 4 + col % 4;
      if (Math.abs(value - (rgb[(y * 16 + x) * 3 + Math.floor(col / 16)] / 127.5 - 1)) > 1e-6) {
        throw new Error('Recorded patches do not match the input ' + config.media + '.');
      }
    }));
  }
  if (video) {
    const patchViews = trace.pixels.variants;
    patchViews.forEach((frame, i) => verifyPatches(frame.rows, frames[i]));
    if (!trace.pixels.rows.every((row, i) => same(row, patchViews[Math.floor(i / patchesPerFrame)].rows[i % patchesPerFrame]))) {
      throw new Error('Recorded video patch views do not match the input tensor.');
    }
    validateTemporalMerge(trace);
  } else verifyPatches(trace.pixels.rows, frames[0]);
  trace.fusion.rows.forEach((row, i) => {
    const slot = ids[i] === config.mediaToken;
    const original = slot ? trace.project.rows[i - 1] : trace.embed.rows[i];
    if (slot !== trace[config.media + '-mask'].rows[i][0] || !same(row, original)) {
      throw new Error('Recorded fusion does not match the media mask and input embeddings.');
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


function validateTemporalMerge(trace) {
  const destinations = trace['merge-index'].rows;
  const weights = trace['frame-weight'].rows;
  const vision = trace['vision-norm'];
  const pooled = trace['vision-merge'];
  const spatialOrder = [0, 1, 4, 5, 2, 3, 6, 7];
  if (!destinations.every(row => same(row, spatialOrder)) ||
      !weights.every(row => row.every(value => Math.abs(value - 1 / videoFrames) < 1e-6)) ||
      !vision.rows.every((row, i) => same(row, vision.variants[Math.floor(i / patchesPerFrame)].rows[i % patchesPerFrame]))) {
    throw new Error('Invalid temporal pooling inputs.');
  }
  pooled.variants.forEach((offset, i) => offset.rows.forEach((row, group) => {
    const patch = spatialOrder.indexOf(group * 4 + i);
    const matches = row.every((value, col) => {
      const sum = vision.variants.reduce((total, frame, frameIndex) =>
        total + frame.rows[patch][col] * weights[frameIndex][patch], 0);
      return Math.abs(value - sum) < 1e-6;
    });
    if (!matches || (i === 0 && !same(row, pooled.rows[group]))) {
      throw new Error('Recorded temporal merge does not match its weighted frame features.');
    }
  }));
}
