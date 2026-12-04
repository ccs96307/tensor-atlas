import { validRgbImage } from './pinned-tensors.mjs';
import { validateWindowLayer, windowContext, windowDecoderViews } from './window-attention.mjs';

const upstream = 'https://github.com/huggingface/transformers/blob/v5.25.1/src/transformers/models/';
export const gemma3Sources = {
  siglip: { name: 'modeling_siglip.py', url: upstream + 'siglip/modeling_siglip.py' },
};
const gemma3Reference = upstream + 'gemma3/modeling_gemma3.py';
const layerTypes = [...Array(5).fill('sliding_attention'), 'full_attention'];
const { tokens, sequence, mask, attention } = windowDecoderViews('gemma3', 32, 4, 2);

export const gemma3Adapter = {
  kind: 'hf-gemma3-pytorch', className: 'Gemma3ForConditionalGeneration', example: 'gemma3-pytorch',
  slidingWindow: true, multimodal: true, transformersVersion: '5.25.1',
  sourceHash: '6df259d0ed8d5341dd05d4911b276b05464a57a629b6ca3a0065eec8f12eec89',
  visionSourceHash: '9e24072cbd8022d386f7a4579f86e907fe97f3b58481d2987a86017324da34bb',
};

const fixed = (layout, shape, display, line, file = 'gemma3') =>
  ({ layout, shape: () => shape, display: () => display, line, file, dtype: 'float32' });
const visionStates = (line, file = 'siglip', length = 16, width = 24) =>
  fixed('sequence', [1, length, width], [length, width], line, file);
const visionAttention = {
  ...fixed('attention', [1, 4, 16, 16], [16, 16], 241, 'siglip'), causal: false,
  preview: { rows: 16, columns: 16 },
  variants: Array.from({ length: 4 }, (_, i) => ({ label: 'H' + (i + 1),
    ...fixed('attention', [16, 16], [16, 16], 241, 'siglip') })),
};
const steps = [];
function step(group, id, label, badge, glyph, copy, contract, tone = '') {
  steps.push({ id, group, label, badge, glyph, copy, contract, tone });
}

step('text', 'tokens', 'Prompt and image slots', 'IDS', 'ID',
  'Four image placeholders follow the start token, then the prompt’s UTF-8 bytes.', tokens);
step('text', 'embed', 'Scaled token embeddings', 'LOOKUP', 'E',
  'Gemma 3 embeds the prompt and scales the vectors by the square root of the text hidden width. Image slots initially use a substitute embedding.',
  sequence(851));
step('image', 'pixels', 'Normalized RGB image', 'INPUT', '▦', 'The SigLIP tower receives the captured 16 × 16 image scaled to [−1, 1].',
  fixed('image', [1, 3, 16, 16], [16, 48], null, null));
step('image', 'patch-embed', 'SigLIP patch projection', 'CONV2D', '▦',
  'A strided convolution projects the image into 16 patch vectors. Each display row corresponds to one patch.',
  fixed('grid', [1, 24, 4, 4], [16, 24], 178, 'siglip'));
step('image', 'vision-pos', 'Add patch positions', 'POS', '+', 'SigLIP adds its learned position embeddings to the raster-ordered patches.',
  visionStates(184));
for (let i = 1; i <= 2; i++) {
  const group = 'v' + i;
  step(group, group + '-attn', 'SigLIP self-attention', 'ATTN', 'A', 'All image patches attend to one another in the vision tower.',
    visionAttention, 'attention');
  step(group, group + '-out', 'Vision block output', 'RESIDUAL', '+', 'The block applies attention and the MLP with residual updates.',
    visionStates(354), 'output');
}
step('projector', 'vision-norm', 'Vision final LayerNorm', 'NORM', 'σ', 'Normalize the encoded visual sequence before the multimodal projector.',
  visionStates(611));
step('projector', 'vision-pool', 'Average neighboring patches', 'AVG POOL', '⊞',
  'Average each 2 × 2 neighborhood. Sixteen vision patches become four pooled vectors.',
  fixed('grid', [1, 24, 2, 2], [4, 24], 661));
step('projector', 'project-norm', 'Normalize pooled features', 'RMSNorm', 'σ', 'Normalize the four pooled features before projection.',
  visionStates(665, 'gemma3', 4));
step('projector', 'project', 'Project into text space', 'LINEAR', 'ƒ', 'Map the four visual features from 24 to 32 channels.',
  visionStates(667, 'gemma3', 4, 32), 'mlp');
step('fusion', 'image-mask', 'Image placeholder mask', 'MASK', '◇', 'True marks the four token embeddings replaced by image features.',
  { ...sequence(788, 1), dtype: 'bool' });
step('fusion', 'image-block', 'Image attention block IDs', 'BLOCK', 'ID',
  'The four image slots share block 0 and can attend to one another in both directions. Text positions have block ID −1.',
  { layout: 'block-ids', shape: n => [1, n], display: n => [1, n], line: 678, file: 'gemma3', dtype: 'int64',
    preview: { rows: windowContext, columns: windowContext } });
step('fusion', 'fusion', 'Insert image vectors', 'SCATTER', '↳',
  'The captured scatter inserts the four projected vectors into the prompt. This is the sequence passed to the decoder.',
  sequence(863), 'output');
for (const [i, type] of layerTypes.entries()) {
  const group = 'd' + (i + 1);
  const local = type === 'sliding_attention';
  const add = (id, ...args) => step(group, group + '-' + id, ...args);
  add('norm', 'Input RMSNorm', 'NORM', 'σ', 'Normalize the fused sequence before self-attention.', sequence(384));
  add('mask', local ? 'Local multimodal mask' : 'Global multimodal mask', local ? 'LOCAL' : 'GLOBAL', '▦',
    local ? 'The window drops older keys. The image block can see its own patches in both directions.' :
      'The full causal prefix remains visible. Only positions in the same image block can see one another in both directions.',
    mask(269), 'attention');
  add('attn', local ? 'Local attention weights' : 'Global attention weights', 'GQA', 'A',
    'Inspect the four query heads after the actual additive mask and softmax.',
    { ...attention(272), causal: false }, 'attention');
  add('attn-norm', 'Post-attention RMSNorm', 'NORM', 'σ', 'Normalize the attention output before the residual update.', sequence(394));
  add('ffnorm', 'Pre-feed-forward RMSNorm', 'NORM', 'σ', 'Normalize the residual stream before the MLP.', sequence(398));
  add('mlp', 'GELU-gated feed-forward', 'MLP', 'ƒ', 'The activated gate modulates the expanded features before projection.',
    sequence(399), 'mlp');
  add('out', 'Decoder block output', 'ADD', '+', 'The normalized feed-forward output is added back to the sequence.',
    sequence(401), 'output');
}
step('output', 'norm', 'Final RMSNorm', 'NORM', 'σ', 'Normalize the final hidden states before vocabulary projection.',
  sequence(546), 'output');
step('output', 'head', 'Vocabulary logits', 'LOGITS', 'ƒ', 'Project the final hidden states to vocabulary logits. The ranking uses the last position.',
  sequence(997, 259), 'output');

export const gemma3Model = {
  id: 'gemma3', title: 'Gemma 3', family: 'Multimodal decoder', feature: 'SigLIP · Local + global', hue: 300,
  description: 'Follow images from SigLIP patches through the multimodal projector, then compare local and global attention on the fused sequence.',
  reference: gemma3Reference, captureOnly: true, defaultStep: 'pixels', steps,
  config: { multimodal: true, media: 'image', mediaToken: 259, reservedTokens: 5, context: windowContext,
    encoderLayers: 2, decoderLayers: 6, heads: 4, kvHeads: 2, slidingWindow: true },
  groups: [
    { key: 'text', label: 'Text input', index: 'TXT', section: 'INPUTS', icon: 'grid' },
    { key: 'image', label: 'Image patches', index: 'IMG', icon: 'grid' },
    ...[1, 2].map(i => ({ key: 'v' + i, label: 'SigLIP block ' + i, index: i, section: i === 1 ? 'VISION ENCODER' : '', icon: 'layers' })),
    { key: 'projector', label: 'Multimodal projector', index: 'PROJ', icon: 'output' },
    { key: 'fusion', label: 'Image–text fusion', index: 'JOIN', section: 'MULTIMODAL DECODER', icon: 'flow' },
    ...layerTypes.map((type, i) => ({
      key: 'd' + (i + 1), label: 'Layer ' + (i + 1) + (type === 'sliding_attention' ? ' · Local window' : ' · Global causal'),
      index: String(i + 1), icon: 'layers', compareWith: type === 'sliding_attention' ? 'd6' : 'd5',
    })),
    { key: 'output', label: 'Output projection', index: 'OUT', section: 'OUTPUT', icon: 'output' },
  ],
};

const equal = (a, b) => JSON.stringify(a) === JSON.stringify(b);
export function validGemma3Inputs(inputs) {
  return inputs.video === undefined && validRgbImage(inputs.image, 16, 16) && equal(inputs.layerTypes, layerTypes);
}

export function validateGemma3Trace(trace, inputs, ids) {
  const blockIds = trace['image-block'].rows[0];
  const isImage = id => id === gemma3Model.config.mediaToken;
  if (!ids.every((id, i) => blockIds[i] === (isImage(id) ? 0 : -1))) {
    throw new Error('Recorded Gemma 3 image block does not match the input slots.');
  }
  if (!trace.pixels.rows.every((row, y) => row.every((value, col) =>
    Math.abs(value - (inputs.image.rgb[(y * 16 + col % 16) * 3 + Math.floor(col / 16)] / 127.5 - 1)) < 1e-6))) {
    throw new Error('Recorded Gemma 3 pixels do not match the input image.');
  }
  const matchesFusion = trace.fusion.rows.every((row, i) => {
    const image = isImage(ids[i]);
    return trace['image-mask'].rows[i][0] === image && equal(row, image ? trace.project.rows[i - 1] : trace.embed.rows[i]);
  });
  if (!matchesFusion) throw new Error('Recorded Gemma 3 fusion does not match the input embeddings.');
  for (const [i, type] of layerTypes.entries()) {
    const group = 'd' + (i + 1);
    const causalOrImage = (query, key) => key <= query || (blockIds[query] >= 0 && blockIds[query] === blockIds[key]);
    validateWindowLayer(trace[group + '-mask'], trace[group + '-attn'],
      type === 'sliding_attention' ? inputs.slidingWindow : null, 'Gemma 3', causalOrImage);
  }
}
