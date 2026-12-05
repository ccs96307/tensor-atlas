import { validRgbImage } from './pinned-tensors.mjs';
import { windowContext, windowDecoderViews } from './window-attention.mjs';

const file = 'qwen3_vl';
const videoContext = 64;
export const qwen3vlVideoExample = 'qwen3_vl-video-pytorch';
const heads = 4;
const width = 32;
const { tokens, sequence, attention } = windowDecoderViews(file, width, heads, 2);
const reference = 'https://github.com/huggingface/transformers/blob/v5.25.1/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py';
export const qwen3vlAdapter = {
  kind: 'hf-qwen3_vl-pytorch', example: 'qwen3_vl-pytorch', className: 'Qwen3VLForConditionalGeneration',
  sourceHash: '7f89585536be4f97f77cb37c8f3d5d80720fd541f6b81fe3b620fbac1e68117b',
  transformersVersion: '5.25.1', extraExamples: [qwen3vlVideoExample], multimodal: true, pinnedTensors: true,
};

function matrix(rows, columns, line, dtype = 'float32') {
  const shape = () => [rows, columns];
  return { shape, display: shape, layout: 'matrix', line, file: line === null ? null : file, dtype };
}
const packed = { ...matrix(16, 96, null), layout: 'patches', preview: { rows: 16, columns: 16 } };
const positions = {
  shape: n => [3, 1, n], display: n => [3, n], layout: 'mrope', dtype: 'int64', line: 811, file,
  preview: { rows: 3, columns: windowContext },
};
const visionAttention = {
  ...attention(236), causal: false,
  shape: () => [1, heads, 16, 16], display: () => [16, 16],
  variants: attention(236).variants.map(view => ({ ...view, shape: () => [16, 16], display: () => [16, 16] })),
};

const steps = [];
function step(group, id, label, badge, glyph, copy, contract, tone = '') {
  steps.push({ id, group, label, badge, glyph, copy, contract, tone });
}
step('text', 'tokens', 'Prompt and image slots', 'IDS', 'ID',
  'A start token and four image placeholders precede the prompt’s UTF-8 bytes.', tokens);
step('text', 'embed', 'Text token embeddings', 'LOOKUP', 'E',
  'The embedding lookup runs before the image features are inserted.', sequence(1162));
step('image', 'pixels', 'Packed image patches', 'INPUT', '▦',
  'The same still frame fills both temporal slots of each Conv3d input patch. The four spatial neighbors in each merge group are contiguous.',
  packed);
step('image', 'image-grid', 'Image grid', 'T × H × W', '▦',
  'The model receives one temporal group with a spatial grid of 4 × 4 patches.', matrix(1, 3, null, 'int64'));
step('image', 'patch-embed', 'Project spatiotemporal patches', 'CONV3D', 'ƒ',
  'A 3D convolution maps each packed patch to a 32-channel vector.', matrix(16, width, 106));
step('image', 'vision-pos', 'Add spatial position embeddings', 'POSITION', '+',
  'The model adds interpolated spatial embeddings before applying spatial rotary coordinates inside the vision blocks.',
  matrix(16, width, 695));
for (let i = 1; i <= 3; i++) {
  const group = 'v' + i;
  step(group, group + '-attn', 'Vision self-attention', 'ATTN', 'A', 'Each of the 16 visual patches can attend to all patches in the image.',
    visionAttention, 'attention');
  step(group, group + '-out', 'Vision block output', 'RESIDUAL', '+', 'Add the vision attention and MLP updates to the residual stream.',
    matrix(16, width, 353), 'output');
  step(group, group + '-deepstack', 'DeepStack features for decoder ' + i, 'DEEPSTACK', '↗',
    'A separate merger compresses this vision block’s output into four vectors in the decoder’s hidden space.',
    matrix(4, width, 711), 'cache');
}
step('projector', 'project', 'Merge final image patches', 'MERGE', '⊞',
  'The terminal vision merger projects the last block’s features into the four vectors used at the decoder input.',
  matrix(4, width, 716), 'output');
step('fusion', 'image-mask', 'Image placeholder mask', 'MASK', '◇', 'True marks the four token positions reserved for image vectors.',
  { ...sequence(1069, 1), dtype: 'bool' });
step('fusion', 'fusion', 'Insert the final image vectors', 'SCATTER', '↳',
  'The model replaces the image placeholders with the terminal merger’s features before entering the decoder.',
  sequence(1185), 'output');
step('fusion', 'mrope', 'Multimodal RoPE positions', 'T / H / W', '#',
  'These are the positions passed to M-RoPE. Text uses the same coordinate on all three axes, while the image slots form a 2 × 2 spatial grid.',
  positions);
for (let i = 1; i <= 4; i++) {
  const group = 'd' + i;
  step(group, group + '-norm', 'Input RMSNorm', 'NORM', 'σ', 'Normalize the fused residual stream before self-attention.', sequence(581));
  step(group, group + '-attn', 'Causal decoder attention', 'GQA', 'A',
    'The four query heads attend to the current and earlier positions in the fused image–text sequence.',
    attention(236), 'attention');
  step(group, group + '-mlp', 'SwiGLU feed-forward', 'MLP', 'ƒ', 'Project the gated feed-forward update back to the hidden width.',
    sequence(597), 'mlp');
  step(group, group + '-out', 'Decoder block output', 'RESIDUAL', '+', 'This is the block output before any DeepStack addition.',
    sequence(598), 'output');
  if (i <= 3) {
    step(group, group + '-inject', 'Add visual features at decoder ' + i, 'DEEPSTACK', '+',
      'Only the four image rows receive an additive update from vision block ' + i + '. Compare the captured tensors before and after the addition.',
      { ...sequence(847), variants: [
        { label: 'After addition', ...sequence(847) },
        { label: 'Before addition', ...sequence(823) },
        { label: 'Visual addend', ...matrix(4, width, 844) },
      ] }, 'cache');
  }
}
step('output', 'norm', 'Final RMSNorm', 'NORM', 'σ', 'Normalize the final decoder state.', sequence(833), 'output');
step('output', 'head', 'Vocabulary logits', 'LOGITS', 'ƒ', 'Project each position into vocabulary logits. The ranking uses the last position.',
  sequence(1365, 260), 'output');

export const qwen3vlModel = {
  id: file, title: 'Qwen3-VL', family: 'Multimodal decoder', feature: 'M-RoPE · DeepStack', hue: 196,
  description: 'Follow the image into the prompt, then trace where DeepStack adds visual features again after early decoder blocks.',
  reference, captureOnly: true, defaultStep: 'pixels', steps,
  config: { multimodal: true, media: 'image', mediaToken: 259, reservedTokens: 5, context: windowContext,
    encoderLayers: 3, decoderLayers: 4, heads, kvHeads: 2, packedPatchOrder: true },
  deepstackLinks: [1, 2, 3].map(i => ({ vision: i, decoder: i, step: 'd' + i + '-inject' })),
  groups: [
    { key: 'text', label: 'Text input', index: 'TXT', section: 'INPUTS', icon: 'grid' },
    { key: 'image', label: 'Packed image patches', index: 'IMG', icon: 'grid' },
    ...[1, 2, 3].map(i => ({ key: 'v' + i, label: 'Vision block ' + i, index: i,
      section: i === 1 ? 'VISION ENCODER' : '', icon: 'layers' })),
    { key: 'projector', label: 'Final image merger', index: 'PROJ', icon: 'output' },
    { key: 'fusion', label: 'Image–text fusion', index: 'JOIN', section: 'MULTIMODAL DECODER', icon: 'flow' },
    ...[1, 2, 3, 4].map(i => ({ key: 'd' + i, label: 'Decoder block ' + i, index: i, icon: 'layers' })),
    { key: 'output', label: 'Output projection', index: 'OUT', section: 'OUTPUT', icon: 'output' },
  ],
};

const videoPreview = { rows: videoContext, columns: videoContext };
function videoContract(contract) {
  if (contract.layout === 'sequence') return { ...contract, preview: { rows: videoContext, columns: 16 } };
  if (['tokens', 'attention', 'mrope'].includes(contract.layout)) return { ...contract, preview: videoPreview };
  return contract;
}

const chunkShape = () => [8, 8];
const videoAttention = {
  ...visionAttention, shape: () => [1, heads, 8, 8], display: chunkShape, attentionViews: 8,
  variants: [1, 2].flatMap(group => visionAttention.variants.map(head => ({
    ...head, label: 'Group ' + group + ' · ' + head.label, shape: chunkShape, display: chunkShape,
  }))),
};

const videoOverrides = {
  tokens: { label: 'Prompt, timestamps and video slots',
    copy: 'Each temporal group starts with a timestamp in seconds, encoded as text. Vision boundary IDs surround the two video slots for that group.' },
  pixels: { label: 'Packed two-frame patches',
    copy: 'Each packed patch contains two frames, three channels and a 4 × 4 spatial area. Select one of the four frames to inspect its captured red-channel slice.',
    contract: { ...packed, variants: [1, 2, 3, 4].map(i => ({ label: 'Frame ' + i, ...matrix(8, 16, null) })) } },
  'image-grid': { id: 'video-grid', label: 'Video grid',
    copy: 'Four input frames make two temporal groups. Each group has two patch rows and four patch columns.' },
  project: { label: 'Merge final video patches',
    copy: 'The merger combines adjacent spatial patches independently in each group, producing two vectors per frame pair.' },
  'image-mask': { id: 'video-mask', label: 'Video placeholder mask',
    copy: 'True marks the two pairs of video slots. The timestamp and vision boundary positions stay in the text sequence.',
    contract: videoContract({ ...sequence(1077, 1), dtype: 'bool' }) },
  fusion: { label: 'Insert the final video vectors',
    copy: 'Masked scatter inserts the terminal merger’s two vectors per group. Timestamp and boundary embeddings keep their original values.',
    contract: videoContract(sequence(1194)) },
  head: { contract: videoContract(sequence(1365, 263)) },
  mrope: { copy: 'The captured Time row is a position index. Both video slots in a temporal group share that index. Timestamp text provides the seconds separately.' },
};

export const qwen3vlVideoModel = {
  ...qwen3vlModel,
  description: 'Follow four frames through two temporal groups, then trace timestamp tokens, M-RoPE positions, and three DeepStack additions.',
  config: { ...qwen3vlModel.config, context: videoContext, media: 'video', mediaToken: 260, maxTokenId: 262,
    videoExample: qwen3vlVideoExample, tokenLabels: { 261: '⟨VISION START⟩', 262: '⟨VISION END⟩' } },
  groups: qwen3vlModel.groups.map(group => group.key === 'image' ? { ...group, label: 'Packed video patches', index: 'VID' } :
    group.key === 'projector' ? { ...group, label: 'Final video merger' } :
    group.key === 'fusion' ? { ...group, label: 'Video–text fusion' } : group),
  steps: qwen3vlModel.steps.map(step => {
    const contract = { ...videoContract(step.contract),
      ...(step.contract.variants ? { variants: step.contract.variants.map(videoContract) } : {}) };
    if (/^v[123]-attn$/.test(step.id)) {
      return { ...step, copy: 'The eager vision kernel runs a separate 8 × 8 attention matrix for each temporal group. Switch group and head to inspect both sets.',
        contract: videoAttention };
    }
    if (/^d[123]-inject$/.test(step.id)) {
      return { ...step, copy: 'Add the visual features to the four video positions after this block. The timestamp and text positions keep their values.',
        contract };
    }
    return { ...step, contract, ...videoOverrides[step.id] };
  }),
};

export function timestampLabel(a, b) {
  const deciseconds = Math.floor((a + b + 100) / 200);
  return '<' + Math.floor(deciseconds / 10) + '.' + (deciseconds % 10) + ' seconds>';
}

export function qwen3vlVideoPrefix(video) {
  const timestamps = video.timestampsMs;
  return [0, ...[0, 2].flatMap(start =>
    [...timestampLabel(timestamps[start], timestamps[start + 1])].map(char => char.charCodeAt(0) + 3)
      .concat(261, 260, 260, 262))];
}

export function rasterPatch(index, height = 16) {
  const group = Math.floor(index % height / 4);
  const offset = index % 4;
  return (Math.floor(group / 2) * 2 + Math.floor(offset / 2)) * 4 + (group % 2) * 2 + offset % 2;
}

export function validQwen3vlInputs(inputs, video) {
  if (!video) return validRgbImage(inputs?.image, 16, 16);
  const clip = inputs?.video;
  return inputs.image === undefined && clip?.width === 16 && clip.height === 8 &&
    Array.isArray(clip.frames) && clip.frames.length === 4 &&
    clip.frames.every(rgb => validRgbImage({ width: 16, height: 8, rgb }, 16, 8)) &&
    Array.isArray(clip.timestampsMs) && clip.timestampsMs.length === 4 && clip.timestampsMs.every((value, i, list) =>
      Number.isSafeInteger(value) && value >= 0 && value < Number.MAX_SAFE_INTEGER / 2 - 100 &&
      (i === 0 ? value === 0 : list[i - 1] < value));
}

const equal = (a, b) => JSON.stringify(a) === JSON.stringify(b);
export function validateQwen3vlTrace(trace, inputs, ids) {
  const video = inputs.video !== undefined;
  const grid = video ? trace['video-grid'] : trace['image-grid'];
  if (!equal(grid.rows, video ? [[2, 2, 4]] : [[1, 4, 4]])) throw new Error('Invalid Qwen3-VL visual grid.');
  function matchesPatches(rows, rgb, height) {
    return rows.every((row, i) => row.every((value, j) => {
      const patch = rasterPatch(i, height);
      const y = Math.floor(patch / 4) * 4 + Math.floor(j / 4);
      const x = (patch % 4) * 4 + j % 4;
      return Math.abs(value - (rgb[(y * 16 + x) * 3] / 127.5 - 1)) < 1e-6;
    }));
  }
  const validPixels = video ? trace.pixels.variants.every((frame, i) => matchesPatches(frame.rows, inputs.video.frames[i], 8)) &&
    equal(trace.pixels.rows, [trace.pixels.variants[0], trace.pixels.variants[2]].flatMap(frame => frame.rows)) :
    matchesPatches(trace.pixels.rows, inputs.image.rgb, 16);
  if (!validPixels) throw new Error('Recorded Qwen3-VL patches do not match the input media.');

  const mediaMask = video ? trace['video-mask'] : trace['image-mask'];
  const mediaPositions = ids.flatMap((id, index) => id === (video ? 260 : 259) ? [index] : []);
  const visualRow = index => mediaPositions.indexOf(index);
  if (!trace.fusion.rows.every((row, i) => {
    const index = visualRow(i);
    return mediaMask.rows[i][0] === (index >= 0) && equal(row, index >= 0 ? trace.project.rows[index] : trace.embed.rows[i]);
  })) throw new Error('Recorded Qwen3-VL fusion does not match its visual slots.');
  const imagePositions = [[0, 1, 1, 1, 1], [0, 1, 1, 2, 2], [0, 1, 2, 1, 2]];
  const expectedPosition = (axis, i) => {
    if (!video) return i < 5 ? imagePositions[axis][i] : i - 2;
    const slot = visualRow(i);
    return slot < 0 || axis === 2 ? i : mediaPositions[slot - slot % 2];
  };
  if (!trace.mrope.rows.every((row, axis) => row.every((value, i) => value === expectedPosition(axis, i)))) {
    throw new Error('Invalid Qwen3-VL multimodal positions.');
  }
  for (const { vision, decoder, step } of qwen3vlModel.deepstackLinks) {
    const layer = trace[step];
    const [after, before, addend] = layer.variants;
    if (!equal(after.rows, layer.rows) || !equal(before.rows, trace['d' + decoder + '-out'].rows) ||
        !equal(addend.rows, trace['v' + vision + '-deepstack'].rows) ||
        !after.rows.every((row, i) => row.every((value, j) => visualRow(i) >= 0 ?
          Math.abs(value - (before.rows[i][j] + addend.rows[visualRow(i)][j])) < 1e-6 : value === before.rows[i][j]))) {
      throw new Error('Recorded Qwen3-VL DeepStack addition is inconsistent.');
    }
  }
}
