import { validateWindowLayer, windowContext, windowDecoderViews } from './window-attention.mjs';

const heads = 4;
const kvHeads = 2;
const width = 32;
const layerTypes = ['sliding_attention', 'full_attention', 'sliding_attention', 'full_attention'];
const { tokens, sequence, splitHeads, mask, attention } = windowDecoderViews('gemma2', width, heads, kvHeads);

export const gemma2Adapter = {
  kind: 'hf-gemma2-pytorch', className: 'Gemma2ForCausalLM', example: 'gemma2-pytorch', slidingWindow: true,
  transformersVersion: '5.25.1',
  sourceHash: 'b04cebb0b8c5637783742dcfdc462932da420236e00a1b1a6bb238a96a2a566d',
};

const steps = [];
function step(group, id, label, badge, glyph, copy, contract, tone = '') {
  steps.push({ id, group, label, badge, glyph, copy, contract, tone });
}

step('input', 'tokens', 'Prompt token IDs', 'UTF-8', 'ID',
  'The trace uses a start token followed by the UTF-8 bytes of the prompt.', tokens);
step('input', 'embed', 'Scaled token embedding', 'LOOKUP', 'E',
  'Gemma 2 scales the selected embedding vectors by the square root of the hidden width.', sequence(343));
for (const [i, type] of layerTypes.entries()) {
  const group = 'd' + (i + 1);
  const local = type === 'sliding_attention';
  const add = (id, ...args) => step(group, group + '-' + id, ...args);
  add('norm', 'Input RMSNorm', 'NORM', 'σ', 'Normalize the token features before attention.', sequence(309));
  add('qkv', 'Query, key and value projections', 'Q / K / V', 'Q',
    'Four query heads share two key/value heads.', splitHeads(['Q', 'K', 'V'], [252, 253, 254]));
  add('rope', 'Rotary position embedding', 'RoPE', '⟳',
    'Rotate the queries and keys according to position.', splitHeads(['Q', 'K'], [257, 257]));
  add('softcap', 'Soft-capped attention scores', 'TANH', 'ƒ',
    'Gemma 2 bounds the scaled scores with tanh before applying the attention mask.', attention(198, false), 'attention');
  add('mask', local ? 'Local sliding-window mask' : 'Global causal mask', local ? 'LOCAL' : 'GLOBAL', '▦',
    local ? 'The captured mask keeps the query and the preceding tokens inside the window.' :
      'The captured mask keeps the query and every preceding token. Future positions remain masked.',
    mask(200), 'attention');
  add('attn', local ? 'Local attention weights' : 'Global attention weights', 'GQA', 'A',
    'Inspect the four query heads after the captured additive mask and softmax.',
    attention(203), 'attention');
  add('projection', 'Attention output projection', 'LINEAR', 'ƒ',
    'Concatenate the attention heads and project back to the hidden width.', sequence(280));
  add('post-attn', 'Post-attention RMSNorm', 'NORM', 'σ',
    'Normalize the attention output before adding the residual.', sequence(320));
  add('residual', 'Attention residual', 'ADD', '+', 'Add the normalized attention result back to the layer input.', sequence(321), 'output');
  add('ffnorm', 'Pre-feed-forward RMSNorm', 'NORM', 'σ', 'Normalize the residual stream before the feed-forward sublayer.', sequence(324));
  add('mlp', 'GELU-gated feed-forward', 'MLP', 'ƒ', 'GELU activates the gate before it modulates the up-projection.', sequence(81), 'mlp');
  add('post-ff', 'Post-feed-forward RMSNorm', 'NORM', 'σ', 'Normalize the feed-forward output before adding it to the stream.', sequence(326));
  add('out', 'Decoder block output', 'ADD', '+', 'Add the normalized feed-forward update to the residual stream.', sequence(327), 'output');
}
step('output', 'norm', 'Final RMSNorm', 'NORM', 'σ', 'Normalize the final hidden states.', sequence(450), 'output');
step('output', 'raw-head', 'Vocabulary projection', 'LINEAR', 'ƒ', 'Project each token’s hidden state into raw vocabulary logits.', sequence(519, 259), 'output');
step('output', 'head', 'Soft-capped vocabulary logits', 'LOGITS', 'ƒ',
  'Gemma 2 uses a separate tanh cap on the vocabulary logits. The ranking uses the last position.', sequence(523, 259), 'output');

export const gemma2Model = {
  id: 'gemma2', title: 'Gemma 2', family: 'Alternating attention decoder', feature: 'Local · Global · Soft cap', hue: 319,
  description: 'Compare what a single query can see as Gemma 2 alternates local sliding-window and global causal attention.',
  reference: 'https://github.com/huggingface/transformers/blob/v5.25.1/src/transformers/models/gemma2/modeling_gemma2.py',
  captureOnly: true, defaultStep: 'd1-mask', steps,
  config: { context: windowContext, heads, kvHeads, decoderLayers: layerTypes.length, slidingWindow: true },
  groups: [
    { key: 'input', label: 'Token embedding', index: 'IN', section: 'INPUT', icon: 'grid' },
    ...layerTypes.map((type, i) => ({
      key: 'd' + (i + 1), label: 'Layer ' + (i + 1) + (type === 'sliding_attention' ? ' · Local window' : ' · Global causal'),
      index: String(i + 1), section: i === 0 ? 'DECODER' : '', icon: 'layers',
      compareWith: 'd' + (i % 2 === 0 ? i + 2 : i),
    })),
    { key: 'output', label: 'Output projection', index: 'OUT', section: 'OUTPUT', icon: 'output' },
  ],
};

export function validateGemma2Trace(trace, inputs) {
  if (!Array.isArray(inputs.layerTypes) || inputs.layerTypes.length !== layerTypes.length ||
      !layerTypes.every((type, i) => inputs.layerTypes[i] === type)) {
    throw new Error('Invalid Gemma 2 attention layer order.');
  }
  for (const [i, type] of layerTypes.entries()) {
    const group = 'd' + (i + 1);
    const mask = trace[group + '-mask'];
    const weights = trace[group + '-attn'];
    const scores = trace[group + '-softcap'];
    validateWindowLayer(mask, weights, type === 'sliding_attention' ? inputs.slidingWindow : null, 'Gemma 2');
    if (JSON.stringify(scores.rows) !== JSON.stringify(scores.variants[0].rows) ||
        !scores.variants.every((head, i) => head.rows.every((row, query) => {
          if (row.some(value => Math.abs(value) > 50)) return false;
          const exponentials = row.map((value, key) => mask.rows[query][key] === 0 ? Math.exp(value) : 0);
          const sum = exponentials.reduce((total, value) => total + value, 0);
          return exponentials.every((value, key) => Math.abs(value / sum - weights.variants[i].rows[query][key]) < 1e-6);
        }))) {
      throw new Error('Recorded Gemma 2 weights do not match the soft-capped attention scores.');
    }
  }
  if (!trace['raw-head'].rows.every((row, i) => row.every((value, j) =>
    Math.abs(30 * Math.tanh(value / 30) - trace.head.rows[i][j]) < 1e-6))) {
    throw new Error('Recorded Gemma 2 logits do not match the final soft cap.');
  }
}
