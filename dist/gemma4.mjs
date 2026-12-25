import { decoderLayers, gemma4Variants } from './gemma-4-architecture.mjs';

export const layers = decoderLayers(gemma4Variants[0]);
export const gemma4Adapter = {
  kind: 'hf-gemma4-pytorch', className: 'Gemma4ForConditionalGeneration', example: 'gemma4-pytorch',
  transformersVersion: '5.25.1', pinnedTensors: true, pretrained: true,
  sourceHash: '7d8c58145f97c7b57817bed4cf45a49c2e46e3e710795b2cd6f7b7a699e46fdc', revision: '4adf15748de9e1a0097b6274cee9c15836c41c37', checkpointHash: '2db5482b20d746879bb3ef79b5203e9075a2e2b98f54ec7c2f281c1477ddc550',
};

const steps = [];
const groups = [{ key: 'input', label: 'Token embedding', section: 'INPUT', index: 'IN', icon: 'grid' }];
const sequence = (line, width = 1536) => ({
  layout: 'sequence', dtype: 'float32', line, file: 'gemma4',
  shape: n => [1, n, width], display: n => [n, width],
});
const step = (group, id, label, contract, math, output, inputs, copy, tone = '') =>
  steps.push({ group, id, label, contract, formula: { math, output, inputs }, copy, tone,
    glyph: tone === 'attention' ? 'A' : tone === 'output' ? '+' : 'ƒ', badge: output });
step('input', 'tokens', 'Token IDs', { layout: 'tokens', dtype: 'int64', line: null, file: null,
  shape: n => [1, n], display: n => [1, n] }, 't = [BOS] ∥ tokenizer(prompt)', 'IDs', [],
  'The official tokenizer supplies the same IDs to two independent embedding tables. Text only, no chat template.');
step('input', 'raw', 'Token table · raw row', sequence(1432), 'e = E[t]', 'e', [['Token IDs', 'tokens']],
  'The main table has 262,144 rows of width 1,536. These are the actual lookup values before scaling.');
step('input', 'embed', 'Token embedding', sequence(1624), 'X = √1536 · E[t]', 'X', [['Raw row', 'raw']],
  'One 1,536-wide vector per token starts the residual stream. X also supplies the input to the PLE context projection.');
for (const {number: i, kind, source} of layers) {
  const group = 'd' + i;
  const global = kind === 'Global';
  const width = global ? 512 : 256;
  const input = i === 1 ? 'embed' : 'd' + (i - 1) + '-out';
  const from = key => group + '-' + key;
  const add = (key, ...args) => step(group, from(key), ...args);
  const heads = (line, h) => ({ ...sequence(line), layout: 'heads', shape: n => [1, h, n, width], display: n => [n, h * width] });
  const weights = { ...sequence(830), layout: 'attention', shape: n => [n, n], display: n => [n, n] };
  groups.push({ key: group, label: 'Layer ' + i + ' · ' + kind, index: i, section: i === 1 ? 'DECODER' : '', icon: 'layers' });
  add('raw', 'PLE table · raw slot', sequence(1432, 256), 'eₗ = reshape(Eₚₗₑ[t], 35, 256)ₗ', 'eₗ',
    [['Token IDs', 'tokens']], 'The separate PLE table returns all 35 slots together. Here is the unscaled slice for layer ' + i + '.');
  add('lookup', 'PLE · table lookup', sequence(1745, 256), 'Tₗ = reshape(16 · Eₚₗₑ[t], 35, 256)ₗ', 'Tₗ',
    [['Raw PLE row', from('raw')]], 'A second table returns 8,960 features per token. This is the 256-wide slice for layer ' + i + ', prepared before decoding.');
  add('context', 'PLE · token projection', sequence(1779, 256), 'Cₗ = RMSNorm((X W / √1536)ₗ)', 'Cₗ',
    [['Token embedding', 'embed']], 'Project X once to 35 × 256, then normalize each slice. This uses the initial embedding, not the evolving residual stream.');
  add('ple', 'PLE · combine branches', sequence(1784, 256), 'Pₗ = (Tₗ + Cₗ) / √2', 'Pₗ',
    [['Lookup', from('lookup')], ['Projection', from('context')]], 'One slot per layer and token. This is not yet an addition to the residual stream.');
  add('slice', 'Select layer ' + i + ' input', sequence(1684, 256), 'Pₗ = P[:, :, ' + (i - 1) + ', :]', 'Pₗ',
    [['Prepared slice', from('ple')]], 'Captured again at the decoder boundary. The model prepares all slots together before layer 1.');
  add('q', 'Fresh query', heads(1208, 8), 'Qₗ = RoPE(QNorm(Wq · RMSNorm(x)))', 'Qₗ',
    [['Residual stream', input]], 'All layers compute new queries. Each of the eight heads has ' + width + ' channels.', 'attention');
  for (const key of ['k', 'v']) {
    const name = key.toUpperCase();
    add(key, (source ? 'Reuse ' : 'Compute ') + name + (source ? ' from L' + source : ''), heads(source ? 1214 : key === 'k' ? 1222 : 1225, 1),
      source ? name + 'ₗ ≡ ' + name + '₍' + source + '₎' : key === 'k' ? 'Kₗ = RoPE(KNorm(Wk · RMSNorm(x)))' : 'Vₗ = VNorm(Wv · RMSNorm(x))',
      name + 'ₗ', source ? [['L' + source + ' · original ' + name, 'd' + source + '-' + key]] : [['Residual stream', input]],
      source ? 'The exporter verified the exact same PyTorch tensor object, not just matching numbers. No new projection. This is cross-layer sharing, not a decode cache.' :
        'One KV head serves eight query heads.' + ([14, 15].includes(i) ? ' This tensor is retained for later ' + kind.toLowerCase() + ' layers.' : ''), 'attention');
  }
  add('attn', kind + ' attention', { ...weights, causal: true, variants: Array.from({length: 8}, (_, j) => ({ ...weights, label: 'H' + (j + 1) })) },
    'A = softmax(Qₗ Kₗᵀ + M)', 'A', [['Query', from('q')], ['Key', from('k')]],
    (global ? 'All causal positions.' : 'Causal window of 512 tokens.') + ' This short prompt fits both masks. Select any of eight heads.', 'attention');
  add('attention', 'Attention residual', sequence(1385), 'r = x + RMSNorm(Wo · concat(A Vₗ))', 'r',
    [['Skip', input], ['Weights', from('attn')], ['Values', from('v')]], 'Add the attention update to the main stream.');
  add('ffn', 'FFN residual', sequence(1406), 'h = r + RMSNorm(MLP(RMSNorm(r)))', 'h',
    [['Attention residual', from('attention')]], 'Keep h for the skip connection. A second copy drives the PLE gate.');
  add('gate', 'PLE · gate projection', sequence(1410, 256), 'g = Wgate h', 'g', [['FFN residual', from('ffn')]], 'Compress the 1,536-wide stream to 256 channels.');
  add('act', 'GELU gate', sequence(1411, 256), 'a = GELUₜₐₙₕ(g)', 'a', [['Gate', from('gate')]], 'The current hidden state controls the contribution of each PLE channel.');
  add('product', 'Gate × layer input', sequence(1412, 256), 'u = a ⊙ Pₗ', 'u', [['Gate activation', from('act')], ['PLE slot', from('slice')]], 'Multiply matching channels, not a matrix product.');
  add('project', 'Return to model width', sequence(1413), 'v = Wup u', 'v', [['Product', from('product')]], 'Project 256 channels back to 1,536 so the addition is dimensionally valid.');
  add('update', 'Normalize PLE update', sequence(1414), 'Δ = RMSNorm(v)', 'Δ', [['Projection', from('project')]], 'Only this normalized update enters the residual addition.');
  add('sum', 'Residual + PLE', sequence(1415), 's = h + Δ', 's', [['FFN skip', from('ffn')], ['PLE update', from('update')]], 'The two branches meet here, before the in-place layer scale.', 'output');
  add('out', 'Block output', sequence(1417), 'x′ = s × layer_scalar', 'x′', [['Residual sum', from('sum')]], 'The scaled result feeds ' + (i === 35 ? 'the final RMSNorm.' : 'layer ' + (i + 1) + '.'), 'output');
}
groups.push({key: 'output', label: 'Vocabulary', index: 'OUT', section: 'OUTPUT', icon: 'output'});
step('output', 'norm', 'Final RMSNorm', sequence(1697), 'z = RMSNorm(x₃₅)', 'z', [['Layer 35', 'd35-out']], 'Normalize the last layer output.');
step('output', 'head', 'Vocabulary logits', sequence(2697, 262144), 'logits = 30 tanh(z Eᵀ / 30)', 'Logits', [['Final state', 'norm']], 'Top five probabilities use the last token and all 262,144 logits.', 'output');

export const gemma4Model = {
  id: 'gemma4', title: 'Gemma 4 E2B', family: 'Text decoder · E2B IT', feature: 'PLE · Shared KV', hue: 164,
  description: 'Follow two embedding paths, inspect the residual merge and trace shared keys and values to their original layers.',
  reference: 'https://github.com/huggingface/transformers/blob/v5.25.1/src/transformers/models/gemma4/modeling_gemma4.py',
  captureOnly: true, defaultStep: 'embed', steps, groups,
  config: { context: 256, heads: 8, kvHeads: 1, decoderLayers: 35, maxTokenId: 262143 },
};

export function validateGemma4Trace(trace, inputs, ids) {
  const fail = () => { throw new Error('Invalid Gemma 4 E2B trace or KV routing.'); };
  if (![39.25, Math.fround(Math.sqrt(1536))].includes(inputs.embedScale) || ids[0] !== 2 || ids.length > 12 || !Array.isArray(inputs.tokenLabels) || inputs.tokenLabels.length !== ids.length ||
      !inputs.tokenLabels.every(s => typeof s === 'string' && s.length <= 256) ||
      !Array.isArray(inputs.layerScalars) || inputs.layerScalars.length !== 35 || !inputs.layerScalars.every(Number.isFinite) ||
      !Array.isArray(inputs.kvSources) || inputs.kvSources.length !== 35) fail();
  trace.embed.rows.forEach((row,t) => row.forEach((x,c) => {
    if (Math.abs(x - trace.raw.rows[t][c] * inputs.embedScale) > 1e-5 * Math.max(1, Math.abs(x))) fail();
  }));
  for (const {number: i, source} of layers) {
    const rows = id => trace['d' + i + '-' + id].rows;
    if (inputs.kvSources[i-1] !== (source ?? i)) fail();
    for (const key of ['k', 'v']) if (source && JSON.stringify(rows(key)) !== JSON.stringify(trace['d' + source + '-' + key].rows)) fail();
    for (const [op, calc] of [['lookup', a => 16 * a('raw')], ['ple', (a,b) => (a('lookup') + a('context')) / Math.SQRT2],
      ['slice', a => a('ple')], ['product', a => a('act') * a('slice')], ['sum', a => a('ffn') + a('update')],
      ['out', a => a('sum') * inputs.layerScalars[i-1]]]) {
      rows(op).forEach((row, t) => row.forEach((v, c) => {
        const expected = calc(k => rows(k)[t][c]);
        if (!Number.isFinite(expected) || Math.abs(v - expected) > 1e-5 * Math.max(1, Math.abs(v))) fail();
      }));
    }
    const attention = trace['d' + i + '-attn'];
    if (JSON.stringify(attention.rows) !== JSON.stringify(attention.variants[0].rows)) fail();
    for (const head of attention.variants) head.rows.forEach((row, t) => {
      if (row.some((v,k) => k > t && v !== 0) || Math.abs(row.reduce((a,b) => a+b, 0) - 1) > 1e-5) fail();
    });
  }
}
