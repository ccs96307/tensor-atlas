const definitions = [
  { id: 'qwen2', title: 'Qwen2 / 2.5 text', family: 'Qwen · Dense decoder', feature: 'Biased Q/K/V projections', hue: 241,
    description: 'Replay the Qwen2 text architecture used by Qwen2 and Qwen2.5, with biased Q/K/V projections, rotary positions, and grouped-query attention.',
    className: 'Qwen2ForCausalLM', source: 'qwen2',
    hash: '35847fd8ee493d79fefd799d1bb4e8b634633ead0d22df338ed70cdb5329b834',
    at: [386, 233, 116, 247, 251, 252, 253, 449, 560], projection: 154, rope: 159 },
  { id: 'qwen3', title: 'Qwen3', family: 'Qwen · Dense decoder', feature: 'Q/K RMSNorm + RoPE', hue: 255,
    description: 'Inspect Qwen3’s per-head Q/K normalization before rotary embedding and grouped-query attention.',
    className: 'Qwen3ForCausalLM', source: 'qwen3',
    hash: 'c12b4c4a34a06e887f3df399b1b09e9966c12d2a19769c258b7379066e585ea4',
    at: [412, 259, 152, 273, 277, 278, 279, 475, 586], projection: 201, rope: 206 },
  { id: 'kimi_k2', title: 'Kimi K2', family: 'Kimi · Sparse MoE decoder', feature: 'MLA + shared and routed experts', hue: 197,
    description: 'Replay a small Kimi K2 text configuration in Hugging Face’s DeepSeek-V3 implementation. Inspect latent KV compression and routed and shared experts.',
    className: 'DeepseekV3ForCausalLM', source: 'deepseek_v3',
    hash: '26d54f3e08161c5ac1e5f842812360b1efea927bf5b0a57b27b9e065dcde0a63',
    at: [593, 471, 270, 485, 489, 490, 491, 646, 757], mla: true },
  { id: 'glm', title: 'GLM-4', family: 'GLM · Dense decoder', feature: 'Partial RoPE + grouped queries', hue: 307,
    description: 'Inspect the GLM-4 decoder with partial rotary embedding and grouped-query attention.',
    className: 'GlmForCausalLM', source: 'glm',
    hash: '7a3a3dd498b5b52e315e8d06999b1f24227e0e75b7b4b89527f5d6e9a8d8d773',
    at: [420, 302, 98, 316, 320, 321, 322, 473, 584], projection: 191, rope: 196 },
];

export const capturedAdapters = Object.fromEntries(definitions.map(({ id, className, source, hash }) => [id, {
  kind: 'hf-' + id + '-pytorch', example: id + '-pytorch', className, source, sourceHash: hash,
}]));

const group = (key, label, index, section, icon) => ({ key, label, index, section, icon });

export const capturedModels = definitions.map(definition => {
  const { id, source, at, mla, projection, rope } = definition;
  const [embed, norm, attn, post, ffnorm, mlp, out, final, head] = at;
  const steps = [];
  function add(groupKey, op, label, badge, glyph, copy, line, layout = 'sequence', variants = [], tone = '') {
    const id = groupKey.startsWith('d') ? groupKey + '-' + op : op;
    steps.push({ id, group: groupKey, label, badge, glyph, copy, line, layout, captureVariants: variants, tone });
  }
  const QKV = (lines, labels = ['Q', 'K', 'V']) => labels.map((label, i) => ({ label, line: lines[i] }));
  add('input', 'tokens', 'Tokenization', 'UTF-8', 'ID', 'UTF-8 byte IDs with a sequence-start token.', null, 'tokens');
  add('input', 'embed', 'Token embedding', 'LOOKUP', 'E', 'The upstream embedding table maps each input token into the hidden state.', embed);
  for (let i = 1; i <= 2; i++) {
    const d = 'd' + i;
    add(d, 'norm', 'Input RMSNorm', 'NORM', 'σ', 'Normalize hidden features before self-attention.', norm);
    if (mla) {
      add(d, 'latent', 'Compressed KV projection', 'MLA', 'Z', 'Projects the hidden state into a compact KV latent plus a separate rotary key component.', 394);
      add(d, 'mla', 'Expanded MLA Q / K / V', 'MLA', 'Q', 'Expands the latent and assembles the rotary and non-rotary Q and K channels before attention.', 409, 'heads', QKV([409, 410, 398]));
    } else {
      const qwen = id === 'qwen3';
      add(d, 'qkv', qwen ? 'Q/K RMSNorm and V projection' : 'Q / K / V projection', qwen ? 'QK NORM' : 'LINEAR', 'Q',
        qwen ? 'Qwen3 normalizes the projected Q and K vectors within each head. V keeps the linear projection.' : id === 'qwen2' ? 'Each Q, K, and V projection includes a learned bias.' : 'The projection produces four query heads and two key/value heads in this configuration.',
        projection, 'heads', QKV([projection, projection + 1, projection + 2]));
      add(d, 'rope', id === 'glm' ? 'Partial rotary embedding' : 'Rotary position embedding', 'RoPE', '⟳',
        id === 'glm' ? 'Rotates only a fraction of each Q/K head. Other channels bypass RoPE.' : 'Rotates query and key vectors by token position.',
        rope, 'heads', QKV([rope, rope], ['Q', 'K']));
    }
    add(d, 'attn', mla ? 'MLA attention weights' : 'Grouped-query attention', mla ? 'MLA' : 'GQA', 'A',
      'Saved eager attention probabilities. The causal mask excludes future tokens.', attn, 'attention',
      Array.from({ length: 4 }, (_, h) => ({ label: 'H' + (h + 1), line: attn })), 'attention');
    add(d, 'post', 'Attention residual', 'ADD', '+', 'Adds the attention output to the incoming residual.', post, 'sequence', [], 'output');
    add(d, 'ffnorm', 'Post-attention RMSNorm', 'NORM', 'σ', 'Normalizes the state before the feed-forward module.', ffnorm);
    if (mla && i === 2) {
      add(d, 'router', 'Routed expert selection', 'MoE', '◇', 'Inspect the selected expert IDs and scaled mixture coefficients for each token.', 142, 'matrix',
        [{ label: 'Expert IDs', line: 142, dtype: 'int64' }, { label: 'Scaled weights', line: 147 }], 'mlp');
      add(d, 'shared', 'Shared expert output', 'MoE', 'S', 'The shared expert processes every token in parallel with the routed experts.', 202, 'sequence', [], 'mlp');
    }
    add(d, 'mlp', mla && i === 2 ? 'Combined MoE output' : 'SwiGLU feed-forward', 'MLP', 'ƒ',
      mla && i === 2 ? 'Combines routed expert activations with the shared expert output.' : 'The gated feed-forward layer projects back to the model width.', mlp, 'sequence', [], 'mlp');
    add(d, 'out', 'Layer output residual', 'ADD', '+', 'Adds the feed-forward result back to the residual stream.', out, 'sequence', [], 'output');
  }
  add('output', 'norm', 'Final RMSNorm', 'NORM', 'σ', 'The final normalization feeds the vocabulary projection.', final);
  add('output', 'head', 'LM head', 'LOGITS', 'ƒ', 'The observed vocabulary logits feed the next-token probability view.', head, 'sequence', [], 'output');

  return {
    ...definition, captureOnly: true, steps, defaultStep: mla ? 'd2-router' : 'd1-qkv',
    reference: 'https://github.com/huggingface/transformers/blob/v4.53.3/src/transformers/models/' + source + '/modeling_' + source + '.py',
    config: { context: 40, dimension: 32, decoderLayers: 2, heads: 4, kvHeads: mla ? 4 : 2, vocab: 259, ...(mla ? { experts: 4 } : {}) },
    groups: [
      group('input', 'Token embedding', 'IN', 'INPUT', 'grid'),
      group('d1', 'Decoder layer 1', 1, 'DECODER', 'layers'),
      group('d2', 'Decoder layer 2', 2, '', 'layers'),
      group('output', 'Output projection', 'OUT', 'OUTPUT', 'output'),
    ],
  };
});
