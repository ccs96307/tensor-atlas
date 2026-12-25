import { gemma4Model } from './gemma4.mjs';
import { qwen3vlModel } from './qwen3-vl.mjs';
import { gemma3Model } from './gemma3.mjs';
import { gemma2Model } from './gemma2.mjs';
import { mistralModel } from './mistral.mjs';
import { vitModel } from './vit.mjs';
import { kimiModel } from './kimi-k25.mjs';
import { capturedModels } from './captured-families.mjs';
import { config as llamaConfig, run as runLlama } from './llama.mjs';
import { createRunner, profiles } from './transformer.mjs';

const config = llamaConfig;
const repository = 'https://github.com/ccs96307/tensor-atlas/blob/';
const revision = new URL(import.meta.url).pathname.match(/\/assets\/([a-f0-9]{40})\//)?.[1];
const runtimeLink = file => revision ? repository + revision + '/dist/' + file : new URL('./' + file, import.meta.url).href;
const llamaReference = 'https://github.com/huggingface/transformers/blob/v4.53.3/src/transformers/models/llama/modeling_llama.py';
const llamaSteps = [];
function step(id, group, label, badge, glyph, copy, line, code, tone = '') {
  llamaSteps.push({ id, group, label, badge, glyph, copy, line, code, tone });
}
step('tokens', 'input', 'Tokenization', 'UTF-8', 'ID', 'UTF-8 bytes become token IDs. The beginning-of-sequence token is prepended.', null, 'Browser tokenizer · llama.mjs');
step('embed', 'input', 'Token embedding', 'LOOKUP', 'E', 'Each token ID selects a row of the embedding table, creating one feature vector per position.', 405, 'inputs_embeds = self.embed_tokens(input_ids)');
for (let i = 1; i <= config.layers; i++) {
  step(i + '-norm', i, 'Input RMSNorm', 'NORM', 'σ', 'Rescales each token by the root mean square of its hidden features.', 63, 'variance = hidden_states.pow(2).mean(-1, keepdim=True)');
  step(i + '-qkv', i, 'Q / K / V projection', 'LINEAR', 'Q', 'Projects the hidden state into queries, keys, and values. Four query heads share two key/value heads.', 231, 'query_states = self.q_proj(hidden_states)');
  step(i + '-rope', i, 'Rotary position embedding', 'RoPE', '⟳', 'Rotates pairs of query and key features by angles determined by their position and frequency.', 236, 'query_states, key_states = apply_rotary_pos_emb(…)');
  step(i + '-attn', i, 'Grouped-query attention', 'GQA', 'A', 'Queries attend to keys up to their own position. Two query heads share each key/value head.', 185, 'attn_weights = nn.functional.softmax(…)', 'attention');
  step(i + '-post', i, 'Attention residual', 'ADD', '+', 'The projected attention result is added back to the layer input.', 301, 'hidden_states = residual + hidden_states', 'output');
  step(i + '-ffnorm', i, 'Post-attention RMSNorm', 'NORM', 'σ', 'Normalizes the hidden state before it enters the feed-forward network.', 305, 'hidden_states = self.post_attention_layernorm(hidden_states)');
  step(i + '-mlp', i, 'SwiGLU feed-forward', 'MLP', 'ƒ', 'A SiLU gate modulates an up-projection before the result is projected back to model width.', 151, 'down_proj = self.down_proj(…)', 'mlp');
  step(i + '-out', i, 'Output residual', 'ADD', '+', 'Adds the feed-forward result to the post-attention hidden state.', 307, 'hidden_states = residual + hidden_states', 'output');
}
step('norm', 'output', 'Final RMSNorm', 'NORM', 'σ', 'Rescales the final hidden features before vocabulary projection.', 458, 'hidden_states = self.norm(hidden_states)');
step('head', 'output', 'LM head', 'LOGITS', 'ƒ', 'Projects the hidden state into vocabulary logits. Softmax gives the next-token distribution.', 569, 'logits = self.lm_head(hidden_states[…])', 'output');


const hf = id => 'https://github.com/huggingface/transformers/blob/v4.53.3/src/transformers/models/' + id + '/modeling_' + id + '.py';
const architectures = {
  transformer: { title: 'Transformer', family: 'Encoder–decoder', feature: 'Original baseline', hue: 268, defaultStep: 'd1-cross-attn',
    description: 'Explore the 2017 baseline with sinusoidal positions, an encoder, and a decoder connected by cross-attention.',
    reference: 'https://arxiv.org/abs/1706.03762', references: {} },
  gpt2: { title: 'GPT-2', family: 'Dense decoder', feature: 'Causal attention', hue: 226, defaultStep: 'd1-attn',
    description: 'Follow a causal decoder with learned absolute positions and a GELU feed-forward network.',
    references: { embed:850, pos:860, norm:403, qkv:294, attn:140, post:415, ffnorm:439, mlp:366, out:442, final:943, head:1213 } },
  bert: { title: 'BERT', family: 'Encoder only', feature: 'Bidirectional', hue: 161, defaultStep: 'e1-attn',
    description: 'See how a bidirectional encoder builds contextual representations using both left and right context.',
    references: { embed:181, pos:184, embednorm:186, qkv:233, attn:302, post:436, mlp:508, out:522, hidden:1014 } },
  t5: { title: 'T5', family: 'Encoder–decoder', feature: 'Relative position bias', hue: 314, defaultStep: 'd1-bias',
    description: 'Trace source text and a decoder prefix through bucketed relative positions and encoder–decoder cross-attention.',
    references: { embed:1001, norm:595, qkv:490, bias:457, attn:552, post:608, crossnorm:631, crossqkv:490, crossattn:632, crosspost:642, ffnorm:341, mlp:342, out:343, memory:1146, final:1146, head:1821 } },
  mixtral: { title: 'Mixtral', family: 'Sparse MoE decoder', feature: 'Top-2 expert routing', hue: 37, defaultStep: 'd1-router',
    description: 'Watch a sparse decoder route each token to two experts and combine their weighted outputs.',
    references: { embed:506, norm:346, qkv:265, rope:270, attn:228, post:360, ffnorm:364, router:113, mlp:134, out:366, final:561, head:765 } },
};

const group = (key, label, index, section = '', icon = 'layers') => ({ key, label, index, section, icon });

function groupsFor(profile) {
  const groups = [group('input', profile.seq2seq ? 'Source tokens' : 'Token embedding', 'IN', 'INPUT', 'grid')];
  for (let i = 1; i <= (profile.encoderLayers || 0); i++) groups.push(group('e' + i, 'Encoder layer ' + i, i, i === 1 ? 'ENCODER' : ''));
  if (profile.seq2seq) {
    groups.push(group('memory', 'Encoder memory', 'K/V', 'ENCODER OUTPUT', 'output'));
    groups.push(group('decoder-input', 'Decoder prefix', 'IN', 'DECODER', 'grid'));
  }
  for (let i = 1; i <= (profile.decoderLayers || 0); i++) groups.push(group('d' + i, 'Decoder layer ' + i, i, i === 1 && !profile.seq2seq ? 'DECODER' : ''));
  groups.push(group('output', profile.bert ? 'Hidden states' : 'Output projection', 'OUT', 'OUTPUT', 'output'));
  return groups;
}

function stepsFor(profile, architecture) {
  const steps = [];
  const add = (group, id, label, badge, glyph, copy, reference, tone = '') => {
    steps.push({ group, id, label, badge, glyph, copy, line: architecture.references[reference], tone });
  };
  function input(group, prefix) {
    add(group, prefix + 'tokens', 'Tokenization', 'UTF-8', 'ID',
      profile.bert ? 'The example brackets UTF-8 byte IDs with [CLS] and [SEP].' :
      prefix ? 'The decoder starts with a start token and the UTF-8 bytes in the optional prefix.' :
      'The example maps UTF-8 bytes to token IDs and includes a sequence boundary token.', 'tokenize');
    add(group, prefix + 'embed', 'Token embedding', 'LOOKUP', 'E', 'Each token ID selects a hidden vector from the embedding table.', 'embed');
    if (profile.position) {
      const fixed = profile.position === 'sinusoidal';
      add(group, prefix + 'pos', fixed ? 'Sinusoidal position encoding' : 'Learned position embedding', 'ADD', 'P',
        fixed ? 'Fixed sine and cosine values encode each absolute position and are added to the scaled token embeddings.' :
        profile.bert ? 'Token, learned position, and segment embeddings are added for this single-segment input.' :
        'A learned vector indexed by absolute position is added to each token embedding.', 'pos');
    }
    if (profile.bert) add(group, prefix + 'embednorm', 'Embedding LayerNorm', 'NORM', 'σ', 'Normalizes the combined embedding before the first encoder layer.', 'embednorm');
  }
  function block(key, decoder) {
    const norm = profile.rms ? 'RMSNorm' : 'LayerNorm';
    const residual = profile.preNorm ? 'Residual add' : 'Add & LayerNorm';
    const pre = (suffix, label, ref) => add(key, key + suffix, label + ' ' + norm, 'NORM', 'σ', 'Normalizes hidden features before the sublayer.', ref);
    const merge = (suffix, label, ref) => add(key, key + suffix, label, profile.preNorm ? 'ADD' : 'ADD + NORM', '+',
      profile.preNorm ? 'Adds the projected sublayer result back to its input.' : 'Adds the residual and normalizes the resulting hidden state.', ref, 'output');
    if (profile.preNorm) pre('-norm', 'Input', 'norm');
    add(key, key + '-qkv', 'Q / K / V projection', 'LINEAR', 'Q',
      profile.rotating ? 'Four query heads share two sets of key/value head projections.' : 'Projects this sequence into queries, keys, and values for each head.', 'qkv');
    if (profile.rotating) add(key, key + '-rope', 'Rotary position embedding', 'RoPE', '⟳', 'Rotates the query and key vectors by position before attention.', 'rope');
    if (profile.relative) add(key, key + '-bias', 'Relative position bias', 'BUCKETS', 'Δ', 'A bucket indexed by key–query distance selects the learned bias added to the attention score.', 'bias');
    add(key, key + '-attn', decoder ? (profile.rotating ? 'Grouped-query attention' : 'Causal self-attention') : 'Bidirectional self-attention',
      decoder ? (profile.rotating ? 'GQA' : 'MASKED') : 'FULL', 'A',
      decoder ? 'Each query attends to tokens at or before its own position. Future positions are masked.' :
      'Each query can attend to every position in the source sequence.', 'attn', 'attention');
    merge('-post', 'Attention ' + residual.toLowerCase(), 'post');
    if (decoder && profile.seq2seq) {
      if (profile.preNorm) pre('-crossnorm', 'Cross-attention', 'crossnorm');
      add(key, key + '-cross-qkv', 'Cross-attention Q / K / V', 'Q ≠ K/V', 'Q', 'Queries come from the decoder. Keys and values come from the saved encoder memory.', 'crossqkv');
      add(key, key + '-cross-attn', 'Encoder–decoder attention', 'CROSS', 'C', 'Each decoder query attends to every encoder token. Rows are decoder positions and columns are source positions.', 'crossattn', 'attention');
      merge('-crosspost', 'Cross-attention ' + residual.toLowerCase(), 'crosspost');
    }
    if (profile.preNorm) pre('-ffnorm', 'Feed-forward', 'ffnorm');
    if (profile.experts) add(key, key + '-router', 'Top-2 expert routing', 'MOE', '◇', 'The router scores four experts per token, selects the top two, and renormalizes their weights.', 'router', 'mlp');
    const ffLabel = profile.experts ? 'Weighted expert outputs' : profile.seq2seq ? 'ReLU feed-forward' : 'GELU feed-forward';
    add(key, key + '-mlp', ffLabel, 'MLP', 'ƒ',
      profile.experts ? 'Each selected SwiGLU expert processes the token. The router weights mix the two results.' :
      'A nonlinear expansion projects back to the residual stream width.', 'mlp', 'mlp');
    merge('-out', 'Feed-forward ' + residual.toLowerCase(), 'out');
  }
  input('input', '');
  for (let i = 1; i <= (profile.encoderLayers || 0); i++) block('e' + i, false);
  if (profile.seq2seq) {
    add('memory', 'memory', 'Encoder memory', 'MEMORY', 'M', 'The encoder output provides keys and values to every decoder cross-attention layer.', 'memory', 'output');
    input('decoder-input', 'dec-');
  }
  for (let i = 1; i <= (profile.decoderLayers || 0); i++) block('d' + i, true);
  if (profile.bert) {
    add('output', 'hidden', 'Contextual hidden states', 'ENCODING', 'H', 'One contextual vector per input position, including [CLS] and [SEP].', 'hidden', 'output');
  } else {
    if (profile.preNorm) add('output', 'norm', 'Final ' + (profile.rms ? 'RMSNorm' : 'LayerNorm'), 'NORM', 'σ', 'Normalizes the final decoder features before vocabulary projection.', 'final');
    add('output', 'head', 'LM head', 'LOGITS', 'ƒ', 'Projects the final decoder state into vocabulary logits, then applies softmax for next-token probabilities.', 'head', 'output');
  }
  return steps;
}

const llama = {
  id: 'llama', title: 'Llama', family: 'Dense decoder', feature: 'RoPE + grouped queries', hue: 268,
  description: 'Follow a Llama token through rotary positions, grouped-query attention, and SwiGLU.',
  config: { ...llamaConfig, decoderLayers: llamaConfig.layers }, steps: llamaSteps, run: runLlama,
  reference: llamaReference, implementation: runtimeLink('llama.mjs'), revision, defaultStep: '1-attn',
  groups: [
    group('input', 'Token embedding', 'IN', 'INPUT', 'grid'),
    ...Array.from({ length: llamaConfig.layers }, (_, i) => group(i + 1, 'Decoder layer ' + (i + 1), i + 1, i === 0 ? 'DECODER' : '')),
    group('output', 'Output projection', 'OUT', 'OUTPUT', 'output'),
  ],
};

function entry(id) {
  const architecture = architectures[id], config = profiles[id];
  return { ...architecture, id, config, groups: groupsFor(config), steps: stepsFor(config, architecture),
    reference: architecture.reference ?? hf(id), implementation: runtimeLink('transformer.mjs'), revision, run: createRunner(config) };
}

export const models = [entry('transformer'), vitModel, kimiModel, mistralModel, gemma2Model, gemma3Model, gemma4Model, qwen3vlModel, ...capturedModels, llama, entry('gpt2'), entry('bert'), entry('t5'), entry('mixtral')];
