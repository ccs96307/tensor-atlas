import { gemmaExample } from './gemma4-view.mjs';
// Dependencies refer to trace step IDs. An absent ID is a parameter or an
// intermediate value that has no standalone trace step.
const equation = (math, output, inputs = [], note = '') => ({ math, output, inputs, note });

const layerNorm = 'LN(x) = γ ⊙ (x − mean(x)) / √(var(x) + ε) + β';
const rmsNorm = 'RMSNorm(x) = γ ⊙ x / √(mean(x²) + ε)';
const swiglu = 'FFN(x) = W↓ · [SiLU(Wg x) ⊙ (Wu x)]';
const gelu = 'GELU(x) = x · Φ(x)';

export function architectureSummary(model) {
  return {
    vit: 'A patch projection turns the image into a token sequence. Every encoder block mixes all positions, including [CLS], through self-attention. The head reads only the final [CLS] vector to classify the image.',
    llama: 'Each block normalizes the token state, then uses rotary positions and shared key/value heads for causal attention. Attention and SwiGLU each add an update to the residual stream.',
    qwen3_vl: 'The terminal vision merger replaces media placeholders in the text sequence. M-RoPE supplies three position coordinates. DeepStack sends intermediate vision features to matching decoder blocks and adds them only at the visual-token rows.',
    kimi_k25: model.config.cacheReplay ?
      'Prefill writes compressed KV latents and rotary keys. Each decode round reads the preceding cache, appends the new rows, and reuses the full sequence in MLA.' :
      'The vision encoder and projector produce vectors that replace media placeholders. The text decoder uses compressed key/value latents for attention and mixes routed and shared experts.',
  }[model.id];
}

function vit(step, group) {
  const id = String(group.key);
  const input = id === 'v1' ? 'positions' : 'v' + (group.index - 1) + '-out';
  const prev = suffix => id + '-' + suffix;
  return {
    pixels: equation('X[b,c,y,x] = RGB[b,y,x,c] / 127.5 − 1', 'X · batch, channel, y, x', [],
      'The trace starts with the normalized image. b is the batch index; c is the RGB channel.'),
    patches: equation('P[4r+s,c,u,v] = X[0,c,4r+u,4s+v]', 'P · patch, channel, y, x',
      [['X · image', 'pixels']], 'r and s locate a patch in the 4 × 4 grid. u and v locate a pixel inside that patch. This is a derived view of the exact receptive fields read by Conv2D.'),
    conv: equation('G[b,d,r,s] = β[d] + Σ(c,u,v) W[d,c,u,v] · X[b,c,4r+u,4s+v]', 'G · batch, feature, row, column',
      [['X · image', 'pixels'], ['W, β · learned kernel and bias']], 'Kernel and stride are both 4. Each of the 16 grid locations produces 32 feature values. The patch view groups the same pixels; the convolution reads X.'),
    'patch-embed': equation('T[b,4r+s,d] = G[b,d,r,s]', 'T · batch, patch token, feature',
      [['G · projected grid', 'conv']], 'Flatten the two spatial axes in row-major order, then move the feature axis to the end. The value stays the same.'),
    'cls-embed': equation('U[b,:,:] = concat([CLS], T[b,:,:], axis=token)', 'U · batch, 17 tokens, feature',
      [['T · patch sequence', 'patch-embed'], ['[CLS] · learned token']], 'Position 0 becomes [CLS]. Patch token p moves to position p + 1.'),
    positions: equation('H₀[b,t,d] = U[b,t,d] + Epos[t,d]', 'H₀ · encoder input',
      [['U · sequence with [CLS]', 'cls-embed'], ['Epos · learned position table']], 'This sequence is the input of encoder block 1.'),
    norm: equation('H = ' + layerNorm, 'H · normalized sequence', [['x · last encoder block', 'v3-out'], ['γ, β · learned parameters']]),
    'cls-readout': equation('z[b,d] = H[b,0,d]', 'z · batch, feature', [['H · normalized sequence', 'norm']],
      'The head reads [CLS] only. Its vector already contains patch information mixed by self-attention.'),
    classification: equation('ℓ = Wcls z + bcls;  p[c] = exp(ℓ[c]) / Σⱼ exp(ℓ[j])', 'ℓ · class logits',
      [['z · [CLS] vector', 'cls-readout'], ['Wcls, bcls · classifier parameters']], 'The tensor is the captured logits. The inspector shows the softmax probabilities derived from them.'),
    [prev('norm')]: equation('u = ' + layerNorm, 'u · normalized block input', [['x · block input', input], ['γ, β · learned parameters']]),
    [prev('qkv')]: equation('Q = Wq u + bq;  K = Wk u + bk;  V = Wv u + bv', 'Q, K, V · batch, head, token, head feature',
      [['u · normalized input', prev('norm')]], 'Split 32 projected features into 4 heads of width 8.'),
    [prev('scores')]: equation('S[h,q,k] = (Q[h,q,:] · K[h,k,:]) / √dₕ', 'S · raw query × key scores',
      [['Q, K · projections', prev('qkv')]], 'Each head compares all 17 query positions with all 17 key positions. dₕ is head width (8 in this trace).'),
    [prev('attn')]: equation('A[h,q,k] = softmaxₖ(S[h,q,k])', 'A · attention probabilities',
      [['S · scores', prev('scores')]], 'Each query row sums to 1 over the keys, including [CLS]. [CLS] and all patches can attend to one another.'),
    [prev('projection')]: equation('m[h,q,:] = Σₖ A[h,q,k] V[h,k,:];  y = Wo concatₕ(m) + bo', 'y · attention update',
      [['A · attention weights', prev('attn')], ['V · value vectors', prev('qkv')]]),
    [prev('attn-residual')]: equation('r = x + y', 'r · attention residual stream',
      [['x · original block input', input], ['y · attention update', prev('projection')]], 'The input bypasses LayerNorm and attention on the residual branch.'),
    [prev('ffnorm')]: equation('n = LN(r)', 'n · normalized attention residual', [['r · attention residual', prev('attn-residual')]], layerNorm),
    [prev('fc1')]: equation('a = W₁ n + b₁', 'a · expanded features', [['n · normalized residual', prev('ffnorm')]], 'The feature axis expands from 32 to 64.'),
    [prev('gelu')]: equation('g = GELU(a)', 'g · activated features',
      [['a · expanded features', prev('fc1')]], gelu + ', where Φ is the standard normal cumulative distribution function.'),
    [prev('fc2')]: equation('f = W₂ g + b₂', 'f · feed-forward update', [['g · activated features', prev('gelu')]], 'Project 64 features back to 32.'),
    [prev('out')]: equation('xnext = r + f', 'xnext · next block input',
      [['r · attention residual', prev('attn-residual')], ['f · feed-forward update', prev('fc2')]], 'The residual branch bypasses the feed-forward module.'),
  }[step.id];
}

function llama(step, group, model) {
  const prev = suffix => group.key + '-' + suffix;
  const input = group.index === 1 ? 'embed' : (group.index - 1) + '-out';
  const lastBlock = model.steps.filter(item => /^\d+-out$/.test(item.id)).at(-1)?.id;
  return {
    embed: equation('x[t,:] = E[ids[t],:]', 'x · token hidden states', [['ids · input tokens', 'tokens'], ['E · embedding table']]),
    norm: equation('H = ' + rmsNorm, 'H · final normalized states', [['x · final block output', lastBlock]]),
    head: equation('ℓ = Wlm H;  p = softmax(ℓlast)', 'ℓ · vocabulary logits', [['H · normalized states', 'norm']]),
    [prev('norm')]: equation('u = ' + rmsNorm, 'u · normalized block input', [['x · incoming residual', input]]),
    [prev('qkv')]: equation('Q = Wq u;  K = Wk u;  V = Wv u', 'Q, K, V · query and KV heads', [['u · normalized input', prev('norm')]]),
    [prev('rope')]: equation('Q̃ₜ = R(t) Qₜ;  K̃ₜ = R(t) Kₜ', 'Q̃, K̃ · rotated heads', [['Q, K · projected heads', prev('qkv')]], 'R(t) rotates feature pairs by frequency-dependent angles at position t; V is unchanged.'),
    [prev('attn')]: equation('A[h,q,k] = softmaxₖ(Q̃[h,q] · K̃[g(h),k] / √dₕ + M[q,k])', 'A · attention probabilities',
      [['Q̃, K̃ · rotated heads', prev('rope')]], 'g(h) maps a query head to its shared KV head. M is −∞ for future keys and 0 otherwise.'),
    [prev('post')]: equation('r = x + Wo concatₕ(Aₕ Vg(h))', 'r · attention residual',
      [['x · original block input', input], ['A · attention weights', prev('attn')], ['V · unrotated values', prev('qkv')]]),
    [prev('ffnorm')]: equation('n = RMSNorm(r)', 'n · normalized residual', [['r · attention residual', prev('post')]], rmsNorm),
    [prev('mlp')]: equation(swiglu, 'f · feed-forward update', [['x · normalized residual', prev('ffnorm')]]),
    [prev('out')]: equation('xnext = r + f', 'xnext · next block input', [['r · attention residual', prev('post')], ['f · feed-forward update', prev('mlp')]]),
  }[step.id];
}

function qwenVl(step, group, model) {
  const video = model.config.media === 'video';
  const grid = video ? 'video-grid' : 'image-grid';
  const mask = video ? 'video-mask' : 'image-mask';
  if (/^v\d+-(attn|out)$/.test(step.id)) {
    const previous = group.index === 1 ? 'vision-pos' : 'v' + (group.index - 1) + '-out';
    if (step.id.endsWith('-attn')) {
      return equation('Q̃, K̃ = RoPE₂ᴅ(Q, K);  A = softmaxₖ(Q̃ K̃ᵀ / √dₕ)', 'A · vision attention probabilities',
        [['X · incoming visual states', previous], ['Spatial positions and temporal groups', grid]],
        'Q, K and V are projected from LayerNorm(X). ' + (video ?
          'Each frame pair has its own 8 × 8 attention matrix per head. Patches from different temporal groups cannot attend to each other.' :
          'All 16 patches share a single attention grid per head. Each query can read every key.'));
    }
    return equation('R = X + Wo concatₕ(Aₕ Vₕ) + bo;  H = R + MLP(LN(R))', 'H · visual residual stream',
      [['X · skip connection and value source', previous], ['A · vision attention weights', group.key + '-attn']],
      'V comes from the normalized block input. H continues along the vision tower and also feeds this block’s DeepStack merger. R is an intermediate in the formula.');
  }
  if (/^d\d+-(norm|mlp|out)$/.test(step.id)) {
    const input = group.index === 1 ? 'fusion' : 'd' + (group.index - 1) + '-inject';
    if (step.id.endsWith('-norm')) return equation('u = ' + rmsNorm, 'u · normalized input',
      [['x · incoming decoder stream', input]], 'The first block receives the fused prompt. Later blocks in this trace receive the preceding DeepStack update.');
    const residual = [['x · incoming decoder stream', input], ['A · causal attention weights', group.key + '-attn'],
      ['u · value projection input', group.key + '-norm']];
    if (step.id.endsWith('-mlp')) return equation('r = x + Wo concatₕ(Aₕ Vg(h));  f = FFN(RMSNorm(r))', 'f · feed-forward update',
      residual, swiglu + '. V is projected from u. Each pair of query heads shares a value head g(h). The intermediate r includes the attention residual.');
    return equation('Hblock = x + Wo concatₕ(Aₕ Vg(h)) + f', 'Hblock · block output before visual addition',
      [...residual, ['f · feed-forward update', group.key + '-mlp']],
      'The first residual adds the attention update. The second adds the feed-forward update. Only the first three blocks receive an additional DeepStack update.');
  }
  if (step.id.endsWith('-deepstack')) return equation('Dᵢ = DeepStackMergerᵢ(Hvision,ᵢ)', 'Dᵢ · visual addend for decoder block ' + group.index,
    [['Hvision,ᵢ · vision block output', group.key + '-out']], 'The vision sequence also continues to the next vision block or the terminal merger. This addend takes a separate path.');
  if (step.id.endsWith('-inject')) return equation('Hnext[b,sⱼ,:] = Hblock[b,sⱼ,:] + Dᵢ[j,:]', 'Hnext · residual stream after DeepStack',
    [['Hblock · decoder output', group.key + '-out'], ['Dᵢ · matching vision block', 'v' + group.index + '-deepstack'], ['sⱼ · visual token positions', mask]],
    'Only visual rows sⱼ receive the addition. All text rows are copied unchanged.');
  if (/^d\d+-attn$/.test(step.id)) return equation('A = softmaxₖ(Q̃ K̃ᵀ / √dₕ + M)', 'A · causal attention probabilities',
    [['Normalized decoder state', group.key + '-norm'], ['M-RoPE position coordinates', 'mrope']],
    'Q̃ and K̃ are the rotary projections, with grouped key/value heads. M masks future positions.');
  return {
    tokens: equation(video ? 'ids = [BOS] ∥ group₁ ∥ group₂ ∥ bytes(prompt)' : 'ids = [BOS] ∥ [259] × 4 ∥ bytes(prompt)',
      'ids · token sequence', [], video ? 'Each group contains timestamp text and two video slots (ID 260) between vision boundaries. Prompt byte IDs use an offset of 3.' :
        'Four image slots follow the start token. The demonstration encodes each prompt byte as its value plus 3.'),
    pixels: equation('P[j,:] = flatten(RGBpatch / 127.5 − 1)', 'P · packed patch rows', [],
      'Each row packs 3 channels × 2 frames × 4 × 4 pixels. ' + (video ? 'Each consecutive pair of frames forms one temporal group.' : 'The still image is repeated in both time slots.')),
    [grid]: equation(video ? '(T, H, W) = (4/2, 8/4, 16/4) = (2, 2, 4)' : '(T, H, W) = (2/2, 16/4, 16/4) = (1, 4, 4)',
      'Grid · temporal groups, patch rows, patch columns', [], 'T × H × W gives 16 patches. Merging each 2 × 2 spatial neighborhood leaves four visual tokens.'),
    [mask]: equation('mask[b,t] = (ids[b,t] = ' + model.config.mediaToken + ')', 'mask · visual placeholder rows',
      [['ids · prompt with placeholders', 'tokens']], 'The same positions are used for the initial feature replacement and the three DeepStack additions.'),
    norm: equation('H = ' + rmsNorm, 'H · normalized decoder states',
      [['x · last decoder output', 'd' + model.config.decoderLayers + '-out']]),
    head: equation('logits[b,t,:] = Wlm H[b,t,:]', 'logits · vocabulary scores',
      [['H · final normalized states', 'norm']], 'Softmax over the last position converts logits to next-token probabilities.'),
    embed: equation('Htext[b,t,:] = E[ids[b,t],:]', 'Htext · prompt embeddings', [['ids · prompt with placeholders', 'tokens']]),
    'patch-embed': equation('V₀[j,:] = Conv3D(P[j,:,:,:,:])', 'V₀ · one vector per packed patch',
      [['P · packed patch blocks', 'pixels']], 'Conv3D projects channels, temporal slots, and spatial pixels to a single feature vector per patch.'),
    'vision-pos': equation('Hvision,₀ = V₀ + Einterp', 'Hvision,₀ · positioned patches',
      [['V₀ · projected patches', 'patch-embed'], ['Spatial grid metadata', grid]], 'Position embeddings are interpolated on the spatial grid.'),
    project: equation('F = Mergerfinal(Hvision,last)', 'F · visual vectors for the decoder input',
      [['Hvision,last · final vision block', 'v' + model.config.encoderLayers + '-out']], 'The terminal merger groups neighboring patches and projects them into text hidden width.'),
    fusion: equation('H₀[b,sⱼ,:] = F[j,:];  H₀[b,t,:] = Htext[b,t,:] for text rows', 'H₀ · fused input sequence',
      [['Htext · prompt embeddings', 'embed'], ['F · terminal visual features', 'project'], ['sⱼ · placeholder positions', mask]], 'The terminal merger replaces placeholder rows once. DeepStack adds separate features after early decoder blocks.'),
    mrope: equation('pos[j] = (tⱼ, hⱼ, wⱼ);  Q̃ = R(pos) Q;  K̃ = R(pos) K', 'pos · time, height, width coordinates',
      [['ids · prompt and placeholders', 'tokens'], ['Media grid metadata', grid]],
      'The trace shows the position indices consumed by the rotary operation. For video, seconds appear separately as timestamp text.'),
  }[step.id];
}

function kimiCache(step) {
  const round = step.round;
  const id = (n, operation) => (n ? 'decode-' + n + '-' : '') + operation;
  const cache = (n, action) => id(n, step.group + '-cache-' + action);
  switch (step.cacheAction) {
    case 'read':
      return equation('Cprefix = Cᵣ₋₁', 'Cprefix · stored latent and rotary key',
        [['Cache from the previous round', cache(round - 1, 'reuse')]]);
    case 'write':
      return equation('ΔC = (znew, K̃new)', 'ΔC · rows appended in this round',
        [['Current token KV projection', id(round, step.group + '-kv')]],
        'znew stores the normalized latent. K̃new stores the rotary key. Prefill writes multiple rows; decoding appends one.');
    case 'reuse':
      return equation(round ? 'Cᵣ = concat(Cprefix, ΔC, axis=position)' : 'C₀ = ΔC', 'Cᵣ · KV cache used by MLA',
        [...(round ? [['Cprefix · previously stored rows', cache(round, 'read')]] : []), ['ΔC · new rows', cache(round, 'write')]]);
    default:
      if (!/^d\d+-attn$/.test(step.operation)) return null;
      return equation('K, V ← expand(Cᵣ);  A = softmaxₖ(score(Q, K) + M)', 'A · MLA attention probabilities',
        [['Cᵣ · prefix plus newly written rows', cache(round, 'reuse')]],
        'The cache holds compressed KV latents and rotary keys. MLA reconstructs the key/value representations that the current queries attend to.');
  }
}

export function operationMath(model, step) {
  if (step.formula) return step.formula;
  const group = model.groups.find(item => item.key === step.group);
  const specific = model.id === 'vit' ? vit(step, group) : model.id === 'llama' ? llama(step, group, model) :
    model.id === 'qwen3_vl' ? qwenVl(step, group, model) : model.config.cacheReplay ? kimiCache(step) : null;
  if (specific) return specific;
  const { badge, label } = step;
  if (/RMSNorm/i.test(label)) return equation('y = ' + rmsNorm, 'y · normalized features');
  if (/LayerNorm/i.test(label) && badge === 'NORM') return equation('y = ' + layerNorm, 'y · normalized features');
  if (badge === 'LOOKUP' && !/scaled/i.test(label)) return equation('X[t,:] = E[ids[t],:]', 'X · embedding sequence');
  if (/SwiGLU/i.test(label)) return equation(swiglu, 'FFN · feed-forward update');
  if (/GELU-gated/i.test(label)) return equation('FFN(x) = W↓ · [GELU(Wg x) ⊙ (Wu x)]', 'FFN · feed-forward update');
  if (badge === 'ADD' && /residual|block output/i.test(label)) return equation('y = x + Δx', 'y · updated residual stream');
  if (badge === 'ADD + NORM') return equation('y = LN(x + Δx)', 'y · normalized residual stream', [], layerNorm);
  if (badge === 'SCATTER') return equation('H[b,sⱼ,:] = F[j,:]', 'H · fused text and vision states', [], 'The visual features F replace the token embeddings at placeholder positions sⱼ.');
  if (step.id.endsWith('-cross-qkv')) return equation('Q = Wq Hdecoder;  K = Wk Hencoder;  V = Wv Hencoder', 'Q, K, V · cross-attention projections',
    [['Encoder hidden states', 'memory']]);
  if (step.id.endsWith('-cross-attn')) return equation('A = softmaxₖ(score(Qdecoder, Kencoder))', 'A · source-token attention probabilities',
    [['Q, K, V · cross projections', group.key + '-cross-qkv']], 'The decoder supplies queries. The encoder supplies keys and values; A V mixes the encoder values.');
  if (badge === 'WINDOW' || ((badge === 'LOCAL' || badge === 'GLOBAL') && model.id === 'gemma2')) {
    const local = badge !== 'GLOBAL';
    return equation('M[q,k] = 0 if ' + (local ? '0 ≤ q − k < W' : 'k ≤ q') + ';  −∞ otherwise',
      'M · additive attention mask', [], local ? 'W is the sliding-window size.' : 'Each query can see all preceding positions and itself.');
  }
  return null;
}

export function operationExample(model, step, trace) {
  if (model.id === 'gemma4') return gemmaExample(step, trace);
  if (model.id === 'qwen3_vl' && step.id.endsWith('-inject')) {
    const mask = model.config.media === 'video' ? 'video-mask' : 'image-mask';
    const position = trace[mask].rows.findIndex(row => row[0]);
    const [after, before, addend] = trace[step.id].variants;
    if (position < 0 || !before.rows[position] || !addend.rows[0]) return null;
    return 'First visual slot [' + position + ', 0]: block output ' + before.rows[position][0].toFixed(5) +
      ' + visual feature (' + addend.rows[0][0].toFixed(5) + ') → ' + after.rows[position][0].toFixed(5) +
      '. Values are rounded for display.';
  }
  if (model.id !== 'vit') return null;
  if (step.id === 'patch-embed') {
    const gridValue = trace.conv.rows[6]?.[3];
    const patchValue = trace[step.id].rows[6]?.[3];
    if (gridValue === undefined || patchValue === undefined) return null;
    return 'Grid [0,3,1,2] = ' + gridValue.toFixed(5) + ' → token [0,6,3] = ' + patchValue.toFixed(5) + ' (4 × 1 + 2 = 6).';
  }
  if (step.id.endsWith('-attn')) {
    const scores = trace[step.id.replace(/-attn$/, '-scores')]?.variants?.[0]?.rows[0];
    const probability = trace[step.id].variants?.[0]?.rows[0]?.[0];
    if (scores?.length !== trace[step.id].dims.at(-1) || probability === undefined) return null;
    const max = Math.max(...scores);
    const total = scores.reduce((sum, n) => sum + Math.exp(n - max), 0);
    const computed = Math.exp(scores[0] - max) / total;
    return 'Head 1, [CLS] → [CLS]: raw score ' + scores[0].toFixed(5) + ' → row softmax ' + computed.toFixed(5) +
      ' (captured ' + probability.toFixed(5) + ').';
  }
  return null;
}
