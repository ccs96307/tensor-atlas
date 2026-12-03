import { config, run, tokenLabel } from './llama.mjs';

const icons = {
  code: '<path d="m9 6-6 6 6 6m6-12 6 6-6 6m-2-15-2 18"/>',
  terminal: '<path d="m4 6 6 6-6 6m9 0h7"/>',
  layers: '<path d="m12 3 9 5-9 5-9-5 9-5Zm-9 9 9 5 9-5M3 16l9 5 9-5"/>',
  flow: '<rect x="9" y="2" width="6" height="5" rx="1"/><rect x="2" y="17" width="6" height="5" rx="1"/><rect x="16" y="17" width="6" height="5" rx="1"/><path d="M12 7v5m-7 5v-5h14v5"/>',
  inspect: '<rect x="3" y="3" width="18" height="18" rx="3"/><path d="M3 9h18M9 9v12m5-7h3m-3 3h3"/>',
  play: '<path d="m8 4 12 8-12 8z"/>',
  pause: '<path d="M9 5v14m6-14v14"/>',
  prev: '<path d="M5 5v14m14-14L8 12l11 7z"/>',
  next: '<path d="M19 5v14M5 5l11 7-11 7z"/>',
  close: '<path d="m6 6 12 12M18 6 6 18"/>',
  grid: '<rect x="3" y="3" width="18" height="18" rx="2"/><path d="M3 9h18M3 15h18M9 3v18m6-18v18"/>',
  output: '<path d="M4 19V5m0 14h16M8 15l4-4 3 2 5-6"/>',
};
const icon = name => '<svg class="icon" viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.55" stroke-linecap="round" stroke-linejoin="round">' + icons[name] + '</svg>';
document.querySelectorAll('[data-icon]').forEach(e => { e.innerHTML = icon(e.dataset.icon); });
const $ = id => document.getElementById(id);
const pad = n => String(n).padStart(2, '0');
const ref = 'https://github.com/huggingface/transformers/blob/v4.53.3/src/transformers/models/llama/modeling_llama.py';
const steps = [];
function step(id, group, label, badge, glyph, copy, line, code, tone = '') {
  steps.push({ id, group, label, badge, glyph, copy, line, code, tone });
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

const groups = [
  { label: 'Token embedding', key: 'input', icon: 'grid', index: 'IN', section: 'INPUT' },
  ...Array.from({ length: config.layers }, (_, i) => ({ label: 'Decoder layer ' + pad(i + 1), key: i + 1, icon: 'layers', index: pad(i + 1), section: i === 0 ? 'TRANSFORMER STACK' : '' })),
  { label: 'Output projection', key: 'output', icon: 'output', index: 'OUT', section: 'OUTPUT' },
];
let result = run($('prompt').value), current = 5, variant = 0, timer = null;
const timeline = $('timeline');
timeline.max = String(steps.length - 1);
const tree = $('tree');
for (const group of groups) {
  if (group.section) {
    const title = document.createElement('div');
    title.className = 'tree-label';
    title.textContent = group.section;
    tree.append(title);
  }
  const button = document.createElement('button');
  button.type = 'button';
  button.dataset.group = String(group.key);
  button.innerHTML = '<span class="tree-icon">' + icon(group.icon) + '</span>' + group.label + '<span class="tree-index">' + group.index + '</span>';
  button.onclick = () => {
    stop();
    select(steps.findIndex(item => item.group === group.key && (!Number.isInteger(group.key) || item.id.endsWith('-attn'))));
  };
  tree.append(button);
}
function drawFlow() {
  const currentStep = steps[current];
  const group = currentStep.group;
  const diagram = $('diagram');
  const retain = document.activeElement?.dataset?.step;
  $('block-label').textContent = Number.isInteger(group) ? 'LAYER ' + pad(group) + ' / ' + pad(config.layers) : group.toUpperCase();
  if (diagram.dataset.group !== String(group)) {
    diagram.replaceChildren();
    diagram.dataset.group = String(group);
    const before = document.createElement('p');
    before.className = 'flow-caption';
    before.textContent = group === 'input' ? 'INPUT TEXT' : group === 'output' ? 'FINAL HIDDEN STATE' : 'INPUT HIDDEN STATE';
    diagram.append(before);
    const column = document.createElement('div');
    column.className = 'flow-group';
    if (Number.isInteger(group)) {
      for (const branch of ['attn-branch', 'mlp-branch']) {
        const residual = document.createElement('div');
        residual.className = 'residual ' + branch;
        residual.innerHTML = '<span>RESIDUAL</span>';
        residual.setAttribute('aria-hidden', 'true');
        column.append(residual);
      }
    }
    const visible = steps.filter(item => item.group === group);
    for (const [i, item] of visible.entries()) {
      if (i) {
        const connector = document.createElement('div');
        connector.className = 'connector';
        column.append(connector);
      }
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'flow-node ' + item.tone;
      button.dataset.step = item.id;
      button.innerHTML = '<span class="glyph" aria-hidden="true">' + item.glyph + '</span><span>' + item.label + '</span><small>' + item.badge + '</small>';
      button.onclick = () => { stop(); select(steps.indexOf(item)); };
      column.append(button);
    }
    diagram.append(column);
    const after = document.createElement('p');
    after.className = 'flow-caption flow-footer';
    after.textContent = group === 'output' ? 'NEXT TOKEN DISTRIBUTION' : 'OUTPUT HIDDEN STATE';
    diagram.append(after);
  }
  diagram.querySelectorAll('[data-step]').forEach(button => {
    const active = button.dataset.step === currentStep.id;
    button.classList.toggle('active', active);
    button.setAttribute('aria-pressed', String(active));
    if (button.dataset.step === retain && document.activeElement === document.body) button.focus();
  });
  tree.querySelectorAll('[data-group]').forEach(button => {
    const active = button.dataset.group === String(group);
    button.classList.toggle('active', active);
    button.setAttribute('aria-pressed', String(active));
  });
}
function create(tag, className, text) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text !== undefined) element.textContent = text;
  return element;
}
function drawInspector() {
  const item = steps[current], tensor = result.trace[item.id];
  const selected = tensor.variants?.[variant] ?? tensor;
  const panel = $('inspector');
  panel.replaceChildren();
  panel.append(create('div', 'inspect-kicker', item.group === 'input' ? 'INPUT' : item.group === 'output' ? 'OUTPUT' : 'DECODER LAYER ' + pad(item.group)));
  panel.append(create('h3', 'inspect-name', item.label), create('p', 'inspect-copy', item.copy));
  const shape = create('div', 'shape');
  shape.append(create('span', 'micro', tensor.variants ? 'VIEW SHAPE' : 'OUTPUT SHAPE'), create('code', '', '[' + selected.dims.join(' × ') + ']'));
  panel.append(shape);
  const view = create('div', 'inspector-view');
  const header = create('div', 'visual-head');
  header.append(create('span', 'micro', tensor.attention ? 'ATTENTION MAP' : item.id === 'tokens' ? 'TOKEN IDS' : 'TENSOR VALUES'));
  if (tensor.variants) {
    const variants = create('div', 'variants');
    tensor.variants.forEach((value, index) => {
      const button = create('button', index === variant ? 'active' : '', value.label);
      button.type = 'button';
      button.setAttribute('aria-pressed', String(index === variant));
      button.onclick = () => { stop(); variant = index; drawInspector(); panel.querySelectorAll('.variants button')[index].focus(); };
      variants.append(button);
    });
    header.append(variants);
  }
  view.append(header);
  if (item.id === 'tokens') {
    const tokens = create('div', 'tokens');
    result.ids.forEach(id => {
      const token = create('span', 'token', tokenLabel(id));
      token.title = 'Token ID ' + id;
      token.setAttribute('aria-label', tokenLabel(id) + ', ID ' + id);
      tokens.append(token);
    });
    view.append(tokens);
  } else {
    const rows = selected.rows;
    const shownRows = tensor.attention ? rows.length : Math.min(rows.length, 8);
    const shownCols = tensor.attention ? rows[0].length : Math.min(rows[0].length, 16);
    const limit = tensor.attention ? 1 : Math.max(0.01, ...rows.slice(0, shownRows).flatMap(row => Array.from(row.slice(0, shownCols), Math.abs)));
    const grid = create('div', 'tensor-grid');
    grid.style.setProperty('--cols', shownCols);
    if (tensor.attention) grid.style.setProperty('--cell-height', Math.min(12, Math.max(4, 128 / shownRows)) + 'px');
    const legend = create('div', 'legend');
    legend.append(create('span', '', tensor.attention ? '0' : '−' + limit.toFixed(2)), create('span', 'legend-bar'), create('span', '', tensor.attention ? '1' : '+' + limit.toFixed(2)));
    if (!tensor.attention) legend.children[1].style.background = 'linear-gradient(90deg,#86b7fb,#272044,#ddbdff)';
    const sample = create('div', 'cell-value', shownRows < rows.length || shownCols < rows[0].length ? 'First ' + shownRows + ' rows × ' + shownCols + ' columns' : 'Select a cell to inspect its value');
    for (let row = 0; row < shownRows; row++) {
      for (let col = 0; col < shownCols; col++) {
        const value = rows[row][col];
        const amount = Math.abs(value) / limit;
        const masked = tensor.attention && col > row;
        const label = '[' + row + ', ' + col + '] = ' + value.toFixed(5) + (masked ? ' (masked)' : '');
        const cell = create('button', 'tensor-cell');
        cell.type = 'button';
        cell.tabIndex = row === 0 && col === 0 ? 0 : -1;
        cell.title = label;
        cell.setAttribute('aria-label', label);
        cell.style.background = masked ? '#171523' : value < 0 ? 'hsl(218 61% ' + (18 + amount * 58) + '%)' : 'hsl(266 66% ' + (22 + Math.sqrt(amount) * 58) + '%)';
        cell.onfocus = cell.onpointerenter = cell.onclick = () => { sample.textContent = label; };
        cell.onkeydown = event => {
          const offset = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -shownCols, ArrowDown: shownCols }[event.key];
          if (offset === undefined) return;
          event.preventDefault();
          if ((event.key === 'ArrowLeft' && col === 0) || (event.key === 'ArrowRight' && col === shownCols - 1)) return;
          const next = grid.children[row * shownCols + col + offset];
          if (next) { grid.querySelector('[tabindex="0"]').tabIndex = -1; next.tabIndex = 0; next.focus(); }
        };
        grid.append(cell);
      }
    }
    view.append(grid, legend, sample);
  }
  panel.append(view);
  if (item.id === 'head') {
    const output = create('div', 'code-card');
    output.append(create('div', 'micro', 'TOP 5 NEXT TOKENS'));
    const list = create('div', 'ranking');
    list.style.marginTop = '8px';
    for (const token of result.top) {
      const row = create('div', 'rank');
      const progress = create('progress');
      progress.max = 1;
      progress.value = token.p;
      progress.setAttribute('aria-label', 'Probability of ' + token.label);
      row.append(create('span', '', token.label), progress, create('span', '', (token.p * 100).toFixed(2) + '%'));
      list.append(row);
    }
    output.append(list);
    panel.append(output);
  }
  const source = create('div', 'code-card');
  const link = create('a', 'code-line', item.code);
  link.href = item.line === null ? './llama.mjs' : ref + '#L' + item.line;
  link.target = '_blank';
  link.rel = 'noreferrer';
  source.append(create('div', 'micro', item.line === null ? 'IMPLEMENTATION' : 'PYTORCH REFERENCE · L' + item.line), link);
  panel.append(source);
}
function select(index) {
  current = Math.max(0, Math.min(steps.length - 1, index));
  variant = 0;
  timeline.value = String(current);
  timeline.setAttribute('aria-valuetext', steps[current].label + ', step ' + (current + 1) + ' of ' + steps.length);
  $('step-label').textContent = pad(current + 1) + ' / ' + pad(steps.length);
  $('prev').disabled = current === 0;
  $('next').disabled = current === steps.length - 1;
  drawFlow();
  drawInspector();
}
function togglePlay() {
  if (timer !== null) { stop(); return; }
  if (current === steps.length - 1) select(0);
  $('play').innerHTML = icon('pause');
  $('play').setAttribute('aria-label', 'Pause trace');
  timer = setInterval(() => {
    select(current + 1);
    if (current === steps.length - 1) stop();
  }, 570);
}
function stop() {
  if (timer !== null) clearInterval(timer);
  timer = null;
  $('play').innerHTML = icon('play');
  $('play').setAttribute('aria-label', 'Play trace');
}
$('prev').onclick = () => { stop(); select(current - 1); };
$('next').onclick = () => { stop(); select(current + 1); };
$('play').onclick = togglePlay;
timeline.oninput = () => { stop(); select(Number(timeline.value)); };
const prompt = $('prompt'), count = $('prompt-count'), error = $('prompt-error');
const textEncoder = new TextEncoder();
prompt.oninput = () => {
  const length = textEncoder.encode(prompt.value).length;
  count.textContent = length + ' / ' + (config.context - 1) + ' bytes';
  error.hidden = length < config.context;
  error.textContent = 'Limit the prompt to 39 UTF-8 bytes.';
  prompt.setAttribute('aria-invalid', String(!error.hidden));
};
$('run-form').onsubmit = event => {
  event.preventDefault();
  prompt.oninput();
  if (!error.hidden) { prompt.focus(); return; }
  stop();
  result = run(prompt.value);
  select(0);
  if (!matchMedia('(prefers-reduced-motion: reduce)').matches) togglePlay();
};
const about = $('about');
$('about-open').onclick = () => about.showModal();
$('about-close').onclick = () => about.close();
prompt.oninput();
select(current);

function paintBlueprint() {
  const canvas = $('hero-art'), ctx = canvas.getContext('2d');
  const { width: w, height: h } = canvas.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = w * dpr;
  canvas.height = h * dpr;
  ctx.scale(dpr, dpr);
  const unit = Math.min(1, w / 850);
  ctx.translate(w * (w < 560 ? .80 : .74), h * .50);
  ctx.scale(unit, unit);
  const bloom = ctx.createRadialGradient(0, 0, 14, 0, 0, 235);
  bloom.addColorStop(0, '#7043a954');
  bloom.addColorStop(.65, '#3720502a');
  bloom.addColorStop(1, '#1a0d2400');
  ctx.fillStyle = bloom;
  ctx.fillRect(-250, -175, 500, 350);
  const path = (points, color, line = 1) => {
    ctx.beginPath();
    points.forEach(([x, y], i) => i ? ctx.lineTo(x, y) : ctx.moveTo(x, y));
    ctx.strokeStyle = color;
    ctx.lineWidth = line;
    ctx.stroke();
  };
  for (let i = 0; i < 94; i++) {
    const x = ((i * 127.193) % 557) - 278, y = ((i * 59.571) % 249) - 124;
    ctx.fillStyle = i % 13 === 0 ? '#d8bdff99' : '#865bbd45';
    const side = i % 13 === 0 ? 2 : 1.1;
    ctx.fillRect(x, y, side, side);
  }
  const xy = (x, y, z) => [x * 16 + y * 14, x * 5.4 - y * 7.8 + z];
  for (let i = -10; i <= 10; i++) {
    path([xy(-10, i, 91), xy(10, i, 91)], '#9c72ce24');
    path([xy(i, -10, 91), xy(i, 10, 91)], '#9c72ce24');
  }
  const levels = [60, 18, -24, -66];
  for (const [index, z] of levels.entries()) {
    const corners = [xy(-6, -4, z), xy(6, -4, z), xy(6, 4, z), xy(-6, 4, z)];
    ctx.beginPath();
    corners.forEach(([x, y], i) => i ? ctx.lineTo(x, y) : ctx.moveTo(x, y));
    ctx.closePath();
    const tint = ctx.createLinearGradient(-130, z + 40, 145, z - 40);
    tint.addColorStop(0, '#221631');
    tint.addColorStop(.58, '#432968');
    tint.addColorStop(1, '#7050a3');
    ctx.fillStyle = tint;
    ctx.fill();
    ctx.save();
    ctx.shadowColor = '#ad76fc';
    ctx.shadowBlur = index === 3 ? 13 : 6;
    path([...corners, corners[0]], index === 3 ? '#d1a8fe' : '#9064c5', 1.15);
    ctx.restore();
    path([corners[0], corners[1], corners[2]], '#b18bdd', .75);
    for (let i = -5; i <= 5; i++) path([xy(i, -4, z), xy(i, 4, z)], '#bf96f849', .58);
    for (let i = -3; i <= 3; i++) path([xy(-6, i, z), xy(6, i, z)], '#bf96f849', .58);
    for (let i = 0; i < 13; i++) {
      const [x, y] = xy((i * 7 % 11) - 5, ((i * 5 + index * 2) % 7) - 3, z);
      ctx.beginPath();
      ctx.arc(x, y, i % 3 === 0 ? 2.5 : 1.3, 0, Math.PI * 2);
      ctx.fillStyle = i % 3 === 0 ? '#edd5ff' : '#b996f3';
      ctx.fill();
    }
  }
  ctx.setLineDash([3, 4]);
  for (const [x, y] of [[-6,-4],[6,-4],[6,4],[-6,4]]) path([xy(x,y,-66), xy(x,y,65)], '#ae84e69b', .75);
  path([[-185,-88],[-141,-88],[-92,-67]], '#ac88da9a');
  path([[134,21],[169,30],[204,30]], '#ac88da9a');
  ctx.setLineDash([]);
  ctx.font = '10px IBM Plex Mono, monospace';
  ctx.fillStyle = '#c9a6eb';
  if (w > 620) {
    ctx.fillText('DECODER STACK', -272, -85);
    ctx.fillText('HIDDEN STATE', 166, 43);
    ctx.fillText('D = 64', -209, 89);
    path([[-208, 97],[-160, 97],[-139, 84]], '#ac88da65', .75);
  }
}
new ResizeObserver(paintBlueprint).observe($('hero-art'));
