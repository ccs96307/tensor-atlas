import { layers } from './gemma4.mjs';

function el(tag, cls, label) {
  const node = document.createElement(tag);
  node.className = cls;
  if (label !== undefined) node.textContent = label;
  return node;
}

function button(label, onClick, cls = '') {
  const node = el('button', cls, label);
  node.type = 'button';
  node.onclick = onClick;
  return node;
}

export function gemmaTree(tree, jump) {
  const go = (label, key) => {
    const node = button(label, () => jump(key));
    node.dataset.group = key;
    return node;
  };
  tree.append(go('Input · token IDs', 'input'));
  for (const [title, blocks] of [['01 – 15  /  Own KV', layers.slice(0,15)], ['16 – 35  /  Shared KV', layers.slice(15)]]) {
    const grid = el('div', 'e2-grid');
    for (const {number, kind, source} of blocks) {
      const tile = go(String(number), 'd' + number);
      tile.title = 'Layer ' + number + ' · ' + kind + (source ? ' · KV from ' + source : ' · own KV');
      tile.setAttribute('aria-label', tile.title);
      if (kind === 'Global') tile.classList.add('is-global');
      grid.append(tile);
    }
    tree.append(el('strong', 'e2-kicker', title), grid);
  }
  tree.append(el('small', 'e2-key', 'Mint · local     Violet · global'), go('Output · logits', 'output'));
}

export function gemmaDiagram(step, go, trace) {
  const frame = el('section', 'e2-path');
  const layer = layers[Number(step.group.slice(1)) - 1];
  const i = layer?.number ?? (step.group === 'output' ? 35 : 1);
  const {kind, source} = layers[i - 1];
  const prefix = 'd' + i + '-';
  const dependencies = new Set(step.formula.inputs.map(([,id]) => id));
  const node = (id, name, note, cls = '') => {
    const b = button(name, () => go(id), 'e2-node ' + cls);
    b.dataset.step = id;
    if (dependencies.has(id)) {
      b.classList.add('operand');
      b.title = 'Input to ' + step.label;
    }
    b.append(el('small', '', note));
    b.setAttribute('aria-pressed', String(id === step.id));
    return b;
  };
  const lane = (...nodes) => {
    const line = el('div', 'e2-lane');
    line.append(...nodes);
    frame.append(line);
  };
  const local = (key, name, note, cls) => node(prefix + key, name, note, cls);
  const caption = label => frame.append(el('p', 'e2-caption', label));
  const title = el('div', 'e2-h');
  title.append(el('strong', '', 'L' + i + ' / 35  ·  ' + kind), el('span', '', source ? 'KV ← L' + source : 'Own KV'));
  frame.append(title);
  const summary = el('div', 'e2-readout');
  summary.setAttribute('aria-live', 'polite');
  summary.append(el('b', '', step.label), el('code', '', step.formula.math));
  const sample = gemmaExample(step, trace);
  if (sample) summary.append(el('span', '', sample));
  if (dependencies.size) summary.append(el('small', '', 'Dashed border = direct input · solid white = selected'));
  frame.append(summary);
  caption('01   Same IDs → two tables · prepared once');
  lane(node('tokens', 'Token IDs', 'BOS + prompt'), node('raw', 'Token table', 'E[t] · 1,536', 'main'),
    node('embed', '× √1,536', 'X → L1', 'main'));
  lane(local('raw', 'PLE table', 'IDs → 35 × 256', 'side'), local('lookup', '× 16', 'Tₗ · 256', 'side'), local('context', 'X projection', 'X → Cₗ · 256', 'side'));
  lane(local('ple', '(Tₗ + Cₗ) / √2', '35 slots per token', 'side'), local('slice', '→  Slot ' + i, 'Pₗ · 256 ↓', 'side'));
  caption('02   Residual stream · ' + (source ? 'Q is new, K/V are shared' : 'new Q, K and V'));
  lane(node(i === 1 ? 'embed' : 'd' + (i - 1) + '-out', i === 1 ? 'X' : 'L' + (i-1) + ' out', '1,536', 'main'),
    local('q', 'Q', 'L' + i), local('k', 'K', source ? '← L' + source : 'own', 'kv'), local('v', 'V', source ? '← L' + source : 'own', 'kv'));
  if (i === 14 || i === 15) {
    const bank = el('div', 'e2-route');
    bank.append(el('span', '', i === 14 ? 'L14 → 16 local readers' : 'L15 → L20, 25, 30, 35'),
      node(i === 14 ? 'd16-k' : 'd20-k', 'Follow K → ' + (i === 14 ? 'L16' : 'L20'), 'first shared layer', 'kv'));
    frame.append(bank);
  }
  if (source) {
    const route = el('div', 'e2-route');
    route.append(el('span', '', 'Same tensor objects · cache off'), node('d' + source + '-k', 'View L' + source + ' K', 'producer', 'kv'),
      node('d' + source + '-v', 'View L' + source + ' V', 'producer', 'kv'));
    frame.append(route);
  }
  lane(local('attn', 'Softmax', '8 heads'), local('attention', '→ Attention + skip', '1,536', 'main'), local('ffn', '→ FFN + skip', 'h · 1,536', 'main'));
  caption('03   PLE injection · h also skips directly to +');
  lane(local('gate', 'Gate(h)', '1,536 → 256'), local('act', '→ GELU', 'a · 256'), local('product', '⊙ Slot ' + i, 'a × Pₗ · 256', 'side'));
  lane(local('project', 'Project', '256 → 1,536'), local('update', '→ RMSNorm', 'Δ · 1,536'), local('sum', '+ FFN skip', 'h + Δ', 'main'));
  lane(local('out', '× Layer scalar', 'L' + i + ' output', 'main'), i === 35 ? node('norm', 'Final norm', '1,536') :
    node('d' + (i + 1) + '-q', 'Next → L' + (i + 1), 'New query'));
  if (i === 35) lane(node('head', 'Vocabulary logits', '262,144'));
  if (layer) {
    const nav = el('nav', 'e2-nav');
    nav.setAttribute('aria-label', 'Compare the same operation across layers');
    const key = step.id.split('-')[1];
    for (const [offset,label] of [[-1,'← Previous layer'],[1,'Next layer →']]) {
      const control = button(label, () => go('d' + (i + offset) + '-' + key));
      control.disabled = !layers[i + offset - 1];
      nav.append(control);
    }
    frame.append(nav);
  }
  return frame;
}

export function gemmaExample(step, trace) {
  const [group, op] = step.id.split('-');
  const data = key => trace[group + '-' + key].rows.at(-1)[0].toPrecision(5);
  if (step.id === 'embed' || op === 'lookup') {
    const raw = trace[op ? group + '-raw' : 'raw'].rows.at(-1)[0];
    return 'Last token · channel 0: ' + raw.toPrecision(5) + (op ? ' × 16' : ' × ' + (raw ? (trace.embed.rows.at(-1)[0] / raw).toPrecision(6) : '√1536')) +
      ' ≈ ' + trace[step.id].rows.at(-1)[0].toPrecision(5);
  }
  const pair = { ple: ['lookup', '+', 'context'], product: ['act', '×', 'slice'], sum: ['ffn', '+', 'update'] }[op];
  if (pair) return 'Last token · channel 0: ' + (op === 'ple' ? '(' : '') + data(pair[0]) + ' ' + pair[1] + ' ' +
    data(pair[2]) + (op === 'ple' ? ') / √2' : '') + ' ≈ ' + data(op);
  if (op === 'out') {
    const scalar = trace[group + '-sum'].rows.at(-1)[0];
    if (scalar) return 'Last token · channel 0: ' + data('sum') + ' × ' +
      (trace[step.id].rows.at(-1)[0] / scalar).toPrecision(5) + ' ≈ ' + data('out');
  }
  const source = layers[Number(group.slice(1)) - 1]?.source;
  if (source && ['k','v'].includes(op)) return 'Last token · channel 0: L' + source + ' = L' + group.slice(1) + ' = ' + data(op);
  return null;
}
