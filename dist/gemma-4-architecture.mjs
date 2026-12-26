// Decoder configuration from the linked, revision-pinned Google checkpoints.
export const gemma4Variants = [
  {
    "id": "e2b",
    "name": "E2B",
    "checkpoint": "https://huggingface.co/google/gemma-4-E2B-it/blob/4adf15748de9e1a0097b6274cee9c15836c41c37/config.json",
    "layerPattern": "LLLLGLLLLGLLLLGLLLLGLLLLGLLLLGLLLLG",
    "window": 512,
    "context": 131072,
    "hidden": 1536,
    "ple": 256,
    "pleVocab": 262144,
    "kvShared": 20,
    "queryHeads": 8,
    "localKvHeads": 1,
    "globalKvHeads": 1,
    "globalTiedKv": false,
    "ffn": 6144,
    "doubleWide": true,
    "experts": 0,
    "routed": 0,
    "audio": true
  },
  {
    "id": "e4b",
    "name": "E4B",
    "checkpoint": "https://huggingface.co/google/gemma-4-E4B-it/blob/4ecc2ba63bcac23ba4a767fc87025b1450f84c9c/config.json",
    "layerPattern": "LLLLLGLLLLLGLLLLLGLLLLLGLLLLLGLLLLLGLLLLLG",
    "window": 512,
    "context": 131072,
    "hidden": 2560,
    "ple": 256,
    "pleVocab": 262144,
    "kvShared": 18,
    "queryHeads": 8,
    "localKvHeads": 2,
    "globalKvHeads": 2,
    "globalTiedKv": false,
    "ffn": 10240,
    "doubleWide": false,
    "experts": 0,
    "routed": 0,
    "audio": true
  },
  {
    "id": "12b",
    "name": "12B",
    "checkpoint": "https://huggingface.co/google/gemma-4-12B-it/blob/43c9d014b231474fa7212dbb48a762566c2b255d/config.json",
    "layerPattern": "LLLLLGLLLLLGLLLLLGLLLLLGLLLLLGLLLLLGLLLLLGLLLLLG",
    "window": 1024,
    "context": 262144,
    "hidden": 3840,
    "ple": 0,
    "pleVocab": 0,
    "kvShared": 0,
    "queryHeads": 16,
    "localKvHeads": 8,
    "globalKvHeads": 1,
    "globalTiedKv": true,
    "ffn": 15360,
    "doubleWide": false,
    "experts": 0,
    "routed": 0,
    "audio": true
  },
  {
    "id": "26b-a4b",
    "name": "26B A4B",
    "checkpoint": "https://huggingface.co/google/gemma-4-26B-A4B-it/blob/4d7ae4984b7db7de8f8457170b3f1a419ee76d52/config.json",
    "layerPattern": "LLLLLGLLLLLGLLLLLGLLLLLGLLLLLG",
    "window": 1024,
    "context": 262144,
    "hidden": 2816,
    "ple": 0,
    "pleVocab": 0,
    "kvShared": 0,
    "queryHeads": 16,
    "localKvHeads": 8,
    "globalKvHeads": 2,
    "globalTiedKv": true,
    "ffn": 2112,
    "doubleWide": false,
    "experts": 128,
    "routed": 8,
    "audio": false
  },
  {
    "id": "31b",
    "name": "31B",
    "checkpoint": "https://huggingface.co/google/gemma-4-31B-it/blob/842da3794eaa0b77d5f08bae87a17459d91ff475/config.json",
    "layerPattern": "LLLLLGLLLLLGLLLLLGLLLLLGLLLLLGLLLLLGLLLLLGLLLLLGLLLLLGLLLLLG",
    "window": 1024,
    "context": 262144,
    "hidden": 5376,
    "ple": 0,
    "pleVocab": 0,
    "kvShared": 0,
    "queryHeads": 32,
    "localKvHeads": 16,
    "globalKvHeads": 4,
    "globalTiedKv": true,
    "ffn": 21504,
    "doubleWide": false,
    "experts": 0,
    "routed": 0,
    "audio": false
  }
];

export const gemma4Source =
  'https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/gemma4/modeling_gemma4.py';

export function decoderLayers(variant) {
  const firstReuse = variant.layerPattern.length - variant.kvShared;
  const producingLayers = variant.layerPattern.slice(0, firstReuse);
  return [...variant.layerPattern].map((kind, index) => {
    // Shared layers read the last earlier producer with the same attention type.
    const source = index >= firstReuse ? producingLayers.lastIndexOf(kind) + 1 : null;
    return {
      number: index + 1,
      kind: kind === 'G' ? 'Global' : 'Local',
      source,
      ffn: variant.ffn * (source && variant.doubleWide ? 2 : 1),
      tiedKv: kind === 'G' && variant.globalTiedKv,
    };
  });
}

function element(tag, className, value) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (value) node.textContent = value;
  return node;
}

const format = n => n.toLocaleString('en-US');

function link(label, href) {
  const anchor = element('a', '', label);
  anchor.href = href;
  return anchor;
}

function metrics(variant) {
  const layers = decoderLayers(variant);
  const global = layers.filter(layer => layer.kind === 'Global').length;
  return [
    ['Decoder layers', layers.length + ' · ' + (layers.length - global) + ' local / ' + global + ' global'],
    ['Context / local window', format(variant.context) + ' / ' + format(variant.window) + ' tokens'],
    ['Hidden / PLE width', format(variant.hidden) + ' / ' + (variant.ple || 'No PLE')],
    ['K/V heads · local / global', variant.localKvHeads + ' / ' + variant.globalKvHeads + ' (' + variant.queryHeads + ' Q)'],
    ['Cross-layer KV reuse', variant.kvShared ? variant.kvShared + ' layers' : 'Own KV per layer'],
    ['Global K/V projection', variant.globalTiedKv ? 'One shared projection' : 'Separate K and V'],
    ['FFN', variant.experts ? variant.routed + ' of ' + variant.experts + ' routed + dense FFN' : 'Dense · ' + format(variant.ffn) +
      (variant.doubleWide ? ' → ' + format(variant.ffn * 2) : '')],
    ['Input modalities', 'Text, image, video' + (variant.audio ? ', audio' : '')],
  ];
}

function layerDetails(variant, layer) {
  const title = element('h4', '', 'Layer ' + layer.number + ' · ' + layer.kind + ' attention');
  const summary = element('p', '', layer.kind === 'Local' ? 'Sliding window of ' + format(variant.window) + ' tokens.' :
    'Full-context attention.');
  const kv = element('p', '', layer.source ? 'Reads K and V from layer ' + layer.source + ' of the same attention type. Q is calculated here.' :
    layer.tiedKv ? 'This layer projects K and V together, then applies their respective normalization and rotation.' :
      'This layer calculates its own K and V with separate projections.');
  const ffn = element('p', '', 'Dense FFN intermediate width: ' + format(layer.ffn) +
    (variant.experts ? ', alongside ' + variant.routed + ' selected routed experts.' : '.'));
  return [title, summary, kv, ffn];
}

function embeddingNode(title, expression, description) {
  const node = element('div', 'gemma-embedding-node');
  node.append(element('strong', '', title), element('code', '', expression));
  if (description) node.append(element('p', '', description));
  return node;
}

function embeddingPath(variant) {
  const path = element('section', 'gemma-embedding');
  const layers = variant.layerPattern.length;
  const width = format(variant.hidden);
  path.append(element('h4', '', 'Embedding paths · text input'),
    element('div', 'gemma-embedding-input', 'Token IDs · [B, T]'));

  const lanes = element('div', 'gemma-embedding-lanes' + (variant.ple ? ' has-ple' : ''));
  const main = element('div', 'gemma-embedding-lane gemma-embedding-main');
  main.append(embeddingNode('Token Embedding Layer', 'embed_tokens → x₀ [B, T, ' + width + ']',
    'One lookup at model entry. x₀ starts the decoder’s hidden stream.'));
  lanes.append(main);
  if (variant.ple) {
    const auxiliary = element('div', 'gemma-embedding-lane gemma-embedding-aux');
    auxiliary.append(embeddingNode('Per-Layer Embeddings (PLE)', 'embed_tokens_per_layer → [B, T, ' + layers + ', ' + variant.ple + ']',
      'A separate token-ID lookup, combined with the projected x₀ and scaled by 1/√2.'));
    lanes.append(auxiliary);
  }
  path.append(lanes);
  if (variant.ple) path.append(element('div', 'gemma-embedding-transfer', 'Main x₀ → PLE projection + RMSNorm'));

  const decoder = element('div', 'gemma-embedding-decoder');
  decoder.append(element('h5', '', 'Decoder stack · ' + layers + ' blocks'));
  const inputs = element('div', 'gemma-embedding-ports' + (variant.ple ? ' has-ple' : ''));
  inputs.append(embeddingNode('Main stream → block entry', 'First block: x₀ · later blocks: hₗ₋₁',
    'Runs through attention and the feed-forward network.'));
  if (variant.ple) {
    inputs.append(embeddingNode('PLE → after the FFN', 'Slice pₗ [B, T, ' + variant.ple + '] → gate → Δhₗ',
      'Each block takes its own slice, gates it with the current hidden state, then projects back to ' + width + ' dimensions and adds it to the residual.'));
  }
  decoder.append(inputs);
  const exit = element('p', 'gemma-embedding-exit', 'Final RMSNorm → LM Head → vocabulary logits');
  path.append(decoder, exit);
  return path;
}

function dataPath(variant, layer) {
  const path = element('div', 'gemma-path');
  const stream = element('div', 'gemma-track');
  stream.append(element('h4', '', 'Decoder stream'),
    element('div', 'gemma-path-node', 'Previous layer → attention → FFN'),
    element('div', 'gemma-path-node', 'Residual stream h · [B, T, ' + format(variant.hidden) + ']'));
  path.append(stream);
  if (!variant.ple) {
    const output = element('div', 'gemma-merge');
    output.append(element('strong', '', 'Layer output'), element('code', '', 'out = sₗ · h'));
    path.append(output);
    return path;
  }

  const ple = element('div', 'gemma-track gemma-ple-track');
  ple.append(element('h4', '', 'Per-Layer Embeddings'),
    element('div', 'gemma-path-node', 'Token ID lookup + projection of input embeddings'),
    element('div', 'gemma-path-node', 'Select layer ' + layer.number + ' · [B, T, ' + variant.ple + ']'));
  path.append(ple);
  const merge = element('div', 'gemma-merge');
  merge.append(element('strong', '', 'Gate, project and add to h'),
    element('code', '', 'pₗ = (lookupₗ + RMSNorm(Wctx,ₗ · x₀ / √d)) / √2'),
    element('code', '', 'Δh = RMSNorm(Wout,ₗ · (GELUₜₐₙₕ(Wgate,ₗ · h) ⊙ pₗ))'),
    element('code', '', 'out = sₗ · (h + Δh)'),
    element('p', '', 'The token lookup is scaled by √' + variant.ple + '. The packed PLE input [B, T, ' +
      variant.layerPattern.length + ', ' + variant.ple + '] supplies one slice per layer. x₀ is the model input embedding, d is the hidden width, and sₗ is the layer scalar.'));
  path.append(merge);
  return path;
}

function renderVariant(container, variant) {
  const layers = decoderLayers(variant);
  const facts = element('dl', 'gemma-facts');
  for (const [key, value] of metrics(variant)) {
    const row = element('div');
    row.append(element('dt', '', key), element('dd', '', value));
    facts.append(row);
  }
  const picker = element('label', 'gemma-picker');
  const select = element('select');
  picker.append(element('span', '', 'Inspect layer'), select);
  const strip = element('div', 'gemma-strip');
  const detail = element('div', 'gemma-layer-detail');
  detail.setAttribute('aria-live', 'polite');
  const flow = element('div');
  const tileNodes = [];
  for (const layer of layers) {
    const option = element('option', '', layer.number + ' · ' + layer.kind);
    option.value = String(layer.number);
    select.append(option);
    const tile = element('button', 'gemma-tile ' + layer.kind.toLowerCase() + (layer.source ? ' reuse' : ''), String(layer.number));
    tile.type = 'button';
    tile.tabIndex = -1;
    const description = 'Layer ' + layer.number + ' · ' + layer.kind + (layer.source ? ' · KV from ' + layer.source : '');
    tile.title = description;
    tile.setAttribute('aria-label', description);
    tile.addEventListener('click', () => {
      select.value = String(layer.number);
      renderLayer();
    });
    strip.append(tile);
    tileNodes.push(tile);
  }
  function renderLayer() {
    const selected = layers[Number(select.value) - 1];
    for (const [i, tile] of tileNodes.entries()) {
      tile.setAttribute('aria-pressed', String(i + 1 === selected.number));
      tile.classList.toggle('kv-source', selected.source === i + 1);
    }
    detail.replaceChildren(...layerDetails(variant, selected));
    const recorded = variant.id === 'e2b';
    detail.append(element('strong', 'gemma-coverage', recorded ? 'PyTorch replay · E2B IT · text only' : 'Static architecture · no recorded tensors'));
    if (recorded) {
      const replay = id => '?model=gemma4&example=gemma4-pytorch&step=' + id + '#explorer';
      detail.append(link('Token embedding ↗', replay('embed')), link('L' + selected.number + ' · PLE ↗', replay('d' + selected.number + '-ple')),
        link('L' + selected.number + ' · KV ↗', replay('d' + selected.number + '-k')));
    }
    flow.replaceChildren(dataPath(variant, selected));
  }
  select.value = String(layers.find(layer => layer.source)?.number ?? 1);
  select.addEventListener('change', renderLayer);
  const inspection = element('div', 'gemma-inspection');
  inspection.append(picker, strip, detail, flow, link('Checkpoint config', variant.checkpoint));
  container.replaceChildren(embeddingPath(variant), facts, inspection);
  renderLayer();
}

export function mountGemma4Architecture() {
  const overview = document.getElementById('architecture-overview');
  const choices = [...overview.querySelectorAll('.gemma-variant-select')];
  const requested = (new URL(location.href).searchParams.get('compare') ?? '').split(',');
  choices.forEach((select, index) => {
    for (const variant of gemma4Variants) {
      const option = element('option', '', 'Gemma 4 ' + variant.name);
      option.value = variant.id;
      select.append(option);
    }
    const defaultVariant = index === 0 ? 'e2b' : '26b-a4b';
    select.value = gemma4Variants.some(variant => variant.id === requested[index]) ? requested[index] : defaultVariant;

    function render() {
      const variant = gemma4Variants.find(item => item.id === select.value);
      renderVariant(select.closest('.gemma-comparison').querySelector('.gemma-variant'), variant);
    }

    select.addEventListener('change', () => {
      render();
      const url = new URL(location.href);
      url.searchParams.set('compare', choices.map(choice => choice.value).join(','));
      url.hash = overview.id;
      history.replaceState(null, '', url);
    });
    render();
  });
  overview.querySelector('.gemma-source').href = gemma4Source;
  function openFromHash() {
    if (location.hash === '#' + overview.id) {
      overview.open = true;
      overview.scrollIntoView({ block: 'start' });
    }
  }
  window.addEventListener('hashchange', openFromHash);
  openFromHash();
}
