import { gemmaTree, gemmaDiagram } from './gemma4-view.mjs';
import { architectureSummary, operationMath, operationExample } from './flow-math.mjs';
import { qwen3vlVideoExample, rasterPatch, timestampLabel } from './qwen3-vl.mjs';
import { gemma3Sources } from './gemma3.mjs';
import { kimiCacheExample, kimiSources, kimiVideoCacheExample, kimiVideoExample } from './kimi-k25.mjs';
import { mountArchitectureIndex } from './architecture-index.mjs';
import { mountGemma4Architecture } from './gemma-4-architecture.mjs';
import { models } from './models.mjs';
import { modelTopology } from './model-map.mjs';
import { browserRuntime, maxTraceBytes, pytorchAdapters, restoreSnapshot, traceSnapshot } from './trace.mjs';
import { displayToken } from './transformer.mjs';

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
function initialModel() {
  const id = new URL(location.href).searchParams.get('model');
  const alias = { qwen: 'qwen3', kimi: 'kimi_k2', 'glm-4': 'glm', 'kimi-k2.5': 'kimi_k25' };
  return models.find(entry => entry.id === (Object.hasOwn(alias, id) ? alias[id] : id)) ?? models[0];
}
let model = initialModel(), result, runInputs, importedSnapshot, current = 0, variant = 0, timer = null, renderedRound = null, windowQuery = null, windowPair = null;
let bundledExample = null, replayStarted = false;
let explanations, consumers;
const timeline = $('timeline'), tree = $('tree'), catalog = $('model-catalog');
const prompt = $('prompt'), prefix = $('prefix'), error = $('prompt-error');
const textEncoder = new TextEncoder();
const selectedStep = () => model.steps[current];
const activeRound = () => selectedStep().round ?? 0;
const roundSteps = () => result.rounds ? model.steps.filter(step => step.round === activeRound()) : model.steps;
const visibleGroups = () => model.groups.filter(group => roundSteps().some(step => step.group === group.key));
const selectedGroup = () => model.groups.find(group => group.key === selectedStep().group);
const isLayer = group => typeof group.index === 'number';
const map = $('model-map');
const isMediaToken = id => model.config.multimodal && id === model.config.mediaToken;
const shownToken = id => model.id === 'gemma4' ? (runInputs.tokenLabels[result.ids.indexOf(id)] ?? '#' + id) : isMediaToken(id) ? '⟨' + model.config.media.toUpperCase() + '⟩' :
  model.config.tokenLabels?.[id] ?? displayToken(id);
const activeAdapter = () => pytorchAdapters[model.id];
const isPyTorch = () => Boolean(importedSnapshot && activeAdapter()?.kind === importedSnapshot.runtime.kind);
function track(event, entry, example = null) {
  window.gtag?.('event', event, { model_type: entry.id, ...(example && { trace_example: example }) });
}
function exampleKey() {
  const video = model.config.media === 'video';
  if (model.config.cacheReplay) return video ? kimiVideoCacheExample : kimiCacheExample;
  return video ? model.config.videoExample ?? kimiVideoExample : activeAdapter().example;
}
const isExample = () => isPyTorch() && new URL(location.href).searchParams.get('example') === exampleKey();

for (const entry of models) {
  const link = create('a', 'model-link');
  link.href = '?model=' + entry.id + (entry.captureOnly ? '&example=' + pytorchAdapters[entry.id].example + '#explorer' : '');
  link.dataset.model = entry.id;
  link.style.setProperty('--model-hue', entry.hue);
  link.append(create('span', 'model-family', entry.family), create('strong', 'model-name', entry.title),
    create('span', 'model-feature', entry.feature));
  link.addEventListener('click', event => {
    if (entry.captureOnly || event.button || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    if (model === entry) return;
    history.pushState(null, '', link.href);
    loadModel(entry);
    track('model_view', entry);
  });
  catalog.append(link);
}
addEventListener('popstate', loadLocation);

function drawTree() {
  tree.replaceChildren();
  tree.classList.toggle('e2-tree', model.id === 'gemma4');
  if (model.id === 'gemma4') return gemmaTree(tree, jumpToGroup);
  for (const group of visibleGroups()) {
    if (group.section) tree.append(create('div', 'tree-label', group.section));
    const button = create('button');
    button.type = 'button';
    button.dataset.group = String(group.key);
    const glyph = create('span', 'tree-icon');
    glyph.innerHTML = icon(group.icon);
    button.append(glyph, create('span', '', group.label), create('span', 'tree-index', isLayer(group) ? pad(group.index) : group.index));
    button.onclick = () => jumpToGroup(group.key);
    tree.append(button);
  }
}

function jumpToGroup(key) {
  stop();
  const steps = roundSteps().filter(item => item.group === key);
  const target = model.id === 'gemma4' ? steps.find(item => item.id === key + '-' + selectedStep().id.split('-')[1]) ??
    steps.find(item => item.id.endsWith('-ple')) : result.rounds ? steps.find(item => item.cacheAction === (activeRound() ? 'read' : 'write')) :
    model.config.slidingWindow ? steps.find(item => result.trace[item.id].layout === 'mask') :
      model.config.imageClassifier ? steps.find(item => result.trace[item.id].attention || item.id === 'classification') :
      steps.find(item => item.tone === 'attention');
  select(model.steps.indexOf(target ?? steps[0]));
  setFlowView('operations');
}

function loadModel(entry, imported = null) {
  stop();
  bundledExample = null;
  replayStarted = false;
  model = entry;
  explanations = new Map();
  consumers = new Map();
  for (const step of model.steps) {
    const math = operationMath(model, step);
    if (!math) continue;
    explanations.set(step.id, math);
    for (const [, source] of math.inputs) {
      if (!source) continue;
      if (!consumers.has(source)) consumers.set(source, []);
      consumers.get(source).push(step);
    }
  }
  windowPair = null;
  const { config } = model;
  $('model-title').textContent = model.title + '.';
  $('model-family').textContent = model.family.toUpperCase();
  $('model-description').textContent = model.description;
  document.title = model.title + ' · Tensor Atlas';
  const reference = document.querySelector('.repo');
  reference.href = model.reference;
  reference.setAttribute('aria-label', model.title + ' architecture reference');
  $('runtime-name').textContent = 'Mini ' + model.title;
  const exampleModel = activeAdapter() ? model.id : 'llama';
  $('pytorch-example').href = '?model=' + exampleModel + '&example=' + (activeAdapter() ? exampleKey() : pytorchAdapters.llama.example) + '#explorer';
  $('model-specs').replaceChildren(...[
    [config.encoderLayers, config.multimodal ? 'Vision blocks' : 'Encoder layers'],
    [config.decoderLayers, 'Decoder layers'],
    [config.heads, 'Query heads'],
    [config.kvHeads !== config.heads ? config.kvHeads : 0, 'KV heads'],
    [config.experts, 'Experts'],
    [imported?.restored.inputs.slidingWindow, 'Window tokens'],
  ].filter(([value]) => value).map(([value, label]) => {
    const chip = create('span');
    chip.append(create('b', '', pad(value)), document.createTextNode(label));
    return chip;
  }));
  catalog.querySelectorAll('.model-link').forEach(link => {
    if (link.dataset.model === model.id) link.setAttribute('aria-current', 'page');
    else link.removeAttribute('aria-current');
  });
  $('image-run-input').hidden = !config.imageClassifier;
  $('prompt-wrap').hidden = Boolean(config.imageClassifier);
  $('prefix-wrap').hidden = !config.seq2seq;
  $('prompt-label').textContent = config.seq2seq ? 'SOURCE TEXT' : 'INPUT TEXT';
  const invalid = validateInputs();
  if (imported) {
    const { restored, snapshot } = imported;
    result = { ids: restored.ids, trace: restored.trace, top: restored.top, rounds: restored.rounds };
    runInputs = restored.inputs;
    importedSnapshot = snapshot;
    $('trace-error').hidden = true;
    $('runtime-name').textContent = isPyTorch() ? 'Captured ' + model.title + ' trace' : 'Imported ' + model.title + ' trace';
  } else if (invalid) {
    runForward('Hello, world!', 'Hi');
    error.textContent += ' The explorer is showing the sample trace.';
  } else runForward(prompt.value, prefix.value);
  updateRuntimeControls();
  timeline.max = String(model.steps.length - 1);
  renderedRound = null;
  drawGenerationNav();
  const params = new URL(location.href).searchParams;
  const requestedQuery = params.get('query');
  const query = requestedQuery === null ? NaN : Number(requestedQuery);
  if (config.slidingWindow) {
    const exampleQuery = Math.max(runInputs.slidingWindow, Math.floor(result.ids.length / 2));
    windowQuery = Number.isInteger(query) && query >= 0 && query < result.ids.length ?
      query : Math.min(result.ids.length - 1, exampleQuery);
  }
  const linkedStep = model.steps.findIndex(item => item.id === params.get('step'));
  const defaultStep = model.steps.findIndex(item => item.id === model.defaultStep);
  const initialStep = isPyTorch() && !model.captureOnly ? 0 : defaultStep;
  const linkedVariant = params.get('tensor');
  select(linkedStep < 0 ? initialStep : linkedStep, linkedVariant);
  setFlowView(linkedStep < 0 && (!isPyTorch() || config.multimodal) ? 'map' : 'operations');
  paintBlueprint();
}


function runForward(source, decoderPrefix) {
  importedSnapshot = null;
  $('trace-error').hidden = true;
  $('runtime-name').textContent = 'Mini ' + model.title;
  result = model.run(source, decoderPrefix);
  renderedRound = null;
  $('diagram').removeAttribute('data-group');
  runInputs = model.config.seq2seq ? { source, decoderPrefix } : { source };
  updateRuntimeControls();
}

function updateRuntimeControls() {
  const captured = isPyTorch();
  $('captured-run').hidden = !captured;
  $('browser-demo').hidden = model.captureOnly;
  const examples = $('multimodal-examples');
  examples.hidden = !(captured && model.config.multimodal && activeAdapter().extraExamples);
  examples.replaceChildren();
  if (!examples.hidden) {
    const choices = model.id === 'qwen3_vl' ? [[activeAdapter().example, 'Image + text'], [qwen3vlVideoExample, 'Video + text']] :
      [[activeAdapter().example, 'Image + text'], [kimiVideoExample, 'Video + text'],
        [kimiCacheExample, 'Image KV cache'], [kimiVideoCacheExample, 'Video KV cache']];
    for (const [key, label] of choices) {
      const link = create('a', '', label);
      link.href = '?model=' + model.id + '&example=' + key + '#explorer';
      if (key === exampleKey()) link.setAttribute('aria-current', 'true');
      examples.append(link);
    }
  }
  prompt.readOnly = captured;
  prefix.readOnly = captured;
  $('run-label').textContent = captured ? 'Replay PyTorch trace' : 'Run forward pass';
  $('runtime-detail').textContent = model.id === 'gemma4' ? 'PyTorch · Pretrained E2B IT' : captured ? 'PyTorch · Recorded · Random weights' : 'Browser runtime · Random weights';
  if (captured) {
    const runtime = importedSnapshot.runtime;
    $('capture-details').textContent = [
      'Transformers ' + runtime.transformersVersion,
      'PyTorch ' + runtime.torchVersion,
      'CPU · eager attention',
      runtime.weights === 'pretrained' ? runtime.checkpoint : 'random weights (seed ' + runtime.seed + ')',
      runtime.weights === 'pretrained' ? 'Gemma tokenizer · FP32 · text only' : model.config.imageClassifier ? 'RGB image' : 'UTF-8 bytes',
      ...(result.rounds ? ['DynamicCache · greedy decode'] : []),
    ].join(' · ');
  }
}

$('browser-demo').onclick = () => {
  const url = new URL(location.href);
  url.searchParams.delete('example');
  url.searchParams.delete('step');
  url.searchParams.delete('tensor');
  history.replaceState(null, '', url);
  loadModel(model);
};

function setFlowView(view) {
  const showingMap = view === 'map';
  map.hidden = !showingMap;
  $('diagram').hidden = showingMap;
  $('view-map').setAttribute('aria-pressed', String(showingMap));
  $('view-ops').setAttribute('aria-pressed', String(!showingMap));
  updateFlowLabel();
}

function updateFlowLabel() {
  $('block-label').textContent = map.hidden ? selectedGroup().label.toUpperCase() : model.family.toUpperCase();
}

function drawModelMap() {
  if (model.id === 'gemma4') return map.replaceChildren(gemmaDiagram(selectedStep(), inspectGemma, result.trace));
  const topology = modelTopology(model, activeRound());
  map.replaceChildren();
  const summary = architectureSummary(model);
  if (summary) {
    const guide = create('section', 'map-explanation');
    guide.append(create('h3', '', 'How ' + model.title + ' works'), create('p', '', summary));
    map.append(guide);
  }
  map.append(create('p', 'map-guide', 'Choose a stage to inspect how its tensors are produced and used.'));
  const paths = create('div', 'map-paths');
  paths.classList.toggle('paired', Boolean(topology.connection));
  paths.classList.toggle('multimodal-paths', Boolean(model.config.multimodal && !activeRound()));
  for (const lane of topology.lanes) {
    const path = create('section', 'map-path');
    if (model.config.multimodal && lane.keys[0] === 'fusion') path.classList.add('map-fused');
    path.append(create('h3', 'map-heading', lane.label));
    const nodes = create('div', 'map-nodes');
    lane.keys.forEach((key, index) => {
      const group = model.groups.find(item => item.key === key);
      if (index) nodes.append(create('span', 'connector'));
      const button = create('button', 'map-node');
      button.type = 'button';
      button.dataset.mapGroup = key;
      button.classList.toggle('map-memory', key === 'memory');
      const symbol = create('span', 'glyph');
      symbol.innerHTML = icon(group.icon);
      const body = create('span', 'map-node-body');
      body.append(create('span', '', group.label));
      const stageSteps = roundSteps().filter(item => item.group === key);
      const final = stageSteps.findLast(item => !item.id.endsWith('-deepstack'));
      if (final && result.trace[final.id]) {
        body.append(create('small', 'map-shape', final.label + ' · ' + tensorShape(result.trace[final.id])));
      }
      button.append(symbol, body);
      button.onclick = () => {
        jumpToGroup(key);
        $('view-ops').focus();
      };
      nodes.append(button);
    });
    path.append(nodes);
    paths.append(path);
  }
  map.append(paths);
  if (model.deepstackLinks) {
    const branches = create('section', 'deepstack-map');
    branches.append(create('h3', 'map-heading', 'DeepStack residual additions'));
    for (const { vision, decoder, step } of model.deepstackLinks) {
      const connector = create('button', 'map-cross');
      connector.type = 'button';
      const source = create('span', 'map-node-body');
      source.append(create('span', '', 'Vision block ' + vision));
      const addend = result.trace['v' + vision + '-deepstack'];
      if (addend) source.append(create('small', 'map-shape', 'Visual addend · ' + tensorShape(addend)));
      connector.append(source, create('span', 'map-cross-wire', '+'),
        create('span', '', 'Visual rows after decoder ' + decoder));
      connector.onclick = () => {
        stop();
        selectStepById(step);
        setFlowView('operations');
        $('view-ops').focus();
      };
      branches.append(connector);
    }
    map.append(branches);
  }
  if (topology.connection) {
    const connector = create('button', 'map-cross');
    connector.type = 'button';
    connector.append(create('span', '', 'Encoder memory'), create('span', 'map-cross-wire', 'K / V'),
      create('span', '', 'All decoder layers'));
    connector.setAttribute('aria-label', 'Inspect the first decoder cross-attention from encoder memory');
    connector.onclick = () => {
      stop();
      select(model.steps.findIndex(step => step.id === topology.connection.steps[0]));
      setFlowView('operations');
      $('view-ops').focus();
    };
    map.append(connector);
  }
}

function updateMap() {
  const active = String(selectedStep().group);
  map.querySelectorAll('[data-map-group]').forEach(button => {
    const key = button.dataset.mapGroup;
    const last = model.steps.indexOf(roundSteps().findLast(step => String(step.group) === key));
    if (key === active) button.setAttribute('aria-current', 'step');
    else button.removeAttribute('aria-current');
    button.classList.toggle('complete', last < current);
  });
}

$('view-map').onclick = () => setFlowView('map');
$('view-ops').onclick = () => setFlowView('operations');


function inspectGemma(id) {
  stop();
  selectStepById(id);
  setFlowView('operations');
}

function drawFlow() {
  const currentStep = selectedStep();
  const group = selectedGroup();
  const diagram = $('diagram');
  const retain = document.activeElement?.dataset?.step;
  updateFlowLabel();
  if (model.id === 'gemma4') {
    diagram.removeAttribute('data-group');
    const path = gemmaDiagram(currentStep, inspectGemma, result.trace);
    const detail = create('section', 'operation-detail');
    diagram.replaceChildren(path, detail);
    drawOperationDetail(detail, currentStep);
    map.replaceChildren(gemmaDiagram(currentStep, inspectGemma, result.trace));
    tree.querySelectorAll('[data-group]').forEach(b => {
      const active = b.dataset.group === group.key;
      b.classList.toggle('e2-origin', currentStep.formula.inputs.some(([,id]) =>
        id && id.split('-')[0] === b.dataset.group && /-(k|v)$/.test(id) && !active));
      b.classList.toggle('active', active);
      b.setAttribute('aria-pressed', String(active));
    });
    if (retain) diagram.querySelector('[data-step="' + retain + '"]')?.focus({preventScroll: true});
    return;
  }
  if (diagram.dataset.group !== String(group.key)) {
    diagram.replaceChildren();
    diagram.dataset.group = String(group.key);
    const detail = create('section', 'operation-detail');
    detail.setAttribute('aria-labelledby', 'operation-title');
    diagram.append(detail);
    const column = create('ol', 'flow-group');
    column.setAttribute('aria-label', group.label + ' operations in replay order');
    const visible = roundSteps().filter(item => item.group === group.key);
    for (const [i, item] of visible.entries()) {
      const row = create('li', 'operation-row');
      const math = explanations.get(item.id);
      if (i) {
        const previous = visible[i - 1];
        const input = math?.inputs.find(([, id]) => id === previous.id);
        const edge = create('div', 'operation-edge' + (input ? ' tensor-edge' : ''));
        edge.append(create('span', 'connector'), create('span', '', input ?
          input[0] + ' · ' + tensorShape(result.trace[previous.id]) : 'Next in replay'));
        row.append(edge);
      }
      const button = create('button', 'flow-node ' + item.tone);
      button.type = 'button';
      button.dataset.step = item.id;
      const glyph = create('span', 'glyph', item.glyph);
      glyph.setAttribute('aria-hidden', 'true');
      const title = create('span', 'operation-node-title');
      title.append(create('span', '', item.label),
        create('small', '', (math?.output ?? item.badge) + ' · ' + tensorShape(result.trace[item.id])));
      button.append(glyph, title);
      button.onclick = () => { stop(); select(model.steps.indexOf(item)); };
      row.append(button);
      column.append(row);
    }
    diagram.append(column);
  }
  drawOperationDetail(diagram.querySelector('.operation-detail'), currentStep);
  diagram.querySelectorAll('[data-step]').forEach(button => {
    const active = button.dataset.step === currentStep.id;
    button.classList.toggle('active', active);
    button.setAttribute('aria-pressed', String(active));
    if (button.dataset.step === retain && document.activeElement === document.body) button.focus();
  });
  tree.querySelectorAll('[data-group]').forEach(button => {
    const active = button.dataset.group === String(group.key);
    button.classList.toggle('active', active);
    button.setAttribute('aria-pressed', String(active));
  });
}
function tensorShape(tensor) {
  return '[' + tensor.dims.join(' × ') + ']';
}

function operationLink(label, id, note) {
  const button = create('button', 'operation-source');
  button.type = 'button';
  button.append(create('span', '', label), create('small', '', note));
  button.onclick = () => {
    stop();
    selectStepById(id);
    const heading = $('operation-title');
    heading.focus({ preventScroll: true });
    heading.scrollIntoView({ block: 'nearest' });
  };
  return button;
}

function drawOperationDetail(panel, step) {
  const tensor = result.trace[step.id];
  const math = explanations.get(step.id);
  const detail = create('div', 'operation-heading');
  const title = create('h3', '', step.label);
  title.id = 'operation-title';
  title.tabIndex = -1;
  if (document.activeElement === panel.querySelector('#operation-title')) title.dataset.retainFocus = 'true';
  detail.append(create('span', 'micro', 'STEP ' + pad(current + 1) + ' / ' + pad(model.steps.length)), title);
  panel.replaceChildren(detail, create('p', 'operation-copy', step.copy));

  if (math) {
    panel.append(create('code', 'operation-formula', math.math));
    if (math.note) panel.append(create('p', 'operation-note', math.note));
    const example = operationExample(model, step, result.trace);
    if (example) {
      const sample = create('p', 'operation-example');
      sample.append(create('strong', '', 'From this trace'), document.createTextNode(example));
      panel.append(sample);
    }
  } else {
    panel.append(create('p', 'operation-note', 'Recorded output. Formula and input annotations pending.'));
  }
  if (math?.inputs.length) {
    const inputs = create('ul', 'operation-inputs');
    for (const [label, id] of math.inputs) {
      const row = create('li');
      const source = id && result.trace[id];
      if (source) {
        row.append(operationLink(label, id, tensorShape(source)));
      } else {
        row.append(create('span', 'operation-parameter', label));
      }
      inputs.append(row);
    }
    panel.append(create('h4', '', 'Inputs'), inputs);
  }
  if (model.id === 'gemma4' && /^d(14|15)-[kv]$/.test(step.id)) {
    const source = step.id.split('-')[0];
    const readers = consumers.get(step.id).filter(s => !s.id.startsWith(source + '-'));
    const nav = create('div', 'e2-readers');
    nav.append(create('span', 'micro', 'SHARED WITH ' + readers.length + ' LAYERS'));
    for (const reader of readers) {
      const b = create('button', '', 'L' + reader.group.slice(1));
      b.type = 'button';
      b.onclick = () => inspectGemma(reader.id);
      nav.append(b);
    }
    panel.append(nav);
  }
  const output = create('div', 'operation-output');
  output.append(create('span', 'micro', 'OUTPUT'),
    create('span', '', math?.output ?? step.label), create('code', '', tensorShape(tensor)));
  if (tensor.capture?.kind === 'derived') output.append(create('span', 'micro', 'DERIVED VIEW'));
  panel.append(output);
  const next = consumers.get(step.id);
  if (next?.length && !(model.id === 'gemma4' && /^d(14|15)-[kv]$/.test(step.id))) {
    const links = create('ul', 'operation-inputs');
    for (const consumer of (model.id === 'gemma4' ? next.slice(0, 4) : next)) {
      const row = create('li');
      const group = model.groups.find(item => item.key === consumer.group);
      const location = consumer.round ? 'Decode ' + consumer.round + ' · ' + group.label : group.label;
      row.append(operationLink(consumer.label, consumer.id, location));
      links.append(row);
    }
    panel.append(create('h4', '', 'Used by'), links);
    if (model.id === 'gemma4' && next.length > 4) {
      const more = create('details');
      more.append(create('summary', '', 'Show ' + (next.length - 4) + ' more consumers'));
      for (const item of next.slice(4)) more.append(operationLink(item.label, item.id, item.group));
      panel.append(more);
    }
  }
  if (title.dataset.retainFocus) title.focus({ preventScroll: true });
}

function create(tag, className, text) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text !== undefined) element.textContent = text;
  return element;
}
function drawInspector() {
  const item = selectedStep(), tensor = result.trace[item.id];
  const operation = item.operation ?? item.id;
  const tokens = tensor.tokens ?? (operation === 'tokens' ? result.ids : null);
  const round = result.rounds?.[activeRound()];
  const prior = activeRound() ? result.rounds[activeRound() - 1] : null;
  const selected = tensor.variants?.[variant] ?? tensor;
  const panel = $('inspector');
  panel.replaceChildren();
  panel.append(create('div', 'inspect-kicker', selectedGroup().label.toUpperCase()));
  panel.append(create('h3', 'inspect-name', item.label), create('p', 'inspect-copy', item.copy));
  const shape = create('div', 'shape');
  shape.append(create('span', 'micro', isPyTorch() ? 'CAPTURED SHAPE' : tensor.variants ? 'VIEW SHAPE' : 'OUTPUT SHAPE'), create('code', '', '[' + selected.dims.join(' × ') + ']'));
  panel.append(shape);
  const visionClassifier = model.config.imageClassifier;
  if (isPyTorch()) {
    const layout = model.id === 'gemma4' && selected.layout === 'heads' ?
      ' · Token rows × channels. Preview: head 1, channels 0–15. Q has eight heads; K and V each have one.' : selected.layout === 'heads' ? ' · Display rows are tokens, with heads flattened into columns.' : '';
    panel.append(create('p', 'capture-layout', selected.dtype + layout));
  }
  const video = model.config.media === 'video';
  const siglip = selected.capture?.file === 'siglip';
  const packedImage = model.config.packedPatchOrder;
  const hasSpatialPatches = siglip || packedImage;
  const qwenVideo = video && packedImage;
  const mediaPositions = qwenVideo ? result.ids.flatMap((id, i) => isMediaToken(id) ? [i] : []) : null;
  const patchRows = (visionClassifier && ['patches', 'conv', 'patch-embed'].includes(item.id)) ||
    (hasSpatialPatches && ['patch-embed', 'vision-pos'].includes(item.id)) || (packedImage && item.id === 'pixels');
  const imageAttention = (visionClassifier || siglip || (packedImage && item.group.startsWith('v'))) && selected.layout === 'attention';
  const windowMask = tensor.windowMask;
  const maskOnly = selected.layout === 'mask';
  const scoreMatrix = selected.layout === 'attention-scores';
  const showMedia = ['pixels', 'image-grid', 'video-grid'].includes(item.id) || (video && item.id === 'vision-norm') ||
    patchRows || imageAttention;
  const activeFrame = qwenVideo && imageAttention ? Math.floor(variant / 4) * 2 : variant;
  const showPatch = showMedia ? drawInputMedia(panel, video, activeFrame, visionClassifier || model.id === 'gemma3' || packedImage) : null;
  const raster = index => packedImage ? rasterPatch(index, qwenVideo ? 8 : 16) : index;
  const spatialToken = position => hasSpatialPatches ? 'P' + (raster(position) + 1) : position ? 'P' + position : '[CLS]';
  const injection = model.deepstackLinks?.some(link => link.step === item.id);
  const visualAddend = injection && selected.label === 'Visual addend';
  if (selected.layout === 'mrope') {
    if (qwenVideo) drawVideoTiming(panel, mediaPositions);
    panel.append(create('p', 'capture-layout vit-axes', 'Rows · Time, Height, Width  /  Columns · token positions'));
  }
  if (imageAttention) panel.append(create('p', 'capture-layout vit-axes', 'Rows · query  /  Columns · key'));

  if (model.config.multimodal && (item.id === model.config.media + '-mask' || item.id === 'fusion' || injection)) {
    const positions = qwenVideo ? mediaPositions.join(', ') : '1–' + (model.config.reservedTokens - 1);
    panel.append(create('p', 'capture-layout image-slots', qwenVideo ? 'Video token positions · ' + positions :
      'Rows ' + positions + ' · ' + model.config.media + ' positions (zero-based)'));
  }
  if (item.cacheAction) {
    const detail = item.cacheAction === 'read' ? 'Stored prefix · ' + prior.cacheLength + ' rows' :
      item.cacheAction === 'write' ? (prior ? 'New row · position ' + prior.cacheLength : 'Initial write · ' + round.cacheLength + ' rows') :
        (prior ? prior.cacheLength + ' reused rows + 1 new row' : round.cacheLength + ' rows from prefill');
    panel.append(create('p', 'capture-layout cache-tensor-note', detail + ' · positions are zero-based'));
  }
  const view = create('div', 'inspector-view');
  const header = create('div', 'visual-head');
  header.append(create('span', 'micro', maskOnly ? 'CAPTURED MASK' : tensor.attention ? 'ATTENTION MAP' :
    imageAttention || scoreMatrix ? 'ATTENTION SCORES' : tokens ? 'TOKEN IDS' : 'TENSOR VALUES'));
  if (tensor.variants) {
    const variants = create('div', 'variants');
    tensor.variants.forEach((value, index) => {
      const button = create('button', index === variant ? 'active' : '', value.label);
      button.type = 'button';
      button.setAttribute('aria-pressed', String(index === variant));
      button.onclick = () => {
        stop();
        variant = index;
        drawInspector();
        updateStepLink();
        panel.querySelectorAll('.variants button')[index].focus();
      };
      variants.append(button);
    });
    header.append(variants);
  }
  view.append(header);
  if (tokens) {
    const tokenList = create('div', 'tokens');
    tokens.forEach(id => {
      const token = create('span', isMediaToken(id) ? 'token image-token' : 'token', shownToken(id));
      token.title = 'Token ID ' + id;
      token.setAttribute('aria-label', shownToken(id) + ', ID ' + id);
      tokenList.append(token);
    });
    view.append(tokenList);
  } else {
    const rows = selected.rows;
    const shownRows = (tensor.attention || windowMask || scoreMatrix || model.config.multimodal || visionClassifier) ? rows.length : Math.min(rows.length, 8);
    const shownCols = (tensor.attention || windowMask || scoreMatrix || visionClassifier || selected.layout === 'block-ids' || selected.layout === 'mrope') ? rows[0].length : Math.min(rows[0].length, 16);
    const scaledAttention = tensor.attention && ((video && !tensor.causal) || imageAttention);
    const range = rows.slice(0, shownRows).flatMap(row => row.slice(0, shownCols));
    const floor = scaledAttention ? Math.min(...range) : 0;
    const limit = scaledAttention ? Math.max(...range) : tensor.attention ? 1 : Math.max(0.01, ...range.map(Math.abs));
    const grid = create('div', 'tensor-grid');
    const windowSummary = windowMask ? drawWindowSummary(view, windowMask, grid) : null;
    grid.classList.toggle('window-matrix', Boolean(windowMask));
    grid.classList.toggle('temporal-attention', video && scaledAttention);
    grid.classList.toggle('vit-attention', imageAttention);
    grid.style.setProperty('--cols', shownCols);
    if (tensor.attention || imageAttention || windowMask || scoreMatrix) grid.style.setProperty('--cell-height', Math.min(12, Math.max(4, 128 / shownRows)) + 'px');
    const legend = create('div', 'legend');
    if (scaledAttention) legend.setAttribute('aria-label', 'Color range for the selected attention head');
    legend.append(
      create('span', '', scaledAttention ? floor.toFixed(4) : tensor.attention ? '0' : '−' + limit.toFixed(2)),
      create('span', 'legend-bar'),
      create('span', '', scaledAttention ? limit.toFixed(4) : tensor.attention ? '1' : '+' + limit.toFixed(2)),
    );
    if (!tensor.attention) legend.children[1].style.background = 'linear-gradient(90deg,#86b7fb,#272044,#ddbdff)';
    const isSample = selected.truncated || shownRows < rows.length || shownCols < rows[0].length;
    const sample = create('div', 'cell-value', isSample ? 'First ' + shownRows + ' rows × ' + shownCols + ' columns' : 'Select a cell to inspect its value');
    for (let row = 0; row < shownRows; row++) {
      for (let col = 0; col < shownCols; col++) {
        const value = rows[row][col];
        const amount = scaledAttention ? (value - floor) / Math.max(1e-9, limit - floor) : Math.abs(Number(value)) / limit;
        const state = windowMask ? windowState(windowMask, row, col) : null;
        const masked = state ? state !== 'visible' : tensor.attention && tensor.causal !== false && col > row + (prior?.cacheLength ?? 0);
        const framePair = video && scaledAttention ? ' · frame ' + (Math.floor(row / 8) + 1) + ' → ' + (Math.floor(col / 8) + 1) : '';
        const rowPosition = row + (item.cacheAction === 'write' ? prior?.cacheLength ?? 0 : 0);
        const coordinate = state ? 'Query ' + row + ' → key ' + col : imageAttention ? 'Query ' + spatialToken(row) + ' → key ' + spatialToken(col) :
          patchRows ? 'Patch ' + (raster(row) + 1) + ' · feature ' + col :
          selected.layout === 'mrope' ? ['Time', 'Height', 'Width'][row] + ' · token ' + col :
          visualAddend ? (qwenVideo ? 'Video position ' + mediaPositions[row] : 'Image position ' + (row + 1)) + ' · feature ' + col :
          operation === 'classification' ? 'Class ' + col :
          item.cacheAction ? 'Position ' + rowPosition + ' · feature ' + col : '[' + row + ', ' + col + ']';
        const numeric = maskOnly ? (masked ? '−3.402823e38 (float32 minimum)' : '0') :
          selected.dtype === 'float32' || !isPyTorch() ? value.toFixed(5) : value;
        const sameImage = state === 'visible' && col > row;
        const label = coordinate + ' = ' + numeric +
          (state ? ' · ' + windowLabels[state] + (sameImage ? ' (same image block)' : '') : masked ? ' (masked)' : '') + framePair;
        const cell = create('button', 'tensor-cell');
        cell.type = 'button';
        if (state) {
          cell.dataset.windowState = state;
          cell.dataset.queryRow = String(row);
          cell.classList.toggle('window-query-row', row === windowQuery);
          cell.classList.toggle('window-image-peer', sameImage);
        }
        if (prior && (item.cacheAction === 'write' || (item.cacheAction === 'reuse' && row >= prior.cacheLength) ||
            (tensor.attention && col === prior.cacheLength))) cell.classList.add('cache-new-cell');
        if ((qwenVideo && selected.layout === 'mrope' && isMediaToken(result.ids[col])) ||
            visualAddend || ((injection || ['embed', model.config.media + '-mask', 'fusion'].includes(item.id)) &&
            !activeRound() && isMediaToken(result.ids[row]))) {
          cell.classList.add('image-cell');
        }
        if (video && scaledAttention) {
          cell.classList.toggle('frame-row', row > 0 && row % 8 === 0);
          cell.classList.toggle('frame-col', col > 0 && col % 8 === 0);
        }
        if (visionClassifier && imageAttention && (row === 0 || col === 0)) cell.classList.add('vit-cls-cell');
        cell.tabIndex = (windowMask ? row === windowQuery && col === row : row === 0 && col === 0) ? 0 : -1;
        cell.title = label;
        cell.setAttribute('aria-label', label);
        if (!maskOnly && (!state || !masked)) {
          cell.style.background = masked ? '#171523' : value < 0 ? 'hsl(218 61% ' + (18 + amount * 58) + '%)' : 'hsl(266 66% ' + (22 + Math.sqrt(amount) * 58) + '%)';
        }
        cell.onfocus = cell.onpointerenter = () => {
          sample.textContent = label;
          if (imageAttention) {
            if (hasSpatialPatches) showPatch(raster(row), raster(col));
            else showPatch(row - 1, col - 1);
          } else if (patchRows || (item.id === 'pixels' && !visionClassifier)) {
            const frame = qwenVideo && item.id !== 'pixels' ? Math.floor(row / 8) * 2 : undefined;
            showPatch(raster(row), undefined, frame);
          }
        };
        cell.onclick = event => {
          cell.onfocus();
          if (windowSummary) {
            stop();
            windowSummary(row);
            grid.querySelector('[tabindex="0"]').tabIndex = -1;
            event.currentTarget.tabIndex = 0;
          }
        };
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
    if (qwenVideo && selected.layout === 'mrope') {
      const scroller = create('div', 'mrope-scroll');
      grid.style.minWidth = (shownCols * 9) + 'px';
      scroller.append(grid);
      view.append(scroller);
    } else view.append(grid);
    if (!maskOnly) view.append(legend);
    view.append(sample);
  }
  panel.append(view);
  if (tensor.routes) drawRoutes(panel, tensor.routes);
  if (operation === 'head' || operation === 'classification') {
    const output = create('div', 'code-card');
    output.append(create('div', 'micro', visionClassifier ? 'CLASS PROBABILITIES' : 'TOP 5 NEXT TOKENS'));
    const list = create('div', 'ranking');
    list.style.marginTop = '8px';
    for (const token of round?.nextTokens ?? result.top) {
      const label = token.label ?? shownToken(token.id);
      const row = create('div', 'rank');
      const progress = create('progress');
      progress.max = 1;
      progress.value = token.p;
      progress.setAttribute('aria-label', 'Probability of ' + label);
      row.append(create('span', '', label), progress, create('span', '', (token.p * 100).toFixed(2) + '%'));
      list.append(row);
    }
    output.append(list);
    panel.append(output);
  }
  const source = create('div', 'code-card provenance');
  if (isPyTorch()) {
    const line = selected.capture.line;
    source.append(create('div', 'micro', selected.capture.kind === 'derived' ? 'DERIVED PATCH VIEW' : 'CAPTURED PYTORCH TENSOR'));
    if (line) {
      const ref = kimiSources[selected.capture.file] ?? gemma3Sources[selected.capture.file];
      const name = ref?.name ?? 'modeling_' + (activeAdapter().source ?? model.id) + '.py';
      source.append(sourceLink('Executed ' + name + ' · L' + line, (ref?.url ?? model.reference) + '#L' + line, 'upstream-source'));
    } else {
      source.append(create('p', 'provenance-copy', selected.capture.kind === 'derived' ?
        'The exporter rearranges the captured Conv2d input into patch rows without changing any values.' :
        'Input tensor passed to ' + activeAdapter().className + '.forward.'));
    }
  } else {
    source.append(create('div', 'micro', importedSnapshot ? 'IMPORTED TRACE · TENSOR PROVENANCE' : 'LIVE RUN · TENSOR PROVENANCE'));
    source.append(create('p', 'provenance-copy', browserRuntime.engine + ' · ' + browserRuntime.weights + ' weights · ' + browserRuntime.tokenizer));
    if (importedSnapshot) {
      const revision = importedSnapshot.runtime.revision;
      if (/^[a-f0-9]{40}$/.test(revision ?? '')) {
        const file = model.id === 'llama' ? 'llama.mjs' : 'transformer.mjs';
        source.append(sourceLink('Reported runtime revision ' + revision.slice(0, 7),
          'https://github.com/ccs96307/tensor-atlas/blob/' + revision + '/dist/' + file, 'runtime-source'));
      }
    } else source.append(sourceLink('Executing browser code', model.implementation, 'runtime-source'));
    const baseline = model.id === 'transformer' && !tokens;
    if (item.line || baseline) {
      const title = item.line ? item.code ?? 'modeling_' + model.id + '.py · L' + item.line : 'Attention Is All You Need · §3';
      source.append(create('div', 'micro reference-label', item.line ? 'UPSTREAM PYTORCH REFERENCE · L' + item.line : 'ARCHITECTURE REFERENCE'));
      source.append(sourceLink(title, model.reference + (item.line ? '#L' + item.line : ''), 'upstream-source'));
    }
  }
  panel.append(source);
}

const windowLabels = { visible: 'Visible', outside: 'Outside window', future: 'Future token' };

function windowState(mask, query, key) {
  if (mask[query][key] === 0) return 'visible';
  return key > query ? 'future' : 'outside';
}

function drawWindowSummary(parent, mask, grid) {
  const panel = create('div', 'window-panel');
  const control = create('label', 'window-control', 'Query token');
  const select = create('select');
  for (const [i, id] of result.ids.entries()) {
    const option = create('option', '', i + ' · ' + shownToken(id) + ' (ID ' + id + ')');
    option.value = String(i);
    select.append(option);
  }
  control.append(select);
  const group = selectedGroup();
  const peerKey = windowPair?.includes(group.key) ? windowPair.find(key => key !== group.key) : group.compareWith;
  const peer = model.groups.find(other => other.key === peerKey);
  if (peer) windowPair = [group.key, peer.key];
  const suffix = result.trace[selectedStep().id].attention ? '-attn' : '-mask';
  const compareGroups = peer ? [group, peer].sort((a, b) => Number(a.index) - Number(b.index)) : [group];
  if (peer) panel.classList.add('window-comparison');
  panel.append(control);

  const lanes = compareGroups.map(entry => {
    const lane = create('div', 'window-lane');
    const active = entry === group;
    const keyMask = active ? mask : result.trace[entry.key + '-mask'].rows;
    const keys = create('div', 'window-keys');
    const count = create('span', 'window-lane-count');
    keys.setAttribute('aria-label', peer ? 'Key tokens for ' + entry.label : 'Key tokens for the selected query');
    if (peer) {
      const link = create('button', 'window-layer', entry.label);
      link.type = 'button';
      link.setAttribute('aria-pressed', String(active));
      link.onclick = () => {
        stop();
        const currentView = result.trace[selectedStep().id].variants?.[variant]?.label;
        selectStepById(entry.key + suffix, currentView);
        $('inspector').querySelector('.window-layer[aria-pressed="true"]')?.focus();
      };
      const title = create('div', 'window-lane-title');
      title.append(link, count);
      lane.append(title);
    }
    lane.append(keys);
    panel.append(lane);
    return { keys, count, mask: keyMask, active };
  });
  const legend = create('div', 'window-legend');
  const legendItems = Object.entries(windowLabels).map(([state, label]) => {
    const entry = create('span', 'window-count');
    entry.dataset.windowState = state;
    legend.append(entry);
    return { entry, state, label };
  });
  panel.append(legend, create('p', 'window-axes', 'Rows · query  /  Columns · key'));
  if (model.id === 'gemma3') {
    panel.append(create('p', 'window-axes window-image-note', 'Outlined keys are later positions visible within the same image block.'));
  }
  parent.append(panel);

  function update(query) {
    windowQuery = query;
    select.value = String(query);
    for (const lane of lanes) {
      const counts = { visible: 0, outside: 0, future: 0 };
      lane.keys.replaceChildren(...result.ids.map((id, position) => {
        const state = windowState(lane.mask, query, position);
        counts[state] += 1;
        const key = create('span', 'window-key');
        key.dataset.windowState = state;
        key.classList.toggle('window-self', position === query);
        const sameImage = state === 'visible' && position > query;
        key.classList.toggle('window-image-peer', sameImage);
        const label = position + ' · ' + shownToken(id) + ' · ' + windowLabels[state] +
          (sameImage ? ' (same image block)' : '');
        key.title = label;
        key.setAttribute('aria-label', label);
        key.append(create('small', '', String(position)), create('b', '', isMediaToken(id) ? 'IMG' : shownToken(id)));
        return key;
      }));
      if (peer) lane.count.textContent = counts.visible + ' visible';
      if (lane.active) for (const { entry, state, label } of legendItems) {
        entry.textContent = peer ? label : counts[state] + ' ' + label;
      }
    }
    grid.querySelectorAll('[data-query-row]').forEach(cell => {
      cell.classList.toggle('window-query-row', Number(cell.dataset.queryRow) === query);
    });
    updateStepLink();
  }

  select.onchange = () => {
    stop();
    const query = Number(select.value);
    update(query);
    const cell = grid.children[query * mask.length + query];
    grid.querySelector('[tabindex="0"]').tabIndex = -1;
    cell.tabIndex = 0;
  };
  update(windowQuery);
  return update;
}

function drawVideoTiming(panel, mediaPositions) {
  const times = runInputs.video.timestampsMs;
  const mrope = result.trace.mrope.rows;
  const group = create('div', 'timing-groups');
  for (const [i, start] of [0, 2].entries()) {
    const slot = mediaPositions[start];
    const card = create('div', 'timing-group');
    card.append(create('strong', '', 'Frames ' + (start + 1) + '–' + (start + 2)),
      create('span', '', timestampLabel(times[start], times[start + 1]).slice(1, -1)),
      create('code', '', 'M-RoPE T = ' + mrope[0][slot]),
      create('small', '', 'Video positions ' + slot + '–' + mediaPositions[start + 1]));
    group.append(card);
  }
  panel.append(group);
}

function drawInputMedia(panel, isVideo, activeFrame, spatial = false) {
  const { width, height, rgb, frames = [rgb] } = isVideo ? runInputs.video : runInputs.image;
  const strip = create('div', isVideo ? 'video-filmstrip' : 'image-preview');
  if (spatial) {
    strip.classList.add('vit-image-preview');
    strip.style.setProperty('--patch-row-size', String(400 / height) + '%');
  }
  if (isVideo) strip.style.setProperty('--frame-columns', String(frames.length));
  const detail = create('span', 'media-detail', width + ' × ' + height + ' RGB · ' + (width * height / 16) + ' patches' +
    (isVideo ? ' per frame' : ''));
  const overlays = frames.map((pixels, index) => {
    const frame = create('div', 'image-frame');
    frame.style.aspectRatio = width + ' / ' + height;
    const canvas = create('canvas', 'recorded-image');
    canvas.width = width;
    canvas.height = height;
    canvas.setAttribute('role', 'img');
    const label = isVideo ? 'Frame ' + (index + 1) : 'Recorded input image';
    canvas.setAttribute('aria-label', label + ', ' + width + ' by ' + height + ' pixels');
    const ctx = canvas.getContext('2d');
    const image = ctx.createImageData(width, height);
    for (let i = 0; i < width * height; i++) {
      image.data.set([pixels[i * 3], pixels[i * 3 + 1], pixels[i * 3 + 2], 255], i * 4);
    }
    ctx.putImageData(image, 0, 0);
    const overlay = create('div', 'image-patch-focus');
    overlay.hidden = true;
    frame.append(canvas);
    const keyOverlay = create('div', 'image-patch-focus key-patch-focus');
    keyOverlay.hidden = true;
    if (spatial) frame.append(create('div', 'vit-patch-grid'), keyOverlay);
    frame.append(overlay);
    if (isVideo) {
      const figure = create('figure', index === activeFrame ? 'selected-frame' : '');
      const timestamp = runInputs.video.timestampsMs?.[index];
      const caption = create('figcaption', '', label);
      if (timestamp !== undefined) caption.append(create('small', '', (timestamp / 1000).toFixed(2) + ' s'));
      figure.append(frame, caption);
      strip.append(figure);
    } else {
      const meta = create('div');
      meta.append(create('strong', '', 'Recorded image'), detail);
      strip.append(frame, meta);
    }
    return { overlay, keyOverlay };
  });
  panel.append(strip);
  if (isVideo) panel.append(detail);
  function showPatch(overlay, patch) {
    overlay.hidden = patch < 0;
    if (overlay.hidden) return;
    overlay.style.left = patch % 4 * 25 + '%';
    overlay.style.top = Math.floor(patch / 4) * 4 * 100 / height + '%';
    overlay.style.height = 4 * 100 / height + '%';
  }
  let previousFrame = activeFrame;
  return (patch, key, frame = activeFrame) => {
    if (isVideo && frame !== previousFrame) {
      overlays[previousFrame].overlay.hidden = true;
      overlays[previousFrame].keyOverlay.hidden = true;
      previousFrame = frame;
    }
    const { overlay, keyOverlay } = overlays[isVideo ? frame : 0];
    showPatch(overlay, patch);
    if (key !== undefined) {
      showPatch(keyOverlay, key);
      const position = i => i < 0 ? '[CLS]' : 'P' + (i + 1);
      detail.textContent = 'Query ' + position(patch) + ' · key ' + position(key);
    } else {
      detail.textContent = spatial ? 'Patch P' + (patch + 1) :
        'Patch ' + patch + ' · row ' + Math.floor(patch / 4) + ', column ' + (patch % 4);
    }
  };
}

function sourceLink(label, href, className) {
  const link = create('a', 'code-line ' + className, label);
  link.href = href;
  link.target = '_blank';
  link.rel = 'noreferrer';
  return link;
}

function drawRoutes(panel, routes) {
  const output = create('div', 'code-card');
  output.append(create('div', 'micro', 'SELECTED EXPERTS BY TOKEN'));
  const list = create('div', 'route-list');
  routes.forEach((experts, position) => {
    const row = create('div', 'route-row');
    row.append(create('span', 'route-position', pad(position + (activeRound() ? result.rounds[activeRound() - 1].cacheLength : 0)) + ' · ' +
      shownToken(activeRound() ? result.rounds[activeRound() - 1].nextTokens[0].id : result.ids[position])));
    experts.forEach(expert => row.append(create('span', 'route-expert',
      'E' + (expert.id + 1) + ' · ' + (model.config.multimodal ? expert.weight.toFixed(4) + '×' : (expert.weight * 100).toFixed(1) + '%'))));
    list.append(row);
  });
  output.append(list);
  panel.append(output);
}

function drawGenerationNav() {
  const strip = $('generation-nav');
  const controls = $('generation-rounds');
  controls.replaceChildren();
  strip.hidden = !result.rounds;
  result.rounds?.forEach((round, index) => {
    const button = create('button', 'generation-round');
    button.type = 'button';
    const token = index ? result.rounds[index - 1].nextTokens[0].id : null;
    const label = index ? 'Decode ' + index : 'Prefill';
    button.setAttribute('aria-label', label);
    button.append(create('strong', '', label), create('small', '', token === null ? round.cacheLength + ' positions' : shownToken(token) + ' · ID ' + token));
    button.onclick = () => {
      stop();
      select(model.steps.findIndex(step => step.round === index));
    };
    controls.append(button);
  });
}

function updateGenerationNav() {
  if (!result.rounds) return;
  const index = activeRound(), round = result.rounds[index];
  Array.from($('generation-rounds').children).forEach((button, i) => {
    if (i === index) button.setAttribute('aria-current', 'step');
    else button.removeAttribute('aria-current');
  });
  $('generation-growth').textContent = (index ? round.cacheLength - 1 : 0) + ' → ' + round.cacheLength + ' positions per layer';
}

function selectStepById(id, linkedVariant) {
  select(model.steps.findIndex(step => step.id === id), linkedVariant);
}

function select(index, linkedVariant = null) {
  current = Math.max(0, Math.min(model.steps.length - 1, index));
  const variants = result.trace[selectedStep().id].variants;
  variant = Math.max(0, variants?.findIndex(view => view.label === linkedVariant) ?? 0);
  timeline.value = String(current);
  timeline.setAttribute('aria-valuetext', selectedStep().label + ', step ' + (current + 1) + ' of ' + model.steps.length);
  $('step-label').textContent = pad(current + 1) + ' / ' + pad(model.steps.length);
  $('prev').disabled = current === 0;
  $('next').disabled = current === model.steps.length - 1;
  if (renderedRound !== activeRound()) {
    renderedRound = activeRound();
    drawTree();
    drawModelMap();
    $('diagram').removeAttribute('data-group');
  }
  updateGenerationNav();
  drawFlow();
  updateMap();
  drawInspector();
  updateStepLink();
}
function updateStepLink() {
  const step = selectedStep();
  const url = new URL(location.pathname, location.origin);
  url.searchParams.set('model', model.id);
  if (isExample() || model.config.imageClassifier || model.config.slidingWindow || model.config.cacheReplay || model.config.media === 'video') url.searchParams.set('example', exampleKey());
  url.searchParams.set('step', step.id);
  const selected = result.trace[step.id].variants?.[variant];
  if (selected) url.searchParams.set('tensor', selected.label);
  if (result.trace[step.id].windowMask) url.searchParams.set('query', String(windowQuery));
  url.hash = 'explorer';
  $('step-link').href = url.href;
}

$('copy-step').hidden = !navigator.clipboard?.writeText;
$('copy-step').onclick = async () => {
  try {
    await navigator.clipboard.writeText($('step-link').href);
    $('inspector-status').textContent = 'Step link copied.';
    $('copy-step').textContent = 'Copied';
    setTimeout(() => { $('copy-step').textContent = 'Copy link'; }, 1600);
  } catch {
    $('inspector-status').textContent = 'Copy unavailable. Use the Step link.';
    $('step-link').focus();
  }
};

$('export-trace').onclick = () => {
  const snapshot = importedSnapshot ?? traceSnapshot(model, result, runInputs);
  const file = new Blob([JSON.stringify(snapshot, null, 2) + '\n'], { type: 'application/json' });
  const url = URL.createObjectURL(file);
  const link = create('a');
  link.href = url;
  link.download = 'tensor-atlas-' + model.id + '-trace.json';
  link.click();
  $('inspector-status').textContent = 'Trace snapshot downloaded.';
  setTimeout(() => URL.revokeObjectURL(url), 1000);
};


function showImportedTrace(snapshot, updateUrl) {
  const restored = restoreSnapshot(models, snapshot);
  prompt.value = restored.inputs.source ?? '';
  if (restored.model.config.seq2seq) prefix.value = restored.inputs.decoderPrefix;
  if (updateUrl) {
    const url = new URL(location.pathname, location.origin);
    url.searchParams.set('model', restored.model.id);
    history.pushState(null, '', url);
  }
  loadModel(restored.model, { snapshot, restored });
  $('inspector-status').textContent = 'Trace loaded for ' + restored.model.title + '.';
}

function showTraceError(error) {
  const message = $('trace-error');
  message.textContent = error.message;
  message.hidden = false;
}

const traceFile = $('trace-file');
$('import-trace').onclick = () => traceFile.click();
traceFile.onchange = async () => {
  const file = traceFile.files?.[0];
  traceFile.value = '';
  if (!file) return;
  try {
    if (file.size > maxTraceBytes) throw new Error('Trace files may be up to 4 MiB.');
    let snapshot;
    try { snapshot = JSON.parse(await file.text()); }
    catch { throw new Error('The selected file is not valid JSON.'); }
    showImportedTrace(snapshot, true);
  } catch (error) {
    showTraceError(error);
  }
};

function loadLocation() {
  const entry = initialModel();
  if (entry.captureOnly) {
    const url = new URL(location.href);
    url.searchParams.set('model', entry.id);
    const adapter = pytorchAdapters[entry.id];
    if (!adapter.extraExamples?.includes(url.searchParams.get('example'))) url.searchParams.set('example', adapter.example);
    history.replaceState(null, '', url);
  }
  loadModel(entry.captureOnly ? models[0] : entry);
  if (!new URL(location.href).searchParams.has('example')) track('model_view', entry);
  loadPyTorchExample();
}

async function loadPyTorchExample() {
  const requested = location.href;
  const example = new URL(requested).searchParams.get('example');
  if (!Object.values(pytorchAdapters).some(entry => entry.example === example || entry.extraExamples?.includes(example))) return;
  try {
    const response = await fetch(new URL('./' + example + '-example.json', import.meta.url));
    if (!response.ok) throw new Error('The bundled PyTorch example could not be loaded.');
    const snapshot = await response.json();
    if (location.href === requested) {
      showImportedTrace(snapshot, false);
      bundledExample = example;
      track('model_view', model);
      track('trace_open', model, bundledExample);
    }
  } catch (error) {
    if (location.href === requested) showTraceError(error);
  }
}


function togglePlay() {
  if (timer !== null) { stop(); return; }
  if (current === model.steps.length - 1) {
    replayStarted = false;
    select(0);
  }
  if (bundledExample && !replayStarted) {
    track('trace_replay_start', model, bundledExample);
    replayStarted = true;
  }
  $('play').innerHTML = icon('pause');
  $('play').setAttribute('aria-label', 'Pause trace');
  timer = setInterval(() => {
    select(current + 1);
    if (current === model.steps.length - 1) {
      if (bundledExample) track('trace_replay_complete', model, bundledExample);
      replayStarted = false;
      stop();
    }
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
function validateInputs() {
  if (model.config.imageClassifier) {
    error.hidden = true;
    return null;
  }
  const max = model.config.context - (model.config.reservedTokens ?? (model.config.bert ? 2 : 1));
  const inputs = [{ input: prompt, label: model.config.seq2seq ? 'Source text' : 'Input text', count: $('prompt-count'), max }];
  if (model.config.seq2seq) inputs.push({ input: prefix, label: 'Decoder prefix', count: $('prefix-count'), max: model.config.context - 1 });
  let invalid = null;
  for (const field of inputs) {
    const bytes = textEncoder.encode(field.input.value).length;
    field.count.textContent = bytes + ' / ' + field.max + ' bytes';
    field.input.setAttribute('aria-invalid', String(bytes > field.max));
    if (!invalid && bytes > field.max) invalid = field;
  }
  error.hidden = invalid === null;
  if (invalid) error.textContent = invalid.label + ' accepts up to ' + invalid.max + ' UTF-8 bytes.';
  return invalid?.input;
}
prompt.oninput = prefix.oninput = validateInputs;
$('run-form').onsubmit = event => {
  event.preventDefault();
  stop();
  if (isPyTorch()) {
    replayStarted = false;
    select(0);
    if (!matchMedia('(prefers-reduced-motion: reduce)').matches) togglePlay();
    return;
  }
  const invalid = validateInputs();
  if (invalid) { invalid.focus(); return; }
  runForward(prompt.value, prefix.value);
  select(0);
  if (!matchMedia('(prefers-reduced-motion: reduce)').matches) togglePlay();
};
const about = $('about');
$('about-open').onclick = () => about.showModal();
$('about-close').onclick = () => about.close();
loadLocation();
mountArchitectureIndex();
mountGemma4Architecture();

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
  const { config, hue } = model;
  const layerCount = (config.encoderLayers ?? 0) + (config.decoderLayers ?? 0);
  const levels = Array.from({ length: layerCount }, (_, i) => 42 * ((layerCount - 1) / 2 - i));
  const topZ = levels.at(-1), bottomZ = levels[0];
  for (const [index, z] of levels.entries()) {
    const corners = [xy(-6, -4, z), xy(6, -4, z), xy(6, 4, z), xy(-6, 4, z)];
    ctx.beginPath();
    corners.forEach(([x, y], i) => i ? ctx.lineTo(x, y) : ctx.moveTo(x, y));
    ctx.closePath();
    const tint = ctx.createLinearGradient(-130, z + 40, 145, z - 40);
    const layerHue = config.seq2seq && index < config.encoderLayers ? 195 : hue;
    tint.addColorStop(0, 'hsl(' + layerHue + ' 38% 13%)');
    tint.addColorStop(.58, 'hsl(' + layerHue + ' 44% 28%)');
    tint.addColorStop(1, 'hsl(' + layerHue + ' 44% 49%)');
    ctx.fillStyle = tint;
    ctx.fill();
    ctx.save();
    ctx.shadowColor = '#ad76fc';
    ctx.shadowBlur = index === layerCount - 1 ? 13 : 6;
    path([...corners, corners[0]], index === layerCount - 1 ? '#d1a8fe' : '#9064c5', 1.15);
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
  for (const [x, y] of [[-6,-4],[6,-4],[6,4],[-6,4]]) path([xy(x,y,topZ), xy(x,y,bottomZ)], '#ae84e69b', .75);
  path([[-185,-88],[-141,-88],[-92,-67]], '#ac88da9a');
  path([[134,21],[169,30],[204,30]], '#ac88da9a');
  ctx.setLineDash([]);
  ctx.font = '10px IBM Plex Mono, monospace';
  ctx.fillStyle = '#c9a6eb';
  if (w > 620) {
    ctx.fillText(config.seq2seq ? 'ENCODER / DECODER' : config.encoderLayers ? 'ENCODER STACK' : 'DECODER STACK', -272, -85);
    ctx.fillText('HIDDEN STATE', 166, 43);
    ctx.fillText('D = ' + config.dimension, -209, 89);
    path([[-208, 97],[-160, 97],[-139, 84]], '#ac88da65', .75);
  }
}
new ResizeObserver(paintBlueprint).observe($('hero-art'));
