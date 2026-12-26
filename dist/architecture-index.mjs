import { kimiCacheExample, kimiVideoExample } from './kimi-k25.mjs';
import { models } from './models.mjs';
import { pytorchAdapters } from './trace.mjs';
import { gemma4Variants } from './gemma-4-architecture.mjs';

const browserModels = new Set(models.filter(model => model.run).map(model => model.id));
const modelTitles = new Map(models.map(model => [model.id, model.title]));
// The registry has one model type but only one checkpoint has a recorded pass.
const checkpointQuery = query => {
  const compact = squash(query).replace(/^googlegemma4/, 'gemma4');
  return gemma4Variants.find(v => [v.name, v.id].some(name => {
    const key = squash(name);
    return [key, 'gemma4' + key].some(prefix => compact === prefix || compact === prefix + 'it');
  }));
};
const gemma4Names = gemma4Variants.flatMap(v => ['Gemma 4 ' + v.name, 'Gemma 4 ' + v.id + '-it']);
const supplemental = {
  id: 'kimi_k2', config: 'DeepseekV3Config · Moonshot Kimi K2', classes: ['DeepseekV3ForCausalLM'],
  tasks: ['causal lm'], checkpointSource: 'https://huggingface.co/moonshotai/Kimi-K2-Instruct/blob/main/config.json',
};
const filters = {
  'Causal language modeling (CLM)': /^causal lm$/,

  'Text': /causal lm|masked lm|text encoding|sequence classification|token classification|multiple choice|^question answering|next sentence/,
  'Vision': /image|segmentation|video classification|object detection|depth|backbone|mask generation|keypoint|pose|normal estimation|pointmap/,
  'Audio & speech': /audio|speech|ctc|rnnt|tdt|spectrogram|waveform/,
  'Multimodal': /multimodal|image text|visual question|document question|text recognition|retrieval/,
  'Time series': /time series|decision/,
};

export const coverage = modelId => pytorchAdapters[modelId]?.kind ? 'pytorch' : browserModels.has(modelId) ? 'browser' : 'index';

export function taskFamilies(entry) {
  const groups = Object.entries(filters).filter(([, expression]) => entry.tasks.some(task => expression.test(task))).map(([group]) => group);
  return groups.length ? groups : ['Other or unclassified'];
}

export function filterIndex(entries, { query = '', status = 'all', family = 'all' } = {}) {
  const checkpoint = checkpointQuery(query);
  const normalized = query.toLowerCase().trim();
  const terms = (normalized === 'clm' ? 'causal lm' : normalized).split(/\s+/).map(squash).filter(Boolean);
  return entries.filter(entry => {
    if (checkpoint && entry.id !== 'gemma4') return false;
    if (status !== 'all' && (checkpoint && checkpoint.id !== 'e2b' ? 'index' : coverage(entry.id)) !== status) return false;
    if (family !== 'all' && !taskFamilies(entry).includes(family)) return false;
    if (checkpoint || !terms.length) return true;
    const names = entry.id === 'gemma4' ? gemma4Names : [modelTitles.get(entry.id)];
    const fields = [entry.id, entry.config, ...entry.classes, ...entry.tasks, ...names].filter(Boolean).map(squash);
    return terms.every(term => fields.some(field => field.includes(term)));
  });
}

const squash = text => text.toLowerCase().replace(/[^\p{L}\p{N}]/gu, '');

const labels = { pytorch: 'PyTorch trace', browser: 'Browser demo', index: 'Catalog only' };
const pageSize = 24;

function element(tag, className, content) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (content) node.textContent = content;
  return node;
}

function link(label, href, external = false) {
  const anchor = element('a', '', label);
  anchor.href = href;
  if (external) {
    anchor.target = '_blank';
    anchor.rel = 'noreferrer';
  }
  return anchor;
}

export function mountArchitectureIndex() {
  const panel = document.getElementById('architecture-index');
  const query = document.getElementById('architecture-search');
  const status = document.getElementById('architecture-status');
  const family = document.getElementById('architecture-family');
  const summary = document.getElementById('architecture-summary');
  const pagination = document.getElementById('architecture-pages');
  const previous = document.getElementById('architecture-prev');
  const next = document.getElementById('architecture-next');
  const list = document.getElementById('architecture-results');
  const counter = document.getElementById('architecture-counter');
  const form = document.getElementById('architecture-filters');
  let index;
  let loading = false;
  let page = 0;

  Object.keys(filters).concat('Other or unclassified').forEach(group => {
    const option = element('option', '', group);
    option.value = group;
    family.append(option);
  });

  function render() {
    if (!index) return;
    const checkpoint = checkpointQuery(query.value);
    const filtered = filterIndex(index.entries, { query: query.value, status: status.value, family: family.value });
    const start = page * pageSize;
    const end = Math.min(start + pageSize, filtered.length);
    summary.textContent = filtered.length
      ? (start + 1) + '–' + end + ' of ' + filtered.length + ' matching model types'
      : 'No model types match these filters.';
    previous.disabled = page === 0;
    next.disabled = end >= filtered.length;
    pagination.hidden = filtered.length <= pageSize;
    const sourceBase = 'https://github.com/huggingface/transformers/blob/' + index.commit + '/';
    list.replaceChildren(...filtered.slice(start, end).map(entry => {
      const staticOnly = checkpoint && checkpoint.id !== 'e2b';
      const state = staticOnly ? 'index' : coverage(entry.id);
      const row = element('li', 'architecture-row');
      const identity = element('div', 'architecture-identity');
      identity.append(element('strong', '', checkpoint ? 'Gemma 4 ' + checkpoint.name : entry.id), element('small', '', entry.config));
      const detail = element('div', 'architecture-detail');
      detail.append(element('span', 'coverage-badge ' + state, staticOnly ? 'Static architecture only' : entry.id === 'gemma4' ? 'PyTorch · E2B IT text only' : labels[state]),
        element('small', '', entry.classes.join(' · ') || (entry.tasks.length ? 'Task mappings' : 'Config registration')));
      const actions = element('div', 'architecture-links');
      actions.append(link(checkpoint || entry.checkpointSource ? 'Checkpoint configuration' : 'Source', checkpoint?.checkpoint ?? entry.checkpointSource ?? sourceBase + entry.source, true));
      if (browserModels.has(entry.id)) actions.append(link('Browser demo', '?model=' + entry.id + '#explorer'));
      if (state === 'pytorch') actions.append(link(entry.id === 'gemma4' ? 'Replay E2B IT · text' : 'Replay trace', '?model=' + entry.id + '&example=' + pytorchAdapters[entry.id].example + '#explorer'));
      if (entry.id === 'kimi_k25') actions.append(
        link('Replay video trace', '?model=kimi_k25&example=' + kimiVideoExample + '#explorer'),
        link('Replay KV cache', '?model=kimi_k25&example=' + kimiCacheExample + '#explorer'),
      );
      if (entry.id === 'gemma4') actions.append(link('Compare checkpoints', checkpoint ?
        '?compare=' + checkpoint.id + ',' + (staticOnly ? 'e2b' : '26b-a4b') + '#architecture-overview' : '#architecture-overview'));
      row.append(identity, detail, actions);
      return row;
    }));
  }

  const reset = () => { page = 0; render(); };
  form.onsubmit = event => { event.preventDefault(); reset(); };
  query.oninput = status.onchange = family.onchange = reset;
  previous.onclick = () => { page--; render(); };
  next.onclick = () => { page++; render(); };
  async function load() {
    if (!panel.open || index || loading) return;
    loading = true;
    summary.textContent = 'Loading model types…';
    try {
      const response = await fetch(new URL('./hf-architecture-index.json', import.meta.url));
      if (!response.ok) throw new Error('Index unavailable');
      index = await response.json();
      const count = index.entries.length;
      if (!index.entries.some(entry => entry.id === supplemental.id)) index.entries.push(supplemental);
      const recorded = index.entries.filter(entry => coverage(entry.id) === 'pytorch').length;
      counter.textContent = index.version + ' · ' + count + ' registered model types · ' + recorded + ' PyTorch replays';

      form.hidden = false;
      render();
    } catch {
      summary.textContent = 'The architecture index could not load. Close and reopen it to retry.';
      index = undefined;
    } finally {
      loading = false;
    }
  }
  panel.addEventListener('toggle', load);
  if (location.hash === '#architecture-index') panel.open = true;
  load();
}
