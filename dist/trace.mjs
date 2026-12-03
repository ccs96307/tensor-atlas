export const browserRuntime = Object.freeze({
  kind: 'browser-mini',
  engine: 'Tensor Atlas JavaScript',
  weights: 'deterministic random',
  tokenizer: 'UTF-8 bytes',
});

const limits = { rows: 12, columns: 16 };

function sample(view) {
  const rowCount = view.rows.length;
  const columns = view.rows[0].length;
  return {
    shape: view.dims,
    storedView: [rowCount, columns],
    values: view.rows.slice(0, limits.rows).map(row => Array.from(row.slice(0, limits.columns))),
    truncated: rowCount > limits.rows || columns > limits.columns,
  };
}

export function traceSnapshot(model, result, inputs) {
  return {
    format: 'tensor-atlas-trace',
    version: 1,
    model: { id: model.id, name: model.title, reference: model.reference },
    runtime: {
      ...browserRuntime,
      implementation: model.implementation,
      ...(model.revision ? { revision: model.revision } : {}),
    },
    inputs,
    tokens: result.ids,
    output: { nextTokens: result.top },
    limits,
    steps: model.steps.map(step => {
      const trace = result.trace[step.id];
      return {
        id: step.id,
        group: step.group,
        label: step.label,
        ...(step.line ? { reference: model.reference + '#L' + step.line } : {}),
        ...(trace.tokens ? { tokens: trace.tokens } : {}),
        ...(trace.attention ? { attention: { causal: trace.causal !== false } } : {}),
        ...(trace.routes ? { routes: trace.routes } : {}),
        ...sample(trace),
        ...(trace.variants ? { variants: trace.variants.map(view => ({ label: view.label, ...sample(view) })) } : {}),
      };
    }),
  };
}

export const maxTraceBytes = 4 * 1024 * 1024;
const isCount = (value, max) => Number.isInteger(value) && value > 0 && value <= max;
const isToken = id => Number.isInteger(id) && id >= 0 && id <= 260;
const isProbability = value => Number.isFinite(value) && value >= 0 && value <= 1;

function readView(view) {
  if (!Array.isArray(view?.shape) || view.shape.length === 0 || view.shape.length > 5 ||
      !view.shape.every(axis => isCount(axis, 32768)) ||
      !Array.isArray(view.storedView) || view.storedView.length !== 2 ||
      !view.storedView.every(axis => isCount(axis, 32768))) throw new Error('Invalid tensor dimensions.');
  const [rows, columns] = view.storedView;
  if (!Array.isArray(view.values) || view.values.length !== Math.min(rows, limits.rows) ||
      !view.values.every(row => Array.isArray(row) && row.length === Math.min(columns, limits.columns) && row.every(Number.isFinite))) {
    throw new Error('Invalid tensor sample.');
  }
  if (view.truncated !== (rows > limits.rows || columns > limits.columns)) throw new Error('Invalid tensor truncation metadata.');
  return { rows: view.values, dims: view.shape, storedView: view.storedView, truncated: view.truncated };
}

export function restoreSnapshot(models, snapshot) {
  if (snapshot?.format !== 'tensor-atlas-trace' || snapshot.version !== 1) throw new Error('Unsupported Tensor Atlas trace format or version.');
  const model = models.find(entry => entry.id === snapshot.model?.id);
  if (!model) throw new Error('This model is not supported by the explorer.');
  if (snapshot.runtime?.kind !== browserRuntime.kind) throw new Error('This trace runtime is not supported yet.');
  const inputs = snapshot.inputs;
  const encoder = new TextEncoder();
  const inputLimit = model.config.context - (model.config.bert ? 2 : 1);
  if (typeof inputs?.source !== 'string' || encoder.encode(inputs.source).length > inputLimit ||
      (model.config.seq2seq && (typeof inputs.decoderPrefix !== 'string' || encoder.encode(inputs.decoderPrefix).length >= model.config.context))) {
    throw new Error('Invalid trace inputs.');
  }
  const validTokens = tokens => Array.isArray(tokens) && tokens.length > 0 &&
    tokens.length <= model.config.context && tokens.every(isToken);
  if (!validTokens(snapshot.tokens)) throw new Error('Invalid trace tokens.');
  if (!Array.isArray(snapshot.steps) || snapshot.steps.length !== model.steps.length) throw new Error('Trace steps do not match this model.');

  const trace = {};
  for (const [index, step] of snapshot.steps.entries()) {
    const expected = model.steps[index];
    if (step?.id !== expected.id || step.group !== expected.group) throw new Error('Trace steps are missing or out of order.');
    const tensor = readView(step);
    if (step.variants !== undefined) {
      if (!Array.isArray(step.variants) || !isCount(step.variants.length, 8)) throw new Error('Invalid tensor variants.');
      const labels = new Set();
      tensor.variants = step.variants.map(view => {
        if (typeof view?.label !== 'string' || !view.label || view.label.length > 18 || labels.has(view.label)) throw new Error('Invalid tensor variant label.');
        labels.add(view.label);
        return { ...readView(view), label: view.label };
      });
    }
    if (step.tokens !== undefined) {
      if (!validTokens(step.tokens)) throw new Error('Invalid operation token data.');
      tensor.tokens = step.tokens;
    }
    if (step.attention !== undefined) {
      if (typeof step.attention?.causal !== 'boolean' || !tensor.variants ||
          tensor.variants.length !== model.config.heads ||
          tensor.variants.some(view => view.rows.some(row => row.some(value => !isProbability(value))))) throw new Error('Invalid attention data.');
      tensor.attention = true;
      tensor.causal = step.attention.causal;
    }
    if (step.routes !== undefined) {
      if (!model.config.experts || !Array.isArray(step.routes) || step.routes.length !== snapshot.tokens.length ||
          !step.routes.every(routes => Array.isArray(routes) && routes.length === 2 && routes.every(
            expert => Number.isInteger(expert?.id) && expert.id >= 0 && expert.id < model.config.experts && isProbability(expert.weight)))) {
        throw new Error('Invalid expert routing data.');
      }
      tensor.routes = step.routes;
    }
    trace[expected.id] = tensor;
  }

  const rankings = snapshot.output?.nextTokens;
  if (!Array.isArray(rankings) || rankings.length !== (model.config.bert ? 0 : 5) ||
      !rankings.every(item => isToken(item?.id) && isProbability(item.p))) throw new Error('Invalid output rankings.');
  return { model, inputs, trace, ids: snapshot.tokens, top: rankings.map(({ id, p }) => ({ id, p })) };
}
