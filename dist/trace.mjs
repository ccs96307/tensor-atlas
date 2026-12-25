import { gemma4Adapter, validateGemma4Trace } from './gemma4.mjs';
import { qwen3vlAdapter, qwen3vlVideoModel, qwen3vlVideoPrefix, validQwen3vlInputs, validateQwen3vlTrace } from './qwen3-vl.mjs';
import { gemma3Adapter, validGemma3Inputs, validateGemma3Trace } from './gemma3.mjs';
import { gemma2Adapter, validateGemma2Trace } from './gemma2.mjs';
import { validWindowSize } from './window-attention.mjs';
import { mistralAdapter, validateMistralTrace } from './mistral.mjs';
import { validatePinnedStep } from './pinned-tensors.mjs';
import { vitAdapter, validViTInputs, validateViTTrace } from './vit.mjs';
import { generationModel, validateGenerationTrace } from './kimi-k25-cache.mjs';
import { kimiAdapter, kimiVideoModel, validKimiMedia, validateKimiFusion, validateKimiStep } from './kimi-k25.mjs';
import { encoderAdapters, encoderCaptureStep } from './encoder-adapters.mjs';
import { capturedAdapters } from './captured-families.mjs';

export const browserRuntime = Object.freeze({
  kind: 'browser-mini',
  engine: 'Tensor Atlas JavaScript',
  weights: 'deterministic random',
  tokenizer: 'UTF-8 bytes',
});

export const pytorchRuntime = 'hf-llama-pytorch';
export const pytorchAdapters = {
  ...capturedAdapters,
  mistral: mistralAdapter,
  gemma2: gemma2Adapter,
  gemma3: gemma3Adapter,
  gemma4: gemma4Adapter,
  qwen3_vl: qwen3vlAdapter,
  vit: vitAdapter,
  kimi_k25: kimiAdapter,
  ...encoderAdapters,
  mixtral: {
    kind: 'hf-mixtral-pytorch', example: 'mixtral-pytorch', className: 'MixtralForCausalLM',
    sourceHash: '838bed5e11bc714189302bfcb872c7f715a569c2dcc90c6345a45eb4d326c8b0',
    lines: { embed: 506, 'layer-norm': 346, qkv: 265, rope: 270, attn: 228, post: 360, ffnorm: 364, router: 114, mlp: 365, out: 366, norm: 561, head: 765 },
    qkvLineOffsets: [0, 1, 2],
  },
  llama: {
    kind: pytorchRuntime, example: 'llama-pytorch', className: 'LlamaForCausalLM',
    sourceHash: '4b18e2aec9f94e1545a9abc5cdbd11cf3834b9df68402d16cb69415cc5fd4c50',
    lines: { embed: 405, 'layer-norm': 287, qkv: 231, rope: 236, attn: 185, post: 301, ffnorm: 305, mlp: 151, out: 307, norm: 458, head: 569 },
    qkvLineOffsets: [0, 1, 2],
  },
  gpt2: {
    kind: 'hf-gpt2-pytorch', example: 'gpt2-pytorch', className: 'GPT2LMHeadModel',
    sourceHash: '776a278b5bf1b67acbef97ca1011f1823b11315cf6827d1501df5f48de827a18',
    lines: { embed: 850, pos: 861, 'layer-norm': 403, qkv: 294, attn: 140, post: 415, ffnorm: 439, mlp: 440, out: 442, norm: 943, head: 1213 },
    qkvLineOffsets: [0, 0, 0],
    positionLine: 860,
  },
};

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

function readView(view, boolean = false, preview = limits, maxAxis = 32768) {
  if (!Array.isArray(view?.shape) || view.shape.length === 0 || view.shape.length > 5 ||
      !view.shape.every(axis => isCount(axis, maxAxis)) ||
      !Array.isArray(view.storedView) || view.storedView.length !== 2 ||
      !view.storedView.every(axis => isCount(axis, maxAxis))) throw new Error('Invalid tensor dimensions.');
  const [rows, columns] = view.storedView;
  if (!Array.isArray(view.values) || view.values.length !== Math.min(rows, preview.rows) ||
      !view.values.every(row => Array.isArray(row) && row.length === Math.min(columns, preview.columns) && row.every(boolean ? value => typeof value === 'boolean' : Number.isFinite))) {
    throw new Error('Invalid tensor sample.');
  }
  if (view.truncated !== (rows > preview.rows || columns > preview.columns)) throw new Error('Invalid tensor truncation metadata.');
  return { rows: view.values, dims: view.shape, storedView: view.storedView, truncated: view.truncated };
}

function readPyTorchView(raw, view, layout, line, dimensions, displayed) {
  if (raw.layout !== layout || raw.dtype !== (layout === 'tokens' ? 'int64' : 'float32') ||
      JSON.stringify(view.dims) !== JSON.stringify(dimensions) ||
      JSON.stringify(view.storedView) !== JSON.stringify(displayed) ||
      raw.capture?.kind !== (line === null ? 'input' : 'upstream') || raw.capture.line !== line) {
    throw new Error('Invalid PyTorch capture layout or provenance.');
  }
  return { capture: { line }, dtype: raw.dtype, layout: raw.layout };
}

function validatePyTorchStep(model, adapter, raw, tensor, length) {
  const operation = raw.id.replace(/^d?\d+-/, '');
  const { dimension, heads, kvHeads, vocab } = model.config;
  const headDim = dimension / heads;
  const line = adapter.lines[operation === 'norm' && raw.group !== 'output' ? 'layer-norm' : operation];
  if (operation === 'tokens') {
    if (!tensor.tokens) throw new Error('The PyTorch trace is missing its input token IDs.');
    Object.assign(tensor, readPyTorchView(raw, tensor, 'tokens', null, [1, length], [1, length]));
    return;
  }

  if (operation === 'qkv' || operation === 'rope') {
    const labels = operation === 'qkv' ? ['Q', 'K', 'V'] : ['Q', 'K'];
    if (tensor.variants?.length !== labels.length) throw new Error('The PyTorch trace is missing Q/K/V tensors.');
    const dims = count => [1, count, length, headDim];
    const view = count => [length, count * headDim];
    Object.assign(tensor, readPyTorchView(raw, tensor, 'heads', line, dims(heads), view(heads)));
    tensor.variants.forEach((variant, index) => {
      const count = index === 0 ? heads : kvHeads;
      if (variant.label !== labels[index]) throw new Error('Invalid PyTorch projection label.');
      Object.assign(variant, readPyTorchView(raw.variants[index], variant, 'heads',
        line + (operation === 'qkv' ? adapter.qkvLineOffsets[index] : 0), dims(count), view(count)));
    });
    return;
  }

  if (operation === 'attn') {
    if (!tensor.attention || !tensor.causal || tensor.variants.length !== heads) throw new Error('Invalid PyTorch attention tensors.');
    Object.assign(tensor, readPyTorchView(raw, tensor, 'attention', line, [1, heads, length, length], [length, length]));
    tensor.variants.forEach((variant, index) => {
      if (variant.label !== 'H' + (index + 1)) throw new Error('Invalid PyTorch attention head.');
      Object.assign(variant, readPyTorchView(raw.variants[index], variant, 'attention', line, [length, length], [length, length]));
    });
    return;
  }

  if (operation === 'router') {
    const width = model.config.experts;
    if (!tensor.routes) throw new Error('The PyTorch trace is missing its captured expert routes.');
    Object.assign(tensor, readPyTorchView(raw, tensor, 'matrix', line, [length, width], [length, width]));
    return;
  }
  const width = operation === 'head' ? vocab : dimension;
  const dimensions = [1, length, width], displayed = [length, width];
  Object.assign(tensor, readPyTorchView(raw, tensor, 'sequence', line, dimensions, displayed));
  if (operation === 'pos') {
    const labels = ['Combined', 'Position'];
    if (tensor.variants?.length !== labels.length || !tensor.variants.every((view, index) => view.label === labels[index])) {
      throw new Error('The PyTorch trace is missing position tensors.');
    }
    tensor.variants.forEach((variant, index) => {
      Object.assign(variant, readPyTorchView(raw.variants[index], variant, 'sequence',
        index === 0 ? line : adapter.positionLine, dimensions, displayed));
    });
  }
}

function validateCapturedFamilyStep(expected, raw, tensor, length) {
  const queryLength = expected.queryLength ?? length;
  const keyLength = expected.keyLength ?? queryLength;
  const verify = (data, view, provenance, variant = false) => {
    const tokens = provenance.length ?? queryLength;
    const attentionDisplay = shape => (variant ? shape.join() === [queryLength, keyLength].join() :
      shape.join() === [1, 4, queryLength, keyLength].join()) && [queryLength, keyLength];
    const dtype = provenance.dtype ?? (expected.layout === 'tokens' ? 'int64' : 'float32');
    if (data.layout !== expected.layout || data.dtype !== dtype || data.capture?.line !== provenance.line ||
        data.capture.kind !== (expected.layout === 'tokens' ? 'input' : 'upstream')) {
      throw new Error('Invalid captured tensor provenance.');
    }
    const shape = view.dims;
    const displays = {
      sequence: () => shape.length === 3 && shape[0] === 1 && shape[1] === tokens && [tokens, shape[2]],
      heads: () => shape.length === 4 && shape[0] === 1 && shape[2] === tokens && [tokens, shape[1] * shape[3]],
      attention: () => attentionDisplay(shape),
      bias: () => attentionDisplay(shape),
      matrix: () => shape.length === 2 && shape[0] === tokens && [tokens, shape[1]],
      tokens: () => shape.join() === [1, tokens].join() && [1, tokens],
    };
    const displayed = displays[expected.layout]();
    if (!displayed || displayed.join() !== view.storedView.join() ||
        (dtype === 'int64' && !view.rows.every(row => row.every(Number.isSafeInteger)))) {
      throw new Error('Invalid captured tensor layout.');
    }
    Object.assign(view, { capture: { line: provenance.line }, dtype, layout: expected.layout });
  };
  verify(raw, tensor, expected.captureVariants[0] ?? expected);
  if ((tensor.variants?.length ?? 0) !== expected.captureVariants.length ||
      (expected.layout === 'attention' && (!tensor.attention || tensor.causal !== (expected.causal ?? true)))) {
    throw new Error('Captured tensor variants are missing.');
  }
  expected.captureVariants.forEach((capture, i) => {
    const variant = tensor.variants[i];
    if (variant.label !== capture.label) throw new Error('Invalid captured tensor variant.');
    verify(raw.variants[i], variant, capture, true);
  });
  if (expected.layout === 'tokens' && !tensor.tokens) throw new Error('Captured input tokens are missing.');
}

function validPyTorchRuntime(runtime, adapter, cached) {
  return runtime.engine === 'PyTorch' &&
    typeof runtime.torchVersion === 'string' && /^2\.7\.1(?:\+[a-z0-9.]{1,24})?$/.test(runtime.torchVersion) &&
    runtime.transformersVersion === (adapter.transformersVersion ?? '4.53.3') && runtime.sourceSha256 === adapter.sourceHash &&
    (!adapter.textSourceHash || runtime.textSourceSha256 === adapter.textSourceHash) &&
    (!adapter.visionSourceHash || runtime.visionSourceSha256 === adapter.visionSourceHash) &&
    runtime.attentionBackend === 'eager' && runtime.device === 'cpu' && runtime.useCache === cached &&
    (!cached || (adapter.cacheSourceHash && runtime.cacheSourceSha256 === adapter.cacheSourceHash)) &&
    (adapter.pretrained ? runtime.weights === 'pretrained' && runtime.tokenizer === 'gemma4' &&
      runtime.checkpoint === 'google/gemma-4-E2B-it' && runtime.revision === adapter.revision &&
      runtime.checkpointSha256 === adapter.checkpointHash : runtime.weights === 'seeded-random' && runtime.tokenizer === (adapter.imageClassifier ? null : 'utf8-bytes') &&
    Number.isInteger(runtime.seed) && runtime.seed >= 0 && runtime.seed <= 2 ** 32 - 1);
}

export function restoreSnapshot(models, snapshot) {
  if (snapshot?.format !== 'tensor-atlas-trace' || snapshot.version !== 1) throw new Error('Unsupported Tensor Atlas trace format or version.');
  const registered = models.find(entry => entry.id === snapshot.model?.id);
  let model = registered?.id === 'kimi_k25' && snapshot.inputs?.video !== undefined ? kimiVideoModel : registered;
  if (!model) throw new Error('This model is not supported by the explorer.');
  const adapter = pytorchAdapters[model.id];
  const upstream = adapter && snapshot.runtime?.kind === adapter.kind;
  const cached = snapshot.generation !== undefined;
  if (upstream ? !validPyTorchRuntime(snapshot.runtime, adapter, cached) : cached || snapshot.runtime?.kind !== browserRuntime.kind || model.captureOnly) {
    throw new Error('This trace runtime or source version is not supported.');
  }
  const inputs = snapshot.inputs;
  const qwenVideo = model.id === 'qwen3_vl' && inputs?.video !== undefined;
  if (model.id === 'qwen3_vl' && !validQwen3vlInputs(inputs, qwenVideo)) throw new Error('Invalid trace inputs.');
  const videoPrefix = qwenVideo ? qwen3vlVideoPrefix(inputs.video) : null;
  if (qwenVideo) model = { ...qwen3vlVideoModel,
    config: { ...qwen3vlVideoModel.config, reservedTokens: videoPrefix.length } };

  const validToken = model.config.maxTokenId === undefined ? isToken :
    id => Number.isInteger(id) && id >= 0 && id <= model.config.maxTokenId;
  const encoder = new TextEncoder();
  const inputLimit = model.config.context - (model.config.reservedTokens ?? (model.config.bert ? 2 : 1));
  const imageClassifier = adapter?.imageClassifier;
  if (imageClassifier ? !validViTInputs(inputs, snapshot.tokens) :
    typeof inputs?.source !== 'string' || encoder.encode(inputs.source).length > inputLimit ||
    (adapter?.slidingWindow && !validWindowSize(inputs.slidingWindow)) ||
    (model.id === 'gemma3' && !validGemma3Inputs(inputs)) ||
    (model.id === 'kimi_k25' && !validKimiMedia(inputs, model.config.media)) ||
    (model.config.seq2seq && (typeof inputs.decoderPrefix !== 'string' || encoder.encode(inputs.decoderPrefix).length >= model.config.context))) {
    throw new Error('Invalid trace inputs.');
  }
  const validTokens = tokens => Array.isArray(tokens) && tokens.length > 0 &&
    tokens.length <= model.config.context && tokens.every(validToken);
  const decoderIds = model.config.seq2seq ? [2, ...Array.from(encoder.encode(inputs.decoderPrefix), byte => byte + 3)] : null;
  if (!imageClassifier) {
    if (!validTokens(snapshot.tokens)) throw new Error('Invalid trace tokens.');
    if (upstream && !adapter.pretrained) {
      const sourceBytes = Array.from(encoder.encode(inputs.source), byte => byte + 3);
      const expectedIds = videoPrefix ? [...videoPrefix, ...sourceBytes] : model.config.bert ? [259, ...sourceBytes, 260] :
        model.config.seq2seq ? [...sourceBytes, 1] :
          [0, ...(adapter.multimodal ? Array(model.config.reservedTokens - 1).fill(model.config.mediaToken) : []), ...sourceBytes];
      if (JSON.stringify(snapshot.tokens) !== JSON.stringify(expectedIds)) throw new Error('PyTorch input IDs do not match the recorded prompt.');
    }
  }
  const validRankings = rankings => Array.isArray(rankings) && rankings.length === (model.config.bert ? 0 : 5) &&
    rankings.every(item => validToken(item?.id) && isProbability(item.p));
  if (cached) model = generationModel(model, snapshot.generation, snapshot.tokens, validRankings);
  if (!Array.isArray(snapshot.steps) || snapshot.steps.length !== model.steps.length) throw new Error('Trace steps do not match this model.');

  const trace = {};
  for (const [index, step] of snapshot.steps.entries()) {
    const expected = model.steps[index];
    if (step?.id !== expected.id || step.group !== expected.group) throw new Error('Trace steps are missing or out of order.');
    const tensor = readView(step, adapter?.multimodal && expected.contract.dtype === 'bool', expected.contract?.preview, model.id === 'gemma4' && step.id === 'head' ? 262144 : 32768);
    if (step.variants !== undefined) {
      if (!Array.isArray(step.variants) || !isCount(step.variants.length, 8)) throw new Error('Invalid tensor variants.');
      const labels = new Set();
      tensor.variants = step.variants.map(view => {
        if (typeof view?.label !== 'string' || !view.label || view.label.length > 18 || labels.has(view.label)) throw new Error('Invalid tensor variant label.');
        labels.add(view.label);
        return { ...readView(view, false, expected.contract?.preview), label: view.label };
      });
    }
    if (step.tokens !== undefined) {
      if (!validTokens(step.tokens)) throw new Error('Invalid operation token data.');
      tensor.tokens = step.tokens;
    }
    if (step.attention !== undefined) {
      if (typeof step.attention?.causal !== 'boolean' || !tensor.variants ||
          tensor.variants.length !== (expected.contract?.attentionViews ?? model.config.heads) ||
          tensor.variants.some(view => view.rows.some(row => row.some(value => !isProbability(value))))) throw new Error('Invalid attention data.');
      tensor.attention = true;
      tensor.causal = step.attention.causal;
    }
    if (step.routes !== undefined) {
      if (!model.config.experts || !Array.isArray(step.routes) || step.routes.length !== (expected.queries ?? snapshot.tokens.length) ||
          !step.routes.every(routes => Array.isArray(routes) && routes.length === 2 && routes.every(
            expert => Number.isInteger(expert?.id) && expert.id >= 0 && expert.id < model.config.experts && Number.isFinite(expert.weight) && expert.weight >= 0 && expert.weight <= (adapter?.routeScale ?? 1)))) {
        throw new Error('Invalid expert routing data.');
      }
      tensor.routes = step.routes;
    }
    if (upstream) {
      if (imageClassifier || adapter.slidingWindow || adapter.pinnedTensors) validatePinnedStep(expected.contract, step, tensor, snapshot.tokens.length, model.title);
      else if (adapter.multimodal) validateKimiStep(expected, step, tensor, expected.queries ?? snapshot.tokens.length);
      else if (adapter.encoder) {
        const contract = encoderCaptureStep(model, expected, snapshot.tokens.length, decoderIds?.length);
        validateCapturedFamilyStep(contract, step, tensor, snapshot.tokens.length);
      } else if (model.captureOnly) validateCapturedFamilyStep(expected, step, tensor, snapshot.tokens.length);
      else validatePyTorchStep(model, adapter, step, tensor, snapshot.tokens.length);

      const ids = expected.round && expected.operation === 'tokens' ?
        [snapshot.generation.rounds[expected.round - 1].nextTokens[0].id] :
        step.id === 'tokens' ? snapshot.tokens : step.id === 'dec-tokens' ? decoderIds : null;
      if (ids && (JSON.stringify(tensor.tokens) !== JSON.stringify(ids) ||
          !tensor.rows[0].every((id, index) => id === ids[index]))) {
        throw new Error('The recorded input tensor does not match the trace tokens.');
      }
    }
    trace[expected.id] = tensor;
  }

  if (model.id === 'kimi_k25') validateKimiFusion(trace, inputs, snapshot.tokens, model.config);

  if (imageClassifier) {
    const classes = snapshot.output?.classes;
    validateViTTrace(trace, inputs, classes);
    return { model, inputs, trace, ids: [], top: classes.map(({ id, p }) => ({ id, p, label: 'Class ' + id })) };
  }
  if (model.id === 'mistral') validateMistralTrace(trace, inputs.slidingWindow);
  if (model.id === 'gemma4') validateGemma4Trace(trace, inputs, snapshot.tokens);
  if (model.id === 'gemma2') validateGemma2Trace(trace, inputs);
  if (model.id === 'gemma3') validateGemma3Trace(trace, inputs, snapshot.tokens);
  if (model.id === 'qwen3_vl') validateQwen3vlTrace(trace, inputs, snapshot.tokens);
  const rankings = snapshot.output?.nextTokens;
  if (!validRankings(rankings)) throw new Error('Invalid output rankings.');
  if (cached) validateGenerationTrace(trace, snapshot.generation, rankings, snapshot.tokens.length);
  return { model, inputs, trace, ids: snapshot.tokens, top: rankings.map(({ id, p }) => ({ id, p })),
    ...(cached ? { rounds: snapshot.generation.rounds } : {}) };
}
