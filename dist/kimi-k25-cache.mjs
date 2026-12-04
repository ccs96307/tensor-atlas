const cachePreview = { rows: 44, columns: 44 };
const dims = (shape, display) => ({ shape: () => shape, display: () => display });
const operations = {
  read: ['Read cached prefix', 'READ', '←', 'Read the compressed tensors stored by the previous forward pass for this decoder layer.'],
  write: ['Write new cache rows', 'WRITE', '+', 'The normalized KV latent and rotary key shown here are appended to the layer’s cache.'],
  reuse: ['Reuse cache in MLA', 'REUSE', '↻', 'These are the actual inputs to MLA expansion. The layer expands both the existing prefix and the newly appended rows for attention.'],
};
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
const prefix = round => round ? 'decode-' + round + '-' : '';

function cacheStep(group, action, rows, isDecode) {
  const [label, badge, glyph, copy] = operations[action];
  const file = action === 'reuse' ? 'text' : 'cache';
  const line = action === 'reuse' ? 448 : 136;
  const view = (width, line) => ({ ...dims([1, 1, rows, width], [rows, width]), dtype: 'float32', layout: 'cache', file, line });
  const latent = view(8, line);
  return {
    id: group + '-cache-' + action, group, label, badge, glyph, copy, tone: 'cache', cacheAction: action,
    contract: {
      ...latent, preview: cachePreview,
      variants: [
        { label: 'KV latent', ...latent },
        { label: 'Rotary key', ...view(4, file === 'cache' ? 137 : line) },
      ],
    },
    ...(action === 'write' && !isDecode ? { copy: 'Prefill starts with an empty cache and writes one row per input position, including media placeholders.' } : {}),
  };
}

function roundSteps(baseSteps, inputLength, round) {
  const isDecode = round > 0;
  const length = inputLength + round;
  const queries = isDecode ? 1 : inputLength;
  return baseSteps.flatMap(original => {
    if (isDecode && !['text', 'd1', 'd2', 'output'].includes(original.group)) return [];
    let step = original;
    if (isDecode && original.id === 'tokens') {
      step = { ...original, label: 'Feed back the generated token', copy: 'This single token was selected from the previous round’s logits and is the only token supplied to this forward pass.' };
    } else if (isDecode && original.id === 'embed') {
      step = { ...original, copy: 'Only the newly supplied token is embedded in this forward pass. Earlier positions are available through the cache.' };
    } else if (isDecode && /^d[12]-attn$/.test(original.id)) {
      const shape = [1, length];
      const contract = original.contract;
      step = { ...original, copy: 'The new query attends to all stored positions and its own position. The four heads share the same cache history.',
        contract: {
          ...contract, ...dims([1, 4, ...shape], shape), preview: cachePreview,
          variants: contract.variants.map(variant => ({ ...variant, ...dims(shape, shape) })),
        },
      };
    }
    const steps = [step];
    if (step.id === 'd1-kv') {
      steps.unshift({
        id: 'positions', group: 'd1', label: 'Position IDs', glyph: '#', badge: 'RoPE', tone: '',
        copy: 'The decoder offsets positions by the number of tokens already cached. Rotary embedding receives the recorded IDs.',
        contract: { ...dims([1, queries], [1, queries]), layout: 'matrix', dtype: 'int64', file: 'text', line: 590, preview: cachePreview },
      });
    }
    if (/^d[12]-kv$/.test(step.id)) {
      if (isDecode) steps.push(cacheStep(step.group, 'read', length - 1, true));
      steps.push(cacheStep(step.group, 'write', queries, isDecode), cacheStep(step.group, 'reuse', length, isDecode));
    }
    return steps.map(item => ({ ...item, operation: item.id, id: prefix(round) + item.id, round, queries }));
  });
}

export function generationModel(base, generation, tokens, validRankings) {
  const rounds = generation?.rounds;
  if (!Array.isArray(rounds) || rounds.length < 2 || rounds.length > 5 ||
      !rounds.every((round, i) => round?.cacheLength === tokens.length + i && validRankings(round.nextTokens) &&
        round.nextTokens.every((token, j, list) => token.id < 260 && (!j || list[j - 1].p >= token.p)) &&
        new Set(round.nextTokens.map(token => token.id)).size === round.nextTokens.length)) {
    throw new Error('Invalid Kimi K2.5 generation timeline.');
  }
  return {
    ...base,
    config: { ...base.config, cacheReplay: true },
    description: 'Replay a multimodal prefill and each following token. Inspect the exact compressed tensors read, appended, and reused by the decoder.',
    steps: rounds.flatMap((_, i) => roundSteps(base.steps, tokens.length, i)),
  };
}

export function validateGenerationTrace(trace, generation, rankings, initialLength) {
  const { rounds } = generation;
  for (const [index, round] of rounds.entries()) {
    const stem = prefix(index);
    const positions = index ? [round.cacheLength - 1] : Array.from({ length: initialLength }, (_, i) => i);
    if (!same(trace[stem + 'positions'].rows, [positions])) throw new Error('Invalid cached decoder positions.');
    for (const group of ['d1', 'd2']) {
      const views = action => trace[stem + group + '-cache-' + action].variants;
      const write = views('write');
      const reuse = views('reuse');
      const read = index ? views('read') : null;
      const previous = index ? trace[prefix(index - 1) + group + '-cache-reuse'].variants : null;
      if (index && read.some((view, i) => !same(view.rows, previous[i].rows))) {
        throw new Error('The cache read does not match the preceding forward pass.');
      }
      if (reuse.some((view, i) => !same(view.rows, [...(read?.[i].rows ?? []), ...write[i].rows]))) {
        throw new Error('The cache reused by MLA does not match the stored prefix plus appended rows.');
      }
    }
  }
  if (!same(rankings, rounds.at(-1).nextTokens)) throw new Error('The final rankings do not match the last decode round.');
}
