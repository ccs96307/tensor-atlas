export function modelTopology(model, round = 0) {
  if (model.config.cacheReplay && round > 0) {
    return { lanes: [{ label: 'Single token · cached decoder', keys: ['text', 'd1', 'd2', 'output'] }], connection: null };
  }
  const keys = model.groups.map(group => group.key);
  if (model.config.multimodal) {
    const fusion = keys.indexOf('fusion');
    return {
      lanes: [
        { label: 'Vision path', keys: keys.slice(0, fusion).filter(key => key !== 'text') },
        { label: 'Text path', keys: ['text'] },
        { label: 'Fused sequence', keys: keys.slice(fusion) },
      ],
      connection: null,
    };
  }
  if (!model.config.seq2seq) {
    return { lanes: [{ label: model.config.imageClassifier ? 'Image classification path' : model.config.bert ? 'Encoder path' : 'Decoder path', keys }], connection: null };
  }
  const prefix = keys.indexOf('decoder-input');
  return {
    lanes: [
      { label: 'Source path', keys: keys.slice(0, prefix) },
      { label: 'Decoder prefix path', keys: keys.slice(prefix) },
    ],
    connection: {
      from: 'memory',
      steps: model.steps.filter(step => step.id.endsWith('-cross-attn')).map(step => step.id),
    },
  };
}
