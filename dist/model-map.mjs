export function modelTopology(model) {
  const keys = model.groups.map(group => group.key);
  if (!model.config.seq2seq) {
    return { lanes: [{ label: model.config.bert ? 'Encoder path' : 'Decoder path', keys }], connection: null };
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
