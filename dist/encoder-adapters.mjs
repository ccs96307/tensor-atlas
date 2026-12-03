export const encoderAdapters = {
  bert: {
    kind: 'hf-bert-pytorch', example: 'bert-pytorch', className: 'BertModel', encoder: true,
    sourceHash: '5a581f6f7b2d039ba54510c249074d368f30d097fa053e9e4ae473ac7e6a8b07',
  },
  t5: {
    kind: 'hf-t5-pytorch', example: 't5-pytorch', className: 'T5ForConditionalGeneration', encoder: true,
    sourceHash: '56f9a381cf359c0fb258536f5bc2a35177f000e3e6b9339a99bc07e5197059b0',
  },
};

const bertLines = { embed: 179, pos: 185, embednorm: 186, qkv: 258, attn: 302, post: 436, mlp: 520, out: 522, hidden: 1015 };
const t5Lines = {
  embed: 1001, memory: 1771, norm: 595, qkv: 491, bias: 552, attn: 555, post: 606,
  crossnorm: 631, 'cross-qkv': 491, 'cross-attn': 555, crosspost: 644, ffnorm: 341, mlp: 342, out: 343, head: 1821,
};

export function encoderCaptureStep(model, step, source, target) {
  const operation = step.id.replace(/^(?:[ed]\d+|dec)-/, '');
  const isDecoder = step.group === 'decoder-input' || /^d\d+$/.test(step.group) ||
    (model.id === 't5' && step.group === 'output');
  const queryLength = isDecoder ? target : source;
  const keyLength = operation.startsWith('cross-') ? source : queryLength;
  const line = operation === 'tokens' ? null : model.id === 'bert' ? bertLines[operation] :
    step.id === 'norm' ? 1146 : t5Lines[operation];
  let layout = 'sequence', captureVariants = [];
  if (operation === 'tokens') layout = 'tokens';
  if (operation.endsWith('qkv')) {
    layout = 'heads';
    const anchors = model.id === 'bert' ? [258, 255, 256] : [491, 509, 510];
    captureVariants = ['Q', 'K', 'V'].map((label, i) => ({
      label, line: anchors[i], length: i === 0 ? queryLength : keyLength,
    }));
  }
  if (operation.endsWith('attn') || operation === 'bias') {
    layout = operation === 'bias' ? 'bias' : 'attention';
    captureVariants = Array.from({ length: 4 }, (_, i) => ({ label: 'H' + (i + 1), line }));
  }
  if (model.id === 'bert' && operation === 'pos') {
    captureVariants = [{ label: 'Combined', line: 185 }, { label: 'Position', line: 184 }];
  }
  return { line, layout, captureVariants, queryLength, keyLength, causal: isDecoder && operation === 'attn' };
}
