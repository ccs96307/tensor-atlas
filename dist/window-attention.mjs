export const windowContext = 40;
const preview = { rows: windowContext, columns: windowContext };
const blocked = -3.4028234663852886e38;

export function windowDecoderViews(file, width, heads, kvHeads) {
  function view(layout, shape, display, line, dtype = 'float32') {
    return { layout, shape, display, line, file: line === null ? null : file, dtype };
  }
  const square = n => [n, n];
  return {
    tokens: view('tokens', n => [1, n], n => [1, n], null, 'int64'),
    sequence: (line, features = width) => view('sequence', n => [1, n, features], n => [n, features], line),
    splitHeads(labels, lines) {
      const variants = labels.map((label, i) => {
        const count = label === 'Q' ? heads : kvHeads;
        const depth = width / heads;
        return { label, ...view('heads', n => [1, count, n, depth], n => [n, count * depth], lines[i]) };
      });
      return { ...variants[0], variants };
    },
    mask: line => ({ ...view('mask', n => [1, 1, n, n], square, line), preview }),
    attention(line, probabilities = true) {
      const layout = probabilities ? 'attention' : 'attention-scores';
      return {
        ...view(layout, n => [1, heads, n, n], square, line), preview,
        ...(probabilities ? { causal: true } : {}),
        variants: Array.from({ length: heads }, (_, i) => ({ label: 'H' + (i + 1), ...view(layout, square, square, line) })),
      };
    },
  };
}

export function validWindowSize(window) {
  return Number.isInteger(window) && window >= 1 && window <= windowContext;
}

export function validateWindowLayer(mask, attention, window, title, visible = (query, key) => key <= query) {
  if (!mask.rows.every((row, query) => row.every((value, key) =>
    value === (visible(query, key) && (window === null || query - key < window) ? 0 : blocked)))) {
    throw new Error('Recorded ' + title + ' mask does not match its configured ' + (window === null ? 'causal mask.' : 'sliding window.'));
  }
  if (JSON.stringify(attention.rows) !== JSON.stringify(attention.variants[0].rows) ||
      !attention.variants.every(head => head.rows.every((row, query) =>
        row.every((weight, key) => mask.rows[query][key] === 0 ? weight > 0 : weight === 0) &&
        Math.abs(row.reduce((sum, value) => sum + value, 0) - 1) < 1e-5))) {
    throw new Error('Recorded ' + title + ' attention does not match the captured mask.');
  }
  mask.windowMask = mask.rows;
  attention.windowMask = mask.rows;
}
