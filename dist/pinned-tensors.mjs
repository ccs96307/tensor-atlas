const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);

export function validatePinnedStep(contract, raw, tensor, n, modelName, routes = false) {
  function verify(data, target, contract) {
    if (data.layout !== contract.layout || data.dtype !== contract.dtype ||
        !same(target.dims, contract.shape(n)) || !same(target.storedView, contract.display(n)) ||
        data.capture?.line !== contract.line || data.capture?.file !== contract.file ||
        data.capture?.kind !== (contract.kind ?? (contract.line === null ? 'input' : 'upstream')) ||
        (contract.dtype === 'bool' && !target.rows.every(row => row.every(value => typeof value === 'boolean'))) ||
        (contract.dtype === 'int64' && !target.rows.every(row => row.every(Number.isSafeInteger)))) {
      throw new Error('Invalid ' + modelName + ' tensor layout or provenance.');
    }
    Object.assign(target, { capture: { line: contract.line, file: contract.file, kind: data.capture.kind }, dtype: contract.dtype, layout: contract.layout });
  }
  verify(raw, tensor, contract);
  if ((tensor.variants?.length ?? 0) !== (contract.variants?.length ?? 0) ||
      (tensor.attention ? tensor.causal : undefined) !== contract.causal ||
      Boolean(tensor.routes) !== routes) {
    throw new Error('Invalid ' + modelName + ' tensor variants.');
  }
  contract.variants?.forEach((variant, index) => {
    if (tensor.variants[index].label !== variant.label) throw new Error('Invalid ' + modelName + ' tensor variant.');
    verify(raw.variants[index], tensor.variants[index], variant);
  });
}

export function validRgbImage(image, width, height) {
  return image?.width === width && image.height === height &&
    Array.isArray(image.rgb) && image.rgb.length === width * height * 3 &&
    image.rgb.every(value => Number.isInteger(value) && value >= 0 && value <= 255);
}
