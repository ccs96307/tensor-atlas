import { copyFile, mkdir, readdir, readFile, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { models } from '../dist/models.mjs';
import { pytorchAdapters } from '../dist/trace.mjs';

const [destination, revision] = process.argv.slice(2);
if (!destination || !/^[a-f0-9]{40}$/.test(revision ?? '')) {
  throw new Error('Usage: node scripts/build-pages.mjs <output directory> <40-character git SHA>');
}

const assetDirectory = 'assets/' + revision;
const baseUrl = new URL((process.env.PAGES_BASE_URL || 'https://ccs96307.github.io/tensor-atlas').replace(/\/$/, '') + '/');
const measurementId = process.env.GA4_MEASUREMENT_ID?.trim();
const verification = process.env.GOOGLE_SITE_VERIFICATION?.trim();
if (measurementId && !/^G-[A-Z0-9]+$/.test(measurementId)) throw new Error('GA4_MEASUREMENT_ID must be a G- measurement ID.');
if (verification && !/^[\w-]+$/.test(verification)) throw new Error('GOOGLE_SITE_VERIFICATION must be the content value of the HTML meta tag.');

const outputAssets = join(destination, assetDirectory);
const source = new URL('../dist/', import.meta.url);
const files = (await readdir(source)).filter(file => /\.(css|json|mjs|svg)$/.test(file));
const replayModels = models.filter(model => pytorchAdapters[model.id]);
const escape = value => String(value).replace(/[&<>"']/g, char => ({
  '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
})[char]);
const modelPath = model => 'models/' + model.id.replaceAll('_', '-') + '/';
const canonical = path => '<link rel="canonical" href="' + escape(new URL(path, baseUrl).href) + '">';

const analytics = measurementId ? `
  <script async src="https://www.googletagmanager.com/gtag/js?id=${measurementId}"></script>
  <script>
    window.dataLayer = window.dataLayer || [];
    window.gtag = function () { window.dataLayer.push(arguments); };
    window.gtag('js', new Date());
    const analyticsUrl = new URL(location.pathname, location.origin);
    const sourceParams = new URLSearchParams(location.search);
    for (const key of ['utm_source', 'utm_medium', 'utm_campaign', 'utm_id', 'utm_content', 'utm_term']) {
      if (sourceParams.has(key)) analyticsUrl.searchParams.set(key, sourceParams.get(key));
    }
    window.gtag('config', '${measurementId}', { page_location: analyticsUrl.href });
  </script>` : '';

const extraLabels = {
  'kimi_k25-video-pytorch': 'Video + text',
  'kimi_k25-cache-pytorch': 'Image + text KV cache',
  'kimi_k25-video-cache-pytorch': 'Video + text KV cache',
  'qwen3_vl-video-pytorch': 'Video + text',
};

function modelPage(model, head, examples) {
  const assets = '../../' + assetDirectory;
  const summary = model.description + ' Replay a recorded Hugging Face Transformers PyTorch forward pass.';
  const traceLink = example => escape('../../?' + new URLSearchParams({ model: model.id, example }) + '#explorer');
  const [primary, ...extras] = examples;
  return `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <meta name="description" content="${escape(summary)}">
  <meta name="theme-color" content="#0b0b13">
  <title>${escape(model.title)} architecture &amp; PyTorch trace · Tensor Atlas</title>
  ${head}
  <link rel="icon" href="${assets}/mark.svg" type="image/svg+xml">
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&amp;family=IBM+Plex+Mono:wght@400;500;600&amp;family=Space+Grotesk:wght@400;500;600;700&amp;display=swap" rel="stylesheet">
  <link rel="stylesheet" href="${assets}/style.css">
</head>
<body>
  <header class="topbar model-detail-topbar"><div class="top-inner">
    <a class="brand" href="../../"><img src="${assets}/mark.svg" alt="" width="31" height="31">Tensor<span>Atlas</span></a>
    <a href="../../#architecture-index">Architecture index</a>
  </div></header>
  <main class="page model-detail">
    <section class="hero model-detail-hero" aria-labelledby="title" style="--model-hue:${model.hue}">
      <div class="hero-content">
        <div class="eyebrow"><span></span>${escape(model.family.toUpperCase())}</div>
        <h1 id="title"><em>${escape(model.title)}</em></h1>
        <p>${escape(model.description)}</p>
        <div class="specs"><span>${escape(model.feature)}</span></div>
      </div>
    </section>
    <section class="panel model-replays" aria-labelledby="replays-title">
      <h2 id="replays-title">Replay the PyTorch trace</h2>
      <p>Step through the recorded forward pass and inspect tensor shapes and values in the data flow. ${model.id === 'gemma4' ? 'Recorded with Google’s pretrained Gemma 4 E2B IT weights, text only.' : 'This educational capture uses a small configuration with randomly initialized weights.'}</p>
      <div class="model-replay-actions">
        <a class="run" href="${traceLink(primary)}">${extras.length ? 'Replay image + text' : 'Open trace in explorer'}</a>
        ${extras.map(example => `<a class="repo" href="${traceLink(example)}">Replay ${escape(extraLabels[example] ?? example)}</a>`).join('\n        ')}
      </div>
      <a href="${escape(model.reference)}">Architecture source</a>
    </section>
    <p class="model-detail-back"><a href="../../#model-pages">Browse all models with replays</a></p>
  </main>
</body>
</html>
`;
}

await mkdir(outputAssets, { recursive: true });
await Promise.all(files.map(file => copyFile(new URL(file, source), join(outputAssets, file))));
const html = await readFile(new URL('index.html', source), 'utf8');
const verificationTag = verification ? '\n  <meta name="google-site-verification" content="' + verification + '">' : '';
const directory = `<details class="architecture-index replay-directory" id="model-pages" open>
      <summary><span><strong>Model pages with PyTorch replays</strong></span></summary>
      <ul class="replay-directory-list">
        ${replayModels.map(model => `<li><a href="./${modelPath(model)}">${escape(model.title)}</a></li>`).join('\n        ')}
      </ul>
    </details>`;
const rewritten = html
  .replace(/(?:href|src)="\.\/([^"/]+)"/g, (attribute, file) =>
    files.includes(file) ? attribute.replace('./' + file, './' + assetDirectory + '/' + file) : attribute)
  .replace('</head>', () => '  ' + canonical('') + verificationTag + analytics + '\n</head>')
  .replace('  </main>', () => '    ' + directory + '\n  </main>');
await writeFile(join(destination, 'index.html'), rewritten);

await Promise.all(replayModels.map(async model => {
  const { example, extraExamples = [] } = pytorchAdapters[model.id];
  const examples = [example, ...extraExamples];
  for (const key of examples) {
    if (!files.includes(key + '-example.json')) throw new Error('Missing bundled trace: ' + key);
  }
  const path = modelPath(model);
  const target = join(destination, path);
  await mkdir(target, { recursive: true });
  await writeFile(join(target, 'index.html'), modelPage(model, canonical(path) + analytics, examples));
}));

const sitemap = ['', ...replayModels.map(modelPath)]
  .map(path => '  <url><loc>' + escape(new URL(path, baseUrl).href) + '</loc></url>').join('\n');
await writeFile(join(destination, 'sitemap.xml'),
  '<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n' + sitemap + '\n</urlset>\n');
