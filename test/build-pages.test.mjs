import assert from 'node:assert/strict';
import { execFile } from 'node:child_process';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { promisify } from 'node:util';
import { fileURLToPath } from 'node:url';
import { pytorchAdapters } from '../dist/trace.mjs';

const run = promisify(execFile);
const builder = fileURLToPath(new URL('../scripts/build-pages.mjs', import.meta.url));
const revision = 'a'.repeat(40);
const base = 'https://example.test/tensor-atlas/';
const buildEnv = { ...process.env, PAGES_BASE_URL: base, GA4_MEASUREMENT_ID: '', GOOGLE_SITE_VERIFICATION: '' };

async function build(t, overrides = {}) {
  const output = await mkdtemp(join(tmpdir(), 'tensor-atlas-pages-'));
  t.after(() => rm(output, { recursive: true, force: true }));
  await run(process.execPath, [builder, output, revision], { env: { ...buildEnv, ...overrides } });
  return file => readFile(join(output, file), 'utf8');
}

test('Pages publishes a canonical and working static entry for every bundled replay model', async t => {
  const read = await build(t);
  const [home, sitemap] = await Promise.all([read('index.html'), read('sitemap.xml')]);
  const locations = [...sitemap.matchAll(/<loc>(.*?)<\/loc>/g)].map(match => match[1]);
  assert.equal(locations.length, Object.keys(pytorchAdapters).length + 1);
  assert.equal(new Set(locations).size, locations.length);
  assert.equal(locations[0], base);
  assert(home.includes('href="' + base + '"'));
  assert(!home.includes('googletagmanager'));
  assert(!home.includes('google-site-verification'));
  for (const [id, adapter] of Object.entries(pytorchAdapters)) {
    const path = 'models/' + id.replaceAll('_', '-') + '/';
    assert(locations.includes(base + path));
    assert(home.includes('href="./' + path + '"'));
    const page = await read(path + 'index.html');
    assert(page.includes('href="' + base + path + '"'));
    assert(page.includes('../../assets/' + revision + '/style.css'));
    for (const example of [adapter.example, ...(adapter.extraExamples ?? [])]) {
      assert(page.includes('href="../../?model=' + id + '&amp;example=' + example + '#explorer"'));
      await read('assets/' + revision + '/' + example + '-example.json');
    }
  }
});

test('Google integration emits configured tags without loading analytics in unconfigured builds', async t => {
  const read = await build(t, { GA4_MEASUREMENT_ID: 'G-TEST123', GOOGLE_SITE_VERIFICATION: 'sample_tag-1' });
  const [home, model] = await Promise.all([read('index.html'), read('models/llama/index.html')]);
  assert(home.includes('<meta name="google-site-verification" content="sample_tag-1">'));
  assert(!model.includes('google-site-verification'));
  for (const page of [home, model]) {
    assert.equal(page.match(/www\.googletagmanager\.com\/gtag\/js\?id=G-TEST123/g)?.length, 1);
    assert(page.includes("window.gtag('config', 'G-TEST123'"));
  }
});
