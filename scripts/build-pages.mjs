import { copyFile, mkdir, readdir, readFile, writeFile } from 'node:fs/promises';
import { join } from 'node:path';

const [destination, revision] = process.argv.slice(2);
if (!destination || !/^[a-f0-9]{40}$/.test(revision ?? '')) {
  throw new Error('Usage: node scripts/build-pages.mjs <output directory> <40-character git SHA>');
}

const assetDirectory = 'assets/' + revision;
const outputAssets = join(destination, assetDirectory);
const source = new URL('../dist/', import.meta.url);
const files = (await readdir(source)).filter(file => /\.(css|json|mjs|svg)$/.test(file));
await mkdir(outputAssets, { recursive: true });
await Promise.all(files.map(file => copyFile(new URL(file, source), join(outputAssets, file))));
const html = await readFile(new URL('index.html', source), 'utf8');
const rewritten = html.replace(/(?:href|src)="\.\/([^"/]+)"/g, (attribute, file) =>
  files.includes(file) ? attribute.replace('./' + file, './' + assetDirectory + '/' + file) : attribute);
await writeFile(join(destination, 'index.html'), rewritten);
