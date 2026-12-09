/** Bounded file import/export for canonical owned YAML documents. */
import fs from 'node:fs/promises';
import path from 'node:path';
import { isDeepStrictEqual } from 'node:util';
import { loads, dumps } from './yaml-codec.mjs';

export async function readYaml(file, limits = {}) {
  const maxBytes = limits.maxBytes ?? 16 * 1024 * 1024;
  const metadata = await fs.lstat(file);
  if (!metadata.isFile() || metadata.isSymbolicLink() || metadata.size > maxBytes) {
    throw new Error('YAML import requires a bounded regular file');
  }
  const handle = await fs.open(file, 'r');
  try {
    const data = Buffer.alloc(Math.min(maxBytes + 1, metadata.size + 1));
    let used = 0;
    while (used < data.length) {
      const result = await handle.read(data, used, data.length - used, null);
      if (!result.bytesRead) break;
      used += result.bytesRead;
    }
    if (used > maxBytes || used !== metadata.size) throw new Error('YAML import size changed or exceeded its bound');
    return loads(new TextDecoder('utf-8', { fatal: true }).decode(data.subarray(0, used)), limits);
  } finally { await handle.close(); }
}

export async function writeYaml(file, value, { overwrite = false, ...options } = {}) {
  if (!/\.ya?ml$/i.test(file)) throw new Error('YAML export requires .yaml or .yml');
  const text = dumps(value, options);
  if (!isDeepStrictEqual(loads(text, options), value)) throw new Error('YAML export changed the supplied data');
  try {
    const metadata = await fs.lstat(file);
    if (!overwrite || metadata.isSymbolicLink() || !metadata.isFile()) throw new Error('YAML destination exists or is not a regular file');
  } catch (error) { if (error.code !== 'ENOENT') throw error; }
  await fs.mkdir(path.dirname(file), { recursive: true });
  const temporary = `${file}.${process.pid}.${Date.now()}.${Math.random().toString(36).slice(2)}.partial`;
  const handle = await fs.open(temporary, 'wx', 0o600);
  try {
    try { await handle.writeFile(text, 'utf8'); await handle.sync(); }
    finally { await handle.close(); }
    if (overwrite) await fs.rename(temporary, file);
    else await fs.link(temporary, file);
  } finally { await fs.unlink(temporary).catch(error => { if (error.code !== 'ENOENT') throw error; }); }
  return file;
}
