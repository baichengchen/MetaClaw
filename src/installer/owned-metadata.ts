/** Installation-owned metadata lookup, with read-only historical JSON fallback. */
import fs from 'node:fs';
import path from 'node:path';
import { loads } from '../utils/yaml-codec.mjs';

export function ownedMetadataExists(filename: string): boolean {
  try { fs.lstatSync(filename); return true; }
  catch (error) { if ((error as NodeJS.ErrnoException).code === 'ENOENT') return false; throw error; }
}
export function ownedMetadataPath(directory: string, stem: string): string {
  if (!/^[a-z0-9-]+$/.test(stem)) throw new Error('Invalid owned metadata name.');
  const yaml = path.join(directory, stem + '.yaml');
  return ownedMetadataExists(yaml) ? yaml : path.join(directory, stem + '.json');
}
export function readOwnedMetadata(filename: string, maxBytes = 65536): Record<string, unknown> {
  const stat = fs.lstatSync(filename);
  if (!stat.isFile() || stat.isSymbolicLink() || stat.nlink !== 1 || stat.size > maxBytes) throw new Error('Invalid owned metadata file.');
  const value = loads(fs.readFileSync(filename), { maxBytes });
  if (!value || typeof value !== 'object' || Array.isArray(value)) throw new Error('Owned metadata must be a YAML mapping.');
  return value;
}
