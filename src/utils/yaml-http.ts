/** Bounded transport for owned HTTP APIs. External provider protocols stay separate. */
import { loads } from './yaml-codec.mjs';
import { serialize } from './yaml-browser.mjs';

export const YAML_MEDIA_TYPE = 'application/yaml';
export const YAML_CONTENT_TYPE = YAML_MEDIA_TYPE + '; charset=utf-8';
export const yamlBody = (value: unknown): string => serialize(value);

export function acceptsYaml(accept: string | undefined): boolean {
  if (!accept?.trim()) return true;
  let specificity = -1, quality = 0;
  for (const entry of accept.toLowerCase().split(',')) {
    const [media, ...parameters] = entry.trim().split(';').map(item => item.trim());
    const rank = media === YAML_MEDIA_TYPE ? 2 : media === 'application/*' ? 1 : media === '*/*' ? 0 : -1;
    if (rank < 0) continue;
    const qText = parameters.find(item => item.startsWith('q='))?.slice(2) ?? '1';
    const q = /^(?:0(?:\.\d{0,3})?|1(?:\.0{0,3})?)$/.test(qText) ? Number(qText) : 0;
    if (rank > specificity) { specificity = rank; quality = q; }
    else if (rank === specificity) quality = Math.max(quality, q);
  }
  return quality > 0;
}

export async function readYamlResponse(response: Response, maxBytes = 64 * 1024 * 1024): Promise<unknown> {
  if (response.headers.get('content-type')?.split(';', 1)[0].trim().toLowerCase() !== YAML_MEDIA_TYPE) {
    throw new Error('Owned runtime response must use application/yaml.');
  }
  if (!Number.isSafeInteger(maxBytes) || maxBytes < 1) throw new Error('Invalid response size bound.');
  const declared = response.headers.get('content-length');
  if (declared && (!/^\d+$/.test(declared) || Number(declared) > maxBytes)) throw new Error('Owned runtime response exceeds its size bound.');
  if (!response.body) throw new Error('Owned runtime response is empty.');
  const reader = response.body.getReader(), chunks: Uint8Array[] = [];
  let count = 0;
  try {
    while (true) {
      const next = await reader.read();
      if (next.done) break;
      count += next.value.byteLength;
      if (count > maxBytes) { await reader.cancel(); throw new Error('Owned runtime response exceeds its size bound.'); }
      chunks.push(next.value);
    }
  } finally { reader.releaseLock(); }
  const bytes = new Uint8Array(count); let offset = 0;
  for (const chunk of chunks) { bytes.set(chunk, offset); offset += chunk.byteLength; }
  return loads(bytes, { maxBytes });
}
