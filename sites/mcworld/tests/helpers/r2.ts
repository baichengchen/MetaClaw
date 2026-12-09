// A Map-backed R2 subset: put, get (text, arrayBuffer), delete. Each call yields one
// macrotask first, as real R2 I/O does, so concurrent requests interleave here too.

import { macrotask } from './d1.ts';

type Stored = { bytes: Uint8Array; contentType: string | undefined; customMetadata?: Record<string, string> };

export class MemoryR2 {
  readonly objects = new Map<string, Stored>();
  failPuts = false;
  /** When set, only a put whose key matches fails (for example the thumbnail after the payload). */
  failPutOfKey: RegExp | null = null;
  puts = 0;

  async put(
    key: string,
    value: string | ArrayBuffer | Uint8Array,
    options?: { httpMetadata?: { contentType?: string }; customMetadata?: Record<string, string> },
  ): Promise<{ key: string }> {
    await macrotask();
    this.puts += 1;
    if (this.failPuts) throw new Error('R2 put failed (test)');
    if (this.failPutOfKey && this.failPutOfKey.test(key)) throw new Error(`R2 put of ${key} failed (test)`);
    const bytes =
      typeof value === 'string'
        ? new TextEncoder().encode(value)
        : value instanceof ArrayBuffer
          ? new Uint8Array(value.slice(0))
          : new Uint8Array(value);
    this.objects.set(key, { bytes, contentType: options?.httpMetadata?.contentType, customMetadata: options?.customMetadata });
    return { key };
  }

  async get(key: string): Promise<{ text(): Promise<string>; arrayBuffer(): Promise<ArrayBuffer>; customMetadata?: Record<string, string> } | null> {
    await macrotask();
    const stored = this.objects.get(key);
    if (!stored) return null;
    const copy = new Uint8Array(stored.bytes);
    return {
      customMetadata: stored.customMetadata,
      text: async () => new TextDecoder().decode(copy),
      arrayBuffer: async () => copy.buffer.slice(0) as ArrayBuffer,
    };
  }

  async delete(keys: string | string[]): Promise<void> {
    await macrotask();
    for (const key of Array.isArray(keys) ? keys : [keys]) this.objects.delete(key);
  }
}
