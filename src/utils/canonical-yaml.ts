/** Versioned identity preimages, not payload storage or a second YAML codec. */
import { createHash } from 'node:crypto';
import { dumps, type YamlValue } from './yaml-codec.mjs';

export const CANONICAL_DATA_BINDING = 'metaclaw.canonical-data-binding/2' as const;
const unicode = (value: string) => {
  if (Array.from(value).some(char => { const point = char.codePointAt(0)!; return point >= 0xD800 && point <= 0xDFFF; })) throw new Error('Canonical binding requires well-formed Unicode');
  return value;
};
const compareKeys = (a: string, b: string) => {
  const aa = Array.from(a, c => c.codePointAt(0)!), bb = Array.from(b, c => c.codePointAt(0)!);
  for (let i = 0; i < Math.min(aa.length, bb.length); i++) if (aa[i] !== bb[i]) return aa[i]! - bb[i]!;
  return aa.length - bb.length;
};

/** All numeric values bind exact binary64 bytes. Exactly representable integers
 * agree across languages; non-representable bigint/int input rejects. Signed
 * zero is preserved. A fully typed tree prevents string/map/number collisions. */
export function canonicalDataYaml(value: unknown, kind: string): string {
  if (!/^[a-z][a-z0-9_-]{0,95}$/.test(kind)) throw new Error('Invalid canonical binding kind');
  let nodes = 0;
  const active = new Set<object>();
  const encode = (item: unknown, depth: number): YamlValue => {
    if (depth > 64 || ++nodes > 16384) throw new Error('Canonical binding exceeds its data budget');
    if (item === null) return ['null'];
    if (typeof item === 'boolean') return ['boolean', item];
    if (typeof item === 'string') return ['string', unicode(item)];
    if (typeof item === 'number' || typeof item === 'bigint') {
      const n = Number(item);
      if (!Number.isFinite(n) || typeof item === 'bigint' && BigInt(n) !== item) throw new Error('Canonical binding requires exact finite binary64 values');
      const bytes = Buffer.alloc(8); bytes.writeDoubleBE(n);
      return ['binary64', bytes.toString('hex')];
    }
    if (!item || typeof item !== 'object') throw new Error('Unsupported canonical binding value');
    if (active.has(item)) throw new Error('Cyclic canonical binding');
    if (Object.getOwnPropertySymbols(item).length) throw new Error('Symbol keys are not canonical data');
    const proto = Object.getPrototypeOf(item);
    if (proto !== Object.prototype && proto !== null && !(Array.isArray(item) && proto === Array.prototype)) throw new Error('Canonical data must use plain mappings and arrays');
    active.add(item);
    try {
      const descriptors = Object.getOwnPropertyDescriptors(item);
      const get = (key: string) => {
        const descriptor = descriptors[key];
        if (!descriptor || !Object.hasOwn(descriptor, 'value')) throw new Error('Canonical binding cannot evaluate accessors');
        return encode(descriptor.value, depth + 1);
      };
      if (Array.isArray(item)) {
        if (Object.keys(item).length !== item.length) throw new Error('Sparse or decorated arrays are not canonical data');
        return ['list', Array.from({ length: item.length }, (_, i) => get(String(i)))];
      }
      return ['mapping', Object.keys(item).sort(compareKeys).map(key => {
        if (['__proto__', 'constructor', 'prototype'].includes(key)) throw new Error('Forbidden canonical mapping key');
        return [unicode(key), get(key)];
      })];
    } finally { active.delete(item); }
  };
  return dumps({ schema: CANONICAL_DATA_BINDING, kind, value: encode(value, 0) }, { sortKeys: true, maxDepth: 256, maxBytes: 16 * 1024 * 1024 });
}
export function canonicalDataSha256(value: unknown, kind: string): string {
  return createHash('sha256').update(canonicalDataYaml(value, kind), 'utf8').digest('hex');
}
