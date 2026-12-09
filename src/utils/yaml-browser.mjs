/** Browser adapters for the shared codec; no second YAML implementation. */
import { loads, dumps, loadAll, dumpAll, YamlError } from './yaml-codec.mjs';

function dataValue(value, active = new Set(), depth = 0) {
  if (depth > 64) throw new YamlError('Data exceeds nesting limit');
  if (value === null || typeof value !== 'object') return value;
  if (active.has(value)) throw new YamlError('Cyclic data is unsupported');
  active.add(value);
  try {
    if (!Array.isArray(value) && ![Object.prototype, null].includes(Object.getPrototypeOf(value))) throw new YamlError('Plain data required');
    if (Array.isArray(value)) return value.map(item => {
      if (item === undefined) throw new YamlError('Undefined array item');
      return dataValue(item, active, depth + 1);
    });
    const result = Object.create(null);
    for (const key of Object.keys(value)) {
      const field = Object.getOwnPropertyDescriptor(value, key);
      if (!field || !Object.hasOwn(field, 'value')) throw new YamlError('Accessors are not data');
      // Optional properties historically omitted by browser request builders
      // stay absent; undefined array items are never changed to null.
      if (field.value !== undefined) result[key] = dataValue(field.value, active, depth + 1);
    }
    return result;
  } finally { active.delete(value); }
}

export function serialize(value, options = {}, indentation) {
  // Temporary call-signature compatibility for migrated display code. This
  // accepts no replacer function and never invokes a JSON encoder.
  if (options === null) options = { indent: indentation ?? 2 };
  if (!options || typeof options !== 'object') throw new TypeError('YAML options must be a mapping');
  return dumps(dataValue(value), options);
}
export function parse(value, options) {
  if (value === null) return null; // Missing localStorage entry.
  return loads(value, options);
}
export function equal(a, b) {
  if (Object.is(a, b)) return true;
  if (!a || !b || typeof a !== 'object' || typeof b !== 'object' || Array.isArray(a) !== Array.isArray(b)) return false;
  const keys = Object.keys(a);
  return keys.length === Object.keys(b).length && keys.every(key => Object.hasOwn(b, key) && equal(a[key], b[key]));
}
export const codec = Object.freeze({ loads, dumps, loadAll, dumpAll, YamlError, serialize, parse, equal });
