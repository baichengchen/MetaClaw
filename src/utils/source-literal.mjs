/** JavaScript source generation only. Never use as an application data format. */
export function sourceLiteral(value, indent = 2) {
  const active = new Set();
  function quote(text) {
    return '"' + Array.from(text, (char) => {
      const point = char.codePointAt(0);
      if (char === '"' || char === '\\') return '\\' + char;
      if (point < 32 || point === 127 || char === '<' || char === '>' || char === '&'
          || point === 0x2028 || point === 0x2029 || point >= 0xd800 && point <= 0xdfff) {
        return '\\u' + point.toString(16).padStart(4, '0');
      }
      return char;
    }).join('') + '"';
  }
  function emit(item, depth) {
    if (depth > 64) throw new TypeError('Source literal nesting limit exceeded');
    if (item === null) return 'null';
    if (typeof item === 'string') return quote(item);
    if (typeof item === 'boolean') return String(item);
    if (typeof item === 'number' && Number.isFinite(item)) return Object.is(item, -0) ? '-0' : String(item);
    if (typeof item === 'bigint') return `${item}n`;
    if (typeof item !== 'object' || !item || (!Array.isArray(item) && Object.getPrototypeOf(item) !== Object.prototype)) {
      throw new TypeError('Unsupported source literal value');
    }
    if (active.has(item)) throw new TypeError('Cyclic source literal');
    active.add(item);
    try {
      const array = Array.isArray(item);
      const keys = array ? Array.from({ length: item.length }, (_, i) => i) : Object.keys(item);
      if (Object.getOwnPropertySymbols(item).length) throw new TypeError('Symbol properties are not supported');
      const rows = keys.map((key) => {
        const descriptor = Object.getOwnPropertyDescriptor(item, key);
        if (!descriptor || !('value' in descriptor)) throw new TypeError('Sparse arrays and getters are not supported');
        const prefix = array ? '' : `${key === '__proto__' ? '["__proto__"]' : quote(String(key))}: `;
        return prefix + emit(descriptor.value, depth + 1);
      });
      const open = array ? '[' : '{', close = array ? ']' : '}';
      if (!rows.length) return open + close;
      if (!indent) return open + rows.join(',') + close;
      return `${open}\n${' '.repeat((depth + 1) * indent)}${rows.join(',\n' + ' '.repeat((depth + 1) * indent))}\n${' '.repeat(depth * indent)}${close}`;
    } finally { active.delete(item); }
  }
  if (!Number.isInteger(indent) || indent < 0 || indent > 8) throw new TypeError('Source indent must be 0..8');
  return emit(value, 0);
}
