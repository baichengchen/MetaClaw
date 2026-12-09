/** Canonical owned YAML -> primitive PowerShell carrier. No code generation. */
import { loads } from '../src/utils/yaml-codec.mjs';

function* frames(value) {
  if (value === null) yield 'N';
  else if (typeof value === 'boolean') yield value ? 'B1' : 'B0';
  else if (typeof value === 'number') yield `${Number.isInteger(value) ? 'I' : 'F'}${value}`;
  else if (typeof value === 'string') yield `S${Buffer.from(value, 'utf8').toString('base64')}`;
  else if (Array.isArray(value)) {
    yield `A${value.length}`;
    for (const item of value) yield* frames(item);
  } else {
    const entries = Object.entries(value);
    yield `M${entries.length}`;
    for (const [key, item] of entries) { yield* frames(key); yield* frames(item); }
  }
}

try {
  if (process.argv.slice(2).join(' ') !== 'decode') throw new Error('Expected decode action');
  const chunks = [];
  let bytes = 0;
  for await (const chunk of process.stdin) {
    bytes += chunk.length;
    if (bytes > 16 * 1024 * 1024) throw new Error('YAML document is too large');
    chunks.push(chunk);
  }
  const value = loads(new TextDecoder('utf-8', { fatal: true }).decode(Buffer.concat(chunks)));
  process.stdout.write(`metaclaw.powershell-data/1\n${Array.from(frames(value)).join('\n')}\n`);
} catch (error) {
  console.error(error.message);
  process.exitCode = 1;
}
