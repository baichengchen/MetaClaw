import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { test } from 'node:test';
import { readYaml, writeYaml } from '../utils/yaml-file.mjs';
import { sourceLiteral } from '../utils/source-literal.mjs';

test('owned import/export preserves legacy data, refuses overwrite and leaves no partials', async () => {
  const directory = await fs.mkdtemp(path.join(os.tmpdir(), 'metaclaw-yaml-'));
  try {
    const input = path.join(directory, 'legacy.json'), output = path.join(directory, 'record.yaml');
    const original = '{"name":"Antenna","flags":[true,null],"number":1.25}';
    await fs.writeFile(input, original);
    const data = await readYaml(input);
    await writeYaml(output, data);
    assert.deepEqual(await readYaml(output), data);
    assert.match(await fs.readFile(output, 'utf8'), /^name: Antenna\n/);
    await assert.rejects(writeYaml(output, { replacement: true }), /destination exists/);
    await writeYaml(output, { replacement: true }, { overwrite: true });
    assert.deepEqual(await readYaml(output), { replacement: true });
    assert.equal(await fs.readFile(input, 'utf8'), original);
    await assert.rejects(readYaml(output, { maxBytes: 2 }), /bounded/);
    assert.ok((await fs.readdir(directory)).every(name => !name.endsWith('.partial')));
  } finally { await fs.rm(directory, { recursive: true, force: true }); }
});

test('source literal encodes code characters without running data or invoking getters', () => {
  assert.equal(sourceLiteral('</script>\n"\\', 0), '"\\u003c/script\\u003e\\u000a\\"\\\\"');
  assert.equal(sourceLiteral({ valid: [true, -0, null] }, 0), '{"valid": [true,-0,null]}');
  assert.throws(() => sourceLiteral({ get value() { throw new Error('executed'); } }), /getters/);
  assert.throws(() => sourceLiteral([Infinity]), /Unsupported/);
});
