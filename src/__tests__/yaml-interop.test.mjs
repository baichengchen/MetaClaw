/** Run explicitly when the Python source tree is available; no third-party packages. */
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { test } from 'node:test';
import { dumps, dumpAll, loadAll } from '../utils/yaml-codec.mjs';

const root = fileURLToPath(new URL('../../', import.meta.url));
const python = process.env.METACLAW_PYTHON || 'python';
const script = `
import ast, math, pathlib, sys
sys.path.insert(0, 'python')
from metaclaw_core.yaml_io import load_all, dump_all, loads, dumps
tree = ast.parse(pathlib.Path('python/metaclaw_core/tests/test_yaml_io.py').read_text(encoding='utf8'))
data = next(ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == 'DATA' for target in node.targets))
incoming = load_all(sys.stdin.buffer.read())
assert incoming[0]['integer'] == 9007199254740993
assert math.copysign(1, incoming[0]['negative_zero']) == -1
assert incoming[0]['unicode'] == '铜 😀'
assert incoming[0]['blocks'] == ['one\\ntwo', 'one\\n', 'one\\n\\n', '\\n', '  \\n   \\n']
parts = [dump_all(incoming)]
for indent in range(1, 9):
    encoded = dumps(data, indent=indent)
    assert loads(encoded) == data
    parts.append('---\\n' + encoded)
sys.stdout.buffer.write(''.join(parts).encode('utf8'))
`;

test('Python and JavaScript exchange exact typed data, all indent widths and document streams', () => {
  const data = {
    integer: 9007199254740993n, negative_zero: -0, unicode: '铜 😀',
    '': 'empty key', "John's key": "don't split", path: 'D:\\MetaClaw\\Learning',
    url: 'https://metahz.ai/#result', blocks: ['one\ntwo', 'one\n', 'one\n\n', '\n', '  \n   \n'],
    nested: [[{ material: { name: 'copper' }, values: [1, true, null] }]],
  };
  for (let indent = 1; indent <= 8; indent++) {
    const input = dumpAll([data, null, 'first\nlast\n\n', { notes: '---\n...\n' }], { indent });
    const output = execFileSync(python, ['-c', script], { cwd: root, input, encoding: 'utf8', maxBuffer: 2 * 1024 * 1024 });
    const decoded = loadAll(output);
    assert.deepEqual(decoded.slice(0, 4), [data, null, 'first\nlast\n\n', { notes: '---\n...\n' }]);
    assert.equal(decoded.length, 12);
    const expected = decoded[4];
    assert.equal(expected.large_integer, 9007199254740993n);
    assert.ok(Object.is(expected.negative_zero, -0));
    assert.equal(expected.unicode, '天线 🛰 café');
    for (const item of decoded.slice(4)) assert.deepEqual(item, expected);
    // Round-trip the independent Python fixture through JS again.
    assert.deepEqual(loadAll('---\n' + dumps(expected)), [expected]);
  }
});
