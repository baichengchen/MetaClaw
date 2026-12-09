import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { verifyNativeMaxwellStudy } from '../verify-native-maxwell-study.mjs';

const repositoryRoot = fileURLToPath(new URL('../../', import.meta.url));
const historicalPythonVariable = 'METACLAW_NATIVE_MAXWELL_HISTORICAL_PYTHON';
const verifier = 'scripts/verify_native_maxwell_reassembly_study.py';
const currentTests = ['-m', 'pytest', '-q', 'python/simulation/test_current_native_maxwell.py'];
const historicalTests = ['-m', 'pytest', '-q', 'python/simulation/test_recorded_native_maxwell.py'];

function historicalFixture(t) {
  const parent = path.join(repositoryRoot, 'tmp');
  mkdirSync(parent, { recursive: true });
  const root = mkdtempSync(path.join(parent, 'nmx-route-test-'));
  t.after(() => rmSync(root, { recursive: true, force: true }));
  const interpreter = path.join(root, 'python.exe');
  writeFileSync(interpreter, 'interpreter fixture');
  return { root, interpreter };
}

test('current Native Maxwell gate keeps strict Python 3.11 and caller pytest arguments', () => {
  const calls = [];
  const exit = verifyNativeMaxwellStudy(currentTests, {
    environment: {},
    spawn(command, args) {
      calls.push([command, ...args]);
      return { status: calls.length === 1 ? 0 : 17 };
    },
  });
  assert.equal(exit, 17);
  assert.deepEqual(calls, [
    [process.execPath, 'scripts/run-python311.js', verifier],
    [process.execPath, 'scripts/run-python311.js', ...currentTests],
  ]);
});

test('a current verifier refusal stops before pytest', () => {
  const calls = [];
  const exit = verifyNativeMaxwellStudy(currentTests, {
    environment: {},
    spawn(command, args) {
      calls.push([command, ...args]);
      return { status: 9 };
    },
  });
  assert.equal(exit, 9);
  assert.deepEqual(calls, [[process.execPath, 'scripts/run-python311.js', verifier]]);
});

test('the current launcher requires its package test arguments', () => {
  assert.throws(() => verifyNativeMaxwellStudy([], {
    environment: {},
    spawn() { assert.fail('A missing package test list must not start Python.'); },
  }), /with npm run verify:native-maxwell-study/);
});

test('explicit historical replay uses the archived gate and owns its scratch', t => {
  const { root, interpreter } = historicalFixture(t);
  const calls = [];
  const exit = verifyNativeMaxwellStudy(currentTests, {
    root,
    environment: {
      [historicalPythonVariable]: interpreter,
      PYTHONPATH: 'ambient-python-path',
      PYTEST_ADDOPTS: '-k no_tests',
    },
    spawn(command, args, options) {
      calls.push({ command, args, ...options });
      if (command === 'tar') {
        writeFileSync(path.join(args[3], 'package.json'), JSON.stringify({ scripts: {
          'verify:native-maxwell-study': `python ${verifier} && python ${historicalTests.join(' ')}`,
        } }));
      }
      return { status: calls.length === 5 ? 13 : 0 };
    },
  });
  assert.equal(exit, 13);
  assert.deepEqual(calls.map(call => call.command), [interpreter, 'git', 'tar', interpreter, interpreter]);
  assert.deepEqual(calls[0].args.slice(0, 2), ['-I', '-c']);
  assert.match(calls[0].args[2], /mkl-sdl/);
  assert.equal(calls[1].args[0], 'archive');
  assert.ok(calls[1].args.includes('research/artifacts/native_maxwell_reassembly_study_2026-08-14-v2'));
  assert.ok(calls[1].args.includes('research/artifacts/observability_native_openems_v4'));
  assert.deepEqual(calls[3].args, [verifier]);
  assert.deepEqual(calls[4].args, historicalTests);
  assert.notEqual(calls[4].cwd, root);
  assert.equal(calls[4].env.PYTHONPATH, undefined);
  assert.match(calls[4].env.PYTEST_ADDOPTS, /^--basetemp /);
  assert.deepEqual(readdirSync(path.join(root, 'tmp')), []);
});

test('a configured invalid historical interpreter cannot fall back to the current gate', () => {
  assert.throws(() => verifyNativeMaxwellStudy(currentTests, {
    environment: { [historicalPythonVariable]: 'python-from-path' },
    spawn() { assert.fail('An interpreter must not launch for an invalid path.'); },
  }), /must name an absolute path/);
});

test('historical runtime mismatch propagates before archive or tests', t => {
  const { root, interpreter } = historicalFixture(t);
  const calls = [];
  const exit = verifyNativeMaxwellStudy(currentTests, {
    root,
    environment: { [historicalPythonVariable]: interpreter },
    spawn(command, args) {
      calls.push([command, ...args.slice(0, 2)]);
      return { status: 3 };
    },
  });
  assert.equal(exit, 3);
  assert.deepEqual(calls, [[interpreter, '-I', '-c']]);
  assert.deepEqual(readdirSync(root), ['python.exe']);
});
