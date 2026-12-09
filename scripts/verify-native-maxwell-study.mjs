import { spawnSync } from 'node:child_process';
import { mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, statSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const filename = fileURLToPath(import.meta.url);
const repositoryRoot = path.resolve(path.dirname(filename), '..');
const historicalPythonVariable = 'METACLAW_NATIVE_MAXWELL_HISTORICAL_PYTHON';
// First pre-YAML revision with the reviewed clone-portable retained replay.
const historicalRevision = '07d9f806b86edf49ff7b10526f86871c58156d44';
const verifier = 'scripts/verify_native_maxwell_reassembly_study.py';
const historicalPaths = [
  'conftest.py', 'package.json', 'pytest.ini', 'python', 'scripts',
  'research/artifacts/native_maxwell_reassembly_study_2026-08-14-v2',
  'research/artifacts/observability_native_openems_v4',
];

const recordedRuntimeProbe = `
import platform
import sys

if platform.python_implementation() != 'CPython' or sys.version_info[:3] != (3, 13, 5):
    sys.exit('Historical Native Maxwell replay requires CPython 3.13.5.')

import numpy
import scipy

if numpy.__version__ != '2.1.3' or scipy.__version__ != '1.15.3':
    sys.exit('Historical Native Maxwell replay requires NumPy 2.1.3 and SciPy 1.15.3.')

for library in (numpy, scipy):
    dependencies = library.show_config(mode='dicts')['Build Dependencies']
    for dependency in ('blas', 'lapack'):
        binding = dependencies[dependency]
        if binding['name'] != 'mkl-sdl' or str(binding['version']) != '2023.1':
            sys.exit('Historical Native Maxwell replay requires the Intel MKL 2023.1 build.')
`;

function historicalTestArguments(source) {
  const manifest = JSON.parse(readFileSync(path.join(source, 'package.json'), 'utf8'));
  const commands = manifest.scripts?.['verify:native-maxwell-study']?.split(' && ');
  const pytest = commands?.[1]?.split(' ');
  if (commands?.length !== 2 || commands[0] !== `python ${verifier}`
      || pytest?.slice(0, 4).join(' ') !== 'python -m pytest -q'
      || pytest.length === 4
      || pytest.slice(4).some(argument => !/^python\/simulation\/test_[a-z_]+\.py$/.test(argument))) {
    throw new Error('The recorded Native Maxwell package command has an unexpected shape.');
  }
  return pytest.slice(1);
}

function recordedEnvironment(environment, interpreter) {
  const isolated = new Set(['PYTHONHOME', 'PYTHONPATH', 'PYTHONNOUSERSITE', 'PYTEST_ADDOPTS', 'PYTEST_PLUGINS']);
  const env = Object.fromEntries(Object.entries(environment).filter(([name]) => !isolated.has(name.toUpperCase())));
  const pathKey = Object.keys(env).find(name => name.toUpperCase() === 'PATH') ?? 'PATH';
  const directory = path.dirname(interpreter);
  env[pathKey] = [directory, path.join(directory, 'Library', 'bin'), path.join(directory, 'Scripts'), env[pathKey]]
    .filter(Boolean).join(path.delimiter);
  env.PYTHONNOUSERSITE = '1';
  return env;
}

export function verifyNativeMaxwellStudy(testArguments, {
  root = repositoryRoot,
  environment = process.env,
  spawn = spawnSync,
} = {}) {
  function run(command, args, cwd, env) {
    const result = spawn(command, args, { cwd, env, stdio: 'inherit', windowsHide: true });
    if (result.error) throw result.error;
    if (result.status === null) throw new Error(`Native Maxwell replay step terminated by ${result.signal}.`);
    return result.status;
  }

  function verify(command, prefix, args, cwd, env) {
    return run(command, [...prefix, verifier], cwd, env)
      || run(command, [...prefix, ...args], cwd, env);
  }

  if (!Object.hasOwn(environment, historicalPythonVariable)) {
    if (testArguments[0] !== '-m' || testArguments[1] !== 'pytest' || testArguments.length < 4) {
      throw new Error('Run the current Native Maxwell gate with npm run verify:native-maxwell-study.');
    }
    return verify(process.execPath, ['scripts/run-python311.js'], testArguments, root, environment);
  }

  const interpreter = environment[historicalPythonVariable].trim();
  if (!path.isAbsolute(interpreter) || !statSync(interpreter, { throwIfNoEntry: false })?.isFile()) {
    throw new Error(`${historicalPythonVariable} must name an absolute path to the recorded Python executable.`);
  }
  const env = recordedEnvironment(environment, interpreter);
  const probeStatus = run(interpreter, ['-I', '-c', recordedRuntimeProbe], root, env);
  if (probeStatus !== 0) return probeStatus;

  const tmp = path.join(root, 'tmp');
  mkdirSync(tmp, { recursive: true });
  const scratchParent = realpathSync(tmp);
  const scratch = mkdtempSync(path.join(scratchParent, 'nmx-'));
  try {
    const archive = path.join(scratch, 'source.tar');
    const source = path.join(scratch, 'source');
    mkdirSync(source);
    const archiveStatus = run('git', ['archive', '--format=tar', `--output=${archive}`,
      historicalRevision, '--', ...historicalPaths], root, { ...env, GIT_NO_REPLACE_OBJECTS: '1' });
    if (archiveStatus !== 0) return archiveStatus;
    const extractStatus = run('tar', ['-xf', archive, '-C', source], root, env);
    if (extractStatus !== 0) return extractStatus;
    const pytestTemp = path.join(scratch, 'pytest').split(path.sep).join('/');
    env.PYTEST_ADDOPTS = `--basetemp ${JSON.stringify(pytestTemp)}`;
    return verify(interpreter, [], historicalTestArguments(source), source, env);
  } finally {
    try {
      const resolved = realpathSync(scratch);
      if (resolved !== scratch || path.dirname(resolved) !== scratchParent) {
        throw new Error('The owned Native Maxwell scratch directory changed location.');
      }
      rmSync(resolved, { recursive: true, force: true, maxRetries: 2 });
    } catch (error) {
      console.error(`Native Maxwell replay scratch cleanup failed: ${error.message}`);
    }
  }
}

if (process.argv[1] && path.resolve(process.argv[1]) === filename) {
  try {
    process.exitCode = verifyNativeMaxwellStudy(process.argv.slice(2));
  } catch (error) {
    console.error(error.message);
    process.exitCode = 2;
  }
}
