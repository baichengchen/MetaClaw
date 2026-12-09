#!/usr/bin/env python3
"""Run offline videoGen tests with CPython 3.11.7 and optional worker API dependencies.

No environment is modified and no packages are installed or downloaded. When
--dependency-python is supplied, only the pinned aiohttp dependency subset is
copied into a temporary component directory and used by the test child process.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from types import SimpleNamespace
import runpy
protocol = SimpleNamespace(**runpy.run_path(str(Path(__file__).resolve().parents[1] / 'service' / 'data_protocol.py')))

ROOT = Path(__file__).resolve().parents[1]
DEPENDENCIES = {
    'aiohttp': ['aiohttp'], 'aiohappyeyeballs': ['aiohappyeyeballs'],
    'aiosignal': ['aiosignal'], 'attrs': ['attr', 'attrs'],
    'frozenlist': ['frozenlist'], 'multidict': ['multidict'],
    'propcache': ['propcache'], 'yarl': ['yarl'], 'idna': ['idna'],
    'typing-extensions': ['typing_extensions'],
}
PROBE = """
import importlib.util, platform, struct, sys
print(yaml_codec['dumps']({'version': list(sys.version_info[:3]),
                  'implementation': platform.python_implementation(),
                  'platform': sys.platform, 'bits': struct.calcsize('P') * 8,
                  'aiohttp': importlib.util.find_spec('aiohttp') is not None}))
"""
DEPENDENCY_PROBE = """
import importlib.metadata, importlib.util, sys
from pathlib import Path
result = []
for name, modules in yaml_codec['loads'](sys.argv[2]).items():
    distribution = importlib.metadata.distribution(name)
    paths = []
    for module in modules:
        spec = importlib.util.find_spec(module)
        if spec is None or not spec.origin:
            raise RuntimeError('Missing dependency module: ' + module)
        origin = Path(spec.origin).resolve()
        paths.append(str(origin.parent if spec.submodule_search_locations else origin))
    metadata_roots = {item.parts[0] for item in distribution.files or []
                      if item.parts and item.parts[0].endswith('.dist-info')}
    if len(metadata_roots) != 1:
        raise RuntimeError('Missing or ambiguous wheel metadata: ' + name)
    paths.append(str(Path(distribution.locate_file(next(iter(metadata_roots)))).resolve()))
    result.append({'name': name, 'version': distribution.version, 'paths': paths})
print(yaml_codec['dumps'](result))
"""


def inspect_python(executable, code, *arguments):
    completed = subprocess.run(protocol.probe_command(executable, code, *arguments),
                               check=True, text=True, capture_output=True, timeout=60)
    return protocol.yaml.loads(completed.stdout)


def copy_dependencies(executable, destination, runtime):
    worker = inspect_python(executable, PROBE)
    if (worker['implementation'] != 'CPython' or worker['version'][:2] != [3, 11]
            or worker['platform'] != runtime['platform'] or worker['bits'] != runtime['bits']):
        raise ValueError('Dependency Python must be a CPython 3.11 worker on the same platform and architecture')
    platform_name = {'win32': 'windows', 'linux': 'linux'}.get(runtime['platform'])
    if platform_name is None:
        raise ValueError('Only Windows and Linux worker dependencies have pinned package catalogs')
    manifest = protocol.read(ROOT / 'deploy' / f'packages-{platform_name}.yaml')
    expected = {item['name'].lower().replace('_', '-'): item['version'] for item in manifest}
    packages = inspect_python(executable, DEPENDENCY_PROBE, protocol.yaml.dumps(DEPENDENCIES))
    for package in packages:
        if package['version'] != expected[package['name']]:
            raise ValueError(f"Dependency {package['name']}=={package['version']} differs from pinned {expected[package['name']]}")
        for raw in package['paths']:
            source = Path(raw)
            target = destination / source.name
            if target.exists():
                raise ValueError(f'Duplicate dependency destination: {source.name}')
            if source.is_dir():
                shutil.copytree(source, target, ignore=shutil.ignore_patterns('__pycache__'))
            elif source.is_file():
                shutil.copyfile(source, target)
            else:
                raise ValueError(f'Dependency path is unavailable: {source.name}')
    print('API dependency versions match the worker package catalog; local installed bytes are not a wheel-hash attestation.', flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--python', type=Path, default=Path(sys.executable),
                        help='Configured CPython 3.11.7 interpreter; defaults to the current interpreter')
    parser.add_argument('--dependency-python', type=Path,
                        help='Existing local CPython 3.11 worker containing the pinned aiohttp dependencies')
    args = parser.parse_args(argv)
    try:
        runtime_python = args.python.expanduser().resolve()
        runtime = inspect_python(runtime_python, PROBE)
        if runtime['implementation'] != 'CPython' or runtime['version'] != [3, 11, 7]:
            raise ValueError('Repository runtime tests require configured CPython 3.11.7')
        temporary_root = (ROOT / 'tmp').resolve()
        temporary_root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='verify-tests-', dir=temporary_root) as directory:
            temporary = Path(directory).resolve()
            if not temporary.is_relative_to(temporary_root):
                raise ValueError('Temporary test directory escaped the component tmp boundary')
            env = dict(os.environ)
            env.pop('PYTHONPATH', None)
            env['PYTHONNOUSERSITE'] = '1'
            if args.dependency_python:
                dependency_path = temporary / 'dependencies'
                dependency_path.mkdir()
                copy_dependencies(args.dependency_python.expanduser().resolve(), dependency_path, runtime)
                env['PYTHONPATH'] = str(dependency_path)
            elif not runtime['aiohttp']:
                print('aiohttp is unavailable: API tests will be SKIPPED. Supply --dependency-python for complete API verification.', flush=True)
            print('Running offline videoGen tests with configured CPython 3.11.7.', flush=True)
            # Child termination unloads native extensions before temporary cleanup.
            completed = subprocess.run([
                str(runtime_python), '-m', 'pytest', '-q', '-rs',
                '--confcutdir=' + str(ROOT), '--basetemp=' + str(temporary / 'pytest'),
                '-o', 'cache_dir=' + str(temporary_root / 'pytest-cache'), str(ROOT / 'tests'),
            ], cwd=ROOT.parent, env=env)
            return completed.returncode
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        print(f'videoGen test verification: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
