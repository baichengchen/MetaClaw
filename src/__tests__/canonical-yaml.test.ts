import { spawnSync } from 'node:child_process';
import path from 'node:path';
import { describe, expect, it } from 'vitest';
import { canonicalDataYaml, canonicalDataSha256 } from '../utils/canonical-yaml.js';
import { canonicalizeSimulationModel, type CanonicalSimulationModel } from '../agents/ir/canonical/contract.js';
import { loads, dumps } from '../utils/yaml-codec.mjs';

describe('versioned cross-language canonical YAML identity', () => {
  it('matches actual Python bytes for finite numeric, Unicode and structural vectors', () => {
    const vectors = [null, true, false, '铜 # quoted\n', [3, -0, 1e-7, 1e20, Number.MIN_VALUE],
      { '\uE000': 1, '😀': 2, a: '2026-09-20', z: { enabled: true, ports: [] } }, { integer: 2n ** 60n }];
    const source = 'import sys\nfrom metaclaw_core.yaml_io import loads\nfrom metaclaw_core.canonical_yaml import canonical_data_yaml\nsys.stdout.buffer.write(canonical_data_yaml(loads(sys.stdin.buffer.read()),"fixture").encode("utf-8"))';
    for (const value of vectors) {
      const result = spawnSync(process.execPath, ['scripts/run-python311.js', '-c', source], {
        cwd: path.resolve(import.meta.dirname, '../..'), input: dumps(value), encoding: 'utf8',
        env: { ...process.env, PYTHONPATH: path.resolve(import.meta.dirname, '../../python') }, maxBuffer: 1024 * 1024,
      });
      expect(result.status, result.stderr).toBe(0);
      expect(result.stdout).toBe(canonicalDataYaml(value, 'fixture'));
    }
  }, 20000);
  it('matches physical model normalization across all three Python projectors', () => {
    const source = [
      'import sys',
      'from test_canonical_gateway import _hfss_model, _comsol_model, _xfdtd_near_field_model',
      'from canonical_hfss_projection import canonicalize_canonical_v1',
      'from modules.comsol_canonical_projector import _canonicalize_model',
      'from modules.remcom_xfdtd_canonical_projection import _canonicalize_model_for_jcs',
      'from metaclaw_core.canonical_yaml import canonical_data_yaml',
      'from metaclaw_core.yaml_io import dumps',
      'pairs=[(_hfss_model(),canonicalize_canonical_v1),(_comsol_model(),_canonicalize_model),(_xfdtd_near_field_model(),_canonicalize_model_for_jcs)]',
      'sys.stdout.buffer.write(dumps([{"model":m,"preimage":canonical_data_yaml(f(m),"canonical-model")} for m,f in pairs]).encode("utf-8"))',
    ].join('\n');
    const repo = path.resolve(import.meta.dirname, '../..');
    const result = spawnSync(process.execPath, ['scripts/run-python311.js', '-c', source], {
      cwd: repo, encoding: 'utf8', maxBuffer: 4 * 1024 * 1024,
      env: { ...process.env, PYTHONPATH: [path.join(repo, 'python'), path.join(repo, 'python/simulation')].join(path.delimiter) },
    });
    expect(result.status, result.stderr).toBe(0);
    const fixtures = loads(result.stdout) as unknown as Array<{ model: CanonicalSimulationModel; preimage: string }>;
    expect(fixtures).toHaveLength(3);
    for (const { model, preimage } of fixtures) expect(canonicalDataYaml(canonicalizeSimulationModel(model), 'canonical-model')).toBe(preimage);
  }, 20000);
  it('has distinct type/domain/signed-zero identities without reinterpreting the payload', () => {
    expect(canonicalDataSha256(3, 'fixture')).not.toBe(canonicalDataSha256('3', 'fixture'));
    expect(canonicalDataSha256(-0, 'fixture')).not.toBe(canonicalDataSha256(0, 'fixture'));
    expect(canonicalDataSha256({}, 'fixture')).not.toBe(canonicalDataSha256({}, 'other'));
    expect(canonicalDataYaml({ b: 2, a: 1 }, 'fixture')).toBe(canonicalDataYaml({ a: 1, b: 2 }, 'fixture'));
    expect(canonicalDataYaml(2n ** 60n, 'fixture')).toBe(canonicalDataYaml(2 ** 60, 'fixture'));
  });
  it('rejects unsafe values before identity creation without executing getters', () => {
    let called = false;
    const accessor = Object.defineProperty({}, 'x', { enumerable: true, get: () => { called = true; return 3; } });
    const cyclic: unknown[] = []; cyclic.push(cyclic);
    for (const value of [NaN, Infinity, 9007199254740993n, undefined, new Date(), '\uD800', accessor, cyclic, Array(2)]) expect(() => canonicalDataYaml(value, 'fixture')).toThrow();
    expect(called).toBe(false);
    expect(() => canonicalDataYaml({}, 'invalid kind')).toThrow();
  });
});
