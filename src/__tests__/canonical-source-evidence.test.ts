import { spawnSync } from 'node:child_process';
import path from 'node:path';
import { describe, it, expect } from 'vitest';
import { loads, dumps, type YamlValue } from '../utils/yaml-codec.mjs';
import { parseCanonicalSourceEvidence } from '../metaclaw/canonical-source-evidence.js';

function pythonFixture(): string {
  const source = [
    'from pathlib import Path',
    'import sys',
    'import canonical_skill_source_certification as c',
    'from metaclaw_core.yaml_io import dumps',
    'report={"schema_version":c.CERTIFICATION_SCHEMA_VERSION,"artifact_retention_mode":"normalized_inventory_only","entries":[]}',
    'for key in sorted(c.EXPECTED_KEYS):',
    ' compiler=c.CANONICAL_SKILL_COMPILERS[key]',
    ' report["entries"].append({"skill_key":key,"status":"expected_blocker" if key==c.EXPECTED_BLOCKER_KEY else "exact_source_generated","solver":compiler.solver,"projection_profile":compiler.projection_profile,"compiler_manifest_sha256":"a"*64,"canonical_model_sha256":"b"*64,"projector_source_test_sha256":"c"*64})',
    'c.verify_canonical_skill_source_certification=lambda _: {"report_core_sha256":"d"*64,"report_file_sha256":"e"*64}',
    'c._load_retained_report=lambda _: (report,b"fixture")',
    'payload=c.load_verified_canonical_skill_source_bindings(Path.cwd())',
    'payload["status"]="verified_bindings"',
    'sys.stdout.buffer.write(dumps(payload).encode("utf-8"))',
  ].join('\n');
  const repo = path.resolve(import.meta.dirname, '../..');
  const result = spawnSync(process.execPath, ['scripts/run-python311.js', '-c', source], {
    cwd: repo, encoding: 'utf8', maxBuffer: 1024 * 1024,
    env: { ...process.env, PYTHONPATH: [path.join(repo, 'python'), path.join(repo, 'python/simulation')].join(path.delimiter) },
  });
  expect(result.status, result.stderr).toBe(0);
  return result.stdout;
}

describe('canonical source certificate YAML v2 consumer', () => {
  it('parses actual Python binding projection with mocked verification, without certification execution', () => {
    const output = pythonFixture();
    const bindings = parseCanonicalSourceEvidence(output);
    expect(Object.keys(bindings)).toHaveLength(5);
    expect(bindings.hfss_canonical_nearfield).toMatchObject({ certificateSchema: 'metaclaw.canonical-skill-source-certification/2.0', modelBindingFormat: 'metaclaw.canonical-model-binding/2' });
    expect(bindings.comsol_canonical_farfield).toBeUndefined();
    const parsed = loads(output) as Record<string, YamlValue>;
    for (const changed of [
      { schema_version: 'metaclaw.canonical-skill-source-certification/1.0' },
      { model_binding_format: 'legacy-jcs-v1' }, { current_projector_source_regenerated: false },
      { status: 'blocked' }, { bindings: {} }, { extra: 'untrusted' },
    ]) expect(() => parseCanonicalSourceEvidence(dumps({ ...parsed, ...changed } as YamlValue))).toThrow();
    const records = parsed.bindings as Record<string, Record<string, YamlValue>>;
    records.hfss_canonical_nearfield.compiler_binding_format = 'legacy-jcs-v1';
    expect(() => parseCanonicalSourceEvidence(dumps(parsed))).toThrow(/binding version/);
  }, 15000);
  it('rejects duplicate keys and oversize or multi-document data', () => {
    for (const source of ['status: a\nstatus: b\n', 'a: 1\n---\na: 2\n', 'x'.repeat(1_048_577)]) expect(() => parseCanonicalSourceEvidence(source)).toThrow();
  });
});
