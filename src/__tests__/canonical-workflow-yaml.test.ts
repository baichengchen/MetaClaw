import { createHash } from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import { CanonicalWorkflowArtifactStore, canonicalWorkflowYaml, CANONICAL_WORKFLOW_ARTIFACT_SCHEMA, CANONICAL_WORKFLOW_BINDING_SCHEMA } from '../metaclaw/canonical-workflow.js';
import { legacyCanonicalWorkflowJson } from '../metaclaw/canonical-workflow-legacy.js';
import { loads, dumps } from '../utils/yaml-codec.mjs';

const roots: string[] = [];
const workflow = `wf_${'a'.repeat(32)}`;
const task = { id: 'construct', action: 'canonical_model_construct', params: {}, depends_on: [] };
const sha = (text: string) => createHash('sha256').update(text).digest('hex');
afterEach(() => { for (const root of roots.splice(0)) fs.rmSync(root, { recursive: true, force: true }); });
function setup(maxArtifactsPerWorkflow = 32) {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'metaclaw-workflow-yaml-')); roots.push(root);
  fs.mkdirSync(path.join(root, workflow));
  return { root, store: new CanonicalWorkflowArtifactStore(root, { maxArtifactsPerWorkflow }), file: (suffix: string) => path.join(root, workflow, `construct.${suffix}`) };
}
function legacyBytes() {
  const payload = { physical_schema: 'unchanged-v1', parameters: { radius: 3 }, solver_completed: false };
  const base = { schema_version: 'metaclaw.canonical-workflow-artifact/1.0', workflow_id: workflow,
    task_id: task.id, producer: task.action, kind: 'canonical_model', created_at: '2026-01-01T00:00:00.000Z', parents: [],
    payload_sha256: sha(legacyCanonicalWorkflowJson(payload)), payload };
  return `${legacyCanonicalWorkflowJson({ ...base, artifact_sha256: sha(legacyCanonicalWorkflowJson(base)) })}\n`;
}

describe('canonical workflow owned YAML/2 storage', () => {
  it('creates readable, versioned YAML with deterministic domain-separated identity and no JSON file', async () => {
    const { store, file } = setup();
    const payload = { physical_schema: 'unchanged-v1', note: '铜\nsecond line\n', negativeZero: -0 };
    const saved = await store.put(workflow, task, 'canonical_model', payload, []);
    expect(saved).toMatchObject({ schema_version: CANONICAL_WORKFLOW_ARTIFACT_SCHEMA, binding_format: CANONICAL_WORKFLOW_BINDING_SCHEMA, data_format: 'yaml/1' });
    const text = fs.readFileSync(file('yaml'), 'utf8');
    expect(text).not.toMatch(/^\s*\{/);
    expect(text).toContain('physical_schema: unchanged-v1');
    expect(fs.existsSync(file('json'))).toBe(false);
    const read = await store.read(workflow, task.id);
    expect(read).toEqual(saved);
    expect(Object.is((read.payload as typeof payload).negativeZero, -0)).toBe(true);
    expect(saved.payload_sha256).toBe(sha(canonicalWorkflowYaml({ schema: CANONICAL_WORKFLOW_BINDING_SCHEMA, kind: 'payload', value: payload })));
    expect(canonicalWorkflowYaml({ z: 2, a: 1 })).toBe(canonicalWorkflowYaml({ a: 1, z: 2 }));
  });

  it('reads original v1 JSON without rewriting or changing its identity', async () => {
    const { store, file } = setup(); const text = legacyBytes(); fs.writeFileSync(file('json'), text);
    const result = await store.read(workflow, task.id);
    expect(result.schema_version).toBe('metaclaw.canonical-workflow-artifact/1.0');
    expect(result).not.toHaveProperty('data_format');
    expect(fs.readFileSync(file('json'), 'utf8')).toBe(text);
    expect(fs.existsSync(file('yaml'))).toBe(false);
  });

  it('does not replace an existing historical or current task identity', async () => {
    const old = setup(); fs.writeFileSync(old.file('json'), legacyBytes());
    await expect(old.store.put(workflow, task, 'canonical_model', { changed: true }, [])).rejects.toThrow('retained legacy');
    expect(fs.existsSync(old.file('yaml'))).toBe(false);
    const current = setup(); await current.store.put(workflow, task, 'canonical_model', { first: true }, []);
    await expect(current.store.put(workflow, task, 'canonical_model', { changed: true }, [])).rejects.toMatchObject({ code: 'EEXIST' });
    expect((await current.store.read(workflow, task.id)).payload).toEqual({ first: true });
  });

  it('never falls back from present malformed or unknown-version YAML to old JSON', async () => {
    const { store, file } = setup(); fs.writeFileSync(file('json'), legacyBytes());
    for (const text of ['schema_version: a\nschema_version: b\n', '---\na: 1\n---\na: 2\n', legacyBytes()]) {
      fs.writeFileSync(file('yaml'), text);
      await expect(store.read(workflow, task.id)).rejects.toThrow();
      expect(fs.readFileSync(file('json'), 'utf8')).toBe(legacyBytes());
    }
  });

  it('counts both retained and current artifacts toward the existing quota', async () => {
    const { store, file } = setup(1); fs.writeFileSync(file('json'), legacyBytes());
    await expect(store.put(workflow, { ...task, id: 'other' }, 'canonical_model', {}, [])).rejects.toThrow('quota');
  });

  it('rejects stale YAML envelope identities rather than silently normalizing edited values', async () => {
    const { store, file } = setup(); await store.put(workflow, task, 'canonical_model', { value: 3 }, []);
    const saved = loads(fs.readFileSync(file('yaml'), 'utf8')) as Record<string, unknown>;
    for (const patch of [{ payload: { value: 4 } }, { binding_format: 'legacy-json-v1' }, { schema_version: 'metaclaw.canonical-workflow-artifact/1.0' }]) {
      fs.writeFileSync(file('yaml'), dumps({ ...saved, ...patch } as Parameters<typeof dumps>[0]));
      await expect(store.read(workflow, task.id)).rejects.toThrow();
    }
  });

  it('rejects accessors, undefined, custom objects and sparse arrays before serialization', () => {
    let invoked = false;
    const accessor = Object.defineProperty({}, 'value', { enumerable: true, get: () => { invoked = true; return 1; } });
    for (const value of [accessor, { value: undefined }, new Date(), Array(2), { value: NaN }]) expect(() => canonicalWorkflowYaml(value)).toThrow();
    expect(invoked).toBe(false);
  });

  it('keeps durable authorization consumption across the storage format change', async () => {
    const { store, root } = setup();
    const authorization = { authorized: true as const, solver: 'hfss', project_artifact_sha256: 'b'.repeat(64), preflight_artifact_sha256: 'c'.repeat(64),
      nonce: 'historical_nonce_12345678', expires_at: '2099-01-01T00:00:00.000Z', authorized_by: 'interactive_user' as const };
    const filename = path.join(root, workflow, `.solve-authorization-${sha(authorization.nonce)}.used`);
    fs.writeFileSync(filename, '{"retained":true}\n');
    await expect(store.consumeSolveAuthorization(workflow, authorization)).rejects.toThrow('already consumed');
    expect(fs.readFileSync(filename, 'utf8')).toBe('{"retained":true}\n');
    await store.consumeSolveAuthorization(workflow, { ...authorization, nonce: 'fresh_nonce_123456789' });
    const fresh = path.join(root, workflow, `.solve-authorization-${sha('fresh_nonce_123456789')}.used`);
    expect(loads(fs.readFileSync(fresh, 'utf8'))).toMatchObject({ schema: 'metaclaw.canonical-solve-authorization-use/2.0', data_format: 'yaml/1' });
  });
});
