import { describe, expect, it, vi } from 'vitest';
import { loads } from '../utils/yaml-codec.mjs';
import { acceptsYaml, readYamlResponse, yamlBody, YAML_CONTENT_TYPE } from '../utils/yaml-http.js';

const mocked = vi.hoisted(() => ({ fetch: vi.fn() }));
vi.mock('../utils/fetch-timeout.js', () => ({ fetchWithTimeout: mocked.fetch }));
import { MetaClawFlaskBridge } from '../metaclaw/flask-bridge.js';

describe('owned YAML HTTP boundary', () => {
  it('preserves nested native arguments, optional omission and scalar types without JSON repair', async () => {
    const body = { real: 0.5, complex: [[1, -2]], units: 'Hz', empty: null, flag: false, optional: undefined };
    const text = yamlBody(body);
    expect(loads(text)).toEqual({ real: 0.5, complex: [[1, -2]], units: 'Hz', empty: null, flag: false });
    expect(await readYamlResponse(new Response(text, { headers: { 'Content-Type': YAML_CONTENT_TYPE } }))).toEqual(loads(text));
    expect(() => yamlBody({ values: [undefined] })).toThrow(/Undefined/);
    expect(() => yamlBody({ number: Infinity })).toThrow();
  });

  it('rejects wrong media type, duplicate keys, invalid UTF-8 and oversized responses', async () => {
    await expect(readYamlResponse(new Response('{}', { headers: { 'Content-Type': 'application/json' } }))).rejects.toThrow(/application\/yaml/);
    for (const value of ['a: 1\na: 2\n', new Uint8Array([0xff])]) {
      await expect(readYamlResponse(new Response(value, { headers: { 'Content-Type': YAML_CONTENT_TYPE } }))).rejects.toThrow();
    }
    await expect(readYamlResponse(new Response('value: too long', { headers: { 'Content-Type': YAML_CONTENT_TYPE } }), 4)).rejects.toThrow(/size bound/);
  });

  it('honors explicit Accept exclusions before mutating dispatch', () => {
    for (const accept of [undefined, '*/*', 'application/yaml', 'text/html, application/*;q=0.5']) expect(acceptsYaml(accept)).toBe(true);
    for (const accept of ['application/json', 'application/yaml;q=0,*/*;q=1', 'application/*;q=0,*/*', 'application/yaml;q=invalid']) expect(acceptsYaml(accept)).toBe(false);
  });

  it('pairs bridge YAML posts, form actions and job reads while retaining owner headers and original fields', async () => {
    mocked.fetch.mockReset();
    const bridge = new MetaClawFlaskBridge({ scriptPath: 'unused.py', port: 48505, controlToken: 'test-owner-'.repeat(5) });
    const response = (value: unknown) => new Response(yamlBody(value), { headers: { 'Content-Type': YAML_CONTENT_TYPE } });
    mocked.fetch.mockResolvedValueOnce(response({ success: true, job_id: 'case-1' }));
    const overrides = { retained_identity: 'unchanged', complex: [[1, -0.25]], absolute: false };
    expect(await bridge.postSimulation({ engine: 'hfss_simir', skillKey: 'fixture', overrides })).toEqual({ jobId: 'case-1' });
    const first = mocked.fetch.mock.calls[0][1];
    expect(first.headers.Accept).toBe('application/yaml');
    expect(first.headers['Content-Type']).toBe(YAML_CONTENT_TYPE);
    expect(first.headers['X-MetaClaw-Control-Token']).toBe('test-owner-'.repeat(5));
    expect(loads(first.body)).toEqual({ engine: 'hfss_simir', skill_key: 'fixture', overrides });
    mocked.fetch.mockResolvedValueOnce(response({ success: true, job_id: 'case-2' }));
    await bridge.postAction('fixture', { value: 'a & b' });
    expect(mocked.fetch.mock.calls[1][1].headers['Content-Type']).toBe('application/x-www-form-urlencoded');
    expect(new URLSearchParams(mocked.fetch.mock.calls[1][1].body).get('value')).toBe('a & b');
    mocked.fetch.mockResolvedValueOnce(response({ status: 'success', logs: ['retained'], next_index: 1201, result: { binding: 'exact' } }));
    expect(await bridge.pollJob('case-1')).toMatchObject({ status: 'success', logs: ['retained'], result: { binding: 'exact' } });
    mocked.fetch.mockResolvedValueOnce(new Response('{}', { headers: { 'Content-Type': 'application/json' } }));
    await expect(bridge.getState()).rejects.toThrow(/application\/yaml/);
  });
});
