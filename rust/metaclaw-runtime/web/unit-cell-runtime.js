/* Installed original Unit Cell page: Rust capability and durable submission bridge. */
(function (root) {
  'use strict';
  const storageKey = 'metaclaw.unit-cell.pending-native/1';
  const canonical = value => JSON.stringify(value && typeof value === 'object'
    ? Array.isArray(value) ? value.map(item => JSON.parse(canonical(item)))
      : Object.fromEntries(Object.keys(value).sort().map(key => [key, JSON.parse(canonical(value[key]))])) : value);
  const yaml = () => root.MetaClawYaml;
  async function decode(response) {
    const data = yaml().parse(await response.text());
    if (!response.ok || data.success === false) throw Error(data.error || data.message || `Request failed (${response.status})`);
    return data;
  }
  async function request(url, body) {
    return decode(await root.fetch(url, body === undefined ? {} : {method: 'POST', headers: {'Content-Type': 'application/yaml'}, body: yaml().serialize(body)}));
  }
  function pending() {
    const raw = root.localStorage.getItem(storageKey);
    if (raw === null) return null;
    const value = yaml().parse(raw);
    if (value.schema !== storageKey || !/^[0-9a-f]{32}$/.test(value.client_request_id) || !value.native_request || typeof value.native_request !== 'object') throw Error('Saved native request is invalid; preserve it for recovery');
    return value;
  }
  async function capabilities() {
    const value = await request('/api/unit-cell/capabilities');
    if (value.schema !== 'metaclaw.unit-cell-runtime-capabilities/1' || value.builder !== true) throw Error(value.reason || 'Unit Cell builder is unavailable in this runtime');
    return value;
  }
  async function build(body) {
    await capabilities();
    return request('/api/designs/unit-cell', body);
  }
  async function native(nativeRequest) {
    let saved = pending();
    if (saved) {
      if (canonical(saved.native_request) !== canonical(nativeRequest)) throw Error(`Native request ${saved.client_request_id} has an unresolved submission for different inputs. Preserve its owner and recover it before another run.`);
      const recovered = await request('/api/designs/requests/' + saved.client_request_id);
      if (recovered.client_request_id !== saved.client_request_id || recovered.found !== true || recovered.job_id !== saved.client_request_id || canonical(recovered.native_request) !== canonical(saved.native_request)) throw Error(`Native request ${saved.client_request_id} remains unconfirmed. No new run was submitted.`);
      return {success: true, client_request_id: saved.client_request_id, job_id: recovered.job_id, recovered: true};
    }
    const admitted = await capabilities();
    if (admitted.native_ready !== true || admitted.supports_client_request_id !== true) throw Error((admitted.reasons || ['Native HFSS execution is not enabled']).join('; '));
    const bytes = new Uint8Array(16); root.crypto.getRandomValues(bytes);
    saved = {schema: storageKey, client_request_id: Array.from(bytes, b => b.toString(16).padStart(2, '0')).join(''), native_request: nativeRequest};
    const encoded = yaml().serialize(saved);
    root.localStorage.setItem(storageKey, encoded);
    if (root.localStorage.getItem(storageKey) !== encoded) throw Error('Cannot durably record native request; no run was submitted');
    const queued = await request('/api/simulations/run', {client_request_id: saved.client_request_id, native_request: saved.native_request});
    if (queued.client_request_id !== saved.client_request_id || queued.job_id !== saved.client_request_id) throw Error(`Native request ${saved.client_request_id} acknowledgment differs; its owner remains saved`);
    return queued;
  }
  function finished(jobId, status) {
    const saved = pending();
    if (saved && saved.client_request_id === jobId && ['completed', 'success', 'succeeded', 'error', 'failed', 'cancelled'].includes(status)) root.localStorage.removeItem(storageKey);
  }
  root.MetaClawUnitCellTransport = Object.freeze({build, native, finished});
})(window);
