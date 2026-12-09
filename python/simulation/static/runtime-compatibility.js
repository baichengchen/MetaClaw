/* Shared by the runtime dashboard and Antenna Studio; no browser state required. */
(function (root) {
  'use strict';
  function timestamp(value) {
    if (typeof value !== 'string' || !/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{3})?Z$/.test(value)) return null;
    const result = Date.parse(value);
    const canonical = Number.isFinite(result) ? new Date(result).toISOString() : '';
    return (value.includes('.') ? canonical : canonical.replace('.000Z', 'Z')) === value ? result : null;
  }
  function assess(ui, hello) {
    const uiTime = timestamp(ui && ui.version);
    const minimum = timestamp(ui && ui.requiredRuntimeVersion);
    const runtimeTime = timestamp(hello && hello.releaseVersion);
    const capabilities = hello && Array.isArray(hello.capabilities)
      && hello.capabilities.every(value => typeof value === 'string' && /^[a-z][a-z0-9.-]{0,79}$/.test(value))
      ? [...new Set(hello.capabilities)] : null;
    const result = {
      state: 'disconnected', message: '', uiVersion: uiTime === null ? null : ui.version,
      runtimeVersion: runtimeTime === null ? null : hello.releaseVersion,
      minimumSatisfied: false, capabilities: capabilities || [],
    };
    if (!hello) return result;
    if (uiTime === null || minimum === null) return { ...result, state: 'refresh', message: 'This web UI is outdated. Refresh.' };
    if (runtimeTime === null || capabilities === null) return { ...result, state: 'upgrade', message: 'Upgrade runtime to report its version and supported features.' };
    result.minimumSatisfied = runtimeTime >= minimum;
    if (!result.minimumSatisfied) return { ...result, state: 'upgrade', message: 'Upgrade runtime. This web UI requires runtime ' + ui.requiredRuntimeVersion + ' or newer.' };
    // Release identities advance independently; only the declared minimum and
    // each feature's capabilities establish runtime compatibility.
    return { ...result, state: 'current' };
  }
  function featureError(ui, hello, feature) {
    const status = assess(ui, hello);
    if (status.state === 'disconnected') return 'Connect a MetaClaw runtime to use this feature.';
    if (!status.minimumSatisfied) return status.message;
    // Host features belong to the suite host alone; the Python runtime never has to provide them.
    const owner = [ui && ui.featureRequirements, ui && ui.hostFeatureRequirements]
      .find(group => group && Object.prototype.hasOwnProperty.call(group, feature));
    const requirements = owner ? owner[feature] : null;
    if (!Array.isArray(requirements) || !requirements.length || requirements.some(value => typeof value !== 'string')) {
      return 'This web UI has no requirements for this feature. Refresh.';
    }
    const missing = requirements.filter(value => !status.capabilities.includes(value));
    return missing.length ? 'Runtime capability unavailable: ' + missing.join(', ') + '. Install or enable the required runtime feature.' : null;
  }
  function featureForRequest(path, method) {
    if (typeof path !== 'string') return null;
    const verb = String(method || 'GET').toUpperCase();
    const pathname = path.split('?')[0];
    if (verb === 'GET' && pathname.startsWith('/api/antenna/archive/v1/')) return 'antennaArchive';
    if (verb !== 'POST') return null;
    if (/\/(?:cancel|stop)(?:\/)?$/.test(pathname)) return null;
    if (pathname.startsWith('/api/antenna/live/flexible/')) return 'antennaFlexible';
    if (pathname.startsWith('/api/antenna/live/workspace/')) return 'antennaWorkspace';
    if (pathname === '/api/antenna/live/witwin/studio/model-placement') return 'antennaModelPlacement';
    if (pathname.startsWith('/api/antenna/live/witwin/studio/')) return 'antennaStudio';
    if (pathname.startsWith('/api/antenna/live/witwin/')) return 'antennaWitwin';
    if (pathname.startsWith('/api/antenna/live/')) return 'antennaPngf';
    if (pathname === '/api/simulations/plan') return 'simulationPlan';
    if (pathname === '/api/designs/unit-cell' || pathname === '/api/filter/canonical-hfss') return 'nativeDesign';
    if (pathname.startsWith('/api/scene/native-ris/')) return 'risScene';
    if (pathname === '/api/calc') return 'rfCalculator';
    if (pathname === '/api/runtime/setup') return 'runtimeSetup';
    if (pathname === '/api/runtime/providers') return 'providerSetup';
    if (pathname.startsWith('/api/filter/studio/')) return 'filterStudio';
    return null;
  }
  root.MetaClawCompatibility = Object.freeze({ timestamp, assess, featureError, featureForRequest });
})(globalThis);
