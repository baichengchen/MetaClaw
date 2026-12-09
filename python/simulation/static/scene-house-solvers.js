/* Fixed coverage-engine boundary. Catalog presence is not execution readiness. */
(function (root, factory) {
  'use strict';
  const api = factory(root);
  if (typeof module === 'object' && module.exports) module.exports = api;
  root.MetaClawHouseSolvers = api;
})(typeof window !== 'undefined' ? window : globalThis, function (root) {
  'use strict';
  const descriptors = Object.freeze({
    sionna: Object.freeze({
      id: 'sionna', label: 'Sionna RT', adapterState: 'implemented',
      statusSchema: 'metaclaw.sionna-ris-status/1',
      jobSchema: 'metaclaw.sionna-ris-job/1',
      resultSchema: 'metaclaw.sionna-ris-result/1',
    }),
    'witwin-rayd': Object.freeze({
      id: 'witwin-rayd', label: 'WiTwin RayD', adapterState: 'implemented',
      statusSchema: 'metaclaw.witwin-ris-status/1',
      jobSchema: 'metaclaw.witwin-ris-job/1', resultSchema: 'metaclaw.witwin-ris-result/1',
    }),
  });
  const own = (value, key) => Object.prototype.hasOwnProperty.call(value, key);
  const object = value => value !== null && typeof value === 'object' && !Array.isArray(value);
  function get(id) {
    if (typeof id !== 'string' || !own(descriptors, id)) throw new Error('Unknown coverage solver: ' + String(id));
    return descriptors[id];
  }
  function parseCatalog(value) {
    if (!object(value) || value.schema !== 'metaclaw.coverage-solvers/1' || value.defaultSolverId !== 'sionna' || Object.keys(value).some(key => !['schema', 'defaultSolverId', 'solvers'].includes(key)) || !Array.isArray(value.solvers) || value.solvers.length !== 2) throw new Error('Coverage solver catalog has an unrecognized schema or solver list.');
    const seen = new Set();
    const solvers = value.solvers.map(entry => {
      if (!object(entry)) throw new Error('Coverage solver catalog contains an invalid descriptor.');
      const expected = get(entry.id);
      if (seen.has(entry.id)) throw new Error('Coverage solver catalog contains a duplicate solver: ' + entry.id);
      seen.add(entry.id);
      if (Object.keys(entry).length !== Object.keys(expected).length || Object.keys(expected).some(key => !own(entry, key) || entry[key] !== expected[key])) throw new Error('Coverage solver catalog metadata does not match the supported ' + entry.id + ' adapter.');
      return expected;
    });
    if (!seen.has('sionna') || !seen.has('witwin-rayd')) throw new Error('Coverage solver catalog is incomplete.');
    return Object.freeze({ schema: value.schema, defaultSolverId: value.defaultSolverId, solvers: Object.freeze(solvers) });
  }
  function checkStatus(id, status, context = {}) {
    const selected = get(id);
    if (!object(status) || status.schema !== selected.statusSchema) throw new Error('Selected ' + selected.label + ' connection returned an unrecognized service.');
    if (status.solverId !== undefined && status.solverId !== id) throw new Error('Selected coverage solver and returned solver identity differ.');
    if (id === 'witwin-rayd' && status.solverId !== id) throw new Error('WiTwin status is missing its exact solver identity.');
    if (status.ready !== true) throw new Error(typeof status.reason === 'string' && status.reason.trim() ? status.reason : selected.label+' service is unavailable');
    const { request, definition, jobId } = context;
    if (!object(request) || !object(definition) || !Number.isFinite(definition.frequencyHz)) throw new Error('Current house configuration is required to check the selected solver.');
    const preset=request.scenePreset;
    if (!['house_reference','city_reference'].includes(preset) || !Array.isArray(status.supportedScenePresets) || !status.supportedScenePresets.includes(preset)) throw new Error(status.houseUnavailableReason || 'Connected solver needs the selected scene update');
    const sourceHash=status.sceneGeometrySha256?.[preset] || (preset==='house_reference'?status.houseGeometrySha256:null);
    const expectedFormat=context.source_format || 'metaclaw.coverage-source/json/1';
    const reportedFormat=status.sceneSourceFormats?.[preset] || 'metaclaw.coverage-source/json/1';
    if (!['metaclaw.coverage-source/yaml/2','metaclaw.coverage-source/json/1'].includes(expectedFormat) || reportedFormat!==expectedFormat) throw new Error('Connected solver needs the selected coverage source format');
    if (!/^[a-f0-9]{64}$/.test(context.geometryHash || '') || sourceHash !== context.geometryHash) throw new Error('Connected solver geometry differs from this 3D scene; update the solver source');
    if ((own(request, 'frequencyHz') || own(request, 'risPlacement')) &&
        (!object(status.sceneConfigurations?.[preset]) && (status.houseConfiguration?.schema !== 'metaclaw.house-configuration/1' || status.houseConfiguration.movableRis !== true || !Array.isArray(status.houseConfiguration.frequencyHz) || !status.houseConfiguration.frequencyHz.includes(definition.frequencyHz)))) throw new Error('Connected solver needs the movable-RIS / frequency update');
    if (request.phaseDesign || preset==='city_reference') {
      const capability=status.sceneConfigurations?.[preset];
      if (capability?.schema!=='metaclaw.coverage-configuration/1'||capability.movableRis!==true||!capability.frequencyHz?.includes(definition.frequencyHz)||!capability.gridStepM?.includes(request.gridStepM)||!capability.phaseDesigns?.includes(request.phaseDesign)||!capability.angleLimitDeg?.includes(request.angleLimitDeg)) throw new Error('Connected solver needs the selected scene, closed-form phase and angle-limit update');
    }
    if (own(request, 'baselineModel') || own(request, 'maxReflectionDepth')) {
      // Mechanism selections are advertised per scene; an absent list means the
      // connected service predates them and cannot honour the request.
      const capability=status.sceneConfigurations?.[preset];
      if (own(request, 'baselineModel') && !capability?.baselineModels?.includes(request.baselineModel)) throw new Error('Connected solver does not implement the selected baseline model ('+request.baselineModel+') for this scene');
      if (own(request, 'maxReflectionDepth') && !capability?.maxReflectionDepth?.includes(request.maxReflectionDepth)) throw new Error('Connected solver does not accept the selected reflection depth ('+request.maxReflectionDepth+')');
    }
    if (status.activeJobId && status.activeJobId !== jobId) return Object.freeze({ ready: false, label: 'Solver is busy with another job' });
    if(id==='witwin-rayd') {
      const caps=status.capabilities,versions=status.native?.versions;
      if(status.evidenceModel!=='native_rt_plus_ideal_scalar_aperture'||caps?.nativeBaseline!==true||caps.nativeLegTracing!==true||caps.nativeProgrammableRis!==false||caps.idealAnalyticalRis!==true||versions?.['witwin-channel']!=='0.5.0'||versions?.['rayd-torch']!=='0.8.0'||versions?.witwin!=='0.4.0') throw new Error('WiTwin connection lacks the supported native baseline / ideal analytical aperture contract');
      const penetration=request.baselineModel==='wall_penetration_v1';
      if(penetration&&caps.analyticalWallPenetration!==true) throw new Error('WiTwin connection does not advertise the analytical wall-penetration baseline');
      return Object.freeze({ready:true,label:'WiTwin · GPU ready'});
    }
    const version = status.native?.versions?.sionna;
    if (typeof version !== 'string' || !/^\d+\.\d+\.\d+(?:[-+][A-Za-z0-9.-]+)?$/.test(version)) throw new Error('Native Sionna service did not report a valid version identity.');
    return Object.freeze({ ready: true, label: 'Sionna ' + version + ' · ready' });
  }
  function validateResult(id, data, request, baseDefinition, geometryHash, sourceFormat) {
    const selected = get(id);
    if(id==='witwin-rayd') {
      let contract=root.MetaClawWiTwinContract;
      if(!contract&&typeof require==='function')contract=require('./scene-witwin-contract.js');
      if(!contract||typeof contract.validateResult!=='function')throw new Error('WiTwin coverage result validator could not be loaded.');
      return contract.validateResult(data,request,baseDefinition,geometryHash,sourceFormat);
    }
    if (!object(data) || data.schema !== selected.resultSchema || (data.solverId !== undefined && data.solverId !== id)) throw new Error('Native result does not belong to the selected Sionna solver.');
    let contract = root.MetaClawHouseContract;
    if (!contract && typeof require === 'function') {
      const imported = require('./scene-house-contract.js');
      contract = typeof imported.validateResult === 'function' ? imported : root.MetaClawHouseContract;
    }
    if (!contract || typeof contract.validateResult !== 'function') throw new Error('The Sionna house result validator could not be loaded.');
    return contract.validateResult(data, request, baseDefinition, geometryHash,sourceFormat);
  }
  return Object.freeze({ parseCatalog, get, checkStatus, validateResult });
});
