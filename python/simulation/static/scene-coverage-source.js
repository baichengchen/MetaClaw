/* Exact format selection for current sources and immutable historical jobs. */
(function (root) {
  'use strict';
  const YAML = 'metaclaw.coverage-source/yaml/2';
  const LEGACY = 'metaclaw.coverage-source/json/1';
  const own = (value, key) => !!value && Object.prototype.hasOwnProperty.call(value, key);
  function file(preset, format = YAML) {
    if (!['house_reference', 'city_reference'].includes(preset)) throw new Error('Unknown coverage source preset');
    const stem = preset === 'city_reference' ? 'city-reference' : 'house-reference';
    if (format === YAML) return stem + '.yaml';
    if (format === LEGACY) return 'retained-v1/' + stem + '.json';
    throw new Error('Unknown coverage source format');
  }
  function resultFormat(result) {
    const sceneHas = own(result?.scene, 'source_format'), bindingHas = own(result?.binding, 'source_format');
    if (!sceneHas && !bindingHas) return LEGACY;
    if (!sceneHas || !bindingHas || result.scene.source_format !== YAML || result.binding.source_format !== YAML) throw new Error('Unknown or mixed coverage source binding');
    return YAML;
  }
  function boundFile(result, preset, expectedFormat) {
    const actualFormat=resultFormat(result);
    if (expectedFormat!==undefined && actualFormat!==expectedFormat) throw new Error('Result and displayed source formats differ');
    const opposite=file(preset,actualFormat===YAML?LEGACY:YAML).split('/').pop();
    if(own(result?.binding?.sourceSha256,opposite))throw new Error('Mixed current and historical coverage source identities');
    return file(preset, actualFormat).split('/').pop();
  }
  const api = Object.freeze({ YAML, LEGACY, file, resultFormat, boundFile });
  root.MetaClawCoverageSource = api;
  if (typeof module === 'object' && module.exports) module.exports = api;
})(typeof window !== 'undefined' ? window : globalThis);
