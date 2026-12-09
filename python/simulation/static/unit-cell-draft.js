/* Browser-only hollow-cell geometry. Mirrors the canonical design_builder geometry;
 * this module neither prepares a native request nor calculates an RF response. */
(function (root, factory) {
  'use strict';
  const api = factory();
  if (typeof module === 'object' && module.exports) module.exports = api;
  root.MetaClawUnitCellDraft = api;
})(typeof window !== 'undefined' ? window : globalThis, function () {
  'use strict';
  function build(input) {
    const fields = ['frequency_ghz', 'edge_lambda', 'void_lambda', 'pitch_lambda', 'material_name', 'eps_r', 'loss_tangent', 'sweep_points'];
    if (!input || typeof input !== 'object' || Array.isArray(input) || Object.keys(input).some(key => !fields.includes(key))) throw Error('Unknown unit-cell draft field');
    const request = {...input, sweep_points: input.sweep_points ?? 21};
    const ranges = {frequency_ghz: [1, 100], edge_lambda: [.05, .9], void_lambda: [.001, .89], pitch_lambda: [.05, 2], eps_r: [1, 100], loss_tangent: [0, 1], sweep_points: [3, 101]};
    for (const [key, [lo, hi]] of Object.entries(ranges)) {
      if (typeof request[key] !== 'number' || !Number.isFinite(request[key]) || request[key] < lo || request[key] > hi) throw Error(`${key} must be a finite number from ${lo} to ${hi}`);
    }
    if (!Number.isInteger(request.sweep_points) || request.sweep_points % 2 !== 1) throw Error('sweep_points must be an odd integer');
    if (!(request.void_lambda < request.edge_lambda && request.edge_lambda <= request.pitch_lambda)) throw Error('Require void < outer edge <= period');
    if (typeof request.material_name !== 'string' || !request.material_name.trim() || request.material_name.length > 64 || /[\x00-\x1f\x7f]/.test(request.material_name)) throw Error('Material name must contain 1–64 printable characters');
    const wavelength = 299792458 / (request.frequency_ghz * 1e9) * 1000;
    const a = request.edge_lambda * wavelength, v = request.void_lambda * wavelength, p = request.pitch_lambda * wavelength, wall = (a - v) / 2;
    const slabs = [
      [[0, 0, wall / 2], [a, a, wall]], [[0, 0, a - wall / 2], [a, a, wall]],
      [[-(a + v) / 4, 0, a / 2], [wall, a, v]], [[(a + v) / 4, 0, a / 2], [wall, a, v]],
      [[0, -(a + v) / 4, a / 2], [v, wall, v]], [[0, (a + v) / 4, a / 2], [v, wall, v]],
    ];
    return {
      preview_only: true, solver_execution_verified: false, request,
      geometry_ir: [...slabs.map(([center, size], i) => ({op: 'box', name: `wall_${i}`, center, size, material: request.material_name, eps_r: request.eps_r})), {op: 'ground_plane', z: 0, size: [p, p], material: 'PEC', thickness: 0}],
      dimensions: {units: 'mm', wavelength_mm: wavelength, edge_mm: a, void_mm: v, wall_mm: wall, pitch_mm: p, port_offset_mm: wavelength / 4},
      compatibility: {compatible: false, reason: 'Native compatibility has not been checked.'},
      native_readiness: {native_ready: false, reasons: ['Connect a compatible runtime in Dashboard to prepare native evaluation.']},
      assumptions: ['Declared constant dielectric properties; the material label is not measured provenance.', 'Ideal zero-thickness PEC backing, centered void, and periodic XY geometry as specified by this unit-cell editor.', 'Browser geometry only. No S11, fields, native preparation or solver result has been calculated.'],
    };
  }
  return Object.freeze({build});
});
