if (typeof module === 'object' && module.exports) require('./yaml-data.js');
/* Geometry drafts only: no model, network, or solver dependency. */
(function (root, factory) {
  const api = factory();
  if (typeof module === 'object' && module.exports) module.exports = api;
  else root.MetaClawDraft = api;
})(typeof window === 'object' ? window : globalThis, function () {
  'use strict';
  const STORAGE_KEY = 'metaclaw.geometry-draft.v1';
  const MAX_BYTES = 1024 * 1024;
  const SHAPES = new Set(['box', 'cylinder', 'sphere', 'ring', 'cone']);
  const LEGACY_SHAPES = new Set([...SHAPES, 'polygon_extrude', 'torus']);
  const OPERATIONS = new Set([...LEGACY_SHAPES, 'subtract', 'union', 'intersect', 'ground_plane',
    'port', 'boundary', 'frequency', 'output', 'domain', 'excitation', 'mesh_override',
    'assign_material', 'symmetry', 'solver_hint']);
  const MATERIAL_VALUES = new Set(['eps_r', 'mu_r', 'density_kg_m3', 'speed_m_s', 'loss_tangent',
    'conductivity', 'sigma', 'sigma_S_m', 'conductivity_s_per_m', 'refractive_index', 'extinction_coeff', 'attenuation_db_m']);
  const DIMENSIONS = new Set(['radius', 'height', 'outer_radius', 'inner_radius', 'radius_bottom', 'radius_top', 'thickness', 'major_radius', 'minor_radius']);
  const POSITIVE = new Set(['center_ghz', 'center_thz', 'center_hz',
    'wavelength_nm', 'span_ghz']);
  const TEXT = new Set(['type', 'location', 'xy', 'z_min', 'z_top', 'axis']);

  function finiteNumber(value, label) {
    if (typeof value !== 'number' || !Number.isFinite(value)) throw new Error(`${label} must be a finite number.`);
    return value;
  }

  function vector(value, label, positive) {
    if (!Array.isArray(value) || value.length !== 3) throw new Error(`${label} needs exactly three numbers separated by commas.`);
    value.forEach(item => {
      finiteNumber(item, label);
      if (positive && item < 0) throw new Error(`${label} dimensions must be zero or greater.`);
    });
    return value;
  }

  function validateOperation(op) {
    if (!op || typeof op !== 'object' || Array.isArray(op) || typeof op.op !== 'string') {
      throw new Error('Each geometry operation needs an op name.');
    }
    for (const key of Object.keys(op)) {
      const value = op[key];
      if (key === 'size' && op.op === 'ground_plane') {
        if (!Array.isArray(value) || value.length !== 2 || value.some(x => typeof x !== 'number' || !Number.isFinite(x) || x <= 0)) throw new Error('Ground size needs two positive dimensions in mm.');
      } else if (key === 'size' || key === 'center') vector(value, key, key === 'size');
      if (POSITIVE.has(key)) {
        finiteNumber(value, key);
        if (value <= 0) throw new Error(`${key} must be greater than zero.`);
      }
      if (DIMENSIONS.has(key)) {
        finiteNumber(value, key);
        if (value < 0) throw new Error(`${key} must be zero or greater.`);
      }
      if (key === 'z') finiteNumber(value, key);
      if (TEXT.has(key) && (typeof value !== 'string' || !value.trim() || value.length > 256)) {
        throw new Error(`${key} must be nonempty text of at most 256 characters.`);
      }
    }
    if (op.axis != null && !['x', 'y', 'z'].includes(op.axis)) throw new Error('axis must be x, y, or z.');
  }

  // A saved draft is the user's state, including placeholders and unfinished
  // material edits. Computation has a separate, explicit admission check.
  function inspectDraft(ops) {
    const geometry_ir = validateDraft(ops);
    const diagnostics = [];
    const excluded = new Set();
    const previewExcluded = new Set();
    const definitions = new Map();
    const add = (index, code, message, field, blocking = true) => diagnostics.push({
      index, code, message: `${geometry_ir[index].name || `${geometry_ir[index].op} ${index + 1}`}: ${message}`,
      ...(field ? {field} : {}), blocking, severity: blocking ? 'error' : 'warning',
    });
    geometry_ir.forEach((op, index) => {
      let zero = false;
      if (op.op === 'box') zero = op.size?.some(value => value === 0);
      if (op.op === 'cylinder') zero = op.radius === 0 || op.height === 0;
      if (op.op === 'sphere') zero = op.radius === 0;
      if (op.op === 'ring') zero = op.outer_radius === 0 || op.height === 0 ||
        (op.inner_radius != null && op.inner_radius === op.outer_radius);
      if (op.op === 'cone') zero = op.height === 0 || (op.radius_bottom === 0 && op.radius_top === 0);
      if (op.op === 'polygon_extrude') zero = op.height === 0;
      if (op.op === 'torus') zero = op.major_radius === 0 || op.minor_radius === 0;
      if (zero) {
        excluded.add(index);
        previewExcluded.add(index);
        add(index, 'zero_size_suppressed', 'Zero-size solid retained in the console and saved draft; excluded from computation and preview.', undefined, false);
      }
      const dimensions = {box: ['size'], cylinder: ['radius', 'height'], sphere: ['radius'],
        ring: ['outer_radius', 'inner_radius', 'height'], cone: ['radius_bottom', 'radius_top', 'height'],
        torus: ['major_radius', 'minor_radius'], polygon_extrude: ['height']}[op.op] || [];
      for (const field of dimensions) {
        if (op[field] == null) {
          previewExcluded.add(index);
          add(index, 'dimension_missing', `${field} is missing. Enter the intended dimension; no replacement geometry is shown.`, field, !zero);
        }
      }
      if (LEGACY_SHAPES.has(op.op) || ['ground_plane', 'assign_material'].includes(op.op)) {
        const name = op.name || (op.op === 'ground_plane' ? 'ground_plane' : null);
        if (name && op.op !== 'assign_material') {
          if (definitions.has(name)) add(index, 'duplicate_object_name', `Object name ${name} is already in use.`, 'name');
          else definitions.set(name, index);
        }
        if (op.op === 'ground_plane' && !Object.hasOwn(op, 'material')) {
          add(index, 'material_legacy_default', 'Material is missing. The legacy ground operation uses copper for computation; enter a material to make your choice explicit.', 'material', false);
        } else if (typeof op.material !== 'string' || !op.material.trim()) {
          add(index, 'material_missing', 'Material is missing. Enter a material; no material default has been assigned.', 'material', !zero);
        }
        for (const key of MATERIAL_VALUES) {
          if (Object.hasOwn(op, key) && (typeof op[key] !== 'number' || !Number.isFinite(op[key]))) {
            add(index, 'material_value_invalid', `${key} must contain a finite numeric material value. Your entry is retained for correction.`, key, !zero);
          }
        }
        if (Object.hasOwn(op, 'conductivity')) {
          for (const field of ['conductivity_s_per_m', 'sigma_S_m', 'sigma']) {
            if (Object.hasOwn(op, field) && op[field] !== op.conductivity) add(index, 'material_value_conflict', `conductivity and ${field} disagree. Choose consistent values in S/m; your entries are preserved.`, field, !zero);
          }
        }
      }
      if (!zero && op.op === 'ring' && op.inner_radius > op.outer_radius) {
        previewExcluded.add(index);
        add(index, 'ring_operation_unformable', `The declared ring cannot form with inner_radius=${op.inner_radius} and outer_radius=${op.outer_radius}. Your roles and values are preserved; adjust the geometry operation before computation.`, 'inner_radius');
      }
      if (!OPERATIONS.has(op.op)) {
        previewExcluded.add(index);
        add(index, 'unsupported_operation', `Unsupported operation "${op.op}". It is retained in the draft; computation is unavailable until this operation is supported or removed.`, 'op');
      } else if (['polygon_extrude', 'torus'].includes(op.op) && !zero) {
        add(index, 'preview_unavailable', `The ${op.op} operation is retained, but this preview cannot display it. Export support is checked separately.`, undefined, false);
      }
      for (const field of ['unit', 'length_unit', 'units']) {
        if (Object.hasOwn(op, field) && op[field] !== 'mm') add(index, 'units_unsupported', 'This draft uses millimetres. Convert explicitly to mm before computation; values have not been changed.', field, !zero);
      }
    });
    geometry_ir.forEach((op, index) => {
      if (!['subtract', 'union', 'intersect', 'assign_material'].includes(op.op)) return;
      for (const field of (op.op === 'assign_material' ? ['target'] : ['target', 'tool'])) {
        const defined = definitions.get(op[field]);
        if (defined == null || defined >= index) add(index, 'object_reference_missing', `${field} references an object that is missing or not defined before this operation: ${op[field] ?? '(missing)'}.`, field);
        else if (excluded.has(defined)) add(index, 'object_reference_suppressed', `${field} references zero-size object ${op[field]}, which is excluded from computation. Edit the operation or restore the object.`, field);
      }
      if (op.op !== 'assign_material' && op.target && op.target === op.tool) add(index, 'object_reference_self', 'The target and tool are the same object. Choose distinct geometry objects for this operation.', 'tool');
    });
    return {geometry_ir, computation_ir: geometry_ir.filter((_, index) => !excluded.has(index)), diagnostics,
      excluded_indices: [...excluded], preview_excluded_indices: [...previewExcluded],
      ready_for_computation: !diagnostics.some(item => item.blocking)};
  }

  function validateDraft(ops) {
    if (!Array.isArray(ops) || ops.length > 5000) throw new Error('A draft must contain at most 5,000 geometry operations.');
    let nodes = 0;
    function inspect(value, depth) {
      if (++nodes > 100000 || depth > 16) throw new Error('This geometry draft is too complex to store locally.');
      if (typeof value === 'number') finiteNumber(value, 'Geometry value');
      if (value && typeof value === 'object') {
        if (!Array.isArray(value) && Object.getPrototypeOf(value) !== Object.prototype && Object.getPrototypeOf(value) !== null) {
          throw new Error('Geometry must contain plain YAML objects.');
        }
        for (const key of Object.keys(value)) {
          if (['__proto__', 'prototype', 'constructor'].includes(key)) throw new Error('Unsupported geometry field.');
          inspect(value[key], depth + 1);
        }
      } else if (value !== null && !['string', 'number', 'boolean'].includes(typeof value)) {
        throw new Error('Geometry must contain YAML values.');
      }
    }
    inspect(ops, 0);
    ops.forEach(validateOperation);
    const encoded = globalThis.MetaClawYaml.serialize(ops);
    if (new TextEncoder().encode(encoded).length > MAX_BYTES) throw new Error('The geometry draft exceeds the 1 MB local limit.');
    return globalThis.MetaClawYaml.parse(encoded);
  }

  function parseVariable(op, key, text) {
    const raw = String(text).trim();
    if (key === 'material') return raw;
    if (MATERIAL_VALUES.has(key)) return raw && Number.isFinite(Number(raw)) ? Number(raw) : String(text);
    if (!raw) throw new Error(`${key} cannot be empty.`);
    let value;
    if (key === 'size' || key === 'center') {
      const parts = raw.split(',').map(part => part.trim());
      const expected = key === 'size' && op.op === 'ground_plane' ? 2 : 3;
      if (parts.length !== expected || parts.some(part => !part)) throw new Error(`${key} needs exactly ${expected} numbers separated by commas.`);
      value = parts.map(Number);
      if (expected === 3) vector(value, key, key === 'size');
    } else if (POSITIVE.has(key) || DIMENSIONS.has(key) || key === 'z') {
      value = finiteNumber(Number(raw), key);
    } else if (TEXT.has(key)) {
      value = raw;
    } else {
      throw new Error('This parameter cannot be edited here.');
    }
    validateOperation({...op, [key]: value});
    return value;
  }

  function applyVariable(ops, idx, key, text) {
    if (!Number.isInteger(idx) || !ops[idx]) throw new Error('Select a geometry parameter first.');
    const updated = validateDraft(ops);
    updated[idx][key] = parseVariable(updated[idx], key, text);
    return validateDraft(updated);
  }

  function variables(ops) {
    const fields = [];
    function add(op, idx, key, label, fallback) {
      if (Object.hasOwn(op, key) || fallback != null) fields.push({name: label, idx, key, value: Object.hasOwn(op, key) ? op[key] : fallback});
    }
    ops.forEach((op, idx) => {
      const name = op.name || `${op.op} ${idx + 1}`;
      if (LEGACY_SHAPES.has(op.op)) {
        if (op.op === 'box') add(op, idx, 'size', `${name} size (mm)`, [1, 1, 1]);
        add(op, idx, 'center', `${name} center (mm)`, [0, 0, 0]);
        for (const key of ['radius', 'height', 'outer_radius', 'inner_radius', 'radius_bottom', 'radius_top', 'major_radius', 'minor_radius']) {
          add(op, idx, key, `${name} ${key} (mm)`);
        }
        add(op, idx, 'material', `${name} material`, '');
        for (const key of MATERIAL_VALUES) add(op, idx, key, `${name} ${key}`);
        if (op.op === 'cylinder') add(op, idx, 'axis', `${name} axis`, 'z');
      } else if (op.op === 'frequency') {
        for (const key of ['center_ghz', 'center_thz', 'center_hz', 'wavelength_nm', 'span_ghz']) add(op, idx, key, key);
      } else if (op.op === 'ground_plane') {
        add(op, idx, 'z', 'ground z (mm)', 0);
        add(op, idx, 'thickness', 'ground thickness (mm)', 0.015);
        add(op, idx, 'size', 'ground size (mm)');
        add(op, idx, 'material', 'ground material', '');
        for (const key of MATERIAL_VALUES) add(op, idx, key, `${name} ${key}`);
      } else if (op.op === 'port') {
        for (const key of ['type', 'location']) add(op, idx, key, `${name} ${key}`);
      } else if (op.op === 'boundary') {
        for (const key of ['xy', 'z_min', 'z_top']) add(op, idx, key, `${name} ${key}`);
      }
    });
    return fields;
  }

  function createBox(ops) {
    const updated = validateDraft(ops || []);
    const names = new Set(updated.map(op => op.name));
    let count = 1;
    while (names.has(`box_${count}`)) count++;
    updated.push({op: 'box', name: `box_${count}`, size: [2, 2, 2], center: [0, 0, 1], material: 'PLA'});
    return validateDraft(updated);
  }

  function moveOperation(ops, idx, meshPosition) {
    vector(meshPosition, 'Position', false);
    const updated = validateDraft(ops);
    const op = updated[idx];
    if (!op || (!SHAPES.has(op.op) && op.op !== 'ground_plane')) throw new Error('This object cannot be moved.');
    if (op.op === 'ground_plane') op.z = meshPosition[2] + (op.thickness ?? 0.015) / 2;
    else {
      op.center = meshPosition.slice();
      if (op.op === 'ring') op.center[2] += (op.height ?? 0.1) / 2;
    }
    return validateDraft(updated);
  }

  function save(storage, ops) {
    storage.setItem(STORAGE_KEY, globalThis.MetaClawYaml.serialize({version: 1, geometry_ir: validateDraft(ops)}));
  }

  function load(storage) {
    const raw = storage.getItem(STORAGE_KEY);
    if (!raw) return null;
    if (raw.length > MAX_BYTES + 64 || new TextEncoder().encode(raw).length > MAX_BYTES + 64) throw new Error('The saved geometry draft exceeds its size limit.');
    const saved = globalThis.MetaClawYaml.parse(raw);
    if (!saved || saved.version !== 1 || Object.keys(saved).sort().join(',') !== 'geometry_ir,version') {
      throw new Error('The saved geometry draft has an unsupported format.');
    }
    return validateDraft(saved.geometry_ir);
  }

  return {STORAGE_KEY, validateDraft, inspectDraft, parseVariable, applyVariable, variables, createBox, moveOperation, save, load};
});
