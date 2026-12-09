/* Solver-neutral ideal point focusing. Keep the unwrapped profile for native interpolation. */
(function (root) {
  'use strict';
  const C = 299792458, TAU = 2 * Math.PI;
  const finite = v => typeof v === 'number' && Number.isFinite(v);
  const vector = (v, name) => {
    if (!Array.isArray(v) || v.length !== 3 || !v.every(finite)) throw new Error(name + ' must contain three finite coordinates');
    return v.slice();
  };
  const distance = (a, b) => Math.hypot(...a.map((v, i) => v - b[i]));
  function angle(center, normal, point) {
    const d = point.map((v, i) => v - center[i]), length = Math.hypot(...d);
    if (length <= 1e-12) throw new Error('A transmitter or receiver coincides with the RIS');
    return Math.acos(Math.max(-1, Math.min(1, d.reduce((sum, v, i) => sum + v * normal[i], 0) / length))) * 180 / Math.PI;
  }
  function design(definition, site) {
    if (!definition || !definition.ris) throw new Error('A RIS definition is required');
    const ris = definition.ris; site = site || ris;
    const frequency = definition.frequencyHz, rows = ris.rows, cols = ris.columns;
    if (!finite(frequency) || frequency <= 0) throw new Error('frequencyHz must be finite and positive');
    if (![rows, cols].every(v => Number.isInteger(v) && v >= 1 && v <= 128)) throw new Error('RIS rows and columns must be integers from 1 to 128');
    const center = vector(site.positionM, 'RIS position'), normal = vector(site.normal, 'RIS normal');
    if (Math.abs(Math.hypot(...normal) - 1) > 1e-12 || Math.abs(normal[2]) > 1e-12) throw new Error('RIS normal must be an upright unit vector');
    const tx = vector(definition.transmitter?.positionM, 'transmitter'), ue = vector(definition.receiver?.positionM, 'receiver');
    const limit = ris.angleLimitDeg ?? 45;
    if (![45, 60].includes(limit)) throw new Error('angleLimitDeg must be 45 or 60');
    const wavelength = C / frequency, spacing = wavelength / 2, waveNumber = TAU / wavelength;
    if (!finite(waveNumber) || !finite(spacing) || spacing <= 0) throw new Error('Frequency produces nonfinite geometry');
    if (!Array.isArray(ris.sizeM) || ris.sizeM.length !== 2 || !ris.sizeM.every((v, i) => finite(v) && Math.abs(v - [cols * spacing, rows * spacing][i]) <= Math.max(1e-12, 1e-12 * Math.max(Math.abs(v), [cols * spacing, rows * spacing][i])))) throw new Error('RIS aperture must match its half-wavelength cell grid');
    const tangent = [-normal[1], normal[0], 0], up = [0, 0, 1];
    const reference = distance(tx, center) + distance(ue, center), incident = angle(center, normal, tx), reflected = angle(center, normal, ue);
    const positions = [], phases = [], wrapped = [];
    for (let row = 0; row < rows; row++) {
      const positionRow = [], phaseRow = [], wrappedRow = [];
      for (let col = 0; col < cols; col++) {
        const horizontal = (col - (cols - 1) / 2) * spacing, vertical = ((rows - 1) / 2 - row) * spacing;
        const p = center.map((v, i) => v + horizontal * tangent[i] + vertical * up[i]);
        const a = distance(tx, p), b = distance(ue, p);
        if (Math.min(a, b) <= 1e-12) throw new Error('A transmitter or receiver coincides with a RIS cell');
        const phase = waveNumber * ((a + b) - reference);
        if (!finite(phase)) throw new Error('Phase design is nonfinite');
        positionRow.push(p); phaseRow.push(phase); wrappedRow.push(((phase % TAU) + TAU) % TAU);
      }
      positions.push(positionRow); phases.push(phaseRow); wrapped.push(wrappedRow);
    }
    return {
      schema: 'metaclaw.ris-phase-design/1', method: 'closed_form_focus_v1', reference: 'panel_center',
      phaseConvention: 'exp(+j*phase)', phasorConvention: 'exp(+j*omega*t)',
      frequencyHz: frequency, wavelengthM: wavelength, wavenumberRadPerM: waveNumber,
      rows, cols, spacingM: spacing, centerM: center, normal, tangent, up,
      transmitterM: tx, receiverM: ue, referencePathLengthM: reference,
      phaseProfileRad: [phases], phaseWrappedRad: wrapped, cellPositionsM: positions,
      incidentAngleDeg: incident, reflectionAngleDeg: reflected, angleLimitDeg: limit
    };
  }
  /* Realizable-state layer (mirror of metaclaw_core.ris_phase realize/quantize/apply).
   * The closed-form profile is ideal: continuous phase, unit amplitude. A device
   * state only comes from a qualified cell library whose domain covers the design. */
  const REALIZATION_SCHEMA = 'metaclaw.ris-phase-realization/1', LIBRARY_SCHEMA = 'metaclaw.ris-cell-library/1';
  const IDEAL_STATE = 'ideal_continuous_phase_unit_amplitude', QUANTIZED_STATE = 'quantized_phase_ideal_unit_amplitude', PHYSICAL_STATE = 'qualified_cell_library_states';
  const wrap = v => ((v % TAU) + TAU) % TAU;
  const wrappedDifference = (a, b) => { const d = ((a - b) % TAU + TAU) % TAU; return Math.min(d, TAU - d); };
  const close = (a, b) => Math.abs(a - b) <= 1e-9 * Math.max(Math.abs(a), Math.abs(b));
  function profileRows(profile) {
    if (!profile || profile.schema !== 'metaclaw.ris-phase-design/1' || profile.method !== 'closed_form_focus_v1') throw new Error('A closed-form phase design is required');
    const rows = profile.phaseProfileRad;
    if (!Array.isArray(rows) || rows.length !== 1 || !Array.isArray(rows[0]) || !rows[0].length) throw new Error('Phase design must carry one unwrapped phase profile');
    for (const row of rows[0]) if (!Array.isArray(row) || !row.length || !row.every(finite)) throw new Error('Phase profile rows must be finite numbers');
    if (rows[0].some(row => row.length !== rows[0][0].length)) throw new Error('Phase profile rows must have equal length');
    return rows[0];
  }
  function idealRealization(profile) {
    const rows = profileRows(profile);
    return { schema: REALIZATION_SCHEMA, state: IDEAL_STATE, realizable: false,
      label: 'Ideal response model: continuous phase, unit amplitude. No qualified unit-cell library is linked; no device loss, quantization or bandwidth is represented.',
      amplitude: 'unit (ideal)', phase: 'continuous (ideal)', phaseProfileRad: [rows.map(row => row.slice())],
      phaseWrappedRad: rows.map(row => row.map(wrap)), amplitudeProfile: rows.map(row => row.map(() => 1)), libraryIdentity: null };
  }
  function quantizePhase(profile, bits) {
    const rows = profileRows(profile);
    if (!Number.isInteger(bits) || bits < 1 || bits > 8) throw new Error('Quantization bits must be an integer from 1 to 8');
    const levels = 2 ** bits, step = TAU / levels, indices = [], quantized = [], errors = [];
    for (const row of rows) {
      const indexRow = [], phaseRow = [];
      for (const value of row) {
        const wrapped = wrap(value), index = Math.round(wrapped / step) % levels;
        indexRow.push(index); phaseRow.push(index * step); errors.push(wrappedDifference(index * step, wrapped));
      }
      indices.push(indexRow); quantized.push(phaseRow);
    }
    return { schema: REALIZATION_SCHEMA, state: QUANTIZED_STATE, realizable: false,
      label: 'Quantized design: ' + bits + '-bit (' + levels + ' uniform phase levels), ideal unit amplitude. No qualified unit-cell library is linked; this is not a measured device state.',
      bits, levels, stepRad: step, amplitude: 'unit (ideal)', phase: bits + '-bit uniform levels (design quantization)',
      phaseProfileRad: [quantized], phaseWrappedRad: quantized, levelIndices: indices, amplitudeProfile: rows.map(row => row.map(() => 1)),
      maxQuantizationErrorRad: Math.max(...errors), rmsQuantizationErrorRad: Math.sqrt(errors.reduce((s, e) => s + e * e, 0) / errors.length), libraryIdentity: null };
  }
  function libraryStates(library) {
    const states = library.states;
    if (!Array.isArray(states) || states.length < 2) throw new Error('A qualified cell library needs at least two states');
    const ids = new Set(), parsed = [];
    for (const state of states) {
      if (!state || typeof state.id !== 'string' || !state.id || ids.has(state.id)) throw new Error('Cell library states need unique string ids');
      const c = state.coefficient;
      if (!Array.isArray(c) || c.length !== 2 || !c.every(finite)) throw new Error('Cell library states need a complex coefficient [re, im]');
      const magnitude = Math.hypot(c[0], c[1]);
      if (magnitude > 1 + 1e-12 || magnitude === 0) throw new Error('Cell library coefficients must be passive and nonzero');
      if (state.phaseRad !== undefined && (!finite(state.phaseRad) || wrappedDifference(state.phaseRad, Math.atan2(c[1], c[0])) > 1e-9)) throw new Error('Cell library state phase disagrees with its coefficient');
      ids.add(state.id); parsed.push({ id: state.id, coefficient: c.slice(), phase: Math.atan2(c[1], c[0]), magnitude });
    }
    return parsed;
  }
  function applyPhysicalStates(profile, library, polarization = 'V') {
    const rows = profileRows(profile);
    if (!library || library.schema !== LIBRARY_SCHEMA) throw new Error('Cell library must declare ' + LIBRARY_SCHEMA);
    if (library.qualified !== true) throw new Error('Cell library is not marked qualified; ideal response retained');
    if (!library.provenance || typeof library.provenance.source !== 'string' || !library.provenance.source) throw new Error('Cell library requires provenance.source');
    if (!finite(library.frequencyHz) || !close(library.frequencyHz, profile.frequencyHz)) throw new Error('Cell library frequency ' + library.frequencyHz + ' Hz does not match the design frequency ' + profile.frequencyHz + ' Hz');
    if (library.polarization !== polarization) throw new Error('Cell library polarization does not match the scene polarization ' + polarization);
    if (!finite(library.latticeSpacingM) || !close(library.latticeSpacingM, profile.spacingM)) throw new Error('Cell library lattice spacing does not match the half-wavelength design lattice');
    const domain = library.incidenceAngleDegRange;
    if (!Array.isArray(domain) || domain.length !== 2 || !domain.every(finite) || !(0 <= domain[0] && domain[0] <= domain[1] && domain[1] <= 90)) throw new Error('Cell library needs incidenceAngleDegRange [low, high] in degrees');
    for (const name of ['incidentAngleDeg', 'reflectionAngleDeg']) if (!(domain[0] - 1e-9 <= profile[name] && profile[name] <= domain[1] + 1e-9)) throw new Error('Design ' + name + ' ' + profile[name].toFixed(3) + ' lies outside the qualified library domain ' + domain[0] + '-' + domain[1] + ' degrees');
    const states = libraryStates(library), ids = [], coefficients = [], amplitudes = [], phases = [], errors = [];
    for (const row of rows) {
      const idRow = [], coefficientRow = [], amplitudeRow = [], phaseRow = [];
      for (const value of row) {
        const target = wrap(value);
        let best = null;
        for (const state of states) { const error = wrappedDifference(state.phase, target); if (!best || error < best.error || (error === best.error && state.id < best.state.id)) best = { state, error }; }
        idRow.push(best.state.id); coefficientRow.push(best.state.coefficient.slice()); amplitudeRow.push(best.state.magnitude); phaseRow.push(wrap(best.state.phase)); errors.push(best.error);
      }
      ids.push(idRow); coefficients.push(coefficientRow); amplitudes.push(amplitudeRow); phases.push(phaseRow);
    }
    const flat = amplitudes.flat(), mean = flat.reduce((s, a) => s + a, 0) / flat.length;
    return { schema: REALIZATION_SCHEMA, state: PHYSICAL_STATE, realizable: true,
      label: 'Qualified cell library ' + (library.id ?? 'unnamed') + ' applied: ' + states.length + ' states, mean amplitude ' + mean.toFixed(4) + ', max phase error ' + Math.max(...errors).toFixed(4) + ' rad. Domain ' + library.frequencyHz + ' Hz, ' + domain[0] + '-' + domain[1] + ' degrees, polarization ' + polarization + '.',
      amplitude: 'per-state complex coefficient magnitude (library)', phase: 'per-state coefficient argument (library)',
      phaseProfileRad: [phases], phaseWrappedRad: phases, coefficientProfile: coefficients, amplitudeProfile: amplitudes, stateIds: ids,
      meanAmplitude: mean, minimumAmplitude: Math.min(...flat), maxPhaseErrorRad: Math.max(...errors), rmsPhaseErrorRad: Math.sqrt(errors.reduce((s, e) => s + e * e, 0) / errors.length),
      libraryIdentity: { id: library.id ?? null, schema: LIBRARY_SCHEMA, frequencyHz: library.frequencyHz, incidenceAngleDegRange: [domain[0], domain[1]], polarization, latticeSpacingM: library.latticeSpacingM, stateCount: states.length, provenance: {...library.provenance} } };
  }
  function realize(profile, options = {}) {
    if (options.library !== undefined && options.library !== null) return applyPhysicalStates(profile, options.library, options.polarization ?? 'V');
    if (options.bits !== undefined && options.bits !== null) return quantizePhase(profile, options.bits);
    return idealRealization(profile);
  }
  const api = {design, realize, idealRealization, quantizePhase, applyPhysicalStates, IDEAL_STATE, QUANTIZED_STATE, PHYSICAL_STATE, LIBRARY_SCHEMA}; root.MetaClawHousePhase = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof window !== 'undefined' ? window : globalThis);
