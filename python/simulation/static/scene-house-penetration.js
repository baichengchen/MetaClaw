/* Analytical straight-segment wall penetration (analytical_wall_penetration_v1).
 * Browser mirror of python/metaclaw_core/wall_penetration.py for result admission:
 * free-space lambda/(4*pi*r)*exp(-j*k*r)*(1-(dz/r)^2) times ordered slab insertion
 * coefficients (Airy transverse-field sum, TE/TM Jones decomposition per slab).
 * This module never produces displayed coverage on its own; it recomputes the
 * declared analytical baseline so a WiTwin penetration result can be checked. */
(function (root) {
  'use strict';
  const C = 299792458, EPS0 = 8.8541878128e-12, EPS = 1e-6, TAU = 2 * Math.PI;
  const SCHEMA = 'metaclaw.wall-penetration/1', MODEL = 'analytical_wall_penetration_v1';
  const ITU = { itu_concrete: [5.24, .0462, .7822, 1], itu_plasterboard: [2.73, .0085, .9395, 1], itu_wood: [1.99, .0047, 1.0718, .001] };
  const finite = v => typeof v === 'number' && Number.isFinite(v);
  const fail = message => { throw new Error(message); };
  // Complex numbers are [re, im].
  const cadd = (a, b) => [a[0] + b[0], a[1] + b[1]];
  const cmul = (a, b) => [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]];
  const cdiv = (a, b) => { const d = b[0] * b[0] + b[1] * b[1]; return [(a[0] * b[0] + a[1] * b[1]) / d, (a[1] * b[0] - a[0] * b[1]) / d]; };
  const cscale = (a, s) => [a[0] * s, a[1] * s];
  const cabs = a => Math.hypot(a[0], a[1]);
  const cexp = a => { const m = Math.exp(a[0]); return [m * Math.cos(a[1]), m * Math.sin(a[1])]; };
  const csqrt = a => { const r = cabs(a); return [Math.sqrt(Math.max(0, (r + a[0]) / 2)), (a[1] < 0 || Object.is(a[1], -0) ? -1 : 1) * Math.sqrt(Math.max(0, (r - a[0]) / 2))]; };
  const ccos = a => [Math.cos(a[0]) * Math.cosh(a[1]), -Math.sin(a[0]) * Math.sinh(a[1])];
  const csin = a => [Math.sin(a[0]) * Math.cosh(a[1]), Math.cos(a[0]) * Math.sinh(a[1])];
  const vec = (v, name) => { if (!Array.isArray(v) || v.length !== 3 || !v.every(finite)) fail(name + ' must contain three coordinates'); return v.slice(); };
  const distance = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const norm = a => Math.hypot(a[0], a[1], a[2]);
  const unit = a => { const n = norm(a); return [a[0] / n, a[1] / n, a[2] / n]; };

  function materialValues(definition, name) {
    const explicit = definition.materials?.[name];
    let eps, sigma;
    if (explicit) {
      eps = explicit.relativePermittivity; sigma = explicit.conductivitySPerM;
      if ((explicit.frequencyHz ?? definition.frequencyHz) !== definition.frequencyHz) fail('Explicit material frequency mismatch: ' + name);
    } else {
      const entry = ITU[name];
      if (!entry) fail('Unsupported RF material: ' + name);
      const ghz = definition.frequencyHz / 1e9;
      if (!(entry[3] <= ghz && ghz <= 100)) fail('RF material frequency outside declared ITU interval: ' + name);
      eps = entry[0]; sigma = entry[1] * Math.pow(ghz, entry[2]);
    }
    if (!finite(eps) || !finite(sigma) || eps <= 0 || sigma < 0) fail('Invalid RF material: ' + name);
    return { relativePermittivity: eps, conductivitySPerM: sigma };
  }

  function freeSpaceChannel(frequencyHz, tx, rx) {
    if (!finite(frequencyHz) || frequencyHz <= 0) fail('frequencyHz must be positive');
    const a = vec(tx, 'transmitter'), b = vec(rx, 'receiver'), r = distance(a, b);
    if (r <= 2 * EPS) fail('Free-space channel requires distinct endpoints');
    const wavelength = C / frequencyHz, k = TAU / wavelength, vertical = (b[2] - a[2]) / r;
    return { value: cscale(cexp([0, -k * r]), wavelength / (4 * Math.PI * r) * (1 - vertical * vertical)), distance: r, vertical };
  }

  function slabTransmission(frequencyHz, thicknessM, epsR, sigma, incidenceRad, polarization = 'TE') {
    if (!finite(frequencyHz) || !finite(thicknessM) || !finite(epsR) || !finite(sigma) || !finite(incidenceRad) || frequencyHz <= 0 || thicknessM <= 0 || epsR <= 0 || sigma < 0 || incidenceRad < 0 || incidenceRad >= Math.PI / 2) fail('Slab transmission requires positive frequency/thickness/permittivity, nonnegative conductivity and an incidence angle below grazing');
    if (polarization !== 'TE' && polarization !== 'TM') fail('polarization must be TE or TM');
    const omega = TAU * frequencyHz, k0 = omega / C, epsC = [epsR, -sigma / (omega * EPS0)], s = Math.sin(incidenceRad);
    const kz1 = k0 * Math.cos(incidenceRad);
    let kz2 = csqrt(cscale([epsC[0] - s * s, epsC[1]], k0 * k0));
    if (kz2[1] > 0) kz2 = [-kz2[0], -kz2[1]];
    const ratio = polarization === 'TE' ? cscale(kz2, 1 / kz1) : cdiv(cscale(epsC, kz1), kz2);
    const phi = cscale(kz2, thicknessM);
    const sum = cadd(ratio, cdiv([1, 0], ratio));
    const denominator = cadd(ccos(phi), cmul([0, .5], cmul(sum, csin(phi))));
    if (cabs(denominator) === 0) fail('Degenerate slab transmission');
    const value = cdiv(cexp([0, kz1 * thicknessM]), denominator);
    if (!value.every(finite)) fail('Nonfinite slab transmission');
    return value;
  }

  function crossing(start, end, bounds) {
    const length = distance(start, end);
    let low = EPS / length, high = 1 - EPS / length, enterAxis = null, exitAxis = null;
    for (let axis = 0; axis < 3; axis++) {
      const a = start[axis], b = end[axis], [minimum, maximum] = bounds[axis], delta = b - a;
      if (Math.abs(delta) < 1e-14) { if (a < minimum || a > maximum) return null; continue; }
      const t0 = (minimum - a) / delta, t1 = (maximum - a) / delta, enter = Math.min(t0, t1), leave = Math.max(t0, t1);
      if (enter > low) { low = enter; enterAxis = axis; }
      if (leave < high) { high = leave; exitAxis = axis; }
      if (high < low) return null;
    }
    if (high < low) return null;
    return { enter: low, exit: high, enterAxis, exitAxis };
  }

  function wallAxis(definition, wallId) {
    const wall = (definition.walls || []).find(w => w.id === wallId);
    if (!wall) fail('Wall solid without a source wall: ' + wallId);
    return wall.startM[1] === wall.endM[1] ? 1 : 0;
  }

  function segmentSlabs(definition, boxes, start, end) {
    const crossings = [];
    for (const box of boxes) { const hit = crossing(start, end, box.boundsM); if (hit) crossings.push({ ...hit, box }); }
    crossings.sort((a, b) => a.enter - b.enter);
    const slabs = [], blockers = []; let reason = null;
    for (const item of crossings) {
      const box = item.box;
      if (box.role !== 'wall' || !box.wallId) { blockers.push(box.id); reason = reason || 'blocked_by_solid'; continue; }
      const axis = wallAxis(definition, box.wallId);
      if (item.enterAxis !== axis || item.exitAxis !== axis) { blockers.push(box.id); reason = reason || 'outside_slab_model'; continue; }
      slabs.push({ boxId: box.id, wallId: box.wallId, material: box.material, normalAxis: axis, thicknessM: box.boundsM[axis][1] - box.boundsM[axis][0],
        entryM: start.map((v, i) => v + item.enter * (end[i] - v)), exitM: start.map((v, i) => v + item.exit * (end[i] - v)) });
    }
    return { slabs, blockers, reason };
  }

  function jones(direction, normalAxis, tTe, tTm) {
    const normal = [0, 0, 0]; normal[normalAxis] = 1;
    let s = cross(direction, normal);
    if (norm(s) < 1e-9) s = cross(direction, Math.abs(direction[2]) < .9 ? [0, 0, 1] : [1, 0, 0]);
    s = unit(s);
    const p = unit(cross(s, direction));
    return [0, 1, 2].map(i => [0, 1, 2].map(j => cadd(cscale(tTe, s[i] * s[j]), cscale(tTm, p[i] * p[j]))));
  }
  const apply = (matrix, vector) => [0, 1, 2].map(i => vector.reduce((sum, v, j) => cadd(sum, cmul(matrix[i][j], v)), [0, 0]));

  function boxesOf(definition, supplied) {
    if (supplied) return supplied;
    const configuration = root.MetaClawHouseConfiguration || (typeof require === 'function' ? require('./scene-house-configuration.js') : null);
    if (!configuration || typeof configuration.geometryBoxes !== 'function') fail('Missing shared geometry contract');
    return configuration.geometryBoxes(definition);
  }

  function design(definition, receivers, options = {}) {
    if (!definition || typeof definition !== 'object') fail('A house definition is required');
    const frequency = definition.frequencyHz;
    if (!finite(frequency) || frequency <= 0) fail('frequencyHz must be positive');
    const boxes = boxesOf(definition, options.boxes);
    const tx = vec(options.transmitter || definition.transmitter?.positionM, 'transmitter');
    if (!Array.isArray(receivers) || !receivers.length) fail('At least one receiver is required');
    const materials = {}, channel = [], freeSpace = [], excess = [], status = [], paths = [];
    receivers.forEach((receiver, index) => {
      const rx = vec(receiver, 'receiver');
      const free = freeSpaceChannel(frequency, tx, rx), direction = unit([rx[0] - tx[0], rx[1] - tx[1], rx[2] - tx[2]]), v = free.vertical;
      const polarization = [-v * direction[0], -v * direction[1], 1 - v * direction[2]];
      const classified = segmentSlabs(definition, boxes, tx, rx), slabs = classified.slabs, blockers = classified.blockers;
      let reason = classified.reason;
      const record = { receiverIndex: index, pointsM: [tx.slice(), rx], lengthM: free.distance, wallSegments: [], blockerIds: blockers };
      if (reason === null && cabs(free.value) === 0) reason = 'polarization_null';
      if (reason !== null) {
        record.status = reason; record.excessLossDb = null;
        channel.push([0, 0]); freeSpace.push(free.value); excess.push(null); status.push(reason); paths.push(record); return;
      }
      let field = polarization.map(x => [x, 0]);
      for (const slab of slabs) {
        const values = materials[slab.material] || materialValues(definition, slab.material);
        materials[slab.material] = values;
        const incidence = Math.acos(Math.max(-1, Math.min(1, Math.abs(direction[slab.normalAxis]))));
        const tTe = slabTransmission(frequency, slab.thicknessM, values.relativePermittivity, values.conductivitySPerM, incidence, 'TE');
        const tTm = slabTransmission(frequency, slab.thicknessM, values.relativePermittivity, values.conductivitySPerM, incidence, 'TM');
        field = apply(jones(direction, slab.normalAxis, tTe, tTm), field);
        Object.assign(slab, { incidenceAngleDeg: incidence * 180 / Math.PI, transmissionTeComplex: tTe, transmissionTmComplex: tTm,
          insertionLossTeDb: -20 * Math.log10(cabs(tTe)), insertionLossTmDb: -20 * Math.log10(cabs(tTm)) });
        record.wallSegments.push(slab);
      }
      const factor = slabs.length ? cscale(polarization.reduce((sum, x, i) => cadd(sum, cscale(field[i], x)), [0, 0]), 1 / (1 - v * v)) : [1, 0];
      const total = cmul(free.value, factor);
      if (!total.every(finite)) fail('Nonfinite penetration channel');
      const loss = cabs(factor) > 0 ? -20 * Math.log10(cabs(factor)) : null;
      record.status = slabs.length ? 'penetration' : 'clear'; record.excessLossDb = loss;
      channel.push(total); freeSpace.push(free.value); excess.push(loss); status.push(record.status); paths.push(record);
    });
    return { schema: SCHEMA, model: MODEL, frequencyHz: frequency, transmitterM: tx, materials, receiverCount: receivers.length,
      channel, freeSpaceChannel: freeSpace, excessLossDb: excess, status, paths };
  }
  const api = { SCHEMA, MODEL, materialValues, freeSpaceChannel, slabTransmission, segmentSlabs, design };
  root.MetaClawWallPenetration = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof window !== 'undefined' ? window : globalThis);
