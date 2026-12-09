if (typeof module === 'object' && module.exports) require('./yaml-data.js');
/* Shared browser-side house configuration. No coverage estimates are generated. */
(function (root) {
  'use strict';
  const C = 299792458, EPS = 1e-6;
  const FREQUENCIES_HZ = Object.freeze([900e6, 5.8e9, 60e9]);
  const BASELINE_MODELS = Object.freeze(['native_specular_v1', 'wall_penetration_v1']);
  const DEFAULT_BASELINE_MODEL = 'native_specular_v1';
  const REFLECTION_DEPTHS = Object.freeze([1, 2, 3]);
  const DEFAULT_REFLECTION_DEPTH = 2;
  const finite = value => typeof value === 'number' && Number.isFinite(value);
  const vector = value => Array.isArray(value) && value.length === 3 && value.every(finite);
  const clone = value => structuredClone(value);
  const own = (object, key) => Object.prototype.hasOwnProperty.call(object, key);
  const distance = (a, b) => Math.hypot(...a.map((v, i) => v - b[i]));
  const same = globalThis.MetaClawYaml.equal;
  const keysMatch = (a, b) => !!a && !!b && same(Object.keys(a).sort(), Object.keys(b).sort());
  function closeDerived(a, b) {
    if (finite(a) || finite(b)) return finite(a) && finite(b) && Math.abs(a - b) <= 1e-12 + 1e-12 * Math.max(Math.abs(a), Math.abs(b));
    if (Array.isArray(a) || Array.isArray(b)) return Array.isArray(a) && Array.isArray(b) && a.length === b.length && a.every((v, i) => closeDerived(v, b[i]));
    if (a && typeof a === 'object' || b && typeof b === 'object') return keysMatch(a, b) && Object.keys(a).every(k => closeDerived(a[k], b[k]));
    return a === b;
  }

  function normalizeConfiguration(config = {}) {
    if (!config || typeof config !== 'object' || Array.isArray(config)) throw new Error('House configuration must be an object.');
    const allowed = ['frequencyHz', 'risPlacement', 'scenePreset', 'gridStepM', 'maxCandidates', 'angleLimitDeg', 'phaseDesign', 'baselineModel', 'maxReflectionDepth'];
    if (Object.keys(config).some(key => !allowed.includes(key))) throw new Error('Unknown house configuration field.');
    const output = {};
    if (own(config, 'baselineModel') && config.baselineModel !== undefined) {
      if (!BASELINE_MODELS.includes(config.baselineModel)) throw new Error('Unknown baseline model.');
      output.baselineModel = config.baselineModel;
    }
    if (own(config, 'maxReflectionDepth') && config.maxReflectionDepth !== undefined) {
      if (!REFLECTION_DEPTHS.includes(config.maxReflectionDepth)) throw new Error('Choose a reflection depth of 1, 2 or 3.');
      output.maxReflectionDepth = config.maxReflectionDepth;
    }
    if (own(config, 'frequencyHz') && config.frequencyHz !== undefined) {
      if (!FREQUENCIES_HZ.includes(config.frequencyHz)) throw new Error('Choose 900 MHz, 5.8 GHz or 60 GHz.');
      output.frequencyHz = config.frequencyHz;
    }
    if (own(config, 'angleLimitDeg') && config.angleLimitDeg !== undefined) {
      if (![45, 60].includes(config.angleLimitDeg)) throw new Error('Choose a 45° or 60° angle limit.');
      output.angleLimitDeg = config.angleLimitDeg;
    }
    if (own(config, 'phaseDesign') && config.phaseDesign !== undefined) {
      if (config.phaseDesign !== 'closed_form_focus_v1') throw new Error('Unknown RIS phase design method.');
      output.phaseDesign = config.phaseDesign;
    }
    if (own(config, 'risPlacement') && config.risPlacement !== undefined) {
      const p = config.risPlacement;
      if (!p || !keysMatch(p, {positionM: 0, yawDeg: 0}) || !vector(p.positionM) || !finite(p.yawDeg) || p.yawDeg < -360 || p.yawDeg > 360) throw new Error('RIS placement requires finite X, Y, Z and yaw from −360° to 360°.');
      output.risPlacement = {positionM: p.positionM.slice(), yawDeg: p.yawDeg};
    }
    return output;
  }

  function geometryBoxes(definition) {
    const boxes = [];
    for (const wall of definition.walls) {
      const start = wall.startM, end = wall.endM, axis = start[1] === end[1] ? 0 : 1;
      const length = Math.hypot(end[0] - start[0], end[1] - start[1]), direction = end[axis] > start[axis] ? 1 : -1;
      const openings = wall.openings || [];
      const cuts = [...new Set([0, length, ...openings.flatMap(o => [o.offsetM, o.offsetM + o.widthM])])].sort((a, b) => a - b);
      let index = 0;
      for (let i = 0; i + 1 < cuts.length; i++) {
        const middle = (cuts[i] + cuts[i + 1]) / 2;
        const opening = openings.find(o => o.offsetM < middle && middle < o.offsetM + o.widthM);
        const ranges = opening ? [[0, opening.bottomM || 0], [(opening.bottomM || 0) + opening.heightM, wall.heightM]] : [[0, wall.heightM]];
        for (const range of ranges) {
          if (range[1] <= range[0]) continue;
          const span = [start[axis] + direction * cuts[i], start[axis] + direction * cuts[i + 1]].sort((a, b) => a - b);
          const cross = [start[1 - axis] - wall.thicknessM / 2, start[1 - axis] + wall.thicknessM / 2];
          boxes.push({id: wall.id + '-' + index++, wallId: wall.id, boundsM: axis === 0 ? [span, cross, range] : [cross, span, range], material: wall.material, role: 'wall'});
        }
      }
    }
    for (const volume of definition.volumes || []) if (volume.rfGeometry !== false) boxes.push({id: volume.id, boundsM: volume.boundsM, material: volume.material, role: volume.role});
    const [width, depth, height] = definition.roomSizeM;
    boxes.push({id: 'floor', boundsM: [[0, width], [0, depth], [-.12, 0]], material: definition.environment === 'outdoor' ? 'city_ground' : 'itu_concrete', role: 'floor'});
    if (definition.environment !== 'outdoor') boxes.push({id: 'ceiling', boundsM: [[0, width], [0, depth], [height, height + .12]], material: 'itu_plasterboard', role: 'ceiling'});
    return boxes;
  }

  function segmentHitsBounds(a, b, bounds, low = 0, high = 1) {
    for (let i = 0; i < bounds.length; i++) {
      const delta = b[i] - a[i], [minimum, maximum] = bounds[i];
      if (Math.abs(delta) < 1e-14) {
        if (a[i] < minimum || a[i] > maximum) return false;
      } else {
        const values = [(minimum - a[i]) / delta, (maximum - a[i]) / delta].sort((x, y) => x - y);
        low = Math.max(low, values[0]); high = Math.min(high, values[1]);
        if (high < low) return false;
      }
    }
    return high >= low;
  }

  function clearSegment(definition, a, b, suppliedBoxes) {
    if (!vector(a) || !vector(b)) return false;
    const length = distance(a, b);
    if (length <= 2 * EPS) return false;
    return !(suppliedBoxes || geometryBoxes(definition)).some(box => segmentHitsBounds(a, b, box.boundsM, EPS / length, 1 - EPS / length));
  }

  function apertureCorners(definition, site = definition.ris) {
    const [width, height] = definition.ris.sizeM, normal = site.normal, center = site.positionM;
    return [-1, 1].flatMap(h => [-1, 1].map(v => [center[0] - h * width / 2 * normal[1], center[1] + h * width / 2 * normal[0], center[2] + v * height / 2]));
  }

  function directionAngle(position, normal, target) {
    const delta = target.map((v, i) => v - position[i]), length = Math.hypot(...delta);
    if (length <= EPS) return null;
    return Math.acos(Math.max(-1, Math.min(1, delta.reduce((sum, v, i) => sum + v * normal[i], 0) / length))) * 180 / Math.PI;
  }

  function getPlacementChecks(definition, site = definition.ris) {
    if (!definition || !site || !vector(site.positionM) || !vector(site.normal) || Math.abs(Math.hypot(...site.normal) - 1) > 1e-12 || Math.abs(site.normal[2]) > 1e-12 || !Array.isArray(definition.ris.sizeM) || definition.ris.sizeM.length !== 2 || !definition.ris.sizeM.every(v => finite(v) && v > 0)) return {valid: false, eligible: false, reason: 'RIS dimensions and upright placement must be finite.', reasonCode: 'invalid_geometry', withinAngleLimit: false, clear: false};
    const corners = apertureCorners(definition, site), points = [site.positionM, ...corners], boxes = geometryBoxes(definition);
    const withinBounds = corners.every(point => point.every((v, i) => v >= 0 && v <= definition.roomSizeM[i]));
    // Exact upright rectangle/AABB intersection: horizontal line segment plus
    // vertical overlap catches walls crossing the aperture between its corners.
    const tangent = [-site.normal[1], site.normal[0]], halfWidth = definition.ris.sizeM[0] / 2, halfHeight = definition.ris.sizeM[1] / 2;
    const left = [site.positionM[0] - halfWidth * tangent[0], site.positionM[1] - halfWidth * tangent[1]];
    const right = [site.positionM[0] + halfWidth * tangent[0], site.positionM[1] + halfWidth * tangent[1]];
    const collisions = boxes.filter(box => {
      const bounds = box.boundsM;
      return site.positionM[2] + halfHeight > bounds[2][0] + EPS && site.positionM[2] - halfHeight < bounds[2][1] - EPS && segmentHitsBounds(left, right, bounds.slice(0, 2).map(pair => [pair[0] + EPS, pair[1] - EPS]));
    }).map(box => box.id);
    const overlapsDevice = [definition.transmitter, definition.receiver].some(device => {
      const d = device.positionM.map((v, i) => v - site.positionM[i]);
      return Math.abs(d[0] * site.normal[0] + d[1] * site.normal[1]) <= EPS && Math.abs(d[0] * tangent[0] + d[1] * tangent[1]) <= halfWidth + EPS && Math.abs(d[2]) <= halfHeight + EPS;
    });
    const incidence = points.map(p => directionAngle(p, site.normal, definition.transmitter.positionM));
    const outgoing = points.map(p => directionAngle(p, site.normal, definition.receiver.positionM));
    const maxIncidenceAngleDeg = incidence.every(finite) ? Math.max(...incidence) : null;
    const maxOutgoingAngleDeg = outgoing.every(finite) ? Math.max(...outgoing) : null;
    const angleLimitDeg = definition.ris.angleLimitDeg;
    const withinAngleLimit = [45, 60].includes(angleLimitDeg) && finite(maxIncidenceAngleDeg) && finite(maxOutgoingAngleDeg) && Math.max(maxIncidenceAngleDeg, maxOutgoingAngleDeg) <= angleLimitDeg;
    const illuminationClear = points.every(p => clearSegment(definition, p, definition.transmitter.positionM, boxes));
    const focusClear = points.every(p => clearSegment(definition, p, definition.receiver.positionM, boxes));
    const clear = illuminationClear && focusClear, valid = withinBounds && collisions.length === 0 && !overlapsDevice;
    const reasonCode = !withinBounds ? 'outside_house' : collisions.length ? 'collision' : overlapsDevice ? 'device_overlap' : !withinAngleLimit ? 'angle_ineligible' : !clear ? 'occluded' : null;
    const reason = reasonCode === 'outside_house' ? 'The RIS aperture extends outside the scene.' : reasonCode === 'collision' ? 'The RIS aperture intersects ' + collisions.join(', ') + '.' : reasonCode === 'device_overlap' ? 'The RIS aperture overlaps the transmitter or UE.' : reasonCode === 'angle_ineligible' ? 'Aperture incidence or focus exceeds the ' + angleLimitDeg + '° limit; the native run will keep this placement ineligible.' : reasonCode === 'occluded' ? 'Scene geometry blocks the transmitter–RIS–UE route; the native run will report the occluded placement.' : 'Placement is clear and within the ' + angleLimitDeg + '° limit.';
    return {valid, eligible: valid && withinAngleLimit && clear, reason, reasonCode, withinBounds, collisionFree: collisions.length === 0, collisionIds: collisions, overlapsDevice, cornersM: corners, maxIncidenceAngleDeg, maxOutgoingAngleDeg, withinAngleLimit, illuminationClear, focusClear, clear};
  }

  function validatePlacement(definition, site) {
    const checks = getPlacementChecks(definition, site);
    if (!checks.valid) throw new Error(checks.reason);
    return checks;
  }

  function deriveDefinition(base, config = {}) {
    if (!base || !['metaclaw.house-scene/1', 'metaclaw.coverage-scene/1'].includes(base.schema)) throw new Error('Unknown coverage source.');
    const selected = normalizeConfiguration(config), definition = clone(base);
    const outdoor=base.schema==='metaclaw.coverage-scene/1' && base.environment==='outdoor';
    if(base.schema==='metaclaw.coverage-scene/1' && !outdoor) throw new Error('Coverage source requires an outdoor environment.');
    if(outdoor) {
      if(selected.frequencyHz!==undefined && selected.frequencyHz!==900e6 || selected.angleLimitDeg!==undefined && selected.angleLimitDeg!==60) throw new Error('The city example requires 900 MHz and a 60° limit.');
      if(selected.baselineModel!==undefined && selected.baselineModel!==DEFAULT_BASELINE_MODEL) throw new Error('The city example supports only the native specular baseline.');
      selected.frequencyHz=900e6; selected.angleLimitDeg=60; selected.phaseDesign='closed_form_focus_v1';
    } else if(selected.frequencyHz!==undefined && ![5.8e9,60e9].includes(selected.frequencyHz)) throw new Error('The house example requires 5.8 GHz or 60 GHz.');
    if (!Object.keys(selected).length) return definition;
    // Solver mechanism selections join the effective definition (Python parity:
    // house_configuration.effective_definition) so display and native input agree.
    if (selected.maxReflectionDepth !== undefined) definition.solver = {...definition.solver, maxReflectionDepth: selected.maxReflectionDepth};
    if (selected.baselineModel !== undefined && selected.baselineModel !== DEFAULT_BASELINE_MODEL) definition.solver = {...definition.solver, baselineModel: selected.baselineModel};
    definition.frequencyHz = selected.frequencyHz ?? base.frequencyHz;
    definition.ris.sizeM = [definition.ris.columns * C / definition.frequencyHz / 2, definition.ris.rows * C / definition.frequencyHz / 2];
    definition.ris.angleLimitDeg = selected.angleLimitDeg ?? base.ris.angleLimitDeg;
    if (selected.phaseDesign) definition.ris.phaseDesign = selected.phaseDesign;
    definition.assumptions = definition.assumptions.map(text => text.replace('at ' + (base.frequencyHz / 1e9) + ' GHz', 'at ' + (definition.frequencyHz / 1e9) + ' GHz'));
    if (selected.risPlacement) {
      const placement = selected.risPlacement, yaw = placement.yawDeg * Math.PI / 180;
      definition.ris.positionM = placement.positionM.slice();
      definition.ris.normal = [Math.cos(yaw), Math.sin(yaw), 0];
      definition.ris.orientationRad = [yaw, 0, 0];
      definition.candidateSites = [{id: 'custom-ris', positionM: placement.positionM.slice(), normal: definition.ris.normal.slice(), orientationRad: definition.ris.orientationRad.slice()}];
    }
    const checks = getPlacementChecks(definition), tx = definition.transmitter.positionM, ue = definition.receiver.positionM, ris = definition.ris;
    const aperture = {cornersM: checks.cornersM, sampleScope: 'aperture centre and all four physical corners', maxIncidenceAngleDeg: checks.maxIncidenceAngleDeg, maxOutgoingAngleDeg: checks.maxOutgoingAngleDeg, withinAngleLimit: checks.withinAngleLimit, illuminationClear: checks.illuminationClear, focusClear: checks.focusClear, clear: checks.clear};
    const centreClear = clearSegment(definition, tx, ris.positionM) && clearSegment(definition, ris.positionM, ue);
    definition.geometricPaths.metasurface = {pointsM: [tx.slice(), ris.positionM.slice(), ue.slice()], bounceCount: 1, clear: checks.valid && centreClear && checks.clear && checks.withinAngleLimit, incidenceAngleDeg: directionAngle(ris.positionM, ris.normal, tx), outgoingAngleDeg: directionAngle(ris.positionM, ris.normal, ue), withinAngleLimit: checks.withinAngleLimit, aperture, lengthM: distance(tx, ris.positionM) + distance(ris.positionM, ue)};
    return definition;
  }

  function definitionsMatch(observed, expected) {
    if (!keysMatch(observed, expected)) return false;
    for (const key of Object.keys(expected)) {
      if (key === 'ris') {
        if (!keysMatch(observed.ris, expected.ris) || !Object.keys(expected.ris).every(k => ['normal', 'orientationRad', 'sizeM', 'apertureM'].includes(k) ? closeDerived(observed.ris[k], expected.ris[k]) : same(observed.ris[k], expected.ris[k]))) return false;
      } else if (key === 'candidateSites') {
        if (!Array.isArray(observed[key]) || observed[key].length !== expected[key].length || !expected[key].every((site, i) => keysMatch(observed[key][i], site) && Object.keys(site).every(k => ['normal', 'orientationRad'].includes(k) ? closeDerived(observed[key][i][k], site[k]) : same(observed[key][i][k], site[k])))) return false;
      } else if (key === 'geometricPaths') {
        if (!keysMatch(observed[key], expected[key]) || !Object.keys(expected[key]).every(k => k === 'metasurface' ? closeDerived(observed[key][k], expected[key][k]) : same(observed[key][k], expected[key][k]))) return false;
      } else if (!same(observed[key], expected[key])) return false;
    }
    return true;
  }

  const api = {FREQUENCIES_HZ, BASELINE_MODELS, DEFAULT_BASELINE_MODEL, REFLECTION_DEPTHS, DEFAULT_REFLECTION_DEPTH, normalizeConfiguration, deriveDefinition, getPlacementChecks, validatePlacement, geometryBoxes, clearSegment, apertureCorners, directionAngle, definitionsMatch, closeDerived};
  root.MetaClawHouseConfiguration = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof window !== 'undefined' ? window : globalThis);
