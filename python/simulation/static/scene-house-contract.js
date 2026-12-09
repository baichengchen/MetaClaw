/* Native house-result admission. No estimated coverage or design-ray fallback. */
(function (root) {
  'use strict';
  const C = 299792458;
  const HASH = /^[0-9a-f]{64}$/;
  const TYPES = ['los', 'specular', 'diffraction', 'scattering', 'ris'];
  const fail = message => { throw new Error('Native house result rejected: ' + message); };
  const check = (condition, message) => { if (!condition) fail(message); };
  const finite = value => typeof value === 'number' && Number.isFinite(value);
  const integer = value => Number.isInteger(value) && value >= 0;
  const same = globalThis.MetaClawYaml.equal;
  const near = (a, b, absolute = 1e-7, relative = 1e-6) => finite(a) && finite(b) && Math.abs(a - b) <= absolute + relative * Math.max(Math.abs(a), Math.abs(b));
  const nullableNear = (a, b) => a === null || b === null ? a === b : near(a, b);
  const vector = value => Array.isArray(value) && value.length === 3 && value.every(finite);
  const distance = (a, b) => Math.hypot(...a.map((value, i) => value - b[i]));
  const closePoint = (a, b, tolerance = 3e-5) => vector(a) && vector(b) && distance(a, b) <= tolerance;
  const rank = record => record.objectiveDbm === null ? -Infinity : record.objectiveDbm;
  const winner = records => records.reduce((best, item) => rank(item) > rank(best) ? item : best);
  const angle = (position, normal, target) => {
    const delta = target.map((value, i) => value - position[i]);
    const length = Math.hypot(...delta);
    check(length > 0, 'coincident RIS direction');
    return Math.acos(Math.max(-1, Math.min(1, delta.reduce((sum, value, i) => sum + value * normal[i], 0) / length))) * 180 / Math.PI;
  };

  function geometryBoxes(definition) {
    const boxes = [];
    for (const wall of definition.walls) {
      const start = wall.startM, end = wall.endM;
      const axis = start[1] === end[1] ? 0 : 1;
      const length = Math.hypot(end[0] - start[0], end[1] - start[1]);
      const direction = end[axis] > start[axis] ? 1 : -1;
      const openings = wall.openings || [];
      const cuts = [...new Set([0, length, ...openings.flatMap(o => [o.offsetM, o.offsetM + o.widthM])])].sort((a, b) => a - b);
      for (let i = 0; i < cuts.length - 1; i++) {
        const middle = (cuts[i] + cuts[i + 1]) / 2;
        const opening = openings.find(o => o.offsetM < middle && middle < o.offsetM + o.widthM);
        const ranges = opening ? [[0, opening.bottomM || 0], [(opening.bottomM || 0) + opening.heightM, wall.heightM]] : [[0, wall.heightM]];
        for (const range of ranges) {
          if (range[1] <= range[0]) continue;
          const span = [start[axis] + direction * cuts[i], start[axis] + direction * cuts[i + 1]].sort((a, b) => a - b);
          const cross = [start[1 - axis] - wall.thicknessM / 2, start[1 - axis] + wall.thicknessM / 2];
          boxes.push(axis === 0 ? [span, cross, range] : [cross, span, range]);
        }
      }
    }
    for (const volume of definition.volumes || []) if (volume.rfGeometry !== false) boxes.push(volume.boundsM);
    const [width, depth, height] = definition.roomSizeM;
    boxes.push([[0, width], [0, depth], [-.12, 0]]);
    if (definition.environment !== 'outdoor') boxes.push([[0, width], [0, depth], [height, height + .12]]);
    return boxes;
  }

  function clearSegment(a, b, boxes, clearance = 1e-6) {
    const length = distance(a, b);
    if (length <= 2 * clearance) return false;
    return !boxes.some(bounds => {
      let low = clearance / length, high = 1 - clearance / length;
      for (let i = 0; i < 3; i++) {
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
    });
  }

  function expectedReceivers(definition, step, boxes) {
    const receivers = [], [width, depth] = definition.roomSizeM;
    const outdoor=definition.environment==='outdoor',origin=outdoor?step/2:.5;
    const columns=outdoor?Math.floor(width/step):Math.floor((width-1)/step)+1;
    const rows=outdoor?Math.floor(depth/step):Math.floor((depth-1)/step)+1;
    for (let j = 0; j < rows; j++) {
      for (let i = 0; i < columns; i++) {
        const point = [origin + i * step, origin + j * step, definition.receiver.positionM[2]];
        if (!boxes.some(bounds => point.every((value, axis) => bounds[axis][0] - 1e-6 <= value && value <= bounds[axis][1] + 1e-6))) receivers.push(point);
      }
    }
    if (!receivers.some(point => same(point, definition.receiver.positionM))) receivers.push(definition.receiver.positionM.slice());
    return receivers;
  }

  function validateResult(result, request, baseDefinition, geometrySha256, sourceFormat) {
    const outdoor=baseDefinition?.schema==='metaclaw.coverage-scene/1' && baseDefinition.environment==='outdoor';
    const preset=outdoor?'city_reference':'house_reference';
    const sources=root.MetaClawCoverageSource || (typeof require==='function' ? require('./scene-coverage-source.js') : null);
    check(sources,'missing coverage source contract');
    const sourceFile=sources.boundFile(result,preset,sourceFormat);
    check(baseDefinition && (outdoor || baseDefinition.schema === 'metaclaw.house-scene/1'), 'unknown coverage source');
    check(HASH.test(geometrySha256), 'missing expected geometry hash');
    check(request && request.scenePreset === preset && (outdoor?[10,20]:[.5, 1]).includes(request.gridStepM) && Number.isInteger(request.maxCandidates) && request.maxCandidates >= 1 && request.maxCandidates <= 12, 'invalid requested scene');
    if(outdoor) check(request.frequencyHz===900e6 && request.angleLimitDeg===60 && request.phaseDesign==='closed_form_focus_v1','invalid city frequency, angle or phase request');
    check(Object.keys(request).every(key => ['scenePreset', 'gridStepM', 'maxCandidates', 'frequencyHz', 'risPlacement', 'angleLimitDeg', 'phaseDesign', 'baselineModel', 'maxReflectionDepth'].includes(key)), 'unknown request configuration field');
    // Sionna traces specular reflections only; a penetration baseline never belongs to this result schema.
    check(request.baselineModel === undefined || request.baselineModel === 'native_specular_v1', 'Sionna result cannot carry an analytical baseline model');
    check(request.maxReflectionDepth === undefined || [1, 2, 3].includes(request.maxReflectionDepth), 'invalid reflection depth request');
    const configured = ['frequencyHz', 'risPlacement', 'angleLimitDeg', 'phaseDesign', 'baselineModel', 'maxReflectionDepth'].some(key => Object.prototype.hasOwnProperty.call(request, key));
    const closedForm = request.phaseDesign === 'closed_form_focus_v1';
    let configuration = root.MetaClawHouseConfiguration;
    if (!configuration && typeof require === 'function') {
      const imported = require('./scene-house-configuration.js');
      configuration = imported.deriveDefinition ? imported : root.MetaClawHouseConfiguration;
    }
    check(!configured || configuration, 'missing house configuration validator');
    let definition = baseDefinition;
    if (configured) {
      try { definition = configuration.deriveDefinition(baseDefinition, request); configuration.validatePlacement(definition); }
      catch (error) { fail('invalid requested configuration: ' + error.message); }
    }
    const definitionMatches = (observed, expected) => configured ? configuration.definitionsMatch(observed, expected) : same(observed, expected);
    const derivedMatches = (observed, expected) => configured ? configuration.closeDerived(observed, expected) : same(observed, expected);
    let phaseDesigner = root.MetaClawHousePhase;
    if (closedForm && !phaseDesigner && typeof require === 'function') {
      const imported = require('./scene-house-phase.js'); phaseDesigner = imported.design ? imported : root.MetaClawHousePhase;
    }
    check(!closedForm || phaseDesigner, 'missing closed-form phase validator');
    check(result && result.schema === 'metaclaw.sionna-ris-result/1' && result.status === 'completed' && same(result.request, request), 'job/request mismatch');
    const versions = {sionna: '0.19.2', tensorflow: '2.15.1', mitsuba: '3.5.2', drjit: '0.4.6'};
    check(result.native && same(result.native.versions, versions) && result.native.variant === 'llvm_ad_rgb' && result.native.device === 'CPU', 'unrecognized native runtime');
    check(result.native.nativeModuleSha256 && Object.values(result.native.nativeModuleSha256).length >= 2 && Object.values(result.native.nativeModuleSha256).every(value => HASH.test(value)), 'missing native module identities');
    const scene = result.scene, binding = result.binding;
    check(scene?.schema === 'metaclaw.sionna-ris-house-scene/1' && scene.scenePreset === preset && scene.sourceSchema === definition.schema, 'unknown solved coverage schema');
    check(scene && definitionMatches(scene.houseDefinition, definition), 'displayed house differs from requested effective house');
    check(binding && binding.geometrySourceSha256 === geometrySha256 && scene.geometrySha256 === geometrySha256 && scene.sourceSha256 === geometrySha256 && HASH.test(binding.inputSha256), 'geometry/input binding mismatch');
    if (configured || scene.effectiveDefinitionSha256 !== undefined || binding.effectiveDefinitionSha256 !== undefined) {
      check(scene.baseGeometrySha256 === geometrySha256 && binding.baseGeometrySha256 === geometrySha256 && HASH.test(scene.effectiveDefinitionSha256) && scene.effectiveDefinitionSha256 === binding.effectiveDefinitionSha256, 'effective definition/base source binding mismatch');
      check(HASH.test(binding.sourceSha256?.['house_configuration.py']), 'missing configuration source identity');
    }
    for (const name of [sourceFile, 'house_scene.py', 'house_worker.py', 'scene.py', 'worker.py',...(outdoor?['city_scene.py']:[])]) check(HASH.test(binding.sourceSha256?.[name]), 'missing source identity ' + name);
    if (closedForm) check(HASH.test(binding.sourceSha256?.['ris_phase.py']), 'missing closed-form source identity');
    check(binding.sourceSha256[sourceFile] === geometrySha256, 'source geometry identity mismatch');
    for (const name of ['frequencyHz', 'roomSizeM', 'transmitter', 'receiver', 'solver']) check(same(scene[name], definition[name]), 'altered scene ' + name);
    check(definitionMatches({ris: scene.ris}, {ris: {...definition.ris, apertureM: definition.ris.sizeM[0]}}), 'altered surface model');
    check(same(scene.geometry, {walls: definition.walls, volumes: definition.volumes, rooms: definition.rooms}), 'altered solved geometry');
    check(definitionMatches({geometricPaths: scene.geometricPaths}, {geometricPaths: definition.geometricPaths}) && same(scene.assumptions, definition.assumptions) && scene.receiverHeightM === definition.receiver.positionM[2], 'altered source assumptions or geometric illustration');
    if (configured || result.materialsAtFrequencyHz !== undefined) check(result.materialsAtFrequencyHz === definition.frequencyHz, 'RF material frequency does not match the requested frequency');
    if(outdoor) {
      check(definition.frequencyHz===900e6 && definition.volumes.length===16 && definition.walls.length===0,'invalid sixteen-block city source');
      check(result.materials && same(Object.keys(result.materials).sort(),Object.keys(definition.materials).sort()),'city native material set differs from the explicit source');
      for(const [name,expected] of Object.entries(definition.materials)) {
        const actual=result.materials[name];
        check(same(Object.keys(actual).sort(),Object.keys(expected).sort()) && Object.keys(expected).every(key=>near(actual[key],expected[key],1e-8,1e-6)),'city native material constants differ from the source: '+name);
      }
    }
    check(result.evidence?.nativeExecution === true && result.evidence.nativePathGeometry === true && result.evidence.unitCellResponseImported === false && result.evidence.hardwareRISValidation === false && result.evidence.measuredRoomValidation === false && result.evidence.reflectionDepthConvergence === false && result.evidence.spatialGridConvergence === false, 'unsupported native, convergence or device evidence claim');
    const boxes = geometryBoxes(definition), receivers = expectedReceivers(definition, request.gridStepM, boxes);
    check(same(scene.receiversM, receivers), 'receiver grid differs from requested house');
    check(same(scene.shadowReceiverIndices, receivers.flatMap((point, i) => clearSegment(definition.transmitter.positionM, point, boxes) ? [] : [i])), 'geometric shadow receiver set mismatch');
    const targetIndex = receivers.findIndex(point => same(point, definition.receiver.positionM));
    check(scene.targetReceiverIndex === targetIndex && scene.ueReceiverIndex === targetIndex && same(scene.objectiveReceiverIndices, [targetIndex]), 'target UE objective mismatch');
    const zoneBounds = outdoor?definition.targetZone.boundsM:definition.rooms.find(room => room.id === 'bathroom').boundsM;
    const targetZone = receivers.flatMap((point, i) => point.slice(0, zoneBounds.length).every((value, axis) => zoneBounds[axis][0] < value && value < zoneBounds[axis][1]) ? [i] : []);
    check(targetZone.includes(targetIndex) && same(scene.bathroomReceiverIndices, targetZone), 'target zone mismatch');
    if(outdoor || scene.targetZoneReceiverIndices!==undefined) check(same(scene.targetZoneReceiverIndices,targetZone),'street target-zone receiver set mismatch');
    const sites = definition.candidateSites.slice(0, request.maxCandidates);
    check(definitionMatches({candidateSites: scene.mountSites}, {candidateSites: sites}) && Array.isArray(result.candidates) && result.candidates.length === sites.length, 'candidate search mismatch');
    const offsets = closedForm ? [] : [0, Math.PI / 2, Math.PI, 3 * Math.PI / 2];
    check(same(scene.phaseOffsetsRad, offsets), 'changed phase search');
    check(closedForm ? scene.phaseDesign === request.phaseDesign : scene.phaseDesign === undefined, 'changed phase design method');
    const angleLimit = definition.ris.angleLimitDeg;
    const tx = definition.transmitter.positionM, ue = definition.receiver.positionM;
    // Float32 coordinates lose absolute precision at city distances. Permit at
    // most two ULPs per coordinate; retain the existing 30µm house tolerance.
    const coordinateTolerance = point => point.map(v=>outdoor?Math.max(3e-5,2*Math.pow(2,Math.floor(Math.log2(Math.max(Math.abs(v),2**-126)))-23)):3e-5);
    const nativePoint = (actual,expected) => outdoor?vector(actual) && vector(expected) && actual.every((v,i)=>Math.abs(v-expected[i])<=coordinateTolerance(expected)[i]):closePoint(actual,expected);

    function summary(powers, indices, observed) {
      const samples = indices.map(i => powers[i]), available = samples.filter(value => value !== null);
      const count = Math.max(1, Math.ceil(.1 * samples.length));
      const full = samples.length > 0 && available.length === samples.length;
      const mean = available.length ? available.reduce((a, b) => a + b, 0) / available.length : null;
      const weak = full ? available.slice().sort((a, b) => a - b).slice(0, count).reduce((a, b) => a + b, 0) / count : null;
      check(observed && observed.sampleCount === samples.length && observed.reachableSampleCount === available.length && observed.noPathSampleCount === samples.length - available.length && observed.weakReceiverCount === count, 'zone sample statistics mismatch');
      check(nullableNear(observed.meanReceivedPowerDbm, full ? mean : null) && nullableNear(observed.meanReachablePowerDbm, mean) && nullableNear(observed.weakDecileMeanDbm, weak), 'zone power statistics mismatch');
    }

    function validatePaths(record, placement) {
      const evidence = record.targetPaths;
      check(evidence?.schema === 'metaclaw.sionna-native-paths/1' && evidence.source === 'Sionna Paths.vertices / objects / cir' && evidence.receiverIndex === targetIndex && nativePoint(evidence.positionM, ue), 'native UE path binding mismatch');
      check(Array.isArray(evidence.paths) && evidence.displayedPathCount === evidence.paths.length && evidence.maxDisplayedPerType === 12, 'invalid native path display bound');
      check(evidence.totalValidPathCount === record.validPathCounts[targetIndex] && evidence.truncated === (evidence.paths.length < evidence.totalValidPathCount), 'native path count mismatch');
      check(TYPES.every(type => integer(evidence.pathCountsByType?.[type])) && Object.keys(evidence.pathCountsByType).length === TYPES.length, 'invalid path type counts');
      check(TYPES.reduce((sum, type) => sum + evidence.pathCountsByType[type], 0) === evidence.totalValidPathCount, 'path type totals mismatch');
      const slots = new Set(), originals = new Set(), displayed = Object.fromEntries(TYPES.map(type => [type, 0]));
      let realSum = 0, imagSum = 0;
      for (const path of evidence.paths) {
        check(TYPES[path.typeCode] === path.type && [0, 1, 4].includes(path.typeCode), 'unsupported native path type');
        check(integer(path.nativePathIndex) && integer(path.cirSlotIndex) && path.cirSlotIndex < record.nativePathSlots && !slots.has(path.cirSlotIndex) && !originals.has(path.nativePathIndex), 'duplicate or invalid native path slot');
        slots.add(path.cirSlotIndex); originals.add(path.nativePathIndex); displayed[path.type]++;
        check(Array.isArray(path.pointsM) && path.pointsM.every(vector) && nativePoint(path.pointsM[0], tx) && nativePoint(path.pointsM.at(-1), ue), 'native path endpoints differ from transmitter/UE');
        const interactions = path.pointsM.length - 2;
        check(integer(interactions) && path.interactionCount === interactions && path.bounceCount === interactions && Array.isArray(path.objectIndices) && path.objectIndices.length === interactions && path.objectIndices.every(integer), 'native interaction geometry mismatch');
        check(path.specularReflectionCount === (path.type === 'specular' ? interactions : 0) && path.risInteractionCount === (path.type === 'ris' ? interactions : 0), 'native bounce classification mismatch');
        check(path.type === 'specular' ? interactions >= 1 && interactions <= definition.solver.maxReflectionDepth : interactions === (path.type === 'ris' ? 1 : 0), 'native bounce count outside solver scope');
        if (path.type === 'ris') {
          check(placement, 'baseline contains a RIS path');
          const point = path.pointsM[1], delta = point.map((value, i) => value - placement.positionM[i]);
          const tolerance=coordinateTolerance(placement.positionM),horizontalTolerance=outdoor?tolerance[0]*Math.abs(placement.normal[1])+tolerance[1]*Math.abs(placement.normal[0]):3e-5;
          const normalTolerance=outdoor?tolerance.reduce((sum,v,i)=>sum+v*Math.abs(placement.normal[i]),0):3e-5;
          check(Math.abs(delta.reduce((sum, value, i) => sum + value * placement.normal[i], 0)) <= normalTolerance, 'native RIS point is off its plane');
          const yaw = placement.orientationRad[0], horizontal = -Math.sin(yaw) * delta[0] + Math.cos(yaw) * delta[1];
          check(Math.abs(horizontal) <= definition.ris.sizeM[0] / 2 + horizontalTolerance && Math.abs(delta[2]) <= definition.ris.sizeM[1] / 2 + tolerance[2], 'native RIS point lies outside aperture');
          if (closedForm) {
            const spacing=C/definition.frequencyHz/2;
            const col=horizontal/spacing+(definition.ris.columns-1)/2,row=(definition.ris.rows-1)/2-delta[2]/spacing;
            check(Math.round(col)>=0 && Math.round(col)<definition.ris.columns && Math.round(row)>=0 && Math.round(row)<definition.ris.rows && Math.abs(col-Math.round(col))*spacing<=horizontalTolerance && Math.abs(row-Math.round(row))*spacing<=tolerance[2], 'native RIS point is not a designed cell centre');
          }
        }
        for (let i = 0; i < path.pointsM.length - 1; i++) check(clearSegment(path.pointsM[i], path.pointsM[i + 1], boxes, 1e-4), 'native displayed path crosses solid geometry');
        const length = path.pointsM.slice(1).reduce((sum, point, i) => sum + distance(path.pointsM[i], point), 0);
        check(near(path.delaySeconds, length / C, 1e-12, 5e-5), 'native absolute delay disagrees with path length');
        check(Array.isArray(path.coefficientComplex) && path.coefficientComplex.length === 2 && path.coefficientComplex.every(finite), 'invalid native path coefficient');
        const [real, imag] = path.coefficientComplex, gain = real * real + imag * imag;
        check(gain > 0 && near(path.pathGainLinear, gain, 1e-30, 1e-6), 'native path coefficient/power mismatch');
        realSum += real; imagSum += imag;
      }
      for (const type of TYPES) check(displayed[type] === Math.min(12, evidence.pathCountsByType[type]), 'missing or excessive displayed native paths');
      if (!evidence.truncated) check(near(record.channel[targetIndex][0], realSum, 1e-15, 1e-5) && near(record.channel[targetIndex][1], imagSum, 1e-15, 1e-5), 'complete native UE paths do not sum to its channel');
    }

    function validateRecord(record, placement) {
      for (const name of ['channel', 'pathGainLinear', 'receivedPowerDbm', 'receiverStatus', 'validPathCounts']) check(Array.isArray(record[name]) && record[name].length === receivers.length, 'receiver array length mismatch: ' + name);
      check(integer(record.nativePathSlots) && finite(record.seconds) && record.seconds >= 0, 'invalid native evaluation dimensions or timing');
      for (let i = 0; i < receivers.length; i++) {
        const channel = record.channel[i];
        check(Array.isArray(channel) && channel.length === 2 && channel.every(finite), 'invalid native coherent channel');
        const gain = channel[0] ** 2 + channel[1] ** 2, power = gain > 0 ? definition.transmitter.powerDbm + 10 * Math.log10(gain) : null;
        check(near(record.pathGainLinear[i], gain, 1e-30, 1e-6) && nullableNear(record.receivedPowerDbm[i], power), 'coefficient/received power mismatch');
        const count = record.validPathCounts[i];
        check(integer(count) && count <= record.nativePathSlots && (count > 0 || gain === 0), 'invalid native receiver path count');
        check(record.receiverStatus[i] === (gain > 0 ? 'native_path' : count === 0 ? 'no_native_path' : 'native_zero_power'), 'incorrect unavailable native power status');
        if (closedForm) {
          const parts = record.componentChannels;
          check(parts && ['nonRis', 'ris'].every(key => Array.isArray(parts[key]) && parts[key].length === receivers.length && Array.isArray(parts[key][i]) && parts[key][i].length === 2 && parts[key][i].every(finite)), 'invalid native component channels');
          check(parts.nonRis[i].every((v,axis) => near(channel[axis],v+parts.ris[i][axis],1e-14,1e-8)), 'native component channels do not sum to the total');
          if (!placement) check(parts.ris[i].every(v => v === 0) && same(parts.nonRis[i],channel), 'no-RIS baseline contains a RIS component');
        }
      }
      check(record.weakReceiverCount === 1 && same(record.objectiveReceiverIndices, [targetIndex]) && nullableNear(record.objectiveDbm, record.receivedPowerDbm[targetIndex]) && near(record.objectiveGainLinear, record.pathGainLinear[targetIndex], 1e-30), 'target objective does not match native UE');
      if(!outdoor) summary(record.receivedPowerDbm, targetZone, record.zoneStatistics?.bathroom);
      if(outdoor || record.zoneStatistics?.targetZone!==undefined) summary(record.receivedPowerDbm,targetZone,record.zoneStatistics?.targetZone);
      summary(record.receivedPowerDbm, receivers.map((_, i) => i), record.zoneStatistics?.fullGrid);
      validatePaths(record, placement);
    }

    const complex = value => Array.isArray(value) && value.length === 2 && value.every(finite);
    const magnitude = value => Math.hypot(...value);
    const complexDifference = (a,b) => Math.hypot(a[0]-b[0],a[1]-b[1]);
    const rotate = (value,delta) => [value[0]*Math.cos(delta)-value[1]*Math.sin(delta),value[0]*Math.sin(delta)+value[1]*Math.cos(delta)];
    const wrapSigned = value => ((value+Math.PI)%(2*Math.PI)+2*Math.PI)%(2*Math.PI)-Math.PI;
    function phaseMatch(observed,expected) {
      if (finite(expected)) return near(observed,expected,2e-10,1e-12);
      if (Array.isArray(expected)) return Array.isArray(observed) && observed.length === expected.length && observed.every((v,i)=>phaseMatch(v,expected[i]));
      return same(observed,expected);
    }
    function validateClosedForm(candidate,site,label,placement) {
      const expected = phaseDesigner.design(definition,site), design = candidate.phaseDesign;
      check(design && Object.keys(expected).every(key=>phaseMatch(design[key],expected[key])), 'closed-form phase design differs from requested geometry');
      check(Object.keys(design).every(key=>Object.hasOwn(expected,key)||['globalOffsetRad','globalAlignment'].includes(key)), 'unknown phase design evidence');
      check(Array.isArray(candidate.phaseTrials) && candidate.phaseTrials.length === 2, 'closed-form design needs a reference and verification solve');
      const [reference,verification] = candidate.phaseTrials;
      for (const [index,trial] of candidate.phaseTrials.entries()) {
        check(trial.id === label+'-phase-'+index, 'invalid closed-form trial identity');
        validateRecord(trial,placement);
        const offset = index ? design.globalOffsetRad : 0;
        check(near(trial.phaseOffsetRad,offset,1e-12,0), 'native phase offset differs from closed-form design');
        const targetProfile = expected.phaseProfileRad.map(mode=>mode.map(row=>row.map(v=>Math.fround(v+offset))));
        check(phaseMatch(trial.phaseProfileRad,targetProfile), 'native phase profile differs from the designed profile');
      }
      const alignment = design.globalAlignment;
      const b=reference.componentChannels.nonRis[targetIndex],g=reference.componentChannels.ris[targetIndex];
      const reason=magnitude(g)===0?'no_ris_component':magnitude(b)===0?'no_non_ris_component':null;
      const delta=reason?0:wrapSigned(Math.atan2(b[1],b[0])-Math.atan2(g[1],g[0]));
      const rotated=rotate(g,delta),predicted=b.map((v,i)=>v+rotated[i]);
      check(alignment?.schema === 'metaclaw.ris-global-phase-alignment/1' && alignment.verified === true && alignment.degenerateReason === reason, 'invalid global phase alignment evidence');
      check(alignment.referenceTrialId === reference.id && alignment.verificationTrialId === verification.id, 'global phase trial binding mismatch');
      check(near(design.globalOffsetRad,delta,2e-10,0) && near(alignment.globalOffsetRad,delta,2e-10,0) && design.globalOffsetRad>=-Math.PI && design.globalOffsetRad<Math.PI, 'global phase is not the closed-form single-UE optimum');
      check(same(alignment.referenceNonRisChannel,b) && same(alignment.referenceRisChannel,g) && complex(alignment.predictedTargetChannel) && complexDifference(alignment.predictedTargetChannel,predicted)<=1e-14 && same(alignment.verifiedTargetChannel,verification.channel[targetIndex]), 'global phase channel binding mismatch');
      check(alignment.coefficientRotationRelativeTolerance===.002 && alignment.coefficientRotationAbsoluteTolerance===1e-12 && finite(alignment.maxCoefficientRotationError) && alignment.maxCoefficientRotationError>=0 && finite(alignment.maxChannelRotationError) && alignment.maxChannelRotationError>=0, 'invalid native phase rotation verification limits');
      check(reference.nativePathSlots===verification.nativePathSlots && same(reference.validPathCounts,verification.validPathCounts), 'phase alignment changed native path dimensions');
      let maximumChannelError=0;
      for(let i=0;i<receivers.length;i++) {
        check(same(reference.componentChannels.nonRis[i],verification.componentChannels.nonRis[i]), 'global phase changed a non-RIS component');
        const moved=rotate(reference.componentChannels.ris[i],delta),a=reference.componentChannels.nonRis[i];
        const error=complexDifference(verification.channel[i],a.map((v,k)=>v+moved[k]));
        maximumChannelError=Math.max(maximumChannelError,error);
        check(error<=1e-12*reference.nativePathSlots+.002*Math.max(magnitude(reference.componentChannels.ris[i]),magnitude(verification.componentChannels.ris[i])), 'native receiver channel does not obey the global phase rotation');
      }
      check(near(alignment.maxChannelRotationError,maximumChannelError,2e-14,1e-5) && maximumChannelError<=reference.nativePathSlots*alignment.maxCoefficientRotationError+2e-14, 'native phase rotation residual does not match channel evidence');
      const originals=new Map(reference.targetPaths.paths.map(path=>[path.cirSlotIndex,path]));
      for(const path of verification.targetPaths.paths) {
        const original=originals.get(path.cirSlotIndex);
        if(!original) continue; // Native top-12 ordering can change for tied cell powers.
        for(const key of ['nativePathIndex','typeCode','pointsM','objectIndices','delaySeconds']) check(same(path[key],original[key]), 'global phase changed displayed native geometry');
        const target=path.type==='ris'?rotate(original.coefficientComplex,delta):original.coefficientComplex;
        const error=complexDifference(path.coefficientComplex,target);
        check(error<=1e-12+.002*magnitude(original.coefficientComplex) && error<=alignment.maxCoefficientRotationError+2e-14, 'displayed native coefficient did not obey the verified phase rotation');
      }
      for(const key of Object.keys(verification)) if(!['id','seconds'].includes(key)) check(same(candidate[key],verification[key]), 'candidate differs from the verified closed-form trial: '+key);
    }

    check(result.baseline?.id === 'baseline', 'missing no-RIS baseline');
    validateRecord(result.baseline, null);
    const evaluated = [];
    for (let i = 0; i < sites.length; i++) {
      const candidate = result.candidates[i], site = sites[i], label = 'candidate-' + String(i + 1).padStart(3, '0');
      check(candidate && candidate.id === label, 'candidate order/id mismatch');
      const incidence = angle(site.positionM, site.normal, tx), outgoing = angle(site.positionM, site.normal, ue);
      if (candidate.status !== 'evaluated') {
        check(['angle_ineligible', 'occluded'].includes(candidate.status) && definitionMatches({candidateSites: [candidate.site]}, {candidateSites: [site]}), 'unsupported unevaluated candidate');
        // Skipped-site reasons are checked independently at centre and all aperture corners.
        const yaw = site.orientationRad[0], halfWidth = definition.ris.sizeM[0] / 2, halfHeight = definition.ris.sizeM[1] / 2;
        const corners = [-1, 1].flatMap(h => [-1, 1].map(v => [site.positionM[0] - Math.sin(yaw) * h * halfWidth, site.positionM[1] + Math.cos(yaw) * h * halfWidth, site.positionM[2] + v * halfHeight]));
        const points = [site.positionM, ...corners];
        check(candidate.status === 'angle_ineligible' ? points.some(p => angle(p, site.normal, tx) > angleLimit || angle(p, site.normal, ue) > angleLimit) : points.some(p => !clearSegment(tx, p, boxes) || !clearSegment(p, ue, boxes)), 'site was skipped without the declared physical reason');
        continue;
      }
      const placement = candidate.placement;
      for (const key of Object.keys(site)) check(['normal', 'orientationRad'].includes(key) ? derivedMatches(placement?.[key], site[key]) : same(placement?.[key], site[key]), 'candidate placement differs from requested mount');
      check(placement.focusReceiverIndex === targetIndex && same(placement.focusM, ue) && near(placement.incidenceAngleDeg, incidence) && near(placement.outgoingFocusAngleDeg, outgoing) && incidence <= angleLimit && outgoing <= angleLimit, 'invalid physical focus/angle');
      check(clearSegment(tx, placement.positionM, boxes) && clearSegment(placement.positionM, ue, boxes), 'occluded RIS placement');
      const yaw = site.orientationRad[0], halfWidth = definition.ris.sizeM[0] / 2, halfHeight = definition.ris.sizeM[1] / 2;
      const corners = [-1, 1].flatMap(h => [-1, 1].map(v => [site.positionM[0] - Math.sin(yaw) * h * halfWidth, site.positionM[1] + Math.cos(yaw) * h * halfWidth, site.positionM[2] + v * halfHeight]));
      check(corners.every(point => angle(point, site.normal, tx) <= angleLimit && angle(point, site.normal, ue) <= angleLimit && clearSegment(tx, point, boxes) && clearSegment(point, ue, boxes)), 'RIS aperture corner violates angle or visibility boundary');
      const aperture = placement.apertureChecks;
      check(aperture && aperture.withinAngleLimit === true && aperture.illuminationClear === true && aperture.focusClear === true && aperture.clear === true && near(aperture.maxIncidenceAngleDeg, Math.max(...corners.map(point => angle(point, site.normal, tx)))) && near(aperture.maxOutgoingAngleDeg, Math.max(...corners.map(point => angle(point, site.normal, ue)))), 'aperture evidence mismatch');
      check(Array.isArray(aperture.cornersM) && aperture.cornersM.length === 4 && aperture.cornersM.every(point => corners.some(expected => closePoint(point, expected, 1e-8))), 'aperture corner coordinates mismatch');
      check(Array.isArray(candidate.risSizeM) && candidate.risSizeM.length === 2 && candidate.risSizeM.every((value, axis) => near(value, definition.ris.sizeM[axis], 1e-6)), 'native/displayed aperture mismatch');
      if(closedForm) validateClosedForm(candidate,site,label,placement);
      else {
      check(Array.isArray(candidate.phaseTrials) && candidate.phaseTrials.length === 4, 'phase trial count mismatch');
      for (let phase = 0; phase < 4; phase++) {
        const trial = candidate.phaseTrials[phase];
        check(trial.id === label + '-phase-' + phase && near(trial.phaseOffsetRad, offsets[phase]) && (trial.objectiveDbm === null || finite(trial.objectiveDbm)) && finite(trial.seconds) && trial.seconds >= 0, 'invalid native phase trial');
      }
      const phaseWinner = winner(candidate.phaseTrials);
      check(nullableNear(candidate.objectiveDbm, phaseWinner.objectiveDbm) && near(candidate.phaseOffsetRad, phaseWinner.phaseOffsetRad), 'candidate is not its evaluated phase winner');
      }
      check(near(candidate.seconds, candidate.phaseTrials.reduce((sum, phase) => sum + phase.seconds, 0)), 'phase timing mismatch');
      check(Array.isArray(candidate.phaseProfileRad) && candidate.phaseProfileRad.length === 1 && candidate.phaseProfileRad[0].length === definition.ris.rows && candidate.phaseProfileRad[0].every(row => Array.isArray(row) && row.length === definition.ris.columns && row.every(finite)), 'invalid native phase profile');
      validateRecord(candidate, placement);
      check(nullableNear(candidate.improvementDb, result.baseline.objectiveDbm === null || candidate.objectiveDbm === null ? null : candidate.objectiveDbm - result.baseline.objectiveDbm), 'candidate improvement mismatch');
      evaluated.push(candidate);
    }
    const best = winner([result.baseline, ...evaluated]);
    check(same(result.best, best), 'displayed best record differs from the actual evaluated winner');
    check(nullableNear(result.improvementDb, best.objectiveDbm === null || result.baseline.objectiveDbm === null ? null : best.objectiveDbm - result.baseline.objectiveDbm), 'overall improvement mismatch');
    check(same(result.pathEvidence?.baseline, result.baseline.targetPaths.paths) && same(result.pathEvidence?.metasurface, best.targetPaths.paths), 'top-level native path evidence mismatch');
    check(Array.isArray(result.receiverImprovementDb) && result.receiverImprovementDb.length === receivers.length && result.receiverImprovementDb.every((value, i) => nullableNear(value, result.baseline.receivedPowerDbm[i] === null || best.receivedPowerDbm[i] === null ? null : best.receivedPowerDbm[i] - result.baseline.receivedPowerDbm[i])), 'receiver improvement mismatch');
    const newly = [], lost = [];
    for (let i = 0; i < receivers.length; i++) {
      if (result.baseline.receivedPowerDbm[i] === null && best.receivedPowerDbm[i] !== null) newly.push(i);
      if (result.baseline.receivedPowerDbm[i] !== null && best.receivedPowerDbm[i] === null) lost.push(i);
    }
    check(same(result.newlyReachableReceiverIndices, newly) && same(result.lostReceiverIndices, lost), 'reachability change mismatch');
    check(result.timing && finite(result.timing.setupSeconds) && finite(result.timing.totalSeconds) && result.timing.setupSeconds >= 0 && result.timing.totalSeconds >= result.timing.setupSeconds, 'invalid native timing');
    return {baseline: result.baseline, best, metasurface: evaluated.length ? winner(evaluated) : null};
  }
  const api = {validateResult};
  root.MetaClawHouseContract = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof window !== 'undefined' ? window : globalThis);
