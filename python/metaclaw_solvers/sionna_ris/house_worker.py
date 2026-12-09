"""Bounded native household coverage experiment in the isolated Sionna CPU runtime.

The shared house YAML supplies all geometry. Display paths come from Sionna's
vertices/objects tensors, never from the source's illustrative path candidates.
"""
from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path
import time
from metaclaw_core.yaml_io import loads, write_yaml

from .scene import DEFAULT_BASELINE_MODEL, DEFAULT_REFLECTION_DEPTH, REFLECTION_DEPTHS, angle_deg, request_contract
from metaclaw_core import yaml_io
from . import records
from .records import save, read
from .worker import native_identity


PATH_TYPES = {0: 'los', 1: 'specular', 2: 'diffraction', 3: 'scattering', 4: 'ris'}
MAX_DISPLAY_PATHS_PER_TYPE = 12
PHASE_ROTATION_RTOL = 0.002
PHASE_ROTATION_ATOL = 1e-12


def power_summary(powers, indices):
    """Keep true no-path samples explicit; do not introduce a synthetic dBm floor."""
    selected = [powers[i] for i in indices]
    finite = [p for p in selected if p is not None]
    count = max(1, math.ceil(.1 * len(selected)))
    complete = bool(selected) and len(finite) == len(selected)
    return {
        'sampleCount': len(selected), 'reachableSampleCount': len(finite),
        'noPathSampleCount': len(selected) - len(finite),
        'meanReceivedPowerDbm': sum(finite) / len(finite) if complete else None,
        'meanReachablePowerDbm': sum(finite) / len(finite) if finite else None,
        'weakDecileMeanDbm': sum(sorted(finite)[:count]) / count if complete else None,
        'weakReceiverCount': count,
    }


def result_rank(record):
    value = record['objectiveDbm']
    return value if value is not None else float('-inf')


def difference_db(before, after):
    return after - before if before is not None and after is not None else None


def split_native_channels(arrays, coefficients):
    """Split actual CIR coefficients without treating a preview polyline as a channel."""
    import numpy as np
    selection = np.asarray(arrays['cirPathIndices'])
    kinds = np.asarray(arrays['pathTypes'])[selection]
    values = np.asarray(coefficients)
    if values.ndim != 2 or values.shape[1] != len(kinds) or not np.isfinite(values).all():
        raise RuntimeError('Native phase alignment requires finite, slot-bound coefficients')
    return (values[:, kinds != 4].sum(axis=1, dtype=np.complex128),
            values[:, kinds == 4].sum(axis=1, dtype=np.complex128))


def global_phase_alignment(non_ris, ris):
    """Maximize |b + exp(j delta) g| for a fixed spatial profile at one receiver."""
    b, g = complex(non_ris), complex(ris)
    if not all(math.isfinite(v) for v in (b.real, b.imag, g.real, g.imag)):
        raise RuntimeError('Native phase alignment cannot use a nonfinite channel')
    reason = 'no_ris_component' if abs(g) == 0 else ('no_non_ris_component' if abs(b) == 0 else None)
    delta = 0.0 if reason else (math.atan2(b.imag, b.real) - math.atan2(g.imag, g.real) + math.pi) % (2 * math.pi) - math.pi
    expected = b + complex(math.cos(delta), math.sin(delta)) * g
    return {'globalOffsetRad': delta, 'degenerateReason': reason,
            'referenceNonRisChannel': [b.real, b.imag], 'referenceRisChannel': [g.real, g.imag],
            'predictedTargetChannel': [expected.real, expected.imag]}


def verify_native_phase_rotation(reference, verification, delta):
    """Require the second native solve to preserve geometry and rotate RIS coefficients.

    The fixed complex64 tolerance is declared before native evaluation. It covers
    native phase interpolation roundoff, not a change in topology or physics.
    """
    import numpy as np
    geometry = ('delaysSeconds', 'verticesM', 'objectIndices', 'pathTypes', 'pathMask',
                'sourcePositionsM', 'targetPositionsM', 'cirPathIndices')
    for key in geometry:
        if not np.array_equal(reference[key], verification[key]):
            raise RuntimeError('Native global phase alignment changed path geometry: ' + key)
    before = np.asarray(reference['coefficients'], dtype=np.complex128)
    actual = np.asarray(verification['coefficients'], dtype=np.complex128)
    if before.shape != actual.shape or not np.isfinite(actual).all():
        raise RuntimeError('Native global phase alignment returned invalid coefficient dimensions or values')
    kinds = np.asarray(reference['pathTypes'])[reference['cirPathIndices']]
    expected = before.copy()
    expected[:, kinds == 4] *= complex(math.cos(delta), math.sin(delta))
    errors = np.abs(actual - expected)
    tolerance = PHASE_ROTATION_ATOL + PHASE_ROTATION_RTOL * np.abs(before)
    if np.any(errors > tolerance):
        raise RuntimeError('Native RIS coefficients did not obey the verified global phase rotation')
    return {'verified': True, 'coefficientRotationRelativeTolerance': PHASE_ROTATION_RTOL,
            'coefficientRotationAbsoluteTolerance': PHASE_ROTATION_ATOL,
            'maxCoefficientRotationError': float(errors.max(initial=0)),
            'maxChannelRotationError': float(np.abs((actual-expected).sum(axis=1)).max(initial=0))}


def bind_explicit_materials(scene, definitions, radio_material_class):
    """Bind caller-declared RF constants to XML placeholders, never a visual BSDF."""
    if not isinstance(definitions,dict) or not definitions:
        raise ValueError('Outdoor coverage requires explicit radio-material definitions')
    for name, values in definitions.items():
        if not isinstance(name,str) or not name or not isinstance(values,dict):
            raise ValueError('Invalid explicit radio-material definition')
        if set(values)!={'relativePermittivity','conductivitySPerM'}:
            raise ValueError('Explicit radio materials require relativePermittivity and conductivitySPerM')
        eps,sigma=values['relativePermittivity'],values['conductivitySPerM']
        if any(type(v) not in (int,float) or not math.isfinite(v) for v in (eps,sigma)) or eps<1 or sigma<0:
            raise ValueError('Explicit radio material constants must be finite with permittivity >=1 and conductivity >=0')
        scene.add(radio_material_class(name,relative_permittivity=eps,conductivity=sigma))
    # Sionna 0.19.2 replaces the registry entry after assigning a placeholder.
    # Rebind meshes through the public setter so the registered material owns
    # their object IDs, which SolverBase uses to populate its material tensors.
    for obj in scene.objects.values():
        name=obj.radio_material.name
        if name not in definitions:
            raise RuntimeError('Native outdoor scene uses an undeclared RF material: '+name)
        obj.radio_material=scene.get(name)
    actual={obj.radio_material.name:obj.radio_material for obj in scene.objects.values()}
    if set(actual)!=set(definitions):
        raise RuntimeError('Native outdoor scene material assignments differ from the explicit source')
    for name,material in actual.items():
        expected=definitions[name]
        if material is not scene.get(name):
            raise RuntimeError('Native outdoor RF material registry is not bound to its mesh objects: '+name)
        object_ids={obj.object_id for obj in scene.objects.values() if obj.radio_material is material}
        if set(material.using_objects.numpy().tolist())!=object_ids:
            raise RuntimeError('Native outdoor RF material does not own the declared mesh object IDs: '+name)
        if material.is_placeholder or not math.isclose(float(material.relative_permittivity.numpy()),expected['relativePermittivity'],rel_tol=1e-6,abs_tol=1e-8) or not math.isclose(float(material.conductivity.numpy()),expected['conductivitySPerM'],rel_tol=1e-6,abs_tol=1e-8):
            raise RuntimeError('Native outdoor RF material binding failed: '+name)


def native_path_arrays(paths, coefficients):
    """Bind CIR slots to Sionna 0.19.2 geometry slots, including unclustered RIS.

    The official Paths.cir implementation selects types 0..4 before returning
    unclustered coefficients. Its geometry tensors retain the original slots.
    """
    import numpy as np
    kinds = np.asarray(paths.types.numpy())
    if kinds.ndim != 2 or kinds.shape[0] != 1:
        raise RuntimeError('Unexpected native path type shape')
    kinds = kinds[0]
    selection = np.flatnonzero(np.isin(kinds, list(PATH_TYPES)))
    vertices = np.asarray(paths.vertices.numpy())
    objects = np.asarray(paths.objects.numpy())
    mask = np.asarray(paths.targets_sources_mask.numpy())
    sources = np.asarray(paths.sources.numpy())
    targets = np.asarray(paths.targets.numpy())
    count = coefficients.shape[0]
    if (coefficients.ndim != 2 or coefficients.shape[1] != len(selection)
            or vertices.ndim != 5 or vertices.shape[1:] != (count, 1, len(kinds), 3)
            or objects.shape != vertices.shape[:-1] or mask.shape != (count, 1, len(kinds))
            or sources.shape != (1, 3) or targets.shape != (count, 3)):
        raise RuntimeError('Native path geometry is not bound to the CIR receiver/slot dimensions')
    if not np.isfinite(sources).all() or not np.isfinite(targets).all():
        raise RuntimeError('Nonfinite native path endpoint')
    return dict(verticesM=vertices, objectIndices=objects, pathTypes=kinds,
                pathMask=mask, sourcePositionsM=sources, targetPositionsM=targets,
                cirPathIndices=selection)


def target_path_evidence(arrays, coefficients, delays, receiver_index):
    """Return bounded, coefficient-bound native polylines for the selected UE."""
    import numpy as np
    paths = []
    selected = arrays['cirPathIndices']
    counts = {name: 0 for name in PATH_TYPES.values()}
    active = []
    for slot, original in enumerate(selected):
        coefficient = complex(coefficients[receiver_index, slot])
        if abs(coefficient) == 0:
            continue
        if not arrays['pathMask'][receiver_index, 0, original]:
            raise RuntimeError('Nonzero native coefficient has no valid native geometry')
        kind = int(arrays['pathTypes'][original])
        counts[PATH_TYPES[kind]] += 1
        active.append((kind, slot, int(original), coefficient))
    displayed = {name: 0 for name in PATH_TYPES.values()}
    for kind, slot, original, coefficient in sorted(active, key=lambda item: -abs(item[3])):
        name = PATH_TYPES[kind]
        if displayed[name] >= MAX_DISPLAY_PATHS_PER_TYPE:
            continue
        objects = arrays['objectIndices'][:, receiver_index, 0, original]
        interaction = objects != -1
        vertices = arrays['verticesM'][:, receiver_index, 0, original][interaction]
        delay = float(delays[receiver_index, slot])
        if not np.isfinite(vertices).all() or not math.isfinite(delay) or delay < 0:
            raise RuntimeError('Invalid native path vertices or absolute delay')
        points = [arrays['sourcePositionsM'][0].tolist(), *vertices.tolist(),
                  arrays['targetPositionsM'][receiver_index].tolist()]
        paths.append({
            'nativePathIndex': original, 'cirSlotIndex': slot, 'type': name, 'typeCode': kind,
            'pointsM': points, 'objectIndices': objects[interaction].astype(int).tolist(),
            'interactionCount': len(vertices),
            'bounceCount': len(vertices),
            'specularReflectionCount': len(vertices) if kind == 1 else 0,
            'risInteractionCount': len(vertices) if kind == 4 else 0,
            'coefficientComplex': [coefficient.real, coefficient.imag],
            'pathGainLinear': abs(coefficient) ** 2, 'delaySeconds': delay,
        })
        displayed[name] += 1
    return {
        'schema': 'metaclaw.sionna-native-paths/1', 'source': 'Sionna Paths.vertices / objects / cir',
        'receiverIndex': receiver_index, 'positionM': arrays['targetPositionsM'][receiver_index].tolist(),
        'pathCountsByType': counts, 'totalValidPathCount': len(active),
        'displayedPathCount': len(paths), 'truncated': len(paths) < len(active),
        'maxDisplayedPerType': MAX_DISPLAY_PATHS_PER_TYPE, 'paths': paths,
        'risCountMeaning': 'Unclustered cell contributions, not distinct macroscopic routes.',
    }


def select_house_focus(source, model, site):
    from .house_scene import clear_segment, aperture_checks
    position = site['positionM']
    tx = model['transmitter']['positionM']
    target_index = model['targetReceiverIndex']
    target = model['receiversM'][target_index]
    incidence = angle_deg(position, site['normal'], tx)
    outgoing = angle_deg(position, site['normal'], target)
    limit = model['ris']['angleLimitDeg']
    aperture = aperture_checks(source, site)
    if incidence > limit or outgoing > limit or not aperture['withinAngleLimit']:
        return None, 'angle_ineligible'
    if not clear_segment(source, tx, position) or not clear_segment(source, position, target) or not aperture['clear']:
        return None, 'occluded'
    return {**site, 'focusReceiverIndex': target_index, 'focusM': target,
            'incidenceAngleDeg': incidence, 'outgoingFocusAngleDeg': outgoing,
            'apertureChecks': aperture}, None


def run(output: Path, request):
    import numpy as np
    from . import house_scene
    from .house_configuration import effective_definition

    started = time.perf_counter()
    request = request_contract(request)
    if request['scenePreset'] not in {'house_reference','city_reference'}:
        raise ValueError('The coverage worker requires scenePreset house_reference or city_reference')
    if request.get('baselineModel', DEFAULT_BASELINE_MODEL) != DEFAULT_BASELINE_MODEL:
        # Sionna traces LOS, specular reflection and RIS only; it never substitutes an analytical wall model.
        raise ValueError('The Sionna adapter implements only baselineModel native_specular_v1; wall_penetration_v1 belongs to the WiTwin house adapter')
    depth = request.get('maxReflectionDepth', DEFAULT_REFLECTION_DEPTH)
    source_module=house_scene
    if request['scenePreset']=='city_reference':
        from . import city_scene as source_module
    output.mkdir(parents=True, exist_ok=True)
    source_raw = source_module.SOURCE_PATH.read_bytes()
    geometry_hash = hashlib.sha256(source_raw).hexdigest()
    base = source_module.validate_source(loads(source_raw))
    source = effective_definition(request,base)
    model = source_module.description(request,source)
    model['geometrySha256'] = geometry_hash
    model['baseGeometrySha256'] = geometry_hash
    model['ueReceiverIndex'] = model['targetReceiverIndex']
    model['houseDefinition'] = source
    if model['objectiveReceiverIndices'] != [model['targetReceiverIndex']]:
        raise ValueError('Coverage objective must be the declared target UE; zone statistics remain separate')
    if not (3 <= model['ris']['rows'] <= 32 and 3 <= model['ris']['columns'] <= 32):
        raise ValueError('House RIS dimensions must be from 3 by 3 through 32 by 32 cells')
    write_yaml(output / 'effective-house.yaml',source)
    effective_hash=hashlib.sha256((output/'effective-house.yaml').read_bytes()).hexdigest()
    model['effectiveDefinitionSha256']=effective_hash
    source_files = [Path(__file__), Path(house_scene.__file__), Path(__file__).with_name('house_configuration.py'), Path(__file__).with_name('scene.py'),
                    Path(__file__).with_name('worker.py'), Path(records.__file__), Path(yaml_io.__file__)]
    if source_module is not house_scene:source_files.append(Path(source_module.__file__))
    closed_form = request.get('phaseDesign') == 'closed_form_focus_v1'
    if closed_form:
        from metaclaw_core import ris_phase
        source_files.append(Path(ris_phase.__file__))
    source_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files}
    source_hashes[source_module.SOURCE_PATH.name] = geometry_hash
    (output / source_module.SOURCE_PATH.name).write_bytes(source_raw)
    save(output / 'input.yaml', {'request': request, 'scene': model, 'sourceSha256': source_hashes})
    input_hash = hashlib.sha256((output / 'input.yaml').read_bytes()).hexdigest()

    def progress(stage, **rest):
        save(output / 'progress.yaml', {'stage': stage, 'elapsedSeconds': time.perf_counter() - started, **rest})

    progress('loading_native_runtime')
    identity = native_identity()
    import sionna
    from sionna.rt import load_scene, PlanarArray, Transmitter, Receiver, RIS, RadioMaterial
    sionna.config.seed = 7
    scene_path = source_module.write_scene(output / 'scene', request,source)
    if source_module.source_sha256() != geometry_hash:
        raise RuntimeError('Coverage source changed while preparing the native scene')
    scene = load_scene(str(scene_path))
    scene.frequency = model['frequencyHz']
    if request['scenePreset']=='city_reference':
        bind_explicit_materials(scene,source['materials'],RadioMaterial)
    scene.tx_array = PlanarArray(num_rows=1, num_cols=1, vertical_spacing=.5,
                                horizontal_spacing=.5, pattern='iso', polarization='V')
    scene.rx_array = PlanarArray(num_rows=1, num_cols=1, vertical_spacing=.5,
                                horizontal_spacing=.5, pattern='iso', polarization='V')
    scene.synthetic_array = True
    tx = model['transmitter']['positionM']
    tx_power = model['transmitter']['powerDbm']
    scene.add(Transmitter(name='home_router', position=tx, power_dbm=tx_power))
    for index, position in enumerate(model['receiversM']):
        scene.add(Receiver(name=f'rx_{index:03}', position=position))
    materials = {}
    used_materials={obj.radio_material.name:obj.radio_material for obj in scene.objects.values()}
    for name,material in sorted(used_materials.items()):
        if material.is_placeholder:
            raise RuntimeError('Native scene still contains an undefined RF material: '+name)
        materials[name] = {'relativePermittivity': float(material.relative_permittivity.numpy()),
                          'conductivitySPerM': float(material.conductivity.numpy())}
    setup_seconds = time.perf_counter() - started

    def evaluate(label):
        tick = time.perf_counter()
        solver = model['solver']
        if solver['maxReflectionDepth'] != depth or depth not in REFLECTION_DEPTHS or solver['method'] != 'exhaustive':
            raise ValueError('House native worker requires the declared bounded exhaustive solver at the requested reflection depth')
        paths = scene.compute_paths(max_depth=depth, method='exhaustive', los=True, reflection=True,
                                    ris=True, diffraction=False, scattering=False)
        paths.normalize_delays = False
        a, tau = paths.cir(cluster_ris_paths=False)
        native = a.numpy()
        if native.ndim != 7 or native.shape[0] != 1 or native.shape[2:5] != (1, 1, 1) or native.shape[-1] != 1:
            raise RuntimeError('Unexpected native single-antenna coefficient shape')
        coefficients = native[0, :, 0, 0, 0, :, 0]
        delays = tau.numpy()
        if delays.shape != (1, len(model['receiversM']), 1, coefficients.shape[1]):
            raise RuntimeError('Unexpected native absolute delay shape')
        if coefficients.shape[0] != len(model['receiversM']) or not np.isfinite(coefficients).all():
            raise RuntimeError('Invalid native house coefficients')
        channel = coefficients.sum(axis=-1, dtype=np.complex128)
        gain = np.abs(channel) ** 2
        if not np.isfinite(gain).all():
            raise RuntimeError('Nonfinite native house power')
        powers = [float(tx_power + 10 * math.log10(value)) if value > 0 else None for value in gain]
        target_index = model['targetReceiverIndex']
        arrays = native_path_arrays(paths, coefficients)
        if not np.allclose(arrays['sourcePositionsM'][0], tx, rtol=0, atol=2e-6) or not np.allclose(arrays['targetPositionsM'], model['receiversM'], rtol=0, atol=2e-6):
            raise RuntimeError('Native path endpoints differ from the requested house geometry')
        evidence = target_path_evidence(arrays, coefficients, delays[0, :, 0, :], target_index)
        valid_counts = np.count_nonzero(np.abs(coefficients) > 0, axis=1).tolist()
        zone_indices=model.get('targetZoneReceiverIndices',model.get('bathroomReceiverIndices'))
        zone_stats={'targetZone':power_summary(powers,zone_indices),
                    'fullGrid':power_summary(powers,list(range(len(powers))))}
        if request['scenePreset']=='house_reference':zone_stats['bathroom']=zone_stats['targetZone']
        record = {
            'id': label, 'channel': [[float(z.real), float(z.imag)] for z in channel],
            'pathGainLinear': gain.tolist(), 'receivedPowerDbm': powers,
            'receiverStatus': ['native_path' if value > 0 else ('no_native_path' if count == 0 else 'native_zero_power') for value, count in zip(gain, valid_counts)],
            'objectiveDbm': powers[target_index], 'objectiveGainLinear': float(gain[target_index]),
            'weakReceiverCount': 1, 'objectiveReceiverIndices': [target_index],
            'seconds': time.perf_counter() - tick, 'nativePathSlots': int(coefficients.shape[1]),
            'validPathCounts': valid_counts,
            'targetPaths': evidence,
            'zoneStatistics': zone_stats,
        }
        if closed_form:
            non_ris, ris_channel = split_native_channels(arrays, coefficients)
            record['componentChannels'] = {
                'nonRis': [[float(v.real), float(v.imag)] for v in non_ris],
                'ris': [[float(v.real), float(v.imag)] for v in ris_channel],
            }
        np.savez_compressed(output / (label + '.npz'), coefficients=coefficients,
                            delaysSeconds=delays, **arrays)
        save(output / (label + '.yaml'), record)
        return record

    progress('baseline_native_solve', candidateCount=0)
    baseline = evaluate('baseline')
    best = baseline
    history = []
    progress('baseline_complete', candidateCount=0, bestObjectiveDbm=best['objectiveDbm'])
    for index, site in enumerate(model['mountSites']):
        label = f'candidate-{index + 1:03}'
        candidate, reason = select_house_focus(source, model, site)
        if candidate is None:
            history.append({'id': label, 'status': reason, 'site': site})
            continue
        progress('candidate_native_solve', candidateCount=index, candidateTotal=len(model['mountSites']),
                 bestObjectiveDbm=best['objectiveDbm'])
        ris = RIS('house_ris', position=candidate['positionM'], orientation=candidate['orientationRad'],
                  num_rows=model['ris']['rows'], num_cols=model['ris']['columns'])
        scene.add(ris)
        try:
            if not np.allclose(ris.size.numpy(), model['ris']['sizeM'], rtol=1e-6, atol=1e-6):
                raise RuntimeError('Native half-wavelength RIS aperture differs from the displayed source dimensions')
            if not np.allclose(ris.world_normal.numpy(), candidate['normal'], rtol=0, atol=1e-6):
                raise RuntimeError('Native RIS orientation differs from the source inward normal')
            trials = []
            phase_design = None
            if closed_form:
                phase_design = ris_phase.design(source, candidate)
                # Native cell order is column-major, top-to-bottom within each column.
                expected_cells = np.asarray(phase_design['cellPositionsM'], dtype=np.float64).transpose(1, 0, 2).reshape(-1, 3)
                coordinate_tolerance=np.maximum(2e-6,2*np.spacing(np.abs(expected_cells).astype(np.float32)))
                if np.any(np.abs(ris.cell_world_positions.numpy()-expected_cells)>coordinate_tolerance):
                    raise RuntimeError('Native RIS cells differ from the closed-form phase design coordinates')
                original_phase = np.asarray(phase_design['phaseProfileRad'], dtype=np.float64)
                ris.phase_profile.values = original_phase.astype(np.float32)
                ris.amplitude_profile.values = np.ones(original_phase.shape, dtype=np.float32)
                ris.amplitude_profile.mode_powers = np.ones(1, dtype=np.float32)
                reference = evaluate(label + '-phase-0')
                reference.update(phaseOffsetRad=0.0, phaseProfileRad=ris.phase_profile.values.numpy().tolist())
                save(output / (reference['id'] + '.yaml'), reference)
                trials.append(reference)
                target = model['targetReceiverIndex']
                components = reference['componentChannels']
                alignment = global_phase_alignment(complex(*components['nonRis'][target]), complex(*components['ris'][target]))
                offset = alignment['globalOffsetRad']
                ris.phase_profile.values = (original_phase + offset).astype(np.float32)
                winner = evaluate(label + '-phase-1')
                winner.update(phaseOffsetRad=offset, phaseProfileRad=ris.phase_profile.values.numpy().tolist())
                save(output / (winner['id'] + '.yaml'), winner)
                trials.append(winner)
                with np.load(output / (reference['id'] + '.npz'), allow_pickle=False) as first, np.load(output / (winner['id'] + '.npz'), allow_pickle=False) as second:
                    checked = verify_native_phase_rotation({key:first[key] for key in first.files}, {key:second[key] for key in second.files}, offset)
                phase_design = dict(phase_design, globalOffsetRad=offset, globalAlignment={
                    'schema':'metaclaw.ris-global-phase-alignment/1', **alignment, **checked,
                    'referenceTrialId':reference['id'], 'verificationTrialId':winner['id'],
                    'verifiedTargetChannel':winner['channel'][target],
                    'scope':'One global phase offset for the fixed geometric profile and selected UE; not a full-grid optimum.',
                })
            else:
                ris.focusing_lens(tx, candidate['focusM'])
                original_phase = ris.phase_profile.values.numpy().copy()
                for phase_index, offset in enumerate(model['phaseOffsetsRad']):
                    ris.phase_profile.values = original_phase + offset
                    trial = evaluate(label + f'-phase-{phase_index}')
                    trial.update(phaseOffsetRad=offset, phaseProfileRad=ris.phase_profile.values.numpy().tolist())
                    save(output / (trial['id'] + '.yaml'), trial)
                    trials.append(trial)
                winner = max(trials, key=result_rank)
            record = dict(winner, id=label, status='evaluated', placement=candidate,
                          phaseTrials=trials if closed_form else [{key: trial[key] for key in ['id', 'phaseOffsetRad', 'objectiveDbm', 'seconds']} for trial in trials],
                          seconds=sum(trial['seconds'] for trial in trials), risSizeM=ris.size.numpy().tolist(),
                          improvementDb=difference_db(baseline['objectiveDbm'], winner['objectiveDbm']))
            if phase_design is not None:
                record['phaseDesign'] = phase_design
            (output / (label + '.npz')).write_bytes((output / (winner['id'] + '.npz')).read_bytes())
            save(output / (label + '.yaml'), record)
            history.append(record)
            if result_rank(record) > result_rank(best):
                best = record
        finally:
            scene.remove('house_ris')
        progress('candidate_complete', candidateCount=index + 1, candidateTotal=len(model['mountSites']),
                 bestObjectiveDbm=best['objectiveDbm'])

    changes = [difference_db(before, after) for before, after in zip(baseline['receivedPowerDbm'], best['receivedPowerDbm'])]
    result = {
        'schema': 'metaclaw.sionna-ris-result/1', 'status': 'completed', 'request': request,
        'scene': model, 'native': identity, 'materialsAtFrequencyHz': model['frequencyHz'], 'materials': materials,
        'pathEvidence': {'baseline': baseline['targetPaths']['paths'], 'metasurface': best['targetPaths']['paths']},
        'baseline': baseline, 'candidates': history, 'best': best,
        'improvementDb': difference_db(baseline['objectiveDbm'], best['objectiveDbm']),
        'receiverImprovementDb': changes,
        'newlyReachableReceiverIndices': [i for i, (a, b) in enumerate(zip(baseline['receivedPowerDbm'], best['receivedPowerDbm'])) if a is None and b is not None],
        'lostReceiverIndices': [i for i, (a, b) in enumerate(zip(baseline['receivedPowerDbm'], best['receivedPowerDbm'])) if a is not None and b is None],
        'timing': {'setupSeconds': setup_seconds, 'totalSeconds': time.perf_counter() - started},
        'binding': {'source_format':source_module.SOURCE_FORMAT,'inputSha256': input_hash, 'sourceSha256': source_hashes, 'geometrySourceSha256': geometry_hash,
                    'baseGeometrySha256':geometry_hash,'effectiveDefinitionSha256':effective_hash},
        'evidence': {'nativeExecution': True, 'coverage': 'discrete coherent narrowband native receiver samples',
                     'nativePathGeometry': True, 'reflectionDepthConvergence': False, 'spatialGridConvergence': False,
                     'measuredRoomValidation': False, 'hardwareRISValidation': False, 'unitCellResponseImported': False},
        'limitations': [
            'Scene geometry is an illustrative design case, not a surveyed or measured environment.',
            f'Up to {depth} specular reflection{"s" if depth != 1 else ""}; no diffraction, diffuse scattering, wall transmission or atmospheric absorption.',
            'RIS uses ideal continuous phase and unit amplitude; no HFSS/WiTwin unit-cell response is imported.',
            'No-path samples stay null. Reported gains require finite baseline and candidate native received power.',
            'Sionna RIS path counts are unclustered cell contributions; the displayed subset is bounded per type.',
            'Single frequency, finite mount sites and discrete samples do not establish spatial or depth convergence.',
        ],
    }
    if source_module.source_sha256() != geometry_hash:
        raise RuntimeError('Coverage source changed during native execution')
    save(output / 'result.yaml', result)
    members = []
    for path in sorted(output.rglob('*')):
        if path.is_file() and path.name not in {'manifest.yaml', 'progress.yaml'}:
            raw = path.read_bytes()
            members.append({'path': path.relative_to(output).as_posix(), 'sha256': hashlib.sha256(raw).hexdigest(), 'bytes': len(raw)})
    save(output / 'manifest.yaml', {'schema': 'metaclaw.sionna-ris-manifest/1', 'files': members})
    progress('completed', candidateCount=len(history), bestObjectiveDbm=best['objectiveDbm'])
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--request', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    try:
        run(args.output, read(args.request,allow_legacy=False,max_bytes=2048))
    except Exception as exc:
        import traceback
        save(args.output / 'error.yaml', {'status': 'failed', 'error': str(exc), 'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()
