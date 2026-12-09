"""No-launch selected PEC box export using an explicit observed native donor.

This closed recipe changes copper only. A matching donor must already encode
the exact fixed dielectric geometry, static materials, port and band study.
The quantity callback is supplied by the solver integration; core imports no
native backend or alternative physical quantity parser.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import time

from .document import AedtDocument
from .static_inventory import inventory_text_aedt
from .transaction import publish_create_only, reject_locks, stable_read, validate_target_absent

SCHEMA = 'metaclaw.selected-box-aedt-export/1'
# Same physical bound criterion as the prior independent board-XY native audit.
GEOMETRY_ABS_TOLERANCE_MM = 1e-9
BASE = ('AnsoftProject', 'HFSSModel')
CORE = BASE + ('ModelSetup', 'GeometryCore')
OPS = CORE + ('GeometryOperations',)
BND = BASE + ('BoundarySetup', 'Boundaries')
ID_FIELDS = ('ID', 'BodyID', 'StartFaceID', 'StartEdgeID', 'StartVertexID',
             'TargetID', 'ParentPartID', 'TranformBaseOperationID')
LIMITATIONS = [
    'Unsolved static text export; native openability has not been checked this delivery.',
    'HFSS lumped modal1W source/radiation boundary are explicit comparison choices; HARP Gaussian source/CPML equivalence is unqualified.',
    'Finite ideal PEC copper retains thickness; no conductor loss or independent physical qualification.',
]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def literal(text, key):
    values = re.findall(r'(?m)^\s*' + re.escape(key) + r"='([^'\r\n]*)'\r?$", text)
    require(len(values) == 1, 'One native literal required: ' + key)
    return values[0]


def integer(text, key):
    values = re.findall(r'(?m)^\s*' + re.escape(key) + r'=(-?\d+)\r?$', text)
    require(len(values) == 1, 'One exact native integer required: ' + key)
    return int(values[0])


def replace_literal(text, key, value):
    pattern = r'(?m)^(\s*' + re.escape(key) + r"=)'[^'\r\n]*'(\r?)$"
    text, count = re.subn(pattern, lambda m: m[1] + repr(value) + m[2], text)
    require(count == 1, 'One scoped native literal edit required: ' + key)
    return text


def children(document, path, name):
    return [document.payload[b.start:b.end].decode('utf-8')
            for b in sorted(document._blocks, key=lambda b: b.start)
            if b.parent_path == path and b.name == name]


def parts(document):
    result = {}
    for text in children(document, OPS + ('ToplevelParts',), 'GeometryPart'):
        name = literal(text.split("$end 'Attributes'", 1)[0], 'Name')
        require(name not in result, 'Duplicate native geometry name')
        result[name] = text
    return result


def scoped_block(name, texts, depth):
    tab = '\t' * depth
    return tab + "$begin '" + name + "'\n" + ''.join(texts) + tab + "$end '" + name + "'\n"


def remap_box(text, offset):
    pattern = r'(?m)^(\s*(?:' + '|'.join(ID_FIELDS) + r')=)(-?\d+)(\r?)$'
    def replace(match):
        value = int(match[2])
        require(value == -1 or 5 <= value <= 33, 'Unobserved donor box identity')
        return match[1] + str(value + offset if value >= 5 else value) + match[3]
    return re.sub(pattern, replace, text)


def box_bounds(text, equal):
    # The observed donor uses a centered Box followed by one literal Move.
    # New output uses literal lower corners and a zero Move. No general native
    # expression evaluator is admitted here.
    out = []
    for axis in 'XYZ':
        size = literal(text, axis + 'Size')
        position = literal(text, axis + 'Position')
        center = re.fullmatch(r'-\(([^()]+)\)/2', position)
        if center:
            require(equal(size, center[1], dimension='length', default_unit='mm'),
                    'Observed centered box position differs from its dimension')
            position = '-' + size
            factor = .5
        else:
            factor = 1
        # Numeric values are read through the injected shared reader by asking
        # it to compare against a finite float round trip. Syntax/unit admission
        # and underflow refusal remain the shared reader's responsibility.
        def mm_value(raw):
            require(raw.endswith('mm'), 'Explicit observed millimetre literal required')
            try:
                value = float(raw[:-2])
            except ValueError as error:
                raise ValueError('Unsupported native box expression') from error
            require(equal(str(value) + 'mm', raw, dimension='length', default_unit='mm'),
                    'Invalid/nonfinite/underflowed native box literal')
            return value
        low = mm_value(position) * factor + mm_value(literal(text, 'TranslateVector' + axis))
        out.append((low, low + mm_value(size)))
    return [v for pair in out for v in pair]


def selected_source(model):
    require(isinstance(model, dict) and model.get('solver') == 'harp_v1', 'Canonical Rust HARP model required')
    scene, candidate = model['scene'], model['candidate']
    json.dumps(model, allow_nan=False)
    require(isinstance(candidate['id'], str) and 1 <= len(candidate['id']) <= 128,
            'Explicit bounded selected-candidate identity required')
    require(scene['schema'] == 'metaclaw.antenna-scene/1' and scene['units'] == 'm',
            'Axis-aligned canonical antenna scene in metres required')
    ids = candidate['conductor_ids']
    require(isinstance(ids, list) and len(ids) == len(set(ids)) and ids == scene['initial_conductor_ids'],
            'Exact ordered selected-candidate copper binding required')
    conductors = scene['conductors']
    require(len(conductors) <= 4096 and len({c['id'] for c in conductors}) == len(conductors),
            'Bounded unique canonical conductor catalogue required')
    by_id = {c['id']: c for c in conductors}
    require(all(i in by_id and by_id[i]['role'] == 'design' for i in ids), 'Selected optional conductor is missing')
    active = [c for c in conductors if c['role'] == 'fixed'] + [by_id[i] for i in ids]
    require(2 <= len(active) <= 2048 and all(c['kind'] == 'solid' for c in active),
            'Finite solid PEC boxes required; sheets/wires unsupported')
    require(all(set(c) == {'id', 'kind', 'role', 'bounds_m'} for c in active),
            'Unsupported selected conductor constitutive/geometry fields')
    pads = {'negative-pad': [0, .0018, -.0018, 0, .00005, .000068],
            'positive-pad': [0, .0018, .0006, .0024, .00005, .000068]}
    fixed = [c for c in active if c['role'] == 'fixed']
    require(len(fixed) == 2 and {c['id'] for c in fixed} == set(pads)
            and all(c['bounds_m'] == pads[c['id']] for c in fixed),
            'Exact fixed differential feed-pad geometry required')
    for box in active + scene['dielectrics']:
        bounds = box['bounds_m']
        require(isinstance(bounds, list) and len(bounds) == 6
                and all(type(v) in (int, float) and math.isfinite(v) for v in bounds)
                and all(bounds[i] < bounds[i + 1] for i in (0, 2, 4)), 'Finite positive axis-aligned box required')
    return scene, active


def check_foundation(document, model, equal, copper_count=31):
    require(callable(equal), 'Shared native quantity comparison callback is required')
    scene, active = selected_source(model)
    core_header = document.block_bytes(CORE).decode().split("$begin 'GeometryOperations'", 1)[0]
    require(literal(core_header, 'NativeKernel') == 'PARASOLID'
            and integer(core_header, 'NativeKernelVersionID') == 24
            and literal(core_header, 'Units') == 'mm', 'Observed millimetre Parasolid24 native dialect required')
    native = parts(document)
    copper = [name for name in native if re.fullmatch(r'Copper_\d{4}', name)]
    require(copper == [f'Copper_{i:04d}' for i in range(copper_count)]
            and set(native) == {*copper, 'SubstrateBody', 'HousingBody', 'PortSheet', 'Region'},
            'Observed finite-box donor family required')
    require(all(re.findall(r"OperationType='([^']+)'", native[n]) == ['Box', 'Move']
                for n in copper + ['SubstrateBody', 'HousingBody']), 'Unsupported donor geometry history')
    require(all(integer(text.split("$begin 'Operations'", 1)[0], 'PartCoordinateSystem') == 1
                and set(re.findall(r'(?m)^\s*ReferenceCoordSystemID=(\d+)\r?$', text)) == {'1'}
                for text in native.values()), 'Only explicit global board-XY donor coordinates supported')
    for name, identity in [('SubstrateBody', 'board'), ('HousingBody', 'housing-0')]:
        matches = [b for b in scene['dielectrics'] if b['id'] == identity]
        require(len(matches) == 1 and len(scene['dielectrics']) == 2, 'Exact donor dielectric roles required')
        require(all(equal(str(a) + 'mm', str(b * 1000) + 'mm', dimension='length', default_unit='mm',
                          rel_tol=0, abs_tol=GEOMETRY_ABS_TOLERANCE_MM)
                    for a, b in zip(box_bounds(native[name], equal), matches[0]['bounds_m'])),
                'Canonical dielectric bounds differ from the observed donor')
    materials = document.block_bytes(('AnsoftProject', 'Definitions', 'Materials')).decode()
    mdoc = AedtDocument(("$begin 'AnsoftProject'\n" + materials + "$end 'AnsoftProject'\n").encode())
    require({m['id'] for m in scene['materials']} == {'substrate', 'plastic'}, 'Only explicit isotropic static materials supported')
    for source_id, name in [('substrate', 'Substrate'), ('plastic', 'Housing')]:
        material = next(m for m in scene['materials'] if m['id'] == source_id)
        raw = mdoc.block_bytes(('AnsoftProject', 'Materials', name)).decode()
        require(set(material) <= {'id', 'epsilon_r', 'mu_r', 'loss'}
                and set(material['loss']) == {'kind', 'sigma_s_m'}
                and material['loss']['kind'] == 'conductivity', 'Isotropic static band conductivity required')
        for field, expected, dimension, unit in [('permittivity', material['epsilon_r'], 'dimensionless', ''),
                ('permeability', material.get('mu_r', 1), 'dimensionless', ''),
                ('conductivity', material['loss']['sigma_s_m'], 'conductivity', 'S/m'),
                ('dielectric_loss_tangent', 0, 'dimensionless', '')]:
            require(equal(str(expected), literal(raw, field), dimension=dimension, default_unit=unit),
                    'Canonical static material differs from donor: ' + name + '.' + field)
    pec = mdoc.block_bytes(('AnsoftProject', 'Materials', 'PecInterior')).decode()
    for key, value in [('permittivity', 1), ('permeability', 1), ('conductivity', 0), ('dielectric_loss_tangent', 0)]:
        require(equal(str(value), literal(pec, key), dimension='conductivity' if key == 'conductivity' else 'dimensionless',
                      default_unit='S/m' if key == 'conductivity' else ''), 'PEC interior material definition differs')
    require(len(scene['ports']) == 1, 'One exact donor lumped port required')
    port = scene['ports'][0]
    values = [*port['sheet_bounds_m'], *(v for p in port['integration_line_m'] for v in p),
              port['reference_ohm'], port['deembed_m']]
    require(all(type(v) in (int, float) and math.isfinite(v) for v in values),
            'Finite typed physical port quantities required')
    require(port['id'] == 'P1' and port['type'] == 'lumped' and port['reference_ohm'] == 50
            and port['deembed_m'] == 0 and port['positive_conductor_ids'] == ['positive-pad']
            and port['negative_conductor_ids'] == ['negative-pad'], 'Unsupported source/reference-plane contract')
    require(port['sheet_bounds_m'] == [0, .0018, 0, .0006, .000068, .000068]
            and port['integration_line_m'] == [[.0006, .0006, .000068], [.0006, 0, .000068]],
            'Canonical port geometry differs from observed donor')
    port_text = document.block_bytes(BND + ('P1',)).decode()
    require(literal(port_text, 'BoundType') == 'Lumped Port'
            and re.search(r'(?m)^\s*DoDeembed=false\r?$', port_text)
            and equal('50ohm', literal(port_text, 'Impedance'), dimension='impedance'),
            'Saved native port type/reference/deembedding differs')
    require(equal('50ohm', literal(port_text, 'RenormImp'), dimension='impedance'),
            'Saved native modal renormalization impedance differs')
    positions = children(document, BND + ('P1', 'Modes', 'Mode1', 'IntLine'), 'GeometryPosition')
    require(len(positions) == 2, 'Ordered native integration line required')
    for point, text in zip(port['integration_line_m'], positions):
        for value, axis in zip(point, 'XYZ'):
            require(equal(str(value * 1000) + 'mm', literal(text, axis + 'Position'),
                          dimension='length', default_unit='mm'), 'Saved native integration line differs')
    source_text = document.block_bytes(BASE + ('Solutions',)).decode()
    source_entries = re.findall(r"SourceEntry\(ID=(\d+), Index=0, Terminal=false, Terminated=false, Magnitude='([^']+)', Phase='([^']+)'\)", source_text)
    require(len(source_entries) == 1 and int(source_entries[0][0]) == integer(port_text, 'ID')
            and equal('1W', source_entries[0][1], dimension='power', allow_unit_conversion=True, rel_tol=0, abs_tol=0)
            and equal('0deg', source_entries[0][2], dimension='angle', allow_unit_conversion=True, rel_tol=0, abs_tol=0),
            'Exact saved native modal source binding differs')
    require(scene['boundary']['padding_m'] == .015 and scene['mesh']['pml_cells'] == 8,
            'Only the explicitly declared15mm-radiation comparison to eight-cell CPML is supported')
    sweep = document.block_bytes(BASE + ('AnalysisSetup', 'SolveSetups', 'Setup1', 'Sweeps', 'RetainedBand')).decode()
    observed = re.findall(r"RangeStart='([^']+)'", sweep)
    require(len(observed) == len(scene['frequencies_hz']) == 21
            and all(equal(str(hz) + 'Hz', raw, dimension='frequency') for hz, raw in zip(scene['frequencies_hz'], observed)),
            'Exact band frequency roster differs from donor')
    setup = document.block_bytes(BASE + ('AnalysisSetup', 'SolveSetups', 'Setup1')).decode()
    require(equal(str(model['settings']['source_frequency_hz']) + 'Hz', literal(setup, 'Frequency'),
                  dimension='frequency', allow_unit_conversion=True), 'Source/adaptive frequency differs')
    board = next(b for b in scene['dielectrics'] if b['id'] == 'board')['bounds_m']
    for c in active:
        b = c['bounds_m']
        require(b[0] >= board[0] - 1e-15 and b[1] <= board[1] + 1e-15
                and b[2] >= board[2] - 1e-15 and b[3] <= board[3] + 1e-15
                and equal(str(b[4]) + 'm', '.05mm', dimension='length', allow_unit_conversion=True)
                and equal(str(b[5]) + 'm', '.068mm', dimension='length', allow_unit_conversion=True),
                'Selected copper leaves the admitted board or finite18um layer')
    return scene, active, native


def compose(document, model, equal):
    scene, active, native = check_foundation(document, model, equal)
    original = document.payload
    template = native['Copper_0000']
    require(integer(template.split("$begin 'Operation'", 1)[1].split("$end 'Operation'", 1)[0], 'ID') == 5,
            'Unobserved donor box operation allocation')
    dependencies = children(document, CORE + ('GeometryDependencies',), 'DependencyInformation')
    require(len(dependencies) == 70, 'Observed donor dependency roster required')
    new_parts, new_dependencies, new_boundaries, bindings = [], [], [], []
    first_boundaries = [document.block_bytes(BND + ('pec_Copper_0000_' + side,)).decode()
                        for side in ('x_min', 'x_max', 'y_min', 'y_max', 'z_min', 'z_max')]
    for index, source in enumerate(active):
        offset, name = 1100 + index * 29 - 5, f'Copper_{index:04d}'
        text = remap_box(template, offset)
        text = replace_literal(text, 'Name', name)
        bounds = source['bounds_m']
        for a, axis in enumerate('XYZ'):
            for field, value in [(axis + 'Position', bounds[2*a] * 1000),
                                 (axis + 'Size', (bounds[2*a+1] - bounds[2*a]) * 1000),
                                 ('TranslateVector' + axis, 0)]:
                text = replace_literal(text, field, str(value) + 'mm')
        new_parts.append(text)
        for dep in dependencies[:2]:
            new_dependencies.append(re.sub(r"(DependencyObject\('GeometryBodyOperation', )(\d+)(\))",
                lambda m: m[1] + str(int(m[2]) + offset) + m[3], dep))
        face_ids = []
        for face, boundary in enumerate(first_boundaries):
            boundary = boundary.replace('pec_Copper_0000_', 'pec_' + name + '_')
            boundary = re.sub(r'(?m)^(\s*ID=)\d+', lambda m: m[1] + str(188 + index * 6 + face), boundary)
            boundary = re.sub(r'Faces\((\d+)\)', lambda m: 'Faces(' + str(int(m[1]) + offset) + ')', boundary)
            face_ids.append(int(re.search(r'Faces\((\d+)\)', boundary)[1]))
            new_boundaries.append(boundary)
        bindings.append({'source_id': source['id'], 'native_name': name, 'bounds_m': bounds,
                         'operation_id': 5 + offset, 'body_id': 6 + offset, 'face_ids': face_ids})
    new_parts += [native[n] for n in ('SubstrateBody', 'HousingBody', 'PortSheet', 'Region')]
    document.replace_block(operation_id='selected-copper-parts', path=OPS + ('ToplevelParts',),
                           replacement=scoped_block('ToplevelParts', new_parts, 5))
    document.replace_block(operation_id='selected-copper-dependencies', path=CORE + ('GeometryDependencies',),
                           replacement=scoped_block('GeometryDependencies', new_dependencies + dependencies[62:], 4))
    # CachedNames is a non-geometric name allocator. This empty native seed
    # dialect was observed in the same transaction's empty-modal.aedt.
    cache = scoped_block('CachedNames', [scoped_block(n, ['\t'*7 + n + '(-1)\n'], 6)
                                        for n in ('allobjects', 'global', 'model')], 5)
    document.replace_block(operation_id='invalidate-name-cache', path=OPS + ('CachedNames',), replacement=cache)
    manager = document.block_bytes(OPS + ('AnsoftRangedIDServerManager',)).decode()
    require(manager.count('NextUniqueID=1003') == 1, 'Observed donor ID-server high water required')
    document.replace_block(operation_id='geometry-id-high-water', path=OPS + ('AnsoftRangedIDServerManager',),
        replacement=manager.replace('NextUniqueID=1003', 'NextUniqueID=' + str(1100 + 29 * len(active))))
    old_boundaries = AedtDocument(original).block_bytes(BND).decode()
    retained = children(AedtDocument(original), BND, 'ExteriorRadiation') + children(AedtDocument(original), BND, 'P1')
    require(len(retained) == 2, 'Observed radiation and port boundary roster required')
    header = '\t'*4 + 'NextUniqueID=' + str(188 + 6 * len(active)) + '\n' + '\t'*4 + 'MoveBackwards=false\n'
    document.replace_block(operation_id='selected-copper-perfect-e-faces', path=BND,
        replacement=scoped_block('Boundaries', [header] + new_boundaries + retained, 3))
    # All material, fixed geometry, port/sources and study bytes stay donor-owned.
    require('Copper_' not in original.decode().replace(AedtDocument(original).block_bytes(CORE).decode(), '')
            .replace(old_boundaries, ''), 'Donor has unsupported external copper references')
    return document.payload, bindings


def verify(path, model, bindings, equal):
    document = AedtDocument(Path(path).read_bytes())
    check_foundation(document, model, equal, copper_count=len(bindings))
    native = parts(document)
    require(len(native) == len(bindings) + 4, 'Reopened selected-box count differs')
    for binding in bindings:
        text = native[binding['native_name']]
        # Saved independent dimensions are configuration literals: use the
        # shared64-ULP policy. The separate physical-bound reconstruction below
        # retains the prior1e-9mm CAD criterion and must not replace this gate.
        for axis, letter in enumerate('XYZ'):
            expected = binding['bounds_m']
            require(equal(str(expected[2 * axis] * 1000) + 'mm', literal(text, letter + 'Position'), dimension='length')
                    and equal(str((expected[2 * axis + 1] - expected[2 * axis]) * 1000) + 'mm',
                              literal(text, letter + 'Size'), dimension='length')
                    and equal('0mm', literal(text, 'TranslateVector' + letter), dimension='length'),
                    'Reopened independent native box literal differs')
        require(all(equal(str(a) + 'mm', str(b * 1000) + 'mm', dimension='length',
                          rel_tol=0, abs_tol=GEOMETRY_ABS_TOLERANCE_MM)
                    for a, b in zip(box_bounds(text, equal), binding['bounds_m'])),
                'Reopened selected-box physical quantity differs')
        require(literal(text, 'MaterialValue') == '"PecInterior"', 'Finite PEC material identity differs')
        for face_id in binding['face_ids']:
            require(document.block_bytes(BND).count(('Faces(' + str(face_id) + ')').encode()) == 1,
                    'Selected PEC exterior face reference differs')
    operation_ids = [int(x) for t in native.values() for x in re.findall(r"OperationType='[^']+'\s+ID=(\d+)", t)]
    require(len(operation_ids) == len(set(operation_ids)), 'Duplicate native geometry operation IDs')
    dependencies = document.block_bytes(CORE + ('GeometryDependencies',)).decode()
    references = [int(x) for x in re.findall(r"DependencyObject\('GeometryBodyOperation', (\d+)\)", dependencies)]
    require(set(references) == set(operation_ids), 'Geometry dependency references differ from the complete operation roster')
    boundaries = [b for b in document._blocks if b.parent_path == BND]
    boundary_ids = [integer(document.payload[b.start:b.end].decode(), 'ID') for b in boundaries]
    require(len(boundaries) == 6 * len(bindings) + 2 and len(boundary_ids) == len(set(boundary_ids)),
            'Native boundary identity/count roster differs')
    inventory = inventory_text_aedt(Path(path))
    require(len(inventory.designs) == 1 and inventory.candidate_setup_count == 1, 'Independent native setup inventory differs')
    return {'selected_copper_box_count': len(bindings), 'geometry_part_count': len(native),
            'independent_design_count': 1, 'independent_setup_count': 1,
            'reopened_file_quantity_readback_passed': True, 'native_open_checked_this_delivery': False}


def export_selected_boxes(model, donor, target, *, quantity_equal=None):
    began = time.perf_counter()
    require(callable(quantity_equal), 'Shared native quantity comparison callback is required')
    donor, target = Path(donor), Path(target)
    require(donor.is_absolute() and target.is_absolute() and donor.suffix.lower() == target.suffix.lower() == '.aedt',
            'Explicit absolute donor and new AEDT target required')
    receipt_path = Path(str(target) + '.export.json')
    require(not receipt_path.exists(), 'Existing export receipt refused')
    validate_target_absent(target)
    reject_locks(donor, 'donor')
    source = stable_read(donor, label='explicit observed donor')
    document = AedtDocument(source.payload)
    appendix = source.payload[document.select(('AnsoftProject',)).end:]
    require(b'\x00' not in appendix and b'Binary' not in appendix and len(appendix) < 1024
            and b"$begin 'AllReferencedFilesForProject'\n$end 'AllReferencedFilesForProject'" in appendix
            and b"Thumbnail64=''" in appendix and b"Image64=''" in appendix and b'IsSolved=false' in appendix,
            'Opaque or referenced native CAD attachment unsupported')
    payload, bindings = compose(document, model, quantity_equal)
    published = publish_create_only(source=source, target=target, payload=payload,
        independent_verify=lambda path: verify(path, model, bindings, quantity_equal))
    readback = verify(target, model, bindings, quantity_equal)
    receipt = {'schema': SCHEMA, 'at': datetime.now(timezone.utc).isoformat(timespec='milliseconds'),
               'target': str(target), 'donor': str(donor), 'source_candidate': deepcopy(model['candidate']),
               'source_scene_ref': {k: model['scene'][k] for k in ('id', 'revision')},
               'source_settings': deepcopy(model['settings']), 'selected_geometry': bindings,
               'materials': deepcopy(model['scene']['materials']), 'ports': deepcopy(model['scene']['ports']),
               'frequencies_hz': model['scene']['frequencies_hz'], 'source_boundary': model['scene']['boundary'],
               'state': 'unsolved_comparison_input', 'byte_count': published['target_byte_count'],
               'validation': readback, 'native_launches': 0, 'analyze_calls': 0, 'mesh_generation_calls': 0,
               'native_open_checked_this_delivery': False, 'limitations': LIMITATIONS}
    receipt['elapsed_seconds'] = time.perf_counter() - began
    with receipt_path.open('x', encoding='utf-8') as stream:
        json.dump(receipt, stream, indent=2, allow_nan=False)
        stream.write('\n')
    return receipt
