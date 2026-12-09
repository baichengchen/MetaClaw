"""Prepare device-recognition inputs from retained layout bytes, without launch.

Device recognition is distinct from the passive EM partition in a channel capsule.
Opaque request/attempt identities follow rfdesign's existing record convention;
staged inputs are compared directly with their retained originals, not reconstructed
from intended circuit connectivity. A component cutout retains parent obligations.
"""
from copy import deepcopy
from pathlib import Path, PurePosixPath
from uuid import uuid4
import json
import math

from metaclaw_core import yaml_io
from metaclaw_core.rfdesign import whitebox
from metaclaw_core.rfdesign.records import identifier, same

SCHEMA = 'metahz.rfic-device-extraction-request/1'
LIMIT = 32 * 1024**2
CHECKS = ['device_recognition', 'net_extraction']


def contained(root, relative):
    name = str(relative).replace('\\', '/')
    rel = PurePosixPath(name)
    if not name or rel.is_absolute() or ':' in name or '..' in rel.parts:
        raise ValueError('Artifact path must be relative and contained')
    base = Path(root).resolve()
    path = (base / name).resolve()
    if not path.is_relative_to(base) or not path.is_file():
        raise ValueError('Artifact is missing or escapes its root: ' + name)
    if not 0 < path.stat().st_size <= LIMIT:
        raise ValueError('Artifact is empty or exceeds the bounded input size')
    return path


def inspect_layout(path, top_cell):
    """Read actual GDS through the installed kernel; no PCell or extraction runs."""
    import pya
    layout = pya.Layout()
    layout.read(str(path))
    top = layout.cell(top_cell)
    if top is None or top_cell not in [c.name for c in layout.top_cells()]:
        raise ValueError('Named extraction top is not an actual root cell')
    if not math.isfinite(layout.dbu) or layout.dbu <= 0:
        raise ValueError('Invalid layout DBU')
    layers = []
    polygons = 0
    for index in layout.layer_indices():
        shapes = top.begin_shapes_rec(index)
        shapes.shape_flags = pya.Shapes.SRegions
        region = pya.Region(shapes)
        if not region.is_empty():
            info = layout.get_info(index)
            layers.append([info.layer, info.datatype])
            polygons += region.count()
    if not polygons:
        raise ValueError('Device extraction requires nonempty actual mask geometry')
    return {'top_cell': top.name, 'dbu_um': layout.dbu,
            'polygon_count': polygons, 'layers': sorted(layers),
            'reader': 'pya.Layout', 'extraction_executed': False}


def _binding(value):
    required = {'project_id', 'design_id', 'design_revision_id', 'architecture'}
    if not isinstance(value, dict) or set(value) != required:
        raise ValueError('Canonical source binding required')
    for key in required:
        identifier(value[key], key)
    return deepcopy(value)


def verify_master_geometry(geometry_root, projection, master_id):
    """Compare exported masks with the capsule's source scene using exact DBU XOR."""
    import pya
    from . import physical_design, process_routing
    candidate = yaml_io.read_yaml(contained(geometry_root, 'process-geometry.json'), max_bytes=LIMIT)
    regenerated = physical_design.geometry_projection(candidate,
        artifact_id=projection['artifact_id'], z_translation_m=projection['z_translation_m'])
    # Earlier display projections omitted source-device inputs. Their absence
    # cannot weaken any geometric check; present inputs must match the source.
    for mid, master in regenerated['masters'].items():
        retained = projection.get('masters', {}).get(mid)
        if isinstance(retained, dict) and 'source_devices' not in retained:
            master.pop('source_devices', None)
    if not same(regenerated['masters'], projection['masters']) or not same(regenerated['instances'], projection['instances']):
        raise ValueError('Source process scene differs from capsule geometry')
    master = candidate['masters'][master_id]
    layout = pya.Layout(); layout.read(str(contained(geometry_root, master['gds_path'])))
    scene = master['scene']; top = layout.cell(scene['source']['top_cell'])
    if top is None or abs(layout.dbu - scene['source']['precision_m'] * 1e6) > 1e-15:
        raise ValueError('Native layout top/DBU differs from retained process scene')
    expected = {}
    for shape in scene['flattened_shapes']:
        _, layer, datatype = shape['layer_id'].split(':')
        key = (int(layer), int(datatype))
        expected.setdefault(key, pya.Region()).insert(process_routing._polygon(
            shape['outer_um'], shape['holes_um'], layout.dbu))
    actual = {}
    for index in layout.layer_indices():
        shapes = top.begin_shapes_rec(index)
        shapes.shape_flags = pya.Shapes.SRegions
        region = pya.Region(shapes)
        if not region.is_empty():
            info = layout.get_info(index); actual[(info.layer, info.datatype)] = region
    if set(actual) != set(expected) or any(not (actual[k] ^ expected[k]).is_empty() for k in expected):
        raise ValueError('Actual GDS masks differ from capsule geometry')
    # Text can name electrical nets. Compare text and its physical anchor too;
    # label font/justification is rendering metadata, not a conductive polygon.
    from collections import Counter
    expected_labels = Counter((r['gds_layer'], r['texttype'], r['text'],
        round(r['origin_um'][0]/layout.dbu), round(r['origin_um'][1]/layout.dbu))
        for r in scene['labels'])
    actual_labels = Counter()
    for index in layout.layer_indices():
        info = layout.get_info(index)
        iterator = top.begin_shapes_rec(index); iterator.shape_flags = pya.Shapes.STexts
        for item in iterator.each():
            label = item.shape().text
            anchor = item.trans() * pya.Point(label.trans.disp.x, label.trans.disp.y)
            actual_labels[(info.layer, info.datatype, label.string, anchor.x, anchor.y)] += 1
    if actual_labels != expected_labels:
        raise ValueError('Actual GDS net labels differ from capsule geometry')
    return {'mask_comparison': 'exact_dbu_region_xor_equal',
            'label_comparison': 'text_and_dbu_anchor_equal', 'device_extraction': 'not_run'}


def prepare(layout, reference_netlist, *, input_root, top_cell, profile,
            destination, context, source_binding, geometry_artifact_id,
            component_id, required_families, attempt_id=None):
    from .extraction_profile import validate_profile
    validate_profile(profile)
    binding = _binding(source_binding)
    for value in (component_id, geometry_artifact_id):
        identifier(value, 'extraction identity')
    if (not isinstance(context, dict) or context.get('mode') not in
            ('component_local_with_parent_obligations', 'process_fixture', 'closed_parent_context')
            or not isinstance(context.get('parent_obligations'), list)):
        raise ValueError('Explicit structural context and parent obligations required')
    if context['mode'] == 'closed_parent_context' and context['parent_obligations']:
        raise ValueError('Unresolved parent obligations cannot claim context closure')
    if (not isinstance(required_families, list) or not required_families
            or len(set(required_families)) != len(required_families)
            or not all(isinstance(f, str) and f for f in required_families)):
        raise ValueError('Distinct required process families must be declared')
    if not set(required_families) <= set(profile['families']):
        raise ValueError('Mandatory device family has no process binding')
    sources = {'layout': contained(input_root, layout),
               'intended': contained(input_root, reference_netlist)}
    observed = inspect_layout(sources['layout'], top_cell)
    attempt = attempt_id or 'attempt_' + uuid4().hex
    identifier(attempt, 'attempt_id')
    # Freeze all source bytes before creating an attempt. Parent context is never
    # inferred from friendly labels, the RF netlist, or the displayed crop.
    payloads = {key: path.read_bytes() for key, path in sources.items()}
    request = {'schema': SCHEMA, 'request_id': 'extraction_' + uuid4().hex,
               'attempt_id': attempt, 'nonce': uuid4().hex,
               'source_binding': binding, 'source_revision_id': binding['design_revision_id'],
               'geometry_artifact_id': geometry_artifact_id, 'component_id': component_id,
               'profile_id': profile['profile_id'], 'top_cell': top_cell,
               'dbu_um': observed['dbu_um'], 'layout_inspection': observed,
               'required_families': sorted(required_families), 'checks': list(CHECKS),
               'context': deepcopy(context),
               'comparison_policy': {'mode': 'recognition_only',
                    'reference_role': 'unchanged independent intent; not simulated or used to fabricate observations',
                    'reductions': [], 'implicit_net_joins': False},
               'inputs': {key: {'path': 'inputs/' + ('layout.gds' if key == 'layout' else 'intended.cir'),
                    'source_path': str(path), 'size_bytes': len(payloads[key])}
                    for key, path in sources.items()},
               'expected_outputs': ['native/raw-extraction.json', 'native/raw-netlist.txt',
                                    'native/extracted.cir', 'native/result.l2n', 'native/native.log'],
               'operation': 'static_device_extraction',
               'rf_dispatch_permitted': False,
               'authorization_ref': None}
    if profile['schema'] == 'metahz.rfic-extraction-profile/2':
        from metaclaw_core.rfdesign.extraction_modes import build_requested
        request['native_policy'] = build_requested(profile, context)
        request['native_layer_declarations'] = deepcopy(profile['layer_declarations'])
        request['required_claims'] = ['geometry_recognition', 'net_inventory']
    target = Path(destination).resolve()
    target.mkdir(parents=True, exist_ok=False)
    (target / 'inputs').mkdir()
    for key, raw in payloads.items():
        (target / request['inputs'][key]['path']).write_bytes(raw)
    # A 5nm source DBU cannot represent the installed HBT deck's 1nm terminal
    # erosion. Retain the exact original and create a lossless analysis view;
    # changing the extraction grid never edits the physical source artifact.
    if observed['dbu_um'] > .001:
        from . import extraction_grid
        original_path=target/'inputs/source-layout.gds'
        layout_path=target/request['inputs']['layout']['path']
        layout_path.rename(original_path)
        representation=extraction_grid.write_view(original_path,layout_path,
            top_cell=top_cell,deck_root=profile['source_root'])
        request['layout_representation']=representation
        request['inputs']['layout']['original_path']='inputs/source-layout.gds'
        request['inputs']['layout']['source_size_bytes']=len(payloads['layout'])
        request['inputs']['layout']['size_bytes']=layout_path.stat().st_size
        request['layout_inspection']=inspect_layout(layout_path,top_cell)
        request['dbu_um']=request['layout_inspection']['dbu_um']
    yaml_io.write_yaml(target / 'request.yaml', request, max_bytes=LIMIT, overwrite=False)
    return request


def validate_staged(request, root, *, check_originals=True):
    if request.get('schema') != SCHEMA or request.get('operation') != 'static_device_extraction':
        raise ValueError('Unknown device extraction request')
    if request.get('rf_dispatch_permitted') is not False:
        raise ValueError('Structural request cannot admit RF')
    stored = yaml_io.read_yaml(contained(root, 'request.yaml'), max_bytes=LIMIT)
    if not same(request, stored):
        raise ValueError('Request differs from frozen attempt')
    for key in ('layout', 'intended'):
        ref = request['inputs'][key]
        path = contained(root, ref['path'])
        if type(ref['size_bytes']) is not int or path.stat().st_size != ref['size_bytes']:
            raise ValueError('Staged input length changed')
        if check_originals:
            source = Path(ref['source_path'])
            retained=contained(root,ref['original_path']) if key=='layout' and request.get('layout_representation') else path
            if not source.is_file() or source.read_bytes() != retained.read_bytes():
                raise ValueError('Source bytes changed since request preparation: ' + key)
        if key=='layout' and request.get('layout_representation'):
            from . import extraction_grid
            retained=contained(root,ref['original_path'])
            if type(ref.get('source_size_bytes')) is not int or retained.stat().st_size!=ref['source_size_bytes']:
                raise ValueError('Original source layout length differs')
            extraction_grid.verify_view(retained,path,top_cell=request['top_cell'],
                representation=request['layout_representation'])
    actual = inspect_layout(contained(root, request['inputs']['layout']['path']), request['top_cell'])
    if not same(actual, request['layout_inspection']):
        raise ValueError('Staged geometry differs from inspected source')
    return request


def load_capsule(root):
    """A saved capsule is inspected at consumption, not trusted by its member list."""
    root = Path(root)
    manifest = yaml_io.read_yaml(contained(root, 'capsule.yaml'), max_bytes=LIMIT)
    if manifest.get('schema') != 'metahz.rfic-channel-capsule/1':
        raise ValueError('Unknown channel capsule')
    mandatory = {'geometry.json', 'project.yaml', 'whitebox.yaml', 'state-0.yaml',
                 'state-1.yaml', 'model-validity.yaml', 'extraction-request.yaml'}
    channel = manifest['channel_id']
    if channel not in [f'ch_{n:02d}' for n in range(16)]:
        raise ValueError('Unknown channel identity')
    mandatory.update({f'pa_{channel}.sp', f'pc_{channel}.sp'})
    if not mandatory <= set(manifest.get('members', [])):
        raise ValueError('Capsule is missing required member declarations')
    for member in mandatory:
        contained(root, member)
    project = yaml_io.read_yaml(root / 'project.yaml', max_bytes=LIMIT)
    projection = yaml_io.read_yaml(root / 'geometry.json', max_bytes=LIMIT)
    compiled = yaml_io.read_yaml(root / 'whitebox.yaml', max_bytes=LIMIT)
    whitebox.validate_whitebox(project, compiled, layout_projection=projection)
    if (not same(manifest['source_binding'], compiled['binding'])
            or manifest['geometry_artifact_id'] != projection['artifact_id']):
        raise ValueError('Capsule manifest disagrees with actual compiled members')
    for cell in compiled['components']:
        path = contained(root, cell['component_id'] + '.sp')
        if path.read_text(encoding='ascii') != cell['circuit_text']:
            raise ValueError('Capsule intended circuit differs from compiled source')
    for bit in (0, 1):
        state = yaml_io.read_yaml(root / f'state-{bit}.yaml', max_bytes=LIMIT)
        if (type(state.get('bit')) is not int or state['bit'] != bit
                or state.get('fixed_geometry_artifact_id') != projection['artifact_id']
                or not same(state.get('source_binding'), compiled['binding'])):
            raise ValueError('Phase state source/layout identity disagrees')
    return manifest, project, projection, compiled


def from_capsule(capsule_root, geometry_root, *, profile, component_id, destination):
    manifest, project, projection, compiled = load_capsule(capsule_root)
    selected = [i for i in projection['instances'] if i['component_id'] == component_id]
    if len(selected) != 1 or component_id not in ('pa_' + manifest['channel_id'], 'pc_' + manifest['channel_id']):
        raise ValueError('Component is outside the selected channel')
    instance = selected[0]
    master = projection['masters'][instance['master_id']]
    original_project = yaml_io.read_yaml(contained(geometry_root, 'project.json'), max_bytes=LIMIT)
    original_projection = yaml_io.read_yaml(contained(geometry_root, 'geometry-projection.json'), max_bytes=LIMIT)
    if (not same(project, original_project) or not same(projection['masters'], original_projection['masters'])
            or not same(projection['instances'], original_projection['instances'])
            or original_projection['artifact_id'] != manifest['geometry_artifact_id']):
        raise ValueError('Geometry source root differs from the retained capsule')
    verify_master_geometry(geometry_root, projection, instance['master_id'])
    intended = contained(capsule_root, component_id + '.sp')
    # Copying the unchanged reference into the source root is forbidden. The
    # generic builder reads one root, so use the original worker's circuit only
    # after independently checking it is the same compiled source.
    reference = 'whitebox/' + component_id + '.sp'
    if contained(geometry_root, reference).read_bytes() != intended.read_bytes():
        raise ValueError('Geometry worker reference differs from capsule intent')
    families = (['npn13G2', 'rhigh', 'cap_cmim'] if component_id.startswith('pa_')
                else ['rfnmos', 'rhigh'])
    if component_id.startswith('pa_') and 'inductor' in profile['families']:
        families.append('inductor')
    return prepare(master['gds_path'], reference, input_root=geometry_root,
        top_cell=master['source_top_cell'], profile=profile, destination=destination,
        source_binding=manifest['source_binding'], geometry_artifact_id=manifest['geometry_artifact_id'],
        component_id=component_id, required_families=families,
        context={'mode': 'component_local_with_parent_obligations',
            'instance_placement': deepcopy({k: instance[k] for k in ('translation_m', 'rotation_rad', 'scale')}),
            'parent_obligations': ['shared_body_tap_context_unresolved', 'parent_supply_return_routes_unresolved',
                                   'channel_interconnect_unresolved'],
            'scope': 'Unchanged local master only; no full-channel or shared-parent closure claim'})


def from_fixture(fixture_path, *, profile, destination):
    """Stage an already prepared process specimen, keeping its oracle independent."""
    from .extraction_fixtures import validate_oracle, REVISION
    fixture_path = Path(fixture_path).resolve()
    fixture = yaml_io.read_yaml(fixture_path, max_bytes=LIMIT)
    oracle = yaml_io.read_yaml(contained(fixture_path.parent, 'oracle.json'), max_bytes=LIMIT)
    if oracle.get('schema') in ('metahz.rfic-independent-device-oracle/1','metahz.rfic-cmim-occurrence-oracle/1',
                                'metahz.rfic-channel-device-oracle/1','metahz.rfic-parallel-access-oracle/1',
                                'metahz.rfic-inductor-fixture-oracle/1'):
        if oracle['schema'] == 'metahz.rfic-inductor-fixture-oracle/1':
            from . import extraction_inductor_fixtures as device_fixtures
        elif oracle['schema'] == 'metahz.rfic-parallel-access-oracle/1':
            from . import extraction_parallel_fixtures as device_fixtures
        elif oracle['schema'] == 'metahz.rfic-channel-device-oracle/1':
            from . import extraction_channel_fixtures as device_fixtures
        elif oracle['schema'] == 'metahz.rfic-cmim-occurrence-oracle/1':
            from . import extraction_cap_variants as device_fixtures
        else:
            from . import extraction_device_fixtures as device_fixtures
        fixture, expected = device_fixtures.validate_prepared(fixture_path)
        identity = expected['fixture_id']
        return prepare('layout.gds', 'reference.cdl', input_root=fixture_path.parent,
            top_cell=fixture['top_cell'], profile=profile, destination=destination,
            source_binding={'project_id': 'ihp_extractor_qualification', 'design_id': identity,
                'design_revision_id': device_fixtures.REVISION, 'architecture': 'process_fixture'},
            geometry_artifact_id=identity, component_id=identity,
            required_families=fixture['required_families'],
            context={'mode': 'process_fixture', 'parent_obligations': []})
    expected = validate_oracle(oracle)
    if (fixture.get('fixture_id') != expected['fixture_id']
            or fixture.get('fixture_revision') != REVISION
            or fixture.get('top_cell') != 'ihp_cmim_c0_fixture'
            or fixture.get('dbu_um') != .001
            or fixture.get('status') != 'PREPARED_NOT_EXECUTED'):
        raise ValueError('Unsupported process fixture or oracle binding')
    identity = expected['fixture_id']
    return prepare('layout.gds', 'reference.cdl', input_root=fixture_path.parent,
        top_cell=fixture['top_cell'], profile=profile, destination=destination,
        source_binding={'project_id': 'ihp_extractor_qualification', 'design_id': identity,
            'design_revision_id': REVISION, 'architecture': 'process_fixture'},
        geometry_artifact_id=identity, component_id=identity, required_families=['cap_cmim'],
        context={'mode': 'process_fixture', 'parent_obligations': []})
