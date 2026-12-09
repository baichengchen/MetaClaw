"""Opt-in, ten-leaf physical library/placement for the reviewed v2 baseline.

Copies actual retained PCell masters, never the one-stage macro or its routes.
Placement is an exact-grid, nonoverlap screen, NOT a process-rule signoff. The
new source has no parent transform, no hard interconnect and no RF admission.
"""
from collections import Counter
from copy import deepcopy
from fractions import Fraction
import json
from pathlib import Path
import re

from metaclaw_core import yaml_io
from metaclaw_core.rfdesign.records import identifier, same
from metaclaw_solvers.rfic_amplifier import layout as scene_io
from . import amplifier_two_stage_band as band
from . import channel_layout as exact
from . import process_terminals, physical_design, extraction_request

SCHEMA = 'metahz.rfic-two-ce-physical-development/1'
VERSION = 'retained-ten-primitive-placement-20261004-v1'
TOP = 'TWO_CE_UNROUTED'
GAP_UM = 20.0  # Retained generator's placement choice, not a PDK spacing rule.
ROSTER = {
    'XS1_npn13G3': 'npn13G3', 'XS2_npn13G3': 'npn13G3',
    'XS1_CQ': 'CQ1', 'XS1_C13': 'C13', 'XS2_C13': 'C13', 'XC_INT': 'C13',
    'XS1_R1': 'R1', 'XS2_R1': 'R1', 'LS1_LQ': 'LQ1', 'LS2_LQ': 'LQ1',
}
PIN_ORDER = {'npn13G3': ['C', 'B', 'E'], 'CQ1': ['PLUS', 'MINUS'],
             'C13': ['PLUS', 'MINUS'], 'R1': ['PLUS0', 'MINUS0'], 'LQ1': ['LA', 'LB']}
LIMITATIONS = [
    'Ten actual primitive occurrences only; not a complete physical two-stage PA',
    'Packing gap is the retained generator design choice, not an admitted inter-device process rule',
    'All new interconnect absent; original one-stage top-level BASE bridge deliberately not reused',
    'HBT and rhigh body access absent; intended substrate names do not connect domains',
    'Inductor masks are source candidates, not extracted equivalents of the circuit L/R fixture',
    'HBT drawn/effective dimensions and all compact model validity domains remain unqualified',
    'No physical bias/choke/output-block/emitter/return implementation for omitted fixture leaves',
    'No parent placement, device extraction, process DRC, passive EM, RF qualification or adoption',
]


def _si(value):
    """Only the retained decimal PCell notation, no evaluator or inferred unit."""
    match = re.fullmatch(r'([+\-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+\-]?\d+)?)([unpm]?)', str(value))
    if not match:
        raise ValueError('Unsupported retained PCell number')
    return Fraction(match[1]) * {'': 1, 'u': Fraction(1, 10**6),
                                'n': Fraction(1, 10**9), 'p': Fraction(1, 10**12),
                                'm': Fraction(1, 1000)}[match[2]]


def _admit(baseline, geometry):
    root = Path(baseline).resolve(strict=True)
    report = band.parse(root)  # Actual owned receipt + OP/AC/source/model replay.
    if report['case'] != 'baseline' or report['topology']['version'] != band.single.VERSION:
        raise ValueError('Exact executed v2 baseline required')
    geometry = Path(geometry).resolve(strict=True)
    candidate = exact._read(geometry/'process-geometry.json')
    project = exact._read(geometry/'project.json')
    projection = json.loads((root/'source_diagnostic/source/geometry.json').read_text(encoding='utf-8'))
    # The original comparison captured its projection in the capsule, not as
    # geometry-projection.json beside the process source. Recompute that exact
    # view without inventing or writing an alternate source file.
    expected = physical_design.geometry_projection(candidate, artifact_id=projection['artifact_id'],
                                                    z_translation_m=projection['z_translation_m'])
    for mid, master in expected['masters'].items():
        if 'source_devices' not in projection['masters'][mid]:
            master.pop('source_devices', None)  # Known additive historical field.
    entries = [r for r in candidate['components'] if r['component_id']=='pa_ch_00']
    if len(entries)!=1 or candidate['fit_issues'] or not entries[0]['fits_reserved_footprint']:
        raise ValueError('One fitting actual PA source occurrence required')
    entry=entries[0]; master=candidate['masters'][entry['master_id']]
    from metaclaw_core.rfdesign.process_geometry import source_input
    if (candidate['design_revision_id']!=project['revision']['design_revision_id']
            or candidate['design_id']!=project['design_id'] or candidate['architecture']!=project['architecture']
            or not same(candidate['source_input'],source_input(project))):
        raise ValueError('Canonical physical source changed')
    extraction_request.verify_master_geometry(geometry, projection, entry['master_id'])
    source=dict(root=geometry,candidate=candidate,projection=expected,project=project,
        entry=entry,master=master,gds=extraction_request.contained(geometry,master['gds_path']))
    binding = dict(project_id=source['project']['project_id'], design_id=source['project']['design_id'],
                   design_revision_id=source['project']['revision']['design_revision_id'],
                   architecture=source['project']['architecture'])
    captured = yaml_io.read_yaml(root/'source_diagnostic/source/project.yaml')
    # Capsule adds only these two known selection fields and a scope sentence.
    projection.pop('capsule_selected_instances', None)
    projection.pop('scope', None)
    wanted = deepcopy(source['projection']); wanted.pop('scope', None)
    if (not same(captured, source['project']) or not same(binding, report['source_binding'])
            or report['source_geometry_artifact_id'] != source['projection']['artifact_id']
            or not same(projection, wanted)):
        raise ValueError('Baseline diagnostic and actual physical source differ')
    if source['master']['manifest'].get('pa_feedback_recipe') is not None:
        raise ValueError('Feedback physical source cannot stand for baseline')
    return root, report, source


def _recipes(report, manifest):
    """Tie each exact graph leaf to actual retained generator parameters/pins."""
    leaves = {r['id']: r for r in report['topology']['leaves']}
    if not set(ROSTER) <= set(leaves) or len(leaves) != 21:
        raise ValueError('Reviewed baseline graph roster required')
    device = manifest['device']
    if (device['cell_name'] != 'npn13G3' or device['model'] != 'npn13G2'
            or device['imported_macro'] is not False):
        raise ValueError('Actual primitive HBT source required')
    hp=device['pcell_parameters']
    if (any(_si(hp[k])!=_si(v) for k,v in {'Nx':10,'Ny':1,'le':'0.9u','we':'0.07u'}.items())
            or hp.get('bn')!='SUBSTRATE'):
        raise ValueError('Retained drawn HBT recipe/body intent differs')
    cells = manifest['matching_cells']
    if len(cells) != 4 or {c['circuit_instance_id'] for c in cells} != {'CQ1', 'LQ1', 'R1', 'C13'}:
        raise ValueError('Exact baseline matching source required')
    masters = {r['circuit_instance_id']: deepcopy(r) for r in cells}
    masters['npn13G3'] = dict(parameters=deepcopy(device['pcell_parameters']),
        offset_um=deepcopy(device['offset_um']), source_generator='npn13G2',
        source_record=deepcopy(device))
    result = []
    for identity, name in ROSTER.items():
        leaf = leaves[identity]; row = masters[name]; params = row['parameters']
        tail = leaf['source_tail']
        if row['source_generator']!={'npn13G3':'npn13G2','CQ1':'cmim','C13':'cmim','R1':'rhigh','LQ1':'inductor2'}[name]:
            raise ValueError('Retained primitive generator differs')
        if name == 'LQ1':
            if row['source_generator'] != 'inductor2' or _si(tail[0]) != _si(row['desired_value']):
                raise ValueError('Inductor fixture and actual source target differ')
        else:
            expected_model = {'npn13G3': 'npn13G2', 'R1': 'rhigh', 'CQ1': 'cap_cmim', 'C13': 'cap_cmim'}[name]
            values = dict(p.split('=', 1) for p in tail[1:])
            if tail[0] != expected_model:
                raise ValueError('Physical/circuit primitive family differs')
            keys = {'npn13G3': ['Nx'], 'R1': ['w', 'l', 'b', 'ps'], 'CQ1': ['w', 'l'], 'C13': ['w', 'l']}[name]
            if set(values) != set(keys) or any(float(_si(values[k])) != float(_si(params[k])) for k in keys):
                raise ValueError('Physical/circuit source dimensions differ')
        pins = [deepcopy(t) for t in manifest['terminals'] if t['device_id'] == 'pa_ch_00.'+name]
        if len(pins) != len(PIN_ORDER[name]) or {p['terminal'] for p in pins} != set(PIN_ORDER[name]):
            raise ValueError('Exact finite source pin inventory required')
        result.append(dict(id=identity, source_cell=name, leaf=deepcopy(leaf), source=deepcopy(row), pins=pins))
    return result


def pack(boxes, width, height, gap):
    """Deterministic integer-grid bottom-left packing; failure is not infeasibility proof."""
    if (any(type(v) is not int or v <= 0 for v in (width, height, gap)) or not boxes
            or any(len(b) != 4 or any(type(x) is not int for x in b) or b[2] <= b[0] or b[3] <= b[1] for b in boxes.values())):
        raise ValueError('Positive exact-grid packing input required')
    placed = {}; occupied = []
    for identity in sorted(boxes, key=lambda k: (-(boxes[k][3]-boxes[k][1]), -(boxes[k][2]-boxes[k][0]), k)):
        b = boxes[identity]; w, h = b[2]-b[0], b[3]-b[1]
        points = sorted({(x, y) for x in [0, *[r[2]+gap for r in occupied]]
                         for y in [0, *[r[3]+gap for r in occupied]]}, key=lambda p: (p[1], p[0]))
        found = None
        for x, y in points:
            if x+w > width or y+h > height:
                continue
            if all(x+w+gap <= r[0] or r[2]+gap <= x or y+h+gap <= r[1] or r[3]+gap <= y for r in occupied):
                found = [x, y, x+w, y+h]; break
        if found is None:
            return None
        occupied.append(found); placed[identity] = [found[0]-b[0], found[1]-b[1]]
    return placed


def _layout_inputs(report, source):
    import pya
    kl = pya.Layout(); kl.read(str(source['gds']))
    if kl.dbu != .005:
        raise ValueError('Retained primitive 5nm source grid required')
    recipes = _recipes(report, source['master']['manifest']); boxes = {}
    for recipe in recipes:
        cell = kl.cell(recipe['source_cell'])
        if cell is None or cell.bbox().empty():
            raise ValueError('Actual source primitive master missing')
        b = cell.bbox(); boxes[recipe['id']] = [b.left, b.bottom, b.right, b.top]
        offset = recipe['source']['offset_um']
        if not isinstance(offset, list) or len(offset) != 2:
            raise ValueError('Exact two-coordinate source offset required')
        for coordinate in offset:
            exact._units(coordinate, kl.dbu)
        for pin in recipe['pins']:
            local = [[point[i]-offset[i] for i in (0, 1)] for point in pin['polygon_um']]
            for point in local:
                for coordinate in point:
                    exact._units(coordinate, kl.dbu)
            process_terminals._contact(kl, cell, local, pin['gds_layer'])
    bound = source['entry']['reserved_bounds_um']
    width, height = (exact._units(bound[i+2]-bound[i], kl.dbu) for i in (0, 1))
    placement = pack(boxes, width, height, exact._units(GAP_UM, kl.dbu))
    return kl, recipes, boxes, placement, [width, height]


def _record(root, baseline, report, source, recipes, boxes, placement, extent, artifact_id):
    dbu = .005; occurrences = []; terminals = []
    for recipe in recipes:
        ident = recipe['id']; shift = placement[ident] if placement else None
        occurrences.append(dict(id=ident, source_cell=recipe['source_cell'], cell_name=ident,
            source_leaf=deepcopy(recipe['leaf']), source_parameters=deepcopy(recipe['source']['parameters']),
            source_record=deepcopy(recipe['source']), source_bbox_dbu=boxes[ident],
            translation_dbu=shift, rotation_deg=0, mirror=False,
            ownership='unextracted_inductor_candidate' if recipe['source_cell']=='LQ1' else 'compact_model',
            physical_net_verified=False))
        if shift is None:
            continue
        pin_index = {name: n for n, name in enumerate(PIN_ORDER[recipe['source_cell']])}
        for pin in recipe['pins']:
            old = recipe['source']['offset_um']; delta = [shift[i]*dbu-old[i] for i in (0, 1)]
            transformed = process_terminals.transform_terminal(pin, component_id='pa_ch_00', device_id=ident,
                offset_um=delta, circuit_binding=dict(device=ident,
                    pin=pin['circuit_binding']['pin'], net=recipe['leaf']['terminals'][pin_index[pin['terminal']]],
                    binding_scope='intended graph only; all new interconnect absent'))
            transformed['source_terminal_id'] = pin['id']; terminals.append(transformed)
    missing = [deepcopy(l) for l in report['topology']['leaves'] if l['id'] not in ROSTER]
    return dict(schema=SCHEMA, version=VERSION, artifact_id=artifact_id,
        baseline_directory=str(baseline), source_geometry_root=str(source['root']),
        source_geometry_artifact_id=source['projection']['artifact_id'], source_binding=deepcopy(report['source_binding']),
        source_report=deepcopy(report), component_id='pa_ch_00', topology=deepcopy(report['topology']),
        process_stack=deepcopy(source['candidate']['process_stack']),
        scene_scope='exact source XY masks; use retained process_stack for physical layer elevations',
        status='placed_unrouted' if placement else 'blocked_no_fit', parent_transform=None,
        reservation_bounds_um=deepcopy(source['entry']['reserved_bounds_um']), reservation_size_dbu=extent,
        placement_policy=dict(algorithm='deterministic_bottom_left_no_rotation_v1', gap_um=GAP_UM,
            gap_origin='retained _amplifier placement design choice; not a process rule',
            inter_device_process_rules_verified=False), dbu_um=dbu, top_cell=TOP if placement else None,
        gds_path='two-stage.gds' if placement else None, occurrences=occurrences, terminals=terminals, ports=[],
        unimplemented_fixture_leaves=missing,
        unresolved_body_terminals=[dict(device_id=i, terminal='bn', net=next(r for r in recipes if r['id']==i)['leaf']['terminals'][-1])
                                   for i in ROSTER if ROSTER[i] in ('npn13G3', 'R1')],
        source_top_routes_reused=False, added_routes=[], added_labels=[],
        scope='Exact retained primitive masks and intended graph mapping; no complete PA',
        limitations=LIMITATIONS, native_extraction='not_executed', process_drc='not_executed',
        physical_qualified=False, rf_qualified=False, adopted=False)


def _write_json(path, value):
    with Path(path).open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, allow_nan=False, separators=(',', ':'))


def build(baseline_directory, geometry_root, destination, *, artifact_id):
    """Prepare source-only block-local geometry, or retain a precise fit blocker."""
    import pya
    identifier(artifact_id, 'artifact_id')
    baseline, report, source = _admit(baseline_directory, geometry_root)
    if artifact_id == source['projection']['artifact_id']:
        raise ValueError('New physical development artifact identity required')
    original = source['gds'].read_bytes()
    kl, recipes, boxes, placement, extent = _layout_inputs(report, source)
    root = Path(destination).resolve(); root.mkdir(parents=True, exist_ok=False)
    (root/'source-layout.gds').write_bytes(original)
    record = _record(root, baseline, report, source, recipes, boxes, placement, extent, artifact_id)
    if placement:
        out = pya.Layout(); out.dbu = kl.dbu; top = out.create_cell(TOP)
        for recipe in recipes:
            cell = out.create_cell(recipe['id']); cell.copy_tree(kl.cell(recipe['source_cell']))
            top.insert(pya.CellInstArray(cell.cell_index(), pya.Trans(0, False, *placement[recipe['id']])))
        out.write(str(root/'two-stage.gds'))
        scene = scene_io.import_gds(root/'two-stage.gds', scene_io.ASSETS/'SG13G2.xml', top_cell=TOP, source_revision=VERSION)
        for shape in scene['flattened_shapes']:
            path = shape['cell_path']; owners = [r['id'] for r in recipes if (':'+r['id']) in path]
            if len(owners) != 1:
                raise ValueError('Unambiguous primitive occurrence ownership required')
            identity = owners[0]; shape.update(instance_id='pa_ch_00.'+identity,
                ownership='passive_em_pending' if ROSTER[identity]=='LQ1' else 'compact_model',
                external_em_included=False, mapping='generated_unrouted')
        _write_json(root/'scene.json', scene)
    _write_json(root/'physical.json', record)
    (root/'intended.sp').write_text('\n'.join(l['card'] for l in report['topology']['leaves'])+'\n', encoding='utf-8', newline='\n')
    if source['gds'].read_bytes() != original:
        raise ValueError('Source changed during preparation')
    return verify(root)


def verify(destination):
    """Reopen current source plus every occurrence's full polygons/holes/texts."""
    import pya
    root = Path(destination).resolve(strict=True)
    record = exact._read(root/'physical.json')
    identifier(record['artifact_id'],'artifact_id')
    baseline, report, source = _admit(record['baseline_directory'], record['source_geometry_root'])
    if record['artifact_id']==source['projection']['artifact_id']:
        raise ValueError('Physical development cannot reuse the source artifact identity')
    if (root/'source-layout.gds').read_bytes() != source['gds'].read_bytes():
        raise ValueError('Retained source GDS bytes changed')
    kl, recipes, boxes, placement, extent = _layout_inputs(report, source)
    expected = _record(root, baseline, report, source, recipes, boxes, placement, extent, record['artifact_id'])
    if not same(record, expected) or (root/'intended.sp').read_text(encoding='utf-8') != '\n'.join(l['card'] for l in report['topology']['leaves'])+'\n':
        raise ValueError('Physical development source/graph/metadata changed')
    if not placement:
        if (root/'two-stage.gds').exists() or (root/'scene.json').exists():
            raise ValueError('Blocked fit cannot expose placed geometry')
        return record
    out = pya.Layout(); out.read(str(root/'two-stage.gds')); top = out.cell(TOP)
    if out.dbu != kl.dbu or top is None or any(not top.shapes(i).is_empty() for i in out.layer_indices()):
        raise ValueError('Exact unmodified primitive-only top required')
    actual_instances = list(top.each_inst())
    if len(actual_instances) != 10 or {out.cell(i.cell_index).name for i in actual_instances} != set(ROSTER):
        raise ValueError('Ten distinct physical occurrences required')
    masks = {}; labels = Counter()
    for recipe in recipes:
        ident = recipe['id']; cell = out.cell(ident); trans = pya.Trans(0, False, *placement[ident])
        instance = next(i for i in actual_instances if out.cell(i.cell_index).name == ident)
        if instance.is_regular_array() or instance.trans != trans:
            raise ValueError('Primitive occurrence transform changed')
        exact._equal(exact._observed(out, cell, pya.Trans()), exact._observed(kl, kl.cell(recipe['source_cell']), pya.Trans()))
        observed, text = exact._observed(kl, kl.cell(recipe['source_cell']), trans)
        for layer, region in observed.items():
            if layer not in masks: masks[layer] = pya.Region()
            masks[layer] += region
        labels.update(text)
    exact._equal(exact._observed(out, top, pya.Trans()), (masks, labels))
    scene = scene_io.import_gds(root/'two-stage.gds', scene_io.ASSETS/'SG13G2.xml', top_cell=TOP, source_revision=VERSION)
    for shape in scene['flattened_shapes']:
        owners = [i for i in ROSTER if (':'+i) in shape['cell_path']]
        if len(owners) != 1: raise ValueError('Scene primitive ownership differs')
        ident = owners[0]; shape.update(instance_id='pa_ch_00.'+ident,
            ownership='passive_em_pending' if ROSTER[ident]=='LQ1' else 'compact_model',
            external_em_included=False, mapping='generated_unrouted')
    if not same(scene, exact._read(root/'scene.json')):
        raise ValueError('Actual geometry and inspectable scene differ')
    return record
