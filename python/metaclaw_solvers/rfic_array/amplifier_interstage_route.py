"""First finite interstage leg on an admitted eleven-device matching parent.

Only S1 collector to XC_INT.PLUS is added. The existing capacitor, its MINUS
leg, circuit models, body/return obligations and all source placements survive.
Geometry screening and native connectivity do not establish RF performance.
"""
from copy import deepcopy
from contextlib import contextmanager
import json
import math
from pathlib import Path

from metaclaw_core import yaml_io
from metaclaw_core.rfdesign.records import identifier, same
from . import amplifier_matching_layout as matching
from . import amplifier_output_assembly as assembly
from . import amplifier_bias_feed as bias
from . import amplifier_emitter_access as emitter

base = assembly.base
SCHEMA = 'metahz.rfic-first-interstage-route/1'
VERSION = 'selected-eleven-first-interstage-metal-stack-20261005-v1'
FILE = 'interstage-route.yaml'
GDS = 'interstage-route.gds'
CELL = 'pa_first_interstage_access'
COLLECTOR = 'pa_ch_00.XS1_npn13G3.C'
PLUS = 'pa_ch_00.XC_INT.PLUS'
MINUS = 'pa_ch_00.XC_INT.MINUS'
SCOPE = ('First-stage collector to existing interstage capacitor PLUS only; '
         'MINUS-to-stage2 matching, supplies, body/return, impedance and RF remain unestablished')


def _case(case):
    if type(case) is not str or case not in ('positive', 'missing_via1'):
        raise ValueError('Exact positive or independent missing_via1 case required')


def _captured_bytes(witness, path, *, max_bytes):
    """Consume the existing operation's bytes; never recapture or reread."""
    path = Path(path).absolute()
    if path not in witness.files:
        raise ValueError('Input was not captured by the admitted operation: '+str(path))
    raw = witness.files[path]
    if type(raw) is not bytes or len(raw) > max_bytes:
        raise ValueError('Captured input exceeds parser byte limit')
    return raw


def _captured_yaml(witness, path, *, max_bytes=yaml_io.MAX_BYTES):
    return yaml_io.loads(_captured_bytes(witness, path, max_bytes=max_bytes), max_bytes=max_bytes)


def _captured_json(witness, path, *, max_bytes):
    # Preserve the old raw-extraction reader's UTF-8 and JSON-only semantics.
    # YAML's BOM/type coercion rules must not replace json.loads here.
    return json.loads(_captured_bytes(witness, path, max_bytes=max_bytes).decode('utf-8'))


def _reserved_artifacts(parent, original, rows, baseline, readback_root, witness):
    reserved = {parent['artifact_id'], original['artifact_id'], baseline['request_binding']['geometry_artifact_id']}
    reserved.update(row['request_binding']['geometry_artifact_id'] for row in rows.values())
    # These exact two files were independently reimported and compared by
    # _admit_matching_parent. Do not discover identities from live rereads or
    # recursively scan arbitrary fields in a caller-supplied object.
    for case in ('positive', 'missing_via1'):
        report = _captured_yaml(witness, Path(readback_root)/(case+'.yaml'), max_bytes=64*1024**2)
        identity = report['source']['artifact_id']
        if identity != report['observation']['request_binding']['geometry_artifact_id']:
            raise ValueError('Admitted matching source/control identity differs')
        reserved.add(identity)
    return reserved


def _terminals(parent):
    pins = deepcopy(parent['current_primitives']['terminals'] + parent['capacitor']['terminals'])
    pins.append(deepcopy(parent['plan']['external_face']))
    prior = parent['prior_routes']
    if prior.get('schema') != emitter.PAIR_SCHEMA:
        raise ValueError('Both admitted emitter access faces required')
    pins.extend(deepcopy(p['landing']) for p in emitter.access_plans(prior, positive_only=True))
    if len({p['id'] for p in pins}) != len(pins):
        raise ValueError('Unique complete parent physical terminal inventory required')
    return pins


def _endpoints(parent):
    value = dict(terminals=_terminals(parent))
    a = assembly._pin(value, COLLECTOR, 'Metal1', 'c', 'S1_COLLECTOR')
    b = assembly._pin(value, PLUS, 'TopMetal1', 'PLUS', 'S1_COLLECTOR')
    c = assembly._pin(value, MINUS, 'Metal5', 'MINUS', 'S2_MATCH')
    for pin, identity, layer in ((a, 'XS1_npn13G3', 8), (b, 'XC_INT', 126), (c, 'XC_INT', 67)):
        if pin['device_id'] != 'pa_ch_00.' + identity or pin['gds_layer'] != layer or pin['datatype'] != 2:
            raise ValueError('Exact original device and finite source pin layer required')
    leaves = {v['id']: v for v in parent['topology']['leaves']}
    if leaves['XC_INT']['terminals'] != ['S1_COLLECTOR', 'S2_MATCH']:
        raise ValueError('Exact existing two-stage interstage capacitor intent required')
    return a, b


def _scene(layout, top):
    """All actual masks and holes, including any top-local source geometry."""
    shapes = []
    for (layer, datatype), region in bias._layer_regions(layout, top).items():
        shapes.extend(assembly._shape('source.%s.%s' % (layer, datatype),
                                     'gds:%s:%s' % (layer, datatype), region, layout.dbu))
    return dict(source=dict(precision_m=layout.dbu * 1e-6), flattened_shapes=shapes)


def _queries(generated, audit, groups, rule):
    """Every new full metal polygon must belong to one of the two endpoints."""
    shape_groups = {}
    for island in audit['conductive_islands']:
        for identity in island['source_shape_ids']:
            shape_groups.setdefault(identity, set()).add(island['conductive_group_id'])
    result = []
    for shape in generated:
        names = [k for k in rule['metals'] if rule['masks'][k] == shape['layer_id']]
        if not names:
            continue
        actual = shape_groups.get(shape['id'], set())
        if len(actual) != 1:
            raise ValueError('Whole new metal has no unique source connectivity group')
        group = next(iter(actual))
        endpoint = COLLECTOR if group == groups[COLLECTOR] else PLUS if group == groups[PLUS] else None
        if endpoint is None:
            raise ValueError('Unconnected or foreign new routing metal')
        result.append(dict(id=shape['id'], layer_id=shape['layer_id'],
                           symbol=base.reader.METALS[names[0]],
                           outer_um=deepcopy(shape['outer_um']), holes_um=deepcopy(shape['holes_um']),
                           expected_endpoint=endpoint))
    if not result:
        raise ValueError('Complete nonempty new metal support required')
    return result


def plan(scene, parent, stack, *, rule, case='positive'):
    """Bounded external-stack search; a blocked result is not infeasibility."""
    import pya
    _case(case)
    a, b = _endpoints(parent)
    pins = _terminals(parent)
    dbu = parent['dbu_um']
    if scene['source']['precision_m'] * 1e6 != dbu:
        raise ValueError('Exact source scene grid required')
    bounds = parent['reservation_size_dbu']; shapes = scene['flattened_shapes']
    before = base._audit(scene, dict(terminals=pins), stack)
    contacts = {v['id']: v for v in before['terminal_contacts']}
    if (len(contacts) != len(pins) or before['unexpected_multinet_groups']
            or any(contacts[i]['contact_status'] != 'resolved' for i in (COLLECTOR, PLUS, MINUS))):
        raise ValueError('Full finite first collector and both separate capacitor plates required')
    groups = base._groups(before)
    if len({groups[i] for i in (COLLECTOR, PLUS, MINUS)}) != 3:
        raise ValueError('Collector and both capacitor plates must initially be separate')
    def allowed(identity):
        return {sid for island in before['conductive_islands']
                if island['conductive_group_id'] == groups[identity] for sid in island['source_shape_ids']}
    probe = assembly.stack_proposal([0., 0.], rule, dbu)
    half = max(max(abs(r.bbox().left), abs(r.bbox().right)) for r in probe.values())
    space = math.ceil(max(v['spacing'] for v in rule['metals'].values()) / dbu - 1e-8)
    cap = next(v for v in parent['current_primitives']['occurrences'] if v['id'] == 'XC_INT')
    box = [cap['source_bbox_dbu'][i] + cap['translation_dbu'][i % 2] for i in range(4)]
    xs = {box[0] - space - half, box[2] + space + half, round(a['anchor_um'][0] / dbu)}
    ys = {box[1] - space - half, box[3] + space + half, round(a['anchor_um'][1] / dbu)}
    candidates = sorted(((x, y) for x in xs for y in ys),
                        key=lambda q: (abs(q[0]*dbu-a['anchor_um'][0])+abs(q[1]*dbu-a['anchor_um'][1]), q))
    result = dict(status='blocked', version=VERSION, case=case, new_polygons=[], native_queries=[],
                  terminal_ids=[COLLECTOR, PLUS], source_terminals=deepcopy([a, b]),
                  rejected_candidates=[], physical_qualified=False, rf_qualified=False,
                  search='At most nine source-edge external stacks; no completeness claim')
    for x, y in candidates:
        center = [x*dbu, y*dbu]
        regions = assembly.stack_proposal(center, rule, dbu)
        errors = assembly.screen_stack(regions, shapes, rule=rule, dbu=dbu, bounds=bounds)
        if errors:
            result['rejected_candidates'].append(dict(center_um=center, diagnostics=errors)); continue
        generated = []
        for name, region in regions.items():
            generated += assembly._shape('interstage.stack.'+name, rule['masks'][name], region, dbu)
        combined = shapes + generated
        m1, detail = assembly._collector_wire(a['anchor_um'], center, combined, source_ids=allowed(COLLECTOR),
            target_ids={r['id'] for r in generated}, rule=rule, dbu=dbu, bounds=bounds)
        if m1 is None:
            result['rejected_candidates'].append(dict(center_um=center, diagnostics=[detail])); continue
        top, upper = assembly._wire(center, b['anchor_um'], combined, metal='TopMetal1',
            allowed=allowed(PLUS)|{r['id'] for r in generated}, rule=rule, dbu=dbu, bounds=bounds)
        if top is None:
            result['rejected_candidates'].append(dict(center_um=center, diagnostics=[upper])); continue
        generated += assembly._shape('interstage.collector', rule['masks']['Metal1'], m1, dbu)
        generated += assembly._shape('interstage.plus', rule['masks']['TopMetal1'], top, dbu)
        after = base._audit(dict(scene, flattened_shapes=shapes+generated), dict(terminals=pins), stack)
        try:
            base.branch.check_partition(groups, base._groups(after), [(COLLECTOR, PLUS)])
            if after['unexpected_multinet_groups']:
                raise ValueError('Foreign intended-net join')
            queries = _queries(generated, after, base._groups(after), rule)
        except ValueError as exc:
            result['rejected_candidates'].append(dict(center_um=center, diagnostics=[str(exc)])); continue
        # The control changes exactly the accepted positive's new Via1, never
        # selects a different route or a different external stack.
        if case == 'missing_via1':
            generated = [r for r in generated if not r['id'].startswith('interstage.stack.Via1.')]
            after = base._audit(dict(scene, flattened_shapes=shapes+generated), dict(terminals=pins), stack)
            try:
                base.branch.check_partition(groups, base._groups(after), [])
                if after['unexpected_multinet_groups']:
                    raise ValueError('Control changed a foreign partition')
                queries = _queries(generated, after, base._groups(after), rule)
            except ValueError as exc:
                result['rejected_candidates'].append(dict(center_um=center, diagnostics=['INDEPENDENT_CUT_NOT_OBSERVED', str(exc)]))
                return result
        result.update(status='screened_first_interstage_access', new_polygons=generated, native_queries=queries,
                      stack_center_um=center, collector_access=detail, upper_access=upper,
                      omitted_polygon=base._polygons(regions['Via1'], dbu) if case == 'missing_via1' else None)
        return result
    return result


def _admit(source_root, readback_root, *, cancelled=None):
    parent, original, rows, witness, baseline = bias._admit_matching_pair(source_root, readback_root,cancelled=cancelled)
    _endpoints(parent)
    profile = _captured_yaml(witness, Path(baseline['native_root'])/'extraction-plan.yaml', max_bytes=32*1024**2)['profile']
    witness.current()
    return parent, original, rows, witness, baseline, profile


def _inputs(source_root, readback_root, *, artifact_id, case):
    _case(case); identifier(artifact_id, 'artifact_id')
    source_root = Path(source_root).resolve(strict=True)
    readback_root = Path(readback_root).resolve(strict=True)
    return _render_inputs(source_root, readback_root, artifact_id=artifact_id, case=case,
                          admitted=_admit(source_root, readback_root))


def _render_inputs(source_root, readback_root, *, artifact_id, case, admitted):
    """Private reconstruction from this call's freshly admitted parent."""
    import pya
    _case(case); identifier(artifact_id, 'artifact_id')
    parent, original, rows, witness, baseline, profile = admitted
    if artifact_id in _reserved_artifacts(parent, original, rows, baseline, readback_root, witness):
        raise ValueError('New independently identified interstage artifact required')
    _, stack = base._process_inputs(parent['pdk_source'], witness)
    rule = assembly.rules(parent['pdk_source'])
    layout = pya.Layout(); layout.read(str(Path(source_root)/matching.GDS)); top = layout.cell(base.source.TOP)
    if top is None or layout.dbu != parent['dbu_um'] or layout.cell(CELL) is not None:
        raise ValueError('Exact unchanged matching top/grid and fresh route occurrence required')
    proposal = plan(_scene(layout, top), parent, stack, rule=rule, case=case)
    record = dict(schema=SCHEMA, version=VERSION, artifact_id=artifact_id, source_binding=deepcopy(parent['source_binding']),
        source_root=str(Path(source_root).resolve()), source_readback_root=str(Path(readback_root).resolve()),
        source_artifact_id=parent['artifact_id'], source_request_binding=deepcopy(baseline['request_binding']),
        pdk_source=parent['pdk_source'], case=case, parent=deepcopy(parent), plan=proposal, dbu_um=layout.dbu,
        top_cell=base.source.TOP, expected_device_count=11, parent_transform=None,
        physical_qualified=False, rf_qualified=False, adopted=False, full_lvs=False, body_access_qualified=False,
        second_interstage_leg_connected=False, external_supply_connected=False, external_return_connected=False,
        extracted_impedance=None, scope=SCOPE)
    if proposal['status'] == 'screened_first_interstage_access':
        cell = layout.create_cell(CELL)
        for shape in proposal['new_polygons']:
            _, layer, datatype = shape['layer_id'].split(':')
            for polygon in base._region(shape, layout.dbu).each():
                cell.shapes(layout.layer(int(layer), int(datatype))).insert(polygon)
        top.insert(pya.CellInstArray(cell.cell_index(), pya.Trans()))
    witness.current()
    return record, original, rows, witness, baseline, profile, layout, top


def build(source_root, readback_root, destination, *, artifact_id, case='positive'):
    result = _inputs(source_root, readback_root, artifact_id=artifact_id, case=case)
    return _publish_source(source_root, destination, result)


def _publish_source(source_root, destination, result):
    record, _, _, witness, _, _, layout, top = result
    out = base._destination(destination, witness); out.mkdir(parents=True, exist_ok=False)
    (out/'intended.sp').write_bytes(witness.files[(Path(source_root)/'intended.sp').resolve()])
    yaml_io.write_yaml(out/FILE, record, max_bytes=64*1024**2)
    if record['plan']['status'] == 'screened_first_interstage_access':
        top.write(str(out/GDS)); bias._compare_top(layout, top, out/GDS)
    witness.current(); return record


def _capture_current_tree(witness, root):
    """Never replace an existing membership baseline during an operation."""
    root = Path(root).absolute()
    witness.current()
    witness._plain(root)
    if root not in witness.trees:
        witness.tree(root)
    witness.current()


def _verify_with(root, inputs):
    root = Path(root).resolve(strict=True); retained = yaml_io.read_yaml(root/FILE, max_bytes=64*1024**2)
    if retained.get('schema') != SCHEMA or retained.get('version') != VERSION:
        raise ValueError('Explicit first interstage source version required')
    result = inputs(retained['source_root'], retained['source_readback_root'], artifact_id=retained['artifact_id'], case=retained['case'])
    record, _, _, witness, _, _, layout, top = result; _capture_current_tree(witness, root)
    if not same(record, retained) or not same(retained, _captured_yaml(witness, root/FILE)):
        raise ValueError('Current first interstage source differs')
    if witness.files[root/'intended.sp'] != witness.files[Path(record['source_root'])/'intended.sp']:
        raise ValueError('Original eleven-device circuit changed')
    if record['plan']['status'] == 'screened_first_interstage_access':
        bias._compare_top(layout, top, root/GDS)
    elif (root/GDS).exists():
        raise ValueError('Blocked route cannot expose accepted geometry')
    witness.current(); return result


def _verify(root):
    return _verify_with(root, _inputs)


def verify(root):
    return _verify(root)[0]


def _context(record, original):
    context = matching._context(record['parent'], original)
    context['first_interstage'] = dict(version=VERSION, case=record['case'], terminal_ids=[COLLECTOR, PLUS],
        native_queries=deepcopy(record['plan']['native_queries']), scope=SCOPE)
    return context


def _oracle(record, original):
    result = matching.oracle(record['parent'], original); result['artifact_id'] = record['artifact_id']; return result


def prepare_native(root, destination, *, profile):
    return _prepare_verified(root, destination, profile=profile, verified=_verify(root))


def _prepare_verified(root, destination, *, profile, verified):
    record, original, _, witness, _, admitted, _, _ = verified
    if record['plan']['status'] != 'screened_first_interstage_access' or not same(profile, admitted):
        raise ValueError('Screened source and exact admitted eleven-device profile required')
    base._destination(destination, witness)
    request = base.extraction_request.prepare(GDS, 'intended.sp', input_root=root, top_cell=base.source.TOP,
        profile=profile, destination=destination, context=_context(record, original), source_binding=record['source_binding'],
        geometry_artifact_id=record['artifact_id'], component_id='pa_ch_00', required_families=base.reader.FAMILIES)
    yaml_io.write_yaml(Path(destination)/'source-expectation.yaml', dict(primitives=_oracle(record, original), queries=record['plan']['native_queries']))
    witness.current(); return request


def observe_route(plan, regions, *, source_dbu_um, native_dbu_um):
    from . import extraction_database as database
    return [dict(query=deepcopy(q), support=assembly.access.full_polygon_support(
        database.source_polygon_dbu(q['outer_um'], q['holes_um'], source_dbu_um=source_dbu_um, native_dbu_um=native_dbu_um),
        regions, symbol=q['symbol'])) for q in plan['native_queries']]


def assess_native(baseline, current, record):
    issues = []; joined = False
    try:
        _case(record['case'])
        if (not same(baseline['request_binding'], record['source_request_binding'])
                or current['request_binding']['geometry_artifact_id'] != record['artifact_id']
                or current['request_binding']['source_revision_id'] != record['source_binding']['design_revision_id']
                or current['request_binding']['component_id'] != 'pa_ch_00'):
            raise ValueError('Exact old/current native source identities required')
        for key in ('profile_id', 'source_revision_id', 'top_cell', 'dbu_um'):
            if not same(current['request_binding'][key], baseline['request_binding'][key]):
                raise ValueError('Exact matching profile, revision, top and grid required')
        for key in ('request_id', 'attempt_id', 'nonce', 'geometry_artifact_id'):
            if current['request_binding'][key] == baseline['request_binding'][key]:
                raise ValueError('Independent first interstage native attempt required')
        old_inventory, old = assembly._partition(baseline, 11); inventory, new = assembly._partition(current, 11)
        if not same(old_inventory, inventory):
            raise ValueError('All eleven primitive identities, dimensions and roles must survive')
        a, b = ('pin', COLLECTOR), ('pin', PLUS)
        for pin, identity, role in ((COLLECTOR, 'XS1_npn13G3', 'C'), (PLUS, 'XC_INT', 'mim_top'), (MINUS, 'XC_INT', 'mim_btm')):
            key = ('pin', pin); device = ('primitive', identity, role)
            if not old.get(key) or not new.get(key) or old.get(device) != old[key] or new.get(device) != new[key]:
                raise ValueError('Full source finite pin/native role support required')
        if old[a] == old[b]:
            raise ValueError('Independent baseline collector and interstage PLUS required')
        for report, groups in ((baseline, old), (current, new)):
            faces = dict(report['prior_emitter_landings']); faces['output'] = report['output_observation']
            if set(faces) != {'1', '2', 'output'}:
                raise ValueError('Both emitter faces and output face required')
            for key, face in faces.items():
                original_face = baseline['output_observation'] if key == 'output' else baseline['prior_emitter_landings'][key]
                if (face['support_status'] != 'OBSERVED' or len(face['full_pin_net_ids']) != 1
                        or not same(face['source_terminal'], original_face['source_terminal'])):
                    raise ValueError('Previously admitted finite face changed or lost support')
                groups[('retained_face', face['source_terminal']['id'])] = face['full_pin_net_ids'][0]
        base.branch.check_partition(old, new, [(a, b)] if record['case'] == 'positive' else [])
        joined = new[a] == new[b]
        if joined != (record['case'] == 'positive'):
            raise ValueError('Exact causal Via1 partition not observed')
        expected = record['plan']['native_queries']; observed = current['route_observations']
        if not expected or len(expected) != len(observed):
            raise ValueError('Every full new metal component needs saved support')
        for query, item in zip(expected, observed):
            if (not same(query, item['query']) or item['support']['status'] != 'FULL_POLYGON_SINGLE_NATIVE_NET'
                    or item['support']['net_ids'] != [new[('pin', query['expected_endpoint'])]]):
                raise ValueError('New source metal polygon support differs')
        if current.get('unavailable_conductor_symbols'):
            raise ValueError('Required native layers unavailable')
    except (ValueError, KeyError, TypeError, IndexError) as exc:
        issues.append(dict(code='FIRST_INTERSTAGE_ROUTE_UNESTABLISHED', detail=str(exc)))
    return dict(schema='metahz.rfic-first-interstage-assessment/1', request_binding=deepcopy(current['request_binding']),
        baseline_request_binding=deepcopy(baseline['request_binding']), case=record['case'],
        expected_topology_observed=not issues, collector_interstage_plus_same_saved_net=joined,
        device_count=len(current['saved_inventory']['devices']), diagnostics=issues, scope=SCOPE,
        physical_qualified=False, rf_qualified=False, adopted=False, full_lvs=False, body_access_qualified=False,
        second_interstage_leg_connected=False, external_supply_connected=False, external_return_connected=False)


def inspect_native(job_dir, source_root):
    """Fresh saved-database import under the actual staged request; no dispatch."""
    return _inspect_verified(job_dir, source_root, _verify(source_root))


def _inspect_verified(job_dir, source_root, verified):
    import pya
    from . import extraction_database as database, extraction_backend
    from .extraction_queries import _read
    from metaclaw_core.rfdesign import extraction_evidence
    root = Path(job_dir).resolve(strict=True); source_root = Path(source_root).resolve(strict=True)
    record, original, _, witness, baseline, admitted, _, _ = verified; _capture_current_tree(witness, root)
    if record['plan']['status'] != 'screened_first_interstage_access':
        raise ValueError('Blocked source cannot enter native readback')
    request = _captured_yaml(witness, root/'request.yaml'); base.extraction_request.validate_staged(request, root)
    if (request['geometry_artifact_id'] != record['artifact_id'] or request['component_id'] != 'pa_ch_00'
            or request['top_cell'] != base.source.TOP or request['required_families'] != base.reader.FAMILIES
            or not same(request['source_binding'], record['source_binding'])
            or not same(request['context'], _context(record, original))
            or Path(request['inputs']['layout']['source_path']).resolve() != source_root/GDS
            or Path(request['inputs']['intended']['source_path']).resolve() != source_root/'intended.sp'):
        raise ValueError('Exact first interstage native/source binding required')
    profile = base.reader._admitted_profile(root, request)
    if not same(profile, admitted): raise ValueError('Actual source profile changed')
    receipt = base.reader._receipt(root, request); expected = _oracle(record, original)
    if not same(_captured_yaml(witness, root/'source-expectation.yaml'), dict(primitives=expected, queries=record['plan']['native_queries'])):
        raise ValueError('Independent eleven-device source expectation changed')
    result = _captured_yaml(witness, root/'result.yaml', max_bytes=database.MAX_JSON_BYTES)
    extraction_evidence.inspect_result(result, request=request, artifact_root=root)
    extraction_backend.collect(_captured_yaml(witness, root/'extraction-plan.yaml'), exit_code=0)
    if (result['recognition']['status'] != 'complete' or result['comparison'] != {'status':'not_requested'}
            or result['process_rules'] != {'status':'not_requested'} or result['reduction_map']):
        raise ValueError('Only unreduced source recognition admitted')
    raw = _captured_json(witness, root/'native/raw-extraction.json', max_bytes=database.MAX_JSON_BYTES)
    bindings = database.source_layer_bindings(request, raw); native = pya.LayoutToNetlist()
    native.read_l2n(str(database._bounded(root/'native/result.l2n', database.MAX_DB_BYTES)))
    saved = database.inventory(native, database_id=request['attempt_id']+'.saved_readback', top_cell=request['top_cell'],
                               dbu_um=request['dbu_um'], source_bindings=bindings, families=profile['families'])
    support = base.reader.inductor_port_support(bindings, saved['layers'], root/'native/deck', families=profile['families'])
    symbols = ({base.reader.METALS[p['terminal']['layer']] for d in expected['devices'] if d['family'] != 'inductor' for p in d['pins']}
               | set(support['symbols']) | {q['symbol'] for q in record['plan']['native_queries']})
    prior = record['parent']['prior_routes']
    landings = emitter.access_plans(prior, positive_only=True)
    symbols |= {base.reader.METALS[p['landing']['layer']] for p in landings}
    regions = []; budget = [database.MAX_POLYGONS, database.MAX_VERTICES]; unavailable = []
    for symbol in sorted(symbols):
        if symbol not in bindings or sum(layer['name'] == symbol for layer in saved['layers']) != 1:
            unavailable.append(symbol); continue
        layer = _read(native, 'polygons_by_name', symbol)
        for ci, circuit in enumerate(_read(_read(native, 'netlist'), 'each_circuit')):
            if _read(circuit, 'name') != request['top_cell']:
                raise ValueError('Exact flat private PA source required')
            for net in _read(circuit, 'each_net'):
                polygons = database._region_polygons(_read(native, 'shapes_of_net', net, layer, False), budget)
                if polygons:
                    regions.append(dict(id=f'pa.interstage.region.{len(regions)}', net_id=f'saved.c{ci}.n{_read(net,"cluster_id")}',
                        native_layer_symbol=symbol, source_binding=deepcopy(bindings[symbol]),
                        coordinate_frame='NATIVE_NET_CIRCUIT_LOCAL', dbu_um=request['dbu_um'], polygons=polygons))
    pins = base.reader._pin_observations(expected, regions, native_dbu_um=request['dbu_um'], inductor_support=support)
    local = base.reader._device_local_support(expected, saved, request=request)
    assessment = base.reader.assess(expected, saved, pins, local)
    current = dict(request_binding={k:request[k] for k in database.IDENTITY}, saved_inventory=saved,
        pin_observations=pins, assessment=assessment, strict_raw_saved_replay=database.compare(raw, saved),
        native_contact_regions=regions, unavailable_conductor_symbols=unavailable, execution_receipt=receipt,
        source_root=str(source_root), native_root=str(root),
        output_observation=assembly.observe_output(record['parent']['plan']['external_face'], regions,
            source_dbu_um=expected['source_dbu_um'], native_dbu_um=request['dbu_um']),
        prior_emitter_landings={str(p['stage']):emitter.observe_landing(p['landing'], regions,
            source_dbu_um=expected['source_dbu_um'], native_dbu_um=request['dbu_um']) for p in landings},
        route_observations=observe_route(record['plan'], regions, source_dbu_um=expected['source_dbu_um'], native_dbu_um=request['dbu_um']))
    summary = assess_native(baseline, current, record); witness.current()
    return dict(schema='metahz.rfic-first-interstage-readback/1', source=record, observation=current,
                summary=summary, physical_qualified=False, rf_qualified=False, adopted=False)


class _OperationWitness(base.reader._Witness):
    """Keep the original admission's membership fixed through inherited readers."""

    def __init__(self, fresh):
        fresh.current()
        self.files = dict(fresh.files)
        self.trees = {path: set(members) for path, members in fresh.trees.items()}
        self.size = fresh.size
        fresh.current()
        self.current()

    def tree(self, path):
        path = Path(path).absolute()
        self.current()
        self._plain(path)
        if path not in self.trees:
            super().tree(path)
        self.current()


class _Operation:
    """One private live admission, never an accepted report or durable cache.

    Construct only from source/readback paths. All case plans, persisted source
    comparisons and saved native imports still run at their original boundary.
    No caller receives the admission tuple or its mutable byte witness.
    """

    def __init__(self, source_root, readback_root, *, cancelled=None):
        self._closed = True
        self._admitted = None
        self._identities = {}
        self._cancelled = cancelled
        if cancelled is not None and not callable(cancelled):
            raise TypeError('Cancellation must be callable')
        self._source_root = Path(source_root).resolve(strict=True)
        self._readback_root = Path(readback_root).resolve(strict=True)
        self._cancel()
        options={} if cancelled is None else {'cancelled':cancelled}
        parent, original, rows, witness, baseline, profile = _admit(self._source_root, self._readback_root,**options)
        self._admitted = parent, original, rows, _OperationWitness(witness), baseline, profile
        self._closed = False
        self.check()

    def _cancel(self):
        if self._cancelled is not None and self._cancelled():
            raise KeyboardInterrupt('First interstage operation cancelled')

    def close(self):
        self._closed = True
        self._admitted = None
        self._identities.clear()
        self._cancelled = None

    def check(self):
        if self._closed:
            raise ValueError('First interstage operation is closed')
        try:
            self._cancel()
            for path in (self._source_root, self._readback_root):
                if path.resolve(strict=True) != path:
                    raise ValueError('First interstage parent path changed during operation')
            for path in self._admitted[3].trees:
                self._admitted[3]._plain(path)
            self._admitted[3].current()
            self._cancel()
        except BaseException:
            self.close()
            raise

    @contextmanager
    def _stage(self):
        self.check()
        try:
            yield
            self.check()
        except BaseException:
            self.close()
            raise

    def parent(self):
        with self._stage():
            parent, _, _, _, baseline, profile = self._admitted
            return deepcopy(dict(source=parent, baseline=baseline, profile=profile))

    def _inputs(self, source_root, readback_root, *, artifact_id, case):
        self.check()
        if (Path(source_root).resolve(strict=True) != self._source_root
                or Path(readback_root).resolve(strict=True) != self._readback_root):
            raise ValueError('First interstage operation is bound to its exact parent paths')
        # Reconstruction may freely use working copies; returned records and
        # observations can never mutate a later case's admitted parent.
        parent, original, rows, witness, baseline, profile = self._admitted
        admitted = (*deepcopy((parent, original, rows)), witness, *deepcopy((baseline, profile)))
        result = _render_inputs(self._source_root, self._readback_root,
                                artifact_id=artifact_id, case=case, admitted=admitted)
        self.check()
        return result

    def _claim(self, source_root, record):
        owner = (Path(source_root).absolute(), record['case'])
        prior = self._identities.get(record['artifact_id'])
        if prior is not None and prior != owner:
            raise ValueError('Independent interstage case artifact identities required')
        self._identities[record['artifact_id']] = owner

    def build(self, destination, *, artifact_id, case='positive'):
        with self._stage():
            result = self._inputs(self._source_root, self._readback_root, artifact_id=artifact_id, case=case)
            self._claim(destination, result[0])
            record = _publish_source(self._source_root, destination, result)
            _capture_current_tree(self._admitted[3], Path(destination).resolve(strict=True))
            return deepcopy(record)

    def verify(self, source_root):
        with self._stage():
            record, original, _, _, baseline, profile, _, _ = _verify_with(source_root, self._inputs)
            self._claim(source_root, record)
            return deepcopy(dict(source=record, original=original, baseline=baseline, profile=profile))

    def prepare_native(self, source_root, destination, *, profile):
        with self._stage():
            verified = _verify_with(source_root, self._inputs)
            self._claim(source_root, verified[0])
            return deepcopy(_prepare_verified(source_root, destination, profile=deepcopy(profile), verified=verified))

    def inspect_native(self, job_dir, source_root):
        with self._stage():
            verified = _verify_with(source_root, self._inputs)
            self._claim(source_root, verified[0])
            return deepcopy(_inspect_verified(job_dir, source_root, verified))


@contextmanager
def _operation(source_root, readback_root, *, cancelled=None):
    """Open afresh for each preparation, native admission or saved readback.

    Methods expose independent records only. The operation cannot be reopened,
    supplied a prior admission, or kept alive after an exception or cancellation.
    Native execution itself remains under the existing coordinator/ledger.
    """
    operation = _Operation(source_root, readback_root, cancelled=cancelled)
    try:
        yield operation
        operation.check()
    finally:
        operation.close()
