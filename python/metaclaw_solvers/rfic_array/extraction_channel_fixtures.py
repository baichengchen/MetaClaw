"""Exact channel PCell specimens with predeclared, unreduced native oracles.

Preparation executes the existing local PCells only when explicitly invoked by
the campaign worker. It never invokes extraction, comparison, DRC or RF tools.
Positive/bridge-negative specimens share the same independent reference circuit.
"""
from copy import deepcopy
from decimal import Decimal
from pathlib import Path
import json

from metaclaw_core import yaml_io

REVISION = 'ihp-channel-device-fixtures-20261003-v1'
SCHEMA = 'metahz.rfic-channel-device-oracle/1'
CASES = {
    'npn13g2_nx10': dict(family='npn13G2', count=1,
        overrides=dict(Nx=10, Ny=1, le='0.9u', we='0.07u', bn='SUBSTRATE'),
        parameters=dict(we='0.07', le='0.9', Nx='10', m='1'),
        roles=['C', 'B', 'E', 'S'], pins={'C':'C', 'B':'B', 'E':'E'},
        bridge=['C', 'B'], body='S', interchangeable=[],
        reference=['Q0 C B E SUBSTRATE npn13G2 le=0.9u we=0.07u Nx=10 m=1']),
    'rfnmos_ng8_w40': dict(family='rfnmos', count=8,
        overrides=dict(w='40u', ws='5u', l='0.13u', ng=8),
        parameters=dict(W='5', L='0.13'), roles=['S', 'G', 'D', 'B'],
        pins={'S':'S', 'G':'G', 'D':'D', 'B':'TIE'}, bridge=['G', 'B'], body='B',
        interchangeable=[['S', 'D']],
        reference=[f'M{i} D G S BODY rfnmos w=5u l=0.13u ng=1 m=1' for i in range(8)]),
    'rfnmos_ng2_w10': dict(family='rfnmos', count=2,
        overrides=dict(w='10u', ws='5u', l='0.13u', ng=2),
        parameters=dict(W='5', L='0.13'), roles=['S', 'G', 'D', 'B'],
        pins={'S':'S', 'G':'G', 'D':'D', 'B':'TIE'}, bridge=['G', 'B'], body='B',
        interchangeable=[['S', 'D']],
        reference=[f'M{i} D G S BODY rfnmos w=5u l=0.13u ng=1 m=1' for i in range(2)]),
    'rhigh_2x7p095': dict(family='rhigh', count=1,
        overrides=dict(w='2u', l='7.095u', b='0', ps='0.18u', Calculate='R', bn='SUBSTRATE'),
        parameters=dict(w='2', l='7.095', ps='0', b='0', m='1'),
        roles=['rhigh_1', 'rhigh_2', 'rhigh_sub'],
        pins={'rhigh_1':'PLUS0', 'rhigh_2':'MINUS0'},
        bridge=['rhigh_1', 'rhigh_2'], body='rhigh_sub',
        interchangeable=[['rhigh_1', 'rhigh_2']],
        reference=['XR0 P N SUBSTRATE rhigh w=2u l=7.095u b=0 ps=0.18u']),
    'rhigh_2x1p33': dict(family='rhigh', count=1,
        overrides=dict(w='2u', l='1.33u', b='0', ps='0.18u', Calculate='R', bn='SUBSTRATE'),
        parameters=dict(w='2', l='1.33', ps='0', b='0', m='1'),
        roles=['rhigh_1', 'rhigh_2', 'rhigh_sub'],
        pins={'rhigh_1':'PLUS0', 'rhigh_2':'MINUS0'},
        bridge=['rhigh_1', 'rhigh_2'], body='rhigh_sub',
        interchangeable=[['rhigh_1', 'rhigh_2']],
        reference=['XR0 P N SUBSTRATE rhigh w=2u l=1.33u b=0 ps=0.18u']),
}
NETS = {'C':'C', 'B':'BODY', 'E':'E', 'S':'S', 'G':'G', 'D':'D',
        'rhigh_1':'P', 'rhigh_2':'N'}


def fixture_id(case, negative=False):
    if case not in CASES:
        raise ValueError('Unknown exact channel fixture')
    return 'ihp_channel_'+case+('_bridge_v1' if negative else '_positive_v1')


def frozen_oracle(identity):
    choices = [(key, neg) for key in CASES for neg in (False, True)
               if fixture_id(key, neg) == identity]
    if len(choices) != 1:
        raise ValueError('Unknown exact channel oracle')
    key, negative = choices[0]
    r = CASES[key]
    names = {role: NETS[role] for role in r['pins']}
    if r['family'] == 'npn13G2':
        names['B'] = 'B'
    return dict(schema=SCHEMA, revision=REVISION, fixture_id=identity, case=key,
        family=r['family'], top_cell='channel_device_fixture',
        pcell_parameters=deepcopy(r['overrides']), expected_device_count=r['count'],
        expected_parameters_native=deepcopy(r['parameters']),
        parameter_units={k: '1' if k in ('Nx', 'm', 'b') else 'um' for k in r['parameters']},
        relative_tolerance='1e-12', terminal_order=r['roles'][:],
        named_terminal_anchors=names, interchangeable_roles=deepcopy(r['interchangeable']),
        body_terminal=r['body'], body_anchor_present=r['body'] in r['pins'],
        expected_bridge_roles=r['bridge'][:] if negative else None,
        intended_reference_lines=r['reference'][:],
        normalization='raw unreduced fingers; no inferred width/multiplicity rewrite',
        expected_backend_comparison='not_requested',
        physical_qualified=False, extractor_qualified=False, body_access_qualified=False,
        limitations=['PCell generation and independent oracle preparation are not native recognition.',
            'No DRC, full-channel routing, RF model validity or fabricated-device qualification.',
            'HBT drawn dimensions are not the compact model effective dimensions.',
            'HBT/resistor substrate labels do not manufacture metal body access.',
            'A MOS body-net association alone does not prove a typed body/tap/contact path.',
            'Negative metal bridges are deliberate faults, not claimed legal routing.',
            'Native comparison is not requested; reference X cards require local models for comparison.'])


def validate_oracle(value):
    if not isinstance(value, dict) or json.dumps(value, sort_keys=True, allow_nan=False) != json.dumps(
            frozen_oracle(value.get('fixture_id')), sort_keys=True, allow_nan=False):
        raise ValueError('Independent channel fixture oracle changed')
    return deepcopy(value)


def _authority(pdk_root, case):
    pdk = Path(pdk_root).resolve()
    source = pdk/'libs.tech/klayout/python/sg13g2_pycell_lib'
    deck = pdk/'libs.tech/klayout/tech/lvs/rule_decks'
    common = {'general_connections.lvs': ['connect(metal1_con, metal1_text)',
                                         'connect(metal2_con, metal2_text)'],
              'layers_definitions.lvs': ['metal1_text = labels(8, 25)',
                                         'metal2_text = labels(10, 25)']}
    family = CASES[case]['family']
    if family == 'npn13G2':
        common.update({'custom_bjt_extractor.lvs': ['nx = emitters.count',
            "device.set_parameter('Nx', nx)", "device.set_parameter('m', 1)"],
            'bjt_extraction.lvs': ["CustomBJTExtractor.new('npn13G2', false)"]})
    elif family == 'rfnmos':
        common.update({'rfmos_extraction.lvs': ["extract_devices(mos4('rfnmos')", "'W' => pwell", "'tW' => ptap"],
                       'rfmos_derivations.lvs': ['rfngate_lv = ngate_lv_base.and(rfnmos_mk)']})
    else:
        common.update({'res_extraction.lvs': ["GeneralNTerminalExtractor.new('rhigh', 2)"],
                       'res_derivations.lvs': ['rhigh_sub = rhigh_res.sized(5.nm)']})
    for filename, phrases in common.items():
        text = (deck/filename).read_text(encoding='utf-8')
        if any(phrase not in text for phrase in phrases):
            raise ValueError('Reviewed process authority changed: '+filename)
    if not (source/'ihp'/f'{family}_code.py').is_file():
        raise FileNotFoundError('Exact local PCell generator absent')
    return source, {str(deck/k): v for k,v in common.items()}


def _generate(pdk_root, case):
    """Explicit PCell execution; caller must own the bounded software worker."""
    import pya
    from . import physical_components as components, process_stack, process_terminals
    source, authority = _authority(pdk_root, case)
    r = CASES[case]
    package = components._pdk(source)
    stack = process_stack.manifest(source)
    layout = pya.Layout(); layout.dbu = .005
    if r['family'] == 'rhigh':
        cell, parameters, pins = process_terminals.generate_pcell(layout, source, package,
            'rhigh', 'channel_device_fixture', deepcopy(r['overrides']), stack)
    else:
        if r['family'] == 'rfnmos':
            components.mos_parameter_agreement(source,
                40. if case == 'rfnmos_ng8_w40' else 10., .13, r['count'])
        cell, parameters = components._make_cell(layout, source, package, r['family'],
            'channel_device_fixture', deepcopy(r['overrides']))
        if r['family'] == 'rfnmos':
            # Use the exact production RF-MOS adapter. This PCell repeats
            # identical Metal1.pin polygons; that adapter deduplicates them
            # before checking the unique label-containing physical polygon.
            pins = components._mos_pins(layout, cell)
            for pin in pins:
                process_terminals._contact(layout, cell, pin['polygon_um'], pin['gds_layer'])
        else:
            pins = process_terminals.annotated_device_pins(layout, cell,
                {'C':'Metal1', 'B':'Metal1', 'E':'Metal2'}, stack)
    by_name = {p['terminal']: p for p in pins}
    oracle = frozen_oracle(fixture_id(case))
    anchors = {}
    for role, pin_name in r['pins'].items():
        pin = by_name[pin_name]
        x, y = [round(v/layout.dbu) for v in pin['anchor_um']]
        point = pya.Point(x, y)
        conductor = pya.Region(cell.begin_shapes_rec(layout.layer(pin['gds_layer'], 0)))
        if not any(poly.inside(point) for poly in conductor.each()):
            raise ValueError('Exact PCell pin anchor has no drawing conductor')
        name = oracle['named_terminal_anchors'][role]
        cell.shapes(layout.layer(pin['gds_layer'], 25)).insert(pya.Text(name, pya.Trans(x,y)))
        anchors[role] = dict(pin_name=pin_name, net=name, point_dbu=[x,y],
            drawing_layer=[pin['gds_layer'],0], label_layer=[pin['gds_layer'],25],
            polygon_um=deepcopy(pin['polygon_um']), authority=pin['evidence'])
    tech = json.loads((source/'sg13g2_tech.json').read_text(encoding='utf-8'))['techParams']
    width = Decimal(str(tech['M1_a']))/Decimal(str(layout.dbu))
    if width != width.to_integral_value() or int(width) <= 0:
        raise ValueError('Source Metal1 width is not representable on fixture DBU')
    # Route outside the source's left bbox to avoid crossing unrelated pin buses.
    a, b = [anchors[k] for k in r['bridge']]
    if a['drawing_layer'] != [8,0] or b['drawing_layer'] != [8,0]:
        raise ValueError('Reviewed defect requires two actual Metal1 source pins')
    x = cell.bbox().left - 2*int(width)
    points = [a['point_dbu'], [x,a['point_dbu'][1]], [x,b['point_dbu'][1]], b['point_dbu']]
    bridge = pya.Region(pya.Path([pya.Point(*p) for p in points], int(width)).polygon())
    original_metal = pya.Region(cell.begin_shapes_rec(layout.layer(8,0)))
    if bridge.is_empty() or (bridge-original_metal).is_empty():
        raise ValueError('Empty intended conductor defect')
    metadata = dict(parameters=parameters, anchors=anchors, authority=authority,
                    generator=str(source/'ihp'/f'{r["family"]}_code.py'),
                    bridge=dict(layer=[8,0], points_dbu=points, width_dbu=int(width),
                                roles=r['bridge'][:], width_rule='sg13g2_tech.json:techParams.M1_a'))
    return layout, cell, bridge, metadata


def _reference(oracle):
    return '.SUBCKT channel_device_fixture\n'+'\n'.join(oracle['intended_reference_lines'])+'\n.ENDS channel_device_fixture\n'


def _write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def prepare(pdk_root, destination, *, cases=None):
    import pya
    from .extraction_device_fixtures import _compare_geometry
    selected = list(CASES) if cases is None else list(cases)
    if not selected or len(set(selected)) != len(selected) or any(c not in CASES for c in selected):
        raise ValueError('Unique reviewed channel fixture cases required')
    root = Path(destination).resolve(); root.mkdir(parents=True, exist_ok=False)
    records = []
    for case in selected:
        # Freeze both oracles before generator execution; no result-derived expectations.
        for negative in (False, True):
            folder = root/fixture_id(case, negative); folder.mkdir()
            _write(folder/'oracle.json', frozen_oracle(folder.name))
        layout, cell, bridge, metadata = _generate(pdk_root, case)
        for negative in (False, True):
            folder = root/fixture_id(case, negative)
            if negative:
                cell.shapes(layout.layer(8,0)).insert(bridge)
            layout.write(str(folder/'layout.gds'))
            oracle = frozen_oracle(folder.name)
            (folder/'reference.cdl').write_text(_reference(oracle), encoding='ascii')
            reopened = pya.Layout(); reopened.read(str(folder/'layout.gds'))
            if _compare_geometry(layout, reopened):
                raise ValueError('Reopened PCell geometry differs')
            record = dict(fixture_id=folder.name, fixture_revision=REVISION,
                layout=str(folder/'layout.gds'), reference_netlist=str(folder/'reference.cdl'),
                oracle=str(folder/'oracle.json'), top_cell=oracle['top_cell'], dbu_um=.005,
                required_families=[oracle['family']], pdk_root=str(Path(pdk_root).resolve()),
                source_generation=metadata, expected_defect='terminal_bridge' if negative else None,
                status='PREPARED_NOT_EXECUTED', native_dispatch_allowed=False,
                physical_qualified=False, body_access_ready=False,
                limitations=oracle['limitations'])
            _write(folder/'fixture.json', record); records.append(record)
    _write(root/'fixtures.json', records)
    return records


def validate_prepared(fixture_path):
    """Regenerate exact source PCell in the bounded preparation worker; never extract."""
    import pya
    from .extraction_device_fixtures import _compare_geometry
    path = Path(fixture_path).resolve(); record = yaml_io.read_yaml(path)
    oracle = validate_oracle(yaml_io.read_yaml(path.parent/'oracle.json'))
    if (record.get('fixture_id') != oracle['fixture_id'] or record.get('fixture_revision') != REVISION
            or record.get('top_cell') != oracle['top_cell'] or record.get('dbu_um') != .005
            or record.get('required_families') != [oracle['family']]
            or record.get('status') != 'PREPARED_NOT_EXECUTED'):
        raise ValueError('Channel fixture identity differs')
    for key, name in [('layout','layout.gds'), ('reference_netlist','reference.cdl'), ('oracle','oracle.json')]:
        if Path(record[key]).resolve() != path.parent/name:
            raise ValueError('Channel fixture member path differs')
    if (path.parent/'reference.cdl').read_text(encoding='ascii') != _reference(oracle):
        raise ValueError('Independent intended circuit changed')
    expected, cell, bridge, metadata = _generate(record['pdk_root'], oracle['case'])
    if metadata != record.get('source_generation'):
        raise ValueError('Source PCell parameters, pins or defect recipe changed')
    if oracle['expected_bridge_roles']:
        cell.shapes(expected.layer(8,0)).insert(bridge)
    actual = pya.Layout(); actual.read(str(path.parent/'layout.gds'))
    if _compare_geometry(expected, actual):
        raise ValueError('Exact source/controlled-bridge masks differ')
    return record, oracle


def evaluate_observation(oracle, *, devices, net_names, execution, comparison):
    """Check raw unreduced rows and anchored nets; not an execution provenance gate."""
    expected = validate_oracle(oracle)
    base = dict(physical_qualified=False, extractor_qualified=False, body_access_qualified=False)
    if execution != 'completed':
        return dict(base, assertion='NOT_EVALUATED', issues=['EXECUTION_INCOMPLETE'])
    if not isinstance(devices,list) or not isinstance(net_names,dict):
        raise ValueError('Actual device and named-net inventories required')
    issues = []
    if comparison != 'not_requested': issues.append('COMPARISON_SCOPE_MISMATCH')
    if len(devices) != expected['expected_device_count']: issues.append('DEVICE_INVENTORY_MISMATCH')
    wanted_names = expected['named_terminal_anchors']
    bridge = expected['expected_bridge_roles']
    # A repeated display name is not a physical connection. Each unbridged
    # frozen anchor must identify exactly one native net across all fingers,
    # including disconnected nets not referenced by a recognized device.
    for role,name in wanted_names.items():
        if bridge and role in bridge:
            continue
        matches=[net for net,names in net_names.items()
                 if net and isinstance(names,list) and name in names]
        if len(matches)!=1:
            issues.append('GLOBAL_ANCHOR_NET_NOT_UNIQUE:'+role)
    for device in devices:
        if device.get('family') != expected['family']: issues.append('DEVICE_FAMILY_MISMATCH')
        terms = device.get('terminals', {})
        if set(terms) != set(expected['terminal_order']):
            issues.append('TERMINAL_INVENTORY_MISMATCH'); continue
        for key, wanted in expected['expected_parameters_native'].items():
            try:
                raw = device['parameters'][key]
                if isinstance(raw,bool) or not isinstance(raw,(int,float,str)): raise ValueError()
                actual = Decimal(str(raw)); target = Decimal(wanted)
                if not actual.is_finite() or abs(actual-target) > abs(target)*Decimal('1e-12'):
                    issues.append('PARAMETER_MISMATCH:'+key)
            except (KeyError, ValueError, ArithmeticError): issues.append('PARAMETER_INVALID:'+key)
        if bridge and (not terms[bridge[0]] or terms[bridge[0]] != terms[bridge[1]]):
            issues.append('EXPECTED_CONDUCTOR_BRIDGE_NOT_OBSERVED')
        interchangeable = {role: group for group in expected['interchangeable_roles'] for role in group}
        for role, name in wanted_names.items():
            net = terms[role]
            names = net_names.get(net, [])
            if bridge and role in bridge:
                # A raw net can have a combined engine-dependent name after a
                # short. Fixed native terminal identities and equality above
                # establish this defect; do not parse or invent name aliases.
                continue
            # Alias sets expose a real short without relying on backend combined-name syntax.
            allowed = {wanted_names[r] for r in interchangeable.get(role,[role])}
            if not net or not isinstance(names,list) or not allowed.intersection(names):
                issues.append('TERMINAL_ANCHOR_MISMATCH:'+role)
        hard = [terms[k] for k in wanted_names]
        if not bridge and len(set(hard)) != len(hard): issues.append('UNINTENDED_TERMINAL_MERGE')
        if expected['body_anchor_present'] and not terms[expected['body_terminal']]:
            issues.append('BODY_ANCHOR_DISCONNECTED')
    return dict(base, assertion='FAIL' if issues else 'PASS', issues=sorted(set(issues)),
                scope='unreduced channel-sized primitive/finger parameters and named terminal partition')


def evaluate_imported_result(oracle, result, *, request):
    from metaclaw_core.rfdesign import extraction_evidence
    from .extraction_fixtures import validate_observation_schema
    expected = validate_oracle(oracle)
    validate_observation_schema(result, request)
    for field in extraction_evidence.BINDING_FIELDS:
        if json.dumps(result.get(field),sort_keys=True) != json.dumps(request.get(field),sort_keys=True):
            raise ValueError('Imported fixture binding differs: '+field)
    identity = expected['fixture_id']
    representation=request.get('layout_representation')
    grid_applicable=request['dbu_um']==.005 and representation is None
    if representation is not None:
        # Exact physical expectations remain the original independently frozen
        # 5nm PCell specimen. The production request verifies the retained source
        # against its lossless 1nm analysis view before native execution/import.
        grid_applicable=(request['dbu_um']==.001
            and representation.get('schema')=='metahz.rfic-extraction-grid-view/1'
            and representation.get('source_dbu_um')==.005
            and representation.get('target_dbu_um')==.001
            and type(representation.get('integer_scale')) is int
            and representation.get('integer_scale')==5
            and representation.get('original_geometry_modified') is False)
    if (request['component_id'] != identity or request['geometry_artifact_id'] != identity
            or request['source_binding']['design_id'] != identity
            or request['source_binding']['design_revision_id'] != REVISION
            or request['source_binding']['architecture'] != 'process_fixture'
            or request['context'] != {'mode':'process_fixture','parent_obligations':[]}
            or request['required_families'] != [expected['family']] or not grid_applicable
            or request['top_cell'] != expected['top_cell']):
        raise ValueError('Imported observation is outside exact channel fixture')
    if result.get('reduction_map') != [] or result.get('process_rules') != {'status':'not_requested'}:
        raise ValueError('Raw unreduced recognition-only fixture required')
    devices=[]
    for device in result['devices']:
        params={}
        for p in device['parameters']:
            name=p['name']
            if name in params: raise ValueError('Duplicate raw parameter')
            if name in expected['parameter_units'] and p['unit'] != expected['parameter_units'][name]:
                raise ValueError('Raw parameter unit mismatch')
            params[name]=p['value']
        terms={t['role']:t['net_id'] for t in device['terminals']}
        if len(terms)!=len(device['terminals']):raise ValueError('Duplicate raw terminal')
        devices.append(dict(family=device['family'],parameters=params,terminals=terms))
    names={n['id']: ([n['name']] if n.get('name') else []) for n in result['nets']}
    if len(names)!=len(result['nets']):raise ValueError('Duplicate native net identity')
    for n in result['nets']:
        names[n['id']].extend(n.get('aliases',[]))
    verdict=evaluate_observation(expected,devices=devices,net_names=names,
        execution=result['execution']['status'],comparison=result['comparison']['status'])
    unexpected=[]; retained=[]
    for d in result.get('diagnostics',[]):
        if d.get('code') in ('REGION_LOCATORS_UNAVAILABLE','NATIVE_DOMAIN_IDENTITY_UNAVAILABLE'):
            retained.append(d['code']);continue
        if (d.get('code')=='UNCONNECTED_RECOGNIZED_TERMINAL' and not expected['body_anchor_present']
                and d.get('role')==expected['body_terminal']
                and set(d)=={'code','device_id','role'}):
            found=[dev for dev in result['devices'] if dev['id']==d['device_id'] and dev['family']==expected['family']]
            if len(found)==1 and any(t['role']==expected['body_terminal'] and t['net_id'] is None
                                    for t in found[0]['terminals']):continue
        unexpected.append(d.get('code','UNCLASSIFIED_DIAGNOSTIC'))
    if unexpected:
        verdict.update(assertion='FAIL',issues=sorted(set(verdict['issues']+unexpected)))
    verdict['retained_scope_limitations']=sorted(set(retained))
    return verdict


def main(argv=None):
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pdk-root',required=True);parser.add_argument('--out',required=True)
    parser.add_argument('--case',action='append',choices=sorted(CASES))
    args=parser.parse_args(argv)
    prepare(args.pdk_root,args.out,cases=args.case)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
