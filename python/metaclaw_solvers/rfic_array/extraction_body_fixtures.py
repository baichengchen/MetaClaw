"""Actual channel RF-MOS tap/contact witnesses and contact-deletion controls.

These use the same admitted PCell and reviewed finger counts as channel00.
Only contact masks are removed in the negative; names and intended circuit
stay identical. No fixture result qualifies the full substrate RF network.
"""
from copy import deepcopy
from pathlib import Path
import json

from metaclaw_core import yaml_io
from . import extraction_channel_fixtures as base
from . import physical_components

REVISION='ihp-channel-body-contact-fixtures-20261004-v1'
CASES=('rfnmos_ng8_w40','rfnmos_ng2_w10')


def oracle(case, *, negative=False):
    if case not in CASES or type(negative) is not bool:
        raise ValueError('Reviewed channel MOS case and explicit negative flag required')
    expected=base.frozen_oracle(base.fixture_id(case))
    return {'schema':'metahz.rfic-body-contact-oracle/1','revision':REVISION,
        'fixture_id':'ihp_body_'+case+('_missing_contacts_v1' if negative else '_positive_v1'),
        'case':case,'negative':negative,'base_device_oracle':expected,
        'expected_mos_body_to_guard_net_relation':'distinct' if negative else 'same',
        'contact_mutation':'delete_all_and_only_guard_contact_cuts' if negative else None,
        'reference_unchanged':True,'body_access_qualified':False,'physical_qualified':False,
        'scope':'Local source guard contact continuity only; no parent return, isolation or RF substrate impedance claim'}


def validate_oracle(value):
    expected=oracle(value.get('case'),negative=value.get('negative'))
    if value!=expected:raise ValueError('Independent body/contact oracle changed')
    return expected


def _regions(layout,cell):
    from .extraction_fixtures import _region_snapshot
    return _region_snapshot(layout,cell)


def _contact_selection(layout,cell,metadata):
    """Use the exact guard conductor, not a bounding box or a net label."""
    import pya
    from .extraction_database import source_polygon_dbu
    from .extraction_regions import _polygon_region
    body=metadata['anchors']['B']
    pin=_polygon_region([source_polygon_dbu(body['polygon_um'],[],
        source_dbu_um=layout.dbu,native_dbu_um=layout.dbu)])
    metal=pya.Region(cell.begin_shapes_rec(layout.layer(8,0))).merged()
    guard=metal.interacting(pin)
    if guard.count()!=1 or (pin-guard).area()!=0:
        raise ValueError('One exact guard conductor must cover the source TIE pin')
    for role in ('D','G','S'):
        other=metadata['anchors'][role]
        region=_polygon_region([source_polygon_dbu(other['polygon_um'],[],
            source_dbu_um=layout.dbu,native_dbu_um=layout.dbu)])
        if not (region&guard).is_empty():raise ValueError('Guard joins a signal electrode')
    contacts=pya.Region(cell.begin_shapes_rec(layout.layer(6,0))).merged()
    selected=contacts.interacting(guard)
    if selected.is_empty() or not (selected-guard).is_empty():
        raise ValueError('Exact whole guard contact cuts unavailable')
    # Retain semiconductor recognition/implant masks. This control changes
    # only actual cuts joining the source guard to its p+ tap.
    active=pya.Region(cell.begin_shapes_rec(layout.layer(1,0)))
    psd=pya.Region(cell.begin_shapes_rec(layout.layer(14,0)))
    if not (selected-(active&psd)).is_empty():
        raise ValueError('Selected contacts are not wholly inside source p+ active tap')
    def polygons(region):
        return [{'outer_dbu':[[p.x,p.y] for p in poly.each_point_hull()],
            'holes_dbu':[[[p.x,p.y] for p in poly.each_point_hole(i)] for i in range(poly.holes())]}
            for poly in region.each()]
    return selected,{'drawing_layer':[6,0],'selected_contact_count':selected.count(),
        'selected_contacts':polygons(selected),'guard_metal':polygons(guard),
        'source_pin':deepcopy(body),'selection':'exact guard component and full cut containment',
        'body_access_verified':False}


def _generate(pdk_root,case,negative):
    import pya
    from . import extraction_parallel_fixtures
    layout,cell,unused_bridge,metadata=base._generate(pdk_root,case)
    source=Path(pdk_root)/'libs.tech/klayout/python/sg13g2_pycell_lib'
    contract=physical_components.common_body_contract(source)
    access=extraction_parallel_fixtures._apply(layout,cell,metadata,case,False,pdk_root)
    declarations=(Path(pdk_root)/'libs.tech/klayout/tech/lvs/rule_decks/layers_definitions.lvs').read_text()
    for statement in ('activ_drw = get_polygons(1, 0)','cont_drw = get_polygons(6, 0)',
                      'metal1_drw = get_polygons(8, 0)','psd_drw  = get_polygons(14, 0)'):
        if statement not in declarations:raise ValueError('Local contact/tap layer mapping changed')
    selected,selection=_contact_selection(layout,cell,metadata)
    before=_regions(layout,cell)
    if negative:
        # Source PCell must be flat before changing its cuts: no accidental
        # editing of a shared child or clipping a hierarchical shape.
        if any(True for _ in cell.each_inst()):raise ValueError('Reviewed source PCell is not flat')
        li=layout.layer(6,0);cell.shapes(li).clear();cell.shapes(li).insert(before[(6,0)]-selected)
    after=_regions(layout,cell)
    if set(after)!=set(before):raise ValueError('Contact deletion changed source layer inventory')
    for key in before:
        delta=before[key]^after[key]
        wanted=selected if negative and key==(6,0) else pya.Region()
        if not (delta^wanted).is_empty():raise ValueError('Mutation changed unrelated source masks')
    return layout,cell,{'source_generation':metadata,'parallel_access':access,
        'contact_selection':selection,'body_contract':contract}


def prepare(pdk_root,destination,*,cases=CASES):
    """Explicit root-worker operation; generates PCells, never launches native."""
    selected=list(cases)
    if not selected or len(selected)!=len(set(selected)) or not set(selected)<=set(CASES):
        raise ValueError('Unique reviewed body fixture cases required')
    root=Path(destination).resolve();root.mkdir(parents=True,exist_ok=False)
    records=[]
    for case in selected:
        for negative in (False,True):
            expected=oracle(case,negative=negative)
            folder=root/expected['fixture_id'];folder.mkdir()
            # Oracle frozen on disk before any PCell or observation exists.
            base._write(folder/'oracle.json',expected)
            layout,cell,metadata=_generate(pdk_root,case,negative)
            layout.write(str(folder/'layout.gds'))
            (folder/'reference.cdl').write_text(base._reference(expected['base_device_oracle']),encoding='ascii')
            record={'fixture_id':expected['fixture_id'],'fixture_revision':REVISION,
                'top_cell':cell.name,'dbu_um':layout.dbu,'required_families':['rfnmos'],
                'pdk_root':str(Path(pdk_root).resolve()),'metadata':metadata,
                'status':'PREPARED_NOT_EXECUTED','physical_qualified':False}
            base._write(folder/'fixture.json',record);records.append(str(folder/'fixture.json'))
    base._write(root/'fixtures.json',records)
    return records


def prepare_native(fixture_path,*,profile,destination):
    """Validate regenerated masks and stage a native request, without dispatch."""
    import pya
    from .extraction_device_fixtures import _compare_geometry
    from . import extraction_request,extraction_backend
    path=Path(fixture_path).resolve();record=yaml_io.read_yaml(path)
    expected=validate_oracle(yaml_io.read_yaml(path.parent/'oracle.json'))
    if record['fixture_id']!=expected['fixture_id'] or record['fixture_revision']!=REVISION:
        raise ValueError('Body fixture identity differs')
    layout,cell,metadata=_generate(record['pdk_root'],expected['case'],expected['negative'])
    actual=pya.Layout();actual.read(str(path.parent/'layout.gds'))
    if metadata!=record['metadata'] or _compare_geometry(layout,actual):
        raise ValueError('Body fixture differs from exact source and controlled cut deletion')
    if (path.parent/'reference.cdl').read_text()!=base._reference(expected['base_device_oracle']):
        raise ValueError('Body fixture independent reference changed')
    identity=expected['fixture_id']
    request=extraction_request.prepare('layout.gds','reference.cdl',input_root=path.parent,
        top_cell=cell.name,profile=profile,destination=destination,
        source_binding={'project_id':'ihp_extractor_qualification','design_id':identity,
            'design_revision_id':REVISION,'architecture':'process_fixture'},
        geometry_artifact_id=identity,component_id=identity,required_families=['rfnmos'],
        context={'mode':'process_fixture','parent_obligations':[]})
    return extraction_backend.prepare(request,destination,profile=profile)


def evaluate_observation(expected,*,devices,net_names,execution,comparison):
    """Independent local continuity assertion, never a global body-access pass."""
    expected=validate_oracle(expected)
    base_result=base.evaluate_observation(expected['base_device_oracle'],devices=devices,
        net_names=net_names,execution=execution,comparison=comparison)
    if execution!='completed':return base_result
    # Signal/finger dimensions remain subject to the independent original
    # oracle. For the negative only BODY anchor association must differ.
    body_name=expected['base_device_oracle']['named_terminal_anchors']['B']
    guard_ids={key for key,value in net_names.items() if isinstance(value,list) and body_name in value}
    bodies=[d.get('terminals',{}).get('B') for d in devices]
    relation=(len(guard_ids)==1 and bool(bodies) and all(b in guard_ids for b in bodies))
    distinct=(len(guard_ids)==1 and bool(bodies) and all(b is not None and b not in guard_ids for b in bodies))
    expected_issues={'TERMINAL_ANCHOR_MISMATCH:B'} if expected['negative'] else set()
    valid=(set(base_result['issues'])==expected_issues and (distinct if expected['negative'] else relation))
    return {'fixture_id':expected['fixture_id'],'device_oracle':base_result,
        'guard_net_ids':sorted(guard_ids),'body_net_ids':bodies,
        'local_contact_relation_matches':distinct if expected['negative'] else relation,
        'assertion':'PASS' if valid else 'FAIL',
        'body_access_qualified':False,'physical_qualified':False,
        'scope':expected['scope']}


def evaluate_imported_result(expected,result,*,request):
    """Bind the independent contact oracle to actual imported native evidence."""
    from metaclaw_core.rfdesign import extraction_evidence
    from .extraction_fixtures import validate_observation_schema
    expected=validate_oracle(expected);validate_observation_schema(result,request)
    for key in extraction_evidence.BINDING_FIELDS:
        if json.dumps(result.get(key),sort_keys=True)!=json.dumps(request.get(key),sort_keys=True):
            raise ValueError('Body fixture native binding differs: '+key)
    identity=expected['fixture_id'];base_expected=expected['base_device_oracle']
    representation=request.get('layout_representation')
    grid=(request['dbu_um']==.005 and representation is None) or (
        request['dbu_um']==.001 and isinstance(representation,dict)
        and representation.get('schema')=='metahz.rfic-extraction-grid-view/1'
        and representation.get('source_dbu_um')==.005 and representation.get('target_dbu_um')==.001
        and type(representation.get('integer_scale')) is int and representation['integer_scale']==5
        and representation.get('original_geometry_modified') is False)
    if (request['component_id']!=identity or request['geometry_artifact_id']!=identity
            or request['source_binding']!={'project_id':'ihp_extractor_qualification','design_id':identity,
                'design_revision_id':REVISION,'architecture':'process_fixture'}
            or request['top_cell']!=base_expected['top_cell'] or not grid
            or request['context']!={'mode':'process_fixture','parent_obligations':[]}
            or request['required_families']!=['rfnmos']):
        raise ValueError('Native result is outside exact body contact fixture')
    if result.get('reduction_map')!=[] or result.get('process_rules')!={'status':'not_requested'}:
        raise ValueError('Unreduced recognition-only native result required')
    devices=[]
    for device in result['devices']:
        parameters={};terminals={}
        for row in device['parameters']:
            if row['name'] in parameters:raise ValueError('Duplicate native parameter')
            if row['name'] in base_expected['parameter_units'] and row['unit']!=base_expected['parameter_units'][row['name']]:
                raise ValueError('Native parameter unit differs')
            parameters[row['name']]=row['value']
        for row in device['terminals']:
            if row['role'] in terminals:raise ValueError('Duplicate native terminal')
            terminals[row['role']]=row['net_id']
        devices.append({'family':device['family'],'parameters':parameters,'terminals':terminals})
    names={}
    for net in result['nets']:
        if net['id'] in names:raise ValueError('Duplicate native net identity')
        names[net['id']]=([net['name']] if net.get('name') else [])+net.get('aliases',[])
    verdict=evaluate_observation(expected,devices=devices,net_names=names,
        execution=result['execution']['status'],comparison=result['comparison']['status'])
    allowed={'REGION_LOCATORS_UNAVAILABLE','NATIVE_DOMAIN_IDENTITY_UNAVAILABLE'}
    bad=[row.get('code','UNCLASSIFIED') for row in result.get('diagnostics',[]) if row.get('code') not in allowed]
    if bad:verdict.update(assertion='FAIL',unexpected_diagnostics=bad)
    verdict['retained_scope_limitations']=sorted({row['code'] for row in result.get('diagnostics',[]) if row.get('code') in allowed})
    return verdict


FINITE_GUARD_SCOPE='source-guard-full-contact-support/2'


def observe_finite_guard(native,*,database_id,top_cell,dbu_um,source_bindings,
                         rule_locators=(),families=None):
    """Read supplied saved database geometry for a NEW finite-guard report.

    The caller owns source/profile/stopped-execution/raw/saved admission and
    input lifetime. This is a read-only supplied-object boundary, not native
    authentication. Legacy readers/reports do not call this opt-in API.
    """
    from collections import Counter
    from . import extraction_database as ed
    from .extraction_queries import _read
    saved=ed.inventory(native,database_id=database_id,top_cell=top_cell,
        dbu_um=dbu_um,source_bindings=source_bindings,rule_locators=rule_locators,
        families=families)
    refs={}
    for ci,circuit in enumerate(_read(_read(native,'netlist'),'each_circuit')):
        for net in _read(circuit,'each_net'):
            nid=f'saved.c{ci}.n{_read(net,"cluster_id")}'
            if nid in refs:raise ValueError('Duplicate saved guard query net')
            refs[nid]=net
    if set(refs)!={r['id'] for r in saved['nets']}:
        raise ValueError('Saved guard query net inventory changed')
    names=Counter(r['name'] for r in saved['layers'])
    layers={r['name']:r for r in saved['layers'] if names[r['name']]==1}
    # New query data has its own existing aggregate bound; no unbounded per-net
    # polygon allowance and no implicit success for unsupported/empty queries.
    budget=[ed.MAX_POLYGONS,ed.MAX_VERTICES];rows=[]
    for nid,net in refs.items():
        for symbol in ('metal1_con','cont_drw'):
            binding=source_bindings.get(symbol)
            row={'net_id':nid,'native_layer_symbol':symbol,'database_id':database_id,
                'dbu_um':dbu_um,'coordinate_frame':'NATIVE_NET_CIRCUIT_LOCAL',
                'polygons':[],'source_binding':deepcopy(binding)}
            if binding is None:row['query_status']='SOURCE_BINDING_UNAVAILABLE'
            elif names[symbol]!=1:row['query_status']='SEMANTIC_LAYER_NOT_PERSISTED'
            elif (binding.get('original_gds') is not None
                    and binding['original_gds']!=layers[symbol].get('original_gds')):
                row['query_status']='SAVED_LAYER_SOURCE_MISMATCH'
            elif not hasattr(native,'polygons_by_name') or not hasattr(native,'shapes_of_net'):
                row['query_status']='UNSUPPORTED_API'
            else:
                try:
                    layer=_read(native,'polygons_by_name',symbol)
                    if layer is None:row['query_status']='LAYER_NOT_PERSISTED'
                    else:
                        region=_read(native,'shapes_of_net',net,layer,False)
                        if region is None:raise ValueError('No native Region returned')
                        row['polygons']=ed._region_polygons(region,budget)
                        row['query_status']='OBSERVED' if row['polygons'] else 'EMPTY_NATIVE_QUERY'
                except OverflowError:raise
                except Exception as error:
                    row.update(query_status='QUERY_ERROR',polygons=[],
                        error={'type':type(error).__name__,'message':str(error)})
            rows.append(row)
    return {'scope_version':FINITE_GUARD_SCOPE,'saved_inventory':saved,
        'native_regions':rows,'native_domain_id':None,'body_access_qualified':False,
        'physical_qualified':False,'rf_qualified':False,'physical_open_inferred':False}


def evaluate_finite_observation(expected,*,selection,source_dbu_um,observation,execution,comparison):
    """Whole source guard/cuts versus supplied saved geometry, never RF access.

    Selection must come from the exact source-regenerated fixture metadata.
    This API does not admit a fixture or authenticate files; a new caller must
    retain the original prepare_native/import/replay/currentness boundaries.
    The historical label-based evaluator remains byte/semantically unchanged.
    """
    from . import extraction_database as ed
    from .extraction_regions import _polygon_region
    from .physical_rf_access import full_polygon_support
    expected=validate_oracle(expected)
    if execution!='completed' or comparison!='not_requested':
        raise ValueError('Completed recognition-only observation required')
    if (observation.get('scope_version')!=FINITE_GUARD_SCOPE
            or observation.get('native_domain_id') is not None
            or any(observation.get(k) is not False for k in ('body_access_qualified',
                'physical_qualified','rf_qualified','physical_open_inferred'))):
        raise ValueError('Explicit unqualified finite guard observation scope required')
    saved=observation['saved_inventory'];dbu=saved['dbu_um']
    if source_dbu_um!=.005 or dbu not in (.005,.001):
        raise ValueError('Original 5nm source and reviewed native grid required')
    if (selection.get('drawing_layer')!=[6,0]
            or selection.get('selection')!='exact guard component and full cut containment'
            or selection.get('body_access_verified') is not False
            or type(selection.get('selected_contact_count')) is not int
            or selection['selected_contact_count']<=0
            or selection['selected_contact_count']!=len(selection['selected_contacts'])
            or len(selection['guard_metal'])!=1):
        raise ValueError('Exact original full guard/contact selection required')
    def convert(p):
        # Integer source DBU -> exact decimal micrometres -> native DBU.
        from decimal import Decimal
        for ring in [p['outer_dbu'],*p['holes_dbu']]:ed._ring(ring)
        def um(ring):return [[float(Decimal(v)*Decimal(str(source_dbu_um))) for v in xy] for xy in ring]
        return ed.source_polygon_dbu(um(p['outer_dbu']),[um(h) for h in p['holes_dbu']],
            source_dbu_um=source_dbu_um,native_dbu_um=dbu)
    guard=convert(selection['guard_metal'][0]);cuts=[convert(p) for p in selection['selected_contacts']]
    guard_region=_polygon_region([guard]);cut_region=_polygon_region(cuts)
    pin=ed.source_polygon_dbu(selection['source_pin']['polygon_um'],[],
        source_dbu_um=source_dbu_um,native_dbu_um=dbu)
    if (guard_region.is_empty() or cut_region.is_empty()
            or not (_polygon_region([pin])-guard_region).is_empty()
            or not (cut_region-guard_region).is_empty()
            or cut_region.count()!=len(cuts)):
        raise ValueError('Whole source pin and distinct full cuts must lie in exact guard')
    nets={r['id']:r for r in saved['nets']}
    if len(nets)!=len(saved['nets']) or len(nets)>ed.MAX_NETS:raise ValueError('Duplicate or unbounded saved net')
    rows=observation['native_regions'];keys=set()
    if len(rows)>2*ed.MAX_NETS:raise ValueError('Bounded all-net guard queries required')
    for row in rows:
        key=(row.get('net_id'),row.get('native_layer_symbol'))
        if (key in keys or key[0] not in nets or key[1] not in ('metal1_con','cont_drw')
                or row.get('database_id')!=saved['database_id'] or row.get('dbu_um')!=dbu
                or row.get('coordinate_frame')!='NATIVE_NET_CIRCUIT_LOCAL'):
            raise ValueError('Exact unique saved-net/semantic-layer queries required')
        keys.add(key)
    if keys!={(n,s) for n in nets for s in ('metal1_con','cont_drw')}:
        raise ValueError('Complete all-net finite guard query coverage required')
    devices=[]
    for d in saved['devices']:
        params={p['name']:p['value'] for p in d['parameters']}
        terminals={t['role']:t['net_id'] for t in d['terminals']}
        if len(params)!=len(d['parameters']) or len(terminals)!=len(d['terminals']):
            raise ValueError('Duplicate saved parameter/terminal')
        for p in d['parameters']:
            if p['name'] in expected['base_device_oracle']['parameter_units'] and p['unit']!=expected['base_device_oracle']['parameter_units'][p['name']]:
                raise ValueError('Saved native parameter unit differs')
        devices.append({'family':d['family'],'parameters':params,'terminals':terminals})
    legacy=evaluate_observation(expected,devices=devices,
        net_names={n:([r['name']] if r.get('name') else []) for n,r in nets.items()},
        execution='completed',comparison='not_requested')
    result={'scope_version':FINITE_GUARD_SCOPE,'fixture_id':expected['fixture_id'],
        'device_and_label_assertion':legacy,'assertion':'NOT_ESTABLISHED',
        'full_guard_support':None,'full_contact_support':[],
        'selected_cut_geometry_absent':None,'finite_contact_relation_matches':False,
        'native_domain_id':None,'body_access_qualified':False,'physical_qualified':False,
        'rf_qualified':False,'physical_open_inferred':False,
        'scope':'Complete local source guard/cut geometry only; no external return, domain, legal enclosure or RF substrate claim'}
    # Empty native query is observed emptiness. Missing/error queries are not.
    if any(r.get('query_status') not in ('OBSERVED','EMPTY_NATIVE_QUERY') for r in rows):
        result['reason']='NATIVE_QUERY_UNAVAILABLE';return result
    if any((r['query_status']=='EMPTY_NATIVE_QUERY')!= (not r['polygons'])
            or not isinstance(r.get('source_binding'),dict)
            or r['source_binding'].get('symbol')!=r['native_layer_symbol'] for r in rows):
        raise ValueError('Observed native geometry/source binding contradiction')
    polygons=vertices=0
    for row in rows:
        polygons+=len(row['polygons'])
        vertices+=sum(len(p['outer_dbu'])+sum(map(len,p['holes_dbu'])) for p in row['polygons'])
        if polygons>ed.MAX_POLYGONS or vertices>ed.MAX_VERTICES:
            raise ValueError('Aggregate finite guard geometry limit exceeded')
        if row['polygons']:_polygon_region(row['polygons'])
    support=full_polygon_support(guard,rows,symbol='metal1_con')
    contacts=[full_polygon_support(c,rows,symbol='cont_drw') for c in cuts]
    import pya
    observed_cuts=[p for r in rows if r['native_layer_symbol']=='cont_drw' for p in r['polygons']]
    all_cuts=_polygon_region(observed_cuts) if observed_cuts else pya.Region()
    absent=(cut_region&all_cuts).is_empty()
    guard_nets=support['net_ids'];bodies=legacy['body_net_ids']
    def exclusive(polygon,symbol,nids):
        query=_polygon_region([polygon])
        return len(nids)==1 and not any(r['net_id'] not in nids and r['polygons']
                and not (query&_polygon_region(r['polygons'])).is_empty()
                for r in rows if r['native_layer_symbol']==symbol)
    if expected['negative']:
        match=(len(guard_nets)==1 and absent and all(n is not None and n not in guard_nets for n in bodies))
    else:
        match=(len(guard_nets)==1 and all(n in guard_nets for n in bodies)
            and all(c['net_ids']==guard_nets for c in contacts))
    match=match and exclusive(guard,'metal1_con',guard_nets)
    if not expected['negative']:
        match=match and all(exclusive(c,'cont_drw',guard_nets) for c in cuts)
    valid=legacy['assertion']=='PASS' and match
    result.update(full_guard_support=support,full_contact_support=contacts,
        selected_cut_geometry_absent=absent,finite_contact_relation_matches=bool(valid),
        assertion='PASS' if valid else 'FAIL')
    return result


FINITE_GUARD_READER='source-owned-body-guard-readback/2'


def _finite_receipt(receipt,request,plan,root):
    """Exact historical process-fixture stopped receipt, not channel admission."""
    from . import extraction_database as ed
    tree=receipt.get('process_tree',{});charge=receipt.get('ledger_receipt',{})
    resources=charge.get('resources',{})
    if (any(receipt.get(k)!=request[k] for k in (*ed.IDENTITY,'source_binding'))
            or receipt.get('producer')!='klayout_official_ihp'
            or receipt.get('status')!='COLLECTED' or type(receipt.get('exit_code')) is not int
            or receipt['exit_code']!=0 or receipt.get('process_release')!='owned context closed'
            or receipt.get('command')!=plan['command'] or not plan['command']
            or charge.get('family')!='static_device_extraction' or charge.get('status')!='process_completed'
            or charge.get('worker_completion_status')!='stopped'
            or resources.get('subject')!='process_fixture'
            or resources.get('operation')!='static_device_extraction'
            or resources.get('job_dir')!=str(root) or resources.get('command')!=plan['command']
            or receipt.get('memory',{}).get('scope')!='windows_job_committed_memory_including_descendants'
            or tree.get('scope')!='windows_job_including_descendants'
            or any(type(tree.get(k)) is not int or tree[k]!=0
                for k in ('active_processes','terminated_by_limit','root_exit_code'))):
        raise ValueError('Exact stopped owned body-fixture execution required')


def _finite_saved_stage(expected,raw,saved,*,mapping_text,globals_text):
    """Local explicit RF-MOS saved-stage view; raw/saved records stay unchanged.

    Reuses the complete database graph oracle, not native ID spelling. This is
    narrower than alias equivalence: exact device names, all six original
    parameters/units and every named/unreferenced net partition must survive.
    Strict terminal-support replay is reported separately and never promoted.
    """
    import math
    from . import extraction_database as ed
    expected=validate_oracle(expected)
    required=("migrated = circuit.create_device(target_class, device.name)",
        '%w[D G S B].each do |term_name|','migrated.connect_terminal(target_term_id, net) unless net.nil?',
        '%w[L W AS AD PS PD].each do |param_name|',
        'migrated.set_parameter(param_name, device.parameter(source_param_id))',
        "migrated.set_parameter('rfmode', 1)","apply_rfmos_model_mapping.call(netlist, 'layout_netlist')")
    if any(token not in mapping_text for token in required) or "'rfnmos' => 'sg13_lv_nmos'," not in globals_text:
        raise ValueError('Captured official RF-MOS migration authority changed')
    if raw['top_cell']!=saved['top_cell'] or raw['dbu_um']!=saved['dbu_um']:
        raise ValueError('Raw/saved body fixture frame changed')
    def keyed(value):
        ed._graph(value)
        return {(d['raw_locator']['circuit_name'],d['name']):d for d in value['devices']}
    a=keyed(raw);b=keyed(saved)
    if set(a)!=set(b) or len(a)!=expected['base_device_oracle']['expected_device_count']:
        raise ValueError('Exact source finger identities/count required')
    units={'L':'um','W':'um','AS':'um^2','AD':'um^2','PS':'um','PD':'um'}
    projected=deepcopy(saved);views=keyed(projected)
    for key in sorted(a):
        before=a[key];after=b[key]
        if before['family']!='rfnmos' or after['family']!='sg13_lv_nmos':
            raise ValueError('Only explicit original RF-MOS saved migration admitted')
        pa={p['name']:p for p in before['parameters']};pb={p['name']:p for p in after['parameters']}
        if (len(pa)!=len(before['parameters']) or len(pb)!=len(after['parameters'])
                or set(pa)!=set(units) or set(pb)!=set(units)|{'rfmode'}):
            raise ValueError('Complete original RF-MOS parameters required')
        mode=pb['rfmode']
        if type(mode['value']) not in (int,float) or mode['value']!=1 or mode['unit']!='unknown':
            raise ValueError('Exact observed saved RF mode 1 required')
        for name,unit in units.items():
            x,y=pa[name],pb[name]
            if (x['unit']!=unit or y['unit']!=unit or type(x['value']) not in (int,float)
                    or type(y['value']) not in (int,float) or not math.isfinite(x['value'])
                    or not math.isfinite(y['value']) or x['value']<0 or x['value']!=y['value']):
                raise ValueError('Original RF-MOS geometry parameter or unit changed')
        views[key]['family']='rfnmos'
        views[key]['parameters']=[deepcopy(p) for p in after['parameters'] if p['name']!='rfmode']
    before_graph=ed._graph(raw);after_graph=ed._graph(projected)
    if before_graph[:3]!=after_graph[:3]:
        raise ValueError('Complete RF-MOS named-net/terminal partition changed')
    return projected,{'policy':'source-guard-rfmos-saved-stage/1',
        'status':'EXACT_ORIGINAL_PARAMETERS_AND_PARTITION',
        'raw_family':'rfnmos','saved_family':'sg13_lv_nmos','saved_rfmode':1,
        'strict_replay_promoted':False,'raw_modified':False,'saved_modified':False,
        'terminal_support_equivalence_established':False,'native_domain_id':None,
        'body_access_qualified':False,'physical_qualified':False,'rf_qualified':False}


def _finite_fixture_source(record,expected,folder,*,reference,layout_bytes):
    import pya
    from .extraction_device_fixtures import _compare_geometry
    if (record.get('fixture_id')!=expected['fixture_id'] or record.get('fixture_revision')!=REVISION
            or record.get('top_cell')!=expected['base_device_oracle']['top_cell']
            or record.get('dbu_um')!=.005 or record.get('required_families')!=['rfnmos']
            or record.get('status')!='PREPARED_NOT_EXECUTED' or record.get('physical_qualified') is not False):
        raise ValueError('Exact original body fixture record required')
    generated,cell,metadata=_generate(record['pdk_root'],expected['case'],expected['negative'])
    if type(layout_bytes) is not bytes:raise ValueError('Captured original GDS bytes required')
    actual=pya.Layout();actual.read_bytes(layout_bytes)
    if metadata!=record['metadata'] or _compare_geometry(generated,actual):
        raise ValueError('Original body fixture masks/pins/selection changed')
    if reference.decode('ascii').replace('\r\n','\n')!=base._reference(expected['base_device_oracle']):
        raise ValueError('Original independent body fixture intent changed')
    return metadata['contact_selection']


def _finite_import_refs(collected,request):
    refs=[{'path':r['path'],'role':'native_raw_output',
        'media_type':'application/json' if r['path'].endswith('.json') else 'application/octet-stream'}
        for r in collected['raw_artifacts']]
    refs += [{'path':'execution.yaml','role':'execution_receipt','media_type':'application/yaml'},
        {'path':'inputs/layout.gds','role':'input_layout','media_type':'application/octet-stream'},
        {'path':'inputs/intended.cir','role':'independent_intent','media_type':'text/plain'}]
    if request.get('layout_representation'):
        refs.append({'path':request['inputs']['layout']['original_path'],
            'role':'original_input_layout','media_type':'application/octet-stream'})
    return refs


def _finite_guard_read_current(root,folder,witness,check):
    import pya
    from . import extraction_database as ed,extraction_backend,extraction_results,extraction_request
    from metaclaw_core.rfdesign import extraction_evidence
    check();record=witness.read(folder/'fixture.json');expected=validate_oracle(witness.read(folder/'oracle.json'))
    selection=_finite_fixture_source(record,expected,folder,reference=witness.files[folder/'reference.cdl'],
        layout_bytes=witness.files[folder/'layout.gds'])
    request=witness.read(root/'request.yaml');plan=witness.read(root/'extraction-plan.yaml')
    if (plan['request']!=request or Path(plan['job_dir']).resolve()!=root
            or plan['profile']['profile_id']!=request['profile_id']
            or Path(plan['profile']['source_root']).resolve()!=Path(record['pdk_root']).resolve()/'libs.tech/klayout/tech/lvs'
            or Path(request['inputs']['layout']['source_path']).resolve()!=folder/'layout.gds'
            or Path(request['inputs']['intended']['source_path']).resolve()!=folder/'reference.cdl'):
        raise ValueError('Exact fixture/native source request linkage required')
    extraction_request.validate_staged(request,root)
    receipt=witness.read(root/'execution.yaml');_finite_receipt(receipt,request,plan,root)
    result=witness.read(root/'result.yaml')
    extraction_evidence.inspect_result(result,request=request,artifact_root=root)
    raw_verdict=evaluate_imported_result(expected,result,request=request)
    if (raw_verdict.get('assertion')!='PASS' or result['recognition']!={'status':'complete'}
            or result['execution']!={'status':'completed','exit_code':0,'producer':'klayout_official_ihp'}
            or result['comparison']!={'status':'not_requested'}):
        raise ValueError('Independent original raw contact assertion or recognition incomplete')
    collected=extraction_backend.collect(plan,exit_code=0,cancelled=False)
    raw=witness.read(root/'native/raw-extraction.json')
    if collected['raw_result']!=raw:raise ValueError('Collected raw bytes differ from captured raw observation')
    normalized=extraction_results.normalize(request,raw,profile=plan['profile'],
        execution=result['execution'],raw_artifacts=_finite_import_refs(collected,request))
    if normalized!=result:raise ValueError('Retained imported result differs from fresh semantic interpretation')
    check()
    if not witness.files[root/'native/result.l2n'][:16].startswith((b'#%l2n-klayout\n',b'#%l2n-klayout\r\n')):
        raise ValueError('Actual layout-to-netlist database required, not LVS/circuit input')
    native=pya.LayoutToNetlist();native.read_l2n(str(root/'native/result.l2n'))
    bindings=ed.source_layer_bindings(request,raw)
    observation=observe_finite_guard(native,database_id=request['attempt_id']+'.saved_readback',
        top_cell=request['top_cell'],dbu_um=request['dbu_um'],source_bindings=bindings,
        rule_locators=ed.connection_rule_locators(root/'native/deck'),families=plan['profile']['families'])
    saved=observation['saved_inventory'];strict=ed.compare(raw,saved)
    projected,stage=_finite_saved_stage(expected,raw,saved,
        mapping_text=witness.files[root/'native/deck/rule_decks/rfmos_model_mapping.lvs'].decode('utf-8'),
        globals_text=witness.files[root/'native/deck/rule_decks/globals.lvs'].decode('utf-8'))
    scoped=deepcopy(observation);scoped['saved_inventory']=projected
    finite=evaluate_finite_observation(expected,selection=selection,source_dbu_um=record['dbu_um'],
        observation=scoped,execution=result['execution']['status'],comparison=result['comparison']['status'])
    check()
    return {'schema':'metahz.rfic-body-contact-finite-readback/2','reader_version':FINITE_GUARD_READER,
        'fixture':str(folder),'native_job':str(root),'oracle':expected,
        'request_binding':{k:deepcopy(request[k]) for k in (*ed.IDENTITY,'source_binding')},
        'execution_receipt':receipt,'original_imported_assertion':raw_verdict,
        'strict_raw_saved_replay':strict,'saved_stage_relation':stage,
        'source_contact_selection':selection,'saved_observation':observation,'finite_assertion':finite,
        'body_access_qualified':False,'physical_qualified':False,'rf_qualified':False,
        'native_domain_id':None,'solver_dispatched':False,'historical_evidence_modified':False}


def inspect_finite_guard(job_dir,fixture_path,*,destination,cancelled=None):
    """Fresh opt-in path-owned read/publication; never writes into a native job.

    The original imported record must already exist. Source PCells are exactly
    regenerated for comparison, but no new geometry/native request is emitted.
    Complete captured inputs remain owned through final output-byte checking.
    """
    import os
    from .phase_driver_parent import _InspectionInputs
    from . import extraction_database as ed
    if cancelled is not None and not callable(cancelled):raise ValueError('Cancellation callback required')
    witness=_InspectionInputs();closed=False;publication=None
    def check():
        nonlocal closed
        if closed:raise ValueError('Finite body reader lifetime closed')
        try:
            if cancelled is not None and cancelled():raise InterruptedError('Finite body read cancelled')
            witness.current()
            if publication is not None:
                out,target,payload=publication
                witness.plain(out)
                # _InspectionInputs intentionally skips Python cache members;
                # this output contract instead permits exactly one plain file.
                entries=list(out.iterdir())
                for entry in entries:witness.plain(entry)
                if len(entries)!=1 or entries[0]!=target or not target.is_file():
                    raise ValueError('Published finite body report closed roster changed')
                if witness._bytes(target,len(payload))!=payload:
                    raise ValueError('Published finite body report bytes changed')
        except BaseException:
            closed=True;raise
    try:
        check();root=witness.plain(job_dir);file=witness.plain(fixture_path);folder=file.parent
        if file.name!='fixture.json':raise ValueError('Original fixture.json path required')
        witness.tree(folder);record=witness.read(file)
        witness.native(root);plan=witness.read(root/'extraction-plan.yaml')
        witness.add(plan['profile']['executable'])
        pdk=witness.plain(record['pdk_root'])
        witness.tree(pdk/'libs.tech/klayout/python/sg13g2_pycell_lib')
        # Body source contract reads these same official rules independently.
        witness.tree(pdk/'libs.tech/klayout/tech/lvs/rule_decks')
        check()
        raw_out=Path(destination)
        if '..' in raw_out.parts:raise ValueError('Fresh report path cannot traverse parents')
        out=Path(os.path.abspath(raw_out));witness.plain(out.parent)
        if out.exists():raise FileExistsError('Fresh finite body report destination required')
        if any(out==r or out.is_relative_to(r) or r.is_relative_to(out) for r in witness.trees):
            raise ValueError('Finite report cannot overlap captured source/native input')
        report=_finite_guard_read_current(root,folder,witness,check)
        payload=(json.dumps(report,indent=2,allow_nan=False)+'\n').encode('utf-8')
        if len(payload)>ed.MAX_JSON_BYTES:raise ValueError('Finite body report exceeds existing bound')
        check();out.mkdir(exist_ok=False)
        target=out/'report.json'
        try:
            with target.open('xb') as stream:stream.write(payload)
            witness.add(target)
            if witness.files[target]!=payload:raise ValueError('Published finite body report bytes changed')
            publication=(out,target,payload)
            check()
            check()
        except BaseException:
            # Keep every partial output, explicitly mark this publication failed.
            marker=out/'publication-failed.txt'
            if not marker.exists():marker.write_text('Finite body read publication failed; report is not admitted.\n',encoding='utf-8')
            raise
        return report
    finally:
        closed=True;witness.files.clear();witness.trees.clear();witness._payloads.clear()
        witness.profiles.clear();witness.active_profiles.clear()
