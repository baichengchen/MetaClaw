"""Private81 extraction adapter; no execution or qualification implied.

The source owner remains channel_pa_assembly. This adjacent reader admits no
passed report from a caller and never broadens the original56/70 checker.
PA11 is an explicitly derived, disjoint slice of the actual81 saved database;
its database identity is retained. The exact435 RF_IN lineage stays mandatory.
"""
from contextlib import contextmanager
from copy import deepcopy
from functools import wraps
from pathlib import Path

from metaclaw_core import yaml_io
from metaclaw_core.rfdesign.records import same
from . import channel_pa_assembly as source
from . import amplifier_two_stage_physical as pa
from . import amplifier_output_assembly as metal
from . import amplifier_input_access as access
from . import amplifier_input_feedback as feedback
from . import phase_driver_parent as parent
from . import extraction_request, extraction_backend, extraction_database as database
from . import extraction_reconciliation, channel_observations as queries
from .phase_control_stem import CONDUCTIVE_SYMBOLS

FAMILIES=sorted(set(pa.FAMILIES)|{'rfnmos','sg13_lv_nmos','sg13_lv_pmos'})
CUTS={'Via3':'via3_drw','Via4':'via4_drw','TopVia1':'topvia1_drw'}
METALS={'gds:30:0':'metal3_con','gds:50:0':'metal4_con',
        'gds:67:0':'metal5_con','gds:126:0':'topmetal1_con'}
SEMANTIC={'ind_pin','ind2_ports'}
LIMIT=64*1024**2


def _claims():
    return dict(physical_qualified=False,rf_qualified=False,full_lvs=False,
        parent_adopted=False,body_access_qualified=False,body_domain_qualified=False,
        external_source_connected=False,external_supply_connected=False,
        external_return_connected=False,is_wave_port=False,
        reference_terminal_id=None,extracted_impedance=None)


def _context(record):
    return dict(mode='component_local_with_parent_obligations',parent_obligations=[
        'DECODER_CONTROL_AND_SUPPLY_ROUTES_UNRESOLVED','PA_BIAS_SUPPORT_AND_SUPPLY_UNRESOLVED',
        'SHARED_BODY_RELATIONS_OBSERVATION_ONLY','FINITE_RETURN_IMPEDANCE_AND_CHANNEL_RF_UNQUALIFIED'],
        source_version=record['version'],source_case=record['case'],
        source_occurrences=deepcopy(record['occurrences']),
        source_profile_bridge=deepcopy(record['source_profile_bridge']),
        source_request_bindings=deepcopy(record['source_request_bindings']),
        expected_device_count=81,scope=('Private70 plus exact current447 stage1-C13 PA11 and one causal finite RF edge only'
            if record['version']==source.CURRENT_VERSION else 'Private70 plus exact RF_IN11 and one causal finite RF edge only'))


def _recognition_result(result,request):
    """Retain the normalizer's exact unresolved context, never waive a failure."""
    execution=result['execution']
    if (execution['status']!='completed' or type(execution.get('exit_code')) is not int or execution['exit_code']!=0
        or result['recognition']!={'status':'complete'} or result['comparison']!={'status':'not_requested'}
        or result['process_rules']!={'status':'not_requested'} or result['reduction_map']!=[]
        or result['physical_qualified'] is not False or result['rf_qualified'] is not False):
        raise ValueError('Completed unreduced unqualified81 recognition required')
    obligations=request['context']['parent_obligations'];rows=result['diagnostics']
    if not obligations or type(rows) is not list or len(rows)>3:
        raise ValueError('Explicit unresolved native81 context diagnostics required')
    parent_rows=[r for r in rows if isinstance(r,dict) and r.get('code')=='PARENT_CONTEXT_UNCLOSED']
    if not same(parent_rows,[dict(code='PARENT_CONTEXT_UNCLOSED',obligations=obligations)]):
        raise ValueError('Exactly one complete unchanged parent-obligation diagnostic required')
    codes=set()
    for row in rows:
        code=row.get('code') if isinstance(row,dict) else None
        if code in codes:raise ValueError('Duplicate native81 diagnostic')
        codes.add(code)
        if code=='PARENT_CONTEXT_UNCLOSED':continue
        if (code not in ('REGION_LOCATORS_UNAVAILABLE','NATIVE_DOMAIN_IDENTITY_UNAVAILABLE')
            or not set(row)<={'code','detail'} or 'detail' in row and type(row['detail']) is not str):
            raise ValueError('Unexpected native81 diagnostic')


def _shift(record):
    rows=record['occurrences']
    if len(rows)!=2 or {r['component_id'] for r in rows}!={'phase_driver_decoder','private_pa'}:
        raise ValueError('Exact unchanged70 and RF_IN11 source occurrences required')
    for row in rows:
        if row['rotation_deg']!=0 or row['mirror'] is not False or row['scale']!=1:
            raise ValueError('Only exact source translation is admitted')
    old=next(r for r in rows if r['component_id']=='phase_driver_decoder')
    new=next(r for r in rows if r['component_id']=='private_pa')
    if old['translation_dbu']!=[0,0] or old['translation_um']!=[0.,0.]:
        raise ValueError('Original70 must remain in its source frame')
    shift=new['translation_dbu']
    if (len(shift)!=2 or any(type(v) is not int for v in shift)
        or new['translation_um']!=[v*.001 for v in shift]):
        raise ValueError('Exact integer nanometre PA translation required')
    return shift


def _oracle(owner,record):
    """Translate the admitted recipe oracle, not extracted device coordinates."""
    snapshot=owner.snapshot;original=owner.pa._owner._original
    if record['version']==source.VERSION:
        producer=access
        if (snapshot['source']['schema']!=access.SCHEMA or snapshot['source']['version']!=access.VERSION
            or snapshot['source']['case']!='positive'):
            raise ValueError('Exact older RF_IN435 source, never a newer C13 alias, required')
    elif record['version']==source.CURRENT_VERSION:
        producer=feedback
        if (snapshot['source']['schema']!=feedback.SCHEMA or snapshot['source']['version']!=feedback.VERSION
            or snapshot['source']['case']!='positive'
            or snapshot['source']['artifact_id']!=record['source_artifacts'][1]):
            raise ValueError('Exact current447 source and its independent artifact required')
    else:raise ValueError('Explicit combined source version required')
    oracle=deepcopy(producer._expectation(snapshot['source'],original)['primitives'])
    if oracle['expected_device_count']!=11 or oracle['source_dbu_um']!=.005:
        raise ValueError('Original eleven-device five-nanometre recipe oracle required')
    shift=_shift(record)
    for device in oracle['devices']:
        device['source_bbox_dbu']=[v*5+shift[i%2] for i,v in enumerate(device['source_bbox_dbu'])]
        for pin in device['pins']:pin['terminal']=source._translated(pin['terminal'],shift)
    oracle['source_dbu_um']=.001;oracle['artifact_id']=record['artifact_id']
    return oracle


def _slice(saved,ids):
    """Derived subset, still explicitly the same whole81 saved database."""
    value=deepcopy(saved);value['devices']=[d for d in value['devices'] if d['id'] in ids]
    value['terminal_observations']=[q for q in value['terminal_observations'] if q['device_id'] in ids]
    return value


def _select_pa(oracle,saved,pins,local):
    ids=[d['id'] for d in saved['devices']]
    if len(ids)!=81 or len(set(ids))!=81 or oracle['expected_device_count']!=11 or len(oracle['devices'])!=11:
        raise ValueError('Unique complete81 and exact eleven source occurrences required')
    # The initial search scans the complete database, with its real population.
    # This count override is private search only, never an accepted eleven run.
    search=deepcopy(oracle);search['expected_device_count']=81
    found=pa.assess(search,saved,pins,local)
    if found['status']!='PASS':raise ValueError('Unique finite-pin/locality PA association unavailable: '+repr(found['issues']))
    selected={r['native_device_ids'][0] for r in found['occurrence_matches']}
    if len(selected)!=11:raise ValueError('Eleven disjoint native PA identities required')
    sliced=_slice(saved,selected);assessment=pa.assess(oracle,sliced,pins,local)
    if assessment['status']!='PASS':raise ValueError('Derived PA11 source assessment failed')
    residual=_slice(saved,set(ids)-selected)
    if len(residual['devices'])!=70:raise ValueError('Exact disjoint residual70 required')
    return sliced,residual,assessment


def _map_regions(rows,target,translation):
    """Whole original polygons, including semantic coil ports, with injectivity."""
    from .physical_rf_access import full_polygon_support
    mapping={};supports=[]
    for row in rows:
        symbol=row['native_layer_symbol'];old=row['net_id']
        if symbol not in CONDUCTIVE_SYMBOLS|SEMANTIC or not isinstance(old,str) or not old or row['dbu_um']!=.001:
            raise ValueError('Exact original native conductor or separate inductor-port region required')
        if row['coordinate_frame']!='NATIVE_NET_CIRCUIT_LOCAL' or not row['polygons']:
            raise ValueError('Complete finite original native region required')
        for polygon in row['polygons']:
            placed=parent._placed_polygon(polygon,source_dbu=.001,parent_dbu=.001,translation=translation)
            support=full_polygon_support(placed,target,symbol=symbol)
            if support['status']!='FULL_POLYGON_SINGLE_NATIVE_NET' or len(support['net_ids'])!=1:
                raise ValueError('Complete original material or semantic port lost/split')
            net=support['net_ids'][0]
            if old in mapping and mapping[old]!=net:raise ValueError('Original native net split')
            mapping[old]=net;supports.append(dict(source_polygon=deepcopy(polygon),placed_polygon=placed,
                symbol=symbol,source_native_net=old,support=support,
                hard_conductor=symbol in CONDUCTIVE_SYMBOLS))
    if not supports or len(set(mapping.values()))!=len(mapping):raise ValueError('Original source partition changed or empty')
    return dict(net_map=mapping,polygon_support=supports)


def _native_identity(record,current,parent_report,pa_report):
    if (record.get('schema')!=source.SCHEMA or record.get('version') not in (source.VERSION,source.CURRENT_VERSION)
        or record.get('case') not in source.CASES or record.get('expected_device_count')!=81
        or record.get('dbu_um')!=.001 or record['route']['status']!='screened_private_phase_to_pa_source'):
        raise ValueError('Exact screened private81 source case required')
    binding=current['request_binding']
    if (binding['top_cell']!=source.TOP or binding['dbu_um']!=.001 or binding['component_id']!='ch_00'
        or binding['geometry_artifact_id']!=record['artifact_id']
        or binding['profile_id']!=record['original_parent_profile']['profile_id']
        or binding['source_revision_id']!=record['source_binding']['design_revision_id']):
        raise ValueError('Exact combined native source/profile/top/grid required')
    if not same(record['source_request_bindings'],[parent_report['request_binding'],pa_report['request_binding']]):
        raise ValueError('Exact original70 and RF_IN11 request bindings required')
    if record['version']==source.CURRENT_VERSION and record['source_artifacts']!=[
            parent_report['request_binding']['geometry_artifact_id'],pa_report['request_binding']['geometry_artifact_id']]:
        raise ValueError('Exact current447 and parent70 source artifacts required')
    for prior in record['source_request_bindings']:
        for name in ('request_id','attempt_id','nonce','geometry_artifact_id'):
            if binding[name]==prior[name]:raise ValueError('Fresh combined request/attempt/artifact required')


def _route_support(record,regions,cuts,phase_net,pa_net):
    import pya
    from .physical_rf_access import full_polygon_support
    observed=[];plan=record['route'];negative=record['case']=='missing_via3'
    if (not plan['positive_polygons'] or plan['omitted_polygon'] is not None and not negative):
        raise ValueError('Exact positive route/cut control required')
    expected_cut=[p for p in plan['positive_polygons'] if p['id'].startswith('phase_to_pa.stack.Via3.')]
    if len(expected_cut)!=1 or negative and not same(plan['omitted_polygon'],expected_cut[0]):
        raise ValueError('Exact one interior Via3 omission required')
    expected=[p for p in plan['positive_polygons'] if not negative or p!=expected_cut[0]]
    if not same(plan['new_polygons'],expected):raise ValueError('Only the declared Via3 may be removed')
    cut_shapes={name:[p for p in plan['positive_polygons'] if p['id'].startswith('phase_to_pa.stack.'+name+'.')] for name in CUTS}
    if any(len(rows)!=1 for rows in cut_shapes.values()):raise ValueError('Every exact source-rule cut required')
    cut_layers={rows[0]['layer_id']:CUTS[name] for name,rows in cut_shapes.items()}
    if len(cut_layers)!=3 or set(cut_layers)&set(METALS):raise ValueError('Distinct source-rule cut masks required')
    for shape in plan['positive_polygons']:
        polygon=database.source_polygon_dbu(shape['outer_um'],shape.get('holes_um',[]),source_dbu_um=.001,native_dbu_um=.001)
        layer=shape['layer_id'];symbol=METALS.get(layer)
        if symbol:
            support=full_polygon_support(polygon,regions,symbol=symbol)
            target=phase_net if layer=='gds:30:0' else pa_net
            if support['status']!='FULL_POLYGON_SINGLE_NATIVE_NET' or support['net_ids']!=[target]:
                raise ValueError('Whole new finite metal has wrong or partial support')
            observed.append(dict(shape_id=shape['id'],support=support))
        else:
            symbol=cut_layers.get(layer)
            if symbol is None or symbol not in cuts:raise ValueError('Required saved via material query unavailable')
            actual=pya.Region()
            for value in cuts[symbol]:actual+=pa._polygon_region(value)
            expected_region=pa._polygon_region(polygon)
            omitted=negative and shape==expected_cut[0]
            if omitted:
                if not (actual&expected_region).is_empty():raise ValueError('Omitted Via3 still present in saved material')
            elif not (expected_region-actual).is_empty():raise ValueError('Required whole via material missing')
            observed.append(dict(shape_id=shape['id'],symbol=symbol,whole_material_observed=not omitted,
                declared_cut_absent=omitted,hard_net_inferred_from_cut=False))
    return observed


def _current_route_support(record,regions,net_map):
    """Independent whole saved support for all nine current447 source groups."""
    from .physical_rf_access import full_polygon_support
    if record['version']!=source.CURRENT_VERSION:return []
    rows=record['pa_route_queries']
    if type(rows) is not list or not rows:raise ValueError('Current447 full route queries required')
    shift=[v*.001 for v in _shift(record)];result=[]
    for row in rows:
        if type(row) is not dict or set(row)!={'query','source_native_net'}:
            raise ValueError('Closed current447 query/source-net row required')
        query=row['query'];net=net_map.get(row['source_native_net'])
        if not net or query['symbol'] not in CONDUCTIVE_SYMBOLS:
            raise ValueError('Current447 query must retain an admitted hard-conductor source net')
        original=database.source_polygon_dbu(query['outer_um'],query['holes_um'],source_dbu_um=.005,native_dbu_um=.001)
        placed=parent._placed_polygon(original,source_dbu=.001,parent_dbu=.001,translation=shift)
        observed=full_polygon_support(placed,regions,symbol=query['symbol'])
        if observed['status']!='FULL_POLYGON_SINGLE_NATIVE_NET' or observed['net_ids']!=[net]:
            raise ValueError('Whole current447 routed polygon changed or split')
        result.append(dict(query=deepcopy(query),placed_polygon=placed,support=observed))
    return result


def assess_native(record,parent_report,pa_report,current,oracle):
    """Pure saved-evidence comparison; neither counts nor prior verdict admit81."""
    issues=[];detail={}
    try:
        _native_identity(record,current,parent_report,pa_report)
        saved=current['saved_inventory'];regions=current['native_regions'];binding=current['request_binding']
        if saved['database_id']!=binding['attempt_id']+'.saved_readback' or saved['top_cell']!=source.TOP or saved['dbu_um']!=.001:
            raise ValueError('Actual complete saved81 database identity required')
        if current['unavailable_queries']:raise ValueError('A required saved query is unavailable')
        local=pa._device_local_support(oracle,saved,request=binding)
        pins=pa._pin_observations(oracle,regions,native_dbu_um=.001,inductor_support=current['inductor_support'])
        selected,residual,association=_select_pa(oracle,saved,pins,local)
        mapping=parent._map_conductors(parent_report['native_regions'],regions,
            source_dbu=.001,parent_dbu=.001,translation=[0.,0.])
        if not mapping['full_polygons_and_partition_preserved']:raise ValueError('Original70 conductor partitions changed')
        correspondence=parent._primitive_correspondence({'original70':dict(
            devices=parent_report['saved_inventory']['devices'],net_map=mapping['net_map'])},residual,expected_count=70)
        if not correspondence['nonbody_graph_and_parameters_preserved']:raise ValueError('Residual70 primitive graph/parameters changed')
        shift=_shift(record);move=[v*.001 for v in shift]
        pa_material=_map_regions(pa_report['native_contact_regions'],regions,move)
        current_pa=dict(saved_inventory=selected,assessment=association,pin_observations=pins)
        old_inventory,old=metal._partition(pa_report,11);new_inventory,new=metal._partition(current_pa,11)
        if not same(old_inventory,new_inventory):raise ValueError('All eleven original parameters/families required')
        # Material is joined to each actual pin/body partition, never treated as
        # a separate count of successful shape lookups.
        for net,new_net in pa_material['net_map'].items():
            old[('material',net)]=net;new[('material',net)]=new_net
        # The RF_IN face is an external conductor, not a twelfth compact pin.
        old_face=pa_report['input_observation'];placed=source._translated(old_face['source_terminal'],shift)
        observed_face=access.observe_landing(placed,regions,source_dbu_um=.001,native_dbu_um=.001)
        if old_face['support_status']!='OBSERVED' or observed_face['support_status']!='OBSERVED':
            raise ValueError('Complete RF_IN finite landing required')
        old[('face','rf_input')]=old_face['full_pin_net_ids'][0];new[('face','rf_input')]=observed_face['full_pin_net_ids'][0]
        # Every saved prior face remains an actual finite query in the new frame.
        for key,face in [('output',pa_report['output_observation']),*list(pa_report['prior_emitter_landings'].items())]:
            prior=face['source_terminal'];placed_face=source._translated(prior,shift)
            face_shape=dict(outer_um=placed_face['polygon_um'],holes_um=placed_face.get('holes_um',[]))
            support=source._full_native_face(face_shape,regions,pa.METALS[prior['layer']])
            if face['support_status']!='OBSERVED' or len(face['full_pin_net_ids'])!=1:raise ValueError('Retained finite PA face missing')
            old[('face',key)]=face['full_pin_net_ids'][0];new[('face',key)]=support['net_ids'][0]
        metal.base.branch.check_partition(old,new,[])
        phase_sources=record['source_interfaces']['parent_native_support']
        if len(phase_sources)!=2 or len({s['net_ids'][0] for s in phase_sources})!=1:raise ValueError('Both original RF_OUT faces required')
        phase_old=phase_sources[0]['net_ids'][0];pa_old=old_face['full_pin_net_ids'][0]
        phase_new=mapping['net_map'].get(phase_old);pa_new=pa_material['net_map'].get(pa_old)
        if not phase_new or not pa_new or pa_new!=new[('face','rf_input')]:raise ValueError('Full old/new finite RF endpoint mapping required')
        # Only the explicit finite cross-occurrence edge may merge. Body-only
        # observations are reported separately and never manufacture conductors.
        cross={(a,b) for a,x in mapping['net_map'].items() for b,y in pa_material['net_map'].items() if x==y}
        wanted={(phase_old,pa_old)} if record['case']=='positive' else set()
        if cross!=wanted:raise ValueError('Unexpected cross-occurrence merge or missing RF edge')
        route=_route_support(record,regions,current['cut_regions'],phase_new,pa_new)
        current_routes=_current_route_support(record,regions,pa_material['net_map'])
        detail=dict(pa_association=association,pa_derived_slice=dict(database_id=saved['database_id'],
            selected_device_ids=[d['id'] for d in selected['devices']],residual_device_ids=[d['id'] for d in residual['devices']],
            independent_extraction=False),parent_primitive_correspondence=correspondence,
            original70_conductors=mapping,original_pa_material=pa_material,route_support=route,
            phase_to_pa_same_saved_net=phase_new==pa_new)
        if record['version']==source.CURRENT_VERSION:detail['current_pa_route_support']=current_routes
    except (ValueError,KeyError,TypeError,IndexError) as error:
        issues.append(dict(code='PRIVATE81_TOPOLOGY_UNESTABLISHED',detail=str(error)))
    return dict(case=record.get('case'),device_count=len(current['saved_inventory']['devices']),
        expected_topology_observed=not issues,diagnostics=issues,**detail,**_claims())


def _stage(method):
    @wraps(method)
    def guarded(self,*args,**kwargs):
        try:self.check();value=method(self,*args,**kwargs);self.check();return deepcopy(value)
        except BaseException:self._closed=True;raise
    return guarded


class _Operation:
    def __init__(self,owner):
        self._owner=owner;self._closed=False;self._requests={};self.check()

    def check(self):
        if self._closed:raise ValueError('Private81 native operation closed')
        try:self._owner.check()
        except BaseException:self._closed=True;raise

    def _source(self,root):
        record=self._owner.verify(root)
        if record['route']['status']!='screened_private_phase_to_pa_source':raise ValueError('Blocked source cannot enter native preparation/readback')
        return record

    def _destination(self,path):
        path=source.access._output_path(path);source.access._safe_outputs(self._owner.ctx.inputs,[path])
        metal.base._destination(path,self._owner.pa._owner._witness)
        if path.exists():raise FileExistsError('Fresh disjoint native destination required')
        return path

    def _identity(self,request,root):
        for name in ('request_id','attempt_id','nonce','geometry_artifact_id'):
            key=(name,request[name]);value=str(root)
            if key in self._requests and self._requests[key]!=value:raise ValueError('Independent combined case identity required')
            self._requests[key]=value

    @_stage
    def prepare_native(self,root,destination,*,profile):
        root=source.access._Inputs.plain(root);record=self._source(root);out=self._destination(destination)
        if not same(profile,self._owner.ctx.profile):raise ValueError('Exact original current-v3 native profile required')
        oracle=_oracle(self._owner,record)
        request=extraction_request.prepare(source.GDS,'intended-parent.cir',input_root=root,top_cell=source.TOP,
            profile=profile,destination=out,context=_context(record),source_binding=record['source_binding'],
            geometry_artifact_id=record['artifact_id'],component_id='ch_00',required_families=FAMILIES)
        yaml_io.write_yaml(out/'source-expectation.yaml',oracle,max_bytes=LIMIT,overwrite=False)
        # Immutable prepared members only: later native outputs are captured
        # after completed execution, not by freezing a growing directory.
        w=self._owner.ctx.inputs
        for path in (out/'request.yaml',out/'source-expectation.yaml',out/'inputs/layout.gds',out/'inputs/intended.cir'):w.add(path)
        if (w.files[out/'inputs/layout.gds']!=w.files[root/source.GDS]
            or w.files[out/'inputs/intended.cir']!=w.files[root/'intended-parent.cir']
            or not same(w.read(out/'request.yaml'),request) or not same(w.read(out/'source-expectation.yaml'),oracle)):
            raise ValueError('Captured prepared source/oracle bytes changed')
        _native_identity(record,dict(request_binding=request),self._owner.parent_report,
            self._owner.snapshot['native_readbacks']['positive']['observation'])
        self._identity(request,out);return request

    @_stage
    def inspect_native(self,job_dir,root):
        import pya
        from .extraction_queries import _read
        from metaclaw_core.rfdesign import extraction_evidence
        root=source.access._Inputs.plain(root);job=source.access._Inputs.plain(job_dir)
        record=self._source(root);w=self._owner.ctx.inputs;w.native(job);self.check()
        request=w.read(job/'request.yaml');extraction_request.validate_staged(request,job)
        _native_identity(record,dict(request_binding=request),self._owner.parent_report,
            self._owner.snapshot['native_readbacks']['positive']['observation'])
        if (request['required_families']!=FAMILIES or not same(request['source_binding'],record['source_binding'])
            or not same(request['context'],_context(record))
            or w.plain(request['inputs']['layout']['source_path'])!=root/source.GDS
            or w.plain(request['inputs']['intended']['source_path'])!=root/'intended-parent.cir'):
            raise ValueError('Exact combined source path/context/family binding required')
        self._identity(request,job);profile=extraction_reconciliation._admitted_profile(job,request)
        if not same(profile,self._owner.ctx.profile):raise ValueError('Original captured current-v3 profile changed')
        plan=w.read(job/'extraction-plan.yaml');receipt=pa._receipt(job,request)
        if (not same(receipt,w.read(job/'execution.yaml'))
            or not same(plan['request'],request) or not same(plan['profile'],profile)
            or w.plain(plan['job_dir'])!=job or not same(receipt['command'],plan['command'])):
            raise ValueError('Exact combined native plan/owned command required')
        oracle=_oracle(self._owner,record)
        if not same(w.read(job/'source-expectation.yaml'),oracle):raise ValueError('Independent transformed recipe oracle changed')
        result=w.read(job/'result.yaml');extraction_evidence.inspect_result(result,request=request,artifact_root=job)
        extraction_backend.collect(plan,exit_code=0)
        _recognition_result(result,request)
        raw=w.read(job/'native/raw-extraction.json')
        if raw['observation_scope']['run_mode']!='flat':raise ValueError('Actual flat unreduced81 required')
        bindings=database.source_layer_bindings(request,raw);native=pya.LayoutToNetlist()
        native.read_l2n(str(database._bounded(job/'native/result.l2n',database.MAX_DB_BYTES)))
        saved=database.inventory(native,database_id=request['attempt_id']+'.saved_readback',top_cell=source.TOP,
            dbu_um=.001,source_bindings=bindings,rule_locators=database.connection_rule_locators(job/'native/deck'),families=profile['families'])
        support=pa.inductor_port_support(bindings,saved['layers'],job/'native/deck',families=profile['families'])
        prior=self._owner.snapshot['native_readbacks']['positive']['observation']
        symbols={r['native_layer_symbol'] for r in prior['native_contact_regions']+self._owner.parent_report['native_regions']}
        symbols|=set(support['symbols'])|set(METALS.values())
        if not symbols<=CONDUCTIVE_SYMBOLS|SEMANTIC:raise ValueError('Unreviewed source conductor/semantic layer')
        regions,unavailable=queries._regions(native,saved,bindings,symbols)
        cuts={};budget=[database.MAX_POLYGONS,database.MAX_VERTICES]
        for symbol in CUTS.values():
            if symbol not in bindings or sum(r['name']==symbol for r in saved['layers'])!=1:
                unavailable.append(dict(symbol=symbol,reason='EXACT_SAVED_CUT_LAYER_UNAVAILABLE'));continue
            try:cuts[symbol]=database._region_polygons(_read(native,'polygons_by_name',symbol),budget)
            except Exception as error:unavailable.append(dict(symbol=symbol,reason='CUT_QUERY_UNAVAILABLE',detail=str(error)))
        current=dict(request_binding={k:request[k] for k in database.IDENTITY},saved_inventory=saved,
            native_regions=regions,cut_regions=cuts,unavailable_queries=unavailable,inductor_support=support,
            strict_raw_saved_replay=database.compare(raw,saved),body_net_relations=queries.body_relations(saved),
            execution_receipt=receipt,native_root=str(job),source_root=str(root))
        assessment=assess_native(record,self._owner.parent_report,prior,current,oracle)
        extraction_request.validate_staged(request,job);self.check()
        return dict(source=record,observation=current,summary=assessment,**_claims())

    @_stage
    def inspect_cases(self,cases,*,positive_rules):
        if type(cases) is not list or [r['case'] for r in cases]!=list(source.CASES):
            raise ValueError('Exact ordered positive/missingVia3 native cases required')
        reports=[self.inspect_native(row['native_root'],row['source_root']) for row in cases]
        for key in ('request_id','attempt_id','nonce','geometry_artifact_id'):
            if len({row['observation']['request_binding'][key] for row in reports})!=2:
                raise ValueError('Independent combined positive/control native identities required')
        a,b=[r['source'] for r in reports]
        if a['version']!=b['version']:raise ValueError('Causal pair must retain the same explicit PA lineage')
        if a['version']==source.CURRENT_VERSION and not same(a['pa_route_queries'],b['pa_route_queries']):
            raise ValueError('Causal pair changed current447 route queries')
        for key in ('source_binding','source_artifacts','source_request_bindings','occurrences','source_interfaces',
                    'original_parent_profile','original_pa_profile','source_profile_bridge'):
            if not same(a[key],b[key]):raise ValueError('Control changed original source occurrence/interface/profile')
        if (a['case']!='positive' or b['case']!='missing_via3'
            or not same(a['route']['positive_polygons'],b['route']['positive_polygons'])):
            raise ValueError('Causal control must use the same fixed positive route')
        for case,report in zip(source.CASES,reports,strict=True):
            summary=report['summary']
            if (report['source']['case']!=case or summary['expected_topology_observed'] is not True
                or summary['device_count']!=81 or summary['diagnostics']
                or summary['phase_to_pa_same_saved_net'] is not (case=='positive')):
                raise ValueError('Independent complete81 positive/control topology required')
        rule=source.access._Inputs.plain(positive_rules);w=self._owner.ctx.inputs;w.rules(rule);self.check()
        if not same(w.read(rule.parent/'process-rule-plan.yaml')['profile'],self._owner.ctx.profile):
            raise ValueError('Exact combined positive rule profile required')
        selected=parent._collect_rule_result(rule,source_layout=Path(cases[0]['source_root'])/source.GDS,
            top_cell=source.TOP,source_binding=dict(a['source_binding'],artifact_id=a['artifact_id'],component_id='ch_00'))
        return dict(cases=reports,selected_process=selected,**_claims())


@contextmanager
def _operation(**paths):
    with source._operation(**paths) as owner:
        operation=_Operation(owner)
        try:yield operation;operation.check()
        finally:operation._closed=True;operation._requests.clear()


def prepare_native(root,destination,*,profile,**paths):
    with _operation(**paths) as operation:return operation.prepare_native(root,destination,profile=profile)


def inspect_native(job_dir,root,**paths):
    with _operation(**paths) as operation:return operation.inspect_native(job_dir,root)


def inspect_cases(cases,*,positive_rules,**paths):
    with _operation(**paths) as operation:return operation.inspect_cases(cases,positive_rules=positive_rules)
